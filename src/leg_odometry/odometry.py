from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .config import OdometryConfig
from .contact import KinematicContactEstimator
from .filter import ContactInvariantEKF
from .kinematics import G1Kinematics
from .math3d import rot_to_quat, rotation_between
from .types import OdometryState, SensorSample


class LegOdometry:
    """Causal, controller-independent G1 IMU/joint odometry."""

    def __init__(self, model_path: str | Path | None = None,
                 config: OdometryConfig | None = None):
        self.config = (config or OdometryConfig()).validate()
        self.kinematics = G1Kinematics(model_path)
        self.filter = ContactInvariantEKF(self.config)
        self.contact_estimator = KinematicContactEstimator(self.config)
        self._initialized = False
        self._stamp = 0.0
        self._last_tick: int | None = None
        self._omega = np.zeros(3)
        self._alpha = np.zeros(3)
        self._ground_height = np.zeros(2)
        self._nis = np.zeros(2)
        self._slip = np.zeros(2)
        self._stationary_time = 0.0
        self._state: OdometryState | None = None
        self.last_update_seconds = 0.0

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def state(self) -> OdometryState:
        if self._state is None:
            raise RuntimeError("里程计尚未收到传感器帧")
        return self._state

    def reset(self, sample: SensorSample) -> OdometryState:
        started = time.perf_counter()
        self._last_tick = None
        stamp = self._sample_stamp(sample)
        self.filter = ContactInvariantEKF(self.config)
        self.contact_estimator = KinematicContactEstimator(self.config)
        self.contact_estimator.reset(sample.contact)
        frames = self.kinematics.update(sample.q)
        omega, specific_force = self.kinematics.imu_to_base(sample.gyro, sample.acc)
        if sample.quat is not None:
            rotation = self.kinematics.base_rotation_from_imu(sample.quat)
            expected_force = -rotation.T @ np.array([0.0, 0.0, -self.config.gravity])
            acc_bias = specific_force - expected_force
        else:
            rotation = rotation_between(specific_force, np.array([0.0, 0.0, 1.0]))
            acc_bias = np.zeros(3)
        relative = np.stack([frame.position for frame in frames])
        position = -rotation @ relative.mean(axis=0)
        relative_world = relative @ rotation.T
        feet = position + relative_world
        self.filter.initialize(rotation, position, acc_bias, feet)
        self._ground_height = feet[:, 2].copy()
        self._omega = omega.copy()
        self._alpha.fill(0.0)
        self._stamp = stamp
        self._initialized = True
        self._nis.fill(0.0)
        self._slip.fill(0.0)
        self._stationary_time = 0.0
        self._state = self._make_state(stamp)
        self.last_update_seconds = time.perf_counter() - started
        return self._state

    def _sample_stamp(self, sample: SensorSample) -> float:
        if sample.tick is None:
            stamp = float(sample.stamp)
            if not np.isfinite(stamp):
                raise ValueError("传感器时间戳必须有限")
            return stamp
        tick = int(sample.tick)
        if tick < 0 or tick > 0xFFFFFFFF:
            raise ValueError("传感器 tick 必须是 uint32 毫秒计数")
        if self._last_tick is None:
            stamp = tick * 0.001
        else:
            delta = tick - self._last_tick
            if delta < -0x80000000:
                delta += 0x100000000
            stamp = self._stamp + delta * 0.001
        self._last_tick = tick
        return stamp

    def update(self, sample: SensorSample) -> OdometryState:
        started = time.perf_counter()
        if not self._initialized:
            return self.reset(sample)
        stamp = self._sample_stamp(sample)
        dt = stamp - self._stamp
        if dt <= 0.0:
            raise ValueError(f"传感器时间戳必须递增，dt={dt:.6g}s")
        if dt > self.config.max_sensor_gap:
            raise ValueError(f"传感器中断 {dt:.3f}s；请确认时间同步后调用 reset()")

        omega, specific_force = self.kinematics.imu_to_base(sample.gyro, sample.acc)
        alpha_raw = (omega - self._omega) / dt
        blend = 1.0 - np.exp(-dt / self.config.angular_accel_tau)
        self._alpha += blend * (alpha_raw - self._alpha)
        lever_acc = (np.cross(self._alpha, self.kinematics.imu_offset)
                     + np.cross(omega, np.cross(omega, self.kinematics.imu_offset)))
        base_force = specific_force - lever_acc
        steps = max(1, int(np.ceil(dt / self.config.max_predict_dt)))
        for _ in range(steps):
            self.filter.predict(omega, base_force, dt / steps)
        self._omega = omega.copy()
        self._stamp = stamp

        if sample.quat is not None and self.config.orientation_noise > 0.0:
            measured = self.kinematics.base_rotation_from_imu(sample.quat)
            self.filter.update_orientation(measured)
        frames = self.kinematics.update(sample.q)
        leg_dq = self.kinematics.leg_velocity(sample.dq)
        foot_world = np.empty((2, 3))
        foot_speed = np.empty(2)
        relative_z = np.empty(2)
        relative_velocities = np.empty((2, 3))
        for i, frame in enumerate(frames):
            foot_world[i] = self.filter.position + self.filter.rotation @ frame.position
            relative_z[i] = self.filter.rotation[2] @ frame.position
            relative_velocity = (frame.jacobian @ leg_dq
                                 + np.cross(omega, frame.position))
            relative_velocities[i] = relative_velocity
            foot_speed[i] = np.linalg.norm(
                self.filter.velocity + self.filter.rotation @ relative_velocity)
        height = relative_z - np.min(relative_z)
        probability, contacts, rising, _ = self.contact_estimator.update(
            dt, height, foot_speed, sample.contact)
        for i, frame in enumerate(frames):
            if rising[i]:
                foot_world[i, 2] = self._ground_height[i]
                self.filter.reset_foot(i, foot_world[i])
            diagnostics = self.filter.update_contact(
                i, frame.position, frame.jacobian,
                probability[i] if contacts[i] else 0.0, foot_speed[i])
            self.filter.update_contact_velocity(
                relative_velocities[i], probability[i] if contacts[i] else 0.0, dt)
            self._nis[i] = diagnostics.nis
            speed_score = np.clip(
                (foot_speed[i] - self.config.slip_speed_threshold)
                / (3.0 * self.config.slip_speed_threshold), 0.0, 1.0)
            nis_score = np.clip(
                (diagnostics.nis - self.config.nis_gate)
                / (5.0 * self.config.nis_gate), 0.0, 1.0)
            self._slip[i] = max(speed_score, nis_score) if contacts[i] else 0.0
        stationary = (np.all(contacts)
                      and np.linalg.norm(omega) < self.config.stationary_gyro_threshold
                      and np.max(np.abs(leg_dq)) < self.config.stationary_joint_speed_threshold)
        self._stationary_time = self._stationary_time + dt if stationary else 0.0
        if self._stationary_time >= self.config.stationary_hold_time:
            self.filter.update_zero_velocity(dt)
        self._state = self._make_state(stamp)
        self.last_update_seconds = time.perf_counter() - started
        return self._state

    def _make_state(self, stamp: float) -> OdometryState:
        f = self.filter
        return OdometryState(
            stamp=float(stamp),
            position=f.position.copy(), velocity=f.velocity.copy(),
            quat=rot_to_quat(f.rotation), gyro_bias=f.gyro_bias.copy(),
            acc_bias=f.acc_bias.copy(),
            contact_probability=self.contact_estimator.probability.copy(),
            contact=self.contact_estimator.contact.copy(),
            contact_recovery=self.contact_estimator.recovery.copy(), slip_probability=self._slip.copy(),
            foot_position=f.feet.copy(),
            position_std=np.sqrt(np.maximum(np.diag(f.covariance)[6:9], 0.0)),
            update_nis=self._nis.copy(),
        )
