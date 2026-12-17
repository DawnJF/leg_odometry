from __future__ import annotations

import numpy as np

from .config import OdometryConfig
from .math3d import skew, so3_exp, so3_log
from .types import UpdateDiagnostics


THETA = slice(0, 3)
VELOCITY = slice(3, 6)
POSITION = slice(6, 9)
GYRO_BIAS = slice(9, 12)
ACC_BIAS = slice(12, 15)
FEET = (slice(15, 18), slice(18, 21))


class ContactInvariantEKF:
    """Right-invariant world error on R, v, p and two contact landmarks."""

    def __init__(self, config: OdometryConfig):
        self.config = config
        self.rotation = np.eye(3)
        self.velocity = np.zeros(3)
        self.position = np.zeros(3)
        self.gyro_bias = np.zeros(3)
        self.acc_bias = np.zeros(3)
        self.feet = np.zeros((2, 3))
        self.covariance = np.eye(21)

    def initialize(self, rotation, position, acc_bias, feet) -> None:
        self.rotation = np.asarray(rotation, dtype=float).copy()
        self.position = np.asarray(position, dtype=float).copy()
        self.velocity.fill(0.0)
        self.gyro_bias.fill(0.0)
        self.acc_bias = np.asarray(acc_bias, dtype=float).copy()
        self.feet = np.asarray(feet, dtype=float).copy()
        c = self.config
        diagonal = np.r_[
            np.full(3, c.initial_orientation_std ** 2),
            np.full(3, c.initial_velocity_std ** 2),
            np.full(3, c.initial_position_std ** 2),
            np.full(3, c.initial_gyro_bias_std ** 2),
            np.full(3, c.initial_acc_bias_std ** 2),
            np.full(6, c.initial_foot_std ** 2),
        ]
        self.covariance = np.diag(diagonal)

    def reset_foot(self, index: int, position: np.ndarray) -> None:
        block = FEET[index]
        self.feet[index] = position
        self.covariance[block, :] = 0.0
        self.covariance[:, block] = 0.0
        variance = self.config.touchdown_foot_std ** 2
        self.covariance[block, block] = np.eye(3) * variance

    def predict(self, gyro: np.ndarray, acc: np.ndarray, dt: float) -> None:
        c = self.config
        r = self.rotation
        omega = np.asarray(gyro, dtype=float) - self.gyro_bias
        specific_force = np.asarray(acc, dtype=float) - self.acc_bias
        world_acc = r @ specific_force + np.array([0.0, 0.0, -c.gravity])
        self.position += self.velocity * dt + 0.5 * world_acc * (dt * dt)
        self.velocity += world_acc * dt
        self.rotation = r @ so3_exp(omega * dt)

        f = np.eye(21)
        f[THETA, THETA] = so3_exp(-omega * dt)
        f[THETA, GYRO_BIAS] = -r * dt
        f[VELOCITY, THETA] = -skew(r @ specific_force) * dt
        f[VELOCITY, ACC_BIAS] = -r * dt
        f[POSITION, VELOCITY] = np.eye(3) * dt
        f[POSITION, THETA] = 0.5 * f[VELOCITY, THETA] * dt
        f[POSITION, ACC_BIAS] = 0.5 * f[VELOCITY, ACC_BIAS] * dt

        gyro_cov = r @ np.diag(np.full(3, c.gyro_noise ** 2)) @ r.T
        acc_cov = r @ np.diag(np.full(3, c.acc_noise ** 2)) @ r.T
        q = np.zeros((21, 21))
        q[THETA, THETA] = gyro_cov * dt
        q[VELOCITY, VELOCITY] = acc_cov * dt
        q[POSITION, POSITION] = acc_cov * (dt ** 3 / 3.0)
        q[POSITION, VELOCITY] = acc_cov * (0.5 * dt * dt)
        q[VELOCITY, POSITION] = q[POSITION, VELOCITY]
        q[GYRO_BIAS, GYRO_BIAS] = np.eye(3) * (c.gyro_bias_noise ** 2 * dt)
        q[ACC_BIAS, ACC_BIAS] = np.eye(3) * (c.acc_bias_noise ** 2 * dt)
        self.covariance = f @ self.covariance @ f.T + q
        self.covariance = 0.5 * (self.covariance + self.covariance.T)

    def update_contact_velocity(self, relative_velocity: np.ndarray,
                                probability: float, dt: float) -> UpdateDiagnostics:
        if probability < 0.8 or self.config.contact_velocity_noise <= 0.0:
            return UpdateDiagnostics()
        c = self.config
        h = np.zeros((3, 21))
        h[:, VELOCITY] = np.eye(3)
        innovation = -(self.velocity + self.rotation @ relative_velocity)
        evidence_scale = min(1.0, dt * c.contact_velocity_evidence_hz)
        noise = np.eye(3) * (c.contact_velocity_noise ** 2
                            / max(evidence_scale, 1e-3) / max(probability, 0.05))
        s = h @ self.covariance @ h.T + noise
        try:
            solved = np.linalg.solve(s, innovation)
        except np.linalg.LinAlgError:
            return UpdateDiagnostics(noise_inflation=c.max_noise_inflation)
        nis = float(innovation @ solved)
        robust_scale = min(c.max_noise_inflation, max(1.0, nis / c.contact_velocity_nis_gate))
        diagnostics = UpdateDiagnostics(nis=nis, noise_inflation=robust_scale)
        return self._update(h, innovation, noise * robust_scale, diagnostics)

    def update_zero_velocity(self, dt: float) -> UpdateDiagnostics:
        h = np.zeros((3, 21))
        h[:, VELOCITY] = np.eye(3)
        evidence_scale = min(1.0, dt * self.config.contact_velocity_evidence_hz)
        noise = np.eye(3) * (self.config.stationary_velocity_noise ** 2
                            / max(evidence_scale, 1e-3))
        return self._update(h, -self.velocity, noise)

    def update_orientation(self, measured: np.ndarray) -> UpdateDiagnostics:
        if self.config.orientation_noise <= 0.0:
            return UpdateDiagnostics()
        h = np.zeros((3, 21))
        h[:, THETA] = np.eye(3)
        innovation = so3_log(np.asarray(measured, dtype=float) @ self.rotation.T)
        noise = np.eye(3) * self.config.orientation_noise ** 2
        return self._update(h, innovation, noise)

    def update_contact(self, index: int, relative_position: np.ndarray,
                       jacobian: np.ndarray, probability: float,
                       speed: float) -> UpdateDiagnostics:
        if probability < 0.02:
            return UpdateDiagnostics()
        c = self.config
        foot = FEET[index]
        h = np.zeros((3, 21))
        rotated = self.rotation @ relative_position
        h[:, THETA] = self.rotation.T @ skew(rotated)
        h[:, POSITION] = -self.rotation.T
        h[:, foot] = self.rotation.T
        predicted = self.rotation.T @ (self.feet[index] - self.position)
        innovation = np.asarray(relative_position, dtype=float) - predicted

        joint_cov = jacobian @ np.diag(np.full(jacobian.shape[1], c.joint_noise ** 2)) @ jacobian.T
        excess_speed = max(0.0, speed - c.slip_speed_threshold)
        inflation = 1.0 + c.slip_noise_gain * excess_speed
        base_noise = joint_cov + np.eye(3) * (c.contact_noise ** 2 * inflation / max(probability, 0.05))
        s = h @ self.covariance @ h.T + base_noise
        try:
            solved = np.linalg.solve(s, innovation)
        except np.linalg.LinAlgError:
            return UpdateDiagnostics(noise_inflation=c.max_noise_inflation)
        nis = float(innovation @ solved)
        robust_scale = min(c.max_noise_inflation, max(1.0, nis / c.nis_gate))
        noise = base_noise * robust_scale
        diagnostics = UpdateDiagnostics(nis=nis, noise_inflation=robust_scale * inflation)
        return self._update(h, innovation, noise, diagnostics)

    def _update(self, h, innovation, noise, diagnostics=None) -> UpdateDiagnostics:
        p = self.covariance
        ph_t = p @ h.T
        s = h @ ph_t + noise
        try:
            gain = np.linalg.solve(s, ph_t.T).T
        except np.linalg.LinAlgError:
            return UpdateDiagnostics(noise_inflation=self.config.max_noise_inflation)
        delta = gain @ innovation
        self._inject(delta)
        a = np.eye(21) - gain @ h
        self.covariance = a @ p @ a.T + gain @ noise @ gain.T
        self.covariance = 0.5 * (self.covariance + self.covariance.T)
        return diagnostics or UpdateDiagnostics(nis=float(innovation @ np.linalg.solve(s, innovation)))

    def _inject(self, delta: np.ndarray) -> None:
        self.rotation = so3_exp(delta[THETA]) @ self.rotation
        self.velocity += delta[VELOCITY]
        self.position += delta[POSITION]
        self.gyro_bias += delta[GYRO_BIAS]
        self.acc_bias += delta[ACC_BIAS]
        self.feet[0] += delta[FEET[0]]
        self.feet[1] += delta[FEET[1]]
