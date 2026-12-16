from __future__ import annotations

import argparse
import json
import time

import mujoco
import numpy as np

from .config import OdometryConfig
from .kinematics import DEFAULT_MODEL, LEG_JOINTS
from .math3d import rot_to_quat, so3_exp, so3_log
from .odometry import LegOdometry
from .trajectory_io import TrajectoryWriter
from .types import SensorSample


def _smoothstep(value):
    return value * value * (3.0 - 2.0 * value)


class SyntheticG1Walk:
    """Kinematic G1 walking with exact stance-foot constraints, used only for validation."""

    def __init__(self, model_path=None, duration=12.0, dt=0.004, speed=0.24,
                 period=1.0, slip=False):
        self.model = mujoco.MjModel.from_xml_path(str(model_path or DEFAULT_MODEL))
        self.data = mujoco.MjData(self.model)
        self.duration = float(duration)
        self.dt = float(dt)
        self.speed = float(speed)
        self.period = float(period)
        self.slip = slip
        self.dof_adr = self._addresses(LEG_JOINTS, "jnt_dofadr")
        self.leg_qpos_adr = self._addresses(LEG_JOINTS, "jnt_qposadr")
        self.sites = [self._site("left_foot"), self._site("right_foot")]
        self.imu_site = self._site("imu_in_pelvis")
        self.jacp = [np.zeros((3, self.model.nv)) for _ in range(2)]
        self.jacr = [np.zeros((3, self.model.nv)) for _ in range(2)]

    def _addresses(self, names, attribute):
        table = getattr(self.model, attribute)
        return np.array([table[mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, name)] for name in names], dtype=int)

    def _site(self, name):
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)

    def _home(self):
        q = np.zeros(12)
        for side in (0, 6):
            q[side] = -0.25
            q[side + 3] = 0.52
            q[side + 4] = -0.25
        return q

    def _set_model(self, base, rotation, leg_q):
        d = self.data
        d.qpos[:] = 0.0
        d.qpos[:3] = base
        d.qpos[3:7] = rot_to_quat(rotation)
        d.qpos[self.leg_qpos_adr] = leg_q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)

    def _solve_legs(self, base, rotation, foot_position, foot_rotation, initial):
        q = initial.copy()
        for _ in range(12):
            self._set_model(base, rotation, q)
            error = []
            blocks = []
            for i, site in enumerate(self.sites):
                mujoco.mj_jacSite(self.model, self.data, self.jacp[i], self.jacr[i], site)
                error.append(np.r_[
                    foot_position[i] - self.data.site_xpos[site],
                    so3_log(foot_rotation[i] @ self.data.site_xmat[site].reshape(3, 3).T),
                ])
                blocks.append(np.vstack([self.jacp[i][:, self.dof_adr],
                                         self.jacr[i][:, self.dof_adr]]))
            residual = np.concatenate(error)
            if np.linalg.norm(residual) < 2e-8:
                break
            jacobian = np.zeros((12, 12))
            jacobian[:6, :6] = blocks[0][:, :6]
            jacobian[6:, 6:] = blocks[1][:, 6:]
            damping = 2e-6 * np.eye(12)
            delta = np.linalg.solve(jacobian.T @ jacobian + damping, jacobian.T @ residual)
            q += np.clip(delta, -0.35, 0.35)
        self._set_model(base, rotation, q)
        return q

    def generate(self):
        count = int(round(self.duration / self.dt)) + 1
        times = np.arange(count) * self.dt
        base = np.zeros((count, 3))
        rotation = np.zeros((count, 3, 3))
        joints = np.zeros((count, 12))
        feet = np.zeros((count, 2, 3))
        contacts = np.ones((count, 2), dtype=bool)
        leg_q = self._home()
        initial_base = np.array([0.0, 0.0, 0.735])
        identity = np.eye(3)
        self._set_model(initial_base, identity, leg_q)
        anchors = np.stack([self.data.site_xpos[site].copy() for site in self.sites])
        ground = anchors[:, 2].copy()
        starts = anchors.copy()
        targets = anchors.copy()
        swinging = np.zeros(2, dtype=bool)
        for k, stamp in enumerate(times):
            walk_time = max(0.0, stamp - 0.8)
            x = self.speed * walk_time
            yaw = 0.10 * np.sin(0.45 * walk_time)
            r = so3_exp(np.array([0.0, 0.0, yaw]))
            base[k] = [x, 0.025 * np.sin(2.0 * np.pi * walk_time / self.period),
                       initial_base[2] + 0.008 * np.sin(4.0 * np.pi * walk_time / self.period)]
            rotation[k] = r
            for i in range(2):
                phase = ((walk_time / self.period) + 0.5 * i) % 1.0
                swing = walk_time > 0.0 and phase >= 0.60
                if swing and not swinging[i]:
                    starts[i] = anchors[i]
                    targets[i] = anchors[i]
                    targets[i, 0] = x + self.speed * self.period * 0.55
                if not swing and swinging[i]:
                    anchors[i] = targets[i]
                swinging[i] = swing
                contacts[k, i] = not swing
                if swing:
                    u = (phase - 0.60) / 0.40
                    feet[k, i] = starts[i] + (targets[i] - starts[i]) * _smoothstep(u)
                    feet[k, i, 2] = ground[i] + 0.065 * np.sin(np.pi * u)
                else:
                    feet[k, i] = anchors[i]
                    if self.slip and i == 0 and 4.0 <= stamp <= 5.2:
                        u = (stamp - 4.0) / 1.2
                        feet[k, i, 0] += 0.055 * np.sin(np.pi * u) ** 2
            leg_q = self._solve_legs(base[k], r, feet[k], np.stack([identity, identity]), leg_q)
            joints[k] = leg_q

        dq = np.gradient(joints, self.dt, axis=0, edge_order=2)
        velocity = np.gradient(base, self.dt, axis=0, edge_order=2)
        acceleration = np.gradient(velocity, self.dt, axis=0, edge_order=2)
        omega = np.zeros((count, 3))
        for k in range(count):
            before, after = max(0, k - 1), min(count - 1, k + 1)
            omega[k] = so3_log(rotation[before].T @ rotation[after]) / ((after - before) * self.dt)
        alpha = np.gradient(omega, self.dt, axis=0, edge_order=2)
        self._set_model(initial_base, identity, self._home())
        imu_offset = self.data.site_xpos[self.imu_site].copy()
        imu_rotation = self.data.site_xmat[self.imu_site].reshape(3, 3).copy()
        gravity = np.array([0.0, 0.0, -9.81])
        samples = []
        full_q = np.zeros(29)
        for k in range(count):
            full_q[:12] = joints[k]
            rotational_acc = (np.cross(alpha[k], imu_offset)
                              + np.cross(omega[k], np.cross(omega[k], imu_offset)))
            specific_base = rotation[k].T @ (acceleration[k] - gravity) + rotational_acc
            quat = rot_to_quat(rotation[k] @ imu_rotation)
            samples.append(SensorSample(
                times[k], full_q.copy(), np.r_[dq[k], np.zeros(17)],
                imu_rotation.T @ omega[k], imu_rotation.T @ specific_base, quat,
                contacts[k].astype(float),
            ))
        return samples, base, contacts


def validate(duration=12.0, dt=0.004, speed=0.24, slip=False,
             external_contact=False, use_quaternion=False, output=None):
    simulation = SyntheticG1Walk(duration=duration, dt=dt, speed=speed, slip=slip)
    samples, truth, _ = simulation.generate()
    config = OdometryConfig(orientation_noise=0.08 if use_quaternion else 0.0)
    estimator = LegOdometry(config=config)
    positions = []
    times = []
    writer = TrajectoryWriter(output) if output else None
    try:
        for sample in samples:
            if not external_contact:
                sample.contact = None
            started = time.perf_counter()
            state = estimator.update(sample)
            times.append(time.perf_counter() - started)
            positions.append(state.position.copy())
            if writer:
                writer.write(state)
    finally:
        if writer:
            writer.close()
    positions = np.asarray(positions)
    error = positions - truth
    error -= error[0]
    norms = np.linalg.norm(error, axis=1)
    return {
        "frames": len(samples),
        "duration_s": float(samples[-1].stamp),
        "position_rmse_m": float(np.sqrt(np.mean(norms ** 2))),
        "position_final_error_m": float(norms[-1]),
        "position_max_error_m": float(norms.max()),
        "horizontal_rmse_m": float(np.sqrt(np.mean(np.sum(error[:, :2] ** 2, axis=1)))),
        "update_us_mean": float(np.mean(times) * 1e6),
        "update_us_p95": float(np.percentile(times, 95) * 1e6),
        "contact_mode": "external" if external_contact else "kinematic",
        "slip_injected": slip,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="用带真值的 G1 运动学步行验证腿部里程计")
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument("--dt", type=float, default=0.004)
    parser.add_argument("--speed", type=float, default=0.24)
    parser.add_argument("--slip", action="store_true")
    parser.add_argument("--external-contact", action="store_true")
    parser.add_argument("--use-quaternion", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    result = validate(args.duration, args.dt, args.speed, args.slip,
                      args.external_contact, args.use_quaternion, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
