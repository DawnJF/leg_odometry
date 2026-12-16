from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


LEG_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_pitch_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_pitch_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]
G1_JOINTS = LEG_JOINTS + [
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_pitch_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_pitch_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
_MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = _MODULE_DIR / "resources/g1_kinematics.xml"


@dataclass(slots=True)
class FootKinematics:
    position: np.ndarray
    jacobian: np.ndarray
    rotation: np.ndarray


class G1Kinematics:
    def __init__(self, model_path: str | Path | None = None):
        self.model_path = Path(model_path).expanduser() if model_path else DEFAULT_MODEL
        if not self.model_path.is_file():
            raise ValueError(f"找不到 G1 运动学模型 {self.model_path}；请保持 g1_kinematics.xml 与本脚本同目录")
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        self.leg_qpos = self._addresses(LEG_JOINTS, "jnt_qposadr")
        self.leg_dof = self._addresses(LEG_JOINTS, "jnt_dofadr")
        self.leg_in_full = np.arange(12)
        self.sites = [self._site("left_foot"), self._site("right_foot")]
        self.imu_site = self._site("imu_in_pelvis")
        self._jac = [np.zeros((3, self.model.nv)) for _ in range(2)]
        mujoco.mj_kinematics(self.model, self.data)
        self.imu_offset = self.data.site_xpos[self.imu_site].copy()
        self.imu_rotation = self.data.site_xmat[self.imu_site].reshape(3, 3).copy()

    def _addresses(self, names, attribute) -> np.ndarray:
        values = getattr(self.model, attribute)
        result = []
        for name in names:
            joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint < 0:
                raise ValueError(f"G1 模型缺少关节 {name}")
            result.append(values[joint])
        return np.asarray(result, dtype=int)

    def _site(self, name: str) -> int:
        site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        if site < 0:
            raise ValueError(f"G1 模型缺少 site {name}")
        return int(site)

    def _validate(self, values: np.ndarray, name: str) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or len(values) not in (12, 29) or not np.all(np.isfinite(values)):
            raise ValueError(f"{name} 必须是有限的 12 维腿部或 29 维 G1 关节数组")
        return values

    def update(self, q: np.ndarray) -> tuple[FootKinematics, FootKinematics]:
        q = self._validate(q, "q")
        self.data.qpos[self.leg_qpos] = q[:12]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        frames = []
        for i, site in enumerate(self.sites):
            jac = self._jac[i]
            jac.fill(0.0)
            mujoco.mj_jacSite(self.model, self.data, jac, None, site)
            frames.append(FootKinematics(
                self.data.site_xpos[site].copy(),
                jac[:, self.leg_dof].copy(),
                self.data.site_xmat[site].reshape(3, 3).copy(),
            ))
        return frames[0], frames[1]

    def leg_velocity(self, dq: np.ndarray) -> np.ndarray:
        dq = self._validate(dq, "dq")
        return dq if len(dq) == 12 else dq[self.leg_in_full]

    def base_rotation_from_imu(self, quat: np.ndarray) -> np.ndarray:
        from .math3d import quat_to_rot
        return quat_to_rot(quat) @ self.imu_rotation.T

    def imu_to_base(self, gyro: np.ndarray, acc: np.ndarray):
        gyro = np.asarray(gyro, dtype=float)
        acc = np.asarray(acc, dtype=float)
        if gyro.shape != (3,) or acc.shape != (3,) or not np.all(np.isfinite(np.r_[gyro, acc])):
            raise ValueError("gyro 和 acc 必须是有限的 3 维数组")
        return self.imu_rotation @ gyro, self.imu_rotation @ acc
