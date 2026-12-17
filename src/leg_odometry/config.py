from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
import tomllib

import numpy as np


PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE_DIR / "resources/g1.toml"


def resolve_config(path: str | Path | None) -> Path:
    if path is None:
        return DEFAULT_CONFIG
    requested = Path(path).expanduser()
    candidates = (requested, PACKAGE_DIR / "resources" / requested,
                  PACKAGE_DIR / "resources" / requested.name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ValueError(f"找不到配置文件 {requested}")


@dataclass(slots=True)
class OdometryConfig:
    gravity: float = 9.81
    gyro_noise: float = 0.008
    acc_noise: float = 0.30
    gyro_bias_noise: float = 0.0005
    acc_bias_noise: float = 0.008
    joint_noise: float = 0.0015
    contact_noise: float = 0.006
    contact_velocity_noise: float = 0.06
    contact_velocity_evidence_hz: float = 25.0
    contact_velocity_nis_gate: float = 16.27
    stationary_velocity_noise: float = 0.02
    stationary_gyro_threshold: float = 0.035
    stationary_joint_speed_threshold: float = 0.08
    stationary_hold_time: float = 0.25
    orientation_noise: float = 0.08
    initial_orientation_std: float = 0.03
    initial_velocity_std: float = 0.10
    initial_position_std: float = 0.02
    initial_gyro_bias_std: float = 0.03
    initial_acc_bias_std: float = 0.20
    initial_foot_std: float = 0.01
    touchdown_foot_std: float = 0.02
    angular_accel_tau: float = 0.03
    max_predict_dt: float = 0.01
    max_sensor_gap: float = 0.50
    contact_on_probability: float = 0.72
    contact_off_probability: float = 0.28
    contact_stance_time: float = 0.65
    contact_swing_time: float = 0.42
    contact_height_sigma: float = 0.018
    contact_swing_height: float = 0.075
    contact_swing_height_sigma: float = 0.045
    contact_speed_sigma: float = 0.075
    contact_swing_speed: float = 0.45
    contact_swing_speed_sigma: float = 0.30
    contact_evidence_hz: float = 25.0
    contact_speed_evidence: float = 0.15
    contact_min_stance_time: float = 0.12
    contact_min_swing_time: float = 0.08
    max_swing_time: float = 0.90
    max_airborne_time: float = 0.08
    slip_speed_threshold: float = 0.09
    slip_noise_gain: float = 24.0
    nis_gate: float = 100.0
    max_noise_inflation: float = 10.0

    def validate(self) -> "OdometryConfig":
        for field in fields(self):
            value = getattr(self, field.name)
            if not np.isfinite(value):
                raise ValueError(f"配置 {field.name} 必须为有限数")
            if field.name not in ("orientation_noise", "slip_noise_gain", "contact_velocity_noise") and value <= 0.0:
                raise ValueError(f"配置 {field.name} 必须大于 0")
        if self.orientation_noise < 0.0:
            raise ValueError("orientation_noise 不能为负；设为 0 可关闭四元数修正")
        if self.slip_noise_gain < 0.0:
            raise ValueError("slip_noise_gain 不能为负；设为 0 可关闭速度自适应")
        if self.contact_velocity_noise < 0.0:
            raise ValueError("contact_velocity_noise 不能为负；设为 0 可关闭接触速度修正")
        if not 0.0 < self.contact_off_probability < self.contact_on_probability < 1.0:
            raise ValueError("接触概率门限必须满足 0 < off < on < 1")
        if self.nis_gate <= 0.0 or self.max_noise_inflation < 1.0:
            raise ValueError("滑移门限配置无效")
        return self

    def with_updates(self, **updates) -> "OdometryConfig":
        return replace(self, **updates).validate()

    @classmethod
    def from_toml(cls, path: str | Path | None) -> "OdometryConfig":
        with resolve_config(path).open("rb") as stream:
            raw = tomllib.load(stream)
        values = {}
        for key, value in raw.items():
            if isinstance(value, dict):
                values.update(value)
            else:
                values[key] = value
        names = {field.name for field in fields(cls)}
        unknown = sorted(set(values) - names)
        if unknown:
            raise ValueError(f"未知里程计配置：{', '.join(unknown)}")
        return cls(**values).validate()
