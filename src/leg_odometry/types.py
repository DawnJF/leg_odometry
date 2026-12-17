from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class SensorSample:
    stamp: float
    q: np.ndarray
    dq: np.ndarray
    gyro: np.ndarray
    acc: np.ndarray
    quat: np.ndarray | None = None
    contact: np.ndarray | tuple[float, float] | None = None
    tick: int | None = None


@dataclass(slots=True)
class OdometryState:
    stamp: float
    position: np.ndarray
    velocity: np.ndarray
    quat: np.ndarray
    gyro_bias: np.ndarray
    acc_bias: np.ndarray
    contact_probability: np.ndarray
    contact: np.ndarray
    contact_recovery: np.ndarray
    slip_probability: np.ndarray
    foot_position: np.ndarray
    position_std: np.ndarray
    update_nis: np.ndarray

    def copy(self) -> "OdometryState":
        return OdometryState(
            self.stamp,
            self.position.copy(), self.velocity.copy(), self.quat.copy(),
            self.gyro_bias.copy(), self.acc_bias.copy(),
            self.contact_probability.copy(), self.contact.copy(), self.contact_recovery.copy(),
            self.slip_probability.copy(), self.foot_position.copy(),
            self.position_std.copy(), self.update_nis.copy(),
        )


@dataclass(slots=True)
class UpdateDiagnostics:
    nis: float = 0.0
    noise_inflation: float = 1.0
