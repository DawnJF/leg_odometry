from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .types import OdometryState, SensorSample


RAW_HEADER = (
    ["stamp", "tick"]
    + [f"q_{i}" for i in range(29)] + [f"dq_{i}" for i in range(29)]
    + [f"gyro_{i}" for i in range(3)] + [f"acc_{i}" for i in range(3)]
    + [f"quat_{i}" for i in range(4)] + ["contact_0", "contact_1"]
)

HEADER = [
    "stamp", "x", "y", "z", "qw", "qx", "qy", "qz", "vx", "vy", "vz",
    "gyro_bias_x", "gyro_bias_y", "gyro_bias_z", "acc_bias_x", "acc_bias_y", "acc_bias_z",
    "left_contact", "right_contact", "left_contact_probability", "right_contact_probability",
    "left_contact_recovery", "right_contact_recovery",
    "left_slip_probability", "right_slip_probability", "position_std_x", "position_std_y",
    "position_std_z", "left_nis", "right_nis", "left_foot_x", "left_foot_y", "left_foot_z",
    "right_foot_x", "right_foot_y", "right_foot_z",
]


def state_row(state: OdometryState) -> list[float]:
    return [
        state.stamp, *state.position, *state.quat, *state.velocity,
        *state.gyro_bias, *state.acc_bias, *state.contact.astype(float),
        *state.contact_probability, *state.contact_recovery.astype(float),
        *state.slip_probability, *state.position_std,
        *state.update_nis, *state.foot_position[0], *state.foot_position[1],
    ]


class TrajectoryWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._stream)
        self._writer.writerow(HEADER)
        self.rows = 0

    def write(self, state: OdometryState) -> None:
        row = state_row(state)
        self._writer.writerow([f"{row[0]:.17g}", *[f"{value:.10g}" for value in row[1:]]])
        self.rows += 1
        if self.rows % 100 == 0:
            self._stream.flush()

    def flush(self) -> None:
        self._stream.flush()

    def close(self) -> None:
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class RawSensorWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._stream)
        self._writer.writerow(RAW_HEADER)
        self.rows = 0

    def write(self, sample: SensorSample, tick: int = 0) -> None:
        q = np.asarray(sample.q, dtype=float)
        dq = np.asarray(sample.dq, dtype=float)
        if len(q) != 29 or len(dq) != 29:
            raise ValueError("DDS 原始记录要求 29 维 G1 q/dq")
        quat = np.full(4, np.nan) if sample.quat is None else sample.quat
        contact = np.full(2, np.nan) if sample.contact is None else sample.contact
        row = [sample.stamp, tick, *q, *dq, *sample.gyro, *sample.acc, *quat, *contact]
        self._writer.writerow([f"{row[0]:.17g}", str(tick),
                               *[f"{float(value):.10g}" for value in row[2:]]])
        self.rows += 1
        if self.rows % 100 == 0:
            self._stream.flush()

    def close(self) -> None:
        self._stream.close()


def _matrix(data, prefix: str, count: int, rows: int, required=True):
    if prefix in data:
        value = np.asarray(data[prefix], dtype=float)
        if value.shape != (rows, count):
            raise ValueError(f"{prefix} 形状应为 {(rows, count)}，实际 {value.shape}")
        return value
    names = [f"{prefix}_{i}" for i in range(count)]
    if all(name in data for name in names):
        return np.column_stack([data[name] for name in names]).astype(float)
    if required:
        raise ValueError(f"输入缺少 {prefix}（矩阵列）或 {prefix}_0...{prefix}_{count - 1}")
    return None


def load_recording(path: str | Path):
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path) as archive:
            data = {name: archive[name].copy() for name in archive.files}
    elif path.suffix.lower() == ".csv":
        table = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
        data = {name: np.atleast_1d(table[name]) for name in table.dtype.names}
    else:
        raise ValueError("输入格式必须是 NPZ 或 CSV")
    time_key = next((key for key in ("stamp", "time", "t") if key in data), None)
    if time_key is None:
        raise ValueError("输入缺少 stamp/time/t 时间列")
    stamps = np.asarray(data[time_key], dtype=float)
    ticks = np.asarray(data["tick"], dtype=np.int64) if "tick" in data else None
    rows = len(stamps)
    if "q" in data:
        q = np.asarray(data["q"], dtype=float)
        if q.ndim != 2 or q.shape[0] != rows or q.shape[1] not in (12, 29):
            raise ValueError("q 必须是 N×12 或 N×29 矩阵")
    else:
        q = _matrix(data, "q", 29, rows, required=False)
        if q is None:
            q = _matrix(data, "q", 12, rows)
    dq = _matrix(data, "dq", q.shape[1], rows)
    gyro = _matrix(data, "gyro", 3, rows)
    acc = _matrix(data, "acc", 3, rows)
    quat = _matrix(data, "quat", 4, rows, required=False)
    contact = _matrix(data, "contact", 2, rows, required=False)
    truth = _matrix(data, "truth_position", 3, rows, required=False)
    if truth is None and all(name in data for name in ("truth_x", "truth_y", "truth_z")):
        truth = np.column_stack([data["truth_x"], data["truth_y"], data["truth_z"]])
    samples = []
    for i in range(rows):
        quat_i = None if quat is None or not np.all(np.isfinite(quat[i])) else quat[i]
        contact_i = None if contact is None or not np.all(np.isfinite(contact[i])) else contact[i]
        samples.append(SensorSample(
            float(stamps[i]), q[i], dq[i], gyro[i], acc[i], quat_i, contact_i,
            None if ticks is None else int(ticks[i]),
        ))
    return samples, truth
