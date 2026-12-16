from __future__ import annotations

import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(v, dtype=float)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def so3_exp(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    theta2 = float(v @ v)
    k = skew(v)
    a = k @ k
    if theta2 < 1e-12:
        return np.eye(3) + k + 0.5 * (k @ k) + (1.0 / 24.0) * (k @ k @ k @ k)
    theta = np.sqrt(theta2)
    return np.eye(3) + (np.sin(theta) / theta) * k + ((1.0 - np.cos(theta)) / theta2) * a


def so3_log(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    trace = np.clip((np.trace(r) - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(trace))
    if theta < 1e-7:
        return 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if np.pi - theta < 1e-5:
        sym = 0.5 * (r + np.eye(3))
        axis = np.sqrt(np.maximum(np.diag(sym), 0.0))
        k = int(np.argmax(axis))
        if axis[k] < 1e-8:
            return np.zeros(3)
        axis = sym[:, k] / axis[k]
        axis /= np.linalg.norm(axis)
        return theta * axis
    return theta / (2.0 * np.sin(theta)) * np.array(
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]
    )


def quat_to_rot(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=float)
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        raise ValueError("IMU 四元数范数为 0")
    w, x, y, z = q / norm
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])


def rot_to_quat(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    trace = float(np.trace(r))
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = np.array([0.25 * s, (r[2, 1] - r[1, 2]) / s,
                      (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
    else:
        k = int(np.argmax(np.diag(r)))
        i, j = (k + 1) % 3, (k + 2) % 3
        s = 2.0 * np.sqrt(max(1.0 + r[k, k] - r[i, i] - r[j, j], 1e-16))
        q = np.empty(4)
        q[0] = (r[j, i] - r[i, j]) / s
        q[k + 1] = 0.25 * s
        q[i + 1] = (r[i, k] + r[k, i]) / s
        q[j + 1] = (r[j, k] + r[k, j]) / s
    q /= np.linalg.norm(q)
    return q if q[0] >= 0.0 else -q


def rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    a = np.asarray(source, dtype=float)
    b = np.asarray(target, dtype=float)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    cross = np.cross(a, b)
    dot = float(np.clip(a @ b, -1.0, 1.0))
    if dot < -1.0 + 1e-10:
        axis = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-8:
            axis = np.cross(a, np.array([0.0, 1.0, 0.0]))
        axis /= np.linalg.norm(axis)
        return so3_exp(np.pi * axis)
    return so3_exp(np.arccos(dot) * cross / max(np.linalg.norm(cross), 1e-16))
