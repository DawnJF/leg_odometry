from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .config import OdometryConfig
from .odometry import LegOdometry
from .trajectory_io import TrajectoryWriter, load_recording


def run(input_path, output_path, model_path=None, config_path=None):
    samples, truth = load_recording(input_path)
    if not samples:
        raise ValueError("输入没有传感器帧")
    estimator = LegOdometry(model_path, OdometryConfig.from_toml(config_path))
    positions = []
    elapsed = []
    with TrajectoryWriter(output_path) as writer:
        for sample in samples:
            started = time.perf_counter()
            state = estimator.update(sample)
            elapsed.append(time.perf_counter() - started)
            writer.write(state)
            positions.append(state.position.copy())
    positions = np.asarray(positions)
    summary = {
        "frames": len(samples),
        "duration_s": float(samples[-1].stamp - samples[0].stamp),
        "update_us_mean": float(np.mean(elapsed) * 1e6),
        "update_us_p95": float(np.percentile(elapsed, 95) * 1e6),
        "distance_m": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
        "output": str(Path(output_path)),
    }
    if truth is not None:
        error = positions - truth
        error -= error[0]
        norm = np.linalg.norm(error, axis=1)
        summary.update({
            "position_rmse_m": float(np.sqrt(np.mean(norm ** 2))),
            "position_final_error_m": float(norm[-1]),
            "position_max_error_m": float(norm.max()),
        })
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="G1 IMU/关节腿部里程计离线回放")
    parser.add_argument("--input", required=True, help="NPZ 或 CSV 传感器记录")
    parser.add_argument("--output", required=True, help="输出轨迹 CSV")
    parser.add_argument("--model", help="G1 MuJoCo XML，默认使用仓库模型")
    parser.add_argument("--config", help="TOML 参数文件，默认内置参数")
    args = parser.parse_args(argv)
    try:
        summary = run(args.input, args.output, args.model, args.config)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"leg_odometry: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
