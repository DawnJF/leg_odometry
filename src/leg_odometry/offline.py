from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .config import OdometryConfig
from .odometry import LegOdometry
from .trajectory_io import TrajectoryWriter, load_recording
from .web_ui import WebUiServer, parse_web_ui


def run(input_path, output_path, model_path=None, config_path=None, web_ui=None):
    samples, truth = load_recording(input_path)
    if not samples:
        raise ValueError("输入没有传感器帧")
    estimator = LegOdometry(model_path, OdometryConfig.from_toml(config_path))
    positions = []
    stamps = []
    elapsed = []
    with TrajectoryWriter(output_path) as writer:
        for sample in samples:
            started = time.perf_counter()
            state = estimator.update(sample)
            elapsed.append(time.perf_counter() - started)
            writer.write(state)
            if web_ui is not None:
                web_ui.broadcast(state)
            positions.append(state.position.copy())
            stamps.append(state.stamp)
    positions = np.asarray(positions)
    summary = {
        "frames": len(samples),
        "duration_s": float(stamps[-1] - stamps[0]),
        "update_us_mean": float(np.mean(elapsed) * 1e6),
        "update_us_p95": float(np.percentile(elapsed, 95) * 1e6),
        "distance_m": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
        "endpoint_horizontal_m": float(np.linalg.norm((positions[-1] - positions[0])[:2])),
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
    parser.add_argument("--web-ui", metavar="HOST[:PORT]", type=parse_web_ui,
                        help="启动前端页面并推送回放路径；例如 0.0.0.0:8080")
    parser.add_argument("--keep-open", action="store_true",
                        help="回放结束后保持 Web 页面，按 Ctrl+C 退出")
    args = parser.parse_args(argv)
    if args.keep_open and not args.web_ui:
        parser.error("--keep-open 需要同时指定 --web-ui")
    web_ui = None
    if args.web_ui:
        host, port = args.web_ui
        web_ui = WebUiServer(host, port)
        print(f"leg_odometry web UI: {web_ui.url}", flush=True)
    try:
        summary = run(args.input, args.output, args.model, args.config, web_ui=web_ui)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if args.keep_open:
            print("回放完成，Web 页面保持开放；按 Ctrl+C 退出。", flush=True)
            while True:
                time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError) as exc:
        parser.exit(1, f"leg_odometry: {exc}\n")
    finally:
        if web_ui is not None:
            web_ui.close()


if __name__ == "__main__":
    main()
