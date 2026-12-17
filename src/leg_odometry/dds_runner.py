from __future__ import annotations

import argparse
from pathlib import Path
import queue
import threading
import time

import numpy as np

from .config import OdometryConfig, resolve_config
from .odometry import LegOdometry
from .trajectory_io import RawSensorWriter, TrajectoryWriter
from .types import SensorSample
from .web_ui import WebUiServer, parse_web_ui


class AsyncCsvLogger:
    def __init__(self, output, raw_output):
        self.writer = TrajectoryWriter(output) if output else None
        self.raw_writer = RawSensorWriter(raw_output) if raw_output else None
        self.queue = queue.Queue(maxsize=4096)
        self.error = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="odometry-csv", daemon=False)
        self._thread.start()

    @property
    def queue_size(self):
        return self.queue.qsize()

    def put_raw(self, sample, tick):
        self._put(("raw", sample, tick))

    def put_state(self, state):
        self._put(("state", state, 0))

    def _put(self, item):
        if self._closed:
            raise RuntimeError("CSV 记录器已关闭")
        if self.error:
            raise RuntimeError(f"CSV 写入失败：{self.error}")
        try:
            self.queue.put_nowait(item)
        except queue.Full as exc:
            raise RuntimeError("CSV 写入队列已满，请检查磁盘写入速度") from exc

    def _run(self):
        while True:
            kind, value, tick = self.queue.get()
            if kind == "close":
                return
            try:
                if kind == "raw":
                    self.raw_writer.write(value, tick)
                else:
                    self.writer.write(value)
            except Exception as exc:
                self.error = exc

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.queue.put(("close", None, 0))
        self._thread.join()
        if self.writer:
            self.writer.close()
        if self.raw_writer:
            self.raw_writer.close()
        if self.error:
            raise RuntimeError(f"CSV 写入失败：{self.error}")


class DdsOdometry:
    def __init__(self, args):
        try:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
            from unitree_sdk2py.utils.crc import CRC
        except ImportError as exc:
            raise RuntimeError("真机 DDS 需要安装 unitree_sdk2py") from exc
        ChannelFactoryInitialize(args.domain, args.net)
        self.crc = CRC()
        self.estimator = LegOdometry(
            args.model, OdometryConfig.from_toml(resolve_config(args.config)))
        raw_output = args.raw_output
        if raw_output is None and args.output:
            output = Path(args.output)
            raw_output = output.with_name(f"{output.stem}_raw{output.suffix or '.csv'}")
        self.logger = AsyncCsvLogger(args.output, raw_output) if args.output else None
        self.web_ui = None
        if args.web_ui:
            host, port = args.web_ui
            self.web_ui = WebUiServer(host, port)
            print(f"leg_odometry web UI: {self.web_ui.url}", flush=True)
        self.last_tick = None
        self.last_print = 0.0
        self.error = None
        self.frames = 0
        self._lock = threading.Lock()
        self._closed = False
        self.subscriber = ChannelSubscriber(args.topic, LowState_)
        self.subscriber.Init(self._on_state, 32)

    def _on_state(self, msg):
        with self._lock:
            if not self._closed:
                self._process_state(msg)

    def _process_state(self, msg):
        try:
            tick = int(msg.tick)
            if tick == self.last_tick or self.crc.Crc(msg) != msg.crc:
                return
            self.last_tick = tick
            motors = msg.motor_state[:29]
            sample = SensorSample(
                stamp=time.perf_counter(),
                q=np.array([motor.q for motor in motors], dtype=float),
                dq=np.array([motor.dq for motor in motors], dtype=float),
                gyro=np.asarray(msg.imu_state.gyroscope, dtype=float),
                acc=np.asarray(msg.imu_state.accelerometer, dtype=float),
                quat=np.asarray(msg.imu_state.quaternion, dtype=float),
                tick=tick,
            )
            if self.logger:
                self.logger.put_raw(sample, tick)
            state = self.estimator.update(sample)
            if self.logger:
                self.logger.put_state(state)
            if self.web_ui:
                self.web_ui.broadcast(state)
            self.frames += 1
            now = time.perf_counter()
            if now - self.last_print >= 1.0:
                p = state.position
                print(f"odometry p=[{p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}] m "
                      f"contact={state.contact.astype(int).tolist()} "
                      f"recovery={state.contact_recovery.astype(int).tolist()} "
                      f"queue={self.logger.queue_size if self.logger else 0} "
                      f"update={self.estimator.last_update_seconds * 1e6:.0f} us", flush=True)
                self.last_print = now
        except Exception as exc:
            self.error = exc

    def close(self):
        with self._lock:
            self._closed = True
            if self.logger:
                self.logger.close()
            if self.web_ui:
                self.web_ui.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="G1 rt/lowstate 在线腿部里程计（只订阅，不发送控制命令）")
    parser.add_argument("--net", required=True, help="连接 G1 的网卡，如 eth0")
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--topic", default="rt/lowstate")
    parser.add_argument("--output", default="leg_odometry_trajectory.csv")
    parser.add_argument("--raw-output", help="原始传感器 CSV，默认是 <output>_raw.csv")
    parser.add_argument("--model")
    parser.add_argument("--config")
    parser.add_argument("--seconds", type=float, default=0.0, help="0 表示持续运行")
    parser.add_argument("--web-ui", metavar="HOST[:PORT]", type=parse_web_ui,
                        help="启动前端页面并推送实时路径；例如 192.168.123.10:8080 或 0.0.0.0:8080")
    args = parser.parse_args(argv)
    try:
        runner = DdsOdometry(args)
    except (RuntimeError, OSError, ValueError) as exc:
        parser.exit(1, f"leg_odometry DDS: {exc}\n")
    started = time.perf_counter()
    try:
        while not args.seconds or time.perf_counter() - started < args.seconds:
            error = runner.error or (runner.logger.error if runner.logger else None)
            if error:
                raise error
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        runner.close()


if __name__ == "__main__":
    main()
