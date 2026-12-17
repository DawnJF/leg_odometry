import os
import http.client
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from leg_odometry.config import OdometryConfig, resolve_config
from leg_odometry.contact import KinematicContactEstimator
from leg_odometry.dds_runner import AsyncCsvLogger
from leg_odometry.filter import ContactInvariantEKF
from leg_odometry.kinematics import G1Kinematics
from leg_odometry.math3d import quat_to_rot, rot_to_quat, so3_exp, so3_log
from leg_odometry.odometry import LegOdometry
from leg_odometry.types import SensorSample
from leg_odometry.offline import run
from leg_odometry.trajectory_io import RawSensorWriter, load_recording
from leg_odometry.validation import SyntheticG1Walk
from leg_odometry.web_ui import WebUiServer


class RotationTest(unittest.TestCase):
    def test_rotation_and_quaternion_round_trip(self):
        rng = np.random.default_rng(4)
        vectors = rng.normal(size=(30, 3))
        vectors = np.vstack([vectors, [0.0, 0.0, 0.0], [0.0, 0.0, np.pi]])
        for vector in vectors:
            rotation = so3_exp(vector)
            np.testing.assert_allclose(so3_exp(so3_log(rotation)), rotation, atol=2e-6)
            np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
            np.testing.assert_allclose(
                quat_to_rot(rot_to_quat(rotation)), rotation, atol=1e-10
            )
        np.testing.assert_allclose(
            so3_log(so3_exp([0.1, -0.2, 0.3])), [0.1, -0.2, 0.3], atol=1e-12
        )


class FilterTest(unittest.TestCase):
    def test_contact_update_corrects_position_in_right_direction(self):
        config = OdometryConfig(orientation_noise=0.0)
        f = ContactInvariantEKF(config)
        f.initialize(
            np.eye(3), [0.1, 0.0, 0.7], np.zeros(3), [[0.0, 0.0, 0.0], [0.0, -0.2, 0.0]]
        )
        f.covariance[:3, :] = 0.0
        f.covariance[:, :3] = 0.0
        for _ in range(40):
            f.update_contact(0, np.array([0.0, 0.0, -0.7]), np.zeros((3, 12)), 1.0, 0.0)
        self.assertLess(abs(f.position[0] - f.feet[0, 0]), 1e-3)
        self.assertAlmostEqual(f.position[2] - f.feet[0, 2], 0.7, places=3)

    def test_contact_velocity_update_corrects_velocity_toward_zero(self):
        config = OdometryConfig(orientation_noise=0.0)
        f = ContactInvariantEKF(config)
        f.initialize(np.eye(3), np.zeros(3), np.zeros(3), np.zeros((2, 3)))
        f.velocity = np.array([0.2, -0.1, 0.05])
        for _ in range(40):
            f.update_contact_velocity(np.zeros(3), 1.0, 0.01)
        self.assertLess(np.linalg.norm(f.velocity), 0.01)
        self.assertLess(f.velocity[0], 0.2)
        self.assertGreater(f.velocity[1], -0.1)

    def test_orientation_update_uses_world_error(self):
        config = OdometryConfig(orientation_noise=0.01)
        f = ContactInvariantEKF(config)
        initial = so3_exp([0.1, -0.2, 0.3])
        measured = so3_exp([0.12, -0.18, 0.25])
        f.initialize(initial, np.zeros(3), np.zeros(3), np.zeros((2, 3)))
        for _ in range(30):
            f.update_orientation(measured)
        self.assertLess(np.linalg.norm(so3_log(measured @ f.rotation.T)), 1e-3)
        np.testing.assert_allclose(f.rotation @ f.rotation.T, np.eye(3), atol=1e-12)


class ContactRecoveryTest(unittest.TestCase):
    def test_bad_contact_evidence_cannot_disable_support_forever(self):
        estimator = KinematicContactEstimator(OdometryConfig())
        recovered = False
        airborne = 0
        max_airborne = 0
        for _ in range(120):
            _, contacts, _, recovery = estimator.update(
                0.01, np.array([0.3, 0.3]), np.array([2.0, 2.0])
            )
            recovered |= bool(np.any(recovery))
            airborne = airborne + 1 if not np.any(contacts) else 0
            max_airborne = max(max_airborne, airborne)
        self.assertTrue(recovered)
        self.assertLessEqual(max_airborne, 9)

    def test_contact_transition_dwell_times(self):
        estimator = KinematicContactEstimator(
            OdometryConfig(contact_min_stance_time=0.05, contact_min_swing_time=0.04)
        )
        for _ in range(4):
            _, contacts, _, _ = estimator.update(
                0.01, np.zeros(2), np.zeros(2), external=np.zeros(2)
            )
        np.testing.assert_array_equal(contacts, [True, True])
        _, contacts, _, _ = estimator.update(
            0.01, np.zeros(2), np.zeros(2), external=np.zeros(2)
        )
        np.testing.assert_array_equal(contacts, [False, False])
        for _ in range(3):
            _, contacts, _, _ = estimator.update(
                0.01, np.zeros(2), np.zeros(2), external=np.ones(2)
            )
        np.testing.assert_array_equal(contacts, [False, False])
        _, contacts, rising, _ = estimator.update(
            0.01, np.zeros(2), np.zeros(2), external=np.ones(2)
        )
        np.testing.assert_array_equal(contacts, [True, True])
        np.testing.assert_array_equal(rising, [True, True])

    def test_external_contact_is_not_overridden(self):
        estimator = KinematicContactEstimator(OdometryConfig())
        for _ in range(120):
            _, contacts, _, recovery = estimator.update(
                0.01, np.zeros(2), np.zeros(2), external=np.zeros(2)
            )
        np.testing.assert_array_equal(contacts, [False, False])
        np.testing.assert_array_equal(recovery, [False, False])


class G1OdometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kinematics = G1Kinematics()
        cls.q29 = np.zeros(29)
        for side in (0, 6):
            cls.q29[side] = -0.25
            cls.q29[side + 3] = 0.52
            cls.q29[side + 4] = -0.25

    def sample(self, stamp, contact=(1.0, 1.0)):
        return SensorSample(
            stamp,
            self.q29.copy(),
            np.zeros(29),
            np.zeros(3),
            np.array([0.0, 0.0, 9.81]),
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.asarray(contact, dtype=float),
        )

    def test_site_jacobian_matches_finite_difference(self):
        frames = self.kinematics.update(self.q29)
        epsilon = 1e-6
        for joint in (0, 3, 8, 11):
            plus, minus = self.q29.copy(), self.q29.copy()
            plus[joint] += epsilon
            minus[joint] -= epsilon
            side = 0 if joint < 6 else 1
            p_plus = self.kinematics.update(plus)[side].position
            p_minus = self.kinematics.update(minus)[side].position
            numerical = (p_plus - p_minus) / (2.0 * epsilon)
            np.testing.assert_allclose(
                frames[side].jacobian[:, joint], numerical, atol=2e-6
            )

    def test_module_entry_and_packaged_config(self):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(PROJECT_ROOT / "src")
        result = subprocess.run(
            [sys.executable, "-m", "leg_odometry.dds_runner", "--help"],
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = PROJECT_ROOT / "src/leg_odometry/resources/g1.toml"
        self.assertEqual(resolve_config("g1.toml"), expected)

    def test_web_ui_serves_history_to_late_browser(self):
        estimator = LegOdometry()
        state = estimator.update(self.sample(0.0))
        server = WebUiServer("127.0.0.1", 0)
        connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=3)
        try:
            server.broadcast(state)
            connection.request("GET", "/")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertIn(b"<canvas", response.read())
            connection.request("GET", "/stream")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.fp.readline(), b"retry: 3000\n")
            self.assertEqual(response.fp.readline(), b"\n")
            self.assertTrue(response.fp.readline().startswith(b"data: "))
            response.close()
        finally:
            connection.close()
            server.close()

    def test_static_standing_does_not_drift(self):
        estimator = LegOdometry(config=OdometryConfig(orientation_noise=0.0))
        initial = estimator.update(self.sample(0.0)).position.copy()
        for k in range(1, 501):
            state = estimator.update(self.sample(k * 0.004))
        np.testing.assert_allclose(state.position, initial, atol=1e-9)
        np.testing.assert_allclose(state.velocity, 0.0, atol=1e-9)
        np.testing.assert_array_equal(state.contact, [True, True])
        self.assertTrue(
            np.all(np.linalg.eigvalsh(estimator.filter.covariance) > -1e-12)
        )

    def test_duplicate_timestamp_is_rejected(self):
        estimator = LegOdometry()
        estimator.update(self.sample(1.0))
        with self.assertRaisesRegex(ValueError, "递增"):
            estimator.update(self.sample(1.0))

    def test_robot_tick_drives_time_and_handles_wraparound(self):
        estimator = LegOdometry()
        first = self.sample(10.0)
        first.tick = 0xFFFFFFFE
        initial = estimator.update(first)
        second = self.sample(100.0)
        second.tick = 0
        state = estimator.update(second)
        self.assertAlmostEqual(state.stamp - initial.stamp, 0.002)
        third = self.sample(100.1)
        third.tick = 2
        state = estimator.update(third)
        self.assertAlmostEqual(state.stamp - initial.stamp, 0.004)

    def test_walking_with_autonomous_contact_detection(self):
        samples, truth, contacts = SyntheticG1Walk(duration=3.0, dt=0.01).generate()
        estimator = LegOdometry(config=OdometryConfig(orientation_noise=0.0))
        positions, detected = [], []
        for sample in samples:
            sample.contact = None
            state = estimator.update(sample)
            positions.append(state.position.copy())
            detected.append(state.contact.copy())
        error = np.asarray(positions) - truth
        error -= error[0]
        rmse = np.sqrt(np.mean(np.sum(error**2, axis=1)))
        self.assertLess(rmse, 0.015)
        moving = samples[-1].stamp >= 0.8
        accuracy = np.mean(np.asarray(detected)[moving] == contacts[moving])
        self.assertGreater(accuracy, 0.90)

    def test_slip_is_bounded_and_recovers(self):
        samples, truth, _ = SyntheticG1Walk(duration=7.0, dt=0.01, slip=True).generate()
        estimator = LegOdometry(config=OdometryConfig(orientation_noise=0.0))
        positions = []
        for sample in samples:
            sample.contact = None
            positions.append(estimator.update(sample).position.copy())
        error = np.asarray(positions) - truth
        error -= error[0]
        norms = np.linalg.norm(error, axis=1)
        self.assertLess(norms.max(), 0.09)
        self.assertLess(norms[-1], 0.04)

    def test_walking_with_sensor_noise_and_bias(self):
        samples, truth, _ = SyntheticG1Walk(duration=4.0, dt=0.008).generate()
        estimator = LegOdometry(config=OdometryConfig(orientation_noise=0.0))
        rng = np.random.default_rng(7)
        positions = []
        for k, sample in enumerate(samples):
            noisy = SensorSample(
                sample.stamp,
                sample.q + rng.normal(0.0, 0.0008, 29),
                sample.dq + rng.normal(0.0, 0.01, 29),
                sample.gyro + 0.002 + rng.normal(0.0, 0.002, 3),
                sample.acc + np.array([0.02, -0.01, 0.03]) + rng.normal(0.0, 0.03, 3),
                sample.quat if k == 0 else None,
                None,
            )
            positions.append(estimator.update(noisy).position.copy())
        error = np.asarray(positions) - truth
        error -= error[0]
        rmse = np.sqrt(np.mean(np.sum(error**2, axis=1)))
        self.assertLess(rmse, 0.02)

    def test_raw_sensor_csv_can_be_replayed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test_raw.csv"
            sample = self.sample(12.5)
            writer = RawSensorWriter(path)
            writer.write(sample, tick=42)
            automatic = self.sample(12.504)
            automatic.contact = None
            writer.write(automatic, tick=43)
            writer.close()
            samples, _ = load_recording(path)
            self.assertEqual(len(samples), 2)
            loaded = samples[0]
            self.assertEqual(loaded.stamp, 12.5)
            np.testing.assert_allclose(loaded.q, sample.q)
            np.testing.assert_allclose(loaded.dq, sample.dq)
            np.testing.assert_allclose(loaded.gyro, sample.gyro)
            np.testing.assert_allclose(loaded.acc, sample.acc)
            np.testing.assert_allclose(loaded.quat, sample.quat)
            np.testing.assert_allclose(loaded.contact, sample.contact)
            self.assertIsNone(samples[1].contact)
            summary = run(path, Path(directory) / "replayed.csv")
            self.assertEqual(summary["frames"], 2)

    def test_async_logger_drains_matching_raw_and_estimated_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "trajectory.csv"
            raw = Path(directory) / "trajectory_raw.csv"
            logger = AsyncCsvLogger(output, raw)
            estimator = LegOdometry()
            for k in range(20):
                sample = self.sample(k * 0.004)
                logger.put_raw(sample, k)
                logger.put_state(estimator.update(sample))
            logger.close()
            self.assertEqual(logger.queue_size, 0)
            samples, _ = load_recording(raw)
            self.assertEqual(len(samples), 20)
            with output.open(encoding="utf-8") as stream:
                self.assertEqual(sum(1 for _ in stream), 21)

    def test_npz_and_csv_offline_interfaces(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            count = 8
            for joint_count in (12, 29):
                q = self.q29[:joint_count]
                recording = {
                    "stamp": np.arange(count) * 0.004,
                    "q": np.tile(q, (count, 1)),
                    "dq": np.zeros((count, joint_count)),
                    "gyro": np.zeros((count, 3)),
                    "acc": np.tile([0.0, 0.0, 9.81], (count, 1)),
                    "quat": np.tile([1.0, 0.0, 0.0, 0.0], (count, 1)),
                    "contact": np.ones((count, 2)),
                    "truth_position": np.zeros((count, 3)),
                }
                path = root / f"recording_{joint_count}.npz"
                np.savez(path, **recording)
                summary = run(path, root / f"trajectory_{joint_count}.csv")
                self.assertEqual(summary["frames"], count)
                self.assertLess(summary["position_rmse_m"], 1e-9)
            csv_path = root / "recording.csv"
            with csv_path.open("w", encoding="utf-8") as stream:
                names = (
                    ["stamp"]
                    + [f"q_{i}" for i in range(12)]
                    + [f"dq_{i}" for i in range(12)]
                )
                names += [f"gyro_{i}" for i in range(3)] + [
                    f"acc_{i}" for i in range(3)
                ]
                stream.write(",".join(names) + "\n")
                for k in range(count):
                    row = [
                        k * 0.004,
                        *self.q29[:12],
                        *np.zeros(12),
                        *np.zeros(3),
                        0.0,
                        0.0,
                        9.81,
                    ]
                    stream.write(",".join(map(str, row)) + "\n")
            summary = run(csv_path, root / "csv_trajectory.csv")
            self.assertEqual(summary["frames"], count)


if __name__ == "__main__":
    unittest.main()
