import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from edfc.experiments import recorded_sensor as r


CFG = json.loads((Path(__file__).parents[1] / "configs/recorded_sensor.json").read_text())


def fixture():
    # Jittered two clocks, with intentional timestamp ties and 200 Hz nominal gyro.
    imu_ns = np.arange(0, 2_100_000_000, 5_000_000, dtype=np.int64)
    vicon_ns = np.arange(0, 2_100_000_000, 10_000_000, dtype=np.int64)
    vicon_ns[1::3] += 13_000
    gyro = np.repeat([[.23, -.05, .15]], len(imu_ns), axis=0)
    angles = vicon_ns[:, None]/1e9 * gyro[0]
    poses = Rotation.from_rotvec(angles).as_matrix()
    return imu_ns, gyro, vicon_ns, poses, .00018, {}


class RecordedTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(CFG, duration_s=2)
        self.rec = fixture()
        self.window = dict(offset_s=0, seed=3636)

    def test_budget_matches_observed_packet_count(self):
        for n in range(16):
            p = r.periodic_budget(np.arange(15), n)
            self.assertEqual(len(p), n)
            self.assertEqual(len(set(p)), n)
            self.assertTrue(np.all(np.diff(p) > 0))

    def test_packet_admission_has_no_future_inputs(self):
        t = np.arange(1, 101, dtype=np.int64)*50_000_000
        u = np.random.default_rng(34).random(len(t))
        slow = np.zeros(len(t))
        spikes = slow.copy()
        spikes[40:] = .8
        a = r.classify(t, slow, 0, u, self.cfg["admission"])
        b = r.classify(t, spikes, 0, u, self.cfg["admission"])
        np.testing.assert_array_equal(a[:40], b[:40])
        self.assertGreater(np.count_nonzero(b[40:]), np.count_nonzero(a[40:]))

    def test_split_uses_original_times_and_strictly_prior_gyro(self):
        rec = list(self.rec)
        rec[1] = np.tile(np.arange(len(rec[0]))[:, None], (1,3)) * .001
        s = r.prepare_window(rec, self.cfg, self.window)
        candidates, scores = s["candidates"], s["score"]
        self.assertFalse(set(candidates) & set(scores))
        self.assertTrue(set(s["adaptive"]).issubset(candidates))
        self.assertTrue(set(s["periodic"]).issubset(candidates))
        self.assertNotIn(s["first"], candidates)
        self.assertNotIn(s["first"], scores)
        idx = np.searchsorted(rec[0], rec[2][candidates], side="left") - 1
        self.assertTrue(np.all(rec[0][idx] < rec[2][candidates]))
        np.testing.assert_array_equal(s["angular_speed"], np.linalg.norm(rec[1][idx], axis=1))

    def test_score_values_and_score_queries_do_not_change_filter(self):
        s = r.prepare_window(self.rec, self.cfg, self.window)
        q0, b0, p0 = r.replay(self.rec, self.cfg, s, s["adaptive"], None)
        poisoned = list(self.rec)
        poisoned[3] = poisoned[3].copy()
        poisoned[3][s["score"]] = Rotation.from_euler("x", 2.1).as_matrix()
        q1, b1, p1 = r.replay(poisoned, self.cfg, s, s["adaptive"], None)
        np.testing.assert_array_equal(q1, q0)
        np.testing.assert_array_equal(b1, b0)
        np.testing.assert_array_equal(p1, p0)
        q2, b2, p2 = r.replay(self.rec, self.cfg, dict(s, score=s["score"][::2]), s["adaptive"], None)
        np.testing.assert_array_equal(q2, q0[::2])
        np.testing.assert_array_equal(b2, b0[::2])
        np.testing.assert_array_equal(p2, p0)

    def test_wrong_input_rejected_before_parser(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"wrong.csv"
            path.write_text("test")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                r.load_recordings(Path(d), {"input_sha256": {"wrong.csv": "a"*64}})

    def test_native_and_python_match_on_jittered_clocks(self):
        try:
            import edfc_native
        except ImportError:
            self.skipTest("compile cpp/ and expose edfc_native on PYTHONPATH")
        s = r.prepare_window(self.rec, self.cfg, self.window)
        for selection in (s["adaptive"], s["periodic"]):
            rn, bn, pn = r.replay(self.rec, self.cfg, s, selection, edfc_native)
            rp, bp, pp = r.replay(self.rec, self.cfg, s, selection, None)
            self.assertLess(np.max(r.geodesic_degree(rn, rp)), 1e-11)
            np.testing.assert_allclose(bn, bp, rtol=0, atol=1e-13)
            np.testing.assert_allclose(pn, pp, rtol=0, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
