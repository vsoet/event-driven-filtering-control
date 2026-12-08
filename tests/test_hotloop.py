"""Native fixture parity with independent dense filter and bounded optimizer."""
import unittest

try:
    import edfc_hotloop
except ImportError:
    edfc_hotloop = None


@unittest.skipIf(edfc_hotloop is None, "build optional edfc_hotloop C++ extension")
class HotLoop(unittest.TestCase):
    def test_independent_filter_and_box_qp(self):
        from edfc.experiments.hotloop_audit import independent_parity

        for n, horizon in ((2, 10), (4, 20), (8, 40)):
            with self.subTest(n=n, horizon=horizon):
                observed = independent_parity(n, horizon)
                self.assertEqual(observed["checked_filter_events"], 120)
                self.assertGreater(observed["checked_qps"], 10)
                self.assertLess(observed["max_cov_error"], 2e-11)
                self.assertLess(observed["max_action_error"], 5e-6)

    def test_replay_reset_reproduces_action_and_iterations(self):
        engine = edfc_hotloop.Kernel(4, 20, 50)
        before = [engine.step(j) for j in range(50)]
        engine.reset()
        self.assertEqual(before, [engine.step(j) for j in range(50)])
        with self.assertRaises(IndexError):
            engine.step(50)

    def test_invalid_configuration_rejected(self):
        with self.assertRaises(ValueError):
            edfc_hotloop.Kernel(3, 10, 10)
        with self.assertRaises(ValueError):
            edfc_hotloop.Kernel(2, 25, 10)
