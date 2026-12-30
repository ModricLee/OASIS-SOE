import unittest
from pathlib import Path

from soe import Model, Tracker
from soe.recovery import RecoveryTracker, _Weight


CELL = Model.load(Path(__file__).resolve().parents[1] / "examples/synthetic.json")


class RecoveryTests(unittest.TestCase):
    def test_recovery_and_sign(self):
        a = RecoveryTracker(CELL, .6)
        b = RecoveryTracker(CELL, .6, current_sign="discharge-positive")
        baseline = Tracker(CELL, .6)
        weight = 0.
        for t in range(810):
            i = -3 if t < 170 else -7 + 6 * ((t // 20) % 2)
            v = 3.26 + i * .004
            y = a.step(t, i, v)
            self.assertEqual(y, b.step(t + 500, -i, v))
            self.assertEqual(y.baseline, baseline.step(t, i, v).soe)
            self.assertEqual(y.recovery_s, None if t < 289 else 289)
            self.assertLessEqual(abs(weight - y.weight), 1/120 + 1e-14)
            weight = y.weight
            if t <= 469:
                self.assertEqual(y.soe, y.baseline)
                self.assertEqual(weight, 0.)
        # Reference implementation, deterministic synthetic inputs above.
        self.assertEqual(y.blocks, 8)
        self.assertAlmostEqual(y.soe, .630961195161153, places=9)
        self.assertAlmostEqual(weight, .022117915931678327, places=9)
        with self.assertRaises(ValueError):
            a.step(812, -3, 3.2)

    def test_no_eligible_start(self):
        a = RecoveryTracker(CELL, .6)
        for t in range(360):
            i = 0 if t < 160 else -5 * (t % 2)
            y = a.step(t, i, 3.26 + i * .004)
            self.assertIsNone(y.recovery_s)
            self.assertEqual(y.soe, y.baseline)

    def test_flat_curve_or_inferior_forecast(self):
        for info, loss in [(0., .0001), (1., .002)]:
            mapping = _Weight(1e-6)
            for _ in range(10):
                mapping.update((.001, info, 1.), (loss, info, 1.))
                self.assertEqual(mapping.target, 0.)
