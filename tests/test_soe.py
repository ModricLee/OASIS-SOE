import contextlib
import csv
from dataclasses import replace
import io
from itertools import islice
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from soe import Model, Tracker
from soe.__main__ import EXAMPLE, demo, main
from soe.demo import synthetic
from soe.filter import correct
from soe.model import VoltageCurve, predict
from unittest.mock import patch


CELL = Model.load(EXAMPLE)


class DynamicsTests(unittest.TestCase):
    def test_units_and_sign(self):
        x = np.array([.8, 0., 0., 1., 1., 1., 1., 1.])
        y, _ = predict(x, np.array(CELL.rc), -2., -12., 60.)
        self.assertAlmostEqual(y[0], .8 - 12 / (3600 * 60))
        self.assertLess(y[1], 0.)
        self.assertLess(y[2], 0.)

    def test_jacobian(self):
        x = np.array([.55, .023, -.012, .91, 1.04, 1.14, .98, 1.02])
        def step(state):
            return predict(state, np.array(CELL.rc), -13., -41., 48.)
        _, analytic = step(x)
        eps = 1e-6
        numeric = np.column_stack([(step(x + d)[0] - step(x - d)[0]) / (2 * eps)
                                   for d in eps * np.eye(8)])
        np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-9)

    def test_no_repeated_likelihood_for_linear_voltage(self):
        # Exact Gaussian posterior for a linear observation with cross covariance.
        x = np.array([.5, .02, -.01, 1., 1., 1., 1., 1.])
        p = np.diag([.005, .0001, .0001, .01, .01, .01, .01, .01])
        p[0, 3] = p[3, 0] = .002
        h = np.array([.4, 1., 1., -.02, 0., 0., 0., 0.])
        r = .0001
        gain = p @ h / (h @ p @ h + r)
        for it in (1, 5):
            y, post, v = correct(x, p, 3.23, -.02, lambda s: 3. + .4*s, r, it)
            self.assertAlmostEqual(v, 3. + h @ x)
            np.testing.assert_allclose(y, x + gain * (3.23 - v), atol=1e-12)
            np.testing.assert_allclose(post, p - np.outer(gain, h @ p), atol=1e-12)

    def test_voltage_interpolation_and_extension(self):
        curve = VoltageCurve(CELL)
        np.testing.assert_allclose(curve(np.array(CELL.soe)), CELL.ocv_V)
        self.assertLess(curve(-.01), CELL.ocv_V[0])
        self.assertGreater(curve(1.01), CELL.ocv_V[-1])

    def test_validate_model(self):
        for bad in ({"rc": (1.,) * 4}, {"energy_Wh": 0}, {"voltage_variance": np.nan},
                    {"state_noise": (-1., 1., 1.)}, {"soe": (0., 0., 1.)},
                    {"ocv_V": CELL.ocv_V[::-1]}):
            with self.assertRaises(ValueError):
                replace(CELL, **bad)


class StreamTests(unittest.TestCase):
    def test_first_sample_and_invalid_input(self):
        for v in (-1., 1.5, float("nan")):
            with self.assertRaises(ValueError):
                Tracker(CELL, v)
        f = Tracker(CELL)
        first = f.step(5, -1, 3.2)
        self.assertIsNone(first.prior_V)
        self.assertEqual(first.soe, .8)
        for row in ((5, 0, 3.), (7, 0, 3.), (6, np.inf, 3.), (6, 0, np.nan), (6, 0, 0)):
            with self.assertRaises(ValueError):
                f.step(*row)
        self.assertEqual(f.previous, (5, -1))

    def test_covariance_and_bounds(self):
        f = Tracker(CELL)
        for row in islice(synthetic(CELL), 240):
            result = f.step(*row[:3])
            self.assertTrue(0 <= result.soe <= 1)
            self.assertTrue(np.all((.1 <= f.x[3:]) & (f.x[3:] <= 10.)))
            np.testing.assert_allclose(f.p, f.p.T, atol=1e-12)
            self.assertGreaterEqual(np.linalg.eigvalsh(f.p).min(), -1e-12)
        self.assertGreater(np.linalg.norm(f.p[:3, 3:]), 0.)

    def test_frozen_rc(self):
        f = Tracker(CELL, freeze_rc=True)
        for row in islice(synthetic(CELL), 120):
            result = f.step(*row[:3])
            np.testing.assert_array_equal(result[4:9], CELL.rc)

    def test_checkpoint_matches_continuous(self):
        a = Tracker(CELL)
        rows = list(islice(synthetic(CELL), 180))
        for row in rows[:72]:
            a.step(*row[:3])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.npz"
            a.save(path)
            with self.assertRaises(FileExistsError):
                a.save(path)
            b = Tracker(CELL)
            b.restore(path)
            with self.assertRaises(ValueError):
                b.step(*rows[71][:3])
            for row in rows[72:]:
                self.assertEqual(a.step(*row[:3]), b.step(*row[:3]))
            np.testing.assert_array_equal(a.p, b.p)
            for other in (Tracker(replace(CELL, energy_Wh=49.)), Tracker(CELL, iterations=1),
                          Tracker(CELL, freeze_rc=True)):
                with self.assertRaises(ValueError):
                    other.restore(path)

    def test_invalid_checkpoint(self):
        f = Tracker(CELL)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.npz"
            np.savez(path, x=f.x, p=-np.eye(8), settings=f._settings(), previous=[3., 0.])
            with self.assertRaises(ValueError):
                f.restore(path)


class CommandTests(unittest.TestCase):
    def invoke(self, source, dest, *args):
        argv = ["soe", "run", str(source), "--model", str(EXAMPLE), "--output", str(dest),
                "--current-sign", "charge-positive", "--allow-synthetic", *args]
        with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            main()

    def test_demo_regression_and_streamed_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "trial"
            with contextlib.redirect_stdout(io.StringIO()):
                demo(d)
            metrics = json.loads((d / "metrics.json").read_text())
            for name, rms in (("iterated", .4705), ("one_pass", .7539), ("fixed_rc", .5699)):
                self.assertAlmostEqual(metrics[name]["rmse_pp"], rms, places=4)
            lines = (d / "input.csv").read_text().splitlines(keepends=True)
            a, b = d / "a.csv", d / "b.csv"
            a.write_text("".join(lines[:402]))
            b.write_text("".join([lines[0], *lines[402:]]))
            state = str(d / "state.npz")
            self.invoke(a, d / "out1.csv", "--initial", ".8", "--save-state", state)
            self.invoke(b, d / "out2.csv", "--resume", state)
            def column(path, key):
                with path.open(newline="") as file:
                    return [float(row[key]) for row in csv.DictReader(file)]
            series = column(d / "out1.csv", "soe") + column(d / "out2.csv", "soe")
            self.assertEqual(series, column(d / "comparison.csv", "iterated"))
            self.assertEqual(len(series), 1200)

    def test_malformed_input_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            path = d / "bad.csv"
            header = "time_s,current_A,voltage_V\n"
            for text in ["time,current,voltage\n", header, header + "0,0,3\n2,0,3\n",
                         header + "0,0,3\n1,bad,3\n", header + "0,1\n"]:
                path.write_text(text)
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.invoke(path, d / "out.csv", "--initial", ".8")
                self.assertEqual(list(d.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
