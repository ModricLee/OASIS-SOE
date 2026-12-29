"""Misuse tests for units, configuration, checkpoints, and output integrity."""
import contextlib
import csv
from dataclasses import replace
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from soe import Model, Tracker
from soe.__main__ import EXAMPLE, main

CELL = Model.load(EXAMPLE)


class InputTests(unittest.TestCase):
    def test_unit_errors_do_not_advance_state(self):
        f = Tracker(CELL)
        for i, v in [(0, 3300), (0, .0033), (-9000, 3.3), (0, 4.8)]:
            with self.assertRaises(ValueError):
                f.step(0, i, v)
            self.assertIsNone(f.previous)
        f.step(0, 0, 3.3)
        x, p = f.x.copy(), f.p.copy()
        for i, v in [(-9000, 3.3), (0, 3300), (0, .0033)]:
            with self.assertRaises(ValueError):
                f.step(1, i, v)
            np.testing.assert_array_equal(f.x, x)
            np.testing.assert_array_equal(f.p, p)
            self.assertEqual(f.previous, (0., 0.))
        self.assertTrue(0 < f.step(1, -9, 3.3).soe < 1)

    def test_invalid_ranges(self):
        for change in ({"current_bounds_A": [2., -1.]}, {"voltage_bounds_V": [3., 3.]},
                       {"voltage_bounds_V": [-2., 2.]}, {"current_bounds_A": [np.nan, 20.]},
                       {"synthetic": "false"}, {"ocv_V": [3.3] * len(CELL.soe)}):
            with self.assertRaises(ValueError):
                replace(CELL, **change)

    def test_duplicate_json_keys(self):
        text = EXAMPLE.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.json"
            p.write_text(text.replace("{", '{"energy_Wh": 2,', 1))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                Model.load(p)

    def test_polarity_equivalence_and_checkpoint(self):
        a = Tracker(CELL, current_sign="charge-positive")
        b = Tracker(CELL, current_sign="discharge-positive")
        for t, i in enumerate([0., -2., -9., 2., 0.]):
            self.assertEqual(a.step(t, i, 3.26), b.step(t, -i, 3.26))
        with tempfile.TemporaryDirectory() as tmp:
            saved = Path(tmp) / "a.npz"
            a.save(saved)
            with self.assertRaises(ValueError):
                b.restore(saved)
        with self.assertRaises(ValueError):
            Tracker(CELL, current_sign="automatic")

    def test_checkpoint_rejects_bad_state(self):
        f = Tracker(CELL, freeze_rc=True)
        f.step(0, -1, 3.2)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "broken.npz"
            for override in ({"previous": [0., -9000.]}, {"x": f.x * .5},
                             {"p": np.eye(8)}, {"x": np.zeros(1)}):
                args = dict(x=f.x, p=f.p, settings=f._settings(), previous=f.previous)
                np.savez(p, **{**args, **override})
                with self.assertRaises(ValueError):
                    f.restore(p)
            np.savez(p, x=f.x)
            with self.assertRaises(ValueError):
                f.restore(p)
            self.assertEqual(f.previous, (0., -1.))

    def test_research_initialization(self):
        real = replace(CELL, synthetic=False)
        with self.assertRaises(ValueError):
            Tracker(real)
        f = Tracker(real, initial=.5)
        self.assertEqual(f.step(0, 0, 3.3).soe, .5)


class RunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "samples.csv"
        self.dest = self.root / "est.csv"
        self.state = self.root / "end.npz"
        self.src.write_text("time_s,current_A,voltage_V\n0,0,3.3\n1,-9,3.2\n")
        self.common = ["--current-sign", "charge-positive", "--allow-synthetic"]

    def invoke(self, *extra, fail=False):
        argv = ["soe", "run", str(self.src), "--model", str(EXAMPLE), "--initial", ".8",
                "--output", str(self.dest), "--save-state", str(self.state), *extra]
        buf = io.StringIO()
        with patch("sys.argv", argv), contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            if fail:
                with self.assertRaises(SystemExit) as e:
                    main()
                self.assertEqual(e.exception.code, 2)
            else:
                main()
        return buf.getvalue()

    def test_require_sign_and_demo_acknowledgement(self):
        self.assertIn("--current-sign", self.invoke(fail=True))
        self.assertIn("--allow-synthetic", self.invoke(*self.common[:2], fail=True))
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.state.exists())
        out = self.invoke(*self.common)
        self.assertIn("SYNTHETIC", out)
        self.assertIn("peak", out.lower())

    def test_no_partial_output_or_checkpoint(self):
        with self.src.open("a") as f:
            f.write("2,-9000,3.3\n")
        self.assertIn("Row 4", self.invoke(*self.common, fail=True))
        self.assertEqual(list(self.root.iterdir()), [self.src])

    def test_existing_output_preserved(self):
        self.dest.write_text("old")
        self.invoke(*self.common, fail=True)
        self.assertEqual(self.dest.read_text(), "old")
        self.assertFalse(self.state.exists())

    def test_initialization_is_not_an_update(self):
        self.src.write_text("time_s,current_A,voltage_V\n0,0,3.3\n")
        self.assertIn("initialization only", self.invoke(*self.common))

    def test_csv_preserves_experiment_labels(self):
        self.invoke(*self.common, "--freeze-rc", "--iterations", "1")
        with self.dest.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["profile_kind"], "synthetic")
            self.assertEqual(row["source_sign"], "charge-positive")
            self.assertEqual(row["iterations"], "1")
            self.assertEqual(row["rc_mode"], "fixed")
            self.assertEqual(row["segment_start"], "fresh")

    def test_failed_save_leaves_no_partial_result(self):
        with patch("numpy.savez", side_effect=OSError("test write failed")):
            self.assertIn("test write failed", self.invoke(*self.common, fail=True))
        self.assertEqual(list(self.root.iterdir()), [self.src])
