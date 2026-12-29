"""Command line interface. Run from the repository root with python -m soe."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import Estimate, Model, Tracker
from .demo import synthetic

HEADER = ("time_s", "current_A", "voltage_V")
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "synthetic.json"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        if tuple(next(reader, ())) != HEADER:
            raise ValueError("Expected exactly " + ",".join(HEADER))
        for number, row in enumerate(reader, 2):
            if len(row) != 3:
                raise ValueError(f"Row {number} must contain exactly three fields")
            try:
                yield tuple(map(float, row))
            except ValueError as exc:
                raise ValueError(f"Row {number} must be numeric") from exc


def write_rows(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def demo(directory):
    model = Model.load(EXAMPLE)
    data = np.asarray(list(synthetic(model)))
    reference = data[:, 3]
    results = {}
    metrics = {}
    for name, options in (("iterated", {}), ("one_pass", {"iterations": 1}),
                          ("fixed_rc", {"freeze_rc": True})):
        tracker = Tracker(model, .80, **options)
        estimate = np.array([tracker.step(*row).soe for row in data[:, :3]])
        results[name] = estimate
        error = (estimate - reference) * 100.
        metrics[name] = {"rmse_pp": float(np.sqrt(np.mean(error**2))),
                         "mae_pp": float(np.mean(abs(error))),
                         "bias_pp": float(error.mean())}
    print(f"Synthetic only | {len(data)} samples | SOE errors in percentage points")
    print("mode           RMSE       MAE      bias")
    for name, m in metrics.items():
        print(f"{name:10s} {m['rmse_pp']:8.4f}  {m['mae_pp']:8.4f}  {m['bias_pp']:+8.4f}")
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=False)
        write_rows(directory / "input.csv", HEADER, data[:, :3])
        write_rows(directory / "comparison.csv", ["time_s", "synthetic_soe", *results],
                   zip(data[:, 0], reference, *results.values()))
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False)
                                                 + "\n", encoding="utf-8")


def run(args):
    model = Model.load(args.model)
    if model.synthetic:
        if not args.allow_synthetic:
            raise ValueError("Demo calibration. Only use --allow-synthetic for a synthetic test")
        print("SYNTHETIC calibration. Do not interpret results as measured cell performance.", file=sys.stderr)
    elif args.allow_synthetic:
        raise ValueError("Remove --allow-synthetic for a research calibration")
    tracker = Tracker(model, args.initial if args.initial is not None else .8,
                      iterations=args.iterations, freeze_rc=args.freeze_rc, current_sign=args.current_sign)
    if args.resume:
        tracker.restore(args.resume)
    else:
        print("Fresh start with zero polarization. Use --resume for a continuation.", file=sys.stderr)
    targets = [p.resolve() for p in (args.output, args.save_state) if p is not None]
    if len(set(targets)) != len(targets) or any(p.exists() for p in targets):
        raise ValueError("Choose distinct new paths for outputs and state")
    # Stage the CSV next to its destination so bad input never produces a partial result.
    from tempfile import NamedTemporaryFile
    staging = None
    updates = clipped = rc_hits = 0
    peak = 0.
    saved = False
    try:
        with NamedTemporaryFile("w", dir=args.output.parent, delete=False,
                                newline="", encoding="utf-8") as tmp:
            staging = Path(tmp.name)
            writer = csv.writer(tmp)
            columns = ("profile_kind", "source_sign", "iterations", "rc_mode", "segment_start")
            labels = ("synthetic" if model.synthetic else "research", args.current_sign,
                      args.iterations, "fixed" if args.freeze_rc else "online",
                      "checkpoint" if args.resume else "fresh")
            writer.writerow((*Estimate._fields, *columns))
            count = 0
            for count, row in enumerate(read_rows(args.input), 1):
                try:
                    reading = tracker.step(*row)
                    writer.writerow((*reading, *labels))
                    if reading.innovation_V is not None:
                        updates += 1
                        peak = max(peak, abs(reading.innovation_V))
                        clipped += int(reading.soe_clipped)
                        rc_hits += int(reading.n_rc_clipped > 0)
                except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    raise ValueError(f"Row {count + 1}: {exc}") from exc
            if not count:
                raise ValueError("No data rows")
        if args.save_state:
            tracker.save(args.save_state)
            saved = True
        # Never replace an output created by a different process during the run.
        if os.name == "nt":
            staging.rename(args.output)
        else:
            os.link(staging, args.output)
    except OSError:
        if saved:
            args.save_state.unlink(missing_ok=True)
        raise
    finally:
        if staging:
            staging.unlink(missing_ok=True)
    print(f"{count} rows written to {args.output}. {updates} voltage updates.")
    if not updates:
        print("Warning: initialization only. No voltage update.", file=sys.stderr)
    else:
        print(f"Peak absolute voltage innovation {peak:.6g} V. "
              f"Rows clipped: SOE {clipped}, RC {rc_hits}.")
        if clipped or rc_hits:
            print("Check clipped rows, units, polarity and calibration before interpreting SOE.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="One-second battery SOE estimation")
    sub = parser.add_subparsers(dest="command", required=True)
    demo_parser = sub.add_parser("demo", help="Run three modes on synthetic data")
    demo_parser.add_argument("--out", type=Path, help="Create a new directory for demo files")
    runner = sub.add_parser("run", help="Estimate from a signed current and voltage CSV")
    runner.add_argument("input", type=Path)
    runner.add_argument("--model", type=Path, required=True)
    runner.add_argument("--current-sign", choices=("charge-positive", "discharge-positive"),
                        required=True, help="Sign convention in the source CSV")
    runner.add_argument("--allow-synthetic", action="store_true", help="Acknowledge a synthetic example")
    runner.add_argument("--output", type=Path, required=True)
    start = runner.add_mutually_exclusive_group(required=True)
    start.add_argument("--initial", type=float, help="Initial SOE in [0,1]")
    start.add_argument("--resume", type=Path, help="Continue with the next sample")
    runner.add_argument("--save-state", type=Path)
    runner.add_argument("--iterations", type=int, choices=(1, 5), default=5)
    runner.add_argument("--freeze-rc", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "demo":
            demo(args.out)
        else:
            run(args)
    except (OSError, ValueError, TypeError, ArithmeticError, csv.Error, np.linalg.LinAlgError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
