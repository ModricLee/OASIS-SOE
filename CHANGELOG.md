# Changes

## 0.10.0 · optional adaptive recovery

Added a streaming recovery estimator, a deterministic example and tests. The original Tracker, CLI, model format and checkpoint behavior are unchanged. Intermediate experimental revisions were local.

## 0.3.0 · research preview

This release checks input ranges before each update, records polarity and profile type in the CSV, warns on initialization and clipping, and rejects inconsistent checkpoints. The equations and the three demo settings are unchanged.

**Migration from 0.2.0**. Add measured-input ranges and the profile type to your model. See [model fields](docs/method.md). Declare the source sign in the CLI. Rebuild checkpoints by replaying the original inputs from the same origin. Version 1 checkpoints lack the input conventions and are rejected. Readers of output CSVs should select named columns. Five labels were appended.

## 0.2.0 · initial local version

The published five-pass estimator is the reference. This revision adds a streaming interface, versioned checkpoints, strict one-second CSV validation, per-step innovation and clipping diagnostics, and a reproducible synthetic comparison with two ablations.

The Python implementation uses NumPy and SciPy without a JIT compiler. Timings from the article concern a different implementation. This revision makes no additional accuracy or speed claim.
