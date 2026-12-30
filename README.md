<div align="center">

# OASIS-SOE

**Observability-Aware State and Sensor-Bias Inference for State of Energy**

Iterated CKF–EKF for lithium iron phosphate batteries

[![Paper](https://img.shields.io/badge/Batteries-2026%20%C2%B7%2012%20%C2%B7%20397-007c78)](https://doi.org/10.3390/batteries12100397)
[![Python](https://img.shields.io/badge/Python-3.12-316a99)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-546582)](LICENSE)

[Quick start](#quick-start) · [Equations](docs/method.md) · [Reproduce the comparison](#reproduce-the-comparison) · [Citation](CITATION.cff)

</div>

Estimate a cell’s **state of energy (SOE)** from current and terminal voltage sampled once per second. The default tracker implements the published iterated CKF–EKF in Python. It estimates SOE, two polarization voltages and five circuit parameters. Sensor bias is outside the scope of this baseline.

**New · [Adaptive recovery v0.10](#adaptive-recovery-v010)** is an optional research extension for a loaded start with little current variation. The CLI and `Tracker` still use the paper algorithm.

## How the filter works

| Stage | What happens at each second |
| :--- | :--- |
| **1 · Predict** | Integrate terminal power using the calibrated usable energy. Propagate both RC branches with the preceding current. |
| **2 · Approximate** | Evaluate voltage at six cubature points in the three physical states. Analytical derivatives connect the five circuit parameters to those states. |
| **3 · Refine** | Take five damped passes from the same prior. Each pass refines the voltage approximation without counting the sample as another observation. |
| **4 · Report** | Update one joint covariance, then return SOE, circuit parameters, voltage innovation and clipping flags. |

Follow a sample through [prediction](soe/model.py) and [correction](soe/filter.py), or read the [equations and calibration guide](docs/method.md).

## Before using cell data

> **Research preview.** For offline analysis and teaching only. Do not use these estimates to control charging, discharging, protection or alarms. Incorrect usable energy or missing polarization history can produce plausible estimates even when no clipping occurs. [Section 3.3 of the article](https://www.mdpi.com/2313-0105/12/10/397) discusses restart limitations.

Before using measurements, check three conditions.

- **Initial state**. Supply SOE as a fraction from 0 to 1. A fresh run starts with zero polarization and uses the first row for initialization only. Continue with a matching checkpoint when history exists.
- **Energy calibration**. Use the target cell's measured usable energy in Wh under applicable conditions. The example's 48 Wh is synthetic. Do not substitute capacity in Ah.
- **Scope**. Use single-cell samples at one-second intervals. The published dynamic test covers one profile at about 25 °C. Other temperatures, aging states and loads require independent validation.

## Quick start

Use Python 3.12 in a fresh environment.

```bash
git clone https://github.com/ModricLee/OASIS-SOE.git
cd OASIS-SOE
python -m pip install -r requirements.txt
python -m soe demo
python -m unittest discover -s tests -v
```

The deterministic **synthetic** example starts at 92% SOE. The filter starts at 80%. It receives signed current and noisy voltage for 1,200 samples. The simulated SOE is reserved for scoring. Errors include the initial sample and are in **percentage points**.

| Change one setting | RMSE | MAE | Signed mean error |
| --- | ---: | ---: | ---: |
| Five passes, online RC | 0.4705 | 0.3116 | +0.2806 |
| One pass, online RC | 0.7539 | 0.6521 | −0.6521 |
| Five passes, fixed RC | 0.5699 | 0.3952 | +0.0045 |

![Synthetic SOE error for the three estimators. All start 12 percentage points low. The right panel expands the scale after 60 seconds.](docs/error.svg)

The left panel shows how the estimates recover from the initial 12-point error. The right panel expands the vertical scale to show the smaller errors that persist. The table scores the **entire** run.

## Reproduce the comparison

For a closer look, export the three tracks, then run the CSV interface. Choose new output paths each time.

```bash
python -m soe demo --out runs/demo
python -m soe run runs/demo/input.csv --model examples/synthetic.json --current-sign charge-positive --allow-synthetic --initial 0.8 --output runs/estimate.csv --save-state runs/end.npz
```

Open `runs/demo/comparison.csv` to inspect the error over time. In `runs/estimate.csv`, compare `prior_V` with terminal voltage, inspect the five RC values, and check the clipping flags. The first row initializes history and has no voltage prediction.

## Stream a measurement

```python
from soe import Model, Tracker

tracker = Tracker(Model.load("examples/synthetic.json"), initial=0.8)
tracker.step(0, 0.0, 3.34)
reading = tracker.step(1, -5.0, 3.32)
print(reading.soe, reading.innovation_V, reading.R0_ohm)
```

The input header is `time_s,current_A,voltage_V`. SOE is a fraction. The CLI requires the source convention. Python defaults to charge positive. For a positive-discharge source, specify `current_sign="discharge-positive"` in Tracker or `--current-sign discharge-positive` in the CLI. Do not also negate the data.

Use separate calibration for each research application. Supply usable energy, the OCV–SOE curve, RC initialization, noise settings and input ranges. Set `synthetic` to false for your measured profile and omit `--allow-synthetic`. Read the [calibration and checkpoint guide](docs/method.md) before using measured data. Existing 0.2.0 checkpoints require replay from the original start.

## Adaptive recovery v0.10

A long stretch of almost constant current can leave the initial state poorly constrained. When pulses return, a second filter can replay recent measurements. The original estimate stays available throughout.

| Step | Decision |
| --- | --- |
| Detect | Over the first 120 seconds, require an initial ohmic drop of at least 1 mV and fewer than two current changes equivalent to 3 mV each. |
| Replay | Search a rolling 121-sample window for an edge at its start and another at least five seconds later. Initialize from the integrated energy estimate at the window start and replay once. |
| Compare | Freeze both states and predict the next 60 voltages using the observed currents. Score each completed block by mean squared residual plus residual variance. |
| Blend | Wait for three complete blocks. Favor a consistent forecast advantage, varying OCV slope and lower SOE uncertainty. Limit weight changes to 1/120 per second. |

```python
from soe import Model
from soe.recovery import RecoveryTracker

tracker = RecoveryTracker(Model.load("examples/synthetic.json"), initial=0.6)
for t in range(810):
    current = -3 if t < 170 else -7 + 6 * ((t // 20) % 2)
    result = tracker.step(t, current, 3.26 + current * 0.004)
print(result)
```

This synthetic regression check creates a candidate at sample 289. The weight stays zero through sample 469 and ends near 0.02212. The final SOE is about 0.63096. The example has no reference SOE and tests timing and numerical behavior only.

The [implementation](soe/recovery.py) returns SOE and baseline as fractions, the applied weight, completed block count and the candidate start index. Use one instance per continuous recording. This extension has no checkpoint interface. A better voltage prediction can still increase SOE error, especially on flat OCV regions or with model mismatch. The weight is a blending coefficient, not a calibrated probability. The extension does not estimate sensor bias or correct usable energy.

This optional method was developed after the article. All published performance figures below concern the original algorithm. See the [regression tests](tests/test_recovery.py).

## Evidence and scope

This portable implementation follows the [published method](https://www.mdpi.com/2313-0105/12/10/397). The example uses invented parameters. Experimental files and fitted cell profiles are excluded. The demo cannot reproduce the paper's tables on its own.

The paper reports a **0.8514 pp** full-record RMSE on one calibrated 25 °C dynamic stress test. The 25,251 samples include 4,500 used for calibration and selection. The reference shares voltage and current with the estimator. The two additional cells used stepped discharges and measured target energies. These results leave other cell conditions, temperatures, aging and restarts without history open for testing.

For experiments and teaching. Validate separately before considering a control application. See [CITATION.cff](CITATION.cff) for the research citation and [CHANGELOG.md](CHANGELOG.md) for the software changes.

## Citation

Mingming Xiao, Mofan Li, Jianqiang Kang and Zhong Tian. [State-of-Energy Estimation of a Lithium Iron Phosphate Battery Using an Iterated CKF–EKF Algorithm](https://doi.org/10.3390/batteries12100397). *Batteries* **12** (10), 397 (2026).

Please cite the article for the method and record the software version or commit for reproducibility. Code is available under the [MIT license](LICENSE).
