# From voltage samples to SOE

[Run the example](../README.md) · [Published equations](https://doi.org/10.3390/batteries12100397)

## One step at a glance

| Operation | What changes | Code |
| --- | --- | --- |
| Predict | Integrate energy, propagate polarization, compute parameter derivatives | [predict](../soe/model.py) |
| Approximate voltage | Generate six state points and fit a local voltage slope | [linearize](../soe/filter.py) |
| Correct | Reuse one prior across five damped passes and update the full covariance | [correct](../soe/filter.py) |
| Emit | Bound SOE and RC multipliers, report physical parameters and flags | [Tracker.step](../soe/filter.py) |
| Compare | Score all modes against the same synthetic trajectory | [demo](../soe/__main__.py) |

### 1. The state and prediction

Let `x = [s, u1, u2, z0, z1, z2, z3, z4]` with SOE fraction s, polarization voltages u1 and u2, and dimensionless RC multipliers z. The physical parameter vector is the elementwise product of the base RC vector and z. Order matters throughout.

For a one-second interval, with current positive on charge, the model is

```text
θ = [R0, R1, C1, R2, C2] = base ⊙ z
s⁻  = s + I[k] V[k] / (3600 E_Wh)
aᵢ  = exp(−1 / (Rᵢ Cᵢ))
uᵢ⁻ = aᵢ uᵢ + Rᵢ (1 − aᵢ) I[k−1]
z⁻  = z
P⁻  = F P Fᵀ + Q
```

The current sample drives energy. The preceding current drives polarization. The transition Jacobian F includes analytical derivatives with respect to the scaled RC parameters. Initial polarization is zero, each multiplier starts at one and the state covariance diagonal starts at 0.01, 0.0001, 0.0001. Initial cross covariances are zero. Keep the 3×5 cross block during propagation and correction.

### 2. Local voltage moments

The terminal voltage model is `OCV(s) + u1 + u2 + I[k] R0`. For each pass take the lower Cholesky factor of the 3×3 state block at the current linearization point. Use plus and minus √3 times each column, centered at the state mean, with weights 1/6. Evaluate the OCV curve by monotone PCHIP. Outside [0, 1], extend the corresponding endpoint tangent with a slope floor of 0.05 V per unit SOE.

For the six voltage values without the ohmic term, compute the mean, variance and cross covariance c with the three states. Solve `Pxx h = c`. The observation row H contains h followed by `I[k] base_R0` and four zeros. Add the mean ohmic term to get the predicted terminal voltage. Add `max(0, Var(V) − cᵀh)` to the measurement variance R to account for local nonlinearity.

### 3. Reuse one prior

Start the linearization at `(m, C) = (x⁻, P⁻)`. Each pass computes

```text
S = H P⁻ Hᵀ + R_eff
K = P⁻ Hᵀ / S
x* = x⁻ + K (V[k] − V_pred + H (m − x⁻))
J = I − K H
P* = J P⁻ Jᵀ + K R_eff Kᵀ
```

For the first four passes, move m and C halfway towards x* and P*. Accept the last result. Each pass uses the original prediction for that second. A test checks that a linear voltage function gives the same Gaussian posterior with one or five passes. This catches accidental reuse of a measurement as independent evidence.

The implementation clips the posterior SOE mean to [0, 1] and each multiplier to [0.1, 10]. It leaves the covariance unchanged by clipping. Frequent clipping calls for checking calibration, signs and noise settings. The internal covariance does not by itself establish calibrated confidence intervals.

## Bring a different cell

Start with a **local** copy of [synthetic.json](../examples/synthetic.json).

| JSON field | Required meaning |
| --- | --- |
| `synthetic` | Boolean. True marks synthetic calibration. Only acknowledge this with `--allow-synthetic` on a synthetic run |
| `current_bounds_A` | Inclusive lower and upper current limits for this input source after conversion to charge positive |
| `voltage_bounds_V` | Inclusive positive single-cell voltage range for this input source |
| `energy_Wh` | Measured usable terminal energy in Wh under the intended conditions |
| `rc` | Five positive initial values in order R0 (Ω), R1 (Ω), C1 (F), R2 (Ω), C2 (F) |
| `soe`, `ocv_V` | Strictly increasing SOE fractions spanning 0 to 1 and paired nondecreasing voltages. Include any fixed offset once |
| `state_noise` | Variances per sample in fraction², V², V² |
| `voltage_variance` | Positive voltage noise variance in V² |
| `scale_variance`, `scale_noise` | Initial and per-step variances for each dimensionless multiplier |

If your RC initialization is tabulated, interpolate the reference table at your starting SOE and apply any calibrated scales before passing the five numbers. Calibration and noise selection take place outside this package. Keep development data separate from held-out profiles and identify any measurements shared by a reference and an estimator.

Choose ranges from the acquisition protocol. The included values apply only to the example. They have no protective function. Every row is checked before the update. A wrong sign, offset, or scale may still fall inside the allowed range. Confirm units and polarity against a segment of known direction. The CLI converts a `discharge-positive` current automatically. Python uses the same option via `Tracker(model, initial=0.8, current_sign="discharge-positive")`.

### Data contract and continuity

Use UTF-8 comma-separated data with no extra columns. A minimal valid file is

```csv
time_s,current_A,voltage_V
0,0,3.34
1,-5,3.32
2,-5,3.318
```

A fresh first row stores the previous current and reports the initial state. The first update is on the second row. Every subsequent timestamp must increase by exactly one second within 1e−7 s. Output `prior_V` is the first-pass prediction after measured power enters the state, and `innovation_V` is measured minus predicted. This is a filter diagnostic, not an independent one-step-ahead voltage forecast.

For two consecutive files with the same calibration, run

```bash
python -m soe run first.csv --model my_cell.json --current-sign charge-positive --initial 0.80 --output first_est.csv --save-state first.npz
python -m soe run next.csv --model my_cell.json --current-sign charge-positive --resume first.npz --output next_est.csv
```

Start the second file at the next second. Saved state includes the last time and current, the full mean, covariance, model settings and mode. Keep it private. A checkpoint restores actual history. Starting a new filter in the middle of a trace with zero polarization is a different experiment. Use `--iterations 1` or `--freeze-rc` on both calls for the matching ablation.

Output CSVs include `profile_kind`, `source_sign`, `iterations`, `rc_mode`, and `segment_start`. The profile label reflects your declaration. The terminal summary gives voltage update count, peak absolute innovation and the number of rows clipped. A single-row fresh file contains only the initial prior. A matching checkpoint verifies format, sign and settings. Verify cell identity and uninterrupted sample provenance separately.

## Read the results carefully

The [article, Sections 2–4](https://www.mdpi.com/2313-0105/12/10/397) describes selection over a common candidate bank. The published 0.8514 pp full DST RMSE and 0.8743 pp after the 4,500-sample development prefix concern overlapping parts of one replay. On the same frozen settings, one pass gives 2.0133 pp and fixing the RC block gives 1.7698 pp. The latter also removes parameter uncertainty. These comparisons isolate dependencies within that configuration. They do not rank all possible tunings.

Both stepped-discharge transfer records showed systematic underestimation even with target energy supplied. A few millivolts of observation mismatch matter on a flat plateau. Evaluate signed error as well as RMSE on each new cell.

The public example covers the estimator and two ablations. It omits the measured profiles, fitted tables, the seven-architecture tuning study and hardware timing. The [tests](../tests/test_soe.py) check dynamics, derivatives, covariance, continuation, the synthetic regression and the CSV interface.
