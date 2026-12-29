"""One prediction and one voltage likelihood per second, with damped relinearization."""
import json
from pathlib import Path
from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np

from .model import Model, VoltageCurve, predict


class Estimate(NamedTuple):
    time_s: float
    soe: float
    prior_V: float | None
    innovation_V: float | None
    R0_ohm: float
    R1_ohm: float
    C1_F: float
    R2_ohm: float
    C2_F: float
    soe_clipped: bool
    n_rc_clipped: int


def symmetric(p):
    return (p + p.T) * 0.5


def linearize(center, cov, ohmic, curve):
    """Approximate h by a linear map plus residual variance using six equal weights."""
    p = cov[:3, :3]
    offsets = np.sqrt(3.) * np.linalg.cholesky(p)
    d = np.concatenate((offsets, -offsets), axis=1)
    points = center[:3, None] + d
    values = curve(points[0]) + points[1] + points[2]
    mean = values.mean()
    dy = values - mean
    cross = d @ dy / 6.
    h = np.zeros(8)
    h[:3] = np.linalg.solve(p, cross)
    h[3] = ohmic
    residual = max(0., dy @ dy / 6. - cross @ h[:3])
    return mean + ohmic * center[3], h, residual


def correct(prior, pp, voltage, ohmic, curve, variance, iterations):
    center, cov = prior, pp
    for i in range(iterations):
        predicted, h, residual = linearize(center, cov, ohmic, curve)
        if i == 0:
            first_voltage = predicted
        noise = variance + residual
        # Always reuse the SAME prior. Only the linearization center and spread move.
        gain = pp @ h / (h @ pp @ h + noise)
        target = prior + gain * (voltage - predicted + h @ (center - prior))
        j = np.eye(8) - np.outer(gain, h)
        posterior = symmetric(j @ pp @ j.T + np.outer(gain, gain) * noise)
        if i + 1 < iterations:
            center = 0.5 * (center + target)
            cov = 0.5 * (cov + posterior)
    return target, posterior, first_voltage


class Tracker:
    """Streaming estimator. Row zero initializes the current history without an update."""

    def __init__(self, model: Model, initial=None, *, iterations=5, freeze_rc=False,
                 current_sign="charge-positive"):
        if initial is None:
            if not model.synthetic:
                raise ValueError("Provide an initial SOE for a research profile")
            initial = .8
        if isinstance(initial, (bool, np.bool_)) or not 0 <= initial <= 1 or not np.isfinite(initial):
            raise ValueError("Initial SOE must be a fraction in [0, 1]")
        if current_sign not in ("charge-positive", "discharge-positive"):
            raise ValueError("Choose charge-positive or discharge-positive")
        if type(freeze_rc) is not bool:
            raise ValueError("freeze_rc must be a boolean")
        self.current_sign = current_sign
        if type(iterations) is not int or iterations not in (1, 5):
            raise ValueError("Choose 5 iterations or the one-pass ablation")
        self.model = model
        self.iterations = iterations
        self.freeze_rc = bool(freeze_rc)
        self.base = np.array(model.rc)
        self.curve = VoltageCurve(model)
        self.x = np.array([initial, 0., 0., 1., 1., 1., 1., 1.])
        pz = 0. if freeze_rc else model.scale_variance
        qz = 0. if freeze_rc else model.scale_noise
        self.p = np.diag([.01, 1e-4, 1e-4] + [pz] * 5)
        self.q = np.diag(list(model.state_noise) + [qz] * 5)
        self.previous = None

    def step(self, time_s, current_A, voltage_V):
        if any(isinstance(value, (bool, np.bool_)) for value in (time_s, current_A, voltage_V)):
            raise ValueError("Expected numeric sensor readings")
        t, current, voltage = map(float, (time_s, current_A, voltage_V))
        if not np.isfinite([t, current, voltage]).all() or voltage <= 0:
            raise ValueError("Expected finite time/current/voltage and positive voltage")
        if self.current_sign == "discharge-positive":
            current = -current
        lo, hi = self.model.current_bounds_A
        if not lo <= current <= hi:
            raise ValueError(f"Current outside [{lo:g}, {hi:g}] A after sign conversion. Check A vs mA and polarity")
        lo, hi = self.model.voltage_bounds_V
        if not lo <= voltage <= hi:
            raise ValueError(f"Voltage outside [{lo:g}, {hi:g}] V. Check V vs mV and cell vs pack")
        pred = innovation = None
        clipped, nclip = False, 0
        if self.previous is not None:
            old_t, old_current = self.previous
            if abs(t - old_t - 1.) > 1e-7:
                raise ValueError(f"Expected time {old_t + 1:g} s, received {t:g} s")
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                prior, f = predict(self.x, self.base, old_current,
                                   current * voltage, self.model.energy_Wh)
                pp = symmetric(f @ self.p @ f.T + self.q)
                x, p, pred = correct(prior, pp, voltage, current * self.base[0],
                                     self.curve, self.model.voltage_variance, self.iterations)
                if not np.isfinite(x).all() or not np.isfinite(p).all():
                    raise FloatingPointError("Non-finite filter state")
                innovation = voltage - pred
                clipped = not 0. <= x[0] <= 1.
                nclip = int(np.count_nonzero((x[3:] < .1) | (x[3:] > 10.)))
                x[0] = np.clip(x[0], 0., 1.)
                x[3:] = np.clip(x[3:], .1, 10.)
                self.x, self.p = x, p
        self.previous = (t, current)
        return Estimate(t, float(self.x[0]), pred, innovation, *(self.base * self.x[3:]),
                        clipped, nclip)

    def _settings(self):
        return json.dumps([2, self.model.as_dict(), self.iterations, self.freeze_rc, self.current_sign],
                          sort_keys=True, allow_nan=False)

    def save(self, path):
        """Save sufficient history to continue with the next sample. Refuse overwrites."""
        if self.previous is None:
            raise ValueError("No samples to save")
        file = Path(path).open("xb")
        try:
            with file:
                np.savez(file, settings=self._settings(), previous=self.previous, x=self.x, p=self.p)
        except Exception:
            Path(path).unlink(missing_ok=True)
            raise

    def restore(self, path):
        """Restore a matching checkpoint. The saved state replaces the initial SOE."""
        try:
            data = np.load(path, allow_pickle=False)
            if not isinstance(data, np.lib.npyio.NpzFile):
                raise ValueError("Expected an NPZ checkpoint")
            with data:
                if sorted(data.files) != ["p", "previous", "settings", "x"]:
                    raise ValueError("Invalid checkpoint fields")
                if data["settings"].item() != self._settings():
                    raise ValueError("Checkpoint model, polarity, mode or format mismatch. Replay with matching settings")
                arrays = [data[key] for key in ("previous", "x", "p")]
                if any(a.dtype.kind not in "iuf" for a in arrays):
                    raise ValueError("Invalid checkpoint array type")
                prev, x, p = (a.astype(float) for a in arrays)
        except (EOFError, BadZipFile, KeyError) as exc:
            raise ValueError("Unreadable or incomplete checkpoint") from exc
        if (prev.shape != (2,) or x.shape != (8,) or p.shape != (8, 8)
                or not all(np.isfinite(a).all() for a in (prev, x, p))
                or not self.model.current_bounds_A[0] <= prev[1] <= self.model.current_bounds_A[1]
                or (self.freeze_rc and (np.any(x[3:] != 1.) or np.any(p[3:, :]) or np.any(p[:, 3:])))
                or not 0 <= x[0] <= 1 or np.any((x[3:] < .1) | (x[3:] > 10.))
                or not np.allclose(p, p.T, rtol=0., atol=1e-12)
                or np.linalg.eigvalsh(p[:3, :3]).min() <= 0
                or np.linalg.eigvalsh(p).min() < -1e-10):
            raise ValueError("Invalid checkpoint state")
        self.previous, self.x, self.p = tuple(prev), x, p
