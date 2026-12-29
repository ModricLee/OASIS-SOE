"""Calibration and one-second two-branch equivalent-circuit dynamics."""
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator


@dataclass(frozen=True)
class Model:
    energy_Wh: float
    rc: tuple                 # R0, R1, C1, R2, C2 in ohms and farads
    soe: tuple                # OCV abscissas as fractions
    ocv_V: tuple              # include any calibrated offset exactly once
    state_noise: tuple        # Qs, Qu1, Qu2 per one-second step
    voltage_variance: float   # V^2
    scale_variance: float     # initial variance of each RC multiplier
    scale_noise: float        # random-walk variance per step
    current_bounds_A: tuple   # admissible input after conversion to charge positive
    voltage_bounds_V: tuple   # admissible terminal voltage for this data source
    synthetic: bool

    def __post_init__(self):
        if type(self.synthetic) is not bool:
            raise ValueError("synthetic must be a boolean")
        for field in fields(self):
            key = field.name
            if key == "synthetic":
                continue
            values = getattr(self, key)
            vector = key in {"rc", "soe", "ocv_V", "state_noise", "current_bounds_A", "voltage_bounds_V"}
            if vector and any(isinstance(v, (bool, np.bool_)) for v in np.atleast_1d(np.asarray(values, dtype=object)).flat):
                raise ValueError(f"Boolean in numerical field: {key}")
            a = np.asarray(values)
            if a.ndim != int(vector) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
                raise ValueError(f"Invalid numerical field: {key}")
            object.__setattr__(self, key, tuple(map(float, a)) if vector else float(a))
        for bounds in (self.current_bounds_A, self.voltage_bounds_V):
            if len(bounds) != 2 or bounds[0] >= bounds[1]:
                raise ValueError("Each input interval must be [minimum, maximum] with minimum < maximum")
        if self.voltage_bounds_V[0] <= 0:
            raise ValueError("Voltage input bounds must be positive")
        if len(self.rc) != 5 or min(self.rc) <= 0 or self.energy_Wh <= 0:
            raise ValueError("Supply positive energy and five positive R0,R1,C1,R2,C2 values")
        if len(self.state_noise) != 3 or min(self.state_noise) <= 0 or self.voltage_variance <= 0:
            raise ValueError("Supply three positive state variances and positive voltage variance")
        if min(self.scale_variance, self.scale_noise) < 0:
            raise ValueError("Parameter variances must be nonnegative")
        if (len(self.soe) < 2 or len(self.soe) != len(self.ocv_V)
                or self.soe[0] != 0 or self.soe[-1] != 1
                or np.any(np.diff(self.soe) <= 0) or np.any(np.diff(self.ocv_V) < 0)
                or min(self.ocv_V) <= 0 or self.ocv_V[-1] == self.ocv_V[0]):
            raise ValueError("Use increasing SOE knots from 0 to 1 and nonconstant, nondecreasing positive OCV")
        if (self.voltage_bounds_V[0] > self.ocv_V[-1] or self.voltage_bounds_V[1] < self.ocv_V[0]):
            raise ValueError("OCV and input voltage ranges are disjoint. Check voltage units")

    @classmethod
    def load(cls, path):
        def unique(pairs):
            values = {}
            for key, value in pairs:
                if key in values:
                    raise ValueError(f"Duplicate model field: {key}")
                values[key] = value
            return values
        obj = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
        if not isinstance(obj, dict) or set(obj) != {f.name for f in fields(cls)}:
            raise ValueError("Check model fields against examples/synthetic.json, including input bounds and synthetic")
        return cls(**obj)

    def as_dict(self):
        return asdict(self)


class VoltageCurve:
    """Monotone cubic interpolation with linear continuation for cubature points."""

    def __init__(self, model):
        self.curve = PchipInterpolator(model.soe, model.ocv_V, extrapolate=False)
        self.slopes = np.maximum(self.curve([0., 1.], 1), 0.05)

    def __call__(self, s):
        v = self.curve(np.clip(s, 0., 1.))
        return v + self.slopes[0] * np.minimum(s, 0.) + self.slopes[1] * np.maximum(s - 1., 0.)


def predict(x, base, previous_current, power, energy_Wh):
    """Return the next mean and its Jacobian in normalized RC coordinates."""
    y = x.copy()
    y[0] += power / (3600 * energy_Wh)
    jac = np.eye(8)
    theta = base * x[3:]
    for row, ri, ci in ((1, 1, 2), (2, 3, 4)):
        r, c = theta[ri], theta[ci]
        a = np.exp(-1. / (r * c))
        delta = x[row] - r * previous_current
        y[row] = a * x[row] + r * (1 - a) * previous_current
        jac[row, row] = a
        jac[row, 3 + ri] = base[ri] * (a * delta / (r*r*c) + (1 - a) * previous_current)
        jac[row, 3 + ci] = base[ci] * a * delta / (r*c*c)
    return y, jac
