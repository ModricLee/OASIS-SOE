"""Generate a repeatable illustrative pulse test without any measured samples."""
import numpy as np

from .model import VoltageCurve


def synthetic(model):
    """Return time, signed current, noisy terminal voltage and hidden simulated SOE."""
    rng = np.random.default_rng(17)
    current = np.tile(np.repeat([0., -9., -19., -3., 5., -15.], [25, 40, 20, 35, 20, 60]), 6)
    ocv = VoltageCurve(model)
    # A modest mismatch prevents the estimator from being handed the exact plant.
    r0, r1, c1, r2, c2 = np.array(model.rc) * [1.12, .85, 1.08, 1.15, .95]
    a1, a2 = np.exp(-1 / (r1 * c1)), np.exp(-1 / (r2 * c2))
    s, u1, u2 = .92, 0., 0.
    for k, i in enumerate(current):
        if k:
            u1 = a1 * u1 + r1 * (1 - a1) * current[k-1]
            u2 = a2 * u2 + r2 * (1 - a2) * current[k-1]
        clean = float(ocv(s)) + u1 + u2 + r0 * i
        if k:
            s += i * clean / (3600 * model.energy_Wh)
        yield k, i, clean + rng.normal(0., .0015), s
