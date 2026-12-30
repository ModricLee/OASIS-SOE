"""Optional v0.10 adaptive recovery for a low-excitation start."""
from collections import deque
from math import sqrt
from typing import NamedTuple

import numpy as np

from .filter import Tracker


class RecoveryEstimate(NamedTuple):
    soe: float
    baseline: float
    weight: float
    blocks: int
    recovery_s: int | None


def _snapshot(tracker):
    return tracker.x.copy(), tracker.previous[1], tracker.p[0, 0]


def _evidence(snapshot, model, curve, rows):
    """Roll forward with the currents only, then score against terminal voltage."""
    x, previous, variance = snapshot
    s, u, v = x[:3]
    r0, r1, c1, r2, c2 = np.asarray(model.rc) * x[3:]
    a, b = np.exp(-1 / (r1 * c1)), np.exp(-1 / (r2 * c2))
    errors, slopes = [], []
    for current, measured in rows:
        u = a * u + (1 - a) * r1 * previous
        v = b * v + (1 - b) * r2 * previous
        predicted = float(curve(s)) + u + v + r0 * current
        slopes.append(float(curve(s, 1)))
        errors.append(measured - predicted)
        s = np.clip(s + current * predicted / (3600 * model.energy_Wh), 0., 1.)
        previous = current
    loss = np.mean(np.square(errors)) + np.var(errors)
    info = .01 * np.sum(np.square(slopes - np.mean(slopes))) / max(model.voltage_variance, 1e-16)
    return loss, info, variance


class _Weight:
    def __init__(self, noise):
        self.noise = noise
        self.count = 0
        self.squares = 1.
        self.gain = self.info = self.a = self.b = self.target = 0.

    def update(self, original, candidate):
        la, ia, pa = original
        lb, ib, pb = candidate
        if not all(np.isfinite(x) and x >= 0 for x in (*original, *candidate)):
            raise ValueError("Invalid prediction diagnostic")
        d = (la - lb) / max(la + lb + self.noise, 1e-16)
        self.count += 1
        self.gain += d
        self.squares += d * d
        self.info += min(ia, ib)
        self.a += pa
        self.b += pb
        if self.count >= 3:
            z2 = (max(0., self.gain) / sqrt(self.squares)) ** 2
            scale = min(1., sqrt(self.a / max(self.b, 1e-16)))
            self.target = z2 / (1 + z2) * self.info / (1 + self.info) * scale


class RecoveryTracker:
    """Keep the paper filter running. Blend only after three complete forecast blocks.

    Use one instance per uninterrupted 1 Hz recording. Times in recovery_s
    are zero-based sample indices, independent of the input time origin.
    """

    def __init__(self, model, initial, *, current_sign="charge-positive"):
        if initial is None:
            raise ValueError("Supply an initial SOE fraction")
        self._paper = Tracker(model, initial, current_sign=current_sign)
        self._model = model
        self._initial = float(initial)
        self._net = 0.
        self._history = deque(maxlen=121)
        self._candidate = None
        self._snapshots = None
        self._block = []
        self._mapping = _Weight(model.voltage_variance)
        self._weight = 0.
        self._index = -1
        self._resume = None

    def _search(self, current, voltage):
        history = self._history
        if history is None:
            return
        if self._index:
            self._net += current * voltage / (3600 * self._model.energy_Wh)
        history.append((current, voltage, self._initial + self._net))
        if len(history) < 121:
            return
        r0 = self._model.rc[0]
        edges = np.flatnonzero(abs(np.diff([r[0] for r in history])) * r0 >= .003)
        if self._index == 120:
            if abs(history[0][0] * r0) < .001 or len(edges) >= 2:
                self._history = None
            return
        if len(edges) < 2 or edges[0] != 0 or edges[-1] < 5:
            return
        # Replay the trigger exactly once. History uses charge-positive current.
        candidate = Tracker(self._model, np.clip(history[0][2], 0., 1.))
        for k, (i, v, _) in enumerate(history):
            candidate.step(k, i, v)
        self._candidate = candidate
        self._resume = self._index
        self._history = None

    def step(self, time_s, current_A, voltage_V):
        """Return SOE fractions, applied weight, block count and candidate start."""
        base = self._paper.step(time_s, current_A, voltage_V).soe
        self._index += 1
        current = self._paper.previous[1]
        voltage = float(voltage_V)
        if self._candidate is None:
            self._search(current, voltage)
        else:
            self._candidate.step(120 + self._index - self._resume, current, voltage)
        if self._candidate is None:
            return RecoveryEstimate(base, base, 0., 0, None)

        target = self._mapping.target
        self._weight += max(-1/120, min(1/120, target - self._weight))
        soe = base + self._weight * (float(self._candidate.x[0]) - base)
        # A block closed at this sample can influence only the next sample.
        if self._snapshots is not None:
            self._block.append((current, voltage))
        if len(self._block) == 60:
            pair = [_evidence(x, self._model, self._paper.curve.curve, self._block)
                    for x in self._snapshots]
            self._mapping.update(*pair)
            self._block.clear()
        if not self._block:
            self._snapshots = (_snapshot(self._paper), _snapshot(self._candidate))
        return RecoveryEstimate(float(soe), base, float(self._weight),
                                self._mapping.count, self._resume)
