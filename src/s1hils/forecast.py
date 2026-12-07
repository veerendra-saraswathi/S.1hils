"""Forecasting a failure from the trend across runs: a part that wears a little each run.

Each check records, for every channel, how near the run came to failing against the model's
*reference* (Model.drift): ±1 is where a run starts to fail on that channel, and a healthy
run sits near 0. The reference is the fit as it stood once the model had learned its
first few healthy runs, kept fixed.

Measuring against the model as it learns would hide wear. Each slightly worn run that passes
is learned, and normal moves with the wear. On the simulated bench, a wearing motor then
fails a check at run 18 instead of run 11 (evaluate.py).

This cannot see wear that is small next to how much healthy runs vary. On the bench, a
healthy battery's runs already vary by about 0.4, so battery wear crosses ±1 at random
before its trend is clear, and it is not forecast.

For each channel, a straight line is fitted to the drift of the last WINDOW runs. A channel
is forecast to fail when all of these hold:

- the slope is clear of the scatter (its t statistic is at least MIN_T);
- the drift has moved at least MIN_RISE over the window;
- the line reaches ±1, the way it is moving, within HORIZON runs of the latest (0 runs left:
  it is there now).

Learning is gated too. A run is not learned as healthy if it has a forecast, or if its drift
has passed LEARN_LIMIT on any channel (check.py). So the model does not learn wear as normal
either. After maintenance, retake the reference (`s1hils reference`).

A forecast names, as the likely worn part, the subsystem whose channel will reach ±1
soonest. This is the same principle as root cause (detect.py): the worn part is the one that
stops following its inputs most.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .system import System

WINDOW = 10
MIN_RUNS = 5
MIN_T = 6.0
MIN_RISE = 0.15
HORIZON = 30
LEARN_LIMIT = 0.7
KEEP = 50  # runs of history kept with the model


@dataclass
class Forecast:
    subsystem: str
    channel: str
    drift: float  # the fitted drift at the latest run; ±1 is failing
    per_run: float  # how much it moves each run
    runs_left: float  # runs until it reaches ±1, from the latest
    runs: int  # runs the trend is fitted to

    def line(self) -> str:
        left = (
            "at the limit now"
            if self.runs_left < 0.5
            else f"about {math.ceil(self.runs_left)} run(s) left at the current rate"
        )
        return (
            f"{self.subsystem} is wearing: {self.channel} is {100 * min(abs(self.drift), 1):.0f}% of the way "
            f"to failing, {left}"
        )

    def to_dict(self) -> dict:
        return {
            "subsystem": self.subsystem,
            "channel": self.channel,
            "drift": round(self.drift, 3),
            "per_run": round(self.per_run, 4),
            "runs_left": round(self.runs_left, 1),
            "runs": self.runs,
        }


def _trend(ys: list[float]) -> tuple[float, float, float]:
    """The fitted value at the latest point, the slope and its t statistic."""
    n = len(ys)
    x = np.arange(n, dtype=float)
    y = np.asarray(ys, dtype=float)
    xm = x - x.mean()
    sxx = float(xm @ xm)
    slope = float(xm @ (y - y.mean())) / sxx
    fitted = y.mean() + slope * xm
    resid = y - fitted
    se = math.sqrt(max(float(resid @ resid) / (n - 2), 1e-12) / sxx)
    return float(fitted[-1]), slope, slope / se  # signed


def forecast(system: System, history: list[dict]) -> list[Forecast]:
    """Forecasts from a run history (oldest first: {"run_id", "drift": {channel: drift}}),
    soonest first, one per subsystem."""
    recent = history[-WINDOW:]
    found: dict[str, Forecast] = {}
    for ch in system.judged:
        ys = [h["drift"][ch] for h in recent if ch in h["drift"]]
        if len(ys) < MIN_RUNS:
            continue
        now, slope, t = _trend(ys)
        if abs(t) < MIN_T or abs(slope) * (len(ys) - 1) < MIN_RISE:
            continue
        target = 1.0 if slope > 0 else -1.0
        left = max(0.0, (target - now) / slope)
        if left > HORIZON:
            continue
        sub = system.subsystem_of(ch)
        f = Forecast(sub, ch, now, slope, left, len(ys))
        if sub not in found or left < found[sub].runs_left:
            found[sub] = f
    return sorted(found.values(), key=lambda f: f.runs_left)


def record(history: list[dict], run_id: str, drift: dict[str, float]) -> list[dict]:
    """The history with this run's drift added (replacing an earlier check of the same run)."""
    kept = [h for h in history if h["run_id"] != run_id]
    return [*kept, {"run_id": run_id, "drift": {ch: round(v, 5) for ch, v in drift.items()}}][-KEEP:]
