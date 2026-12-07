"""What normal looks like, learned from healthy runs, one run at a time.

For each channel the model learns how it follows from its sources (System.sources): their
values now and a moment ago (lags of 1, 2 and 3 samples), their squares, and, for a channel
with memory, its own last value. Only the last: given two, a model learns to extrapolate the
channel's own trend, and then absorbs a fault that shows as a change in that trend. It is a ridge regression kept as sufficient statistics
(X'X, X'y, y'y), so a new run is added without the old ones, the fit is exact over all of them,
and it does not depend on the order the runs came in. (The thresholds and the between-run
spread do: they are measured on each run before it is learned.)

A channel's residual, scaled by its typical size in healthy runs, is its z. That size has two
parts: the noise within a run, and how far a whole run sits from the fit (a motor a little
weaker today than yesterday), learned from each run's mean residual before it was learned. The score is z
squared, averaged over half a second: about 1 while the channel follows its sources as it did
in healthy runs. A channel is flagged where its score passes its threshold, which comes from the
highest scores the model saw on healthy runs it had not yet learned, so it tightens as the
model improves. Those are kept in the channel's own units, not as scores. A score depends on
the scale at the time it was measured: kept as scores, thresholds went stale when the scale
later narrowed, and healthy runs failed wherever the fit was least exact.

Self-supervised: no labels are needed to learn. A run is learned as healthy only if the model,
as it stands, finds nothing in it (`learn` refuses a run that fails), so a fault cannot teach
the model that it is normal.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .run import Run
from .system import System

LAGS = (0, 1, 2, 3)
OWN_LAGS = (1,)
RIDGE = 1e-5
SMOOTH_S = 0.5
THRESHOLD_FLOOR = 9.0  # a score of 9 is z of 3, held for half a second
THRESHOLD_MARGIN = 1.5
RECENT_RUNS = 8  # thresholds come from the last few runs' unseen maxima
THRESHOLD_QUANTILE = 0.8  # high enough to cover how runs differ from one another
SIGMA_FLOOR = 1e-3


def design(run: Run, channel: str) -> tuple[np.ndarray, np.ndarray]:
    """The channel's features and target, from the 4th sample on (the longest lag is 3)."""
    system = run.system
    start = max(LAGS)
    n = len(run.t)
    cols = [np.ones(n - start)]
    for src in system.sources(channel):
        x = run.data[src]
        cols += [x[start - lag : n - lag] for lag in LAGS]
        cols.append(x[start:] ** 2)
    if channel in system.dynamic:
        y_all = run.data[channel]
        cols += [y_all[start - lag : n - lag] for lag in OWN_LAGS]
    return np.column_stack(cols), run.data[channel][start:]


def settled(system: System, t: np.ndarray, t0: float, z: np.ndarray) -> np.ndarray:
    """z with the samples before the system has settled (system.settle_s from the run's start
    at t0) set to 0: not judged, and not carried into the smoothed score after them."""
    if not system.settle_s:
        return z
    return np.where(t - t0 < system.settle_s, 0.0, z)


def smooth(z2: np.ndarray, rate_hz: float, acc: float = 1.0) -> np.ndarray:
    """Exponential average of z squared over about SMOOTH_S seconds, from `acc` (where the
    average stood before z2: 1 at the start of a run). It looks only backwards, as do the
    features, so a run's scores so far are the same whether it is checked whole or live."""
    alpha = 1.0 / max(1.0, SMOOTH_S * rate_hz)
    out = np.empty_like(z2)
    for i, v in enumerate(z2):
        acc += alpha * (v - acc)
        out[i] = acc
    return out


@dataclass
class ChannelModel:
    xtx: np.ndarray
    xty: np.ndarray
    yty: float = 0.0
    n: int = 0
    beta: np.ndarray | None = None
    sigma: float = 1.0
    # each learned run's peak score before learning it, times the scale squared then: in the
    # channel's own units, so the threshold keeps its meaning when the scale changes
    unseen_peak: list[float] = field(default_factory=list)
    unseen_bias: list[float] = field(
        default_factory=list
    )  # each learned run's mean residual, before learning it

    def add(self, x: np.ndarray, y: np.ndarray) -> None:
        self.xtx += x.T @ x
        self.xty += x.T @ y
        self.yty += float(y @ y)
        self.n += len(y)
        self.fit()

    def fit(self) -> None:
        n = max(self.n, 1)
        mean = self.xtx[0] / n
        var = np.maximum(np.diag(self.xtx) / n - mean**2, 0.0)
        penalty = RIDGE * n * np.maximum(var, 1e-12)
        penalty[0] = 0.0
        self.beta = np.linalg.solve(self.xtx + np.diag(penalty), self.xty)
        rss = self.yty - 2 * self.beta @ self.xty + self.beta @ self.xtx @ self.beta
        # A channel computed without noise (a controller's output, an integrator) would fit
        # almost exactly, and rounding would then look like a fault: its typical residual is
        # taken as at least SIGMA_FLOOR of how much the channel varies.
        spread = np.sqrt(max(self.yty / n - (self.xty[0] / n) ** 2, 0.0))
        self.sigma = float(max(np.sqrt(max(rss / n, 0.0)), SIGMA_FLOOR * spread, 1e-9))

    @property
    def between(self) -> float:
        """How far a healthy run's mean residual typically sits from zero."""
        recent = self.unseen_bias[-RECENT_RUNS:]
        return float(np.sqrt(np.quantile(np.square(recent), THRESHOLD_QUANTILE))) if recent else 0.0

    @property
    def scale(self) -> float:
        return float(np.hypot(self.sigma, self.between))

    @property
    def threshold(self) -> float:
        recent = self.unseen_peak[-RECENT_RUNS:]
        if not recent:
            return float("inf")
        peak = float(np.quantile(recent, THRESHOLD_QUANTILE)) / self.scale**2
        return max(THRESHOLD_FLOOR, THRESHOLD_MARGIN * peak)


@dataclass
class Scores:
    """A run as the model sees it: per channel, the signed z and the smoothed score."""

    run: Run
    t: np.ndarray
    z: dict[str, np.ndarray]
    score: dict[str, np.ndarray]
    threshold: dict[str, float]


@dataclass
class Reference:
    """A channel's fit, scale and threshold as they stood at a moment, kept fixed: what drift
    is measured against (forecast.py), so that learning does not hide slow wear."""

    beta: np.ndarray
    scale: float
    threshold: float


DRIFT_S = 2.0
DRIFT_QUANTILE = 0.99
CONFIRM_AT = 1.5  # detect.CONFIRM: a stretch must reach this times its threshold
REFERENCE_RUNS = 5  # the reference is taken once the model has learned this many healthy runs


class Model:
    def __init__(self, system: System) -> None:
        self.system = system
        self.channels: dict[str, ChannelModel] = {}
        self.runs: list[str] = []
        self.extra: dict = {}  # kept with the model: the fault classes (check.py), the run history
        self.reference: dict[str, Reference] = {}
        self.reference_at: int = 0  # healthy runs learned when the reference was taken

    def take_reference(self) -> None:
        self.reference = {
            ch: Reference(m.beta.copy(), m.scale, m.threshold) for ch, m in self.channels.items()
        }
        self.reference_at = len(self.runs)

    def drift(self, run: Run) -> dict[str, float]:
        """For each channel, how near the run came to failing against the reference, from how
        far it sat off the reference for seconds at a time: its z against the reference,
        averaged over DRIFT_S, at whichever of its DRIFT_QUANTILE and 1 - DRIFT_QUANTILE is
        further from 0, signed; over the z that, held, fails a run (its score then reaches
        CONFIRM_AT times the threshold). ±1 is where a run starts to fail on that channel; a
        healthy run sits near 0, either side, as noise averages out over DRIFT_S. It moves in
        step with an offset that wear causes, and the sign keeps a part that varies a little
        from run to run apart from one wearing one way. Empty with no reference."""
        out = {}
        alpha = 1.0 / max(1.0, DRIFT_S * self.system.rate_hz)
        for ch, r in self.reference.items():
            x, y = design(run, ch)
            z = (y - x @ r.beta) / r.scale
            t = run.t[max(LAGS) :]
            if self.system.settle_s and (t - run.t[0] >= self.system.settle_s).any():
                z = z[t - run.t[0] >= self.system.settle_s]
            held = np.empty_like(z)
            acc = 0.0
            for i, v in enumerate(z):
                acc += alpha * (v - acc)
                held[i] = acc
            limit = np.sqrt(max(CONFIRM_AT * r.threshold - 1.0, 1.0))
            hi, lo = np.quantile(held, [DRIFT_QUANTILE, 1 - DRIFT_QUANTILE])
            out[ch] = float(hi if abs(hi) >= abs(lo) else lo) / limit
        return out

    @property
    def ready(self) -> bool:
        return bool(self.runs)

    def _check_system(self, run: Run) -> None:
        if run.system.to_dict() != self.system.to_dict():
            raise ValueError(
                f"run {run.run_id} is of system {run.system.name}, not the one this model learned"
            )

    def score(self, run: Run) -> Scores:
        self._check_system(run)
        if not self.ready:
            raise ValueError("the model has learned no runs yet")
        start = max(LAGS)
        z, score = {}, {}
        for ch in self.system.judged:
            z[ch] = settled(self.system, run.t[start:], run.t[0], self.z(run, ch))
            score[ch] = smooth(z[ch] ** 2, self.system.rate_hz)
        return Scores(run, run.t[start:], z, score, self.thresholds())

    def z(self, run: Run, channel: str) -> np.ndarray:
        """The channel's scaled residual, from the 4th sample of `run` on."""
        m = self.channels[channel]
        x, y = design(run, channel)
        return (y - x @ m.beta) / m.scale

    def thresholds(self) -> dict[str, float]:
        return {ch: self.channels[ch].threshold for ch in self.system.judged}

    def learn(self, run: Run) -> None:
        """Add a healthy run. The caller decides it is healthy (see check.learn)."""
        self._check_system(run)
        before = self.score(run) if self.ready else None
        before_scale = {ch: self.channels[ch].scale for ch in self.system.judged} if before else {}
        for ch in self.system.judged:
            x, y = design(run, ch)
            m = self.channels.get(ch)
            if m is None:
                k = x.shape[1]
                m = self.channels[ch] = ChannelModel(np.zeros((k, k)), np.zeros(k))
            m.add(x, y)
            if before is not None:
                m.unseen_peak.append(float(before.score[ch].max()) * before_scale[ch] ** 2)
                m.unseen_bias.append(float(before.z[ch].mean()) * before_scale[ch])
        self.runs.append(run.run_id)
        if before is None:  # the first run: only its own fit to go on, so a wide margin
            after = self.score(run)
            for ch in self.system.judged:
                m = self.channels[ch]
                m.unseen_peak.append(float(after.score[ch].max()) * 4 * m.scale**2)
        if not self.reference and len(self.runs) >= REFERENCE_RUNS:
            self.take_reference()

    # ------------------------------------------------------------------ persistence

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        meta = {
            "system": self.system.to_dict(),
            "runs": self.runs,
            "extra": self.extra,
            "channels": {},
            "reference": {
                ch: {"scale": r.scale, "threshold": r.threshold} for ch, r in self.reference.items()
            },
            "reference_at": self.reference_at,
        }
        for ch, r in self.reference.items():
            arrays[f"{ch}.ref_beta"] = r.beta
        for ch, m in self.channels.items():
            arrays[f"{ch}.xtx"], arrays[f"{ch}.xty"] = m.xtx, m.xty
            meta["channels"][ch] = {
                "yty": m.yty,
                "n": m.n,
                "unseen_peak": m.unseen_peak,
                "unseen_bias": m.unseen_bias,
            }
        arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
        with path.open("wb") as f:
            np.savez_compressed(f, **arrays)

    @classmethod
    def load(cls, path: Path) -> Model:
        with np.load(path) as f:
            meta = json.loads(bytes(f["meta"]).decode())
            model = cls(System.from_dict(meta["system"]))
            model.runs = meta["runs"]
            model.extra = meta.get("extra", {})
            for ch, c in meta["channels"].items():
                m = ChannelModel(
                    f[f"{ch}.xtx"],
                    f[f"{ch}.xty"],
                    c["yty"],
                    c["n"],
                    unseen_peak=c.get("unseen_peak", []),
                    unseen_bias=c.get("unseen_bias", []),
                )
                m.fit()
                if "unseen_peak" not in c:  # saved before 0.3: peak scores, in the scale of the time
                    m.unseen_peak = [v * m.scale**2 for v in c.get("unseen_max", [])]
                model.channels[ch] = m
            for ch, r in meta.get("reference", {}).items():
                model.reference[ch] = Reference(f[f"{ch}.ref_beta"], r["scale"], r["threshold"])
            model.reference_at = meta.get("reference_at", 0)
        return model
