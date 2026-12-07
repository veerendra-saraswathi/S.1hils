"""Check a run, and learn from it.

    check   the run's verdict: PASS, or FAIL with each anomaly (when, how long, the
            subsystems it most likely began in, and the known fault it looks like) and each
            channel worn past its limit since the reference; and any forecast of wear
            (forecast.py)
    learn   a run the model finds nothing in, and no wear, is learned as healthy; a run
            whose faults are labelled teaches the fault classes from its anomaly; any other
            run is refused

Learning is the incremental part: each healthy run adds to what normal looks like, and each
labelled fault run to what that fault looks like, so the next check is better informed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .classify import Classes
from .detect import Anomaly, find
from .forecast import LEARN_LIMIT, Forecast, forecast, record
from .model import Model, Scores
from .run import Run


@dataclass
class Worn:
    """A channel this run sat past its limit on, against the reference: worn, not a fault."""

    subsystem: str
    channel: str
    drift: float


@dataclass
class Verdict:
    run_id: str
    anomalies: list[Anomaly]
    scores: Scores
    drift: dict[str, float] = field(default_factory=dict)  # against the reference (Model.drift)
    worn: list[Worn] = field(default_factory=list)  # most worn first
    forecast: list[Forecast] = field(default_factory=list)  # soonest first

    @property
    def passed(self) -> bool:
        return not self.anomalies and not self.worn

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "verdict": "PASS" if self.passed else "FAIL",
            "worn": [
                {"subsystem": w.subsystem, "channel": w.channel, "drift": round(w.drift, 3)}
                for w in self.worn
            ],
            "forecast": [f.to_dict() for f in self.forecast],
            "anomalies": [
                {
                    "start_s": round(a.start_s, 2),
                    "end_s": round(a.end_s, 2),
                    "duration_s": round(a.duration_s, 2),
                    "origin": a.origin,
                    "confidence": round(a.confidence, 2),
                    "class": a.fault_class,
                    "class_similarity": None if a.class_similarity is None else round(a.class_similarity, 2),
                    "suspects": [
                        {
                            "subsystem": s.subsystem,
                            "onset_s": round(s.onset_s, 2),
                            "peak": round(s.peak, 1),
                            "channels": s.channels,
                        }
                        for s in a.suspects
                    ],
                }
                for a in self.anomalies
            ],
        }


class Detector:
    """The learned model and fault classes, kept together in one file."""

    def __init__(self, model: Model, classes: Classes | None = None) -> None:
        self.model = model
        self.classes = classes or Classes()

    @classmethod
    def new(cls, run: Run) -> Detector:
        return cls(Model(run.system))

    @classmethod
    def load(cls, path: Path) -> Detector:
        model = Model.load(path)
        return cls(model, Classes.from_dict(model.extra.get("classes", {})))

    def save(self, path: Path) -> None:
        self.model.extra["classes"] = self.classes.to_dict()
        self.model.save(path)

    @property
    def history(self) -> list[dict]:
        """Each checked run's drift, oldest first (forecast.py)."""
        return self.model.extra.setdefault("history", [])

    def check(self, run: Run) -> Verdict:
        """The run's verdict. Its forecast counts this run in the trend; `record` keeps it there."""
        scores = self.model.score(run)
        anomalies = find(scores)
        for a in anomalies:
            a.fault_class, a.class_similarity = self.classes.name(a.signature)
        drift = self.model.drift(run)
        system = run.system
        # Worn explains a run that fails with nothing found in it. A fault found during the run
        # pushes the drift past its limit too; it is reported as the fault, not as wear.
        worn = (
            []
            if anomalies
            else sorted(
                (Worn(system.subsystem_of(ch), ch, d) for ch, d in drift.items() if abs(d) >= 1.0),
                key=lambda w: -abs(w.drift),
            )
        )
        fc = forecast(system, record(self.history, run.run_id, drift)) if drift and not run.faults else []
        return Verdict(run.run_id, anomalies, scores, drift, worn, fc)

    def record(self, run: Run, verdict: Verdict) -> None:
        """Add the run's drift to the history the forecast reads. A run with a labelled fault
        is not part of the bench's wear, and is left out."""
        if verdict.drift and not run.faults:
            self.model.extra["history"] = record(self.history, run.run_id, verdict.drift)

    def take_reference(self) -> None:
        """Measure drift from the model as it now stands (after maintenance: a new part)."""
        self.model.take_reference()
        self.model.extra["history"] = []

    def learn(self, run: Run, *, trust: bool = False) -> str:
        """Learn from a run; returns what was learned. `trust` takes a run as healthy without
        checking it first (the very first run, or one known good by other means)."""
        if run.faults:
            if not self.model.ready:
                raise ValueError("learn healthy runs first: a fault is found against what normal looks like")
            verdict = self.check(run)
            if not verdict.anomalies:
                return f"{run.run_id}: labelled {run.faults[0]['class']} but nothing found; not learned"
            fault = run.faults[0]
            onset = float(fault.get("onset_s", 0.0))
            # the anomaly the label describes: the first that ends after the fault began
            a = next((a for a in verdict.anomalies if a.end_s >= onset), verdict.anomalies[0])
            self.classes.learn(fault["class"], fault.get("origin", a.origin or ""), a.signature)
            return f"{run.run_id}: learned as {fault['class']} (anomaly from {a.start_s:.1f} s)"
        if self.model.ready and not trust:
            verdict = self.check(run)
            self.record(run, verdict)
            if verdict.anomalies:
                first = verdict.anomalies[0]
                return (
                    f"{run.run_id}: not learned: it is not healthy as far as the model can tell "
                    f"(anomaly from {first.start_s:.1f} s, likely {first.origin}). "
                    "Label its fault to learn it as one, or --trust it if it is known good."
                )
            most = max(verdict.drift.items(), key=lambda kv: abs(kv[1]), default=("", 0.0))
            if verdict.forecast or abs(most[1]) >= LEARN_LIMIT:
                why = (
                    verdict.forecast[0].line()
                    if verdict.forecast
                    else f"{most[0]} is {100 * min(abs(most[1]), 1):.0f}% of the way to failing since the reference"
                )
                return (
                    f"{run.run_id}: not learned: learning it would teach the model that wear is normal ({why}). "
                    "After maintenance, retake the reference; --trust it if it is known good."
                )
        self.model.learn(run)
        return f"{run.run_id}: learned as healthy ({len(self.model.runs)} healthy run(s) so far)"
