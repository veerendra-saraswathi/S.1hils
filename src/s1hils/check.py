"""Check a run, and learn from it.

    check   the run's verdict (PASS, or FAIL with each anomaly: when, how long, the
            subsystems it most likely began in, and the known fault it looks like)
    learn   a run the model finds nothing in is learned as healthy; a run whose faults are
            labelled teaches the fault classes from its anomaly; any other run is refused

Learning is the incremental part: each healthy run adds to what normal looks like, and each
labelled fault run to what that fault looks like, so the next check is better informed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .classify import Classes
from .detect import Anomaly, find
from .model import Model, Scores
from .run import Run


@dataclass
class Verdict:
    run_id: str
    passed: bool
    anomalies: list[Anomaly]
    scores: Scores

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "verdict": "PASS" if self.passed else "FAIL",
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

    def check(self, run: Run) -> Verdict:
        scores = self.model.score(run)
        anomalies = find(scores)
        for a in anomalies:
            a.fault_class, a.class_similarity = self.classes.name(a.signature)
        return Verdict(run.run_id, not anomalies, anomalies, scores)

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
            if verdict.anomalies:
                first = verdict.anomalies[0]
                return (
                    f"{run.run_id}: not learned: it is not healthy as far as the model can tell "
                    f"(anomaly from {first.start_s:.1f} s, likely {first.origin}). "
                    "Label its fault to learn it as one, or --trust it if it is known good."
                )
        self.model.learn(run)
        return f"{run.run_id}: learned as healthy ({len(self.model.runs)} healthy run(s) so far)"
