"""One HILS run on disk: a directory with

    run.json   the system (system.py), the run's id, and, when known, what went wrong:
               "faults": [{"class", "origin", "onset_s"}]  (absent or [] for a healthy run;
               a run whose faults are not known has no "faults" key)
    data.csv   one row per sample: t (seconds from the start), then every channel

The faults are labels for learning fault classes and for evaluation. Detection never reads them.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .system import System


@dataclass
class Run:
    run_id: str
    system: System
    t: np.ndarray
    data: dict[str, np.ndarray]
    faults: list[dict[str, Any]] | None = None  # None: not known
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = [ch for ch in self.system.channels if ch not in self.data]
        if missing:
            raise ValueError(f"run {self.run_id} lacks channels {missing}")
        for ch, values in self.data.items():
            if len(values) != len(self.t):
                raise ValueError(f"run {self.run_id}: {ch} has {len(values)} samples, t has {len(self.t)}")

    @property
    def healthy(self) -> bool | None:
        return None if self.faults is None else not self.faults

    @property
    def seconds(self) -> float:
        return float(self.t[-1] - self.t[0]) if len(self.t) else 0.0

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        head: dict[str, Any] = {"run_id": self.run_id, "system": self.system.to_dict(), **self.meta}
        if self.faults is not None:
            head["faults"] = self.faults
        (directory / "run.json").write_text(json.dumps(head, indent=2) + "\n")
        channels = self.system.channels
        table = np.column_stack([self.t, *(self.data[ch] for ch in channels)])
        with (directory / "data.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", *channels])
            for row in table:
                w.writerow([f"{v:.10g}" for v in row])

    @classmethod
    def read(cls, directory: Path) -> Run:
        head = json.loads((directory / "run.json").read_text())
        system = System.from_dict(head.pop("system"))
        run_id = head.pop("run_id", directory.name)
        faults = head.pop("faults", None)
        with (directory / "data.csv").open(newline="") as f:
            r = csv.reader(f)
            header = next(r)
            rows = np.array([[float(v) for v in row] for row in r], dtype=float)
        if not len(rows):
            raise ValueError(f"{directory}/data.csv has no samples")
        cols = {name: rows[:, i] for i, name in enumerate(header)}
        if "t" not in cols:
            raise ValueError(f"{directory}/data.csv has no t column")
        return cls(run_id, system, cols.pop("t"), cols, faults, head)
