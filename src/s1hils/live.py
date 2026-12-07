"""Checking a run while it is being recorded.

The bench's recorder writes the run's directory as it goes: run.json first, then data.csv a
few rows at a time (run.py's format). `follow` reads the rows as they are appended; the run
ends when the recorder creates a file named `done` in the directory, or when no rows have
come for a while.

`LiveCheck` scores the new rows only, carrying on from where the last ones left off. The
features and the score look only backwards, so the scores so far are exactly those that
checking the finished run gives: an anomaly reported live is one the finished run's check
reports too, and the verdict at the end is the same check. What is not yet known live is how
an anomaly ends, and its origin and class can change as more of it is seen: each change is
reported as an event.

    began     an anomaly has been confirmed (its start is when it began, `at_s` when it was seen)
    origin    its most likely origin changed
    class     the known fault it looks like changed
    quiet     nothing in it has passed a threshold for QUIET_S
    resumed   it went on after being quiet

It only reads: nothing is sent to the bench or the vehicle.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .check import Detector, Verdict
from .detect import Anomaly, find
from .model import LAGS, Scores, settled, smooth
from .run import Run
from .system import System

QUIET_S = 5.0


@dataclass
class Event:
    at_s: float  # run time when it was seen
    kind: str
    anomaly: int  # numbered from 1, in the order they began
    start_s: float
    end_s: float
    origin: str | None
    confidence: float
    fault_class: str | None

    def line(self) -> str:
        what = {
            "began": f"anomaly {self.anomaly} began at {self.start_s:.1f} s",
            "origin": f"anomaly {self.anomaly}: most likely origin now",
            "class": f"anomaly {self.anomaly}: now looks like",
            "quiet": f"anomaly {self.anomaly} quiet since {self.end_s:.1f} s ({self.end_s - self.start_s:.1f} s long)",
            "resumed": f"anomaly {self.anomaly} resumed",
        }[self.kind]
        if self.kind in ("began", "origin", "resumed"):
            what += f", origin {self.origin} ({100 * self.confidence:.0f}%)"
        if self.kind in ("began", "class"):
            what += f", looks like {self.fault_class or 'unknown fault'}"
        return f"{self.at_s:7.1f} s  {what}"

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: round(v, 2) if isinstance(v, float) else v for k, v in d.items()}


@dataclass
class _Seen:
    number: int
    start_s: float
    end_s: float
    origin: str | None
    fault_class: str | None
    quiet: bool = False


class LiveCheck:
    """Feed it a run's rows as they come; it returns what changed."""

    def __init__(self, det: Detector, system: System, run_id: str, meta: dict | None = None) -> None:
        det.model._check_system(Run(run_id, system, np.zeros(0), {ch: np.zeros(0) for ch in system.channels}))
        if not det.model.ready:
            raise ValueError("the model has learned no runs yet")
        self.det, self.system, self.run_id = det, system, run_id
        self.meta = meta or {}
        self.faults: list | None = None
        self._t: list[np.ndarray] = []
        self._data: dict[str, list[np.ndarray]] = {ch: [] for ch in system.channels}
        self._n = 0
        self._z: dict[str, list[np.ndarray]] = {ch: [] for ch in system.judged}
        self._score: dict[str, list[np.ndarray]] = {ch: [] for ch in system.judged}
        self._acc = {ch: 1.0 for ch in system.judged}
        self._scored = 0  # samples scored so far (from the 4th on)
        self._seen: list[_Seen] = []
        self._thresholds = det.model.thresholds()

    @property
    def now(self) -> float:
        return float(self._t[-1][-1]) if self._n else 0.0

    def run(self) -> Run:
        t = np.concatenate(self._t) if self._t else np.zeros(0)
        data = {ch: np.concatenate(v) if v else np.zeros(0) for ch, v in self._data.items()}
        return Run(self.run_id, self.system, t, data, self.faults, self.meta)

    def feed(self, t: np.ndarray, data: dict[str, np.ndarray]) -> list[Event]:
        if not len(t):
            return []
        self._t.append(np.asarray(t, float))
        for ch in self.system.channels:
            self._data[ch].append(np.asarray(data[ch], float))
        self._n += len(t)
        start = max(LAGS)
        if self._n <= start:
            return []
        # the new rows (from row _scored + start on), with the `start` rows before them that
        # their features need
        window = self._tail(self._scored)
        for ch in self.system.judged:
            zc = settled(self.system, window.t[start:], float(self._t[0][0]), self.det.model.z(window, ch))
            self._z[ch].append(zc)
            sc = smooth(zc**2, self.system.rate_hz, self._acc[ch])
            self._acc[ch] = float(sc[-1])
            self._score[ch].append(sc)
        self._scored = self._n - start
        return self._events()

    def _tail(self, lo: int) -> Run:
        """Rows lo.. of the run so far."""
        run = self.run()
        return Run(self.run_id, self.system, run.t[lo:], {ch: v[lo:] for ch, v in run.data.items()})

    def scores(self) -> Scores:
        run = self.run()
        start = max(LAGS)
        z = {ch: np.concatenate(v) for ch, v in self._z.items()}
        score = {ch: np.concatenate(v) for ch, v in self._score.items()}
        return Scores(run, run.t[start:], z, score, dict(self._thresholds))

    def anomalies(self) -> list[Anomaly]:
        found = find(self.scores())
        for a in found:
            a.fault_class, a.class_similarity = self.det.classes.name(a.signature)
        return found

    def _events(self) -> list[Event]:
        now = self.now
        out: list[Event] = []

        def event(kind: str, s: _Seen, a: Anomaly) -> None:
            out.append(Event(now, kind, s.number, a.start_s, a.end_s, a.origin, a.confidence, a.fault_class))

        for a in self.anomalies():
            s = next((s for s in self._seen if s.start_s <= a.end_s and a.start_s <= s.end_s), None)
            if s is None:
                s = _Seen(len(self._seen) + 1, a.start_s, a.end_s, a.origin, a.fault_class)
                self._seen.append(s)
                event("began", s, a)
            else:
                if a.end_s > s.end_s and s.quiet:
                    s.quiet = False
                    event("resumed", s, a)
                elif a.origin != s.origin:
                    event("origin", s, a)
                if a.fault_class != s.fault_class:
                    event("class", s, a)
                s.start_s, s.end_s = min(s.start_s, a.start_s), max(s.end_s, a.end_s)
                s.origin, s.fault_class = a.origin, a.fault_class
            if not s.quiet and now - a.end_s >= QUIET_S:
                s.quiet = True
                event("quiet", s, a)
        return out

    def verdict(self) -> Verdict:
        """The finished run's check: the same as `s1hils check` on the recorded run."""
        return self.det.check(self.run())


# --------------------------------------------------------------------------- reading a run as it is written


def follow(
    directory: Path, idle_s: float = 10.0, poll_s: float = 0.2, wait_s: float = 60.0
) -> Iterator[tuple[dict, np.ndarray]]:
    """Yields run.json's contents, then each batch of new rows as (header, rows) pairs: the
    header is data.csv's column names, rows a 2-D array. Only whole lines are read. Ends when
    `done` exists and every row has been read, or after idle_s with no new rows."""
    deadline = time.monotonic() + wait_s
    head_file, data_file = directory / "run.json", directory / "data.csv"
    while not (head_file.exists() and data_file.exists()):
        if time.monotonic() > deadline:
            raise TimeoutError(f"{directory}: no run.json and data.csv after {wait_s:.0f} s")
        time.sleep(poll_s)
    head = json.loads(head_file.read_text())
    header: list[str] | None = None
    offset, last_new = 0, time.monotonic()
    yield head, np.zeros((0, 0))
    while True:
        done = (directory / "done").exists()  # before reading, so no row written before it is missed
        with data_file.open("rb") as f:
            f.seek(offset)
            chunk = f.read()
        cut = chunk.rfind(b"\n") + 1
        lines = chunk[:cut].decode().splitlines()
        offset += cut
        if header is None and lines:
            header = lines.pop(0).split(",")
        if lines and header is not None:
            last_new = time.monotonic()
            rows = np.array([[float(v) for v in ln.split(",")] for ln in lines if ln], dtype=float)
            yield {"columns": header}, rows
        elif done or time.monotonic() - last_new > idle_s:
            return
        else:
            time.sleep(poll_s)


def watch(
    det: Detector, directory: Path, idle_s: float = 10.0, poll_s: float = 0.2
) -> Iterator[Event | Verdict]:
    """Check the run being written to `directory`: its events as they happen, then the verdict."""
    stream = follow(directory, idle_s, poll_s)
    head, _ = next(stream)
    system = System.from_dict(head.pop("system"))
    live = LiveCheck(det, system, head.pop("run_id", directory.name))
    live.faults = head.pop("faults", None)
    live.meta = head
    for cols, rows in stream:
        names = cols["columns"]
        if names[0] != "t" or set(names[1:]) != set(system.channels):
            raise ValueError(f"{directory}/data.csv: its columns are not the system's channels")
        yield from live.feed(rows[:, 0], {ch: rows[:, i] for i, ch in enumerate(names) if ch != "t"})
    yield live.verdict()


# --------------------------------------------------------------------------- writing a run as a bench would


def replay(run: Run, directory: Path, speed: float = 1.0, block_s: float = 0.1) -> None:
    """Write a recorded run to `directory` as a bench recorder would, block_s of run time at a
    time, at `speed` times real time; then `done`. For trying `watch` without a bench."""
    (directory / "done").unlink(missing_ok=True)
    run.write_head(directory)
    block = max(1, round(block_s * run.system.rate_hz))
    with (directory / "data.csv").open("w", newline="") as f:
        f.write(run.header_line())
        f.flush()
        for a in range(0, len(run.t), block):
            f.writelines(run.rows(a, a + block))
            f.flush()
            if speed > 0:
                time.sleep(block / run.system.rate_hz / speed)
    (directory / "done").touch()
