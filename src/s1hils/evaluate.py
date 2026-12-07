"""How well it works, and how that changes as it learns: the learning curve.

The bench makes a fixed test set (healthy runs, and every fault at random onsets and at
severities from 20% to full, none of them ever learned). The detector then learns healthy runs one at a time,
the first BASELINE of them trusted and the rest only if it finds nothing in them, and one
labelled run of each fault per round. After each step it checks the whole test set:

    false_alarms   healthy test runs it failed
    detected       fault runs with an anomaly that ends after the fault began
    early          fault runs with an anomaly that ends before the fault began (a false alarm)
    delay_s        mean seconds from the fault's onset to the anomaly's start
    origin         detected faults whose most likely subsystem is where the fault was
    class          detected faults named as their class

The test runs and the training runs come from different seeds.

Then, with everything learned, the same test set checked live (live.py), fed BLOCK_S of run
time at a time as a bench recorder would write it:

    alerted        fault runs with a live alert for an anomaly that ends after the fault began
    false_alarms   healthy test runs with any live alert
    alert_s        mean seconds from the fault's onset to its live alert
    confirm_s      mean seconds from the anomaly's start to its live alert (how long it takes
                   to be sure)
    origin, class  right at the moment of the alert, before the rest of the run is seen
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .bench import FAULTS, simulate
from .check import Detector
from .live import LiveCheck
from .run import Run

BASELINE = 3
TRAIN_SEEDS = 1000
TEST_SEEDS = 5000
BLOCK_S = 0.5


@dataclass
class Point:
    healthy_runs: int
    labelled_per_class: int
    false_alarms: int
    healthy_tests: int
    detected: int
    early: int
    fault_tests: int
    delay_s: float
    origin_right: int
    class_right: int

    def line(self) -> str:
        d = max(self.detected, 1)
        return (
            f"{self.healthy_runs:3d} healthy, {self.labelled_per_class} labelled/class: "
            f"false alarms {self.false_alarms}/{self.healthy_tests}  "
            f"detected {self.detected}/{self.fault_tests}  early {self.early}  "
            f"delay {self.delay_s:4.1f} s  origin {self.origin_right}/{self.detected} ({100 * self.origin_right / d:3.0f}%)  "
            f"class {self.class_right}/{self.detected} ({100 * self.class_right / d:3.0f}%)"
        )


def test_set(per_fault: int, healthy: int) -> list[Run]:
    runs = [simulate(seed=TEST_SEEDS + i, run_id=f"test-healthy-{i}") for i in range(healthy)]
    for f in FAULTS:
        # severities spread from subtle (20%) to full, so the curve shows what learning buys
        runs += [
            simulate(
                seed=TEST_SEEDS + 100 + i,
                fault=f,
                severity=0.2 + 0.8 * i / max(per_fault - 1, 1),
                run_id=f"test-{f}-{i}",
            )
            for i in range(per_fault)
        ]
    return runs


def measure(det: Detector, tests: list[Run], labelled: int) -> Point:
    fa = ht = detected = early = ft = origin = klass = 0
    delays = []
    for run in tests:
        verdict = det.check(run)
        if not run.faults:
            ht += 1
            fa += not verdict.passed
            continue
        ft += 1
        fault = run.faults[0]
        onset = fault["onset_s"]
        early += any(a.end_s < onset for a in verdict.anomalies)
        hit = next((a for a in verdict.anomalies if a.end_s >= onset), None)
        if hit is None:
            continue
        detected += 1
        delays.append(max(0.0, hit.start_s - onset))
        origin += hit.origin == fault["origin"]
        klass += hit.fault_class == fault["class"]
    return Point(
        len(det.model.runs),
        labelled,
        fa,
        ht,
        detected,
        early,
        ft,
        sum(delays) / len(delays) if delays else 0.0,
        origin,
        klass,
    )


@dataclass
class LivePoint:
    healthy_runs: int
    false_alarms: int
    healthy_tests: int
    alerted: int
    fault_tests: int
    alert_s: float
    confirm_s: float
    origin_right: int
    class_right: int

    def line(self) -> str:
        d = max(self.alerted, 1)
        return (
            f"live, {self.healthy_runs} healthy: false alarms {self.false_alarms}/{self.healthy_tests}  "
            f"alerted {self.alerted}/{self.fault_tests}  {self.alert_s:.1f} s after the fault began "
            f"({self.confirm_s:.1f} s to confirm)  at the alert: origin {self.origin_right}/{self.alerted} "
            f"({100 * self.origin_right / d:3.0f}%)  class {self.class_right}/{self.alerted} "
            f"({100 * self.class_right / d:3.0f}%)"
        )


def measure_live(det: Detector, tests: list[Run]) -> LivePoint:
    fa = ht = alerted = ft = origin = klass = 0
    alert, confirm = [], []
    for run in tests:
        live = LiveCheck(det, run.system, run.run_id)
        block = max(1, round(BLOCK_S * run.system.rate_hz))
        began = []
        for a in range(0, len(run.t), block):
            got = live.feed(run.t[a : a + block], {ch: v[a : a + block] for ch, v in run.data.items()})
            began += [e for e in got if e.kind == "began"]
        if not run.faults:
            ht += 1
            fa += bool(began)
            continue
        ft += 1
        fault = run.faults[0]
        hit = next((e for e in began if e.at_s >= fault["onset_s"]), None)
        if hit is None:
            continue
        alerted += 1
        alert.append(hit.at_s - fault["onset_s"])
        confirm.append(hit.at_s - hit.start_s)
        origin += hit.origin == fault["origin"]
        klass += hit.fault_class == fault["class"]
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return LivePoint(len(det.model.runs), fa, ht, alerted, ft, mean(alert), mean(confirm), origin, klass)


def curve(steps: int = 12, per_fault: int = 5, healthy_tests: int = 10, log=print) -> list[Point | LivePoint]:
    tests = test_set(per_fault, healthy_tests)
    det: Detector | None = None
    points: list[Point | LivePoint] = []
    labelled = 0
    seed = TRAIN_SEEDS
    for step in range(steps):
        run = simulate(seed=seed, run_id=f"train-healthy-{step}")
        seed += 1
        det = det or Detector.new(run)
        log("  " + det.learn(run, trust=step < BASELINE))
        if step + 1 >= BASELINE and (step + 1 - BASELINE) % 2 == 0 and labelled < 3:
            for f in FAULTS:
                log("  " + det.learn(simulate(seed=seed, fault=f, run_id=f"train-{f}-{labelled}")))
                seed += 1
            labelled += 1
        if step + 1 >= BASELINE:
            p = measure(det, tests, labelled)
            points.append(p)
            log(p.line())
    assert det is not None
    lp = measure_live(det, tests)
    log(lp.line())
    points.append(lp)
    return points


def write(points: list[Point | LivePoint], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    doc = {
        "curve": [asdict(p) for p in points if isinstance(p, Point)],
        "live": [asdict(p) for p in points if isinstance(p, LivePoint)],
    }
    (out / "curve.json").write_text(json.dumps(doc, indent=2) + "\n")
    (out / "curve.txt").write_text("\n".join(p.line() for p in points) + "\n")
