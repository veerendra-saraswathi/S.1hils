"""Real flights: the ALFA dataset, read as S.1hils runs, and how well S.1hils does on them.

ALFA (Keipour, Mousaei and Scherer, Carnegie Mellon University, CC0; doi 10.1184/R1/12707963)
holds 47 autonomous flights of a small fixed-wing aircraft (a Carbon Z T-28 with a Pixhawk
running ArduPlane), flown in 2018 on five days. In most of them a fault is injected mid-flight
by the autopilot's firmware: the engine cut, or a control surface held at one position. Each
fault flight records when the fault began (its failure_status topic).

These are flights, not HILS bench runs, and the aircraft is not the bench's multirotor. They
are the nearest public data to a bench with real hardware: S.1hils is described with the same
kind of system description and run with the same code, unchanged.

The system, at 10 Hz, from the autopilot's own topics (mavros nav_info at about 19 Hz, servo
outputs at about 3 Hz, both interpolated onto one grid):

    GUIDANCE   what the autopilot asks for: roll and pitch commands, altitude error
               (exogenous: never judged)
    ENGINE     the throttle output
    ELEVATOR   the elevator output
    RUDDER     the rudder output
    AILERONS   the left and right aileron outputs
    AIRFRAME   how the aircraft responds: roll, pitch, climb rate, groundspeed

Each flight starts as the autopilot takes a new guided setpoint. The first SETTLE_S seconds,
while it settles, are not judged (milestone 7, chosen on the development days only:
docs/results/alfa-protocol.md).

Each output is learned from the commands and the measured response. The firmware injects a
fault at the output, so a fault breaks that relation first, and its subsystem should be named
as the origin. The outputs are not declared dynamic: an output learned from its own last value
would match a stuck surface one sample after it stuck. The airspeed sensor reads 0 on the
later days, so groundspeed stands in for it.

`s1hils alfa import` writes each flight as a run directory, with its fault as a label. `s1hils
alfa eval` measures two ways, each flight checked by a model that never learned any of it:

    flight   learn from every other flight
    day      learn only from the other days' flights (new wind, a new day's set-up)

Healthy data is the flights without a fault, and each fault flight up to MARGIN_S before its
fault. Fault classes are learned from the other flights' labelled faults, as `learn` would.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .check import Detector
from .run import Run
from .system import System

RATE_HZ = 10.0
SETTLE_S = 20.0
HELD_OUT = "2018-10"  # days held out while SETTLE_S was chosen (docs/results/alfa-protocol.md)
MARGIN_S = 2.0  # healthy data stops this long before a fault
MIN_S = 20.0  # shorter healthy stretches are not learned

SYSTEM = System(
    name="alfa-carbonz",
    rate_hz=RATE_HZ,
    subsystems={
        "GUIDANCE": ["roll_cmd", "pitch_cmd", "alt_error"],
        "ENGINE": ["throttle_out"],
        "ELEVATOR": ["elevator_out"],
        "RUDDER": ["rudder_out"],
        "AILERONS": ["aileron_left_out", "aileron_right_out"],
        "AIRFRAME": ["roll", "pitch", "climb", "groundspeed"],
    },
    inputs={
        "ENGINE": ["GUIDANCE", "AIRFRAME"],
        "ELEVATOR": ["GUIDANCE", "AIRFRAME"],
        "RUDDER": ["GUIDANCE", "AIRFRAME"],
        "AILERONS": ["GUIDANCE", "AIRFRAME"],
        "AIRFRAME": ["ENGINE", "ELEVATOR", "RUDDER", "AILERONS"],
    },
    exogenous=["roll_cmd", "pitch_cmd", "alt_error"],
    dynamic=["roll", "pitch", "climb", "groundspeed"],
    settle_s=SETTLE_S,
)
UNSETTLED = dataclasses.replace(SYSTEM, settle_s=0.0)  # as milestone 6 measured it

# ArduPlane's servo outputs on this aircraft (rc-out channels, from 0)
SERVO = {"elevator_out": 1, "throttle_out": 2, "rudder_out": 3, "aileron_left_out": 4, "aileron_right_out": 5}

# failure_status topic -> (fault class, the subsystem it is injected in)
FAULTS = {
    "engines": ("engine_failure", "ENGINE"),
    "elevator": ("elevator_failure", "ELEVATOR"),
    "rudder": ("rudder_failure", "RUDDER"),
    "aileron": ("aileron_failure", "AILERONS"),
}


def _topic(directory: Path, topic: str) -> tuple[list[str], list[list[str]]]:
    with (directory / f"{directory.name}-{topic}.csv").open(newline="") as f:
        r = csv.reader(f)
        return next(r), list(r)


def _series(directory: Path, topic: str, fields: list[str]) -> tuple[np.ndarray, list[np.ndarray]]:
    header, rows = _topic(directory, topic)
    idx = [header.index(f) for f in fields]
    t = np.array([int(r[0]) for r in rows], dtype=np.int64)
    return t, [np.array([float(r[i]) for r in rows]) for i in idx]


def day(name: str) -> str:
    m = re.search(r"(\d{4}-\d{2}-\d{2})", name)
    return m.group(1) if m else ""


def read_flight(directory: Path, system: System = SYSTEM) -> Run:
    """One ALFA flight (a directory of processed CSVs) as a run, its fault labelled."""
    t_nav, (roll_cmd, roll) = _series(
        directory, "mavros-nav_info-roll", ["field.commanded", "field.measured"]
    )
    t_p, (pitch_cmd, pitch) = _series(
        directory, "mavros-nav_info-pitch", ["field.commanded", "field.measured"]
    )
    t_e, (alt_error,) = _series(directory, "mavros-nav_info-errors", ["field.alt_error"])
    t_v, (vx, vy, vz) = _series(
        directory, "mavros-nav_info-velocity", ["field.meas_x", "field.meas_y", "field.meas_z"]
    )
    t_o, outs = _series(directory, "mavros-rc-out", [f"field.channels{c}" for c in SERVO.values()])

    t0 = max(t_nav[0], t_p[0], t_e[0], t_v[0], t_o[0])
    t1 = min(t_nav[-1], t_p[-1], t_e[-1], t_v[-1], t_o[-1])
    grid = np.arange(0.0, (t1 - t0) / 1e9, 1.0 / RATE_HZ)

    def on_grid(t: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.interp(grid, (t - t0) / 1e9, x)

    data = {
        "roll_cmd": on_grid(t_nav, roll_cmd),
        "pitch_cmd": on_grid(t_p, pitch_cmd),
        "alt_error": on_grid(t_e, alt_error),
        "roll": on_grid(t_nav, roll),
        "pitch": on_grid(t_p, pitch),
        "climb": on_grid(t_v, -vz),  # NED: z is down
        "groundspeed": on_grid(t_v, np.hypot(vx, vy)),
        **{name: on_grid(t_o, x) for name, x in zip(SERVO, outs, strict=True)},
    }

    faults = []
    for path in sorted(directory.glob(f"{directory.name}-failure_status-*.csv")):
        topic = path.stem.rsplit("failure_status-", 1)[1]
        klass, origin = FAULTS[topic]
        _, rows = _topic(directory, f"failure_status-{topic}")
        faults.append(
            {"class": klass, "origin": origin, "onset_s": round(float(int(rows[0][0]) - t0) / 1e9, 2)}
        )
    if len(faults) > 1:  # two surfaces at once: one class, both origins
        faults = [
            {
                "class": "+".join(sorted(f["class"] for f in faults)),
                "origin": "+".join(sorted(f["origin"] for f in faults)),
                "onset_s": min(f["onset_s"] for f in faults),
            }
        ]
    meta = {
        "source": "ALFA (CMU, CC0, doi 10.1184/R1/12707963)",
        "flight": directory.name,
        "day": day(directory.name),
    }
    return Run(directory.name.removeprefix("carbonZ_"), system, grid, data, faults, meta)


def flights(processed: Path) -> list[Path]:
    """The flights with ground truth: every one but the single flight recorded without it."""
    return sorted(d for d in processed.iterdir() if d.is_dir() and not d.name.endswith("no_ground_truth"))


def healthy_part(run: Run) -> Run | None:
    """The run up to MARGIN_S before its fault (all of it, if it has none), if long enough."""
    end = run.t[-1] if not run.faults else run.faults[0]["onset_s"] - MARGIN_S
    keep = run.t <= end
    if not keep.any() or run.t[keep][-1] - run.t[0] < MIN_S:
        return None
    return Run(
        f"{run.run_id}-healthy",
        run.system,
        run.t[keep],
        {k: v[keep] for k, v in run.data.items()},
        [],
        dict(run.meta),
    )


# --------------------------------------------------------------------------- evaluation


@dataclass
class Outcome:
    run_id: str
    day: str
    fault: str | None  # its class, None for a flight without one
    origin: str | None
    onset_s: float | None
    detected: bool = False
    delay_s: float | None = None
    found_origin: str | None = None
    found_class: str | None = None
    early: int = 0  # anomalies over before the fault began: false alarms
    false_alarm_s: float = 0.0  # seconds of healthy flight checked

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _train(learn_from: list[Run], fault_runs: list[Run]) -> Detector:
    healthy = [h for h in (healthy_part(r) for r in learn_from) if h is not None]
    det = Detector.new(healthy[0])
    for h in healthy:
        det.learn(h, trust=True)
    for r in fault_runs:
        det.learn(r)
    return det


def judge(det: Detector, run: Run) -> Outcome:
    f = run.faults[0] if run.faults else None
    o = Outcome(run.run_id, run.meta.get("day", ""), f and f["class"], f and f["origin"], f and f["onset_s"])
    verdict = det.check(run)
    onset = f["onset_s"] if f else None
    healthy_end = (onset - MARGIN_S) if f else run.t[-1]
    o.false_alarm_s = float(max(0.0, healthy_end - run.t[0]))
    for a in verdict.anomalies:
        if onset is None or a.end_s < onset:
            o.early += 1
        elif not o.detected:
            o.detected = True
            o.delay_s = round(a.start_s - onset, 2)
            o.found_origin = a.origin
            o.found_class = a.fault_class
    return o


def evaluate(runs: list[Run], by: str = "flight") -> list[Outcome]:
    """Each run checked by a model learned without it: from every other flight (by="flight"),
    or from the other days' flights only (by="day")."""
    out = []
    for run in runs:
        others = [
            r
            for r in runs
            if (r.run_id != run.run_id if by == "flight" else r.meta["day"] != run.meta["day"])
        ]
        det = _train(others, [r for r in others if r.faults])
        out.append(judge(det, run))
    return out


@dataclass
class Summary:
    by: str
    faults: int = 0
    detected: int = 0
    origin: int = 0
    klass: int = 0
    delays: list[float] = field(default_factory=list)
    healthy_s: float = 0.0
    false_alarms: int = 0
    clean_flights: int = 0
    clean_passed: int = 0

    @classmethod
    def of(cls, by: str, outcomes: list[Outcome]) -> Summary:
        s = cls(by)
        for o in outcomes:
            s.healthy_s += o.false_alarm_s
            s.false_alarms += o.early
            if o.fault is None:
                s.clean_flights += 1
                s.clean_passed += o.early == 0
                continue
            s.faults += 1
            if o.detected:
                s.detected += 1
                s.delays.append(o.delay_s or 0.0)
                s.origin += o.found_origin is not None and o.found_origin in o.origin.split("+")
                s.klass += o.found_class == o.fault
        return s

    def lines(self) -> list[str]:
        d = np.array(self.delays) if self.delays else np.array([np.nan])
        return [
            f"learned from every other {self.by}:",
            f"  faults detected     {self.detected}/{self.faults}",
            f"  delay after onset   median {np.median(d):.1f} s, 90% within {np.quantile(d, 0.9):.1f} s",
            f"  origin right        {self.origin}/{self.detected} of those detected",
            f"  class right         {self.klass}/{self.detected} of those detected",
            (
                f"  false alarms        {self.false_alarms} in {self.healthy_s / 60:.0f} min of healthy flight "
                f"({self.clean_passed}/{self.clean_flights} flights without a fault passed)"
            ),
        ]


def held_out(processed: Path) -> list[str]:
    """The held-out days' flights, before (as milestone 6) and with settling, each learned from
    every other day."""
    lines = [
        f"held out: the {HELD_OUT} flights, each learned from every other day (development days included)"
    ]
    for label, system in (("before (settle_s 0)", UNSETTLED), (f"with settle_s {SETTLE_S:g}", SYSTEM)):
        runs = [read_flight(d, system) for d in flights(processed)]
        outcomes = [o for o in evaluate(runs, "day") if o.day.startswith(HELD_OUT)]
        lines += [f"{label}:", *("  " + ln for ln in Summary.of("day", outcomes).lines()[1:])]
    return lines


def write(processed: Path, out: Path) -> list[Summary]:
    runs = [read_flight(d) for d in flights(processed)]
    out.mkdir(parents=True, exist_ok=True)
    report, summaries, detail = [*held_out(processed), ""], [], {}
    for by in ("flight", "day"):
        outcomes = evaluate(runs, by)
        s = Summary.of(by, outcomes)
        summaries.append(s)
        report += [*s.lines(), ""]
        detail[by] = [o.to_dict() for o in outcomes]
        report.append(
            f"  {'flight':55s} {'fault':32s} {'found':6s} {'delay':>6s} {'origin':10s} {'class':32s} early"
        )
        for o in outcomes:
            report.append(
                f"  {o.run_id:55s} {o.fault or '-':32s} {'yes' if o.detected else 'no':6s} "
                f"{'' if o.delay_s is None else f'{o.delay_s:6.1f}':>6s} {o.found_origin or '-':10s} "
                f"{o.found_class or '-':32s} {o.early}"
            )
        report.append("")
    (out / "alfa.txt").write_text("\n".join(report))
    (out / "alfa.json").write_text(json.dumps(detail, indent=1) + "\n")
    return summaries
