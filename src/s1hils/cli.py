"""s1hils: anomaly detection and root-cause analysis for HILS runs.

s1hils bench --out DIR [--fault CLASS] [--seed N] [--seconds S] [--onset S] [--severity X]
    simulate a run of the 5-subsystem multirotor bench (bench.py)
s1hils learn MODEL RUN... [--trust]
    learn from runs: healthy ones into what normal looks like, labelled faults into
    their classes; a run that is not healthy and not labelled is refused
s1hils check MODEL RUN [--report FILE] [--json]
    PASS, or FAIL with each anomaly, its duration, origin and class; exit status 1 on FAIL
s1hils eval [--out DIR] [--steps N]
    the learning curve on bench runs (evaluate.py)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .bench import FAULTS, simulate
from .check import Detector, Verdict
from .run import Run


def _bench(args: argparse.Namespace) -> int:
    run = simulate(args.seconds, args.seed, args.fault, args.onset, args.severity)
    if args.live:
        from .live import replay

        replay(run, Path(args.out), args.speed)
    else:
        run.write(Path(args.out))
    what = "healthy" if not run.faults else f"{run.faults[0]['class']} from {run.faults[0]['onset_s']} s"
    print(f"{args.out}: {run.run_id}, {run.seconds:.0f} s, {what}")
    return 0


def _learn(args: argparse.Namespace) -> int:
    path = Path(args.model)
    det = Detector.load(path) if path.exists() else None
    refused = 0
    for d in args.runs:
        run = Run.read(Path(d))
        det = det or Detector.new(run)
        message = det.learn(run, trust=args.trust or not det.model.ready)
        refused += "not learned" in message
        print(message)
    if det is not None:
        det.save(path)
        classes = ", ".join(f"{k} ({v})" for k, v in det.classes.counts.items()) or "none yet"
        print(f"{path}: {len(det.model.runs)} healthy run(s); fault classes: {classes}")
    return 1 if refused else 0


def _replay(args: argparse.Namespace) -> int:
    from .live import replay

    run = Run.read(Path(args.run))
    replay(run, Path(args.out), args.speed)
    print(f"{args.out}: {run.run_id}, {run.seconds:.0f} s, replayed")
    return 0


def _watch(args: argparse.Namespace) -> int:
    from .live import Event, watch

    det = Detector.load(Path(args.model))
    verdict = None
    for item in watch(det, Path(args.dir), args.idle):
        if isinstance(item, Event):
            print(json.dumps(item.to_dict()) if args.json else item.line(), flush=True)
        else:
            verdict = item
    assert verdict is not None
    return _verdict(verdict, args, indent=None)  # with --json: one JSON line, after the events


def _check(args: argparse.Namespace) -> int:
    det = Detector.load(Path(args.model))
    return _verdict(det.check(Run.read(Path(args.run))), args)


def _verdict(verdict: Verdict, args: argparse.Namespace, indent: int | None = 2) -> int:
    if args.report:
        from .report import render

        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(render(verdict))
    if args.json:
        print(json.dumps(verdict.to_dict(), indent=indent))
    else:
        print(f"{verdict.run_id}: {'PASS' if verdict.passed else 'FAIL'}")
        for a in verdict.anomalies:
            klass = a.fault_class or "unknown fault"
            print(
                f"  {a.start_s:6.1f}–{a.end_s:6.1f} s ({a.duration_s:5.1f} s)  origin {a.origin} "
                f"({100 * a.confidence:.0f}%)  looks like {klass}"
            )
            for s in a.suspects:
                print(
                    f"      {s.subsystem:11s} from {s.onset_s:6.1f} s  peak {s.peak:7.1f}×  {', '.join(s.channels[:5])}"
                )
        if args.report:
            print(f"  report: {args.report}")
    return 0 if verdict.passed else 1


def _eval(args: argparse.Namespace) -> int:
    from .evaluate import curve, write

    points = curve(steps=args.steps, log=lambda m: None if m.startswith("  ") else print(m))
    write(points, Path(args.out))
    print(f"{args.out}/curve.txt, {args.out}/curve.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="s1hils", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("bench", help="simulate a bench run")
    b.add_argument("--out", required=True)
    b.add_argument("--fault", choices=list(FAULTS))
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--seconds", type=float, default=120)
    b.add_argument("--onset", type=float)
    b.add_argument("--severity", type=float)
    b.add_argument("--live", action="store_true", help="write the run as it goes, as a bench recorder would")
    b.add_argument("--speed", type=float, default=1.0, help="with --live: times real time")
    b.set_defaults(func=_bench)

    r = sub.add_parser("replay", help="write a recorded run as it was recorded")
    r.add_argument("run")
    r.add_argument("--out", required=True)
    r.add_argument("--speed", type=float, default=1.0, help="times real time")
    r.set_defaults(func=_replay)

    w = sub.add_parser("watch", help="check a run while it is recorded")
    w.add_argument("model")
    w.add_argument("dir")
    w.add_argument(
        "--idle", type=float, default=10.0, help="end the run after this many seconds with no rows"
    )
    w.add_argument("--report")
    w.add_argument("--json", action="store_true", help="events and the verdict as JSON lines")
    w.set_defaults(func=_watch)

    learn = sub.add_parser("learn", help="learn from runs")
    learn.add_argument("model")
    learn.add_argument("runs", nargs="+")
    learn.add_argument(
        "--trust", action="store_true", help="take unlabelled runs as healthy without checking them"
    )
    learn.set_defaults(func=_learn)

    c = sub.add_parser("check", help="check a run")
    c.add_argument("model")
    c.add_argument("run")
    c.add_argument("--report")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=_check)

    e = sub.add_parser("eval", help="the learning curve on bench runs")
    e.add_argument("--out", default="var/eval")
    e.add_argument("--steps", type=int, default=12)
    e.set_defaults(func=_eval)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
