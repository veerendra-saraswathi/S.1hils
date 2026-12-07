"""s1hils: anomaly detection, root-cause analysis and wear forecasting for HILS runs.

s1hils bench --out DIR [--fault CLASS] [--wear PART=LEVEL]... [--seed N] [--seconds S]
             [--onset S] [--severity X] [--live [--speed X]]
    simulate a run of the 5-subsystem multirotor bench (bench.py); --live writes it as a
    bench recorder would, as the run goes, at --speed times real time
s1hils replay RUN --out DIR [--speed X]
    write a recorded run to DIR as it was recorded, for trying `watch` without a bench
s1hils learn MODEL RUN... [--trust]
    learn from runs: healthy ones into what normal looks like, labelled faults into their
    classes; a run that is not healthy and not labelled, or shows wear, is refused
s1hils check MODEL RUN [--report FILE] [--json] [--no-record] [--s2]
    PASS, or FAIL with each anomaly (its duration, origin and class) and each channel worn
    past its limit; and any forecast of wear. The run's drift is recorded in MODEL for the
    forecast unless --no-record. Exit status 1 on FAIL. --s2 also files the verdict in S2
    (s2.py), as S.1hils's service account; exit status 3 if S2 refuses or cannot be reached
s1hils watch MODEL DIR [--idle S] [--report FILE] [--json] [--no-record] [--s2]
    check a run while it is being recorded in DIR: each anomaly as soon as it is confirmed,
    then the verdict when the run ends (DIR/done, or --idle S with no new rows)
s1hils apply-pack PACK
    apply S.1hils's pack to S2, as a person (S2_TOKEN of an ontology admin)
s1hils reference MODEL
    measure wear from the model as it now stands (after maintenance), and forget the trend
s1hils serve MODEL RUNS [--port N] [--host H]
    the bench GUI, a local web page: the runs in RUNS with their verdicts, the wear trend,
    and runs being recorded, checked live (gui.py). It only reads
s1hils eval [--out DIR] [--steps N]
    the learning curve, live alerts and wear forecasts on bench runs (evaluate.py)
s1hils alfa eval PROCESSED [--out DIR]
    how well it does on real flights: the ALFA dataset's flights (alfa.py)
s1hils alfa import PROCESSED --out DIR
    write ALFA's flights as runs, their faults labelled, to check or browse in the GUI
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .bench import FAULTS, WEAR, simulate
from .check import Detector, Verdict
from .run import Run


def _wear(items: list[str]) -> dict[str, float]:
    out = {}
    for item in items:
        part, _, level = item.partition("=")
        if part not in WEAR or not level:
            raise SystemExit(f"--wear {item}: give PART=LEVEL, PART one of {', '.join(WEAR)}")
        out[part] = float(level)
    return out


def _bench(args: argparse.Namespace) -> int:
    run = simulate(args.seconds, args.seed, args.fault, args.onset, args.severity, wear=_wear(args.wear))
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
    _record(det, verdict, args)
    code = _verdict(verdict, args, indent=None)  # with --json: one JSON line, after the events
    return _file_s2(verdict.scores.run, verdict, Path(args.dir), args) or code


def _check(args: argparse.Namespace) -> int:
    det = Detector.load(Path(args.model))
    run = Run.read(Path(args.run))
    verdict = det.check(run)
    _record(det, verdict, args, run)
    code = _verdict(verdict, args)
    return _file_s2(run, verdict, Path(args.run), args) or code


def _file_s2(run: Run, verdict: Verdict, directory: Path, args: argparse.Namespace) -> int:
    """With --s2, file the verdict in S2. Its lines go to stderr, so --json stays clean."""
    if not args.s2:
        return 0
    from . import ontology, s2

    sys.stdout.flush()  # the verdict first
    try:
        onto = s2.connect(args.s2_api, args.s2_token_url, args.s2_client_id)
        filed = s2.Recorder(onto).file(run, verdict, s2.ended_at(directory), directory.resolve().as_uri())
    except (s2.S2FilingError, ontology.S2Error, ontology.ContractError) as e:
        print(f"S2: {e}", file=sys.stderr)
        return 3
    for line in filed.lines():
        print(line, file=sys.stderr)
    return 0


def _apply_pack(args: argparse.Namespace) -> int:
    import os
    import urllib.error
    import urllib.request

    token = os.environ.get("S2_TOKEN", "")
    if not token:
        print("set S2_TOKEN to your own S2 token (in S2: make -s token AS=admin)", file=sys.stderr)
        return 2
    req = urllib.request.Request(
        f"{args.s2_api.rstrip('/')}/v1/ontology/packs:apply",
        data=Path(args.pack).read_bytes(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            reply = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        print(f"S2: HTTP {e.code}: {e.read().decode(errors='replace')[:300]}", file=sys.stderr)
        return 3
    except urllib.error.URLError as e:
        print(f"S2: cannot reach {args.s2_api}: {e.reason}", file=sys.stderr)
        return 3
    print(f"applied {reply.get('name', args.pack)} {reply.get('version', '')}")
    return 0


def _record(det: Detector, verdict: Verdict, args: argparse.Namespace, run: Run | None = None) -> None:
    if args.no_record:
        return
    run = run or verdict.scores.run
    det.record(run, verdict)
    det.save(Path(args.model))


def _reference(args: argparse.Namespace) -> int:
    det = Detector.load(Path(args.model))
    det.take_reference()
    det.save(Path(args.model))
    print(
        f"{args.model}: wear is now measured from the model as it stands ({len(det.model.runs)} healthy runs)"
    )
    return 0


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
        for w in verdict.worn:
            print(f"  worn: {w.subsystem} {w.channel} is past its limit since the reference ({w.drift:.2f})")
        for f in verdict.forecast:
            print(f"  forecast: {f.line()}")
        if args.report:
            print(f"  report: {args.report}")
    return 0 if verdict.passed else 1


def _serve(args: argparse.Namespace) -> int:
    from .gui import serve

    server = serve(Path(args.model), Path(args.runs), args.host, args.port)
    print(f"s1hils: http://{args.host}:{server.server_address[1]}/  (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _eval(args: argparse.Namespace) -> int:
    from .evaluate import curve, write

    points = curve(steps=args.steps, log=lambda m: None if m.startswith("  ") else print(m))
    write(points, Path(args.out))
    print(f"{args.out}/curve.txt, {args.out}/curve.json")
    return 0


def _alfa(args: argparse.Namespace) -> int:
    from . import alfa

    processed = Path(args.processed)
    if not processed.is_dir():
        print(
            f"{processed}: no such directory (make alfa-data downloads ALFA's processed flights)",
            file=sys.stderr,
        )
        return 2
    if args.alfa_command == "import":
        for d in alfa.flights(processed):
            run = alfa.read_flight(d)
            run.write(Path(args.out) / run.run_id)
        print(f"{len(alfa.flights(processed))} flights written to {args.out}")
        return 0
    for s in alfa.write(processed, Path(args.out)):
        print("\n".join(s.lines()))
    print(f"{args.out}/alfa.txt, {args.out}/alfa.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="s1hils", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)

    def s2_args(p: argparse.ArgumentParser, filing: bool = True) -> None:
        import os

        from .s2 import CLIENT_ID, DEFAULT_API, DEFAULT_TOKEN_URL

        if filing:
            p.add_argument("--s2", action="store_true", help="also file the verdict in S2 (optional)")
            p.add_argument("--s2-token-url", default=os.environ.get("S2_TOKEN_URL", DEFAULT_TOKEN_URL))
            p.add_argument(
                "--s2-client-id", default=CLIENT_ID, help="S.1hils's Keycloak client (service account)"
            )
        p.add_argument("--s2-api", default=os.environ.get("S2_API", DEFAULT_API))

    b = sub.add_parser("bench", help="simulate a bench run")
    b.add_argument("--out", required=True)
    b.add_argument("--fault", choices=list(FAULTS))
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--seconds", type=float, default=120)
    b.add_argument("--onset", type=float)
    b.add_argument("--severity", type=float)
    b.add_argument(
        "--wear", action="append", default=[], metavar="PART=LEVEL", help=f"worn parts: {', '.join(WEAR)}"
    )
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
    w.add_argument("--no-record", action="store_true", help="leave the run out of the wear trend")
    s2_args(w)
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
    c.add_argument("--no-record", action="store_true", help="leave the run out of the wear trend")
    s2_args(c)
    c.set_defaults(func=_check)

    ap = sub.add_parser("apply-pack", help="apply S.1hils's pack to S2, as a person (S2_TOKEN)")
    ap.add_argument("pack")
    s2_args(ap, filing=False)
    ap.set_defaults(func=_apply_pack)

    ref = sub.add_parser("reference", help="measure wear from now on (after maintenance)")
    ref.add_argument("model")
    ref.set_defaults(func=_reference)

    g = sub.add_parser("serve", help="the bench GUI, a local web page")
    g.add_argument("model")
    g.add_argument("runs", help="the directory the bench writes its runs to")
    g.add_argument("--port", type=int, default=8770)
    g.add_argument("--host", default="127.0.0.1", help="127.0.0.1: this machine only")
    g.set_defaults(func=_serve)

    e = sub.add_parser("eval", help="the learning curve on bench runs")
    e.add_argument("--out", default="var/eval")
    e.add_argument("--steps", type=int, default=12)
    e.set_defaults(func=_eval)

    al = sub.add_parser("alfa", help="real flights: the ALFA dataset")
    alsub = al.add_subparsers(dest="alfa_command", required=True)
    ae = alsub.add_parser("eval", help="how well it does on ALFA's flights")
    ae.add_argument("processed", help="ALFA's processed/ directory")
    ae.add_argument("--out", default="var/alfa/results")
    ai = alsub.add_parser("import", help="write ALFA's flights as runs")
    ai.add_argument("processed")
    ai.add_argument("--out", required=True)
    al.set_defaults(func=_alfa)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
