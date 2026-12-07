"""S.1hils: the system description, runs on disk, the bench, learning, detection, root cause,
fault classes, the report and the command line.

    make test
"""

from __future__ import annotations

import json
import urllib.parse
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from s1hils.bench import FAULTS, SYSTEM, simulate
from s1hils.check import Detector
from s1hils.cli import main
from s1hils.detect import CONFIRM, group, rank, stretches
from s1hils.model import Model, Scores, design
from s1hils.report import render
from s1hils.run import Run
from s1hils.system import System

SECONDS = 90  # shorter than the default runs, to keep the suite quick


@cache
def trained() -> Detector:
    """A detector that has learned five healthy runs and one labelled run of each fault."""
    det = None
    for s in range(5):
        run = simulate(SECONDS, seed=10 + s)
        det = det or Detector.new(run)
        det.learn(run, trust=s < 3)
    for i, f in enumerate(FAULTS):
        det.learn(simulate(SECONDS, seed=40 + i, fault=f, onset_s=40))
    return det


# --------------------------------------------------------------------------- system


def test_a_channel_belongs_to_one_subsystem() -> None:
    with pytest.raises(ValueError, match="in both"):
        System("x", 10, {"A": ["c"], "B": ["c"]}, {})


def test_a_channel_is_computed_only_from_its_own_subsystem() -> None:
    with pytest.raises(ValueError, match="own subsystem"):
        System("x", 10, {"A": ["a"], "B": ["b"]}, {"B": ["A"]}, channel_inputs={"b": ["a"]})


def test_sources_are_the_inputs_then_exogenous_then_declared() -> None:
    assert SYSTEM.sources("baro_altitude") == SYSTEM.subsystems["AIRFRAME"]
    fc = SYSTEM.sources("fc_alt_error")
    assert fc[:3] == SYSTEM.subsystems["SENSORS"] and "fc_alt_setpoint" in fc and "fc_alt_error" not in fc
    assert SYSTEM.sources("motor2_current")[-1] == "motor2_rpm"
    assert "fc_alt_setpoint" not in SYSTEM.judged


# --------------------------------------------------------------------------- runs and the bench


def test_a_run_survives_the_disk(tmp_path: Path) -> None:
    run = simulate(5, seed=3, fault="imu_bias", onset_s=2)
    run.write(tmp_path / "r")
    back = Run.read(tmp_path / "r")
    assert back.run_id == run.run_id and back.faults == run.faults and back.system == run.system
    for ch in SYSTEM.channels:
        np.testing.assert_allclose(back.data[ch], run.data[ch], rtol=1e-9, atol=1e-12)


def test_the_bench_is_repeatable_and_labels_its_fault() -> None:
    a, b = simulate(10, seed=7, fault="baro_drift"), simulate(10, seed=7, fault="baro_drift")
    np.testing.assert_array_equal(a.data["baro_altitude"], b.data["baro_altitude"])
    (fault,) = a.faults
    assert fault["class"] == "baro_drift" and fault["origin"] == "SENSORS" and 30 <= fault["onset_s"] <= 70
    assert simulate(5, seed=1).faults == []


def test_a_healthy_bench_run_flies_the_profile() -> None:
    d = simulate(seed=1).data
    err = d["airframe_altitude"][1000:] - d["fc_alt_setpoint"][1000:]
    assert d["airframe_altitude"].min() > 1.5 and float(np.sqrt(np.mean(err**2))) < 3


@pytest.mark.parametrize("fault", list(FAULTS))
def test_no_fault_crashes_the_bench(fault: str) -> None:
    d = simulate(seed=2, fault=fault, onset_s=30, severity=1.0).data
    assert d["airframe_altitude"][2000:].min() > 5 and np.abs(d["airframe_roll"]).max() < 0.5


# --------------------------------------------------------------------------- learning


def test_healthy_runs_pass() -> None:
    det = trained()
    for s in range(3):
        verdict = det.check(simulate(SECONDS, seed=300 + s))
        assert verdict.passed, verdict.to_dict()


@pytest.mark.parametrize("fault", list(FAULTS))
def test_each_fault_is_found_traced_to_its_subsystem_and_named(fault: str) -> None:
    det = trained()
    run = simulate(SECONDS, seed=500, fault=fault, onset_s=45, severity=0.8)
    verdict = det.check(run)
    assert not verdict.passed
    hit = next(a for a in verdict.anomalies if a.end_s >= 45)
    assert 44 <= hit.start_s <= 55
    assert hit.origin == FAULTS[fault].origin
    assert hit.fault_class == fault
    assert all(a.end_s >= 45 for a in verdict.anomalies), "nothing before the fault began"


def test_a_run_with_a_fault_is_not_learned_as_healthy() -> None:
    det = None
    for s in range(4):
        run = simulate(SECONDS, seed=10 + s)
        det = det or Detector.new(run)
        det.learn(run, trust=s < 3)
    faulty = simulate(SECONDS, seed=77, fault="battery_degradation", onset_s=40)
    faulty.faults = None  # not labelled: the detector must find it on its own
    before = list(det.model.runs)
    message = det.learn(faulty)
    assert "not learned" in message and "POWER" in message
    assert det.model.runs == before


def test_learning_is_incremental_and_order_free() -> None:
    runs = [simulate(30, seed=20 + s) for s in range(3)]
    a, b = Model(SYSTEM), Model(SYSTEM)
    for r in runs:
        a.learn(r)
    for r in reversed(runs):
        b.learn(r)
    # The fit does not depend on the order (its coefficients agree up to rounding, as the
    # problem is ill-conditioned): its predictions for a new run agree to well within the noise.
    new = simulate(30, seed=99)
    for ch in SYSTEM.judged:
        x, _ = design(new, ch)
        noise = a.channels[ch].sigma
        np.testing.assert_allclose(x @ a.channels[ch].beta, x @ b.channels[ch].beta, atol=0.01 * noise)


def test_the_model_survives_the_disk(tmp_path: Path) -> None:
    det = trained()
    det.save(tmp_path / "m.npz")
    back = Detector.load(tmp_path / "m.npz")
    run = simulate(SECONDS, seed=501, fault="imu_bias", onset_s=40)
    assert back.check(run).to_dict() == det.check(run).to_dict()


# --------------------------------------------------------------------------- detection


def _scores(series: dict[str, np.ndarray], threshold: float = 9.0) -> Scores:
    run = simulate(len(next(iter(series.values()))) / 50 + 0.08, seed=1)
    t = run.t[4:]
    score = {ch: np.ones(len(t)) for ch in SYSTEM.judged}
    score.update(series)
    z = {ch: np.zeros(len(t)) for ch in SYSTEM.judged}
    return Scores(run, t, z, score, {ch: threshold for ch in SYSTEM.judged})


def test_a_channel_that_only_grazes_its_threshold_is_not_an_anomaly() -> None:
    s = np.ones(1000)
    s[200:400] = 9 * (CONFIRM - 0.1)
    assert stretches(_scores({"motor2_rpm": s})) == []
    s[300] = 9 * (CONFIRM + 0.1)
    assert [st.channel for st in stretches(_scores({"motor2_rpm": s}))] == ["motor2_rpm"]


def test_the_earliest_strongest_subsystem_is_the_origin() -> None:
    a = np.ones(1000)
    b = np.ones(1000)
    a[300:900] = 200.0  # SENSORS first, and strongly
    b[450:900] = 30.0  # FC later, more weakly: an effect
    sc = _scores({"baro_altitude": a, "fc_collective": b})
    (anomaly,) = group(stretches(sc))
    rank(anomaly, sc)
    assert [s.subsystem for s in anomaly.suspects] == ["SENSORS", "FC"]
    assert anomaly.confidence > 0.5


# --------------------------------------------------------------------------- report and CLI


def test_the_report_is_one_page_with_no_scripts() -> None:
    verdict = trained().check(simulate(SECONDS, seed=502, fault="motor_degradation", onset_s=40))
    page = render(verdict)
    assert page.startswith("<!DOCTYPE html>") and "FAIL" in page and "PROPULSION" in page
    assert "<script" not in page and "http" not in page.split("</style>")[1]


def test_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for s in range(4):
        assert (
            main(
                ["bench", "--out", str(tmp_path / f"h{s}"), "--seed", str(10 + s), "--seconds", str(SECONDS)]
            )
            == 0
        )
    assert (
        main(
            [
                "bench",
                "--out",
                str(tmp_path / "f"),
                "--seed",
                "9",
                "--seconds",
                str(SECONDS),
                "--fault",
                "baro_drift",
                "--onset",
                "40",
            ]
        )
        == 0
    )
    model = str(tmp_path / "m.npz")
    assert main(["learn", model, *(str(tmp_path / f"h{s}") for s in range(3)), "--trust"]) == 0
    assert main(["learn", model, str(tmp_path / "h3"), str(tmp_path / "f")]) == 0
    assert main(["check", model, str(tmp_path / "h3")]) == 0
    capsys.readouterr()
    report = tmp_path / "r.html"
    assert main(["check", model, str(tmp_path / "f"), "--json", "--report", str(report)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "FAIL" and out["anomalies"][0]["origin"] == "SENSORS"
    assert report.read_text().startswith("<!DOCTYPE html>")


# --------------------------------------------------------------------------- live


def _feed_in_chunks(det: Detector, run: Run, sizes: list[int]):
    from s1hils.live import LiveCheck

    live = LiveCheck(det, run.system, run.run_id)
    events, a, k = [], 0, 0
    while a < len(run.t):
        b = a + sizes[k % len(sizes)]
        events += live.feed(run.t[a:b], {ch: v[a:b] for ch, v in run.data.items()})
        a, k = b, k + 1
    return live, events


@pytest.mark.parametrize("fault", [None, "baro_drift", "control_delay"])
def test_checking_live_gives_the_same_scores_as_checking_the_finished_run(fault: str | None) -> None:
    det = trained()
    run = simulate(SECONDS, seed=503, fault=fault, onset_s=40)
    live, events = _feed_in_chunks(det, run, [1, 2, 3, 50, 7, 128])
    offline = det.check(run)
    for ch in SYSTEM.judged:
        np.testing.assert_allclose(live.scores().score[ch], offline.scores.score[ch], rtol=1e-9, atol=1e-9)
    assert live.verdict().to_dict() == offline.to_dict()
    began = [e for e in events if e.kind == "began"]
    assert len(began) == len(offline.anomalies)
    for e, a in zip(began, offline.anomalies):
        assert e.start_s == a.start_s and a.start_s <= e.at_s <= a.start_s + 5


def test_a_fault_is_reported_live_soon_after_it_begins() -> None:
    run = simulate(SECONDS, seed=504, fault="imu_bias", onset_s=40, severity=0.8)
    _, events = _feed_in_chunks(trained(), run, [5])  # 0.1 s at a time
    (began,) = [e for e in events if e.kind == "began"]
    assert 40 <= began.at_s <= 45 and began.origin == "SENSORS" and began.fault_class == "imu_bias"


def test_following_a_run_reads_only_whole_lines(tmp_path: Path) -> None:
    from s1hils.live import follow

    run = simulate(1, seed=5)
    run.write_head(tmp_path)
    rows = run.rows(0, 10)
    (tmp_path / "data.csv").write_text(run.header_line() + "".join(rows[:4]) + rows[4][:7])
    stream = follow(tmp_path, idle_s=0.3, poll_s=0.01)
    head, _ = next(stream)
    assert head["run_id"] == run.run_id
    cols, got = next(stream)
    assert cols["columns"][0] == "t" and len(got) == 4
    with (tmp_path / "data.csv").open("a", newline="") as f:
        f.write(rows[4][7:] + "".join(rows[5:]))
    (tmp_path / "done").touch()
    _, got = next(stream)
    np.testing.assert_allclose(got[:, 0], run.t[4:10])
    assert list(stream) == []


def test_watching_a_run_as_it_is_recorded(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import threading

    from s1hils.live import replay

    det = trained()
    model = tmp_path / "m.npz"
    det.save(model)
    run = simulate(SECONDS, seed=505, fault="payload_shift", onset_s=40)
    writer = threading.Thread(target=replay, args=(run, tmp_path / "live", 200.0))
    writer.start()
    status = main(["watch", str(model), str(tmp_path / "live"), "--json", "--idle", "5"])
    writer.join()
    lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines()]
    assert status == 1 and lines[0]["kind"] == "began" and lines[0]["origin"] == "AIRFRAME"
    assert lines[-1] == det.check(run).to_dict()


# --------------------------------------------------------------------------- wear and forecasts


def _history(values: list[float]) -> list[dict]:
    return [{"run_id": f"r{i}", "drift": {"motor3_rpm": v}} for i, v in enumerate(values)]


def test_a_steady_rise_is_forecast_and_scatter_is_not() -> None:
    from s1hils.forecast import forecast

    rising = [0.3 + 0.05 * i + 0.004 * (-1) ** i for i in range(8)]
    (f,) = forecast(SYSTEM, _history(rising))
    assert f.subsystem == "PROPULSION" and f.channel == "motor3_rpm"
    assert 6.5 <= f.runs_left <= 7.5  # 0.65 now, rising 0.05 a run
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert forecast(SYSTEM, _history(list(0.3 + 0.03 * rng.standard_normal(8)))) == []
    assert forecast(SYSTEM, _history(rising[:4])) == [], "too few runs for a trend"


@cache
def _wear_start() -> Detector:
    det = None
    for s in range(6):
        run = simulate(SECONDS, seed=60 + s)
        det = det or Detector.new(run)
        det.learn(run, trust=s < 3)
    return det


def test_wear_is_forecast_well_before_it_fails_and_is_not_learned_as_normal(tmp_path: Path) -> None:
    det = _wear_start()
    det.save(tmp_path / "m.npz")
    det = Detector.load(tmp_path / "m.npz")  # a copy: the campaign changes it
    assert det.model.reference, "the reference is taken after the first few healthy runs"
    first_forecast = failed = None
    for k in range(40):
        run = simulate(SECONDS, seed=700 + k, wear={"baro": 0.001 * k}, run_id=f"wear-{k}")
        verdict = det.check(run)
        if verdict.forecast and first_forecast is None:
            first_forecast = k
            assert verdict.forecast[0].subsystem == "SENSORS"
        if not verdict.passed:
            failed = k
            break
        message = det.learn(run)
        if first_forecast is not None:
            assert "not learned" in message and "wear" in message
    assert first_forecast is not None and failed is not None and failed - first_forecast >= 5


def test_retaking_the_reference_starts_the_trend_again(tmp_path: Path) -> None:
    det = _wear_start()
    det.save(tmp_path / "m.npz")
    det = Detector.load(tmp_path / "m.npz")
    before = len(det.history)  # learning checks runs, and records them
    for k in range(6):
        run = simulate(SECONDS, seed=800 + k, wear={"battery": 0.01 * k})
        det.record(run, det.check(run))
    assert len(det.history) == before + 6
    det.take_reference()
    assert det.history == [] and det.model.reference_at == len(det.model.runs)


def test_check_records_the_trend_unless_told_not_to(tmp_path: Path) -> None:
    model = tmp_path / "m.npz"
    _wear_start().save(model)
    run = simulate(SECONDS, seed=900)
    run.write(tmp_path / "r")
    before = [h["run_id"] for h in Detector.load(model).history]
    assert main(["check", str(model), str(tmp_path / "r"), "--no-record"]) == 0
    assert [h["run_id"] for h in Detector.load(model).history] == before
    assert main(["check", str(model), str(tmp_path / "r")]) == 0
    assert main(["check", str(model), str(tmp_path / "r")]) == 0  # the same run, once in the trend
    assert [h["run_id"] for h in Detector.load(model).history] == [*before, run.run_id]


def test_thresholds_keep_their_meaning_as_the_scale_narrows() -> None:
    """Before 0.3, after these runs every healthy run failed at the roll setpoint's steps (15 s
    and 110 s): peaks were kept as scores, and went stale when the scale narrowed."""
    det = None
    for s in range(8):
        run = simulate(seed=1500 + s)
        det = det or Detector.new(run)
        det.learn(run, trust=s < 3)
    for k in range(5):
        run = simulate(seed=9000 + k)
        verdict = det.check(run)
        assert verdict.passed, verdict.to_dict()
        det.learn(run)


# --------------------------------------------------------------------------- the GUI


def test_the_gui_shows_runs_reports_wear_and_live_runs_and_changes_nothing(tmp_path: Path) -> None:
    import threading
    import time
    import urllib.error
    import urllib.request

    from s1hils.gui import serve

    model = tmp_path / "m.npz"
    _wear_start().save(model)
    runs = tmp_path / "runs"
    simulate(SECONDS, seed=910).write(runs / "healthy")
    simulate(SECONDS, seed=911, fault="imu_bias", onset_s=40).write(runs / "imu")
    (runs / "imu" / "done").touch()
    before = model.read_bytes()

    server = serve(model, runs, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path: str) -> str:
        with urllib.request.urlopen(base + path, timeout=30) as r:
            return r.read().decode()

    try:
        index = get("/")
        assert "healthy" in index and "imu" in index and "PASS" in index and "FAIL" in index
        assert "SENSORS" in get("/run/imu") and "<svg" in get("/wear")
        assert "<script" in get("/live/imu")
        for _ in range(100):  # the live check reads the finished run, then gives the verdict
            state = json.loads(get("/api/live/imu"))
            if state["verdict"]:
                break
            time.sleep(0.1)
        assert state["verdict"]["verdict"] == "FAIL" and state["events"][0]["origin"] == "SENSORS"
        for bad in ("/run/..%2Fm.npz", "/run/nothing", "/elsewhere"):
            with pytest.raises(urllib.error.HTTPError) as e:
                get(bad)
            assert e.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
    assert model.read_bytes() == before, "the GUI only reads"


# --------------------------------------------------------------------------- S2 (optional)


PACK = json.loads((Path(__file__).parent.parent / "ontologies/hils-results/pack.json").read_text())
PRIMARY_KEY = {"TestRun": "testRunId", "Anomaly": "anomalyId", "WearForecast": "forecastId"}


class FakeS2:
    """S2 as the typed client sees it: objects, and actions that apply hils-results' own edits."""

    def __init__(self) -> None:
        self.objects: dict[str, dict[str, dict]] = {}
        self.links: list[tuple[str, str, str]] = []
        self.applied: list[tuple[str, dict]] = []
        self.actions = {a["api_name"]: a for a in PACK["action_types"]}

    def _wire(self, kind: str, key: str) -> dict:
        t = "2026-12-07T10:00:00Z"
        return {
            "object_type": kind,
            "primary_key": key,
            "properties": self.objects[kind][key],
            "version": 1,
            "created_at": t,
            "updated_at": t,
        }

    def request(self, method, path, *, query=None, body=None, headers=None):
        from s1hils.ontology import S2Error

        parts = [urllib.parse.unquote(x) for x in path.strip("/").split("/")]
        if method == "GET" and parts[1] == "objects":
            kind = parts[2]
            have = self.objects.get(kind, {})
            if len(parts) == 4:
                if parts[3] not in have:
                    raise S2Error(404, "not found")
                return self._wire(kind, parts[3])
            keys = sorted(k for k in have if not (query or {}).get("after") or k > query["after"])
            return [self._wire(kind, k) for k in keys[: (query or {}).get("limit", 100)]]
        assert method == "POST" and parts[1] == "actions"
        name, params = parts[2], body["parameters"]
        self.applied.append((name, params))

        def value(v):
            if isinstance(v, str) and v.startswith("{{"):
                return params.get(v.strip("{} ").removeprefix("params."))
            return v

        for e in self.actions[name]["edits"]:
            key = value(e["target"])
            props = {k: value(v) for k, v in e.get("assign", {}).items() if value(v) is not None}
            have = self.objects.setdefault(e["object_type"], {})
            if e["op"] == "create_object":
                assert key not in have, f"{key} exists"
                have[key] = {PRIMARY_KEY[e["object_type"]]: key, **props}
            elif e["op"] == "modify_object":
                have[key].update(props)
            else:
                self.links.append((key, e["link_type"], value(e["link_target"])))
        t = "2026-12-07T10:00:00Z"
        return {
            "id": f"x{len(self.applied)}",
            "action": name,
            "status": "succeeded",
            "parameters": params,
            "actor_type": "service",
            "actor_id": "svc-s1hils",
            "created_at": t,
        }


def _recorder():
    from s1hils.ontology import Ontology
    from s1hils.s2 import Recorder

    fake = FakeS2()
    return fake, Recorder(Ontology(fake))


ENDED = datetime(2026, 12, 7, 10, 0, tzinfo=UTC)


def test_a_failed_run_is_filed_once_with_its_anomalies() -> None:
    fake, rec = _recorder()
    run = simulate(SECONDS, seed=43, fault="motor_degradation", onset_s=40)
    verdict = trained().check(run)
    assert verdict.anomalies
    filed = rec.file(run, verdict, ENDED, "file:///bench/run")
    tr = fake.objects["TestRun"][run.run_id]
    assert (tr["kind"], tr["status"], tr["verdict"], tr["bench"]) == (
        "HILS",
        "COMPLETED",
        "FAIL",
        SYSTEM.name,
    )
    assert tr["startedAt"] == "2026-12-07T09:58:30.020Z" and "PROPULSION" in tr["verdictNote"]
    a = fake.objects["Anomaly"][f"{run.run_id}-a1"]
    assert (a["detector"], a["status"], a["faultClass"]) == ("HILS_MODEL", "OPEN", "REDUCED_GAIN")
    assert a["title"].startswith("Suspected PROPULSION")
    assert (f"{run.run_id}-a1", "foundIn", run.run_id) in fake.links
    assert filed.run and filed.anomalies == [
        f"{run.run_id}-a{n}" for n in range(1, len(verdict.anomalies) + 1)
    ]

    n = len(fake.applied)
    again = rec.file(run, verdict, ENDED)
    assert len(fake.applied) == n and not again.run and again.already == len(verdict.anomalies)
    assert "already on record" in again.lines()[0]


def test_a_filing_cut_short_is_finished_by_filing_again() -> None:
    fake, rec = _recorder()
    run = simulate(SECONDS, seed=43, fault="motor_degradation", onset_s=40)
    verdict = trained().check(run)
    rec.file(run, verdict, ENDED)
    del fake.objects["Anomaly"][f"{run.run_id}-a1"]
    again = rec.file(run, verdict, ENDED)
    assert again.anomalies == [f"{run.run_id}-a1"] and not again.run


def test_wear_forecasts_are_recorded_updated_and_cleared() -> None:
    from s1hils.check import Verdict
    from s1hils.forecast import Forecast

    fake, rec = _recorder()
    run = simulate(SECONDS, seed=11)
    fc = Forecast("SENSORS", "baro_altitude", 0.62, 0.04, 9.5, 10)
    fid = f"{SYSTEM.name}:SENSORS"

    rec.file(run, Verdict("r1", [], None, forecast=[fc]), ENDED)  # type: ignore[arg-type]
    f = fake.objects["WearForecast"][fid]
    assert (f["status"], f["acknowledged"], f["runsLeft"], f["lastRunId"]) == ("OPEN", False, 9.5, "r1")

    filed = rec.file(run, Verdict("r2", [], None, forecast=[fc]), ENDED)  # type: ignore[arg-type]
    assert filed.updated == [fid] and fake.objects["WearForecast"][fid]["lastRunId"] == "r2"

    fault = simulate(SECONDS, seed=43, fault="motor_degradation", onset_s=40)
    filed = rec.file(fault, trained().check(fault), ENDED)
    assert not filed.cleared  # a fault run says nothing about the trend

    filed = rec.file(run, Verdict("r3", [], None), ENDED)  # type: ignore[arg-type]
    assert filed.cleared == [fid] and fake.objects["WearForecast"][fid]["status"] == "CLEARED"
    filed = rec.file(run, Verdict("r4", [], None), ENDED)  # type: ignore[arg-type]
    assert not filed.cleared  # a cleared forecast is not cleared again


def test_check_runs_without_s2_and_says_so_when_s2_is_away(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = simulate(SECONDS, seed=11)
    run.write(tmp_path / "run")
    trained().save(tmp_path / "model.npz")
    assert main(["check", str(tmp_path / "model.npz"), str(tmp_path / "run"), "--no-record"]) == 0
    code = main(
        [
            "check",
            str(tmp_path / "model.npz"),
            str(tmp_path / "run"),
            "--no-record",
            "--s2",
            "--s2-token-url",
            "http://127.0.0.1:9/token",
        ]
    )
    out = capsys.readouterr()
    assert code == 3 and "PASS" in out.out and out.err.startswith("S2: cannot reach")


# --------------------------------------------------------------------------- real flights (ALFA)


def _alfa_flight(root: Path, name: str, onset_s: float | None) -> Path:
    """A made-up flight laid out as ALFA's processed CSVs are: one file per topic."""
    d = root / name
    d.mkdir(parents=True)
    t0 = 1_531_944_000_000_000_000

    def topic(t: str, header: list[str], rows: list[list]) -> None:
        with (d / f"{name}-{t}.csv").open("w") as f:
            f.write(",".join(["%time", *header]) + "\n")
            f.writelines(",".join(str(v) for v in r) + "\n" for r in rows)

    nav = [t0 + int(i * 0.05e9) for i in range(1200)]  # 60 s at 20 Hz
    stamp = ["field.header.seq", "field.header.stamp", "field.header.frame_id"]
    topic(
        "mavros-nav_info-roll",
        [*stamp, "field.commanded", "field.measured"],
        [[t, 0, t, "NED", 5, 4] for t in nav],
    )
    topic(
        "mavros-nav_info-pitch",
        [*stamp, "field.commanded", "field.measured"],
        [[t, 0, t, "NED", 1, 2] for t in nav],
    )
    topic("mavros-nav_info-errors", [*stamp, "field.alt_error"], [[t, 0, t, "NED", 0.5] for t in nav])
    topic(
        "mavros-nav_info-velocity",
        [*stamp, "field.meas_x", "field.meas_y", "field.meas_z"],
        [[t, 0, t, "NED", 3, 4, -1] for t in nav],
    )
    out = [t0 + int(i * 0.33e9) for i in range(182)]
    topic(
        "mavros-rc-out",
        [*stamp, *(f"field.channels{c}" for c in range(8))],
        [[t, 0, t, "", *([1500] * 8)] for t in out],
    )
    if onset_s is not None:
        on = [t for t in nav if t >= t0 + onset_s * 1e9]
        topic("failure_status-engines", ["field.data"], [[t, 1] for t in on])
    return d


def test_an_alfa_flight_is_read_as_a_labelled_run(tmp_path: Path) -> None:
    from s1hils.alfa import SYSTEM, flights, healthy_part, read_flight

    fault = _alfa_flight(tmp_path, "carbonZ_2018-07-18-15-53-31_1_engine_failure", 45.0)
    _alfa_flight(tmp_path, "carbonZ_2018-07-18-12-10-11_no_ground_truth", None)
    assert flights(tmp_path) == [fault]  # the one flight without ground truth is left out
    run = read_flight(fault)
    assert run.system == SYSTEM and run.system.rate_hz == 10.0 and abs(run.seconds - 59.9) < 0.2
    assert run.faults == [{"class": "engine_failure", "origin": "ENGINE", "onset_s": 45.0}]
    assert run.meta["day"] == "2018-07-18" and run.run_id == "2018-07-18-15-53-31_1_engine_failure"
    assert np.allclose(run.data["groundspeed"], 5.0) and np.allclose(run.data["climb"], 1.0)
    healthy = healthy_part(run)
    assert healthy is not None and healthy.faults == [] and abs(healthy.t[-1] - 43.0) < 0.11
    run.write(tmp_path / "runs" / run.run_id)  # and it is an ordinary run on disk
    assert Run.read(tmp_path / "runs" / run.run_id).faults == run.faults


def test_a_run_is_judged_only_once_the_system_has_settled() -> None:
    import dataclasses

    det = trained()
    run = simulate(SECONDS, seed=43, fault="control_delay", onset_s=5)  # a fault from the start
    assert any(a.start_s < 20 for a in det.check(run).anomalies)
    settling = dataclasses.replace(SYSTEM, settle_s=20.0)
    det.model.system = settling
    try:
        late = Run(run.run_id, settling, run.t, run.data, run.faults)
        scores = det.model.score(late)
        # the smoothed score starts at 1 and only decays while unsettled
        assert all(s[scores.t < 20].max() <= 1.0 for s in scores.score.values())
        assert all(not z[scores.t < 20].any() for z in scores.z.values())
        assert all(a.start_s >= 20 for a in det.check(late).anomalies)
    finally:
        det.model.system = SYSTEM
    assert "settle_s" not in SYSTEM.to_dict()  # models saved before settle_s still match
    assert System.from_dict(settling.to_dict()).settle_s == 20.0
