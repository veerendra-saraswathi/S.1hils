"""Filing a checked run in S2 (optional: S.1hils needs no S2 to run).

`s1hils check --s2` and `s1hils watch --s2` file each verdict in S2 through the hils-results
pack (ontologies/hils-results), as S.1hils's own service account (Keycloak client s1hils,
role hils-recorder). What it files goes into drone-engineering's engineering record:

    the run        a completed TestRun of kind HILS, id = the run's id, with the verdict
    each anomaly   an Anomaly (detector HILS_MODEL, status OPEN) found in that run, id
                   {run id}-a{n}; the subsystem it most likely began in is a suspicion in
                   its title, and the fault it looks like is mapped to a fault class
    each worn      an Anomaly too, id {run id}-w{n}: the run failed on wear, not a fault
    channel
    forecasts      one WearForecast per bench system and subsystem (id system:subsystem),
                   recorded when it first appears, updated each run, cleared when the
                   trend no longer holds; only from runs with no anomalies, since a fault
                   moves the drift off its trend

It records and nothing more. S2's policy (policies/s2/hils/results.rego) lets the service
account run only these actions. A person confirms an anomaly's cause (drone-engineering's
attributeAnomaly) and acknowledges a forecast, from S2's triage queues.

Filing is idempotent: what is already on record is left as it is, so filing a run again,
or again after a failure part way, files only what is missing. Run ids must therefore be
unique on a bench: a second run with the same id is taken to be already filed.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from . import ontology
from .check import Verdict
from .run import Run

DEFAULT_API = "http://localhost:8000"
DEFAULT_TOKEN_URL = "http://localhost:8080/realms/s2/protocol/openid-connect/token"
CLIENT_ID = "s1hils"
DEV_SECRET = "s1hils-dev-secret"  # the Compose stack's (S2's keycloak-clients/s1hils.json)

# S.1hils's fault classes are learned from labelled runs and named by whoever labels them. The
# bench's names that match one of drone-engineering's fault classes are mapped; the rest are
# OTHER, with S.1hils's own name in the anomaly's title.
FAULT_CLASSES = {
    "motor_degradation": "REDUCED_GAIN",
    "control_delay": "TIMING_DRIFT",
}


class S2FilingError(Exception):
    """S2 refused or failed part of the filing. What was filed before it stays filed."""


def service_token(token_url: str, client_id: str = CLIENT_ID, secret: str | None = None) -> str:
    """A token for S.1hils's service account (client credentials). The secret comes from
    S1HILS_SECRET; the default is the Compose stack's."""
    form = {
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": secret or os.environ.get("S1HILS_SECRET", DEV_SECRET),
    }
    req = urllib.request.Request(token_url, data=urllib.parse.urlencode(form).encode(), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())["access_token"]
    except urllib.error.HTTPError as e:
        raise S2FilingError(f"{token_url}: HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from e
    except (urllib.error.URLError, OSError) as e:
        raise S2FilingError(f"cannot reach {token_url}: {e}") from e


def connect(
    api: str = DEFAULT_API, token_url: str = DEFAULT_TOKEN_URL, client_id: str = CLIENT_ID
) -> ontology.Ontology:
    return ontology.Ontology.connect(api, service_token(token_url, client_id))


def _iso(t: datetime) -> str:
    return t.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def ended_at(directory) -> datetime:
    """When a run on disk ended: when its data was last written."""
    return datetime.fromtimestamp((directory / "data.csv").stat().st_mtime, UTC)


@dataclass
class Filed:
    run_id: str
    run: bool = False  # the TestRun was filed now (False: it was on record)
    anomalies: list[str] = field(default_factory=list)  # raised now
    already: int = 0  # anomalies already on record
    recorded: list[str] = field(default_factory=list)  # forecasts
    updated: list[str] = field(default_factory=list)
    cleared: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = [
            f"S2: {self.run_id} {'filed' if self.run else 'already on record'}"
            + (f", {_anomalies(len(self.anomalies))} raised" if self.anomalies else "")
            + (f", {_anomalies(self.already)} already on record" if self.already else "")
        ]
        for verb, ids in (("recorded", self.recorded), ("updated", self.updated), ("cleared", self.cleared)):
            if ids:
                out.append(f"S2: wear forecast {verb}: {', '.join(ids)}")
        if self.anomalies or self.recorded:
            out.append("S2: for a person: confirm the anomalies' causes and acknowledge forecasts in triage")
        return out


def _anomalies(n: int) -> str:
    return f"{n} anomaly" if n == 1 else f"{n} anomalies"


def _exists(get, key: str) -> bool:
    try:
        get(key)
    except ontology.S2Error as e:
        if e.status == 404:
            return False
        raise
    return True


def _done(ex: ontology.ActionExecution, what: str) -> None:
    if ex.status != "succeeded":
        reason = (ex.error or {}).get("message") or ex.status
        raise S2FilingError(f"S2 did not file {what}: {reason}")


def _anomaly_title(a) -> str:
    klass = f", looks like {a.fault_class}" if a.fault_class else ""
    origin = a.origin or "unknown subsystem"
    return f"Suspected {origin} ({100 * a.confidence:.0f}%){klass}, {a.start_s:.1f}–{a.end_s:.1f} s"[:300]


def _note(verdict: Verdict) -> str:
    lines = [f"S.1hils verdict: {'PASS' if verdict.passed else 'FAIL'}"]
    lines += [
        f"anomaly {a.start_s:.1f}–{a.end_s:.1f} s, origin {a.origin}, looks like {a.fault_class or 'unknown fault'}"
        for a in verdict.anomalies
    ]
    lines += [f"worn: {w.subsystem} {w.channel} ({w.drift:.2f})" for w in verdict.worn]
    lines += [f"forecast: {f.line()}" for f in verdict.forecast]
    return "\n".join(lines)[:2000]


class Recorder:
    """Files verdicts in S2 through the typed client (ontology.py), over any transport."""

    def __init__(self, onto: ontology.Ontology) -> None:
        self.onto = onto

    def _call(self, fn, what: str, **params) -> None:
        try:
            ex = fn(**params)
        except ontology.S2Error as e:
            why = "; ".join(e.reasons) or e.message
            raise S2FilingError(f"S2 refused {what}: {why}") from e
        _done(ex, what)

    def file(self, run: Run, verdict: Verdict, ended: datetime, log_uri: str | None = None) -> Filed:
        acts = self.onto.actions
        rid = verdict.run_id
        system = run.system.name
        started = ended - timedelta(seconds=run.seconds)
        f = Filed(rid)

        if not _exists(self.onto.test_run.get, rid):
            self._call(
                acts.file_hils_run,
                f"run {rid}",
                test_run_id=rid,
                name=f"HILS {system} {rid}",
                verdict="PASS" if verdict.passed else "FAIL",
                bench=system,
                started_at=_iso(started),
                ended_at=_iso(ended),
                log_uri=log_uri,
                note=_note(verdict),
                idempotency_key=f"s1hils:run:{rid}",
            )
            f.run = True

        raised = [
            (
                f"{rid}-a{n}",
                {
                    "title": _anomaly_title(a),
                    "fault_class": FAULT_CLASSES.get(a.fault_class or "", "OTHER"),
                    "detected_at": _iso(started + timedelta(seconds=a.start_s)),
                    "duration_s": round(a.duration_s, 2),
                },
            )
            for n, a in enumerate(verdict.anomalies, 1)
        ] + [
            (
                f"{rid}-w{n}",
                {
                    "title": f"Worn: {w.subsystem} {w.channel} past its limit since the reference ({w.drift:.2f})",
                    "fault_class": "OTHER",
                    "detected_at": _iso(started),
                    "duration_s": round(run.seconds, 2),
                },
            )
            for n, w in enumerate(verdict.worn, 1)
        ]
        for aid, p in raised:
            if _exists(self.onto.anomaly.get, aid):
                f.already += 1
                continue
            self._call(
                acts.raise_hils_anomaly,
                f"anomaly {aid}",
                anomaly_id=aid,
                test_run_id=rid,
                severity="WARNING",
                idempotency_key=f"s1hils:anomaly:{aid}",
                **p,
            )
            f.anomalies.append(aid)

        # A fault moves the drift off its trend, and a labelled fault run has no forecast at all:
        # forecasts are brought up to date only from runs with nothing found in them.
        if not verdict.anomalies and not run.faults:
            self._forecasts(verdict, system, f, _iso(ended))
        return f

    def _forecasts(self, verdict: Verdict, system: str, f: Filed, at: str) -> None:
        acts = self.onto.actions
        rid = verdict.run_id
        now = set()
        for fc in verdict.forecast:
            fid = f"{system}:{fc.subsystem}"
            now.add(fid)
            params = {
                "forecast_id": fid,
                "system": system,
                "subsystem": fc.subsystem,
                "channel": fc.channel,
                "drift": round(fc.drift, 3),
                "runs_left": round(fc.runs_left, 1),
                "last_run_id": rid,
                "at": at,
            }
            if _exists(self.onto.wear_forecast.get, fid):
                self._call(
                    acts.update_wear_forecast,
                    f"forecast {fid}",
                    idempotency_key=f"s1hils:update:{fid}:{rid}",
                    **params,
                )
                f.updated.append(fid)
            else:
                self._call(
                    acts.record_wear_forecast,
                    f"forecast {fid}",
                    idempotency_key=f"s1hils:record:{fid}:{rid}",
                    **params,
                )
                f.recorded.append(fid)
        for old in self.onto.wear_forecast.iter_all():
            if old.system == system and old.status == "OPEN" and old.forecast_id not in now:
                self._call(
                    acts.clear_wear_forecast,
                    f"forecast {old.forecast_id}",
                    forecast_id=old.forecast_id,
                    last_run_id=rid,
                    at=at,
                    idempotency_key=f"s1hils:clear:{old.forecast_id}:{rid}",
                )
                f.cleared.append(old.forecast_id)
