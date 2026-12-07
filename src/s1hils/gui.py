"""The bench GUI: a local web page for a model and a directory of runs.

    s1hils serve MODEL RUNS [--port 8770] [--host 127.0.0.1]

Pages:

    /             the runs, newest first, each with its verdict; what the model knows;
                  any wear forecast
    /run/NAME     a run's report (report.py)
    /wear         the wear trend across checked runs (forecast.py), as a chart and a table
    /live/NAME    a run that is being recorded, checked as it goes (live.py)

It only reads. It never learns, records drift or retakes the reference: those stay
deliberate steps on the command line. So a page can be opened as often as anyone likes.
It binds to this machine only, unless --host says otherwise. It uses the standard library
alone, so a bench PC needs nothing more. Nothing is fetched from the internet.
"""

from __future__ import annotations

import html
import json
import threading
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from .check import Detector, Verdict
from .forecast import WINDOW, forecast
from .live import Event, watch
from .run import Run

RECORDING_S = 15.0  # a run with no `done`, written to this recently, is being recorded

# Categorical colours for the subsystems, in a fixed order (validated light and dark pairs).
SERIES_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SERIES_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]

STYLE = """
:root { color-scheme: light; --bg: #ffffff; --text: #191919; --muted: #666666; --line: #e5e5e5;
  --pass: #15803d; --fail: #b91c1c; --warn: #a16207; --grid: #ececec; --limit: #999999; %LIGHT% }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark; --bg: #191919; --text: #efefef;
  --muted: #9c9c9c; --line: #333333; --pass: #4ade80; --fail: #f87171; --warn: #facc15;
  --grid: #2a2a2a; --limit: #777777; %DARK% } }
body { font: 14px/1.45 system-ui, sans-serif; margin: 24px; color: var(--text); background: var(--bg);
  max-width: 1040px; }
a { color: inherit; } nav { margin-bottom: 16px; color: var(--muted); } nav a { margin-right: 14px; }
h1 { font-size: 20px; margin: 0 0 6px; } h2 { font-size: 16px; margin: 22px 0 6px; }
.muted { color: var(--muted); } code, .path { overflow-wrap: anywhere; }
.scroll { overflow-x: auto; } .pass { color: var(--pass); } .fail { color: var(--fail); }
.warn { color: var(--warn); }
table { border-collapse: collapse; width: 100%; }
th, td { border-bottom: 1px solid var(--line); text-align: left; padding: 5px 8px; vertical-align: top; }
th { font-weight: 600; } td.num { font-variant-numeric: tabular-nums; }
.badge { font-weight: 600; } .notice { padding: 8px 12px; border: 1px solid var(--line); border-radius: 6px;
  margin: 10px 0; }
svg text { fill: var(--muted); font-size: 11px; } svg .lab { fill: var(--text); font-size: 12px; }
.legend span { display: inline-block; margin-right: 16px; }
.legend i { display: inline-block; width: 14px; height: 3px; border-radius: 2px; vertical-align: middle;
  margin-right: 6px; }
#events li { margin: 2px 0; font-variant-numeric: tabular-nums; }
"""


def _style(subsystems: list[str]) -> str:
    light = " ".join(f"--s{i}: {SERIES_LIGHT[i % 8]};" for i in range(len(subsystems)))
    dark = " ".join(f"--s{i}: {SERIES_DARK[i % 8]};" for i in range(len(subsystems)))
    return STYLE.replace("%LIGHT%", light).replace("%DARK%", dark)


def _page(title: str, body: str, subsystems: list[str], script: str = "") -> bytes:
    nav = '<nav><a href="/">Runs</a><a href="/wear">Wear</a></nav>'
    return (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>'
        f"<style>{_style(subsystems)}</style></head><body>{nav}{body}{script}</body></html>"
    ).encode()


@dataclass
class _Live:
    events: list[dict] = field(default_factory=list)
    verdict: dict | None = None
    error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


class Bench:
    """The model and the runs directory, as the pages see them."""

    def __init__(self, model: Path, runs: Path) -> None:
        self.model_path, self.runs_dir = model, runs
        self._det: Detector | None = None
        self._det_mtime = 0.0
        self._verdicts: dict[tuple, Verdict] = {}
        self._live: dict[str, _Live] = {}
        self._lock = threading.Lock()

    def detector(self) -> Detector:
        """The model, reloaded when its file changes (after `learn` or `check` on the command line)."""
        mtime = self.model_path.stat().st_mtime
        with self._lock:
            if self._det is None or mtime != self._det_mtime:
                self._det, self._det_mtime = Detector.load(self.model_path), mtime
                self._verdicts.clear()
            return self._det

    def runs(self) -> list[Path]:
        """The run directories, newest first."""
        found = [
            d for d in self.runs_dir.iterdir() if (d / "run.json").is_file() and (d / "data.csv").is_file()
        ]
        return sorted(found, key=lambda d: (d / "data.csv").stat().st_mtime, reverse=True)

    def run_dir(self, name: str) -> Path | None:
        """A run by its directory name: only a direct child of the runs directory."""
        return next((d for d in self.runs() if d.name == name), None)

    @staticmethod
    def recording(d: Path) -> bool:
        return not (d / "done").exists() and time.time() - (d / "data.csv").stat().st_mtime < RECORDING_S

    def verdict(self, d: Path) -> Verdict:
        det = self.detector()
        key = (d.name, (d / "run.json").stat().st_mtime, (d / "data.csv").stat().st_mtime, self._det_mtime)
        with self._lock:
            hit = self._verdicts.get(key)
        if hit is None:
            hit = det.check(Run.read(d))
            with self._lock:
                self._verdicts[key] = hit
        return hit

    def live(self, d: Path) -> _Live:
        with self._lock:
            state = self._live.get(d.name)
            if state is None:
                state = self._live[d.name] = _Live()
                threading.Thread(target=self._watch, args=(d, state), daemon=True).start()
            return state

    def _watch(self, d: Path, state: _Live) -> None:
        try:
            for item in watch(self.detector(), d):
                with state.lock:
                    if isinstance(item, Event):
                        state.events.append({**item.to_dict(), "text": item.line()})
                    else:
                        state.verdict = item.to_dict()
        except Exception as e:  # noqa: BLE001 (shown on the page; the server carries on)
            with state.lock:
                state.error = f"{type(e).__name__}: {e}"


# --------------------------------------------------------------------------- pages


def runs_page(bench: Bench) -> bytes:
    det = bench.detector()
    system = det.model.system
    subs = list(system.subsystems)
    rows = []
    for d in bench.runs():
        name = html.escape(d.name)
        if bench.recording(d):
            rows.append(
                f'<tr><td><a href="/live/{name}">{name}</a></td><td class="badge warn">recording</td>'
                f'<td colspan="3"><a href="/live/{name}">watch it live</a></td></tr>'
            )
            continue
        try:
            v = bench.verdict(d)
        except ValueError as e:  # another system's run, or a broken one
            rows.append(
                f'<tr><td>{name}</td><td class="muted">–</td><td colspan="3">{html.escape(str(e))}</td></tr>'
            )
            continue
        run = v.scores.run
        word = "PASS" if v.passed else "FAIL"
        what = []
        for a in v.anomalies:
            what.append(
                f"{a.start_s:.1f} s: {html.escape(a.origin or '?')}, {html.escape(a.fault_class or 'unknown fault')}"
            )
        what += [f"worn: {html.escape(w.subsystem)} {html.escape(w.channel)}" for w in v.worn]
        label = ""
        if run.faults:
            label = ", ".join(html.escape(str(f["class"])) for f in run.faults)
        elif run.meta.get("wear"):
            label = "wear " + ", ".join(f"{html.escape(k)} {v:g}" for k, v in run.meta["wear"].items())
        rows.append(
            f'<tr><td><a href="/run/{name}">{name}</a></td>'
            f'<td class="badge {word.lower()}">{word}</td><td class="num">{run.seconds:.0f} s</td>'
            f"<td>{'<br>'.join(what) or '<span class=muted>nothing found</span>'}</td>"
            f'<td class="muted">{label}</td></tr>'
        )
    fc = forecast(system, det.history)
    notice = "".join(f'<p class="notice warn">Wear forecast: {html.escape(f.line())}</p>' for f in fc)
    classes = ", ".join(f"{html.escape(k)} ({n})" for k, n in det.classes.counts.items()) or "none yet"
    ref = (
        f"wear measured from the model after {det.model.reference_at} healthy runs"
        if det.model.reference
        else "no wear reference yet"
    )
    table = (
        "<div class='scroll'><table><tr><th>Run</th><th>Verdict</th><th>Length</th><th>Found</th><th>Labelled</th></tr>"
        + "".join(rows)
        + "</table></div>"
        if rows
        else f"<p class='muted'>No runs in {html.escape(str(bench.runs_dir))} yet.</p>"
    )
    body = (
        f"<h1>{html.escape(system.name)}</h1>"
        f"<p class='muted path'>Model {html.escape(bench.model_path.name)}: {len(det.model.runs)} healthy runs learned; "
        f"fault classes {classes}; {ref}. Runs in {html.escape(str(bench.runs_dir))}, newest first. "
        "This page only reads: learning and recording stay on the command line.</p>"
        f"{notice}{table}"
    )
    return _page(system.name, body, subs)


def run_page(bench: Bench, d: Path) -> bytes:
    from .report import render

    page = render(bench.verdict(d))
    nav = (
        '<nav style="margin-bottom: 14px"><a href="/" style="margin-right: 14px">Runs</a>'
        '<a href="/wear">Wear</a></nav>'
    )
    return page.replace("<body>", "<body>" + nav, 1).encode()


def _trend(det: Detector) -> tuple[list[str], dict[str, list[tuple[float, str]]]]:
    """Per subsystem, for each run in the history, its channel with the largest drift."""
    system = det.model.system
    hist = det.history
    series: dict[str, list[tuple[float, str]]] = {}
    for sub, chans in system.subsystems.items():
        pts = []
        for h in hist:
            got = [(h["drift"][c], c) for c in chans if c in h["drift"]]
            pts.append(max(got, key=lambda p: abs(p[0])) if got else (0.0, ""))
        if any(c for _, c in pts):
            series[sub] = pts
    return [h["run_id"] for h in hist], series


def wear_chart(det: Detector) -> str:
    """A line per subsystem: its most drifted channel in each run, against the ±1 limits."""
    run_ids, series = _trend(det)
    subs = list(det.model.system.subsystems)
    n = len(run_ids)
    if n == 0:
        return "<p class='muted'>No runs checked with drift recorded yet: run `s1hils check` on each bench run.</p>"
    w, h, left, right, top, bottom = 900, 300, 44, 120, 12, 28
    top_val = max(1.2, *(abs(v) for pts in series.values() for v, _ in pts))
    lo, hi = -top_val, top_val

    def x(i: int) -> float:
        return left + (i / max(n - 1, 1)) * (w - left - right)

    def y(v: float) -> float:
        return top + (hi - v) / (hi - lo) * (h - top - bottom)

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Wear trend across runs">']
    for v in (-1.0, -0.5, 0.0, 0.5, 1.0):
        cls = "var(--limit)" if abs(v) == 1 else "var(--grid)"
        dash = ' stroke-dasharray="5 4"' if abs(v) == 1 else ""
        out.append(
            f'<line x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{cls}"{dash}/>'
        )
        out.append(f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:+.1f}</text>')
    out.append(f'<text x="{left + 6}" y="{y(1) - 5:.1f}">fails above</text>')
    out.append(f'<text x="{left + 6}" y="{y(-1) + 14:.1f}">fails below</text>')
    step = max(1, n // 10)
    for i in range(0, n, step):
        out.append(f'<text x="{x(i):.1f}" y="{h - 8}" text-anchor="middle">{i + 1}</text>')
    labels = []
    for sub, pts in series.items():
        k = subs.index(sub)
        colour = f"var(--s{k})"
        path = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, (v, _) in enumerate(pts))
        out.append(f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="2"/>')
        for i, (v, ch) in enumerate(pts):
            tip = f"{html.escape(run_ids[i])}: {html.escape(sub)} {html.escape(ch)} {v:+.2f}"
            out.append(
                f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="4" fill="{colour}" stroke="var(--bg)" stroke-width="2">'
                f"<title>{tip}</title></circle>"
                f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="10" fill="transparent"><title>{tip}</title></circle>'
            )
        labels.append([y(pts[-1][0]), sub])
    labels.sort()
    for i in range(1, len(labels)):  # keep end labels apart
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 13)
    for ly, sub in labels:
        out.append(f'<text class="lab" x="{x(n - 1) + 8:.1f}" y="{ly + 4:.1f}">{html.escape(sub)}</text>')
    out.append(
        f'<text x="{(left + w - right) / 2:.1f}" y="{h}" text-anchor="middle">run (oldest first)</text>'
    )
    out.append("</svg>")
    legend = "".join(
        f'<span><i style="background: var(--s{subs.index(sub)})"></i>{html.escape(sub)}</span>'
        for sub in series
    )
    return f'<div class="legend">{legend}</div>' + "".join(out)


def wear_page(bench: Bench) -> bytes:
    det = bench.detector()
    system = det.model.system
    run_ids, series = _trend(det)
    fc = forecast(system, det.history)
    rows = []
    for sub, pts in series.items():
        v, ch = pts[-1]
        f = next((f for f in fc if f.subsystem == sub), None)
        say = html.escape(f.line()) if f else "<span class=muted>no trend</span>"
        rows.append(
            f"<tr><td>{html.escape(sub)}</td><td>{html.escape(ch)}</td><td class='num'>{v:+.2f}</td><td>{say}</td></tr>"
        )
    table = (
        "<h2>Latest run</h2><div class='scroll'><table><tr><th>Subsystem</th><th>Most drifted channel</th><th>Drift</th>"
        "<th>Forecast</th></tr>" + "".join(rows) + "</table></div>"
        if rows
        else ""
    )
    notice = "".join(f'<p class="notice warn">{html.escape(f.line())}</p>' for f in fc)
    body = (
        "<h1>Wear across runs</h1>"
        "<p class='muted'>For each checked run, how near each subsystem came to failing against the fixed "
        f"reference: ±1 is where runs start to fail. A forecast needs a steady trend over the last {WINDOW} runs. "
        f"{len(run_ids)} runs recorded.</p>"
        f"{notice}{wear_chart(det)}{table}"
    )
    return _page("Wear", body, list(system.subsystems))


LIVE_SCRIPT = """<script>
const name = %NAME%;
async function poll() {
  try {
    const r = await fetch('/api/live/' + encodeURIComponent(name));
    const s = await r.json();
    document.getElementById('events').innerHTML = s.events.map(e => '<li>' + esc(e.text) + '</li>').join('')
      || '<li class="muted">nothing found so far</li>';
    const st = document.getElementById('status');
    if (s.error) { st.textContent = s.error; st.className = 'fail'; return; }
    if (s.verdict) {
      st.innerHTML = 'Finished: <b class="' + s.verdict.verdict.toLowerCase() + '">' + s.verdict.verdict +
        '</b>. <a href="/run/' + encodeURIComponent(name) + '">Full report</a>';
      return;
    }
    st.textContent = 'Recording, checked as it comes in…';
  } catch (e) { document.getElementById('status').textContent = 'Lost the server: ' + e; }
  setTimeout(poll, 1000);
}
function esc(t) { const d = document.createElement('div'); d.textContent = t; return d.innerHTML; }
poll();
</script>"""


def live_page(bench: Bench, d: Path) -> bytes:
    bench.live(d)
    body = (
        f"<h1>{html.escape(d.name)}: live</h1><p id='status' class='muted'>Starting…</p>"
        "<h2>Events</h2><ul id='events'></ul>"
    )
    script = LIVE_SCRIPT.replace("%NAME%", json.dumps(d.name))
    return _page(f"{d.name}: live", body, list(bench.detector().model.system.subsystems), script)


def live_api(bench: Bench, d: Path) -> bytes:
    state = bench.live(d)
    with state.lock:
        return json.dumps({"events": state.events, "verdict": state.verdict, "error": state.error}).encode()


# --------------------------------------------------------------------------- server


def handler(bench: Bench) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = unquote(self.path.split("?", 1)[0])
            try:
                if path == "/":
                    return self._send(runs_page(bench))
                if path == "/wear":
                    return self._send(wear_page(bench))
                for prefix, make, kind in (
                    ("/run/", run_page, "text/html"),
                    ("/live/", live_page, "text/html"),
                    ("/api/live/", live_api, "application/json"),
                ):
                    if path.startswith(prefix):
                        d = bench.run_dir(path[len(prefix) :])
                        if d is None:
                            return self._send(b"no such run", HTTPStatus.NOT_FOUND, "text/plain")
                        return self._send(make(bench, d), kind=kind)
                return self._send(b"not found", HTTPStatus.NOT_FOUND, "text/plain")
            except Exception as e:  # noqa: BLE001 (one bad page must not stop the GUI)
                self._send(
                    f"{type(e).__name__}: {e}".encode(), HTTPStatus.INTERNAL_SERVER_ERROR, "text/plain"
                )

        def _send(self, body: bytes, status: HTTPStatus = HTTPStatus.OK, kind: str = "text/html") -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            pass

    return Handler


def serve(model: Path, runs: Path, host: str = "127.0.0.1", port: int = 8770) -> ThreadingHTTPServer:
    bench = Bench(model, runs)
    bench.detector()  # fail now, not on the first page, if the model cannot be read
    return ThreadingHTTPServer((host, port), handler(bench))
