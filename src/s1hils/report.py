"""A run's verdict as one self-contained HTML page: no scripts, no fonts, nothing fetched.

For each subsystem, a strip of how far its worst channel is from its threshold over the run
(1 is the threshold), with each anomaly shaded and, for a labelled run, the fault's onset
marked. Then each anomaly: when, how long, the subsystems it most likely began in, and the
channels that showed it.
"""

from __future__ import annotations

import html
from datetime import UTC, datetime

import numpy as np

from .check import Verdict

WIDTH, STRIP, PAD = 900, 54, 140
CAP = 100.0  # ratios are drawn on a log scale up to this


def _ratio(verdict: Verdict, subsystem: str) -> np.ndarray:
    sc = verdict.scores
    chans = [ch for ch in sc.run.system.subsystems[subsystem] if ch in sc.score]
    if not chans:
        return np.zeros_like(sc.t)
    return np.max([sc.score[ch] / sc.threshold[ch] for ch in chans], axis=0)


def _strip(verdict: Verdict, subsystem: str, y0: float, t0: float, t1: float) -> str:
    sc = verdict.scores
    r = np.clip(_ratio(verdict, subsystem), 1e-2, CAP)
    step = max(1, len(r) // 900)
    ts, rs = sc.t[::step], r[::step]
    span = max(t1 - t0, 1e-9)

    def x(t: float) -> float:
        return PAD + (t - t0) / span * (WIDTH - PAD - 10)

    def y(v: float) -> float:  # log scale: 0.01 at the bottom, CAP at the top
        return y0 + STRIP - 6 - (np.log10(v) + 2) / (np.log10(CAP) + 2) * (STRIP - 12)

    parts = [
        f'<text x="8" y="{y0 + STRIP / 2 + 4:.1f}" class="lab">{html.escape(subsystem)}</text>',
        f'<rect x="{PAD}" y="{y0}" width="{WIDTH - PAD - 10}" height="{STRIP - 4}" class="bg"/>',
    ]
    for a in verdict.anomalies:
        parts.append(
            f'<rect x="{x(a.start_s):.1f}" y="{y0}" width="{max(2, x(a.end_s) - x(a.start_s)):.1f}" '
            f'height="{STRIP - 4}" class="{"hit" if a.origin == subsystem else "span"}"/>'
        )
    parts.append(f'<line x1="{PAD}" x2="{WIDTH - 10}" y1="{y(1):.1f}" y2="{y(1):.1f}" class="thr"/>')
    pts = " ".join(f"{x(float(t)):.1f},{y(float(v)):.1f}" for t, v in zip(ts, rs))
    parts.append(f'<polyline points="{pts}" class="line"/>')
    return "\n".join(parts)


def render(verdict: Verdict) -> str:
    run = verdict.scores.run
    system = run.system
    t0, t1 = float(verdict.scores.t[0]), float(verdict.scores.t[-1])
    subs = list(system.subsystems)
    height = len(subs) * STRIP + 30
    span = max(t1 - t0, 1e-9)

    def x(t: float) -> float:
        return PAD + (t - t0) / span * (WIDTH - PAD - 10)

    svg = [
        f'<svg viewBox="0 0 {WIDTH} {height}" role="img" aria-label="Each subsystem against its threshold">'
    ]
    for i, sub in enumerate(subs):
        svg.append(_strip(verdict, sub, 4 + i * STRIP, t0, t1))
    for f in run.faults or []:
        fx = x(float(f["onset_s"]))
        svg.append(f'<line x1="{fx:.1f}" x2="{fx:.1f}" y1="0" y2="{len(subs) * STRIP}" class="onset"/>')
        svg.append(
            f'<text x="{fx + 4:.1f}" y="{len(subs) * STRIP + 14}" class="small">'
            f"labelled fault: {html.escape(str(f['class']))}</text>"
        )
    for k in range(0, int(t1) + 1, 20):
        svg.append(f'<text x="{x(k):.1f}" y="{len(subs) * STRIP + 26}" class="small">{k} s</text>')
    svg.append("</svg>")

    rows = []
    for i, a in enumerate(verdict.anomalies, 1):
        suspects = "; ".join(
            f"{html.escape(s.subsystem)} from {s.onset_s:.1f} s, peak {s.peak:.1f}× "
            f"({html.escape(', '.join(s.channels[:4]))}{'…' if len(s.channels) > 4 else ''})"
            for s in a.suspects
        )
        klass = html.escape(a.fault_class) if a.fault_class else "unknown (not like any learned fault)"
        rows.append(
            f"<tr><td>{i}</td><td>{a.start_s:.1f}–{a.end_s:.1f} s</td><td>{a.duration_s:.1f} s</td>"
            f"<td><b>{html.escape(a.origin or '?')}</b> ({100 * a.confidence:.0f}%)</td><td>{klass}</td>"
            f"<td>{suspects}</td></tr>"
        )
    table = (
        "<table><tr><th>#</th><th>When</th><th>Duration</th><th>Most likely origin</th><th>Looks like</th>"
        "<th>Subsystems, in order of evidence</th></tr>" + "".join(rows) + "</table>"
        if rows
        else "<p>No anomalies: every channel followed its inputs as in the healthy runs learned.</p>"
    )
    wear = ""
    if verdict.worn or verdict.forecast:
        items = [
            f"<li><b>Worn:</b> {html.escape(w.subsystem)} {html.escape(w.channel)} is past its limit "
            f"since the reference ({w.drift:.2f}; 1 is the limit)</li>"
            for w in verdict.worn
        ] + [f"<li><b>Forecast:</b> {html.escape(f.line())}</li>" for f in verdict.forecast]
        wear = "<h2>Wear across runs</h2><ul>" + "".join(items) + "</ul>"
    verdict_word = "PASS" if verdict.passed else "FAIL"
    labelled = ""
    if run.faults is not None:
        labelled = (
            "<p class='small'>Labelled: "
            + (
                ", ".join(
                    f"{html.escape(str(f['class']))} in {html.escape(str(f['origin']))} from {f['onset_s']} s"
                    for f in run.faults
                )
                or "healthy"
            )
            + ". Labels are not used to find anomalies.</p>"
        )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(run.run_id)}: {verdict_word}</title>
<style>
body {{ font: 14px/1.45 system-ui, sans-serif; margin: 24px; color: #1c1917; max-width: 980px; }}
h1 {{ font-size: 20px; margin: 0 0 4px; }} h2 {{ font-size: 16px; margin: 20px 0 4px; }} .pass {{ color: #15803d; }} .fail {{ color: #b91c1c; }}
svg {{ width: 100%; height: auto; }} .bg {{ fill: #fafaf9; }} .span {{ fill: #fde68a; opacity: .6; }}
.hit {{ fill: #fca5a5; opacity: .7; }} .line {{ fill: none; stroke: #1d4ed8; stroke-width: 1.2; }}
.thr {{ stroke: #b91c1c; stroke-dasharray: 4 3; }} .onset {{ stroke: #7c3aed; stroke-width: 1.5; }}
.lab {{ font-size: 12px; font-weight: 600; }} .small {{ font-size: 11px; fill: #57534e; color: #57534e; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 12px; }}
th, td {{ border-bottom: 1px solid #e7e5e4; text-align: left; padding: 4px 6px; vertical-align: top; }}
</style></head><body>
<h1>{html.escape(run.run_id)}: <span class="{verdict_word.lower()}">{verdict_word}</span></h1>
<p class="small">System {html.escape(system.name)}, {run.seconds:.0f} s at {system.rate_hz:g} Hz.
Checked {datetime.now(UTC):%Y-%m-%d %H:%M} UTC. Each strip is a subsystem's worst channel against its
threshold (dashed, log scale); red is an anomaly's most likely origin, amber the subsystems it spread to.</p>
{labelled}
{"".join(svg)}
{table}
{wear}
</body></html>
"""
