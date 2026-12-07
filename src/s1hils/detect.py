"""From scores to anomalies: when, how long, which channels, and where it began.

A channel is flagged where its score passes its threshold. Flagged stretches shorter than
MIN_S are dropped, gaps shorter than GAP_S are bridged, and a stretch counts only if it
reaches CONFIRM times the threshold somewhere (hysteresis: a channel that only grazes its
threshold is noise, not a fault). Stretches on any channels that
overlap, or start within JOIN_S of one another, are one anomaly: a fault shows on several
channels, and on more as it spreads.

Root cause: the model of each subsystem predicts its channels from its inputs, so the
subsystem a fault is in stops following its inputs, while the subsystems after it respond
correctly to the wrong inputs they are given. Each subsystem's evidence is how far its worst
channel went past its threshold (in log terms), and how early it started. The subsystems
are ranked by that evidence, weighting a later start down: one that begins long after the
first is more likely an effect than the cause.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .model import Scores

MIN_S = 0.5
CONFIRM = 1.5
GAP_S = 1.0
JOIN_S = 3.0
LATE_S = 5.0  # evidence halves for each LATE_S a subsystem starts after the first
SIGNATURE_S = 5.0


@dataclass
class Stretch:
    channel: str
    start: float
    end: float
    peak: float  # highest score / threshold


@dataclass
class Suspect:
    subsystem: str
    onset_s: float
    peak: float
    evidence: float
    channels: list[str]


@dataclass
class Anomaly:
    start_s: float
    end_s: float
    stretches: list[Stretch]
    suspects: list[Suspect] = field(default_factory=list)  # most likely origin first
    signature: np.ndarray | None = None
    fault_class: str | None = None
    class_similarity: float | None = None

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def origin(self) -> str | None:
        return self.suspects[0].subsystem if self.suspects else None

    @property
    def confidence(self) -> float:
        total = sum(s.evidence for s in self.suspects)
        return self.suspects[0].evidence / total if total > 0 else 0.0


def stretches(scores: Scores) -> list[Stretch]:
    rate = scores.run.system.rate_hz
    out = []
    for ch, s in scores.score.items():
        thr = scores.threshold[ch]
        flagged = s > thr
        if not flagged.any():
            continue
        idx = np.flatnonzero(flagged)
        # runs of flagged samples, bridging short gaps
        breaks = np.flatnonzero(np.diff(idx) > GAP_S * rate)
        firsts = np.r_[idx[0], idx[breaks + 1]]
        lasts = np.r_[idx[breaks], idx[-1]]
        for a, b in zip(firsts, lasts):
            peak = float(s[a : b + 1].max() / thr)
            if (b - a + 1) / rate < MIN_S or peak < CONFIRM:
                continue
            out.append(Stretch(ch, float(scores.t[a]), float(scores.t[b]), peak))
    return sorted(out, key=lambda st: st.start)


def group(found: list[Stretch]) -> list[Anomaly]:
    anomalies: list[Anomaly] = []
    for st in found:
        last = anomalies[-1] if anomalies else None
        if last is not None and st.start <= max(last.end_s, last.start_s + JOIN_S):
            last.stretches.append(st)
            last.end_s = max(last.end_s, st.end)
        else:
            anomalies.append(Anomaly(st.start, st.end, [st]))
    return anomalies


def rank(anomaly: Anomaly, scores: Scores) -> None:
    system = scores.run.system
    first = anomaly.start_s
    by_sub: dict[str, list[Stretch]] = {}
    for st in anomaly.stretches:
        by_sub.setdefault(system.subsystem_of(st.channel), []).append(st)
    suspects = []
    for sub, sts in by_sub.items():
        onset = min(st.start for st in sts)
        peak = max(st.peak for st in sts)
        evidence = math.log1p(peak) * 0.5 ** ((onset - first) / LATE_S)
        channels = sorted(
            {st.channel for st in sts}, key=lambda c: min(s.start for s in sts if s.channel == c)
        )
        suspects.append(Suspect(sub, onset, peak, evidence, channels))
    anomaly.suspects = sorted(suspects, key=lambda s: -s.evidence)


def signature(anomaly: Anomaly, scores: Scores) -> np.ndarray:
    """The pattern of the anomaly's first seconds, as a unit vector: for each judged channel,
    its mean signed z (which way it went) and its RMS z (how much, which also catches a fault
    that makes a channel oscillate), both compressed."""
    t = scores.t
    window = (t >= anomaly.start_s) & (t <= min(anomaly.end_s, anomaly.start_s + SIGNATURE_S))
    if not window.any():
        window = (t >= anomaly.start_s) & (t <= anomaly.end_s)
    judged = scores.run.system.judged
    mean = np.array([float(np.mean(scores.z[ch][window])) for ch in judged])
    rms = np.array([float(np.sqrt(np.mean(scores.z[ch][window] ** 2))) for ch in judged])
    # RMS counts only above normal (1): a quiet channel adds nothing to the pattern
    v = np.concatenate([np.sign(mean) * np.log1p(np.abs(mean)), np.log(np.maximum(rms, 1.0))])
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else v


def find(scores: Scores) -> list[Anomaly]:
    anomalies = group(stretches(scores))
    for a in anomalies:
        rank(a, scores)
        a.signature = signature(a, scores)
    return anomalies
