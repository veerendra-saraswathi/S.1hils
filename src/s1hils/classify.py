"""Which known fault an anomaly looks like.

Each fault class is the running mean of the signatures (detect.signature) of the labelled
runs learned for it. An anomaly takes the class it is most like, by cosine similarity, or
none ("unknown") if no class is like it enough: a fault the bench has not shown before is
reported as new, not forced into a known one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MIN_SIMILARITY = 0.6


@dataclass
class Classes:
    centroids: dict[str, np.ndarray] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    origins: dict[str, str] = field(default_factory=dict)

    def learn(self, name: str, origin: str, signature: np.ndarray) -> None:
        n = self.counts.get(name, 0)
        mean = self.centroids.get(name, np.zeros_like(signature))
        self.centroids[name] = (mean * n + signature) / (n + 1)
        self.counts[name] = n + 1
        self.origins[name] = origin

    def name(self, signature: np.ndarray) -> tuple[str | None, float | None]:
        best, best_sim = None, None
        for name, c in self.centroids.items():
            norm = float(np.linalg.norm(c) * np.linalg.norm(signature))
            sim = float(c @ signature) / norm if norm > 0 else 0.0
            if best_sim is None or sim > best_sim:
                best, best_sim = name, sim
        if best_sim is None or best_sim < MIN_SIMILARITY:
            return None, best_sim
        return best, best_sim

    def to_dict(self) -> dict:
        return {
            name: {
                "centroid": self.centroids[name].tolist(),
                "count": self.counts[name],
                "origin": self.origins[name],
            }
            for name in self.centroids
        }

    @classmethod
    def from_dict(cls, d: dict) -> Classes:
        c = cls()
        for name, v in d.items():
            c.centroids[name] = np.array(v["centroid"])
            c.counts[name] = v["count"]
            c.origins[name] = v["origin"]
        return c
