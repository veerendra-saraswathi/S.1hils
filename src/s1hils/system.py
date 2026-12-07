"""The system under test, as the bench's architecture diagram gives it.

A HILS bench is a few subsystems in a closed loop. Each subsystem turns its inputs (the
channels of the subsystems that feed it) into its own channels. S.1hils learns that relation
for each channel from healthy runs. A fault breaks it only where the fault is: downstream
subsystems still respond correctly to the wrong inputs they are given, so the subsystem whose
own relation broke is where the error began.

    subsystems       name -> its channels, in order
    inputs           name -> the subsystems that feed it
    exogenous        channels nothing on the bench computes (setpoints, the test profile):
                     used as inputs to their subsystem, never judged
    dynamic          channels with memory (integrators, lags): their own last values are
                     inputs too
    channel_inputs   channel -> other channels of its own subsystem it is computed from
                     (a motor's current from its speed, a battery's voltage from its charge)
    settle_s         seconds from a run's start that are not judged, while the system
                     settles after the test starts (a controller taking its first setpoint)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class System:
    name: str
    rate_hz: float
    subsystems: dict[str, list[str]]
    inputs: dict[str, list[str]]
    exogenous: list[str] = field(default_factory=list)
    dynamic: list[str] = field(default_factory=list)
    channel_inputs: dict[str, list[str]] = field(default_factory=dict)
    settle_s: float = 0.0

    def __post_init__(self) -> None:
        if self.settle_s < 0:
            raise ValueError("settle_s cannot be negative")
        owner = {}
        for sub, channels in self.subsystems.items():
            for ch in channels:
                if ch in owner:
                    raise ValueError(f"channel {ch} is in both {owner[ch]} and {sub}")
                owner[ch] = sub
        for sub, feeds in self.inputs.items():
            if sub not in self.subsystems:
                raise ValueError(f"inputs name an unknown subsystem {sub}")
            for f in feeds:
                if f not in self.subsystems:
                    raise ValueError(f"{sub} is fed by an unknown subsystem {f}")
        for ch in [*self.exogenous, *self.dynamic, *self.channel_inputs]:
            if ch not in owner:
                raise ValueError(f"unknown channel {ch}")
        for ch, sources in self.channel_inputs.items():
            for s in sources:
                if owner.get(s) != owner[ch]:
                    raise ValueError(f"{ch} may only be computed from its own subsystem's channels, not {s}")

    @property
    def channels(self) -> list[str]:
        return [ch for chs in self.subsystems.values() for ch in chs]

    @property
    def judged(self) -> list[str]:
        """The channels S.1hils learns and checks: every channel the bench computes."""
        return [ch for ch in self.channels if ch not in self.exogenous]

    def subsystem_of(self, channel: str) -> str:
        for sub, chs in self.subsystems.items():
            if channel in chs:
                return sub
        raise KeyError(channel)

    def sources(self, channel: str) -> list[str]:
        """The channels a channel's relation is learned from: its subsystem's inputs, the
        exogenous channels of its own subsystem, and what it is declared to be computed from."""
        sub = self.subsystem_of(channel)
        out = [ch for feed in self.inputs.get(sub, []) for ch in self.subsystems[feed]]
        out += [ch for ch in self.subsystems[sub] if ch in self.exogenous and ch != channel]
        out += [ch for ch in self.channel_inputs.get(channel, []) if ch not in out]
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rate_hz": self.rate_hz,
            "subsystems": self.subsystems,
            "inputs": self.inputs,
            "exogenous": self.exogenous,
            "dynamic": self.dynamic,
            "channel_inputs": self.channel_inputs,
            # left out when 0, so that models saved before settle_s existed still match
            **({"settle_s": self.settle_s} if self.settle_s else {}),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> System:
        return cls(
            name=d["name"],
            rate_hz=float(d["rate_hz"]),
            subsystems={k: list(v) for k, v in d["subsystems"].items()},
            inputs={k: list(v) for k, v in d.get("inputs", {}).items()},
            exogenous=list(d.get("exogenous", [])),
            dynamic=list(d.get("dynamic", [])),
            channel_inputs={k: list(v) for k, v in d.get("channel_inputs", {}).items()},
            settle_s=float(d.get("settle_s", 0.0)),
        )
