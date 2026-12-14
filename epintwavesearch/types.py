"""Internal retrieval types. All intervals use native half-open sample coordinates."""

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np


class Waveform(NamedTuple):
    channel: int
    start: int
    stop: int


class Evidence(NamedTuple):
    waveform: Waveform
    patch: Waveform

    def as_row(self):
        return [*self.waveform, self.patch.start, self.patch.stop]


@dataclass
class CandidateGroup:
    id: str
    time: float
    evidence: dict[int, Evidence] = field(default_factory=dict)

    def as_dict(self):
        return {
            "id": self.id,
            "time": self.time,
            "evidence": [item.as_row() for item in self.evidence.values()],
        }


@dataclass(frozen=True)
class RankedHits:
    index_key: str
    seed: tuple[int, int, int]
    coords: np.ndarray
