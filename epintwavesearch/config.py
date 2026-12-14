"""Configuration shared by recording selection, indexing, and review."""

from dataclasses import dataclass
from math import isfinite


PATCH_SAMPLES = 256
WINDOW_SAMPLES = 12 * PATCH_SAMPLES
NOTCH_WIDTH_HZ = 1.0
NOTCH_TRANSITION_HZ = 1.0
NOTCH_MARGIN_HZ = (NOTCH_WIDTH_HZ + NOTCH_TRANSITION_HZ) / 2
PREPROCESSING_VERSION = 3
TARGET_RATES = {"scalp": 256, "ieeg": 1024}


@dataclass(frozen=True)
class RetrievalConfig:
    """Use None for notch off, or pass the preset/custom frequency in Hz."""

    modality: str
    notch_hz: float | None = None

    def __post_init__(self):
        if self.modality not in TARGET_RATES:
            raise ValueError("Select either scalp EEG or iEEG as the modality.")
        if self.notch_hz is not None:
            try:
                hz = float(self.notch_hz)
            except (TypeError, ValueError):
                raise ValueError("Notch frequency must be a finite positive number in Hz.") from None
            if not isfinite(hz) or hz <= 0:
                raise ValueError("Notch frequency must be a finite positive number in Hz.")
            object.__setattr__(self, "notch_hz", hz)

    @property
    def target_hz(self):
        return TARGET_RATES[self.modality]

    @property
    def patch_seconds(self):
        return PATCH_SAMPLES / self.target_hz

    @property
    def window_seconds(self):
        return WINDOW_SAMPLES / self.target_hz

    def metadata(self):
        return {
            "modality": self.modality,
            "hz": self.target_hz,
            "context": self.window_seconds,
            "patch": PATCH_SAMPLES,
            "notch_hz": self.notch_hz,
            "notch_width_hz": NOTCH_WIDTH_HZ if self.notch_hz is not None else None,
            "notch_transition_hz": NOTCH_TRANSITION_HZ if self.notch_hz is not None else None,
            "preprocessing": PREPROCESSING_VERSION,
        }


DEFAULT_CONFIG = RetrievalConfig("scalp")
