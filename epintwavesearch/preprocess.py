"""MNE-compatible FIR notch and batched FFT resampling of individual windows."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.signal import oaconvolve

from .config import NOTCH_MARGIN_HZ, NOTCH_TRANSITION_HZ, WINDOW_SAMPLES


@lru_cache(maxsize=128)
def notch_design(hz, frequency):
    from mne.filter import create_filter

    # These are the band-stop edges used by MNE notch_filter(notch_widths=1).
    return create_filter(
        None, hz, l_freq=frequency + NOTCH_MARGIN_HZ, h_freq=frequency - NOTCH_MARGIN_HZ,
        l_trans_bandwidth=NOTCH_TRANSITION_HZ / 2,
        h_trans_bandwidth=NOTCH_TRANSITION_HZ / 2,
        method="fir", phase="zero", fir_window="hamming", fir_design="firwin",
        verbose=False,
    )


class Preprocessor:
    def __init__(self, record, channel):
        if channel not in record.validated_leads:
            raise ValueError("Preprocessing requires a channel selected in the current configuration.")
        self.record = record
        self.channel = channel
        self.samples = record.sample_count(channel)
        self.rate = record.exact_rate(channel)
        self.target_rate = record.config.target_hz
        ratio = self.target_rate / self.rate
        self.up, self.down = ratio.numerator, ratio.denominator
        hz = record.config.notch_hz
        self.notch = notch_design(float(self.rate), hz) if hz is not None else None

    def native(self, start, stop, *, filtered=True):
        if not 0 <= start < stop <= self.samples:
            raise ValueError("Select a range of at least one sample within the file.")
        if self.notch is None or not filtered:
            return self.record.read(self.channel, start, stop)

        half = len(self.notch) // 2
        left, right = max(0, start - half), min(self.samples, stop + half)
        values = self.record.read(self.channel, left, right)
        # The FIR has finite support. Pad only at the actual file edges, with
        # the same odd reflection and zero extension as MNE reflect_limited.
        pad_left = left - (start - half)
        pad_right = stop + half - right
        if pad_left or pad_right:
            reflect_left = min(pad_left, len(values) - 1)
            reflect_right = min(pad_right, len(values) - 1)
            values = np.pad(values, (reflect_left, reflect_right), mode="reflect", reflect_type="odd")
            if pad_left > reflect_left or pad_right > reflect_right:
                values = np.pad(values, (pad_left - reflect_left, pad_right - reflect_right))
        # Direct convolution keeps a nonfinite sample from contaminating the whole FFT block.
        convolve = oaconvolve if np.isfinite(values).all() else np.convolve
        return convolve(values, self.notch, mode="valid")

    def target_length(self):
        return (self.samples * self.up + self.down - 1) // self.down

    def native_boundary(self, index):
        offset = (2 * index * self.down + self.up) // (2 * self.up)
        return min(self.samples, offset)

    def resample_windows(self, windows):
        """Run the MNE Epochs FFT configuration on equal-length native windows."""
        if not windows or self.rate == self.target_rate:
            return windows

        from mne.filter import resample

        by_length = defaultdict(list)
        for index, wave in enumerate(windows):
            by_length[len(wave)].append(index)
        result = [None] * len(windows)
        for length, indices in by_length.items():
            up, down = self.target_rate, float(self.rate)
            if round(length * (up / down)) != WINDOW_SAMPLES:
                # A fractional EDF rate can round the native endpoints in
                # different directions. Fit that interval to the fixed model width.
                up, down = WINDOW_SAMPLES, length
            batch = resample(
                np.stack([windows[i] for i in indices]), up=up, down=down,
                npad="auto", window="auto", pad="edge", method="fft", verbose=False,
            )
            for i, wave in zip(indices, batch):
                result[i] = wave
        return result


def read_waveform(record, channel, start, stop, *, filtered=False):
    """Read raw or filtered values at the same native sample coordinates."""
    if filtered and record.config.notch_hz is not None and channel in record.selected_leads:
        return Preprocessor(record, channel).native(start, stop)
    return record.read(channel, start, stop)
