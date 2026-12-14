"""Bounded physical EDF reads. Coordinates are half-open native sample intervals."""
import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from functools import cached_property
from os import PathLike, fspath
from pathlib import Path

import numpy as np

from .types import Waveform
from .config import DEFAULT_CONFIG, NOTCH_MARGIN_HZ, RetrievalConfig


SCALP_LABEL = re.compile(r"^(?:FP|AF|FC|FT|CP|TP|PO|F|T|C|P|O)(?:Z|\d)", re.I)
IEEG_LABEL = re.compile(r"^[A-Z][A-Z0-9'’ ]*?\d+(?:$|[\s\-_/])", re.I)
AUX_LABEL = re.compile(
    r"^(?:EDF Annotations|ECG|EKG|EOG|[LR]EOG|EMG|EEG\s+Annotations|RESP|"
    r"TRIG(?:GER)?|STATUS|MARKER|EVENT|PULSE|SPO2|SAO2|DC|AUX|GSR|"
    r"AIRFLOW|SNORE|BELT|PPG|ACCEL)(?:$|[\s\d_.:/\-])",
    re.I,
)
UV_PER_UNIT = {"uV": 1, "µV": 1, "mV": 1000, "V": 1000000}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class ChannelInfo:
    name: str
    samples_per_record: int
    scale: float
    shift: float


class Recording:
    def __init__(self, path, *, config=DEFAULT_CONFIG, leads=None):
        if not isinstance(path, (str, PathLike)):
            raise ValueError("Select a path to an EDF file.")
        path_text = fspath(path)
        if (
            not isinstance(path_text, str)
            or not path_text.strip()
            or "\n" in path_text
            or "\r" in path_text
        ):
            raise ValueError("Select a path to an EDF file.")
        self.config = config
        self.path = Path(path_text).resolve()
        with self.path.open("rb") as stream:
            header = stream.read(256)
            self.format = _edf_format(header)
            try:
                signal_count = int(header[252:256])
                header_size = int(header[184:192])
                declared_rows = int(header[236:244])
                self.record_seconds = Fraction(header[244:252].decode("ascii").strip())
            except ValueError:
                raise ValueError("Invalid EDF header length or sampling information.") from None
            if signal_count <= 0 or header_size != 256 * (signal_count + 1):
                raise ValueError("Invalid EDF signal count or header length.")
            signal_header = stream.read(header_size - 256)
            if len(signal_header) != header_size - 256:
                raise ValueError("The EDF signal header is incomplete.")
        fields = []
        start = 0
        for width in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32):
            stop = start + width * signal_count
            fields.append([
                signal_header[i:i + width].decode("latin1").strip()
                for i in range(start, stop, width)
            ])
            start = stop
        (
            labels, _transducers, units, physical_min, physical_max,
            digital_min, digital_max, _prefilters, samples_per_signal_record, _reserved,
        ) = fields
        self.date = None
        try:
            self.date = datetime.strptime(header[168:184].decode(), "%d.%m.%y%H.%M.%S")
            if self.date.year < 1985:
                self.date = self.date.replace(year=self.date.year + 100)
        except ValueError:
            pass
        try:
            counts = np.array(samples_per_signal_record, dtype=int)
        except ValueError:
            raise ValueError("Invalid EDF channel sample count.") from None
        if np.any(counts <= 0) or self.record_seconds <= 0:
            raise ValueError("Invalid EDF channel sample count or data record duration.")
        self.offsets = np.cumsum(np.r_[0, counts])
        size = self.path.stat()
        samples_per_record = int(self.offsets[-1])
        rows, remainder = divmod(size.st_size - header_size, samples_per_record * 2)
        if remainder or rows < 1 or declared_rows not in (-1, rows):
            raise ValueError("The EDF file size does not match the number of data records.")
        self.annotation_ids = tuple(
            i for i, label in enumerate(labels) if label.casefold() == "edf annotations"
        )
        self.channels: dict[int, ChannelInfo] = {}
        for i, label in enumerate(labels):
            unit = UV_PER_UNIT.get(units[i])
            if unit is None or i in self.annotation_ids:
                continue
            pmin, pmax = float(physical_min[i]), float(physical_max[i])
            dmin, dmax = float(digital_min[i]), float(digital_max[i])
            if not np.isfinite([pmin, pmax, dmin, dmax]).all() or dmin >= dmax or pmin == pmax:
                raise ValueError(f"EDF channel {label} has an invalid physical or digital range.")
            factor = unit * (pmax - pmin) / (dmax - dmin)
            self.channels[i] = ChannelInfo(label, int(counts[i]), factor, unit * pmin - factor * dmin)
        if not self.channels:
            raise ValueError("The file contains no readable channels with voltage units.")
        if leads is None:
            pattern = SCALP_LABEL if config.modality == "scalp" else IEEG_LABEL
            labels_by_id = ((i, self._label(info.name)) for i, info in self.channels.items())
            self.selected_leads = tuple(
                i for i, label in labels_by_id if not AUX_LABEL.match(label) and pattern.match(label)
            )
        else:
            selected = set(leads)
            unknown = selected - self.channels.keys()
            if unknown:
                ids = ", ".join(map(str, unknown))
                raise ValueError(f"{self.path.name} contains channel indices that cannot be selected: {ids}.")
            self.selected_leads = tuple(i for i in self.channels if i in selected)
        self.raw = np.memmap(self.path, "<i2", "r", header_size, (rows, samples_per_record))
        self.duration = float(rows * self.record_seconds)
        self.id = digest(
            [
                str(self.path),
                size.st_dev,
                size.st_ino,
                size.st_size,
                size.st_mtime_ns,
                size.st_ctime_ns,
                header.hex(),
                fields,
            ]
        )

    @staticmethod
    def _label(name):
        return re.sub(r"^EEG[\s:_]+", "", name, flags=re.I)

    def channel_name(self, channel_id):
        try:
            return self.channels[channel_id].name
        except KeyError:
            raise ValueError("Invalid channel index. Select a channel from the current recording.") from None

    def rate(self, channel_id):
        return self.channels[channel_id].samples_per_record / float(self.record_seconds)

    def exact_rate(self, channel_id):
        return self.channels[channel_id].samples_per_record / self.record_seconds

    def sample_count(self, channel_id):
        return len(self.raw) * self.channels[channel_id].samples_per_record

    @cached_property
    def validated_leads(self):
        """The file and configuration are fixed for this recording's lifetime."""
        _validate_selection(self)
        return frozenset(self.selected_leads)

    def validate_waveform(self, channel, start, stop):
        if channel not in self.validated_leads:
            raise ValueError("Select an example on a channel enabled in the current configuration.")
        if not 0 <= start < stop <= self.sample_count(channel):
            raise ValueError("Select a range of at least one sample within the file.")
        return Waveform(channel, start, stop)

    def read(self, channel_id, start, stop):
        info = self.channels[channel_id]
        count = info.samples_per_record
        if not 0 <= start < stop <= len(self.raw) * count:
            raise ValueError("Select a range of at least one sample within the file.")
        rows = self.raw[
            start // count : (stop - 1) // count + 1,
            self.offsets[channel_id] : self.offsets[channel_id + 1],
        ]
        return (
            rows.reshape(-1)[start % count : start % count + stop - start].astype(np.float64)
            * info.scale + info.shift
        )


def _edf_format(header):
    if len(header) != 256 or header[:8].strip() != b"0":
        raise ValueError("Invalid EDF version or fixed header. Supported formats are standard EDF and EDF+C.")
    flag = header[192:236].strip()
    if flag == b"EDF+D":
        raise ValueError("EDF+D is unsupported. Select a standard EDF or EDF+C file.")
    if flag not in (b"", b"EDF+C"):
        label = flag.decode("ascii", errors="replace")
        raise ValueError(f"Unsupported EDF format identifier {label}. Supported formats are standard EDF and EDF+C.")
    return "EDF+C" if flag else "EDF"


def open_exam(
    path: str | PathLike,
    config: RetrievalConfig = DEFAULT_CONFIG,
    leads: Iterable[int] | None = None,
):
    """Open one EDF for raw waveform access."""
    return Recording(path, config=config, leads=leads)


def validate_selection(record):
    _ = record.validated_leads  # Trigger validation once per recording.


def _validate_selection(record):
    if not record.selected_leads:
        raise ValueError("The current configuration has no channels to index. Check the modality and select at least one EEG channel.")
    config = record.config
    hz = config.notch_hz
    if hz is None:
        return
    rates = [(record.channel_name(i), record.rate(i)) for i in record.selected_leads]
    conflicts = [
        f"{name} (original rate: {rate:g} Hz)"
        for name, rate in rates if 2 * hz >= min(rate, config.target_hz)
    ]
    if conflicts:
        raise ValueError(
            f"The {hz:g} Hz notch frequency must be below both the original and target Nyquist frequencies "
            f"(target: {config.target_hz / 2:g} Hz). Affected channels: "
            + ", ".join(conflicts)
        )
    fir_conflicts = [
        f"{name} (original rate: {rate:g} Hz)"
        for name, rate in rates if hz <= NOTCH_MARGIN_HZ or hz + NOTCH_MARGIN_HZ >= rate / 2
    ]
    if fir_conflicts:
        raise ValueError(
            f"The FIR transition band for the {hz:g} Hz notch extends beyond the original sampling band. Affected channels: "
            + ", ".join(fir_conflicts)
        )
