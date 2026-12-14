"""Resumable staging and read-only, contiguous retrieval arrays."""
from collections import defaultdict
import fcntl
import json
import mmap
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from .config import PATCH_SAMPLES, WINDOW_SAMPLES
from .encoder import SHA, encode, encoder, weights
from .preprocess import Preprocessor
from .recording import digest, validate_selection


INDEX_VERSION = 6
WINDOWS_PER_BLOCK = 16
RECORDING_TOO_SHORT = "Recording too short"
NO_VALID_WAVEFORM = "No valid waveform"


def atomic(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            writer(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            os.unlink(tmp.name)
            raise
    os.replace(tmp.name, path)


def identity(record):
    return {
        "protocol": {
            **record.config.metadata(),
            "version": INDEX_VERSION,
            "weights": SHA,
            "unit": "uV",
        },
        "file": record.id,
        "leads": list(record.selected_leads),
    }


def directory(root, record):
    return Path(root) / "index" / digest(identity(record))


def _plan(record):
    jobs, unavailable = [], []
    for channel in record.selected_leads:
        signal = Preprocessor(record, channel)
        complete_window = signal.samples * signal.up >= WINDOW_SAMPLES * signal.down
        if not complete_window:
            unavailable.append([channel, 0, signal.samples, RECORDING_TOO_SHORT])
            continue
        length = signal.target_length()
        full_stop = length // WINDOW_SAMPLES * WINDOW_SAMPLES
        windows = [(start, start) for start in range(0, full_stop, WINDOW_SAMPLES)]
        if full_stop < length:
            # The last complete window adds only the previously uncovered tail.
            windows.append((length - WINDOW_SAMPLES, full_stop))
        for start in range(0, len(windows), WINDOWS_PER_BLOCK):
            jobs.append((signal, windows[start:start + WINDOWS_PER_BLOCK]))
    return jobs, unavailable


def _prepare_windows(signal, windows):
    first = signal.native_boundary(windows[0][0])
    stop = signal.native_boundary(windows[-1][0] + WINDOW_SAMPLES)
    filtered = signal.native(first, stop)
    raw = filtered if signal.notch is None else signal.native(first, stop, filtered=False)

    inputs, accepted, missing = [], [], []
    for start, keep in windows:
        end = start + WINDOW_SAMPLES
        left = signal.native_boundary(start) - first
        right = signal.native_boundary(end) - first
        native, filtered_window = raw[left:right], filtered[left:right]
        if (
            native.size > 1
            and np.isfinite(native).all()
            and np.isfinite(filtered_window).all()
            and np.ptp(native) > 0
        ):
            inputs.append(filtered_window)
            accepted.append((start, keep))
        else:
            missing.append([signal.native_boundary(keep), signal.native_boundary(end)])

    valid_windows, valid_positions = [], []
    for (start, keep), wave in zip(accepted, signal.resample_windows(inputs)):
        if np.isfinite(wave).all() and np.ptp(wave) > 0:
            valid_windows.append(wave)
            valid_positions.append((start, keep))
        else:
            missing.append([signal.native_boundary(keep), signal.native_boundary(start + WINDOW_SAMPLES)])
    return valid_windows, valid_positions, missing


def _token_coordinates(signal, positions):
    for i, (start, keep) in enumerate(positions):
        for k in range(WINDOW_SAMPLES // PATCH_SAMPLES):
            left = start + k * PATCH_SAMPLES
            a = signal.native_boundary(max(keep, left))
            b = signal.native_boundary(left + PATCH_SAMPLES)
            if a < b:
                yield (i, k), (signal.channel, a, b)


def _save_block(path, signal, positions, tokens, missing):
    vectors, coords = [], []
    for (i, k), coord in _token_coordinates(signal, positions):
        coords.append(coord)
        vectors.append(tokens[i][k])
    v = np.asarray(vectors, np.float32).reshape(-1, 512)
    norms = np.linalg.norm(v, axis=1).clip(1e-12)
    indices = np.asarray(coords, np.int64).reshape(-1, 3)
    atomic(
        path,
        lambda f: np.savez(
            f, vectors=v / norms[:, None], norms=norms, coords=indices, missing=missing
        ),
    )


def _layout(count):
    return {
        "vectors": (np.float32, (count, 512)),
        "norms": (np.float32, (count,)),
        "coords": (np.int64, (count, 3)),
    }


def _open_arrays(folder, meta):
    count = meta["vector_count"]
    if type(count) is not int or count < 0:
        raise ValueError("Invalid vector count.")
    arrays = {}
    for name, (dtype, shape) in _layout(count).items():
        array = np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if isinstance(array, np.lib.npyio.NpzFile):
            array.close()
            raise ValueError(f"Expected a single NPY array for {name}.")
        if array.shape != shape or array.dtype != dtype or not array.flags.c_contiguous:
            raise ValueError(f"Invalid {name} array.")
        arrays[name] = array

    offsets = meta["channel_offsets"]
    cursor = 0
    if len(offsets) != len(meta["leads"]):
        raise ValueError("Invalid channel count.")
    for lead in meta["leads"]:
        start, stop = offsets[str(lead)]
        if (
            type(start) is not int or type(stop) is not int
            or start != cursor or not start <= stop <= count
        ):
            raise ValueError("Invalid channel offsets.")
        if start < stop and (arrays["coords"][start, 0] != lead or arrays["coords"][stop - 1, 0] != lead):
            raise ValueError("Channel offsets do not match coordinates.")
        cursor = stop
    if cursor != count:
        raise ValueError("Incomplete channel offsets.")
    return arrays


class IndexReader:
    """Map a published index without copying its feature matrix."""

    def __init__(self, folder, record):
        ready = folder / "ready.json"
        if not ready.exists():
            raise ValueError("The index is still being prepared. Try again shortly.")
        spec = identity(record)
        try:
            meta = json.loads(ready.read_text())
            if not isinstance(meta, dict) or any(meta.get(k) != v for k, v in spec.items()):
                raise ValueError("Mismatched index identity.")
            if not all(isinstance(meta.get(k), list) for k in ("coverage", "unavailable")):
                raise ValueError("Missing coverage data.")
            arrays = _open_arrays(folder, meta)
        except (ValueError, KeyError, TypeError, IndexError, EOFError, FileNotFoundError) as exc:
            raise ValueError("Invalid index for the current file or configuration. Rebuild the index.") from exc
        self.key = digest(spec)
        self.metadata = meta
        self.channel_offsets = meta["channel_offsets"]
        self.coords = arrays["coords"]
        self.norms = arrays["norms"]
        self.vectors = arrays["vectors"]

    def channel_slice(self, channel):
        return slice(*self.channel_offsets[str(channel)])

    def overlap_slice(self, waveform):
        rows = self.channel_slice(waveform.channel)
        coords = self.coords[rows]
        # Half-open intervals: exclude patches touching only the endpoints.
        first = np.searchsorted(coords[:, 2], waveform.start, side="right")
        end = np.searchsorted(coords[:, 1], waveform.stop, side="left")
        return slice(rows.start + first, rows.start + end)


def _stage(staging, record, model, progress):
    jobs, unavailable = _plan(record)
    coverage = defaultdict(list)
    counts = defaultdict(int)
    for j, (signal, windows) in enumerate(jobs):
        path = staging / f"{j}.npz"
        if not path.exists():
            inputs, positions, missing = _prepare_windows(signal, windows)
            tokens = encode(model, inputs) if inputs else []
            _save_block(path, signal, positions, tokens, missing)
        with np.load(path) as block:
            channel = signal.channel
            unavailable.extend(
                [channel, int(a), int(b), NO_VALID_WAVEFORM] for a, b in block["missing"]
            )
            intervals = coverage[channel]
            coords = block["coords"]
            counts[channel] += len(coords)
            for a, b in coords[:, 1:]:
                if intervals and intervals[-1][1] == a:
                    intervals[-1][1] = int(b)
                else:
                    intervals.append([int(a), int(b)])
        progress(j + 1, len(jobs))

    offsets = {}
    cursor = 0
    for channel in record.selected_leads:
        offsets[str(channel)] = [cursor, cursor + counts[channel]]
        cursor += counts[channel]
    return len(jobs), {
        **identity(record),
        "vector_count": cursor,
        "channel_offsets": offsets,
        "unavailable": unavailable,
        "coverage": list(coverage.items()),
    }


def release_vector_pages(vectors, start, stop):
    """Drop completed pages from this process during large sequential scans.

    Linux keeps shared file pages in the filesystem cache. The advice only
    reduces our resident mapping and is optional for correctness.
    """
    if sys.platform != "linux" or not isinstance(vectors.base, mmap.mmap):
        return
    page = mmap.PAGESIZE
    first = (vectors.offset + start * vectors.strides[0]) // page * page
    end = (vectors.offset + stop * vectors.strides[0]) // page * page
    if end > first:
        try:
            vectors.base.madvise(mmap.MADV_DONTNEED, first, end - first)
        except OSError:
            pass


def _merge(staging, blocks, meta):
    arrays = {}
    for name, (dtype, shape) in _layout(meta["vector_count"]).items():
        path = staging / f"{name}.npy"
        arrays[name] = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
        # Reserve space before touching mapped pages to avoid SIGBUS on a full disk.
        if hasattr(os, "posix_fallocate"):
            with path.open("r+b") as stream:
                os.posix_fallocate(stream.fileno(), 0, path.stat().st_size)

    cursor = released = 0
    vectors = arrays["vectors"]
    for j in range(blocks):
        with np.load(staging / f"{j}.npz") as block:
            coords = block["coords"]
            end = cursor + len(coords)
            arrays["coords"][cursor:end] = coords
            arrays["norms"][cursor:end] = block["norms"]
            vectors[cursor:end] = block["vectors"]
            cursor = end
            if (cursor - released) * vectors.strides[0] >= 32 * 1024**2:
                release_vector_pages(vectors, released, cursor)
                released = cursor
    if cursor != meta["vector_count"]:
        raise ValueError("Staged vector count changed during merge.")
    for array in arrays.values():
        array.flush()


def build(root, record, progress=lambda done, total: None):
    validate_selection(record)
    folder = directory(root, record)
    folder.mkdir(parents=True, exist_ok=True)
    ready = folder / "ready.json"
    staging = folder / "staging"
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model = encoder(*weights())
        if ready.exists():
            try:
                IndexReader(folder, record)
            except ValueError:
                ready.unlink()
            else:
                if staging.exists():
                    shutil.rmtree(staging)
                return folder

        staging.mkdir(exist_ok=True)
        blocks, meta = _stage(staging, record, model, progress)
        _merge(staging, blocks, meta)
        for name in _open_arrays(staging, meta):
            os.replace(staging / f"{name}.npy", folder / f"{name}.npy")
        atomic(ready, lambda f: f.write(json.dumps(meta).encode()))
        shutil.rmtree(staging)
    return folder
