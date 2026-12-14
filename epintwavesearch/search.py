"""Find similar events within one indexed EDF file."""

import numpy as np
from scipy.signal import correlate, resample

from .index import IndexReader, identity, release_vector_pages
from .preprocess import Preprocessor
from .recording import digest
from .types import CandidateGroup, Evidence, RankedHits, Waveform


GROUP_TOLERANCE_SECONDS = 0.12
SIMILARITY_BATCH_SIZE = 16384
RERANK_POOL_SIZE = 500


def rank(folder, record, seed):
    """Rank tokens for [EDF lead ID, native start, native stop]."""
    seed = record.validate_waveform(*seed)
    index = IndexReader(folder, record)
    query = _query_vector(index, seed)
    coords = _similarity_rank(index, record, seed, query)
    return RankedHits(index.key, seed, coords)


def _query_vector(index, seed):
    rows = index.overlap_slice(seed)
    _, left, right = index.coords[rows].T
    overlap = np.minimum(seed.stop, right) - np.maximum(seed.start, left)
    total = np.zeros(512, np.float64)
    for start in range(rows.start, rows.stop, SIMILARITY_BATCH_SIZE):
        batch = slice(start, min(start + SIMILARITY_BATCH_SIZE, rows.stop))
        offset = start - rows.start
        weights = overlap[offset:offset + SIMILARITY_BATCH_SIZE] * index.norms[batch]
        total += (index.vectors[batch] * weights[:, None]).sum(axis=0)
    norm = np.linalg.norm(total)
    if overlap.sum() != seed.stop - seed.start or norm == 0:
        raise ValueError("The selection contains unindexed or invalid waveform data. Select a region covered by the index.")
    return (total / norm).astype("float32")


def _similarity_scores(index, record, seed, query):
    scores = np.empty(len(index.vectors), dtype=np.float32)
    for start in range(0, len(scores), SIMILARITY_BATCH_SIZE):
        batch = slice(start, start + SIMILARITY_BATCH_SIZE)
        # Match the original reduction order for nearly tied scores.
        scores[batch] = np.einsum("ij,j->i", index.vectors[batch], query)
        if batch.stop < len(scores):
            release_vector_pages(index.vectors, start, batch.stop)

    # Exclude the example's time interval on every lead, even at mixed rates.
    rate = record.rate(seed.channel)
    keep = np.empty(len(scores), dtype=bool)
    for lead in record.selected_leads:
        rows = index.channel_slice(lead)
        _, left, right = index.coords[rows].T
        hz = record.rate(lead)
        keep[rows] = (right / hz <= seed.start / rate) | (left / hz >= seed.stop / rate)
    valid = np.flatnonzero(keep)
    return valid, scores[valid]


def _similarity_rank(index, record, seed, query):
    valid, scores = _similarity_scores(index, record, seed, query)
    order = np.argsort(-scores, kind="stable")
    return index.coords[valid[order]]


def _amplitude_similarity(a, b):
    """Symmetric agreement for two nonnegative amplitudes, at least one nonzero."""
    return 2 * a * b / (a * a + b * b)


def _align_scored(signal, left, right, template, rate, seed=None, *, amplitude_aware=False):
    """Locate by ZNCC, optionally weighting the returned score by amplitude agreement."""
    hz = signal.record.rate(signal.channel)
    length = round(len(template) * hz / rate)
    if length < 2 or length > signal.samples:
        return None
    pattern = resample(template, length) if length != len(template) else template
    centered = pattern - pattern.mean()
    norm = np.linalg.norm(centered)
    if not np.isfinite(norm) or norm <= 1e-12:
        return None

    # The hit may describe the middle or end of the example.
    start = max(0, left - length + 1)
    data = signal.native(start, min(signal.samples, right + length - 1))
    if not np.isfinite(data).all():
        return None
    data = data - data.mean()
    sums = np.r_[0., np.cumsum(data)]
    squares = np.r_[0., np.cumsum(data * data)]
    variance = squares[length:] - squares[:-length] - (sums[length:] - sums[:-length]) ** 2 / length
    # Avoid dividing by cancellation noise on locally flat segments.
    valid = variance > max(1e-24, 32 * np.finfo(float).eps * squares[-1])
    if seed is not None:
        # Exclude overlapping starts before argmax, keeping legal alternatives.
        starts = start + np.arange(len(variance))
        valid &= ((starts + length) / hz <= seed.start / rate) | (starts / hz >= seed.stop / rate)
    if not valid.any():
        return None
    scores = np.full(len(variance), -np.inf)
    numerator = correlate(data, centered, mode="valid")
    scores[valid] = numerator[valid] / (norm * np.sqrt(variance[valid]))
    best = int(np.argmax(scores))
    position = start + best
    score = np.clip(scores[best], -1, 1)
    if amplitude_aware:
        # Both segments have the same length, so the sqrt(length) factors
        # in their centered norms cancel in the standard deviation ratio.
        score *= _amplitude_similarity(norm, np.sqrt(variance[best]))
        score *= _amplitude_similarity(np.ptp(pattern), np.ptp(data[best:best + length]))
    return position, position + length, float(score)


def _align(signal, left, right, template, rate):
    hit = _align_scored(signal, left, right, template, rate)
    if hit is None:
        raise ValueError("No valid waveform for alignment.")
    return hit[:2]


def align(record, channel, left, right, template, rate):
    signal = Preprocessor(record, channel)
    return _align(signal, left, right, template, rate)


def candidates(record, seed, ranking, limit):
    seed = record.validate_waveform(*seed)
    if ranking.index_key != digest(identity(record)) or ranking.seed != seed:
        raise ValueError("The candidate ranking does not match the current file, configuration, or selection. Run the search again.")
    if limit <= 0:
        return []

    groups = _group_events(record, seed, ranking.coords, limit)
    return [group.as_dict() for group in groups]


def _rerank_batch(record, seed, template, signals, rows):
    rate = record.rate(seed.channel)
    hits = []
    for row in rows:
        patch = Waveform(*map(int, row))
        lead, left, right = patch
        if lead not in signals:
            signals[lead] = Preprocessor(record, lead)
        hit = _align_scored(
            signals[lead], left, right, template, rate, seed, amplitude_aware=True
        )
        if hit is not None:
            start, stop, score = hit
            hits.append((score, Evidence(Waveform(lead, start, stop), patch)))
    # Stable ties retain EpiNT rank.
    hits.sort(key=lambda hit: hit[0], reverse=True)
    return hits


def _group_events(record, seed, coords, limit):
    signal = Preprocessor(record, seed.channel)
    template = signal.native(seed.start, seed.stop)
    if len(template) < 2 or not np.isfinite(template).all() or np.ptp(template) <= 1e-12:
        raise ValueError("Select at least two samples with varying waveform values.")
    signals = {seed.channel: signal}
    groups = []
    for offset in range(0, len(coords), RERANK_POOL_SIZE):
        rows = coords[offset:offset + RERANK_POOL_SIZE]
        # Finish each pool before publishing its events. Later pools must
        # neither reorder saved events nor add evidence to them.
        frozen = len(groups)
        for _, evidence in _rerank_batch(record, seed, template, signals, rows):
            lead, start, stop = evidence.waveform
            hz = record.rate(lead)
            time = start / hz
            tolerance = min(GROUP_TOLERANCE_SECONDS, (stop - start) / hz / 2)
            index = next((i for i, g in enumerate(groups) if abs(g.time - time) <= tolerance), None)
            if index is None:
                index = len(groups)
                groups.append(CandidateGroup(digest([seed, lead, start, stop]), time))
            if index >= frozen:
                groups[index].evidence.setdefault(lead, evidence)
        if len(groups) >= limit:
            break
    return groups[:limit]
