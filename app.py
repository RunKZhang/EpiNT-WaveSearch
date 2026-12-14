"""Local Streamlit interface for waveform search and event review."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import threading
import sqlite3

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from epintwavesearch.config import RetrievalConfig
from epintwavesearch.index import build, directory
from epintwavesearch.preprocess import read_waveform
from epintwavesearch.recording import open_exam, validate_selection
from epintwavesearch.review import EXCLUDED, SAME_MORPHOLOGY, Review
from epintwavesearch.search import rank, candidates

ROOT = Path(os.environ.get("EPINT_STORE", Path(__file__).parent / "var"))
st.set_page_config(page_title="EpiNTWaveSearch", layout="wide")
BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
NOTCH_OPTIONS = {"off": None, "50Hz": 50.0, "60Hz": 60.0}
state = st.session_state


@st.cache_resource
def workers():
    return ThreadPoolExecutor(max_workers=1), {}, threading.Lock()


def background(folder, record):
    pool, jobs, lock = workers()
    with lock:
        existing = jobs.get(folder)
        if (
            existing
            and existing["future"].done()
            and (existing["future"].exception() or not (folder / "ready.json").exists())
        ):
            jobs.pop(folder)
        if folder not in jobs:
            job = {"progress": (0, 0)}

            def update(done, total):
                job["progress"] = done, total

            job["future"] = pool.submit(build, ROOT, record, update)
            jobs[folder] = job
        return jobs[folder]


def jump(row):
    channel, start, stop = row[:3]
    position = (start + stop) / 2 / record.rate(channel)
    state.position = max(0.0, min(record.duration - 12, position - 6))
    state.highlight = row[:3]
    state.jump_id = state.get("jump_id", 0) + 1


def choose(index):
    state.selected = index


def select_interval(box, record, lo, hi):
    channel, left, right = box
    hz = record.rate(channel)
    start = max(round(lo * hz), int(np.floor(left * hz)))
    stop = min(record.sample_count(channel), round(hi * hz), int(np.ceil(right * hz)))
    if start >= stop:
        raise ValueError("Drag across at least one sample on a single channel.")
    return [channel, start, stop]


def label(row):
    channel, start, stop = row[:3]
    hz = record.rate(channel)
    return f"{record.channel_name(channel)} · {start/hz:.3f} s – {stop/hz:.3f} s"


def snippet(row, pad):
    channel, start, stop = row[:3]
    hz = record.rate(channel)
    left = max(0, start - round(pad * hz))
    right = min(record.sample_count(channel), stop + round(pad * hz))
    wave = read_waveform(record, channel, left, right, filtered=ready)
    return (np.arange(left, right) - start) / hz, wave


def compare(seed, row):
    traces = [snippet(v, 1) for v in (seed, row)]
    low = min(y.min() for _, y in traces)
    high = max(y.max() for _, y in traces)
    widths = [(b - a) / record.rate(c) for c, a, b in (seed, row)]
    for (x, y), heading, width, item in zip(
        traces, ("Example", "Match"), widths, (seed, row)
    ):
        panel = go.Figure(
            go.Scatter(x=x, y=y, mode="lines", line=dict(width=1.2, color="#187984"))
        )
        panel.add_vrect(x0=0, x1=width, opacity=0.13, fillcolor="#187984", line_width=0)
        panel.update_layout(
            height=116,
            margin=dict(l=44, r=8, t=26, b=22),
            title=dict(text=heading + " · " + label(item), font_size=12, x=0),
            xaxis=dict(range=[-1, max(widths) + 1], fixedrange=True, ticksuffix="s"),
            yaxis=dict(
                range=[low - 1, high + 1], fixedrange=True, title="µV", nticks=3
            ),
            font_size=10,
        )
        st.plotly_chart(
            panel, key="compare-" + heading, config={"displayModeBar": False}
        )


def search(seed, limit, existing=None):
    key = (folder.name, tuple(seed))
    if state.get("rank_key") != key:
        state.ranking = rank(folder, record, seed)
        state.rank_key = key
    groups = candidates(record, seed, state.ranking, limit)
    q = review.save_page(exam, seed, folder.name, groups, existing=existing)
    state.exhausted = len(groups) < limit
    if existing is None:
        state.displayed_query = q
        state.selected = 0
        state.only = False
        state.saved = "✓ Saved"


def load_file(path):
    state.record = open_exam(path)
    for key in (
        "position",
        "draft",
        "highlight",
        "selected",
        "exhausted",
        "job",
        "saved",
        "ranking",
        "rank_key",
        "frame",
        "only",
        "jump_id",
        "displayed_query",
    ):
        state.pop(key, None)


@st.dialog("Select an EDF file")
def files():
    path = state.browser
    with st.container(horizontal=True):
        if st.button("Back", disabled=path == path.parent):
            state.browser = path.parent
            st.rerun(scope="fragment")
        if st.button("Back to default data directory"):
            state.browser = DATA
            st.rerun(scope="fragment")
    st.caption(str(path))
    try:
        with st.container(height=300):
            for entry in sorted(
                path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
            ):
                if entry.name.startswith("."):
                    continue
                if entry.is_dir():
                    if st.button("▸ " + entry.name, key=str(entry), width="stretch"):
                        state.browser = entry
                        st.rerun(scope="fragment")
                elif entry.suffix.lower() == ".edf":
                    if st.button(entry.name, key=str(entry), width="stretch"):
                        load_file(entry)
                        st.rerun()
    except (OSError, ValueError) as exc:
        st.error(str(exc))
    with st.form("local"):
        custom = st.text_input("Local EDF file path")
        if st.form_submit_button("Open") and custom:
            try:
                load_file(Path(custom).expanduser())
                st.rerun()
            except (OSError, ValueError) as exc:
                st.error(str(exc))


@st.dialog("Analysis settings", width="large")
def settings():
    modality = st.radio(
        "Modality",
        ["scalp", "ieeg"],
        index=int(record.config.modality == "ieeg"),
        format_func=lambda m: "Scalp EEG" if m == "scalp" else "iEEG",
        horizontal=True,
    )
    notch = st.radio(
        "Notch filter",
        list(NOTCH_OPTIONS),
        index=list(NOTCH_OPTIONS).index(notch_label),
        horizontal=True,
    )
    defaults = (
        record.selected_leads
        if modality == record.config.modality
        else open_exam(record.path, RetrievalConfig(modality)).selected_leads
    )
    with st.container(horizontal=True):
        st.write("Channels to index")
        all_on = st.button("Select all")
        clear = st.button("Clear all")
        reset = st.button("Use modality defaults")
    if reset:
        defaults = open_exam(record.path, RetrievalConfig(modality)).selected_leads
    leads = []
    with st.container(height=230):
        cols = st.columns(4)
        for i, c in enumerate(record.channels):
            key = f"lead-{record.id}-{modality}-{c}"
            if all_on or clear or reset:
                state[key] = all_on or (reset and c in defaults)
            if cols[i % 4].checkbox(
                f"{record.channel_name(c)} [{c}]",
                value=c in defaults if key not in state else False,
                key=key,
            ):
                leads.append(c)
    st.caption(
        f"{len(leads)} of {len(record.channels)} channels selected · EDF channel numbers in brackets"
    )
    if st.button("Preprocess and build index", type="primary"):
        try:
            configured = open_exam(
                record.path, RetrievalConfig(modality, NOTCH_OPTIONS[notch]), leads
            )
            validate_selection(configured)
            target = directory(ROOT, configured)
            state.job = background(target, configured)
            if target != folder:
                for key in (
                    "selected",
                    "exhausted",
                    "only",
                    "saved",
                    "frame",
                    "displayed_query",
                ):
                    state.pop(key, None)
            state.record = configured
            st.rerun()
        except (ValueError, OSError) as exc:
            st.error(str(exc))


def restore_search(seed):
    """Restore the view before Streamlit creates the position and filter widgets."""
    state.draft = seed
    jump(seed)
    state.selected = 0
    state.only = False
    state.pop("saved", None)
    state.pop("exhausted", None)
    if state.get("rank_key") != (folder.name, tuple(seed)):
        state.pop("rank_key", None)
        state.pop("ranking", None)


@st.dialog("Search history", width="large")
def search_history():
    try:
        history = review.history(exam)
        groups = {}
        for item in reversed(history):
            groups.setdefault(item["collection_id"], []).append(item)
        st.text(record.path.name)
        st.caption(
            f"{analysis_summary} · Collections: {len(groups)} · Searches: {len(history)}"
        )
        if not history:
            st.info("No search history for this exam.")
        else:
            with st.container(height=410):
                for cid, searches in groups.items():
                    count = len(review.collection_members(cid))
                    st.markdown(f"**Collection {cid[:8]}** · Unique waveforms: {count}")
                    widths = [1, 2, 2.5, 1, 1.2, 1.3]
                    headings = ("Search", "Channel", "Time (s)", "Events", "Selected")
                    for col, title in zip(st.columns(widths), headings):
                        col.caption(title)
                    for item in searches:
                        q = item["query_id"]
                        channel, start, stop = item["seed"]
                        rate = record.rate(channel)
                        cols = st.columns(widths, vertical_alignment="center")
                        cols[0].text(f"#{item['number']:02d}")
                        cols[1].text(f"{record.channel_name(channel)} [{channel}]")
                        cols[2].text(f"{start/rate:.3f}–{stop/rate:.3f}")
                        cols[3].text(str(item["event_count"]))
                        cols[4].text(str(item["selected_count"]))
                        if current and q == current[0]:
                            cols[5].caption("Current")
                        elif cols[5].button("Open", key=f"open-{q}"):
                            review.activate(exam, q)
                            st.rerun()
    except (ValueError, sqlite3.Error) as exc:
        st.error(f"Could not open search history. {exc}")
    if st.button("Close"):
        st.rerun()


@st.dialog("Manage collections")
def collections():
    ids = review.collections(exam)
    active = review.details(current[0])[0] if current else None
    members = {cid: set(map(tuple, review.collection_members(cid))) for cid in ids}

    def name(cid):
        return f"Collection {cid[:8]} · Waveforms: {len(members[cid])}" + (
            " (current)" if cid == active else ""
        )

    st.caption(record.path.name + " · Collections for this exam only")
    if len(ids) < 2:
        st.info(
            "You need at least two collections to merge. Each new search creates a collection."
        )
        if ids:
            st.write(name(ids[0]))
        return
    source = st.selectbox("Source collection", ids[::-1], format_func=name)
    target = st.selectbox(
        "Merge into", [cid for cid in ids if cid != source], format_func=name
    )
    st.write(f"Unique waveforms after merging: {len(members[source]|members[target])}")
    st.warning(
        f"Keep {target[:8]} and remove {source[:8]}. All searches and selections will be preserved. You cannot undo this merge."
    )
    if st.button("Confirm merge", type="primary"):
        try:
            review.merge_collections(target, source)
            state.pop("search_identity", None)
            state.saved = "✓ Collections merged"
            st.rerun()
        except (sqlite3.Error, ValueError) as exc:
            st.error(str(exc))


viewer = st.components.v2.component(
    "epint_waveforms", js=(BASE / "waveform.js").read_text()
)


def wave_data(lo, hi):
    key = (folder, lo, hi, ready)
    if state.get("frame", {}).get("key") != key:
        rows = []
        for c in record.channels:
            hz = record.rate(c)
            a, b = round(lo * hz), min(record.sample_count(c), round(hi * hz))
            wave = (
                read_waveform(record, c, a, b, filtered=ready) if a < b else np.empty(0)
            )
            # Keep extrema in each display bin, including narrow spikes.
            step = max(1, len(wave) // 2000)
            values = wave
            if step > 1:
                grid = wave[: len(wave) // step * step].reshape(-1, step)
                base = np.arange(len(grid)) * step
                idx = np.sort(
                    np.r_[
                        base + grid.argmin(1),
                        base + grid.argmax(1),
                        np.arange(grid.size, len(wave)),
                    ]
                )
                values = wave[idx]
            rows.append(
                dict(
                    id=c,
                    name=record.channel_name(c),
                    values=values.tolist(),
                    x=((a + idx) / hz - lo).tolist() if step > 1 else None,
                    hz=hz,
                    start=a / hz - lo,
                )
            )
        state.frame = dict(key=key, rows=rows)
    mark = state.get("highlight")
    if mark:
        c, a, b = mark
        mark = [c, a / record.rate(c), b / record.rate(c)]
    return dict(
        rows=state.frame["rows"], lo=lo, hi=hi, mark=mark, jump=state.get("jump_id", 0)
    )


def box_changed():
    box = state[viewer_key]["box"]
    if box:
        try:
            state.draft = state.highlight = select_interval(box, record, lo, hi)
        except ValueError as exc:
            st.warning(str(exc))


def shift(delta):
    state.position = min(
        max(0.0, record.duration - 12), max(0.0, state.position + delta)
    )


def queue_save(eid, accepted):
    state.setdefault("pending", {})[eid] = accepted


def save_pending():
    notice = st.empty()
    errors = []
    for eid, accepted in list(state.get("pending", {}).items()):
        notice.caption("Saving…")
        try:
            review.judge(eid, SAME_MORPHOLOGY if accepted else EXCLUDED)
            state.saved = "✓ Saved"
        except (sqlite3.Error, ValueError, OSError) as exc:
            errors.append(str(exc))
        state.pending.pop(eid)
        notice.empty()
    if errors:
        state.saved = (
            "Save failed. Your previous selections have been restored. Please try again. "
            + " ".join(errors)
        )


st.html(
    """<style>
[data-testid="stHeader"]{display:none}
[data-testid="stMainBlockContainer"]{padding:1rem 2rem;max-width:none}
[data-testid="stVerticalBlock"]{gap:.45rem}
[data-testid="stButton"] button{min-height:2rem;padding:.2rem .65rem}
.st-key-results [data-testid="stCheckbox"]{min-height:2rem}
.st-key-results [data-testid="stHorizontalBlock"]{align-items:center}
.st-key-results [data-testid="stVerticalBlock"]{gap:.28rem}
.st-key-results [data-testid="stButton"] button p{font-size:.85rem}
.st-key-results [data-testid="stPlotlyChart"]{margin:0}
.st-key-eventlist{height:clamp(145px,calc(100vh - 575px),450px)!important}
</style>"""
)
if "record" not in state:
    try:
        load_file(DATA / "synthetic/scalp_demo.edf")
    except (ValueError, OSError) as exc:
        st.warning(str(exc))
        if st.button("Open EDF"):
            state.browser = DATA
            files()
        st.stop()
record = state.record
notch_label = next(
    (name for name, hz in NOTCH_OPTIONS.items() if hz == record.config.notch_hz), "off"
)
folder = directory(ROOT, record)
job = state.get("job")
ready = bool(job and job["future"].done() and job["future"].exception() is None)
# Reuse the exam within this session. Opening it again would require a
# separate database write before we could report a failed judgement.
if state.get("review_folder") != folder:
    review = Review(ROOT / "review.sqlite")
    review.open(record)
    state.review = review
    state.review_folder = folder
review = state.review
exam = review.exam
save_pending()
current = review.current(exam)
events = current[3] if current else []
analysis_summary = (
    f"{'iEEG' if record.config.modality == 'ieeg' else 'Scalp EEG'} · "
    f"{len(record.selected_leads)}/{len(record.channels)} channels · Notch {notch_label}"
)
if current:
    active_id, active_seed = current[:2]
    if state.get("displayed_query") != active_id:
        restore_search(active_seed)
        state.displayed_query = active_id
    # Counts change on every selection. Cache only the stable display identity.
    if state.get("search_identity", {}).get("query_id") != active_id:
        summary = next(
            item for item in review.history(exam) if item["query_id"] == active_id
        )
        state.search_identity = {
            k: summary[k] for k in ("query_id", "number", "collection_id")
        }

with st.container(horizontal=True, vertical_alignment="center"):
    st.markdown("**EpiNTWaveSearch**")
    if st.button("Open EDF"):
        state.browser = DATA
        files()
    st.text(
        record.path.name
        if len(record.path.name) <= 36
        else record.path.name[:16] + "…" + record.path.name[-17:]
    )
    if st.button("Analysis settings"):
        settings()
    st.caption(analysis_summary)
    with st.popover("Index ready" if ready else "Index details"):
        st.text(str(record.path))
        st.caption(f"{record.date or ''} · 0–{record.duration:.2f} s")
        if ready:
            metadata = json.loads((folder / "ready.json").read_text())
            for channel, start, stop, reason in metadata["unavailable"]:
                st.caption(
                    f"{record.channel_name(channel)} · {start}–{stop} · {reason}"
                )
        else:
            st.caption("Build the index in Analysis settings.")
    if st.button("Search history"):
        search_history()
    if st.button("Manage collections"):
        collections()

if not record.selected_leads:
    st.info(
        "No channels match this modality. Open Analysis settings to change the modality or select channels manually. For intracranial EEG, choose iEEG."
    )

if job and not ready:

    @st.fragment(run_every=1)
    def progress():
        if job["future"].done():
            error = job["future"].exception()
            if error:
                st.error(f"Could not build the index: {error}")
            else:
                st.rerun()
        else:
            done, total = job["progress"]
            st.progress(
                done / max(1, total),
                text=f"Building index ({done}/{total} blocks). You can continue browsing the recording.",
            )

    progress()
else:
    st.empty()


def results():
    if not current:
        st.markdown("**Candidates**")
        st.info(
            ("Build the index in Analysis settings. " if not ready else "")
            + "Drag across a single channel to select an example, then click Find similar waveforms."
        )
        return
    q, seed, cache, _ = current
    accepted = [
        i for i, (_, status, _) in enumerate(events) if status == SAME_MORPHOLOGY
    ]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"**Candidates** {len(events)}")
        st.button("Back to example", on_click=jump, args=(seed,))
        if state.get("saved", "").startswith("✓"):
            st.caption(state.saved)
    identity = state.search_identity
    st.caption(
        f"Search #{identity['number']:02d} · Collection {identity['collection_id'][:8]}"
    )
    if cache != folder.name:
        st.caption(
            "This search used a different index. Start a new search to load more results."
        )
    elif not ready and events:
        st.caption("Build the index in Analysis settings to load more results.")
    if state.get("saved", "").startswith("Save failed"):
        st.error(state.saved)
    with st.container(horizontal=True, vertical_alignment="center"):
        only = st.toggle("Selected only", key="only")
        st.caption(
            f"Events: {len(accepted)} · Waveforms: {sum(len(events[i][2]) for i in accepted)}"
        )
    visible = accepted if only else list(range(len(events)))
    idx = state.get("selected", 0)
    if idx >= len(events):
        idx = 0
    with st.container(height=210, key="eventlist"):
        if not visible:
            st.caption(
                "No events selected. Turn off the filter to see all candidates."
                if only
                else "No other candidates found. Try a different example."
            )
        for i in visible:
            eid, status, rows = events[i]
            yes = status == SAME_MORPHOLOGY
            c, a, _ = rows[0]
            check, button = st.columns([1, 8], gap="small")
            key = f"accept-{eid}"
            # Always render the committed state, including after a failed write.
            state[key] = yes
            check.checkbox(
                f"Select event {i+1}",
                key=key,
                label_visibility="collapsed",
                on_change=queue_save,
                args=(eid, not yes),
            )
            button.button(
                f"{i+1} · {a/record.rate(c):.3f} s · {record.channel_name(c)} · {len(rows)} ch",
                type="primary" if idx == i else "secondary",
                key=eid,
                width="stretch",
                on_click=choose,
                args=(i,),
            )
        if (
            not only
            and ready
            and cache == folder.name
            and events
            and not state.get("exhausted")
        ):
            if st.button("Load more (+5)", width="stretch"):
                try:
                    search(seed, review.loaded(q) + 5, q)
                    st.rerun()
                except (ValueError, sqlite3.Error, OSError) as exc:
                    st.error(str(exc))
    if not events:
        return
    eid, status, rows = events[idx]
    st.caption(f"Preview #{idx+1} · Same scale · Channels included: {len(rows)}")
    channel, loc = st.columns([3, 1], vertical_alignment="center")
    row = channel.selectbox(
        "Matching channel",
        rows,
        format_func=lambda r: f"{label(r)} [{r[0]}]",
        key=f"member-{eid}",
        label_visibility="collapsed",
    )
    loc.button("Locate", on_click=jump, args=(row,))
    compare(seed, row)
    prev = next((i for i in reversed(visible) if i < idx), None)
    following = next((i for i in visible if i > idx), None)
    left, center, right = st.columns([1, 2.5, 1], gap="small")
    left.button(
        "Prev", disabled=prev is None, on_click=choose, args=(prev,), width="stretch"
    )
    yes = status == SAME_MORPHOLOGY
    center.button(
        "Remove" if yes else "Add to collection",
        type="secondary" if yes else "primary",
        on_click=queue_save,
        args=(eid, not yes),
        key="toggle-" + eid,
        width="stretch",
    )
    right.button(
        "Next",
        disabled=following is None,
        on_click=choose,
        args=(following,),
        width="stretch",
    )


left, right = st.columns([2.6, 1], gap="medium")
with left:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("**Recording**")
        st.button("‹", on_click=shift, args=(-12,), help="Previous window")
        lo = st.number_input(
            "Start time (s)",
            min_value=0.0,
            max_value=max(0.0, record.duration - 12),
            step=1.0,
            key="position",
            label_visibility="collapsed",
            width=150,
        )
        hi = min(record.duration, lo + 12)
        st.button("›", on_click=shift, args=(12,), help="Next window")
        st.caption(
            f"to {hi:.2f} s · " + ("Preprocessed waveform" if ready else "Raw waveform")
        )
    viewer_key = "viewer-" + record.id
    viewer(data=wave_data(lo, hi), key=viewer_key, on_box_change=box_changed)
    draft = state.get("draft")
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(
            "Selection · " + label(draft)
            if draft
            else "Drag across one channel to select an example."
        )
        if draft and draft[0] not in record.selected_leads:
            st.caption("This channel is not selected for indexing.")
        if st.button(
            "Find similar waveforms",
            type="primary",
            disabled=not (draft and ready and draft[0] in record.selected_leads),
        ):
            try:
                search(draft, 5)
                st.rerun()
            except (ValueError, OSError, sqlite3.Error) as exc:
                st.error(str(exc))
with right, st.container(key="results"):
    results()
