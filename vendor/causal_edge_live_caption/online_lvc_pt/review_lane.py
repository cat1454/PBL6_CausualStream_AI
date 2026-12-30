"""Parallel review lane for live streaming: re-analyses a recent window with R4 + C2 using lookahead.

The live lane stays strictly causal and emits reference captions immediately. On a worker thread,
`review_window` operates exclusively on an immutable `ReviewSnapshot` (taken cheaply on the live thread
via `take_review_snapshot`) plus the pipeline's R4 and C2 models, returning the official per-person
action rows and 15 s window summaries. Exceptions are never swallowed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from online_lvc_pt.c2_event_captioner import (
    audit_caption_faithfulness,
    render_event_caption_template,
)
from online_lvc_pt.live_pipeline import (
    LivePerPersonPipeline,
    LiveStreamState,
    _TrackHistory,
)
from online_lvc_pt.r4_state_model import EventTableRow
from online_lvc_pt.scene_summary import (
    MIN_TICKS,
    PersonTrack,
    _inside,
    _people_sentences,
    _scene_sentence,
    clean_place,
    describe_person,
)

DEFAULT_CONTEXT_SEC = 60.0
MERGE_TOUCH_GAP_SEC = 0.01
REVIEW_SUBWINDOW_SEC = 15.0
WINDOW_EPS_SEC = 1e-6
ROUND_SEC_DIGITS = 2
ROUND_CONF_DIGITS = 4
PEAK_TIME_DIGITS = 3
MAX_CONFIRMED_SUMMARY_PERSONS = 4
UNKNOWN_ACTION = "unknown"
UNCLEAR_CAPTION_PHRASE = "activity unclear"
UNCONFIRMED_INTRO = "Seen live, not confirmed by the review: "
BRIEF_SIGHTING_CLAUSE = "someone was seen only briefly."


@dataclass(frozen=True)
class ReviewSnapshot:
    """Thread-safe shallow copy of track histories cut to `[start_sec - context_sec, end_sec + lookahead_sec]`."""

    start_sec: float
    end_sec: float
    lookahead_sec: float
    context_sec: float
    histories: dict[int, _TrackHistory]
    place: str = ""
    objects: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _ReviewedAction:
    row: EventTableRow
    caption: str
    faithful: bool
    live_action: str
    changed: bool
    ticks_sec: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "row": self.row.to_dict(),
            "caption": self.caption,
            "faithful": self.faithful,
            "live_action": self.live_action,
            "changed": self.changed,
            "ticks_sec": self.ticks_sec,
        }


def _slice_track_history(hist: _TrackHistory, lo_sec: float, hi_sec: float) -> _TrackHistory | None:
    """Return a shallow-copied `_TrackHistory` restricted to ticks inside `[lo_sec, hi_sec]`."""
    n = min(
        len(hist.timestamps),
        len(hist.r1_probs),
        len(hist.r2_probs),
        len(hist.r3_probs),
        len(hist.det_valid),
    )
    idxs = [i for i in range(n) if lo_sec <= hist.timestamps[i] <= hi_sec]
    if not idxs:
        return None
    has_zones = len(hist.zones) >= n
    raw_c1 = getattr(hist, "c1_history", None) or []
    c1_copied = [
        dict(entry)
        for entry in raw_c1
        if lo_sec <= float(entry["t_sec"]) <= hi_sec
    ]
    return _TrackHistory(
        track_id=int(hist.track_id),
        timestamps=[float(hist.timestamps[i]) for i in idxs],
        r1_probs=[hist.r1_probs[i] for i in idxs],
        r2_probs=[hist.r2_probs[i] for i in idxs],
        r3_probs=[hist.r3_probs[i] for i in idxs],
        det_valid=[float(hist.det_valid[i]) for i in idxs],
        zones=[hist.zones[i] for i in idxs] if has_zones else [],
        clothing_votes=Counter(hist.clothing_votes),
        c1_history=c1_copied,
    )


def _snapshot_objects(state: Any, end_sec: float) -> dict[str, int]:
    """Compute steady object counts seen up to `end_sec`, matching `LivePerPersonPipeline.scene_summary`."""
    raw_seen = getattr(state, "object_seen", None) or {}
    objects: dict[str, int] = {}
    for label, seen in raw_seen.items():
        ns = [int(n) for t, n in seen if float(t) <= end_sec]
        if ns:
            objects[str(label)] = ns[-1]
    return objects


def take_review_snapshot(
    state: LiveStreamState,
    start_sec: float,
    end_sec: float,
    lookahead_sec: float,
    context_sec: float = DEFAULT_CONTEXT_SEC,
) -> ReviewSnapshot:
    """Capture a cheap, live-thread-safe snapshot of track histories for `[start_sec, end_sec)` review."""
    s = float(start_sec)
    e = float(end_sec)
    look = float(lookahead_sec)
    ctx = float(context_sec)
    lo_sec = s - ctx
    hi_sec = e + look
    copied: dict[int, _TrackHistory] = {}
    for tid in sorted(state.histories):
        sliced = _slice_track_history(state.histories[tid], lo_sec, hi_sec)
        if sliced is not None:
            copied[tid] = sliced
    return ReviewSnapshot(
        start_sec=s,
        end_sec=e,
        lookahead_sec=look,
        context_sec=ctx,
        histories=copied,
        place=str(getattr(state, "place", "") or ""),
        objects=_snapshot_objects(state, e),
    )


def _merge_group(group: list[EventTableRow]) -> EventTableRow:
    if len(group) == 1:
        return group[0]
    total_ticks = sum(r.n_ticks for r in group)
    denom = float(max(1, total_ticks))
    action_conf = sum(r.action_conf * r.n_ticks for r in group) / denom
    object_conf = sum(r.object_conf * r.n_ticks for r in group) / denom
    carry_union = list(dict.fromkeys(item for r in group for item in r.carry_items))
    zone_weights: Counter[str] = Counter()
    for r in group:
        zone_weights[r.zone] += max(1, r.n_ticks)
    best_zone = zone_weights.most_common(1)[0][0]
    return EventTableRow(
        track_id=group[0].track_id,
        start_sec=group[0].start_sec,
        end_sec=group[-1].end_sec,
        action=group[0].action,
        action_conf=round(action_conf, ROUND_CONF_DIGITS),
        object_interaction=group[0].object_interaction,
        object_conf=round(object_conf, ROUND_CONF_DIGITS),
        clothing=group[0].clothing,
        carry_items=carry_union,
        zone=best_zone,
        n_ticks=total_ticks,
    )


def _merge_touching_rows(rows: list[EventTableRow]) -> list[EventTableRow]:
    """Merge consecutive same-person rows with matching action & object whose gap is < 0.01 s."""
    if len(rows) <= 1:
        return list(rows)
    ordered = sorted(rows, key=lambda r: (r.start_sec, r.end_sec))
    merged: list[EventTableRow] = []
    group: list[EventTableRow] = [ordered[0]]
    for row in ordered[1:]:
        prev = group[-1]
        touches = abs(row.start_sec - prev.end_sec) < MERGE_TOUCH_GAP_SEC
        same_label = row.action == prev.action and row.object_interaction == prev.object_interaction
        if touches and same_label:
            group.append(row)
        else:
            merged.append(_merge_group(group))
            group = [row]
    merged.append(_merge_group(group))
    return merged


def _ticks_in_clipped_row(
    timestamps: list[float],
    row: EventTableRow,
    win_start: float,
    win_end: float,
) -> list[int]:
    """Return indices of ticks falling in `[win_start, win_end)` and inside `[row.start_sec, row.end_sec)`."""
    return [
        i
        for i, ts in enumerate(timestamps)
        if win_start <= ts < win_end and row.start_sec <= round(ts, ROUND_SEC_DIGITS) < row.end_sec
    ]


def _dominant_live_action(
    hist: _TrackHistory,
    tick_indices: list[int],
    action_names: list[str],
    unknown_thresh: float,
) -> str:
    """Return the most frequent live R1 label across `tick_indices`; ties go to the latest tick."""
    if not tick_indices:
        return UNKNOWN_ACTION
    counts: Counter[str] = Counter()
    last_pos: dict[str, int] = {}
    for pos, idx in enumerate(tick_indices):
        p1 = hist.r1_probs[idx]
        best_i = int(np.argmax(p1))
        conf = float(p1[best_i])
        lbl = action_names[best_i] if conf >= unknown_thresh else UNKNOWN_ACTION
        counts[lbl] += 1
        last_pos[lbl] = pos
    return max(counts, key=lambda lbl: (counts[lbl], last_pos[lbl]))


def _clip_and_caption_track(
    pipe: LivePerPersonPipeline,
    hist: _TrackHistory,
    merged_rows: list[EventTableRow],
    start_sec: float,
    end_sec: float,
) -> list[_ReviewedAction]:
    """Clip merged rows to `[start_sec, end_sec)`, drop empty rows, compute live_action, and caption with C2."""
    out: list[_ReviewedAction] = []
    for row in merged_rows:
        clip_start = max(row.start_sec, start_sec)
        clip_end = min(row.end_sec, end_sec)
        if clip_end <= clip_start:
            continue
        tick_idxs = _ticks_in_clipped_row(hist.timestamps, row, start_sec, end_sec)
        if not tick_idxs:
            continue
        clipped = EventTableRow(
            track_id=row.track_id,
            start_sec=round(clip_start, ROUND_SEC_DIGITS),
            end_sec=round(clip_end, ROUND_SEC_DIGITS),
            action=row.action,
            action_conf=row.action_conf,
            object_interaction=row.object_interaction,
            object_conf=row.object_conf,
            clothing=row.clothing,
            carry_items=list(row.carry_items),
            zone=row.zone,
            n_ticks=len(tick_idxs),
        )
        caption, audit = pipe.c2_model.generate_caption(clipped, pipe.c2_tok, verify=True)
        if clipped.action != UNKNOWN_ACTION and UNCLEAR_CAPTION_PHRASE in caption.lower():
            caption = render_event_caption_template(clipped)
            audit = audit_caption_faithfulness(caption, clipped)
        live_act = _dominant_live_action(hist, tick_idxs, pipe.action_names, pipe.r1_unknown_thresh)
        out.append(
            _ReviewedAction(
                row=clipped,
                caption=caption,
                faithful=bool(audit["faithful"]),
                live_action=live_act,
                changed=clipped.action != live_act,
                ticks_sec=[float(hist.timestamps[i]) for i in tick_idxs],
            )
        )
    return out


def _window_ticks_by_person(
    histories: dict[int, _TrackHistory],
    w_start: float,
    w_end: float,
) -> dict[int, list[float]]:
    """Collect recognition timestamps inside `(w_start, w_end]` (with `t = 0` included) for each person."""
    return {tid: [t for t in hist.timestamps if _inside(t, w_start, w_end)] for tid, hist in histories.items()}


def _confirmed_summary_parts(confirmed_by_tid: dict[int, list[_ReviewedAction]]) -> list[str]:
    """Return highest-confidence C2 captions per confirmed person (max 4, then overflow count)."""
    reps = [
        max(confirmed_by_tid[tid], key=lambda item: (item.row.action_conf, item.row.n_ticks))
        for tid in sorted(confirmed_by_tid)
    ]
    parts = [rep.caption for rep in reps[:MAX_CONFIRMED_SUMMARY_PERSONS]]
    extra = len(reps) - MAX_CONFIRMED_SUMMARY_PERSONS
    if extra > 0:
        noun = "person" if extra == 1 else "people"
        parts.append(f"And {extra} more {noun} with a confirmed action.")
    return parts


def _unconfirmed_summary_parts(
    histories: dict[int, _TrackHistory],
    unconfirmed_tids: list[int],
    ticks_by_tid: dict[int, list[float]],
    w_start: float,
    w_end: float,
) -> list[str]:
    """Describe counted unconfirmed persons from their live C1 captions inside `(w_start, w_end]`."""
    if not unconfirmed_tids:
        return []
    known: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = []
    for tid in unconfirmed_tids:
        hist = histories[tid]
        raw_c1 = getattr(hist, "c1_history", None) or []
        caps = tuple(c for c in raw_c1 if float(c["t_sec"]) <= w_end)
        track = PersonTrack(tid, caps, tuple(ticks_by_tid.get(tid, ())))
        desc = describe_person(track, w_start, w_end)
        if desc is None:
            continue
        if desc["keys"]:
            known.append(desc)
        else:
            unknown.append(desc)
    parts: list[str] = []
    if known:
        parts.append(UNCONFIRMED_INTRO + " ".join(_people_sentences(known)))
    if unknown:
        parts.extend(_people_sentences(unknown))
    return parts


def _brief_sighting_sentence(place: str) -> str:
    """Return the brief-sighting sentence, keeping the same `In the <place>, ` lead as `_scene_sentence`."""
    where = f"In the {place}, " if place else ""
    text = f"{where}{BRIEF_SIGHTING_CLAUSE}"
    return text[0].upper() + text[1:]


def _summarize_subwindow(
    snapshot: ReviewSnapshot,
    win_items: list[_ReviewedAction],
    w_start: float,
    w_end: float,
) -> dict[str, Any]:
    """Build one 15 s reviewed window summary from scene facts, confirmed C2 captions and unconfirmed C1."""
    confirmed_by_tid: dict[int, list[_ReviewedAction]] = {}
    for item in win_items:
        if item.row.action != UNKNOWN_ACTION:
            confirmed_by_tid.setdefault(item.row.track_id, []).append(item)

    ticks_by_tid = _window_ticks_by_person(snapshot.histories, w_start, w_end)
    counted_tids = sorted(
        {tid for tid, ts in ticks_by_tid.items() if len(ts) >= MIN_TICKS} | set(confirmed_by_tid)
    )
    unconfirmed_tids = [tid for tid in counted_tids if tid not in confirmed_by_tid]

    in_view = Counter(
        round(t, PEAK_TIME_DIGITS)
        for tid in counted_tids
        for t in set(ticks_by_tid.get(tid, ()))
    )
    peak = max(in_view.values(), default=len(counted_tids))
    place = clean_place(snapshot.place)
    if not counted_tids and any(ticks_by_tid.values()):
        parts = [_brief_sighting_sentence(place)]
    else:
        parts = [_scene_sentence(place, snapshot.objects, peak, len(counted_tids))]
        if counted_tids:
            parts.extend(_confirmed_summary_parts(confirmed_by_tid))
            parts.extend(_unconfirmed_summary_parts(snapshot.histories, unconfirmed_tids, ticks_by_tid, w_start, w_end))

    return {
        "start_sec": round(w_start, ROUND_SEC_DIGITS),
        "end_sec": round(w_end, ROUND_SEC_DIGITS),
        "n_people": len(counted_tids),
        "n_changed": sum(1 for item in win_items if item.changed),
        "n_unclear": len(unconfirmed_tids),
        "summary": " ".join(parts),
    }


def _build_subwindows(
    snapshot: ReviewSnapshot,
    items: list[_ReviewedAction],
) -> list[dict[str, Any]]:
    """Build 15 s subwindows aligned to multiples of 15 s from `snapshot.start_sec` (last window may be shorter)."""
    windows: list[dict[str, Any]] = []
    idx = 0
    while True:
        w_start = snapshot.start_sec + idx * REVIEW_SUBWINDOW_SEC
        if w_start >= snapshot.end_sec - WINDOW_EPS_SEC:
            break
        w_end = min(w_start + REVIEW_SUBWINDOW_SEC, snapshot.end_sec)
        win_items = [item for item in items if any(_inside(t, w_start, w_end) for t in item.ticks_sec)]
        windows.append(_summarize_subwindow(snapshot, win_items, w_start, w_end))
        idx += 1
    return windows


def review_window(pipe: LivePerPersonPipeline, snapshot: ReviewSnapshot) -> dict[str, Any]:
    """Re-analyse `snapshot` on a worker thread using R4 + C2 and return reviewed actions and 15 s windows."""
    all_items: list[_ReviewedAction] = []
    for tid in sorted(snapshot.histories):
        hist = snapshot.histories[tid]
        raw_rows = pipe._finalize_track_rows(hist)
        merged = _merge_touching_rows(raw_rows)
        all_items.extend(_clip_and_caption_track(pipe, hist, merged, snapshot.start_sec, snapshot.end_sec))

    all_items.sort(key=lambda item: (item.row.start_sec, item.row.track_id, item.row.end_sec))
    windows = _build_subwindows(snapshot, all_items)
    return {
        "start_sec": round(snapshot.start_sec, ROUND_SEC_DIGITS),
        "end_sec": round(snapshot.end_sec, ROUND_SEC_DIGITS),
        "actions": [item.to_dict() for item in all_items],
        "windows": windows,
    }
