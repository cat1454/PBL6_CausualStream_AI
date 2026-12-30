"""Parallel review lane for Causal Edge Live v2 sessions.

Live frames stay strictly causal. Once enough lookahead has elapsed for a
completed review window, a cheap snapshot is taken on the live thread and
submitted to a single shared background worker thread. Completed events are
drained non-blockingly on subsequent live frames and flushed on finalize.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from time import monotonic
from typing import Any

logger = logging.getLogger(__name__)

MS_PER_SECOND = 1_000
SUMMARY_WINDOW_MS = 15_000
DEFAULT_CONTEXT_SECONDS = 60.0
DEFAULT_FINISH_DEADLINE_SECONDS = 40.0
REVIEW_SOURCE = "window_review_v1"
STAGE_REVIEWED = "reviewed"
STATUS_REVIEWED = "REVIEWED"
STATUS_FAILED = "FAILED"
UNKNOWN_ACTION = "unknown"
TRACK_ID_PREFIX = "E"

TakeSnapshotFn = Callable[..., Any]
ReviewWindowFn = Callable[[Any, Any], dict[str, Any]]
ActionDedupKey = tuple[str, int, int, str]


def load_review_lane_hooks() -> tuple[TakeSnapshotFn, ReviewWindowFn]:
    """Import review lane hooks lazily after VENDOR_ROOT is added to sys.path."""
    from online_lvc_pt.review_lane import review_window, take_review_snapshot

    return take_review_snapshot, review_window


def _clamp_interval(start_sec: float, end_sec: float, max_end_ms: int) -> tuple[int, int]:
    limit_ms = max(0, max_end_ms)
    end_ms = min(limit_ms, max(0, round(float(end_sec) * MS_PER_SECOND)))
    start_ms = min(end_ms, max(0, round(float(start_sec) * MS_PER_SECOND)))
    return start_ms, end_ms


def _window_bucket_index(start_ms: int, window_ends: list[int]) -> int:
    for idx, w_end_ms in enumerate(window_ends):
        if start_ms < w_end_ms:
            return idx
    return len(window_ends) - 1


def build_failed_window_events(
    start_ms: int, end_ms: int, max_end_ms: int
) -> list[dict[str, Any]]:
    """Build one FAILED 15s scene_caption event per sub-window and no actions."""
    clamped_end = min(max(0, max_end_ms), max(0, end_ms))
    clamped_start = min(clamped_end, max(0, start_ms))
    if clamped_start >= clamped_end:
        return []
    events: list[dict[str, Any]] = []
    cursor = clamped_start
    while cursor < clamped_end:
        sub_end = min(clamped_end, cursor + SUMMARY_WINDOW_MS)
        events.append({
            "kind": "scene_caption",
            "start_ms": cursor,
            "end_ms": sub_end,
            "caption": None,
            "payload": {
                "source": REVIEW_SOURCE,
                "status": STATUS_FAILED,
                "n_people": 0,
                "n_changed": 0,
                "n_unclear": 0,
            },
        })
        cursor = sub_end
    return events


def _build_action_event(
    item: dict[str, Any], max_end_ms: int
) -> tuple[ActionDedupKey, dict[str, Any]] | None:
    row = item["row"]
    action_name = str(row.get("action") or UNKNOWN_ACTION)
    caption = str(item.get("caption") or "").strip()
    if action_name == UNKNOWN_ACTION or not caption:
        return None
    start_ms, end_ms = _clamp_interval(row["start_sec"], row["end_sec"], max_end_ms)
    track_id = f"{TRACK_ID_PREFIX}{int(row['track_id'])}"
    ticks = [
        max(0, round(float(tick) * MS_PER_SECOND))
        for tick in (item.get("ticks_sec") or ())
    ]
    event = {
        "kind": "action_event",
        "track_id": track_id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "caption": caption,
        "payload": {
            "track_id": track_id,
            "action": action_name,
            "action_conf": row.get("action_conf"),
            "role": row.get("object_interaction"),
            "carry": list(row.get("carry_items") or []),
            "zone": row.get("zone"),
            "faithful": bool(item.get("faithful", False)),
            "recognition_ms": ticks,
            "stage": STAGE_REVIEWED,
            "live_action": str(item.get("live_action") or UNKNOWN_ACTION),
            "changed": bool(item.get("changed", False)),
        },
    }
    return (track_id, start_ms, end_ms, action_name), event


@dataclass
class _PendingJob:
    start_ms: int
    end_ms: int
    future: Future[dict[str, Any] | None]


class ReviewLane:
    """Per-session controller for non-blocking parallel window review."""

    def __init__(
        self,
        pipe: Any,
        executor: ThreadPoolExecutor,
        window_sec: int,
        lookahead_sec: int,
        *,
        take_snapshot: TakeSnapshotFn | None = None,
        review_fn: ReviewWindowFn | None = None,
        context_sec: float = DEFAULT_CONTEXT_SECONDS,
    ) -> None:
        self._pipe = pipe
        self._executor = executor
        self._window_ms = max(0, window_sec) * MS_PER_SECOND
        self._lookahead_ms = max(0, lookahead_sec) * MS_PER_SECOND
        self._context_sec = context_sec
        self._take_snapshot = take_snapshot
        self._review_fn = review_fn
        self._next_start_ms = 0
        self._last_timestamp_ms = 0
        self._pending: deque[_PendingJob] = deque()
        self._failed_windows: list[tuple[int, int]] = []
        self._seen_actions: set[ActionDedupKey] = set()
        self._lock = threading.Lock()
        self._closed = False
        self._finished = False

    def close(self) -> None:
        """Cancel queued jobs and drop any future or in-flight results."""
        with self._lock:
            self._closed = True
            pending = list(self._pending)
            self._pending.clear()
            self._failed_windows.clear()
        for job in pending:
            job.future.cancel()

    def _is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def _resolve_hooks(self) -> tuple[TakeSnapshotFn, ReviewWindowFn]:
        if self._take_snapshot is None or self._review_fn is None:
            take_fn, review_fn = load_review_lane_hooks()
            if self._take_snapshot is None:
                self._take_snapshot = take_fn
            if self._review_fn is None:
                self._review_fn = review_fn
        return self._take_snapshot, self._review_fn

    def _run_review(self, snapshot: Any) -> dict[str, Any] | None:
        if self._is_closed():
            return None
        _, review_fn = self._resolve_hooks()
        result = review_fn(self._pipe, snapshot)
        if self._is_closed():
            return None
        return result

    def _submit_window(
        self, state: Any, start_ms: int, end_ms: int, lookahead_ms: int
    ) -> _PendingJob | None:
        take_fn, _ = self._resolve_hooks()
        snapshot = take_fn(
            state,
            start_ms / MS_PER_SECOND,
            end_ms / MS_PER_SECOND,
            lookahead_ms / MS_PER_SECOND,
            context_sec=self._context_sec,
        )
        if self._is_closed():
            return None
        future = self._executor.submit(self._run_review, snapshot)
        return _PendingJob(start_ms=start_ms, end_ms=end_ms, future=future)

    def maybe_submit(self, state: Any, timestamp_ms: int) -> None:
        """Submit any due review windows one by one from the live thread."""
        with self._lock:
            if self._closed or self._finished:
                return
            self._last_timestamp_ms = max(self._last_timestamp_ms, timestamp_ms)
        if self._window_ms <= 0:
            return
        while timestamp_ms >= self._next_start_ms + self._window_ms + self._lookahead_ms:
            if self._is_closed():
                return
            start_ms = self._next_start_ms
            end_ms = start_ms + self._window_ms
            self._next_start_ms = end_ms
            try:
                job = self._submit_window(state, start_ms, end_ms, self._lookahead_ms)
            except Exception:
                logger.exception(
                    "Review snapshot/submit failed for [%d, %d); deferring to finalize",
                    start_ms,
                    end_ms,
                )
                with self._lock:
                    if not self._closed:
                        self._failed_windows.append((start_ms, end_ms))
                continue
            if job is None:
                return
            with self._lock:
                if self._closed:
                    job.future.cancel()
                    return
                self._pending.append(job)

    def drain(self) -> list[dict[str, Any]]:
        """Return completed review events in window order without blocking."""
        with self._lock:
            if self._closed:
                return []
            max_end_ms = self._last_timestamp_ms
        events: list[dict[str, Any]] = []
        while True:
            job = self._pop_ready_job()
            if job is None:
                break
            if job.future.cancelled():
                continue
            try:
                raw = job.future.result()
            except Exception:
                logger.exception(
                    "Review window [%d, %d) failed; will retry at finalize",
                    job.start_ms,
                    job.end_ms,
                )
                with self._lock:
                    if not self._closed:
                        self._failed_windows.append((job.start_ms, job.end_ms))
                continue
            if raw is None or self._is_closed():
                continue
            events.extend(self._convert_review_result(raw, max_end_ms))
        return events

    def _pop_ready_job(self) -> _PendingJob | None:
        with self._lock:
            if self._closed or not self._pending or not self._pending[0].future.done():
                return None
            return self._pending.popleft()

    def finish(
        self,
        state: Any,
        last_timestamp_ms: int,
        deadline_seconds: float = DEFAULT_FINISH_DEADLINE_SECONDS,
    ) -> list[dict[str, Any]]:
        """Wait for running jobs, review remaining/failed windows, and emit all events."""
        with self._lock:
            if self._closed or self._finished:
                return []
            self._finished = True
            self._last_timestamp_ms = max(self._last_timestamp_ms, last_timestamp_ms)
            pending = list(self._pending)
            self._pending.clear()
            retry_windows = list(self._failed_windows)
            self._failed_windows.clear()
        if self._window_ms <= 0 or last_timestamp_ms <= 0:
            for job in pending:
                job.future.cancel()
            return []
        deadline = monotonic() + max(0.0, deadline_seconds)
        completed_raw: dict[tuple[int, int], dict[str, Any] | None] = {}
        self._collect_pending_at_finish(pending, deadline, completed_raw, retry_windows)
        tail_windows = self._build_tail_windows(last_timestamp_ms)
        to_run = sorted(set(retry_windows) | set(tail_windows))
        self._run_remaining_at_finish(state, to_run, last_timestamp_ms, deadline, completed_raw)
        if self._is_closed():
            return []
        return self._assemble_finish_events(completed_raw, last_timestamp_ms)

    def _collect_pending_at_finish(
        self,
        pending: list[_PendingJob],
        deadline: float,
        completed_raw: dict[tuple[int, int], dict[str, Any] | None],
        retry_windows: list[tuple[int, int]],
    ) -> None:
        for job in pending:
            if self._is_closed():
                job.future.cancel()
                continue
            key = (job.start_ms, job.end_ms)
            remaining = deadline - monotonic()
            try:
                if job.future.done():
                    raw = job.future.result()
                elif remaining > 0:
                    raw = job.future.result(timeout=remaining)
                else:
                    job.future.cancel()
                    completed_raw[key] = None
                    continue
            except CancelledError:
                continue
            except FutureTimeoutError:
                job.future.cancel()
                logger.warning("Review window [%d, %d) missed finalize deadline", *key)
                completed_raw[key] = None
            except Exception:
                logger.exception("Review window [%d, %d) failed; retrying at finalize", *key)
                retry_windows.append(key)
            else:
                if raw is not None:
                    completed_raw[key] = raw

    def _build_tail_windows(self, last_timestamp_ms: int) -> list[tuple[int, int]]:
        tail: list[tuple[int, int]] = []
        cursor = self._next_start_ms
        while cursor < last_timestamp_ms:
            end_ms = min(last_timestamp_ms, cursor + self._window_ms)
            tail.append((cursor, end_ms))
            cursor = end_ms
        self._next_start_ms = cursor
        return tail

    def _run_remaining_at_finish(
        self,
        state: Any,
        windows: list[tuple[int, int]],
        last_timestamp_ms: int,
        deadline: float,
        completed_raw: dict[tuple[int, int], dict[str, Any] | None],
    ) -> None:
        for start_ms, end_ms in windows:
            if self._is_closed():
                return
            key = (start_ms, end_ms)
            if deadline - monotonic() <= 0:
                completed_raw[key] = None
                continue
            lookahead_ms = min(self._lookahead_ms, max(0, last_timestamp_ms - end_ms))
            job: _PendingJob | None = None
            try:
                job = self._submit_window(state, start_ms, end_ms, lookahead_ms)
                if job is None:
                    return
                timeout = max(0.0, deadline - monotonic())
                raw = job.future.result(timeout=timeout)
            except CancelledError:
                if self._is_closed():
                    return
                completed_raw[key] = None
            except FutureTimeoutError:
                if job is not None:
                    job.future.cancel()
                logger.warning("Finalize review window [%d, %d) missed deadline", *key)
                completed_raw[key] = None
            except Exception:
                logger.exception("Finalize review window [%d, %d) failed", *key)
                completed_raw[key] = None
            else:
                if raw is None:
                    return
                completed_raw[key] = raw

    def _assemble_finish_events(
        self,
        completed_raw: dict[tuple[int, int], dict[str, Any] | None],
        last_timestamp_ms: int,
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for start_ms, end_ms in sorted(completed_raw):
            raw = completed_raw[(start_ms, end_ms)]
            if raw is None:
                events.extend(build_failed_window_events(start_ms, end_ms, last_timestamp_ms))
            else:
                events.extend(self._convert_review_result(raw, last_timestamp_ms))
        return events

    def _convert_review_result(
        self, raw: dict[str, Any], max_end_ms: int
    ) -> list[dict[str, Any]]:
        actions = self._extract_actions(raw.get("actions") or (), max_end_ms)
        raw_windows = raw.get("windows") or ()
        if not raw_windows:
            return actions
        parsed_windows = sorted(
            (
                (*_clamp_interval(w["start_sec"], w["end_sec"], max_end_ms), w)
                for w in raw_windows
            ),
            key=lambda item: (item[0], item[1]),
        )
        window_ends = [w_end for _, w_end, _ in parsed_windows]
        buckets: list[list[dict[str, Any]]] = [[] for _ in parsed_windows]
        for action in actions:
            buckets[_window_bucket_index(action["start_ms"], window_ends)].append(action)
        return self._interleave_windows(parsed_windows, buckets)

    def _extract_actions(
        self, raw_actions: Any, max_end_ms: int
    ) -> list[dict[str, Any]]:
        actions: list[dict[str, Any]] = []
        for item in raw_actions:
            built = _build_action_event(item, max_end_ms)
            if built is None:
                continue
            key, event = built
            if key in self._seen_actions:
                continue
            self._seen_actions.add(key)
            actions.append(event)
        actions.sort(key=lambda event: (event["start_ms"], event["end_ms"]))
        return actions

    @staticmethod
    def _interleave_windows(
        parsed_windows: list[tuple[int, int, dict[str, Any]]],
        buckets: list[list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for idx, (w_start_ms, w_end_ms, win) in enumerate(parsed_windows):
            events.extend(buckets[idx])
            events.append({
                "kind": "scene_caption",
                "start_ms": w_start_ms,
                "end_ms": w_end_ms,
                "caption": str(win.get("summary") or ""),
                "payload": {
                    "source": REVIEW_SOURCE,
                    "status": STATUS_REVIEWED,
                    "n_people": int(win.get("n_people", 0)),
                    "n_changed": int(win.get("n_changed", 0)),
                    "n_unclear": int(win.get("n_unclear", 0)),
                },
            })
        return events
