"""WiMANS multi-person benchmark: clip selection, label-to-person matching and caption scoring (pure logic).

WiMANS (Huang et al. 2024, CC BY-NC-SA 4.0) gives, for each 3 s clip, a human-scripted activity and one of
five floor marks (a..e) per person, but no boxes. The camera is fixed, so single-person clips calibrate where
each mark appears in the image, and people in multi-person clips are matched to the marks at t=0 and then
followed over the sampled frames.

Scoring asks two questions about the caption of each person:
  - is the person's own action described (`action_accuracy`)?
  - for two people of one clip with different actions, does the caption fit its own person and not the other
    one (`pair_win`), or the other one only (`pair_swap`)?

The word patterns were fixed from the label definitions and teacher captions, before any student caption of
this benchmark was read. They must not be tuned on model outputs. Auxiliary benchmark: never used for training
or checkpoint selection.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from itertools import permutations
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

ENVIRONMENTS = ("classroom", "meeting_room", "empty_room")
USER_COUNTS = (2, 3, 4, 5)
MAX_USERS = 6
# jump / rotation are not visible at 1 Hz and lie_down is mostly hidden by tables: never scored.
SCORED_ACTIONS = ("nothing", "walk", "wave", "pick_up", "sit_down", "stand_up")

MIN_BOX_W, MIN_BOX_H = 25.0, 40.0
DUP_CONTAINMENT = 0.8
DUP_CENTER_FRAC = 0.35
TOP_WEIGHT = 0.5  # the feet are often hidden by tables, so match on centre-x and (down-weighted) box top
ANCHOR_MAX_DIST = 260.0  # px at 1280x720
TRACK_MAX_DIST = 260.0

_PATTERNS = {
    "walk": r"\b(walk(s|ing|ed)?|stroll(s|ing)?|strid(es|ing)|step(s|ping) (forward|toward|towards|away|across|into|closer)"
    r"|mov(es|ing) (forward|toward|towards|across|through|away|closer)|approach(es|ing))\b",
    "wave": r"\b(wav(es|ing)\b(?! hair)|(rais(es|ing|ed)|lift(s|ing|ed)|extend(s|ing|ed)|outstretch(es|ed)|spread(s|ing)?)"
    r"( \w+){0,3} (arms?|hands?)|(arms?|hands?)( \w+){0,2} (raised|lifted|extended|outstretched|overhead|up|wide|above)"
    r"|gestur(es|ing))\b",
    "pick_up": r"\b(pick(s|ing)? (\w+ ){0,4}up|bend(s|ing)?|bent (over|down|forward)|stoop(s|ing)?|crouch(es|ing|ed)?|lean(s|ing)? (down|over|forward)"
    r"|reach(es|ing)? (down|toward|towards|for))\b",
    "sit": r"\b(sit(s|ting)?|seated|tak(es|ing) a seat)\b",
    "rise": r"\b(stand(s|ing)? up(?! ?right)|ris(es|ing)|get(s|ting)? up|stand(s|ing)? from (a |the |their )?(seated|sitting|chair)"
    r"|(sits?|sitting|seated)\b.*\b(then|before) stand(s|ing)?\b)",
    "stand": r"\b(stand(s|ing)?|stood|upright)\b",
}
_FAMILIES = {k: re.compile(v, re.IGNORECASE) for k, v in _PATTERNS.items()}
_ACTIVE = frozenset({"walk", "wave", "pick_up", "sit", "rise"})


# ------------------------------------------------------------------------------------------ selection


def parse_people(row: dict[str, str]) -> list[dict[str, Any]]:
    """Users present in one `annotation.csv` row, with floor mark and activity."""
    return [
        {"user": i, "loc": row[f"user_{i}_location"], "act": row[f"user_{i}_activity"]}
        for i in range(1, MAX_USERS + 1)
        if row[f"user_{i}_activity"]
    ]


def is_useful(people: Sequence[dict[str, Any]]) -> bool:
    """At least two people whose (scorable) actions differ."""
    return len({p["act"] for p in people if p["act"] in SCORED_ACTIONS}) >= 2


def select_clips(rows: Iterable[dict[str, str]], per_cell: int, exclude: set[str], seed: int) -> list[dict[str, Any]]:
    """`per_cell` clips per (environment, user count), greedily keeping the scored actions balanced."""
    rng = random.Random(seed)
    cells: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[Any, ...]] = set()
    for r in rows:
        people = parse_people(r)
        key = (r["environment"], tuple((p["user"], p["loc"], p["act"]) for p in people))
        if r["label"] in exclude or key in seen or not is_useful(people):
            continue
        seen.add(key)
        cells[(r["environment"], len(people))].append({"label": r["label"], "env": r["environment"], "people": people})
    counts: Counter[str] = Counter()
    picked: list[dict[str, Any]] = []
    for env in ENVIRONMENTS:
        for n in USER_COUNTS:
            pool = cells[(env, n)]
            rng.shuffle(pool)
            if len(pool) < per_cell:
                raise ValueError(f"only {len(pool)} clips for {env} with {n} users")
            for _ in range(per_cell):
                best = min(pool, key=lambda c: np.mean([counts[p["act"]] for p in c["people"] if p["act"] in SCORED_ACTIONS]))
                pool.remove(best)
                counts.update(p["act"] for p in best["people"] if p["act"] in SCORED_ACTIONS)
                picked.append(best)
    return picked


# ------------------------------------------------------------------------------------------- matching


def _area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _containment(a: Sequence[float], b: Sequence[float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / max(1e-6, min(_area(a), _area(b)))


def merge_duplicates(boxes: Sequence[Sequence[float]], scores: Sequence[float]) -> list[list[float]]:
    """Drop tiny boxes and the second box D-FINE often puts on a person cut in two by a table."""
    keep: list[list[float]] = []
    for i in sorted(range(len(boxes)), key=lambda k: -float(scores[k])):
        b = [float(v) for v in boxes[i][:4]]
        if b[2] - b[0] < MIN_BOX_W or b[3] - b[1] < MIN_BOX_H:
            continue
        is_dup = any(
            _containment(k, b) > DUP_CONTAINMENT
            and abs((k[0] + k[2]) - (b[0] + b[2])) / 2 < DUP_CENTER_FRAC * max(k[2] - k[0], b[2] - b[0])
            for k in keep
        )
        if not is_dup:
            keep.append(b)
    return keep


def box_key(b: Sequence[float]) -> np.ndarray:
    return np.array([0.5 * (b[0] + b[2]), TOP_WEIGHT * b[1]])


def match_points(points: Sequence[np.ndarray], boxes: Sequence[Sequence[float]], max_dist: float) -> dict[int, int]:
    """Optimal one-to-one assignment point index -> box index, ignoring pairs farther than `max_dist`."""
    if not len(points) or not len(boxes):
        return {}
    cost = np.array([[float(np.linalg.norm(p - box_key(b))) for b in boxes] for p in points])
    return {int(i): int(j) for i, j in zip(*linear_sum_assignment(cost), strict=True) if cost[i, j] <= max_dist}


def track_people(
    people: Sequence[dict[str, Any]],
    anchors: dict[str, np.ndarray],
    frames: Sequence[Sequence[Sequence[float]]],
) -> list[list[list[float]] | None] | None:
    """One box per sampled frame for each person, `None` for a person lost in some frame.

    Returns `None` for the whole clip unless frame 0 shows exactly the annotated number of people and all of
    them match a floor mark: otherwise a label could land on the wrong person.
    """
    if len(frames[0]) != len(people):
        return None
    start = match_points([anchors[p["loc"]] for p in people], frames[0], ANCHOR_MAX_DIST)
    if len(start) != len(people):
        return None
    tracks: list[list[list[float]] | None] = [[list(frames[0][start[i]])] for i in range(len(people))]
    last = [box_key(frames[0][start[i]]) for i in range(len(people))]
    for boxes in frames[1:]:
        got = match_points(last, boxes, TRACK_MAX_DIST)
        for i, tr in enumerate(tracks):
            if i not in got:
                tracks[i] = None
                continue
            last[i] = box_key(boxes[got[i]])
            if tr is not None:
                tr.append(list(boxes[got[i]]))
    return tracks


# -------------------------------------------------------------------------------------------- scoring


def caption_families(caption: str) -> set[str]:
    return {name for name, rx in _FAMILIES.items() if rx.search(caption)}


def describes(caption: str, action: str) -> bool:
    """Does the caption describe this WiMANS action (equivalent wordings accepted)?"""
    fam = caption_families(caption)
    if action == "nothing":
        return "stand" in fam and not fam & _ACTIVE
    if action == "sit_down":
        return "sit" in fam and "rise" not in fam
    if action == "stand_up":
        return "rise" in fam
    if action in ("walk", "wave", "pick_up"):
        return action in fam
    raise ValueError(f"action {action!r} is not scored")


def score_captions(tubes: Sequence[dict[str, Any]], captions: dict[str, str]) -> dict[str, Any]:
    """Per-action accuracy and within-clip pair discrimination. Every benchmark tube needs a caption."""
    missing = [t["tube_id"] for t in tubes if t["tube_id"] not in captions]
    if missing:
        raise KeyError(f"{len(missing)} tubes have no caption, e.g. {missing[:3]}")
    hits: dict[str, list[bool]] = defaultdict(list)
    by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in tubes:
        hits[t["action"]].append(describes(captions[t["tube_id"]], t["action"]))
        by_clip[t["video_id"]].append(t)
    pairs: Counter[str] = Counter()
    for members in by_clip.values():
        for me, other in permutations(members, 2):
            if me["action"] == other["action"]:
                continue
            cap = captions[me["tube_id"]]
            own, theirs = describes(cap, me["action"]), describes(cap, other["action"])
            pairs["win" if own and not theirs else "swap" if theirs and not own else "tie"] += 1
    n_pairs = sum(pairs.values())
    per_action = {a: round(100.0 * float(np.mean(hits[a])), 2) for a in SCORED_ACTIONS if hits[a]}
    return {
        "n_tubes": len(tubes),
        "n_pairs": n_pairs,
        "action_accuracy_macro": round(float(np.mean(list(per_action.values()))), 2) if per_action else 0.0,
        "action_accuracy": per_action,
        "support": {a: len(hits[a]) for a in SCORED_ACTIONS if hits[a]},
        **{f"pair_{k}": round(100.0 * pairs[k] / max(1, n_pairs), 2) for k in ("win", "swap", "tie")},
    }


def neighbour_leak(own: np.ndarray, present: np.ndarray, said: np.ndarray, min_group: int = 5) -> float:
    """Extra rate (percentage points) of describing action b when a neighbour does b, versus when nobody does.

    `own` [N] is the person's action index, `present` [N, A] marks the neighbours' actions, `said` [N, A] the rate
    at which the caption describes each action. Computed within each (own action, b) stratum and averaged with
    Mantel-Haenszel weights, so the model's general bias towards some words cancels out.
    """
    total = weight = 0.0
    n_actions = present.shape[1]
    for a in range(n_actions):
        mine = own == a
        for b in range(n_actions):
            near, rate = present[mine, b], said[mine, b]
            if a == b or near.sum() < min_group or (~near).sum() < min_group:
                continue
            w = near.sum() * (~near).sum() / len(near)
            total += w * (rate[near].mean() - rate[~near].mean())
            weight += w
    return 100.0 * total / weight if weight else 0.0
