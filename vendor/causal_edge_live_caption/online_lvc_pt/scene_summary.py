"""One paragraph per time window: what each tracked person did, joined with the scene. Rules only, no model.

Per person, the C1 captions of the window give an ordered list of actions; people who did the same are told together;
the scene part uses the place name set for the camera, the static objects of the detector and the number of people in view.
Every action keeps the time of the caption it came from, so nothing is said without a source.

C1 looks back over 8 ticks, so one event shows up in several captions in a row. Hence:
  - an action needs two captions once there are three or more (one odd caption is ignored);
  - a change (sits down, enters, ...) that the last caption before the window already told is not told again.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

from online_lvc_pt.action_agreement import agrees

MIN_SUPPORT, MIN_CAPTIONS_FOR_SUPPORT = 2, 3
MIN_TICKS = 3  # shorter tracks are mostly detector noise or a lost ID, and C1 has too few frames for them
MAX_ACTIONS, MAX_GROUPS, MAX_OBJECTS = 4, 5, 3
MAX_PLACE_CHARS = 40
THROUGHOUT_SHARE = 0.6


class _Act(NamedTuple):
    key: str
    past: str  # {be} becomes was or were
    where: str  # regex of the words that name the action; its position gives the order inside one caption
    rule: str = ""  # action_agreement rule that must also hold
    change: bool = False  # a one-off change, not repeated in the next window


_ACTS: tuple[_Act, ...] = (
    _Act("fall", "fell", r"\b(fall(s|ing)?|fell|collaps(es|ing)|tumbl(es|ing)|trip(s|ping)|slip(s|ping))\b", "fall"),
    _Act("enter", "came in", r"\benter(s|ing)\b|\b(walk|step|com)(s|es|ing)? (in|into|inside)\b", change=True),
    _Act("leave", "left", r"\bexit(s|ing)\b|\bleav(es|ing) (the|a)\b|\b(walk|step)(s|ing)? out\b", change=True),
    _Act("sit_down", "sat down", r"\b(sit(s|ting)?|seat(ed)?)\b", "sit_down", True),
    _Act("stand_up", "stood up", r"\b(stand(s|ing)?|rises|rising|gets up)\b", "stand_up", True),
    _Act("lie", "{be} lying down", r"\b(lies|lying|lays|laying|reclin(es|ing))\b", "lying_down"),
    _Act("run", "ran", r"\b(run(s|ning)?|jog(s|ging)?|sprint(s|ing)?)\b", "run"),
    _Act("walk_away", "walked away", r"\bwalk(s|ing)? away\b", change=True),
    _Act("walk", "walked", r"\b(walk(s|ing)?|step(s|ping)|strid(es|ing))\b", "walk"),
    _Act("stairs", "used the stairs", r"\b(stairs?|staircase)\b", "climb_stairs"),
    _Act("pick_up", "picked something up", r"\b(pick(s|ing)?|lift(s|ing)?|grab(s|bing)?)\b", "pick_up", True),
    _Act("drink", "drank", r"\b(drink(s|ing)|sip(s|ping)?|cup|glass|bottle|mug|can)\b", "drink"),
    _Act("eat", "ate", r"\b(eat(s|ing)?|chew(s|ing)?|bit(es|ing)|food)\b", "eat"),
    _Act("pour", "poured something", r"\bpour(s|ing)?\b", "pour"),
    _Act("smoke", "smoked", r"\b(smok(es|ing)|cigarette|cigar|exhal(es|ing))\b", "smoke"),
    _Act("talk", "talked", r"\b(talk(s|ing)?|speak(s|ing)?|convers(es|ing|ation)|chat(s|ting)?)\b", "talk"),
    _Act("phone", "held a phone", r"\b(us(es|ing)|hold(s|ing)|look(s|ing) at|rais(es|ing))\b[^.,]*\b(cell)?phone\b"),
    _Act("laptop", "used a laptop", r"\b(us(es|ing)|typ(es|ing)|work(s|ing)|look(s|ing) at)\b[^.,]*\blaptop\b"),
    _Act("write", "wrote", r"\bwrit(es|ing)\b", "write_on_a_paper"),
    _Act("read", "read", r"\bread(s|ing)?\b", "read_book"),
    _Act("hug", "hugged someone", r"\b(hug(s|ging)?|embrac(es|ing))\b", "hug"),
    _Act("shake_hands", "shook hands", r"\b(shak(es|ing) hands|handshake)\b", "shake_hands"),
    _Act("wave", "waved", r"\b(wav(es|ing)|rais(es|ing))\b", "wave"),
    _Act("clap", "clapped", r"\b(clap(s|ping)?|applaud(s|ing)?)\b", "clap"),
    _Act("throw", "threw something", r"\b(toss(es|ing)?|throw(s|ing)?)\b", "toss_paper"),
    _Act("smile", "smiled", r"\b(smil(es|ing)|laugh(s|ing)?|grin(s|ning)?)\b", "smile"),
    _Act("handle", "handled something", r"\b(interact(s|ing)? with|handl(es|ing)|manipulat(es|ing)|reach(es|ing))\b"),
    _Act("bend", "bent down", r"\b(bend(s|ing)?|crouch(es|ing)?|squat(s|ting)?)\b"),
    _Act("move", "moved", r"\bmov(es|ing)\b(?! slightly)"),
    _Act("turn", "turned", r"\bturn(s|ing)? (around|away|to the side|toward)"),
    _Act("lean", "leaned forward", r"\blean(s|ing) (over|on|against)\b"),
    _Act("sit", "sat", r"\b(sit(s|ting)?|seated)\b"),
    _Act("stand", "stood", r"\bstand(s|ing)?\b"),
)
_BY_KEY = {a.key: a for a in _ACTS}
_WHERE = {a.key: re.compile(a.where, re.IGNORECASE) for a in _ACTS}
_RANK = {a.key: i for i, a in enumerate(_ACTS)}  # the table runs from most to least worth telling
_POSTURES = ("sit", "stand")
_STILL = (*_POSTURES, "lie", "lean")
_WITH_SPOT = (*_POSTURES, "lean", "sit_down")
# when the first action is told, the second adds nothing
_COVERS: dict[str, tuple[str, ...]] = {
    "sit_down": _POSTURES, "stand_up": _POSTURES, "enter": ("walk",), "leave": ("walk",), "stairs": ("walk", "move"), "walk_away": ("walk", "move", "turn"),
    "walk": ("move",), "run": ("walk", "move"),
    "pick_up": ("bend", "handle"), "lie": _POSTURES, "wave": ("handle",),
}
_AFTER = {"sit_down": "sit", "stand_up": "stand"}  # posture left once the change was told in the window before
_SPOT = re.compile(
    r"\b(at|near|beside|behind|on|in|by|over|against) (?:a|an|the) (?:[\w-]+ ){0,2}?"
    r"(counter|table|desk|couch|sofa|chair|bench|bed|doorway|door|car|vehicle|truck|shelf|shelves|sink|hallway|aisle|kitchen)\b",
    re.IGNORECASE)
_PLURAL = {"bench": "benches", "couch": "couches", "bus": "buses"}
_NUMBERS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


@dataclass(frozen=True)
class PersonTrack:
    track_id: int
    captions: tuple[Mapping[str, Any], ...]  # {"t_sec", "caption"}, oldest first
    times: tuple[float, ...]  # recognition ticks at which the person was in view


def caption_actions(caption: str) -> list[str]:
    """Actions named by one caption, in the order of its words."""
    found: list[tuple[int, int, str]] = []
    for act in _ACTS:
        if act.rule and not agrees(caption, act.rule):
            continue
        hits = list(_WHERE[act.key].finditer(caption))
        if hits:
            at = hits[-1] if act.key in _AFTER else hits[0]  # "stands, then sits": the change is the last word
            found.append((at.start(), _RANK[act.key], act.key))
    keys = [k for _, _, k in sorted(found)]
    covered = {c for k in keys for c in _COVERS.get(k, ())}
    return [k for k in keys if k not in covered]


def _without_told(per_caption: list[list[str]], before: Sequence[str]) -> list[list[str]]:
    """Replace changes already told before the window, as long as the captions go on naming them."""
    going_on = {k for k in before if _BY_KEY[k].change}
    out = []
    for keys in per_caption:
        going_on &= set(keys)
        out.append([_AFTER.get(k, "") if k in going_on else k for k in keys])
    return [[k for k in keys if k] for keys in out]


def person_actions(track: PersonTrack, start_sec: float, end_sec: float) -> list[dict[str, Any]]:
    """Ordered, de-duplicated actions of one person in `(start_sec, end_sec]`, each with its first source caption time."""
    inside = [c for c in track.captions if _inside(float(c["t_sec"]), start_sec, end_sec)]
    earlier = [c for c in track.captions if float(c["t_sec"]) <= start_sec and c not in inside]
    if not inside:
        return []
    per_caption = _without_told([caption_actions(str(c["caption"])) for c in inside],
                                caption_actions(str(earlier[-1]["caption"])) if earlier else ())
    support = Counter(k for keys in per_caption for k in set(keys))
    need = MIN_SUPPORT if len(inside) >= MIN_CAPTIONS_FOR_SUPPORT else 1
    just_seen = {k for k in per_caption[-1] if _BY_KEY[k].change}  # the next window will not tell it any more
    first: dict[str, tuple[int, int]] = {}
    for i, keys in enumerate(per_caption):
        for j, k in enumerate(keys):
            if support[k] >= need or k in just_seen:
                first.setdefault(k, (i, j))
    covered = {c for k in first for c in _COVERS.get(k, ())}
    keep = sorted((k for k in first if k not in covered), key=_RANK.__getitem__)[:MAX_ACTIONS]
    return [{"action": k, "t_sec": float(inside[first[k][0]]["t_sec"])} for k in sorted(keep, key=first.__getitem__)]


def _inside(t: float, start_sec: float, end_sec: float) -> bool:
    return (start_sec < t or start_sec <= 0.0 <= t) and t <= end_sec


def _spot(captions: Iterable[str]) -> str:
    """Where the person was, if at least half of the captions name the same place."""
    texts = list(captions)
    spots = Counter(f"{m[1].lower()} a {m[2].lower()}" for c in texts if (m := _SPOT.search(c)))
    if not spots:
        return ""
    spot, n = spots.most_common(1)[0]
    return re.sub(r" a (?=aisle)", " an ", spot) if 2 * n >= len(texts) else ""


def describe_person(track: PersonTrack, start_sec: float, end_sec: float) -> dict[str, Any] | None:
    ticks = [t for t in track.times if _inside(t, start_sec, end_sec)]
    caps = [str(c["caption"]) for c in track.captions if _inside(float(c["t_sec"]), start_sec, end_sec)]
    if len(ticks) < MIN_TICKS:
        return None
    actions = person_actions(track, start_sec, end_sec)
    keys = tuple(a["action"] for a in actions)
    still = len(keys) == 1 and keys[0] in _STILL
    stayed = bool(ticks) and ticks[-1] - ticks[0] >= THROUGHOUT_SHARE * (end_sec - start_sec)
    return {"track_id": track.track_id, "actions": actions, "keys": keys, "spot": _spot(caps) if set(keys) & set(_WITH_SPOT) else "",
            "throughout": still and stayed, "last_caption": caps[-1] if caps else ""}


def _join(parts: Sequence[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


def _count(n: int) -> str:
    return _NUMBERS[n] if n < len(_NUMBERS) else str(n)


def _people(n: int) -> str:
    return f"{_count(n)} {'person' if n == 1 else 'people'}"


def _verb_phrase(person: Mapping[str, Any]) -> str:
    """E.g. "came in, sat down at a table and drank"; the spot follows the word it belongs to."""
    words, spot = [], person["spot"]
    for k in person["keys"]:
        word = _BY_KEY[k].past
        if spot and k in _WITH_SPOT:
            word, spot = f"{word.removesuffix(' forward')} {spot}", ""
        words.append(word)
    return _join(words)


def _group(people: Sequence[Mapping[str, Any]]) -> list[tuple[str, int]]:
    """People with the same actions told together: falls first, then by time."""
    phrase: dict[str, list[Mapping[str, Any]]] = {}
    for p in people:
        phrase.setdefault(_verb_phrase(p), []).append(p)
    order = sorted(phrase.items(), key=lambda kv: ("fall" not in kv[1][0]["keys"], all(p["throughout"] for p in kv[1]), min(p["actions"][0]["t_sec"] for p in kv[1])))
    return [(text + (" the whole time" if all(p["throughout"] for p in members) else ""), len(members)) for text, members in order]


def _people_sentences(people: Sequence[Mapping[str, Any]]) -> list[str]:
    known, unknown = [p for p in people if p["keys"]], [p for p in people if not p["keys"]]
    groups = _group(known)
    told = [f"{_people(n)} {text.format(be='was' if n == 1 else 'were')}" for text, n in groups[:MAX_GROUPS]]
    sentences = [" while ".join(told[i:i + 2]) for i in range(0, len(told), 2)]
    if rest := sum(n for _, n in groups[MAX_GROUPS:]):
        sentences.append(f"{_people(rest)} did other things")
    if unknown:
        sentences.append(f"the activity of {_people(len(unknown))} was unclear")
    return [s[0].upper() + s[1:] + "." for s in sentences]


def clean_place(place: str) -> str:
    """Place name typed for a camera: letters, digits, spaces and hyphens only."""
    return " ".join(re.sub(r"[^\w\s-]|_", " ", place).split())[:MAX_PLACE_CHARS].strip()


def _objects_text(objects: Mapping[str, int]) -> str:
    top = sorted(objects.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_OBJECTS]
    return _join([f"a {o}" if n == 1 else _PLURAL.get(o, o + "s") for o, n in top]).replace("a oven", "an oven") if top else ""


def _scene_sentence(place: str, objects: Mapping[str, int], peak: int, n_people: int) -> str:
    where = f"In the {place}, " if place else ""
    if n_people == 0:
        text = f"{where}no one was seen."
        return text[0].upper() + text[1:]
    seen = f"up to {_people(peak)} {'was' if peak == 1 else 'were'} in view at once" if n_people > peak else f"{_people(peak)} {'was' if peak == 1 else 'were'} in view"
    around = _objects_text(objects)
    text = f"{where}{seen}{f', with {around} around' if around else ''}."
    return text[0].upper() + text[1:]


def summarize_scene(tracks: Sequence[PersonTrack], start_sec: float, end_sec: float, *, place: str = "",
                    objects: Mapping[str, int] | None = None) -> dict[str, Any]:
    """One paragraph for `(start_sec, end_sec]`. Reads nothing that happened after `end_sec`."""
    people = [p for t in tracks if (p := describe_person(t, start_sec, end_sec))]
    ids = {p["track_id"] for p in people}
    in_view = Counter(round(t, 3) for tr in tracks if tr.track_id in ids for t in set(tr.times) if _inside(t, start_sec, end_sec))
    peak = max(in_view.values(), default=len(people))
    place, objects = clean_place(place), dict(objects or {})
    return {
        "start_sec": round(start_sec, 2), "end_sec": round(end_sec, 2),
        "text": " ".join([_scene_sentence(place, objects, peak, len(people)), *_people_sentences(people)]),
        "place": place, "objects": objects, "n_people": len(people), "peak_people": peak if people else 0,
        "people": [{k: p[k] for k in ("track_id", "actions", "spot", "last_caption")} for p in people],
    }
