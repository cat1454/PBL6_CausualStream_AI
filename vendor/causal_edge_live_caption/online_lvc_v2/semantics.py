"""Disentangled Action-Semantic Lexicons (64 Core Verbs + 96 Core Objects) & Train-Only BoW.

Provides dense, structured visual supervision directly into the Causal 2+1D backbone so visual
features separate "what action" (`verb_head`) from "which object/zone" (`object_head`) before
autoregressive BPE decoding. Zero test-set leakage.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import torch

_TOKEN_RE = re.compile(r"[a-z]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "in", "on", "at", "to", "of", "for", "with", "from", "by", "into",
        "onto", "out", "up", "down", "off", "over", "under", "near", "around",
        "and", "or", "while", "then", "that", "this", "these", "those", "it",
        "its", "his", "her", "their", "some", "there", "here", "one", "two",
        "very", "just", "seen", "shows", "showing", "video", "clip", "camera",
    }
)

# 64 universal physical & daily-activity verbs (surveillance, cafe, kitchen, assembly)
CORE_VERBS: tuple[str, ...] = (
    "stand", "walk", "sit", "hold", "carry", "reach", "pick", "put",
    "place", "move", "open", "close", "pour", "fill", "drink", "eat",
    "talk", "speak", "look", "turn", "bend", "lean", "point", "wave",
    "pass", "hand", "give", "take", "grab", "push", "pull", "lift",
    "drop", "throw", "wash", "rinse", "wipe", "clean", "dry", "stir",
    "cut", "slice", "cook", "prepare", "serve", "arrange", "adjust", "fix",
    "use", "type", "write", "read", "check", "touch", "press", "run",
    "enter", "exit", "cross", "wait", "kneel", "crouch", "shake", "mix",
)

# 96 universal physical objects, people roles, and indoor/outdoor zones
CORE_OBJECTS: tuple[str, ...] = (
    "person", "man", "woman", "people", "customer", "staff", "hand", "head",
    "cup", "mug", "glass", "bottle", "bowl", "plate", "dish", "tray",
    "pot", "pan", "kettle", "pitcher", "spoon", "fork", "knife", "utensil",
    "coffee", "drink", "water", "milk", "food", "bread", "fruit", "egg",
    "table", "counter", "desk", "chair", "stool", "bench", "sofa", "bed",
    "shelf", "cabinet", "drawer", "fridge", "sink", "stove", "oven", "machine",
    "door", "window", "wall", "floor", "stairs", "hallway", "corridor", "room",
    "kitchen", "cafe", "shop", "office", "street", "road", "sidewalk", "parking",
    "car", "vehicle", "bike", "truck", "bag", "backpack", "purse", "box",
    "package", "basket", "bin", "phone", "laptop", "computer", "screen", "paper",
    "book", "notebook", "pen", "cloth", "towel", "napkin", "rag", "broom",
    "tool", "part", "leg", "pin", "lid", "cap", "container", "jar",
)

# Actor / body nouns (0..7) and broad architectural room/zone nouns that should not fail strict prop checks
GENERIC_ACTOR_OBJECT_INDICES: frozenset[int] = frozenset(range(8))
BROAD_SCENE_OBJECT_NAMES: frozenset[str] = frozenset(
    {"wall", "floor", "window", "hallway", "corridor", "room", "cafe", "shop", "office", "street", "road", "sidewalk"}
)

# Compact morphological surface-form -> canonical index maps (0 external NLP packages)
_VERB_ALIASES: dict[str, str] = {
    "stands": "stand", "standing": "stand", "stood": "stand",
    "walks": "walk", "walking": "walk", "walked": "walk",
    "sits": "sit", "sitting": "sit", "sat": "sit", "seated": "sit",
    "holds": "hold", "holding": "hold", "held": "hold",
    "carries": "carry", "carrying": "carry", "carried": "carry",
    "reaches": "reach", "reaching": "reach", "reached": "reach",
    "picks": "pick", "picking": "pick", "picked": "pick",
    "puts": "put", "putting": "put", "insert": "put", "inserts": "put", "inserting": "put", "inserted": "put",
    "load": "put", "loads": "put", "loading": "put", "loaded": "put",
    "places": "place", "placing": "place", "placed": "place", "set": "place", "sets": "place", "setting": "place",
    "moves": "move", "moving": "move", "moved": "move", "slide": "move", "slides": "move", "sliding": "move", "slid": "move",
    "opens": "open", "opening": "open", "opened": "open",
    "closes": "close", "closing": "close", "closed": "close", "shut": "close", "shutting": "close",
    "pours": "pour", "pouring": "pour", "poured": "pour",
    "fills": "fill", "filling": "fill", "filled": "fill",
    "drinks": "drink", "drinking": "drink", "drank": "drink", "sip": "drink", "sipping": "drink",
    "eats": "eat", "eating": "eat", "ate": "eat",
    "talks": "talk", "talking": "talk", "talked": "talk", "chat": "talk", "chatting": "talk",
    "speaks": "speak", "speaking": "speak", "spoke": "speak",
    "looks": "look", "looking": "look", "looked": "look", "watch": "look", "watching": "look",
    "turns": "turn", "turning": "turn", "turned": "turn",
    "bends": "bend", "bending": "bend", "bent": "bend",
    "leans": "lean", "leaning": "lean", "leaned": "lean",
    "points": "point", "pointing": "point", "pointed": "point",
    "waves": "wave", "waving": "wave", "waved": "wave",
    "passes": "pass", "passing": "pass", "passed": "pass",
    "hands": "hand", "handing": "hand", "handed": "hand",
    "gives": "give", "giving": "give", "gave": "give",
    "takes": "take", "taking": "take", "took": "take", "unload": "take", "unloads": "take", "unloading": "take", "unloaded": "take",
    "grabs": "grab", "grabbing": "grab", "grabbed": "grab",
    "pushes": "push", "pushing": "push", "pushed": "push",
    "pulls": "pull", "pulling": "pull", "pulled": "pull",
    "lifts": "lift", "lifting": "lift", "lifted": "lift", "raises": "lift", "raising": "lift",
    "drops": "drop", "dropping": "drop", "dropped": "drop",
    "throws": "throw", "throwing": "throw", "threw": "throw", "toss": "throw", "tossing": "throw",
    "washes": "wash", "washing": "wash", "washed": "wash",
    "rinses": "rinse", "rinsing": "rinse", "rinsed": "rinse",
    "wipes": "wipe", "wiping": "wipe", "wiped": "wipe",
    "cleans": "clean", "cleaning": "clean", "cleaned": "clean",
    "dries": "dry", "drying": "dry", "dried": "dry",
    "stirs": "stir", "stirring": "stir", "stirred": "stir",
    "cuts": "cut", "cutting": "cut", "chop": "cut", "chopping": "cut",
    "slices": "slice", "slicing": "slice", "sliced": "slice",
    "cooks": "cook", "cooking": "cook", "cooked": "cook", "fries": "cook", "frying": "cook",
    "prepares": "prepare", "preparing": "prepare", "prepared": "prepare", "makes": "prepare", "making": "prepare",
    "serves": "serve", "serving": "serve", "served": "serve",
    "arranges": "arrange", "arranging": "arrange", "arranged": "arrange",
    "align": "arrange", "aligns": "arrange", "aligning": "arrange", "aligned": "arrange",
    "adjusts": "adjust", "adjusting": "adjust", "adjusted": "adjust",
    "fixes": "fix", "fixing": "fix", "fixed": "fix",
    "attach": "fix", "attaches": "fix", "attaching": "fix", "attached": "fix",
    "assemble": "fix", "assembles": "fix", "assembling": "fix", "assembled": "fix",
    "uses": "use", "using": "use", "used": "use", "operates": "use", "operating": "use",
    "types": "type", "typing": "type", "typed": "type",
    "writes": "write", "writing": "write", "wrote": "write",
    "reads": "read", "reading": "read",
    "checks": "check", "checking": "check", "checked": "check", "inspect": "check", "inspecting": "check",
    "touches": "touch", "touching": "touch", "touched": "touch",
    "presses": "press", "pressing": "press", "pressed": "press",
    "runs": "run", "running": "run", "ran": "run", "jog": "run", "jogging": "run",
    "enters": "enter", "entering": "enter", "entered": "enter",
    "exits": "exit", "exiting": "exit", "exited": "exit", "leave": "exit", "leaving": "exit",
    "crosses": "cross", "crossing": "cross", "crossed": "cross",
    "waits": "wait", "waiting": "wait", "waited": "wait",
    "kneels": "kneel", "kneeling": "kneel", "knelt": "kneel",
    "crouches": "crouch", "crouching": "crouch", "crouched": "crouch", "squat": "crouch", "squatting": "crouch",
    "shakes": "shake", "shaking": "shake", "shook": "shake",
    "mixes": "mix", "mixing": "mix", "mixed": "mix",
}

_OBJECT_ALIASES: dict[str, str] = {
    "men": "man", "guy": "man", "boy": "man",
    "women": "woman", "lady": "woman", "girl": "woman",
    "persons": "person", "individuals": "people", "customers": "customer",
    "worker": "staff", "barista": "staff", "employee": "staff", "server": "staff", "cashier": "staff",
    "hands": "hand", "cups": "cup", "mugs": "mug", "glasses": "glass", "bottles": "bottle",
    "bowls": "bowl", "plates": "plate", "dishes": "dish", "trays": "tray",
    "pots": "pot", "pans": "pan", "kettles": "kettle", "pitchers": "pitcher",
    "spoons": "spoon", "forks": "fork", "knives": "knife", "utensils": "utensil",
    "tea": "drink", "espresso": "coffee", "drinks": "drink", "beverage": "drink",
    "eggs": "egg", "tables": "table", "counters": "counter", "bar": "counter",
    "desks": "desk", "chairs": "chair", "stools": "stool", "benches": "bench",
    "couch": "sofa", "shelves": "shelf", "cabinets": "cabinet", "cupboard": "cabinet",
    "drawers": "drawer", "refrigerator": "fridge", "doors": "door", "windows": "window",
    "walls": "wall", "steps": "stairs", "store": "shop", "cars": "car", "vehicles": "vehicle",
    "bicycle": "bike", "motorcycle": "bike", "trucks": "truck", "bags": "bag",
    "backpacks": "backpack", "purses": "purse", "boxes": "box", "packages": "package",
    "baskets": "basket", "trash": "bin", "cellphone": "phone", "smartphone": "phone",
    "mobile": "phone", "phones": "phone", "laptops": "laptop", "computers": "computer",
    "monitor": "screen", "tv": "screen", "papers": "paper", "menu": "paper", "receipt": "paper",
    "books": "book", "notebooks": "notebook", "pens": "pen", "towels": "towel",
    "napkins": "napkin", "rags": "rag", "tools": "tool", "parts": "part", "piece": "part",
    "legs": "leg", "pins": "pin", "dowel": "pin", "screw": "pin", "lids": "lid",
    "caps": "cap", "containers": "container", "jars": "jar",
    "sandwich": "food", "meal": "food", "snack": "food", "snacks": "food",
    "juice": "drink", "soda": "drink",
}

VERB_TO_IDX: dict[str, int] = {v: i for i, v in enumerate(CORE_VERBS)}
for _surf, _canon in _VERB_ALIASES.items():
    if _canon in VERB_TO_IDX:
        VERB_TO_IDX[_surf] = VERB_TO_IDX[_canon]

OBJECT_TO_IDX: dict[str, int] = {o: i for i, o in enumerate(CORE_OBJECTS)}
for _surf, _canon in _OBJECT_ALIASES.items():
    if _canon in OBJECT_TO_IDX:
        OBJECT_TO_IDX[_surf] = OBJECT_TO_IDX[_canon]


def _extract_alpha_tokens(sentence: str) -> list[str]:
    return _TOKEN_RE.findall(str(sentence).lower())


# Articles/possessives: a following verb surface (even `-ing`) reads as noun/adjective ("the setting").
_ARTICLE_PREV: frozenset[str] = frozenset(
    {"a", "an", "the", "his", "her", "their", "its", "my", "your", "our", "s", "this", "these", "those"}
)
# Pre-modifiers after which a non-`-ing` verb surface reads as adjective/noun ("a very clean", "with closed").
_NOUN_CONTEXT_PREV: frozenset[str] = _ARTICLE_PREV | frozenset(
    {"some", "every", "with", "very", "so", "too", "more", "most", "wide", "half"}
)
# Words that are both a Core Verb surface and a common noun ("his hands" vs "hands a cup").
_DUAL_POS_WORDS: frozenset[str] = frozenset(
    {
        "hand", "hands", "drink", "drinks", "watch", "watches", "set", "sets",
        "point", "points", "type", "types", "leaves",
    }
)
_DUAL_NOUN_PREV: frozenset[str] = _NOUN_CONTEXT_PREV | frozenset(
    {
        "both", "each", "one", "two", "three", "other", "left", "right", "own",
        "of", "in", "on", "by", "from", "under", "over", "into", "green", "dry", "fallen",
    }
)
_VERB_SUBJECT_PREV: frozenset[str] = frozenset(
    {
        "he", "she", "they", "who", "that", "it", "we", "i", "you", "someone", "somebody", "everyone",
        "and", "then", "to", "also", "now", "is", "are", "was", "were", "be",
        "chef", "cook", "member", "child", "kid", "baby",
        "person", "persons", "man", "men", "woman", "women", "people", "customer", "customers",
        "staff", "worker", "workers", "barista", "employee", "server", "cashier", "guy", "boy", "girl", "lady",
        "others", "all", "individual", "player", "players", "athlete", "coach", "host", "bartender", "waiter",
        "waitress", "crowd", "audience", "mother", "father", "mom", "dad", "teen", "children", "kids",
    }
)
# Tokens right after a dual word that signal a verb reading ("hands a cup", "points at", "sets aside").
_DUAL_VERB_NEXT: frozenset[str] = _ARTICLE_PREV | frozenset(
    {"it", "them", "him", "some", "at", "to", "up", "down", "aside", "over", "out", "away", "back"}
)
# `-ing` participles that legitimately modify a person noun ("a standing man").
_POSTURE_PARTICIPLES: frozenset[str] = frozenset(
    {"standing", "sitting", "walking", "waiting", "leaning", "kneeling", "crouching", "running", "seated"}
)
_PUT_FORMS: frozenset[str] = frozenset({"put", "puts", "putting"})
_PUT_IN_PARTICLES: frozenset[str] = frozenset({"in", "into", "inside"})
_PUT_ON_PARTICLES: frozenset[str] = frozenset({"on", "onto", "down"})
_CLAUSE_BREAKS: frozenset[str] = frozenset({"and", "then", "while", "but", "as", "before", "after", "so", "or"})
_PUT_PARTICLE_WINDOW = 4
_MIN_LEMMA_LEN = 3
_ES_SIBILANT_ENDINGS: tuple[str, ...] = ("s", "x", "z", "ch", "sh", "o")
_LEMMA_STOPLIST: frozenset[str] = frozenset({"spokes"})


def _lemma_candidates(tok: str) -> list[str]:
    """Regular English inflection stripping (-s/-es/-ies, -ed/-ied, -ing, doubled consonants)."""
    if tok in _LEMMA_STOPLIST or tok.endswith("ings"):
        return []
    cands: list[str] = []
    if tok.endswith(("ies", "ied")):
        cands.append(tok[:-3] + "y")
    if tok.endswith("es") and tok[:-2].endswith(_ES_SIBILANT_ENDINGS):
        cands.append(tok[:-2])
    if tok.endswith("s") and not tok.endswith("ss"):
        cands.append(tok[:-1])
    for suffix in ("ed", "ing"):
        if tok.endswith(suffix):
            stem = tok[: -len(suffix)]
            cands.extend([stem, stem + "e"])
            if len(stem) >= 2 and stem[-1] == stem[-2]:
                cands.append(stem[:-1])
    return [c for c in cands if len(c) >= _MIN_LEMMA_LEN]


def _lookup_verb(tok: str) -> int | None:
    idx = VERB_TO_IDX.get(tok)
    if idx is not None:
        return idx
    for cand in _lemma_candidates(tok):
        idx = VERB_TO_IDX.get(cand)
        if idx is not None:
            return idx
    return None


def _is_dual_verb_reading(prev: str, nxt: str) -> bool:
    """Verb reading for noun/verb homographs: subject or adverb before, or an object/particle after."""
    if prev in _VERB_SUBJECT_PREV or prev.endswith("ly"):
        return True
    if prev in _DUAL_NOUN_PREV or (prev and _lookup_verb(prev) is not None):
        return False
    return nxt in _DUAL_VERB_NEXT or nxt in OBJECT_TO_IDX


def _is_verb_reading(tokens: list[str], i: int) -> bool:
    """Decide whether `tokens[i]` (a verb surface form) is used as a verb in context."""
    tok = tokens[i]
    prev = tokens[i - 1] if i > 0 else ""
    if tok in _DUAL_POS_WORDS:
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        return _is_dual_verb_reading(prev, nxt)
    if tok.endswith("ing"):
        return tok in _POSTURE_PARTICIPLES or prev not in _ARTICLE_PREV
    return prev not in _NOUN_CONTEXT_PREV


def _resolve_put_particle(tokens: list[str], i: int) -> str:
    """Map `put ... in` -> `put` and `put ... on/onto/down` -> `place` within the same short clause."""
    for nxt in tokens[i + 1 : i + 1 + _PUT_PARTICLE_WINDOW]:
        if nxt in _PUT_IN_PARTICLES:
            return "put"
        if nxt in _PUT_ON_PARTICLES:
            return "place"
        if nxt in _CLAUSE_BREAKS or _lookup_verb(nxt) is not None:
            break
    return "put"


def _verb_indices(tokens: list[str]) -> set[int]:
    found: set[int] = set()
    for i, tok in enumerate(tokens):
        idx = _lookup_verb(tok)
        if idx is None or not _is_verb_reading(tokens, i):
            continue
        if tok in _PUT_FORMS:
            idx = VERB_TO_IDX[_resolve_put_particle(tokens, i)]
        found.add(idx)
    return found


def encode_verb_targets(sentences: Sequence[str | None]) -> torch.Tensor:
    """Multi-hot `(B, 64)` Core Verb targets (POS-aware, lemmatized, phrasal `gets into/out`, `put on/in`)."""
    mat = torch.zeros((len(sentences), len(CORE_VERBS)), dtype=torch.float32)
    enter_idx = VERB_TO_IDX["enter"]
    exit_idx = VERB_TO_IDX["exit"]
    for bi, s in enumerate(sentences):
        if not s:
            continue
        low = str(s).lower()
        if "gets into" in low or "getting into" in low or "got into" in low:
            mat[bi, enter_idx] = 1.0
        if "gets out" in low or "getting out" in low or "got out" in low or "stepping out" in low:
            mat[bi, exit_idx] = 1.0
        for idx in _verb_indices(_extract_alpha_tokens(low)):
            mat[bi, idx] = 1.0
    return mat


def encode_object_targets(sentences: Sequence[str | None]) -> torch.Tensor:
    """Multi-hot `(B, 96)` Core Object / Scene Zone targets (dual words like `hands` only as nouns)."""
    mat = torch.zeros((len(sentences), len(CORE_OBJECTS)), dtype=torch.float32)
    for bi, s in enumerate(sentences):
        if not s:
            continue
        tokens = _extract_alpha_tokens(s)
        for i, tok in enumerate(tokens):
            idx = OBJECT_TO_IDX.get(tok)
            if idx is None:
                continue
            if tok in _DUAL_POS_WORDS and _is_verb_reading(tokens, i):
                continue
            mat[bi, idx] = 1.0
    return mat


def build_train_bow_lookup(train_sentences: Iterable[str], bow_size: int = 512) -> dict[str, int]:
    """Fit content-word Visual BoW lookup strictly on training sentences (zero leakage)."""
    cnt: Counter[str] = Counter()
    for s in train_sentences:
        for tok in _extract_alpha_tokens(s):
            if len(tok) >= 3 and tok not in _STOPWORDS:
                cnt[tok] += 1
    top_words = [w for w, _ in cnt.most_common(bow_size)]
    return {w: i for i, w in enumerate(top_words)}


def encode_bow_targets(
    sentences: Sequence[str | None],
    bow_lookup: dict[str, int],
    bow_size: int = 512,
) -> torch.Tensor:
    """Multi-hot `(B, bow_size)` target tensor for Visual BoW."""
    mat = torch.zeros((len(sentences), bow_size), dtype=torch.float32)
    if bow_size <= 0 or not bow_lookup:
        return mat
    for bi, s in enumerate(sentences):
        if not s:
            continue
        for tok in _extract_alpha_tokens(s):
            idx = bow_lookup.get(tok)
            if idx is not None and idx < bow_size:
                mat[bi, idx] = 1.0
    return mat


def infer_input_mode(dataset_name: str, source: str = "") -> int:
    """Route dataset & camera geometry to Dual-Path `input_mode`: `0=full_frame`, `1=person_crop`.

    Wide surveillance / overhead scenes (`meva`, `mpii`, `epfl`, `uca_*`, `charades_*`) route to
    `0` (`full_frame` with 2D-NMS Motion-ROI), whereas tight person crops & close-up assembly
    (`cafe_*`, `person_crop`, `ikea`, `breakfast_*`, `epic_*`) route to `1`. Calling
    `infer_input_mode("fixed_camera")` without `source` returns `1` for backwards compatibility.
    """
    src = str(source or "").strip().lower()
    if src in {"meva", "mpii", "epfl"}:
        return 0
    if src in {"ikea", "cafe", "person_crop", "cafe_crop"}:
        return 1

    ds = str(dataset_name or "").strip().lower()
    if ds in {"meva", "mpii", "epfl"} or ds.startswith("meva_"):
        return 0
    if ds in {
        "cafe_public_teacher_020",
        "breakfast_actions_020",
        "epic_kitchens100_020",
        "fixed_camera",
        "person_crop",
        "cafe_crop",
        "ikea",
    } or ds.startswith(("cafe_", "fixed_camera", "breakfast", "epic_", "ikea_")):
        return 1
    return 0


_CRIME_HALLUCINATION_WORDS: frozenset[str] = frozenset(
    {
        "gun", "guns", "pistol", "rifle", "firearm", "weapon", "weapons",
        "knife", "knives", "sword", "dagger",
        "shoot", "shoots", "shooting", "shot", "stab", "stabs", "stabbing", "stabbed",
        "robbery", "robber", "robbers", "robbing", "shoplift", "shoplifting", "burglar", "burglary",
        "steal", "steals", "stealing", "stole", "stolen", "theft", "thief",
        "explosion", "explode", "explodes", "exploded", "bomb", "arson", "burning",
        "assault", "assaults", "assaulting", "attack", "attacks", "attacking", "attacked",
        "fight", "fights", "fighting", "beat", "beats", "beating",
        "punch", "punches", "punching", "punched", "kick", "kicking",
        "arrest", "arrests", "arrested", "arresting", "police", "cop", "cops", "officer",
        "kill", "kills", "killed", "killing", "dead", "corpse", "blood", "murder",
        "vandalism", "vandal", "smash", "smashes", "smashing", "crash", "crashes", "crashed", "accident",
    }
)

_OOD_DEMO_DRIFT_WORDS: frozenset[str] = frozenset(
    {
        "awakens", "awaken", "wakes", "pillow", "blanket", "bedroom",
        "shower", "bathroom", "toothbrush", "medicine", "undressing",
    }
)

_CLAUSE_SPLIT_RE = re.compile(
    r",\s+(?:then|before|after|and\s+then|while\s+also|lifting\s+and|turning\s+pages)\b|;\s+",
    flags=re.IGNORECASE,
)


NARRATOR_DRIFT_PHRASES: tuple[str, ...] = (
    "speaking to the camera",
    "talking to the camera",
    "speaks to the camera",
    "talks to the camera",
    "talking about",
    "talks about",
    "speaking about",
    "speaks about",
    "is seen speaking",
    "is seen talking",
    "seen speaking to",
    "seen talking to",
    "in front of a camera",
    "into the camera",
    "at the camera",
    "of the camera",
    "from the camera",
    "behind the camera",
    "leads into",
    "cuts to",
    "several shots of",
    "clips of",
    "montage of",
    "on the screen",
    "title screen",
    "credits",
    "text appears",
    "in a gym",
    "playing a",
    "on a stage",
    "audience",
)

_DIRECTIONAL_ACTION_WORDS: frozenset[str] = frozenset(
    {
        "walk", "walks", "walking", "walked",
        "enter", "enters", "entering", "entered",
        "exit", "exits", "exiting", "exited", "leave", "leaves", "leaving",
        "pick", "picks", "picking", "picked", "grab", "grabs", "grabbing", "take", "takes", "taking",
        "put", "puts", "putting", "place", "places", "placing", "set", "sets", "setting",
        "lift", "lifts", "lifting", "raise", "raises", "raising", "lower", "lowers", "lowering",
        "drop", "drops", "dropping", "open", "opens", "opening", "close", "closes", "closing",
        "pour", "pours", "pouring", "fill", "fills", "filling",
        "turn", "turns", "turning", "bend", "bends", "bending", "lean", "leans", "leaning",
        "reach", "reaches", "reaching", "carry", "carries", "carrying", "move", "moves", "moving",
        "slide", "slides", "sliding", "insert", "inserts", "inserting", "attach", "attaches", "attaching",
        "hand", "hands", "handing", "give", "gives", "giving", "pass", "passes", "passing",
    }
)

_DIRECTIONAL_PHRASES: tuple[str, ...] = (
    "stands up",
    "stand up",
    "standing up",
    "sits down",
    "sit down",
    "sitting down",
    "gets into",
    "gets out",
)


_REVERSIBLE_PHRASE_PAIRS: tuple[tuple[str, str], ...] = (
    ("bending and sitting down", "rising and standing up"),
    ("rising and standing up", "bending and sitting down"),
    ("sitting down on", "standing up from"),
    ("standing up from", "sitting down on"),
    ("sits down on", "stands up from"),
    ("stands up from", "sits down on"),
    ("sitting down", "standing up"),
    ("standing up", "sitting down"),
    ("sits down", "stands up"),
    ("stands up", "sits down"),
    ("sit down", "stand up"),
    ("stand up", "sit down"),
    ("gets into", "gets out of"),
    ("gets out of", "gets into"),
    ("getting into", "stepping out of"),
    ("stepping out of", "getting into"),
    ("walks into", "walks out of"),
    ("walks out of", "walks into"),
    ("walking in through", "walking out through"),
    ("walking out through", "walking in through"),
    ("walking into", "walking out of"),
    ("walking out of", "walking into"),
    ("enters through", "exits through"),
    ("exits through", "enters through"),
    ("enters the", "exits the"),
    ("exits the", "enters the"),
    ("picks up", "puts down"),
    ("puts down", "picks up"),
    ("sets down", "picks up"),
    ("picking up", "putting down"),
    ("putting down", "picking up"),
    ("setting down", "picking up"),
    ("bending to pick up", "setting down"),
    ("loads an object into", "takes an object out of"),
    ("takes an object out of", "loads an object into"),
    ("takes an item out of", "puts an item into"),
    ("puts an item into", "takes an item out of"),
    ("takes an item out", "puts an item in"),
    ("puts an item in", "takes an item out"),
    ("taking an item out of", "loading an item into"),
    ("loading an item into", "taking an item out of"),
    ("takes off", "puts on"),
    ("puts on", "takes off"),
    ("opens an", "closes an"),
    ("closes an", "opens an"),
    ("opens something", "closes something"),
    ("closes something", "opens something"),
    ("opens a", "closes a"),
    ("closes a", "opens a"),
    ("opens the", "closes the"),
    ("closes the", "opens the"),
    ("opening a", "closing a"),
    ("closing a", "opening a"),
    ("opening the", "closing the"),
    ("closing the", "opening the"),
)

_KINEMATIC_SYMMETRIC_KEYWORDS: tuple[str, ...] = (
    "opens a", "closes a", "opens the", "closes the",
    "opening a", "closing a", "opening the", "closing the",
    "sits down", "stands up", "sit down", "stand up",
    "sitting down", "standing up",
    "picks up", "puts down", "sets down",
    "picking up", "putting down", "setting down",
    "takes off", "puts on",
    # Container in/out hand actions (strict CSG-389: take_out -> put_in 70% for exp-013).
    "opens something", "closes something",
    "takes an item out", "puts an item in",
    "takes an object out of", "loads an object into",
)
_LOCOMOTION_OR_GRAVITY_BAN: frozenset[str] = frozenset(
    {
        "walk", "walks", "walking", "walked", "enter", "enters", "entering", "entered",
        "exit", "exits", "exiting", "exited", "leave", "leaves", "leaving",
        "run", "runs", "running", "carry", "carries", "carrying",
        "pour", "pours", "pouring", "drop", "drops", "dropping", "throw", "throws", "throwing",
    }
)


def is_kinematic_reversible(sentence: str | None) -> bool:
    """Return True ONLY for hand/door/posture actions that remain physically plausible under pixel time-flip."""
    if not sentence:
        return False
    low = str(sentence).strip().lower()
    toks = set(_extract_alpha_tokens(low))
    if toks & _LOCOMOTION_OR_GRAVITY_BAN:
        return False
    if re.match(r"^(a person |the person )puts (a [a-z ]+|an [a-z ]+|the [a-z ]+) down\.?$", low):
        return True
    return any(kw in low for kw in _KINEMATIC_SYMMETRIC_KEYWORDS)


def flip_directional_caption(sentence: str | None) -> str | None:
    """Convert a physical directional caption into its exact time-reversed antonym, or None if ambiguous."""
    if not sentence:
        return None
    raw = str(sentence).strip()
    if not raw:
        return None
    m_put_down = re.match(
        r"^(A person |The person )puts (a [a-z ]+|an [a-z ]+|the [a-z ]+) down(\.?)$",
        raw,
        flags=re.IGNORECASE,
    )
    if m_put_down:
        subj, obj, dot = m_put_down.group(1), m_put_down.group(2), m_put_down.group(3)
        return f"{subj}picks up {obj}{dot}"

    low = raw.lower()
    for src_p, dst_p in _REVERSIBLE_PHRASE_PAIRS:
        pat = re.compile(r"\b" + re.escape(src_p) + r"\b", flags=re.IGNORECASE)
        if pat.search(low):
            def _match_case(m: re.Match[str], _dst: str = dst_p) -> str:
                orig = m.group(0)
                if orig[0].isupper():
                    return _dst[0].upper() + _dst[1:]
                return _dst

            flipped = pat.sub(_match_case, raw, count=1)
            if flipped.lower() != low:
                return flipped
    return None


def has_directional_action(sentence: str | None) -> bool:
    """Return True when caption describes a genuinely time-asymmetric / directional action."""
    if not sentence:
        return False
    low = str(sentence).strip().lower()
    if any(p in low for p in _DIRECTIONAL_PHRASES):
        return True
    toks = _extract_alpha_tokens(low)
    return any(t in _DIRECTIONAL_ACTION_WORDS for t in toks)


def has_narrator_drift(sentence: str | None) -> bool:
    """Return True if caption contains edited-video narrator / camera-addressing boilerplate."""
    if not sentence:
        return False
    low = str(sentence).strip().lower()
    return any(phrase in low for phrase in NARRATOR_DRIFT_PHRASES)


def is_safe_civilian_caption(sentence: str | None) -> bool:
    """Return True if caption contains zero violent/weapon/crime anomaly words and zero narrator drift."""
    if not sentence:
        return True
    if has_narrator_drift(sentence):
        return False
    toks = _extract_alpha_tokens(sentence)
    return not any(t in _CRIME_HALLUCINATION_WORDS for t in toks)


def simplify_primary_action_clause(sentence: str) -> str:
    """Extract the grounded primary action clause from dense multi-clause teacher captions.

    Uses strictly prefix tokens already present in the training label (zero invented words) to
    prevent memorizing 18-word secondary clauses across small person-crop overlays.
    """
    raw = str(sentence or "").strip()
    if not raw:
        return raw
    parts = _CLAUSE_SPLIT_RE.split(raw, maxsplit=1)
    head = parts[0].strip().rstrip(",;:")
    words = head.split()
    if len(words) < 3:
        return raw
    if not head.endswith(".") and raw.endswith("."):
        head = head + "."
    return head


_KITCHEN_OBJ_PHRASE: dict[str, str] = {
    "cup": "a cup",
    "glass": "a glass",
    "bottle": "a bottle",
    "bowl": "a bowl",
    "salad_bowl": "a bowl",
    "plate": "a plate",
    "pot": "a pot",
    "pan": "a pan",
    "lid": "a lid",
    "jar": "a jar",
    "sponge": "a sponge",
    "towel": "a towel",
    "knife": "a knife",
    "spoon": "a spoon",
    "fork": "a fork",
    "spatula": "a utensil",
    "box": "a box",
    "water-kettle": "a kettle",
    "teapot": "a kettle",
    "carafe": "a pitcher",
    "fridge": "the fridge",
    "cupboard": "a cabinet",
    "recipe": "a paper",
}


def build_kitchen_action_captions(action: str, raw_objects: Sequence[str]) -> tuple[list[str], list[str]]:
    """Build `[participial_crop_caption, third_person_caption]` strictly from verified human labels."""
    act = str(action or "").strip().lower()
    mapped: list[str] = []
    clean_keys: list[str] = []
    for o in raw_objects:
        k = str(o).strip().lower()
        if k in _KITCHEN_OBJ_PHRASE and _KITCHEN_OBJ_PHRASE[k] not in mapped:
            mapped.append(_KITCHEN_OBJ_PHRASE[k])
            clean_keys.append(k)
    obj_phrase = mapped[0] if mapped else ""
    it = obj_phrase or "an item"

    if act == "wait":
        return ["Standing beside the counter.", "A person stands beside the counter."], clean_keys
    if act == "squat":
        return ["Bending down beside the cabinet.", "A person crouches down."], clean_keys
    if act == "enter":
        return ["Walking into the room.", "A person enters the room."], clean_keys
    if act == "wash":
        if obj_phrase:
            return [f"Washing {obj_phrase} at the sink.", f"A person washes {obj_phrase} at the sink."], clean_keys
        return ["Handling an item at the sink.", "A person washes an item at the sink."], clean_keys
    if act == "dry":
        if "towel" in clean_keys and len(clean_keys) == 1:
            return ["Drying hands with a towel.", "A person dries an item with a towel."], clean_keys
        return [f"Drying {it} at the counter.", f"A person dries {it}."], clean_keys
    if act == "clean":
        if "sponge" in clean_keys:
            return ["Wiping the counter with a sponge.", "A person cleans the counter with a sponge."], clean_keys
        return ["Wiping the counter.", "A person cleans a surface or item."], clean_keys
    if act == "hold":
        return [f"Standing and holding {it}.", f"A person holds {it}."], clean_keys
    if act in {"grab", "take out"}:
        return [f"Picking up {it} at the counter.", f"A person picks up {it}."], clean_keys
    if act in {"put", "put on", "put in"}:
        return [f"Setting {it} down on the counter.", f"A person puts {it} down."], clean_keys
    if act == "take lid":
        return ["Lifting a lid at the counter.", "A person takes off a lid."], clean_keys
    if act == "put lid":
        return ["Placing a lid on a pot.", "A person puts on a lid."], clean_keys
    if act == "move":
        return [f"Handling and moving {it} on the counter.", f"A person moves {it}."], clean_keys
    if act == "carry":
        return [f"Walking past the counter carrying {it}.", f"A person carries {it}."], clean_keys
    if act in {"open", "screw open"}:
        return [f"Opening {it}.", f"A person opens {it}."], clean_keys
    if act in {"close", "screw close"}:
        return [f"Closing {it}.", f"A person closes {it}."], clean_keys
    if act in {"pour", "fill"}:
        if obj_phrase:
            return [f"Pouring into {obj_phrase} at the counter.", f"A person pours with {obj_phrase}."], clean_keys
        return ["Pouring at the counter.", "A person pours."], clean_keys
    if act in {"stir", "shake"}:
        verb_ing = "Stirring" if act == "stir" else "Shaking"
        verb_3p = "stirs" if act == "stir" else "shakes"
        return [f"{verb_ing} {it} at the counter.", f"A person {verb_3p} {it}."], clean_keys
    if act in {"cut", "cut apart", "slice"}:
        return ["Looking down while cutting on the counter.", "A person cuts food on the counter."], clean_keys
    if act in {"touch", "press"}:
        return ["Reaching forward with one hand at the counter.", "A person reaches toward the counter."], clean_keys
    if act == "read":
        return ["Standing and looking down at the counter.", "A person reads at the counter."], clean_keys
    if act == "throw in garbage":
        return ["Dropping an item into a bin.", "A person puts an item into a bin."], clean_keys
    return [f"Handling {it} at the counter.", f"A person moves {it}."], clean_keys


_UNCONDITIONAL_HAZARD_WORDS: frozenset[str] = (
    _CRIME_HALLUCINATION_WORDS - {"knife", "knives"}
) | _OOD_DEMO_DRIFT_WORDS

_UCA_ACTOR_COLOR_PREFIX_RE = re.compile(
    r"^(?:the|a)\s+(?:man|woman|person|guy|lady|boy|girl)\s+in\s+(?:the\s+|a\s+)?"
    r"(?:black|red|white|blue|gray|grey|green|yellow|brown|dark|light| plaid|striped)"
    r"(?:\s+(?:and\s+[a-z]+\s+)?(?:shirt|clothes|clothing|jacket|coat|hoodie|top|hat|cap|dress|pants|shorts|vest))?\s+",
    flags=re.IGNORECASE,
)
_CROWD_PERSON_THEY_RE = re.compile(r"^(?:a\s+|the\s+)?person\s+they\s+", flags=re.IGNORECASE)
_DANGLING_TAIL_RE = re.compile(
    r"(?:\s+(?:and|or|with|at|in|on|to|of|for|from|into|onto|by|near|a|an|the))+$",
    flags=re.IGNORECASE,
)

_FALLBACK_VERB_PHRASE_M0: dict[str, str] = {
    "walk": "walks",
    "stand": "stands",
    "sit": "sits",
    "move": "moves",
    "open": "opens a door",
    "close": "closes a door",
    "take": "takes an item",
    "pick": "picks up an item",
    "grab": "picks up an item",
    "put": "puts an item down",
    "place": "places an item",
    "carry": "carries an item",
    "hold": "holds an item",
    "pour": "pours a drink",
    "fill": "fills a container",
    "drink": "takes a drink",
    "eat": "eats food",
    "wipe": "wipes a surface",
    "clean": "cleans a surface",
    "wash": "washes an item",
    "rinse": "rinses an item",
    "dry": "dries an item",
    "stir": "stirs a container",
    "cut": "cuts food",
    "slice": "slices food",
    "cook": "prepares food",
    "prepare": "prepares an item",
    "serve": "serves an item",
    "talk": "talks",
    "speak": "speaks",
    "look": "looks around",
    "turn": "turns around",
    "bend": "bends down",
    "lean": "leans forward",
    "reach": "reaches forward",
    "enter": "enters the area",
    "exit": "leaves the area",
    "run": "moves quickly",
    "wait": "waits",
}

_FALLBACK_VERB_PHRASE_M1: dict[str, str] = {
    "walk": "Walking in the area",
    "stand": "Standing in place",
    "sit": "Sitting in place",
    "move": "Moving an item",
    "open": "Opening an item",
    "close": "Closing an item",
    "take": "Taking an item",
    "pick": "Picking up an item",
    "grab": "Picking up an item",
    "put": "Putting an item down",
    "place": "Placing an item",
    "carry": "Carrying an item",
    "hold": "Holding an item",
    "pour": "Pouring into a cup",
    "drink": "Drinking from a cup",
    "wipe": "Wiping the surface",
    "clean": "Cleaning the surface",
    "wash": "Washing an item",
    "talk": "Standing and talking",
    "look": "Looking ahead",
    "reach": "Reaching forward",
    "bend": "Bending down",
}

_BPE_GROUNDING_CACHE: dict[tuple[int, int, str, float], dict[str, Any]] = {}


def clean_english_caption(text: str, *, normalize_actor_prefix: bool = True) -> str:
    """Normalize raw BPE English output into grammatical, surveillance-appropriate English."""
    s = re.sub(r"\s+", " ", str(text or "").strip())
    if not s:
        return ""
    if s.lower() == "silence":
        return "silence"

    s = _CROWD_PERSON_THEY_RE.sub("A person ", s)
    s = re.sub(
        r"^A person (take|put|place|open|close|walk|sit|stand|hold|pick|pour|drink|eat|wipe|clean|wash|look|turn|move)\b",
        lambda m: f"A person {m.group(1)}s",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\btook out a few steps\b", "walked a few steps", s, flags=re.IGNORECASE)
    s = re.sub(r"\ba bottle of things\b", "an item", s, flags=re.IGNORECASE)
    if normalize_actor_prefix:
        s = _UCA_ACTOR_COLOR_PREFIX_RE.sub("A person ", s)

    s = s.strip(" ,;:-")
    s = _DANGLING_TAIL_RE.sub("", s).strip(" ,;:-")
    if not s:
        return ""
    if s[0].islower():
        s = s[0].upper() + s[1:]
    if s[-1] not in ".!?":
        s = s + "."
    return s


def build_bpe_grounding_tables(
    vocab: Any,
    device: torch.device,
    *,
    min_obj_prob: float = 0.22,
) -> dict[str, Any]:
    """Precompute and cache pure-tensor BPE word-start indices for hazard and object logit gating."""
    v_len = len(vocab)
    gate_key = round(float(min_obj_prob), 4)
    cache_key = (id(vocab), v_len, str(device), gate_key)
    cached = _BPE_GROUNDING_CACHE.get(cache_key)
    if cached is not None:
        return cached

    id_to_bytes: dict[int, bytes] = getattr(vocab, "id_to_bytes", {})
    safe_words: set[str] = set(CORE_VERBS) | set(CORE_OBJECTS) | set(_VERB_ALIASES) | set(_OBJECT_ALIASES)
    safe_words -= _UNCONDITIONAL_HAZARD_WORDS

    obj_surfaces: dict[int, set[str]] = {}
    for idx, canon in enumerate(CORE_OBJECTS):
        if idx in GENERIC_ACTOR_OBJECT_INDICES or canon in BROAD_SCENE_OBJECT_NAMES:
            continue
        obj_surfaces[idx] = {canon}
    for surf, canon in _OBJECT_ALIASES.items():
        idx = OBJECT_TO_IDX.get(canon)
        if idx is not None and idx in obj_surfaces:
            obj_surfaces[idx].add(surf)

    hazard_tids: list[int] = []
    seen_bpe_obj: dict[int, tuple[int, float]] = {}
    high_scrutiny_objs = {OBJECT_TO_IDX["knife"]: 0.30, OBJECT_TO_IDX["bed"]: 0.38, OBJECT_TO_IDX["stove"]: 0.28}

    for tid in range(260, v_len):
        raw_b = id_to_bytes.get(tid)
        if not raw_b or not raw_b.startswith(b" "):
            continue
        stem = raw_b[1:].decode("utf-8", errors="ignore").lower()
        if len(stem) < 3 or not stem.isalpha():
            continue

        is_haz = stem in _UNCONDITIONAL_HAZARD_WORDS or (
            len(stem) >= 4
            and any(hw.startswith(stem) for hw in _UNCONDITIONAL_HAZARD_WORDS)
            and not any(sw.startswith(stem) for sw in safe_words)
        )
        if is_haz:
            hazard_tids.append(tid)
            continue

        matched_objs: list[int] = []
        for o_idx, s_set in obj_surfaces.items():
            if stem in s_set or (len(stem) >= 4 and any(sf.startswith(stem) for sf in s_set)):
                matched_objs.append(o_idx)
        if len(matched_objs) == 1:
            o_idx = matched_objs[0]
            gate = max(float(min_obj_prob), high_scrutiny_objs.get(o_idx, 0.0))
            seen_bpe_obj[tid] = (o_idx, gate)

    obj_pairs = sorted(seen_bpe_obj.items())
    out = {
        "hazard_ids": torch.tensor(sorted(set(hazard_tids)), dtype=torch.long, device=device),
        "bpe_tids": torch.tensor([p[0] for p in obj_pairs], dtype=torch.long, device=device),
        "obj_indices": torch.tensor([p[1][0] for p in obj_pairs], dtype=torch.long, device=device),
        "obj_gates": torch.tensor([p[1][1] for p in obj_pairs], dtype=torch.float32, device=device),
    }
    _BPE_GROUNDING_CACHE[cache_key] = out
    return out


def score_caption_semantics(
    caption: str,
    verb_probs: Sequence[float],
    object_probs: Sequence[float],
) -> float:
    """Compute bounded `[0, 1]` visual-semantic support from `verb_head` & `object_head` for beam reranking."""
    raw = str(caption or "").strip()
    if not raw or raw.lower() == "silence":
        return 0.0
    vt = encode_verb_targets([raw])[0]
    v_ids = torch.nonzero(vt > 0.5, as_tuple=False).squeeze(-1).tolist()
    v_sc = (
        sum(float(verb_probs[i]) for i in v_ids if i < len(verb_probs)) / max(1, len(v_ids))
        if v_ids
        else 0.0
    )

    ot = encode_object_targets([raw])[0]
    o_ids = [
        i
        for i in torch.nonzero(ot > 0.5, as_tuple=False).squeeze(-1).tolist()
        if i not in GENERIC_ACTOR_OBJECT_INDICES and i < len(object_probs)
    ]
    o_sc = sum(float(object_probs[i]) for i in o_ids) / len(o_ids) if o_ids else 0.35
    return 0.72 * v_sc + 0.28 * o_sc


def verify_caption_grounding(
    caption: str,
    verb_probs: Sequence[float],
    object_probs: Sequence[float],
    *,
    min_obj_prob: float = 0.22,
    min_verb_prob: float = 0.15,
    block_crime_words: bool = True,
) -> tuple[bool, str]:
    """Verify that every specific physical object and verb claimed in `caption` has visual support."""
    raw = str(caption or "").strip()
    if not raw or raw.lower() == "silence":
        return False, "empty"
    if has_narrator_drift(raw):
        return False, "narrator_drift"

    toks = _extract_alpha_tokens(raw)
    if not toks:
        return False, "no_alpha_tokens"
    if block_crime_words and any(t in _UNCONDITIONAL_HAZARD_WORDS for t in toks):
        return False, "hazard_or_ood_token"

    high_scrutiny_objs = {OBJECT_TO_IDX["knife"]: 0.30, OBJECT_TO_IDX["bed"]: 0.38, OBJECT_TO_IDX["stove"]: 0.28}
    ot = encode_object_targets([raw])[0]
    for idx in torch.nonzero(ot > 0.5, as_tuple=False).squeeze(-1).tolist():
        if idx in GENERIC_ACTOR_OBJECT_INDICES or CORE_OBJECTS[idx] in BROAD_SCENE_OBJECT_NAMES:
            continue
        req = max(float(min_obj_prob), high_scrutiny_objs.get(idx, 0.0))
        p_val = float(object_probs[idx]) if idx < len(object_probs) else 0.0
        if p_val < req:
            return False, f"ungrounded_object:{CORE_OBJECTS[idx]}({p_val:.2f}<{req:.2f})"

    vt = encode_verb_targets([raw])[0]
    v_indices = torch.nonzero(vt > 0.5, as_tuple=False).squeeze(-1).tolist()
    if v_indices:
        best_vp = max((float(verb_probs[i]) for i in v_indices if i < len(verb_probs)), default=0.0)
        if best_vp < float(min_verb_prob):
            return False, f"ungrounded_verb({best_vp:.2f}<{min_verb_prob:.2f})"

    return True, "ok"


def build_grounded_english_fallback(
    verb_probs: Sequence[float],
    object_probs: Sequence[float],
    *,
    input_mode: int = 0,
) -> str:
    """Construct a conservative, visually-supported English caption when BPE decoding hallucinates."""
    best_v_idx = max(range(len(verb_probs)), key=lambda i: float(verb_probs[i])) if verb_probs else 0
    best_v_lbl = CORE_VERBS[best_v_idx] if best_v_idx < len(CORE_VERBS) else "move"
    best_v_prob = float(verb_probs[best_v_idx]) if verb_probs else 0.0

    def _op(name: str) -> float:
        idx = OBJECT_TO_IDX.get(name)
        return float(object_probs[idx]) if (idx is not None and idx < len(object_probs)) else 0.0

    if int(input_mode) == 1:
        phrase = _FALLBACK_VERB_PHRASE_M1.get(best_v_lbl, "Active in frame") if best_v_prob >= 0.28 else "Active in frame"
        if _op("counter") >= 0.48 and "surface" not in phrase.lower():
            return f"{phrase} beside the counter."
        return f"{phrase}."

    plural = _op("people") >= 0.55 and _op("people") >= _op("person")
    subj = "People" if plural else "A person"
    if best_v_prob < 0.28:
        v_phrase = "are moving" if plural else "is moving"
    else:
        v_phrase = _FALLBACK_VERB_PHRASE_M0.get(best_v_lbl, "moves")
        if plural:
            # Simple plural subject agreement for third-person singular phrases
            first_w, *rest = v_phrase.split(" ")
            if first_w.endswith("es") and first_w[:-2] in {"wash", "watch", "pass", "cross", "reach", "touch", "fix"}:
                first_w = first_w[:-2]
            elif first_w.endswith("ies"):
                first_w = first_w[:-3] + "y"
            elif first_w.endswith("s") and not first_w.endswith("ss"):
                first_w = first_w[:-1]
            v_phrase = " ".join([first_w, *rest])

    if (_op("vehicle") >= 0.55 or _op("car") >= 0.55):
        if "a door" in v_phrase:
            v_phrase = v_phrase.replace("a door", "a vehicle door")
            loc = ""
        else:
            loc = " near a vehicle"
    elif _op("counter") >= 0.48:
        loc = " at the counter"
    elif _op("table") >= 0.48:
        loc = " near the table"
    elif _op("door") >= 0.52 and "door" not in v_phrase:
        loc = " near the doorway"
    elif "area" in v_phrase:
        loc = ""
    else:
        loc = " in the scene"

    return f"{subj} {v_phrase}{loc}."
