"""Does a teacher caption agree with the dataset's action label? Used to keep or drop silver captions (train only).

Keyword rules only, no model. They extend `wimans_bench.describes` (left unchanged, it scores the benchmark):
  - stand_up also accepts "from lying/sitting ... to standing" and "sits up and stands";
  - sit_down needs the CHANGE ("then sits", "sits down"); a caption of someone already seated does not count.
The wording was written after reading the 2026-12-15 pilot captions, so it may only be judged on new tubes.
"""

from __future__ import annotations

import re

from online_lvc_pt.wimans_bench import describes

# family -> source actions. Static classes (sit, stand, sit_still) are left out: v5 already has ~1,500 seated captions.
FAMILIES: dict[str, tuple[str, ...]] = {
    "stand_up": ("stand_up",), "sit_down": ("sit_down",), "walk": ("walk",), "run": ("run",), "turn": ("turn",),
    "pick_up": ("pick_up",), "wave": ("wave",), "talk": ("talk",), "drink": ("drink",), "eat": ("eat", "chew"),
    "pour": ("pour",), "smile_laugh": ("smile", "laugh"), "smoke": ("smoke",), "clap": ("clap",),
    "brush_hair": ("brush_hair",), "lie_down": ("lying_down", "lie_down_on_sofa"), "fall": ("fall", "fall_floor"),
    "climb_stairs": ("climb_stairs",), "contact": ("hug", "shake_hands"),
    "object_use": ("call_cellphone", "use_laptop", "use_vacuum_cleaner", "write_on_a_paper", "play_game",
                   "play_guitar", "read_book", "toss_paper", "cheer_up"),
}
FAMILY_OF = {action: fam for fam, actions in FAMILIES.items() for action in actions}

_EAT = r"\b(eat(s|ing)?|chew(s|ing)?|bit(es|ing))\b|\bfood\b.*\bmouth\b"
_SMILE = r"\b(smil(es|ing)|laugh(s|ing)?|grin(s|ning)?)\b"
_LIE = r"\b(lies|lying|lays|laying|reclin(es|ing))\b"
_FALL = r"\b(fall(s|ing)?|fell|collaps(es|ing)|tumbl(es|ing)|trip(s|ping)|slip(s|ping))\b"
_RULES: dict[str, str] = {
    "run": r"\b(run(s|ning)?|jog(s|ging)?|sprint(s|ing)?)\b",
    "turn": r"\b(turn(s|ing)?|rotat(es|ing)|pivot(s|ing)?|spin(s|ning)?)\b",
    "talk": r"\b(talk(s|ing)?|speak(s|ing)?|convers(es|ing|ation)|chat(s|ting)?)\b",
    "drink": r"\b(drink(s|ing)|sip(s|ping)?)\b|\b(cup|glass|bottle|mug|can)\b.*\b(mouth|lips)\b",
    "eat": _EAT, "chew": _EAT,
    "pour": r"\bpour(s|ing)?\b",
    "smile": _SMILE, "laugh": _SMILE,
    "smoke": r"\b(smok(es|ing)|cigarette|cigar|exhal(es|ing))\b",
    "clap": r"\b(clap(s|ping)?|applaud(s|ing)?)\b",
    "brush_hair": r"\b(brush|comb)(es|s|ing)?\b.*\bhair\b",
    "lying_down": _LIE, "lie_down_on_sofa": _LIE,
    "fall": _FALL, "fall_floor": _FALL,
    "climb_stairs": r"\b(climb(s|ing)?|ascend(s|ing)?|descend(s|ing)?)\b|\b(walk|step|mov|go)\w* (up|down)\b.*\b(stairs?|staircase|steps)\b",
    "hug": r"\b(hug(s|ging)?|embrac(es|ing))\b",
    "shake_hands": r"\b(shak(es|ing) hands|handshake)\b",
    "call_cellphone": r"\b(phone|cellphone)\b|\bto (their|the) ear\b",
    "use_laptop": r"\blaptop\b",
    "use_vacuum_cleaner": r"\bvacuum\w*\b",
    "write_on_a_paper": r"\b(writ(es|ing))\b",
    "play_game": r"\b(play(s|ing)?|controller|game)\b",
    "play_guitar": r"\bguitar\b",
    "read_book": r"\bread(s|ing)?\b",
    "toss_paper": r"\b(toss(es|ing)?|throw(s|ing)?)\b",
    "cheer_up": r"\b(cheer(s|ing)?|celebrat(es|ing)|rais(es|ing) (both |their )*(arms|hands))\b",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in _RULES.items()}
_SIT_CHANGE = re.compile(
    r"\bsit(s|ting)? down\b|\b(then|before)\b[^.]*\bsit(s|ting)\b(?! upright)|\bto (sit\b|sitting|a (seated|sitting))"
    r"|\bstands?\b[^.]*\bsits\b(?! upright)|\b(walks?|turns?|bends?)\b[^.]*\band sits\b(?! upright)|\btak(es|ing) a seat\b",
    re.IGNORECASE)
_STAND_CHANGE = re.compile(
    r"\b(lies|lying|sits?|sitting|seated|crouch(es|ing)|kneel(s|ing)|squat(s|ting)?)\b[^.]*\b(to|and|then|before) (a )?stand(s|ing)?\b",
    re.IGNORECASE)


def agrees(caption: str, action: str) -> bool:
    if action == "sit_down":
        return bool(_SIT_CHANGE.search(caption)) and not _STAND_CHANGE.search(caption)
    if action == "stand_up":
        return describes(caption, action) or bool(_STAND_CHANGE.search(caption))
    if action in ("walk", "wave", "pick_up"):
        return describes(caption, action)
    if action not in _COMPILED:
        raise ValueError(f"no agreement rule for action {action!r}")
    return bool(_COMPILED[action].search(caption))
