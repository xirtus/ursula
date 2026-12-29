#!/usr/bin/env python3
"""How English words are really said, for training and running a talking voice.

The trainer used to know 157 words and guess the rest letter by letter, so "police"
was taught as P AA L IH S and "knife" as N IH F. A voice taught wrong sounds cannot
speak clearly. This looks words up in the CMU Pronouncing Dictionary (134k words,
`data/cmudict.dict.gz`, BSD licence beside it) and only guesses when all else fails.

Order: dictionary, known word + ending (-s -ed -ing -er -ly -'s), two known words
joined, then `None` (the caller's letter rules).
"""

from __future__ import annotations

import gzip
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DICT_PATH = Path(__file__).resolve().parent / "data" / "cmudict.dict.gz"
_UNVOICED = {"P", "T", "K", "F", "TH"}
_HISS = {"S", "Z", "SH", "ZH", "CH", "JH"}
Phones = Tuple[str, ...]


@lru_cache(maxsize=1)
def dictionary() -> Dict[str, Tuple[Phones, ...]]:
    """word -> every known way to say it, the most usual first."""
    out: Dict[str, List[Phones]] = {}
    with gzip.open(DICT_PATH, "rt", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split("#", 1)[0].split()
            if len(parts) >= 2:
                out.setdefault(re.sub(r"\(\d+\)$", "", parts[0]), []).append(tuple(parts[1:]))
    return {w: tuple(v) for w, v in out.items()}


def _with_s(p: Phones) -> Phones:
    last = p[-1]
    if last in _HISS:
        return p + ("IH0", "Z")
    return p + (("S",) if last in _UNVOICED else ("Z",))


def _with_ed(p: Phones) -> Phones:
    last = p[-1]
    if last in ("T", "D"):
        return p + ("IH0", "D")
    return p + (("T",) if last in _UNVOICED | {"S", "SH", "CH"} else ("D",))


def _stems(stem: str) -> List[str]:
    """Spellings a stem may have had before its ending: hopp -> hop, hop -> hope, tri -> try."""
    out = [stem, stem + "e"]
    if len(stem) > 2 and stem[-1] == stem[-2]:
        out.append(stem[:-1])
    if stem.endswith("i"):
        out.append(stem[:-1] + "y")
    return out


def _known(d: Dict[str, Tuple[Phones, ...]], stems: List[str]) -> Optional[Phones]:
    return next((d[s][0] for s in stems if s in d), None)


@lru_cache(maxsize=65536)
def pronounce(word_raw: str) -> Optional[Phones]:
    """ARPAbet sounds with stress digits, or `None` when the word is not known."""
    w = word_raw.lower().replace("\u2019", "'").strip("'")
    d = dictionary()
    if not w:
        return None
    if w in d:
        return d[w][0]
    if w.endswith("'s") and (p := pronounce(w[:-2])):
        return _with_s(p)
    w = w.replace("'", "")
    if w in d:
        return d[w][0]
    for end, join in (
        ("s", _with_s),
        ("ed", _with_ed),
        ("ing", lambda p: p + ("IH0", "NG")),
        ("er", lambda p: p + ("ER0",)),
        ("ly", lambda p: (p[:-1] if p[-1] == "L" else p) + ("L", "IY0")),
    ):
        if w.endswith(end) and len(w) - len(end) >= 3:
            stem = w[: -len(end)]
            stems = [stem] + ([stem[:-1], stem[:-2] + "y"] if end == "s" and stem.endswith("e") else [])
            if (p := _known(d, stems if end == "s" else _stems(stem))):
                return join(p)
    for cut in range(len(w) - 3, 2, -1):
        a, b = w[:cut], w[cut:]
        if a in d and b in d:
            return d[a][0] + tuple(x.replace("1", "2") for x in d[b][0])
    return None
