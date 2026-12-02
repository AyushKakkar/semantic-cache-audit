"""Hand-written slot-mismatch features (0/1), reusing the guard_preview helpers."""
import re
from collections import Counter

import numpy as np

from guard_preview import ANT_WORDS, NEG, SYMMETRIC, UNIT_WORDS, caps, words

FEATURE_NAMES = ["number_mismatch", "unit_mismatch", "negation_mismatch",
                 "antonym_mismatch", "name_order_mismatch"]


def features(a: str, b: str) -> np.ndarray:
    nums = Counter(re.findall(r"\d+(?:\.\d+)?", a)) != Counter(re.findall(r"\d+(?:\.\d+)?", b))
    wa, wb = words(a), words(b)
    units = {w for w in wa if w in UNIT_WORDS} != {w for w in wb if w in UNIT_WORDS}
    neg = sorted(m.group().lower() for m in NEG.finditer(a)) != \
        sorted(m.group().lower() for m in NEG.finditer(b))
    ant = {w for w in wa if w in ANT_WORDS} != {w for w in wb if w in ANT_WORDS}
    ca, cb = caps(a), caps(b)
    order = (Counter(ca) == Counter(cb) and ca != cb
             and not (SYMMETRIC.search(a) and SYMMETRIC.search(b)))
    return np.array([nums, units, neg, ant, order], dtype=float)
