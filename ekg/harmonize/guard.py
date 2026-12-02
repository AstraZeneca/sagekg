"""The merge guard: deterministic, domain-agnostic must-not-merge signals.

Two entities may look mergeable to an LLM yet denote distinct things. This module
encodes signals that hold in any domain, so a wrong merge is blocked before it is
applied; the guard's veto overrides the adjudicator. The signals:

  * sign flip: two names identical except for a polarity marker: `+` vs `-`, or a
    `non`-prefixed token vs its bare form ("X+" vs "X-", "non-foo" vs "foo").
  * enumerator flip: two names identical except for a differing trailing
    number/letter enumerator ("type 2" vs "type 3", "beta 4" vs "beta 6", "-01" vs "-02").
  * id flip: each name quotes an identifier-length digit run (≥3 digits) the other does
    not. Containment is allowed (`X-4471` vs `X-4471 (pilot study)` is an elaboration);
    only a disagreement vetoes.
  * distinct grounding: two different controlled-vocabulary ids (MONDO:x vs MONDO:y).

A domain may supply extra must-not-merge token pairs via the profile
(`guard_token_pairs`). The guard only vetoes; it returns the reason so the caller can
route the pair to human review instead of auto-applying.
"""

from __future__ import annotations

import re
from collections import Counter

from ..core import normalize_surface

#: A polarity token and the pattern that flips it. Domain-agnostic sign markers only.
_SIGN_TOKENS = ("+", "-", "−")  # +, ASCII -, unicode minus
#: Comparison marks, each with its direction. Names that differ only in these are vetoed when the
#: directions differ ("score≥50%" vs "score<50%", "A + B" vs "A ± B"), not when they agree ("≥50%" vs
#: ">50%", a loosely written cut that the adjudicator may merge).
_COMPARE_DIRECTION = {"≥": "up", ">": "up", "≤": "down", "<": "down", "±": "both"}

#: Trailing enumerator: a number or single letter at a word boundary near the end,
#: optionally after "type"/"grade"/"stage" or a separator. The leading `(?:^|[\s\-_/])`
#: requires a separator before the digit run; digits run onto letters (`brca1`, `breast01`,
#: `v4.0`) are `_glued_enum_flip`'s, and long serials (`abc02593123`) also `_id_flip`'s.
_ENUM_RE = re.compile(r"(?:^|[\s\-_/])(\d+|[a-z])\b")

#: A word's runs: a number (with a decimal part) or a run of letters.
_RUN_RE = re.compile(r"\d+(?:\.\d+)?|[a-z]+")
#: A word of a normalized name: letters, digits and decimal points.
_WORD_RE = re.compile(r"[a-z0-9.]+")
#: Roman numerals read as enumerators when they stand as a name's last word ("phase ii").
_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9,
          "x": 10}

#: A digit run long enough to be an identifier rather than a quantity or an ordinal.
#: Three digits excludes "type 2", "phase 3", "IL-6" while including serial, case, lot
#: and registration numbers.
_ID_RUN_RE = re.compile(r"\d{3,}")
_MIN_ID_RUN = 3


def _strip_signs(s: str) -> str:
    for t in (*_SIGN_TOKENS, *_COMPARE_DIRECTION):
        s = s.replace(t, "")
    return normalize_surface(s)


def _polarity_marks(s: str) -> list[str]:
    """The `+`/`-`/`−` characters in `s` that mark polarity. A mark between two letters or
    digits joins the parts of one token (`XY-4550`, `AB-C3`, `X-I+M`) and is not a
    polarity marker; one at a token's end or before a space or symbol is (`X+`, `Y-`)."""
    return [c for i, c in enumerate(s) if c in _SIGN_TOKENS
            and not (0 < i < len(s) - 1 and s[i - 1].isalnum() and s[i + 1].isalnum())]


def _directions(s: str) -> list[str]:
    """The directions of `s`'s comparison marks, in order."""
    return [_COMPARE_DIRECTION[c] for c in s if c in _COMPARE_DIRECTION]


def _sign_flip(a: str, b: str) -> bool:
    """True iff a and b are identical except for polarity markers or comparison marks, and those
    differ in meaning (so "X+" vs "X-" flags, "X+" vs "X+" does not, "XY-4550" vs "XY4550" does
    not, "score≥50%" vs "score<50%" flags, "score≥50%" vs "score>50%" does not)."""
    if _strip_signs(a) != _strip_signs(b):
        return False
    sig_a, sig_b = _polarity_marks(a), _polarity_marks(b)
    dir_a, dir_b = _directions(a), _directions(b)
    return (sig_a != sig_b and (bool(sig_a) or bool(sig_b))) or dir_a != dir_b


def _non_flip(a: str, b: str) -> bool:
    """True iff one name is the other with a negating `non` added (non-X vs X). Handles
    `normalize_surface` splitting "non-squamous" into ["non","squamous"] by dropping a
    standalone "non" token and a "non" prefix on any token before comparing."""
    def canon(s: str) -> tuple[str, bool]:
        toks = normalize_surface(s).split()
        had_non = False
        out = []
        for t in toks:
            if t == "non":
                had_non = True
                continue
            if t.startswith("non") and len(t) > 3:
                had_non = True
                out.append(t[3:].lstrip("-_"))
            else:
                out.append(t)
        return (" ".join(out), had_non)

    ca, na = canon(a)
    cb, nb = canon(b)
    return ca == cb and na != nb  # same once `non` removed, but only one side had it


def _enum_flip(a: str, b: str) -> bool:
    """True iff a and b are identical after removing their trailing enumerators but the
    enumerators differ ("... type 2" vs "... type 3", "beta 4" vs "beta 6")."""
    na, nb = normalize_surface(a), normalize_surface(b)
    ea = _ENUM_RE.findall(na)
    eb = _ENUM_RE.findall(nb)
    if not ea and not eb:
        return False
    stripped_a = _ENUM_RE.sub(" ", na).strip()
    stripped_b = _ENUM_RE.sub(" ", nb).strip()
    stripped_a = re.sub(r"\s+", " ", stripped_a)
    stripped_b = re.sub(r"\s+", " ", stripped_b)
    return stripped_a == stripped_b and ea != eb


def _enum_parts(name: str) -> tuple[list[str], list[tuple[str, object]]]:
    """A name's words without its enumerators, and its enumerators in order.

    A number is an enumerator wherever it stands, also when run onto letters (the `01` of
    `breast01`, the `4.0` of `v4.0`); numbers compare by value, so `01` is `1` and `4` is `4.0`.
    A single letter or a roman numeral is one only as the name's last word (`hepatitis b`,
    `phase ii`); letters split off a word stay words (the `v` of `v4.0`, the `p` of `p.g12c`)."""
    words = [w.strip(".") for w in _WORD_RE.findall(normalize_surface(name))]
    words = [w for w in words if w]
    skeleton: list[str] = []
    enums: list[tuple[str, object]] = []
    for i, w in enumerate(words):
        runs = _RUN_RE.findall(w)
        if len(runs) == 1 and not runs[0][0].isdigit():
            last = i == len(words) - 1
            if last and runs[0] in _ROMAN:
                enums.append(("n", float(_ROMAN[runs[0]])))
            elif last and len(runs[0]) == 1:
                enums.append(("a", runs[0]))
            else:
                skeleton.append(runs[0])
            continue
        for r in runs:
            if r[0].isdigit():
                enums.append(("n", float(r)))
            else:
                skeleton.append(r)
    return skeleton, enums


def _glued_enum_flip(a: str, b: str) -> bool:
    """True iff both names carry enumerators, their other words match, and the enumerators
    differ (`STUDY-Alpha01` vs `STUDY-Alpha11`, `BRCA1` vs `BRCA2`, `Phase I` vs
    `Phase II`, `CTCAE v4.0` vs `v5.0`). Complements `_enum_flip`, which needs a separator before
    a number. A name with no enumerator is not compared: an unnumbered name may be the series
    itself, and `X IV` vs `X` may be a route, not a number."""
    skel_a, enum_a = _enum_parts(a)
    skel_b, enum_b = _enum_parts(b)
    return bool(enum_a) and bool(enum_b) and skel_a == skel_b and enum_a != enum_b


def _id_flip(a: str, b: str) -> bool:
    """True iff both names carry identifier-length digit runs and neither name's runs are
    contained in the other's, i.e. each side quotes a number the other does not.

    Complements `_enum_flip`, which needs a separator before the digits and so misses
    `ABC02593123` vs `ABC02593124`. The test is containment, not equality, so a bare id
    against the same id plus a suffix (`ABC02593123` vs `ABC02593123 (STUDY-189)`) is not
    vetoed.
    """
    ra = Counter(_ID_RUN_RE.findall(normalize_surface(a)))
    rb = Counter(_ID_RUN_RE.findall(normalize_surface(b)))
    if not ra or not rb:
        return False  # one side is unnumbered -> nothing to contradict
    return not (ra <= rb or rb <= ra)


def _swap(tokens: list[str], x: list[str], y: list[str]) -> list[str]:
    """Every occurrence of the token run `x` in `tokens`, replaced by the run `y`."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i:i + len(x)] == x:
            out.extend(y)
            i += len(x)
        else:
            out.append(tokens[i])
            i += 1
    return out


def _profile_token_flip(a: str, b: str, token_pairs: tuple[tuple[str, str], ...]) -> bool:
    """A domain may declare its own opposite-token pairs. A pair flags iff swapping one
    member for the other in `a`'s tokens yields `b`'s tokens, i.e. the names differ only
    by that opposition.

    Each member is normalized the same way the names are, so a member may be several
    tokens (`normalize_surface` splits `first-line` into two). Replacement is
    order-preserving: names that also differ by word order do not flag.
    """
    ta, tb = normalize_surface(a).split(), normalize_surface(b).split()
    if ta == tb:
        return False
    for raw_x, raw_y in token_pairs:
        x, y = normalize_surface(raw_x).split(), normalize_surface(raw_y).split()
        if not x or not y:
            continue
        if _swap(ta, x, y) == tb or _swap(tb, x, y) == ta:
            return True
    return False


def veto_reason(
    name_a: str,
    grounding_a: str | None,
    name_b: str,
    grounding_b: str | None,
    *,
    guard_token_pairs: tuple[tuple[str, str], ...] = (),
) -> str | None:
    """The must-not-merge check for one pair. Returns a short reason string if the pair
    must not be auto-merged (route to review), else None.

    `guard_token_pairs` are optional domain-supplied opposite-token pairs from the profile;
    with none, only the universal signals fire."""
    if grounding_a and grounding_b and grounding_a != grounding_b:
        return "distinct-grounding"
    if _sign_flip(name_a, name_b):
        return "sign-flip"
    if _non_flip(name_a, name_b):
        return "non-flip"
    if _enum_flip(name_a, name_b):
        return "enumerator-flip"
    if _id_flip(name_a, name_b):
        return "id-flip"
    if _glued_enum_flip(name_a, name_b):
        return "enumerator-flip"
    if guard_token_pairs and _profile_token_flip(name_a, name_b, guard_token_pairs):
        return "profile-guard-token"
    return None


def cluster_veto(members: list[dict], *, guard_token_pairs: tuple[tuple[str, str], ...] = ()) -> dict:
    """Run `veto_reason` over every pair in a cluster. Returns
    `{(id_a, id_b): reason}` for the pairs that must not merge. The caller uses this both
    to warn the adjudicator up front and to block any merge it proposes across a vetoed
    pair. Each member dict carries `id`, `name`, `grounding`."""
    out: dict = {}
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            a, b = members[i], members[j]
            reason = veto_reason(
                a["name"], a.get("grounding"), b["name"], b.get("grounding"),
                guard_token_pairs=guard_token_pairs,
            )
            if reason:
                out[(a["id"], b["id"])] = reason
    return out
