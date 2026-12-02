"""Calendar dates in prose, for checking an extracted note against its document.

A note extracted from a later part of a long document can state a date that appears nowhere in
the document: the model fills a field it expects ("estimated completion March 1, 2024") from the
document's genre rather than its text. `unverified_dates` finds the dates a note states that its
document does not contain, whatever form either writes them in, so the extractor can keep such a
note out of the knowledge base (`DateRules.verify_extracted_dates`).

A date is compared at the precision the note states it: a note's "March 2024" is found if the
document has any date in March 2024, and its "7 March 2024" only if the document has that day or
states the month without a day. Bare years are not checked: a year alone is too common to tell a
stated date from an invented one.
"""

from __future__ import annotations

import re

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september",
     "october", "november", "december"], 1)}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_MON = r"(?P<mon>" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_YEAR = r"(?P<y>(?:19|20)\d\d)"

_PATTERNS = (
    # 2024-03-07, 2024/03/07, 2024-03
    re.compile(_YEAR + r"[-/](?P<m>0?[1-9]|1[0-2])(?:[-/](?P<d>0?[1-9]|[12]\d|3[01]))?(?![\d])"),
    # 20240307 (a compact registry or application date)
    re.compile(r"(?<!\d)" + _YEAR + r"(?P<m>0[1-9]|1[0-2])(?P<d>0[1-9]|[12]\d|3[01])(?!\d)"),
    # March 7, 2024 / March 2024 / Mar. 7 2024
    re.compile(r"\b" + _MON + r"\s+(?:(?P<d>[12]\d|3[01]|0?[1-9])(?:st|nd|rd|th)?,?\s+)?" + _YEAR + r"\b",
               re.IGNORECASE),
    # 7 March 2024
    re.compile(r"\b(?P<d>[12]\d|3[01]|0?[1-9])(?:st|nd|rd|th)?\s+" + _MON + r",?\s+" + _YEAR + r"\b",
               re.IGNORECASE),
    # 03/07/2024 (month first, as US records write it)
    re.compile(r"(?<![\d/])(?P<m>0?[1-9]|1[0-2])/(?P<d>0?[1-9]|[12]\d|3[01])/" + _YEAR + r"\b"),
)


def calendar_dates(text: str) -> set[tuple[int, int, int | None]]:
    """The (year, month, day-or-None) dates `text` states, in any of the forms above."""
    out: set[tuple[int, int, int | None]] = set()
    for pat in _PATTERNS:
        for m in pat.finditer(text or ""):
            g = m.groupdict()
            month = int(g["m"]) if g.get("m") else _MONTHS.get((g.get("mon") or "").lower().rstrip("."))
            if not month:
                continue
            day = int(g["d"]) if g.get("d") else None
            out.add((int(g["y"]), month, day))
    return out


def unverified_dates(note_text: str, document_dates: set[tuple[int, int, int | None]]
                     ) -> list[tuple[int, int, int | None]]:
    """The dates `note_text` states that `document_dates` (from `calendar_dates` of the whole
    document) does not contain, at the note's own precision."""
    months = {(y, m) for y, m, _d in document_dates}
    days = {(y, m, d) for y, m, d in document_dates if d is not None}
    month_only = {(y, m) for y, m, d in document_dates if d is None}
    missing = []
    stated = calendar_dates(note_text)
    # The note's "7 March 2024" also reads as "March 2024": the month alone adds nothing beside its
    # day. (The document's dates are kept whole: its month-only "2024-03" is a date in itself.)
    with_day = {(y, m) for y, m, d in stated if d is not None}
    stated = {(y, m, d) for y, m, d in stated if d is not None or (y, m) not in with_day}
    for y, m, d in sorted(stated, key=lambda t: (t[0], t[1], t[2] or 0)):
        if d is None:
            ok = (y, m) in months
        else:
            ok = (y, m, d) in days or (y, m) in month_only
        if not ok:
            missing.append((y, m, d))
    return missing
