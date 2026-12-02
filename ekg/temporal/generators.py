"""Deterministic date-candidate generators.

Each generator maps one signal (path, filename, content, venue registry, file
metadata) to zero or more `TemporalValue` candidates, using the profile's
`DateRules`. No LLM, no I/O: pure functions over strings and the already-read
metadata dict. They over-generate on purpose; choosing one canonical valid time is
the adjudicator's job, and assigning roles on multi-date documents is the LLM's.
The metadata generator is the low-confidence floor (`created_meta`).
"""

from __future__ import annotations

import re
from datetime import date

from ..core import (
    DatePattern,
    DatePrecision,
    DateRole,
    DateRules,
    DateSource,
    Ordinal,
    TemporalValue,
)

# bump when generator logic changes (transaction-time audit)
RESOLVER_VERSION = "det-3"

#: The years a document date may fall in. Shared by every date path (patterns, the extraction
#: model's dates, the profile verifier): a year outside them is an identifier or a misread.
YEAR_MIN, YEAR_MAX = 1900, 2100

_MONTH_END = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30,
              7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}

# A generic content date phrase, used only as a fallback when the profile supplies
# no content patterns. Matches "May 29, 2026" / "29 May 2026" / "2026-05-29" / "May 2026".
_MONTHS = ("january february march april may june july august september october "
           "november december").split()
_MON_RE = "|".join(m[:3] for m in _MONTHS)
_GENERIC_CONTENT = re.compile(
    rf"\b(?:(?P<mon1>{_MON_RE})[a-z]*\.?\s+(?P<day1>\d{{1,2}})?,?\s*(?P<year1>20\d{{2}})"
    rf"|(?P<day2>\d{{1,2}})\s+(?P<mon2>{_MON_RE})[a-z]*\.?\s+(?P<year2>20\d{{2}})"
    rf"|(?P<year3>20\d{{2}})-(?P<month3>\d{{2}})-(?P<day3>\d{{2}}))\b",
    re.IGNORECASE,
)


#: Month abbreviations in other languages that do not share an English three-letter prefix
#: (German, French). Matched on the same lowercased three-letter prefix as English names.
_MONTH_ALIASES = {"mrz": 3, "mär": 3, "mae": 3, "mai": 5, "okt": 10, "dez": 12, "déc": 12,
                  "fév": 2, "fev": 2, "avr": 4, "aoû": 8, "aou": 8}


def _month_num(name: str | None) -> int | None:
    if not name:
        return None
    n = name.strip().lower().rstrip(".")[:3]
    if len(n) < 3:
        return None
    for i, m in enumerate(_MONTHS, start=1):
        if m.startswith(n):
            return i
    return _MONTH_ALIASES.get(n)


_FINENESS = {DatePrecision.YEAR: 1, DatePrecision.MONTH: 2, DatePrecision.DAY: 3}


def _interval_for(year: int, month: int | None, day: int | None) -> tuple[date, date, DatePrecision]:
    """Build [start,end] + precision from the coarsest available components. A
    year alone → the whole year; year+month → the month; full → a point day."""
    if month is None:
        return date(year, 1, 1), date(year, 12, 31), DatePrecision.YEAR
    if day is None:
        last = 29 if (month == 2 and year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else _MONTH_END[month]
        return date(year, month, 1), date(year, month, last), DatePrecision.MONTH
    return date(year, month, day), date(year, month, day), DatePrecision.DAY


def _from_match(m: re.Match, *, role: DateRole, source: DateSource,
                confidence: Ordinal, precision_override: DatePrecision | None = None,
                quote: str | None = None) -> TemporalValue | None:
    """Build a TemporalValue from a regex match exposing year/month/day groups.
    Returns None if no year captured or the date is invalid."""
    g = m.groupdict()
    ys = g.get("year") or g.get("year1") or g.get("year2") or g.get("year3")
    if not ys or not ys.isdigit():
        return None
    year = int(ys)
    if len(ys) <= 2:                    # a two-digit year (`27 Feb 24`) is this century's
        year += 2000
    if not YEAR_MIN <= year <= YEAR_MAX:
        return None                     # an identifier (`01-SPC-0100`) or a misread year
    # A month group may hold a number or a name (`Mar`, `Dez`); text that names no month
    # (`SPC` in `01-SPC-0100`) means the match is not a date.
    mon = g.get("month") or g.get("month3") or g.get("mon1") or g.get("mon2")
    month = None
    if mon:
        month = int(mon) if mon.isdigit() else _month_num(mon)
        if month is None or not 1 <= month <= 12:
            return None
    ds = g.get("day") or g.get("day1") or g.get("day2") or g.get("day3")
    day = int(ds) if ds and ds.isdigit() else None
    if day is not None and month is None:
        return None
    try:
        start, end, precision = _interval_for(year, month, day)
    except (ValueError, KeyError):
        return None  # e.g. day out of range
    # A pattern's declared precision cannot claim more than the match holds.
    if precision_override is not None and _FINENESS[precision_override] > _FINENESS.get(precision, 0):
        precision_override = None
    return TemporalValue(
        start=start, end=end, display=(quote or m.group(0)).strip(),
        precision=precision_override or precision, role=role, source=source,
        confidence=confidence, evidence_quote=(quote or m.group(0)).strip(),
        resolver_version=RESOLVER_VERSION,
    )


def _apply_patterns(text: str, patterns: tuple[DatePattern, ...],
                    source: DateSource) -> list[TemporalValue]:
    return [tv for tv, _ in _pattern_matches(text, patterns, source) if tv is not None]


def _pattern_matches(text: str, patterns: tuple[DatePattern, ...], source: DateSource):
    """(candidate, numeric day/month facts or None) for every pattern match. The facts say,
    for a match with numeric day and month groups, which field comes first in the text, the
    separator between them, both values, and the swapped reading (`_settle_day_month`)."""
    out = []
    for pat in patterns:
        for m in re.finditer(pat.regex, text, re.IGNORECASE):
            override = pat.precision if pat.precision is not DatePrecision.UNKNOWN else None
            tv = _from_match(m, role=pat.role, source=source, confidence=pat.confidence,
                             precision_override=override)
            facts = _day_month_facts(m, pat, source, override)
            if tv is not None or facts is not None:
                out.append((tv, facts))  # a match with no valid reading still votes on the order
    return out


def _day_month_facts(m: re.Match, pat: DatePattern, source: DateSource, override):
    g = m.groupdict()
    if not (g.get("day") and g.get("month") and g["day"].isdigit() and g["month"].isdigit()):
        return None
    d, mo = int(g["day"]), int(g["month"])
    day_first = m.start("day") < m.start("month")
    lo, hi = sorted((m.end("day"), m.end("month")))
    gap = m.string[lo:max(m.start("day"), m.start("month"))]
    sep = gap.strip()[:1] or gap[:1]
    swapped = _with_groups(m, pat, source, override, day=str(mo), month=str(d)) if d != mo else None
    return {"day_first": day_first, "sep": sep, "first": d if day_first else mo,
            "second": mo if day_first else d, "text": m.group(0), "swapped": swapped,
            "ambiguous": d != mo and d <= 12 and mo <= 12}


class _Groups:
    """A match stand-in with some named groups replaced, for building the other reading."""

    def __init__(self, m: re.Match, **repl: str) -> None:
        self._m, self._repl = m, repl

    def groupdict(self):
        return {**self._m.groupdict(), **self._repl}

    def group(self, i=0):
        return self._m.group(i)


def _with_groups(m, pat, source, override, **repl):
    return _from_match(_Groups(m, **repl), role=pat.role, source=source,
                       confidence=pat.confidence, precision_override=override)


#: Distinct agreeing dates a document must give before its day/month order is taken as settled.
_ORDER_VOTES = 2


def _settle_day_month(matches) -> list[TemporalValue]:
    """Resolve ambiguous numeric dates (both fields 12 or less) by how the same document writes
    its other dates with the same separator: a first field above 12 says day first, a second
    field above 12 says month first. At least `_ORDER_VOTES` distinct agreeing dates settle the
    order; otherwise the pattern's order stands and the candidate is marked `order_undecided`."""
    votes: dict[str, dict[bool, set[str]]] = {}
    for _, f in matches:
        if f is None or f["ambiguous"]:
            continue
        first, second = f["first"], f["second"]
        if first > 12 and second <= 12 and first <= 31:
            votes.setdefault(f["sep"], {}).setdefault(True, set()).add(f["text"])
        elif second > 12 and first <= 12 and second <= 31:
            votes.setdefault(f["sep"], {}).setdefault(False, set()).add(f["text"])
    out: list[TemporalValue] = []
    for tv, f in matches:
        if f is None:
            out.append(tv)
            continue
        v = votes.get(f["sep"], {})
        day_first_votes, month_first_votes = len(v.get(True, ())), len(v.get(False, ()))
        if day_first_votes >= _ORDER_VOTES and not month_first_votes:
            decided = True
        elif month_first_votes >= _ORDER_VOTES and not day_first_votes:
            decided = False
        else:
            decided = None
        if not f["ambiguous"]:
            # Valid in one reading only: keep the pattern's reading; the other reading (a date the
            # pattern's order cannot hold, `30/03/2024` under month-first) only once the order is settled.
            if tv is not None:
                out.append(tv)
            elif decided is not None and decided != f["day_first"] and f["swapped"] is not None:
                out.append(f["swapped"])
            continue
        if tv is None:
            continue   # both readings share the year, so neither is a date (a year out of bounds)
        if decided is None:
            out.append(tv.model_copy(update={"order_undecided": True}))
        else:
            pick = tv if decided == f["day_first"] else f["swapped"]
            if pick is not None:
                out.append(pick)
    return out


def candidates_from_path(rel_path: str, rules: DateRules) -> list[TemporalValue]:
    """Profile path patterns → candidates (typically a curated path-year)."""
    return _apply_patterns(rel_path, rules.path_patterns, DateSource.PATH)


def candidates_from_filename(filename: str, rules: DateRules) -> list[TemporalValue]:
    return _apply_patterns(filename, rules.filename_patterns, DateSource.FILENAME)


def _scan_regions(text: str, max_scan: int) -> list[str]:
    """The regions of a document the content scan reads: its head and its tail.

    The tail matters because a document's effective date is often at the end (a
    sign-off block, footer, approval line or revision history). A document short
    enough that the regions would overlap is scanned once whole.

    The regions are returned separately, never concatenated, so a regex cannot
    assemble a date across the gap. `max_scan <= 0` means no bound.
    """
    if max_scan <= 0 or len(text) <= 2 * max_scan:
        return [text]
    return [text[:max_scan], text[-max_scan:]]


def _dedupe(cands: list[TemporalValue]) -> list[TemporalValue]:
    """Drop candidates identical in date, role, precision and quoted text: the same
    phrase found twice (for example in a header and a footer) is one piece of evidence."""
    seen: set[tuple] = set()
    out: list[TemporalValue] = []
    for c in cands:
        key = (c.start, c.end, c.role, c.precision, c.evidence_quote)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def candidates_from_content(text: str, rules: DateRules, *,
                            max_scan: int | None = None) -> list[TemporalValue]:
    """Profile content patterns over the document's head and tail; if the profile
    supplies none, fall back to the generic date-phrase regex (role UNKNOWN; the
    LLM assigns roles for these).

    The window per region comes from `DateRules.content_scan_chars` unless a caller
    overrides it with `max_scan`.
    """
    window = rules.content_scan_chars if max_scan is None else max_scan
    out: list[TemporalValue] = []
    for region in _scan_regions(text, window):
        if rules.content_patterns:
            out += _settle_day_month(_pattern_matches(region, rules.content_patterns, DateSource.CONTENT))
            continue
        for m in _GENERIC_CONTENT.finditer(region):
            tv = _from_match(m, role=DateRole.UNKNOWN, source=DateSource.CONTENT,
                             confidence=Ordinal.LOW)
            if tv is not None:
                out.append(tv)
    return _dedupe(out)


def candidates_from_venues(text: str, rules: DateRules) -> list[TemporalValue]:
    """Scan for a known venue/event alias; emit its held-date (registry source).

    Specificity rule: for each venue take its longest matching alias, then suppress
    any venue whose best match is a substring of another venue's best match, so
    'EXPO EU 2026' resolves to EXPO EU only and not also to a venue aliased 'EXPO'.
    This avoids a false same-role tie in the adjudicator."""
    hits: list[tuple[str, object]] = []  # (best matched alias, venue)
    for v in rules.venues:
        names = sorted({v.name, *v.aliases}, key=len, reverse=True)
        for name in names:
            if re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE):
                hits.append((name, v))
                break  # the longest matching alias for this venue
    out: list[TemporalValue] = []
    for name, v in hits:
        # drop this venue if its matched alias is a proper substring of another
        # venue's matched alias (the other is more specific to what the text says).
        if any(other is not name and name.lower() in other.lower()
               for other, ov in hits if ov is not v):
            continue
        out.append(TemporalValue(
            start=v.start, end=v.end or v.start, display=v.name,
            precision=v.precision, role=v.role, source=DateSource.REGISTRY,
            confidence=Ordinal.HIGH, evidence_quote=name,
            resolver_version=RESOLVER_VERSION,
        ))
    return out


def candidates_from_metadata(metadata: dict | None) -> list[TemporalValue]:
    """File/PDF CreateDate → a LOW-confidence `created_meta` candidate, the floor.
    Unreliable for valid time (a re-export carries a new CreateDate), so it becomes
    valid time only when nothing better exists, and it cannot drive a hard edge."""
    if not metadata:
        return []
    raw = metadata.get("creationDate") or metadata.get("CreationDate") or metadata.get("created")
    if not raw:
        return []
    d = _parse_pdf_date(str(raw))
    if d is None:
        return []
    return [TemporalValue(
        start=d, end=d, display=str(raw), precision=DatePrecision.DAY,
        role=DateRole.CREATED_META, source=DateSource.METADATA, confidence=Ordinal.LOW,
        evidence_quote=str(raw), resolver_version=RESOLVER_VERSION,
    )]


def _parse_pdf_date(raw: str) -> date | None:
    """Parse a PDF/ISO date string (`D:20260529...` or `2026-05-29...`) → date."""
    m = re.search(r"(20\d{2})[-:]?(\d{2})[-:]?(\d{2})", raw.replace("D:", ""))
    if not m:
        m = re.search(r"\b(20\d{2})\b", raw)
        return date(int(m.group(1)), 1, 1) if m else None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def generate_candidates(*, rel_path: str, filename: str, rules: DateRules,
                        text: str | None = None, metadata: dict | None = None) -> list[TemporalValue]:
    """Run every deterministic generator and return the pooled candidate list for
    the adjudicator. Content and metadata are optional, so this runs at mint time
    (path and filename only) or after decode (full)."""
    cands: list[TemporalValue] = []
    cands += candidates_from_path(rel_path, rules)
    cands += candidates_from_filename(filename, rules)
    if text:
        cands += candidates_from_venues(text, rules)
        cands += candidates_from_content(text, rules)
    else:
        # venue aliases often live in the path/filename too (e.g. `EXPO_2026`)
        cands += candidates_from_venues(f"{rel_path} {filename}", rules)
    cands += candidates_from_metadata(metadata)
    return cands
