"""Build validated date candidates from the LLM extractor's `dates` output.

The prose extractor emits a top-level `dates` array alongside its notes, from the
same document pass. Each raw date is a `{quote, year, month, day, role, scope}` dict. This
module turns those into TemporalValue candidates validated against the document
evidence: the quote's words must appear in the text, filename or path (so an invented
date is dropped), the year must be plausible, and an unrecognised role becomes
UNKNOWN. A date whose scope is `subject` (it is about what the document describes, such
as a start or completion date it reports) is not a candidate for the document's own valid
time and is dropped; a date with no scope is kept.
The module lives outside the extractor so the extractor does not import temporal
semantics; the driver calls it on the raw dicts.
"""

from __future__ import annotations

import re

from ..core import DatePrecision, DateRole, DateSource, Ordinal, TemporalValue
from .generators import YEAR_MAX, YEAR_MIN, _interval_for  # reuse the interval builder

# A quote is supported when every word of it appears in the evidence as a whole word,
# rather than as a verbatim substring, so OCR spacing, insertion and case noise is
# tolerated while a fabricated date is still rejected. The quote needs at least one token.
_WORD = re.compile(r"[a-z0-9]+")


def _tokens(s: str) -> set[str]:
    return set(_WORD.findall(s.lower()))


def _quote_supported(quote: str, evidence_tokens: set[str]) -> bool:
    qt = _tokens(quote)
    return bool(qt) and qt <= evidence_tokens


def _valid_role(raw: str | None) -> DateRole:
    if not raw:
        return DateRole.UNKNOWN
    try:
        return DateRole(str(raw).strip().lower())
    except ValueError:
        return DateRole.UNKNOWN


def candidates_from_llm_dates(
    raw_dates: list[dict], *, text: str = "", filename: str = "", rel_path: str = "",
) -> list[TemporalValue]:
    """Validate and build TemporalValue candidates from the extractor's `dates` dicts.

    A candidate is kept only if every word of its `quote` appears in the text or in the
    filename and path. Confidence is MEDIUM for a date supported by the content, LOW
    when only the filename or path supports it."""
    content_tokens = _tokens(text or "")
    meta_tokens = _tokens(f"{filename}\n{rel_path}")
    out: list[TemporalValue] = []
    for d in raw_dates:
        if not isinstance(d, dict):
            continue
        quote = str(d.get("quote") or "").strip()
        if not quote:
            continue
        if str(d.get("scope") or "").strip().lower() == "subject":
            continue  # a date about the subject never dates the document
        in_content = _quote_supported(quote, content_tokens)
        in_meta = _quote_supported(quote, meta_tokens)
        if not (in_content or in_meta):
            continue  # the quote's words must appear in the evidence
        year = d.get("year")
        if not isinstance(year, int) or not (YEAR_MIN <= year <= YEAR_MAX):
            continue
        month = d.get("month") if isinstance(d.get("month"), int) else None
        day = d.get("day") if isinstance(d.get("day"), int) else None
        try:
            start, end, precision = _interval_for(year, month, day)
        except (ValueError, KeyError):
            continue
        out.append(TemporalValue(
            start=start, end=end, display=quote, precision=precision,
            role=_valid_role(d.get("role")), source=DateSource.LLM,
            confidence=Ordinal.MEDIUM if in_content else Ordinal.LOW,
            evidence_quote=quote, resolver_version="extract-llm-2",
        ))
    return out
