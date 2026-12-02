"""GIGO ingest gate: post-decode quality assessment.

Garbage-in/garbage-out guard: assess whether a decoded document is trustworthy enough
for downstream use before it reaches the KB. Runs right after decode, whether or not
ingest follows. It does not auto-exclude: a suspect decode is tagged for review (a `gigo`
journal row, status QUARANTINED) and held from ingest until a human adjudicates
(`sagekg decode --export-reviews / --apply-reviews`). When decode runs alone there is nothing
downstream to hold, so it tags and reports.

A quarantine verdict is a journal row only; it never triggers `delete_doc`. The decoded
text is still written so the reviewer can see it.

Signals are deterministic, need no corpus tuning, and are script-agnostic:
  * `empty_text`      - `meaningful_text_len == 0` (placeholders for omitted images and
                        empty headers are already stripped).
  * `near_empty_text` - a paged PDF decode averaging fewer than `_NEAR_EMPTY_PER_PAGE`
                        letters/digits (any script) per page, e.g. only a title fragment of a
                        full-page-image poster. Only text with `pdf-page` markers is judged, so
                        a short plain-text note passes.
  * `decode_garbage`  - U+FFFD replacement chars and C0/C1 control codes dominate the text
                        (encoding corruption). Uses Unicode categories, not an ASCII/alpha
                        ratio, which would penalize non-Latin scripts.

Decode-execution failures (timeout/exception) are caught at the decode call and written as
`dump_text` + `gigo` QUARANTINED rows with reason `decode_timeout`/`decode_fail`, so they
appear in the same review queue (reprocess re-decodes; drop excludes). GIGO routes these but
does not detect them; the reason code comes from `classify_exception`.

Limitation: these signals do not catch OCR mis-recognition (valid characters forming
nonsense words), the common scanned-PDF failure; a clean pass does not mean correct text.
Reason codes reuse the ekg vocabulary.
"""
from __future__ import annotations

import re
import unicodedata

from ..decode.types import meaningful_alnum_count, meaningful_text_len

# GIGO journal stage + reason codes (reuse existing ekg vocabulary where it overlaps).
GIGO_STAGE = "gigo"

REASON_EMPTY = "empty_text"          # no meaningful content after placeholder stripping
REASON_GARBAGE = "decode_garbage"    # encoding/Unicode corruption dominates
REASON_NEAR_EMPTY = "near_empty_text"  # a title fragment, not a document

# Below this many letters/digits per page a PDF decode holds no content an extractor can use
# (typically a title, one bullet or a caption from a page that held a poster or slide).
_NEAR_EMPTY_PER_PAGE = 50
_PDF_PAGE = re.compile(r"<!--\s*pdf-page:\s*\d+\s*-->")

# A doc is flagged if replacement+control chars exceed this share of the non-space text.
# This is an encoding-integrity check, not a content threshold: legitimate text in any script
# has almost no U+FFFD or C0/C1 controls, so a material fraction means the decode failed.
_CORRUPTION_FRACTION = 0.10

_REPLACEMENT_CHAR = "�"


def _corruption_ratio(text: str) -> float:
    """Fraction of non-whitespace chars that are U+FFFD or C0/C1 control codes.
    Control detection is Unicode-category-based (Cc), so it is script/language-agnostic;
    structural whitespace (tab/newline/CR) is not counted."""
    nonspace = [c for c in text if not c.isspace()]
    if not nonspace:
        return 0.0
    bad = 0
    for c in nonspace:
        if c == _REPLACEMENT_CHAR:
            bad += 1
        elif unicodedata.category(c) == "Cc":  # C0/C1 controls (excludes the whitespace above)
            bad += 1
    return bad / len(nonspace)


class GigoVerdict:
    """The GIGO assessment of one decoded doc. `ok` → proceed; else `reason` names why."""

    __slots__ = ("ok", "reason", "detail")

    def __init__(self, ok: bool, reason: str | None = None, detail: str | None = None) -> None:
        self.ok = ok
        self.reason = reason
        self.detail = detail


def assess(text: str) -> GigoVerdict:
    """Deterministic assessment of decoded `text`. Pure (no I/O, no store).
    Returns a passing verdict, or a quarantine verdict with a reused reason code."""
    if meaningful_text_len(text) == 0:
        return GigoVerdict(False, REASON_EMPTY, "no meaningful text after placeholder stripping")
    ratio = _corruption_ratio(text)
    if ratio >= _CORRUPTION_FRACTION:
        return GigoVerdict(False, REASON_GARBAGE,
                           f"replacement/control chars = {ratio:.0%} of non-space text")
    pages = len(_PDF_PAGE.findall(text))
    if pages:
        alnum = meaningful_alnum_count(text)
        if alnum < _NEAR_EMPTY_PER_PAGE * pages:
            return GigoVerdict(False, REASON_NEAR_EMPTY,
                               f"{alnum} letters/digits over {pages} page(s)")
    return GigoVerdict(True)
