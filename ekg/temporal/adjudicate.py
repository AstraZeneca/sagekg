"""Candidate adjudication: pick one canonical valid time from the pooled candidates,
role-first.

Selection order: (0) a date supplied with the corpus (`DateSource.CORPUS`, see
`temporal.corpus_dates`) wins outright: whoever produced the corpus states the document's
own date, which no reading of the text can know better; (1) highest-priority role per the
profile's `role_priority` (per genre, see `DomainProfile.effective_date_rules`), not source
order, so a content date of the wrong role (a data cutoff) cannot beat a correct-role signal;
(2) among the winning role's candidates, higher confidence; (3) finer precision; (4) a stable
source tiebreak. Within `updated_at` the LATEST date wins: a revised document states every
earlier revision date too, and its own is the newest. Any other same-role tie keeps the first
candidate but floors its confidence to LOW, so an ambiguous date cannot drive a hard edge.
File metadata (`created_meta`) is the LOW-confidence floor: it wins only when nothing better
carries a usable role, and its low confidence stops it driving a hard edge.

Pure function (no I/O); the ingest driver persists the Resolution and candidates.
"""

from __future__ import annotations

from pydantic import BaseModel

from ..core import DatePrecision, DateRole, DateRules, DateSource, Ordinal, TemporalValue
from ..core.enums import ORDINAL_RANK

RESOLVER_VERSION = "adj-3"  # bump when selection logic changes (transaction-time audit)

# Precision rank (finer wins the tiebreak); INTERVAL sits with its coarseness.
_PRECISION_RANK = {
    DatePrecision.DAY: 3,
    DatePrecision.MONTH: 2,
    DatePrecision.INTERVAL: 1,
    DatePrecision.YEAR: 1,
    DatePrecision.UNKNOWN: 0,
}
# Default source tiebreak within a role (higher = preferred): a stated content or
# registry date beats a coarse path-year; metadata is last. A profile overrides it
# via `DateRules.source_priority`.
_DEFAULT_SOURCE_RANK = {
    DateSource.CONTENT.value: 5,
    DateSource.REGISTRY.value: 4,
    DateSource.LLM.value: 4,
    DateSource.MANUAL.value: 6,
    DateSource.PATH.value: 2,
    DateSource.FILENAME.value: 2,
    DateSource.METADATA.value: 0,
}
_SOURCE_RANK_NONE = 1  # a candidate with no source recorded


class Resolution(BaseModel):
    """The adjudication outcome for one document: the chosen valid time (or None if
    no candidate carried a usable date), a human reason, and a needs_review flag
    raised when the choice was genuinely ambiguous (competing roles / a tie)."""

    valid_time: TemporalValue | None = None
    reason: str = "no candidates"
    needs_review: bool = False
    resolver_version: str = RESOLVER_VERSION


def _make_scorer(rules: DateRules):
    """Build the within-role sort key (confidence → precision → source), reading the
    source tiebreak from `rules.source_priority` and falling back to the engine
    default per source."""
    src_rank = {**_DEFAULT_SOURCE_RANK, **(rules.source_priority or {})}

    def _score(c: TemporalValue) -> tuple[int, int, int]:
        s = src_rank.get(c.source.value, _SOURCE_RANK_NONE) if c.source else _SOURCE_RANK_NONE
        return (ORDINAL_RANK[c.confidence], _PRECISION_RANK.get(c.precision, 0), s)

    return _score


def adjudicate(candidates: list[TemporalValue], rules: DateRules) -> Resolution:
    """Select the canonical valid time from pooled candidates, role-first.

    An UNKNOWN-role candidate wins only when it is the single unambiguous date or, as
    a flagged LOW-confidence fallback, when no candidate has a profile-priority role or
    `created_meta` role. This keeps an unlabelled data-cutoff date from beating a
    correctly labelled one."""
    _score = _make_scorer(rules)
    usable = [c for c in candidates if c.known]
    if not usable:
        return Resolution(valid_time=None, reason="no dated candidates")

    corpus = [c for c in usable if c.source is DateSource.CORPUS]
    if corpus:
        best = max(corpus, key=lambda c: (c.start, _score(c)))
        return Resolution(valid_time=best, reason="date supplied with the corpus")

    # The profile's role_priority defines the valid-time roles; a role it leaves out
    # (e.g. data_cutoff, expires_at) cannot win. UNKNOWN is an unclassified role,
    # eligible only in the single-date case and the last-resort fallback below.
    priority = {role: i for i, role in enumerate(rules.role_priority)}
    selectable = [c for c in usable if c.role in priority or c.role is DateRole.UNKNOWN]

    # Single unambiguous date: every selectable date agrees on the same [start, end].
    # Take it even at UNKNOWN role.
    spans = {(c.start, c.end) for c in selectable}
    if len(spans) == 1 and selectable:
        best = max(selectable, key=_score)
        return Resolution(valid_time=best, reason=f"single unambiguous date (role={best.role.value})")

    def role_eligible(c: TemporalValue) -> bool:
        return c.role is not DateRole.UNKNOWN and c.role in priority

    eligible = [c for c in usable if role_eligible(c)]
    if not eligible:
        # Nothing has a profile-priority role. Prefer the metadata floor if present;
        # otherwise use the best unknown-role date at reduced trust.
        meta = [c for c in usable if c.role is DateRole.CREATED_META]
        if meta:
            best = max(meta, key=_score)
            return Resolution(valid_time=best, reason="metadata floor (no role-bearing candidate)",
                              needs_review=True)
        # Only UNKNOWN-role dates qualify, never roles excluded from the priority list.
        # Finer precision first; flag needs_review and floor confidence to LOW so it
        # cannot drive a hard supersedes edge.
        unknown = [c for c in usable if c.role is DateRole.UNKNOWN]
        if unknown:
            best = max(unknown, key=lambda c: (_PRECISION_RANK.get(c.precision, 0), _score(c)))
            chosen = best.model_copy(update={"confidence": Ordinal.LOW})
            return Resolution(valid_time=chosen, needs_review=True,
                              reason=f"unknown-role date used as fallback (prec={best.precision.value})")
        return Resolution(valid_time=None, needs_review=True,
                          reason="only excluded-role candidates (e.g. data_cutoff); no valid time")

    # Highest-priority role present among eligible candidates (lowest index).
    best_role = min((c.role for c in eligible), key=lambda r: priority[r])
    in_role = [c for c in eligible if c.role is best_role]
    if best_role is DateRole.UPDATED_AT:
        # A revision restates the dates of the revisions before it; its own is the latest.
        in_role.sort(key=lambda c: (c.start, _score(c)), reverse=True)
        winner = in_role[0]
        reason = f"role={best_role.value} latest of {len(in_role)} conf={winner.confidence.value} " \
                 f"prec={winner.precision.value} src={winner.source.value if winner.source else '?'}"
        return Resolution(valid_time=winner, reason=reason)
    in_role.sort(key=_score, reverse=True)
    winner = in_role[0]

    # needs_review if a same-role candidate with a different start ties on the full
    # score (for example two registry event dates both matched). The pick is then a guess,
    # so its confidence is floored to LOW: it orders nothing hard downstream.
    ambiguous = any(
        other is not winner and _score(other) == _score(winner)
        and other.start != winner.start
        for other in in_role
    )
    reason = f"role={best_role.value} conf={winner.confidence.value} " \
             f"prec={winner.precision.value} src={winner.source.value if winner.source else '?'}"
    if ambiguous:
        reason += " (ambiguous: same-role tie)"
        winner = winner.model_copy(update={"confidence": Ordinal.LOW})
    return Resolution(valid_time=winner, reason=reason, needs_review=ambiguous)
