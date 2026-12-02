"""The date-resolution entry point: pool candidates and adjudicate a canonical valid
time for one document.

Candidates come from the deterministic generators (metadata floor plus content and
optional-pattern regex) and, when the LLM extractor ran, from date candidates it produced
in the same read as the notes. The driver supplies the latter via `extra_candidates`.
Pure: no I/O, no store.
"""

from __future__ import annotations

from datetime import date, timedelta

from ..core import DateRole, DateRules, Ordinal, TemporalValue
from ..core.enums import ORDINAL_RANK
from .adjudicate import Resolution, adjudicate
from .generators import generate_candidates
from .judge import FUTURE_DAYS, DateJudge


def resolve_valid_time(
    *,
    rel_path: str,
    filename: str,
    rules: DateRules,
    text: str | None = None,
    metadata: dict | None = None,
    extra_candidates: list[TemporalValue] | None = None,
    judge: DateJudge | None = None,
    run_date: date | None = None,
) -> tuple[list[TemporalValue], Resolution]:
    """Return (all candidates, adjudicated Resolution) for one document.

    `extra_candidates` are pre-built, already-validated, role-classified date candidates
    from the LLM extractor. They pool with the deterministic candidates and the role-first
    adjudicator selects the canonical valid time. Never fabricates a date: with no dated
    candidate, `Resolution.valid_time` is None and the document is excluded from ordering."""
    candidates = generate_candidates(
        rel_path=rel_path, filename=filename, rules=rules, text=text, metadata=metadata
    )
    if extra_candidates:
        candidates = candidates + extra_candidates
    resolution = adjudicate(candidates, rules)
    if judge is not None:
        resolution = judge_resolution(resolution, candidates, rules, judge, text or "", filename,
                                      run_date or date.today())
    return candidates, resolution


def flags(resolution: Resolution, run_date: date) -> list[str]:
    """Why the rules' pick needs a second look: a date later than the run date by more than
    `FUTURE_DAYS`, or an ambiguous day/month date the document did not settle."""
    vt = resolution.valid_time
    if vt is None or vt.start is None:
        return []
    out = []
    if vt.start > run_date + timedelta(days=FUTURE_DAYS):
        out.append("future")
    if vt.order_undecided:
        out.append("day/month order")
    return out


def judge_resolution(resolution: Resolution, candidates: list[TemporalValue], rules: DateRules,
            judge: DateJudge, text: str, filename: str, run_date: date) -> Resolution:
    """The rules' pick, or the judge's when the pick is flagged. A pick is taken at MEDIUM
    confidence at most; no pick, two disagreeing replies or a failed call keeps the rules' pick
    at LOW confidence, marked for review. A corpus date is never second-guessed."""
    why = flags(resolution, run_date)
    if not why or resolution.reason == "date supplied with the corpus":
        return resolution
    shown = _shown(candidates, text, run_date)
    if not shown:
        return _kept(resolution, why, "no other candidate to choose")
    roles = [r.value for r in rules.role_priority]
    try:
        decision = judge.choose(shown, text, filename=filename, roles=roles)
    except Exception as exc:  # noqa: BLE001 — a failed judgement keeps the rules' pick
        return _kept(resolution, why, f"model call failed: {str(exc)[:80]}")
    if decision.index is None:
        return _kept(resolution, why, f"model: {decision.reason or 'none'}")
    pick = shown[decision.index]
    role = next((r for r in rules.role_priority if r.value == decision.role), pick.role)
    conf = pick.confidence if ORDINAL_RANK[pick.confidence] <= ORDINAL_RANK[Ordinal.MEDIUM] \
        else Ordinal.MEDIUM
    chosen = pick.model_copy(update={"role": role, "confidence": conf, "order_undecided": False})
    return Resolution(valid_time=chosen, needs_review=False,
                      reason=f"model pick {decision.index + 1}/{len(shown)} role={role.value} "
                             f"({', '.join(why)}): {decision.reason}"[:300])


def _kept(resolution: Resolution, why: list[str], note: str) -> Resolution:
    vt = resolution.valid_time.model_copy(update={"confidence": Ordinal.LOW})
    return Resolution(valid_time=vt, needs_review=True,
                      reason=f"{resolution.reason} [flagged: {', '.join(why)}; {note}]"[:300])


def _shown(candidates: list[TemporalValue], text: str, run_date: date) -> list[TemporalValue]:
    """The candidates the judge sees: dated, one per (start, end), in the order their quotes
    appear in the text. Dates past the future limit are left out (none can be the answer)."""
    limit = run_date + timedelta(days=FUTURE_DAYS)
    seen, out = set(), []
    for c in candidates:
        if not c.known or (c.start and c.start > limit) or c.role is DateRole.EXPIRES_AT:
            continue
        key = (c.start, c.end)
        if key not in seen:
            seen.add(key)
            out.append(c)

    def pos(c):
        at = text.find(c.evidence_quote or c.display or "\0") if text else -1
        return at if at >= 0 else len(text) + 1
    return sorted(out, key=pos)
