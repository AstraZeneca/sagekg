"""Model judgement of a document's own date, for documents the rules cannot date.

The rules pick a winner first (`adjudicate`). When that winner is implausible (later than the run
date by more than `FUTURE_DAYS`) or reads an ambiguous day/month date the document did not settle,
`resolve_valid_time` asks a `DateJudge` to point to one of the document's existing candidates, or to
none. The judge never writes a date: it returns an index into the candidates it was shown.

`LlmDateJudge` asks the CLASSIFY-tier model twice, with the candidates in document order and then
reversed, and accepts a pick only when both replies agree.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Protocol

from ..core import TemporalValue
from ..llm import ClaudeError, call_claude, is_transient, retry_delay, tier_retry_policy

#: A winning date later than the run date by more than this is flagged.
FUTURE_DAYS = 90

#: Characters of text shown on each side of a candidate's quote.
_CONTEXT_CHARS = 150

#: Changes when the prompt changes, so a cached decision is not reused for another prompt.
PROMPT_VERSION = "date-judge@1"


@dataclass(frozen=True)
class JudgeDecision:
    """`index` into the candidates the judge was shown, or None (none is the document's date, or
    the two replies disagreed); `role` the judge gave the pick; `reason` one short sentence."""

    index: int | None
    role: str | None
    reason: str


class DateJudge(Protocol):
    def choose(self, candidates: list[TemporalValue], text: str, *, filename: str,
               roles: list[str]) -> JudgeDecision: ...


def context(text: str, quote: str | None) -> str:
    """The text around a candidate's quote, or the quote alone when it is not found."""
    if not quote:
        return ""
    at = text.find(quote)
    if at < 0:
        return quote
    lo, hi = max(0, at - _CONTEXT_CHARS), min(len(text), at + len(quote) + _CONTEXT_CHARS)
    return " ".join(text[lo:hi].split())


def _prompt(shown: list[TemporalValue], text: str, filename: str, roles: list[str]) -> str:
    lines = []
    for k, c in enumerate(shown, 1):
        lines.append(f"[{k}] {c.start.isoformat() if c.start else '?'} ({c.precision.value}): "
                     f"\"{context(text, c.evidence_quote or c.display)}\"")
    return (
        "These dates were found in one document, each with the text around it. Which one is the "
        "document's own date: when it was issued, published, approved, made effective or last "
        "revised, rather than a date it mentions (an expiry, a test or sampling date, a "
        "reference to another document)?\n"
        f"Roles: {', '.join(roles)}.\n"
        'Reply with JSON only: {"choice": <number or null>, "role": "<one role>", '
        '"reason": "<one short sentence>"}. Use null when none of them is the document\'s own '
        "date.\n\n"
        f"Filename: {filename}\n" + "\n".join(lines)
    )


def _parse(reply: str, n: int) -> tuple[int | None, str | None, str]:
    """(index into the shown list, role, reason); raises ValueError on a reply that is not one."""
    m = re.search(r"\{.*\}", reply, re.S)
    if not m:
        raise ValueError("no JSON object in the reply")
    obj = json.loads(m.group(0))
    choice = obj.get("choice")
    if choice is None:
        return None, None, str(obj.get("reason") or "")[:200]
    if not isinstance(choice, int) or isinstance(choice, bool) or not 1 <= choice <= n:
        raise ValueError(f"choice {choice!r} is not one of 1..{n}")
    role = obj.get("role")
    return choice - 1, role if isinstance(role, str) else None, str(obj.get("reason") or "")[:200]


class LlmDateJudge:
    """The CLASSIFY-tier model as a `DateJudge`."""

    def __init__(self, *, settings: str | None = None) -> None:
        self._settings = settings

    def _ask(self, prompt: str) -> str:
        retries, base = tier_retry_policy("CLASSIFY")
        attempt = 0
        while True:
            try:
                return call_claude(prompt, tier="CLASSIFY", settings=self._settings)
            except ClaudeError as exc:
                if attempt >= retries or not is_transient(exc):
                    raise
                time.sleep(retry_delay(attempt, base=base))
                attempt += 1

    def choose(self, candidates: list[TemporalValue], text: str, *, filename: str,
               roles: list[str]) -> JudgeDecision:
        n = len(candidates)
        first = _parse(self._ask(_prompt(candidates, text, filename, roles)), n)
        rev = list(reversed(candidates))
        second = _parse(self._ask(_prompt(rev, text, filename, roles)), n)
        second_index = None if second[0] is None else n - 1 - second[0]
        if first[0] != second_index:
            return JudgeDecision(None, None, "the two readings disagreed")
        return JudgeDecision(first[0], first[1], first[2])
