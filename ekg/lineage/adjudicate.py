"""Rule on a proposed revision pair with one LLM call.

The model sees each document's identity card, its opening fact and its note titles, never the
full bodies. It returns a verdict and, for REVISION, a one-sentence basis that is copied onto
the `supersedes` edge.

Three cases yield no REVISION/DISTINCT answer, handled differently:

  * no model requested (`use_llm=False`): `signals_unanimous` decides, accepting a pair only
    when every signal that could fire did and none disagrees;
  * the model answered UNSURE: the same deterministic rule decides;
  * the model was never reached (call failed, or an unreadable reply): UNREACHED, and nothing
    is recorded.
"""

from __future__ import annotations

import json
import logging
import re

from ..core import SourceLineage, source_card
from ..llm import ClaudeError, call_claude, failure_reason
from .signals import LineageCandidate

_log = logging.getLogger(__name__)

#: Stored with each verdict. A REVISION verdict is recorded only when a second, independent call
#: agrees (`resolve._verdicts`).
ADJUDICATOR_VERSION = "lineage-adj-3"

REVISION = "REVISION"
DISTINCT = "DISTINCT"
#: The model compared both documents and abstained; the detectors may decide the pair.
UNSURE = "UNSURE"
#: No judgment exists: the call failed, or the reply could not be read. Not eligible for the
#: deterministic fallback, so an LLM outage never lets the rule decide every pair; the pair is
#: left unestablished.
UNREACHED = "UNREACHED"
#: The model said REVISION once and not again when asked a second time: not recorded, so the pair
#: is asked again on the next run. A revision retires statements, so it needs two agreeing calls.
UNCONFIRMED = "UNCONFIRMED"

#: The third paragraph tells the model that content differences are not evidence of distinctness:
#: a revision differs from what it revises, and exact copies are already vetoed as duplicates.
_SYSTEM = (
    "You decide whether two documents are the SAME ARTIFACT AT TWO REVISIONS (one is a later "
    "version of the other: a protocol and its amendment, a draft and its final, a record at "
    "version 1 and version 2, a deck at rev 3 and rev 4) or TWO DIFFERENT DOCUMENTS.\n"
    "Two documents that merely discuss the same subject are DISTINCT — a report ABOUT something is "
    "not a revision OF that thing's record. But two documents of the same KIND, describing the same "
    "subject under the same name, each dated and each carrying a version-meaning date, are normally "
    "ONE artifact at two revisions.\n"
    "Content differences are NOT evidence for DISTINCT. A revision differs from what it revises — "
    "that is what makes it a revision. Changed values, added or dropped sections, a different "
    "emphasis, a longer or shorter opening are all expected. Ask whether the two documents are about "
    "different SUBJECTS or are different KINDS of document; do not ask whether they say the same "
    "things.\n"
    "You are given each document's identity line, HOW IT OPENS, the titles of the facts extracted "
    "from it, and what the detectors measured. Judge from those alone. A filename may be a content "
    "hash and tell you nothing; the opening line is usually where a document states what it is.\n"
    'Return ONLY JSON: {"verdict":"REVISION|DISTINCT|UNSURE","basis":"<one sentence naming what '
    'makes them one artifact, or what makes them different documents>"}.\n'
    "Wrongly declaring a revision retires a true statement, so never infer REVISION from a shared "
    "topic alone. If after all of the above you genuinely cannot tell, answer UNSURE rather than "
    "guessing — an UNSURE pair falls back to the detectors, which accept it only in their narrowest "
    "case."
)

#: Plain-language description of each detector signal for the prompt; the bare signal names mean
#: nothing to the model.
_SIGNAL_PROSE = {
    "ordered_time": "their own dates put the LATER document strictly after the EARLIER one",
    "revision_role": "both documents date themselves with the same kind of date, and it is a date "
                     "that means the document has versions (a last-updated date, not a date the "
                     "document is merely about)",
    "near_duplicate_content": "after discounting words common across this corpus, the two documents "
                              "are worded largely the same",
    "shared_rare_identifier": "both carry the same identifier-shaped token, and it is rare in this "
                              "corpus",
    "identifier_assisted_content": "they share a rare identifier and their wording partly overlaps",
}


#: Characters of the document's opening fact to show: enough to name the artifact.
_HEAD_CHARS = 400


def _describe(view, card: str) -> str:
    titles = "; ".join(t for t in view.note_titles[:12] if t)
    head = (view.head or "")[:_HEAD_CHARS]
    lines = [f"  document: {view.filename}", f"    identity: {card}"]
    if head:
        lines.append(f"    opens: {head}")
    lines.append(f"    states: {titles}")
    return "\n".join(lines)


def adjudicate(cand: LineageCandidate, *, settings: str | None = None,
               new_card: str = "", old_card: str = "") -> tuple[str, str]:
    """Return (verdict, basis). Never raises: an LLM or parse failure returns UNREACHED, with the
    failure's journal reason (`llm.failure_reason`, or `parse_error`) as the basis, and the caller
    records no lineage for the pair."""
    prompt = (
        f"LATER document:\n{_describe(cand.new, new_card)}\n\n"
        f"EARLIER document:\n{_describe(cand.old, old_card)}\n\n"
        "What the detectors measured:\n"
        + "".join(f"  - {_SIGNAL_PROSE.get(s, s)}\n" for s in cand.signals)
        + f"Shared identifiers: {', '.join(cand.shared_ids) or 'none'}"
        + (" (an absent identifier on one side is not a disagreement; two DIFFERENT identifiers "
           "would be)\n" if not cand.shared_ids else "\n")
        + f"Wording overlap: {cand.score:.2f} (1.00 would be identical).\n"
        "Is the LATER document a later revision of the EARLIER one?"
    )
    try:
        raw = call_claude(prompt, tier="HARMONIZE", system=_SYSTEM, settings=settings).strip()
    except ClaudeError as exc:
        _log.warning("lineage: adjudication failed for %s vs %s — leaving the pair unestablished: %s",
                     cand.new.filename, cand.old.filename, str(exc)[:160])
        return UNREACHED, failure_reason(exc)
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-z]*\n?|\n?```$", "", raw).strip()
    try:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(m.group(0)) if m else {}
    except (ValueError, json.JSONDecodeError):
        data = {}
    verdict = str(data.get("verdict", "")).upper()
    if verdict not in (REVISION, DISTINCT, UNSURE):
        # A reply cut off before its closing brace (a long basis) still states the verdict first.
        named = re.search(r'"verdict"\s*:\s*"(REVISION|DISTINCT|UNSURE)"', raw, re.IGNORECASE)
        if named:
            verdict = named.group(1).upper()
            basis = re.search(r'"basis"\s*:\s*"((?:[^"\\]|\\.)*)', raw)
            data = {"basis": basis.group(1) if basis else ""}
    if verdict not in (REVISION, DISTINCT, UNSURE):
        _log.warning("lineage: unparseable verdict for %s vs %s (%r) — treating as unreached",
                     cand.new.filename, cand.old.filename, raw[:160])
        return UNREACHED, "parse_error"
    return verdict, str(data.get("basis", ""))[:400]


def signals_unanimous(cand: LineageCandidate) -> bool:
    """The deterministic acceptance rule: every signal that could fire did, and none disagrees.

    Used on the no-LLM path and when the adjudicator answered UNSURE. Three conditions:

      * near-identical wording (a revision is mostly the same document);
      * both dates resolved with a revision-meaning role;
      * the identifiers do not disagree: either a rare identifier is shared, or at most one side
        carries an identifier the other lacks. A side with no identifiers says nothing.

    The pair has already been strictly date-ordered, passed the entity-anchor check and survived
    every veto. A model verdict of DISTINCT is never overridden."""
    if not {"near_duplicate_content", "revision_role"} <= set(cand.signals):
        return False
    if cand.shared_ids:
        return True
    only_new = {x for x in cand.new.ids if x not in cand.old.ids}
    only_old = {x for x in cand.old.ids if x not in cand.new.ids}
    return not (only_new and only_old)  # competing identifiers => two records, not two revisions


def lineage_from(cand: LineageCandidate, *, method: str, basis: str) -> SourceLineage:
    return SourceLineage(
        new_doc_id=cand.new.doc_id,
        old_doc_id=cand.old.doc_id,
        relation="revises",
        method=method,
        basis=basis or f"{cand.new.filename} is dated after {cand.old.filename} and restates it",
        signals=list(cand.signals),
        adjudicator_version=ADJUDICATOR_VERSION,
    )


def card_for(src) -> str:
    """The identity line shown to the adjudicator: the same string retrieval indexes, without a
    lineage clause, so a previous verdict cannot justify the next."""
    return source_card(src)
