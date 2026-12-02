"""Claim resolution: cluster notes asserting the same proposition.

The fact-level analogue of entity resolution. Within a structural cluster (same
anchor entity and note-type) the judge partitions notes into agreeing groups,
each of which becomes one prose claim, and flags which claim pairs contradict
(a disagreeing prose-stated value). Supersedence is not decided here: the stage
derives it deterministically from the document date and authority, never from
ingest order.

`NumericClaimJudge` is a deterministic default (groups by the salient number in
the prose), usable with no LLM and in tests. `ClaudeClaimJudge` is the semantic
production judge. Both satisfy `ClaimJudge`.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Protocol

from pydantic import BaseModel, Field

from ..core import Node
from ..llm import ClaudeOutputOverflow, call_claude, resolve_model

_log = logging.getLogger(__name__)


class ClaimSpec(BaseModel):
    proposition: str  # the prose proposition
    support_note_ids: list[str]


class ClusterJudgment(BaseModel):
    claims: list[ClaimSpec] = Field(default_factory=list)
    #: pairs (i, j) of local claim indices that contradict each other.
    contradictions: list[tuple[int, int]] = Field(default_factory=list)


class RevisionPair(BaseModel):
    """Two claims on one entity, one from a document and one from that document's own later
    revision. Ordered: `newer` comes from the revising document."""
    older_id: str
    newer_id: str
    older: str  # proposition
    newer: str


REPLACES = "REPLACES"                    # same aspect; the later value replaces the earlier
SAME = "SAME"                            # same aspect, unchanged: the revision restated it
DIFFERENT_ASPECT = "DIFFERENT_ASPECT"    # not the same aspect; both stand


class ClaimJudge(Protocol):
    def judge(self, notes: list[Node]) -> ClusterJudgment: ...

    def revision_verdicts(self, pairs: list[RevisionPair]) -> list[tuple[str, str] | None]:
        """Per pair: (verdict, one-line basis), or None when the judge reached no verdict for it
        (the pair then gets no edge this run). Optional: the claims stage falls back to
        `numeric_revision_verdicts` for a judge that does not implement it."""
        ...


def numeric_revision_verdicts(pairs: list[RevisionPair]) -> list[tuple[str, str]]:
    """The deterministic, no-LLM revision rule: the salient number decides.

    Lets the stage run with no model, like `NumericClaimJudge`. A pair where either proposition
    has no number is DIFFERENT_ASPECT, since there is no value to compare."""
    out: list[tuple[str, str]] = []
    for p in pairs:
        a, b = _salient_value(p.older), _salient_value(p.newer)
        if a is None or b is None:
            out.append((DIFFERENT_ASPECT, "no comparable value in one of the two statements"))
        elif a == b:
            out.append((SAME, f"the later revision restates the same value ({b})"))
        else:
            out.append((REPLACES, f"the later revision states {b} where the earlier stated {a}"))
    return out


#: Most pairs asked in one revision call. The reply holds one short object per pair, so this
#: bounds the reply as well as the prompt.
REVISION_BATCH_PAIRS = 100


def revision_batches(pairs: list[RevisionPair], *,
                     budget_bytes: int | None = None) -> list[list[RevisionPair]]:
    """`pairs` split, in order, into batches that each fit one revision call: at most
    `REVISION_BATCH_PAIRS` pairs, and statements within the CLAIMS model's prompt budget (the
    rule harmonize uses, `prompt_budget_bytes`). A pair larger than the budget is a batch of
    its own."""
    if budget_bytes is None:
        from ..harmonize.stage import prompt_budget_bytes

        budget_bytes = prompt_budget_bytes(resolve_model("CLAIMS"))
    batches: list[list[RevisionPair]] = []
    cur: list[RevisionPair] = []
    size = 0
    for p in pairs:
        n = len(p.older.encode()) + len(p.newer.encode()) + 40  # + the PAIR/earlier/later frame
        if cur and (len(cur) >= REVISION_BATCH_PAIRS or size + n > budget_bytes):
            batches.append(cur)
            cur, size = [], 0
        cur.append(p)
        size += n
    if cur:
        batches.append(cur)
    return batches


_DECIMAL = re.compile(r"(\d+\.\d+)")  # a decimal value (trailing sentence period is fine)
_INT = re.compile(r"(?<![\w.])(\d+)(?![\w.])")


def _salient_value(body: str) -> str | None:
    """The salient measured value. Prefers a decimal (e.g. a ratio or an estimate) over an
    integer, since the first integer is often an id or a year."""
    m = _DECIMAL.search(body) or _INT.search(body)
    return m.group(1) if m else None


class NumericClaimJudge:
    """Deterministic: notes sharing the salient prose number agree; differing ones contradict."""

    def revision_verdicts(self, pairs: list[RevisionPair]) -> list[tuple[str, str]]:
        return numeric_revision_verdicts(pairs)

    def judge(self, notes: list[Node]) -> ClusterJudgment:
        groups: dict[str, list[str]] = {}
        order: list[str] = []
        for n in notes:
            key = _salient_value(n.body) or f"__{n.node_id}"  # numberless -> its own group
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(n.node_id)

        body_by_id = {n.node_id: n.body for n in notes}
        claims = [
            ClaimSpec(proposition=body_by_id[groups[k][0]], support_note_ids=groups[k])
            for k in order
        ]
        # Every pair of distinct numeric groups disagrees on the value.
        numeric = [i for i, k in enumerate(order) if not k.startswith("__")]
        contradictions = [
            (numeric[a], numeric[b])
            for a in range(len(numeric))
            for b in range(a + 1, len(numeric))
        ]
        return ClusterJudgment(claims=claims, contradictions=contradictions)


_JUDGE_SYSTEM = (
    "You cluster evidence notes that assert the SAME proposition. Output JSON "
    "{\"claims\": [{\"proposition\": prose, \"support_note_ids\": [...]}], "
    "\"contradictions\": [[i, j], ...]}. "
    # "Contradict" is defined as a per-pair checklist (subject / attribute / scope / conditions /
    # incompatibility) the model verifies before flagging, so it does not flag two different
    # attributes, or a whole-group and a subgroup figure, as a contradiction. The terms are
    # structural, not domain-specific.
    "Before adding any pair [i, j] to \"contradictions\", verify ALL of these hold; if ANY "
    "fails or is not stated in BOTH claims, the pair does NOT contradict — the claims "
    "COEXIST and must be left out: "
    "(1) SAME subject — both describe the same entity/thing. "
    "(2) SAME attribute — both report the exact same measured quantity or property; two "
    "DIFFERENT attributes of one subject never contradict, even if related. "
    "(3) SAME scope — both cover the same population/group/period; a figure for a whole "
    "group and a figure for a subset (or one member) of that group never contradict. "
    "(4) SAME conditions — same timepoint, method, and qualifiers. "
    "(5) INCOMPATIBLE values — given (1)-(4), the two values cannot both be true. "
    "A pair contradicts ONLY if all five hold; when in doubt on any point, do NOT flag it. "
    "Write each proposition as a single prose sentence that keeps every qualifier its notes state "
    "— a reason or cause, a condition, whether a date or figure is actual or estimated — never "
    "shortened to the bare value; notes that differ in such a qualifier are different claims. "
    "Every note must be cited by at least one claim. JSON only."
)


#: Bumped when `_parse_revision_verdicts` reads a reply differently, so kept verdicts are asked again.
REVISION_PARSE_VERSION = "1"


class ClaudeClaimJudge:
    """The semantic production judge (CLAIMS tier) via the `claude` CLI."""

    def __init__(self, *, settings: str | None = None) -> None:
        self._settings = settings

    @property
    def revision_cache_id(self) -> str | None:
        """Who reaches a revision verdict: the model, the revision prompt and the reply parser. The
        claims stage keeps a verdict under it, so a change of any of them asks every pair again.
        None when no CLAIMS model is set (then nothing is kept)."""
        import hashlib
        from ..llm import ModelNotSet, resolve_model
        try:
            model = resolve_model("CLAIMS")
        except ModelNotSet:
            return None
        prompt = hashlib.sha256(_REVISION_SYSTEM.encode()).hexdigest()[:16]
        return f"{model}|{prompt}|p{REVISION_PARSE_VERSION}"

    def judge(self, notes: list[Node]) -> ClusterJudgment:
        listing = "\n".join(f"- [{n.node_id}] {n.body}" for n in notes)
        # The task is stated here as well as in the system prompt: given only the notes, a model
        # can read the message as the start of a conversation and ask what to do with them.
        # A reply cut at the output-token limit raises `ClaudeOutputOverflow`, so the stage can
        # ask the two halves instead of reading a cut-off reply as one claim per note.
        out = call_claude(
            f"Group these {len(notes)} evidence note(s) into claims and list the contradictions, "
            "following the instructions. Cite each note by the id in its brackets. A single note "
            "still gets its claim(s). Return the JSON object only.\n\n"
            f"Notes:\n{listing}",
            tier="CLAIMS", system=_JUDGE_SYSTEM, settings=self._settings, cut_off_raises=True,
        )
        judgment = _parse_judgment(out, ids=[n.node_id for n in notes])
        if judgment is None:
            # Empty or non-JSON reply: degrade to one claim per note (no clustering, no
            # contradictions) rather than failing the stage or dropping notes.
            _log.warning("claims: judge reply unreadable for %d note(s) (%s…) — one claim per note",
                         len(notes), notes[0].node_id if notes else "")
            return _one_claim_per_note(notes)
        return judgment

    def revision_verdicts(self, pairs: list[RevisionPair]) -> list[tuple[str, str] | None]:
        """The verdict for each pair, or None where none was reached. The stage sends at most one
        `revision_batches` batch at a time.

        The source lineage already fixes which pairs exist and which is later, so the model only
        judges whether each pair fills the same slot. Each verdict names its pair, so a reply that
        skips or adds a pair cannot shift the others. Pairs left without a verdict are asked
        again, in halves, down to single pairs; a single pair that still gets none is None."""
        if not pairs:
            return []
        listing = "\n".join(
            f"PAIR {i + 1}\n  earlier: {p.older}\n  later:   {p.newer}" for i, p in enumerate(pairs)
        )
        try:
            out = call_claude(f"{listing}\n\nReturn {len(pairs)} verdict(s), one per pair.",
                              tier="CLAIMS", system=_REVISION_SYSTEM, settings=self._settings,
                              cut_off_raises=True)
        except ClaudeOutputOverflow:
            # The reply ran past the output limit: no pair got a verdict, so the halves below ask
            # again; a single pair that overflows gets none.
            _log.warning("claims: revision reply for %d pair(s) ran past the output limit; asking "
                         "again in halves", len(pairs))
            out = ""
        verdicts = _parse_revision_verdicts(out, len(pairs))
        missing = [i for i, v in enumerate(verdicts) if v is None]
        if not missing:
            return verdicts
        if len(pairs) == 1:
            _log.warning("claims: no revision verdict for %s vs %s — no edge this run",
                         pairs[0].older_id, pairs[0].newer_id)
            return verdicts
        _log.info("claims: revision reply covered %d of %d pair(s); asking again for the rest",
                  len(pairs) - len(missing), len(pairs))
        rest = [pairs[i] for i in missing]
        # Halves, so the retry is strictly smaller even when the whole reply was unreadable.
        half = max(1, (len(rest) + 1) // 2) if len(rest) == len(pairs) else len(rest)
        again: list[tuple[str, str] | None] = []
        for k in range(0, len(rest), half):
            again += self.revision_verdicts(rest[k:k + half])
        for i, v in zip(missing, again):
            verdicts[i] = v
        return verdicts


_REVISION_SYSTEM = (
    "Two statements are given per pair. They come from ONE document and that SAME document's own "
    "LATER REVISION — not from two unrelated sources. The later document replaced the earlier one.\n"
    "For each pair decide:\n"
    "  REPLACES         — both statements are about the SAME aspect of the subject, and the later "
    "one states it differently. The later value is now the record; the earlier is history.\n"
    "  SAME             — both are about the same aspect and say the same thing.\n"
    "  DIFFERENT_ASPECT — they are about different aspects, so both still stand.\n"
    # Unlike the contradiction gate, a revision may replace one measure with another: the shared
    # aspect is the role the value fills, not the value itself.
    "DECIDE ON THE ROLE, NOT THE VALUE. Ask what slot each statement fills for the subject (its "
    "primary measure, its assigned quantity, its owner, its status, its deadline). If both fill "
    "the SAME slot, the pair is REPLACES or SAME even when the two values are entirely different "
    "kinds of thing — a revision that swaps one measure for another still swapped ONE slot. Two "
    "values naming different things is NOT evidence of different aspects; it is what a change "
    "looks like.\n"
    "Only answer DIFFERENT_ASPECT when the statements fill genuinely different slots (one gives "
    "the primary measure and the other the secondary ones; one gives a quantity and the other a "
    "schedule).\n"
    'Return ONLY a JSON array with one object for EVERY pair, each naming its pair number: '
    '{"pair":<number>,"verdict":"REPLACES|SAME|DIFFERENT_ASPECT","basis":"<one short sentence '
    'naming the shared slot and what changed>"}.'
)


def _parse_revision_verdicts(out: str, n: int) -> list[tuple[str, str] | None]:
    """The verdict for each of `n` pairs, None where the reply gives none, never a guess.

    Objects are matched by their `pair` number (1-based); one that names no valid pair, a pair
    already given, or no valid verdict is ignored. A reply whose objects carry no numbers counts
    only when it holds exactly `n` of them, since a skipped or added object would otherwise shift
    every verdict after it."""
    none: list[tuple[str, str] | None] = [None] * n
    t = out.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-z]*\n?|\n?```$", "", t).strip()
    m = re.search(r"\[.*\]", t, re.DOTALL)
    if not m:
        return none
    try:
        data = json.loads(m.group(0))
    except (ValueError, json.JSONDecodeError):
        return none
    if not isinstance(data, list):
        return none

    def verdict(row) -> tuple[str, str] | None:
        if not isinstance(row, dict):
            return None
        v = str(row.get("verdict", "")).upper()
        return (v, str(row.get("basis", ""))[:300]) if v in (REPLACES, SAME, DIFFERENT_ASPECT) else None

    if any(isinstance(r, dict) and "pair" in r for r in data):
        got = list(none)
        for row in data:
            k = row.get("pair") if isinstance(row, dict) else None
            if isinstance(k, str) and k.strip().isdigit():
                k = int(k)
            if isinstance(k, int) and not isinstance(k, bool) and 1 <= k <= n and got[k - 1] is None:
                got[k - 1] = verdict(row)
        return got
    return [verdict(r) for r in data] if len(data) == n else none


def _parse_judgment(out: str, ids: list[str] | None = None) -> "ClusterJudgment | None":
    """Tolerantly parse the judge's JSON (same raw_decode approach as the extractor).
    Returns None if the response has no usable JSON object.

    `ids` are the note ids in the order they were listed. A model sometimes cites notes by
    position (`[0, 1]`) instead of by id; such numbers are mapped to `ids`, 0-based unless they
    run 1..len(ids). A number outside the list is kept as text and matches no note.

    A contradiction must name two claims by index; one that names notes instead is mapped to the
    claims citing them (`_claim_pairs`), and one that cannot be read is dropped rather than
    failing the whole reply."""
    t = out.strip()
    if t.startswith("```"):
        t = t.split("```", 2)[1].lstrip()
        if t.lower().startswith("json"):
            t = t[4:]
    start = t.find("{")
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[start:])
        if isinstance(obj, dict) and isinstance(obj.get("claims"), list):
            _ids_from_positions(obj["claims"], ids or [])
            obj["contradictions"] = _claim_pairs(obj.get("contradictions"), obj["claims"])
        return ClusterJudgment.model_validate(obj)
    except (ValueError, json.JSONDecodeError):
        return None


def _ids_from_positions(claims: list, ids: list[str]) -> None:
    """Replace, in place, every integer in the claims' `support_note_ids` by the id at that
    position in `ids` (see `_parse_judgment`)."""
    nums = [k for c in claims if isinstance(c, dict)
            for k in (c.get("support_note_ids") or []) if isinstance(k, int) and not isinstance(k, bool)]
    if not nums:
        return
    base = 1 if min(nums) >= 1 and max(nums) == len(ids) else 0
    for c in claims:
        if isinstance(c, dict) and isinstance(c.get("support_note_ids"), list):
            c["support_note_ids"] = [
                ids[k - base] if isinstance(k, int) and not isinstance(k, bool)
                and 0 <= k - base < len(ids) else str(k)
                for k in c["support_note_ids"]]


def _claim_pairs(pairs, claims: list) -> list[list[int]]:
    """The readable contradiction pairs, as claim indices. A pair of integers is kept as is; a pair
    of note ids becomes the pair of claims that cite them, when each is cited by exactly one
    claim. Anything else is dropped."""
    if not isinstance(pairs, list):
        return []
    citing: dict[str, list[int]] = {}
    for i, c in enumerate(claims):
        for nid in (c.get("support_note_ids") or []) if isinstance(c, dict) else []:
            citing.setdefault(str(nid), []).append(i)
    out: list[list[int]] = []
    for p in pairs:
        if not (isinstance(p, (list, tuple)) and len(p) == 2):
            continue
        if all(isinstance(x, int) and not isinstance(x, bool) for x in p):
            out.append([p[0], p[1]])
        elif all(isinstance(x, str) for x in p):
            a, b = citing.get(p[0], []), citing.get(p[1], [])
            if len(a) == 1 and len(b) == 1 and a[0] != b[0]:
                out.append([a[0], b[0]])
    return out


def _one_claim_per_note(notes: list[Node]) -> ClusterJudgment:
    """Fallback when the judge cannot be parsed: each note becomes its own claim,
    with no contradictions."""
    return ClusterJudgment(
        claims=[ClaimSpec(proposition=n.body, support_note_ids=[n.node_id]) for n in notes],
        contradictions=[],
    )
