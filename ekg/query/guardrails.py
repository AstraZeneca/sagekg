"""Hallucination guardrails for the query stage — provenance-bounded generation.

Keeps every answer bounded to the retrieved KB evidence rather than the model's parametric
knowledge. The layers verify grounding (entailment by the provided context), not truth: a true
statement absent from the context is a violation. Grounding checks need no domain knowledge, so
no layer contains a domain literal; domain flavour enters only via corpus statistics.

Five layers, cheapest → strongest (all hook the query answer path):
  L0  retrieval hygiene       — down-weight/drop high-document-frequency tokens (IDF), keep rare ones
  L1  context-quality gate    — refuse PRE-LLM if the query's rare terms appear in no retrieved node
  L2  provenance-bounded prompt — "answer only from numbered context; else say so; cite [n]; no outside knowledge"
  L3  grounding-verification  — decompose the draft into claims; verify each entails from the context
  L4  citation binding        — deterministically confirm a cited node's body carries the asserted number/entity

Layers are independent and individually toggleable. L3 is an independent, adversarially-framed
LLM pass (its own tier, VERIFY) that rules each claim of the draft GROUNDED /
UNSUPPORTED / CONTRADICTED against the same evidence.
"""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from statistics import NormalDist

import numpy as np

from ..core import identifier_tokens, normalize_surface
from ..llm import call_claude
from ..store import KnowledgeStore, SearchHit

_log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- tokenization
# Domain-agnostic: a token is a maximal run of word-chars, lowercased. Used by L0/L1/L4.
_TOKEN_RE = re.compile(r"\w+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _unique(items: list[str]) -> list[str]:
    """Order-preserving de-dup."""
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


# --------------------------------------------------------------------------- L0: retrieval hygiene
def informative_terms(
    store: KnowledgeStore,
    question: str,
    *,
    df_ratio_max: float = 0.30,
    idf_keep_ratio: float = 0.55,
    keep_min: int = 1,
) -> list[str]:
    """The query's informative terms — the rare/high-IDF tokens that pin the query to specific
    evidence, with corpus-common tokens (stopwords and ubiquitous domain words) dropped.

    "Informative" is decided by term statistics over the store itself (via the FTS index), not
    an authored stopword list. Two filters:
      (1) absolute: drop any token appearing in > `df_ratio_max` of nodes (e.g. "of"/"the");
      (2) relative: among survivors, keep only those whose IDF is >= `idf_keep_ratio` x the query's
          max IDF. This adapts per query: an ultra-rare entity name makes mid-frequency words
          fall away, while several comparably rare terms are all kept.
    If the filters would leave fewer than `keep_min`, keep the rarest `keep_min` (never empty for a
    non-empty query). Returns rarest-first (most discriminating terms lead the retrieval query).

    Needed because `store.search` ORs all tokens, so common words would otherwise fill the
    retrieval budget."""
    toks = _unique(_tokens(question))
    if not toks:
        return []
    total = _node_count(store)
    if total <= 0:
        return toks  # empty/unknown store — nothing to rank against
    scored = [(t, _doc_freq(store, t)) for t in toks]
    idf_of = {t: math.log((total + 1) / (df + 1)) + 1.0 for t, df in scored}
    # (1) absolute df cap. A token in no node is dropped too: it cannot retrieve anything, and
    # as the rarest token it would set the IDF bar in (2) for every other term.
    survivors = [t for t, df in scored if 0 < df and df / total <= df_ratio_max]
    # (2) relative IDF gate vs the query's own max
    if survivors:
        max_idf = max(idf_of[t] for t in survivors)
        survivors = [t for t in survivors if idf_of[t] >= idf_keep_ratio * max_idf]
    if len(survivors) < keep_min:
        survivors = [t for t, _ in sorted(scored, key=lambda x: x[1])[:keep_min]]
    return sorted(survivors, key=lambda t: -idf_of[t])  # rarest (highest IDF) first


#: Anchors (`question_anchors`). A name that is not an identifier is an anchor only if at most
#: this share of nodes mention it.
ANCHOR_DF_RATIO = 0.01
MAX_ANCHORS = 3
_MAX_ANCHOR_WORDS = 8
#: A one-word name shorter than this is not an anchor unless it is an identifier: short words
#: ("who", "two", "one") are aliases of something in most KBs.
_MIN_WORD_ANCHOR_CHARS = 4


@dataclass(frozen=True)
class Anchor:
    """A name the question mentions that the store knows: searched on its own (`retrieve`), and
    each of its entities' pages joins the context (`_context_nodes`)."""

    surface: str                   # normalized, as matched
    entity_ids: tuple[str, ...]    # empty for an identifier no entity carries
    identifier: bool
    df: int

    def as_dict(self) -> dict:
        return {"surface": self.surface, "entity_ids": list(self.entity_ids),
                "identifier": self.identifier, "df": self.df}


def question_anchors(
    store: KnowledgeStore,
    question: str,
    *,
    df_ratio_max: float = ANCHOR_DF_RATIO,
    max_anchors: int = MAX_ANCHORS,
) -> list[Anchor]:
    """The names in `question` that pin it to specific evidence, found in the store's own name
    index (`entity_surfaces`), longest match first.

    Needed because L0 ranks tokens by rarity in the store, and the instruction words of a long
    question ("answer", "corpus", "rests") are often rarer there than the entity it asks about,
    so the entity's token falls out of the search or is outranked.

    Kept: every identifier-shaped token (`core.identifier_tokens`) that some node mentions, with
    or without an entity; and every other matched name mentioned by at most `df_ratio_max` of
    nodes (a one-word name also needs `_MIN_WORD_ANCHOR_CHARS`). Order: identifiers, then
    longer names, then rarer; at most `max_anchors`."""
    total = _node_count(store)
    if total <= 0:
        return []
    surfaces = store.entity_surfaces()
    ids = {normalize_surface(t) for t in identifier_tokens(question)}
    words = [w for tok in re.findall(r"[\w-]+", question) for w in normalize_surface(tok).split()]
    found: dict[str, tuple[str, ...]] = {}
    i = 0
    while i < len(words):  # greedy longest match, left to right
        for n in range(min(_MAX_ANCHOR_WORDS, len(words) - i), 0, -1):
            s = " ".join(words[i:i + n])
            if s in surfaces or s in ids:
                found.setdefault(s, surfaces.get(s, ()))
                i += n
                break
        else:
            i += 1
    out: list[Anchor] = []
    for s, ents in found.items():
        df = _doc_freq(store, s)
        if df == 0:
            continue
        ident = s in ids
        if not ident and (df / total > df_ratio_max
                          or (" " not in s and len(s) < _MIN_WORD_ANCHOR_CHARS)):
            continue
        out.append(Anchor(surface=s, entity_ids=ents, identifier=ident, df=df))
    out.sort(key=lambda a: (not a.identifier, -len(a.surface.split()), a.df, a.surface))
    return out[:max_anchors]


#: A term inside more names than this is not checked by `name_fragments` (it is kept).
_MAX_FRAGMENT_NAMES = 40


def name_fragments(store: KnowledgeStore, question: str, terms: list[str]) -> list[str]:
    """The terms that occur in the store only inside longer names the question does not contain:
    "corpus" when every node with it says "Corpus Christi" and the question never does. Such a
    term matches the name, not what the question asks, so retrieving on it pulls in that name's
    nodes. Checked per term with one FTS count of the term outside those names; a store that
    cannot count keeps every term."""
    norm_q = " " + " ".join(normalize_surface(t) for t in re.findall(r"[\w-]+", question)) + " "
    out: list[str] = []
    for t in terms:
        names = [s for s in store.surfaces_with_token(t) if f" {s} " not in norm_q]
        if not names or len(names) > _MAX_FRAGMENT_NAMES:
            continue
        if _doc_freq(store, t) > 0 and store.term_doc_freq_outside(t, names) == 0:
            out.append(t)
    return out


def idf(store: KnowledgeStore, term: str) -> float:
    """Inverse document frequency of a term over the store (corpus-derived; no domain input)."""
    total = _node_count(store)
    df = _doc_freq(store, term)
    return math.log((total + 1) / (df + 1)) + 1.0


def _doc_freq(store: KnowledgeStore, term: str) -> int:
    """Number of nodes whose prose matches `term` (single FTS COUNT via the store). Best-effort:
    a store without the method returns 0 (L0 then degrades to a no-op, never crashes)."""
    fn = getattr(store, "term_doc_freq", None)
    if callable(fn):
        try:
            return int(fn(term))
        except Exception:
            pass
    return 0


def _node_count(store: KnowledgeStore) -> int:
    """Total searchable nodes — the IDF denominator. A store that can't answer returns 0 (callers
    treat 0 as 'unknown' and skip ranking)."""
    fn = getattr(store, "node_count", None)
    if callable(fn):
        try:
            return int(fn())
        except Exception:
            pass
    return 0


# --------------------------------------------------------------------------- L1: context-quality gate
@dataclass
class ContextGate:
    """Result of the pre-LLM context-quality check (L1)."""

    grounded: bool  # True → the lexical OR the semantic arm passed
    covered: list[str]  # informative terms found in the context bodies
    missing: list[str]  # informative terms absent from every retrieved node
    reason: str = ""
    arm: str = "none"  # which arm passed: "lexical" | "semantic" | "none" (refused)
    semantic: "Standout | None" = None  # the semantic arm's statistics, when it ran


@dataclass
class Standout:
    """Does the best cosine stand out from the question's scores against the whole store?

    The threshold is `mean + std * t` over all N node scores, with `t` set so the largest of N
    unrelated (Gaussian) scores passes with probability `STANDOUT_ALPHA`: `t = Φ⁻¹((1−α)^(1/N))`
    (Šidák). This gives one false-pass rate at every store size with no model- or
    corpus-specific constant.

    A single score can stand out by at most `sqrt(N−1)` spreads, so below ~12 nodes this arm
    cannot pass; the lexical arm still can."""

    n: int
    mean: float
    std: float
    top: float
    threshold: float
    passed: bool

    def as_dict(self) -> dict:
        return {"n": self.n, "mean": round(self.mean, 4), "std": round(self.std, 4),
                "top": round(self.top, 4), "threshold": round(self.threshold, 4),
                "passed": self.passed}


STANDOUT_ALPHA = 0.01  # chance that an off-topic question's best score passes; a design rate


def standout_spreads(n: int, alpha: float = STANDOUT_ALPHA) -> float:
    """`t` with P(max of n standard normals > t) = alpha. Computed as an upper-tail probability
    (`expm1`/`log1p`) so it stays exact at millions of nodes."""
    tail = -math.expm1(math.log1p(-alpha) / n)
    return -NormalDist().inv_cdf(tail)


def standout(scores) -> Standout | None:
    """The stand-out test over `scores` (all N cosines). None when it cannot run: N < 2 or a
    zero spread (every score equal — nothing can stand out)."""
    a = np.asarray(scores, dtype=np.float64)
    n = int(a.size)
    if n < 2:
        return None
    mean, std, top = float(a.mean()), float(a.std()), float(a.max())
    if std <= 1e-9:                    # equal scores up to float rounding
        return None
    thr = mean + std * standout_spreads(n)
    return Standout(n=n, mean=mean, std=std, top=top, threshold=thr, passed=top >= thr)


def context_gate(
    informative: list[str],
    context_bodies: list[str],
    *,
    min_covered: int = 1,
    semantic: Standout | None = None,
) -> ContextGate:
    """Decide, without calling the LLM, whether the retrieved context can ground an answer.
    Two arms; either one passing is enough:

    - **lexical**: at least `min_covered` of the query's informative terms appear verbatim in some
      retrieved node body;
    - **semantic** (only when the store has vectors): the question's best cosine passes the
      stand-out test (`Standout`), so some node is about the question even if it shares no word.

    If neither passes, the caller refuses rather than let the model answer from parametric
    memory."""
    hay = "\n".join(context_bodies).lower()
    covered = [t for t in informative if t in hay]
    missing = [t for t in informative if t not in hay]
    if not informative:
        return ContextGate(grounded=True, covered=[], missing=[], reason="no informative terms to check",
                           arm="lexical", semantic=semantic)
    if len(covered) >= min_covered:
        return ContextGate(grounded=True, covered=covered, missing=missing,
                           reason=f"{len(covered)}/{len(informative)} informative term(s) present in context",
                           arm="lexical", semantic=semantic)
    if semantic is not None and semantic.passed:
        return ContextGate(grounded=True, covered=covered, missing=missing,
                           reason=(f"no informative term in context, but the best match stands out "
                                   f"(cosine {semantic.top:.3f} >= {semantic.threshold:.3f} over "
                                   f"{semantic.n} nodes)"),
                           arm="semantic", semantic=semantic)
    reason = f"none of the query's informative terms {informative} appear in the retrieved context"
    if semantic is not None:
        reason += (f", and no node stands out semantically (cosine {semantic.top:.3f} < "
                   f"{semantic.threshold:.3f} over {semantic.n} nodes)")
    return ContextGate(grounded=False, covered=covered, missing=missing, reason=reason,
                       arm="none", semantic=semantic)


# --------------------------------------------------------------------------- L2: prompt
# Provenance-bounded synthesis prompt. Numbered context ("[1] … [2] …") makes L3/L4 machine-checkable.
GROUNDED_PROMPT_VERSION = "grounded-answer@5"

_GROUNDED_INSTRUCTIONS = (
    "You are answering STRICTLY from the numbered context items above, which are the only knowledge "
    "you may use.\n"
    "RULES:\n"
    "1. Use ONLY facts stated in the numbered context. Do NOT use any outside or prior knowledge, "
    "even if you are confident it is correct.\n"
    # Rule 2 separates "the answer is not here" from "part of the answer is not here", so a
    # partially answerable question gets the cited part plus a statement of the gap. The
    # obligation to answer comes before the refusal branch, so a partly answerable question is
    # answered rather than refused.
    "2. ANSWER FIRST. Before you consider refusing, look for any statement in the context about the "
    "subject of the question. If you can cite even one, you MUST answer: state what the context does "
    "establish, with citations, and then say plainly which part of the question is not recorded in "
    "the knowledge base. This covers the common case where the context gives the current position "
    "while the question asks how or why it changed, and the case where it answers one part of a "
    "two-part question. Do NOT withhold a fact you can cite because a different fact is missing, and "
    "do NOT fill the gap by reasoning about what the missing part probably was.\n"
    "   When the context lists the subject's values for what is asked (every value it records for "
    "that relation or field) and the value the question names is not among them, that is an answer: "
    "say it is not among the recorded values, cite the list, and say what the context does record.\n"
    "   ONLY when the context says nothing at all about the subject, reply exactly: "
    "\"The SAGE knowledge base contains no evidence to answer this.\" and stop. A refusal issued over "
    "a context that states the subject's position is a false report about this knowledge base.\n"
    # The status markers are written by the retrieval layer from the store's own edges and
    # lineage; this rule tells the model how to use them.
    "3. A context item may be marked SUPERSEDED (a later statement replaced it), NOT IN THE LATEST "
    "DOCUMENT (only a document that a later one replaced states it, and the later one does not), FROM "
    "A SUPERSEDED REVISION (the document it came from has a later revision, so a value in it may have "
    "been changed there) or CONTESTED (the knowledge base holds an unresolved disagreement). Answer "
    "with the CURRENT statement, and say that an earlier one was replaced when the question asks about "
    "the change. Never present a superseded value as the current one. Never present an item marked "
    "NOT IN THE LATEST DOCUMENT as current: write its fact as \"<fact> (last stated in <document>, "
    "<date>) [n]\", with the document its STATUS line gives, and do not repeat the marker itself. Give "
    "the date only when that STATUS line gives one, and then that date; when it gives none, write "
    "\"<fact> (last stated in <document>) [n]\". Never infer a date, or take one from another item. "
    "Where an item marked FROM A "
    "SUPERSEDED REVISION and an item from its later revision state the same thing differently, that "
    "is a recorded change and you may say so, citing both. For a CONTESTED point, give both sides and "
    "say the knowledge base has not resolved it. Call a point unresolved only when different records "
    "disagree; values that differ between revisions of one record are a change over time: give the "
    "latest revision's value as current and the earlier ones as what it replaced.\n"
    "4. End every factual sentence with the bracketed index/indices of the context item(s) it came "
    "from, e.g. [2] or [1][3].\n"
    "5. Do NOT introduce any number, name, date, or claim that is not present verbatim (or as a "
    "direct paraphrase) in the cited item.\n"
    "6. Write cited prose; keep numbers in the sentences.\n"
)


def build_grounded_prompt(question: str, contexts: list[str]) -> str:
    """The L2 prompt: numbered context + strict provenance-bounded instructions."""
    numbered = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    return f"Numbered context:\n{numbered}\n\nQuestion: {question}\n\n{_GROUNDED_INSTRUCTIONS}"


# --------------------------------------------------------------------------- L3: grounding verification
class Verdict(str, Enum):
    GROUNDED = "GROUNDED"  # the claim is entailed by >=1 context item
    UNSUPPORTED = "UNSUPPORTED"  # nothing in the context supports it → likely parametric memory
    CONTRADICTED = "CONTRADICTED"  # a context item asserts the opposite


@dataclass
class ClaimVerdict:
    claim: str
    verdict: Verdict
    support: list[int] = field(default_factory=list)  # 1-based context indices that ground it
    note: str = ""


@dataclass
class VerificationReport:
    claims: list[ClaimVerdict]
    faithfulness: float  # grounded / total (0..1); 1.0 for an empty/abstaining answer
    used_indices: list[int]  # union of support indices across grounded claims (drives the footer)
    # `_parse_verdicts` fails closed (every claim UNSUPPORTED), which looks identical to a real
    # all-ungrounded verdict; these two fields distinguish a parse failure from a judgment.
    raw: str = ""  # the auditor's reply, verbatim
    parse_ok: bool = True  # False => verdicts are the fail-closed default, not a judgment

    @property
    def unsupported(self) -> list[ClaimVerdict]:
        return [c for c in self.claims if c.verdict is not Verdict.GROUNDED]

    @property
    def all_grounded(self) -> bool:
        return all(c.verdict is Verdict.GROUNDED for c in self.claims)


_VERIFY_SYSTEM = (
    "You are a strict grounding auditor. You are given NUMBERED evidence items and a list of CLAIMS "
    "extracted from an answer. For EACH claim decide, using ONLY the evidence, whether it is:\n"
    "  GROUNDED   — the claim is stated in or directly entailed by at least one evidence item;\n"
    "  UNSUPPORTED— no evidence item supports it (it may still be true in the world, but it is NOT "
    "in the evidence — treat that as UNSUPPORTED);\n"
    "  CONTRADICTED— an evidence item asserts the opposite.\n"
    "Judge GROUNDING, not real-world truth. When a claim is only partially supported, or a number/"
    "name is close but not present, mark UNSUPPORTED. Default to UNSUPPORTED when uncertain.\n"
    "Return ONLY a JSON array; one object per claim, in order: "
    '{"verdict":"GROUNDED|UNSUPPORTED|CONTRADICTED","support":[<1-based evidence indices>],'
    '"note":"<short reason>"}.'
)


def _decompose(answer_text: str) -> list[str]:
    """Split an answer into atomic factual claims. Deterministic sentence split (no LLM): strip
    markdown/citation markup, drop the Sources footer, keep sentences with factual content. Cheap
    and domain-agnostic; the verifier tolerates slightly coarse claims."""
    text = answer_text.split("\n\n## Sources", 1)[0].split("\nSources (", 1)[0]
    text = re.sub(r"\[[0-9]+\](\[[0-9]+\])*", " ", text)  # strip [n] citation markers
    text = re.sub(r"[#*`]", " ", text)  # strip markdown emphasis/headers
    # sentence-ish split on ., ;, newline; keep those with a letter and >3 words
    raw = re.split(r"(?<=[.;])\s+|\n+", text)
    claims = []
    for s in raw:
        s = s.strip()
        if len(_tokens(s)) >= 4 and re.search(r"[A-Za-z]", s):
            claims.append(s)
    return claims


def _is_abstention(answer_text: str) -> bool:
    """A grounded refusal is itself grounded (nothing to verify). Detects the L2 refusal and common
    'no evidence' phrasings lexically.

    An answer containing a citation marker is never an abstention: L2 rule 2 asks the model to
    state cited facts and then name the gap, so refusal wording can appear inside answers that
    still need L3/L4 verification."""
    stripped = answer_text.split("\n\n## Sources", 1)[0].split("\nSources (", 1)[0]
    if re.search(r"\[[0-9]+\]", stripped):
        return False
    low = answer_text.lower()
    markers = (
        "no evidence to answer",
        "contains no evidence",
        "no information",
        "cannot synthesize",
        "not present in",
        "does not include",
        "no data on",
    )
    return any(m in low for m in markers)


#: The status labels `query._carded_contexts` writes onto a context card. Defined here and
#: imported there so the verifier recognizes claims about them with the same spelling.
STATUS_LABELS = ("SUPERSEDED", "NOT IN THE LATEST DOCUMENT", "FROM A SUPERSEDED REVISION", "CONTESTED")

#: How a sentence names the knowledge base (or the numbered context items) when it talks about the
#: store rather than the world.
_STORE_WORDS = ("knowledge base", "the record", "the context", "the evidence", "the retrieved",
                "the items", "context item", "of the numbered")
#: A negation.
_NEG = (r"(?:\bno\b|\bnot\b|\bnor\b|\bnone\b|\bnothing\b|\bnever\b|n't\b|\bwithout\b|\blacks?\b"
        r"|\blacking\b|\babsent\b)")
#: Words for something being asserted or annotated in the store — the words a sentence negates
#: when it reports silence (`marked`/`flagged`/… cover absent status annotations).
_ASSERTS = (r"(?:records?|recorded|mentions?|mentioned|statements?|states?|stated|stating|evidence"
            r"|information|data|references?|indicat\w+|address\w*|discuss\w*|cover\w*|contain\w*"
            r"|includ\w*|says?|said|specif\w+|report\w*|disagreement|present"
            r"|marked|annotated|flagged|labell?ed|tagged)")
#: An absence is a negation shortly before an assertion word — "no record", "does not state", "nor
#: any mention". Order matters: "states the dose is not 300 mg" is a claim about the world.
#: "silent" counts on its own.
_ABSENCE_RE = re.compile(rf"(?:\bsilent\b|{_NEG}\W+(?:\w+\W+){{0,4}}?{_ASSERTS})", re.I)


def _is_meta_claim(claim: str) -> bool:
    """Does this sentence assert something about the knowledge base rather than about the world?

    "The knowledge base has no record of a change" is true when no item says otherwise, so an
    auditor grounding each claim in an item can only return UNSUPPORTED. L2 rule 2 asks the model
    for such gap statements, so they are excluded from verification.

    The test is a shape, not a phrase list: the sentence names the store (`_STORE_WORDS` or a
    `STATUS_LABELS` label) and contains an absence (`_ABSENCE_RE`). A positive mention of a label
    ("[6] is marked SUPERSEDED") is not exempt, since the label is in the item's text and can be
    checked."""
    low = claim.lower()
    names_store = (any(w in low for w in _STORE_WORDS)
                   or any(lbl.lower() in low for lbl in STATUS_LABELS))
    return bool(names_store and _ABSENCE_RE.search(claim))


class GroundingVerifier:
    """L3 — the verification filter. Decomposes an answer into claims and checks each for
    entailment against the same retrieved context, via one independent, adversarially-framed LLM
    call at the VERIFY tier (`EKG_MODEL_QUERY_VERIFY`, else the answer's model). Stage-agnostic: it takes text and
    evidence."""

    def __init__(self, *, settings: str | None = None, tier: str = "VERIFY") -> None:
        self._settings = settings
        self._tier = tier

    def verify(self, answer_text: str, contexts: list[str]) -> VerificationReport:
        if _is_abstention(answer_text):
            return VerificationReport(claims=[], faithfulness=1.0, used_indices=[])
        # Claims about the knowledge base's own contents ("no record of a change") cannot be grounded
        # by any item, so they are excluded from L3 and L4 (see `_is_meta_claim`).
        claims = [c for c in _decompose(answer_text) if not _is_meta_claim(c)]
        if not claims:
            return VerificationReport(claims=[], faithfulness=1.0, used_indices=[])
        numbered = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
        claim_list = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
        prompt = (
            f"EVIDENCE:\n{numbered}\n\nCLAIMS:\n{claim_list}\n\n"
            f"Return the JSON array of {len(claims)} verdicts, in claim order."
        )
        raw = call_claude(prompt, tier=self._tier, system=_VERIFY_SYSTEM, settings=self._settings)
        verdicts, parse_ok = _parse_verdicts(raw, claims)
        grounded = [v for v in verdicts if v.verdict is Verdict.GROUNDED]
        used = sorted({i for v in grounded for i in v.support})
        faith = len(grounded) / len(verdicts) if verdicts else 1.0
        if not parse_ok:
            _log.warning(
                "L3 verifier reply did not parse — failing closed, all %d claim(s) UNSUPPORTED. "
                "Reply began: %s", len(claims), raw[:200].replace("\n", " "))
        return VerificationReport(claims=verdicts, faithfulness=faith, used_indices=used,
                                  raw=raw, parse_ok=parse_ok)


def _best_verdict_array(raw: str, want: int) -> list:
    """Every JSON array the reply contains, decoded independently; return the one to judge from.

    A reply can contain several arrays (e.g. a first attempt, a note about miscounting, then a
    corrected array), so each is decoded separately rather than spanning first `[` to last `]`.

    Preference order: the last array of exactly `want` verdicts (a self-correction wins), else
    the longest one decoded."""
    dec = json.JSONDecoder()
    found: list[list] = []
    i = 0
    while True:
        i = raw.find("[", i)
        if i < 0:
            break
        try:
            data, end = dec.raw_decode(raw, i)
        except ValueError:
            i += 1
            continue
        if isinstance(data, list) and any(isinstance(x, dict) for x in data):
            found.append(data)
            i = end
        else:
            i += 1
    exact = [d for d in found if len(d) == want]
    if exact:
        return exact[-1]
    return max(found, key=len) if found else []


def _parse_verdicts(raw: str, claims: list[str]) -> tuple[list[ClaimVerdict], bool]:
    """Parse the verifier's JSON array, tolerating fencing/prose around it. On parse failure,
    fail closed: every claim is UNSUPPORTED.

    Returns the verdicts and whether the reply parsed, so a caller can tell a parse failure from a
    real all-UNSUPPORTED judgment. `parse_ok` is False when no JSON array was found, it did not
    decode, or it was shorter than the claim list (missing claims were defaulted, not judged)."""
    out: list[ClaimVerdict] = []
    data = _best_verdict_array(raw, len(claims))
    parse_ok = len(data) >= len(claims)
    for i, claim in enumerate(claims):
        row = data[i] if i < len(data) and isinstance(data[i], dict) else {}
        try:
            verdict = Verdict(str(row.get("verdict", "UNSUPPORTED")).upper())
        except ValueError:
            verdict = Verdict.UNSUPPORTED
        support = [int(x) for x in row.get("support", []) if isinstance(x, (int, float, str)) and str(x).isdigit()]
        out.append(ClaimVerdict(claim=claim, verdict=verdict, support=support, note=str(row.get("note", ""))[:200]))
    return out, parse_ok


# --------------------------------------------------------------------------- L4: citation binding
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _anchor_terms(claim: str, cited_bodies: list[str], *, top_k: int = 4) -> list[str]:
    """The claim's distinctive content words — what a number in the claim is 'about'. Selection is
    by token shape and rarity, not a domain or stopword list.
      - shape: keep tokens that look content-bearing — length >= 4, OR contain a digit (codes like
        ABC1234), OR are all-caps acronyms (API, CPU). This alone drops most function words.
      - rarity: when there are >=2 cited bodies, additionally drop tokens that occur in EVERY cited
        body (they cannot localize a number). This is the L0/IDF idea applied to the cited set.
    Numbers themselves are excluded (they're the thing being anchored). Returns up to `top_k`,
    rarest-first; may be empty (caller then falls back to the permissive number-only check)."""
    toks = _unique(t for t in _tokens(claim) if not t.isdigit())
    def content_shape(t: str) -> bool:
        return len(t) >= 4 or any(ch.isdigit() for ch in t) or (t.isupper() and len(t) >= 2)
    cand = [t for t in toks if content_shape(t)]
    bodies_low = [b.lower() for b in cited_bodies]
    if len(bodies_low) >= 2:
        cand = [t for t in cand if not all(t in b for b in bodies_low)]  # drop terms ubiquitous in the cited set
    # rarity rank = in how FEW cited bodies the term appears (rarer = more distinctive anchor)
    cand.sort(key=lambda t: sum(1 for b in bodies_low if t in b))
    return cand[:top_k]


def citation_supported(claim: str, cited_bodies: list[str], *, window: int = 240) -> bool:
    """Deterministic backstop (no LLM): a claim's numbers must be grounded in the cited text.

    Each number must appear in a cited body within `window` characters of at least one of the
    claim's distinctive anchor terms (see `_anchor_terms`), so a coincidental match of the same
    digits elsewhere in the text does not count.

    Lenient by design, since L3 is the primary judge: a claim with no numbers passes, and a claim
    with no usable anchor terms falls back to a number-anywhere check, to avoid false flags when the
    subject is phrased differently from the source (an acronym vs the full name)."""
    nums = _NUM_RE.findall(claim)
    if not nums:
        return True  # no numeric assertion — L3 covers the prose
    anchors = _anchor_terms(claim, cited_bodies)
    hay = " ".join(cited_bodies)
    if not anchors:
        return all(n in hay for n in nums)  # nothing to localize against → permissive fallback
    bodies_low = [b.lower() for b in cited_bodies]
    anchors_low = [a.lower() for a in anchors]
    for n in nums:
        localized = False
        for b in bodies_low:
            start = 0
            while (idx := b.find(n, start)) != -1:
                lo, hi = max(0, idx - window), idx + len(n) + window
                if any(a in b[lo:hi] for a in anchors_low):
                    localized = True
                    break
                start = idx + len(n)
            if localized:
                break
        if not localized:
            return False  # this number is not grounded near the claim's subject in any cited body
    return True


@dataclass
class CitationBindingResult:
    """Outcome of the L4 post-pass over an L3 report."""

    unbound: list[ClaimVerdict]           # grounded claims whose numbers are not localized to their cited node(s)
    used_indices: list[int]               # footer indices after dropping the unbound claims' citations
    caveat: str = ""                      # a one-line note to append (empty if nothing failed)


def apply_citation_binding(report: "VerificationReport", contexts: list[str], *, window: int = 240) -> CitationBindingResult:
    """L4 — deterministic per-claim citation binding, run after L3 (separate so the layers toggle
    independently). For each GROUNDED claim, verify its numbers are localized (via
    `citation_supported`) within the bodies of the context items that claim cited
    (`ClaimVerdict.support`). A failing claim is 'unbound': its citations are dropped from the
    footer's used-indices and it is counted in a caveat. The model's prose is not rewritten."""
    unbound: list[ClaimVerdict] = []
    good_support: set[int] = set()
    for cv in report.claims:
        if cv.verdict is not Verdict.GROUNDED:
            continue
        cited = [contexts[i - 1] for i in cv.support if 1 <= i <= len(contexts)]
        if cited and not citation_supported(cv.claim, cited, window=window):
            unbound.append(cv)
        else:
            good_support.update(cv.support)
    used = sorted(i for i in good_support if 1 <= i <= len(contexts))
    caveat = ""
    if unbound:
        caveat = (f"\n\n> ⚠ Provenance note: {len(unbound)} statement(s) cite figures not localized to "
                  f"their cited source; treat those numbers as unverified.")
    return CitationBindingResult(unbound=unbound, used_indices=used, caveat=caveat)
