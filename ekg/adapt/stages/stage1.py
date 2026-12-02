"""Stage 1 (measurable leaves): sample, propose M times, consolidate, verify.

    for round in 1..M:                    # M independent samples, not M passes over one
        docs = stratified_sample(N)
        for prompt in P1..P12:            # fanned out per genre where the leaf is per genre
            items += ask(prompt, docs)
    uniques = tally(items)                # with m/M: how many rounds each item survived
    shortlist = CONSOLIDATE(uniques)      # one call per (leaf, group)
    verified = verify(shortlist)          # corpus statistics

M independent rounds give `m/M`, the fraction of rounds in which an item reappeared: a cheap
measure of whether a proposal is a property of the corpus or of one sample.

CONSOLIDATE runs before verification so the statistics, not the model, have the last word, and
so verification runs on the shortlist rather than every raw proposal.

Grouping
--------
Cue and filename-token verification need each document's genre. It is induced: one cheap call
per sampled document asks what kind of document it is (P0, `label_document_kinds`); the short
answers fold to exact keys, and P0b groups the keys into parent kinds of document
(`induce_taxonomy`), with a head-noun fallback when no reply is usable. The floor and cap apply
to parents (`cluster_labels`); each parent keeps its member labels as `children`. Only the
labelled documents form the verification denominator. The corpus's own `genre_label` is not used
for grouping, so every measurement is a function of the corpus text alone; it is still read as
`stratum` for stratified sampling. The grouping reads document text only, and P0b reads labels
only: a filename-derived grouping would score P5 against itself.

Concurrency
-----------
`--workers N` runs the M x (corpus + genre) call grid concurrently. Each round's sample is a pure
function of `(seed, round_idx)`, `m/M` is a set union over round indices, and the only ordering
edge inside a round is P1 -> P2 (P2 is shown P1's entity classes). Two invariants keep the
artefact independent of the worker count:

  1. Only `ask()` runs in a worker. All corpus reads happen on the main thread before the
     fan-out, so `CorpusView` implementations need no thread-safety contract.
  2. Results are folded in submission order (`workers.fan_out`). `Proposal.extras` merges with
     `setdefault` (first writer wins), so a completion-order fold would make output depend on
     scheduling.

`content_digest` is therefore identical at any worker count
(`test_workers_do_not_change_the_artefact`). The default is 1.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import partial
from math import ceil
from typing import Callable, Mapping, Sequence

from ..contract import DocRecord
from ..corpus import CorpusView, corpus_generations
from ..knobs import KNOBS, Knobs
from ..ports.model import LLMCall, LLMPort
from . import prompts as PR
from .leaves import fanout_count
from .workers import Breaker, fan_out

_log = logging.getLogger(__name__)

# ------------------------------------------------------------------------------ knobs

KNOBS.add(
    "adapt.rounds", unit="independent sample rounds (M)", default=5, kind="prereg",
    tuned_on="none",
    failure_low="with M=1 there is no m/M at all, so a one-off hallucination and a stable "
                "property of the corpus are indistinguishable and both reach the human",
    failure_high="cost grows linearly in M for a stability estimate that stops improving "
                 "once the item set has converged; past ~8 rounds the extra calls buy "
                 "precision on a number nothing downstream reads that finely",
    help="How many times the whole prompt set is run, each on a fresh sample. The "
         "denominator of the m/M stability score.",
)
KNOBS.add(
    "adapt.sample_docs", unit="documents per round (N); 0 = auto (6 per genre)", default=0,
    kind="prereg", tuned_on="none",
    failure_low="a sample too small to contain the rarer genres at all, so their vocabulary "
                "is never proposed and the profile silently covers only the common kinds",
    failure_high="prompt payloads long enough that early documents fall out of the model's "
                 "effective attention, and cost per round rises with no gain in coverage",
    help="Documents sampled per round. 0 derives it as 6 per discovered genre, which keeps "
         "the payload proportional to how varied the corpus actually is rather than to a "
         "constant chosen once.",
)
KNOBS.add(
    "adapt.head_chars", unit="characters from the start of each document", default=4000,
    kind="prereg", tuned_on="none",
    failure_low="the letterhead, form number and title block get truncated — which is "
                "precisely where genre lives, so P0 and P3 lose their best signal",
    failure_high="the payload reaches into the body, which is where TOPIC lives; that is the "
                 "confound the head+tail window exists to avoid, not merely a cost increase",
    help="Head window. Head+tail rather than whole documents is a measurement decision "
         "first and a cost decision second: genre lives in the boilerplate, topic lives in "
         "the body.",
)
KNOBS.add(
    "adapt.tail_chars", unit="characters from the end of each document", default=2000,
    kind="prereg", tuned_on="none",
    failure_low="signature blocks, attestations and distribution lists are cut off, and for "
                "several document kinds the tail is the only place the form declares itself",
    failure_high="same body-contamination risk as the head window, from the other end",
    help="Tail window.",
)
KNOBS.add(
    "adapt.min_stability", unit="fraction of rounds an item must survive (m/M)", default=0.4,
    kind="prereg", tuned_on="none",
    failure_low="items proposed in a single round reach CONSOLIDATE, which then has to spend "
                "its output budget ranking noise",
    failure_high="genuinely rare vocabulary — present in the corpus but only in the documents "
                 "some rounds happened to sample — is cut before it is ever measured",
    help="Minimum m/M for a proposal to be shortlisted. A filter on the PROPOSER's "
         "consistency, applied before the statistics, never instead of them.",
)
KNOBS.add(
    "adapt.grouping_docs", unit="documents asked what kind they are (the induced-grouping "
                                "denominator)", default=500,
    kind="prereg", tuned_on="none",
    failure_low="too few grouped documents to estimate a genre's incidence rate, so cue "
                "verification is underpowered and rejects real vocabulary for lack of support",
    failure_high="one call per document, so this is the largest single line in the call "
                 "budget; doubling it doubles the cheapest calls in the run",
    help="How many documents get asked what kind of document they are. It is also the "
         "denominator for cue and filename-token verification, so it buys statistical "
         "power, not just coverage.",
)
KNOBS.add(
    "adapt.max_genres", unit="genres (parents) kept", default=20, kind="prereg", tuned_on="none",
    failure_low="distinct document kinds get merged into one cluster, and cues proposed for "
                "the merged group leak by construction because the group is really two groups",
    failure_high="clusters too small to verify anything in, plus GENRE_NAME, GENRE_CUES and "
                 "FILENAME_TOKENS fan out per genre, so each extra cluster costs three prompts "
                 "per round",
    help="Cap on kept genres, applied to P0b's parents after the share floor. Excess documents "
         "land in `?` and are reported, never hidden.",
)
KNOBS.add(
    "adapt.min_genre_share", unit="fraction of the labelled sample one genre must hold",
    default=0.025, kind="prereg", tuned_on="none",
    failure_low="document kinds too rare to be worth a genre are declared anyway, each costing "
                "three prompts per round and diluting the denominators of the genres it split "
                "from",
    failure_high="a real, recurrent document kind is sent to `?` for being a minority of the "
                 "corpus, and its documents stop counting in every genre denominator",
    help="★ Minimum SHARE of the labelled sample a cluster must hold to be a genre. A share, "
         "not a document count, so the answer is scale-free: the same corpus yields the same "
         "genres whether `adapt.grouping_docs` is 200 or 5,000. 0.025 is not a new threshold — "
         "it is exactly what the old absolute floor of 5 documents did at the old default of "
         "200, restated so that raising the sample size buys precision instead of quietly "
         "lowering the bar. See `cluster_labels`.",
)


# ------------------------------------------------------------------------------ types

@dataclass
class Proposal:
    """One item as proposed, accumulated across rounds."""

    leaf: str
    probe: str
    group: str            # genre name, entity type, or "" for corpus-level
    value: str
    rounds: set[int] = field(default_factory=set)
    evidence: set[str] = field(default_factory=set)
    extras: dict = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.leaf, self.group, self.value)

    def as_dict(self, m_total: int) -> dict:
        return {
            "leaf": self.leaf, "probe": self.probe, "group": self.group, "value": self.value,
            "rounds_seen": sorted(self.rounds), "m": len(self.rounds), "M": m_total,
            "stability": round(len(self.rounds) / m_total, 3) if m_total else 0.0,
            "evidence": sorted(self.evidence)[:20],
            "n_evidence": len(self.evidence),
            **({"extras": self.extras} if self.extras else {}),
        }


@dataclass
class Usage:
    """One unit's token spend, using `ekg.llm.UsageTotals`' field names.

    The names match the engine's so a row can go to `store.record_llm_usage` untranslated; they
    are copied rather than imported because only `ports/` imports ekg.

    `LLMResult.tokens_in` is the gross prompt total (fresh plus provider-cached), which is right
    for comparing backends but not for cost. The split is kept alongside it:
    `tokens_in == input_tokens + cache_read_tokens`.

    `as_dict()` publishes the four token counts and `n_calls` only. `duration_api_ms` and
    `models` stay off the artefact because its digest must not depend on wall-clock time; they
    go to the store's `llm_usage` table. `duration_api_ms` here sums `LLMResult.latency_ms`
    (wall-clock including process spawn), an upper bound on API time; cassette replays add 0.
    """

    input_tokens: int = 0          # FRESH prompt tokens only
    output_tokens: int = 0
    cache_read_tokens: int = 0     # prompt tokens served from the provider's cache
    cache_creation_tokens: int = 0
    n_calls: int = 0               # results that reached the ledger; see `by_probe.n` for attempts
    duration_api_ms: int = 0       # not published; see the class docstring
    models: set = field(default_factory=set)  # not published

    def add(self, result) -> None:
        u = result.usage or {}
        self.input_tokens += int(u.get("input_tokens", 0) or 0)
        self.output_tokens += int(u.get("output_tokens", 0) or 0)
        self.cache_read_tokens += int(u.get("cache_read_input_tokens", 0) or 0)
        self.cache_creation_tokens += int(u.get("cache_creation_input_tokens", 0) or 0)
        self.n_calls += 1
        self.duration_api_ms += int(result.latency_ms or 0)
        if result.model:
            self.models.add(str(result.model))

    def as_dict(self) -> dict:
        """The reproducible fields only; see the class docstring."""
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "cache_read_tokens": self.cache_read_tokens,
                "cache_creation_tokens": self.cache_creation_tokens,
                "n_calls": self.n_calls}


@dataclass
class CallLog:
    """What the run spent, and on what. Kept per prompt so a cost surprise is attributable."""

    n: int = 0
    cached: int = 0
    failed: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    by_probe: dict = field(default_factory=lambda: defaultdict(
        lambda: {"n": 0, "cached": 0, "failed": 0, "dropped": 0}))
    #: Token split and API time, overall and per probe. `cached` above counts cassette replays;
    #: `Usage.cache_read_tokens` counts prompt tokens the provider served from its own cache.
    usage: Usage = field(default_factory=Usage)
    usage_by_probe: dict = field(default_factory=lambda: defaultdict(Usage))

    def record(self, probe: str, result, ok: bool, dropped: int = 0,
               error: str | None = None) -> None:
        self.n += 1
        row = self.by_probe[probe]
        row["n"] += 1
        row["dropped"] += dropped
        if result is not None:
            self.tokens_in += result.tokens_in
            self.tokens_out += result.tokens_out
            self.usage.add(result)
            self.usage_by_probe[probe].add(result)
            if result.cached:
                self.cached += 1
                row["cached"] += 1
        if not ok:
            self.failed += 1
            row["failed"] += 1
            # Log each failure so an operator can tell a slow call from a lost one; a lost probe
            # means a leaf was measured on less evidence than planned.
            _log.warning("%s: call failed (%s)", probe, (error or "no message recorded")[:300])

    def as_dict(self) -> dict:
        return {"calls": self.n, "cached": self.cached, "failed": self.failed,
                "tokens_in": self.tokens_in, "tokens_out": self.tokens_out,
                "usage": self.usage.as_dict(),
                "by_probe": {k: {**dict(v), "usage": self.usage_by_probe[k].as_dict()}
                             for k, v in sorted(self.by_probe.items())}}


# ------------------------------------------------------------- which documents taught this

#: The order a document's roles are joined in. Fixed so the string is comparable between runs;
#: it is not a ranking of importance.
ROLE_ORDER: tuple[str, ...] = ("probe_payload", "labelled", "cue_evidence")

#: What each role means. One definition, kept next to the order.
ROLE_MEANING: dict[str, str] = {
    # Its text was in a proposal round's prompt: the model read this document.
    "probe_payload": "text was shown to a proposal probe",
    # It was in the grouping sample and came back with a genre (not `?`).
    "labelled": "assigned a genre by the grouping probe",
    # The model cited it as evidence for a proposed value: the only role that ties the document
    # to a specific leaf.
    "cue_evidence": "cited as evidence for a proposed value",
}


def profiling_roles(*, groups: Mapping[str, str], rounds: Sequence[Mapping],
                    pool: Mapping) -> dict[str, str]:
    """`{doc_id: role(s)}` for every document a model read or cited while building the profile.

    Needed because `Proposal.as_dict` truncates evidence, so the set is not recoverable from
    `measurables.json`. Roles are in `ROLE_MEANING`; a document can hold several, joined in
    `ROLE_ORDER`. Pure function. This is not the set every leaf was measured over: corpus-wide
    leaves (`content_scan_chars`) use every readable document (see `verification`).
    """
    roles: dict[str, set[str]] = defaultdict(set)
    for rec in rounds:
        for doc_id in rec.get("doc_ids", ()) or ():
            roles[str(doc_id)].add("probe_payload")
    for doc_id, genre in groups.items():
        if genre and genre != "?":
            roles[str(doc_id)].add("labelled")
    for prop in pool.values():
        for doc_id in prop.evidence:
            roles[str(doc_id)].add("cue_evidence")
    return {doc_id: "+".join(r for r in ROLE_ORDER if r in held)
            for doc_id, held in sorted(roles.items()) if held}


def profiling_documents(roles: Mapping[str, str]) -> dict:
    """The role vocabulary and per-role counts, for the artefact.

    The ids themselves go to the store journal (`ports/store.py`); the artefact carries
    `ROLE_ORDER`, `ROLE_MEANING` and counts so a reader without the store can interpret them.
    """
    counted: dict[str, int] = {}
    for role in roles.values():
        counted[role] = counted.get(role, 0) + 1
    return {
        "n_documents": len(roles),
        "by_role": dict(sorted(counted.items())),
        "role_order": list(ROLE_ORDER),
        "role_meaning": dict(ROLE_MEANING),
        "how_to_read_a_role": (
            "A document can hold more than one role; the string joins them in `role_order`, "
            "which is FIXED so the string is comparable between runs and between corpora and is "
            "not a ranking of importance."),
        "where_the_ids_are": (
            "the ekg store's journal, one row per document, written by `profile-measure --store` "
            "after the artefact is on disk. They are not here: a seed-legal profile cannot carry "
            "them, and copying them into this artefact would "
            "duplicate the journal."),
        "limit": (
            "these are the documents a MODEL read or cited, NOT the set every measured leaf was "
            "measured over. `content_scan_chars` is measured over every readable document; those "
            "denominators are in `verification` (`n_docs_readable`, `n_docs_sampled`)."),
    }


# ------------------------------------------------------------------------------ sampling

def _rank(*parts: object) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def stratified_sample(docs: Sequence[DocRecord], n: int, *, strata: Mapping[str, str],
                      seed: str, round_idx: int) -> list[DocRecord]:
    """N documents, spread across strata, deterministic in (seed, round_idx).

    Round-robin across strata rather than a flat draw, so minority genres appear in every
    round and m/M measures the corpus rather than the sampling.
    """
    buckets: dict[str, list[DocRecord]] = defaultdict(list)
    for d in docs:
        buckets[strata.get(d.doc_id) or d.stratum or "?"].append(d)
    for key in buckets:
        buckets[key].sort(key=lambda d: _rank(seed, round_idx, d.doc_id))
    order = sorted(buckets)
    out: list[DocRecord] = []
    i = 0
    while len(out) < n and any(buckets[k] for k in order):
        k = order[i % len(order)]
        if buckets[k]:
            out.append(buckets[k].pop(0))
        i += 1
    return out


def window(view: CorpusView, doc: DocRecord, head: int, tail: int) -> str:
    """Head + tail of one document, with the elision marked so the model is not misled."""
    text = view.read(doc)
    if not text:
        return ""
    text = text.strip()
    if len(text) <= head + tail:
        return text
    return f"{text[:head]}\n\n[... {len(text) - head - tail} characters omitted ...]\n\n{text[-tail:]}"


# ------------------------------------------------------------------------------ payloads

def docs_payload(view: CorpusView, docs: Sequence[DocRecord], head: int, tail: int) -> str:
    blocks = []
    for d in docs:
        text = window(view, d, head, tail)
        if not text:
            continue
        blocks.append(f"--- doc id: {d.doc_id} | format: {d.fmt} ---\n{text}")
    return "\n\n".join(blocks)


def names_payload(docs: Sequence[DocRecord]) -> str:
    return "\n".join(f"{d.doc_id}\t{d.filename or d.text_path.rsplit('/', 1)[-1]}" for d in docs)


def paths_payload(docs: Sequence[DocRecord]) -> str:
    return "\n".join(f"{d.doc_id}\t{d.text_path}" for d in docs)


#: P12's sample: documents per group and head/tail characters per document. Separate from the
#: round's `--head`/`--tail` because P12's payload grows with the genre count. Two documents show
#: whether a group is internally consistent; head-heavy because form lives in the opening.
MERGE_DOCS_PER_GENRE = 2
MERGE_HEAD_CHARS = 2000
MERGE_TAIL_CHARS = 500


def groups_payload(view: CorpusView, docs: Sequence[DocRecord], *, groups: Mapping[str, str],
                   genres: Sequence[str], per_genre: int, head: int, tail: int) -> str:
    """Every group in this round's sample, side by side, under the name it was given.

    Used by P12, which asks about the partition. Built from the round's own sample so each
    round sends a different payload; an unvarying payload would replay from the cassette and
    read stability 1.0 by construction.
    """
    blocks = []
    for genre in genres:
        members = [d for d in docs if groups.get(d.doc_id) == genre]
        if not members:
            continue
        lines, shown = [f"=== GROUP: {genre} | {len(members)} documents in this sample ==="], 0
        for d in members:
            text = window(view, d, head, tail)
            if not text:
                continue
            lines.append(f"--- doc id: {d.doc_id} | format: {d.fmt} | group: {genre} ---\n{text}")
            shown += 1
            if shown >= per_genre:
                break
        if shown:
            blocks.append("\n\n".join(lines))
    return "\n\n".join(blocks)


# ------------------------------------------------------------------------------ the caller

def ask(llm: LLMPort, spec: PR.PromptSpec, *, payload: str, context: str = "",
        label: str = "", target: int | None = None,
        exposure: str = "sampled") -> tuple[list[dict], dict, object]:
    """One model call, parsed. Returns (items, meta, result); meta carries the failure if any.

    Never raises on a failed call or bad reply; the error goes into `meta` so the caller can
    count it.
    """
    prompt = PR.render_prompt(spec, payload=payload, context=context, target=target)
    call = LLMCall(stage=spec.id, exposure=exposure, prompt=prompt,
                   payload={"probe": spec.id, "leaf": spec.leaf, "label": label,
                            "payload_chars": len(payload)},
                   label=label, prompt_id=f"v2/{spec.id}")
    try:
        result = llm.complete(call)
    except Exception as exc:                                    # noqa: BLE001
        return [], {"error": f"{type(exc).__name__}: {exc}"[:300], "refused": False,
                    "dropped": [], "n_raw": 0}, None
    try:
        items, meta = PR.parse_items(spec, result.text)
    except ValueError as exc:
        return [], {"error": f"unparseable reply: {exc}"[:300], "refused": False,
                    "dropped": [], "n_raw": 0}, result
    return items, meta, result


# ------------------------------- identifier leaves: the shape the prompt already demanded ----

#: Leaves whose `value` is an identifier the engine matches by exact string (for example
#: `validate_entity_type` in `ekg/core/profile.py`), so `purchase order` and `purchase_order`
#: would be different types. Prompts ask for snake_case, but models do not always comply, so
#: values are normalised in code. Pinned against the prompts by
#: `test_every_prompt_that_asks_for_snake_case_has_its_leaf_normalised`.
IDENTIFIER_LEAVES: frozenset[str] = frozenset({"entity_types", "note_types", "genres[].name"})

_ID_WS = re.compile(r"[\s]+")


def normalise_identifier(value: str) -> str:
    """`Unit Price` -> `unit_price`. Lower-case, whitespace runs to `_`.

    Minimal by design: only case and whitespace change; hyphens and digits are kept. It does
    not merge near-duplicates (`purchase order` vs `order form`); that is a Stage 2 merge
    question.
    """
    return _ID_WS.sub("_", str(value).strip().lower())


# ------------------------------------------------------------------------------ P0

_PUNCT = re.compile(r"[^a-z0-9 ]+")
_STOP = frozenset("a an the of for and or to in on at by with from this that document file".split())


def normalise_label(text: str) -> str:
    """Fold a free-text document-kind label to a comparable form.

    Lower-case, strip punctuation, drop a small stop list, singularise a trailing `s`, sort the
    tokens, so `Bill of Lading` and `bills of lading` share a key. Sufficient for 1-4 word labels.
    The key is an identity only; names shown to a model or a person come from the surface forms.
    """
    toks = [t for t in _PUNCT.sub(" ", (text or "").lower()).split() if t and t not in _STOP]
    toks = [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in toks]
    return " ".join(sorted(toks))


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")


def head_noun(surface: str) -> str:
    """The head noun of a short English label: the word before the first `of`/`for`, else the
    last word, singularised. `bill of lading` -> `bill`; `audit reports` ->
    `report`."""
    toks = [t for t in _PUNCT.sub(" ", (surface or "").lower()).split() if t]
    if not toks:
        return ""
    cut = next((i for i, t in enumerate(toks) if i and t in ("of", "for")), None)
    head = toks[cut - 1] if cut else toks[-1]
    return head[:-1] if len(head) > 3 and head.endswith("s") and not head.endswith("ss") else head


@dataclass
class LabelKey:
    """One normalised P0 label: the documents given it and the wordings they were given."""

    key: str
    docs: list[str]
    surface: Counter

    @property
    def label(self) -> str:
        return self.surface.most_common(1)[0][0]

    @property
    def n(self) -> int:
        return len(self.docs)


def label_table(labels: Mapping[str, str]) -> list[LabelKey]:
    """P0's answers by exact normalised key, largest first, ties by key.

    Exact keys only: a token-overlap merge is greedy and order-dependent (`test report` would
    join `stability test report`), and P0b, which sees every key, does the merging instead.
    """
    by_key: dict[str, LabelKey] = {}
    for doc_id, raw in labels.items():
        key = normalise_label(raw)
        if not key:
            continue
        row = by_key.setdefault(key, LabelKey(key=key, docs=[], surface=Counter()))
        row.docs.append(doc_id)
        row.surface[raw.strip().lower()] += 1
    return sorted(by_key.values(), key=lambda r: (-r.n, r.key))


def _identity_taxonomy(table: Sequence[LabelKey], mode: str) -> dict:
    """Every key its own parent, named by its commonest wording."""
    assignments, parents = {}, {}
    for row in table:
        slug = _slug(row.label) or row.key.replace(" ", "_")
        assignments[row.key] = slug
        parents.setdefault(slug, {"name": row.label, "from_catalogue": None,
                                  "catalogue_match": None})
    return {"mode": mode, "assignments": assignments, "parents": parents}


def head_noun_taxonomy(table: Sequence[LabelKey]) -> dict:
    """The fallback grouping: keys sharing a head noun are one parent (`stability report` and
    `batch report` under `report`). A head noun with one key keeps that key's own wording."""
    by_head: dict[str, list[LabelKey]] = defaultdict(list)
    for row in table:
        by_head[head_noun(row.label) or row.key].append(row)
    assignments, parents = {}, {}
    for head, rows in by_head.items():
        name = rows[0].label if len(rows) == 1 else head
        slug = _slug(name) or head.replace(" ", "_")
        parents.setdefault(slug, {"name": name, "from_catalogue": None, "catalogue_match": None})
        for row in rows:
            assignments[row.key] = slug
    return {"mode": "head_noun_fallback", "assignments": assignments, "parents": parents}


def cluster_labels(labels: Mapping[str, str], *, max_genres: int, min_share: float = 0.025,
                   min_docs: int | None = None,
                   taxonomy: Mapping | None = None) -> tuple[dict, dict[str, str]]:
    """Group documents by their P0 label. Returns (clusters, doc_id -> genre).

    Labels fold to exact normalised keys (`label_table`). `taxonomy` maps each key to a parent
    (P0b's grouping, or the head-noun fallback); without one, every key is its own parent. The
    floor and the cap apply to parents. Parents holding less than `min_share` of the labelled
    sample, and everything past the cap, land in `?` and are reported.

    Clustering short labels, rather than embedding whole documents, avoids grouping by subject.

    The returned `evidence_budget` reports:

    1. The size gate. A parent must hold `min_share` (`adapt.min_genre_share`) of the labelled
       sample, converted to `min_docs = ceil(min_share * n_labelled)`. A share rather than a count
       keeps the genre set independent of `adapt.grouping_docs`. An explicit `min_docs` overrides
       it, for direct callers.
    2. Leak power, reported but not enforced. `score_term` exempts genres with fewer than
       `MIN_LEAK_SUPPORT` documents from rejecting a cue; the budget counts the genres that can
       reject one and the documents they hold.
    3. Coverage with and without the floor, and the cause of any loss: `fragmentation` (many
       kinds below the floor, which more labelled documents do not fix), `sample_size` (genres
       too small to test cues against each other) or `cap`.

    It also names the binding constraint, so a truncating cap is never silent.
    """
    from ..audit.cues import MIN_LEAK_SUPPORT
    table = label_table(labels)
    tax = taxonomy or _identity_taxonomy(table, "lexical")
    assign = tax.get("assignments") or {}
    meta = tax.get("parents") or {}

    grouped: dict[str, list[str]] = defaultdict(list)
    children: dict[str, list[LabelKey]] = defaultdict(list)
    for row in table:
        slug = assign.get(row.key) or _slug(row.label) or row.key.replace(" ", "_")
        grouped[slug].extend(row.docs)
        children[slug].append(row)

    ranked = sorted(grouped, key=lambda k: (-len(grouped[k]), k))
    n_labelled = sum(r.n for r in table)
    # `ceil` makes the share a floor the parent must clear; `max(1, ...)` keeps the gate
    # meaningful on a tiny sample.
    if min_docs is None:
        min_docs = max(1, ceil(min_share * n_labelled))
    big_enough = [k for k in ranked if len(grouped[k]) >= min_docs]
    too_small = [k for k in ranked if len(grouped[k]) < min_docs]
    effective_cap = max_genres
    kept = big_enough[:effective_cap]

    def _key(slug: str) -> str:
        kids = children[slug]
        return kids[0].key if len(kids) == 1 and taxonomy is None else \
            normalise_label((meta.get(slug) or {}).get("name") or slug.replace("_", " "))

    groups: dict[str, str] = {}
    clusters = []
    for slug in kept:
        kids = children[slug]
        surfaces = Counter()
        for row in kids:
            surfaces.update(row.surface)
        pm = meta.get(slug) or {}
        # Without a taxonomy the genre's name is the commonest SURFACE form, not the sorted-token
        # key (`bill of lading` reads correctly, `bill lading` does not). With one, it is the
        # parent's name.
        name = (pm.get("name") if taxonomy is not None else None) or kids[0].label
        cluster = {"genre": slug, "label_surface": str(name).strip().lower(), "key": _key(slug),
                   "n_docs": len(grouped[slug]),
                   "variants": [v for v, _ in surfaces.most_common(8)],
                   "children": [{"label": r.label, "key": r.key, "n_docs": r.n} for r in kids]}
        if pm.get("from_catalogue"):
            cluster["from_catalogue"] = pm["from_catalogue"]
            cluster["catalogue_match"] = pm.get("catalogue_match") or "taxonomy"
        clusters.append(cluster)
        for doc_id in grouped[slug]:
            groups[doc_id] = slug
    for doc_id in labels:
        groups.setdefault(doc_id, "?")
    dropped = [k for k in ranked if k not in kept]
    truncated = big_enough[effective_cap:]
    binding = ("max_genres" if truncated else
               "min_genre_share" if too_small else "nothing")
    # Genres too small for a leak verdict to have power. Reported, not dropped: `score_term`
    # exempts them from rejecting cues.
    underpowered_for_leak = [{"genre": c["genre"], "n_docs": c["n_docs"]} for c in clusters
                             if c["n_docs"] < MIN_LEAK_SUPPORT]
    powered = [c for c in clusters if c["n_docs"] >= MIN_LEAK_SUPPORT]
    supported_at_leak_power = n_labelled // max(MIN_LEAK_SUPPORT, 1)
    docs_kept = sum(c["n_docs"] for c in clusters)
    lost_below = sum(len(grouped[k]) for k in too_small)
    lost_cap = sum(len(grouped[k]) for k in truncated)
    without_floor = sum(len(grouped[k]) for k in ranked[:effective_cap])
    # The cause of the loss, from the numbers: a long tail of kinds each under the floor is
    # fragmentation (labelling more documents keeps each kind under the same SHARE); genres too
    # small to test cues against each other is sample size.
    cause = ("fragmentation" if n_labelled and lost_below >= 0.2 * n_labelled else
             "cap" if truncated else
             "sample_size" if underpowered_for_leak else "none")
    parts = []
    if cause == "fragmentation":
        parts.append(
            f"{lost_below} of {n_labelled} labelled documents "
            f"({lost_below / n_labelled:.0%}) are in {len(too_small)} kind(s) each below the "
            f"{min_docs}-document floor ({min_share:.1%} of the sample). That is fragmentation, "
            f"not sample size: labelling more documents keeps each of these kinds under the same "
            f"share. Read `clusters_below_min_docs`; a bound document-type catalogue "
            f"(`--doc-types`), or the gate's `genre:` and `merge_types:genres` questions, decide "
            f"where they belong.")
    if truncated:
        parts.append(f"{len(truncated)} parent(s) clearing the floor were cut by "
                     f"`adapt.max_genres` ({effective_cap}), sending {lost_cap} document(s) to "
                     f"`?`.")
    if underpowered_for_leak:
        parts.append(
            f"{len(underpowered_for_leak)} of {len(clusters)} genre(s) hold fewer than "
            f"{MIN_LEAK_SUPPORT} documents each "
            f"({', '.join(g['genre'] for g in underpowered_for_leak[:6])}), so a cue "
            f"accepted in one of them was never challenged by the others. The fix is more "
            f"LABELLED DOCUMENTS — raise `adapt.grouping_docs` (currently {docs_kept} of "
            f"{n_labelled} labelled documents landed in a kept genre) so each of these kinds is "
            f"measured on enough documents to be tested. Lowering the genre cap does not help: it "
            f"is applied AFTER grouping, so it sends the smallest genres' documents to `?` rather "
            f"than fold them into a neighbour.")
    recommendation = (" ".join(parts) if parts else
                      "every genre clears the leak-support threshold, so a cue admitted in one "
                      "genre was testable against all the others")
    return {"clusters": clusters, "n_dropped_clusters": len(dropped),
            "dropped_examples": dropped[:10],
            "n_unassigned": sum(1 for v in groups.values() if v == "?"),
            "evidence_budget": {
                "n_labelled": n_labelled,
                "n_label_keys": len(table),
                "n_parents": len(ranked),
                "min_genre_share": min_share,
                "min_docs": min_docs,
                "min_docs_is": ("ceil(adapt.min_genre_share * n_labelled) — the SHARE is the "
                                "rule, this count is what it comes to on this sample, so the "
                                "same corpus yields the same genres at any sample size"),
                "max_genres_knob": max_genres,
                "effective_cap": effective_cap,
                "binding_constraint": binding,
                "loss_cause": cause,
                "docs_kept": docs_kept,
                "coverage_with_floor": round(docs_kept / n_labelled, 3) if n_labelled else 0.0,
                "coverage_without_floor": (round(without_floor / n_labelled, 3)
                                           if n_labelled else 0.0),
                "clusters_qualifying": len(big_enough),
                "clusters_below_min_docs": [{"key": k, "n_docs": len(grouped[k])}
                                            for k in too_small[:10]],
                "n_clusters_below_min_docs": len(too_small),
                "docs_lost_below_min_docs": lost_below,
                "clusters_truncated_by_cap": [{"key": k, "n_docs": len(grouped[k])}
                                              for k in truncated[:10]],
                "docs_lost_to_the_cap": lost_cap,
                "genres_underpowered_for_leak": underpowered_for_leak,
                "leak_support_threshold": MIN_LEAK_SUPPORT,
                "genres_that_can_reject_cues": len(powered),
                "docs_in_genres_that_can_reject_cues": sum(c["n_docs"] for c in powered),
                "genres_supported_at_leak_power": supported_at_leak_power,
                "leak_power_is": ("n_labelled // MIN_LEAK_SUPPORT: the number of genres that "
                                  "could ALL be large enough to reject a foreign cue by leak "
                                  "(`cues.py` exempts smaller ones from rejecting). NOT "
                                  "enforced — see cluster_labels' docstring"),
                "recommendation": recommendation,
                "read_this_as": ("every document in a dropped or truncated parent is now `?` — "
                                 "excluded from the genre denominators, counted as an "
                                 "out-of-genre observation by the cue tests, and not silently "
                                 "folded into a neighbour"),
            }}, groups


# ------------------------------------------------------------------------------ P0b

#: How many times P0b runs, each over a differently ordered label list. The run that agrees best
#: with the others (mean adjusted Rand index over documents) is kept, and the agreement is
#: reported as the grouping's stability.
TAXONOMY_RUNS = 3
#: The most label keys one P0b call is shown; any beyond stay parents of their own (reported).
MAX_TAXONOMY_KEYS = 800
#: Wordings shown per key.
TAXONOMY_SURFACES = 3
#: The most catalogue entries one P0b call is shown.
MAX_CATALOGUE_ENTRIES = 1000


def _catalogue_lines(catalogue: Sequence[Mapping]) -> list[str]:
    lines = []
    for e in catalogue[:MAX_CATALOGUE_ENTRIES]:
        syn = [s for s in (e.get("synonyms") or []) if s][:3]
        lines.append(f"{e['id']}\t{e['label']}" + (f"\t(also: {'; '.join(syn)})" if syn else ""))
    return lines


def _read_partition(items: Sequence[Mapping], *, ids: Mapping[str, LabelKey],
                    anchors: Mapping[str, dict],
                    catalogue_ids: set[str]) -> tuple[dict, dict, dict]:
    """One P0b reply as (key -> parent slug, parent slug -> meta, issues). Checked in code.

    An unknown label id is dropped, a label placed twice stays in its first parent, a label left
    out becomes a parent of its own, and an unknown catalogue id is dropped. All are counted.
    """
    by_key = {r.key: r for r in ids.values()}
    assign: dict[str, str] = {}
    parents: dict[str, dict] = {}
    issues: dict[str, list] = {"unknown_ids": [], "placed_twice": [], "left_out": [],
                               "unknown_catalogue_ids": [], "unknown_parent_ids": []}
    for item in items:
        pid = str(item.get("parent_id") or "").strip()
        if pid and pid in anchors:
            slug, name = anchors[pid]["slug"], anchors[pid]["name"]
            cat = anchors[pid].get("from_catalogue")
        else:
            if pid:
                issues["unknown_parent_ids"].append(pid)
            name = " ".join(str(item.get("value") or "").split())
            slug = _slug(name)
            cat = None
        members = item.get("members") or []
        if not isinstance(members, list):
            members = [members]
        placed = []
        for m in members:
            mid = str(m).strip()
            if mid not in ids:
                issues["unknown_ids"].append(mid)
                continue
            key = ids[mid].key
            if key in assign:
                issues["placed_twice"].append(mid)
                continue
            placed.append(key)
        if not placed:
            continue
        if not slug:
            name = by_key[placed[0]].label
            slug = _slug(name) or placed[0].replace(" ", "_")
        cid = str(item.get("catalogue_id") or "").strip()
        if cid and cid not in catalogue_ids:
            issues["unknown_catalogue_ids"].append(cid)
            cid = ""
        pm = parents.setdefault(slug, {"name": name, "from_catalogue": cat,
                                       "catalogue_match": "taxonomy" if cat else None})
        if cid and not pm.get("from_catalogue"):
            pm["from_catalogue"], pm["catalogue_match"] = cid, "taxonomy"
        for key in placed:
            assign[key] = slug
    for mid, row in ids.items():
        if row.key not in assign:
            issues["left_out"].append(mid)
            slug = _slug(row.label) or row.key.replace(" ", "_")
            assign[row.key] = slug
            parents.setdefault(slug, {"name": row.label, "from_catalogue": None,
                                      "catalogue_match": None})
    return assign, parents, issues


def _issue_summary(issues: Mapping[str, list]) -> dict:
    return {k: {"n": len(v), "examples": v[:5]} for k, v in issues.items() if v}


def _lexical_catalogue_marks(parents: dict, catalogue: Sequence[Mapping]) -> None:
    """Mark a parent `from_catalogue` when its name IS a catalogue label or synonym (exact, on the
    normalised form). Only where P0b gave no id; recorded as `catalogue_match: lexical`."""
    index: dict[str, str] = {}
    for e in catalogue:
        for s in (e.get("label"), *(e.get("synonyms") or [])):
            k = normalise_label(str(s or ""))
            if k:
                index.setdefault(k, str(e["id"]))
    for pm in parents.values():
        if pm.get("from_catalogue"):
            continue
        hit = index.get(normalise_label(str(pm.get("name") or "")))
        if hit:
            pm["from_catalogue"], pm["catalogue_match"] = hit, "lexical"


def induce_taxonomy(llm: LLMPort, labels: Mapping[str, str], *, max_genres: int, log: CallLog,
                    seed: str = "0", catalogue: Sequence[Mapping] | None = None,
                    catalogue_info: Mapping | None = None, previous: Mapping | None = None,
                    min_share: float | None = None, workers: int = 1,
                    breaker: Breaker | None = None, progress: Callable | None = None) -> dict:
    """P0b, then P0c: group P0's label keys into parent kinds of document. Returns the taxonomy.

    `TAXONOMY_RUNS` P0b calls, each over the same keys in a different order; a reply that cannot
    be parsed is retried once. The parents are the majority consensus of the usable runs
    (`consensus_partition`). With no usable reply the grouping falls back to head nouns
    (`head_noun_taxonomy`).

    `min_share` is the genre floor (`adapt.min_genre_share`). P0b is told what it comes to in
    documents, and P0c (`place_small_kinds`) then places each parent below it: folded into a kept
    parent of the same kind, pooled with siblings into a new one, or left. None skips P0c.

    `previous` is the taxonomy the last reading of this corpus kept, from the measurables in the
    same `--out`. When the label kinds have changed, keys it placed keep their parent and only
    new keys are sent, with the previous parents offered as `PARENTS ALREADY IN USE`, so a
    re-profile keeps genre names (and the gate answers keyed by them). It is used only when it
    was model-induced, over the same catalogue, and over a different set of label kinds (over
    the same set P0b is simply asked again); a fresh `--out` starts fresh.

    `catalogue` is an optional reference list of document types (`ports/catalogue.py`); P0b may
    place a parent on one of its ids, and code checks the id exists.
    """
    table = label_table(labels)
    n_labelled = sum(r.n for r in table)
    min_docs = max(1, ceil(min_share * n_labelled)) if min_share is not None else None
    catalogue = list(catalogue or [])
    cat_sha = (catalogue_info or {}).get("sha256")
    cat_ids = {str(e["id"]) for e in catalogue}

    # Used only when the label kinds changed: over the same kinds, P0b is asked the same prompts
    # (and replays from the cassette), so an unchanged corpus keeps its digest.
    usable_prev = (previous and previous.get("mode") == "induced"
                   and previous.get("catalogue_sha256") == cat_sha
                   and previous.get("assignments")
                   and set(previous["assignments"]) != {r.key for r in table})
    prev_assign = dict(previous["assignments"]) if usable_prev else {}
    prev_parents = dict(previous.get("parents") or {}) if usable_prev else {}
    fixed = {r.key: prev_assign[r.key] for r in table if r.key in prev_assign}
    new_rows = [r for r in table if r.key not in fixed]
    shown, not_shown = new_rows[:MAX_TAXONOMY_KEYS], new_rows[MAX_TAXONOMY_KEYS:]

    # Previous parents in use in this sample, offered as anchors.
    anchor_rows: dict[str, list[LabelKey]] = defaultdict(list)
    for r in table:
        if r.key in fixed:
            anchor_rows[fixed[r.key]].append(r)
    anchors: dict[str, dict] = {}
    for i, slug in enumerate(sorted(anchor_rows, key=lambda s: (-sum(r.n for r in anchor_rows[s]),
                                                                s)), 1):
        pm = prev_parents.get(slug) or {}
        anchors[f"p{i}"] = {"slug": slug, "name": pm.get("name") or slug.replace("_", " "),
                            "from_catalogue": pm.get("from_catalogue"),
                            "n": sum(r.n for r in anchor_rows[slug]),
                            "examples": [r.label for r in anchor_rows[slug][:3]]}

    base = {"prompt": PR.P0b.display, "n_keys": len(table), "n_keys_carried": len(fixed),
            "n_keys_shown": len(shown), "n_keys_not_shown": len(not_shown),
            "catalogue_sha256": cat_sha}

    def finish(tax: dict) -> dict:
        # The second pass may move a carried key into a kept parent, so the taxonomy's own
        # assignments win over the carried ones.
        assign = {**{r.key: s for r in not_shown
                     for s in [_slug(r.label) or r.key.replace(" ", "_")]},
                  **fixed, **tax["assignments"]}
        parents = {**{s: {"name": r.label, "from_catalogue": None, "catalogue_match": None}
                      for r in not_shown for s in [_slug(r.label) or r.key.replace(" ", "_")]},
                   **{a["slug"]: {"name": a["name"], "from_catalogue": a["from_catalogue"],
                                  "catalogue_match": (prev_parents.get(a["slug"]) or {})
                                  .get("catalogue_match")}
                      for a in anchors.values()},
                   **tax["parents"]}
        parents = {s: pm for s, pm in parents.items() if s in set(assign.values())}
        if catalogue:
            _lexical_catalogue_marks(parents, catalogue)
        return {**base, **tax, "assignments": dict(sorted(assign.items())),
                "parents": dict(sorted(parents.items()))}

    if not shown:
        return finish({"mode": "induced" if fixed else "lexical", "assignments": {},
                       "parents": {}, "runs": [],
                       "why": ("every label was placed by the previous reading" if fixed
                               else "no labels to group")})
    if len(shown) < 2 and not anchors:
        return finish({**_identity_taxonomy(shown, "lexical"), "runs": [],
                       "why": "one label kind; nothing to group"})

    ids = {f"k{i}": r for i, r in enumerate(shown, 1)}
    key_id = {r.key: i for i, r in ids.items()}

    def payload(run: int) -> str:
        rows = list(shown) if run == 0 else sorted(
            shown, key=lambda r: _rank(seed, "P0b", run, r.key))
        lines = []
        for r in rows:
            surf = " | ".join(f'"{s}"' for s, _ in r.surface.most_common(TAXONOMY_SURFACES))
            lines.append(f"{key_id[r.key]}\t{r.n} document(s)\t{surf}")
        return "\n".join(lines)

    ctx = [f"Aim for at most {max_genres} parents holding more than one label."]
    if min_docs:
        ctx += [f"A parent holding fewer than {min_docs} documents does not become a genre: its "
                f"documents go to no genre at all. Group narrower and broader versions of one "
                f"kind together, but never two different kinds."]
    if anchors:
        ctx += ["", "PARENTS ALREADY IN USE (kept from the previous reading of this document set; "
                    "to put a label under one, give its id as `parent_id` and keep its name):"]
        ctx += [f"{pid}\t{a['name']}\t{a['n']} document(s)\te.g. "
                + ", ".join(f'"{x}"' for x in a["examples"]) for pid, a in anchors.items()]
    if catalogue:
        name = (catalogue_info or {}).get("name", "a reference catalogue")
        ctx += ["", f"REFERENCE LIST of document types ({name}). Give an id as `catalogue_id` "
                    f"only when a parent IS that kind of document; most parents may have none:"]
        ctx += _catalogue_lines(catalogue)
    context = "\n".join(ctx)

    def thunk(run: int, extra: str = ""):
        return partial(ask, llm, PR.P0b, payload=payload(run),
                       context=context + (f"\n\n{extra}" if extra else ""),
                       label=f"taxonomy:{run}", exposure="aggregate")

    answers = list(fan_out([thunk(r) for r in range(TAXONOMY_RUNS)], workers=workers,
                           breaker=breaker, progress=progress, every=1,
                           label=f"{PR.P0b.display} runs:"))
    # One retry for a reply that failed or could not be parsed; a refusal is an answer.
    retry = [r for r, (items, meta, _res) in enumerate(answers)
             if meta.get("error") and not meta.get("refused")]
    if retry:
        again = fan_out([thunk(r, f"Your previous reply could not be used "
                                  f"({str(answers[r][1].get('error'))[:200]}). Reply with ONE "
                                  f"JSON object in the shape shown.") for r in retry],
                        workers=workers, breaker=breaker, progress=progress, every=1,
                        label=f"{PR.P0b.display} retries:")
        for r, triple in zip(retry, again):
            log.record("P0b", answers[r][2], ok=False, error=answers[r][1].get("error"))
            answers[r] = triple

    runs, parsed = [], {}
    for r, (items, meta, res) in enumerate(answers):
        log.record("P0b", res, ok=not meta.get("error"), error=meta.get("error"),
                   dropped=len(meta.get("dropped", [])))
        rec = {"run": r, "usable": False}
        if meta.get("error"):
            rec["error"] = str(meta["error"])[:300]
        elif meta.get("refused") or not items:
            rec["error"] = "refused: " + str(meta.get("note") or "")[:200]
        else:
            assign, parents, issues = _read_partition(items, ids=ids, anchors=anchors,
                                                      catalogue_ids=cat_ids)
            if len(issues["left_out"]) == len(ids):
                rec["error"] = "no label id placed"
            else:
                rec["usable"] = True
                parsed[r] = (assign, parents)
            rec["issues"] = _issue_summary(issues)
            rec["n_parents"] = len(set(assign.values()))
        runs.append(rec)

    if not parsed:
        fb = head_noun_taxonomy(shown)
        out = finish({**fb, "runs": runs,
                      "why": (f"no usable {PR.P0b.display} reply in {TAXONOMY_RUNS} run(s); "
                              "labels sharing a head noun are grouped instead")})
        if progress:
            progress(f"{PR.P0b.display}: no usable reply; head-noun fallback")
        return out

    # Consensus over the usable runs: two label kinds share a parent when a majority of runs put
    # them together. Taking one run instead would let an outlier run (one that splits the labels
    # into many small parents) decide the genres.
    consensus_assign, consensus_parents = consensus_partition(
        [parsed[r] for r in sorted(parsed)], rows=shown)
    stability = _agreement(shown, [parsed[r][0] for r in sorted(parsed)], consensus_assign)
    stability.update({"runs_usable": len(parsed), "runs_asked": TAXONOMY_RUNS})
    assign, parents = consensus_assign, consensus_parents
    second = None
    if min_docs:
        assign, parents, second = place_small_kinds(
            llm, table=table, assign={**fixed, **assign},
            parents={**{a["slug"]: {"name": a["name"], "from_catalogue": a["from_catalogue"],
                                    "catalogue_match": None} for a in anchors.values()},
                     **parents},
            min_docs=min_docs, log=log, seed=seed, workers=workers, breaker=breaker,
            progress=progress)
    if progress:
        progress(f"{PR.P0b.display}: {len(shown)} label kind(s) -> "
                 f"{len(set(consensus_assign.values()))} parent(s) by consensus of "
                 f"{len(parsed)}/{TAXONOMY_RUNS} run(s) (ARI to the consensus "
                 f"{stability['mean_ari_to_consensus']})"
                 + (f"; second pass: {second['summary']}" if second else ""))
    return finish({"mode": "induced", "assignments": assign, "parents": parents, "runs": runs,
                   "stability": stability, **({"second_pass": second} if second else {})})


def _doc_labels(rows: Sequence[LabelKey], assign: Mapping[str, str]) -> dict[str, str]:
    """Each document's parent, so a large key weighs as much as the documents it holds."""
    return {d: assign[r.key] for r in rows if r.key in assign for d in r.docs}


def _agreement(rows: Sequence[LabelKey], partitions: Sequence[Mapping[str, str]],
               consensus: Mapping[str, str]) -> dict:
    """Adjusted Rand index over documents: between every pair of runs, and each run against the
    consensus."""
    from ..stats import ari
    by_doc = [_doc_labels(rows, p) for p in partitions]
    cons = _doc_labels(rows, consensus)
    pair = [{"runs": [i, j], "ari": round(ari(by_doc[i], by_doc[j]), 4)}
            for i in range(len(by_doc)) for j in range(i + 1, len(by_doc))]
    to_cons = [round(ari(b, cons), 4) for b in by_doc]
    return {"pairwise_ari": pair,
            "mean_ari": round(sum(p["ari"] for p in pair) / len(pair), 4) if pair else None,
            "ari_to_consensus": to_cons,
            "mean_ari_to_consensus": round(sum(to_cons) / len(to_cons), 4) if to_cons else None,
            "how": ("each run sees the same labels in a different order; adjusted Rand index over "
                    "documents between every pair of runs and between each run and the consensus "
                    "kept")}


def consensus_partition(runs: Sequence[tuple[Mapping[str, str], Mapping[str, dict]]], *,
                        rows: Sequence[LabelKey]) -> tuple[dict, dict]:
    """Majority co-assignment over runs. Returns (key -> parent slug, parent slug -> meta).

    Two keys join when more than half the runs place them under one parent (both, with two runs;
    the run itself, with one). Components are the parents. Each parent takes the name its members
    were most often given, weighted by documents; components that end up with one name are one
    parent. Its catalogue id is the one most of its members' parents carried.
    """
    keys = [r.key for r in rows if all(r.key in a for a, _p in runs)]
    need = len(runs) // 2 + 1
    root = {k: k for k in keys}

    def find(x: str) -> str:
        while root[x] != x:
            root[x] = x = root[root[x]]
        return x

    by_parent = [defaultdict(list) for _ in runs]
    for i, (a, _p) in enumerate(runs):
        for k in keys:
            by_parent[i][a[k]].append(k)
    votes: Counter = Counter()
    for groups in by_parent:
        for members in groups.values():
            members = sorted(members)
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    votes[(members[x], members[y])] += 1
    for (x, y), v in sorted(votes.items()):
        if v >= need:
            rx, ry = find(x), find(y)
            if rx != ry:
                root[max(rx, ry)] = min(rx, ry)
    comps: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        comps[find(k)].append(k)
    n_of = {r.key: r.n for r in rows}
    assign: dict[str, str] = {}
    parents: dict[str, dict] = {}
    for members in comps.values():
        names: Counter = Counter()
        cats: Counter = Counter()
        for a, p in runs:
            for k in members:
                names[a[k]] += n_of[k]
                cid = (p.get(a[k]) or {}).get("from_catalogue")
                if cid:
                    cats[cid] += n_of[k]
        slug = sorted(names.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        meta = next((p[slug] for _a, p in runs if slug in p), {"name": slug.replace("_", " ")})
        pm = parents.setdefault(slug, {"name": meta.get("name") or slug.replace("_", " "),
                                       "from_catalogue": None, "catalogue_match": None})
        if cats and not pm["from_catalogue"]:
            pm["from_catalogue"] = sorted(cats.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            pm["catalogue_match"] = "taxonomy"
        for k in members:
            assign[k] = slug
    return assign, parents


def place_small_kinds(llm: LLMPort, *, table: Sequence[LabelKey], assign: Mapping[str, str],
                      parents: Mapping[str, dict], min_docs: int, log: CallLog, seed: str = "0",
                      workers: int = 1, breaker: Breaker | None = None,
                      progress: Callable | None = None) -> tuple[dict, dict, dict | None]:
    """P0c: the parents below the floor, put to the model beside the parents that clear it.

    Each small parent is folded into a kept parent of the same kind, pooled with small parents
    that share its form and function into a new parent, or left alone. `TAXONOMY_RUNS` runs; a
    move stands when a majority of usable runs make it. Code checks every id, never joins two kept
    parents, and keeps a pooled parent only if it clears the floor. Returns (assign, parents,
    record); the record is None when there was nothing to place.
    """
    size: Counter = Counter()
    kids: dict[str, list[LabelKey]] = defaultdict(list)
    for r in table:
        if r.key in assign:
            size[assign[r.key]] += r.n
            kids[assign[r.key]].append(r)
    kept = sorted((s for s in size if size[s] >= min_docs), key=lambda s: (-size[s], s))
    small = sorted((s for s in size if size[s] < min_docs), key=lambda s: (-size[s], s))
    if not kept and len(small) < 2 or not small:
        return dict(assign), dict(parents), None
    gid = {f"g{i}": s for i, s in enumerate(kept, 1)}
    sid = {f"s{i}": s for i, s in enumerate(small, 1)}

    def line(i: str, s: str) -> str:
        ex = ", ".join(f'"{r.label}"' for r in kids[s][:3])
        return f"{i}\t{(parents.get(s) or {}).get('name') or s}\t{size[s]} document(s)\te.g. {ex}"

    context = "\n".join(
        [f"A parent needs at least {min_docs} documents to become a genre; a smaller one sends "
         f"its documents to no genre at all.", "",
         "KEPT PARENTS (each already clears that floor):"]
        + [line(i, s) for i, s in gid.items()])

    def payload(run: int) -> str:
        order = list(sid) if run == 0 else sorted(sid, key=lambda i: _rank(seed, "P0c", run, i))
        return "\n".join(line(i, sid[i]) for i in order)

    answers = list(fan_out(
        [partial(ask, llm, PR.P0c, payload=payload(r), context=context,
                 label=f"small_kinds:{r}", exposure="aggregate") for r in range(TAXONOMY_RUNS)],
        workers=workers, breaker=breaker, progress=progress, every=1,
        label=f"{PR.P0c.display} runs:"))
    runs, moves = [], []
    for r, (items, meta, res) in enumerate(answers):
        log.record("P0c", res, ok=not meta.get("error"), error=meta.get("error"),
                   dropped=len(meta.get("dropped", [])))
        if meta.get("error") or meta.get("refused"):
            runs.append({"run": r, "usable": False,
                         "error": str(meta.get("error") or "refused")[:300]})
            continue
        dest: dict[str, str] = {}
        names: dict[str, str] = {}
        bad: list[str] = []
        for n, item in enumerate(items):
            into = str(item.get("into") or "").strip()
            members = [str(m).strip() for m in (item.get("members") or [])
                       if isinstance(item.get("members"), list)]
            ok = [m for m in members if m in sid and m not in dest]
            bad += [m for m in members if m not in sid]
            if into in gid:
                for m in ok:
                    dest[m] = f"kept:{gid[into]}"
            elif len(ok) >= 2:
                for m in ok:
                    dest[m] = f"pool:{r}:{n}"
                names[f"pool:{r}:{n}"] = " ".join(str(item.get("value") or "").split())
        moves.append((dest, names))
        runs.append({"run": r, "usable": True, "n_moved": len(dest),
                     **({"unknown_ids": bad[:5]} if bad else {})})
    if not moves:
        return dict(assign), dict(parents), {"runs": runs, "summary": "no usable reply"}

    need = len(moves) // 2 + 1
    # Folds: a small parent goes to the kept parent most runs chose, if a majority chose it.
    fold: dict[str, str] = {}
    for i in sid:
        votes = Counter(d[i] for d, _n in moves if d.get(i, "").startswith("kept:"))
        if votes:
            target, v = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            if v >= need:
                fold[i] = target[5:]
    # Pools: small parents a majority of runs pooled together, among those not folded.
    free = [i for i in sid if i not in fold]
    root = {i: i for i in free}

    def find(x: str) -> str:
        while root[x] != x:
            root[x] = x = root[root[x]]
        return x

    for x in range(len(free)):
        for y in range(x + 1, len(free)):
            a, b = free[x], free[y]
            v = sum(1 for d, _n in moves
                    if d.get(a, "").startswith("pool:") and d.get(a) == d.get(b))
            if v >= need:
                ra, rb = find(a), find(b)
                if ra != rb:
                    root[max(ra, rb, key=lambda z: int(z[1:]))] = min(ra, rb,
                                                                     key=lambda z: int(z[1:]))
    pools: dict[str, list[str]] = defaultdict(list)
    for i in free:
        pools[find(i)].append(i)
    new_assign = dict(assign)
    new_parents = {s: dict(pm) for s, pm in parents.items()}
    pooled = []
    for i, target in sorted(fold.items()):
        for r in kids[sid[i]]:
            new_assign[r.key] = target
    for members in pools.values():
        if len(members) < 2 or sum(size[sid[i]] for i in members) < min_docs:
            continue
        name_votes: Counter = Counter()
        for d, n in moves:
            for i in members:
                if d.get(i, "").startswith("pool:"):
                    name_votes[n.get(d[i], "")] += size[sid[i]]
        name = sorted(((k, v) for k, v in name_votes.items() if k),
                      key=lambda kv: (-kv[1], kv[0]))
        name = name[0][0] if name else (parents.get(sid[members[0]]) or {}).get("name", "")
        slug = _slug(name) or sid[members[0]]
        while slug in new_parents and slug not in {sid[i] for i in members}:
            slug += "_pooled"
        new_parents[slug] = {"name": name, "from_catalogue": None, "catalogue_match": None}
        for i in members:
            for r in kids[sid[i]]:
                new_assign[r.key] = slug
        pooled.append({"parent": slug, "from": sorted(sid[i] for i in members),
                       "n_docs": sum(size[sid[i]] for i in members)})
    used = set(new_assign.values())
    new_parents = {s: pm for s, pm in new_parents.items() if s in used}
    n_fold_docs = sum(size[sid[i]] for i in fold)
    n_pool_docs = sum(p["n_docs"] for p in pooled)
    record = {"runs": runs, "n_small": len(sid), "n_kept": len(gid),
              "folded": [{"from": sid[i], "into": t, "n_docs": size[sid[i]]}
                         for i, t in sorted(fold.items())],
              "pooled": pooled,
              "summary": (f"{len(fold)} small parent(s) ({n_fold_docs} docs) folded into kept "
                          f"ones, {len(pooled)} new parent(s) pooled ({n_pool_docs} docs), "
                          f"{len(sid) - len(fold) - sum(len(p['from']) for p in pooled)} left")}
    return new_assign, new_parents, record


# ------------------------------------------------------------------------------ uniformity

#: Path segments that name a document's status rather than its kind. Reported to the gate as
#: evidence for authority, never used to group.
STATUS_WORDS = frozenset("draft drafts approved final superseded obsolete archive archived "
                         "effective retired signed executed current old".split())
_VERSIONED = re.compile(r"(?i)(?:^|[^a-z])(?:v|ver|version|rev|revision)[ ._-]?\d+")
#: A minority this large in a parent is reported as a mix.
MIX_SHARE = 0.2


def _tabular(text: str) -> bool:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    cells = sum(1 for ln in lines if ln.count("|") >= 2 or ln.count("\t") >= 2)
    return cells / len(lines) >= 0.4


def parent_uniformity(cluster: Mapping, *, windows: Mapping[str, str],
                      docs: Mapping[str, DocRecord], members: Sequence[str]) -> dict:
    """What a person should check before accepting a parent: layout, versioning, status folders
    and head nouns across its documents. Reported to the gate; changes nothing."""
    n = len(members)
    tab = sum(1 for d in members if _tabular(windows.get(d, "")))
    ver = 0
    status: Counter = Counter()
    for d in members:
        rec = docs.get(d)
        if rec is None:
            continue
        rel = str((rec.extra or {}).get("rel_path") or rec.text_path)
        if _VERSIONED.search(rel.rsplit("/", 1)[-1]):
            ver += 1
        segs = {s.strip().lower() for s in rel.replace("\\", "/").split("/")[:-1]}
        for w in segs & STATUS_WORDS:
            status[w] += 1
    heads: Counter = Counter()
    for ch in cluster.get("children") or []:
        heads[head_noun(ch["label"]) or ch["label"]] += int(ch["n_docs"])
    flags = []
    if n and min(tab, n - tab) >= MIX_SHARE * n:
        flags.append("layout_mixed")
    if n and min(ver, n - ver) >= MIX_SHARE * n:
        flags.append("versioned_mixed")
    if sum(1 for v in status.values() if v >= 0.1 * n) >= 2:
        flags.append("status_folders_differ")
    if sum(1 for v in heads.values() if v >= MIX_SHARE * max(n, 1)) >= 2:
        flags.append("children_head_nouns_differ")
    return {"n_docs": n, "tabular_share": round(tab / n, 3) if n else 0.0,
            "versioned_share": round(ver / n, 3) if n else 0.0,
            "status_folders": dict(status.most_common()),
            "head_nouns": dict(heads.most_common(8)), "flags": flags}


def label_document_kinds(view: CorpusView, llm: LLMPort, *, docs: Sequence[DocRecord],
                         head: int, tail: int, max_genres: int, log: CallLog,
                         min_share: float = 0.025, workers: int = 1, seed: str = "0",
                         catalogue: Sequence[Mapping] | None = None,
                         catalogue_info: Mapping | None = None,
                         previous_taxonomy: Mapping | None = None,
                         breaker: Breaker | None = None,
                         progress: Callable | None = None) -> tuple[dict, dict]:
    """Label each sampled document (P0), group the labels (P0b), then cluster into genres.

    Documents are read on this thread first; only the model calls fan out (module invariant
    1). Results are folded in submission order (invariant 2).
    """
    windows = [(doc, window(view, doc, head, tail)) for doc in docs]
    windows = [(doc, text) for doc, text in windows if text]
    results = fan_out(
        [partial(ask, llm, PR.P0, payload=f"--- doc id: {doc.doc_id} ---\n{text}",
                 label=doc.doc_id, exposure="sampled") for doc, text in windows],
        workers=workers, breaker=breaker, progress=progress, every=25,
        label=f"{PR.P0.display} documents labelled:")
    labels: dict[str, str] = {}
    refusals = 0
    for (doc, _), (items, meta, result) in zip(windows, results):
        log.record("P0", result, ok=not meta.get("error"), error=meta.get("error"),
                   dropped=len(meta.get("dropped", [])))
        if meta.get("refused"):
            refusals += 1
        if items:
            labels[doc.doc_id] = str(items[0]["value"])
    taxonomy = induce_taxonomy(llm, labels, max_genres=max_genres, log=log, seed=seed,
                               catalogue=catalogue, catalogue_info=catalogue_info,
                               previous=previous_taxonomy, min_share=min_share,
                               workers=workers, breaker=breaker, progress=progress)
    info, groups = cluster_labels(labels, max_genres=max_genres, min_share=min_share,
                                  taxonomy=taxonomy)
    text_by_id = {doc.doc_id: text for doc, text in windows}
    rec_by_id = {doc.doc_id: doc for doc in docs}
    for c in info["clusters"]:
        members = [d for d, g in groups.items() if g == c["genre"]]
        c["uniformity"] = parent_uniformity(c, windows=text_by_id, docs=rec_by_id,
                                            members=members)
    # `source` is the mode, `induced_by` the prompt that did the labelling, `grouped_by` how
    # the labels became parents.
    info.update({"source": "induced", "induced_by": PR.P0.display,
                 "mode": taxonomy["mode"],
                 "grouped_by": (PR.P0b.display if taxonomy["mode"] == "induced" else
                                "head noun (fallback)" if taxonomy["mode"] == "head_noun_fallback"
                                else "exact label"),
                 "taxonomy": taxonomy,
                 **({"catalogue": dict(catalogue_info)} if catalogue_info else {}),
                 "n_labelled": len(labels), "n_asked": len(docs),
                 "refusals": refusals,
                 "labels": labels})
    return info, groups


# ------------------------------------------------------------------------------ the rounds

@dataclass
class _Slot:
    """One planned model call: how to make it, and where its answer belongs.

    `group` is the pool key: a genre, or `""` for a corpus-level leaf. `label` is what the
    cassette and ledger record (`"corpus"` for corpus-level prompts).
    """

    spec: PR.PromptSpec
    group: str
    label: str
    payload: str
    context: str = ""

    def thunk(self, llm: LLMPort) -> Callable[[], tuple]:
        return partial(ask, llm, self.spec, payload=self.payload, context=self.context,
                       label=self.label)


def propose_rounds(view: CorpusView, llm: LLMPort, *, docs: Sequence[DocRecord],
                   groups: Mapping[str, str], genres: Sequence[str], rounds: int, n_docs: int,
                   head: int, tail: int, seed: str, log: CallLog,
                   include_optional: bool, workers: int = 1, breaker: Breaker | None = None,
                   progress: Callable | None = None) -> tuple[dict[tuple, Proposal], list[dict]]:
    """M rounds over the 11 leaf prompts. Returns (proposals, per-round records).

    Three phases:

    1. Plan, on this thread: every round's sample, payload and slot. All corpus I/O happens here.
    2. Call, concurrently, in two waves: every slot except P2, then the P2 slots, whose context
       is the entity classes P1 found.
    3. Fold, on this thread, in plan order, so the pool matches a serial run.
    """
    pool: dict[tuple, Proposal] = {}
    records: list[dict] = []

    def add(spec: PR.PromptSpec, group: str, items: list[dict], round_idx: int) -> None:
        for item in items:
            value = item["value"]
            value = " ".join(str(value).split()) if not isinstance(value, list) else \
                "|".join(str(v).strip().lower() for v in value)
            # Normalise identifier leaves before building `key`, so spelling variants pool as one
            # proposal.
            written = value
            if spec.leaf in IDENTIFIER_LEAVES:
                value = normalise_identifier(value)
            key = (spec.leaf, group, value.lower())
            prop = pool.get(key)
            if prop is None:
                prop = Proposal(leaf=spec.leaf or "", probe=spec.id, group=group, value=value)
                pool[key] = prop
            prop.rounds.add(round_idx)
            prop.evidence.update(str(e) for e in item.get("evidence", []))
            for k, v in item.items():
                if k in ("value", "evidence"):
                    continue
                prop.extras.setdefault(k, v)
            if written != value:
                # Keep the model's own wording so the correction can be audited.
                prop.extras.setdefault("as_written", written)

    # -- phase 1: plan every call, deterministically, before any of them runs -------------
    plans: list[tuple[int, dict, list[_Slot]]] = []
    for r in range(1, rounds + 1):
        sample = stratified_sample(docs, n_docs, strata=groups, seed=seed, round_idx=r)
        rec = {"round": r, "n_docs": len(sample), "doc_ids": [d.doc_id for d in sample],
               "genres_present": sorted({groups.get(d.doc_id, "?") for d in sample}),
               "errors": []}
        body = docs_payload(view, sample, head, tail)

        # Corpus-level, in the serial order. P2's context is left empty here and filled from
        # P1's answer between the two waves.
        slots = [_Slot(PR.P1, "", "corpus", body), _Slot(PR.P2, "", "corpus", body)]
        for spec, payload in ((PR.P6, paths_payload(sample)), (PR.P7, names_payload(sample)),
                              (PR.P8, body), (PR.P11, body)):
            if spec.optional and not include_optional:
                continue
            slots.append(_Slot(spec, "", "corpus", payload))

        # P12 compares groups, so it needs at least two in the sample; otherwise it is skipped.
        # `fanout_count` counts P12 unconditionally, so the estimate can overstate by one.
        present = [g for g in genres if any(groups.get(d.doc_id) == g for d in sample)]
        if len(present) >= 2:
            slots.append(_Slot(PR.P12, "", "corpus",
                               groups_payload(view, sample, groups=groups, genres=present,
                                              per_genre=MERGE_DOCS_PER_GENRE,
                                              head=MERGE_HEAD_CHARS, tail=MERGE_TAIL_CHARS)))
        else:
            rec["merge_probe_skipped"] = f"{len(present)} group(s) in this sample; a pair needs 2"

        if include_optional:
            slots.append(_Slot(PR.P9, "", "corpus", body))

        for genre in genres:
            members = [d for d in sample if groups.get(d.doc_id) == genre]
            if not members:
                # Recorded because a genre absent from a round has lower m/M for sampling reasons.
                rec.setdefault("genres_absent", []).append(genre)
                continue
            gbody = docs_payload(view, members, head, tail)
            slots.append(_Slot(PR.P3, genre, genre, gbody))
            slots.append(_Slot(PR.P4, genre, genre, gbody))
            slots.append(_Slot(PR.P5, genre, genre, names_payload(members)))
        plans.append((r, rec, slots))

    # -- phase 2: call ------------------------------------------------------------------
    answers: dict[tuple[int, int], tuple] = {}

    def _wave(coords: list[tuple[int, int]], label: str) -> None:
        if not coords:
            return
        thunks = [plans[pi][2][si].thunk(llm) for pi, si in coords]
        for coord, triple in zip(coords, fan_out(thunks, workers=workers, breaker=breaker,
                                                 progress=progress, label=label, every=5)):
            answers[coord] = triple

    _wave([(pi, si) for pi, (_, _, slots) in enumerate(plans)
           for si, s in enumerate(slots) if s.spec is not PR.P2], "round calls")

    for pi, (_, _, slots) in enumerate(plans):
        p1 = next((answers[(pi, si)][0] for si, s in enumerate(slots) if s.spec is PR.P1), [])
        for si, s in enumerate(slots):
            if s.spec is PR.P2:
                s.context = "Entity classes found so far:\n" + "\n".join(
                    f"- {i['value']}" for i in p1) if p1 else ""
    _wave([(pi, si) for pi, (_, _, slots) in enumerate(plans)
           for si, s in enumerate(slots) if s.spec is PR.P2],
          f"{PR.P2.display} (needs {PR.P1.display})")

    # -- phase 3: fold, in plan order --------------------------------------------------
    for pi, (r, rec, slots) in enumerate(plans):
        for si, slot in enumerate(slots):
            items, meta, res = answers[(pi, si)]
            log.record(slot.spec.id, res, ok=not meta.get("error"), error=meta.get("error"),
                       dropped=len(meta.get("dropped", [])))
            add(slot.spec, slot.group, items, r)
            if meta.get("error"):
                # Record every probe failure in the round, with its group, so the artefact shows
                # which genre went unmeasured.
                rec["errors"].append({"probe": slot.spec.id, "error": meta["error"],
                                      **({"group": slot.group} if slot.group else {})})
        records.append(rec)
        if progress:
            progress(f"round {r}/{rounds}: {log.n} calls, {len(pool)} distinct proposals")
    return pool, records


# ------------------------------------------------------------------------------ consolidate

def consolidate_thunk(llm: LLMPort, *, leaf: str, group: str, props: Sequence[Proposal],
                      m_total: int, target: int | None) -> tuple[Callable[[], tuple], list[dict]]:
    """The plan half of `consolidate`: `(deferred call, rows)`.

    Split out so consolidate calls can fan out. `rows` is a pure function of the proposals and
    is computed on the calling thread.
    """
    rows = [p.as_dict(m_total) for p in props]
    listing = "\n".join(
        f"{i + 1}. {r['value']}   [seen in {r['m']}/{r['M']} rounds, "
        f"{r['n_evidence']} documents]" for i, r in enumerate(rows))
    context = (f"Leaf: {leaf}\n"
               f"Group: {group or '(whole corpus)'}\n"
               f"Rounds run: {m_total}\n"
               + (f"Keep at most {target} items.\n" if target else ""))
    return partial(ask, llm, PR.CONSOLIDATE, payload=listing, context=context,
                   label=f"{leaf}:{group}", target=target), rows


def consolidate(llm: LLMPort, *, leaf: str, group: str, props: Sequence[Proposal],
                m_total: int, target: int | None, log: CallLog) -> dict:
    """One call per leaf: merge, name the merges, rank, cut to target, flag uncertainty.

    Runs before the human, per leaf; its shortlist has no authority and must still clear the
    statistics (unlike Stage 3's synthesis, which runs after ratification).

    Plan, call and fold run serially here; `run_stage1` runs the call in a worker.
    """
    thunk, rows = consolidate_thunk(llm, leaf=leaf, group=group, props=props, m_total=m_total,
                                    target=target)
    return consolidate_fold(leaf=leaf, group=group, rows=rows, m_total=m_total,
                            answer=thunk(), log=log)


def consolidate_fold(*, leaf: str, group: str, rows: list[dict], m_total: int,
                     answer: tuple, log: CallLog) -> dict:
    """The record-and-carry-forward half of `consolidate`. Main thread only — it writes the log."""
    items, meta, _res = answer
    log.record("CONSOLIDATE", _res, ok=not meta.get("error"), error=meta.get("error"),
               dropped=len(meta.get("dropped", [])))

    # Carry evidence forward in code: the model saw only wordings and counts, so a shortlisted
    # item's support is the union of the merged proposals' evidence.
    claimed = set()
    for item in items:
        # CONSOLIDATE chooses its own wording, which may reintroduce spaces on an identifier
        # leaf. Normalise before the fallback below, which matches on the value.
        if leaf in IDENTIFIER_LEAVES:
            written = " ".join(str(item.get("value", "")).split())
            item["value"] = normalise_identifier(written)
            if written != item["value"]:
                item["as_written"] = written
        merged = [i for i in (item.get("merged_from") or []) if isinstance(i, int)]
        sources = [rows[i - 1] for i in merged if 1 <= i <= len(rows)]
        if not sources:
            # No usable back-reference: fall back to an exact wording match so the item is not
            # left unverifiable, and record that the link was reconstructed rather than given.
            sources = [r for r in rows if r["value"].lower() == str(item["value"]).lower()]
            item["merged_from_recovered"] = bool(sources)
        claimed.update(r["value"] for r in sources)
        ev: set[str] = set()
        for r in sources:
            ev.update(r["evidence"])
        item["evidence"] = sorted(ev)[:20]
        item["n_evidence"] = len(ev)
        # The rounds in which ANY merged wording appeared: one concept proposed under a different
        # name each round is stable, though no single name is.
        item["m"] = len({rd for r in sources for rd in (r.get("rounds_seen") or [])}) or \
            max((r["m"] for r in sources), default=0)
        item["M"] = m_total
        item["stability"] = round(item["m"] / m_total, 3) if m_total else 0.0
        item["merged_values"] = [r["value"] for r in sources][:12]
        # Carry the proposals' extra fields (`role`, venue bounds, `instances`) forward the same
        # way; CONSOLIDATE never sees them. `setdefault`: fields CONSOLIDATE sets itself win.
        for r in sources:
            for k, v in (r.get("extras") or {}).items():
                item.setdefault(k, v)

    orphans = [r["value"] for r in rows if r["value"] not in claimed]
    return {"leaf": leaf, "group": group, "n_in": len(rows), "n_out": len(items),
            "items": items, "meta": meta,
            # Reported so dropped input is visible.
            "n_unclaimed": len(orphans), "unclaimed_examples": orphans[:10]}


# ------------------------------------------------------------------------------ orchestration

def round_budget(cfg: Knobs, *, n_genres: int, n_docs: int, rounds: int,
                 include_optional: bool = True) -> dict:
    """What the M rounds will cost, computed after P0 so the genre count is measured.

    `n_types` is 0 because no measurable prompt fans out over entity types. `consolidate_calls`
    is per (leaf, group), the same fan-out as one round, and is an upper bound: a leaf whose
    proposals all fall below `adapt.min_stability` gets no call.
    """
    fan = fanout_count(n_genres, 0, include_optional=include_optional)
    return {"rounds_M": rounds, "docs_per_round_N": n_docs,
            "calls_per_round": fan["total_per_round"],
            "round_calls": fan["total_per_round"] * rounds,
            "consolidate_calls": fan["total_per_round"],
            "consolidate_is_upper_bound": True}


def run_stage1(view: CorpusView, llm: LLMPort, cfg: Knobs, *,
               include_optional: bool = False, seed: str = "0",
               scan_chars: int | None = None, workers: int = 1,
               previous: Mapping | None = None,
               catalogue: Sequence[Mapping] | None = None,
               catalogue_info: Mapping | None = None,
               progress: Callable | None = None, telemetry=None) -> dict:
    """The whole of Stage 1. Returns the `content` block of the measurables artefact.

    Takes a corpus only; there is no parameter for an existing profile, so the result is a
    function of this corpus alone.

    `previous` is the `content` block of the measurables artefact this run supersedes. Its
    `corpus` block numbers the corpus generation (`corpus.corpus_generations`), and its
    `grouping.taxonomy` lets label kinds it already placed keep their parent (`induce_taxonomy`),
    so genre names stay stable across readings. No candidate, ruling or threshold carries over.

    `catalogue` is an optional reference list of document types (`ports/catalogue.py`), offered
    to P0b; `catalogue_info` is its provenance, recorded in `grouping.catalogue`.

    `workers` defaults to 1 (serial), as on the CLI. It is not recorded in the content,
    since it must not change the digest.

    `telemetry` is an optional buffering sink (`ports/store.Telemetry`) that receives the
    per-probe ledger and document roles; it does no I/O here, so the content is the same with or
    without it.
    """
    from .checks import measure_and_verify           # local: keeps the import graph acyclic

    docs = list(view.docs)
    if not docs:
        raise ValueError("empty corpus view — nothing to measure")
    log = CallLog()
    # One breaker for the whole stage, at the engine's threshold (`fail_abort_consec()`): that
    # many consecutive failures means the gateway or quota is gone.
    breaker = Breaker()
    head, tail = cfg.i("adapt.head_chars"), cfg.i("adapt.tail_chars")

    # -- grouping -------------------------------------------------------------------
    # Genres are always induced from the text; corpus ground-truth labels are not used.
    sample = stratified_sample(docs, min(cfg.i("adapt.grouping_docs"), len(docs)),
                               strata={}, seed=seed, round_idx=0)
    ginfo, groups = label_document_kinds(view, llm, docs=sample, head=head, tail=tail,
                           max_genres=cfg.i("adapt.max_genres"), log=log,
                           # A share of the labelled sample; see cluster_labels.
                           min_share=cfg.f("adapt.min_genre_share"), seed=seed,
                           catalogue=catalogue, catalogue_info=catalogue_info,
                           previous_taxonomy=((previous or {}).get("grouping") or {})
                           .get("taxonomy"),
                           workers=workers, breaker=breaker, progress=progress)
    eb = ginfo.get("evidence_budget", {})
    if progress and eb:
        progress(f"document kinds: {len(ginfo['clusters'])} genre(s) from {eb['n_labelled']} "
                 f"labelled docs in {eb['n_label_keys']} label kind(s), grouped by "
                 f"{ginfo['grouped_by']} into {eb['n_parents']} parent(s); coverage "
                 f"{eb['coverage_with_floor']:.0%} (cap {eb['effective_cap']}, "
                 f"binding: {eb['binding_constraint']}); "
                 f"{eb['n_clusters_below_min_docs']} parent(s) below the "
                 f"{eb['min_genre_share']:.1%} share floor "
                 f"({eb['min_docs']} doc(s) here) took "
                 f"{eb['docs_lost_below_min_docs']} doc(s) to `?`; "
                 f"{len(eb['genres_underpowered_for_leak'])} genre(s) below the "
                 f"{eb['leak_support_threshold']}-doc leak-power threshold "
                 f"(evidence supports ~{eb['genres_supported_at_leak_power']})")

    genres = [c["genre"] for c in ginfo["clusters"]]
    if not genres:
        # `genres` defaults to `()` in the engine and `entity_types` never needs a genre, so
        # the run degrades to a corpus-level-only profile rather than failing, and records it.
        ginfo["degraded"] = ("no genre cluster reached the minimum size; the per-genre prompts "
                            "(GENRE_NAME, GENRE_CUES, FILENAME_TOKENS) were not run. `genres` "
                            "defaults to () in the engine, so a genre-free profile is still "
                            "valid — it just carries no classifier signal.")

    # -- rounds ---------------------------------------------------------------------
    n_docs = cfg.i("adapt.sample_docs") or max(6 * max(len(genres), 1), 12)
    frame = [d for d in docs if groups.get(d.doc_id, "?") != "?"] or docs
    if progress:
        b = round_budget(cfg, n_genres=len(genres), n_docs=n_docs,
                         rounds=cfg.i("adapt.rounds"), include_optional=include_optional)
        # The whole model spend after P0. `calls_per_round` comes from `leaves.fanout_count`.
        progress(f"budget from here: {b['rounds_M']} rounds x {b['calls_per_round']} calls "
                 f"= {b['round_calls']}, then at most {b['consolidate_calls']} consolidate "
                 f"(one per leaf per genre, fewer if a leaf misses the stability floor), and "
                 f"nothing after that ({log.n} calls spent so far on {PR.P0.display}); "
                 f"{workers} worker(s), so ~{-(-b['round_calls'] // max(workers, 1))} calls deep")
    pool, rounds = propose_rounds(
        view, llm, docs=frame, groups=groups, genres=genres,
        rounds=cfg.i("adapt.rounds"), n_docs=n_docs, head=head, tail=tail, seed=seed,
        log=log, include_optional=include_optional, workers=workers, breaker=breaker,
        progress=progress)

    # -- shortlist ------------------------------------------------------------------
    # Every proposal goes to CONSOLIDATE, and the stability floor applies to what it returns:
    # filtering first would drop a concept proposed under a different wording in each round
    # (`invoice_number`, `invoice_no`, … each seen once), which is stable as a concept. A merged
    # item's m counts the rounds in which any of its wordings appeared (`consolidate_fold`).
    m_total = cfg.i("adapt.rounds")
    floor = cfg.f("adapt.min_stability")
    by_leaf: dict[tuple[str, str], list[Proposal]] = defaultdict(list)
    raw_below = 0
    for prop in pool.values():
        if m_total and len(prop.rounds) / m_total < floor:
            raw_below += 1
        by_leaf[(prop.leaf, prop.group)].append(prop)

    from .leaves import BY_ID
    plan = []
    for (leaf_id, group), props in sorted(by_leaf.items()):
        target = BY_ID[leaf_id].target if leaf_id in BY_ID else None
        props.sort(key=lambda p: (-len(p.rounds), -len(p.evidence), p.value))
        thunk, rows = consolidate_thunk(llm, leaf=leaf_id, group=group, props=props,
                                        m_total=m_total, target=target)
        plan.append((leaf_id, group, len(props), rows, thunk))
    answers = fan_out([p[4] for p in plan], workers=workers, breaker=breaker,
                      progress=progress, label="consolidate", every=2)
    consolidated = []
    filtered_out = 0
    for (leaf_id, group, n_props, rows, _), answer in zip(plan, answers):
        c = consolidate_fold(leaf=leaf_id, group=group, rows=rows, m_total=m_total,
                             answer=answer, log=log)
        below = [i for i in c["items"] if m_total and i.get("stability", 0.0) < floor]
        if below:
            c["items"] = [i for i in c["items"] if i not in below]
            c["n_out"] = len(c["items"])
            c["below_stability_floor"] = [{"value": i.get("value"), "m": i.get("m"),
                                           "merged_values": i.get("merged_values")}
                                          for i in below][:20]
            filtered_out += len(below)
        consolidated.append(c)
        if progress:
            progress(f"consolidated {leaf_id} [{group or 'corpus'}]: "
                     f"{n_props} -> {len(consolidated[-1]['items'])}")

    # -- verify + measure -----------------------------------------------------------
    # Built before verification so every leaf is stamped with its corpus generation. An unchanged
    # corpus keeps its generation number, so a re-run keeps its digest.
    corpus = corpus_generations(view, previous=(previous or {}).get("corpus"))
    verified = measure_and_verify(view, cfg, docs=docs, groups=groups, genres=genres,
                                  pool=pool, consolidated=consolidated, m_total=m_total,
                                  log=log, grouping_info=ginfo, scan_chars=scan_chars,
                                  workers=workers, breaker=breaker, progress=progress,
                                  generation=corpus["generation"])

    # Computed unconditionally: the artefact describes the role vocabulary with or without a
    # `--store`.
    roles = profiling_roles(groups=groups, rounds=rounds, pool=pool)
    if telemetry is not None:
        telemetry.record(usage_by_probe=dict(log.usage_by_probe), roles=roles)

    return {
        "corpus": corpus,
        # `grouping` is always "induced"; kept so the artefact states how genres were derived.
        # How the labels became genres is `grouping.mode`.
        "config": {"grouping": "induced", "seed": seed,
                   **({"doc_types": catalogue_info.get("name")} if catalogue_info else {}),
                   "rounds_M": m_total,
                   "docs_per_round_N": n_docs, "head_chars": head, "tail_chars": tail,
                   "min_stability": floor, "include_optional": include_optional,
                   "sampling_frame_docs": len(frame), "corpus_docs": len(docs)},
        # Every knob read this run, with value, provenance (default / prereg / override) and a
        # digest over the set.
        "knobs": cfg.report(),
        "grouping": ginfo,
        # Which documents taught this profile, as role vocabulary plus counts; the ids are in the
        # store journal (see `profiling_documents`).
        "profiling_documents": profiling_documents(roles),
        "genres": genres,
        "rounds": rounds,
        "proposals": {"n_distinct": len(pool),
                      "n_below_stability_floor": filtered_out,
                      "n_raw_proposals_below_stability_floor": raw_below,
                      "items": [p.as_dict(m_total) for p in sorted(
                          pool.values(), key=lambda p: (p.leaf, p.group, -len(p.rounds)))]},
        "consolidated": consolidated,
        # `breaker` appears only when it tripped, since its report depends on timing; a completed
        # run keeps the same digest at any worker count.
        "llm": {"origin": getattr(llm, "origin", "?"), **log.as_dict(),
                **({"breaker": breaker.report()} if breaker.tripped else {})},
        **verified,
    }
