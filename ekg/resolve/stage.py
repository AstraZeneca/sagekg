"""The RESOLVE stage: canonicalize every mention, by context.

Walks the store's unresolved mentions (`entity_id is None` is the resume marker)
and fills each `entity_id` without overwriting the surface:

  1. Controlled vocabulary (if the profile binds one to this type and it is
     loaded): a confident search match canonicalizes to the term id. The result
     is learned in the alias DB, so the vocabulary is consulted at most once per
     surface; every repeat is an alias cache hit.
  2. Alias DB otherwise (the open-ended default): one candidate -> cache hit
     (dedup / variant collapse); none -> non-blocking mint.
  3. Ambiguous (many candidates): disambiguate by the document's context via the
     LLM `Adjudicator`. No adjudicator or no verdict -> left unresolved for a
     later pass.

Multiple candidates arise when a controlled vocabulary returns more than one
confident term for a surface (ontology homonyms). Known limitation: for
open-ended types minting is deterministic by surface, so two distinct entities
that share a normalized surface collapse to one.
"""

from __future__ import annotations

import re

import logging
import time
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher

from pydantic import BaseModel

from ..claims.subject import names_only_its_kind
from ..core import DomainProfile, Entity, FailureBreaker, alias_key, normalize_surface
from ..core.enums import JournalStatus, ResolutionMethod
from ..llm import MODEL_FAILURE_REASONS, REFUSAL_REASON, failure_kinds, ClaudeError, collect_usage, failure_reason, drain_usage, replay_usage, reset_usage
from ..store import KnowledgeStore, UnresolvedRef
from .adjudicator import Adjudicator
from .alias import AliasResolver
from .models import VocabularyStrategy
from .strategy import Strategy

_log = logging.getLogger(__name__)

#: Mentions between progress log lines (roughly one line a minute).
_HEARTBEAT_EVERY = 500
#: Mentions per write unit, and the longest a unit stays open: batching amortises commits,
#: and the time cap keeps a unit whose mentions call
#: the model from holding the write lock for long.
_BATCH_MENTIONS = 1000
_BATCH_SECONDS = 5.0


class _WriteBatches:
    """Group consecutive mentions' writes into `store.transaction()` units of at most
    `_BATCH_MENTIONS` mentions or `_BATCH_SECONDS` seconds. The writes and their order are those
    of one commit per write; only the commit points move."""

    def __init__(self, store: KnowledgeStore) -> None:
        self._store = store
        self._stack: ExitStack | None = None
        self._n = 0
        self._t0 = 0.0

    def open(self) -> None:
        if self._stack is None:
            self._stack = ExitStack()
            self._stack.enter_context(self._store.transaction())
            self._n, self._t0 = 0, time.monotonic()

    def done_one(self) -> None:
        if not self._store.transaction_open():
            raise RuntimeError("resolve: the database ended the write unit on its own "
                               "(disk full or I/O error); its mentions were not saved")
        self._n += 1
        if self._n >= _BATCH_MENTIONS or time.monotonic() - self._t0 >= _BATCH_SECONDS:
            self.commit()

    def commit(self) -> None:
        if self._stack is not None:
            stack, self._stack = self._stack, None
            stack.close()

    def abort(self, exc: BaseException) -> None:
        if self._stack is not None:
            stack, self._stack = self._stack, None
            stack.__exit__(type(exc), exc, exc.__traceback__)

#: Distinct surfaces between progress log lines of the pre-pass vocabulary scan (one vocabulary
#: search per surface; roughly one line a minute).
_SCAN_HEARTBEAT_EVERY = 100

_STRATEGY_METHOD = {
    VocabularyStrategy.ENUM: ResolutionMethod.ENUM,
    VocabularyStrategy.TREE: ResolutionMethod.TREE,
    VocabularyStrategy.RAG: ResolutionMethod.RAG,
}


def _unit_id(ref) -> str:
    """Journal unit-key for a mention — `<node_id>#ref<index>` (matches the token-usage
    unit key in `_record_usage`). The journal PK is (unit_id, stage), so resolve failures
    coexist with ingest doc rows in the same table."""
    return f"{ref.node_id}#ref{ref.ref_index}"


class ResolveReport(BaseModel):
    resolved: int = 0
    created: int = 0
    ambiguous_unresolved: int = 0
    misses: int = 0
    pointers: int = 0  # mentions that only name their kind ("the trial"): left unresolved, no entity
    reaped: int = 0  # homonym candidates minted this run that no mention ended up using
    failed: int = 0                     # mentions whose resolve raised an error
    failed_ids: list[str] = []          # which mentions (node#ref) failed
    refused: int = 0                    # of `failed`, the mentions the model declined
    mark_conflicts: int = 0             # left unresolved: their minted id holds other signs/marks
    checked: int = 0                    # vocabulary hits the model was asked to confirm (`_needs_check`)
    guarded: int = 0                    # mentions of a name typed two ways of an exclusive group
    cleared: int = 0                    # `--entity-ids`: mentions whose link was cleared first
    emptied: int = 0                    # `--entity-ids`: named entities left with no notes
    aborted: bool = False               # breaker tripped (systemic) -> early completion

    def coverage(self) -> str:
        """One-line stage summary, in the same style as ingest's."""
        line = (f"resolved {self.resolved} / created {self.created} / "
                f"ambiguous {self.ambiguous_unresolved} / failed {self.failed}")
        line += failure_kinds(self.failed, self.refused)
        if self.mark_conflicts:
            line += f" / mark conflicts {self.mark_conflicts}"
        if self.cleared:
            line += f" / cleared {self.cleared} (entities with no notes left {self.emptied})"
        if self.guarded:
            line += f" / typed two ways {self.guarded} (not learned as aliases)"
        if self.aborted:
            line += " [ABORTED: systemic failure — re-run when healthy]"
        return line


#: Fuzzy-acceptance cutoff (difflib ratio) and the minimum surface length eligible for
#: fuzzy matching. Short surfaces (acronyms) collide with unrelated ontology terms, so they
#: must match exactly (after normalization) or fall to the alias DB.
_FUZZY_CUTOFF = 0.9
_FUZZY_MIN_LEN = 5
#: A surface this short (normalized) that matches a term only through a synonym, not its label,
#: is not a confident hit on its own: short aliases collide across kinds ("gp", "z", "seb" are
#: aliases of human genes but in documents usually name other things). Such a mention takes the
#: miss path (expand from its note, then mint).
_SHORT_ALIAS_MAX = 3


def _label_exact(surface: str, term) -> bool:
    """True iff `surface` equals `term`'s canonical label after normalization."""
    return normalize_surface(surface) == normalize_surface(term.label)


def _exact_match(surface: str, term) -> bool:
    """True iff `surface` equals `term`'s label or a synonym after normalization."""
    norm = normalize_surface(surface)
    return any(normalize_surface(c) == norm for c in (term.label, *term.synonyms))


def _short_synonym_only(surface: str, term) -> bool:
    """True iff `surface` is at most `_SHORT_ALIAS_MAX` characters (normalized) and matches
    `term` only as a synonym, not as its label."""
    return len(normalize_surface(surface)) <= _SHORT_ALIAS_MAX and not _label_exact(surface, term)


def _fuzzy_score(surface: str, term) -> float:
    """The best difflib similarity of `surface` to any of `term`'s label/synonyms, or 0.0
    if none clears the cutoff or the surface is shorter than `_FUZZY_MIN_LEN`. A positive
    score means `term` is a confident fuzzy near-miss of the surface."""
    norm = normalize_surface(surface)
    if len(norm) < _FUZZY_MIN_LEN:
        return 0.0
    best = 0.0
    for c in (term.label, *term.synonyms):
        r = SequenceMatcher(None, norm, normalize_surface(c)).ratio()
        if r >= _FUZZY_CUTOFF and r > best:
            best = r
    return best


def _fuzzy_match(surface: str, term) -> bool:
    """True iff `surface` is a high-similarity near-miss of `term`'s label/synonyms."""
    return _fuzzy_score(surface, term) > 0.0


def _confident_match(surface: str, term) -> bool:
    """True iff `surface` confidently denotes `term`: an exact (normalized) match on
    the label or a synonym, or a guarded fuzzy near-miss. Used for the single-term test;
    the stage prefers exact over fuzzy across a candidate set (see `_confident_hits`)."""
    return _exact_match(surface, term) or _fuzzy_match(surface, term)


#: A vocabulary hit on a surface this short (normalized) is confirmed by the model: short names collide
#: across kinds ("GP2", "atm", "PSMA1"), and the note says which one is meant.
_CHECK_MAX_LEN = 5


def _loose(text: str) -> str:
    """`text` with accents folded, a trailing parenthetical dropped, only letters and digits kept and a
    plural -s dropped: the spellings of one name that a fuzzy score should not have to bridge."""
    import unicodedata

    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    t = re.sub(r"\s*\([^()]*\)\s*$", "", t)
    t = re.sub(r"[^a-z0-9]+", "", t)
    return t[:-1] if t.endswith("s") and len(t) > 3 else t


def _needs_check(surface: str, hits: list, strategy) -> bool:
    """Whether the model confirms a vocabulary hit before it is linked: the surface is short
    (`_CHECK_MAX_LEN`); or the hit is a fuzzy match whose spelling differs beyond `_loose`; or the
    vocabulary is a nearest-neighbour (`rag`) one and the surface matches a synonym, not the label."""
    if not hits:
        return False
    if len(normalize_surface(surface)) <= _CHECK_MAX_LEN:
        return True
    if not any(_exact_match(surface, t) for t in hits):        # the fuzzy tier
        return not any(_loose(surface) == _loose(c) for t in hits for c in (t.label, *t.synonyms))
    return strategy is VocabularyStrategy.RAG and not any(_label_exact(surface, t) for t in hits)


def _confident_hits(surface: str, terms: list, *, exact_only: bool = False) -> list:
    """Rank a search result into confident hits by a specificity ladder; the most
    confident non-empty tier wins, so weaker matches never dilute a stronger one into
    false ambiguity:

      1. canonical-label exact: the surface is a term's label. When several terms list
         the surface (one as its label, others only as a synonym), the label owner wins.
      2. any-field exact: label or synonym. Several hits here are homonyms and route
         to context disambiguation. A short surface (`_SHORT_ALIAS_MAX`) that matches only a
         synonym is not counted here.
      3. guarded fuzzy: high-similarity near-miss (long surfaces only), used only when
         nothing matches exactly. Only the closest-scoring hits survive (ties kept),
         since fuzzy matching recovers spelling variants.

    Returning more than one hit signals ontology ambiguity and defers to the context
    adjudicator.

    `exact_only` drops the fuzzy tier. It is used when re-searching an LLM `expand`
    output: the expansion is already a canonical string, and fuzzy tolerance could match
    a sibling term that differs by one word (e.g. opposite polarity)."""
    label = [t for t in terms if _label_exact(surface, t)]
    if label:
        return label
    exact = [t for t in terms if _exact_match(surface, t) and not _short_synonym_only(surface, t)]
    if exact or exact_only:
        return exact
    scored = [(t, _fuzzy_score(surface, t)) for t in terms]
    scored = [(t, s) for t, s in scored if s > 0.0]
    if not scored:
        return []
    best = max(s for _, s in scored)
    return [t for t, s in scored if s == best]


class ResolveStage:
    def __init__(
        self,
        store: KnowledgeStore,
        profile: DomainProfile,
        *,
        vocabularies: dict[str, Strategy] | None = None,
        adjudicator: Adjudicator | None = None,
        run_label: str | None = None,
    ) -> None:
        self._store = store
        self._profile = profile
        self._vocabs = vocabularies or {}
        self._adjudicator = adjudicator
        self._alias = AliasResolver(store)
        self._run_label = run_label
        # Entities minted this run by `_learn_hits`, the only path that creates a candidate
        # without immediately referencing it (a homonym surface mints every confident hit,
        # then disambiguation uses one). Members no mention references are reaped.
        self._minted: set[str] = set()
        # Parallel expand pre-pass (workers>1). Maps (et, normalized_surface, note_text) ->
        # (result_str|None, error|None, usage_records); filled by `_prefill_expand_cache`,
        # consumed by `_expand` in the serial loop. Empty at workers=1, so every expand is live.
        self._expand_cache: dict[tuple[str, str, str | None], tuple] = {}
        self._expand_used: set[tuple] = set()    # entries whose usage the loop has recorded
        # Parallel check pre-pass (workers>1). Maps (node_id, ref_index, et, surface, hit ids) ->
        # (pick|None, error|None, usage_records); filled by `_prefill_check_cache`, consumed by
        # `_check` in the serial loop. A check reads the mention's own note, so it is keyed by the
        # mention, never shared between mentions. Empty at workers=1, so every check is live.
        self._check_cache: dict[tuple, tuple] = {}
        # Memoized `voc.search` per (et, normalized_surface). The vocab is immutable during the
        # run, so the pre-pass and the serial loop share one result.
        self._search_memo: dict[tuple[str, str], list] = {}
        # The exclusive-type guard (`_guarded`): spaceless name key -> the types this run's
        # unresolved mentions give it, and per type the alias index's keys, read when first needed.
        self._typed: dict[str, set[str]] = {}
        self._alias_keys: dict[str, set[str]] = {}

    def _voc_search(self, et: str, surface: str, voc):
        """Memoized `voc.search(surface, max_results=5)` keyed (et, normalized_surface). Pure
        (vocab immutable), so the pre-pass gate-check and the loop reuse one result."""
        key = (et, normalize_surface(surface))
        cached = self._search_memo.get(key)
        if cached is None:
            cached = voc.search(surface, max_results=5)
            self._search_memo[key] = cached
        return cached

    def _expand(self, surface: str, et: str, note: str | None) -> str | None:
        """Expand seam used by `_resolve_by_expansion`. On a pre-pass cache hit, replay the
        precomputed call's usage and return its result (or re-raise its error, so the failure
        is recorded at this mention as a live call would be). On a miss, call the adjudicator."""
        key = (et, normalize_surface(surface), note)
        cached = self._expand_cache.get(key)
        if cached is not None:
            result, err, usage = cached
            if key not in self._expand_used:     # one paid call: its usage counts once
                self._expand_used.add(key)
                replay_usage(usage)
            if err is not None:
                raise err
            return result
        return self._adjudicator.expand(surface, et, note)

    def _check(self, ref, et: str, surface: str, hits: list):
        """Check seam used by `_check_hits`: the model's pick among a doubtful mention's hits.
        On a pre-pass cache hit, replay the precomputed call's usage and return its pick (or
        re-raise its error, as a live call would); on a miss, call the adjudicator."""
        options = [(t.id, t.label) for t in hits]
        key = (ref.node_id, ref.ref_index, et, surface, tuple(i for i, _ in options))
        cached = self._check_cache.pop(key, None)
        if cached is not None:
            pick, err, usage = cached
            replay_usage(usage)
            if err is not None:
                raise err
            return pick
        return self._adjudicator.disambiguate(surface, et, options,
                                              self._context(ref.node_id, ref.ref_index))

    def run(self, *, workers: int = 1) -> ResolveReport:
        report = ResolveReport()
        breaker = FailureBreaker()
        parked = self._parked_mentions()
        refs = [r for r in self._store.get_unresolved_refs() if _unit_id(r) not in parked]
        self._note_types(refs)
        # With workers>1, precompute the zero-hit `expand()` LLM calls in parallel into
        # `_expand_cache`. The serial loop still makes every mint/alias decision, so the store
        # matches workers=1. The gate evaluated on pre-run state selects a superset of the loop's
        # expands (alias state only grows) and `expand()` is pure, so an unused entry is ignored
        # and a missing one falls back to a live call.
        _log.info("resolve: %d unresolved mention(s)%s, %d worker(s)", len(refs),
                  f", {len(parked)} parked by an earlier pass" if parked else "", workers)
        if workers > 1 and self._adjudicator is not None:
            self._prefill_expand_cache(refs, workers)
            self._prefill_check_cache(refs, workers)
        batches = _WriteBatches(self._store)
        try:
            for i, ref in enumerate(refs, 1):
                batches.open()
                ok = self._resolve_one_safe(ref, report, breaker)
                batches.done_one()
                if not ok:  # False => breaker tripped
                    report.aborted = True
                    _log.warning("resolve: breaker tripped at mention %d of %d", i, len(refs))
                    break
                if i % _HEARTBEAT_EVERY == 0 or i == len(refs):
                    _log.info("resolve: %d/%d mentions — %d resolved, %d created, %d ambiguous, "
                              "%d failed", i, len(refs), report.resolved, report.created,
                              report.ambiguous_unresolved, report.failed)
        except BaseException as exc:
            batches.abort(exc)
            raise
        batches.commit()
        self._record_unused_prepass()
        self._reap_unused_candidates(report)  # remove unused homonym candidates
        return report

    def _prefill_expand_cache(self, refs: list, workers: int) -> None:
        """Parallel pre-pass: for each distinct expand target (a controlled surface with no
        alias candidates and no confident vocab hits, on pre-run state), compute
        `adjudicator.expand(surface, et, first_occurrence_note)` concurrently and stash
        (result|error, usage) in `_expand_cache` keyed (et, norm_surface, note). One expand
        per distinct surface, using the first occurrence's note, matching the serial loop
        (later occurrences cache-hit the alias it registers)."""
        # First occurrence of each distinct surface, in mention order. Deduplicating before the
        # scan gives its progress heartbeat a known total (one vocab search per distinct surface).
        first: dict[tuple[str, str], UnresolvedRef] = {}
        for ref in refs:
            first.setdefault((ref.entity_type, normalize_surface(ref.surface)), ref)

        def _needs_expand(ref: UnresolvedRef) -> bool:
            et, surface = ref.entity_type, ref.surface
            voc = self._vocabs.get(et)
            if voc is None or self._alias.candidates(et, surface):
                return False  # open-ended, or already has a candidate -> no expand
            # a confident vocab hit -> resolves without expand
            return not _confident_hits(surface, self._voc_search(et, surface, voc))

        # The scan writes no llm_usage, so this progress heartbeat is its only signal. Telemetry only.
        scan_total = len(first)
        work: list[tuple[str, str, str | None]] = []  # (et, surface, first-occurrence note)
        if scan_total:
            self._store.set_stage_progress("resolve", 0, scan_total, label="vocab-scan")
        for n, ref in enumerate(first.values(), 1):
            if _needs_expand(ref):
                work.append((ref.entity_type, ref.surface, self._note_text(ref.node_id)))
            if n % _SCAN_HEARTBEAT_EVERY == 0 or n == scan_total:
                self._store.set_stage_progress("resolve", n, scan_total, label="vocab-scan")
                _log.info("resolve: vocab scan %d/%d distinct surfaces — %d to expand",
                          n, scan_total, len(work))
        if not work:
            return

        def _one(item):
            et, surface, note = item
            reset_usage()
            try:
                result, err = self._adjudicator.expand(surface, et, note), None
            except Exception as exc:  # noqa: BLE001 — stash ANY failure; the apply-loop re-raises
                result, err = None, exc  # it at the mention as a recorded skip
            return (et, normalize_surface(surface), note), result, err, drain_usage()

        # The pre-pass's usage is drained and only replayed to `llm_usage` by the serial loop, so
        # without a heartbeat the store shows no progress. Harvest via `as_completed` and write a
        # `stage_progress` heartbeat (done/total) from the main thread. Telemetry only; it does
        # not affect per-mention token attribution.
        total = len(work)
        self._store.set_stage_progress("resolve", 0, total, label="expand-prepass")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_one, w) for w in work]
            breaker = FailureBreaker()
            for done, fut in enumerate(as_completed(futures), 1):
                cache_key, result, err, usage = fut.result()
                self._expand_cache[cache_key] = (result, err, usage)
                if err is not None:
                    breaker.record_failure()
                    if breaker.tripped:              # a gateway outage: stop paying for expands
                        for f in futures:
                            f.cancel()
                        _log.warning("resolve: expand pre-pass stopped after %d failures in a row",
                                     breaker._run)
                        break
                else:
                    breaker.record_success()
                if done % 50 == 0 or done == total:      # heartbeat every 50 and at the end
                    self._store.set_stage_progress("resolve", done, total, label="expand-prepass")

    def _prefill_check_cache(self, refs: list, workers: int) -> None:
        """Parallel pre-pass for the serial loop's per-mention checks: every mention that, on
        pre-run state, has doubtful vocabulary hits the model must confirm (`_check_hits`) gets its
        `disambiguate` call computed concurrently, with that mention's own context. The serial
        loop still makes every decision, so the store matches workers=1; a mention the loop no
        longer checks (its name was learned meanwhile) leaves its entry unused, and a missing
        entry falls back to a live call. Spreadsheet rows repeat a doubtful name in thousands of
        notes, where a serial check per mention dominates the stage."""
        work: list[tuple] = []
        for ref in refs:
            et, surface = ref.entity_type, ref.surface
            voc = self._vocabs.get(et)
            if voc is None or self._alias.candidates(et, surface):
                continue
            if names_only_its_kind(surface, et) and not any(ch.isdigit() for ch in surface or ""):
                continue
            hits = _confident_hits(surface, self._voc_search(et, surface, voc))
            if not hits:
                continue
            if not (self._guarded(et, surface) or _needs_check(surface, hits, voc.info().strategy)):
                continue
            # The context is read here, on the main thread: the workers only call the model.
            work.append((ref, et, surface, [(t.id, t.label) for t in hits],
                         self._context(ref.node_id, ref.ref_index)))
        if not work:
            return
        _log.info("resolve: %d mention(s) to check, %d worker(s)", len(work), workers)

        def _one(item):
            ref, et, surface, options, context = item
            reset_usage()
            try:
                pick, err = self._adjudicator.disambiguate(surface, et, options, context), None
            except Exception as exc:  # noqa: BLE001 — stash ANY failure; the loop re-raises it
                pick, err = None, exc
            key = (ref.node_id, ref.ref_index, et, surface, tuple(i for i, _ in options))
            return key, pick, err, drain_usage()

        total = len(work)
        self._store.set_stage_progress("resolve", 0, total, label="check-prepass")
        breaker = FailureBreaker()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_one, w) for w in work]
            for done, fut in enumerate(as_completed(futures), 1):
                key, pick, err, usage = fut.result()
                self._check_cache[key] = (pick, err, usage)
                if err is not None:
                    breaker.record_failure()
                    if breaker.tripped:              # a gateway outage: stop paying for checks
                        for f in futures:
                            f.cancel()
                        _log.warning("resolve: check pre-pass stopped after %d failures in a row",
                                     breaker._run)
                        break
                else:
                    breaker.record_success()
                if done % 50 == 0 or done == total:
                    self._store.set_stage_progress("resolve", done, total, label="check-prepass")
                if done % _HEARTBEAT_EVERY == 0 or done == total:
                    _log.info("resolve: checked %d/%d mentions", done, total)
        # `_guarded` above cached each exclusive group's alias keys from pre-run state; the loop
        # must read them as it goes, as at workers=1.
        self._alias_keys.clear()

    def _resolve_one_safe(self, ref, report: ResolveReport, breaker: FailureBreaker) -> bool:
        """`_resolve_one` wrapped so a per-mention failure skips the mention (record and
        continue) rather than aborting the stage. The ref stays unresolved (every
        `_resolve_one` path makes its LLM call before `set_entity_ref`), so
        `get_unresolved_refs()` re-includes it next run.

        Failures are journalled by reason:
        - ClaudeError (LLM failure after `call_claude`'s retries) -> `llm_error`, or `model_refusal` when the model declined.
        - any other Exception -> `internal_error`; a run of them trips the breaker.
        BaseException (KeyboardInterrupt/MemoryError/SystemExit) propagates.
        Returns False iff the breaker tripped."""
        try:
            self._resolve_one(ref, report)
            breaker.record_success()
            # Clear any stale quarantined row from a prior failed attempt, so a now-resolved
            # mention is not counted as failed/parked.
            self._store.delete_journal(_unit_id(ref), "resolve")
            return True
        except Exception as exc:  # noqa: BLE001 — recorded skip, not a stage abort
            reason = failure_reason(exc) if isinstance(exc, ClaudeError) else "internal_error"
            report.failed += 1
            report.refused += reason == REFUSAL_REASON
            report.failed_ids.append(_unit_id(ref))
            self._store.set_journal(_unit_id(ref), "resolve", JournalStatus.QUARANTINED,
                                    reason=reason, error=str(exc))
            return not breaker.record_failure()

    def _parked_mentions(self) -> set[str]:
        """Mentions (node#ref) that failed resolve ≥ `max_unit_attempts()` times across runs
        → excluded from this run's worklist so a deterministic failure doesn't loop forever."""
        from ..core import max_unit_attempts

        ceiling = max_unit_attempts()
        return {
            j.doc_id
            for j in self._store.list_journal(status=JournalStatus.QUARANTINED)
            if j.stage == "resolve" and j.reason in MODEL_FAILURE_REASONS and j.attempts >= ceiling
        }

    def _reap_unused_candidates(self, report: ResolveReport) -> None:
        """End-of-stage sweep (never inline): remove entities minted this run that no
        mention references. Deferred to here because resolve walks mentions one at a
        time — a candidate orphaned by an early mention may be the correct winner for a
        later one, so "0 references" is only stable once every mention is placed.

        `get_nodes_for_entity` is the complete safety guard: it returns every node
        (primary note or derived claim) that references the entity, and edges endpoint
        on node ids, never entity ids, so an entity with no referencing nodes has no
        claims and no edges. `delete_entity` also drops the loser's alias rows, so the
        surface that minted it now cache-hits straight to the surviving winner next run."""
        for entity_id in self._minted:
            if not self._store.get_nodes_for_entity(entity_id):
                self._store.delete_entity(entity_id)
                report.reaped += 1

    def _context(self, node_id: str, ref_index: int) -> list[str]:
        """Disambiguation context for a mention: the note's own prose (the strongest
        signal) followed by the other entity surfaces in the note."""
        node = self._store.get_node(node_id)
        if node is None:
            return []
        siblings = [r.surface for i, r in enumerate(node.entity_refs) if i != ref_index]
        ctx: list[str] = []
        if node.body:
            ctx.append(node.body)
        if siblings:
            ctx.append(f"Other entities mentioned: {siblings}")
        return ctx

    def _note_text(self, node_id: str) -> str | None:
        node = self._store.get_node(node_id)
        return node.body if node is not None else None

    def _learn_hits(self, et: str, surface: str, voc, hits, *, provenance: str) -> None:
        """Register each confident vocabulary term as an entity + alias candidate, so a
        repeat surface is an alias cache hit (the vocabulary is consulted at most once).

        A term the store has never seen is recorded in `_minted` (reaped if no mention uses
        it; see `_reap_unused_candidates`). A term that already existed is never
        reap-eligible."""
        for term in hits:
            if self._store.get_entity(term.id) is None:
                self._minted.add(term.id)
            self._store.upsert_entity(
                Entity(
                    entity_id=term.id,
                    type=et,
                    canonical_name=term.label,
                    aliases=[surface, *term.synonyms],
                    resolver_provenance=f"{provenance}:{term.id}",
                )
            )
            self._alias.register_alias(et, surface, term.id, provenance)

    def _labels_for(self, candidate_ids: list[str]) -> list[tuple[str, str]]:
        """(id, name) pairs for the adjudicator; a bare id is opaque to the LLM."""
        out: list[tuple[str, str]] = []
        for cid in candidate_ids:
            ent = self._store.get_entity(cid)
            out.append((cid, ent.canonical_name if ent is not None else cid))
        return out

    @staticmethod
    def _type_key(surface: str) -> str:
        """The key names share when only spacing or hyphens set them apart."""
        return alias_key(surface).replace(" ", "")

    def _note_types(self, refs: list) -> None:
        """Before any mention is linked: the types this run's mentions give each name of an
        exclusive group, for `_guarded`."""
        for r in refs:
            if self._profile.exclusive_group(r.entity_type):
                self._typed.setdefault(self._type_key(r.surface), set()).add(r.entity_type)

    def _guarded(self, et: str, surface: str) -> bool:
        """Whether the corpus also types `surface` as another type of `et`'s exclusive group (in
        this run's mentions, or in the alias index): such a name is not learned as an alias, and
        each mention of it is confirmed in its own note."""
        others = [t for t in self._profile.exclusive_group(et) if t != et]
        if not others:
            return False
        key = self._type_key(surface)
        if self._typed.get(key, set()) & set(others):
            return True
        for t in others:
            if t not in self._alias_keys:
                self._alias_keys[t] = self._store.alias_keys_without_spaces(t)
            if key in self._alias_keys[t]:
                return True
        return False

    def _resolve_by_expansion(self, ref, et, surface, voc, report, *, register_surface: bool,
                              guarded: bool = False) -> bool:
        """Recover a canonical name from the note prose, then resolve-or-mint by that name.

        Reached from the two dead-ends where the surface alone cannot be placed: a
        controlled surface with zero ontology hits, and a `disambiguate` that returned
        NONE (the context names an entity that is not one of the candidates).

        The ontology still decides any id (expand only proposes a string). When the name
        has no vocab hit, a distinct entity is minted keyed on the name, not the surface, so
        a later note with a different surface but the same name dedups, and two senses of
        one ambiguous surface never collapse. `register_surface` caches surface->id only when
        the surface was unambiguous (a zero-hit shorthand); for an ambiguous surface (one
        the ontology gave several senses) it is False, so each occurrence re-decides by its
        own context. Returns True iff the ref was resolved/minted (caller stops)."""
        expanded = self._expand(surface, et, self._note_text(ref.node_id))
        if not expanded:
            return False
        prov = f"llm-expand:{surface}->{expanded}"
        if voc is not None:
            ehits = _confident_hits(expanded, voc.search(expanded, max_results=5), exact_only=True)
            if len(ehits) == 1:
                self._learn_hits(
                    et, surface if register_surface else expanded, voc, ehits, provenance=prov
                )
                self._store.set_entity_ref(
                    ref.node_id, ref.ref_index, ehits[0].id, ResolutionMethod.LLM, prov
                )
                report.resolved += 1
                return True
            if len(ehits) > 1:
                # Still ambiguous after expansion -> let the caller disambiguate.
                self._learn_hits(et, expanded if guarded else surface, voc, ehits, provenance=prov)
                return False
        # No vocab, or the expanded name has no ontology concept: mint a distinct entity
        # keyed on the name (never the possibly ambiguous surface).
        res = self._alias.resolve_or_create(
            et, expanded, canonical_name=expanded, provenance=prov
        )
        if res.entity_id is None:
            report.mark_conflicts += res.mark_conflict
            return False
        if register_surface:
            self._alias.register_alias(et, surface, res.entity_id, prov)
        self._store.set_entity_ref(ref.node_id, ref.ref_index, res.entity_id, ResolutionMethod.LLM)
        report.resolved += 1
        if res.created:
            report.created += 1
        return True

    def _resolve_one(self, ref, report: ResolveReport) -> None:
        et, surface = ref.entity_type, ref.surface
        # "the trial", "the clinical trial": a pointer to whatever the note is about, not a name.
        # Minting an entity for it would gather every document's pointer into one entity; left
        # unresolved, the note anchors on its document's subject (`claims.subject`).
        if names_only_its_kind(surface, et) and not any(ch.isdigit() for ch in surface or ""):
            report.pointers += 1  # a numbered name ("Trial 3", "TRIAL-1") is a name, not a pointer
            return
        voc = self._vocabs.get(et)
        guarded = self._guarded(et, surface)
        if guarded:
            report.guarded += 1

        # 1. Controlled vocabulary (lazy, then cached via the alias DB).
        if not self._alias.candidates(et, surface) and voc is not None:
            hits = _confident_hits(surface, self._voc_search(et, surface, voc))
            if guarded and hits and self._adjudicator is None:
                report.ambiguous_unresolved += 1      # never linked unconfirmed
                return
            if self._adjudicator is not None and (guarded and hits
                                                  or _needs_check(surface, hits, voc.info().strategy)):
                if self._check_hits(ref, et, surface, voc, hits, report):
                    return
                report.ambiguous_unresolved += 1
                return
            self._learn_hits(et, surface, voc, hits, provenance=voc.info().name)
            if len(hits) == 1:
                method = _STRATEGY_METHOD.get(voc.info().strategy, ResolutionMethod.ENUM)
                self._store.set_entity_ref(
                    ref.node_id, ref.ref_index, hits[0].id, method, voc.info().name
                )
                report.resolved += 1
                return
            # 1b. Zero confident hits for a controlled type -> the surface may be an
            # abbreviation/shorthand the ontology has no label for. Recover a canonical
            # name from the note and resolve-or-mint by it. The surface is unambiguous
            # here (the ontology had no sense for it), so cache surface->id.
            if not hits and self._adjudicator is not None:
                reset_usage()
                handled = self._resolve_by_expansion(
                    ref, et, surface, voc, report, register_surface=not guarded, guarded=guarded
                )
                if self._run_label:
                    self._record_usage(ref)
                if handled:
                    return
            # len(hits) > 1 (or an unresolved expansion) -> homonyms registered as multiple
            # alias candidates; fall through so steps 2/3 route them to context
            # disambiguation.

        # A guarded name with no entity under this type yet is not minted under its surface (that
        # would learn it as an alias): its name is recovered from the note, or it stays unresolved.
        if guarded and not self._alias.candidates(et, surface):
            if self._adjudicator is not None:
                reset_usage()
                handled = self._resolve_by_expansion(ref, et, surface, voc, report,
                                                     register_surface=False, guarded=True)
                if self._run_label:
                    self._record_usage(ref)
                if handled:
                    return
            report.ambiguous_unresolved += 1
            return

        # 2/3. Alias DB (open-ended default), with context disambiguation.
        res = self._alias.resolve_or_create(et, surface)
        if res.mark_conflict:   # the id belongs to an entity with other marks: never reuse it
            report.mark_conflicts += 1
            return
        if res.entity_id is not None:
            self._store.set_entity_ref(ref.node_id, ref.ref_index, res.entity_id, res.method)
            report.resolved += 1
            if res.created:
                report.created += 1
            return

        # Ambiguous -> disambiguate by context.
        if self._adjudicator is not None:
            context = self._context(ref.node_id, ref.ref_index)
            reset_usage()
            pick = self._adjudicator.disambiguate(
                surface, et, self._labels_for(res.candidates), context)
            if pick is not None:
                if self._run_label:  # one LLM call per ambiguous surface -> unit = the mention
                    self._record_usage(ref)
                self._store.set_entity_ref(ref.node_id, ref.ref_index, pick, ResolutionMethod.LLM)
                report.resolved += 1
                return
            # NONE -> the context names an entity that is not among the candidates: recover its
            # name and mint a distinct entity (the surface stays ambiguous, so it is not
            # cached). Usage accumulates onto the disambiguate call's unit (no reset between).
            handled = self._resolve_by_expansion(
                ref, et, surface, voc, report, register_surface=False, guarded=guarded
            )
            if self._run_label:
                self._record_usage(ref)
            if handled:
                return
        report.ambiguous_unresolved += 1

    def _check_hits(self, ref, et: str, surface: str, voc, hits: list, report: ResolveReport) -> bool:
        """The model confirms a doubtful vocabulary hit against the mention's note: it picks one of the
        hits, or none. A pick is linked; none takes the miss path (expand, then mint). The surface is
        not learned as an alias, so each mention of it is judged in its own note. True when the
        mention ended linked."""
        report.checked += 1
        reset_usage()
        try:
            pick = self._check(ref, et, surface, hits)
            if pick is not None and (term := next((t for t in hits if t.id == pick), None)):
                self._learn_term(et, term, voc.info().name)
                self._store.set_entity_ref(ref.node_id, ref.ref_index, term.id, ResolutionMethod.LLM,
                                           f"{voc.info().name}:checked")
                report.resolved += 1
                return True
            return self._resolve_by_expansion(ref, et, surface, voc, report, register_surface=False,
                                              guarded=self._guarded(et, surface))
        finally:
            if self._run_label:
                self._record_usage(ref)

    def _learn_term(self, et: str, term, provenance: str) -> None:
        """Register a vocabulary term as an entity (as `_learn_hits` does) without learning a surface."""
        if self._store.get_entity(term.id) is None:
            self._minted.add(term.id)
            self._store.upsert_entity(Entity(entity_id=term.id, type=et, canonical_name=term.label,
                                             aliases=list(term.synonyms),
                                             resolver_provenance=f"{provenance}:{term.id}"))

    def _record_unused_prepass(self) -> None:
        """Record the paid pre-pass calls the loop never used (a mention it no longer checked, or a
        breaker trip), each under its own unit, so `llm_usage` holds every call."""
        if not self._run_label:
            return
        left = [(f"{k[0]}#ref{k[1]}", v[2]) for k, v in self._check_cache.items()]
        left += [(f"{k[0]}:{k[1]}", v[2]) for k, v in self._expand_cache.items()
                 if k not in self._expand_used]
        for unit, usage in left:
            reset_usage()
            replay_usage(usage)
            self._store.record_llm_usage(self._run_label, "resolve", "prepass", unit, collect_usage())
        self._check_cache.clear()
        reset_usage()

    def _record_usage(self, ref) -> None:
        self._store.record_llm_usage(
            self._run_label, "resolve", "surface",
            f"{ref.node_id}#ref{ref.ref_index}", collect_usage())
