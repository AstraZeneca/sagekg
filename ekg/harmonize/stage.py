"""Harmonization: merge duplicate entities that need judgment.

The resolve stage dedups by surface. It cannot make judgment calls such as
"volnaratinib" == "volnaratinib (VOL-301)", "Acme" == "Acme Inc.",
an OCR twin, or a singular/plural pair. This stage does, in five steps:

  1. block (deterministic): bucket possibly-duplicate entities per type (`blocking.py`).
  2. guard (deterministic): compute the must-not-merge vetoes per cluster (`guard.py`).
  3. adjudicate (LLM, one call per cluster, parallel): propose merges/keeps, with the
     vetoed pairs stated up front. The system prompt contains no domain instances.
  4. decide (deterministic): a proposed merge is auto-applied only if it is high
     confidence and crosses no vetoed pair; everything else goes to human review.
  5. apply: `store.merge_entity` per approved merge, with provenance, when `apply=True` (the
     CLI's default; `--dry-run` proposes only).
"""

from __future__ import annotations

import json
import logging
import re
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed

from pydantic import BaseModel, Field

from ..core import DomainProfile, FailureBreaker, normalize_surface
from ..core.enums import JournalStatus
from ..core.progress import heartbeat, one_line
from ..llm import (REFUSAL_REASON, UsageTotals, call_claude, failure_kinds, is_refusal_text, collect_usage, context_window_tokens, reset_usage,
                   resolve_model)
from ..store import HarmonizeDecision, KnowledgeStore

_log = logging.getLogger(__name__)
from ..resolve.identity import GroundingIdentity, grounding_identity
from .blocking import block, entity_facts
from .guard import cluster_veto, veto_reason

#: Bump when the adjudicator prompt changes. It is part of every cluster_key, so a bump
#: invalidates the decision cache and re-adjudicates every cluster. A guard change needs no
#: bump: vetoes are recomputed on every run and applied to cached verdicts.
HARMONIZE_ADJUDICATOR_VERSION = "1"

#: Fewest guard pairs between decide-loop heartbeats. The loop re-runs `cluster_veto`, which is
#: all-pairs over a cluster's members, and clusters come largest first, so progress is counted
#: in pairs, not clusters, about every 1%.
_DECIDE_MIN_PAIRS = 100_000


#: Share of the adjudicator's context window one cluster prompt may fill. The rest holds the
#: system prompt, the CLI's own preamble and the reply.
_PROMPT_CONTEXT_SHARE = 0.6
#: Conservative UTF-8 bytes per token for this prompt (ids, names and veto pairs), so a prompt
#: within the byte budget stays within the token budget without a tokenizer.
_PROMPT_BYTES_PER_TOKEN = 1.5
#: The `claude` CLI refuses piped stdin past 10 MB.
_CLI_STDIN_MAX_BYTES = 10_000_000
#: Upper bound on a guard reason's length (`profile-guard-token` is 19); bounds a veto item
#: without computing it.
_VETO_REASON_MAX_BYTES = 64
#: Guard pairs past which the size check logs that it is working.
_FIT_LOG_MIN_PAIRS = 1_000_000


def prompt_budget_bytes(model_id: str) -> int:
    """Most bytes one adjudication prompt may have for `model_id`: a share of its context window
    at a conservative bytes-per-token, and never past 90% of the CLI's stdin limit."""
    by_window = int(context_window_tokens(model_id) * _PROMPT_CONTEXT_SHARE * _PROMPT_BYTES_PER_TOKEN)
    return min(by_window, int(_CLI_STDIN_MAX_BYTES * 0.9))


def cluster_key(members: list[dict]) -> str:
    """A content hash of a cluster's identity: the decision-cache key.

    Includes only identity-bearing fields (entity id, normalized name, sorted normalized
    aliases, grounding id) plus the adjudicator version. Ref-count is excluded: gaining
    mentions does not change whether an entity is the same thing as a neighbor.
    Deterministic, so a re-run over unchanged clusters is a no-op; if any member's identity
    changes, only that cluster re-adjudicates."""
    parts = sorted(
        "{}|{}|{}|{}".format(
            m["id"],
            normalize_surface(m["name"]),
            ",".join(sorted(normalize_surface(a) for a in m.get("aliases", []) if a)),
            m.get("grounding") or "",
        )
        for m in members
    )
    payload = HARMONIZE_ADJUDICATOR_VERSION + "\n" + "\n".join(parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()

_SYSTEM = (
    "You harmonize a small cluster of knowledge-base entities that a cheap blocking step "
    "flagged as POSSIBLY the same real-world thing. They are all the same entity type. Using "
    "their names, aliases, controlled-vocabulary grounding, and mention counts, decide which "
    "members denote the SAME real-world entity and should merge, and which are genuinely "
    "DISTINCT.\n"
    "HARD RULES — never merge across any of these, they change real-world identity:\n"
    "- opposite sign/status (a '+' vs '-' form; a 'non-X' form vs 'X').\n"
    "- a specific subtype/member vs its parent, umbrella, or basket category.\n"
    "- a part vs its whole, or two different parts/sites of one whole.\n"
    "- two items that differ only by an enumerator (a trailing number or letter).\n"
    "- two different controlled-vocabulary ids, unless the names are unmistakably identical.\n"
    "Pick the survivor as the most complete, correctly-grounded canonical name. When unsure, "
    "do NOT merge — record the pair under keep_separate or flags.\n"
    "Reply with ONLY a JSON object, no prose:\n"
    '{"merges":[{"survivor_id":"","merge_ids":[""],"reason":"","confidence":"high|medium|low"}],'
    '"keep_separate":[{"ids":[""],"reason":""}],'
    '"flags":[{"ids":[""],"issue":"","note":""}]}'
)


class MergeProposal(BaseModel):
    survivor_id: str
    merge_ids: list[str]
    reason: str = ""
    confidence: str = "low"
    auto_apply: bool = False           # high confidence and no vetoed pair crossed
    human_approved: bool = False       # the cluster was approved in review (cached status)
    blocked_by_guard: list[str] = Field(default_factory=list)  # veto reasons that forced review


class ClusterResult(BaseModel):
    entity_type: str
    member_ids: list[str]
    vetoes: dict[str, str] = Field(default_factory=dict)   # "id_a|id_b" -> reason
    merges: list[MergeProposal] = Field(default_factory=list)
    keep_separate: list[dict] = Field(default_factory=list)
    flags: list[dict] = Field(default_factory=list)
    error: str | None = None
    resolved: bool = False   # cache hit already decided by a human (approved/rejected); not pending


class HarmonizeReport(BaseModel):
    n_entities: int = 0
    n_clusters: int = 0
    cache_hits: int = 0                # clusters served from the decision cache (no LLM this run)
    clusters: list[ClusterResult] = Field(default_factory=list)
    applied_merges: int = 0            # merges actually executed (only when apply=True)
    aborted: bool = False              # breaker tripped (systemic) -> early completion

    @property
    def auto_mergeable(self) -> int:
        return sum(1 for c in self.clusters for m in c.merges if m.auto_apply)

    @property
    def needs_review(self) -> int:
        """Merges awaiting a human this run. Excludes cache-hit clusters a human already
        approved or rejected, so the count agrees with the CLI's `--review` queue (which reads
        only status='pending')."""
        return sum(1 for c in self.clusters if not c.resolved
                   for m in c.merges if not m.auto_apply)

    @property
    def failed(self) -> int:
        """Clusters whose LLM adjudication errored. A failed cluster proposes no merge and is
        not cached, so it re-adjudicates next run."""
        return sum(1 for c in self.clusters if c.error is not None)

    @property
    def refused(self) -> int:
        """Of the failed clusters, those the model declined (`model_refusal`)."""
        return sum(1 for c in self.clusters if c.error is not None and is_refusal_text(c.error))

    @property
    def adjudicated(self) -> int:
        """Clusters that made a fresh LLM call this run (n_clusters - cache_hits)."""
        return max(0, self.n_clusters - self.cache_hits)

    def coverage(self) -> str:
        """One-line stage summary leading with actions (like claims/generate), so a no-op reads
        as zeros: `applied 0 / needs_review 0 / failed 0 / adjudicated 0`, followed by the
        cache-hit and cluster counts."""
        line = (f"applied {self.applied_merges} / needs_review {self.needs_review} / "
                f"failed {self.failed} / adjudicated {self.adjudicated}")
        line += failure_kinds(self.failed, self.refused)
        line += f" · {self.cache_hits} cache-hit of {self.n_clusters} clusters"
        if self.aborted:
            line += " [ABORTED: systemic failure — re-run when healthy]"
        return line


class HarmonizeLLM:
    """Per-cluster adjudicator via the shared `claude` CLI seam (HARMONIZE tier)."""

    def __init__(self, *, settings: str | None = None) -> None:
        self._settings = settings

    def adjudicate_cluster(self, members: list[dict], vetoes: dict) -> dict:
        raw = call_claude(cluster_prompt(members, vetoes), tier="HARMONIZE", system=_SYSTEM,
                          settings=self._settings)
        return _loads_verdict(raw)


_VETO_PREFIX = "\nPAIRS THAT MUST NOT MERGE (deterministic guard): "


def _member_line(m: dict) -> str:
    return (f"  id={m['id']}\n    name={m['name']!r} grounding={m.get('grounding')} "
            f"mentions={m.get('refs')}\n    aliases={m.get('aliases', [])[:8]}")


def _veto_item(a: str, b: str, reason: str) -> str:
    return f"{a} vs {b} ({reason})"


def _prompt_head(members: list[dict]) -> str:
    return f"Entity type: {members[0]['type']}.\nCluster members:\n"


def cluster_prompt(members: list[dict], vetoes: dict) -> str:
    """The adjudication prompt for one cluster. `prompt_fits` measures this same text."""
    listing = "\n".join(_member_line(m) for m in members)
    veto_note = ""
    if vetoes:
        veto_note = _VETO_PREFIX + "; ".join(_veto_item(a, b, r) for (a, b), r in vetoes.items())
    return f"{_prompt_head(members)}{listing}{veto_note}"


def prompt_fits(members: list[dict], budget: int, *,
                guard_token_pairs: tuple[tuple[str, str], ...] = ()) -> bool:
    """Whether `cluster_prompt(members, cluster_veto(members))` has at most `budget` UTF-8 bytes.

    Counts the bytes the prompt would have instead of building it, and stops as soon as the count
    passes the budget, because the veto list is all-pairs and can be very large. A cluster whose
    largest possible veto list still fits is accepted without running the guard."""
    def nbytes(text: str) -> int:
        return len(text.encode("utf-8"))

    size = nbytes(_prompt_head(members)) + sum(nbytes(_member_line(m)) for m in members)
    size += len(members) - 1
    if size > budget:
        return False
    n_pairs = len(members) * (len(members) - 1) // 2
    longest_id = max(nbytes(m["id"]) for m in members)
    worst = nbytes(_VETO_PREFIX) + n_pairs * (
        2 * longest_id + nbytes(_veto_item("", "", "")) + _VETO_REASON_MAX_BYTES + 2)
    if size + worst <= budget:
        return True
    if n_pairs >= _FIT_LOG_MIN_PAIRS:
        _log.info("harmonize: checking a %s cluster of %d member(s) against the %d-byte prompt "
                  "budget", members[0]["type"], len(members), budget)
    first = True
    for i in range(len(members)):
        a = members[i]
        for j in range(i + 1, len(members)):
            b = members[j]
            reason = veto_reason(a["name"], a.get("grounding"), b["name"], b.get("grounding"),
                                 guard_token_pairs=guard_token_pairs)
            if not reason:
                continue
            size += nbytes(_veto_item(a["id"], b["id"], reason))
            size += nbytes(_VETO_PREFIX) if first else 2   # the prefix, then each "; "
            first = False
            if size > budget:
                return False
    return True


def _loads_verdict(raw: str) -> dict:
    """The verdict JSON object in a reply. The system prompt asks for the object alone, but a reply
    can open with a sentence before it. Takes the first object that is a verdict, as the claims
    judge and the extractor do; anything else is a parse error, never a partial verdict."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-z]*\n?|\n?```$", "", raw).strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except (ValueError, json.JSONDecodeError):
        pass
    dec = json.JSONDecoder()
    i = raw.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(raw, i)
        except ValueError:
            obj = None
        if isinstance(obj, dict) and ({"merges", "keep_separate", "flags"} & obj.keys()):
            return obj
        i = raw.find("{", i + 1)
    return {"_parse_error": raw[:400]}


def _decide(verdict: dict, vetoes: dict, entity_type: str, member_ids: list[str]) -> ClusterResult:
    """Deterministic post-processing of one cluster's LLM verdict: a proposed merge
    auto-applies only if high confidence and no member pair it fuses is vetoed; otherwise
    it is downgraded to review. A veto between one of its entities and a member it does not
    fuse does not block it: the cluster's other members are not part of that merge."""
    res = ClusterResult(
        entity_type=entity_type,
        member_ids=member_ids,
        vetoes={f"{a}|{b}": r for (a, b), r in vetoes.items()},
    )
    if "_parse_error" in verdict:
        res.error = verdict["_parse_error"]
        return res
    if "_error" in verdict:
        res.error = verdict["_error"]
        return res
    for m in verdict.get("merges", []):
        sid = m.get("survivor_id")
        mids = [x for x in m.get("merge_ids", []) if x and x != sid]
        if not sid or not mids:
            continue
        conf = str(m.get("confidence", "low")).lower()
        # A merge crosses a veto when both entities of a vetoed pair are among those it fuses.
        fused = {sid, *mids}
        crossed = [r for (a, b), r in vetoes.items() if a in fused and b in fused]
        auto = conf == "high" and not crossed
        res.merges.append(
            MergeProposal(
                survivor_id=sid, merge_ids=mids, reason=str(m.get("reason", "")),
                confidence=conf, auto_apply=auto, blocked_by_guard=sorted(set(crossed)),
            )
        )
    res.keep_separate = list(verdict.get("keep_separate", []))
    res.flags = list(verdict.get("flags", []))
    return res


def run_harmonize(
    store: KnowledgeStore,
    profile: DomainProfile,
    *,
    llm: HarmonizeLLM | None = None,
    apply: bool = False,
    workers: int = 1,
    run_label: str | None = None,
    guard_token_pairs: tuple[tuple[str, str], ...] | None = None,
    prompt_budget: int | None = None,
    identity: GroundingIdentity | None = None,
) -> HarmonizeReport:
    """Block → guard → adjudicate → decide → (optionally) apply. Propose-only unless
    `apply=True`. `llm=None` runs blocking and guard only (no LLM calls), a structural dry
    run. The universal guard signals always apply.

    `guard_token_pairs` defaults to the profile's declared pairs. Pass an explicit tuple to
    override; pass `()` to run with the universal signals only.

    `identity` says which vocabulary ids name one thing (`ekg.resolve.identity`). The default
    reads the built-in registry only, so a form-level vocabulary (ChEMBL) is not compared; pass
    one built with the vocabulary folder (`grounding_identity(..., base_dir=...)`) to compare its
    ids through their `form_of` links. The review functions must get the same `identity`.

    Token accounting mirrors the parallel claims stage: each worker brackets its one LLM call
    with `reset_usage()`/`collect_usage()` in its own thread (the usage buffer is thread-local)
    and returns the totals; the main thread persists them via `record_llm_usage`, so no store
    write happens on a worker thread (SQLite is single-connection). Recorded only when
    `run_label` is set.

    Incrementality: each cluster is content-addressed by `cluster_key`. A cached decision is
    reused and its LLM call skipped, so a re-run over an unchanged store makes no LLM calls.
    The apply step runs over all clusters: `merge_entity` is a no-op when the loser is already
    gone, so re-applying is idempotent and a propose-only run followed by `apply=True` still
    merges.

    Vetoes are not cached: `cluster_veto` is recomputed for every cluster on every run and
    `_decide` applies it to the cached verdict, so a guard change takes effect on the next run
    without invalidating the adjudication cache.

    `prompt_budget` is the most bytes one adjudication prompt may have (default: from the
    HARMONIZE model's context window, `prompt_budget_bytes`). Blocking splits any cluster whose
    prompt would be larger, so no cluster is sent that cannot be read; the split applies to the
    structural dry run too, so both report the same clusters."""
    if guard_token_pairs is None:
        guard_token_pairs = tuple(profile.guard_token_pairs)
    if prompt_budget is None:
        prompt_budget = prompt_budget_bytes(resolve_model("HARMONIZE"))
    if identity is None:
        identity = grounding_identity(profile)
    facts = entity_facts(store, identity)
    _log.info("harmonize: %d entities read; blocking", len(facts))

    def _block_progress(done: int, total: int) -> None:
        store.set_stage_progress("harmonize", done, total, label="blocking")
        _log.info("harmonize: blocking %d/%d name pairs compared", done, total)

    clusters = block(facts, progress=_block_progress,
                     fits=lambda c: prompt_fits(c, prompt_budget,
                                                guard_token_pairs=guard_token_pairs))
    report = HarmonizeReport(n_entities=len(facts), n_clusters=len(clusters))
    _log.info("harmonize: %d entities blocked into %d cluster(s)%s", len(facts), len(clusters),
              "" if llm else " — structural dry run, no adjudication")

    if llm is None:
        for c in clusters:
            vetoes = cluster_veto(c, guard_token_pairs=guard_token_pairs)
            report.clusters.append(
                _decide({"merges": [], "keep_separate": [], "flags": []},
                        vetoes, c[0]["type"], [m["id"] for m in c])
            )
        return report

    # Partition into cache hits (reuse, no LLM) and misses (adjudicate). block() is
    # deterministic, so `clusters` order is stable; keep the key alongside each cluster.
    keyed = [(cluster_key(c), c) for c in clusters]
    _clear_vanished_failures(store, {k for k, _c in keyed})
    misses = [(k, c) for k, c in keyed if store.get_harmonize_decision(k) is None]
    report.cache_hits = len(keyed) - len(misses)
    _log.info("harmonize: %d cluster(s) to adjudicate, %d reused from an earlier pass, "
              "%d worker(s)", len(misses), report.cache_hits, workers)

    def _one(item: tuple[str, list[dict]]) -> tuple[str, list[dict], dict, UsageTotals]:
        key, members = item
        vetoes = cluster_veto(members, guard_token_pairs=guard_token_pairs)
        reset_usage()  # thread-local: brackets this worker's single LLM call
        try:
            verdict = llm.adjudicate_cluster(members, vetoes)
        except Exception as exc:  # noqa: BLE001 — a bad call must not sink the whole pass
            verdict = {"_error": str(exc)}
        return key, members, verdict, collect_usage()

    # `as_completed` (not `ex.map`) records each adjudication as it finishes, so `llm_usage` rows
    # stream during the batch. Completion order is safe because everything downstream keys by
    # `cluster_key`. Writes happen only on this main thread (the SQLite connection is thread-confined).
    fresh_verdicts: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_one, m) for m in misses]
        for done, fut in enumerate(as_completed(futures), 1):
            key, members, verdict, usage = fut.result()
            fresh_verdicts[key] = verdict
            _log.debug("harmonize: %d/%d adjudicated — %s (%d member(s))", done, len(misses),
                       members[0]["type"], len(members))
            if "_error" in verdict:
                _log.warning("harmonize: cluster %s (%s, %d member(s)) FAILED — %s", key,
                             members[0]["type"], len(members), one_line(verdict["_error"]))
            heartbeat(_log, "harmonize", "clusters adjudicated", done, len(misses),
                      f"{sum('_error' in v for v in fresh_verdicts.values())} failed")
            if run_label and getattr(usage, "n_calls", 0):
                store.record_llm_usage(run_label, "harmonize", "cluster", members[0]["id"], usage)

    # Build a ClusterResult for every cluster (hit or miss) and persist miss decisions.
    # A systemic run of adjudication errors trips the breaker -> early completion.
    breaker = FailureBreaker()
    pairs_total = sum(len(c) * (len(c) - 1) // 2 for _, c in keyed)
    pairs_step = max(pairs_total // 100, _DECIDE_MIN_PAIRS)
    pairs_done = pairs_reported = 0
    if keyed:
        store.set_stage_progress("harmonize", 0, pairs_total, label="decide")
    for n, (key, members) in enumerate(keyed, 1):
        vetoes = cluster_veto(members, guard_token_pairs=guard_token_pairs)
        # Telemetry only, and placed before any `continue`/`break` so every cluster is counted.
        pairs_done += len(members) * (len(members) - 1) // 2
        if pairs_done - pairs_reported >= pairs_step or n == len(keyed):
            store.set_stage_progress("harmonize", pairs_done, pairs_total, label="decide")
            _log.info("harmonize: decide %d/%d cluster(s), %d/%d guard pairs",
                      n, len(keyed), pairs_done, pairs_total)
            pairs_reported = pairs_done
        if key in fresh_verdicts:  # a miss just adjudicated -> decide + (maybe) cache it
            result = _decide(fresh_verdicts[key], vetoes, members[0]["type"],
                             [m["id"] for m in members])
            if result.error is not None:
                # Adjudication failed: the cluster proposes no merge. The error verdict is not
                # cached, so the next run re-adjudicates it. Record a journal row keyed by
                # cluster_key and feed the breaker.
                report.clusters.append(result)
                store.set_journal(key, "harmonize", JournalStatus.QUARANTINED,
                                  reason=REFUSAL_REASON if is_refusal_text(result.error) else "llm_error",
                                  error=result.error)
                if breaker.record_failure():
                    report.aborted = True
                    break
                continue
            breaker.record_success()
            # Clear any stale quarantined row from a prior failed attempt on this cluster, so a
            # now-adjudicated cluster is not still counted failed.
            store.delete_journal(key, "harmonize")
            store.put_harmonize_decision(HarmonizeDecision(
                cluster_key=key, entity_type=members[0]["type"],
                member_ids=[m["id"] for m in members], verdict=fresh_verdicts[key],
                status=_status_of(result), run_label=run_label,
            ))
        else:  # cache hit -> reuse the stored verdict, no LLM, no re-write
            cached = store.get_harmonize_decision(key)
            result = _decide(cached.verdict, vetoes, members[0]["type"],
                             [m["id"] for m in members])
            # A human rejection suppresses auto-apply, even for a high-confidence LLM merge.
            # It holds only while the cluster content is unchanged (a change makes a new key).
            if cached.status == "rejected":
                for m in result.merges:
                    m.auto_apply = False
            # A human approval applies every merge of the cluster, as `approve_review` does. The
            # cluster comes back unmerged when resolve is rebuilt; it is merged again here.
            if cached.status == "approved":
                for m in result.merges:
                    m.human_approved = not m.auto_apply
                    m.auto_apply = True
            # A cluster a human already decided is not pending; mark it so `needs_review`
            # agrees with the persisted 'pending' queue the CLI reads.
            result.resolved = cached.status in ("approved", "rejected")
        report.clusters.append(result)

    if apply:
        _log.info("harmonize: applying %d auto merge(s)",
                  sum(len(m.merge_ids) for c in report.clusters for m in c.merges if m.auto_apply))
        for c in report.clusters:
            for m in c.merges:
                if m.auto_apply:
                    prov = (f"harmonize:human-approved:{m.reason[:60]}" if m.human_approved
                            else f"harmonize:{m.confidence}:{m.reason[:80]}")
                    for loser in m.merge_ids:
                        if store.get_entity(loser) is None or store.get_entity(m.survivor_id) is None:
                            continue  # already merged, as on a re-run over an approved cluster
                        store.merge_entity(loser, m.survivor_id, provenance=prov,
                                           run_label=run_label)
                        report.applied_merges += 1
    return report


def _clear_vanished_failures(store: KnowledgeStore, current: set[str]) -> None:
    """Drop failure rows of clusters that no longer exist. A failure is journalled under its
    cluster_key and cleared only when that key later succeeds, but a cluster whose membership
    changes (a merge, a split, a new entity) never comes back under its old key, so its row would
    report a failure for nothing that exists. A key that still exists keeps its row: that cluster
    is retried this run and its row is cleared or rewritten by the result."""
    stale = [j.doc_id for j in store.list_journal(status=JournalStatus.QUARANTINED)
             if j.stage == "harmonize" and j.doc_id not in current]
    for key in stale:
        store.delete_journal(key, "harmonize")
    if stale:
        _log.info("harmonize: cleared %d failure record(s) of clusters that no longer exist", len(stale))


def _status_of(result: ClusterResult) -> str:
    """Persisted lifecycle status for a fresh decision: 'pending' if the cluster has any
    merge that is not auto-applied, else 'auto' (nothing deferred)."""
    return "pending" if any(not m.auto_apply for m in result.merges) else "auto"
