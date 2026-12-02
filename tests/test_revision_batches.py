"""The claims revision pass at corpus scale: batched judge calls and lineage-indexed pairing.

The corpus-scope sweep (`ClaimsStage._revision_sweep`) must fit a large corpus: its pairs go in
batches that each fit one call, a failed batch costs only its own pairs, and a lineage index finds
exactly the pairs, in exactly the order, an all-pairs loop over every claim would find.
"""

from __future__ import annotations

import random
import time
from datetime import date

import pytest

from ekg.claims import ClaimsStage
from ekg.claims import judge as judge_mod
from ekg.claims import stage as stage_mod
from ekg.claims.judge import RevisionPair, revision_batches
from ekg.claims.stage import _anchor, _ClaimState, _EntityResult
from ekg.core import (
    Authority,
    DatePrecision,
    DateRole,
    DateSource,
    DocFormat,
    DomainProfile,
    EdgeType,
    Entity,
    EntityRef,
    Node,
    Ordinal,
    ResolutionMethod,
    Source,
    SourceLineage,
    SourceLocus,
    TemporalValue,
    Tier,
)
from ekg.lineage import revision_order
from ekg.llm import ClaudeError


def _pair(i: int, words: int = 5) -> RevisionPair:
    return RevisionPair(older_id=f"o{i}", newer_id=f"n{i}", older=" ".join(["old"] * words),
                        newer=" ".join(["new"] * words))


# --------------------------------------------------------------------------- batches
def test_batches_split_on_pair_count_and_keep_order(monkeypatch):
    monkeypatch.setattr(judge_mod, "REVISION_BATCH_PAIRS", 3)
    pairs = [_pair(i) for i in range(8)]
    batches = revision_batches(pairs, budget_bytes=10**9)
    assert [len(b) for b in batches] == [3, 3, 2]
    assert [p for b in batches for p in b] == pairs


def test_batches_split_on_the_byte_budget():
    pairs = [_pair(i, words=50) for i in range(6)]  # 438 bytes each with the frame
    batches = revision_batches(pairs, budget_bytes=1_000)
    assert [len(b) for b in batches] == [2, 2, 2]


def test_a_pair_over_the_budget_is_a_batch_of_its_own():
    pairs = [_pair(0), _pair(1, words=2_000), _pair(2)]
    assert [len(b) for b in revision_batches(pairs, budget_bytes=1_000)] == [1, 1, 1]


def test_a_short_list_is_one_batch_so_its_prompt_is_unchanged():
    pairs = [_pair(i) for i in range(10)]
    assert revision_batches(pairs) == [pairs]


# --------------------------------------------------------------------------- pairing
class _Recorder:
    """Records each pair the revision pass asks about; never orders anything."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, str]] = []

    def judge(self, notes):  # pragma: no cover - the pass under test never builds claims
        raise AssertionError

    def revision_verdicts(self, pairs):
        self.seen += [(p.older_id, p.newer_id) for p in pairs]
        return [("DIFFERENT_ASPECT", "") for _ in pairs]


def _all_pairs(states, lineage, cross_entity_only):
    """An all-pairs loop over every claim: the reference the lineage index must match. Each pair
    of claims is offered once, in the first direction a relation gives it (the fixture's random
    relations can link two documents both ways)."""
    out, offered = [], set()
    for a in states:
        for b in states:
            if a is b or a.note_type != b.note_type or a.doc_ids & b.doc_ids:
                continue
            if cross_entity_only and _anchor(a.node) and _anchor(b.node) \
                    and _anchor(a.node).entity_id == _anchor(b.node).entity_id:
                continue
            if any((n, o) in lineage for n in a.doc_ids for o in b.doc_ids):
                key = frozenset((a.node.node_id, b.node.node_id))
                if key not in offered:
                    offered.add(key)
                    out.append((b.node.node_id, a.node.node_id))
    return out


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("cross_entity_only", [False, True])
def test_the_lineage_index_finds_what_the_all_pairs_loop_found(store, seed, cross_entity_only,
                                                                monkeypatch):
    # Pairing only: the fixture's documents each hold several entities, which the list rule
    # (`test_document_lists`) would otherwise keep apart.
    monkeypatch.setattr(stage_mod, "LISTED_ENTITIES", 10**6)
    rnd = random.Random(seed)
    docs = [f"d{i}" for i in range(10)]
    lineage = {}
    for _ in range(8):
        new, old = rnd.sample(docs, 2)
        lineage[(new, old)] = SourceLineage(new_doc_id=new, old_doc_id=old, method="test",
                                            basis="test")
    states = []
    for k in range(40):
        refs = [] if rnd.random() < 0.2 else [EntityRef(
            surface="x", entity_type="trial", entity_id=f"e{rnd.randrange(4)}",
            resolution=ResolutionMethod.ALIAS)]
        node = Node(node_id=f"c{k}", tier=Tier.DERIVED, type="claim", title="t", body=f"claim {k}",
                    entity_refs=refs)
        states.append(_ClaimState(node=node, note_type=rnd.choice(["a", "b"]), agg={},
                                  doc_ids=frozenset(rnd.sample(docs, rnd.choice([1, 1, 2])))))
    rec = _Recorder()
    stage = ClaimsStage(store, DomainProfile(name="t", version="v1", entity_types=("trial",)),
                        judge=rec, lineage=lineage)
    stage._adjudicate_across_revisions(states, _EntityResult(entity_id="x"),
                                       cross_entity_only=cross_entity_only)
    expected = _all_pairs(states, lineage, cross_entity_only)
    assert expected, "the fixture must produce pairs"
    assert rec.seen == expected


# --------------------------------------------------------------------------- verdicts
def test_parallel_batches_return_what_serial_batches_return(store, monkeypatch):
    monkeypatch.setattr(judge_mod, "REVISION_BATCH_PAIRS", 4)

    class Slow:
        def revision_verdicts(self, pairs):
            time.sleep(random.uniform(0.0, 0.02))  # finish out of order
            return [("REPLACES", p.older_id) for p in pairs]

    stage = ClaimsStage(store, DomainProfile(name="t", version="v1", entity_types=("trial",)),
                        judge=Slow())
    pairs = [_pair(i) for i in range(30)]
    serial = stage._revision_verdicts(pairs, workers=1)
    assert stage._revision_verdicts(pairs, workers=6) == serial
    assert [why for _, why in serial] == [p.older_id for p in pairs]


def test_a_failed_batch_raises_unless_the_caller_skips_it(store, monkeypatch):
    """The per-entity pass keeps raising, so the entity is recorded as `llm_error` and rebuilt next
    run; the sweep skips the batch."""
    monkeypatch.setattr(judge_mod, "REVISION_BATCH_PAIRS", 2)

    class Flaky:
        def revision_verdicts(self, pairs):
            if any(p.older_id == "o2" for p in pairs):
                raise ClaudeError("claude exited 1")
            return [("SAME", "") for _ in pairs]

    stage = ClaimsStage(store, DomainProfile(name="t", version="v1", entity_types=("trial",)),
                        judge=Flaky())
    pairs = [_pair(i) for i in range(5)]
    with pytest.raises(ClaudeError):
        stage._revision_verdicts(pairs)
    got = stage._revision_verdicts(pairs, skip_failed=True)
    assert got == [("SAME", ""), ("SAME", ""), None, None, ("SAME", "")]


# --------------------------------------------------------------------------- the sweep end to end
def _vt(d: date) -> TemporalValue:
    return TemporalValue(start=d, precision=DatePrecision.DAY, role=DateRole.UPDATED_AT,
                         source=DateSource.CONTENT, confidence=Ordinal.HIGH)


def _records(store, n: int) -> None:
    """`n` records at two versions. Each version names its subject as a different entity, so the
    two endpoint claims never share a shard and only the sweep can pair them."""
    for i in range(n):
        for doc, d, eid, body in ((f"old{i}", date(2019, 3, 1), f"e_old{i}",
                                   f"The primary endpoint of record {i} is overall survival."),
                                  (f"new{i}", date(2021, 6, 1), f"e_new{i}",
                                   f"The primary endpoint of record {i} is progression-free survival.")):
            store.upsert_entity(Entity(entity_id=eid, type="trial", canonical_name=eid))
            store.add_source(Source(doc_id=doc, filename=f"{doc}.txt", rel_path=f"{doc}.txt",
                                    content_hash=doc, format=DocFormat.TXT, doc_date=d,
                                    authority=Authority.MEDIUM, valid_time=_vt(d)))
            store.add_nodes([Node(
                node_id=f"{doc}:n", tier=Tier.PRIMARY, type="trial_registration", title=body[:40],
                body=body, entity_refs=[EntityRef(surface=eid, entity_type="trial", entity_id=eid,
                                                  resolution=ResolutionMethod.ALIAS)],
                source_provenance=SourceLocus(doc_id=doc, page=1))])
        store.put_source_lineage(SourceLineage(new_doc_id=f"new{i}", old_doc_id=f"old{i}",
                                               method="test", basis="version 2 of the record"))


def test_a_failed_sweep_batch_costs_only_its_own_pairs(store, monkeypatch):
    monkeypatch.setattr(judge_mod, "REVISION_BATCH_PAIRS", 3)

    class Judge:
        def __init__(self):
            self.calls: list[int] = []

        def judge(self, notes):
            from ekg.claims.judge import ClaimSpec, ClusterJudgment
            return ClusterJudgment(
                claims=[ClaimSpec(proposition=n.body, support_note_ids=[n.node_id]) for n in notes],
                contradictions=[])

        def revision_verdicts(self, pairs):
            self.calls.append(len(pairs))
            if any("record 4 " in p.older for p in pairs):
                raise ClaudeError("claude exited 1")
            return [("REPLACES", "both state the primary endpoint") for _ in pairs]

    _records(store, 10)
    j = Judge()
    stage = ClaimsStage(store, DomainProfile(name="t", version="v1", entity_types=("trial",)),
                        judge=j, lineage=revision_order(store.list_source_lineage()))
    report = stage.run()  # must not raise
    assert not report.aborted
    assert j.calls == [3, 3, 3, 1], "10 cross-shard pairs in batches of at most 3"
    retired = {store.get_node(e.dst).proposition for e in store.get_edges(type=EdgeType.SUPERSEDES)}
    assert len(retired) == 7, "the 3 pairs of the failed batch add nothing; the other 7 are ordered"
    assert not any("record 4 " in p for p in retired)
    assert all("overall survival" in p for p in retired)
