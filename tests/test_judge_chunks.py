"""A large claims cluster is judged in bounded chunks, so every note reaches the judge in a call it
can answer; similar notes share a chunk."""

from __future__ import annotations

import pytest

from ekg.claims import ClaimsStage
from ekg.claims.judge import ClaimSpec, ClusterJudgment
from ekg.claims.stage import _chunks, _similarity_order
from ekg.core import (
    Authority,
    DocFormat,
    DomainProfile,
    EdgeType,
    Entity,
    EntityRef,
    Node,
    ResolutionMethod,
    Source,
    SourceLocus,
    Tier,
)
from ekg.store.base import NodeVectors


class _OnePerNote:
    """One claim per note; in every call, the first two claims contradict."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def judge(self, notes):
        self.calls.append([n.node_id for n in notes])
        return ClusterJudgment(
            claims=[ClaimSpec(proposition=n.body, support_note_ids=[n.node_id]) for n in notes],
            contradictions=[(0, 1)] if len(notes) > 1 else [])


def _load(store, n: int) -> None:
    store.add_source(Source(doc_id="D1", filename="D1.txt", rel_path="D1.txt", content_hash="h",
                            format=DocFormat.TXT, authority=Authority.MEDIUM))
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="Trial One"))
    store.add_nodes([Node(
        node_id=f"D1:n{i}", tier=Tier.PRIMARY, type="trial_status", title=f"note {i}",
        body=f"Statement number {i} about Trial One.",
        entity_refs=[EntityRef(surface="Trial One", entity_type="trial", entity_id="e1",
                               resolution=ResolutionMethod.ALIAS)],
        source_provenance=SourceLocus(doc_id="D1")) for i in range(n)])


def _profile() -> DomainProfile:
    return DomainProfile(name="t", version="v1", entity_types=("trial",))


def test_chunks_are_the_fewest_runs_of_near_equal_length():
    assert [len(c) for c in _chunks(list(range(120)), 50)] == [40, 40, 40]
    assert [len(c) for c in _chunks(list(range(50)), 50)] == [50]
    assert [x for c in _chunks(list(range(101)), 50) for x in c] == list(range(101))


def test_a_large_cluster_reaches_the_judge_in_bounded_calls(store, monkeypatch):
    monkeypatch.setenv("EKG_CLAIMS_CHUNK_NOTES", "50")
    _load(store, 120)
    judge = _OnePerNote()
    ClaimsStage(store, _profile(), judge=judge).run(["e1"])
    assert [len(c) for c in judge.calls] == [40, 40, 40]
    cited = {e.dst for c in store.get_nodes_for_entity("e1", tier=Tier.DERIVED.value, type="claim")
             for e in store.get_edges(src=c.node_id, type=EdgeType.DERIVED_FROM)}
    assert len(cited) == 120
    # a contradiction joins two claims of one call, never claims of two calls
    call_of = {nid: k for k, call in enumerate(judge.calls) for nid in call}
    contra = store.get_edges(type=EdgeType.CONTRADICTS)
    assert len(contra) == 3
    for e in contra:
        a, = [x.dst for x in store.get_edges(src=e.src, type=EdgeType.DERIVED_FROM)]
        b, = [x.dst for x in store.get_edges(src=e.dst, type=EdgeType.DERIVED_FROM)]
        assert call_of[a] == call_of[b]


def test_a_cluster_that_fits_one_chunk_is_asked_as_it_is(store, monkeypatch):
    monkeypatch.setenv("EKG_CLAIMS_CHUNK_NOTES", "50")
    _load(store, 7)
    judge = _OnePerNote()
    ClaimsStage(store, _profile(), judge=judge).run(["e1"])
    assert len(judge.calls) == 1 and sorted(judge.calls[0]) == sorted(f"D1:n{i}" for i in range(7))


@pytest.mark.parametrize("with_vectors", [True, False])
def test_similar_notes_share_a_chunk(store, with_vectors):
    _load(store, 8)
    nodes = [store.get_node(f"D1:n{i}") for i in range(8)]
    if with_vectors:
        # even notes point one way, odd notes another: two propositions, interleaved by id
        store.put_vectors(NodeVectors(model="m@2", dim=2, by_node={
            n.node_id: ([1.0, 0.0] if i % 2 == 0 else [0.0, 1.0]) for i, n in enumerate(nodes)}))
        halves = [{n.node_id for n in c} for c in _chunks(_similarity_order(nodes, store), 4)]
        even, odd = ({f"D1:n{i}" for i in range(k, 8, 2)} for k in (0, 1))
        assert sorted(halves, key=sorted) == sorted([even, odd], key=sorted)
    else:
        # no vectors: text order
        assert [n.node_id for n in _similarity_order(nodes, store)] == sorted(
            (n.node_id for n in nodes), key=lambda nid: f"statement number {nid[5:]}")
