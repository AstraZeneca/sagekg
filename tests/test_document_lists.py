"""The revision pass across entities: members of a list are never paired as revisions of each
other, and each sweep's edges are its own latest verdicts."""

from __future__ import annotations

from datetime import date

from ekg.claims import ClaimsStage
from ekg.claims.judge import ClaimSpec, ClusterJudgment
from ekg.claims.stage import REVISION_BASIS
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

# The earlier version lists sites 1-3, the later one sites 2-4; each names one sponsor.
_DOCS = {
    "older": (date(2019, 3, 1), ["e_site1", "e_site2", "e_site3"], "e_spon_a"),
    "newer": (date(2021, 6, 1), ["e_site2", "e_site3", "e_site4"], "e_spon_b"),
}
_LINEAGE = {("newer", "older"): SourceLineage(new_doc_id="newer", old_doc_id="older",
                                              method="test", basis="one record, two versions")}


class _Judge:
    """One claim per note, no contradictions; every revision pair gets `verdict`."""

    def __init__(self, verdict: str) -> None:
        self.verdict = verdict
        self.pairs: list[tuple[str, str]] = []

    def judge(self, notes):
        return ClusterJudgment(
            claims=[ClaimSpec(proposition=n.body, support_note_ids=[n.node_id]) for n in notes])

    def revision_verdicts(self, pairs):
        self.pairs += [(p.older, p.newer) for p in pairs]
        return [(self.verdict, "the test's verdict") for _ in pairs]


def _load(store) -> None:
    for eid, etype in [(f"e_site{k}", "site") for k in range(1, 5)] + [("e_spon_a", "sponsor"),
                                                                         ("e_spon_b", "sponsor")]:
        store.upsert_entity(Entity(entity_id=eid, type=etype, canonical_name=eid[2:]))
    for doc, (d, sites, sponsor) in _DOCS.items():
        store.add_source(Source(
            doc_id=doc, filename=f"{doc}.txt", rel_path=f"{doc}.txt", content_hash=doc,
            format=DocFormat.TXT, doc_date=d, authority=Authority.MEDIUM,
            valid_time=TemporalValue(start=d, precision=DatePrecision.DAY, role=DateRole.UPDATED_AT,
                                     source=DateSource.CONTENT, confidence=Ordinal.HIGH)))

        def note(nid, ntype, body, eid, etype):
            return Node(node_id=f"{doc}:{nid}", tier=Tier.PRIMARY, type=ntype, title=body[:40],
                        body=body, source_provenance=SourceLocus(doc_id=doc),
                        entity_refs=[EntityRef(surface=eid[2:], entity_type=etype, entity_id=eid,
                                               resolution=ResolutionMethod.ALIAS)])
        store.add_nodes([note(f"s{k}", "status", f"Site {s[6:]} is recruiting ({doc}).", s, "site")
                         for k, s in enumerate(sites)]
                        + [note("p", "sponsor", f"The lead sponsor is {sponsor[7:]}.", sponsor,
                                "sponsor")])


def _profile() -> DomainProfile:
    return DomainProfile(name="t", version="v1", entity_types=("site", "sponsor"))


def _sweep_edges(store) -> list:
    """Revision edges between claims on two entities: the sweep's."""
    def on(cid):
        return store.get_node(cid).entity_refs[0].entity_id
    return [e for t in (EdgeType.SUPERSEDES, EdgeType.CONTRADICTS) for e in store.get_edges(type=t)
            if (e.provenance or "").startswith(REVISION_BASIS) and on(e.src) != on(e.dst)]


def test_list_members_are_not_paired_but_a_single_value_is(store):
    _load(store)
    judge = _Judge("REPLACES")
    ClaimsStage(store, _profile(), judge=judge, lineage=dict(_LINEAGE)).run()
    asked = {(o.split(" (")[0], n.split(" (")[0]) for o, n in judge.pairs}
    # the sponsor is one value per version, so its change is asked about and recorded
    assert ("The lead sponsor is a.", "The lead sponsor is b.") in asked
    # each site is its own subject: site 1 is never asked about as replaced by site 4
    assert not any(o != n and o.startswith("Site") and n.startswith("Site") for o, n in asked)
    # a site in both versions is still compared with itself, inside its own shard
    assert ("Site 2 is recruiting", "Site 2 is recruiting") in asked
    sup = [e for e in _sweep_edges(store) if e.type is EdgeType.SUPERSEDES]
    assert len(sup) == 1 and "lead sponsor is b" in store.get_node(sup[0].src).body


def test_a_sweep_replaces_the_edges_of_the_sweep_before(store):
    _load(store)
    ClaimsStage(store, _profile(), judge=_Judge("REPLACES"), lineage=dict(_LINEAGE)).run()
    assert _sweep_edges(store)
    shard = [e for e in store.get_edges(type=EdgeType.SUPERSEDES) if e not in _sweep_edges(store)]
    assert shard, "the shards' own revision edges are part of the fixture"
    # the next run rebuilds no shard and now rules every pair a different aspect
    ClaimsStage(store, _profile(), judge=_Judge("DIFFERENT_ASPECT"), lineage=dict(_LINEAGE)).run([])
    assert _sweep_edges(store) == []
    assert all(e in store.get_edges(type=EdgeType.SUPERSEDES) for e in shard)


def test_statements_listed_about_one_entity_are_not_paired(store):
    """Twelve `status` statements per version about one entity are a list; its one `enrollment`
    statement per version is a value, and its change is still asked about."""
    store.upsert_entity(Entity(entity_id="e_trial", type="site", canonical_name="Trial"))
    for doc, (d, _, _) in _DOCS.items():
        store.add_source(Source(doc_id=doc, filename=f"{doc}.txt", rel_path=f"{doc}.txt",
                                content_hash=doc, format=DocFormat.TXT, doc_date=d,
                                authority=Authority.MEDIUM))
        ref = [EntityRef(surface="Trial", entity_type="site", entity_id="e_trial",
                         resolution=ResolutionMethod.ALIAS)]
        store.add_nodes([Node(node_id=f"{doc}:s{k}", tier=Tier.PRIMARY, type="status",
                              title="s", body=f"Location {k} of Trial is open ({doc}).",
                              entity_refs=ref, source_provenance=SourceLocus(doc_id=doc))
                         for k in range(12)]
                        + [Node(node_id=f"{doc}:e", tier=Tier.PRIMARY, type="enrollment", title="e",
                                body=f"Trial enrols {40 if doc == 'older' else 60} people.",
                                entity_refs=ref, source_provenance=SourceLocus(doc_id=doc))])
    judge = _Judge("REPLACES")
    ClaimsStage(store, _profile(), judge=judge, lineage=dict(_LINEAGE)).run()
    assert judge.pairs == [("Trial enrols 40 people.", "Trial enrols 60 people.")]
