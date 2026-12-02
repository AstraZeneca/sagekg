"""Revision chains: claims resting on revisions of one record are ordered by their newest
revision, a disagreement inside one chain is a supersession (not a contest), a value restated
across a chain is one source, and a revision verdict is vetoed when the later statement restates
the earlier one or names a different thing of its kind."""

from __future__ import annotations

from datetime import date

from ekg.claims.stage import ClaimsStage, _ClaimState, _different_subjects, _EntityResult, _same_values
from ekg.core import (
    Authority,
    DatePrecision,
    DateRole,
    DateSource,
    DocFormat,
    DomainProfile,
    EdgeType,
    Node,
    Ordinal,
    Source,
    SourceLineage,
    TemporalValue,
    Tier,
)


def _vt(d: date) -> TemporalValue:
    return TemporalValue(start=d, end=d, precision=DatePrecision.DAY, role=DateRole.UPDATED_AT,
                         source=DateSource.CORPUS, confidence=Ordinal.HIGH)


def _stage(store, versions: dict[str, date], links: list[tuple[str, str]]) -> ClaimsStage:
    for doc, d in versions.items():
        store.add_source(Source(doc_id=doc, filename=f"{doc}.txt", rel_path=f"{doc}.txt", content_hash=doc,
                                format=DocFormat.TXT, authority=Authority.MEDIUM, valid_time=_vt(d)))
    lineage = {(n, o): SourceLineage(new_doc_id=n, old_doc_id=o, method="test", basis="test") for n, o in links}
    return ClaimsStage(store, DomainProfile(name="t", version="v1", entity_types=("trial",)), lineage=lineage)


def _state(cid: str, docs: set[str], vt: TemporalValue | None = None) -> _ClaimState:
    node = Node(node_id=cid, tier=Tier.DERIVED, type="claim", title=cid, body=cid, proposition=cid)
    return _ClaimState(node=node, note_type="status",
                       agg={"authorities": [Authority.MEDIUM], "valid_time": vt, "support": 1},
                       doc_ids=frozenset(docs))


VERSIONS = {"v1": date(2013, 1, 1), "v5": date(2016, 1, 1), "v9": date(2025, 5, 1)}
LINKS = [("v5", "v1"), ("v9", "v5")]


def test_the_newest_revision_in_the_chain_decides(store):
    st = _stage(store, VERSIONS, LINKS)
    a, b = _state("a", {"v1", "v9"}), _state("b", {"v5"})
    assert st._chain_order(a.doc_ids, b.doc_ids) == 1       # a rests on v9, the newest
    assert st._chain_order(b.doc_ids, a.doc_ids) == -1
    assert st._chain_order(frozenset({"v5"}), frozenset({"v5", "elsewhere"})) == 0


def test_a_disagreement_inside_one_chain_is_a_supersession(store):
    st = _stage(store, VERSIONS, LINKS)
    old, new = _state("recruiting", {"v1"}), _state("completed", {"v9"})
    res = _EntityResult(entity_id="e")
    edges = st._adjudicate_pair(old, new, res)            # the judge's order: old first
    sup = [e for e in edges if e.type is EdgeType.SUPERSEDES]
    assert len(sup) == 1 and sup[0].src == "completed" and sup[0].dst == "recruiting"
    assert old.superseded and new.live_contradictions == 0   # the current value is not contested


def test_without_a_shared_chain_dates_still_decide(store):
    st = _stage(store, VERSIONS, [])
    x, y = _state("x", {"v1"}, _vt(date(2013, 1, 1))), _state("y", {"v9"}, _vt(date(2025, 5, 1)))
    edges = st._adjudicate_pair(x, y, _EntityResult(entity_id="e"))
    assert [e.src for e in edges if e.type is EdgeType.SUPERSEDES] == ["y"]


def test_a_value_restated_across_a_chain_is_one_source(store):
    st = _stage(store, VERSIONS, LINKS)
    st._build_chains()
    assert st._evidence_units({"v1", "v5", "v9"}) == 1
    assert st._evidence_units({"v1", "other"}) == 2


def test_a_restatement_or_a_different_thing_is_not_a_replacement():
    assert _same_values("The estimated completion date is March 2009.",
                        "The completion date is estimated as March 2009.")
    assert not _same_values("The primary endpoint of record 4 is overall survival.",
                            "The primary endpoint of record 4 is progression-free survival.")
    assert not _same_values("Enrolment is 120.", "Enrolment is 66.")
    assert _different_subjects("GDC-4192 gave an ORR of 40%.", "GDC-4198 gave an ORR of 22%.")
    assert not _different_subjects("NCT01 enrolment is 120.", "NCT01 enrolment is 66.")
