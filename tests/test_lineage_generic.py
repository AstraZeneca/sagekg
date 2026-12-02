"""Source lineage and source coverage on a corpus with no pharma vocabulary.

The corpus is municipal: a zoning ordinance, its later amendment, and an unrelated budget memo.
The engine gets no profile hint about ordinances; lineage relies on token rarity within the
corpus, an identifier's shape, the order of two dates, and the `updated_at` date role.
"""

from __future__ import annotations

from datetime import date

from ekg.claims import ClaimsStage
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
    SourceLocus,
    TemporalValue,
    Tier,
)
from ekg.lineage import resolve_lineage
from ekg.lint import measure_source_coverage


def _civic_profile() -> DomainProfile:
    """A toy municipal profile that declares only entity types."""
    return DomainProfile(name="civic", version="v1",
                         entity_types=("ordinance", "district", "department"))


def _vt(d: date) -> TemporalValue:
    return TemporalValue(start=d, precision=DatePrecision.DAY, role=DateRole.UPDATED_AT,
                         source=DateSource.CONTENT, confidence=Ordinal.HIGH)


def _doc(store, doc_id: str, d: date):
    store.add_source(Source(doc_id=doc_id, filename=f"{doc_id}.pdf", rel_path=f"{doc_id}.pdf",
                            content_hash=doc_id, format=DocFormat.PDF, doc_date=d,
                            valid_time=_vt(d), authority=Authority.HIGH))


def _note(store, nid: str, doc: str, body: str, entity_id: str = "ord1",
          etype: str = "ordinance", surface: str = "ORD-2014-88"):
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="provision", title=body[:40],
                          body=body,
                          entity_refs=[EntityRef(surface=surface, entity_type=etype,
                                                 entity_id=entity_id,
                                                 resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id=doc, page=1))])


_ORIGINAL = ("ORD-2014-88 sets the maximum building height in the riverside district at 12 metres "
             "for any new structure.")
_AMENDED = ("ORD-2014-88 sets the maximum building height in the riverside district at 18 metres "
            "for any new structure.")


class _NoConflictJudge:
    """One claim per note and no contradiction; every revision pair is judged REPLACES."""

    def judge(self, notes):
        from ekg.claims.judge import ClaimSpec, ClusterJudgment
        return ClusterJudgment(
            claims=[ClaimSpec(proposition=n.body, support_note_ids=[n.node_id]) for n in notes],
            contradictions=[])

    def revision_verdicts(self, pairs):
        return [("REPLACES", "both set the district's maximum building height") for _ in pairs]


def test_an_ordinance_and_its_amendment_are_recognized_as_one_artifact(store):
    store.upsert_entity(Entity(entity_id="ord1", type="ordinance", canonical_name="ORD-2014-88"))
    store.upsert_entity(Entity(entity_id="dep1", type="department", canonical_name="Finance"))
    _doc(store, "original", date(2014, 5, 6))
    _doc(store, "amendment", date(2019, 11, 12))
    _doc(store, "budget", date(2016, 2, 1))
    _note(store, "n1", "original", _ORIGINAL)
    _note(store, "n2", "amendment", _AMENDED)
    _note(store, "n3", "budget",
          "The finance department allocated 4.2 million to street resurfacing this year.",
          entity_id="dep1", etype="department", surface="Finance")

    out = resolve_lineage(store, use_llm=False)
    assert [(l.new_doc_id, l.old_doc_id) for l in out] == [("amendment", "original")]
    # the identifier signal fires on shape (letters + digits), not on domain knowledge
    assert "shared_rare_identifier" in out[0].signals
    assert out[0].basis, "a recorded relation always states its basis"


def test_the_amendment_supersedes_the_original_provision(store):
    store.upsert_entity(Entity(entity_id="ord1", type="ordinance", canonical_name="ORD-2014-88"))
    _doc(store, "original", date(2014, 5, 6))
    _doc(store, "amendment", date(2019, 11, 12))
    _note(store, "n1", "original", _ORIGINAL)
    _note(store, "n2", "amendment", _AMENDED)
    resolve_lineage(store, use_llm=False)

    ClaimsStage(store, _civic_profile(), judge=_NoConflictJudge()).run(["ord1"])
    sup = store.get_edges(type=EdgeType.SUPERSEDES)
    assert len(sup) == 1
    assert "12 metres" in store.get_node(sup[0].dst).proposition
    assert "18 metres" in store.get_node(sup[0].src).proposition
    assert "maximum building height" in (sup[0].provenance or "")


def test_an_unrelated_document_is_never_linked(store):
    """A budget memo that shares only the corpus and date range with the ordinance is not linked."""
    store.upsert_entity(Entity(entity_id="ord1", type="ordinance", canonical_name="ORD-2014-88"))
    store.upsert_entity(Entity(entity_id="dep1", type="department", canonical_name="Finance"))
    _doc(store, "original", date(2014, 5, 6))
    _doc(store, "budget", date(2016, 2, 1))
    _note(store, "n1", "original", _ORIGINAL)
    _note(store, "n3", "budget",
          "The finance department allocated 4.2 million to street resurfacing this year.",
          entity_id="dep1", etype="department", surface="Finance")
    assert resolve_lineage(store, use_llm=False) == []


def test_coverage_reports_the_dropped_provision(store, tmp_path):
    """Coverage reports the passage that reached no note, with its distinctive terms."""
    _doc(store, "original", date(2014, 5, 6))
    _note(store, "n1", "original", _ORIGINAL)
    text = (_ORIGINAL + "\n"
            "Variances may be granted by the zoning board upon a written finding of hardship.\n")
    d = tmp_path / "decoded_text"
    d.mkdir(parents=True)
    (d / "original.txt").write_text(text, encoding="utf-8")

    cov = measure_source_coverage(store, tmp_path / "decoded_text")
    assert cov.passages == 2 and cov.represented == 1
    assert "Variances" in cov.residue[0].text
    assert "hardship" in cov.residue[0].distinctive
