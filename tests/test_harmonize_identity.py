"""Vocabulary ids in harmonize: the guard reads any vocabulary's id from the entity it grounds,
compares ids at the vocabulary's identity level (a salt and its parent compound are one thing),
and the review path reads them exactly as a run does. Also the enumerator rule for numbers run
onto letters, roman numerals and versions. A fake adjudicator stands in for the LLM."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ekg.core import Entity, EntityRef, Node, SourceLocus, Tier
from ekg.harmonize import (
    entity_facts, export_reviews, list_review_items, run_harmonize, veto_reason,
)
from ekg.harmonize.blocking import grounding_of
from ekg.resolve.identity import GroundingIdentity, form_links, grounding_identity
from ekg.resolve.models import VocabularyTerm


def _ent(store, eid, name, typ, prov):
    store.upsert_entity(Entity(entity_id=eid, type=typ, canonical_name=name, aliases=[],
                               resolver_provenance=prov))


def _note(store, nid, eid, typ, doc="d1"):
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="note", body="x",
                          entity_refs=[EntityRef(surface=nid, entity_type=typ, entity_id=eid)],
                          source_provenance=SourceLocus(doc_id=doc))])


class _MergeAll:
    """Proposes merging every member into the first, at high confidence."""

    def adjudicate_cluster(self, members, vetoes):
        ids = [m["id"] for m in members]
        return {"merges": [{"survivor_id": ids[0], "merge_ids": ids[1:], "reason": "fake",
                            "confidence": "high"}], "keep_separate": [], "flags": []}


def _binding(entity_type, vocabulary):
    return SimpleNamespace(entity_type=entity_type, vocabulary=vocabulary, is_alias=False,
                           strategy=None)


# ---- reading the id -----------------------------------------------------------------------------

@pytest.mark.parametrize("eid,prov", [
    ("MONDO:0005575", "mondo:MONDO:0005575"),
    ("HGNC:3431", "hgnc:HGNC:3431"),
    ("CHEMBL1773", "chembl:CHEMBL1773"),
    ("https://ror.org/02qp3tb03", "llm-expand:Mayo Clinic in Rochester->Mayo Clinic:https://ror.org/02qp3tb03"),
    ("CHEMBL1200775", "llm-expand:LUPRON DEPOT 45 mg->LUPRON DEPOT:CHEMBL1200775"),
    ("INST-7", "instruments.csv:INST-7"),
    ("CHEMBL1773", "chembl:CHEMBL1773 | harmonize:high:same drug #m35"),
])
def test_the_id_is_read_from_the_entity_it_grounds(eid, prov):
    """Any vocabulary's id format, a profile's own file included; merge notes after the
    resolver's part are ignored; a name in an llm-expand chain is never read as an id."""
    assert grounding_of(prov, eid) == eid


def test_an_alias_mint_has_no_id_and_the_provenance_only_reading_reads_curies():
    assert grounding_of("alias-db", "e_drug_x") is None
    assert grounding_of("llm-expand:X->Y", "e_drug_y") is None
    assert grounding_of("mondo:MONDO:0001056") == "MONDO:0001056"
    assert grounding_of("chembl:CHEMBL1773") is None  # why the entity id is needed


# ---- identity keys ------------------------------------------------------------------------------

def test_a_form_level_vocabulary_compares_parents():
    links = form_links([
        VocabularyTerm(id="CHEMBL1200863", label="MELPHALAN HYDROCHLORIDE",
                       relationships={"form_of": ["CHEMBL852"]}),
        VocabularyTerm(id="CHEMBL852", label="MELPHALAN"),
    ])
    ident = GroundingIdentity({"drug": links})
    assert ident.key("drug", "CHEMBL1200863") == ident.key("drug", "CHEMBL852") == "CHEMBL852"
    assert ident.key("drug", "CHEMBL3989868") == "CHEMBL3989868"  # no link: its own parent
    assert ident.key("indication", "MONDO:1") == "MONDO:1"         # concept-level type
    assert ident.key("drug", None) is None


def test_a_form_level_vocabulary_without_link_data_is_not_compared():
    ident = GroundingIdentity({"drug": None})
    assert ident.key("drug", "CHEMBL1773") is None


def test_the_registry_declares_chembl_form_level_and_the_folder_supplies_its_links(tmp_path):
    profile = SimpleNamespace(resolvers=[_binding("drug", "chembl"), _binding("org", "ror"),
                                         _binding("indication", "mondo")])
    no_data = grounding_identity(profile)
    assert no_data.form_level_types() == {"drug": False}
    (tmp_path / "chembl_drugs.json").write_text(json.dumps([
        {"id": "CHEMBL1200863", "label": "MELPHALAN HYDROCHLORIDE",
         "relationships": {"form_of": ["CHEMBL852"]}},
        {"id": "CHEMBL852", "label": "MELPHALAN"}]))
    with_data = grounding_identity(profile, base_dir=tmp_path)
    assert with_data.form_level_types() == {"drug": True}
    assert with_data.key("drug", "CHEMBL1200863") == "CHEMBL852"
    assert with_data.key("org", "https://ror.org/1") == "https://ror.org/1"


def test_a_profile_file_with_form_links_is_form_level_without_a_declaration(tmp_path):
    (tmp_path / "forms.json").write_text(json.dumps([
        {"id": "F2", "label": "thing, packaged", "relationships": {"form_of": ["F1"]}},
        {"id": "F1", "label": "thing"}]))
    profile = SimpleNamespace(resolvers=[_binding("product", "forms.json")])
    assert grounding_identity(profile, base_dir=tmp_path).key("product", "F2") == "F1"


# ---- the guard on vocabulary ids ----------------------------------------------------------------

def _two(store, typ, a, b):
    (ida, na, pa), (idb, nb, pb) = a, b
    _ent(store, ida, na, typ, pa)
    _ent(store, idb, nb, typ, pb)
    _note(store, "n1", ida, typ)
    _note(store, "n2", idb, typ)


def test_two_organizations_with_different_ror_ids_are_not_auto_merged(store):
    _two(store, "org", ("https://ror.org/04a105t20", "St. Mary's Hospital", "ror:https://ror.org/04a105t20"),
         ("https://ror.org/046taf492", "St. Mary's Hospital", "ror:https://ror.org/046taf492"))
    profile = SimpleNamespace(resolvers=[_binding("org", "ror")], guard_token_pairs=[])
    rep = run_harmonize(store, profile, llm=_MergeAll(), apply=True)
    (merge,) = [m for c in rep.clusters for m in c.merges]
    assert merge.auto_apply is False and "distinct-grounding" in merge.blocked_by_guard
    assert store.get_entity("https://ror.org/046taf492") is not None


def test_a_salt_and_its_parent_merge_but_two_drugs_do_not(store, tmp_path):
    (tmp_path / "chembl_drugs.json").write_text(json.dumps([
        {"id": "CHEMBL1200863", "label": "MELPHALAN HYDROCHLORIDE",
         "relationships": {"form_of": ["CHEMBL852"]}},
        {"id": "CHEMBL852", "label": "MELPHALAN"}]))
    profile = SimpleNamespace(resolvers=[_binding("drug", "chembl")], guard_token_pairs=[])
    ident = grounding_identity(profile, base_dir=tmp_path)
    salt = [("CHEMBL852", "MELPHALAN", "chembl:CHEMBL852"),
            ("CHEMBL1200863", "MELPHALAN HYDROCHLORIDE", "chembl:CHEMBL1200863")]
    facts = {f["id"]: f for f in [*_facts(store, salt, ident)]}
    assert facts["CHEMBL852"]["grounding"] == facts["CHEMBL1200863"]["grounding"] == "CHEMBL852"
    assert veto_reason("MELPHALAN", "CHEMBL852", "MELPHALAN HYDROCHLORIDE", "CHEMBL852") is None
    assert veto_reason("TUCATINIB", "CHEMBL3989868", "ALPELISIB", "CHEMBL2396661") == "distinct-grounding"


def _facts(store, ents, ident):
    for i, (eid, name, prov) in enumerate(ents):
        _ent(store, eid, name, "drug", prov)
        _note(store, f"n{i}", eid, "drug")
    return entity_facts(store, ident)


def test_without_link_data_chembl_ids_do_not_veto(store):
    """The registry alone: ChEMBL is form-level with no links, so its ids are not compared and
    a salt and its parent are not held apart."""
    _two(store, "drug", ("CHEMBL852", "MELPHALAN", "chembl:CHEMBL852"),
         ("CHEMBL1200863", "MELPHALAN HYDROCHLORIDE", "chembl:CHEMBL1200863"))
    profile = SimpleNamespace(resolvers=[_binding("drug", "chembl")], guard_token_pairs=[])
    facts = entity_facts(store, grounding_identity(profile))
    assert {f["grounding"] for f in facts} == {None}


def test_the_review_path_reads_ids_as_the_run_does(store, tmp_path):
    """A run vetoes two ROR ids (two hospitals of one name); the export lists the merge as a guarded review item, and
    without the run's identity the review would not see the veto."""
    _two(store, "org", ("https://ror.org/04a105t20", "St. Mary's Hospital", "ror:https://ror.org/04a105t20"),
         ("https://ror.org/046taf492", "St. Mary's Hospital", "ror:https://ror.org/046taf492"))
    profile = SimpleNamespace(resolvers=[_binding("org", "ror")], guard_token_pairs=[])
    ident = grounding_identity(profile)
    run_harmonize(store, profile, llm=_MergeAll(), apply=True, identity=ident)
    (item,) = list_review_items(store, identity=ident)
    assert item.blocked_by_guard == ["distinct-grounding"]
    assert export_reviews(store, str(tmp_path / "q.tsv"), identity=ident) == 1
    assert list_review_items(store) == []  # the provenance-only reading sees no veto, so no item


# ---- enumerators run onto letters, roman numerals, versions -------------------------------------

@pytest.mark.parametrize("a,b", [
    ("DESTINY-Breast01", "DESTINY-Breast11"), ("BRCA1", "BRCA2"), ("CDK4", "CDK6"),
    ("TRUST-I", "TRUST-II"), ("Phase I", "Phase II"), ("CTCAE v4.0", "CTCAE v5.0"),
    ("CTCAE v4.0", "CTCAE v4.03"), ("Section 3", "Section 3.1"), ("H1N1", "H3N2"),
    ("World War I", "World War II"), ("Apollo11", "Apollo13"), ("Vitamin B12", "Vitamin B6"),
])
def test_names_that_differ_only_by_an_enumerator_are_vetoed(a, b):
    assert veto_reason(a, None, b, None) == "enumerator-flip"


@pytest.mark.parametrize("a,b", [
    ("SOLO1", "SOLO-1"), ("HER2", "HER-2"), ("IL-2", "IL2"), ("DESTINY-Breast01", "DESTINY-Breast1"),
    ("CTCAE v4", "CTCAE v4.0"), ("Cyclophosphamide IV", "Cyclophosphamide"),
    ("KRAS p.G12C", "KRAS G12C"), ("EORTC-QLQ30", "EORTC QLQ-C30"), ("RECIST v1.1", "RECIST 1.1"),
    ("Studio54", "Studio 54"), ("COVID-19", "COVID19"), ("E2100", "Study E2100"),
])
def test_the_same_name_written_differently_is_not_vetoed(a, b):
    assert veto_reason(a, None, b, None) is None
