"""Signs and comparison marks reach the entity id, the alias key and the merge guard, so names of
opposite meaning never share an entity."""

from __future__ import annotations

import itertools

import pytest

from ekg.core import Entity, alias_key, normalize_surface
from ekg.harmonize.guard import _sign_flip
from ekg.resolve.alias import AliasResolver, _slug


@pytest.mark.parametrize("name,slug", [
    ("HER2+", "e_biomarker_her2_plus"),
    ("HER2-", "e_biomarker_her2_minus"),
    ("HER2", "e_biomarker_her2"),
    ("TPS≥50%", "e_biomarker_tps_ge_50"),
    ("TPS<50%", "e_biomarker_tps_lt_50"),
    ("TPS >= 50%", "e_biomarker_tps_ge_50"),
    ("IHC 2+/ISH-", "e_biomarker_ihc_2_plus_ish_minus"),
    ("IHC 2+/ISH+", "e_biomarker_ihc_2_plus_ish_plus"),
    ("Drug X ± Drug Y", "e_biomarker_drug_x_plusminus_drug_y"),
    ("PD-L1", "e_biomarker_pd_l1"),
    ("KEYNOTE-689", "e_biomarker_keynote_689"),
    ("RMC-4550", "e_biomarker_rmc_4550"),
])
def test_the_id_spells_out_signs_and_marks(name, slug):
    assert _slug("biomarker", name) == slug


@pytest.mark.parametrize("name", ["PD-L1", "KEYNOTE-689", "Keynote 689", "keynote_689", "Gastric Cancer",
                                  "(TRIAL-1)", "anti-PD-1", "Cancer/Testis Antigen", "Ω-3 fatty acid"])
def test_a_name_with_no_marks_keeps_its_old_id(name):
    import re
    old = "e_biomarker_" + re.sub(r"[^a-z0-9]+", "_", normalize_surface(name)).strip("_")
    assert _slug("biomarker", name) == old


def test_the_alias_key_keeps_a_trailing_minus_only():
    assert alias_key("HER2-") != alias_key("HER2")
    assert alias_key("KEYNOTE-689") == alias_key("Keynote 689") == alias_key("keynote_689")
    assert alias_key("ER-/PR-") == "er- pr-"
    assert normalize_surface("HER2-") == normalize_surface("HER2")   # cluster keys and the guard unchanged


@pytest.mark.parametrize("order", list(itertools.permutations(["HER2-", "HER2+", "HER2"])))
def test_opposite_names_get_three_entities_in_any_order(store, order):
    ar = AliasResolver(store)
    ids = {name: ar.resolve_or_create("biomarker", name).entity_id for name in order}
    assert len(set(ids.values())) == 3
    for name, eid in ids.items():
        assert store.get_entity(eid).canonical_name == name


def test_a_reuse_is_not_reported_as_created(store):
    ar = AliasResolver(store)
    assert ar.resolve_or_create("biomarker", "PD-L1").created
    again = ar.resolve_or_create("biomarker", "PD L1")      # another key, the same id
    assert again.entity_id == "e_biomarker_pd_l1" and not again.created


def test_a_legacy_id_with_other_marks_is_never_reused(store):
    # an entity minted under the earlier rule: "HER2-" at the plain id
    store.upsert_entity(Entity(entity_id="e_biomarker_her2", type="biomarker", canonical_name="HER2-"))
    res = AliasResolver(store).resolve_or_create("biomarker", "HER2")
    assert res.entity_id is None and res.mark_conflict and not res.created


def test_the_resolve_stage_counts_mark_conflicts(store, oncology):
    from ekg.core import EntityRef, Node, SourceLocus, Tier
    from ekg.resolve import ResolveStage
    store.upsert_entity(Entity(entity_id="e_biomarker_her2", type="biomarker", canonical_name="HER2-"))
    store.add_nodes([Node(node_id="N1", tier=Tier.PRIMARY, type="trial_result", body="HER2 cohort.",
                          entity_refs=[EntityRef(surface="HER2", entity_type="biomarker")],
                          source_provenance=SourceLocus(doc_id="d1"))])
    rep = ResolveStage(store, oncology).run()
    assert rep.mark_conflicts == 1 and rep.resolved == 0
    assert store.get_node("N1").entity_refs[0].entity_id is None
    assert "mark conflicts 1" in rep.coverage()


@pytest.mark.parametrize("a,b,veto", [
    ("TPS≥50%", "TPS<50%", True), ("PD-L1 >1%", "PD-L1 ≤1%", True), ("A + B", "A ± B", True),
    ("HER2+", "HER2-", True), ("TPS≥50%", "TPS>50%", False), ("TPS≥50%", "TPS ≥ 50%", False),
    ("RMC-4550", "RMC4550", False),
])
def test_the_guard_reads_the_same_marks(a, b, veto):
    assert _sign_flip(a, b) is veto


def test_undo_stops_when_a_merged_away_id_is_live_again(store):
    for eid, name in (("e_biomarker_x_minus", "X-"), ("e_biomarker_x", "X")):
        store.upsert_entity(Entity(entity_id=eid, type="biomarker", canonical_name=name))
    store.merge_entity("e_biomarker_x_minus", "e_biomarker_x")
    store.upsert_entity(Entity(entity_id="e_biomarker_x_minus", type="biomarker", canonical_name="X-"))
    before = store.get_entity("e_biomarker_x").model_dump()
    with pytest.raises(ValueError, match="live entity again"):
        store.undo_merges()
    assert store.get_entity("e_biomarker_x").model_dump() == before
