"""`resolve --entity-ids`: the mentions linked to the named entities are resolved again."""

from __future__ import annotations

import pytest

from ekg.core import EntityRef, Node, SourceLocus, Tier
from ekg.orchestrate.drivers import run_resolve
from ekg.orchestrate.errors import ConfigurationError
from ekg.resolve import AliasResolver, StrategyTree
from ekg.resolve.models import VocabularyTerm


def _note(store, nid, surface, doc="d1", tier=Tier.PRIMARY, type="trial_result", entity_id=None):
    store.add_nodes([Node(node_id=nid, tier=tier, type=type, body="x",
                          entity_refs=[EntityRef(surface=surface, entity_type="target",
                                                 entity_id=entity_id)],
                          source_provenance=SourceLocus(doc_id=doc) if tier is Tier.PRIMARY
                          else None)])


def _voc(*terms):
    return {"target": StrategyTree("hgnc", [VocabularyTerm(id=i, label=l, synonyms=list(s))
                                            for i, l, s in terms])}


def _resolve(project, store, voc, **kw):
    return run_resolve(project, store=store, vocabularies=voc, allow_missing_vocab=True, **kw)


def _linked(store, nid):
    return store.get_node(nid).entity_refs[0].entity_id


@pytest.fixture
def linked(project, store):
    """Two notes on a wrong vocabulary link (through a synonym), one on a right one."""
    _note(store, "N1", "Widgetase")
    _note(store, "N2", "widgetase", doc="d2")
    _note(store, "N3", "Gadget Kinase", doc="d3")
    _resolve(project, store, _voc(("T:9", "Wrong Gene", ["WIDGETASE"]), ("T:1", "Gadget Kinase", [])),
             run_label="r0")
    assert _linked(store, "N1") == _linked(store, "N2") == "T:9"
    return store


def test_a_vocabulary_change_takes_effect_for_the_named_entity_only(project, linked):
    rep = _resolve(project, linked, _voc(("T:9", "Wrong Gene", []), ("T:1", "Gadget Kinase", [])),
                   entity_ids=["T:9"], run_label="r1")
    assert rep.cleared == 2
    assert _linked(linked, "N1") == _linked(linked, "N2") != "T:9"     # minted from the name
    assert _linked(linked, "N3") == "T:1"                              # untouched
    assert linked.get_entity("T:9") is None                            # no mention left: gone
    assert "T:9" not in AliasResolver(linked).candidates("target", "Widgetase")


def test_only_primary_links_are_cleared(linked):
    _note(linked, "C1", "Widgetase", tier=Tier.DERIVED, type="claim", entity_id="T:9")
    _note(linked, "page_T:9", "Widgetase", tier=Tier.DERIVED, type="page", entity_id="T:9")
    counts = linked.clear_entity_links(["T:9"])
    assert counts["node_entity_refs"] == 2                             # N1, N2; not C1 or the page
    assert _linked(linked, "C1") == _linked(linked, "page_T:9") == "T:9"
    assert linked.get_node("N1").entity_refs[0].entity_id is None


def test_the_sweep_removes_claims_and_page_of_an_entity_left_without_notes(project, linked):
    _note(linked, "C1", "Widgetase", tier=Tier.DERIVED, type="claim", entity_id="T:9")
    _note(linked, "page_T:9", "Widgetase", tier=Tier.DERIVED, type="page", entity_id="T:9")
    rep = _resolve(project, linked, _voc(("T:9", "Wrong Gene", []), ("T:1", "Gadget Kinase", [])),
                   entity_ids=["T:9"], run_label="r1")
    assert rep.emptied == 1
    assert linked.get_node("C1") is None and linked.get_node("page_T:9") is None
    assert linked.get_entity("T:9") is None


def test_an_entity_the_vocabulary_still_gives_comes_back_with_its_notes(project, linked):
    _note(linked, "C1", "Gadget Kinase", tier=Tier.DERIVED, type="claim", entity_id="T:1")
    rep = _resolve(project, linked, _voc(("T:1", "Gadget Kinase", [])), entity_ids=["T:1"],
                   run_label="r1")
    assert rep.cleared == 1 and rep.emptied == 0
    assert _linked(linked, "N3") == "T:1" and linked.get_node("C1") is not None


def test_homonym_alias_rows_under_the_cleared_surface_go_too(project, linked):
    """An alias row on the same surface naming another entity would answer the mention from the
    alias table and bypass the new rules."""
    AliasResolver(linked).register_alias("target", "Widgetase", "e_target_other")
    linked.clear_entity_links(["T:9"])
    assert AliasResolver(linked).candidates("target", "Widgetase") == []


def test_unknown_and_merged_ids_are_refused_before_anything_changes(project, linked):
    with pytest.raises(ConfigurationError, match="not entities"):
        _resolve(project, linked, _voc(), entity_ids=["T:9", "NOPE"], run_label="r1")
    assert _linked(linked, "N1") == "T:9"
    linked.merge_entity("T:9", "T:1")
    with pytest.raises(ConfigurationError, match="merge records"):
        _resolve(project, linked, _voc(), entity_ids=["T:1"], run_label="r2")
    assert _linked(linked, "N3") == "T:1"


def test_entity_ids_and_rebuild_are_exclusive():
    from argparse import Namespace

    from ekg.cli import _entity_ids
    with pytest.raises(ConfigurationError, match="--rebuild"):
        _entity_ids(Namespace(entity_ids="T:9", rebuild=True))


def test_the_resolve_command_takes_the_flag():
    from ekg.cli import _build_parser
    args = _build_parser().parse_args(["resolve", "--project", "p", "--entity-ids", "@ids.txt"])
    assert args.entity_ids == "@ids.txt"


def test_workers_give_the_same_result(project, store):
    for nid, doc in (("N1", "d1"), ("N2", "d2"), ("N3", "d3"), ("N4", "d4")):
        _note(store, nid, "Widgetase", doc=doc)
    _resolve(project, store, _voc(("T:9", "Wrong Gene", ["WIDGETASE"])), run_label="r0")
    _resolve(project, store, _voc(("T:9", "Wrong Gene", [])), entity_ids=["T:9"], workers=4,
             run_label="r1")
    assert len({_linked(store, n) for n in ("N1", "N2", "N3", "N4")}) == 1
    assert _linked(store, "N1") != "T:9"
