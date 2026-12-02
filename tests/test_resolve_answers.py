"""`resolve --answers`: a person's answer file links the mentions it names, once."""

from __future__ import annotations

import pytest

from ekg.cli import main
from ekg.core import Entity, EntityRef, Node, SourceLocus, Tier
from ekg.orchestrate.drivers import run_resolve
from ekg.resolve import AliasResolver, StrategyTree
from ekg.resolve.manual import apply_answers, plan_answers, read_answer_file
from ekg.resolve.models import VocabularyTerm

_HEADER = "entity_type\tsurface\tto_id\tfrom_id\treason\n"


def _note(store, nid, surface, doc, etype="target"):
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", body="x",
                          entity_refs=[EntityRef(surface=surface, entity_type=etype)],
                          source_provenance=SourceLocus(doc_id=doc))])


def _voc():
    return {"target": StrategyTree("hgnc", [
        VocabularyTerm(id="T:wrong", label="Wrong Gene", synonyms=["WIDGETASE"]),
        VocabularyTerm(id="T:right", label="Right Gene"),
        VocabularyTerm(id="T:other", label="Other Gene")])}


@pytest.fixture
def built(project, store):
    _note(store, "N1", "Widgetase", "d1")
    _note(store, "N2", "widgetase", "d2")
    _note(store, "N3", "Other Gene", "d3")
    run_resolve(project, store=store, vocabularies=_voc(), allow_missing_vocab=True, run_label="r0")
    assert store.get_node("N1").entity_refs[0].entity_id == "T:wrong"
    return store


def _file(tmp_path, *rows):
    f = tmp_path / "fix.tsv"
    f.write_text(_HEADER + "".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    return str(f)


def _plan(store, path, voc=None):
    voc = voc or _voc()
    return plan_answers(store, read_answer_file(path), entity_types={"target", "organization"},
                        vocabulary=voc.get)


def _linked(store, nid):
    return store.get_node(nid).entity_refs[0].entity_id


def test_a_wrong_link_moves_to_a_vocabulary_term_and_later_mentions_follow(built, tmp_path, project):
    rep = _plan(built, _file(tmp_path, ("target", "Widgetase", "T:right", "T:wrong", "is the right one")))
    p = rep.plans[0]
    assert p.applies and len(p.refs) == 2 and p.documents == 2 and p.creates
    assert _linked(built, "N1") == "T:wrong"                       # the plan changed nothing
    assert apply_answers(built, rep) == 1
    assert _linked(built, "N1") == _linked(built, "N2") == "T:right"
    assert built.get_entity("T:right").canonical_name == "Right Gene"
    assert AliasResolver(built).candidates("target", "WIDGETASE") == ["T:right"]
    ref = built.get_node("N1").entity_refs[0]
    assert ref.resolver_provenance == "resolve:manual:is the right one"
    _note(built, "N4", "WidgetAse", "d4")                          # a new document, later run
    run_resolve(project, store=built, vocabularies=_voc(), allow_missing_vocab=True, run_label="r1")
    assert _linked(built, "N4") == "T:right"


def test_new_gives_the_surface_its_own_entity(built, tmp_path):
    rep = _plan(built, _file(tmp_path, ("target", "Widgetase", "new", "T:wrong", "not the gene")))
    apply_answers(built, rep)
    assert _linked(built, "N1") == "e_target_widgetase"
    assert built.get_entity("e_target_widgetase").canonical_name == "Widgetase"


def test_unlinked_mentions_are_linked(project, store, tmp_path):
    _note(store, "N1", "Gizmo Institute", "d1", etype="organization")      # never resolved
    store.upsert_entity(Entity(entity_id="org:1", type="organization",
                               canonical_name="Gizmo Institute", aliases=[]))
    rep = _plan(store, _file(tmp_path, ("organization", "gizmo institute", "org:1", "NA", "left unlinked")))
    assert rep.plans[0].applies and len(rep.plans[0].refs) == 1
    apply_answers(store, rep)
    assert _linked(store, "N1") == "org:1"


@pytest.mark.parametrize("row,why", [
    (("target", "Widgetase", "T:nope", "T:wrong", "r"), "neither an entity"),
    (("target", "Widgetase", "T:right", "T:gone", "r"), "not an entity"),
    (("target", "Widgetase", "T:right", "T:wrong", ""), "no reason"),
    (("virus", "Widgetase", "T:right", "T:wrong", "r"), "not an entity type"),
    (("target", "Widgetase", "T:wrong", "T:wrong", "r"), "same id"),
    (("organization", "Widgetase", "T:right", "T:wrong", "r"), "is a target"),
])
def test_refusals(built, tmp_path, row, why):
    rep = _plan(built, _file(tmp_path, row))
    assert why in rep.plans[0].refusal and rep.refused == 1


def test_two_rows_that_disagree_refuse_the_later(built, tmp_path):
    rep = _plan(built, _file(tmp_path, ("target", "Widgetase", "T:right", "T:wrong", "a"),
                             ("target", "WIDGETASE", "T:other", "T:wrong", "b")))
    assert rep.plans[0].applies and "line 2" in rep.plans[1].refusal


def test_a_merged_id_is_refused_with_its_survivor(built, tmp_path):
    built.merge_entity("T:other", "T:wrong")
    rep = _plan(built, _file(tmp_path, ("target", "Widgetase", "T:other", "T:wrong", "r")))
    assert "merged into T:wrong" in rep.plans[0].refusal


def test_signs_keep_entities_apart(built, tmp_path):
    rep = _plan(built, _file(tmp_path, ("target", "Widgetase+", "T:right", "T:wrong", "r")))
    assert rep.plans[0].applies and rep.plans[0].refs == []           # "Widgetase+" is another key


def test_a_missing_column_is_refused(tmp_path):
    f = tmp_path / "bad.tsv"
    f.write_text("surface\tto_id\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing column"):
        read_answer_file(str(f))


def test_the_command_previews_then_applies_and_sweeps(built, tmp_path, project, monkeypatch, capsys):
    """The CLI end to end on a file store: the dry run changes nothing; --apply links, and the
    entity left with no notes is removed."""
    from ekg.orchestrate import drivers
    monkeypatch.setattr(drivers, "_default_vocabularies", lambda _p: _voc())
    s = project.open_store()
    for nid, doc in (("N1", "d1"), ("N2", "d2")):
        _note(s, nid, "Widgetase", doc)
    run_resolve(project, store=s, vocabularies=_voc(), allow_missing_vocab=True, run_label="r0")
    s.close()
    path = _file(tmp_path, ("target", "Widgetase", "T:right", "T:wrong", "fix"),
                 ("target", "Widgetase", "T:nope", "T:wrong", "typo"))
    args = ["resolve", "--project", str(project.name), "--answers", path]
    monkeypatch.setattr("ekg.cli.Project.load", staticmethod(lambda _n: project))
    assert main(args) == 1                                              # one row refused
    out = capsys.readouterr().out
    assert "REFUSED" in out and "dry run: nothing changed" in out
    s = project.open_store()
    assert _linked(s, "N1") == "T:wrong"
    s.close()
    out_ids = tmp_path / "ids.txt"
    assert main([*args, "--apply", "--entities-out", str(out_ids)]) == 1
    s = project.open_store()
    try:
        assert _linked(s, "N1") == "T:right" and s.get_entity("T:wrong") is None
    finally:
        s.close()
    assert set(out_ids.read_text().split()) == {"T:right", "T:wrong"}
