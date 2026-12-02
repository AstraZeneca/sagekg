"""Manual merges: a person names entities that are one, the guard checks them, and they merge
through `merge_entity`, recorded and undoable like every harmonize merge."""

from __future__ import annotations

from ekg.core import AliasEntry
from ekg.harmonize import ManualMerge, apply_manual_merges, plan_manual_merges, read_merge_file
from ekg.store import SqliteStore

from test_harmonize import _ent, _note


def _tables(store):
    q = lambda sql: sorted(tuple(r) for r in store._conn.execute(sql))
    return (q("SELECT entity_id, type, canonical_name, aliases, resolver_provenance FROM entities"),
            q("SELECT node_id, ref_index, entity_id FROM node_entity_refs"),
            q("SELECT entity_type, normalized_surface, entity_id, provenance FROM aliases"))


def _companies(store):
    """"J&J" and "Johnson & Johnson": one company that blocking never pairs."""
    for eid, name, alias in (("C1", "Johnson & Johnson", "johnson johnson"), ("C2", "J&J", "j j")):
        _ent(store, eid, name, typ="company", aliases=[alias], prov="alias-db")
        store.upsert_alias(AliasEntry(entity_type="company", normalized_surface=alias, entity_id=eid,
                                      provenance="alias-db"))
    _note(store, "N1", "Johnson & Johnson", "C1", typ="company")
    _note(store, "N2", "J&J", "C2", typ="company")
    _note(store, "N3", "J&J", "C2", typ="company", doc="d2")


def _req(keep, merge, reason="same company", **kw):
    return ManualMerge(keep_id=keep, merge_id=merge, reason=reason, **kw)


def _tsv(tmp_path, *rows, header="keep\tmerge\treason\toverride_veto"):
    p = tmp_path / "merges.tsv"
    p.write_text("\n".join([header, *("\t".join(r) for r in rows)]) + "\n", encoding="utf-8")
    return str(p)


def test_a_dry_run_reports_the_merge_and_changes_nothing(store):
    _companies(store)
    before = _tables(store)
    rep = plan_manual_merges(store, [_req("C1", "C2")])
    (plan,) = rep.plans
    assert plan.refusal is None and plan.merges
    assert (plan.keep_name, plan.merge_name, plan.keep_type) == ("Johnson & Johnson", "J&J", "company")
    assert plan.mentions == 2
    assert plan.added_aliases == ["j j", "J&J"]
    assert rep.merged == 1 and rep.survivors == ["C1"]
    assert _tables(store) == before
    assert not store._conn.execute("SELECT 1 FROM entity_merges").fetchone()


def test_a_dry_run_lists_the_pages_a_merge_would_remove(store):
    from ekg.core import EntityRef, Node, Tier
    _companies(store)
    store.add_nodes([Node(node_id="page_C2", tier=Tier.DERIVED, type="page", title="J&J", body="x",
                          entity_refs=[EntityRef(surface="J&J", entity_type="company", entity_id="C2")])])
    (plan,) = plan_manual_merges(store, [_req("C1", "C2")]).plans
    assert plan.removed_pages == ["page_C2"] and plan.mentions == 2
    assert store.get_node("page_C2") is not None
    apply_manual_merges(store, plan_manual_merges(store, [_req("C1", "C2")]))
    assert store.get_node("page_C2") is None


def test_apply_merges_and_records_a_manual_merge(store):
    _companies(store)
    rep = plan_manual_merges(store, [_req("C1", "C2")])
    assert apply_manual_merges(store, rep, run_label="m1") == 1
    assert store.get_entity("C2") is None
    survivor = store.get_entity("C1")
    assert "J&J" in survivor.aliases
    assert len(store.get_nodes_for_entity("C1")) == 3
    assert store.lookup_alias("company", "j j") == ["C1"]
    row = store._conn.execute("SELECT loser_id, survivor_id, provenance, cluster_key, run_label "
                              "FROM entity_merges").fetchone()
    assert tuple(row) == ("C2", "C1", "harmonize:manual:same company", None, "m1")
    assert survivor.resolver_provenance == "alias-db | harmonize:manual:same company #m1"
    assert store.unrecorded_merges() == 0, "a manual merge is recorded, so a rebuild can undo it"


def test_undo_restores_both_entities(store):
    _companies(store)
    before = _tables(store)
    apply_manual_merges(store, plan_manual_merges(store, [_req("C1", "C2")]))
    assert store.undo_merges() == 1
    assert _tables(store) == before


def test_a_row_naming_a_missing_id_is_refused_and_says_where_it_went(store):
    _companies(store)
    _ent(store, "C3", "Johnson and Johnson", typ="company")
    apply_manual_merges(store, plan_manual_merges(store, [_req("C1", "C3")]))
    rep = plan_manual_merges(store, [_req("C1", "NOPE"), _req("C2", "C3"), _req("C3", "C2")])
    refusals = [p.refusal for p in rep.plans]
    assert refusals[0] == "merge NOPE does not exist"
    assert refusals[1] == "merge C3 was already merged into C1"
    assert refusals[2].startswith("keep C3 was already merged into C1")
    assert rep.refused == 3 and rep.merged == 0


def test_a_merge_already_applied_is_not_a_refusal(store):
    _companies(store)
    apply_manual_merges(store, plan_manual_merges(store, [_req("C1", "C2")]))
    rep = plan_manual_merges(store, [_req("C1", "C2")])
    assert rep.already_merged == 1 and rep.refused == 0 and rep.merged == 0
    assert apply_manual_merges(store, rep) == 0


def test_the_same_id_or_different_types_are_refused(store):
    _companies(store)
    _ent(store, "D1", "J&J", typ="drug")
    rep = plan_manual_merges(store, [_req("C1", "C1"), _req("C1", "D1")])
    assert rep.plans[0].refusal == "keep and merge are the same id"
    assert rep.plans[1].refusal == "the types differ (drug vs company)"
    assert store.get_entity("D1") is not None


def test_a_row_without_a_reason_is_refused(store):
    _companies(store)
    rep = plan_manual_merges(store, [_req("C1", "C2", reason="")])
    assert rep.plans[0].refusal == "no reason given"


def test_a_guard_veto_refuses_the_row(store):
    _ent(store, "B1", "HER2+ widget", typ="biomarker")
    _ent(store, "B2", "HER2- widget", typ="biomarker")
    rep = plan_manual_merges(store, [_req("B1", "B2")])
    assert rep.plans[0].veto == "sign-flip"
    assert "guard vetoes it (sign-flip)" in rep.plans[0].refusal
    assert apply_manual_merges(store, rep) == 0 and store.get_entity("B2") is not None


def test_the_profile_guard_pairs_reach_the_manual_merge(store):
    _ent(store, "T1", "widget resistant disease", typ="indication")
    _ent(store, "T2", "widget sensitive disease", typ="indication")
    assert plan_manual_merges(store, [_req("T1", "T2")]).plans[0].refusal is None
    rep = plan_manual_merges(store, [_req("T1", "T2")], guard_token_pairs=(("resistant", "sensitive"),))
    assert rep.plans[0].veto == "profile-guard-token" and rep.plans[0].refusal


def test_override_veto_merges_and_records_the_veto(store):
    _ent(store, "B1", "HER2+ widget", typ="biomarker")
    _ent(store, "B2", "HER2- widget", typ="biomarker")
    rep = plan_manual_merges(store, [_req("B1", "B2", reason="a typo in one source", override_veto=True)])
    assert rep.plans[0].veto == "sign-flip" and rep.plans[0].merges
    assert apply_manual_merges(store, rep) == 1
    (prov,) = store._conn.execute("SELECT provenance FROM entity_merges").fetchone()
    assert prov == "harmonize:manual:override-veto=sign-flip:a typo in one source"


def test_a_bar_in_the_reason_does_not_split_the_provenance(store):
    _companies(store)
    apply_manual_merges(store, plan_manual_merges(store, [_req("C1", "C2", reason="J&J | JNJ")]))
    assert store.unrecorded_merges() == 0


def test_rows_of_one_file_may_not_chain(store):
    _companies(store)
    _ent(store, "C3", "Johnson and Johnson", typ="company")
    _ent(store, "C4", "JNJ", typ="company")
    rep = plan_manual_merges(store, [
        _req("C1", "C2"),
        _req("C1", "C3"),       # a second merge into the same keep is fine
        _req("C4", "C2"),       # C2 is merged away by the first row
        _req("C2", "C4"),       # ...so it cannot be kept either
        _req("C4", "C1"),       # C1 is kept by the first row
    ])
    assert [p.merges for p in rep.plans] == [True, True, False, False, False]
    assert rep.survivors == ["C1"]


def test_the_merge_file_reads_several_ids_and_the_override(tmp_path):
    path = _tsv(tmp_path, ("C1", "C2, C3", "same company", ""), ("B1", "B2", "typo", "yes"),
                ("B1", "B3", "typo", "maybe"))
    reqs = read_merge_file(path)
    assert [(r.line, r.keep_id, r.merge_id, r.override_veto) for r in reqs] == [
        (2, "C1", "C2", False), (2, "C1", "C3", False), (3, "B1", "B2", True), (4, "B1", "B3", False)]
    assert reqs[3].error == "override_veto is 'maybe', not 'yes' or blank"


def test_a_merge_file_without_its_columns_is_rejected(tmp_path):
    import pytest
    path = _tsv(tmp_path, ("C1", "C2"), header="keep\tmerge")
    with pytest.raises(ValueError, match="missing column"):
        read_merge_file(path)


def _cli_project(tmp_path):
    from ekg.orchestrate import Project
    src = tmp_path / "src"
    src.mkdir()
    project = Project(name="t", sources_dir=src, data_dir=tmp_path / "data", profile_name="pharma")
    s = project.open_store()
    _companies(s)
    s.close()
    return project, ["--project", "t", "--sources", str(src), "--data", str(project.data_dir),
                     "--profile", "pharma"]


def test_the_cli_dry_run_then_apply(tmp_path, capsys):
    from ekg import cli
    project, flags = _cli_project(tmp_path)
    path = _tsv(tmp_path, ("C1", "C2", "same company", ""), ("C1", "C1", "oops", ""))
    assert cli.main(["harmonize", *flags, "--merge-file", path]) == 1     # one row refused
    out = capsys.readouterr().out
    assert "merge 'J&J' (C2) -> keep 'Johnson & Johnson' (C1)" in out and "2 mention(s) move" in out
    assert "REFUSED C1 -> C1: keep and merge are the same id" in out and "dry run" in out
    s = SqliteStore(project.store_path)
    assert s.get_entity("C2") is not None
    s.close()
    ids = tmp_path / "survivors.txt"
    assert cli.main(["harmonize", *flags, "--merge-file", path, "--apply",
                     "--survivors-out", str(ids)]) == 1
    out = capsys.readouterr().out
    assert "merged 1" in out and "--entity-ids @" in out
    assert ids.read_text() == "C1\n"
    s = SqliteStore(project.store_path)
    assert s.get_entity("C2") is None
    s.close()


def test_the_cli_takes_one_merge_inline(tmp_path, capsys):
    from ekg import cli
    project, flags = _cli_project(tmp_path)
    assert cli.main(["harmonize", *flags, "--merge", "C1=C2", "--reason", "same company", "--apply"]) == 0
    assert "surviving entities: C1" in capsys.readouterr().out
    s = SqliteStore(project.store_path)
    prov = s._conn.execute("SELECT provenance FROM entity_merges").fetchone()[0]
    s.close()
    assert prov == "harmonize:manual:same company"
    assert cli.main(["harmonize", *flags, "--merge", "C1=C2"]) == 2       # no --reason



def test_the_stage_merges_by_default_and_dry_run_proposes_only(tmp_path, monkeypatch):
    """`sagekg harmonize` applies as `run` does; `--dry-run` and `--no-llm` merge nothing."""
    from ekg import cli
    _, flags = _cli_project(tmp_path)
    seen = []

    class _Report:
        def coverage(self): return "ok"
        def model_dump_json(self, **kw): return "{}"

    monkeypatch.setattr(cli, "run_harmonize", lambda project, **kw: seen.append(kw["apply"]) or _Report())
    monkeypatch.setattr("ekg.harmonize.HarmonizeLLM", lambda **kw: object())
    for extra, expected in (([], True), (["--dry-run"], False), (["--no-llm"], False)):
        seen.clear()
        assert cli.main(["harmonize", *flags, *extra]) == 0
        assert seen == [expected], extra


def test_apply_alone_is_refused_now_that_the_stage_merges(tmp_path):
    from ekg import cli
    _, flags = _cli_project(tmp_path)
    assert cli.main(["harmonize", *flags, "--apply"]) != 0
