"""`sagekg purge`: documents leave the KB with the knowledge that rested only on them; knowledge that
other documents also support goes stale. Guards keep a missing corpus from erasing the KB."""

from __future__ import annotations

import json
import os
from datetime import date

import pytest

from ekg import cli
from ekg.claims import ClaimsStage
from ekg.claims.stage import claims_stale_for_entity
from ekg.core import (
    Authority,
    DatePrecision,
    DateRole,
    DateSource,
    DocFormat,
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
from ekg.core.models import SourceLineage
from ekg.decode import artefact
from ekg.generate import PageGenerator
from ekg.lineage import adjudicate as adj
from ekg.purge import apply_purge, plan_named
from ekg.store.sqlite_store import SqliteStore


@pytest.fixture(autouse=True)
def _own_environment(monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())


# --------------------------------------------------------------------------- the command
def _built(project, n=4):
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from _fakes import FakeExtractLLM, write_doc

    from ekg.orchestrate import run_decode, run_ingest

    for i in range(n):
        write_doc(project.sources_dir, f"poster-{i:02d}.md", f"TRIAL-{i} hazard ratio 0.58 body text.")
    run_decode(project, workers=1)
    note = [{"body": "TRIAL-X OS HR 0.58.", "page": 1, "entity_refs": [{"surface": "TRIAL-X", "entity_type": "trial"}]}]
    run_ingest(project, extract_llm=FakeExtractLLM(note))
    os.environ["EKG_PROJECT_T_SOURCES"] = str(project.sources_dir)
    os.environ["EKG_PROJECT_T_DATA"] = str(project.data_dir)
    os.environ["EKG_PROJECT_T_PROFILE"] = "pharma"


def _docs(project):
    s = SqliteStore(project.store_path)
    try:
        return {r[0]: r[1] for r in s._conn.execute("SELECT doc_id, rel_path FROM sources")}
    finally:
        s.close()


def test_a_deleted_document_is_purged_with_everything_it_owned(project):
    _built(project)
    docs = _docs(project)
    gone_id, gone_rel = min(docs.items())
    keep_id = sorted(docs)[1]
    s = SqliteStore(project.store_path)
    s.put_source_lineage(SourceLineage(new_doc_id=keep_id, old_doc_id=gone_id, method="test",
                                       basis="v2 of the same record"))
    text_root = artefact.recorded_text_root(s, project.data_dir)
    s.close()
    assert artefact.doc_path(text_root, gone_id).is_file()
    (project.sources_dir / gone_rel).unlink()
    assert cli.main(["purge", "--project", "t", "--apply"]) == 0
    s = SqliteStore(project.store_path)
    try:
        assert s.get_source(gone_id) is None and s.get_source(keep_id) is not None
        assert not s._conn.execute("SELECT 1 FROM nodes WHERE doc_id=?", (gone_id,)).fetchone()
        assert not s._conn.execute("SELECT 1 FROM journal WHERE doc_id=?", (gone_id,)).fetchone()
        assert s.list_source_lineage() == []
        assert len(s.query(tier=Tier.PRIMARY.value)) == 3
    finally:
        s.close()
    assert not artefact.doc_path(text_root, gone_id).exists()


def test_without_apply_it_lists_and_changes_nothing(project, capsys):
    _built(project)
    rel = min(_docs(project).values())
    (project.sources_dir / rel).unlink()
    assert cli.main(["purge", "--project", "t"]) == 0
    out = capsys.readouterr().out
    assert rel in out and "dry run" in out
    assert len(_docs(project)) == 4


def test_rebind_reports_a_deletion_and_leaves_the_knowledge(project):
    _built(project)
    (project.sources_dir / min(_docs(project).values())).unlink()
    assert cli.main(["rebind", "--project", "t"]) == 0
    assert len(_docs(project)) == 4


def test_a_moved_file_is_not_purged(project, capsys):
    _built(project)
    rel = min(_docs(project).values())
    (project.sources_dir / "moved").mkdir()
    (project.sources_dir / rel).rename(project.sources_dir / "moved" / rel)
    assert cli.main(["purge", "--project", "t", "--apply"]) == 0
    assert "nothing to purge" in capsys.readouterr().out and len(_docs(project)) == 4


def test_an_empty_corpus_folder_purges_nothing(project, capsys):
    _built(project)
    for rel in _docs(project).values():
        (project.sources_dir / rel).unlink()
    assert cli.main(["purge", "--project", "t", "--allow-mass-purge"]) == 4   # a dry run is refused too
    assert "is it mounted" in capsys.readouterr().err and len(_docs(project)) == 4
    assert cli.main(["purge", "--project", "t", "--apply", "--allow-mass-purge"]) == 4
    assert "is it mounted" in capsys.readouterr().err and len(_docs(project)) == 4


def test_losing_most_of_the_corpus_needs_an_explicit_override(project, capsys):
    _built(project)
    rels = sorted(_docs(project).values())
    for rel in rels[:3]:                    # 3 of 4 gone, one still there
        (project.sources_dir / rel).unlink()
    assert cli.main(["purge", "--project", "t", "--apply"]) == 4
    assert "more than half" in capsys.readouterr().err and len(_docs(project)) == 4
    assert cli.main(["purge", "--project", "t", "--apply", "--allow-mass-purge"]) == 0
    assert len(_docs(project)) == 1


def test_named_documents_are_purged_and_a_file_still_present_is_flagged(project, capsys, tmp_path):
    _built(project)
    ids = sorted(_docs(project))
    listing = tmp_path / "ids.txt"
    listing.write_text(f"{ids[0]}\n")
    assert cli.main(["purge", "--project", "t", "--docs", f"@{listing}", "--apply"]) == 0
    assert "still in the corpus folder" in capsys.readouterr().out
    assert sorted(_docs(project)) == ids[1:]


def test_a_document_can_be_named_by_its_path(project):
    _built(project)
    docs = _docs(project)
    doc_id, rel = min(docs.items())
    assert cli.main(["purge", "--project", "t", "--docs", rel, "--apply"]) == 0
    assert doc_id not in _docs(project) and len(_docs(project)) == 3


def test_an_unknown_id_purges_nothing(project, capsys):
    _built(project)
    ids = sorted(_docs(project))
    assert cli.main(["purge", "--project", "t", "--docs", f"{ids[0]},d_nosuch", "--apply"]) == 4
    assert "d_nosuch" in capsys.readouterr().err and len(_docs(project)) == 4


def test_the_result_records_what_was_purged(project, tmp_path):
    _built(project)
    (project.sources_dir / min(_docs(project).values())).unlink()
    out = tmp_path / "result.json"
    assert cli.main(["purge", "--project", "t", "--apply", "--result-json", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["outcome"] == "ok" and res["stages"][0]["stage"] == "purge"
    assert res["stages"][0]["report"]["documents"] == 1


# --------------------------------------------------------------------------- the knowledge
def _vt(d: date) -> TemporalValue:
    return TemporalValue(start=d, precision=DatePrecision.DAY, role=DateRole.UPDATED_AT,
                         source=DateSource.CONTENT, confidence=Ordinal.HIGH)


def _note(store, nid, doc, body, entity):
    if store.get_source(doc) is None:
        store.add_source(Source(doc_id=doc, filename=f"{doc}.pdf", rel_path=f"{doc}.pdf",
                                content_hash=doc, format=DocFormat.PDF, doc_date=date(2024, 1, 1),
                                valid_time=_vt(date(2024, 1, 1)), authority=Authority.HIGH))
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", body=body,
                          entity_refs=[EntityRef(surface=entity.upper(), entity_type="trial",
                                                 entity_id=entity, resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id=doc, page=1))])


@pytest.fixture
def built(store, oncology, monkeypatch):
    """e1 rests on document A alone; e2 on A and B. Both have claims and a page."""
    monkeypatch.setattr(adj, "adjudicate", lambda *a, **k: (adj.DISTINCT, ""))  # no model calls
    for e in ("e1", "e2"):
        store.upsert_entity(Entity(entity_id=e, type="trial", canonical_name=e.upper()))
    _note(store, "A:n0", "A", "E1 OS HR 0.58.", "e1")
    _note(store, "A:n1", "A", "E2 OS HR 0.70.", "e2")
    _note(store, "B:n0", "B", "E2 enrolled 300 patients.", "e2")
    ClaimsStage(store, oncology).run(["e1", "e2"])
    PageGenerator(store, oncology).generate(["e1", "e2"])
    return store


def _claims(store, entity_id):
    return store.get_nodes_for_entity(entity_id, tier=Tier.DERIVED.value, type="claim")


def test_knowledge_resting_only_on_the_purged_document_goes_with_it(built, tmp_path):
    s = built
    rep = apply_purge(s, plan_named(s, ["A"], tmp_path))
    assert rep.emptied == ["e1"] and rep.stale == ["e2"]
    assert _claims(s, "e1") == [] and s.get_node("page_e1") is None
    assert s.get_entity("e1") is not None, "the entity row stays, so a later mention reuses its id"
    assert s.get_claims_input("e1") == set()


def test_knowledge_other_documents_support_goes_stale(built, tmp_path):
    s = built
    apply_purge(s, plan_named(s, ["A"], tmp_path))
    assert _claims(s, "e2") and s.get_node("page_e2") is not None
    assert claims_stale_for_entity(s, "e2"), "the next `claims` rebuilds it from B alone"


def test_an_entity_is_emptied_once_its_last_document_goes(built, tmp_path):
    s = built
    rep = apply_purge(s, plan_named(s, ["B", "A"], tmp_path))
    assert rep.emptied == ["e1", "e2"] and rep.stale == []
    assert _claims(s, "e2") == [] and s.get_node("page_e2") is None


def test_a_failure_leaves_the_document_untouched(built, tmp_path, monkeypatch):
    s = built
    monkeypatch.setattr(s, "set_claims_input", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        apply_purge(s, plan_named(s, ["A"], tmp_path))
    assert s.get_source("A") is not None and s.get_node("A:n0") is not None
    assert _claims(s, "e1") and s.get_node("page_e1") is not None
