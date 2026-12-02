"""`--entity-ids`: claims and generate process exactly the named entities, fresh or not and parked
or not; everything else is left as it is."""

from __future__ import annotations

from datetime import date

import pytest

from ekg import cli
from ekg.claims import ClaimsReport
from ekg.core import DocFormat, Entity, EntityRef, Node, ResolutionMethod, Source, SourceLocus, Tier
from ekg.core.enums import JournalStatus
from ekg.orchestrate.drivers import run_claims, run_generate


def _two(store):
    for eid, doc, body in (("e1", "A", "TRIAL-1 OS HR 0.58."), ("e2", "B", "TRIAL-2 enrolled 300.")):
        store.upsert_entity(Entity(entity_id=eid, type="trial", canonical_name=eid))
        store.add_source(Source(doc_id=doc, filename=doc, rel_path=doc, content_hash=doc,
                                format=DocFormat.PDF, doc_date=date(2024, 1, 1)))
        store.add_nodes([Node(node_id=f"{doc}:n0", tier=Tier.PRIMARY, type="trial_result", body=body,
                              entity_refs=[EntityRef(surface=eid, entity_type="trial", entity_id=eid,
                                                     resolution=ResolutionMethod.ALIAS)],
                              source_provenance=SourceLocus(doc_id=doc, page=1))])


def test_claims_rebuilds_a_named_entity_even_when_fresh_and_parked(store, project):
    _two(store)
    assert run_claims(project, store=store, run_label="c0").entities_processed == 2
    assert run_claims(project, store=store, run_label="c1").entities_processed == 0  # fresh
    for _ in range(3):  # parked: failed with llm_error three times
        store.set_journal("e1", "claims", JournalStatus.QUARANTINED, reason="llm_error")
    from ekg.orchestrate.drivers import parked_units
    assert "e1" in parked_units(store, "claims"), "the fixture must really park e1"
    rep = run_claims(project, store=store, run_label="c2", entity_ids=["e1"])
    assert rep.entities_processed == 1


def test_generate_writes_a_named_page_even_when_fresh(store, project):
    _two(store)
    run_claims(project, store=store, run_label="c0")
    assert run_generate(project, store=store, run_label="g0").generated == 2
    assert run_generate(project, store=store, run_label="g1").generated == 0      # all fresh
    rep = run_generate(project, store=store, run_label="g2", entity_ids=["e2"])
    assert rep.generated == 1 and rep.skipped == 0


@pytest.fixture
def project_env(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    monkeypatch.setenv("EKG_PROJECT_T_SOURCES", str(tmp_path / "src"))
    monkeypatch.setenv("EKG_PROJECT_T_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("EKG_PROJECT_T_PROFILE", "pharma")
    return tmp_path


def test_ids_come_as_a_list_or_a_file(project_env, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "run_claims", lambda *a, entity_ids=None, **k: seen.append(entity_ids)
                        or ClaimsReport())
    cli.main(["claims", "--project", "t", "--entity-ids", "e1, e2,e1"])
    ids = project_env / "ids.txt"
    ids.write_text("e3\n\ne4\n")
    cli.main(["claims", "--project", "t", "--entity-ids", f"@{ids}"])
    cli.main(["claims", "--project", "t"])
    assert seen == [["e1", "e2"], ["e3", "e4"], None]


def test_a_named_subset_cannot_be_combined_with_a_rebuild(project_env, capsys):
    assert cli.main(["claims", "--project", "t", "--entity-ids", "e1", "--rebuild"]) == 2
    assert "cannot be combined" in capsys.readouterr().err


def test_a_flag_conflict_is_a_usage_error_in_the_result(project_env, tmp_path):
    import json

    out = tmp_path / "r.json"
    assert cli.main(["claims", "--project", "t", "--entity-ids", "e1", "--rebuild",
                     "--result-json", str(out)]) == 2
    assert json.loads(out.read_text())["outcome"] == "usage_error"
