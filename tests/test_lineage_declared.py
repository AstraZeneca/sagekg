"""Declared replacement: a producer states that one document replaces another (`_lineage.jsonl`).

Covers the manifest (`ekg/lineage/manifest.py`) and how `resolve_lineage` reconciles the store with
it. Made-up documents only: a monthly Drug X update whose issues replace one another.
"""

import json
import logging
from datetime import date, datetime, timezone

import pytest

from ekg.claims import ClaimsStage
from ekg.core import (
    DatePrecision, DateRole, DateSource, DocFormat, Entity, EntityRef, Node, Ordinal, ResolutionMethod,
    Source, SourceLineage, SourceLocus, SourceRebind, TemporalValue, Tier,
)
from ekg.lineage import adjudicate as adj
from ekg.lineage import resolve_lineage
from ekg.lineage.manifest import MANIFEST_NAME, load_declared, manifest_path

_AT = "2026-02-01T09:00:00+00:00"


def _line(new: str, old: str, at: str = _AT) -> str:
    return json.dumps({"rel_path": new, "supersedes": old, "declared_at": at}) + "\n"


def test_no_manifest_declares_nothing(tmp_path):
    assert load_declared(tmp_path) == []


def test_the_manifest_sits_in_the_corpus_folder(tmp_path):
    assert manifest_path(tmp_path) == tmp_path / MANIFEST_NAME


def test_each_line_is_one_declared_pair(tmp_path):
    (tmp_path / MANIFEST_NAME).write_text(
        _line("drug-x/2026-02.pptx", "drug-x/2026-01.pptx")
        + _line("drug-x/2026-03.pptx", "drug-x/2026-02.pptx", "2026-03-01"),
        encoding="utf-8")
    pairs = load_declared(tmp_path)
    assert [(p.new_rel_path, p.old_rel_path) for p in pairs] == [
        ("drug-x/2026-02.pptx", "drug-x/2026-01.pptx"), ("drug-x/2026-03.pptx", "drug-x/2026-02.pptx")]
    assert pairs[0].declared_at == datetime(2026, 2, 1, 9, tzinfo=timezone.utc)
    # a date with no time or zone is read as midnight UTC
    assert pairs[1].declared_at == datetime(2026, 3, 1, tzinfo=timezone.utc)


def test_bad_lines_are_skipped_and_counted_in_one_warning(tmp_path, caplog):
    (tmp_path / MANIFEST_NAME).write_text(
        "not json\n"
        + json.dumps(["a list"]) + "\n"
        + json.dumps({"rel_path": "b.txt", "declared_at": _AT}) + "\n"     # no supersedes
        + json.dumps({"rel_path": "b.txt", "supersedes": "a.txt"}) + "\n"  # no declared_at
        + _line("b.txt", "a.txt", "yesterday")                              # unreadable date
        + _line("a.txt", "a.txt")                                           # replaces itself
        + "\n"
        + _line("b.txt", "a.txt"),
        encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="ekg.lineage.manifest"):
        pairs = load_declared(tmp_path)
    assert [(p.new_rel_path, p.old_rel_path) for p in pairs] == [("b.txt", "a.txt")]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "6 line(s)" in warnings[0].getMessage()


def test_a_repeated_or_reversed_pair_keeps_the_first_line(tmp_path, caplog):
    (tmp_path / MANIFEST_NAME).write_text(
        _line("b.txt", "a.txt") + _line("b.txt", "a.txt", "2026-05-01") + _line("a.txt", "b.txt"),
        encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="ekg.lineage.manifest"):
        pairs = load_declared(tmp_path)
    assert [(p.new_rel_path, p.old_rel_path, p.declared_at.month) for p in pairs] == [("b.txt", "a.txt", 2)]
    assert "2 line(s)" in caplog.text


def test_a_line_that_is_not_utf8_is_skipped_and_counted(tmp_path, caplog):
    (tmp_path / MANIFEST_NAME).write_bytes(_line("b.txt", "a.txt").encode() + b'{"rel_path": "\xff"}\n'
                                           + _line("c.txt", "b.txt").encode())
    with caplog.at_level(logging.WARNING, logger="ekg.lineage.manifest"):
        pairs = load_declared(tmp_path)
    assert [(p.new_rel_path, p.old_rel_path) for p in pairs] == [("b.txt", "a.txt"), ("c.txt", "b.txt")]
    assert "1 line(s)" in caplog.text


def _unreadable(tmp_path, monkeypatch):
    """A manifest that is there but whose read fails."""
    from pathlib import Path
    (tmp_path / MANIFEST_NAME).write_text(_line("b.txt", "a.txt"), encoding="utf-8")

    def denied(self):
        raise PermissionError("permission denied")
    monkeypatch.setattr(Path, "read_bytes", denied)


def test_a_manifest_that_cannot_be_read_is_an_error_not_an_empty_manifest(tmp_path, monkeypatch):
    _unreadable(tmp_path, monkeypatch)
    with pytest.raises(OSError):
        load_declared(tmp_path)


def test_a_declared_at_utc_cannot_hold_skips_the_line(tmp_path, caplog):
    (tmp_path / MANIFEST_NAME).write_text(_line("b.txt", "a.txt", "0001-01-01T00:00:00+01:00")
                                          + _line("c.txt", "b.txt"), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="ekg.lineage.manifest"):
        pairs = load_declared(tmp_path)
    assert [(p.new_rel_path, p.old_rel_path) for p in pairs] == [("c.txt", "b.txt")]
    assert "1 line(s)" in caplog.text


def test_declared_at_is_kept_in_utc(tmp_path):
    (tmp_path / MANIFEST_NAME).write_text(_line("b.txt", "a.txt", "2026-02-01T11:00:00+02:00"), encoding="utf-8")
    at = load_declared(tmp_path)[0].declared_at
    assert at == datetime(2026, 2, 1, 9, tzinfo=timezone.utc) and at.utcoffset().total_seconds() == 0


# --------------------------------------------------------------------------- reconcile (resolve_lineage)
_DOSE = "Drug X is given at {} milligrams once daily to the experimental cohort of VOL-301."


def _src(store, doc_id: str, d: date, *, role: DateRole = DateRole.UPDATED_AT, rel: str | None = None):
    store.add_source(Source(doc_id=doc_id, filename=f"{doc_id}.pptx", rel_path=rel or f"{doc_id}.pptx",
                            content_hash=doc_id, format=DocFormat.PPTX, doc_date=d,
                            valid_time=TemporalValue(start=d, precision=DatePrecision.DAY, role=role,
                                                     source=DateSource.CONTENT, confidence=Ordinal.HIGH)))


def _note(store, nid: str, doc: str, body: str):
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", title=body[:40], body=body,
                          entity_refs=[EntityRef(surface="Drug X", entity_type="asset", entity_id="e1",
                                                 resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id=doc, page=1))])


def _issues(store, *, role: DateRole = DateRole.UPDATED_AT, old_notes: bool = True, new_notes: bool = True):
    """Two monthly issues, `jan` and `feb`, worded alike: the detectors would propose the pair."""
    store.upsert_entity(Entity(entity_id="e1", type="asset", canonical_name="Drug X"))
    _src(store, "jan", date(2026, 1, 5), role=role)
    _src(store, "feb", date(2026, 2, 5), role=role)
    if old_notes:
        _note(store, "N1", "jan", _DOSE.format(200))
    if new_notes:
        _note(store, "N2", "feb", _DOSE.format(300))


def _declare(tmp_path, *pairs):
    (tmp_path / MANIFEST_NAME).write_text("".join(_line(n, o) for n, o in pairs), encoding="utf-8")


def _no_adjudicator(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a declared pair must never reach the adjudicator")
    monkeypatch.setattr(adj, "adjudicate", boom)


def _rows(store):
    return [(l.new_doc_id, l.old_doc_id, l.relation, l.method) for l in store.list_source_lineage()]


def test_a_declared_pair_is_stored_without_asking_the_adjudicator(store, tmp_path, monkeypatch):
    _issues(store)
    _declare(tmp_path, ("feb.pptx", "jan.pptx"))
    _no_adjudicator(monkeypatch)
    resolve_lineage(store, use_llm=True, sources_dir=tmp_path)
    assert _rows(store) == [("feb", "jan", "revises", "declared")]
    row = store.list_source_lineage()[0]
    assert row.decided_at == datetime(2026, 2, 1, 9, tzinfo=timezone.utc)
    assert "feb.pptx" in row.basis and "jan.pptx" in row.basis


def test_without_a_sources_dir_nothing_is_declared(store, monkeypatch):
    _issues(store)
    monkeypatch.setattr(adj, "adjudicate", lambda *a, **k: (adj.DISTINCT, "two issues"))
    assert resolve_lineage(store, use_llm=True) == []


def test_the_event_veto_keeps_a_declared_pair(store, tmp_path):
    """Two issues dated at two events would be vetoed and a stored relation between them removed;
    a declared one stays."""
    _issues(store, role=DateRole.PRESENTED_AT)
    _declare(tmp_path, ("feb.pptx", "jan.pptx"))
    events = frozenset({DateRole.PRESENTED_AT.value})
    resolve_lineage(store, use_llm=False, sources_dir=tmp_path, event_roles=events)
    resolve_lineage(store, use_llm=False, sources_dir=tmp_path, event_roles=events)
    assert _rows(store) == [("feb", "jan", "revises", "declared")]


@pytest.mark.parametrize("llm_pair", [("feb", "jan"), ("jan", "feb")])
def test_a_declared_pair_replaces_the_models_row_either_way_round(store, tmp_path, monkeypatch, llm_pair):
    _issues(store)
    store.put_source_lineage(SourceLineage(new_doc_id=llm_pair[0], old_doc_id=llm_pair[1],
                                           method="llm_adjudicated", basis="one record at two versions"))
    _declare(tmp_path, ("feb.pptx", "jan.pptx"))
    _no_adjudicator(monkeypatch)
    resolve_lineage(store, use_llm=True, sources_dir=tmp_path)
    assert _rows(store) == [("feb", "jan", "revises", "declared")]


def test_a_pair_waits_until_the_new_document_has_notes(store, tmp_path, caplog):
    """A failed or pending ingest of the new issue never retires the old issue's facts."""
    _issues(store, new_notes=False)
    _declare(tmp_path, ("feb.pptx", "jan.pptx"), ("mar.pptx", "feb.pptx"))
    with caplog.at_level(logging.WARNING, logger="ekg.lineage.resolve"):
        resolve_lineage(store, use_llm=False, sources_dir=tmp_path)
    assert _rows(store) == []
    assert "feb.pptx" in caplog.text and "mar.pptx" in caplog.text
    _note(store, "N2", "feb", _DOSE.format(300))
    resolve_lineage(store, use_llm=False, sources_dir=tmp_path)
    assert _rows(store) == [("feb", "jan", "revises", "declared")]


def test_a_removed_line_removes_the_declared_row_only(store, tmp_path, monkeypatch):
    _issues(store)
    _src(store, "other", date(2025, 3, 1))
    _note(store, "N3", "other", "An unrelated quarterly revenue segment report.")
    store.put_source_lineage(SourceLineage(new_doc_id="other", old_doc_id="jan", method="llm_adjudicated"))
    _declare(tmp_path, ("feb.pptx", "jan.pptx"))
    resolve_lineage(store, use_llm=False, sources_dir=tmp_path)
    assert ("feb", "jan", "revises", "declared") in _rows(store)
    _declare(tmp_path)
    monkeypatch.setattr(adj, "adjudicate", lambda *a, **k: (adj.DISTINCT, "two issues"))
    resolve_lineage(store, use_llm=True, sources_dir=tmp_path)
    assert _rows(store) == [("other", "jan", "revises", "llm_adjudicated")]


def test_a_rebound_path_is_followed(store, tmp_path):
    """The manifest names the path the issue had; a done rebind moved it."""
    store.upsert_entity(Entity(entity_id="e1", type="asset", canonical_name="Drug X"))
    _src(store, "jan2", date(2026, 1, 5), rel="archive/jan.pptx")
    _src(store, "feb", date(2026, 2, 5))
    _note(store, "N1", "jan2", _DOSE.format(200))
    _note(store, "N2", "feb", _DOSE.format(300))
    store.record_rebind(SourceRebind(new_doc_id="jan2", old_doc_id="jan", old_rel_path="jan.pptx",
                                     new_rel_path="archive/jan.pptx", status="done"))
    _declare(tmp_path, ("feb.pptx", "jan.pptx"))
    resolve_lineage(store, use_llm=False, sources_dir=tmp_path)
    assert _rows(store) == [("feb", "jan2", "revises", "declared")]


def test_a_cycle_of_declared_pairs_stores_none_of_them(store, tmp_path, caplog):
    _issues(store)
    _src(store, "mar", date(2026, 3, 5))
    _note(store, "N3", "mar", _DOSE.format(400))
    _note(store, "N1b", "jan", _DOSE.format(250))
    _declare(tmp_path, ("feb.pptx", "jan.pptx"), ("mar.pptx", "feb.pptx"), ("jan.pptx", "mar.pptx"))
    with caplog.at_level(logging.WARNING, logger="ekg.lineage.resolve"):
        resolve_lineage(store, use_llm=False, sources_dir=tmp_path)
    assert [r for r in _rows(store) if r[3] == "declared"] == []
    assert "3 declared pair(s) form a cycle" in caplog.text and "mar.pptx replaces feb.pptx" in caplog.text


def test_a_refused_cycle_never_reaches_the_adjudicator(store, tmp_path, monkeypatch):
    _issues(store)
    _src(store, "mar", date(2026, 3, 5))
    _note(store, "N3", "mar", _DOSE.format(400))
    _declare(tmp_path, ("feb.pptx", "jan.pptx"), ("mar.pptx", "feb.pptx"), ("jan.pptx", "mar.pptx"))
    _no_adjudicator(monkeypatch)
    resolve_lineage(store, use_llm=True, sources_dir=tmp_path)
    assert _rows(store) == []


def test_an_unreadable_manifest_keeps_the_stored_declared_rows(store, tmp_path, monkeypatch, caplog):
    """The rows stay, still declared: no guard drops them and the adjudicator is not asked."""
    _issues(store, role=DateRole.PRESENTED_AT)
    _declare(tmp_path, ("feb.pptx", "jan.pptx"))
    resolve_lineage(store, use_llm=False, sources_dir=tmp_path)
    from pathlib import Path

    def denied(self):
        raise PermissionError("permission denied")
    monkeypatch.setattr(Path, "read_bytes", denied)
    _no_adjudicator(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="ekg.lineage.resolve"):
        resolve_lineage(store, use_llm=True, sources_dir=tmp_path,
                        event_roles=frozenset({DateRole.PRESENTED_AT.value}))
    assert _rows(store) == [("feb", "jan", "revises", "declared")]
    assert "cannot be read" in caplog.text and "kept" in caplog.text


def test_a_pair_a_rebind_made_one_document_is_not_stored(store, tmp_path, caplog):
    """jan.pptx moved to feb.pptx: the line now names one document twice."""
    store.upsert_entity(Entity(entity_id="e1", type="asset", canonical_name="Drug X"))
    _src(store, "feb", date(2026, 2, 5))
    _note(store, "N2", "feb", _DOSE.format(300))
    store.record_rebind(SourceRebind(new_doc_id="feb", old_doc_id="jan", old_rel_path="jan.pptx",
                                     new_rel_path="feb.pptx", status="done"))
    _declare(tmp_path, ("feb.pptx", "jan.pptx"))
    with caplog.at_level(logging.WARNING, logger="ekg.lineage.resolve"):
        resolve_lineage(store, use_llm=False, sources_dir=tmp_path)
    assert _rows(store) == []
    assert "both paths are the one document feb" in caplog.text


def test_a_new_document_dated_before_the_old_one_is_kept_with_a_warning(store, tmp_path, caplog):
    _issues(store)
    _declare(tmp_path, ("jan.pptx", "feb.pptx"))
    with caplog.at_level(logging.WARNING, logger="ekg.lineage.resolve"):
        resolve_lineage(store, use_llm=False, sources_dir=tmp_path)
    assert _rows(store) == [("jan", "feb", "revises", "declared")]
    assert "dated earlier" in caplog.text


def test_the_declared_rows_come_back_after_a_claims_reset(store, tmp_path):
    _issues(store)
    _declare(tmp_path, ("feb.pptx", "jan.pptx"))
    resolve_lineage(store, use_llm=False, sources_dir=tmp_path)
    store.reset_claims()
    assert _rows(store) == []
    resolve_lineage(store, use_llm=False, sources_dir=tmp_path)
    assert _rows(store) == [("feb", "jan", "revises", "declared")]


def test_the_claims_stage_reads_the_manifest_of_its_corpus(store, oncology, tmp_path, monkeypatch):
    seen = {}

    def fake(*a, **k):
        seen.update(k)
        return []
    monkeypatch.setattr("ekg.lineage.resolve_lineage", fake)
    ClaimsStage(store, oncology, sources_dir=tmp_path).run([])
    assert seen["sources_dir"] == tmp_path
    ClaimsStage(store, oncology).run([])
    assert seen["sources_dir"] is None


def test_run_claims_passes_the_projects_corpus(project, monkeypatch):
    from ekg.orchestrate import run_claims

    seen = {}

    def fake(*a, **k):
        seen.update(k)
        return []
    monkeypatch.setattr("ekg.lineage.resolve_lineage", fake)
    run_claims(project, entity_ids=[])
    assert seen["sources_dir"] == project.sources_dir


def test_the_card_lineage_prefers_a_declared_row_then_the_newest_by_real_time(store):
    from datetime import timedelta
    for doc, month in (("jan", 1), ("feb", 2), ("mem", 3), ("memo", 3)):
        _src(store, doc, date(2026, month, 5))
    store.put_source_lineage(SourceLineage(new_doc_id="mem", old_doc_id="jan", method="llm_adjudicated",
                                           decided_at=datetime(2026, 2, 1, 9, tzinfo=timezone.utc)))
    # 10:30 at +02:00 is earlier than 09:00 UTC, though it sorts later as text
    store.put_source_lineage(SourceLineage(new_doc_id="memo", old_doc_id="jan", method="llm_adjudicated",
                                           decided_at=datetime(2026, 2, 1, 10, 30,
                                                               tzinfo=timezone(timedelta(hours=2)))))
    assert store.get_source_lineage("jan").new_doc_id == "mem"
    store.put_source_lineage(SourceLineage(new_doc_id="feb", old_doc_id="jan", relation="revises",
                                           method="declared",
                                           decided_at=datetime(2025, 1, 1, tzinfo=timezone.utc)))
    assert store.get_source_lineage("jan").new_doc_id == "feb"


def test_a_remote_corpus_keeps_the_stored_declared_rows(store, tmp_path, monkeypatch, caplog):
    """A remote corpus has no manifest file beside it, so a run reads none and keeps what is stored,
    rather than taking the missing file for an empty manifest and removing every declared row."""
    _issues(store)
    _declare(tmp_path, ("feb.pptx", "jan.pptx"))
    resolve_lineage(store, use_llm=False, sources_dir=tmp_path)
    monkeypatch.setattr("ekg.decode.provider.is_remote", lambda p: True)
    with caplog.at_level(logging.WARNING, logger="ekg.lineage.resolve"):
        resolve_lineage(store, use_llm=False, sources_dir=tmp_path)
    assert _rows(store) == [("feb", "jan", "revises", "declared")]
    assert "not a local folder" in caplog.text


def test_ekg_corpus_lineage_names_the_manifest(store, tmp_path, monkeypatch):
    """With the variable set, the manifest is read from that file, also for a remote corpus."""
    _issues(store)
    elsewhere = tmp_path / "manifests" / "lineage.jsonl"
    elsewhere.parent.mkdir()
    elsewhere.write_text(_line("feb.pptx", "jan.pptx"), encoding="utf-8")
    monkeypatch.setenv("EKG_CORPUS_LINEAGE", str(elsewhere))
    monkeypatch.setattr("ekg.decode.provider.is_remote", lambda p: True)
    assert manifest_path(tmp_path) == elsewhere
    resolve_lineage(store, use_llm=False, sources_dir=tmp_path)
    assert _rows(store) == [("feb", "jan", "revises", "declared")]
