"""The rebind check: when the corpus moves a file, keep the document it already is.

`doc_id = sha1(rel_path)`, so without rebinding a moved or renamed file is decoded and extracted
again and appears in the KB twice. These tests cover what the check decides on its own (identical
bytes, old path gone, one claimant, same top-level folder), what it parks for a human, and its
cost when nothing moved (one query, no file reads).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ekg.decode import artefact
from ekg.decode.source import _stable_doc_id
from ekg.orchestrate import run_decode
from ekg.rebind import plan_rebinds, run_rebind_check
from ekg.rebind.plan import (
    NEEDS_BYTES_CHANGED,
    NEEDS_FOLDER_CHANGED,
    NEEDS_TWO_CLAIMANTS,
)

from _fakes import FakeExtractLLM, decode_and_ingest, write_doc

_BODY = "TRIAL-7 hazard ratio 0.58 in the experimental cohort of the pivotal readout."
_NOTE = [{"body": "TRIAL-7 OS HR 0.58.", "page": 1,
          "entity_refs": [{"surface": "TRIAL-7", "entity_type": "trial"}]}]


def _corpus(project, *rel_paths: str, body: str = _BODY) -> None:
    for rel in rel_paths:
        p = Path(project.sources_dir) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        write_doc(p.parent, p.name, body)


def _move(project, old_rel: str, new_rel: str) -> None:
    src, dst = Path(project.sources_dir) / old_rel, Path(project.sources_dir) / new_rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.replace(dst)


def _txt(project, rel: str) -> Path:
    return artefact.doc_path(artefact.text_dir(project.data_dir), _stable_doc_id(rel))


def _check(project, **kw):
    store = project.open_store()
    try:
        return run_rebind_check(store, list(_discovered(project)), project.sources_dir,
                               text_root=artefact.text_dir(project.data_dir), **kw)
    finally:
        store.close()


def _discovered(project):
    from ekg.orchestrate.drivers import discover

    return discover(project.sources_dir)


def _rebinds(project, **kw):
    store = project.open_store()
    try:
        return store.list_rebinds(**kw)
    finally:
        store.close()


# ───────────────────────────── what the check may decide on its own ─────────────────────────────

def test_a_renamed_file_keeps_the_document_it_already_was(project):
    """Identical bytes, old path gone, one claimant, same folder: the document is rebound
    automatically and its text is carried over without a re-decode."""
    _corpus(project, "2026/poster-a.md", "2026/poster-b.md")
    assert run_decode(project, workers=1).ok == 2
    old_txt = _txt(project, "2026/poster-a.md")
    assert old_txt.exists()

    _move(project, "2026/poster-a.md", "2026/poster-a-final.md")
    report = run_decode(project, workers=1)
    assert report.ok == 0 and report.skipped == 2, "the moved doc was decoded again"

    assert not old_txt.exists() and _txt(project, "2026/poster-a-final.md").exists()
    store = project.open_store()
    try:
        assert store.get_source(_stable_doc_id("2026/poster-a.md")) is None
        src = store.get_source(_stable_doc_id("2026/poster-a-final.md"))
        assert src is not None and src.rel_path == "2026/poster-a-final.md"
        assert src.decoder_version, "the decode stamp must carry over, or the next pass re-decodes"
    finally:
        store.close()
    (row,) = _rebinds(project)
    assert (row.status, row.decided_by, row.method) == ("done", "auto", "identical_bytes")


def test_the_notes_move_with_the_document_not_a_second_copy_of_them(project):
    """A rebind moves the extracted notes to the new doc_id instead of duplicating them."""
    _corpus(project, "2026/poster-a.md")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1)
    old_id = _stable_doc_id("2026/poster-a.md")
    store = project.open_store()
    try:
        n_before = store.node_count()
        assert n_before >= 1 and store.has_notes_for_doc(old_id)
    finally:
        store.close()

    _move(project, "2026/poster-a.md", "2026/poster-a-v2.md")
    run_decode(project, workers=1)

    new_id = _stable_doc_id("2026/poster-a-v2.md")
    store = project.open_store()
    try:
        assert store.node_count() == n_before, "the notes were duplicated, not carried"
        assert store.has_notes_for_doc(new_id) and not store.has_notes_for_doc(old_id)
        assert store.ingested_hash(new_id), "the notes must still name the bytes they came from"
    finally:
        store.close()


def test_a_rebound_document_is_not_ingested_a_second_time(project):
    """After a rebind, ingest skips the moved document."""
    _corpus(project, "2026/poster-a.md")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1)
    _move(project, "2026/poster-a.md", "2026/renamed.md")
    rep = decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1)
    assert rep.ok == 0 and rep.skipped == 1


# ──────────────────────────────── what it must park for a human ────────────────────────────────

def test_two_paths_holding_the_same_bytes_are_a_choice_not_a_deduction(project):
    _corpus(project, "2026/poster-a.md")
    run_decode(project, workers=1)
    _corpus(project, "2026/copy-one.md", "2026/copy-two.md")
    (Path(project.sources_dir) / "2026/poster-a.md").unlink()

    rep = _check(project)
    assert rep.rebound == 0 and rep.parked == 2
    pending = _rebinds(project, status="pending")
    assert {r.new_rel_path for r in pending} == {"2026/copy-one.md", "2026/copy-two.md"}
    assert {r.basis.split(" — ")[-1][:20] for r in pending} and all(
        "paths hold these bytes" in r.basis for r in pending)
    plan = None
    store = project.open_store()
    try:
        plan = plan_rebinds(store, list(_discovered(project)), project.sources_dir)
    finally:
        store.close()
    assert [c.needs for c in plan.rulings] == [NEEDS_TWO_CLAIMANTS] * 2


def test_a_changed_top_folder_is_a_reclassification_not_a_rename(project):
    """A move across top-level folders is parked for review, since the folder can carry meaning
    (e.g. one conference per folder)."""
    _corpus(project, "ASCO26/poster-a.md")
    run_decode(project, workers=1)
    _move(project, "ASCO26/poster-a.md", "ESMO26/poster-a.md")

    rep = _check(project)
    assert rep.rebound == 0 and rep.parked == 1
    (row,) = _rebinds(project, status="pending")
    assert row.old_rel_path == "ASCO26/poster-a.md" and row.new_rel_path == "ESMO26/poster-a.md"
    assert "RECLASSIFICATION" in row.basis
    store = project.open_store()
    try:
        plan = plan_rebinds(store, list(_discovered(project)), project.sources_dir)
    finally:
        store.close()
    assert [c.needs for c in plan.rulings] == [NEEDS_FOLDER_CHANGED]
    # and the old document is still whole: a parked candidate changes nothing
    assert _rebinds(project, status="done") == []


def test_a_move_and_an_edit_in_one_step_needs_a_ruling(project):
    """A move with changed bytes matches only by filename, which is not unique, so it is parked."""
    _corpus(project, "2026/poster-a.md")
    run_decode(project, workers=1)
    _move(project, "2026/poster-a.md", "2026/final/poster-a.md")
    (Path(project.sources_dir) / "2026/final/poster-a.md").write_text(
        _BODY + "\nAmendment 2 revised the primary measure.", encoding="utf-8")

    rep = _check(project)
    assert rep.rebound == 0 and rep.parked == 1
    (row,) = _rebinds(project, status="pending")
    assert row.method == "same_filename"
    store = project.open_store()
    try:
        plan = plan_rebinds(store, list(_discovered(project)), project.sources_dir)
    finally:
        store.close()
    assert [c.needs for c in plan.rulings] == [NEEDS_BYTES_CHANGED]


def test_a_deleted_file_is_not_a_rebind_and_its_knowledge_stays(project):
    """A vanished path with no claimant counts as vanished; its source row and knowledge are kept."""
    _corpus(project, "2026/poster-a.md", "2026/poster-b.md")
    run_decode(project, workers=1)
    (Path(project.sources_dir) / "2026/poster-a.md").unlink()

    rep = _check(project)
    assert (rep.rebound, rep.parked, rep.vanished) == (0, 0, 1)
    store = project.open_store()
    try:
        assert store.get_source(_stable_doc_id("2026/poster-a.md")) is not None
    finally:
        store.close()


def test_a_filtered_out_document_has_not_moved(project):
    """A document absent from a filtered pass but whose file still exists is not treated as moved."""
    _corpus(project, "2026/poster-a.md", "2025/poster-b.md")
    run_decode(project, workers=1)
    store = project.open_store()
    try:
        only_2026 = [p for p in _discovered(project) if "2026" in str(p)]
        plan = plan_rebinds(store, only_2026, project.sources_dir)
    finally:
        store.close()
    assert plan.empty() and plan.vanished == []


# ────────────────────────────────────── the review loop ──────────────────────────────────────

def test_a_ruling_of_rebind_carries_the_document_over(project, tmp_path):
    from ekg.rebind import apply_reviews, export_reviews

    _corpus(project, "ASCO26/poster-a.md")
    run_decode(project, workers=1)
    _move(project, "ASCO26/poster-a.md", "ESMO26/poster-a.md")
    _check(project)

    tsv = tmp_path / "rebind.tsv"
    store = project.open_store()
    try:
        assert export_reviews(store, str(tsv)) == 1
        rows = tsv.read_text().splitlines()
        tsv.write_text("\n".join([rows[0], rows[1].replace("rebind|new", "rebind")]) + "\n")
        rep = apply_reviews(store, str(tsv), sources_dir=project.sources_dir,
                            text_root=artefact.text_dir(project.data_dir))
        assert (rep.rebound, rep.rejected, rep.text_moved) == (1, 0, 1)
        assert store.get_source(_stable_doc_id("ESMO26/poster-a.md")) is not None
        assert store.pending_rebinds() == []
        (row,) = store.list_rebinds()
        assert (row.status, row.decided_by) == ("done", "human")
    finally:
        store.close()


def test_a_ruling_of_new_is_remembered_so_the_check_stops_asking(project, tmp_path):
    """A `new` ruling is recorded as rejected, so the check does not re-ask on later passes."""
    from ekg.rebind import apply_reviews, export_reviews

    _corpus(project, "ASCO26/poster-a.md")
    run_decode(project, workers=1)
    _move(project, "ASCO26/poster-a.md", "ESMO26/poster-a.md")
    _check(project)

    tsv = tmp_path / "rebind.tsv"
    store = project.open_store()
    try:
        export_reviews(store, str(tsv))
        rows = tsv.read_text().splitlines()
        tsv.write_text("\n".join([rows[0], rows[1].replace("rebind|new", "new")]) + "\n")
        rep = apply_reviews(store, str(tsv), sources_dir=project.sources_dir)
        assert (rep.rebound, rep.rejected) == (0, 1)
        assert store.pending_rebinds() == []
    finally:
        store.close()

    assert _check(project).parked == 0, "a settled 'no' was asked again"
    assert [r.status for r in _rebinds(project)] == ["rejected"]


def test_an_unedited_row_is_not_a_ruling(project, tmp_path):
    from ekg.rebind import apply_reviews, export_reviews

    _corpus(project, "ASCO26/poster-a.md")
    run_decode(project, workers=1)
    _move(project, "ASCO26/poster-a.md", "ESMO26/poster-a.md")
    _check(project)
    tsv = tmp_path / "rebind.tsv"
    store = project.open_store()
    try:
        export_reviews(store, str(tsv))
        rep = apply_reviews(store, str(tsv), sources_dir=project.sources_dir)
        assert (rep.rebound, rep.rejected, rep.skipped) == (0, 0, 1)
        assert len(store.pending_rebinds()) == 1
    finally:
        store.close()


# ──────────────────────────── the check's own cost, and opting out ────────────────────────────

def test_a_corpus_that_did_not_move_hashes_nothing(project, monkeypatch):
    """On an unchanged corpus the check reads no file bytes; it runs before every stage."""
    _corpus(project, "2026/poster-a.md", "2026/poster-b.md")
    run_decode(project, workers=1)

    def boom(_path, _root):
        raise AssertionError("the check hashed a file on an unchanged corpus")

    monkeypatch.setattr("ekg.rebind.plan.content_hash_of", boom)
    store = project.open_store()
    try:
        assert plan_rebinds(store, list(_discovered(project)), project.sources_dir).empty()
    finally:
        store.close()


def test_no_rebind_runs_the_pass_exactly_as_written(project):
    _corpus(project, "2026/poster-a.md")
    run_decode(project, workers=1)
    _move(project, "2026/poster-a.md", "2026/poster-a-final.md")

    report = run_decode(project, workers=1, rebind=False)
    assert report.ok == 1, "the moved file must be decoded as a new document"
    store = project.open_store()
    try:
        assert store.get_source(_stable_doc_id("2026/poster-a.md")) is not None
        assert store.get_source(_stable_doc_id("2026/poster-a-final.md")) is not None
        assert store.list_rebinds() == []
    finally:
        store.close()


def test_a_broken_check_does_not_fail_the_pass(project, monkeypatch):
    """If the rebind check raises, the decode pass still runs on the corpus as written."""
    _corpus(project, "2026/poster-a.md")

    def boom(*a, **k):
        raise RuntimeError("store went away")

    monkeypatch.setattr("ekg.orchestrate.drivers.run_rebind_check", boom)
    assert run_decode(project, workers=1).ok == 1


# ─────────────────────────────────────── the CLI surface ───────────────────────────────────────

def _cli_env(monkeypatch, project):
    monkeypatch.setenv("EKG_PROJECT_T_SOURCES", str(project.sources_dir))
    monkeypatch.setenv("EKG_PROJECT_T_DATA", str(project.data_dir))
    monkeypatch.setenv("EKG_PROJECT_T_PROFILE", "pharma")


def test_the_rebind_verb_runs_the_check_and_lists_its_queue(project, monkeypatch, capsys):
    from ekg.cli import main

    _corpus(project, "ASCO26/poster-a.md", "ASCO26/poster-b.md")
    run_decode(project, workers=1)
    _move(project, "ASCO26/poster-a.md", "ESMO26/poster-a.md")
    _cli_env(monkeypatch, project)

    import sqlite3 as _sq
    _sq.connect(project.store_path).execute("PRAGMA wal_checkpoint(TRUNCATE)").close()
    before = project.store_path.stat().st_mtime_ns
    assert main(["rebind", "--project", "t"]) == 0                       # a dry run
    out = capsys.readouterr().out
    assert "1 needing a ruling" in out and "dry run: nothing changed" in out
    assert project.store_path.stat().st_mtime_ns == before               # the store is untouched

    assert main(["rebind", "--project", "t", "--apply"]) == 0
    out = capsys.readouterr().out
    assert "rebound 0" in out and "parked 1" in out

    assert main(["rebind", "--project", "t", "--review"]) == 0
    out = capsys.readouterr().out
    assert "rebind review-needed: 1" in out and "ESMO26/poster-a.md" in out


def test_the_rebind_verb_offers_no_model_flag(project):
    """`rebind` calls no model, so it offers no model or worker flags."""
    from ekg.cli import _build_parser

    sub = {a.dest: a for a in _build_parser()._subparsers._group_actions[0].choices[  # noqa: SLF001
        "rebind"]._actions}
    assert not {"llm_retry", "llm_timeout", "workers"} & set(sub)


@pytest.mark.parametrize("verb", ["decode", "ingest"])
def test_both_stages_can_skip_the_check(verb):
    from ekg.cli import _build_parser

    choices = _build_parser()._subparsers._group_actions[0].choices  # noqa: SLF001
    assert "no_rebind" in {a.dest for a in choices[verb]._actions}


def test_rebind_redate_and_export_take_result_json(project, monkeypatch, tmp_path):
    import json

    from ekg.cli import _build_parser, main
    sub = _build_parser()._subparsers._group_actions[0].choices  # noqa: SLF001
    for name in ("rebind", "redate", "export"):
        assert any(a.dest == "result_json" for a in sub[name]._actions), name
    _corpus(project, "ASCO26/poster-a.md")
    run_decode(project, workers=1)
    _cli_env(monkeypatch, project)
    out = tmp_path / "r.json"
    assert main(["rebind", "--project", "t", "--result-json", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["command"] == "rebind" and res["outcome"] == "ok"
