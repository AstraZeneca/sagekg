"""GIGO ingest gate: post-decode quality assessment with dump-but-tag.

Deterministic signals: empty text, near-empty PDF pages and decode garbage (encoding corruption).
The checks are script-agnostic (no ASCII or alpha-ratio test). A quarantine is a `gigo` journal
row; the text is still dumped so a reviewer can see it.
"""
from __future__ import annotations

import json

import pytest

from ekg.decode import artefact
from ekg.gigo import REASON_EMPTY, REASON_GARBAGE, REASON_NEAR_EMPTY, assess
from ekg.core import JournalStatus
from ekg.orchestrate import run_decode, run_ingest

from _fakes import FakeExtractLLM, decode_and_ingest, write_doc

_NOTE = [{"body": "TRIAL-X OS HR 0.58.", "page": 1,
          "entity_refs": [{"surface": "TRIAL-X", "entity_type": "trial"}]}]


# ── unit: assess() ──
def test_assess_good_text_passes():
    assert assess("The primary objective is to evaluate efficacy of drug X in patients.").ok


def test_assess_empty_quarantines():
    v = assess("")
    assert not v.ok and v.reason == REASON_EMPTY


def test_assess_placeholder_only_is_empty():
    # omitted-image + page markers only → meaningful_text_len==0 → empty
    v = assess("<!-- pdf-page: 1 -->\n**==> picture [500 x 700] intentionally omitted <==**")
    assert not v.ok and v.reason == REASON_EMPTY


def test_assess_garbage_quarantines():
    v = assess("��� abc �� ����")
    assert not v.ok and v.reason == REASON_GARBAGE


def test_assess_is_script_agnostic():
    # non-Latin scripts pass (no ASCII/alpha-ratio gate)
    assert assess("本剤は、切除不能な進行・再発の胃癌に対する二次治療として承認された。").ok
    assert assess("الغرض الأساسي من هذه التجربة السريرية هو تقييم الفعالية والسلامة.").ok
    assert assess("Основная цель этого клинического испытания — оценить эффективность.").ok


def test_assess_parser_log_is_not_content():
    # pymupdf4llm's own log lines in the text do not count as content
    v = assess("=== Document parser messages ===\nUsing Tesseract for OCR processing.\n"
               "OCR on page.number=0/1.\n\n<!-- pdf-page: 1 -->\n"
               "**==> picture [45 x 13] intentionally omitted <==**\n")
    assert not v.ok and v.reason == REASON_EMPTY


def test_assess_title_fragment_of_a_pdf_page_is_near_empty():
    # a full-page-image PDF where the layout kept only one small OCR box
    v = assess("=== Document parser messages ===\nOCR on page.number=0/1.\n\n"
               "<!-- pdf-page: 1 -->\n# * 0.00OO **$Title$** —$—$<—<—<$<$<$<—\n")
    assert not v.ok and v.reason == REASON_NEAR_EMPTY


def test_assess_near_empty_is_per_page_and_pdf_only():
    line = "Median PFS 11.2 months versus 5.6 months, HR 0.48, in the ITT population. "
    assert assess(f"<!-- pdf-page: 1 -->\n{line}").ok
    # the same content spread over five pages is a fragment per page
    assert assess("".join(f"<!-- pdf-page: {i} -->\n" for i in range(1, 5)) + line).reason \
        == REASON_NEAR_EMPTY
    # without page markers the text is a document someone wrote, and short is allowed
    assert assess("Trial X met its primary endpoint.").ok


# ── integration: the decode pass writes a gigo journal row and commits the text either way
#    (dump-but-tag), so every doc has a verdict before ingest runs. ──
def _dump(project):
    return artefact.text_dir(project.data_dir)


def test_decode_good_docs_gigo_ok(project):
    for i in range(3):
        write_doc(project.sources_dir, f"d{i}.md", f"TRIAL-{i} hazard ratio 0.58 body text with content.")
    rep = run_decode(project, workers=1)
    assert rep.ok == 3 and rep.review_needed == 0
    # every doc has a gigo=OK journal row (read from the store, not a sidecar manifest)
    store = project.open_store()
    try:
        dumped = store.dumped_docs()
        assert len(dumped) == 3
        for did in dumped:
            j = store.get_journal(did, "gigo")
            assert j is not None and j.status == JournalStatus.OK
    finally:
        store.close()


def test_decode_empty_doc_tagged_but_committed(project):
    # a doc that decodes to nothing meaningful → gigo QUARANTINED, but still dumped (dump-but-tag)
    write_doc(project.sources_dir, "good.md", "TRIAL-1 hazard ratio 0.58 real body content here.")
    write_doc(project.sources_dir, "empty.md", "   \n\n   ")   # whitespace only → empty_text
    rep = run_decode(project, workers=1)
    assert rep.ok == 1 and rep.review_needed == 1
    assert rep.gigo_reasons.get(REASON_EMPTY) == 1
    # both docs' text is on disk; the empty one is dumped for review and tagged
    assert len(list(_dump(project).glob("*.md"))) == 2
    # the empty doc carries a gigo=QUARANTINED row with the reason
    store = project.open_store()
    try:
        quarantined = [j for j in list_quarantined(store)]
        assert len(quarantined) == 1
        assert quarantined[0].reason == REASON_EMPTY
        # and its identity is registered in `sources` (register-on-touch)
        assert store.get_source(quarantined[0].doc_id) is not None
    finally:
        store.close()


@pytest.mark.parametrize("workers", [1, 4])
def test_decode_failure_quarantined_and_reviewable(project, monkeypatch, workers):
    """A decode timeout produces no text, so it is a true quarantine (not dump-but-tag) that stays
    reviewable: it is counted by reason, writes `gigo` and `dump_text` QUARANTINED rows, is skipped
    on re-run, and a `reprocess` decision clears both rows so the next run re-decodes it."""
    for i in range(3):
        write_doc(project.sources_dir, f"d{i}.md", f"TRIAL-{i} hazard ratio 0.58 real body content.")
    import ekg.orchestrate.drivers as drivers
    import subprocess

    def _boom(*a, **k):
        # real decode timeout = subprocess.TimeoutExpired → reason decode_timeout (errors.py)
        raise subprocess.TimeoutExpired(cmd="pdf_tool", timeout=900)

    monkeypatch.setattr(drivers, "decode", _boom)
    rep = run_decode(project, workers=workers)
    # coverage: 3 quarantined with the reason code, nothing decoded, no silent skips
    assert rep.quarantined == 3 and rep.ok == 0 and rep.skipped == 0
    assert rep.by_reason.get("decode_timeout") == 3
    store = project.open_store()
    try:
        q = list_quarantined(store)               # all 3 in the gigo review queue
        assert len(q) == 3 and all(j.reason == "decode_timeout" for j in q)
        ids = [j.doc_id for j in q]
        for did in ids:
            assert store.get_journal(did, "dump_text").status == JournalStatus.QUARANTINED
        # no text on disk (timeout produced none) — a true quarantine, not dump-but-tag
        assert not _dump(project).exists() or not list(_dump(project).glob("*.md"))
    finally:
        store.close()

    # a parked failure is skipped on a plain re-run (decode still raises)
    rep2 = run_decode(project, workers=workers)
    assert rep2.skipped == 3 and rep2.quarantined == 0

    # reprocess clears both the dump_text and gigo rows, so the doc re-decodes next run.
    # With decode now succeeding, the re-run dumps all 3.
    from ekg.gigo import apply_reviews
    tsv_lines = ["doc_id\tfilename\treason\tdetail\tdecision\tnote"]
    tsv_lines += [f"{did}\tx\tdecode_timeout\t\treprocess\t" for did in ids]
    tsv = project.data_dir / "gigo_reprocess.tsv"
    tsv.parent.mkdir(parents=True, exist_ok=True)
    tsv.write_text("\n".join(tsv_lines) + "\n")
    r = apply_reviews(project.open_store(), str(tsv))
    assert r.reprocess == 3
    store = project.open_store()
    try:
        for did in ids:                                  # both rows gone → eligible again
            assert store.get_journal(did, "dump_text") is None
            assert store.get_journal(did, "gigo") is None
    finally:
        store.close()
    monkeypatch.undo()   # decode works again (real decoder) → the re-run recovers them
    rep3 = run_decode(project, workers=workers)
    assert rep3.ok == 3 and rep3.quarantined == 0        # recovered


def test_decode_gigo_parallel(project):
    for i in range(6):
        write_doc(project.sources_dir, f"d{i}.md", f"TRIAL-{i} body content hazard ratio.")
    write_doc(project.sources_dir, "empty.md", "  ")
    rep = run_decode(project, workers=4)
    assert rep.ok == 6 and rep.review_needed == 1
    assert "decode review-needed 1" in rep.coverage()


# ── integration: the full-ingest path gates before classify/extract ──
from ekg.core import JournalStatus as _JS


@pytest.mark.parametrize("workers", [1, 4])
def test_full_ingest_gigo_gates_before_extract(project, workers):
    """In full ingest, a suspect decode is tagged review-needed and never reaches classify/extract
    or the KB; good docs ingest normally."""
    write_doc(project.sources_dir, "KEYNOTE-1-poster.md", "TRIAL-1 hazard ratio 0.58 real body content.")
    write_doc(project.sources_dir, "empty.md", "   \n\n   ")        # empty_text
    write_doc(project.sources_dir, "garbage.md", "��� ab �� ����")  # decode_garbage
    rep = decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=workers)
    # 1 good doc ingested; 2 gated as review-needed (not counted as `quarantined`)
    assert rep.ok == 1 and rep.gigo_quarantined == 2 and rep.quarantined == 0
    assert rep.gigo_reasons.get(REASON_EMPTY) == 1
    assert rep.gigo_reasons.get(REASON_GARBAGE) == 1
    assert "decode review-needed 2" in rep.coverage()
    store = project.open_store()
    try:
        # both suspect docs are in the same review queue as the dump path
        q = list_quarantined(store)
        assert len(q) == 2 and {j.reason for j in q} == {REASON_EMPTY, REASON_GARBAGE}
        # gated docs produced no notes but are registered in `sources` (register-on-touch)
        for j in q:
            assert store.get_source(j.doc_id) is not None
            assert store.get_journal(j.doc_id, "extract") is None   # classify/extract skipped
        # the good doc materialized normally
        assert len(store.query(tier="primary")) == 1
    finally:
        store.close()


def test_full_ingest_gigo_then_dump_but_tag(project):
    """A full-ingest GIGO quarantine is dump-but-tag: the text is still written for review and
    the `gigo` row keeps the doc out of the KB."""
    write_doc(project.sources_dir, "empty.md", "   ")
    rep = decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1)
    assert rep.gigo_quarantined == 1 and rep.ok == 0
    # text is on disk, with a dump_text OK row and a gigo QUARANTINED row
    assert len(list(_dump(project).glob("*.md"))) == 1
    store = project.open_store()
    try:
        did = list_quarantined(store)[0].doc_id
        assert store.get_journal(did, "dump_text").status == _JS.OK
        assert store.get_journal(did, "gigo").status == _JS.QUARANTINED
    finally:
        store.close()


def test_full_ingest_gigo_reprocess_recovers(project, monkeypatch):
    """`reprocess` clears a full-ingest gigo quarantine so the doc, now with content, ingests on
    the next run."""
    p = write_doc(project.sources_dir, "KEYNOTE-9-poster.md", "   ")
    rep = decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1)
    assert rep.gigo_quarantined == 1
    from ekg.gigo import apply_reviews
    store = project.open_store()
    did = list_quarantined(store)[0].doc_id
    store.close()
    tsv = project.data_dir / "gigo_fi.tsv"
    tsv.parent.mkdir(parents=True, exist_ok=True)
    tsv.write_text("doc_id\tfilename\treason\tdetail\tdecision\tnote\n"
                   f"{did}\tKEYNOTE-9-poster.md\t{REASON_EMPTY}\t\treprocess\t\n")
    assert apply_reviews(project.open_store(), str(tsv)).reprocess == 1
    # give the file real content, re-run → now it passes the gate and ingests
    p.write_text("TRIAL-9 hazard ratio 0.42 with real evaluable body content.", encoding="utf-8")
    rep2 = decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1)
    assert rep2.ok == 1 and rep2.gigo_quarantined == 0
    assert len(list_quarantined(project.open_store())) == 0


# ── review rulings persist across re-runs: resume applies a keep/drop ruling before re-decode,
#    otherwise the deterministic gate would overwrite it. ──
from ekg.gigo import apply_reviews as _apply_reviews


def _rule(project, did, decision, reason=REASON_GARBAGE):
    tsv = project.data_dir / "rule.tsv"
    tsv.parent.mkdir(parents=True, exist_ok=True)
    tsv.write_text("doc_id\tfilename\treason\tdetail\tdecision\tnote\n"
                   f"{did}\tx\t{reason}\t\t{decision}\t\n")
    return _apply_reviews(project.open_store(), str(tsv))


@pytest.mark.parametrize("workers", [1, 4])
def test_full_ingest_keep_overrides_gate_and_ingests(project, workers):
    """A keep ruling (gate false positive) makes the next run bypass the gate and ingest the doc."""
    write_doc(project.sources_dir, "KEYNOTE-1-poster.md", "��� ab �� ���� TRIAL-X")
    rep = decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=workers)
    assert rep.gigo_quarantined == 1
    did = list_quarantined(project.open_store())[0].doc_id
    assert _rule(project, did, "keep").kept == 1
    rep2 = decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=workers)
    assert rep2.gigo_quarantined == 0, "keep ruling was overwritten by a re-fired gate"
    assert rep2.ok == 1, "keep must ingest the doc (override the gate)"
    assert len(list_quarantined(project.open_store())) == 0


@pytest.mark.parametrize("workers", [1, 4])
def test_full_ingest_drop_sticks_across_rerun(project, workers):
    """A drop ruling is terminal: the next run skips the doc and the gigo row stays ERROR_FATAL."""
    write_doc(project.sources_dir, "KEYNOTE-2-poster.md", "��� ab �� ����")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=workers)
    did = list_quarantined(project.open_store())[0].doc_id
    assert _rule(project, did, "drop").dropped == 1
    rep2 = decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=workers)
    assert rep2.skipped == 1 and rep2.gigo_quarantined == 0
    from ekg.core import JournalStatus as JS
    assert project.open_store().get_journal(did, "gigo").status == JS.ERROR_FATAL


@pytest.mark.parametrize("workers", [1, 4])
def test_full_ingest_pending_quarantine_parks_not_double_flags(project, workers):
    """A pending quarantine is parked on re-run with one queue entry, and is still reported as
    review-needed rather than skipped, since it awaits a ruling."""
    write_doc(project.sources_dir, "KEYNOTE-3-poster.md", "��� ab �� ����")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=workers)
    rep2 = decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=workers)
    assert rep2.gigo_quarantined == 1 and rep2.ok == 0 and rep2.quarantined == 0
    assert len(list_quarantined(project.open_store())) == 1      # one entry, not two


def test_full_ingest_changed_file_reassesses_after_ruling(project):
    """A ruling is keyed to content_hash, so changed bytes are re-assessed by the gate."""
    p = write_doc(project.sources_dir, "KEYNOTE-4-poster.md", "��� ab �� ����")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1)
    did = list_quarantined(project.open_store())[0].doc_id
    _rule(project, did, "drop")   # ruled drop on the old (garbage) bytes
    # file is replaced with clean content → new content_hash → the drop must not apply
    p.write_text("TRIAL-X hazard ratio 0.58 real evaluable body content.", encoding="utf-8")
    rep2 = decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1)
    assert rep2.ok == 1 and rep2.skipped == 0, "stale drop rubber-stamped changed bytes"


# ── review loop: export → edit → apply (mirrors harmonize) ──
from ekg.gigo import apply_reviews, export_reviews, list_quarantined


def _make_quarantined(project):
    """Decode a corpus with 2 good + 2 empty docs → 2 gigo-quarantined."""
    write_doc(project.sources_dir, "g1.md", "TRIAL-1 hazard ratio 0.58 real content here.")
    write_doc(project.sources_dir, "g2.md", "TRIAL-2 objective is efficacy assessment content.")
    write_doc(project.sources_dir, "e1.md", "   ")
    write_doc(project.sources_dir, "e2.md", "\n\n  \n")
    run_decode(project, workers=1)


def test_export_lists_quarantined(project, tmp_path):
    _make_quarantined(project)
    assert len(list_quarantined(project.open_store())) == 2
    out = tmp_path / "gigo.tsv"
    n = export_reviews(project.open_store(), str(out))   # reads `sources`; no manifest needed
    assert n == 2
    lines = out.read_text().splitlines()
    assert lines[0].split("\t") == ["doc_id", "filename", "rel_path", "reason", "detail",
                                     "decision", "note"]
    assert len(lines) == 3  # header + 2
    assert all("empty_text" in ln for ln in lines[1:])       # both quarantined for empty_text
    # filename comes from the `sources` row (register-on-touch)
    assert any("e1.md" in ln or "e2.md" in ln for ln in lines[1:])
    # the decision cell shows the menu for the reviewer to replace
    assert all("keep|drop|reprocess" in ln for ln in lines[1:])


def test_apply_keep_and_drop_change_the_queue(project, tmp_path):
    _make_quarantined(project)
    store = project.open_store()
    ids = [j.doc_id for j in list_quarantined(store)]
    assert len(ids) == 2
    # rule one keep, one drop
    tsv = tmp_path / "gigo.tsv"
    tsv.write_text(
        "doc_id\tfilename\treason\tdetail\tdecision\tnote\n"
        f"{ids[0]}\tx\tempty_text\t\tkeep\t\n"
        f"{ids[1]}\ty\tempty_text\t\tdrop\t\n"
    )
    r = apply_reviews(project.open_store(), str(tsv))
    assert r.kept == 1 and r.dropped == 1
    # queue is now empty (both left the quarantine set)
    assert len(list_quarantined(project.open_store())) == 0
    # keep → gigo OK ; drop → gigo error_fatal (terminal, persisted)
    from ekg.core import JournalStatus as JS
    assert project.open_store().get_journal(ids[0], "gigo").status == JS.OK
    assert project.open_store().get_journal(ids[1], "gigo").status == JS.ERROR_FATAL


def test_apply_reprocess_clears_dump_row(project, tmp_path):
    _make_quarantined(project)
    ids = [j.doc_id for j in list_quarantined(project.open_store())]
    tsv = tmp_path / "gigo.tsv"
    tsv.write_text("doc_id\tfilename\treason\tdetail\tdecision\tnote\n"
                   f"{ids[0]}\tx\tempty_text\t\treprocess\t\n")
    r = apply_reviews(project.open_store(), str(tsv))
    assert r.reprocess == 1
    store = project.open_store()
    # both the dump_text and gigo rows cleared → next dump re-decodes it
    assert store.get_journal(ids[0], "dump_text") is None
    assert store.get_journal(ids[0], "gigo") is None


def test_apply_reprocess_redecodes_unchanged_bytes(project, tmp_path, monkeypatch):
    """`reprocess` re-decodes a doc even when its text is already on disk."""
    import ekg.orchestrate.drivers as D
    write_doc(project.sources_dir, "empty.md", "   \n\n   ")
    run_decode(project, workers=1)
    did = list_quarantined(project.open_store())[0].doc_id
    calls = []
    real = D.decode
    monkeypatch.setattr(D, "decode", lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    run_decode(project, workers=1)
    assert calls == []                                  # parked: not decoded again
    tsv = tmp_path / "gigo.tsv"
    tsv.write_text("doc_id\tfilename\treason\tdetail\tdecision\tnote\n"
                   f"{did}\tempty.md\tempty_text\t\treprocess\t\n")
    assert apply_reviews(project.open_store(), str(tsv)).reprocess == 1
    run_decode(project, workers=1)
    assert len(calls) == 1                              # same bytes, decoded again
    store = project.open_store()
    assert store.get_source(did).decoder_version is not None   # the stamp is back


def test_apply_unknown_docid_warns(project, tmp_path):
    _make_quarantined(project)
    tsv = tmp_path / "gigo.tsv"
    tsv.write_text("doc_id\tfilename\treason\tdetail\tdecision\tnote\n"
                   "d_nonexistent\tx\tempty_text\t\tkeep\t\n")
    r = apply_reviews(project.open_store(), str(tsv))
    assert len(r.warnings) == 1 and r.kept == 1  # set OK on a missing row → warned


def test_apply_blank_decision_leaves_pending(project, tmp_path):
    _make_quarantined(project)
    ids = [j.doc_id for j in list_quarantined(project.open_store())]
    tsv = tmp_path / "gigo.tsv"
    tsv.write_text("doc_id\tfilename\treason\tdetail\tdecision\tnote\n"
                   f"{ids[0]}\tx\tempty_text\t\t\t\n")   # blank decision
    r = apply_reviews(project.open_store(), str(tsv))
    assert r.skipped == 1
    assert len(list_quarantined(project.open_store())) == 2  # still both pending


# ── the CLI surface: the queue is reviewed on `decode`, with the same review flags as `harmonize`
# and `profile`. `gigo` is a deprecated alias of the same handler.

def _cli_env(monkeypatch, project):
    monkeypatch.setenv("EKG_PROJECT_T_SOURCES", str(project.sources_dir))
    monkeypatch.setenv("EKG_PROJECT_T_DATA", str(project.data_dir))
    monkeypatch.setenv("EKG_PROJECT_T_PROFILE", "pharma")


def test_decode_review_lists_the_queue_and_decodes_nothing(project, monkeypatch, capsys):
    """`--review` is read-only and does not re-decode the corpus."""
    from ekg.cli import main

    _make_quarantined(project)
    _cli_env(monkeypatch, project)
    mtimes = {p: p.stat().st_mtime_ns for p in artefact.text_dir(project.data_dir).glob("*.md")}
    assert main(["decode", "--project", "t", "--review"]) == 0
    out = capsys.readouterr().out
    assert "decode review-needed: 2" in out and "empty_text: 2" in out
    assert {p: p.stat().st_mtime_ns for p in mtimes} == mtimes, "a review re-decoded the corpus"


def test_decode_exports_then_applies_the_same_queue(project, monkeypatch, tmp_path, capsys):
    from ekg.cli import main

    _make_quarantined(project)
    _cli_env(monkeypatch, project)
    tsv = tmp_path / "q.tsv"
    assert main(["decode", "--project", "t", "--export-reviews", str(tsv)]) == 0
    assert "exported 2 decode-quality review item(s)" in capsys.readouterr().out

    rows = tsv.read_text().splitlines()
    tsv.write_text("\n".join([rows[0]] + [r.replace("keep|drop|reprocess", "drop") for r in rows[1:]]) + "\n")
    assert main(["decode", "--project", "t", "--apply-reviews", str(tsv)]) == 0
    assert "applied" in capsys.readouterr().out
    assert len(list_quarantined(project.open_store())) == 0

