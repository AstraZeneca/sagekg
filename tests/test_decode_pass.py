"""The `decode` pass, serial and parallel paths.

It writes the neutral source view to `<data_dir>/decoded_text/md/<doc_id>.md` (`--to-txt`:
`.../txt/<doc_id>.txt`; legacy stores keep the flat `decoded_text/<doc_id>.txt`). It writes per-doc
text only: identity lives in the store's `sources` table, status in the `journal`.

The skip is keyed on (content_hash, decoder_version), with the text file as the completion signal,
not on `doc_id` or the `dump_text` journal row. `decode` uses no LLM.
"""

from __future__ import annotations

import pytest

from ekg.core import Authority, JournalStatus
from ekg.decode import artefact
from ekg.decode.text import TextDecoder
from ekg.orchestrate import run_decode, run_ingest

from _fakes import FakeExtractLLM, FakeGenreLLM, decode_and_ingest, write_doc

_NOTE = [{"body": "TRIAL-X OS HR 0.58.", "page": 1,
          "entity_refs": [{"surface": "TRIAL-X", "entity_type": "trial"}]}]


def _corpus(project, n=4):
    for i in range(n):
        write_doc(project.sources_dir, f"poster-{i:02d}.md", f"TRIAL-{i} hazard ratio 0.58 body text.")
    return n


def _dump(project):
    return artefact.text_dir(project.data_dir)


def test_decode_from_scratch_serial(project):
    n = _corpus(project)
    report = run_decode(project, workers=1)
    assert report.ok == n

    d = _dump(project)
    # per-doc text only: no json/, no manifest.jsonl
    assert len(list(d.glob("*.md"))) == n
    assert not (d / "json").exists()
    assert not (d / "manifest.jsonl").exists()
    assert not (d / "waves").exists()

    # identity lives in the store's `sources` table (register-on-touch), one row per doc;
    # the per-doc text file is named by doc_id and holds the decoded source text
    store = project.open_store()
    try:
        decoded = store.dumped_docs()
        assert len(decoded) == n
        did = next(iter(decoded))
        s = store.get_source(did)
        assert s is not None                              # register-on-touch: identity in `sources`
        txt = (d / f"{did}.md").read_text()
        assert "hazard ratio 0.58" in txt                # decoded source text
        assert s.filename.endswith(".md") and s.rel_path  # identity populated
    finally:
        store.close()


def test_decode_resume_is_noop_serial(project):
    n = _corpus(project)
    run_decode(project, workers=1)
    txts = len(list(_dump(project).glob("*.md")))

    again = run_decode(project, workers=1)
    assert again.ok == 0 and again.skipped == n          # artefact current for these bytes -> skip
    assert len(list(_dump(project).glob("*.md"))) == txts


def test_decode_needs_no_llm(project):
    """`run_decode` takes no extract LLM, writes no notes, and registers every doc it touched."""
    n = _corpus(project)
    report = run_decode(project, workers=1)
    assert report.ok == n
    store = project.open_store()
    try:
        decoded = store.dumped_docs()
        assert len(decoded) == n
        assert all(not store.has_notes_for_doc(did) for did in decoded)
        assert all(store.get_source(did) is not None for did in decoded)   # register-on-touch
    finally:
        store.close()


def test_decode_records_its_own_timing(project):
    """A decode pass writes one timed `decode` journal row per doc; ingest does not write one."""
    n = _corpus(project)
    run_decode(project, workers=1)
    store = project.open_store()
    try:
        rows = [j for j in store.list_journal() if j.stage == "decode"]
        assert len(rows) == n and all(j.duration_ms is not None for j in rows)
    finally:
        store.close()


def test_a_re_decode_onto_a_built_kb_keeps_the_notes(project):
    """A built KB whose decoded text is missing re-decodes with no LLM and keeps its notes."""
    n = _corpus(project)
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1)
    for p in _dump(project).glob("*.md"):
        p.unlink()

    report = run_decode(project, workers=1)
    assert report.ok == n                                  # decode-only: the text is back
    assert len(list(_dump(project).glob("*.md"))) == n
    store = project.open_store()
    try:
        assert all(store.has_notes_for_doc(did) for did in store.dumped_docs())
    finally:
        store.close()


@pytest.mark.parametrize("workers", [1, 4])
def test_redecode_failure_preserves_notes(project, monkeypatch, workers):
    """A re-decode failure on a built doc keeps its notes and records a non-destructive quarantine.

    The failure appears as `dump_text` and `gigo` QUARANTINED rows (reason=decode_timeout), visible
    to `sagekg gigo`, and never calls `delete_doc`.
    """
    _corpus(project)
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1)

    store = project.open_store()
    try:
        notes_before = {d.doc_id: store.has_notes_for_doc(d.doc_id)
                        for d in store.list_journal() if d.stage == "load"}
    finally:
        store.close()
    assert notes_before and all(notes_before.values())      # every built doc has notes
    n = len(notes_before)

    # Invalidate every artefact (a changed decoder), then make every re-decode blow up.
    monkeypatch.setattr(TextDecoder, "decoder_version", "lws.text@2", raising=False)
    import ekg.orchestrate.drivers as drivers

    def _boom(*a, **k):
        # a real decode timeout raises subprocess.TimeoutExpired; classify_exception maps it to
        # reason=decode_timeout
        import subprocess
        raise subprocess.TimeoutExpired(cmd="pdf_tool", timeout=900)

    monkeypatch.setattr(drivers, "decode", _boom)
    report = run_decode(project, workers=workers)

    assert report.quarantined == n
    assert report.skipped == 0
    assert report.by_reason.get("decode_timeout") == n   # reason code surfaced in coverage
    store = project.open_store()
    try:
        assert all(store.has_notes_for_doc(doc_id) for doc_id in notes_before), "notes were destroyed!"
        for doc_id in notes_before:
            g = store.get_journal(doc_id, "gigo")
            d = store.get_journal(doc_id, "dump_text")
            assert g is not None and g.status == JournalStatus.QUARANTINED and g.reason == "decode_timeout"
            assert d is not None and d.status == JournalStatus.QUARANTINED
    finally:
        store.close()


def test_out_dir_override(project, tmp_path):
    """`--out DIR` writes to DIR/decoded_text/md/, not to the project data_dir."""
    n = _corpus(project)
    target = tmp_path / "durable"
    run_decode(project, out=str(target), workers=1)
    assert len(list(artefact.text_dir(target).glob("*.md"))) == n
    assert not (target / "decoded_text" / "json").exists()      # per-doc text only
    assert not (artefact.text_dir(project.data_dir)).exists()   # ...and not under data_dir


def test_a_later_decode_tops_up_where_the_text_ALREADY_IS(project, tmp_path):
    """A later pass with no `--out` tops up the directory the store records, not `<data_dir>`.

    Starting a second copy under `<data_dir>` would re-decode the whole corpus.
    """
    _corpus(project, 2)
    target = tmp_path / "durable"
    run_decode(project, out=str(target), workers=1)

    write_doc(project.sources_dir, "poster-09.md", "TRIAL-9 hazard ratio 0.58 body text.")
    report = run_decode(project, workers=1)                 # no --out: ask the store where it went
    assert report.ok == 1 and report.skipped == 2
    assert len(list(artefact.text_dir(target).glob("*.md"))) == 3
    assert not artefact.text_dir(project.data_dir).exists()


def test_decode_parallel_per_doc_no_contention(project):
    n = 8
    for i in range(n):
        write_doc(project.sources_dir, f"poster-{i:02d}.md", f"TRIAL-{i} hazard ratio 0.58 body.")
    report = run_decode(project, workers=4)
    assert report.ok == n

    d = _dump(project)
    # per-doc txt: unique paths, so parallel writers can't clobber -> exactly n distinct
    txts = list(d.glob("*.md"))
    assert len(txts) == n
    assert len({p.stem for p in txts}) == n                # n distinct doc_ids, no dup/corruption
    assert not (d / "json").exists()                       # per-doc text only

    again = run_decode(project, workers=4)                 # idempotent second parallel pass
    assert again.skipped == n
    assert len(list(d.glob("*.md"))) == n


def test_decode_then_ingest_composes(project):
    """The two stages in sequence, which is how the pipeline runs them: decode commits the text,
    ingest reads it and builds the notes."""
    n = _corpus(project)
    run_decode(project, workers=1)
    report = run_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1)
    assert report.ok == n
    store = project.open_store()
    try:
        assert all(store.has_notes_for_doc(did) for did in store.dumped_docs())
    finally:
        store.close()


# ---------------------------------------------------------------- the decode cache key

@pytest.mark.parametrize("workers", [1, 4])
def test_changed_in_place_redecodes(project, workers):
    """Bytes changed under an unchanged path (same doc_id) re-decode, via the content hash."""
    n = _corpus(project)
    run_decode(project, workers=workers)
    write_doc(project.sources_dir, "poster-00.md", "TRIAL-0 hazard ratio 0.91 REVISED body text.")

    again = run_decode(project, workers=workers)
    assert again.ok == 1 and again.skipped == n - 1
    txts = [p.read_text() for p in _dump(project).glob("*.md")]
    assert any("REVISED" in t for t in txts)          # the artefact tracks the new bytes


def test_decoder_version_bump_redecodes(project, monkeypatch):
    """A decoder version bump invalidates every artefact that decoder produced."""
    n = _corpus(project)
    run_decode(project, workers=1)

    monkeypatch.setattr(TextDecoder, "decoder_version", "lws.text@2", raising=False)
    again = run_decode(project, workers=1)
    assert again.ok == n and again.skipped == 0


def _dated_article(project):
    """Ingest one dated document classified as `article`, so its row has a date, a genre and a
    non-default authority. Returns its doc_id and that row."""
    write_doc(project.sources_dir, "note-00.md", "TRIAL-0 hazard ratio 0.58 body text. Published on 15 March 2024.")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), genre_llm=FakeGenreLLM("article"), workers=1)
    store = project.open_store()
    try:
        did = next(iter(store.dumped_docs()))
        row = store.get_source(did)
    finally:
        store.close()
    assert row.valid_time is not None and row.genre == "article" and row.authority is Authority.HIGH
    return did, row


def test_a_decoder_bump_re_decode_keeps_date_genre_and_authority(project, monkeypatch):
    """A re-decode of unchanged bytes keeps the date, genre and authority ingest gave the doc.

    Ingest skips a doc whose bytes it already built, so nothing would restore them."""
    did, before = _dated_article(project)

    monkeypatch.setattr(TextDecoder, "decoder_version", "lws.text@2", raising=False)
    assert run_decode(project, workers=1).ok == 1
    store = project.open_store()
    try:
        after = store.get_source(did)
    finally:
        store.close()
    assert after.decoder_version == "lws.text@2"
    assert (after.valid_time, after.genre, after.authority) == (before.valid_time, before.genre, before.authority)


def test_two_re_decodes_that_change_the_text_keep_date_genre_and_authority(project, monkeypatch):
    """Two decoder bumps, each changing the decoded text, with no ingest between: the second still
    keeps the fields, because the bytes are still the ones the notes were built from."""
    from ekg.orchestrate import drivers

    did, before = _dated_article(project)
    real = drivers.decode
    for version in ("lws.text@2", "lws.text@3"):
        monkeypatch.setattr(TextDecoder, "decoder_version", version, raising=False)
        monkeypatch.setattr(drivers, "decode", lambda *a, _v=version, **k: (
            d := real(*a, **k)).model_copy(update={"text": d.text + f"\n{_v}"}))
        assert run_decode(project, workers=1).ok == 1
    after = _row(project, did)
    assert after.decoder_version == "lws.text@3"
    assert (after.valid_time, after.genre, after.authority) == (before.valid_time, before.genre, before.authority)


def test_a_failed_re_decode_keeps_date_genre_and_authority(project, monkeypatch):
    """A re-decode of unchanged bytes that fails keeps the date, genre and authority too. The
    failed doc still has no decode stamp: it was seen, not decoded."""
    did, before = _dated_article(project)

    monkeypatch.setattr(TextDecoder, "decoder_version", "lws.text@2", raising=False)
    from ekg.orchestrate import drivers

    def _boom(*a, **k):
        import subprocess
        raise subprocess.TimeoutExpired(cmd="pdf_tool", timeout=900)

    monkeypatch.setattr(drivers, "decode", _boom)
    assert run_decode(project, workers=1).quarantined == 1
    store = project.open_store()
    try:
        after = store.get_source(did)
    finally:
        store.close()
    assert after.decoded_at is None and after.decoder_version is None
    assert (after.valid_time, after.genre, after.authority) == (before.valid_time, before.genre, before.authority)


def test_a_changed_file_re_decode_drops_the_old_date_genre_and_authority(project):
    """New bytes get nothing from the old row: their own ingest dates and classifies them."""
    did, _ = _dated_article(project)

    write_doc(project.sources_dir, "note-00.md", "TRIAL-0 hazard ratio 0.91 REVISED body text.")
    assert run_decode(project, workers=1).ok == 1
    store = project.open_store()
    try:
        after = store.get_source(did)
    finally:
        store.close()
    assert (after.valid_time, after.genre, after.authority) == (None, None, Authority.LOW)


def _row(project, did):
    store = project.open_store()
    try:
        return store.get_source(did)
    finally:
        store.close()


def test_a_changed_file_gets_its_fields_from_its_own_ingest(project):
    did, _ = _dated_article(project)
    write_doc(project.sources_dir, "note-00.md", "TRIAL-0 hazard ratio 0.91 REVISED. Published on 2 June 2025.")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), genre_llm=FakeGenreLLM("article"), workers=1)
    after = _row(project, did)
    assert (after.valid_time.start.isoformat(), after.genre, after.authority) == ("2025-06-02", "article",
                                                                                 Authority.HIGH)


def test_a_store_wiped_by_an_older_re_decode_is_repaired_by_redate(project):
    """The 11-05 case: an older sage re-decoded unchanged bytes and wrote a row with no date, no
    genre and the default authority. `redate --apply` restores all three with no model call."""
    from ekg.temporal.redate import redate

    did, before = _dated_article(project)
    store = project.open_store()
    try:
        store.add_source(before.model_copy(update={"valid_time": None, "genre": None,
                                                   "authority": Authority.LOW}))
        rep = redate(store, project.profile, project.sources_dir, apply=True)
    finally:
        store.close()
    assert rep.genre_from_journal == 1 and rep.authority_changed == 1
    after = _row(project, did)
    assert (after.valid_time.start, after.genre, after.authority) == (before.valid_time.start, before.genre,
                                                                      before.authority)


def test_changed_bytes_changed_back_without_an_ingest_are_repaired_by_redate(project):
    """A -> B -> A with no ingest between. Decoding B drops the fields (B was never ingested), so
    decoding A again has none to keep; ingest skips A, the bytes it was built from. `redate
    --apply` restores them from the stored candidates and the classify record."""
    from ekg.temporal.redate import redate

    did, before = _dated_article(project)
    original = (project.sources_dir / "note-00.md").read_text()
    write_doc(project.sources_dir, "note-00.md", "TRIAL-0 hazard ratio 0.91 REVISED body text.")
    run_decode(project, workers=1)
    write_doc(project.sources_dir, "note-00.md", original)
    assert run_decode(project, workers=1).ok == 1
    assert _row(project, did).genre is None
    store = project.open_store()
    try:
        redate(store, project.profile, project.sources_dir, apply=True)
    finally:
        store.close()
    after = _row(project, did)
    assert (after.valid_time.start, after.genre, after.authority) == (before.valid_time.start, before.genre,
                                                                      before.authority)


def test_deleted_txt_redecodes(project):
    """The artefact is the completion signal: delete it and the doc re-decodes even though
    its `dump_text` journal row still says OK."""
    n = _corpus(project)
    run_decode(project, workers=1)
    gone = sorted(_dump(project).glob("*.md"))[0]
    gone.unlink()

    again = run_decode(project, workers=1)
    assert again.ok == 1 and again.skipped == n - 1
    assert gone.exists()


@pytest.mark.parametrize("workers", [1, 4])
def test_decode_resume_survives_a_wiped_journal(project, workers):
    """Decode resume does not depend on the journal, which is an audit log only."""
    n = _corpus(project)
    run_decode(project, workers=workers)
    store = project.open_store()
    try:
        store._conn.execute("DELETE FROM journal")
        store._conn.commit()
    finally:
        store.close()

    again = run_decode(project, workers=workers)
    assert again.skipped == n and again.ok == 0


# ------------------------------------------------------------------------ text format
def _recorded(project):
    store = project.open_store()
    try:
        return store.get_artefact(artefact.TEXT_DIRNAME)
    finally:
        store.close()


def test_to_txt_writes_the_same_bytes_as_txt_and_the_store_keeps_that_format(project):
    """`--to-txt` writes `<doc_id>.txt` under `decoded_text/txt/`; a later pass without the flag
    tops up the same directory in the same format."""
    _corpus(project, 2)
    run_decode(project, workers=1, to_txt=True)
    txt = artefact.text_dir(project.data_dir, "txt")
    assert len(list(txt.glob("*.txt"))) == 2 and not artefact.text_dir(project.data_dir).exists()
    assert _recorded(project) == str(txt)

    write_doc(project.sources_dir, "poster-09.md", "TRIAL-9 hazard ratio 0.58 body text.")
    report = run_decode(project, workers=1)
    assert report.ok == 1 and report.skipped == 2
    assert len(list(txt.glob("*.txt"))) == 3
    assert run_ingest(project, extract_llm=FakeExtractLLM(_NOTE)).ok == 3


def test_to_txt_on_a_markdown_store_is_refused(project, monkeypatch, capsys):
    _corpus(project, 2)
    run_decode(project, workers=1)
    with pytest.raises(artefact.TextFormatConflict, match="markdown"):
        run_decode(project, workers=1, to_txt=True)

    from ekg.cli import main
    monkeypatch.setenv("EKG_PROJECT_T_SOURCES", str(project.sources_dir))
    monkeypatch.setenv("EKG_PROJECT_T_DATA", str(project.data_dir))
    for argv in (["decode", "--project", "t", "--to-txt"],
                 ["run", "--project", "t", "--through", "decode", "--to-txt"]):
        assert main(argv) == 4                       # EXIT_CONFIG
        assert "--to-txt" in capsys.readouterr().err
    assert not artefact.text_dir(project.data_dir, "txt").exists()


def _to_legacy_layout(project):
    """Rewrite a fresh md decode into the legacy layout: flat `decoded_text/<id>.txt`."""
    md, flat = artefact.text_dir(project.data_dir), artefact.legacy_text_dir(project.data_dir)
    for p in md.glob("*.md"):
        p.rename(flat / f"{p.stem}.txt")
    md.rmdir()
    return flat


@pytest.mark.parametrize("row", ["recorded", "none"])
def test_a_legacy_flat_store_keeps_its_txt_layout(project, row):
    """A legacy store (flat `decoded_text/` recorded, or no `artefacts` row) keeps its layout.

    Decode tops up flat `.txt` files there, also when `--out` names the same root, and ingest
    reads them with no re-decode.
    """
    _corpus(project, 2)
    run_decode(project, workers=1)
    flat = _to_legacy_layout(project)
    store = project.open_store()
    try:
        if row == "recorded":
            store.set_artefact(artefact.TEXT_DIRNAME, flat)
        else:
            store._conn.execute("DELETE FROM artefacts")
        store._conn.commit()
    finally:
        store.close()

    write_doc(project.sources_dir, "poster-09.md", "TRIAL-9 hazard ratio 0.58 body text.")
    report = run_decode(project, out=str(project.data_dir), workers=1)
    assert report.ok == 1 and report.skipped == 2
    assert len(list(flat.glob("*.txt"))) == 3 and not artefact.text_dir(project.data_dir).exists()
    assert _recorded(project) == str(flat)
    assert run_ingest(project, extract_llm=FakeExtractLLM(_NOTE)).ok == 3


def test_decode_text_root_rules(tmp_path):
    md, txt, flat = (str(artefact.text_dir(tmp_path, "md")), str(artefact.text_dir(tmp_path, "txt")),
                     str(artefact.legacy_text_dir(tmp_path)))
    r = artefact.decode_text_root
    assert r(None, None, tmp_path) == artefact.text_dir(tmp_path)              # new store: md
    assert r(None, None, tmp_path, to_txt=True) == artefact.text_dir(tmp_path, "txt")
    assert r(txt, None, tmp_path) == artefact.text_dir(tmp_path, "txt")        # keeps its format
    assert r(flat, str(tmp_path), tmp_path, to_txt=True) == artefact.legacy_text_dir(tmp_path)
    other = tmp_path / "other"
    assert r(txt, str(other), tmp_path) == artefact.text_dir(other, "txt")     # new root, same fmt
    assert r(flat, str(other), tmp_path) == artefact.text_dir(other, "txt")
    with pytest.raises(artefact.TextFormatConflict):
        r(md, None, tmp_path, to_txt=True)
    assert [artefact.text_format(p) for p in (md, txt, flat)] == ["md", "txt", "txt"]
