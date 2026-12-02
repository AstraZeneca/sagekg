"""The name inventory: every name a document contains, kept apart from its notes."""

from __future__ import annotations

import json

import pytest

from _fakes import decode_and_ingest, write_doc
from ekg.names import NameMention, Relationship, valid_names

TYPES = ("trial", "drug", "conference")


def _name(surface, *, type_="trial", quote=None, rel="mention", **kw):
    return {"surface": surface, "entity_type": type_, "relationship": rel,
            "quote": quote or surface, **kw}


# ------------------------------------------------------------------ what the text supports

def test_a_name_the_text_supports_is_kept_with_its_locator():
    text = "<!-- pptx-slide: 3 -->\nPresented at ESMO 2026\nTRIAL-1 met its endpoint."
    names, dropped = valid_names(
        [_name("ESMO", type_="conference", quote="Presented at ESMO 2026", rel="direct",
               year=2026, year_quote="ESMO 2026")],
        text=text, path="decks/esmo.pptx", entity_types=TYPES)
    assert dropped == 0
    (m,) = names
    assert (m.surface, m.year, m.slide, m.relationship) == ("ESMO", 2026, 3, Relationship.DIRECT)


@pytest.mark.parametrize("item", [
    _name("TRIAL-9"),                                  # not in the text
    _name("TRIAL-1", type_="sponsor"),                 # a type the profile does not declare
    _name("TRIAL-1", quote="met its endpoint"),        # the surface is not in its quote
    "not an object",
    {"surface": "TRIAL-1"},                            # no type, no quote
])
def test_a_name_the_text_does_not_support_is_dropped(item):
    names, dropped = valid_names([item], text="TRIAL-1 met its endpoint.", path="a.md",
                                 entity_types=TYPES)
    assert names == [] and dropped == 1


def test_a_year_without_its_own_words_is_cleared_and_the_name_kept():
    names, _ = valid_names([_name("TRIAL-1", year=2031, year_quote="2031")],
                           text="TRIAL-1 met its endpoint.", path="a.md", entity_types=TYPES)
    assert names[0].year is None and names[0].year_quote is None


def test_a_full_name_the_text_does_not_spell_out_falls_back_to_the_surface():
    names, _ = valid_names([_name("ESMO", type_="conference", canonical_name="European Society")],
                           text="See ESMO.", path="a.md", entity_types=TYPES)
    assert names[0].canonical_name == "ESMO"


def test_a_path_quote_is_checked_against_the_path():
    names, dropped = valid_names(
        [_name("ASCO", type_="conference", quote="ASCO 2025", evidence_kind="path")],
        text="no names here", path="ASCO 2025/poster.pdf", entity_types=TYPES)
    assert dropped == 0 and names[0].evidence_kind.value == "path"


# ------------------------------------------------------------------ ingest keeps them

class _NamesLLM:
    """An EXTRACT seam returning canned notes and names."""

    def __init__(self, notes, names):
        self.notes, self.names = notes, names

    def extract(self, system, prompt, *, tier):
        return json.dumps({"notes": self.notes, "names": self.names})


_NOTE = [{"body": "TRIAL-1 met its endpoint.", "page": 1,
          "entity_refs": [{"surface": "TRIAL-1", "entity_type": "trial"}]}]


def _doc_id(project, name):
    from ekg.decode.source import _stable_doc_id
    return _stable_doc_id(name)


@pytest.mark.parametrize("workers", [1, 3])
def test_ingest_stores_the_names_with_the_notes(project, workers):
    write_doc(project.sources_dir, "poster-p.md", "TRIAL-1 met its endpoint. See also TRIAL-7.")
    llm = _NamesLLM(_NOTE, [_name("TRIAL-1"), _name("TRIAL-7", quote="See also TRIAL-7")])
    report = decode_and_ingest(project, extract_llm=llm, workers=workers)
    assert report.ok == 1
    store = project.open_store()
    try:
        doc = _doc_id(project, "poster-p.md")
        assert {m["surface"] for m in store.inventory_mentions(doc)} == {"TRIAL-1", "TRIAL-7"}
        row = store.inventory_row(doc)
        assert row["status"] == "complete" and row["content_hash"] == store.get_source(doc).content_hash
    finally:
        store.close()


@pytest.mark.parametrize("workers", [1, 3])
def test_a_document_with_names_and_no_notes_keeps_its_names(project, workers):
    write_doc(project.sources_dir, "poster-title.md", "ESMO Congress 2026")
    llm = _NamesLLM([], [_name("ESMO", type_="conference", quote="ESMO Congress 2026")])
    report = decode_and_ingest(project, extract_llm=llm, workers=workers)
    assert report.quarantined == 1                     # still empty_extract, retried next run
    store = project.open_store()
    try:
        assert [m["surface"] for m in store.inventory_mentions(_doc_id(project, "poster-title.md"))] == ["ESMO"]
    finally:
        store.close()


def test_a_reply_with_no_names_field_still_ingests(project):
    from _fakes import FakeExtractLLM
    write_doc(project.sources_dir, "poster-p.md", "TRIAL-1 met its endpoint.")
    assert decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE)).ok == 1
    store = project.open_store()
    try:
        doc = _doc_id(project, "poster-p.md")
        assert store.inventory_row(doc)["status"] == "complete"
        assert store.inventory_mentions(doc) == []
    finally:
        store.close()


def test_ingest_rebuild_and_purge_clear_the_names(project):
    write_doc(project.sources_dir, "poster-p.md", "TRIAL-1 met its endpoint.")
    decode_and_ingest(project, extract_llm=_NamesLLM(_NOTE, [_name("TRIAL-1")]))
    store = project.open_store()
    try:
        doc = _doc_id(project, "poster-p.md")
        store.reset_ingest([doc])
        assert store.inventory_row(doc) is None and store.inventory_mentions(doc) == []
    finally:
        store.close()
    decode_and_ingest(project, extract_llm=_NamesLLM(_NOTE, [_name("TRIAL-1")]))
    store = project.open_store()
    try:
        store.purge_source(doc)
        assert store.inventory_row(doc) is None and store.inventory_mentions(doc) == []
    finally:
        store.close()


# ------------------------------------------------------------------ lint fills a build made before

class _BackfillLLM:
    def __init__(self, names, fail_for=()):
        self.names, self.fail_for, self.calls = names, set(fail_for), 0

    def extract(self, system, prompt, *, tier):
        self.calls += 1
        assert '{"names": [...]}' in system and "PROSE NOTES" not in system
        if any(f in prompt for f in self.fail_for):
            return "not json"
        return json.dumps({"names": [n for n in self.names if n["quote"] in prompt]})


def _built(project, docs):
    for name, text in docs.items():
        write_doc(project.sources_dir, name, text)
    from _fakes import FakeExtractLLM
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE))
    # A build from before the fix: its documents have no names yet.
    store = project.open_store()
    try:
        for t in ("source_inventory_mentions", "source_inventory_documents"):
            store._conn.execute(f"DELETE FROM {t}")
        store._conn.commit()
    finally:
        store.close()


def _fill(project, llm, **kw):
    from ekg.names.fill import fill_names
    store = project.open_store()
    try:
        return fill_names(store, project, llm, **kw)
    finally:
        store.close()


def test_the_fill_reads_names_and_leaves_the_notes_alone(project):
    _built(project, {"poster-a.md": "TRIAL-1 met its endpoint.", "poster-b.md": "TRIAL-1 met its endpoint at ESMO 2026."})
    store = project.open_store()
    notes_before = len(store.query(tier="primary"))
    store.close()
    llm = _BackfillLLM([_name("TRIAL-1"), _name("ESMO", type_="conference", quote="ESMO 2026")])
    report = _fill(project, llm, workers=2)
    assert (report.filled, report.failed) == (2, 0)
    store = project.open_store()
    try:
        assert {m["surface"] for m in store.inventory_mentions(_doc_id(project, "poster-b.md"))} == {"TRIAL-1", "ESMO"}
        assert len(store.query(tier="primary")) == notes_before
    finally:
        store.close()
    assert _fill(project, llm).filled == 0             # nothing is read twice


def test_the_fill_records_a_bad_reply_and_goes_on(project):
    _built(project, {"poster-a.md": "TRIAL-1 met its endpoint.", "poster-b.md": "BROKEN TRIAL-1 met its endpoint."})
    report = _fill(project, _BackfillLLM([_name("TRIAL-1")], fail_for=["BROKEN"]))
    assert (report.filled, report.failed) == (1, 1)
    store = project.open_store()
    try:
        assert store.inventory_row(_doc_id(project, "poster-b.md"))["status"] == "failed"
    finally:
        store.close()
    # The next lint tries the failed document again.
    assert _fill(project, _BackfillLLM([_name("TRIAL-1")])).filled == 1


def test_the_fill_records_changed_text_as_unreadable(project):
    from ekg.decode import artefact
    _built(project, {"poster-a.md": "TRIAL-1 met its endpoint."})
    store = project.open_store()
    root = artefact.recorded_text_root(store, project.data_dir)
    store.close()
    doc = _doc_id(project, "poster-a.md")
    artefact.write_txt(root, doc, "other text")
    assert _fill(project, _BackfillLLM([])).unreadable == 1


def test_the_name_payload_is_the_stored_contract():
    m = NameMention.model_validate(_name("TRIAL-1", canonical_name="TRIAL-1"))
    assert set(m.model_dump()) >= {"surface", "entity_type", "canonical_name", "relationship",
                                  "quote", "evidence_kind", "year", "page", "slide", "sheet"}


def test_a_rebound_document_keeps_its_names(project):
    write_doc(project.sources_dir, "poster-p.md", "TRIAL-1 met its endpoint.")
    decode_and_ingest(project, extract_llm=_NamesLLM(_NOTE, [_name("TRIAL-1")]))
    store = project.open_store()
    try:
        old = _doc_id(project, "poster-p.md")
        src = store.get_source(old)
        moved = src.model_copy(update={"doc_id": _doc_id(project, "moved/poster-p.md"),
                                       "rel_path": "moved/poster-p.md"})
        store.rebind_doc(old, moved)
        assert store.inventory_row(old) is None
        row = store.inventory_row(moved.doc_id)
        assert row["rel_path"] == "moved/poster-p.md"
        assert [m["surface"] for m in store.inventory_mentions(moved.doc_id)] == ["TRIAL-1"]
    finally:
        store.close()


def test_lint_finds_and_fills_missing_names(project):
    from ekg.lint import run_lint
    _built(project, {"poster-a.md": "TRIAL-1 met its endpoint."})
    llm = _BackfillLLM([_name("TRIAL-1")])
    swept = run_lint(project, fix=False)
    assert swept.findings.missing_names == 1 and swept.names_filled == 0
    report = run_lint(project, names_llm=llm)
    assert report.names_filled == 1 and "names 1" in report.coverage()
    assert run_lint(project, fix=False).findings.missing_names == 0


def _long_doc(*paragraphs):
    """A document of blank-line-separated paragraphs, each read as its own window at 1,000 chars."""
    return "\n\n".join(p + " " + "filler " * 120 for p in paragraphs)


def test_a_long_document_keeps_the_names_of_its_readable_windows(project, monkeypatch):
    """One window whose reply never parses is skipped; the document keeps the other windows'
    names, is complete, and its row notes the skipped window. Windows run on several workers."""
    monkeypatch.setenv("EKG_EXTRACT_WINDOW_CHARS", "1000")
    _built(project, {"db.md": _long_doc("TRIAL-1 met its endpoint.", "BROKEN row.",
                                        "TRIAL-2 met its endpoint.")})
    llm = _BackfillLLM([_name("TRIAL-1"), _name("TRIAL-2")], fail_for=["BROKEN"])
    report = _fill(project, llm, workers=3)
    assert (report.filled, report.failed, report.skipped_windows) == (1, 0, 1)
    store = project.open_store()
    try:
        doc = _doc_id(project, "db.md")
        assert [m["surface"] for m in store.inventory_mentions(doc)] == ["TRIAL-1", "TRIAL-2"]
        row = store.inventory_row(doc)
        assert row["status"] == "complete" and "1 of 3 window(s) skipped" in row["error"]
    finally:
        store.close()


def test_a_document_none_of_whose_windows_parse_still_fails(project, monkeypatch):
    monkeypatch.setenv("EKG_EXTRACT_WINDOW_CHARS", "1000")
    _built(project, {"db.md": _long_doc("BROKEN one.", "BROKEN two.")})
    report = _fill(project, _BackfillLLM([], fail_for=["BROKEN"]), workers=2)
    assert (report.filled, report.failed) == (0, 1)
