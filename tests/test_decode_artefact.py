"""The decoded-text artefact (`ekg/decode/artefact.py`): what decode commits and how a later
stage reads it back.

* Units are recomputed, never stored: `Decoder.units(text)` is shared by `decode()` and
  `load_decoded()`, so a loaded document matches a fresh one.
* The text root is recorded in the store (`artefacts` row `decoded_text`) by the stage that
  writes it.
"""

from __future__ import annotations

from ekg.core.enums import DocFormat
from ekg.decode import artefact, decode, get_decoder
from ekg.decode.formats import (DocxDecoder, ImageDecoder, PdfDecoder, PptxDecoder,
                               SpreadsheetDecoder)
from ekg.orchestrate import run_decode, run_ingest

from _fakes import FakeExtractLLM, write_doc

_NOTE = [{"body": "TRIAL-X OS HR 0.58.", "page": 1,
          "entity_refs": [{"surface": "TRIAL-X", "entity_type": "trial"}]}]


def test_load_decoded_reproduces_the_decoded_document(project, tmp_path):
    """Round-trip: decode -> write the artefact -> load it back. Same text, same units."""
    write_doc(project.sources_dir, "poster-00.md", "# TRIAL-0\n\nhazard ratio 0.58 body text.\n")
    fresh = decode(project.sources_dir / "poster-00.md", sources_dir=project.sources_dir)

    artefact.write_doc(tmp_path, fresh.source.doc_id, fresh)
    loaded = artefact.load_decoded(fresh.source, tmp_path)

    assert loaded.text == fresh.text
    assert [(u.kind, u.index, u.name, u.text) for u in loaded.units] == \
           [(u.kind, u.index, u.name, u.text) for u in fresh.units]


def test_text_unit_is_not_stripped(project):
    """TXT/MD/HTML and JSON keep the text verbatim (unstripped) as their one document unit."""
    raw = "\n  TRIAL-0 hazard ratio 0.58.  \n\n"
    write_doc(project.sources_dir, "poster-00.md", raw)
    d = decode(project.sources_dir / "poster-00.md", sources_dir=project.sources_dir)
    assert len(d.units) == 1 and d.units[0].kind == "document"
    assert d.units[0].text == d.text == raw


def test_marker_formats_recompute_their_loci():
    """Each format's loci (page, slide, sheet) are recomputed from the text markers alone."""
    pdf = "<!-- pdf-page: 1 -->\nfirst page\n<!-- pdf-page: 2 -->\nsecond page\n"
    assert [(u.kind, u.index, u.text) for u in PdfDecoder().units(pdf)] == \
           [("page", 1, "first page"), ("page", 2, "second page")]
    assert [(u.kind, u.index) for u in ImageDecoder().units(pdf)] == [("page", 1), ("page", 2)]

    pptx = "<!-- pptx-slide: 3 -->\nslide body\n"
    assert [(u.kind, u.index, u.text) for u in PptxDecoder().units(pptx)] == \
           [("slide", 3, "slide body")]

    xlsx = "## Efficacy\nrow one\n\n## Safety\nrow two\n"
    assert [(u.kind, u.name, u.text) for u in SpreadsheetDecoder().units(xlsx)] == \
           [("sheet", "Efficacy", "row one"), ("sheet", "Safety", "row two")]

    # DOCX has no sub-document locus: one stripped whole-document unit.
    docx = "  memo body  \n"
    assert [(u.kind, u.text) for u in DocxDecoder().units(docx)] == [("document", "memo body")]

    # No marker at all (a born-digital PDF whose tool emitted none) still yields one unit, so
    # `load_decoded` never returns an empty unit list.
    assert [u.kind for u in PdfDecoder().units("plain text, no markers")] == ["document"]


def test_every_format_has_a_units_definition():
    """Every format's decoder defines `units()`, which `load_decoded` calls."""
    for fmt in DocFormat:
        assert callable(getattr(get_decoder(fmt), "units", None)), fmt


def test_decode_records_the_text_root(project):
    """Decode records the text root in the store, where ingest and lint look it up."""
    write_doc(project.sources_dir, "poster-00.md", "TRIAL-0 hazard ratio 0.58 body text.")
    run_decode(project, workers=1)
    store = project.open_store()
    try:
        assert store.get_artefact("decoded_text") == str(artefact.text_dir(project.data_dir))
    finally:
        store.close()


def test_recorded_text_root_follows_the_override(project, tmp_path):
    """With `--out DIR`, the recorded text root is DIR, not the project data dir."""
    write_doc(project.sources_dir, "poster-00.md", "TRIAL-0 hazard ratio 0.58 body text.")
    target = tmp_path / "durable"
    run_decode(project, out=str(target), workers=4)
    store = project.open_store()
    try:
        assert store.get_artefact("decoded_text") == str(artefact.text_dir(target))
    finally:
        store.close()


def test_ingest_records_no_text_root(project):
    """Ingest does not record the text root; only decode, which writes the text, does."""
    write_doc(project.sources_dir, "poster-00.md", "TRIAL-0 hazard ratio 0.58 body text.")
    run_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1)
    store = project.open_store()
    try:
        assert store.get_artefact("decoded_text") is None
    finally:
        store.close()
