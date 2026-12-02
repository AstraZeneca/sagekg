"""A long document is extracted part by part, split at the decoders' unit markers."""

from __future__ import annotations

import json

from ekg.core import DocFormat, Source
from ekg.decode.types import DecodedDocument
from ekg.extract.base import ExtractorSpec
from ekg.extract.llm_extractor import LlmExtractor, split_windows
from ekg.profiles import get_profile


def _slides(n, chars=900):
    return "".join(f"<!-- pptx-slide: {i} -->\nSlide {i}. " + "x" * chars + "\n" for i in range(1, n + 1))


def test_text_that_fits_is_one_part():
    assert split_windows("short text", 1_000) == [("short text", "", {})]


def test_parts_break_at_markers_and_name_what_they_cover():
    parts = split_windows(_slides(10), 2_000)
    assert len(parts) == 5 and "".join(p for p, _, _ in parts) == _slides(10)
    assert [lab for _, lab, _ in parts][:2] == ["slides 1-2", "slides 3-4"]
    assert parts[1][2] == {"slide": 3}
    for p, _, _ in parts:
        assert p.startswith("<!-- pptx-slide:"), "a part starts on a unit boundary"


def test_pages_and_sheets_are_named_too():
    pages = "".join(f"<!-- pdf-page: {i} -->\n" + "y" * 600 + "\n" for i in (1, 2, 3))
    assert split_windows(pages, 700)[2][1:] == ("pages 3", {"page": 3})
    sheets = "".join(f"<!-- xlsx-sheet: {s} -->\n" + "z" * 600 + "\n" for s in ("Data", "Notes"))
    assert split_windows(sheets, 700)[1][2] == {"sheet": "Notes"}


def test_unmarked_text_breaks_at_blank_lines_and_a_huge_unit_is_cut():
    text = "\n\n".join("para " + "w" * 500 for _ in range(6))
    parts = split_windows(text, 1_200)
    assert "".join(p for p, _, _ in parts) == text and all(len(p) <= 1_200 for p, _, _ in parts)
    huge = split_windows("q" * 5_000, 1_000)
    assert [len(p) for p, _, _ in huge] == [1_000] * 5


class _PartLLM:
    """Answers each part with one note naming no locus, and one dated note."""

    def __init__(self):
        self.prompts = []

    def extract(self, system, prompt, *, tier):
        self.prompts.append(prompt)
        k = len(self.prompts)
        return json.dumps({"notes": [{"body": f"fact from call {k}"}],
                           "dates": [{"source": "text", "year": 2024, "role": "event"}]})


def _extract(text, monkeypatch, window=None):
    if window:
        monkeypatch.setenv("EKG_EXTRACT_WINDOW_CHARS", str(window))
    profile = get_profile("pharma")
    llm = _PartLLM()
    spec = ExtractorSpec(genre="deck", prompt="Extract the facts.", entity_types=profile.entity_types)
    decoded = DecodedDocument(source=Source(doc_id="d1", filename="deck.pptx", rel_path="deck.pptx",
                                            content_hash="h", format=DocFormat.PPTX), text=text)
    return LlmExtractor(spec, llm).extract(decoded, profile), llm


def test_a_long_document_is_read_part_by_part(monkeypatch):
    res, llm = _extract(_slides(10), monkeypatch, window=2_000)
    assert len(llm.prompts) == 5
    assert "This is part 2 of 5 of the document (slides 3-4)" in llm.prompts[1]
    assert [n.body for n in res.nodes] == [f"fact from call {k}" for k in range(1, 6)]
    assert [n.node_id for n in res.nodes] == [f"d1:n{i}" for i in range(5)], "numbered in reading order"
    assert [n.source_provenance.slide for n in res.nodes] == [1, 3, 5, 7, 9], \
        "a note naming no locus gets its part's first slide, not the document's"
    assert len(res.raw_dates) == 5


def test_a_document_that_fits_is_one_call_with_the_same_prompt(monkeypatch):
    res, llm = _extract(_slides(2), monkeypatch)
    assert len(llm.prompts) == 1 and "Document:\n<!-- pptx-slide: 1 -->" in llm.prompts[0]
    assert "This is part" not in llm.prompts[0]
