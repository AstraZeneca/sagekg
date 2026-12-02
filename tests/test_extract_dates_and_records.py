"""Extraction: a date about the subject is not a candidate for the document's own date, numbers
and dates stay in the document's form, and every later part of a long document is told how the
document opens."""

from __future__ import annotations

import json

from ekg.core import DocFormat, Source
from ekg.decode import DecodedDocument
from ekg.extract import llm_extractor as lx
from ekg.temporal import candidates_from_llm_dates


def test_a_subject_date_does_not_date_the_document():
    text = "Last updated 2020-01-23. The study started on 2015-11-04."
    raw = [{"quote": "2020-01-23", "year": 2020, "month": 1, "day": 23, "role": "updated_at", "scope": "document"},
           {"quote": "2015-11-04", "year": 2015, "month": 11, "day": 4, "role": "event_date", "scope": "subject"},
           {"quote": "2015-11-04", "year": 2015, "month": 11, "day": 4, "role": "event_date"}]
    got = candidates_from_llm_dates(raw, text=text)
    assert [(c.start.year, c.role.value) for c in got] == [(2020, "updated_at"), (2015, "event_date")]


def test_the_prompt_keeps_numbers_and_dates_in_source_form_and_asks_for_scope():
    sysp = lx._EXTRACT_SYSTEM
    assert "write all numbers into the sentence" not in sysp
    assert "never spelled out in words" in sysp
    assert '"scope"' not in sysp and 'scope ("document"' in sysp and '"subject" for every date' in sysp


class _Capture:
    def __init__(self):
        self.prompts = []

    def extract(self, system, prompt, *, tier):
        self.prompts.append(prompt)
        return json.dumps({"notes": [], "dates": []})


def test_later_parts_are_told_how_the_document_opens(oncology, monkeypatch):
    monkeypatch.setenv("EKG_EXTRACT_WINDOW_CHARS", "1000")
    text = "APPLICATION ABC123 summary.\n\n" + ("\n\n".join(f"Entry {i}: filed 2020-01-{i:02d}." * 8
                                                           for i in range(1, 9)))
    src = Source(doc_id="d", filename="d.txt", rel_path="d.txt", content_hash="d", format=DocFormat.TXT)
    spec = lx.ExtractorSpec(genre="g", prompt="Extract.", entity_types=("drug",), model_tier="EXTRACT")
    cap = _Capture()
    lx.LlmExtractor(spec, cap).extract(DecodedDocument(source=src, text=text), oncology)
    assert len(cap.prompts) > 1
    assert "How the document opens" not in cap.prompts[0]
    assert all("How the document opens" in p and "APPLICATION ABC123" in p for p in cap.prompts[1:])
