"""Real fakes + tiny builders for the test suite (no mocking/patching).

The LLM seams are injected, so a "fake" here is a real object with deterministic
behavior — never a mock/patch. Sample documents are tiny real files.
"""

from __future__ import annotations

import json
from pathlib import Path

from ekg.core import DocFormat, Source
from ekg.decode.types import DecodedDocument, DecodedUnit


def decode_and_ingest(project, paths=None, **kw):
    """Run `decode` then `ingest` on the project and return the ingest report.

    `ingest` never decodes, so a test that ingests a corpus pairs the two stages here. A test
    about decoding calls `run_decode` directly. `decode_workers` (default 1) is separate from
    `workers` so the decode half stays serial.
    """
    from ekg.orchestrate import run_decode, run_ingest

    store = kw.get("store")
    run_decode(project, paths, store=store, workers=kw.pop("decode_workers", 1),
               use_ocr=kw.pop("use_ocr", True), decode_timeout=kw.pop("decode_timeout", 600.0),
               run_label=kw.get("run_label"))
    return run_ingest(project, paths, **kw)


class FakeExtractLLM:
    """An EXTRACT seam returning canned prose notes."""

    def __init__(self, notes: list[dict]) -> None:
        self._notes = notes
        self.system = ""   # what the last call was told, so a test can assert the contract
        self.prompt = ""

    def extract(self, system: str, prompt: str, *, tier: str) -> str:
        self.system, self.prompt = system, prompt
        return json.dumps({"notes": self._notes})


class FakeGenreLLM:
    """A CLASSIFY fallback that always returns a fixed genre."""

    def __init__(self, genre: str, confidence: float = 0.9) -> None:
        self._genre, self._conf = genre, confidence

    def classify(self, text: str, genres: list[str], **kw) -> tuple[str, float]:
        return self._genre, self._conf


class ContextAdjudicator:
    """A RESOLVE adjudicator that picks a candidate by a context keyword map, and
    optionally expands a surface via a lookup map (no live LLM in tests)."""

    def __init__(self, keyword_to_id: dict[str, str],
                 expansions: dict[str, str] | None = None) -> None:
        self._map = keyword_to_id
        self._expansions = expansions or {}

    def disambiguate(self, surface, entity_type, candidates, context):
        # candidates are (entity_id, label) pairs; match on the ids.
        ids = {cid for cid, _ in candidates}
        ctx = " ".join(context).lower()
        for kw, eid in self._map.items():
            if kw in ctx and eid in ids:
                return eid
        return None

    def expand(self, surface, entity_type, note_text=None):
        return self._expansions.get(surface)


def write_doc(src_dir: Path, name: str, text: str) -> Path:
    p = Path(src_dir) / name
    p.write_text(text, encoding="utf-8")
    return p


def decoded_table(doc_id: str, sheet: str, markdown: str) -> DecodedDocument:
    """Build a decoded spreadsheet doc (for the tracker extractor)."""
    src = Source(
        doc_id=doc_id, filename=f"{doc_id}.xlsx", rel_path=f"{doc_id}.xlsx",
        content_hash=doc_id, format=DocFormat.XLSX,
    )
    return DecodedDocument(
        source=src, text=markdown, units=[DecodedUnit(kind="sheet", name=sheet, text=markdown)]
    )
