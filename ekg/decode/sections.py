"""Backfill slide titles onto PPTX notes that lack one.

`lint` reads each deck's decoded text, takes each slide's title as the decoder does
(`DecodedUnit.section`, `extract.base._note_locus`), and writes it onto that slide's notes and their
search cards. No model call; no note version changes. A deck whose decoded text changed since
extraction is left for its next extraction."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ..core.enums import DocFormat
from . import artefact

_log = logging.getLogger(__name__)


@dataclass
class SectionsScan:
    #: doc_id -> {node_id: the section it should carry}, for the notes that differ
    changes: dict[str, dict[str, str | None]] = field(default_factory=dict)
    text_missing: int = 0     # decks with no decoded text to read titles from

    @property
    def notes(self) -> int:
        return sum(len(c) for c in self.changes.values())


def scan(store, data_dir) -> SectionsScan:
    """The notes of PPTX documents whose section does not match their decoded text."""
    out = SectionsScan()
    text_root = artefact.recorded_text_root(store, data_dir)
    for doc_id in store.list_source_ids():
        source = store.get_source(doc_id)
        if source is None or source.format is not DocFormat.PPTX:
            continue
        notes = store.note_sections(doc_id)
        if not notes:
            continue
        if any(h is not None and source.text_hash is not None and h != source.text_hash
               for *_, h in notes):
            continue            # read from other text: the next extraction gives them titles
        try:
            decoded = artefact.load_decoded(source, text_root) if text_root is not None else None
        except artefact.ArtefactMissing:
            decoded = None
        if decoded is None:
            out.text_missing += 1
            continue
        titles = {u.index: u.section for u in decoded.units if u.kind == "slide"}
        diff = {nid: titles.get(slide) for nid, slide, section, _h in notes
                if slide is not None and titles.get(slide) != section}
        if diff:
            out.changes[doc_id] = diff
    return out


def fill(store, found: SectionsScan) -> int:
    """Write the sections `scan` found; returns how many notes changed."""
    for doc_id, diff in found.changes.items():
        store.set_note_sections(doc_id, diff)
    return found.notes
