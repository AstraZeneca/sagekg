"""A document's subject: the entity a record is about, read from how the document opens.

A claim is built from the notes anchored on its entity, and a note's anchor is its first resolved
mention. A note that names no entity ("the overall status is recruiting") or names one only by its
kind ("the trial") then anchors nowhere, or on an entity that gathers every record's notes. Such a
note belongs to its document's subject.

A record states its own identifier first. So a document's subject is the entity named by the first
record-shaped identifier in its opening (at least two letters and four digits, no spaces), when
that identifier names exactly one entity the store knows. Without such an identifier, or when it
names none or several, the document has no subject and its notes keep their own anchors. No model
call; the subjects are recomputed by every claims run, so they follow the current entities.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from ..classify.classify import strip_decoder_annotations
from ..core import identifier_tokens
from ..decode import artefact

_log = logging.getLogger(__name__)

#: How much of a document's text counts as its opening.
OPENING_CHARS = 1500
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_DIGIT = re.compile(r"\d")
#: Words that only point at a thing: "the trial", "this study".
_DETERMINERS = frozenset({"the", "a", "an", "this", "that", "these", "those", "its", "their", "our",
                          "said", "such"})


def record_shaped(token: str) -> bool:
    """An identifier a record would carry: at least two letters and four digits, no spaces."""
    return len(_LETTER.findall(token)) >= 2 and len(_DIGIT.findall(token)) >= 4 and " " not in token


def subject_of_opening(opening: str, names: dict[str, set[str]]) -> tuple[str, str] | None:
    """`(entity_id, identifier)` for the entity the opening's first record-shaped identifier names,
    or None when it names none or several, or the opening has no such identifier."""
    low = opening.lower()
    tokens = sorted((t for t in identifier_tokens(opening) if record_shaped(t)), key=low.find)
    if not tokens:
        return None
    hits = names.get(tokens[0], set())
    return (next(iter(hits)), tokens[0]) if len(hits) == 1 else None


def names_only_its_kind(surface: str, entity_type: str) -> bool:
    """True when a mention is only its own type's words, possibly with a determiner ("the clinical
    trial" for a `clinical_trial`): a pointer to the subject, not a name."""
    words = [w for w in re.findall(r"[^\W\d_]+", (surface or "").lower()) if w not in _DETERMINERS]
    kind = set((entity_type or "").lower().replace("-", "_").split("_"))
    return bool(words) and all(w in kind or w.rstrip("s") in kind for w in words)


def resolve_document_subjects(store, text_root: Path | str | None = None) -> dict[str, tuple[str, str]]:
    """`{doc_id: (entity_id, identifier)}` for every document whose opening names its subject, and
    persist it (`set_document_subjects`). Documents whose text cannot be read get no subject."""
    root = text_root or artefact.recorded_text_root(store, None)
    names = store.entity_name_index()
    subjects: dict[str, tuple[str, str]] = {}
    unread = 0
    for doc_id in store.sources_index():
        try:
            text = artefact.read_txt(root, doc_id) if root else ""
        except (artefact.ArtefactMissing, OSError, UnicodeDecodeError):
            unread += 1
            continue
        found = subject_of_opening(strip_decoder_annotations(text[: OPENING_CHARS * 4])[:OPENING_CHARS],
                                   names)
        if found:
            subjects[doc_id] = found
    store.set_document_subjects(subjects)
    _log.info("claims: %d document(s) name their subject in their opening%s", len(subjects),
              f" ({unread} without readable text)" if unread else "")
    return subjects
