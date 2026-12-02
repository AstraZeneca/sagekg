"""Normalized decode output: the interface every decoder produces.

A decoder turns a container (PDF/PPTX/DOCX/XLSX/text) into a `DecodedDocument`:
the Source descriptor (provenance anchor) + the normalized text + a list of
`DecodedUnit`s carrying sub-document loci (page/slide/sheet) so a downstream
note can cite its exact origin. The knowledge stays prose; decode never
imposes a schema.
"""

from __future__ import annotations

import re
from typing import Protocol

from pydantic import BaseModel, Field

from ..core import Source, SourceLocus

# An image-only or scanned document decodes to a text layer with no real content but
# some bytes: the PDF backend (pymupdf4llm) emits a placeholder per omitted image
# (`**==> picture [W x H] intentionally omitted <==**`) plus empty `##` headers and
# HTML comment markers. `meaningful_text_len()` strips these to measure the real
# content length. It also strips the backend's log (`=== Document parser messages ===`
# up to the first blank line), which some builds write into the text, and the
# `----- Start/End of picture text -----` fences around OCR'd images.
_PLACEHOLDER_MARKER = re.compile(r"<!--.*?-->", re.DOTALL)
_PLACEHOLDER_IMAGE = re.compile(r"\*\*==>.*?<==\*\*", re.DOTALL)
_PLACEHOLDER_EMPTY_HEADER = re.compile(r"(?m)^#+\s*$")
_PARSER_LOG = re.compile(r"\A=== Document parser messages ===\n.*?(?:\n\n|\Z)", re.DOTALL)
_PICTURE_TEXT_FENCE = re.compile(r"\*\*-{3,} (?:Start|End) of picture text -{3,}\*\*(?:<br>)?")


def _strip_placeholders(text: str) -> str:
    t = _PARSER_LOG.sub("", text)
    t = _PLACEHOLDER_MARKER.sub("", t)
    t = _PLACEHOLDER_IMAGE.sub("", t)
    t = _PICTURE_TEXT_FENCE.sub("", t)
    return _PLACEHOLDER_EMPTY_HEADER.sub("", t)


def meaningful_text_len(text: str) -> int:
    """Length of `text` after stripping decode placeholders for omitted images and
    empty headers, i.e. the real content a downstream stage could classify or
    extract from. An image-only page contributes 0 here even though its raw
    placeholder string is non-empty."""
    return len(_strip_placeholders(text).strip())


def meaningful_alnum_count(text: str) -> int:
    """Letters and digits (any script) left after the same stripping. A title fragment and
    markdown punctuation have a non-zero length but almost no letters, so this is the count
    that tells a near-empty decode from a short real one."""
    return sum(c.isalnum() for c in _strip_placeholders(text))


class DecoderUnavailable(RuntimeError):
    """The decoder backend's libraries are not installed.

    Distinct from a decode failure on a specific document: this is an
    environment problem, not a `decode_fail` quarantine reason.
    """


class DecodeError(RuntimeError):
    """The decoder ran but failed on this document -> quarantine `decode_fail`."""


class DecodedUnit(BaseModel):
    """One sub-document region with its locus: a page, slide, or sheet."""

    kind: str  # "page" | "slide" | "sheet" | "document"
    text: str
    index: int | None = None  # page/slide number (1-based)
    name: str | None = None  # sheet name
    section: str | None = None  # the slide's title, when its decoder reads one (`PptxDecoder.units`)

    def locus(self, doc_id: str) -> SourceLocus:
        if self.kind == "page":
            return SourceLocus(doc_id=doc_id, page=self.index)
        if self.kind == "slide":
            return SourceLocus(doc_id=doc_id, slide=self.index, section=self.section)
        if self.kind == "sheet":
            return SourceLocus(doc_id=doc_id, sheet=self.name)
        return SourceLocus(doc_id=doc_id)


def whole_document(text: str, *, strip: bool = False) -> list[DecodedUnit]:
    """The degenerate unit list: one unit spanning the whole document.

    `strip` is per-decoder and part of the artefact's definition (the DOCX decoder strips,
    the native text and JSON decoders do not). Units are recomputed from the decoded text
    (see `Decoder.units`), so this must match what decode produced exactly."""
    return [DecodedUnit(kind="document", text=text.strip() if strip else text)]


class DecodedDocument(BaseModel):
    """A decoded container: the Source + normalized text + per-locus units."""

    source: Source
    text: str  # the full normalized text/markdown (the source view, a citation target)
    units: list[DecodedUnit] = Field(default_factory=list)
    images: list[str] = Field(default_factory=list)  # extracted image paths, for vision


class Decoder(Protocol):
    """A format decoder: container path -> normalized content for a minted Source."""

    decoder_version: str

    # `use_ocr` is honored only by decoders whose backend can OCR (PdfDecoder);
    # `timeout` (seconds) bounds the decode subprocess for the subprocess-backed
    # decoders. The native text decoder accepts both for a uniform signature and
    # ignores them.
    def decode(self, path: str, source: Source, *, use_ocr: bool = True,
               timeout: float = 600.0) -> DecodedDocument: ...

    # The sub-document loci of already-decoded text. A pure function of the text (the
    # page/slide/sheet markers, or one whole-document unit), so units are recomputed from
    # the artefact rather than stored. `decode()` calls it too, so writer and loader share
    # one definition.
    def units(self, text: str) -> list[DecodedUnit]: ...
