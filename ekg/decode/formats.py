"""Decoders for the container formats: pdf, images, pptx, docx, spreadsheets.

Each decoder runs its `ekg.decoders.<format>` package as a subprocess of the same Python
(`python -m ekg.decoders.<format> to-md <file>`), so `--decode-timeout` can kill a hung file.
No LLM is in the loop. The tools emit locus markers we parse back into `DecodedUnit`s:
`<!-- pdf-page: N -->`, `<!-- pptx-slide: N -->`, and `## <sheet>` per sheet. A format whose
libraries are missing from the environment raises `DecoderUnavailable`.

The `decoder_version` strings are part of the decode cache key: changing
one re-decodes every file of that format.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from datetime import datetime, timezone
from functools import cache

from ..core import Source
from ..decoders.pptx import timeline_text
from .types import (DecodedDocument, DecodedUnit, DecodeError, DecoderUnavailable,
                    whole_document)

# format package -> a library it cannot run without (a dependency of sagekg)
_NEEDS = {
    "pdf": "pymupdf4llm",
    "pptx": "pptx",
    "docx": "mammoth",
    "spreadsheet": "openpyxl",
}


@cache
def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _run_tool(name: str, args: list[str], *, timeout: float = 600.0) -> str:
    """Run `ekg.decoders.<name>` in a subprocess of this Python; return stdout."""
    module = _NEEDS[name]
    if not _installed(module):
        raise DecoderUnavailable(
            f"{name} decoder needs {module}, which this environment lacks: reinstall sagekg"
        )
    cmd = [sys.executable, "-m", f"ekg.decoders.{name}", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise DecodeError(f"{name}_tool failed: {proc.stderr.strip()}")
    return proc.stdout


def _split_marker(text: str, marker: re.Pattern[str], kind: str) -> list[DecodedUnit]:
    """Split a marker-delimited stream into per-locus units."""
    matches = list(marker.finditer(text))
    if not matches:
        return whole_document(text, strip=True)
    units: list[DecodedUnit] = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        units.append(
            DecodedUnit(kind=kind, index=int(m.group(1)), text=text[start:end].strip())
        )
    return units


def _decoded(source: Source, version: str, text: str, units: list[DecodedUnit]) -> DecodedDocument:
    src = source.model_copy(
        update={"decoded_at": datetime.now(timezone.utc), "decoder_version": version}
    )
    return DecodedDocument(source=src, text=text, units=units)


_PDF_PAGE = re.compile(r"<!--\s*pdf-page:\s*(\d+)\s*-->")
_PPTX_SLIDE = re.compile(r"<!--\s*pptx-slide:\s*(\d+)\s*-->")


class PdfDecoder:
    decoder_version = "pdf_tool@skills"

    def units(self, text: str) -> list[DecodedUnit]:
        return _split_marker(text, _PDF_PAGE, "page")

    def decode(self, path: str, source: Source, *, use_ocr: bool = True,
               timeout: float = 600.0) -> DecodedDocument:
        # use_ocr=False -> `--no-ocr`: skip pymupdf4llm's auto-OCR, read only the
        # native text layer (fast/clean on born-digital PDFs; empty for scans).
        args = ["to-md", str(path)] if use_ocr else ["to-md", "--no-ocr", str(path)]
        text = _run_tool("pdf", args, timeout=timeout)
        return _decoded(source, self.decoder_version, text, self.units(text))


class ImageDecoder:
    """Standalone raster images (jpg/png/...). The pdf decoder's `to-md` converts an
    image to a one-page PDF and OCRs it, so this reuses the PdfDecoder tool and page
    marker. OCR is always on (an image has no text layer)."""

    decoder_version = "pdf_tool@skills:image"

    def units(self, text: str) -> list[DecodedUnit]:
        return _split_marker(text, _PDF_PAGE, "page")

    def decode(self, path: str, source: Source, *, use_ocr: bool = True,
               timeout: float = 600.0) -> DecodedDocument:
        text = _run_tool("pdf", ["to-md", str(path)], timeout=timeout)
        return _decoded(source, self.decoder_version, text, self.units(text))


#: A slide's own title as `to_md` writes it: `## ` and the title shape's first line.
_SLIDE_HEADING = re.compile(r"^## (.+)$", re.MULTILINE)
#: The title of a Gantt landscape the timeline reader found on the slide.
_TIMELINE_TITLE = re.compile(r"^" + re.escape(timeline_text.HEADING) + r": (.+?)\s*$", re.MULTILINE)
#: Markdown emphasis around the whole title (`**Title**`), not emphasis inside it.
_WRAPPED = re.compile(r"(\*\*|__|\*|_|`)(.+)\1")
#: The longest section kept, cut at a word boundary: a title shape can hold a paragraph.
MAX_SECTION_CHARS = 120


def _clean_title(title: str) -> str:
    title = title.strip()
    if (m := _WRAPPED.fullmatch(title)) and m.group(1) not in m.group(2):
        title = m.group(2).strip()
    title = timeline_text.PAGE_COUNT_RE.sub("", title).strip()
    if len(title) > MAX_SECTION_CHARS:
        title = title[:MAX_SECTION_CHARS].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return title


def slide_section(text: str, index: int | None) -> str | None:
    """A slide's section: the title of the Gantt landscape on it, else its own heading, else None.
    The landscape title comes first: it is often in a text box the slide heading does not hold.
    `to_md`'s placeholder for an untitled slide (`## Slide 02` on slide 2) is no title."""
    if (m := _TIMELINE_TITLE.search(text)) and (title := _clean_title(m.group(1))):
        return title
    placeholder = f"Slide {index:02d}" if index is not None else None
    for m in _SLIDE_HEADING.finditer(text):
        title = _clean_title(m.group(1))
        if title and title != placeholder:
            return title
    return None


class PptxDecoder:
    decoder_version = "pptx_tool@skills:timeline"

    def units(self, text: str) -> list[DecodedUnit]:
        units = _split_marker(text, _PPTX_SLIDE, "slide")
        for unit in units:
            unit.section = slide_section(unit.text, unit.index)
        return units

    def decode(self, path: str, source: Source, *, use_ocr: bool = True,
               timeout: float = 600.0) -> DecodedDocument:
        text = _run_tool("pptx", ["to-md", str(path)], timeout=timeout)  # use_ocr n/a for pptx
        return _decoded(source, self.decoder_version, text, self.units(text))


class DocxDecoder:
    decoder_version = "docx_tool@skills"

    def units(self, text: str) -> list[DecodedUnit]:
        return whole_document(text, strip=True)

    def decode(self, path: str, source: Source, *, use_ocr: bool = True,
               timeout: float = 600.0) -> DecodedDocument:
        text = _run_tool("docx", ["to-md", str(path)], timeout=timeout)  # use_ocr n/a for docx
        return _decoded(source, self.decoder_version, text, self.units(text))


class SpreadsheetDecoder:
    decoder_version = "spreadsheet_tool@skills"

    def units(self, text: str) -> list[DecodedUnit]:
        # `to-md` emits one `## <sheet>` heading per sheet; split into sheet units.
        units: list[DecodedUnit] = []
        for m in re.finditer(r"(?m)^##\s+(.+?)\s*$", text):
            name = m.group(1)
            start = m.end()
            nxt = re.search(r"(?m)^##\s+", text[start:])
            end = start + nxt.start() if nxt else len(text)
            units.append(DecodedUnit(kind="sheet", name=name, text=text[start:end].strip()))
        return units or whole_document(text, strip=True)

    def decode(self, path: str, source: Source, *, use_ocr: bool = True,
               timeout: float = 600.0) -> DecodedDocument:
        text = _run_tool("spreadsheet", ["to-md", str(path)], timeout=timeout)  # use_ocr n/a
        return _decoded(source, self.decoder_version, text, self.units(text))
