"""to-md: PDF (or a standalone image) -> markdown on stdout, one `<!-- pdf-page: N -->` per page."""

import contextlib
import re
import sys
import tempfile
from pathlib import Path

import fitz  # PyMuPDF — for converting standalone image files to a 1-page PDF
import pymupdf4llm
from pymupdf4llm.helpers import utils as _p4l_utils
from pymupdf4llm.ocr import tesseract_api

from ._io import open_reader
from .pages import parse_page_ranges

# Standalone image formats: not PDF containers, so pymupdf4llm can't open them
# directly. fitz opens them and converts to a 1-page PDF, which then flows through
# the normal to-md OCR pipeline (no separate OCR engine needed).
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".tif", ".tiff", ".bmp"}

# Form-field index. Before laying out any page, pymupdf4llm indexes the document's form fields
# (document_layout.parse_document -> utils.extract_form_fields_with_pages) into an attribute the
# markdown never reads: filled-in values reach the output through the page text. The index can
# raise TypeError when a field widget names an object outside the page tree (a dynamic form's
# template pages), which would fail the whole document. An index that fails
# is dropped, not the document; a document it indexes is unchanged.
_extract_form_fields = _p4l_utils.extract_form_fields_with_pages


def _form_fields_or_empty(doc, xrefs=False):
    try:
        return _extract_form_fields(doc, xrefs=xrefs)
    except Exception as e:  # noqa: BLE001 — the index is unused; the markdown stands
        print(f"pdf-fallback: form-field index skipped: {type(e).__name__}: {e}", file=sys.stderr)
        return {}


_p4l_utils.extract_form_fields_with_pages = _form_fields_or_empty


def _to_markdown(input_path: Path, **kwargs):
    # pymupdf4llm prints "=== Document parser messages ===" / "OCR on page..." to
    # stdout (via pymupdf.message and print), which is the output channel: send
    # its log to stderr.
    fitz.set_messages(stream=sys.stderr)
    with contextlib.redirect_stdout(sys.stderr):
        return pymupdf4llm.to_markdown(str(input_path), **kwargs)


# Page-loss recovery. pymupdf4llm keeps only text that falls inside the layout
# boxes it detects, so a page it misreads loses text it did read. The common
# case is a poster saved as one full-page image: OCR reads the whole poster,
# the layout finds one small box, and the page decodes to a title fragment.
# Each page's output is compared with the text the page holds (its native text
# layer, or a direct OCR when the page is mostly image and the output is short)
# and fall back to that plain text when the output keeps less than _MIN_KEPT
# of it.
_MIN_CHARS = 100      # below this many alphanumerics a page counts as near-empty
_MIN_KEPT = 0.5       # output must keep at least this share of the reference
_IMAGE_PAGE = 0.25    # images cover at least this share of the page: OCR it directly
_OCR_BELOW = 500      # ...when its output has fewer alphanumerics than this
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_PICTURE = re.compile(r"\*\*==>.*?<==\*\*", re.DOTALL)


def _alnum(text: str) -> int:
    text = _PICTURE.sub("", _COMMENT.sub("", text))
    return sum(c.isalnum() for c in text)


def _image_share(page) -> float:
    """Share of the page area covered by images (overlaps counted twice, capped at 1)."""
    area = abs(page.rect)
    if not area:
        return 0.0
    covered = sum(abs(fitz.Rect(i["bbox"]) & page.rect) for i in page.get_image_info())
    return min(1.0, covered / area)


def _recover_page(page, body: str, *, use_ocr: bool) -> str:
    """Return `body`, or the page's plain text when `body` lost most of it."""
    kept = _alnum(body)
    native = page.get_text()
    ref = _alnum(native)
    if ref >= _MIN_CHARS and kept < _MIN_KEPT * ref:
        return f"<!-- pdf-fallback: text-layer -->\n{native.strip()}\n\n"
    # A page that is mostly one picture can carry a little real text (a browser's
    # print header and URL) that passes the floor while the picture goes unread.
    if not use_ocr or kept >= _OCR_BELOW or _image_share(page) < _IMAGE_PAGE:
        return body
    try:
        with contextlib.redirect_stdout(sys.stderr):
            tesseract_api.exec_ocr(page, dpi=300)
        ocr = page.get_text()
    except Exception as e:  # noqa: BLE001 — recovery is best-effort, the markdown stands
        print(f"pdf-fallback: OCR failed on page {page.number + 1}: {e}", file=sys.stderr)
        return body
    if _alnum(ocr) >= _MIN_CHARS and kept < _MIN_KEPT * _alnum(ocr):
        return f"<!-- pdf-fallback: ocr -->\n{ocr.strip()}\n\n"
    return body


def run_to_md(
    input_path: Path,
    password: str | None,
    output: str | None,
    pages_spec: str | None,
    page_markers: bool = True,
    no_ocr: bool = False,
) -> None:
    # A standalone image is not a PDF; convert it to a 1-page PDF first, then run
    # the normal to-md path on that PDF so OCR/markers work unchanged. The temp
    # PDF is removed after; page-range doesn't apply to a single-image doc.
    if input_path.suffix.lower() in _IMAGE_EXTS:
        tmp_pdf = Path(tempfile.mkstemp(suffix=".pdf")[1])
        try:
            with fitz.open(str(input_path)) as img:
                tmp_pdf.write_bytes(img.convert_to_pdf())
            run_to_md(tmp_pdf, None, output, None, page_markers=page_markers, no_ocr=no_ocr)
        finally:
            tmp_pdf.unlink(missing_ok=True)
        return

    kwargs: dict = {}
    indices: list[int] | None = None
    if pages_spec:
        reader = open_reader(input_path, password)
        indices = parse_page_ranges(pages_spec, len(reader.pages))
        kwargs["pages"] = indices

    if password:
        kwargs["password"] = password

    # Default (no_ocr=False): pymupdf4llm's hybrid OCR auto-fires per page (on
    # image-only / garbled / vector-graphics-heavy pages). `--no-ocr` disables it
    # so only the native text layer is read: fast and clean on born-digital docs,
    # empty for true scans.
    if no_ocr:
        kwargs["use_ocr"] = False

    if page_markers:
        # Ask pymupdf4llm for per-page chunks so HTML-comment markers can be
        # prepended. Each chunk is a dict with a "text" key.
        chunks = _to_markdown(input_path, page_chunks=True, **kwargs)
        doc = fitz.open(str(input_path))
        if password:
            doc.authenticate(password)
        parts: list[str] = []
        for i, chunk in enumerate(chunks):
            # page number: prefer explicit metadata.page if present, else fall
            # back to the requested indices, else 0-based sequence.
            page_num: int | None = None
            meta = chunk.get("metadata") if isinstance(chunk, dict) else None
            if isinstance(meta, dict) and "page" in meta:
                try:
                    page_num = int(meta["page"]) + 1
                except (TypeError, ValueError):
                    page_num = None
            if page_num is None:
                if indices is not None and i < len(indices):
                    page_num = indices[i] + 1
                else:
                    page_num = i + 1
            body = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
            if 0 < page_num <= doc.page_count:
                body = _recover_page(doc[page_num - 1], body, use_ocr=not no_ocr)
            parts.append(f"<!-- pdf-page: {page_num} -->\n{body}")
        doc.close()
        text = "".join(parts)
    else:
        text = _to_markdown(input_path, **kwargs)

    if output:
        Path(output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
