"""Decode stage: converts each file to text behind one interface.

`decode(path)` mints the Source, dispatches to the format decoder, and
returns a `DecodedDocument`. The container decoders run `ekg/decoders/` in a
subprocess; the native text decoder is dependency-free. No LLM is in the loop here.
"""

from __future__ import annotations

from pathlib import Path

from ..core import Source
from ..core.enums import DocFormat
from .json import JsonDecoder
from .formats import DocxDecoder, ImageDecoder, PdfDecoder, PptxDecoder, SpreadsheetDecoder
from .provider import SourceFetchError, provider_for
from .source import infer_format, mint_source
from .text import TextDecoder
from .types import (
    DecodedDocument,
    DecodedUnit,
    DecodeError,
    Decoder,
    DecoderUnavailable,
    meaningful_text_len,
)

# format -> decoder. The text decoder covers txt/md/html with no external deps.
_DECODERS: dict[DocFormat, Decoder] = {
    DocFormat.PDF: PdfDecoder(),
    DocFormat.PPTX: PptxDecoder(),
    DocFormat.DOCX: DocxDecoder(),
    DocFormat.XLSX: SpreadsheetDecoder(),
    DocFormat.TXT: TextDecoder(),
    DocFormat.MD: TextDecoder(),
    DocFormat.HTML: TextDecoder(),
    DocFormat.JSON: JsonDecoder(),
    DocFormat.IMAGE: ImageDecoder(),
}


def get_decoder(fmt: DocFormat) -> Decoder:
    try:
        return _DECODERS[fmt]
    except KeyError:
        raise DecoderUnavailable(f"no decoder for format {fmt}") from None


def decoder_version_for(path: str | Path) -> str:
    """The decoder version that would decode this file, without decoding it.

    The cheap half of the decode cache key (the other half is the content hash). Resume asks
    this per file, so it must stay a suffix lookup: no subprocess, no file read."""
    return get_decoder(infer_format(path)).decoder_version


def decode(path: str | Path, *, sources_dir: str | Path, use_ocr: bool = True,
           timeout: float = 600.0) -> DecodedDocument:
    """Decode a file under `$EKG_SOURCES_DIR` into normalized content + Source.

    `use_ocr=False` disables OCR in the (PDF) decoder — read only the native text
    layer. Ignored by non-PDF decoders. `timeout` (seconds) bounds the decode
    subprocess; on exceed it raises and the doc quarantines `decode_timeout`.

    A remote corpus's file is fetched to scratch for the decoder and deleted afterwards; a fetch
    that fails raises `SourceFetchError`.
    """
    fmt = infer_format(path)
    decoder = get_decoder(fmt)
    source = mint_source(path, sources_dir=sources_dir, decoder_version=decoder.decoder_version)
    with provider_for(sources_dir).fetch(path) as local:
        return decoder.decode(str(local), source, use_ocr=use_ocr, timeout=timeout)


__all__ = [
    "decode",
    "decoder_version_for",
    "get_decoder",
    "mint_source",
    "meaningful_text_len",
    "DecodedDocument",
    "DecodedUnit",
    "Decoder",
    "DecodeError",
    "DecoderUnavailable",
    "SourceFetchError",
]
