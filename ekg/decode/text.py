"""Native text/markdown/HTML decoder: dependency-free and always available.

Text-only corpora need no heavy decoder. It also gives the test suite a real
decoder with no optional dependencies, so genre and extraction tests run without
the format extras installed.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from ..core import Source
from .types import DecodedDocument, DecodedUnit, whole_document

decoder_version = "lws.text@1"

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"[ \t]+")


def _html_to_text(html: str) -> str:
    # Minimal HTML handling: drop script/style, strip tags, unescape the common entities.
    html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    text = _TAG.sub(" ", html)
    for a, b in (("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&nbsp;", " "), ("&#39;", "'"), ("&quot;", '"')):
        text = text.replace(a, b)
    text = "\n".join(_WS.sub(" ", line).strip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


class TextDecoder:
    """Decode `.txt` / `.md` / `.html` into a single-document unit."""

    decoder_version = decoder_version

    def units(self, text: str) -> list[DecodedUnit]:
        return whole_document(text)      # not stripped; see `whole_document`

    def decode(self, path: str, source: Source, *, use_ocr: bool = True,
               timeout: float = 600.0) -> DecodedDocument:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")  # use_ocr/timeout n/a for text
        text = _html_to_text(raw) if source.format.value == "html" else raw
        src = source.model_copy(
            update={"decoded_at": datetime.now(timezone.utc), "decoder_version": self.decoder_version}
        )
        return DecodedDocument(source=src, text=text, units=self.units(text))
