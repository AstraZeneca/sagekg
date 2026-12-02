"""Native JSON decoder, dependency-free: structured source -> readable prose.

Structured API exports and registry records (any `.json`) are containers like
any other. This decoder renders a JSON record as labeled markdown prose, the
same output shape as every other decoder, so the ordinary classify -> extract
-> claims pipeline consumes it unchanged.

The decoder is domain-agnostic: it knows no field names and walks any JSON
structurally (keys -> labels, values -> text, nesting -> sections/bullets). It
never maps a record to a typed payload and never emits the raw JSON verbatim.
Field interpretation is a downstream extraction/profile concern.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from ..core import Source
from .types import DecodedDocument, DecodedUnit, DecodeError, whole_document

decoder_version = "lws.json@1"

# Headings for the top two nesting levels; deeper structure renders as indented
# bold-label bullets (avoids an unreadable cascade of `#####` headings).
_MAX_HEADING_DEPTH = 2

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_LETTER_DIGIT = re.compile(r"(?<=[A-Za-z])(?=[0-9])")
_SEP = re.compile(r"[_\-]+")


def _humanize(key: str) -> str:
    """A raw JSON key -> a readable label. Pure string transform (camelCase /
    snake_case / kebab-case -> spaced words), no domain knowledge: `briefTitle`
    -> "Brief title", `nctId` -> "Nct id", `overall_status` -> "Overall status"."""
    s = _SEP.sub(" ", str(key))
    s = _CAMEL.sub(" ", s)
    s = _LETTER_DIGIT.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return str(key)
    return s[0].upper() + s[1:]


def _is_scalar(v) -> bool:
    return v is None or isinstance(v, (str, int, float, bool))


def _is_empty(v) -> bool:
    """True for nulls, empty containers and blank strings, which are not rendered."""
    return v is None or v == "" or v == [] or v == {}


def _scalar_text(v) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    return str(v)


def _all_scalars(seq: list) -> bool:
    return all(_is_scalar(x) for x in seq)


def _render(value, depth: int, label: str | None, out: list[str]) -> None:
    """Append the markdown rendering of `value` (optionally titled `label`) to `out`."""
    # Scalar: a single "Label: value" line (or bare value when unlabeled).
    if _is_scalar(value):
        text = _scalar_text(value)
        out.append(f"**{label}**: {text}" if label else text)
        return

    if isinstance(value, dict):
        items = [(k, v) for k, v in value.items() if not _is_empty(v)]
        if not items:
            return
        if label is not None:
            if depth < _MAX_HEADING_DEPTH:
                out.append(f"{'#' * (depth + 2)} {label}")
            else:
                out.append(f"{'  ' * (depth - _MAX_HEADING_DEPTH)}- **{label}**:")
        for k, v in items:
            _render(v, depth + 1, _humanize(k), out)
        return

    if isinstance(value, list):
        # A list of scalars reads best as one inline, comma-joined line.
        if _all_scalars(value):
            joined = ", ".join(_scalar_text(x) for x in value if not _is_empty(x))
            if joined:
                out.append(f"**{label}**: {joined}" if label else joined)
            return
        # A list of objects: title it, then render each element as a numbered item.
        if label is not None:
            if depth < _MAX_HEADING_DEPTH:
                out.append(f"{'#' * (depth + 2)} {label}")
            else:
                out.append(f"{'  ' * (depth - _MAX_HEADING_DEPTH)}- **{label}**:")
        for i, item in enumerate(value, 1):
            if _is_empty(item):
                continue
            if _is_scalar(item):
                out.append(_scalar_text(item))
            else:
                _render(item, depth + 1, f"{(label or 'Item').rstrip('s')} {i}", out)
        return


def render_json(obj) -> str:
    """Render a parsed JSON value to labeled markdown prose."""
    out: list[str] = []
    _render(obj, 0, None, out)
    # Collapse runs of blank lines.
    text = "\n\n".join(line for line in out if line is not None)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


class JsonDecoder:
    """Decode a `.json` file into a single-document unit of markdown prose."""

    decoder_version = decoder_version

    def units(self, text: str) -> list[DecodedUnit]:
        return whole_document(text)      # not stripped; see `whole_document`

    def decode(self, path: str, source: Source, *, use_ocr: bool = True,
               timeout: float = 600.0) -> DecodedDocument:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")  # use_ocr/timeout n/a
        try:
            obj = json.loads(raw)
        except (json.JSONDecodeError, ValueError) as e:
            raise DecodeError(f"invalid JSON: {e}") from e
        text = render_json(obj)
        src = source.model_copy(
            update={"decoded_at": datetime.now(timezone.utc), "decoder_version": self.decoder_version}
        )
        return DecodedDocument(source=src, text=text, units=self.units(text))
