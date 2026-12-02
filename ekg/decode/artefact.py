"""The decoded-text artefact: what `decode` commits, and how later stages read it back.

Layout: one directory per store, named for the format of its files:

    <root>/decoded_text/md/<doc_id>.md      the default
    <root>/decoded_text/txt/<doc_id>.txt    `decode --to-txt`
    <root>/decoded_text/<doc_id>.txt        legacy flat layout

The bytes are the same in all three: the decoders' markdown, verbatim, the source view below
notes. Plain files, so an external system (GraphRAG, LightRAG, ...) can consume the same parsed
corpus with no adapter. The store records the directory (`artefacts` row `decoded_text`), and the
directory's name gives the extension (`text_format`), so readers look in one place only. A store
keeps one format; decode refuses `--to-txt` on an `md` store (`TextFormatConflict`) because the
switch would re-decode the whole corpus. Legacy flat stores keep `.txt`. The `decoded_text/`
level keeps the text apart from a store or log that `--out` may also hold.

The artefact is:

* **The completion signal.** `decode` skips a doc when its file is present and the `sources`
  row's `(content_hash, decoder_version)` still matches, so resume survives a wiped journal and
  a file changed in place re-decodes.
* **What ingest reads.** `load_decoded` rebuilds a `DecodedDocument` from the text, so the corpus
  is decoded once per (content, decoder version).
* **Recorded in the store** (`artefacts` row `decoded_text`), so the operator names the
  destination once, on the stage that writes it.

Units are not stored beside the text: they are a pure function of it (`Decoder.units`) and are
recomputed on load.

The journal key is the string `dump_text`; renaming it would orphan existing journal rows and
force existing stores to re-decode.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..core import Source
from . import get_decoder
from .types import DecodedDocument

DECODE_STAGE = "dump_text"        # journal stage key; the string is frozen (see the docstring)
TEXT_DIRNAME = "decoded_text"


class ArtefactMissing(FileNotFoundError):
    """No decoded text for this doc: `decode` has not run over it, or its text was removed.

    Deliberately not a decode fallback: the caller reports "run `sagekg decode` first" and moves
    on, so a corpus is never re-decoded silently."""


TEXT_FORMATS = ("md", "txt")


class TextFormatConflict(ValueError):
    """`decode --to-txt` on a store whose text is already `md`."""


def text_dir(root: Path | str, fmt: str = "md") -> Path:
    """Resolve a destination root (a project data dir, or wherever `--out` pointed) to the
    artefact directory for `fmt`. `decode` resolves once (`decode_text_root`), records the result
    in the store, and every function below takes that resolved directory."""
    if fmt not in TEXT_FORMATS:
        raise ValueError(f"unknown decoded-text format {fmt!r}; one of {TEXT_FORMATS}")
    return Path(root) / TEXT_DIRNAME / fmt


def legacy_text_dir(root: Path | str) -> Path:
    """`<root>/decoded_text/`, flat `.txt`: the legacy layout."""
    return Path(root) / TEXT_DIRNAME


def text_format(text_root: Path | str) -> str:
    """The extension of the files in `text_root`: `md` for a `.../md` dir, else `txt` (a `txt/`
    dir, or the legacy flat `decoded_text/`)."""
    return "md" if Path(text_root).name == "md" else "txt"


def _root_of(text_root: Path) -> Path:
    """The `--out` root a text dir lives under (the parent of `decoded_text/`)."""
    return text_root.parent if text_root.name == TEXT_DIRNAME else text_root.parent.parent


def decode_text_root(recorded: str | Path | None, out: str | Path | None,
                     data_dir: Path | str, *, to_txt: bool = False) -> Path:
    """Where `decode` writes. A store that records a text dir keeps its format (and its dir, unless
    `--out` names another root); `to_txt` on an `md` store raises `TextFormatConflict`. A store
    that records none starts a new dir: `md`, or `txt` with `to_txt`."""
    base = Path(os.path.abspath(out)) if out else None
    if recorded:
        rec = Path(recorded)
        fmt = text_format(rec)
        if to_txt and fmt == "md":
            raise TextFormatConflict(
                f"this store's decoded text is markdown ({rec}); --to-txt would decode the corpus "
                "again from scratch. Use a new project (or store) for a .txt copy")
        if base is None or Path(os.path.abspath(_root_of(rec))) == base:
            return rec
        return text_dir(base, fmt)
    return text_dir(base if base is not None else data_dir, "txt" if to_txt else "md")


def recorded_text_root(store, data_dir: Path | str | None) -> Path | None:
    """Where `decode` put the text, as recorded in the store.

    Every stage that reads the text asks here rather than taking the path under a second flag.
    Falls back to the legacy location for a store without the row, and returns None when
    `data_dir` is not given. `store` is duck-typed, so a stub without `get_artefact` falls back."""
    get = getattr(store, "get_artefact", None)
    recorded = get(TEXT_DIRNAME) if get is not None else None
    if recorded:
        return Path(recorded)
    return legacy_text_dir(data_dir) if data_dir else None


def doc_path(text_root: Path | str, doc_id: str) -> Path:
    """`<text_root>/<doc_id>.<md|txt>`. The doc_id is already a unique, filesystem-safe name,
    so it is the whole filename and no bucketing level is needed."""
    return Path(text_root) / f"{doc_id}.{text_format(text_root)}"


def write_txt(text_root: Path | str, doc_id: str, text: str) -> None:
    """Write one doc's file; each doc has a unique path, so any thread may write it."""
    p = doc_path(text_root, doc_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def read_txt(text_root: Path | str, doc_id: str) -> str:
    p = doc_path(text_root, doc_id)
    try:
        return p.read_text(encoding="utf-8")
    except FileNotFoundError as e:
        raise ArtefactMissing(f"no decoded text at {p}") from e


def write_doc(text_root: Path | str, doc_id: str, decoded: DecodedDocument) -> None:
    """Commit one doc's artefact: its text only.

    Identity lives in the store's `sources` row and per-doc status in the `journal`. Any
    dataset-specific partitioning (e.g. release waves) is derived by the consumer from
    `valid_time` on the `sources` row."""
    write_txt(text_root, doc_id, decoded.text)


def load_decoded(source: Source, text_root: Path | str) -> DecodedDocument:
    """Rebuild a `DecodedDocument` from the committed artefact: the read side of `decode`.

    `source` is the doc's `sources` row (its identity, hash and format); the text comes from its
    file; the units are recomputed by the same decoder that wrote it, so a loaded document is
    indistinguishable from a freshly decoded one. Raises `ArtefactMissing` when the text is
    not there; never decodes."""
    text = read_txt(text_root, source.doc_id)
    return DecodedDocument(source=source, text=text,
                           units=get_decoder(source.format).units(text))
