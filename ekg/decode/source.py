"""Minting the Source descriptor at decode.

`doc_id` is stable (derived from the relative path, so re-ingesting the same file
keeps its identity); `content_hash` is the content fingerprint that doubles as
the idempotency key. `rel_path` is always relative to `$EKG_SOURCES_DIR`
so the provenance chain survives relocation.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..core import Source
from ..core.enums import DocFormat
from .provider import provider_for
from .source_links import links_for

_EXT_FORMAT: dict[str, DocFormat] = {
    ".pdf": DocFormat.PDF,
    ".pptx": DocFormat.PPTX,
    ".docx": DocFormat.DOCX,
    ".xlsx": DocFormat.XLSX,
    ".xlsm": DocFormat.XLSX,
    ".csv": DocFormat.XLSX,
    ".txt": DocFormat.TXT,
    ".md": DocFormat.MD,
    ".markdown": DocFormat.MD,
    ".html": DocFormat.HTML,
    ".htm": DocFormat.HTML,
    ".json": DocFormat.JSON,  # structured export rendered to prose, no per-domain schema
    # Standalone images: OCR'd via the pdf decoder (it converts them to a one-page PDF).
    ".jpg": DocFormat.IMAGE,
    ".jpeg": DocFormat.IMAGE,
    ".png": DocFormat.IMAGE,
    ".tif": DocFormat.IMAGE,
    ".tiff": DocFormat.IMAGE,
    ".bmp": DocFormat.IMAGE,
}


def infer_format(path: str | Path) -> DocFormat:
    ext = Path(path).suffix.lower()
    fmt = _EXT_FORMAT.get(ext)
    if fmt is None:
        raise ValueError(f"unknown container extension: {ext!r}")
    return fmt


def content_hash_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def content_hash_of(path: str | Path, sources_dir: str | Path) -> str:
    """The content hash of a corpus file: sha256 of the bytes for a local folder, the listing's
    hash for a remote corpus (so a remote file is never downloaded just to be identified)."""
    return provider_for(sources_dir).content_hash(path)


def _stable_doc_id(rel_path: str) -> str:
    return "d_" + hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:16]


def _rel_to_corpus(path: Path, sources_dir: Path) -> str:
    """The document's path relative to the corpus root, not where its bytes sit on disk.

    Corpora may be directories of symlinks, so the two paths are first relativized as given
    (resolving would follow the link out of the corpus). The resolved pairing is a fallback for a
    caller that resolved the file but named the root by a symlink. A path outside the corpus
    raises `ValueError`. For a corpus of real files both pairings agree.
    """
    for p, root in ((path.absolute(), sources_dir.absolute()),
                    (path.resolve(), sources_dir.resolve())):
        try:
            return str(p.relative_to(root))
        except ValueError:
            continue
    raise ValueError(f"{path} is not in the corpus rooted at {sources_dir}")


def mint_source(
    path: str | Path,
    *,
    sources_dir: str | Path,
    decoder_version: str | None = None,
) -> Source:
    """Build the Source for a file under `$EKG_SOURCES_DIR` (paths kept relative).

    Every path that materializes a `Source` comes through here, so the document's own web links
    (the corpus's link manifest, `source_links`) are read here too: that way they reach the
    `sources` row whichever stage minted it. A remote corpus gives each document its storage
    link (e.g. the Box file page) when the manifest names none.
    """
    path = Path(path)
    rel_path = _rel_to_corpus(path, Path(sources_dir))
    provider = provider_for(sources_dir)
    source_url, source_links = links_for(sources_dir, rel_path)
    if source_url is None:
        source_url = provider.source_url(rel_path)
    return Source(
        doc_id=_stable_doc_id(rel_path),
        filename=path.name,
        rel_path=rel_path,
        content_hash=provider.content_hash(path),
        format=infer_format(path),
        decoder_version=decoder_version,
        source_url=source_url,
        source_links=source_links,
    )
