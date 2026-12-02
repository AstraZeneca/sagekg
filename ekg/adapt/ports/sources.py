"""Adapter: a live corpus directory -> `CorpusSnapshot` + a `TextReader`, through the engine.

The companion of `ports/snapshot.py`, which reads an already frozen and decoded corpus. This
one reads the directory `sagekg ingest` would read, with the engine's own two layers:

    what a document is    `orchestrate.drivers.discover(root)`: the same sorted `rglob` filtered
                          by the supported-suffix set the ingest driver uses
    what its text is      `ekg.decode.decode(path, sources_dir=root)`: the same PDF/PPTX/DOCX/
                          XLSX/CSV/JSON/image decoders

Reading through the engine also supplies the two strongest classifier signals at the source:

  * `DocRecord.filename` <- `Source.filename`: a filename token match scores +3.0
    (`_STRONG_SIGNAL_SCORE`);
  * `DocRecord.fmt` <- `Source.format`: +1.0.

Document ids are the engine's: `decode.source.mint_source` yields `d_<sha1(rel_path)[:16]>`,
which is what `sagekg ingest` writes into `sources.doc_id` for the same file under the same root,
so a `--store` run's `journal` rows join to the store the pipeline later builds.

Cost: `mint_source` hashes every discovered file at load, and decode runs at first read, so a
PDF corpus is decoded again after `sagekg ingest`. A remote corpus (`decode/provider.py`) is
different: its hashes come from the listing and its text from what `sagekg decode` already wrote, so
measuring it downloads nothing; run `decode` first. Decoded text is cached in memory up to
`CACHE_CHARS` and the reader counts re-decodes. OCR and the decode timeout use the engine's
defaults.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from ekg.adapt.contract import CorpusSnapshot, DocRecord
from ekg.decode import artefact, decode
from ekg.decode.provider import is_remote
from ekg.decode.source import mint_source
from ekg.orchestrate.drivers import discover

log = logging.getLogger(__name__)

#: Adapter name written into `CorpusSnapshot.source`; `view_class` alone reads `SnapshotView`
#: for several adapters.
ADAPTER = "ports.sources"

#: Maximum decoded text held in memory, in characters. Past it, re-reads re-decode, and the
#: reader counts and logs that.
CACHE_CHARS = 64_000_000


@dataclass
class DecodingTextReader:
    """`TextReader` that decodes each document on demand, through the engine's decode seam.

    Returns None, not "", for a document that will not decode, as `SnapshotTextReader` does.
    Every failure is recorded in `unreadable` with its reason and none raises, so one bad file
    does not abort a long measurement.

    Failures are remembered and not retried, since a failed decode can cost the decoder's full
    timeout; `unreadable` holds one line per failed document, not per read.
    """

    sources_dir: Path
    unreadable: list[str] = field(default_factory=list)
    n_decode_calls: int = 0
    _text: dict[str, str] = field(default_factory=dict, repr=False)
    _decoded: set[str] = field(default_factory=set, repr=False)
    _failed: set[str] = field(default_factory=set, repr=False)
    _cached_chars: int = 0
    _cache_full: bool = False

    def read(self, doc: DocRecord, limit: int | None = None) -> str | None:
        if doc.doc_id in self._failed:
            return None
        text = self._text.get(doc.doc_id)
        if text is None:
            text = self._decode(doc)
        if text is None:
            return None
        return text if limit is None else text[:limit]

    def _decode(self, doc: DocRecord) -> str | None:
        self.n_decode_calls += 1
        try:
            text = decode(doc.text_path, sources_dir=self.sources_dir).text
        except Exception as exc:                       # noqa: BLE001 — see the class docstring
            # Broad on purpose: `DecodeError`, `DecoderUnavailable`, a subprocess timeout,
            # `OSError` or anything a decoder raises all mean this document has no text.
            self._failed.add(doc.doc_id)
            self.unreadable.append(f"{doc.doc_id}: {type(exc).__name__}: {exc}")
            return None
        self._decoded.add(doc.doc_id)
        if self._cached_chars + len(text) <= CACHE_CHARS:
            self._text[doc.doc_id] = text
            self._cached_chars += len(text)
        elif not self._cache_full:
            self._cache_full = True
            log.warning("decoded-text cache is full at %d characters over %d document(s); the rest "
                        "of this corpus is re-decoded on every read", self._cached_chars,
                        len(self._text))
        return text

    def counts(self) -> dict:
        """What the decode path did, for the artefact and the operator line."""
        return {
            "n_documents_decoded": len(self._decoded),
            "n_decode_calls": self.n_decode_calls,
            "n_redecoded": self.n_decode_calls - len(self._decoded) - len(self._failed),
            "n_unreadable": len(self._failed),
            "cached_chars": self._cached_chars,
            "cache_full": self._cache_full,
        }


@dataclass
class DecodedTextReader(DecodingTextReader):
    """`TextReader` for a remote corpus: reads the text `sagekg decode` committed under `text_root`,
    never the remote file. A document with no committed text is unreadable, not fetched."""

    text_root: Path | None = None

    def _decode(self, doc: DocRecord) -> str | None:
        self.n_decode_calls += 1
        path = artefact.doc_path(self.text_root, doc.doc_id) if self.text_root else None
        if path is None or not path.is_file():
            self._failed.add(doc.doc_id)
            self.unreadable.append(f"{doc.doc_id}: no decoded text (run `sagekg decode` first)")
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
        self._decoded.add(doc.doc_id)
        if self._cached_chars + len(text) <= CACHE_CHARS:
            self._text[doc.doc_id] = text
            self._cached_chars += len(text)
        return text


def _decoded_text_root(data_dir: str | Path | None) -> Path | None:
    """Where `decode` put this project's text, from its store; None when there is no store."""
    if data_dir is None:
        return None
    from ekg.store import SqliteStore

    db = Path(data_dir) / "store.sqlite"
    if not db.is_file():
        return None
    store = SqliteStore.open_read_only(str(db))
    try:
        return artefact.recorded_text_root(store, data_dir)
    finally:
        store.close()


def load_sources(root: str | Path, *, corpus_id: str | None = None, max_docs: int | None = None,
                 project: str | None = None, data_dir: str | Path | None = None,
                 progress=None) -> tuple[CorpusSnapshot, DecodingTextReader]:
    """Enumerate the corpus under `root` with the engine's `discover()` and return the pair
    `SnapshotView` takes. Nothing is decoded here — the reader decodes on demand.

    `genre_label` is None and `stratum` is `"?"` for every document: a live corpus carries no
    ground truth.

    `project` / `data_dir` are recorded in `CorpusSnapshot.source` when the caller resolved the
    corpus from a project's environment, so the artefact is self-describing. They do not affect
    what is read.

    Read counts are logged explicitly, as `load_snapshot` does.
    """
    remote = is_remote(root)
    root = Path(root) if remote else Path(root).resolve()
    text_root = _decoded_text_root(data_dir) if remote else None
    if remote and text_root is None:
        raise FileNotFoundError(f"{ADAPTER}: {root} is a remote corpus and the project has no "
                                f"decoded text yet; run `sagekg decode --project {project}` first")
    if not remote and not root.is_dir():
        raise NotADirectoryError(f"{ADAPTER}: {root} is not a directory")

    paths = discover(root)
    n_found = len(paths)
    if max_docs is not None:
        paths = paths[:max_docs]

    docs: list[DocRecord] = []
    unminted: list[str] = []
    for i, p in enumerate(paths):
        if progress and i and i % 1000 == 0:
            progress(f"corpus: {i}/{len(paths)} documents hashed")
        try:
            src = mint_source(p, sources_dir=root)
        except (OSError, ValueError) as exc:
            # An unreadable file or a suffix `discover` admits and `infer_format` does not.
            # Counted and named, never fatal.
            unminted.append(f"{p.name}: {type(exc).__name__}: {exc}")
            continue
        docs.append(DocRecord(
            doc_id=src.doc_id,
            text_path=str(p),
            genre_label=None,
            stratum="?",
            filename=src.filename,                     # +3.0 in the classifier
            fmt=src.format.value,                      # +1.0
            content_hash=src.content_hash,
            # Not filled: it would force decoding the whole corpus at load. The stages accept None.
            meaningful_text_len=None,
            extra={
                "rel_path": src.rel_path,              # read by the path-artefact date check
                "dir": str(Path(src.rel_path).parent.as_posix()),
                "decoder_version": src.decoder_version,
            },
            # `Source.valid_time` (None until the resolver runs) and `Source.authority` (enum
            # default LOW) are not carried: at mint time neither is a fact about the corpus.
        ))

    log.info("%s: %d document(s) under %s%s%s", ADAPTER, len(docs), root,
             f" (of {n_found} found; --limit)" if max_docs is not None and n_found > len(docs)
             else "",
             f", {len(unminted)} skipped: {'; '.join(unminted[:5])}" if unminted else "")
    if not docs:
        log.warning("%s: no document under %s — `orchestrate.drivers.discover` admits a fixed set "
                    "of suffixes (.pdf .pptx .docx .xlsx .xlsm .csv .txt .md .markdown .html .htm "
                    ".json and the image formats); anything else is not a document to this engine",
                    ADAPTER, root)

    where = [f"{ADAPTER}({root})"]
    if project:
        where.append(f"project={project}")
    if data_dir:
        where.append(f"data_dir={data_dir}")
    snapshot = CorpusSnapshot(
        corpus_id=corpus_id or root.name,
        docs=tuple(docs),
        label_map={},
        source=" ".join(where),
        # No `declared_hash`: a live directory publishes no freeze digest. Identity comes from
        # `snapshot_hash()`, which covers every document's `content_hash`.
        declared_hash=None,
    )
    if remote:
        return snapshot, DecodedTextReader(sources_dir=root, text_root=text_root)
    return snapshot, DecodingTextReader(sources_dir=root)
