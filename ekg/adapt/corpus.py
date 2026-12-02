"""`CorpusView`: everything a corpus consumer is allowed to know about a corpus.

The consumers are the four stages in `adapt/`; "miner" below names that role. A consumer
receives a `CorpusView` and a grouping, and neither has a method that could tell it which
corpus it is looking at, so no stage can special-case a particular corpus. Corpus-specific
knowledge stays in `ports/`.

`CorpusView` is `contract.TextReader` plus the document list, with one derived accessor that
must not be re-implemented per consumer (`window`), and three adapters:

  `SnapshotView`  wraps any `(CorpusSnapshot, TextReader)` pair. Every operator-named corpus
                  arrives through here: `load_snapshot` for a frozen, pre-decoded one,
                  `ports/sources.py` for a live directory read with the engine's `discover()`
                  and decode.
  `FolderView`    walks a plain directory with no ekg import: no labels, real filenames and
                  folder structure. Used by tests only; it cannot read PDFs. It is also the only
                  adapter on which filename, format and path signals carry information: a
                  frozen slice stores documents as content-addressed `d_<hash>.txt`, where those
                  classifier terms are inert.
  `MemoryView`    documents as strings, for testing a consumer on a small corpus with
                  hand-computed expected counts and no store, ekg or filesystem.

`window`: the engine's classifier matches lowercase plain substrings (not tokenised, not
word-bounded, not stemmed) over the first `cue_scan_chars` characters. A consumer that
enumerated candidates from different text would propose strings the measurer can never
confirm. The window is therefore computed in one place (`audit.cues.classifier_window`), used
by `CueHitTable.observe` and by every consumer through `CorpusView.window`, and a test asserts
the two agree.

`cue_scan_chars` is never defaulted here; it must be passed in from the profile snapshot.
`CueHitTable` raises on `scan_chars <= 0`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Protocol, Sequence, runtime_checkable

from .audit.cues import classifier_window
from .contract import CorpusSnapshot, DocRecord, TextReader, canonical_hash

#: Suffix -> the `fmt` token the engine's format term would see. An unknown suffix becomes its
#: own token rather than a guess.
_FMT_BY_SUFFIX = {
    ".txt": "txt", ".md": "md", ".markdown": "md", ".pdf": "pdf", ".docx": "docx",
    ".doc": "doc", ".pptx": "pptx", ".ppt": "ppt", ".xlsx": "xlsx", ".csv": "csv",
    ".json": "json", ".jsonl": "jsonl", ".html": "html", ".htm": "html", ".xml": "xml",
}


@runtime_checkable
class CorpusView(Protocol):
    """Everything a miner may know: no corpus name and no label access.

    Labels reach a miner only through a `GroupMap` produced by a caller-chosen `Grouper`, so a
    miner cannot detect a labelled benchmark corpus and behave differently on it.
    """

    @property
    def corpus_id(self) -> str: ...
    @property
    def docs(self) -> Sequence[DocRecord]: ...
    def read(self, doc: DocRecord, limit: int | None = None) -> str | None: ...
    def snapshot(self) -> CorpusSnapshot: ...

    def window(self, doc: DocRecord, scan_chars: int) -> str | None:
        """The exact string the classifier would match against, or None if unreadable."""

    def raw_window(self, doc: DocRecord, scan_chars: int) -> str | None:
        """The same window before lowercasing, for consumers that read case as a signal."""


class _BaseView:
    """Shared `window` + iteration so the three adapters cannot drift from each other."""

    def raw_window(self, doc: DocRecord, scan_chars: int) -> str | None:
        """Truncated but not lowercased.

        Heading shape (all caps, title case) is lost in the lowercased classifier window. An
        enumerator that needs case reads this and lowercases the candidate it emits. For ASCII,
        `s.lower()` is a substring of `w.lower()` exactly when `s` is a substring of `w`; this
        does not hold for every language (Turkish dotted I, German sharp S).
        """
        text = self.read(doc, limit=scan_chars)          # type: ignore[attr-defined]
        return None if text is None else text[:scan_chars]

    def window(self, doc: DocRecord, scan_chars: int) -> str | None:
        text = self.read(doc, limit=scan_chars)          # type: ignore[attr-defined]
        if text is None:
            return None
        return classifier_window(text, scan_chars)

    def windows(self, scan_chars: int, *, progress=None
                ) -> Iterator[tuple[DocRecord, str]]:
        """Yield `(doc, window)` for readable documents; unreadable ones are skipped.

        The caller counts skips against `len(self.docs)` and records them in the artefact.
        """
        for i, doc in enumerate(self.docs):             # type: ignore[attr-defined]
            if progress and i and i % progress == 0:
                print(f"    ... {i} documents", flush=True)
            w = self.window(doc, scan_chars)
            if w is not None:
                yield doc, w

    def __len__(self) -> int:
        return len(self.docs)                            # type: ignore[attr-defined]


@dataclass
class SnapshotView(_BaseView):
    """A `(CorpusSnapshot, TextReader)` pair as a `CorpusView`. The adapter for ported corpora."""

    _snapshot: CorpusSnapshot
    _reader: TextReader

    @property
    def corpus_id(self) -> str:
        return self._snapshot.corpus_id

    @property
    def docs(self) -> Sequence[DocRecord]:
        return self._snapshot.docs

    def read(self, doc: DocRecord, limit: int | None = None) -> str | None:
        return self._reader.read(doc, limit=limit)

    def snapshot(self) -> CorpusSnapshot:
        return self._snapshot


class FolderView(_BaseView):
    """A plain directory as a corpus: no labels, real filenames, real paths.

    Every document gets `extra["rel_path"]`, which `adapt/checks.py` reads to ask whether a
    date is a path artefact. `genre_label` is always None.

    Decoding is naive (`errors="replace"` over the requested window) and suits text files only;
    operator invocations use `ports/sources.py` and the engine's decode path. This view serves
    tests that run without ekg. `skipped_unsupported` counts files passed over.
    """

    def __init__(self, root: str | Path, *, suffixes: Sequence[str] | None = None,
                 follow_symlinks: bool = False, max_docs: int | None = None,
                 corpus_id: str | None = None) -> None:
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(f"FolderView: {self.root} is not a directory")
        self._suffixes = tuple(s.lower() for s in (suffixes or (".txt", ".md")))
        self._corpus_id = corpus_id or f"folder:{self.root.name}"
        self.unreadable: list[str] = []
        self.skipped_unsupported = 0
        self._docs = self._walk(follow_symlinks, max_docs)

    def _walk(self, follow_symlinks: bool, max_docs: int | None) -> list[DocRecord]:
        found: list[tuple[str, Path]] = []
        for dirpath, dirnames, filenames in os.walk(self.root, followlinks=follow_symlinks):
            dirnames.sort()
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if p.suffix.lower() not in self._suffixes:
                    self.skipped_unsupported += 1
                    continue
                rel = p.relative_to(self.root).as_posix()
                found.append((rel, p))
        if max_docs is not None:
            found = found[:max_docs]
        docs = []
        for rel, p in found:
            docs.append(DocRecord(
                doc_id=rel, text_path=str(p), genre_label=None, stratum="?",
                filename=p.name, fmt=_FMT_BY_SUFFIX.get(p.suffix.lower(), p.suffix.lstrip(".")),
                extra={"rel_path": rel, "dir": str(Path(rel).parent.as_posix())},
            ))
        return docs

    @property
    def corpus_id(self) -> str:
        return self._corpus_id

    @property
    def docs(self) -> Sequence[DocRecord]:
        return tuple(self._docs)

    def read(self, doc: DocRecord, limit: int | None = None) -> str | None:
        try:
            with open(doc.text_path, "r", encoding="utf-8", errors="replace") as fh:
                return fh.read() if limit is None else fh.read(limit)
        except OSError as exc:
            self.unreadable.append(f"{doc.doc_id}: {exc}")
            return None

    def snapshot(self) -> CorpusSnapshot:
        return CorpusSnapshot(
            corpus_id=self._corpus_id, docs=tuple(self._docs), label_map={},
            source=f"FolderView({self.root})",
            declared_hash=canonical_hash([d.doc_id for d in self._docs]),
        )


class MemoryView(_BaseView):
    """Documents as in-memory strings, for tests.

    `labels` lands in the snapshot's `label_map`, the same path a real labelled corpus uses.
    """

    def __init__(self, texts: Mapping[str, str], *, labels: Mapping[str, str] | None = None,
                 corpus_id: str = "memory", paths: Mapping[str, str] | None = None,
                 fmts: Mapping[str, str] | None = None) -> None:
        self._texts = dict(texts)
        self._corpus_id = corpus_id
        self._labels = dict(labels or {})
        paths = paths or {}
        fmts = fmts or {}
        self._docs = tuple(
            DocRecord(
                doc_id=d, text_path=paths.get(d, f"memory://{d}"),
                genre_label=self._labels.get(d), stratum=self._labels.get(d, "?"),
                filename=Path(paths.get(d, d)).name, fmt=fmts.get(d, "txt"),
                meaningful_text_len=len(t),
                extra={"rel_path": paths.get(d, d)},
            )
            for d, t in sorted(self._texts.items())
        )

    @property
    def corpus_id(self) -> str:
        return self._corpus_id

    @property
    def docs(self) -> Sequence[DocRecord]:
        return self._docs

    def read(self, doc: DocRecord, limit: int | None = None) -> str | None:
        t = self._texts.get(doc.doc_id)
        if t is None:
            return None
        return t if limit is None else t[:limit]

    def snapshot(self) -> CorpusSnapshot:
        return CorpusSnapshot(
            corpus_id=self._corpus_id, docs=self._docs, label_map=dict(self._labels),
            source="MemoryView", declared_hash=canonical_hash(sorted(self._texts)),
        )


def view_provenance(view: CorpusView) -> dict:
    """One reading of a corpus; `corpus_generations` turns readings into the artefact block."""
    snap = view.snapshot()
    return {
        "corpus_id": snap.corpus_id, "n_docs": len(snap.docs), "source": snap.source,
        "snapshot_hash": snap.snapshot_hash(), "declared_hash": snap.declared_hash,
        # Documents carrying a ground-truth label (not the size of `label_map`, which is a
        # coarsening map). Differs from `grouping.n_labelled`, the documents the model labelled.
        "n_labelled": sum(1 for d in snap.docs if d.genre_label),
        "view_class": type(view).__name__,
    }


#: The fields that identify a reading. Identity is the corpus's content, not an invocation count,
#: so re-running Stage 1 on an unchanged corpus appends no generation and keeps the digest.
READING_IDENTITY: tuple[str, ...] = ("corpus_id", "snapshot_hash", "declared_hash", "n_docs")


def corpus_generations(view: CorpusView, *, previous: Mapping | None = None) -> dict:
    """Build the `corpus` block: one entry per reading, in generation order.

    The history lets a growing corpus be re-measured while each leaf records which generation
    it was measured at (`checks.leaf_sample`).

    `previous` is the `corpus` block of the previous measurables artefact in the run directory;
    no separate state file is kept.

    A re-run over an unchanged corpus finds its reading already in the history and reuses that
    generation number, so nothing is appended and the digest does not move. A single-reading
    block without a `generation` key is read as generation 1.
    """
    reading = view_provenance(view)
    prev = list((previous or {}).get("generations") or ([] if not previous else [
        {**{k: v for k, v in previous.items() if k != "generations"}, "generation": 1}]))
    seen = next((g for g in prev
                 if all(g.get(k) == reading.get(k) for k in READING_IDENTITY)), None)
    if seen is not None:
        generations, generation = prev, int(seen.get("generation", 1))
    else:
        generation = max((int(g.get("generation", 0)) for g in prev), default=0) + 1
        generations = prev + [{**reading, "generation": generation}]
    return {
        "generation": generation,
        "n_generations": len(generations),
        "generations": generations,
        "means": ("one entry per READING of the corpus, oldest first. `generation` is the reading "
                  "THESE measurements were made over; an earlier entry is a reading an earlier "
                  "run made and is carried so a ruling carried forward from it can be traced to "
                  "the numbers it was made against. Two readings with the same corpus_id and "
                  "snapshot_hash are one generation, so re-running over an unchanged corpus adds "
                  "nothing. Entries are not required to name the same corpus: if generation 2 "
                  "reads a different root, that shows here, and no leaf claims to cover a "
                  "generation it was not measured at"),
    }


def current_reading(block: Mapping | None) -> dict:
    """The one reading a `corpus` block's numbers are over, whichever shape the block is in.

    Handles three shapes in one place: a generations block (the entry whose `generation`
    matches), a single-reading block (the block itself), and None (an empty dict, so a caller
    can `.get` safely).
    """
    block = block or {}
    gens = block.get("generations")
    if not gens:
        return {k: v for k, v in block.items() if k not in ("generations", "means")}
    want = block.get("generation")
    return next((g for g in gens if g.get("generation") == want), gens[-1])
