"""The seam: plain, frozen dataclasses the assay core consumes, with no ekg imports.

Everything ekg-shaped is confined to `ports/`, which converts live ekg objects into the
structures below; the core (`audit/`, `stages/`, `accept.py`, `stats.py`) only sees these.
This keeps the core testable on synthetic fixtures with no ekg, corpus or store, and keeps the
wiring one-way: `ekg/cli.py` declares the `profile-*` subcommands and builds the snapshots.

Every metric has one definition because the adapter imports the engine's constants rather than
restating them (`ProfileSnapshot.engine_constants`, `cue_scan_chars`). The cue-scan window
travels inside the snapshot, stamped with its origin, so an engine change cannot silently
desynchronise the assay.

Both snapshots are content-addressed: `snapshot_hash()` computes a digest from one canonical
form, so a later artefact can be proven to come from a given frozen corpus and profile.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Protocol


# --------------------------------------------------------------------------- profile


@dataclass(frozen=True)
class GenreSnapshot:
    """One genre, with its signals already resolved against the engine.

    `cues` and `filename_tokens` are the effective values the classifier uses: the engine's
    built-in library for this genre name unioned with what the profile declares, de-duplicated
    and lowercased, in the engine's order. The union rule lives in
    `ekg/classify/classify.py:_cues_for` and is not re-implemented here. An effective cue list
    that differs from the declared one means the engine contributed built-ins.
    """

    name: str
    authority: str
    cues: tuple[str, ...]
    filename_tokens: tuple[str, ...]
    formats: tuple[str, ...] = ()
    #: Cues the profile declared, before the union, so the audit can attribute a dead cue to
    #: the profile rather than to the engine's built-in library.
    declared_cues: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProfileSnapshot:
    """A frozen, quotable view of the profile under audit."""

    name: str
    version: str
    entity_types: tuple[str, ...]
    note_types: tuple[str, ...]
    genres: tuple[GenreSnapshot, ...]
    #: (entity_type, vocabulary, strategy)
    resolvers: tuple[tuple[str, str, str], ...] = ()
    guard_token_pairs: tuple[tuple[str, str], ...] = ()

    #: How much text the engine's deterministic cue scan reads, imported from the engine. The
    #: default 0 is deliberately invalid so a caller that forgets to pass it fails;
    #: `CueHitTable` refuses a zero window.
    cue_scan_chars: int = 0
    #: Engine scoring constants, pinned into the artefact so a reader can tell whether a
    #: later engine change invalidates these numbers.
    engine_constants: dict[str, float] = field(default_factory=dict)
    #: Where this snapshot came from, e.g. "ekg.profiles.<name> @ <git-sha>".
    source: str = "unknown"

    def genre(self, name: str) -> GenreSnapshot | None:
        for g in self.genres:
            if g.name == name:
                return g
        return None

    @property
    def genre_names(self) -> tuple[str, ...]:
        return tuple(g.name for g in self.genres)

    def snapshot_hash(self) -> str:
        return _canonical_hash(asdict(self))


# ---------------------------------------------------------------------------- corpus


@dataclass(frozen=True)
class DocRecord:
    """One document, as the assay sees it.

    `genre_label` is ground truth produced outside ekg (from source schema), or None when the
    corpus is unlabelled. Anything computed from it is a label-requiring estimate, never an
    observable.

    `stratum` is the prespecified sampling stratum. It defaults to the label when the corpus
    supplies no separate strata, but the two differ: a stratum is a sampling frame fixed in
    advance, a label is a per-document annotation.
    """

    doc_id: str
    text_path: str
    genre_label: str | None = None
    stratum: str = "?"
    filename: str = ""
    fmt: str = "txt"
    content_hash: str | None = None
    meaningful_text_len: int | None = None
    #: Free-form extras carried through to artefacts (valid_time, authority, source dump).
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CorpusSnapshot:
    """A frozen document set. `label_map` records label coarsening explicitly.

    A corpus may label at a finer grain than the profile's genres (several source labels coarsen
    to one genre). That mapping is a judgement, so it travels in the artefact instead of being
    applied silently. An unmapped label stays its own bucket, so a cue that fires only there
    remains visible.
    """

    corpus_id: str
    docs: tuple[DocRecord, ...]
    label_map: dict[str, str] = field(default_factory=dict)
    source: str = "unknown"
    #: The freeze digest published by the corpus builder, if any (slice.json's `slice_hash`).
    #: Recorded alongside our own so a mismatch is detectable.
    declared_hash: str | None = None

    def mapped_label(self, doc: DocRecord) -> str | None:
        if doc.genre_label is None:
            return None
        return self.label_map.get(doc.genre_label, doc.genre_label)

    @property
    def labelled(self) -> tuple[DocRecord, ...]:
        return tuple(d for d in self.docs if d.genre_label is not None)

    def snapshot_hash(self) -> str:
        """Identity of the document set, not of its bytes: doc_id + content_hash + label.

        Excludes text_path so a re-materialised slice at a new path hashes the same, and
        includes content_hash so re-decoded text does not.
        """
        rows = sorted(
            (d.doc_id, d.content_hash or "", d.genre_label or "", d.stratum) for d in self.docs
        )
        return _canonical_hash({"corpus_id": self.corpus_id, "rows": rows,
                                "label_map": self.label_map})


# ----------------------------------------------------------------------------- ports


@dataclass(frozen=True)
class Decision:
    """One document's deterministic-layer routing outcome.

    Carries the full `scores` vector, not just the winner, so callers can see how close the
    runner-up was, whether an exact tie was broken by declaration order, and whether anything
    scored at all.
    """

    genre: str | None
    confidence: float
    low_confidence: bool
    #: The engine's reason code when it short-circuited (e.g. empty text); None otherwise.
    reason: str | None = None
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def is_no_signal(self) -> bool:
        """True when a score vector exists but every genre scored zero.

        `_signal_scores` seeds every genre with 0.0, so the dict is never empty and
        `if not scores` cannot detect no-signal documents. `max()` over an all-zero vector
        returns the first-declared genre; `classify()` keeps that as a triage guess
        (confidence 0.0, `low_confidence=True`), but an audit must not score it as a correct
        prediction.
        """
        return bool(self.scores) and max(self.scores.values()) == 0.0


class ScoringPort(Protocol):
    """The engine's genre scorer, injected.

    Implemented in `ports/classifier.py` by calling the real `_signal_scores` /
    `_confidence` on a synthesised `DecodedDocument`, so the audit measures the shipped
    classifier rather than a lookalike. Tests inject a fake.
    """

    #: Human-readable provenance of this scorer, stamped into artefacts.
    origin: str

    def score(self, text: str, doc: DocRecord) -> dict[str, float]:
        """Per-genre signal scores for one document."""
        ...

    def confidence(self, scores: dict[str, float]) -> float:
        """The engine's leader/margin confidence for a score vector."""
        ...

    def threshold(self) -> float:
        """The engine's accept threshold (below it, classify escalates or quarantines)."""
        ...

    def decide(self, text: str, doc: DocRecord) -> Decision:
        """Full routing outcome for one document, at the deterministic layer only."""
        ...


class TextReader(Protocol):
    """Reads a document's text. A port so the core never touches a filesystem."""

    def read(self, doc: DocRecord, limit: int | None = None) -> str | None:
        """Text for `doc`, truncated to `limit` chars; None if unreadable."""
        ...


# ----------------------------------------------------------------------------- utils


def _canonical_hash(obj: object) -> str:
    """sha256 over a canonical JSON form. Stable across runs and Python versions:
    sorted keys, no whitespace, tuples and sets normalised to lists."""
    return hashlib.sha256(
        json.dumps(_normalise(obj), sort_keys=True, separators=(",", ":"),
                   ensure_ascii=True, default=str).encode()
    ).hexdigest()


def _normalise(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(k): _normalise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalise(v) for v in obj]
    if isinstance(obj, set):
        return sorted(_normalise(v) for v in obj)  # type: ignore[type-var]
    return obj


def canonical_hash(obj: object) -> str:
    """Public alias used by artefact writers, so every digest in the assay agrees."""
    return _canonical_hash(obj)
