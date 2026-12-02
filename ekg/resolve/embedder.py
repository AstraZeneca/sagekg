"""The vector-store `Embedder` behind the `rag`-tier resolver backend.

`StrategyRag` (backends.py) does embedding search over a vocabulary's terms but
returns nothing without an `Embedder`. This module provides one: it embeds each
`VocabularyTerm`'s label and synonyms once, indexes the vectors, and answers
`query(text) -> [(term_id, score)]` by nearest neighbour. It is separate from
query-time retrieval over KB nodes (`ekg.embed`, a different model and table).

Design (domain-agnostic; the store holds only `(term_id, text, vector)`):
  * model: pluggable `EmbedModel` with `embed(texts) -> vectors`. The default
    `HashEmbedder` is deterministic and offline, which keeps tests hermetic; a
    semantic model is a drop-in replacement.
  * store: one float64 matrix per indexed batch, shortlisted by numpy and re-ranked by the
    pure-Python `_cosine` over the same float64 values (see `query`). With a `cache_dir`, each
    batch's matrix is saved as `.npy` and memory-mapped on the next load, so a vocabulary is
    embedded once, not on every resolve run.
  * id namespacing: several `rag` vocabs may share one Embedder. Term ids are
    namespaced `<vocab>:<id>`; `StrategyRag` keeps only ids in its own term set.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Protocol

from .models import VocabularyTerm


class EmbedModel(Protocol):
    """A text→vector model. Subclass/adapt a real provider; default is deterministic."""

    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Deterministic, offline embedding with no semantic meaning; a lexical proxy for tests
    and model-free runs.

    Each surface is feature-hashed on its character n-grams into a `dim`-vector: a hash
    per n-gram picks a bucket and sign. Distinct strings get near-orthogonal sparse
    vectors, identical strings score cosine 1.0, and near-duplicates sharing n-grams
    score partially."""

    model = "hash-ngram"

    def __init__(self, dim: int = 1024, ngram: int = 3) -> None:
        self.dim = dim
        self._n = ngram

    @property
    def cache_id(self) -> str:
        """Everything that decides a vector, so a cached matrix is reused only for the same model."""
        return f"{self.model}-d{self.dim}-n{self._n}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            s = f"^{(t or '').lower().strip()}$"
            grams = [s[i:i + self._n] for i in range(max(1, len(s) - self._n + 1))]
            vec = [0.0] * self.dim
            for g in grams:
                h = hashlib.sha1(g.encode("utf-8")).digest()
                bucket = int.from_bytes(h[:4], "big") % self.dim
                sign = 1.0 if h[4] & 1 else -1.0
                vec[bucket] += sign
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            out.append([x / norm for x in vec])
        return out


def _term_surfaces(term: VocabularyTerm) -> list[str]:
    """The surfaces a mention might match: the label and each synonym, embedded
    separately (a mention names one surface), deduped, blanks dropped."""
    seen: set[str] = set()
    out: list[str] = []
    for s in (term.label, *term.synonyms):
        s = (s or "").strip()
        k = s.lower()
        if s and k not in seen:
            seen.add(k)
            out.append(s)
    return out


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # inputs are unit-normalised by the model


# A vector whose numpy score is this close to the k-th best is re-scored exactly (see `query`).
_SHORTLIST_SLACK = 1e-9


#: Surfaces embedded per model call while building a batch, so the Python lists a model returns
#: stay small; each chunk goes straight into the batch's float64 matrix.
_EMBED_CHUNK = 4096


class VectorStoreEmbedder:
    """The injected `Embedder` (satisfies backends.Embedder). Holds one model and a local
    vector index shared across a project's `rag` vocabularies; ids are `<namespace>:<term_id>`.

    Terms are loaded once and queried per mention. `index_terms` is called by the loader when
    it builds a StrategyRag; `query` is called by StrategyRag.search.

    Vectors are held as float64 matrices only, one per indexed batch. With
    `cache_dir` and a model that states a `cache_id`, a batch is saved and memory-mapped on the
    next load; the cache key covers the model and every (id, surface), so any change re-embeds."""

    def __init__(self, model: EmbedModel | None = None, *, cache_dir: str | Path | None = None) -> None:
        self._model = model or HashEmbedder()
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._ids: list[str] = []
        self._blocks: list = []      # float64 matrices, one per index_terms batch
        self._starts: list[int] = []  # row offset of each block in `_ids`
        self._seen: set[str] = set()

    def index_terms(self, namespace: str, terms: list[VocabularyTerm]) -> None:
        """Embed each of a term's surfaces as its own vector pointing to `<namespace>:<id>`,
        so a query matching any one surface finds the term. Idempotent per term."""
        pending_ids: list[str] = []
        pending_txt: list[str] = []
        for t in terms:
            key = f"{namespace}:{t.id}"
            if key in self._seen:
                continue
            self._seen.add(key)
            for surface in _term_surfaces(t):
                pending_ids.append(key)       # many surfaces -> same term id
                pending_txt.append(surface)
        if not pending_txt:
            return
        block = self._cached_block(namespace, pending_ids, pending_txt)
        self._starts.append(len(self._ids))
        self._ids.extend(pending_ids)
        self._blocks.append(block)

    def _cached_block(self, namespace: str, ids: list[str], texts: list[str]):
        import numpy as np

        cache_id = getattr(self._model, "cache_id", None)
        path = None
        if self._cache_dir is not None and cache_id:
            digest = hashlib.sha256(cache_id.encode("utf-8"))
            for i, t in zip(ids, texts):
                digest.update(f"{i}\t{t}\n".encode("utf-8"))
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in namespace)
            path = self._cache_dir / f"rag-{safe}-{digest.hexdigest()[:24]}.npy"
            if path.is_file():
                block = np.load(path, mmap_mode="r")
                if block.shape == (len(texts), self._model.dim):
                    return block
        block = np.empty((len(texts), self._model.dim), dtype=np.float64)
        for start in range(0, len(texts), _EMBED_CHUNK):
            chunk = texts[start:start + _EMBED_CHUNK]
            block[start:start + len(chunk)] = np.asarray(self._model.embed(chunk), dtype=np.float64)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            staged = path.with_name(path.name + f".{os.getpid()}.tmp")
            with open(staged, "wb") as f:
                np.save(f, block)
            os.replace(staged, path)
            block = np.load(path, mmap_mode="r")
        return block

    def _vector(self, i: int) -> list[float]:
        """Vector `i` as the model returned it (the same float64 values)."""
        b = max(k for k, start in enumerate(self._starts) if start <= i)
        return self._blocks[b][i - self._starts[b]].tolist()

    def query(self, text: str, max_results: int) -> list[tuple[str, float]]:
        """Nearest terms to `text` as (namespaced term_id, score); StrategyRag strips the
        namespace and filters by its own term set."""
        if not self._ids or max_results < 1:
            return []
        import numpy as np  # here, not at module top: `ekg.cli` imports this module at startup

        q = self._model.embed([text])[0]
        qv = np.asarray(q, dtype=np.float64)
        # numpy only shortlists; the returned scores are `_cosine`'s over the same float64
        # values, ranked by (-score, index), so the result is identical to a full pure-Python
        # scan. numpy and `_cosine` differ by float rounding (~1e-13), well inside
        # _SHORTLIST_SLACK, so every vector that could tie or beat the k-th is kept.
        approx = np.concatenate([block @ qv for block in self._blocks])
        k = min(max_results, len(approx))
        kth = np.partition(approx, len(approx) - k)[len(approx) - k]
        shortlist = np.flatnonzero(approx >= kth - _SHORTLIST_SLACK)
        scored = sorted(
            ((int(i), _cosine(q, self._vector(int(i)))) for i in shortlist), key=lambda x: (-x[1], x[0])
        )
        return [(self._ids[i], score) for i, score in scored[:max_results]]
