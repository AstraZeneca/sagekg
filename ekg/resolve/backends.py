"""Scale-tiered read-only vocabulary backends: enum, tree, rag.

`enum` is a flat dict (< 100 terms); `tree` adds hierarchy via parent/child
adjacency (< 1000); `rag` does embedding search via an injected `Embedder` and
returns no results, rather than failing, when no embedder is configured.
"""

from __future__ import annotations

import heapq
import threading
from collections import defaultdict, deque
from difflib import SequenceMatcher, get_close_matches
from typing import Protocol

from .models import VocabularyInfo, VocabularyStrategy, VocabularyTerm


def _trigrams(s: str) -> set[str]:
    return {s[i:i + 3] for i in range(len(s) - 2)}


class _SearchIndex:
    """Indexes that make `_Indexed.search` fast with the same results.

    Substring: a trigram inverted index over every (lowered label or synonym, term) row; a query
    of 3 or more characters can only be inside a row holding all its trigrams. Fuzzy: the
    surfaces `get_close_matches` scores, in the same order, with their lengths and character
    counts, so a surface whose `real_quick_ratio` or `quick_ratio` upper bound is below the
    cutoff is skipped; `difflib` would discard it after the same checks."""

    _ALPHABET = 63   # most frequent characters get a column; the rest share one overflow column

    def __init__(self, terms: list[VocabularyTerm], surfaces: list[str]) -> None:
        import numpy as np

        self.terms = terms
        rows_s: list[str] = []
        rows_t: list[int] = []
        for ti, t in enumerate(terms):
            for s in (t.label, *t.synonyms):
                rows_s.append(s.lower())
                rows_t.append(ti)
        self.rows_s, self.rows_t = rows_s, np.array(rows_t, dtype=np.int32)
        post: dict[str, list[int]] = defaultdict(list)
        for ri, s in enumerate(rows_s):
            for g in _trigrams(s):
                post[g].append(ri)
        self.post = {g: np.array(v, dtype=np.int32) for g, v in post.items()}
        self.surf = surfaces
        self.lens = np.array([len(s) for s in surfaces], dtype=np.int64)
        freq: dict[str, int] = defaultdict(int)
        for s in surfaces:
            for c in s:
                freq[c] += 1
        alpha = [c for c, _n in sorted(freq.items(), key=lambda x: (-x[1], x[0]))[:self._ALPHABET]]
        self.cmap = {c: i for i, c in enumerate(alpha)}
        self.other = len(alpha)
        counts = np.zeros((len(surfaces), self.other + 1), dtype=np.int32)
        for r, s in enumerate(surfaces):
            for c in s:
                counts[r, self.cmap.get(c, self.other)] += 1
        self.counts = counts

    def substring(self, q: str, max_results: int) -> list[VocabularyTerm]:
        """Terms with `q` inside their label or a synonym, in term order, at most
        `max_results`; `q` has at least 3 characters."""
        import numpy as np

        lists = []
        for g in _trigrams(q):
            p = self.post.get(g)
            if p is None:
                return []
            lists.append(p)
        lists.sort(key=len)
        cand = lists[0]
        for p in lists[1:]:
            cand = np.intersect1d(cand, p, assume_unique=True)
            if not len(cand):
                return []
        hit = sorted({int(self.rows_t[r]) for r in cand if q in self.rows_s[r]})
        return [self.terms[i] for i in hit[:max_results]]

    def close(self, q: str, n: int, cutoff: float = 0.6) -> list[str]:
        """`get_close_matches(q, surfaces, n, cutoff)`, same list in the same order."""
        import numpy as np

        lq = len(q)
        if lq == 0 or n <= 0:
            return get_close_matches(q, self.surf, n, cutoff)
        lens = self.lens
        rows = np.nonzero(2.0 * np.minimum(lens, lq) / (lens + lq) >= cutoff)[0]   # real_quick_ratio
        qv = np.zeros(self.other + 1, dtype=np.int32)
        for c in q:
            qv[self.cmap.get(c, self.other)] += 1
        bound = 2.0 * np.minimum(self.counts[rows], qv).sum(axis=1) / (lens[rows] + lq)
        keep = bound >= cutoff                                                    # >= quick_ratio
        rows, bound = rows[keep], bound[keep]
        s = SequenceMatcher()
        s.set_seq2(q)
        heap: list[tuple[float, str]] = []   # the n best (score, surface), as nlargest keeps them
        for k in np.argsort(-bound, kind="stable"):
            if len(heap) >= n and bound[k] < heap[0][0]:
                break   # no later surface can score above the n-th best
            x = self.surf[rows[k]]
            s.set_seq1(x)
            if s.real_quick_ratio() >= cutoff and s.quick_ratio() >= cutoff:
                score = s.ratio()
                if score >= cutoff:
                    if len(heap) < n:
                        heapq.heappush(heap, (score, x))
                    elif (score, x) > heap[0]:
                        heapq.heapreplace(heap, (score, x))
        return [x for _score, x in sorted(heap, reverse=True)]


class _Indexed:
    """Shared id/label/synonym index for enum + tree."""

    def __init__(self, name: str, terms: list[VocabularyTerm]) -> None:
        self._name = name
        self._search_index: _SearchIndex | None = None
        self._search_index_lock = threading.Lock()
        self._by_id: dict[str, VocabularyTerm] = {t.id: t for t in terms}
        # A surface can map to several terms (ontology homonyms). Keep all so search
        # surfaces the ambiguity for context disambiguation.
        self._surface_to_ids: dict[str, list[str]] = {}
        for t in terms:
            for surface in (t.label, *t.synonyms):
                ids = self._surface_to_ids.setdefault(surface.lower(), [])
                if t.id not in ids:
                    ids.append(t.id)

    def lookup(self, term_code: str) -> VocabularyTerm | None:
        return self._by_id.get(term_code)

    def validate(self, term_code: str) -> tuple[bool, str | None]:
        if term_code in self._by_id:
            return True, None
        close = get_close_matches(term_code, list(self._by_id), n=1, cutoff=0.6)
        return False, (close[0] if close else None)

    def _index(self) -> _SearchIndex:
        """The search index, built on first use (one build, also under concurrent searches)."""
        idx = self._search_index
        if idx is None:
            with self._search_index_lock:
                idx = self._search_index
                if idx is None:
                    idx = _SearchIndex(list(self._by_id.values()), list(self._surface_to_ids))
                    self._search_index = idx
        return idx

    def search(self, query: str, max_results: int = 10) -> list[VocabularyTerm]:
        """Exact surface → every term sharing it; else terms with the query inside a label or
        synonym; else `difflib` close matches (cutoff 0.6). Same results as `_search_linear`,
        through `_SearchIndex`."""
        if max_results <= 0:
            return self._search_linear(query, max_results)
        q = query.lower()
        if q in self._surface_to_ids:  # exact surface -> every term sharing it
            return [self._by_id[i] for i in self._surface_to_ids[q]][:max_results]
        if len(q) < 3:   # no trigram to index on
            return self._search_linear(query, max_results)
        idx = self._index()
        results = idx.substring(q, max_results)
        if not results:
            for label in idx.close(q, max_results):
                for i in self._surface_to_ids[label]:
                    term = self._by_id[i]
                    if term not in results:
                        results.append(term)
        return results[:max_results]

    def _search_linear(self, query: str, max_results: int = 10) -> list[VocabularyTerm]:
        """The reference search: every term scanned, `get_close_matches` over every surface."""
        q = query.lower()
        if q in self._surface_to_ids:  # exact surface -> every term sharing it
            return [self._by_id[i] for i in self._surface_to_ids[q]][:max_results]
        results: list[VocabularyTerm] = []
        for term in self._by_id.values():
            if q in term.label.lower() or any(q in s.lower() for s in term.synonyms):
                results.append(term)
                if len(results) >= max_results:
                    return results
        if not results:
            for label in get_close_matches(q, list(self._surface_to_ids), n=max_results, cutoff=0.6):
                for i in self._surface_to_ids[label]:
                    term = self._by_id[i]
                    if term not in results:
                        results.append(term)
        return results[:max_results]


class StrategyEnum(_Indexed):
    """Flat in-memory vocabulary (< 100 terms). No hierarchy."""

    def info(self) -> VocabularyInfo:
        return VocabularyInfo(
            name=self._name, strategy=VocabularyStrategy.ENUM, term_count=len(self._by_id)
        )

    def parents(self, term_code: str) -> list[VocabularyTerm]:
        return []

    def children(self, term_code: str) -> list[VocabularyTerm]:
        return []

    def ancestors(self, term_code: str, max_depth: int = 10) -> list[VocabularyTerm]:
        return []


class StrategyTree(_Indexed):
    """Hierarchy-aware vocabulary (< 1000 terms): parent/child adjacency + BFS."""

    def info(self) -> VocabularyInfo:
        return VocabularyInfo(
            name=self._name, strategy=VocabularyStrategy.TREE, term_count=len(self._by_id)
        )

    def parents(self, term_code: str) -> list[VocabularyTerm]:
        t = self._by_id.get(term_code)
        return [self._by_id[p] for p in t.parents if p in self._by_id] if t else []

    def children(self, term_code: str) -> list[VocabularyTerm]:
        t = self._by_id.get(term_code)
        return [self._by_id[c] for c in t.children if c in self._by_id] if t else []

    def ancestors(self, term_code: str, max_depth: int = 10) -> list[VocabularyTerm]:
        if term_code not in self._by_id:
            return []
        seen: set[str] = {term_code}
        out: list[VocabularyTerm] = []
        q: deque[tuple[str, int]] = deque([(term_code, 0)])
        while q:
            cur, depth = q.popleft()
            if depth >= max_depth:
                continue
            for p in self._by_id[cur].parents:
                if p in self._by_id and p not in seen:
                    seen.add(p)
                    out.append(self._by_id[p])
                    q.append((p, depth + 1))
        return out


class Embedder(Protocol):
    """The project's vector-store seam: embed and nearest-neighbour query."""

    def query(self, text: str, max_results: int) -> list[tuple[str, float]]:
        """Return (term_id, score) nearest neighbours."""


class StrategyRag:
    """Embedding-search backend (1000+ terms). Non-blocking without an embedder."""

    def __init__(self, name: str, terms: list[VocabularyTerm], embedder: Embedder | None = None) -> None:
        self._name = name
        self._by_id = {t.id: t for t in terms}
        self._embedder = embedder
        # One embedder is shared across a project's `rag` vocabs. If it can index
        # (VectorStoreEmbedder), index this vocab's terms under `name`, so returned ids
        # are `<name>:<term_id>` and do not collide across vocabs. Indexing is duck-typed
        # and optional; a query-only embedder still works.
        if embedder is not None and hasattr(embedder, "index_terms"):
            embedder.index_terms(name, terms)

    def info(self) -> VocabularyInfo:
        return VocabularyInfo(
            name=self._name, strategy=VocabularyStrategy.RAG, term_count=len(self._by_id)
        )

    def search(self, query: str, max_results: int = 10) -> list[VocabularyTerm]:
        if self._embedder is None:  # no embedder -> no results, never an error
            return []
        # over-fetch: one term has several surface-vectors (label+synonyms), so ask for
        # more raw hits than distinct terms wanted, then dedup below to `max_results`.
        hits = self._embedder.query(query, max_results * 5)
        # Ids may be namespaced `<vocab>:<term_id>` by a shared store; strip the vocab
        # prefix and keep only hits belonging to this vocabulary's term set.
        out: list[VocabularyTerm] = []
        emitted: set[str] = set()
        for tid, _ in hits:
            raw = tid[len(self._name) + 1:] if tid.startswith(self._name + ":") else tid
            if raw in emitted:  # one term can surface via several of its synonym vectors
                continue
            term = self._by_id.get(raw)
            if term is not None:
                emitted.add(raw)
                out.append(term)
                if len(out) >= max_results:
                    break
        return out

    def lookup(self, term_code: str) -> VocabularyTerm | None:
        return self._by_id.get(term_code)

    def validate(self, term_code: str) -> tuple[bool, str | None]:
        return (term_code in self._by_id), None

    def parents(self, term_code: str) -> list[VocabularyTerm]:
        return []

    def children(self, term_code: str) -> list[VocabularyTerm]:
        return []

    def ancestors(self, term_code: str, max_depth: int = 10) -> list[VocabularyTerm]:
        return []
