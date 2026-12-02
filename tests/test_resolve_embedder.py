"""The vector-store Embedder seam for the `rag`-tier resolver backend."""
from __future__ import annotations

import pytest

from ekg.resolve.backends import StrategyRag
from ekg.resolve.embedder import HashEmbedder, VectorStoreEmbedder, _cosine
from ekg.resolve.models import VocabularyTerm


def _term(i, label, syns=()):
    return VocabularyTerm(id=f"T:{i}", label=label, synonyms=list(syns))


def test_hash_embedder_deterministic_and_collision_resistant():
    he = HashEmbedder()
    a1 = he.embed(["retroperitoneal sarcoma"])[0]
    a2 = he.embed(["retroperitoneal sarcoma"])[0]
    assert _cosine(a1, a2) == pytest.approx(1.0)  # identical text -> identical vector
    # distinct short surfaces do not collide (ngram hashing)
    labels = ["diabetes", "lung cancer", "sarcoma", "melanoma", "leukemia", "glioma"]
    vs = [he.embed([x])[0] for x in labels]
    mx = max(_cosine(vs[i], vs[j]) for i in range(len(vs)) for j in range(i + 1, len(vs)))
    assert mx < 0.9


def test_rag_exact_label_and_synonym_hit():
    terms = [
        _term(1, "retroperitoneal sarcoma", ["RPS"]),
        _term(2, "lung cancer", ["pulmonary carcinoma"]),
        _term(3, "acute myeloid leukemia", ["AML"]),
    ]
    rag = StrategyRag("v", terms, embedder=VectorStoreEmbedder())
    # exact label
    assert rag.search("lung cancer", 3)[0].id == "T:2"
    # synonym surface resolves to the same term (per-surface indexing)
    assert any(t.id == "T:3" for t in rag.search("pulmonary carcinoma" and "AML", 3))


def test_rag_dedups_one_term_per_result():
    # a term with many synonyms must appear once, not once per synonym-vector
    t = _term(1, "alpha", ["a", "aa", "aaa", "alph"])
    rag = StrategyRag("v", [t, _term(2, "beta")], embedder=VectorStoreEmbedder())
    hits = rag.search("alpha", 5)
    assert [h.id for h in hits].count("T:1") == 1


def test_rag_non_blocking_without_embedder():
    rag = StrategyRag("v", [_term(1, "x")], embedder=None)
    assert rag.search("x", 3) == []  # a miss returns empty, never blocks


def test_shared_embedder_namespaces_across_vocabs():
    # one embedder, two vocabs sharing a term-id string -> no cross-talk
    emb = VectorStoreEmbedder()
    r1 = StrategyRag("voc1", [_term(1, "aspirin")], embedder=emb)
    r2 = StrategyRag("voc2", [_term(1, "ibuprofen")], embedder=emb)
    assert r1.search("aspirin", 3)[0].label == "aspirin"
    assert r2.search("ibuprofen", 3)[0].label == "ibuprofen"
    # querying voc1 for voc2's surface returns nothing from voc1 (filtered by its term set)
    assert r1.search("ibuprofen", 3) == [] or r1.search("ibuprofen", 3)[0].label == "aspirin"


# --- numpy shortlist == a full pure-Python scan ----------------------------------------------

def _full_scan(emb, text, max_results):
    """Reference query: score every vector in pure Python and sort."""
    if not emb._ids:
        return []
    q = emb._model.embed([text])[0]
    scored = sorted(
        ((emb._ids[i], _cosine(q, emb._vector(i))) for i in range(len(emb._ids))),
        key=lambda x: -x[1],
    )
    return scored[:max_results]


_QUERIES = ["lung cancer", "alpha", "AML", "a", "", "zzzz", "Ω-3 σ", "carcinoma of lung",
            "pembrolizumab", "PD-1", "x" * 200, "acute myeloid"]


def _vocab_embedder(model=None):
    emb = VectorStoreEmbedder(model)
    words = ["lung", "cancer", "alpha", "beta", "sarcoma", "leukemia", "myeloid", "acute",
             "carcinoma", "pd-1", "pd-l1", "inhibitor"]
    terms = [_term(i, f"{words[i % 12]} {words[(i * 7) % 12]}", [words[(i * 5) % 12], "shared"])
             for i in range(300)]  # repeated label/synonym text -> identical vectors -> exact ties
    emb.index_terms("v", terms)
    return emb


@pytest.mark.parametrize("k", [1, 5, 25, 2000])
def test_query_matches_full_scan_including_ties(k):
    emb = _vocab_embedder()
    for text in _QUERIES:
        assert emb.query(text, k) == _full_scan(emb, text, k), text


class _DenseModel:
    """Dense vectors whose scores sit 1e-16 apart: numpy and Python round them differently."""
    dim = 64

    def embed(self, texts):
        import math
        import random
        out = []
        for t in texts:
            rnd = random.Random(t[:3])  # the first 3 chars fix the vector...
            v = [rnd.gauss(0, 1) for _ in range(self.dim)]
            v[0] += len(t) * 1e-16      # ...and the length nudges it by less than rounding
            n = math.sqrt(sum(x * x for x in v))
            out.append([x / n for x in v])
        return out


def test_query_matches_full_scan_on_near_ties():
    emb = VectorStoreEmbedder(_DenseModel())
    emb.index_terms("v", [_term(i, f"ab{'c' * (i % 40)}", [f"q{i % 7}x"]) for i in range(200)])
    for text in ["abc", "abcccc", "q3x", "q3xyz", "zz"]:
        for k in (1, 5, 25):
            assert emb.query(text, k) == _full_scan(emb, text, k), (text, k)


def test_query_sees_terms_indexed_after_a_query():
    emb = _vocab_embedder()
    emb.query("lung cancer", 5)                      # builds the numpy matrix
    emb.index_terms("w", [_term(900, "lung cancer")])  # the index grows afterwards
    got = emb.query("lung cancer", 25)
    assert got == _full_scan(emb, "lung cancer", 25)
    assert "w:T:900" in [i for i, _ in got]


def test_query_edge_cases():
    assert VectorStoreEmbedder().query("x", 5) == []  # empty index
    emb = _vocab_embedder()
    assert emb.query("alpha", 0) == []


class _PermutedModel:
    """Every term vector is a permutation of one vector and the query is uniform, so all scores
    tie exactly in `_cosine`, while numpy's summation order rounds them apart."""
    dim = 257

    def embed(self, texts):
        import math
        import random
        base = [random.Random(0).uniform(0.1, 1.0) * (10.0 ** (j % 9 - 4)) for j in range(self.dim)]
        out = []
        for t in texts:
            if t.startswith("q"):
                out.append([1.0 / math.sqrt(self.dim)] * self.dim)
                continue
            v = base[:]
            random.Random(t).shuffle(v)
            n = math.sqrt(sum(x * x for x in v))
            out.append([x / n for x in v])
        return out


def test_query_keeps_tied_vectors_that_numpy_rounds_below_the_kth():
    emb = VectorStoreEmbedder(_PermutedModel())
    emb.index_terms("v", [_term(i, f"t{i}") for i in range(400)])
    for k in (1, 3, 25):
        assert emb.query("q", k) == _full_scan(emb, "q", k), k


# --------------------------------------------------------------------------- the on-disk cache
class _CountingHash(HashEmbedder):
    def __init__(self):
        super().__init__()
        self.embedded = 0

    def embed(self, texts):
        self.embedded += len(texts)
        return super().embed(texts)


def _terms(n, extra=""):
    return [_term(i, f"term {i}{extra}", [f"syn {i}"]) for i in range(n)]


def test_a_cached_vocabulary_is_not_embedded_again(tmp_path):
    first = _CountingHash()
    a = VectorStoreEmbedder(first, cache_dir=tmp_path)
    a.index_terms("v", _terms(50))
    assert first.embedded == 100 and list(tmp_path.glob("rag-v-*.npy"))
    second = _CountingHash()
    b = VectorStoreEmbedder(second, cache_dir=tmp_path)
    b.index_terms("v", _terms(50))
    assert second.embedded == 0, "the matrix came from the cache"
    for text in ("term 7", "syn 33", "zzz"):
        assert b.query(text, 5) == a.query(text, 5) == _full_scan(b, text, 5)


def test_a_changed_vocabulary_is_embedded_again(tmp_path):
    VectorStoreEmbedder(_CountingHash(), cache_dir=tmp_path).index_terms("v", _terms(50))
    again = _CountingHash()
    VectorStoreEmbedder(again, cache_dir=tmp_path).index_terms("v", _terms(50, extra=" b"))
    assert again.embedded == 100 and len(list(tmp_path.glob("rag-v-*.npy"))) == 2


def test_a_model_without_a_cache_id_is_never_cached(tmp_path):
    emb = VectorStoreEmbedder(_DenseModel(), cache_dir=tmp_path)
    emb.index_terms("v", _terms(20))
    assert not list(tmp_path.glob("*.npy"))
    assert emb.query("term 3", 3) == _full_scan(emb, "term 3", 3)


def test_vectors_are_held_as_float64_matrices_only():
    import numpy as np
    emb = _vocab_embedder()
    assert not hasattr(emb, "_vecs")
    assert all(b.dtype == np.float64 for b in emb._blocks)
