"""The semantic layer (ekg.embed): node vectors written with their node, hybrid retrieval, the L1
gate's stand-out arm, lint's vector fill, and the gateway client. All offline: a concept-axis
fake stands in for the model, and a local HTTP server stands in for the gateway."""

from __future__ import annotations

import hashlib
import io
import json
import math
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from ekg.core import Authority, DocFormat, Node, Source, SourceLocus, Tier
from ekg.embed import GatewayEmbedder, _note_usage, embed_nodes, embed_texts, get_embedder, use_embedder
from ekg.lint import run_lint
from ekg.query import answer
from ekg.query import guardrails as gr
from ekg.query.query import retrieve
from ekg.store import NodeVectors

# Words that mean the same thing share an axis; every other word hashes to its own bucket. So
# "liver" and "hepatic" are close with no letters in common: what a real model gives and BM25 can't.
_CONCEPTS = {"liver": 0, "hepatic": 0, "hepatotoxicity": 0, "survival": 1, "mortality": 1,
             "dose": 2, "milligrams": 2, "dosage": 2}
_DIM = 4096  # wide enough that no two test words share a hash bucket


class ConceptEmbedder:
    model_id = "concept@4096"
    dim = _DIM

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        out = []
        for t in texts:
            v = [0.0] * _DIM
            for w in t.lower().replace(".", " ").replace("?", " ").split():
                axis = _CONCEPTS.get(w)
                if axis is None:
                    axis = 8 + int(hashlib.sha1(w.encode()).hexdigest(), 16) % (_DIM - 8)
                v[axis] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class MeteredEmbedder(ConceptEmbedder):
    """Reports usage the way the gateway client does: 10 tokens per text, one call per batch."""

    def embed(self, texts):
        _note_usage(10 * len(texts), 5)
        return super().embed(texts)


def _embed_rows(store, run_label):
    return {(r["unit_type"]): r for r in store._conn.execute(
        "SELECT unit_type, SUM(input_tokens) AS tokens, SUM(n_calls) AS calls, MIN(model) AS model "
        "FROM llm_usage WHERE run_label=? AND stage='embed' GROUP BY unit_type", (run_label,))}


class BrokenEmbedder(ConceptEmbedder):
    def embed(self, texts):
        raise ConnectionError("gateway down")


def _source(store, doc):
    store.add_source(Source(doc_id=doc, filename=doc, rel_path=doc, content_hash=doc,
                            format=DocFormat.PDF, doc_date=date(2024, 1, 1),
                            authority=Authority.MEDIUM))


def _note(nid, body, doc="A"):
    return Node(node_id=nid, tier=Tier.PRIMARY, type="safety", body=body,
                source_provenance=SourceLocus(doc_id=doc, page=1))


_FILLER = ["The steering committee met on Tuesday.", "Enrollment closed at forty sites.",
           "The protocol amendment added a cohort.", "Budget review is next quarter.",
           "Site monitoring visits were scheduled.", "The vendor contract was renewed.",
           "Recruitment slowed during the holidays.", "A new statistician joined the team.",
           "The database lock moved to March.", "Imaging reads are centralised."]


def _corpus(store, emb):
    _source(store, "A")
    notes = [_note(f"F{i}", b) for i, b in enumerate(_FILLER)]
    # 30 more, so the stand-out arm has room: with N scores one can sit at most sqrt(N-1) spreads out.
    notes += [_note(f"G{i}", f"Logistics memo {i} covers shipment {i} to depot {i}.")
              for i in range(30)]
    notes.append(_note("TOX", "Grade 3 hepatotoxicity was seen in two patients."))
    store.add_nodes(notes, vectors=embed_nodes(notes, emb))
    return notes


# ------------------------------------------------------------------------------- store
def test_vector_written_with_node_and_dropped_when_content_changes(store):
    emb = ConceptEmbedder()
    _source(store, "A")
    n = _note("N1", "Hepatic enzymes rose.")
    store.add_nodes([n], vectors=embed_nodes([n], emb))
    assert store.vector_count(emb.model_id) == 1 and store.missing_vector_ids(emb.model_id) == []

    store.add_nodes([n])                                   # same content, no vector: kept
    assert store.vector_count(emb.model_id) == 1

    changed = _note("N1", "Hepatic enzymes fell.")         # new version, no vector: dropped
    store.add_nodes([changed])
    assert store.vector_count(emb.model_id) == 0
    assert store.missing_vector_ids(emb.model_id) == ["N1"]

    assert store.put_vectors(embed_nodes([changed], emb)) == 1
    assert store.missing_vector_ids("other@64") == ["N1"]  # another model's space is missing
    store.delete_node("N1")
    assert store.vector_count(emb.model_id) == 0


def test_delete_doc_drops_vectors_and_dump_leaves_them_out(store):
    emb = ConceptEmbedder()
    _corpus(store, emb)
    buf = io.StringIO()
    store.dump(buf)
    assert "vec" not in buf.getvalue().split('"kind"')[0]  # spine only; vectors are an index
    store.delete_doc("A")
    assert store.vector_count(emb.model_id) == 0


def test_vector_scores_follow_writes(store):
    emb = ConceptEmbedder()
    _corpus(store, emb)
    q = emb.embed(["liver"])[0]
    ids, scores = store.vector_scores(emb.model_id, q)
    assert ids[int(np.argmax(scores))] == "TOX"
    store.delete_node("TOX")                               # the cached matrix must not survive
    ids, _ = store.vector_scores(emb.model_id, q)
    assert "TOX" not in ids


# ------------------------------------------------------------------------------- embed
def test_failed_embed_leaves_node_keyword_only(store, caplog):
    _source(store, "A")
    n = _note("N1", "Hepatic enzymes rose.")
    assert embed_nodes([n], BrokenEmbedder()) is None
    assert "keyword-only" in caplog.text
    store.add_nodes([n], vectors=None)
    assert store.get_node("N1") is not None


def test_embedder_off_unless_configured(monkeypatch):
    assert get_embedder() is None
    monkeypatch.setenv("EKG_EMBED_MODEL", "text-embedding-3-large")
    with pytest.raises(RuntimeError, match="EKG_EMBED_BASE_URL"):
        get_embedder()
    monkeypatch.setenv("EKG_EMBED_BASE_URL", "http://x")
    monkeypatch.setenv("EKG_EMBED_API_KEY", "k")
    monkeypatch.setenv("EKG_EMBED_DIM", "256")
    assert get_embedder().model_id == "text-embedding-3-large@256"


def test_gateway_client_request_shape_retry_and_normalization():
    seen: list = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers.get("api-key"), body))
            if len(seen) == 1:                              # first call: throttled
                self.send_response(429)
                self.send_header("Retry-After", "0")
                self.end_headers()
                return
            data = [{"index": i, "embedding": [3.0, 4.0]} for i in reversed(range(len(body["input"])))]
            out = json.dumps({"data": data, "usage": {"prompt_tokens": 7, "total_tokens": 7}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        emb = GatewayEmbedder("m1", f"http://127.0.0.1:{srv.server_port}/azure-openai", "secret",
                              dim=2, batch_size=2)
        vecs, usage = embed_texts(emb, ["a", "b", "c"])
    finally:
        srv.shutdown()
    path, key, body = seen[0]
    assert path == "/azure-openai/openai/deployments/m1/embeddings?api-version=2025-02-01-preview"
    assert key == "secret" and body == {"input": ["a", "b"], "dimensions": 2}
    assert len(seen) == 3                                   # 429 retried, then two batches
    assert len(vecs) == 3 and vecs[0] == pytest.approx([0.6, 0.8])
    assert usage[:2] == (14, 2)                             # the 429 is not a billed call


def test_embed_tokens_ride_the_vectors_and_offline_fakes_cost_nothing():
    n = _note("N1", "Hepatic enzymes rose.")
    v = embed_nodes([n], MeteredEmbedder())
    assert (v.tokens, v.n_calls) == (10, 1)
    assert embed_nodes([n], ConceptEmbedder()).n_calls == 0


# ------------------------------------------------------------------------------- retrieve
def test_hybrid_retrieve_finds_a_paraphrase_keyword_search_misses(store):
    emb = ConceptEmbedder()
    _corpus(store, emb)
    assert [h.node.node_id for h in store.search("liver")] == []        # no shared word
    with use_embedder(emb):
        hits = retrieve(store, "liver")
    assert hits and hits[0].node.node_id == "TOX"


def test_retrieve_is_keyword_only_without_vectors_or_embedder(store):
    _corpus(store, ConceptEmbedder())
    before = [(h.node.node_id, h.score) for h in store.search("hepatotoxicity", limit=8)]
    assert [(h.node.node_id, h.score) for h in retrieve(store, "hepatotoxicity")] == before
    with use_embedder(ConceptEmbedder()):
        assert [h.node.node_id for h in retrieve(store, "x", semantic=None)] == []


# ------------------------------------------------------------------------------- L1 gate
def test_standout_threshold_fixes_the_false_pass_rate():
    from statistics import NormalDist

    planted = np.zeros(100)
    planted[0] = 1.0
    s = gr.standout(planted)
    t = NormalDist().inv_cdf(0.99 ** (1 / 100))             # P(max of 100 normals > t) = 1%
    assert s.threshold == pytest.approx(s.mean + s.std * t) and s.passed
    assert gr.standout_spreads(414_000) == pytest.approx(5.46, abs=0.01)
    # 4 scores can stand out by at most sqrt(3) spreads: too few for the semantic arm to pass.
    assert not gr.standout([0.0, 0.0, 0.0, 1.0]).passed
    assert gr.standout([0.5]) is None and gr.standout([0.2, 0.2, 0.2]) is None
    # Pure noise passes ~1% of the time at any N; a planted match 6 spreads out still passes.
    rng = np.random.default_rng(0)
    noise = [gr.standout(rng.normal(0.1, 0.02, 2_000)).passed for _ in range(2_000)]
    assert 0.003 < sum(noise) / len(noise) < 0.025
    planted = rng.normal(0.1, 0.02, 2_000)
    planted[0] = 0.1 + 6 * 0.02
    assert gr.standout(planted).passed


def test_gate_passes_on_either_arm():
    stands = gr.Standout(n=10, mean=0.1, std=0.05, top=0.6, threshold=0.2, passed=True)
    flat = gr.Standout(n=10, mean=0.1, std=0.05, top=0.15, threshold=0.2, passed=False)
    assert gr.context_gate(["liver"], ["liver enzymes"]).arm == "lexical"
    g = gr.context_gate(["liver"], ["hepatic enzymes"], semantic=stands)
    assert g.grounded and g.arm == "semantic"
    g = gr.context_gate(["liver"], ["hepatic enzymes"], semantic=flat)
    assert not g.grounded and g.arm == "none" and "stands out" in g.reason
    assert not gr.context_gate(["liver"], ["hepatic enzymes"]).grounded   # no vectors: lexical arm only


def test_answer_passes_l1_on_meaning_and_traces_it(store, project):
    emb = ConceptEmbedder()
    _corpus(store, emb)
    guard = gr_guard()
    trace: dict = {}
    with use_embedder(emb):
        out = answer(project, "liver injury", store=store, guard=guard, trace=trace,
                     llm=_EchoLLM())
    assert trace["gate"]["arm"] == "semantic" and trace["gate"]["semantic"]["passed"]
    assert "TOX" in trace["context_node_ids"] and "hepatotoxicity" in out


class _EchoLLM:
    def synthesize(self, question, contexts):
        return contexts[0] if contexts else ""


def gr_guard():
    from ekg.query import GuardConfig
    return GuardConfig(enabled=True, l3_verify=False)


# ------------------------------------------------------------------------------- lint
def test_lint_reports_missing_vectors_and_fix_fills_them(store, project):
    _source(store, "A")
    store.add_nodes([_note(f"F{i}", b) for i, b in enumerate(_FILLER)])   # written while off
    emb = ConceptEmbedder()
    with use_embedder(emb):
        rep = run_lint(project, store=store, fix=False)
        assert rep.findings.missing_vectors == len(_FILLER) and store.vector_count(emb.model_id) == 0
        rep = run_lint(project, store=store, fix=True, workers=3)
        assert rep.vectors_filled == len(_FILLER)
        assert _embed_rows(store, "r1") == {}            # no run label, no row
    store.add_nodes([_note("F0", "Changed body.")])      # new version: vector dropped
    with use_embedder(MeteredEmbedder()):
        run_lint(project, store=store, fix=True, run_label="r1")
    assert _embed_rows(store, "r1")["lint_chunk"]["tokens"] == 10
    with use_embedder(emb):
        assert run_lint(project, store=store, fix=False).findings.missing_vectors == 0


def test_lint_fill_survives_a_failing_embedder(store, project):
    _source(store, "A")
    store.add_nodes([_note("F0", _FILLER[0])])
    with use_embedder(BrokenEmbedder()):
        assert run_lint(project, store=store, fix=True).vectors_filled == 0


# ------------------------------------------------------------------------------- write time
@pytest.mark.parametrize("workers", [1, 4])
def test_ingest_writes_each_note_with_its_vector(project, workers):
    from _fakes import FakeExtractLLM, decode_and_ingest, write_doc

    note = [{"body": "TRIAL-X hepatotoxicity grade 3.", "page": 1,
             "entity_refs": [{"surface": "TRIAL-X", "entity_type": "trial"}]}]
    for i in range(6):
        write_doc(project.sources_dir, f"poster-{i}.md", f"TRIAL-{i} hazard ratio 0.58.")
    emb = MeteredEmbedder()
    with use_embedder(emb):
        decode_and_ingest(project, extract_llm=FakeExtractLLM(note), workers=workers,
                          run_label="r1")
    store = project.open_store()
    try:
        assert store.query(tier="primary")
        assert store.missing_vector_ids(emb.model_id) == []
        row = _embed_rows(store, "r1")["doc"]               # one row per doc, its own stage
        assert row["tokens"] == 10 * 6 and row["calls"] == 6 and row["model"] == emb.model_id
    finally:
        store.close()


def test_claims_pages_and_filed_answers_carry_vectors(store, oncology, project):
    from ekg.claims import ClaimsStage
    from ekg.core import Entity, EntityRef, ResolutionMethod
    from ekg.generate import PageGenerator

    emb = MeteredEmbedder()
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    _source(store, "A")
    n = Node(node_id="N1", tier=Tier.PRIMARY, type="trial_result", body="TRIAL-1 OS HR 0.58.",
             entity_refs=[EntityRef(surface="TRIAL-1", entity_type="trial", entity_id="e1",
                                    resolution=ResolutionMethod.ALIAS)],
             source_provenance=SourceLocus(doc_id="A", page=1))
    with use_embedder(emb):
        store.add_nodes([n], vectors=embed_nodes([n]))
        ClaimsStage(store, oncology, run_label="r1").run(["e1"])
        PageGenerator(store, oncology, run_label="r1").generate(["e1"])
        answer(project, "TRIAL-1 survival", store=store, file_back=True)
    assert store.missing_vector_ids(emb.model_id) == []
    assert store.vector_count(emb.model_id) == len(store.query()) >= 4  # note, claim, page, answer
    rows = _embed_rows(store, "r1")
    assert set(rows) == {"entity", "page"} and rows["page"]["calls"] == 1
