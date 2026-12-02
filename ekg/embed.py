"""Semantic embeddings for KB nodes: the vector half of retrieval.

Off unless `EKG_EMBED_MODEL` is set; with it unset every stage writes no vectors and query is
keyword-only. The client speaks the Azure-OpenAI deployment shape of the embedding gateway:

    POST {EKG_EMBED_BASE_URL}/openai/deployments/{model}/embeddings?api-version=…
    header  api-key: {EKG_EMBED_API_KEY}
    body    {"input": [...], "dimensions": EKG_EMBED_DIM}

Vectors are written at the same moment as their node (each producer embeds in its worker, the
writer commits the vector with the node). A failed embed is never fatal: the node is written
keyword-only and `sagekg lint` fills the gap later.

The model id stored with each vector is `<model>@<dim>`, so changing either the model or the
dimension makes every old vector "missing" for the new id, and lint re-embeds.

Tokens: the gateway's `usage.prompt_tokens` rides on the returned `NodeVectors`, and the writer
records it as an `llm_usage` row with stage `embed` (`record_embed_usage`), never mixed into the
producing stage's Claude row.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import random
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from typing import Protocol

from ekg.core.models import Node
from ekg.llm import UsageTotals
from ekg.store.base import NodeVectors
from ekg.core.progress import one_line

_log = logging.getLogger(__name__)

_API_VERSION = "2025-02-01-preview"
_BATCH = 16                      # texts per request
_MAX_CHARS = 20_000              # ~5k tokens; text-embedding-3-* accepts 8,191
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 6


class Embedder(Protocol):
    """A text→unit-vector model. `model_id` names the vector space (model + dimension)."""

    model_id: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _normalize(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


_tl = threading.local()


def _note_usage(tokens: int, ms: int) -> None:
    u = getattr(_tl, "u", None)
    if u is not None:
        u[0] += tokens
        u[1] += 1
        u[2] += ms


def embed_texts(emb: Embedder, texts: list[str]) -> tuple[list[list[float]], tuple[int, int, int]]:
    """`emb.embed(texts)` plus what it cost on this thread: (tokens, calls, api ms). An embedder
    that reports nothing (offline fakes) costs (0, 0, 0)."""
    prev, _tl.u = getattr(_tl, "u", None), [0, 0, 0]
    try:
        vecs = emb.embed(texts)
        return vecs, (_tl.u[0], _tl.u[1], _tl.u[2])
    finally:
        _tl.u = prev


def embed_usage(vectors: NodeVectors | None) -> UsageTotals:
    """The `llm_usage` totals for a batch of vectors (0 calls when there is nothing to record)."""
    t = UsageTotals()
    if vectors is not None and vectors.n_calls:
        t.input_tokens, t.n_calls = vectors.tokens, vectors.n_calls
        t.duration_api_ms = vectors.duration_api_ms
        t.models.add(vectors.model)
    return t


def record_embed_usage(store, run_label: str | None, unit_type: str, unit_id: str,
                       vectors: NodeVectors | None) -> None:
    """One `llm_usage` row, stage `embed`, for the vectors a unit produced. No-op without a
    run label or a reported call."""
    if run_label and vectors is not None and vectors.n_calls:
        store.record_llm_usage(run_label, "embed", unit_type, unit_id, embed_usage(vectors))


class GatewayEmbedder:
    """The Azure-OpenAI-shaped gateway client. Stdlib only (urllib), thread-safe (no state)."""

    def __init__(self, model: str, base_url: str, api_key: str, *, dim: int = 1024,
                 timeout: float = 120.0, batch_size: int = _BATCH) -> None:
        self.model = model
        self.dim = dim
        self.model_id = f"{model}@{dim}"
        self._url = (f"{base_url.rstrip('/')}/openai/deployments/{model}/embeddings"
                     f"?api-version={_API_VERSION}")
        self._key = api_key
        self._timeout = timeout
        self._batch = batch_size

    def _post(self, inputs: list[str]) -> list[list[float]]:
        body = json.dumps({"input": inputs, "dimensions": self.dim}).encode()
        req = urllib.request.Request(
            self._url, data=body, method="POST",
            headers={"Content-Type": "application/json", "api-key": self._key})
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            wait = min(60.0, 2.0 ** attempt) * (0.5 + random.random() / 2)
            try:
                t0 = time.monotonic()
                with urllib.request.urlopen(req, timeout=self._timeout) as r:
                    payload = json.load(r)
                _note_usage(int((payload.get("usage") or {}).get("prompt_tokens") or 0),
                            int((time.monotonic() - t0) * 1000))
                rows = sorted(payload["data"], key=lambda d: d["index"])
                return [_normalize(d["embedding"]) for d in rows]
            except urllib.error.HTTPError as e:
                if e.code not in _RETRY_STATUS or attempt == _MAX_ATTEMPTS:
                    raise
                ra = e.headers.get("Retry-After") if e.headers else None
                if ra:
                    with contextlib.suppress(ValueError):
                        wait = min(120.0, float(ra))
            except (urllib.error.URLError, TimeoutError):
                if attempt == _MAX_ATTEMPTS:
                    raise
            time.sleep(wait)
        raise AssertionError("unreachable")

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            out.extend(self._post([t[:_MAX_CHARS] for t in texts[i:i + self._batch]]))
        return out


class HashEmbedderAdapter:
    """Offline, deterministic stand-in (character n-gram hashing, no semantics) for tests."""

    def __init__(self, dim: int = 256) -> None:
        from ekg.resolve.embedder import HashEmbedder
        self._h = HashEmbedder(dim=dim)
        self.dim = dim
        self.model_id = f"hash-ngram@{dim}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._h.embed(texts)


_lock = threading.Lock()
_cached: tuple[tuple, Embedder | None] | None = None
_override: list[Embedder | None] = []


def get_embedder() -> Embedder | None:
    """The configured embedder, or None when `EKG_EMBED_MODEL` is unset (keyword-only).

    Raises if the model is set but its URL or key is missing: a half-configured run should fail
    at startup, not silently write a keyword-only KB."""
    if _override:
        return _override[-1]
    model = os.environ.get("EKG_EMBED_MODEL", "").strip()
    url = os.environ.get("EKG_EMBED_BASE_URL", "").strip()
    key = os.environ.get("EKG_EMBED_API_KEY", "").strip()
    dim = int(os.environ.get("EKG_EMBED_DIM", "1024") or 1024)
    sig = (model, url, key, dim)
    global _cached
    with _lock:
        if _cached is not None and _cached[0] == sig:
            return _cached[1]
        emb: Embedder | None = None
        if model:
            missing = [n for n, v in (("EKG_EMBED_BASE_URL", url), ("EKG_EMBED_API_KEY", key))
                       if not v]
            if missing:
                raise RuntimeError(f"EKG_EMBED_MODEL={model} is set but {', '.join(missing)} "
                                   "is empty; set it, or unset EKG_EMBED_MODEL for keyword-only")
            emb = GatewayEmbedder(model, url, key, dim=dim)
        _cached = (sig, emb)
        return emb


@contextlib.contextmanager
def use_embedder(emb: Embedder | None) -> Iterator[None]:
    """Force the embedder (None = off) for the duration — tests and probes."""
    _override.append(emb)
    try:
        yield
    finally:
        _override.pop()


def node_text(node: Node) -> str:
    """What gets embedded for a node: title, then body."""
    title = (node.title or "").strip()
    body = (node.body or "").strip()
    return f"{title}\n\n{body}" if title and body else (title or body)


def embed_nodes(nodes: Sequence[Node], embedder: Embedder | None = None) -> NodeVectors | None:
    """Embed `nodes` for the writer to commit with them. Best effort: None when embedding is
    off, there is nothing to embed, or the call failed (logged; lint refills)."""
    emb = embedder if embedder is not None else get_embedder()
    if emb is None:
        return None
    todo = [(n.node_id, node_text(n)) for n in nodes]
    todo = [(i, t) for i, t in todo if t]
    if not todo:
        return None
    try:
        vecs, (tokens, calls, ms) = embed_texts(emb, [t for _i, t in todo])
    except Exception as e:  # noqa: BLE001 — never fail a write over its index
        _log.warning("embed: %d node(s) left keyword-only (%s: %s); `sagekg lint` refills",
                     len(todo), type(e).__name__, one_line(e))
        return None
    return NodeVectors(model=emb.model_id, dim=emb.dim,
                       by_node={i: v for (i, _t), v in zip(todo, vecs, strict=True)},
                       tokens=tokens, n_calls=calls, duration_api_ms=ms)


def embed_query(text: str, embedder: Embedder | None = None) -> tuple[str, list[float]] | None:
    """(model_id, unit vector) for a question, or None if off / the call failed."""
    emb = embedder if embedder is not None else get_embedder()
    if emb is None or not text.strip():
        return None
    try:
        return emb.model_id, emb.embed([text])[0]
    except Exception as e:  # noqa: BLE001 — degrade to keyword-only retrieval
        _log.warning("embed: query left keyword-only (%s: %s)", type(e).__name__, one_line(e))
        return None
