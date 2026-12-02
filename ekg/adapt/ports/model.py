"""The single place the assay calls a model. Everything else in the assay is deterministic.

Confining the model to a port keeps `audit/`, `stats.py` and the rest of the core pure
functions of a corpus and a knob set, testable with no network and no ekg.

Content-addressed caching
-------------------------
Every call is keyed by `sha256(prompt, system, model, params)` and its response is stored under
that key (the cassette). Consequently:

  * re-running the same pipeline over the same corpus makes zero model calls and produces a
    byte-identical artefact;
  * a prompt edit changes the key, so a stale response is never reused, and the artefact's
    `prompt_sha` records which prompt produced which item;
  * tests call a model once on a tiny corpus and replay thereafter.

There is no `--no-llm` switch: a run without the blind arm would emit a profile whose every
item was read off the corpus it is scored on. Determinism comes from the cache instead.

Transport
---------
`ClaudeCliLLM.complete` delegates to `ekg.llm.call_claude_once` under the engine's `PROFILE`
tier, with an explicit `model` and `disallowed_tools`. The engine sends `--settings
$CLAUDE_SETTINGS`, passes the prompt on stdin (a large prompt on argv fails with `Argument list
too long`), and uses `--output-format json` to obtain the `usage` block. Per-call usage is
isolated with `drain_usage`/`replay_usage`. `LLMResult.model` is the requested id, which is
also what the cache key uses. A non-JSON CLI reply is returned as raw text and rejected by the
probe parser.

Concurrency
-----------
Stage 1 fans out up to `--workers` calls (`stages/workers.py`):

  * `CassetteStore.put` writes a temp file and `os.replace`s it, so a concurrent `get` never
    reads a partial entry (`test_concurrent_writes_and_reads_never_see_a_partial_entry`).
  * Rate-limit replies are retried as transient failures.
  * The published hit/miss/live-call counters are guarded by a lock, as a precaution for
    free-threaded interpreters.

Retry
-----
The marker list, wait formula and retry count come from `ekg/llm.py`: `is_transient_text`,
`retry_delay` (`base x (attempt+1) x jitter`) and `tier_retry_policy("PROFILE")` for
`(max_retries, backoff_base)`, so `EKG_RETRY_BACKOFF_S` and `EKG_LLM_MAX_RETRIES_PROFILE` apply.
One deviation: a timeout is retried once, not `max_retries` times, because assay timeouts come
from large corpus-derived prompts and an identical retry rarely finishes either. The timeout
itself is the engine's `ekg.llm.call_timeout` (`--llm-timeout` / `EKG_LLM_TIMEOUT_S`).

`ClaudeCliLLM` is the only backend.

Credentials are never logged, stored or hashed. The cache key covers the prompt, the system
prompt, the model id and the sampling params, nothing from the environment.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ekg.llm import (
    ClaudeError,
    ClaudeTimeout,
    call_claude_once,
    call_timeout,
    drain_usage,
    is_transient_text,
    replay_usage,
    resolve_model,
    retry_delay,
    tier_retry_policy,
)

from ..contract import canonical_hash

#: Tools denied to the model. `claude -p` is an agent that can read files, run commands and fetch
#: URLs, so without this a call recorded at `exposure=none` could read the corpus itself.
#:
#: A named deny list rather than an empty allow list, since the CLI may read "allow nothing" as
#: "no restriction". It rides in `params`, so it is part of the cache key, and it is published in
#: the prompt manifest.
NO_TOOLS: tuple[str, ...] = (
    "Bash", "Read", "Write", "Edit", "MultiEdit", "NotebookEdit", "Glob", "Grep", "LS",
    "WebFetch", "WebSearch", "Task", "Agent", "TodoWrite",
)

#: Sampling parameters for every assay call. Greedy, so a prompt change is distinguishable from
#: sampling noise. Recorded in the cache key and in the manifest.
DEFAULT_PARAMS: dict = {"temperature": 0.0, "disallowed_tools": list(NO_TOOLS)}


class LLMError(RuntimeError):
    """A model call failed. Raised, not swallowed, so lost calls are never silently omitted."""


#: The assay's tier in the engine's retry namespace, so `EKG_LLM_MAX_RETRIES_PROFILE` and
#: `EKG_RETRY_BACKOFF_S` apply here as in every other stage.
RETRY_TIER = "PROFILE"


def is_transient(text: str) -> bool:
    """The engine's own predicate on the engine's own marker list (`ekg.llm.is_transient_text`).

    A failure whose text contains a marker is retried; anything else (auth, 403, a malformed
    request) is raised on the first occurrence. Re-exported under this name as part of the
    port's surface.
    """
    return is_transient_text(text)


def default_retry_policy() -> tuple[int, float]:
    """`(max_retries, backoff_base_seconds)`, read at CALL time, not at import time.

    Reading at import time would ignore per-run environment changes.
    """
    return tier_retry_policy(RETRY_TIER)


@dataclass(frozen=True)
class LLMCall:
    """One request. `stage` and `exposure` are recorded in the ledger.

    `payload` is the structured evidence the prompt was built from, kept beside the rendered
    text so the ledger can audit what reached the model field by field.
    """

    stage: str                      # "1b_identify" | "1c_recall" | "1c_negative_space" | "1d_critique"
    exposure: str                   # the rung of the ladder this payload sits at
    prompt: str
    payload: dict = field(default_factory=dict)
    system: str | None = None
    label: str = ""                 # group id / genre name — for the ledger's readability
    model: str | None = None
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    prompt_id: str = ""             # which versioned template built this

    def cache_key(self) -> str:
        return canonical_hash({
            "prompt": self.prompt, "system": self.system,
            "model": self.model or _default_model(), "params": self.params,
        })

    @property
    def prompt_sha(self) -> str:
        return canonical_hash(self.prompt)


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    usage: dict = field(default_factory=dict)
    cached: bool = False
    latency_ms: int = 0
    cache_key: str = ""
    #: For a cache hit: the corpus_id this response was first recorded against. Empty for a live
    #: call or an entry recorded without it.
    recorded_against: str = ""

    @property
    def tokens_in(self) -> int:
        u = self.usage
        return int(u.get("input_tokens", 0) or 0) + int(u.get("cache_read_input_tokens", 0) or 0)

    @property
    def tokens_out(self) -> int:
        return int(self.usage.get("output_tokens", 0) or 0)


class LLMPort(Protocol):
    """The whole contract: one method, so fakes are trivial."""

    #: Provenance stamped into artefacts, e.g. "claude-cli:<model-id> (cached)".
    origin: str

    def complete(self, call: LLMCall) -> LLMResult: ...


# --------------------------------------------------------------------------------- backends


def _default_model() -> str:
    """The model id, resolved as every other stage resolves its own: `resolve_model("PROFILE")`,
    i.e. `EKG_MODEL_PROFILE`. Never hard-coded.

    `ANTHROPIC_MODEL` is not read: a variable set for the `claude` CLI elsewhere (a shell, a user
    environment) must not replace the configured model, as it replaces none of the other stages'.

    The cache key covers the model string verbatim, so a different spelling of the same model
    (e.g. `[1M]` vs `[1m]`) misses cassettes recorded under the other.
    """
    return resolve_model("PROFILE")


class ClaudeCliLLM:
    """`claude -p --output-format json`, prompt on stdin. See the module docstring."""

    def __init__(self, *, model: str | None = None, timeout: float | None = None,
                 max_retries: int | None = None, timeout_retries: int = 1,
                 backoff_base: float | None = None) -> None:
        self.model = model or _default_model()
        #: `None` = the engine's `call_timeout()` (`--llm-timeout` / `EKG_LLM_TIMEOUT_S`), read
        #: once here so the failure message quotes the value the call used.
        self.timeout = call_timeout() if timeout is None else timeout
        policy_retries, policy_backoff = default_retry_policy()
        #: Retries for a transient failure (see `is_transient`) and the base wait between them,
        #: from `ekg.llm.tier_retry_policy("PROFILE")` unless the caller overrides them.
        self.max_retries = policy_retries if max_retries is None else max_retries
        #: Retries for a timeout, separate and lower: a call that cannot finish in `timeout`
        #: seconds rarely finishes on an identical retry.
        self.timeout_retries = timeout_retries
        self.backoff_base = policy_backoff if backoff_base is None else backoff_base
        self.origin = f"claude-cli:{self.model}"

    def complete(self, call: LLMCall) -> LLMResult:
        model = call.model or self.model
        # Tools denied to the agent (see NO_TOOLS); part of `params`, hence of the cache key.
        denied = tuple(call.params.get("disallowed_tools") or ())
        # Set aside the thread's prior usage records and restore them in `finally`, so draining
        # this call's record does not disturb the caller's per-unit accounting.
        prior = drain_usage()
        attempt = 0          # transient failures so far; drives the shared backoff
        timeouts = 0         # counted separately, with its own lower budget
        try:
            while True:
                t0 = time.time()
                try:
                    text = call_claude_once(
                        call.prompt, tier=RETRY_TIER, system=call.system, model=model,
                        disallowed_tools=denied, timeout=self.timeout,
                    )
                except ClaudeTimeout as exc:
                    timeouts += 1
                    if timeouts > self.timeout_retries:
                        raise LLMError(f"claude timed out after {self.timeout}s x{timeouts} "
                                       f"({call.stage} {call.label}, {len(call.prompt)} char "
                                       f"prompt)") from exc
                    time.sleep(retry_delay(attempt, self.backoff_base))
                    attempt += 1
                    continue
                except ClaudeError as exc:
                    # Covers both non-zero exits and rate limits: a "429" reply exits 0 with
                    # `is_error: true`, which the engine raises as a `ClaudeError` carrying the
                    # text. Transient failures are retried; anything else raises immediately.
                    detail = str(exc)[:400]
                    if attempt >= self.max_retries or not is_transient(detail):
                        raise LLMError(
                            f"claude failed for {call.stage} {call.label}: {detail}"
                        ) from exc
                    time.sleep(retry_delay(attempt, self.backoff_base))
                    attempt += 1
                    continue
                ms = int((time.time() - t0) * 1000)
                # The only usage record in the thread-local is this call's (`prior` was drained).
                # The engine's added `model` and `duration_api_ms` keys are dropped so `usage`
                # matches what the CLI reported and the cassette format.
                rec = drain_usage()
                usage = dict(rec[-1]) if rec else {}
                usage.pop("model", None)
                usage.pop("duration_api_ms", None)
                return LLMResult(text=text, model=model, usage=usage, latency_ms=ms)
        finally:
            replay_usage(prior)


class FakeLLM:
    """A scripted port for tests. Three script shapes, two of them order-independent.

    Lets stage logic (parsing, normative refusal, candidate construction, the ledger's leak
    scan) be tested against known-bad output: refusals, normative values in a field, malformed
    JSON.

        {"P1": ["a", "b"]}                 a QUEUE, popped in call order
        {"P1": "always this"}              one answer for every call to that prompt
        {"P1": {"genre_x": "...", "*": ""}}  keyed by `call.label`, `*` is the fallback

    The queue form is order-dependent and valid only at `workers=1`; the other two forms are
    pure functions of the call and safe under a fan-out. Stage 1 tests use
    `test_adapt._ScriptedLLM`, which routes on `(stage, label)`.
    """

    def __init__(self, scripts: dict[str, object], *, model: str = "fake") -> None:
        self._scripts: dict[str, object] = {
            k: (list(v) if isinstance(v, list) else v) for k, v in scripts.items()}
        self.model = model
        self.origin = f"fake:{model}"
        self.calls: list[LLMCall] = []
        #: Guards `calls` and the queue pop. Under `workers>1`, `self.calls` is in completion
        #: order, so a test asserting on its order must stay serial.
        self._lock = threading.Lock()

    def complete(self, call: LLMCall) -> LLMResult:
        with self._lock:
            self.calls.append(call)
            script = self._scripts.get(call.stage)
            if isinstance(script, list):
                if not script:
                    raise LLMError(
                        f"FakeLLM has no scripted response left for stage {call.stage!r}")
                text = script.pop(0)
            elif isinstance(script, dict):
                if call.label in script:
                    text = script[call.label]
                elif "*" in script:
                    text = script["*"]
                else:
                    raise LLMError(f"FakeLLM has no response for {call.stage!r} "
                                   f"label {call.label!r} and no '*' fallback")
            elif isinstance(script, str):
                text = script
            else:
                raise LLMError(f"FakeLLM has no scripted response left for stage {call.stage!r}")
        return LLMResult(text=str(text), model=self.model,
                         usage={"input_tokens": 0, "output_tokens": 0})


# ----------------------------------------------------------------------------- the cassette


class CassetteStore:
    """Content-addressed responses on disk. One JSON file per call, named by the cache key."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.hits = 0
        self.misses = 0
        self.written = 0
        #: Guards the three counters above, which are published in the artefact.
        self._lock = threading.Lock()

    def get(self, key: str) -> LLMResult | None:
        p = self.root / f"{key}.json"
        if not p.exists():
            with self._lock:
                self.misses += 1
            return None
        raw = json.loads(p.read_text())
        with self._lock:
            self.hits += 1
        return LLMResult(text=raw["text"], model=raw["model"], usage=raw.get("usage") or {},
                         cached=True, cache_key=key,
                         recorded_against=str(raw.get("corpus_id") or ""))

    def put(self, key: str, call: LLMCall, result: LLMResult, corpus_id: str = "") -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self._write_atomic(self.root / f"{key}.json", json.dumps({
            "cache_key": key, "stage": call.stage, "label": call.label,
            "exposure": call.exposure, "prompt_id": call.prompt_id,
            # The corpus this response was first captured against. A corpus-independent prompt
            # (e.g. `1c_recall`: domain string and genre name only) hit under a different
            # corpus_id is a blind proposal that ported between corpora; `CachedLLM` counts these.
            "corpus_id": corpus_id,
            "prompt_sha": call.prompt_sha, "model": result.model, "params": call.params,
            "usage": result.usage, "latency_ms": result.latency_ms,
            # The prompt is stored so a cassette is self-describing. It is corpus-derived for
            # 1b/1d, so a cassette directory carries the same redistribution restriction as
            # `<name>.evidence.json`.
            "prompt": call.prompt, "system": call.system, "text": result.text,
        }, indent=2))
        with self._lock:
            self.written += 1

    @staticmethod
    def _write_atomic(path: Path, text: str) -> None:
        """Write via a temp file in the same directory, then `os.replace`.

        `Path.write_text` is not atomic, so a concurrent reader could see a truncated file.
        `os.replace` is atomic within a filesystem, and the sibling temp file cannot cross one.
        The `.tmp-<pid>-<tid>` name makes a crashed write's leftover obvious.
        """
        tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
        try:
            tmp.write_text(text)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def report(self) -> dict:
        return {"root": str(self.root), "hits": self.hits, "misses": self.misses,
                "written": self.written,
                "reading": "hits replayed with no model call; a prompt edit changes the key, so a "
                           "stale response is never silently reused"}


class CachedLLM:
    """A backend plus a cassette store. This is what every stage is handed."""

    def __init__(self, backend: LLMPort, store: CassetteStore, *, corpus_id: str = "") -> None:
        self.backend = backend
        self.store = store
        self.corpus_id = corpus_id
        self.origin = f"{backend.origin} (cassette {store.root.name})"
        self.live_calls = 0
        #: Hits whose response was recorded against a different corpus, by stage (see
        #: `CassetteStore.put`).
        self.ported: dict[str, int] = {}
        #: Guards `live_calls` and `ported`; both are published.
        self._lock = threading.Lock()

    def complete(self, call: LLMCall) -> LLMResult:
        key = call.cache_key()
        hit = self.store.get(key)
        if hit is not None:
            if hit.recorded_against and hit.recorded_against != self.corpus_id:
                with self._lock:
                    self.ported[call.stage] = self.ported.get(call.stage, 0) + 1
            return hit
        result = self.backend.complete(call)
        self.store.put(key, call, result, corpus_id=self.corpus_id)
        with self._lock:
            self.live_calls += 1
        return LLMResult(text=result.text, model=result.model, usage=result.usage,
                         cached=False, latency_ms=result.latency_ms, cache_key=key)

    def report(self) -> dict:
        return {"origin": self.origin, "live_calls": self.live_calls,
                "tool_policy": {
                    "disallowed_tools": list(DEFAULT_PARAMS["disallowed_tools"]),
                    "why": "`claude -p` is an agent. With its tools available, a call recorded at "
                           "exposure=none could have read the corpus itself, and the ladder would "
                           "describe our prompt instead of the model's access. The denial is part "
                           "of the cache key, so a response recorded with tools enabled cannot be "
                           "replayed as one recorded without them",
                },
                "cassette": self.store.report(),
                "responses_ported_from_another_corpus": dict(sorted(self.ported.items())),
                "portability_reading":
                    "a `1c_recall` hit recorded against another corpus is a blind proposal that "
                    "transferred at zero model cost, because that prompt contains the domain "
                    "string and a genre name and no corpus-derived value. Corpus-derived prompts "
                    "(1b, 1d) cannot port and are expected to be 0 here."}


def build_llm(*, cassette_dir: str | Path, model: str | None = None, corpus_id: str = "",
              timeout: float | None = None, backoff_base: float | None = None) -> CachedLLM:
    """The wiring: the backend behind a cassette directory.

    The backend is always `ClaudeCliLLM`. The model id is part of the cache key, so a run under
    one model id never replays another's responses.

    `backoff_base=None` uses the engine's policy at call time (`default_retry_policy()`, i.e.
    `EKG_RETRY_BACKOFF_S` or 120 s); a number overrides it.
    """
    backend: LLMPort = ClaudeCliLLM(model=model, timeout=timeout, backoff_base=backoff_base)
    return CachedLLM(backend, CassetteStore(cassette_dir), corpus_id=corpus_id)
