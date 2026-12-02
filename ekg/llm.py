"""The `claude`-CLI call seam: tier -> model resolution and a subprocess call.

Model selection is by environment variable, never hard-coded: a stage names a
*tier* (`PROFILE`, `CLASSIFY`, `EXTRACT`, `VISION`, `RESOLVE`, `CLAIMS`,
`GENERATE`, `HARMONIZE`, `QUERY`, `VERIFY`) and `TIER_VARS` maps each to the variables naming its
model id. The runner overrides
`ANTHROPIC_MODEL` in the child env per invocation; gateway/credentials come from
a settings file (`--settings`, from `CLAUDE_SETTINGS`).

This module also owns transient-failure retry, the shared timeout and backoff settings, and
per-thread token-usage accounting.
"""

from __future__ import annotations

import json
import os
import random
import re
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field

#: The variables that name each call tier's model id, first match wins. Each is named after the
#: stage that makes the call; a `_<PART>` variable sets one call inside a stage and falls back to
#: the stage's. There are no default ids: the id depends on the provider, so `.env` sets them.
#: Lint calls no model of its own: its rebuilds use the claims, harmonize and generate ids.
TIER_VARS: dict[str, tuple[str, ...]] = {
    "PROFILE": ("EKG_MODEL_PROFILE",),
    "CLASSIFY": ("EKG_MODEL_INGEST_CLASSIFY", "EKG_MODEL_INGEST"),   # genre and date
    "EXTRACT": ("EKG_MODEL_INGEST",),                                # notes
    "VISION": ("EKG_MODEL_INGEST",),                                 # page images, if a genre asks
    "RESOLVE": ("EKG_MODEL_RESOLVE",),
    "HARMONIZE": ("EKG_MODEL_HARMONIZE",),                           # also claims' source lineage
    "CLAIMS": ("EKG_MODEL_CLAIMS",),
    "GENERATE": ("EKG_MODEL_GENERATE",),
    "QUERY": ("EKG_MODEL_QUERY",),                                   # the answer
    "REPORT": ("EKG_MODEL_REPORT",),                                 # the report's Contents reading
    # The grounding check of a query's answer; a model other than the answer's keeps the check
    # from sharing the answer's mistakes.
    "VERIFY": ("EKG_MODEL_QUERY_VERIFY", "EKG_MODEL_QUERY"),
}

class ModelNotSet(ValueError):
    """A stage needs a model id that `.env` does not set; `variable` names the one to set."""

    def __init__(self, message: str, variable: str) -> None:
        super().__init__(message)
        self.variable = variable


def resolve_model(tier: str) -> str:
    """The model id of a call tier: the first of its `TIER_VARS` that is set."""
    tier = tier.upper()
    names = TIER_VARS.get(tier)
    if names is None:
        raise ValueError(f"unknown model tier {tier!r}")
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    raise ModelNotSet(f"no model id for {tier.lower()}: set {names[-1]} in .env to your "
                      "provider's model id", names[-1])


#: context window of a model id without a size marker (the standard Claude window).
_DEFAULT_CONTEXT_TOKENS = 200_000


def context_window_tokens(model_id: str) -> int:
    """The context window, in tokens, of a gateway model id: 1,000,000 for an id carrying the
    `[1M]` marker (any case, as the gateway ids and the recorded cassettes spell it differently),
    else `EKG_CONTEXT_TOKENS` when set (a model whose window the id does not state), else the
    standard window. Read off the id because that is the only place the gateway states it."""
    if "[1m]" in model_id.lower():
        return 1_000_000
    try:
        return int(os.environ.get("EKG_CONTEXT_TOKENS") or _DEFAULT_CONTEXT_TOKENS)
    except ValueError:
        return _DEFAULT_CONTEXT_TOKENS


class ClaudeError(RuntimeError):
    """The `claude` CLI subprocess failed (non-zero exit, or `is_error`)."""


class ClaudeRefusal(ClaudeError):
    """The model declined the request (a safety refusal). Not transient: the same model declines
    the same prompt again, so `call_claude` does not retry it, and stages record the unit under
    `REFUSAL_REASON`."""


class ClaudePromptTooLong(ClaudeError):
    """The prompt passed the model's input limit. Not transient: the same prompt is too long again,
    so `call_claude` does not retry it. A caller whose input can be split asks the halves instead."""


class ClaudeOutputOverflow(ClaudeError):
    """The reply ran past the model's output-token limit. Not transient: the same prompt overflows
    again, so `call_claude` does not retry it. A caller whose input can be split (the claims judge)
    asks the halves instead; any other caller sees a `ClaudeError`, `failure_reason` `llm_error`."""


#: Journal reason for a unit the model declined.
REFUSAL_REASON = "model_refusal"


def failure_kinds(failed: int, refused: int) -> str:
    """The failure split a stage summary prints after its count: `(llm_error=N, model_refusal=M)`,
    each part only when non-zero; empty when nothing failed."""
    kinds = [f"llm_error={failed - refused}"] if failed > refused else []
    kinds += [f"{REFUSAL_REASON}={refused}"] if refused else []
    return f" ({', '.join(kinds)})" if kinds else ""
#: Journal reasons of a failed model call; a unit that reaches `max_unit_attempts` with one is parked.
MODEL_FAILURE_REASONS = ("llm_error", REFUSAL_REASON)

#: How the CLI reports a refusal ("API Error: <model> can't help with this."), lower case.
_REFUSAL_MARKERS = ("can't help with this", "can’t help with this")


def is_refusal_text(text: str) -> bool:
    """True if a failure message says the model declined the request."""
    low = (text or "").lower()
    return any(m in low for m in _REFUSAL_MARKERS)


#: How the CLI reports a reply past the output-token limit ("Claude's response exceeded the 32000
#: output token maximum"), lower case.
_OVERFLOW_MARKERS = ("output token maximum",)


def is_overflow_text(text: str) -> bool:
    """True if a failure message says the reply ran past the output-token limit."""
    low = (text or "").lower()
    return any(m in low for m in _OVERFLOW_MARKERS)


#: How the CLI reports a prompt past the model's input limit, lower case.
_PROMPT_TOO_LONG_MARKERS = ("prompt is too long", "input length and max_tokens exceed context limit",
                            "input is too long")


def _error_kind(detail: str) -> type[ClaudeError]:
    """The error type a failed call's message names: a refusal, an output overflow, a prompt too
    long, or none of these."""
    if is_refusal_text(detail):
        return ClaudeRefusal
    if is_overflow_text(detail):
        return ClaudeOutputOverflow
    # Some providers quote a parameter name (`max_tokens`); the markers carry none.
    if any(m in (detail or "").lower().replace("`", "") for m in _PROMPT_TOO_LONG_MARKERS):
        return ClaudePromptTooLong
    return ClaudeError


def failure_reason(exc: BaseException) -> str:
    """The journal reason for a failed model call: `REFUSAL_REASON` or `llm_error`."""
    return REFUSAL_REASON if isinstance(exc, ClaudeRefusal) else "llm_error"


class ClaudeTimeout(ClaudeError):
    """The call did not finish inside its `timeout`.

    A subclass of `ClaudeError`, so `call_claude` still retries it as transient. The separate
    type lets a caller budget timeouts apart from other gateway failures.
    """


# --------------------------------------------------------------- transient retry
# Which LLM failures are worth retrying is decided here, at the call seam;
# `orchestrate/errors.py` and the profile assay import the same predicate.
# Substring markers for throttling, timeouts, overload and the `no stdin data received`
# CLI glitch.
#: The system prompt of a call whose caller supplies none. Every ekg call replaces the CLI's own
#: system prompt (`call_claude_once`), and these callers state their task in the user message.
DEFAULT_SYSTEM = "Follow the instructions in the user message."

#: The error detail of a `claude -p` that failed without a word on stderr or stdout.
_NO_MESSAGE = "no message from the CLI"
_TRANSIENT_MARKERS = (
    "throttl", "rate limit", "timeout", "timed out", "overloaded",
    "no stdin data received",
    # Gateway and connection failures, and a CLI that exited with nothing to say: under a
    # gateway these come in bursts and pass.
    "connection reset", "connection closed", "econnreset", "socket hang up",
    # A server-side error the provider asks to retry (e.g. an `InternalServerException`).
    "try your request again", "internal server error", "internal_server_error",
    "internalserverexception",
    # A reply cut off part way (`call_claude_once`): it comes and goes between calls.
    "not one json result",
    _NO_MESSAGE.lower(),
)


#: HTTP statuses worth retrying, matched as a whole number: every error carries the model id
#: (`...-20250219-v1:0`) and may quote a token count ("1,500 tokens") or a request id
#: ("req_011CV500Xa"), which must not read as a status.
_TRANSIENT_STATUS = re.compile(r"(?<![\w.,])(?:429|500|502|503|504|529)(?![\w.,])")


def is_transient_text(text: str) -> bool:
    """True if a failure message matches a transient marker or status.

    The CLI reports failures as text, not types. Public so a caller that never raises a
    `ClaudeError` can classify a raw message with the same marker list."""
    low = (text or "").lower()
    return any(m in low for m in _TRANSIENT_MARKERS) or bool(_TRANSIENT_STATUS.search(low))


def is_transient(exc: BaseException) -> bool:
    """True iff a ClaudeError looks like a transient gateway/CLI blip worth retrying."""
    if not isinstance(exc, ClaudeError) or isinstance(exc, (ClaudeRefusal, ClaudeOutputOverflow,
                                                            ClaudePromptTooLong)):
        return False
    return is_transient_text(str(exc))


# Per-tier internal retry policy for `call_claude`. Ingest-path tiers
# (EXTRACT/CLASSIFY/VISION) default to 0 internal retries because ingest's orchestrator
# loop (`drivers.ingest_one`) retries them; a second layer would double-retry. Every other
# tier gets retry here by default. Overridable via EKG_LLM_MAX_RETRIES or per-tier
# EKG_LLM_MAX_RETRIES_<TIER>.
_INGEST_PATH_TIERS = frozenset({"EXTRACT", "CLASSIFY", "VISION"})
_DEFAULT_MAX_RETRIES = 3
_DEFAULT_BACKOFF_BASE_S = 120.0  # base for `base x attempt`; --llm-retry / EKG_RETRY_BACKOFF_S


def retry_backoff_base() -> float:
    """The base backoff (seconds) shared by both retry mechanisms.

    The actual wait is `base x attempt x jitter`. Set via `--llm-retry` or
    `EKG_RETRY_BACKOFF_S`; default 120."""
    return _env_float("EKG_RETRY_BACKOFF_S", _DEFAULT_BACKOFF_BASE_S)


#: Seconds one `claude -p` call may take. Sized for the slowest profile-assay probes; under a
#: fan-out a long ceiling costs no wall clock because the other workers keep going.
_DEFAULT_CALL_TIMEOUT_S = 900.0


def call_timeout() -> float:
    """The per-call model timeout (seconds), read at call time.

    Set by `--llm-timeout` or `EKG_LLM_TIMEOUT_S`. Read here rather than threaded through each
    stage, so one setting covers the whole pipeline.
    """
    return _env_float("EKG_LLM_TIMEOUT_S", _DEFAULT_CALL_TIMEOUT_S)


def retry_delay(attempt: int, base: float | None = None) -> float:
    """Uniform per-attempt wait shared by call_claude + ingest_one so the timing pattern is
    identical everywhere: `base x (attempt+1) x jitter(+-10%)`. `attempt` is 0-based (0 = the
    wait after the first failure)."""
    b = retry_backoff_base() if base is None else base
    return b * (attempt + 1) * random.uniform(0.9, 1.1)


def _retry_policy(tier: str) -> int:
    """max_retries for a tier in `call_claude`. Env overrides win; ingest-path tiers default
    to 0 (their orchestrator owns retry). Backoff timing is the shared `retry_delay`."""
    tier = tier.upper()
    default_max = 0 if tier in _INGEST_PATH_TIERS else _DEFAULT_MAX_RETRIES
    return max(0, _env_int(f"EKG_LLM_MAX_RETRIES_{tier}",
                           _env_int("EKG_LLM_MAX_RETRIES", default_max)))


# Ingest keeps its own retry loop (in `drivers.ingest_one`): it also retries extract seams
# that raise directly rather than through `call_claude`, and it journals ERROR_TRANSIENT per
# attempt. It shares `retry_backoff_base()`; only the retry count is ingest-specific.
def ingest_retry_policy() -> tuple[int, float]:
    """(max_retries, base_backoff_seconds) for ingest's orchestrator retry loop.

    Count from `EKG_INGEST_MAX_RETRIES` (default 3); base from `retry_backoff_base()`. These are
    the defaults for `--llm-retry` and `run_ingest`; an explicit CLI value wins."""
    return (max(0, _env_int("EKG_INGEST_MAX_RETRIES", _DEFAULT_MAX_RETRIES)),
            retry_backoff_base())


def tier_retry_policy(tier: str) -> tuple[int, float]:
    """(max_retries, base_backoff_seconds) for a caller that runs its own retry loop over a tier.

    Reads the same env names `call_claude` reads for that tier (`EKG_LLM_MAX_RETRIES_<TIER>`,
    then `EKG_LLM_MAX_RETRIES`) and the shared `retry_backoff_base()`."""
    return (_retry_policy(tier), retry_backoff_base())


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    if v is None:
        return default
    try:
        return float(v)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    if v is None:
        return default
    try:
        return int(v)
    except ValueError:
        return default


# --------------------------------------------------------------- usage accounting
# `call_claude` is the only place per-call token usage is visible, and worker threads
# cannot touch the store. Each call appends its usage to a thread-local buffer; a stage
# brackets its per-unit LLM work with `reset_usage()` / `collect_usage()` and records the
# totals against that unit. `call_claude` keeps returning plain `str`.


@dataclass
class UsageTotals:
    """Summed token usage over the LLM calls since the last `reset_usage()` (one
    stage's per-unit work). `n_calls==0` means no real LLM ran (test double, or a
    cache/vocab-hit unit) -> the stage records nothing, so no empty rows."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    n_calls: int = 0
    duration_api_ms: int = 0
    models: set[str] = field(default_factory=set)

    @property
    def model(self) -> str | None:
        """The model id when a single model served the unit (the common case);
        comma-joined if a unit somehow spanned models; None if no call ran."""
        return ",".join(sorted(self.models)) if self.models else None


_usage = threading.local()


def _usage_buf() -> list[dict]:
    buf = getattr(_usage, "buf", None)
    if buf is None:
        buf = _usage.buf = []
    return buf


def reset_usage() -> None:
    """Clear this thread's usage buffer (call before a unit's LLM work)."""
    _usage.buf = []


def drain_usage() -> list[dict]:
    """Return this thread's raw usage records and clear the buffer.

    A parallel pre-pass uses this to capture a call's usage so the serial thread that consumes
    the result can `replay_usage` it, keeping per-unit accounting the same as a live call."""
    records = list(_usage_buf())
    _usage.buf = []
    return records


def replay_usage(records: list[dict]) -> None:
    """Append previously-drained usage records onto this thread's buffer, so the caller's
    `collect_usage()` attributes them to the current unit exactly as a live call would."""
    _usage_buf().extend(records)


def collect_usage() -> UsageTotals:
    """Sum this thread's usage buffer into `UsageTotals` (call after a unit's work).
    Does not clear — call `reset_usage()` to start the next unit."""
    t = UsageTotals()
    for r in _usage_buf():
        t.input_tokens += r.get("input_tokens", 0) or 0
        t.output_tokens += r.get("output_tokens", 0) or 0
        t.cache_read_tokens += r.get("cache_read_input_tokens", 0) or 0
        t.cache_creation_tokens += r.get("cache_creation_input_tokens", 0) or 0
        t.duration_api_ms += r.get("duration_api_ms", 0) or 0
        t.n_calls += 1
        if r.get("model"):
            t.models.add(r["model"])
    return t


def _record_usage(usage: dict, model: str, duration_api_ms: int | None) -> None:
    """Append one call's usage to the thread-local buffer (best-effort; a missing
    `usage` block never breaks the call)."""
    rec = dict(usage) if isinstance(usage, dict) else {}
    rec["model"] = model
    if duration_api_ms is not None:
        rec["duration_api_ms"] = duration_api_ms
    _usage_buf().append(rec)


def call_claude(
    prompt: str,
    *,
    tier: str,
    system: str | None = None,
    settings: str | None = None,
    timeout: float | None = None,
    cut_off_raises: bool = False,
) -> str:
    """Invoke `claude -p` non-interactively and return its text output.

    Retries a transient failure with `retry_delay` up to the tier's `_retry_policy` count
    (0 for ingest-path tiers, whose orchestrator retries). A non-transient `ClaudeError`
    raises immediately; on exhaustion the last error propagates. A failed attempt records no
    usage, so retries do not double-count. `cut_off_raises` is passed to `call_claude_once`. The
    wait before a retry ends early on a stop (`stop_children`), and the error is raised.
    """
    max_retries = _retry_policy(tier)
    attempt = 0
    while True:
        try:
            # `cut_off_raises` is passed only when set, so a stand-in `call_claude_once` without
            # that parameter still works.
            extra = {"cut_off_raises": True} if cut_off_raises else {}
            return call_claude_once(
                prompt, tier=tier, system=system, settings=settings, timeout=timeout, **extra
            )
        except ClaudeError as exc:
            if attempt >= max_retries or not is_transient(exc) or _stopping.is_set():
                raise
            if _wait_unless_stopped(retry_delay(attempt)):
                raise
            attempt += 1


def _wait_unless_stopped(seconds: float) -> bool:
    """Sleep `seconds`, in steps of at most 1 s through `time.sleep`, ending early on a stop
    (`stop_children`). Returns True when stopped."""
    left = seconds
    while left > 0 and not _stopping.is_set():
        step = min(1.0, left)
        time.sleep(step)
        left -= step
    return _stopping.is_set()


# ------------------------------------------------------------- running `claude` processes
#: The `claude` processes this ekg process has running, so a stop can end them (`stop_children`):
#: a cancelled stage must not leave model calls running, and spending, after it exits.
_children: set[subprocess.Popen] = set()
_children_lock = threading.Lock()
#: Set by `stop_children`: no new `claude` process starts, and `call_claude` stops retrying.
_stopping = threading.Event()


def _run_cli(cmd: list[str], *, input: str, env: dict, capture_output: bool, text: bool,
             timeout: float) -> subprocess.CompletedProcess:
    """`subprocess.run` for one `claude -p`, with the process registered while it runs. Like
    `subprocess.run`, a timeout kills the process and raises `TimeoutExpired`."""
    if _stopping.is_set():
        raise ClaudeError("sagekg is stopping: no new model call is started")
    pipe = subprocess.PIPE if capture_output else None
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=pipe, stderr=pipe, text=text,
                            env=env)
    with _children_lock:
        _children.add(proc)
    try:
        try:
            out, err = proc.communicate(input=input, timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    finally:
        with _children_lock:
            _children.discard(proc)


def stopping() -> bool:
    """True once `stop_children` has run: the process is stopping and starts no new call."""
    return _stopping.is_set()


def stop_children(grace: float = 5.0) -> int:
    """Stop every `claude` process this ekg process started: SIGTERM, then SIGKILL for any still
    running after `grace` seconds. From then on no new call starts. Returns how many were running."""
    _stopping.set()
    with _children_lock:
        procs = list(_children)
    for proc in procs:
        try:
            proc.send_signal(signal.SIGTERM)
        except OSError:                       # already gone
            pass
    deadline = time.monotonic() + grace
    for proc in procs:
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()
    return len(procs)


def _stdout_detail(stdout: str | None) -> str:
    """What a failed `claude -p` said on stdout: its JSON result's error status or text, else the raw
    output, cut to 500 characters. Empty when it said nothing."""
    raw = (stdout or "").strip()
    if not raw:
        return ""
    try:
        payload = json.loads(raw)
    except (ValueError, json.JSONDecodeError):
        return raw[:500]
    if isinstance(payload, dict):
        found = _payload_detail(payload)
        if found:
            return found
    return raw[:500]


def _payload_detail(payload: dict) -> str:
    """A failed result's status and message together ("400: Prompt is too long"): the status alone
    would hide what the message says (a prompt past the input limit, a refusal)."""
    parts = [str(payload[k]) for k in ("api_error_status", "result", "error") if payload.get(k)]
    return ": ".join(parts)[:500]


def _user_settings_file() -> str | None:
    """The user's Claude Code settings file, `~/.claude/settings.json`, if it exists. Passed as
    `--settings` when `CLAUDE_SETTINGS` names none, because `call_claude_once` turns off the CLI's
    own settings loading."""
    path = os.path.join(os.path.expanduser("~"), ".claude", "settings.json")
    return path if os.path.isfile(path) else None


def call_claude_once(
    prompt: str,
    *,
    tier: str,
    system: str | None = None,
    settings: str | None = None,
    timeout: float | None = None,
    model: str | None = None,
    disallowed_tools: tuple[str, ...] | list[str] = (),
    cut_off_raises: bool = False,
) -> str:
    """One `claude -p` subprocess call, without retry. Returns the text result.

    Raises `ClaudeError` on a non-zero exit or an `is_error` result, and `ClaudeTimeout` past
    `timeout`. Uses `--output-format json` and records the `usage` block in the thread-local
    buffer only on success.

      * `model`: an explicit id used instead of the tier's resolution. `tier` is still
        required; it names the retry budget and the usage row.
      * `disallowed_tools`: tool names to deny. `claude -p` is an agent that can read files,
        run shell commands and fetch URLs by default; a caller that must control what the
        model sees can block those tools.
      * `cut_off_raises`: a reply that stopped at the output-token limit and still exited 0
        (`stop_reason` "max_tokens") raises `ClaudeOutputOverflow` instead of returning the cut
        text. Off by default, so a caller that reads a partial reply keeps it.

    A reply past the output-token limit raises `ClaudeOutputOverflow`; its usage is recorded
    when the CLI reports it, since an overflow is not retried and its tokens were spent.
    """
    model = model or resolve_model(tier)
    timeout = call_timeout() if timeout is None else timeout
    settings = settings or os.environ.get("CLAUDE_SETTINGS") or _user_settings_file()
    if settings:  # tolerate $HOME / ${HOME} / ~ however the value arrived
        settings = os.path.expanduser(os.path.expandvars(settings))

    # Deliver the prompt on stdin, not argv: a large prompt on argv can exceed ARG_MAX, and
    # with nothing piped the CLI waits 3 s on an empty stdin ("no stdin data received").
    # `--model`, not only ANTHROPIC_MODEL: a settings file's `env` block is applied over the
    # process environment, so an ANTHROPIC_MODEL set there would otherwise replace the tier's.
    # `--setting-sources ""`: the CLI loads no user, project or local settings, and with them no
    # CLAUDE.md, from the user's home or from any folder above the working directory. Otherwise
    # those instructions reach the model with ekg's prompt, and a reply that answers them instead
    # is unreadable. The user's own settings file is passed back with `--settings`
    # (`_user_settings_file`), so the CLI's configuration still applies. `--tools ""`: every ekg
    # call is text in, text out. `--system-prompt` replaces the CLI's own system prompt, which
    # frames the model as a coding agent in a working directory with tools; with that prompt in
    # place a reply can describe exploring the repository, write a tool call as text, or ask a
    # question, instead of doing the task.
    cmd = ["claude", "-p", "--output-format", "json", "--model", model,
           "--setting-sources", "", "--tools", "", "--system-prompt", system or DEFAULT_SYSTEM]
    if settings:
        cmd += ["--settings", settings]
    if disallowed_tools:
        # A named deny list, not an empty allow list: the CLI may read an empty allow list as
        # "no restriction", whereas a named denial either takes effect or errors.
        cmd += ["--disallowed-tools", ",".join(disallowed_tools)]

    env = dict(os.environ)
    env["ANTHROPIC_MODEL"] = model

    try:
        proc = _run_cli(cmd, input=prompt, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        # TimeoutExpired is not a ClaudeError and would escape the retry loop and every
        # stage's ClaudeError guard. Re-raise as ClaudeTimeout; "timed out" is a transient
        # marker, so call_claude retries it.
        raise ClaudeTimeout(f"claude timed out after {timeout}s (model={model})") from exc
    if proc.returncode != 0:
        # The CLI often reports a failure on stdout (its JSON result), not stderr; keep whichever
        # says something, so the cause is in the error and the retry rule can read it.
        # Both when both say something: a warning on stderr must not hide the result's message.
        detail = " | ".join(x for x in (proc.stderr.strip(), _stdout_detail(proc.stdout)) if x) or _NO_MESSAGE
        kind = _error_kind(detail)
        if kind is ClaudeOutputOverflow:
            _record_overflow_usage(proc.stdout, model)
        raise kind(f"claude exited {proc.returncode} (model={model}): {detail}")

    # stdout is one JSON object with `result` (the text), `usage`, `is_error`, and timing. Anything
    # else (a reply cut off part way, which the CLI can print and still exit 0) is a failed call,
    # never text: retried as transient (`_TRANSIENT_MARKERS`).
    raw = proc.stdout.strip()
    try:
        payload = json.loads(raw)
    except (ValueError, json.JSONDecodeError):
        raise ClaudeError(_not_one_result(raw, model)) from None
    if not isinstance(payload, dict):
        raise ClaudeError(_not_one_result(raw, model))
    # The CLI exits 0 on an `is_error` result; raise so the retry path treats it as a failure.
    if payload.get("is_error"):
        detail = _payload_detail(payload) or "unknown"
        kind = _error_kind(detail)
        if kind is ClaudeOutputOverflow and isinstance(payload.get("usage"), dict):
            _record_usage(payload["usage"], model, payload.get("duration_api_ms"))
        raise kind(f"claude result is_error (model={model}): {detail}")
    result = payload.get("result")
    if not isinstance(result, str):
        raise ClaudeError(_not_one_result(raw, model))
    usage = payload.get("usage")
    if isinstance(usage, dict):
        _record_usage(usage, model, payload.get("duration_api_ms"))
    if cut_off_raises and payload.get("stop_reason") == "max_tokens":
        raise ClaudeOutputOverflow(f"claude reply stopped at the output token maximum (model={model})")
    return result.strip()


def _record_overflow_usage(stdout: str, model: str) -> None:
    """Record the usage of a call that exited non-zero on an output overflow, when its stdout is
    the CLI's JSON result and carries one."""
    try:
        payload = json.loads((stdout or "").strip())
    except (ValueError, json.JSONDecodeError):
        return
    if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
        _record_usage(payload["usage"], model, payload.get("duration_api_ms"))


def _not_one_result(raw: str, model: str) -> str:
    """The error for a stdout that is not one JSON result; the byte count shows where it was cut."""
    return f"claude stdout is not one JSON result ({len(raw.encode())} bytes, cut off?) (model={model})"
