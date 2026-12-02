"""Transient retry inside `call_claude`, shared across all stages.

A transient error (429/overloaded/timeout/`no stdin`) retries with backoff for the downstream
tiers (resolve/claims/generate/harmonize/query). Ingest-path tiers (extract/classify/vision)
keep max_retries=0 here, so the orchestrator's retry is their only retry. A non-transient
ClaudeError raises immediately.
"""

from __future__ import annotations

import json
import random
import subprocess

import pytest

from ekg import llm
from ekg.llm import ClaudeError, call_claude, collect_usage, is_transient, reset_usage


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """Make backoff instant so tests don't actually wait."""
    monkeypatch.setattr(llm.time, "sleep", lambda *_: None)


# ------------------------------------------------------------------ is_transient
def test_is_transient_matches_known_shapes():
    for msg in ("HTTP 429", "throttled", "rate limit", "request timeout",
                "timed out", "503 Service Unavailable", "overloaded_error",
                "Warning: no stdin data received in 3s"):
        assert is_transient(ClaudeError(msg)), msg


def test_a_server_error_the_provider_asks_to_retry_is_transient():
    for msg in ("claude exited 1 (model=us.anthropic.claude-haiku-4-5-20251001-v1:0): API Error: The "
                "system encountered an unexpected error during processing. Try your request again.",
                'API Error: 500 {"type":"error","error":{"type":"api_error","message":"Internal server error"}}',
                "InternalServerException: boom", "status 500"):
        assert is_transient(ClaudeError(msg)), msg


def test_a_gateway_that_closed_the_connection_is_transient():
    assert is_transient(ClaudeError("claude exited 1: API Error: Connection closed by gateway"))


def test_a_status_inside_a_model_id_or_a_token_count_is_not_transient():
    for msg in ("claude exited 1 (model=us.anthropic.claude-3-7-sonnet-20250219-v1:0): invalid request",
                "prompt is too long: 250012 tokens > 200000 maximum",
                "Prompt is too long: 204291 tokens",
                "input length and max_tokens exceed context limit: 195000 + 8000 > 200000"):
        assert not is_transient(ClaudeError(msg)), msg


def test_a_refusal_or_overflow_that_says_try_again_is_not_transient():
    from ekg.llm import ClaudeOutputOverflow, ClaudeRefusal
    assert not is_transient(ClaudeRefusal("can't help with this. Try your request again."))
    assert not is_transient(ClaudeOutputOverflow("500 tokens past the limit; try your request again"))


def test_is_transient_false_for_auth_and_non_claude():
    assert not is_transient(ClaudeError("invalid api key / 403 forbidden"))
    assert not is_transient(ValueError("not even a ClaudeError"))


# ------------------------------------------------------------------ retry loop
def _counter_once(fail_times: int, exc: Exception, ok: str = "ok"):
    """A fake `call_claude_once` that raises `exc` the first `fail_times` calls, then
    returns `ok`. Returns (fn, calls-list) so the test can count invocations."""
    calls = {"n": 0}

    def fn(prompt, *, tier, system=None, settings=None, timeout=600.0):
        calls["n"] += 1
        if calls["n"] <= fail_times:
            raise exc
        return ok

    return fn, calls


def test_downstream_tier_retries_transient_then_succeeds(monkeypatch):
    fn, calls = _counter_once(2, ClaudeError("overloaded_error"))
    monkeypatch.setattr(llm, "call_claude_once", fn)
    assert call_claude("p", tier="RESOLVE") == "ok"
    assert calls["n"] == 3  # 2 failures + 1 success


def test_downstream_tier_raises_after_exhausting_retries(monkeypatch):
    fn, calls = _counter_once(99, ClaudeError("429 too many requests"))
    monkeypatch.setattr(llm, "call_claude_once", fn)
    with pytest.raises(ClaudeError):
        call_claude("p", tier="CLAIMS")
    assert calls["n"] == 1 + llm._DEFAULT_MAX_RETRIES  # initial + max_retries


def test_non_transient_raises_immediately_no_retry(monkeypatch):
    fn, calls = _counter_once(99, ClaudeError("invalid api key / 403 forbidden"))
    monkeypatch.setattr(llm, "call_claude_once", fn)
    with pytest.raises(ClaudeError):
        call_claude("p", tier="GENERATE")
    assert calls["n"] == 1  # no retry on a non-transient error


def test_ingest_path_tier_does_not_retry_internally(monkeypatch):
    """EXTRACT/CLASSIFY/VISION raise on the first transient failure; the orchestrator owns
    their retry."""
    for tier in ("EXTRACT", "CLASSIFY", "VISION"):
        fn, calls = _counter_once(99, ClaudeError("overloaded_error"))
        monkeypatch.setattr(llm, "call_claude_once", fn)
        with pytest.raises(ClaudeError):
            call_claude("p", tier=tier)
        assert calls["n"] == 1, tier


def test_env_override_enables_retry_for_ingest_tier(monkeypatch):
    """A run can opt an ingest tier into internal retry via env (per-tier wins)."""
    monkeypatch.setenv("EKG_LLM_MAX_RETRIES_EXTRACT", "2")
    fn, calls = _counter_once(99, ClaudeError("timeout"))
    monkeypatch.setattr(llm, "call_claude_once", fn)
    with pytest.raises(ClaudeError):
        call_claude("p", tier="EXTRACT")
    assert calls["n"] == 3  # 1 + 2


# ------------------------------------------------------------------ shared ingest retry config
def test_ingest_retry_policy_defaults_and_env_override(monkeypatch):
    from ekg.llm import ingest_retry_policy

    monkeypatch.delenv("EKG_INGEST_MAX_RETRIES", raising=False)
    monkeypatch.delenv("EKG_RETRY_BACKOFF_S", raising=False)
    assert ingest_retry_policy() == (3, 120.0)          # outage-riding default

    monkeypatch.setenv("EKG_INGEST_MAX_RETRIES", "5")
    monkeypatch.setenv("EKG_RETRY_BACKOFF_S", "300")     # shared base knob
    assert ingest_retry_policy() == (5, 300.0)


def test_retry_timing_is_uniform_across_ingest_and_downstream(monkeypatch):
    """Backoff is `base x attempt x jitter` everywhere; `--llm-retry` (EKG_RETRY_BACKOFF_S)
    sets the base for both ingest and downstream."""
    from ekg.llm import ingest_retry_policy, retry_backoff_base, retry_delay

    monkeypatch.delenv("EKG_RETRY_BACKOFF_S", raising=False)
    monkeypatch.setattr(random, "uniform", lambda a, b: 1.0)  # kill jitter
    assert retry_backoff_base() == 120.0
    assert [retry_delay(a) for a in range(3)] == [120.0, 240.0, 360.0]   # downstream pattern
    assert ingest_retry_policy()[1] == 120.0                             # ingest same base

    monkeypatch.setenv("EKG_RETRY_BACKOFF_S", "20")        # one knob lowers both
    assert [retry_delay(a) for a in range(3)] == [20.0, 40.0, 60.0]
    assert ingest_retry_policy()[1] == 20.0


def test_ingest_uses_policy_when_args_omitted(project, store, monkeypatch):
    """With max_retries omitted, ingest takes it from ingest_retry_policy; with env set to 0
    retries, an always-transient seam quarantines after one call."""
    from ekg.core import JournalStatus
    from _fakes import decode_and_ingest, write_doc

    monkeypatch.setenv("EKG_INGEST_MAX_RETRIES", "0")
    write_doc(project.sources_dir, "abstract.md", "TRIAL-9 ORR 30%.")

    class _AlwaysTransient:
        def __init__(self): self.calls = 0
        def extract(self, system, prompt, *, tier):
            self.calls += 1
            raise ClaudeError("overloaded_error")

    llm = _AlwaysTransient()
    rep = decode_and_ingest(project, extract_llm=llm, workers=1, store=store, llm_retry=0.001)
    assert rep.quarantined == 1 and llm.calls == 1      # 0 retries from the shared policy


# ------------------------------------------------------------------ accounting
def test_failed_attempt_records_no_usage_only_the_success(monkeypatch):
    """A retried call must not double-count tokens: a failing attempt raises before
    recording, so only the successful attempt's usage lands in the buffer."""
    state = {"n": 0}

    def fake_run(cmd, input=None, env=None, capture_output=None, text=None, timeout=None):
        state["n"] += 1

        class P:
            pass

        if state["n"] == 1:  # first attempt: transient failure, no stdout usage
            P.returncode = 1
            P.stderr = "overloaded_error"
            P.stdout = ""
        else:  # retry succeeds with a usage block
            P.returncode = 0
            P.stderr = ""
            P.stdout = json.dumps(
                {"result": "ok", "usage": {"input_tokens": 50, "output_tokens": 10}}
            )
        return P()

    monkeypatch.setattr(llm, "_run_cli", fake_run)
    reset_usage()
    assert call_claude("p", tier="RESOLVE") == "ok"
    t = collect_usage()
    assert t.n_calls == 1  # only the success recorded, not the failed attempt
    assert t.input_tokens == 50 and t.output_tokens == 10


# ---------------------------------------------- the seam the profile assay calls
# `call_claude_once` takes optional `model` and `disallowed_tools` for `ekg/adapt/ports/model.py`.
# These tests pin both, and check that a caller passing neither is unaffected.


def _json_ok(text="ok"):
    def fake_run(cmd, input=None, env=None, capture_output=None, text_=None, **kw):
        class P:
            returncode = 0
            stderr = ""
            stdout = json.dumps({"result": text, "usage": {"input_tokens": 1, "output_tokens": 1}})
        _json_ok.cmd = cmd
        _json_ok.env = env
        return P()
    return fake_run


def test_an_explicit_model_overrides_the_tier_resolution(monkeypatch):
    """A caller that resolved an id itself names the model directly; the tier still names the
    retry budget and the usage row, so it stays required."""
    from ekg import llm

    monkeypatch.setattr(llm, "_run_cli", _json_ok())
    assert llm.call_claude_once("p", tier="PROFILE", model="a-specific-id") == "ok"
    assert _json_ok.env["ANTHROPIC_MODEL"] == "a-specific-id"

    llm.call_claude_once("p", tier="PROFILE")
    assert _json_ok.env["ANTHROPIC_MODEL"] == llm.resolve_model("PROFILE")


def test_the_model_is_passed_as_a_flag_so_a_settings_file_cannot_replace_it(monkeypatch):
    """A Claude Code settings file's `env` block overrides the process environment, so the model
    must also reach the CLI as `--model`, which the settings file does not override."""
    from ekg import llm

    monkeypatch.setattr(llm, "_run_cli", _json_ok())
    llm.call_claude_once("p", tier="CLASSIFY", model="m-1")
    i = _json_ok.cmd.index("--model")
    assert _json_ok.cmd[i + 1] == "m-1"


def test_denied_tools_reach_the_cli_and_are_absent_by_default(monkeypatch):
    """`disallowed_tools` reaches the CLI as `--disallowed-tools`; with none given, the flag is
    absent. `claude -p` is an agent, so this stops it reading the corpus with its own tools."""
    from ekg import llm

    monkeypatch.setattr(llm, "_run_cli", _json_ok())
    llm.call_claude_once("p", tier="PROFILE", disallowed_tools=("Bash", "Read"))
    cmd = _json_ok.cmd
    assert cmd[cmd.index("--disallowed-tools") + 1] == "Bash,Read"

    llm.call_claude_once("p", tier="EXTRACT")
    assert "--disallowed-tools" not in _json_ok.cmd


def test_a_timeout_raises_the_subclass_and_is_still_a_transient_claude_error(monkeypatch):
    """A timeout raises `ClaudeTimeout`, a transient `ClaudeError` subclass, so callers can
    budget timeouts separately while `ClaudeError` handlers still catch it."""
    from ekg import llm

    def fake_run(cmd, input=None, env=None, capture_output=None, text=None, timeout=None):
        raise subprocess.TimeoutExpired(cmd, timeout or 1)

    monkeypatch.setattr(llm, "_run_cli", fake_run)
    with pytest.raises(llm.ClaudeTimeout) as caught:
        llm.call_claude_once("p", tier="PROFILE", timeout=1.0)
    assert isinstance(caught.value, llm.ClaudeError)
    assert llm.is_transient(caught.value)


def test_no_claude_md_or_tools_reach_a_model_call(monkeypatch):
    """`claude -p` would otherwise load every CLAUDE.md from the user's home and from each folder
    above the working directory, and give the model file and shell tools. A call loads no
    settings sources and no tools."""
    from ekg import llm

    monkeypatch.setattr(llm, "_run_cli", _json_ok())
    llm.call_claude_once("p", tier="CLAIMS")
    cmd = _json_ok.cmd
    assert cmd[cmd.index("--setting-sources") + 1] == ""
    assert cmd[cmd.index("--tools") + 1] == ""


def test_every_call_replaces_the_clis_system_prompt(monkeypatch):
    """The CLI's own system prompt frames the model as a coding agent with a working directory;
    a call carries ekg's system prompt in its place, or a neutral one when the caller has none."""
    from ekg import llm

    monkeypatch.setattr(llm, "_run_cli", _json_ok())
    llm.call_claude_once("p", tier="CLAIMS", system="Judge the claims.")
    cmd = _json_ok.cmd
    assert cmd[cmd.index("--system-prompt") + 1] == "Judge the claims."
    assert "--append-system-prompt" not in cmd
    llm.call_claude_once("p", tier="CLAIMS")
    cmd = _json_ok.cmd
    assert cmd[cmd.index("--system-prompt") + 1] == llm.DEFAULT_SYSTEM
    assert "--append-system-prompt" not in cmd


def test_the_users_own_settings_file_still_applies(monkeypatch, tmp_path):
    """With the CLI's settings loading off, `~/.claude/settings.json` is passed explicitly when
    `CLAUDE_SETTINGS` names no file; `CLAUDE_SETTINGS` wins when set."""
    from ekg import llm

    monkeypatch.setattr(llm, "_run_cli", _json_ok())
    monkeypatch.delenv("CLAUDE_SETTINGS", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    llm.call_claude_once("p", tier="CLAIMS")
    assert "--settings" not in _json_ok.cmd  # no user file -> nothing passed

    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.json").write_text("{}")
    llm.call_claude_once("p", tier="CLAIMS")
    cmd = _json_ok.cmd
    assert cmd[cmd.index("--settings") + 1] == str(tmp_path / ".claude" / "settings.json")

    gateway = tmp_path / "gateway.json"
    gateway.write_text("{}")
    monkeypatch.setenv("CLAUDE_SETTINGS", str(gateway))
    llm.call_claude_once("p", tier="CLAIMS")
    cmd = _json_ok.cmd
    assert cmd[cmd.index("--settings") + 1] == str(gateway)


def _failing(rc=1, stderr="", stdout=""):
    def fake_run(cmd, input=None, env=None, capture_output=None, text_=None, **kw):
        class P:
            returncode = rc
        P.stderr, P.stdout = stderr, stdout
        return P()
    return fake_run


@pytest.mark.parametrize("stdout,expect,transient", [
    ("", "no message from the CLI", True),                                   # said nothing
    (json.dumps({"is_error": True, "api_error_status": 529}), "529", True),  # overloaded gateway
    (json.dumps({"is_error": True, "result": "Prompt is too long"}), "Prompt is too long", False),
    ("plain words on stdout", "plain words on stdout", False),
])
def test_a_failed_call_keeps_what_the_cli_said_on_stdout(monkeypatch, stdout, expect, transient):
    """With nothing on stderr, the CLI's stdout is the cause: it goes into the error, and decides
    whether the call is worth retrying. A silent exit is retried; a prompt that is too long is not."""
    from ekg import llm

    monkeypatch.setattr(llm, "_run_cli", _failing(stdout=stdout))
    with pytest.raises(llm.ClaudeError) as caught:
        llm.call_claude_once("p", tier="CLAIMS")
    assert expect in str(caught.value)
    assert llm.is_transient(caught.value) is transient


def test_a_silent_exit_is_retried_and_then_succeeds(monkeypatch):
    from ekg import llm

    calls = {"n": 0}
    ok = _json_ok("fine")

    def flaky(cmd, **kw):
        calls["n"] += 1
        return _failing()(cmd, **kw) if calls["n"] == 1 else ok(cmd, **kw)

    monkeypatch.setattr(llm, "_run_cli", flaky)
    monkeypatch.setattr(llm, "retry_delay", lambda attempt, base=None: 0)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    assert llm.call_claude("p", tier="GENERATE") == "fine" and calls["n"] == 2


def test_an_unset_model_id_names_the_variable_to_set(monkeypatch):
    """The engine ships no model ids: a tier whose variables are all unset stops with the
    stage's variable to set."""
    from ekg import llm

    monkeypatch.delenv("EKG_MODEL_HARMONIZE", raising=False)
    with pytest.raises(llm.ModelNotSet, match="EKG_MODEL_HARMONIZE"):
        llm.resolve_model("HARMONIZE")


def test_a_part_of_a_stage_falls_back_to_the_stage_model(monkeypatch):
    """`EKG_MODEL_INGEST_CLASSIFY` and `EKG_MODEL_QUERY_VERIFY` set one call; unset, the call uses
    its stage's model."""
    from ekg import llm

    monkeypatch.setenv("EKG_MODEL_INGEST", "m-ingest")
    monkeypatch.setenv("EKG_MODEL_QUERY", "m-query")
    for name in ("EKG_MODEL_INGEST_CLASSIFY", "EKG_MODEL_QUERY_VERIFY"):
        monkeypatch.delenv(name, raising=False)
    assert [llm.resolve_model(t) for t in ("CLASSIFY", "EXTRACT", "VISION")] == ["m-ingest"] * 3
    assert [llm.resolve_model(t) for t in ("QUERY", "VERIFY")] == ["m-query"] * 2
    monkeypatch.setenv("EKG_MODEL_INGEST_CLASSIFY", "m-classify")
    monkeypatch.setenv("EKG_MODEL_QUERY_VERIFY", "m-verify")
    assert llm.resolve_model("CLASSIFY") == "m-classify" and llm.resolve_model("EXTRACT") == "m-ingest"
    assert llm.resolve_model("VERIFY") == "m-verify" and llm.resolve_model("QUERY") == "m-query"


def test_the_context_window_follows_the_id(monkeypatch):
    """An id with `[1M]` appended opts in to the 1M window; a plain id gets the standard one."""
    from ekg import llm

    monkeypatch.setenv("EKG_MODEL_HARMONIZE", "us.anthropic.claude-opus-4-8")
    assert llm.context_window_tokens(llm.resolve_model("HARMONIZE")) < 1_000_000
    monkeypatch.setenv("EKG_MODEL_HARMONIZE", "us.anthropic.claude-opus-4-8[1M]")
    assert llm.context_window_tokens(llm.resolve_model("HARMONIZE")) == 1_000_000


# ------------------------------------------------------------------ cut-off replies
def _cut_then_whole(cuts: int):
    """A fake `_run_cli`: stdout cut at 1,536 bytes for the first `cuts` calls, then whole."""
    import json as _json
    import subprocess as _sp

    whole = _json.dumps({"type": "result", "subtype": "success", "is_error": False,
                         "result": "# Drug X\n\n" + "Drug X was studied in Trial Y. " * 60,
                         "usage": {"input_tokens": 9, "output_tokens": 6}}, separators=(",", ":"))
    cut = whole.encode()[:1536].decode("utf-8", "ignore")
    calls = {"n": 0}

    def run(cmd, **kw):
        calls["n"] += 1
        return _sp.CompletedProcess(cmd, 0, cut if calls["n"] <= cuts else whole, "")
    return run, calls


def test_a_cut_reply_is_retried_and_the_whole_reply_wins(monkeypatch):
    run, calls = _cut_then_whole(1)
    monkeypatch.setattr(llm, "_run_cli", run)
    monkeypatch.setattr(llm, "retry_delay", lambda *a, **k: 0)
    out = call_claude("p", tier="GENERATE")
    assert out.startswith("# Drug X") and calls["n"] == 2


def test_a_reply_that_stays_cut_raises_after_the_retries(monkeypatch):
    run, calls = _cut_then_whole(99)
    monkeypatch.setattr(llm, "_run_cli", run)
    monkeypatch.setattr(llm, "retry_delay", lambda *a, **k: 0)
    with pytest.raises(ClaudeError, match=r"not one JSON result \(1536 bytes"):
        call_claude("p", tier="GENERATE")
    assert calls["n"] > 1


@pytest.mark.parametrize("stdout", ['{"type":"result","is_error":false}', '["x"]',
                                    '{"type":"result","result":null}'])
def test_a_reply_with_no_text_result_raises(monkeypatch, stdout):
    import subprocess as _sp
    monkeypatch.setattr(llm, "_run_cli", lambda cmd, **kw: _sp.CompletedProcess(cmd, 0, stdout, ""))
    with pytest.raises(ClaudeError, match="not one JSON result"):
        llm.call_claude_once("p", tier="GENERATE")


def _err(payload: dict) -> str:
    return json.dumps({"is_error": True, **payload})


@pytest.mark.parametrize("stdout,kind,contains,transient", [
    (_err({"api_error_status": 400, "result": "Prompt is too long"}), "ClaudePromptTooLong",
     "400: Prompt is too long", False),
    (_err({"api_error_status": 400, "result": "prompt is too long: 250012 tokens > 200000 maximum"}),
     "ClaudePromptTooLong", "250012 tokens", False),
    (_err({"api_error_status": 400, "result": "Input is too long for requested model."}),
     "ClaudePromptTooLong", "400: Input is too long", False),
    (_err({"api_error_status": 400, "result": "input length and `max_tokens` exceed context limit: "
                                              "195000 + 8000 > 200000"}),
     "ClaudePromptTooLong", "exceed context limit", False),
    (_err({"api_error_status": 400, "result": "API Error: M can't help with this."}), "ClaudeRefusal",
     "400: API Error", False),
    (_err({"api_error_status": 400, "result": "Claude's response exceeded the 32000 output token maximum"}),
     "ClaudeOutputOverflow", "output token maximum", False),
    (_err({"api_error_status": 400, "result": "invalid request"}), "ClaudeError", "400: invalid request", False),
    (_err({"api_error_status": 400, "result": 'invalid request {"request_id":"req_011CV500Xa"} 1,500 tokens'}),
     "ClaudeError", "req_011CV500Xa", False),
    (_err({"api_error_status": 429, "result": "rate limited"}), "ClaudeError", "429: rate limited", True),
    (_err({"api_error_status": 400}), "ClaudeError", "): 400", False),
    (_err({"api_error_status": 400, "result": "Prompt is too long", "error": "x"}), "ClaudePromptTooLong",
     "400: Prompt is too long: x", False),
])
def test_a_failed_call_keeps_its_status_and_its_message_together(monkeypatch, stdout, kind, contains,
                                                                  transient):
    """The status alone would hide what the message says: a 400 that says the prompt is too long
    is a prompt too long (so the caller can split it), and a number inside an id is not a status."""
    from ekg import llm
    monkeypatch.setattr(llm, "_run_cli", _failing(rc=1, stdout=stdout))
    with pytest.raises(ClaudeError) as e:
        llm.call_claude_once("p", tier="CLAIMS")
    assert type(e.value).__name__ == kind
    assert contains in str(e.value)
    assert is_transient(e.value) is transient


def test_a_warning_on_stderr_does_not_hide_the_results_message(monkeypatch):
    from ekg import llm
    from ekg.llm import ClaudePromptTooLong
    monkeypatch.setattr(llm, "_run_cli", _failing(
        rc=1, stderr="Warning: foo", stdout=_err({"api_error_status": 400, "result": "Prompt is too long"})))
    with pytest.raises(ClaudePromptTooLong) as e:
        llm.call_claude_once("p", tier="CLAIMS")
    assert "Warning: foo | 400: Prompt is too long" in str(e.value)


def test_an_is_error_result_on_exit_0_keeps_its_status_and_message(monkeypatch):
    from ekg import llm
    from ekg.llm import ClaudePromptTooLong
    monkeypatch.setattr(llm, "_run_cli", _failing(
        rc=0, stdout=_err({"api_error_status": 400, "result": "Prompt is too long"})))
    with pytest.raises(ClaudePromptTooLong) as e:
        llm.call_claude_once("p", tier="CLAIMS")
    assert "400: Prompt is too long" in str(e.value)
