"""Tests for `ports/model.py`: the model seam and the retry/cassette behaviour every stage uses.

`ekg/cli.py` builds every stage's model through `build_llm`; the content-addressed cassette makes a
re-run of the four stages free and comparable.
"""
from __future__ import annotations

import copy

import json

import os

import subprocess

import sys

import tempfile

import threading

import unittest

import unittest.mock

from pathlib import Path

from ekg.adapt.corpus import MemoryView                                   # noqa: E402


from ekg.adapt.knobs import KNOBS, Knobs                                  # noqa: E402


from ekg.adapt.ports.model import FakeLLM, LLMCall                          # noqa: E402


_POOL_CACHE: dict = {}


class TestModelSeam(unittest.TestCase):
    """The `claude -p` subprocess seam; the CLI is an agent, so its tool access must be denied."""

    def test_the_cli_call_denies_every_tool_that_could_read_the_corpus(self):
        """The CLI call denies corpus-reading tools, so `exposure=none` holds, and the denial is in
        the cache key, so a tools-enabled recording cannot replay as a tools-denied one."""
        from ekg import llm as EL
        from ekg.adapt.ports import model as LP

        seen = {}

        class _Proc:
            returncode = 0
            stdout = json.dumps({"result": "{}", "usage": {}})
            stderr = ""

        def fake_run(cmd, **kw):
            seen["cmd"], seen["input"] = cmd, kw.get("input")
            return _Proc()

        call = LLMCall(stage="1c_recall", exposure="none", prompt="p", system="s", label="t")
        # `ekg/llm.py` builds the command; the port passes it the denial list.
        with unittest.mock.patch.object(EL, "_run_cli", fake_run):
            LP.ClaudeCliLLM(model="m").complete(call)
        self.assertIn("--disallowed-tools", seen["cmd"])
        denied = seen["cmd"][seen["cmd"].index("--disallowed-tools") + 1].split(",")
        for tool in ("Bash", "Read", "Glob", "Grep", "WebFetch", "Task"):
            self.assertIn(tool, denied)
        self.assertEqual(seen["input"], "p", "the prompt goes on stdin, never argv")
        self.assertNotEqual(
            call.cache_key(),
            LLMCall(stage="1c_recall", exposure="none", prompt="p", system="s", label="t",
                    params={"temperature": 0.0}).cache_key(),
            "the tool policy must be part of the key, or a tools-enabled recording replays clean")

    def test_the_settings_file_r16_requires_now_reaches_the_cli(self):
        """`$CLAUDE_SETTINGS` (gateway and credentials) reaches the CLI as `--settings`."""
        from ekg import llm as EL
        from ekg.adapt.ports import model as LP

        seen = {}

        class _Proc:
            returncode = 0
            stdout = json.dumps({"result": "{}", "usage": {}})
            stderr = ""

        def fake_run(cmd, **kw):
            seen["cmd"] = cmd
            return _Proc()

        call = LLMCall(stage="1b_identify", exposure="none", prompt="p", label="t")
        with unittest.mock.patch.dict(os.environ, {"CLAUDE_SETTINGS": "/tmp/probe-settings.json"}), \
             unittest.mock.patch.object(EL, "_run_cli", fake_run):
            LP.ClaudeCliLLM(model="m").complete(call)
        self.assertEqual(seen["cmd"][seen["cmd"].index("--settings") + 1],
                         "/tmp/probe-settings.json")

    def test_the_calls_own_usage_is_taken_and_the_threads_ledger_is_left_alone(self):
        """`complete` takes its own call's usage from the engine's thread-local ledger and restores
        any usage the thread already held.

        The assay bills tokens per call; the engine accumulates per thread for a stage to drain.
        """
        from ekg import llm as EL
        from ekg.adapt.ports import model as LP

        class _Proc:
            returncode = 0
            stdout = json.dumps({"result": "ok", "duration_api_ms": 1234,
                                 "usage": {"input_tokens": 11, "output_tokens": 7}})
            stderr = ""

        EL.reset_usage()
        EL.replay_usage([{"input_tokens": 500, "output_tokens": 9, "model": "someone-elses"}])
        call = LLMCall(stage="1c_recall", exposure="none", prompt="p", label="t")
        with unittest.mock.patch.object(EL, "_run_cli", lambda cmd, **kw: _Proc()):
            res = LP.ClaudeCliLLM(model="m").complete(call)

        self.assertEqual(res.usage, {"input_tokens": 11, "output_tokens": 7},
                         "the CLI's block verbatim — the engine's added keys are not usage")
        self.assertEqual((res.tokens_in, res.tokens_out), (11, 7))
        self.assertEqual(res.model, "m", "the REQUESTED id, which is also what the cache key uses")
        totals = EL.collect_usage()
        self.assertEqual((totals.n_calls, totals.input_tokens), (1, 500),
                         "our record was taken and theirs put back, exactly once")
        EL.reset_usage()

    def test_the_transport_is_the_engines_and_is_not_reimplemented_here(self):
        """The port uses the engine's `call_claude_once` and does not build its own subprocess.

        The port owns the ledger types, the cassette, the tool denial and the retry budgets.
        """
        from ekg import llm as EL
        from ekg.adapt.ports import model as LP

        self.assertIs(LP.call_claude_once, EL.call_claude_once)
        self.assertFalse(hasattr(LP, "subprocess"),
                         "the port built its own subprocess again")


class TestOneBackend(unittest.TestCase):
    """`build_llm` has one backend, `ClaudeCliLLM`, and the model id is part of the cache key."""

    def test_one_cassette_cannot_serve_another_models_response(self):
        """Different model ids give different cache keys, so a cassette entry never serves
        another model's call."""
        a = LLMCall(stage="1b_identify", exposure="full", prompt="p", model="sonnet")
        b = LLMCall(stage="1b_identify", exposure="full", prompt="p",
                    model="us.anthropic.claude-sonnet-4-6[1m]")
        self.assertNotEqual(a.cache_key(), b.cache_key())

    def test_the_configured_profile_model_wins_over_anthropic_model(self):
        """The profile stage resolves its model like every other stage, from `EKG_MODEL_PROFILE`.
        An `ANTHROPIC_MODEL` set for the CLI elsewhere is never used in its place."""
        from ekg.adapt.ports.model import ClaudeCliLLM, _default_model
        from ekg.llm import ModelNotSet

        env = {"ANTHROPIC_MODEL": "us.anthropic.claude-sonnet-4-6[1m]",
               "EKG_MODEL_PROFILE": "us.anthropic.claude-opus-4-8[1M]"}
        with unittest.mock.patch.dict(os.environ, env):
            self.assertEqual(_default_model(), "us.anthropic.claude-opus-4-8[1M]")
            self.assertEqual(ClaudeCliLLM().model, "us.anthropic.claude-opus-4-8[1M]")
        with unittest.mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": "elsewhere"}):
            os.environ.pop("EKG_MODEL_PROFILE", None)
            with self.assertRaises(ModelNotSet):
                _default_model()

    def test_build_llm_has_one_backend_and_no_selector(self):
        from ekg.adapt.ports import model as LP

        with tempfile.TemporaryDirectory() as td:
            for model in ("sonnet", "gpt-4o-mini", None):
                built = LP.build_llm(cassette_dir=td, model=model)
                self.assertIsInstance(built.backend, LP.ClaudeCliLLM, model)
        self.assertFalse(hasattr(LP, "AzureOpenAiGatewayLLM"))
        self.assertFalse(hasattr(LP, "wants_gateway"),
                         "no dead selector: nothing routes on the model id any more")


class TestRetryPolicy(unittest.TestCase):
    """How the seam retries or raises on a failed call.

    Stage 1 fans out up to `--workers` calls at once, so transient failures are expected under
    load. The policy follows the engine's (`ekg/llm.py`), with a separate timeout budget.
    """

    class _Proc:
        def __init__(self, returncode=0, stdout="", stderr=""):
            self.returncode, self.stdout, self.stderr = returncode, stdout, stderr

    @staticmethod
    def _json(**kw) -> str:
        return json.dumps({"result": "{}", "usage": {}, **kw})

    def _run(self, procs, **llm_kw):
        """Drive `complete` against a queued list of subprocess outcomes. Returns (result, n)."""
        from ekg import llm as EL
        from ekg.adapt.ports import model as LP

        queue, slept = list(procs), []

        def fake_run(cmd, **kw):
            out = queue.pop(0)
            if isinstance(out, BaseException):
                raise out
            return out

        call = LLMCall(stage="1c_recall", exposure="none", prompt="p", label="t")
        # `EL._run_cli` because the transport is the engine's; the retry loop and its two
        # budgets stay in the port, which is what `slept` counts.
        with unittest.mock.patch.object(EL, "_run_cli", fake_run), \
             unittest.mock.patch.object(LP.time, "sleep", slept.append):
            res = LP.ClaudeCliLLM(model="m", **llm_kw).complete(call)
        return res, len(procs) - len(queue), slept

    def test_transient_markers_are_the_engines_list(self):
        from ekg.adapt.ports import model as LP

        for text in ("HTTP 429 Too Many Requests", "Throttling", "rate limit exceeded",
                     "503 Service Unavailable", "Overloaded", "Read timeout",
                     "Error: no stdin data received"):
            self.assertTrue(LP.is_transient(text), text)
        for text in ("401 Unauthorized", "403 Forbidden", "invalid model id", ""):
            self.assertFalse(LP.is_transient(text), text)

    def test_backoff_grows_with_the_attempt_and_is_jittered(self):
        """Backoff grows with the attempt and is jittered, so workers throttled together do not
        retry together."""
        from ekg.adapt.ports import model as LP

        for attempt, lo, hi in ((0, 9.0, 11.0), (1, 18.0, 22.0), (2, 27.0, 33.0)):
            waits = {LP.retry_delay(attempt, 10.0) for _ in range(50)}
            self.assertTrue(all(lo <= w <= hi for w in waits), sorted(waits)[:3])
            self.assertGreater(len(waits), 40, "no jitter at all")

    def test_a_rate_limited_reply_is_retried_and_not_raised(self):
        """A 429 that arrives with exit code 0 and `is_error: true` is retried after a wait.

        `claude -p` reports rate limits on the success path, with the message in `result`.
        """
        res, n, slept = self._run([
            self._Proc(0, self._json(is_error=True, result="429 rate limit exceeded")),
            self._Proc(0, self._json(result="ok")),
        ])
        self.assertEqual(res.text, "ok")
        self.assertEqual(n, 2)
        self.assertEqual(len(slept), 1, "a transient is_error must wait before retrying")

    def test_a_non_transient_is_error_still_raises_on_the_first_occurrence(self):
        """A non-transient `is_error` reply, such as a bad credential, raises without retrying."""
        from ekg.adapt.ports import model as LP

        with self.assertRaises(LP.LLMError) as ctx:
            self._run([self._Proc(0, self._json(is_error=True, result="401 Unauthorized"))])
        self.assertIn("401", str(ctx.exception))

    def test_a_non_transient_exit_code_raises_immediately_too(self):
        from ekg.adapt.ports import model as LP

        with self.assertRaises(LP.LLMError):
            self._run([self._Proc(2, "", "unknown flag --nope")])

    def test_a_transient_exit_code_is_retried(self):
        res, n, slept = self._run([self._Proc(1, "", "503 overloaded"),
                                   self._Proc(0, self._json(result="ok"))])
        self.assertEqual((res.text, n, len(slept)), ("ok", 2, 1))

    def test_a_timeout_is_retried_once_and_then_raises(self):
        """A timeout is retried once, on a budget separate from the transient budget of 3, since
        a call that exceeds the limit usually exceeds it again."""
        from ekg.adapt.ports import model as LP

        expired = subprocess.TimeoutExpired(cmd="claude", timeout=900.0)
        res, n, slept = self._run([expired, self._Proc(0, self._json(result="ok"))])
        self.assertEqual((res.text, n, len(slept)), ("ok", 2, 1))

        with self.assertRaises(LP.LLMError) as ctx:
            self._run([expired, expired, self._Proc(0, self._json(result="ok"))])
        self.assertIn("timed out", str(ctx.exception))
        self.assertIn("x2", str(ctx.exception), "the message must say how many attempts were made")

    def test_the_default_timeout_is_sized_above_the_measured_worst_case(self):
        """The default timeout is at least 900 s, with 1 timeout retry and 3 transient retries.

        Under a fan-out a long timeout costs no wall clock, because the other workers continue.
        """
        from ekg.adapt.ports import model as LP

        self.assertGreaterEqual(LP.ClaudeCliLLM().timeout, 900.0)
        self.assertEqual(LP.ClaudeCliLLM().timeout_retries, 1)
        self.assertEqual(LP.ClaudeCliLLM().max_retries, 3)

class TestCassetteUnderConcurrency(unittest.TestCase):
    """Cassette writes, reads and counters when every worker shares one store."""

    def _store(self, root):
        from ekg.adapt.ports import model as LP

        return LP.CassetteStore(root), LP

    def test_a_put_is_atomic_and_leaves_no_temp_file_behind(self):
        """`put` writes atomically and leaves no temp file, so a concurrent reader never sees a
        half-written entry."""
        with tempfile.TemporaryDirectory() as tmp:
            store, LP = self._store(tmp)
            call = LLMCall(stage="1b_identify", exposure="sampled", prompt="p", label="t")
            store.put("k1", call, LP.LLMResult(text="answer", model="m"), corpus_id="c")
            self.assertEqual([p.name for p in Path(tmp).glob("*.tmp-*")], [])
            self.assertEqual(store.get("k1").text, "answer")

    def test_a_failed_put_removes_its_temp_file_rather_than_leaving_a_stub(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, LP = self._store(tmp)
            target = Path(tmp) / "k2.json"
            with unittest.mock.patch.object(LP.os, "replace",
                                            side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    store._write_atomic(target, "{}")
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), [])

    def test_concurrent_writes_and_reads_never_see_a_partial_entry(self):
        """8 threads writing and reading the same entry never see a partial one."""
        with tempfile.TemporaryDirectory() as tmp:
            store, LP = self._store(tmp)
            call = LLMCall(stage="1b_identify", exposure="sampled", prompt="p", label="t")
            big = "x" * 200_000
            errors: list = []

            def churn(i):
                try:
                    for _ in range(20):
                        store.put("shared", call, LP.LLMResult(text=big, model="m"))
                        got = store.get("shared")
                        if got is not None and got.text != big:
                            errors.append(len(got.text))
                except Exception as exc:                              # noqa: BLE001
                    errors.append(repr(exc))

            threads = [threading.Thread(target=churn, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            self.assertEqual([p.name for p in Path(tmp).glob("*.tmp-*")], [])

    def test_the_published_counters_are_right_after_a_concurrent_hammering(self):
        """`hits`, `misses` and `written` are exact after concurrent use; they are reported in
        the artefact.

        This catches a counter bumped on the wrong path; it does not show the lock is needed.
        """
        with tempfile.TemporaryDirectory() as tmp:
            store, LP = self._store(tmp)
            call = LLMCall(stage="1b_identify", exposure="sampled", prompt="p", label="t")

            def churn(i):
                for j in range(50):
                    store.put(f"k{i}-{j}", call, LP.LLMResult(text="a", model="m"))
                    store.get(f"k{i}-{j}")
                    store.get(f"absent-{i}-{j}")

            threads = [threading.Thread(target=churn, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(store.written, 400)
            self.assertEqual(store.hits, 400)
            self.assertEqual(store.misses, 400)

    def test_the_cached_wrapper_counts_live_calls_and_ports_without_losing_any(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, LP = self._store(tmp)
            backend = FakeLLM({"1b_identify": "{}"})
            cached = LP.CachedLLM(backend, store, corpus_id="here")

            def churn(i):
                for j in range(40):
                    cached.complete(LLMCall(stage="1b_identify", exposure="sampled",
                                            prompt=f"p{i}-{j}", label="t"))

            threads = [threading.Thread(target=churn, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(cached.live_calls, 320)

class TestFakeLLMScriptShapes(unittest.TestCase):
    """`FakeLLM` takes three script shapes, and only one of them is order-dependent."""

    def _ask(self, fake, label="g"):
        return fake.complete(LLMCall(stage="1b_identify", exposure="none", prompt="p",
                                     label=label)).text

    def test_a_list_is_a_queue_popped_in_call_order(self):
        fake = FakeLLM({"1b_identify": ["one", "two"]})
        self.assertEqual([self._ask(fake), self._ask(fake)], ["one", "two"])
        with self.assertRaises(Exception):
            self._ask(fake)

    def test_a_string_answers_every_call_to_that_stage(self):
        fake = FakeLLM({"1b_identify": "same"})
        self.assertEqual({self._ask(fake) for _ in range(5)}, {"same"})

    def test_a_dict_routes_on_the_label_with_a_star_fallback(self):
        """A dict script routes on the label, falling back to `*`; it is order-independent, so it
        stays valid under a fan-out."""
        fake = FakeLLM({"1b_identify": {"bol": "A", "*": "B"}})
        self.assertEqual(self._ask(fake, "bol"), "A")
        self.assertEqual(self._ask(fake, "inv"), "B")

    def test_a_dict_with_no_fallback_fails_loudly_on_an_unrouted_label(self):
        """An unrouted label raises `LLMError` naming the label, rather than returning nothing."""
        from ekg.adapt.ports import model as LP

        fake = FakeLLM({"1b_identify": {"bol": "A"}})
        with self.assertRaises(LP.LLMError) as ctx:
            self._ask(fake, "inv")
        self.assertIn("'inv'", str(ctx.exception))

if __name__ == "__main__":
    unittest.main()
