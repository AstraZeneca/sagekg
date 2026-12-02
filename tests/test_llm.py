"""Model-call settings read from the environment."""

from __future__ import annotations


def test_the_context_window_comes_from_the_id_then_the_setting(monkeypatch):
    from ekg.llm import context_window_tokens

    monkeypatch.delenv("EKG_CONTEXT_TOKENS", raising=False)
    assert context_window_tokens("some-model") == 200_000
    assert context_window_tokens("us.anthropic.claude-opus-4-8[1M]") == 1_000_000
    monkeypatch.setenv("EKG_CONTEXT_TOKENS", "128000")
    assert context_window_tokens("some-model") == 128_000
    assert context_window_tokens("x[1m]") == 1_000_000      # the id's own statement wins
    monkeypatch.setenv("EKG_CONTEXT_TOKENS", "lots")
    assert context_window_tokens("some-model") == 200_000   # unreadable: the standard window
