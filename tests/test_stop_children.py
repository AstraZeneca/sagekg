"""A stopped ekg ends the `claude` calls it started, so none keeps spending after it exits."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from ekg import llm


@pytest.fixture(autouse=True)
def _fresh_stop_state(monkeypatch):
    monkeypatch.setattr(llm, "_stopping", threading.Event())
    monkeypatch.setattr(llm, "_children", set())


def _slow_child():
    return [sys.executable, "-c", "import time; time.sleep(60)"]


def test_stop_children_ends_a_running_call_and_blocks_new_ones():
    result = {}

    def call():
        result["proc"] = llm._run_cli(_slow_child(), input="", env=dict(os.environ),
                                      capture_output=True, text=True, timeout=120)

    t = threading.Thread(target=call)
    t.start()
    for _ in range(100):                       # wait until the child is registered
        if llm._children:
            break
        time.sleep(0.05)
    started = time.monotonic()
    assert llm.stop_children(grace=5) == 1
    t.join(timeout=10)
    assert not t.is_alive() and time.monotonic() - started < 10
    assert result["proc"].returncode == -signal.SIGTERM
    with pytest.raises(llm.ClaudeError, match="stopping"):
        llm._run_cli(_slow_child(), input="", env={}, capture_output=True, text=True, timeout=5)


def test_a_retry_is_not_attempted_once_stopping(monkeypatch):
    calls = {"n": 0}

    def fails(cmd, **kw):
        calls["n"] += 1
        llm._stopping.set()
        raise llm.ClaudeError("claude exited 1 (model=m): no message from the CLI")  # transient

    monkeypatch.setattr(llm, "call_claude_once", lambda *a, **k: fails(None))
    with pytest.raises(llm.ClaudeError):
        llm.call_claude("p", tier="GENERATE")
    assert calls["n"] == 1


def test_sigterm_to_ekg_kills_its_claude_and_exits_143(tmp_path):
    """End to end: a fake `claude` on PATH that records its pid and sleeps; ekg is mid-call when
    it receives SIGTERM."""
    pid_file = tmp_path / "claude.pid"
    fake = tmp_path / "bin" / "claude"
    fake.parent.mkdir()
    fake.write_text(f"#!{sys.executable}\nimport os, time\n"
                    f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n")
    fake.chmod(0o755)
    script = textwrap.dedent("""
        from ekg import cli, llm
        cli._stop_on_sigterm()
        llm.call_claude_once("p", tier="CLAIMS", timeout=120)
    """)
    env = {**os.environ, "PATH": f"{fake.parent}{os.pathsep}{os.environ['PATH']}"}
    env.pop("CLAUDE_SETTINGS", None)
    proc = subprocess.Popen([sys.executable, "-c", script], env=env)
    for _ in range(200):
        if pid_file.exists() and pid_file.read_text():
            break
        time.sleep(0.05)
    child = int(pid_file.read_text())
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=20) == 143
    for _ in range(100):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(child, signal.SIGKILL)
        pytest.fail("the claude process outlived ekg")
