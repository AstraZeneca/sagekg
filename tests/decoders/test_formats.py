"""The ekg side of the decoders: cache-key strings, subprocess wiring, missing libraries."""

from __future__ import annotations

import pytest

from ekg.decode import DecodeError, DecoderUnavailable, decoder_version_for, formats
from ekg.decode.source import _EXT_FORMAT

# The decode cache key (with the content hash). Changing one re-decodes every file of that
# format, so these strings are pinned here.
_EXPECTED = {
    ".pdf": "pdf_tool@skills",
    ".pptx": "pptx_tool@skills:timeline",
    ".docx": "docx_tool@skills",
    ".xlsx": "spreadsheet_tool@skills", ".xlsm": "spreadsheet_tool@skills",
    ".csv": "spreadsheet_tool@skills",
    ".txt": "lws.text@1", ".md": "lws.text@1", ".markdown": "lws.text@1",
    ".html": "lws.text@1", ".htm": "lws.text@1",
    **{e: "pdf_tool@skills:image" for e in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")},
}


def test_decoder_version_unchanged_for_every_extension():
    got = {ext: decoder_version_for(f"f{ext}") for ext in _EXT_FORMAT if ext != ".json"}
    assert got == _EXPECTED


def test_run_tool_runs_ekg_decoders_in_this_python(monkeypatch):
    import subprocess
    import sys

    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["timeout"] = cmd, kw["timeout"]
        return subprocess.CompletedProcess(cmd, 0, stdout="out", stderr="")

    monkeypatch.setattr(formats, "_installed", lambda m: True)
    monkeypatch.setattr(formats.subprocess, "run", fake_run)
    assert formats._run_tool("pptx", ["to-md", "d.pptx"], timeout=7.0) == "out"
    assert seen == {"cmd": [sys.executable, "-m", "ekg.decoders.pptx", "to-md", "d.pptx"],
                    "timeout": 7.0}


def test_run_tool_failure_keeps_the_tool_failed_prefix(monkeypatch):
    import subprocess

    monkeypatch.setattr(formats, "_installed", lambda m: True)
    monkeypatch.setattr(formats.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 1, stdout="", stderr="Error: 'x.pdf' is not a valid PDF\n"))
    with pytest.raises(DecodeError, match=r"^pdf_tool failed: Error: 'x.pdf' is not a valid PDF$"):
        formats._run_tool("pdf", ["to-md", "x.pdf"])


def test_a_missing_library_raises_decoder_unavailable(monkeypatch):
    monkeypatch.setattr(formats, "_installed", lambda m: False)
    with pytest.raises(DecoderUnavailable, match=r"needs pymupdf4llm.*reinstall sagekg"):
        formats._run_tool("pdf", ["to-md", "x.pdf"])


def test_timeout_kills_the_decode(tmp_path, monkeypatch):
    import subprocess
    import sys

    monkeypatch.setattr(formats, "_installed", lambda m: True)
    real_run = subprocess.run
    monkeypatch.setattr(formats.subprocess, "run", lambda cmd, **kw: real_run(
        [sys.executable, "-c", "import time; time.sleep(30)"], **kw))
    with pytest.raises(subprocess.TimeoutExpired):
        formats._run_tool("pdf", ["to-md", "x.pdf"], timeout=0.5)
