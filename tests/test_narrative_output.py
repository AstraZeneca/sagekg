"""Where a stage's narrative goes, and where its result goes.

  · stdout carries the result, one coverage line per stage, and always prints;
  · the INFO narrative goes to `--log-file`, and `--verbose` also mirrors it to the terminal.

See `cli._configure_narrative`.
"""

from __future__ import annotations

import logging

import pytest

from ekg.cli import _build_parser, _configure_narrative, _narrative_on, main
from ekg.orchestrate import Project

from _fakes import write_doc


@pytest.fixture
def blind_project(monkeypatch, tmp_path):
    """A project with no profile bound, wired into the env so `main` can resolve it."""
    src = tmp_path / "source"
    src.mkdir()
    write_doc(src, "poster.md", "TRIAL-1 hazard ratio 0.58 body text.")
    monkeypatch.setenv("EKG_PROJECT_T_SOURCES", str(src))
    monkeypatch.setenv("EKG_PROJECT_T_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("EKG_PROJECT_T_PROFILE", raising=False)
    return Project(name="t", sources_dir=src, data_dir=tmp_path / "data", profile_name="")


@pytest.fixture(autouse=True)
def _no_handlers_left_behind():
    """`_configure_narrative` owns the `ekg` logger; leave it as it was found."""
    log = logging.getLogger("ekg")
    before, level = list(log.handlers), log.level
    yield
    for h in list(log.handlers):
        log.removeHandler(h)
    for h in before:
        log.addHandler(h)
    log.setLevel(level)


def test_every_subcommand_can_be_told_where_to_write_its_narrative():
    """Every subcommand accepts `--log-file`."""
    stage = next(a for a in _build_parser()._actions if a.dest == "stage")
    for name, p in stage.choices.items():
        assert any(a.dest == "log_file" for a in p._actions), f"{name} cannot be told where to log"


def test_the_narrative_is_recorded_without_being_watched(blind_project, tmp_path, capsys):
    """Without `--verbose`, the narrative is written to the log file and not to the terminal."""
    log_file = tmp_path / "run_dump.log"
    assert main(["decode", "--project", "t", "--log-file", str(log_file), "--debug"]) == 0

    captured = capsys.readouterr()
    out, err = captured.out, captured.err
    assert "decoded 1" in out                         # the result always prints
    body = log_file.read_text(encoding="utf-8")
    assert "poster.md" in body, "the narrative is not in the file it was told to write"
    assert "poster.md" not in out and "poster.md" not in err


def test_verbose_still_puts_it_on_the_terminal(blind_project, caplog):
    """`--verbose` mirrors the narrative to the terminal."""
    with caplog.at_level(logging.DEBUG, logger="ekg"):
        assert main(["decode", "--project", "t", "--verbose", "--debug"]) == 0
    assert any("poster.md" in r.getMessage() for r in caplog.records)
    assert any(h for h in logging.getLogger("ekg").handlers
               if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler))


def test_a_warning_follows_the_narrative_into_the_file(tmp_path):
    """Warnings from `ekg` loggers are written to the log file."""
    log_file = tmp_path / "run.log"
    _configure_narrative(_build_parser().parse_args(
        ["decode", "--project", "t", "--log-file", str(log_file)]))
    logging.getLogger("ekg.adapt.stages.stage1").warning("P8: call failed (timed out)")

    assert "WARNING P8: call failed (timed out)" in log_file.read_text(encoding="utf-8")


def test_it_is_this_engines_narrative_and_not_a_dependencys(tmp_path):
    """Handlers sit on the `ekg` logger, so the file does not fill up with `httpx` at INFO."""
    log_file = tmp_path / "run.log"
    _configure_narrative(_build_parser().parse_args(
        ["decode", "--project", "t", "--log-file", str(log_file)]))
    logging.getLogger("httpx").info("GET /v1/messages 200")
    logging.getLogger("ekg.orchestrate.drivers").info("decoded poster.md")

    body = log_file.read_text(encoding="utf-8")
    assert "decoded poster.md" in body and "httpx" not in body and "/v1/messages" not in body


def test_configuring_twice_does_not_log_twice(tmp_path):
    """Configuring twice in one process adds no duplicate handler, so each line logs once."""
    log_file = tmp_path / "run.log"
    args = _build_parser().parse_args(["decode", "--project", "t", "--log-file", str(log_file)])
    _configure_narrative(args)
    _configure_narrative(args)
    logging.getLogger("ekg.x").info("said once")

    assert log_file.read_text(encoding="utf-8").count("said once") == 1


def test_a_line_bound_for_the_file_is_still_worth_building():
    """`_narrative_on` is true with `--log-file` or `--verbose`; stages skip building the
    narrative when it is false."""
    p = _build_parser()
    assert _narrative_on(p.parse_args(["decode", "--project", "t", "--log-file", "/tmp/x.log"]))
    assert _narrative_on(p.parse_args(["decode", "--project", "t", "--verbose"]))
    assert not _narrative_on(p.parse_args(["decode", "--project", "t"]))


def test_every_subcommand_takes_verbose_and_debug():
    """One learnable grammar: every command can show its log on the terminal and log every item."""
    stage = next(a for a in _build_parser()._actions if a.dest == "stage")
    for name, p in stage.choices.items():
        dests = {a.dest for a in p._actions}
        assert {"verbose", "debug"} <= dests, f"{name} lacks --verbose or --debug"


def test_debug_sets_the_narrative_to_debug(tmp_path):
    import logging
    from argparse import Namespace
    from ekg.cli import _configure_narrative
    _configure_narrative(Namespace(log_file=str(tmp_path / "x.log"), verbose=False, debug=True))
    assert logging.getLogger("ekg").level == logging.DEBUG
    _configure_narrative(Namespace(log_file=None, verbose=False, debug=False))
    assert logging.getLogger("ekg").level == logging.INFO


def test_a_warning_quoting_an_error_is_one_line():
    from ekg.core.progress import one_line
    assert one_line("API Error: declined.\n\nDetails: [x]\nLearn more: https://e") == \
        "API Error: declined. Details: [x] Learn more: https://e"
    assert len(one_line("x" * 500)) == 200
