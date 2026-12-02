"""The pipeline sequence: one ordered run with decode (`dump`) first.

  · a dump-only pass reads no profile, so it runs on a project that has none bound;
  · `Project.load` does not require a profile; first use of `project.profile` raises if unbound.
"""

from __future__ import annotations

import logging

import pytest

from ekg.decode import artefact
from ekg.cli import _RUN_STAGES, _build_parser, main
from ekg.orchestrate import Project, run_decode, run_ingest

from _fakes import FakeExtractLLM, write_doc

_NOTE = [{"body": "TRIAL-X OS HR 0.58.", "page": 1,
          "entity_refs": [{"surface": "TRIAL-X", "entity_type": "trial"}]}]


@pytest.fixture
def blind_project(tmp_path):
    """A project with no profile bound, as `dump` and `profile` run against."""
    src = tmp_path / "source"
    src.mkdir()
    for i in range(3):
        write_doc(src, f"poster-{i:02d}.md", f"TRIAL-{i} hazard ratio 0.58 body text.")
    return Project(name="t", sources_dir=src, data_dir=tmp_path / "data", profile_name="")


# --- the order itself -----------------------------------------------------------------------


def test_decode_leads_the_sequence_and_ingest_follows_it():
    assert _RUN_STAGES[0] == "decode"
    assert _RUN_STAGES.index("decode") < _RUN_STAGES.index("ingest")
    assert _RUN_STAGES[-1] == "lint"


def test_every_stage_in_the_sequence_is_a_verb_of_its_own():
    """Every stage of the pipeline is also a CLI subcommand."""
    stage = next(a for a in _build_parser()._actions if a.dest == "stage")
    assert set(_RUN_STAGES) <= set(stage.choices)


# --- a dump-only pass reads no profile ------------------------------------------------------


def test_a_dump_only_pass_runs_with_no_profile_bound(blind_project):
    """Decode consults no domain vocabulary, so it runs before any profile exists."""
    report = run_decode(blind_project, workers=1)
    assert report.ok == 3
    assert len(list(artefact.text_dir(blind_project.data_dir).glob("*.md"))) == 3


def test_a_dump_only_pass_runs_with_no_profile_bound_in_parallel(blind_project):
    """The parallel path (`workers>1`, a different compute function from the serial one) also
    runs without a profile."""
    report = run_decode(blind_project, workers=3)
    assert report.ok == 3
    assert len(list(artefact.text_dir(blind_project.data_dir).glob("*.md"))) == 3


def test_a_dump_only_pass_needs_no_extract_llm(blind_project):
    """`run_decode` takes no extract LLM; a full `run_ingest` still requires one."""
    run_decode(blind_project)                                        # no extract_llm= to pass
    with pytest.raises(ValueError, match="extract LLM"):
        run_ingest(blind_project)                                    # a full ingest still needs one


def test_the_pass_is_named_for_what_it_did(project):
    """`runs.command` records the driver that ran: `decode` for a decode-only pass."""
    def command_of(drive):
        drive()
        store = project.open_store()
        try:
            return {r["command"] for r in store._conn.execute("select command from runs")}
        finally:
            store.close()

    write_doc(project.sources_dir, "poster.md", "TRIAL-1 hazard ratio 0.58 body text.")
    assert command_of(lambda: run_decode(project, run_label="d")) == {"decode"}
    assert command_of(lambda: run_ingest(project, extract_llm=FakeExtractLLM(_NOTE),
                                        run_label="i")) == {"decode", "ingest"}


# --- the profile is demanded at first use --------------------------------------------------


def test_load_no_longer_demands_a_profile_but_using_one_still_does(monkeypatch, tmp_path):
    monkeypatch.delenv("EKG_PROJECT_BLIND_PROFILE", raising=False)
    monkeypatch.setenv("EKG_PROJECT_BLIND_DATA", str(tmp_path))
    monkeypatch.setenv("EKG_PROJECT_BLIND_SOURCES", str(tmp_path))
    proj = Project.load("blind")                     # resolving is not the same act as reading
    assert proj.profile_bound is False
    with pytest.raises(ValueError, match="EKG_PROJECT_BLIND_PROFILE"):
        _ = proj.profile


def test_the_unbound_message_names_the_stage_that_produces_one(monkeypatch, tmp_path):
    """An operator who hits this needs the next command, not just the missing variable."""
    monkeypatch.delenv("EKG_PROJECT_BLIND_PROFILE", raising=False)
    monkeypatch.setenv("EKG_PROJECT_BLIND_DATA", str(tmp_path))
    with pytest.raises(ValueError, match="--through profile"):
        _ = Project.load("blind").profile


def test_a_bound_profile_is_unaffected(monkeypatch, tmp_path):
    monkeypatch.setenv("EKG_PROJECT_BOUNDY_PROFILE", "pharma")
    monkeypatch.setenv("EKG_PROJECT_BOUNDY_DATA", str(tmp_path))
    proj = Project.load("boundy")
    assert proj.profile_bound is True and proj.profile.name == "pharma"


# --- the CLI surface ------------------------------------------------------------------------


def _run_env(monkeypatch, blind_project):
    monkeypatch.setenv("EKG_PROJECT_T_SOURCES", str(blind_project.sources_dir))
    monkeypatch.setenv("EKG_PROJECT_T_DATA", str(blind_project.data_dir))
    monkeypatch.delenv("EKG_PROJECT_T_PROFILE", raising=False)


def test_run_through_decode_is_the_whole_of_the_decode_pass(monkeypatch, blind_project, capsys):
    """`run --through decode` decodes and writes text with no extra flag and no profile."""
    _run_env(monkeypatch, blind_project)
    assert main(["run", "--project", "t", "--through", "decode"]) == 0
    out = capsys.readouterr().out
    assert "[1/1] decode" in out and "decoded 3" in out
    assert "profile" not in out.split("decode (")[0], "the banner must not demand a profile"
    assert len(list(artefact.text_dir(blind_project.data_dir).glob("*.md"))) == 3


def test_an_unprofiled_project_stops_at_the_profile_stage_not_at_the_banner(
        monkeypatch, blind_project, capsys):
    """Without a bound profile the run decodes, then stops at `profile`, which will not start a
    measurement that needs a expert gate to finish."""
    _run_env(monkeypatch, blind_project)
    with pytest.raises(SystemExit, match="--through profile"):
        main(["run", "--project", "t", "--through", "ingest"])
    out = capsys.readouterr().out
    assert "[1/3] decode" in out and "[2/3] profile" in out
    assert "[3/3] ingest" not in out


# --- the narrative --------------------------------------------------------------------------


def test_verbose_is_one_flag_for_the_whole_run(monkeypatch, blind_project, caplog):
    """`--verbose` turns on INFO-level narration for every stage of the run through `logging`."""
    _run_env(monkeypatch, blind_project)
    with caplog.at_level("DEBUG", logger="ekg.orchestrate.drivers"):
        main(["run", "--project", "t", "--through", "decode", "--verbose", "--debug"])
    said = [r.getMessage() for r in caplog.records]
    assert any("3 document(s) under" in m for m in said), said
    assert any("3/3 documents" in m for m in said), said
    assert sum(m.endswith(".md") for m in said) == 3        # with --debug, one line per document


def test_without_verbose_the_stage_says_nothing(monkeypatch, blind_project, caplog):
    _run_env(monkeypatch, blind_project)
    with caplog.at_level("INFO", logger="ekg.orchestrate.drivers"):
        main(["run", "--project", "t", "--through", "decode"])
    # Without the flag the root logger level is untouched. `caplog` sets its own handler, so
    # this checks that `logging.basicConfig` is not called on this path.
    assert logging.getLogger().level in (logging.WARNING, logging.NOTSET)


# --- the `profile` stage ---------------------------------------------------------------------


def test_profile_sits_between_dump_and_ingest():
    assert _RUN_STAGES[:3] == ("decode", "profile", "ingest")


def test_a_bound_profile_makes_the_stage_a_no_op(monkeypatch, blind_project, capsys):
    """A project with a bound profile skips the `profile` stage."""
    _run_env(monkeypatch, blind_project)
    monkeypatch.setenv("EKG_PROJECT_T_PROFILE", "pharma")
    assert main(["run", "--project", "t", "--through", "profile"]) == 0
    assert "already bound — nothing to measure" in capsys.readouterr().out


def test_an_earlier_emission_is_bound_for_this_run(monkeypatch, blind_project, capsys):
    """A profile emitted to `<data_dir>/profile/` by an earlier run is bound automatically."""
    from ekg.profiles import get_profile

    emitted = blind_project.data_dir / "profile"
    emitted.mkdir(parents=True)
    p = get_profile("pharma")
    (emitted / f"{p.name}@{p.version}.json").write_text(p.model_dump_json())
    _run_env(monkeypatch, blind_project)
    assert main(["run", "--project", "t", "--through", "profile"]) == 0
    assert f"{p.name}@{p.version} bound from" in capsys.readouterr().out


def test_two_emissions_are_an_error_rather_than_a_guess(monkeypatch, blind_project):
    from ekg.profiles import get_profile

    emitted = blind_project.data_dir / "profile"
    emitted.mkdir(parents=True)
    p = get_profile("pharma")
    for v in ("a1-1111", "a1-2222"):
        (emitted / f"{p.name}@{v}.json").write_text(p.model_dump_json())
    _run_env(monkeypatch, blind_project)
    with pytest.raises(SystemExit, match="cannot tell which one"):
        main(["run", "--project", "t", "--through", "profile"])


def test_apply_reviews_that_nothing_would_read_is_an_error(monkeypatch, blind_project, tmp_path):
    """`--apply-reviews` fails when no sub-stage would read it, here because a profile is
    already bound."""
    _run_env(monkeypatch, blind_project)
    monkeypatch.setenv("EKG_PROJECT_T_PROFILE", "pharma")
    answers = tmp_path / "answers.json"
    answers.write_text("{}")
    with pytest.raises(SystemExit, match="nothing would read it"):
        main(["run", "--project", "t", "--through", "profile", "--apply-reviews", str(answers)])


def test_apply_reviews_before_anything_was_measured_is_an_error(monkeypatch, blind_project,
                                                                tmp_path):
    _run_env(monkeypatch, blind_project)
    answers = tmp_path / "answers.json"
    answers.write_text("{}")
    with pytest.raises(SystemExit, match="no questions for that file to answer"):
        main(["run", "--project", "t", "--through", "profile", "--apply-reviews", str(answers)])


def _flags_read_by(fn, _seen=None) -> set[str]:
    """Return every `args.X` a handler reads, including the `ekg.cli` helpers it passes `args` to.

    Derived from the source with `ast`, so it follows flag renames without a hand-kept list.
    """
    import ast
    import inspect
    import textwrap

    from ekg import cli

    _seen = _seen or set()
    if fn.__name__ in _seen:
        return set()
    _seen.add(fn.__name__)
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    read = {n.attr for n in ast.walk(tree)
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
            and n.value.id == "args"}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        if not any(isinstance(a, ast.Name) and a.id == "args" for a in node.args):
            continue
        helper = getattr(cli, node.func.id, None)
        if inspect.isfunction(helper):
            read |= _flags_read_by(helper, _seen)
    return read


@pytest.mark.parametrize("already, handler", [
    ((),                                          "_cmd_profile_measure"),
    (("measurables",),                            "_cmd_profile_decide"),
    (("measurables", "rulings"),                  "_cmd_profile_assemble"),
    (("measurables", "rulings", "handoff"),       "_cmd_profile_emit"),
])
def test_the_chain_hands_each_sub_stage_the_flags_it_reads(
        monkeypatch, blind_project, already, handler):
    """Each profile sub-stage receives a Namespace with every flag it reads.

    One case per sub-stage; earlier artefacts are materialized so the chain resumes onto it.
    """
    from ekg import cli

    seen = {}
    for name in ("_cmd_profile_measure", "_cmd_profile_decide", "_cmd_profile_assemble",
                 "_cmd_profile_emit"):
        needs = _flags_read_by(getattr(cli, name))
        monkeypatch.setattr(cli, name, lambda a, _n=name, _needs=needs: (
            seen.setdefault(_n, [missing for missing in sorted(_needs)
                                 if not hasattr(a, missing)])))

    run_dir = blind_project.data_dir / "profile"       # one directory for the whole stage
    run_dir.mkdir(parents=True)
    for stem in already:
        (run_dir / f"{stem}.json").write_text("{}")
    _run_env(monkeypatch, blind_project)

    main(["run", "--project", "t", "--through", "profile"])
    assert handler in seen, f"the chain did not reach {handler} with {already} materialized"
    assert seen[handler] == [], f"{handler} reads flags the chain never passed: {seen[handler]}"


@pytest.mark.parametrize("argv, spelling", [
    (["run", "--project", "t", "--through", "profile"], "sagekg run --project t --through profile"),
    (["profile", "--project", "t"],                     "sagekg profile --project t"),
])
def test_both_spellings_drive_the_same_stage(monkeypatch, blind_project, argv, spelling):
    """`sagekg profile` and `run --through profile` reach the chain with every flag it reads; the
    gate message echoes the spelling the operator typed."""
    from ekg import cli

    seen = {}

    def capture(args, name, data_dir):
        seen["missing"] = [f for f in sorted(_flags_read_by(cli._profile_chain))
                           if not hasattr(args, f)]
        seen["how"] = cli._profile_spelling(args, name)
        return None                                     # as if it had stopped at the expert gate

    monkeypatch.setattr(cli, "_profile_chain", capture)
    _run_env(monkeypatch, blind_project)
    assert main(argv) == 0
    assert seen["missing"] == [], f"the stage never got: {seen['missing']}"
    assert seen["how"] == spelling


def test_the_profile_verb_is_a_no_op_when_one_is_bound(monkeypatch, blind_project, capsys):
    _run_env(monkeypatch, blind_project)
    monkeypatch.setenv("EKG_PROJECT_T_PROFILE", "pharma")
    assert main(["profile", "--project", "t"]) == 0
    assert "already bound — nothing to measure" in capsys.readouterr().out


def test_the_stage_binds_in_process_so_the_next_stage_needs_no_env_var(blind_project):
    """`Project.bind` makes a just-emitted profile available to later stages in the same run."""
    from ekg.profiles import get_profile

    p = get_profile("pharma")
    path = blind_project.data_dir / "p.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(p.model_dump_json())
    assert blind_project.profile_bound is False
    bound = blind_project.bind(path)
    assert bound.name == p.name and blind_project.profile_bound is True
    assert blind_project.profile.name == p.name          # and it is what every later stage reads
