"""LLM/token accounting: the thread-local usage accumulator, the store's
`llm_usage`/`runs` tables, and the append-across-passes continuity invariant."""

from __future__ import annotations

import json

import pytest

from ekg.llm import UsageTotals, collect_usage, reset_usage


# ------------------------------------------------------------------ accumulator
def test_collect_usage_sums_calls_across_a_unit(monkeypatch):
    """Two LLM calls in one unit's work sum into one UsageTotals; cache tokens are
    kept separate from raw input (they price differently downstream)."""
    from ekg import llm

    def fake_run(cmd, input=None, env=None, capture_output=None, text=None, timeout=None):
        class P:
            returncode = 0
            stderr = ""
            stdout = json.dumps({
                "result": "ok", "is_error": False, "duration_api_ms": 1200,
                "usage": {"input_tokens": 100, "output_tokens": 40,
                          "cache_read_input_tokens": 10, "cache_creation_input_tokens": 2000},
            })
        return P()

    monkeypatch.setattr(llm, "_run_cli", fake_run)
    reset_usage()
    llm.call_claude("p1", tier="EXTRACT")
    llm.call_claude("p2", tier="EXTRACT")
    t = collect_usage()
    assert t.n_calls == 2
    assert t.input_tokens == 200 and t.output_tokens == 80
    assert t.cache_read_tokens == 20 and t.cache_creation_tokens == 4000
    assert t.duration_api_ms == 2400


def test_reset_usage_isolates_units(monkeypatch):
    from ekg import llm

    def fake_run(cmd, input=None, env=None, capture_output=None, text=None, timeout=None):
        class P:
            returncode = 0
            stderr = ""
            stdout = json.dumps({"result": "x", "usage": {"input_tokens": 5, "output_tokens": 1}})
        return P()

    monkeypatch.setattr(llm, "_run_cli", fake_run)
    reset_usage(); llm.call_claude("a", tier="CLASSIFY")
    reset_usage()  # second unit starts clean
    llm.call_claude("b", tier="CLASSIFY")
    assert collect_usage().n_calls == 1


def test_is_error_result_raises_even_on_exit_zero(monkeypatch):
    """`is_error:true` (CLI exits 0 but the generation failed) must surface as
    ClaudeError so the retry/quarantine path treats it like any LLM failure."""
    from ekg import llm

    def fake_run(cmd, input=None, env=None, capture_output=None, text=None, timeout=None):
        class P:
            returncode = 0
            stderr = ""
            stdout = json.dumps({"result": "", "is_error": True, "api_error_status": "overloaded"})
        return P()

    monkeypatch.setattr(llm, "_run_cli", fake_run)
    import pytest
    with pytest.raises(llm.ClaudeError):
        llm.call_claude("p", tier="EXTRACT")


def test_non_json_stdout_is_a_failed_call(monkeypatch):
    """Non-JSON CLI output is a failed call, never text, and records no usage."""
    from ekg import llm

    def fake_run(cmd, input=None, env=None, capture_output=None, text=None, timeout=None):
        class P:
            returncode = 0
            stderr = ""
            stdout = "plain text answer"
        return P()

    monkeypatch.setattr(llm, "_run_cli", fake_run)
    reset_usage()
    with pytest.raises(llm.ClaudeError, match="not one JSON result"):
        llm.call_claude_once("p", tier="EXTRACT")
    assert collect_usage().n_calls == 0  # nothing recorded


# ------------------------------------------------------------------- store rows
def test_record_and_rollup(store):
    store.begin_run("2026-initial", command="ingest")
    store.record_llm_usage("2026-initial", "extract", "doc", "d_1",
                           UsageTotals(input_tokens=100, output_tokens=50,
                                       cache_creation_tokens=2000, n_calls=1,
                                       duration_api_ms=1500, models={"sonnet"}))
    store.record_llm_usage("2026-initial", "extract", "doc", "d_2",
                           UsageTotals(input_tokens=200, output_tokens=60, n_calls=1,
                                       models={"sonnet"}))
    store.finish_run("2026-initial")
    roll = store.llm_usage_rollup(run_label="2026-initial")
    assert len(roll) == 1 and roll[0]["stage"] == "extract"
    assert roll[0]["units"] == 2 and roll[0]["input_tokens"] == 300


def test_zero_call_units_record_nothing(store):
    """A deterministic double / cache-only unit (n_calls==0) creates no row."""
    store.begin_run("r")
    store.record_llm_usage("r", "classify", "doc", "d_1", UsageTotals(n_calls=0))
    assert store.llm_usage_rollup() == []


def test_reintegration_appends_not_overwrites(store):
    """Re-work on the same unit in a new pass appends a row keyed by run_label, so each
    pass's cost and the cumulative cost are both recoverable."""
    page = ("generate", "page", "page_e1")
    store.begin_run("2026-initial")
    store.record_llm_usage("2026-initial", *page,
                           UsageTotals(input_tokens=5000, output_tokens=800, n_calls=1,
                                       models={"opus"}))
    # 2025 arrives; e1 gains evidence -> its page is regenerated under a new pass.
    store.begin_run("2025-backfill")
    store.record_llm_usage("2025-backfill", *page,
                           UsageTotals(input_tokens=6000, output_tokens=900, n_calls=1,
                                       models={"opus"}))
    rows = store._conn.execute(
        "SELECT run_label, input_tokens FROM llm_usage WHERE unit_id='page_e1' "
        "ORDER BY run_label").fetchall()
    assert [r["run_label"] for r in rows] == ["2025-backfill", "2026-initial"]  # BOTH kept
    # current-pass cost vs cumulative cost are both recoverable
    assert store.llm_usage_rollup(run_label="2025-backfill")[0]["input_tokens"] == 6000
    assert store.llm_usage_rollup()[0]["input_tokens"] == 11000  # all passes summed


def test_same_pass_rerun_upserts(store):
    """Within one pass, re-recording a unit overwrites, so a resumed pass does not
    double-count a redone unit."""
    store.begin_run("p1")
    store.record_llm_usage("p1", "extract", "doc", "d_1",
                           UsageTotals(input_tokens=100, n_calls=1))
    store.record_llm_usage("p1", "extract", "doc", "d_1",  # same key, redone
                           UsageTotals(input_tokens=120, n_calls=1))
    roll = store.llm_usage_rollup(run_label="p1")
    assert roll[0]["units"] == 1 and roll[0]["input_tokens"] == 120


def test_llm_usage_excluded_from_jsonl_dump(store):
    """LLM usage telemetry is excluded from the JSONL dump, like the journal."""
    import io
    store.begin_run("p1")
    store.record_llm_usage("p1", "extract", "doc", "d_1",
                           UsageTotals(input_tokens=100, n_calls=1))
    buf = io.StringIO()
    store.dump(buf)
    assert "llm_usage" not in buf.getvalue() and "run_label" not in buf.getvalue()


# --- the profile a pass ran under ---------------------------------------------------
# Each pass stamps the identity (name, version, content digest, binding) of the profile it
# bound. The stamp is a pointer only; the full profile JSON is kept elsewhere.


def test_a_pass_stamps_the_profile_it_bound(store, project):
    from ekg.core import profile_digest
    from ekg.orchestrate.drivers import _begin_pass

    _begin_pass(store, project, "p1", "ingest")
    stamps = store.list_profile_stamps()
    assert len(stamps) == 1
    s = stamps[0]
    assert (s.run_label, s.name, s.version) == ("p1", "pharma", "seed-7")
    assert s.content_digest == profile_digest(project.profile)
    assert s.bound_from == "pharma"          # the binding as typed, not a resolved path
    # the pass row itself is still opened; the stamp is additive to `begin_run`
    assert store._conn.execute("SELECT COUNT(*) c FROM runs").fetchone()["c"] == 1


def test_a_resume_under_the_same_label_re_stamps_the_same_row(store, project):
    """Idempotent on the whole identity, so a resumed pass does not grow a row per restart."""
    from ekg.orchestrate.drivers import _begin_pass

    _begin_pass(store, project, "p1", "ingest")
    _begin_pass(store, project, "p1", "ingest")
    assert len(store.list_profile_stamps(run_label="p1")) == 1


def test_an_edited_profile_at_the_same_version_gets_its_own_row(store, project):
    """A profile edited without a version bump has a new `content_digest` and gets its own
    row, so one pass label can show two different profiles."""
    edited = project.profile.model_copy(update={"entity_types": ("trial",)})
    store.stamp_profile("p1", name=project.profile.name, version=project.profile.version,
                        content_digest="deadbeefdeadbeef", bound_from="pharma")
    store.stamp_profile("p1", name=edited.name, version=edited.version,
                        content_digest="0000111122223333", bound_from="pharma")
    digests = {s.content_digest for s in store.list_profile_stamps(run_label="p1")}
    assert digests == {"deadbeefdeadbeef", "0000111122223333"}


def test_the_history_spans_passes_so_an_extension_is_visible(store, project):
    """Stamps are an append-only history: a store ingested under v1 and extended under v2
    lists both."""
    store.stamp_profile("ingest-1", name="clinical_research", version="a1-aaa",
                        content_digest="aaaa000000000000", bound_from="/runs/1/p.json")
    store.stamp_profile("ingest-2", name="clinical_research", version="a1-bbb",
                        content_digest="bbbb000000000000", bound_from="/runs/2/p.json")
    assert [(s.run_label, s.version) for s in store.list_profile_stamps()] == [
        ("ingest-1", "a1-aaa"), ("ingest-2", "a1-bbb")]


def test_the_stamp_is_excluded_from_the_jsonl_dump(store, project):
    """Profile stamps are excluded from the JSONL dump, like `journal` and `llm_usage`."""
    import io
    from ekg.orchestrate.drivers import _begin_pass

    _begin_pass(store, project, "p1", "ingest")
    buf = io.StringIO()
    store.dump(buf)
    assert "profile_stamp" not in buf.getvalue() and "seed-7" not in buf.getvalue()


def test_an_unbindable_profile_does_not_break_the_pass(store, tmp_path):
    """A profile binding that cannot resolve still opens the pass, with no stamp."""
    from ekg.orchestrate.drivers import _begin_pass
    from ekg.orchestrate.project import Project

    broken = Project(name="t", sources_dir=tmp_path, data_dir=tmp_path,
                     profile_name="_no_such_profile_.json")
    _begin_pass(store, broken, "p1", "ingest")
    assert store.list_profile_stamps() == []
    assert store._conn.execute("SELECT COUNT(*) c FROM runs").fetchone()["c"] == 1


def test_the_digest_moves_on_any_field_and_not_only_on_the_covered_ones(oncology):
    """`profile_digest` changes when any field changes, including fields `version` does not
    cover."""
    from ekg.core import profile_digest

    base = profile_digest(oncology)
    assert base == profile_digest(oncology.model_copy())            # values, not identity
    # use a version that can never equal the shipped one, so the test survives version bumps
    assert base != profile_digest(oncology.model_copy(update={"version": "not-the-shelf-version"}))
    assert base != profile_digest(
        oncology.model_copy(update={"extract_prompt_generic": "READ IT DIFFERENTLY"}))
