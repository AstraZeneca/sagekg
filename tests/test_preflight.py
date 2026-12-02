"""The preflight check: what a run needs is checked before any stage starts, every problem is
reported at once, and only the needs of the requested stages are checked."""

from __future__ import annotations

import json

import pytest

from ekg.orchestrate import Project
from ekg.orchestrate import preflight as pf
from ekg.orchestrate.preflight import preflight as real_preflight


@pytest.fixture
def pings(monkeypatch):
    calls = []
    monkeypatch.setattr(pf, "ping_model", lambda model, tier: calls.append((model, tier)))
    monkeypatch.setattr(pf.shutil, "which", lambda name: f"/usr/bin/{name}")
    return calls


def _project(tmp_path, profile="pharma", files=("a.md",)):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    for f in files:
        (src / f).write_text("x")
    return Project(name="t", sources_dir=src, data_dir=tmp_path / "data", profile_name=profile or "")


def _profile_file(tmp_path, resolvers):
    p = tmp_path / "mine.json"
    p.write_text(json.dumps({"name": "mine", "version": "1", "entity_types": ["instrument"],
                             "resolvers": resolvers}))
    return str(p)


def _levels(findings):
    return {(f.level, f.check) for f in findings}


def test_decode_alone_needs_no_profile_and_no_model(tmp_path, pings):
    proj = _project(tmp_path, profile=None)
    out = real_preflight(proj, ["decode"])
    assert not any(f.level == "error" for f in out) and pings == []


def test_a_missing_corpus_is_an_error_and_an_empty_one_a_warning(tmp_path, pings):
    proj = Project(name="t", sources_dir=tmp_path / "nope", data_dir=tmp_path / "d", profile_name="pharma")
    assert ("error", "corpus") in _levels(real_preflight(proj, ["decode"]))
    empty = _project(tmp_path, files=())
    assert ("warning", "corpus") in _levels(real_preflight(empty, ["decode"]))


def test_stages_that_read_the_profile_need_one_bound(tmp_path, pings):
    out = real_preflight(_project(tmp_path, profile=None), ["decode", "ingest"])
    assert ("error", "profile") in _levels(out)


def test_measuring_a_profile_needs_its_model_but_no_profile(tmp_path, pings):
    out = real_preflight(_project(tmp_path, profile=None), ["decode", "profile"])
    assert not any(f.level == "error" for f in out)
    assert [t for _m, t in pings] == ["PROFILE"]


def test_each_distinct_model_is_called_once(tmp_path, pings, monkeypatch):
    for name in ("EKG_MODEL_HARMONIZE", "EKG_MODEL_GENERATE"):
        monkeypatch.setenv(name, "m-opus")
    monkeypatch.setenv("EKG_MODEL_CLAIMS", "m-sonnet")
    real_preflight(_project(tmp_path), ["harmonize", "claims", "generate"])
    assert sorted(m for m, _t in pings) == ["m-opus", "m-sonnet"]


def test_a_model_that_does_not_answer_is_named(tmp_path, monkeypatch):
    monkeypatch.setattr(pf.shutil, "which", lambda name: f"/usr/bin/{name}")
    def boom(model, tier):
        raise RuntimeError("claude exited 1: model not found")
    monkeypatch.setattr(pf, "ping_model", boom)
    monkeypatch.setenv("EKG_MODEL_GENERATE", "bad-opus")
    out = real_preflight(_project(tmp_path), ["generate"])
    assert any(f.level == "error" and "bad-opus" in f.message and "model not found" in f.message
               for f in out)


def test_no_claude_cli_is_an_error_for_any_model_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(pf.shutil, "which", lambda name: None)
    monkeypatch.setattr(pf, "ping_model", lambda m, t: None)
    assert ("error", "claude CLI") in _levels(real_preflight(_project(tmp_path), ["generate"]))


def test_vocabularies_are_checked_for_resolve(tmp_path, pings, monkeypatch):
    vocab = tmp_path / "vocab"
    vocab.mkdir()
    monkeypatch.setenv("EKG_VOCAB_DIR", str(vocab))
    prof = _profile_file(tmp_path, [{"entity_type": "instrument", "vocabulary": "instruments.csv"}])
    out = real_preflight(_project(tmp_path, profile=prof), ["resolve"])
    assert any(f.level == "error" and "instruments.csv is not in" in f.message for f in out)
    out = real_preflight(_project(tmp_path, profile=prof), ["resolve"], allow_missing_vocab=True)
    assert ("warning", "vocabularies") in _levels(out)
    (vocab / "instruments.csv").write_text("code,name\nI1,thing\n")
    out = real_preflight(_project(tmp_path, profile=prof), ["resolve"])
    assert any(f.level == "error" and "does not look like csv" in f.message for f in out)
    (vocab / "instruments.csv").write_text("id,label,synonyms\nI1,thing,\n")
    out = real_preflight(_project(tmp_path, profile=prof), ["resolve"])
    assert ("ok", "vocabularies") in _levels(out) and not any(f.level == "error" for f in out)


def test_vocabularies_without_EKG_VOCAB_DIR_are_an_error(tmp_path, pings, monkeypatch):
    monkeypatch.delenv("EKG_VOCAB_DIR", raising=False)
    out = real_preflight(_project(tmp_path), ["resolve"])  # pharma binds mondo, HGNC, chembl, ror
    assert any(f.level == "error" and "EKG_VOCAB_DIR is not set" in f.message for f in out)


def test_a_profile_without_vocabularies_needs_no_folder(tmp_path, pings, monkeypatch):
    monkeypatch.delenv("EKG_VOCAB_DIR", raising=False)
    prof = _profile_file(tmp_path, [{"entity_type": "", "vocabulary": "", "strategy": ""}])
    out = real_preflight(_project(tmp_path, profile=prof), ["resolve"])
    assert ("ok", "vocabularies") in _levels(out) and not any(f.level == "error" for f in out)


def test_missing_tesseract_warns_only_when_the_corpus_needs_ocr(tmp_path, monkeypatch):
    monkeypatch.setattr(pf.shutil, "which", lambda name: None if name == "tesseract" else "/x")
    pdfs = _project(tmp_path, files=("scan.pdf",))
    assert ("warning", "ocr") in _levels(real_preflight(pdfs, ["decode"]))
    assert ("warning", "ocr") not in _levels(real_preflight(pdfs, ["decode"], ocr=False))


def test_the_cli_stops_before_any_stage_when_the_check_fails(tmp_path, monkeypatch, capsys):
    from ekg.cli import main

    monkeypatch.setattr(pf, "preflight", real_preflight)
    monkeypatch.setattr(pf.shutil, "which", lambda name: None)
    monkeypatch.setenv("EKG_PROJECT_T_SOURCES", str(tmp_path / "missing"))
    monkeypatch.setenv("EKG_PROJECT_T_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("EKG_PROJECT_T_PROFILE", "pharma")
    assert main(["run", "--project", "t", "--through", "ingest"]) == 4  # EXIT_CONFIG
    assert "preflight: the run cannot start" in capsys.readouterr().err
    assert not (tmp_path / "data" / "store.sqlite").exists()


def test_ekg_check_lists_every_item_and_fails_on_an_error(tmp_path, monkeypatch, capsys, pings):
    from ekg.cli import main

    monkeypatch.setattr(pf, "preflight", real_preflight)
    monkeypatch.setenv("EKG_PROJECT_T_SOURCES", str(tmp_path / "missing"))
    monkeypatch.setenv("EKG_PROJECT_T_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("EKG_PROJECT_T_PROFILE", "pharma")
    assert main(["check", "--project", "t", "--through", "decode"]) == 1
    out = capsys.readouterr().out
    assert "✗ corpus" in out and "✓ data folder" in out and "1 problem" in out


def test_a_stage_whose_model_id_is_unset_fails_the_check(monkeypatch, project):
    from ekg.orchestrate import preflight as pf

    monkeypatch.delenv("EKG_MODEL_CLAIMS", raising=False)
    monkeypatch.setattr(pf.shutil, "which", lambda name: "/usr/bin/claude")
    found = pf._model_findings(["CLAIMS"], models=False)
    assert any(f.level == "error" and "EKG_MODEL_CLAIMS" in f.message for f in found)
