"""Document metadata: the columns a profile names, copied from a one-record table into the
document's row by ingest, filled for older builds by lint, kept and cleared by one rule."""

from __future__ import annotations

import json
import logging

import pytest

from _fakes import FakeExtractLLM, FakeGenreLLM, decode_and_ingest, write_doc
from ekg.core import DocFormat, DomainProfile, Source
from ekg.core.profile import profile_digest
from ekg.decode.source import _stable_doc_id
from ekg.metadata import (MISSING_COLUMN, NOT_ONE_RECORD, OK, UNREADABLE, read_fields,
                          stale_documents, stamp)
from ekg.orchestrate import Project

FIELDS = (("sender", "SENDER"), ("subject", "MailSubject"))
_NOTE = [{"body": "An alert about TRIAL-1.", "entity_refs": [{"surface": "TRIAL-1", "entity_type": "trial"}]}]


def _table(*rows, header=("SENDER", "MAILTYPE", "MAILSUBJECT")):
    lines = ["<!-- xlsx-sheet: a -->", "", "## a", "", "| " + " | ".join(header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ reading a decoded table

def test_one_record_gives_the_fields_in_the_profiles_order():
    meta, status = read_fields(_table(("FDA", "Recall", "Lot \\| 12")), FIELDS)
    assert status == OK and list(meta.items()) == [("sender", "FDA"), ("subject", "Lot | 12")]


@pytest.mark.parametrize("text, status", [
    (_table(("a", "b", "c"), ("d", "e", "f")), NOT_ONE_RECORD),        # two records
    (_table(), NOT_ONE_RECORD),                                         # no record
    (_table(("a", "b", "c")) + _table(("d", "e", "f")), NOT_ONE_RECORD),  # two sheets
    (_table(("a", "b"), header=("SENDER", "SENDER.1")), NOT_ONE_RECORD),  # a renamed duplicate
    (_table(("a", "b", "c"), header=("FROM", "TYPE", "MAILSUBJECT")), MISSING_COLUMN),
    ("plain prose, no table", NOT_ONE_RECORD),
])
def test_a_document_that_is_not_one_record_gets_a_status_and_no_fields(text, status):
    assert read_fields(text, FIELDS) == (None, status)


# ------------------------------------------------------------------ the profile field

def _profile(**kw):
    return DomainProfile(name="p", version="1", entity_types=("trial",), **kw)


def test_absent_and_empty_are_distinct_and_leave_the_digest_alone():
    absent, empty = _profile(), _profile(source_metadata_fields={})
    mapped = _profile(source_metadata_fields={"sender": "SENDER"})
    assert absent.source_metadata_fields is None and empty.source_metadata_fields == ()
    assert profile_digest(absent) == profile_digest(empty) != profile_digest(mapped)
    assert "source_metadata_fields" not in absent.model_dump(mode="json")


def test_the_field_order_survives_a_save_with_sorted_keys():
    p = _profile(source_metadata_fields={"zeta": "Z", "alpha": "A"})
    again = DomainProfile.model_validate(json.loads(json.dumps(p.model_dump(mode="json"),
                                                               sort_keys=True)))
    assert again.source_metadata_fields == (("zeta", "Z"), ("alpha", "A"))


@pytest.mark.parametrize("bad", [{"": "X"}, {"a": ""}, {" a": "X"}, [["a", "X"], ["a", "Y"]]])
def test_a_malformed_mapping_is_refused_at_load(bad):
    with pytest.raises(ValueError, match="source_metadata_fields"):
        _profile(source_metadata_fields=bad)


@pytest.mark.parametrize("name", ["pharma", "onco_conference", "manufacturing"])
def test_the_shipped_profiles_name_no_fields(name):
    from ekg.profiles import get_profile
    assert get_profile(name).source_metadata_fields is None


# ------------------------------------------------------------------ the store's one-unit rule

def _src(**kw):
    base = dict(doc_id="d1", filename="a.csv", rel_path="a.csv", content_hash="h1",
                format=DocFormat.XLSX, text_hash="t1")
    return Source(**{**base, **kw})


def test_metadata_is_kept_replaced_and_cleared_as_one_unit(store):
    store.add_source(_src(metadata={"sender": "X"}, metadata_stamp="S", metadata_status=OK))
    store.add_source(_src())                                    # same bytes, no stamp: kept
    assert store.get_source("d1").metadata == {"sender": "X"}
    store.add_source(_src(metadata_stamp="S2", metadata_status=NOT_ONE_RECORD))
    got = store.get_source("d1")                                # a re-read replaces all three
    assert (got.metadata, got.metadata_status) == (None, NOT_ONE_RECORD)
    store.add_source(_src(metadata={"a": "1"}, metadata_stamp="S3", metadata_status=OK))
    store.add_source(_src(content_hash="h2"))                   # changed bytes: cleared
    got = store.get_source("d1")
    assert (got.metadata, got.metadata_stamp, got.metadata_status) == (None, None, None)


def test_a_rebound_document_keeps_its_metadata(store):
    store.add_source(_src(metadata={"sender": "X"}, metadata_stamp="S", metadata_status=OK))
    moved = _src(doc_id="d2", rel_path="moved/a.csv")
    store.rebind_doc("d1", moved)
    assert store.get_source("d2").metadata == {"sender": "X"}


def test_a_row_without_a_text_hash_is_stamped_from_its_bytes():
    a, b = _src(text_hash=None, decoder_version="v1"), _src(text_hash=None, decoder_version="v2")
    assert stamp(FIELDS, a) != stamp(FIELDS, b)
    assert stamp(FIELDS, a) == stamp(FIELDS, _src(text_hash=None, decoder_version="v1"))


# ------------------------------------------------------------------ ingest and lint

def _alerts(tmp_path, fields=FIELDS):
    profile = tmp_path / "alerts.json"
    profile.write_text(json.dumps({
        "name": "alerts", "version": "1", "entity_types": ["trial"],
        "genres": [{"name": "alert", "authority": "high", "tabular": True,
                    "filename_tokens": ["alert"]}],
        **({} if fields is None else {"source_metadata_fields": dict(fields)})}))
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    return Project(name="alerts", sources_dir=src, data_dir=tmp_path / "kb",
                   profile_name=str(profile))


def _csv(project, name, *rows, header="SENDER,MAILTYPE,MAILSUBJECT"):
    write_doc(project.sources_dir, name, "\n".join([header, *rows]) + "\n")


@pytest.mark.parametrize("workers", [1, 3])
def test_ingest_copies_the_fields_and_never_stops_on_a_file_that_does_not_fit(tmp_path, workers):
    project = _alerts(tmp_path)
    _csv(project, "alert_one.csv", "FDA MedWatch,Safety alert,Recall of lot 12")
    _csv(project, "alert_two_rows.csv", "a,b,c", "d,e,f")
    _csv(project, "alert_other.csv", "x,y", header="FROM,TO")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), genre_llm=FakeGenreLLM("alert"),
                      workers=workers)
    store = project.open_store()
    try:
        one = store.get_source(_stable_doc_id("alert_one.csv"))
        assert one.metadata == {"sender": "FDA MedWatch", "subject": "Recall of lot 12"}
        assert one.metadata_status == OK and one.metadata_stamp == stamp(FIELDS, one)
        assert store.get_source(_stable_doc_id("alert_two_rows.csv")).metadata_status == NOT_ONE_RECORD
        assert store.get_source(_stable_doc_id("alert_other.csv")).metadata_status == MISSING_COLUMN
        assert stale_documents(store, FIELDS) == []
        assert store.stale_doc_fts() == 0                          # query's index, refreshed
        assert store.metadata_documents("FDA MedWatch") == [one.doc_id]
    finally:
        store.close()


def _ingested_without_mapping(tmp_path):
    project = _alerts(tmp_path, fields=None)
    _csv(project, "alert_one.csv", "FDA MedWatch,Safety alert,Recall of lot 12")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), genre_llm=FakeGenreLLM("alert"))
    return project


def test_lint_fills_an_older_build_and_does_nothing_twice(tmp_path):
    from ekg.lint import run_lint
    _ingested_without_mapping(tmp_path)
    project = _alerts(tmp_path)                    # the mapping added to the profile afterwards
    swept = run_lint(project, fix=False)
    assert swept.findings.missing_metadata == 1 and swept.metadata_filled == 0
    assert swept.findings.missing_doc_fts == 0       # nothing stored yet, so nothing to index
    store = project.open_store()
    assert store.get_source(_stable_doc_id("alert_one.csv")).metadata is None   # fix=False wrote nothing
    store.close()
    report = run_lint(project)
    assert report.metadata_filled == 1 and "metadata 1" in report.coverage()
    assert run_lint(project, fix=False).findings.missing_metadata == 0
    store = project.open_store()
    assert store.metadata_documents("Recall of lot 12") == [_stable_doc_id("alert_one.csv")]
    store.close()


def test_an_absent_mapping_leaves_metadata_and_an_empty_one_clears_it(tmp_path, caplog):
    from ekg.lint import run_lint
    _ingested_without_mapping(tmp_path)
    run_lint(_alerts(tmp_path))
    with caplog.at_level(logging.WARNING, logger="ekg.lint.stage"):
        run_lint(_alerts(tmp_path, fields=None))                    # profile swapped: kept
    assert any("mapping the bound profile lacks" in r.getMessage() for r in caplog.records)
    store = _alerts(tmp_path).open_store()
    assert store.get_source(_stable_doc_id("alert_one.csv")).metadata is not None
    store.close()
    run_lint(_alerts(tmp_path, fields=()))                          # explicit empty: cleared
    store = _alerts(tmp_path).open_store()
    assert store.get_source(_stable_doc_id("alert_one.csv")).metadata_stamp is None
    store.close()


def test_a_changed_mapping_refills_and_unreadable_text_is_stamped(tmp_path):
    from ekg.decode import artefact
    from ekg.lint import run_lint
    project = _ingested_without_mapping(tmp_path)
    run_lint(_alerts(tmp_path))
    changed = _alerts(tmp_path, fields=(("type", "MAILTYPE"),))
    assert run_lint(changed).metadata_filled == 1
    store = changed.open_store()
    doc = _stable_doc_id("alert_one.csv")
    assert store.get_source(doc).metadata == {"type": "Safety alert"}
    root = artefact.recorded_text_root(store, changed.data_dir)
    store.close()
    (root / f"{doc}.md").unlink()
    assert run_lint(_alerts(tmp_path)).metadata_filled == 1
    store = project.open_store()
    assert store.get_source(doc).metadata_status == UNREADABLE
    store.close()
    assert run_lint(_alerts(tmp_path), fix=False).findings.missing_metadata == 0   # not re-read
