"""`redate` dates documents again with ingest's dating: bad pattern dates go, the judge sees only
flagged documents, its decisions are reused, and only changed documents' cards are refreshed."""

from __future__ import annotations

from datetime import date

from ekg.core import (Authority, DatePattern, DatePrecision, DateRole, DateRules, DateSource,
                      DocFormat, Ordinal, Source)
from ekg.core.models import TemporalValue
from ekg.decode import artefact
from ekg.temporal.judge import JudgeDecision
from ekg.temporal.redate import redate

_PAT = DatePattern(regex=r"(?P<day>\d{2})-(?P<month>[A-Z][a-z]{2})-(?P<year>\d{4})",
                   precision=DatePrecision.DAY, confidence=Ordinal.HIGH)


def _profile(oncology):
    rules = oncology.effective_date_rules().model_copy(update={"content_patterns": (_PAT,)})
    return oncology.model_copy(update={"date_rules": rules})


def _doc(store, root, doc, text, old):
    store.add_source(Source(doc_id=doc, filename=f"{doc}.txt", rel_path=f"{doc}.txt",
                            content_hash=doc, format=DocFormat.TXT, genre="article",
                            authority=Authority.HIGH, valid_time=old))
    store.record_date_resolution(doc, [old], old, reason="old", needs_review=False,
                                 resolver_version="adj-2")
    artefact.write_txt(root, doc, text)


def _tv(d, display):
    return TemporalValue(start=d, precision=DatePrecision.DAY, role=DateRole.UNKNOWN,
                         source=DateSource.CONTENT, confidence=Ordinal.HIGH, display=display,
                         evidence_quote=display)


class _Judge:
    def __init__(self):
        self.calls = 0

    def choose(self, candidates, text, *, filename, roles):
        self.calls += 1
        return JudgeDecision(None, None, "none")


def _setup(store, tmp_path, oncology):
    root = tmp_path / "txt"
    store.set_artefact(artefact.TEXT_DIRNAME, str(root))
    _doc(store, root, "bad", "Ref 01-SPC-0100 issued 06-Oct-2021.", _tv(date(100, 1, 1), "01-SPC-0100"))
    _doc(store, root, "ok", "Signed 06-Oct-2021.", _tv(date(2021, 10, 6), "06-Oct-2021"))
    return _profile(oncology)


def test_an_identifier_date_is_replaced_and_the_clean_document_is_untouched(store, tmp_path, oncology):
    prof = _setup(store, tmp_path, oncology)
    diff = tmp_path / "diff.tsv"
    rep = redate(store, prof, tmp_path, apply=False, diff_path=diff)
    assert rep.changed == 1 and "bad\t" in diff.read_text() and "\nok\t" not in diff.read_text()
    redate(store, prof, tmp_path, apply=True)
    assert store.get_source("bad").valid_time.start == date(2021, 10, 6)
    assert store.get_source("ok").valid_time.start == date(2021, 10, 6)


def test_the_judge_sees_only_flagged_documents_and_its_decisions_are_reused(store, tmp_path, oncology):
    prof = _setup(store, tmp_path, oncology)
    store.add_source(Source(doc_id="fut", filename="fut.txt", rel_path="fut.txt", content_hash="fut",
                            format=DocFormat.TXT, genre="article", authority=Authority.HIGH))
    artefact.write_txt(tmp_path / "txt", "fut", "Effective 06-Oct-2071. Signed 05-Oct-2021.")
    j, cache = _Judge(), tmp_path / "judged.jsonl"
    rep = redate(store, prof, tmp_path, apply=False, judge=j, judge_cache=cache,
                 run_date=date(2026, 11, 18))
    assert rep.flagged == 1 and j.calls == 1 and rep.judged["none"] == 1
    j2 = _Judge()
    rep2 = redate(store, prof, tmp_path, apply=True, judge=j2, judge_cache=cache,
                  run_date=date(2026, 11, 18))
    assert j2.calls == 0 and rep2.judged["cached"] == 1
    fut = store.get_source("fut").valid_time
    assert fut.confidence is Ordinal.LOW


def test_without_text_the_stored_content_candidates_are_kept(store, tmp_path, oncology):
    store.set_artefact(artefact.TEXT_DIRNAME, str(tmp_path / "txt"))
    old = _tv(date(2021, 10, 6), "06-Oct-2021")
    store.add_source(Source(doc_id="gone", filename="gone.txt", rel_path="gone.txt",
                            content_hash="gone", format=DocFormat.TXT, genre="article",
                            authority=Authority.HIGH, valid_time=old))
    store.record_date_resolution("gone", [old], old, reason="old", needs_review=False,
                                 resolver_version="adj-2")
    rep = redate(store, _profile(oncology), tmp_path, apply=True)
    assert rep.changed == 0 and store.get_source("gone").valid_time.start == date(2021, 10, 6)
    assert rep.text_missing == 1


def test_a_date_a_person_entered_is_kept_and_wins(store, tmp_path, oncology):
    prof = _setup(store, tmp_path, oncology)
    manual = TemporalValue(start=date(2021, 9, 1), precision=DatePrecision.DAY, role=DateRole.UNKNOWN,
                           source=DateSource.MANUAL, confidence=Ordinal.HIGH, display="1 Sep 2021")
    old = store.get_source("ok").valid_time
    store.record_date_resolution("ok", [old, manual], manual, reason="manual", needs_review=False,
                                 resolver_version="adj-2")
    redate(store, prof, tmp_path, apply=True)
    kept = [c for c in store.get_date_candidates("ok") if c.source is DateSource.MANUAL]
    assert kept and kept[-1].start == date(2021, 9, 1)
    assert store.get_source("ok").valid_time.start == date(2021, 9, 1)


def test_with_no_recorded_text_folder_every_document_counts_as_missing_text(store, tmp_path, oncology):
    old = _tv(date(2021, 10, 6), "06-Oct-2021")
    for doc in ("a", "b"):
        store.add_source(Source(doc_id=doc, filename=f"{doc}.txt", rel_path=f"{doc}.txt", content_hash=doc,
                                format=DocFormat.TXT, genre="article", authority=Authority.HIGH,
                                valid_time=old))
    assert redate(store, _profile(oncology), tmp_path, apply=False).text_missing == 2
