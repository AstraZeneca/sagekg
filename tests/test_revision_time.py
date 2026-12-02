"""Document dating for revised documents: a date supplied with the corpus wins, the latest of a
document's own update dates is its date, an ambiguous same-role pick is LOW, a genre can carry
its own role ordering, and `redate` re-adjudicates a built store from its stored candidates."""

from __future__ import annotations

import json
from datetime import date

import pytest

from ekg.core import (
    VERSIONED_RECORD_ROLE_PRIORITY,
    Authority,
    DatePrecision,
    DateRole,
    DateRules,
    DateSource,
    DocFormat,
    GenreSpec,
    JournalStatus,
    Node,
    Ordinal,
    Source,
    SourceLineage,
    SourceLocus,
    TemporalValue,
    Tier,
)
from ekg.classify.classify import Classification
from ekg.temporal import adjudicate, corpus_date
from ekg.temporal.redate import redate


def _c(day: date, role: DateRole, source=DateSource.LLM, conf=Ordinal.MEDIUM) -> TemporalValue:
    return TemporalValue(start=day, end=day, display=day.isoformat(), precision=DatePrecision.DAY,
                         role=role, source=source, confidence=conf)


def test_a_corpus_date_beats_every_role():
    cands = [_c(date(2015, 11, 4), DateRole.EVENT_DATE, conf=Ordinal.HIGH),
             _c(date(2020, 1, 23), DateRole.UNKNOWN, source=DateSource.CORPUS, conf=Ordinal.HIGH)]
    res = adjudicate(cands, DateRules())
    assert res.valid_time.start == date(2020, 1, 23) and "corpus" in res.reason


def test_the_latest_update_date_is_the_documents_own():
    rules = DateRules(role_priority=VERSIONED_RECORD_ROLE_PRIORITY)
    cands = [_c(date(2013, 8, 14), DateRole.UPDATED_AT), _c(date(2016, 5, 2), DateRole.UPDATED_AT),
             _c(date(2025, 5, 1), DateRole.UPDATED_AT), _c(date(2013, 1, 1), DateRole.EVENT_DATE)]
    res = adjudicate(cands, rules)
    assert res.valid_time.start == date(2025, 5, 1) and not res.needs_review


def test_an_ambiguous_same_role_pick_is_low_confidence():
    cands = [_c(date(2013, 8, 14), DateRole.EVENT_DATE), _c(date(2016, 5, 2), DateRole.EVENT_DATE)]
    res = adjudicate(cands, DateRules())
    assert res.needs_review and res.valid_time.confidence is Ordinal.LOW


def test_a_genre_can_carry_its_own_role_ordering(oncology):
    p = oncology.model_copy(update={"genres": tuple(oncology.genres) + (
        GenreSpec(name="versioned_record", role_priority=VERSIONED_RECORD_ROLE_PRIORITY),)})
    assert p.effective_date_rules("versioned_record").role_priority[0] is DateRole.UPDATED_AT
    assert p.effective_date_rules(None).role_priority == p.effective_date_rules().role_priority
    other = p.genres[0].name
    assert p.effective_date_rules(other).role_priority == p.effective_date_rules().role_priority


def test_the_corpus_date_manifest(tmp_path, monkeypatch):
    (tmp_path / "_dates.jsonl").write_text(
        json.dumps({"rel_path": "a.txt", "start": "2020-01-23", "role": "updated_at"}) + "\n"
        + "not json\n" + json.dumps({"rel_path": "b.txt"}) + "\n")
    v = corpus_date(tmp_path, "a.txt")
    assert v.start == date(2020, 1, 23) and v.source is DateSource.CORPUS and v.role is DateRole.UPDATED_AT
    assert corpus_date(tmp_path, "b.txt") is None and corpus_date(tmp_path, "c.txt") is None
    elsewhere = tmp_path / "other.jsonl"
    elsewhere.write_text(json.dumps({"rel_path": "a.txt", "start": "2021-02-02"}) + "\n")
    monkeypatch.setenv("EKG_CORPUS_DATES", str(elsewhere))
    assert corpus_date(tmp_path, "a.txt").start == date(2021, 2, 2)


def test_redate_re_adjudicates_a_built_store(store, oncology, tmp_path):
    for doc, rel in (("d1", "v1.txt"), ("d2", "v2.txt")):
        store.add_source(Source(doc_id=doc, filename=rel, rel_path=rel, content_hash=doc,
                                format=DocFormat.TXT, genre=oncology.genres[0].name,
                                valid_time=_c(date(2013, 8, 14), DateRole.EVENT_DATE)))
        store.record_date_resolution(doc, [_c(date(2013, 8, 14), DateRole.EVENT_DATE)],
                                     _c(date(2013, 8, 14), DateRole.EVENT_DATE),
                                     reason="old", needs_review=False, resolver_version="adj-1")
    store.put_source_lineage(SourceLineage(new_doc_id="d1", old_doc_id="d2", relation="revises"))
    (tmp_path / "_dates.jsonl").write_text(
        json.dumps({"rel_path": "v1.txt", "start": "2014-01-01"}) + "\n"
        + json.dumps({"rel_path": "v2.txt", "start": "2020-01-23"}) + "\n")
    dry = redate(store, oncology, tmp_path, apply=False)
    assert dry.changed == 2 and store.get_source("d2").valid_time.start == date(2013, 8, 14)
    rep = redate(store, oncology, tmp_path, apply=True)
    assert rep.corpus_dated == 2 and rep.lineage_cleared == 1
    assert store.get_source("d2").valid_time.start == date(2020, 1, 23)
    assert store.list_source_lineage() == []


def test_redate_sets_the_authority_of_the_genre_again(store, oncology, tmp_path):
    """An authority a re-decode reset to the default is repaired from the genre, with no model call."""
    store.add_source(Source(doc_id="d1", filename="a.txt", rel_path="a.txt", content_hash="d1",
                            format=DocFormat.TXT, genre="article", authority=Authority.LOW,
                            valid_time=_c(date(2013, 8, 14), DateRole.EVENT_DATE)))
    store.record_date_resolution("d1", [_c(date(2013, 8, 14), DateRole.EVENT_DATE)],
                                 _c(date(2013, 8, 14), DateRole.EVENT_DATE),
                                 reason="old", needs_review=False, resolver_version="adj-1")
    dry = redate(store, oncology, tmp_path, apply=False)
    assert dry.authority_changed == 1 and store.get_source("d1").authority is Authority.LOW
    rep = redate(store, oncology, tmp_path, apply=True)
    assert rep.authority_changed == 1 and store.get_source("d1").authority is Authority.HIGH
    assert redate(store, oncology, tmp_path, apply=True).authority_changed == 0


def _dated(store, doc, rel, genre, authority=Authority.LOW):
    store.add_source(Source(doc_id=doc, filename=rel, rel_path=rel, content_hash=doc,
                            format=DocFormat.TXT, genre=genre, authority=authority,
                            valid_time=_c(date(2013, 8, 14), DateRole.EVENT_DATE)))
    store.record_date_resolution(doc, [_c(date(2013, 8, 14), DateRole.EVENT_DATE)],
                                 _c(date(2013, 8, 14), DateRole.EVENT_DATE),
                                 reason="old", needs_review=False, resolver_version="adj-1")


def test_redate_keeps_the_authority_of_a_genre_the_profile_no_longer_has(store, oncology, tmp_path):
    """A stored genre the profile dropped keeps its authority and is counted; the run goes on."""
    _dated(store, "d1", "a.txt", "retired_genre", Authority.MEDIUM)
    _dated(store, "d2", "b.txt", "article")
    rep = redate(store, oncology, tmp_path, apply=True)
    assert rep.unknown_genre == 1 and rep.authority_changed == 1
    assert store.get_source("d1").authority is Authority.MEDIUM
    assert store.get_source("d2").authority is Authority.HIGH


def test_a_redate_that_fails_part_way_changes_nothing(store, oncology, tmp_path, monkeypatch):
    """`--apply` runs in one transaction: a crash on a later document leaves the earlier ones and
    the lineage as they were."""
    _dated(store, "d1", "a.txt", "article")
    _dated(store, "d2", "b.txt", "article")
    store.put_source_lineage(SourceLineage(new_doc_id="d1", old_doc_id="d2", relation="revises"))
    real = store.record_date_resolution
    seen = []

    def fail_on_second(doc_id, *a, **k):
        seen.append(doc_id)
        if len(seen) == 2:
            raise RuntimeError("disk full")
        return real(doc_id, *a, **k)
    monkeypatch.setattr(store, "record_date_resolution", fail_on_second)
    with pytest.raises(RuntimeError, match="disk full"):
        redate(store, oncology, tmp_path, apply=True)
    assert {store.get_source(d).authority for d in ("d1", "d2")} == {Authority.LOW}
    assert len(store.list_source_lineage()) == 1


def _ingested(store, doc, built_from):
    """A note of `doc` extracted from the bytes `built_from`, and ingest's classify record."""
    store.add_nodes([Node(node_id=f"n_{doc}", tier=Tier.PRIMARY, type="trial_result", body="TRIAL-1 OS HR 0.58.",
                          source_provenance=SourceLocus(doc_id=doc, page=1))], source_content_hash=built_from)
    store.set_journal(doc, "classify", JournalStatus.OK, reason="article")


def test_redate_takes_a_lost_genre_from_the_classify_record(store, oncology, tmp_path):
    """A row whose genre was wiped gets back the genre ingest classified it as (the `classify`
    journal row), and that genre's authority."""
    _dated(store, "d1", "a.txt", None)
    _ingested(store, "d1", built_from="d1")
    rep = redate(store, oncology, tmp_path, apply=True)
    assert rep.genre_from_journal == 1 and rep.reclassified == 0
    assert (store.get_source("d1").genre, store.get_source("d1").authority) == ("article", Authority.HIGH)


def test_redate_does_not_trust_a_low_confidence_classify(store, oncology, tmp_path, monkeypatch):
    """With no classify record, an ambiguous signals-only classify leaves the genre and the
    authority alone: a tie would otherwise pick the first genre."""
    _dated(store, "d1", "a.txt", None, Authority.MEDIUM)
    monkeypatch.setattr("ekg.temporal.redate.classify", lambda *a, **k: Classification(
        genre="drug_label", confidence=0.4, method="signals", low_confidence=True))
    rep = redate(store, oncology, tmp_path, apply=True)
    assert rep.unclassified == 1 and rep.reclassified == 0 and rep.authority_changed == 0
    assert (store.get_source("d1").genre, store.get_source("d1").authority) == (None, Authority.MEDIUM)


def test_redate_ignores_the_classify_record_of_other_bytes(store, oncology, tmp_path):
    """The classify record is of the bytes the notes were built from. When the row holds other
    bytes (the file changed, not yet ingested), it is not used: the genre stays unknown and the
    authority is kept."""
    _dated(store, "d1", "a.txt", None, Authority.MEDIUM)
    _ingested(store, "d1", built_from="older-bytes")
    rep = redate(store, oncology, tmp_path, apply=True)
    assert rep.genre_from_journal == 0 and rep.unclassified == 1
    assert (store.get_source("d1").genre, store.get_source("d1").authority) == (None, Authority.MEDIUM)
