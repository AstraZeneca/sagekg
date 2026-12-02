"""Temporal model and resolution: `TemporalValue` semantics, `Source.valid_time` storage and
JSONL round-trip, profile date rules, candidate generators, adjudication, and the date
guidance given to the extractor."""

from __future__ import annotations

import io
from datetime import date

import pytest

from ekg.core import (
    DatePrecision,
    DateRole,
    DateSource,
    Ordinal,
    Source,
    TemporalValue,
)


# ------------------------------------------------------------ model semantics
def test_point_date_sets_end_and_is_known():
    t = TemporalValue(start=date(2026, 5, 29), precision=DatePrecision.DAY,
                      role=DateRole.PRESENTED_AT, source=DateSource.CONTENT)
    assert t.end == t.start          # a point date is the degenerate interval
    assert t.known


def test_unknown_is_not_known_and_never_orders():
    u = TemporalValue()              # no date at all: "no valid time"
    a = TemporalValue(start=date(2026, 1, 1), end=date(2026, 12, 31),
                      precision=DatePrecision.YEAR)
    assert not u.known
    assert not a.is_after(u) and not u.is_after(a)   # unknown never participates
    assert not a.overlaps(u)


def test_strict_ordering_only_when_non_overlapping():
    y2026 = TemporalValue(start=date(2026, 1, 1), end=date(2026, 12, 31),
                          precision=DatePrecision.YEAR)
    y2025 = TemporalValue(start=date(2025, 1, 1), end=date(2025, 12, 31),
                          precision=DatePrecision.YEAR)
    assert y2026.is_after(y2025)         # disjoint intervals: strictly ordered
    assert not y2025.is_after(y2026)


def test_same_year_overlap_does_not_order():
    """Two year-precision dates in the same year overlap, so neither is after the other and
    no date-driven supersession follows."""
    a = TemporalValue(start=date(2026, 1, 1), end=date(2026, 12, 31), precision=DatePrecision.YEAR)
    b = TemporalValue(start=date(2026, 1, 1), end=date(2026, 12, 31), precision=DatePrecision.YEAR)
    assert a.overlaps(b)
    assert not a.is_after(b) and not b.is_after(a)


def test_day_after_falls_within_year_still_overlaps():
    """A day-precise date inside a year-precise interval overlaps it — coarse
    precision cannot be strictly ordered against a point it contains."""
    year = TemporalValue(start=date(2026, 1, 1), end=date(2026, 12, 31), precision=DatePrecision.YEAR)
    day = TemporalValue(start=date(2026, 6, 1), precision=DatePrecision.DAY)
    assert year.overlaps(day) and day.overlaps(year)
    assert not day.is_after(year)


def test_backwards_interval_rejected():
    with pytest.raises(ValueError):
        TemporalValue(start=date(2026, 12, 31), end=date(2026, 1, 1))


# --------------------------------------------------------------- storage
def test_valid_time_round_trips_through_store(store):
    vt = TemporalValue(start=date(2026, 5, 29), precision=DatePrecision.DAY,
                       role=DateRole.PRESENTED_AT, source=DateSource.CONTENT,
                       confidence=Ordinal.HIGH, evidence_quote="Presented at ASCO 2026")
    store.add_source(Source(doc_id="d1", filename="f", rel_path="f", content_hash="h",
                            format="pdf", valid_time=vt))
    got = store.get_source("d1")
    assert got.valid_time is not None
    assert got.valid_time.role is DateRole.PRESENTED_AT
    assert got.valid_time.confidence is Ordinal.HIGH
    assert got.valid_time.evidence_quote == "Presented at ASCO 2026"


def test_source_without_valid_time_is_none(store):
    """A source with no valid_time round-trips as None rather than raising."""
    store.add_source(Source(doc_id="d2", filename="g", rel_path="g", content_hash="h2",
                            format="pdf"))
    assert store.get_source("d2").valid_time is None


def test_temporal_tables_exist(store):
    tabs = {r[0] for r in store._conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert "source_date_candidates" in tabs
    assert "source_date_resolution" in tabs


def test_valid_time_survives_jsonl_roundtrip(store):
    from ekg.store import SqliteStore

    vt = TemporalValue(start=date(2026, 5, 29), end=date(2026, 6, 2),
                       precision=DatePrecision.INTERVAL, role=DateRole.PRESENTED_AT,
                       source=DateSource.REGISTRY, confidence=Ordinal.MEDIUM)
    store.add_source(Source(doc_id="d1", filename="f", rel_path="f", content_hash="h",
                            format="pdf", valid_time=vt))
    buf = io.StringIO()
    store.dump(buf)
    buf.seek(0)
    fresh = SqliteStore(":memory:")
    fresh.load(buf)
    r = fresh.get_source("d1")
    assert r.valid_time.precision is DatePrecision.INTERVAL
    assert r.valid_time.end == date(2026, 6, 2)


# --------------------------------------------------------- profile date_rules
def test_profile_without_date_rules_gets_engine_default():
    """A profile with no date_rules gets the engine default: no patterns or venues and a
    general role priority, so a new domain needs no temporal config."""
    from ekg.core import DomainProfile

    p = DomainProfile(name="bare", version="v1", entity_types=("thing",))
    assert p.date_rules is None
    dr = p.effective_date_rules()
    assert dr.path_patterns == () and dr.venues == ()
    assert len(dr.role_priority) > 0                    # general default present
    assert dr.role_priority[-1] is DateRole.CREATED_META  # metadata is the floor


def test_seed_profiles_ship_no_corpus_date_instances():
    """The seed profiles ship no venues, path, filename or content patterns; those are
    per-deployment config.

    A profile may declare a role ordering; the check confirms it loads from JSON as
    `DateRole` members."""
    from ekg.profiles import get_profile

    PHARMA, MFG = get_profile("pharma"), get_profile("manufacturing")

    for p in (PHARMA, MFG):
        dr = p.effective_date_rules()
        assert dr.venues == () and dr.path_patterns == () and dr.filename_patterns == ()
        assert dr.content_patterns == ()
        assert dr.role_priority[-1] is DateRole.CREATED_META   # metadata floor last
        assert all(isinstance(r, DateRole) for r in dr.role_priority)
    assert MFG.date_rules is None                              # engine default, untouched


def test_pharma_declares_the_versioned_record_ordering_and_nothing_else():
    """The pharma profile declares only the versioned-record role ordering; the source
    tiebreak, scan window and pattern lists stay at the engine default.

    `pharma.json` holds a copy of `VERSIONED_RECORD_ROLE_PRIORITY`, so revising the preset
    fails this test until the profile is updated or the difference is declared."""
    from ekg.core import VERSIONED_RECORD_ROLE_PRIORITY, DateRules
    from ekg.profiles import get_profile

    dr = get_profile("pharma").effective_date_rules()
    assert dr.role_priority == VERSIONED_RECORD_ROLE_PRIORITY, (
        "pharma.json's frozen ordering has diverged from the engine preset it was converted "
        "from. Either the preset changed and pharma.json should follow, or the seed means to "
        "differ — but say which, here."
    )
    assert dr.source_priority == {} and dr.content_scan_chars == DateRules().content_scan_chars


# ------------------------------------------------------- candidate generators
# The pattern and venue mechanisms serve a deployment that opts in; tested with an
# explicit DateRules rather than a seed profile.
def test_path_pattern_mechanism_when_a_deployment_opts_in():
    from ekg.core import DatePattern, DateRules
    from ekg.temporal import candidates_from_path

    rules = DateRules(path_patterns=(
        DatePattern(regex=r"(?P<year>20\d{2})", role=DateRole.PATH_YEAR,
                    precision=DatePrecision.YEAR, confidence=Ordinal.MEDIUM),))
    cands = candidates_from_path("archive/2026/x.pdf", rules)
    assert cands and cands[0].role is DateRole.PATH_YEAR
    assert cands[0].start == date(2026, 1, 1) and cands[0].end == date(2026, 12, 31)


def test_venue_registry_mechanism_when_a_deployment_opts_in():
    from ekg.core import DateRules, VenueEntry
    from ekg.temporal import candidates_from_venues

    rules = DateRules(venues=(
        VenueEntry(name="Big Summit", aliases=("BS 2026",), start=date(2026, 3, 4),
                   end=date(2026, 3, 6), role=DateRole.PRESENTED_AT),))
    cands = candidates_from_venues("Presented at BS 2026", rules)
    assert cands and cands[0].source is DateSource.REGISTRY
    assert cands[0].role is DateRole.PRESENTED_AT and cands[0].start == date(2026, 3, 4)


def test_content_generic_dates_captured_with_unknown_role():
    """The general default (no content patterns) uses the generic phrase regex;
    role is UNKNOWN (the LLM assigns role via piggyback), precision follows the phrase."""
    from ekg.core import DateRules
    from ekg.temporal import candidates_from_content

    cands = candidates_from_content("Data cutoff March 1, 2025. Prior update in Dec 2023.",
                                    DateRules())  # bare rules => generic fallback
    roles = {c.role for c in cands}
    assert roles == {DateRole.UNKNOWN}
    days = [c for c in cands if c.precision is DatePrecision.DAY]
    months = [c for c in cands if c.precision is DatePrecision.MONTH]
    assert days and days[0].start == date(2025, 3, 1)
    assert months and months[0].start == date(2023, 12, 1)


def test_metadata_is_low_confidence_floor():
    from ekg.temporal import candidates_from_metadata

    cands = candidates_from_metadata({"creationDate": "D:20260115120000Z"})
    assert cands and cands[0].role is DateRole.CREATED_META
    assert cands[0].confidence is Ordinal.LOW      # the floor
    assert cands[0].source is DateSource.METADATA
    assert cands[0].start == date(2026, 1, 15)


def test_metadata_empty_yields_nothing():
    from ekg.temporal import candidates_from_metadata

    assert candidates_from_metadata(None) == []
    assert candidates_from_metadata({}) == []


# ------------------------------------------------------ adjudication (generic)
def test_single_content_date_memo_resolves_without_llm():
    """A plain memo with one date resolves deterministically under bare rules and the
    generic content regex."""
    from ekg.core import DateRules
    from ekg.temporal import resolve_valid_time

    _, res = resolve_valid_time(rel_path="memos/strategy.md", filename="strategy.md",
                                rules=DateRules(), text="Board strategy memo. May 3, 2026.")
    assert res.valid_time is not None
    assert res.valid_time.start == date(2026, 5, 3)
    assert not res.needs_review


def test_agreeing_dates_short_circuit():
    """Multiple candidates that all point to the SAME date are unambiguous."""
    from ekg.core import DateRules
    from ekg.temporal import adjudicate

    same = date(2026, 5, 3)
    a = TemporalValue(start=same, precision=DatePrecision.DAY, role=DateRole.UNKNOWN,
                      source=DateSource.CONTENT, confidence=Ordinal.LOW)
    b = TemporalValue(start=same, precision=DatePrecision.DAY, role=DateRole.PATH_YEAR,
                      source=DateSource.PATH, confidence=Ordinal.MEDIUM)
    res = adjudicate([a, b], DateRules())
    assert res.valid_time.start == same and not res.needs_review


def test_multidate_selects_by_role_priority_not_source():
    """The core role-first rule: a high-priority-role date wins even against a
    higher-confidence wrong-role date."""
    from ekg.core import DateRules
    from ekg.temporal import adjudicate

    presented = TemporalValue(start=date(2026, 1, 15), end=date(2026, 1, 17),
                              precision=DatePrecision.INTERVAL, role=DateRole.PRESENTED_AT,
                              source=DateSource.REGISTRY, confidence=Ordinal.HIGH)
    cutoff = TemporalValue(start=date(2025, 3, 1), precision=DatePrecision.DAY,
                           role=DateRole.DATA_CUTOFF, source=DateSource.CONTENT,
                           confidence=Ordinal.HIGH)
    rules = DateRules(role_priority=(DateRole.PRESENTED_AT, DateRole.DATA_CUTOFF))
    res = adjudicate([presented, cutoff], rules)
    assert res.valid_time.role is DateRole.PRESENTED_AT
    assert res.valid_time.start == date(2026, 1, 15)


def test_no_date_is_honest_none():
    """With no dated candidate, valid_time is None and the source is excluded from ordering."""
    from ekg.core import DateRules
    from ekg.temporal import adjudicate

    assert adjudicate([], DateRules()).valid_time is None


def test_source_priority_is_profile_overridable():
    """Source priority is profile config: a domain can rank filename dates above content
    dates without an engine change."""
    from ekg.core import DateRules
    from ekg.temporal import adjudicate

    content = TemporalValue(start=date(2026, 5, 3), precision=DatePrecision.DAY,
                            role=DateRole.AUTHORED_AT, source=DateSource.CONTENT,
                            confidence=Ordinal.MEDIUM)
    fname = TemporalValue(start=date(2026, 7, 9), precision=DatePrecision.DAY,
                          role=DateRole.AUTHORED_AT, source=DateSource.FILENAME,
                          confidence=Ordinal.MEDIUM)
    prio = (DateRole.AUTHORED_AT,)
    assert adjudicate([content, fname], DateRules(role_priority=prio)).valid_time.source is DateSource.CONTENT
    override = DateRules(role_priority=prio, source_priority={"filename": 9})
    assert adjudicate([content, fname], override).valid_time.source is DateSource.FILENAME


def test_venue_specificity_no_false_tie():
    """A longer venue alias suppresses a shorter alias of a different venue contained in it,
    so no spurious ambiguous tie is flagged."""
    from ekg.core import DateRules, VenueEntry
    from ekg.temporal import candidates_from_venues

    rules = DateRules(venues=(
        VenueEntry(name="Big Conf", aliases=("BC",), start=date(2026, 5, 1)),
        VenueEntry(name="Big Conf West", aliases=("BC West",), start=date(2026, 9, 1)),
    ))
    hits = candidates_from_venues("held at BC West this year", rules)
    assert len(hits) == 1 and hits[0].display == "Big Conf West"


def test_resolution_persists_to_store(store):
    """Candidates and resolution persist, valid_time is denormalized onto the source, and
    deleting the document removes its temporal rows."""
    from ekg.core import DateRules
    from ekg.temporal import resolve_valid_time

    cands, res = resolve_valid_time(rel_path="memos/m.md", filename="m.md",
                                    rules=DateRules(), text="Dated May 3, 2026.")
    store.add_source(Source(doc_id="d1", filename="m.md", rel_path="memos/m.md",
                            content_hash="h", format="md", valid_time=res.valid_time))
    store.record_date_resolution("d1", cands, res.valid_time, reason=res.reason,
                                 needs_review=res.needs_review,
                                 resolver_version=res.resolver_version)
    assert store.get_source("d1").valid_time.start == date(2026, 5, 3)
    assert len(store.get_date_candidates("d1")) == len(cands)
    store.delete_doc("d1")
    assert store.get_date_candidates("d1") == []


# ---------------------------------------------- LLM dates via extract piggyback
# The extractor emits `dates` from the same read that produced the notes; the driver
# validates them into candidates via candidates_from_llm_dates, then adjudicates.
def test_llm_dates_classify_role_and_win_adjudication():
    """The extractor's role-classified dates flow into adjudication, where the presentation
    date wins over the data cutoff."""
    from ekg.core import DateRules
    from ekg.temporal import candidates_from_llm_dates, resolve_valid_time

    text = ("Presented at the Annual Oncology Summit on June 5, 2026. "
            "Data cutoff was March 1, 2025.")
    raw = [
        {"quote": "June 5, 2026", "year": 2026, "month": 6, "day": 5, "role": "presented_at"},
        {"quote": "March 1, 2025", "year": 2025, "month": 3, "day": 1, "role": "data_cutoff"},
    ]
    llm_cands = candidates_from_llm_dates(raw, text=text)
    rules = DateRules(role_priority=(DateRole.PRESENTED_AT, DateRole.DATA_CUTOFF))
    _, res = resolve_valid_time(rel_path="x/p.pdf", filename="p.pdf", rules=rules,
                                text=text, extra_candidates=llm_cands)
    assert res.valid_time.role is DateRole.PRESENTED_AT
    assert res.valid_time.start == date(2026, 6, 5)
    assert res.valid_time.source is DateSource.LLM


def test_llm_dates_hallucinated_quote_is_dropped():
    """A date whose quote appears in none of the text, filename or path is dropped."""
    from ekg.temporal import candidates_from_llm_dates

    text = "A document with no explicit date phrase here."
    raw = [{"quote": "January 1, 1999", "year": 1999, "month": 1, "day": 1, "role": "published_at"}]
    assert candidates_from_llm_dates(raw, text=text) == []


def test_llm_date_from_filename_is_honored():
    """A date the model read from the filename is kept, once its quote is confirmed there,
    at LOW confidence."""
    from ekg.temporal import candidates_from_llm_dates

    raw = [{"quote": "2026-05-03", "year": 2026, "month": 5, "day": 3, "role": "authored_at"}]
    cands = candidates_from_llm_dates(raw, text="no date in body",
                                      filename="2026-05-03_board_notes.pdf")
    assert cands and cands[0].start == date(2026, 5, 3)
    assert cands[0].confidence is Ordinal.LOW      # filename evidence => low


def test_llm_dates_invalid_role_falls_back_to_unknown():
    from ekg.temporal import candidates_from_llm_dates

    text = "Signed on May 3, 2026."
    raw = [{"quote": "May 3, 2026", "year": 2026, "month": 5, "day": 3, "role": "not_a_real_role"}]
    cands = candidates_from_llm_dates(raw, text=text)
    assert cands and cands[0].role is DateRole.UNKNOWN


def test_malformed_dates_do_not_break_note_extraction():
    """A malformed `dates` field in extract output does not break note parsing; dates
    degrade to []."""
    from ekg.extract.llm_extractor import _loads_obj, _loads_notes, _loads_dates

    out = ('{"notes": [{"body": "TRIAL-1 ORR 45%.", "entity_refs": []}], '
           '"dates": "this is not a list"}')
    obj = _loads_obj(out)
    assert len(_loads_notes(obj)) == 1        # notes survive
    assert _loads_dates(obj) == []            # malformed dates -> dropped, no raise


def test_llm_date_quote_tolerates_ocr_mangling():
    """Quote matching uses token subsets, so a clean quote of a mangled OCR phrase is kept
    while a partly matching fabrication is dropped."""
    from ekg.temporal import candidates_from_llm_dates

    ocr = "permissions@asco.org.\n\n2026 ASCO #ASCO26 ANNUAL MEETING\n\npresenteo sy: A. Author"
    good = [{"quote": "2026 ASCO Annual Meeting", "year": 2026, "month": None,
             "day": None, "role": "presented_at"}]
    cands = candidates_from_llm_dates(good, text=ocr)
    assert cands and cands[0].start == date(2026, 1, 1)
    assert cands[0].role is DateRole.PRESENTED_AT

    # a fabrication that shares SOME words but not all is still dropped
    fab = [{"quote": "2026 Nobel Prize ceremony", "year": 2026, "month": None,
            "day": None, "role": "presented_at"}]
    assert candidates_from_llm_dates(fab, text=ocr) == []


# ------------------------------------------ adjudicator fallback + exclusion
def test_unknown_role_date_used_as_fallback_not_dropped():
    """With no priority-role candidate, the finest UNKNOWN-role date is used at LOW
    confidence with needs_review, rather than returning None."""
    from ekg.core import DateRules
    from ekg.temporal import adjudicate

    cands = [
        TemporalValue(start=date(2026, 4, 1), end=date(2026, 4, 30), precision=DatePrecision.MONTH,
                      role=DateRole.UNKNOWN, source=DateSource.CONTENT, confidence=Ordinal.LOW),
        TemporalValue(start=date(2026, 6, 2), precision=DatePrecision.DAY,
                      role=DateRole.UNKNOWN, source=DateSource.CONTENT, confidence=Ordinal.LOW),
        TemporalValue(start=date(2025, 11, 20), precision=DatePrecision.DAY,
                      role=DateRole.DATA_CUTOFF, source=DateSource.LLM, confidence=Ordinal.MEDIUM),
    ]
    res = adjudicate(cands, DateRules())
    assert res.valid_time.start == date(2026, 6, 2)      # finest unknown date, NOT the cutoff
    assert res.valid_time.confidence is Ordinal.LOW and res.needs_review


def test_excluded_role_never_wins_selection():
    """A role absent from role_priority (here data_cutoff) never becomes valid_time, even as
    the only dated candidate."""
    from ekg.core import DateRules
    from ekg.temporal import adjudicate

    only_cut = [TemporalValue(start=date(2025, 11, 20), precision=DatePrecision.DAY,
                              role=DateRole.DATA_CUTOFF, source=DateSource.LLM, confidence=Ordinal.MEDIUM)]
    assert adjudicate(only_cut, DateRules()).valid_time is None


def test_exclusion_is_profile_configurable_not_hardcoded():
    """Valid-time roles come from the profile's role_priority: listing data_cutoff there makes
    it selectable."""
    from ekg.core import DateRules
    from ekg.temporal import adjudicate

    cut = [TemporalValue(start=date(2025, 11, 20), precision=DatePrecision.DAY,
                         role=DateRole.DATA_CUTOFF, source=DateSource.LLM, confidence=Ordinal.MEDIUM)]
    rules = DateRules(role_priority=(DateRole.DATA_CUTOFF,))
    assert adjudicate(cut, rules).valid_time.start == date(2025, 11, 20)


# ------------------------------ the content scan reads the tail as well as the head
def _long(head: str, tail: str, filler: int = 20000) -> str:
    return f"{head}{'. ' * filler}{tail}"


def test_content_scan_reads_the_document_tail():
    """The content scan reads the document tail, where signature blocks, sign-offs and
    approval footers carry the date a document takes effect."""
    from ekg.core import DateRules
    from ekg.temporal import candidates_from_content

    text = _long("Received on September 15, 2023, for review.",
                 "Signed and issued April 24, 2024.")
    starts = {c.start for c in candidates_from_content(text, DateRules())}
    assert date(2023, 9, 15) in starts     # the head
    assert date(2024, 4, 24) in starts     # the tail


def test_content_scan_window_is_configurable():
    """`content_scan_chars` sets the scan window; 0 means no bound."""
    from ekg.core import DateRules
    from ekg.temporal import candidates_from_content

    text = _long("Opened.", "Closed.", filler=2000) + " Middle note June 7, 2024. " + "x" * 20000
    narrow = {c.start for c in candidates_from_content(text, DateRules(content_scan_chars=40))}
    whole = {c.start for c in candidates_from_content(text, DateRules(content_scan_chars=0))}
    assert date(2024, 6, 7) not in narrow      # outside both regions
    assert date(2024, 6, 7) in whole           # unbounded scan reads everything


def test_head_and_tail_are_scanned_as_separate_regions():
    """Head and tail are scanned separately, so no date is assembled from a fragment at the
    end of the head and one at the start of the tail."""
    from ekg.core import DateRules
    from ekg.temporal import candidates_from_content

    text = "Revised May 29," + "-" * 100 + "2026 confirmed."
    assert candidates_from_content(text, DateRules(content_scan_chars=15)) == []


def test_a_date_printed_at_both_ends_is_one_candidate():
    """The same date phrase in the header and the footer yields one candidate, not two
    competing ones."""
    from ekg.core import DateRules
    from ekg.temporal import candidates_from_content

    text = _long("Effective March 3, 2024.", "Effective March 3, 2024.")
    cands = candidates_from_content(text, DateRules())
    assert len([c for c in cands if c.start == date(2024, 3, 3)]) == 1


# --------------- correspondence is dated when sent; the versioned-record role
# --------------- ordering, as a named engine preset with no domain content
def test_correspondence_is_true_when_sent_not_when_the_reply_was_filed():
    """In the engine default `sent_at` outranks `filed_at`, so a letter is dated when sent,
    not by the submission it answers."""
    from ekg.core import DateRules
    from ekg.temporal import adjudicate

    filed = TemporalValue(start=date(2023, 9, 15), precision=DatePrecision.DAY,
                          role=DateRole.FILED_AT, source=DateSource.LLM, confidence=Ordinal.HIGH)
    sent = TemporalValue(start=date(2024, 4, 24), precision=DatePrecision.DAY,
                         role=DateRole.SENT_AT, source=DateSource.LLM, confidence=Ordinal.HIGH)
    res = adjudicate([filed, sent], DateRules())     # engine default, no profile config
    assert res.valid_time.role is DateRole.SENT_AT
    assert res.valid_time.start == date(2024, 4, 24)


def test_versioned_record_priority_is_roles_only():
    """The preset holds only unique `DateRole` members, ends with the metadata floor, and
    excludes data_cutoff, expires_at and unknown."""
    from ekg.core import VERSIONED_RECORD_ROLE_PRIORITY as VR

    assert all(isinstance(r, DateRole) for r in VR)
    assert len(set(VR)) == len(VR)                       # no duplicate ranks
    assert VR[-1] is DateRole.CREATED_META
    assert DateRole.DATA_CUTOFF not in VR and DateRole.EXPIRES_AT not in VR
    assert DateRole.UNKNOWN not in VR                    # the parse fallback, never a rank


def test_engine_default_role_priority_is_untouched_by_the_preset():
    """The preset is opt-in: the engine default still leads with presented_at, suited to
    one-off documents about events."""
    from ekg.core import VERSIONED_RECORD_ROLE_PRIORITY as VR
    from ekg.core import DateRules

    default = DateRules().role_priority
    assert default[0] is DateRole.PRESENTED_AT
    assert default != VR
    assert VR[0] is DateRole.UPDATED_AT


def test_versioned_record_priority_leaves_a_conference_document_unchanged():
    """A document with presentation and publication dates resolves the same under the preset
    and the engine default, so the preset is safe on a mixed corpus."""
    from ekg.core import VERSIONED_RECORD_ROLE_PRIORITY as VR
    from ekg.core import DateRules
    from ekg.temporal import adjudicate

    cands = [
        TemporalValue(start=date(2026, 1, 15), end=date(2026, 1, 17),
                      precision=DatePrecision.INTERVAL, role=DateRole.PRESENTED_AT,
                      source=DateSource.REGISTRY, confidence=Ordinal.HIGH),
        TemporalValue(start=date(2026, 2, 1), precision=DatePrecision.DAY,
                      role=DateRole.PUBLISHED_AT, source=DateSource.CONTENT,
                      confidence=Ordinal.MEDIUM),
        TemporalValue(start=date(2025, 11, 20), precision=DatePrecision.DAY,
                      role=DateRole.DATA_CUTOFF, source=DateSource.LLM, confidence=Ordinal.HIGH),
    ]
    before = adjudicate(cands, DateRules())
    after = adjudicate(cands, DateRules(role_priority=VR))
    assert after.valid_time.start == before.valid_time.start == date(2026, 1, 15)
    assert after.valid_time.role is before.valid_time.role is DateRole.PRESENTED_AT


def test_versioned_record_priority_orders_two_revisions_of_one_subject():
    """Two revisions sharing subject-level dates resolve to the same instant under the default
    but are strictly ordered by revision date under the preset."""
    from ekg.core import VERSIONED_RECORD_ROLE_PRIORITY as VR
    from ekg.core import DateRules
    from ekg.temporal import adjudicate

    subject_start = TemporalValue(start=date(2015, 11, 4), precision=DatePrecision.DAY,
                                  role=DateRole.EVENT_DATE, source=DateSource.LLM,
                                  confidence=Ordinal.HIGH)

    def revision(revised_on: date) -> list[TemporalValue]:
        return [subject_start,
                TemporalValue(start=revised_on, precision=DatePrecision.DAY,
                              role=DateRole.UPDATED_AT, source=DateSource.LLM,
                              confidence=Ordinal.HIGH)]

    v1, v2 = revision(date(2019, 5, 10)), revision(date(2020, 1, 23))

    flat = [adjudicate(v, DateRules()).valid_time.start for v in (v1, v2)]
    assert flat[0] == flat[1] == date(2015, 11, 4)          # default: indistinguishable

    ordered = [adjudicate(v, DateRules(role_priority=VR)).valid_time.start for v in (v1, v2)]
    assert ordered == [date(2019, 5, 10), date(2020, 1, 23)]
    assert ordered[0] < ordered[1]                          # a strict order to supersede on


def test_a_projected_future_date_loses_to_the_records_own_date():
    """Under the preset the record's own revision date outranks a projected future event date,
    which would otherwise leak future information into an as-of view."""
    from ekg.core import VERSIONED_RECORD_ROLE_PRIORITY as VR
    from ekg.core import DateRules
    from ekg.temporal import adjudicate

    cands = [
        TemporalValue(start=date(2025, 12, 31), precision=DatePrecision.DAY,
                      role=DateRole.EVENT_DATE, source=DateSource.LLM, confidence=Ordinal.HIGH),
        TemporalValue(start=date(2020, 1, 23), precision=DatePrecision.DAY,
                      role=DateRole.UPDATED_AT, source=DateSource.LLM, confidence=Ordinal.MEDIUM),
    ]
    res = adjudicate(cands, DateRules(role_priority=VR))
    assert res.valid_time.start == date(2020, 1, 23)


# ---------------------- what the extractor is told about date roles
def test_the_base_extract_prompt_states_the_two_generic_role_rules():
    """The base extract prompt states two domain-free role rules: a forecast is never the
    document's own date, and a document's date is when it was made, issued or revised."""
    from ekg.extract.llm_extractor import _EXTRACT_SYSTEM

    low = _EXTRACT_SYSTEM.lower()
    for word in ("planned", "projected", "scheduled", "estimated", "revision"):
        assert word in low, f"the base prompt no longer says {word!r}"
    assert "not yet happened" in low
    assert "revision date" in low


def test_the_base_extract_prompt_names_no_domain():
    """The base extract prompt, shared by every genre and domain, contains no domain words."""
    from ekg.extract.llm_extractor import _EXTRACT_SYSTEM

    low = _EXTRACT_SYSTEM.lower()
    for word in ("trial", "drug", "patient", "clinical", "agency", "regulator",
                 "sponsor", "registry", "machine", "supplier"):
        assert word not in low, f"domain word {word!r} leaked into the base prompt"


def test_date_conventions_live_in_the_genre_prompts_as_prose():
    """The four multi-date pharma genres state their date convention in the genre prompt, as
    prose with no schema-shaped tokens.

    Reads the prompts from the bound profile, which is what the extractor receives. The other
    genres state no date convention, so they are not checked.
    """
    from ekg.profiles import get_profile

    forbidden = ("**", "_module", "struct", "{", "}", "://", "_date", "date_")
    by_name = {g.name: g for g in get_profile("pharma").genres}
    for genre in ("regulatory_letter", "trial_registration", "drug_label",
                  "regulatory_review"):
        text = by_name[genre].extract_prompt
        # No `load_prompt` fallback: a missing profile prompt must fail here.
        assert text, f"{genre}: the profile carries no prompt, so the fold lost it"
        assert "onvention for this genre" in text, f"{genre}: no date convention stated"
        for token in forbidden:
            assert token not in text, f"{genre}: prompt contains schema-shaped {token!r}"
