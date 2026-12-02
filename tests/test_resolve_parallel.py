"""RESOLVE parallel expand pre-pass: the store matches the serial result.

workers>1 only pre-computes the pure `expand()` calls concurrently into a cache; every
mint/alias/decision still happens in the serial loop. The pre-pass does not repeat a vocab
search the loop also runs, and a pre-pass failure is recorded at the mention like a live failure.
"""

from __future__ import annotations

import pytest

from ekg.core import EntityRef, JournalStatus, Node, SourceLocus, Tier
from ekg.llm import ClaudeError
from ekg.resolve import ResolveStage, StrategyEnum
from ekg.resolve.models import VocabularyTerm

from _fakes import ContextAdjudicator


def _note(store, nid, surface, etype="indication", doc="d1", body="x"):
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", body=body,
                          entity_refs=[EntityRef(surface=surface, entity_type=etype)],
                          source_provenance=SourceLocus(doc_id=doc))])


def _vocab():
    return StrategyEnum("mondo", [
        VocabularyTerm(id="MONDO:0005494", label="triple-negative breast cancer"),
        VocabularyTerm(id="MONDO:0005233", label="non-small cell lung carcinoma"),
    ])


# TNBC/NSCLC expand to ontology hits; WONDER expands to a mint (no vocab term).
_EXPANSIONS = {
    "TNBC": "triple-negative breast cancer",
    "NSCLC": "non-small cell lung carcinoma",
    "WONDERCANCER": "a made up disease with no ontology term",
}


def _seed(store):
    for i, s in enumerate(["TNBC", "NSCLC", "TNBC", "WONDERCANCER", "NSCLC", "TNBC", "WONDERCANCER"]):
        _note(store, f"N{i}", s, doc=f"d{i}")


def _snapshot(store):
    """Order-independent snapshot of everything resolve writes: each mention's resolved id,
    and every minted entity with its aliases."""
    refs = {(n.node_id, j): r.entity_id
            for n in store.query(tier=Tier.PRIMARY.value)
            for j, r in enumerate(n.entity_refs)}
    ents = {e.entity_id: (e.type, e.canonical_name, tuple(sorted(e.aliases)))
            for e in store.list_entities()}
    return refs, ents


def test_parallel_expand_matches_serial(store, oncology, tmp_path):
    from ekg.store import SqliteStore

    ser = store
    _seed(ser)
    ResolveStage(ser, oncology, vocabularies={"indication": _vocab()},
                 adjudicator=ContextAdjudicator({}, expansions=_EXPANSIONS)).run(workers=1)

    par = SqliteStore(str(tmp_path / "par.sqlite"))
    _seed(par)
    ResolveStage(par, oncology, vocabularies={"indication": _vocab()},
                 adjudicator=ContextAdjudicator({}, expansions=_EXPANSIONS)).run(workers=8)

    s_refs, s_ents = _snapshot(ser)
    p_refs, p_ents = _snapshot(par)
    assert s_refs == p_refs        # every mention resolved to the identical entity
    assert s_ents == p_ents        # identical entities minted, identical aliases
    assert any(v == "MONDO:0005494" for v in p_refs.values()), "TNBC should resolve via expand"


def test_workers_one_skips_the_prepass(store, oncology):
    """workers=1 leaves the expand cache untouched."""
    _seed(store)
    stage = ResolveStage(store, oncology, vocabularies={"indication": _vocab()},
                         adjudicator=ContextAdjudicator({}, expansions=_EXPANSIONS))
    stage.run(workers=1)
    assert stage._expand_cache == {}


def test_prepass_populates_cache_and_dedups(store, oncology):
    """The pre-pass fills the cache once per distinct surface (TNBC×3 -> one entry)."""
    _seed(store)
    stage = ResolveStage(store, oncology, vocabularies={"indication": _vocab()},
                         adjudicator=ContextAdjudicator({}, expansions=_EXPANSIONS))
    stage.run(workers=4)
    # 3 distinct surfaces (TNBC, NSCLC, WONDERCANCER) all zero-vocab-hit -> 3 cache entries
    surfaces = {k[1] for k in stage._expand_cache}
    assert surfaces == {"tnbc", "nsclc", "wondercancer"}


def test_prepass_does_not_re_search_vocab(store, oncology):
    """The pre-pass gate check and the serial loop share one memoized `voc.search` per surface."""
    _seed(store)

    class _SpyVocab(StrategyEnum):
        def __init__(self):
            super().__init__("mondo", [VocabularyTerm(id="MONDO:0005494",
                                                      label="triple-negative breast cancer")])
            self.searches = []

        def search(self, surface, max_results=5):
            self.searches.append(surface)
            return super().search(surface, max_results=max_results)

    voc = _SpyVocab()
    ResolveStage(store, oncology, vocabularies={"indication": voc},
                 adjudicator=ContextAdjudicator({}, expansions=_EXPANSIONS)).run(workers=4)
    # each distinct surface is searched at most once across the pre-pass and the loop
    from collections import Counter
    from ekg.core import normalize_surface
    counts = Counter(normalize_surface(s) for s in voc.searches)
    dupes = {s: c for s, c in counts.items() if c > 1}
    assert not dupes, f"surfaces searched more than once (redundant): {dupes}"


class _FailingAdj(ContextAdjudicator):
    def __init__(self, fail_surface, **kw):
        super().__init__({}, **kw)
        self._fail = fail_surface

    def expand(self, surface, entity_type, note_text=None):
        if surface == self._fail:
            raise ClaudeError("claude exited 1: overloaded (exhausted)")
        return super().expand(surface, entity_type, note_text)


def test_prepass_failure_recorded_like_a_live_failure(store, oncology):
    _seed(store)
    rep = ResolveStage(store, oncology, vocabularies={"indication": _vocab()},
                       adjudicator=_FailingAdj("TNBC", expansions=_EXPANSIONS)).run(workers=8)
    assert rep.failed >= 1   # TNBC's mentions fail (cached error re-raised per mention)
    q = [j for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "resolve"]
    assert q, "a pre-pass expand failure must be recorded as a resolve quarantine"
    # NSCLC (didn't fail) still resolved via the ontology
    assert any(v == "MONDO:0005233" for v in _snapshot(store)[0].values())


def test_prepass_writes_progress_heartbeat(store, oncology):
    """The expand pre-pass writes a 'resolve'/'expand-prepass' stage_progress row with
    total equal to the number of distinct expand surfaces."""
    _seed(store)  # TNBC/NSCLC/WONDERCANCER -> 3 distinct zero-vocab-hit surfaces => expand
    ResolveStage(store, oncology, vocabularies={"indication": _vocab()},
                 adjudicator=ContextAdjudicator({}, expansions=_EXPANSIONS)).run(workers=4)
    row = store._conn.execute(
        "SELECT stage, label, done, total FROM stage_progress WHERE stage='resolve'"
    ).fetchone()
    assert row is not None, "pre-pass should write a stage_progress heartbeat"
    assert row["label"] == "expand-prepass"
    assert row["total"] == 3 and row["done"] == 3     # 3 distinct surfaces, all completed


def test_prepass_heartbeat_does_not_touch_token_accounting(store, oncology, tmp_path):
    """llm_usage rows are the same for a serial run (no pre-pass) and a parallel run
    (with heartbeat)."""
    from ekg.store import SqliteStore
    def usage_rows(s):
        return sorted(tuple(r) for r in s._conn.execute(
            "SELECT stage, unit_type, unit_id, input_tokens, output_tokens FROM llm_usage").fetchall())
    ser = store; _seed(ser)
    ResolveStage(ser, oncology, vocabularies={"indication": _vocab()},
                 adjudicator=ContextAdjudicator({}, expansions=_EXPANSIONS), run_label="r").run(workers=1)
    par = SqliteStore(str(tmp_path/"par.sqlite")); _seed(par)
    ResolveStage(par, oncology, vocabularies={"indication": _vocab()},
                 adjudicator=ContextAdjudicator({}, expansions=_EXPANSIONS), run_label="r").run(workers=4)
    assert usage_rows(ser) == usage_rows(par)         # token accounting identical, heartbeat aside


def _capture_progress(store):
    """Record every stage_progress write, in order, while still writing the row."""
    calls = []
    real = store.set_stage_progress

    def spy(stage, done, total, label=""):
        calls.append((stage, label, done, total))
        real(stage, done, total, label)

    store.set_stage_progress = spy
    return calls


def test_vocab_scan_writes_progress_per_distinct_surface(store, oncology, monkeypatch):
    """The work-list scan before the pre-pass writes its own heartbeat, counted in distinct
    surfaces (7 mentions, 3 surfaces), then the pre-pass row takes over."""
    import ekg.resolve.stage as rs
    monkeypatch.setattr(rs, "_SCAN_HEARTBEAT_EVERY", 1)
    _seed(store)
    calls = _capture_progress(store)
    ResolveStage(store, oncology, vocabularies={"indication": _vocab()},
                 adjudicator=ContextAdjudicator({}, expansions=_EXPANSIONS)).run(workers=4)
    scan = [c for c in calls if c[1] == "vocab-scan"]
    assert scan == [("resolve", "vocab-scan", n, 3) for n in range(4)]
    assert calls.index(scan[-1]) < calls.index(("resolve", "expand-prepass", 0, 3))


def test_vocab_scan_heartbeat_stands_when_nothing_needs_expand(store, oncology):
    """Every surface hits the vocabulary, so the pre-pass has no work and returns early: the
    scan's final row is the one left, done == total."""
    for i, s in enumerate(["triple-negative breast cancer", "non-small cell lung carcinoma",
                           "triple-negative breast cancer"]):
        _note(store, f"N{i}", s, doc=f"d{i}")
    stage = ResolveStage(store, oncology, vocabularies={"indication": _vocab()},
                         adjudicator=ContextAdjudicator({}, expansions=_EXPANSIONS))
    stage.run(workers=4)
    assert stage._expand_cache == {}
    row = store._conn.execute(
        "SELECT label, done, total FROM stage_progress WHERE stage='resolve'").fetchone()
    assert (row["label"], row["done"], row["total"]) == ("vocab-scan", 2, 2)


class _Confirm:
    """Confirms the hit when the mention's note has a keyword; records each call (thread-safe
    enough for a list append)."""

    def __init__(self, picks):
        self.picks = picks
        self.calls = []

    def disambiguate(self, surface, entity_type, candidates, context):
        self.calls.append((surface, " ".join(context)))
        for word, cid in self.picks.items():
            if word in " ".join(context):
                return cid
        return None

    def expand(self, surface, entity_type, note_text=None):
        return None


def _gp2(store):
    """Six mentions of a short, doubtful name: three in notes that confirm the hit."""
    for i in range(6):
        _note(store, f"G{i}", "GP2", etype="target", doc=f"g{i}",
              body="pancreatic zymogen GP2 levels" if i % 2 == 0 else "the viral GP2 envelope")


def _gp2_voc():
    from ekg.resolve.backends import StrategyTree
    return StrategyTree("hgnc", [VocabularyTerm(id="T:1", label="GP2")])


def test_parallel_checks_match_serial(store, oncology, tmp_path):
    """The check pre-pass judges each mention in its own note, as the serial loop does, so the
    store is identical to workers=1 and every mention is asked once."""
    from ekg.store import SqliteStore

    _gp2(store)
    serial = _Confirm({"pancreatic": "T:1"})
    ResolveStage(store, oncology, vocabularies={"target": _gp2_voc()}, adjudicator=serial).run(workers=1)

    par = SqliteStore(str(tmp_path / "par.sqlite"))
    _gp2(par)
    parallel = _Confirm({"pancreatic": "T:1"})
    stage = ResolveStage(par, oncology, vocabularies={"target": _gp2_voc()}, adjudicator=parallel)
    rep = stage.run(workers=4)

    assert _snapshot(store) == _snapshot(par)
    assert len(serial.calls) == len(parallel.calls) == 6 and rep.checked == 6
    assert stage._check_cache == {}                       # every precomputed check was used
    linked = [n.node_id for n in par.query(tier=Tier.PRIMARY.value)
              if n.entity_refs[0].entity_id == "T:1"]
    assert sorted(linked) == ["G0", "G2", "G4"]


def test_a_failed_precomputed_check_is_recorded_at_its_mention(store, oncology):
    """A check that failed in the pre-pass fails its mention in the loop, as a live call would."""
    class _Boom(_Confirm):
        def disambiguate(self, surface, entity_type, candidates, context):
            if "viral" in " ".join(context):
                raise ClaudeError("claude exited 1: boom")
            return super().disambiguate(surface, entity_type, candidates, context)

    _gp2(store)
    rep = ResolveStage(store, oncology, vocabularies={"target": _gp2_voc()},
                       adjudicator=_Boom({"pancreatic": "T:1"})).run(workers=4)
    assert rep.failed == 3
    assert all(store.get_node(f"G{i}").entity_refs[0].entity_id == "T:1" for i in (0, 2, 4))


def test_a_precomputed_call_the_loop_never_used_is_still_counted(store, oncology):
    """Pre-pass calls are paid for whether or not the loop uses them: the unused ones are recorded
    under their own unit, and an expand the loop uses twice counts once."""
    stage = ResolveStage(store, oncology, vocabularies={"target": _gp2_voc()},
                         adjudicator=_Confirm({}), run_label="r")
    rec = [{"input_tokens": 3, "output_tokens": 2, "model": "m"}]
    stage._check_cache[("G9", 0, "target", "GP2", ("T:1",))] = (None, None, rec)
    stage._expand_cache[("target", "gp2", None)] = (None, None, rec)
    stage._record_unused_prepass()
    rows = store._conn.execute("SELECT unit_type, unit_id FROM llm_usage WHERE stage='resolve' "
                               "ORDER BY unit_id").fetchall()
    assert [tuple(r) for r in rows] == [("prepass", "G9#ref0"), ("prepass", "target:gp2")]
    assert stage._check_cache == {}
