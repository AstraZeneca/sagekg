"""The revision sweep keeps a verdict while the two statements and the judge are unchanged: a
re-run asks only the pairs whose text or judge changed, and writes the same edges."""

from __future__ import annotations

from ekg.claims import ClaimsStage
from ekg.claims import judge as judge_mod
from ekg.claims.judge import ClaimSpec, ClusterJudgment, RevisionPair
from ekg.core import DomainProfile, EdgeType
from ekg.lineage import revision_order
from ekg.store.sqlite_store import SqliteStore

from test_revision_batches import _records

_PROFILE = DomainProfile(name="t", version="v1", entity_types=("trial",))


class _Judge:
    def __init__(self, cache_id: str | None = "model-a|p1", short: bool = False):
        self.revision_cache_id = cache_id
        self.asked: list[str] = []
        self._short = short

    def judge(self, notes):
        return ClusterJudgment(
            claims=[ClaimSpec(proposition=n.body, support_note_ids=[n.node_id]) for n in notes],
            contradictions=[])

    def revision_verdicts(self, pairs):
        self.asked += [p.newer for p in pairs]
        out = [("REPLACES", "both state the primary endpoint") for _ in pairs]
        return out[:-1] if self._short else out


def _run(store, judge, **kw):
    stage = ClaimsStage(store, _PROFILE, judge=judge, lineage=revision_order(store.list_source_lineage()))
    stage.run(**kw)
    return {(e.src, e.dst) for e in store.get_edges(type=EdgeType.SUPERSEDES)}


def _kept(store) -> int:
    return store._conn.execute("SELECT COUNT(*) FROM revision_verdicts").fetchone()[0]


def test_a_rerun_with_nothing_changed_asks_nothing_and_writes_the_same_edges(store):
    _records(store, 6)
    first = _Judge()
    edges = _run(store, first)
    assert len(first.asked) == 6 and len(edges) == 6 and _kept(store) == 6
    again = _Judge()
    assert _run(store, again) == edges
    assert again.asked == []


def test_a_changed_statement_is_asked_again_and_only_it(store):
    _records(store, 6)
    _run(store, _Judge())
    node = store.get_node("new2:n")
    store.add_nodes([node.model_copy(update={
        "body": "The primary endpoint of record 2 is event-free survival.", "version": "v2"})])
    j = _Judge()
    _run(store, j)
    assert j.asked == ["The primary endpoint of record 2 is event-free survival."]


def test_another_judge_asks_everything_and_its_verdicts_replace_the_old_ones(store):
    _records(store, 4)
    _run(store, _Judge("model-a|p1"))
    j = _Judge("model-b|p1")
    _run(store, j)
    assert len(j.asked) == 4
    judges = {r[0] for r in store._conn.execute("SELECT judge FROM revision_verdicts")}
    assert judges == {"model-b|p1"}


def test_a_reply_of_the_wrong_length_keeps_nothing(store, monkeypatch):
    monkeypatch.setattr(judge_mod, "REVISION_BATCH_PAIRS", 100)
    _records(store, 4)
    _run(store, _Judge(short=True))
    assert _kept(store) == 0


def test_a_judge_without_an_id_keeps_nothing(store):
    _records(store, 3)
    _run(store, _Judge(cache_id=None))
    assert _kept(store) == 0


def test_rebuilding_claims_forgets_the_verdicts(store):
    _records(store, 3)
    _run(store, _Judge())
    assert store.reset_claims()["revision_verdicts"] == 3
    assert _kept(store) == 0


def test_an_older_store_read_only_has_no_kept_verdicts(tmp_path):
    p = tmp_path / "old.sqlite"
    s = SqliteStore(p)
    s._conn.execute("DROP TABLE revision_verdicts")
    s._conn.commit()
    s.close()
    ro = SqliteStore.open_read_only(p)
    try:
        assert ro.get_revision_verdicts(["k"]) == {}
    finally:
        ro.close()


def test_the_same_two_statements_are_asked_once(store):
    stage = ClaimsStage(store, _PROFILE, judge=(j := _Judge()))
    pairs = [RevisionPair(older_id=f"o{i}", newer_id=f"n{i}", older="was 5", newer="is 6") for i in range(3)]
    got = stage._revision_verdicts(pairs, skip_failed=True)
    assert len(j.asked) == 1 and got == [("REPLACES", "both state the primary endpoint")] * 3
