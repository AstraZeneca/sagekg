"""Claim coverage: every note a cluster consumed ends up in some claim (asked again, else a claim of
its own), and claims that restate one another are merged with their support pooled."""

from __future__ import annotations

from ekg.claims.judge import ClaimSpec, ClusterJudgment
from ekg.claims.stage import ClaimsStage, _merge_restated
from ekg.core import DomainProfile, Node, SourceLocus, Tier


def _notes(n: int) -> list[Node]:
    return [Node(node_id=f"n{i}", tier=Tier.PRIMARY, type="t", body=f"Statement {i} of the record.",
                 source_provenance=SourceLocus(doc_id="d")) for i in range(n)]


class _Forgetful:
    """Cites only the first note it is shown; on a second call cites nothing."""

    def __init__(self):
        self.calls = []

    def judge(self, notes):
        self.calls.append([n.node_id for n in notes])
        if len(self.calls) == 1:
            return ClusterJudgment(claims=[ClaimSpec(proposition="first", support_note_ids=[notes[0].node_id])])
        return ClusterJudgment(claims=[ClaimSpec(proposition="second", support_note_ids=[notes[0].node_id])])


def test_uncited_notes_are_asked_again_then_kept_as_their_own_claims(store):
    judge = _Forgetful()
    st = ClaimsStage(store, DomainProfile(name="t", version="v1", entity_types=("trial",)), judge=judge)
    j = st._judge_cluster(_notes(3), store)
    assert judge.calls == [["n0", "n1", "n2"], ["n1", "n2"]]          # asked again for the rest
    cited = [c.support_note_ids for c in j.claims]
    assert cited == [["n0"], ["n1"], ["n2"]]                          # n2 became its own claim
    assert j.claims[2].proposition == "Statement 2 of the record."


def test_claims_that_restate_one_another_merge():
    j = ClusterJudgment(
        claims=[ClaimSpec(proposition="The estimated completion date is March 2009.", support_note_ids=["a"]),
                ClaimSpec(proposition="The completion date is 2025.", support_note_ids=["b"]),
                ClaimSpec(proposition="The completion date is estimated as March 2009.", support_note_ids=["c"])],
        contradictions=[(1, 2), (0, 2)])
    m = _merge_restated(j)
    assert [c.support_note_ids for c in m.claims] == [["a", "c"], ["b"]]
    assert m.contradictions == [(0, 1)]     # (0,2) was between merged claims; (1,2) re-pointed
