"""The claims judge's replies are matched to what it was asked, never guessed.

  * A cited id the model shortened (`n15` for `d_…:n15`) is matched to the one id it ends; a claim
    left citing nothing it was given is not stored.
  * Each revision verdict names its pair, so a reply that skips or adds a pair cannot shift the
    others; the pairs left out are asked again, in halves, and a pair that never gets a verdict
    gets none rather than the numeric rule's guess.
"""

from __future__ import annotations

import json

import pytest

from ekg.claims import ClaimsStage
from ekg.claims import judge as judge_mod
from ekg.claims.judge import ClaudeClaimJudge, RevisionPair, _parse_revision_verdicts
from ekg.claims.stage import _match_ids
from ekg.core import DomainProfile, EdgeType, Entity, EntityRef, Node, ResolutionMethod, Tier


# --------------------------------------------------------------------------- cited ids
KNOWN = {"d_25bd:n15": 1, "d_25bd:n16": 1, "d_9a:n15x": 1, "claim_e1_dosing_0": 1}


@pytest.mark.parametrize("cited,expect", [
    (["d_25bd:n15"], (["d_25bd:n15"], 0, 0)),                       # exact
    (["n16"], (["d_25bd:n16"], 1, 0)),                              # shortened, one match
    (["15"], ([], 0, 1)),                                           # no separator before it
    (["n15x"], (["d_9a:n15x"], 1, 0)),
    (["dosing_0"], (["claim_e1_dosing_0"], 1, 0)),
    (["nope"], ([], 0, 1)),
    (["n16", "d_25bd:n16", " n16 "], (["d_25bd:n16"], 2, 0)),      # repeats collapse
    ([""], ([], 0, 1)),
])
def test_cited_ids_are_matched_to_the_ids_given(cited, expect):
    assert _match_ids(cited, KNOWN) == expect


def test_an_id_matching_two_inputs_is_dropped():
    assert _match_ids(["n15"], {"a:n15": 1, "b:n15": 1}) == ([], 0, 1)


class _ShortIds:
    """Cites the first note shortened, the second exactly, and a third claim cites nothing it was
    given; claims 0 and 2 contradict (2 is dropped, so no edge), and 0 and 1 contradict."""

    def judge(self, notes):
        from ekg.claims.judge import ClaimSpec, ClusterJudgment
        a, b = notes[0].node_id, notes[1].node_id
        return ClusterJudgment(
            claims=[ClaimSpec(proposition="OS HR 0.58.", support_note_ids=[a.split(":")[-1]]),
                    ClaimSpec(proposition="OS HR 0.71.", support_note_ids=[b]),
                    ClaimSpec(proposition="Invented.", support_note_ids=["zz:n99"])],
            contradictions=[[0, 2], [0, 1]])


def test_a_shortened_id_keeps_its_evidence_and_an_unsupported_claim_is_not_stored(store):
    from ekg.core import DocFormat, Source, SourceLocus
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    for nid, doc, body in (("d_aa:n0", "d_aa", "TRIAL-1 OS HR 0.58."),
                           ("d_bb:n1", "d_bb", "TRIAL-1 OS HR 0.71.")):
        store.add_source(Source(doc_id=doc, filename=doc, rel_path=doc, content_hash=doc,
                                format=DocFormat.PDF))
        store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", body=body,
                              entity_refs=[EntityRef(surface="TRIAL-1", entity_type="trial",
                                                     entity_id="e1",
                                                     resolution=ResolutionMethod.ALIAS)],
                              source_provenance=SourceLocus(doc_id=doc, page=1))])
    profile = DomainProfile(name="t", version="v1", entity_types=("trial",))
    rep = ClaimsStage(store, profile, judge=_ShortIds()).run(["e1"])
    claims = store.query(tier=Tier.DERIVED.value, type="claim")
    assert sorted(c.proposition for c in claims) == ["OS HR 0.58.", "OS HR 0.71."]
    for c in claims:
        assert store.get_edges(src=c.node_id, type=EdgeType.DERIVED_FROM), "every claim cites a note"
    assert (rep.ids_repaired, rep.ids_dropped, rep.unsupported_dropped) == (1, 1, 1)
    con = store.get_edges(type=EdgeType.CONTRADICTS)
    assert len(con) == 1, "the contradiction with the dropped claim is ignored, the other kept"


# --------------------------------------------------------------------------- revision replies
def _obj(k, v="SAME"):
    return {"pair": k, "verdict": v, "basis": f"b{k}"}


def test_numbered_verdicts_are_matched_by_number_whatever_their_order():
    out = json.dumps([_obj(3, "REPLACES"), _obj(1), _obj(1, "REPLACES"), _obj(9), {"pair": True}])
    assert _parse_revision_verdicts(out, 3) == [("SAME", "b1"), None, ("REPLACES", "b3")]


def test_unnumbered_verdicts_count_only_at_exactly_the_right_length():
    rows = [{"verdict": "SAME", "basis": "x"}] * 3
    assert _parse_revision_verdicts(json.dumps(rows), 3) == [("SAME", "x")] * 3
    assert _parse_revision_verdicts(json.dumps(rows[:2]), 3) == [None] * 3
    assert _parse_revision_verdicts(json.dumps(rows + rows[:1]), 3) == [None] * 3, \
        "an extra object would shift every verdict after it"
    assert _parse_revision_verdicts("no json here", 3) == [None] * 3


def _pairs(n):
    return [RevisionPair(older_id=f"o{i}", newer_id=f"n{i}", older=f"old {i}", newer=f"new {i}")
            for i in range(n)]


def test_pairs_a_reply_left_out_are_asked_again_and_a_lost_pair_gets_no_verdict(monkeypatch):
    """Every reply drops the last pair it would answer, and pair o3 is never answered."""
    calls = []

    def fake(prompt, **_):
        asked = [line.split()[1] for line in prompt.splitlines() if line.startswith("PAIR ")]
        names = [line.split("earlier: old ")[1] for line in prompt.splitlines() if "earlier:" in line]
        calls.append(names)
        rows = [_obj(int(k)) for k, name in zip(asked, names) if name != "3"]
        return json.dumps(rows[:max(1, len(rows) - 1)])  # and drop the last pair answered

    monkeypatch.setattr(judge_mod, "call_claude", fake)
    got = ClaudeClaimJudge().revision_verdicts(_pairs(6))
    assert got[3] is None
    assert all(v == ("SAME", got[i][1]) for i, v in enumerate(got) if i != 3)
    assert calls[0] == ["0", "1", "2", "3", "4", "5"] and len(calls) > 1 and len(calls) <= 12
    assert all(len(c) <= 6 for c in calls)


# --------------------------------------------------------------------------- the judge's own reply
def _notes(n):
    from ekg.core import SourceLocus
    return [Node(node_id=f"d_x:n{i}", tier=Tier.PRIMARY, type="t", body=f"fact {i}",
                 source_provenance=SourceLocus(doc_id="d_x", page=1)) for i in range(n)]


def test_the_judge_is_told_its_task_in_the_message(monkeypatch):
    seen = {}

    def fake(prompt, **_):
        seen["prompt"] = prompt
        return json.dumps({"claims": [{"proposition": "p", "support_note_ids": ["d_x:n0"]}],
                           "contradictions": []})

    monkeypatch.setattr(judge_mod, "call_claude", fake)
    ClaudeClaimJudge().judge(_notes(1))
    head = seen["prompt"].split("Notes:")[0]
    assert "into claims" in head and "JSON" in head and "single note" in head


@pytest.mark.parametrize("cited,expect", [
    ([0, 2], ["d_x:n0", "d_x:n2"]),        # 0-based positions
    ([1, 3], ["d_x:n1", "d_x:n3"]),        # 0-based: 3 < len, so not 1-based
    ([3], ["d_x:n3"]),
    ([1, 4], ["d_x:n0", "d_x:n3"]),        # runs up to len(ids) = 4 -> 1-based
    ([9], ["9"]),                          # outside the list: matches nothing
    (["d_x:n1", 0], ["d_x:n1", "d_x:n0"]),
])
def test_notes_cited_by_position_are_mapped_to_their_ids(monkeypatch, cited, expect):
    monkeypatch.setattr(judge_mod, "call_claude", lambda *a, **k: json.dumps(
        {"claims": [{"proposition": "p", "support_note_ids": cited}], "contradictions": []}))
    j = ClaudeClaimJudge().judge(_notes(4))
    assert j.claims[0].support_note_ids == expect


@pytest.mark.parametrize("pairs,expect", [
    ([[0, 1]], [(0, 1)]),
    ([["d_x:n0", "d_x:n1"]], [(0, 1)]),            # notes instead of claims: mapped
    ([["d_x:n0", "d_x:n9"]], []),                  # a note no claim cites: dropped
    ([[0], "x", [True, 1], {"a": 1}], []),         # unreadable entries: dropped
])
def test_a_bad_contradiction_entry_costs_only_itself(monkeypatch, pairs, expect):
    monkeypatch.setattr(judge_mod, "call_claude", lambda *a, **k: json.dumps({
        "claims": [{"proposition": "a", "support_note_ids": ["d_x:n0"]},
                   {"proposition": "b", "support_note_ids": ["d_x:n1"]}],
        "contradictions": pairs}))
    j = ClaudeClaimJudge().judge(_notes(2))
    assert len(j.claims) == 2, "the claims survive a bad contradiction entry"
    assert j.contradictions == expect
