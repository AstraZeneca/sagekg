"""A document and its own later version, shaped as the pipeline emits them.

Unlike the hand-built fixtures in `test_lineage.py`, this fixture keeps three properties of real
pipeline output:

  * the trial is named differently in each version, so it exists as separate entities and claims
    shard by entity;
  * the endpoint note ("The primary endpoint is overall survival") names no trial, because the
    sentence refers to it by back-reference;
  * so the two endpoint claims never share a shard, and the judge is never asked about the pair
    unless the revision pass compares across entities.
"""

from __future__ import annotations

from datetime import date

import pytest

from ekg.claims import ClaimsStage
from ekg.core import (
    Authority,
    DatePrecision,
    DateRole,
    DateSource,
    DocFormat,
    DomainProfile,
    EdgeType,
    Entity,
    EntityRef,
    Node,
    Ordinal,
    ResolutionMethod,
    Source,
    SourceLocus,
    TemporalValue,
    Tier,
)
from ekg.harmonize.blocking import block, entity_facts
from ekg.lineage import resolve_lineage

_TRIAL_LONG = "A Randomised, Double-Blind, Phase 3 Study of Volnaratinib in Advanced Solid Tumours"
_TRIAL_SHORT = "VOL-301"
_TRIAL_HEAD = "Volnaratinib in Previously Treated Advanced Solid Tumours (VOL-301)"

# The registry record at two versions. Wording is near-identical apart from the two values that
# changed, which is what the lineage signals measure.
_OLD = [
    ("n1", "trial_registration", "The primary endpoint is overall survival, defined as the time from "
     "randomisation to death from any cause, measured up to forty-eight months.",
     [("overall survival", "endpoint", "e_endpoint_os")]),
    ("n2", "trial_registration", "VOL-301 is a randomised double-blind phase 3 study of volnaratinib "
     "in adults with advanced solid tumours, sponsored by the trial registry record.",
     [(_TRIAL_LONG, "trial", "e_trial_long")]),
    ("n3", "dosing", "Volnaratinib is administered at a dose of 300 mg once daily, orally, in "
     "continuous twenty-eight-day cycles until disease progression.",
     [("volnaratinib", "asset", "e_asset_vol")]),
    ("n7", "trial_registration", "VOL-301 enrols adults with advanced solid tumours and is "
     "sponsored by Volnara Therapeutics at sites in Europe and North America.",
     [("advanced solid tumours", "indication", "e_ind_solid"),
      ("Volnara Therapeutics", "sponsor", "e_spon_volnara")]),
]
_NEW = [
    # The head note: the later version declares its subject under a third name.
    ("n0", "status_change", "Trial overview: Volnaratinib in Previously Treated Advanced Solid "
     "Tumours (VOL-301) is recruiting adults at sites in Europe and North America.",
     [(_TRIAL_HEAD, "trial", "e_trial_head")]),
    ("n4", "trial_registration", "The primary endpoint for the trial is progression-free survival, "
     "assessed by blinded independent central review, measured up to thirty-six months.",
     [(_TRIAL_SHORT, "trial", "e_trial_short"), ("progression-free survival", "endpoint",
                                                 "e_endpoint_pfs")]),
    ("n5", "trial_registration", "VOL-301 is a randomised double-blind phase 3 study of volnaratinib "
     "in adults with advanced solid tumours, sponsored by the trial registry record.",
     [(_TRIAL_SHORT, "trial", "e_trial_short")]),
    ("n6", "dosing", "Volnaratinib is administered at a dose of 200 mg once daily, orally, in "
     "continuous twenty-eight-day cycles until disease progression.",
     [("volnaratinib", "asset", "e_asset_vol")]),
    ("n7", "trial_registration", "VOL-301 enrols adults with advanced solid tumours and is "
     "sponsored by Volnara Therapeutics at sites in Europe and North America.",
     [("advanced solid tumours", "indication", "e_ind_solid"),
      ("Volnara Therapeutics", "sponsor", "e_spon_volnara")]),
]


class _PlainJudge:
    """One claim per note, no contradiction, and a deterministic per-pair revision verdict.

    The verdict is REPLACES when both sentences name the same slot ("primary endpoint"), as the
    real prompt asks (`judge._REVISION_SYSTEM`). The test checks that the pair reaches the judge."""

    def judge(self, notes):
        from ekg.claims.judge import ClaimSpec, ClusterJudgment
        return ClusterJudgment(
            claims=[ClaimSpec(proposition=n.body, support_note_ids=[n.node_id]) for n in notes],
            contradictions=[])

    def revision_verdicts(self, pairs):
        out = []
        for p in pairs:
            same_slot = "primary endpoint" in p.older.lower() and "primary endpoint" in p.newer.lower()
            out.append(("REPLACES", "both state the trial's primary endpoint") if same_slot
                       else ("DIFFERENT_ASPECT", "the two statements fill different slots"))
        return out


def _profile() -> DomainProfile:
    return DomainProfile(name="registry", version="v1",
                         entity_types=("trial", "asset", "endpoint", "indication", "sponsor"))


def _load(store) -> None:
    for eid, etype, name in (("e_endpoint_os", "endpoint", "Overall Survival"),
                             ("e_endpoint_pfs", "endpoint", "Progression-Free Survival"),
                             ("e_asset_vol", "asset", "Volnaratinib"),
                             ("e_ind_solid", "indication", "Advanced Solid Tumours"),
                             ("e_spon_volnara", "sponsor", "Volnara Therapeutics"),
                             ("e_trial_long", "trial", _TRIAL_LONG),
                             ("e_trial_short", "trial", _TRIAL_SHORT),
                             ("e_trial_head", "trial", _TRIAL_HEAD)):
        store.upsert_entity(Entity(entity_id=eid, type=etype, canonical_name=name))
    for doc, d, notes in (("older", date(2019, 3, 14), _OLD), ("newer", date(2021, 6, 2), _NEW)):
        store.add_source(Source(
            doc_id=doc, filename=f"{doc}.txt", rel_path=f"{doc}.txt", content_hash=doc,
            format=DocFormat.TXT, doc_date=d, authority=Authority.MEDIUM,
            valid_time=TemporalValue(start=d, precision=DatePrecision.DAY, role=DateRole.UPDATED_AT,
                                     source=DateSource.CONTENT, confidence=Ordinal.HIGH)))
        for nid, ntype, body, refs in notes:
            store.add_nodes([Node(
                node_id=f"{doc}:{nid}", tier=Tier.PRIMARY, type=ntype, title=body[:40], body=body,
                entity_refs=[EntityRef(surface=s, entity_type=t, entity_id=e,
                                       resolution=ResolutionMethod.ALIAS) for s, t, e in refs],
                source_provenance=SourceLocus(doc_id=doc, page=1))])


def test_two_names_of_one_trial_are_proposed_as_one_cluster(store):
    """Blocking proposes `VOL-301` and `… (VOL-301)` as a candidate pair.

    The long-title name repeats no identifier, so nothing lexical joins it to `VOL-301`; that is
    why the revision comparison cannot depend on entity identity (see the next test)."""
    _load(store)
    clusters = block(entity_facts(store))
    trial_clusters = [{e["id"] for e in c} for c in clusters if all(e["type"] == "trial" for e in c)]
    assert {"e_trial_short", "e_trial_head"} in trial_clusters
    assert not any("e_trial_long" in c for c in trial_clusters), \
        "a name sharing no identifier must not be pulled in by this signal"


def test_the_revised_endpoint_is_superseded_end_to_end(store):
    """The two statements of the primary endpoint leave a `supersedes` edge whose provenance
    states the basis.

    The corpus-scope revision pass (`_revision_sweep`) pairs claims by document relation, not by
    entity identity, so no entity merge is needed."""
    _load(store)
    assert resolve_lineage(store, use_llm=False), "the two versions were not recognized as one record"
    ClaimsStage(store, _profile(), judge=_PlainJudge()).run()
    sup = store.get_edges(type=EdgeType.SUPERSEDES)
    endpoint = [e for e in sup
                if "survival" in (store.get_node(e.dst).proposition or "").lower()
                and "primary" in (store.get_node(e.dst).proposition or "").lower()]
    assert endpoint, "no supersedes edge over the two statements of the primary endpoint"
    assert "progression-free" in store.get_node(endpoint[0].src).proposition.lower()
    assert endpoint[0].provenance, "a supersession must carry its basis"
