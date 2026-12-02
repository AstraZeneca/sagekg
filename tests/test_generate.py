"""Sharded generation: two entities, no write overlap; mega tree-reduce bound."""

from __future__ import annotations

from ekg.core import Confidence, EdgeType, Entity, EntityRef, Node, ResolutionMethod, Tier
from ekg.generate import PageGenerator, SimplePageLLM


def _claim(store, cid, eid, prop):
    store.add_nodes([Node(node_id=cid, tier=Tier.DERIVED, type="claim", proposition=prop, body=prop,
                          confidence=Confidence.MEDIUM,
                          entity_refs=[EntityRef(surface="x", entity_type="trial", entity_id=eid,
                                                 resolution=ResolutionMethod.ALIAS)])])


def test_two_entities_generate_without_overlap(store, oncology):
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    store.upsert_entity(Entity(entity_id="e2", type="trial", canonical_name="TRIAL-2"))
    _claim(store, "c1", "e1", "TRIAL-1 OS HR 0.58.")
    _claim(store, "c2", "e2", "TRIAL-2 OS HR 0.71.")
    PageGenerator(store, oncology).generate(["e1", "e2"])
    p1, p2 = store.get_node("page_e1"), store.get_node("page_e2")
    # Each page has exactly one writer — no cross-contamination.
    assert "0.58" in p1.body and "0.71" not in p1.body
    assert "0.71" in p2.body and "0.58" not in p2.body
    assert sorted(e.dst for e in store.get_edges(src="page_e1")) == ["c1"]


def test_mega_entity_tree_reduce_is_bounded(store, oncology):
    store.upsert_entity(Entity(entity_id="e_big", type="indication", canonical_name="NSCLC"))
    for i in range(900):
        _claim(store, f"k{i}", "e_big", f"fact {i} value {i}.")
    gen = PageGenerator(store, oncology, llm=SimplePageLLM(max_pieces=50), mega_threshold=100)
    page = gen.generate_for_entity("e_big")
    assert page.body.count("\n") <= 60  # bounded despite 900 claims


class _RecordingPageLLM:
    """A non-truncating synthesizer that records the widest call it saw.

    It compresses each call to a short string, so any bound on width comes from the reducer
    recursing."""

    def __init__(self) -> None:
        self.max_width = 0

    def synthesize(self, entity_name: str, pieces: list[str]) -> str:
        self.max_width = max(self.max_width, len(pieces))
        return f"{entity_name}:{len(pieces)}"  # compresses any input to one piece


def test_tree_reduce_never_exceeds_branching_factor(store, oncology):
    # >> mega^2 claims: a single-level reduce would hand the final call
    # (250 partials) more than `mega` pieces. Recursion keeps every
    # synthesis call within the branching factor.
    rec = _RecordingPageLLM()
    gen = PageGenerator(store, oncology, llm=rec, mega_threshold=100)
    gen._synthesize("NSCLC", [f"piece {i}" for i in range(25_000)])
    assert rec.max_width <= 100  # no synthesis ever sees more than `mega` pieces


def test_parallel_generate_matches_serial(tmp_path, oncology):
    """Parallel generate (workers>1) produces the same pages as serial; a rerun is a no-op.
    Uses a file store because workers reopen it by path."""
    from ekg.store import SqliteStore
    from ekg.core import Entity

    def build(db):
        s = SqliteStore(db)
        for i in range(6):
            s.upsert_entity(Entity(entity_id=f"e{i}", type="trial", canonical_name=f"TRIAL-{i}"))
            _claim(s, f"c{i}a", f"e{i}", f"TRIAL-{i} OS HR 0.5{i}.")
            _claim(s, f"c{i}b", f"e{i}", f"TRIAL-{i} PFS {i}.0 mo.")
        return s

    ser = build(str(tmp_path / "ser.sqlite"))
    par = build(str(tmp_path / "par.sqlite"))
    ids = [f"e{i}" for i in range(6)]

    rs = PageGenerator(ser, oncology).generate(ids, workers=1)
    rp = PageGenerator(par, oncology).generate(ids, workers=4)

    assert rs.generated == rp.generated == 6 and rs.skipped == rp.skipped == 0
    for i in range(6):
        ps = ser.get_node(f"page_e{i}"); pp = par.get_node(f"page_e{i}")
        assert ps.body == pp.body, f"e{i} body differs serial vs parallel"
        assert sorted(e.dst for e in ser.get_edges(src=f"page_e{i}")) == \
               sorted(e.dst for e in par.get_edges(src=f"page_e{i}"))
    # second parallel run = full no-op (all fresh)
    r2 = PageGenerator(par, oncology).generate(ids, workers=4)
    assert r2.skipped == 6 and r2.generated == 0


def test_the_page_prompt_is_read_at_import_so_it_cannot_be_swept_away():
    """`prompts/generate/page.md` exists and is the prompt `generator.py` reads at import.

    It is the domain-agnostic page-synthesis prompt; profile-generated extraction prompts do not
    replace it, and removing it breaks `import ekg.generate`.
    """
    import importlib
    from pathlib import Path

    import ekg.generate.generator as gen

    page = Path(gen.__file__).resolve().parents[2] / "prompts" / "generate" / "page.md"
    assert page.is_file(), f"{page} is gone — `import ekg.generate` cannot work without it"
    assert gen._PROMPT and gen._PROMPT == page.read_text(encoding="utf-8").strip()
    importlib.reload(gen)  # the import-time read, exercised rather than assumed


class _Pieces:
    """Records the claim lines each synthesis call is given."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def synthesize(self, entity_name: str, pieces: list[str]) -> str:
        self.calls.append(list(pieces))
        return "page"


def _sourced(store, cid, eid, prop, docs, confidence=Confidence.MEDIUM):
    """A claim on `eid` resting on one note in each of `docs` ({doc_id: year})."""
    from datetime import date

    from ekg.core import (Authority, DatePrecision, DateRole, DateSource, DocFormat, Edge, EdgeType,
                          Ordinal, Source, SourceLocus, Strength, TemporalValue)
    for doc, year in docs.items():
        if store.get_source(doc) is None:
            d = date(year, 1, 1)
            store.add_source(Source(
                doc_id=doc, filename=f"{doc}.txt", rel_path=f"{doc}.txt", content_hash=doc,
                format=DocFormat.TXT, authority=Authority.MEDIUM,
                valid_time=TemporalValue(start=d, precision=DatePrecision.YEAR,
                                         role=DateRole.UPDATED_AT, source=DateSource.CONTENT,
                                         confidence=Ordinal.HIGH)))
        store.add_nodes([Node(node_id=f"{doc}:{cid}", tier=Tier.PRIMARY, type="note", body=prop,
                              source_provenance=SourceLocus(doc_id=doc))])
    store.add_nodes([Node(node_id=cid, tier=Tier.DERIVED, type="claim", proposition=prop, body=prop,
                          confidence=confidence,
                          entity_refs=[EntityRef(surface="x", entity_type="trial", entity_id=eid,
                                                 resolution=ResolutionMethod.ALIAS)])])
    store.add_edges([Edge(type=EdgeType.DERIVED_FROM, src=cid, dst=f"{doc}:{cid}",
                          strength=Strength.MEDIUM) for doc in docs])


def test_each_claim_line_carries_its_evidence(store, oncology):
    from ekg.core import Edge, EdgeType, Strength
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    _sourced(store, "cA", "e1", "TRIAL-1 enrols 300.", {"D1": 2019, "D2": 2021}, Confidence.HIGH)
    _sourced(store, "cB", "e1", "TRIAL-1 enrols 200.", {"D0": 2017})
    store.add_edges([Edge(type=EdgeType.SUPERSEDES, src="cA", dst="cB", strength=Strength.HIGH)])
    llm = _Pieces()
    PageGenerator(store, oncology, llm=llm).generate(["e1"])
    # current first; each side of the supersession names the other, with its date
    assert llm.calls[0] == [
        "[high confidence; replaced \"TRIAL-1 enrols 200.\" (stated 2017-01-01); 2 source documents, "
        "2019–2021, latest 2021-01-01] TRIAL-1 enrols 300.",
        "[medium confidence; superseded by \"TRIAL-1 enrols 300.\" (stated 2021-01-01); 1 source "
        "document, 2017, latest 2017-01-01] TRIAL-1 enrols 200.",
    ]


def test_a_single_claim_is_its_own_page(store, oncology):
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    _sourced(store, "cA", "e1", "TRIAL-1 is recruiting.", {"D1": 2020})
    llm = _Pieces()
    PageGenerator(store, oncology, llm=llm).generate(["e1"])
    assert llm.calls == []
    assert store.get_node("page_e1").body == \
        "TRIAL-1 is recruiting.\n\nEvidence: medium confidence; 1 source document, 2020, latest 2020-01-01."


def test_a_statement_restated_across_revisions_counts_as_one_source(store, oncology):
    from ekg.core import SourceLineage
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    _sourced(store, "cA", "e1", "TRIAL-1 is recruiting.", {"V1": 2019, "V2": 2021})
    store.put_source_lineage(SourceLineage(new_doc_id="V2", old_doc_id="V1", relation="revises"))
    PageGenerator(store, oncology, llm=_Pieces()).generate(["e1"])
    assert "1 source document (2 counting each revision or copy of one record), 2019–2021" in \
        store.get_node("page_e1").body


# ---- declared replacements: a claim only a replaced issue carried is "last seen"
def _declared(store, new, old):
    from ekg.core import LINEAGE_DECLARED, SourceLineage
    store.put_source_lineage(SourceLineage(new_doc_id=new, old_doc_id=old, relation="revises",
                                           method=LINEAGE_DECLARED))


def _drug_x(store):
    """Drug X: one fact only the 2025 issue states, two the 2026 issue states."""
    store.upsert_entity(Entity(entity_id="e1", type="asset", canonical_name="Drug X"))
    _sourced(store, "cOld", "e1", "Drug X has a phase 2 trial in Indication Y.", {"I25": 2025})
    _sourced(store, "cNew", "e1", "Drug X has a phase 3 trial in Indication Z.", {"I26": 2026})
    _sourced(store, "cAlso", "e1", "Drug X is given orally.", {"I26": 2026})


def test_a_last_seen_claim_is_left_out_of_the_synthesis_and_listed_after_it(store, oncology):
    _drug_x(store)
    _declared(store, "I26", "I25")
    llm = _Pieces()
    PageGenerator(store, oncology, llm=llm).generate(["e1"])
    assert len(llm.calls) == 1 and not any("Indication Y" in p for p in llm.calls[0])
    body = store.get_node("page_e1").body
    assert body.startswith("page")
    assert body.endswith("\n\n## Last seen\n\n"
                         "- Last seen in I25.txt, 2025-01-01: Drug X has a phase 2 trial in Indication Y.")


def test_an_entity_whose_claims_are_all_last_seen_needs_no_model_call(store, oncology):
    store.upsert_entity(Entity(entity_id="e1", type="asset", canonical_name="Drug X"))
    _sourced(store, "cOld", "e1", "Drug X has a phase 2 trial in Indication Y.", {"I25": 2025})
    _sourced(store, "cOther", "e2", "Drug Q is given orally.", {"I26": 2026})
    _declared(store, "I26", "I25")
    llm = _Pieces()
    PageGenerator(store, oncology, llm=llm).generate(["e1"])
    assert llm.calls == []
    page = store.get_node("page_e1")
    assert page.body == "## Last seen\n\n- Last seen in I25.txt, 2025-01-01: Drug X has a phase 2 trial in Indication Y."
    assert page.summary == "Last seen in I25.txt, 2025-01-01: Drug X has a phase 2 trial in Indication Y."


def test_a_page_goes_stale_when_a_declaration_lands_or_goes(store, oncology):
    """Each run is a new generator: it reads the declared replacements once."""
    _drug_x(store)

    def run():
        return PageGenerator(store, oncology, llm=_Pieces())
    run().generate(["e1"])
    assert not run().is_stale("e1", store.get_node("page_e1"))
    _declared(store, "I26", "I25")
    assert run().is_stale("e1", store.get_node("page_e1"))
    run().generate(["e1"])
    assert not run().is_stale("e1", store.get_node("page_e1"))
    store.delete_source_lineage("I26", "I25")
    assert run().is_stale("e1", store.get_node("page_e1"))


def test_without_declarations_or_supersessions_no_page_regenerates(store, oncology):
    _drug_x(store)
    gen = PageGenerator(store, oncology, llm=_Pieces())
    gen.generate(["e1"])
    assert all(e.provenance is None for e in store.get_edges(src="page_e1", type=EdgeType.DERIVED_FROM))
    rep = gen.generate(["e1"])
    assert (rep.generated, rep.skipped) == (0, 1)


def test_a_supersession_written_later_makes_the_older_claims_page_stale(store, oncology):
    """The cross-shard sweep adds a `supersedes` edge without changing either claim's version."""
    from ekg.core import Edge, Strength
    _drug_x(store)
    gen = PageGenerator(store, oncology, llm=_Pieces())
    gen.generate(["e1"])
    store.add_edges([Edge(type=EdgeType.SUPERSEDES, src="cNew", dst="cOld", strength=Strength.HIGH)])
    assert gen.is_stale("e1", store.get_node("page_e1"))
    gen.generate(["e1"])
    assert not gen.is_stale("e1", store.get_node("page_e1"))
