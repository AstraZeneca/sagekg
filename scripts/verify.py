"""End-to-end verification harness.

Runs the full pipeline on a generated ~50-doc corpus with deterministic fake LLM
calls, so no `claude` subprocess is invoked while the same code paths run.
Prints PASS/FAIL per check and per-stage timings.
"""

from __future__ import annotations

import io
import re
import time
from pathlib import Path
from tempfile import mkdtemp

from ekg.core import (
    Authority,
    DocFormat,
    EdgeType,
    Source,
    SourceLocus,
    Node,
    Tier,
    EntityRef,
    ResolutionMethod,
)
from ekg.orchestrate import (Project, run_claims, run_decode, run_generate, run_ingest,
                             run_resolve)
from ekg.query import answer, apply_correction, is_answer_stale, answer_node_id
from ekg.store import SqliteStore

_RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _RESULTS.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


class VerifyExtractLLM:
    """Deterministic: parse a TRIAL id + HR out of the document, emit one note."""

    def extract(self, system: str, prompt: str, *, tier: str) -> str:
        import json

        m = re.search(r"(TRIAL-\d+)", prompt)
        hr = re.search(r"HR\s+([\d.]+)", prompt)
        if not m:
            return json.dumps({"notes": []})
        body = f"{m.group(1)} overall-survival HR {hr.group(1) if hr else 'NR'}."
        return json.dumps({"notes": [{"body": body, "note_type": "trial_result", "page": 1,
                                      "entity_refs": [{"surface": m.group(1), "entity_type": "trial"}]}]})


def build_corpus(src: Path) -> None:
    # 20 trials; several appear in 2-3 docs (dedup). All posters.
    n = 0
    for t in range(1, 21):
        copies = 1 + (t % 3)
        for c in range(copies):
            (src / f"KEYNOTE-{t}-{c}-poster.md").write_text(
                f"TRIAL-{t} forest plot. hazard ratio HR 0.5{t % 9}.", encoding="utf-8"
            )
            n += 1
    # pad to ~50, reusing trial ids 1..20 (still only 20 distinct trials)
    while n < 50:
        t = (n % 20) + 1
        (src / f"KEYNOTE-pad{n}-poster.md").write_text(f"TRIAL-{t} HR 0.60.", encoding="utf-8")
        n += 1


def v2_smoke():
    print("\nV2 — end-to-end smoke (~50 docs):")
    src = Path(mkdtemp()) / "source"
    src.mkdir(parents=True)
    build_corpus(src)
    docs = list(src.glob("*.md"))
    proj = Project(name="v", sources_dir=src, data_dir=src.parent / "data", profile_name="pharma")
    store = SqliteStore(":memory:")

    timings = {}
    t0 = time.perf_counter()
    run_decode(proj, workers=1, store=store)            # decode commits the text; ingest loads it
    timings["decode"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    rep = run_ingest(proj, extract_llm=VerifyExtractLLM(), workers=1, store=store)
    timings["ingest"] = time.perf_counter() - t0
    t0 = time.perf_counter(); run_resolve(proj, store=store); timings["resolve"] = time.perf_counter() - t0
    t0 = time.perf_counter(); run_claims(proj, store=store); timings["claims"] = time.perf_counter() - t0
    t0 = time.perf_counter(); run_generate(proj, store=store); timings["generate"] = time.perf_counter() - t0

    notes = store.query(tier="primary")
    entities = store.list_entities()
    pages = store.query(tier=Tier.DERIVED.value, type="page")
    check("corpus ingested", rep.ok == len(docs), f"{rep.coverage()} of {len(docs)} docs")
    check("store populated", len(notes) > 0 and len(pages) > 0, f"{len(notes)} notes, {len(entities)} entities, {len(pages)} pages")
    # known duplicate trial collapses to one entity
    trial_ids = {e.entity_id for e in entities if e.type == "trial"}
    check("duplicate trial collapses to one entity", len(trial_ids) == 20, f"{len(trial_ids)} trial entities for 20 trials")
    # a page that came from >1 doc is cited prose (not a dump): contains its trial + a confidence tag
    sample = pages[0]
    check("pages are cited prose (confidence tags), not dumps",
          "[" in sample.body and sample.type == "page", sample.body.splitlines()[0])
    print("  timings(s): " + ", ".join(f"{k}={v:.3f}" for k, v in timings.items()))
    return proj, store


def v3_backend_swap(store):
    print("\nV3 — backend-swap (dump → load → identical results):")
    buf = io.StringIO(); store.dump(buf); buf.seek(0)
    fresh = SqliteStore(":memory:"); fresh.load(buf)
    # Full result set (limit above the corpus size) so the equality test is not an
    # artifact of LIMIT truncating equal-score ties.
    q = "survival"
    a = sorted((h.node.node_id, round(h.score, 4)) for h in store.search(q, limit=500))
    b = sorted((h.node.node_id, round(h.score, 4)) for h in fresh.search(q, limit=500))
    check("search results identical after dump/load", a == b, f"{len(a)} hits")
    e0 = store.list_entities()[0].entity_id
    check("entity gather identical after dump/load",
          {n.node_id for n in store.get_nodes_for_entity(e0)} == {n.node_id for n in fresh.get_nodes_for_entity(e0)})


def v4_compounding(proj, store):
    print("\nV4 — compounding loop:")
    q = "What is the TRIAL-1 hazard ratio?"
    answer(proj, q, store=store, file_back=True)
    aid = answer_node_id(q)
    anode = store.get_node(aid)
    prov = store.get_edges(src=aid, type=EdgeType.DERIVED_FROM)
    prov_endpoints = [store.get_node(e.dst) for e in prov]
    check("answer filed back as derived prose with provenance, to primary notes",
          anode is not None and anode.tier.value == "derived" and len(prov) > 0
          and all(n is not None and n.tier.value == "primary" for n in prov_endpoints),
          f"{len(prov)} provenance edges")
    # Correct a primary note the answer actually cites -> it must go stale directly.
    note = next(n for n in prov_endpoints if n is not None and n.tier.value == "primary")
    apply_correction(store, note.node_id, note.body + " (corrected)")
    check("editing a cited primary note marks derived answer stale", is_answer_stale(store, store.get_node(aid)))


def v5_evidence():
    print("\nV5 — evidence (agreement / contradiction / supersedence):")
    from datetime import date
    from ekg.profiles import get_profile
    from ekg.claims import ClaimsStage
    from ekg.core import DatePrecision, DateRole, DateSource, Entity, Ordinal, TemporalValue

    store = SqliteStore(":memory:")
    prof = get_profile("pharma")
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))

    def note(nid, doc, body, auth, d):
        store.add_source(Source(doc_id=doc, filename=doc, rel_path=doc, content_hash=doc,
                                format=DocFormat.PDF, doc_date=d, authority=auth,
                                # claims gates supersession on `valid_time`, not `doc_date`
                                valid_time=TemporalValue(start=d, precision=DatePrecision.DAY,
                                                         role=DateRole.UPDATED_AT,
                                                         source=DateSource.CONTENT,
                                                         confidence=Ordinal.HIGH)))
        store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", body=body,
                              entity_refs=[EntityRef(surface="TRIAL-1", entity_type="trial",
                                                     entity_id="e1", resolution=ResolutionMethod.ALIAS)],
                              source_provenance=SourceLocus(doc_id=doc, page=1))])

    note("N1", "A", "TRIAL-1 OS HR 0.58.", Authority.LOW, date(2024, 1, 1))
    note("N2", "B", "TRIAL-1 OS HR 0.58.", Authority.LOW, date(2024, 2, 1))
    note("N3", "C", "TRIAL-1 OS HR 0.71.", Authority.LOW, date(2024, 3, 1))  # disagrees
    ClaimsStage(store, prof).run(["e1"])
    claims = store.get_nodes_for_entity("e1", tier="derived", type="claim")
    contested = any(c.contested for c in claims)
    check("two agree + one disagrees -> one contested claim pair",
          len(claims) == 2 and contested and len(store.get_edges(type=EdgeType.CONTRADICTS)) >= 1)

    old_conf = {("0.58" in c.proposition): c.confidence.value for c in claims}
    note("N4", "D", "TRIAL-1 OS HR 0.71.", Authority.HIGH, date(2026, 1, 1))  # newer + high authority
    ClaimsStage(store, prof).run(["e1"])
    claims2 = {("0.58" in c.proposition): c for c in store.get_nodes_for_entity("e1", tier="derived", type="claim")}
    sup = store.get_edges(type=EdgeType.SUPERSEDES)
    rank = {"low": 0, "medium": 1, "high": 2}
    dropped = rank[claims2[True].confidence.value] < rank[claims2[False].confidence.value]
    check("newer high-authority supersedes + shifts confidence",
          len(sup) >= 1 and dropped,
          f"0.58 conf {old_conf.get(True)}→{claims2[True].confidence.value}, supersede edges {len(sup)}")


def v6_resilience():
    print("\nV6 — resilience (corrupt doc quarantines; journal wipe is a no-op):")
    src = Path(mkdtemp()) / "source"; src.mkdir(parents=True)
    (src / "KEYNOTE-1-poster.md").write_text("TRIAL-1 HR 0.58.")
    (src / "KEYNOTE-2-poster.md").write_text("TRIAL-2 HR 0.71.")
    (src / "corrupt.pdf").write_bytes(b"%PDF not really a pdf \x00\x01 garbage")  # corrupt
    (src / "unclassifiable.md").write_text("lorem ipsum dolor sit amet")
    proj = Project(name="v6", sources_dir=src, data_dir=src.parent / "d", profile_name="pharma")
    store = SqliteStore(":memory:")
    # the corrupt doc fails where the decoding happens (decode); the unclassifiable one where the
    # domain is read (ingest) — one failure per stage, neither crashing the pass
    dec = run_decode(proj, workers=1, store=store)
    check("a corrupt doc quarantines in decode without crashing",
          dec.ok == 3 and dec.quarantined == 1, dec.coverage())
    rep = run_ingest(proj, extract_llm=VerifyExtractLLM(), workers=1, store=store)
    check("an unclassifiable doc quarantines in ingest without crashing",
          rep.ok == 2 and rep.quarantined == 1, rep.coverage())
    check("coverage reports reasons (never silent)",
          len(dec.by_reason) >= 1 and len(rep.by_reason) >= 1,
          f"decode {dec.by_reason}, ingest {rep.by_reason}")

    store._conn.execute("DELETE FROM journal"); store._conn.commit()
    rep2 = run_decode(proj, workers=1, store=store)
    rep3 = run_ingest(proj, extract_llm=VerifyExtractLLM(), workers=1, store=store)
    check("journal wipe -> no work repeats (store is the truth)",
          rep2.ok == 0 and rep3.ok == 0 and rep3.skipped == 2,
          f"decode {rep2.coverage()}; ingest {rep3.coverage()}")


def main() -> int:
    proj, store = v2_smoke()
    v3_backend_swap(store)
    v4_compounding(proj, store)
    v5_evidence()
    v6_resilience()
    passed = sum(1 for _, ok, _ in _RESULTS if ok)
    print(f"\n{'=' * 60}\nVERIFICATION: {passed}/{len(_RESULTS)} checks passed")
    return 0 if passed == len(_RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
