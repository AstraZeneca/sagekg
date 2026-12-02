"""Copies of one file are one work: the store marks them, a claim counts them once, an answer lists
them on one line, the report counts distinct files, and lint reports them. Nothing is merged or
deleted: every copy keeps its own record and notes."""

from __future__ import annotations

import io

from ekg.claims import ClaimsStage
from ekg.claims.judge import ClaimSpec, ClusterJudgment
from ekg.claims.stage import _copies_once
from ekg.core import (DocFormat, DomainProfile, Entity, EntityRef, Node, ResolutionMethod, Source,
                      SourceLocus, Tier, work_id_of)
from ekg.store.sqlite_store import SqliteStore

_EMPTY_SHA1 = "sha1:da39a3ee5e6b4b0d3255bfef95601890afd80709"


def _src(doc, h, fmt=DocFormat.PDF, url=None):
    return Source(doc_id=doc, filename=f"{doc}.pdf", rel_path=f"folder/{doc}.pdf", content_hash=h,
                  format=fmt, source_url=url)


def test_a_work_is_identical_bytes_of_one_format_and_never_a_placeholder_or_empty():
    assert work_id_of("pdf", "sha1:abc") == "w_pdf:sha1:abc"
    assert work_id_of("txt", "sha1:abc") != work_id_of("pdf", "sha1:abc")
    for h in (None, "", "rclone:120:2024-01-01T00:00:00Z", _EMPTY_SHA1,
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
              "md5:d41d8cd98f00b204e9800998ecf8427e"):
        assert work_id_of("pdf", h) is None, h


def test_the_store_sets_the_work_on_every_write_whatever_the_caller_says(store):
    s = _src("d1", "sha1:aaa").model_copy(update={"work_id": "something else"})
    store.add_source(s)
    assert store.get_source("d1").work_id == "w_pdf:sha1:aaa"
    store.add_source(_src("d2", "sha1:aaa"))
    store.add_source(_src("d3", _EMPTY_SHA1))
    assert store.copies_of("w_pdf:sha1:aaa") == ["d1", "d2"]
    assert store.get_source("d3").work_id is None
    buf = io.StringIO()
    store.dump(buf)
    buf.seek(0)
    other = SqliteStore(":memory:")
    other.load(buf)
    assert other.get_source("d2").work_id == "w_pdf:sha1:aaa"


def test_an_older_store_gets_its_works_when_it_opens(tmp_path):
    p = tmp_path / "old.sqlite"
    s = SqliteStore(p)
    s.add_source(_src("d1", "sha1:aaa"))
    s.add_source(_src("d2", "sha1:aaa"))
    s._conn.execute("DROP INDEX IF EXISTS ix_sources_work")
    s._conn.execute("ALTER TABLE sources DROP COLUMN work_id")
    s._conn.commit()
    s.close()
    s = SqliteStore(p)
    assert s.copies_of("w_pdf:sha1:aaa") == ["d1", "d2"]
    s.close()


def test_support_counts_a_works_copies_once():
    per_doc = {"a": 2, "b": 3, "c": 1}
    assert _copies_once(6, per_doc, {}) == 6                          # no copies: unchanged
    assert _copies_once(6, per_doc, {"a": "w", "b": "w"}) == 4        # a,b one work: keep b's 3
    assert _copies_once(6, per_doc, {"a": "w", "b": "w", "c": "w"}) == 3


class _OneClaim:
    def judge(self, notes):
        return ClusterJudgment(claims=[ClaimSpec(proposition="X is 5.", support_note_ids=[n.node_id for n in notes])],
                               contradictions=[])


def _claim_confidence(store, docs_hashes):
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="E1"))
    for i, (doc, h) in enumerate(docs_hashes):
        store.add_source(_src(doc, h))
        store.add_nodes([Node(node_id=f"{doc}:n0", tier=Tier.PRIMARY, type="t", title="t", body="X is 5.",
                              entity_refs=[EntityRef(surface="E1", entity_type="trial", entity_id="e1",
                                                     resolution=ResolutionMethod.ALIAS)],
                              source_provenance=SourceLocus(doc_id=doc, page=1))])
    ClaimsStage(store, DomainProfile(name="t", version="v1", entity_types=("trial",)), judge=_OneClaim()).run()
    (claim,) = store.query(tier=Tier.DERIVED.value, type="claim")
    return claim.confidence.value


def test_three_copies_of_one_file_are_one_source_not_three(store, tmp_path):
    assert _claim_confidence(store, [("d1", "sha1:aaa"), ("d2", "sha1:aaa"), ("d3", "sha1:aaa")]) == "low"
    other = SqliteStore(tmp_path / "b.sqlite")
    assert _claim_confidence(other, [("d1", "sha1:aaa"), ("d2", "sha1:bbb"), ("d3", "sha1:ccc")]) == "high"
    other.close()


def test_an_answer_lists_a_files_copies_on_one_line(store):
    from ekg.query.query import _sources_footer
    for d in ("d1", "d2", "d3"):
        store.add_source(_src(d, "sha1:aaa", url=f"https://x/{d}"))
    store.add_source(_src("d9", "sha1:zzz", url="https://x/d9"))
    used = [Node(node_id=f"{d}:n0", tier=Tier.PRIMARY, type="t", title="t", body="b",
                 source_provenance=SourceLocus(doc_id=d, page=p)) for d, p in (("d1", 1), ("d2", 2), ("d9", 1))]
    text = _sources_footer(store, used)
    assert "from 2 document(s)" in text
    assert "[d1] (p. 1, 2) <https://x/d1> · 3 copies" in text
    assert "also at <https://x/d2>, <https://x/d3>" in text


def test_the_report_counts_distinct_files_and_lint_reports_copies(store):
    from ekg.lint.stage import _duplicate_sources
    from ekg.report.gather import documents
    store.add_source(_src("d1", "sha1:aaa"))
    store.add_source(_src("d2", "sha1:aaa"))
    store.add_source(_src("d3", "sha1:bbb"))
    assert documents(store)["distinct"] == 2
    assert _duplicate_sources(store) == (1, 2, 0)


def test_an_answer_lists_only_what_it_cites(store):
    from ekg.core import EdgeType
    from ekg.core.models import Edge
    from ekg.query.query import _cited, _cited_footer
    for d in ("d1", "d2", "d3", "d4", "d5", "d6"):
        store.add_source(_src(d, f"sha1:{d}", url=f"https://x/{d}"))
    notes = [Node(node_id=f"{d}:n0", tier=Tier.PRIMARY, type="t", title="t", body="b",
                  source_provenance=SourceLocus(doc_id=d, page=1)) for d in ("d1", "d2", "d3", "d4", "d5", "d6")]
    store.add_nodes(notes)
    claim = Node(node_id="c1", tier=Tier.DERIVED, type="claim", title="c", body="X is 5.", proposition="X is 5.")
    store.add_nodes([claim])
    store.add_edges([Edge(type=EdgeType.DERIVED_FROM, src="c1", dst=n.node_id) for n in notes[1:]])
    assert _cited("A [2] and [1], again [2]; [9] is out of range.", 3) == [2, 1]
    text = _cited_footer(store, [(1, notes[0]), (2, claim)], notes, flagged={2})
    assert "[1] note d1.pdf [d1] (p. 1) <https://x/d1>" in text
    assert '[2] claim "X is 5." · 4 of 5 supporting document(s):' in text   # top 4 of the claim's 5
    assert "⚠ figures not found in its source" in text
    assert "rests on 6 note(s) from 6 document(s)" in text
