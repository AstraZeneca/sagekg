"""Document anchors: a name only a document's names list holds (a title slide, a header), or a
metadata value, picks that document; its best note joins the context with one line saying why."""

from __future__ import annotations

from datetime import date

from ekg.core import Authority, DocFormat, Node, Source, SourceLocus, Tier
from ekg.names import NameMention
from ekg.query import answer
from ekg.query import guardrails as gr
from ekg.query.documents import document_anchor
from ekg.query.query import GuardConfig, SimpleAnswerLLM


def _doc(store, doc_id, *, year=2023, notes=2, metadata=None, body="Response rates improved."):
    store.add_source(Source(doc_id=doc_id, filename=f"{doc_id}.pdf", rel_path=f"{doc_id}.pdf",
                            content_hash=doc_id, format=DocFormat.PDF, doc_date=date(year, 1, 1),
                            authority=Authority.MEDIUM))
    if metadata is not None:
        store.set_source_metadata(doc_id, metadata, "S", "ok")
    store.add_nodes([Node(node_id=f"{doc_id}:n{i}", tier=Tier.PRIMARY, type="other",
                          body=f"{body} Finding {i} of {doc_id}.",
                          source_provenance=SourceLocus(doc_id=doc_id)) for i in range(notes)])


def _names(store, doc_id, *names):
    store.set_inventory(doc_id, content_hash=doc_id, text_hash=None, rel_path=f"{doc_id}.pdf",
                        profile_hash="p", entity_types=["conference"], status="complete",
                        mentions=[NameMention(surface=s, entity_type="conference", canonical_name=s,
                                              relationship=rel, quote=s, year=yr)
                                  for s, rel, yr in names])


def _kb(store, n_filler=40):
    for i in range(n_filler):
        _doc(store, f"F{i}", body="Unrelated dosing statement.")
    _doc(store, "D1", year=2023)
    _names(store, "D1", ("Lung Summit", "direct", 2023))


def _ask(store, project, q):
    tr: dict = {}
    answer(project, q, store=store, trace=tr, limit=4, llm=SimpleAnswerLLM(),
           guard=GuardConfig(l3_verify=False))
    return tr


def test_a_title_slide_name_finds_its_document_with_a_line(store, project):
    _kb(store)
    tr = _ask(store, project, "What was presented at the Lung Summit?")
    assert tr["document_anchor"]["surface"] == "lung summit"
    i = [k for k, nid in enumerate(tr["context_node_ids"]) if nid.startswith("D1:")]
    assert i and tr["contexts"][i[0]].startswith("NAMES: Lung Summit (direct)\n")


def test_no_names_and_no_metadata_leave_the_context_as_it_was(store, project, monkeypatch):
    _kb(store)
    q = "What dosing statement is unrelated?"
    with_anchor = _ask(store, project, q)
    monkeypatch.setattr("ekg.query.query.document_anchor", lambda *a, **k: None)
    without = _ask(store, project, q)
    assert with_anchor["document_anchor"] is None
    assert with_anchor["context_node_ids"] == without["context_node_ids"]
    assert with_anchor["contexts"] == without["contexts"]


def test_the_year_must_match_when_the_question_states_one(store):
    _kb(store)
    assert document_anchor(store, "Lung Summit 2023 results", []).doc_ids == ("D1",)
    assert document_anchor(store, "Lung Summit 2019 results", []) is None


def test_a_name_only_uncertain_documents_carry_is_refused(store):
    _kb(store)
    _doc(store, "D2")
    _names(store, "D2", ("Heart Forum", "uncertain", None))
    assert document_anchor(store, "What did the Heart Forum show?", []) is None


def test_a_sign_bearing_name_meets_its_plain_spelling(store):
    _kb(store)
    _doc(store, "D3")
    _names(store, "D3", ("Cohort HER2-", "mention", None))
    assert document_anchor(store, "What did cohort HER2 show?", []).doc_ids == ("D3",)


def test_an_entity_anchor_keeps_its_words(store):
    _kb(store)
    taken = [gr.Anchor(surface="lung summit", entity_ids=("e",), identifier=False, df=1)]
    assert document_anchor(store, "What was at the Lung Summit?", taken) is None


def test_a_short_or_common_single_word_is_not_an_anchor(store):
    _kb(store)
    _doc(store, "D4")
    _names(store, "D4", ("ASC", "direct", None), ("Unrelated", "direct", None))
    assert document_anchor(store, "What did ASC say?", []) is None            # 3 characters
    assert document_anchor(store, "Which statement is unrelated?", []) is None  # in most notes


def test_a_name_in_too_many_documents_adds_one_summary_note(store, project):
    _kb(store, n_filler=0)
    for i in range(7):
        _doc(store, f"C{i}", year=2010 + i)
        _names(store, f"C{i}", ("Big Congress", "mention", None))
    tr = _ask(store, project, "What happened at the Big Congress?")
    assert tr["document_anchor"]["summary"] is True
    lines = [c for c in tr["contexts"] if c.startswith("NAMES:")]
    assert lines == [c for c in lines if "7 documents name Big Congress; latest: C6.pdf, C5.pdf, C4.pdf" in c]
    assert len(lines) == 1


def test_at_most_three_documents_direct_first_then_newest(store, project):
    _kb(store)
    for i, rel in enumerate(["mention", "mention", "direct", "mention"]):
        _doc(store, f"R{i}", year=2015 + i)
        _names(store, f"R{i}", ("Rare Meeting", rel, None))
    tr = _ask(store, project, "Results from the Rare Meeting?")
    docs = [nid.split(":")[0] for nid, c in zip(tr["context_node_ids"], tr["contexts"])
            if c.startswith("NAMES:")]
    assert docs == ["R2", "R3", "R1"]


def test_a_document_with_names_but_no_notes_is_skipped(store, project):
    _kb(store)
    _doc(store, "E0", notes=0)
    _names(store, "E0", ("Lung Summit", "direct", 2024))
    tr = _ask(store, project, "What was presented at the Lung Summit?")
    assert not [n for n in tr["context_node_ids"] if n.startswith("E0")]


# ------------------------------------------------------------------ metadata


def _alerts(store):
    _kb(store)
    _doc(store, "M1", metadata={"sender": "Northwind Pharmacovigilance", "subject": "Recall of lot 12"})
    _doc(store, "M2", metadata={"sender": "Contoso Labs", "subject": "Recall of the batch"})
    store.rebuild_doc_fts()


def test_a_metadata_value_finds_its_document(store, project):
    _alerts(store)
    tr = _ask(store, project, "What did Northwind Pharmacovigilance send?")
    assert tr["document_anchor"]["kind"] == "metadata"
    assert any(c.startswith("METADATA: sender: Northwind Pharmacovigilance\n") for c in tr["contexts"])


def test_two_words_of_a_value_match_but_filler_words_do_not(store):
    _alerts(store)
    assert document_anchor(store, "Which alert is about lot 12?", []).doc_ids == ("M1",)
    assert document_anchor(store, "Is it of the kind?", []) is None


def test_a_store_without_the_index_finds_no_metadata(store):
    _kb(store)
    _doc(store, "M1", metadata={"sender": "Northwind Pharmacovigilance"})
    assert store.stale_doc_fts() == 1
    assert document_anchor(store, "Northwind Pharmacovigilance alerts?", []) is None
    store.rebuild_doc_fts()
    assert store.stale_doc_fts() == 0
    assert document_anchor(store, "Northwind Pharmacovigilance alerts?", []).doc_ids == ("M1",)


def test_a_match_is_checked_against_the_stored_value(store):
    _alerts(store)
    store.set_source_metadata("M1", {"sender": "Someone Else"}, "S2", "ok")   # index now stale
    assert document_anchor(store, "What did Northwind Pharmacovigilance send?", []) is None


# ------------------------------------------------------------------ keys on older builds


def test_lint_style_fill_writes_missing_keys_and_the_indexes(store):
    _kb(store)
    store._conn.execute("UPDATE source_inventory_mentions SET surface_norm=NULL, canonical_norm=NULL")
    store._conn.execute("DROP INDEX ix_inventory_surface_norm")
    assert store.missing_inventory_keys() == 1
    assert document_anchor(store, "Lung Summit results", []) is None
    assert store.fill_inventory_keys() == 1
    assert store.missing_inventory_keys() == 0
    assert document_anchor(store, "Lung Summit results", []).doc_ids == ("D1",)
