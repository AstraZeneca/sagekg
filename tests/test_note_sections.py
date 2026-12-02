"""A deck note carries its slide's title (`SourceLocus.section`), new or filled by lint, and is
searchable by it.

The deck has a Gantt landscape over slides 2 and 3 under one title, written by the timeline reader as
`### Timeline: <title>` (the slides' own headings hold no title), and a slide with a plain heading. The
notes name what they state, not the slide's title.
"""

from __future__ import annotations

from ekg.core import SECTION_CARD, DocFormat, Node, Source, SourceLocus, Tier, content_version
from ekg.decode import artefact
from ekg.decode.formats import PptxDecoder, slide_section
from ekg.decode import sections
from ekg.decode.types import DecodedDocument
from ekg.extract import ExtractorSpec
from ekg.extract.llm_extractor import LlmExtractor
from ekg.profiles import get_profile
from ekg.query.query import _carded_contexts
from ekg.store.sqlite_store import SqliteStore

from _fakes import FakeExtractLLM

LANDSCAPE = "1. ADC's in 1L IO-Sensitive NSCLC"
DECK = (
    "<!-- pptx-slide: 1 -->\n## **Monthly Newsflow**\n\nZelpatinib filed in China.\n"
    "<!-- pptx-slide: 2 -->\n## Slide 02\n\n### Timeline: " + LANDSCAPE + "\n\n| Trial | Start |\n| --- | --- |\n"
    "| Corvatinib Phase 3 | 2023-12 |\n"
    "<!-- pptx-slide: 3 -->\n## Slide 03\n\n### Timeline: " + LANDSCAPE + "\n\n| Trial | Start |\n| --- | --- |\n"
    "| Pelratinib Phase 2/3 | 2026-09 |\n"
    "<!-- pptx-slide: 4 -->\n## Slide 04\n\nAppendix text.\n"
)


def _source(doc_id: str = "d_deck") -> Source:
    return Source(doc_id=doc_id, filename="deck.pptx", rel_path="deck.pptx", content_hash="h", format=DocFormat.PPTX)


def test_a_slides_section_is_its_landscape_title_else_its_heading():
    assert slide_section("## Slide 02\n\n### Timeline: " + LANDSCAPE + "\n", 2) == LANDSCAPE
    assert slide_section("## **Monthly Newsflow**\n\ntext", 1) == "Monthly Newsflow", "markdown emphasis is not the title"
    assert slide_section("## Slide 04\n\nAppendix text.", 4) is None, "the decoder's placeholder is no title"
    assert slide_section("## Key Catalysts\n\n### Timeline: " + LANDSCAPE, 5) == LANDSCAPE, "the landscape comes first"


def test_a_section_is_the_whole_title_as_the_slide_writes_it():
    assert slide_section("## 1L NSCLC\nADC landscape\n\nbody", 1) == "1L NSCLC", "the title's first line"
    assert slide_section("## **A** and **B**\n\nbody", 1) == "**A** and **B**", "emphasis inside is the title's own"
    long = "word " * 40
    assert len(slide_section(f"## {long}\n\nbody", 1)) <= 120
    assert slide_section("## PD_L1 ADCs\n\nbody", 1) == "PD_L1 ADCs", "an underscore inside the title is its text"
    assert slide_section("## Slide 12\n\nbody", 3) == "Slide 12", "only this slide's own placeholder is no title"


def test_a_landscape_continued_over_slides_has_one_section_though_its_titles_count_pages():
    deck = ("<!-- pptx-slide: 1 -->\n## Slide 01\n\n### Timeline: ADC landscape (1/2)\n\n| Trial |\n"
            "<!-- pptx-slide: 2 -->\n## Slide 02\n\n### Timeline: ADC landscape (2/2)\n\n| Trial |\n")

    assert [u.section for u in PptxDecoder().units(deck)] == ["ADC landscape", "ADC landscape"]


def test_the_pptx_decoder_gives_each_slide_unit_its_section_and_locus():
    units = PptxDecoder().units(DECK)

    assert [(u.index, u.section) for u in units] == [(1, "Monthly Newsflow"), (2, LANDSCAPE), (3, LANDSCAPE), (4, None)]
    assert units[2].locus("d_deck") == SourceLocus(doc_id="d_deck", slide=3, section=LANDSCAPE)


def test_an_extracted_note_carries_its_slides_section():
    """Through the real extractor: a note citing slide 3 gets the landscape, though its prose never names it."""
    profile = get_profile("pharma")
    llm = FakeExtractLLM([
        {"body": "Pelratinib Phase 2/3 starts in September 2026.", "slide": 3},
        {"body": "Zelpatinib was filed in China.", "slide": 1},
        {"body": "Appendix note.", "slide": 4},
    ])
    spec = ExtractorSpec(genre="deck", prompt="Extract the facts.", entity_types=profile.entity_types)
    decoded = DecodedDocument(source=_source(), text=DECK, units=PptxDecoder().units(DECK))

    notes = LlmExtractor(spec, llm).extract(decoded, profile).nodes

    assert [n.source_provenance.section for n in notes] == [LANDSCAPE, "Monthly Newsflow", None]


def test_a_section_does_not_change_a_notes_version():
    """Recording sections on a built store must not make every claim and page built on its notes stale."""
    without = SourceLocus(doc_id="d_deck", slide=3)
    with_section = SourceLocus(doc_id="d_deck", slide=3, section=LANDSCAPE)

    assert content_version("body", [], with_section) == content_version("body", [], without)
    assert content_version("body", [], SourceLocus(doc_id="d_deck", slide=2)) != content_version("body", [], without)


def _note(node_id: str, slide: int, body: str, section: str | None = None) -> Node:
    return Node(node_id=node_id, tier=Tier.PRIMARY, type="trial_design", body=body,
                source_provenance=SourceLocus(doc_id="d_deck", slide=slide, section=section))


def test_the_title_finds_every_slide_of_the_landscape_though_no_note_writes_it(tmp_path):
    store = SqliteStore(tmp_path / "store.sqlite")
    store.add_source(_source())
    store.add_nodes([_note("d_deck:n0", 2, "Corvatinib Phase 3.", LANDSCAPE),
                     _note("d_deck:n1", 3, "Pelratinib Phase 2/3.", LANDSCAPE),
                     _note("d_deck:n2", 1, "Zelpatinib filed in China.", "Monthly Newsflow")])

    hits = {h.node.node_id for h in store.search("IO-Sensitive NSCLC", limit=10)}
    assert hits == {"d_deck:n0", "d_deck:n1"}

    store.add_source(_source().model_copy(update={"filename": "deck v2.pptx"}))  # a source change refreshes cards
    assert {h.node.node_id for h in store.search("IO-Sensitive NSCLC", limit=10)} == hits, "the refresh keeps sections"
    store.close()


def test_lint_records_sections_on_a_store_built_before_them(tmp_path):
    """From the decoded text the store recorded: no model, no version change, and a second run changes nothing."""
    text_root = artefact.text_dir(tmp_path / "out")
    artefact.write_txt(text_root, "d_deck", DECK)
    store = SqliteStore(tmp_path / "store.sqlite")
    store.set_artefact("decoded_text", text_root)
    store.add_source(_source())
    store.add_nodes([_note("d_deck:n0", 2, "Corvatinib Phase 3."), _note("d_deck:n1", 3, "Pelratinib Phase 2/3."),
                     _note("d_deck:n2", 4, "Appendix note.")])
    versions = {n: v for n, v in store._conn.execute("SELECT node_id, version FROM nodes")}

    found = sections.scan(store, None)
    assert found.notes == 2
    assert store.get_node("d_deck:n0").source_provenance.section is None, "a scan writes nothing"

    assert sections.fill(store, found) == 2
    assert [store.get_node(f"d_deck:n{i}").source_provenance.section for i in range(3)] == [LANDSCAPE, LANDSCAPE, None]
    assert {h.node.node_id for h in store.search("IO-Sensitive NSCLC", limit=10)} == {"d_deck:n0", "d_deck:n1"}
    assert {n: v for n, v in store._conn.execute("SELECT node_id, version FROM nodes")} == versions
    assert sections.scan(store, None).notes == 0
    store.close()


def test_a_deck_without_decoded_text_is_counted_not_guessed(tmp_path):
    store = SqliteStore(tmp_path / "store.sqlite")
    store.set_artefact("decoded_text", artefact.text_dir(tmp_path / "out"))
    store.add_source(_source())
    store.add_nodes([_note("d_deck:n0", 2, "Corvatinib Phase 3.")])

    found = sections.scan(store, None)

    assert (found.notes, found.text_missing) == (0, 1)
    store.close()


def test_the_fill_reads_the_legacy_text_layout_from_the_data_dir(tmp_path):
    """A store from before the text location was recorded: its text is at `<data>/decoded_text/<doc_id>.txt`."""
    data_dir = tmp_path / "data"
    artefact.write_txt(artefact.legacy_text_dir(data_dir), "d_deck", DECK)
    store = SqliteStore(tmp_path / "store.sqlite")
    store.add_source(_source())
    store.add_nodes([_note("d_deck:n0", 2, "Corvatinib Phase 3.")])

    assert sections.fill(store, sections.scan(store, data_dir)) == 1
    assert store.get_node("d_deck:n0").source_provenance.section == LANDSCAPE
    store.close()


def test_the_model_reads_the_section_a_note_was_found_by(tmp_path):
    store = SqliteStore(tmp_path / "store.sqlite")
    store.add_source(_source())
    store.add_nodes([_note("d_deck:n1", 3, "Pelratinib Phase 2/3.", LANDSCAPE)])

    [item] = _carded_contexts(store, [store.get_node("d_deck:n1")])

    assert f"{SECTION_CARD}{LANDSCAPE}" in item.split("\n", 1)[0]
    store.close()


def test_a_note_without_a_section_stores_the_locus_it_stored_before():
    """Byte for byte, so a store's PDF, sheet and older deck notes are unchanged."""
    assert SourceLocus(doc_id="d", page=3).model_dump_json() == '{"doc_id":"d","page":3,"slide":null,"sheet":null,"cell":null}'
    assert content_version("b", [], SourceLocus(doc_id="d", slide=2)) == "f30afad9c35b3d35"   # as before notes carried a section


def test_a_note_read_from_other_text_is_left_to_its_next_extraction(tmp_path):
    text_root = artefact.text_dir(tmp_path / "out")
    artefact.write_txt(text_root, "d_deck", DECK)
    store = SqliteStore(tmp_path / "store.sqlite")
    store.set_artefact("decoded_text", text_root)
    store.add_source(_source().model_copy(update={"text_hash": "new"}))
    store.add_nodes([_note("d_deck:n0", 2, "Corvatinib Phase 3.")], source_text_hash="old")
    assert sections.scan(store, None).notes == 0
    store.close()


def test_a_note_no_slide_was_found_for_gets_no_title():
    from ekg.extract.base import _fallback_locus
    decoded = DecodedDocument(source=_source(), text=DECK, units=PptxDecoder().units(DECK))
    assert _fallback_locus(decoded).section is None


def test_lint_finds_and_fills_slide_titles_and_a_second_run_finds_none(tmp_path):
    from ekg.lint import run_lint
    from ekg.orchestrate import Project

    (tmp_path / "src").mkdir()
    project = Project(name="t", sources_dir=tmp_path / "src", data_dir=tmp_path / "kb", profile_name="pharma")
    store = project.open_store()
    text_root = artefact.text_dir(tmp_path / "out")
    artefact.write_txt(text_root, "d_deck", DECK)
    store.set_artefact("decoded_text", text_root)
    store.add_source(_source())
    store.add_nodes([_note("d_deck:n0", 2, "Corvatinib Phase 3."), _note("d_deck:n1", 3, "Pelratinib Phase 2/3.")])
    store.close()

    swept = run_lint(project, fix=False)
    assert swept.findings.missing_sections == 2 and swept.sections_filled == 0
    store = project.open_store()
    assert store.get_node("d_deck:n0").source_provenance.section is None     # fix=False wrote nothing
    store.close()
    assert run_lint(project).sections_filled == 2
    assert run_lint(project, fix=False).findings.missing_sections == 0
