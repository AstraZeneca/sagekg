"""With `timeline_row_notes` on, each Gantt row the PPTX decoder read is a note of its own, by rule,
naming the document's names and the slide notes' entities.

The deck has a landscape over two slides under one title, a label that starts with a class prefix
("TROP2 ADC Corvafuse-007 corvatinib + pembro"), bars whose dates the model's notes do not keep, and
a bar running off the axis. The table is written by the decoder's own
`render_timeline`, so a change to its layout fails here rather than silently yielding no rows.
"""

from __future__ import annotations

from ekg.core import DocFormat, Source
from ekg.core.profile import profile_digest
from ekg.decode.formats import PptxDecoder
from ekg.decode.types import DecodedDocument
from ekg.decoders.pptx.timeline import Axis, TimelineBar, TimelineRow, TimelineSlide, render_timeline
from ekg.extract.registry import build_default_registry
from ekg.extract.timeline_rows import timeline_notes, timeline_rows
from ekg.profiles import get_profile

from _fakes import FakeExtractLLM

LANDSCAPE = "1. ADC's in 1L IO-Sensitive NSCLC"
AXIS = Axis(kind="year-labels", years=[2024, 2025, 2026, 2027], slope=1.0, intercept=2020.0, bottom=1.0, top=0.5)


def _bar(start: str, end: str | None, style: str = "solid", *, right_arrow: bool = False) -> TimelineBar:
    return TimelineBar(x0=0, x1=1, top=0, bottom=0.2, start=start, end=end, ongoing=end is None,
                       left_arrow=False, right_arrow=right_arrow, style=style)


def _slide(rows: list[TimelineRow]) -> TimelineSlide:
    return TimelineSlide(title=LANDSCAPE, data_as_of="2026-07", axis=AXIS, rows=rows,
                         style_legend={"solid": "Phase 3"})


SLIDE_2 = render_timeline(_slide([
    TimelineRow(label="TROP2 ADC Corvafuse-007 corvatinib + pembro", bars=[_bar("2024-03", "2027-06")],
                n_size="N=600", markers=["PCD 2026-11"], notes=["Halvex | Partner Co."], confidence="high"),
    TimelineRow(label="Pelratinib Phase 2/3", bars=[_bar("2025-01", "2027-12", right_arrow=True)]),
    TimelineRow(label="", bars=[_bar("2023-07", "2026-06")], reasons=["label is not a trial name"]),
]))
SLIDE_3 = render_timeline(_slide([
    TimelineRow(label="zelpatinib Zelpafuse-019", bars=[_bar("2026-09", None)]),
]), continues=2)
DECK = (
    "<!-- pptx-slide: 1 -->\n## Monthly Newsflow\n\nZelpatinib filed in China.\n"
    f"<!-- pptx-slide: 2 -->\n## Slide 02\n\n{SLIDE_2}\n\nSource: company releases\n"
    f"<!-- pptx-slide: 3 -->\n## Slide 03\n\n{SLIDE_3}\n"
)

MODEL_NOTES = [
    {"body": "Corvafuse-007 tests corvatinib with pembrolizumab in 1L NSCLC.", "slide": 2,
     "entity_refs": [{"surface": "Corvafuse-007", "entity_type": "trial"},
                     {"surface": "corvatinib", "entity_type": "asset"},
                     {"surface": "TROP2", "entity_type": "target"}]},
    {"body": "Corvafuse-007 is run by Halvex.", "slide": 2,
     "entity_refs": [{"surface": "Corvafuse-007", "entity_type": "trial"},
                     {"surface": "Halvex", "entity_type": "company"}]},
    {"body": "Corvatinib is a TROP2 ADC.", "slide": 2,
     "entity_refs": [{"surface": "corvatinib", "entity_type": "asset"}]},
    {"body": "Zelpafuse-019 tests zelpatinib.", "slide": 3,
     "entity_refs": [{"surface": "zelpatinib", "entity_type": "asset"},
                     {"surface": "Zelpafuse-019", "entity_type": "trial"}]},
    {"body": "Zelpafuse-019 reads out in 2027.", "slide": 3,
     "entity_refs": [{"surface": "Zelpafuse-019", "entity_type": "trial"}]},
    {"body": "Zelpafuse-019 enrolls 400 patients.", "slide": 3,
     "entity_refs": [{"surface": "Zelpafuse-019", "entity_type": "trial"}]},
    {"body": "Zelpatinib was filed in China.", "slide": 1,
     "entity_refs": [{"surface": "zelpatinib", "entity_type": "asset"}]},
]


def _decoded() -> DecodedDocument:
    src = Source(doc_id="d_deck", filename="deck.pptx", rel_path="deck.pptx", content_hash="h", format=DocFormat.PPTX)
    return DecodedDocument(source=src, text=DECK, units=PptxDecoder().units(DECK))


def _on():
    return get_profile("pharma").model_copy(update={"timeline_row_notes": True})


def _extract(profile) -> list:
    reg = build_default_registry(profile, llm=FakeExtractLLM(MODEL_NOTES))
    return reg.extract("deck", _decoded(), profile).nodes


def test_every_row_of_every_timeline_is_read_with_its_slide_and_caveats():
    rows = timeline_rows(DECK)

    assert all(r.label for r in rows), "a bar with no label is no note"
    assert [(r.timeline.slide, r.label) for r in rows] == [
        (2, "TROP2 ADC Corvafuse-007 corvatinib + pembro"), (2, "Pelratinib Phase 2/3"), (3, "zelpatinib Zelpafuse-019")]
    first = rows[0]
    assert (first.start, first.end, first.phase, first.n, first.markers) == (
        "2024-03", "2027-06", "solid (Phase 3)", "N=600", "PCD 2026-11")
    assert first.notes == "Halvex | Partner Co.", "an escaped pipe stays inside its cell"
    assert (first.timeline.title, first.timeline.axis, first.timeline.as_of) == (LANDSCAPE, ("2024", "2027"), "2026-07")
    assert rows[2].timeline.continues_from == 2


def test_a_row_note_keeps_the_bar_the_model_notes_dropped():
    notes = [n for n in _extract(_on()) if ":g" in n.node_id]

    assert [n.node_id for n in notes] == ["d_deck:g2_0", "d_deck:g2_1", "d_deck:g3_0"]
    corva = notes[0]
    assert "from 2024-03 to 2027-06" in corva.body and "Milestones on the bar: PCD 2026-11" in corva.body
    assert "2024 to 2027 axis; the slide does not print them" in corva.body
    assert LANDSCAPE in corva.body and corva.source_provenance.slide == 2
    assert "2027-12 or later (the bar runs off the axis)" in notes[1].body
    assert "continuing the timeline from slide 2" in notes[2].body and "to ongoing" in notes[2].body
    assert corva.type == "deck", "a row note takes the genre as its note type"
    assert "Notes: Halvex | Partner Co. " in corva.body and ".." not in corva.body, "a cell's own full stop is not doubled"


def test_a_row_note_names_what_the_slides_notes_name_with_the_subject_first():
    notes = {n.node_id: n for n in _extract(_on())}

    corva = [(r.surface, r.entity_type) for r in notes["d_deck:g2_0"].entity_refs]
    assert corva[0] == ("Corvafuse-007", "trial"), "the name the slide's notes lead with is the subject"
    assert set(corva) == {("Corvafuse-007", "trial"), ("corvatinib", "asset"), ("TROP2", "target"),
                          ("Halvex", "company")}
    assert notes["d_deck:g2_1"].entity_refs == [], "a row no slide note names is left untagged"
    zelpa = [(r.surface, r.entity_type) for r in notes["d_deck:g3_0"].entity_refs]
    assert zelpa == [("Zelpafuse-019", "trial"), ("zelpatinib", "asset")], "led twice beats appearing first"


def test_a_name_inside_a_longer_one_in_the_row_is_not_a_mention_of_its_own():
    decoded = _decoded()
    nodes = build_default_registry(_on(), llm=FakeExtractLLM([
        {"body": "Corvafuse-007 is a study.", "slide": 2,
         "entity_refs": [{"surface": "Corvafuse-007", "entity_type": "trial"},
                         {"surface": "Corvafuse", "entity_type": "asset"}]},
    ])).extract("deck", decoded, _on()).nodes

    row = next(n for n in nodes if n.node_id == "d_deck:g2_0")
    assert [r.surface for r in row.entity_refs] == ["Corvafuse-007"]


def test_a_deck_without_a_timeline_gets_no_row_notes():
    src = _decoded().source
    plain = "<!-- pptx-slide: 1 -->\n## Monthly Newsflow\n\n| Trial | Start |\n| --- | --- |\n| X | 2024 |\n"

    assert timeline_notes(DecodedDocument(source=src, text=plain, units=PptxDecoder().units(plain)), [], "deck") == []


def test_row_notes_are_off_by_default_and_the_default_keeps_every_digest():
    profile = get_profile("pharma")

    assert not any(":g" in n.node_id for n in _extract(profile))
    assert len(_extract(profile)) == len(MODEL_NOTES)
    assert "timeline_row_notes" not in profile.model_dump(mode="json")
    for name in ("pharma", "onco_conference", "manufacturing"):
        p = get_profile(name)
        assert profile_digest(p) == profile_digest(p.model_copy(update={"timeline_row_notes": False}))
    assert profile_digest(_on()) != profile_digest(profile)


def test_a_row_the_decoder_marks_misread_is_no_note_but_an_approximate_axis_is():
    misread = _one_row_deck(TimelineRow(label="Corvafuse-007", bars=[_bar("2024-03", "2027-06")],
                                        reasons=["start year out of range"]))
    rough = _one_row_deck(TimelineRow(label="Corvafuse-007", bars=[_bar("2024-03", "2027-06")],
                                      reasons=["axis read from think-cell end caps"]))
    assert timeline_notes(misread, [], "deck") == []
    assert "Decoder confidence: low (axis read from think-cell end caps)" in timeline_notes(rough, [], "deck")[0].body


def test_a_row_takes_the_documents_names_on_its_slide():
    from ekg.names import NameMention
    decoded = _one_row_deck(TimelineRow(label="Corvafuse-007", bars=[_bar("2024-03", "2027-06")]))
    names = [NameMention(surface="Corvafuse-007", entity_type="trial", canonical_name="Corvafuse-007",
                         quote="Corvafuse-007", slide=2)]
    note = timeline_notes(decoded, [], "deck", names)[0]
    assert [(r.surface, r.entity_type) for r in note.entity_refs] == [("Corvafuse-007", "trial")]
    assert "N: " not in note.body or "Population" not in note.body


def _one_row_deck(row: TimelineRow, *, title: str = LANDSCAPE) -> DecodedDocument:
    table = render_timeline(TimelineSlide(title=title, data_as_of="2026-07", axis=AXIS, rows=[row],
                                          style_legend={"solid": "Phase 3"}))
    text = f"<!-- pptx-slide: 1 -->\n## Intro\n\nOverview.\n<!-- pptx-slide: 2 -->\n## Slide 02\n\n{table}\n"
    src = Source(doc_id="d_one", filename="one.pptx", rel_path="one.pptx", content_hash="h", format=DocFormat.PPTX)
    return DecodedDocument(source=src, text=text, units=PptxDecoder().units(text))


def _row_refs(decoded: DecodedDocument, model_notes: list[dict]) -> list[tuple[str, str]]:
    profile = _on()
    nodes = build_default_registry(profile, llm=FakeExtractLLM(model_notes)).extract("deck", decoded, profile).nodes
    row = next(n for n in nodes if n.node_id == "d_one:g2_0")
    return [(r.surface, r.entity_type) for r in row.entity_refs]


def test_a_name_against_punctuation_in_the_row_is_still_found():
    decoded = _one_row_deck(TimelineRow(label="Corvafuse-007 (corvatinib + pembro)", bars=[_bar("2024-03", "2027-06")],
                                        notes=["Halvex", "Partner Co."]))
    refs = _row_refs(decoded, [
        {"body": "Corvafuse-007 tests corvatinib; Halvex runs it.", "slide": 2,
         "entity_refs": [{"surface": "Corvafuse-007", "entity_type": "trial"},
                         {"surface": "corvatinib", "entity_type": "asset"},
                         {"surface": "Halvex", "entity_type": "company"}]}])

    assert refs == [("Corvafuse-007", "trial"), ("corvatinib", "asset"), ("Halvex", "company")]


def test_a_shorter_name_the_row_also_holds_on_its_own_is_kept():
    decoded = _one_row_deck(TimelineRow(label="Halvex-101 halvex", bars=[_bar("2024-03", "2027-06")]))
    refs = _row_refs(decoded, [
        {"body": "Halvex-101 is run by Halvex.", "slide": 2,
         "entity_refs": [{"surface": "Halvex-101", "entity_type": "trial"},
                         {"surface": "Halvex", "entity_type": "company"}]}])

    assert refs == [("Halvex-101", "trial"), ("Halvex", "company")]


def test_a_name_in_the_label_leads_one_only_in_the_notes_cell():
    decoded = _one_row_deck(TimelineRow(label="Corvafuse-007", bars=[_bar("2024-03", "2027-06")], notes=["Halvex"]))
    refs = _row_refs(decoded, [
        {"body": f"Halvex runs {t}.", "slide": 2,
         "entity_refs": [{"surface": "Halvex", "entity_type": "company"}, {"surface": t, "entity_type": "trial"}]}
        for t in ("Corvafuse-007", "Corvafuse-008", "Corvafuse-009")])

    assert refs == [("Corvafuse-007", "trial"), ("Halvex", "company")]


def test_a_slide_no_note_cites_is_matched_against_the_whole_deck():
    decoded = _one_row_deck(TimelineRow(label="Corvafuse-007", bars=[_bar("2024-03", "2027-06")]))
    refs = _row_refs(decoded, [
        {"body": "Corvafuse-007 is a phase 3 study.", "slide": 1,
         "entity_refs": [{"surface": "Corvafuse-007", "entity_type": "trial"}]}])

    assert refs == [("Corvafuse-007", "trial")]


def test_a_pipe_in_the_timeline_title_is_unescaped():
    decoded = _one_row_deck(TimelineRow(label="Corvafuse-007", bars=[_bar("2024-03", "2027-06")]), title="NSCLC | 1L")
    note = timeline_notes(decoded, [], "deck")[0]

    assert "Timeline 'NSCLC | 1L'" in note.body and "NSCLC | 1L" in note.keywords and "\\|" not in note.title


def test_a_deck_the_model_gave_no_notes_gets_no_row_notes_so_it_is_retried():
    profile = _on()

    assert build_default_registry(profile, llm=FakeExtractLLM([])).extract("deck", _decoded(), profile).nodes == []
