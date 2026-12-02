"""Per-genre extraction: key facts in the prose body; tracker 1→N; provenance."""

from __future__ import annotations

from ekg.core import DocFormat, Source
from ekg.decode.types import DecodedDocument, DecodedUnit
from ekg.extract import ExtractorSpec, TrackerExtractor, build_default_registry, load_prompt
from ekg.profiles import get_profile

from _fakes import FakeExtractLLM, decoded_table


def _decoded(text="<!-- pdf-page: 1 -->\nTRIAL-1 forest plot"):
    src = Source(doc_id="d_a", filename="poster.pdf", rel_path="poster.pdf", content_hash="h", format=DocFormat.PDF)
    return DecodedDocument(source=src, text=text, units=[DecodedUnit(kind="page", index=1, text=text)])


def test_poster_note_has_facts_in_prose_and_provenance(oncology):
    reg = build_default_registry(oncology, llm=FakeExtractLLM([
        {"body": "TRIAL-1 (Phase III) reported an overall-survival hazard ratio of 0.58.",
         "note_type": "trial_result", "page": 1,
         "entity_refs": [{"surface": "TRIAL-1", "entity_type": "trial"}]},
    ]))
    notes = reg.extract("poster", _decoded(), oncology).nodes
    assert len(notes) == 1
    note = notes[0]
    assert "0.58" in note.body  # the number lives in the prose, not a payload
    assert note.source_provenance.doc_id == "d_a" and note.source_provenance.page == 1
    assert note.entity_refs[0].surface == "TRIAL-1" and not note.entity_refs[0].resolved


def test_tracker_one_to_n_rows(oncology):
    md = "## Trials\n| Trial | Phase | OS HR |\n|---|---|---|\n| TRIAL-1 | III | 0.58 |\n| TRIAL-2 | II | 0.71 |"
    decoded = decoded_table("d_trk", "Trials", md)
    spec = ExtractorSpec(genre="tracker", prompt="", entity_types=oncology.entity_types)
    notes = TrackerExtractor(spec).extract(decoded, oncology).nodes
    assert len(notes) == 2  # 1 document -> N notes
    assert "0.58" in notes[0].body and "0.71" in notes[1].body
    # sheet!cell provenance + the trial column tagged as an entity surface
    assert notes[0].source_provenance.sheet == "Trials"
    assert notes[0].source_provenance.cell == "R1"
    assert [r.surface for r in notes[0].entity_refs] == ["TRIAL-1"]


class _JunkAfterJsonExtractLLM:
    """EXTRACT seam that returns a valid notes object followed by trailing junk."""

    def extract(self, system: str, prompt: str, *, tier: str) -> str:
        return ('{"notes": [{"body": "TRIAL-7 ORR 41%.", "page": 1, '
                '"entity_refs": [{"surface": "TRIAL-7", "entity_type": "trial"}]}]}'
                '  Hope this helps!  {"notes": []}')


def test_trailing_junk_after_json_is_tolerated(oncology):
    """An extractor response with junk after the JSON object recovers the notes
    instead of quarantining on 'Extra data' (raw_decode keeps the first object)."""
    reg = build_default_registry(oncology, llm=_JunkAfterJsonExtractLLM())
    notes = reg.extract("poster", _decoded(), oncology).nodes
    assert len(notes) == 1
    assert "41%" in notes[0].body
    assert notes[0].entity_refs[0].surface == "TRIAL-7"


def test_rawnote_page_range_coerces_to_first_page():
    # The extractor may report a page range for a multi-page note. The spine locus is a
    # single int, so a range coerces to the first page cited instead of failing validation.
    from ekg.extract.base import RawNote

    assert RawNote(body="x", page="1–2").page == 1      # en-dash range
    assert RawNote(body="x", page="3-4").page == 3      # hyphen range
    assert RawNote(body="x", page="pp. 7").page == 7    # label prefix
    assert RawNote(body="x", page=5).page == 5          # bare int unchanged
    assert RawNote(body="x", page=None).page is None    # absent stays absent
    assert RawNote(body="x", page="n/a").page is None   # unparseable -> no locus, not a crash
    assert RawNote(body="x", slide="2-3").slide == 2    # same rule for slide


def test_rawnote_reads_the_locus_from_a_single_locus_field():
    """The model often names the locus in one `locus` field; its page, slide, sheet or cell
    must reach the note rather than be dropped. A flat key the model also sent wins."""
    from ekg.extract.base import RawNote

    def loc(v):
        n = RawNote(body="x", locus=v)
        return n.page, n.slide, n.sheet, n.cell, n.locus_index

    assert loc("page 3") == (3, None, None, None, None)
    assert loc("Page 12 of 18") == (12, None, None, None, None)
    assert loc("pp. 3–4") == (3, None, None, None, None)
    assert loc("p. 7") == (7, None, None, None, None)
    assert loc("slides 4-9") == (None, 4, None, None, None)
    assert loc("Slide 5 (page 5)") == (5, 5, None, None, None)
    assert loc("Sheet1!b2") == (None, None, "Sheet1", "B2", None)
    assert loc("sheet 'Q1 data', cell C4") == (None, None, "Q1 data", "C4", None)
    assert loc({"page": "2-3"}) == (2, None, None, None, None)
    assert loc(["slide 2", "slide 3"]) == (None, 2, None, None, None)
    assert loc(3) == (None, None, None, None, 3)
    assert loc("3") == (None, None, None, None, 3)
    assert loc("P3 poster") == (None, None, None, None, None)   # not a page: no '.' or space
    assert loc("title slide") == (None, None, None, None, None)
    assert loc(None) == (None, None, None, None, None)
    assert RawNote(body="x", page=2, locus="page 3").page == 2   # the flat key wins
    assert RawNote(body="x", page=None, locus="page 3").page == 3


def _deck(pages: int):
    src = Source(doc_id="d_deck", filename="deck.pdf", rel_path="deck.pdf", content_hash="h",
                 format=DocFormat.PDF)
    units = [DecodedUnit(kind="page", index=i, text=f"page {i}") for i in range(1, pages + 1)]
    return DecodedDocument(source=src, text="\n".join(u.text for u in units), units=units)


def test_a_note_keeps_the_page_its_locus_names_and_only_a_real_one(oncology):
    """A `locus` page reaches the stored note; a kindless number takes the document's unit
    kind; a page the document does not have falls back to its first page."""
    reg = build_default_registry(oncology, llm=FakeExtractLLM([
        {"body": "a", "locus": "page 3", "entity_refs": []},
        {"body": "b", "locus": 4, "entity_refs": []},
        {"body": "c", "locus": "page 40", "entity_refs": []},
        {"body": "d", "entity_refs": []},
    ]))
    notes = reg.extract("poster", _deck(5), oncology).nodes
    assert [(n.source_provenance.page, n.source_provenance.slide) for n in notes] == [
        (3, None), (4, None), (1, None), (1, None)]


def test_malformed_mentions_are_dropped_and_the_note_is_kept():
    """A model may write a mention as a bare string, a role as a number, or the list as one object;
    the readable mentions survive and the note validates."""
    from ekg.extract.base import RawNote

    n = RawNote(body="x", entity_refs=["TRIAL-1", {"surface": "Drug X", "entity_type": "drug", "role": 3},
                                       {"surface": "", "entity_type": "drug"}, {"entity_type": "drug"}])
    assert [(r.surface, r.role) for r in n.entity_refs] == [("Drug X", None)]
    assert [r.surface for r in RawNote(body="x", entity_refs={"surface": "T", "entity_type": "trial"}).entity_refs] == ["T"]
    assert RawNote(body="x", entity_refs="TRIAL-1").entity_refs == []


def test_pdf_decoder_threads_no_ocr_flag(monkeypatch):
    # use_ocr=False appends `--no-ocr` to the pdf_tool to-md argv; the default (True) does not.
    from ekg.core import Source
    from ekg.core.enums import DocFormat
    from ekg.decode import formats

    captured = {}
    def fake_run_tool(name, args, **kw):
        captured["args"] = args
        return "<!-- pdf-page: 1 -->\nhello"
    monkeypatch.setattr(formats, "_run_tool", fake_run_tool)

    src = Source(doc_id="d_x", filename="x.pdf", rel_path="x.pdf",
                 content_hash="h", format=DocFormat.PDF)
    dec = formats.PdfDecoder()

    dec.decode("x.pdf", src, use_ocr=True)
    assert "--no-ocr" not in captured["args"]          # default: OCR on

    dec.decode("x.pdf", src, use_ocr=False)
    assert "--no-ocr" in captured["args"]              # explicit: OCR off


def test_image_ext_infers_image_format_and_routes_to_image_decoder():
    # Standalone images map to DocFormat.IMAGE and dispatch to ImageDecoder.
    from ekg.core.enums import DocFormat
    from ekg.decode import get_decoder
    from ekg.decode.formats import ImageDecoder
    from ekg.decode.source import infer_format

    for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"):
        assert infer_format(f"poster{ext}") is DocFormat.IMAGE
    assert isinstance(get_decoder(DocFormat.IMAGE), ImageDecoder)


def test_image_decoder_calls_pdf_to_md_and_parses_pages(monkeypatch):
    # ImageDecoder reuses the pdf tool's `to-md` (which converts the image to a
    # 1-page PDF) and splits on the same pdf-page marker into page units.
    from ekg.core import Source
    from ekg.core.enums import DocFormat
    from ekg.decode import formats

    captured = {}
    def fake_run_tool(name, args, **kw):
        captured["name"] = name
        captured["args"] = args
        return "<!-- pdf-page: 1 -->\nBREAKWATER poster text"
    monkeypatch.setattr(formats, "_run_tool", fake_run_tool)

    src = Source(doc_id="d_i", filename="poster.png", rel_path="poster.png",
                 content_hash="h", format=DocFormat.IMAGE)
    doc = formats.ImageDecoder().decode("poster.png", src)

    assert captured["name"] == "pdf"
    assert captured["args"][0] == "to-md"
    assert [u.kind for u in doc.units] == ["page"]
    assert "BREAKWATER" in doc.units[0].text


def test_pdf_decoder_threads_decode_timeout(monkeypatch):
    # --decode-timeout must reach the _run_tool subprocess call.
    from ekg.core import Source
    from ekg.core.enums import DocFormat
    from ekg.decode import formats

    captured = {}
    def fake_run_tool(name, args, *, timeout=600.0):
        captured["timeout"] = timeout
        return "<!-- pdf-page: 1 -->\nhi"
    monkeypatch.setattr(formats, "_run_tool", fake_run_tool)

    src = Source(doc_id="d_t", filename="t.pdf", rel_path="t.pdf",
                 content_hash="h", format=DocFormat.PDF)
    formats.PdfDecoder().decode("t.pdf", src, timeout=42.0)
    assert captured["timeout"] == 42.0


def test_decode_timeout_classified_as_fatal_decode_timeout():
    # A subprocess timeout maps to a fatal `decode_timeout` (not the generic `error`), so a
    # too-slow doc is not retried.
    import subprocess
    from ekg.orchestrate.errors import classify_exception, FatalError

    err = classify_exception(subprocess.TimeoutExpired(cmd="pdf_tool", timeout=600))
    assert isinstance(err, FatalError) and err.reason_code == "decode_timeout"


def test_the_prompt_lists_the_profiles_declared_note_types(oncology):
    """The extraction prompt offers the profile's note types, the label the claims stage clusters on.

    An invented label is rejected and replaced by the document's genre, which breaks clustering.
    """
    llm = FakeExtractLLM([{"body": "TRIAL-1 OS HR 0.58.", "note_type": "trial_result", "page": 1,
                           "entity_refs": [{"surface": "TRIAL-1", "entity_type": "trial"}]}])
    build_default_registry(oncology, llm=llm).extract("poster", _decoded(), oncology)
    assert f"Allowed note types: {', '.join(oncology.note_types)}." in llm.prompt
    assert "note_type (one of the allowed note types)" in llm.system


def test_a_profile_declaring_no_note_types_offers_no_such_line():
    """A profile with no `note_types` gets no "Allowed note types" line in the prompt."""
    prof = _profile_with()
    llm = FakeExtractLLM([])
    assert prof.note_types == ()
    build_default_registry(prof, llm=llm).extract("regulatory_approval_letter", _decoded(), prof)
    assert "Allowed note types" not in llm.prompt


def test_the_subject_of_a_property_must_be_tagged_and_tagged_first():
    """The system prompt asks for the note's subject to be tagged first, even via a back-reference.

    The claims stage shards on a note's first resolved entity_ref.
    """
    llm = FakeExtractLLM([])
    build_default_registry(_profile_with(), llm=llm).extract(
        "regulatory_approval_letter", _decoded(), _profile_with())
    assert "List the entity the note is ABOUT first" in llm.system
    assert "back-reference" in llm.system


# --- the three registry ladders -----------------------------------------------------------
# Genre-level declarations (prompt, vision, tabular) take effect under any genre name; a
# profile that declares nothing falls back to the engine's built-in name sets.


def _profile_with(**genre_kwargs):
    from ekg.core import DomainProfile, GenreSpec
    profile_kwargs = {k: genre_kwargs.pop(k) for k in ("extract_prompt_generic",)
                      if k in genre_kwargs}
    return DomainProfile(
        name="measured", version="m-1", entity_types=("thing",),
        genres=(GenreSpec(name="regulatory_approval_letter", **genre_kwargs),),
        **profile_kwargs,
    )


def test_a_genre_can_carry_its_own_extraction_prompt():
    reg = build_default_registry(_profile_with(extract_prompt="EXTRACT THE APPROVAL TERMS"),
                                 llm=FakeExtractLLM([]))
    spec = reg.get("regulatory_approval_letter").spec
    assert spec.prompt == "EXTRACT THE APPROVAL TERMS"


def test_the_profile_generic_prompt_beats_the_prompt_library():
    # `load_prompt` falls back to `_generic.md` for any unknown name, so the profile's own
    # generic prompt must take precedence over it.
    reg = build_default_registry(_profile_with(extract_prompt_generic="PROFILE GENERIC"),
                                 llm=FakeExtractLLM([]))
    assert reg.get("regulatory_approval_letter").spec.prompt == "PROFILE GENERIC"


def test_the_per_genre_prompt_beats_the_profile_generic():
    from ekg.core import DomainProfile, GenreSpec
    profile = DomainProfile(
        name="measured", version="m-1", entity_types=("thing",),
        extract_prompt_generic="PROFILE GENERIC",
        genres=(GenreSpec(name="a", extract_prompt="GENRE A"), GenreSpec(name="b")),
    )
    reg = build_default_registry(profile, llm=FakeExtractLLM([]))
    assert reg.get("a").spec.prompt == "GENRE A"
    assert reg.get("b").spec.prompt == "PROFILE GENERIC"


def test_a_genre_can_declare_vision_and_tabular_under_any_name():
    reg = build_default_registry(_profile_with(vision=True), llm=FakeExtractLLM([]))
    assert reg.get("regulatory_approval_letter").spec.vision is True

    reg = build_default_registry(_profile_with(tabular=True), llm=FakeExtractLLM([]))
    assert isinstance(reg.get("regulatory_approval_letter"), TrackerExtractor)


def test_declaring_nothing_reproduces_the_engine_name_rungs(oncology):
    # With no declarations, the engine's built-in genre name sets decide vision and tabular.
    reg = build_default_registry(oncology, llm=FakeExtractLLM([]))
    assert reg.get("poster").spec.vision is True          # from {"poster","deck"}
    assert reg.get("drug_label").spec.vision is False
    assert isinstance(reg.get("tracker"), TrackerExtractor)   # from DEFAULT_TABULAR_GENRES
    assert not isinstance(reg.get("poster"), TrackerExtractor)


def test_a_false_declaration_is_no_opinion_not_a_suppression():
    # `vision=False` and `tabular=False` are the field defaults, so they mean "no opinion";
    # the ladder is additive only.
    from ekg.core import DomainProfile, GenreSpec
    profile = DomainProfile(name="p", version="1", entity_types=("thing",),
                            genres=(GenreSpec(name="poster", vision=False),
                                    GenreSpec(name="tracker", tabular=False)))
    reg = build_default_registry(profile, llm=FakeExtractLLM([]))
    assert reg.get("poster").spec.vision is True
    assert isinstance(reg.get("tracker"), TrackerExtractor)


# --- the seeds are self-contained --------------------------------------------------------
# Both seed profiles carry their extraction prompts, so the extractor's prompt comes from the
# profile, not from `prompts/extract/`.


def _prompt_for(reg, genre):
    return reg.get(genre).spec.prompt


def test_every_pharma_genre_gets_prose_the_profile_itself_carries(oncology):
    """Every pharma genre's prompt comes from the profile: ten carry their own, and `tracker`
    uses the profile's `extract_prompt_generic`."""
    reg = build_default_registry(oncology, llm=FakeExtractLLM([]))
    for g in oncology.genres:
        prompt = _prompt_for(reg, g.name)
        assert prompt, g.name
        assert prompt == (g.extract_prompt or oncology.extract_prompt_generic), (
            f"{g.name} is being given prose the profile does not carry — the ladder fell "
            f"through to prompts/extract/")
    carried = [g.name for g in oncology.genres if g.extract_prompt]
    assert len(carried) == 10 and "tracker" not in carried, carried


def test_manufacturing_carries_one_generic_instead_of_four_copies():
    """Manufacturing's four genres carry no prompt and all use the profile's one generic prompt."""
    manufacturing = get_profile("manufacturing")
    reg = build_default_registry(manufacturing, llm=FakeExtractLLM([]))
    assert manufacturing.extract_prompt_generic
    assert [g.extract_prompt for g in manufacturing.genres] == [None] * 4
    for g in manufacturing.genres:
        assert _prompt_for(reg, g.name) == manufacturing.extract_prompt_generic


def test_the_seeds_do_not_read_the_prompt_directory_at_all(oncology, monkeypatch):
    """With `load_prompt` made to fail, both seed profiles still build a complete registry.

    A profile that wants the prompt-directory fallback leaves the prompt fields unset.
    """
    def _boom(genre):
        raise AssertionError(f"the registry reached prompts/extract/ for {genre!r}")
    monkeypatch.setattr("ekg.extract.registry.load_prompt", _boom)
    for profile in (oncology, get_profile("manufacturing")):
        reg = build_default_registry(profile, llm=FakeExtractLLM([]))
        assert all(_prompt_for(reg, g.name) for g in profile.genres)


def test_rung_three_is_one_floor_and_the_directory_holds_only_it():
    """The prompt directory holds only `_generic.md`, which every genre name falls back to.

    `_generic.md` is the last rung of `load_prompt` and serves profiles that carry no prompt
    (e.g. from `profile-assemble --no-extract-prompts`). Adding a genre file requires updating
    this listing.
    """
    from ekg.extract.prompts import _PROMPT_DIR

    assert sorted(p.name for p in _PROMPT_DIR.glob("*.md")) == ["_generic.md"]
    floor = (_PROMPT_DIR / "_generic.md").read_text(encoding="utf-8").strip()
    assert load_prompt("poster") == load_prompt("no-such-genre-was-ever-shipped") == floor


def test_tracker_mapped_headers_tag_each_listed_name(oncology):
    """`field_entity_types` tags headers that name no type; a cell listing several names gives
    one mention per name, a placeholder none, and the row's note is titled by its first tag."""
    md = ("## Worksheet\n| PHG ID | PRODUCT NAME/DRUG PRODUCT | TRIAL ACRONYM | TARGET(S) | LINKER |\n"
          "|---|---|---|---|---|\n"
          "| 8e95 | Rina-S, bevacizumab | RAINFOL-01 | FOLR1 + PD1 | Not disclosed |\n")
    decoded = decoded_table("d_db", "Worksheet", md)
    spec = ExtractorSpec(genre="tracker", prompt="", entity_types=oncology.entity_types)
    mapped = {"Product name/drug product": "asset", "TRIAL ACRONYM": "trial", "target(s)": "target",
              "LINKER": "asset"}
    (note,) = TrackerExtractor(spec, entity_fields=mapped).extract(decoded, oncology).nodes
    assert [(r.surface, r.entity_type) for r in note.entity_refs] == [
        ("Rina-S", "asset"), ("bevacizumab", "asset"), ("RAINFOL-01", "trial"),
        ("FOLR1", "target"), ("PD1", "target")]
    assert note.title == "Rina-S, bevacizumab"
    # The mapping's order, not the sheet's, says what the row is about.
    first_trial = {"TRIAL ACRONYM": "trial", "Product name/drug product": "asset"}
    (note,) = TrackerExtractor(spec, entity_fields=first_trial).extract(decoded, oncology).nodes
    assert [r.surface for r in note.entity_refs] == ["RAINFOL-01", "Rina-S", "bevacizumab"]
    assert note.title == "RAINFOL-01"
    assert "TARGET(S): FOLR1 + PD1" in note.body   # the body keeps the cell as written


def test_tracker_unmapped_headers_keep_the_old_reading(oncology):
    """Without a mapping, only a header that names a type tags, and its cell is one surface."""
    md = "## T\n| Trial | Regimen |\n|---|---|\n| KN-024, KN-042 | Nivo + CTX |"
    spec = ExtractorSpec(genre="tracker", prompt="", entity_types=oncology.entity_types)
    (note,) = TrackerExtractor(spec).extract(decoded_table("d_t", "T", md), oncology).nodes
    assert [r.surface for r in note.entity_refs] == ["KN-024, KN-042", "Nivo + CTX"]


def test_tracker_title_row_over_untitled_table(oncology):
    """A sheet opening with a title row ('IO' over an untitled table) reads its next row as the
    header; a real header with untitled spare columns stays the header."""
    md = ("## IO\n| IO | Unnamed: 1 | Unnamed: 2 |\n|---|---|---|\n"
          "| Indication | Landscape | ID |\n| NSCLC | Neoadj NSCLC | 67e6 |")
    spec = ExtractorSpec(genre="tracker", prompt="", entity_types=oncology.entity_types)
    mapped = TrackerExtractor(spec, entity_fields={"Indication": "indication"})
    (note,) = mapped.extract(decoded_table("d_io", "IO", md), oncology).nodes
    assert note.body == "Indication: NSCLC. Landscape: Neoadj NSCLC. ID: 67e6."
    assert note.source_provenance.cell == "R1"
    # A genre that maps no column reads the sheet exactly as before.
    unmapped = TrackerExtractor(spec).extract(decoded_table("d_io", "IO", md), oncology).nodes
    assert [n.body for n in unmapped] == ["IO: Indication. Unnamed: 1: Landscape. Unnamed: 2: ID.",
                                          "IO: NSCLC. Unnamed: 1: Neoadj NSCLC. Unnamed: 2: 67e6."]
    md3 = ("## IO\n| IO | Unnamed: 1 | Unnamed: 2 |\n|---|---|---|\n| | | |\n"
           "| Indication | Landscape | ID |\n| NSCLC | Neoadj NSCLC | 67e6 |")
    (note3,) = mapped.extract(decoded_table("d_io3", "IO", md3), oncology).nodes   # a blank row under the title
    assert note3.body == "Indication: NSCLC. Landscape: Neoadj NSCLC. ID: 67e6."
    md2 = ("## N\n| Date | Summary | Unnamed: 2 |\n|---|---|---|\n"
           "| 2026-11-17 | Akeso data | |\n| 2026-11-15 | CRL | |")
    notes = TrackerExtractor(spec).extract(decoded_table("d_n", "N", md2), oncology).nodes
    assert [n.body for n in notes] == ["Date: 2026-11-17. Summary: Akeso data.",
                                       "Date: 2026-11-15. Summary: CRL."]


def test_tracker_escaped_pipe_stays_in_its_cell(oncology):
    """The decoder escapes a cell's own `|`; the row keeps its columns aligned."""
    md = "## T\n| Trial | Arm | N |\n|---|---|---|\n| TRIAL-1 | A \\| B | 40 |"
    spec = ExtractorSpec(genre="tracker", prompt="", entity_types=oncology.entity_types)
    (note,) = TrackerExtractor(spec).extract(decoded_table("d_p", "T", md), oncology).nodes
    assert note.body == "Trial: TRIAL-1. Arm: A | B. N: 40."


def test_registry_passes_a_tabular_genres_mapping(oncology):
    """A tabular genre's `field_entity_types` reaches its table reader."""
    genre = oncology.genres[0].model_copy(update={
        "name": "ci_database", "tabular": True, "field_entity_types": {"TRIAL ACRONYM": "trial"}})
    profile = oncology.model_copy(update={"genres": (*oncology.genres, genre)})
    reg = build_default_registry(profile, llm=FakeExtractLLM([]))
    md = "## W\n| PHG ID | TRIAL ACRONYM |\n|---|---|\n| 8e95 | EMBOLD-301 |"
    (note,) = reg.extract("ci_database", decoded_table("d_r", "W", md), profile).nodes
    assert [(r.surface, r.entity_type) for r in note.entity_refs] == [("EMBOLD-301", "trial")]


def test_tracker_mapped_list_keeps_parentheses_and_unmapped_values(oncology):
    """A mapped cell's list is not split inside parentheses; an untitled column keeps its value."""
    md = ("## T\n| PRODUCT NAME | Unnamed: 1 | Owner |\n|---|---|---|\n"
          "| DRX-1 (DX-8201; Drugzo), DRX-2 | note | Acme |")
    spec = ExtractorSpec(genre="tracker", prompt="", entity_types=oncology.entity_types)
    ext = TrackerExtractor(spec, entity_fields={"product  name": oncology.entity_types[0]})
    (note,) = ext.extract(decoded_table("d_t", "T", md), oncology).nodes
    assert [r.surface for r in note.entity_refs] == ["DRX-1 (DX-8201; Drugzo)", "DRX-2"]
    assert "Unnamed: 1: note" in note.body
    assert note.title == "DRX-1 (DX-8201; Drugzo), DRX-2"
