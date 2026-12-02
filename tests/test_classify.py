"""Genre classification: labeled samples classify; low-confidence falls back."""

from __future__ import annotations

from ekg.classify import apply_authority, classify
from ekg.classify.classify import strip_decoder_annotations
from ekg.core import Authority, DocFormat, Source
from ekg.core.profile import DomainProfile, GenreSpec
from ekg.decode import decode
from ekg.decode.types import DecodedDocument, DecodedUnit
from ekg.profiles import get_profile, list_profiles

from _fakes import FakeGenreLLM, write_doc


def test_filename_signal_classifies(tmp_path, oncology):
    p = write_doc(tmp_path, "KEYNOTE-poster.md", "TRIAL-1 forest plot hazard ratio 0.58.")
    c = classify(decode(p, sources_dir=tmp_path), oncology)
    assert c.genre == "poster" and not c.low_confidence and c.method == "signals"
    # A leader that beats every rival outright is fully confident: the margin term does
    # not reduce an unambiguous call.
    assert c.confidence == 1.0


def test_text_cue_signal_classifies(tmp_path, oncology):
    p = write_doc(tmp_path, "doc.md", "Background: X. Methods: Y. Results: HR 0.7. Conclusions: Z.")
    c = classify(decode(p, sources_dir=tmp_path), oncology)
    assert c.genre == "abstract" and not c.low_confidence


def test_format_prior_classifies_tracker(oncology):
    src = Source(doc_id="t", filename="data.xlsx", rel_path="data.xlsx", content_hash="h", format=DocFormat.XLSX)
    decoded = DecodedDocument(source=src, text="| Trial |\n|---|\n| TRIAL-1 |",
                              units=[DecodedUnit(kind="sheet", name="S", text="x")])
    assert classify(decoded, oncology).genre == "tracker"


def test_low_confidence_routes_to_review(tmp_path, oncology):
    p = write_doc(tmp_path, "mystery.md", "lorem ipsum dolor sit amet")
    c = classify(decode(p, sources_dir=tmp_path), oncology)
    assert c.low_confidence and c.reason_code == "low_confidence_genre"


# pymupdf4llm output on a 2-page image-only PDF: only image placeholders + empty
# headers, no real text. Reused across the empty-text guard tests.
_IMAGE_ONLY_TEXT = (
    "## \n\n**==> picture [756 x 426] intentionally omitted <==**\n\n"
    "## \n\n**==> picture [612 x 792] intentionally omitted <==**\n"
)


def _image_only_decoded():
    src = Source(doc_id="img", filename="scan.pdf", rel_path="scan.pdf",
                 content_hash="h", format=DocFormat.PDF)
    return DecodedDocument(source=src, text=_IMAGE_ONLY_TEXT,
                           units=[DecodedUnit(kind="page", index=1, text=_IMAGE_ONLY_TEXT)])


def test_empty_text_layer_gets_honest_reason(oncology):
    """An image-only doc (placeholders only) routes to review with `empty_text_layer`, not
    `low_confidence_genre`; the guard short-circuits before scoring, so genre is None."""
    c = classify(_image_only_decoded(), oncology)
    assert c.low_confidence and c.reason_code == "empty_text_layer" and c.genre is None


def test_empty_text_guard_beats_overconfident_llm(oncology):
    """The empty-text guard fires before the LLM fallback, so a confident LLM guess on an
    image-only doc still yields `empty_text_layer`."""
    c = classify(_image_only_decoded(), oncology, llm=FakeGenreLLM("abstract", confidence=0.99))
    assert c.low_confidence and c.reason_code == "empty_text_layer" and c.method != "llm"


def test_real_thin_text_stays_low_confidence_genre(oncology):
    """A doc with real but unclassifiable text keeps `low_confidence_genre`; the empty-text
    reason is only for docs with no text."""
    src = Source(doc_id="thin", filename="mystery.pdf", rel_path="mystery.pdf",
                 content_hash="h", format=DocFormat.PDF)
    decoded = DecodedDocument(source=src, text="lorem ipsum dolor sit amet consectetur",
                              units=[DecodedUnit(kind="page", index=1, text="lorem ipsum")])
    c = classify(decoded, oncology)
    assert c.low_confidence and c.reason_code == "low_confidence_genre"


def test_low_confidence_llm_fallback(tmp_path, oncology):
    p = write_doc(tmp_path, "mystery.md", "lorem ipsum dolor sit amet")
    c = classify(decode(p, sources_dir=tmp_path), oncology, llm=FakeGenreLLM("article"))
    assert c.genre == "article" and c.method == "llm" and not c.low_confidence


def test_diagnostic_records_overruled_llm_verdict(tmp_path, oncology):
    """An overruled LLM fallback verdict (off-list or sub-threshold) is still recorded and
    shown in diagnostic()."""
    p = write_doc(tmp_path, "mystery.md", "lorem ipsum dolor sit amet")
    # A guess below even OTHER_THRESHOLD (0.20 < 0.30) -> overruled -> quarantine, but recorded.
    c = classify(decode(p, sources_dir=tmp_path), oncology,
                 llm=FakeGenreLLM("poster", confidence=0.20))
    assert c.low_confidence and c.reason_code == "low_confidence_genre"
    assert c.llm_genre == "poster" and c.llm_confidence == 0.20
    assert c.diagnostic() == "genre confidence 0.00; llm=poster@0.20"


def test_diagnostic_omits_llm_when_it_did_not_run(oncology):
    """diagnostic() has no LLM token when the fallback never ran, and keeps the
    `genre confidence {x}` token that downstream tooling parses."""
    # empty-text short-circuit: llm never consulted
    c_empty = classify(_image_only_decoded(), oncology, llm=FakeGenreLLM("abstract"))
    assert c_empty.llm_genre is None
    assert c_empty.diagnostic() == "genre confidence 0.00" and "llm=" not in c_empty.diagnostic()


# --- Confidence accounts for the margin; cues can be decisive; cues are profile-declarable.
# --- Two genres with disjoint declared cues, so a document can score exactly equally for
# --- both without depending on the built-in library.
def _two_genre_profile(order: tuple[str, str] = ("alpha", "beta")) -> DomainProfile:
    specs = {
        "alpha": GenreSpec(name="alpha", authority=Authority.HIGH,
                           cues=("alpha one", "alpha two", "alpha three")),
        "beta": GenreSpec(name="beta", authority=Authority.MEDIUM,
                          cues=("beta one", "beta two", "beta three")),
    }
    return DomainProfile(name="two", version="t", entity_types=("thing",),
                         genres=tuple(specs[n] for n in order))


def _doc(text: str, filename: str = "d_0123456789abcdef.txt") -> DecodedDocument:
    """A content-addressed filename, as a hash-named object store produces: the
    filename signal is dead, so text cues are the only live evidence."""
    src = Source(doc_id="d", filename=filename, rel_path=filename,
                 content_hash="h", format=DocFormat.TXT)
    return DecodedDocument(source=src, text=text,
                           units=[DecodedUnit(kind="page", index=1, text=text)])


def test_tie_is_low_confidence_regardless_of_declaration_order():
    """A tie is low confidence with confidence 0.0, in either genre declaration order."""
    text = "alpha one and alpha two, beta one and beta two."
    for order in (("alpha", "beta"), ("beta", "alpha")):
        c = classify(_doc(text), _two_genre_profile(order))
        assert c.low_confidence, f"tie accepted with declaration order {order}"
        assert c.confidence == 0.0


def test_accumulated_cues_can_be_decisive():
    """Three cues of one genre and none of any rival reach full confidence, so text cues
    alone can decide when filenames carry no genre."""
    c = classify(_doc("alpha one, alpha two, alpha three."), _two_genre_profile())
    assert c.genre == "alpha" and not c.low_confidence and c.confidence == 1.0


def test_single_cue_still_escalates():
    """A single cue stays below the confidence threshold and goes to the arbiter."""
    c = classify(_doc("alpha one only."), _two_genre_profile())
    assert c.low_confidence and c.confidence < 0.5


def test_profile_declared_cues_union_with_the_builtin_library(tmp_path):
    """Profile cues extend the engine's built-in cues for that genre rather than replace them."""
    profile = DomainProfile(
        name="u", version="t", entity_types=("thing",),
        genres=(GenreSpec(name="abstract", cues=("trial in progress",)),),
    )
    declared = classify(_doc("This is a Trial in Progress submission."), profile)
    builtin = classify(_doc("Background: x. Methods: y. Results: z."), profile)
    assert declared.genre == "abstract" and builtin.genre == "abstract"


def test_tie_without_an_llm_returns_a_classification_not_an_error():
    """A tie with no LLM returns a low-confidence best guess for triage, not an exception."""
    c = classify(_doc("alpha one, alpha two, beta one, beta two."),
                 _two_genre_profile(), llm=None)
    assert c.genre in {"alpha", "beta"} and c.low_confidence
    assert c.reason_code == "low_confidence_genre"


# --- The decoders' own annotations are noise in the arbiter's window.
_DECODER_PREAMBLE = (
    "=== Document parser messages ===\n"
    "Using Tesseract for OCR processing.\n"
    "OCR on page.number=0/1.\n\n"
    "<!-- pdf-page: 1 -->\n"
)


class RecordingGenreLLM:
    """A CLASSIFY fallback that records the text it was handed."""

    def __init__(self, genre: str = "alpha", confidence: float = 0.9) -> None:
        self._genre, self._conf = genre, confidence
        self.seen: str | None = None

    def classify(self, text: str, genres: list[str], **kw) -> tuple[str, float]:
        self.seen = text
        return self._genre, self._conf


def test_decoder_annotations_are_stripped_from_the_arbiter_window():
    """Decoder annotations are stripped from the text the LLM fallback sees; its input is
    short, so parser messages would take a large share of it."""
    llm = RecordingGenreLLM()
    decoded = _doc(_DECODER_PREAMBLE + "Dear Dr. Smith: your application is approved.")
    classify(decoded, _two_genre_profile(), llm=llm)
    assert llm.seen is not None
    assert "Tesseract" not in llm.seen and "pdf-page" not in llm.seen
    assert llm.seen.startswith("Dear Dr. Smith")
    # The document itself is untouched: later stages and the GIGO gate read the annotations.
    assert decoded.text.startswith("=== Document parser messages ===")


def test_annotation_stripper_is_a_noop_on_clean_text():
    clean = "Inclusion criteria: adults. Primary outcome: overall survival."
    assert strip_decoder_annotations(clean) == clean


def test_profile_can_declare_filename_tokens_and_a_format_prior():
    """A profile genre can declare filename tokens and a format prior, like cues."""
    profile = DomainProfile(
        name="f", version="t", entity_types=("thing",),
        genres=(GenreSpec(name="permit", filename_tokens=("prm", "permit-app")),
                GenreSpec(name="scan", formats=(DocFormat.IMAGE,),
                          cues=("one", "two", "three"))),
    )
    assert classify(_doc("nothing here", filename="2024-PRM-14.pdf"), profile).genre == "permit"
    # A genre the engine has never heard of still falls back to matching its own name.
    assert classify(_doc("nothing here", filename="permit.pdf"), profile).genre == "permit"


def test_relocated_domain_signals_still_classify():
    """Domain signals declared on profiles (manufacturing filename tokens, pharma poster
    cues) classify their documents."""
    mfg = get_profile("manufacturing")
    assert classify(_doc("no cues at all", filename="WO-2231-work-order.pdf"), mfg).genre \
        == "work_order"
    pharma = get_profile("pharma")
    c = classify(_doc("Hazard ratio 0.58 with a forest plot of subgroups.",
                      filename="d_0123456789abcdef.txt"), pharma)
    assert c.genre == "poster"


def test_finer_grained_corpus_genres_map_onto_a_declared_genre():
    """Finer corpus labels map onto an existing genre rather than adding one per label.

    A Drugs@FDA summary review is a `regulatory_review`; a near-duplicate genre would split
    the margin between the two.
    """
    pharma = get_profile("pharma")
    names = {g.name for g in pharma.genres}
    assert "regulatory_summary" not in names and "regulatory_other" not in names
    review = next(g for g in pharma.genres if g.name == "regulatory_review")
    assert "summary review" in review.cues
    assert review.authority is Authority.HIGH


def test_declared_cues_are_genre_language_not_one_source_schema():
    """Every declared cue is lowercase genre language, not a serializer key or schema literal.

    A schema-shaped cue would tie classification to one source's rendering of a record.
    """
    forbidden = ("**", "_module", "struct", "{", "}", "<", ">", "://")
    for name in list_profiles():
        for spec in get_profile(name).genres:
            for cue in spec.cues:
                assert cue == cue.lower(), f"{name}/{spec.name}: cue {cue!r} is not lowercase"
                for token in forbidden:
                    assert token not in cue, f"{name}/{spec.name}: cue {cue!r} looks like a schema key"


def test_authority_from_genre(tmp_path, oncology):
    p = write_doc(tmp_path, "x.md", "y")
    src = decode(p, sources_dir=tmp_path).source
    assert apply_authority(src, "article", oncology).authority is Authority.HIGH
    assert apply_authority(src, "poster", oncology).authority is Authority.LOW


# --- the implicit `other` genre and whole-word filename tokens -----------------------------

def test_the_fallback_may_answer_other_and_that_is_a_placement():
    from ekg.classify.classify import classify
    from ekg.core.profile import OTHER_GENRE

    class LLM:
        def __init__(self):
            self.seen = None

        def classify(self, text, genres, **kw):
            self.seen = list(genres)
            return OTHER_GENRE, 0.9

    prof = _two_genre_profile()
    llm = LLM()
    c = classify(_doc("an unrelated memo about parking spaces " * 20, "memo.txt"), prof, llm=llm)
    assert OTHER_GENRE in llm.seen
    assert (c.genre, c.method, c.low_confidence) == (OTHER_GENRE, "llm", False)
    assert prof.authority_for_genre(OTHER_GENRE).value == "low"


def test_a_filename_token_matches_whole_words_only():
    from ekg.classify.classify import _token_in
    assert _token_in("coa", "coa_123.pdf") and _token_in("coa", "batch coa2024.pdf")
    assert not _token_in("sha", "tushar notes.pdf") and not _token_in("stp", "testplan.docx")


def test_the_fallback_is_told_what_each_genre_is():
    from ekg.classify.classify import classify, genre_descriptions
    prof = _two_genre_profile()
    prof = prof.model_copy(update={"genres": (
        prof.genres[0].model_copy(update={"extract_prompt": "This is an alpha record. More text."}),
        prof.genres[1])})
    assert genre_descriptions(prof) == {"alpha": "This is an alpha record."}

    class LLM:
        def classify(self, text, genres, *, descriptions=None):
            self.descriptions = descriptions
            return "alpha", 0.9

    llm = LLM()
    classify(_doc("nothing matching here " * 30), prof, llm=llm)
    assert llm.descriptions == {"alpha": "This is an alpha record."}


# --- The fallback's `other`, and declared genres it names below the threshold.

def test_fallback_other_is_extracted_from_other_threshold(tmp_path, oncology):
    from ekg.classify.classify import OTHER_THRESHOLD
    from ekg.core.profile import OTHER_GENRE
    p = write_doc(tmp_path, "mystery.md", "lorem ipsum dolor sit amet")
    d = decode(p, sources_dir=tmp_path)
    ok = classify(d, oncology, llm=FakeGenreLLM(OTHER_GENRE, confidence=OTHER_THRESHOLD))
    assert not ok.low_confidence and ok.genre == OTHER_GENRE and ok.method == "llm"
    low = classify(d, oncology, llm=FakeGenreLLM(OTHER_GENRE, confidence=OTHER_THRESHOLD - 0.01))
    assert low.low_confidence and low.reason_code == "unreadable_text"


def test_a_declared_genre_below_the_threshold_is_extracted_as_other(tmp_path, oncology):
    from ekg.core.profile import OTHER_GENRE
    p = write_doc(tmp_path, "mystery.md", "lorem ipsum dolor sit amet")
    c = classify(decode(p, sources_dir=tmp_path), oncology, llm=FakeGenreLLM("poster", confidence=0.45))
    assert not c.low_confidence and c.genre == OTHER_GENRE
    assert c.llm_genre == "poster" and c.llm_confidence == 0.45


def test_a_fallback_at_the_threshold_behaves_as_before(tmp_path, oncology):
    from ekg.core.profile import OTHER_GENRE
    p = write_doc(tmp_path, "mystery.md", "lorem ipsum dolor sit amet")
    d = decode(p, sources_dir=tmp_path)
    assert classify(d, oncology, llm=FakeGenreLLM("poster", confidence=0.5)).genre == "poster"
    assert classify(d, oncology, llm=FakeGenreLLM(OTHER_GENRE, confidence=0.5)).genre == OTHER_GENRE
