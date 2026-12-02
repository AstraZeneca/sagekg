"""Genre classification: cheap deterministic signals plus a cheap-model fallback.

Genre (not container format) routes extraction — one container holds many genres
needing different mechanisms. The classifier scores each genre the *profile*
declares from filename + structure + text-cue signals; when the best score is
weak it escalates to a cheap (CLASSIFY-tier) model, and if that is still weak the
result is flagged low-confidence and sent to the review queue (`low_confidence_genre`).

"Weak" means either the leader's own score is low or it is no better than the
runner-up; a tie is never resolved by declaration order.

The cue library here holds only cross-domain genres; a domain's own vocabulary is
declared by its profile (`GenreSpec.cues`) and unioned in, so adding a genre's cues
never needs an engine change.

A weak result has two distinct causes, and the reason code distinguishes them:
the genre is genuinely ambiguous (`low_confidence_genre`), or the document decoded
to no usable text (`empty_text_layer`, e.g. an image-only or scanned PDF). Both
route to the review queue; only the reason differs.

The LLM is an injected `GenreLLM` so tests can pass a fake.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel

from ..core import Authority, DomainProfile, Source
from ..core.enums import DocFormat
from ..core.profile import OTHER_GENRE, GenreSpec
from ..decode import DecodedDocument, meaningful_text_len
from ..llm import call_claude

#: Below this many characters of real (placeholder-stripped) text the document is
#: treated as empty or image-only rather than ambiguous; see `classify()`.
_EMPTY_TEXT_CHARS = 10

#: Quarantine reason for a document with no usable text (e.g. an image-only PDF).
#: Distinct from `low_confidence_genre`, where text was present but the genre ambiguous.
REASON_EMPTY_TEXT = "empty_text_layer"

#: Quarantine reason when the fallback model judged the document none of the declared kinds,
#: and with little confidence even in that: in practice text too garbled to read (OCR noise).
REASON_UNREADABLE_TEXT = "unreadable_text"

#: The fallback's confidence at which a document is extracted as `OTHER_GENRE`, below the
#: threshold a declared genre needs: `other` carries low authority and the generic prompt, so
#: a wrong `other` costs less than a wrong declared genre. A declared genre the fallback names
#: at this confidence, but below the threshold, is extracted as `other` too.
OTHER_THRESHOLD = 0.3

# Built-in signals for genres that occur across domains. Only genres the active profile
# declares are ever considered, and a genre the engine has never heard of falls back to
# matching its own name, so a profile can introduce a genre without touching this.
# A domain-specific genre declares its own tokens (`GenreSpec.filename_tokens`).
_FILENAME_TOKENS: dict[str, tuple[str, ...]] = {
    "poster": ("poster",),
    "deck": ("deck", "slides", "presentation"),
    "abstract": ("abstract",),
    "article": ("article", "paper", "manuscript", "journal"),
    "transcript": ("transcript", "earnings", "call"),
    "tracker": ("tracker", "trial-tracker", "pipeline"),
    "press": ("press", "pressrelease", "release", "announcement"),
}

#: Cues for cross-domain genres only; a domain's own genres declare theirs on the profile
#: (`GenreSpec.cues`).
_TEXT_CUES: dict[str, tuple[str, ...]] = {
    "abstract": ("background:", "methods:", "results:", "conclusions:"),
    # Article cues are markers specific to a peer-reviewed paper; generic section words
    # (introduction, methods, references) appear in many structured documents.
    "article": ("et al.", "doi:", "supplementary material", "peer-review", "cite this article"),
    "transcript": ("operator", "q&a", "thank you for joining"),
    "press": ("for immediate release", "announced today"),
}

# Weak format priors (format alone never decides). Only where the container itself
# implies the genre in any domain. What a standalone image is depends on the corpus,
# so the profile declares it (`GenreSpec.formats`).
_FORMAT_GENRE: dict[DocFormat, tuple[str, ...]] = {
    DocFormat.XLSX: ("tracker",),
    DocFormat.PPTX: ("deck",),
    DocFormat.DOCX: ("article",),
}


class Classification(BaseModel):
    genre: str | None
    confidence: float
    method: str  # "signals" | "llm"
    low_confidence: bool

    #: The quarantine reason when low_confidence: `low_confidence_genre`
    #: (ambiguous genre) or `empty_text_layer` (decoded to no usable text).
    reason_code: str = "low_confidence_genre"

    #: The LLM fallback's raw verdict, recorded whenever it ran, even if overruled
    #: (genre off-list or below threshold). `None` means the fallback never ran.
    #: Shown in quarantine diagnostics; see `diagnostic`.
    llm_genre: str | None = None
    llm_confidence: float | None = None

    def diagnostic(self) -> str:
        """One-line provenance of the classify decision for the quarantine/journal log.

        Starts with the `genre confidence {x}` token, which downstream tools parse,
        and appends the LLM fallback's verdict when it ran."""
        detail = f"genre confidence {self.confidence:.2f}"
        if self.llm_genre is not None:
            detail += f"; llm={self.llm_genre}@{self.llm_confidence:.2f}"
        return detail


class GenreLLM(Protocol):
    """Injectable cheap-model fallback: pick a genre from the declared set. `descriptions`
    maps a genre name to one line saying what kind of document it is (`genre_descriptions`)."""

    def classify(self, text: str, genres: list[str], *,
                 descriptions: dict[str, str] | None = None) -> tuple[str, float]: ...


#: The most characters of a genre's description shown to the fallback.
_DESCRIPTION_CHARS = 200


def genre_descriptions(profile: DomainProfile) -> dict[str, str]:
    """One line per genre for the fallback: the first sentence of the genre's extraction
    prompt, which says what kind of document it is ("This is a cover or transmittal letter…").
    A genre with no prompt gets no description, and the fallback sees its name only."""
    out: dict[str, str] = {}
    for g in profile.genres:
        text = " ".join((g.extract_prompt or "").split())
        if not text:
            continue
        first = re.split(r"(?<=[.;])\s", text, maxsplit=1)[0]
        out[g.name] = first[:_DESCRIPTION_CHARS]
    return out


#: The decoders' own annotations: a leading diagnostics block
#: (`=== Document parser messages ===` up to the first blank line) and structural
#: page/slide markers (`<!-- pdf-page: N -->`).
_DIAG_BLOCK = re.compile(r"\A\s*={2,}[^\n]*={2,}\n(?:[^\n]+\n)*")
_STRUCT_MARKER = re.compile(r"<!--[^>]*-->")


def strip_decoder_annotations(text: str) -> str:
    """Return a copy of the text without the decoders' own annotations.

    Used only for the narrow window handed to the cheap-model fallback, where parser
    chatter would take a large share of what the model reads. Stored text is never
    changed: later stages and the GIGO gate use the annotations as decode provenance.
    """
    return _STRUCT_MARKER.sub("", _DIAG_BLOCK.sub("", text)).lstrip()


class LlmGenreClassifier:
    """The real CLASSIFY-tier fallback via the `claude` CLI."""

    def __init__(self, *, settings: str | None = None) -> None:
        self._settings = settings

    def classify(self, text: str, genres: list[str], *,
                 descriptions: dict[str, str] | None = None) -> tuple[str, float]:
        other = (f"`{OTHER_GENRE}` means the document is none of the other kinds; choose it "
                 f"rather than the nearest one.\n") if OTHER_GENRE in genres else ""
        if descriptions:
            menu = "Genres:\n" + "\n".join(
                f"- {g}: {descriptions[g]}" if descriptions.get(g) else f"- {g}"
                for g in genres) + "\n"
        else:
            menu = f"Genres: {', '.join(genres)}.\n"
        prompt = (
            f"{menu}"
            "Reply with exactly one genre name from that list, then a space, then "
            "a 0..1 confidence. Nothing else.\n"
            f"{other}\n"
            f"Document (truncated):\n{text[:2000]}"
        )
        out = call_claude(prompt, tier="CLASSIFY", settings=self._settings).strip()
        parts = out.split()
        genre = parts[0] if parts else ""
        # A reply with no readable confidence is not evidence of one: 0, so it cannot pass.
        try:
            conf = float(parts[1]) if len(parts) > 1 else 0.0
        except ValueError:
            conf = 0.0
        return genre, conf


#: How much decoded text the deterministic cue scan reads. The scan is a substring
#: match with no LLM cost, so the bound only caps very large documents; it is wide
#: enough to reach cues that are not front-loaded (e.g. design fields after several
#: KB of record metadata). The LLM fallback has its own window (`_LLM_PREP_CHARS`).
_CUE_SCAN_CHARS = 20000

#: How much text is prepared for the cheap-model fallback before its own truncation.
#: Sized well above that truncation so stripping our decoders' annotations still leaves
#: a full window of real text.
_LLM_PREP_CHARS = 8000

#: A filename token match alone is strong evidence, and sets the confidence scale.
_STRONG_SIGNAL_SCORE = 3.0

#: Ceiling on the text-cue term. Equal to `_STRONG_SIGNAL_SCORE` so cue evidence alone
#: can be decisive when filenames carry no genre (e.g. hash-named object stores); the
#: margin term keeps that from promoting confusable genres.
_CUE_SCORE_CAP = 3.0

#: Scale for the margin term: how far the leader must beat the runner-up to be fully
#: trusted. Two independent cues' worth of separation.
_MARGIN_SCALE = 2.0


def _cues_for(spec: GenreSpec) -> tuple[str, ...]:
    """The genre's cues: the built-in library unioned with the profile's own.

    Union, so profile cues never drop a built-in; de-duplicated so a cue declared in
    both places scores once."""
    declared = tuple(c.lower() for c in spec.cues)
    return tuple(dict.fromkeys(_TEXT_CUES.get(spec.name, ()) + declared))


def _filename_tokens_for(spec: GenreSpec) -> tuple[str, ...]:
    """Name fragments for the genre: built-ins, the profile's own, and the genre name
    itself (the sensible default for any genre the engine has never heard of)."""
    declared = tuple(t.lower() for t in spec.filename_tokens)
    return tuple(dict.fromkeys(_FILENAME_TOKENS.get(spec.name, (spec.name,)) + declared))


def _token_in(token: str, fname: str) -> bool:
    """A filename token matches at a word start and does not run on into a longer word:
    `coa` matches `CoA_123.pdf` and `coa2024.pdf` but not `Marsha` for `sha` or `testplan`
    for `stp`."""
    return re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z])", fname) is not None


def _signal_scores(decoded: DecodedDocument, specs: Sequence[GenreSpec]) -> dict[str, float]:
    fname = decoded.source.filename.lower()
    text_low = decoded.text[:_CUE_SCAN_CHARS].lower()
    fmt = decoded.source.format
    scores: dict[str, float] = {s.name: 0.0 for s in specs}
    for spec in specs:
        g = spec.name
        if any(_token_in(t, fname) for t in _filename_tokens_for(spec)):
            scores[g] += _STRONG_SIGNAL_SCORE
        if g in _FORMAT_GENRE.get(fmt, ()) or fmt in spec.formats:  # type: ignore[arg-type]
            scores[g] += 1.0
        scores[g] += min(_CUE_SCORE_CAP, sum(1.0 for c in _cues_for(spec) if c in text_low))
    return scores


def _confidence(scores: dict[str, float]) -> float:
    """Map signal scores to a 0..1 confidence from the leader's strength and its
    margin over the runner-up.

    A tie yields zero confidence, so it goes to the cheap-model fallback instead of
    being decided by declaration order. Where the leader has no rival the margin term
    has no effect.
    """
    ranked = sorted(scores.values(), reverse=True)
    leader = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else 0.0
    return min(1.0, leader / _STRONG_SIGNAL_SCORE, (leader - runner_up) / _MARGIN_SCALE)


def classify(
    decoded: DecodedDocument,
    profile: DomainProfile,
    *,
    llm: GenreLLM | None = None,
    threshold: float = 0.5,
) -> Classification:
    """Classify a decoded document's genre. Signals first, LLM fallback if weak."""
    genres = [g.name for g in profile.genres]
    if not genres:
        return Classification(genre=None, confidence=0.0, method="signals", low_confidence=True)

    # Empty-text guard: with no usable text there is nothing to classify. Short-circuit
    # before signals and the LLM, which could otherwise invent a confident genre from
    # placeholder noise. The document still routes to the review queue.
    if meaningful_text_len(decoded.text) < _EMPTY_TEXT_CHARS:
        return Classification(
            genre=None, confidence=0.0, method="signals",
            low_confidence=True, reason_code=REASON_EMPTY_TEXT,
        )

    scores = _signal_scores(decoded, profile.genres)
    best = max(scores, key=lambda g: scores[g])
    confidence = _confidence(scores)

    if confidence >= threshold:
        return Classification(
            genre=best, confidence=confidence, method="signals", low_confidence=False
        )

    # Weak signals -> escalate to the cheap model, if available. Record its verdict
    # either way (`llm_genre`/`llm_confidence`) so a later quarantine can show what
    # the model actually guessed, not just the signal score. The model may also answer
    # `OTHER_GENRE`: the document is none of the declared kinds.
    llm_genre: str | None = None
    llm_conf: float | None = None
    if llm is not None:
        choices = genres if OTHER_GENRE in genres else [*genres, OTHER_GENRE]
        llm_genre, llm_conf = llm.classify(
            strip_decoder_annotations(decoded.text[:_LLM_PREP_CHARS]), choices,
            descriptions=genre_descriptions(profile),
        )
        if llm_genre in choices and llm_conf >= threshold:
            return Classification(
                genre=llm_genre, confidence=llm_conf, method="llm", low_confidence=False,
                llm_genre=llm_genre, llm_confidence=llm_conf,
            )
        if llm_genre in choices and llm_conf >= OTHER_THRESHOLD:
            return Classification(
                genre=OTHER_GENRE, confidence=llm_conf, method="llm", low_confidence=False,
                llm_genre=llm_genre, llm_confidence=llm_conf,
            )

    # Still weak -> review queue as an ambiguous genre, keeping the best guess and the
    # LLM verdict (if any) for triage.
    return Classification(
        genre=best, confidence=confidence, method="signals", low_confidence=True,
        llm_genre=llm_genre, llm_confidence=llm_conf,
        reason_code=REASON_UNREADABLE_TEXT if llm_genre == OTHER_GENRE else "low_confidence_genre",
    )


def apply_authority(source: Source, genre: str, profile: DomainProfile) -> Source:
    """Set the Source's authority tier from the classified genre."""
    authority: Authority = profile.authority_for_genre(genre)
    return source.model_copy(update={"authority": authority})
