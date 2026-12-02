"""Adapter: score documents with the shipped classifier, not a re-implementation.

`EkgScoringPort` synthesises the minimal `DecodedDocument` the engine needs and calls the real
`_signal_scores`, `_confidence` and `meaningful_text_len`, so every accuracy, confidence or
escalation figure the assay reports traces to engine code.

The LLM fallback is omitted: `classify()` escalates a low-confidence document to a cheap
model, and this port stops at the deterministic layer. The LLM verdict is not a profile
surface, and a deterministic port is free and reproducible. Accuracy figures from this port
are deterministic-layer figures, a lower bound on the shipped pipeline.

Corpus caveat: `_signal_scores` uses filename tokens (+3.0), a format prior (+1.0) and text
cues (capped at +3.0). On a content-addressed corpus (`d_<hash>.txt`, no original filename or
container format) the first two are inert and the score is cue-only, so accuracy there is a
cue-only lower bound. `synthetic_filename` makes that choice explicit.
"""

from __future__ import annotations

from pathlib import Path

from ekg.adapt.contract import Decision, DocRecord  # noqa: E402
from ekg.core.provenance import git_sha  # noqa: E402


def engine_default_threshold(module=None) -> float:
    """`classify()`'s own `threshold=` keyword default, read from its signature.

    Read, never copied. Raises if the keyword is gone, since that means the engine's routing
    contract changed.
    """
    import inspect
    from importlib import import_module

    C = module or import_module("ekg.classify.classify")
    param = inspect.signature(C.classify).parameters["threshold"]
    if param.default is inspect.Parameter.empty:
        raise RuntimeError("sagekg classify() no longer has a default threshold")
    return float(param.default)


def engine_cue_scan_chars(module=None) -> int:
    """The engine's cue window, read from the engine and never copied.

    A module-level accessor because the assay measures cues on a bare corpus with no profile
    in force, so there is no `ProfileSnapshot` or `EkgScoringPort` to ask.
    `test_engine_accessors_work_with_ekg_off_sys_path` checks it resolves without ekg on
    `sys.path`.
    """
    from importlib import import_module

    C = module or import_module("ekg.classify.classify")
    return int(C._CUE_SCAN_CHARS)


class EkgScoringPort:
    """`ScoringPort` implemented against live ekg code.

    `profile` is the live `DomainProfile` (not the snapshot) because `_signal_scores` takes
    `GenreSpec` objects. Read-only: nothing here writes `ekg/profiles/*.json`.
    """

    def __init__(self, profile, *, threshold: float | None = None,
                 use_filenames: bool = True):
        from importlib import import_module
        # `from ekg.classify import classify` binds the re-exported function; the internals
        # (_cues_for, the constants) live on the module.
        C = import_module("ekg.classify.classify")

        # None -> read the engine's own keyword default rather than restate it.
        if threshold is None:
            threshold = engine_default_threshold(C)
        self._C = C
        self._profile = profile
        self._specs = list(profile.genres)
        self._threshold = threshold
        self._use_filenames = use_filenames
        # `mark_dirty=True`: a number measured against edited source is not reproducible from
        # the sha alone, so the stamp records it.
        rev = git_sha(mark_dirty=True, default="unknown")
        self.origin = (
            f"ekg.classify.classify@{rev} "
            f"(deterministic layer only; threshold={threshold})"
        )

    # -- ScoringPort ------------------------------------------------------------------

    def score(self, text: str, doc: DocRecord) -> dict[str, float]:
        decoded = self._decoded(text, doc)
        return self._C._signal_scores(decoded, self._specs)

    def confidence(self, scores: dict[str, float]) -> float:
        return self._C._confidence(scores)

    def threshold(self) -> float:
        return self._threshold

    # -- extras the audit uses -------------------------------------------------------

    def is_empty_text(self, text: str) -> bool:
        """The engine's empty-text short-circuit (`REASON_EMPTY_TEXT`).

        Counted separately from a low-confidence genre, so an image-only document does not
        count against cue coverage."""
        return self._C.meaningful_text_len(text) < self._C._EMPTY_TEXT_CHARS

    def decide(self, text: str, doc: DocRecord) -> Decision:
        """The deterministic-layer routing outcome for one document.

        Mirrors `classify()`'s control flow with the LLM branch removed: empty-text guard
        first, then signals, then the threshold. A doc below threshold still reports its
        best guess, exactly as `classify()` does for triage.

        `max(scores, key=...)` reproduces the engine's tie-breaking (profile declaration
        order wins). The `scores` vector is returned in the `Decision` so callers can see
        ties.
        """
        if self.is_empty_text(text):
            return Decision(None, 0.0, True, self._C.REASON_EMPTY_TEXT, {})
        scores = self.score(text, doc)
        if not scores:
            return Decision(None, 0.0, True, None, {})
        best = max(scores, key=lambda g: scores[g])
        conf = self.confidence(scores)
        return Decision(best, conf, conf < self._threshold, None, scores)

    def scan_window(self) -> int:
        return self._C._CUE_SCAN_CHARS

    # -- internals -------------------------------------------------------------------

    def _decoded(self, text: str, doc: DocRecord):
        """Build the smallest `DecodedDocument` `_signal_scores` will accept.

        `Source` validates `rel_path` is relative, so the synthetic path is relative by
        construction. `content_hash` is required by the model but never read by the
        scorer; a placeholder suffices because the assay mints no provenance.
        """
        from ekg.core.enums import DocFormat  # noqa: F401
        from ekg.core.models import Source
        from ekg.decode.types import DecodedDocument

        filename = self.synthetic_filename(doc) if self._use_filenames else doc.doc_id
        source = Source(
            doc_id=doc.doc_id,
            filename=filename,
            rel_path=doc.text_path.lstrip("/") if doc.text_path else f"{doc.doc_id}.txt",
            content_hash=doc.content_hash or f"assay:{doc.doc_id}",
            format=self._fmt(doc.fmt),
        )
        return DecodedDocument(source=source, text=text)

    @staticmethod
    def synthetic_filename(doc: DocRecord) -> str:
        """The filename presented to the scorer.

        `DocRecord.filename` when the corpus supplies one; otherwise the content-addressed
        basename (`d_<hash>.txt`), which carries no genre signal. A genre-bearing name is
        never fabricated, since that would leak the label into the input.
        """
        if doc.filename:
            return doc.filename.lower()
        return Path(doc.text_path).name.lower() if doc.text_path else doc.doc_id.lower()

    def _fmt(self, name: str):
        """`DocRecord.fmt` -> the engine's `DocFormat`.

        Falls back to TXT for an unrecognised name, because TXT contributes no format prior
        (`_FORMAT_GENRE` maps XLSX->tracker, PPTX->deck, DOCX->article), so an unknown format
        is inert.
        """
        from ekg.core.enums import DocFormat

        try:
            return DocFormat(str(name).lower())
        except ValueError:
            return DocFormat.TXT


