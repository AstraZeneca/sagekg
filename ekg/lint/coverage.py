"""Source coverage: how much of each decoded document is represented in the notes drawn from it.

Extraction keeps only the passages it judges worth keeping and leaves no record of the rest, so
this module measures that gap. It does not decide what should have been kept: extraction is
selective by design, so a low number is not a defect and this check never fails a run. Its output
is the residue, the passages with the rarest content in the corpus that reached no note.

No authored vocabulary is used. A token counts as distinctive if it is rare by document frequency
over the decoded corpus itself, as `query.guardrails.informative_terms` does for a query, so the
check works on any domain's corpus.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from pydantic import BaseModel, Field

from ..core import Tier
from ..decode import artefact
from ..store import KnowledgeStore

_log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\w+")
_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")

#: a token in more than this fraction of the measured documents is not distinctive.
_COMMON_DOC_FRACTION = 0.5
#: a passage with fewer distinctive tokens than this is not measured (headings, table cells).
_MIN_DISTINCTIVE = 3
#: fraction of a passage's distinctive tokens that must appear in the source's notes for the passage
#: to count as represented. Below 1.0 because notes paraphrase.
_TOKEN_RECALL_MIN = 0.6
#: sources measured per run, ordered by doc_id so the sample is stable across runs. Bounds the
#: cost of reading full texts; coverage is a corpus-level statistic, so a sample suffices.
_MAX_SOURCES = 200
#: residue passages kept, worst first.
_MAX_RESIDUE = 40
#: below this, the log line is a WARNING rather than INFO. A smoke floor that flags extraction
#: barely emitting, not a quality target.
_COVERAGE_WARN_BELOW = 0.20


class ResiduePassage(BaseModel):
    """One passage of a decoded document that reached no note, with what made it distinctive."""
    doc_id: str
    filename: str
    text: str
    distinctive: list[str] = Field(default_factory=list)


class SourceCoverage(BaseModel):
    """The measurement. `coverage` is represented / measurable passages over the sampled sources."""
    sources_measured: int = 0
    passages: int = 0            # measurable passages (>= _MIN_DISTINCTIVE distinctive tokens)
    represented: int = 0
    residue: list[ResiduePassage] = Field(default_factory=list)
    skipped_no_text: int = 0     # sources with no decoded text on disk (nothing to compare against)

    @property
    def coverage(self) -> float:
        """1.0 when nothing was measurable; `passages` says whether the number is meaningful."""
        return self.represented / self.passages if self.passages else 1.0


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def measure_source_coverage(store: KnowledgeStore, dump_root: Path | None,
                            *, max_sources: int = _MAX_SOURCES) -> SourceCoverage:
    """Measure how much of each decoded document is represented by the notes drawn from it.

    Needs the decoded text, in the directory the store records for `decode` (`decoded_text/md/`,
    `decoded_text/txt/`, or the legacy flat `decoded_text/`; see `ekg.decode.artefact`). Absent
    that directory the measurement is skipped and an empty result returned, rather than reporting
    zero coverage."""
    out = SourceCoverage()
    if dump_root is None:
        return out
    txt_dir = Path(dump_root)
    if not txt_dir.is_dir():
        _log.info("lint: no decoded text at %s — source coverage not measured", txt_dir)
        return out

    notes_by_doc: dict[str, set[str]] = {}
    for note in store.query(tier=Tier.PRIMARY.value):
        doc_id = note.source_provenance.doc_id if note.source_provenance else None
        if doc_id:
            notes_by_doc.setdefault(doc_id, set()).update(_tokens(f"{note.title}\n{note.body}"))
    if not notes_by_doc:
        return out

    doc_ids = sorted(notes_by_doc)[:max_sources]
    texts: dict[str, str] = {}
    for doc_id in doc_ids:
        path = artefact.doc_path(txt_dir, doc_id)
        if not path.is_file():
            out.skipped_no_text += 1
            continue
        try:
            texts[doc_id] = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:  # an unreadable dump is a missing measurement, not a lint failure
            _log.info("lint: could not read %s (%s)", path, exc)
            out.skipped_no_text += 1
    if not texts:
        return out

    # Document frequency over the sampled decoded documents. Computed here rather than read from
    # the FTS index, because the index only holds text that became a node.
    df: dict[str, int] = {}
    for text in texts.values():
        for tok in _tokens(text):
            df[tok] = df.get(tok, 0) + 1
    common_cap = max(1, int(len(texts) * _COMMON_DOC_FRACTION))

    residue: list[ResiduePassage] = []
    for doc_id, text in texts.items():
        src = store.get_source(doc_id)
        filename = src.filename if src else doc_id
        note_tokens = notes_by_doc.get(doc_id, set())
        out.sources_measured += 1
        for passage in _SENT_SPLIT.split(text):
            passage = passage.strip()
            if not passage:
                continue
            distinctive = sorted(t for t in _tokens(passage)
                                 if df.get(t, 0) <= common_cap and not t.isdigit())
            if len(distinctive) < _MIN_DISTINCTIVE:
                continue
            out.passages += 1
            hit = sum(1 for t in distinctive if t in note_tokens)
            if hit / len(distinctive) >= _TOKEN_RECALL_MIN:
                out.represented += 1
            else:
                residue.append(ResiduePassage(
                    doc_id=doc_id, filename=filename, text=passage[:400],
                    distinctive=[t for t in distinctive if t not in note_tokens][:12]))

    # Worst first: rank by the count of unmatched distinctive tokens, not the fraction, so a long
    # passage that lost everything outranks a short one.
    residue.sort(key=lambda r: -len(r.distinctive))
    out.residue = residue[:_MAX_RESIDUE]
    return out


def log_source_coverage(cov: SourceCoverage) -> None:
    """Log the measurement: WARNING below the smoke floor, INFO otherwise, never an error."""
    if not cov.passages:
        return
    level = logging.WARNING if cov.coverage < _COVERAGE_WARN_BELOW else logging.INFO
    _log.log(level, "lint: source coverage %.0f%% — %d of %d distinctive passage(s) across %d "
             "source(s) are represented in the notes drawn from them; %d in the residue",
             100 * cov.coverage, cov.represented, cov.passages, cov.sources_measured,
             len(cov.residue))
    for r in cov.residue[:5]:
        _log.log(level, "lint: residue [%s] %s | unmatched: %s",
                 r.filename, r.text[:160].replace("\n", " "), ", ".join(r.distinctive[:6]))
