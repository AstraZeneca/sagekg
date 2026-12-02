"""The prose-genre extractor: prompt-driven, EXTRACT tier.

Generic across the prose genres (poster/deck/abstract/article/transcript/press):
the genre's prompt narrows *what to write notes about*; the output contract is
fixed (JSON notes with prose bodies + tagged surfaces + loci). The model call is
an injected `ExtractLLM` so tests can pass a fake.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter
from typing import Protocol

from pydantic import ValidationError

from ..core import DateRole, DomainProfile, Node
from ..decode import DecodedDocument
from ..names import NAMES_RULES, valid_names
from ..llm import call_claude
from .dates import calendar_dates, unverified_dates
from .base import Extractor, ExtractorSpec, ExtractResult, RawNote, note_to_node

_log = logging.getLogger(__name__)

# The date roles offered to the extractor (all engine roles except UNKNOWN, which is
# the parse-fallback, never something to ask the model to emit).
_DATE_ROLES = tuple(r for r in DateRole if r is not DateRole.UNKNOWN)

_EXTRACT_SYSTEM = (
    "You extract knowledge as PROSE NOTES, never as a typed payload. Output a "
    "single JSON object {\"notes\": [...], \"dates\": [...], \"names\": [...]}. Each note has: body "
    "(prose — keep every number and date in the sentence, written as the document writes "
    "it), title, summary, keywords "
    "(list), note_type (one of the allowed note types), the locus it came from "
    "(page/slide/sheet/cell, any that apply), and entity_refs: a list of "
    "{surface (verbatim), entity_type (one of the allowed types), role (optional)}. "
    "Emit 1..N notes. "
    # Entity order: the claims stage shards on a note's first resolved entity_ref, so
    # notes asserting the same proposition meet only if both name its subject first.
    "Two rules on entity_refs. (1) List the entity the note is ABOUT first, then the "
    "others it mentions: a note stating a property of something is about the thing "
    "that HAS the property, never about the value the property takes. (2) Never leave "
    "that subject untagged because the sentence names it by a back-reference (\"the "
    "study\", \"the company\", \"this product\") — tag it with the verbatim name the "
    "document uses for it elsewhere. "
    # Quantities: retrieval matches text, so a note keeps the document's surface form and
    # names the attribute measured, making it reachable by both the figure and the word.
    "One rule on quantities. Write a quantity in the DOCUMENT'S OWN surface form — the digits "
    "and the unit as the document writes them (\"200 mg\", never \"two hundred milligrams\") — "
    "and name in the same sentence the attribute it measures (\"a dose of 200 mg once daily\", "
    "not \"200 mg once daily\" alone), so the note is reachable by the figure and by the thing "
    "the figure quantifies. A date is written the same way (\"2015-03-31\" or \"March 31, 2015\" "
    "as the document has it, never spelled out in words), with any qualifier the document gives "
    "it kept beside it (\"actual\", \"estimated\", \"planned\"). "
    # A model reads a genre prompt's enumeration as a whitelist, so the genre list is declared
    # non-exhaustive. The closed vocabularies are restated alongside it so the model does not
    # loosen them too (an invented entity type quarantines the document).
    "The genre instruction below names what matters MOST in that genre. It is not an exhaustive "
    "list of what may be written: a material fact the document states that the list does not "
    "name is still a note. That concerns SUBJECT MATTER only. The allowed entity types, note "
    "types and date roles you are given are CLOSED lists — never invent a value, and never use a "
    "section heading, a document part or a field label as one. If what a note is about is not an "
    "allowed entity type, write the note and leave it untagged: an untagged note is correct, an "
    "invented type discards the whole document. "
    # Date candidates come from the same read, with the role each plays; this is where a
    # document's valid time comes from (e.g. presentation date vs data cutoff).
    "Also list \"dates\": every date the document states, each as {quote (the "
    "verbatim text the date appears in — from the body, a header/footer, or the "
    "filename), year (int), month (int 1-12 or null), day (int or null), role (one "
    "of the allowed date roles), scope (\"document\" when the date says when THIS document "
    "was written, issued, sent, presented, published or revised; \"subject\" for every date "
    "it states about what it describes)}. Only dates actually written in the inputs — never "
    "infer or invent one; if none, use []. "
    # Domain-independent rules on date roles; a genre prompt may add its own convention
    # on top but should not restate these.
    "Two rules when you assign a role. (1) A date that is planned, projected, "
    "scheduled, estimated or otherwise not yet happened is a statement ABOUT THE "
    "SUBJECT, not about the document — give it the role it plays for the subject "
    "(e.g. an event date) and never a role that describes when the document itself "
    "was made or issued. (2) Distinguish the document from what it is about: the "
    "date the document was written, issued, sent or REVISED describes the document; "
    "every other date it mentions describes the subject. When a document is one "
    "revision of something longer-lived, its own revision date is the date that "
    "makes this version different from the last one — record it. "
    + NAMES_RULES + " "
    "Do not invent facts; do not output anything except the JSON object."
)

#: Characters of a document's opening shown, as context, to each later part of a long document.
_PART_CONTEXT_CHARS = 800


class ExtractLLM(Protocol):
    """Injectable EXTRACT-tier model call returning the notes JSON text."""

    def extract(self, system: str, prompt: str, *, tier: str) -> str: ...


class ClaudeExtractLLM:
    """The real EXTRACT-tier call via the `claude` CLI."""

    def __init__(self, *, settings: str | None = None) -> None:
        self._settings = settings

    def extract(self, system: str, prompt: str, *, tier: str) -> str:
        return call_claude(prompt, tier=tier, system=system, settings=self._settings)


def _loads_obj(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("```", 2)[1]
        if t.lstrip().lower().startswith("json"):
            t = t.lstrip()[4:]
    start = t.find("{")
    if start != -1:
        t = t[start:]
    # raw_decode parses the first JSON object and ignores trailing content (a stray
    # second object, prose). Empty, truncated or otherwise broken output raises
    # JSONDecodeError; `LlmExtractor` asks the model again for that window (`_PARSE_ATTEMPTS`).
    try:
        obj, _ = json.JSONDecoder().raw_decode(t)
    except json.JSONDecodeError as exc:
        # A backslash copied from the source text (`\_`, a Windows path) is not a JSON escape.
        # Only then are the lone backslashes doubled; valid escapes are kept as they are.
        if "Invalid \\escape" not in str(exc):
            raise
        obj, _ = json.JSONDecoder().raw_decode(_escape_lone_backslashes(t))
    return obj


#: A valid JSON escape (kept), or any other backslash (doubled by `_escape_lone_backslashes`).
_ESCAPE = re.compile(r'\\(?:(["\\/bfnrt])|(u[0-9a-fA-F]{4}))|\\')


def _escape_lone_backslashes(t: str) -> str:
    return _ESCAPE.sub(lambda m: m.group(0) if (m.group(1) or m.group(2)) else "\\\\", t)


def _loads_notes(obj: dict) -> list[RawNote]:
    """The notes of one reply. An item that is not a note object (no string `body`: the model
    closed a bracket in the wrong place) is skipped and logged instead of failing the window."""
    items = obj.get("notes", [])
    notes = [RawNote.model_validate(n) for n in items
             if isinstance(n, dict) and isinstance(n.get("body"), str)]
    if len(notes) < len(items):
        _log.info("extract: skipped %d reply item(s) that are not notes", len(items) - len(notes))
    return notes


def _loads_dates(obj: dict) -> list[dict]:
    """The raw `dates` dicts, parsed independently of notes so a malformed dates field
    never breaks note extraction. Returns [] on any shape problem; validation into
    TemporalValue happens later (`temporal.from_llm`)."""
    raw = obj.get("dates", [])
    return [d for d in raw if isinstance(d, dict)] if isinstance(raw, list) else []


#: Longest decoded text one extraction call reads, in characters (`EKG_EXTRACT_WINDOW_CHARS`).
#: A longer document is extracted part by part, split at its page, slide or sheet markers.
_DEFAULT_WINDOW_CHARS = 20_000
#: The decoders' unit markers (`<!-- pdf-page: N -->`, `<!-- pptx-slide: N -->`,
#: `<!-- xlsx-sheet: S -->`).
_MARKER = re.compile(r"^<!-- (pdf-page|pptx-slide|xlsx-sheet): (.+?) -->[ \t]*$", re.MULTILINE)
_MARKER_FIELD = {"pdf-page": "page", "pptx-slide": "slide", "xlsx-sheet": "sheet"}
_MARKER_WORD = {"pdf-page": "pages", "pptx-slide": "slides", "xlsx-sheet": "sheets"}


def window_chars() -> int:
    """The window size, read at call time so one setting covers a run."""
    try:
        return max(1_000, int(os.environ.get("EKG_EXTRACT_WINDOW_CHARS", _DEFAULT_WINDOW_CHARS)))
    except ValueError:
        return _DEFAULT_WINDOW_CHARS


def split_windows(text: str, max_chars: int) -> list[tuple[str, str, dict]]:
    """`text` as parts of at most about `max_chars`, each `(part, label, first_locus)`. Parts break
    at unit markers, else at blank lines; a single unit longer than `max_chars` is cut at that
    length. `label` names the units a part covers ("slides 4-9"); `first_locus` is the locus of
    its first marked unit (`{"slide": 4}`), empty when it has none. Text that fits is one part."""
    if len(text) <= max_chars:
        return [(text, "", {})]
    starts = [m.start() for m in _MARKER.finditer(text)]
    if starts:
        cuts = sorted({0, *starts})
        units = [text[a:b] for a, b in zip(cuts, [*cuts[1:], len(text)])]
    else:
        units = re.split(r"(?<=\n\n)", text)
    parts: list[str] = []
    cur = ""
    for unit in units:
        while len(unit) > max_chars:          # one unit too long on its own: cut it
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(unit[:max_chars])
            unit = unit[max_chars:]
        if cur and len(cur) + len(unit) > max_chars:
            parts.append(cur)
            cur = ""
        cur += unit
    if cur:
        parts.append(cur)
    out = []
    for part in parts:
        marks = [(m.group(1), m.group(2).strip()) for m in _MARKER.finditer(part)]
        if marks:
            kind = marks[0][0]
            label = f"{_MARKER_WORD[kind]} {marks[0][1]}" + (
                f"-{marks[-1][1]}" if marks[-1][1] != marks[0][1] else "")
            value = marks[0][1]
            first = {_MARKER_FIELD[kind]: int(value) if kind != "xlsx-sheet" and value.isdigit()
                     else value}
        else:
            label, first = "", {}
        out.append((part, label, first))
    return out


#: Calls per window when the reply does not parse: the first, then up to two more.
_PARSE_ATTEMPTS = 3


class LlmExtractor:
    def __init__(self, spec: ExtractorSpec, llm: ExtractLLM) -> None:
        self.spec = spec
        self._llm = llm

    def _ask(self, prompt: str) -> tuple[dict, list[RawNote]]:
        """One window's reply, parsed. A reply that is not valid JSON, or whose notes fail
        validation, is asked again (up to `_PARSE_ATTEMPTS` calls); the last error is raised."""
        for attempt in range(1, _PARSE_ATTEMPTS + 1):
            out = self._llm.extract(_EXTRACT_SYSTEM, prompt, tier=self.spec.model_tier)
            try:
                obj = _loads_obj(out)
                return obj, _loads_notes(obj)
            except (json.JSONDecodeError, ValidationError) as exc:
                if attempt == _PARSE_ATTEMPTS:
                    raise
                _log.info("extract: reply did not parse (%s); asking again (%d/%d)",
                          str(exc).splitlines()[0][:120], attempt + 1, _PARSE_ATTEMPTS)
        raise AssertionError("unreachable")

    def extract(self, decoded: DecodedDocument, profile: DomainProfile) -> ExtractResult:
        # The filename is given to the model as date evidence; `from_llm` later confirms
        # the quoted text is real. The full path is omitted as noise.
        allowed = [f"Allowed entity types: {', '.join(self.spec.entity_types)}."]
        # The profile's note-type labels. An undeclared label falls back to the genre, which
        # would split the claims stage's per-(entity, label) clusters by genre.
        if profile.note_types:
            allowed.append(f"Allowed note types: {', '.join(profile.note_types)}.")
        allowed.append(f"Allowed date roles: {', '.join(r.value for r in _DATE_ROLES)}.")
        head = (
            f"{self.spec.prompt}\n\n"
            + "\n\n".join(allowed)
            + f"\n\nFilename: {decoded.source.filename}\n\n"
        )
        parts = split_windows(decoded.text, window_chars())
        if len(parts) == 1:
            obj, raws = self._ask(head + f"Document:\n{decoded.text}")
            dates = _loads_dates(obj)
            names, _ = valid_names(obj.get("names"), text=decoded.text, path=decoded.source.rel_path,
                                   entity_types=self.spec.entity_types)
        else:
            # A long document part by part: each call reads one part and is told which, its notes
            # are kept in reading order, and a note that names no locus gets its part's first unit
            # rather than the document's. A part whose reply still does not parse fails the document.
            raws, dates, names = [], [], []
            opening = decoded.text[:_PART_CONTEXT_CHARS]
            for k, (part, label, first) in enumerate(parts, 1):
                where = f" ({label})" if label else ""
                # A later part is told how the document opens, so it knows what the document is
                # (its identifiers and title); notes still come from this part only.
                context = (f"How the document opens (context only; extract nothing from it):\n"
                           f"{opening}\n\n" if k > 1 else "")
                prompt = (head + context + f"This is part {k} of {len(parts)} of the document{where}. "
                          f"Extract only what this part states, and cite the page, slide or sheet each "
                          f"assertion is on.\n\nDocument, part {k} of {len(parts)}:\n{part}")
                obj, part_notes = self._ask(prompt)
                for raw in part_notes:
                    if first and all(v is None for v in (raw.page, raw.slide, raw.sheet, raw.cell,
                                                         raw.locus_index)):
                        raw = raw.model_copy(update=first)
                    raws.append(raw)
                dates += _loads_dates(obj)
                names += valid_names(obj.get("names"), text=part, path=decoded.source.rel_path,
                                     entity_types=self.spec.entity_types, first=first)[0]
        dropped: Counter = Counter()
        nodes = [note_to_node(raw, i, decoded, self.spec, profile, dropped)
                 for i, raw in enumerate(raws)]
        n_unverified = 0
        rules = profile.date_rules
        if rules is not None and rules.verify_extracted_dates:
            # A note stating a date the document does not contain is not what the document says.
            doc_dates = calendar_dates(decoded.text)
            kept = [n for n in nodes if not unverified_dates(f"{n.title}\n{n.body}", doc_dates)]
            n_unverified = len(nodes) - len(kept)
            if n_unverified:
                _log.info("extract: %s: dropped %d note(s) stating a date the document does not "
                          "contain", decoded.source.doc_id, n_unverified)
            nodes = kept
        if dropped:
            _log.warning("extract: %s: dropped %d mention(s) of entity types the profile does not "
                         "declare (%s); the notes are kept", decoded.source.doc_id,
                         sum(dropped.values()), ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())))
        return ExtractResult(nodes=nodes, raw_dates=dates, names=names,
                             dropped_entity_types=dict(dropped),
                             dropped_unverified_dates=n_unverified)
