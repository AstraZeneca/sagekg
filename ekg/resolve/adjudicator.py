"""LLM adjudication for the resolution tail.

Two jobs the deterministic backends cannot do alone:
  * disambiguate an ambiguous surface using the document's context (the other
    entities mentioned);
  * match a tail surface to a controlled-vocabulary candidate when exact and
    fuzzy lookup miss.

Injected as a Protocol so tests can supply a fake. A None verdict falls back to
the alias mint, so adjudication never blocks ingestion.
"""

from __future__ import annotations

from typing import Protocol

from ..llm import call_claude


class Adjudicator(Protocol):
    def disambiguate(
        self,
        surface: str,
        entity_type: str,
        candidates: list[tuple[str, str]],
        context: list[str],
    ) -> str | None:
        """Pick the entity_id the surface means in this context, or None.

        `candidates` are `(entity_id, label)` pairs so the model can reason about
        what each id means (a bare id is opaque)."""

    def expand(
        self, surface: str, entity_type: str, note_text: str | None = None
    ) -> str | None:
        """Normalize an abbreviated/shorthand surface to its full canonical name, so the
        deterministic vocabulary search can re-match it. Returns None when unsure.

        This returns a name, never an id: the caller re-searches the vocabulary on the
        returned string, so the ontology decides the id. `note_text` is the prose the
        mention appears in; it grounds acronym expansion in the document (a note often
        glosses its own abbreviations)."""


#: The expansion task, stated domain-agnostically: no entity-type-specific vocabulary,
#: examples, or qualifier names. Domain hints belong on the DomainProfile.
_EXPAND_SYSTEM = (
    "You normalize a shorthand or abbreviated mention of an entity to its full canonical "
    "name, so it can be matched against a controlled vocabulary by exact name.\n"
    "Rules:\n"
    "- Expand acronyms and abbreviations to the full name.\n"
    "- PRESERVE qualifiers that are part of the entity's identity (its subtype, grade, "
    "or distinguishing status). Never generalize a specific subtype to its parent.\n"
    "- DROP only qualifiers that are contextual/administrative and not part of the name "
    "itself.\n"
    "- Expand ONLY the mention itself. Do NOT add a subtype, parent category, site, or any "
    "qualifier that is not present in the mention — even if the surrounding text suggests "
    "one (e.g. do not turn 'brain metastases' into 'lung cancer brain metastases').\n"
    "- If the mention is a generic umbrella or basket term rather than one specific named "
    "entity (e.g. 'solid tumors', 'advanced malignancies'), reply exactly NONE — never pick "
    "a representative instance of it.\n"
    "- If you are not confident of the exact expansion, or the mention is too generic to "
    "name one entity, reply exactly NONE. Prefer NONE over a guess.\n"
    "Reply with one line and nothing else: `NAME: <the full canonical name>`, or exactly NONE."
)

#: The prefix of the line `expand` reads its answer from.
_NAME_PREFIX = "NAME:"


def _expanded_name(reply: str) -> str | None:
    """The name in an `expand` reply, or None. Only a `NAME:` line counts, and only when the
    reply holds exactly one, so reasoning around it (or a reply that is all reasoning) is never
    taken for a name."""
    lines = [line.strip() for line in reply.strip().splitlines() if line.strip()]
    named = [line[len(_NAME_PREFIX):].strip().strip("`").strip()
             for line in lines if line.upper().startswith(_NAME_PREFIX)]
    if len(named) != 1 or not named[0] or "\n" in named[0] or named[0].upper() == "NONE":
        return None
    return named[0]


class ClaudeAdjudicator:
    """The RESOLVE-tier adjudicator, backed by the `claude` CLI."""

    def __init__(self, *, settings: str | None = None) -> None:
        self._settings = settings

    def disambiguate(
        self, surface: str, entity_type: str, candidates: list[tuple[str, str]], context: list[str]
    ) -> str | None:
        ids = {cid for cid, _ in candidates}
        listing = "\n".join(f"  {cid} = {label}" for cid, label in candidates)
        ctx = "\n".join(context)
        prompt = (
            f"Surface: {surface!r} (type: {entity_type}).\n"
            f"Candidate entities (id = name):\n{listing}\n"
            f"Context (the text the mention appears in, plus other entities in it):\n{ctx}\n"
            "Reply with exactly the one candidate id that this surface refers to in this "
            "context. If the context names an entity that is NOT one of the candidates, "
            "reply exactly NONE — do NOT pick the closest or most plausible candidate. "
            "Also reply NONE if you are unsure."
        )
        out = call_claude(prompt, tier="RESOLVE", settings=self._settings).strip()
        return None if out.upper().startswith("NONE") or out not in ids else out

    def expand(
        self, surface: str, entity_type: str, note_text: str | None = None
    ) -> str | None:
        prompt = f"Entity type: {entity_type}.\nMention: {surface!r}"
        if note_text:
            prompt += (
                f"\nThe mention appears in this text (use it to interpret the mention; "
                f"it may state the full name):\n{note_text}"
            )
        return _expanded_name(call_claude(
            prompt, tier="RESOLVE", system=_EXPAND_SYSTEM, settings=self._settings))
