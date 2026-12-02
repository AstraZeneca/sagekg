"""The writable `alias` backend: the default resolver for open-ended entity types.

Every domain's open-ended entities canonicalize and dedup through this one
store-backed, accumulating map. Ingestion adds entities and aliases as it sees
them, so the registry builds itself from the corpus.

Resolution is idempotent and non-blocking:
  * a surface with one candidate -> cache hit (variant collapse);
  * many candidates -> ambiguous, left for context disambiguation in ResolveStage;
  * **none** -> mint a new entity (deterministic id from the surface, so it is stable even
    if the alias row is ever lost) and learn its alias.

The id keeps a name's signs and comparison marks as words ("X+" -> `e_marker_x_plus`,
"score≥50%" -> `e_marker_score_ge_50`), so names of opposite meaning never share an id; a name
with no marks gets the plain slug id. A `-` inside a token (`AB-12`, `STUDY-689`) is a
separator, not a mark. When the id already belongs to an entity with other marks, the mention is
left unresolved and counted, never put on that entity.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from ..core import AliasEntry, Entity, alias_key
from ..core.enums import ResolutionMethod
from ..store import KnowledgeStore


class ResolveResult(BaseModel):
    entity_id: str | None  # None iff ambiguous, or the minted id holds other marks
    candidates: list[str]  # all candidate entity_ids found
    created: bool  # True iff a new entity was minted
    method: ResolutionMethod
    mark_conflict: bool = False  # the minted id exists with other signs/comparison marks


#: Comparison marks and their words in an id, longest first.
_COMPARE_WORDS = ((">=", "ge"), ("<=", "le"), ("≥", "ge"), ("≤", "le"), ("±", "plusminus"),
                  ("+/-", "plusminus"), (">", "gt"), ("<", "lt"), ("+", "plus"))
#: A `-`/`−` that is not inside a token (not between two letters or digits, any script) is a
#: minus sign.
_MINUS_RE = re.compile(r"(?<![^\W_])[-−]|[-−](?![^\W_])")


def _marked(surface: str) -> str:
    """The surface, lowercased, with its signs and comparison marks spelled out as words."""
    s = surface.strip().lower()
    for mark, word in _COMPARE_WORDS:
        s = s.replace(mark, f" {word} ")
    return _MINUS_RE.sub(" minus ", s)


_MARK_RE = re.compile("|".join(re.escape(m) for m, _w in _COMPARE_WORDS) + "|" + _MINUS_RE.pattern)
_MARK_WORD = dict(_COMPARE_WORDS)


def _marks(surface: str) -> list[str]:
    """The surface's signs and comparison marks as words, in order ("X+" -> ["plus"])."""
    return [_MARK_WORD.get(m, "minus") for m in _MARK_RE.findall(surface.strip().lower())]


def _slug(entity_type: str, surface: str) -> str:
    body = re.sub(r"[^a-z0-9]+", "_", _marked(surface)).strip("_")
    return f"e_{entity_type}_{body}"


class AliasResolver:
    """Store-backed resolution + accumulation for open-ended entity types."""

    def __init__(self, store: KnowledgeStore) -> None:
        self._store = store

    def candidates(self, entity_type: str, surface: str) -> list[str]:
        return self._store.lookup_alias(entity_type, surface)

    def register_alias(
        self, entity_type: str, surface: str, entity_id: str, provenance: str | None = None
    ) -> None:
        """Learn a surface -> entity_id mapping (future cache hit / variant collapse)."""
        self._store.upsert_alias(
            AliasEntry(
                entity_type=entity_type,
                normalized_surface=alias_key(surface),
                entity_id=entity_id,
                provenance=provenance,
            )
        )

    def resolve_or_create(
        self,
        entity_type: str,
        surface: str,
        *,
        canonical_name: str | None = None,
        provenance: str | None = None,
    ) -> ResolveResult:
        cands = self.candidates(entity_type, surface)
        if len(cands) == 1:
            return ResolveResult(
                entity_id=cands[0], candidates=cands, created=False, method=ResolutionMethod.ALIAS
            )
        if len(cands) > 1:
            # Ambiguous (one surface naming several distinct entities) —
            # disambiguation by context happens at the resolve stage.
            return ResolveResult(
                entity_id=None, candidates=cands, created=False, method=ResolutionMethod.ALIAS
            )

        # Miss -> mint. Deterministic id so re-resolution is idempotent.
        entity_id = _slug(entity_type, surface)
        existing = self._store.get_entity(entity_id)
        if existing is not None and _marks(existing.canonical_name) != _marks(surface):
            return ResolveResult(entity_id=None, candidates=[], created=False,
                                 method=ResolutionMethod.ALIAS, mark_conflict=True)
        if existing is None:
            self._store.upsert_entity(
                Entity(
                    entity_id=entity_id,
                    type=entity_type,
                    canonical_name=canonical_name or surface,
                    aliases=[surface],
                    resolver_provenance=provenance or "alias-db",
                )
            )
        self.register_alias(entity_type, surface, entity_id, provenance)
        return ResolveResult(
            entity_id=entity_id, candidates=[entity_id], created=existing is None,
            method=ResolutionMethod.ALIAS,
        )
