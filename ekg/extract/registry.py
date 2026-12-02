"""The genre extractor registry: genre -> Extractor, built from the profile.

Adding a genre = a registry entry + a prompt + (optionally) new entity types in
the profile. Tabular genres get the deterministic `TrackerExtractor`, structured genres the
deterministic `StructuredRecordExtractor` (falling back to the LLM); everything else gets the
prompt-driven `LlmExtractor`. Defaults to every profile entity type
as taggable for a genre; the prompt narrows the focus.
"""

from __future__ import annotations

from ..core import DomainProfile
from ..core.profile import OTHER_GENRE
from ..decode import DecodedDocument
from .base import Extractor, ExtractorSpec, ExtractResult
from .llm_extractor import ExtractLLM, LlmExtractor
from .prompts import load_prompt
from .structured import StructuredRecordExtractor
from .timeline_rows import timeline_notes
from .tracker import TrackerExtractor

# Genres whose decoded form is a table -> the deterministic row extractor.
DEFAULT_TABULAR_GENRES = frozenset({"tracker", "work_order", "supplier_sheet"})


class ExtractorRegistry:
    def __init__(self) -> None:
        self._by_genre: dict[str, Extractor] = {}

    def register(self, genre: str, extractor: Extractor) -> None:
        self._by_genre[genre] = extractor

    def get(self, genre: str) -> Extractor:
        try:
            return self._by_genre[genre]
        except KeyError:
            raise KeyError(f"no extractor registered for genre {genre!r}") from None

    def extract(
        self, genre: str, decoded: DecodedDocument, profile: DomainProfile
    ) -> ExtractResult:
        """The genre's extractor, then one note per Gantt bar the decoder read when the profile
        asks (`timeline_row_notes`). A document the extractor gave no notes gets none either, so
        it is still quarantined `empty_extract`."""
        result = self.get(genre).extract(decoded, profile)
        if profile.timeline_row_notes and result.nodes:
            rows = timeline_notes(decoded, result.nodes, genre, result.names)
            if rows:
                result = result.model_copy(update={"nodes": [*result.nodes, *rows]})
        return result


def build_default_registry(
    profile: DomainProfile,
    *,
    llm: ExtractLLM,
    tabular_genres: frozenset[str] = DEFAULT_TABULAR_GENRES,
) -> ExtractorRegistry:
    """Build the registry for a profile's genres (deterministic tabular + LLM prose).

    Prompt, vision and tabular are each resolved in order: what the genre declares, then
    what the profile declares, then what the engine infers from the genre's name. The
    declarations let a profile with arbitrary genre names get the right prompt, vision pass
    and extractor; a profile that declares nothing falls back to the name-based defaults.
    """
    reg = ExtractorRegistry()
    for g in profile.genres:
        spec = ExtractorSpec(
            genre=g.name,
            prompt=g.extract_prompt or profile.extract_prompt_generic or load_prompt(g.name),
            entity_types=profile.entity_types,
            vision=g.vision or g.name in {"poster", "deck"},
        )
        if g.tabular or g.name in tabular_genres:
            reg.register(g.name, TrackerExtractor(spec, entity_fields=g.field_entity_types))
        elif g.structured:
            # Records read by rule; a document of the genre in another layout goes to the LLM.
            reg.register(g.name, StructuredRecordExtractor(
                spec, fallback=LlmExtractor(spec, llm), entity_fields=g.field_entity_types))
        else:
            reg.register(g.name, LlmExtractor(spec, llm))
    # The implicit genre for documents that are none of the profile's kinds (`OTHER_GENRE`):
    # the generic prompt, read by the LLM.
    if OTHER_GENRE not in {g.name for g in profile.genres}:
        reg.register(OTHER_GENRE, LlmExtractor(ExtractorSpec(
            genre=OTHER_GENRE,
            prompt=profile.extract_prompt_generic or load_prompt(OTHER_GENRE),
            entity_types=profile.entity_types), llm))
    return reg
