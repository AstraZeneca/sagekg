"""Which vocabulary ids name one real-world thing.

Resolve keys a vocabulary-grounded entity on the vocabulary's id, so harmonize can tell two
entities apart by their ids. That holds only when the vocabulary gives one id per thing. Some
vocabularies give separate ids to forms of one thing and link them: ChEMBL gives a salt or a
hydrate its own id and names the parent compound it is a form of. Comparing raw ids there would
call a salt and its parent two things.

A vocabulary is **form-level** when the registry declares `ids: form` or its terms carry a
`form_of` relationship. A form-level id's identity key is the id it is a form of (its own id when
it is not a form of another). A form-level vocabulary whose data carries no `form_of` link cannot
be compared, so its ids get no key: the guard does not veto on them and blocking does not pair on
them. Every other vocabulary is **concept-level**: the id is the key.

The `form_of` link must keep identity: a salt, solvate or hydrate of a compound is that compound.
A relation that changes identity (a prodrug and its active drug, a subtype and its parent) does
not belong in it.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .loader import VocabularyConfig, binding_config, load_config, _load_terms

_log = logging.getLogger(__name__)

#: The `VocabularyTerm.relationships` key naming the id a term is a form of.
FORM_OF = "form_of"

#: The built-in vocabulary registry.
REGISTRY = Path(__file__).resolve().parent / "vocabularies.yaml"


class GroundingIdentity:
    """Identity keys for vocabulary ids, per entity type.

    `form_links[entity_type]` exists only for form-level vocabularies: `{id: id it is a form of}`,
    or None when the vocabulary's data carries no `form_of` link."""

    def __init__(self, form_links: dict[str, dict[str, str] | None] | None = None) -> None:
        self._form = dict(form_links or {})

    def key(self, entity_type: str, grounding: str | None) -> str | None:
        """The identity key of `grounding` for an entity of `entity_type`, or None when there is
        no grounding or it cannot be compared."""
        if grounding is None:
            return None
        if entity_type not in self._form:
            return grounding
        links = self._form[entity_type]
        if links is None:
            return None
        return links.get(grounding, grounding)

    def form_level_types(self) -> dict[str, bool]:
        """`{entity_type: has link data}` for the form-level types, for reporting."""
        return {t: links is not None for t, links in self._form.items()}


def form_links(terms) -> dict[str, str]:
    """`{id: the id it is a form of}` for the terms that declare a `form_of` link to another id."""
    out: dict[str, str] = {}
    for t in terms:
        targets = [x for x in (t.relationships or {}).get(FORM_OF, []) if x and x != t.id]
        if targets:
            out[t.id] = targets[0]
    return out


def grounding_identity(profile, *, config_path: str | Path = REGISTRY, base_dir: str | Path | None = None,
                       cache_dir: str | Path | None = None) -> GroundingIdentity:
    """The `GroundingIdentity` for a profile's vocabulary bindings.

    A built-in declared `ids: form` is form-level; so is any vocabulary whose terms carry a
    `form_of` link. Terms are read only for vocabularies that could be form-level (a declared one,
    or a profile's own file), from `base_dir`; with no `base_dir` or no file, a declared
    form-level vocabulary gets no keys. Concept-level bindings need no data."""
    try:
        configs = {c.name.lower(): c for c in load_config(config_path)}
    except Exception:  # noqa: BLE001 — no registry: only a profile's own files can be form-level
        configs = {}
    out: dict[str, dict[str, str] | None] = {}
    for b in getattr(profile, "resolvers", []) or []:
        if not b.entity_type or b.is_alias:
            continue
        builtin = configs.get(b.vocabulary.lower())
        declared_form = builtin is not None and builtin.ids == "form"
        if builtin is not None and not declared_form:
            continue  # a concept-level built-in: the id is the key
        links = _read_links(b, configs, base_dir, cache_dir)
        if links:
            out[b.entity_type] = links
        elif declared_form:
            out[b.entity_type] = None
            _log.info("harmonize: %s ids (%s) are form-level but its data has no form_of links; "
                      "they are not compared", b.entity_type, b.vocabulary)
    return GroundingIdentity(out)


def _read_links(binding, configs: dict[str, VocabularyConfig], base_dir, cache_dir) -> dict[str, str]:
    if base_dir is None:
        return {}
    try:
        cfg = binding_config(binding, configs, base_dir)
        terms = _load_terms(cfg, Path(base_dir), Path(cache_dir) if cache_dir else None)
    except (ValueError, OSError) as exc:
        _log.info("harmonize: cannot read %s for form_of links (%s)", binding.vocabulary, exc)
        return {}
    return form_links(terms)
