"""The provenance ladder and the computed version carried by every emitted profile.

The version is computed, not stamped. `ekg`'s own profile hash does not cover `cues`, so two
profiles that classify differently could otherwise carry the same version. The `a1-` prefix
marks a derived version, distinguishing it from a hand-written one.
"""

from __future__ import annotations

from typing import Mapping

from .contract import canonical_hash

#: Provenance ladder. An automated emitter may reach `reviewed`; `ratified` is reserved for a
#: human.
STATUS_LADDER: tuple[str, ...] = ("draft", "reviewed", "ratified")

#: The ceiling any automated emitter may write.
MAX_STATUS = "reviewed"

#: Every field the computed version digests, published beside the digest so coverage is
#: checkable.
VERSION_COVERS: tuple[str, ...] = (
    "name", "entity_types", "note_types",
    "genres[].name", "genres[].authority", "genres[].cues", "genres[].filename_tokens",
    "genres[].formats", "genres[].extract_prompt",
    "resolvers", "date_rules", "guard_token_pairs", "extract_prompt_generic",
)


def compute_version(profile: Mapping) -> str:
    """Digest every behaviour-bearing field of a profile, including the cues.

    `resolvers` stays in the payload even though the assay emits it empty: a hand-edited
    profile that adds a binding changes behaviour, so the version must move. Extraction
    prompts are covered (`genres` is digested whole; `extract_prompt_generic` by name); a
    profile emitted without them omits both keys.
    """
    payload = {k: profile[k] for k in
               ("name", "entity_types", "note_types", "genres", "resolvers", "date_rules",
                "guard_token_pairs", "extract_prompt_generic") if k in profile}
    return "a1-" + canonical_hash(payload)[:12]
