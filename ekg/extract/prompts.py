"""Load the fallback prose-extraction prompt from `prompts/extract/`.

This is the last rung of `build_default_registry`'s prompt ladder. A genre normally carries
its prompt on the profile, so adding a domain's language is never an engine change; the
directory ships only `_generic.md`.

`_generic.md` is required: a profile that declares no prose (e.g. from `sagekg profile-assemble
--no-extract-prompts`) still needs a prompt. A deployment may add its own `<genre>.md` file,
which the lookup below picks up.
"""

from __future__ import annotations

from functools import lru_cache

from ..prompts_dir import prompts_dir

_PROMPT_DIR = prompts_dir() / "extract"


@lru_cache(maxsize=None)
def load_prompt(genre: str) -> str:
    """Return the genre's extraction prompt, falling back to the generic one."""
    path = _PROMPT_DIR / f"{genre}.md"
    if not path.exists():
        path = _PROMPT_DIR / "_generic.md"
    return path.read_text(encoding="utf-8").strip()
