"""Where the prompt files are: inside the installed package, or in a source checkout.

The prompts live in the repository's `prompts/` folder. A wheel carries them as `ekg/prompts/`
(`pyproject.toml`, `force-include`), so ekg installs and runs without a checkout; a checkout reads
the folder at the repository root.
"""

from __future__ import annotations

from pathlib import Path

_PACKAGED = Path(__file__).resolve().parent / "prompts"
_CHECKOUT = Path(__file__).resolve().parents[1] / "prompts"


def prompts_dir() -> Path:
    """The prompts folder: the packaged copy when ekg is installed from a wheel, else the
    checkout's."""
    return _PACKAGED if _PACKAGED.is_dir() else _CHECKOUT
