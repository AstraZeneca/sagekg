"""The backend-neutral JSONL `dump()`/`load()` seam.

Serializes the logical model — prose `body` + typed spine — to JSONL, one spine
object per line, tagged by `kind`. `dump()` from any backend and `load()` into any
backend preserves the knowledge (prose as text, structure as fields). `SqliteStore`
reuses these functions for its own `dump()`/`load()`.

It is not a live copy; routine backup is SQLite's own file copy or `.backup`.
"""

from __future__ import annotations

from typing import IO, Iterable, Iterator

from pydantic import BaseModel

from .models import AliasEntry, Edge, Entity, Node, Source

# kind tag -> spine class. Stable across backends.
_KINDS: dict[str, type[BaseModel]] = {
    "source": Source,
    "entity": Entity,
    "node": Node,
    "edge": Edge,
    "alias": AliasEntry,
}
_KIND_OF: dict[type[BaseModel], str] = {cls: kind for kind, cls in _KINDS.items()}

SpineObject = Source | Entity | Node | Edge | AliasEntry


def kind_of(obj: BaseModel) -> str:
    try:
        return _KIND_OF[type(obj)]
    except KeyError:  # pragma: no cover - guards against a non-spine object
        raise TypeError(f"not a spine object: {type(obj).__name__}") from None


def dump_jsonl(items: Iterable[SpineObject], fp: IO[str]) -> int:
    """Write spine objects as tagged JSONL. Returns the count written."""
    import json

    n = 0
    for obj in items:
        line = {"kind": kind_of(obj), "data": obj.model_dump(mode="json")}
        fp.write(json.dumps(line, ensure_ascii=False))
        fp.write("\n")
        n += 1
    return n


def load_jsonl(fp: IO[str]) -> Iterator[SpineObject]:
    """Read tagged JSONL back into spine pydantic objects, in file order."""
    import json

    for raw in fp:
        raw = raw.strip()
        if not raw:
            continue
        rec = json.loads(raw)
        cls = _KINDS[rec["kind"]]
        yield cls.model_validate(rec["data"])
