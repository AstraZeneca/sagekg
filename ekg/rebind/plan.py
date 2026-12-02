"""What moved, and whether the check may say so on its own.

The plan is computed, reported and reviewed; it never acts. `apply.py` acts.
"""

from __future__ import annotations

import logging
from pathlib import Path, PurePath

from pydantic import BaseModel, Field

from ..core import SourceRebind
from ..decode.provider import provider_for
from ..decode.source import _stable_doc_id, content_hash_of

_log = logging.getLogger(__name__)

#: why a candidate needs a human ruling, one value per class.
NEEDS_TWO_CLAIMANTS = "two_claimants"
NEEDS_FOLDER_CHANGED = "folder_changed"
NEEDS_BYTES_CHANGED = "bytes_changed"


class RebindCandidate(BaseModel):
    """One old document and the new path that may be the same document."""

    old_doc_id: str
    old_rel_path: str
    new_doc_id: str
    new_rel_path: str
    content_hash: str = ""
    method: str = "identical_bytes"    # identical_bytes | same_filename
    needs: str = ""                    # "" = automatic; otherwise the ruling class
    basis: str = ""                    # prose: the evidence for the pairing

    def as_rebind(self, *, status: str, decided_by: str) -> SourceRebind:
        return SourceRebind(
            new_doc_id=self.new_doc_id, old_doc_id=self.old_doc_id,
            old_rel_path=self.old_rel_path, new_rel_path=self.new_rel_path,
            content_hash=self.content_hash, method=self.method, basis=self.basis,
            status=status, decided_by=decided_by)


class RebindPlan(BaseModel):
    auto: list[RebindCandidate] = Field(default_factory=list)
    rulings: list[RebindCandidate] = Field(default_factory=list)
    #: registered paths that are gone with nothing claiming them (a deletion, not a move).
    #: Reported only; `sagekg purge` removes them.
    vanished: list[str] = Field(default_factory=list)
    vanished_ids: list[str] = Field(default_factory=list)  # their doc_ids, in the same order

    def empty(self) -> bool:
        return not (self.auto or self.rulings)

    def summary(self) -> str:
        return (f"rebind: {len(self.auto)} automatic / {len(self.rulings)} needing a ruling"
                + (f" / {len(self.vanished)} vanished with no claimant" if self.vanished else ""))


def _first_segment(rel: str) -> str:
    parts = PurePath(rel).parts
    return parts[0] if len(parts) > 1 else ""      # a file at the corpus root has no folder


def plan_rebinds(store, paths: list[Path], sources_dir: Path | str) -> RebindPlan:
    """Which registered documents moved to which of `paths`, and which the check must not guess.

    Cheap in the normal case: one query for the store's `sources` index, doc_ids computed from
    paths, and no file hashed unless some registered path has vanished.

    A pair already ruled (`done` or `rejected`) is not raised again. Pairs still `pending` are
    returned, so each pass keeps reporting the queue.
    """
    plan = RebindPlan()
    index = store.sources_index()
    if not index:
        return plan                                  # nothing registered: every doc is new
    root = Path(sources_dir)
    provider = provider_for(root)
    corpus = {_stable_doc_id(str(p.relative_to(root))): p for p in paths}

    # An orphan is a registered doc whose file is gone, not merely one absent from `paths`:
    # this pass may be filtered (`--filter`/`--limit`).
    orphans = {doc_id: (chash, rel) for doc_id, (chash, rel) in index.items()
               if doc_id not in corpus and not provider.exists(rel)}
    if not orphans:
        return plan

    decided = {(r.new_doc_id, r.old_doc_id) for r in store.list_rebinds()
               if r.status in ("done", "rejected")}
    unseen = {doc_id: p for doc_id, p in corpus.items() if doc_id not in index}
    by_hash: dict[str, list[tuple[str, Path]]] = {}
    by_name: dict[str, list[tuple[str, Path]]] = {}
    for doc_id, p in unseen.items():
        try:
            by_hash.setdefault(content_hash_of(p, root), []).append((doc_id, p))
        except OSError as exc:                        # unreadable/vanished mid-pass: not fatal here
            _log.warning("rebind: cannot hash %s (%s) — not considered as a rebind target", p, exc)
            continue
        by_name.setdefault(p.name, []).append((doc_id, p))

    for old_id, (chash, old_rel) in sorted(orphans.items(), key=lambda kv: kv[1][1]):
        claimants = by_hash.get(chash, [])
        if not claimants:
            # Same name, different bytes: possibly edited and moved in one step. Never automatic,
            # because a shared basename is a weak signal.
            named = by_name.get(PurePath(old_rel).name, [])
            for new_id, p in named:
                if (new_id, old_id) in decided:
                    continue
                plan.rulings.append(RebindCandidate(
                    old_doc_id=old_id, old_rel_path=old_rel, new_doc_id=new_id,
                    new_rel_path=str(p.relative_to(root)), content_hash=chash,
                    method="same_filename", needs=NEEDS_BYTES_CHANGED,
                    basis=f"{old_rel} is gone and {p.name} appears at a new path with DIFFERENT "
                          f"bytes — a move and an edit in one step, or an unrelated file of the "
                          f"same name"))
            if not named:
                plan.vanished.append(old_rel)
                plan.vanished_ids.append(old_id)
            continue
        for new_id, p in claimants:
            if (new_id, old_id) in decided:
                continue
            new_rel = str(p.relative_to(root))
            needs, basis = "", (f"identical bytes; {old_rel} is gone and these bytes are now at "
                                f"{new_rel}")
            if len(claimants) > 1:
                needs = NEEDS_TWO_CLAIMANTS
                basis += (f" — but {len(claimants)} paths hold these bytes, so which one IS this "
                          f"document is a choice, not a deduction")
            elif _first_segment(new_rel) != _first_segment(old_rel):
                needs = NEEDS_FOLDER_CHANGED
                basis += (f" — but the top-level folder changed ({_first_segment(old_rel) or '<root>'}"
                          f" -> {_first_segment(new_rel) or '<root>'}), which is a "
                          f"RECLASSIFICATION of the document, not a rename")
            cand = RebindCandidate(
                old_doc_id=old_id, old_rel_path=old_rel, new_doc_id=new_id, new_rel_path=new_rel,
                content_hash=chash, method="identical_bytes", needs=needs, basis=basis)
            (plan.rulings if needs else plan.auto).append(cand)
    return plan
