"""`sagekg links`: give a store's documents the web links in their corpus's link manifest.

New documents get their links when they are minted (`decode.source_links`). A store whose documents
were registered before the manifest existed, or before it changed, needs them set in place: decode
skips documents it already has, and re-decoding would rewrite each `sources` row from a bare mint,
losing the authority and dates ingest resolved. So `apply_links` updates only `source_url` and
`source_links`, one transaction for the whole store; nothing else changes and nothing goes stale.

The manifest is the record for the documents it lists: `--apply` sets their links to what it says.
A registered document it does not list keeps its links, unless `--clear-unlisted`.

`--from-columns` first writes the manifest from the named columns of the corpus's tabular documents
(`write_manifest_from_columns`), for a corpus whose documents carry their own links.

No model call. `plan_links` only reads.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from .core import SourceLink
from .decode.source_links import manifest_path, read_manifest


class LinkChange(BaseModel):
    doc_id: str
    rel_path: str
    old_url: str | None = None
    new_url: str | None = None
    new_links: dict[str, list[SourceLink]] | None = None


class LinksPlan(BaseModel):
    manifest: str
    manifest_found: bool = False
    entries: int = 0                 # documents the manifest lists
    unreadable_lines: int = 0        # manifest lines naming no document or no web link
    registered: int = 0              # documents in the store
    matched: int = 0                 # registered documents the manifest lists
    unmatched: list[str] = Field(default_factory=list)   # listed rel_paths the store does not hold
    unlisted: int = 0                # registered documents the manifest does not list
    unchanged: int = 0
    changes: list[LinkChange] = Field(default_factory=list)


class LinksReport(BaseModel):
    updated: int = 0
    cleared: int = 0
    with_link: int = 0               # documents with a source_url after the update
    registered: int = 0


def plan_links(store, sources_dir: str | Path, *, clear_unlisted: bool = False) -> LinksPlan:
    """What `apply_links` would change, compared row by row with the store."""
    entries, bad = read_manifest(sources_dir)
    path = manifest_path(sources_dir)
    index = store.sources_index()
    by_rel = {rel: doc_id for doc_id, (_, rel) in index.items()}
    plan = LinksPlan(manifest=str(path), manifest_found=path.exists(), entries=len(entries),
                     unreadable_lines=bad, registered=len(index))
    plan.unmatched = sorted(rel for rel in entries if rel not in by_rel)
    for doc_id, (_, rel) in sorted(index.items(), key=lambda kv: kv[1][1]):
        src = store.get_source(doc_id)
        if rel in entries:
            plan.matched += 1
            url, links = entries[rel]
        else:
            plan.unlisted += 1
            if not clear_unlisted:
                continue
            url, links = None, None
        if src.source_url == url and (src.source_links or None) == (links or None):
            plan.unchanged += 1
            continue
        plan.changes.append(LinkChange(doc_id=doc_id, rel_path=rel, old_url=src.source_url,
                                       new_url=url, new_links=links))
    return plan


def apply_links(store, plan: LinksPlan) -> LinksReport:
    """Set the planned links in one transaction; a change for a document no longer registered
    stops it with nothing written."""
    rep = LinksReport(registered=plan.registered)
    with store.transaction():
        for c in plan.changes:
            if not store.set_source_links(c.doc_id, c.new_url, c.new_links):
                raise RuntimeError(f"links: {c.doc_id} is no longer registered; nothing was written")
            rep.updated += 1
            rep.cleared += c.new_url is None
    rep.with_link = sum(1 for d in store.sources_index() if store.get_source(d).source_url)
    return rep
