"""On-demand markdown export of page nodes for human tools such as Obsidian.

Pages live in the store as derived nodes; markdown is an export view only, never the
persisted form. The `title`, `summary` and `keywords` columns are rendered as YAML
frontmatter, followed by the prose `body`. When documents carry web links (`Source.source_url`),
the frontmatter also lists, under `sources`, each linked document the page was written from.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..core import Node, Tier
from ..store import KnowledgeStore


def _linked_sources(store: KnowledgeStore, page: Node) -> list[tuple[str, str]]:
    """`(filename, url)` of each document behind the page that has a web link, in name order."""
    from ..query.query import _note_closure

    seen: dict[str, tuple[str, str]] = {}
    for note in _note_closure(store, page):
        doc = note.source_provenance.doc_id if note.source_provenance else None
        if doc and doc not in seen:
            src = store.get_source(doc)
            if src and src.source_url:
                seen[doc] = (src.filename, src.source_url)
    return sorted(seen.values())


def _frontmatter(node: Node, sources: list[tuple[str, str]] | None = None) -> str:
    lines = ["---", f"title: {node.title}"]
    if node.summary:
        lines.append(f"summary: {node.summary}")
    if node.keywords:
        lines.append("keywords: [" + ", ".join(node.keywords) + "]")
    lines.append(f"updated: {node.updated_at.isoformat() if node.updated_at else ''}")
    if sources:
        lines.append("sources:")
        for name, url in sources:
            lines += [f"  - name: {json.dumps(name, ensure_ascii=False)}", f"    url: {json.dumps(url)}"]
    lines.append("---")
    return "\n".join(lines)


def export_markdown(store: KnowledgeStore, out_dir: str | Path) -> int:
    """Write every page node as a `.md` file with YAML frontmatter. Returns count."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    # Walking each page's evidence costs a few reads per note; a store with no linked document
    # has nothing to list, so it skips the walk.
    linked = any(store.get_source(d).source_url for d in store.sources_index())
    for page in store.query(tier=Tier.DERIVED.value, type="page"):
        path = out / f"{page.node_id}.md"
        fm = _frontmatter(page, _linked_sources(store, page) if linked else None)
        path.write_text(f"{fm}\n\n{page.body}\n", encoding="utf-8")
        n += 1
    return n
