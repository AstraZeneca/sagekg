"""Document anchors: a name or a metadata value the question uses that the store holds for its
documents, not (or not only) in their notes.

Two sources, both written by ingest; `lint` fills any that are missing:
- the names each document contains (`source_inventory_mentions`, `ekg/names/`), looked up by
  exact `normalize_surface` key, as surface or full name;
- the document metadata a profile maps (`sources.metadata`, `ekg/metadata.py`), searched through
  `doc_fts` and confirmed against the stored value.

At most one document anchor per question, found after the entity anchors
(`guardrails.question_anchors`) and only in the words they did not take. Its documents' best
notes join the context, each with one line saying why (`answer`)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..core import identifier_tokens, normalize_surface
from ..store import KnowledgeStore
from . import guardrails as gr

#: The documents whose notes join the context for one anchor.
MAX_DOCUMENTS = 3
#: A name or value in more documents than max(this, `_DOC_SHARE` of them) is too common to pick
#: documents by: a name gets one summary line instead, a metadata value nothing.
_MIN_DOC_CAP = 5
_DOC_SHARE = 0.01
_YEAR = re.compile(r"^(1[89]|2\d)\d\d$")
_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class DocumentAnchor:
    """A name or metadata value the question uses, and the documents it picks."""

    surface: str                       # normalized, as matched in the question
    kind: str                          # "name" or "metadata"
    doc_ids: tuple[str, ...]           # every matched document, direct first, newest first
    total: int
    summary: bool                      # over the document cap: one note, with a count line
    lines: dict[str, str] = field(default_factory=dict)   # doc_id -> the line for its note

    def as_dict(self) -> dict:
        return {"surface": self.surface, "kind": self.kind, "total": self.total,
                "summary": self.summary, "doc_ids": list(self.doc_ids[:MAX_DOCUMENTS])}


def _words(question: str) -> list[str]:
    # The same words `question_anchors` reads.
    return [w for tok in re.findall(r"[\w-]+", question) for w in normalize_surface(tok).split()]


def _free_runs(words: list[str], anchors: list[gr.Anchor]) -> list[list[str]]:
    """The stretches of the question no kept entity anchor covers. A name never spans two."""
    taken = [False] * len(words)
    for a in anchors:
        sw = a.surface.split()
        for i in range(len(words) - len(sw) + 1):
            if words[i:i + len(sw)] == sw:
                for j in range(i, i + len(sw)):
                    taken[j] = True
    runs, cur = [], []
    for w, t in zip(words, taken):
        if t:
            if cur:
                runs.append(cur)
            cur = []
        else:
            cur.append(w)
    if cur:
        runs.append(cur)
    return runs


def _newest_first(store: KnowledgeStore, doc_ids, direct: set[str]) -> list[str]:
    def key(d):
        src = store.get_source(d)
        when = None
        if src is not None:
            when = src.doc_date or (src.valid_time.start if src.valid_time else None)
        return (d not in direct, -(when.toordinal() if when else 0), d)
    return sorted(doc_ids, key=key)


def _names(store, run, i, n, entity_types) -> list[dict]:
    s = run[i:i + n]
    nxt = run[i + n] if i + n < len(run) else None
    if n >= 2 and _YEAR.match(s[-1]):
        rows = store.named_documents(" ".join(s)) + \
            store.named_documents(" ".join(s[:-1]), year=int(s[-1]))
    elif nxt is not None and _YEAR.match(nxt):
        rows = store.named_documents(" ".join(s), year=int(nxt))   # the question states the year
    else:
        rows = store.named_documents(" ".join(s))
    return [r for r in rows if not entity_types or r["entity_type"] in entity_types]


def _metadata(store, phrase_words: list[str], cap: int) -> tuple[list[str], dict[str, str]]:
    """The documents whose metadata value holds the phrase, confirmed against `sources`."""
    docs = store.metadata_documents(" ".join(phrase_words), limit=cap + 1)
    hits: dict[str, str] = {}
    n = len(phrase_words)
    for d in docs:
        src = store.get_source(d)
        for f, v in ((src.metadata or {}) if src is not None else {}).items():
            vw = _WORD.findall(v.lower())
            if any(vw[k:k + n] == phrase_words for k in range(len(vw) - n + 1)):
                hits[d] = f"METADATA: {f}: {v}"
                break
    return list(hits), hits


def document_anchor(store: KnowledgeStore, question: str, anchors: list[gr.Anchor], *,
                    entity_types=None, df_ratio_max: float = gr.ANCHOR_DF_RATIO) -> DocumentAnchor | None:
    """The question's document anchor, or None.

    Looked for in the words the kept entity anchors leave, longest phrase first (at most 8
    words). A name matches by exact key; when a year follows it in the question, or ends the
    phrase, only names of that edition year count. A metadata value matches when the phrase is
    2+ consecutive words of it, one of them a 4+ character word or a number. A one-word match
    needs 4+ characters and must be rare: in at most `df_ratio_max` of notes for a name (an
    identifier always passes), in at most the document cap for a value. A name only
    `uncertain` documents carry is refused. Among the matches, the longest wins, then the
    one naming fewer documents."""
    total_nodes = gr._node_count(store)
    if total_nodes <= 0:
        return None
    ids = {normalize_surface(t) for t in identifier_tokens(question)}
    n_docs: list[int] = []          # computed once, on the first match that needs it

    def doc_cap() -> int:
        if not n_docs:
            n_docs.append(len(store.list_source_ids()))
        return max(_MIN_DOC_CAP, int(n_docs[0] * _DOC_SHARE))

    meta_rows = store.doc_fts_count()
    meta_cap = max(_MIN_DOC_CAP, int(meta_rows * _DOC_SHARE))
    found: list[tuple[int, int, DocumentAnchor]] = []
    for run in _free_runs(_words(question), anchors):
        i = 0
        while i < len(run):
            for n in range(min(gr._MAX_ANCHOR_WORDS, len(run) - i), 0, -1):
                s = " ".join(run[i:i + n])
                one_word = n == 1
                rows = _names(store, run, i, n, entity_types)
                if rows:
                    ok = not one_word or s in ids or (
                        len(s) >= gr._MIN_WORD_ANCHOR_CHARS
                        and gr._doc_freq(store, s) / total_nodes <= df_ratio_max)
                    if ok and any(r["relationship"] != "uncertain" for r in rows):
                        direct = {r["doc_id"] for r in rows if r["relationship"] == "direct"}
                        docs = _newest_first(store, {r["doc_id"] for r in rows}, direct)
                        surface = {r["doc_id"]: r["surface"] or s for r in rows}
                        over = len(docs) > doc_cap()
                        lines = {d: f"NAMES: {surface[d]} "
                                    f"({'direct' if d in direct else 'mention'})" for d in docs}
                        found.append((n, len(docs), DocumentAnchor(
                            surface=s, kind="name", doc_ids=tuple(docs), total=len(docs),
                            summary=over, lines=lines)))
                    i += n
                    break
                if meta_rows:
                    pw = _WORD.findall(s)
                    strong = any(len(w) >= 4 or w.isdigit() for w in pw)
                    if pw and strong and (len(pw) >= 2 or len(pw[0]) >= gr._MIN_WORD_ANCHOR_CHARS):
                        docs, lines = _metadata(store, pw, meta_cap)
                        if docs:
                            if len(docs) <= meta_cap:
                                found.append((n, len(docs), DocumentAnchor(
                                    surface=s, kind="metadata",
                                    doc_ids=tuple(_newest_first(store, docs, set())),
                                    total=len(docs), summary=False, lines=lines)))
                            i += n
                            break
            else:
                i += 1
    if not found:
        return None
    found.sort(key=lambda t: (t[2].summary, -t[0], t[1], t[2].surface))
    return found[0][2]


def document_notes(store: KnowledgeStore, anchor: DocumentAnchor | None,
                   terms: list[str]) -> tuple[list, dict[str, str]]:
    """The notes a document anchor adds, and the line prefixed onto each (node_id -> line).

    Up to `MAX_DOCUMENTS` documents that have notes, each by its note best matching `terms`
    (else its first). A summary anchor adds one note, of its newest document, whose line counts
    the documents and names the newest three."""
    if anchor is None:
        return [], {}
    wanted = list(anchor.doc_ids[:50])
    best = store.first_notes(wanted, terms)
    picked = [d for d in wanted if d in best][:1 if anchor.summary else MAX_DOCUMENTS]
    nodes, lines = [], {}
    for d in picked:
        node = store.get_node(best[d])
        if node is None:
            continue
        nodes.append(node)
        if anchor.summary:
            names = []
            for x in anchor.doc_ids[:3]:
                src = store.get_source(x)
                names.append(src.filename if src is not None else x)
            first = anchor.lines.get(d, "").removeprefix("NAMES: ").rsplit(" (", 1)[0]
            lines[node.node_id] = (f"NAMES: {anchor.total:,} documents name {first or anchor.surface}"
                                   f"; latest: {', '.join(names)}")
        else:
            lines[node.node_id] = anchor.lines[d]
    return nodes, lines
