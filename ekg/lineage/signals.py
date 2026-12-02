"""Propose source pairs that might be one artifact at two revisions.

The blocker for source identity, mirroring `harmonize/blocking.py`: signals propose, a guard
vetoes, an adjudicator rules. Nothing here links anything.

Signals (a pair needs `ordered_time` and at least one content signal):

  * ordered_time (required): "B revises A" has a direction, so both dates must clear the same
    confidence gate the claims stage uses for a hard temporal edge, and be strictly ordered.
  * near_duplicate_content: rare-token Jaccard over the two sources' notes; high for a document
    and its later version, low for two documents about one subject.
  * shared_rare_identifier: an identifier-shaped token present in both and uncommon in the
    corpus. Assists a weaker content match; never sufficient alone.
  * revision_role: both sources' canonical dates have the same date role, and it is one of the
    caller's `revision_roles` (e.g. a last-updated date).

The thresholds are heuristics; a wrong proposal costs one adjudication call and is rejected.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..core import Ordinal, TemporalValue, identifier_tokens
from ..core.enums import ORDINAL_RANK

#: Rare-token Jaccard at/above which two sources are treated as near-duplicates on their own.
_NEAR_DUP_MIN = 0.34
#: The lower bar a content match may clear when a shared rare identifier also supports the pair.
_ID_ASSISTED_MIN = 0.18
#: A token must appear in at most this fraction of sources to count as a rare identifier. A
#: programme-wide id discriminates nothing; a record id does. A fraction scales with corpus size.
_ID_MAX_DOC_FRACTION = 0.6
_TOKEN_RE = re.compile(r"[\w-]+", re.UNICODE)
#: Tokens in at least this fraction of sources are the corpus's own stopwords (derived from the
#: corpus, not a hardcoded list).
_COMMON_DOC_FRACTION = 0.8
#: At most this many proposals per source, best-scoring first; bounds adjudication cost when one
#: artifact has many revisions.
_MAX_PROPOSALS_PER_SOURCE = 3


@dataclass
class SourceView:
    """The read-only facts a signal may use about one source. The caller assembles these, so this
    module needs no store."""
    doc_id: str
    filename: str
    content_hash: str
    valid_time: TemporalValue | None
    date_role: str = ""
    tokens: set[str] = field(default_factory=set)      # rare-ish content tokens from its notes
    ids: set[str] = field(default_factory=set)         # identifier-shaped tokens in its notes
    entity_ids: set[str] = field(default_factory=set)  # entities its notes anchor on
    note_titles: list[str] = field(default_factory=list)
    #: How the document opens: its decoded text, else its first extracted fact. Not a signal; shown to
    #: the adjudicator, since a document usually states what it is in its first line and filenames may
    #: be content hashes.
    head: str = ""


@dataclass
class LineageCandidate:
    """A proposed revision pair, already ordered. `score` ranks adjudication order; it is not a
    confidence and nothing downstream thresholds on it."""
    new: SourceView
    old: SourceView
    signals: list[str]
    score: float
    shared_ids: list[str] = field(default_factory=list)


def tokenize(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text or "")}


#: Re-exported from `core`, which entity blocking also uses, so both share one definition of an
#: identifier token.
identifier_tokens = identifier_tokens


def corpus_stopwords(views: list[SourceView]) -> set[str]:
    """Tokens present in nearly every source: this corpus's own uninformative vocabulary,
    measured rather than listed."""
    if len(views) < 3:
        return set()
    counts: Counter[str] = Counter()
    for v in views:
        counts.update(v.tokens)
    cut = math.ceil(_COMMON_DOC_FRACTION * len(views))
    return {t for t, c in counts.items() if c >= cut}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _date_gate_ok(vt: TemporalValue | None) -> bool:
    """The same gate the claims stage puts on a hard temporal edge: a low-confidence date may not
    drive one. Must stay identical, or a lineage could imply a `supersedes` edge the claims stage
    would refuse to make."""
    return vt is not None and vt.known and ORDINAL_RANK[vt.confidence] >= ORDINAL_RANK[Ordinal.MEDIUM]


def _order(a: SourceView, b: SourceView) -> tuple[SourceView, SourceView] | None:
    """(newer, older) iff strictly ordered and both dates clear the gate, else None. Overlapping
    intervals do not order."""
    if not (_date_gate_ok(a.valid_time) and _date_gate_ok(b.valid_time)):
        return None
    if a.valid_time.is_after(b.valid_time):  # type: ignore[union-attr]
        return a, b
    if b.valid_time.is_after(a.valid_time):  # type: ignore[union-attr]
        return b, a
    return None


def two_separate_events(a: SourceView, b: SourceView, event_roles: frozenset[str]) -> bool:
    """Both documents are dated in one of the profile's event roles, at different times: they
    record two events (two meetings, two days of one congress), so neither revises the other.
    Overlapping dates are one event."""
    return (a.date_role in event_roles and b.date_role in event_roles
            and a.valid_time is not None and b.valid_time is not None
            and (a.valid_time.is_after(b.valid_time) or b.valid_time.is_after(a.valid_time)))


#: Tokens in more than this many eligible sources are counted with a dense 0/1 matrix product;
#: rarer ones through the pairs of sources that share them.
_DENSE_DF = 200
#: Rows of the dense product computed at once.
_BLOCK_ROWS = 2048


def _content_pairs(views: list[SourceView], lean: dict[str, set[str]], rare: list[set[str]],
                   event_roles: frozenset[str]) -> list[tuple[int, int, int, int]]:
    """Every pair `(i, j, |lean_i ∩ lean_j|, |lean_i ∪ lean_j|)`, `i < j`, that `propose`'s body
    could keep, in `(i, j)` order: both dates pass `_date_gate_ok`, strictly ordered, not two
    separate events, and a content overlap that clears `_NEAR_DUP_MIN`, or `_ID_ASSISTED_MIN`
    with a shared rare identifier. Every condition is necessary for the body to emit the pair,
    and the overlaps are exact integer counts, so the body's result is the all-pairs one."""
    elig = [k for k, v in enumerate(views) if _date_gate_ok(v.valid_time) and lean[v.doc_id]]
    m = len(elig)
    if m < 2:
        return []
    sets = [lean[views[k].doc_id] for k in elig]
    df: Counter[str] = Counter()
    for s in sets:
        df.update(s)
    dense = {x: c for c, x in enumerate(sorted(x for x, c in df.items() if c > _DENSE_DF))}
    X = np.zeros((m, len(dense)), dtype=np.float32)  # 0/1; sums stay exact below 2**24
    postings: dict[str, list[int]] = defaultdict(list)
    for r, s in enumerate(sets):
        for x in s:
            c = dense.get(x)
            if c is None:
                postings[x].append(r)
            else:
                X[r, c] = 1.0
    size = np.array([len(s) for s in sets], dtype=np.int64)
    start = np.array([views[k].valid_time.start.toordinal() for k in elig], dtype=np.int64)
    end = np.array([(views[k].valid_time.end or views[k].valid_time.start).toordinal() for k in elig],
                   dtype=np.int64)
    event = np.array([views[k].date_role in event_roles for k in elig], dtype=bool)
    codes = [np.asarray(p, dtype=np.int64)[iu] * m + np.asarray(p, dtype=np.int64)[ju]
             for p in postings.values() if len(p) > 1
             for iu, ju in [np.triu_indices(len(p), 1)]]
    rare_codes = np.sort(np.concatenate(codes)) if codes else np.empty(0, dtype=np.int64)

    out: list[tuple[int, int, int, int]] = []
    for b0 in range(0, m, _BLOCK_ROWS):
        b1 = min(m, b0 + _BLOCK_ROWS)
        width = m - b0
        inter = (X[b0:b1] @ X[b0:].T).astype(np.int64)  # rows b0..b1 against columns b0..m
        lo, hi = np.searchsorted(rare_codes, [b0 * m, b1 * m])
        if hi > lo:
            cc = rare_codes[lo:hi]
            cell, n = np.unique((cc // m - b0) * width + (cc % m - b0), return_counts=True)
            inter[cell // width, cell % width] += n
        union = size[b0:b1, None] + size[None, b0:] - inter
        keep = np.arange(b0, b1)[:, None] < np.arange(b0, m)[None, :]
        keep &= (start[b0:b1, None] > end[None, b0:]) | (start[None, b0:] > end[b0:b1, None])
        keep &= ~(event[b0:b1, None] & event[None, b0:])
        # the body's float test is `inter / union >= bar`; compare that exact division
        sim = np.zeros(inter.shape, dtype=np.float64)
        np.divide(inter, union, out=sim, where=keep & (union > 0))
        near = keep & (sim >= _NEAR_DUP_MIN)
        assisted = keep & ~near & (sim >= _ID_ASSISTED_MIN)
        for i, j in zip(*np.nonzero(near)):
            out.append((elig[b0 + i], elig[b0 + j], int(inter[i, j]), int(union[i, j])))
        for i, j in zip(*np.nonzero(assisted)):
            a, b = elig[b0 + i], elig[b0 + j]
            if rare[a] & rare[b]:
                out.append((a, b, int(inter[i, j]), int(union[i, j])))
    out.sort()
    return out


def propose(views: list[SourceView], *, revision_roles: frozenset[str] = frozenset(),
            event_roles: frozenset[str] = frozenset()) -> list[LineageCandidate]:
    """Candidate revision pairs, best-scoring first, capped per source.

    `revision_roles` are the date roles that mean "this document has versions" (`updated_at`
    and the like), supplied by the caller. A pair the guard would veto as two separate events
    (`event_roles`, the profile's) is dropped before the cap, so it cannot take a real pair's
    place."""
    stop = corpus_stopwords(views)
    lean = {v.doc_id: (v.tokens - stop) for v in views}
    id_docs: Counter[str] = Counter()
    for v in views:
        id_docs.update(set(v.ids))
    # Floor of 2: a shared identifier appears in at least two documents, and the fraction alone
    # gives a cap below 2 for corpora of fewer than 4 sources.
    id_cut = max(2, math.floor(_ID_MAX_DOC_FRACTION * len(views)))

    rare = [{x for x in v.ids if 1 < id_docs[x] <= id_cut} for v in views]
    out: list[LineageCandidate] = []
    for i, j, inter, union in _content_pairs(views, lean, rare, event_roles):
        a, b = views[i], views[j]
        ordered = _order(a, b)
        if ordered is None:
            continue  # cannot say which revises which
        new, old = ordered
        if two_separate_events(new, old, event_roles):
            continue
        sim = inter / union  # `_jaccard` of the two lean sets, from their exact counts
        shared = sorted(x for x in (new.ids & old.ids) if 1 < id_docs[x] <= id_cut)
        signals = ["ordered_time"]
        if shared:
            signals.append("shared_rare_identifier")
        if new.date_role and new.date_role == old.date_role and new.date_role in revision_roles:
            signals.append("revision_role")
        if sim >= _NEAR_DUP_MIN:
            signals.append("near_duplicate_content")
        elif shared and sim >= _ID_ASSISTED_MIN:
            signals.append("identifier_assisted_content")
        else:
            continue  # time order alone is not evidence of a revision
        out.append(LineageCandidate(new=new, old=old, signals=signals, score=sim,
                                    shared_ids=shared))

    out.sort(key=lambda c: c.score, reverse=True)
    kept: list[LineageCandidate] = []
    per_source: Counter[str] = Counter()
    for c in out:
        if (per_source[c.new.doc_id] >= _MAX_PROPOSALS_PER_SOURCE
                or per_source[c.old.doc_id] >= _MAX_PROPOSALS_PER_SOURCE):
            continue
        per_source[c.new.doc_id] += 1
        per_source[c.old.doc_id] += 1
        kept.append(c)
    return kept
