"""Lineage `propose` returns what the all-pairs loop it replaced returned."""

from __future__ import annotations

import math
import random
from collections import Counter
from datetime import date, timedelta

from ekg.core import DatePrecision, Ordinal, TemporalValue
from ekg.lineage import signals as S


def _all_pairs(views, *, revision_roles=frozenset(), event_roles=frozenset()):
    """The previous implementation, kept as the oracle."""
    stop = S.corpus_stopwords(views)
    lean = {v.doc_id: (v.tokens - stop) for v in views}
    id_docs: Counter = Counter()
    for v in views:
        id_docs.update(set(v.ids))
    id_cut = max(2, math.floor(S._ID_MAX_DOC_FRACTION * len(views)))
    out = []
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            a, b = views[i], views[j]
            ordered = S._order(a, b)
            if ordered is None:
                continue
            new, old = ordered
            if S.two_separate_events(new, old, event_roles):
                continue
            sim = S._jaccard(lean[new.doc_id], lean[old.doc_id])
            shared = sorted(x for x in (new.ids & old.ids) if 1 < id_docs[x] <= id_cut)
            signals = ["ordered_time"]
            if shared:
                signals.append("shared_rare_identifier")
            if new.date_role and new.date_role == old.date_role and new.date_role in revision_roles:
                signals.append("revision_role")
            if sim >= S._NEAR_DUP_MIN:
                signals.append("near_duplicate_content")
            elif shared and sim >= S._ID_ASSISTED_MIN:
                signals.append("identifier_assisted_content")
            else:
                continue
            out.append(S.LineageCandidate(new=new, old=old, signals=signals, score=sim, shared_ids=shared))
    out.sort(key=lambda c: c.score, reverse=True)
    kept, per = [], Counter()
    for c in out:
        if per[c.new.doc_id] >= S._MAX_PROPOSALS_PER_SOURCE or per[c.old.doc_id] >= S._MAX_PROPOSALS_PER_SOURCE:
            continue
        per[c.new.doc_id] += 1
        per[c.old.doc_id] += 1
        kept.append(c)
    return kept


def _views(rng: random.Random, n: int, vocab: int = 3000) -> list[S.SourceView]:
    base, roles = date(2018, 1, 1), ["updated_at", "event_date", "published_at", ""]
    out, fams = [], []
    for k in range(n):
        r = rng.random()
        if fams and r < 0.35:  # a revision of an earlier document
            src = rng.choice(fams)
            toks = {x for x in src.tokens if rng.random() < rng.uniform(0.3, 0.98)}
            toks |= {f"t{rng.randrange(vocab)}" for _ in range(rng.randrange(0, 15))}
            ids = set(src.ids) | ({f"id{rng.randrange(300)}"} if rng.random() < 0.5 else set())
        elif r < 0.4:  # tiny or empty (ties)
            toks = {f"t{rng.randrange(20)}" for _ in range(rng.randrange(0, 3))}
            ids = {f"id{rng.randrange(10)}"}
        else:
            toks = {f"t{int(rng.paretovariate(1.1)) % vocab}" for _ in range(rng.randrange(1, 60))}
            ids = {f"rec{k}"} | {f"id{rng.randrange(300)}" for _ in range(rng.randrange(0, 4))}
        if rng.random() < 0.9:
            toks |= {"common", "word"}
        c = rng.random()
        vt = None
        if c > 0.08:
            d = base + timedelta(days=rng.randrange(0, 900))
            vt = TemporalValue(start=d, end=d + timedelta(days=rng.choice([0, 0, 30, 365])),
                               precision=DatePrecision.DAY,
                               confidence=Ordinal.LOW if c < 0.25 else Ordinal.MEDIUM if c < 0.6 else Ordinal.HIGH)
        v = S.SourceView(doc_id=f"d{k}", filename=f"f{k}", content_hash="", valid_time=vt,
                         date_role=rng.choice(roles), tokens=toks, ids=ids)
        out.append(v)
        if rng.random() < 0.5:
            fams.append(v)
    return out


def _key(cands, views):
    pos = {id(v): k for k, v in enumerate(views)}
    return [(pos[id(c.new)], pos[id(c.old)], tuple(c.signals), c.score, tuple(c.shared_ids)) for c in cands]


def test_propose_matches_the_all_pairs_loop(monkeypatch):
    for n, seed, dense_df in ((0, 1, 200), (1, 1, 200), (2, 2, 200), (60, 3, 200), (400, 4, 200),
                              (400, 5, 3), (700, 6, 25)):
        monkeypatch.setattr(S, "_DENSE_DF", dense_df)  # exercise both overlap counters
        monkeypatch.setattr(S, "_BLOCK_ROWS", 97)
        views = _views(random.Random(seed), n)
        kw = dict(revision_roles=frozenset({"updated_at"}), event_roles=frozenset({"event_date"}))
        got, want = S.propose(views, **kw), _all_pairs(views, **kw)
        assert _key(got, views) == _key(want, views)
        assert n < 60 or want  # the larger cases produce proposals
