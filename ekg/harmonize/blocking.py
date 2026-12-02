"""Deterministic blocking: group entities that might be duplicates.

Harmonization asks an LLM "are these the same entity?", but never over all pairs. A
deterministic pass buckets entities that share a same-entity signal within a type; only
buckets of two or more reach the LLM. Bucket size is bounded by how many surface variants
one real thing has.

Signals (union-find over each type):
  * shared normalized alias: two entities carry the same surface as an alias or name.
  * shared grounding id: same controlled-vocab identity key (`GroundingIdentity`).
  * name similarity: high difflib ratio between canonical names. Short names are skipped
    (acronyms collide).
  * shared identifier token: one name contains the identifier the other name is
    (`VOL-301` and `Volnaratinib in ... Solid Tumours (VOL-301)`). A name that repeats
    another name's identifier token is that thing or a part of it.
  * abbreviation: a short all-caps name whose letters start words of a longer name, in order
    (`GWA` and `Gizmo Widget Assembly`, `GWB` and `GizmoWidget Bench`). The only signal that
    reaches a pair sharing no substring, which name similarity skips as too short to compare.
  * co-source with a document-local entity: two same-type entities named by the same
    document, where one is known from that document alone and the other appears elsewhere.
    This catches an identifier and a description of the same thing, which no lexical
    signal joins.

All signals are string or graph structure, with no domain vocabulary. A signal only
proposes: every cluster still passes the guard's vetoes and an LLM adjudication.
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from difflib import SequenceMatcher

from ..core import identifier_tokens, normalize_surface
from ..resolve.identity import GroundingIdentity
from ..store import KnowledgeStore

_log = logging.getLogger(__name__)

#: Minimum normalized-name length eligible for the fuzzy name-similarity signal (short
#: strings are acronyms/codes that collide; they still block via shared-alias/grounding).
_NAME_SIM_MIN_LEN = 6
#: difflib ratio at/above which two canonical names are treated as a possible variant pair.
_NAME_SIM_CUTOFF = 0.86

#: Most same-type entities one document may name before its co-source signal is ignored. A
#: document naming many things of one type is enumerating them (a gene list, a table), not
#: renaming one.
_CO_SOURCE_MAX_PER_DOC = 4

#: Most same-type entity names one identifier token may appear in before it is ignored. A token
#: shared by more names is a programme/series label ("PHASE-3", a platform id), and pairing on
#: it would fuse a whole family into one cluster.
_ID_SHARE_MAX_ENTITIES = 4

#: Shortest and longest a name may be to read as a short form of another. Past five characters a
#: string is a name in its own right, and name similarity compares it (`_NAME_SIM_MIN_LEN`).
_ABBREV_MIN_LEN = 2
_ABBREV_MAX_LEN = 5
#: Characters that make a name denote several things ("Foo/Bar", "Foo+Bar"): a short form names
#: one thing, so it is not read against such a name.
_ABBREV_CONJUNCTIONS = "/+"
#: Most long names one short name may expand to before the signal is dropped for it: a short form
#: that fits many names is the short form of none of them in particular.
_ABBREV_MAX_EXPANSIONS = 3
#: Fewest letters a long name must have beyond the short one (one elided letter is an inflection
#: or a typo, which name similarity judges).
_ABBREV_MIN_ELISION = 2
#: Words a short form may skip without counting them as content ("Johnson and Johnson").
_ABBREV_STOPWORDS = frozenset({"a", "an", "and", "at", "for", "in", "of", "on", "the", "to"})
#: A word of a name: a run of capitals not followed by a lowercase letter, or an optional capital
#: and lowercase letters, so a camel-cased name splits into its words ("GizmoWidget").
_WORD_RUN_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")

#: Fewest name pairs between `block` progress calls (about 30 s of comparisons), so a small
#: corpus reports only its start and end.
_PROGRESS_MIN_PAIRS = 1_000_000

#: An ontology concept id: uppercase prefix + colon + code, e.g. MONDO:0001056, HGNC:6161.
#: The uppercase prefix skips the lowercase scheme in "mondo:MONDO:0001056". Only the
#: provenance-only reading uses it; it cannot read ids that are not CURIEs (CHEMBL1773, a ROR url).
_GROUNDING_RE = re.compile(r"([A-Z][A-Z0-9]+:[A-Za-z0-9]+)")

#: What `merge_entity` puts between the resolver's provenance and each merge note it appends.
_PROVENANCE_SEP = " | "


class _UnionFind:
    def __init__(self, items):
        self._p = {i: i for i in items}

    def find(self, x):
        while self._p[x] != x:
            self._p[x] = self._p[self._p[x]]
            x = self._p[x]
        return x

    def union(self, a, b):
        self._p[self.find(a)] = self.find(b)


def grounding_of(resolver_provenance: str | None, entity_id: str | None = None) -> str | None:
    """The controlled-vocab id an entity is grounded on, or None for alias-DB mints.

    With `entity_id`: resolve keys a vocabulary-grounded entity on the vocabulary's own id and
    ends its provenance with `:<that id>` (`chembl:CHEMBL1773`, `hgnc:HGNC:6161`,
    `llm-expand:...->Example Org:https://ror.org/<id>`), so the grounding is the entity id
    when the resolver's part of the provenance ends with it. This reads any vocabulary's id
    format, a profile's own files included.

    Without `entity_id` (provenance only): the last `PREFIX:CODE` in the string, which reads
    ontology CURIEs (`mondo:MONDO:123` -> MONDO:123) and nothing else."""
    if not resolver_provenance:
        return None
    if entity_id is not None:
        resolver_part = resolver_provenance.split(_PROVENANCE_SEP, 1)[0]
        return entity_id if resolver_part.endswith(":" + entity_id) else None
    hits = _GROUNDING_RE.findall(resolver_provenance)
    return hits[-1] if hits else None  # last id wins (llm-expand:...:MONDO:x -> MONDO:x)


def _name_similar(a: str, b: str) -> bool:
    na, nb = normalize_surface(a), normalize_surface(b)
    if len(na) < _NAME_SIM_MIN_LEN or len(nb) < _NAME_SIM_MIN_LEN:
        return False
    return SequenceMatcher(None, na, nb).ratio() >= _NAME_SIM_CUTOFF


def _short_form(name: str) -> str | None:
    """`name` as a short form, lowercased, or None: 2–5 capital letters once `&` and `.` are
    dropped ("J&J" -> "jj"). A lowercase string is a word, not a written-out short form."""
    s = name.strip().replace("&", "").replace(".", "")
    if _ABBREV_MIN_LEN <= len(s) <= _ABBREV_MAX_LEN and s.isalpha() and s.isupper():
        return s.lower()
    return None


def _name_words(name: str) -> list[str] | None:
    """The words of a long name, lowercased, split at non-letters and camel-case humps; None for a
    name a short form is never read against (a digit is identity-bearing; `/` or `+` joins
    several things)."""
    if any(c.isdigit() for c in name) or any(c in _ABBREV_CONJUNCTIONS for c in name):
        return None
    words = [w.lower() for part in re.split(r"[^A-Za-z]+", name) for w in _WORD_RUN_RE.findall(part)]
    return words or None


def _abbreviates(short: str, long: str) -> bool:
    """Whether `short` reads as a short form of `long`: its letters are `long`'s letters in order,
    from the same first letter, where each letter either continues the word the previous one was
    in or starts a later word (whole words may be skipped). When `long` has two or more content
    words, the short form starts at least two of them (`CAR` is not "Carcinoma of the Breast");
    against a one-word name it is not a plain prefix of it (`CAR` is not "Carcinoma"). One-way:
    being a short form is not symmetric."""
    s = _short_form(short)
    words = _name_words(long)
    if s is None or not words or any(c.isdigit() for c in short):
        return False
    return _fits(s, words)


def _fits(s: str, words: list[str]) -> bool:
    """`_abbreviates` on a short form `s` and the words of a long name."""
    letters = "".join(words)
    if len(letters) < len(s) + _ABBREV_MIN_ELISION or words[0][0] != s[0] or s in words:
        return False
    content = {i for i, w in enumerate(words) if w not in _ABBREV_STOPWORDS}
    if len(content) <= 1 and letters.startswith(s):
        return False   # a clipped prefix of a single word is that word, not its short form
    need = 2 if len(content) >= 2 else 1

    def walk(k: int, w: int, p: int, started: frozenset) -> bool:
        if k == len(s):
            return len(started & content) >= need
        c = s[k]
        at = words[w].find(c, p)          # continue the current word
        if at >= 0 and walk(k + 1, w, at + 1, started):
            return True
        return any(words[j][0] == c and walk(k + 1, j, 1, started | {j})   # start a later word
                   for j in range(w + 1, len(words)))

    return walk(1, 0, 1, frozenset({0}))


def _union_abbreviations(ents: list[dict], uf) -> None:
    """Join each short-form name to the long names it abbreviates, when it fits at most
    `_ABBREV_MAX_EXPANSIONS` of them. Long names are indexed by first letter, so only names that
    can be short forms are compared, and only against names starting with their letter."""
    by_first: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    for e in ents:
        words = _name_words(e["name"])
        if words:
            by_first[words[0][0]].append((e["id"], words))
    for e in ents:
        s = _short_form(e["name"])
        if s is None or any(c.isdigit() for c in e["name"]):
            continue
        long_ids = [oid for oid, words in by_first.get(s[0], ())
                    if oid != e["id"] and _fits(s, words)]
        if len(long_ids) <= _ABBREV_MAX_EXPANSIONS:
            for long_id in long_ids:
                uf.union(e["id"], long_id)


def _ratio_bound(matches: int, total: int) -> float:
    """`SequenceMatcher.ratio`'s expression (difflib `_calculate_ratio`) for a match count."""
    return 2.0 * matches / total if total else 1.0


def _union_similar_names(ents: list[dict], uf: "_UnionFind",
                         on_row: Callable[[int], None] | None = None) -> None:
    """Union every pair of `ents` whose names are `_name_similar`. The clusters depend only on
    which pairs are similar, so a pair is skipped when an upper bound of its `ratio()` (difflib's
    `real_quick_ratio`, from the two lengths, then `quick_ratio`, from shared characters) is
    already below the cutoff; the remaining pairs are tested exactly as `_name_similar` does."""
    names = [normalize_surface(e["name"]) for e in ents]
    lens = [len(n) for n in names]
    by_len: dict[int, list[int]] = defaultdict(list)
    for k, n in enumerate(lens):
        if n >= _NAME_SIM_MIN_LEN:
            by_len[n].append(k)
    counts = [Counter(n) for n in names]
    for i, la in enumerate(lens):
        if on_row is not None and i:
            on_row(i - 1)
        if la < _NAME_SIM_MIN_LEN:
            continue
        cand: list[int] = []
        # real_quick_ratio = 2·min(la, lb)/(la + lb) bounds ratio(); the range below is wider
        # than it allows, and each length is then tested with the exact expression.
        lo = max(_NAME_SIM_MIN_LEN, int(la * _NAME_SIM_CUTOFF / (2 - _NAME_SIM_CUTOFF)) - 1)
        hi = int(la * (2 - _NAME_SIM_CUTOFF) / _NAME_SIM_CUTOFF) + 2
        for lb in range(lo, hi + 1):
            if _ratio_bound(min(la, lb), la + lb) < _NAME_SIM_CUTOFF:
                continue
            cand.extend(j for j in by_len.get(lb, ()) if j > i)
        cand.sort()
        ca = counts[i]
        for j in cand:
            cb = counts[j]
            shared = sum(min(v, cb[ch]) for ch, v in ca.items() if ch in cb)  # quick_ratio
            if _ratio_bound(shared, la + lens[j]) < _NAME_SIM_CUTOFF:
                continue
            if uf.find(ents[i]["id"]) != uf.find(ents[j]["id"]) and \
                    SequenceMatcher(None, names[i], names[j]).ratio() >= _NAME_SIM_CUTOFF:
                uf.union(ents[i]["id"], ents[j]["id"])
    if on_row is not None and lens:
        on_row(len(lens) - 1)


def facts_grounding(entity_type: str, entity_id: str, resolver_provenance: str | None,
                    identity: GroundingIdentity | None) -> str | None:
    """The `grounding` the guard, blocking, cache key and prompt see: the identity key of the
    entity's vocabulary id (`GroundingIdentity.key`), or with no `identity` the provenance-only
    reading of `grounding_of`."""
    if identity is None:
        return grounding_of(resolver_provenance)
    return identity.key(entity_type, grounding_of(resolver_provenance, entity_id))


def entity_facts(store: KnowledgeStore, identity: GroundingIdentity | None = None) -> list[dict]:
    """Per-entity facts the blocker + adjudicator need, read-only from the store:
    `id, type, name, aliases, grounding, refs, docs` (refs = referencing-node count,
    docs = the source documents its notes came from, used by the co-source signal).
    `grounding` is `facts_grounding`'s key."""
    entities = store.list_entities()
    out = []
    for e in entities:
        nodes = store.get_nodes_for_entity(e.entity_id)
        docs = sorted({n.source_provenance.doc_id for n in nodes if n.source_provenance})
        out.append(
            {
                "id": e.entity_id,
                "type": e.type,
                "name": e.canonical_name,
                "aliases": list(e.aliases),
                "grounding": facts_grounding(e.type, e.entity_id, e.resolver_provenance, identity),
                "refs": len(nodes),
                "docs": docs,
            }
        )
    return out


def block(facts: list[dict], *,
          progress: Callable[[int, int], None] | None = None,
          fits: Callable[[list[dict]], bool] | None = None) -> list[list[dict]]:
    """Cluster entities (within each type) that share a same-entity signal. Returns the
    clusters of size ≥ 2, largest first; deterministic for a given input order.

    `progress(done, total)` is called as the name-similarity pairs are compared, about every 1%
    and at the end. That all-pairs loop dominates blocking cost; the other signals are linear
    and are not counted.

    `fits(cluster)` says whether one adjudication can take a cluster. A cluster it rejects is
    split (`_split`) into pieces it accepts; one it accepts, and every cluster of two, is returned
    unchanged."""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for f in facts:
        by_type[f["type"]].append(f)
    pairs_total = sum(len(v) * (len(v) - 1) // 2 for v in by_type.values())
    pairs_step = max(pairs_total // 100, _PROGRESS_MIN_PAIRS)
    pairs_done = pairs_reported = 0
    if progress and pairs_total:
        progress(0, pairs_total)

    clusters: list[list[dict]] = []
    for ents in by_type.values():
        idx = {e["id"]: e for e in ents}
        uf = _UnionFind(list(idx))

        by_alias: dict[str, list[str]] = defaultdict(list)
        by_ground: dict[str, list[str]] = defaultdict(list)
        for e in ents:
            for surf in {normalize_surface(x) for x in (e["aliases"] + [e["name"]]) if x}:
                by_alias[surf].append(e["id"])
            if e["grounding"]:
                by_ground[e["grounding"]].append(e["id"])
        for group in (*by_alias.values(), *by_ground.values()):
            for other in group[1:]:
                uf.union(group[0], other)

        def _row_done(i: int, n: int = len(ents)) -> None:
            nonlocal pairs_done, pairs_reported
            pairs_done += n - i - 1
            if progress and pairs_done - pairs_reported >= pairs_step:
                progress(pairs_done, pairs_total)
                pairs_reported = pairs_done

        _union_similar_names(ents, uf, on_row=_row_done)

        # shared identifier token: `VOL-301` and `… (VOL-301)`. Read off the raw names and aliases,
        # because `normalize_surface` splits `VOL-301` into two words.
        by_id_token: dict[str, list[str]] = defaultdict(list)
        for e in ents:
            toks: set[str] = set()
            for text in (e["name"], *e["aliases"]):
                toks |= identifier_tokens(text)
            for t in toks:
                by_id_token[t].append(e["id"])
        for group in by_id_token.values():
            if len(group) > _ID_SHARE_MAX_ENTITIES:
                continue
            for other in group[1:]:
                uf.union(group[0], other)

        # abbreviation: `GWA` and `Gizmo Widget Assembly`.
        _union_abbreviations(ents, uf)

        # co-source: same document, one side an orphan (that document is its only source), the
        # other established (it also appears elsewhere). Two orphans are not paired: they are as
        # likely two things the document introduced.
        # The groups so far are the lexical ones; a cluster too big to adjudicate is split back
        # into them below, so record them before co-source joins any.
        lexical = {e["id"]: uf.find(e["id"]) for e in ents} if fits else {}
        partners: dict[str, list[str]] = defaultdict(list)   # orphan id -> established ids

        by_doc: dict[str, list[dict]] = defaultdict(list)
        for e in ents:
            for d in e.get("docs") or ():
                by_doc[d].append(e)
        for group in by_doc.values():
            if len(group) < 2 or len(group) > _CO_SOURCE_MAX_PER_DOC:
                continue
            orphans = [e for e in group if len(e["docs"]) == 1]
            established = [e for e in group if len(e["docs"]) > 1]
            for x in orphans:
                for y in established:
                    uf.union(x["id"], y["id"])
                    if fits:
                        partners[x["id"]].append(y["id"])

        grouped: dict[str, list[dict]] = defaultdict(list)
        for e in ents:
            grouped[uf.find(e["id"])].append(e)
        for g in grouped.values():
            if len(g) < 2:
                continue
            if fits is None or len(g) == 2 or fits(g):
                clusters.append(g)
            else:
                clusters.extend(_split(g, lexical, partners, fits))

    if progress and pairs_total and pairs_reported < pairs_total:
        progress(pairs_total, pairs_total)
    clusters.sort(key=lambda c: (-len(c), c[0]["type"], c[0]["id"]))
    return clusters


def _split(cluster: list[dict], lexical: dict[str, str], partners: dict[str, list[str]],
           fits: Callable[[list[dict]], bool]) -> list[list[dict]]:
    """Split a cluster `fits` rejects into pieces it accepts, each entity in at most one piece.

    Union-find is transitive, so co-source chains: an orphan beside two frequent entities joins
    those two. Splitting therefore keeps the lexical groups and makes co-source one hop: an
    orphan with no lexical partner joins the lexical group of the established partner whose
    name is most like its own. Any piece still rejected is bisected in normalized-name order,
    so near-identical names stay together. A piece of one member needs no verdict and is
    dropped."""
    ids = {m["id"] for m in cluster}
    by_id = {m["id"]: m for m in cluster}
    order = {m["id"]: i for i, m in enumerate(cluster)}
    lex_size: dict[str, int] = defaultdict(int)
    for m in cluster:
        lex_size[lexical[m["id"]]] += 1
    home = {m["id"]: lexical[m["id"]] for m in cluster}
    for m in cluster:
        own = [p for p in partners.get(m["id"], ()) if p in ids]
        if not own or lex_size[lexical[m["id"]]] > 1:
            continue
        name = normalize_surface(m["name"])
        best = max(own, key=lambda p: (
            SequenceMatcher(None, name, normalize_surface(by_id[p]["name"])).ratio(), -order[p]))
        home[m["id"]] = lexical[best]
    pieces: dict[str, list[dict]] = defaultdict(list)
    for m in cluster:
        pieces[home[m["id"]]].append(m)
    out: list[list[dict]] = []
    for piece in pieces.values():
        if len(piece) < 2:
            continue
        if len(piece) == 2 or fits(piece):
            out.append(piece)
        else:
            out.extend(_bisect(sorted(piece, key=lambda m: (normalize_surface(m["name"]), m["id"])),
                               fits))
    _log.info("harmonize: split a %s cluster of %d member(s) over the prompt budget into %d "
              "piece(s), largest %d", cluster[0]["type"], len(cluster), len(out),
              max((len(p) for p in out), default=0))
    return out


def _bisect(piece: list[dict], fits: Callable[[list[dict]], bool]) -> list[list[dict]]:
    """Halve a name-ordered piece that `fits` rejected until every half is accepted. Two members
    are never split: a pair is the smallest question an adjudicator can be asked."""
    mid = len(piece) // 2
    out: list[list[dict]] = []
    for half in (piece[:mid], piece[mid:]):
        if len(half) < 2:
            continue
        if len(half) == 2 or fits(half):
            out.append(half)
        else:
            out.extend(_bisect(half, fits))
    return out
