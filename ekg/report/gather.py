"""What is in a store, section by section: plain numbers for the build report.

Read-only. The store is opened with `SqliteStore.open_read_only`, so a report can run on a store a
build still owns, or on its snapshot. Counts are aggregate SQL over the store's own tables: the
store API answers per-entity questions, and asking it once per entity would make a report on a
large store take as long as a stage. Where the engine owns a rule (grounding ids, claim staleness), the
engine's own function is called, so the report never disagrees with the stage it describes.
"""

from __future__ import annotations

import json
import logging
import re
import os
from datetime import datetime
from collections import Counter, defaultdict
from pathlib import Path

from .. import REPO_URL
from ..core import DomainProfile
from ..store.sqlite_store import SqliteStore
from .prices import cost, price_of

_log = logging.getLogger(__name__)

#: Where the report's "see …" links point.
DOCS = f"{REPO_URL}/blob/main/docs/"

#: what a quarantine or failure reason means, in plain words. An unknown code is shown as is.
REASONS = {
    "empty_extract": "no facts found in the text",
    "low_confidence_genre": "document kind unclear",
    "unreadable_text": "text too garbled to classify",
    "empty_text_layer": "no readable text",
    "empty_text": "no readable text",
    "unknown_entity_type": "names a kind of thing the setup does not define",
    "llm_error": "model call failed",
    "model_refusal": "the model declined",
    "transient_exhausted": "model call failed",
    "error": "unexpected error",
    "internal_error": "unexpected error",
    "decode_timeout": "conversion took too long",
    "decode_fail": "file could not be converted",
    "no_decoded_text": "not converted yet",
    "parse_error": "model reply could not be read",
}

#: A failure kind with its count, singular and plural ("1 model call failed", "3 unexpected
#: errors"); a reason not here is shown with its `REASONS` label.
COUNTED = {
    "llm_error": ("model call failed", "model calls failed"),
    "transient_exhausted": ("model call failed", "model calls failed"),
    "model_refusal": ("declined by the model", "declined by the model"),
    "error": ("unexpected error", "unexpected errors"),
    "internal_error": ("unexpected error", "unexpected errors"),
    "parse_error": ("model reply could not be read", "model replies could not be read"),
}


_SINGULAR = {"entities": "entity", "documents": "document", "mentions": "mention", "groups": "group"}


def _kinds(by_reason) -> str:
    out = []
    for r, n in by_reason:
        one, many = COUNTED.get(r, (REASONS.get(r, r), REASONS.get(r, r)))
        out.append(f"{n:,} {one if n == 1 else many}")
    return ", ".join(out)


#: Failure reasons a later run of the same stage retries (the reasons above marked so).
RETRIED = ("llm_error", "model_refusal", "transient_exhausted", "error", "internal_error")
#: Decode-quality reasons that leave text a person can rule on; a file that could not be converted
#: or holds no text gives a reviewer nothing to decide.
REVIEWABLE = ("decode_garbage", "near_empty_text")
#: Share of a stage's items that must have failed before the stage is marked for attention; below it
#: the failures are counted in the stage's text but do not change its mark.
ATTENTION_SHARE = 0.01


def matched_to_list(entity_id: str, provenance: str | None) -> bool:
    """Whether resolve took this entity from a reference list. It then keeps the list's own id
    as the entity id and ends the provenance with it (`<vocab>:<id>`); an entity it created from
    a name has an `e_<type>_…` id."""
    head = (provenance or "").split(" | ")[0]
    return head.endswith(":" + entity_id)


def plain_reason(code: str | None) -> str:
    return REASONS.get(code or "", code or "unknown")


def _rows(store: SqliteStore, sql: str, params: tuple = ()) -> list:
    return store._conn.execute(sql, params).fetchall()


def _one(store: SqliteStore, sql: str, params: tuple = ()) -> int:
    row = store._conn.execute(sql, params).fetchone()
    return int(row[0] or 0) if row else 0


def _tables(store: SqliteStore) -> set[str]:
    return {r[0] for r in _rows(store, "SELECT name FROM sqlite_master WHERE type='table'")}


def overview(store: SqliteStore) -> dict:
    last = _rows(store, "SELECT run_label, command, started_at, ended_at FROM runs "
                        "ORDER BY started_at DESC LIMIT 1")
    return {
        "documents": _one(store, "SELECT COUNT(*) FROM sources"),
        "notes": _one(store, "SELECT COUNT(*) FROM nodes WHERE tier='primary'"),
        "entities": _one(store, "SELECT COUNT(*) FROM entities"),
        "claims": _one(store, "SELECT COUNT(*) FROM nodes WHERE tier='derived' AND type='claim'"),
        "pages": _one(store, "SELECT COUNT(*) FROM nodes WHERE tier='derived' AND type='page' "
                             "AND node_id LIKE 'page_%'"),
        "answers": _one(store, "SELECT COUNT(*) FROM nodes WHERE tier='derived' AND type='page' "
                               "AND node_id LIKE 'answer_%'"),
        "last_pass": dict(last[0]) if last else None,
    }


#: the stage each `llm_usage` row belongs to, in pipeline order. Ingest makes two kinds of call;
#: source lineage is decided inside the claims stage; embeddings are written by every stage that
#: writes a node, so they get their own row.
_USAGE_STAGE = {"profile": "profile", "classify": "ingest", "extract": "ingest", "vision": "ingest",
                "date": "ingest",
                "resolve": "resolve", "harmonize": "harmonize", "claims": "claims",
                "lineage": "claims",
                "generate": "generate", "lint": "lint", "embed": "embeddings"}
_ORDER = ["decode", "profile", "ingest", "resolve", "harmonize", "claims", "generate", "lint",
          "embeddings"]
#: A pass's command word -> the stage whose clock time it is (`run` is split by stage below).
_COMMAND_STAGE = {"decode": "decode", "dump": "decode", "profile": "profile", "ingest": "ingest",
                  "resolve": "resolve", "harmonize": "harmonize", "claims": "claims",
                  "generate": "generate", "lint": "lint"}


def _span_hours(start: str | None, end: str | None) -> float | None:
    try:
        return max(0.0, (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 3600)
    except (TypeError, ValueError):
        return None


def clock_hours(store: SqliteStore) -> dict[str, float]:
    """Clock time per stage, in hours: each finished pass from its start to its end, summed per
    stage. A `run` pass, which runs several stages, is split by the first and last model call of
    each stage in it. A pass resumed in a later process counts the time between them."""
    out: dict[str, float] = defaultdict(float)
    for label, command, start, end in _rows(store, "SELECT run_label, command, started_at, ended_at "
                                                    "FROM runs WHERE ended_at IS NOT NULL"):
        word = (command or "").split()[0] if command else ""
        if word in _COMMAND_STAGE:
            if (h := _span_hours(start, end)) is not None:
                out[_COMMAND_STAGE[word]] += h
        elif word == "run":
            spans: dict[str, list[str]] = {}
            for stage, lo, hi in _rows(store, "SELECT stage, MIN(updated_at), MAX(updated_at) "
                                              "FROM llm_usage WHERE run_label=? GROUP BY stage", (label,)):
                key = _USAGE_STAGE.get(stage, stage)
                if key in _COMMAND_STAGE.values():
                    cur = spans.setdefault(key, [lo, hi])
                    cur[0], cur[1] = min(cur[0], lo), max(cur[1], hi)
            for key, (lo, hi) in spans.items():
                if (h := _span_hours(lo, hi)) is not None:
                    out[key] += h
    return dict(out)


def accounting(store: SqliteStore, prices: dict | None = None, basis: str | None = None) -> dict:
    """Model calls, tokens, clock time and cost (at `basis`, the prices used; None without a prices
    file) per stage, over every pass the store has recorded (`clock_hours`)."""
    table = prices or {}
    rows = _rows(store, "SELECT stage, model, SUM(n_calls), SUM(COALESCE(input_tokens,0)), "
                        "SUM(COALESCE(cache_read_tokens,0)), SUM(COALESCE(cache_creation_tokens,0)), "
                        "SUM(COALESCE(output_tokens,0)) "
                        "FROM llm_usage GROUP BY stage, model")
    per: dict[str, dict] = {}
    by_model: dict[str, dict] = {}
    unpriced: set[str] = set()
    for stage, model, calls, tin, cr, cw, tout in rows:
        key = _USAGE_STAGE.get(stage, stage)
        m = by_model.setdefault(model or "unknown", {"model": model or "unknown", "calls": 0,
                                                     "tokens_read": 0, "tokens_written": 0,
                                                     "dollars": 0.0, "priced": True, "stages": set(),
                                                     "price": price_of(model or "", table)})
        m["calls"] += calls or 0
        m["tokens_read"] += (tin or 0) + (cr or 0) + (cw or 0)
        m["tokens_written"] += tout or 0
        m["stages"].add(key)
        a = per.setdefault(key, {"stage": key, "calls": 0, "tokens_read": 0, "tokens_written": 0,
                                 "dollars": 0.0, "models": set()})
        a["calls"] += calls or 0
        a["tokens_read"] += (tin or 0) + (cr or 0) + (cw or 0)
        a["tokens_written"] += tout or 0
        a["models"].add(model or "unknown")
        c = cost(model or "", tokens_in=tin or 0, cache_read=cr or 0, cache_write=cw or 0,
                 tokens_out=tout or 0, table=table)
        if c is None:
            unpriced.add(model or "unknown")
            m["priced"] = False
        else:
            a["dollars"] += c
            m["dollars"] += c
    clock = clock_hours(store)
    for key in clock:   # a stage with a timed pass but no model use (decode)
        per.setdefault(key, {"stage": key, "calls": 0, "tokens_read": 0, "tokens_written": 0,
                             "dollars": 0.0, "models": set()})
    for key, a in per.items():
        a["clock_hours"] = clock.get(key)
    order = {s: i for i, s in enumerate(_ORDER)}
    out = sorted(per.values(), key=lambda a: order.get(a["stage"], len(order)))
    for a in out:
        a["models"] = sorted(a["models"])
    models = sorted(by_model.values(), key=lambda m: (-m["dollars"], m["model"]))
    for m in models:
        m["stages"] = sorted(m["stages"], key=lambda s: order.get(s, len(order)))
    return {"stages": out, "models": models, "unpriced": sorted(unpriced), "basis": basis,
            "dollars": sum(a["dollars"] for a in out),
            "tokens": sum(a["tokens_read"] + a["tokens_written"] for a in out),
            "clock_hours": sum(a["clock_hours"] or 0.0 for a in out)}


def documents(store: SqliteStore) -> dict:
    by_format = _rows(store, "SELECT format, COUNT(*), SUM(decoded_at IS NOT NULL) FROM sources "
                             "GROUP BY format ORDER BY COUNT(*) DESC")
    failed = _rows(store, "SELECT reason, COUNT(DISTINCT doc_id) FROM journal "
                          "WHERE stage IN ('decode','dump_text') AND status='quarantined' "
                          "GROUP BY reason ORDER BY 2 DESC")
    failed_by_reason: Counter = Counter()
    for code, k in failed:
        failed_by_reason[plain_reason(code)] += k
    marks = ",".join("?" * len(REVIEWABLE))
    review = _one(store, f"SELECT COUNT(DISTINCT doc_id) FROM journal WHERE stage='gigo' AND "
                         f"status='quarantined' AND reason IN ({marks})", REVIEWABLE)
    # Neither converted nor recorded as failed: not tried yet.
    not_yet = _one(store, "SELECT COUNT(*) FROM sources s WHERE s.decoded_at IS NULL AND NOT EXISTS "
                          "(SELECT 1 FROM journal j WHERE j.doc_id=s.doc_id AND j.stage IN "
                          "('decode','dump_text') AND j.status='quarantined')")
    text_dir = store.get_artefact("decoded_text")
    text_bytes = None
    if text_dir and Path(text_dir).is_dir():
        text_bytes = 0
        for root, _dirs, files in os.walk(text_dir):
            for f in files:
                try:
                    text_bytes += os.stat(os.path.join(root, f)).st_size
                except OSError:
                    pass
    # An older store has no `source_url` column until something opens it read-write.
    scols = {r[1] for r in _rows(store, "PRAGMA table_info(sources)")}
    has_links = "source_url" in scols
    return {
        # Copies of one file (`Source.work_id`) counted once; None on a store from before them.
        "distinct": (_one(store, "SELECT COUNT(DISTINCT COALESCE(work_id, doc_id)) FROM sources")
                     if "work_id" in scols else None),
        "total": sum(r[1] for r in by_format),
        "converted": sum(r[2] or 0 for r in by_format),
        "linked": _one(store, "SELECT COUNT(*) FROM sources WHERE source_url IS NOT NULL") if has_links else 0,
        "by_format": [{"format": r[0] or "unknown", "documents": r[1], "converted": r[2] or 0}
                      for r in by_format],
        "failed": _one(store, "SELECT COUNT(DISTINCT doc_id) FROM journal WHERE stage IN "
                              "('decode','dump_text') AND status='quarantined'"),
        "failed_by_reason": failed_by_reason.most_common(),
        "quality_review": review,
        "not_yet": not_yet,
        "text_bytes": text_bytes,
    }


def setup(store: SqliteStore, profile: DomainProfile | None) -> dict:
    stamp = _rows(store, "SELECT name, version, content_digest, bound_from, stamped_at "
                         "FROM profile_stamps ORDER BY stamped_at DESC LIMIT 1")
    ent_counts = dict(_rows(store, "SELECT type, COUNT(*) FROM entities GROUP BY type"))
    out = {"stamp": dict(stamp[0]) if stamp else None, "profile": None}
    if profile is not None:
        vocab = {r.entity_type: r.vocabulary for r in profile.resolvers}
        out["profile"] = {
            "name": profile.name, "version": profile.version,
            "entity_types": [{"type": t, "matched_against": None if vocab.get(t) in (None, "alias")
                              else vocab.get(t),
                              "entities": ent_counts.get(t, 0)} for t in profile.entity_types],
            "genres": [g.name for g in profile.genres],
            "note_types": list(profile.note_types),
        }
    return out


def notes(store: SqliteStore) -> dict:
    kinds = _rows(store, "SELECT reason, COUNT(*) FROM journal WHERE stage='classify' AND "
                         "status='ok' GROUP BY reason ORDER BY COUNT(*) DESC")
    topics = _rows(store, "SELECT type, COUNT(*) FROM nodes WHERE tier='primary' "
                          "GROUP BY type ORDER BY COUNT(*) DESC")
    set_aside = _rows(store, "SELECT reason, COUNT(*) FROM journal WHERE stage='ingest' AND "
                             "status='quarantined' GROUP BY reason ORDER BY COUNT(*) DESC")
    years: Counter = Counter()
    undated = 0
    for (vt,) in _rows(store, "SELECT valid_time FROM sources"):
        try:
            start = (json.loads(vt) or {}).get("start") if vt else None
        except (ValueError, TypeError):
            start = None
        if start and str(start)[:4].isdigit():
            years[str(start)[:4]] += 1
        else:
            undated += 1
    authority = dict(_rows(store, "SELECT COALESCE(authority,'not set'), COUNT(*) FROM sources "
                                  "GROUP BY 1"))
    with_notes = _one(store, "SELECT COUNT(DISTINCT doc_id) FROM nodes WHERE tier='primary'")
    n_notes = sum(r[1] for r in topics)
    reasons: Counter = Counter()
    for code, n in set_aside:
        reasons[plain_reason(code)] += n
    return {
        "documents_with_notes": with_notes,
        "notes": n_notes,
        "set_aside": sum(r[1] for r in set_aside),
        "set_aside_by_reason": reasons.most_common(),
        "kinds": [(k or "unknown", n) for k, n in kinds],
        "topics": [(t, n) for t, n in topics],
        "years": sorted(years.items()),
        "undated": undated,
        "authority": authority,
    }


def entities(store: SqliteStore, profile: DomainProfile | None = None) -> dict:
    """Mentions and entities per kind. A kind has a reference list when the profile names one for
    it; without a profile, when any of its entities matched one."""
    rows = _rows(store, "SELECT entity_id, type, resolver_provenance FROM entities")
    mentions = dict(_rows(store, "SELECT entity_id, COUNT(*) FROM node_entity_refs "
                                 "WHERE entity_id IS NOT NULL GROUP BY entity_id"))
    per_type: dict[str, dict] = defaultdict(lambda: {"entities": 0, "matched": 0, "mentions": 0,
                                                     "matched_mentions": 0})
    for eid, typ, prov in rows:
        t = per_type[typ]
        t["entities"] += 1
        hit = matched_to_list(eid, prov)
        t["matched"] += hit
        t["mentions"] += mentions.get(eid, 0)
        t["matched_mentions"] += mentions.get(eid, 0) if hit else 0
    order = sorted(per_type, key=lambda k: -per_type[k]["entities"])
    if profile is not None:
        listed = {r.entity_type for r in profile.resolvers if r.vocabulary not in (None, "alias")}
    else:
        listed = {k for k, v in per_type.items() if v["matched"]}
    for k, v in per_type.items():
        v["has_list"] = k in listed
    total_refs = _one(store, "SELECT COUNT(*) FROM node_refs")
    linked = _one(store, "SELECT COUNT(*) FROM node_entity_refs WHERE entity_id IS NOT NULL")
    return {
        "entities": len(rows),
        "mentions": total_refs,
        "linked": linked,
        "matched": sum(v["matched"] for v in per_type.values()),
        "matched_mentions": sum(v["matched_mentions"] for v in per_type.values()),
        "listed_mentions": sum(v["mentions"] for v in per_type.values() if v["has_list"]),
        "listed_kinds": sum(1 for v in per_type.values() if v["has_list"]),
        "by_type": [{"type": k, **per_type[k]} for k in order],
    }


def duplicates(store: SqliteStore) -> dict:
    alive = {r[0] for r in _rows(store, "SELECT entity_id FROM entities")}
    groups = _rows(store, "SELECT entity_type, member_ids, verdict_json, status FROM harmonize_decisions")
    merged_by_type: Counter = Counter()
    for typ, prov in _rows(store, "SELECT type, resolver_provenance FROM entities "
                                  "WHERE resolver_provenance LIKE '%harmonize:%'"):
        merged_by_type[typ] += prov.count("harmonize:")
    waiting: Counter = Counter()
    groups_waiting = 0
    no_merge = 0
    for _typ, _members, verdict, status in groups:
        if status == "rejected":
            continue
        try:
            v = json.loads(verdict)
        except ValueError:
            continue
        no_merge += not v.get("merges")
        held = False
        for m in v.get("merges", []):
            losers = [x for x in m.get("merge_ids", []) if x]
            if m.get("survivor_id") in alive and any(x in alive for x in losers):
                waiting[str(m.get("confidence") or "not set")] += 1
                held = True
        groups_waiting += held
    rank = {"high": 0, "medium": 1, "low": 2}
    return {
        "groups": len(groups),
        "merged": sum(merged_by_type.values()),
        "merged_by_type": merged_by_type.most_common(),
        "waiting": sum(waiting.values()),
        "no_merge": no_merge,
        "groups_waiting": groups_waiting,
        "waiting_by_confidence": sorted(waiting.items(), key=lambda kv: rank.get(kv[0], 3)),
        "failed": _one(store, "SELECT COUNT(*) FROM journal WHERE stage='harmonize' "
                              "AND status='quarantined'"),
    }


def claims(store: SqliteStore) -> dict:
    n = _one(store, "SELECT COUNT(*) FROM nodes WHERE tier='derived' AND type='claim'")
    named = _one(store, "SELECT COUNT(DISTINCT r.entity_id) FROM node_entity_refs r "
                        "JOIN nodes n ON n.node_id=r.node_id WHERE n.tier='primary' "
                        "AND r.entity_id IS NOT NULL")
    # A note is about its first linked entity; claims and pages are built for those entities only.
    subject = _one(store, "SELECT COUNT(DISTINCT r.entity_id) FROM node_entity_refs r "
                          "JOIN nodes n ON n.node_id=r.node_id AND n.tier='primary' "
                          "WHERE r.ref_index=(SELECT MIN(ref_index) FROM node_entity_refs "
                          "WHERE node_id=r.node_id)")
    # Of the entities notes are about, those with claims (a claim of an entity notes no longer
    # name, one merged away, is not counted, so this never exceeds `subject`).
    with_claims = _one(store, "SELECT COUNT(DISTINCT r.entity_id) FROM node_entity_refs r "
                              "JOIN nodes n ON n.node_id=r.node_id AND n.tier='derived' AND n.type='claim' "
                              "WHERE r.ref_index=0 AND r.entity_id IN (SELECT r2.entity_id FROM "
                              "node_entity_refs r2 JOIN nodes n2 ON n2.node_id=r2.node_id AND "
                              "n2.tier='primary' WHERE r2.ref_index=(SELECT MIN(ref_index) FROM "
                              "node_entity_refs WHERE node_id=r2.node_id))")
    out = {"claims": n, "entities_named": named, "entities_subject": subject,
           "entities_with_claims": with_claims}
    if not n:
        return out
    conf = dict(_rows(store, "SELECT COALESCE(confidence,'not set'), COUNT(*) FROM nodes "
                             "WHERE tier='derived' AND type='claim' GROUP BY 1"))
    edges = dict(_rows(store, "SELECT type, COUNT(*) FROM edges GROUP BY type"))
    out.update({
        "confidence": conf,
        "disputed": _one(store, "SELECT COUNT(*) FROM nodes WHERE tier='derived' AND type='claim' "
                                "AND contested=1"),
        "replaced": _one(store, "SELECT COUNT(DISTINCT dst) FROM edges WHERE type='supersedes'"),
        "contradictions": edges.get("contradicts", 0),
    })
    return out


def pages(store: SqliteStore, entities_subject: int) -> dict:
    n = _one(store, "SELECT COUNT(*) FROM nodes WHERE tier='derived' AND type='page' "
                    "AND node_id LIKE 'page_%'")
    out = {"pages": n, "entities_subject": entities_subject}
    if not n:
        return out
    lengths = sorted(r[0] for r in _rows(
        store, "SELECT LENGTH(body) - LENGTH(REPLACE(body, ' ', '')) + 1 FROM nodes "
               "WHERE tier='derived' AND type='page' AND node_id LIKE 'page_%'"))
    by_type = _rows(store, "SELECT e.type, COUNT(*) FROM nodes n JOIN entities e "
                           "ON n.node_id = 'page_' || e.entity_id WHERE n.tier='derived' AND n.type='page' "
                           "GROUP BY e.type ORDER BY COUNT(*) DESC")
    out.update({
        "words_median": lengths[len(lengths) // 2],
        "words_longest": lengths[-1],
        "by_type": [(r[0], r[1]) for r in by_type],
    })
    return out


def _stale_claim_entities(store: SqliteStore) -> int:
    """Entities whose claims are out of date with their notes, as `claims_stale_for_entity`
    decides it (the claims stage and lint), in one pass over the notes rather than one query per
    entity: each note counts for the entities the claims stage files it under (`_anchor`,
    `_also_on_subject`: its first resolved name, or its document's subject), and an entity is
    stale when those (note, version) pairs differ from the ones its last claims build consumed.
    An entity with notes and no build recorded is stale; one with no notes is not."""
    from types import SimpleNamespace
    from ..claims.stage import _also_on_subject, _anchor
    from ..core import EntityRef

    subjects = store.document_subjects()
    conn = store._conn
    notes = {nid: (str(v), doc) for nid, v, doc in conn.execute(
        "SELECT node_id, version, json_extract(source_provenance, '$.doc_id') FROM nodes "
        "WHERE tier = 'primary'")}
    current: dict[str, set] = defaultdict(set)

    def file_note(nid: str, refs: list) -> None:
        v, doc = notes[nid]
        note = SimpleNamespace(entity_refs=refs, source_provenance=SimpleNamespace(doc_id=doc))
        a = _anchor(note, subjects)
        for e in {a.entity_id if a is not None else None, _also_on_subject(note, subjects)} - {None}:
            current[e].add((nid, v))

    seen: set[str] = set()
    last, refs = None, []
    for nid, surface, etype, role, eid, res in conn.execute(
            "SELECT r.node_id, r.surface, r.entity_type, r.role, e.entity_id, e.resolution "
            "FROM node_refs r LEFT JOIN node_entity_refs e ON e.node_id = r.node_id "
            "AND e.ref_index = r.ref_index ORDER BY r.node_id, r.ref_index"):
        if nid not in notes:
            continue
        if nid != last:
            if last is not None:
                file_note(last, refs)
                seen.add(last)
            last, refs = nid, []
        refs.append(EntityRef.model_construct(surface=surface, entity_type=etype, role=role,
                                              entity_id=eid, resolution=res))
    if last is not None:
        file_note(last, refs)
        seen.add(last)
    for nid in notes.keys() - seen:          # a note that names nothing: its document's subject
        file_note(nid, [])
    recorded: dict[str, set] = {}
    for e, raw in conn.execute("SELECT entity_id, input_json FROM claims_input"):
        recorded[e] = {(i, str(v)) for i, v in json.loads(raw)}
    return sum(1 for e, cur in current.items() if cur != recorded.get(e, set()))


def upkeep(store: SqliteStore, n_claims: int) -> dict:
    broken = _one(store, "SELECT COUNT(*) FROM edges e WHERE "
                         "NOT EXISTS (SELECT 1 FROM nodes n WHERE n.node_id=e.src) OR "
                         "NOT EXISTS (SELECT 1 FROM nodes n WHERE n.node_id=e.dst)")
    outdated = _one(store, "SELECT COUNT(DISTINCT e.src) FROM edges e JOIN nodes n ON n.node_id=e.dst "
                           "WHERE e.type='derived_from' AND e.consumed_version IS NOT NULL "
                           "AND e.consumed_version != n.version")
    vectors = _rows(store, "SELECT v.model, COUNT(*) FROM node_vectors v JOIN nodes n "
                           "ON n.node_id=v.node_id AND n.version=v.node_version GROUP BY v.model")
    stale_claims = _stale_claim_entities(store) if n_claims else None
    return {
        "nodes": _one(store, "SELECT COUNT(*) FROM nodes"),
        "broken_links": broken,
        "outdated": outdated,
        "vectors": [(r[0], r[1]) for r in vectors],
        "stale_claim_entities": stale_claims,
        "lint_ran": _one(store, "SELECT COUNT(*) FROM runs WHERE command='lint' "
                                "AND ended_at IS NOT NULL") > 0,
    }


def _share(k: int, total: int) -> str:
    """`k` of `total` as a percentage a reader can weigh: one decimal under 10%, none above."""
    if not total:
        return "0%"
    p = 100 * k / total
    return "under 0.1%" if 0 < p < 0.1 else f"{p:.1f}%" if p < 10 else f"{p:.0f}%"


def _counted(k: int, one: str, many: str) -> str:
    return f"{k:,} {one if k == 1 else many}"


def _retried(store: SqliteStore, stage: str) -> int:
    return sum(_failed_by_reason(store, stage).values())


def _failed_by_reason(store: SqliteStore, stage: str) -> dict[str, int]:
    """The stage's failed units that a later run retries, by journal reason, most first."""
    marks = ",".join("?" * len(RETRIED))
    rows = _rows(store, f"SELECT reason, COUNT(DISTINCT doc_id) FROM journal WHERE stage=? AND "
                        f"status='quarantined' AND reason IN ({marks}) GROUP BY reason "
                        f"ORDER BY 2 DESC, 1", (stage, *RETRIED))
    return {reason: n for reason, n in rows}


def failure_note(by_reason: dict[str, int], stage: str, units: int, items: str) -> str | None:
    """One sentence: how many units failed, and of what kinds; None if none. Where each is
    listed is said once per card, after it (`failed_where`)."""
    failed = sum(by_reason.values())
    if not failed:
        return None
    of = f" of {units:,}" if units else ""
    if failed == 1 and not units:
        items = _SINGULAR.get(items, items)
    share = f" ({_share(failed, units)})" if units else ""
    return f"{failed:,}{of} {items}{share} failed: {_kinds(by_reason.items())}."


def _unjudged_pairs_note(store: SqliteStore) -> str | None:
    """Document pairs the model could not compare for lineage (journal stage `lineage`)."""
    by = _rows(store, "SELECT reason, COUNT(*) FROM journal WHERE stage='lineage' AND "
                      "status='quarantined' GROUP BY reason ORDER BY 2 DESC, 1")
    n = sum(k for _, k in by)
    if not n:
        return None
    return f"{_counted(n, 'document pair was', 'document pairs were')} not compared: {_kinds(by)}."


def _log_file(store: SqliteStore, stage: str) -> str | None:
    """The log file of the stage's latest pass, when it was run with one (`runs.log_file`)."""
    if "log_file" not in {r[1] for r in _rows(store, "PRAGMA table_info(runs)")}:
        return None
    rows = _rows(store, "SELECT log_file FROM runs WHERE command=? AND log_file IS NOT NULL "
                        "ORDER BY started_at DESC LIMIT 1", (stage,))
    return rows[0][0] if rows else None


def attention(store: SqliteStore, d: dict) -> None:
    """Set each stage's `attention`: one line saying what needs doing, or None. A stage needs
    attention when something waits for a person, when it failed on at least ATTENTION_SHARE of its
    items (a later run retries them), or, after a lint pass, when items are out of date or broken.
    Read from the store as it is now, so the mark clears once the work is done."""
    marks = ",".join("?" * len(REVIEWABLE))
    review = _one(store, f"SELECT COUNT(DISTINCT doc_id) FROM journal WHERE stage='gigo' AND "
                         f"status='quarantined' AND reason IN ({marks})", REVIEWABLE)
    rebinds = (_one(store, "SELECT COUNT(*) FROM source_rebinds WHERE status='pending'")
               if "source_rebinds" in _tables(store) else 0)
    asks = []
    if review:
        total = d["documents"]["total"]
        asks.append(f"{review:,} of {total:,} documents ({_share(review, total)}) "
                    + ("waits" if review == 1 else "wait") + f" for a text-quality ruling; see [Decode: Manual steps]({DOCS}decode.md#manual-steps)")
    if rebinds:
        asks.append(f"{rebinds:,} moved " + ("file waits" if rebinds == 1 else "files wait")
                    + f" for a ruling; see [Rebind: Manual steps]({DOCS}rebind.md#manual-steps)")
    d["documents"]["attention"] = "; ".join(asks) + "." if asks else None

    def failures(key: str, stage: str, units: int, items: str) -> None:
        by = _failed_by_reason(store, stage)
        if stage == "harmonize" and not by and d["duplicates"]["failed"]:
            by = {"llm_error": d["duplicates"]["failed"]}
        failed = sum(by.values())
        note = failure_note(by, stage, units, items)
        if stage == "claims":            # lineage is decided inside the claims stage
            pairs = _unjudged_pairs_note(store)
            note = " ".join(x for x in (note, pairs) if x) or None
        d[key]["failed_note"] = note   # shown in the stage's card whenever anything failed
        d[key]["failed_where"] = ({"store": str(getattr(store, "path", "") or "store.sqlite"),
                                   "log": _log_file(store, stage)} if note else None)
        d[key]["attention"] = note if units and failed / units >= ATTENTION_SHARE else None
        d[key]["failed_count"] = failed
        d[key]["failed_share"] = failed / units if units else (1.0 if failed else 0.0)

    failures("notes", "ingest", d["documents"]["total"], "documents")
    failures("entities", "resolve", d["entities"]["mentions"], "mentions")
    failures("duplicates", "harmonize", d["duplicates"]["groups"], "groups")
    failures("claims", "claims", d["claims"]["entities_subject"], "entities")
    failures("pages", "generate", d["claims"]["entities_subject"], "entities")
    up = d["upkeep"]
    left = up["broken_links"] + up["outdated"] + (up["stale_claim_entities"] or 0)
    up["attention"] = (f"{left:,} of {up['nodes']:,} items ({_share(left, up['nodes'])}) "
                       + ("is" if left == 1 else "are") + " out of date or broken; see "
                       f"[Lint]({DOCS}lint.md)." if up["lint_ran"] and left else None)
    dup = d["duplicates"]
    if dup["waiting"]:
        g = dup["groups_waiting"]
        dup["waiting_note"] = (f"{_counted(dup['waiting'], 'proposed merge waits', 'proposed merges wait')}"
                               f" for a person ({_share(g, dup['groups'])} of the groups checked); see "
                               "[Harmonize: Manual steps]"
                               f"({DOCS}harmonize.md#manual-steps).")


def gather(store: SqliteStore, profile: DomainProfile | None, *, prices: dict | None = None,
           price_basis: str | None = None, profile_dir: Path | None = None,
           profile_error: str | None = None, profile_from_stamp: bool = True) -> dict:
    """Everything the report shows, as plain data (no HTML), so tests can read it directly. Logs a
    line as it starts each tab, so a long report says where it stands."""
    _log.info("report: reading the Build tab")
    ov = overview(store)
    cl = claims(store)
    d = {
        "overview": ov,
        "documents": documents(store),
        "setup": setup(store, profile),
        "notes": notes(store),
        "entities": entities(store, profile),
        "duplicates": duplicates(store),
        "claims": cl,
        "pages": pages(store, cl["entities_subject"]),
        "upkeep": upkeep(store, cl["claims"]),
        "accounting": accounting(store, prices, price_basis),
    }
    ov["merged"] = d["duplicates"]["merged"]
    _log.info("report: reading the Contents tab")
    d["contents"] = contents(store, profile)
    d["subjects"] = subjects(store)
    d["profile_view"] = profile_view(store, profile, profile_dir=profile_dir, load_error=profile_error,
                                     from_stamp=profile_from_stamp, notes_data=d["notes"],
                                     entities_data=d["entities"])
    attention(store, d)
    return d


# ---------------------------------------------------------------- the Profile tab

def _first_sentence(text: str | None, limit: int = 220) -> str:
    """A genre's one-line description: the first sentence of its extraction prompt."""
    t = " ".join((text or "").split())
    m = re.match(r"(.+?[.!?])(\s|$)", t)
    s = m.group(1) if m else t
    return s if len(s) <= limit else s[:limit].rsplit(" ", 1)[0] + "…"


def _manifest(profile_dir: Path | None, profile: DomainProfile | None) -> dict | None:
    """The profile stage's manifest beside the profile file, when there is one."""
    if profile_dir is None or profile is None:
        return None
    path = Path(profile_dir) / f"{profile.name}@{profile.version}.manifest.json"
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {"status": m.get("status"), "ladder": m.get("status_ladder") or [],
            "created": m.get("created"), "set_by": m.get("provenance_counts") or {}}


def _unbound(profile_dir: Path | None, profile: DomainProfile | None) -> list[str]:
    """Profiles the profile stage wrote beside the store that are newer than the one in use."""
    if profile_dir is None or not Path(profile_dir).is_dir():
        return []
    files = [p for p in Path(profile_dir).glob("*@*.json")
             if not p.name.endswith((".evidence.json", ".manifest.json"))]
    if not files:
        return []

    def made(p: Path) -> str:
        # When the profile stage wrote it, from its manifest; a copy keeps that, not the file time.
        try:
            return json.loads(p.with_name(p.name[:-5] + ".manifest.json").read_text(encoding="utf-8"))["created"]
        except (OSError, ValueError, KeyError):
            return ""
    newest = max(files, key=made)
    if not made(newest):
        return []
    in_use = f"{profile.name}@{profile.version}.json" if profile else None
    return [newest.name] if newest.name != in_use else []


def profile_view(store: SqliteStore, profile: DomainProfile | None, *, profile_dir: Path | None = None,
                 load_error: str | None = None, from_stamp: bool = True, notes_data: dict | None = None,
                 entities_data: dict | None = None) -> dict:
    """What the Profile tab shows: the profile in use, how the build used each of its fields, and
    how it relates to the passes that ran."""
    stamps = (_rows(store, "SELECT name, version, content_digest, bound_from, stamped_at, run_label "
                           "FROM profile_stamps ORDER BY stamped_at") if "profile_stamps" in _tables(store) else [])
    latest = dict(stamps[-1]) if stamps else None
    groups: dict = {}
    for s in stamps:
        g = groups.setdefault((s["name"], s["version"]), {"name": s["name"], "version": s["version"],
                                                          "passes": 0, "first": s["stamped_at"]})
        g["passes"] += 1
        g["last"] = s["stamped_at"]
    if latest:      # since when the profile in use has been used: its first pass
        latest["since"] = groups[(latest["name"], latest["version"])]["first"]
    out: dict = {"latest": latest, "by_profile": list(groups.values()) if len(groups) > 1 else [],
                 "load_error": load_error, "profile": None, "differs": None,
                 "unbound": _unbound(profile_dir, profile)}
    if latest and profile is not None and (profile.name, profile.version) != (latest["name"], latest["version"]):
        out["differs"] = {"shown": f"{profile.name}@{profile.version}",
                          "stamped": f"{latest['name']}@{latest['version']}"}
    if profile is None:
        return out
    n = notes_data or {}
    e = entities_data or {}
    by_genre = dict(n.get("kinds") or [])
    by_type = dict(n.get("topics") or [])
    ent = {t["type"]: t for t in e.get("by_type", [])}
    genre_names = [g.name for g in profile.genres]
    genres = [{"name": g.name, "about": _first_sentence(g.extract_prompt), "authority": g.authority.value,
               "formats": [f.value if hasattr(f, "value") else str(f) for f in g.formats],
               "filename_tokens": list(g.filename_tokens), "cues": list(g.cues),
               "read_as": ("records" if g.structured else "table rows" if g.tabular else "prose")
                          + (", with page images" if g.vision else ""),
               "documents": by_genre.get(g.name, 0), "prompt": g.extract_prompt or ""}
              for g in profile.genres]
    others = {k: v for k, v in by_genre.items() if k not in genre_names}
    alias = {r.entity_type for r in profile.resolvers if r.is_alias}
    lists = {r.entity_type: r.vocabulary for r in profile.resolvers if not r.is_alias}
    etypes = [{"type": t, "list": lists.get(t), "entities": ent.get(t, {}).get("entities", 0),
               "found_share": (ent[t]["matched_mentions"] / ent[t]["mentions"])
               if t in lists and t in ent and ent[t].get("mentions") else None}
              for t in profile.entity_types]
    extra_types = sorted(t for t in ent if t not in profile.entity_types)
    ntypes = [{"type": t, "notes": by_type.get(t, 0)} for t in profile.note_types]
    by_genre_label = sum(v for k, v in by_type.items() if k not in profile.note_types
                         and (k in genre_names or k == "other"))
    other_labels = {k: v for k, v in by_type.items() if k not in profile.note_types
                    and k not in genre_names and k != "other"}
    dr = profile.date_rules
    roles: Counter = Counter()
    for (vt,) in _rows(store, "SELECT valid_time FROM sources"):
        try:
            v = json.loads(vt) if vt else None
        except (ValueError, TypeError):
            v = None
        roles[(v or {}).get("source") or "no date"] += 1
    optional = {}
    if profile.source_metadata_fields:
        optional["Metadata copied from one-record tables"] = ", ".join(
            f"{f} ← {c}" for f, c in profile.source_metadata_fields)
    if profile.exclusive_entity_types:
        optional["Entity types one name is only one of"] = "; ".join(
            " / ".join(g) for g in profile.exclusive_entity_types)
    if profile.timeline_row_notes:
        optional["Gantt bars as notes"] = "on"
    if getattr(dr, "event_roles", None):
        optional["Dates that mark separate events"] = ", ".join(dr.event_roles)
    out["profile"] = {
        "name": profile.name, "version": profile.version, "from_stamp": from_stamp,
        "manifest": _manifest(profile_dir, profile),
        "genres": genres, "genres_other": others,
        "entity_types": etypes, "entity_types_extra": extra_types, "alias_types": sorted(alias),
        "note_types": ntypes, "notes_by_genre_label": by_genre_label, "notes_other_labels": other_labels,
        "dates": {"role_priority": [getattr(r, "value", r) for r in getattr(dr, "role_priority", ()) or ()],
                  "scan_chars": getattr(dr, "content_scan_chars", None),
                  "patterns": [(where, p) for where, ps in (("file name", getattr(dr, "filename_patterns", [])),
                                                            ("folder path", getattr(dr, "path_patterns", [])),
                                                            ("text", getattr(dr, "content_patterns", [])))
                               for p in ps],
                  "found_by": roles.most_common()},
        "guards": [tuple(p) for p in profile.guard_token_pairs],
        "generic_prompt": profile.extract_prompt_generic or "",
        "optional": optional,
        "raw": json.dumps(profile.model_dump(mode="json"), indent=1, ensure_ascii=False),
    }
    return out


# ---------------------------------------------------------------- the Contents tab

def _doc_genres(store: SqliteStore) -> dict[str, str]:
    """doc_id -> its genre: `sources.genre` where the store has it, else the classify journal row."""
    out: dict[str, str] = {}
    if any(r[1] == "genre" for r in _rows(store, "PRAGMA table_info(sources)")):
        out = {d: g for d, g in _rows(store, "SELECT doc_id, genre FROM sources WHERE genre IS NOT NULL")}
    for d, g in _rows(store, "SELECT doc_id, reason FROM journal WHERE stage='classify' AND status='ok' "
                             "AND reason IS NOT NULL"):
        out.setdefault(d, g)
    return out


#: The row of notes the model gave none of the profile's note types (they carry their genre's name).
BY_GENRE_ROW = "no note type (labelled by genre)"
#: Genre layers a row or column of the Contents grid shows (None: every genre), and the share below
#: which a genre gets no layer of its own (it is still listed on hover).
GENRE_LAYERS = None
GENRE_LAYER_MIN = 0.10


def contents(store: SqliteStore, profile: DomainProfile | None) -> dict:
    """What the knowledge base holds, by entity type and note type: for each pair, the entities of
    that type that at least one note of that type names, the notes and documents behind them, and
    the genres those notes come from. Rule-based (SQL over the stored notes), no model call. Notes
    of no declared note type form one row (`BY_GENRE_ROW`)."""
    declared_nt = list(profile.note_types) if profile else []
    s_ = store._conn
    s_.execute("CREATE TEMP TABLE IF NOT EXISTS _declared_nt (t TEXT PRIMARY KEY)")
    s_.execute("DELETE FROM _declared_nt")
    s_.executemany("INSERT OR IGNORE INTO _declared_nt VALUES (?)", [(t,) for t in declared_nt])
    row_of = ("CASE WHEN n.type IN (SELECT t FROM _declared_nt) THEN n.type ELSE ? END"
              if declared_nt else "n.type")
    args = (BY_GENRE_ROW,) if declared_nt else ()
    cells: dict[tuple[str, str], dict] = {}
    for nt, et, ents, notes_n, docs in _rows(store, f"""
            SELECT {row_of} AS rt, e.type, COUNT(DISTINCT r.entity_id), COUNT(DISTINCT n.node_id),
                   COUNT(DISTINCT n.doc_id)
            FROM node_entity_refs r JOIN nodes n ON n.node_id = r.node_id AND n.tier = 'primary'
            JOIN entities e ON e.entity_id = r.entity_id GROUP BY rt, e.type""", args):
        cells[(nt, et)] = {"entities": ents, "notes": notes_n, "documents": docs, "genres": Counter()}
    genre_of = _doc_genres(store)
    row_genres: dict[str, Counter] = defaultdict(Counter)
    col_genres: dict[str, Counter] = defaultdict(Counter)
    if genre_of:
        for nt, et, doc, k in _rows(store, f"""
                SELECT {row_of} AS rt, e.type, n.doc_id, COUNT(DISTINCT n.node_id)
                FROM node_entity_refs r JOIN nodes n ON n.node_id = r.node_id AND n.tier = 'primary'
                JOIN entities e ON e.entity_id = r.entity_id GROUP BY rt, e.type, n.doc_id""", args):
            g = genre_of.get(doc)
            if g is None:
                continue
            if (nt, et) in cells:
                cells[(nt, et)]["genres"][g] += k
            row_genres[nt][g] += k
            col_genres[et][g] += k
    totals = dict(_rows(store, "SELECT type, COUNT(*) FROM entities GROUP BY type"))
    seen_nt = {nt for nt, _ in cells}
    rows = declared_nt + sorted(seen_nt - set(declared_nt) - {BY_GENRE_ROW})
    if BY_GENRE_ROW in seen_nt or declared_nt:
        rows.append(BY_GENRE_ROW)
    declared_et = list(profile.entity_types) if profile else []
    cols = declared_et + sorted({et for _, et in cells} - set(declared_et))
    row_total = {nt: sum(c["notes"] for (r, _), c in cells.items() if r == nt) for nt in rows}
    col_total = {et: sum(c["entities"] for (_, e), c in cells.items() if e == et) for et in cols}
    rows.sort(key=lambda t: (t == BY_GENRE_ROW, -row_total.get(t, 0), t))
    cols.sort(key=lambda t: (-col_total.get(t, 0), t))

    def layers(counter: Counter) -> list[tuple[str, float]]:
        total = sum(counter.values())
        return [(g, k / total) for g, k in counter.most_common(GENRE_LAYERS) if total and k / total >= GENRE_LAYER_MIN]
    pairs = sorted(((nt, et, c) for (nt, et), c in cells.items()),
                   key=lambda x: (-x[2]["entities"], -x[2]["notes"]))[:20]
    return {"rows": rows, "cols": cols, "cells": cells, "entity_totals": totals,
            "row_layers": {nt: layers(row_genres.get(nt, Counter())) for nt in rows},
            "col_layers": {et: layers(col_genres.get(et, Counter())) for et in cols},
            "row_genres": row_genres, "col_genres": col_genres,
            "has_genres": bool(genre_of), "top_pairs": pairs,
            "genre_documents": dict(Counter(genre_of.values()))}


#: The "What it is about" card: the most-named entities, and how their files spread over genres.
TOP_NAMES = 5
NAME_MIN_FILES = 5           # a name shows only when at least this many distinct files carry it
BOARD = 200                  # entities on the leaderboard and the scatter: the most-named
SPECIFIC_MIN_FILES = 5       # files with a genre an entity needs for its specificity
LIFT_MIN_FILES = 5           # a genre counts for an entity's profile from this many of its files
LIFT_SHOWN = 4               # genres an entity's row lists on hover, most over-represented first


def subjects(store: SqliteStore) -> dict:
    """What the knowledge base is about, from its notes: the names the most distinct files carry
    (copies of one file counted once, `Source.work_id`), with how their files spread over genres
    (specificity) and which genres are over-represented among them (lift = the genre's share of the
    entity's files / its share of all files). Aggregates only: counts of files and notes, never a
    note or a file name. Rule-based, no model call."""
    has_work = any(r[1] == "work_id" for r in _rows(store, "PRAGMA table_info(sources)"))
    file_of = "COALESCE(s.work_id, s.doc_id)" if has_work else "s.doc_id"
    rows = _rows(store, f"""
        SELECT r.entity_id, e.type, e.canonical_name, COUNT(DISTINCT {file_of}), COUNT(*)
        FROM node_entity_refs r JOIN nodes n ON n.node_id = r.node_id AND n.tier = 'primary'
        JOIN sources s ON s.doc_id = n.doc_id JOIN entities e ON e.entity_id = r.entity_id
        GROUP BY r.entity_id""")
    by_type: dict[str, list] = defaultdict(list)
    for eid, et, name, files, notes in rows:
        if files >= NAME_MIN_FILES:
            by_type[et].append((files, notes, name, eid))
    top = {et: sorted(v, reverse=True)[:TOP_NAMES] for et, v in by_type.items()}
    order = sorted(top, key=lambda et: -top[et][0][0])
    genre_of = _doc_genres(store)
    files_genre: dict[str, str] = {}
    for doc, w in _rows(store, f"SELECT s.doc_id, {file_of} FROM sources s"):
        g = genre_of.get(doc)
        if g and w not in files_genre:
            files_genre[w] = g
    # The leaderboard and the scatter: the most-named entities, with how their files spread over
    # genres. Specificity = 1 - the entropy of that spread / the entropy of an even spread over every
    # genre: 0 = everywhere alike, 1 = one genre only.
    board = sorted(((f, n, name, eid, et) for et, v in by_type.items() for f, n, name, eid in v),
                   reverse=True)[:BOARD]
    board_rows = []
    if board and files_genre:
        import math
        marks = ",".join("?" * len(board))
        per_ent: dict[str, Counter] = defaultdict(Counter)
        for eid, w in _rows(store, f"""
                SELECT DISTINCT r.entity_id, {file_of} FROM node_entity_refs r
                JOIN nodes n ON n.node_id = r.node_id AND n.tier = 'primary'
                JOIN sources s ON s.doc_id = n.doc_id WHERE r.entity_id IN ({marks})""",
                [b[3] for b in board]):
            g = files_genre.get(w)
            if g:
                per_ent[eid][g] += 1
        n_genres = max(2, len(set(files_genre.values())))
        base = Counter(files_genre.values())
        total = sum(base.values())
        for f, k, name, eid, et in board:
            c = per_ent.get(eid, Counter())
            t = sum(c.values())
            spec = None
            if t >= SPECIFIC_MIN_FILES:
                h = -sum((x / t) * math.log(x / t) for x in c.values())
                spec = round(1 - h / math.log(n_genres), 3)
            g, gk = c.most_common(1)[0] if c else (None, 0)
            # Its genre profile: the genres over-represented among its files against all files.
            over = sorted(((x / t) / (base[gg] / total), gg, x) for gg, x in c.items()
                          if t and x >= LIFT_MIN_FILES and base[gg]) if t else []
            lifts = [(gg, round(lv, 1), x) for lv, gg, x in reversed(over) if lv > 1][:LIFT_SHOWN]
            board_rows.append({"name": name, "type": et, "files": f, "notes": k, "genres": len(c),
                               "specificity": spec, "top_genre": g,
                               "top_share": round(gk / t, 3) if t else None, "lifts": lifts})
    return {"board": board_rows,
            "names": [(et, top[et]) for et in order],
            "copies_counted_once": has_work}
