"""Verification of Stage 1's shortlist, the two no-prompt measurements, and the five checks.

Every value here was proposed by an LLM, so each leaf gets the test its kind of claim admits:

  cues, filename tokens   incidence in the group vs incidence in the complement, BH-FDR
                          controlled, plus the leak scan (`stats.py`, `audit/cues.py`), so a
                          proposed cue and a hand-authored cue are directly comparable
  date patterns           execution: compile the regex, run it, check the matches resolve to
                          real calendar dates
  entity types            instance productivity on held-out documents (see below)
  note types              collision against entity types, plus cross-round agreement
  guard pairs             both tokens attested, and neither is a case the engine already
                          handles universally
  genre names             cross-round agreement plus P3's own coherence flag

Entity types are checked by instances, not by the label: a type is a label for a class, and
text contains its instances, not the label. Instances are counted on documents that were never
sampled, so the test is held out.

Each leaf carries an explicit outcome: `measured_empty` (looked, found nothing) and
`not_attempted` (never looked) are different claims, and Stage 4 reports them separately.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections import Counter, defaultdict
from typing import Callable, Mapping, Sequence

from ..audit.cues import REJECT_LEAK_RATE, CueHitTable, classifier_window, score_term
from ..contract import DocRecord
from ..corpus import CorpusView
from ..knobs import KNOBS, Knobs
from ..accept import acceptance
from ..stats import bh_fdr, chao2, entropy_bits, fisher_greater, log_odds_effect, nmi, ari
from . import prompts as PR
from .leaves import BY_ID

KNOBS.add(
    "adapt.date_precision", unit="fraction of a pattern's matches that are real dates",
    default=0.8, kind="prereg", tuned_on="none",
    failure_low="a pattern that matches four-digit ids as often as years is admitted, and "
                "every document it touches gets a wrong valid-time",
    failure_high="a correct pattern is rejected because a minority of its matches fall in "
                 "text it was never meant for, e.g. a page footer",
    help="A date pattern is accepted only if at least this fraction of its matches resolve "
         "to a real calendar date. Verification here is execution, not judgement.",
)
KNOBS.add(
    "adapt.min_instances", unit="attested instances per entity type", default=2, kind="prereg",
    tuned_on="none",
    failure_low="a type supported by one quoted string is admitted, and one string is as "
                "consistent with a transcription as with a class",
    failure_high="genuinely narrow classes that happen to have few members in this corpus "
                 "are rejected for being narrow rather than for being wrong",
    help="How many of a proposed type's claimed instances must be found verbatim in the "
         "corpus. This is the test v1 could not perform; see the module docstring.",
)
KNOBS.add(
    "adapt.format_share", unit="fraction of a genre's documents in one format", default=0.1,
    kind="prereg", tuned_on="none",
    failure_low="every format a genre ever appeared in is declared, including one-off "
                "conversions, so the format prior stops discriminating",
    failure_high="a genre that genuinely arrives in several formats gets only its commonest "
                 "one declared, and the rest lose the format signal entirely",
    help="Minimum share of a genre's documents in a format for M1 to declare it.",
)
KNOBS.add(
    "adapt.scan_percentile", unit="percentile of first-date byte offset", default=95,
    kind="prereg", tuned_on="none",
    failure_low="the scan window stops before the date in the tail of the distribution, so "
                "those documents silently get no content date at all",
    failure_high="the window covers most of each document, which costs scan time on every "
                 "document in every run for a handful of late-dated outliers",
    help="M2 sets `content_scan_chars` to this percentile of where the first date actually "
         "appears, rounded up — measured, rather than the engine's 4000 default assumed.",
)


# ---------------------------------------------------------------- date pattern verification

_ALLOWED_GROUPS = {"year", "month", "day"}
_MONTHS = {m.lower(): i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}

#: Fallback for M2 only, when no content pattern was accepted. Disclosed in the artefact:
#: a measurement made with our regex rather than the corpus's own is weaker evidence.
_GENERIC_DATE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}|"
    r"\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{4})\b",
    re.IGNORECASE)


def _resolves_to_date(match: re.Match) -> bool:
    """Does one match name a real calendar date? The verifier for P6/P7/P8."""
    try:
        gd = match.groupdict()
    except Exception:                                            # noqa: BLE001
        return False
    year = gd.get("year")
    if not year:
        return False
    try:
        y = int(year)
    except (TypeError, ValueError):
        return False
    if not 1900 <= y <= 2100:  # = temporal.generators YEAR_MIN/YEAR_MAX (adapt imports via ports only)
        return False
    raw_month = (gd.get("month") or "1").strip()
    m = _MONTHS.get(raw_month[:3].lower()) if not raw_month.isdigit() else int(raw_month)
    if not m or not 1 <= m <= 12:
        return False
    raw_day = (gd.get("day") or "1").strip()
    if not raw_day.isdigit():
        return False
    try:
        _dt.date(y, m, int(raw_day))
    except ValueError:
        return False
    return True


def _iso_date(raw) -> tuple[str | None, str | None]:
    """Normalise a proposed venue bound, or say precisely why it is unusable.

    Returns `(iso, why)`. An ABSENT value is `(None, None)` and not an error here: `end`
    absent is a legal open interval, so the caller decides whether absence is fatal for
    the field it is checking. A present-but-unparseable value is always an error, because
    `VenueEntry` is typed `date`; rejecting it here avoids a Stage 4 refusal.
    """
    if raw in (None, ""):
        return None, None
    try:
        return _dt.date.fromisoformat(str(raw).strip()).isoformat(), None
    except ValueError:
        return None, f"{raw!r} is not an ISO date (YYYY-MM-DD)"


def offending_enum_fields(leaf_id: str, item: Mapping, *, vocab=None) -> list[str]:
    """Which of this item's engine-typed fields hold a value the engine does not have.

    Which fields are enum-typed comes from the proposing prompt (`PromptSpec.enum_fields`);
    which values are legal comes from `ekg/core/enums.py`.

    Stage 3's `enum_or_drop` decides what a value coerces to once an item is in the profile;
    this decides whether the item may be reported `accepted` at all, so Stage 2 never sees an
    accepted item whose field Stage 3 would drop.

    An empty list means nothing to report, including for a leaf whose prompt declares no
    `enum_fields` and for an omitted field (the engine has defaults, e.g. `DatePattern.role`).
    """
    spec = next((p for p in PR.PROMPTS.values() if p.leaf == leaf_id), None)
    if spec is None or not spec.enum_fields:
        return []
    if vocab is None:
        from ..ports.profile import engine_vocabularies
        vocab = engine_vocabularies()
    bad = []
    for item_field, kind in spec.enum_fields:
        raw = item.get(item_field)
        if raw in (None, ""):
            continue
        if str(raw).strip().lower() not in {str(v).lower() for v in vocab[kind]}:
            bad.append(item_field)
    return bad


#: Month names in every form a date regex writes them, for `role_anchor` to subtract: every
#: date has a month, so a month name carries no role.
#: Matched exactly, not by prefix: `approved` starts with `apr` and `decision` with `dec`.
_MONTH_WORDS = frozenset(
    list(_MONTHS) + ["january", "february", "march", "april", "june", "july", "august",
                     "september", "sept", "october", "november", "december"])

#: Regex constructs whose alphabetic content is not required literal text.
_RE_GROUPNAME = re.compile(r"\(\?P[<=]\w+>?")     # (?P<year>  and  (?P=year)
_RE_ESCAPE = re.compile(r"\\[A-Za-z]")            # \d \s \b \w — a class, not a letter
_RE_CHARCLASS = re.compile(r"\[\^?\]?[^\]]*\]")   # [A-Z][a-z]{2} — a choice, not a requirement
_RE_INLINE_FLAG = re.compile(r"\(\?[aiLmsux]+\)")
_RE_WORD = re.compile(r"[A-Za-z]{2,}")


def role_anchor(regex: str) -> dict:
    """Does this pattern require literal words that could say which date it matched?

    A bare date format (`\\d{4}-\\d{2}-\\d{2}`) is identical for every role a date can play,
    so a role claimed by such a pattern is unsupported. A pattern may claim a role when its
    regex requires literal alphabetic text outside its date groups, month names excluded. The
    anchor tokens are whatever the pattern demands, and they are reported.

    Not an acceptance test. An unanchored pattern still finds real dates, so Stage 1 accepts it
    and Stage 3 drops the unsupported `role`, leaving the engine's `unknown` default. A role
    absent from `role_priority` cannot win valid time (`profile.py`), so dropping it is safe.
    """
    stripped = _RE_GROUPNAME.sub(" ", regex or "")
    for pat in (_RE_INLINE_FLAG, _RE_ESCAPE, _RE_CHARCLASS):
        stripped = pat.sub(" ", stripped)
    words = [w.lower() for w in _RE_WORD.findall(stripped)]
    anchors = [w for w in words if w not in _MONTH_WORDS]
    return {
        "anchored": bool(anchors),
        "anchor_tokens": sorted(set(anchors)),
        "months_only": bool(words) and not anchors,
        "why": ("requires the literal text " + ", ".join(f"`{a}`" for a in sorted(set(anchors)))
                if anchors else
                "the only literal words it requires are month names, which every date has, so "
                "nothing in a match says WHICH date this is" if words else
                "requires no literal text at all — it is a bare date format, and every role a "
                "date can play is written in the same format"),
    }


def surface_entailed_roles(leaf_id: str, roles: Sequence[str]) -> list[str]:
    """Roles the engine names after a surface, for which that surface is itself the anchor.

    The exception to `role_anchor`: `DateRole.PATH_YEAR` is "a coarse year from a curated
    path/folder", so a path pattern claiming it needs no literal words.

    Derived from the engine's member names and the leaf's surface word
    (`date_rules.path_patterns` -> `path` -> every role whose value contains `path`), so a new
    role named after a surface gains the exemption with no edit here.
    """
    surface = leaf_id.rsplit(".", 1)[-1]
    for suffix in ("_patterns", "_pattern"):
        if surface.endswith(suffix):
            surface = surface[: -len(suffix)]
    if not surface:
        return []
    return sorted(str(r) for r in roles if surface in str(r).lower())


def verify_date_pattern(regex: str, surfaces: Sequence[str], *, min_precision: float,
                        min_support: int) -> dict:
    """Compile, run, and judge one proposed pattern. No model involved."""
    out: dict = {"regex": regex, "compiled": False, "n_matches": 0, "n_valid": 0,
                 "n_surfaces_hit": 0, "precision": 0.0, "examples": [], "verdict": "reject",
                 "reason": ""}
    try:
        pat = re.compile(regex, re.IGNORECASE)
    except re.error as exc:
        out["reason"] = f"will not compile: {exc}"
        return out
    out["compiled"] = True
    names = set(pat.groupindex)
    if not names:
        out["reason"] = ("no named groups — `DatePattern` needs named groups from "
                         "year/month/day or the engine cannot build a date from the match")
        return out
    if not names <= _ALLOWED_GROUPS:
        out["reason"] = (f"group names {sorted(names - _ALLOWED_GROUPS)} are not among "
                         f"year/month/day, so the engine will not read them")
        return out
    if "year" not in names:
        out["reason"] = "no `year` group — a date without a year cannot be placed on a timeline"
        return out

    valid = matches = hit = 0
    for text in surfaces:
        found = False
        for m in pat.finditer(text or ""):
            matches += 1
            found = True
            if _resolves_to_date(m):
                valid += 1
                if len(out["examples"]) < 5:
                    out["examples"].append(m.group(0)[:60])
        if found:
            hit += 1
    out.update({"n_matches": matches, "n_valid": valid, "n_surfaces_hit": hit,
                "precision": round(valid / matches, 4) if matches else 0.0})
    if valid < min_support:
        out["reason"] = (f"{valid} valid date(s) found, needs {min_support} — the pattern may "
                         f"be right and there is not enough here to tell")
    elif out["precision"] < min_precision:
        out["reason"] = (f"only {out['precision']:.0%} of {matches} matches resolve to a real "
                         f"date (needs {min_precision:.0%}); it is matching something else too")
    else:
        out["verdict"] = "admit"
        out["reason"] = (f"{valid}/{matches} matches resolve to real dates across {hit} "
                         f"surfaces")
    return out


# ---------------------------------------------------------------- cue-like verification

def verify_cue_like(*, terms: Sequence[str], target: str, observations: Sequence[tuple],
                   genre_totals: Mapping[str, int], scan_chars: int, cfg: Knobs,
                   exposure: str = "sampled") -> list[dict]:
    """Own-vs-complement incidence, BH-FDR, leak scan, then `accept.acceptance`.

    `observations` is a sequence of `(DocRecord, text, genre)`. The statistics come from
    `stats.py` and `audit/cues.py` unchanged.

    The governing leak verdict is `verdict_lcb`, which compares the Wilson lower bound and
    exempts genres below `min_leak_support` from rejection. `audit/cues.py` also returns the
    point-estimate `verdict`; both are kept on every row.
    """
    if not terms:
        return []
    table = CueHitTable(terms=tuple(terms), scan_chars=scan_chars)
    for doc, text, genre in observations:
        table.observe(doc, text or "", genre)

    n_all = sum(genre_totals.values())
    n_own = genre_totals.get(target, 0)
    n_other = n_all - n_own

    rows, pvals = [], []
    for term in terms:
        key = term.lower()
        hits = table.hits.get(key, Counter())
        own = hits.get(target, 0)
        other = sum(v for g, v in hits.items() if g != target)
        effect = log_odds_effect(own, max(n_own, 1), other, max(n_other, 1),
                                 prior_strength=cfg.f("stats.prior_strength"))
        p = fisher_greater(own, max(n_own - own, 0), other, max(n_other - other, 0))
        leak = score_term(table, key, target, dict(genre_totals))
        rows.append({"value": term, "target": target, "own_docs": own, "other_docs": other,
                     "own_rate": round(effect.own_rate, 5),
                     "other_rate": round(effect.other_rate, 5),
                     "lift": round(effect.lift, 3), "p": p,
                     "effect": effect.as_dict(),
                     "leak_verdict": leak["verdict"],
                     "worst_leak_rate": round(leak["worst_leak_rate"], 5),
                     "leak_verdict_lcb": leak["verdict_lcb"],
                     "worst_leak_rate_lcb": round(leak["worst_leak_rate_lcb"], 5),
                     # Which of the two leak verdicts decided, stated on the row.
                     "leak_verdict_governing": "leak_verdict_lcb",
                     "leak_rule": dict(leak["rule"]),
                     # Genres whose sample is too small to carry a rate at all.
                     "leak_underpowered_genres": list(leak["underpowered_genres"]),
                     # Where it leaked, per genre. This is the corpus-side evidence that two
                     # proposed genres are one document class; see `genre_collisions`, check 3.
                     "leak_by_genre": {g: {"n": v["n"], "rate": round(v["rate"], 5),
                                           "rate_lcb": round(v["rate_lcb"], 5),
                                           "underpowered": v["underpowered"]}
                                       for g, v in sorted(leak["leaks"].items()) if v["n"]}})
        pvals.append(p)

    qs = bh_fdr(pvals)
    for row, q in zip(rows, qs):
        row["q"] = q
        verdict = acceptance(
            exposure=exposure, target_expected_present=True,
            own_docs=row["own_docs"], own_rate=row["own_rate"], lift=row["lift"], q=q,
            # The interval verdict. See the docstring.
            leak_verdict=row["leak_verdict_lcb"],
            min_support_docs=cfg.i("stats.min_support_docs"), fdr_q=cfg.f("stats.fdr_q"),
            min_lift=cfg.f("accept.min_lift"),
            prediction_lift=cfg.f("accept.prediction_lift"))
        row["verdict"] = verdict.as_dict()
        row["accepted"] = verdict.outcome == "admit"
        row["reviewable"] = verdict.reviewable
    return rows


# ---------------------------------------------------------------- entity type verification

_WORDISH = re.compile(r"[a-z0-9]+")


def verify_entity_types(*, entries: Sequence[dict], windows: Mapping[str, str],
                        sampled: set[str], cfg: Knobs) -> list[dict]:
    """Count instances, including on documents the proposer never saw.

    Two numbers per type:
      `n_attested`      how many claimed instances occur verbatim anywhere in the corpus
      `n_held_out_docs` how many documents contain an instance and were never sampled

    Instances only in sampled documents are in-sample agreement (see `accept.py`); only
    instances in unseen documents confirm the type.
    """
    min_inst = cfg.i("adapt.min_instances")
    out = []
    lowered = {doc_id: (text or "").lower() for doc_id, text in windows.items()}
    for entry in entries:
        instances = [str(x).strip() for x in (entry.get("instances")
                                             or entry.get("extras", {}).get("instances")
                                             or []) if str(x).strip()]
        attested, per_instance, held_out_docs, all_docs = [], {}, set(), set()
        for inst in instances[:20]:
            needle = inst.lower()
            if len(needle) < 3:
                continue
            hits = [doc_id for doc_id, text in lowered.items() if needle in text]
            per_instance[inst] = len(hits)
            if hits:
                attested.append(inst)
                all_docs.update(hits)
                held_out_docs.update(d for d in hits if d not in sampled)
        row = {
            "value": entry["value"], "n_instances_claimed": len(instances),
            # `attested` is kept at the same width the scan uses (20): check 3's instance-set
            # overlap and Stage 2's `shared_instance` signal need the whole list.
            "n_attested": len(attested), "attested": attested[:20],
            "per_instance_docs": per_instance,
            "n_docs": len(all_docs), "n_held_out_docs": len(held_out_docs),
            "stability": entry.get("stability", 0.0),
        }
        if not instances:
            row.update(accepted=False, reviewable=False, reason=(
                "no instances proposed, so there is nothing to count — this is the exact "
                "shape of v1's failure and it is now visible instead of scoring 0.000"))
        elif len(attested) < min_inst:
            row.update(accepted=False, reviewable=True, reason=(
                f"only {len(attested)} of {len(instances)} claimed instances occur in the "
                f"corpus (needs {min_inst}); the class may be real and these quotes are not"))
        elif not held_out_docs:
            row.update(accepted=False, reviewable=True, reason=(
                "instances appear only in documents that were sampled, so this is in-sample "
                "agreement and not a confirmed prediction"))
        else:
            row.update(accepted=True, reviewable=True, reason=(
                f"{len(attested)} instances attested across {len(all_docs)} documents, "
                f"{len(held_out_docs)} of them never sampled — a held-out confirmation"))
        out.append(row)
    return out


# ---------------------------------------------------------------- the three measurements

def measure_formats(*, docs: Sequence[DocRecord], groups: Mapping[str, str],
                    cfg: Knobs) -> dict:
    """M1: which formats each genre actually arrives in. A cross-tab, not a prompt."""
    share = cfg.f("adapt.format_share")
    per_genre: dict[str, Counter] = defaultdict(Counter)
    for d in docs:
        g = groups.get(d.doc_id, "?")
        if g != "?":
            per_genre[g][(d.fmt or "txt").lower()] += 1
    out = {}
    for genre, counts in per_genre.items():
        total = sum(counts.values())
        out[genre] = {
            "formats": [f for f, n in counts.most_common() if total and n / total >= share],
            "distribution": {f: {"n": n, "share": round(n / total, 4)}
                             for f, n in counts.most_common()},
            "n_docs": total,
        }
    return {"by_genre": out, "min_share": share,
            "note": "P(format | genre) over the grouped documents. The engine uses format as "
                    "a weak prior (+1.0 in `_signal_scores`), so a format list that includes "
                    "everything is the same as no prior at all."}


def measure_scan_chars(*, windows: Mapping[str, str], accepted_patterns: Sequence[str],
                       cfg: Knobs) -> dict:
    """M2: `content_scan_chars` from where the first date actually appears."""
    pats = []
    for regex in accepted_patterns:
        try:
            pats.append(re.compile(regex, re.IGNORECASE))
        except re.error:
            continue
    used_fallback = not pats
    if used_fallback:
        pats = [_GENERIC_DATE]

    offsets = []
    for text in windows.values():
        best = None
        for pat in pats:
            m = pat.search(text or "")
            if m and (best is None or m.start() < best):
                best = m.start()
        if best is not None:
            offsets.append(best)
    offsets.sort()
    pct = cfg.i("adapt.scan_percentile")
    if offsets:
        idx = min(len(offsets) - 1, int(round((pct / 100) * (len(offsets) - 1))))
        raw = offsets[idx]
        value = max(1000, min(20000, int((raw // 500 + 1) * 500)))
    else:
        # No date found anywhere: keep the engine's own default rather than inventing one, and
        # say so. `DateRules.content_scan_chars` defaults to 4000.
        raw, value = 0, 4000
    return {"value": value, "percentile": pct, "raw_offset_at_percentile": raw,
            "n_docs_with_date": len(offsets), "n_docs_scanned": len(windows),
            "used_generic_fallback": used_fallback,
            "note": ("no content pattern was accepted, so this was measured with the assay's "
                     "own generic date regex — weaker evidence than a corpus-derived pattern"
                     if used_fallback else
                     "measured with the content patterns this run accepted")}


# ---------------------------------------------------------------- genre collisions

def genre_collisions(leaves: Mapping[str, dict]) -> list[dict]:
    """Which pairs of proposed genres share each other's vocabulary. Zero model calls.

    A cue is rejected when it fires in another genre at or above `reject_leak_rate`
    (`audit/cues.py`). Read per genre pair, that rejection says the two genres use the same
    language, so the two proposals may describe one kind of document.

    No new measurement or threshold: this re-reads Stage 1's cue rows under the same
    `reject_leak_rate` and `min_leak_support` they were decided by.

    Shared vocabulary is evidence of one class, not proof (an original and an amended
    contract read alike but record different decisions), so this returns candidates for
    a human to rule on in Stage 2. A pair is a candidate when at least one term proposed for
    either genre was condemned by the other.
    """
    by_genre: dict[str, list[dict]] = defaultdict(list)
    for row in leaves.get("genres[].cues", {}).get("entries", []):
        if row.get("group"):
            by_genre[str(row["group"])].append(row)

    #: (own genre, other genre) -> the own-genre terms that other genre condemns
    eaten: dict[tuple[str, str], list[str]] = defaultdict(list)
    for genre, rows in by_genre.items():
        for row in rows:
            rate = float((row.get("leak_rule") or {}).get("reject_leak_rate",
                                                          REJECT_LEAK_RATE))
            for other, v in (row.get("leak_by_genre") or {}).items():
                if v.get("underpowered"):
                    continue  # a genre too small to carry a rate cannot condemn anything
                if str(other) == "?":
                    continue  # the unassigned remainder is not a genre a pair could merge with
                if float(v.get("rate_lcb", 0.0)) >= rate:
                    eaten[(genre, str(other))].append(str(row["value"]))

    out = []
    for a, b in sorted({tuple(sorted((x, y))) for x, y in eaten}):
        side = {}
        for own, other in ((a, b), (b, a)):
            terms = sorted(eaten.get((own, other), []))
            side[own] = {
                "n_terms_condemned_by_the_other": len(terms),
                "n_terms_proposed": len(by_genre.get(own, [])),
                "share": round(len(terms) / len(by_genre[own]), 3) if by_genre.get(own) else 0.0,
                "examples": terms[:5],
            }
        out.append({
            "genres": [a, b],
            "n_terms_condemned": sum(s["n_terms_condemned_by_the_other"] for s in side.values()),
            "by_genre": side,
            # Reported, not part of the test: a reviewer's first check.
            "shared_name_tokens": sorted(set(_WORDISH.findall(a)) & set(_WORDISH.findall(b))),
        })
    out.sort(key=lambda r: (-r["n_terms_condemned"], r["genres"]))
    return out


#: What a reason string calls P12, read from the spec so it follows a rename.
PROBE_MERGE = PR.P12.display


def verify_merge_candidates(*, entries: Sequence[Mapping], collisions: Sequence[Mapping],
                            genres: Sequence[str], min_stability: float) -> list[dict]:
    """Fuse P12's pairs with the corpus's own collisions into one candidate list per pair.

    Two independent signals, either of which can fire alone:
    * `corpus`: the other genre condemns this genre's proposed language (`genre_collisions`).
    * `model`: P12 read documents from both groups and called them one form and function.

    Both are recorded for every pair either names. Only a model pair can be accepted: the
    corpus signal compares proposed (not accepted) cue terms and fires on most pairs, so it
    cannot shortlist on its own. A model pair must clear `adapt.min_stability`; a pair naming a
    genre outside the accepted set is recorded as unusable. A corpus-only pair is recorded with
    its leak evidence, `accepted=False`, and `stability=None`, because no round proposed it and
    it has no m/M; the round-based checks skip it.

    Nothing here decides a merge. `accepted` means "this pair is worth the operator's time".
    """
    known = set(genres)
    rows: dict[tuple[str, str], dict] = {}

    def slot(a: str, b: str) -> dict:
        key = tuple(sorted((a, b)))                             # type: ignore[assignment]
        # stability starts as None, not 0.0: until a round proposes this pair it has no m/M.
        return rows.setdefault(key, {"value": list(key), "group": "", "genres": list(key),
                                     "signals": [], "stability": None, "n_evidence": 0,
                                     "accepted": False})

    # -- the corpus's own pairs ---------------------------------------------------------
    for col in collisions:
        a, b = (str(x) for x in col["genres"])
        row = slot(a, b)
        row["signals"].append("corpus")
        row["collision"] = dict(col)

    # -- P12's pairs -------------------------------------------------------------------
    for item in entries:
        raw = item.get("value")
        toks = [str(t).strip() for t in (raw if isinstance(raw, list) else str(raw).split("|"))]
        toks = [t for t in toks if t]
        pair = sorted(dict.fromkeys(toks))          # order-insensitive, and a self-pair collapses
        if len(pair) != 2 or not set(pair) <= known:
            # Recorded rather than dropped, so a probe naming unknown groups is visible.
            rows[("?", " ".join(toks) or "?")] = {
                "value": toks, "group": "", "genres": toks, "signals": ["model"],
                "stability": float(item.get("stability", 0.0) or 0.0),
                "n_evidence": int(item.get("n_evidence", 0) or 0), "accepted": False,
                "reason": ("not a pair of two accepted genre names — "
                           f"unknown: {sorted(set(toks) - known)}" if len(toks) == 2 else
                           "not a pair of two distinct names"),
            }
            continue
        row = slot(*pair)
        row["signals"].append("model")
        row["stability"] = float(item.get("stability", 0.0) or 0.0)
        row["n_evidence"] = int(item.get("n_evidence", 0) or 0)
        row["uncertain"] = bool(item.get("uncertain"))
        row["same_kind_because"] = item.get("same_kind_because")
        row["distinction_if_any"] = item.get("distinction_if_any")
        if row["stability"] >= min_stability:
            row["accepted"] = True

    for row in rows.values():
        if "reason" in row:
            continue
        sig = row["signals"] = sorted(set(row["signals"]))
        col = row.get("collision") or {}
        parts = []
        if "corpus" in sig:
            parts.append(f"{col.get('n_terms_condemned', 0)} proposed term(s) condemned by the "
                         f"other genre under this run's own leak rule")
        if "model" in sig:
            parts.append(f"{PROBE_MERGE} read both groups and called them one kind "
                         f"(stability {row['stability']:.2f})")
            if not row["accepted"]:
                parts.append(f"below the {min_stability:.2f} stability floor, so not put to the "
                             f"operator")
        else:
            parts.append(f"{PROBE_MERGE} never paired them, so there is no m/M for this pair and "
                         f"no round proposed the merge — recorded as evidence, not put to the "
                         f"operator")
        row["reason"] = "; ".join(parts)
    return [rows[k] for k in sorted(rows)]


# ---------------------------------------------------------------- what each leaf was measured over

#: leaf id -> which denominator that leaf's numbers are over, matching the samples
#: `measure_and_verify` uses. Leaves within one run, and across corpus generations, have
#: different denominators, so one corpus-level `n_docs` cannot describe them. A leaf absent
#: here is read as `discovered`, the widest sample.
SAMPLE_BASIS: dict[str, str] = {
    "genres[].cues": "labelled",
    "genres[].filename_tokens": "labelled",
    "genres[].formats": "grouped",
    "genres[]merge_candidates": "labelled",
    "entity_types": "readable",
    "date_rules.content_patterns": "readable",
    "date_rules.venues": "readable",
    "guard_token_pairs[]candidates": "readable",
    "date_rules.content_scan_chars": "readable",
    "note_types": "sampled",
    "genres[].name": "sampled",
    "date_rules.path_patterns": "discovered",
    "date_rules.filename_patterns": "discovered",
}

#: One-sentence meaning of each basis, written once into the artefact.
BASIS_MEANS: dict[str, str] = {
    "grouped": "documents this run assigned to a genre; the unassigned (`?`) are excluded, "
               "because an incidence-in-group test has no group for them",
    "labelled": "documents the grouping probe labelled, including those whose kind fell below "
                "the floor or the cap (`?`): a cue is tested against every other kind in the "
                "sample, not only the kept genres",
    "readable": "documents whose text decoded — the sample every substring and regex measurement "
                "runs over, since an unreadable document can attest nothing",
    "sampled": "documents an enumeration round actually read (the union of the rounds' evidence). "
               "Smaller than readable by design: the rounds read a sample, not the corpus",
    "discovered": "every document the corpus reading found, readable or not — the right "
                  "denominator for a claim about paths and filenames, which need no decode",
}


def leaf_sample(leaf_id: str, *, counts: Mapping[str, int], generation: int) -> dict:
    """The three facts a reader needs before comparing one leaf's numbers with another's.

    `corpus_generation` is uniform within one Stage 1 artefact but is recorded per leaf
    because the rulings artefact can mix generations (a carried-forward ruling was made
    against an earlier reading).
    """
    basis = SAMPLE_BASIS.get(leaf_id, "discovered")
    return {"n_docs_measured": int(counts.get(basis, 0)),
            "corpus_generation": int(generation), "basis": basis}


def comparable_samples(a: Mapping | None, b: Mapping | None) -> dict:
    """May a rate measured over sample `a` be compared with one measured over `b`?

    Only when both are the same sample: same corpus generation, basis and n. Names, sets and
    memberships may be compared across samples; this helper covers rates only, and
    `sample_comparability` records which kind each check's comparison is.
    """
    if not a or not b:
        return {"comparable": False, "why": "one side records no sample"}
    if a.get("corpus_generation") != b.get("corpus_generation"):
        return {"comparable": False,
                "why": f"different corpus generations ({a.get('corpus_generation')} vs "
                       f"{b.get('corpus_generation')}) — the corpus itself differs"}
    if a.get("basis") != b.get("basis"):
        return {"comparable": False,
                "why": f"different denominators ({a.get('basis')} vs {b.get('basis')}): "
                       f"{a.get('n_docs_measured')} vs {b.get('n_docs_measured')} documents"}
    if a.get("n_docs_measured") != b.get("n_docs_measured"):
        return {"comparable": False,
                "why": f"same basis, different n ({a.get('n_docs_measured')} vs "
                       f"{b.get('n_docs_measured')})"}
    return {"comparable": True,
            "why": f"one sample: generation {a.get('corpus_generation')}, {a.get('basis')}, "
                   f"{a.get('n_docs_measured')} documents"}


#: Every comparison the five checks make: the two leaves whose samples it compares, and the kind
#: of comparison. `rate` needs `comparable_samples` to agree; `set` and `rounds` are sound across
#: samples. A test asserts the table is complete.
_COMPARISONS: tuple[tuple[str, str, str, str, str], ...] = (
    ("1_held_out_productivity.ratio", "entity_types", "entity_types", "rate",
     "held-out-supported types over accepted types: one leaf, one sample, so it is a share of "
     "itself and no cross-sample denominator is involved"),
    ("3_collision.instance_set_collisions[].jaccard", "entity_types", "entity_types", "rate",
     "shared surfaces over the union, both sides from the same leaf's attestations"),
    ("3_collision.note_type_entity_type_overlap", "note_types", "entity_types", "set",
     "a NAME intersection, and the two samples genuinely differ — note types come off the "
     "documents the rounds read, entity types off every readable document. The intersection is "
     "sound anyway because a name is present or absent; any RATE built from it (`overlap / "
     "n_note_types`) would not be, and none is reported"),
    ("3_collision.genre_vocabulary_collisions", "genres[].cues", "genres[].cues", "rate",
     "leak rates from the cue table, both sides over the labelled documents"),
    ("4_agreement.mean_stability_by_leaf", "rounds", "rounds", "rounds",
     "m/M over ROUNDS. The denominator is the round count M, which every leaf shares whatever "
     "its document sample is, so this is comparable across leaves by construction"),
)


def sample_comparability(samples: Mapping[str, Mapping]) -> dict:
    """One row per comparison the checks make, with the verdict on comparing rates across it."""
    rows = []
    for name, a, b, kind, why in _COMPARISONS:
        if kind == "rounds":
            rows.append({"comparison": name, "a": a, "b": b, "kind": kind,
                         "rate_comparison_permitted": True, "why": why})
            continue
        verdict = comparable_samples(samples.get(a), samples.get(b))
        rows.append({"comparison": name, "a": a, "b": b, "kind": kind,
                     "a_sample": samples.get(a), "b_sample": samples.get(b),
                     "rate_comparison_permitted": bool(kind == "rate" and verdict["comparable"]),
                     "sample_verdict": verdict["why"], "why": why})
    refused = [r["comparison"] for r in rows if not r["rate_comparison_permitted"]]
    return {"question": "is each comparison these checks make between two numbers over the SAME "
                        "sample?",
            "comparisons": rows,
            "n_refused_as_rates": len(refused),
            "refused_as_rates": refused,
            "why": "the four denominators in one Stage 1 artefact differ (`SAMPLE_BASIS`), and a "
                   "corpus that grows makes them differ across generations too. A comparison "
                   "listed here as `set` is sound over different samples; a `rate` one is sound "
                   "only when the samples match, and this block states which held, rather than "
                   "leaving the reader to assume all of them did"}


# ---------------------------------------------------------------- the five checks

def five_checks(*, leaves: Mapping[str, dict], grouping: Mapping, groups: Mapping[str, str],
                docs: Sequence[DocRecord], m_total: int, cfg: Knobs,
                samples: Mapping[str, Mapping] | None = None) -> dict:
    """The five domain-free checks. Nothing here names a vocabulary or an industry.

    Pass needs checks 1, 2, 4 and 6; check 3 informs a merge rather than a rejection.

    `samples` is the per-leaf `{n_docs_measured, corpus_generation, basis}` map. It changes no
    verdict; `sample_comparability` reports over it.

    No check compares against an existing profile. Stage 1 measures one corpus, and its numbers
    must be a function of that corpus alone; comparing with an incumbent profile happens
    downstream from the artefacts.
    """
    def accepted(leaf_id: str) -> list[dict]:
        return [e for e in leaves.get(leaf_id, {}).get("entries", []) if e.get("accepted")]

    ents = accepted("entity_types")
    checks: dict = {}

    # 1 — held-out productivity ---------------------------------------------------------
    held = [e for e in ents if e.get("n_held_out_docs", 0) > 0]
    checks["1_held_out_productivity"] = {
        "question": "do the proposed classes produce instances in documents nobody sampled?",
        "n_accepted_types": len(ents), "n_with_held_out_support": len(held),
        "ratio": round(len(held) / len(ents), 3) if ents else 0.0,
        "pass": bool(ents) and len(held) == len(ents),
        "why": "in-sample agreement is not evidence; this is the only check that makes the "
               "proposal a falsifiable prediction",
    }

    # 2 — coverage and genre spread ----------------------------------------------------
    counts = Counter(g for g in groups.values() if g != "?")
    n_assigned = sum(counts.values())
    unassigned = sum(1 for g in groups.values() if g == "?")
    spread = entropy_bits(counts.values()) if counts else 0.0
    max_spread = (len(counts) and __import__("math").log2(len(counts))) or 0.0
    incidence = [e.get("m", 0) for e in ents if e.get("m")]
    richness = chao2(incidence, m_total) if incidence else {}
    checks["2_coverage"] = {
        "question": "is the corpus covered, or only its commonest parts?",
        "n_genres": len(counts), "assigned_docs": n_assigned, "unassigned_docs": unassigned,
        "assigned_fraction": round(n_assigned / max(len(groups), 1), 3),
        "genre_entropy_bits": round(spread, 3),
        "genre_evenness": round(spread / max_spread, 3) if max_spread else 0.0,
        "entity_type_richness": richness,
        "pass": bool(counts) and (n_assigned / max(len(groups), 1)) >= 0.5,
        "why": "a profile built from one dominant genre will classify that genre and silently "
               "abstain on everything else; Chao2 estimates how many classes were never seen",
    }

    # 3 — collision ---------------------------------------------------------------------
    # One shared attested surface lists an entity-type pair; no Jaccard cutoff, since types
    # with few instances could never reach one. The counts are reported so the operator reads
    # the strength. This matches `_same_class_signals`'s `shared_instance` (`stage2.py`) and is
    # safe because check 3 never rejects.
    collisions = []
    for i, a in enumerate(ents):
        sa = {s.lower() for s in a.get("attested", [])}
        for b in ents[i + 1:]:
            sb = {s.lower() for s in b.get("attested", [])}
            shared = sa & sb
            if not shared:
                continue
            collisions.append({"a": a["value"], "b": b["value"], "n_shared": len(shared),
                               "n_surfaces_a": len(sa), "n_surfaces_b": len(sb),
                               "jaccard": round(len(shared) / len(sa | sb), 3),
                               "shared": sorted(shared)[:5]})
    collisions.sort(key=lambda c: (-c["n_shared"], -c["jaccard"], c["a"], c["b"]))
    note_vals = {str(e["value"]).lower() for e in accepted("note_types")}
    ent_vals = {str(e["value"]).lower() for e in ents}
    # Genres are compared by shared cue vocabulary (`genre_collisions`).
    genre_pairs = genre_collisions(leaves)
    checks["3_collision"] = {
        "question": "are two proposed classes actually the same class?",
        "instance_set_collisions": collisions,
        "n_instance_set_pairs": len(collisions),
        "instance_set_collisions_mean": (
            "an entity-type pair that has at least ONE attested surface in common — one string "
            "the corpus contains and both types claimed as an instance of themselves. There is "
            "no cutoff: `n_shared` and the two set sizes are reported so the strength is read "
            "rather than decided here, and `jaccard` is `n_shared / |union|` for reference only. "
            "A pair with one shared surface out of many is weak evidence and says so; a pair "
            "with most surfaces shared is strong evidence and says that"),
        "note_type_entity_type_overlap": sorted(note_vals & ent_vals),
        "genre_vocabulary_collisions": genre_pairs,
        "n_genre_pairs_to_rule_on": len(genre_pairs),
        "pass": True,
        "why": "informs a MERGE, never a rejection — two names for one class is a naming "
               "problem, not a wrong class. Overlap between note types and entity types is "
               "the category confusion P2 is warned about. A genre pair here is a pair whose "
               "own cue vocabulary the OTHER genre condemns under this run's own leak rule. It "
               "is reported as evidence and is NOT by itself a Stage 2 question: measured on "
               "run 5, this signal fires on three-quarters of all possible pairs, so it ranks "
               "nothing on its own. A pair reaches the operator when P12 also proposed it",
    }

    # 4 — agreement (weighted highest) --------------------------------------------------
    # `stability is None`: the item was never proposed by a round, so it has no m/M to average.
    per_leaf = {}
    for leaf_id, blob in leaves.items():
        entries = [e for e in blob.get("entries", [])
                   if e.get("accepted") and e.get("stability") is not None]
        if entries:
            per_leaf[leaf_id] = round(
                sum(e.get("stability", 0.0) for e in entries) / len(entries), 3)
    mean = (sum(per_leaf.values()) / len(per_leaf)) if per_leaf else 0.0
    label_quality = {}
    truth = {d.doc_id: d.genre_label for d in docs if d.genre_label}
    if truth and grouping.get("source") == "induced":
        common = {k: groups[k] for k in truth if k in groups and groups[k] != "?"}
        if common:
            label_quality = {
                "n_compared": len(common),
                "nmi": round(nmi(common, {k: truth[k] for k in common}), 4),
                "ari": round(ari(common, {k: truth[k] for k in common}), 4),
                "why": "the induced grouping against the corpus's own labels. Available only "
                       "on a labelled corpus, which is why it is a diagnostic and not a gate — "
                       "and it is the experiment that retires v1's unstated limitation, since "
                       "v1 ran G-LABEL and therefore never induced grouping at all",
            }
    checks["4_agreement"] = {
        "question": "does the proposer agree with itself across independent samples?",
        "mean_stability_by_leaf": per_leaf, "mean_stability": round(mean, 3),
        "label_quality": label_quality,
        "pass": mean >= cfg.f("adapt.min_stability"),
        "why": "weighted highest of the six: agreement across independent samples is the best "
               "cheap predictor of whether extraction will be consistent, and extraction is "
               "the actual consumer of this profile",
    }

    # 6 — stability floor ---------------------------------------------------------------
    # Check ids are stable; 5 is unused.
    all_entries = [e for blob in leaves.values() for e in blob.get("entries", [])]
    acc = [e for e in all_entries if e.get("accepted")]
    # An accepted item no round proposed (`stability is None`) has no m/M, so it is exempt,
    # not failed. The exempt count is reported.
    measured = [e for e in acc if e.get("stability") is not None]
    floor = cfg.f("adapt.min_stability")
    above = [e for e in measured if e.get("stability", 0.0) >= floor]
    checks["6_stability"] = {
        "question": "did the accepted items survive most rounds, or one lucky one?",
        "M": m_total, "floor": floor, "n_accepted": len(acc),
        "n_round_measured": len(measured), "n_not_round_measured": len(acc) - len(measured),
        "n_above_floor": len(above),
        "ratio": round(len(above) / len(measured), 3) if measured else 0.0,
        "pass": bool(measured) and len(above) == len(measured),
        "why": "m/M is the one error bar an M-round design gives for free — for the items that "
               "have one. An item a round never proposed is exempt, not failed",
    }

    required = ("1_held_out_productivity", "2_coverage", "4_agreement", "6_stability")
    failed = [k for k in required if not checks[k]["pass"]]
    return {"checks": checks, "required": list(required), "failed": failed,
            "pass": not failed,
            "sample_comparability": sample_comparability(samples or {}),
            "note": "check 3 is advisory by design — it informs a merge rather than a "
                    "rejection. A failing required check does not stop the pipeline; it is "
                    "recorded and it caps the status Stage 4 will assign."}


# ---------------------------------------------------------------- orchestration

def measure_and_verify(view: CorpusView, cfg: Knobs, *, docs: Sequence[DocRecord],
                       groups: Mapping[str, str], genres: Sequence[str],
                       pool: Mapping, consolidated: Sequence[dict], m_total: int, log,
                       grouping_info: Mapping | None = None, scan_chars: int | None = None,
                       workers: int = 1, breaker=None, generation: int = 1,
                       progress: Callable | None = None) -> dict:
    """Verify every shortlisted leaf, run M1-M3, then the five checks.

    `generation` is which reading of the corpus these measurements are over (`corpus.py`'s
    `corpus_generations`). It is stamped onto every leaf's `sample` and is otherwise inert.

    There is no `llm` parameter: verification reads documents, counts, and compares against
    the engine's own vocabularies, with no model call. `test_no_model_call_is_spent_on_resolvers`
    pins this.
    """
    from ..ports.classifier import engine_cue_scan_chars
    from ..ports.profile import engine_vocabularies
    if scan_chars is None:
        scan_chars = engine_cue_scan_chars()
    # Read once and passed down, so every entry in one artefact is judged against the same
    # vocabulary.
    enum_vocab = engine_vocabularies()

    head, tail = cfg.i("adapt.head_chars"), cfg.i("adapt.tail_chars")
    windows: dict[str, str] = {}
    for d in docs:
        text = view.read(d)
        if text:
            windows[d.doc_id] = classifier_window(text, max(scan_chars, head + tail))
    sampled = {doc_id for p in pool.values() for doc_id in p.evidence}
    # The labelled sample only: `groups` holds every document P0 labelled, `?` for those whose
    # kind fell below the floor or the cap. `?` is counted, so a cue that fires across those
    # other kinds is tested against them; documents nobody labelled are not observations at all
    # (most of a large corpus is unlabelled, and counting it as `?` would make every genre's own
    # members look like leaks).
    genre_totals = Counter(groups.values())

    by_leaf: dict[str, dict] = {}

    def blob(leaf_id: str) -> dict:
        return by_leaf.setdefault(leaf_id, {"outcome": "not_attempted", "entries": [],
                                            "verifier": ""})

    # every measurable leaf starts as not_attempted, so silence is never read as emptiness
    for lf in (x for x in BY_ID.values() if x.stage == 1):
        blob(lf.id)

    shortlist: dict[tuple[str, str], list[dict]] = {
        (c["leaf"], c["group"]): c["items"] for c in consolidated}

    # -- cue-like leaves ---------------------------------------------------------------
    for leaf_id, surface in (("genres[].cues", "text"), ("genres[].filename_tokens", "name")):
        b = blob(leaf_id)
        b["verifier"] = ("own-vs-complement incidence + BH-FDR + leak scan on the WILSON "
                         "LOWER BOUND, underpowered genres exempt from rejection "
                         "(`stats.py` and `audit/cues.py`, unchanged from v1)")
        for genre in genres:
            items = shortlist.get((leaf_id, genre), [])
            if not items:
                continue
            terms = [str(i["value"]) for i in items]
            if surface == "text":
                obs = [(d, windows.get(d.doc_id, ""), groups[d.doc_id])
                       for d in docs if d.doc_id in groups]
            else:
                obs = [(d, (d.filename or d.text_path.rsplit("/", 1)[-1]).lower(),
                        groups[d.doc_id]) for d in docs if d.doc_id in groups]
            rows = verify_cue_like(terms=terms, target=genre, observations=obs,
                                   genre_totals=genre_totals, scan_chars=scan_chars, cfg=cfg)
            by_value = {str(i["value"]).lower(): i for i in items}
            for row in rows:
                src = by_value.get(row["value"].lower(), {})
                row.update({"group": genre, "stability": src.get("stability", 0.0),
                            "n_evidence": src.get("n_evidence", 0),
                            "uncertain": bool(src.get("uncertain"))})
                b["entries"].append(row)
            if progress:
                progress(f"verified {leaf_id} [{genre}]: "
                         f"{sum(1 for r in rows if r['accepted'])}/{len(rows)} accepted")

    # -- entity types ------------------------------------------------------------------
    b = blob("entity_types")
    b["verifier"] = "instance attestation on held-out documents (the leaf v1 could not measure)"
    ent_items = shortlist.get(("entity_types", ""), [])
    if ent_items:
        # instances live on the original proposals, not on the consolidated wording
        inst_by_value: dict[str, list] = defaultdict(list)
        for prop in pool.values():
            if prop.leaf == "entity_types":
                inst_by_value[prop.value.lower()].extend(prop.extras.get("instances") or [])
        for item in ent_items:
            merged = [str(v).lower() for v in item.get("merged_values", [])] or \
                     [str(item["value"]).lower()]
            item["instances"] = [x for v in merged for x in inst_by_value.get(v, [])]
        b["entries"] = verify_entity_types(entries=ent_items, windows=windows,
                                          sampled=sampled, cfg=cfg)

    # -- note types, genre names: agreement + collision, no substring test --------------
    for leaf_id in ("note_types", "genres[].name"):
        b = blob(leaf_id)
        b["verifier"] = ("cross-round agreement plus collision against `entity_types`; "
                         "deliberately NOT a substring test — that is the v1 category error")
        groups_for = [""] if leaf_id == "note_types" else list(genres)
        ent_vals = {str(e["value"]).lower() for e in by_leaf["entity_types"]["entries"]
                    if e.get("accepted")}
        for g in groups_for:
            for item in shortlist.get((leaf_id, g), []):
                collides = str(item["value"]).lower() in ent_vals
                b["entries"].append({
                    "value": item["value"], "group": g,
                    "stability": item.get("stability", 0.0),
                    "n_evidence": item.get("n_evidence", 0),
                    "uncertain": bool(item.get("uncertain")),
                    "coherent": item.get("coherent"), "outliers": item.get("outliers"),
                    "collides_with_entity_type": collides,
                    "accepted": (not collides
                                 and item.get("stability", 0.0) >= cfg.f("adapt.min_stability")),
                    "reason": ("collides with an accepted entity type — a note type names a "
                               "kind of STATEMENT, not a kind of thing" if collides else
                               f"survived {item.get('m', 0)}/{m_total} rounds"),
                })

    # -- date patterns ------------------------------------------------------------------
    surfaces_for = {
        "date_rules.path_patterns": [d.text_path for d in docs],
        "date_rules.filename_patterns": [(d.filename or d.text_path.rsplit("/", 1)[-1])
                                         for d in docs],
        "date_rules.content_patterns": list(windows.values()),
    }
    for leaf_id, surfaces in surfaces_for.items():
        b = blob(leaf_id)
        b["verifier"] = ("execution: compile the regex, run it, check the matches are real "
                         "dates — the declared role/precision/confidence are values the "
                         "engine's own enums have, and a declared `role` is anchored in "
                         "literal text the regex requires rather than read off a date format")
        for item in shortlist.get((leaf_id, ""), []):
            res = verify_date_pattern(str(item["value"]), surfaces,
                                      min_precision=cfg.f("adapt.date_precision"),
                                      min_support=cfg.i("stats.min_support_docs"))
            # The role is a separate claim from the pattern, so its verdict is reported
            # separately. Stage 3 acts on it and Stage 2's brief shows both.
            anch = role_anchor(str(item["value"]))
            entailed = surface_entailed_roles(leaf_id, enum_vocab["date_role"])
            by_surface = str(item.get("role") or "").strip().lower() in entailed
            res.update({"role_anchored": anch["anchored"] or by_surface,
                        "role_anchored_by_surface": by_surface,
                        "role_anchor_tokens": anch["anchor_tokens"],
                        "role_anchor_why": (
                            f"the role names this surface ({', '.join(entailed)}), so the "
                            f"surface is the anchor" if by_surface else anch["why"])})
            res.update({"value": item["value"], "group": "",
                        "role": item.get("role"), "precision_declared": item.get("precision"),
                        "confidence": item.get("confidence"),
                        "stability": item.get("stability", 0.0),
                        "n_evidence": item.get("n_evidence", 0),
                        "accepted": res["verdict"] == "admit"})
            # A working regex with an out-of-set enum field is not accepted: Stage 3 would drop
            # the value. The failing field is recorded for Stage 2.
            bad = offending_enum_fields(leaf_id, item, vocab=enum_vocab)
            if bad:
                res.update({"accepted": False, "invalid_enum_fields": bad,
                            "reason": (f"{res['reason']}; but {', '.join(bad)} is not a value "
                                       f"the engine has, and Stage 3 would drop it")})
            b["entries"].append(res)

    # -- venues ------------------------------------------------------------------------
    b = blob("date_rules.venues")
    # `start` is required and must be a real date (`VenueEntry.start: date` has no default in
    # `ekg/core/profile.py`); `end` is optional, meaning an open interval.
    b["verifier"] = ("name attested in the corpus, a parseable ISO `start` "
                     "(`VenueEntry.start` is required, not a bound-of-either-kind), and "
                     "role/precision values the engine's own enums have")
    for item in shortlist.get(("date_rules.venues", ""), []):
        name = str(item["value"]).lower()
        hits = sum(1 for t in windows.values() if name in t.lower())
        start, why_start = _iso_date(item.get("start"))
        end, why_end = _iso_date(item.get("end"))
        bad = offending_enum_fields("date_rules.venues", item, vocab=enum_vocab)
        ok = hits >= 1 and start is not None and why_end is None and not bad
        b["entries"].append({"value": item["value"], "group": "", "n_docs": hits,
                             "aliases": item.get("aliases"), "start": start,
                             "end": end, "role": item.get("role"),
                             "precision": item.get("precision"),
                             "invalid_enum_fields": bad,
                             "stability": item.get("stability", 0.0),
                             "n_evidence": item.get("n_evidence", 0), "accepted": ok,
                             "reason": ("attested, with a parseable start" if ok else
                                        "not attested in the corpus" if hits < 1 else
                                        f"start: {why_start}" if why_start else
                                        "start: not given, and `VenueEntry.start` is required"
                                        if start is None else f"end: {why_end}" if why_end else
                                        f"{', '.join(bad)}: not a value the engine has, and "
                                        f"Stage 3 would drop it")})

    # -- guard pair candidates ----------------------------------------------------------
    b = blob("guard_token_pairs[]candidates")
    b["verifier"] = ("both tokens attested, and neither pair is one the engine already "
                     "guards universally (`ekg/core/profile.py`:206-213)")
    for item in shortlist.get(("guard_token_pairs[]candidates", ""), []):
        raw = item["value"]
        toks = [t.strip().lower() for t in (raw if isinstance(raw, list) else str(raw).split("|"))]
        toks = [t for t in toks if t][:2]
        if len(toks) != 2:
            b["entries"].append({"value": raw, "group": "", "accepted": False,
                                 "reason": "not a pair"})
            continue
        a, z = toks
        redundant = (a == f"non-{z}" or z == f"non-{a}"
                     or {a, z} == {f"{a.rstrip('+-')}+", f"{a.rstrip('+-')}-"})
        n_a = sum(1 for t in windows.values() if a in t.lower())
        n_z = sum(1 for t in windows.values() if z in t.lower())
        both = sum(1 for t in windows.values() if a in t.lower() and z in t.lower())
        ok = bool(n_a and n_z and not redundant)
        b["entries"].append({
            "value": [a, z], "group": "", "n_docs_a": n_a, "n_docs_z": n_z,
            "n_docs_both": both, "redundant_with_engine_guard": redundant,
            "stability": item.get("stability", 0.0),
            "n_evidence": item.get("n_evidence", 0), "accepted": ok,
            "reason": ("both tokens attested" if ok else
                       "already handled universally by the engine's harmonize guard"
                       if redundant else "one or both tokens do not occur in the corpus"),
        })

    # -- merge candidates ---------------------------------------------------------------
    # Must run after cue verification: the corpus half of this leaf reads the verified cue rows.
    # Genre names are the ones this run grouped by, not the accepted `genres[].name` proposals,
    # since a merge is a statement about the partition documents were assigned to.
    b = blob("genres[]merge_candidates")
    b["verifier"] = ("two independent signals unioned — the cue leak map this run already "
                     "computed, and the probe's own pairing — with neither treated as a verdict "
                     "and both reported per pair")
    b["entries"] = verify_merge_candidates(
        entries=shortlist.get(("genres[]merge_candidates", ""), []),
        collisions=genre_collisions(by_leaf), genres=list(genres),
        min_stability=cfg.f("adapt.min_stability"))
    # "No pair" is the expected answer on a well-partitioned corpus, and the shortlist is then
    # empty, so "attempted" comes from the ledger (P12 ran) instead of the shortlist.
    b["attempted"] = bool(log.by_probe.get(PR.P12.id, {}).get("n", 0))

    # -- vocabulary advice, over the accepted types (no model call) ---------------------
    # Surface statistics only, reported and not ruled on. Resolver strategy is not a leaf: the
    # registry supplies it (`resolve/loader.py`); see `leaves.py`.
    accepted_types = [e for e in by_leaf["entity_types"]["entries"] if e.get("accepted")]

    # -- M1 / M2 ------------------------------------------------------------------------
    b = blob("genres[].formats")
    fmts = measure_formats(docs=docs, groups=groups, cfg=cfg)
    b.update(verifier="cross-tab, no model call",
             entries=[{"value": v["formats"], "group": g, "accepted": bool(v["formats"]),
                       "distribution": v["distribution"], "n_docs": v["n_docs"],
                       "stability": 1.0, "n_evidence": v["n_docs"]}
                      for g, v in sorted(fmts["by_genre"].items())],
             measurement=fmts)

    b = blob("date_rules.content_scan_chars")
    accepted_content = [e["value"] for e in by_leaf["date_rules.content_patterns"]["entries"]
                        if e.get("accepted")]
    scan = measure_scan_chars(windows=windows, accepted_patterns=accepted_content, cfg=cfg)
    b.update(verifier="percentile of the first-date byte offset, no model call",
             entries=[{"value": scan["value"], "group": "", "accepted": True,
                       "stability": 1.0, "n_evidence": scan["n_docs_with_date"]}],
             measurement=scan)

    # -- what each leaf was measured over ----------------------------------------------
    # The four denominators the measurements above used, computed from the same objects so a
    # leaf's `sample` agrees with its numbers.
    sample_counts = {"grouped": sum(v for g, v in genre_totals.items() if g != "?"),
                     "labelled": sum(genre_totals.values()), "readable": len(windows),
                     "sampled": len(sampled), "discovered": len(docs)}
    samples = {leaf_id: leaf_sample(leaf_id, counts=sample_counts, generation=generation)
               for leaf_id in by_leaf}
    for leaf_id, b in by_leaf.items():
        b["sample"] = samples[leaf_id]

    # -- outcomes ----------------------------------------------------------------------
    for leaf_id, b in by_leaf.items():
        entries = b["entries"]
        if not entries:
            # `b["attempted"]` is an explicit override for a leaf that knows whether its probe
            # ran; otherwise "attempted" is inferred from the shortlist.
            attempted = bool(b.get("attempted")) or bool(shortlist.get((leaf_id, ""))) or any(
                k[0] == leaf_id for k in shortlist)
            b["outcome"] = "measured_empty" if attempted else "not_attempted"
        elif any(e.get("accepted") for e in entries):
            b["outcome"] = "measured"
        else:
            b["outcome"] = "measured_empty"
        b["n_accepted"] = sum(1 for e in entries if e.get("accepted"))
        b["n_tested"] = len(entries)

    return {"leaves": by_leaf,
            "checks": five_checks(leaves=by_leaf, grouping=grouping_info or {}, groups=groups,
                                  docs=docs, m_total=m_total, cfg=cfg, samples=samples),
            "vocabulary_advice": vocabulary_advice(accepted_types),
            "verification": {"scan_chars": scan_chars,
                             "n_docs_readable": len(windows),
                             "n_docs_grouped": sample_counts["grouped"],
                             "n_docs_labelled": sample_counts["labelled"],
                             "n_docs_sampled": len(sampled),
                             "corpus_generation": int(generation),
                             "samples": {"by_leaf": samples, "counts": sample_counts,
                                         "bases": dict(BASIS_MEANS)},
                             "genre_totals": dict(genre_totals)}}


def surface_shape(entry: Mapping) -> dict:
    """Statistics about one entity type's surface forms. No model call, no document read.

    Every field is a count over the surfaces the type attested in this corpus.
    """
    surfaces = [str(s) for s in entry.get("attested", [])]
    n = len(surfaces)
    lower = [s.lower() for s in surfaces]
    code_like = sum(1 for s in surfaces if re.search(r"\d", s) and len(s) <= 20)
    nested = sum(1 for i, s in enumerate(lower)
                 if any(s in other for j, other in enumerate(lower) if i != j and s != other))
    multiword = sum(1 for s in lower if len(_WORDISH.findall(s)) > 1)
    per_doc = entry.get("per_instance_docs") or {}
    repeats = sum(1 for v in per_doc.values() if v > 1)
    n_docs = int(entry.get("n_docs", 0) or 0)
    return {
        "entity_type": entry.get("value"),
        "n_distinct_surfaces": n,
        "n_code_like": code_like,
        "n_nested_in_another_surface": nested,
        "n_multiword": multiword,
        "n_surfaces_in_more_than_one_doc": repeats,
        "n_docs": n_docs,
        "n_held_out_docs": int(entry.get("n_held_out_docs", 0) or 0),
        # Scale-free, so the number means the same thing at any corpus size.
        "surfaces_per_doc": round(n / n_docs, 3) if n_docs else 0.0,
        "share_code_like": round(code_like / n, 3) if n else 0.0,
        "share_nested": round(nested / n, 3) if n else 0.0,
    }


def vocabulary_advice(accepted_types: Sequence[Mapping]) -> dict:
    """Surface-shape statistics for controlled-vocabulary decisions; no verdict.

    Recommending a vocabulary would need a corpus-tuned threshold, so this reports only the
    counts, the engine's registry as it reads now, and the mechanism that decides the answer
    (`$EKG_VOCAB_DIR`).

    The registry read cannot fail the run: `engine_vocabulary_registry` never raises, and an
    unreadable registry is reported as unreadable rather than as an empty one.
    """
    from ..ports.profile import engine_vocabulary_registry
    registry = engine_vocabulary_registry()
    shapes = sorted((surface_shape(e) for e in accepted_types),
                    key=lambda s: (-s["n_distinct_surfaces"], str(s["entity_type"])))
    return {
        "is_a_leaf": False,
        "by_entity_type": shapes,
        "engine_registry": {
            "readable": bool(registry.get("readable")),
            "names": list(registry.get("names") or []),
            "strategies": dict(registry.get("strategies") or {}),
            "path": registry.get("path", ""),
            "reason": registry.get("reason") or "",
        },
        "why_this_is_not_a_ruling": (
            "the assay does not propose `resolvers` bindings. Which controlled vocabulary "
            "applies to an entity type is an entitlement question (has the institution licensed "
            "it?) and a deployment question (is the data under $EKG_VOCAB_DIR on the host that "
            "will run resolve?), and neither is answerable from this corpus or from the room "
            "where Stage 2 is answered. A wrong answer is also the one profile error that does "
            "not degrade: `run_resolve` RAISES when a declared binding's backend did not load "
            "(orchestrate/drivers.py:1036-1045)."),
        "what_happens_with_no_bindings": (
            "`resolver_for()` returns a writable `alias/alias` binding for every type "
            "(core/profile.py:246-251), which is the accumulating alias DB — surface dedup, no "
            "ontology. That is what this profile will do, and it never blocks a run."),
        "read_this_as": (
            "a type with many distinct surfaces, a high `share_nested` or a high "
            "`share_code_like` is where an ontology would collapse the most fragmentation — so "
            "if your deployment HAS a vocabulary for it, that is where to bind it. Add the "
            "binding at the point of deployment, where both facts are known; the registry above "
            "shows what this checkout could load, and its `strategies` map shows the tier the "
            "engine would use, which is not the operator's to choose."),
    }
