"""Profile fit: does the bound profile still fit a corpus that has grown?

A profile is measured against the corpus as it was, and the corpus keeps growing. `classify`
quarantines a document whose genre the profile cannot settle (`low_confidence_genre`), so drift
shows up only as a growing review queue. This check reports two numbers at zero model calls,
cheap enough to run after every ingest batch:

    * how many documents the profile cannot place, and
    * how many of its declared cues this corpus would no longer admit.

It is a separate command (`sagekg profile-fit`), not a mode of Stage 1, because Stage 1 must not
be able to read an existing profile
(`tests/adapt/test_adapt.py::test_stage_1_has_no_way_to_read_an_existing_profile`). Nothing here
is importable from the four chained stages.

Genres come from `EkgScoringPort.decide()`: the engine's `_signal_scores`/`_confidence` without
the LLM escalation branch. Every document count is therefore a deterministic-layer lower bound
on what the shipped pipeline places. An unplaced document is excluded from the cue statistics,
as Stage 1 treats an ungrouped (`?`) document.

The cue test is Stage 1's `verify_cue_like`, at the same `exposure="sampled"` rung so verdicts
are comparable with a recorded Stage-1 verdict. Only declared cues are tested: the engine's
built-ins cannot be removed by a profile edit, so they are reported per genre
(`n_engine_added`) but not tested.

The result is printed, not written: no artefact, no digest, no `--json`. A failing cue means
"not admitted today under these knobs", which equals "no longer accepted" only for a profile
Stage 1 measured at the same knob values.
"""

from __future__ import annotations

import logging
from collections import Counter

from ekg.adapt.stages.checks import verify_cue_like

#: Logger for the per-cue detail and the `limits` prose; stdout carries only the counts, and
#: the detail appears with `--verbose`.
_log = logging.getLogger(__name__)

#: The one quarantine reason a profile change can act on: text was present but its genre was
#: ambiguous. Other reasons (`empty_text_layer`, decode failures) are decoder or document problems.
PROFILE_REASON = "low_confidence_genre"
#: Share of documents past which a finding is reported as a warning: most of the corpus, not a few.
_MOSTLY = 0.5


def fit_check(view, snapshot, port, cfg, *, quarantine=None, progress=None) -> dict:
    """Score a corpus with the bound profile and re-test its declared cues on what lands.

    `snapshot`/`port` are built by the caller from `ports/`, so nothing in this module imports
    ekg and the whole thing is testable against a fake scorer. `quarantine` is
    `ports.store.quarantine_counts`' output, or None when no store was named.
    """
    scan_chars = snapshot.cue_scan_chars      # the engine's window; `CueHitTable` refuses a 0

    docs = list(view.docs)
    windows: dict[str, str] = {}
    groups: dict[str, str] = {}
    tally: Counter = Counter()
    for i, doc in enumerate(docs, 1):
        text = view.read(doc, limit=scan_chars)
        if not text:
            tally["unreadable"] += 1
            continue
        windows[doc.doc_id] = text
        d = port.decide(text, doc)
        if d.reason is not None:              # the engine's empty-text short circuit
            tally["empty_text"] += 1
        elif d.low_confidence or not d.genre:
            tally["low_confidence"] += 1
        else:
            groups[doc.doc_id] = d.genre
            tally["placed"] += 1
        if progress and i % 500 == 0:
            progress(f"scored {i}/{len(docs)} document(s)")

    # A placed document none of whose genre's declared cues it contains was placed by a filename
    # or format prior: the profile's own description of the genre does not match it. Matched as
    # the classifier matches (`classify._signal_scores`): lowercase substring in the scan window.
    declared_by_genre = {g.name: [c.lower() for c in g.declared_cues] for g in snapshot.genres}
    no_cue: Counter = Counter()
    for doc_id, genre in groups.items():
        cues = declared_by_genre.get(genre) or []
        window = windows[doc_id].lower()
        if cues and not any(c in window for c in cues):
            no_cue[genre] += 1

    # The denominator is placed documents only, as `measure_and_verify` excludes `?`.
    genre_totals = Counter(groups.values())
    obs = [(d, windows[d.doc_id], groups[d.doc_id]) for d in docs if d.doc_id in groups]

    by_genre: dict[str, dict] = {}
    n_declared = n_admitted = n_rejected = n_untestable = 0
    for g in snapshot.genres:
        terms = list(dict.fromkeys(c.lower() for c in g.declared_cues))
        declared = set(terms)
        n_declared += len(terms)
        entry = {
            "n_declared": len(terms),
            "n_docs": genre_totals.get(g.name, 0),
            # Reported so the declared count is not mistaken for the full scoring vocabulary.
            "n_engine_added": sum(1 for c in g.cues if c.lower() not in declared),
            "admitted": [], "rejected": [],
            "testable": bool(terms) and bool(genre_totals.get(g.name)),
        }
        by_genre[g.name] = entry
        if not terms:
            # Listed, not skipped: a genre scored only by engine built-ins has no
            # profile-controlled surface, which the report should show.
            entry["why_untestable"] = (
                f"the profile declares no cue of its own for this genre; it is scored entirely "
                f"by the engine's built-in library ({entry['n_engine_added']} term(s))"
                if entry["n_engine_added"] else
                "this genre has NO text cue at all — not in the profile and not in the engine's "
                "library — so it is reachable only by filename token or format prior")
            continue
        if not entry["testable"]:
            # Not a failure: with no placed documents every rate would be 0/0. Counted
            # separately, since it describes the corpus rather than the cues.
            entry["why_untestable"] = ("no document was placed in this genre by the "
                                       "deterministic layer, so there is no own-genre "
                                       "denominator")
            n_untestable += len(terms)
            continue
        rows = verify_cue_like(terms=terms, target=g.name, observations=obs,
                              genre_totals=genre_totals, scan_chars=scan_chars, cfg=cfg)
        for row in rows:
            if row["accepted"]:
                entry["admitted"].append(row["value"])
                n_admitted += 1
            else:
                entry["rejected"].append({
                    "value": row["value"], "own_docs": row["own_docs"],
                    "own_rate": row["own_rate"], "lift": row["lift"], "q": row["q"],
                    "reviewable": row["reviewable"],
                    "leak_verdict": row["leak_verdict_lcb"],
                    "reason": row["verdict"]["reason"]})
                n_rejected += 1
        if progress:
            progress(f"re-tested {g.name}: {len(entry['admitted'])}/{len(rows)} still admitted")

    res = {
        "profile": {"name": snapshot.name, "version": snapshot.version,
                    "source": snapshot.source, "n_genres": len(snapshot.genres)},
        "corpus": {"id": view.corpus_id, "n_docs": len(docs)},
        "engine": port.origin,
        "scan_chars": scan_chars,
        # Admission has an absolute support floor (`accept.py`), so the "a profile change could
        # admit" count is an upper bound; the floor is reported beside it.
        "min_support_docs": cfg.i("stats.min_support_docs"),
        "exposure": "sampled",
        "documents": {"n": len(docs), "placed": tally["placed"],
                      "low_confidence": tally["low_confidence"],
                      "empty_text": tally["empty_text"],
                      "unreadable": tally["unreadable"],
                      "placed_without_cue": sum(no_cue.values()),
                      "by_genre": dict(sorted(genre_totals.items())),
                      "without_cue_by_genre": dict(sorted(no_cue.items()))},
        "cues": {"n_declared": n_declared, "n_admitted": n_admitted,
                 "n_rejected": n_rejected, "n_untestable": n_untestable,
                 "by_genre": by_genre},
        "quarantine": quarantine,
        "limits": [
            "Every document count is a DETERMINISTIC-LAYER count: the LLM escalation branch is "
            "not run, so the shipped pipeline places at least this many documents and never "
            "fewer.",
            "Cue verdicts are what THIS corpus would admit today under these knobs, at "
            "exposure=sampled. That equals `no longer accepted` only for a profile Stage 1 "
            "measured at the same knob values; a hand-authored cue was never admitted by a "
            "measurement in the first place.",
            "Only the profile's DECLARED cues are tested. The engine unions in its own built-in "
            "library per genre and no profile edit can remove those; `n_engine_added` says how "
            "many are outside this test.",
            "`genres[].filename_tokens` is not re-tested. On a content-addressed corpus the "
            "filename signal is structurally inert (see `ports/classifier.py`), so a "
            "measurement here would be a measurement of the corpus's naming, not of the profile.",
            "The quarantine counts come from the store's OWN ingest journal and are NOT joined "
            "to this corpus view — the assay's document ids and ekg's minted ids are different "
            "namespaces. Read them as two independent readings of the same drift.",
        ],
    }
    res["warnings"] = fit_warnings(res)
    return res


def fit_warnings(res: dict) -> list[str]:
    """The findings that say the profile may not describe this corpus, in plain words. Empty when
    nothing points that way. Never a failure: the command still exits 0."""
    d, c = res["documents"], res["cues"]
    readable = d["n"] - d["unreadable"] - d["empty_text"]
    out: list[str] = []
    if readable and d["low_confidence"] / readable >= _MOSTLY:
        out.append(f"{d['low_confidence']} of {readable} readable document(s) could not be placed "
                   "in any of the profile's genres")
    if d["placed"] and d["placed_without_cue"] / d["placed"] >= _MOSTLY:
        where = ", ".join(f"{g}={n}" for g, n in d["without_cue_by_genre"].items())
        out.append(f"{d['placed_without_cue']} of {d['placed']} placed document(s) contain none of "
                   f"their genre's declared cues ({where}): a filename or format prior placed them, "
                   "so the profile's genres may not describe these documents")
    tested = c["n_admitted"] + c["n_rejected"]
    if tested and not c["n_admitted"]:
        out.append(f"none of the {tested} declared cue(s) that could be tested is admitted on this "
                   "corpus")
    floor = res.get("min_support_docs")
    if d["placed"] and isinstance(floor, int) and max(d["by_genre"].values()) < floor:
        out.append(f"no genre has {floor} placed documents (stats.min_support_docs), so no cue can be "
                   "admitted: the cue counts say little about fit at this corpus size")
    return out


def profile_reason_count(quarantine) -> int:
    """Quarantined documents a profile change could act on. 0 when no store was read."""
    if not quarantine:
        return 0
    return sum(row["n"] for row in quarantine.get("by_stage_reason", ())
               if row["reason"] == PROFILE_REASON)


def report_fit(res: dict) -> None:
    """Print the two numbers on stdout and log every reason behind them.

    Print-only: there is no artefact and no `--json`, so the detail goes to `logging`.
    """
    d, c = res["documents"], res["cues"]
    q = res.get("quarantine")
    # One line, in the shape of `IngestReport.coverage()`.
    print(f"{res['engine']}: {d['n']} document(s) / {d['placed']} placed, {d['low_confidence']} "
          f"unplaced (low confidence), {d['empty_text']} empty text, {d['unreadable']} unreadable "
          f"/ cues {c['n_admitted']} admitted, {c['n_rejected']} NOT admitted, "
          f"{c['n_untestable']} untestable of {c['n_declared']} declared"
          + (f" / store queue {q['n_quarantined']} quarantined, {profile_reason_count(q)} a "
             f"profile change could admit" if q else " / store queue not read (--store)"))
    for warning in res.get("warnings", ()):
        print(f"  ! {warning}")
    if d["by_genre"]:
        _log.info("placed by genre: %s", ", ".join(f"{g}={n}" for g, n in d["by_genre"].items()))
    for genre, e in sorted(c["by_genre"].items()):
        if not e["testable"]:
            _log.info("%s %s: %s", "?" if e["n_declared"] else "·", genre,
                      f"{e['n_declared']} cue(s) untestable — {e['why_untestable']}"
                      if e["n_declared"] else e["why_untestable"])
            continue
        if not e["rejected"]:
            continue
        _log.info("%s: %s/%s not admitted over %s doc(s)", genre, len(e["rejected"]),
                  e["n_declared"], e["n_docs"])
        for row in e["rejected"][:8]:
            _log.info("  - %r: %s", row["value"], row["reason"][:120])
        if len(e["rejected"]) > 8:
            _log.info("  (%s more)", len(e["rejected"]) - 8)
    if q:
        for row in q["by_stage_reason"]:
            _log.info("%s %s/%s: %s", "★" if row["reason"] == PROFILE_REASON else " ",
                      row["stage"], row["reason"], row["n"])
        _log.info("the rest are decoder or document problems no cue will fix; the starred count is "
                  "an UPPER bound — admitting any of it needs a cue that clears the "
                  "stats.min_support_docs=%s floor in its own genre",
                  res.get("min_support_docs", "?"))
    for line in res["limits"]:
        _log.info("· %s", line)
