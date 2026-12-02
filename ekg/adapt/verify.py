#!/usr/bin/env python3
"""Executable checks on the ekg code facts the assay's design depends on.

Each fact was established by reading engine source and could be invalidated by a refactor, so
each is asserted here and can be re-run cheaply.

Read-only: it introspects DDL and object attributes and creates its store, if any, in a temp
directory. It never opens a project's `store.sqlite`.

The five facts
--------------
P0-1  `ProfileValidationError.value` is only partially persisted. The journal DDL has no column
      for the rejected value; `classify_exception` maps `UnknownEntityTypeError` to
      `FatalError(exc.reason_code, str(exc))`, whose message is f"{reason_code}: {value!r}".
      The rejected type string survives only embedded in the free-text `error` column, so
      mining what the profile refused requires parsing `error`.

P0-2  `profile_version` is written only in `generate/generator.py` (pages) and
      `query/query.py` (answers); primary notes and claims get None. Profile replay therefore
      uses separate project stores per profile, so the store is the attribution. Row-level
      stamping matters only for mixed, incremental production stores.

P0-3  There is no `invalid_payload` reason code, so quarantine bucketing must not invent one.

P0-4  The engine's cue resolution unions built-ins with declared cues. If it became an
      override, every cue hit-rate the assay reports would change meaning.

P0-5  A document that matches nothing still gets a fully populated, all-zero score vector, and
      `classify()` returns the first-declared genre for it at zero confidence, not None. The
      assay detects no-signal as `max(values) == 0.0` (`contract.Decision.is_no_signal`) and
      reports separately how many documents were right by declaration order alone
      (`n_correct_by_default_on_no_signal`). The check also asserts the port reproduces this
      engine behaviour rather than improving on it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ekg.core.provenance import git_sha, repo_root  # noqa: E402

EKG = repo_root()


def check_p0_1() -> dict:
    """Quarantine/journal persistence of the rejected value."""
    from ekg.core.errors import ProfileValidationError, UnknownEntityTypeError
    from ekg.orchestrate.errors import FatalError, classify_exception

    exc = UnknownEntityTypeError("biomarker_panel")
    assert isinstance(exc, ProfileValidationError)
    assert exc.value == "biomarker_panel", "structured .value is present on the exception"

    fatal = classify_exception(exc)
    assert isinstance(fatal, FatalError), type(fatal)
    msg = fatal.message if hasattr(fatal, "message") else str(fatal)
    embedded = "biomarker_panel" in msg

    ddl = (EKG / "ekg/store/sqlite_store.py").read_text()
    m = re.search(r"CREATE TABLE IF NOT EXISTS journal\s*\((.*?)\)\s*[\"']", ddl, re.S)
    journal_cols = sorted(
        re.findall(r"^\s*(\w+)\s+(?:TEXT|INTEGER|REAL)", m.group(1), re.M)
    ) if m else []

    return {
        "fact": "ProfileValidationError.value is persisted only inside the free-text `error` column",
        "holds": embedded and "value" not in journal_cols,
        "exception_has_structured_value": True,
        "reason_code": exc.reason_code,
        "fatal_message": msg,
        "value_embedded_in_message": embedded,
        "journal_columns": journal_cols,
        "structured_value_column": "value" in journal_cols,
        "assay_consequence": (
            "A1b unknown-mass mining must regex the `error` column; report the fragility"
        ),
    }


def check_p0_2() -> dict:
    """Where `profile_version` is actually written."""
    from ekg.core.models import Node

    field = Node.model_fields.get("profile_version")
    writes = []
    for path in sorted((EKG / "ekg").rglob("*.py")):
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if "profile_version=" in line:
                writes.append(f"{path.relative_to(EKG)}:{i}")

    stages = {"extract": False, "claims": False, "generate": False, "query": False}
    for w in writes:
        for stage in stages:
            if f"ekg/{stage}/" in w:
                stages[stage] = True

    return {
        "fact": "profile_version is written only for derived nodes (pages) and answers",
        "holds": (not stages["extract"]) and (not stages["claims"]),
        "field_exists_on_Node": field is not None,
        "field_default": None if field is None else field.default,
        "write_sites": writes,
        "written_by_stage": stages,
        "assay_consequence": (
            "A5 uses PAIRED PER-STORE REPLAY: baseline and intervention go to separate "
            "project stores, so the store is the attribution. Row-level stamping is needed "
            "only for mixed/incremental production stores (A9), not for experiments A-F."
        ),
    }


def check_p0_3() -> dict:
    """No `invalid_payload` reason code exists."""
    import ekg.core.errors as E

    codes = sorted({
        getattr(cls, "reason_code")
        for cls in vars(E).values()
        if isinstance(cls, type) and isinstance(getattr(cls, "reason_code", None), str)
    })
    return {
        "fact": "there is deliberately no `invalid_payload` reason code (C9)",
        "holds": "invalid_payload" not in codes,
        "reason_codes": codes,
        "assay_consequence": "quarantine bucketing must use only these codes",
    }


def check_p0_4() -> dict:
    """Cue resolution is a union of engine built-ins and profile-declared cues."""
    from importlib import import_module
    # `from ekg.classify import classify` binds the re-exported function; the internals
    # (_cues_for, the constants) live on the module.
    C = import_module("ekg.classify.classify")
    from ekg.core.profile import GenreSpec

    spec = GenreSpec(name="abstract", authority="low", cues=("zzz_probe_cue",))
    resolved = C._cues_for(spec)
    builtin = C._TEXT_CUES.get("abstract", ())
    union_holds = all(b in resolved for b in builtin) and "zzz_probe_cue" in resolved

    # A genre the engine has never heard of falls back to matching its own name.
    unknown = GenreSpec(name="zzz_unknown_genre", authority="low")
    fallback = C._filename_tokens_for(unknown)

    return {
        "fact": "cues = engine built-ins UNION profile-declared; unknown genre falls back to its own name",
        "holds": union_holds and ("zzz_unknown_genre" in fallback),
        "builtin_for_abstract": list(builtin),
        "resolved": list(resolved),
        "unknown_genre_filename_tokens": list(fallback),
        "scan_chars": C._CUE_SCAN_CHARS,
        "constants": {
            "strong_signal_score": C._STRONG_SIGNAL_SCORE,
            "cue_score_cap": C._CUE_SCORE_CAP,
            "margin_scale": C._MARGIN_SCALE,
            "empty_text_chars": C._EMPTY_TEXT_CHARS,
        },
        "assay_consequence": (
            "the assay must NOT re-implement cue resolution; ports/profile.py calls "
            "_cues_for so there is exactly one definition of the metric"
        ),
    }


def check_p0_5() -> dict:
    """The score vector is never empty, and an all-zero vector still names a genre.

    `_signal_scores` seeds every genre with 0.0, and `max()` over ties returns the
    first-declared genre. If the engine later returned an empty dict or `genre=None` here, the
    assay's no-signal counts would change meaning.
    """
    from importlib import import_module

    C = import_module("ekg.classify.classify")
    from ekg.core.profile import DomainProfile, GenreSpec

    from ekg.adapt.contract import DocRecord
    from ekg.adapt.ports.classifier import EkgScoringPort

    # Two genres whose cues cannot fire and a filename carrying no token, so the vector is
    # all-zero by construction. `zzz_first_declared` is declared first.
    profile = DomainProfile(
        name="zzz_assay_probe", version="probe",
        entity_types=("thing",), note_types=("note",),
        genres=(GenreSpec(name="zzz_first_declared", authority="low",
                          cues=("zzz_never_matches_aaa",)),
                GenreSpec(name="zzz_second", authority="low",
                          cues=("zzz_never_matches_bbb",))),
    )
    text = "nothing in this sentence matches any declared cue at all. " * 20
    doc = DocRecord(doc_id="d_probe", text_path="d_probe.txt")
    port = EkgScoringPort(profile)

    decoded = port._decoded(text, doc)
    scores = C._signal_scores(decoded, profile.genres)
    result = C.classify(decoded, profile)          # deterministic layer; no llm= passed
    decision = port.decide(text, doc)

    populated = set(scores) == {g.name for g in profile.genres}
    all_zero = bool(scores) and max(scores.values()) == 0.0
    names_first = result.genre == "zzz_first_declared"
    # The port must reproduce the engine, not improve on it.
    port_agrees = decision.genre == result.genre and decision.is_no_signal

    sig = _threshold_default()
    return {
        "fact": ("an all-zero score vector is still fully populated and classify() returns the "
                 "FIRST-DECLARED genre for it, at zero confidence — not None"),
        "holds": populated and all_zero and names_first and port_agrees and sig is not None,
        "scores_for_a_no_signal_document": scores,
        "vector_is_fully_populated": populated,
        "vector_is_all_zero": all_zero,
        "genre_returned": result.genre,
        "confidence_returned": result.confidence,
        "low_confidence_flag": result.low_confidence,
        "method": result.method,
        "port_reproduces_the_engine": port_agrees,
        "classify_default_threshold": sig,
        "assay_consequence": (
            "`if not scores` is unreachable, so no-signal MUST be tested as max()==0.0 "
            "(contract.Decision.is_no_signal); the port stays faithful to classify() and the "
            "probe reports n_correct_by_default_on_no_signal separately. Also: "
            "ports read this threshold from the signature rather than restating 0.5"
        ),
    }


def _threshold_default():
    """classify()'s own keyword default threshold, or None if it no longer has one.

    Read from the signature rather than copied, so a signature change fails this check."""
    from ekg.adapt.ports.classifier import engine_default_threshold

    try:
        return engine_default_threshold()
    except RuntimeError:
        return None


CHECKS = {
    "P0-1_quarantine_value_persistence": check_p0_1,
    "P0-2_profile_version_stamping": check_p0_2,
    "P0-3_no_invalid_payload_code": check_p0_3,
    "P0-4_cue_union_semantics": check_p0_4,
    "P0-5_all_zero_vector_still_names_a_genre": check_p0_5,
}


def main(json_out: str | None = None) -> int:
    results = {"ekg_revision": git_sha(mark_dirty=True, default="unknown"),
               "ekg_root": str(EKG), "checks": {}}
    failed = 0
    for name, fn in CHECKS.items():
        try:
            res = fn()
        except AssertionError as exc:
            res = {"holds": False, "error": f"assertion failed: {exc}"}
        except Exception as exc:  # a moved symbol is a real failure, report it as one
            res = {"holds": False, "error": f"{type(exc).__name__}: {exc}"}
        results["checks"][name] = res
        ok = bool(res.get("holds"))
        failed += (not ok)
        print(f"[{'OK  ' if ok else 'FAIL'}] {name}: {res.get('fact', res.get('error'))}")
        if not ok and "error" in res:
            print(f"        {res['error']}")

    print(f"\nekg @ {results['ekg_revision']} · {len(CHECKS) - failed}/{len(CHECKS)} facts hold")
    if failed:
        print("A failing fact means the assay's design notes are stale — fix the notes, "
              "not the check.")
    if json_out:
        Path(json_out).write_text(json.dumps(results, indent=2, default=str))
        print(f"wrote {json_out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
