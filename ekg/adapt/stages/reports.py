"""One report object per stage, each with a one-line `coverage()`: the operator's stdout.

Like the engine's `IngestReport.coverage()`, stdout carries counts and paths; explanation lives
in the artefact or in `_log.info` lines, off stdout by default. A report has a fixed shape and
one `coverage()`, so a new field is either on the line or not.

Reports are frozen dataclasses rather than pydantic models, like the rest of `adapt/`, which
runs without ekg below `ports/`. Nothing here validates: a report is built from a result dict
the stage has already written to disk.

A `coverage()` line holds counts, paths, digests and a state word (`pass`/`FAIL`,
`clean`/`DIRTY`), never a sentence or a name-by-name list. The exception is a flag that changes
how the artefact must be read, such as a tripped breaker.

The `report_*` functions at the bottom print the line and log the narrative that `--verbose`
turns on, as `fit.py::report_fit` does. The handlers in `ekg/cli.py` build the view, call the
stage, write the artefact and report.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Mapping, Sequence

#: Everything that is not a count or a path. Off stdout by default; `sagekg profile-* --verbose`
#: turns it on.
_log = logging.getLogger(__name__)


def _counts(d: Mapping[str, int]) -> str:
    """`k=v` pairs in key order, as the engine renders `by_reason`."""
    return ", ".join(f"{k}={v}" for k, v in sorted(d.items()))


@dataclass(frozen=True)
class MeasureReport:
    """Stage 1. What was measured, over how much, at what cost."""

    corpus: str
    path: str
    digest: str
    n_genres: int
    n_unassigned: int
    n_accepted: int
    n_tested: int
    calls: int
    cached: int
    failed: int
    #: Two different caches: `cached` counts cassette replays (no call left the machine);
    #: `cache_read_tokens` counts prompt tokens the provider served from its own cache on calls
    #: that did go out (counted in `calls`). The line names them separately.
    cache_read_tokens: int
    checks_pass: bool
    checks_failed: tuple[str, ...] = ()
    breaker_tripped: bool = False
    #: Which reading of the corpus this run measured. Rendered only when above 1.
    generation: int = 1

    @classmethod
    def build(cls, corpus: str, content: Mapping, art: Mapping) -> MeasureReport:
        leaves = content.get("leaves") or {}
        checks = content.get("checks") or {}
        llm = content.get("llm") or {}
        return cls(
            generation=int((content.get("corpus") or {}).get("generation", 1) or 1),
            corpus=corpus, path=str(art["path"]), digest=str(art["digest"])[:12],
            n_genres=len(content.get("genres") or []),
            n_unassigned=int((content.get("grouping") or {}).get("n_unassigned", 0) or 0),
            n_accepted=sum(int(b.get("n_accepted", 0) or 0) for b in leaves.values()),
            n_tested=sum(int(b.get("n_tested", 0) or 0) for b in leaves.values()),
            calls=int(llm.get("calls", 0) or 0), cached=int(llm.get("cached", 0) or 0),
            failed=int(llm.get("failed", 0) or 0),
            cache_read_tokens=int((llm.get("usage") or {}).get("cache_read_tokens", 0) or 0),
            checks_pass=bool(checks.get("pass")),
            checks_failed=tuple(checks.get("failed") or ()),
            breaker_tripped=bool((llm.get("breaker") or {}).get("tripped")),
        )

    def coverage(self) -> str:
        checks = "pass" if self.checks_pass else f"FAIL ({', '.join(self.checks_failed)})"
        # Placed first: it changes what every other number on the line means.
        lead = "★ INCOMPLETE (breaker tripped) " if self.breaker_tripped else ""
        gen = f" (gen {self.generation})" if self.generation > 1 else ""
        return (f"{lead}{self.corpus}{gen}: {self.n_genres} genres / "
                f"{self.n_unassigned} unassigned / "
                f"leaves {self.n_accepted} accepted of {self.n_tested} tested / "
                f"calls {self.calls} ({self.cached} from cassette, {self.failed} failed, "
                f"{self.cache_read_tokens} prompt tokens from the provider cache) / "
                f"checks {checks} -> {self.path} {self.digest}")


@dataclass(frozen=True)
class DecideReport:
    """Stage 2, `--apply-reviews`. The two other modes decide nothing and write no artefact."""

    path: str
    digest: str
    n_decided: int
    n_declined: int
    by_source: Mapping[str, int]
    measurables_digest: str
    #: Human answers reused from the previous reading of a grown corpus. Rendered only when
    #: non-zero; counted inside `n_decided`, and `by_source` names it `operator_carried`.
    n_carried: int = 0

    @classmethod
    def build(cls, res: Mapping, measurables: Mapping) -> DecideReport:
        art = res["artefact"]
        return cls(path=str(art["path"]), digest=str(art["digest"])[:12],
                   n_decided=int(res["n_questions"]) - int(res["n_declined"]),
                   n_declined=int(res["n_declined"]), by_source=dict(res["by_source"] or {}),
                   measurables_digest=str(measurables["digest"])[:12],
                   n_carried=int(res.get("n_carried", 0) or 0))

    def coverage(self) -> str:
        carried = f" ({self.n_carried} carried forward)" if self.n_carried else ""
        return (f"decided {self.n_decided}{carried} / declined {self.n_declined} "
                f"({_counts(self.by_source)}) / signed against measurables "
                f"{self.measurables_digest} -> {self.path} {self.digest}")


@dataclass(frozen=True)
class AssembleReport:
    """Stage 3. The join, the name, and how many genres got a prompt of their own."""

    path: str
    digest: str
    name: str
    name_source: str
    n_actions: int
    n_empties: int
    n_prompts: int
    n_prompts_refused: int
    n_review_findings: int
    review_by_kind: Mapping[str, int] = field(default_factory=dict)
    checks_failed: tuple[str, ...] = ()

    @classmethod
    def build(cls, res: Mapping) -> AssembleReport:
        art = res["artefact"]
        return cls(path=str(art["path"]), digest=str(art["digest"])[:12], name=str(res["name"]),
                   name_source=str((art["content"].get("naming") or {}).get("source", "?")),
                   n_actions=int(res["n_actions"]), n_empties=int(res["n_empties"]),
                   n_prompts=int(res["n_prompts"]),
                   n_prompts_refused=int(res["n_prompts_refused"]),
                   n_review_findings=int(res["n_review_findings"]),
                   review_by_kind=dict(res["review_by_kind"] or {}),
                   checks_failed=tuple(res["checks_failed"] or ()))

    def coverage(self) -> str:
        # `carried FAIL` is on the line because it caps the emitted status two commands later.
        carried = (f" / carried FAIL ({', '.join(self.checks_failed)})"
                   if self.checks_failed else "")
        return (f"{self.name} ({self.name_source}): {self.n_actions} reconciliation action(s) / "
                f"{self.n_empties} empty leaf/leaves / prompts {self.n_prompts} written, "
                f"{self.n_prompts_refused} refused / genre-set review {self.n_review_findings} "
                f"finding(s){carried} -> {self.path} {self.digest}")


@dataclass(frozen=True)
class EmitReport:
    """Stage 4. The deliverable, its status, and whether the engine can read it back."""

    profile_path: str
    evidence_path: str
    manifest_path: str
    name: str
    version: str
    status: str
    n_status_reasons: int
    n_entity_types: int
    n_genres: int
    n_prompts: int
    n_prompts_missing: int
    round_trip_clean: bool
    n_defaulted_leaves: int
    n_prompt_leaves_dropped: int

    @classmethod
    def build(cls, res: Mapping) -> EmitReport:
        return cls(
            profile_path=str(res["profile_path"]), evidence_path=str(res["evidence_path"]),
            manifest_path=str(res["manifest_path"]), name=str(res["name"]),
            version=str(res["version"]), status=str(res["status"]),
            n_status_reasons=len(res["status_reasons"] or ()),
            n_entity_types=int(res["n_entity_types"]), n_genres=int(res["n_genres"]),
            n_prompts=int(res["n_prompts"]), n_prompts_missing=int(res["n_prompts_missing"]),
            round_trip_clean=bool(res["round_trip_clean"]),
            n_defaulted_leaves=len(res["defaulted_leaves"] or ()),
            n_prompt_leaves_dropped=len(res["prompt_leaves_not_yet_carried"] or ()),
        )

    def coverage(self) -> str:
        missing = (f", {self.n_prompts_missing} genre(s) with none" if self.n_prompts_missing
                   else "")
        return (f"{self.name}@{self.version} status {self.status}"
                f"{f' ({self.n_status_reasons} reason(s))' if self.n_status_reasons else ''} / "
                f"{self.n_entity_types} entity type(s), {self.n_genres} genre(s) / "
                f"prompts {self.n_prompts}{missing} / round trip "
                f"{'clean' if self.round_trip_clean else 'DIRTY'} / "
                f"{self.n_defaulted_leaves} defaulted, {self.n_prompt_leaves_dropped} dropped on "
                f"load -> {self.profile_path}")

    def paths(self) -> Sequence[str]:
        """The three files, for the line that follows `coverage()`."""
        return (self.profile_path, self.evidence_path, self.manifest_path)


# ============================================================== the narrative, one per stage
#
# stdout is the `coverage()` line (and, for Stage 4, the three paths). Everything else goes
# through `logging` at INFO or WARNING; `--verbose` sets the level in `ekg/cli.py`.


def report_measure(name: str, content: Mapping, art: Mapping) -> None:
    """Stage 1: one line on stdout; the per-leaf table, the budget and the checks in the log."""
    print(MeasureReport.build(name, content, art).coverage())
    leaves = content.get("leaves", {})
    eb = (content["grouping"] or {}).get("evidence_budget") or {}
    if eb:
        # Shows when the evidence cap truncated a genre, before the operator signs Stage 2. The
        # numbers are also in `grouping.evidence_budget`.
        share = eb.get("min_genre_share")
        floor = (f"{share:.1%} share = {eb['min_docs']} doc(s)" if share is not None
                 else f"min_docs={eb['min_docs']}")
        _log.info("evidence budget: %s labelled docs, floor %s, cap %s (binding: %s); "
                  "%s cluster(s) below the floor (%s doc(s) -> `?`), %s truncated by the cap "
                  "(%s doc(s) -> `?`)",
                  eb["n_labelled"], floor, eb["effective_cap"], eb["binding_constraint"],
                  eb["n_clusters_below_min_docs"], eb["docs_lost_below_min_docs"],
                  len(eb.get("clusters_truncated_by_cap") or []), eb.get("docs_lost_to_the_cap", 0))
        if eb.get("genres_underpowered_for_leak"):
            _log.info("%s genre(s) below the %s-doc leak-power threshold: a cue can sit in them "
                      "without its leak rate being testable (exempt from rejection, not admitted "
                      "by it). %s", len(eb["genres_underpowered_for_leak"]),
                      eb["leak_support_threshold"], eb.get("recommendation", ""))
    u = content["llm"].get("usage") or {}
    if u:
        # A cache-read prompt token is billed at a fraction of a fresh one.
        _log.info("tokens: %s fresh in, %s out, %s read from the provider cache, %s written to it",
                  u.get("input_tokens", 0), u.get("output_tokens", 0),
                  u.get("cache_read_tokens", 0), u.get("cache_creation_tokens", 0))
    if (content["llm"].get("breaker") or {}).get("tripped"):
        b = content["llm"]["breaker"]
        # Warning, so it appears without `--verbose`: says how incomplete the run is.
        _log.warning("BREAKER TRIPPED: %s consecutive failures, %s call(s) never attempted. This "
                     "artefact records a FAILED run — do not compare its digest against a "
                     "complete one.", b["limit"], b["calls_short_circuited"])
    _log.info("leaf                              outcome         accepted/tested")
    for leaf_id in sorted(leaves):
        b = leaves[leaf_id]
        _log.info("%-33s %-15s %s/%s", leaf_id, b["outcome"],
                  b.get("n_accepted", 0), b.get("n_tested", 0))
    for cid, c in sorted(((content.get("checks") or {}).get("checks") or {}).items()):
        _log.info("%s %s: %s", "ok " if c["pass"] else "no ", cid, c["question"])


def report_decide_queue(res: Mapping, out) -> None:
    """Stage 2, `--review`.

    The queue is this command's output, so it goes to stdout, as `harmonize --review` lists
    rows. Every question is listed (each is a policy decision), one line each; the detail is
    in `questions.json`.
    """
    print(f"{res['n_questions']} question(s) to decide, {res['questions_path']}")
    for q in res["questions"]:
        rec = q.get("recommendation")
        print(f"  {q['id']:<34} [{q['kind']}] {str(q['prompt']).splitlines()[0]}"
              + (f"  recommended: {rec}" if rec else ""))
    print(f"  nothing decided; next: --export-reviews {out}")


def report_assemble(res: Mapping) -> None:
    """Stage 3: the line, then the per-genre prompt outcomes and the genre-set review."""
    print(AssembleReport.build(res).coverage())
    for gname, why in res["prompts_refused"].items():
        # Warning, so it appears without `--verbose`: a genre with no prompt of its own changes
        # what the extractor is told, and `coverage()` only counts it.
        _log.warning("%s: no prompt in the profile (%s)", gname, "; ".join(why)[:200])
    for gname, note in res["prompts_long"].items():
        # A note, not a refusal (see `stage3.length_report`): the prompt is in the profile and
        # a reviewer may shorten it by hand.
        _log.info("%s: long but kept — %s", gname, note)
    for gname, note in res["prompts_schema_shaped"].items():
        # Same standing as length: the engine's layering guard (`stage3.schema_shaped_report`)
        # over generated text, so a reviewer can reword a field label copied from the documents.
        _log.info("%s: %s", gname, note)
    review = res["artefact"]["content"]["genre_set_review"]
    if review["attempted"]:
        _log.info("genre-set review: %s finding(s) %s — reported, nothing applied",
                  res["n_review_findings"], res["review_by_kind"] or "")
        # Only `high` findings are logged item by item; the rest are in the handoff under
        # `genre_set_review`.
        for row in review["findings"]:
            if row["severity"] == "high":
                _log.info("? [%s] %s", row["kind"], row["finding"][:180])
        if review["n_findings"] > sum(1 for r in review["findings"] if r["severity"] == "high"):
            _log.info("(the rest are in the handoff under `genre_set_review`)")
    if res["checks_failed"]:
        _log.warning("carried forward: Stage 1 checks failed (%s) — Stage 4 will cap the status "
                     "to `draft` because of it", ", ".join(res["checks_failed"]))


def report_emit(res: Mapping) -> None:
    """Stage 4: the line, the three paths, then what the manifest measured about them."""
    report = EmitReport.build(res)
    print(report.coverage())
    # The prompts are in the profile file, so the handover is these three files.
    print("  " + " ".join(report.paths()[1:]))
    for reason in res["status_reasons"]:
        # Warning: a capped status decides whether the profile may be bound, and `coverage()`
        # only counts the reasons.
        _log.warning("status reason: %s", reason)
    if res["n_prompts_missing"]:
        _log.info("%s genre(s) carry NO prompt, so whoever reads this falls back — see "
                  "`extract_prompts` in the manifest", res["n_prompts_missing"])
    if res["n_prompts"] or res["generic_prompt_chars"]:
        _log.info("prompts in the profile: %s genre prompt(s) + `extract_prompt_generic` "
                  "(%s chars); covered by `version`",
                  res["n_prompts"], res["generic_prompt_chars"])
    if res["defaulted_leaves"]:
        # Leaves the file deliberately does not set, so the engine's default governs them. The
        # engine values are in the manifest's `round_trip.defaulted`.
        _log.info("%s leaf/leaves left to the engine's defaults: %s",
                  len(res["defaulted_leaves"]), ", ".join(res["defaulted_leaves"]))
    if res["prompt_leaves_not_yet_carried"]:
        # The text is in the file but `extra="ignore"` drops it on load because `GenreSpec` has
        # no such field in this checkout; "round trip clean" does not mean the engine got it.
        _log.info("%s prompt key(s) are in the file and DROPPED on load (`extra=\"ignore\"`; the "
                  "engine declares no such field yet) — see `round_trip.not_yet_carried`",
                  len(res["prompt_leaves_not_yet_carried"]))
    # Quote the manifest's measured `limits` rather than restating the claims here.
    _log.info("binding: %s", _headline(res["limits"], "Binding: "))
    _log.info("prompts: %s", _headline(res["limits"], "The extraction prompts: "))


def _headline(limits, prefix: str) -> str:
    """The first sentence of the `limits` entry starting with `prefix`.

    Shows what the manifest measured without keeping a second copy of the claim here. A
    missing entry is reported as absent.
    """
    for entry in limits:
        if entry.startswith(prefix):
            rest = entry[len(prefix):]
            head = rest.split(". ", 1)[0]
            return head if head.endswith(".") else head + "."
    return "not stated in this manifest"
