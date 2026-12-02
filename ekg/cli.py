"""sagekg: build and query a provenance-traced knowledge base from a document corpus.

Every pipeline stage (decode, profile, ingest, resolve, harmonize, claims, generate, lint)
is a subcommand scoped to one project, and `run` chains them in order; `query` answers
questions from the built store. Stages call the `claude` CLI for LLM work (per-stage model
via `EKG_MODEL_<STAGE>`, gateway via `$CLAUDE_SETTINGS`).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from .orchestrate import (
    Project,
    run_claims,
    run_generate,
    run_harmonize,
    run_decode,
    run_ingest,
    run_resolve,
)
from .orchestrate.errors import UsageError


_log = logging.getLogger(__name__)


def _settings() -> str | None:
    return os.environ.get("CLAUDE_SETTINGS")


_REVIEW_CONF = {"high", "medium", "low"}


def _parse_review_args(tokens: list[str]) -> tuple[int, str | None]:
    """Parse `--review [N] [conf]` tokens into (limit, confidence-filter). Order-insensitive:
    a numeric token is N (default 10), a high|medium|low token is the confidence filter.
    Unknown tokens raise."""
    n, conf = 10, None
    for t in tokens:
        tl = t.lower()
        if t.isdigit():
            n = int(t)
        elif tl in _REVIEW_CONF:
            conf = tl
        else:
            raise UsageError(f"--review: unexpected argument {t!r} (use N and/or high|medium|low)")
    return n, conf


def _paths_file_regex(path: str) -> str:
    """`--filter @FILE`: a regex matching exactly the corpus-relative paths listed in FILE, one
    per line (blank lines and lines starting with `#` are ignored). A list of a few hundred
    paths does not fit in one command-line argument."""
    import re
    from pathlib import Path

    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    paths = [ln for ln in lines if ln and not ln.startswith("#")]
    if not paths:
        raise SystemExit(f"--filter @{path}: the file lists no paths")
    return "^(?:" + "|".join(re.escape(p) for p in paths) + ")$"


def _discover(project, pattern, limit=None, exclude=None):
    """Resolve the corpus file list, honouring optional --filter (keep) and --exclude (drop)
    regexes and a --limit cap, and report the counts."""
    from .orchestrate.drivers import discover

    if pattern is not None and pattern.startswith("@"):
        pattern = _paths_file_regex(pattern[1:])
    paths = discover(project.sources_dir, pattern=pattern, exclude=exclude)
    if pattern is not None:
        print(f"filter {pattern!r}: {len(paths)} matching files")
    if exclude is not None:
        print(f"exclude {exclude!r} applied ({len(paths)} files remain)")
    if limit is not None and len(paths) > limit:
        print(f"limit {limit}: ingesting the first {limit} of {len(paths)} (the rest are skipped this run)")
        paths = paths[:limit]
    return paths


def _cmd_ingest(args) -> int:
    from .classify import LlmGenreClassifier
    from .temporal.judge import LlmDateJudge
    from .extract import ClaudeExtractLLM

    project = Project.load(args.project)
    report = run_ingest(
        project,
        _discover(project, args.filter, args.limit, exclude=args.exclude),
        extract_llm=ClaudeExtractLLM(settings=_settings()),
        genre_llm=LlmGenreClassifier(settings=_settings()),
        date_judge=LlmDateJudge(settings=_settings()),
        workers=args.workers,
        llm_retry=args.llm_retry,
        run_label=args.run_label,
        rebind=not args.no_rebind,
        rebuild=args.rebuild,
    )
    print(f"ingest: {report.coverage()}")
    return _finish(args, ("ingest", report))


def _entity_ids(args) -> list[str] | None:
    """`--entity-ids`: `ID[,ID...]`, or `@FILE` with one id per line. None when not given."""
    raw = getattr(args, "entity_ids", None)
    if not raw:
        return None
    if getattr(args, "rebuild", False):
        from .orchestrate.errors import ConfigurationError

        raise UsageError("--rebuild resets the whole stage; it cannot be combined with "
                                 "--entity-ids")
    return _id_list(raw)


def _id_list(raw: str) -> list[str]:
    """`ID[,ID...]`, or `@FILE` with one id per line: the ids, in order, without repeats."""
    if raw.startswith("@"):
        text = Path(raw[1:]).expanduser().read_text(encoding="utf-8")
        ids = [line.strip() for line in text.splitlines()]
    else:
        ids = [part.strip() for part in raw.split(",")]
    return list(dict.fromkeys(i for i in ids if i))


def _finish(args, *stages) -> int:
    """Record each `(stage, report)` for `--result-json` and return the exit code:
    `EXIT_ABORTED` if the systemic-failure breaker stopped any of them, else `EXIT_OK`.
    Quarantined documents and failed units do not change the code; they are in the report."""
    from .orchestrate.errors import EXIT_ABORTED, EXIT_OK

    recorded = getattr(args, "_results", None)
    if recorded is not None:
        recorded[:] = list(stages)
    return EXIT_ABORTED if any(getattr(r, "aborted", False) for _, r in stages) else EXIT_OK


def _cmd_decode(args) -> int:
    """`decode`: read the corpus and commit each doc's text. No LLM, no profile, no notes.

    Uses the same `run_decode` as `run --through decode`. `--out` sets the destination,
    defaulting to `<data_dir>/decoded_text/md/` (`--to-txt`: `.../txt/`); the store records it
    for later stages.
    """
    project = Project.load(args.project)
    if _decode_review(args, project):          # a review invocation decodes nothing
        return 0
    report = run_decode(
        project,
        _discover(project, args.filter, args.limit, exclude=args.exclude),
        out=args.out,
        workers=args.workers,
        use_ocr=not args.no_ocr,
        decode_timeout=args.decode_timeout,
        run_label=args.run_label,
        rebind=not args.no_rebind,
        to_txt=args.to_txt,
        rebuild=args.rebuild,
    )
    print(f"decode: {report.coverage()}")
    return _finish(args, ("decode", report))


def _cmd_profile(args) -> int:
    """`profile`: measure a domain profile for a project that has none.

    Calls `_ensure_profile(terminal=True)`, the same call `run --through profile` makes: it
    resumes from whatever artefact exists and stops at the expert gate with exit 0.
    """
    _ensure_profile(args, Project.load(args.project), terminal=True)
    return 0


def _cmd_resolve(args) -> int:
    from .resolve import ClaudeAdjudicator

    project = Project.load(args.project)
    if args.answers:
        return _resolve_answers(args, project)
    if args.apply or args.entities_out:
        from .orchestrate.errors import ConfigurationError

        raise UsageError("resolve: --apply and --entities-out go with --answers")
    report = run_resolve(project, adjudicator=ClaudeAdjudicator(settings=_settings()),
                         allow_missing_vocab=args.allow_missing_vocab,
                         workers=args.workers, run_label=args.run_label, rebuild=args.rebuild,
                         entity_ids=_entity_ids(args))
    print(f"resolve: {report.coverage()}")
    return _finish(args, ("resolve", report))


def _resolve_answers(args, project) -> int:
    """`resolve --answers F`: link the mentions a person's answer file names. Without `--apply` it
    prints what each row would do and changes nothing; the store is then opened read-only. Exits
    1 when any row is refused; the other rows still apply. A `from_id` left with no notes loses
    its claims and page, as after `--entity-ids`."""
    from .orchestrate.drivers import _default_vocabularies, _sweep_named_entities
    from .orchestrate.errors import ConfigurationError
    from .resolve.manual import UNLINKED, apply_answers, plan_answers, read_answer_file
    from .store.sqlite_store import SqliteStore

    if args.rebuild or args.entity_ids:
        raise UsageError("resolve: --answers runs on its own, not with --rebuild or "
                                 "--entity-ids")
    try:
        requests = read_answer_file(args.answers)
    except ValueError as exc:
        raise ConfigurationError(f"resolve: {exc}") from exc
    vocabularies: dict | None = None

    def vocabulary(entity_type):
        nonlocal vocabularies
        if vocabularies is None:              # loaded only when a to_id is not an entity yet
            vocabularies = _default_vocabularies(project)
        return vocabularies.get(entity_type)

    store = project.open_store() if args.apply else SqliteStore.open_read_only(str(project.store_path))
    rep = plan_answers(store, requests, entity_types=set(project.profile.entity_types),
                       vocabulary=vocabulary)
    print(f"manual answers: {len(requests)} row(s) from {args.answers}")
    for p in rep.plans:
        r = p.request
        if p.refusal:
            print(f"  line {r.line}: REFUSED {r.entity_type} {r.surface!r}: {p.refusal}")
            continue
        source = "unlinked" if r.from_id == UNLINKED else r.from_id
        new = " (new entity)" if p.creates else ""
        print(f"  line {r.line}: {r.entity_type} {r.surface!r}: {source} -> {p.target_name!r} "
              f"({p.target_id}){new}")
        print(f"      {len(p.refs)} mention(s) in {p.documents} document(s) move; reason: {r.reason}")
    counts = f"{rep.mentions} mention(s) · refused {rep.refused}"
    if not args.apply:
        print(f"would apply {rep.applied} row(s) · {counts}")
        print("dry run: nothing changed; add --apply to link")
        return 1 if rep.refused else 0
    n = apply_answers(store, rep)
    emptied = _sweep_named_entities(store, rep.sources)
    print(f"applied {n} row(s) · {counts} · entities left with no notes {emptied}")
    changed = list(dict.fromkeys([*rep.targets, *rep.sources]))
    if changed:
        ids = ",".join(changed)
        if args.entities_out:
            Path(args.entities_out).write_text("\n".join(changed) + "\n", encoding="utf-8")
            ids = f"@{args.entities_out}"
        print("answers do not rerun claims or pages; run "
              f"`sagekg claims --project {args.project} --entity-ids {ids}`, then "
              f"`sagekg generate --project {args.project} --entity-ids {ids}`")
    return 1 if rep.refused else 0


def _cmd_claims(args) -> int:
    from .claims import ClaudeClaimJudge

    project = Project.load(args.project)
    report = run_claims(project, judge=ClaudeClaimJudge(settings=_settings()),
                        entity_ids=_entity_ids(args), workers=args.workers,
                        run_label=args.run_label, rebuild=args.rebuild)
    print(f"claims: {report.coverage()}")
    return _finish(args, ("claims", report))


def _cmd_generate(args) -> int:
    from .generate import ClaudePageLLM

    project = Project.load(args.project)
    report = run_generate(project, page_llm=ClaudePageLLM(settings=_settings()),
                          entity_ids=_entity_ids(args), workers=args.workers,
                          run_label=args.run_label, rebuild=args.rebuild)
    print(f"generate: {report.coverage()}")
    return _finish(args, ("generate", report))


def _cmd_export(args) -> int:
    from .generate import export_markdown

    project = Project.load(args.project)
    n = export_markdown(project.open_store(), args.out)
    print(f"exported {n} pages to {args.out}")
    return _finish(args, ("export", {"pages": n, "out": str(args.out)}))


#: Flags that make a stage command work its review queue (or, on `harmonize`, a manual merge)
#: instead of running the stage.
_REVIEW_FLAGS = ("review", "export_reviews", "apply_reviews", "approve", "reject", "merge_file", "merge")


def _preflight_stages(args) -> list[str]:
    """The stages a command is about to run, for the preflight check; [] when it runs none."""
    st = args.stage
    if st == "run":
        last = args.through
        return list(_RUN_STAGES[:_RUN_STAGES.index(last) + 1]) if last in _RUN_STAGES else []
    if st not in _RUN_STAGES:
        return []
    if st != "profile" and any(getattr(args, k, None) not in (None, False) for k in _REVIEW_FLAGS):
        return []
    return [st]


def _run_preflight(args, stages: list[str]) -> None:
    """Stop before any work if the run is missing something it needs; warnings go to stderr."""
    from .orchestrate import preflight as pf

    findings = pf.preflight(
        Project.load(args.project), stages,
        ocr=not getattr(args, "no_ocr", False),
        allow_missing_vocab=getattr(args, "allow_missing_vocab", False),
        harmonize_llm=not getattr(args, "no_llm", False))
    if any(f.level == "error" for f in findings):
        from .orchestrate.errors import ConfigurationError

        raise ConfigurationError("preflight: the run cannot start\n"
                         + pf.format_findings(findings, show_ok=False)
                         + "\nfix these (`sagekg check --project " + args.project + "` re-checks), "
                         "or pass --no-preflight")
    for f in findings:
        if f.level == "warning":
            print(f"preflight warning: {f.check}: {f.message}", file=sys.stderr)
    _log.info("preflight: %d check(s) passed for %s", len(findings), ", ".join(stages))


def _auto_report(args, *, interpret: bool = True) -> None:
    """Rewrite `report.html` beside the store after a command that ran stages, with the Contents
    tab's model-written reading once resolve has run. A report that cannot be written is logged,
    never raised: the run's own result stands."""
    from .report import write_report

    try:
        project = Project.load(args.project)
        if not project.store_path.is_file():
            return
        profile = project.profile if project.profile_bound else None
        out = write_report(project.store_path, project.store_path.parent / "report.html",
                           name=project.name, profile=profile, interpret=interpret)
        print(f"report: {out}")
    except Exception as exc:  # noqa: BLE001 — a report must never fail the run
        _log.warning("report: not written (%s)", exc)


def _cmd_check(args) -> int:
    """`check`: list what a run through `--through` needs and whether each is in place."""
    from .orchestrate import preflight as pf

    last = args.through
    stages = list(_RUN_STAGES[:_RUN_STAGES.index(last) + 1])
    findings = pf.preflight(Project.load(args.project), stages, ocr=not args.no_ocr,
                            allow_missing_vocab=args.allow_missing_vocab,
                            models=not args.no_model_check)
    print(f"check: project '{args.project}', stages {stages[0]} → {stages[-1]}")
    print(pf.format_findings(findings, show_ok=True))
    return 1 if any(f.level == "error" for f in findings) else 0


def _cmd_vocab(args) -> int:
    """`vocab list | fetch | check`: the built-in vocabularies, fetching them into a folder, and
    checking a CSV."""
    from .orchestrate.drivers import _VOCAB_CONFIG
    from .profiles import get_profile, list_profiles, load_profile
    from .resolve.loader import load_config

    configs = {c.name: c for c in load_config(_VOCAB_CONFIG)}
    folder = args.out or os.environ.get("EKG_VOCAB_DIR")
    if args.vocab_action == "list":
        used: dict[str, list[str]] = {n: [] for n in configs}
        for prof in list_profiles():
            for b in get_profile(prof).resolvers:
                if b.vocabulary.lower() in used and not b.is_alias:
                    used[b.vocabulary.lower()].append(f"{prof} ({b.entity_type})")
        print(f"built-in vocabularies (folder: {folder or 'EKG_VOCAB_DIR not set'})")
        for kind, title in (("vocabulary", "resolver vocabularies"),
                            ("document_types", "document-type catalogues (read by `sagekg profile "
                                               "--doc-types`)")):
            print(f" {title}")
            for n, c in configs.items():
                if c.kind != kind:
                    continue
                here = folder and (Path(folder) / c.source).is_file()
                users = (f"used by: {', '.join(used[n]) or '-'}" if kind == "vocabulary" else "")
                print(f"  {'✓' if here else '·'} {n:<21} {c.source:<26} {users}".rstrip())
                print(f"    {'':<21} source: {(c.fetch or {}).get('home', '-')}, "
                      f"{(c.fetch or {}).get('size', '')}")
        print("fetch with: sagekg vocab fetch <name> … (or --all, or --for-profile <profile>)")
        return 0
    if args.vocab_action == "check":
        from .resolve.check import check_catalogue

        rc = 0
        for f in args.files:
            path = Path(f) if Path(f).is_file() or not folder else Path(folder) / f
            problems, n = check_catalogue(path)
            print(f"{path}: {n} entries, " + (f"{len(problems)} problem(s)" if problems else "ok"))
            for prob in problems:
                print(f"  - {prob}")
            rc = rc or (1 if problems else 0)
        return rc
    names = [n.lower() for n in args.names]
    if args.all:
        names = [n for n, c in configs.items() if c.fetch]
    if args.for_profile:
        prof = (load_profile(args.for_profile) if args.for_profile.endswith(".json")
                else get_profile(args.for_profile))
        names += [b.vocabulary.lower() for b in prof.resolvers
                  if b.vocabulary.lower() in configs and not b.is_alias]
    names = list(dict.fromkeys(names))
    unknown = [n for n in names if n not in configs]
    if unknown or not names:
        raise SystemExit(f"vocab fetch: name built-ins from: {', '.join(configs)}"
                         + (f" (unknown: {', '.join(unknown)})" if unknown else ""))
    if not folder:
        raise SystemExit("vocab fetch: set EKG_VOCAB_DIR in .env, or pass --out DIR")
    from .resolve.fetch import fetch

    for n in names:
        c = configs[n]
        if n == "chembl":
            print("warning: chembl downloads ChEMBL's full release, "
                  f"{(c.fetch or {}).get('size', 'several GB')}", file=sys.stderr)
        print(f"vocab: fetching {n} ({(c.fetch or {}).get('size', '')}) …", flush=True)
        dest = fetch(n, c, Path(folder))
        print(f"vocab: {n} → {dest}")
    return 0


def _cmd_report(args) -> int:
    """`report`: one HTML page showing what is inside a store, stage by stage. Read-only."""
    from .report import write_report

    if not args.project and not args.store:
        raise UsageError("report: name a --project, or a --store file (e.g. a build's snapshot)")
    profile = None
    if args.store:
        store_path = Path(args.store)
    else:
        project = Project.load(args.project)
        store_path = project.store_path
        if project.profile_bound:
            profile = project.profile
    out = Path(args.out) if args.out else store_path.parent / "report.html"
    write_report(store_path, out, name=args.project, profile=profile, prices_file=args.prices,
                 interpret=args.interpret)
    print(f"report: {out}")
    return 0


def _cmd_inventory(args) -> int:
    """`inventory`: what is under a source folder (files, sizes, types, dates and decode status per
    folder), as an interactive HTML page. Metadata only: no file is opened, no model call. With
    `--project` the corpus is the project's (a folder or a remote corpus, listed without download);
    `--decode-status` reads what decode recorded from the project's store, read-only."""
    from datetime import datetime, timezone

    from .decode.provider import is_remote
    from .inventory import write_inventory

    store = None
    if args.project:
        if args.source:
            raise UsageError("inventory: give SOURCE or --project, not both")
        project = Project.load(args.project)
        src = project.sources_dir
        if args.decode_status:
            store = project.store_path
            if not store.is_file():
                raise SystemExit(f"inventory: --decode-status needs the project's store, and "
                                 f"{store} does not exist (run `sagekg decode` first)")
    elif args.decode_status:
        raise UsageError("inventory: --decode-status needs --project (its store holds the status)")
    elif not args.source:
        raise UsageError("inventory: give SOURCE or --project")
    else:
        src = Path(args.source).resolve()
    if not is_remote(src) and not Path(src).is_dir():
        raise SystemExit(f"inventory: not a folder: {src}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    label = args.name or args.project or Path(src).name or "root"
    out_dir = Path(args.out) if args.out else Path.cwd() / f"inventory_{label}_{stamp}"
    page, text = write_inventory(src, out_dir, files_per_dir=args.files_per_dir, excludes=args.exclude,
                                 name=args.name or args.project, store=store)
    print(text)
    print(f"inventory: {page}")
    return 0


def _cmd_lint(args) -> int:
    """`lint`: sweep, then repair, with the same LLM judge and page writer `run --through lint`
    uses, so a standalone lint never swaps LLM prose for bullet pages."""
    from .claims import ClaudeClaimJudge
    from .extract import ClaudeExtractLLM
    from .generate import ClaudePageLLM
    from .lint import run_lint

    project = Project.load(args.project)
    s = _settings()
    # The coverage residue (up to 40 source passages) goes to the log, worst first; stdout
    # keeps only the counts.
    from .orchestrate.drivers import _default_run_label

    report = run_lint(project, judge=ClaudeClaimJudge(settings=s), page_llm=ClaudePageLLM(settings=s),
                      workers=args.workers, run_label=args.run_label or _default_run_label(),
                      names_llm=ClaudeExtractLLM(settings=s))
    print(f"lint: {report.coverage()}")
    return _finish(args, ("lint", report))


def _cmd_harmonize(args) -> int:
    from .harmonize import (
        HarmonizeLLM, apply_reviews, approve_review, export_reviews,
        list_review_items, reject_review,
    )

    project = Project.load(args.project)
    # The review path checks the same guard a harmonize run does, including the profile's
    # declared oppositions; without a bound profile only the universal signals apply.
    pairs = tuple(project.profile.guard_token_pairs) if project.profile_bound else ()
    # ...and reads vocabulary ids as the run does (`grounding_identity_for`), or a vetoed merge
    # could look un-vetoed here and be skipped as auto-applied.
    identity = None
    if project.profile_bound and any(getattr(args, k, None) not in (None, False) for k in (
            "review", "export_reviews", "apply_reviews", "approve", "merge_file", "merge")):
        from .orchestrate.drivers import grounding_identity_for
        identity = grounding_identity_for(project)
    if not project.profile_bound and any(
            getattr(args, k, None) not in (None, False) for k in ("review", "export_reviews",
                                                                  "apply_reviews", "approve",
                                                                  "merge_file", "merge")):
        print("harmonize: no profile bound; the review uses the universal guard only "
              f"(set EKG_PROJECT_{args.project.upper()}_PROFILE)", file=sys.stderr)

    # --merge-file / --merge: merge the entities a person names (dry run unless --apply).
    if args.merge_file or args.merge:
        if args.dry_run:
            from .orchestrate.errors import ConfigurationError

            raise UsageError("harmonize: --merge-file and --merge are a dry run unless "
                                     "--apply; --dry-run does not go with them")
        return _manual_merge(args, project, pairs, identity)
    if args.reason or args.override_veto or args.survivors_out or args.apply:
        from .orchestrate.errors import ConfigurationError

        raise UsageError("harmonize: --apply, --reason, --override-veto and --survivors-out "
                                 "go with --merge or --merge-file (the stage merges by default; "
                                 "--dry-run proposes only)")

    # --review [N] [conf]: read-only listing of the persisted needs_review queue (no LLM).
    # Default N=10; --export-reviews gives all. args.review is None when absent, [] when bare,
    # else a list of tokens.
    if args.review is not None:
        n, conf = _parse_review_args(args.review)
        items = list_review_items(project.open_store(), status="pending",
                                  guard_token_pairs=pairs, identity=identity)  # already sorted
        total = len(items)
        if conf:
            items = [it for it in items if it.confidence.lower() == conf]
        eligible = len(items)
        shown = items[:n]
        hdr = f"pending review items: {total}"
        if conf:
            hdr += f" ({eligible} at confidence={conf})"
        print(hdr)
        for it in shown:
            names = " + ".join(it.merge_names) or " + ".join(it.merge_ids)
            flags = f" [guard: {','.join(it.blocked_by_guard)}]" if it.blocked_by_guard else ""
            print(f"  [{it.entity_type}] merge {names!r} -> {it.survivor_name!r} "
                  f"({it.confidence}){flags}")
            print(f"      RECOMMEND: {it.recommendation} — {it.recommendation_note}")
            print(f"      key={it.cluster_key}")
            print(f"      reason: {it.reason}")            # full reason (no truncation)
        if len(shown) < eligible:
            print(f"  … showing {len(shown)} of {eligible} pending — raise N "
                  f"(e.g. --review {eligible}{' ' + conf if conf else ''}) "
                  f"or use --export-reviews FILE for the whole queue")
        return 0

    # --approve / --reject: a human ratifies a deferred cluster. These are store edits only;
    # re-run `sagekg lint` or `sagekg claims` afterward and the merged survivor recomputes.
    if args.approve:
        n = approve_review(project.open_store(), args.approve, guard_token_pairs=pairs,
                           identity=identity)
        print(f"approved {args.approve}: {n} merge(s) applied. "
              f"Run `sagekg claims --project {args.project}`, then `sagekg generate --project "
              f"{args.project}`, to rebuild the survivor's claims and page.")
        return 0
    if args.reject:
        ok = reject_review(project.open_store(), args.reject)
        print(f"rejected {args.reject}: {'recorded' if ok else 'unknown cluster_key'} "
              f"(kept separate; will re-ask only if the cluster content changes).")
        return 0

    # --export-reviews / --apply-reviews: batch review workflow.
    if args.export_reviews:
        n = export_reviews(project.open_store(), args.export_reviews, guard_token_pairs=pairs,
                           identity=identity)
        print(f"exported {n} pending review item(s) -> {args.export_reviews} "
              f"(edit the 'decision' column: approve|reject|skip, then --apply-reviews)")
        return 0
    if args.apply_reviews:
        r = apply_reviews(project.open_store(), args.apply_reviews, guard_token_pairs=pairs,
                          identity=identity)
        line = (f"applied {args.apply_reviews}: approved {r.approved} ({r.merged} entities merged) "
                f"· rejected {r.rejected} · skipped {r.skipped} · warnings {len(r.warnings)}")
        if r.already_applied:  # benign multi-merge sibling rows: info, not a warning
            line += (f"\n  (info: {r.already_applied} row(s) already applied via their cluster — "
                     f"the queue lists one row per merge; multi-merge clusters share a key)")
        if r.partial_clusters:
            line += (f"\n  ({r.partial_clusters} cluster(s) had rows decided differently: only their "
                     f"approved rows merged; {r.pending_in_partial} of their rows stay pending)")
        print(line)
        for w in r.warnings:
            print(f"  ! {w}")
        return 0

    llm = None if args.no_llm else HarmonizeLLM(settings=_settings())
    # The stage merges the high-confidence, un-vetoed clusters, as `run` does; `--dry-run` (and
    # `--no-llm`, which decides nothing) proposes only.
    report = run_harmonize(
        project, llm=llm, apply=not (args.dry_run or args.no_llm), workers=args.workers,
        run_label=args.run_label, rebuild=args.rebuild,
    )
    print(f"harmonize: {report.coverage()}" + ("  (dry run: nothing merged)" if args.dry_run else ""))
    if args.proposals_out:
        Path(args.proposals_out).write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"proposals: {args.proposals_out}")
    return _finish(args, ("harmonize", report))


def _manual_merge(args, project, pairs, identity) -> int:
    """`harmonize --merge-file F` / `--merge KEEP=ID[,ID...] --reason TEXT`: merge the entities a
    person names. Without `--apply` it prints what each row would do and changes nothing; the
    store is then opened read-only, so an older store is not migrated either. Exits 1 when any
    row is refused; the other rows still merge."""
    from .harmonize import ManualMerge, apply_manual_merges, plan_manual_merges, read_merge_file
    from .orchestrate.drivers import _default_run_label
    from .orchestrate.errors import ConfigurationError
    from .store.sqlite_store import SqliteStore

    if args.merge_file and args.merge:
        raise UsageError("harmonize: give --merge-file or --merge, not both")
    if args.merge_file and (args.reason or args.override_veto):
        raise UsageError("harmonize: with --merge-file, the reason and override_veto are "
                                 "columns of the file")
    if args.merge:
        keep, _, rest = args.merge.partition("=")
        losers = [m.strip() for m in rest.split(",") if m.strip()]
        if not keep.strip() or not losers or not (args.reason or "").strip():
            raise UsageError("harmonize: --merge takes KEEP_ID=MERGE_ID[,MERGE_ID...] and "
                                     "needs --reason TEXT")
        requests = [ManualMerge(keep_id=keep.strip(), merge_id=m, reason=args.reason.strip(),
                                override_veto=args.override_veto) for m in losers]
        source = "--merge"
    else:
        try:
            requests = read_merge_file(args.merge_file)
        except ValueError as exc:
            raise ConfigurationError(f"harmonize: {exc}") from exc
        source = args.merge_file
    store = project.open_store() if args.apply else SqliteStore.open_read_only(str(project.store_path))
    rep = plan_manual_merges(store, requests, guard_token_pairs=pairs, identity=identity)
    print(f"manual merge: {len(requests)} request(s) from {source}")
    for p in rep.plans:
        r = p.request
        where = f"line {r.line}" if r.line else "--merge"
        if p.refusal:
            print(f"  {where}: REFUSED {r.merge_id or '-'} -> {r.keep_id or '-'}: {p.refusal}")
            continue
        if p.already_merged:
            print(f"  {where}: {r.merge_id} is already merged into {r.keep_id} ({p.keep_name!r})")
            continue
        flags = f" [guard: {p.veto}, overridden]" if p.veto else ""
        print(f"  {where}: merge {p.merge_name!r} ({r.merge_id}) -> keep {p.keep_name!r} ({r.keep_id}), "
              f"{p.keep_type}{flags}")
        print(f"      {p.mentions} mention(s) move; aliases added: {', '.join(p.added_aliases) or '-'}; "
              f"pages removed: {', '.join(p.removed_pages) or '-'}")
        print(f"      reason: {r.reason}")
    counts = f"refused {rep.refused} · already merged {rep.already_merged}"
    if not args.apply:
        print(f"would merge {rep.merged} · {counts}")
        print("dry run: nothing changed; add --apply to merge")
        return 1 if rep.refused else 0
    n = apply_manual_merges(store, rep, run_label=args.run_label or _default_run_label())
    print(f"merged {n} · {counts}")
    if rep.survivors:
        ids = ",".join(rep.survivors)
        if args.survivors_out:
            Path(args.survivors_out).write_text("\n".join(rep.survivors) + "\n", encoding="utf-8")
            ids = f"@{args.survivors_out}"
        print(f"surviving entities: {','.join(rep.survivors)}")
        print("a merge does not rerun claims or pages; run "
              f"`sagekg claims --project {args.project} --entity-ids {ids}`, then "
              f"`sagekg generate --project {args.project} --entity-ids {ids}`")
    return 1 if rep.refused else 0


def _decode_review(args, project, *, always: bool = False) -> bool:
    """The decode-quality review queue: list / export / apply, read-only by default.

    The queue holds the docs decode could not turn into trustworthy text. Returns True when the
    invocation was a review, so the caller does not decode; `always` is set by the deprecated
    `gigo` verb, whose bare form lists the queue.
    """
    from .gigo import apply_reviews, export_reviews, list_quarantined

    if args.export_reviews:
        n = export_reviews(project.open_store(), args.export_reviews)
        print(f"exported {n} decode-quality review item(s) -> {args.export_reviews} "
              f"(edit the 'decision' column: keep|drop|reprocess, then --apply-reviews)")
        return True
    if args.apply_reviews:
        r = apply_reviews(project.open_store(), args.apply_reviews)
        print(f"applied {args.apply_reviews}: {r.summary()}")
        for w in r.warnings:
            print(f"  ! {w}")
        return True
    if args.review is None and not always:
        return False

    # The pending quarantine queue (read-only). `--review [N]` adds a per-item peek;
    # otherwise only the reason-count summary.
    items = list_quarantined(project.open_store())
    print(f"decode review-needed: {len(items)}")
    from collections import Counter
    reasons = Counter(j.reason or "?" for j in items)
    for reason, c in reasons.most_common():
        print(f"  {reason}: {c}")
    if args.review is not None and items:
        n = args.review
        print(f"  --- first {min(n, len(items))} of {len(items)} (doc_id · reason · detail) ---")
        for j in items[:n]:
            print(f"  {j.doc_id}  {j.reason or '?'}  {(j.error or '')[:80]}")
        if len(items) > n:
            print(f"  … {len(items) - n} more (use --review {len(items)} "
                  f"or --export-reviews FILE for all)")
    if items:
        print("  (use --export-reviews FILE to review, then --apply-reviews FILE)")
    return True


def _cmd_rebind(args) -> int:
    """`rebind`: the identity-moved check, and its review queue.

    Bare, it lists what the check would do over the corpus and changes nothing; with `--apply` it
    does it (the same call `decode` and `ingest` make first), so a reorganized corpus can be settled
    before decoding. With a review flag it works the queue of candidates the check would not decide
    on its own; `--apply-reviews` is itself the decision. Not a `--through` stage."""
    from .decode import artefact
    import sqlite3

    from .orchestrate.errors import EXIT_CONFIG
    from .rebind import apply_reviews, export_reviews, list_pending, plan_rebinds, run_rebind_check
    from .store.sqlite_store import SqliteStore

    project = Project.load(args.project)
    writes = bool(args.apply or args.apply_reviews)
    if writes:
        store = project.open_store()
    else:
        try:
            store = SqliteStore.open_read_only(str(project.store_path))
        except (FileNotFoundError, sqlite3.DatabaseError) as exc:
            print(f"rebind: {exc}", file=sys.stderr)
            return EXIT_CONFIG
    text_root = artefact.recorded_text_root(store, project.data_dir)
    if args.export_reviews:
        n = export_reviews(store, args.export_reviews)
        print(f"exported {n} rebind candidate(s) -> {args.export_reviews} "
              f"(edit the 'decision' column: rebind|new, then --apply-reviews)")
        return 0
    if args.apply_reviews:
        r = apply_reviews(store, args.apply_reviews, sources_dir=project.sources_dir,
                          text_root=text_root)
        print(f"applied {args.apply_reviews}: {r.summary()}")
        for w in r.warnings:
            print(f"  ! {w}")
        return 0
    if args.review is not None:
        items = list_pending(store)
        print(f"rebind review-needed: {len(items)}")
        for r in items[:args.review]:
            print(f"  {r.old_rel_path}\n    -> {r.new_rel_path}  ({r.method}) {r.basis}")
        if len(items) > args.review:
            print(f"  … {len(items) - args.review} more (use --review {len(items)} "
                  f"or --export-reviews FILE for all)")
        if items:
            print("  (use --export-reviews FILE to review, then --apply-reviews FILE)")
        return 0
    paths = _discover(project, args.filter, args.limit, exclude=args.exclude)
    if not args.apply:
        plan = plan_rebinds(store, paths, project.sources_dir)
        print(plan.summary())
        for cand in [*plan.auto, *plan.rulings][:_LINKS_LISTED]:
            print(f"  {cand.old_rel_path}\n    -> {cand.new_rel_path}  ({cand.method}"
                  f"{', needs a ruling: ' + cand.needs if cand.needs else ''})")
        print("dry run: nothing changed; add --apply to rebind")
        return _finish(args, ("rebind", {"automatic": len(plan.auto), "need_ruling": len(plan.rulings),
                                         "vanished": len(plan.vanished), "applied": False}))
    rep = run_rebind_check(store, paths, project.sources_dir, text_root=text_root)
    print(rep.summary())
    for w in rep.warnings:
        print(f"  ! {w}")
    return _finish(args, ("rebind", rep))


#: Documents and manifest lines `links` lists by name; the rest are counted.
_LINKS_LISTED = 10


def _cmd_links(args) -> int:
    """`links`: give the store's documents the web links in the corpus's link manifest.

    `--from-columns` first writes the manifest from those columns of the corpus's tabular
    documents. Without `--apply` it reports what would change and changes nothing."""
    from .decode.source_links import write_manifest_from_columns
    from .links import apply_links, plan_links
    from .orchestrate.drivers import discover
    from .store.sqlite_store import SqliteStore
    from .orchestrate.errors import ConfigurationError

    project = Project.load(args.project)
    if args.from_columns:
        from .decode.provider import is_remote

        if is_remote(project.sources_dir):
            raise ConfigurationError("links --from-columns reads the corpus's tabular files, which "
                                     "a remote corpus does not keep on disk")
        columns = [c for c in args.from_columns.split(",") if c.strip()]
        try:
            n = write_manifest_from_columns(project.sources_dir, discover(project.sources_dir), columns,
                                            force=args.force)
        except FileExistsError as exc:
            raise ConfigurationError(str(exc)) from exc
        print(f"links: wrote {n['manifest']} from columns {', '.join(columns)}: "
              f"{n['with_links']} of {n['tabular']} tabular document(s) have a link"
              + (f", {n['unreadable']} unreadable" if n["unreadable"] else ""))
    # A dry run opens the store read-only, so it does not even add the link columns to an older store.
    store = project.open_store() if args.apply else SqliteStore.open_read_only(str(project.store_path))
    plan = plan_links(store, project.sources_dir, clear_unlisted=args.clear_unlisted)
    if not plan.manifest_found:
        print(f"links: no link manifest at {plan.manifest}; nothing to do "
              "(write one, or use --from-columns)")
        return _finish(args)
    print(f"links: {plan.manifest} lists {plan.entries} document(s); {plan.matched} of "
          f"{plan.registered} registered document(s) are listed")
    if plan.unreadable_lines:
        print(f"  ! {plan.unreadable_lines} manifest line(s) name no document or no web link; skipped")
    if plan.unmatched:
        print(f"  ! {len(plan.unmatched)} listed path(s) are not registered documents "
              "(not decoded yet, or a typo in rel_path):")
        for rel in plan.unmatched[:_LINKS_LISTED]:
            print(f"      {rel}")
        if len(plan.unmatched) > _LINKS_LISTED:
            print(f"      … {len(plan.unmatched) - _LINKS_LISTED} more")
    if plan.unlisted:
        print(f"  {plan.unlisted} registered document(s) are not listed: "
              + ("their links are cleared" if args.clear_unlisted else "they keep their links"))
    print(f"  {len(plan.changes)} document(s) would change, {plan.unchanged} already match")
    for c in plan.changes[:_LINKS_LISTED]:
        print(f"    {c.rel_path}: {c.old_url or '-'} -> {c.new_url or '-'}")
    if len(plan.changes) > _LINKS_LISTED:
        print(f"    … {len(plan.changes) - _LINKS_LISTED} more")
    if not args.apply:
        print("dry run: nothing changed; add --apply to set the links")
        return _finish(args)
    rep = apply_links(store, plan)
    print(f"set the links of {rep.updated} document(s)"
          + (f" ({rep.cleared} cleared)" if rep.cleared else "")
          + f"; {rep.with_link} of {rep.registered} now link to their web page")
    return _finish(args, ("links", rep))


def _redate_dates_from_columns(args, project) -> dict:
    """`redate --from-columns`: the corpus date manifest built from the named columns of the
    corpus's tabular documents. Returned for this run's dating; written to the manifest only with
    `--apply`."""
    from .decode.provider import is_remote
    from .orchestrate.drivers import discover
    from .orchestrate.errors import ConfigurationError
    from .temporal.corpus_dates import manifest_path
    from .temporal.from_columns import as_manifest, manifest_rows, write_manifest

    if is_remote(project.sources_dir):
        raise ConfigurationError("redate --from-columns reads the corpus's tabular files, which a "
                                 "remote corpus does not keep on disk")
    dest = manifest_path(project.sources_dir)
    if dest.exists() and not args.force:
        raise ConfigurationError(f"{dest} exists; pass --force to replace it")
    columns = [c.strip() for c in args.from_columns.split(",") if c.strip()]
    rows, n = manifest_rows(project.sources_dir, discover(project.sources_dir), columns,
                            role=args.date_role)
    what = (f"{n['dated']} of {n['tabular']} tabular document(s) dated from columns "
            f"{', '.join(columns)}" + (f" as {args.date_role}" if args.date_role else "")
            + (f", {n['undated']} without a date there" if n["undated"] else "")
            + (f", {n['unreadable']} unreadable" if n["unreadable"] else "")
            + (f", {n['rows_disagree']} whose rows state different dates" if n["rows_disagree"] else ""))
    if args.apply:
        written = write_manifest(project.sources_dir, rows, force=args.force)
        print(f"redate: {what}; " + (f"written to {written}" if written else "no manifest written"))
    else:
        print(f"redate: {what}; the manifest is written with --apply")
    return as_manifest(rows)


def _cmd_redate(args) -> int:
    """`redate`: date every document again with the dating ingest uses, without re-extracting.
    Without `--apply` it reports what would change and changes nothing; the classify model's
    decisions are kept in a file, so `--apply` reuses them."""
    from .store.sqlite_store import SqliteStore
    from .temporal.corpus_dates import manifest_path
    from .temporal.redate import redate

    from .temporal.judge import LlmDateJudge

    project = Project.load(args.project)
    corpus_dates = None
    if args.from_columns:
        corpus_dates = _redate_dates_from_columns(args, project)
    store = project.open_store() if args.apply else SqliteStore.open_read_only(str(project.store_path))
    diff = Path(args.diff) if args.diff else None
    cache = (diff.with_name(diff.name + ".judged.jsonl") if diff
             else Path(project.store_path).with_name("redate_judged.jsonl"))
    rep = redate(store, project.profile, project.sources_dir, apply=args.apply,
                 judge=LlmDateJudge(settings=_settings()), workers=args.workers,
                 judge_cache=cache, diff_path=diff, run_label=args.run_label,
                 corpus_dates=corpus_dates)
    print(f"redate: {rep.documents} document(s); {rep.changed} would change their valid time"
          if not args.apply else
          f"redate: {rep.documents} document(s); {rep.changed} changed their valid time")
    if rep.flagged:
        print(f"  flagged for the classify model: {rep.flagged} "
              f"(picked {rep.judged['picked']}, none {rep.judged['none']}, failed {rep.judged['failed']}, "
              f"from earlier decisions {rep.judged['cached']}; decisions kept in {cache})")
    if diff:
        print(f"  changed documents listed in {diff}")
    print(f"  corpus date manifest {manifest_path(project.sources_dir)}: "
          f"{rep.corpus_dated} document(s) dated from it")
    if rep.text_missing:
        print(f"  no decoded text for {rep.text_missing} document(s): their stored content dates are kept")
    if rep.genre_from_journal:
        print(f"  genre taken from the ingest classify record: {rep.genre_from_journal}")
    if rep.reclassified or rep.unclassified:
        print(f"  genre reclassified from the decoded text: {rep.reclassified}; "
              f"left without a genre (authority kept): {rep.unclassified}")
    print(f"  authority {'changed' if args.apply else 'would change'} to the genre's: "
          f"{rep.authority_changed} document(s)")
    if rep.unknown_genre:
        print(f"  authority kept, genre not in the profile: {rep.unknown_genre} document(s)")
    for reason, n in rep.reasons.most_common(8):
        print(f"    {n:6d}  {reason}")
    if args.apply:
        print(f"  {rep.lineage_cleared} revision relation(s) cleared; run claims and generate with "
              "--rebuild to rebuild on the new dates")
    else:
        print("dry run: nothing changed; add --apply to re-date")
    return _finish(args, ("redate", rep))


#: Documents `purge` lists by name; the rest are counted.
_PURGE_LISTED = 20


def _cmd_purge(args) -> int:
    """`purge`: remove documents from the KB, with the knowledge that rested only on them.

    Without `--apply` it lists what would go and changes nothing."""
    from .decode import artefact
    from .orchestrate.drivers import discover
    from .orchestrate.errors import ConfigurationError
    from .purge import apply_purge, mass_purge, plan_named, plan_vanished

    import sqlite3

    from .store.sqlite_store import SqliteStore

    project = Project.load(args.project)
    if args.apply:
        store = project.open_store()
    else:  # a dry run reads the store and never changes it
        try:
            store = SqliteStore.open_read_only(str(project.store_path))
        except (FileNotFoundError, sqlite3.DatabaseError) as exc:
            raise ConfigurationError(str(exc)) from exc
    named = _id_list(args.docs) if args.docs else None
    paths = discover(project.sources_dir)
    if named is not None:
        plan = plan_named(store, named, project.sources_dir)
        what = "named"
    else:
        plan = plan_vanished(store, paths, project.sources_dir)
        what = "whose file is gone"
    if not plan.targets:
        print("purge: nothing to purge (no registered document's file is gone)")
        return _finish(args)
    notes = sum(t.notes for t in plan.targets)
    print(f"purge: {len(plan.targets)} of {plan.registered} document(s) {what}, {notes} notes; "
          f"{len(plan.entities)} entities refer to them")
    for t in plan.targets[:_PURGE_LISTED]:
        print(f"  {t.doc_id}  {t.rel_path}  ({t.notes} notes)")
    if len(plan.targets) > _PURGE_LISTED:
        print(f"  … {len(plan.targets) - _PURGE_LISTED} more")
    present = [t for t in plan.targets if t.file_present]
    if present:
        print(f"  ! {len(present)} of them are still in the corpus folder: the next decode adds "
              "them back as new documents unless their files are deleted or excluded (--exclude)")

    # An unmounted or half-mounted corpus folder makes every document look deleted.
    refusal = None
    if named is None and not paths:
        refusal = (f"the corpus folder {project.sources_dir} has no documents; is it mounted? "
                   "Nothing was purged")
    elif mass_purge(plan) and not args.allow_mass_purge:
        refusal = (f"{len(plan.targets)} of {plan.registered} documents are more than half the knowledge base; "
                   "check the corpus folder, or add --allow-mass-purge. Nothing was purged")
    if refusal:  # refused on a dry run too, with the same exit code `--apply` would get
        raise ConfigurationError(refusal)
    if not args.apply:
        print("dry run: nothing changed; add --apply to purge")
        return _finish(args)

    text_root = artefact.recorded_text_root(store, project.data_dir)
    rep = apply_purge(store, plan, text_root=text_root)
    print(f"purged {rep.documents} document(s), {rep.notes} notes")
    if rep.emptied:
        print(f"  {len(rep.emptied)} entities have no notes left: their {rep.claims_removed} claims "
              f"and {rep.pages_removed} pages are removed")
    if rep.stale:
        print(f"  {len(rep.stale)} entities keep notes from other documents: run `sagekg claims "
              f"--project {args.project}`, then `sagekg generate --project {args.project}`, to "
              "rebuild their claims and pages")
    return _finish(args, ("purge", rep))


def _cmd_query(args) -> int:
    from .query import ClaudeAnswerLLM, GuardConfig, answer, retrieve

    project = Project.load(args.project)
    if args.search_only:
        # Retrieval only, no LLM: the hits the answer path starts from (hybrid when the store
        # has vectors), as `score  node_id  title`.
        for hit in retrieve(project.open_store(), args.question, limit=20):
            print(f"{hit.score:8.3f}  {hit.node.node_id}  {hit.node.title}")
        return 0
    settings = _settings()
    # Guardrails are on by default; --no-guard opts out.
    guard = None if getattr(args, "no_guard", False) else GuardConfig(
        enabled=True, settings=settings, record_state=getattr(args, "record_state", False))
    # Guarded: answer() picks the provenance-bounded GroundedAnswerLLM. Unguarded: the plain
    # synthesizer.
    llm = None if guard else ClaudeAnswerLLM(settings=settings)
    print(
        answer(
            project,
            args.question,
            llm=llm,
            file_back=args.file_back,
            guard=guard,
        )
    )
    return 0


#: The pipeline stages, in order. `decode` needs no LLM and no profile, and every later stage
#: reads its text. `profile` precedes `ingest` because ingest's classify step is the first to
#: read a profile. There is no index stage: the store updates the keyword index and node
#: vectors on every write.
_RUN_STAGES = ("decode", "profile", "ingest", "resolve", "harmonize", "claims", "generate",
               "lint")

#: Retired spellings of the first stage, accepted and mapped with a warning so existing
#: invocations keep working.


def _cmd_run(args) -> int:
    """Run the build pipeline for a project, in order, in one command.

    `--through <stage>` stops after that stage (default: generate),
    so `run --through claims` runs decode→profile→ingest→resolve→harmonize→claims and stops
    before generate. `--through lint` also runs the graph-wide consistency pass (recompute,
    regenerate, purge, vector fill); it is opt-in because it can rewrite claims and pages.
    Harmonize runs before claims, so claims build on de-duplicated entities; it auto-applies
    only high-confidence, un-vetoed merges and queues the rest for human review."""
    from .classify import LlmGenreClassifier
    from .temporal.judge import LlmDateJudge
    from .extract import ClaudeExtractLLM
    from .resolve import ClaudeAdjudicator
    from .harmonize import HarmonizeLLM
    from .claims import ClaudeClaimJudge
    from .generate import ClaudePageLLM
    from .lint import run_lint
    from .orchestrate.drivers import _default_run_label

    s = _settings()
    project = Project.load(args.project)
    rl = args.run_label
    through = args.through
    last = _RUN_STAGES.index(through)
    n = last + 1
    # No profile in this banner: the first two stages run before one exists. `ingest`, the
    # first stage that binds a profile, prints its name@version.
    print(f"project '{project.name}' | corpus {project.sources_dir}")
    print(f"running through '{through}' ({n} stage{'s' if n > 1 else ''})")

    def step(stage: str, note: str = "") -> str:
        """The `[k/n] stage …` banner, numbered from the stage's place in the sequence."""
        return f"[{_RUN_STAGES.index(stage) + 1}/{n}] {stage}{note} …"


    # ---- decode: read the corpus and commit each doc's text. No LLM, no profile, no notes.
    # Always runs: every later stage reads what it commits. Each doc is decoded once per
    # (content, decoder version), so a resume decodes nothing.
    # Each stage's (name, report), for the exit code and `--result-json`. The run carries on after a
    # stage the breaker stopped, then ends with EXIT_ABORTED.
    done: list = []
    print(step("decode", " (no LLM, no profile)"))
    done.append(("decode", run_decode(
        project, _discover(project, args.filter, args.limit, exclude=args.exclude),
        workers=args.workers, use_ocr=not args.no_ocr,
        decode_timeout=args.decode_timeout, run_label=rl,
        rebind=not args.no_rebind, to_txt=args.to_txt,
    )))
    print("      " + done[-1][1].coverage())
    if last == 0:
        return _finish(args, *done)

    # ---- profile: the assay, as a stage. A no-op for a project that already has a profile.
    # See `_ensure_profile`.
    print(step("profile"))
    if not _ensure_profile(args, project, terminal=last == 1):
        return _finish(args, *done)   # stopped at the expert gate (Stage 2)
    if last == 1:
        return _finish(args, *done)

    # ---- ingest: the first stage to read the profile, so it prints it.
    # An unbound or unreadable binding exits with `project.py`'s message instead of a traceback.
    p = project.profile                      # unbound: ConfigurationError, exit 4 (see `main`)
    print(step("ingest", f" (profile {p.name}@{p.version})"))
    done.append(("ingest", run_ingest(
        project,
        _discover(project, args.filter, args.limit, exclude=args.exclude),
        extract_llm=ClaudeExtractLLM(settings=s),
        genre_llm=LlmGenreClassifier(settings=s),
        date_judge=LlmDateJudge(settings=s),
        workers=args.workers,
        llm_retry=args.llm_retry,
        run_label=rl,
        rebind=not args.no_rebind,
    )))
    print("      " + done[-1][1].coverage())
    if last == 2:
        return _finish(args, *done)

    print(step("resolve"))
    done.append(("resolve", run_resolve(project, adjudicator=ClaudeAdjudicator(settings=s),
                            allow_missing_vocab=args.allow_missing_vocab,
                            workers=args.workers, run_label=rl)))
    print("      " + done[-1][1].coverage())
    if last == 3:
        return _finish(args, *done)

    print(step("harmonize"))
    done.append(("harmonize", run_harmonize(project, llm=HarmonizeLLM(settings=s), apply=True,
                              workers=args.workers, run_label=rl)))
    print("      " + done[-1][1].coverage())
    if last == 4:
        return _finish(args, *done)

    print(step("claims"))
    done.append(("claims", run_claims(project, judge=ClaudeClaimJudge(settings=s),
                           workers=args.workers, run_label=rl)))
    print("      " + done[-1][1].coverage())
    if last == 5:
        return _finish(args, *done)

    print(step("generate"))
    done.append(("generate", run_generate(project, page_llm=ClaudePageLLM(settings=s),
                             workers=args.workers, run_label=rl)))
    print("      " + done[-1][1].coverage())
    if last == 6:
        return _finish(args, *done)

    # lint: the graph-wide consistency pass. Recomputes stale claims, regenerates or purges stale
    # derived pages (LLM) and fills missing node vectors; opt-in via `--through lint`.
    print(step("lint"))
    lrep = run_lint(project, judge=ClaudeClaimJudge(settings=s), page_llm=ClaudePageLLM(settings=s),
                    workers=args.workers, run_label=rl or _default_run_label(),
                    names_llm=ClaudeExtractLLM(settings=s))
    done.append(("lint", lrep))
    print("      " + lrep.coverage())
    return _finish(args, *done)


# ===================================================== the profile adaptation assay (ekg/adapt/)
#
# Seven `profile-*` subcommands. They measure a domain profile against a corpus and emit the
# `<name>@<version>.json` that `EKG_PROJECT_<NAME>_PROFILE` binds.
#
# `ekg/adapt/` holds the measurement (`run_stage1`…`run_stage4`, `fit_check`, one `report_*` per
# stage); this file holds the command surface: flags, paths, env, the model/store seams and
# dispatch. No module under `ekg/adapt/` calls `add_argument`, and a test asserts it.
#
# Every `ekg.adapt` import below sits inside a function, so `sagekg --help` and `sagekg ingest` do not
# load the assay, and the dependency runs one way: this file imports `adapt/`, never the reverse.
#
# `--project NAME` resolves the project's roots from `EKG_PROJECT_<UP>_SOURCES` and `_DATA`
# directly, never through `Project.load`, which requires and returns a profile. Stage 1 must
# run blind (`test_stage_1_has_no_way_to_read_an_existing_profile`), so `_PROFILE` is never read here.

#: The project-agnostic corpus root, the same variable `Project.load` resolves the corpus from.
PROFILE_SOURCES_ENV = "EKG_SOURCES_DIR"


def _env_path(name: str) -> Path | None:
    """An env var as a path, expanded the way `Project.load` expands its roots, or None."""
    from .orchestrate.project import expand_path

    v = os.environ.get(name)
    return expand_path(v) if v else None


def _profile_root(args) -> Path:
    """Where named corpora live: `--corpus-root`, else `$EKG_SOURCES_DIR`, else an error.

    Lets a caller point the assay at any corpus tree laid out the same way.
    """
    if getattr(args, "corpus_root", None):
        return Path(args.corpus_root)
    root = _env_path(PROFILE_SOURCES_ENV)
    if root is None:
        raise SystemExit(f"--corpus names corpora under a root, and none is set: pass "
                         f"--corpus-root DIR or export {PROFILE_SOURCES_ENV} (the variable "
                         f"`sagekg --project` already reads the corpus from). Nothing was read.")
    return root


def _project_roots(name: str) -> tuple[Path, Path]:
    """`(sources_dir, data_dir)` for a project, resolved as `Project.load` resolves them but
    without the profile (see the section note above).

    The fallbacks match `Project.load`, so `profile-measure --project p` reads the same corpus
    as `sagekg ingest --project p`.
    """
    up = name.upper()
    data_root = _env_path("EKG_DATA_DIR") or Path("data/kb")
    sources = os.environ.get(f"EKG_PROJECT_{up}_SOURCES") or os.environ.get(PROFILE_SOURCES_ENV)
    data = os.environ.get(f"EKG_PROJECT_{up}_DATA")
    from .decode.provider import resolve_sources
    from .orchestrate.project import expand_path

    return (resolve_sources(sources) if sources else data_root / name / "source",
            expand_path(data) if data else data_root / name)


def _profile_views(args):
    """`(name, CorpusView)` for every corpus this invocation names.

    Ordinary directories (`--project NAME`, `--folder DIR`, and the no-flag default) go through
    `ports/sources.py`, which uses the engine's own `discover()` and decode, so the assay sees
    the same documents `sagekg ingest` would. `--corpus` names frozen, pre-decoded corpora under a
    root and goes through `ports/snapshot.py`. A stage sees only a `CorpusView`. With no corpus
    flag the corpus is `$EKG_SOURCES_DIR`.
    """
    from .adapt.corpus import SnapshotView
    from .adapt.ports.snapshot import load_snapshot
    from .adapt.ports.sources import load_sources

    progress = _profile_progress(args)

    def live(root: Path, *, corpus_id: str | None = None, project: str | None = None,
             data_dir: Path | None = None):
        return SnapshotView(*load_sources(root, corpus_id=corpus_id, max_docs=args.max_docs,
                                          project=project, data_dir=data_dir, progress=progress))

    if getattr(args, "project", None):
        sources, data_dir = _project_roots(args.project)
        yield args.project, live(sources, corpus_id=args.project, project=args.project,
                                 data_dir=data_dir)
        return
    if getattr(args, "folder", None):
        for spec in args.folder:
            root = Path(spec)
            yield root.name, live(root)
        return
    if getattr(args, "corpus", None):
        for name in args.corpus.split(","):
            yield name, SnapshotView(*load_snapshot(name.strip(), _profile_root(args)))
        return
    configured = _env_path(PROFILE_SOURCES_ENV)
    if configured is None:
        raise SystemExit(f"no corpus: pass --project NAME, --folder DIR or --corpus "
                         f"NAME[,NAME...], or export {PROFILE_SOURCES_ENV} (the variable "
                         f"`sagekg --project` already reads the corpus from). Nothing was read.")
    yield configured.name, live(configured)


def _profile_knob_modules() -> None:
    """Import every module that declares a knob, so `--set` can validate against a full registry.
    """
    from .adapt import accept, stats                    # noqa: F401  (accept.*, stats.*)
    from .adapt.stages import checks, stage1            # noqa: F401  (adapt.* verify + sampling)


def _profile_knobs(args):
    """Build the run's `Knobs` from `--prereg` and `--set`."""
    import json

    from .adapt.knobs import KNOBS, Knobs

    _profile_knob_modules()
    prereg: dict = {}
    if getattr(args, "prereg", None):
        raw = json.loads(Path(args.prereg).read_text())
        prereg = raw.get("knobs", raw) if isinstance(raw, dict) else {}
        prereg = {k: v for k, v in prereg.items() if not k.startswith("_")}
    overrides: dict = {}
    for item in getattr(args, "set", None) or ():
        if "=" not in item:
            raise UsageError(f"--set expects knob=value, got {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if k not in KNOBS:
            raise UsageError(f"--set {k}: unknown knob. `sagekg profile-knobs` lists every declared one.")
        try:
            overrides[k] = json.loads(v)          # numbers, booleans, null
        except json.JSONDecodeError:
            overrides[k] = v                      # a bare string, e.g. adapt.grouping=induced
    return Knobs(KNOBS, prereg=prereg, overrides=overrides)


def _profile_cassette(args) -> Path:
    """`--cassette`, else `<EKG_DATA_DIR>/adapt/cassettes`.

    Not under `--out`: the cassette store is flat and content-addressed with corpus-independent
    keys, so it is shared across runs and corpora for replay.
    """
    if getattr(args, "cassette", None):
        return Path(args.cassette)
    return (_env_path("EKG_DATA_DIR") or Path("data/kb")) / "adapt" / "cassettes"


def _profile_run_dir(out: str, corpus: str, *, per_corpus: bool) -> Path:
    """`<--out>`, or `<--out>/<corpus>` when more than one corpus may write into it.

    The `<corpus>` level keeps several corpora in one invocation (`--folder`/`--corpus`) from
    overwriting each other's artefacts. `--project NAME` names exactly one corpus, so it writes
    straight into `--out`. Stages 2-4 take their input artefact by path and default beside it.
    """
    p = Path(out) / corpus if per_corpus else Path(out)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _profile_out(args, default: str) -> Path:
    """Stages 2-4's output directory: `--out` if named, else beside the input artefact."""
    p = Path(getattr(args, "out", None) or default)
    p.mkdir(parents=True, exist_ok=True)
    return p


#: The sidecars emit writes beside the profile (`<stem>.evidence.json`, `<stem>.manifest.json`).
#: Listed so they can be excluded, since they also match `*@*.json`.
_EMIT_SIDECARS = (".evidence.json", ".manifest.json")


def _emitted_profiles(profile_dir: Path) -> list[Path]:
    """The emitted profiles in a directory, excluding the sidecar files emitted beside each one.

    Filters by sidecar suffix, because the profile's own name `<name>@<version>` has nothing
    after it to match on.
    """
    return sorted(p for p in profile_dir.glob("*@*.json")
                  if not p.name.endswith(_EMIT_SIDECARS))


def _narrative_on(args) -> bool:
    """Whether the INFO narrative goes anywhere: a file, the terminal, or both.

    `--verbose` applies to every stage; there is no per-stage switch. Used by callers that build
    progress lines eagerly, so they skip the work when no one will read them.
    """
    return bool(getattr(args, "verbose", False) or getattr(args, "log_file", None))


def _configure_narrative(args) -> None:
    """Configure where the narrative is recorded, and whether it is also shown on the terminal.

    The narrative is always written to `--log-file` when one is named; `--verbose` also mirrors
    it to the terminal (stderr). stdout is unaffected: it holds the result, one `coverage()`
    line per stage.

    Handlers go on the `ekg` logger, not the root, so the file holds only this engine's
    narrative. With no file named, warnings still reach stderr through `logging.lastResort`.
    Tracebacks are not logging, so a crash always prints on the terminal.
    """
    log = logging.getLogger("ekg")
    # Clear first: `main` may run more than once in one process (tests do), and a second
    # configure would duplicate every line.
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()
    log.setLevel(logging.DEBUG if getattr(args, "debug", False) else logging.INFO)
    if path := getattr(args, "log_file", None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path, encoding="utf-8")      # append: a resume adds to the record
        # Timestamped so the file shows when a run stalled; level spelled out so
        # `grep WARNING` finds failures.
        fmt = logging.Formatter("  %(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%dT%H:%M:%SZ")
        fmt.converter = time.gmtime                          # UTC, so the trailing Z is true
        fh.setFormatter(fmt)
        log.addHandler(fh)
    if getattr(args, "verbose", False):
        sh = logging.StreamHandler()                          # stderr
        sh.setFormatter(logging.Formatter("  %(message)s"))
        log.addHandler(sh)


def _profile_progress(args):
    """A progress sink for the stages, or None when nothing would consume the lines."""
    return (lambda msg: _log.info("%s", msg)) if _narrative_on(args) else None


def _profile_telemetry(args, corpus_id: str):
    """A store sink for Stage 1, or None when `--store` was not given.

    Built here, not inside the stage, because the store is an operator choice rather than part
    of the measurement.
    """
    if not getattr(args, "store", None):
        return None
    from .adapt.ports.store import StoreTelemetry

    return StoreTelemetry(
        args.store, getattr(args, "run_label", None) or f"profile-{corpus_id}",
        command=f"sagekg profile-measure --seed {args.seed}")


def _flush_profile_telemetry(tel) -> None:
    """Write the buffered rows, AFTER the artefact is on disk.

    A failure is logged as a warning and swallowed, so a locked, missing or read-only store
    cannot turn a completed measurement into a non-zero exit.
    """
    if tel is None:
        return
    try:
        r = tel.flush()
    except Exception as exc:                                            # noqa: BLE001
        # A warning, so it reaches stderr with logging unconfigured.
        _log.warning("store not written (%s: %s). The artefact is unaffected.",
                     type(exc).__name__, exc)
        return
    _log.info("store: %s probe usage row(s) and %s document row(s) under run_label %r in %s",
              r["probes"], r["documents"], r["run_label"], r["store"])


def _profile_quarantine(args):
    """The store's quarantine queue for `profile-fit`, or None. A store problem is reported,
    never fatal: the corpus-side half of that check does not depend on it."""
    if not getattr(args, "store", None):
        return None
    from .adapt.ports.store import quarantine_counts

    try:
        counts = quarantine_counts(args.store)
    except Exception as exc:                                            # noqa: BLE001
        # A warning: the report says "store queue not read", and this says why it was not.
        _log.warning("store queue not read (%s: %s). The corpus measurement is unaffected.",
                     type(exc).__name__, exc)
        return None
    return {"store": str(args.store),
            "n_quarantined": sum(counts.values()),
            "by_stage_reason": [{"stage": s, "reason": r, "n": n}
                                for (s, r), n in sorted(counts.items())]}


def _previous_measurables(path: Path) -> dict | None:
    """The `content` of the measurables artefact this run is about to overwrite, or None.

    A re-measured corpus derives its generation history from the artefact already in `--out`:
    the same `--out` continues the history, a fresh one starts at generation 1. An unreadable
    or stage-mismatched file is a warning, and the run starts at generation 1.
    """
    from .adapt.stages.artefact import read_artefact

    if not path.exists():
        return None
    try:
        return read_artefact(path, expect_stage=1).get("content")
    except Exception as exc:                                            # noqa: BLE001
        _log.warning("previous measurables at %s not read (%s: %s); this run is generation 1",
                     path, type(exc).__name__, exc)
        return None


def _cmd_profile_measure(args) -> int:
    """Stage 1. Propose over M rounds, consolidate, verify, run the five checks."""
    from .adapt.ports.model import build_llm
    from .adapt.stages.artefact import write_artefact
    from .adapt.stages.reports import report_measure
    from .adapt.stages.stage1 import run_stage1
    from .llm import call_timeout          # the effective timeout when --llm-timeout is unset

    from .adapt.ports.catalogue import doc_types_for, load_catalogues

    progress = _profile_progress(args)
    try:
        catalogue, catalogue_info = load_catalogues(
            doc_types_for(getattr(args, "project", None), getattr(args, "doc_types", None)))
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if catalogue_info:
        _log.info("document-type catalogue: %s (%s entries)", catalogue_info["name"],
                  catalogue_info["n_entries"])
    for name, view in _profile_views(args):
        cfg = _profile_knobs(args)
        llm = build_llm(cassette_dir=_profile_cassette(args), corpus_id=name,
                        timeout=args.llm_timeout, backoff_base=args.llm_retry)
        _log.info("%s: stage 1 (grouping=induced, M=%s rounds, %s worker(s), timeout %.0fs)",
                  name, cfg.i("adapt.rounds"), args.workers, call_timeout()
                  if args.llm_timeout is None else args.llm_timeout)
        tel = _profile_telemetry(args, name)
        # `--project` names one corpus, so its artefacts go straight into `--out`; the spellings
        # that can name several keep a directory each.
        out_path = _profile_run_dir(args.out, name,
                                    per_corpus=not getattr(args, "project", None)) / "measurables.json"
        content = run_stage1(view, llm, cfg, include_optional=args.include_optional,
                            seed=args.seed, workers=args.workers, progress=progress,
                            previous=_previous_measurables(out_path), telemetry=tel,
                            catalogue=catalogue, catalogue_info=catalogue_info)
        art = write_artefact(out_path, stage=1, content=content)
        report_measure(name, content, art)
        _flush_profile_telemetry(tel)
    # Always 0. A failing check is a result recorded in the artefact (it caps the status Stage 4
    # may emit), not a process failure.
    return 0


def _cmd_profile_decide(args) -> int:
    """Stage 2. The four normative leaves, put to a human. Not one model call in this stage."""
    from .adapt.stages.artefact import read_artefact
    from .adapt.stages.reports import DecideReport, report_decide_queue
    from .adapt.stages.stage2 import run_stage2

    measurables = read_artefact(args.measurables, expect_stage=1)
    mode = "review" if args.review else "export" if args.export_reviews else "apply"
    out = _profile_out(args, str(Path(args.measurables).parent))
    res = run_stage2(measurables, mode=mode, out_dir=out,
                     reviews_path=args.export_reviews or args.apply_reviews)
    if mode == "review":
        report_decide_queue(res, out / "answers.template.json")
        return 0
    if mode == "export":
        print(f"{res['n_questions']} question(s) -> {res['template_path']}")
        print(f"  nothing decided; next: --apply-reviews {res['template_path']}")
        return 0
    print(DecideReport.build(res, measurables).coverage())
    return 0


def _cmd_profile_assemble(args) -> int:
    """Stage 3. Join, reconcile, name, validate, brief the extractor once per genre."""
    from .adapt.corpus import current_reading
    from .adapt.ports.model import build_llm
    from .adapt.stages.artefact import read_artefact
    from .adapt.stages.reports import report_assemble
    from .adapt.stages.stage3 import Stage3Error, run_stage3

    measurables = read_artefact(args.measurables, expect_stage=1)
    rulings = read_artefact(args.rulings, expect_stage=2)
    # The provenance block carries `corpus_id`, which namespaces the cassettes per corpus.
    # `current_reading` reads the generation these measurables are over.
    llm = build_llm(cassette_dir=_profile_cassette(args),
                    corpus_id=current_reading(
                        measurables["content"].get("corpus")).get("corpus_id", "corpus"),
                    timeout=args.llm_timeout, backoff_base=args.llm_retry)
    try:
        res = run_stage3(measurables, rulings, llm,
                         out_dir=_profile_out(args, str(Path(args.measurables).parent)),
                         name_override=args.name,
                         allow_check_failure=args.allow_check_failure,
                         extract_prompts=not args.no_extract_prompts,
                         progress=_profile_progress(args), workers=args.workers)
    except Stage3Error as exc:
        print(f"\nSTAGE 3 STOPPED\n\n{exc}")
        return 2
    report_assemble(res)
    return 0


def _cmd_profile_emit(args) -> int:
    """Stage 4. Compute the version, check the round trip, write the three files."""
    from .adapt.stages.artefact import ArtefactError, read_artefact
    from .adapt.stages.reports import report_emit
    from .adapt.stages.stage4 import EmitRefused, run_stage4

    handoff = read_artefact(args.handoff, expect_stage=3)
    upstream = {}
    if args.measurables:
        upstream["measurables"] = read_artefact(args.measurables, expect_stage=1)
    if args.rulings:
        upstream["rulings"] = read_artefact(args.rulings, expect_stage=2)
    # The emitted profile goes to `<project data dir>/profile` when `--project` names one, beside
    # `store.sqlite`, since `EKG_PROJECT_<NAME>_PROFILE` is written relative to that data dir.
    # Without `--project` it falls back to `<handoff dir>/profile`.
    #
    # The default output directory is write-once, so a second emission cannot silently replace
    # an emitted profile. An explicit `--out` overwrites.
    default_out = (_project_roots(args.project)[1] if getattr(args, "project", None)
                   else Path(args.handoff).parent) / _PROFILE_DIRNAME
    if not getattr(args, "out", None):
        already = [p.name for p in _emitted_profiles(default_out)]
        if already:
            print(f"\nEMISSION REFUSED\n\n{default_out} already holds an emitted profile: "
                  f"{', '.join(already)}.\nThat is this command's DEFAULT directory, so nothing "
                  f"in this invocation asked to replace it.\nPass --out DIR to emit elsewhere, or "
                  f"--out {default_out} to say you mean this one.")
            return 2
    try:
        res = run_stage4(handoff, out_dir=_profile_out(args, str(default_out)),
                         status=args.status, upstream=upstream or None,
                         allow_round_trip_failure=args.allow_round_trip_failure)
    except (EmitRefused, ArtefactError) as exc:
        print(f"\nEMISSION REFUSED\n\n{exc}")
        return 2
    report_emit(res)
    return 0


# ---------------------------------------- the `profile` stage, driven from `run`
#
# The four `profile-*` commands remain the granular entry point; `sagekg run` can also drive them.
# The stage resumes from the artefacts already on disk: it advances to the next missing artefact
# and stops at the human ruling.

#: `<project data dir>/profile/` holds the whole stage: the evidence chain and the emitted profile.
#: Paths go through `_profile_run_dir`, so `profile-measure --project NAME --out <data_dir>/profile`
#: writes the same directory and the granular commands and the stage resume each other's runs.
_PROFILE_DIRNAME = "profile"


def _profile_spelling(args, name: str) -> str:
    """The command the operator typed (`sagekg profile` or `sagekg run --through profile`), for the
    messages that say what to run next.
    """
    return (f"sagekg profile --project {name}" if getattr(args, "stage", "") == "profile"
            else f"sagekg run --project {name} --through profile")


def _stage_args(**kw):
    """A Namespace holding exactly the flags one assay sub-stage reads.

    One per sub-stage, because `--out` means the runs directory to Stage 1 and the output
    directory to Stages 2-4. A flag a sub-stage does not read is not in its namespace.
    """
    return argparse.Namespace(**kw)


def _profile_chain(args, name: str, data_dir: Path) -> Path | None:
    """Advance the assay to the next missing artefact. Returns the emitted profile, or None if it
    stopped at the expert gate.

    Takes a name and a directory, never a `Project`, so the measurement has no way to read an
    existing profile (`test_stage_1_has_no_way_to_read_an_existing_profile`). Binding lives in
    `_ensure_profile`, which never runs the measurement.
    """
    run_dir = _profile_run_dir(str(data_dir / _PROFILE_DIRNAME), name, per_corpus=False)
    measurables, rulings, handoff = (run_dir / f"{s}.json"
                                     for s in ("measurables", "rulings", "handoff"))
    # The project's own store takes the accounting, only if it already exists: decode creates
    # the store, never the assay.
    store = data_dir / "store.sqlite"
    # `llm_timeout=None` means the engine's `call_timeout()`, which `--llm-timeout` has already
    # published to the environment. Keys are the sub-stages' dests
    # (`test_the_chain_hands_each_sub_stage_the_flags_it_reads` checks them).
    llm_kw = dict(cassette=None, llm_timeout=args.llm_timeout, llm_retry=args.llm_retry)
    corpus_kw = dict(project=name, folder=None, corpus=None, corpus_root=None,
                     max_docs=args.limit)          # the pipeline's --limit is the cost bound
    # `_narrative_on`, not `args.verbose`: a heartbeat bound for the log file is wanted too.
    verbose = _narrative_on(args)

    how = _profile_spelling(args, name)
    if args.apply_reviews and not measurables.exists():
        raise SystemExit(f"--apply-reviews: {measurables} does not exist, so there are no "
                         f"questions for that file to answer. Run `{how}` first — it measures the "
                         f"corpus and writes the queue.")
    if not measurables.exists():
        print("      stage 1 · measure (the paid stage; hours on a real corpus) …")
        _cmd_profile_measure(_stage_args(
            # The run dir itself, not its parent: under `--project` measure adds no `<corpus>` level.
            out=str(run_dir), store=str(store) if store.exists() else None,
            run_label=args.run_label, seed="0", include_optional=False, set=None, prereg=None,
            verbose=verbose, workers=args.workers, doc_types=getattr(args, "doc_types", None),
            **corpus_kw, **llm_kw))

    if not rulings.exists():
        if not args.apply_reviews:
            # The expert gate: Stage 2's decisions need a person, so the sequence stops here and
            # writes the queue. `--review` writes `questions.json` and prints the queue;
            # `--export-reviews` writes the blank template that `--apply-reviews` reads back.
            template = run_dir / "answers.template.json"
            print("      stage 2 · decide (NORMATIVE — the queue, then it is yours) …")
            _cmd_profile_decide(_stage_args(measurables=str(measurables), review=True,
                                            export_reviews=None, apply_reviews=None,
                                            out=str(run_dir)))
            _cmd_profile_decide(_stage_args(measurables=str(measurables), review=False,
                                            export_reviews=str(template), apply_reviews=None,
                                            out=str(run_dir)))
            print(f"\n  STOPPED AT THE EXPERT GATE. Answer {template}, then:\n"
                  f"    {how} --apply-reviews {template}")
            return None
        print("      stage 2 · decide (applying your rulings) …")
        _cmd_profile_decide(_stage_args(measurables=str(measurables), review=False,
                                        export_reviews=None, apply_reviews=args.apply_reviews,
                                        out=str(run_dir)))
    elif args.apply_reviews:
        raise SystemExit(f"--apply-reviews: {rulings} already exists, so nothing would read "
                         f"that file — the gate is behind this run. Drop the flag to continue the "
                         f"chain, or re-answer with `sagekg profile-decide --apply-reviews`.")

    if not handoff.exists():
        print("      stage 3 · assemble (join, reconcile, name) …")
        if rc := _cmd_profile_assemble(_stage_args(
                measurables=str(measurables), rulings=str(rulings), name=None,
                no_extract_prompts=False, allow_check_failure=False, out=str(run_dir),
                verbose=verbose, workers=args.workers, **llm_kw)):
            raise SystemExit(rc)

    print("      stage 4 · emit (version, round trip, three files) …")
    # Find the file this run wrote by set difference, since the directory may hold earlier
    # profiles. If nothing is new, emit declined to rewrite an identical profile and the existing
    # file is the answer.
    before = set(_emitted_profiles(run_dir))     # emit's default out is this directory
    if rc := _cmd_profile_emit(_stage_args(
            handoff=str(handoff), status="reviewed", measurables=str(measurables),
            rulings=str(rulings), allow_round_trip_failure=False, project=name, out=None)):
        raise SystemExit(rc)
    after = _emitted_profiles(run_dir)
    emitted = [p for p in after if p not in before] or after
    return emitted[-1] if emitted else None


def _refuse_unread_reviews(args, why: str) -> None:
    """Reject `--apply-reviews` when nothing will read it, rather than dropping it silently.
    """
    if getattr(args, "apply_reviews", None):
        raise SystemExit(f"--apply-reviews: nothing would read it — {why}. That flag answers "
                         f"the `profile` stage's expert gate.")


def _ensure_profile(args, project, *, terminal: bool) -> bool:
    """The `profile` stage. Ensures the project has a profile; returns whether to go on.

    Four cases, in order; the first that applies wins:

    1. one is bound (`EKG_PROJECT_<NAME>_PROFILE`) -> nothing to measure;
    2. one was emitted into `<data_dir>/profile/` by an earlier run -> bind it for this run;
    3. neither, and this stage is terminal (`--through profile`) -> run the chain;
    4. neither, and stages follow -> stop. The chain halts at an expert gate, so a mid-pipeline
       run must not start the long paid measurement.

    Binding lives here and measurement in `_profile_chain`, so the exposure test can assert the
    measuring half reaches no profile.
    """
    if project.profile_bound:
        p = project.profile
        _refuse_unread_reviews(args, f"profile {p.name}@{p.version} is already bound")
        print(f"      {p.name}@{p.version} already bound — nothing to measure")
        return True

    already = _emitted_profiles(project.data_dir / _PROFILE_DIRNAME)
    if len(already) > 1:
        raise SystemExit(
            f"project {project.name!r}: {project.data_dir / 'profile'} holds "
            f"{len(already)} emitted profiles ({', '.join(p.name for p in already)}), so this "
            f"stage cannot tell which one the run means. Bind one explicitly with "
            f"EKG_PROJECT_{project.name.upper()}_PROFILE.")
    if already:
        _refuse_unread_reviews(args, f"{already[0].name} was emitted by an earlier run")
        p = project.bind(already[0])
        print(f"      {p.name}@{p.version} bound from {already[0]} (emitted by an earlier run)")
        return True

    if not terminal:
        raise SystemExit(
            f"project {project.name!r}: no profile bound and none measured yet. Run `sagekg run "
            f"--project {project.name} --through profile` first — it stops at a expert gate "
            f"(Stage 2 is normative), so it cannot run through to {args.through!r} unattended.")

    emitted = _profile_chain(args, project.name, project.data_dir)
    if emitted is None:
        return False
    p = project.bind(emitted)
    print(f"      {p.name}@{p.version} emitted -> {emitted}")
    return True


def _cmd_profile_fit(args) -> int:
    """Does the bound profile still fit this corpus? Read-only, no model calls."""
    from .adapt.fit import fit_check, report_fit
    from .adapt.ports.classifier import EkgScoringPort
    from .adapt.ports.profile import bind_profile, snapshot_from_profile

    profile = bind_profile(args.profile)
    snapshot = snapshot_from_profile(profile)
    port = EkgScoringPort(profile)
    quarantine = _profile_quarantine(args)
    progress = _profile_progress(args)
    for name, view in _profile_views(args):
        _log.info("%s: profile fit against %s@%s (%s genres, no model calls)",
                  name, snapshot.name, snapshot.version, len(snapshot.genres))
        report_fit(fit_check(view, snapshot, port, _profile_knobs(args),
                             quarantine=quarantine, progress=progress))
    return 0


def _cmd_profile_knobs(args) -> int:
    """Print the assay's knob registry, generated from the code."""
    import json

    from .adapt.knobs import KNOBS, prereg_stub

    _profile_knob_modules()
    print(f"{len(KNOBS.specs())} knobs declared · {len(KNOBS.binding_ids)} binding "
          f"(a binding knob decides which candidates pass; a run that leaves one at its "
          f"default is named in the artefact)\n")
    print(f"{'knob':38s} {'default':>10s}  {'kind':11s} {'B':1s} unit")
    for s in KNOBS.specs():
        print(f"{s.id:38s} {str(s.default):>10s}  {s.kind:11s} "
              f"{'*' if s.binding else ' '} {s.unit}")
    # `tuned_on_disclosure` is keyed by what the knobs were tuned on, so one footnote covers
    # every knob that shares it.
    tuned = {t: ids for t, ids in KNOBS.tuned_on_disclosure().items() if t and t != "none"}
    if tuned:
        print("\n⚠ defaults chosen by looking at something (the genericity disclosure):")
        for t, ids in sorted(tuned.items()):
            print(f"  {', '.join(ids)}\n      tuned on {t}")
    else:
        print("\nNo knob default was tuned on a corpus.")
    if args.failure_directions:
        print("\n=== failure directions")
        for s in KNOBS.specs():
            print(f"\n{s.id} = {s.default} {s.unit} [{s.kind}]")
            print(f"  {s.help}")
            print(f"  too low  -> {s.failure_low}")
            print(f"  too high -> {s.failure_high}")
    if args.emit_prereg:
        Path(args.emit_prereg).write_text(json.dumps(prereg_stub(), indent=2, default=str))
        print(f"\nwrote pre-registration stub {args.emit_prereg} — edit it, freeze it, then pass "
              f"it as --prereg")
    return 0


def _cmd_profile_verify(args) -> int:
    """Assert the ekg code facts the assay depends on (`ekg/adapt/verify.py`)."""
    from .adapt.verify import main as verify_main

    return verify_main(json_out=args.out)


#: Commands that accept `--result-json`.
_RESULT_COMMANDS = ("decode", "ingest", "resolve", "harmonize", "claims", "generate", "lint",
                    "run", "purge", "links", "redate", "rebind", "export")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sagekg", description=__doc__,
                                     usage="sagekg COMMAND --project NAME [options]",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", metavar="COMMAND", help=argparse.SUPPRESS,
                                prog="sagekg")

    def with_project(p, read_only: bool = False):
        """The project flags. A command that only reads the store (`read_only`) takes no corpus and
        no profile: the store holds everything it reads."""
        p.add_argument("--project", required=True, metavar="NAME",
                       help=("the project: its store comes from EKG_PROJECT_<NAME>_DATA" if read_only else
                             "the project: its corpus, store and profile come from EKG_PROJECT_<NAME>_*"))
        # The project's settings as arguments: each wins over its EKG_PROJECT_<NAME>_* variable.
        if not read_only:
            p.add_argument("--sources", default=None, metavar="DIR",
                           help="the corpus folder (else EKG_PROJECT_<NAME>_SOURCES)")
        p.add_argument("--data", default=None, metavar="DIR",
                       help="the project's data folder, which holds store.sqlite "
                            "(else EKG_PROJECT_<NAME>_DATA)")
        if not read_only:
            p.add_argument("--profile", default=None, metavar="NAME|FILE",
                           help="the profile to bind: a shelf name or a profile .json "
                                "(else EKG_PROJECT_<NAME>_PROFILE)")
        p.set_defaults(_project_settings=True)
        return p

    def _project_arg(p, why: str):
        """`--project NAME`, optional: the assay's form of the engine's flag.

        Not required, because the assay also runs against a bare directory. `why` says what this
        command does with it.
        """
        p.add_argument("--project", default=None, metavar="NAME",
                       help=f"{why}. Resolves $EKG_PROJECT_<NAME>_SOURCES / _DATA the way "
                            f"`sagekg ingest --project` does; _PROFILE is never read")
        return p

    def with_run_label(p):
        # Optional: names the pass for LLM/token accounting. Omitted -> a UTC-timestamp label;
        # a resume should reuse the same value so its telemetry appends to the same pass.
        p.add_argument(
            "--run-label",
            default=None,
            metavar="LABEL",
            help="name this pass in the usage and cost records (default: a UTC timestamp); "
                 "reuse the label on a resume to add to the same pass",
        )
        return p

    def with_limit(p):
        p.add_argument(
            "--limit",
            type=int,
            default=None,
            metavar="N",
            help="keep only the first N matching files (for a bounded test)",
        )
        return p

    def with_decode_opts(p):
        """Which documents, how many at a time, and how long one decode may take.

        Shared by `decode` and `ingest`, which enumerate the corpus identically, so
        `--filter/--exclude/--limit` mean the same thing to both. No model flags: `decode` calls
        no model.
        """
        p.add_argument("--workers", type=int, default=1, metavar="N",
                       help="files decoded or ingested at once (default 1)")
        p.add_argument(
            "--filter",
            default=None,
            metavar="RE|@FILE",
            help="keep only files whose path (relative to the corpus) matches this regex, e.g. "
                 "2026; @FILE keeps exactly the relative paths listed in FILE, one per line",
        )
        p.add_argument(
            "--exclude",
            default=None,
            metavar="RE",
            help="drop files whose path (relative to the corpus) matches this regex; applied after "
                 "--filter, so a path matching both is dropped",
        )
        with_limit(p)
        p.add_argument(
            "--no-ocr",
            action="store_true",
            help="read only a PDF's text layer, with no OCR; scanned PDFs are then flagged "
                 "empty_text",
        )
        p.add_argument(
            "--decode-timeout",
            type=float,
            default=600.0,
            metavar="SECONDS",
            help="stop decoding one file after this long (default 600); the file is "
                 "quarantined as decode_timeout",
        )
        p.add_argument(
            "--no-rebind",
            action="store_true",
            help="skip the rebind check, which carries a moved file's document to its new path "
                 "instead of decoding and ingesting it again (on by default; one query unless a "
                 "known path is gone)",
        )
        p.add_argument(
            "--verbose",
            action="store_true",
            help="log progress as the stage runs (stdout carries only the result lines)",
        )
        return p

    def with_llm_runtime(p):
        """Retry backoff and per-call timeout, read by every model-calling stage. `main` publishes
        both to the env so one value governs the whole run."""
        p.add_argument(
            "--llm-retry",
            type=float,
            default=None,
            metavar="SECONDS",
            help="base wait before retrying a failed model call, for every stage: the wait is "
                 "SECONDS x attempt x jitter (default 120, also EKG_RETRY_BACKOFF_S). A document "
                 "whose ingest retries run out is quarantined as transient_exhausted",
        )
        p.add_argument(
            "--llm-timeout",
            type=float,
            default=None,
            metavar="SECONDS",
            help="stop one model call after this long and retry it, for every stage that calls "
                 "a model (default 900, also EKG_LLM_TIMEOUT_S)",
        )
        return p

    def with_text_out(p):
        """Where the decoded text goes, on `decode` only. `ingest` and `run` read the location the
        store recorded when decode wrote it."""
        p.add_argument(
            "--out", default=None, metavar="DIR",
            help="write the text to DIR/decoded_text/md/ (.../txt/ with --to-txt). The store "
                 "records DIR, so later passes and stages reuse it without the flag (default: "
                 "<data_dir>/decoded_text/md/)",
        )
        return p

    def with_text_format(p):
        """`decode` and `run`: the file extension of the decoded text. Not on `ingest`: it reads
        the format the store recorded."""
        p.add_argument(
            "--to-txt", action="store_true",
            help="write each doc as <doc_id>.txt under decoded_text/txt/ (the same markdown bytes). "
                 "Default: <doc_id>.md under "
                 "decoded_text/md/. A store keeps the format it was first decoded in: --to-txt on "
                 "a markdown store is refused")
        return p

    def with_gigo_review(p):
        """The decode-quality review queue flags, using the same three review words as `harmonize`
        and the `profile` gate."""
        p.add_argument("--review", nargs="?", type=int, const=10, default=None, metavar="N",
                       help="read-only: list the quarantined docs (doc_id + reason + detail) "
                            "instead of decoding; default N=10. Use --export-reviews for the "
                            "whole queue. Mirrors `harmonize --review`.")
        p.add_argument("--export-reviews", metavar="FILE", default=None,
                       help="write the decode-quality quarantine queue to an editable TSV "
                            "(fill the 'decision' column: keep|drop|reprocess)")
        p.add_argument("--apply-reviews", metavar="FILE", default=None,
                       help="apply an edited quarantine TSV: keep→trusted, drop→excluded, "
                            "reprocess→re-decoded next run; prints a summary")
        return p

    def with_ingest_opts(p):
        """`ingest` and `run`: the decode half and the model half."""
        with_llm_runtime(with_decode_opts(p))
        return (p)

    def with_workers(p, why: str = ""):
        # Per-stage worker count for the standalone `resolve`/`claims` subcommands (and the
        # `profile-*` stages that fan out); `run` gets --workers via with_ingest_opts.
        # `why` is the stage-specific part of the help text.
        p.add_argument("--workers", type=int, default=1, metavar="N",
                       help="units processed at once (default 1)"
                            + (f". {why}" if why else ""))
        return p

    def with_rebuild(p):
        p.add_argument(
            "--rebuild", action="store_true",
            help="run this stage as if for the first time: delete everything it wrote and "
                 "decided, then redo it all. Later stages go stale and redo what changed on "
                 "their next run. Rerun with the same --run-label to resume a stopped rebuild; a "
                 "finished one starts over")
        return p

    def with_resolve_opts(p):
        p.add_argument(
            "--allow-missing-vocab",
            action="store_true",
            help="run resolve even if a vocabulary the profile declares did not load; "
                 "those entity types fall back to alias matching. Default: stop",
        )
        return p

    # ---- the profile assay's four composable option groups (see the section above) ----

    def with_corpus(p):
        """Which corpus to read, and where it lives.

        `--corpus` names the corpus and `--corpus-root` where it lives.
        """
        _project_arg(p, "read the corpus this project is configured to ingest "
                        "($EKG_PROJECT_<NAME>_SOURCES), through the engine's own discovery and "
                        "decode")
        p.add_argument("--corpus", dest="corpus", default=None,
                       metavar="NAME[,NAME...]",
                       help="comma-separated names of frozen corpora under --corpus-root, each a "
                            f"materialised, already-decoded corpus directory. Without this, "
                            f"without --project and without --folder the assay reads "
                            f"${PROFILE_SOURCES_ENV} — the corpus this workspace is configured "
                            f"to ingest")
        p.add_argument("--corpus-root", dest="corpus_root", default=None,
                       metavar="DIR",
                       help=f"root holding those corpora (default: ${PROFILE_SOURCES_ENV})")
        p.add_argument("--folder", action="append", default=None, metavar="DIR",
                       help="read an ordinary directory tree instead of a named frozen corpus. "
                            "Repeatable. This is how to check that nothing here is "
                            "corpus-specific")
        # Which files are documents is decided by `orchestrate.drivers.discover`, as for
        # `sagekg ingest`. `--limit` matches the engine's cost-bound flag.
        # The `dest` matches the corpus loader and the artefact's `limits` block.
        p.add_argument("--limit", dest="max_docs", type=int, default=None,
                       help="stop after N documents (a cost bound, and it is recorded in the "
                            "artefact so a truncated corpus is never mistaken for a whole one)")
        return p

    def with_knobs(p):
        """The two ways to set an assay knob from outside the code. Every knob has a default, so
        a run needs neither flag; the artefact records which source each value came from. Only a
        command that reads knobs offers these."""
        p.add_argument("--set", action="append", default=None, metavar="KNOB=VALUE",
                       help="override one knob. Repeatable. Values are parsed as JSON, falling "
                            "back to a bare string")
        p.add_argument("--prereg", default=None, metavar="FILE",
                       help="pre-registration JSON (see `profile-knobs --emit-prereg`). Values "
                            "from here are recorded with source=prereg")
        return p

    def with_llm(p):
        p.add_argument("--cassette", default=None, metavar="DIR",
                       help="record/replay directory for model calls (default "
                            "$EKG_DATA_DIR/adapt/cassettes, the engine's data root). A hit costs "
                            "nothing and is reported; a prompt edit changes the key, so a stale "
                            "response is never silently reused")
        # No `--model`: the model comes from `EKG_MODEL_PROFILE` through the engine's tier
        # resolution, as for every other stage (see `ekg/adapt/ports/model.py`).
        # `--llm-timeout` uses the engine's dest, with `--timeout` as an alias. Unset means
        # `ekg.llm.call_timeout` at call time. A timeout is retried once, not `max_retries` times.
        p.add_argument("--llm-timeout", dest="llm_timeout", type=float, default=None,
                       metavar="SECONDS", help="per-call timeout, seconds (default 900, also "
                                               "EKG_LLM_TIMEOUT_S)")
        # `--llm-retry`, the engine's flag. Unset means the engine's policy read at call time
        # (`EKG_RETRY_BACKOFF_S`, default 120 s).
        p.add_argument("--llm-retry", type=float, default=None, metavar="SECONDS",
                       help="base wait after a transient failure (429/503/overloaded); the wait "
                            "is base x attempt x jitter (default: $EKG_RETRY_BACKOFF_S, else 120)")
        return p

    def with_verbose(p, what: str):
        # `--verbose`, no `--quiet`: stdout is one `coverage()` line per stage, and the narrative
        # is `logging` at INFO, which `main` configures (see `_narrative_on`).
        p.add_argument("--verbose", action="store_true",
                       help="also show " + what + " (stderr); stdout keeps the result lines")
        return p

    def with_debug(p):
        p.add_argument("--debug", action="store_true",
                       help="log every item a stage handles, not only its progress lines "
                            "(written to --log-file; also on the terminal with --verbose)")
        return p

    def with_log_file(p):
        """`--log-file`, added to every subcommand (see the loop below).

        The destination of the narrative; see `_configure_narrative`.
        """
        p.add_argument("--log-file", default=None, metavar="FILE",
                       help="append the progress log here, timestamped (created if needed); "
                            "the terminal keeps the result lines unless --verbose")
        return p

    def with_doc_types(p):
        """`--doc-types`: the document-type catalogue(s) the profile stage offers its grouping
        probe (`ekg/adapt/ports/catalogue.py`)."""
        p.add_argument(
            "--doc-types", default=None, metavar="NAME[,NAME]",
            help="document-type catalogue(s) to offer the grouping probe: built-ins from `sagekg "
                 "vocab list` (kind document_types) or .csv files in EKG_VOCAB_DIR, "
                 "comma-separated (else EKG_PROJECT_<NAME>_DOC_TYPES; unset: none)",
        )
        return p

    def with_apply_reviews(p):
        """`--apply-reviews`: hand back an edited queue, as for `harmonize` and `decode`. Only this
        mode, because the `profile` stage lists and exports the queue itself at the gate;
        `sagekg profile-decide` keeps all three."""
        p.add_argument(
            "--apply-reviews", default=None, metavar="FILE",
            help="answer the `profile` stage's expert gate with an edited answers file, and continue "
                 "the chain (assemble → emit). Only the `profile` stage reads it; passing it when "
                 "that stage has nothing to ask is an error, not a no-op",
        )
        return p

    # No `--out` on `run`: run `sagekg decode --out DIR` once, and `ingest` reads the root decode
    # recorded. See the guard in `tests/adapt/test_adapt.py`.
    run_p = with_text_format(with_resolve_opts(with_run_label(with_ingest_opts(with_project(
        sub.add_parser(
            "run",
            help="run the stages in order, decode through generate (stop early with --through)"))))))
    run_p.add_argument(
        "--through", choices=_RUN_STAGES, default="generate",
        metavar="STAGE",
        help="stop after this stage (default: generate). "
             "e.g. --through claims runs decode→profile→ingest→resolve→harmonize→claims and stops; "
             "--through decode is the decode-only pass (no LLM, no profile needed); "
             "--through profile measures a profile for a project that has none; "
             "--through lint adds the graph-wide consistency pass (LLM) as the last stage. "
             f"Stages: {', '.join(_RUN_STAGES)}.",
    )
    with_apply_reviews(run_p)
    with_doc_types(run_p)

    # ---- `decode` and `profile`, in sequence order. Each delegates to the code `run` uses
    # (`run_decode`, `_ensure_profile`).
    with_rebuild(with_text_format(with_text_out(with_gigo_review(with_run_label(
        with_decode_opts(with_project(sub.add_parser(
            "decode", help="convert each document to text (no LLM, no profile needed)"))))))))
    prf = with_doc_types(with_apply_reviews(with_llm_runtime(with_limit(with_run_label(
        with_project(sub.add_parser(
            "profile", help="measure a domain profile for a project that has none; stops at the expert gate")))))))
    with_workers(prf, "Stage 1 fans out over documents; the gateway's tokens-per-minute quota is "
                      "the real ceiling, not local cores")
    with_verbose(prf, "the per-leaf table, the evidence budget, the check questions, and every cue "
                      "rejected with its reason")

    with_rebuild(with_run_label(with_ingest_opts(with_project(
        sub.add_parser("ingest", help="classify each document and extract its notes")))))
    with_rebuild(with_workers(with_resolve_opts(with_run_label(with_project(
        sub.add_parser("resolve", help="link entity mentions to the vocabularies"))))))
    with_rebuild(with_workers(with_run_label(with_project(
        sub.add_parser("claims", help="group notes that state the same fact into scored claims")))))
    with_rebuild(with_workers(with_run_label(with_project(
        sub.add_parser("generate", help="write one cited page per entity")))))
    exp = with_project(sub.add_parser("export", help="write one markdown file per entity page"), read_only=True)
    exp.add_argument("--out", required=True)
    with_workers(with_run_label(with_project(sub.add_parser(
        "lint", help="find stale claims and pages and dangling links, rebuild them, fill missing vectors"))),
        "Model calls at once when claims and pages are rebuilt, including the source lineage and "
        "revision sweep a claims rebuild runs, and parallel embedding requests in the vector fill")
    harm = with_rebuild(with_run_label(with_project(sub.add_parser(
        "harmonize", help="merge duplicate entities"))))
    hs = harm.add_argument_group("run the stage")
    hs.add_argument("--dry-run", action="store_true",
                      help="decide every cluster but merge nothing: the proposals only")
    hs.add_argument("--proposals-out", metavar="FILE", default=None,
                      help="write every cluster's proposals (merges, reasons, vetoes) to FILE as JSON")
    hs.add_argument("--no-llm", action="store_true",
                      help="block and guard only: no model calls and no merges")
    hs.add_argument("--workers", type=int, default=1, metavar="N",
                      help="clusters decided at once (default 1)")

    hr = harm.add_argument_group("review queue")
    hr.add_argument("--review", nargs="*", default=None, metavar="N|CONF",
                      help="list the pending review queue (read-only, no model calls): the top 10, "
                           "`--review 25` the top 25, `--review 10 high` only high confidence. "
                           "--export-reviews writes the whole queue")
    hr.add_argument("--approve", metavar="CLUSTER_KEY", default=None,
                      help="approve a queued cluster: apply its merges (then re-run claims and lint)")
    hr.add_argument("--reject", metavar="CLUSTER_KEY", default=None,
                      help="reject a queued cluster: keep its entities apart; it is not asked again "
                           "until its content changes")
    hr.add_argument("--export-reviews", metavar="FILE", default=None,
                      help="write the pending review queue to an editable TSV (decision column "
                           "pre-filled from the recommendation) for batch review")
    hr.add_argument("--apply-reviews", metavar="FILE", default=None,
                      help="apply an edited review TSV (approve|reject|skip per row); prints a "
                           "change summary")
    hm = harm.add_argument_group("manual merge")
    hm.add_argument("--apply", action="store_true",
                      help="with --merge-file or --merge: write the merges (default: dry run)")
    hm.add_argument("--merge-file", metavar="FILE", default=None,
                      help="merge the entities a TSV names (columns keep, merge, reason, optional "
                           "override_veto): a dry run that prints each row, unless --apply")
    hm.add_argument("--merge", metavar="KEEP_ID=MERGE_ID[,MERGE_ID...]", default=None,
                      help="merge one entity (or several) into KEEP_ID, with --reason; a dry run "
                           "unless --apply")
    hm.add_argument("--reason", metavar="TEXT", default=None,
                      help="with --merge: why the entities are one; recorded in the merge provenance")
    hm.add_argument("--override-veto", action="store_true",
                      help="with --merge: merge even when the guard vetoes the pair; the veto is "
                           "recorded in the provenance")
    hm.add_argument("--survivors-out", metavar="FILE", default=None,
                      help="with --merge/--merge-file --apply: write the surviving entity ids, one "
                           "per line, for `claims --entity-ids @FILE` and `generate --entity-ids @FILE`")

    # Rebind: a document's identity moved. A verb, not a `--through` stage. Takes the corpus
    # selectors and no model flags (it calls no model).
    reb = with_project(sub.add_parser(
        "rebind", help="keep a moved document's identity and text at its new path"))
    reb.add_argument("--filter", default=None,
                     metavar="RE",
                     help="consider only files whose path (relative to the corpus) matches this "
                          "regex, as for `decode`")
    reb.add_argument("--exclude", default=None, metavar="RE",
                     help="drop files matching this regex (after --filter)")
    with_limit(reb)
    reb.add_argument("--apply", action="store_true",
                     help="carry the moved documents over (default: list what would change)")
    reb.add_argument("--review", nargs="?", type=int, const=10, default=None, metavar="N",
                     help="read-only: list the candidates awaiting a ruling (default N=10) "
                          "instead of running the check")
    reb.add_argument("--export-reviews", metavar="FILE", default=None,
                     help="write the pending candidates to an editable TSV "
                          "(fill the 'decision' column: rebind|new)")
    reb.add_argument("--apply-reviews", metavar="FILE", default=None,
                     help="apply an edited TSV: rebind→carry the document over (its notes, dates, "
                          "journal and decoded text), new→record that they are different documents "
                          "so the check stops asking")

    # Purge: remove documents from the KB. A helper, not a `--through` stage; it calls no model.
    pur = with_project(sub.add_parser(
        "purge", help="remove documents, and the knowledge only they support"))
    pur.add_argument("--docs", default=None, metavar="DOC[,DOC...]|@FILE",
                     help="purge exactly these documents, each a doc_id or a path relative to the "
                          "corpus folder (@FILE: one per line); without it, every document whose "
                          "file is gone and that no other file claims as a move")
    pur.add_argument("--apply", action="store_true",
                     help="purge; without it the command lists what would go and changes nothing")
    pur.add_argument("--allow-mass-purge", action="store_true",
                     help="proceed even when the purge removes more than half the knowledge base's documents")

    # Links: the documents' own web links, from the corpus's link manifest. A helper; no model.
    lnk = with_project(sub.add_parser(
        "links", help="set each document's link back to its origin, from the corpus's link manifest"))
    lnk.add_argument("--from-columns", default=None, metavar="COL[,COL...]",
                     help="first write the manifest from these columns of the corpus's tabular "
                          "documents (CSV, Excel); the column order is the citation order")
    lnk.add_argument("--force", action="store_true",
                     help="with --from-columns, replace an existing manifest")
    lnk.add_argument("--clear-unlisted", action="store_true",
                     help="clear the links of registered documents the manifest does not list")
    lnk.add_argument("--apply", action="store_true",
                     help="set the links; without it the command reports what would change")

    # Redate: date every document again with the dating ingest uses, without re-extracting.
    rdt = with_workers(with_run_label(with_project(sub.add_parser(
        "redate", help="date every document again without re-extracting it"))), "classify-model calls at once")
    rdt.add_argument("--diff", default=None, metavar="FILE",
                     help="write one tab-separated line per document whose date changes")
    from .temporal.from_columns import ROLES as _DATE_ROLES
    rdt.add_argument("--from-columns", default=None, metavar="COL[,COL...]",
                     help="date the corpus's tabular documents (CSV, Excel) from these columns, "
                          "first column first, as the corpus date manifest; written to "
                          "<sources>/_dates.jsonl (or EKG_CORPUS_DATES) with --apply")
    rdt.add_argument("--date-role", default=None, choices=_DATE_ROLES,
                     help="with --from-columns, what the column's date is (e.g. sent_at); "
                          "updated_at takes each document's latest date, any other role its earliest")
    rdt.add_argument("--force", action="store_true",
                     help="with --from-columns, replace an existing corpus date manifest")
    rdt.add_argument("--apply", action="store_true",
                     help="persist the new dates and clear revision relations; without it the "
                          "command reports what would change")

    # ---- the profile adaptation assay: four stages, in order, plus three helpers ----
    # Declared here like every other subcommand (see the section above `_build_parser`).

    #: The same guarantee on both stages that fan out, so it is stated once.
    same_digest = "The output is identical at any N."

    m = with_llm(with_knobs(with_corpus(sub.add_parser(
        "profile-measure",
        help="step 1: measure the profile settings the corpus can answer"))))
    # No `--grouping`: each document's genre is induced by the model, never taken from corpus
    # labels. See `ekg/adapt/stages/stage1.py`'s module docstring.
    m.add_argument("--seed", default="0", metavar="TEXT",
                   help="picks which documents each round draws; the same seed and corpus "
                        "replay the same rounds (default 0)")
    with_workers(m, "The M rounds are independent, so they can run in parallel; raise N if "
                    "local CPU, not the model quota, is the limit. " + same_digest)
    m.add_argument("--include-optional", action="store_true",
                   help="also run DATE_VENUES, the weakest leaf and the only optional one")
    with_doc_types(m)
    # No --dry-run: the budget depends on the genre count, so it is printed once P0 has
    # established it.
    with_verbose(m, "the per-probe heartbeat, the evidence budget, the per-leaf table and the "
                    "five checks question by question")
    m.add_argument("--out", required=True, metavar="DIR",
                   help="runs directory; this stage writes DIR/<corpus>/measurables.json "
                        "(required)")
    m.add_argument("--store", default=None, metavar="STORE.SQLITE",
                   help="also write this run's model usage and the documents it read into an "
                        "existing store (tables `llm_usage`, `journal` only); written after the "
                        "artefact, so a store error cannot lose the measurement")
    m.add_argument("--run-label", default=None, metavar="TEXT",
                   help="the pass these rows belong to (default `profile-<corpus>`). Re-using a "
                        "label overwrites that pass's rows rather than double-counting")

    d = sub.add_parser(
        "profile-decide",
        help="step 2: write the review file for the settings only an expert can decide")
    d.add_argument("--measurables", required=True, metavar="FILE",
                   help="the stage-1 artefact these rulings are answered against")
    # The engine's review flags, as on `harmonize` and `decode`: list the queue, export it for
    # editing, apply it back. Three modes and no default.
    g = d.add_mutually_exclusive_group(required=True)
    g.add_argument("--review", action="store_true",
                   help="list the queue of questions (read-only, no model calls) and write "
                        "`questions.json` beside the measurables — the why, the evidence and "
                        "what a decline would mean. Decides nothing")
    g.add_argument("--export-reviews", default=None, metavar="FILE",
                   help="write the queue to an editable JSON file for batch review")
    g.add_argument("--apply-reviews", default=None, metavar="FILE",
                   help="apply an edited review file; writes `rulings.json`")
    d.add_argument("--out", help="output directory (default: beside the measurables file)")

    a = with_llm(sub.add_parser(
        "profile-assemble",
        help="step 3: join steps 1 and 2 and name the profile"))
    a.add_argument("--measurables", required=True, metavar="FILE")
    a.add_argument("--rulings", required=True, metavar="FILE")
    # No `with_knobs(a)`: Stage 3 reads no knobs (see stage3.py).
    a.add_argument("--name", default=None, metavar="SLUG",
                   help="skip the naming call and use this name, recorded as `human_authored`")
    a.add_argument("--no-extract-prompts", action="store_true",
                   help="skip writing a per-genre extraction prompt into the profile (one call "
                        "per genre); every genre then extracts under the engine's default "
                        "prompt, and the profile records the skip")
    with_workers(a, "the extraction-prompt step is one call per genre, and no genre reads another's output, "
                    "so the calls are independent; the naming call and the genre-set review are "
                    "single calls and stay serial. " + same_digest)
    with_verbose(a, "the per-genre progress of the extraction-prompt step and the genre-set review finding by finding")
    a.add_argument("--allow-check-failure", action="store_true",
                   help="proceed even though a required check failed. The failure is "
                        "carried into the handoff and caps the emitted status")
    a.add_argument("--out", help="output directory (default: beside the measurables file)")

    e = sub.add_parser(
        "profile-emit",
        help="step 4: version the profile and write its .json")
    e.add_argument("--handoff", required=True, metavar="FILE")
    e.add_argument("--status", default="reviewed", choices=["draft", "reviewed"],
                   help="`reviewed` is the ceiling a machine may reach; `ratified` is a "
                        "developer's commit and cannot be granted by a flag")
    e.add_argument("--measurables", default=None, metavar="FILE",
                   help="optional: re-verify the whole chain, not just the handoff link")
    e.add_argument("--rulings", default=None, metavar="FILE")
    e.add_argument("--allow-round-trip-failure", action="store_true",
                   help="emit even though a leaf did not survive load-back. Almost never "
                        "right: it ships a manifest claiming content the engine cannot see")
    _project_arg(e, "emit into that project's data dir ($EKG_PROJECT_<NAME>_DATA/profile), beside "
                    "its store — where EKG_PROJECT_<NAME>_PROFILE is then written relative to")
    e.add_argument("--out", help="output directory (default: $EKG_PROJECT_<NAME>_DATA/profile with "
                                 "--project, else <handoff dir>/profile; either way write-once — "
                                 "emission refuses if it already holds a <name>@<version>.json. "
                                 "Naming it here overwrites)")

    # `profile-fit` is not a stage: it reads the incumbent profile, which Stage 1 must not reach.
    # It takes `--set`/`--prereg` because `verify_cue_like` reads `stats.*` and `accept.*` knobs.
    f = with_knobs(with_corpus(sub.add_parser(
        "profile-fit",
        help="check that the bound profile still fits the corpus (no model calls)")))
    f.add_argument("--profile", default="drug_regulatory_review", metavar="NAME|FILE",
                   help="the profile to check: a registered shelf name (`drug_regulatory_review`) or a path to a "
                        "profile JSON, which is how a MEASURED profile is bound "
                        "(`EKG_PROJECT_<NAME>_PROFILE`). Default `drug_regulatory_review`")
    f.add_argument("--store", default=None, metavar="STORE.SQLITE",
                   help="also count what ingest actually quarantined in an existing store, by "
                        "stage and reason. READ-ONLY — nothing is written. Optional: without it "
                        "the check still reports what this corpus would admit")
    with_verbose(f, "the per-genre progress, every cue that was not admitted with its reason, the "
                    "quarantine queue by stage/reason, and the limits of what this check can say")

    k = sub.add_parser("profile-knobs",
                       help="list every assay knob, its tier and what it breaks")
    k.add_argument("--failure-directions", action="store_true",
                   help="list both failure directions of every knob")
    k.add_argument("--emit-prereg", default=None, metavar="FILE",
                   help="write a pre-registration stub: every binding knob, at its default")

    v = sub.add_parser("profile-verify",
                       help="check the engine facts the profile assay depends on")
    v.add_argument("--out", help="write the result as JSON to this path")

    # Vocab: the built-in vocabularies, and fetching them from their public sources.
    voc = sub.add_parser("vocab", help="list the built-in vocabularies, or fetch them into EKG_VOCAB_DIR")
    vsub = voc.add_subparsers(dest="vocab_action", required=True)
    vl = vsub.add_parser("list", help="the built-ins, what uses them, and which are in your folder")
    vf = vsub.add_parser("fetch", help="download (and reshape) built-ins into the vocabulary folder")
    vf.add_argument("names", nargs="*", help="built-in names, as profiles use them (e.g. mondo hgnc)")
    vf.add_argument("--all", action="store_true", help="every built-in")
    vf.add_argument("--for-profile", default=None, metavar="PROFILE",
                    help="the built-ins a profile uses (a shelf name or a profile .json)")
    vc = vsub.add_parser("check", help="check a vocabulary or catalogue CSV: columns, duplicate "
                                       "ids, unknown parents, cycles")
    vc.add_argument("files", nargs="+", help="CSV files (a bare name is read from the folder)")
    for p in (vl, vf, vc):
        p.add_argument("--out", default=None, metavar="DIR",
                       help="the vocabulary folder (default: $EKG_VOCAB_DIR)")
        with_log_file(p)
        with_debug(p)
        with_verbose(p, "the progress log on the terminal")

    # Check: what a run needs, and whether each piece is in place. No stage runs.
    chk = with_project(sub.add_parser(
        "check", help="check that everything a run needs is in place, before it spends anything"))
    chk.add_argument("--through", choices=_RUN_STAGES, default="generate",
                     metavar="STAGE", help="check for a run through this stage (default: generate)")
    chk.add_argument("--no-model-check", action="store_true",
                     help="skip the one short call per model id")
    chk.add_argument("--no-ocr", action="store_true", help="the run will decode with --no-ocr")
    chk.add_argument("--allow-missing-vocab", action="store_true",
                     help="the run will pass --allow-missing-vocab (missing vocabularies warn)")

    # Report: reads a store (or a build's snapshot) and writes one HTML page about its contents.
    # No write to the store; a model call only with --interpret.
    rep = sub.add_parser("report", help="write an HTML page showing what is inside the knowledge base")
    rep.add_argument("--project", default=None, help="the project whose store to report on")
    rep.add_argument("--store", default=None,
                     help="report on this store file instead (e.g. a running build's snapshot)")
    rep.add_argument("--out", default=None, help="where to write the page (default: report.html "
                                                 "beside the store)")
    rep.add_argument("--prices", default=None, metavar="FILE",
                     help='JSON of {"model-id-substring": {"input":, "output":, "cache_read":, '
                          '"cache_write":} or [input, output]} in US dollars per million tokens '
                          "(default: $EKG_PRICES); the engine holds no prices, so without a file "
                          "tokens are counted, not priced")
    rep.set_defaults(verbose=True)   # a few lines saying which tab it is reading
    rep.add_argument("--interpret", action="store_true",
                     help="add a model-written reading of the Contents grid ($EKG_MODEL_REPORT; one "
                          "call, saved beside the page and reused while the grid is unchanged)")

    # Inventory: walks a source folder with stat only and writes one HTML page about what it holds.
    # No project, no store, no model call.
    inv = sub.add_parser("inventory", help="write an HTML page showing what is under a source folder")
    inv.add_argument("source", nargs="?", default=None, help="the folder to walk (or use --project)")
    inv.add_argument("--project", default=None,
                     help="walk this project's corpus instead: a folder, or a remote corpus listed "
                          "without download")
    inv.add_argument("--decode-status", action="store_true",
                     help="with --project: each file's decode status from the project's store "
                          "(decoded, flagged, parked, excluded, pending), read-only")
    inv.add_argument("--name", default=None, help="a project name: heads the page and names the files "
                                                  "(default: the source folder's name)")
    inv.add_argument("--out", default=None, help="the folder to write into (default: "
                                                 "inventory_<name>_<UTC stamp> in the current folder)")
    inv.add_argument("--files-per-dir", type=int, default=25, metavar="N",
                     help="largest files each folder lists (default 25); totals count every file")
    inv.add_argument("--exclude", action="append", default=None, metavar="GLOB",
                     help="skip entries whose name matches (repeatable), e.g. .git")

    # Query is read-only, not a build pass: no --run-label and no token accounting.
    q = with_project(sub.add_parser("query", help="answer a question from the knowledge base, with citations"),
                     read_only=True)
    q.add_argument("question", help="the question, in quotes")
    q.add_argument("--file-back", action="store_true",
                   help="save the answer in the knowledge base as a derived page")
    q.add_argument("--record-state", action="store_true",
                   help="for each identifier the question names, add that record's current claims "
                        "from its latest document to the context")
    q.add_argument("--search-only", action="store_true",
                   help="print the top 20 retrieval hits as `score node_id title`; no LLM")
    # Hallucination guardrails are on by default (retrieval hygiene, context gate, grounded
    # prompt, grounding verification, citation binding). --no-guard uses plain synthesis.
    q.add_argument("--no-guard", action="store_true",
                   help="DISABLE the hallucination guardrails: answer by plain synthesis")

    # Add --log-file to every subcommand once. Keyed by id() so an alias (two names for one
    # parser) is not declared twice.
    for p in {id(sp): sp for sp in sub.choices.values()}.values():
        with_log_file(p)
        with_debug(p)
        if not any("--verbose" in a.option_strings for a in p._actions):  # noqa: SLF001
            with_verbose(p, "the progress log on the terminal")
    # Every command that runs stages checks first; this skips it.
    for p in {id(sp): sp for n, sp in sub.choices.items()
              if n in (*_RUN_STAGES, "run")}.values():
        p.add_argument("--no-preflight", action="store_true",
                       help="skip the check of what the run needs (`sagekg check`)")
        p.add_argument("--no-report", action="store_true",
                       help="do not rewrite report.html beside the store when the command ends")

    parser.set_defaults(
        _handlers={
            "run": _cmd_run,
            "decode": _cmd_decode,
            "profile": _cmd_profile,
            "ingest": _cmd_ingest,
            "resolve": _cmd_resolve,
            "claims": _cmd_claims,
            "generate": _cmd_generate,
            "export": _cmd_export,
            "lint": _cmd_lint,
            "harmonize": _cmd_harmonize,
            "rebind": _cmd_rebind,
            "purge": _cmd_purge,
            "links": _cmd_links,
            "redate": _cmd_redate,
            "report": _cmd_report,
            "inventory": _cmd_inventory,
            "check": _cmd_check,
            "vocab": _cmd_vocab,
            "query": _cmd_query,
            # The profile adaptation assay, in the same dispatch table as the engine stages.
            "profile-measure": _cmd_profile_measure,
            "profile-decide": _cmd_profile_decide,
            "profile-assemble": _cmd_profile_assemble,
            "profile-emit": _cmd_profile_emit,
            "profile-fit": _cmd_profile_fit,
            "profile-knobs": _cmd_profile_knobs,
            "profile-verify": _cmd_profile_verify,
        }
    )
    for name in ("claims", "generate"):
        sub.choices[name].add_argument(
            "--entity-ids", default=None, metavar="ID[,ID...]|@FILE",
            help="process exactly these entities now, fresh or not and parked or not "
                 "(@FILE: one id per line); the others are left as they are")
    sub.choices["resolve"].add_argument(
        "--answers", metavar="FILE", default=None,
        help="link the mentions a TSV of answers names (columns entity_type, surface, to_id, "
             "from_id, reason): a dry run that prints each row, unless --apply")
    sub.choices["resolve"].add_argument(
        "--apply", action="store_true", help="with --answers: write the links")
    sub.choices["resolve"].add_argument(
        "--entities-out", metavar="FILE", default=None,
        help="with --answers --apply: write the entity ids whose mentions changed, one per line, "
             "for `claims`/`generate --entity-ids @FILE`")
    sub.choices["resolve"].add_argument(
        "--entity-ids", default=None, metavar="ID[,ID...]|@FILE",
        help="re-resolve the mentions linked to these entities (@FILE: one id per line): their "
             "links, aliases and entity rows are cleared first; refused after harmonize merges")
    # The stage commands, and `run`, can leave a machine-readable result (`orchestrate/result.py`).
    for name in _RESULT_COMMANDS:
        sub.choices[name].add_argument(
            "--result-json", default=None, metavar="FILE",
            help="when the command ends, write its outcome, exit code, per-stage counts, the journal "
                 "rows it wrote and its LLM usage to FILE as JSON (schema ekg-result/1)")
    _group_commands(parser, sub)
    return parser


#: `sagekg --help` lists the commands in these groups, in this order.
_COMMAND_GROUPS = [
    ("Start here", ["check", "run"]),
    ("Setup path, once per domain", ["decode", "profile"]),
    ("Build path, on every corpus update", ["ingest", "resolve", "harmonize", "claims",
                                             "generate", "lint"]),
    ("Read path", ["query", "export", "report"]),
    ("Helpers", ["vocab", "rebind", "redate", "links", "purge", "inventory"]),
    ("Profile assay, one step at a time (`profile` runs the steps for you)",
     ["profile-measure", "profile-decide", "profile-assemble", "profile-emit", "profile-fit",
      "profile-knobs", "profile-verify"]),
]


def _group_commands(parser: argparse.ArgumentParser, sub) -> None:
    """List the commands in groups under the top-level help, and give each command's own help
    its one-line summary as a description."""
    helps = {a.dest: a.help for a in sub._choices_actions}
    grouped = [n for _, names in _COMMAND_GROUPS for n in names]
    assert sorted(grouped) == sorted(sub.choices), "every command belongs to one help group"
    width = max(map(len, grouped)) + 2
    lines = [parser.description.strip().splitlines()[0], ""]
    for title, names in _COMMAND_GROUPS:
        lines.append(f"{title}:")
        lines += [f"  {n:<{width}}{helps[n]}" for n in names]
        lines.append("")
    lines.append("Run `sagekg COMMAND --help` for a command's options. Docs: docs/<command>.md.")
    parser.description = "\n".join(lines)
    for name, p in sub.choices.items():
        if not p.description:
            p.description = helps[name]


def _stop_on_sigterm() -> None:
    """On SIGTERM (a cancelled job, a scheduler's stop) or SIGINT (Ctrl-C), end every running
    `claude` call first, so none keeps spending after ekg exits, then exit: SIGTERM with 143,
    SIGINT as a `KeyboardInterrupt` (130). Only the main thread may install a handler."""
    import signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        return

    def _stop(signum, frame):
        from .llm import stop_children

        n = stop_children()
        name = signal.Signals(signum).name
        _log.warning("%s: stopped %d running model call(s); exiting", name, n)
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)


def main(argv: list[str] | None = None) -> int:
    # Load .env into os.environ (gateway settings + per-stage model tiers) so
    # `uv run sagekg ...` works without manually sourcing it. interpolate=True
    # expands $HOME; override=False so an already-exported var still wins.
    from dotenv import load_dotenv

    load_dotenv()
    _stop_on_sigterm()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.stage:
        parser.print_help()
        return 0
    # `--sources`/`--data`/`--profile` become the project's EKG_PROJECT_<NAME>_* settings for this
    # process, so every `Project.load` (preflight, the stage, the report, the result) sees them.
    if getattr(args, "_project_settings", False) and args.project:
        for key in ("sources", "data", "profile"):
            value = getattr(args, key, None)
            if value:
                os.environ[f"EKG_PROJECT_{args.project.upper()}_{key.upper()}"] = str(value)
    # Publish `--llm-retry S` as `EKG_RETRY_BACKOFF_S` so it governs both ingest's orchestrator
    # loop and `call_claude`'s retry. An explicit env value wins.
    if getattr(args, "llm_retry", None) is not None and "EKG_RETRY_BACKOFF_S" not in os.environ:
        os.environ["EKG_RETRY_BACKOFF_S"] = str(args.llm_retry)
    # Same for `--llm-timeout`, so one value governs every stage and the assay.
    # See `llm.call_timeout`.
    if getattr(args, "llm_timeout", None) is not None and "EKG_LLM_TIMEOUT_S" not in os.environ:
        os.environ["EKG_LLM_TIMEOUT_S"] = str(args.llm_timeout)
    # Configure the narrative once for the whole process, so no line is logged twice.
    _configure_narrative(args)
    # Line-buffer stdout so result lines keep their place among the narrative's; under a pipe
    # (`| tee`) Python would otherwise block-buffer stdout until exit.
    # `hasattr` because a captured stdout (pytest's `StringIO`) has no buffering to configure.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    # A half-set EKG_EMBED_* (model without URL or key) stops here, before any work: raised inside
    # a stage's worker it would quarantine documents instead.
    from datetime import datetime, timezone

    from .decode.artefact import TextFormatConflict
    from .embed import get_embedder
    from .llm import ModelNotSet
    from .orchestrate.errors import EXIT_CONFIG, EXIT_USAGE, ConfigurationError, FatalError

    result_path = getattr(args, "result_json", None)
    if result_path:
        args._results = []
        # A fixed run label, so the result can report the usage recorded under it.
        if hasattr(args, "run_label") and not args.run_label:
            from .orchestrate.drivers import _default_run_label

            args.run_label = _default_run_label()
    started = datetime.now(timezone.utc)
    message = None
    stages = _preflight_stages(args)
    try:
        try:
            emb = get_embedder()
        except RuntimeError as exc:
            raise ConfigurationError(str(exc)) from exc
        if emb is not None:
            _log.info("embedding: %s (node vectors on)", emb.model_id)
        # Check what the stages about to run need before any of them starts.
        if stages and not getattr(args, "no_preflight", False):
            _run_preflight(args, stages)
        # One dispatch for every subcommand; a KeyError means a stage is missing from `_handlers`.
        rc = args._handlers[args.stage](args)
    except UsageError as exc:
        # Flags that do not go together: the command line is wrong, not the project.
        print(_prefixed(args.stage, exc), file=sys.stderr)
        rc, message = EXIT_USAGE, str(exc)
    except (ConfigurationError, FatalError, TextFormatConflict, ModelNotSet) as exc:
        # A run that cannot proceed as configured: a missing vocabulary or profile, a failed
        # preflight, a text-format conflict. Retrying will not help, so it gets its own exit code.
        print(_prefixed(args.stage, exc), file=sys.stderr)
        rc, message = EXIT_CONFIG, str(exc)
    else:
        if stages and not getattr(args, "no_report", False):
            # A run that failed or was stopped gets its report, but no new model call.
            from .llm import stopping
            _auto_report(args, interpret=rc == 0 and not stopping())
    if result_path:
        _write_result(args, result_path, rc, started, message)
    return rc


def _prefixed(stage: str, exc: Exception) -> str:
    """The error line on stderr, led by the command's name once."""
    text = str(exc)
    return text if text.startswith(f"{stage}: ") else f"{stage}: {text}"


def _write_result(args, path: str, rc: int, started, message: str | None) -> None:
    """`--result-json`: the command's outcome, from the reports its stages recorded (`_finish`)."""
    from datetime import datetime, timezone

    from .orchestrate.errors import EXIT_ABORTED, EXIT_CONFIG
    from .orchestrate.result import write_result

    store = None
    try:
        store = Project.load(args.project).store_path if getattr(args, "project", None) else None
    except Exception:  # noqa: BLE001 — a project that does not load still gets its result
        store = None
    outcome = {EXIT_CONFIG: "config_error", EXIT_ABORTED: "aborted", 1: "refused",
               2: "usage_error"}.get(rc, "ok")
    write_result(path, command=args.stage, project=getattr(args, "project", None),
                 run_label=getattr(args, "run_label", None), outcome=outcome, exit_code=rc,
                 started_at=started, ended_at=datetime.now(timezone.utc),
                 stages=list(getattr(args, "_results", [])), store=store, message=message)


if __name__ == "__main__":
    sys.exit(main())
