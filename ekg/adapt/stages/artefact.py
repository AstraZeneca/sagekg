"""The handoff contract between the four stages.

    stage 1 -> measurables.json -> stage 2 -> rulings.json
            -> stage 3 -> handoff.json -> stage 4 -> <name>@<version>.json

Every artefact is one JSON file with the same envelope and records the digest of each input it
was built from, so a ruling made against one set of measurements can never be silently carried
onto a different set. Every stage boundary has this guard, because Stage 2's human signature is
the most expensive step and re-running Stage 1 must not invalidate it quietly.

The chain is absolute: a rulings artefact declares exactly one measurables digest, and
`verify_chain` refuses any other. Reusing an individual human answer across two chains is
allowed, decided per question by `inputs_digest` (`stage2._answer_space`): identical answer
space, value still valid, no fresh answer this run. A reuse is never silent: the ruling reads
`source="operator_carried"` with `carried_from`, `carried_forward` names it, `not_carried`
names every dropped answer and why, and the manifest counts both. See `stage2.py`.

Resume state is read from the deliverables themselves, never from a progress journal:

  Stage 1   the previous `measurables.json` in the run dir, for the generation history
            (`corpus.corpus_generations`); the content-addressed cassette, for the calls
  Stage 2   the previous `rulings.json` in its out dir, for answers to carry
            (`stage2.previous_rulings`), and the answers template for what a human filled in
  Stage 3   the cassette; otherwise its output is a pure function of its two inputs
  Stage 4   nothing; it recomputes from the handoff every time

Point a stage at the same directory and it continues; point it at a fresh one and it starts
over.

The digest covers `content` + `stage` + `kind` only, not `created`, the file path or the tool
version, so re-running Stage 1 on a frozen corpus with a warm cassette yields the same digest.
`corpus.generations` lives inside `content`, but a generation is a distinct reading, not an
invocation count: re-reading an unchanged corpus appends nothing
(`test_re_measuring_an_unchanged_corpus_does_not_move_the_digest`).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..contract import canonical_hash
from . import ASSAY

#: The artefact each stage emits. The name is the filename stem, so the chain is legible on disk.
STAGE_KIND: dict[int, str] = {
    1: "measurables",
    2: "rulings",
    3: "handoff",
    4: "profile",
}

KIND_STAGE: dict[str, int] = {v: k for k, v in STAGE_KIND.items()}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def content_digest(*, stage: int, kind: str, content: Any) -> str:
    """The one artefact digest function. Excludes every non-content field."""
    return canonical_hash({"assay": ASSAY, "stage": stage, "kind": kind, "content": content})


def link(artefact: Mapping, path: str | Path | None = None) -> dict:
    """A reference to an artefact, for the `inputs` block of the next one."""
    return {
        "kind": artefact["kind"],
        "stage": artefact["stage"],
        "digest": artefact["digest"],
        "path": str(path) if path is not None else artefact.get("path", ""),
    }


def write_artefact(path: str | Path, *, stage: int, content: Any,
                   inputs: Iterable[Mapping] = (), extra: Mapping | None = None) -> dict:
    """Serialise one stage's outcome. Returns the artefact dict (with `path` filled in)."""
    kind = STAGE_KIND[stage]
    artefact = {
        "assay": ASSAY,
        "stage": stage,
        "kind": kind,
        "created": utc_now(),
        "digest": content_digest(stage=stage, kind=kind, content=content),
        "inputs": list(inputs),
        "content": content,
    }
    if extra:
        artefact.update({k: v for k, v in extra.items() if k not in artefact})
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artefact, indent=2, sort_keys=True, default=str),
                   encoding="utf-8")
    artefact["path"] = str(out)
    return artefact


class ArtefactError(RuntimeError):
    """A stage was handed something it cannot safely build on."""


def read_artefact(path: str | Path, *, expect_stage: int | None = None) -> dict:
    """Load an artefact, checking it is what the caller asked for and is self-consistent.

    The digest is recomputed to catch hand-edited content, since Stage 2 asks a human to sign
    against these numbers. Editing content and digest together is caught at Stage 4, which
    re-derives the chain from the content it was given.
    """
    p = Path(path)
    if not p.exists():
        raise ArtefactError(f"no such artefact: {p}")
    try:
        art = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtefactError(f"{p.name}: not valid JSON ({exc})") from None
    if not isinstance(art, dict) or art.get("assay") != ASSAY:
        raise ArtefactError(
            f"{p.name}: not a {ASSAY} artefact (assay={art.get('assay')!r} if a dict at all). "
            f"v1 artefacts are NOT accepted here — the stages do not line up."
        )
    if expect_stage is not None and art.get("stage") != expect_stage:
        raise ArtefactError(
            f"{p.name}: this is a stage-{art.get('stage')} "
            f"({art.get('kind')}) artefact, but a stage-{expect_stage} "
            f"({STAGE_KIND.get(expect_stage)}) artefact was expected"
        )
    recomputed = content_digest(stage=art["stage"], kind=art["kind"], content=art["content"])
    if recomputed != art.get("digest"):
        raise ArtefactError(
            f"{p.name}: digest mismatch — the content has been edited since it was written "
            f"(recorded {str(art.get('digest'))[:12]}, recomputed {recomputed[:12]}). "
            f"Re-run the stage rather than hand-editing its output."
        )
    art["path"] = str(p)
    return art


def verify_chain(artefact: Mapping, upstream: Mapping[str, Mapping]) -> list[str]:
    """Check that `artefact` was built from exactly the upstream artefacts now supplied.

    Returns a list of problems; empty means the chain is intact. Returned rather than
    raised so a caller can decide whether a mismatch is a refusal (Stage 4) or a warning.
    """
    problems: list[str] = []
    declared = {i["kind"]: i for i in artefact.get("inputs", [])}
    for kind, art in upstream.items():
        if kind not in declared:
            problems.append(
                f"{artefact['kind']} does not declare {kind} as an input, but one was supplied"
            )
            continue
        if declared[kind]["digest"] != art["digest"]:
            problems.append(
                f"{kind} has changed since {artefact['kind']} was built "
                f"(built against {declared[kind]['digest'][:12]}, "
                f"supplied {art['digest'][:12]}) — re-run stage "
                f"{artefact['stage']} against the current {kind}"
            )
    for kind in declared:
        if kind not in upstream:
            problems.append(f"{artefact['kind']} was built from {kind}, which was not supplied")
    return problems
