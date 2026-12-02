"""Preflight: check what a run needs before it spends any compute or tokens.

Each stage needs different things (decode needs no profile or model; resolve needs the profile's
vocabularies; every stage that calls a model needs the `claude` CLI and a reachable model id).
`preflight` checks exactly what the requested stages need and returns every problem at once, so a
user fixes them in one pass. Errors are conditions the run would fail on later; warnings are
conditions it would survive with worse output.

The only check that calls a model sends one short prompt per distinct model id, through
`ping_model`, which tests replace.
"""

from __future__ import annotations

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ..decode.provider import is_remote, provider_for
from ..llm import ModelNotSet, call_claude_once, resolve_model

#: The model tiers each stage calls. Ingest also uses VISION when a genre asks for it.
STAGE_TIERS: dict[str, tuple[str, ...]] = {
    "profile": ("PROFILE",),
    "ingest": ("CLASSIFY", "EXTRACT"),
    "resolve": ("RESOLVE",),
    "harmonize": ("HARMONIZE",),
    "claims": ("CLAIMS", "HARMONIZE"),
    "generate": ("GENERATE",),
    "lint": ("CLAIMS", "HARMONIZE", "GENERATE", "EXTRACT"),
}
#: Stages that read the bound profile (decode needs none; profile measures one when none is bound).
PROFILE_STAGES = frozenset({"ingest", "resolve", "harmonize", "claims", "generate", "lint"})
#: Stages that write nodes, and so embed them when EKG_EMBED_MODEL is set.
EMBED_STAGES = frozenset({"ingest", "claims", "generate", "lint"})
#: Formats decode reads through OCR when a page has no text layer.
_OCR_SUFFIXES = frozenset({".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
#: Files scanned when looking for a document that would need OCR.
_OCR_SCAN_LIMIT = 5_000


@dataclass(frozen=True)
class Finding:
    level: str  # "ok" | "warning" | "error"
    check: str
    message: str


def ping_model(model_id: str, tier: str) -> None:
    """Send one short prompt to `model_id`; raise with the CLI's message if it does not answer."""
    call_claude_once("Reply with the single word OK.", tier=tier, model=model_id, timeout=180)


def _ping_embedder() -> None:
    from ..embed import get_embedder

    emb = get_embedder()
    if emb is not None:
        emb.embed(["ok"])


def _first_file(root: Path, suffixes: frozenset[str] | None = None, limit: int = _OCR_SCAN_LIMIT):
    for n, p in enumerate(root.rglob("*")):
        if n >= limit:
            return None
        if p.is_file() and (suffixes is None or p.suffix.lower() in suffixes):
            return p
    return None


def _writable(path: Path) -> bool:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    return os.access(p, os.W_OK)


def preflight(project, stages: list[str], *, ocr: bool = True, allow_missing_vocab: bool = False,
              harmonize_llm: bool = True, models: bool = True) -> list[Finding]:
    """Every finding for running `stages` on `project`. `models=False` skips the model calls."""
    out: list[Finding] = []
    stages = [s for s in stages]

    def add(level: str, check: str, message: str) -> None:
        out.append(Finding(level, check, message))

    # corpus and data folder
    if any(s in stages for s in ("decode", "profile", "ingest")):
        src = Path(project.sources_dir)
        if is_remote(src):
            # Not listed here: a listing of a large remote corpus takes minutes.
            if shutil.which("rclone") is None:
                add("error", "corpus", f"{provider_for(src).describe()} needs rclone, which is not "
                                       "installed")
            else:
                add("ok", "corpus", f"{provider_for(src).describe()} (remote, read through rclone)")
        elif not src.is_dir():
            add("error", "corpus", f"the corpus folder {src} does not exist "
                                   f"(EKG_PROJECT_{project.name.upper()}_SOURCES)")
        elif _first_file(src, limit=10_000) is None:
            add("warning", "corpus", f"the corpus folder {src} has no files")
        else:
            add("ok", "corpus", str(src))
    if _writable(Path(project.data_dir)):
        add("ok", "data folder", str(project.data_dir))
    else:
        add("error", "data folder", f"{project.data_dir} is not writable")

    # profile
    profile = None
    if any(s in PROFILE_STAGES for s in stages) or ("profile" in stages and project.profile_bound):
        try:
            profile = project.profile
            add("ok", "profile", f"{profile.name}@{profile.version}")
        except Exception as exc:  # noqa: BLE001 — an unbound or unreadable profile is reported
            add("error", "profile", str(exc))

    # vocabularies
    if "resolve" in stages and profile is not None:
        out.extend(_vocabulary_findings(profile, allow_missing_vocab))

    # OCR
    if "decode" in stages and ocr and shutil.which("tesseract") is None:
        src = Path(project.sources_dir)
        hit = _first_file(src, _OCR_SUFFIXES) if not is_remote(src) and src.is_dir() else None
        if hit is not None:
            add("warning", "ocr", "Tesseract is not installed, so scanned pages and images will "
                                  f"have no text (e.g. {hit.name}); install it or pass --no-ocr")

    # models
    tiers: list[str] = []
    for s in stages:
        if s == "profile" and project.profile_bound:
            continue
        if s == "harmonize" and not harmonize_llm:
            continue
        tiers += STAGE_TIERS.get(s, ())
    if "ingest" in stages and profile is not None and any(g.vision for g in profile.genres):
        tiers.append("VISION")
    if tiers:
        out.extend(_model_findings(tiers, models))

    # embeddings
    if os.environ.get("EKG_EMBED_MODEL") and any(s in EMBED_STAGES for s in stages) and models:
        try:
            _ping_embedder()
            add("ok", "embeddings", os.environ["EKG_EMBED_MODEL"])
        except Exception as exc:  # noqa: BLE001 — reported, not raised
            add("error", "embeddings", f"{os.environ['EKG_EMBED_MODEL']}: {exc}")
    return out


def _vocabulary_findings(profile, allow_missing_vocab: bool) -> list[Finding]:
    from ..resolve.loader import binding_config, load_config
    from .drivers import _VOCAB_CONFIG

    level = "warning" if allow_missing_vocab else "error"
    bindings = [b for b in profile.resolvers if b.entity_type and not b.is_alias]
    if not bindings:
        return [Finding("ok", "vocabularies", "none used (names are kept as written)")]
    base = os.environ.get("EKG_VOCAB_DIR")
    if not base:
        return [Finding(level, "vocabularies",
                        f"the profile uses vocabularies for {sorted(b.entity_type for b in bindings)} "
                        "but EKG_VOCAB_DIR is not set")]
    configs = {c.name.lower(): c for c in load_config(_VOCAB_CONFIG)}
    out = []
    for b in bindings:
        try:
            cfg = binding_config(b, configs, base)
            _sniff(Path(base) / cfg.source, cfg.source_format.value)
            out.append(Finding("ok", "vocabularies", f"{b.entity_type} → {b.vocabulary}"))
        except Exception as exc:  # noqa: BLE001 — each binding reports its own problem
            out.append(Finding(level, "vocabularies", str(exc)))
    return out


def _sniff(path: Path, fmt: str) -> None:
    """Raise if the start of a vocabulary file does not look like its declared format."""
    with open(path, encoding="utf-8", errors="replace") as f:
        head = f.read(1 << 16)
    text = head.lstrip()
    ok = {
        "csv": lambda: "id" in head.splitlines()[0].split(",") if head else False,
        "tsv": lambda: "id" in head.splitlines()[0].split("\t") if head else False,
        "obo": lambda: "[Term]" in head or text.startswith("format-version"),
        "obojson": lambda: text.startswith("{") and '"graphs"' in head,
        "json_flat": lambda: text.startswith("["),
        "json_hierarchical": lambda: text.startswith("["),
        "ror": lambda: text.startswith("["),
    }.get(fmt, lambda: True)()
    if not ok:
        raise ValueError(f"{path.name} does not look like {fmt} "
                         "(csv/tsv need an `id` column; json a list of terms)")


def _model_findings(tiers: list[str], models: bool) -> list[Finding]:
    out: list[Finding] = []
    if shutil.which("claude") is None:
        return [Finding("error", "claude CLI", "`claude` is not on PATH; every model call uses it")]
    out.append(Finding("ok", "claude CLI", shutil.which("claude")))
    settings = os.environ.get("CLAUDE_SETTINGS")
    if settings:
        p = Path(os.path.expanduser(os.path.expandvars(settings)))
        try:
            json.loads(p.read_text(encoding="utf-8"))
            out.append(Finding("ok", "settings", str(p)))
        except (OSError, ValueError) as exc:
            return out + [Finding("error", "settings", f"CLAUDE_SETTINGS={p}: {exc}")]
    by_model: dict[str, str] = {}
    unset: dict[str, list[str]] = {}
    for t in tiers:
        try:
            by_model.setdefault(resolve_model(t), t)
        except ModelNotSet as exc:
            calls = unset.setdefault(exc.variable, [])
            if t.lower() not in calls:
                calls.append(t.lower())
    out += [Finding("error", "model", f"{var} is not set ({', '.join(calls)}); set it in .env "
                                      "to your provider's model id")
            for var, calls in unset.items()]
    if not models or not by_model or any(f.level == "error" for f in out):
        return out

    def one(item):
        model_id, tier = item
        try:
            ping_model(model_id, tier)
            return Finding("ok", "model", f"{model_id} ({tier.lower()})")
        except Exception as exc:  # noqa: BLE001 — reported, not raised
            msg = str(exc).strip().splitlines()[-1][:200] if str(exc).strip() else type(exc).__name__
            return Finding("error", "model", f"{model_id} ({tier.lower()}) did not answer: {msg}")

    with ThreadPoolExecutor(max_workers=len(by_model)) as ex:
        out.extend(ex.map(one, sorted(by_model.items())))
    return out


def format_findings(findings: list[Finding], *, show_ok: bool) -> str:
    mark = {"ok": "✓", "warning": "!", "error": "✗"}
    lines = [f"  {mark[f.level]} {f.check}: {f.message}" for f in findings
             if show_ok or f.level != "ok"]
    n_err = sum(f.level == "error" for f in findings)
    n_warn = sum(f.level == "warning" for f in findings)
    lines.append(f"check: {n_err} problem{'s' if n_err != 1 else ''}, "
                 f"{n_warn} warning{'s' if n_warn != 1 else ''}")
    return "\n".join(lines)
