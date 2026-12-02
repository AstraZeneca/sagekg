"""Adapter: a live ekg `DomainProfile` -> a frozen `ProfileSnapshot`.

Resolves each genre's effective signals with the engine's own `_cues_for` /
`_filename_tokens_for`. The engine unions its built-in cue and filename-token library with what
the profile declares, and an unknown genre falls back to matching its own name, so a genre may
score with more cues than the profile shows. The union is not re-implemented here.

Also lifts the scoring constants and the scan window into the snapshot, so an artefact records
the engine parameters it was measured under.
"""

from __future__ import annotations

from pathlib import Path

from ekg.adapt.contract import GenreSnapshot, ProfileSnapshot  # noqa: E402
from ekg.adapt.ports.classifier import engine_default_threshold  # noqa: E402
from ekg.core.provenance import git_sha  # noqa: E402


def load_profile_snapshot(profile_name: str = "drug_regulatory_review") -> ProfileSnapshot:
    """Snapshot the named registered ekg profile.

    Read-only: nothing here mutates the profile, and the assay never writes the shelf
    (`ekg/profiles/*.json`).
    """
    from ekg.core.profile import DomainProfile  # noqa: F401  (typing/int'l clarity)
    from ekg.profiles import get_profile

    profile = get_profile(profile_name)
    return snapshot_from_profile(profile)


def bind_profile(name_or_path: str):
    """The live `DomainProfile` for a shelf name or a file path.

    The engine supports both: `ekg/profiles/__init__.py` keys `_SEEDS` by bare name, and a
    measured profile is bound by path through `EKG_PROJECT_<NAME>_PROFILE`.

    A value containing a path separator or ending in `.json` is a path; anything else is a name.
    There is no try-name-then-path fallback, so error messages name the right kind of thing.
    """
    from ekg.profiles import get_profile, load_profile

    s = str(name_or_path)
    if s.endswith(".json") or "/" in s or "\\" in s:
        return load_profile(Path(s))
    return get_profile(s)


def snapshot_from_profile(profile) -> ProfileSnapshot:
    """Convert an already-constructed `DomainProfile`, without going through the registry."""
    from importlib import import_module
    # `from ekg.classify import classify` binds the re-exported function; the internals
    # (_cues_for, the constants) live on the module.
    C = import_module("ekg.classify.classify")

    genres = tuple(
        GenreSnapshot(
            name=spec.name,
            authority=_authority_name(spec.authority),
            # The engine's resolution.
            cues=C._cues_for(spec),
            filename_tokens=C._filename_tokens_for(spec),
            formats=tuple(_fmt_name(f) for f in (spec.formats or ())),
            declared_cues=tuple(c.lower() for c in spec.cues),
        )
        for spec in profile.genres
    )

    return ProfileSnapshot(
        name=profile.name,
        version=profile.version,
        entity_types=tuple(profile.entity_types),
        note_types=tuple(profile.note_types),
        genres=genres,
        resolvers=tuple(
            (r.entity_type, r.vocabulary, r.strategy) for r in (profile.resolvers or ())
        ),
        guard_token_pairs=tuple(tuple(p) for p in (profile.guard_token_pairs or ())),
        cue_scan_chars=C._CUE_SCAN_CHARS,
        engine_constants={
            "strong_signal_score": C._STRONG_SIGNAL_SCORE,
            "cue_score_cap": C._CUE_SCORE_CAP,
            "margin_scale": C._MARGIN_SCALE,
            "empty_text_chars": float(C._EMPTY_TEXT_CHARS),
            "llm_prep_chars": float(C._LLM_PREP_CHARS),
            # Read from classify()'s signature, not copied.
            "default_threshold": engine_default_threshold(C),
        },
        source=f"ekg.profiles.{profile.name}@{profile.version} (sagekg {git_sha(mark_dirty=True, default='unknown')})",
    )


# ---------------------------------------------------------------- engine vocabularies
# Read-only. Nothing below writes a profile, a registry, or a file.

def engine_vocabularies() -> dict[str, list[str]]:
    """The closed value sets a Stage-2 ruling chooses from, read from `ekg/core/enums.py`.

    Imported rather than copied so the brief cannot offer a value `DomainProfile` would reject
    at Stage 4.

    `ordinal` and `authority` currently carry the same values but are distinct enums
    (`DatePattern.confidence` is `Ordinal`, `GenreSpec.authority` is `Authority`) and may
    diverge, so each is read from its own class.
    """
    from ekg.core.enums import (Authority, DatePrecision, DateRole, DateSource,
                                Ordinal)

    return {
        "authority": [x.value for x in Authority],
        "ordinal": [x.value for x in Ordinal],
        "date_role": [x.value for x in DateRole],
        "date_source": [x.value for x in DateSource],
        "date_precision": [x.value for x in DatePrecision],
    }


def engine_default_role_priority() -> list[str]:
    """`DateRules.role_priority`'s own default, the baseline a ruling departs from.

    A role left out cannot win at all, so this tuple is both an ordering and a membership
    test; dropping a role disables it.
    """
    from ekg.core.profile import DateRules

    return [getattr(r, "value", str(r))
            for r in DateRules.model_fields["role_priority"].default]


def engine_role_priority_presets() -> dict[str, list[str]]:
    """Every named role ordering the engine ships, discovered rather than listed.

    Lets Stage 2 offer the engine's presets (e.g. `VERSIONED_RECORD_ROLE_PRIORITY`, for
    documents that are revisions of a longer-lived subject) instead of a free ranking.

    `ekg.core.profile` is scanned for module-level UPPER_CASE names bound to a non-empty tuple
    of `DateRole`, plus `DateRules.role_priority`'s default as `engine_default`, so a new
    preset appears with no edit here.
    """
    from importlib import import_module

    from ekg.core.enums import DateRole
    from ekg.core.profile import DateRules

    P = import_module("ekg.core.profile")
    out = {"engine_default": engine_default_role_priority()}
    for name in dir(P):
        if not name.isupper():
            continue
        val = getattr(P, name)
        if (isinstance(val, tuple) and val
                and all(isinstance(x, DateRole) for x in val)):
            out[name.lower()] = [getattr(r, "value", str(r)) for r in val]
    # Drop presets identical to the default so the brief does not offer one ordering twice.
    default = out["engine_default"]
    for key in [k for k, v in out.items() if k != "engine_default" and v == default]:
        out.pop(key)
    assert DateRules is not None  # imported for the field default read above
    return out


def engine_vocabulary_registry() -> dict:
    """The resolver vocabularies this deployment's engine can actually load.

    `resolve/loader.py` skips a binding whose vocabulary is not in the registry or whose
    strategy is `alias`:

        cfg = configs.get(b.vocabulary.lower())
        if b.strategy == "alias" or cfg is None:
            continue

    so a binding naming an unknown vocabulary (or the reserved `"alias"`) is inert.

    `strategies` is the strategy the registry declares per vocabulary, and it is the one the
    engine uses: `load_vocabulary` branches on `config.strategy`, never on the binding's. The
    binding's `strategy` matters only as `alias` ("use the writable DB").

    `readable` is False when this checkout has no registry file. That is a valid deployment
    state (a deployment ships its own `config_path`), so a name absent from an unreadable
    registry is never coerced.

    Callers: `stage3`'s guard over hand-edited handoffs and `checks.vocabulary_advice`. Neither
    claims this is the registry the resolve host will have (`$EKG_VOCAB_DIR`).
    """
    from pathlib import Path as _Path

    import ekg
    path = _Path(ekg.__file__).resolve().parent / "resolve" / "vocabularies.yaml"
    out = {"path": str(path), "readable": False, "names": [], "strategies": {},
           "sources": {}, "reason": ""}
    if not path.exists():
        out["reason"] = "no vocabularies.yaml in this checkout"
        return out
    try:
        from ekg.resolve.loader import load_config
        configs = load_config(path)
    except Exception as exc:                                        # noqa: BLE001
        out["reason"] = f"{type(exc).__name__}: {exc}"[:400]
        return out
    out["readable"] = True
    # Document-type catalogues are read by the profile stage, never bound by a resolver.
    configs = [c for c in configs if getattr(c, "kind", "vocabulary") == "vocabulary"]
    out["names"] = sorted(c.name.lower() for c in configs)
    out["strategies"] = {c.name.lower(): getattr(c.strategy, "value", str(c.strategy))
                         for c in configs}
    out["sources"] = {c.name.lower(): (c.source or "") for c in configs}
    return out


#: Reserved vocabulary name meaning the writable default (`ResolverBinding.vocabulary`). A
#: binding pairing it with a controlled-vocabulary strategy is self-contradictory.
ALIAS_VOCABULARY = "alias"


def validate_profile_json(text: str) -> tuple[bool, str, dict]:
    """Does this JSON load as a `DomainProfile`? Returns (ok, message, key set summary).

    Passing validation does not prove the content arrived: `DomainProfile` uses pydantic's
    default `extra="ignore"`, so a misspelled key is dropped silently. Stage 4 therefore
    compares key sets itself, using the summary returned here.

    `_`-prefixed keys are documentation (the Stage 2 answer-template convention: `_how`,
    `_accepts`) and are reported as `documentation_keys`, not in `dropped_by_extra_ignore`.
    """
    import json

    from ekg.core.profile import DomainProfile

    try:
        obj = DomainProfile.model_validate_json(text)
    except Exception as exc:                                        # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"[:2000], {}
    supplied = set(json.loads(text)) if text.strip().startswith("{") else set()
    documentation = {k for k in supplied if k.startswith("_")}
    supplied -= documentation
    declared = set(DomainProfile.model_fields)
    return True, (f"validates as DomainProfile: name={obj.name} version={obj.version} "
                  f"entity_types={len(obj.entity_types)} genres={len(obj.genres)}"), {
        "supplied_keys": sorted(supplied),
        "declared_fields": sorted(declared),
        "dropped_by_extra_ignore": sorted(supplied - declared),
        "absent_using_default": sorted(declared - supplied),
        "documentation_keys": sorted(documentation),
    }


# ---------------------------------------------------------------- what this checkout does
# Two behavioural probes of `orchestrate.project` / `orchestrate.drivers`, here because `ports/`
# is the only place that imports ekg. Each answers one yes/no about the checkout by running
# engine code rather than inspecting source; the manifest prose stays in Stage 4. Neither reads
# the corpus, loads a vocabulary, or touches disk.

def engine_binds_profile_by_path() -> bool:
    """Can `EKG_PROJECT_<NAME>_PROFILE` name a profile file, or only a shelf entry?

    Probed by binding a `Project` to a `.json` path that does not exist and reading which way it
    fails: an engine resolving the value as a shelf name raises `KeyError` (unknown profile); one
    reading it as a path raises `ValueError` naming the path.
    """
    from pathlib import Path as _Path

    from ekg.orchestrate.project import Project

    probe = Project(name="_probe", sources_dir=_Path("."), data_dir=_Path("."),
                    profile_name="_no_such_profile_.json")
    try:
        probe.profile
    except ValueError:
        return True
    except Exception:                                               # noqa: BLE001
        return False
    return False                                # it resolved something; not our failure mode


def engine_ignores_a_resolver_row_naming_no_entity_type(row: dict) -> bool:
    """Does a `resolvers` row with a blank `entity_type` count as a controlled binding?

    If it did, `run_resolve` would raise `FatalError` for the entity type `""` on every profile
    this assay emits. `row` is passed in so the probe tests the row Stage 4 actually writes.
    """
    from ekg.core.profile import DomainProfile
    from ekg.orchestrate.drivers import _controlled_types

    class _P:                                  # `_controlled_types` reads `project.profile`
        profile = DomainProfile(name="_probe", version="0", entity_types=("x",),
                                resolvers=(dict(row),))

    return not _controlled_types(_P())


def registry_names() -> list[str]:
    """Every profile name already registered, for Stage 3's collision refusal.

    `register_profile` has no collision guard, so a synthesized name equal to an existing one
    would silently replace that profile in the same process. Stage 3 refuses such a name.
    """
    from ekg.profiles import list_profiles

    return sorted(list_profiles())


def _authority_name(value) -> str:
    return getattr(value, "value", str(value))


def _fmt_name(value) -> str:
    return getattr(value, "value", str(value))
