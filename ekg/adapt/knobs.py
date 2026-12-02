"""Every tunable value in the assay, declared once, with its tier and where its default came from.

Each knob is declared with:

  * `unit`            — what the number means
  * `kind`            — one of three tiers (below)
  * `failure_low` / `failure_high` — what breaks in each direction
  * `tuned_on`        — the corpus id its default came from, or `"none"`
  * `binding`         — if true, this value decides which candidates pass, so a run that left
                        it at its default lists it in `binding_accepted_at_default`

Tiers:
  `structural`  the rule follows from the mechanism; nothing to tune. Example: "drop an n-gram
                that adds no documents beyond a longer n-gram containing it".
  `prereg`      a constant that must be chosen and frozen before any candidate is visible,
                e.g. `MIN_LEAK_SUPPORT = 30`.
  `calibrated`  derived from the corpus at run time; the knob parameterises an estimator
                (a significance level, a prior strength), not an outcome. Preferred.

Each run records every knob it read, its value, and its source: `override` (`--set`),
`prereg` (a pre-registration file), or `default`. Binding knobs left at `default` are also
listed by name. Whether a value was chosen after seeing an outcome cannot be checked here;
`tuned_on` is the author's declaration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

from .contract import canonical_hash

Tier = Literal["structural", "prereg", "calibrated"]

#: Tiers, ordered by how much of a defence the author owes for the default.
_TIERS: tuple[Tier, ...] = ("structural", "prereg", "calibrated")


@dataclass(frozen=True)
class KnobSpec:
    """One declared knob. Immutable; the registry holds specs, `Knobs` holds values."""

    id: str
    unit: str
    default: object
    kind: Tier
    failure_low: str
    failure_high: str
    tuned_on: str = "none"
    binding: bool = False
    help: str = ""

    def __post_init__(self) -> None:
        if self.kind not in _TIERS:
            raise ValueError(f"{self.id}: kind must be one of {_TIERS}, got {self.kind!r}")
        if not self.unit:
            raise ValueError(f"{self.id}: a knob with no unit cannot be checked by a reader")
        if self.kind != "structural" and not (self.failure_low and self.failure_high):
            raise ValueError(
                f"{self.id}: a non-structural knob must document what breaks in BOTH "
                f"directions. If you cannot say, the value is not understood well enough."
            )
        if self.binding and self.kind == "structural":
            raise ValueError(f"{self.id}: a structural rule has nothing to pre-register")

    def as_dict(self) -> dict:
        return {
            "id": self.id, "unit": self.unit, "default": self.default, "kind": self.kind,
            "failure_low": self.failure_low, "failure_high": self.failure_high,
            "tuned_on": self.tuned_on, "binding": self.binding, "help": self.help,
        }


class KnobRegistry:
    """The one place every knob in the assay is known.

    Modules declare their knobs at import time; `knobs` prints the whole table, so the
    documentation of what is tunable is generated from the code that uses it.
    """

    def __init__(self) -> None:
        self._specs: dict[str, KnobSpec] = {}

    def declare(self, spec: KnobSpec) -> KnobSpec:
        prior = self._specs.get(spec.id)
        if prior is not None and prior != spec:
            raise ValueError(
                f"knob {spec.id} declared twice with different specs — one id, one meaning"
            )
        self._specs[spec.id] = spec
        return spec

    def add(self, id: str, *, unit: str, default: object, kind: Tier,
            failure_low: str = "", failure_high: str = "", tuned_on: str = "none",
            binding: bool = False, help: str = "") -> KnobSpec:
        return self.declare(KnobSpec(
            id=id, unit=unit, default=default, kind=kind, failure_low=failure_low,
            failure_high=failure_high, tuned_on=tuned_on, binding=binding, help=help,
        ))

    def __contains__(self, id: str) -> bool:
        return id in self._specs

    def __getitem__(self, id: str) -> KnobSpec:
        return self._specs[id]

    def specs(self, prefix: str = "") -> tuple[KnobSpec, ...]:
        return tuple(s for i, s in sorted(self._specs.items()) if i.startswith(prefix))

    @property
    def binding_ids(self) -> tuple[str, ...]:
        return tuple(sorted(i for i, s in self._specs.items() if s.binding))

    def table(self, prefix: str = "") -> list[dict]:
        """Every declared knob as a row — the generated documentation."""
        return [s.as_dict() for s in self.specs(prefix)]

    def tuned_on_disclosure(self) -> dict[str, list[str]]:
        """Knob ids grouped by the corpus their defaults were tuned on (`"none"` if untuned)."""
        out: dict[str, list[str]] = {}
        for s in self.specs():
            out.setdefault(s.tuned_on, []).append(s.id)
        return {k: sorted(v) for k, v in sorted(out.items())}


#: The process-wide registry. Modules call `KNOBS.add(...)` at import time.
KNOBS = KnobRegistry()


@dataclass(frozen=True)
class Resolved:
    """One knob's value plus where it came from."""

    spec: KnobSpec
    value: object
    source: Literal["default", "override", "prereg"]


class Knobs:
    """Resolved knob values for one run, with per-value provenance and a digest.

    Resolution order, later wins: spec default -> pre-registration file -> explicit override
    (CLI). The source of each final value is kept so the artefact distinguishes a default
    from a pre-registered or overridden value.
    """

    def __init__(self, registry: KnobRegistry = KNOBS, *,
                 prereg: Mapping[str, object] | None = None,
                 overrides: Mapping[str, object] | None = None) -> None:
        self._registry = registry
        self._prereg = dict(prereg or {})
        self._overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
        for k in (*self._prereg, *self._overrides):
            if k not in registry:
                raise KeyError(f"unknown knob {k!r} — declare it in the module that uses it")
        self._cache: dict[str, Resolved] = {}

    # -- access ----------------------------------------------------------------------------

    def resolve(self, id: str) -> Resolved:
        if id in self._cache:
            return self._cache[id]
        spec = self._registry[id]
        if id in self._overrides:
            r = Resolved(spec, self._overrides[id], "override")
        elif id in self._prereg:
            r = Resolved(spec, self._prereg[id], "prereg")
        else:
            r = Resolved(spec, spec.default, "default")
        self._cache[id] = r
        return r

    def __getitem__(self, id: str) -> object:
        return self.resolve(id).value

    def f(self, id: str) -> float:
        return float(self.resolve(id).value)  # type: ignore[arg-type]

    def i(self, id: str) -> int:
        return int(self.resolve(id).value)  # type: ignore[arg-type]

    def s(self, id: str) -> str:
        return str(self.resolve(id).value)

    def b(self, id: str) -> bool:
        return bool(self.resolve(id).value)

    # -- provenance ------------------------------------------------------------------------

    def touched(self) -> tuple[str, ...]:
        """Knobs this run actually read. A declared-but-unread knob influenced nothing."""
        return tuple(sorted(self._cache))

    def report(self, *, all_declared: bool = False) -> dict:
        """The block every artefact carries. `all_declared=True` also lists untouched knobs."""
        ids = sorted(self._registry._specs) if all_declared else self.touched()
        rows = []
        for i in ids:
            r = self.resolve(i) if i in self._cache or all_declared else None
            if r is None:
                continue
            rows.append({
                **r.spec.as_dict(), "value": r.value, "source": r.source,
                "read_this_run": i in self._cache,
            })
        # Binding knobs that no `--set` or `--prereg` supplied.
        weak = [r["id"] for r in rows if r["binding"] and r["source"] == "default"]
        return {
            "knobs": rows,
            "digest": self.digest(),
            "n_binding": len(self._registry.binding_ids),
            "binding_accepted_at_default": sorted(weak),
            "tuned_on_disclosure": self._registry.tuned_on_disclosure(),
            "interpretation": (
                "digest covers every knob READ this run, with its value. Two artefacts with "
                "the same digest were produced under the same parameterisation; a different "
                "digest means at least one knob moved, whether or not anyone meant it to."
            ),
        }

    def digest(self) -> str:
        return canonical_hash({i: self.resolve(i).value for i in self.touched()})


def prereg_stub(registry: KnobRegistry = KNOBS) -> dict:
    """A pre-registration skeleton: every binding knob, at its default, ready to be edited.

    Lists every binding knob so none is left out of the pre-registration.
    """
    return {
        "_note": "A0 pre-registration. Freeze before any candidate is visible. Amend by "
                 "appending to a numbered deviation list, never by editing in place.",
        "knobs": {i: registry[i].default for i in registry.binding_ids},
        "_all_declared": {s.id: s.as_dict() for s in registry.specs()},
    }
