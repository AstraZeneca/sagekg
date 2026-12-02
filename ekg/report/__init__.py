"""`sagekg report`: one HTML page that shows what is inside a knowledge base, stage by stage.

A helper, not a stage: it reads a store (never writes it) and can run while a build is still going,
on the build's snapshot. Its one model call, the Contents tab's reading (`interpret.py`), is made
only when asked for. See `docs/report.md`.
"""

from __future__ import annotations

from pathlib import Path

from ..core import DomainProfile
from ..store.sqlite_store import SqliteStore
from .gather import gather
from .prices import load_prices, price_basis, prices_path
from .render import render


def _profile_from_stamp(store: SqliteStore) -> tuple[DomainProfile | None, str | None]:
    """The profile the store was last built with, from its stamp (a shelf name or a file path),
    and why it could not be read here, when it could not."""
    from ..profiles import get_profile, load_profile

    try:
        row = store._conn.execute("SELECT bound_from FROM profile_stamps "
                                  "ORDER BY stamped_at DESC LIMIT 1").fetchone()
    except Exception:   # an old store without the table
        return None, None
    if not row or not row[0]:
        return None, None
    src = str(row[0])
    if src.endswith(".json") and not Path(src).exists():
        return None, "the file is not there"
    try:
        return (load_profile(src) if src.endswith(".json") else get_profile(src)), None
    except (KeyError, ValueError) as exc:
        return None, f"it does not load in this engine: {str(exc).splitlines()[0][:200]}"


def build_report(store_path: str | Path, *, name: str | None = None,
                 profile: DomainProfile | None = None, prices_file: str | Path | None = None,
                 interpret: bool = False, reading_dir: str | Path | None = None) -> str:
    """The report for the store at `store_path`, as HTML text. `prices_file` (else `$EKG_PRICES`)
    gives the prices (`ekg/report/prices.py`); without one, tokens are counted and not priced.
    `interpret` adds the Contents tab's model-written reading once resolve has run, saved in
    `reading_dir` (default: beside the store)."""
    store = SqliteStore.open_read_only(store_path)
    try:
        error = None
        if profile is None:
            prof, error = _profile_from_stamp(store)
        else:
            prof = profile
        prices_file = prices_path(prices_file)
        data = gather(store, prof, prices=load_prices(prices_file), price_basis=price_basis(prices_file),
                      profile_dir=Path(store_path).resolve().parent / "profile", profile_error=error,
                      profile_from_stamp=profile is None)
    finally:
        store.close()   # closed before the model call, so no read stays open on a store being built
    if interpret and data["entities"]["linked"] > 0:
        from .interpret import reading
        data["reading"] = reading(data.get("contents") or {},
                                  reading_dir or Path(store_path).resolve().parent,
                                  domain=prof.name if prof else None)
    return render(data, name=name or Path(store_path).resolve().parent.name,
                  store_path=str(Path(store_path).resolve()))


def write_report(store_path: str | Path, out: str | Path, **kw) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if kw.get("interpret"):
        kw.setdefault("reading_dir", out.parent)
    out.write_text(build_report(store_path, **kw), encoding="utf-8")
    return out


__all__ = ["build_report", "gather", "render", "write_report"]
