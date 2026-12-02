"""Resolve groups mentions into write units; the store ends up exactly as with one commit per
write, failures included."""

from __future__ import annotations

import random

import pytest

import ekg.resolve.stage as RS
from ekg.core import EntityRef, Node, SourceLocus, Tier
from ekg.llm import ClaudeError
from ekg.resolve import AliasResolver, ResolveStage
from ekg.store import SqliteStore


class _SometimesFailing:
    """Disambiguation fails for some surfaces (a recorded, skipped mention)."""

    def disambiguate(self, surface, entity_type, candidates, context):
        if surface.endswith("7"):
            raise ClaudeError("claude exited 1 (model=x): overloaded (exhausted)")
        return candidates[0].entity_id if candidates else None

    def expand(self, surface, entity_type, note_text=None):
        return None


def _seed(store: SqliteStore, rng: random.Random) -> None:
    ar = AliasResolver(store)
    for k in range(0, 40, 3):  # homonyms -> the adjudicator path
        ar.register_alias("trial", f"STUDY-{k}", f"e_s{k}_a")
        ar.register_alias("trial", f"STUDY-{k}", f"e_s{k}_b")
    for n in range(400):
        refs = [EntityRef(surface=rng.choice([f"STUDY-{rng.randrange(40)}", f"Drug {rng.randrange(60)}",
                                              f"drug {rng.randrange(60)}"]),
                          entity_type=rng.choice(["trial", "asset"])) for _ in range(rng.randrange(1, 4))]
        store.add_nodes([Node(node_id=f"N{n}", tier=Tier.PRIMARY, type="trial_result", body="x",
                              entity_refs=refs, source_provenance=SourceLocus(doc_id=f"d{n % 37}"))])


def _tables(store: SqliteStore) -> dict:
    q = {
        "entities": "SELECT rowid, entity_id, type, canonical_name, aliases, resolver_provenance FROM entities",
        "aliases": "SELECT rowid, entity_type, normalized_surface, entity_id, provenance FROM aliases",
        "refs": "SELECT rowid, * FROM node_entity_refs",
        "journal": "SELECT doc_id, stage, status, reason, error, attempts FROM journal ORDER BY doc_id, stage",
    }
    return {k: [tuple(r) for r in store._conn.execute(v)] for k, v in q.items()}


def _run(tmp_path, name, oncology, monkeypatch, batch):
    monkeypatch.setattr(RS, "_BATCH_MENTIONS", batch)
    monkeypatch.setattr(RS, "_BATCH_SECONDS", 1e9)
    store = SqliteStore(str(tmp_path / f"{name}.sqlite"))
    _seed(store, random.Random(42))
    rep = ResolveStage(store, oncology, adjudicator=_SometimesFailing()).run()
    return _tables(store), rep


def test_batched_store_equals_one_commit_per_write(tmp_path, oncology, monkeypatch):
    one, rep1 = _run(tmp_path, "one", oncology, monkeypatch, 1)
    many, rep2 = _run(tmp_path, "many", oncology, monkeypatch, 1000)
    assert rep1.failed and rep1.failed == rep2.failed and rep1.resolved == rep2.resolved
    assert one == many


def test_a_unit_the_database_ended_stops_the_run(store, oncology, monkeypatch):
    _seed(store, random.Random(1))
    monkeypatch.setattr(type(store), "transaction_open", lambda self: False)
    with pytest.raises(RuntimeError, match="ended the write unit"):
        ResolveStage(store, oncology).run()


def test_an_exception_rolls_back_only_the_open_unit(tmp_path, oncology, monkeypatch):
    monkeypatch.setattr(RS, "_BATCH_MENTIONS", 50)
    monkeypatch.setattr(RS, "_BATCH_SECONDS", 1e9)
    store = SqliteStore(str(tmp_path / "s.sqlite"))
    _seed(store, random.Random(42))
    real, calls = ResolveStage._resolve_one_safe, {"n": 0}

    def boom(self, ref, report, breaker):
        calls["n"] += 1
        if calls["n"] == 120:
            raise KeyboardInterrupt
        return real(self, ref, report, breaker)

    monkeypatch.setattr(ResolveStage, "_resolve_one_safe", boom)
    with pytest.raises(KeyboardInterrupt):
        ResolveStage(store, oncology).run()
    done = store._conn.execute("SELECT COUNT(*) FROM node_entity_refs").fetchone()[0]
    assert 0 < done <= 100  # the two committed units of 50; the third rolled back
    assert not store._conn.in_transaction
