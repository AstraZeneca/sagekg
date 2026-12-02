"""One SIGTERM or one Ctrl-C ends a parallel `claims` or `generate` run within one build,
and a stop during one entity's claims write keeps its old claims."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap

import pytest

_SEED = textwrap.dedent("""
    import os, signal, sys, threading, time
    from datetime import date
    from ekg import cli
    from ekg.claims import ClaimsStage, NumericClaimJudge
    from ekg.claims.stage import ClaimsReport
    from ekg.core import Authority, DocFormat, Entity, EntityRef, Node, ResolutionMethod, Source, SourceLocus, Tier
    import ekg.profiles
    from pathlib import Path
    from ekg.profiles import load_profile
    from ekg.store import SqliteStore

    store = SqliteStore(sys.argv[2])
    eids = []
    for e in range(60):
        eid = f"e{e}"; eids.append(eid)
        store.upsert_entity(Entity(entity_id=eid, type="trial", canonical_name=f"TRIAL-{e}"))
        doc = f"d_{e}"
        store.add_source(Source(doc_id=doc, filename=doc, rel_path=doc, content_hash=doc, format=DocFormat.PDF,
                                doc_date=date(2025, 1, 1), authority=Authority.MEDIUM))
        store.add_nodes([Node(node_id=f"n_{e}", tier=Tier.PRIMARY, type="trial_result",
                              body=f"TRIAL-{e} OS HR 0.5{e % 9}.",
                              entity_refs=[EntityRef(surface=f"TRIAL-{e}", entity_type="trial", entity_id=eid,
                                                     resolution=ResolutionMethod.ALIAS)],
                              source_provenance=SourceLocus(doc_id=doc, page=1))])
    profile = load_profile(Path(ekg.profiles.__file__).parent / "pharma.json")

    def stop():
        time.sleep(0.5)
        os.kill(os.getpid(), getattr(signal, "SIG" + sys.argv[1]))

    cli._stop_on_sigterm()
""")

_CLAIMS = _SEED + textwrap.dedent("""
    class SlowJudge(NumericClaimJudge):
        def judge(self, cluster):
            time.sleep(0.1)
            return super().judge(cluster)

    threading.Thread(target=stop, daemon=True).start()
    ClaimsStage(store, profile, judge=SlowJudge())._run_parallel(eids, 4, ClaimsReport())
""")

_GENERATE = _SEED + textwrap.dedent("""
    from ekg.generate import PageGenerator
    from ekg.generate.generator import GenerateReport
    ClaimsStage(store, profile, judge=NumericClaimJudge()).run(eids)

    build = PageGenerator._build_page

    def slow_build(self, *a, **k):   # one "model call" per page
        time.sleep(0.1)
        return build(self, *a, **k)
    PageGenerator._build_page = slow_build

    threading.Thread(target=stop, daemon=True).start()
    PageGenerator(store, profile)._generate_parallel(eids, 4, GenerateReport())
""")


@pytest.mark.parametrize("stage", ["claims", "generate"])
@pytest.mark.parametrize("sig", ["TERM", "INT"])
def test_one_signal_ends_a_parallel_run(tmp_path, stage, sig, oncology):
    fake = tmp_path / "bin" / "claude"          # anything that calls the real model fails at once
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake.parent}{os.pathsep}{os.environ['PATH']}"}
    env.pop("CLAUDE_SETTINGS", None)
    script = _CLAIMS if stage == "claims" else _GENERATE
    proc = subprocess.Popen([sys.executable, "-c", script, sig, str(tmp_path / "kb.sqlite")],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        rc = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        pytest.fail(f"a parallel {stage} run did not end on one SIG{sig}")
    assert rc == (143 if sig == "TERM" else -signal.SIGINT) or (sig == "INT" and rc == 130)


def test_a_stop_during_one_entitys_claims_write_keeps_its_old_claims(store, oncology):
    from datetime import date

    from ekg.claims import ClaimsStage
    from ekg.core import Authority, DocFormat, Entity, EntityRef, Node, ResolutionMethod, Source, SourceLocus, Tier

    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    for k, body in enumerate(["TRIAL-1 OS HR 0.58.", "TRIAL-1 PFS HR 0.61."]):
        doc = f"d{k}"
        store.add_source(Source(doc_id=doc, filename=doc, rel_path=doc, content_hash=doc,
                                format=DocFormat.PDF, doc_date=date(2025, 1, 1 + k), authority=Authority.LOW))
        store.add_nodes([Node(node_id=f"n{k}", tier=Tier.PRIMARY, type="trial_result", body=body,
                              entity_refs=[EntityRef(surface="TRIAL-1", entity_type="trial", entity_id="e1",
                                                     resolution=ResolutionMethod.ALIAS)],
                              source_provenance=SourceLocus(doc_id=doc, page=1))])
    stage = ClaimsStage(store, oncology)
    stage.run(["e1"])
    before = sorted(n.node_id for n in store.get_nodes_for_entity("e1", tier="derived", type="claim"))
    assert before

    store.add_nodes([Node(node_id="n9", tier=Tier.PRIMARY, type="trial_result", body="TRIAL-1 ORR 40%.",
                          entity_refs=[EntityRef(surface="TRIAL-1", entity_type="trial", entity_id="e1",
                                                 resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id="d0", page=2))])
    real_add = store.add_nodes

    def stop_mid_write(*a, **k):
        raise KeyboardInterrupt
    store.add_nodes = stop_mid_write
    with pytest.raises(KeyboardInterrupt):
        stage.run(["e1"])
    store.add_nodes = real_add
    after = sorted(n.node_id for n in store.get_nodes_for_entity("e1", tier="derived", type="claim"))
    assert after == before   # the delete of the old claims was rolled back with the failed add
