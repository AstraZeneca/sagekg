"""Unit tests for the query-stage hallucination guardrails (ekg/query/guardrails.py).

Covers the deterministic layers (L0 term ranking, L1 context gate, L4 citation binding, claim
decomposition, abstention detection, verdict parsing) — no LLM. The L3 verifier's LLM call is
exercised via a monkeypatched call_claude so the parsing/policy path is tested without a gateway.
"""
from __future__ import annotations

from ekg.query import guardrails as gr
from ekg.query.guardrails import Verdict


# --------------------------------------------------------------- L0: informative_terms
class _FakeStore:
    """Minimal store double for L0/L1: fixed node_count + a term→doc-freq map."""

    def __init__(self, total, df):
        self._total = total
        self._df = df

    def node_count(self):
        return self._total

    def term_doc_freq(self, term):
        return self._df.get(term.lower(), 0)


def test_l0_keeps_rare_entity_drops_stopwords():
    # surovatamig is ultra-rare; the rest are corpus-common → only the entity survives
    store = _FakeStore(100_000, {"surovatamig": 3, "any": 5000, "knowledge": 1000, "of": 80000})
    terms = gr.informative_terms(store, "any knowledge of surovatamig?")
    assert terms == ["surovatamig"]


def test_l0_keeps_multiple_comparably_rare_terms():
    # two comparably-rare entities → both kept (relative-IDF gate adapts per query)
    store = _FakeStore(100_000, {"surovatamig": 3, "mk": 40, "1045": 20, "compete": 900, "how": 60000})
    terms = gr.informative_terms(store, "how will MK-1045 compete with surovatamig?")
    assert "surovatamig" in terms and "1045" in terms
    assert "how" not in terms  # corpus-common drops out


def test_l0_never_empty_for_nonempty_query():
    store = _FakeStore(100, {})  # every term unknown (df 0) → all equally rare, keep >=1
    assert gr.informative_terms(store, "foo bar") != []


def test_l0_unknown_store_returns_all_tokens():
    class _NoStats:
        def node_count(self):
            return 0
    assert gr.informative_terms(_NoStats(), "alpha beta") == ["alpha", "beta"]


# --------------------------------------------------------------- L1: context_gate
def test_l1_gate_grounded_when_term_present():
    g = gr.context_gate(["surovatamig"], ["surovatamig is a CD19xCD3 TCE"])
    assert g.grounded and "surovatamig" in g.covered


def test_l1_gate_refuses_when_absent():
    g = gr.context_gate(["surovatamig"], ["unrelated text about crizotinib"])
    assert not g.grounded and g.missing == ["surovatamig"]


def test_l1_gate_vacuous_when_no_informative_terms():
    assert gr.context_gate([], ["anything"]).grounded


# --------------------------------------------------------------- L4: citation_supported
def test_l4_number_present_in_cited_body():
    assert gr.citation_supported("ORR was 53.6% in ITT", ["...ORR of 53.6% in the ITT population..."])


def test_l4_number_absent_fails():
    assert not gr.citation_supported("ORR was 99.9%", ["...ORR of 53.6%..."])


def test_l4_no_numbers_is_vacuously_true():
    assert gr.citation_supported("It is a bispecific antibody", ["anything"])


# --------------------------------------------------------------- decomposition / abstention
def test_decompose_strips_citations_and_footer():
    claims = gr._decompose("Surovatamig is a TCE [1]. Half-life is 11 days [2].\n\n## Sources\n- x")
    assert len(claims) == 2
    assert "[1]" not in claims[0] and "Sources" not in " ".join(claims)


def test_abstention_detected():
    assert gr._is_abstention("The SAGE knowledge base contains no evidence to answer this.")
    assert not gr._is_abstention("Surovatamig is a CD19xCD3 bispecific.")


# --------------------------------------------------------------- L3: verdict parsing + policy
def test_verify_abstention_is_faithful_without_llm(monkeypatch):
    # an abstaining answer makes no LLM call and scores faithfulness 1.0
    def _boom(*a, **k):
        raise AssertionError("verifier should not call the LLM on an abstention")
    monkeypatch.setattr(gr, "call_claude", _boom)
    rep = gr.GroundingVerifier().verify("The SAGE knowledge base contains no evidence to answer this.", ["ctx"])
    assert rep.faithfulness == 1.0 and rep.claims == []


_TWO_CLAIMS = "Surovatamig is a CD19xCD3 bispecific engager. Its half-life is about eleven days."


def test_verify_parses_mixed_verdicts(monkeypatch):
    fake = '[{"verdict":"GROUNDED","support":[1]},{"verdict":"UNSUPPORTED","support":[]}]'
    monkeypatch.setattr(gr, "call_claude", lambda *a, **k: fake)
    rep = gr.GroundingVerifier().verify(_TWO_CLAIMS, ["evidence one"])
    assert rep.faithfulness == 0.5
    assert rep.used_indices == [1]
    assert rep.claims[1].verdict is Verdict.UNSUPPORTED


def test_verify_fails_closed_on_bad_json(monkeypatch):
    # an unparseable verifier reply marks every claim UNSUPPORTED (fail closed)
    monkeypatch.setattr(gr, "call_claude", lambda *a, **k: "sorry, I cannot")
    rep = gr.GroundingVerifier().verify(_TWO_CLAIMS, ["evidence"])
    assert rep.faithfulness == 0.0
    assert all(c.verdict is Verdict.UNSUPPORTED for c in rep.claims)


def test_a_broken_auditor_is_distinguishable_from_a_damning_one(monkeypatch):
    """An unparseable verifier reply and an all-UNSUPPORTED verdict both score 0.0; the report's
    `parse_ok` and verbatim `raw` reply tell them apart."""
    monkeypatch.setattr(gr, "call_claude", lambda *a, **k: "sorry, I cannot")
    broken = gr.GroundingVerifier().verify(_TWO_CLAIMS, ["evidence"])
    assert broken.parse_ok is False and broken.raw == "sorry, I cannot"

    damning = '[{"verdict":"UNSUPPORTED","support":[]},{"verdict":"UNSUPPORTED","support":[]}]'
    monkeypatch.setattr(gr, "call_claude", lambda *a, **k: damning)
    judged = gr.GroundingVerifier().verify(_TWO_CLAIMS, ["evidence"])
    assert judged.faithfulness == broken.faithfulness == 0.0   # same score...
    assert judged.parse_ok is True                             # ...different provenance

    # a reply covering fewer claims than were asked about is also a parse failure, not a
    # judgment on the missing claims.
    monkeypatch.setattr(gr, "call_claude", lambda *a, **k: '[{"verdict":"GROUNDED","support":[1]}]')
    short = gr.GroundingVerifier().verify(_TWO_CLAIMS, ["evidence"])
    assert short.parse_ok is False and len(short.claims) == 2


# --------------------------------------------------------------- L4 hardening (citation binding)
def test_l4_number_must_be_LOCAL_to_its_subject():
    # a number present in the cited body but not near the claim's subject fails
    claim = "Gilead's $3.15 billion acquisition of Tubulis closed in April."
    # cited body has "3.15" but as an unrelated chemistry value, far from Gilead/Tubulis/acquisition
    body = ("The molecular glue payload had a cLogP of 3.15, exatecan 4.21. " + ("x " * 200) +
            "Separately, Gilead and Tubulis have a partnership in ADCs.")
    assert not gr.citation_supported(claim, [body])


def test_l4_number_local_to_subject_passes():
    claim = "TUB-040 achieved a confirmed ORR of 61% in the therapeutic range."
    body = "In 46 patients treated with TUB-040 at the therapeutic dose, the confirmed ORR was 61% (95% CI …)."
    assert gr.citation_supported(claim, [body])


def test_l4_generic_non_oncology_localization():
    # cooking domain — no medical vocab; same rule must work
    good = "Ratatouille simmers for 45 minutes with eggplant."
    bad = "Ratatouille was invented in 1903 by a Paris chef."
    body = "Ratatouille is a Provencal stew that simmers for 45 minutes with eggplant and zucchini."
    assert gr.citation_supported(good, [body])
    assert not gr.citation_supported(bad, [body])  # "1903" not near ratatouille/simmer in the source


def test_l4_no_anchor_terms_falls_back_permissive():
    # a claim with numbers but no distinctive words → permissive number-anywhere check (no false flag)
    assert gr.citation_supported("It was 25 and 50.", ["dose was 25 mg then 50 mg"])


def test_l4_apply_binding_flags_unbound_claim():
    from ekg.query.guardrails import ClaimVerdict, VerificationReport, Verdict, apply_citation_binding
    contexts = [
        "TUB-040 confirmed ORR was 61% at the therapeutic dose.",   # [1]
        "The payload cLogP was 3.15 in this assay.",                # [2] — 3.15 unrelated to acquisition
    ]
    report = VerificationReport(
        claims=[
            ClaimVerdict(claim="TUB-040 confirmed ORR was 61%.", verdict=Verdict.GROUNDED, support=[1]),
            ClaimVerdict(claim="Gilead's $3.15 billion acquisition of Tubulis closed.", verdict=Verdict.GROUNDED, support=[2]),
        ],
        faithfulness=1.0, used_indices=[1, 2],
    )
    res = apply_citation_binding(report, contexts)
    assert len(res.unbound) == 1 and "3.15 billion" in res.unbound[0].claim
    assert res.used_indices == [1]      # the bad claim's [2] dropped from the footer
    assert "not localized" in res.caveat
