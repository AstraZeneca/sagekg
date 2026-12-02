"""Acceptance by exposure: the rule that decides what a proposal must clear to be admitted.

Exposure, not proposer identity, selects the acceptance test. A statistical miner, an expert
who read the corpus, a prior profile and a blind LLM are all proposers at some rung of the
exposure ladder, and the rung decides what counts as evidence:

  `full` / `sampled`   The proposer saw the corpus, so agreement with it is circular. The
                       concentration must survive an exact label-permutation null,
                       FDR-controlled across the pool, on support counted in families.
  `aggregate`          Saw per-group summaries only. Same statistical bar, plus disclosure
                       that group-level counts were visible.
  `none`               Never saw this corpus. The proposal is a falsifiable prediction and the
                       corpus is a held-out test set.

For a blind proposal, 0% firing is a pass only when the target group is verified absent
(`target_expected_present=False`). For a group present in the corpus, blind vocabulary firing
at the null rate is a failed prediction. A whole failing set is evidence the group was named
wrong, which makes naming measurable (the prediction score).

Concentration is judged against the rate in the complement (documents outside the group), not
against zero and not against the corpus-wide rate: a corpus-wide denominator contains the
group's own hits and caps `lift` at `1 / prevalence`. See `stats.log_odds_effect`. The
corpus-wide rate is still reported per candidate as `null_rate`.

`adapt/checks.py` is the only caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .knobs import KNOBS

Outcome = Literal["admit", "reject", "review", "pass_absent", "failed_prediction"]

KNOBS.add(
    "accept.min_lift", unit="multiple of the rate OUTSIDE the group", default=1.5,
    kind="prereg", tuned_on="none",
    failure_low="a phrase barely above chance is admitted; with a large group even a 1.05x lift "
                "reaches a tiny p-value, and the cue then fires almost as often outside its "
                "genre as inside",
    failure_high="real genre vocabulary that a related genre also uses is rejected, and profiles "
                 "end up holding only the rarest cues rather than the most characteristic ones",
    help="Minimum ratio of the own-group incidence rate to the rate in the COMPLEMENT (the "
         "documents not in this group), with a half-document correction. A relative floor, so it "
         "carries across corpora of any size — unlike an absolute own-rate constant, which §15.5 "
         "forbids as a primary criterion — and, unlike the corpus-wide ratio it replaced, it does "
         "not vary with the group's share of the corpus.",
)
KNOBS.add(
    "accept.prediction_lift", unit="multiple of the rate OUTSIDE the group", default=2.0,
    kind="prereg", tuned_on="none",
    failure_low="blind vocabulary that fires at essentially the chance rate counts as a "
                "confirmed prediction, and the prediction score stops measuring anything",
    failure_high="correct blind vocabulary for a genre that is present but rare in the corpus is "
                 "scored as a failed prediction, and the group gets blamed for the corpus",
    help="Bar a blind (exposure=none) proposal must clear to count as a CONFIRMED prediction, in "
         "multiples of the rate outside the group. Higher than accept.min_lift on purpose: a "
         "prediction made without seeing the data should be held to a stronger standard when it "
         "claims a hit. Note this default was UNREACHABLE for a majority genre until the "
         "denominator was corrected on 2026-08-25 (see the module docstring), so any prediction "
         "score recorded before that date is not comparable with one recorded after.",
)


@dataclass(frozen=True)
class Verdict:
    outcome: Outcome
    reason: str
    #: True when this candidate may be shown to a reviewer as a proposal worth spending budget on.
    reviewable: bool

    def as_dict(self) -> dict:
        return {"outcome": self.outcome, "reason": self.reason, "reviewable": self.reviewable}


def acceptance(*, exposure: str, target_expected_present: bool,
               own_docs: int, own_rate: float, lift: float, q: float,
               leak_verdict: str, min_support_docs: int, fdr_q: float,
               min_lift: float, prediction_lift: float) -> Verdict:
    """Decide a candidate's outcome, with one rule per exposure rung.

    `leak_verdict` comes from `audit/cues.py`'s scorer, so a mined candidate and a hand-authored
    cue are judged by the same leak rule.
    """
    if exposure == "none":
        if not target_expected_present:
            # Verified-absence claim: the vocabulary should fire nowhere. `own_docs` is
            # corpus-wide incidence here (there is no target group). Any firing falsifies the
            # absence claim rather than counting as a weak prediction.
            if own_docs == 0:
                return Verdict("pass_absent",
                               "0% firing, and the target genre is VERIFIED absent from this "
                               "corpus, so out-of-corpus language cannot "
                               "move any in-corpus number", True)
            return Verdict("failed_prediction",
                           f"the genre was claimed ABSENT, but {own_docs} document(s) here contain "
                           f"this vocabulary ({own_rate:.1%} of the corpus). The absence claim is "
                           f"FALSIFIED, which means the group inventory is incomplete — a finding "
                           f"about the corpus, produced by a proposer that never read it", True)
        if own_docs == 0:
            return Verdict("failed_prediction",
                           "0% firing for a genre this corpus DOES contain. Either the "
                           "vocabulary is wrong or the group was named wrong; a whole failing "
                           "set points at the naming", False)
        if lift < prediction_lift:
            return Verdict("failed_prediction",
                           f"fires at {own_rate:.1%}, only {lift:.2f}x the rate outside the "
                           f"group — indistinguishable from chance, so the prediction is not "
                           f"confirmed", False)
        if leak_verdict == "REJECT":
            return Verdict("reject",
                           "prediction confirmed in the target genre but the term also leaks "
                           "above the reject rate elsewhere", False)
        return Verdict("admit",
                       f"blind prediction CONFIRMED: {own_rate:.1%}, {lift:.2f}x the rate "
                       f"outside the group, no "
                       f"disqualifying leak. Not circular — the corpus could not have influenced "
                       f"the proposal", True)

    # full / sampled / aggregate: in-sample, so the statistics carry the whole burden.
    if own_docs < min_support_docs:
        return Verdict("reject", f"support {own_docs} < {min_support_docs} documents; the "
                                 f"statistic may be sound and the phrase is still an accident "
                                 f"of a few files", False)
    if q > fdr_q:
        return Verdict("reject", f"q={q:.4g} > {fdr_q:g}: at this pool size the concentration is "
                                 f"within what chance produces", False)
    if lift < min_lift:
        return Verdict("reject", f"lift {lift:.2f}x < {min_lift:g}x the rate outside the group: "
                                 f"significant but "
                                 f"barely concentrated, so it will fire nearly as often outside "
                                 f"the genre as inside", False)
    if leak_verdict == "REJECT":
        return Verdict("reject", "leaks into another group at or above the reject rate", False)
    if leak_verdict == "watch":
        return Verdict("review", "concentration is real and there is a sub-threshold leak; a "
                                 "human decides whether the leak matters", True)
    return Verdict("admit", "concentrated beyond the permutation null after FDR control, with "
                            "adequate family support and no measurable leak", True)
