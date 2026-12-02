"""Profile adaptation assay: four sequential stages, one CLI command each.

    profile-measure   Stage 1 MEASURABLE   corpus -> measurables.json
    profile-decide    Stage 2 NORMATIVE    measurables.json -> rulings.json
    profile-assemble  Stage 3 SYNTHESIZED  measurables + rulings -> handoff.json
    profile-emit      Stage 4 COMPUTED     handoff.json -> <name>@<version>.json + 2 more

The stage order is fixed: `version` hashes `name`, `name` is synthesized from ratified
content, and ratification needs measured evidence in front of the human. No stage may look
downstream.

Shared pure core used by the stages:

  `stats.py`          log-odds effect vs the complement, BH-FDR, family bootstrap
  `accept.py`         acceptance by exposure rung (exposure, not proposer identity, selects
                      the acceptance test)
  `audit/cues.py`     the leak scorer, so a proposed cue and a hand-authored cue are comparable
  `ports/model.py`    the single model seam: content-addressed cassette, tools denied, so an
                      `exposure=none` call cannot read the corpus it is scored on
  `corpus.py`         CorpusView + head/tail windows
  `contract.py`       canonical_hash, the one digest function used across the assay
"""

from __future__ import annotations

ASSAY = "profile_v2"

__all__ = ["ASSAY"]
