"""Harmonization: domain-agnostic entity merging.

Block possibly-duplicate entities (deterministic) → veto must-not-merge pairs (deterministic)
→ adjudicate each cluster (LLM) → auto-apply only high-confidence, un-vetoed merges and route
the rest to human review. Propose-only by default; `apply=True` to
mutate via `store.merge_entity`. See `stage.py` for the full pipeline. `manual.py` merges the
pairs a person names, through the same guard and `merge_entity`.
"""

from .blocking import block, entity_facts, grounding_of
from .guard import cluster_veto, veto_reason
from .manual import (
    ManualMerge,
    ManualMergeReport,
    MergePlan,
    apply_manual_merges,
    plan_manual_merges,
    read_merge_file,
)
from .review import (
    ApplyReport,
    ReviewItem,
    apply_reviews,
    approve_review,
    export_reviews,
    list_review_items,
    reject_review,
)
from .stage import (
    HARMONIZE_ADJUDICATOR_VERSION,
    ClusterResult,
    HarmonizeLLM,
    HarmonizeReport,
    MergeProposal,
    cluster_key,
    run_harmonize,
)

__all__ = [
    "block",
    "entity_facts",
    "grounding_of",
    "cluster_veto",
    "veto_reason",
    "list_review_items",
    "approve_review",
    "reject_review",
    "export_reviews",
    "apply_reviews",
    "ReviewItem",
    "ApplyReport",
    "read_merge_file",
    "plan_manual_merges",
    "apply_manual_merges",
    "ManualMerge",
    "MergePlan",
    "ManualMergeReport",
    "run_harmonize",
    "cluster_key",
    "HARMONIZE_ADJUDICATOR_VERSION",
    "HarmonizeLLM",
    "HarmonizeReport",
    "ClusterResult",
    "MergeProposal",
]
