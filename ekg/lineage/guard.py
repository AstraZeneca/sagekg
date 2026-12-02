"""Must-not-be-a-revision vetoes.

Same contract as `harmonize/guard.py`: the guard only vetoes, and returns the reason so the
caller can record why a proposal was rejected. A vetoed pair never reaches the adjudicator.

The vetoes are deliberately conservative: a wrong revision link retires a live statement in
favour of an unrelated document, which is worse than a missed link.
"""

from __future__ import annotations

from .signals import LineageCandidate, two_separate_events

#: Below this entity-anchor overlap two documents are not about the same thing. A revision keeps
#: its subject; it may add or drop entities, so this is an overlap floor, not an equality test.
_ANCHOR_OVERLAP_MIN = 0.34


def _overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def veto_reason(cand: LineageCandidate, *, event_roles: frozenset[str] = frozenset()) -> str | None:
    """Why this pair cannot be a revision pair, or None if nothing rules it out.

    `event_roles` are the date roles the profile says date one event (`DateRules.event_roles`)."""
    new, old = cand.new, cand.old

    if new.content_hash and new.content_hash == old.content_hash:
        # Byte-identical content under two names is a duplicate, not a revision.
        return "identical content hash — a duplicate of the same document, not a later revision"

    if new.doc_id == old.doc_id:
        return "same document"

    # A deck from one meeting is not a revision of a deck from another meeting. `propose` drops
    # these pairs itself, and `resolve._drop_vetoed` removes stored ones; the guard states it too.
    if two_separate_events(new, old, event_roles):
        return (f"records of two separate events (dated {new.date_role} and {old.date_role}, at "
                f"different times)")

    if new.entity_ids and old.entity_ids:
        ov = _overlap(new.entity_ids, old.entity_ids)
        if ov < _ANCHOR_OVERLAP_MIN:
            return (f"entity anchors barely overlap ({ov:.2f}) — two documents about different "
                    f"subjects, however similar their wording")

    # Competing identifiers: each side carries an identifier-shaped token the other does not, and
    # none is shared: two distinct records (VOL-301 and VOL-302). Sibling records written from one
    # template can look more alike than a document and its own revision.
    only_new = {x for x in new.ids if x not in old.ids}
    only_old = {x for x in old.ids if x not in new.ids}
    if only_new and only_old and not cand.shared_ids:
        return (f"each document carries its own identifier and they share none "
                f"({sorted(only_new)[:2]} vs {sorted(only_old)[:2]}) — distinct records")

    return None


def veto(cands: list[LineageCandidate], *, event_roles: frozenset[str] = frozenset()
         ) -> tuple[list[LineageCandidate], dict[tuple[str, str], str]]:
    """Split proposals into (survivors, {(new_doc_id, old_doc_id): reason})."""
    ok: list[LineageCandidate] = []
    blocked: dict[tuple[str, str], str] = {}
    for c in cands:
        reason = veto_reason(c, event_roles=event_roles)
        if reason is None:
            ok.append(c)
        else:
            blocked[(c.new.doc_id, c.old.doc_id)] = reason
    return ok, blocked
