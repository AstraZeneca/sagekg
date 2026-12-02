"""P0, P0b, P0c and P1-P12 plus four word-named prompts: the prompt specifications, as data.

P-numbers are Stage 1 probes: each asks the corpus something. `CONSOLIDATE` shortlists Stage 1's
own proposals; `NAME`, `EXTRACT_PROMPT` and `GENRE_SET_REVIEW` are Stage 3 calls over
already-ratified content. The naming split lets a reader of a call ledger tell a measurement from
a synthesis.

One loop (`stage1.py`) drives all prompts, so each is a record rather than a function: every
prompt inherits the same frame, and a prompt can be reviewed as text.

The shared frame:

* The model is never told the domain; naming it would inject the answer to P1 and P3.
* Examples come from a fixed multi-sector pool (shipping, finance, manufacturing, pharma, legal)
  and are never drawn from the corpus under test.
* Bad examples carry their reason.
* Refusal is a valid answer (`refused: true` with a reason). An empty leaf is legal for
  everything except `entity_types`.
* Every item carries evidence; an item without it is dropped.
* The contamination ban, quoted from the engine's authoring rule.
* Strict JSON, one object, no prose, so a parse failure is a signal.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

# --------------------------------------------------------------------------- the frame

#: The `GenreSpec` authoring rule (`ekg/core/profile.py`): cues must be human-written language,
#: never serializer keys or one vendor's field labels.
CONTAMINATION_BAN = (
    "Propose only language a human author of the document would actually write. "
    "NEVER propose a serializer key, a JSON/XML field name, an API parameter, a database "
    "column, or one vendor's field label. Those make the system a parser for one source "
    "instead of a classifier for a kind of document. If a phrase only appears because of "
    "how the file was exported, it is disqualified no matter how reliably it appears."
)

SHARED_FRAME = f"""You are analysing a set of documents from an organisation. You are NOT told what
industry or subject area they come from, and you must not assume one: whatever domain they
belong to is part of what you are being asked to report, not something to take for granted.

Work only from the text you are given. Do not use outside knowledge to fill gaps.

{CONTAMINATION_BAN}

If the material you are given does not support an answer, say so: return
{{"items": [], "refused": true, "note": "<why>"}}. An honest refusal is a useful result.
A guess is not.

Every item you return must carry `evidence`: the ids of the documents that justify it, and
where the task asks for it, the exact quoted text. An item with no evidence will be discarded.

Reply with ONE JSON object and nothing else. No preamble, no explanation outside the JSON,
no markdown fence."""


@dataclass(frozen=True)
class PromptSpec:
    """One prompt. `fanout` decides how many times it runs per sample round."""

    id: str
    #: Leaf id from `leaves.py`, or None for P0, P0b and P0c, which produce the grouping.
    leaf: str | None
    fanout: str  # "corpus" | "genre" | "entity_type" | "doc"
    task: str
    #: JSON shape of one element of `items`, as a literal the model can copy.
    item_shape: str
    examples: str = ""
    #: Extra keys (beyond `value`/`evidence`) this prompt's items are allowed to carry.
    item_fields: tuple[str, ...] = ()
    #: `(item field, engine vocabulary kind)` for every field the engine types as a closed enum.
    #: `render_prompt` lists the allowed values, read from the engine via
    #: `ports/profile.engine_vocabularies()`. Add a pair only for a field Stage 3 passes
    #: through `enum_or_drop`.
    enum_fields: tuple[tuple[str, str], ...] = ()
    optional: bool = False
    #: Human-readable name. `id` stays the stable key that artefacts record and `BY_PROBE`
    #: indexes. Empty means the id is already descriptive (`CONSOLIDATE`).
    title: str = ""
    notes: str = ""
    #: Filled from `leaves.py` at build time; here so the prompt can state its own cap.
    target: int | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)
    #: False for prompts whose provenance is carried forward in code (e.g. CONSOLIDATE from the
    #: proposals it merged), so the model is not asked to re-assert evidence it was not shown.
    requires_evidence: bool = True

    @property
    def display(self) -> str:
        """What to print, log, or write into an artefact field a human will read."""
        return self.title or self.id


# --------------------------------------------------------------------------- P0

P0 = PromptSpec(
    id="P0", title="LABEL_DOCUMENT_KIND", leaf=None, fanout="doc",
    task=(
        "Name the KIND of document this is, in 1 to 4 words, as someone who files documents "
        "for a living would name it. Describe its form and function, not its subject matter: "
        "two documents about completely different topics can be the same kind of document, "
        "and that is the distinction being asked for."
    ),
    item_shape='{"value": "<1-4 words>", "evidence": ["<quoted phrase from the text>"]}',
    examples=(
        'GOOD  "cargo manifest"          -- a form-and-function name\n'
        'GOOD  "quarterly earnings call transcript"\n'
        'GOOD  "purchase order"\n'
        'GOOD  "clinical trial protocol"\n'
        'BAD   "container shipping"      -- that is the SUBJECT, not the kind of document\n'
        'BAD   "important document"      -- says nothing that distinguishes it from any other\n'
        'BAD   "text file"               -- the storage format, not the document kind'
    ),
    notes=(
        "Runs once per SAMPLED DOCUMENT, on head+tail only. Two reasons for head+tail rather "
        "than the whole text, and only the second is about cost: genre lives in the "
        "boilerplate (letterhead, form number, signature block, distribution list) while "
        "topic lives in the body, so reading the middle actively imports the confound this "
        "prompt exists to avoid. Embedding whole documents clusters on subject matter; "
        "clustering these short labels clusters on document kind."
    ),
)

# --------------------------------------------------------------------------- P0b

P0b = PromptSpec(
    id="P0b", title="GROUP_DOCUMENT_KINDS", leaf=None, fanout="corpus", requires_evidence=False,
    task=(
        "Below is a list of document-kind labels. Each line is one label id, how many documents "
        "were given that label, and the wordings people used for it. The labels came from "
        "asking, one document at a time, what kind of document it is, so one kind of document "
        "often appears under several labels.\n\n"
        "Group the labels into PARENT kinds of document:\n"
        "  1. Put labels that name the same kind of document, or a narrower version of it, under "
        "one parent (\"ocean bill of lading\" and \"house bill of lading\" are one kind).\n"
        "  2. Group by FORM AND FUNCTION, never by subject: an inspection plan, an inspection "
        "report and an inspection checklist are three kinds of document about one subject.\n"
        "  3. Name each parent in 1 to 4 words, as someone who files documents for a living "
        "would name the kind.\n"
        "  4. Every label id goes in exactly one parent. A label that fits no other may be a "
        "parent on its own.\n"
        "  5. Use at most the number of parents given below. Prefer fewer, broader parents to "
        "many one-label parents, but never put two different kinds of document under one "
        "parent just to stay under the limit."
    ),
    item_shape=('{"value": "<parent name, 1-4 words>", "members": ["k1", "k7"], '
                '"parent_id": "<an id from PARENTS ALREADY IN USE, or empty>", '
                '"catalogue_id": "<an id from the REFERENCE LIST, or empty>", '
                '"reason": "<what the members have in common>"}'),
    examples=(
        'GOOD  {"value": "bill of lading", "members": ["k2", "k9", "k31"], '
        '"reason": "ocean, house and master bills are one transport document"}   # shipping\n'
        'GOOD  {"value": "trade confirmation", "members": ["k4", "k12"], '
        '"reason": "both confirm the terms of one executed trade"}   # finance\n'
        'GOOD  {"value": "work order", "members": ["k5"], '
        '"reason": "no other label names this kind"}   # manufacturing\n'
        'BAD   {"value": "vessel documents", "members": ["k2", "k6", "k8"]}   -- groups by '
        'SUBJECT: a bill of lading, a crew list and a survey report are different kinds\n'
        'BAD   {"value": "other", "members": ["k3", "k10", "k11"]}   -- a catch-all names no '
        'kind of document; leave unrelated labels as parents of their own'
    ),
    item_fields=("members", "parent_id", "catalogue_id", "reason"),
    notes=(
        "Runs after P0, on the labels only: no document text, path or file name is shown, so "
        "the grouping stays a function of what the documents are and cannot score the "
        "file-name probe (P5) against itself. Code checks every reply: an unknown label id is "
        "dropped, a label placed twice stays in its first parent, and a label left out becomes "
        "a parent on its own. An optional REFERENCE LIST of document types may follow; use one "
        "of its ids only when a parent is that kind of document."
    ),
)

# --------------------------------------------------------------------------- P0c

P0c = PromptSpec(
    id="P0c", title="PLACE_SMALL_KINDS", leaf=None, fanout="corpus", requires_evidence=False,
    task=(
        "Below is a list of SMALL parent kinds of document: each is too small on its own to "
        "become a genre. The CONTEXT lists the KEPT parents, which already are.\n\n"
        "For each small parent, do one of three things:\n"
        "  1. FOLD it into a kept parent when it IS that kind of document, or a narrower version "
        "of it: give the kept parent's id as `into`.\n"
        "  2. POOL it with other small parents that are the same kind of document, or share one "
        "form and function: list them together under a new parent name, with `into` empty.\n"
        "  3. LEAVE it out of your reply only when it fits no kept parent and has no sibling.\n\n"
        "Pooling is the main task: most small parents are narrower kinds of one family (a work "
        "order, a change order and a purchase order are all orders). Go through every small "
        "parent and pool siblings. The documents may come from several lines of work at once; "
        "never fold or pool kinds from different lines of work."
    ),
    item_shape=('{"value": "<parent name, 1-4 words>", "members": ["s3", "s9"], '
                '"into": "<a kept parent id, or empty>", "reason": "<what makes them one kind>"}'),
    examples=(
        'GOOD  {"value": "bill of lading", "members": ["s4"], "into": "g2", '
        '"reason": "a house bill is a bill of lading"}   # shipping\n'
        'GOOD  {"value": "trade confirmation", "members": ["s1", "s7"], "into": "", '
        '"reason": "both confirm one executed trade"}   # finance\n'
        'BAD   {"value": "report", "members": ["s2", "s5", "s8"], "into": ""}   -- an inspection '
        'report, an earnings report and a crew report are three kinds; a shared word is not a '
        'shared kind\n'
        'BAD   {"value": "work order", "members": ["s6"], "into": "g1"}   -- a maintenance log '
        'is not a work order, however small it is'
    ),
    item_fields=("members", "into", "reason"),
    notes=(
        "Runs after P0b, on parent names, sizes and example labels only. Code checks every "
        "reply: an unknown id is dropped, two kept parents are never joined, a pooled parent "
        "that still falls below the floor is not kept, and a move stands only when most runs "
        "make it."
    ),
)

# --------------------------------------------------------------------------- P1-P12

P1 = PromptSpec(
    id="P1", title="ENTITY_TYPES", leaf="entity_types", fanout="corpus", target=20,
    task=(
        "List the kinds of THING these documents are about — the classes of real-world entity "
        "that recur across them and that someone would want to look up by name. NAMING EVERY "
        "CLASS YOU CAN SEE IS THE TASK — the instances are evidence for a class, never the "
        "answer in themselves, so never stop at the few obvious classes in order to quote more "
        "instances of them. For each class give two to four instances you found in the text, "
        "quoted exactly, and prefer the most prominent ones."
    ),
    item_shape=('{"value": "<snake_case class name>", "instances": ["<exact quote>", '
                '"<exact quote>", "<2-4 in total>"], "evidence": ["<doc id>"]}'),
    examples=(
        'GOOD  {"value": "vessel", "instances": ["MV Northern Star", "MV Kestrel", '
        '"MV Alta Mira", "MV Corvus"]}   # shipping\n'
        'GOOD  {"value": "counterparty", "instances": ["Meridian Capital LLC", "Aster Bank", '
        '"Volker Trading AG", "Northgate Partners"]}   # finance\n'
        'GOOD  {"value": "work_order", "instances": ["WO-4471", "WO-4472", "WO-4488", '
        '"WO-4501"]}   # manufacturing\n'
        'GOOD  {"value": "indication", "instances": ["metastatic melanoma", "NSCLC", '
        '"plaque psoriasis", "type 2 diabetes mellitus"]}   # pharma\n'
        'GOOD  {"value": "statute", "instances": ["15 U.S.C. 78j(b)", "Rule 10b-5", '
        '"Section 13(d)", "17 C.F.R. 240.10b5-1"]}   # legal\n'
        'BAD   {"value": "cargo_manifest"}   -- a document KIND, not a thing documents are '
        'about\n'
        'BAD   {"value": "gross_tonnage"}    -- a measurement/attribute, not an entity class\n'
        'BAD   {"value": "MV Northern Star"} -- one INSTANCE, not the class it belongs to\n'
        'BAD   {"value": "shipping"}         -- the domain name, not a type within it'
    ),
    item_fields=("instances",),
    notes=(
        "★ This is the leaf v1 could not measure and the only leaf that reaches the model at "
        "extraction time (`ekg/extract/llm_extractor.py`:111). v1 tested whether the STRING "
        "'active pharmaceutical ingredient' occurred in the corpus — it does not — rather than "
        "whether the corpus contains active pharmaceutical ingredients, which it is full of. "
        "An entity type is a label for a class; its instances are what appear in text. Hence "
        "`instances`, which is what the verifier counts.\n"
        "★ THE ASK WIDENED FROM TWO TO FOUR 2026-08-29, because the old wording was silently "
        "capping the evidence at the acceptance floor. It said 'at least two' and every GOOD "
        "example showed exactly two, so the model returned exactly two — measured on both v6 "
        "slices, all 20 proposed types had `n_instances_claimed == 2`, with no exceptions. Two "
        "surfaces per type is enough to accept a type (`adapt.min_instances`, still 2) but not "
        "enough to compare two types: check 3's instance-set overlap and Stage 2's "
        "`shared_instance` merge signal both read this list, and at two surfaces each they see "
        "almost nothing. `sponsor`/`organization` and `cancer`/`indication` shipped unmerged in "
        "v6 for that reason, and the second pair carries `metastatic melanoma`.\n"
        "★ AND WHY FOUR, NOT TEN — measured the same day. Asked for 'every instance "
        "you found, up to ten', the model returned 3-4 CLASSES per round with exactly ten "
        "instances each, at 570-997 output tokens; nothing was truncated, it simply spent the "
        "answer on depth. Accepted types fell 17 -> 5. The cause is an asymmetry this task text "
        "has to carry on its own: `render_prompt` states the item count as `Return at most N "
        "items` — a ceiling with no floor — so any per-item ask phrased as an imperative "
        "outranks the breadth of the list. Hence the wording above puts the CLASSES first and "
        "states the instance count as a bounded range. Four is not fitted to a corpus: it is one "
        "above the floor of two, which is the smallest width at which a single shared surface is "
        "a minority of both sets rather than half of them."
    ),
    tags=("required",),
)

P2 = PromptSpec(
    id="P2", title="NOTE_TYPES", leaf="note_types", fanout="corpus", target=15,
    task=(
        "Given the entity classes below, name the kinds of NOTE a reader would want to keep "
        "about them — the recurring sorts of statement these documents make. A note type names "
        "a category of content, not a document and not an entity."
    ),
    item_shape='{"value": "<snake_case note kind>", "evidence": ["<doc id>"]}',
    examples=(
        'GOOD  "dosing"            # a recurring category of statement about a treatment\n'
        'GOOD  "route_deviation"   # shipping\n'
        'GOOD  "covenant_breach"   # finance\n'
        'GOOD  "defect_rate"       # manufacturing\n'
        'BAD   "purchase order"    -- a document kind (that is P3\'s question)\n'
        'BAD   "vessel"            -- an entity class (that is P1\'s question)\n'
        'BAD   "notes"             -- contentless'
    ),
    notes=(
        "The entity classes handed to this prompt are CONSOLIDATED, not ratified: "
        "`entity_types` is measurable and never passes through Stage 2. Stage 2 rules on "
        "policy leaves only."
    ),
)

P3 = PromptSpec(
    id="P3", title="GENRE_NAME", leaf="genres[].name", fanout="genre",
    task=(
        "These documents were grouped together by an automatic procedure. Give the group a name "
        "that says what KIND of document it holds — then say whether the group actually holds "
        "one kind. If some documents do not belong, list their ids."
    ),
    item_shape=('{"value": "<snake_case genre name>", "coherent": true, "outliers": [], '
                '"confidence": 0.0, "evidence": ["<doc id>"]}'),
    examples=(
        'GOOD  {"value": "bill_of_lading",  "coherent": true,  "outliers": []}\n'
        'GOOD  {"value": "approval_letter", "coherent": false, "outliers": ["d_18", "d_44"]}\n'
        'BAD   {"value": "group_3"}        -- names the grouping procedure, not the documents\n'
        'BAD   {"value": "miscellaneous"}  -- if that is honestly the answer, set '
        'coherent:false instead'
    ),
    item_fields=("coherent", "outliers", "confidence"),
    notes=(
        "`coherent:false` is the point of this prompt, not an error path. The grouper can be "
        "wrong, and `mine/accept.py` shows what a wrong group costs: vocabulary proposed for a "
        "mis-named group fires nowhere, and the whole failing set is then evidence the GROUP "
        "was named wrong rather than evidence the vocabulary was bad. Letting the prompt refute "
        "the grouper catches that one step earlier."
    ),
)

P4 = PromptSpec(
    id="P4", title="GENRE_CUES", leaf="genres[].cues", fanout="genre", target=30,
    task=(
        "Give the phrases that would let someone recognise this kind of document from its text "
        "alone — the standing language of the form, the wording that recurs because of what the "
        "document IS rather than what any one of them is about. Quote each phrase exactly as it "
        "appears, in lower case."
    ),
    item_shape='{"value": "<exact phrase, lower case>", "evidence": ["<doc id>", "<doc id>"]}',
    examples=(
        'GOOD  "shipped on board"        # standing language of a bill of lading\n'
        'GOOD  "inclusion criteria"     # standing language of a trial protocol\n'
        'GOOD  "we have audited the accompanying"   # an audit report says this\n'
        'GOOD  "terms and conditions of sale"\n'
        'BAD   "openfda"                -- a JSON key from one vendor\'s export\n'
        'BAD   "application_number"     -- a field name, not language anyone wrote\n'
        'BAD   "the"                    -- appears everywhere, distinguishes nothing\n'
        'BAD   "metastatic melanoma"    -- that is the SUBJECT of one document, not the form'
    ),
    notes=(
        "★ The leaf v1 got wrong. Verified by the unchanged v1 statistics: incidence in this "
        "genre against incidence in the COMPLEMENT (`stats.log_odds_effect`), BH-FDR across the "
        "pool, family-level support, plus `audit/cues.py`'s leak scorer — so a v2 cue and a "
        "hand-authored cue are judged by the same rule and are directly comparable. The "
        "difference from v1 is the input size, not the bar: ~150 candidates to test instead of "
        "11,083."
    ),
)

P5 = PromptSpec(
    id="P5", title="FILENAME_TOKENS", leaf="genres[].filename_tokens", fanout="genre", target=10,
    task=(
        "You are shown FILENAMES ONLY for one group of documents, and nothing of their contents. "
        "Give the tokens in these names that mark this kind of document. Ignore anything that is "
        "just an id, a date or a counter."
    ),
    item_shape='{"value": "<lower-case token>", "evidence": ["<filename>"]}',
    examples=(
        'GOOD  "bol"        # from 4471_BOL_final.pdf\n'
        'GOOD  "invoice"\n'
        'GOOD  "protocol"\n'
        'BAD   "final"      -- a workflow state, on every kind of document\n'
        'BAD   "2024"       -- a date\n'
        'BAD   "v3"         -- a version counter\n'
        'BAD   "4471"       -- an id'
    ),
    notes="Names only: the cheapest signal in the profile, available without opening the file.",
)

#: `confidence` is the engine's `Ordinal` (`DatePattern.confidence`), not a probability.
#: `role`, `precision` and `confidence` point at the CLOSED VALUE SETS block instead of listing
#: values, because the values are read from the engine at render time.
_DATE_SHAPE = ('{"value": "<python regex with named groups from year/month/day>", '
               '"role": "<one value from the role set below, OMIT unless the regex itself '
               'requires the words that say which date it is>", '
               '"precision": "<one value from the precision set below>", '
               '"confidence": "<one value from the confidence set below>", '
               '"matched": ["<exact string it matched>"], '
               '"evidence": ["<doc id>"]}')

#: `confidence` maps to `ordinal`, not `authority`: `DatePattern.confidence` is typed `Ordinal`,
#: and the two enums may diverge.
_DATE_ENUMS = (("role", "date_role"), ("precision", "date_precision"),
               ("confidence", "ordinal"))

#: The role examples are schematic: `<words>` is a placeholder, so no real label from any corpus
#: is suggested to the model.
_DATE_EXAMPLES = (
    r'GOOD  {"value": "(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})", '
    '"matched": ["2024-03-11"]}          -- a fine pattern, and NO "role": nothing in the '
    'match says which date it is\n'
    r'GOOD  {"value": "(?P<day>\d{1,2}) (?P<month>Jan|Feb|Mar)[a-z]* (?P<year>\d{4})", '
    '"matched": ["11 March 2024"]}\n'
    r'GOOD  {"value": "<the literal words this corpus prints before the date>\s*:?\s*'
    r'(?P<month>\d{2})/(?P<day>\d{2})/(?P<year>\d{4})", '
    '"role": "<the role those words name>"}  -- the words are IN the regex, so the role is '
    'evidence\n'
    r'BAD   {"value": "(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})", '
    '"role": "<any role>"}   -- a bare date FORMAT with a role: every role is written in this '
    'same format, so the role is a guess\n'
    r'BAD   {"value": "\d{4}"}                    -- matches any four digits: ids, amounts, '
    'counts\n'
    r'BAD   {"value": "(?P<y>\d{4})-(?P<m>\d{2})"} -- group names must be year/month/day'
)

#: Appended to every date prompt's notes; states the rule the verifier applies.
_ROLE_ANCHOR_NOTE = (
    "★ A `role` IS ONLY KEPT IF THE REGEX EARNS IT. The verifier strips the named groups, the "
    "escapes and the character classes from your regex and looks at what literal words are "
    "LEFT; month names do not count, because every date has a month. If nothing is left, the "
    "role is dropped and the engine's `unknown` default applies — the pattern itself is kept. "
    "So to claim a role, put the words that name it INSIDE the regex, quoting them as this "
    "corpus prints them. If you cannot, omit `role`: an unanchored role is not a weaker answer, "
    "it is a different date."
)

P6 = PromptSpec(
    id="P6", title="DATE_PATH_PATTERNS", leaf="date_rules.path_patterns", fanout="corpus",
    task=("You are shown relative directory PATHS only. Give regexes that extract a date from "
          "the path structure, and say what that date means about the document."),
    item_shape=_DATE_SHAPE, examples=_DATE_EXAMPLES,
    item_fields=("role", "precision", "confidence", "matched"), enum_fields=_DATE_ENUMS,
    notes=("Directory layout often dates a document more reliably than its own text does. "
           "The literal words here are the FOLDER NAMES, so a folder that names the kind of "
           "date it holds is an anchor exactly as a text label is. " + _ROLE_ANCHOR_NOTE
           + " One exemption, and only one: `path_year` is the engine's name for `a coarse "
             "year read off a curated path`, so a path pattern claiming it has already given "
             "its evidence — the surface is the anchor."),
)

P7 = PromptSpec(
    id="P7", title="DATE_FILENAME_PATTERNS", leaf="date_rules.filename_patterns", fanout="corpus",
    task=("You are shown FILENAMES only. Give regexes that extract a date from the name, and say "
          "what that date means about the document."),
    item_shape=_DATE_SHAPE, examples=_DATE_EXAMPLES,
    item_fields=("role", "precision", "confidence", "matched"), enum_fields=_DATE_ENUMS,
    notes=("A filename's literal words are its prefixes and suffixes — a naming convention that "
           "marks which date it carries is an anchor. " + _ROLE_ANCHOR_NOTE),
)

P8 = PromptSpec(
    id="P8", title="DATE_CONTENT_PATTERNS", leaf="date_rules.content_patterns", fanout="corpus",
    task=(
        "Give regexes that extract dates from the TEXT of these documents. For each, state the "
        "ROLE the date plays — what event it dates — choosing from the role set below. Two dates "
        "that look identical in the text can play different roles, so pick the one the "
        "surrounding wording actually supports; where none of the listed roles fits, choose the "
        "least specific one in the set rather than describing the role in your own words."
    ),
    item_shape=_DATE_SHAPE, examples=_DATE_EXAMPLES,
    item_fields=("role", "precision", "confidence", "matched"), enum_fields=_DATE_ENUMS,
    notes=(
        "★ The most verifiable leaf in the profile: a regex either matches a real date or it "
        "does not, so the verifier executes it instead of judging it. `role` carries unusual "
        "weight here — `ekg/core/profile.py`:117-121 records the bug where correspondence was "
        "dated by `filed_at` rather than `sent_at`, which placed every letter earlier than it "
        "happened, and `role_priority` (Stage 2) cannot rank a role this prompt never named. "
        "The task used to ask for the role in prose and never name the closed set, and on "
        "2026-08-26 every one of 7 proposals came back with a sentence where an enum member "
        "belonged; `enum_or_drop` then stripped `role` from all 5 accepted patterns, so the leaf "
        "shipped regexes that could match a date but never say what the date meant.\n"
        "★ The SECOND run then failed the other way, which is why the rule below exists: naming "
        "the closed set got four legal role names attached to four BARE DATE FORMATS, and the "
        "`event_date` one fired on 4,478 records whose own provenance says the date is a "
        "registry update. A legal role name is not evidence of a role.\n"
        + _ROLE_ANCHOR_NOTE
    ),
)

P9 = PromptSpec(
    id="P9", title="DATE_VENUES", leaf="date_rules.venues", fanout="corpus", optional=True,
    task=("Name any recurring EVENTS or PERIODS these documents refer to that have their own "
          "dates — a conference, a fiscal period, a named programme — with the dates if stated."),
    item_shape=('{"value": "<event name>", "aliases": [], "start": "YYYY-MM-DD", '
                '"end": "YYYY-MM-DD", "precision": "<one value from the precision set below>", '
                '"role": "<one value from the role set below>", '
                '"evidence": ["<doc id>"]}'),
    examples=('GOOD  {"value": "FY2024 Q3", "start": "2024-01-01", "end": "2024-03-31"}\n'
              'GOOD  {"value": "ASCO 2024 Annual Meeting", "aliases": ["ASCO 2024"]}\n'
              'BAD   {"value": "the meeting"}   -- not identifiable, not recurring'),
    item_fields=("aliases", "start", "end", "precision", "role"),
    # Filtered from `_DATE_ENUMS` so the field -> kind mapping has one home. No `confidence`:
    # the venue shape has no such field and `stage3.venues()` does not coerce one.
    enum_fields=tuple(p for p in _DATE_ENUMS if p[0] in ("role", "precision")),
    notes="The weakest leaf in the assay and the only optional one. Empty is a fine answer.",
)

# P10 is unused; resolvers are not a leaf (see `leaves.py`).

P11 = PromptSpec(
    id="P11", title="GUARD_TOKEN_PAIRS", leaf="guard_token_pairs[]candidates", fanout="corpus",
    task=(
        "Find pairs of words in these documents that act as OPPOSITES in this line of work — "
        "where swapping one for the other means you are talking about a different thing, not the "
        "same thing described differently. Both words must actually appear in the text."
    ),
    item_shape='{"value": ["<token a>", "<token b>"], "evidence": ["<doc id>", "<doc id>"]}',
    examples=(
        'GOOD  ["resistant", "sensitive"]      # a practitioner opposition\n'
        'GOOD  ["inbound", "outbound"]\n'
        'GOOD  ["secured", "unsecured"]\n'
        'BAD   ["large", "small"]              -- a matter of degree, not a different thing\n'
        'BAD   ["positive", "negative"]        -- already handled automatically; see below\n'
        'BAD   ["approved", "rejected"]        -- a status the same thing passes through'
    ),
    notes=(
        "Do NOT propose `X+`/`X-` or `non-X`/`X` pairs: `ekg/core/profile.py`:206-213 already "
        "guards those universally for every profile, so proposing them adds noise and hash churn "
        "and nothing else. What a profile adds is the practitioner oppositions a general rule "
        "cannot know."
    ),
)

P12 = PromptSpec(
    id="P12", title="GENRE_MERGE", leaf="genres[]merge_candidates", fanout="corpus",
    task=(
        "Below, the documents are already sorted into groups, and each group has been given a "
        "name by someone else. Find the pairs of GROUPS that hold the same KIND of document — "
        "where one name, with both groups' language behind it, would be the right label for "
        "every document in both.\n\n"
        "Judge form and function, the way a person who files documents decides which drawer a "
        "new one goes in. Two groups are one kind when a reader who was handed a document from "
        "either would fill in the same fields, look for the same sections, and treat what it "
        "says the same way. Do not judge by subject matter, and do not judge by the names alone: "
        "read the documents under each name.\n\n"
        "Return nothing if the groups are genuinely different kinds. Most sets of groups are."
    ),
    item_shape=('{"value": ["<group name>", "<group name>"], '
                '"same_kind_because": "<what makes them one form and function>", '
                '"distinction_if_any": "<what someone who kept them apart would be keeping, '
                'or \\"\\" if nothing>", '
                '"evidence": ["<doc id from the first group>", "<doc id from the second>"]}'),
    examples=(
        'GOOD  ["bill of lading", "ocean bill of lading"]          '
        '-- one is the other with the mode spelled out\n'
        'GOOD  ["purchase order", "po form"]                       '
        '-- the same form, named twice\n'
        'GOOD  ["invoice", "commercial invoice"]                   '
        '-- the qualifier names the transaction, not a different document\n'
        'BAD   ["invoice", "payment reminder"]                     '
        '-- same transaction, different form and different function\n'
        'BAD   ["loan agreement", "loan agreement amendment"]      '
        '-- an amendment is a different act, and dating them alike would be wrong\n'
        'BAD   ["inspection report", "inspection photograph log"]  '
        '-- one is filed INSIDE the other; a part is not the whole\n'
        'BAD   ["safety report", "quality report"]                 '
        '-- both are reports, and the difference is which team owns them'
    ),
    item_fields=("same_kind_because", "distinction_if_any"),
    notes=(
        "Write the two names EXACTLY as they appear above, in alphabetical order, so the same "
        "pair found in two rounds is recognised as the same pair.\n"
        "★ You are not deciding anything. A pair you return becomes a question for the person "
        "who owns this profile, next to the corpus's own evidence, and they merge or keep. So "
        "report a pair you are only half-sure of and put the doubt in `distinction_if_any` — "
        "that field is the useful part of a half-sure answer. What you must not do is pair two "
        "names because they sound similar: the names were written by someone reading the same "
        "documents you are, and if their two names are both right you will see it in the text."
    ),
)

# --------------------------------------------------------------------------- CONSOLIDATE

NAME = PromptSpec(
    id="NAME", title="PROFILE_NAME", leaf="name", fanout="corpus", requires_evidence=False,
    task=(
        "Below is the complete declared vocabulary of a document-processing profile: the "
        "classes of thing it recognises, the kinds of document it distinguishes, and the "
        "kinds of statement it records. Nothing else about it is available to you.\n\n"
        "Propose a name for the DOMAIN this vocabulary belongs to.\n\n"
        "Constraints:\n"
        "  1. Lower-case snake_case, 1-3 words, at most 32 characters.\n"
        "  2. Name the SUBJECT DOMAIN, not a project, a company, a dataset, a corpus, a "
        "vendor, or a point in time. The same profile will be reused by other projects "
        "working on the same kind of material.\n"
        "  3. Use a term a practitioner in that field would recognise. Do not coin one.\n"
        "  4. If the vocabulary is too mixed to name one domain, say so with "
        "\"uncertain\": true and give your best single guess anyway."
    ),
    item_shape=('{"value": "<snake_case_domain_name>", "uncertain": false, '
                '"reason": "<which parts of the vocabulary the name comes from>"}'),
    examples=(
        'GOOD  {"value": "maritime_logistics", "reason": "vessels, cargo, ports, '
        'bills of lading"}\n'
        'GOOD  {"value": "securities_filings", "reason": "issuers, filings, '
        'disclosure statements"}\n'
        'BAD   {"value": "q3_corpus_2024"}          -- names a dataset, not a domain\n'
        'BAD   {"value": "public_pharmaceutical_re"} -- reads like a truncated folder name\n'
        'BAD   {"value": "acme_docs"}                -- names an organisation'
    ),
    item_fields=("uncertain", "reason"),
    notes=(
        "Return exactly one item. This name is permanent: it is hashed into the profile's "
        "version, so it cannot be revised without minting a different profile."
    ),
)


# --------------------------------------------------------------------------- EXTRACT_PROMPT

#: Target length of the briefing, and the length past which Stage 3 reports it (it never refuses
#: a briefing for length). The budget follows from the field list: 11 sentences plus up to 4
#: note-type clauses plus Stage 3's own fixed sentence is about 3,200 characters. The target
#: matches the engine's own substantive genre prompts. Both numbers are stated to the model;
#: change them together with the sentence counts in the task.
EXTRACT_PROMPT_TARGET_CHARS = 1200
EXTRACT_PROMPT_BUDGET_CHARS = 3200

#: Writes the per-genre extraction briefing (Stage 3, once per genre). Measured genre names do
#: not match the engine's `prompts/extract/<genre>.md` files, so without this the extractor
#: falls back to `_generic.md`.
#:
#: The output is fields, not a finished file: the universal sentences (output contract, verbatim
#: surfaces, citations) are written once in `stage3.assemble_extract_prompt`, and this call
#: produces only the genre-specific parts, each individually checkable.
EXTRACT_PROMPT = PromptSpec(
    id="EXTRACT_PROMPT", leaf="genres[].extract_prompt", fanout="genre",
    requires_evidence=False,
    task=(
        "You are writing part of the briefing that will be given to ANOTHER reader — a "
        "colleague who is handed one document at a time and has to write down, in plain "
        "sentences, what each document says.\n\n"
        "Below is everything known about ONE kind of document: what people who file these "
        "call it, how many were seen, the phrases that were verified to appear in them and "
        "almost never elsewhere, the classes of thing the reader is asked to tag, and the "
        "kinds of statement the reader is allowed to label a note with.\n\n"
        "Write the briefing for that kind of document, as these fields:\n"
        "  value        1-3 sentences: what this kind of document IS, who issues it, what "
        "authority it carries, and what a reader should NOT expect to find in it. This is the "
        "opening of the briefing.\n"
        "  note_rule    1-4 sentences: what counts as ONE note in a document of this kind, "
        "and which facts the notes must cover. Be specific to this kind of document — "
        "'extract the important facts' is not an answer.\n"
        "  tag          one sentence naming which of the listed classes of thing actually "
        "occur in this kind of document and should be tagged. Name them; do not define them.\n"
        "  note_types   1-4 entries, each pairing one identifier COPIED EXACTLY from the list "
        "given below with one line saying when to use it. Choose only identifiers that a "
        "document of this kind would really produce. An identifier you did not copy exactly, "
        "or that is not on the list, is discarded.\n"
        "  convention   optional, 1-3 sentences: one habit of THIS kind of document that a "
        "reader would get wrong — where a key fact sits in the layout, which of the several "
        "dates it states is the date that dates the document, a distinction it makes that "
        "looks like a repetition.\n\n"
        "Write in the imperative, addressed to that reader. Plain sentences only: no headings, "
        "no bullet points, no field names, no code, no examples.\n\n"
        "BE CONCISE. The counts above are limits, not targets: stay inside them, and prefer the "
        "shorter sentence wherever it says the same thing. The reader is handed this briefing in "
        f"front of EVERY document of this kind, so aim for about {EXTRACT_PROMPT_TARGET_CHARS} "
        f"characters in total and do not run past {EXTRACT_PROMPT_BUDGET_CHARS}. A sentence that "
        "could be deleted without changing what the reader writes down does not belong."
    ),
    item_shape=(
        '{"value": "<1-3 sentences: what this kind of document is>", '
        '"note_rule": "<1-4 sentences: what counts as one note here>", '
        '"tag": "<one sentence: which listed classes to tag>", '
        '"note_types": [{"note_type": "<identifier copied exactly>", '
        '"when": "<one line>"}], '
        '"convention": "<optional: 1-3 sentences>"}'
    ),
    examples=(
        'GOOD  value: "This is a bill of lading issued by the carrier. It is the contract of\n'
        '       carriage and the receipt for the goods, so it is authoritative about what was\n'
        '       loaded and on whose account, and silent about why the shipment was ordered."\n'
        'GOOD  note_rule: "Write one note per consignment leg: the goods and their count, the\n'
        '       shipper and consignee, the vessel and voyage, the port of loading and of\n'
        '       discharge, and the freight terms. Keep a rider clause as its own note."\n'
        'GOOD  convention: "A bill of lading carries an issue date and a shipped-on-board\n'
        '       date, and they are often days apart; the shipped-on-board date is the one the\n'
        '       cargo moved on."\n'
        'BAD   value: "This is an important business document containing useful information."\n'
        '       -- true of every document; says nothing that distinguishes this kind\n'
        'BAD   note_rule: "Return a JSON array of notes, each with a body and a title."\n'
        '       -- that is the output format, which the reader was already given\n'
        'BAD   tag: "Tag all entities of the allowed entity types."\n'
        '       -- restates the instruction the reader already has, and names nothing\n'
        'BAD   convention: "A planned date is about the subject, not about the document."\n'
        '       -- a universal rule the reader already has; a convention is what is special\n'
        '       about THIS kind of document'
    ),
    item_fields=("note_rule", "tag", "note_types", "convention", "uncertain", "reason"),
    notes=(
        "Return exactly one item. The reader you are briefing has ALREADY been told, by a "
        "separate instruction you must not repeat or contradict: the output format and every "
        "field of it; the closed list of entity types and how to tag a surface; the closed "
        "list of date roles and two universal rules about which date describes the document; "
        "and that numbers belong in the prose rather than in a payload. Everything you write "
        "is added on top of that. What you say must be true of this kind of document in "
        "general, in any organisation — not of one filing system's export of it."
    ),
)


CONSOLIDATE = PromptSpec(
    id="CONSOLIDATE", leaf=None, fanout="corpus", requires_evidence=False,
    task=(
        "Below is a list of proposals for ONE field, collected by running the same question "
        "several times over different samples of the same document set. Each line shows how "
        "many rounds it survived and how many documents supported it.\n\n"
        "Produce the shortlist:\n"
        "  1. MERGE items that say the same thing in different words, and NAME the merged "
        "item — pick the clearest wording, do not invent a new one.\n"
        "  2. RANK by how many rounds and documents support an item, best first.\n"
        "  3. CUT to the limit given below.\n"
        "  4. FLAG anything you are unsure about with \"uncertain\": true rather than "
        "dropping it silently.\n\n"
        "For every item, list the numbers of the input lines you merged into it. Every input "
        "line must appear in exactly one item's `merged_from`, or be left out deliberately."
    ),
    item_shape=('{"value": "<the kept wording>", "merged_from": [1, 4], '
                '"uncertain": false, "reason": "<why merged / why ranked here>"}'),
    examples=(
        'GOOD  {"value": "shipped on board", "merged_from": [2, 9], '
        '"reason": "9 is the same clause with a comma"}\n'
        'GOOD  {"value": "notify party", "merged_from": [5], "uncertain": true, '
        '"reason": "only 2 of 5 rounds, keeping it for the reviewer to judge"}\n'
        'BAD   {"value": "shipping phrases", "merged_from": [2, 9, 11]}   -- invents a '
        'category instead of choosing a wording that actually appeared'
    ),
    item_fields=("merged_from", "uncertain", "reason"),
    notes=(
        "You are shortlisting, not deciding. Everything you keep is still going to be tested "
        "statistically against the corpus and then shown to a person, so a borderline item "
        "flagged `uncertain` is more useful than a confident cut."
    ),
)

# --------------------------------------------------------------------------- GENRE_SET_REVIEW

GENRE_SET_REVIEW = PromptSpec(
    id="GENRE_SET_REVIEW", leaf=None, fanout="corpus", requires_evidence=False,
    task=(
        "Below is a document-processing profile: one entry per KIND of document it recognises, "
        "with the language that identifies that kind and the briefing an extractor is given for "
        "it. You are not shown the documents, only what the profile says about them.\n\n"
        "Review the SET, not the entries. What a reader needs from you is anything that is only "
        "visible when the entries are put side by side: two entries that would take the same "
        "document, a boundary nobody could apply without a rule that is not written down, an "
        "entry with nothing in it that would identify anything, a name that does not describe "
        "what its own entry contains.\n\n"
        "Return an empty list if the set is sound. That is a real answer and a common one."
    ),
    item_shape=('{"value": "<one sentence: what a reader should know>", '
                '"kind": "<one of the four words below>", '
                '"genres": ["<the entry names this is about>"], '
                '"severity": "high|medium|low", '
                '"what_a_reader_should_do": "<the action, or \\"nothing\\" if it is only worth '
                'knowing>"}'),
    examples=(
        'GOOD  {"value": "\'purchase order\' and \'po form\' would take the same document, and '
        'their identifying language overlaps almost completely.", "kind": "same_kind", '
        '"genres": ["purchase order", "po form"], "severity": "high"}\n'
        'GOOD  {"value": "\'inspection report\' carries no identifying language at all, so it can '
        'only ever be reached by file name.", "kind": "thin", "genres": ["inspection report"], '
        '"severity": "medium"}\n'
        'BAD   {"value": "the profile should cover shipping manifests too"}   -- what is MISSING '
        'from the corpus is not visible from here, and this prompt is not shown the corpus\n'
        'BAD   {"value": "\'invoice\' is an important document kind"}          -- true of every '
        'entry, so it tells a reader nothing'
    ),
    item_fields=("kind", "genres", "severity", "what_a_reader_should_do"),
    notes=(
        "`kind` is one of: `same_kind` (two entries hold one kind of document), "
        "`unclear_boundary` (a reader could not tell which entry a document belongs to), "
        "`thin` (an entry has nothing that would identify its documents), `naming` (a name does "
        "not describe its own entry).\n"
        "★ THIS IS A REVIEW AND IT CHANGES NOTHING. Your findings are recorded beside the "
        "profile for the person who owns it; no entry is added, removed or renamed because of "
        "them. So do not soften a finding to be safe, and do not manufacture one to be useful."
    ),
)


PROMPTS: dict[str, PromptSpec] = {
    p.id: p for p in (P0, P0b, P0c, P1, P2, P3, P4, P5, P6, P7, P8, P9, P11, P12, CONSOLIDATE, NAME,
                      EXTRACT_PROMPT, GENRE_SET_REVIEW)
}

#: The eleven leaf prompts, in id order. P0 is a prerequisite, not a leaf; retired ids (P10) are
#: skipped by checking the registry.
LEAF_PROMPTS: tuple[PromptSpec, ...] = tuple(
    PROMPTS[f"P{i}"] for i in range(1, 13) if f"P{i}" in PROMPTS
)


# --------------------------------------------------------------------------- rendering

@lru_cache(maxsize=1)
def _engine_vocab() -> dict[str, tuple[str, ...]]:
    """`engine_vocabularies()`, imported lazily and cached for the life of the process.

    The import is lazy so the rest of this module stays importable without the engine.
    Values are sorted so the rendered prompt is byte-identical across runs; the cassette is
    keyed on the prompt text.
    """
    from ekg.adapt.ports.profile import engine_vocabularies

    return {k: tuple(sorted(v)) for k, v in engine_vocabularies().items()}


def render_prompt(spec: PromptSpec, *, payload: str, context: str = "",
                  target: int | None = None,
                  vocab: dict[str, tuple[str, ...]] | None = None) -> str:
    """Assemble the full text of one call: frame, task, examples, schema, payload.

    Frame first, payload last, so the documents do not push the instructions out of attention.
    The CLOSED VALUE SETS block sits with the schema it constrains, above CONTEXT.

    `vocab` is a test seam; by default the engine's enums come from `_engine_vocab()`.
    Raises `KeyError` if an `enum_fields` kind has no engine vocabulary.
    """
    cap = target if target is not None else spec.target
    parts = [SHARED_FRAME, "", "=" * 70, f"TASK ({spec.id})", "=" * 70, spec.task]
    if cap:
        parts += ["", f"Return at most {cap} items, best first."]
    if spec.notes:
        parts += ["", f"Note: {spec.notes}"]
    if spec.examples:
        parts += ["", "EXAMPLES (from unrelated lines of work — they are here to show the FORM "
                      "of a good answer, not to suggest what your answer should contain):",
                  spec.examples]
    parts += ["", "OUTPUT — one JSON object:",
              '{"items": [' + spec.item_shape + ', ...], "refused": false, "note": ""}']
    if spec.enum_fields:
        vocab = _engine_vocab() if vocab is None else vocab
        parts += ["", "=" * 70, "CLOSED VALUE SETS", "=" * 70,
                  "These fields are not free text. Each takes ONE value from its list below, "
                  "copied exactly. A value outside the list is DISCARDED — the item keeps its "
                  "other fields and loses that one, so a description in your own words is worse "
                  "than the nearest listed value.",
                  ""]
        for item_field, kind in spec.enum_fields:
            allowed = vocab.get(kind, ())
            if not allowed:
                raise KeyError(f"{spec.id}: no engine vocabulary named {kind!r} for field "
                               f"{item_field!r}")
            parts += [f"  {item_field}: {' | '.join(allowed)}"]
    if context:
        parts += ["", "=" * 70, "CONTEXT", "=" * 70, context]
    parts += ["", "=" * 70, "MATERIAL", "=" * 70, payload]
    return "\n".join(parts)


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

#: Repairs for a model that copies the output template literally: `render_prompt` ends with
#: `{"items": [<shape>, ...], ...}`, and a reply may echo the `...` or leave `items` unclosed
#: before `"refused"`. These fix bracket-level damage only, after strict parsing has failed;
#: they cannot rescue a truncated reply.
_ELLIPSIS_ELEMENT = re.compile(r",\s*(?:\"\.\.\.\"|'\.\.\.'|\.\.\.)\s*(?=[\]}])")
_UNCLOSED_ITEMS = re.compile(r"}\s*,\s*(?=\"(?:refused|note)\"\s*:)")


def _repair_template_echo(text: str) -> str:
    """Remove an echoed `...` placeholder, and close an `items` array the model left open."""
    out = _ELLIPSIS_ELEMENT.sub("", text)
    if '"items"' in out:
        head = out.split('"refused"')[0]
        # Only when the array really is unclosed, so a well-formed reply is never rewritten.
        if head.count("[") > head.count("]"):
            out = _UNCLOSED_ITEMS.sub("}], ", out, count=1)
    return out


def extract_json(text: str) -> dict:
    """Pull one JSON object out of a model reply.

    Recovers a markdown fence, text around the object, or an echoed template placeholder
    (see `_ELLIPSIS_ELEMENT`). Other malformed JSON raises `ValueError`, so a truncated reply
    surfaces as a failed call.
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("empty reply")
    for candidate in _candidates(text):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"no JSON object in reply (first 200 chars: {text[:200]!r})")


def _candidates(text: str):
    honest = [text]
    m = _FENCE.search(text)
    if m:
        honest.append(m.group(1).strip())
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        honest.append(text[start:end + 1])
    yield from honest
    # Last, so a reply that parses as written is never touched by the repair rules.
    for base in honest:
        fixed = _repair_template_echo(base)
        if fixed != base:
            yield fixed


def parse_items(spec: PromptSpec, reply: str) -> tuple[list[dict], dict]:
    """Validate one reply into (items, meta). Malformed items are dropped, never repaired.

    `meta` records refusal, the note, the raw item count and every drop with its reason.
    """
    obj = extract_json(reply)
    meta = {"refused": bool(obj.get("refused")), "note": str(obj.get("note") or "")[:500],
            "dropped": [], "n_raw": 0}
    raw = obj.get("items")
    if raw is None and not meta["refused"]:
        meta["dropped"].append("no `items` key")
        return [], meta
    raw = raw or []
    if not isinstance(raw, list):
        meta["dropped"].append("`items` is not a list")
        return [], meta
    meta["n_raw"] = len(raw)
    allowed = {"value", "evidence", *spec.item_fields}
    out: list[dict] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            meta["dropped"].append(f"item {i}: not an object")
            continue
        value = item.get("value")
        if value is None or (isinstance(value, str) and not value.strip()):
            meta["dropped"].append(f"item {i}: no `value`")
            continue
        ev = item.get("evidence") or []
        if not isinstance(ev, list):
            ev = [str(ev)]
        # An item with no evidence is unverifiable; the frame tells the model it is discarded.
        if not ev and spec.requires_evidence:
            meta["dropped"].append(f"item {i} ({value!r}): no evidence")
            continue
        keep = {k: v for k, v in item.items() if k in allowed}
        keep["value"] = value
        keep["evidence"] = [str(x) for x in ev][:20]
        out.append(keep)
    return out, meta
