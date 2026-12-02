"""The strings the timeline reader (`timeline.py`) writes into a deck's decoded text, shared with the
engine code that reads them back. Imports nothing, so a reader needs no python-pptx."""

import re

#: The heading of a timeline section: `### Timeline: <title>`, or bare when the slide has no title.
HEADING = "### Timeline"
#: The table's header row and its rule.
TABLE_HEADER = "| Trial | Start | End | Phase | Markers | N | Notes | Confidence |"
TABLE_RULE = "| --- | --- | --- | --- | --- | --- | --- | --- |"
#: How the paragraph under the heading begins, and how it names the slide a timeline continues from.
INTRO = "Read from the slide's Gantt bars."
CONTINUES = "Continues the timeline that starts on slide"
#: A trailing page count, "(1/2)", dropped to tie a landscape's slides together.
PAGE_COUNT_RE = re.compile(r"\s*\(\d+\s*/\s*\d+\)\s*$")
#: The reasons the reader marks a row `low` for a misread row itself, not only an approximate axis:
#: such a row's label or dates are not a reading of the slide.
LABEL_NOT_A_NAME = "label is not a trial name"
START_OUT_OF_RANGE = "start year out of range"
MISREAD_ROW = (LABEL_NOT_A_NAME, START_OUT_OF_RANGE)
