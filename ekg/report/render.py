"""The build report as one self-contained HTML file: inline CSS and SVG, no script, no network.

Each section follows the same shape: one plain sentence, a few headline numbers, a chart and a
small table of totals. It reports metrics only, never individual records. A stage that has not
run says so instead of showing zeros. Charts follow one colour rule: a single series is one blue; a part-to-whole bar uses the first categorical
slots in fixed order with a legend; build status uses the status colours with an icon and a word.
"""

from __future__ import annotations

import re

from datetime import datetime, timezone
from html import escape
from pathlib import Path

from collections import Counter

from .. import REPO_URL
from .gather import ATTENTION_SHARE, GENRE_LAYER_MIN as GENRE_LAYER_MIN_SHOWN, NAME_MIN_FILES

#: categorical slots, light and dark, in fixed order.
_SLOTS_LIGHT = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
_SLOTS_DARK = ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767")
#: the stages in pipeline order; stage i uses categorical slot i everywhere it appears
#: (its card, its bars, its sidebar swatch, its bar in the cost charts).
STAGES = ("decode", "profile", "ingest", "resolve", "harmonize", "claims", "generate", "lint")
#: opacities for ordered parts (trust, confidence): the section's own hue at falling strength,
#: not the categorical slots.
_ORDINAL_OPACITY = (1.0, 0.6, 0.3, 0.12)
#: most bars one chart shows; the rest fold into "Other".
_MAX_BARS = 12

_CSS = """
:root{color-scheme:light;--page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;
--muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;--ring:rgba(11,11,11,.10);--bar:#2a78d6;
--s1:@L1;--s2:@L2;--s3:@L3;--s4:@L4;--s5:@L5;--s6:@L6;--s7:@L7;--s8:@L8;--good:#0ca30c;--pending:#898781;
--warn:#c2410c}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;
--ink:#fff;--ink2:#c3c2b7;--grid:#2c2c2a;--axis:#383835;--ring:rgba(255,255,255,.10);--bar:#3987e5;
--s1:@D1;--s2:@D2;--s3:@D3;--s4:@D4;--s5:@D5;--s6:@D6;--s7:@D7;--s8:@D8}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1140px;margin:0 auto;padding:28px 20px 60px 230px}
nav{position:fixed;top:0;left:0;width:210px;height:100vh;overflow-y:auto;padding:24px 14px;
background:var(--surface);border-right:1px solid var(--ring);font-size:14px}
nav .t{font-weight:600;margin:0 0 10px;color:var(--ink)}
nav a{display:block;padding:5px 8px;border-radius:6px;color:var(--ink2);text-decoration:none}
nav a:hover{background:var(--page);color:var(--ink)}
nav a span{display:inline-block;width:18px}
section,.top{scroll-margin-top:12px}
@media (max-width:900px){nav{display:none}main{padding-left:20px}}
h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin:0}
.sub{color:var(--ink2);margin:0 0 16px}
.brand{float:right;color:var(--ink2);font-size:12px;margin-top:4px}.brand b{color:var(--ink)}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:10px;padding:20px 22px;
margin:18px 0;break-inside:avoid}
.card.stage{border-top:4px solid var(--bar)}
details.card>summary{cursor:pointer;list-style-position:outside;margin-left:18px}
details.card>summary h2{display:inline}
details.card>summary::marker{color:var(--muted)}
details.card>summary .lead{margin:6px 0 0}
details.card[open]>summary{margin-bottom:12px}
.anchor{display:block;scroll-margin-top:120px}
.info{position:relative;display:inline-block;margin-left:8px;font-size:15px;font-weight:400;
color:var(--muted);cursor:help;vertical-align:1px}
.info:focus{outline:2px solid var(--bar);border-radius:50%}
.info .tip{display:none;position:absolute;left:0;top:130%;z-index:5;width:340px;padding:8px 10px;
background:var(--surface);color:var(--ink2);border:1px solid var(--ring);border-radius:8px;
box-shadow:0 4px 14px rgba(0,0,0,.12);font-size:13px;line-height:1.45;white-space:normal}
.info:hover .tip,.info:focus .tip{display:block}
@media print{.info{display:none}}
.strip{display:flex;gap:8px;margin:12px 0}
.step{flex:1 1 0;min-width:max-content;border:1px solid var(--ring);border-radius:8px;padding:6px 10px;
font-size:13px;color:var(--ink2)}
.step b{display:block;font-size:14px;white-space:nowrap}
@media (max-width:900px){.strip{flex-wrap:wrap}}
.card h2 small{font-size:13px;color:var(--muted);font-weight:400;margin-left:8px}
.lead{margin:6px 0 14px;color:var(--ink2)}
.kpis{display:flex;flex-wrap:wrap;gap:12px;margin:8px 0 14px}
.kpi{flex:1 1 150px;border:1px solid var(--ring);border-radius:8px;padding:10px 12px}
.kpi .l{font-size:13px;color:var(--ink2)}.kpi .v{font-size:24px;font-weight:600}
.kpi .s{font-size:12px;color:var(--muted)}
.kpis{flex-wrap:nowrap}.kpis .kpi{flex:1 1 0;min-width:0}
@media (max-width:760px){.kpis{flex-wrap:wrap}.kpis .kpi{flex:1 1 130px}}
.tabbar{display:flex;gap:6px;margin:0 0 14px}.tabbar a{padding:6px 14px;border:1px solid var(--ring);
border-radius:8px;color:var(--ink2);text-decoration:none;font-size:14px}
main:not(:has(#profile:target,#profile :target,#contents:target,#contents :target)) .tabbar .kb,main:has(#profile:target,#profile :target) .tabbar .pf{
background:var(--surface);color:var(--ink);font-weight:600;border-color:var(--bar)}
#profile,#contents{display:none}#profile:target,#profile:has(:target),#contents:target,#contents:has(:target){display:block}
main:has(#profile:target,#profile :target,#contents:target,#contents :target) .kbview{display:none}
main:has(#contents:target,#contents :target) .tabbar .ct{background:var(--surface);color:var(--ink);font-weight:600;
border-color:var(--bar)}
.htip{position:fixed;z-index:20;max-width:420px;padding:6px 9px;background:var(--surface);color:var(--ink);border:1px solid var(--ring);border-radius:6px;box-shadow:0 4px 14px rgba(0,0,0,.14);font-size:12.5px;pointer-events:none}
.heatwrap{overflow:auto;max-height:78vh;border:1px solid var(--ring);border-radius:8px;padding:6px}
.heatwrap svg text{font-size:11px;fill:var(--ink2)}.boardwrap{max-height:460px;overflow:auto;border:1px solid var(--ring);border-radius:8px}#board{width:100%;font-size:12.5px}#board th{cursor:pointer;position:sticky;top:0;background:var(--surface)}.ib{display:inline-block;width:60px;height:7px;background:var(--grid);border-radius:3px;vertical-align:1px;margin-left:4px}.ib span{display:block;height:100%;border-radius:3px}.heatwrap rect.c:hover{stroke:var(--ink);stroke-width:1.5}
.zoom{margin:6px 0}.zoom button{font:inherit;font-size:12.5px;padding:2px 10px;margin-right:4px;color:var(--ink2);
background:none;border:1px solid var(--ring);border-radius:6px;cursor:pointer}
nav .collapse{margin:12px 0 0 10px;padding:4px 10px;font:inherit;font-size:12.5px;color:var(--ink2);
background:none;border:1px solid var(--ring);border-radius:6px;cursor:pointer}
nav .collapse:hover{color:var(--ink)}@media print{nav .collapse{display:none}}
nav .navpf,nav .navct{display:none}body:has(#profile:target,#profile :target) nav .navpf{display:block}
body:has(#contents:target,#contents :target) nav .navct{display:block}
body:has(#profile:target,#profile :target,#contents:target,#contents :target) nav .navkb{display:none}
.prompt{white-space:pre-wrap;font-size:13px;color:var(--ink2);margin:6px 0 0}
pre.raw{white-space:pre-wrap;font-size:12px;max-height:520px;overflow:auto}
@media print{#profile,#contents{display:block}.tabbar,.zoom{display:none}}
.tabs{margin-top:8px}.tabs>input{position:absolute;opacity:0;pointer-events:none}
.tabs>label{display:inline-block;padding:6px 14px;border:1px solid var(--ring);border-radius:8px 8px 0 0;
margin-right:4px;cursor:pointer;color:var(--ink2);font-size:14px}
.tabs>.panel{display:none;border-top:1px solid var(--ring);padding-top:12px}
#tab-time:checked+label,#tab-cost:checked+label{color:var(--ink);font-weight:600;border-bottom-color:var(--surface)}
#tab-time:checked~.p-time,#tab-cost:checked~.p-cost{display:block}
.tabs>input:focus-visible+label{outline:2px solid var(--bar)}
.ok{color:var(--good)}.no{color:var(--pending)}.tabbar a.off{color:var(--pending)}
.reading{border:1px dashed var(--ring);border-radius:8px;padding:6px 14px;margin:4px 0 12px}.reading summary{cursor:pointer}.reading ol{margin:6px 0 2px;padding-left:22px}.reading li{margin:3px 0}
.bang{display:inline-block;width:1.05em;height:1.05em;line-height:1.05em;border:1.5px solid currentColor;
border-radius:50%;text-align:center;font-size:.8em;font-weight:700;vertical-align:.1em;
position:relative;cursor:help}
.bang.soft{font-weight:400;opacity:.75}
.bang .tip{display:none;position:absolute;left:0;top:130%;z-index:5;width:340px;padding:8px 10px;
background:var(--surface);color:var(--ink2);border:1px solid var(--ring);border-radius:8px;
box-shadow:0 4px 14px rgba(0,0,0,.12);font-size:13px;font-weight:400;line-height:1.45;
text-align:left;white-space:normal}
.bang:hover .tip,.bang:focus .tip{display:block}
.attn{color:var(--ink2);font-size:14px;margin:6px 0 0}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.92em;background:var(--grid);
padding:0 4px;border-radius:4px}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:14px}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--ink2);font-weight:600}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
h3{font-size:15px;margin:14px 0 4px}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--ink2);margin:6px 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;
vertical-align:-1px}
.empty{color:var(--muted);font-style:italic}
svg text{fill:var(--ink2);font-size:12px}
@media print{body{background:#fff}.card{border-color:#ccc}nav{display:none}main{padding-left:20px}
.tabs>.panel{display:block}.tabs>label{display:none}}
"""
for _i, (_l, _d) in enumerate(zip(_SLOTS_LIGHT, _SLOTS_DARK), 1):
    _CSS = _CSS.replace(f"@L{_i}", _l).replace(f"@D{_i}", _d)


def n(x) -> str:
    """A count with thousands separators; '—' for unknown."""
    return "—" if x is None else f"{int(x):,}"


def pct(part, whole) -> str:
    """A whole-number share, with one decimal where rounding would read as all or none."""
    if not whole:
        return "—"
    v = 100 * part / whole
    if 0 < part < whole and (round(v) in (0, 100)):
        return f"{v:.1f}%"
    return f"{v:.0f}%"


def _label(s) -> str:
    return escape(str(s).replace("_", " "))


def hint(tip: str) -> str:
    """An ⓘ that shows `tip` on hover or focus."""
    return (f'<span class="info" tabindex="0" aria-label="{escape(tip)}">ⓘ'
            f'<span class="tip" role="tooltip">{escape(tip)}</span></span>')


def kpis(items: list[tuple], *, one_line: bool = False) -> str:
    """Tiles of (label, value, sublabel[, hover text])."""
    return f'<div class="kpis{" row" if one_line else ""}">' + "".join(
        f'<div class="kpi"><div class="l">{escape(it[0])}{hint(it[3]) if len(it) > 3 and it[3] else ""}'
        f'</div><div class="v">{escape(it[1])}</div><div class="s">{escape(it[2])}</div></div>'
        for it in items) + "</div>"


def table(headers: list[str], rows: list[list], numeric: set[int] = frozenset()) -> str:
    if not rows:
        return '<p class="empty">Nothing to list.</p>'
    def th(h) -> str:   # a header, or (header, hover text)
        return escape(h[0]) + hint(h[1]) if isinstance(h, tuple) else escape(h)
    head = "".join(f'<th class="n">{th(h)}</th>' if i in numeric else f"<th>{th(h)}</th>"
                   for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(
        f'<td class="n">{escape(str(c))}</td>' if i in numeric else f"<td>{escape(str(c))}</td>"
        for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def bars(items: list[tuple[str, float]], title: str, fmt=None, colors: dict | None = None) -> str:
    """Horizontal bars, one series (the section's hue, no legend): label left, value at the tip.
    `fmt` writes a value (default: a count with separators). `colors` gives a bar its own colour by
    label (the cost charts colour each stage as its section); every bar is labelled, so the colour
    is never the only cue."""
    fmt = fmt or (lambda v: f"{v:,.0f}")
    items = [(k, v) for k, v in items if v]
    if not items:
        return ""
    if len(items) > _MAX_BARS:
        rest = items[_MAX_BARS - 1:]   # labelled so it cannot be read as a category named "other"
        items = items[:_MAX_BARS - 1] + [(f"the other {len(rest)}", sum(v for _k, v in rest))]
    label_w, bar_w, row_h, thick = 190, 560, 26, 14
    top = max(v for _k, v in items)
    h = row_h * len(items) + 6
    out = [f'<svg role="img" aria-label="{escape(title)}" viewBox="0 0 {label_w + bar_w + 70} {h}" '
           f'width="100%" style="max-width:{label_w + bar_w + 70}px">',
           f'<line x1="{label_w}" y1="0" x2="{label_w}" y2="{h}" stroke="var(--axis)" stroke-width="1"/>']
    for i, (k, v) in enumerate(items):
        y = i * row_h + (row_h - thick) / 2
        w = max(2.0, bar_w * v / top)
        lab = str(k).replace("_", " ")
        col = (colors or {}).get(k, "var(--bar)")
        short = lab if len(lab) <= 28 else lab[:27] + "…"
        out.append(f'<g><title>{escape(lab)}: {escape(fmt(v))}</title>'
                   f'<text x="{label_w - 8}" y="{y + thick - 3}" text-anchor="end">{escape(short)}</text>'
                   f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{thick}" rx="4" fill="{col}"/>'
                   f'<rect x="{label_w}" y="{y}" width="{min(4, w):.1f}" height="{thick}" fill="{col}"/>'
                   f'<text x="{label_w + w + 6:.1f}" y="{y + thick - 3}">{escape(fmt(v))}</text></g>')
    out.append("</svg>")
    return "".join(out)


#: Most columns `columns` draws; more are folded so the chart is drawn at full size.
_MAX_COLS = 16


def _fold_columns(items: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """At most `_MAX_COLS` columns: the run of consecutive columns holding the most, with the
    columns before and after it summed into one "before …" and one "after …" column."""
    if len(items) <= _MAX_COLS:
        return items
    w = _MAX_COLS - 2
    start = max(range(len(items) - w + 1), key=lambda i: (sum(v for _k, v in items[i:i + w]), i))
    keep, before, after = items[start:start + w], items[:start], items[start + w:]
    return ([(f"before {keep[0][0]}", sum(v for _k, v in before))] if before else []) + keep \
        + ([(f"after {keep[-1][0]}", sum(v for _k, v in after))] if after else [])


def _col_label(label: str, x: float, y: float) -> str:
    """A column's axis label; a folded column's ("before 2013") on two lines, so every column
    keeps its width."""
    words = label.split(" ", 1)
    if len(words) == 1:
        return f'<text x="{x}" y="{y}" text-anchor="middle">{escape(label)}</text>'
    return (f'<text x="{x}" y="{y}" text-anchor="middle">{escape(words[0])}'
            f'<tspan x="{x}" dy="13">{escape(words[1])}</tspan></text>')


def columns(items: list[tuple[str, int]], title: str) -> str:
    """Vertical columns for an ordered axis (years): one series, value on each cap. More than
    `_MAX_COLS` columns are folded at the ends (`_fold_columns`)."""
    items = _fold_columns([(k, v) for k, v in items if v])
    if not items:
        return ""
    col, gap, h_plot = 34, 14, 120
    top = max(v for _k, v in items)
    width = len(items) * (col + gap) + gap
    out = [f'<svg role="img" aria-label="{escape(title)}" viewBox="0 0 {width} {h_plot + 52}" '
           f'width="100%" style="max-width:{width}px">',
           f'<line x1="0" y1="{h_plot + 18}" x2="{width}" y2="{h_plot + 18}" stroke="var(--axis)"/>']
    for i, (k, v) in enumerate(items):
        x = gap + i * (col + gap)
        hh = max(2.0, h_plot * v / top)
        y = h_plot + 18 - hh
        out.append(f'<g><title>{escape(str(k))}: {v:,}</title>'
                   f'<rect x="{x}" y="{y:.1f}" width="{col}" height="{hh:.1f}" rx="4" fill="var(--bar)"/>'
                   f'<rect x="{x}" y="{max(y, h_plot + 14):.1f}" width="{col}" height="4" fill="var(--bar)"/>'
                   f'<text x="{x + col / 2}" y="{y - 4:.1f}" text-anchor="middle">{v:,}</text>'
                   + _col_label(str(k), x + col / 2, h_plot + 34) + '</g>')
    out.append("</svg>")
    return "".join(out)


def stack(parts: list[tuple[str, int]], title: str, *, ordinal: bool = False) -> str:
    """One part-to-whole bar (at most four parts, fixed slot order) with a legend that carries
    each part's count and share, so identity never rests on colour alone. `ordinal` parts (an
    order, high to low) take one hue, dark to light, instead of the categorical slots."""
    parts = [(k, v) for k, v in parts if v][:4]
    total = sum(v for _k, v in parts)
    if not total:
        return ""
    W, H, x = 760, 18, 0.0
    segs = []
    for i, (k, v) in enumerate(parts):
        w = W * v / total
        fill = "var(--bar)" if ordinal else f"var(--s{i + 1})"
        op = f' fill-opacity="{_ORDINAL_OPACITY[i]}"' if ordinal else ""
        segs.append(f'<g><title>{escape(k)}: {v:,} ({pct(v, total)})</title>'
                    f'<rect x="{x:.1f}" y="0" width="{max(w - 2, 1):.1f}" height="{H}" rx="3" '
                    f'fill="{fill}"{op}/></g>')
        x += w
    def swatch(i: int) -> str:
        return (f"background:var(--bar);opacity:{_ORDINAL_OPACITY[i]}" if ordinal
                else f"background:var(--s{i + 1})")
    legend = "".join(f'<span><i style="{swatch(i)}"></i>{escape(k)} · {v:,} ({pct(v, total)})</span>'
                     for i, (k, v) in enumerate(parts))
    return (f'<svg role="img" aria-label="{escape(title)}" viewBox="0 0 {W} {H}" width="100%" '
            f'style="max-width:{W}px">{"".join(segs)}</svg><div class="legend">{legend}</div>')


#: What each stage is responsible for, shown on hover or focus of the ⓘ beside its title.
STAGE_INFO = (
    "Converts every document (PDF, slides, spreadsheets, images, text) to text once. A file whose "
    "bytes have not changed is never converted again.",
    "Sets what the build looks for: the genres of documents, the entity types they mention, and "
    "the reference lists those are matched against. A person approves it before the build uses it.",
    "Sorts each document into a genre and takes short notes from it, one fact per note, with the "
    "document and page it came from. It also keeps every name the document contains.",
    "Links each name in the notes to one entity, using a reference list where the profile names "
    "one. A model helps with abbreviations, unclear names and doubtful list matches.",
    "Finds entities that are the same thing under different names and merges them. Merges the "
    "model is sure of are made automatically unless a check holds them back; the rest wait for a person.",
    "Groups notes that state the same fact across documents into claims, scored by their support. "
    "It works out which documents revise which, and marks where sources disagree and newer evidence replaces older.",
    "Writes one cited article per entity from its claims. Every statement points back to its "
    "sources.",
    "Keeps the knowledge base current: rebuilds claims and pages whose notes changed and repairs "
    "broken links. It also fills what older builds lack: search vectors, names and metadata.",
)
ACCOUNTING_INFO = ("Model use per stage over every build pass: clock time, tokens, and cost.")


def _code(text: str) -> str:
    """`…` in already-escaped text, as inline code, and [text](https://…) as a link."""
    text = re.sub(r"\[([^\]]+)\]\((https://[^)\s]+)\)", r'<a href="\2">\1</a>', text)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", text)


def card(anchor: str, title: str, what: str, lead: str, body: str, *, style: str = "",
         cls: str = "card", info: str = "", attention: str | None = None, failed: str = "",
         waiting: str | None = None) -> str:
    """One collapsible card: the title and its one-sentence summary stay visible; the numbers,
    charts and tables open below it. `info` is shown on hover or focus of an ⓘ beside the title.
    The link target sits inside the card, so following a sidebar link opens a closed card
    (browsers reveal a closed `<details>` holding the target)."""
    tip = (f'<span class="info" tabindex="0" aria-label="{escape(info)}">ⓘ'
           f'<span class="tip" role="tooltip">{escape(info)}</span></span>' if info else "")
    return (f'<details class="{cls}"{style}><summary><h2>{escape(title)}{tip}'
            f'<small>{escape(what)}</small></h2><p class="lead">{escape(lead)}</p>'
            + (f'<p class="attn">{_flag(_NEEDS_A_LOOK)} {_code(escape(attention))}</p>'
               if attention and _code(escape(attention)) not in failed else "")
            + (f'<p class="attn">{_flag(_NEEDS_A_LOOK)} {_code(escape(waiting))}</p>'
               if waiting else "")
            + failed + '</summary>'
            f'<span class="anchor" id="{anchor}"></span>{body}</details>')


def section(num: int, title: str, what: str, lead: str, body: str, built: bool = True,
            done: bool | None = None, attention: str | None = None, failed: str = "",
            waiting: str | None = None) -> str:
    """A stage's card. Its colour line is the stage's colour once the stage is `done` (by default,
    once it is `built`) and grey until then. `attention`, when set, is shown under the summary.
    `failed` (`_failed`) is shown under the summary whether or not the stage is built, so a stage
    whose every unit failed still says so."""
    bar = f"var(--s{num})" if (built if done is None else done) else "var(--muted)"
    return card(f"s{num}", f"{num} · {title}", what, lead, body if built else "",
                style=f' style="--bar:{bar}"', cls="card stage", info=STAGE_INFO[num - 1],
                attention=attention if built else None, failed=failed,
                waiting=waiting if built else None)


# ---------------------------------------------------------------- the eight sections + header
#: The marks a stage can carry: built, not built yet. Attention is shown inside the stage's card.
_MARK = {"ok": "✓", "no": "○"}
def _flag(tip: str, *, soft: bool = False) -> str:
    """The mark before a summary line: `!` for what needs a look, a dot for a small share of
    failures; `tip` shows on hover or focus."""
    return (f'<span class="bang{" soft" if soft else ""}" tabindex="0" aria-label="{escape(tip)}">'
            f'{"•" if soft else "!"}<span class="tip" role="tooltip">{escape(tip)}</span></span>')


#: The two marks' hovers, the same on every card; the line itself says how many, of how many.
_NEEDS_A_LOOK = (f"Needs a look: something waits for a person, or this stage failed on "
                 f"{ATTENTION_SHARE:.0%} or more of its items.")
_SMALL_SHARE = (f"Fewer than {ATTENTION_SHARE:.0%} of this stage's items failed; the rest of its "
                "results stand.")


def _mark(state: str) -> str:
    return _MARK[state]


def _status(d: dict) -> list[tuple[str, str]]:
    """Each stage and whether it has run: `ok` (built) or `no` (not built yet)."""
    return [(stage, "ok" if built else "no") for stage, built in _built(d)]


def _built(d: dict) -> list[tuple[str, bool]]:
    return [
        ("decode", d["documents"]["converted"] > 0),
        ("profile", d["setup"]["stamp"] is not None),
        ("ingest", d["notes"]["notes"] > 0),
        ("resolve", d["entities"]["linked"] > 0),
        ("harmonize", d["duplicates"]["groups"] > 0),
        ("claims", d["claims"]["claims"] > 0),
        ("generate", d["pages"]["pages"] > 0),
        ("lint", d["upkeep"]["lint_ran"] and d["claims"]["claims"] > 0),
    ]


def header(d: dict, name: str, store_path: str) -> str:
    ov, status = d["overview"], _status(d)
    # The stage strip and the cards show what is built; the line says only when nothing is.
    lead = "" if any(st != "no" for _s, st in status) else "Nothing built yet."
    last = ov["last_pass"]
    last_txt = (f'Last build pass: {last["run_label"]} ({last["command"]}), finished '
                f'{(last["ended_at"] or "still running")[:16].replace("T", " ")} UTC.' if last else "")
    last_tip = hint("A pass is one run of a stage, named by its --run-label; the stage is in "
                    "brackets.") if last else ""
    made = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    words = {"ok": "done", "no": "not yet"}
    steps = "".join(f'<div class="step"><b class="{st}">{_mark(st)} {escape(s)}</b>'
                    f'{words[st]}</div>' for s, st in status)
    return (f'<h1 class="top" id="top">Knowledge base: {escape(name)}</h1><p class="sub">{escape(" ".join(x for x in (lead, last_txt) if x))}{last_tip}</p>'
            f'<div class="strip">{steps}</div>'
            + kpis([("Documents", n(ov["documents"]), ""), ("Notes", n(ov["notes"]), "facts taken from documents"),
                    ("Entities", n(ov["entities"]), "things the notes name"
                     + (f", after {n(ov['merged'])} merges" if ov.get("merged") else "")),
                    ("Claims", n(ov["claims"]), "facts checked across documents"),
                    ("Pages", n(ov["pages"]), "one article per entity")], one_line=True)
            + f'<p class="sub" style="font-size:12px;margin-top:10px">Store: {escape(store_path)} · '
            f'report made {made}</p>')


def s1_documents(x: dict) -> str:
    total, conv = x["total"], x["converted"]
    lead = (f"{n(conv)} of {n(total)} files were converted to text ({pct(conv, total)}); "
            f"{n(x['failed'])} could not be" + (f", and {n(x['not_yet'])} not tried yet"
                                                  if x.get("not_yet") else "") + ".")
    distinct = x.get("distinct")
    copies = [("Distinct files", n(distinct), f"{n(total - distinct)} are copies",
               "Files with identical bytes are counted once, wherever they are stored.")] \
        if distinct is not None and distinct < total else []
    body = kpis([("Files", n(total), ""), *copies, ("Converted", n(conv), pct(conv, total)),
                 ("Could not convert", n(x["failed"]), ""),
                 ("Waiting for a text-quality ruling", n(x["quality_review"]), "documents"),
                 *([("Text extracted", f"{x['text_bytes'] / 1e6:,.0f} MB", "")] if x["text_bytes"] else []),
                 *([("Link to their web page", n(x["linked"]), pct(x["linked"], total),
                     "Files whose source has a web address (source_url), so citations can link to "
                     "it; see links.md.")]
                   if x.get("linked") else [])])
    body += "<h3>Files by type</h3>" + bars([(r["format"], r["documents"]) for r in x["by_format"]],
                                             "files by type")
    body += "<h3>Why files could not be converted</h3>" + table(
        ["Reason", "Files"], [[r, n(c)] for r, c in x["failed_by_reason"]], {1})
    return section(1, "Decode", "files converted to text", lead if total else "Not built yet: no documents converted.",
                   body, built=total > 0, attention=x.get("attention"), waiting=x.get("waiting_note"))


def s2_setup(x: dict, resolved: bool = True) -> str:
    """`resolved`: whether resolve has run; before it, the entity counts are not known yet."""
    st, p = x["stamp"], x["profile"]
    if not st:
        return section(2, "Profile", "what the build looks for", "Not set yet: no profile has been bound to this store.", "", False)
    lead = (f"The knowledge base uses the profile {st['name']} (version {st['version']}). It sets what "
            "genres of documents and entity types the build looks for.")
    body = ""
    if p:
        body += kpis([("Entity types", n(len(p["entity_types"])), "", "The kinds of things notes name."),
                      ("Genres", n(len(p["genres"])), "", "The kinds of documents."),
                      ("Note types", n(len(p["note_types"])), "", "The topics a note can have.")])
        body += ('<p class="sub">Each genre, entity type and note type, and how the build used it: '
                 'the <a href="#profile">Profile tab</a>.</p>')
    else:
        body += '<p class="empty">The profile file could not be read here; only its name is known.</p>'
    return section(2, "Profile", "what the build looks for", lead, body)


#: Where every failed unit is recorded, in the docs.
AUDIT_URL = f"{REPO_URL}/blob/main/docs/running.md#10-auditing-a-run"


def _failed(x: dict) -> str:
    """The stage's failed units, by kind, as one line at the top of its card, then where each is
    listed; empty if none."""
    note = x.get("failed_note")
    if not note:
        return ""
    where = x.get("failed_where") or {}
    at = "the store's `journal` table" + (f" and the run's log, `{where['log']}`"
                                          if where.get("log") else "")
    small = (x.get("failed_share") or 0) < ATTENTION_SHARE
    mark = _flag(_SMALL_SHARE, soft=True) if small else _flag(_NEEDS_A_LOOK)
    return (f'<p class="attn">{mark} {_code(escape(note))} Each is in {_code(escape(at))}; see '
            f'<a href="{AUDIT_URL}">Auditing a run</a>.</p>')


def s3_notes(x: dict) -> str:
    if not x["notes"]:
        return section(3, "Ingest", "facts taken from documents", "Not built yet: no notes have been taken from the documents.", "", False, failed=_failed(x))
    lead = (f"{n(x['notes'])} notes were taken from {n(x['documents_with_notes'])} documents; "
            f"{n(x['set_aside'])} documents were set aside"
            + (f", including the {n(x['failed_count'])} that failed" if x.get("failed_count") else "")
            + ".")
    body = kpis([("Notes", n(x["notes"]), ""), ("Documents with notes", n(x["documents_with_notes"]), ""),
                 ("Notes per document", f"{x['notes'] / max(1, x['documents_with_notes']):.0f}", "average"),
                 ("Documents set aside", n(x["set_aside"]), "")])
    body += ("<h3>Documents by genre</h3>" + f'<p class="sub">The {n(sum(k for _g, k in x["kinds"]))} '
             'classified documents; <code>other</code> is a document of none of the profile\'s genres.</p>'
             + bars(x["kinds"], "documents by genre"))
    body += ("<h3>Notes by note type</h3>" + '<p class="sub">A note whose topic is none of the '
             'profile\'s note types is filed under its document\'s genre.</p>'
             + bars(x["topics"], "notes by note type"))
    body += ("<h3>Documents by year</h3>" + f'<p class="sub">All {n(sum(k for _y, k in x["years"]) + x["undated"])} '
             'documents, by the date of their content.</p>' + columns(x["years"], "documents by year"))
    if x["undated"]:
        body += f'<p class="sub">{n(x["undated"])} documents have no date.</p>'
    order = [("high", "high"), ("medium", "medium"), ("low", "low"), ("not set", "not set")]
    body += "<h3>Authority of each document</h3>" + (
        '<p class="sub">How much a document is trusted, set by its genre as the profile ranks it; '
        '<code>not set</code> is a document not classified.</p>') + stack(
        [(lab, x["authority"].get(k, 0)) for k, lab in order], "source trust", ordinal=True)
    body += "<h3>Why documents were set aside</h3>" + table(
        ["Reason", "Documents"], [[r, n(c)] for r, c in x["set_aside_by_reason"]], {1})
    return section(3, "Ingest", "facts taken from documents", lead, body, attention=x.get("attention"), waiting=x.get("waiting_note"), failed=_failed(x))


def s4_entities(x: dict) -> str:
    if not x["linked"]:
        return section(4, "Resolve", "mentions linked to entities", "Not built yet: mentions have not been linked to entities.", "", False, failed=_failed(x))
    kinds = len(x["by_type"])
    lead = (f"{n(x['linked'])} of {n(x['mentions'])} mentions are linked to one of {n(x['entities'])} entities. "
            f"{x['listed_kinds']} of the {kinds} kinds of thing are checked against a reference list; there, "
            f"{pct(x['matched_mentions'], x['listed_mentions'])} of mentions point to a listed entry, and the "
            "rest are names the list does not hold, kept as written. The other kinds are kept as written "
            "by design.")
    body = kpis([("Entities", n(x["entities"]), ""), ("Mentions linked", pct(x["linked"], x["mentions"]),
                  f"{n(x['linked'])} of {n(x['mentions'])}; {n(x['mentions'] - x['linked'])} not linked"),
                 ("Found in a reference list", pct(x["matched_mentions"], x["listed_mentions"]),
                  "of mentions, in kinds that have one")])
    body += "<h3>Entities by entity type</h3>" + bars([(t["type"], t["entities"]) for t in x["by_type"]], "entities by entity type")
    body += table(["Entity type", "Entities", "Mentions", "Mentions found in a reference list"],
                  [[t["type"].replace("_", " "), n(t["entities"]), n(t["mentions"]),
                    pct(t["matched_mentions"], t["mentions"]) if t["has_list"]
                    else "no list: kept as written"]
                   for t in x["by_type"]],
                  {1, 2, 3})
    return section(4, "Resolve", "mentions linked to entities", lead, body, attention=x.get("attention"), waiting=x.get("waiting_note"), failed=_failed(x))


def s5_duplicates(x: dict) -> str:
    if not x["groups"]:
        return section(5, "Harmonize", "duplicate entities merged", "Not built yet: no duplicate check has run.", "", False, failed=_failed(x))
    lead = (f"{n(x['groups'])} groups of possible duplicates were checked; {n(x['no_merge'])} held no "
            f"duplicates and {n(x['failed'])} could not be checked. The checks merged {n(x['merged'])} "
            f"entities automatically and proposed {n(x['waiting'])} merges that wait for a person.")
    body = kpis([("Groups checked", n(x["groups"]), ""), ("No duplicates", n(x["no_merge"]), "groups"),
                 ("Merged", n(x["merged"]), "entities, automatically"),
                 ("Waiting for a person", n(x["waiting"]), "proposed merges"),
                 ("Could not be checked", n(x["failed"]), "groups")])
    body += "<h3>Merges by kind</h3>" + bars(x["merged_by_type"], "merges by kind")
    body += "<h3>Proposed merges waiting for a person, by confidence</h3>" + table(
        ["Confidence", "Proposed merges"], [[c, n(k)] for c, k in x["waiting_by_confidence"]], {1})
    return section(5, "Harmonize", "duplicate entities merged", lead, body, attention=x.get("attention"), waiting=x.get("waiting_note"), failed=_failed(x))


def s6_claims(x: dict) -> str:
    if not x["claims"]:
        return section(6, "Claims", "facts checked across documents", f"Not built yet: {n(x['entities_subject'])} entities have "
                       "notes about them waiting to be turned into claims.", "", False, failed=_failed(x))
    conf = x["confidence"]
    lead = (f"{n(x['claims'])} claims about {n(x['entities_with_claims'])} of the {n(x['entities_subject'])} "
            f"entities that notes are about; {n(x['disputed'])} are disputed and {n(x['replaced'])} were "
            "replaced by newer evidence. The other "
            f"{n(max(0, x['entities_named'] - x['entities_subject']))} entities are only mentioned in notes "
            "about something else, so they have no claims of their own.")
    body = kpis([("Claims", n(x["claims"]), ""), ("Disputed", n(x["disputed"]), "sources disagree"),
                 ("Replaced by newer evidence", n(x["replaced"]), ""),
                 ("Entities with claims", pct(x["entities_with_claims"], x["entities_subject"]),
                  "of the entities notes are about")])
    body += "<h3>How sure the claims are</h3>" + (
        '<p class="sub">High: three or more supporting notes from separate documents (revisions of one '
        'record count once), or a high-authority source. Medium: two, or a medium-authority source. '
        'Low: weaker support. A disputed or replaced claim drops one level.</p>') + stack(
        [("high", conf.get("high", 0)), ("medium", conf.get("medium", 0)), ("low", conf.get("low", 0))],
        "claim confidence", ordinal=True)
    return section(6, "Claims", "facts checked across documents", lead, body, failed=_failed(x),
                   attention=x.get("attention"), waiting=x.get("waiting_note"))


def s7_pages(x: dict) -> str:
    if not x["pages"]:
        return section(7, "Generate", "one page per entity", "Not built yet: no entity pages have been written.", "", False, failed=_failed(x))
    lead = (f"{n(x['pages'])} pages for the {n(x['entities_subject'])} entities that notes are about "
            f"({pct(x['pages'], x['entities_subject'])}); a typical page is {n(x['words_median'])} words.")
    body = kpis([("Pages", n(x["pages"]), ""), ("Typical length", f"{n(x['words_median'])} words", "median"),
                 ("Longest", f"{n(x['words_longest'])} words", "")])
    body += "<h3>Pages by kind</h3>" + bars(x["by_type"], "pages by kind")
    return section(7, "Generate", "one page per entity", lead, body, attention=x.get("attention"), waiting=x.get("waiting_note"), failed=_failed(x))


def s8_upkeep(x: dict) -> str:
    vec = dict(x["vectors"])
    best = max(vec.values()) if vec else 0
    issues = x["broken_links"] + x["outdated"] + (x["stale_claim_entities"] or 0)
    if x["stale_claim_entities"] is None:
        lead = "Nothing to refresh yet: no claims or pages have been built."
    elif not issues:
        lead = "Claims and pages are up to date with their notes."
    else:
        parts = [(x["stale_claim_entities"] or 0, "entity whose notes changed since its claims were built",
                  "entities whose notes changed since their claims were built"),
                 (x["outdated"], "claim or page built from a note that changed since",
                  "claims or pages built from notes that changed since"),
                 (x["broken_links"], "link to an item that no longer exists",
                  "links to items that no longer exist")]
        lead = "Out of date: " + ", ".join(f"{n(k)} {one if k == 1 else many}"
                                            for k, one, many in parts if k) + "."
    lead += f" {pct(best, x['nodes'])} of items can be found by meaning, not only by words."
    if not x["lint_ran"]:
        lead = "Not run yet: no lint pass has finished on this store. " + lead
    body = kpis([("Broken links", n(x["broken_links"]), "links to an item that no longer exists"),
                 ("Built from changed notes", n(x["outdated"]), "claims or pages to rebuild"),
                 ("Entities whose notes changed",
                  "not built" if x["stale_claim_entities"] is None else n(x["stale_claim_entities"]),
                  "since their claims were built"),
                 ("Searchable by meaning", pct(best, x["nodes"]),
                  f"{n(best)} of {n(x['nodes'])}" + (f"; {n(x['nodes'] - best)} without a vector"
                                                    if x["nodes"] > best else ""))])
    body += "<h3>Search vectors</h3>" + table(
        [("Model", "The embedding model that turned each item into a vector for search by meaning "
                   "(EKG_EMBED_MODEL), and its vector size."), "Items with a current vector"], [[m, n(c)] for m, c in x["vectors"]], {1})
    return section(8, "Lint", "is everything up to date", lead, body,
                   done=x["lint_ran"], attention=x.get("attention"), waiting=x.get("waiting_note"))


def _tokens(v: float) -> str:
    return f"{v / 1e9:,.2f}B" if v >= 1e9 else f"{v / 1e6:,.1f}M" if v >= 1e6 else f"{v:,.0f}"


def _dollars(v: float) -> str:
    return f"${v:,.0f}" if v >= 100 else f"${v:,.2f}"


def _model_name(model: str) -> str:
    """A model id without its provider prefix (`us.anthropic.`), for labels."""
    return re.sub(r"^(?:[a-z]{2}\.)?anthropic\.", "", model)


def _prices_used(x: dict) -> str:
    """The prices the cost figures use, per model used, in US dollars per 1M tokens."""
    rows = [m for m in x.get("models") or [] if m.get("price")]
    if not rows:
        return ""
    def usd(v):
        return "—" if v is None else f"${v:,.2f}"
    return ("<h3>Prices used (US dollars per 1M tokens)</h3>"
            + table(["Model", "Input", "Output", "Cache read", "Cache write"],
                    [[_model_name(m["model"]), *(usd(v) for v in m["price"])] for m in rows],
                    {1, 2, 3, 4}))


def _by_model(x: dict) -> str:
    """Cost per model: a bar per priced model and a table of every model with the stages that
    used it."""
    ms = x.get("models") or []
    if not ms:
        return ""
    return ("<h3>Cost by model (US dollars)</h3>"
            + bars([(_model_name(m["model"]), m["dollars"]) for m in ms if m["priced"]],
                   "cost by model", fmt=_dollars)
            + table(["Model", "Used by", "Model calls", "Tokens read", "Tokens written", "Cost"],
                    [[_model_name(m["model"]), ", ".join(m["stages"]), n(m["calls"]),
                      _tokens(m["tokens_read"]), _tokens(m["tokens_written"]),
                      _dollars(m["dollars"]) if m["priced"] else "no price"] for m in ms],
                    {2, 3, 4, 5}))


def accounting(x: dict) -> str:
    """Cost and time, after the eight stages: one tab for clock time, one for tokens and dollars.
    Tokens and dollars are two charts on one stage order, never one chart with two axes. Each
    stage's bar wears its section's colour; embeddings belong to no single stage, so they are grey."""
    st = x["stages"]
    cols = {s: f"var(--s{i})" for i, s in enumerate(STAGES, 1)}
    cols["embeddings"] = "var(--muted)"
    if not st:
        return card("acct", "Cost and time", "model use by stage", "No model use recorded yet.", "",
                    info=ACCOUNTING_INFO, cls="card stage", style=' style="--bar:var(--muted)"')
    def _hours(h):
        return "—" if h is None else f"{h:,.1f} h"

    time_tab = (kpis([("Clock time", f"{x['clock_hours']:,.0f} h", "summed over runs, gaps included"),
                      ("Model calls", n(sum(a["calls"] for a in st)), "")])
                + "<h3>Clock time by stage (hours)</h3>"
                + bars([(a["stage"], a["clock_hours"]) for a in st if a["clock_hours"]],
                       "clock time by stage", fmt=lambda v: f"{v:,.1f} h", colors=cols)
                + '<p class="sub">Clock time is from each pass\'s start to its end, summed per stage. '
                  'A pass resumed across Jobs includes the time between them; a stage with no timed '
                  'pass shows —.</p>'
                + table(["Stage", "Model calls", "Clock time", "Models"],
                        [[a["stage"], n(a["calls"]), _hours(a["clock_hours"]),
                          ", ".join(_model_name(m) for m in a["models"])]
                         for a in st], {1, 2}))
    basis = x["basis"]
    if basis is None:
        note = ('<p class="sub">No prices file given (<code>sagekg report --prices FILE</code>, or '
                "<code>EKG_PRICES</code>): tokens are counted, not priced.</p>")
    elif x["unpriced"]:
        note = (f'<p class="sub">No price in the prices file for '
                f'{escape(", ".join(_model_name(m) for m in x["unpriced"]))}; '
                "its tokens are counted but not priced.</p>")
    else:
        note = ""
    at = f"at {basis}" if basis else "no prices file"
    cost_tab = (kpis([("Tokens", _tokens(x["tokens"]), "read + written"),
                      ("Cost", _dollars(x["dollars"]) if basis else "—", at)])
                + "<h3>Tokens by stage</h3>"
                + bars([(a["stage"], a["tokens_read"] + a["tokens_written"]) for a in st],
                       "tokens by stage", fmt=_tokens, colors=cols)
                + f"<h3>Cost by stage (US dollars, {escape(at)})</h3>"
                + bars([(a["stage"], a["dollars"]) for a in st], "cost by stage", fmt=_dollars, colors=cols)
                + table(["Stage", "Tokens read", "Tokens written", "Cost"],
                        [[a["stage"], _tokens(a["tokens_read"]), _tokens(a["tokens_written"]),
                          _dollars(a["dollars"])] for a in st], {1, 2, 3})
                + _by_model(x)
                + _prices_used(x)
                + note
                + ('<p class="sub">Priced at the rates in the table above; reading a cached prompt '
                   'costs less than fresh input.</p>' if basis else ""))
    cost_lead = f"{_dollars(x['dollars'])} at {basis}, " if basis else ""
    lead = (f"All passes so far: {cost_lead}{_tokens(x['tokens'])} tokens, "
            f"{x['clock_hours']:,.0f} hours of clock time, summed over runs.")
    tabs = ('<div class="tabs">'
            '<input type="radio" name="acct" id="tab-cost" checked><label for="tab-cost">Tokens and cost</label>'
            '<input type="radio" name="acct" id="tab-time"><label for="tab-time">Time</label>'
            f'<div class="panel p-cost">{cost_tab}</div><div class="panel p-time">{time_tab}</div></div>')
    # A colour line like a built stage's, in the report's accent; grey while nothing is recorded.
    return card("acct", "Cost and time", "model use by stage", lead, tabs, info=ACCOUNTING_INFO,
                cls="card stage")


#: one section per stage, in pipeline order (matches `_status`).
_SECTIONS = ("Decode", "Profile", "Ingest", "Resolve", "Harmonize", "Claims", "Generate", "Lint")


def sidebar(d: dict, name: str) -> str:
    """The section list, pinned top left: ✓ for a built stage, ○ for one not built yet."""
    links = "".join(
        f'<a href="#s{i}"><span class="{st}">{_mark(st)}</span>'
        f'{i} · {escape(title)}</a>'
        for i, (title, (_stage, st)) in enumerate(zip(_SECTIONS, _status(d)), 1))
    pv = (d.get("profile_view") or {}).get("profile")
    ct = "ok" if d["entities"]["linked"] > 0 else "no"   # the Contents grid fills in after resolve
    # As the stages: ✓ for a card the profile fills, ○ for one it leaves empty. Every card is in the
    # tab when a profile is, so each link lands there; with no profile, only the tab's own link.
    filled = set() if pv is None else {"p1", "p2", "p3", "p4", "p8"} | (
        {"p5"} if pv["guards"] else set()) | ({"p6"} if pv["generic_prompt"] else set()) | (
        {"p7"} if pv["optional"] else set())
    profile_links = "" if pv is None else "".join(
        f'<a href="#{a}"><span class="{st}">{_mark(st)}</span>{escape(t)}</a>'
        for a, t in _PROFILE_CARDS for st in ("ok" if a in filled else "no",))
    return (f'<nav aria-label="Sections"><p class="t">{escape(name)}</p>'
            f'<div class="navkb"><a href="#top"><span></span>Build</a>{links}'
            f'<a href="#acct"><span></span>Cost and time</a></div>'
            f'<div class="navpf"><a href="#profile"><span></span>Profile</a>{profile_links}</div>'
            f'<div class="navct"><a href="#contents"><span></span>Contents</a>'
            + f'<a href="#c1"><span class="{ct}">{_mark(ct)}</span>What it covers</a>'
            f'<a href="#c2"><span class="{ct}">{_mark(ct)}</span>What it knows most about</a>'
            f'<a href="#c3"><span class="{ct}">{_mark(ct)}</span>What it is about</a></div>'
            # Shown only when scripts run (`_SCRIPT`); without scripts every card works and the
            # button stays hidden.
            f'<button type="button" class="collapse" id="collapse-all" hidden>Collapse all</button></nav>')


#: The Profile tab's cards, for the sidebar (`profile_tab` writes them under these anchors).
_PROFILE_CARDS = (("p1", "Genres"), ("p2", "Entity types"), ("p3", "Note types"), ("p4", "Dates"),
                  ("p5", "Names kept apart"), ("p6", "Instruction, no genre"), ("p7", "Optional settings"),
                  ("p8", "The profile file"))


def _plain(name: str) -> str:
    return name.replace("_", " ")


def _role(role: str) -> str:
    """A date role in plain words: `presented_at` -> "presented"."""
    return _plain(role.removesuffix("_at"))


PROFILE_DOC = f"{REPO_URL}/blob/main/docs/profile.md"


def profile_tab(v: dict, *, built: bool, resolved: bool) -> str:
    """The Profile tab: the profile in use, field by field, with how the build used each."""
    latest, p = v.get("latest"), v.get("profile")
    head = '<h1 class="top">Profile</h1>'
    if p is None:
        if latest is None:
            msg = ("No profile is bound to this store yet. The profile stage measures the corpus after "
                   f'decode and writes one; see <a href="{PROFILE_DOC}">profile.md</a>.')
        else:
            why = v.get("load_error") or "it could not be read here"
            msg = (f"The last pass used {escape(latest['name'])} (version {escape(latest['version'])}), "
                   f"from <code>{escape(Path(str(latest['bound_from'] or '')).name or '?')}</code>, but "
                   f"{escape(why)}.")
        return f'<section id="profile">{head}<p class="sub">{msg}</p></section>'
    m = p.get("manifest") or {}
    bits = [f"{escape(p['name'])} · version {escape(p['version'])}"]
    if latest:
        bits.append(f"used since {escape(str(latest.get('since') or latest['stamped_at'])[:10])} · "
                    f"from <code>{escape(Path(str(latest['bound_from'] or '')).name)}</code>")
    if m.get("status"):
        ladder = " → ".join(m["ladder"]) if m.get("ladder") else ""
        set_by = ", ".join(f"{n(k)} {_plain(src)}" for src, k in sorted(m["set_by"].items(), key=lambda kv: -kv[1]))
        bits.append(f"status <b>{escape(m['status'])}</b>"
                    + (hint(f"The profile stage's ladder: {ladder}. A person moves a profile up it.") if ladder else ""))
        if set_by:
            bits.append(f"values set by: {escape(set_by)}")
    lines = [f'<p class="sub">{" · ".join(bits)}</p>']
    flags = []
    if v.get("differs"):
        flags.append(f"This tab shows {v['differs']['shown']}; the last pass used {v['differs']['stamped']}.")
    if v.get("unbound"):
        flags.append(f"The profile stage also wrote {', '.join(v['unbound'])}, which is not in use.")
    for f in flags:
        lines.append(f'<p class="attn">{_flag(_NEEDS_A_LOOK)} {escape(f)}</p>')
    if v.get("by_profile"):
        lines.append("<h3>Profiles the passes used</h3>" + table(
            ["Profile", "Version", "Passes", "First", "Last"],
            [[g["name"], g["version"], n(g["passes"]), str(g["first"])[:10], str(g["last"])[:10]]
             for g in v["by_profile"]], {2}))
    wait = "" if built else " Not built yet: the counts fill in once ingest has run."
    cards = []
    # Genres
    g = p["genres"]
    body = ""
    if built:
        body += bars([(x["name"], x["documents"]) for x in g if x["documents"]], "documents by genre")
    rows = []
    for x in g:
        prompt = (f'<details><summary>{escape(x["about"])}</summary><p class="prompt">'
                  f'{escape(x["prompt"])}</p></details>' if x["prompt"] else escape(x["about"]) or "—")
        rows.append(f'<tr><td>{escape(_plain(x["name"]))}</td><td>{prompt}</td><td>{escape(x["authority"])}</td>'
                    f'<td>{escape(", ".join(x["filename_tokens"]) or "none")}</td>'
                    f'<td>{escape("; ".join(x["cues"]) or "none")}</td><td>{escape(x["read_as"])}</td>'
                    f'<td class="n">{n(x["documents"]) if built else "—"}</td></tr>')
    for k, c in sorted(p["genres_other"].items(), key=lambda kv: -kv[1]):
        label = "other (no genre matched)" if k in ("other", "unknown") else f"{k} (not in this profile)"
        rows.append(f'<tr><td>{escape(label)}</td><td colspan="5">—</td><td class="n">{n(c)}</td></tr>')
    head_row = ("<tr><th>Genre</th><th>What it is (its instruction opens on click)</th>"
                f"<th>Authority{hint('How far a genre is trusted when sources disagree: high, medium, low.')}</th>"
                "<th>Words in the file name</th><th>Phrases in the text</th><th>Read as</th>"
                '<th class="n">Documents</th></tr>')
    body += f"<table><thead>{head_row}</thead><tbody>{''.join(rows)}</tbody></table>"
    cards.append(card("p1", f"Genres ({n(len(g))})", "the kind of document — the kinds this build recognises",
                      "A document is given the genre whose file-name words or text phrases it matches (or the "
                      "model's pick); the genre sets its authority and the instruction its notes are taken by."
                      + wait, body, cls="card stage", style=' style="--bar:var(--s1)"'))
    # Entity types
    e = p["entity_types"]
    body = ""
    if resolved:
        body += bars([(_plain(x["type"]), x["entities"]) for x in e if x["entities"]], "entities by entity type")
    body += table(["Entity type", ("Matched against", "The reference list an entity type's names are looked up "
                                   "in; the others keep names as written."), "Entities",
                   "Mentions found in the list"],
                  [[_plain(x["type"]), x["list"] or "names kept as written",
                    n(x["entities"]) if resolved else "—",
                    pct(round(x["found_share"] * 1000), 1000) if x["found_share"] is not None else "—"]
                   for x in e] + [[f"{_plain(t)} (not in this profile)", "—", "—", "—"]
                                  for t in p["entity_types_extra"]], {2, 3})
    cards.append(card("p2", f"Entity types ({n(len(e))})", "the kind of thing a statement is about — what notes can name",
                      "Each name a note mentions is given one of these types, then linked to one entity."
                      + ("" if resolved else " Not resolved yet: entity counts fill in once resolve has run."),
                      body, cls="card stage", style=' style="--bar:var(--s2)"'))
    # Note types
    nt = p["note_types"]
    body = ""
    if built:
        items = [(_plain(x["type"]), x["notes"]) for x in nt if x["notes"]]
        if p["notes_by_genre_label"]:
            items.append(("labelled by genre", p["notes_by_genre_label"]))
        body += bars(sorted(items, key=lambda kv: -kv[1]), "notes by note type")
    unused = [_plain(x["type"]) for x in nt if not x["notes"]]
    if built and unused:
        body += f'<p class="sub">No note has these types: {escape(", ".join(unused))}.</p>'
    if built and p["notes_by_genre_label"]:
        body += (f'<p class="sub">{n(p["notes_by_genre_label"])} notes have none of these types and are '
                 "labelled by their document's genre.</p>")
    if not built:
        body += f'<p>{escape(", ".join(_plain(x["type"]) for x in nt))}</p>'
    cards.append(card("p3", f"Note types ({n(len(nt))})", "the topic of a statement — the topics a note can have",
                      "Each note is given one of these topics when the model can tell; otherwise its "
                      "document's genre." + wait, body, cls="card stage", style=' style="--bar:var(--s3)"'))
    # Dates
    dt = p["dates"]
    body = ""
    if built and dt["found_by"]:
        parts = dt["found_by"][:3]
        rest = sum(c for _k, c in dt["found_by"][3:])
        body += stack([(_plain(k), c) for k, c in parts] + ([("other", rest)] if rest else []),
                      "documents by where their date was found")
    if dt["role_priority"]:
        body += ("<h3>Which date counts</h3><p class=\"sub\">When a document holds several dates, the first "
                 "of these it has is its date:</p><p>" + escape(" → ".join(_role(r) for r in dt["role_priority"]))
                 + "</p>")
    if dt["patterns"]:
        prow = []
        for where, pat in dt["patterns"]:
            prow.append(f'<tr><td>{escape(where)}</td><td>{escape(_role(pat.role.value))}</td>'
                        f'<td>{escape(pat.precision.value)}</td><td>{escape(pat.confidence.value)}'
                        f'{hint("Pattern: " + pat.regex)}</td></tr>')
        body += ("<h3>Date patterns</h3><table><thead><tr><th>Looks in</th><th>Date it reads</th>"
                 "<th>Precision</th><th>Confidence</th></tr></thead><tbody>" + "".join(prow) + "</tbody></table>")
    lead = "How each document's date is found."
    if dt["scan_chars"]:
        lead += f" Dates in the text are looked for in its first {n(dt['scan_chars'])} characters."
    cards.append(card("p4", "Dates", "how a document is dated", lead, body, cls="card stage", style=' style="--bar:var(--s7)"'))
    # Cards the profile may leave empty: shown either way; an empty one is grey, like a stage not run.
    def maybe(anchor, title, what, hue, lead, body, empty_lead):
        if body:
            return card(anchor, title, what, lead, body, cls="card stage", style=f' style="--bar:var(--s{hue})"')
        return card(anchor, title, what, empty_lead, "", cls="card stage", style=' style="--bar:var(--muted)"')
    cards.append(maybe("p5", f"Names kept apart ({n(len(p['guards']))})" if p["guards"] else "Names kept apart",
                       "word pairs that stop a merge", 5,
                       "Two names that differ only by one of these pairs are never merged automatically.",
                       ("<p>" + escape(" · ".join(f"{a} / {b}" for a, b in p["guards"])) + "</p>") if p["guards"] else "",
                       "Not set: this profile names no word pairs that keep names apart."))
    cards.append(maybe("p6", "Instruction for a document of no genre", "how its notes are taken", 4,
                       _first_sentence_render(p["generic_prompt"]),
                       f'<p class="prompt">{escape(p["generic_prompt"])}</p>' if p["generic_prompt"] else "",
                       "Not set: a document of no genre is read with the engine's own instruction."))
    cards.append(maybe("p7", "Optional settings", "set in this profile", 6, "Settings the profile turns on.",
                       table(["Setting", "Value"], [[k, val] for k, val in p["optional"].items()]) if p["optional"] else "",
                       "Not set: this profile turns on no optional setting."))
    cards.append(card("p8", "The profile file", "every field, as written",
                      "The whole profile as the build reads it.",
                      f'<details><summary>Show</summary><pre class="raw">{escape(p["raw"])}</pre></details>',
                      cls="card stage", style=' style="--bar:var(--s8)"'))
    return f'<section id="profile">{head}{"".join(lines)}{"".join(cards)}</section>'


#: Coverage bins (share of an entity type's entities a note type names) and their fill strength.
_HEAT_BINS = ((0.5, 1.0), (0.2, 0.82), (0.05, 0.64), (0.01, 0.46), (0.001, 0.3), (0.0, 0.16))
_CELL = 16


def _top_genres(counter, k: int | None = 3) -> str:
    total = sum(counter.values())
    return ", ".join(f"{_plain(g)} {round(100 * c / total)}%" for g, c in counter.most_common(k)) if total else ""


#: Genre colours for the Contents tracks: the report's categorical slots, then four more; genres past
#: them share the last, grey, as "other".
_GENRE_COLOURS = _SLOTS_LIGHT + ("#8c564b", "#17becf", "#bcbd22", "#6b7280")
_TRACK = 10


#: The smallest share `_cluster` tells apart from zero (0.01%): log-scaling starts here.
_LOG_FLOOR = 1e-4


def _cluster(m) -> tuple[list[int], list[tuple[int, int, float, int]]]:
    """Average-linkage hierarchical clustering of the rows of `m` (shares, 0–1), on correlation
    distance between their log-scaled values: the standard heatmap choice for values spanning
    orders of magnitude, the same for every project. A row that does not vary is at distance 1
    from everything. Returns the leaf order and the merges as (a, b, height, new id), ids 0..n-1
    the leaves, n.. the merges in order. Deterministic; numpy only."""
    import numpy as np
    raw = np.asarray(m, dtype=float)
    x = np.where(raw > 0, np.log10(np.maximum(raw, _LOG_FLOOR)) - np.log10(_LOG_FLOOR) + 1.0, 0.0)
    x = x - x.mean(axis=1, keepdims=True) if x.size else x     # centred: cosine is then correlation
    n = len(x)
    if n < 2:
        return list(range(n)), []
    norm = np.linalg.norm(x, axis=1)
    safe = np.where(norm == 0, 1.0, norm)
    sim = (x @ x.T) / np.outer(safe, safe)
    d = 1.0 - sim
    d[norm == 0, :] = 1.0
    d[:, norm == 0] = 1.0
    np.fill_diagonal(d, 0.0)
    members = {i: [i] for i in range(n)}
    active = list(range(n))
    merges, nxt = [], n
    dist = {(i, j): d[i, j] for i in range(n) for j in range(i + 1, n)}
    while len(active) > 1:
        (a, b), h = min((((p, q), dist[(min(p, q), max(p, q))])
                         for k, p in enumerate(active) for q in active[k + 1:]),
                        key=lambda t: (t[1], t[0]))     # the closest pair; ties by id, so the tree is fixed
        members[nxt] = members[a] + members[b]
        merges.append((a, b, float(h), nxt))
        active = [i for i in active if i not in (a, b)]
        for o in active:
            pa = [(min(o, a), max(o, a)), (min(o, b), max(o, b))]
            na, nb = len(members[a]), len(members[b])
            dist[(min(o, nxt), max(o, nxt))] = (dist[pa[0]] * na + dist[pa[1]] * nb) / (na + nb)
        active.append(nxt)
        nxt += 1
    return members[active[0]], merges


def _dendrogram(merges, pos: dict[int, float], *, horizontal: bool, origin: float, depth: float) -> str:
    """The tree of `_cluster` as SVG paths. `pos` gives each leaf's centre along the grid; heights
    run from `origin` over `depth` pixels (up for columns, right for rows)."""
    if not merges:
        return ""
    top = max(h for _a, _b, h, _i in merges) or 1.0
    at, height = dict(pos), {k: 0.0 for k in pos}
    paths = []
    for a, b, h, i in merges:
        at[i] = (at[a] + at[b]) / 2
        height[i] = h
        ha, hb, hh = (origin + (height[a] / top) * depth * (1 if horizontal else -1),
                      origin + (height[b] / top) * depth * (1 if horizontal else -1),
                      origin + (h / top) * depth * (1 if horizontal else -1))
        if horizontal:   # rows: the tree grows to the right
            paths.append(f"M{ha:.1f},{at[a]:.1f}H{hh:.1f}V{at[b]:.1f}H{hb:.1f}")
        else:            # columns: the tree grows upwards
            paths.append(f"M{at[a]:.1f},{ha:.1f}V{hh:.1f}H{at[b]:.1f}V{hb:.1f}")
    return f'<path d="{" ".join(paths)}" fill="none" stroke="var(--ink2)" stroke-width="1"/>'


def reading_box(r: dict | None) -> str:
    """The model-written reading of the grid (`interpret.py`), marked as such; or, without one,
    the one line saying why."""
    if not r:
        return ""
    if not r.get("takeaways"):
        return f'<p class="sub" id="c0">Reading: none — {escape(r.get("reason") or "not available")}.</p>'
    def item(t: str) -> str:
        # A takeaway's own "- " lines (or " - " runs), such as a group's members, as a sub-list.
        head, *rest = [x.strip() for x in re.split(r"\n|\s+-\s+(?=\S)", t) if x.strip()]
        sub = [x[2:] if x.startswith("- ") else x for x in rest]
        return f"<li>{escape(head)}" + (("<ul>" + "".join(f"<li>{escape(x)}</li>" for x in sub) + "</ul>")
                                        if sub else "") + "</li>"
    items = "".join(item(t) for t in r["takeaways"])
    return (f'<details class="reading" id="c0"><summary><b>Reading</b> <span class="sub">— '
            f'model-written ({escape(r.get("model") or "")}, {escape(r.get("created") or "")}) from the '
            f'numbers in this grid only; not checked against the documents.</span></summary>'
            f'<ol>{items}</ol></details>')


def _bar(frac: float, colour: str = "var(--bar)") -> str:
    return (f'<span class="ib"><span style="width:{max(0.0, min(1.0, frac)) * 100:.0f}%;'
            f'background:{colour}"></span></span>')


def _leaderboard(rows: list[dict], once: bool) -> str:
    """The entity leaderboard: sortable by any column (click its header), filtered by type."""
    if not rows:
        return ""
    top = max(r["files"] for r in rows)
    types = sorted({r["type"] for r in rows})
    opts = "".join(f'<option value="{escape(t)}">{escape(_plain(t))}</option>' for t in types)
    body = []
    for r in rows:
        spec = r["specificity"]
        prof = ", ".join(f"{_plain(g)} ×{lv:g} ({n(k)} files)" for g, lv, k in r.get("lifts") or [])
        tip = f'{r["name"]}: ' + (f"its files are more often {prof} than the corpus as a whole"
                                  if prof else "no genre stands out among its files")
        body.append(
            f'<tr data-type="{escape(r["type"])}" data-tip="{escape(tip)}"><td>{escape(r["name"])}</td><td>{escape(_plain(r["type"]))}</td>'
            f'<td class="num" data-v="{r["files"]}">{n(r["files"])} {_bar(r["files"] / top)}</td>'
            f'<td class="num" data-v="{r["notes"]}">{n(r["notes"])}</td>'
            f'<td class="num" data-v="{r["genres"]}">{r["genres"]}</td>'
            f'<td class="num" data-v="{spec if spec is not None else -1}">'
            + (f'{spec:.2f} {_bar(spec, "var(--s2)")}' if spec is not None else "—") + "</td>"
            f'<td data-v="{escape(r["top_genre"] or "")}">' + (f'{escape(_plain(r["top_genre"]))} '
            f'{round(100 * r["top_share"])}%' if r["top_genre"] else "—") + "</td></tr>")
    about = (f"The {n(len(rows))} names the most distinct files carry, by entity type"
             + (" (copies of one file counted once)" if once else "") + ". Click a column to sort; hover "
             "a row for the genres its files come from more often than the corpus as a whole. "
             "Specificity: 0 = its files spread over every genre alike, 1 = one genre only.")
    return (f'<h3>Who and what the corpus talks about{hint(about)}</h3>'
            f'<p class="sub">Type <select id="board-type"><option value="">all</option>{opts}</select> '
            f'Name <input id="board-q" type="search" placeholder="e.g. part of a name" size="22"></p>'
            '<div class="boardwrap"><table id="board"><thead><tr><th>Name</th><th>Type</th>'
            '<th class="num">Files</th><th class="num">Notes</th><th class="num">Genres</th>'
            '<th class="num">Specificity</th><th>Top genre</th></tr></thead><tbody>'
            + "".join(body) + "</tbody></table></div>")


def _scatter(rows: list[dict]) -> str:
    """Frequency (distinct files, log scale) against specificity, a bubble per entity sized by its
    notes and coloured by its type (the largest types; the rest grey). Hover a bubble for its name
    and numbers."""
    import math
    pts = [r for r in rows if r["specificity"] is not None and r["files"] > 0]
    if len(pts) < 3:
        return ""
    W, H, L, B, T, R = 760, 440, 56, 40, 16, 16
    lo, hi = math.log10(min(r["files"] for r in pts)), math.log10(max(r["files"] for r in pts))
    hi = hi if hi > lo else lo + 1
    big = max(r["notes"] for r in pts)
    by_type = Counter(r["type"] for r in pts)
    colour = {t: _SLOTS_LIGHT[i] for i, (t, _k) in enumerate(by_type.most_common(len(_SLOTS_LIGHT)))}
    X = lambda f: L + (math.log10(f) - lo) / (hi - lo) * (W - L - R)
    Y = lambda v: T + (1 - v) * (H - T - B)
    out = [f'<svg id="scatter" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
           'aria-label="entities by how many files name them and how specific their files are">']
    for v in (0, 0.25, 0.5, 0.75, 1):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.0f}" y2="{Y(v):.0f}" stroke="var(--grid)"/>'
                   f'<text x="{L - 6}" y="{Y(v) + 4:.0f}" text-anchor="end">{v:g}</text>')
    for e in range(math.floor(lo), math.ceil(hi) + 1):
        for m in (1, 2, 5):                      # 1-2-5 ticks: a narrow range still gets several
            v = m * 10 ** e
            if lo <= math.log10(v) <= hi:
                out.append(f'<line y1="{T}" y2="{H - B}" x1="{X(v):.0f}" x2="{X(v):.0f}" stroke="var(--grid)"/>'
                           f'<text x="{X(v):.0f}" y="{H - B + 14}" text-anchor="middle">{n(v)}</text>')
    out.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 6}" text-anchor="middle">files that name it (log scale)</text>'
               f'<text transform="translate(14,{(T + H - B) / 2:.0f}) rotate(-90)" text-anchor="middle">specificity</text>')
    for r in sorted(pts, key=lambda r: -r["notes"]):
        rad = 3 + 14 * math.sqrt(r["notes"] / big)
        tip = (f'{r["name"]} ({_plain(r["type"])}): {n(r["files"])} files, {n(r["notes"])} notes, '
               f'{r["genres"]} genres, specificity {r["specificity"]:.2f}'
               + (f', top genre {_plain(r["top_genre"])} {round(100 * r["top_share"])}%' if r["top_genre"] else ""))
        out.append(f'<circle class="c" cx="{X(r["files"]):.1f}" cy="{Y(r["specificity"]):.1f}" r="{rad:.1f}" '
                   f'fill="{colour.get(r["type"], "#6b7280")}" fill-opacity="0.55" stroke="var(--surface)">'
                   f'<title>{escape(tip)}</title></circle>')
    out.append("</svg>")
    legend = " ".join(f'<span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
                      f'background:{c};vertical-align:-1px"></span> {escape(_plain(t))}' for t, c in colour.items())
    about = ("Each bubble is one of the names above: right = named in more files (log scale), up = its "
             "files concentrate in fewer genres (specificity), size = notes. Top right: frequent and "
             "focused; bottom right: everywhere. Hover a bubble for its name and numbers; zoom with the "
             "buttons.")
    return (f'<h3>Everywhere or focused: how widely each name is spread{hint(about)}</h3>'
            f'<p class="sub">Entity type: {legend} · grey: other types</p>'
            '<div class="zoom" data-for="scatter" hidden><button type="button" data-z="out">−</button>'
            '<button type="button" data-z="fit">fit</button><button type="button" data-z="in">+</button></div>'
            f'<div class="heatwrap">{"".join(out)}</div>')


def subjects_card(sj: dict | None) -> str:
    """The "What it is about" card: the most-named names per entity type, and a subject x genre
    heatmap of how over-represented each genre is among a subject's files, clustered as the grid."""
    if not sj or not (sj.get("board") or sj.get("names")):
        return ""
    names = _leaderboard(sj.get("board") or [], sj.get("copies_counted_once"))
    return card("c3", "What it is about", "the names its notes carry most, and where their files come from",
                "The most-named products, methods, organisations and more, by distinct files.",
                names + _scatter(sj.get("board") or []), cls="card stage", style=' style="--bar:var(--s5)"')


def contents_tab(c: dict, reading: dict | None = None, subjects: dict | None = None) -> str:
    """The Contents tab: what the knowledge base holds, by entity type and note type, with each row
    and column's genres as annotation tracks, and the model-written reading when there is one."""
    head = '<h1 class="top">Contents</h1>'
    rows, cols = c.get("rows") or [], c.get("cols") or []
    if not rows or not cols or not c.get("cells"):
        return (f'<section id="contents">{head}<p class="sub">Nothing to show yet: no note names an '
                'entity. The grid fills in once ingest and resolve have run.</p></section>')
    cells, totals = c["cells"], c["entity_totals"]
    share = [[cells[(r, e)]["entities"] / max(1, totals.get(e, 0)) if (r, e) in cells else 0.0 for e in cols]
             for r in rows]
    row_order, row_merges = _cluster(share)
    col_order, col_merges = _cluster([list(col) for col in zip(*share)])
    rows = [rows[i] for i in row_order]
    cols = [cols[j] for j in col_order]
    rl, cl = c.get("row_layers") or {}, c.get("col_layers") or {}
    layers = max([len(v) for v in list(rl.values()) + list(cl.values())] + [0]) if c.get("has_genres") else 0
    # A genre keeps its colour from report to report: the colours go to the store's genres by their
    # document count (ties by name), whatever the tracks show; genres past them share grey, "other".
    shown = {g for v in list(rl.values()) + list(cl.values()) for g, _ in v}
    docs = c.get("genre_documents") or {}
    ranked = sorted(set(docs) | shown, key=lambda g: (-docs.get(g, 0), g))
    colour = {g: _GENRE_COLOURS[i] for i, g in enumerate(ranked[:len(_GENRE_COLOURS) - 1])}
    other = _GENRE_COLOURS[-1]
    named = [g for g in ranked if g in shown and g in colour]
    freq = shown
    char = 6.4
    left = int(max(len(_plain(r)) for r in rows) * char) + 14
    bottom = int(max(len(_plain(e)) for e in cols) * char * 0.87) + 16
    gw, gh = len(cols) * _CELL, len(rows) * _CELL
    tw = layers * _TRACK + (6 if layers else 0)
    tree = 60
    w, h = left + gw + tw + tree + 10, tree + gh + tw + bottom
    top = tree
    out = [f'<svg id="heat" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
           'aria-label="entities each note type covers, by entity type, with their genres">']
    for i, nt in enumerate(rows):
        y = top + i * _CELL
        out.append(f'<text x="{left - 6}" y="{y + _CELL * 0.72:.0f}" text-anchor="end">{escape(_plain(nt))}</text>')
        for j, et in enumerate(cols):
            x = left + j * _CELL
            cell = cells.get((nt, et))
            if not cell:
                out.append(f'<rect class="c" x="{x}" y="{y}" width="{_CELL - 1}" height="{_CELL - 1}" fill="var(--grid)">'
                           f'<title>{escape(_plain(nt))} × {escape(_plain(et))}: no note</title></rect>')
                continue
            share = cell["entities"] / max(1, totals.get(et, 0))
            op = next(o for lim, o in _HEAT_BINS if share >= lim)
            tip = (f"{_plain(nt)} × {_plain(et)}: {n(cell['entities'])} of {n(totals.get(et, 0))} "
                   f"entities ({pct(cell['entities'], totals.get(et, 0))}) · {n(cell['notes'])} notes · "
                   f"{n(cell['documents'])} documents")
            if cell["genres"]:
                tip += f" · from {_top_genres(cell['genres'])}"
            out.append(f'<rect class="c" x="{x}" y="{y}" width="{_CELL - 1}" height="{_CELL - 1}" '
                       f'fill="var(--bar)" fill-opacity="{op}"><title>{escape(tip)}</title></rect>')
        for k, (g, sh) in enumerate(rl.get(nt, [])):
            x = left + gw + 6 + k * _TRACK
            out.append(f'<rect class="c" x="{x}" y="{y}" width="{_TRACK - 1}" height="{_CELL - 1}" '
                       f'fill="{colour.get(g, other)}"><title>{escape(_plain(nt))} notes: genre {k + 1}, '
                       f'{escape(_plain(g))} ({round(sh * 100)}%). All: '
                       f'{escape(_top_genres(c["row_genres"].get(nt, Counter()), None))}</title></rect>')
    for j, et in enumerate(cols):
        x = left + j * _CELL
        for k, (g, sh) in enumerate(cl.get(et, [])):
            y = top + gh + 6 + k * _TRACK
            out.append(f'<rect class="c" x="{x}" y="{y}" width="{_CELL - 1}" height="{_TRACK - 1}" '
                       f'fill="{colour.get(g, other)}"><title>notes naming {escape(_plain(et))}: genre {k + 1}, '
                       f'{escape(_plain(g))} ({round(sh * 100)}%). All: '
                       f'{escape(_top_genres(c["col_genres"].get(et, Counter()), None))}</title></rect>')
        lx, ly = x + _CELL * 0.62, top + gh + tw + 6
        out.append(f'<text transform="translate({lx:.0f},{ly:.0f}) rotate(60)">{escape(_plain(et))}</text>')
    # The trees: each row's and column's position after clustering, by its original index.
    rpos = {i: top + k * _CELL + _CELL / 2 for k, i in enumerate(row_order)}
    cpos = {j: left + k * _CELL + _CELL / 2 for k, j in enumerate(col_order)}
    out.append(_dendrogram(row_merges, rpos, horizontal=True, origin=left + gw + tw + 4, depth=tree - 8))
    out.append(_dendrogram(col_merges, cpos, horizontal=False, origin=top - 4, depth=tree - 8))
    out.append("</svg>")
    legend = " ".join(f'<span style="display:inline-block;width:12px;height:12px;background:var(--bar);'
                      f'opacity:{o};vertical-align:-2px"></span> {("≥ " + format(lim * 100, "g") + "%") if lim else "any"}'
                      for lim, o in reversed(_HEAT_BINS))
    glegend = ""
    if layers:
        items = [(g, colour[g]) for g in named] + ([("remaining genres", other)] if len(freq) > len(named) else [])
        glegend = ('<p class="sub">Genres (the tracks at the right and the bottom: every genre with '
                   f'{round(GENRE_LAYER_MIN_SHOWN * 100)}% or more of a row\'s or column\'s notes, largest first; '
                   'hover a track for all its genres): '
                   + " ".join(f'<span style="display:inline-block;width:12px;height:12px;background:{col};'
                              f'vertical-align:-2px"></span> {escape(_plain(g))}' for g, col in items) + "</p>")
    body = (f'<p class="sub">{legend} · grey: no note</p>{glegend}'
            f'<div class="zoom" data-for="heat" hidden><button type="button" data-z="out">−</button>'
            f'<button type="button" data-z="fit">fit</button><button type="button" data-z="in">+</button></div>'
            f'<div class="heatwrap">{"".join(out)}</div>')
    about = ("Rows: note types, the topic of a statement. Columns: entity types, the kind of thing a "
             "statement is about. Tracks: genres, the kind of document. "
             "Each cell: the share of an entity type's entities that at least one note of that type "
             "names; darker cells, more of it. Hover a cell for its counts and its genres. A note counts "
             "once for every entity type it names. Rows and columns are clustered by what they cover "
             "(hierarchical, average linkage, correlation of the log-scaled shares): the trees at the top "
             "and right join those that cover alike, shorter joins for closer ones.")
    body = (reading_box(reading) + f'<p><b>Note types ({n(len(rows))} rows) × entity types '
            f'({n(len(cols))} columns)</b>{hint(about)}</p>' + body)
    grid = card("c1", "What the knowledge base covers",
                "its topics, the things they are about, and the documents behind them",
                "Each row is a topic of the notes, each column a kind of thing they name.", body,
                cls="card stage", style=' style="--bar:var(--s1)"')
    pr = [[_plain(nt), _plain(et), f"{n(x['entities'])} of {n(totals.get(et, 0))}", n(x["notes"]),
           n(x["documents"]), _top_genres(x["genres"], 1) or "—"] for nt, et, x in c["top_pairs"]]
    lead = "The 20 pairs of a note type and an entity type whose notes name the most entities"
    if c["top_pairs"]:
        nt, et, x = c["top_pairs"][0]
        lead += (f": first, {_plain(nt)} notes name {n(x['entities'])} of {n(totals.get(et, 0))} "
                 f"{_plain(et)} entities")
    pairs = card("c2", "What it knows most about", "the topics with notes on the most things",
                 lead + ".",
                 table(["Note type", "Entity type", "Entities", "Notes", "Documents", "Top genre"], pr, {2, 3, 4}),
                 cls="card stage", style=' style="--bar:var(--s3)"')
    return f'<section id="contents">{head}{grid}{pairs}{subjects_card(subjects)}</section>'


def _first_sentence_render(text: str) -> str:
    t = " ".join(text.split())
    i = t.find(". ")
    return t if i < 0 else t[:i + 1]


#: The one script: the sidebar's "Collapse all" closes every open card (and every open prompt).
_SCRIPT = ('<script>(function(){var b=document.getElementById("collapse-all");if(b){b.hidden=false;'
           'b.addEventListener("click",function(){document.querySelectorAll("details[open]")'
           '.forEach(function(d){d.open=false;});});}'
           'document.querySelectorAll(".zoom").forEach(function(z){z.hidden=false;'
           'var s=document.getElementById(z.dataset.for),w=+s.getAttribute("width"),f=1;'
           'z.addEventListener("click",function(e){var a=e.target.dataset.z;if(!a)return;'
           'f=a=="fit"?Math.min(1,(s.parentNode.clientWidth-12)/w):Math.max(.25,Math.min(4,f*(a=="in"?1.25:.8)));'
           's.style.width=(w*f)+"px";s.style.height="auto";});});'
           'var t=document.createElement("div");t.className="htip";t.hidden=true;document.body.appendChild(t);'
           'document.querySelectorAll("#heat rect,#scatter circle,#board tr[data-tip]").forEach(function(r){var q=r.querySelector("title");'
           'if(q){r.dataset.tip=q.textContent;q.remove();}if(!r.dataset.tip)return;r.addEventListener("mousemove",function(e){t.textContent=r.dataset.tip;'
           't.hidden=false;t.style.left=(e.clientX+14)+"px";t.style.top=(e.clientY+14)+"px";});'
           'r.addEventListener("mouseleave",function(){t.hidden=true;});});'
           'var bd=document.getElementById("board");if(bd){var tb=bd.tBodies[0];'
           'bd.querySelectorAll("th").forEach(function(h,i){var up=false;h.addEventListener("click",function(){'
           'up=!up;Array.from(tb.rows).sort(function(a,b){var x=a.cells[i],y=b.cells[i],'
           'p=x.dataset.v!==undefined?x.dataset.v:x.textContent,q=y.dataset.v!==undefined?y.dataset.v:y.textContent,'
           'n=parseFloat(p),m=parseFloat(q),c=(!isNaN(n)&&!isNaN(m))?n-m:String(p).localeCompare(String(q));'
           'return up?c:-c;}).forEach(function(r){tb.appendChild(r);});});});'
           'var sel=document.getElementById("board-type"),bq=document.getElementById("board-q");'
           'function bf(){var v=sel?sel.value:"",q=bq?bq.value.trim().toLowerCase():"";'
           'Array.from(tb.rows).forEach(function(r){r.hidden=(!!v&&r.dataset.type!==v)||'
           '(!!q&&r.cells[0].textContent.toLowerCase().indexOf(q)<0);});}'
           'if(sel)sel.addEventListener("change",bf);if(bq)bq.addEventListener("input",bf);}'
           '})();</script>')


def render(d: dict, *, name: str, store_path: str) -> str:
    resolved = d["entities"]["linked"] > 0
    parts = [header(d, name, store_path), s1_documents(d["documents"]), s2_setup(d["setup"], d["entities"]["linked"] > 0),
             s3_notes(d["notes"]), s4_entities(d["entities"]), s5_duplicates(d["duplicates"]),
             s6_claims(d["claims"]), s7_pages(d["pages"]), s8_upkeep(d["upkeep"]),
             accounting(d["accounting"])]
    tabbar = ('<div class="brand">Powered by <b>Sage</b></div>'
              '<div class="tabbar"><a class="kb" href="#top">Build</a>'
              '<a class="pf" href="#profile">Profile</a>'
              + ('<a class="ct" href="#contents">Contents</a></div>' if resolved else
                 '<a class="ct off" href="#contents" title="Fills in once resolve has run">'
                 '<span class="no">○</span> Contents</a></div>'))
    parts = [tabbar, f'<div class="kbview">{"".join(parts)}</div>',
             profile_tab(d.get("profile_view") or {}, built=d["notes"]["notes"] > 0,
                         resolved=d["entities"]["linked"] > 0),
             contents_tab(d.get("contents") or {}, d.get("reading"), d.get("subjects"))]
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta name="generator" content="Sage (sagekg report)">'
            f'<title>Knowledge base report: {escape(name)}</title><style>{_CSS}</style></head>'
            f'<body>{sidebar(d, name)}<main>{"".join(parts)}</main>{_SCRIPT}</body></html>')
