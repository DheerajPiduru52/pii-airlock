"""Build the static scoreboard page from results/results.json.

    uv run airlock-scoreboard        # writes docs/index.html and refreshes the README tables

The page is one self-contained HTML file: no scripts, no network requests, no build step. It
opens straight from disk and is what GitHub Pages serves from the docs folder. Every number
on it is read from results.json; nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

RESULTS_PATH = Path("results/results.json")
OUT_PATH = Path("docs/index.html")
ARM_LABELS = {
    "rules": "Rules only",
    "model": "Model only",
    "rules+model": "Rules + model",
    "presidio": "Presidio baseline",
}
VIEWS = (("test_all", "All test"), ("test_unseen_templates", "Unseen templates"))
MAIN_ARM = "rules+model"


def _half_up(value: float, digits: int) -> str:
    """Round the way people expect (2.25 -> 2.3), not the way binary floats do."""
    step = Decimal(1).scaleb(-digits)
    return str(Decimal(str(value)).quantize(step, rounding=ROUND_HALF_UP))


def pct(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "n/a"
    # Multiply as a decimal: 0.6375 * 100 as a float is 63.7499..., which would round down.
    step = Decimal(1).scaleb(-digits)
    return f"{(Decimal(str(x)) * 100).quantize(step, rounding=ROUND_HALF_UP)}%"


def pct_of(part: int, whole: int, digits: int = 1) -> str:
    """A percentage straight from two counts, so 3 of 17 is 17.6%, not a re-rounded 17.7%."""
    if not whole:
        return "n/a"
    step = Decimal(1).scaleb(-digits)
    return f"{(Decimal(part) * 100 / Decimal(whole)).quantize(step, rounding=ROUND_HALF_UP)}%"


def num(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def seconds(ms: float | None) -> str:
    """Latency: milliseconds below a tenth of a second, seconds above."""
    if ms is None:
        return "n/a"
    return f"{_half_up(ms, 1)} ms" if ms < 100 else f"{_half_up(ms / 1000, 2)} s"


_ACRONYMS = {"SSN": "SSN", "DOB": "Date of birth", "ID": "ID"}


def type_label(name: str) -> str:
    """SSN, Date of birth, Claim ID, Credit card ..."""
    if name in _ACRONYMS:
        return _ACRONYMS[name]
    words = name.split("_")
    shown = [_ACRONYMS.get(w, w.capitalize() if i == 0 else w.lower()) for i, w in enumerate(words)]
    return " ".join(shown)


def esc(value: Any) -> str:
    return html.escape(str(value))


FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
FONTS = (
    # (family, file, weight range)
    ("Newsreader", "newsreader-latin-var.woff2", "400 700"),
    ("IBM Plex Sans", "ibm-plex-sans-latin-var.woff2", "400 600"),
    ("IBM Plex Mono", "ibm-plex-mono-latin-400.woff2", "400"),
)


def _font_faces() -> str:
    """The three typefaces, embedded so the page stays one file with no network requests.

    All are under the SIL Open Font License (see assets/fonts/LICENSES.md). If a file is
    missing the page falls back to fonts already on the reader's machine.
    """
    faces = []
    for family, name, weight in FONTS:
        path = FONT_DIR / name
        if not path.exists():
            continue
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        faces.append(
            f"@font-face{{font-family:'{family}';font-style:normal;font-weight:{weight};"
            f"font-display:swap;src:url(data:font/woff2;base64,{data}) format('woff2')}}"
        )
    return "".join(faces)


def _table(head: list[str], rows: list[list[str]], first_left: int = 1, caption: str = "") -> str:
    def cell(tag: str, i: int, value: str) -> str:
        cls = "" if i < first_left else ' class="n"'
        scope = ' scope="col"' if tag == "th" else ""
        return f"<{tag}{cls}{scope}>{value}</{tag}>"

    cap = f"<caption>{esc(caption)}</caption>" if caption else ""
    thead = "<tr>" + "".join(cell("th", i, esc(h)) for i, h in enumerate(head)) + "</tr>"
    body = "".join(
        "<tr>" + "".join(cell("td", i, v) for i, v in enumerate(row)) + "</tr>" for row in rows
    )
    return (
        f'<div class="scroll" tabindex="0" role="region" aria-label="{esc(caption or "Table")}">'
        f"<table>{cap}<thead>{thead}</thead><tbody>{body}</tbody></table></div>"
    )


def _bar(token: str) -> str:
    """A redaction bar: a value the cloud never sees, shown as the token that replaces it."""
    return f'<span class="rb">{esc(token)}</span>'


def _exhibit(share: dict[str, Any]) -> str:
    """One message per route, as typed and as the cloud receives it.

    These three messages and their outcomes are taken from the project's live demo
    (`airlock-demo live`). They illustrate the routes; they are not evaluation data.
    """

    def hl(text: str) -> str:
        return f"<mark>{esc(text)}</mark>"

    rows = [
        (
            "SAFE",
            "Nothing sensitive",
            "Sent as written.",
            "Explain subrogation to a new adjuster in plain language.",
            "Explain subrogation to a new adjuster in plain language.",
        ),
        (
            "MASK",
            "Values found",
            "Swapped for tokens before sending, put back in the reply.",
            f"{hl('Grace Young')} of {hl('Harbor Freight')} needs her check reissued. "
            f"SSN {hl('536-90-4399')}.",
            f"{_bar('<PERSON_56bcdd>')} of {_bar('<EMPLOYER_206660>')} needs her check "
            f"reissued. SSN {_bar('<SSN_db2816>')}.",
        ),
        (
            "LOCAL_ONLY",
            "Too sensitive to send",
            "A medical condition. The local model answers; nothing leaves the machine.",
            f"{hl('Nadia Ferro')} from {hl('Quarry Lane Dental')} says her "
            f"{hl('migraines')} got worse after the crash.",
            '<span class="rb rb-full">not sent</span>',
        ),
    ]
    out = [
        '<div class="exhibit" role="table" aria-label="What happens to a message">',
        '<div class="ex-head" role="row"><span role="columnheader">Route</span>'
        '<span role="columnheader">As staff typed it</span>'
        '<span role="columnheader">What the cloud receives</span></div>',
    ]
    for route, title, note, typed, sent in rows:
        out.append(
            '<div class="ex-row" role="row">'
            f'<div class="ex-route" role="cell"><b>{esc(title)}</b>'
            f'<span class="route-name">{esc(route)}</span>'
            f'<span class="ex-share">{pct(share[route])} of test messages</span>'
            f"<span>{esc(note)}</span></div>"
            f'<p class="ex-typed" role="cell">{typed}</p>'
            f'<p class="ex-sent" role="cell">{sent}</p>'
            "</div>"
        )
    out.append("</div>")
    return "".join(out)


def _findings(arm: dict[str, Any], data: dict[str, Any]) -> str:
    a, u = arm["test_all"], arm["test_unseen_templates"]

    def row(label: str, get, meaning: str) -> list[str]:  # type: ignore[no-untyped-def]
        return [f"<b>{esc(label)}</b>", get(a), get(u), esc(meaning)]

    rows = [
        row(
            "Leak rate",
            lambda s: (
                f"<b>{pct(s['leak']['leak_rate'])}</b> "
                f"<small>{s['leak']['messages_leaking']} of {s['messages']}</small>"
            ),
            "Messages where a whole true value reached the cloud.",
        ),
        row(
            "Leak rate, including partial",
            lambda s: f"<b>{pct(s['leak']['leak_rate_incl_partial'])}</b>",
            "Also counts a value that was only partly masked.",
        ),
        row(
            "Route accuracy",
            lambda s: f"<b>{pct(s['route']['accuracy'])}</b>",
            "Sent, masked or kept local, as it should have been.",
        ),
        row(
            "Round-trip fidelity",
            lambda s: (
                f"<b>{pct(s['round_trip']['fidelity'])}</b> "
                f"<small>{s['round_trip']['restored_exactly']} of "
                f"{s['round_trip']['masked_replies']}</small>"
            ),
            "Masked replies restored exactly, against a mock cloud.",
        ),
        row(
            "Added latency, median",
            lambda s: f"<b>{seconds(s['local_stage_latency_ms']['p50'])}</b>",
            "Everything except the cloud call. Almost all of it is the local model.",
        ),
        row(
            "Added latency, 95th percentile",
            lambda s: f"<b>{seconds(s['local_stage_latency_ms']['p95'])}</b>",
            "Long messages take longest.",
        ),
    ]
    head = [
        "Measure",
        f"All {data['test_messages']} test messages",
        f"{data['test_unseen_template_messages']} from unseen templates",
        "What it means",
    ]
    return _table(head, rows, caption="The real gateway on the held-out test split")


def _stack(s: dict[str, Any]) -> str:
    """One bar for a set of messages: leaked, blocked by the guard, and the rest."""
    n = s["messages"]
    leaked = s["leak"]["messages_leaking_incl_partial"]
    blocked = s["egress_blocked"]
    held = n - leaked - blocked
    parts = []
    for cls, count in (("leak", leaked), ("blocked", blocked), ("held", held)):
        if count:
            parts.append(f'<span class="seg {cls}" style="flex:{count} 0 0"></span>')
    text = f"{leaked} leaked, {blocked} blocked, {held} of {n} with nothing let through"
    return (
        f'<div class="stack" role="img" aria-label="{esc(text)}">{"".join(parts)}</div>'
        f'<div class="stack-n"><b class="{"bad" if leaked else ""}">{leaked}</b> leaked'
        f"{f' · {blocked} blocked' if blocked else ''}</div>"
    )


def _chart(arms: dict[str, Any], data: dict[str, Any]) -> str:
    rows = []
    for name, arm in arms.items():
        label = ARM_LABELS.get(name, name)
        cls = "arm main" if name == MAIN_ARM else "arm"
        rows.append(
            f'<div class="{cls}"><div class="arm-name">{esc(label)}</div>'
            f'<div class="arm-set">all {data["test_messages"]}</div>{_stack(arm["test_all"])}'
            f'<div class="arm-set">unseen {data["test_unseen_template_messages"]}</div>'
            f"{_stack(arm['test_unseen_templates'])}</div>"
        )
    legend = (
        '<ul class="legend">'
        '<li><span class="key held"></span>nothing let through</li>'
        '<li><span class="key leak"></span>a value reached the cloud, whole or in part</li>'
        '<li><span class="key blocked"></span>blocked by the egress guard: nothing sent, '
        "but nothing answered</li></ul>"
    )
    return f'<div class="chart">{"".join(rows)}</div>{legend}'


def _ablation(arms: dict[str, Any]) -> str:
    head = [
        "Arm", "Set", "Leak", "Incl. partial", "Guard off", "Span F1", "Values masked",
        "Route accuracy", "Fidelity", "Blocked", "Median", "p95",
    ]  # fmt: skip
    rows = []
    for name, arm in arms.items():
        for key, label in VIEWS:
            s = arm[key]
            title = esc(ARM_LABELS.get(name, name))
            rows.append(
                [
                    f"<b>{title}</b>" if name == MAIN_ARM else title,
                    esc(label),
                    pct(s["leak"]["leak_rate"]),
                    pct(s["leak"]["leak_rate_incl_partial"]),
                    pct(s["leak_without_egress_guard"]["leak_rate"]),
                    num(s["spans"]["micro"]["f1"]),
                    pct(s["spans"]["micro"]["coverage"]),
                    pct(s["route"]["accuracy"]),
                    pct(s["round_trip"]["fidelity"]),
                    esc(s["egress_blocked"]),
                    seconds(s["local_stage_latency_ms"]["p50"]),
                    seconds(s["local_stage_latency_ms"]["p95"]),
                ]
            )
    return _table(head, rows, first_left=2, caption="Every arm, every measure")


def _by_type(arm: dict[str, Any]) -> str:
    head = [
        "Type of value", "Messages", "Leaked, all test", "Leaked, unseen templates",
        "Strict F1, all", "Strict F1, unseen", "Masked, all", "Masked, unseen",
    ]  # fmt: skip
    a, u = arm["test_all"], arm["test_unseen_templates"]
    rows = []
    for etype, row in a["leak"]["by_type"].items():
        other = u["leak"]["by_type"].get(etype, {})
        sa = a["spans"]["by_type"].get(etype, {})
        su = u["spans"]["by_type"].get(etype, {})

        def leaked(r: dict[str, Any]) -> str:
            n = r.get("messages_leaking_incl_partial", 0)
            cls = ' class="bad"' if n else ""
            return f"<b{cls}>{n}</b> <small>of {r.get('messages_with_type', 0)}</small>"

        rows.append(
            [
                esc(type_label(etype)),
                f"{row['messages_with_type']}",
                leaked(row),
                leaked(other),
                num(sa.get("f1")),
                num(su.get("f1")),
                pct(sa.get("coverage")),
                pct(su.get("coverage")),
            ]
        )
    return _table(head, rows, caption="The real gateway, by type of value")


def _misses(misses_text: str) -> str:
    """One mark per miss, grouped by cause, read from results/misses.md."""
    groups: list[tuple[str, list[str]]] = []
    for line in misses_text.splitlines():
        if line.startswith("## ") and line.rstrip().endswith(")"):
            groups.append((line[3:].rsplit(" (", 1)[0], []))
        elif line.startswith("- **") and groups:
            groups[-1][1].append(line.split("(", 1)[1].split(",", 1)[0])
    if not groups:
        return ""
    rows = []
    for cause, kinds in groups:
        marks = "".join(
            f'<span class="unit {"leak" if "leak" in k else "blocked"}"></span>' for k in kinds
        )
        leaks = sum(1 for k in kinds if "leak" in k)
        what = f"{leaks} leaked" if leaks else f"{len(kinds)} routed wrongly, nothing leaked"
        rows.append(
            f'<li><span class="units" role="img" aria-label="{len(kinds)} messages">{marks}'
            f"</span><span><b>{esc(cause)}</b><small>{esc(what)}</small></span></li>"
        )
    return f'<ul class="causes">{"".join(rows)}</ul>'


def _holdout(arms: dict[str, Any]) -> str:
    names = list(arms)
    first = arms[names[0]]["format_holdout"]
    head = ["Category", "Cases", *[ARM_LABELS.get(n, n) for n in names]]

    def cell(row: dict[str, Any], bold: bool = False) -> str:
        # The tint deepens with the miss rate, so the weak spots show without reading numbers.
        tint = round(min(row["missed"] / row["cases"], 1.0) * 55) if row["cases"] else 0
        shown = pct_of(row["missed"], row["cases"])
        text = f"<b>{shown}</b>" if bold else shown
        return f'<span class="heat" style="--t:{tint}%">{text}</span>'

    rows = []
    for c in first["by_category"]:
        rows.append(
            [
                esc(type_label(c)),
                esc(first["by_category"][c]["cases"]),
                *[cell(arms[n]["format_holdout"]["by_category"][c]) for n in names],
            ]
        )
    rows.append(
        [
            "<b>All</b>",
            f"<b>{first['cases']}</b>",
            *[cell(arms[n]["format_holdout"], bold=True) for n in names],
        ]
    )
    return _table(head, rows, caption="Format holdout: share of cases missed")


def _dev(arms: dict[str, Any]) -> str:
    head = ["Arm", "Leak", "Incl. partial", "Span F1", "Values masked", "Route accuracy"]
    rows = []
    for name, arm in arms.items():
        s = arm["dev_tuning_split"]
        rows.append(
            [
                esc(ARM_LABELS.get(name, name)),
                pct(s["leak"]["leak_rate"]),
                pct(s["leak"]["leak_rate_incl_partial"]),
                num(s["spans"]["micro"]["f1"]),
                pct(s["spans"]["micro"]["coverage"]),
                pct(s["route"]["accuracy"]),
            ]
        )
    return _table(head, rows, caption="Tuning split, for comparison only")


CSS = """
:root{color-scheme:light;--paper:#f6f3ec;--paper-2:#ece7da;--ink:#16140f;--ink-2:#57524a;
--rule:#cdc5b3;--bar:#121110;--leak:#b92d1a;--mark:#f3dc86;
--serif:'Newsreader','Iowan Old Style','Palatino Linotype',Georgia,serif;
--sans:'IBM Plex Sans','Segoe UI',system-ui,-apple-system,sans-serif;
--mono:'IBM Plex Mono',ui-monospace,Consolas,Menlo,monospace}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scrollbar-color:var(--ink-2) var(--paper-2)}
body{margin:0;background:var(--paper);color:var(--ink);font:400 1.0625rem/1.6 var(--serif);
font-optical-sizing:auto;-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
::selection{background:var(--bar);color:var(--paper)}
a{color:inherit;text-decoration-thickness:1px;text-underline-offset:.2em}
a:hover{text-decoration-thickness:2px}
:focus-visible{outline:2px solid var(--ink);outline-offset:3px;border-radius:1px}
.skip{position:absolute;left:-999px;top:0;background:var(--bar);color:var(--paper);
padding:8px 14px;font:600 .875rem var(--sans)}
.skip:focus{left:12px;top:12px;z-index:5}
.mast{display:flex;justify-content:space-between;align-items:baseline;gap:16px;flex-wrap:wrap;
padding:18px clamp(20px,5vw,56px);border-bottom:1px solid var(--ink);
font:400 .8125rem/1.3 var(--sans)}
.brand{display:flex;align-items:center;gap:10px;font:600 1.0625rem/1 var(--serif);
letter-spacing:-.01em;text-decoration:none}
.brand i{display:block;width:34px;height:13px;background:var(--bar)}
.mast-meta{color:var(--ink-2)}
.page{display:grid;grid-template-columns:minmax(0,1fr);gap:0 56px;max-width:1240px;
margin:0 auto;padding:0 clamp(20px,5vw,56px) 96px}
nav.toc{font:400 .875rem/1.35 var(--sans);padding:22px 0 0}
nav.toc ol{list-style:none;margin:0;padding:0;display:flex;flex-wrap:wrap;gap:6px 20px}
nav.toc a{text-decoration:none;color:var(--ink-2)}
nav.toc a:hover{color:var(--ink);text-decoration:underline}
@media (min-width:1080px){.page{grid-template-columns:168px minmax(0,1fr)}
nav.toc{position:sticky;top:0;align-self:start;padding-top:64px;max-height:100vh;overflow:auto}
nav.toc ol{display:block}nav.toc li{padding:5px 0;border-top:1px solid var(--rule)}
nav.toc li:last-child{border-bottom:1px solid var(--rule)}}
main{min-width:0}
h1{font:500 clamp(2.1rem,4.4vw,3.5rem)/1.06 var(--serif);letter-spacing:-.022em;
margin:56px 0 0;max-width:21ch;text-wrap:balance}
h1 .bad{color:var(--leak)}
.lede{font-size:1.25rem;line-height:1.5;max-width:60ch;margin:22px 0 0;text-wrap:pretty}
.caveat{max-width:66ch;margin:22px 0 0;padding:12px 16px;border:1px solid var(--ink);
font:400 .9375rem/1.5 var(--sans)}
h2{font:600 1.6rem/1.2 var(--serif);letter-spacing:-.012em;margin:84px 0 0;max-width:28ch;
text-wrap:balance;scroll-margin-top:24px}
h2+p{margin-top:12px}
p{margin:14px 0 0;max-width:68ch;text-wrap:pretty}
p.note{font:400 .9375rem/1.55 var(--sans);color:var(--ink-2);max-width:74ch}
small{font:400 .8125rem var(--sans);color:var(--ink-2)}
b{font-weight:600}
.bad{color:var(--leak)}
mark{background:linear-gradient(transparent 58%,var(--mark) 58%);color:inherit;padding:0 1px}
.rb{display:inline-block;background:var(--bar);color:var(--paper);
font:400 .76em/1.35 var(--mono);padding:.18em .5em;white-space:nowrap;vertical-align:.06em;
animation:redact .95s cubic-bezier(.16,1,.3,1) both}
.rb-full{display:block;text-align:center;letter-spacing:.14em;text-transform:uppercase;
padding:.55em .5em}
.ex-row:nth-child(3) .rb:nth-of-type(2){animation-delay:.14s}
.ex-row:nth-child(3) .rb:nth-of-type(3){animation-delay:.28s}
.ex-row:nth-child(4) .rb{animation-delay:.5s}
@keyframes redact{from{clip-path:inset(0 100% 0 0)}to{clip-path:inset(0 0 0 0)}}
@media (prefers-reduced-motion:reduce){.rb{animation:none}html{scroll-behavior:auto}}
.exhibit{margin:40px 0 0;border-top:2px solid var(--ink);border-bottom:1px solid var(--ink)}
.ex-head,.ex-row{display:grid;grid-template-columns:minmax(150px,.72fr) 1fr 1fr;gap:0 28px}
.ex-head{font:600 .75rem/1.2 var(--sans);letter-spacing:.06em;text-transform:uppercase;
color:var(--ink-2);padding:10px 0;border-bottom:1px solid var(--rule)}
.ex-row{padding:20px 0;border-bottom:1px solid var(--rule);align-items:start}
.ex-row:last-child{border-bottom:0}
.ex-row p{margin:0;max-width:none;font-size:1.0625rem;line-height:1.75}
.ex-route{display:grid;gap:3px;font:400 .8125rem/1.45 var(--sans);color:var(--ink-2)}
.ex-route b{font:600 1.0625rem/1.25 var(--serif);color:var(--ink)}
.route-name{font:400 .75rem var(--mono);color:var(--ink)}
.ex-share{color:var(--ink)}
@media (max-width:760px){.ex-head{display:none}.ex-row{grid-template-columns:1fr;gap:10px 0}
.ex-typed::before,.ex-sent::before{display:block;font:600 .6875rem/1.6 var(--sans);
letter-spacing:.06em;text-transform:uppercase;color:var(--ink-2)}
.ex-typed::before{content:"As staff typed it"}
.ex-sent::before{content:"What the cloud receives"}}
figcaption,.cap{font:400 .8125rem/1.5 var(--sans);color:var(--ink-2);margin-top:10px;
max-width:74ch}
.scroll{overflow-x:auto;margin:22px 0 0;border-top:2px solid var(--ink);
border-bottom:1px solid var(--ink);scrollbar-width:thin;
scrollbar-color:var(--ink-2) var(--paper-2)}
table{border-collapse:collapse;width:100%;font:400 .875rem/1.4 var(--sans);
font-variant-numeric:tabular-nums lining-nums}
caption{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
th,td{padding:9px 14px 9px 0;text-align:left;vertical-align:baseline;white-space:nowrap;
border-bottom:1px solid var(--rule)}
th{font-weight:600;font-size:.75rem;letter-spacing:.04em;text-transform:uppercase;
color:var(--ink-2);vertical-align:bottom;white-space:normal}
tbody tr:last-child td{border-bottom:0}
tbody tr:hover td{background:var(--paper-2)}
th:last-child,td:last-child{padding-right:0}
.n{text-align:right}
td b{font-weight:600}
.findings td:nth-child(2) b,.findings td:nth-child(3) b{font:600 1.375rem/1 var(--serif)}
.findings td:last-child{white-space:normal;min-width:22ch;color:var(--ink-2)}
.findings td small{margin-left:4px}
.findings th:last-child,.findings td:last-child{text-align:left;padding-left:26px}
.heat{display:block;margin:-9px -14px -9px 0;padding:9px 14px 9px 0;
background:color-mix(in srgb,var(--leak) var(--t),transparent)}
td:last-child .heat{margin-right:0;padding-right:10px}
.chart{margin:28px 0 0;border-top:2px solid var(--ink)}
.arm{display:grid;grid-template-columns:150px 78px minmax(0,1fr) 150px;gap:6px 14px;
align-items:center;padding:14px 0;border-bottom:1px solid var(--rule);
font:400 .8125rem/1.3 var(--sans)}
.arm-name{grid-row:span 2;font:500 1.0625rem/1.2 var(--serif);align-self:start;padding-top:1px}
.arm.main .arm-name{font-weight:700}
.arm-set{color:var(--ink-2)}
.stack{display:flex;height:22px;background:var(--paper-2)}
.arm.main .stack{height:30px}
.seg.held,.key.held,.unit.held{background:var(--bar)}
.seg.leak,.key.leak,.unit.leak{background:var(--leak)}
.seg.blocked,.key.blocked,.unit.blocked{
background:repeating-linear-gradient(135deg,var(--ink-2) 0 1.5px,
var(--paper-2) 1.5px 5px);box-shadow:inset 0 0 0 1px var(--ink-2)}
.seg+.seg{margin-left:2px}
.stack-n{color:var(--ink-2);font-variant-numeric:tabular-nums}
.stack-n b{color:var(--ink)}.stack-n b.bad{color:var(--leak)}
@media (max-width:760px){.arm{grid-template-columns:70px minmax(0,1fr)}
.arm-name{grid-column:1/-1;grid-row:auto}.stack-n{grid-column:2}}
.legend{list-style:none;margin:14px 0 0;padding:0;display:flex;flex-wrap:wrap;gap:8px 26px;
font:400 .8125rem/1.4 var(--sans);color:var(--ink-2)}
.legend li{display:flex;align-items:center;gap:8px}
.key{display:inline-block;width:22px;height:12px;flex:none}
.causes{list-style:none;margin:26px 0 0;padding:0;border-top:2px solid var(--ink);max-width:760px}
.causes li{display:grid;grid-template-columns:132px 1fr;gap:18px;align-items:center;
padding:12px 0;border-bottom:1px solid var(--rule)}
.causes b{display:block;font:500 1.0625rem/1.3 var(--serif)}
.units{display:flex;flex-wrap:wrap;gap:4px}
.unit{width:16px;height:16px;display:block}
ul.plain{padding-left:1.1em;margin:14px 0 0;max-width:72ch}
ul.plain li{margin:7px 0;font:400 .9375rem/1.55 var(--sans);color:var(--ink-2)}
dl{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:7px 22px;margin:22px 0 0;
padding:16px 0;border-top:2px solid var(--ink);border-bottom:1px solid var(--ink);
font:400 .875rem/1.45 var(--sans)}
dt{color:var(--ink-2)}
dd{margin:0;overflow-wrap:anywhere;font:400 .8125rem/1.55 var(--mono)}
footer{margin:72px 0 0;padding-top:16px;border-top:1px solid var(--ink);
font:400 .8125rem/1.5 var(--sans);color:var(--ink-2)}
@media print{nav.toc,.skip{display:none}.rb{animation:none}body{background:#fff}}
"""


def _opening(arm: dict[str, Any]) -> tuple[str, str]:
    """The page title and first paragraph, written from the numbers."""
    a = arm["test_all"]
    leak = a["leak"]
    n = leak["messages_leaking_incl_partial"]
    worst = sum(
        leak["by_type"].get(t, {}).get("messages_leaking_incl_partial", 0)
        for t in ("SSN", "CREDIT_CARD")
    )
    types = [
        type_label(t).lower() if t not in ("SSN",) else type_label(t)
        for t, row in leak["by_type"].items()
        if row["messages_leaking_incl_partial"]
    ]
    if n == 0:
        title = f"No sensitive value got out in {a['messages']} test messages."
    else:
        tail = (
            " None was an SSN or a card number."
            if worst == 0
            else f" {worst} involved an SSN or a card number."
        )
        title = (
            f'<span class="bad">{n}</span> of {a["messages"]} test messages let a sensitive '
            f"value through.{tail}"
        )
    what = ""
    if types:
        joined = ", ".join(types[:-1]) + (" and " if len(types) > 1 else "") + types[-1]
        what = f" What got out: {joined} values."
    lede = (
        "PII Airlock is a gateway that runs on your own machine, between staff and a cloud "
        "LLM. It finds sensitive values in each message, swaps them for tokens before the "
        "message leaves, or keeps the whole request on the machine when it is too sensitive "
        f"to send, and puts the real values back into the reply.{what}"
    )
    return title, lede


def build(results: dict[str, Any], misses_text: str = "") -> str:
    arms = results["arms"]
    main_name = MAIN_ARM if MAIN_ARM in arms else next(iter(arms))
    main = arms[main_name]
    main_label = ARM_LABELS.get(main_name, main_name)
    data = results["dataset"]
    a = main["test_all"]
    title, lede = _opening(main)
    partial = (
        '<p class="caveat"><b>Partial run.</b> These numbers come from a limited run and are '
        "not the project's results.</p>"
        if results.get("partial_run")
        else ""
    )
    dirty = " (with uncommitted changes)" if results.get("git_dirty") else ""
    settings = ", ".join(f"{k}={v}" for k, v in main["settings"].items())
    provenance = [
        ("Generated", results["generated_at"]),
        ("Seed", results["seed"]),
        ("Local model", results["model_tag"]),
        ("Detector settings", settings),
        ("Git commit", f"{results['git_commit']}{dirty}"),
        ("Code and policy hash", results["source_sha256"]),
        ("Test split hash", data["test_sha256"]),
        ("Format holdout hash", data["format_holdout_sha256"]),
        ("Dates policy", results["policy"]["dates"]),
        ("Kept local", ", ".join(results["policy"]["local_only"])),
    ]
    dl = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in provenance)
    notes = "".join(f"<li>{esc(n)}</li>" for n in results["notes"])
    misses = _misses(misses_text) if main_name == MAIN_ARM else ""
    misses_section = (
        f"""<h2 id="misses">What got through, and why</h2>
<p>Every miss of the real gateway on the test split, one mark per message, grouped by the
most likely cause. Red is a leak. Hatched is a request that was kept local although masking
would have been enough: nothing leaked, but the cloud model was not used.</p>
{misses}
<p class="cap">Causes are inferred from how each message was built, not read from the
model. These are test messages: they explain the result and are not there to be fixed one
by one.</p>"""
        if misses
        else ""
    )
    toc_items = [
        ("how", "What it does"),
        ("result", "The result"),
        ("arms", "Against the alternatives"),
        ("types", "By type of value"),
        *([("misses", "What got through")] if misses else []),
        ("holdout", "Format holdout"),
        ("method", "How to read this"),
        ("provenance", "Provenance"),
    ]
    toc = "".join(f'<li><a href="#{i}">{esc(t)}</a></li>' for i, t in toc_items)
    date = str(results["generated_at"])[:10]
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PII Airlock: evaluation report</title>
<meta name="description" content="Measured results for PII Airlock, an on-prem
gateway that masks sensitive values before a message reaches a cloud LLM.">
<style>{_font_faces()}{CSS}</style>
</head>
<body>
<a class="skip" href="#main">Skip to the report</a>
<header class="mast">
<a class="brand" href="#main"><i aria-hidden="true"></i>PII Airlock</a>
<span class="mast-meta">Evaluation report · run of {esc(date)} · synthetic data</span>
</header>
<div class="page">
<nav class="toc" aria-label="Contents"><ol>{toc}</ol></nav>
<main id="main">
<h1>{title}</h1>
<p class="lede">{esc(lede)}</p>
<p class="caveat"><b>A demo on synthetic data.</b> {data["test_messages"]} generated
insurance-claims messages, held out from tuning. This is not a certified compliance product,
and these numbers say nothing certain about real data.</p>
{partial}

<h2 id="how">Three things can happen to a message</h2>
<p>The gateway reads each message with two detectors: rules for values with a shape, such
as card numbers, and a small local model for values that need reading, such as names. What
they find decides the route.</p>
{_exhibit(a["route"]["share"])}
<p class="cap">Illustration. The three messages and their outcomes are from the project's
live demo; token IDs are random. A last check, the egress guard, re-runs the rules on the
exact bytes about to be sent and blocks the call if anything is left. Every decision goes to
a tamper-evident log.</p>

<h2 id="result">The result on {data["test_messages"]} messages it had never seen</h2>
<p>The second column is the harder test: messages built only from templates the tuning
split never used.</p>
<div class="findings">{_findings(main, data)}</div>

<h2 id="arms">Against the alternatives</h2>
<p>The same gateway with different detectors. Each bar is a set of test messages. Rules
alone cannot see names, so they leak in most messages. Microsoft Presidio, an outside
baseline run with its defaults, is saved from many leaks only because the guard blocks the
request.</p>
{_chart(arms, data)}
{_ablation(arms)}
<p class="cap">Guard off repeats the run without the egress guard, to show what the detectors
alone let through; the guard is never off in the real gateway. Values masked is the share of
true values fully covered by a mask, whatever type they were given. Latency is everything
except the cloud call. The model-only arm reuses the model answers of the {esc(main_label.lower())}
run, so its latency is not measured.</p>

<h2 id="types">By type of value</h2>
<p>Leaks are counted per message containing the type. Strict F1 needs the start, the end and
the type to match exactly; masked says whether the value was covered at all.</p>
{_by_type(main)}

{misses_section}

<h2 id="holdout">A harder test of the rules: the format holdout</h2>
<p>The test split uses the value formats of the generator the rules were written beside, so
it flatters them. This is a separate file of {main["format_holdout"]["cases"]} format
variants, written by a reviewer who had not seen the rules. Nobody tunes against it. A case
is missed unless the whole value is masked. Deeper red means more misses.</p>
{_holdout(arms)}
<p class="cap">The rules-only arm masks every date, which is what the gateway does with no
model. The {esc(main_label.lower())} arm uses the date heuristic and leaves other dates to
the model, so the two are not like for like on dates of birth.</p>

<h2 id="method">How to read this</h2>
<ul class="plain">{notes}</ul>
<p class="note">The {data["dev_messages"]} dev messages were used to tune the prompt and the
policy, so the numbers below are optimistic. They are here for comparison only.</p>
{_dev(arms)}

<h2 id="provenance">Provenance</h2>
<p class="note">Every number on this page is read from one results file produced by a real
run. Nothing is typed in by hand.</p>
<dl>{dl}</dl>
<footer>PII Airlock. A demo on synthetic data, not a certified compliance product. Set in
Newsreader and IBM Plex, both under the SIL Open Font License.</footer>
</main>
</div>
</body>
</html>
"""


# -- README blocks ---------------------------------------------------------------------------
# The README holds no hand-typed numbers. Each block between <!-- BEGIN:name --> and
# <!-- END:name --> is generated here from a results file, and a test fails if they differ.

README_PATH = Path("README.md")
TUNING_PATH = Path("results/tuning_dev.json")
MISSES_PATH = Path("results/misses.md")
MISSES_FILE_CAP = 20  # evaluate.MISSES_LIMIT


def _md_table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _both(arm: dict[str, Any], get) -> str:  # type: ignore[no-untyped-def]
    return f"{get(arm['test_all'])} / {get(arm['test_unseen_templates'])}"


def dataset_block(manifest: dict[str, Any]) -> str:
    dev, test, unseen = (
        manifest["dev"],
        manifest["test"],
        manifest["test_unseen_template_subset"],
    )
    t, tag = manifest["templates"], "dob_recent_no_birth_word"
    rows = [
        ["Messages", str(dev["messages"]), str(test["messages"]), str(unseen["messages"])],
        ["With no sensitive value", str(dev["no_pii"]), str(test["no_pii"]), str(unseen["no_pii"])],
        [
            "With a recent date of birth and no birth word",
            str(dev["tags"].get(tag, 0)),
            str(test["tags"].get(tag, 0)),
            str(unseen["tags"].get(tag, 0)),
        ],
    ]
    for route in ("SAFE", "MASK", "LOCAL_ONLY"):
        rows.append(
            [
                f"Expected route {route}",
                str(dev["expected_routes"].get(route, 0)),
                str(test["expected_routes"].get(route, 0)),
                str(unseen["expected_routes"].get(route, 0)),
            ]
        )
    table = _md_table(["", "Dev", "Test", "Test, unseen templates"], rows)
    return (
        f"{table}\n\n"
        f"Seed `{manifest['seed']}`. Templates held out for test only: "
        f"{len(t['pii_held_out'])} of {t['pii_total']} with sensitive values, "
        f"{len(t['safe_held_out'])} of {t['safe_total']} without, and "
        f"{len(t['recent_dob_held_out'])} of {t['recent_dob_total']} recent-date-of-birth "
        f"templates. Format holdout: {manifest['format_holdout']['cases']} cases."
    )


def readme_blocks(
    results: dict[str, Any],
    tuning: dict[str, Any],
    misses_text: str,
    manifest: dict[str, Any],
) -> dict[str, str]:
    arms = results["arms"]
    main = arms[MAIN_ARM]
    data = results["dataset"]
    a, u = main["test_all"], main["test_unseen_templates"]

    rows = []
    for name, arm in arms.items():
        label = ARM_LABELS.get(name, name)
        rows.append(
            [
                f"**{label}**" if name == MAIN_ARM else label,
                _both(arm, lambda s: pct(s["leak"]["leak_rate"])),
                _both(arm, lambda s: pct(s["leak"]["leak_rate_incl_partial"])),
                _both(arm, lambda s: pct(s["leak_without_egress_guard"]["leak_rate"])),
                _both(arm, lambda s: num(s["spans"]["micro"]["f1"])),
                _both(arm, lambda s: pct(s["route"]["accuracy"])),
                _both(arm, lambda s: pct(s["round_trip"]["fidelity"])),
                _both(arm, lambda s: str(s["egress_blocked"])),
                _both(arm, lambda s: seconds(s["local_stage_latency_ms"]["p50"])),
                _both(arm, lambda s: seconds(s["local_stage_latency_ms"]["p95"])),
            ]
        )
    ablation = _md_table(
        [
            "Arm",
            "Leak rate",
            "Leak incl. partial",
            "Leak, guard off",
            "Span F1",
            "Route accuracy",
            "Fidelity",
            "Blocked by guard",
            "Latency, median",
            "Latency, p95",
        ],  # fmt: skip
        rows,
    )
    share = a["route"]["share"]
    results_block = "\n".join(
        [
            f"Held-out test split: {data['test_messages']} synthetic messages. Each cell is "
            f"**all test / unseen-template subset** ({data['test_unseen_template_messages']} "
            "messages built only from templates the tuning split never uses).",
            "",
            ablation,
            "",
            f"For the real gateway ({ARM_LABELS[MAIN_ARM].lower()}):",
            "",
            f"- A whole true value reached the mock cloud in {a['leak']['messages_leaking']} of "
            f"{a['messages']} messages ({pct(a['leak']['leak_rate'])}), and in "
            f"{u['leak']['messages_leaking']} of {u['messages']} in the unseen-template subset "
            f"({pct(u['leak']['leak_rate'])}).",
            f"- {a['round_trip']['restored_exactly']} of {a['round_trip']['masked_replies']} "
            "masked replies were restored exactly.",
            f"- Routes: SAFE {pct(share['SAFE'])}, MASK {pct(share['MASK'])}, LOCAL_ONLY "
            f"{pct(share['LOCAL_ONLY'])}.",
            f"- Local-stage latency: median {seconds(a['local_stage_latency_ms']['p50'])}, p95 "
            f"{seconds(a['local_stage_latency_ms']['p95'])}.",
            f"- Model: `{results['model_tag']}`. Seed: `{results['seed']}`. Code and policy "
            f"hash: `{results['source_sha256'][:12]}`.",
        ]
    )

    type_rows = []
    for etype, row in a["leak"]["by_type"].items():
        other = u["leak"]["by_type"].get(etype, {})
        sa = a["spans"]["by_type"].get(etype, {})
        su = u["spans"]["by_type"].get(etype, {})
        type_rows.append(
            [
                type_label(etype),
                f"{row['messages_with_type']} / {other.get('messages_with_type', 0)}",
                f"{pct(row['leak_rate'])} / {pct(other.get('leak_rate'))}",
                f"{num(sa.get('precision'))} / {num(su.get('precision'))}",
                f"{num(sa.get('recall'))} / {num(su.get('recall'))}",
                f"{num(sa.get('f1'))} / {num(su.get('f1'))}",
            ]
        )
    by_type = _md_table(
        ["Entity type", "Messages", "Leak rate", "Precision", "Recall", "F1"], type_rows
    )

    names = list(arms)
    cats = list(main["format_holdout"]["by_category"])
    hold_rows = [
        [
            type_label(c),
            str(main["format_holdout"]["by_category"][c]["cases"]),
            *[
                pct_of(
                    arms[n]["format_holdout"]["by_category"][c]["missed"],
                    arms[n]["format_holdout"]["by_category"][c]["cases"],
                )
                for n in names
            ],
        ]
        for c in cats
    ]
    hold_rows.append(
        [
            "**All**",
            f"**{main['format_holdout']['cases']}**",
            *[
                "**"
                + pct_of(arms[n]["format_holdout"]["missed"], arms[n]["format_holdout"]["cases"])
                + "**"
                for n in names
            ],
        ]
    )
    holdout = _md_table(["Category", "Cases", *[ARM_LABELS.get(n, n) for n in names]], hold_rows)

    tune_rows = []
    chosen = tuning["chosen"]
    for row in tuning["settings"]:
        picked = all(row[k] == chosen[k] for k in ("examples", "thinking", "temperature"))
        cells = [
            row["examples"],
            "on" if row["thinking"] else "off",
            str(row["temperature"]),
            num(row["model_recall_contextual_types"]),
            num(row["model_recall_recent_dob"]),
            seconds(row["latency_ms"]["p50"]),
            seconds(row["latency_ms"]["p95"]),
            str(row["hallucinated_spans"]),
        ]
        tune_rows.append([f"**{c}**" for c in cells] if picked else cells)
    tuning_block = _md_table(
        [
            "Examples",
            "Thinking",
            "Temperature",
            "Recall, contextual types",
            "Recall, recent dates of birth",
            "Median",
            "p95",
            "Hallucinated values",
        ],  # fmt: skip
        tune_rows,
    )

    causes = [
        line[3:].rsplit(" (", 1)
        for line in misses_text.splitlines()
        if line.startswith("## ") and line.rstrip().endswith(")")
    ]
    kinds = {"leak": 0, "partial leak": 0, "wrong route": 0, "not detected": 0}
    for line in misses_text.splitlines():
        if line.startswith("- **"):
            kind = line.split("(", 1)[1].split(",", 1)[0]
            kinds[kind] = kinds.get(kind, 0) + 1
    total = sum(kinds.values())
    # misses.md lists at most a fixed number of entries. Below that cap it is complete.
    lead = (
        f"The real gateway had {total} misses"
        if total < MISSES_FILE_CAP
        else f"The {total} worst misses of the real gateway"
    )
    misses = "\n".join(
        [
            f"{lead} on the {data['test_messages']} test messages: "
            + ", ".join(
                f"{n} {k}{'s' if n != 1 and not k.endswith('ed') else ''}"
                for k, n in kinds.items()
                if n
            )
            + ".",
            "",
            _md_table(["Cause", "Misses"], [[c, n.rstrip(")")] for c, n in causes]),
        ]
    )
    return {
        "results": results_block,
        "by_type": by_type,
        "holdout": holdout,
        "tuning": tuning_block,
        "misses": misses,
        "dataset": dataset_block(manifest),
    }


def apply_blocks(text: str, blocks: dict[str, str]) -> str:
    """Replace the text between each pair of BEGIN/END markers."""
    for name, body in blocks.items():
        begin, end = f"<!-- BEGIN:{name} -->", f"<!-- END:{name} -->"
        if begin not in text or end not in text:
            raise ValueError(f"README is missing the markers for block '{name}'")
        head, rest = text.split(begin, 1)
        _, tail = rest.split(end, 1)
        text = f"{head}{begin}\n{body}\n{end}{tail}"
    return text


def load_blocks(root: Path = Path(".")) -> dict[str, str]:
    results = json.loads((root / RESULTS_PATH).read_text(encoding="utf-8"))
    tuning = json.loads((root / TUNING_PATH).read_text(encoding="utf-8"))
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    misses = (root / MISSES_PATH).read_text(encoding="utf-8")
    return readme_blocks(results, tuning, misses, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build docs/index.html from results.json.")
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    misses = MISSES_PATH.read_text(encoding="utf-8") if MISSES_PATH.exists() else ""
    if args.results != RESULTS_PATH:
        misses = ""  # the misses file belongs to the committed results only
    args.out.write_text(build(results, misses), encoding="utf-8", newline="\n")
    print(f"wrote {args.out.as_posix()} from {args.results.as_posix()}")
    if README_PATH.exists() and args.results == RESULTS_PATH:
        readme = README_PATH.read_text(encoding="utf-8")
        README_PATH.write_text(apply_blocks(readme, load_blocks()), encoding="utf-8", newline="\n")
        print(f"refreshed the generated blocks in {README_PATH.as_posix()}")


if __name__ == "__main__":
    main()
