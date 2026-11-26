"""Build the static scoreboard page from results/results.json.

    uv run airlock-scoreboard        # writes docs/index.html and refreshes the README tables

The page is one self-contained HTML file: no scripts, no network requests, no build step. It
opens straight from disk and is what GitHub Pages serves from the docs folder. Every number
on it is read from results.json; nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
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


def _tile(label: str, both: tuple[str, str], hint: str) -> str:
    return (
        '<div class="tile"><div class="tile-label">'
        f"{esc(label)}</div>"
        f'<div class="tile-value">{esc(both[0])}</div>'
        f'<div class="tile-sub">unseen templates: <b>{esc(both[1])}</b></div>'
        f'<div class="tile-hint">{esc(hint)}</div></div>'
    )


def _headline(arm: dict[str, Any]) -> str:
    def both(get) -> tuple[str, str]:  # type: ignore[no-untyped-def]
        return get(arm["test_all"]), get(arm["test_unseen_templates"])

    tiles = [
        _tile(
            "Leak rate",
            both(lambda s: pct(s["leak"]["leak_rate"])),
            "messages where a whole true value reached the cloud",
        ),
        _tile(
            "Leak rate incl. partial",
            both(lambda s: pct(s["leak"]["leak_rate_incl_partial"])),
            "also counts values that were only partly masked",
        ),
        _tile(
            "Route accuracy",
            both(lambda s: pct(s["route"]["accuracy"])),
            "SAFE, MASK or LOCAL_ONLY as expected",
        ),
        _tile(
            "Round-trip fidelity",
            both(lambda s: pct(s["round_trip"]["fidelity"])),
            "masked replies restored exactly (mock cloud)",
        ),
        _tile(
            "Local latency, median",
            both(lambda s: seconds(s["local_stage_latency_ms"]["p50"])),
            "everything except the cloud call",
        ),
        _tile(
            "Local latency, p95",
            both(lambda s: seconds(s["local_stage_latency_ms"]["p95"])),
            "everything except the cloud call",
        ),
    ]
    return '<div class="tiles">' + "".join(tiles) + "</div>"


def _table(head: list[str], rows: list[list[str]], first_left: int = 1) -> str:
    def cell(tag: str, i: int, value: str) -> str:
        cls = "" if i < first_left else ' class="n"'
        return f"<{tag}{cls}>{value}</{tag}>"

    thead = "<tr>" + "".join(cell("th", i, esc(h)) for i, h in enumerate(head)) + "</tr>"
    body = "".join(
        "<tr>" + "".join(cell("td", i, v) for i, v in enumerate(row)) + "</tr>" for row in rows
    )
    return f'<div class="scroll"><table><thead>{thead}</thead><tbody>{body}</tbody></table></div>'


def _ablation(arms: dict[str, Any]) -> str:
    head = [
        "Arm", "Set", "Leak", "Leak incl. partial", "Leak with guard off", "Span F1",
        "Values masked", "Route accuracy", "Fidelity", "Blocked by guard", "Median", "p95",
    ]  # fmt: skip
    rows = []
    for name, arm in arms.items():
        for key, label in VIEWS:
            s = arm[key]
            strong = name == MAIN_ARM
            title = esc(ARM_LABELS.get(name, name))
            rows.append(
                [
                    f"<b>{title}</b>" if strong else title,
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
    return _table(head, rows, first_left=2)


def _by_type(arm: dict[str, Any]) -> str:
    head = [
        "Entity type", "Messages (all / unseen)", "Leak, all", "Leak, unseen",
        "Incl. partial, all", "Incl. partial, unseen", "F1, all", "F1, unseen",
        "Masked, all", "Masked, unseen",
    ]  # fmt: skip
    a, u = arm["test_all"], arm["test_unseen_templates"]
    rows = []
    for etype, row in a["leak"]["by_type"].items():
        other = u["leak"]["by_type"].get(etype, {})
        sa = a["spans"]["by_type"].get(etype, {})
        su = u["spans"]["by_type"].get(etype, {})
        rows.append(
            [
                esc(type_label(etype)),
                f"{row['messages_with_type']} / {other.get('messages_with_type', 0)}",
                pct(row["leak_rate"]),
                pct(other.get("leak_rate")),
                pct(row["leak_rate_incl_partial"]),
                pct(other.get("leak_rate_incl_partial")),
                num(sa.get("f1")),
                num(su.get("f1")),
                pct(sa.get("coverage")),
                pct(su.get("coverage")),
            ]
        )
    return _table(head, rows)


def _holdout(arms: dict[str, Any]) -> str:
    names = list(arms)
    categories = list(arms[names[0]]["format_holdout"]["by_category"])
    head = ["Category", "Cases", *[ARM_LABELS.get(n, n) for n in names]]
    rows = []
    for c in categories:
        cases = arms[names[0]]["format_holdout"]["by_category"][c]["cases"]
        rows.append(
            [
                esc(type_label(c)),
                esc(cases),
                *[pct(arms[n]["format_holdout"]["by_category"][c]["miss_rate"]) for n in names],
            ]
        )
    total = arms[names[0]]["format_holdout"]["cases"]
    rows.append(
        [
            "<b>All</b>",
            f"<b>{total}</b>",
            *[f"<b>{pct(arms[n]['format_holdout']['miss_rate'])}</b>" for n in names],
        ]
    )
    return _table(head, rows)


def _routes(arm: dict[str, Any]) -> str:
    head = ["Set", "SAFE", "MASK", "LOCAL_ONLY", "Outcomes"]
    rows = []
    for key, label in VIEWS:
        s = arm[key]
        outcomes = ", ".join(f"{esc(k)} {v}" for k, v in s["outcomes"].items())
        share = s["route"]["share"]
        rows.append(
            [esc(label), pct(share["SAFE"]), pct(share["MASK"]), pct(share["LOCAL_ONLY"]), outcomes]
        )
    return _table(head, rows)


def _dev(arms: dict[str, Any]) -> str:
    head = ["Arm", "Leak", "Leak incl. partial", "Span F1", "Values masked", "Route accuracy"]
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
    return _table(head, rows)


CSS = """
:root{--bg:#fbfbf9;--fg:#1c1d1f;--muted:#5f6368;--line:#dfe1e5;--card:#ffffff;--accent:#0b5cad;
--warn:#8a4b00;--warnbg:#fff4e0}
@media (prefers-color-scheme:dark){:root{--bg:#131416;--fg:#e8e9eb;--muted:#a0a4ab;
--line:#2c2f34;--card:#1b1d20;--accent:#7db7f5;--warn:#f2c078;--warnbg:#2b2416}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:1080px;margin:0 auto;padding:40px 20px 72px}
h1{font-size:2rem;line-height:1.2;margin:0 0 8px;letter-spacing:-.01em}
h2{font-size:1.2rem;margin:44px 0 6px}
p{margin:8px 0}
.lede{font-size:1.08rem;color:var(--muted);max-width:68ch}
.note{color:var(--muted);font-size:.92rem;max-width:80ch}
.banner{background:var(--warnbg);color:var(--warn);border:1px solid var(--line);
border-radius:8px;padding:10px 14px;margin:20px 0;font-size:.95rem}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:12px;
margin:18px 0 6px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile-label{font-size:.82rem;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.tile-value{font-size:2rem;font-weight:650;line-height:1.2;margin-top:2px;
font-variant-numeric:tabular-nums}
.tile-sub{font-size:.92rem;margin-top:2px;font-variant-numeric:tabular-nums}
.tile-hint{font-size:.8rem;color:var(--muted);margin-top:6px}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--card);
margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:.92rem}
th,td{padding:8px 12px;text-align:left;white-space:nowrap;border-bottom:1px solid var(--line)}
th{font-weight:600;color:var(--muted);font-size:.82rem}
tbody tr:last-child td{border-bottom:0}
.n{text-align:right;font-variant-numeric:tabular-nums}
code{font:0.88em ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
background:var(--card);border:1px solid var(--line);border-radius:4px;padding:1px 5px}
ul{padding-left:20px;margin:8px 0}
li{margin:4px 0;max-width:86ch}
dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 18px;font-size:.92rem;margin:10px 0}
dt{color:var(--muted)}
dd{margin:0;overflow-wrap:anywhere}
a{color:var(--accent)}
"""


def build(results: dict[str, Any]) -> str:
    arms = results["arms"]
    main = arms.get(MAIN_ARM) or next(iter(arms.values()))
    main_name = MAIN_ARM if MAIN_ARM in arms else next(iter(arms))
    data = results["dataset"]
    settings = main["settings"]
    partial = (
        '<div class="banner"><b>Partial run.</b> These numbers come from a limited run and '
        "are not the project's results.</div>"
        if results.get("partial_run")
        else ""
    )
    dirty = " (with uncommitted changes)" if results.get("git_dirty") else ""
    provenance = [
        ("Generated", results["generated_at"]),
        ("Seed", results["seed"]),
        ("Local model", results["model_tag"]),
        ("Detector settings", ", ".join(f"{k}={v}" for k, v in settings.items())),
        ("Git commit", f"{results['git_commit']}{dirty}"),
        ("Code and policy hash", results["source_sha256"]),
        ("Test split hash", data["test_sha256"]),
        ("Format holdout hash", data["format_holdout_sha256"]),
        ("Dates policy", results["policy"]["dates"]),
        ("Kept local", ", ".join(results["policy"]["local_only"])),
    ]
    dl = "".join(f"<dt>{esc(k)}</dt><dd><code>{esc(v)}</code></dd>" for k, v in provenance)
    notes = "".join(f"<li>{esc(n)}</li>" for n in results["notes"])
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PII Airlock scoreboard</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>PII Airlock scoreboard</h1>
<p class="lede">An on-prem gateway that sits between staff and a cloud LLM. It detects
sensitive values, masks them or keeps the request on the machine, and restores the values in
the reply. These are its measured results.</p>
<div class="banner"><b>Demo on synthetic data.</b> {data["test_messages"]} generated
insurance-claims messages, held out from tuning. This is not a certified compliance product,
and these numbers say nothing certain about real data.</div>
{partial}
<h2>Headline: {esc(ARM_LABELS.get(main_name, main_name))}, held-out test split</h2>
<p class="note">Large figure: all {data["test_messages"]} test messages. Below it: the
{data["test_unseen_template_messages"]} test messages built only from templates the tuning
split never uses.</p>
{_headline(main)}

<h2>Ablations</h2>
<p class="note">Each arm runs the same gateway with different detectors. "Leak with guard
off" repeats the run without the egress guard, to show what the detectors alone let through.
"Values masked" is the share of true values fully covered by a mask, whatever type they were
given. Latency is everything except the cloud call. A request the guard blocks leaks
nothing but is also not answered, so read "Leak" together with "Blocked by guard".</p>
{_ablation(arms)}

<h2>By entity type: {esc(ARM_LABELS.get(main_name, main_name))}</h2>
<p class="note">Leak rate is per message that contains the type. F1 is strict: start, end
and type must all match.</p>
{_by_type(main)}

<h2>Where traffic went: {esc(ARM_LABELS.get(main_name, main_name))}</h2>
{_routes(main)}

<h2>Format holdout: miss rate</h2>
<p class="note">A separate file of {main["format_holdout"]["cases"]} format variants, written
by a reviewer who had not seen the rules. Nobody tunes against it. A case is missed unless
the whole value is covered by a mask. The test split shares its value formats with the
generator the rules were written beside; this file does not. The rules-only arm masks every
date (what the gateway does with no model), while the rules + model arm uses the date
heuristic and leaves other dates to the model, so the two are not like for like on dates of
birth.</p>
{_holdout(arms)}

<h2>Tuning split (not a result)</h2>
<p class="note">The {data["dev_messages"]} dev messages were used to tune the prompt and the
policy, so these numbers are optimistic. They are here for comparison only.</p>
{_dev(arms)}

<h2>How to read this</h2>
<ul>{notes}</ul>

<h2>Provenance</h2>
<dl>{dl}</dl>
</main>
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
            *[pct(arms[n]["format_holdout"]["by_category"][c]["miss_rate"]) for n in names],
        ]
        for c in cats
    ]
    hold_rows.append(
        [
            "**All**",
            f"**{main['format_holdout']['cases']}**",
            *[f"**{pct(arms[n]['format_holdout']['miss_rate'])}**" for n in names],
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
    args.out.write_text(build(results), encoding="utf-8", newline="\n")
    print(f"wrote {args.out.as_posix()} from {args.results.as_posix()}")
    if README_PATH.exists() and args.results == RESULTS_PATH:
        readme = README_PATH.read_text(encoding="utf-8")
        README_PATH.write_text(apply_blocks(readme, load_blocks()), encoding="utf-8", newline="\n")
        print(f"refreshed the generated blocks in {README_PATH.as_posix()}")


if __name__ == "__main__":
    main()
