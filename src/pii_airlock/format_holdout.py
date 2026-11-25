"""Score the rule detectors on the frozen format-holdout set.

`data/format_holdout.jsonl` holds format variants written by a separate reviewer who had not
seen the rules. Nobody tunes against it: this module prints and saves AGGREGATE numbers only
and never shows an individual case. It is reported as its own metric, next to dev and test,
because the dev and test splits share the generator's value formats and this file does not.

    uv run airlock-holdout
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, model_validator

from .detectors import detect
from .metrics import is_covered
from .types import EntityType, Span

HOLDOUT_PATH = Path("data/format_holdout.jsonl")
RESULTS_PATH = Path("results/format_holdout.json")


class HoldoutCase(BaseModel):
    id: str
    category: EntityType
    text: str
    start: int
    end: int
    value: str

    @model_validator(mode="after")
    def _value_matches(self) -> HoldoutCase:
        if self.text[self.start : self.end] != self.value:
            raise ValueError(f"{self.id}: value does not match its offsets")
        return self


def load_cases(path: Path = HOLDOUT_PATH) -> list[HoldoutCase]:
    with path.open(encoding="utf-8") as fh:
        return [HoldoutCase.model_validate_json(line) for line in fh if line.strip()]


def file_sha256(path: Path = HOLDOUT_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def category_counts(path: Path = HOLDOUT_PATH) -> dict[str, int]:
    return dict(sorted(Counter(c.category.value for c in load_cases(path)).items()))


def score(cases: list[HoldoutCase], *, all_dates: bool = False) -> dict[str, object]:
    """Aggregate miss rates. A case is missed unless its whole value lies inside detected
    spans; `wrong_type` counts covered values whose exact span was not given the right type."""
    total: Counter[str] = Counter()
    missed: Counter[str] = Counter()
    wrong_type: Counter[str] = Counter()
    for case in cases:
        gold = Span(start=case.start, end=case.end, type=case.category, text=case.value)
        found = detect(case.text, all_dates=all_dates)
        name = case.category.value
        total[name] += 1
        if not is_covered(gold, found):
            missed[name] += 1
        elif not any(
            s.type is case.category and s.start < gold.end and s.end > gold.start for s in found
        ):
            wrong_type[name] += 1
    by_category = {
        name: {
            "cases": total[name],
            "missed": missed[name],
            "miss_rate": round(missed[name] / total[name], 4),
            "covered_but_wrong_type": wrong_type[name],
        }
        for name in sorted(total)
    }
    n, m = sum(total.values()), sum(missed.values())
    return {
        "cases": n,
        "missed": m,
        "miss_rate": round(m / n, 4) if n else None,
        "by_category": by_category,
    }


def main() -> None:
    cases = load_cases()
    default = score(cases)
    strict = score(cases, all_dates=True)
    results = {
        "file": HOLDOUT_PATH.as_posix(),
        "sha256": file_sha256(),
        "note": "Aggregate only. Rules are never tuned against this file.",
        "dates_dob_heuristic": default,
        "dates_all": strict,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"Format holdout: {default['cases']} cases, rules only, policy dates=dob_heuristic")
    print(f"  {'category':<15} {'cases':>5} {'missed':>6} {'miss rate':>9}  wrong type")
    for name, row in default["by_category"].items():  # type: ignore[union-attr]
        print(
            f"  {name:<15} {row['cases']:>5} {row['missed']:>6} {row['miss_rate']:>9.1%}"
            f"  {row['covered_but_wrong_type']:>10}"
        )
    print(
        f"  {'ALL':<15} {default['cases']:>5} {default['missed']:>6} {default['miss_rate']:>9.1%}"
    )
    dob_all = strict["by_category"].get("DOB", {})  # type: ignore[union-attr]
    print(
        f"With dates=all: {strict['missed']}/{strict['cases']} missed ({strict['miss_rate']:.1%}); "
        f"DOB {dob_all.get('missed')}/{dob_all.get('cases')}"
    )
    print(f"Saved {RESULTS_PATH.as_posix()}")


if __name__ == "__main__":
    main()
