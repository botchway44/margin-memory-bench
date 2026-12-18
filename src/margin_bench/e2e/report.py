"""`python -m margin_bench.e2e.report`: read the result files and the judge verdicts of a work folder and write the markdown tables.

    python -m margin_bench.e2e.report --work <work folder> --out <folder> [--hand-labels <folder>] [--label official|strict]
                             [--secondary src/margin_bench/e2e/fixtures/subset-hybrid-disagree.json] [--background-jobs off]

Reads `<work>/results/...` (the answers) and `<work>/judged/...` (the judge's verdicts, same relative paths; see analysis/outcomes.py). Writes into `--out`:
comparisons.md (P1 to P3 and the secondary one), power.md, T1.md to T7.md, and report.md (all of them in one page). Nothing is run and nothing is judged here.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .analysis import comparisons, outcomes, power, tables, tables_cost
from .jsonx import as_list, as_str, parse_object

HERE = Path(__file__).resolve().parent
DEFAULT_SECONDARY = HERE / "fixtures" / "subset-hybrid-disagree.json"


def read_ids(path: Path) -> frozenset[str]:
    return frozenset(as_str(i, f"{path}: an id") for i in as_list(parse_object(path.read_text(encoding="utf-8"), str(path)).get("ids"), f"{path}: ids"))


def build(found: outcomes.Outcomes, secondary: frozenset[str], hand: Path | None, oracle_window: int) -> dict[str, str]:
    """Every output file as name -> markdown."""
    n = max((len(v) for k, v in found.cells.items() if k[0] == "floor"), default=36)
    files = {
        "comparisons.md": comparisons.render(comparisons.evaluate(found, {"hybrid-disagree": secondary})),
        "power.md": power.render(n or 36),
        "T1.md": tables.t1(found),
        "T2.md": tables.t2(found, oracle_window),
        "T3.md": tables.t3(found, oracle_window),
        "T4.md": tables.t4(found, oracle_window),
        "T5.md": tables_cost.t5(found),
        "T6.md": tables_cost.t6(found),
        "T7.md": tables_cost.t7(found, hand),
    }
    files["report.md"] = "\n".join(["# LongMemEval end to end: tables", "", *(files[name] for name in ("comparisons.md", "T1.md", "T2.md", "T3.md", "T4.md", "T5.md", "T6.md", "T7.md", "power.md"))])
    return files


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="margin_bench.e2e.report", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--secondary", type=Path, default=DEFAULT_SECONDARY)
    p.add_argument("--hand-labels", type=Path)
    p.add_argument("--label", choices=("official", "strict"), default="official")
    p.add_argument("--background-jobs", choices=("on", "off"), default="off")
    p.add_argument("--oracle-window", type=int, default=outcomes.ORACLE_WINDOW)
    args = p.parse_args(argv)
    found = outcomes.load(args.work, args.label, args.background_jobs)
    files = build(found, read_ids(args.secondary), args.hand_labels, args.oracle_window)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (args.out / name).write_text(text, encoding="utf-8")
    print(f"wrote {len(files)} files to {args.out}: {sum(len(v) for v in found.cells.values())} judged answers, {sum(len(v) for v in found.unjudged.values())} unjudged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
