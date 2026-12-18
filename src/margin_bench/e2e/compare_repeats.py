"""`python -m margin_bench.e2e.compare_repeats -a WORK1 -b WORK2`: how far two repeats of the same run agree.

For every result file that exists at the same relative path in both work folders: is the answer byte-equal, are the request hashes equal (the strongest sign the model saw the
same thing), and, where both are judged, did the verdict flip (the flip rate is flips over the answers judged in both). Questions present in only one folder are listed.
The two runs' question order (`order` in run.json: forward or reverse) is printed; a repeat run in the SAME order says so, since the owner wants repeat 2 reversed.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .jsonx import as_dict, as_list, get_str, parse_object


@dataclass(frozen=True)
class Comparison:
    both: int
    answer_equal: int
    hashes_equal: int
    hashes_equal_normalised: int
    judged_both: int
    flips: int
    only_a: list[str]
    only_b: list[str]
    order_a: str
    order_b: str
    arm_order_a: list[str]
    arm_order_b: list[str]

    @property
    def flip_rate(self) -> float | None:
        return self.flips / self.judged_both if self.judged_both else None


def order_of(work: Path) -> str:
    path = work / "run.json"
    if not path.is_file():
        return "unknown"
    config = as_dict(parse_object(path.read_text(encoding="utf-8"), str(path)).get("config", {}), "config")
    return get_str(config, "order", "forward")


def arm_order_of(work: Path) -> list[str]:
    path = work / "run.json"
    if not path.is_file():
        return []
    return [str(a) for a in as_list(parse_object(path.read_text(encoding="utf-8"), str(path)).get("arm_order", []), "arm_order")]


def files(work: Path) -> dict[str, Path]:
    base = work / "results"
    return {str(p.relative_to(base)): p for p in sorted(base.rglob("*.json")) if not p.name.startswith(".")} if base.is_dir() else {}


def read(path: Path) -> dict[str, object]:
    return as_dict(json.loads(path.read_text(encoding="utf-8")), str(path))


def hashes(result: dict[str, object]) -> list[str]:
    return [str(h) for h in as_list(result.get("request_hashes", []), "request_hashes")]


def hashes_normalised(result: dict[str, object]) -> list[str]:
    return [str(h) for h in as_list(result.get("request_hashes_normalised", []), "request_hashes_normalised")]


def official(work: Path, rel: str) -> bool | None:
    path = work / "judged" / rel
    if not path.is_file():
        return None
    verdict = read(path)
    flag = verdict.get("official")
    return flag if isinstance(flag, bool) and get_str(verdict, "path") != "error" else None


def compare(a: Path, b: Path) -> Comparison:
    fa, fb = files(a), files(b)
    shared = sorted(fa.keys() & fb.keys())
    equal = hashed = normalised = judged = flips = 0
    for rel in shared:
        ra, rb = read(fa[rel]), read(fb[rel])
        equal += ra.get("answer") == rb.get("answer")
        hashed += hashes(ra) == hashes(rb)
        normalised += bool(hashes_normalised(ra)) and hashes_normalised(ra) == hashes_normalised(rb)
        va, vb = official(a, rel), official(b, rel)
        if va is not None and vb is not None:
            judged += 1
            flips += va != vb
    return Comparison(len(shared), equal, hashed, normalised, judged, flips, sorted(fa.keys() - fb.keys()), sorted(fb.keys() - fa.keys()), order_of(a), order_of(b), arm_order_of(a), arm_order_of(b))


def render(c: Comparison) -> str:
    rate = "not judged" if c.flip_rate is None else f"{c.flips}/{c.judged_both} = {100 * c.flip_rate:.1f}%"
    lines = [f"{c.both} result file(s) in both runs", f"answers equal: {c.answer_equal}/{c.both}", f"request hashes equal: {c.hashes_equal}/{c.both}",
             f"request hashes equal after the work path is normalised: {c.hashes_equal_normalised}/{c.both}"
             + ("" if c.hashes_equal == c.hashes_equal_normalised else " (the raw hashes differ because the work paths differ: use the SAME neutral path for a byte-identical repeat)"), f"verdict flip rate: {rate}",
             f"question order: A {c.order_a}, B {c.order_b}" + (" (different orders)" if c.order_a != c.order_b else " (SAME order: this is not the reversed repeat)")]
    if c.arm_order_a or c.arm_order_b:
        lines.append(f"arm order: A {', '.join(c.arm_order_a) or 'unknown'}; B {', '.join(c.arm_order_b) or 'unknown'}" + (" (different arm orders)" if c.arm_order_a != c.arm_order_b else " (same arm order)"))
    if c.only_a:
        lines.append(f"only in A ({len(c.only_a)}): " + ", ".join(c.only_a[:10]) + (" ..." if len(c.only_a) > 10 else ""))
    if c.only_b:
        lines.append(f"only in B ({len(c.only_b)}): " + ", ".join(c.only_b[:10]) + (" ..." if len(c.only_b) > 10 else ""))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="margin_bench.e2e.compare_repeats", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-a", type=Path, required=True, help="the first work folder")
    p.add_argument("-b", type=Path, required=True, help="the second work folder")
    args = p.parse_args(argv)
    print(render(compare(args.a, args.b)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
