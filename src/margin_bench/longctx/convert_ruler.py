"""RULER qa_2 and vt, end to end on Margin: write a LongMemEval-shaped file that `python -m margin_bench.e2e.run` can feed and ask.

    uv run python -m margin_bench.longctx.convert_ruler --data <folder with hotpotqa.json> --out <folder outside git> [--qa-bundles 4] [--vt-bundles 4] [--tokens 14000] [--seed 7]

Only two of RULER's tasks are used: qa_2 (multi-hop QA over HotpotQA paragraphs) and vt (variable tracking, fully synthetic). The needle-in-a-haystack tasks need the Paul Graham essays and are not used; they are not fetched.
What it writes (all outside git):
    questions.json   LongMemEval-shaped, the 10 questions of a bundle share one `feed_id`; the `answer` field is EMPTY
    side.json        per question: the accepted answers (the only place right answers live), the metric, the depth slot and positions; plus the settings, the RULER source pin and a summary

A bundle is fed as one chat history: one unit (a paragraph, or ten filler lines) per user turn, the assistant says `Noted.`, 10 units to a session, synthetic dates. Nothing in the fed bytes names the task, an id, a depth or the evidence.
`--tokens` is the target size of a bundle's feed in estimated tokens (the app's estimate, characters / 3.5); the default 14000 lets a 16K window compact a little.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from . import ruler_qa, ruler_vt
from .convert_litm import BUNDLE
from .ruler_common import RULER_COMMIT, RULER_FILES, RULER_REPO, RULER_SETTINGS, ConvertError, assemble, refuse_inside_git

DATA_FILE = "hotpotqa.json"
CHARS_PER_TOKEN = 3.5


def convert_qa(raw: list[object], bundles: int, seed: int, target_tokens: int) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], Counter[str], int]:
    skips: Counter[str] = Counter()
    order = list(range(len(raw)))
    random.Random(f"{seed}:select").shuffle(order)
    cursor = 0
    questions: list[dict[str, object]] = []
    side: list[dict[str, object]] = []
    infos: list[dict[str, object]] = []
    for number in range(bundles):
        picked: list[ruler_qa.Hotpot] = []
        while len(picked) < BUNDLE:
            if cursor >= len(order):
                raise ConvertError(f"only {len(picked)} usable questions left for bundle {number + 1}")
            parsed = ruler_qa.parse(order[cursor], raw[order[cursor]])
            cursor += 1
            if isinstance(parsed, str):
                skips[parsed] += 1
            elif ruler_qa.accept(parsed, picked, skips):
                picked.append(parsed)
        spare = [h for h in (ruler_qa.parse(i, raw[i]) for i in random.Random(f"{seed}:spare:{number}").sample(range(len(raw)), 60)) if isinstance(h, ruler_qa.Hotpot)]
        units, specs, padding = ruler_qa.build(number, seed, picked, spare, int(target_tokens * CHARS_PER_TOKEN))
        q, s, info = assemble(f"rq-b{number + 1:02d}", units, specs, "qa_2")
        info["padding_paragraphs"] = padding
        questions, side, infos = questions + q, side + s, infos + [info]
    return questions, side, infos, skips, cursor


def convert_vt(bundles: int, seed: int, target_tokens: int) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    questions: list[dict[str, object]] = []
    side: list[dict[str, object]] = []
    infos: list[dict[str, object]] = []
    for number in range(bundles):
        units, specs = ruler_vt.build(number, seed, int(target_tokens * CHARS_PER_TOKEN))
        q, s, info = assemble(f"rv-b{number + 1:02d}", units, specs, "vt")
        questions, side, infos = questions + q, side + s, infos + [info]
    return questions, side, infos


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="margin_bench.longctx.convert_ruler", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, help=f"the folder holding {DATA_FILE} (needed for qa_2), kept outside git")
    p.add_argument("--out", type=Path, required=True, help="output folder; refused inside a git checkout")
    p.add_argument("--qa-bundles", type=int, default=4, help="qa_2 bundles of 10 questions (default 4)")
    p.add_argument("--vt-bundles", type=int, default=4, help="vt bundles of 10 questions (default 4)")
    p.add_argument("--tokens", type=int, default=14000, help="target feed size of a bundle, estimated tokens (default 14000)")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)
    refuse_inside_git(args.out)
    if args.qa_bundles and not args.data:
        raise SystemExit("--data is required for qa_2 (use --qa-bundles 0 for vt only)")
    questions: list[dict[str, object]] = []
    side: list[dict[str, object]] = []
    infos: list[dict[str, object]] = []
    skips: Counter[str] = Counter()
    examined = 0
    if args.qa_bundles:
        q, s, i, skips, examined = convert_qa(ruler_qa.read(args.data / DATA_FILE), args.qa_bundles, args.seed, args.tokens)
        questions, side, infos = questions + q, side + s, infos + i
    if args.vt_bundles:
        q, s, i = convert_vt(args.vt_bundles, args.seed, args.tokens)
        questions, side, infos = questions + q, side + s, infos + i
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "questions.json").write_text(json.dumps(questions, ensure_ascii=False), encoding="utf-8")
    settings: dict[str, object] = {"variant": "ruler", "seed": args.seed, "qa_bundles": args.qa_bundles, "vt_bundles": args.vt_bundles, "target_tokens": args.tokens,
                                   "source": {"repo": RULER_REPO, "commit": RULER_COMMIT, "files": RULER_FILES}, "ruler_settings": RULER_SETTINGS}
    report: dict[str, object] = {"selected": len(questions), "examined_qa": examined, "skipped": dict(skips), "bundles": infos}
    (args.out / "side.json").write_text(json.dumps({"settings": settings, "report": report, "questions": side}, ensure_ascii=False, indent=1), encoding="utf-8")
    per_task = Counter(str(r["task"]) for r in side)
    print(f"questions: {len(questions)} selected ({', '.join(f'{k} {v}' for k, v in sorted(per_task.items()))}); qa_2 examined {examined}, skipped {sum(skips.values())}")
    for why, count in sorted(skips.items()):
        print(f"  skipped {count}: {why}")
    for info in infos:
        print(f"  {info}")
    for task in ("qa_2", "vt"):
        rows = [r for r in side if r["task"] == task]
        for slot in range(BUNDLE) if rows else []:
            mine = [r for r in rows if r["depth_slot"] == slot]
            print(f"  {task} slot {slot}: min_depth {min(float(str(r['min_depth'])) for r in mine):.3f} .. max_depth {max(float(str(r['max_depth'])) for r in mine):.3f} ({len(mine)} questions)")
    chains = [r for r in side if r["task"] == "vt"]
    for row in chains[:: max(len(chains) // 5, 1)][:5]:
        print(f"  vt {row['question_id']}: value {row['value']}, variables {row['accepted']}, first line at {row['gold_position']} of {row['lines_in_bundle']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
