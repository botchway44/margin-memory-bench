"""Lost in the Middle, COUNTERFACTUAL variant: write a LongMemEval-shaped file that `python -m margin_bench.e2e.run` can feed and ask on Margin.

Source: the 20-document NaturalQuestions files of Liu et al. 2023 (MIT code, data CC BY-SA 4.0; see README). Each question has one gold passage and 19 hard negatives.

    uv run python -m margin_bench.longctx.convert_litm --data <lost-in-the-middle folder> --out <folder outside git> [--bundles 4] [--seed 7]

What it writes (all outside git):
    questions.json   LongMemEval-shaped; the 10 questions of a bundle share one `feed_id` (one fed history, each asked on its own copy of the store)
    side.json        per question: the original answer, the REPLACEMENT (= the right answer), the rule, the depth slot; and the run settings. Never fed, never shown to the model.

Counterfactual gold: in each question's gold passage the gold answer string is replaced, everywhere it occurs, by a different value of the same shape (all digits, a four-digit year, capitalised
words, or other) drawn by a seeded rule from the gold answers of other questions. The right answer is then what the passage now says, which the model cannot know from training, so no
screening of "known" questions is needed. A question whose answer does not occur verbatim in its gold passage is skipped and counted.

Bundle: the gold passages of 10 questions, at 10 different depths (a Latin square over the 10 depth slots), plus every question's 19 hard negatives, in a seeded shuffle. A negative that contains
any answer of the bundle (original or replacement) is dropped. One passage per user turn (`Document (Title: <t>)` and the text), the assistant says `Noted.`; 10 passages per session; synthetic dates.
Nothing in the fed bytes names the benchmark, an id, a depth or the gold: only the passages, and `has_answer` (which the feed never writes) marks the gold turn.
"""

from __future__ import annotations

import argparse
import calendar
import gzip
import json
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

POSITION_FILE = "qa_data/20_total_documents/nq-open-20_total_documents_gold_at_0.jsonl.gz"
BUNDLE = 10  # questions per bundle = depth slots
SESSION_TURNS = 10  # passages (user turns) per session
MIN_ANSWER_CHARS = 3  # a shorter answer ("2", "US") occurs in half of all passages: it cannot be told apart from the text around it
SUFFIX = " Answer in a few words."  # pre-registered: the question text of every arm is `<NQ question>?` plus this
FIRST_DAY = datetime(2024, 3, 1, 9, 0, tzinfo=UTC)
TRIES = 400  # replacement candidates tried per question


@dataclass(frozen=True)
class Raw:
    index: int  # line number in the file
    question: str
    answers: tuple[str, ...]
    gold: tuple[str, str]  # (title, text)
    negatives: tuple[tuple[str, str], ...]


class ConvertError(ValueError):
    """The data file is not shaped as the converter expects, or the output folder is not allowed."""


def read_raw(path: Path, limit: int | None = None) -> list[Raw]:
    """The gold-at-0 file, strictly: 20 passages, exactly one `isgold` (the first), answers as text."""
    out: list[Raw] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if limit is not None and index >= limit:
                break
            record = json.loads(line)
            ctxs = record["ctxs"]
            if len(ctxs) != 20 or [i for i, c in enumerate(ctxs) if c["isgold"]] != [0]:
                raise ConvertError(f"{path.name} line {index}: expected 20 passages with the gold first")
            answers = tuple(str(a) for a in record["answers"])
            out.append(Raw(index, str(record["question"]), answers, (str(ctxs[0]["title"]), str(ctxs[0]["text"])), tuple((str(c["title"]), str(c["text"])) for c in ctxs[1:])))
    return out


def pattern(needle: str) -> re.Pattern[str]:
    """The needle as a whole phrase, any case: not inside a longer word or number."""
    return re.compile(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", re.IGNORECASE)


def occurs(needle: str, text: str) -> bool:
    return pattern(needle).search(text) is not None


def shape(answer: str) -> str:
    if re.fullmatch(r"(1\d|20)\d\d", answer):
        return "year"
    if answer.isdigit():
        return "digits"
    words = answer.split()
    if words and all(w[:1].isupper() for w in words):
        return "capitalised"
    return "other"


def gold_answer(raw: Raw) -> str | None:
    """The first answer that occurs VERBATIM (same case) in the gold passage text, as a whole phrase; None when none does."""
    for answer in raw.answers:
        if answer in raw.gold[1] and occurs(answer, raw.gold[1]):
            return answer
    return None


def clean(text: str) -> str:
    return " ".join(text.split())


@dataclass(frozen=True)
class Picked:
    raw: Raw
    original: str
    replacement: str
    rule: str


def passage_text(passage: tuple[str, str]) -> str:
    return f"{passage[0]}\n{passage[1]}"


def choose_replacement(raw: Raw, original: str, pool: dict[str, list[str]], taken: Sequence[Picked], seed: int) -> tuple[str, str] | None:
    """A different value of the same shape, by a seeded draw from other questions' gold answers. Never equal to (or inside, or containing) the original, never occurring in any of the
    question's own 20 passages or in the gold passage of a question already in the bundle, and never equal to another replacement."""
    kind = shape(original)
    candidates = [a for a in pool[kind] if a.casefold() != original.casefold()]
    random.Random(f"{seed}:{raw.index}").shuffle(candidates)
    own = [passage_text(raw.gold), *(passage_text(p) for p in raw.negatives)]
    others = [passage_text(p.raw.gold) for p in taken]
    for candidate in candidates[:TRIES]:
        low, orig = candidate.casefold(), original.casefold()
        if low in orig or orig in low:
            continue
        if any(occurs(candidate, t) for t in own) or any(occurs(candidate, t) for t in others):
            continue
        if any(candidate.casefold() == p.replacement.casefold() for p in taken):
            continue
        return candidate, f"same shape ({kind}), drawn from the gold answers of other questions with seed {seed}"
    return None


def replace_everywhere(text: str, original: str, replacement: str) -> str:
    return pattern(original).sub(lambda _m: replacement, text)


@dataclass
class Skips:
    counts: Counter[str]

    def note(self, why: str) -> None:
        self.counts[why] += 1


def eligible_pool(raws: list[Raw]) -> dict[str, list[str]]:
    pool: dict[str, list[str]] = {"year": [], "digits": [], "capitalised": [], "other": []}
    seen: set[str] = set()
    for raw in raws:
        answer = gold_answer(raw)
        if answer is not None and len(answer) >= MIN_ANSWER_CHARS and answer.casefold() not in seen:
            seen.add(answer.casefold())
            pool[shape(answer)].append(answer)
    return pool


def try_pick(raw: Raw, taken: list[Picked], pool: dict[str, list[str]], seed: int, skips: Skips) -> Picked | None:
    answer = gold_answer(raw)
    if answer is None:
        skips.note("answer not verbatim in the gold passage")
        return None
    if len(answer) < MIN_ANSWER_CHARS:
        skips.note(f"answer shorter than {MIN_ANSWER_CHARS} characters")
        return None
    if occurs(answer, raw.gold[0]):
        skips.note("answer also in the gold passage title")
        return None
    if any(occurs(answer, p.raw.gold[1]) or occurs(p.original, raw.gold[1]) or occurs(p.replacement, raw.gold[1]) or raw.gold == p.raw.gold or answer.casefold() == p.original.casefold() for p in taken):
        skips.note("answer conflicts with another gold passage of the bundle")
        return None
    chosen = choose_replacement(raw, answer, pool, taken, seed)
    if chosen is None:
        skips.note("no usable replacement")
        return None
    after = replace_everywhere(raw.gold[1], answer, chosen[0])
    if occurs(answer, after):
        skips.note("original answer survived the replacement")
        return None
    return Picked(raw, answer, chosen[0], chosen[1])


def slot_order(bundle: int) -> list[int]:
    """Latin square: bundle b puts its question number i at depth slot (i + b) mod 10, so every bundle covers all 10 slots and, across 10 bundles, every question number visits every slot."""
    return [(i + bundle) % BUNDLE for i in range(BUNDLE)]


def layout(picked: list[Picked], bundle: int, seed: int) -> tuple[list[tuple[str, str]], list[int], int, int]:
    """The shuffled passage list, the index of each question's gold passage in it, and how many negatives were dropped (answer inside) or repeated (duplicates)."""
    answers = [a for p in picked for a in (p.original, p.replacement)]
    golds = {p.raw.gold for p in picked}
    negatives: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    dropped = repeated = 0
    for p in picked:
        for passage in p.raw.negatives:
            if passage in seen or passage in golds:
                repeated += 1
                continue
            seen.add(passage)
            if any(occurs(a, passage_text(passage)) for a in answers):
                dropped += 1
                continue
            negatives.append(passage)
    rng = random.Random(f"{seed}:bundle:{bundle}")
    rng.shuffle(negatives)
    total = len(negatives) + len(picked)
    slots = slot_order(bundle)
    where: dict[int, int] = {}
    for i, slot in enumerate(slots):
        low, high = slot * total // BUNDLE, (slot + 1) * total // BUNDLE - 1  # the slot's tenth of the list
        where[i] = rng.randint(low, high)
    gold_at = {position: i for i, position in where.items()}
    order: list[tuple[str, str]] = []
    rest = iter(negatives)
    for position in range(total):
        if position in gold_at:
            p = picked[gold_at[position]]
            order.append((p.raw.gold[0], replace_everywhere(p.raw.gold[1], p.original, p.replacement)))
        else:
            order.append(next(rest))
    return order, [where[i] for i in range(len(picked))], dropped, repeated


def day_name(moment: datetime) -> str:
    return calendar.day_abbr[moment.weekday()]


def stamp(moment: datetime) -> str:
    return f"{moment:%Y/%m/%d} ({day_name(moment)}) {moment:%H:%M}"


def turns_of(passage: tuple[str, str], flag: bool) -> list[dict[str, object]]:
    return [{"role": "user", "content": f"Document (Title: {passage[0]})\n{clean(passage[1])}", "has_answer": flag}, {"role": "assistant", "content": "Noted.", "has_answer": False}]


def est_tokens(text: str) -> int:
    return -(-len(text) * 2 // 7)  # ceil(chars / 3.5), the app's estimate


def build_bundle(number: int, picked: list[Picked], seed: int) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    order, positions, dropped, repeated = layout(picked, number, seed)
    feed_id = f"lc-b{number + 1:02d}"
    sessions = [order[i : i + SESSION_TURNS] for i in range(0, len(order), SESSION_TURNS)]
    ids = [f"s{n + 1:03d}" for n in range(len(sessions))]
    dates = [stamp(FIRST_DAY + timedelta(days=n)) for n in range(len(sessions))]
    question_date = stamp(FIRST_DAY + timedelta(days=len(sessions) + 1))
    questions: list[dict[str, object]] = []
    side: list[dict[str, object]] = []
    total = len(order)
    for i, p in enumerate(picked):
        gold_session = positions[i] // SESSION_TURNS
        chats = [[t for k, passage in enumerate(chunk) for t in turns_of(passage, n * SESSION_TURNS + k == positions[i])] for n, chunk in enumerate(sessions)]
        text = p.raw.question.rstrip().rstrip("?").rstrip() + "?" + SUFFIX
        qid = f"{feed_id}-q{i + 1:02d}"
        questions.append({"question_id": qid, "feed_id": feed_id, "question_type": "nq", "question": text, "question_date": question_date, "answer": p.replacement,
                          "haystack_session_ids": ids, "haystack_dates": dates, "haystack_sessions": chats, "answer_session_ids": [ids[gold_session]]})
        side.append({"question_id": qid, "bundle": feed_id, "nq_index": p.raw.index, "original_answer": p.original, "replacement": p.replacement, "rule": p.rule,
                     "depth_slot": slot_order(number)[i], "gold_position": positions[i], "passages_in_bundle": total, "depth": round(positions[i] / max(total - 1, 1), 3)})
    chars = sum(len(passage_text(p)) for p in order)
    info: dict[str, object] = {"bundle": feed_id, "passages": total, "negatives_dropped_answer_inside": dropped, "negatives_repeated": repeated, "sessions": len(sessions), "tokens_estimate": est_tokens("x" * chars)}
    return questions, side, info


def inside_git(path: Path) -> bool:
    folder = path.expanduser().resolve()
    return any((p / ".git").exists() for p in [folder, *folder.parents])


@dataclass(frozen=True)
class Converted:
    questions: list[dict[str, object]]
    side: list[dict[str, object]]
    bundles: list[dict[str, object]]  # one summary per bundle
    skipped: dict[str, int]  # why a question was passed over, with counts
    examined: int

    def report(self) -> dict[str, object]:
        return {"selected": len(self.questions), "examined": self.examined, "skipped_total": sum(self.skipped.values()), "skipped": self.skipped, "bundles": self.bundles}


def convert(raws: list[Raw], bundles: int, seed: int) -> Converted:
    skips = Skips(Counter())
    pool = eligible_pool(raws)
    order = list(range(len(raws)))
    random.Random(f"{seed}:select").shuffle(order)
    cursor = 0
    questions: list[dict[str, object]] = []
    side: list[dict[str, object]] = []
    infos: list[dict[str, object]] = []
    for number in range(bundles):
        picked: list[Picked] = []
        while len(picked) < BUNDLE:
            if cursor >= len(order):
                raise ConvertError(f"only {len(picked)} usable questions left for bundle {number + 1}")
            found = try_pick(raws[order[cursor]], picked, pool, seed, skips)
            cursor += 1
            if found is not None:
                picked.append(found)
        q, s, info = build_bundle(number, picked, seed)
        questions += q
        side += s
        infos.append(info)
    return Converted(questions, side, infos, dict(skips.counts), cursor)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="margin_bench.longctx.convert_litm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="the lost-in-the-middle data folder (holds qa_data/), kept outside git")
    p.add_argument("--out", type=Path, required=True, help="output folder; refused inside a git checkout")
    p.add_argument("--bundles", type=int, default=4, help="bundles of 10 questions (default 4 = 40 questions)")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)
    if inside_git(args.out):
        raise SystemExit(f"--out {args.out} is inside a git checkout: the converted data stays outside the repo")
    raws = read_raw(args.data / POSITION_FILE)
    done = convert(raws, args.bundles, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "questions.json").write_text(json.dumps(done.questions, ensure_ascii=False), encoding="utf-8")
    settings = {"seed": args.seed, "bundles": args.bundles, "question_suffix": SUFFIX, "min_answer_chars": MIN_ANSWER_CHARS, "session_turns": SESSION_TURNS, "variant": "counterfactual"}
    (args.out / "side.json").write_text(json.dumps({"settings": settings, "report": done.report(), "questions": done.side}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"questions: {len(raws)} read, {done.examined} examined, {len(done.questions)} selected, {sum(done.skipped.values())} skipped")
    for why, count in sorted(done.skipped.items()):
        print(f"  skipped {count}: {why}")
    for info in done.bundles:
        print(f"  {info}")
    for row in done.side[:: max(len(done.side) // 8, 1)][:8]:
        print(f"  {row['original_answer']!r} -> {row['replacement']!r}   ({row['question_id']}, depth {row['depth']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
