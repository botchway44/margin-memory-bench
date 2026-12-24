"""NoLiMa end to end: write a LongMemEval-shaped file that `python -m margin_bench.e2e.run` can feed and ask on Margin. For private use: the data, the converted files and every score stay outside git.

Source: the NoLiMa needle sets and shuffled books (Modarressi et al. 2025, Adobe Research Licence, noncommercial research use).

    uv run python -m margin_bench.longctx.convert_nolima --data <nolima folder> --conflicts <conflicts.json> --out <folder outside git> [--bundles 2] [--tokens 14000] [--seed 7]

What it writes (all outside git):
    questions.json   LongMemEval-shaped; the questions of a bundle share one `feed_id` (one fed history, each asked on its own copy of the store)
    side.json        per question: the character (= the right answer), the character set, the needle template, hop, the asked entity, depth and position; and the run settings. Never fed, never shown to the model.

Bundle: the first `--tokens` x 3.5 characters of one book. Five needles are planted into the text, each at the end of a sentence inside its depth slot (a fifth of the text), and the planted text is then cut at spaces
into chunks of at most 900 characters (a needle is never split), one chunk per user turn, the assistant says `Noted.`, 10 chunks per session, synthetic dates. The depth slot of needle i of bundle b is (i + b) mod 5: every
bundle covers all 5 slots; which template sits in which slot is a seeded draw, not balanced. Each needle gives two questions, the one-hop and the two-hop question (a third `twohop2` question of one template is not used).

One fact per bundle, so that no question has a second correct answer. A needle is skipped, and counted, when (a) its (template family, test) is already in the bundle (a family and its inverted-order twin are one fact),
(b) the `--conflicts` file puts it in a group with a needle already there (templates or tests that imply each other, e.g. nested places), (c) one needle's arguments occur in another's arguments or needle sentence,
(d) a question entity or an argument of the needle occurs in the book text, or (e) no character of the set is absent from the book text. When a bundle is built, `second_answers` counts for every question the needles of the
bundle whose fact also answers it; the converter refuses to write unless every count is 1.

`--conflicts` is a JSON file kept beside the data: {"families": [[family, family, ...]], "tests": [[[family, test], [family, test], ...]]}; at most one needle per group per bundle. It is needed because whether one place
contains another cannot be read from the strings.
"""

from __future__ import annotations

import argparse
import calendar
import json
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

CHUNK_CHARS = 900
SESSION_TURNS = 10
NEEDLES = 5  # needles per bundle = depth slots
HOPS = ("onehop", "twohop")
CHARS_PER_TOKEN = 3.5  # the app's estimate, as for the other converters
DEFAULT_TOKENS = 14000  # about 14K tokens per bundle: a 16K window compacts a little, a 32K window not at all
FIRST_DAY = datetime(2024, 3, 1, 9, 0, tzinfo=UTC)
NEEDLE_FILE = "needlesets/needle_set.json"
BOOK_FOLDER = "haystack/rand_shuffle"
ATTEMPTS = 60  # placements tried per bundle before giving up
ATOM = "\x00"  # stands for a space inside a needle while the text is cut, so a needle is never split
_SLOT = re.compile(r"\{(CHAR|\d+)\}")
_SENTENCE_END = re.compile(r"[.!?][\"'”’)]*(?=\s)")
_LEADING = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)


class ConvertError(ValueError):
    """The data is not shaped as the converter expects, or the output folder is not allowed."""


@dataclass(frozen=True)
class Case:
    """One needle template with one test: the needle sentence with its arguments filled in, the two questions, the character slot still open."""

    template: str  # template id, e.g. the family plus an optional inverted-order variant
    family: str  # the id without the inverted-order suffix
    test: str
    needle: str  # contains {CHAR}
    questions: dict[str, str]  # hop -> question text
    asked: dict[str, str]  # hop -> the entity its question asks about (never the answer)
    args: tuple[str, ...]  # every argument of the test
    characters: tuple[str, ...]

    @property
    def entities(self) -> tuple[str, ...]:
        return tuple(self.asked.values())

    @property
    def key(self) -> tuple[str, str]:
        return (self.family, self.test)


@dataclass(frozen=True)
class Conflicts:
    """Groups of needles of which a bundle may hold at most one."""

    families: tuple[frozenset[str], ...] = ()
    tests: tuple[frozenset[tuple[str, str]], ...] = ()

    def clash(self, a: tuple[str, str], b: tuple[str, str]) -> bool:
        return any(a[0] in g and b[0] in g for g in self.families) or any(a in g and b in g for g in self.tests)


def load_conflicts(path: Path, tests: Sequence[Case]) -> Conflicts:
    data = json.loads(path.read_text(encoding="utf-8"))
    families = {t.family for t in tests}
    keys = {t.key for t in tests}
    out_families = tuple(frozenset(str(f) for f in group) for group in data.get("families", []))
    out_tests = tuple(frozenset((str(k[0]), str(k[1])) for k in group) for group in data.get("tests", []))
    for group in out_families:
        if not group <= families:
            raise ConvertError(f"{path.name}: {len(group - families)} family id(s) not in the needle set")
    for test_group in out_tests:
        if not test_group <= keys:
            raise ConvertError(f"{path.name}: {len(test_group - keys)} test(s) not in the needle set")
    return Conflicts(out_families, out_tests)


def fill(text: str, args: Sequence[str], char: str | None = None) -> str:
    def sub(m: re.Match[str]) -> str:
        key = m.group(1)
        if key == "CHAR":
            return char if char is not None else m.group(0)
        index = int(key)
        if not 1 <= index <= len(args):
            raise ConvertError(f"placeholder {{{key}}} has no argument")
        return args[index - 1]

    return _SLOT.sub(sub, text)


def load_set(path: Path) -> tuple[list[Case], str]:
    """Every (template, test) that has both a one-hop and a two-hop question, and the answer-format suffix shared by all task templates (the text after the question slot)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ConvertError(f"{path.name}: expected a non-empty list of needle templates")
    suffixes: set[str] = set()
    tests: list[Case] = []
    for entry in data:
        task = str(entry["task_template"])
        if "{question}" not in task:
            raise ConvertError(f"{path.name}: template {entry.get('id')!r} has no {{question}} slot")
        suffixes.add(task.split("{question}", 1)[1].strip())
        questions = {str(k): str(v) for k, v in entry["questions"].items()}
        if not all(h in questions for h in HOPS) or "{CHAR}" not in str(entry["needle"]):
            continue
        characters = tuple(str(c) for c in entry["character_set"])
        for name, body in entry["tests"].items():
            args = tuple(str(a) for a in body["input_args"])
            tid = str(entry["id"])
            asked = {h: fill(_entity_slot(questions[h]), args) for h in HOPS}
            tests.append(Case(tid, tid.removesuffix("Inv"), str(name), fill(str(entry["needle"]), args), {h: fill(questions[h], args) for h in HOPS}, asked, args, characters))
    if len(suffixes) != 1 or not next(iter(suffixes)):
        raise ConvertError(f"{path.name}: the task templates do not share one answer-format suffix")
    return tests, next(iter(suffixes))


def _entity_slot(question: str) -> str:
    slots = [m.group(0) for m in _SLOT.finditer(question) if m.group(1) != "CHAR"]
    if len(slots) != 1:
        raise ConvertError("a question must ask about exactly one argument")
    return slots[0]


def core(entity: str) -> str:
    """The entity without a leading article and without surrounding quotes, for matching in text."""
    return _LEADING.sub("", entity.strip().strip("'\"‘’“”").strip())


def occurs(needle: str, text: str) -> bool:
    """The phrase as whole words, any case: `Alma` is found in `Alma's`, not in `Almanac`; leading articles and quotes of the phrase are ignored."""
    phrase = core(needle)
    return bool(phrase) and re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, re.IGNORECASE) is not None


def cut(text: str, chunk_chars: int) -> list[str]:
    """The text cut at spaces into pieces of at most chunk_chars characters (a single longer word is cut)."""
    out: list[str] = []
    piece: list[str] = []
    length = 0
    for word in text.split():
        word = word[:chunk_chars]
        if piece and length + 1 + len(word) > chunk_chars:
            out.append(" ".join(piece))
            piece, length = [], 0
        length += len(word) + (1 if piece else 0)
        piece.append(word)
    if piece:
        out.append(" ".join(piece))
    return out


def prefix(book: str, tokens: int) -> str:
    """The first tokens x 3.5 characters of the book, whitespace normalised, cut at a word."""
    chars = int(tokens * CHARS_PER_TOKEN)
    return " ".join(book[: chars + 40].split())[:chars].rsplit(" ", 1)[0]


def slot_order(bundle: int) -> list[int]:
    """Bundle b puts its needle number i at depth slot (i + b) mod 5: every bundle covers all 5 slots, and across 5 bundles every needle number visits every slot (the templates are a seeded draw, not balanced)."""
    return [(i + bundle) % NEEDLES for i in range(NEEDLES)]


def sentence_end(text: str, low: int, high: int, target: int) -> int | None:
    """The index just after the sentence end nearest to `target` inside text[low:high], looking forward first, then back; None when the slot holds no sentence end."""
    ends = [low + m.end() for m in _SENTENCE_END.finditer(text[low:high])]
    after = [e for e in ends if e >= target]
    before = [e for e in ends if e < target]
    return after[0] if after else before[-1] if before else None


def plant_all(text: str, needles: Sequence[str], slots: Sequence[int], rng: random.Random) -> tuple[list[str], list[int], list[int]]:
    """Plant every needle at the end of a sentence in its slot, then cut. Returns the chunks, each needle's chunk index, and each needle's DRAWN character offset. Redraws when two needles
    land in one chunk or a slot has no sentence end; raises ConvertError after ATTEMPTS draws."""
    total = len(text)
    for _ in range(ATTEMPTS):
        drawn = [rng.randint(s * total // NEEDLES, (s + 1) * total // NEEDLES - 1) for s in slots]
        spots = [sentence_end(text, s * total // NEEDLES, (s + 1) * total // NEEDLES, d) for s, d in zip(slots, drawn, strict=True)]
        if any(x is None for x in spots):
            continue
        planted = text
        for i in sorted(range(len(needles)), key=lambda k: -(spots[k] or 0)):  # from the back, so earlier positions stay valid
            at = spots[i] or 0
            planted = planted[:at] + " " + needles[i].replace(" ", ATOM) + planted[at:]
        chunks = cut(planted, CHUNK_CHARS)
        where = [[k for k, c in enumerate(chunks) if n.replace(" ", ATOM) in c] for n in needles]
        if all(len(w) == 1 for w in where) and len({w[0] for w in where}) == len(needles):
            return [c.replace(ATOM, " ") for c in chunks], [w[0] for w in where], drawn
    raise ConvertError("no placement of the needles puts each into its own chunk at a sentence end")


@dataclass
class Skips:
    counts: Counter[str]

    def note(self, why: str) -> None:
        self.counts[why] += 1


@dataclass(frozen=True)
class Choice:
    test: Case
    character: str


def related(a: Case, b: Case) -> bool:
    """Is an argument of one needle named in the other's arguments or sentence?"""
    return any(occurs(x, b.needle) or occurs(x, " ".join(b.args)) for x in a.args) or any(occurs(x, a.needle) or occurs(x, " ".join(a.args)) for x in b.args)


def choose(tests: list[Case], text: str, bundle: int, seed: int, skips: Skips, conflicts: Conflicts | None = None) -> list[Choice]:
    """Five needles for one bundle that cannot answer each other's questions, with arguments and characters that do not occur in the book text."""
    conflicts = conflicts or Conflicts()
    rng = random.Random(f"{seed}:choose:{bundle}")
    order = list(tests)
    rng.shuffle(order)
    taken: list[Case] = []
    chosen: list[Choice] = []
    for t in order:
        if len(chosen) == NEEDLES:
            break
        if any(o.key == t.key for o in taken):
            skips.note("the same fact (template family and test) is already in the bundle")
            continue
        if any(conflicts.clash(o.key, t.key) for o in taken):
            skips.note("the conflicts file puts it in a group with a needle of the bundle")
            continue
        if any(related(o, t) for o in taken):
            skips.note("an argument is shared with another needle of the bundle")
            continue
        if any(occurs(x, text) for x in t.args):
            skips.note("a question entity or an argument occurs in the book text")
            continue
        free = [c for c in t.characters if c not in {x.character for x in chosen} and not occurs(c, text)]
        if not free:
            skips.note("no character of the set is absent from the book text")
            continue
        taken.append(t)
        chosen.append(Choice(t, rng.choice(free)))
    if len(chosen) < NEEDLES:
        raise ConvertError(f"bundle {bundle + 1}: only {len(chosen)} usable needles")
    return chosen


def answers(needle: dict[str, object], question: dict[str, object], conflicts: Conflicts) -> bool:
    """Does the needle of side row `needle` also answer the question of side row `question`? Its own needle does; so does a needle that names the asked entity, or that the conflicts file groups with it."""
    mine = (str(question["family"]), str(question["test"]))
    theirs = (str(needle["family"]), str(needle["test"]))
    if mine == theirs or conflicts.clash(mine, theirs):
        return True
    asked = str(question["asked"])
    raw_args = needle["args"]
    return occurs(asked, str(needle["needle"])) or any(occurs(asked, str(a)) for a in (raw_args if isinstance(raw_args, list) else []))


def second_answers(side: Sequence[dict[str, object]], conflicts: Conflicts) -> dict[str, int]:
    """question id -> how many needles of its bundle answer it. Must be 1 for every question."""
    out: dict[str, int] = {}
    for row in side:
        needles = {(r["family"], r["test"]): r for r in side if r["bundle"] == row["bundle"]}.values()
        out[str(row["question_id"])] = sum(1 for other in needles if answers(other, row, conflicts))
    return out


def day_name(moment: datetime) -> str:
    return calendar.day_abbr[moment.weekday()]


def stamp(moment: datetime) -> str:
    return f"{moment:%Y/%m/%d} ({day_name(moment)}) {moment:%H:%M}"


def est_tokens(chars: int) -> int:
    return -(-chars * 2 // 7)  # ceil(chars / 3.5)


def turns_of(piece: str, flag: bool) -> list[dict[str, object]]:
    return [{"role": "user", "content": piece, "has_answer": flag}, {"role": "assistant", "content": "Noted.", "has_answer": False}]


def build_bundle(
    number: int, book: str, book_number: int, tests: list[Case], suffix: str, tokens: int, seed: int, skips: Skips, conflicts: Conflicts
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    text = prefix(book, tokens)
    choices = choose(tests, text, number, seed, skips, conflicts)
    slots = slot_order(number)
    pieces, at_of, drawn = plant_all(text, [fill(c.test.needle, (), c.character) for c in choices], slots, random.Random(f"{seed}:place:{number}"))
    sessions = [pieces[i : i + SESSION_TURNS] for i in range(0, len(pieces), SESSION_TURNS)]
    ids = [f"s{n + 1:03d}" for n in range(len(sessions))]
    dates = [stamp(FIRST_DAY + timedelta(days=n)) for n in range(len(sessions))]
    question_date = stamp(FIRST_DAY + timedelta(days=len(sessions) + 1))
    feed_id = f"nl-b{number + 1:02d}"
    questions: list[dict[str, object]] = []
    side: list[dict[str, object]] = []
    for i, c in enumerate(choices):
        at = at_of[i]
        for hop in HOPS:
            qid = f"{feed_id}-n{i + 1}-{'1' if hop == 'onehop' else '2'}"
            chats = [[t for k, piece in enumerate(chunk) for t in turns_of(piece, n * SESSION_TURNS + k == at)] for n, chunk in enumerate(sessions)]
            questions.append(
                {
                    "question_id": qid,
                    "feed_id": feed_id,
                    "question_type": f"nolima-{hop}",
                    "question": f"{c.test.questions[hop]} {suffix}",
                    "question_date": question_date,
                    "answer": c.character,
                    "haystack_session_ids": ids,
                    "haystack_dates": dates,
                    "haystack_sessions": chats,
                    "answer_session_ids": [ids[at // SESSION_TURNS]],
                }
            )
            side.append(
                {
                    "question_id": qid,
                    "bundle": feed_id,
                    "template": c.test.template,
                    "family": c.test.family,
                    "test": c.test.test,
                    "hop": hop,
                    "asked": c.test.asked[hop],
                    "args": list(c.test.args),
                    "needle": fill(c.test.needle, (), c.character),
                    "character": c.character,
                    "character_set": list(c.test.characters),
                    "depth_slot": slots[i],
                    "needle_chunk": at,
                    "chunks_in_bundle": len(pieces),
                    "depth": round(drawn[i] / len(text), 3),  # the drawn character offset over the text length (the needle then moves to a sentence end)
                    "depth_chunk": round(at / max(len(pieces) - 1, 1), 3),
                    "book": book_number,
                }
            )
    info: dict[str, object] = {
        "bundle": feed_id,
        "chunks": len(pieces),
        "sessions": len(sessions),
        "tokens_estimate": est_tokens(sum(len(p) for p in pieces)),
        "needles": NEEDLES,
        "questions": len(questions),
        "chunks_over_limit": sum(1 for p in pieces if len(p) > CHUNK_CHARS),
    }
    return questions, side, info


def inside_git(path: Path) -> bool:
    folder = path.expanduser().resolve()
    return any((p / ".git").exists() for p in [folder, *folder.parents])


@dataclass(frozen=True)
class Converted:
    questions: list[dict[str, object]]
    side: list[dict[str, object]]
    bundles: list[dict[str, object]]
    skipped: dict[str, int]
    suffix: str

    def report(self) -> dict[str, object]:
        return {"selected": len(self.questions), "skipped_total": sum(self.skipped.values()), "skipped": self.skipped, "bundles": self.bundles}


def convert(books: list[str], tests: list[Case], suffix: str, bundles: int, tokens: int, seed: int, conflicts: Conflicts | None = None) -> Converted:
    if not books:
        raise ConvertError("no books")
    conflicts = conflicts or Conflicts()
    skips = Skips(Counter())
    questions: list[dict[str, object]] = []
    side: list[dict[str, object]] = []
    infos: list[dict[str, object]] = []
    for number in range(bundles):
        q, s, info = build_bundle(number, books[number % len(books)], number % len(books) + 1, tests, suffix, tokens, seed, skips, conflicts)
        questions += q
        side += s
        infos.append(info)
    bad = {qid: n for qid, n in second_answers(side, conflicts).items() if n != 1}
    if bad:
        raise ConvertError(f"{len(bad)} question(s) have a second correct answer in their bundle")
    return Converted(questions, side, infos, dict(skips.counts), suffix)


def read_books(folder: Path) -> list[str]:
    files = sorted(folder.glob("rand_book_*.txt"))
    if not files:
        raise ConvertError(f"{folder.name}: no rand_book_*.txt files")
    return [f.read_text(encoding="utf-8") for f in files]


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="margin_bench.longctx.convert_nolima", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="the NoLiMa data folder (needlesets/, haystack/), kept outside git")
    p.add_argument("--conflicts", type=Path, required=True, help="JSON file of needle groups that imply each other (see the module help); kept outside git")
    p.add_argument("--out", type=Path, required=True, help="output folder; refused inside a git checkout")
    p.add_argument("--bundles", type=int, default=2, help="bundles of 5 needles x 2 questions (default 2 = 20 questions)")
    p.add_argument("--tokens", type=int, default=DEFAULT_TOKENS, help="approximate tokens per bundle (characters / 3.5)")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)
    if inside_git(args.out):
        raise SystemExit(f"--out {args.out} is inside a git checkout: the converted data stays outside the repo")
    if inside_git(args.conflicts):
        raise SystemExit(f"--conflicts {args.conflicts} is inside a git checkout: keep it beside the data")
    tests, suffix = load_set(args.data / NEEDLE_FILE)
    conflicts = load_conflicts(args.conflicts, tests)
    done = convert(read_books(args.data / BOOK_FOLDER), tests, suffix, args.bundles, args.tokens, args.seed, conflicts)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "questions.json").write_text(json.dumps(done.questions, ensure_ascii=False), encoding="utf-8")
    settings = {
        "seed": args.seed,
        "bundles": args.bundles,
        "tokens": args.tokens,
        "answer_suffix": suffix,
        "chunk_chars": CHUNK_CHARS,
        "session_turns": SESSION_TURNS,
        "variant": "nolima",
        "hops": list(HOPS),
    }
    (args.out / "side.json").write_text(json.dumps({"settings": settings, "report": done.report(), "questions": done.side}, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = second_answers(done.side, conflicts)
    print(f"bundles: {args.bundles}, questions: {len(done.questions)}, skipped: {sum(done.skipped.values())}")
    for why, count in sorted(done.skipped.items()):
        print(f"  skipped {count}: {why}")
    for info in done.bundles:
        print(f"  {info}")
    print(f"  answering needles per question: min {min(counts.values())}, max {max(counts.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
