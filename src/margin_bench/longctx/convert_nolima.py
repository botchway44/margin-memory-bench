"""NoLiMa end to end: write a LongMemEval-shaped file that `python -m margin_bench.e2e.run` can feed and ask on Margin. For private use: the data, the converted files and every score stay outside git.

Source: the NoLiMa needle sets and shuffled books (Modarressi et al. 2025, Adobe Research Licence, noncommercial research use).

    uv run python -m margin_bench.longctx.convert_nolima --data <nolima folder> --out <folder outside git> [--bundles 2] [--tokens 14000] [--seed 7]

What it writes (all outside git):
    questions.json   LongMemEval-shaped; the questions of a bundle share one `feed_id` (one fed history, each asked on its own copy of the store)
    side.json        per question: the character (= the right answer), the character set, the needle template, hop, depth slot and position; and the run settings. Never fed, never shown to the model.

Bundle: the first `--tokens` x 3.5 characters of one book, cut at spaces into chunks of 900 characters, one chunk per user turn, the assistant says `Noted.`, 10 chunks per session, synthetic dates. Five needles are
planted, each into the chunk that covers its depth: 5 needle templates (distinct template family and test, so no two needles ask about the same thing), each with a character of the template's set that does not occur in the
book text of the bundle. A Latin square over the 5 depth slots (fifths of the text) puts needle i of bundle b into slot (i + b) mod 5. Each needle gives two questions, the one-hop and the two-hop question (a third
`twohop2` question of one template is not used). A needle whose question entities occur in the book text, or whose entity is shared with another needle of the bundle, is skipped and counted.
Nothing in the fed bytes names the benchmark, an id, a depth or the answer's role: only the book text with the planted sentences; `has_answer` (which the feed never writes) marks the needle's chunk.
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
BOOKS = 5
_SLOT = re.compile(r"\{(CHAR|\d+)\}")


class ConvertError(ValueError):
    """The data is not shaped as the converter expects, or the output folder is not allowed."""


@dataclass(frozen=True)
class Case:
    """One needle template with one test: the needle sentence with its entity filled in, the two questions, the character slot still open."""

    template: str  # template id, e.g. the family plus an optional inverted-order variant
    family: str  # the id without the inverted-order suffix
    test: str
    needle: str  # contains {CHAR}
    questions: dict[str, str]  # hop -> question text
    entities: tuple[str, ...]  # what the questions ask about (never the answer)
    characters: tuple[str, ...]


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
            args = [str(a) for a in body["input_args"]]
            asked = [fill(questions[h], args) for h in HOPS]
            entities = tuple(dict.fromkeys(fill(f"{{{i}}}", args) for i in _question_slots(questions)))
            tid = str(entry["id"])
            tests.append(Case(tid, tid.removesuffix("Inv"), str(name), fill(str(entry["needle"]), args), dict(zip(HOPS, asked, strict=True)), entities, characters))
    if len(suffixes) != 1 or not next(iter(suffixes)):
        raise ConvertError(f"{path.name}: the task templates do not share one answer-format suffix")
    return tests, next(iter(suffixes))


def _question_slots(questions: dict[str, str]) -> list[int]:
    return sorted({int(m.group(1)) for h in HOPS for m in _SLOT.finditer(questions[h]) if m.group(1) != "CHAR"})


def words(text: str) -> set[str]:
    return {w.casefold() for w in re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", text)}


def occurs(needle: str, text: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", text, re.IGNORECASE) is not None


def clean(text: str) -> str:
    return " ".join(text.split())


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
    """Latin square: bundle b puts its needle number i at depth slot (i + b) mod 5, so every bundle covers all 5 slots and, across 5 bundles, every needle number visits every slot."""
    return [(i + bundle) % NEEDLES for i in range(NEEDLES)]


def plant(pieces: list[str], needle: str, target: int) -> tuple[list[str], int]:
    """The chunk list with the needle inserted, at a word boundary, in the chunk that covers character offset `target` of the original text, and that chunk's index."""
    start = 0
    for i, piece in enumerate(pieces):
        end = start + len(piece) + 1
        if target < end or i == len(pieces) - 1:
            at = max(target - start, 0)
            space = piece.find(" ", at)
            split = len(piece) if space == -1 else space
            tail = piece[split:].strip()
            planted = f"{piece[:split]} {needle}" + (f" {tail}" if tail else "")
            return [*pieces[:i], planted.strip(), *pieces[i + 1 :]], i
        start = end
    raise ConvertError("empty text")


@dataclass
class Skips:
    counts: Counter[str]

    def note(self, why: str) -> None:
        self.counts[why] += 1


@dataclass(frozen=True)
class Choice:
    test: Case
    character: str


def choose(tests: list[Case], text: str, bundle: int, seed: int, skips: Skips) -> list[Choice]:
    """Five needles for one bundle: distinct (family, test), entities that occur neither in the book text nor in another needle's questions, a character that does not occur in the book text."""
    rng = random.Random(f"{seed}:choose:{bundle}")
    order = list(tests)
    rng.shuffle(order)
    taken: list[Case] = []
    chosen: list[Choice] = []
    used_chars: set[str] = set()
    for t in order:
        if len(chosen) == NEEDLES:
            break
        if any((o.family, o.test) == (t.family, t.test) for o in taken):
            continue
        if any(occurs(e, text) for e in t.entities):
            skips.note("a question entity occurs in the book text")
            continue
        if any(set(map(str.casefold, t.entities)) & set(map(str.casefold, o.entities)) for o in taken):
            skips.note("a question entity is shared with another needle of the bundle")
            continue
        free = [c for c in t.characters if c not in used_chars and c.casefold() not in words(text)]
        if not free:
            skips.note("no character of the set is absent from the book text")
            continue
        char = rng.choice(free)
        used_chars.add(char)
        taken.append(t)
        chosen.append(Choice(t, char))
    if len(chosen) < NEEDLES:
        raise ConvertError(f"bundle {bundle + 1}: only {len(chosen)} usable needles")
    return chosen


def day_name(moment: datetime) -> str:
    return calendar.day_abbr[moment.weekday()]


def stamp(moment: datetime) -> str:
    return f"{moment:%Y/%m/%d} ({day_name(moment)}) {moment:%H:%M}"


def est_tokens(chars: int) -> int:
    return -(-chars * 2 // 7)  # ceil(chars / 3.5)


def build_bundle(number: int, book: str, tests: list[Case], suffix: str, tokens: int, seed: int, skips: Skips) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    text = prefix(book, tokens)
    choices = choose(tests, text, number, seed, skips)
    rng = random.Random(f"{seed}:place:{number}")
    base = cut(text, CHUNK_CHARS)
    slots = slot_order(number)
    offsets = [rng.randint(s * len(text) // NEEDLES, (s + 1) * len(text) // NEEDLES - 1) for s in slots]
    # plant from the back so the chunks before each insertion keep their index; every needle sits in its own fifth, hence its own chunk
    pieces = list(base)
    at_of: dict[int, int] = {}
    for i in sorted(range(NEEDLES), key=lambda k: -offsets[k]):
        pieces, at_of[i] = plant(pieces, fill(choices[i].test.needle, (), choices[i].character), offsets[i])
    if len(set(at_of.values())) != NEEDLES:
        raise ConvertError(f"bundle {number + 1}: two needles landed in one chunk")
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
            questions.append({"question_id": qid, "feed_id": feed_id, "question_type": f"nolima-{hop}", "question": f"{c.test.questions[hop]} {suffix}", "question_date": question_date, "answer": c.character,
                              "haystack_session_ids": ids, "haystack_dates": dates, "haystack_sessions": chats, "answer_session_ids": [ids[at // SESSION_TURNS]]})
            side.append({"question_id": qid, "bundle": feed_id, "template": c.test.template, "test": c.test.test, "hop": hop, "character": c.character, "character_set": list(c.test.characters),
                         "depth_slot": slots[i], "needle_chunk": at, "chunks_in_bundle": len(pieces), "depth": round(at / max(len(pieces) - 1, 1), 3), "book": number % BOOKS + 1})
    chars = sum(len(p) for p in pieces)
    info: dict[str, object] = {"bundle": feed_id, "chunks": len(pieces), "sessions": len(sessions), "tokens_estimate": est_tokens(chars), "needles": NEEDLES, "questions": len(questions)}
    return questions, side, info


def turns_of(piece: str, flag: bool) -> list[dict[str, object]]:
    return [{"role": "user", "content": piece, "has_answer": flag}, {"role": "assistant", "content": "Noted.", "has_answer": False}]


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


def convert(books: list[str], tests: list[Case], suffix: str, bundles: int, tokens: int, seed: int) -> Converted:
    if not books:
        raise ConvertError("no books")
    skips = Skips(Counter())
    questions: list[dict[str, object]] = []
    side: list[dict[str, object]] = []
    infos: list[dict[str, object]] = []
    for number in range(bundles):
        q, s, info = build_bundle(number, books[number % len(books)], tests, suffix, tokens, seed, skips)
        questions += q
        side += s
        infos.append(info)
    return Converted(questions, side, infos, dict(skips.counts), suffix)


def read_books(folder: Path) -> list[str]:
    files = sorted(folder.glob("rand_book_*.txt"))
    if not files:
        raise ConvertError(f"{folder.name}: no rand_book_*.txt files")
    return [f.read_text(encoding="utf-8") for f in files]


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="margin_bench.longctx.convert_nolima", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="the NoLiMa data folder (needlesets/, haystack/), kept outside git")
    p.add_argument("--out", type=Path, required=True, help="output folder; refused inside a git checkout")
    p.add_argument("--bundles", type=int, default=2, help="bundles of 5 needles x 2 questions (default 2 = 20 questions)")
    p.add_argument("--tokens", type=int, default=DEFAULT_TOKENS, help="approximate tokens per bundle (characters / 3.5)")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)
    if inside_git(args.out):
        raise SystemExit(f"--out {args.out} is inside a git checkout: the converted data stays outside the repo")
    tests, suffix = load_set(args.data / NEEDLE_FILE)
    done = convert(read_books(args.data / BOOK_FOLDER), tests, suffix, args.bundles, args.tokens, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "questions.json").write_text(json.dumps(done.questions, ensure_ascii=False), encoding="utf-8")
    settings = {"seed": args.seed, "bundles": args.bundles, "tokens": args.tokens, "answer_suffix": suffix, "chunk_chars": CHUNK_CHARS, "session_turns": SESSION_TURNS, "variant": "nolima", "hops": list(HOPS)}
    (args.out / "side.json").write_text(json.dumps({"settings": settings, "report": done.report(), "questions": done.side}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"bundles: {args.bundles}, questions: {len(done.questions)}, skipped: {sum(done.skipped.values())}")
    for why, count in sorted(done.skipped.items()):
        print(f"  skipped {count}: {why}")
    for info in done.bundles:
        print(f"  {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
