"""Lost in the Middle, COUNTERFACTUAL variant: write a LongMemEval-shaped file that `python -m margin_bench.e2e.run` can feed and ask on Margin.

Source: the 20-document NaturalQuestions files of Liu et al. 2023 (MIT code, data CC BY-SA 4.0; see README). Each question has one gold passage and 19 hard negatives.

    uv run python -m margin_bench.longctx.convert_litm --data <lost-in-the-middle folder> --out <folder outside git> [--bundles 4] [--seed 7]

What it writes (all outside git):
    questions.json   LongMemEval-shaped; the 10 questions of a bundle share one `feed_id` (one fed history, each asked on its own copy of the store)
    side.json        per question: the original answer, the REPLACEMENT (= the right answer), the rule, the depth slot; and the run settings. Never fed, never shown to the model.

Counterfactual gold: in each question's gold passage the gold answer string is replaced, everywhere it occurs, by a different value of the same type and size drawn by a seeded rule from the gold answers of other questions of that type. Only four question types are covered: when / what year (a four-digit year),
how many (digits), who (2-3 capitalised alphabetic words) and where (1-2 of them); every other question is skipped. Per bundle the default quota is 4 who, 4 year and 2 where questions (`--quota`): famous people are easy for the model to know, so no type may fill a bundle. How-many questions are NOT represented (only 11 count answers exist in the pool; most are words or under 3 characters). A who answer must not be an organisation, a where answer must not look like a person, and a who answer next to a gendered pronoun is skipped (the replacement's gender is unknown); a year is replaced by a year within 15 of it that keeps its rank among the passage's other years (1800-2018). A distinctive word of the original (4+ letters, the surname of a who answer) in the question's own negatives skips the question, and is dropped from every negative of the bundle. A question is also skipped when part of the original (another accepted answer, a word of it, a substring) would survive in the gold passage. The right answer is then what the passage now says, which the model cannot know from training, so no
screening of "known" questions is needed. A question whose answer does not occur verbatim in its gold passage is skipped and counted.

Bundle: the gold passages of 10 questions, at 10 different depths (a Latin square over the 10 depth slots), plus every question's 19 hard negatives, in a seeded shuffle. A negative that contains
any answer of the bundle (original or replacement) is dropped. One passage per user turn (`Document (Title: <t>)` and the text), the assistant says `Noted.`; 10 passages per session; synthetic dates.
Nothing in the fed bytes names the benchmark, an id, a depth or the gold: only the passages, and `has_answer` (which the feed never writes) marks the gold turn.
"""

from __future__ import annotations

import argparse
import calendar
import gzip
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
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


_WH = re.compile(r"\b(what year|which year|how many|how much|whom|whose|who|when|where|what|which|how|why)\b", re.IGNORECASE)
_YEAR = re.compile(r"(1\d|20)\d\d")
STOPWORDS = frozenset(["the", "and", "from", "with", "that", "this", "were", "have", "into", "over", "upon", "than", "then", "when", "what", "where", "which", "their", "there", "about", "after", "before", "also", "been", "being", "only", "some", "such"])
KINDS = ("year", "count", "who", "where")  # the only question types the variant covers: when / what year, how many, who, where


def question_kind(question: str) -> str | None:
    """The type of the question by its first interrogative: when and what year -> year; how many -> count; who -> who; where -> where; anything else None (not covered)."""
    found = _WH.search(question)
    word = found.group(1).lower() if found else ""
    return {"what year": "year", "which year": "year", "when": "year", "how many": "count", "who": "who", "whom": "who", "where": "where"}.get(word)


def words_of(answer: str) -> list[str]:
    return answer.split()


def fits(kind: str, answer: str) -> bool:
    """May this answer stand in a question of this type? year: a four-digit year; count: digits only; who: 2-3 capitalised purely alphabetic words; where: 1-2 of them."""
    if kind == "year":
        return _YEAR.fullmatch(answer) is not None
    if kind == "count":
        return answer.isascii() and answer.isdigit()
    words = words_of(answer)
    if not all(w.isalpha() and w[:1].isupper() for w in words):
        return False
    return 2 <= len(words) <= 3 if kind == "who" else 1 <= len(words) <= 2


def size(kind: str, answer: str) -> int:
    """What 'about the same length' means: digits for a count, words for a name or place (a year has one size)."""
    return len(answer) if kind == "count" else 1 if kind == "year" else len(words_of(answer))


ORG_WORDS = frozenset(
    ["inc", "corp", "corporation", "company", "co", "ltd", "llc", "pictures", "studios", "studio", "university", "college", "school", "resorts", "resort", "international", "cardinal", "cardinals", "team", "club", "fc", "united", "association", "league", "society", "institute", "foundation", "records", "entertainment", "airlines", "motors", "bank", "group", "stadium", "hospital", "museum", "church"]
)
GENDERED = re.compile(r"\b(he|she|his|her|hers|him|himself|herself)\b", re.IGNORECASE)
YEAR_IN_TEXT = re.compile(r"(?<!\d)(1[89]\d\d|20\d\d)(?!\d)")
YEAR_SPAN, YEAR_FIRST, YEAR_LAST = 15, 1800, 2018  # a replacement year: within 15 of the original, never before 1800 or after 2018
DEFAULT_QUOTA = {"who": 4, "year": 4, "where": 2}  # per bundle; how-many questions are not represented (see the module docstring)


@dataclass(frozen=True)
class Rules:
    """What the owner can steer: the per-bundle quota of each question type, and answers (original or replacement, any case) that must never be used."""

    quota: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_QUOTA))
    excluded: frozenset[str] = frozenset()


def has_org_word(answer: str) -> bool:
    return any(w.lower().strip(".,") in ORG_WORDS for w in answer.split())


def distinctive(original: str, kind: str, question: str) -> tuple[str, ...]:
    """The words of the original that identify it on their own: every word of 4+ letters that is not a stopword and not in the question; for a who answer at least the surname (the last word)."""
    words = [w for w in re.findall(r"\w+", original) if len(w) >= 4 and w.lower() not in STOPWORDS and not occurs(w, question)]
    last = re.findall(r"\w+", original)[-1:] if kind == "who" else []
    if last and len(last[0]) >= 3 and last[0].lower() not in STOPWORDS and not occurs(last[0], question) and last[0] not in words:
        words.append(last[0])
    return tuple(words)


def sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+", text)


def next_to_pronoun(text: str, original: str) -> bool:
    """Does a sentence that holds the original, or the one after it, hold a gendered pronoun? (A replacement of the other gender would contradict it.)"""
    parts = sentences(text)
    return any(occurs(original, part) and any(GENDERED.search(q) for q in parts[i : i + 2]) for i, part in enumerate(parts))


def year_candidates(raw: Raw, original: str) -> list[str]:
    """Years within +-15 of the original, 1800-2018, that keep the original's rank among the OTHER years of the gold passage (the earliest stays the earliest, the latest the latest, one in the middle stays between the same two)."""
    others = sorted({int(y) for y in YEAR_IN_TEXT.findall(f"{raw.gold[0]}\n{raw.gold[1]}") if y != original})
    here = int(original)
    below, above = sum(1 for y in others if y < here), sum(1 for y in others if y > here)
    out = []
    for year in range(max(here - YEAR_SPAN, YEAR_FIRST), min(here + YEAR_SPAN, YEAR_LAST) + 1):
        if year != here and year not in others and sum(1 for y in others if y < year) == below and sum(1 for y in others if y > year) == above:
            out.append(str(year))
    return out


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
    kind: str
    distinct: tuple[str, ...] = ()  # words of the original that must appear nowhere else in the bundle

    @property
    def text(self) -> str:
        """The question as asked."""
        return self.raw.question

    def replaced_gold(self) -> tuple[str, str]:
        return self.raw.gold[0], replace_everywhere(self.raw.gold[1], self.original, self.replacement)


def passage_text(passage: tuple[str, str]) -> str:
    return f"{passage[0]}\n{passage[1]}"


def choose_replacement(raw: Raw, original: str, kind: str, pool: dict[str, list[str]], taken: Sequence[Picked], seed: int, rules: Rules = Rules()) -> tuple[str, str] | None:
    """A different value of the same type and about the same size, by a seeded draw from the gold answers of other questions of that type. Never equal to, inside or containing the original; never
    occurring in the question's own 20 passages, in the replaced gold passage (title and text) of a question already in the bundle, in any question text of the bundle, or in another replacement."""
    if kind == "year":
        candidates = year_candidates(raw, original)
    else:
        candidates = [a for a in pool[kind] if a.casefold() != original.casefold() and abs(size(kind, a) - size(kind, original)) <= 1]
    candidates = [a for a in candidates if a.casefold() not in rules.excluded]
    random.Random(f"{seed}:{raw.index}").shuffle(candidates)
    own = [passage_text(raw.gold), *(passage_text(p) for p in raw.negatives)]
    others = [passage_text(p.replaced_gold()) for p in taken]
    texts = [raw.question, *(p.text for p in taken)]
    for candidate in candidates[:TRIES]:
        low, orig = candidate.casefold(), original.casefold()
        if low in orig or orig in low:
            continue
        if any(occurs(candidate, t) for t in (*own, *others, *texts)):
            continue
        if any(low in p.replacement.casefold() or p.replacement.casefold() in low or low == p.original.casefold() for p in taken):
            continue
        how = f"a year within {YEAR_SPAN} of the original that keeps its rank among the passage's other years" if kind == "year" else f"same type ({kind}) and size, drawn from the gold answers of other {kind} questions"
        return candidate, f"{how}, seed {seed}"
    return None


def replace_everywhere(text: str, original: str, replacement: str) -> str:
    return pattern(original).sub(lambda _m: replacement, text)


@dataclass
class Skips:
    counts: Counter[str]

    def note(self, why: str) -> None:
        self.counts[why] += 1


def looks_like_person(answer: str, first_names: set[str]) -> bool:
    words = answer.split()
    return len(words) >= 2 and words[0].casefold() in first_names


def eligible_pool(raws: list[Raw]) -> dict[str, list[str]]:
    pool: dict[str, list[str]] = {k: [] for k in KINDS}
    seen: set[str] = set()
    for raw in raws:
        kind, answer = question_kind(raw.question), gold_answer(raw)
        if kind is not None and answer is not None and len(answer) >= MIN_ANSWER_CHARS and fits(kind, answer) and answer.casefold() not in seen:
            seen.add(answer.casefold())
            pool[kind].append(answer)
    names = {a.split()[0].casefold() for a in pool["who"] if not has_org_word(a)}  # first names, as the who answers show them
    pool["who"] = [a for a in pool["who"] if not has_org_word(a)]
    pool["where"] = [a for a in pool["where"] if not has_org_word(a) and not looks_like_person(a, names)]
    return pool


def survivors(raw: Raw, original: str, replacement: str, kind: str = "who") -> list[str]:
    """What of the original is still in the replaced gold passage (title and text): another accepted answer, a word of the original of 4+ letters (not a stopword, not in the question, not part of the
    replacement), or the original as a plain substring (which catches '1990s')."""
    title, text = raw.gold[0], replace_everywhere(raw.gold[1], original, replacement)
    both = f"{title}\n{text}"
    left = [f"alias {a!r}" for a in raw.answers if a.casefold() != original.casefold() and occurs(a, both)]
    words = dict.fromkeys([*(w for w in re.findall(r"\w+", original) if len(w) >= 4 and w.lower() not in STOPWORDS and not occurs(w, raw.question)), *distinctive(original, kind, raw.question)])
    for word in words:
        if not occurs(word, replacement) and occurs(word, both):
            left.append(f"word {word!r}")
    if original.casefold() in both.casefold():
        left.append("the original as a substring")
    return left


def try_pick(raw: Raw, taken: list[Picked], pool: dict[str, list[str]], seed: int, skips: Skips, rules: Rules = Rules()) -> Picked | None:
    kind = question_kind(raw.question)
    if kind is None:
        skips.note("question type not covered (only who / when / where; how-many is not represented)")
        return None
    if sum(1 for p in taken if p.kind == kind) >= rules.quota.get(kind, 0):
        skips.note("the bundle already holds its quota of this question type")
        return None
    answer = gold_answer(raw)
    if answer is None:
        skips.note("answer not verbatim in the gold passage")
        return None
    if len(answer) < MIN_ANSWER_CHARS:
        skips.note(f"answer shorter than {MIN_ANSWER_CHARS} characters")
        return None
    if not fits(kind, answer):
        skips.note(f"answer does not fit a {kind} question")
        return None
    if answer.casefold() in rules.excluded:
        skips.note("answer vetoed by the exclude list")
        return None
    if kind in ("who", "where") and has_org_word(answer):
        skips.note("answer is an organisation")
        return None
    if kind == "where" and looks_like_person(answer, {a.split()[0].casefold() for a in pool["who"]}):
        skips.note("a where answer that looks like a person")
        return None
    if occurs(answer, raw.gold[0]):
        skips.note("answer also in the gold passage title")
        return None
    if kind == "who" and next_to_pronoun(raw.gold[1], answer):
        skips.note("a gendered pronoun sits next to the answer")
        return None
    distinct = distinctive(answer, kind, raw.question) if kind in ("who", "where") else ()
    if any(occurs(w, passage_text(n)) for n in raw.negatives for w in distinct):
        skips.note("a distinctive word of the original is in the question's own negatives")
        return None
    mine = passage_text(raw.gold)
    for p in taken:
        theirs = passage_text(p.replaced_gold())
        if raw.gold == p.raw.gold or answer.casefold() == p.original.casefold() or occurs(answer, theirs) or occurs(p.original, mine) or occurs(p.replacement, mine) or occurs(answer, p.text) or occurs(p.original, raw.question) or occurs(p.replacement, raw.question) \
                or any(occurs(w, theirs) for w in distinct) or any(occurs(w, mine) for w in p.distinct):
            skips.note("answer conflicts with another gold passage or question of the bundle")
            return None
    chosen = choose_replacement(raw, answer, kind, pool, taken, seed, rules)
    if chosen is None:
        skips.note("no usable replacement")
        return None
    left = survivors(raw, answer, chosen[0], kind)
    if left:
        skips.note("part of the original survives in the gold passage")
        return None
    return Picked(raw, answer, chosen[0], chosen[1], kind, distinct)


def context_of(p: Picked) -> str:
    """The sentence of the replaced gold passage that holds the replacement (for a person to check that it still reads right)."""
    return next((part for part in sentences(clean(p.replaced_gold()[1])) if occurs(p.replacement, part)), "")


def slot_order(bundle: int) -> list[int]:
    """Latin square: bundle b puts its question number i at depth slot (i + b) mod 10, so every bundle covers all 10 slots and, across 10 bundles, every question number visits every slot."""
    return [(i + bundle) % BUNDLE for i in range(BUNDLE)]


def layout(picked: list[Picked], bundle: int, seed: int) -> tuple[list[tuple[str, str]], list[int], int, int]:
    """The shuffled passage list, the index of each question's gold passage in it, and how many negatives were dropped (answer inside) or repeated (duplicates)."""
    answers = [a for p in picked for a in (p.original, p.replacement)]
    words = [w for p in picked for w in p.distinct]  # surnames and other words that identify an original: gone from every negative too
    words += [last for p in picked if p.kind == "who" for last in re.findall(r"\w+", p.replacement)[-1:] if len(last) >= 4]  # and the replacement's surname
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
            if any(occurs(a, passage_text(passage)) for a in (*answers, *words)):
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
        side.append({"question_id": qid, "bundle": feed_id, "nq_index": p.raw.index, "original_answer": p.original, "replacement": p.replacement, "rule": p.rule, "kind": p.kind,
                     "context": context_of(p), "depth_slot": slot_order(number)[i], "gold_position": positions[i], "passages_in_bundle": total, "depth": round(positions[i] / max(total - 1, 1), 3)})
    chars = sum(len(passage_text(p)) for p in order)
    info: dict[str, object] = {"bundle": feed_id, "passages": total, "negatives_dropped_answer_inside": dropped, "negatives_repeated": repeated, "kinds": dict(Counter(p.kind for p in picked)), "sessions": len(sessions), "tokens_estimate": est_tokens("x" * chars)}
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
        return {"selected": len(self.questions), "kinds": dict(Counter(str(r["kind"]) for r in self.side)), "examined": self.examined, "skipped_total": sum(self.skipped.values()), "skipped": self.skipped, "bundles": self.bundles}


def convert(raws: list[Raw], bundles: int, seed: int, rules: Rules = Rules()) -> Converted:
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
            found = try_pick(raws[order[cursor]], picked, pool, seed, skips, rules)
            cursor += 1
            if found is not None:
                picked.append(found)
        q, s, info = build_bundle(number, picked, seed)
        questions += q
        side += s
        infos.append(info)
    return Converted(questions, side, infos, dict(skips.counts), cursor)


def main_original(args: argparse.Namespace) -> int:
    from . import litm_original as orig

    if inside_git(args.out):
        raise SystemExit(f"--out {args.out} is inside a git checkout: the converted data stays outside the repo")
    entries, skipped = orig.load_entries(args.data)
    chosen = orig.sample(entries, args.sample, args.seed) if args.form == "single" else entries
    questions, side, info = orig.single_form(chosen) if args.form == "single" else orig.bundle_form(chosen, args.bundles, args.seed)
    sums = {orig.FILE.format(p=pos): hashlib.sha256((args.data / orig.FILE.format(p=pos)).read_bytes()).hexdigest() for pos in orig.POSITIONS}
    sums[orig.ORACLE_FILE] = hashlib.sha256((args.data / orig.ORACLE_FILE).read_bytes()).hexdigest()
    settings = {"variant": "original", "form": args.form, "seed": args.seed, "sample": args.sample if args.form == "single" else None, "bundles": args.bundles if args.form == "bundle" else None,
                "positions": list(orig.POSITIONS), "question_suffix": SUFFIX, "session_turns": SESSION_TURNS, "data_sha256": sums, "paper": orig.pin()}
    from margin_bench.e2e.score import normalise

    # an alias that normalises to nothing matches ANY response, in the paper too: counted, never dropped
    def empty(es: list[orig.Entry]) -> list[int]:
        return sorted(e.index for e in es if any(not normalise(a) for a in e.answers))

    report: dict[str, object] = {"usable_questions": len(entries), "skipped": dict(skipped), "skipped_total": sum(skipped.values()), "selected_questions": len(chosen),
                                 "questions_with_an_alias_that_normalises_to_nothing": {"in_data": empty(entries), "in_sample": empty(chosen)}, **info}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "questions.json").write_text(json.dumps(questions, ensure_ascii=False), encoding="utf-8")
    (args.out / "side.json").write_text(json.dumps({"settings": settings, "report": report, "questions": side}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"original variant, form {args.form}: {len(entries)} usable questions, {sum(skipped.values())} skipped, {len(chosen)} sampled, {len(questions)} feeds/questions written")
    for why, count in sorted(skipped.items()):
        print(f"  skipped {count}: {why}")
    print(f"  {json.dumps(info)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="margin_bench.longctx.convert_litm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="the lost-in-the-middle data folder (holds qa_data/), kept outside git")
    p.add_argument("--out", type=Path, required=True, help="output folder; refused inside a git checkout")
    p.add_argument("--variant", choices=("original", "counterfactual"), default="original", help="original (default, the main experiment): the paper's data unchanged; counterfactual: the gold answer replaced inside the gold passage")
    p.add_argument("--form", choices=("single", "bundle"), default="single", help="original variant only. single: each (question, gold position) is its own feed of the 20 documents; bundle: 10 questions share one feed of about 200 passages")
    p.add_argument("--sample", type=int, default=300, help="original variant: questions drawn (seeded) from the 2,655; each is used at all 5 gold positions in the single form")
    p.add_argument("--bundles", type=int, default=4, help="bundles of 10 questions (default 4 = 40 questions); the bundle form of the original variant and the counterfactual variant")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--quota", default=",".join(f"{k}={v}" for k, v in DEFAULT_QUOTA.items()), help="questions of each type per bundle, e.g. who=4,year=4,where=2 (must add up to 10)")
    p.add_argument("--list", action="store_true", help="print every selected question (original -> replacement | question | the sentence around the replacement), not 8")
    p.add_argument("--exclude-answers", type=Path, help="a text file, one answer per line (original or replacement, any case): a question with such an original is skipped, such a value is never used as a replacement")
    args = p.parse_args(argv)
    if args.variant == "original":
        return main_original(args)
    quota = {k: int(v) for k, v in (item.split("=") for item in args.quota.split(",") if item)}
    if sum(quota.values()) != BUNDLE or not set(quota) <= set(KINDS):
        raise SystemExit(f"--quota must name question types of {KINDS} and add up to {BUNDLE}, got {quota}")
    excluded = frozenset(line.strip().casefold() for line in args.exclude_answers.read_text(encoding="utf-8").splitlines() if line.strip()) if args.exclude_answers else frozenset()
    rules = Rules(quota, excluded)
    if inside_git(args.out):
        raise SystemExit(f"--out {args.out} is inside a git checkout: the converted data stays outside the repo")
    raws = read_raw(args.data / POSITION_FILE)
    done = convert(raws, args.bundles, args.seed, rules)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "questions.json").write_text(json.dumps(done.questions, ensure_ascii=False), encoding="utf-8")
    settings = {"seed": args.seed, "bundles": args.bundles, "question_suffix": SUFFIX, "min_answer_chars": MIN_ANSWER_CHARS, "session_turns": SESSION_TURNS, "variant": "counterfactual", "quota": quota, "exclude_answers_file": args.exclude_answers.name if args.exclude_answers else None, "excluded_answers": sorted(excluded)}
    (args.out / "side.json").write_text(json.dumps({"settings": settings, "report": done.report(), "questions": done.side}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"questions: {len(raws)} read, {done.examined} examined, {len(done.questions)} selected, {sum(done.skipped.values())} skipped")
    for why, count in sorted(done.skipped.items()):
        print(f"  skipped {count}: {why}")
    for info in done.bundles:
        print(f"  {info}")
    asked = {str(q["question_id"]): str(q["question"]) for q in done.questions}
    for row in done.side if args.list else done.side[:: max(len(done.side) // 8, 1)][:8]:
        print(f"  {row['question_id']} [{row['kind']}] {row['original_answer']!r} -> {row['replacement']!r} | {asked[str(row['question_id'])]} | {row['context']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
