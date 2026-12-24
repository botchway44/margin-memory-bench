"""Lost in the Middle, ORIGINAL variant: the paper's own data, passages, answers and prompts, unchanged (owner, 2026-12-24: "we need it close to the origin data").

Data: the 20-document NaturalQuestions files of Liu et al. 2023 (`nq-open-20_total_documents_gold_at_{0,4,9,14,19}.jsonl.gz`, code MIT, data CC BY-SA) and the oracle file. Nothing is replaced,
screened or filtered: the original questions, ALL accepted answers (the alias list), the original 20 passages in the original order with the gold at the file's position, distractors that
contain the answer included (the paper tolerates them). A question is skipped only when a file has no usable record for it (counted, with the reason).

Two forms, both with the same unchanged data:

    single  FORM A, the main one: each (question, position) is its own small feed, 20 documents as 20 user turns, a per-(question, position) `feed_id`; nothing is shared between questions.
    bundle  FORM B, optional: 10 questions share one feed of about 200 passages (their gold passages at Latin-square depths plus every question's 19 distractors) so that memory and
            compaction matter. The original answers, no replacement.

A document is written exactly as the paper's `get_qa_prompt` writes it: `Document [k](Title: <title>) <text>` (k from 1). The assistant turn is `Noted.`. `has_answer` is on the gold turn only
(for the evidence analysis); the feed bytes carry no id, flag or depth.

The PAPER-STYLE reference arms (outside Margin, one llama-server call each, paper.py) use the paper's two QA templates, read from the public repository at the pinned commit below (read, not run).
The question text Margin is asked is `<NQ question>? Answer in a few words.` in every Margin arm (so a chat model answers short); the paper arms ask the bare NQ question as the paper does.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from .convert_litm import BUNDLE, FIRST_DAY, SESSION_TURNS, SUFFIX, ConvertError, est_tokens, stamp

PAPER_REPO = "https://github.com/nelson-liu/lost-in-the-middle"
PAPER_COMMIT = "29b8a6d042ce29abccee3db1a73171a107d7e6af"
PAPER_FILES = {  # path in the repository -> sha256 of the file as fetched from raw.githubusercontent.com AT PAPER_COMMIT
    "src/lost_in_the_middle/metrics.py": "b2ac7e1c2fac7e1d09aabbeee782bebe4fb74b650b42cb9111b88692e5a2f35e",
    "src/lost_in_the_middle/prompting.py": "c8de5f26e22261ed540e7578ff4ca79b7548aa5b9ddbc33b769afdae494acb26",
    "src/lost_in_the_middle/prompts/qa.prompt": "368a84fe24373cc0a3a789ce5e62e6854994ece138747c93c76f25aafea25411",
    "src/lost_in_the_middle/prompts/closedbook_qa.prompt": "5b75e2b95b1562cdd9a1e8f69a32073eb8966cfa82634bd70b1259daf717193b",
    "scripts/get_qa_responses_from_llama_2.py": "43506abcf9ac0ea7f98a24cef2440485bb4db3c066e6b317a3b8fbe71e53c1f8",
    "scripts/evaluate_qa_responses.py": "fd35118106f02e781143f720c21b71ceeb8e4592e5b440f54f035a8562dd5b63",
}
# The two templates, byte for byte as the files hold them (`get_qa_prompt` and `get_closedbook_qa_prompt` read them with `.rstrip("\n")`, which `fill_*` repeats).
QA_TEMPLATE = "Write a high-quality answer for the given question using only the provided search results (some of which might be irrelevant).\n\n{search_results}\n\nQuestion: {question}\nAnswer:"
CLOSEDBOOK_TEMPLATE = "Question: {question}\nAnswer:\n"
PAPER_MAX_TOKENS = 100  # `--max-new-tokens` default of the paper's get_qa_responses scripts; temperature 0 is their default too
POSITIONS = (0, 4, 9, 14, 19)
FILE = "qa_data/20_total_documents/nq-open-20_total_documents_gold_at_{p}.jsonl.gz"
ORACLE_FILE = "qa_data/nq-open-oracle.jsonl.gz"
DEFAULT_SAMPLE = 300
DOCUMENT = re.compile(r"Document \[\d+\]")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def document_string(index: int, title: str, text: str) -> str:
    """One document as the paper's `get_qa_prompt` writes it (index from 1)."""
    return f"Document [{index}](Title: {title}) {text}"


def fill_qa(question: str, documents: list[str]) -> str:
    """The paper's multi-document QA prompt: `documents` are already `document_string`s, joined by a newline."""
    return QA_TEMPLATE.rstrip("\n").format(question=question, search_results="\n".join(documents))


def fill_closedbook(question: str) -> str:
    return CLOSEDBOOK_TEMPLATE.rstrip("\n").format(question=question)


def bare_question(text: str) -> str:
    """The NQ question as the file holds it: what Margin is asked minus the pre-registered suffix and the question mark the converter added."""
    body = text.removesuffix(SUFFIX)
    return body.removesuffix("?")


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str
    gold: bool


@dataclass(frozen=True)
class Entry:
    """One question of the data: its text, every accepted answer, and the 20 documents at each gold position (the original order)."""

    index: int
    question: str
    answers: tuple[str, ...]
    by_position: dict[int, tuple[Doc, ...]]

    def gold_doc(self) -> Doc:
        return next(d for d in self.by_position[POSITIONS[0]] if d.gold)


def _doc(raw: object, where: str) -> Doc:
    if not isinstance(raw, dict):
        raise ConvertError(f"{where}: a passage must be an object")
    title, text = raw.get("title"), raw.get("text")
    if not isinstance(title, str) or not isinstance(text, str):
        raise ConvertError(f"{where}: a passage needs text 'title' and 'text'")
    ident = raw.get("id")
    gold = raw.get("isgold")
    return Doc(str(ident) if ident is not None else sha256_text(f"{title}\n{text}")[:16], title, text, gold is True or gold == "True")


def read_records(path: Path) -> list[dict[str, object]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def load_entries(data: Path) -> tuple[list[Entry], Counter[str]]:
    """Every question that has a usable record in all five position files, and a count of why the others were skipped. The oracle file is the check on the gold passage."""
    files = {p: read_records(data / FILE.format(p=p)) for p in POSITIONS}
    oracle = read_records(data / ORACLE_FILE)
    skipped: Counter[str] = Counter()
    entries: list[Entry] = []
    count = min(len(rows) for rows in (*files.values(), oracle))
    if len({len(rows) for rows in (*files.values(), oracle)}) != 1:
        skipped["files differ in length (the extra lines of the longer ones are not used)"] += max(len(r) for r in (*files.values(), oracle)) - count
    for index in range(count):
        why = _usable(index, files, oracle[index])
        if isinstance(why, str):
            skipped[why] += 1
            continue
        entries.append(why)
    return entries, skipped


def _usable(index: int, files: dict[int, list[dict[str, object]]], oracle: dict[str, object]) -> Entry | str:
    question = files[POSITIONS[0]][index].get("question")
    answers = files[POSITIONS[0]][index].get("answers")
    if not isinstance(question, str) or not question.strip() or not isinstance(answers, list) or not answers or not all(isinstance(a, str) and a for a in answers):
        return "no question or no accepted answer in the record"
    by_position: dict[int, tuple[Doc, ...]] = {}
    for position, rows in files.items():
        record = rows[index]
        ctxs = record.get("ctxs")
        if record.get("question") != question or record.get("answers") != answers:
            return "the five files disagree on the question or its answers"
        if not isinstance(ctxs, list) or len(ctxs) != 20:
            return "a file does not hold exactly 20 passages"
        docs = tuple(_doc(c, f"line {index}, position {position}") for c in ctxs)
        if [i for i, d in enumerate(docs) if d.gold] != [position]:
            return "the gold passage is not alone at the file's position"
        by_position[position] = docs
    base = {(d.title, d.text) for d in by_position[POSITIONS[0]]}
    if any({(d.title, d.text) for d in docs} != base for docs in by_position.values()):
        return "the five files do not hold the same 20 passages"
    entry = Entry(index, question, tuple(str(a) for a in answers), by_position)
    shown = oracle.get("ctxs")
    if not isinstance(shown, list) or len(shown) != 1 or _doc(shown[0], "oracle").text != entry.gold_doc().text:
        return "the oracle file's passage is not the gold passage"
    return entry


def sample(entries: list[Entry], n: int, seed: int) -> list[Entry]:
    """A seeded sample of `n` questions (all of them when there are fewer), in the file's order."""
    chosen = sorted(random.Random(f"{seed}:litm-original").sample(range(len(entries)), min(n, len(entries))))
    return [entries[i] for i in chosen]


def _turns(content: str, flag: bool) -> list[dict[str, object]]:
    return [{"role": "user", "content": content, "has_answer": flag}, {"role": "assistant", "content": "Noted.", "has_answer": False}]


def asked(entry: Entry) -> str:
    return entry.question.strip().rstrip("?").rstrip() + "?" + SUFFIX


def _feed(feed_id: str, documents: list[str], gold_at: dict[str, int], entries: list[tuple[str, Entry]], extra: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]], int]:
    """The questions.json rows and side rows of one feed. `documents` are the user turns in order; `gold_at` maps a question id to the index of its gold turn."""
    sessions = [documents[i : i + SESSION_TURNS] for i in range(0, len(documents), SESSION_TURNS)]
    ids = [f"s{n + 1:03d}" for n in range(len(sessions))]
    dates = [stamp(FIRST_DAY + timedelta(days=n)) for n in range(len(sessions))]
    question_date = stamp(FIRST_DAY + timedelta(days=len(sessions) + 1))
    rows: list[dict[str, object]] = []
    side: list[dict[str, object]] = []
    for (qid, entry), more in zip(entries, extra):
        flagged = gold_at[qid]
        chats = [[t for k, doc in enumerate(chunk) for t in _turns(doc, n * SESSION_TURNS + k == flagged)] for n, chunk in enumerate(sessions)]
        rows.append({"question_id": qid, "feed_id": feed_id, "question_type": more["type"], "question": asked(entry), "question_date": question_date, "answer": entry.answers[0],
                     "haystack_session_ids": ids, "haystack_dates": dates, "haystack_sessions": chats, "answer_session_ids": [ids[flagged // SESSION_TURNS]]})
        side.append({"question_id": qid, "feed_id": feed_id, "nq_index": entry.index, "answers": list(entry.answers), "gold_title": entry.gold_doc().title, "gold_turn": flagged,
                     "documents": len(documents), **{k: v for k, v in more.items() if k != "type"}})
    return rows, side, est_tokens("x" * sum(len(d) for d in documents))


def single_form(entries: list[Entry]) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    """FORM A: each (question, position) is its own feed of the 20 documents in the file's order."""
    questions: list[dict[str, object]] = []
    side: list[dict[str, object]] = []
    tokens: dict[int, list[int]] = {p: [] for p in POSITIONS}
    for entry in entries:
        for position in POSITIONS:
            docs = entry.by_position[position]
            qid = f"lo-q{entry.index:04d}-p{position:02d}"
            documents = [document_string(k + 1, d.title, d.text) for k, d in enumerate(docs)]
            rows, rside, est = _feed(qid, documents, {qid: position}, [(qid, entry)], [{"type": "nq-single", "position": position, "document_ids": [d.id for d in docs]}])
            questions += rows
            side += rside
            tokens[position].append(est)
    info: dict[str, object] = {"form": "single", "questions": len(entries), "feeds": len(questions), "tokens_estimate_per_position": {p: _mean(t) for p, t in tokens.items()}}
    return questions, side, info


def _mean(values: list[int]) -> dict[str, int]:
    return {"mean": round(sum(values) / len(values)) if values else 0, "max": max(values, default=0)}


def bundle_form(entries: list[Entry], bundles: int, seed: int) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    """FORM B: 10 questions per bundle share one feed. Gold passages at Latin-square depth slots, every question's 19 distractors, the original answers, no replacement and no dropping
    (a passage that appears twice in the bundle is kept once)."""
    need = bundles * BUNDLE
    if len(entries) < need:
        raise ConvertError(f"{len(entries)} usable questions, {need} needed for {bundles} bundles")
    order = list(entries)
    random.Random(f"{seed}:bundle-select").shuffle(order)
    questions: list[dict[str, object]] = []
    side: list[dict[str, object]] = []
    infos: list[dict[str, object]] = []
    for number in range(bundles):
        group = order[number * BUNDLE : (number + 1) * BUNDLE]
        feed_id = f"lo-b{number + 1:02d}"
        golds = [e.gold_doc() for e in group]
        seen = {(g.title, g.text) for g in golds}
        negatives: list[Doc] = []
        repeated = 0
        for e in group:
            for d in e.by_position[POSITIONS[0]]:
                if d.gold:
                    continue
                if (d.title, d.text) in seen:
                    repeated += 1
                    continue
                seen.add((d.title, d.text))
                negatives.append(d)
        rng = random.Random(f"{seed}:bundle:{number}")
        rng.shuffle(negatives)
        total = len(negatives) + len(group)
        slots = [(i + number) % BUNDLE for i in range(BUNDLE)]
        where = {i: rng.randint(slot * total // BUNDLE, (slot + 1) * total // BUNDLE - 1) for i, slot in enumerate(slots)}
        gold_at = {position: i for i, position in where.items()}
        rest = iter(negatives)
        docs = [golds[gold_at[p]] if p in gold_at else next(rest) for p in range(total)]
        documents = [document_string(k + 1, d.title, d.text) for k, d in enumerate(docs)]
        ids = [(f"{feed_id}-q{i + 1:02d}", e) for i, e in enumerate(group)]
        rows, rside, est = _feed(feed_id, documents, {qid: where[i] for i, (qid, _e) in enumerate(ids)}, ids,
                                 [{"type": "nq-bundle", "depth_slot": slots[i], "gold_position": where[i], "depth": round(where[i] / max(total - 1, 1), 3), "passages_in_bundle": total} for i in range(len(ids))])
        questions += rows
        side += rside
        infos.append({"bundle": feed_id, "passages": total, "distractors_repeated_once": repeated, "tokens_estimate": est})
    return questions, side, {"form": "bundle", "bundles": infos, "questions": len(questions)}


def pin() -> dict[str, object]:
    """What side.json records about the paper's repository: the commit and the sha256 of every file read."""
    return {"repo": PAPER_REPO, "commit": PAPER_COMMIT, "files": dict(PAPER_FILES), "max_new_tokens": PAPER_MAX_TOKENS, "temperature": 0}
