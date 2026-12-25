"""Lost in the Middle, ORIGINAL variant: the data unchanged, the two forms, the paper-style arms and the paper's metric. Offline, on invented data shaped like the paper's files."""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Self

import pytest

from margin_bench.e2e import feed, paper, score
from margin_bench.e2e.cli import MarginCli
from margin_bench.e2e.procs import ProcessManager
from margin_bench.e2e.results import ConfigMismatch, Key, ResultStore
from margin_bench.e2e.runner import Context
from margin_bench.e2e.servers import ServerSpec, start_servers
from margin_bench.longctx import convert_litm as conv
from margin_bench.longctx import litm_original as orig
from margin_bench.retrieval.longmemeval import Question, parse

from .fakecli_helpers import drive

N = 24


def passage(q: int, k: int) -> dict[str, object]:
    if k == 7:  # the same passage is a distractor of every question: a bundle keeps it once
        return {"id": "shared", "title": "Shared title", "text": "A passage that every question's distractors share.", "score": "1.0", "hasanswer": False, "original_retrieval_index": k, "isgold": False}
    text = f"Passage {k} of question {q}: filler about weather."
    if k == 3:
        text += f" Somebody said the answer might be Ansa{q}x, but that is not it."  # a distractor that holds the answer: the paper keeps it
    return {"id": f"{q * 100 + k}", "title": f"Title {q}-{k}", "text": text, "score": "1.0", "hasanswer": k == 3, "original_retrieval_index": k, "isgold": False}


def gold(q: int) -> dict[str, object]:
    return {"id": f"{q * 100 + 99}", "title": f"Gold {q}", "text": f"The thing asked in question {q} is Ansa{q}x, as everyone knows.", "score": "2.0", "hasanswer": True, "original_retrieval_index": 0, "isgold": True}


def ctxs(q: int, position: int) -> list[dict[str, object]]:
    docs = [passage(q, k) for k in range(19)]
    docs.insert(position, gold(q))
    return docs


def record(q: int, position: int) -> dict[str, object]:
    return {"question": f"what is thing number {q}", "answers": [f"Ansa{q}x", f"The Ansa{q}"], "ctxs": ctxs(q, position), "nq_annotated_gold": {}}


def write_data(folder: Path, n: int = N, damage: dict[tuple[int, str], dict[str, object]] | None = None) -> Path:
    base = folder / "qa_data"
    (base / "20_total_documents").mkdir(parents=True)
    damage = damage or {}

    def out(path: Path, rows: list[dict[str, object]]) -> None:
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

    for position in orig.POSITIONS:
        out(base / "20_total_documents" / f"nq-open-20_total_documents_gold_at_{position}.jsonl.gz", [{**record(q, position), **damage.get((q, str(position)), {})} for q in range(n)])
    out(base / "nq-open-oracle.jsonl.gz", [{**record(q, 0), "ctxs": [gold(q)], **damage.get((q, "oracle"), {})} for q in range(n)])
    return folder


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_data(tmp_path_factory.mktemp("d"))


def questions_of(rows: list[dict[str, object]]) -> list[Question]:
    return parse(json.dumps(rows))


def test_the_two_templates_are_the_papers_files_byte_for_byte() -> None:
    assert orig.sha256_text(orig.QA_TEMPLATE) == orig.PAPER_FILES["src/lost_in_the_middle/prompts/qa.prompt"]
    assert orig.sha256_text(orig.CLOSEDBOOK_TEMPLATE) == orig.PAPER_FILES["src/lost_in_the_middle/prompts/closedbook_qa.prompt"]
    assert len(orig.PAPER_COMMIT) == 40 and all(len(v) == 64 for v in orig.PAPER_FILES.values())


def test_the_prompts_are_filled_as_the_papers_get_qa_prompt_does() -> None:
    docs = [orig.document_string(1, "A", "first text"), orig.document_string(2, "B", "second text")]
    assert docs[0] == "Document [1](Title: A) first text"
    assert orig.fill_qa("who is it", docs) == ("Write a high-quality answer for the given question using only the provided search results (some of which might be irrelevant).\n\n"
                                               "Document [1](Title: A) first text\nDocument [2](Title: B) second text\n\nQuestion: who is it\nAnswer:")
    assert orig.fill_closedbook("who is it") == "Question: who is it\nAnswer:"
    assert orig.fill_qa("q {x}", ["Document [1](Title: {y}) {z}"]).endswith("Question: q {x}\nAnswer:")  # braces in the data are data, not template fields


def test_every_question_with_a_usable_record_is_loaded_and_nothing_is_changed(data: Path) -> None:
    entries, skipped = orig.load_entries(data)
    assert len(entries) == N and not skipped
    e = entries[5]
    assert e.answers == ("Ansa5x", "The Ansa5") and e.question == "what is thing number 5"
    for position in orig.POSITIONS:
        docs = e.by_position[position]
        assert len(docs) == 20 and docs[position].gold and [d.gold for d in docs].count(True) == 1 and docs[position].title == "Gold 5"
        assert [d.text for d in docs if not d.gold] == [str(passage(5, k)["text"]) for k in range(19)]  # the original order, the original text, the distractor with the answer included


def test_a_question_with_no_usable_record_is_skipped_and_counted(tmp_path: Path) -> None:
    no_gold = [{**d, "isgold": False} for d in ctxs(1, 9)]  # the right twenty passages, none flagged as the gold
    swapped = [{**d, "text": "A different distractor."} if i == 5 else d for i, d in enumerate(ctxs(5, 14))]  # one passage differs from the other files
    damage: dict[tuple[int, str], dict[str, object]] = {
        (1, "9"): {"ctxs": no_gold},  # no gold at its position
        (2, "4"): {"answers": []},  # a file with no answer
        (3, "oracle"): {"ctxs": [passage(3, 0)]},  # the oracle's passage is not the gold passage
        (4, "14"): {"ctxs": [passage(4, k) for k in range(19)]},  # 19 passages
        (5, "14"): {"ctxs": swapped},
    }
    entries, skipped = orig.load_entries(write_data(tmp_path, damage=damage))
    assert len(entries) == N - 5 and sum(skipped.values()) == 5 and len(skipped) == 5
    assert {e.index for e in entries}.isdisjoint({1, 2, 3, 4, 5})


def test_the_single_form_makes_five_own_feeds_per_question_with_the_files_documents(data: Path) -> None:
    entries, _ = orig.load_entries(data)
    rows, side, info = orig.single_form(entries[:3])
    qs = questions_of(rows)
    assert len(qs) == 15 and {q.feed_id for q in qs} == {q.id for q in qs} and len(side) == 15  # nothing is shared
    assert Counter(r["position"] for r in side) == Counter({p: 3 for p in orig.POSITIONS})
    for q, e in zip(qs, [e for e in entries[:3] for _ in orig.POSITIONS]):
        position = int(q.id[-2:])
        users = [t for s in q.sessions for t in s.turns if t.role == "user"]
        assert [t.content for t in users] == [orig.document_string(k + 1, d.title, d.text) for k, d in enumerate(e.by_position[position])]  # the file's order, the text unchanged
        assert [i for i, t in enumerate(users) if t.has_answer] == [position] and q.gold and q.text == f"{e.question}? Answer in a few words."
        assert all(t.content == "Noted." for s in q.sessions for t in s.turns if t.role == "assistant")
    first = next(r for r in side if r["position"] == 9)
    assert first["answers"] == ["Ansa0x", "The Ansa0"] and len(json.loads(json.dumps(first))["document_ids"]) == 20 and set(json.loads(json.dumps(info))["tokens_estimate_per_position"]) == {str(p) for p in orig.POSITIONS}


def test_the_feed_bytes_of_the_single_form_hold_no_id_flag_or_position_word(data: Path) -> None:
    entries, _ = orig.load_entries(data)
    rows, side, _ = orig.single_form(entries[:2])
    for q, row in zip(questions_of(rows), side):
        text = "".join(feed.mode1(q).files.values())
        for word in ("has_answer", "isgold", "lo-q", str(row["feed_id"]), "gold at", "position", "benchmark"):
            assert word not in text, word
        assert q.sessions[0].turns[0].content in text


def test_a_per_question_feed_id_gives_each_feed_its_own_neutral_name(data: Path) -> None:
    entries, _ = orig.load_entries(data)
    qs = questions_of(orig.single_form(entries[:2])[0])
    assert len({feed.mode1(q).question_chat for q in qs}) == 10


def test_the_sample_is_seeded_covers_five_positions_and_clamps(data: Path) -> None:
    entries, _ = orig.load_entries(data)
    a, b, c = orig.sample(entries, 10, 7), orig.sample(entries, 10, 7), orig.sample(entries, 10, 8)
    assert [e.index for e in a] == [e.index for e in b] and [e.index for e in a] != [e.index for e in c] and len(a) == 10
    assert len(orig.sample(entries, 300, 7)) == N  # default 300 is more than invented data holds: all of it
    rows, _side, _ = orig.single_form(a)
    assert len(rows) == 50


def test_the_bundle_form_keeps_the_original_answers_and_every_distractor(data: Path) -> None:
    entries, _ = orig.load_entries(data)
    rows, side, info = orig.bundle_form(entries, 2, 7)
    qs = questions_of(rows)
    assert len(qs) == 20 and {q.feed_id for q in qs} == {"lo-b01", "lo-b02"} and info["questions"] == 20
    assert [b["distractors_repeated_once"] for b in json.loads(json.dumps(info))["bundles"]] == [9, 9]
    for fid in ("lo-b01", "lo-b02"):
        group = [q for q in qs if q.feed_id == fid]
        assert len(group) == 10 and len({"".join(feed.mode1(q).files.values()) for q in group}) == 1
        users = [t.content for s in group[0].sessions for t in s.turns if t.role == "user"]
        assert [u.split("]")[0] for u in users] == [f"Document [{k + 1}" for k in range(len(users))] and len(users) == 10 + 10 * 18 + 1 and users.count(next(u for u in users if 'Shared title' in u)) == 1
        slots = sorted(int(str(r["depth_slot"])) for r in side if r["feed_id"] == fid)
        assert slots == list(range(10))
        for q in group:
            gold_turns = [t.content for s in q.sessions for t in s.turns if t.has_answer]
            assert len(gold_turns) == 1 and q.answer in gold_turns[0]  # the ORIGINAL answer is in the gold passage: nothing replaced
            n = q.answer[4:-1]
            assert any(f"Ansa{n}x, but that is not it" in u for u in users)  # the distractor that holds the answer was not dropped
    assert all(r["answers"] == [f"Ansa{r['nq_index']}x", f"The Ansa{r['nq_index']}"] for r in side)


def test_a_bundle_needs_enough_questions(data: Path) -> None:
    entries, _ = orig.load_entries(data)
    with pytest.raises(conv.ConvertError, match="needed for 3 bundles"):
        orig.bundle_form(entries, 3, 7)


def test_the_converter_main_writes_the_original_variant_and_pins_the_papers_files(data: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert conv.main(["--data", str(data), "--out", str(tmp_path / "o"), "--sample", "5"]) == 0  # the default variant is the original one, the default form single
    side = json.loads((tmp_path / "o" / "side.json").read_text(encoding="utf-8"))
    settings = side["settings"]
    assert settings["variant"] == "original" and settings["form"] == "single" and settings["positions"] == [0, 4, 9, 14, 19] and settings["sample"] == 5
    assert settings["paper"]["commit"] == orig.PAPER_COMMIT and settings["paper"]["files"] == orig.PAPER_FILES and len(settings["data_sha256"]) == 6
    assert side["report"]["selected_questions"] == 5 and len(side["questions"]) == 25
    assert "original variant, form single" in capsys.readouterr().out
    assert conv.main(["--data", str(data), "--out", str(tmp_path / "b"), "--form", "bundle", "--bundles", "2"]) == 0
    assert json.loads((tmp_path / "b" / "side.json").read_text(encoding="utf-8"))["report"]["bundles"][0]["bundle"] == "lo-b01"
    (tmp_path / "git" / ".git").mkdir(parents=True)
    with pytest.raises(SystemExit, match="inside a git checkout"):
        conv.main(["--data", str(data), "--out", str(tmp_path / "git" / "out")])


def test_the_dataset_label_says_original(data: Path, tmp_path: Path) -> None:
    from margin_bench.e2e import provenance

    assert conv.main(["--data", str(data), "--out", str(tmp_path / "o"), "--sample", "2"]) == 0
    assert provenance.dataset_source(tmp_path / "o" / "questions.json") == provenance.LITM_ORIGINAL_SOURCE and "unchanged" in provenance.LITM_ORIGINAL_SOURCE


def test_the_bare_question_is_what_the_file_holds(data: Path) -> None:
    entries, _ = orig.load_entries(data)
    for q, e in zip(questions_of(orig.single_form(entries[:2])[0]), [e for e in entries[:2] for _ in orig.POSITIONS]):
        assert orig.bare_question(q.text) == e.question


@pytest.fixture
def single(data: Path) -> list[Question]:
    entries, _ = orig.load_entries(data)
    return questions_of(orig.single_form(entries[:2])[0])


def test_the_paper_arms_build_the_papers_prompts_from_the_fed_documents(single: list[Question], data: Path) -> None:
    entries, _ = orig.load_entries(data)
    q = single[2]  # question 0 at position 9
    docs = entries[0].by_position[9]
    every = [orig.document_string(k + 1, d.title, d.text) for k, d in enumerate(docs)]
    assert paper.prompt_for(q, "paper-full") == orig.fill_qa("what is thing number 0", every)  # all 20, in the file's order, the bare question
    assert paper.prompt_for(q, "paper-closedbook") == "Question: what is thing number 0\nAnswer:"
    assert paper.prompt_for(q, "paper-oracle") == orig.fill_qa("what is thing number 0", [orig.document_string(1, "Gold 0", str(gold(0)["text"]))])  # the gold passage alone, as Document [1]
    assert "Gold 0" not in paper.prompt_for(q, "paper-closedbook") and paper.prompt_for(q, "paper-full").count("Document [") == 20


def test_the_longmemeval_prompt_is_unchanged_and_the_new_arms_refuse_a_longmemeval_question() -> None:
    from margin_bench.e2e.testing import paper_question

    question = paper_question()
    assert paper.prompt_for(question, "paper-oracle") == paper.prompt(question)
    with pytest.raises(Exception, match="only for Lost in the Middle"):
        paper.prompt_for(question, "paper-closedbook")


def run_arm(tmp_path: Path, question: Question, arm: str, answer: str, paper_max_tokens: int | None = None) -> tuple[dict[str, object], dict[str, object]]:
    work = tmp_path / f"work-{arm}"
    script = tmp_path / f"script-{arm}.json"
    script.write_text(json.dumps({"summary": "unused", "questions": {paper.prompt_for(question, arm): [["say", answer]]}}), encoding="utf-8")
    with ProcessManager(work / "logs") as procs:
        servers = start_servers(procs, ServerSpec("fake", script), 16384, work / "logs" / "servers")
        ctx = Context(MarginCli(Path("not-used.js"), procs), procs, ResultStore(work), work, "run-1", "cfg", {"kind": "test"}, False, paper_max_tokens=paper_max_tokens)
        paper.run_question(ctx, question, 16384, servers, arm)
    got = ResultStore(work).read(Key(question.id, 1, 16384, arm, False))
    body = json.loads(next((work / "logs").glob("servers/chat-requests.jsonl")).read_text(encoding="utf-8").splitlines()[0])
    return got, body


@pytest.mark.parametrize("arm", ["paper-closedbook", "paper-oracle", "paper-full"])
def test_each_paper_arm_makes_one_call_with_the_papers_prompt_and_limit(tmp_path: Path, single: list[Question], arm: str) -> None:
    got, body = run_arm(tmp_path, single[0], arm, "  Ansa0x  ")
    assert got["answer"] == "Ansa0x" and got["arm"] == arm and got["mode"] == 1 and got["exit"] == "done" and got["qtype"] == "nq-single"
    assert body["messages"] == [{"role": "user", "content": paper.prompt_for(single[0], arm)}] and body["temperature"] == 0 and body["max_tokens"] == 4096 and "tools" not in body
    assert "max_tokens 4096" in str(got["notes"]) and "Lost in the Middle" in str(got["notes"]) and got["finish_reason"] == "stop"


def test_the_paper_answer_limit_can_be_raised_for_a_thinking_model(tmp_path: Path, single: list[Question]) -> None:
    got, body = run_arm(tmp_path, single[0], "paper-full", "x", 900)
    assert body["max_tokens"] == 900 and "max_tokens 900" in str(got["notes"])


def test_the_paper_arms_run_through_the_runner_and_resume(tmp_path: Path, data: Path, capsys: pytest.CaptureFixture[str]) -> None:
    entries, _ = orig.load_entries(data)
    rows, _side, _ = orig.single_form(entries[:1])
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(rows[:2]), encoding="utf-8")  # positions 0 and 4
    args = ["--mode", "1", "--window", "16384", "--arm", "paper-closedbook", "--arm", "paper-full", "--arm", "paper-oracle"]
    assert drive(tmp_path, path, *args) == 0
    assert len(list((tmp_path / "work" / "results").rglob("*.json"))) == 4  # paper-full twice; closed book and oracle once (the position-0 id)
    capsys.readouterr()
    assert drive(tmp_path, path, *args, "--dry-run") == 0
    assert capsys.readouterr().out.splitlines()[0] == "4 runs, 4 finished, 0 to do"
    with pytest.raises(ConfigMismatch):  # another answer limit is another configuration: a resume under it is refused, not silently mixed
        drive(tmp_path, path, *args, "--paper-max-tokens", "64")


@pytest.mark.parametrize(
    ("response", "answers", "right"),
    [  # expected values were produced by running the paper's own `best_subspan_em` (pinned commit) on each case
        ("The answer is Wilhelm Conrad Röntgen.", ["Wilhelm Conrad Röntgen"], True),
        ("It was the 1901 prize", ["1901", "1902"], True),
        ("Röntgen", ["Wilhelm Conrad Röntgen"], False),
        ("an apple, a day!", ["the Apple a day"], True),
        ("U.S.A.", ["USA"], True),
        ("", ["x"], False),
        ("Nothing here", ["It", "zzz"], False),
        ("It's O'Neil's", ["Oneils"], True),
        ("  Many   spaces  here ", ["many spaces"], True),
        ("The The", ["the"], True),  # an answer that normalises to nothing matches anything: the paper's reading
        ("another", ["an"], True),  # a substring, as in the paper
        ("Ünïcode and CAFÉ", ["café"], True),
    ],
)
def test_the_scorer_gives_the_papers_best_subspan_em(response: str, answers: list[str], right: bool) -> None:
    assert score.paper_em(response, answers) is right


def test_the_papers_metric_counts_any_alias_and_cuts_the_thinking(tmp_path: Path) -> None:
    assert score.paper_em("<think>the answer is Zed</think>Bob", ["Zed", "Alice"]) is False and score.paper_em("<think>x</think>It is alice.", ["Zed", "Alice"]) is True
    q = questions_of(orig.single_form(orig.load_entries(write_data(tmp_path / "d"))[0][:1])[0])[0]
    got = score.verdict(q, "I think it is The Ansa0.", "", ["Ansa0x", "The Ansa0"])
    assert got["official"] is True and got["right_answer"] == "Ansa0x | The Ansa0" and "said_original" not in str(got["flags"])
    assert score.verdict(q, "no idea", "", ["Ansa0x"])["flags"] == ["refusal"]


def test_score_main_reads_the_alias_lists_from_side_json(tmp_path: Path, data: Path) -> None:
    out = tmp_path / "o"
    assert conv.main(["--data", str(data), "--out", str(out), "--sample", "2"]) == 0
    qs = parse((out / "questions.json").read_text(encoding="utf-8"))
    from .test_run import fake_result

    store = ResultStore(tmp_path / "work")
    rows = json.loads((out / "side.json").read_text(encoding="utf-8"))["questions"]
    alias = {r["question_id"]: r["answers"][1] for r in rows}  # the SECOND accepted answer: only the alias list scores it right
    for q, said in zip(qs[:2], [f"It is {alias[qs[0].id]}", "Banana"]):
        key = Key(q.id, 1, 16384, "paper-full", False)
        store.write(key, fake_result(key, said))
    assert score.main(["--work", str(tmp_path / "work"), "--questions", str(out / "questions.json")]) == 0
    verdicts = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "work" / "judged").rglob("*.json")}
    assert sorted(v["official"] for v in verdicts.values()) == [False, True]
    assert all(v["metric"] == "best_subspan_em" for v in verdicts.values())


def test_only_the_first_line_of_the_answer_is_scored_as_the_papers_evaluation_does() -> None:
    assert score.paper_em("Bob\nZed", ["Zed"]) is False and score.paper_any_line("Bob\nZed", ["Zed"]) is True  # a later line is a diagnostic, never the score
    assert score.paper_em("Zed\nthe long story", ["Zed"]) is True and score.paper_em("  \nZed", ["Zed"]) is True  # the paper strips the completion first, so leading blank lines do not hide the answer
    assert score.paper_em("<think>Bob\nZed</think>\nZed is it\nmore", ["Zed"]) is True and score.paper_em("<think>Zed</think>Bob\nZed", ["Zed"]) is False
    q = questions_of([{"question_id": "x", "question_type": "nq-single", "question": "q? Answer in a few words.", "question_date": "2024/01/01 (Mon) 09:00", "answer": "Zed", "haystack_session_ids": ["s"],
                       "haystack_dates": ["2024/01/01 (Mon) 09:00"], "haystack_sessions": [[]], "answer_session_ids": ["s"]}])[0]
    got = score.verdict(q, "Bob\nZed", "", ["Zed"])
    assert got["official"] is False and got["any_line"] is True and got["strict"] is False


class FakeReply:
    def __init__(self, body: dict[str, object]) -> None:
        self.body = json.dumps(body).encode()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def served(monkeypatch: pytest.MonkeyPatch, content: str, finish: str, usage: dict[str, object], thinking: str = "") -> None:
    reply = {"choices": [{"message": {"role": "assistant", "content": content, "reasoning_content": thinking}, "finish_reason": finish}], "usage": usage}
    monkeypatch.setattr(paper.urllib.request, "urlopen", lambda *_a, **_k: FakeReply(reply))


def ran(tmp_path: Path, question: Question) -> dict[str, object]:
    from margin_bench.e2e.servers import Servers

    work = tmp_path / "work"
    with ProcessManager(work / "logs") as procs:
        ctx = Context(MarginCli(Path("not-used.js"), procs), procs, ResultStore(work), work, "run-1", "cfg", {"kind": "test"}, False)
        paper.run_question(ctx, question, 16384, Servers("x", "http://127.0.0.1:9", 16384, ()), "paper-full")
    return ResultStore(work).read(Key(question.id, 1, 16384, "paper-full", False))


def test_the_finish_reason_and_the_thinking_are_recorded_and_a_length_stop_is_flagged(tmp_path: Path, single: list[Question], monkeypatch: pytest.MonkeyPatch, data: Path) -> None:
    served(monkeypatch, "", "length", {"prompt_tokens": 4000, "completion_tokens": 4096, "completion_tokens_details": {"reasoning_tokens": 4090}}, "x" * 700)
    got = ran(tmp_path, single[0])
    assert got["finish_reason"] == "length" and got["exit"] == "length" and got["reasoning_tokens"] == 4090 and got["answer"] == "" and "finish_reason length" in str(got["notes"])
    out = tmp_path / "o"
    assert conv.main(["--data", str(data), "--out", str(out), "--sample", "1"]) == 0
    qs = parse((out / "questions.json").read_text(encoding="utf-8"))
    store = ResultStore(tmp_path / "w2")
    from .test_run import fake_result

    key = Key(qs[0].id, 1, 16384, "paper-full", False)
    result = fake_result(key, "")
    result.finish_reason = "length"
    store.write(key, result)
    assert score.main(["--work", str(tmp_path / "w2"), "--questions", str(out / "questions.json")]) == 0
    verdict = json.loads(next((tmp_path / "w2" / "judged").rglob("*.json")).read_text(encoding="utf-8"))
    assert "finish_reason length" in verdict["flags"] and verdict["official"] is False


def test_the_reasoning_tokens_are_estimated_from_the_thinking_when_the_server_reports_none(tmp_path: Path, single: list[Question], monkeypatch: pytest.MonkeyPatch) -> None:
    served(monkeypatch, "Ansa0x", "stop", {"prompt_tokens": 10, "completion_tokens": 30}, "t" * 350)
    got = ran(tmp_path, single[0])
    assert got["finish_reason"] == "stop" and got["exit"] == "done" and got["reasoning_tokens"] == 100 and "finish_reason length" not in str(got["notes"])


def lit_questions(tmp_path: Path, data: Path, count: int = 2) -> Path:
    entries, _ = orig.load_entries(data)
    rows, _side, _ = orig.single_form(entries[:1])
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(rows[:count]), encoding="utf-8")
    return path


def test_a_paper_arm_that_fails_twice_drops_only_itself_not_margin_or_floor(tmp_path: Path, data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    path = lit_questions(tmp_path, data)

    def broken(*_a: object, **_k: object) -> paper.Reply:
        raise OSError("the server went away")

    monkeypatch.setattr(paper, "ask", broken)
    args = ["--mode", "1", "--window", "16384", "--arm", "margin", "--arm", "paper-full"]
    assert drive(tmp_path, path, *args, "--order", "reverse") == 0  # reverse: the paper arm runs BEFORE margin and fails first
    work = tmp_path / "work"
    ids = [q["question_id"] for q in json.loads(path.read_text(encoding="utf-8"))]
    assert all(ResultStore(work).done(Key(i, 1, 16384, "margin", False)) for i in ids)  # margin ran for both questions
    assert not list((work / "results").rglob("paper-full/*.json")) and len(list((work / "failed").rglob("paper-full/*.json"))) == 2
    capsys.readouterr()
    assert drive(tmp_path, path, *args, "--dry-run") == 0
    assert capsys.readouterr().out.splitlines()[0] == "4 runs, 2 finished, 0 to do, 2 dropped (failed twice; --retry-failed runs them again)"


def test_a_failed_margin_arm_does_not_stop_the_paper_arm(tmp_path: Path, data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = lit_questions(tmp_path, data, 1)
    ids = [q["question_id"] for q in json.loads(path.read_text(encoding="utf-8"))]
    ResultStore(tmp_path / "work").write_failed(Key(ids[0], 1, 16384, "margin", False), {"qid": ids[0], "mode": 1, "window": 16384, "arm": "margin"})
    assert drive(tmp_path, path, "--mode", "1", "--window", "16384", "--arm", "margin", "--arm", "paper-full") == 0
    assert ResultStore(tmp_path / "work").done(Key(ids[0], 1, 16384, "paper-full", False)) and not ResultStore(tmp_path / "work").done(Key(ids[0], 1, 16384, "margin", False))


def test_a_prompt_that_does_not_fit_the_window_is_refused_up_front(tmp_path: Path, data: Path) -> None:
    path = lit_questions(tmp_path, data)
    with pytest.raises(SystemExit, match="do not fit the window 4096"):
        drive(tmp_path, path, "--mode", "1", "--window", "4096", "--arm", "paper-full")  # about 480 estimated tokens + the 4096 answer limit
    assert drive(tmp_path, path, "--mode", "1", "--window", "4096", "--arm", "paper-full", "--paper-max-tokens", "100", "--dry-run") == 0  # the paper's own limit fits
    with pytest.raises(SystemExit, match="ONE invocation at one window"):
        drive(tmp_path, path, "--mode", "1", "--window", "16384", "--window", "32768", "--arm", "paper-full")
    with pytest.raises(SystemExit, match="not the paper's oracle"):
        drive(tmp_path, path, "--mode", "1", "--window", "16384", "--arm", "oracle")


def test_the_closed_book_and_oracle_calls_are_made_once_per_question_but_a_bundle_asks_every_question(tmp_path: Path, data: Path) -> None:
    entries, _ = orig.load_entries(data)
    singles = questions_of(orig.single_form(entries[:1])[0])
    assert [paper.wanted(q, "paper-closedbook") for q in singles] == [True, False, False, False, False] and [paper.wanted(q, "paper-oracle") for q in singles] == [True, False, False, False, False]
    assert all(paper.wanted(q, "paper-full") for q in singles)  # the 20 documents are in a different order at each position
    assert all(paper.wanted(q, "paper-oracle") for q in questions_of(orig.bundle_form(entries, 2, 7)[0]))  # ten different questions
    assert paper.wanted(parse(json.dumps([{"question_id": "p-p04", "question_type": "multi-session", "question": "q", "question_date": "d", "answer": "a", "haystack_session_ids": ["s"], "haystack_dates": ["d"],
                                           "haystack_sessions": [[]], "answer_session_ids": ["s"]}]))[0], "paper-oracle")  # a LongMemEval question is never skipped


def test_an_explicit_limit_and_the_default_are_different_configurations(tmp_path: Path, data: Path) -> None:
    path = lit_questions(tmp_path, data, 1)
    assert drive(tmp_path, path, "--mode", "1", "--window", "16384", "--arm", "paper-closedbook") == 0
    with pytest.raises(ConfigMismatch):
        drive(tmp_path, path, "--mode", "1", "--window", "16384", "--arm", "paper-closedbook", "--paper-max-tokens", "4096")  # the same number, but written down: another hash


def test_an_alias_that_normalises_to_nothing_is_counted_and_never_dropped(tmp_path: Path) -> None:
    damage: dict[tuple[int, str], dict[str, object]] = {(6, key): {"answers": ["Ansa6x", "*"]} for key in ("0", "4", "9", "14", "19", "oracle")}
    folder = write_data(tmp_path / "d", damage=damage)
    entries, skipped = orig.load_entries(folder)
    assert len(entries) == N and not skipped
    assert conv.main(["--data", str(folder), "--out", str(tmp_path / "o"), "--sample", "300"]) == 0
    report = json.loads((tmp_path / "o" / "side.json").read_text(encoding="utf-8"))["report"]
    assert report["questions_with_an_alias_that_normalises_to_nothing"] == {"in_data": [6], "in_sample": [6]} and report["selected_questions"] == N


def test_a_resume_after_a_paper_failure_still_plans_margin_for_the_same_questions(tmp_path: Path, data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    path = lit_questions(tmp_path, data)

    def broken(*_a: object, **_k: object) -> paper.Reply:
        raise OSError("the server went away")

    monkeypatch.setattr(paper, "ask", broken)
    assert drive(tmp_path, path, "--mode", "1", "--window", "16384", "--arm", "paper-full") == 0
    capsys.readouterr()
    assert drive(tmp_path, path, "--mode", "1", "--window", "16384", "--arm", "margin", "--arm", "paper-full", "--dry-run") == 0
    assert capsys.readouterr().out.splitlines()[0] == "4 runs, 0 finished, 2 to do, 2 dropped (failed twice; --retry-failed runs them again)"


def test_the_suffix_arms_ask_the_question_exactly_as_margin_is_asked(single: list[Question]) -> None:
    q = single[2]
    docs = [paper.prompt_for(q, "paper-full")]
    full = paper.prompt_for(q, "paper-full-suffix")
    assert full.endswith("Question: what is thing number 0? Answer in a few words.\nAnswer:") and full.replace("? Answer in a few words.", "") == docs[0]  # only the question differs
    assert paper.prompt_for(q, "paper-closedbook-suffix") == "Question: what is thing number 0? Answer in a few words.\nAnswer:"
    assert paper.prompt_for(q, "paper-full").endswith("Question: what is thing number 0\nAnswer:")  # the bare arms are unchanged


def test_the_suffix_arms_refuse_a_longmemeval_question() -> None:
    from margin_bench.e2e.testing import paper_question

    for arm in paper.SUFFIX_ARMS:
        with pytest.raises(Exception, match="only for Lost in the Middle"):
            paper.prompt_for(paper_question(), arm)


def test_the_control_sample_is_deterministic_covers_all_five_positions_and_limits_only_the_suffix_arms(data: Path) -> None:
    entries, _ = orig.load_entries(data)
    qs = questions_of(orig.single_form(entries[:6])[0])
    a, b = paper.control_ids(qs, 2), paper.control_ids(list(reversed(qs)), 2)
    assert a == b and len(a) == 2 and paper.control_ids(qs, 99) == {paper.base_id(q) for q in qs}  # the same two whatever the order; more than exist = all
    inside = [q for q in qs if paper.base_id(q) in a]
    assert len(inside) == 10 and [paper.wanted(q, "paper-full-suffix", a) for q in qs].count(True) == 10  # all five positions of each chosen question
    assert [paper.wanted(q, "paper-closedbook-suffix", a) for q in qs].count(True) == 2  # and the closed-book suffix only at position 0
    assert all(paper.wanted(q, "paper-full", a) for q in qs) and [paper.wanted(q, "paper-full-suffix", None) for q in qs].count(True) == 30  # other arms and "no control sample" are not limited


def test_the_suffix_arms_run_through_the_runner_with_a_control_sample(tmp_path: Path, data: Path, capsys: pytest.CaptureFixture[str]) -> None:
    entries, _ = orig.load_entries(data)
    rows, _side, _ = orig.single_form(entries[:4])
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    args = ["--mode", "1", "--window", "16384", "--arm", "paper-full-suffix", "--arm", "paper-closedbook-suffix", "--control-sample", "2"]
    assert drive(tmp_path, path, *args) == 0
    results = sorted(p.relative_to(tmp_path / "work" / "results") for p in (tmp_path / "work" / "results").rglob("*.json"))
    assert len([p for p in results if p.parts[-2] == "paper-full-suffix"]) == 10 and len([p for p in results if p.parts[-2] == "paper-closedbook-suffix"]) == 2
    capsys.readouterr()
    assert drive(tmp_path, path, *args, "--dry-run") == 0
    assert capsys.readouterr().out.splitlines()[0] == "12 runs, 12 finished, 0 to do"
