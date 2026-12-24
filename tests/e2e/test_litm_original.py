"""Lost in the Middle, ORIGINAL variant: the data unchanged, the two forms, the paper-style arms and the paper's metric. Offline, on invented data shaped like the paper's files."""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path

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
    assert body["messages"] == [{"role": "user", "content": paper.prompt_for(single[0], arm)}] and body["temperature"] == 0 and body["max_tokens"] == 100 and "tools" not in body
    assert "max_tokens 100" in str(got["notes"]) and "Lost in the Middle" in str(got["notes"])


def test_the_paper_answer_limit_can_be_raised_for_a_thinking_model(tmp_path: Path, single: list[Question]) -> None:
    got, body = run_arm(tmp_path, single[0], "paper-full", "x", 900)
    assert body["max_tokens"] == 900 and "max_tokens 900" in str(got["notes"])


def test_the_paper_arms_run_through_the_runner_and_resume(tmp_path: Path, data: Path, capsys: pytest.CaptureFixture[str]) -> None:
    entries, _ = orig.load_entries(data)
    rows, _side, _ = orig.single_form(entries[:1])
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(rows[:2]), encoding="utf-8")
    args = ["--mode", "1", "--window", "16384", "--arm", "paper-closedbook", "--arm", "paper-full", "--arm", "paper-oracle"]
    assert drive(tmp_path, path, *args) == 0
    assert len(list((tmp_path / "work" / "results").rglob("*.json"))) == 6
    capsys.readouterr()
    assert drive(tmp_path, path, *args, "--dry-run") == 0
    assert capsys.readouterr().out.splitlines()[0] == "6 runs, 6 finished, 0 to do"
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
