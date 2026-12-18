"""`python -m margin_bench.e2e.judge_run` over fake result files and a scripted judge server: hand-checked verdicts, kill and resume, the live-port refusal (C-434, slice S3b)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench.e2e import judge_run, provenance
from margin_bench.e2e.judge.client import ChatJudge
from margin_bench.e2e.judge_fake import ScriptedJudge
from margin_bench.e2e.procs import LIVE_PORTS
from margin_bench.e2e.testing import TINY, load_questions

QUESTIONS = load_questions(TINY)
# (relative path under results/, question id, the answer) -> (path that decides, official label), worked out by hand from the tiny fixture's gold answers:
#   q1 gold "Business Administration" (2 words): the answer holds it                     -> pre-check yes
#   q2 gold "Lisbon": the answer does not hold it, no refusal phrase                      -> undecided, the scripted judge says "no"       -> model, False
#   q3 gold "Porto and Faro" (3 words): the answer lists the cities in another order     -> undecided, scripted "Yes"                      -> model, True
#   q4_abs: "I don't have any information about that."                                   -> abstention phrase: pre-check yes
#   q5 gold "The tile museum" ("tile museum"): the answer names no museum                 -> undecided, scripted "No, it is wrong"           -> model, False
ITEMS = [
    ("bg-off/mode1/4096/margin/q1.r1.json", "q1", "You have a Business Administration degree.", ("model", True)),
    ("bg-off/mode1/4096/margin/q2.r1.json", "q2", "Somewhere in Portugal, I think.", ("model", False)),
    ("bg-off/mode2/4096/margin/q3.r1.json", "q3", "Faro, then Porto, and a third place.", ("model", True)),
    ("bg-off/mode2/4096/margin/q4_abs.r1.json", "q4_abs", "I don't have any information about that.", ("model", True)),
    ("bg-off/mode1/4096/floor/q5.r1.json", "q5", "It was a ceramics gallery.", ("model", False)),
]
REPLIES = {"You have a Business Administration degree.": "yes", "I don't have any information about that.": "Yes", "Somewhere in Portugal, I think.": "no", "Faro, then Porto, and a third place.": "Yes", "It was a ceramics gallery.": "No, it is wrong"}


def make_work(work: Path) -> Path:
    for rel, qid, answer, _ in ITEMS:
        path = work / "results" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"qid": qid, "qtype": QUESTIONS[qid].type, "answer": answer, "abstention": QUESTIONS[qid].abstention}), encoding="utf-8")
    return work


def judged(work: Path) -> dict[str, bytes]:
    return {str(p.relative_to(work / "judged")): p.read_bytes() for p in sorted((work / "judged").rglob("*.json"))}


def run(work: Path, url: str, *extra: str) -> int:
    model = work.parent / "judge.gguf"
    model.write_bytes(b"GGUF")
    return judge_run.main(["--work", str(work), "--judge-url", url, "--questions", str(TINY), "--judge-model", str(model), *extra])


def test_batch_verdicts_equal_the_hand_checked_labels_and_the_counts_are_printed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work = make_work(tmp_path / "work")
    with ScriptedJudge(REPLIES) as server:
        assert run(work, server.url) == 0
        sent = server.requests
    got = {rel: json.loads(data) for rel, data in judged(work).items()}
    assert sorted(got) == sorted(rel for rel, *_ in ITEMS)  # judged/ mirrors results/
    for rel, qid, _, (path, official) in ITEMS:
        assert (got[rel]["question_id"], got[rel]["path"], got[rel]["official"]) == (qid, path, official), rel
    assert len(sent) == 5  # the model labels every answer, pre-checked or not
    # the judge sees one user message with the question, the gold answer and the response: no tools, no history, nothing of Margin
    assert all(set(b) >= {"messages", "temperature", "seed"} and "tools" not in b for b in sent)
    assert all(isinstance(b["messages"], list) and len(b["messages"]) == 1 for b in sent)
    out = capsys.readouterr().out
    assert "5 verdict(s) written, 0 result file(s) still without one" in out and "decided by: model 5" in out
    assert "  knowledge-update: model 1" in out and "  single-session-user: model 2" in out  # q1 and q4_abs are single-session-user (and the abstention is typed by its id)


def test_an_unusable_reply_is_a_written_error_verdict_that_does_not_stop_the_batch_or_jam_the_resume(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work = make_work(tmp_path / "work")
    with ScriptedJudge({**REPLIES, "Somewhere in Portugal, I think.": "perhaps"}) as server:
        assert run(work, server.url) == 0
        assert len(server.requests) == 5  # q2 got an unusable reply; the other four were still judged
    bad = json.loads(judged(work)["bg-off/mode1/4096/margin/q2.r1.json"])
    assert bad["path"] == "error" and bad["error"]
    assert "error 1" in capsys.readouterr().out
    with ScriptedJudge(REPLIES) as server:
        assert run(work, server.url) == 0 and server.requests == []  # a resume does not ask it again ...
        assert run(work, server.url, "--retry-errors") == 0 and len(server.requests) == 1  # ... unless asked to
    assert json.loads(judged(work)["bg-off/mode1/4096/margin/q2.r1.json"])["path"] == "model"


class Killed(BaseException):
    """Stands in for SIGKILL between two answers (BaseException: nothing in the code under test may swallow it)."""


class DiesAfter(ChatJudge):
    def __init__(self, url: str, calls: int) -> None:
        super().__init__(url)
        self.left = calls

    def ask(self, prompt: str) -> str:
        if self.left == 0:
            raise Killed
        self.left -= 1
        return super().ask(prompt)


def test_a_killed_batch_resumes_and_ends_with_the_same_files_without_asking_twice(tmp_path: Path) -> None:
    whole = make_work(tmp_path / "whole")
    with ScriptedJudge(REPLIES) as server:
        assert run(whole, server.url) == 0
    work = make_work(tmp_path / "work")
    questions = dict(QUESTIONS)
    with ScriptedJudge(REPLIES) as server:
        with pytest.raises(Killed):
            judge_run.judge_pending(work, DiesAfter(server.url, 1), questions, provenance.model_shas(tmp_path / "judge.gguf", tmp_path / "c.json"))
        # sorted order: floor/q5 (asked), mode1/q1 (asked: killed here)
        assert sorted(judged(work)) == ["bg-off/mode1/4096/floor/q5.r1.json"]
        before = judged(work)
        (work / "judged" / "bg-off" / "mode2" / "4096" / "margin").mkdir(parents=True)
        (work / "judged" / "bg-off" / "mode2" / "4096" / "margin" / ".q3.r1.json.99.tmp").write_text("{", encoding="utf-8")  # the leftover of a write the kill cut off
        server.requests.clear()
        assert run(work, server.url) == 0
        assert len(server.requests) == 4  # q1 to q4: q5 was finished before the kill
    after = judged(work)
    assert after == judged(whole) and all(after[rel] == data for rel, data in before.items())  # same files, finished ones untouched
    assert run(work, "http://127.0.0.1:1") == 0  # nothing pending: no server is needed


@pytest.mark.parametrize("url", [f"http://127.0.0.1:{port}" for port in LIVE_PORTS] + ["http://10.0.0.5:8123/v1", "localhost:8124"])
def test_a_live_port_is_refused_before_anything_is_read_or_written(tmp_path: Path, url: str, capsys: pytest.CaptureFixture[str]) -> None:
    work = make_work(tmp_path / "work")
    assert run(work, url) == judge_run.LIVE_EXIT == 4
    assert not (work / "judged").exists() and "belongs to the owner's live Margin" in capsys.readouterr().out


def test_a_result_whose_question_is_unknown_stops_the_batch_naming_the_file(tmp_path: Path) -> None:
    work = make_work(tmp_path / "work")
    extra = work / "results" / "bg-off" / "mode1" / "4096" / "margin" / "zz.r1.json"
    extra.write_text(json.dumps({"qid": "zz", "qtype": "multi-session", "answer": "x"}), encoding="utf-8")
    with ScriptedJudge(REPLIES) as server, pytest.raises(SystemExit, match="zz.r1.json.*not in the questions file"):
        run(work, server.url)
