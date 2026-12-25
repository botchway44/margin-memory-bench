"""The lane hooks (lanes.py), tested with an invented lane that has nothing to do with any real benchmark: arms, prompt, once-per-question rule, control sample, metric, words, source label.

And the parts of the runner the lanes need that are not hooks: shared feeds (`feed_id`), a failed single-call arm dropping only itself, `finish_reason` and thinking tokens, the result files of
LongMemEval keeping their bytes."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from importlib import metadata
from pathlib import Path

import pytest

from margin_bench.e2e import analysis, arms, feed, lanes, paper, paths, phases, provenance, score
from margin_bench.e2e.analysis import drops, tables
from margin_bench.e2e.cli import MarginCli
from margin_bench.e2e.lanes import Lane, LaneError, Scorer
from margin_bench.e2e.procs import ProcessManager
from margin_bench.e2e.results import Key, ResultStore
from margin_bench.e2e.runner import Context
from margin_bench.e2e.servers import Servers
from margin_bench.e2e.testing import TINY, load_questions, paper_question
from margin_bench.retrieval.longmemeval import Question, parse

from .fakecli_helpers import commands, drive, question, write_questions
from .test_run import fake_result

LABEL = "toy arm (outside Margin)"


def toy_prompt(q: Question, arm: str) -> str:
    return f"TOY[{arm}] {q.text}"


def toy_wanted(q: Question, arm: str, control: frozenset[str] | None) -> bool:
    if arm == "toy-once" and not q.id.endswith("a"):
        return False
    return not (arm == "toy-control" and control is not None and q.id not in control)


def toy_control(qs: list[Question], count: int) -> frozenset[str]:
    return paper.sample_ids([q.id for q in qs], count, "toy")


def toy_metric(questions: Mapping[str, Question], side: Path | None) -> Scorer:
    extra = json.loads(side.read_text(encoding="utf-8"))["extra"] if side is not None else ""

    def scorer(q: Question, result: dict[str, object]) -> dict[str, object]:
        said = str(result["answer"])
        return {"question_id": q.id, "question_type": q.type, "abstention": False, "path": "metric", "metric": "toy", "official": q.answer in said, "strict": q.answer == said, "flags": ["long"] if len(said) > 20 else [], "note": extra}

    return scorer


def toy_lane(**changes: object) -> Lane:
    base: dict[str, object] = {"name": "toy", "claims": lambda q: q.type.startswith("toy-"), "arms": {"toy-closed": LABEL, "toy-once": "once", "toy-control": "control"}, "prompt": toy_prompt,
                               "max_tokens": 77, "wanted": toy_wanted, "control": toy_control, "metrics": {"toy": toy_metric}, "revealing": ("toyword", "ty"), "describe": "the toy prompt",
                               "source": lambda settings: "the toy source" if settings.get("variant") == "toy" else None}
    return Lane(**{**base, **changes})  # type: ignore[arg-type]


@pytest.fixture
def toy() -> Iterator[Lane]:
    lane = toy_lane()
    lanes.register(lane)
    yield lane
    lanes.unregister("toy")


def toy_question(qid: str = "t1a", feed_id: str | None = None, answer: str = "attic") -> Question:
    raw = question(qid)
    raw["question_type"] = "toy-single"
    raw["answer"] = answer
    if feed_id:
        raw["feed_id"] = feed_id
    return parse(json.dumps([raw]))[0]


# --- the registry -----------------------------------------------------------------------------------------------------------------------------------------------------------------


def test_nothing_is_registered_by_default_and_the_built_in_arms_are_unchanged() -> None:
    assert lanes.lanes() == [] and lanes.arm_names() == () and lanes.all_arms() == arms.ARMS and not paper.is_single_call("toy-closed") and paper.is_single_call("paper-oracle")
    assert paths.revealing_words(Path("/x/toyword")) == [] and provenance.dataset_source(TINY) == provenance.LME_SOURCE


def test_a_lane_adds_its_arms_labels_and_order_after_the_built_in_ones(toy: Lane) -> None:
    assert lanes.all_arms() == (*arms.ARMS, "toy-closed", "toy-once", "toy-control") and lanes.arm_names() == ("toy-closed", "toy-once", "toy-control")
    assert tables.arm_order() == (*tables.ARM_ORDER, "toy-closed", "toy-once", "toy-control") and tables.label("toy-closed") == LABEL and tables.label("margin") == "Margin-FTS5"
    assert drops.order() == (*drops.ORDER, "toy-closed", "toy-once", "toy-control")
    assert arms.is_reference("toy-closed") and arms.uses_modes("toy-closed") == (1,) and not arms.is_reference("margin")
    assert lanes.lane_of(toy_question()) is toy and lanes.lane_of(paper_question()) is None


def test_a_lane_that_clashes_with_a_built_in_arm_or_an_earlier_lane_is_refused(toy: Lane) -> None:
    with pytest.raises(LaneError, match="already exist"):
        lanes.register(Lane(name="other", arms={"margin": "x"}, prompt=toy_prompt))
    with pytest.raises(LaneError, match="already exist"):
        lanes.register(Lane(name="other", arms={"toy-closed": "x"}, prompt=toy_prompt))
    with pytest.raises(LaneError, match="metric"):
        lanes.register(Lane(name="other", metrics={"toy": toy_metric}))
    with pytest.raises(LaneError, match="already registered"):
        lanes.register(toy_lane())
    with pytest.raises(LaneError, match="no prompt"):
        lanes.register(Lane(name="other", arms={"x-arm": "x"}))
    lanes.register(toy)  # the same value again is a no-op
    assert [lane.name for lane in lanes.lanes()] == ["toy"]


class FakeEntry:
    name = "toy"
    value = "toy_pkg:lane"

    def __init__(self, made: object) -> None:
        self.made = made

    def load(self) -> object:
        return lambda: self.made


def test_installed_lanes_are_found_through_the_entry_point_group(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def entry_points(*, group: str) -> list[FakeEntry]:
        seen.append(group)
        return [FakeEntry(toy_lane())]

    monkeypatch.setattr(lanes.metadata, "entry_points", entry_points)
    monkeypatch.setattr(lanes, "_LOADED", False)
    try:
        lanes.load_installed()
        lanes.load_installed()  # the second call does nothing
        assert seen == ["margin_bench.lanes"] and lanes.arm_names()[0] == "toy-closed"
    finally:
        lanes.unregister("toy")
        monkeypatch.setattr(lanes, "_LOADED", False)


def test_an_entry_point_may_return_several_lanes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lanes.metadata, "entry_points", lambda *, group: [FakeEntry([toy_lane(), Lane(name="second", metrics={"second": toy_metric})])])
    monkeypatch.setattr(lanes, "_LOADED", False)
    try:
        lanes.load_installed()
        assert [lane.name for lane in lanes.lanes()] == ["toy", "second"] and lanes.metric_names() == ("toy", "second")
    finally:
        lanes.unregister("toy")
        lanes.unregister("second")
        monkeypatch.setattr(lanes, "_LOADED", False)


def test_an_entry_point_that_does_not_return_a_lane_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lanes.metadata, "entry_points", lambda *, group: [FakeEntry("not a lane")])
    monkeypatch.setattr(lanes, "_LOADED", False)
    try:
        with pytest.raises(LaneError, match="must return a Lane"):
            lanes.load_installed()
    finally:
        monkeypatch.setattr(lanes, "_LOADED", False)
    assert metadata.entry_points(group="margin_bench.lanes") is not None


def test_revealing_words_and_short_tokens_come_from_the_lanes(toy: Lane) -> None:
    assert paths.revealing_words(Path("/x/a-toyword-b")) == ["toyword"]
    assert paths.revealing_words(Path("/x/a-ty-b")) == ["ty"] and paths.revealing_words(Path("/x/party")) == []  # a short word matches whole tokens only
    assert paths.revealing_words(Path("/x/lme")) == ["lme"] and paths.revealing_words(Path("/x/helmet")) == [] and paths.revealing_words(Path("/x/margin")) == ["margin"]  # the built-in words follow the same rule


def test_the_source_of_a_converted_file_comes_from_the_lane_and_anything_else_is_longmemeval(toy: Lane, tmp_path: Path) -> None:
    data = tmp_path / "questions.json"
    data.write_text("[]", encoding="utf-8")
    assert provenance.dataset_source(data) == provenance.LME_SOURCE
    (tmp_path / "side.json").write_text(json.dumps({"settings": {"variant": "toy"}}), encoding="utf-8")
    assert provenance.dataset_source(data) == "the toy source"
    (tmp_path / "side.json").write_text(json.dumps({"settings": {"variant": "other"}}), encoding="utf-8")
    assert provenance.dataset_source(data) == provenance.LME_SOURCE
    (tmp_path / "side.json").write_text("{broken", encoding="utf-8")
    assert provenance.dataset_source(data) == provenance.LME_SOURCE


# --- single-call arms ---------------------------------------------------------------------------------------------------------------------------------------------------------


def test_the_lane_supplies_the_prompt_for_its_questions_including_paper_oracle(toy: Lane) -> None:
    q = toy_question()
    assert paper.prompt_for(q, "toy-closed") == "TOY[toy-closed] Where is the thing?" and paper.prompt_for(q, "paper-oracle") == "TOY[paper-oracle] Where is the thing?"
    lme = paper_question()
    assert paper.prompt_for(lme, "paper-oracle") == paper.prompt(lme)  # a question no lane claims keeps the LongMemEval prompt
    with pytest.raises(arms.ArmError, match="belongs to a lane"):
        paper.prompt_for(lme, "toy-closed")


def test_wanted_and_the_control_sample_follow_the_lane_and_every_pair_counts_without_one(toy: Lane) -> None:
    a, b = toy_question("t1a"), toy_question("t2b")
    assert paper.wanted(a, "toy-once") and not paper.wanted(b, "toy-once") and paper.wanted(b, "toy-closed")
    control = paper.control_ids([a, b, paper_question()], 1)
    assert len(control) == 1 and control <= {"t1a", "t2b"} and control == paper.control_ids([b, a], 1)  # a fixed seed: the same ones every time
    assert paper.wanted(a, "toy-control", control) == (a.id in control) and paper.wanted(a, "toy-control", None)
    assert paper.wanted(paper_question(), "paper-oracle") and paper.control_ids([paper_question()], 3) == frozenset()


def test_the_fit_check_refuses_a_window_too_small_for_a_prompt_and_two_windows(toy: Lane) -> None:
    qs = [toy_question("t1a")]
    paper.check_single_call(qs, ["toy-closed"], [4096], None)  # fits
    with pytest.raises(SystemExit, match="do not fit the window 80"):
        paper.check_single_call(qs, ["toy-closed"], [80], None)  # 77 answer tokens + the prompt
    with pytest.raises(SystemExit, match="ONE invocation"):
        paper.check_single_call(qs, ["toy-closed"], [4096, 8192], None)
    paper.check_single_call(qs, ["toy-closed"], [80], 1)  # a smaller answer limit makes it fit
    paper.check_single_call([paper_question()], ["paper-oracle"], [10, 20], None)  # a LongMemEval question has always run unchecked
    paper.check_single_call(qs, ["margin"], [4096, 8192], None)  # no single-call arm asked


def test_a_run_with_a_lane_asks_the_lanes_preflight_and_prints_its_note(toy: Lane, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[list[str]] = []

    def pre(qs: list[Question], arm_names: list[str], args: object, control: frozenset[str] | None) -> str:
        calls.append([q.id for q in qs])
        if "oracle" in arm_names:
            raise SystemExit("toy lane: no oracle")
        return "toy note"

    lanes.unregister("toy")
    lanes.register(toy_lane(preflight=pre))
    questions = write_questions(tmp_path / "q", [{**question("t1a"), "question_type": "toy-single"}])
    assert drive(tmp_path, questions, "--mode", "1", "--window", "4096", "--arm", "toy-closed", "--dry-run") == 0
    out = capsys.readouterr().out
    assert calls == [["t1a"]] and "toy note" in out and out.count("would run") == 1 and "t1a mode 1 window 4096 arm toy-closed" in out
    plain = write_questions(tmp_path / "q2", [question("a1")])
    with pytest.raises(SystemExit, match="not one of that lane's questions"):
        drive(tmp_path, plain, "--mode", "1", "--window", "4096", "--arm", "toy-closed", "--dry-run")
    with pytest.raises(SystemExit, match="no oracle"):
        drive(tmp_path, questions, "--mode", "1", "--window", "4096", "--arm", "oracle", "--dry-run")


def test_a_single_call_arm_records_the_finish_reason_the_thinking_and_the_lanes_limit(toy: Lane, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[int] = []

    def fake_ask(_url: str, _text: str, max_tokens: int = 0, timeout: float = 0) -> paper.Reply:
        sent.append(max_tokens)
        return paper.Reply("", 40, 77, 5, "length", 70)

    monkeypatch.setattr(paper, "ask", fake_ask)
    work = tmp_path / "work"
    with ProcessManager(work / "logs") as procs:
        ctx = Context(MarginCli(Path("not-used.js"), procs), procs, ResultStore(work), work, "run-1", "cfg", {"kind": "test"}, False)
        paper.run_question(ctx, toy_question(), 4096, Servers("x", "http://127.0.0.1:9", 4096, ()), "toy-closed")
        paper.run_question(ctx, toy_question("t2a"), 4096, Servers("x", "http://127.0.0.1:9", 4096, ()), "toy-closed")
    got = ResultStore(work).read(Key("t1a", 1, 4096, "toy-closed", False))
    assert sent == [77, 77] and got["finish_reason"] == "length" and got["exit"] == "length" and got["reasoning_tokens"] == 70 and "max_tokens 77" in str(got["notes"]) and got["notes"][0] == "outside Margin: the toy prompt, toy-closed"
    with ProcessManager(work / "logs") as procs:
        ctx = Context(MarginCli(Path("not-used.js"), procs), procs, ResultStore(work), work, "run-1", "cfg", {"kind": "test"}, False, paper_max_tokens=5)
        paper.run_question(ctx, toy_question("t3a"), 4096, Servers("x", "http://127.0.0.1:9", 4096, ()), "toy-closed")
    assert sent[-1] == 5  # --paper-max-tokens wins


def test_paper_oracle_on_a_longmemeval_question_is_exactly_what_it_was(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[int] = []

    def fake_ask(_url: str, _text: str, max_tokens: int = 0, timeout: float = 0) -> paper.Reply:
        sent.append(max_tokens)
        return paper.Reply("In Lisbon.", 40, 7, 5, "length", 70)  # the server says `length`: LongMemEval's paper-oracle never recorded that

    monkeypatch.setattr(paper, "ask", fake_ask)
    work = tmp_path / "work"
    with ProcessManager(work / "logs") as procs:
        ctx = Context(MarginCli(Path("not-used.js"), procs), procs, ResultStore(work), work, "run-1", "cfg", {"kind": "test"}, False)
        paper.run_question(ctx, paper_question(), 65536, Servers("x", "http://127.0.0.1:9", 65536, ()))
    text = (work / "results" / "bg-off" / "mode1" / "65536" / "paper-oracle" / "pq.r1.json").read_text(encoding="utf-8")
    got = json.loads(text)
    assert sent == [paper.MAX_TOKENS] and got["exit"] == "done" and "finish_reason" not in got and "reasoning_tokens" not in got
    assert got["notes"][0] == "outside Margin: the paper's dated reader prompt over the evidence sessions" and len(got["notes"]) == 2


def test_the_new_result_fields_are_left_out_of_a_file_while_they_hold_their_default(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "w")
    plain, tagged = Key("q1", 1, 4096, "margin", False), Key("q2", 1, 4096, "margin", False)
    store.write(plain, fake_result(plain))
    result = fake_result(tagged)
    result.finish_reason, result.reasoning_tokens = "stop", 3
    store.write(tagged, result)
    assert "finish_reason" not in store.read(plain) and "reasoning_tokens" not in store.read(plain)
    assert store.read(tagged)["finish_reason"] == "stop" and store.read(tagged)["reasoning_tokens"] == 3


# --- shared feeds and dropped arms -------------------------------------------------------------------------------------------------------------------------------------------


def shared(tmp_path: Path, count: int = 3, lane_type: bool = False) -> Path:
    raws = [{**question(f"s{n}"), "feed_id": "bundle-1", **({"question_type": "toy-single"} if lane_type else {})} for n in range(count)]
    return write_questions(tmp_path / "q", raws)


def test_questions_with_one_feed_id_share_one_feed_and_the_oracle_feed_is_never_shared() -> None:
    a, b = toy_question("s1", "f1"), toy_question("s2", "f1")
    assert feed.mode1(a).question_chat == feed.mode1(b).question_chat and arms.floor_feed(a, 65536).question_chat == arms.floor_feed(b, 65536).question_chat
    assert arms.feed_for(a, 1, 65536, "oracle").question_chat != arms.feed_for(b, 1, 65536, "oracle").question_chat
    plain = load_questions(TINY)["q1"]
    assert plain.feed_id is None and plain.feed_key == "q1" and feed.mode1(plain).question_chat == feed.neutral_tag("q1", "memory")  # no feed_id: exactly the old name


def test_a_feed_id_must_be_non_empty_text() -> None:
    with pytest.raises(Exception, match="feed_id"):
        parse(json.dumps([{**question("a"), "feed_id": ""}]))


def test_a_shared_feed_is_fed_once_and_asked_for_every_question(tmp_path: Path) -> None:
    assert drive(tmp_path, shared(tmp_path), "--mode", "1", "--window", "4096", "--arm", "margin") == 0
    assert commands(tmp_path, "ingest") == 1 and commands(tmp_path, "ask") == 3 and len(list((tmp_path / "work" / "stores").glob("*.fed.json"))) == 1
    assert len(list((tmp_path / "work" / "results").rglob("*.json"))) == 3


def test_a_failed_shared_feed_drops_every_question_that_shared_it_and_a_resume_keeps_them_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flag = tmp_path / "fail-ingest"
    flag.write_text(str(phases.ATTEMPTS), encoding="utf-8")
    monkeypatch.setenv("FAKE_CLI_FAIL_INGEST", str(flag))
    questions = shared(tmp_path)
    assert drive(tmp_path, questions, "--mode", "1", "--window", "4096") == 0
    store = ResultStore(tmp_path / "work")
    assert commands(tmp_path, "ask") == 0 and all(store.dropped(Key(f"s{n}", 1, 4096, "margin", False)) for n in range(3))
    assert drive(tmp_path, questions, "--mode", "1", "--window", "4096") == 0 and commands(tmp_path, "ask") == 0
    assert drive(tmp_path, questions, "--mode", "1", "--window", "4096", "--retry-failed") == 0 and commands(tmp_path, "ask") == 3


def test_a_single_call_arm_that_fails_twice_drops_only_itself_and_the_next_run_skips_it(toy: Lane, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    questions = shared(tmp_path, 2, lane_type=True)

    def broken(*_a: object, **_k: object) -> paper.Reply:
        raise OSError("the server went away")

    monkeypatch.setattr(paper, "ask", broken)
    args = ["--mode", "1", "--window", "4096", "--arm", "margin", "--arm", "toy-closed"]
    assert drive(tmp_path, questions, *args, "--order", "reverse") == 0  # reverse: the single-call arm runs BEFORE margin and fails first
    work = tmp_path / "work"
    assert all(ResultStore(work).done(Key(f"s{n}", 1, 4096, "margin", False)) for n in range(2))
    assert not list((work / "results").rglob("toy-closed/*.json")) and len(list((work / "failed").rglob("toy-closed/*.json"))) == 2
    capsys.readouterr()
    assert drive(tmp_path, questions, *args, "--dry-run") == 0
    assert capsys.readouterr().out.splitlines()[0] == "4 runs, 2 finished, 0 to do, 2 dropped (failed twice; --retry-failed runs them again)"


def test_the_paper_max_tokens_flag_changes_the_config_hash_only_when_given(tmp_path: Path) -> None:
    questions = shared(tmp_path, 1)
    assert drive(tmp_path, questions, "--mode", "1", "--window", "4096", "--arm", "margin") == 0
    first = json.loads((tmp_path / "work" / "run.json").read_text(encoding="utf-8"))
    assert "paper_max_tokens" not in first["config"]
    with pytest.raises(Exception, match="another configuration"):
        drive(tmp_path, questions, "--mode", "1", "--window", "4096", "--arm", "margin", "--paper-max-tokens", "100")


# --- the generic scorer ---------------------------------------------------------------------------------------------------------------------------------------------------------


def lane_work(tmp_path: Path) -> tuple[Path, Path]:
    qdir = tmp_path / "data"
    qdir.mkdir()
    raw = {**question("t1a"), "question_type": "toy-single"}
    (qdir / "questions.json").write_text(json.dumps([raw]), encoding="utf-8")
    (qdir / "side.json").write_text(json.dumps({"extra": "side-note"}), encoding="utf-8")
    work = tmp_path / "work"
    store = ResultStore(work)
    key = Key("t1a", 1, 4096, "toy-closed", False)
    result = fake_result(key, "it is in the attic, I think, yes " * 2)
    result.finish_reason = "length"
    store.write(key, result)
    return qdir, work


def test_the_scorer_runs_the_registered_metric_and_writes_what_the_analysis_reads(toy: Lane, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    qdir, work = lane_work(tmp_path)
    assert score.main(["--metric", "toy", "--work", str(work), "--questions", str(qdir / "questions.json")]) == 0
    verdict = json.loads(next((work / "judged").rglob("*.json")).read_text(encoding="utf-8"))
    assert verdict["official"] is True and verdict["strict"] is False and verdict["note"] == "side-note" and verdict["flags"] == ["long", "finish_reason length"]
    assert "1 verdict(s) written" in capsys.readouterr().out and score.main(["--metric", "toy", "--work", str(work), "--questions", str(qdir / "questions.json")]) == 0
    assert "0 verdict(s) written" in capsys.readouterr().out  # a verdict that exists is never rewritten
    outcomes = analysis.outcomes.load(work, "official", "off", 1)
    assert outcomes.cells == {("toy-closed", 1, 4096): {"t1a": outcomes.cells[("toy-closed", 1, 4096)]["t1a"]}}


def test_the_scorer_keeps_the_right_answers_outside_the_work_folder_and_names_unknown_metrics(toy: Lane, tmp_path: Path) -> None:
    qdir, work = lane_work(tmp_path)
    inside = work / "questions.json"
    inside.write_text((qdir / "questions.json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(SystemExit, match="inside --work"):
        score.main(["--metric", "toy", "--work", str(work), "--questions", str(inside)])
    with pytest.raises(SystemExit, match="inside --work"):
        score.main(["--metric", "toy", "--work", str(work), "--questions", str(qdir / "questions.json"), "--side", str(work / "side.json")])
    with pytest.raises(SystemExit):
        score.main(["--metric", "nope", "--work", str(work), "--questions", str(qdir / "questions.json")])
    with pytest.raises(LaneError, match="unknown metric"):
        lanes.metric("nope")


def test_a_result_for_a_question_that_is_not_in_the_questions_file_is_refused(toy: Lane, tmp_path: Path) -> None:
    qdir, work = lane_work(tmp_path)
    (qdir / "questions.json").write_text(json.dumps([{**question("zz"), "question_type": "toy-single"}]), encoding="utf-8")
    with pytest.raises(SystemExit, match="not in the questions file"):
        score.main(["--metric", "toy", "--work", str(work), "--questions", str(qdir / "questions.json")])


def test_the_ask_working_folder_is_emptied_before_every_ask(tmp_path: Path) -> None:
    from margin_bench.e2e import askphase

    folder = tmp_path / "cwd"
    (folder / "sub").mkdir(parents=True)
    (folder / "sub" / "left-by-the-last-ask.txt").write_text("x", encoding="utf-8")
    assert askphase.fresh_dir(folder) == folder and folder.is_dir() and not any(folder.iterdir())
