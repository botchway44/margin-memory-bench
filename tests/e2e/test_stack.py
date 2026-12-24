"""The scripted-stack dry run (C-434, slice S1): the adapter drives a REAL margin-cli and a REAL throwaway chat store against scripted model servers
(`margin_bench.e2e.fake_llama`; no model anywhere). Needs `uv`, `node` and a built margin-cli, so it only runs when selected and then FAILS, never skips, without them:

    MARGIN_REPO=<margin checkout> LME_E2E_STACK=1 MARGIN_CLI=<margin checkout>/ui/apps/margin-cli/dist/bin.js PATH=/opt/homebrew/opt/node@24/bin:$PATH uv run pytest -q tests/e2e/test_stack.py

Question q2 of the tiny fixture is used because none of its user turns has eight words, so the store's pin observer (which waits up to 20 s for an idle model
that a quiet store never has) skips every turn. Compaction numbers are worked out by hand next to the test that checks them.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from margin_bench.e2e import feed, run
from margin_bench.e2e.procs import LIVE_PORTS
from margin_bench.e2e.results import Key, ResultStore
from margin_bench.e2e.testing import TINY, compact_raw, margin_cli, write_script

pytestmark = pytest.mark.skipif(os.environ.get("LME_E2E_STACK") != "1", reason="the scripted-stack test runs when LME_E2E_STACK=1 (needs uv, node and MARGIN_CLI)")


@pytest.fixture(scope="module")
def cli() -> Path:
    for tool in ("uv", "node"):
        if shutil.which(tool) is None:
            pytest.fail(f"LME_E2E_STACK=1 needs `{tool}` on PATH")
    path = margin_cli()
    if path is None:
        pytest.fail("LME_E2E_STACK=1 needs MARGIN_CLI=<margin-cli>/dist/bin.js (built: npm run build:all in ui/apps/margin-cli)")
    return path


def args(cli: Path, work: Path, script: Path, questions: Path, *extra: str) -> list[str]:
    return ["--cli", str(cli), "--work", str(work), "--questions", str(questions), "--servers", "fake", "--script", str(script), *extra]


def result(work: Path, qid: str, mode: int, window: int, background: bool = False) -> dict[str, object]:
    return ResultStore(work).read(Key(qid, mode, window, "margin", background))


def leftovers(work: Path) -> list[str]:
    """Processes whose command line names this work folder: none may outlive the run (the fake servers get `--script <work>/...`, the CLI gets `--file <work>/...`)."""
    listing = subprocess.run(["ps", "-eo", "pid,command"], capture_output=True, text=True, check=True).stdout
    return [line for line in listing.splitlines() if str(work) in line and "ps -eo" not in line]


def live_port_words(argv: list[str]) -> list[str]:
    return [word for word in argv for port in LIVE_PORTS if f":{port}" in word or word == str(port)]


@pytest.mark.parametrize("mode", [1, 2])
def test_one_question_dry_run_gives_the_scripted_answer(cli: Path, tmp_path: Path, mode: int) -> None:
    work = tmp_path / "work"
    script = write_script(tmp_path)
    assert run.main(args(cli, work, script, TINY, "--mode", str(mode), "--window", "4096", "--ids", "q2")) == 0
    got = result(work, "q2", mode, 4096)
    assert got["answer"] == "Lisbon" and got["exit"] == "complete" and got["cli_exit_code"] == 0
    assert got["qid"] == "q2" and got["mode"] == mode and got["window"] == 4096 and got["arm"] == "margin" and got["background_jobs"] is False
    calls = got["tool_calls"]
    assert isinstance(calls, list) and len(calls) == 1
    assert calls[0]["name"] == "search_chats" and calls[0]["chars"] > 0 and calls[0]["isError"] is False
    assert got["compactions"] == [] and got["compaction_failed"] == 0
    assert isinstance(got["prompt_n"], int) and got["prompt_n"] > 0 and got["request_hashes"]
    versions = got["versions"]
    assert isinstance(versions, dict) and versions["background_jobs"] is False and versions["margin_cli_commit"] and versions["cli_run_start"]
    # mode 2 seeds the empty chats first, mode 1 only ingests; the question is asked with the date and without the working folder
    commands = got["commands"]
    assert isinstance(commands, list)
    names = [c[2] for c in commands[1:]]
    assert names == (["ingest", "snapshot", "stack", "ask"] if mode == 1 else ["seed", "ingest", "ingest", "ingest", "snapshot", "stack", "ask"])  # the feed's stack is commands[0]
    ask = commands[-1]
    assert "--no-cwd" in ask and ask[ask.index("--date") + 1] == "2024/03/02 (Sat) 10:00" and ask[ask.index("--conv") + 1] == (feed.neutral_tag("q2", "memory") if mode == 1 else feed.neutral_tag("q2", "memory") + "-q")
    # background jobs off: the stack got no --model, so the store's model gate is never free
    assert "--model" not in commands[0] and "--summary-url" in commands[0]
    # the store's pin observer must not wait 20 s per long user turn for a chat model that is not there (it made a 16K feed take about two hours)
    assert all(c[c.index("--background-jobs") + 1] == "off" for c in commands if "stack" in c[:3])
    # nothing named a live port, every child is gone
    assert all(not live_port_words(c) for c in commands)
    assert leftovers(work) == []
    # the chat server got temperature 0 and the seed through --settings, and no date text
    asked = [json.loads(line) for line in next((work / "logs").glob("*/servers-4096/chat-requests.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert asked and all(r["temperature"] == 0 and r["seed"] == 20261217 for r in asked)
    assert "Session date" not in json.dumps(asked)


def test_background_jobs_on_is_refused_because_the_feed_runs_without_the_chat_model(cli: Path, tmp_path: Path) -> None:
    work = tmp_path / "work"
    script = write_script(tmp_path)
    with pytest.raises(SystemExit, match="feed phase runs the summary model alone"):
        run.main(args(cli, work, script, TINY, "--mode", "1", "--window", "4096", "--ids", "q3", "--background-jobs", "on"))
    assert leftovers(work) == []


# Hand computation (docs: plan 2c). The CLI's estimate of a message is ceil(chars / 3.5): a user turn of 1250 characters is 358 tokens, an assistant turn of
# 700 characters is 200, so one pair is 558. The check runs before each user turn with the branch so far PLUS the coming user message; a compaction fires when
# that is above 0.7 x window AND there are more than 5 steps (the app keeps up to 5 steps, at most 3000 tokens: 5 steps are 1316 tokens, so 5 are kept).
#   window 4096, limit 2867.2:  turn 4: 6 messages 1674 + 358 = 2032 no.  turn 5: 8 messages 2232 + 358 = 2590 no.  turn 6: 10 messages 2790 + 358 = 3148 yes, 10 steps.
#       After it: 5 kept steps 1316 plus a summary of about 150 tokens; turn 7 adds a pair (558): 2024 + 358 = 2382 no.  The question adds about 10: no.  => 1 in the feed, 0 asking.
#   window 2048, limit 1433.6:  turn 3: 4 messages 1116 + 358 = 1474 would fire, but only 4 steps: nothing to fold.  turn 4: 6 messages 1674 + 358 = 2032 yes, 6 steps.
#       After it: 1316 + summary; every later pair makes it 1874 + summary + 358 > 1433, with 7 steps: yes at turns 5, 6, 7.  The question: 1874 + summary > 1433: yes.
#       => 4 in the feed (turns 4, 5, 6, 7), 1 asking.
#   The question itself: the real request also carries the system prompt, the default principles and the tool definitions, which the app's compaction estimate does not
#   count (the plan says so in 2c). At window 4096 that makes the question's request 4840 tokens, above the 0.85 x window request limit, so margin-cli summarizes the older
#   part in that request only (kind "midrun", no episode saved). At 2048 the auto check fires first. The windows of the real runs (16K and up) are not near this.
# The first event's tokensBefore is the branch alone: window 4096 turn 6: 10 messages x (558 / 2) = 2790; window 2048 turn 4: 6 messages = 1674 (plus the system message and
# the working-directory note, well under 250).
@pytest.mark.parametrize("window,feed_turns,ask_count,first_before", [(2048, [4, 5, 6, 7], 1, 1674), (4096, [6], 0, 2790)])
def test_compaction_events_equal_the_hand_computed_counts(cli: Path, tmp_path: Path, window: int, feed_turns: list[int], ask_count: int, first_before: int) -> None:
    questions = tmp_path / "compact.json"
    questions.write_text(json.dumps(compact_raw(7)), encoding="utf-8")
    work = tmp_path / "work"
    script = write_script(tmp_path)
    assert run.main(args(cli, work, script, questions, "--mode", "1", "--window", str(window))) == 0
    got = result(work, "cq", 1, window)
    events = got["compactions"]
    assert isinstance(events, list)
    feed = [e for e in events if e["phase"] == "feed"]
    asking = [e for e in events if e["phase"] == "ask" and e["kind"] == "auto"]
    midrun = [e for e in events if e["phase"] == "ask" and e["kind"] == "midrun"]
    assert len(feed) == len(feed_turns) and len(asking) == ask_count and len(midrun) == (1 if window == 4096 else 0)
    assert [e["episode"] for e in feed] == list(range(1, len(feed_turns) + 1))
    assert first_before <= feed[0]["tokensBefore"] <= first_before + 250
    assert all(e["tokensAfter"] < e["tokensBefore"] for e in events) and got["compaction_failed"] == 0 and got["answer"] == "Note zero."
    assert got["padded_turns"] == []


def test_a_killed_run_resumes_and_skips_the_finished_question(cli: Path, tmp_path: Path) -> None:
    work = tmp_path / "work"
    script = write_script(tmp_path)
    common = args(cli, work, script, TINY, "--mode", "1", "--window", "4096", "--ids", "q2,q3")
    runner = subprocess.Popen([sys.executable, "-m", "margin_bench.e2e.run", *common], cwd=Path(__file__).resolve().parents[2], stdout=subprocess.PIPE, text=True, start_new_session=True)
    done = work / Key("q2", 1, 4096, "margin", False).relative()
    deadline = time.monotonic() + 240
    while not done.is_file():
        assert runner.poll() is None and time.monotonic() < deadline, "the first question never finished"
        time.sleep(0.2)
    os.killpg(runner.pid, signal.SIGTERM)  # killed in the middle of the second question; SIGTERM lets it stop its children on the way out
    runner.wait(timeout=60)
    finished = done.read_bytes()
    assert not (work / Key("q3", 1, 4096, "margin", False).relative()).exists()  # killed in the middle of the second question (it takes seconds; the signal is sent within 0.2 s)
    assert leftovers(work) == []
    again = subprocess.run([sys.executable, "-m", "margin_bench.e2e.run", *common], cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=300, check=True)
    assert again.stdout.splitlines()[0] == "2 runs, 1 finished, 1 to do"
    assert done.read_bytes() == finished  # the finished question was not run again
    assert result(work, "q3", 1, 4096)["answer"] == "Porto and Faro"
    assert leftovers(work) == []
