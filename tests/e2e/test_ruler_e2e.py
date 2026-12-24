"""RULER qa_2 and vt end to end on Margin: the converter, the synthetic variable-tracking generator, the shared feed, and RULER's own two metrics. Offline: invented data, the fake margin-cli, no model."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

import pytest

from margin_bench.e2e import feed, paths, provenance, score
from margin_bench.e2e.analysis import outcomes
from margin_bench.e2e.results import Key, ResultStore
from margin_bench.longctx import convert_litm as litm
from margin_bench.longctx import convert_ruler as conv
from margin_bench.longctx import ruler_qa, ruler_vt
from margin_bench.retrieval.longmemeval import Question, parse

from .fakecli_helpers import commands, drive
from .test_run import fake_result

SEED = 7


def hotpot_item(i: int, answer: str | None = None) -> dict[str, object]:
    """An invented HotpotQA-shaped question: two supporting paragraphs and eight distractors."""
    answer = answer if answer is not None else f"Quillon{i:04d}"
    context = [[f"Place {i} a", [f"Place {i} a is known for its {answer}.", " It lies by a lake."]], [f"Place {i} b", [f"Place {i} b borders place {i} a.", " Farms cover it."]]]
    context += [[f"Filler {i} {k}", [f"Filler {i} {k} is about farms and weather.", f" Serial {i}-{k}."]] for k in range(8)]
    return {"_id": f"id{i}", "question": f"What is place {i} a known for?", "answer": answer, "supporting_facts": [[f"Place {i} a", 0], [f"Place {i} b", 0]], "context": context, "type": "bridge", "level": "hard"}


def dataset(n: int = 200) -> list[object]:
    data: list[object] = [hotpot_item(i) for i in range(n)]
    data[3] = hotpot_item(3, "yes")  # a yes/no answer
    return data


@pytest.fixture(scope="module")
def converted() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    qa_q, qa_s, _, _, _ = conv.convert_qa(dataset(), 2, SEED, 6000)
    vt_q, vt_s, _ = conv.convert_vt(2, SEED, 6000)
    return qa_q + vt_q, qa_s + vt_s


def accepted_of(row: dict[str, object]) -> list[str]:
    value = row["accepted"]
    assert isinstance(value, list)
    return [str(v) for v in value]


def questions_of(rows: list[dict[str, object]]) -> list[Question]:
    return parse(json.dumps(rows))


def feed_bytes(question: Question) -> str:
    return "".join(feed.mode1(question).files.values())


def test_the_feed_bytes_carry_no_flag_id_depth_or_task_word(converted: tuple[list[dict[str, object]], list[dict[str, object]]]) -> None:
    rows, _ = converted
    for q in questions_of(rows)[::5]:
        text = feed_bytes(q)
        for word in ("has_answer", "gold", "depth", "bundle", "rq-b", "rv-b", q.id, "ruler", "hotpot", "qa_2", "variable tracking", "memorize", "supporting"):
            assert word not in text.lower(), word
        assert text.count("Noted.") == len([t for s in q.sessions for t in s.turns if t.role == "assistant"])
        assert q.answer == ""  # the right answers are in side.json only


def test_right_answers_live_only_in_side_json(converted: tuple[list[dict[str, object]], list[dict[str, object]]]) -> None:
    rows, side = converted
    assert all(r["answer"] == "" for r in rows) and all(r["accepted"] for r in side)
    assert {r["metric"] for r in side if r["task"] == "qa_2"} == {"string_match_part"} and {r["metric"] for r in side if r["task"] == "vt"} == {"string_match_all"}
    assert all("Quillon" not in str(r["question"]) for r in rows)  # the question text does not hold the answer either


def test_the_two_golds_of_a_qa_question_are_flagged_and_nothing_else(converted: tuple[list[dict[str, object]], list[dict[str, object]]]) -> None:
    rows, side = converted
    by_id = {str(r["question_id"]): r for r in side}
    for q in [q for q in questions_of(rows) if q.id.startswith("rq-")]:
        flagged = [t for s in q.sessions for t in s.turns if t.has_answer]
        row = by_id[q.id]
        assert len(flagged) == 2 and all(re.search(r"Place \d+ [ab]", t.content) for t in flagged)
        assert any(accepted_of(row)[0] in t.content for t in flagged)
        units = [t.content for s in q.sessions for t in s.turns if t.role == "user"]
        assert units.index(flagged[0].content) == row["gold_position"] or units.index(flagged[1].content) == row["gold_position"]


def test_each_bundle_covers_every_depth_slot_and_ALL_the_evidence_of_a_question_sits_in_its_band(converted: tuple[list[dict[str, object]], list[dict[str, object]]]) -> None:
    _, side = converted
    for bundle in ("rq-b01", "rq-b02", "rv-b01", "rv-b02"):
        rows = [r for r in side if r["bundle"] == bundle]
        assert len(rows) == 10 and sorted(int(str(r["depth_slot"])) for r in rows) == list(range(10))  # Latin square coverage
        for r in rows:
            total = int(str(r["passages_in_bundle" if "passages_in_bundle" in r else "lines_in_bundle"]))
            slot = int(str(r["depth_slot"]))
            low, high = slot * total // 10, (slot + 1) * total // 10 - 1
            raw = r["chain_positions"] if r["task"] == "vt" else [r["gold_position"], r["second_gold_position"]]
            assert isinstance(raw, list)
            positions = [int(str(p)) for p in raw]
            assert len(set(positions)) == len(positions) and all(low <= p <= high for p in positions)  # the whole evidence is in the slot's tenth
            assert float(str(r["min_depth"])) <= float(str(r["depth"])) <= float(str(r["max_depth"])) and float(str(r["max_depth"])) - float(str(r["min_depth"])) < 0.12
    assert {litm.slot_order(b)[0] for b in range(10)} == set(range(10))


def test_every_question_of_a_bundle_shares_one_feed_with_identical_bytes(converted: tuple[list[dict[str, object]], list[dict[str, object]]]) -> None:
    rows, _ = converted
    qs = questions_of(rows)
    assert {q.feed_id for q in qs} == {"rq-b01", "rq-b02", "rv-b01", "rv-b02"} and len(qs) == 40
    for bundle in ("rq-b01", "rv-b02"):
        same = [q for q in qs if q.feed_id == bundle]
        assert len({feed_bytes(q) for q in same}) == 1 and len({feed.mode1(q).question_chat for q in same}) == 1
    assert len({feed.mode1(q).question_chat for q in qs}) == 4


def test_yes_no_and_answerless_questions_are_skipped_and_counted() -> None:
    data = dataset()
    data[4] = hotpot_item(4, "NotInThePassage")
    data[4]["answer"] = "Zzyzx Nowhere"  # not in either gold paragraph
    skips: Counter[str] = Counter()
    seen = [ruler_qa.parse(i, row) for i, row in enumerate(data[:8])]
    for r in seen:
        if isinstance(r, str):
            skips[r] += 1
    assert skips == Counter({"yes/no or very short answer": 1, "answer not in either gold paragraph": 1})
    broken = hotpot_item(5)
    broken["supporting_facts"] = [["Place 5 a", 0], ["Nowhere", 0]]
    assert ruler_qa.parse(5, broken) == "a supporting paragraph is missing from the context"


def test_a_question_whose_answer_appears_in_the_question_is_skipped_and_counted() -> None:
    named = hotpot_item(6, "Place 6 a")  # a comparison question names its answer
    named["question"] = "Which is older, Place 6 a or Place 6 b?"
    assert ruler_qa.parse(6, named) == "answer appears in the question"
    assert isinstance(ruler_qa.parse(7, hotpot_item(7)), ruler_qa.Hotpot)
    data = dataset()
    for i in range(1, 200, 2):  # every odd question names its answer
        item = hotpot_item(i)
        item["question"] = f"Is Place {i} a known for {item['answer']}?"
        data[i] = item
    _, side, _, skips, _ = conv.convert_qa(data, 2, SEED, 6000)
    assert skips["answer appears in the question"] > 0 and all(int(str(r["hotpot_index"])) % 2 == 0 for r in side)


def test_the_padding_is_added_one_paragraph_at_a_time() -> None:
    picked = [h for h in (ruler_qa.parse(i, hotpot_item(i)) for i in range(20, 30)) if isinstance(h, ruler_qa.Hotpot)]
    spare = [h for h in (ruler_qa.parse(i, hotpot_item(i)) for i in range(40, 60)) if isinstance(h, ruler_qa.Hotpot)]
    base = sum(len(ruler_qa.unit(p)) for h in picked for p in h.own)
    units, _, padding = ruler_qa.build(0, SEED, picked, spare, base + 150)
    assert 1 <= padding <= 3 and sum(len(u) for u in units) < base + 150 + max(len(u) for u in units)


def test_a_gold_paragraph_shared_with_another_question_of_the_bundle_is_skipped() -> None:
    a = ruler_qa.parse(1, hotpot_item(1))
    twin = hotpot_item(2, "Quillon0001")
    first = hotpot_item(1)["context"]
    assert isinstance(first, list) and isinstance(twin["context"], list)
    twin["context"] = [first[0], *twin["context"][1:]]  # the paragraph "Place 1 a" is also gold here
    twin["supporting_facts"] = [["Place 1 a", 0], ["Place 2 b", 0]]
    b = ruler_qa.parse(2, twin)
    assert isinstance(a, ruler_qa.Hotpot) and isinstance(b, ruler_qa.Hotpot)
    skips: Counter[str] = Counter()
    assert not ruler_qa.accept(b, [a], skips) and skips == Counter({"gold paragraph shared with another question of the bundle": 1})
    assert ruler_qa.accept(a, [], Counter())


def brute_force(lines: list[str], value: str) -> set[str]:
    """An independent solver: repeat over the assignments until nothing new holds the value."""
    holds: set[str] = set()
    for _ in range(len(lines)):
        for line in lines:
            m = re.fullmatch(r"VAR ([A-Z]+) = (\d+|VAR [A-Z]+)", line)
            if m and (m.group(2) == value or (m.group(2).startswith("VAR ") and m.group(2)[4:] in holds)):
                holds.add(m.group(1))
    return holds


def test_each_vt_chain_answer_equals_a_brute_force_solver_over_the_fed_text(converted: tuple[list[dict[str, object]], list[dict[str, object]]]) -> None:
    rows, side = converted
    by_id = {str(r["question_id"]): r for r in side}
    for q in [q for q in questions_of(rows) if q.id.startswith("rv-b01")]:
        lines = [line for s in q.sessions for t in s.turns if t.role == "user" for line in t.content.split("\n")]
        row = by_id[q.id]
        names = accepted_of(row)
        assert brute_force(lines, str(row["value"])) == set(names)
        assert len(names) == ruler_vt.HOPS + 1 and str(row["value"]) in q.text
        assert not any(name in q.text for name in names)
        assert not any(t.has_answer for s in q.sessions for t in s.turns if t.role == "assistant")
        flagged = "\n".join(t.content for s in q.sessions for t in s.turns if t.has_answer)
        assert all(name in flagged for name in names)


def test_vt_chains_are_in_order_after_their_first_line_and_the_filler_has_no_variables(converted: tuple[list[dict[str, object]], list[dict[str, object]]]) -> None:
    _, side = converted
    for r in [r for r in side if r["task"] == "vt"]:
        raw_positions = r["chain_positions"]
        assert isinstance(raw_positions, list)
        positions = [int(str(p)) for p in raw_positions]
        assert positions == sorted(positions) and positions[0] == r["gold_position"] and len(set(positions)) == ruler_vt.HOPS + 1
    rng = random.Random(1)
    for _ in range(200):
        line = ruler_vt.filler_line(rng)
        assert "VAR" not in line and not re.search(r"[A-Z]{2}|\d", line)


def test_vt_names_the_decoys_and_extra_names_fail_the_strict_metric_but_not_the_official_one(converted: tuple[list[dict[str, object]], list[dict[str, object]]]) -> None:
    _, side = converted
    row = next(r for r in side if r["task"] == "vt")
    names = accepted_of(row)
    raw_decoys = row["decoys"]
    assert isinstance(raw_decoys, list)
    decoys = [str(d) for d in raw_decoys]
    assert len(decoys) == 45 and not set(decoys) & set(names)
    same_bundle = {n for r in side if r["bundle"] == row["bundle"] for n in accepted_of(r)}
    assert set(decoys) | set(names) == same_bundle
    right = score.Right("string_match_all", tuple(names), tuple(decoys))
    dump = ", ".join(sorted(same_bundle))
    assert score.ruler_score(dump, right) == 1.0 and score.extra_variables(dump, right) == 45  # RULER's metric alone is gamed by listing everything
    assert score.ruler_score(", ".join(names), right, whole=True) == 1.0 and score.extra_variables(", ".join(names), right) == 0
    assert score.extra_variables(", ".join([*names, decoys[0]]), right) == 1


def test_a_row_records_the_units_that_hold_the_answer_without_a_flag() -> None:
    from margin_bench.longctx.ruler_common import QSpec, assemble

    units = ["Document:\nA\nthe prize is Quillon", "Document:\nB\nsomething else", "Document:\nC\nQUILLON again"]
    _, side, _ = assemble("rq-b99", units, [QSpec("q?", "qa_2", ("Quillon",), frozenset({0}))], "qa_2")
    assert side[0]["answer_in_other_units"] == 1


def test_a_small_token_target_is_refused_not_crashed() -> None:
    with pytest.raises(ruler_vt.ConvertError, match="too little filler"):
        ruler_vt.build(0, SEED, 200)
    for number in range(10):
        ruler_vt.build(number, SEED, 3500)  # the smallest accepted size works for every slot


def test_the_solver_handles_shuffled_lines_chains_with_the_same_prefix_and_other_values() -> None:
    lines = ["VAR C = VAR B", "VAR A = 111", "VAR B = VAR A", "VAR D = 222", "VAR E = VAR D", "VAR F = 1110"]
    assert ruler_vt.solve(lines, "111") == {"A", "B", "C"} and ruler_vt.solve(lines, "222") == {"D", "E"} and brute_force(lines, "111") == {"A", "B", "C"}


def test_a_bundle_is_near_the_token_target_within_five_percent() -> None:
    _, _, infos, _, _ = conv.convert_qa(dataset(), 1, SEED, 9000)
    _, _, vt_infos = conv.convert_vt(1, SEED, 9000)
    for info in [*infos, *vt_infos]:
        assert 0.95 * 9000 <= int(str(info["tokens_estimate"])) <= 1.05 * 9000, info


def test_the_converter_refuses_a_folder_inside_a_git_checkout(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    with pytest.raises(SystemExit, match="inside a git checkout"):
        conv.main(["--out", str(tmp_path / "out"), "--vt-bundles", "1", "--qa-bundles", "0"])


def test_the_converter_writes_the_pin_and_the_files_for_vt_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "o"
    assert conv.main(["--out", str(out), "--vt-bundles", "1", "--qa-bundles", "0", "--tokens", "6000"]) == 0
    data = json.loads((out / "side.json").read_text(encoding="utf-8"))
    assert data["settings"]["variant"] == "ruler" and data["settings"]["source"]["commit"] and len(data["settings"]["source"]["files"]) == 5 and data["settings"]["ruler_settings"]["vt"]["num_hops"] == 4
    assert "vt rv-b01-q" in capsys.readouterr().out
    assert provenance.dataset_source(out / "questions.json") == provenance.RULER_SOURCE and "LongMemEval" not in provenance.RULER_SOURCE


def test_the_work_folder_words_of_the_benchmark_are_refused() -> None:
    for word in ("ruler", "vt", "variable", "hotpot", "qa2", "filler", "bundle"):
        assert word in paths.revealing_words(Path(f"/x/a-{word}-b"))
    for fine in ("devtools", "devtest", "envtest", "convtest", "nvtop-logs", "pvt-notes", "qa2024", "helmet", "palmer"):  # short words match as whole tokens only
        assert paths.revealing_words(Path(f"/x/{fine}")) == [], fine
    assert paths.revealing_words(Path("/x/a-lme-b")) == ["lme"] and paths.revealing_words(Path("/x/qa2/run")) == ["qa2"] and paths.revealing_words(Path("/x/vt")) == ["vt"]


@pytest.fixture
def small(tmp_path: Path, converted: tuple[list[dict[str, object]], list[dict[str, object]]]) -> Path:
    path = tmp_path / "questions.json"
    path.write_text(json.dumps([q for q in converted[0] if q["feed_id"] == "rv-b01"]), encoding="utf-8")
    return path


def test_a_shared_vt_feed_is_fed_once_and_asked_ten_times(tmp_path: Path, small: Path) -> None:
    assert drive(tmp_path, small, "--mode", "1", "--window", "4096", "--arm", "margin") == 0
    assert commands(tmp_path, "ingest") == 1 and commands(tmp_path, "ask") == 10 and len(list((tmp_path / "work" / "stores").glob("*.fed.json"))) == 1


@pytest.mark.parametrize(
    ("response", "metric", "accepted", "expected"),
    [
        ("Paris", "string_match_part", ("paris",), 1.0),  # case-insensitive substring
        ("It is the city of PARIS.", "string_match_part", ("Rome", "Paris"), 1.0),  # any accepted answer
        ("Rome", "string_match_part", ("Paris",), 0.0),
        ("<think>maybe Paris</think>Rome", "string_match_part", ("Paris",), 0.0),  # the thinking is cut out first
        ("AAAAA, BBBBB, CCCCC, DDDDD, EEEEE", "string_match_all", ("AAAAA", "BBBBB", "CCCCC", "DDDDD", "EEEEE"), 1.0),
        ("aaaaa bbbbb ccccc", "string_match_all", ("AAAAA", "BBBBB", "CCCCC", "DDDDD", "EEEEE"), 0.6),  # a fraction, case-insensitive
        ("", "string_match_all", ("AAAAA",), 0.0),
    ],
)
def test_the_two_ruler_metrics(response: str, metric: str, accepted: tuple[str, ...], expected: float) -> None:
    assert score.ruler_score(response, score.Right(metric, accepted)) == pytest.approx(expected)


def test_the_ruler_metric_is_a_raw_substring_and_the_strict_variant_wants_whole_words() -> None:
    right = score.Right("string_match_part", ("1986",))
    assert score.ruler_score("in 19861", right) == 1.0 and score.ruler_score("in 19861", right, whole=True) == 0.0 and score.ruler_score("in 1986.", right, whole=True) == 1.0
    with pytest.raises(ValueError):
        score.ruler_score("x", score.Right("string_match_all", ()))
    with pytest.raises(ValueError):
        score.ruler_score("x", score.Right("rouge", ("x",)))


def test_the_scorer_reads_the_right_answers_from_side_json_and_the_analysis_reads_the_verdicts(tmp_path: Path, converted: tuple[list[dict[str, object]], list[dict[str, object]]]) -> None:
    rows, side = converted
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "questions.json").write_text(json.dumps(rows), encoding="utf-8")
    (folder / "side.json").write_text(json.dumps({"settings": {"variant": "ruler"}, "questions": side}), encoding="utf-8")
    vt = next(r for r in side if r["task"] == "vt")
    qa = next(r for r in side if r["task"] == "qa_2")
    work = tmp_path / "work"
    store = ResultStore(work)
    names = accepted_of(vt)
    for qid, said in ((vt["question_id"], ", ".join(names[:4])), (qa["question_id"], f"{accepted_of(qa)[0]}!")):
        key = Key(str(qid), 1, 65536, "margin", False)
        store.write(key, fake_result(key, said))
    assert score.main(["--work", str(work), "--questions", str(folder / "questions.json")]) == 0
    got = {o.qid: o for o in outcomes.load(work).get(("margin", 1, 65536)).values()}
    assert got[str(vt["question_id"])].correct is False and got[str(qa["question_id"])].correct is True
    verdict = json.loads((work / "judged" / Key(str(vt["question_id"]), 1, 65536, "margin", False).relative().relative_to("results")).read_text(encoding="utf-8"))
    assert verdict["score"] == pytest.approx(0.8) and verdict["metric"] == "string_match_all" and verdict["official"] is False


def test_the_scorer_refuses_a_side_file_inside_the_work_folder_and_an_empty_accepted_list(tmp_path: Path, converted: tuple[list[dict[str, object]], list[dict[str, object]]]) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "questions.json").write_text(json.dumps(converted[0][:2]), encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    (work / "side.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="--side .* is inside --work"):
        score.main(["--work", str(work), "--questions", str(folder / "questions.json"), "--side", str(work / "side.json")])
    bad = {"questions": [{"question_id": converted[0][0]["question_id"], "metric": "string_match_part", "accepted": []}]}
    (folder / "side.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SystemExit, match="empty `accepted`"):
        score.main(["--work", str(work), "--questions", str(folder / "questions.json")])


def test_a_questions_file_without_answers_and_without_side_json_is_refused(tmp_path: Path, converted: tuple[list[dict[str, object]], list[dict[str, object]]]) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "questions.json").write_text(json.dumps(converted[0][:2]), encoding="utf-8")
    (tmp_path / "work").mkdir()
    with pytest.raises(SystemExit, match="no answer"):
        score.main(["--work", str(tmp_path / "work"), "--questions", str(folder / "questions.json")])
