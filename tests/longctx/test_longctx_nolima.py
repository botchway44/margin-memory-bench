"""NoLiMa needle planting and pair building on an invented needle set and a made-up book. Offline."""

from __future__ import annotations

import json
from pathlib import Path

from margin_bench.longctx import nolima
from margin_bench.longctx.common import ARMS


def needle_set(path: Path) -> Path:
    data = [
        {"id": "0001", "reasoning_type": "world_knowledge", "needle": "Actually, {CHAR} lives next to {1}.", "character_set": ["Ann", "Bob"],
         "questions": {"onehop": "Which character has been to {2}?", "twohop": "Which character has been to {3}?"},
         "tests": {"T1": {"input_args": ["the Opera House", "Dresden", "Saxony"]}, "T2": {"input_args": ["the Louvre", "Paris", "France"]}}},
        {"id": "0002", "reasoning_type": "commonsense_knowledge", "needle": "{CHAR} is vegan.", "character_set": ["Cy"],
         "questions": {"onehop": "Which character cannot eat {1}?"}, "tests": {"T1": {"input_args": ["fish"]}}},
    ]
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_pairs_are_every_template_test_and_question(tmp_path: Path) -> None:
    pairs = nolima.load_pairs(needle_set(tmp_path / "n.json"))
    assert len(pairs) == 2 * 2 + 1
    first = pairs[0]
    assert first.id == "0001/T1/onehop" and first.needle == "Actually, Ann lives next to the Opera House." and first.question == "Which character has been to Dresden?"
    assert pairs[1].question == "Which character has been to Saxony?" and pairs[1].needle.startswith("Actually, Bob")  # the character follows the pair's index
    assert [p.book for p in pairs] == [0, 1, 2, 3, 4]
    assert pairs[4].needle == "Cy is vegan." and pairs[4].question == "Which character cannot eat fish?"


BOOK = " ".join(f"word{i}" for i in range(4000))


def test_haystack_has_the_requested_length_and_ends_at_a_word() -> None:
    h = nolima.haystack(BOOK, 500)
    assert len(h) <= 2000 and len(h) > 1900 and h.split()[-1].startswith("word")
    assert BOOK.startswith(h)


def test_plant_puts_the_needle_in_one_chunk_and_leaves_the_others() -> None:
    base = nolima.chunks(nolima.haystack(BOOK, 2000))
    needle = "Actually, Ann lives next to the Opera House."
    for depth in (0.0, 0.5, 1.0):
        planted, gold = nolima.plant(base, needle, depth)
        assert len(planted) == len(base) and needle in planted[gold]
        assert [p for i, p in enumerate(planted) if i != gold] == [p for i, p in enumerate(base) if i != gold]
        assert " ".join(planted[gold].replace(needle, " ").split()) == " ".join(base[gold].split())  # nothing of the chunk is lost
    assert nolima.plant(base, needle, 0.0)[1] == 0 and nolima.plant(base, needle, 1.0)[1] == len(base) - 1
    middle = nolima.plant(base, needle, 0.5)[1]
    assert abs(middle - len(base) // 2) <= 1


def test_plant_in_a_single_chunk_context() -> None:
    planted, gold = nolima.plant(["a b c"], "NEEDLE.", 0.5)
    assert gold == 0 and len(planted) == 1 and "NEEDLE." in planted[0]


def test_tables_have_the_primary_row_first() -> None:
    rows = [{"pair": f"p{i}", "template": "t", "reasoning": "world_knowledge", "hop": "onehop", "len": length, "depth": depth, "chunks": 9,
             "rank": {arm: r for arm, r in zip(ARMS, (0, 1, 1))}} for i in range(3) for length in (1000, 4000) for depth in (0.0, 0.5)]
    text = nolima.tables(rows)
    assert text.startswith("## Primary comparison") and "recall@8 by depth" in text and "| 4K to 32K |" in text
