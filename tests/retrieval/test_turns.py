"""Pages (one user turn plus the replies after it): their ids, their gold, collapsing a page ranking to sessions, and the FTS5 and hybrid page arms
on a small hand-worked haystack. The FTS5 tests need a Margin checkout (MARGIN_REPO)."""

from __future__ import annotations

import pytest

from margin_bench.retrieval.arms_dense import cut, rrf
from margin_bench.retrieval.longmemeval import Question, Session, Turn
from margin_bench.retrieval.turns import Page, PageFts5Arm, PageHybridArm, assistant_scored, collapse, page_gold, pages_of, session_pages


def turn(role: str, content: str, answer: bool = False) -> Turn:
    return Turn(role, content, answer)


def question(sessions: tuple[Session, ...], gold: frozenset[str], text: str = "which cat") -> Question:
    return Question("q1", "single-session-user", text, "2023/05/30", "x", False, gold, sessions)


GREETING = Session(
    "answer_s1",
    "d",
    (
        turn("assistant", "Hello there"),
        turn("user", "I adopted a tabby cat named Miso", True),
        turn("assistant", "Lovely name"),
        turn("assistant", "Anything else?"),
        turn("user", "no thanks"),
        turn("assistant", "bye"),
    ),
)
OTHER = Session("s2", "d", (turn("user", "my car is blue"), turn("assistant", "nice")))


def test_a_page_is_a_user_turn_and_the_replies_after_it_and_an_opening_reply_gets_an_empty_user_part():
    pages = session_pages(GREETING, 0)

    assert [(p.id, p.user, p.assistant, p.has_answer) for p in pages] == [
        ("0:0", "", "Hello there", False),
        ("0:1", "I adopted a tabby cat named Miso", "Lovely name Anything else?", True),
        ("0:2", "no thanks", "bye", False),
    ]


def test_page_ids_are_by_position_so_a_session_listed_twice_is_two_sets_of_pages():
    q = question((OTHER, OTHER), frozenset())

    assert [p.id for p in pages_of(q)] == ["0:0", "1:0"]


def test_gold_pages_are_the_flagged_pages_of_gold_sessions_only():
    flagged_elsewhere = Session("s3", "d", (turn("user", "cat", True),))
    q = question((GREETING, OTHER, flagged_elsewhere), frozenset({"answer_s1"}))

    assert page_gold(q, pages_of(q)) == {"0:1"}


def test_a_flag_on_the_assistant_turn_makes_the_page_gold_too():
    s = Session("answer_s9", "d", (turn("user", "tell me", True), turn("assistant", "the code is 42", True), turn("user", "ok")))
    q = question((s,), frozenset({"answer_s9"}))

    assert page_gold(q, pages_of(q)) == {"0:0"}


def test_collapse_puts_a_session_where_its_best_page_sits_and_sessions_without_pages_last():
    empty = Session("s_empty", "d", ())
    q = question((OTHER, GREETING, empty), frozenset({"answer_s1"}))
    pages = pages_of(q)  # 0:0 | 1:0 1:1 1:2 (greeting, adopted, thanks)
    order = [2, 0, 3]  # page indexes: 1:1, 0:0, 1:2

    assert [p.id for p in (pages[i] for i in order)] == ["1:1", "0:0", "1:2"]
    assert collapse(q, pages, order) == ["answer_s1", "s2", "s_empty"]


def test_collapse_keeps_both_copies_of_a_duplicated_session_as_separate_documents():
    q = question((OTHER, OTHER), frozenset())

    assert collapse(q, pages_of(q), [1, 0]) == ["s2", "s2"]


def test_cut_splits_at_spaces_and_cuts_a_longer_word():
    assert cut("aaa bbb ccc", 7) == ["aaa bbb", "ccc"]
    assert cut("abcdefghij", 4) == ["abcd"]
    assert cut("   ", 10) == []


@pytest.mark.needs_margin
def test_fts_pages_rank_the_page_with_the_words_first_and_complete_the_list():
    q = question((GREETING, OTHER), frozenset({"answer_s1"}), text="tabby cat Miso")
    arm = PageFts5Arm("both")
    arm.index(q)

    assert arm.pages[arm.positions(q)[0]].id == "0:1"
    assert sorted(arm.positions(q)) == list(range(len(arm.pages)))


@pytest.mark.needs_margin
def test_the_assistant_column_is_searched_only_for_both():
    q = question((GREETING, OTHER), frozenset({"answer_s1"}), text="Lovely")
    both, user = PageFts5Arm("both"), PageFts5Arm("user")
    both.index(q)
    user.index(q)

    assert [both.pages[i].id for i in both.matches(q)] == ["0:1"]
    assert user.matches(q) == []


class FakeDense:
    """A dense arm whose ranking is given."""

    name = "fake dense"

    def __init__(self, order: list[int]) -> None:
        self.order = order

    def index(self, question: Question) -> None: ...

    def positions(self, question: Question) -> list[int]:
        return self.order


class FakeFts:
    name = "fake fts"

    def __init__(self, matched: list[int], total: int) -> None:
        self.matched = matched
        self.pages = [Page(f"0:{i}", 0, "", "", False) for i in range(total)]

    def index(self, question: Question) -> None: ...

    def matches(self, question: Question) -> list[int]:
        return self.matched


def test_rrf_depth_cuts_each_list_before_fusing():
    # list A = [0, 1, 2], list B = [2, 1, 0]; depth 1 keeps only each list's first: 0 and 2 tie at 1/61, the smaller position first
    assert rrf([[0, 1, 2], [2, 1, 0]], depth=1) == [0, 2]
    # depth 3: 1 scores 2/62 = 0.032258; 0 and 2 score 1/61 + 1/63 = 0.032260 each, so they come first, the smaller position first
    assert rrf([[0, 1, 2], [2, 1, 0]], depth=3) == [0, 2, 1]


def test_hybrid_at_depth_two_drops_what_each_list_ranks_third_and_completes_the_rest():
    arm = PageHybridArm(FakeFts([3, 0, 1], 5), FakeDense([4, 3, 0, 1, 2]), depth=2)

    # fts first two [3, 0], dense first two [4, 3]: 3 = 1/61 + 1/62, 4 = 1/61, 0 = 1/62; then the unseen 1 and 2 in order
    assert arm.positions(question((OTHER,), frozenset())) == [3, 4, 0, 1, 2]


def test_a_question_whose_evidence_is_only_in_the_assistants_reply_is_scored_by_the_assistant_scope_with_its_own_gold():
    s = Session("answer_s5", "d", (turn("user", "recommend a book"), turn("assistant", "read Dune", True), turn("user", "thanks")))
    q = question((s, OTHER), frozenset({"answer_s5"}))

    assert not q.paper_scored()
    assert assistant_scored(q)
    assert page_gold(q, pages_of(q), assistant_scope=True) == {"0:0"}
    assert page_gold(q, pages_of(q)) == frozenset()  # the paper's gold sessions need evidence on a user turn


def test_the_assistant_scope_skips_questions_with_evidence_on_a_user_turn_and_abstention():
    assert not assistant_scored(question((GREETING,), frozenset({"answer_s1"})))  # user evidence: the paper scores it
    s = Session("answer_s5", "d", (turn("user", "x"), turn("assistant", "y", True)))
    abstain = Question("q1_abs", "single-session-assistant", "t", "d", "x", True, frozenset({"answer_s5"}), (s,))

    assert not assistant_scored(abstain)
