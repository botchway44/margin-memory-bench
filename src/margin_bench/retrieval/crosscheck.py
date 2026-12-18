"""Cross-check of our metric code and BM25 against the authors' own (C-434). Not part of pytest.

LME_SRC=<folder with eval_utils.py> uv run --with 'numpy<2' --with rank-bm25 python -m margin_bench.retrieval.crosscheck
"""

import json
import os
import random
import sys

# a copy of the authors' src/retrieval/eval_utils.py and run_retrieval.py (github.com/xiaowu0162/LongMemEval): give the folder in LME_SRC
sys.path.insert(0, os.environ["LME_SRC"])
import numpy as np
from eval_utils import evaluate_retrieval  # THEIR code (numpy<2)
from rank_bm25 import BM25Okapi  # THEIR retriever library
from margin_bench.retrieval import data_dir
from margin_bench.retrieval.arms import OfficialBm25Arm
from margin_bench.retrieval.longmemeval import load
from margin_bench.retrieval.scoring import ndcg_any, recall_all, recall_any

qs = load(data_dir() / "longmemeval" / "longmemeval_s_cleaned.json")
raw = json.loads((data_dir() / "longmemeval" / "longmemeval_s_cleaned.json").read_text(encoding="utf-8"))
# 1. which questions does THEIR script score?
theirs = set()
for e in raw:
    if "_abs" in e["question_id"]:
        continue
    if not any(
        ("has_answer" in t) and t["has_answer"]
        for y in e["haystack_sessions"]
        for t in y
        if t["role"] == "user"
    ):
        continue
    theirs.add(e["question_id"])
ours = {q.id for q in qs if q.paper_scored()}
print("scored: theirs", len(theirs), "ours", len(ours), "same set:", theirs == ours)


# 2. THEIR gold ids and corpus ids, rebuilt exactly as run_retrieval.py does
def their_corpus(e):
    ids = []
    corpus = []
    for sid, sess in zip(e["haystack_session_ids"], e["haystack_sessions"]):
        corpus.append(" ".join(i["content"] for i in sess if i["role"] == "user"))
        cid = sid
        if "answer" in sid and all(
            not t["has_answer"] for t in sess if t["role"] == "user"
        ):
            cid = sid.replace("answer", "noans")
        ids.append(cid)
    return corpus, ids


byid = {q.id: q for q in qs}
KS = [1, 3, 5, 10, 30, 50]
# 3. metrics: random rankings, theirs vs ours
rng = random.Random(7)
worst = 0.0
n = 0
badany = badall = 0
for e in raw:
    if e["question_id"] not in theirs:
        continue
    corpus, cids = their_corpus(e)
    correct = list({c for c in cids if "answer" in c})
    q = byid[e["question_id"]]
    assert frozenset(correct) == q.paper_gold(), e["question_id"]
    for _ in range(3):
        rk = list(range(len(cids)))
        rng.shuffle(rk)
        ranked = [q.sessions[i].id for i in rk]
        for k in KS:
            a, b, c = evaluate_retrieval(rk, correct, cids, k=k)
            ma, mb, mc = (
                float(recall_any(ranked, q.paper_gold(), k)),
                float(recall_all(ranked, q.paper_gold(), k)),
                ndcg_any(ranked, q.paper_gold(), k),
            )
            badany += a != ma
            badall += b != mb
            worst = max(worst, abs(c - mc))
            n += 1
print(
    "metric comparisons:",
    n,
    "| recall_any mismatches",
    int(badany),
    "| recall_all mismatches",
    int(badall),
    "| max ndcg difference",
    worst,
)
# 4. our BM25 reproduction vs rank_bm25 scores
arm = OfficialBm25Arm()
maxdiff = 0.0
tie_changes = 0
m = 0
for e in raw[:200]:
    if e["question_id"] not in theirs:
        continue
    corpus, _ = their_corpus(e)
    q = byid[e["question_id"]]
    lib = BM25Okapi([d.split(" ") for d in corpus])
    ls = lib.get_scores(e["question"].split(" "))
    arm.index(q)
    mine = np.zeros(len(corpus))
    for w in q.text.split(" "):
        wt = arm._idf.get(w, 0.0)
        if wt == 0.0:
            continue
        for i, c in enumerate(arm._docs):
            f = c.get(w, 0)
            mine[i] += wt * (
                f * 2.5 / (f + 1.5 * (1 - 0.75 + 0.75 * arm._lengths[i] / arm._avgdl))
            )
    maxdiff = max(maxdiff, float(np.abs(ls - mine).max()))
    m += 1
print(
    "BM25 score comparison on",
    m,
    "questions: max abs difference between rank_bm25 and our reproduction =",
    maxdiff,
)
