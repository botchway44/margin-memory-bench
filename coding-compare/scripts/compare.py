#!/usr/bin/env python3
"""Muse vs Qwen comparison store (owner, 2026-12-19: every task is done by both models; keep the results for 20+ tasks to write an article and blog post).

  compare.py add --task ID --title T --model qwen|muse --run N --trace FILE [--start FILE] [--assist "what I added"] [--outcome ok|partial|failed]
                 [--plants-caught 2 --plants-total 3] [--tests "34 passed"] [--brief-words N] [--notes "..."]
      measures the run from its trace (turns, tool errors, tokens, decode speed, thinking, wall time), copies the trace into traces/, appends to results.jsonl
  compare.py table [--task ID]    one markdown table of every run (or one task)
  compare.py tasks                one line per task with both models side by side
"""
import argparse, json, shutil, sys, time
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results.jsonl"


def measure(trace: Path, start: Path | None) -> dict:
    rows = [json.loads(l) for l in trace.read_text(errors="replace").splitlines() if l.strip().startswith("{")]
    msgs = [r for r in rows if r.get("event") == "message"]
    tok = sum((r.get("timings") or {}).get("predicted_n", 0) for r in msgs)
    ms = sum((r.get("timings") or {}).get("predicted_ms", 0) for r in msgs)
    calls = sum(len(r.get("toolCalls", [])) for r in msgs)
    errs = sum(1 for r in rows if r.get("event") == "tool_result" and r.get("isError"))
    ends = [r for r in rows if r.get("event") == "run_end"]
    done = [r for r in rows if r.get("event") == "done"]
    wall = None
    if start and start.exists() and done:
        wall = round(done[-1]["t"] / 1000 - int(start.read_text().strip()))
    return {
        "turns": len(msgs), "tool_calls": calls, "tool_errors": errs, "tokens_written": tok,
        "decode_tok_s": round(tok / (ms / 1000), 1) if ms else None,
        "max_thinking_chars": max([len(r.get("reasoning", "")) for r in msgs] or [0]),
        "exit": ends[-1].get("exit") if ends else "none", "wall_s": wall,
    }


def load() -> list[dict]:
    return [json.loads(l) for l in RESULTS.read_text().splitlines() if l.strip()] if RESULTS.exists() else []


def cmd_add(a) -> None:
    rec = {"task": a.task, "title": a.title, "model": a.model, "run": a.run, "outcome": a.outcome, "assist": a.assist or "",
           "plants": f"{a.plants_caught}/{a.plants_total}" if a.plants_total is not None else "", "tests": a.tests or "",
           "brief_words": a.brief_words, "notes": a.notes or "", "recorded": time.strftime("%Y-%m-%d %H:%M")}
    if a.trace:
        t = Path(a.trace).expanduser()
        rec.update(measure(t, Path(a.start).expanduser() if a.start else None))
        dest = HERE / "traces" / f"{a.task}-{a.model}-run{a.run}.jsonl"
        shutil.copyfile(t, dest)
        rec["trace"] = f"traces/{dest.name}"
    with RESULTS.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print("recorded", a.task, a.model, "run", a.run, {k: rec.get(k) for k in ("turns", "tool_errors", "tokens_written", "decode_tok_s", "wall_s")})


def fmt(v) -> str:
    return "" if v is None else str(v)


def cmd_table(a) -> None:
    rs = [r for r in load() if not a.task or r["task"] == a.task]
    print("| Task | Model | Run | Outcome | Turns | Tool errors | Tokens | tok/s | Wall s | Think max | Plants | Assist |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rs:
        print("| " + " | ".join(fmt(r.get(k)) for k in ("task", "model", "run", "outcome", "turns", "tool_errors", "tokens_written", "decode_tok_s", "wall_s", "max_thinking_chars", "plants")) + f" | {r.get('assist','')[:80]} |")


def cmd_tasks(a) -> None:
    rs = load()
    for task in dict.fromkeys(r["task"] for r in rs):
        line = [task]
        for model in ("qwen", "muse"):
            mine = [r for r in rs if r["task"] == task and r["model"] == model]
            if not mine:
                line.append(f"{model}: -")
                continue
            line.append(f"{model}: {len(mine)} run(s), {sum(r.get('turns') or 0 for r in mine)} turns, {sum(r.get('tool_errors') or 0 for r in mine)} errs, {sum(r.get('wall_s') or 0 for r in mine)//60} min, last {mine[-1]['outcome']}")
        print(" | ".join(line))


p = argparse.ArgumentParser()
s = p.add_subparsers(dest="cmd", required=True)
ad = s.add_parser("add")
for flag in ("task", "model"):
    ad.add_argument(f"--{flag}", required=True)
ad.add_argument("--title", default="")
ad.add_argument("--run", type=int, required=True)
ad.add_argument("--trace")
ad.add_argument("--start")
ad.add_argument("--assist")
ad.add_argument("--outcome", default="ok")
ad.add_argument("--plants-caught", type=int)
ad.add_argument("--plants-total", type=int)
ad.add_argument("--tests")
ad.add_argument("--brief-words", type=int)
ad.add_argument("--notes")
rv = s.add_parser("review")
rv.add_argument("--task", required=True)
rv.add_argument("--model", required=True)
rv.add_argument("--run", type=int, required=True)
for flag in ("outcome", "assist", "tests", "notes"):
    rv.add_argument(f"--{flag}")
rv.add_argument("--plants-caught", type=int)
rv.add_argument("--plants-total", type=int)
tb = s.add_parser("table")
tb.add_argument("--task")
s.add_parser("tasks")
args = p.parse_args()
def cmd_review(a) -> None:
    rs = load()
    hit = [r for r in rs if r["task"] == a.task and r["model"] == a.model and r["run"] == a.run]
    if not hit:
        sys.exit("no such run")
    r = hit[0]
    for k in ("outcome", "assist", "tests", "notes"):
        if getattr(a, k) is not None:
            r[k] = getattr(a, k)
    if a.plants_total is not None:
        r["plants"] = f"{a.plants_caught}/{a.plants_total}"
    RESULTS.write_text("".join(json.dumps(x) + "\n" for x in rs))
    print("reviewed", a.task, a.model, a.run, r["outcome"])


{"add": cmd_add, "table": cmd_table, "tasks": cmd_tasks, "review": cmd_review}[args.cmd](args)
