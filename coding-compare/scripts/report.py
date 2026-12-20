#!/usr/bin/env python3
"""Build report.md from results.jsonl, bench.jsonl and tasks.json (the data for the article and blog post). Usage: report.py [OUT]"""
import json, sys
from pathlib import Path

HERE = Path(__file__).parent
rows = [json.loads(l) for l in (HERE / "results.jsonl").read_text().splitlines() if l.strip()]
bench = [json.loads(l) for l in (HERE / "bench.jsonl").read_text().splitlines() if l.strip()] if (HERE / "bench.jsonl").exists() else []
tasks = json.load(open(HERE / "tasks.json"))["tasks"]
out = []
P = out.append


def mine(task, model):
    return [r for r in rows if r["task"] == task and r["model"] == model]


def tot(rs, k):
    return sum(r.get(k) or 0 for r in rs)


P("# Muse Glimmer 30B vs Qwen4-35B-A3B on Margin's own coding tasks\n")
P("Same brief, same start commit, same turn limit, `--effort medium`, a fresh clone per model. First run uses the goal-level brief; after a failed run only what the failure showed is added and logged as assistance. Outcome is the coordinator's own re-run of the tests plus planted breaks.\n")
P("## Per task, side by side\n")
P("| Task | Kind | Model | Runs | Turns | Tool errors | Tokens | Wall min | Final outcome | Plants caught | Assistance needed |\n|---|---|---|---|---|---|---|---|---|---|---|")
for t in tasks:
    for m in ("qwen", "muse"):
        rs = mine(t["id"], m)
        if not rs:
            continue
        last = rs[-1]
        assist = "; ".join(f"r{r['run']}: {r['assist']}" for r in rs if r.get("assist") and r["assist"] != "none")[:200]
        P(f"| {t['id']} | {t['kind']} | {m} | {len(rs)} | {tot(rs,'turns')} | {tot(rs,'tool_errors')} | {tot(rs,'tokens_written')} | {round(tot(rs,'wall_s')/60) if tot(rs,'wall_s') else ''} | {last['outcome']} | {last.get('plants','')} | {assist} |")
P("\n## Totals\n")
P("| Model | Runs | Turns | Tool errors | Tokens written | Decode tok/s (mean) | Runs ending ok | Runs per ok task |\n|---|---|---|---|---|---|---|---|")
for m in ("qwen", "muse"):
    rs = [r for r in rows if r["model"] == m]
    if not rs:
        continue
    speeds = [r["decode_tok_s"] for r in rs if r.get("decode_tok_s")]
    done = {r["task"] for r in rs if r["outcome"] == "ok"}
    P(f"| {m} | {len(rs)} | {tot(rs,'turns')} | {tot(rs,'tool_errors')} | {tot(rs,'tokens_written')} | {round(sum(speeds)/len(speeds),1) if speeds else ''} | {len([r for r in rs if r['outcome']=='ok'])} | {round(len(rs)/len(done),1) if done else ''} |")
P("\n## Runs\n")
P("| Task | Model | Run | Outcome | Turns | Tool errors | Tokens | tok/s | Wall s | Longest thinking (chars) | Notes |\n|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    P(f"| {r['task']} | {r['model']} | {r['run']} | {r['outcome']} | {r.get('turns','')} | {r.get('tool_errors','')} | {r.get('tokens_written','')} | {r.get('decode_tok_s','')} | {r.get('wall_s') or ''} | {r.get('max_thinking_chars','')} | {r.get('notes','')[:140]} |")
if bench:
    P("\n## Settings (speed and recall of a needle hidden at 50% depth)\n")
    P("| Setting | Fill tokens | Prefill tok/s | Decode tok/s | Seconds | Needle | Thinking chars |\n|---|---|---|---|---|---|---|")
    for b in bench:
        P(f"| {b['label']} | {b['fill_tokens']} | {b['prefill_tok_s']} | {b['decode_tok_s']} | {b['seconds']} | {'found' if b['found'] else 'MISSED'} | {b.get('thinking_chars','')} |")
Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "report.md").write_text("\n".join(out) + "\n")
print("wrote", sys.argv[1] if len(sys.argv) > 1 else HERE / "report.md", len(rows), "runs,", len(bench), "bench rows")
