#!/usr/bin/env python3
"""Speed and recall at several context fills for the model on :8123 (read-only: normal chat calls, cache_prompt off).
  bench.py LABEL [fill_tokens ...]    default fills 4000 16000 64000
For each fill: prefill tok/s, decode tok/s, seconds, and whether a needle hidden at 50% depth is found (recall).
Appends one JSON line per fill to bench.jsonl; prints a table row."""
import json, sys, time, urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8123/v1/chat/completions"
NEEDLE = "The release passphrase is violet-otter-2917."
CODE = [p for p in sorted(Path.home().glob("w/m1/ui/lib/agent-core/src/**/*.ts")) if p.stat().st_size > 800]


def haystack(tokens: int) -> str:
    chars, parts, n = tokens * 4, [], 0
    for p in CODE * 40:
        t = p.read_text(errors="replace")
        parts.append(f"// file {p.name}\n{t}\n")
        n += len(t)
        if n >= chars:
            break
    s = "".join(parts)[:chars]
    mid = len(s) // 2
    return s[:mid] + f"\n// NOTE: {NEEDLE}\n" + s[mid:]


def ask(fill: int) -> dict:
    body = {"messages": [{"role": "user", "content": haystack(fill) + "\n\nQuestion: what is the release passphrase mentioned in a NOTE comment above? Answer with only the passphrase."}],
            "max_tokens": 3000, "cache_prompt": False, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    t = time.time()
    d = json.load(urllib.request.urlopen(r, timeout=3600))
    tm, m = d.get("timings", {}), d["choices"][0]["message"]
    return {"fill_tokens": d["usage"]["prompt_tokens"], "prefill_tok_s": round(tm.get("prompt_per_second", 0), 1), "decode_tok_s": round(tm.get("predicted_per_second", 0), 1),
            "seconds": round(time.time() - t), "found": "violet-otter-2917" in (m.get("content") or ""), "answer": (m.get("content") or "")[:40], "finish": d["choices"][0].get("finish_reason"), "thinking_chars": len(m.get("reasoning_content") or "")}


label, fills = sys.argv[1], [int(x) for x in sys.argv[2:]] or [4000, 16000, 64000]
with open(Path(__file__).parent / "bench.jsonl", "a") as f:
    for fill in fills:
        res = {"label": label, "when": time.strftime("%Y-%m-%d %H:%M"), **ask(fill)}
        f.write(json.dumps(res) + "\n")
        print(f"| {label} | {res['fill_tokens']} | {res['prefill_tok_s']} | {res['decode_tok_s']} | {res['seconds']} | {'found' if res['found'] else 'MISSED'} ({res['finish']}, thinking {res['thinking_chars']} chars) |", flush=True)
