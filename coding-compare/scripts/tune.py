#!/usr/bin/env python3
"""Restart the model on :8123 with changed server.env keys (the app's watchdog restarts it), then run bench.py. Restores the baseline file when asked or when the model does not come up.
  tune.py LABEL KEY=VAL [KEY=VAL ...] --fills 4000 16000     change keys, wait, bench, leave them in place
  tune.py --restore                                          put back ~/.margin/server.env.baseline and restart
Only touches ~/.margin/server.env (owner approved this on 2026-12-19; baseline copy is made once)."""
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

ENV = Path.home() / ".margin" / "server.env"
BASE = Path.home() / ".margin" / "server.env.baseline"
HERE = Path(__file__).parent


def pid() -> str:
    out = subprocess.run(["lsof", "-nP", "-iTCP:8123", "-sTCP:LISTEN", "-t"], capture_output=True, text=True).stdout.split()
    return out[0] if out else ""


def props():
    try:
        return json.load(urllib.request.urlopen("http://127.0.0.1:8123/props", timeout=5))
    except Exception:
        return None


def write_env(text: str) -> None:
    tmp = ENV.with_suffix(".tmp")
    tmp.write_text(text)
    os.chmod(tmp, 0o600)
    os.replace(tmp, ENV)


def restart(expect_ctx: int | None, wait_s: int = 420) -> bool:
    old = pid()
    if old:
        os.kill(int(old), 15)
    t = time.time()
    while time.time() - t < wait_s:
        time.sleep(8)
        p, n = pid(), props()
        if p and p != old and n and n.get("default_generation_settings", {}).get("n_ctx") and (expect_ctx is None or n["default_generation_settings"]["n_ctx"] == expect_ctx):
            time.sleep(5)
            return True
    return False


def stats() -> str:
    p = pid()
    rss = subprocess.run(["ps", "-o", "rss=", "-p", p], capture_output=True, text=True).stdout.strip() if p else "0"
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    used = re.search(r"used = ([\d.]+)M", swap)
    return f"server {int(rss)/1048576:.1f} GB resident, swap used {float(used.group(1))/1024:.1f} GB" if used else f"server {int(rss)/1048576:.1f} GB"


if sys.argv[1] == "--restore":
    write_env(BASE.read_text())
    print("restored:", restart(None), stats())
    sys.exit()

label, rest = sys.argv[1], sys.argv[2:]
fills = [4000, 16000]
if "--fills" in rest:
    i = rest.index("--fills")
    fills = [int(x) for x in rest[i + 1:]]
    rest = rest[:i]
if not BASE.exists():
    BASE.write_text(ENV.read_text())
lines = ENV.read_text().splitlines()
keys = dict(kv.split("=", 1) for kv in rest)
out, seen = [], set()
for l in lines:
    k = l.split("=", 1)[0]
    if k in keys:
        out.append(f"{k}={keys[k]}")
        seen.add(k)
    else:
        out.append(l)
out += [f"{k}={v}" for k, v in keys.items() if k not in seen]
write_env("\n".join(out) + "\n")
ctx = int(keys["CONTEXT"]) if "CONTEXT" in keys else None
t0 = time.time()
if not restart(ctx):
    print("model did not come up with", keys, "-> restoring baseline")
    write_env(BASE.read_text())
    print("restored:", restart(None), stats())
    sys.exit(1)
print(f"up after {round(time.time()-t0)} s with {keys}; {stats()}", flush=True)
subprocess.run([sys.executable, str(HERE / "bench.py"), label, *map(str, fills)])
print(stats())
