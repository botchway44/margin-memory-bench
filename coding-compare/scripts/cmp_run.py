#!/usr/bin/env python3
"""Run one task with one model the same way every time, record the measured run (outcome 'unreviewed'; I review it afterwards with `compare.py review`).
  cmp_run.py TASK MODEL RUN [--turns 40] [--brief FILE]
Prepares ~/w/cmp/TASK-MODEL-rRUN as an APFS clone of the task's repo clone reset to the start commit, builds the listed packages, writes the brief as BRIEF.md
(Drafted-by name swapped for the model), launches margin-cli ask with --effort medium on the model on :8123 and records the trace, wall time and a patch of what changed."""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).parent
W = Path.home() / "w"
SC = Path("/private/tmp/claude-501/s/718752640564/scratchpad")
CLI = Path.home() / "Documents/Github/llama-ui-lab-wt/cli-main/ui/apps/margin-cli/dist/bin.js"
LABEL = {"qwen": "Qwen4", "muse": "Muse Glimmer 30B"}
REPOS = {"q1": W / "q1", "q3": W / "q3", "main": W / "q4", "c343-s7": Path.home() / "Documents/Github/llama-ui-lab-wt/c343-s7"}
ENVX = {**os.environ, "PATH": "/opt/homebrew/opt/node@24/bin:" + os.environ["PATH"]}

task_id, model, run = sys.argv[1], sys.argv[2], int(sys.argv[3])
turns = int(sys.argv[sys.argv.index("--turns") + 1]) if "--turns" in sys.argv else 40
brief_override = sys.argv[sys.argv.index("--brief") + 1] if "--brief" in sys.argv else None
task = next(t for t in json.load(open(HERE / "tasks.json"))["tasks"] if t["id"] == task_id)
brief_path = Path(brief_override or (W / task["brief"] if "/" in task["brief"] else W / task["brief"]))
assert brief_path.exists(), f"brief missing: {brief_path}"
dest = W / "cmp" / f"{task_id}-{model}-r{run}"
if dest.exists():
    sys.exit(f"{dest} exists")
dest.parent.mkdir(exist_ok=True)
subprocess.run(["cp", "-cR", str(REPOS[task["repo"]]), str(dest)], check=True)
start = task["start"]
if start == "origin/main":
    gh = subprocess.run(["git", "-C", str(Path.home() / "Documents/Github/llama-ui-lab"), "remote", "get-url", "origin"], capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "-C", str(dest), "fetch", "-q", gh, "main"], check=True)
    start = subprocess.run(["git", "-C", str(dest), "rev-parse", "FETCH_HEAD"], capture_output=True, text=True).stdout.strip()
subprocess.run(["git", "-C", str(dest), "reset", "-q", "--hard", start], check=True)
subprocess.run(["git", "-C", str(dest), "clean", "-fdq"], check=True)
subprocess.run(["git", "-C", str(dest), "checkout", "-q", "-B", f"cmp/{task_id}-{model}"], check=True)
for b in task.get("build", []):
    subprocess.run(["npm", "run", "build"], cwd=dest / b, env=ENVX, capture_output=True, check=True)
text = brief_path.read_text().replace("Drafted-by: Qwen4 (margin-cli)", f"Drafted-by: {LABEL[model]} (margin-cli)").replace("$HOME/w/q1", ".").replace("$HOME/w/q3", ".")
(dest / "BRIEF.md").write_text(text)
url = (SC / "curl-url2").read_text().strip()
base = f"{task_id}-{model}-r{run}"
trace, out, startf = SC / f"cmp-{base}-trace.jsonl", SC / f"cmp-{base}.out", SC / f"cmp-{base}.start"
startf.write_text(str(int(time.time())))
cmd = ["timeout", "1800", "node", str(CLI), "ask", "--store", url, "--model", "http://127.0.0.1:8123", "--conv", f"cmp-{base}", "--workspace", "coding", "--folder", str(dest),
       "--tools", "shell", "--shell-approval", "auto", "--max-turns", str(turns), "--effort", "medium", "--trace", str(trace),
       "--question", f"Read the file {dest}/BRIEF.md and do exactly what it says. Work only inside {dest}."]
with open(out, "w") as f:
    subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENVX)
patch = subprocess.run(["git", "-C", str(dest), "diff", start], capture_output=True, text=True).stdout
untracked = subprocess.run(["git", "-C", str(dest), "ls-files", "--others", "--exclude-standard"], capture_output=True, text=True).stdout.split()
head = subprocess.run(["git", "-C", str(dest), "log", "--oneline", f"{start}..HEAD"], capture_output=True, text=True).stdout.strip()
(SC / f"cmp-{base}.patch").write_text(patch)
subprocess.run([sys.executable, str(HERE / "compare.py"), "add", "--task", task_id, "--title", task["title"], "--model", model, "--run", str(run), "--trace", str(trace), "--start", str(startf),
                "--outcome", "unreviewed", "--notes", f"clone {dest.name}; commits since start: {len(head.splitlines())}; untracked: {len([u for u in untracked if not u.startswith('BRIEF')])}"])
