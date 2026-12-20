# How to put the app back on Qwen4 (undo the Muse swap)
1. Stop any margin-cli runs.
2. `cp backups/server.env.QWEN-original ~/.margin/server.env` (no MODEL_FILE line: run.sh finds Qwen4 by itself).
3. Stop the model server on :8123 by pid (`lsof -nP -iTCP:8123 -sTCP:LISTEN -t`, then `kill`); the app's watchdog restarts it on Qwen4 in under a minute.
4. Optional: `cp backups/models.json.before-muse ~/.margin/models.json` hides Muse from the Models page (the link in ~/.margin/models/ can stay).
Muse's own settings (server.env.baseline, MODEL_FILE=Muse-Glimmer-30B-Q8_0.gguf) are in ~/.margin/server.env.baseline.
