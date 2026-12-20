# Brief for Margin (Qwen4): add `--effort low|medium|high` to `margin-cli ask` and `chat`

Repository: $HOME/w/q3, branch `qwen/cli-effort` (cut from main). Work only in `ui/apps/margin-cli`. Node 24 (`export PATH=/opt/homebrew/opt/node@24/bin:$PATH`). Packages are built. Do not read files other than those named; think briefly, then edit.

## Why
The model's thinking is unlimited on `ask` today: one run wrote 100,000 characters of reasoning and never acted. The harness already turns a reasoning effort into a thinking token budget (low 512, medium 2,048, high 8,192; see `ui/lib/agent-core/src/constants/reasoning.ts` and `thinkingOptions` in `ui/lib/agent-core/src/request/options.ts`). `createRealBuilder` (src/real-builder.ts) already takes `effort?: string`. Only the flag is missing.

## Build
1. `src/cli.ts`: add `"effort": "string"` to the flag lists of `ask` and `chat` (the two big schema objects near line 33). Add a small function `parseEffort(value: string | undefined): string | undefined` (in a new file `src/effort.ts`, with its own tests): undefined stays undefined; `low`, `medium`, `high` are returned; anything else throws an Error `--effort must be low, medium or high`. Copy how the other validated flags report a usage error (look at how `--shell-approval` or `--threshold` is validated and use the same way to fail). `builderFor(store, deps)` (line ~72) gets a third parameter `effort?: string` and calls `createRealBuilder({ effort, principles: await store.defaultPrinciples() })`; its two callers (lines ~156 and ~206) pass `parseEffort(flags.string("effort"))`.
2. `src/chat.ts`: `chat` starts one `ask` per line with an argv built from its own flags (a list called `base`): make `--effort VALUE` travel into it the same way `--model-name` or `--threshold` does (copy that).
3. `README.md` (ui/apps/margin-cli): add `--effort low|medium|high` (thinking budget of 512, 2,048 or 8,192 tokens; default: no limit) to the `ask` and `chat` rows, one short phrase each.

## Tests first (red, then green)
- `tests/unit/effort.test.ts`: `parseEffort` returns undefined/low/medium/high and throws on `max`, `HIGH` and an empty string.
- One test that `--effort low` reaches the request: find how an existing test checks the body the CLI sends to the model (`grep -l "dump-requests\|dumpRequests\|fetchImpl" tests/unit/*.ts`), and assert the body contains the thinking budget 512 for `low` (find the field name by reading `thinkingOptions` and `body.ts` in agent-core; do not guess); and that without the flag no budget field is sent.

## Run ONLY
`cd ui/apps/margin-cli && npx vitest run tests/unit/effort.test.ts` plus the file you used for the body test, plus `tests/unit/chat-loop.test.ts`; then `npx tsc --noEmit` (prints nothing).

## Commit
Add only your files (not BRIEF-*.md). Last line of the message `Drafted-by: Qwen4 (margin-cli)`. Reply in at most 5 lines: commit hash, test lines, tsc result, the body field name you found.
