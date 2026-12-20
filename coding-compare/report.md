# Muse Glimmer 30B vs Qwen4-35B-A3B on Margin's own coding tasks

Same brief, same start commit, same turn limit, `--effort medium`, a fresh clone per model. First run uses the goal-level brief; after a failed run only what the failure showed is added and logged as assistance. Outcome is the coordinator's own re-run of the tests plus planted breaks.

## Per task, side by side

| Task | Kind | Model | Runs | Turns | Tool errors | Tokens | Wall min | Final outcome | Plants caught | Assistance needed |
|---|---|---|---|---|---|---|---|---|---|---|
| cli-effort | feature | qwen | 6 | 184 | 36 | 133305 |  | ok | 1/1 | r1: goal-level brief; file tools failed 7x, no source edit; r2: told it to use relative paths; r3: exact replacement text for every edit + use shell not edit_file; I wrote them; r4: asked for an end-t |
| cli-effort | feature | muse | 1 | 40 | 1 | 8852 | 17 | partial | 0/2 | r1: none (goal-level brief, no exact text, no shell-only hint) |
| c477-p4 | tests | qwen | 2 | 26 | 3 | 117714 |  | ok | 2/2 | r1: none (no effort cap yet); r2: --effort medium only |
| c477-p4 | tests | muse | 1 | 40 | 0 | 13639 | 26 | failed | 0/2 |  |
| c477-p5 | feature+tests | qwen | 2 | 63 | 9 | 36426 | 11 | ok | 3/3 | r2: I found the gap by plant and named it in a finishing brief |
| c477-p5 | feature+tests | muse | 3 | 90 | 6 | 26095 | 57 | ok | 3/3 | r2: same finishing brief as Qwen got (model name and 'staged' changed); r3: I quoted the exact errors and named a simpler design (test the function that builds the chat options); I committed the work  |
| c468d-A | fix | qwen | 1 | 21 | 3 | 11943 | 3 | ok | 2/2 | r1: I split the review's 8 items and wrote items 1-3 |
| c468d-A | fix | muse | 1 | 40 | 13 | 8904 | 18 | partial | 0/2 |  |
| c468d-B | refactor+tests | qwen | 2 | 65 | 9 | 38670 | 11 | ok | 1/1 | r1: none beyond the brief; r2: told it not to redo the good files; listed the wiring steps |
| c468d-B | refactor+tests | muse | 1 | 40 | 2 | 8275 | 23 | partial | 0/0 |  |

## Totals

| Model | Runs | Turns | Tool errors | Tokens written | Decode tok/s (mean) | Runs ending ok | Runs per ok task |
|---|---|---|---|---|---|---|---|
| qwen | 13 | 359 | 60 | 338058 | 68.7 | 6 | 2.6 |
| muse | 7 | 250 | 22 | 65765 | 8.7 | 1 | 7.0 |

## Runs

| Task | Model | Run | Outcome | Turns | Tool errors | Tokens | tok/s | Wall s | Longest thinking (chars) | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| cli-effort | qwen | 1 | failed | 30 | 6 | 31086 | 71.5 |  | 19852 | run 1 of 6; edit_file/write_file failed (C-481) |
| cli-effort | qwen | 2 | failed | 40 | 10 | 29297 | 67.1 |  | 10998 | tests edited, no source edit |
| cli-effort | qwen | 3 | ok | 21 | 3 | 6983 | 65.6 |  | 3418 | wired the flag; my plant showed the builder call untested |
| cli-effort | qwen | 4 | failed | 40 | 8 | 36479 | 67.1 |  | 23612 | test file did not compile |
| cli-effort | qwen | 5 | failed | 30 | 5 | 16297 | 66.8 |  | 11710 | test ran but 2 failures (fake store incomplete) |
| cli-effort | qwen | 6 | ok | 23 | 4 | 13163 | 70.5 |  | 8875 |  |
| c477-p4 | qwen | 1 | failed | 14 | 2 | 113559 | 72.6 |  | 386656 | 103,931-token final turn, no output |
| c477-p4 | qwen | 2 | ok | 12 | 1 | 4155 | 66.8 |  | 8170 | correct report: both already red, nothing to add |
| c477-p5 | qwen | 1 | partial | 40 | 8 | 26208 | 67.3 | 467 | 7625 | code right, staged not committed, cli wiring untested |
| c477-p5 | qwen | 2 | ok | 23 | 1 | 10218 | 68.4 | 208 | 7727 |  |
| c477-p5 | muse | 1 | partial | 40 | 3 | 10001 | 8.7 | 1281 | 2850 | code right, uncommitted, same cli gap as Qwen |
| c477-p5 | muse | 2 | failed | 25 | 2 | 9539 | 8.4 | 1255 | 6575 | new test broken: runChat not defined, 3 tsc errors, no commit |
| c468d-A | qwen | 1 | ok | 21 | 3 | 11943 | 68.3 | 207 | 6790 |  |
| c468d-B | qwen | 1 | partial | 40 | 5 | 26004 | 68.3 | 445 | 9217 | wrote function and 7 tests, no store wiring, no commit; spent turns reading a 2,500-line file |
| c468d-B | qwen | 2 | ok | 25 | 4 | 12666 | 72.9 | 241 | 9121 |  |
| c477-p5 | muse | 3 | ok | 25 | 1 | 6555 | 8.5 | 856 | 3202 |  |
| cli-effort | muse | 1 | partial | 40 | 1 | 8852 | 9.7 | 1015 | 2953 | built the whole feature in ONE run (parser, both flag lists, builder call, chat forwarding, README, parser tests); uncommitted; wiring untes |
| c477-p4 | muse | 1 | failed | 40 | 0 | 13639 | 9.5 | 1563 | 9319 | chose the right two plants (hidden check, frozen erase) but planted BOTH at once, used all 40 turns, never ran the tests, never restored, no |
| c468d-A | muse | 1 | partial | 40 | 13 | 8904 | 9.5 | 1087 | 3355 | source for all 3 items correct and equal to Qwen's; added NO tests although the brief asked tests first; 13 tool errors (most of any run); u |
| c468d-B | muse | 1 | partial | 40 | 2 | 8275 | 6.8 | 1366 | 5269 | wrote a 23-line chunkSummaryCall (summary model first, abort and no-fallback rethrow, then a chat-model call passed in as a callback); no te |

## Settings (speed and recall of a needle hidden at 50% depth)

| Setting | Fill tokens | Prefill tok/s | Decode tok/s | Seconds | Needle | Thinking chars |
|---|---|---|---|---|---|---|
| muse-q8-ctx128k-kvq8 | 4004 | 311.6 | 8.6 | 23 | found |  |
| muse-q8-ctx128k-kvq8 | 16300 | 295.7 | 8.5 | 102 | MISSED |  |
| muse-q8-ctx128k-kvq8 (limit 3000) | 16300 | 299.8 | 8.5 | 113 | found | 2005 |
| muse-q8w-ctx128k-kvf16 | 4004 | 376.0 | 9.9 | 19 | found | 333 |
| muse-q8w-ctx128k-kvf16 | 16300 | 363.6 | 9.7 | 96 | found | 2001 |
| muse-q8w-ctx128k-kvq4_0 | 4004 | 368.9 | 9.7 | 20 | found | 331 |
| muse-q8w-ctx128k-kvq4_0 | 16300 | 361.9 | 9.5 | 58 | found | 495 |
| muse-q8w-ctx128k-kvq8_0 (back to baseline) | 4004 | 374.5 | 9.9 | 19 | found | 333 |
