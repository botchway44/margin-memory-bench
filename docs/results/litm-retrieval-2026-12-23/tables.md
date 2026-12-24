## Primary comparison (fixed before the run): pooled index, recall@8, hybrid against FTS5, all five gold positions together

| group | n | FTS5 % | dense % | hybrid % | hybrid - FTS5 (points, 95% interval) | wins / losses |
|---|---|---|---|---|---|---|
| pooled index, all five positions | 13275 | 44.5 | 80.1 | 75.6 | +31.2 [+29.3, +33.0] | 4296 / 160 |

## pooled index: recall@k, all gold positions together (n counts question x position)

| group | n | FTS5 % | dense % | hybrid % | hybrid - FTS5 (points, 95% interval) | wins / losses |
|---|---|---|---|---|---|---|
| k=1 | 13275 | 18.1 | 44.4 | 27.3 | +9.2 [+7.8, +10.5] | 1530 / 313 |
| k=3 | 13275 | 31.1 | 63.4 | 53.1 | +22.0 [+20.4, +23.8] | 3162 / 238 |
| k=8 | 13275 | 44.5 | 80.1 | 75.6 | +31.2 [+29.3, +33.0] | 4296 / 160 |

### pooled index, recall@1 by gold position

| group | n | FTS5 % | dense % | hybrid % | hybrid - FTS5 (points, 95% interval) | wins / losses |
|---|---|---|---|---|---|---|
| gold at 0 | 2655 | 18.1 | 44.4 | 28.7 | +10.6 [+9.2, +12.0] | 340 / 59 |
| gold at 4 | 2655 | 18.1 | 44.4 | 27.4 | +9.3 [+7.9, +10.7] | 310 / 63 |
| gold at 9 | 2655 | 18.1 | 44.4 | 27.0 | +8.9 [+7.6, +10.3] | 300 / 63 |
| gold at 14 | 2655 | 18.1 | 44.4 | 26.7 | +8.6 [+7.2, +9.9] | 292 / 64 |
| gold at 19 | 2655 | 18.1 | 44.4 | 26.5 | +8.4 [+7.1, +9.8] | 288 / 64 |

Spread between the best and the worst gold position (points): fts5 0.04, dense 0.00, hybrid 2.18

### pooled index, recall@3 by gold position

| group | n | FTS5 % | dense % | hybrid % | hybrid - FTS5 (points, 95% interval) | wins / losses |
|---|---|---|---|---|---|---|
| gold at 0 | 2655 | 31.1 | 63.4 | 53.1 | +22.0 [+20.3, +23.8] | 632 / 48 |
| gold at 4 | 2655 | 31.1 | 63.4 | 53.1 | +22.1 [+20.4, +23.8] | 634 / 48 |
| gold at 9 | 2655 | 31.0 | 63.4 | 53.1 | +22.1 [+20.4, +23.8] | 634 / 48 |
| gold at 14 | 2655 | 31.0 | 63.4 | 53.0 | +22.0 [+20.3, +23.8] | 631 / 47 |
| gold at 19 | 2655 | 31.0 | 63.4 | 53.0 | +22.0 [+20.3, +23.8] | 631 / 47 |

Spread between the best and the worst gold position (points): fts5 0.15, dense 0.00, hybrid 0.15

### pooled index, recall@8 by gold position

| group | n | FTS5 % | dense % | hybrid % | hybrid - FTS5 (points, 95% interval) | wins / losses |
|---|---|---|---|---|---|---|
| gold at 0 | 2655 | 44.5 | 80.1 | 75.7 | +31.2 [+29.3, +33.1] | 860 / 32 |
| gold at 4 | 2655 | 44.5 | 80.1 | 75.7 | +31.2 [+29.3, +33.1] | 860 / 32 |
| gold at 9 | 2655 | 44.5 | 80.1 | 75.6 | +31.1 [+29.3, +33.0] | 859 / 32 |
| gold at 14 | 2655 | 44.5 | 80.1 | 75.6 | +31.1 [+29.3, +33.0] | 859 / 32 |
| gold at 19 | 2655 | 44.5 | 80.1 | 75.6 | +31.1 [+29.3, +33.0] | 858 / 32 |

Spread between the best and the worst gold position (points): fts5 0.00, dense 0.00, hybrid 0.08

## per-question index: recall@k, all gold positions together (n counts question x position)

| group | n | FTS5 % | dense % | hybrid % | hybrid - FTS5 (points, 95% interval) | wins / losses |
|---|---|---|---|---|---|---|
| k=1 | 13275 | 20.0 | 48.2 | 29.8 | +9.7 [+8.3, +11.1] | 1626 / 333 |
| k=3 | 13275 | 34.7 | 66.4 | 56.2 | +21.5 [+19.8, +23.2] | 3172 / 318 |
| k=8 | 13275 | 51.7 | 83.5 | 80.5 | +28.7 [+26.8, +30.7] | 4079 / 265 |

### per-question index, recall@1 by gold position

| group | n | FTS5 % | dense % | hybrid % | hybrid - FTS5 (points, 95% interval) | wins / losses |
|---|---|---|---|---|---|---|
| gold at 0 | 2655 | 20.1 | 48.2 | 31.5 | +11.4 [+9.9, +12.8] | 361 / 59 |
| gold at 4 | 2655 | 20.0 | 48.2 | 29.8 | +9.8 [+8.4, +11.3] | 328 / 67 |
| gold at 9 | 2655 | 20.0 | 48.2 | 29.4 | +9.4 [+7.9, +10.8] | 317 / 68 |
| gold at 14 | 2655 | 20.0 | 48.2 | 29.1 | +9.1 [+7.7, +10.5] | 311 / 69 |
| gold at 19 | 2655 | 20.0 | 48.2 | 29.0 | +9.0 [+7.6, +10.4] | 309 / 70 |

Spread between the best and the worst gold position (points): fts5 0.11, dense 0.00, hybrid 2.49

### per-question index, recall@3 by gold position

| group | n | FTS5 % | dense % | hybrid % | hybrid - FTS5 (points, 95% interval) | wins / losses |
|---|---|---|---|---|---|---|
| gold at 0 | 2655 | 34.8 | 66.4 | 56.3 | +21.6 [+19.9, +23.3] | 632 / 59 |
| gold at 4 | 2655 | 34.7 | 66.4 | 56.3 | +21.5 [+19.8, +23.3] | 637 / 65 |
| gold at 9 | 2655 | 34.7 | 66.4 | 56.2 | +21.5 [+19.8, +23.3] | 636 / 65 |
| gold at 14 | 2655 | 34.7 | 66.4 | 56.2 | +21.5 [+19.7, +23.2] | 634 / 64 |
| gold at 19 | 2655 | 34.7 | 66.4 | 56.1 | +21.4 [+19.7, +23.1] | 633 / 65 |

Spread between the best and the worst gold position (points): fts5 0.08, dense 0.00, hybrid 0.26

### per-question index, recall@8 by gold position

| group | n | FTS5 % | dense % | hybrid % | hybrid - FTS5 (points, 95% interval) | wins / losses |
|---|---|---|---|---|---|---|
| gold at 0 | 2655 | 51.9 | 83.5 | 80.7 | +28.7 [+26.9, +30.7] | 816 / 53 |
| gold at 4 | 2655 | 51.7 | 83.5 | 80.4 | +28.7 [+26.8, +30.6] | 815 / 53 |
| gold at 9 | 2655 | 51.7 | 83.5 | 80.4 | +28.7 [+26.8, +30.6] | 815 / 53 |
| gold at 14 | 2655 | 51.7 | 83.5 | 80.4 | +28.7 [+26.9, +30.7] | 816 / 53 |
| gold at 19 | 2655 | 51.6 | 83.5 | 80.4 | +28.8 [+26.9, +30.7] | 817 / 53 |

Spread between the best and the worst gold position (points): fts5 0.30, dense 0.00, hybrid 0.26
