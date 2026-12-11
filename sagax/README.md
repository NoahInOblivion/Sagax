# Sagax Chess960 Bot — Pure HCE Draft 16 Candidate

Sagax is a single-file Python chess engine for the IIT Bombay Quant Club Chessbot League. The submitted `bot.py` uses `python-chess` for legal moves and game rules, and a readable, handcrafted evaluation. It contains no neural network, learned runtime weights, encoded weight blobs, or external evaluation files. The v4 NNUE teacher is an offline research tool only; it is not loaded by the submitted bot.

## Engine architecture

### Search

- Iterative deepening with aspiration windows from depth 4 and principal variation search.
- A 262,144-slot transposition table, a 65,536-slot static evaluation cache, and a 16,384-slot pawn-king cache.
- Lazy staged move ordering: transposition move, favorable captures and promotions, killers/countermoves, history-ordered quiet moves, then losing captures.
- Quiescence search with stand-pat, SEE and delta pruning, transposition-table probing, and safe quiet checks at the first ply.
- Check, recapture, and seventh-rank pawn extensions; IIR, reverse futility, razoring, null-move pruning, late-move pruning, futility pruning, history pruning, SEE pruning, and history-adjusted late-move reductions.
- Pawn-hash correction history helps adjust static evaluation during search. Chess960 and non-standard rule variants use a generic legal-move fallback where standard-chess assumptions do not apply.

### Handcrafted evaluation

`_evaluate_standard` combines tapered middlegame/endgame material and piece-square tables with pawn structure, passed pawns, bishop pair, mobility, rook files and ranks, knight outposts, king shelter and storm, king-zone attacks, piece threats, and endgame king activity. A pawn-king hash caches pawn structure and king-safety terms. Opposite-colored bishop scaling, endgame mop-up, and the Rule of the Square are separate endgame adjustments.

Color orientation is symmetric: the evaluator returns the same side-to-move score for a position and its color mirror. The integer taper uses truncation toward zero so negative scores round symmetrically.

### Time and memory

The bot uses a fixed-margin clock budget that accounts for the arena replaying a long move history. It polls the hard deadline every 64 nodes, tightening to every 4 nodes in the final 30 ms, and guards root moves and aspiration retries before starting more work. The current `validate.py` run measured 39 MB peak RSS and a maximum think time of 0.195 seconds at 0.25 seconds per move. A 180-ply `BotProcess` stress position returned in 0.144, 0.384, and 0.814 seconds at 0.25, 0.50, and 1.00 seconds respectively.

## Offline Texel distillation experiment

`tools/texel_tune_hce.py` builds and fits a linear HCE feature model against the locally trained Chess960 v4 NNUE teacher. The experiment uses quiet positions from Chess960 rollouts, extracts 46 scalar positional features plus symmetric PST features, splits training and validation by game, and optimizes tapered MG/EG integer parameters against sigmoid-scaled teacher scores. Its exporter writes ordinary Python integer constants and PST tuples; the teacher and NumPy are not runtime dependencies of `bot.py`.

The existing corpus contains 258,168 positions from 7,927 games. The saved fit reduced validation sigmoid MSE from 0.0162597 to 0.0097862. However, the first production integration lost its required 48-game paired strength gate against Draft 15 (4/48 points, estimated −417 Elo), so that evaluator was rejected and is not part of the submitted `bot.py`. The fit MSE alone did not predict playing strength. The local Stockfish calibration probe is still outstanding because the installed Stockfish 19 executable stalled on its first python-chess `analyse()` call.

## Current draft status

Draft 15.0.2 restored the original pure-HCE evaluation and kept the hardened search, with symmetric mirror rounding and a cheaper, adaptive deadline poll. The original Draft 15 NPS drop (20.8k vs Draft 9.5's 26.4k) came from calling `perf_counter()` on every visited node; polling every 64 nodes raised the depth-5 self-check to 28.9k NPS (Draft 9.5: 29.3k in the same run). Across 500 seeded Chess960 positions, standard evaluation differed from Draft 9.5 by at most 1 cp (mean absolute difference 0.348 cp); color-mirror checks were exact. A 48-game test at 0.25s scored 25.5/48 (+22 Elo estimate), and a fixed-depth-5 24-game test at 0.50s scored 13.5/24 (+44 Elo estimate), both without errors or timeouts. A variable-depth 24-game sample at 0.50s scored 9.5/24, so the equal-depth result is the relevant strength comparison for the verified floor.

Draft 16 kept only the non-pawn correction history gate. It adds a 2×4096 correction table keyed by the XOR of each side's non-pawn piece hashes, sharing residual correction with the existing pawn table. The 48-game 0.25s gate scored 26/48 (+29 Elo estimate), with no errors/timeouts. Other gates were reverted: incremental PST/phase plus hot-loop changes (23.5/48, −7 Elo; exact parity passed, depth-5 NPS 31.7k), margin-scaled null pruning plus depth-2 razoring (21/48, −44 Elo), singular extensions/multi-cut (21/48, −44 Elo), and ProbCut (22.5/48, −22 Elo). The Draft 15.1 Texel fit remains rejected (4/48 points, estimated −417 Elo).

The local Stockfish 2100 practice baseline completed 20 games at 0.50 seconds with a score of 9.5/20, no errors/timeouts, and Sagax average/maximum think time of 0.368/0.453 seconds. The practice adapter uses a direct UCI subprocess because this environment's `python-chess` synchronous `SimpleEngine` wrapper stalled while reading/configuring the engine; it also sets UCI Chess960 mode for 960 castling notation. This adapter is under `starter-kit/practice` and is not part of the submission.

## Validation

From the repository root:

```bash
.venv/bin/python starter-kit/validate.py sagax
.venv/bin/python starter-kit/make_submission.py sagax --quick
```

The validator checks the file size, imports, arena edge cases, all eight rule variants, memory, and move timing.
