# Sagax Chess960 Bot — Pure HCE Draft 15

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

The bot uses a fixed-margin clock budget that accounts for the arena replaying a long move history. It polls the hard deadline every 16 nodes and guards root moves and aspiration retries before starting more work. On the current Draft 15 source, the full validator measured 39 MB peak RSS and a maximum think time of 0.148 seconds at 0.25 seconds per move. A 180-ply `BotProcess` sample returned in 0.088, 0.356, and 0.616 seconds at 0.25, 0.50, and 1.00 seconds respectively.

## Offline Texel distillation experiment

`tools/texel_tune_hce.py` builds and fits a linear HCE feature model against the locally trained Chess960 v4 NNUE teacher. The experiment uses quiet positions from Chess960 rollouts, extracts 46 scalar positional features plus symmetric PST features, splits training and validation by game, and optimizes tapered MG/EG integer parameters against sigmoid-scaled teacher scores. Its exporter writes ordinary Python integer constants and PST tuples; the teacher and NumPy are not runtime dependencies of `bot.py`.

The existing corpus contains 258,168 positions from 7,927 games. The saved fit reduced validation sigmoid MSE from 0.0162597 to 0.0097862. However, the first production integration lost its required 48-game paired strength gate against Draft 15 (4/48 points, estimated −417 Elo), so that evaluator was rejected and is not part of the submitted `bot.py`. The fit MSE alone did not predict playing strength. The local Stockfish calibration probe is still outstanding because the installed Stockfish 19 executable stalled on its first python-chess `analyse()` call.

## Current draft status

The submission source remains the tagged Draft 15 pure-HCE base, with a one-centipawn mirror-rounding correction. Draft 15.1 did not pass its strength gate, and Draft 16 search gates have not been accepted or merged. Existing tags are preserved.

## Validation

From the repository root:

```bash
.venv/bin/python starter-kit/validate.py sagax
.venv/bin/python starter-kit/make_submission.py sagax --quick
```

The validator checks the file size, imports, arena edge cases, all eight rule variants, memory, and move timing.
