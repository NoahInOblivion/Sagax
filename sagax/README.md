# Sagax Chess960 Bot — Pure HCE Draft 16 (Final)

Sagax is a single-file Python chess engine for the IIT Bombay Quant Club Chessbot League. The submitted `bot.py` uses `python-chess` for legal moves and game rules, and a readable, handcrafted evaluation. Runtime compliance is pure HCE: there are no neural-network imports, learned runtime weight files, encoded weight strings, or external evaluation files. BT4 and NNUE data were used only in offline experiments and are not loaded or included by the submitted bot.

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

The bot uses a fixed-margin clock budget that accounts for the arena replaying a long move history. It polls the hard deadline every 64 nodes, tightening to every 4 nodes in the final 30 ms, and guards root moves and aspiration retries before starting more work. The current `validate.py` run measured 39 MB peak RSS and a maximum think time of 0.195 seconds at 0.25 seconds per move. A 180-ply `BotProcess` stress position returned in 0.146, 0.384, and 0.814 seconds at 0.25, 0.50, and 1.00 seconds respectively.

## Disciplined evaluation history

Draft 15 established a pure-HCE floor. Draft 16 (`17d1da5`, `draft16-hce-turbo`) kept the non-pawn correction history change after it scored 26/48 at 0.25 s against Draft 15 with no errors or timeouts. The submitted evaluation remains human-readable MG/EG values and ordinary handcrafted terms; no fitted model is run at inference time.

Offline Texel candidates 17a/17b and the final BT4 experiment were evaluated by held-out game groups and paired matches; none was promoted after failing its strength gate. Draft 17-BT4 used 412,000 BT4-labeled quiet Chess960 positions from 35,013 game IDs (69.9% middlegame, 30.1% endgame). The held-out split had no game leakage; mean WDL was 0.842 for positions at +400 cp or above and 0.153 at −400 cp or below. Sigmoid K was frozen at 192.77275 before fitting. Candidate parity was 0/1,000, mirror mismatches were 0/500, and both scale-qualified candidates improved exact validation MSE over Draft 16 (B1: 0.022517; B2: 0.022286 vs 0.023070).

| Candidate vs Draft 16 | 0.25 s | 0.50 s | Decision |
| --- | ---: | ---: | --- |
| Draft 16 (`17d1da5`) | — | — | Protected floor |
| BT4 B1 (50% damped fit) | 26.5/48 (+36 Elo) | 8.0/24 (−120 Elo) | Rejected at 0.50 s |
| BT4 B2 (best direct fit within scale gate) | 24.0/48 (0 Elo) | — | Rejected at 0.25 s |

The minimum-MSE direct fit exceeded the required midgame evaluation-scale ceiling (8.64% vs the +8% limit), so B2 used the next-best direct ridge candidate that passed all evaluator checks (+7.31%). B1 met the first match threshold exactly but lost at 0.50 s. Neither candidate was promoted. This is why validation MSE alone does not determine playing strength.

## Current draft status

Draft 15.0.2 restored the original pure-HCE evaluation and kept the hardened search, with symmetric mirror rounding and a cheaper, adaptive deadline poll. The original Draft 15 NPS drop (20.8k vs Draft 9.5's 26.4k) came from calling `perf_counter()` on every visited node; polling every 64 nodes raised the depth-5 self-check to 28.9k NPS (Draft 9.5: 29.3k in the same run). Across 500 seeded Chess960 positions, standard evaluation differed from Draft 9.5 by at most 1 cp (mean absolute difference 0.348 cp); color-mirror checks were exact. A 48-game test at 0.25s scored 25.5/48 (+22 Elo estimate), and a fixed-depth-5 24-game test at 0.50s scored 13.5/24 (+44 Elo estimate), both without errors or timeouts. A variable-depth 24-game sample at 0.50s scored 9.5/24, so the equal-depth result is the relevant strength comparison for the verified floor.

Draft 16 keeps only the non-pawn correction history gate. It adds a 2×4096 correction table keyed by the XOR of each side's non-pawn piece hashes, sharing residual correction with the existing pawn table. Other search changes were reverted after paired gates regressed or failed to improve strength: incremental PST/phase plus hot-loop changes (23.5/48, −7 Elo), margin-scaled null pruning plus depth-2 razoring (21/48, −44 Elo), singular extensions/multi-cut (21/48, −44 Elo), and ProbCut (22.5/48, −22 Elo).

## Final verified results

All matches used two workers and seed 42. The final build is Draft 16 with a Crazyhouse-only pocket-material term in the generic variant evaluator; the standard Chess960 evaluation and search paths are unchanged.

| Benchmark | Result | Sagax average / max think |
| --- | --- | --- |
| Stockfish 2100, 40 games, 0.50 s | 17.0/40 (12W–10D–18L), −53 Elo | 0.370 / 0.453 s |
| Stockfish 2800, 20 games, 1.00 s | 3.0/20 (0W–6D–14L), −301 Elo | 0.730 / 0.892 s |
| Random-bot stress, 50 games, 0.25 s | 50/50, 0 timeouts | 0.161 / 0.196 s |
| Random-bot stress, 30 games, 0.50 s | 30/30, 0 timeouts | 0.348 / 0.415 s |
| Random-bot stress, 20 games, 1.00 s | 20/20, 0 timeouts | 0.672 / 0.836 s |

The 8-variant smoke suite covered Three-Check, King of the Hill, Atomic, Crazyhouse, Racing Kings, Antichess, Horde, and Chess960, with four games per variant at each of 0.25 s and 0.50 s: 64 games, zero crashes, illegal moves, or timeouts. Peak observed think time was 0.222 s at 0.25 s and 0.452 s at 0.50 s. A 180-ply history replay returned legal moves in 0.146, 0.384, and 0.814 s for the three clocks. Full `validate.py sagax` passed with zero errors and warnings; peak memory was 39 MB.

## Validation

From the repository root:

```bash
.venv/bin/python starter-kit/validate.py sagax
.venv/bin/python starter-kit/make_submission.py sagax
```

The validator checks the file size, imports, arena edge cases, all eight rule variants, memory, and move timing.
