# Team Sagax — Chessbot League 2026 Bot

## Approach Overview (`bot.py`)

`Sagax` is an original pure-Python Chess960 engine built strictly on `python-chess` move generation and game-rule APIs (`legal_moves`, `push`, `pop`, `outcome`, `is_repetition`, `is_fifty_moves`), with zero hard-coded chess rules.

### 1. Search Architecture
- **Iterative Deepening & Time Management**: Uses `time.perf_counter()` with separate soft/hard deadlines scaled for high-ply `move_stack` replay overhead and PV-instability extensions (`avg ~0.14–0.15s`, `max <= 0.193s` on `0.25s` limits) plus 128-node clock checks, guaranteeing an anytime legal move fallback.
- **Aspiration Windows**: From depth 4 onward, searches narrow windows around the previous depth's score and widens on fail-low/fail-high.
- **Principal Variation Search (PVS / NegaScout)**: Searches the expected best move with a full window and remaining moves with null windows, re-searching only on unexpected alpha improvements.
- **Persistent Transposition Table & Eval Cache**: Fixed-size 262,144-slot hash table (with generation aging and mate-distance normalization) plus a 65,536-slot static evaluation cache, bounded well below the 256 MB memory limit.
- **Move Ordering & Lazy Search**: TT-first move execution (tests legal TT hash moves before full move generation/ordering to skip `legal_moves` on TT beta cutoffs), integer move-key matching, bitboard capture detection, lazy SEE (defers `_see` until uncertain `attacker > victim` captures are reached), O(1) bitboard check pre-filtering for LMP/Futility, ordering TT move → winning/equal captures (`SEE >= 0`, MVV-LVA) → Queen/Knight promotions → 2 killer moves per ply → countermove heuristic → gravity-damped history heuristic (with malus) → deferred losing captures (`SEE < 0`).
- **Selective Pruning & Quiescence Search**:
  - Quiescence search with stand-pat, delta pruning, SEE filtering, and `to_mask`-filtered 1st-ply safe quiet checks to catch horizon forks and mates.
  - Check extensions, pawn-to-7th-rank extensions, Internal Iterative Reductions (IIR), `improving`-aware Reverse Futility Pruning (RFP), Razoring, Null Move Pruning (guarded against zugzwang via non-pawn material checks), Late Move Pruning (LMP), Futility Pruning, and logarithmic Late Move Reductions (LMR).
- **200-Ply & Draw Contempt**: Adjusts draw scores based on root static balance to avoid repetitions when ahead and seek draws when behind.

### 2. Chess960 Tapered Evaluation (Texel-Tuned)
- **Position-Agnostic**: Symmetrized middlegame/endgame Material+PST tables and game-phase interpolation (`MG <-> EG`) without hard-coded standard castling or opening assumptions.
- **Bitboard Features**: Passed/isolated/doubled/connected pawns, Tarrasch rook-behind-passer, unblocked 7th-rank passer bonus, passer-to-king proximity, opposite-colored bishop draw scaling, bishop pair, enemy-pawn-safe mobility, pawn and minor-on-major piece threats, knight outposts, rooks on open/semi-open files, 7th rank, and rook batteries, dynamic king safety (pawn shield around actual king file, open/adjacent files, pawn storm, Queen/Rook king tropism, Queen-endgame exposure guard, and quadratic king-zone attacker danger), and endgame mop-up heuristics, all calibrated via offline Texel tuning on 23,702 Stockfish-labeled Chess960 positions.
- **Variant-Safe Fallback**: Non-standard `chess.Board` subclasses automatically switch to generic `outcome()` + piece-value evaluation and disable standard-chess pruning assumptions.
