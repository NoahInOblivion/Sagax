# Team Sagax — Chessbot League 2026 Bot

## Approach Overview (`bot.py`)

`Sagax` is an original pure-Python Chess960 engine built strictly on `python-chess` move generation and game-rule APIs (`legal_moves`, `push`, `pop`, `outcome`, `is_repetition`, `is_fifty_moves`), with zero hard-coded chess rules.

### 1. Search Architecture
- **Iterative Deepening & Time Management**: Uses `time.perf_counter()` with separate soft/hard deadlines scaled for high-ply `move_stack` replay overhead and PV-instability extensions (`avg ~0.14s`, `max <= 0.19s` on `0.25s` limits) plus 64-node clock checks, guaranteeing an anytime legal move fallback.
- **Aspiration Windows**: From depth 4 onward, searches narrow windows around the previous depth's score, shrinking the opposite bound midpoint on fail-low without clobbering the completed-depth fallback move and promoting fail-high moves to the front of root ordering.
- **Principal Variation Search (PVS / NegaScout)**: Searches the expected best move with a full window and remaining moves with null windows, re-searching only on unexpected alpha improvements.
- **Persistent Transposition Table & Eval Cache**: Fixed-size 262,144-slot hash table (with generation aging, mate-distance normalization, and `depth=0` quiescence probing/storing up to `qs_ply <= 2` that never overwrites deeper search entries) plus a 65,536-slot static evaluation cache, bounded well below the 256 MB memory limit.
- **Move Ordering & Lazy Search**: TT-first move execution (tests legal TT hash moves before full move generation/ordering to skip `legal_moves` on TT beta cutoffs), integer move-key matching, tuple-key sorting, bitboard capture/pawn detection, lazy SEE (defers `_see` until uncertain `attacker > victim` captures are reached), O(1) bitboard check pre-filtering for LMP/Futility, and fast insufficient-material / 50-move bitboard guards.
- **Selective Pruning & Quiescence Search**:
  - Quiescence search with TT probing/caching (`qs_ply <= 2`), stand-pat, pseudo-legal delta and SEE filtering prior to `is_legal` checks (without Python sort-lambda or duplicate `piece_type_at` overhead), and `to_mask`-filtered 1st-ply safe quiet checks to catch horizon forks and mates.
  - Check extensions, pawn-to-7th-rank extensions, Internal Iterative Reductions (IIR), TT-bound-refined static evaluation for `improving`-aware Reverse Futility Pruning (RFP up to depth 5), Razoring, Null Move Pruning (guarded against zugzwang via non-pawn material checks), Late Move Pruning (LMP), Futility Pruning (up to depth 3), and logarithmic Late Move Reductions (LMR).
- **200-Ply & Draw Contempt**: Adjusts draw scores based on root static balance to avoid repetitions when ahead and seek draws when behind.

### 2. Chess960 Tapered Evaluation (Draft 8 — Texel-Tuned on 1M Chess960 Positions)
- **Position-Agnostic**: Symmetrized middlegame/endgame Material+PST tables and game-phase interpolation (`MG <-> EG`) without hard-coded standard castling or opening assumptions.
- **Pawn-King Hash Table**: Fixed-size 16,384-entry Pawn-King cache keyed by `(w_pawns, b_pawns, wk_sq, bk_sq)` stores static pawn structure, passed-pawn bitmasks, and king-pawn shield/file safety scores to maintain >33k NPS.
- **Bitboard Features (51 Scalars + 192 Zero-Mean PST Weights)**: Passed/isolated/doubled/connected/phalanx/blockaded-passer pawns, blocked unmoved center pawns (`d2/e2`/`d7/e7`), Tarrasch own/enemy rook-behind-passer, rank-weighted EG passed-pawn king proximity, Rule of the Square unstoppable passer detection, opposite-colored bishop draw scaling, bishop pair, Kaufman pawn-count knight scaling, enemy-pawn-safe mobility, trapped-piece penalty (`mob <= 1`), pawn, minor-on-major, and undefended-piece threats, knight outposts, rooks on open/semi-open files, 7th rank, and rook batteries, dynamic king safety (pawn shield around actual king file, king-zone enemy pawn wedges, open/adjacent files, pawn storm, Queen/Rook king tropism, Chess960 king-ring attacker zone pressure, and quadratic king-zone attacker danger), and endgame mop-up heuristics—calibrated on GPU across 1,000,000 Stockfish-labeled Chess960 positions.
- **Variant-Safe Fallback**: Non-standard `chess.Board` subclasses automatically switch to `_evaluate_variant(board)` (`outcome()` + piece-value evaluation) and disable standard-chess pruning assumptions.
