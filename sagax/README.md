# Team Sagax — Chessbot League 2026 Bot

## Approach Overview (`bot.py`)

`Sagax` (Draft 10.1) is an original pure-Python Chess960 engine built strictly on `python-chess` move generation and game-rule APIs (`legal_moves`, `push`, `pop`, `outcome`, `is_repetition`, `is_fifty_moves`), with zero hard-coded chess rules.

### 1. Search Architecture
- **Iterative Deepening & Time Management**: Uses `time.perf_counter()` with calibrated fixed-clock budgets (`usable = time_limit * 0.84 - 0.004 - replay_overhead`), `0.80` base soft / `0.92` unstable-PV soft / `0.65` locked-recapture early-stop thresholds, mate-score early exit, and 32-node clock polling (`(self.nodes & 31) == 0`) for zero timeouts across 0.25s, 0.50s, and 1.00s limits.
- **Aspiration Windows**: From depth 4 onward, searches narrow windows around the previous depth's score, shrinking the opposite bound midpoint on fail-low without clobbering the completed-depth fallback move and promoting fail-high moves to the front of root ordering.
- **Principal Variation Search (PVS / NegaScout)**: Searches the expected best move with a full window and remaining moves with null windows, re-searching only on unexpected alpha improvements.
- **Persistent Transposition Table, Eval Cache & Correction History**: Fixed-size 262,144-slot hash table (generation aging, mate-distance normalization, `depth=0` QS probing/storing, and fail-low hash-move preservation), 65,536-slot static evaluation cache, and a 16,384-slot/side pawn-hash evaluation correction table (`_corr_hist`, damped EMA clamped to ±256 cp).
- **True Lazy Staged Move Generation**: Five-stage ordering eliminating upfront `list(board.legal_moves)` generation on interior cutoffs, with a direct `in_check` legal-evasion fast path: Stage 1 TT move -> Stage 2 good/equal captures & Q/N promotions (pseudo-legal MVV-LVA + lazy SEE deferring `SEE < 0`) -> Stage 3 direct killer & countermove probing -> Stage 4 history + 1-ply `[2][64][64]` continuation-history sorted remaining quiets (`to_mask=~opp_occ` bitboard filter, pre-legal LMP/Futility check masks) -> Stage 5 deferred losing captures.
- **Selective Pruning & Quiescence Search**:
  - Quiescence search with TT probing/caching (`qs_ply <= 2`), stand-pat, pseudo-legal delta and SEE filtering prior to `is_legal` checks, and `to_mask`-filtered 1st-ply safe quiet checks to catch horizon forks and mates.
  - Capped check, pawn-to-7th-rank, and `SEE >= 0` same-square recapture extensions (`exts < 6`), Internal Iterative Reductions (IIR), TT-bound-refined static evaluation for `improving`-aware Reverse Futility Pruning (RFP up to depth 5), Razoring, Null Move Pruning (guarded against zugzwang via non-pawn material checks), Late Move Pruning (LMP), Futility Pruning (up to depth 3), and butterfly + continuation-history-adjusted LMR.
- **200-Ply & Draw Contempt**: Adjusts draw scores based on root static balance to avoid repetitions when ahead and seek draws when behind.

### 2. Self-Trained Chess960 SCReLU NNUE Evaluation (Draft 10.1)
- **Dataset & Anchored Loss**: Trained on Kaggle T4 GPU (`tools/train_eval_kaggle.py`) across **8,000,000 quiet DFRC Chess960 positions** (`7,600,000` train / `400,000` validation, deterministic seed `2026`) using an anchored chess logistic MSE objective (`SCALE = ln(10) / 400`, `target = 0.75 * sigmoid(white_cp * SCALE) + 0.25 * white_wdl`) and `AdamW(weight_decay=0.0)` (`best_epoch=27`, `val_MSE=0.036479`, quantized `val_MSE=0.036478`, `quant_vs_float_MAE=0.50 cp`), calibrated at `EVAL_SCALE = 270` (~890 cp std) to align cleanly with Sagax's `SEE_VALUES` and pruning margins, plus a lightweight color-symmetric endgame mop-up (`phase <= 6`, `|score| >= 300`).
- **Compact `(704 -> 48)x2 -> 1` Dual-Perspective Architecture**:
  - **704 Canonical Features per Perspective**: Mirrors squares horizontally (`sq ^ 7`) whenever that side's king sits on files E–H (`(king_sq & 7) >= 4`), dropping 32 impossible rank-1/8 pawn features and 32 mirrored own-king E–H features.
  - **Clamped SCReLU & Piece-Count Buckets**: `clamp(acc, 0, QA)^2` activations (`QA = 64`, `QB = 64`, `EVAL_SCALE = 400`) feeding 8 piece-count output buckets (`min(7, max(0, (piece_count - 2) // 4))`).
- **Zero-Module Format-B Packing & Lazy `FT_BOTH` Runtime**:
  - `FT_W` (`704 x 48` `int8 [-127, 127]`) and `OUT_W` (`8 x 96` `int8 [-127, 127]`) are serialized in printable base-91 ASCII (4 bytes → 5 chars, decoded via plain `numpy.frombuffer` with zero compression/encoder imports), paired with exact plain integer bias tuples (`FT_B`, `OUT_B`).
  - At import time (`~0.13s`), weights expand into `FT_BOTH[4][768, 96]` (`np.int32`) for all four `(w_flip, b_flip)` king-side mirroring states.
  - During search, `_Searcher` maintains a preallocated `(MAX_PLY, 96)` `np.int32` accumulator stack updated lazily only on `_eval_cached` misses, handling null moves with zero-delta reuse and triggering full board refresh on Chess960 castling, en passant, promotions, and king file-D/E mirror boundary crossings (~35.6k depth-5 NPS).
- **Variant-Safe Fallback**: Non-standard `chess.Board` subclasses automatically switch to `_evaluate_variant(board)` (`outcome()` + piece-value evaluation) and disable standard-chess pruning assumptions.
