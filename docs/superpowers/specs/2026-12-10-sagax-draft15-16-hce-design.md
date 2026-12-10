# Sagax Draft 15 → 15.1 → Streamlined 16 Design

**Date:** 2026-12-10  
**Freeze:** 2026-12-11 23:59 IST  
**Priority:** A — compliant pure-HCE floor first; no overnight pause cycles.

## Goal
Ship a legal, viva-ready pure Handcrafted Evaluation Chess960 engine in `sagax/bot.py` (no NNUE/weights/Base-91), Texel-distilled from our offline v4 teacher, with high-ROI search turbo — tagged `draft16-hce-turbo-candidate` with `draft15-pure-hce-base` as hard floor.

## Constraints
- Single file `sagax/bot.py` ≤ 102,400 B; target 45–70 KB readable Python ints
- Python 3.11, python-chess 1.11.2; drop unused `numpy` from bot
- No banned modules / external weight files in submission
- Peak RSS < 256 MB
- Time: R1 0.25s (max ≤ 0.205s), R2 0.50s, Finals 1.00s — fixed, no increment
- `validate.py sagax` must be **0 errors AND 0 warnings**

## Architecture
Offline teacher (`artifacts/nnue_weights_v4.py`) → Texel linear distillation → human-readable MG/EG tables in `bot.py`. Search remains pure python-chess alpha-beta with TT / history / corrections.

## Draft 15 — Pure HCE Floor (surgical fuse)
- Strip all NNUE / Base-91 / accumulator / numpy eval from current HEAD (Draft 14)
- Restore complete `6df869a` HCE: `_evaluate_standard`, MG/EG PSTs, pawn-king hash, bitboard masks, mop-up, Rule of the Square; keep `_evaluate_variant`
- Keep Draft 12.1+ search: `gc.set_threshold(50000,10,10)`, `(nodes & 15)==0`, PVS SEE, history prune, caphist `[2][6][64]`, `_corr_hist`
- Keep Draft 14 clock:  
  `replay = min(0.065, 0.00022*n + max(0,n-100)*0.00043)`  
  `usable = max(0.015, min(tl*0.86-0.025, tl-0.095) - replay)`
- HCE pruning start: RFP `85/65*d`, futility `105*d`, QS δ `160`, aspiration `δ=32`
- Gate: validate 0/0, 180-ply timing, 48 games vs `6df869a` @ 0.25s → tag `draft15-pure-hce-base`

## Draft 15.1 — Texel HCE
Expand linear tapered features (PST + named MG/EG scalars/arrays: bishop pair, pawn structure, passers, mobility, rooks, outposts, 960 king safety, tempo). Mop-up / Rule of the Square stay non-linear outside tuner.

**Dataset (no pure random walks):** generate via fast shallow Draft 15 rollouts (depth 1–2 / greedy-noisy across all 960 starts) + local PGN/positions; ≥25% endgames (`piece_count ≤ 10`); filter to quiet non-check (no winning captures / small QS swing); label with v4 teacher `y = sigmoid(clamp(cp,±1500)/400)`.

**Tuner:** `tools/texel_tune_hce.py` — pre-extract `(φ_mg, φ_eg)`, Adam, L2 `1e-6`, lock pawn rank 0/7 PST to 0. Export readable Python ints only.

**Sanity after tune:** midgame P/N/B/R/Q medians + overall `std ~ 800–950 cp` aligned with `SEE_VALUES` / pruning margins; 500-pos mirror `|Δ|=0`.

Gate: validate 0/0, 48 vs Draft 15 @ 0.25s, 20 vs SF2100 @ 0.50s → tag `draft15.1-texel-hce`

## Streamlined Draft 16
- **G1:** cProfile hot-loop + incremental MG/EG PST/phase (`max_abs_diff==0`)
- **G2 bundled:** IIR + margin-scaled NMP + depth-2 razor + non-pawn CorrHist `[2][4096]`
- **G3:** Singular Extensions + Multi-Cut (`depth≥7`) @ 0.25s and 0.50s
- ProbCut only if early buffer remains

## Stop / continue policy
- **Pause only** on: `validate.py` failure, timeouts/timing spikes, or Draft 15 / 15.1 failure
- Draft 16 gate regresses or neutral → **auto-revert, log numbers, continue** to next gate / Phase 4

## Phase 4 Final
Compliance + validate + `make_submission.py --quick` + benches (48 vs draft9.5 @ 0.25s, 40 vs SF2100 @ 0.50s, 20 vs SF2800 @ 1.00s) + README → tag `draft16-hce-turbo-candidate`

## Untouched tags
Do not modify `draft9.5-hce-finals-fallback` or `draft12.1-v2-safe-submission`.
