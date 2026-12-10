# Sagax Draft 15–16 Implementation Plan

> **For agentic workers:** Execute inline overnight without pause cycles except validate/timeout/Draft15–15.1 failures. Draft 16 gate regressions → auto-revert and continue.

**Goal:** Pure-HCE legal floor → Texel HCE → streamlined search turbo → `draft16-hce-turbo-candidate`.

**Architecture:** Fuse `6df869a` HCE into Draft 14 search/clock shell; distill richer linear HCE from v4 teacher; gate high-ROI search only.

**Tech stack:** Python 3.11, python-chess, numpy (tools only), existing `tools/gauntlet.py` / `starter-kit/validate.py`.

## Global Constraints
- `sagax/bot.py` ≤ 102400 B; zero NNUE/Base-91/banned imports in submission
- validate.py: 0 errors AND 0 warnings
- Clock: Draft 14 formula; R1 max ≤ 0.205s including 180-ply
- Tags: `draft15-pure-hce-base`, `draft15.1-texel-hce`, `draft16-hce-turbo-candidate`
- Do not rewrite existing tags `draft9.5-*` / `draft12.1-*`

---

### Task 1: Draft 15 fuse

**Files:** Modify `sagax/bot.py`

- [ ] Strip NNUE blobs/decoder/accumulators/`numpy` from Draft 14 shell
- [ ] Inject draft9.5 tables/masks/`_evaluate_standard` (+ pawn-king hash, mop-up, ROTS)
- [ ] Wire `_Searcher` eval to HCE; keep variant path; restore HCE pruning margins
- [ ] Keep Draft 14 `get_move` clock + Draft 12.1 search features
- [ ] Run: `python starter-kit/validate.py sagax` → 0/0
- [ ] 180-ply BotProcess timing @ 0.25/0.50/1.00
- [ ] Depth-5 self-check + 48-game gauntlet vs `6df869a` @ 0.25s `--workers 2 --seed 42`
- [ ] Commit + tag `draft15-pure-hce-base`

### Task 2: Draft 15.1 Texel HCE

**Files:** Modify `sagax/bot.py`; Create `tools/texel_tune_hce.py`

- [ ] Expand linear HCE feature set in `_evaluate_standard`
- [ ] Dataset: shallow Draft15 rollouts across 960 starts (not random walks); quiet filter; ≥25% EG; label via v4
- [ ] Adam Texel; export integer tables; piece-value / std sanity
- [ ] Mirror 500-pos == 0; validate 0/0; 48 vs Draft15 @ 0.25s; 20 vs SF2100 @ 0.50s
- [ ] Commit + tag `draft15.1-texel-hce`

### Task 3: Streamlined Draft 16

- [ ] G1 incremental PST/phase + cProfile wins; 48 @ 0.25s; revert if ≤0 Elo
- [ ] G2 IIR+NMP+razor+non-pawn CorrHist; same gate; auto-revert if needed
- [ ] G3 SE+MultiCut depth≥7; 48@0.25 + 24@0.50; auto-revert if needed
- [ ] Skip ProbCut unless buffer

### Task 4: Phase 4

- [ ] Compliance, validate, make_submission --quick, full benches, README
- [ ] Tag `draft16-hce-turbo-candidate`
