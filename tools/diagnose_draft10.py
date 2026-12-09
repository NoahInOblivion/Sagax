#!/usr/bin/env python3
"""
Read-only diagnostic suite for Sagax Draft 10 (H=48 NNUE) vs Draft 9.5 HCE (6df869a).

Checks:
  1. Color-mirror symmetry (`eval(b)` vs `eval(b.mirror())`) & startpos piece-removal sanity.
  2. Weight health & SCReLU neuron dead/saturated rates (`artifacts/nnue_weights.py`).
  3. Eval scale & correlation vs Draft 9.5 HCE across 2,000 Chess960 positions (+ Stockfish 300 pos).
  4. Depth-5 node explosion breakdown (QS, TT, RFP, Razoring, NMP, Futility, LMP, 1st-move cutoff, LMR)
     plus Draft 10 with `_corr_hist` disabled.
  5. Loss breakdown vs Draft 9.5 HCE (White vs Black split from 48g gauntlet + 12 diagnostic PGN games).
"""

from __future__ import annotations

import importlib.util
import io
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import chess
import chess.engine
import chess.pgn
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SF_PATH = ROOT / ".bin" / "stockfish" / "stockfish-linux-x86-64-universal"
TASK_48G_LOG = Path(
    "/home/deus/.gemini/antigravity-cli/brain/c5b10b13-86ff-4959-8810-6ae51945139c/.system_generated/tasks/task-238.log"
)

sys.path.insert(0, str(ROOT / "starter-kit"))
from core.bot_runner import BotProcess  # noqa: E402
from core.positions import pick_positions  # noqa: E402
from core.referee import play_game  # noqa: E402


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_draft95_and_draft10(tmp_dir: Path):
    d95_path = tmp_dir / "bot_d95.py"
    src95 = subprocess.check_output(
        ["git", "show", "draft9.5-hce-finals-fallback:sagax/bot.py"],
        cwd=ROOT,
        text=True,
    )
    d95_path.write_text(src95, encoding="utf-8")
    mod95 = _load_module_from_path("bot_d95", d95_path)
    mod10 = _load_module_from_path("bot_d10", ROOT / "sagax" / "bot.py")
    return mod95, mod10, d95_path


def nnue_eval_fresh(mod10, board: chess.Board) -> int:
    acc = np.empty(int(mod10.FT_B_BOTH.shape[0]), dtype=np.int32)
    mod10._Searcher._nnue_write_board(board, acc)
    return mod10._Searcher._nnue_head(board, acc)


def build_positions(n: int = 2000, seed: int = 2026) -> list[chess.Board]:
    rng = random.Random(seed)
    boards: list[chess.Board] = []
    for i in range(n):
        b = chess.Board.from_chess960_pos((i * 19 + 7) % 960)
        plies = rng.randint(4, 140)
        for _ in range(plies):
            if b.is_game_over():
                break
            moves = list(b.legal_moves)
            if not moves:
                break
            # Bias 40% toward captures when available so endgame/middlegame phases are well represented.
            caps = [m for m in moves if b.is_capture(m)]
            b.push(rng.choice(caps) if (caps and rng.random() < 0.40) else rng.choice(moves))
        if b.king(chess.WHITE) is not None and b.king(chess.BLACK) is not None:
            boards.append(b)
    return boards


# ---------------------------------------------------------------------------
# Section 1: Color-Mirror Symmetry & Material Sanity
# ---------------------------------------------------------------------------
def run_section_1(mod95, mod10, boards: list[chess.Board]) -> None:
    print("=" * 76)
    print("1. COLOR-MIRROR SYMMETRY & MATERIAL SANITY TEST")
    print("=" * 76)

    diffs_10 = []
    diffs_95 = []
    for b in boards[:500]:
        bm = b.mirror()
        e1 = nnue_eval_fresh(mod10, b)
        e2 = nnue_eval_fresh(mod10, bm)
        diffs_10.append(abs(e1 - e2))

        h1 = mod95._evaluate_standard(b)
        h2 = mod95._evaluate_standard(bm)
        diffs_95.append(abs(h1 - h2))

    print(
        f"Mirror symmetry |eval(b) - eval(b.mirror())| over 500 Chess960 positions:\n"
        f"  Draft 11 NNUE : mean={np.mean(diffs_10):.3f} cp | max={max(diffs_10)} cp\n"
        f"  Draft 9.5 HCE : mean={np.mean(diffs_95):.3f} cp | max={max(diffs_95)} cp"
    )

    print("\nStartpos & single-piece removal sanity (STM centipawns):")
    print(f"  {'Position':<22} | {'D11 (WTM)':>9} | {'D11 (BTM)':>9} | {'D9.5 (WTM)':>10} | {'D9.5 (BTM)':>10}")
    print("  " + "-" * 70)

    cases = [
        ("Startpos", None),
        ("- White Pawn (e2)", chess.E2),
        ("- White Knight (b1)", chess.B1),
        ("- White Bishop (c1)", chess.C1),
        ("- White Rook (a1)", chess.A1),
        ("- White Queen (d1)", chess.D1),
        ("- Black Pawn (e7)", chess.E7),
        ("- Black Knight (b8)", chess.B8),
        ("- Black Bishop (c8)", chess.C8),
        ("- Black Rook (a8)", chess.A8),
        ("- Black Queen (d8)", chess.D8),
    ]
    for label, rm_sq in cases:
        bw = chess.Board()
        if rm_sq is not None:
            bw.remove_piece_at(rm_sq)
        bb = bw.copy()
        bb.turn = chess.BLACK
        d10_w = nnue_eval_fresh(mod10, bw)
        d10_b = nnue_eval_fresh(mod10, bb)
        d95_w = mod95._evaluate_standard(bw)
        d95_b = mod95._evaluate_standard(bb)
        print(f"  {label:<22} | {d10_w:9d} | {d10_b:9d} | {d95_w:10d} | {d95_b:10d}")


# ---------------------------------------------------------------------------
# Section 2: Weight Health & SCReLU Dead/Saturated Neuron Audit
# ---------------------------------------------------------------------------
def run_section_2(mod10, boards: list[chess.Board]) -> None:
    print("\n" + "=" * 76)
    print("2. TRAINING WEIGHT HEALTH & SCRELU NEURON AUDIT")
    print("=" * 76)

    sys.path.insert(0, str(ROOT / "artifacts"))
    nw = None
    for cand in ("nnue_weights_v3", "nnue_weights_v2", "nnue_weights"):
        if (ROOT / "artifacts" / f"{cand}.py").is_file():
            m_cand = importlib.import_module(cand)
            if getattr(m_cand, "FT_W_B91", None) == getattr(mod10, "FT_W_B91", None):
                nw = m_cand
                break
    if nw is None:
        nw = importlib.import_module("nnue_weights_v3" if (ROOT / "artifacts" / "nnue_weights_v3.py").is_file() else "nnue_weights_v2")

    ft_w, ft_b, out_w, out_b, psqt = nw.decode_weights()
    ft_flat = ft_w.reshape(-1)
    ow_flat = out_w.reshape(-1)

    print(
        f"FT_W (704x48 = {ft_flat.size:,}): min={ft_flat.min()} max={ft_flat.max()} "
        f"mean={ft_flat.mean():.2f} std={ft_flat.std():.2f} | "
        f"zero={(ft_flat == 0).mean()*100:.2f}% | "
        f"at_+-127={(np.abs(ft_flat) == 127).mean()*100:.2f}% | "
        f"ge_100={(np.abs(ft_flat) >= 100).mean()*100:.2f}%"
    )
    print(
        f"OUT_W (8x96  = {ow_flat.size:,}): min={ow_flat.min()} max={ow_flat.max()} "
        f"mean={ow_flat.mean():.2f} std={ow_flat.std():.2f} | "
        f"zero={(ow_flat == 0).mean()*100:.2f}% | "
        f"at_+-127={(np.abs(ow_flat) == 127).mean()*100:.2f}% | "
        f"ge_100={(np.abs(ow_flat) >= 100).mean()*100:.2f}%"
    )
    print(f"FT_B: min={ft_b.min()} max={ft_b.max()} mean={ft_b.mean():.2f}")
    print(f"OUT_B (in cp = b*400/262144): {[round(int(v)*400/262144, 1) for v in out_b]}")

    # Per-bucket OUT_W stats
    bkt_strs = []
    for bkt in range(8):
        bw = out_w[bkt]
        bkt_strs.append(f"B{bkt}:max|w|={np.abs(bw).max()},sat={(np.abs(bw)==127).sum()}")
    print("OUT_W per bucket: " + " | ".join(bkt_strs))

    if psqt is not None:
        ps_flat = psqt.reshape(-1)
        print(
            f"PSQT ({psqt.shape[0]}x{psqt.shape[1]} = {ps_flat.size:,}): min={ps_flat.min()} max={ps_flat.max()} "
            f"mean={ps_flat.mean():.2f} std={ps_flat.std():.2f}"
        )

    # Measure SCReLU accumulator activations across 2,000 Chess960 boards (4,000 perspectives)
    acc_dim = int(mod10.FT_B_BOTH.shape[0])
    h_dim = int(mod10.NNUE_H)
    accs = np.empty((len(boards), acc_dim), dtype=np.int32)
    for i, b in enumerate(boards):
        mod10._Searcher._nnue_write_board(b, accs[i])
    persp = accs[:, : 2 * h_dim].reshape(-1, h_dim)  # (2*N, H)

    dead_rates = (persp <= 0).mean(axis=0)          # fraction <= 0 per neuron
    sat_rates = (persp >= mod10.QA).mean(axis=0)    # fraction >= QA per neuron
    active_rates = ((persp > 0) & (persp < mod10.QA)).mean(axis=0)

    always_dead = int((dead_rates == 1.0).sum())
    mostly_dead = int((dead_rates >= 0.95).sum())
    always_sat = int((sat_rates == 1.0).sum())
    mostly_sat = int((sat_rates >= 0.90).sum())
    print(
        f"\nSCReLU neuron health across {len(persp):,} perspectives (48 neurons):\n"
        f"  Always dead (<=0 in 100%)   : {always_dead}/48 ({always_dead/48*100:.1f}%)\n"
        f"  Mostly dead (<=0 in >=95%)  : {mostly_dead}/48 ({mostly_dead/48*100:.1f}%)\n"
        f"  Always saturated (>=64 100%): {always_sat}/48 ({always_sat/48*100:.1f}%)\n"
        f"  Mostly sat (>=64 in >=90%)  : {mostly_sat}/48 ({mostly_sat/48*100:.1f}%)\n"
        f"  Mean across all neurons     : <=0: {dead_rates.mean()*100:.1f}% | "
        f"in (0,64): {active_rates.mean()*100:.1f}% | >=64: {sat_rates.mean()*100:.1f}%"
    )


# ---------------------------------------------------------------------------
# Section 3: Eval Scale & Accuracy vs Draft 9.5 HCE (+ Stockfish Sample)
# ---------------------------------------------------------------------------
def run_section_3(mod95, mod10, boards: list[chess.Board]) -> None:
    print("\n" + "=" * 76)
    print("3. EVAL SCALE & ACCURACY VS DRAFT 9.5 HCE (+ STOCKFISH 300 POS)")
    print("=" * 76)

    e10 = np.array([nnue_eval_fresh(mod10, b) for b in boards], dtype=np.float64)
    e95 = np.array([mod95._evaluate_standard(b) for b in boards], dtype=np.float64)

    def stats_line(name: str, arr: np.ndarray) -> str:
        aa = np.abs(arr)
        return (
            f"  {name:<14}: mean={arr.mean():+6.1f} std={arr.std():6.1f} | "
            f"|eval| P50={np.percentile(aa, 50):5.1f} P90={np.percentile(aa, 90):6.1f} "
            f"P99={np.percentile(aa, 99):6.1f} max={aa.max():6.1f}"
        )

    print(stats_line("Draft 11 NNUE", e10))
    print(stats_line("Draft 9.5 HCE", e95))
    corr = float(np.corrcoef(e10, e95)[0, 1])
    mae = float(np.mean(np.abs(e10 - e95)))
    std_ratio = float(e10.std() / max(1e-6, e95.std()))
    print(f"  D11 vs D9.5 (N={len(boards)}): corr={corr:.4f} | MAE={mae:.1f} cp | std_ratio(D11/D9.5)={std_ratio:.3f}")

    # Phase breakdown (endgame <= 10 pieces, middlegame 11..22, opening >= 23)
    pcs = np.array([b.occupied.bit_count() for b in boards])
    for lbl, mask in (("Endgame (<=10 pcs)", pcs <= 10), ("Middlegame (11-22)", (pcs >= 11) & (pcs <= 22)), ("Opening (>=23 pcs)", pcs >= 23)):
        if mask.sum() > 10:
            c = float(np.corrcoef(e10[mask], e95[mask])[0, 1])
            print(
                f"    {lbl:<20} (n={int(mask.sum()):4d}): D10 std={e10[mask].std():5.1f} vs "
                f"D9.5 std={e95[mask].std():5.1f} | corr={c:.3f} | MAE={np.mean(np.abs(e10[mask]-e95[mask])):.1f} cp"
            )

    if SF_PATH.is_file():
        n_sf = 300
        sf_cp = np.empty(n_sf, dtype=np.float64)
        engine = chess.engine.SimpleEngine.popen_uci(str(SF_PATH))
        engine.configure({"Threads": 1, "Hash": 16})
        try:
            for i, b in enumerate(boards[:n_sf]):
                info = engine.analyse(b, chess.engine.Limit(nodes=5000))
                sc = info["score"].pov(b.turn)
                sf_cp[i] = max(-2000.0, min(2000.0, float(sc.score(mate_score=2000))))
        finally:
            engine.quit()

        scale = math.log(10.0) / 400.0
        sf_wp = 1.0 / (1.0 + np.exp(-sf_cp * scale))
        d10_wp = 1.0 / (1.0 + np.exp(-e10[:n_sf] * scale))
        d95_wp = 1.0 / (1.0 + np.exp(-e95[:n_sf] * scale))
        print(f"\n  Ground-truth Stockfish (nodes=5000, N={n_sf} quiet/varied Chess960):")
        print(f"    SF std={sf_cp.std():.1f} cp | D11 std={e10[:n_sf].std():.1f} cp | D9.5 std={e95[:n_sf].std():.1f} cp")
        eg_mask = pcs[:n_sf] <= 10
        eg_c11 = float(np.corrcoef(e10[:n_sf][eg_mask], sf_cp[eg_mask])[0, 1]) if eg_mask.sum() > 2 else float("nan")
        eg_c95 = float(np.corrcoef(e95[:n_sf][eg_mask], sf_cp[eg_mask])[0, 1]) if eg_mask.sum() > 2 else float("nan")
        print(
            f"    Draft 13 NNUE vs SF: wp_MSE={np.mean((d10_wp - sf_wp)**2):.5f} | "
            f"cp_MAE={np.mean(np.abs(e10[:n_sf] - sf_cp)):.1f} | corr={np.corrcoef(e10[:n_sf], sf_cp)[0,1]:.4f} | "
            f"endgame_corr={eg_c11:.4f} (n={int(eg_mask.sum())})"
        )
        print(
            f"    Draft 9.5 HCE vs SF: wp_MSE={np.mean((d95_wp - sf_wp)**2):.5f} | "
            f"cp_MAE={np.mean(np.abs(e95[:n_sf] - sf_cp)):.1f} | corr={np.corrcoef(e95[:n_sf], sf_cp)[0,1]:.4f} | "
            f"endgame_corr={eg_c95:.4f} (n={int(eg_mask.sum())})"
        )

        # Quiet 250-pos Stockfish check (no-capture non-check positions)
        q_rng = random.Random(2026)
        q_boards: list[chess.Board] = []
        for qi in range(1500):
            qb = chess.Board.from_chess960_pos((qi * 19 + 7) % 960)
            for _ in range(q_rng.randint(6, 120)):
                if qb.is_game_over():
                    break
                qms = list(qb.legal_moves)
                qcaps = [mv for mv in qms if qb.is_capture(mv)]
                qb.push(q_rng.choice(qcaps) if (qcaps and q_rng.random() < 0.35) else q_rng.choice(qms))
            if not qb.is_game_over() and not qb.is_check() and not any(qb.is_capture(mv) for mv in qb.legal_moves):
                q_boards.append(qb)
            if len(q_boards) >= 250:
                break
        q_sf = np.empty(len(q_boards), dtype=np.float64)
        engine = chess.engine.SimpleEngine.popen_uci(str(SF_PATH))
        engine.configure({"Threads": 1, "Hash": 16})
        try:
            for qi, qb in enumerate(q_boards):
                qinfo = engine.analyse(qb, chess.engine.Limit(nodes=5000))
                qsc = qinfo["score"].pov(qb.turn)
                q_sf[qi] = max(-1500.0, min(1500.0, float(qsc.score(mate_score=2000))))
        finally:
            engine.quit()
        q_e13 = np.array([nnue_eval_fresh(mod10, qb) for qb in q_boards], dtype=np.float64)
        q_e95 = np.array([mod95._evaluate_standard(qb) for qb in q_boards], dtype=np.float64)
        q_pcs = np.array([qb.occupied.bit_count() for qb in q_boards])
        q_eg = q_pcs <= 10
        q_sf_wp = 1.0 / (1.0 + np.exp(-q_sf * scale))
        q_13_wp = 1.0 / (1.0 + np.exp(-q_e13 * scale))
        q_95_wp = 1.0 / (1.0 + np.exp(-q_e95 * scale))
        print(f"\n  Quiet Stockfish Benchmark (no-capture non-check, N={len(q_boards)}, SF std={q_sf.std():.1f} cp):")
        print(
            f"    Draft 13 NNUE (std={q_e13.std():.1f} cp): wp_MSE={np.mean((q_13_wp - q_sf_wp)**2):.5f} | "
            f"cp_MAE={np.mean(np.abs(q_e13 - q_sf)):.1f} | corr={np.corrcoef(q_e13, q_sf)[0,1]:.4f} | "
            f"endgame_corr={np.corrcoef(q_e13[q_eg], q_sf[q_eg])[0,1]:.4f} (n={int(q_eg.sum())})"
        )
        print(
            f"    Draft 9.5 HCE (std={q_e95.std():.1f} cp): wp_MSE={np.mean((q_95_wp - q_sf_wp)**2):.5f} | "
            f"cp_MAE={np.mean(np.abs(q_e95 - q_sf)):.1f} | corr={np.corrcoef(q_e95, q_sf)[0,1]:.4f} | "
            f"endgame_corr={np.corrcoef(q_e95[q_eg], q_sf[q_eg])[0,1]:.4f} (n={int(q_eg.sum())})"
        )


# ---------------------------------------------------------------------------
# Section 4: Depth-5 Node Explosion Breakdown
# ---------------------------------------------------------------------------
def _instrumented_depth5(mod, is_d10: bool, disable_corr: bool = False) -> dict[str, float]:
    """Run exact 5-position depth-5 self-check with search counters via source instrumentation."""
    src_path = Path(mod.__file__)
    src = src_path.read_text(encoding="utf-8")

    # Reset persistent tables for fair apples-to-apples comparison
    mod._tt_key[:] = [0] * mod.TT_SIZE
    mod._tt_depth[:] = [-1] * mod.TT_SIZE
    mod._tt_flag[:] = [0] * mod.TT_SIZE
    mod._tt_move[:] = [None] * mod.TT_SIZE
    mod._eval_key[:] = [0] * mod.EVAL_SIZE
    mod._corr_hist[0][:] = [0] * 16384
    mod._corr_hist[1][:] = [0] * 16384
    if not is_d10:
        mod._pk_key[:] = [None] * mod.PK_SIZE

    if disable_corr:
        orig_upd = mod._update_corr
        mod._update_corr = lambda *a, **kw: None

    # Detect indentation unit (2 spaces in D10, 4 spaces in D9.5)
    ind = "  " if is_d10 else "    "

    def must_replace(text: str, old: str, new: str, label: str) -> str:
        assert old in text, f"Instrumentation target missing ({label}): {old!r}"
        return text.replace(old, new, 1)

    patched = src
    patched = must_replace(
        patched,
        f"{ind*2}self.nodes = 0",
        f"{ind*2}self.nodes = 0\n"
        f"{ind*2}self.qs_nodes = 0\n"
        f"{ind*2}self.tt_cutoffs = 0\n"
        f"{ind*2}self.rfp_prunes = 0\n"
        f"{ind*2}self.razor_cuts = 0\n"
        f"{ind*2}self.nmp_tries = 0\n"
        f"{ind*2}self.nmp_cuts = 0\n"
        f"{ind*2}self.lmp_prunes = 0\n"
        f"{ind*2}self.fut_prunes = 0\n"
        f"{ind*2}self.fail_highs = 0\n"
        f"{ind*2}self.first_move_fh = 0\n"
        f"{ind*2}self.lmr_searches = 0\n"
        f"{ind*2}self.lmr_researches = 0\n"
        f"{ind*2}self.eval_misses = 0",
        "init_counters",
    )
    patched = must_replace(
        patched,
        f"{ind*2}val = self._nnue_eval_ply(ply)" if is_d10 else f"{ind*2}val = _evaluate_standard(self.board)",
        (f"{ind*2}self.eval_misses += 1\n{ind*2}val = self._nnue_eval_ply(ply)" if is_d10 else f"{ind*2}self.eval_misses += 1\n{ind*2}val = _evaluate_standard(self.board)"),
        "eval_misses",
    )
    patched = must_replace(
        patched,
        f"{ind}def _quiescence(self, alpha: int, beta: int, ply: int, qs_ply: int) -> int:\n{ind*2}self._check_time()",
        f"{ind}def _quiescence(self, alpha: int, beta: int, ply: int, qs_ply: int) -> int:\n{ind*2}self._check_time()\n{ind*2}self.qs_nodes += 1",
        "qs_nodes",
    )
    patched = must_replace(
        patched,
        f"{ind*4}if tt_hit_flag == TT_EXACT:\n{ind*5}return tt_hit_val\n{ind*4}if tt_hit_flag == TT_LOWER and tt_hit_val >= beta:\n{ind*5}return tt_hit_val\n{ind*4}if tt_hit_flag == TT_UPPER and tt_hit_val <= alpha:\n{ind*5}return tt_hit_val",
        f"{ind*4}if tt_hit_flag == TT_EXACT:\n{ind*5}self.tt_cutoffs += 1\n{ind*5}return tt_hit_val\n{ind*4}if tt_hit_flag == TT_LOWER and tt_hit_val >= beta:\n{ind*5}self.tt_cutoffs += 1\n{ind*5}return tt_hit_val\n{ind*4}if tt_hit_flag == TT_UPPER and tt_hit_val <= alpha:\n{ind*5}self.tt_cutoffs += 1\n{ind*5}return tt_hit_val",
        "tt_cutoffs",
    )
    patched = must_replace(
        patched,
        f"{ind*3}if depth <= 5 and search_eval - rfp_margin >= beta:\n{ind*4}return search_eval",
        f"{ind*3}if depth <= 5 and search_eval - rfp_margin >= beta:\n{ind*4}self.rfp_prunes += 1\n{ind*4}return search_eval",
        "rfp",
    )
    patched = must_replace(
        patched,
        f"{ind*3}if depth == 1 and search_eval + 200 <= alpha:\n{ind*4}return self._quiescence(alpha, beta, ply, 0)",
        f"{ind*3}if depth == 1 and search_eval + 200 <= alpha:\n{ind*4}self.razor_cuts += 1\n{ind*4}return self._quiescence(alpha, beta, ply, 0)",
        "razor",
    )
    patched = must_replace(
        patched,
        f"{ind*3}if allow_null and depth >= 3 and search_eval >= beta and self._has_non_pawn_material(b.turn):\n{ind*4}r = 2 + (1 if depth >= 6 else 0)",
        f"{ind*3}if allow_null and depth >= 3 and search_eval >= beta and self._has_non_pawn_material(b.turn):\n{ind*4}self.nmp_tries += 1\n{ind*4}r = 2 + (1 if depth >= 6 else 0)",
        "nmp_tries",
    )
    patched = must_replace(
        patched,
        f"{ind*4}if null_score >= beta:\n{ind*5}return beta if null_score > MATE_THRESHOLD else null_score",
        f"{ind*4}if null_score >= beta:\n{ind*5}self.nmp_cuts += 1\n{ind*5}return beta if null_score > MATE_THRESHOLD else null_score",
        "nmp_cuts",
    )
    patched = must_replace(
        patched,
        f"{ind*3}if score >= beta:\n{ind*4}if tt_quiet and ply < MAX_PLY:",
        f"{ind*3}if score >= beta:\n{ind*4}self.fail_highs += 1\n{ind*4}self.first_move_fh += 1\n{ind*4}if tt_quiet and ply < MAX_PLY:",
        "tt_fh",
    )
    d12_lmp = f"{ind*3}elif kind == 3:\n{ind*4}if moves_tried > 0 and best_score > -MATE_THRESHOLD:\n{ind*5}if (can_lmp and (len(quiet_searched) >= lmp_limit or aux < hist_prune_lim)) or (can_futility and static_eval + 95 * depth <= alpha):"
    if d12_lmp in patched:
        patched = must_replace(
            patched,
            d12_lmp,
            f"{ind*3}elif kind == 3:\n{ind*4}if moves_tried > 0 and best_score > -MATE_THRESHOLD:\n{ind*5}lmp_hit = can_lmp and (len(quiet_searched) >= lmp_limit or aux < hist_prune_lim)\n{ind*5}fut_hit = can_futility and static_eval + 95 * depth <= alpha\n{ind*5}if lmp_hit:\n{ind*6}self.lmp_prunes += 1\n{ind*5}elif fut_hit:\n{ind*6}self.fut_prunes += 1\n{ind*5}if lmp_hit or fut_hit:",
            "lmp_fut_d12",
        )
    else:
        patched = must_replace(
            patched,
            f"{ind*3}if kind == 3:\n{ind*4}if moves_tried > 0 and best_score > -MATE_THRESHOLD and (\n{ind*5}(can_lmp and len(quiet_searched) >= lmp_limit) or (can_futility and static_eval + 105 * depth <= alpha)\n{ind*4}):",
            f"{ind*3}if kind == 3:\n{ind*4}lmp_hit = can_lmp and len(quiet_searched) >= lmp_limit\n{ind*4}fut_hit = can_futility and static_eval + 105 * depth <= alpha\n{ind*4}if moves_tried > 0 and best_score > -MATE_THRESHOLD and (lmp_hit or fut_hit):\n{ind*5}if lmp_hit:\n{ind*6}self.lmp_prunes += 1\n{ind*5}else:\n{ind*6}self.fut_prunes += 1",
            "lmp_fut",
        )
    patched = must_replace(
        patched,
        f"{ind*5}if reduction > 0 and score > alpha:\n{ind*6}score = -self.negamax(next_depth, -alpha - 1, -alpha, ply + 1, move, True, c_exts, c_rsq, c_rval)",
        f"{ind*5}if reduction > 0:\n{ind*6}self.lmr_searches += 1\n{ind*5}if reduction > 0 and score > alpha:\n{ind*6}self.lmr_researches += 1\n{ind*6}score = -self.negamax(next_depth, -alpha - 1, -alpha, ply + 1, move, True, c_exts, c_rsq, c_rval)",
        "lmr",
    )
    patched = must_replace(
        patched,
        f"{ind*4}if alpha >= beta:\n{ind*5}if is_quiet and ply < MAX_PLY:",
        f"{ind*4}if alpha >= beta:\n{ind*5}self.fail_highs += 1\n{ind*5}if idx == 0:\n{ind*6}self.first_move_fh += 1\n{ind*5}if is_quiet and ply < MAX_PLY:",
        "main_fh",
    )
    if disable_corr:
        patched = must_replace(
            patched,
            "def _update_corr(turn_idx: int, corr_idx: int, depth: int, diff: int) -> None:",
            "def _update_corr(turn_idx: int, corr_idx: int, depth: int, diff: int) -> None:\n  return",
            "disable_corr",
        )

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(patched)
        tf_path = Path(tf.name)
    try:
        inst = _load_module_from_path(f"_inst_{'d10' if is_d10 else 'd95'}_{disable_corr}", tf_path)
    finally:
        tf_path.unlink(missing_ok=True)

    rng = random.Random(2026)
    test_ids = [rng.randint(0, 959) for _ in range(5)]
    keys = (
        "nodes", "qs_nodes", "eval_misses", "tt_cutoffs", "rfp_prunes",
        "razor_cuts", "nmp_tries", "nmp_cuts", "lmp_prunes", "fut_prunes",
        "fail_highs", "first_move_fh", "lmr_searches", "lmr_researches",
    )
    totals = {k: 0 for k in keys}
    t0 = time.perf_counter()
    for pid in test_ids:
        b = chess.Board.from_chess960_pos(pid)
        s = inst._Searcher(b, time.perf_counter() + 20.0, True)
        s.negamax(5, -inst.INF, inst.INF, 0, None, True)
        for k in keys:
            totals[k] += getattr(s, k)
    totals["elapsed_s"] = time.perf_counter() - t0
    if disable_corr:
        mod._update_corr = orig_upd
    return totals


def run_section_4(mod95, mod10) -> None:
    print("\n" + "=" * 76)
    print("4. DEPTH-5 NODE EXPLOSION BREAKDOWN (5 POSITIONS, SEED=2026)")
    print("=" * 76)

    s95 = _instrumented_depth5(mod95, is_d10=False, disable_corr=False)
    s10 = _instrumented_depth5(mod10, is_d10=True, disable_corr=False)
    s10_nocorr = _instrumented_depth5(mod10, is_d10=True, disable_corr=True)

    rows = [
        ("Total nodes", "nodes"),
        ("QS nodes", "qs_nodes"),
        ("Interior nodes", None),
        ("Eval cache misses", "eval_misses"),
        ("TT cutoffs", "tt_cutoffs"),
        ("RFP prunes", "rfp_prunes"),
        ("Razoring cuts", "razor_cuts"),
        ("NMP attempts", "nmp_tries"),
        ("NMP cutoffs", "nmp_cuts"),
        ("LMP prunes", "lmp_prunes"),
        ("Futility prunes", "fut_prunes"),
        ("Total fail-highs", "fail_highs"),
        ("1st-move fail-highs", "first_move_fh"),
        ("1st-move FH rate", None),
        ("LMR reduced searches", "lmr_searches"),
        ("LMR re-searches", "lmr_researches"),
    ]

    print(f"  {'Metric':<22} | {'D9.5 HCE':>10} | {'D11 NNUE':>10} | {'D11 (no corr)':>13} | {'D11/D9.5':>8}")
    print("  " + "-" * 74)
    for label, key in rows:
        if label == "Interior nodes":
            v95 = s95["nodes"] - s95["qs_nodes"]
            v10 = s10["nodes"] - s10["qs_nodes"]
            vnc = s10_nocorr["nodes"] - s10_nocorr["qs_nodes"]
        elif label == "1st-move FH rate":
            v95 = 100.0 * s95["first_move_fh"] / max(1, s95["fail_highs"])
            v10 = 100.0 * s10["first_move_fh"] / max(1, s10["fail_highs"])
            vnc = 100.0 * s10_nocorr["first_move_fh"] / max(1, s10_nocorr["fail_highs"])
            print(f"  {label:<22} | {v95:9.1f}% | {v10:9.1f}% | {vnc:12.1f}% | {v10-v95:+7.1f}%")
            continue
        else:
            v95, v10, vnc = s95[key], s10[key], s10_nocorr[key]
        ratio = v10 / max(1, v95)
        print(f"  {label:<22} | {v95:10,d} | {v10:10,d} | {vnc:13,d} | {ratio:7.2f}x")


# ---------------------------------------------------------------------------
# Section 5: Loss Breakdown vs Draft 9.5 HCE
# ---------------------------------------------------------------------------
def run_section_5(d95_path: Path) -> None:
    print("\n" + "=" * 76)
    print("5. LOSS BREAKDOWN VS DRAFT 9.5 HCE")
    print("=" * 76)

    if TASK_48G_LOG.is_file():
        w_w = w_d = w_l = b_w = b_d = b_l = 0
        win_plies, loss_plies, draw_reasons = [], [], []
        for line in TASK_48G_LOG.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line.startswith("["):
                continue
            is_w = "(W):" in line
            is_b = "(B):" in line
            if not (is_w or is_b):
                continue
            res_part = line.split("):", 1)[1].strip()
            res = res_part.split(" ", 1)[0]
            plies = int(line.split("p, max=")[0].rsplit(",", 1)[1].strip())
            if res == "1/2-1/2":
                if is_w:
                    w_d += 1
                else:
                    b_d += 1
                draw_reasons.append(res_part)
            elif (is_w and res == "1-0") or (is_b and res == "0-1"):
                if is_w:
                    w_w += 1
                else:
                    b_w += 1
                win_plies.append(plies)
            else:
                if is_w:
                    w_l += 1
                else:
                    b_l += 1
                loss_plies.append(plies)
        w_pts = w_w + 0.5 * w_d
        b_pts = b_w + 0.5 * b_d
        print(
            f"48-game gauntlet color split (from task-238.log):\n"
            f"  Draft 10 as White: +{w_w} ={w_d} -{w_l} ({w_pts:.1f}/24 = {w_pts/24*100:.1f}%)\n"
            f"  Draft 10 as Black: +{b_w} ={b_d} -{b_l} ({b_pts:.1f}/24 = {b_pts/24*100:.1f}%)\n"
            f"  Win plies  (n={len(win_plies)}): min={min(win_plies)} med={int(np.median(win_plies))} max={max(win_plies)}\n"
            f"  Loss plies (n={len(loss_plies)}): min={min(loss_plies)} med={int(np.median(loss_plies))} max={max(loss_plies)}"
        )

    # Run 12 fast diagnostic games (6 pairs @ 0.25s) and inspect Stockfish eval trajectories on losses/draws
    d10_path = ROOT / "sagax" / "bot.py"
    pids = pick_positions(6, 12345)
    sf_engine = chess.engine.SimpleEngine.popen_uci(str(SF_PATH)) if SF_PATH.is_file() else None
    if sf_engine is not None:
        sf_engine.configure({"Threads": 1, "Hash": 16})

    print(f"\n12 diagnostic games (Draft 10 vs Draft 9.5 @ 0.25s/move, seed=12345):")
    w_pts = b_pts = 0.0
    try:
        for pid in pids:
            for a_white in (True, False):
                pa = BotProcess(d10_path, name="d10", stderr=open(os.devnull, "w"))
                pb = BotProcess(d95_path, name="d95", stderr=open(os.devnull, "w"))
                w, b = (pa, pb) if a_white else (pb, pa)
                r = play_game(w, b, pid, time_limit=0.25, variant="standard")
                sc = r.score_for(a_white)
                if a_white:
                    w_pts += sc
                else:
                    b_pts += sc

                # Classify trajectory using Stockfish if available
                traj_note = ""
                if sf_engine is not None and sc < 1.0:
                    board = chess.Board.from_chess960_pos(pid)
                    # Replay moves from PGN
                    game = chess.pgn.read_game(io.StringIO(r.pgn))
                    moves = list(game.mainline_moves())
                    max_adv = -9999
                    max_adv_ply = 0
                    first_drop_ply = -1
                    first_drop_phase = -1
                    d10_color = chess.WHITE if a_white else chess.BLACK
                    prev_cp = 0
                    for idx, mv in enumerate(moves, 1):
                        board.push(mv)
                        if idx % 6 == 0 or idx == len(moves):
                            info = sf_engine.analyse(board, chess.engine.Limit(nodes=3000))
                            cp = info["score"].pov(d10_color).score(mate_score=2000)
                            if cp > max_adv:
                                max_adv = cp
                                max_adv_ply = idx
                            if first_drop_ply < 0 and (cp - prev_cp) <= -200 and cp <= -150:
                                first_drop_ply = idx
                                first_drop_phase = board.occupied.bit_count()
                            prev_cp = cp
                    if sc == 0.5 and max_adv >= 200:
                        traj_note = f" | UNCONVERTED ADV (peak +{max_adv}cp @ply{max_adv_ply})"
                    elif first_drop_ply >= 0:
                        stage = "endgame" if first_drop_phase <= 10 else ("middlegame" if first_drop_phase <= 22 else "opening")
                        traj_note = f" | drop@{first_drop_ply}p ({stage}, {first_drop_phase}pcs, peak +{max_adv}cp)"
                    else:
                        traj_note = f" | gradual (peak +{max_adv}cp)"
                side = "W" if a_white else "B"
                print(f"  pos#{pid:3d} ({side}): sc={sc:.1f} {r.result} ({r.reason}, {r.plies}p){traj_note}")
        print(f"  12g total: {(w_pts+b_pts):.1f}/12 (W={w_pts:.1f}/6, B={b_pts:.1f}/6)")
    finally:
        if sf_engine is not None:
            sf_engine.quit()


def main() -> None:
    with_games = "--with-games" in sys.argv[1:]
    boards = build_positions(2000, seed=2026)
    with tempfile.TemporaryDirectory() as tmp:
        mod95, mod10, d95_path = load_draft95_and_draft10(Path(tmp))
        run_section_1(mod95, mod10, boards)
        run_section_2(mod10, boards)
        run_section_3(mod95, mod10, boards)
        run_section_4(mod95, mod10)
        if with_games:
            run_section_5(d95_path)


if __name__ == "__main__":
    main()
