#!/usr/bin/env python3
"""
Offline Texel Tuner v2 for Team Sagax (Draft 3 Chess960 Evaluation).

Adds Draft 3 features (king tropism, minor-on-major threats, rook batteries,
passer-to-king proximity) and initializes PST priors to PeSTO values so PSTs
refine smoothly alongside scalar weights.
"""

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SF = ROOT / ".bin" / "stockfish" / "stockfish-linux-x86-64-universal"
SF_PATH = os.environ.get("STOCKFISH_PATH") or (str(DEFAULT_SF) if DEFAULT_SF.is_file() else shutil.which("stockfish"))
DATA_PATH = ROOT / "tools" / "texel_data.npz"
OUT_JSON = ROOT / "tools" / "tuned_weights.json"

sys.path.insert(0, str(ROOT / "sagax"))
import bot as sagax_bot  # noqa: E402

# ---------------------------------------------------------------------------
# Bitboard Masks (Same Geometry as bot.py)
# ---------------------------------------------------------------------------
FILE_MASKS = sagax_bot.FILE_MASKS
ADJ_FILE_MASKS = sagax_bot.ADJ_FILE_MASKS
PASSED_MASKS = sagax_bot.PASSED_MASKS
OUTPOST_MASKS = sagax_bot.OUTPOST_MASKS
SHIELD_MASKS = sagax_bot.SHIELD_MASKS
STORM_MASKS = sagax_bot.STORM_MASKS
KING_ZONE = sagax_bot.KING_ZONE
CENTER_DIST = sagax_bot.CENTER_DIST
SQ_DIST = sagax_bot.SQ_DIST

# Near-king ring (Chebyshev distance <= 2) for tropism checks
CHEBY_DIST = [[0] * 64 for _ in range(64)]
for _s1 in range(64):
    for _s2 in range(64):
        CHEBY_DIST[_s1][_s2] = max(abs((_s1 & 7) - (_s2 & 7)), abs((_s1 >> 3) - (_s2 >> 3)))

# Feature layout:
#   0..4:   Material P, N, B, R, Q
#   5:      Bishop pair
#   6..11:  Passed pawn ranks 1..6
#   12:     Passed pawn unblocked
#   13:     Isolated pawn
#   14:     Doubled pawn
#   15:     Connected pawn
#   16:     Knight mobility (mob - 4)
#   17:     Knight outpost
#   18:     Bishop mobility (mob - 6)
#   19:     Bad bishop (friendly pawns on same color complex)
#   20:     Rook open file
#   21:     Rook semi-open file
#   22:     Rook 7th rank
#   23:     Rook mobility (mob - 7)
#   24:     Queen mobility (mob - 14)
#   25:     Pawn threats on enemy N/B/R/Q
#   26:     King pawn shield
#   27:     King open file
#   28:     King semi-open file
#   29:     King adjacent open file
#   30:     King pawn storm
#   31:     King zone attack linear
#   32:     King zone attack quadratic
#   33:     Tempo
#   34:     Minor-on-major threats (N/B attacking enemy R/Q)
#   35:     Doubled / connected rooks on open or same file/rank
#   36:     King tropism pressure (enemy Q/R proximity <= 3 to own king, positive = good for White)
#   37:     Passer king support (enemy_king_dist - own_king_dist for rank>=4 passers)
#   38:     Loose/hanging piece threats (enemy N/B/R/Q attacked and not defended by enemy pawn)
#   39:     Trapped/cramped pieces (N/B/R with safe mobility <= 1)
#   40:     Pawn phalanx (horizontally connected pawns)
#   41:     Blocked unmoved central pawns (d2/e2 blocked by own piece, sym Black)
#   42:     Safe central space (c/d/e/f ranks 2-4 vs 5-7 not attacked by enemy pawns)
#   43:     Knight pawn-count scaling ((total_pawns - 10) * (wn - bn))
#   44:     King-zone pawn wedge (enemy pawn wedged at rank 6/7 next to castled king)
#   45:     Blockaded passed pawn (rank >= 3 passer immediately blocked ahead)
#   46..237: Symmetric 4x8 PSTs for P, N, B, R, Q, K (6 * 32 = 192)
N_SCALARS = 46
N_PST = 6 * 32
N_FEATS = N_SCALARS + N_PST  # 238 MG + 238 EG = 476 parameters

_CENTER_FILES = chess.BB_FILE_C | chess.BB_FILE_D | chess.BB_FILE_E | chess.BB_FILE_F
_W_SPACE_MASK = (chess.BB_RANK_2 | chess.BB_RANK_3 | chess.BB_RANK_4) & _CENTER_FILES
_B_SPACE_MASK = (chess.BB_RANK_5 | chess.BB_RANK_6 | chess.BB_RANK_7) & _CENTER_FILES

WEDGE_MASKS = [[0] * 64, [0] * 64]
for _sq in range(64):
    _f = _sq & 7
    _r = _sq >> 3
    _files = FILE_MASKS[_f] | ADJ_FILE_MASKS[_f]
    if _r <= 1:
        WEDGE_MASKS[1][_sq] = _files & (chess.BB_RANK_2 | chess.BB_RANK_3)
    if _r >= 6:
        WEDGE_MASKS[0][_sq] = _files & (chess.BB_RANK_6 | chess.BB_RANK_7)


def _sym_pst_idx(pt: int, color: bool, sq: int) -> int:
    r = (7 - (sq >> 3)) if color == chess.WHITE else (sq >> 3)
    f = sq & 7
    f_sym = f if f < 4 else (7 - f)
    return N_SCALARS + (pt - 1) * 32 + r * 4 + f_sym


def extract_features(board: chess.Board) -> tuple[np.ndarray, int]:
    vec = np.zeros(N_FEATS, dtype=np.float32)

    occ = board.occupied
    w_occ = board.occupied_co[chess.WHITE]
    b_occ = board.occupied_co[chess.BLACK]
    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    kings = board.kings

    w_pawns = pawns & w_occ
    b_pawns = pawns & b_occ
    w_majors = (rooks | queens) & w_occ
    b_majors = (rooks | queens) & b_occ
    phase = 0

    wk_bb = kings & w_occ
    bk_bb = kings & b_occ
    wk_sq = (wk_bb & -wk_bb).bit_length() - 1
    bk_sq = (bk_bb & -bk_bb).bit_length() - 1
    w_kzone = KING_ZONE[wk_sq]
    b_kzone = KING_ZONE[bk_sq]

    # --- Pawns & Pawn Threats ---
    w_pawn_att = (((w_pawns << 7) & ~chess.BB_FILE_H) | ((w_pawns << 9) & ~chess.BB_FILE_A)) & chess.BB_ALL
    b_pawn_att = ((b_pawns >> 7) & ~chess.BB_FILE_A) | ((b_pawns >> 9) & ~chess.BB_FILE_H)
    w_all_att = w_pawn_att
    b_all_att = b_pawn_att
    vec[25] += (w_pawn_att & (b_occ ^ b_pawns ^ bk_bb)).bit_count()
    vec[25] -= (b_pawn_att & (w_occ ^ w_pawns ^ wk_bb)).bit_count()
    vec[40] += ((w_pawns << 1) & ~chess.BB_FILE_A & w_pawns).bit_count()
    vec[40] -= ((b_pawns << 1) & ~chess.BB_FILE_A & b_pawns).bit_count()
    if (w_pawns & chess.BB_D2) and (w_occ & chess.BB_D3):
        vec[41] += 1.0
    if (w_pawns & chess.BB_E2) and (w_occ & chess.BB_E3):
        vec[41] += 1.0
    if (b_pawns & chess.BB_D7) and (b_occ & chess.BB_D6):
        vec[41] -= 1.0
    if (b_pawns & chess.BB_E7) and (b_occ & chess.BB_E6):
        vec[41] -= 1.0
    vec[42] += (_W_SPACE_MASK & ~w_pawns & ~b_pawn_att).bit_count()
    vec[42] -= (_B_SPACE_MASK & ~b_pawns & ~w_pawn_att).bit_count()
    vec[44] += (w_pawns & WEDGE_MASKS[0][bk_sq]).bit_count()
    vec[44] -= (b_pawns & WEDGE_MASKS[1][wk_sq]).bit_count()

    wp = w_pawns
    while wp:
        lsb = wp & -wp
        sq = lsb.bit_length() - 1
        wp ^= lsb
        vec[0] += 1.0
        vec[_sym_pst_idx(1, True, sq)] += 1.0
        f = sq & 7
        r = sq >> 3
        if not (PASSED_MASKS[1][sq] & b_pawns):
            if 1 <= r <= 6:
                vec[6 + (r - 1)] += 1.0
            if not (chess.BB_FILES[f] & occ & ~((1 << (sq + 1)) - 1)):
                vec[12] += 1.0
            elif r >= 3 and ((occ >> (sq + 8)) & 1):
                vec[45] += 1.0
            if r >= 4:
                vec[37] += (CHEBY_DIST[sq][bk_sq] - CHEBY_DIST[sq][wk_sq])
        if not (ADJ_FILE_MASKS[f] & w_pawns):
            vec[13] += 1.0
        if (FILE_MASKS[f] & w_pawns) ^ lsb:
            vec[14] += 1.0
        if chess.BB_PAWN_ATTACKS[chess.BLACK][sq] & w_pawns:
            vec[15] += 1.0

    bp = b_pawns
    while bp:
        lsb = bp & -bp
        sq = lsb.bit_length() - 1
        bp ^= lsb
        vec[0] -= 1.0
        vec[_sym_pst_idx(1, False, sq)] -= 1.0
        f = sq & 7
        r = 7 - (sq >> 3)
        if not (PASSED_MASKS[0][sq] & w_pawns):
            if 1 <= r <= 6:
                vec[6 + (r - 1)] -= 1.0
            if not (chess.BB_FILES[f] & occ & ((1 << sq) - 1)):
                vec[12] -= 1.0
            elif r >= 3 and ((occ >> (sq - 8)) & 1):
                vec[45] -= 1.0
            if r >= 4:
                vec[37] -= (CHEBY_DIST[sq][wk_sq] - CHEBY_DIST[sq][bk_sq])
        if not (ADJ_FILE_MASKS[f] & b_pawns):
            vec[13] -= 1.0
        if (FILE_MASKS[f] & b_pawns) ^ lsb:
            vec[14] -= 1.0
        if chess.BB_PAWN_ATTACKS[chess.WHITE][sq] & b_pawns:
            vec[15] -= 1.0

    w_att_units = w_att_cnt = 0
    w_q_att = False
    b_att_units = b_att_cnt = 0
    b_q_att = False

    # --- Knights ---
    wn_all = knights & w_occ
    wn_cnt = wn_all.bit_count()
    wn = wn_all
    while wn:
        lsb = wn & -wn
        sq = lsb.bit_length() - 1
        wn ^= lsb
        phase += 1
        vec[1] += 1.0
        vec[_sym_pst_idx(2, True, sq)] += 1.0
        att = chess.BB_KNIGHT_ATTACKS[sq]
        w_all_att |= att
        mob = (att & ~w_occ & ~b_pawn_att).bit_count()
        vec[16] += mob - 4
        if mob <= 1:
            vec[39] += 1.0
        vec[34] += (att & b_majors).bit_count()
        if (sq >> 3) >= 3 and not (OUTPOST_MASKS[1][sq] & b_pawns) and (chess.BB_PAWN_ATTACKS[chess.BLACK][sq] & w_pawns):
            vec[17] += 1.0
        if att & b_kzone:
            w_att_units += 2
            w_att_cnt += 1

    bn_all = knights & b_occ
    bn_cnt = bn_all.bit_count()
    bn = bn_all
    while bn:
        lsb = bn & -bn
        sq = lsb.bit_length() - 1
        bn ^= lsb
        phase += 1
        vec[1] -= 1.0
        vec[_sym_pst_idx(2, False, sq)] -= 1.0
        att = chess.BB_KNIGHT_ATTACKS[sq]
        b_all_att |= att
        mob = (att & ~b_occ & ~w_pawn_att).bit_count()
        vec[16] -= mob - 4
        if mob <= 1:
            vec[39] -= 1.0
        vec[34] -= (att & w_majors).bit_count()
        if (sq >> 3) <= 4 and not (OUTPOST_MASKS[0][sq] & w_pawns) and (chess.BB_PAWN_ATTACKS[chess.WHITE][sq] & b_pawns):
            vec[17] -= 1.0
        if att & w_kzone:
            b_att_units += 2
            b_att_cnt += 1

    vec[43] = (pawns.bit_count() - 10) * (wn_cnt - bn_cnt)

    # --- Bishops ---
    wb = bishops & w_occ
    if wb.bit_count() >= 2:
        vec[5] += 1.0
    while wb:
        lsb = wb & -wb
        sq = lsb.bit_length() - 1
        wb ^= lsb
        phase += 1
        vec[2] += 1.0
        vec[_sym_pst_idx(3, True, sq)] += 1.0
        att = chess.BB_DIAG_ATTACKS[sq][occ & chess.BB_DIAG_MASKS[sq]]
        w_all_att |= att
        mob = (att & ~w_occ & ~b_pawn_att).bit_count()
        vec[18] += mob - 6
        if mob <= 1:
            vec[39] += 1.0
        vec[34] += (att & b_majors).bit_count()
        sq_mask = chess.BB_LIGHT_SQUARES if (lsb & chess.BB_LIGHT_SQUARES) else chess.BB_DARK_SQUARES
        vec[19] += (w_pawns & sq_mask).bit_count()
        if att & b_kzone:
            w_att_units += 2
            w_att_cnt += 1

    bb = bishops & b_occ
    if bb.bit_count() >= 2:
        vec[5] -= 1.0
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        phase += 1
        vec[2] -= 1.0
        vec[_sym_pst_idx(3, False, sq)] -= 1.0
        att = chess.BB_DIAG_ATTACKS[sq][occ & chess.BB_DIAG_MASKS[sq]]
        b_all_att |= att
        mob = (att & ~b_occ & ~w_pawn_att).bit_count()
        vec[18] -= mob - 6
        if mob <= 1:
            vec[39] -= 1.0
        vec[34] -= (att & w_majors).bit_count()
        sq_mask = chess.BB_LIGHT_SQUARES if (lsb & chess.BB_LIGHT_SQUARES) else chess.BB_DARK_SQUARES
        vec[19] -= (b_pawns & sq_mask).bit_count()
        if att & w_kzone:
            b_att_units += 2
            b_att_cnt += 1

    # --- Rooks ---
    wr_all = rooks & w_occ
    wr = wr_all
    while wr:
        lsb = wr & -wr
        sq = lsb.bit_length() - 1
        wr ^= lsb
        phase += 2
        vec[3] += 1.0
        vec[_sym_pst_idx(4, True, sq)] += 1.0
        fmask = FILE_MASKS[sq & 7]
        if not (fmask & w_pawns):
            if not (fmask & b_pawns):
                vec[20] += 1.0
            else:
                vec[21] += 1.0
        if (sq >> 3) == 6:
            vec[22] += 1.0
        att = (
            chess.BB_FILE_ATTACKS[sq][occ & chess.BB_FILE_MASKS[sq]]
            | chess.BB_RANK_ATTACKS[sq][occ & chess.BB_RANK_MASKS[sq]]
        )
        w_all_att |= att
        mob = (att & ~w_occ & ~b_pawn_att).bit_count()
        vec[23] += mob - 7
        if mob <= 1:
            vec[39] += 1.0
        if att & wr_all:
            vec[35] += 0.5
        if att & b_kzone:
            w_att_units += 3
            w_att_cnt += 1
        if CHEBY_DIST[sq][bk_sq] <= 3:
            vec[36] += (4 - CHEBY_DIST[sq][bk_sq])

    br_all = rooks & b_occ
    br = br_all
    while br:
        lsb = br & -br
        sq = lsb.bit_length() - 1
        br ^= lsb
        phase += 2
        vec[3] -= 1.0
        vec[_sym_pst_idx(4, False, sq)] -= 1.0
        fmask = FILE_MASKS[sq & 7]
        if not (fmask & b_pawns):
            if not (fmask & w_pawns):
                vec[20] -= 1.0
            else:
                vec[21] -= 1.0
        if (sq >> 3) == 1:
            vec[22] -= 1.0
        att = (
            chess.BB_FILE_ATTACKS[sq][occ & chess.BB_FILE_MASKS[sq]]
            | chess.BB_RANK_ATTACKS[sq][occ & chess.BB_RANK_MASKS[sq]]
        )
        b_all_att |= att
        mob = (att & ~b_occ & ~w_pawn_att).bit_count()
        vec[23] -= mob - 7
        if mob <= 1:
            vec[39] -= 1.0
        if att & br_all:
            vec[35] -= 0.5
        if att & w_kzone:
            b_att_units += 3
            b_att_cnt += 1
        if CHEBY_DIST[sq][wk_sq] <= 3:
            vec[36] -= (4 - CHEBY_DIST[sq][wk_sq])

    # --- Queens ---
    wq = queens & w_occ
    while wq:
        lsb = wq & -wq
        sq = lsb.bit_length() - 1
        wq ^= lsb
        phase += 4
        vec[4] += 1.0
        vec[_sym_pst_idx(5, True, sq)] += 1.0
        att = (
            chess.BB_DIAG_ATTACKS[sq][occ & chess.BB_DIAG_MASKS[sq]]
            | chess.BB_FILE_ATTACKS[sq][occ & chess.BB_FILE_MASKS[sq]]
            | chess.BB_RANK_ATTACKS[sq][occ & chess.BB_RANK_MASKS[sq]]
        )
        w_all_att |= att
        vec[24] += (att & ~w_occ & ~b_pawn_att).bit_count() - 14
        if att & b_kzone:
            w_att_units += 5
            w_att_cnt += 1
            w_q_att = True
        if CHEBY_DIST[sq][bk_sq] <= 3:
            vec[36] += 2 * (4 - CHEBY_DIST[sq][bk_sq])

    bq = queens & b_occ
    while bq:
        lsb = bq & -bq
        sq = lsb.bit_length() - 1
        bq ^= lsb
        phase += 4
        vec[4] -= 1.0
        vec[_sym_pst_idx(5, False, sq)] -= 1.0
        att = (
            chess.BB_DIAG_ATTACKS[sq][occ & chess.BB_DIAG_MASKS[sq]]
            | chess.BB_FILE_ATTACKS[sq][occ & chess.BB_FILE_MASKS[sq]]
            | chess.BB_RANK_ATTACKS[sq][occ & chess.BB_RANK_MASKS[sq]]
        )
        b_all_att |= att
        vec[24] -= (att & ~b_occ & ~w_pawn_att).bit_count() - 14
        if att & w_kzone:
            b_att_units += 5
            b_att_cnt += 1
            b_q_att = True
        if CHEBY_DIST[sq][wk_sq] <= 3:
            vec[36] -= 2 * (4 - CHEBY_DIST[sq][wk_sq])

    vec[38] = (
        ((b_occ ^ b_pawns ^ bk_bb) & w_all_att & ~b_pawn_att).bit_count()
        - ((w_occ ^ w_pawns ^ wk_bb) & b_all_att & ~w_pawn_att).bit_count()
    )

    # --- King PST + Dynamic King Safety ---
    vec[_sym_pst_idx(6, True, wk_sq)] += 1.0
    vec[_sym_pst_idx(6, False, bk_sq)] -= 1.0

    vec[26] += (SHIELD_MASKS[1][wk_sq] & w_pawns).bit_count() - (SHIELD_MASKS[0][bk_sq] & b_pawns).bit_count()

    wk_f = wk_sq & 7
    bk_f = bk_sq & 7
    if not (FILE_MASKS[wk_f] & w_pawns):
        vec[27 if not (FILE_MASKS[wk_f] & b_pawns) else 28] += 1.0
    if not (FILE_MASKS[bk_f] & b_pawns):
        vec[27 if not (FILE_MASKS[bk_f] & w_pawns) else 28] -= 1.0

    for df in (-1, 1):
        fw = wk_f + df
        if 0 <= fw < 8 and not (FILE_MASKS[fw] & w_pawns):
            vec[29] += 1.0
        fb = bk_f + df
        if 0 <= fb < 8 and not (FILE_MASKS[fb] & b_pawns):
            vec[29] -= 1.0

    vec[30] += (STORM_MASKS[1][wk_sq] & b_pawns).bit_count() - (STORM_MASKS[0][bk_sq] & w_pawns).bit_count()

    vec[31] += w_att_units - b_att_units
    w_danger = (b_att_units * b_att_units) / 16.0 if (b_att_cnt >= 2 or b_q_att) else 0.0
    b_danger = (w_att_units * w_att_units) / 16.0 if (w_att_cnt >= 2 or w_q_att) else 0.0
    vec[32] += b_danger - w_danger

    vec[33] = 1.0 if board.turn == chess.WHITE else -1.0
    return vec, min(24, phase)


def generate_dataset(num_games: int, seed: int, sf_depth: int, out_path: Path):
    rng = random.Random(seed)
    engine = chess.engine.SimpleEngine.popen_uci(SF_PATH)
    engine.configure({"Threads": 4, "Hash": 64})

    feats_list = []
    phases_list = []
    sf_cps = []
    outcomes_list = []

    t0 = time.perf_counter()
    try:
        for g in range(num_games):
            pid = (g * 97 + rng.randint(0, 959)) % 960
            board = chess.Board.from_chess960_pos(pid)
            game_positions = []

            while not board.is_game_over() and board.ply() < 160:
                ply = board.ply()
                if ply < 6 and rng.random() < 0.65:
                    move = rng.choice(list(board.legal_moves))
                else:
                    info = engine.analyse(board, chess.engine.Limit(depth=3))
                    pv = info.get("pv")
                    if not pv:
                        break
                    move = pv[0]

                if ply >= 6 and not board.is_check() and not board.is_capture(move) and not move.promotion:
                    if rng.random() < 0.45:
                        info_lbl = engine.analyse(board, chess.engine.Limit(depth=sf_depth))
                        sc = info_lbl["score"].pov(chess.WHITE)
                        if not sc.is_mate():
                            cp = sc.score()
                            if cp is not None and abs(cp) <= 1800:
                                fvec, ph = extract_features(board)
                                game_positions.append((fvec, ph, cp))

                board.push(move)

            out = board.outcome()
            res = 0.5 if (out is None or out.winner is None) else (1.0 if out.winner == chess.WHITE else 0.0)

            for fvec, ph, cp in game_positions:
                feats_list.append(fvec)
                phases_list.append(ph)
                sf_cps.append(cp)
                outcomes_list.append(res)

            if (g + 1) % 50 == 0:
                dt = time.perf_counter() - t0
                print(
                    f"  Generated {g + 1}/{num_games} games | {len(feats_list)} quiet positions "
                    f"| {dt:.1f}s ({len(feats_list) / dt:.1f} pos/s)"
                )
    finally:
        engine.quit()

    X = np.vstack(feats_list).astype(np.float32)
    phases = np.array(phases_list, dtype=np.float32)
    cps = np.array(sf_cps, dtype=np.float32)
    outcomes = np.array(outcomes_list, dtype=np.float32)
    np.savez_compressed(out_path, X=X, phases=phases, cps=cps, outcomes=outcomes)
    print(f"Saved {len(X)} positions to {out_path}")


def _build_prior() -> np.ndarray:
    prior = np.zeros(2 * N_FEATS, dtype=np.float64)
    mat_mg = [95.0, 355.0, 375.0, 535.0, 1060.0]
    mat_eg = [100.0, 310.0, 330.0, 560.0, 1020.0]
    for i in range(5):
        prior[i] = mat_mg[i]
        prior[N_FEATS + i] = mat_eg[i]
    prior[5] = 54.0
    prior[N_FEATS + 5] = 48.0
    for r in range(6):
        prior[6 + r] = [6, 12, 22, 42, 78, 138][r]
        prior[N_FEATS + 6 + r] = [12, 24, 40, 74, 145, 235][r]

    # Seed PST priors from current symmetric tables (stripping base material)
    for pt in range(1, 7):
        mg_tbl = sagax_bot.PST_MAT_MG[pt][0]
        eg_tbl = sagax_bot.PST_MAT_EG[pt][0]
        mg_base = sagax_bot.MG_VAL[pt]
        eg_base = sagax_bot.EG_VAL[pt]
        for r in range(8):
            for f in range(4):
                idx = N_SCALARS + (pt - 1) * 32 + r * 4 + f
                prior[idx] = float(mg_tbl[r * 8 + f] - mg_base)
                prior[N_FEATS + idx] = float(eg_tbl[r * 8 + f] - eg_base)
    return prior


def fit_weights(data_path: Path, epochs: int = 2500, lr: float = 0.8, l2: float = 1e-7):
    d = np.load(data_path)
    X = d["X"]
    phases = d["phases"]
    cps = d["cps"]
    outcomes = d["outcomes"]

    K = 400.0
    sf_prob = 1.0 / (1.0 + np.power(10.0, -cps / K))
    y_all = 0.75 * sf_prob + 0.25 * outcomes

    w_mg = (phases / 24.0)[:, None]
    w_eg = ((24.0 - phases) / 24.0)[:, None]
    Z_all = np.hstack([X * w_mg, X * w_eg]).astype(np.float64)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y_all))
    split = int(0.8 * len(y_all))
    tr_idx, va_idx = perm[:split], perm[split:]
    Z, y = Z_all[tr_idx], y_all[tr_idx]
    Z_val, y_val = Z_all[va_idx], y_all[va_idx]

    prior = _build_prior()
    w = prior.copy()
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    b1, b2, eps = 0.9, 0.999, 1e-8
    ln10_K = np.log(10.0) / K

    reg = np.full(2 * N_FEATS, l2, dtype=np.float64)
    reg[N_SCALARS:N_FEATS] = l2 * 4.0
    reg[N_FEATS + N_SCALARS:] = l2 * 4.0

    n = float(len(y))
    init_val = 1.0 / (1.0 + np.exp(-np.clip((Z_val @ w) * ln10_K, -20.0, 20.0)))
    print(f"Train={len(y)}, Val={len(y_val)} | Initial Val MSE: {np.mean((init_val - y_val) ** 2):.6f}")

    for ep in range(1, epochs + 1):
        scores = Z @ w
        logits = np.clip(scores * ln10_K, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        err = (p - y) * ln10_K
        grad = (Z.T @ err) / n + reg * (w - prior)

        cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * ep / epochs)))
        m = b1 * m + (1.0 - b1) * grad
        v = b2 * v + (1.0 - b2) * (grad * grad)
        m_hat = m / (1.0 - b1 ** ep)
        v_hat = v / (1.0 - b2 ** ep)
        w -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

        if ep % 500 == 0 or ep == epochs:
            tr_mse = float(np.mean((p - y) ** 2))
            p_val = 1.0 / (1.0 + np.exp(-np.clip((Z_val @ w) * ln10_K, -20.0, 20.0)))
            va_mse = float(np.mean((p_val - y_val) ** 2))
            print(
                f"  epoch {ep:4d}: train_MSE={tr_mse:.6f} val_MSE={va_mse:.6f} | "
                f"P={w[0]:.0f}/{w[N_FEATS]:.0f} N={w[1]:.0f}/{w[N_FEATS+1]:.0f} "
                f"B={w[2]:.0f}/{w[N_FEATS+2]:.0f} R={w[3]:.0f}/{w[N_FEATS+3]:.0f} Q={w[4]:.0f}/{w[N_FEATS+4]:.0f}"
            )

    scale = 96.0 / max(45.0, float((w[0] + w[N_FEATS]) * 0.5))
    w *= scale

    mg_w = np.round(w[:N_FEATS]).astype(int).tolist()
    eg_w = np.round(w[N_FEATS:]).astype(int).tolist()

    names = [
        "pawn", "knight", "bishop", "rook", "queen", "bishop_pair",
        "pass_r1", "pass_r2", "pass_r3", "pass_r4", "pass_r5", "pass_r6", "pass_unblocked",
        "isolated", "doubled", "connected",
        "knight_mob", "knight_outpost", "bishop_mob", "bad_bishop",
        "rook_open", "rook_semi", "rook_7th", "rook_mob", "queen_mob", "pawn_threat",
        "king_shield", "king_open", "king_semi", "king_adj_open", "king_storm",
        "king_att_lin", "king_att_quad", "tempo",
        "minor_threat", "rook_battery", "king_tropism", "passer_king_dist",
        "loose_threat", "trapped_piece", "pawn_phalanx", "blocked_center",
        "central_space", "knight_pawn_scale", "king_wedge", "passer_blocked",
    ]
    print("\nTuned Scalar Weights (MG / EG):")
    scalars = {}
    for idx, name in enumerate(names):
        scalars[name] = [mg_w[idx], eg_w[idx]]
        print(f"  {name:18s}: MG={mg_w[idx]:4d}  EG={eg_w[idx]:4d}")

    def expand_pst(arr_offset: int, w_vec: list[int]) -> dict[str, list[int]]:
        pnames = ["PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN", "KING"]
        out = {}
        for p_idx, pname in enumerate(pnames):
            tbl = []
            base = arr_offset + p_idx * 32
            for r in range(8):
                tbl.extend(w_vec[base + r * 4 + (f if f < 4 else 7 - f)] for f in range(8))
            out[pname] = tbl
        return out

    result = {
        "scalars": scalars,
        "pst_mg": expand_pst(N_SCALARS, mg_w),
        "pst_eg": expand_pst(N_SCALARS, eg_w),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved tuned weights to {OUT_JSON}")


def main():
    ap = argparse.ArgumentParser(description="Offline Stockfish-guided Texel tuner v2 for Sagax.")
    ap.add_argument("--games", type=int, default=700, help="Chess960 games to generate (default: 700)")
    ap.add_argument("--sf-depth", type=int, default=6, help="Stockfish labeling depth (default: 6)")
    ap.add_argument("--seed", type=int, default=777, help="RNG seed")
    ap.add_argument("--skip-gen", action="store_true", help="Fit existing dataset without regenerating")
    ap.add_argument("--out", type=str, default=str(DATA_PATH), help="Dataset .npz path")
    args = ap.parse_args()

    if not args.skip_gen:
        print(f"Generating quiet Chess960 dataset ({args.games} games, SF depth={args.sf_depth})...")
        generate_dataset(args.games, args.seed, args.sf_depth, Path(args.out))
    fit_weights(Path(args.out))


if __name__ == "__main__":
    main()
