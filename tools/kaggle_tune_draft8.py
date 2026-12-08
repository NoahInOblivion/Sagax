#!/usr/bin/env python3
"""
Kaggle T4 GPU Texel Tuner for Sagax Draft 8 (Chess960).

Self-contained PyTorch script (`device="cuda"` when available):
  1. Loads `/kaggle/working/chess960_40k.tsv` (`fen \t white_cp \t white_wdl`),
     optionally blends up to 300,000 quiet entries from `/tmp/dfrc_unpacked.plain`,
     shuffles, and caps at 1,000,000 positions.
  2. Extracts ALL 46 Draft 7 tapered HCE features (`sagax/bot.py` / `tools/texel_tune.py`)
     plus Draft 8 additions (`tarrasch_own`, `tarrasch_opp`, `passer_enemy_k_prox`,
     `passer_own_k_prox`, `king_att_zone`) and separated zero-mean 4x8 symmetric PSTs
     (with Rank 1 & Rank 8 pawn squares masked to 0 and centered piece mobility).
  3. Trains with standard chess logistic scaling (`SCALE = ln(10) / 400`),
     `target = 0.75 * sigmoid(eval_cp * SCALE) + 0.25 * wdl`, and `AdamW(weight_decay=0.0)`
     + zero-mean PST projection so material weights remain anchored at centipawn scale.
  4. Prints `=== PASTE INTO SAGAX BOT.PY ===` constants matching `sagax/bot.py` names.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Bitboard Geometry (Matches sagax/bot.py)
# ---------------------------------------------------------------------------
FILE_MASKS = [chess.BB_FILES[f] for f in range(8)]
ADJ_FILE_MASKS = [
    (chess.BB_FILES[f - 1] if f > 0 else 0) | (chess.BB_FILES[f + 1] if f < 7 else 0)
    for f in range(8)
]

PASSED_MASKS = [[0] * 64, [0] * 64]
OUTPOST_MASKS = [[0] * 64, [0] * 64]
BEHIND_FILE_MASKS = [[0] * 64, [0] * 64]
SHIELD_MASKS = [[0] * 64, [0] * 64]
STORM_MASKS = [[0] * 64, [0] * 64]
WEDGE_MASKS = [[0] * 64, [0] * 64]
KING_ZONE = [0] * 64
CHEBY_DIST = [[0] * 64 for _ in range(64)]

_CENTER_FILES = chess.BB_FILE_C | chess.BB_FILE_D | chess.BB_FILE_E | chess.BB_FILE_F
_W_SPACE_MASK = (chess.BB_RANK_2 | chess.BB_RANK_3 | chess.BB_RANK_4) & _CENTER_FILES
_B_SPACE_MASK = (chess.BB_RANK_5 | chess.BB_RANK_6 | chess.BB_RANK_7) & _CENTER_FILES

for _sq in range(64):
    _r = _sq >> 3
    _f = _sq & 7
    _files = FILE_MASKS[_f] | ADJ_FILE_MASKS[_f]
    _adj = ADJ_FILE_MASKS[_f]

    _w_ahead = 0
    for _rr in range(_r + 1, 8):
        _w_ahead |= chess.BB_RANKS[_rr]
    _b_ahead = 0
    for _rr in range(0, _r):
        _b_ahead |= chess.BB_RANKS[_rr]

    PASSED_MASKS[1][_sq] = _files & _w_ahead
    PASSED_MASKS[0][_sq] = _files & _b_ahead
    OUTPOST_MASKS[1][_sq] = _adj & _w_ahead
    OUTPOST_MASKS[0][_sq] = _adj & _b_ahead
    BEHIND_FILE_MASKS[1][_sq] = FILE_MASKS[_f] & _b_ahead
    BEHIND_FILE_MASKS[0][_sq] = FILE_MASKS[_f] & _w_ahead

    _w_shield = 0
    for _rr in (_r + 1, _r + 2):
        if 0 <= _rr < 8:
            _w_shield |= chess.BB_RANKS[_rr]
    _b_shield = 0
    for _rr in (_r - 1, _r - 2):
        if 0 <= _rr < 8:
            _b_shield |= chess.BB_RANKS[_rr]
    SHIELD_MASKS[1][_sq] = _files & _w_shield
    SHIELD_MASKS[0][_sq] = _files & _b_shield

    _w_storm = 0
    for _rr in (_r - 1, _r, _r + 1, _r + 2, _r + 3):
        if 0 <= _rr < 8:
            _w_storm |= chess.BB_RANKS[_rr]
    _b_storm = 0
    for _rr in (_r + 1, _r, _r - 1, _r - 2, _r - 3):
        if 0 <= _rr < 8:
            _b_storm |= chess.BB_RANKS[_rr]
    STORM_MASKS[1][_sq] = _files & _w_storm
    STORM_MASKS[0][_sq] = _files & _b_storm

    if _r <= 1:
        WEDGE_MASKS[1][_sq] = _files & (chess.BB_RANK_2 | chess.BB_RANK_3)
    if _r >= 6:
        WEDGE_MASKS[0][_sq] = _files & (chess.BB_RANK_6 | chess.BB_RANK_7)

    KING_ZONE[_sq] = chess.BB_KING_ATTACKS[_sq] | (1 << _sq)
    for _sq2 in range(64):
        CHEBY_DIST[_sq][_sq2] = max(abs(_f - (_sq2 & 7)), abs(_r - (_sq2 >> 3)))

# ---------------------------------------------------------------------------
# Feature Layout (51 Scalars + 192 Symmetric 4x8 PSTs = 243 MG + 243 EG = 486)
# ---------------------------------------------------------------------------
#   0..4   : Material P, N, B, R, Q
#   5      : Bishop pair
#   6..11  : Passed pawn ranks 1..6
#   12     : Passed pawn unblocked
#   13     : Isolated pawn
#   14     : Doubled pawn
#   15     : Connected pawn
#   16     : Knight mobility (mob - 4)
#   17     : Knight outpost
#   18     : Bishop mobility (mob - 6)
#   19     : Bad bishop (pawns on same color complex)
#   20     : Rook open file
#   21     : Rook semi-open file
#   22     : Rook 7th rank
#   23     : Rook mobility (mob - 7)
#   24     : Queen mobility (mob - 14)
#   25     : Pawn threats on enemy N/B/R/Q
#   26     : King pawn shield
#   27     : King open file
#   28     : King semi-open file
#   29     : King adjacent open file
#   30     : King pawn storm
#   31     : King zone attack linear (att_units diff)
#   32     : King zone attack quadratic ((att_cnt>=2 or q_att) * units^2 / 16)
#   33     : Tempo
#   34     : Minor-on-major threats
#   35     : Rook battery
#   36     : King tropism (R + 2*Q within Chebyshev dist <= 3)
#   37     : Passer king support (rank >= 4: enemy_k_dist - own_k_dist)
#   38     : Loose/undefended non-pawn threats
#   39     : Trapped pieces (N/B/R safe mob <= 1)
#   40     : Pawn phalanx
#   41     : Blocked unmoved central pawns (d2/e2, d7/e7)
#   42     : Safe central space (c..f ranks 2..4 vs 5..7)
#   43     : Knight pawn-count scaling ((total_pawns - 10) * (wn - bn))
#   44     : King-zone pawn wedge
#   45     : Blockaded passed pawn (rank >= 3)
#   46     : Tarrasch own rook behind rank >= 3 passer
#   47     : Tarrasch enemy rook behind rank >= 3 passer (positive = own side penalized? No: +1 when enemy rook behind own passer -> negative weight)
#   48     : Draft 8 EG passer enemy-king proximity ((rank / 6.0) * cheby_dist(sq, enemy_k))
#   49     : Draft 8 EG passer own-king proximity ((rank / 6.0) * cheby_dist(sq, own_k))
#   50     : Draft 8 Chess960 king-zone attack pressure into BB_KING_ATTACKS[ksq]
#   51..242: Symmetric 4x8 PSTs (row 0 = rank 8, row 7 = rank 1) for P, N, B, R, Q, K
N_SCALARS = 51
N_PST = 6 * 32
N_FEATS = N_SCALARS + N_PST  # 243 MG + 243 EG = 486 weights
TOTAL_WEIGHTS = 2 * N_FEATS

SCALAR_NAMES = [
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
    "tarrasch_own", "tarrasch_opp", "passer_enemy_k_prox", "passer_own_k_prox", "king_att_zone",
]


def _sym_pst_idx(pt: int, color: bool, sq: int) -> int:
    r = (7 - (sq >> 3)) if color == chess.WHITE else (sq >> 3)
    f = sq & 7
    f_sym = f if f < 4 else (7 - f)
    return N_SCALARS + (pt - 1) * 32 + r * 4 + f_sym


# ---------------------------------------------------------------------------
# Dataset Loaders (.tsv + optional .plain)
# ---------------------------------------------------------------------------
def load_tsv_dataset(tsv_path: Path) -> list[tuple[str, float, float]]:
    records: list[tuple[str, float, float]] = []
    if not tsv_path.is_file():
        return records
    with tsv_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            try:
                cp = float(parts[1])
                wdl = float(parts[2])
            except ValueError:
                continue
            if abs(cp) > 2500.0:
                continue
            records.append((parts[0].strip(), cp, wdl))
    return records


def _parse_plain_wdl(raw: str) -> float | None:
    try:
        val = float(raw)
    except ValueError:
        return None
    if val < -0.5:
        return 0.0
    if abs(val) < 1e-6:
        return 0.5
    if abs(val - 1.0) < 1e-6:
        return 1.0
    if 0.0 <= val <= 1.0:
        return val
    return None


def load_plain_dataset(plain_path: Path, max_records: int = 300_000) -> list[tuple[str, float, float]]:
    records: list[tuple[str, float, float]] = []
    if not plain_path.is_file():
        return records

    fen: str | None = None
    move_uci: str | None = None
    score_stm: float | None = None
    ply_val: int | None = None
    result_stm: float | None = None

    def flush_entry() -> None:
        if fen is None or score_stm is None or result_stm is None:
            return
        if ply_val is not None and ply_val < 8:
            return
        if abs(score_stm) > 2500.0:
            return
        try:
            board = chess.Board(fen)
        except ValueError:
            return
        if ply_val is None and board.ply() < 8:
            return
        if board.is_check():
            return
        if move_uci:
            try:
                mv = chess.Move.from_uci(move_uci)
                if board.is_capture(mv) or mv.promotion is not None:
                    return
            except ValueError:
                return
        if board.turn == chess.WHITE:
            w_cp, w_wdl = score_stm, result_stm
        else:
            w_cp, w_wdl = -score_stm, 1.0 - result_stm
        records.append((fen, float(w_cp), float(w_wdl)))

    with plain_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line == "e":
                flush_entry()
                fen = move_uci = None
                score_stm = ply_val = result_stm = None
                if len(records) >= max_records:
                    break
            elif line.startswith("fen "):
                fen = line[4:].strip()
            elif line.startswith("move "):
                move_uci = line[5:].strip()
            elif line.startswith("score "):
                try:
                    score_stm = float(line[6:].strip())
                except ValueError:
                    score_stm = None
            elif line.startswith("ply "):
                try:
                    ply_val = int(line[4:].strip())
                except ValueError:
                    ply_val = None
            elif line.startswith("result "):
                result_stm = _parse_plain_wdl(line[7:].strip())

        if len(records) < max_records and fen is not None:
            flush_entry()

    return records


# ---------------------------------------------------------------------------
# Feature Extraction (Exact Match to Sagax Draft 7 + Draft 8 Terms)
# ---------------------------------------------------------------------------
def extract_features_row(fen: str) -> np.ndarray | None:
    try:
        board = chess.Board(fen)
    except ValueError:
        return None

    occ = board.occupied
    w_occ = board.occupied_co[chess.WHITE]
    b_occ = board.occupied_co[chess.BLACK]
    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    kings = board.kings

    wk_bb = kings & w_occ
    bk_bb = kings & b_occ
    if not wk_bb or not bk_bb:
        return None
    wk_sq = (wk_bb & -wk_bb).bit_length() - 1
    bk_sq = (bk_bb & -bk_bb).bit_length() - 1
    w_kzone = KING_ZONE[wk_sq]
    b_kzone = KING_ZONE[bk_sq]
    w_kring = chess.BB_KING_ATTACKS[wk_sq]
    b_kring = chess.BB_KING_ATTACKS[bk_sq]

    w_pawns = pawns & w_occ
    b_pawns = pawns & b_occ
    wr_all = rooks & w_occ
    br_all = rooks & b_occ
    w_majors = wr_all | (queens & w_occ)
    b_majors = br_all | (queens & b_occ)

    vec = np.zeros(N_FEATS, dtype=np.float32)
    phase = 0

    # --- Pawns & Pawn Threats ---
    w_pawn_att = (((w_pawns << 7) & ~chess.BB_FILE_H) | ((w_pawns << 9) & ~chess.BB_FILE_A)) & chess.BB_ALL
    b_pawn_att = ((b_pawns >> 7) & ~chess.BB_FILE_A) | ((b_pawns >> 9) & ~chess.BB_FILE_H)
    w_all_att = w_pawn_att
    b_all_att = b_pawn_att
    w_safe_mob = ~(w_occ | b_pawn_att)
    b_safe_mob = ~(b_occ | w_pawn_att)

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
            if r >= 3:
                behind = BEHIND_FILE_MASKS[1][sq]
                if behind & wr_all:
                    vec[46] += 1.0
                if behind & br_all:
                    vec[47] += 1.0
            rw = r / 6.0
            vec[48] += rw * CHEBY_DIST[sq][bk_sq]
            vec[49] += rw * CHEBY_DIST[sq][wk_sq]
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
            if r >= 3:
                behind = BEHIND_FILE_MASKS[0][sq]
                if behind & br_all:
                    vec[46] -= 1.0
                if behind & wr_all:
                    vec[47] -= 1.0
            rw = r / 6.0
            vec[48] -= rw * CHEBY_DIST[sq][wk_sq]
            vec[49] -= rw * CHEBY_DIST[sq][bk_sq]
        if not (ADJ_FILE_MASKS[f] & b_pawns):
            vec[13] -= 1.0
        if (FILE_MASKS[f] & b_pawns) ^ lsb:
            vec[14] -= 1.0
        if chess.BB_PAWN_ATTACKS[chess.WHITE][sq] & b_pawns:
            vec[15] -= 1.0

    w_att_units = w_att_cnt = w_ring_press = 0
    w_q_att = False
    b_att_units = b_att_cnt = b_ring_press = 0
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
        mob = (att & w_safe_mob).bit_count()
        vec[16] += mob - 4
        if mob <= 1:
            vec[39] += 1.0
        vec[34] += (att & b_majors).bit_count()
        if (sq >> 3) >= 3 and not (OUTPOST_MASKS[1][sq] & b_pawns) and (chess.BB_PAWN_ATTACKS[chess.BLACK][sq] & w_pawns):
            vec[17] += 1.0
        if att & b_kzone:
            w_att_units += 2
            w_att_cnt += 1
        if att & b_kring:
            w_ring_press += 2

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
        mob = (att & b_safe_mob).bit_count()
        vec[16] -= mob - 4
        if mob <= 1:
            vec[39] -= 1.0
        vec[34] -= (att & w_majors).bit_count()
        if (sq >> 3) <= 4 and not (OUTPOST_MASKS[0][sq] & w_pawns) and (chess.BB_PAWN_ATTACKS[chess.WHITE][sq] & b_pawns):
            vec[17] -= 1.0
        if att & w_kzone:
            b_att_units += 2
            b_att_cnt += 1
        if att & w_kring:
            b_ring_press += 2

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
        mob = (att & w_safe_mob).bit_count()
        vec[18] += mob - 6
        if mob <= 1:
            vec[39] += 1.0
        vec[34] += (att & b_majors).bit_count()
        sq_mask = chess.BB_LIGHT_SQUARES if (lsb & chess.BB_LIGHT_SQUARES) else chess.BB_DARK_SQUARES
        vec[19] += (w_pawns & sq_mask).bit_count()
        if att & b_kzone:
            w_att_units += 2
            w_att_cnt += 1
        if att & b_kring:
            w_ring_press += 2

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
        mob = (att & b_safe_mob).bit_count()
        vec[18] -= mob - 6
        if mob <= 1:
            vec[39] -= 1.0
        vec[34] -= (att & w_majors).bit_count()
        sq_mask = chess.BB_LIGHT_SQUARES if (lsb & chess.BB_LIGHT_SQUARES) else chess.BB_DARK_SQUARES
        vec[19] -= (b_pawns & sq_mask).bit_count()
        if att & w_kzone:
            b_att_units += 2
            b_att_cnt += 1
        if att & w_kring:
            b_ring_press += 2

    # --- Rooks ---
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
        mob = (att & w_safe_mob).bit_count()
        vec[23] += mob - 7
        if mob <= 1:
            vec[39] += 1.0
        if att & wr_all:
            vec[35] += 0.5
        if att & b_kzone:
            w_att_units += 3
            w_att_cnt += 1
        if att & b_kring:
            w_ring_press += 3
        if CHEBY_DIST[sq][bk_sq] <= 3:
            vec[36] += (4 - CHEBY_DIST[sq][bk_sq])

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
        mob = (att & b_safe_mob).bit_count()
        vec[23] -= mob - 7
        if mob <= 1:
            vec[39] -= 1.0
        if att & br_all:
            vec[35] -= 0.5
        if att & w_kzone:
            b_att_units += 3
            b_att_cnt += 1
        if att & w_kring:
            b_ring_press += 3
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
        vec[24] += (att & w_safe_mob).bit_count() - 14
        if att & b_kzone:
            w_att_units += 5
            w_att_cnt += 1
            w_q_att = True
        if att & b_kring:
            w_ring_press += 5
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
        vec[24] -= (att & b_safe_mob).bit_count() - 14
        if att & w_kzone:
            b_att_units += 5
            b_att_cnt += 1
            b_q_att = True
        if att & w_kring:
            b_ring_press += 5
        if CHEBY_DIST[sq][wk_sq] <= 3:
            vec[36] -= 2 * (4 - CHEBY_DIST[sq][wk_sq])

    vec[38] = (
        ((b_occ ^ b_pawns ^ bk_bb) & w_all_att & ~b_pawn_att).bit_count()
        - ((w_occ ^ w_pawns ^ wk_bb) & b_all_att & ~w_pawn_att).bit_count()
    )

    # --- King PST + Dynamic Chess960 King Safety ---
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
    vec[50] += (w_ring_press * w_ring_press - b_ring_press * b_ring_press) / 16.0
    vec[33] = 1.0 if board.turn == chess.WHITE else -1.0

    if phase > 24:
        phase = 24
    mg_scale = phase / 24.0
    eg_scale = (24.0 - phase) / 24.0

    row = np.empty(TOTAL_WEIGHTS, dtype=np.float32)
    row[:N_FEATS] = vec * mg_scale
    row[N_FEATS:] = vec * eg_scale
    # Draft 8 EG-only king proximity should only contribute in EG (zero out MG slot cleanly)
    row[48] = 0.0
    row[49] = 0.0
    return row


def _extract_chunk(chunk: list[tuple[str, float, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, cps, wdls = [], [], []
    for fen, cp, wdl in chunk:
        row = extract_features_row(fen)
        if row is not None:
            xs.append(row)
            cps.append(cp)
            wdls.append(wdl)
    if not xs:
        return (
            np.zeros((0, TOTAL_WEIGHTS), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    return (
        np.vstack(xs),
        np.array(cps, dtype=np.float32),
        np.array(wdls, dtype=np.float32),
    )


def extract_all_parallel(records: list[tuple[str, float, float]], workers: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if workers <= 1 or len(records) < 2000:
        return _extract_chunk(records)
    chunk_sz = max(1, (len(records) + workers - 1) // workers)
    chunks = [records[i:i + chunk_sz] for i in range(0, len(records), chunk_sz)]
    try:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers) as pool:
            parts = pool.map(_extract_chunk, chunks)
    except (ValueError, RuntimeError, AttributeError):
        return _extract_chunk(records)
    X = np.concatenate([p[0] for p in parts], axis=0)
    cps = np.concatenate([p[1] for p in parts], axis=0)
    wdls = np.concatenate([p[2] for p in parts], axis=0)
    return X, cps, wdls


# ---------------------------------------------------------------------------
# Weight Initialization, Zero-Mean PST Projection & sagax/bot.py Export
# ---------------------------------------------------------------------------
def build_initial_weights() -> torch.Tensor:
    w = torch.zeros(TOTAL_WEIGHTS, dtype=torch.float32)
    base_vals = [100.0, 320.0, 330.0, 500.0, 950.0]
    for i, val in enumerate(base_vals):
        w[i] = val
        w[N_FEATS + i] = val
    w[5] = 45.0
    w[N_FEATS + 5] = 65.0
    for r in range(6):
        w[6 + r] = [5.0, 10.0, 18.0, 36.0, 70.0, 125.0][r]
        w[N_FEATS + 6 + r] = [10.0, 22.0, 40.0, 72.0, 130.0, 210.0][r]
    w[33] = 20.0
    w[N_FEATS + 33] = 10.0
    return w


def mask_unused_slots(w: torch.Tensor) -> None:
    """Zero out unused Rank 1 & Rank 8 Pawn PST slots and MG slots for EG-only proximity."""
    with torch.no_grad():
        for phase_off in (0, N_FEATS):
            p_base = phase_off + N_SCALARS
            w[p_base:p_base + 4] = 0.0
            w[p_base + 28:p_base + 32] = 0.0
        w[48] = 0.0
        w[49] = 0.0


def project_psts_and_mask(w: torch.Tensor) -> None:
    """
    Separate base material weights cleanly from zero-mean PSTs (leaves X @ w unchanged):
      - Mask Rank 1 & Rank 8 Pawn PST slots to 0.
      - Subtract active-square mean from each PST and absorb into MG_VAL / EG_VAL (P..Q).
      - Center King PST to zero mean.
    """
    mask_unused_slots(w)
    with torch.no_grad():
        for phase_off in (0, N_FEATS):
            p_base = phase_off + N_SCALARS
            p_active = w[p_base + 4:p_base + 28]
            p_mean = p_active.mean()
            p_active -= p_mean
            w[phase_off + 0] += p_mean

            for pt_idx in range(1, 5):
                s = phase_off + N_SCALARS + pt_idx * 32
                block = w[s:s + 32]
                m = block.mean()
                block -= m
                w[phase_off + pt_idx] += m

            ks = phase_off + N_SCALARS + 5 * 32
            k_block = w[ks:ks + 32]
            k_block -= k_block.mean()


def format_bot_constants(w_int: list[int]) -> str:
    def expand_pst(offset: int, p_idx: int) -> list[int]:
        tbl: list[int] = []
        base = offset + N_SCALARS + p_idx * 32
        for r in range(8):
            tbl.extend(w_int[base + r * 4 + (f if f < 4 else 7 - f)] for f in range(8))
        return tbl

    def fmt_pst_tuple(name: str, arr: list[int]) -> list[str]:
        out = [f"{name} = ("]
        for r in range(8):
            out.append("    " + ", ".join(f"{v:4d}" for v in arr[r * 8:(r + 1) * 8]) + ",")
        out.append(")")
        return out

    lines: list[str] = [
        "# Sagax Draft 8 Texel-Tuned Weights (exact sagax/bot.py layout & centipawn scale)",
        f"MG_VAL = (0, {', '.join(str(w_int[i]) for i in range(5))}, 0)",
        f"EG_VAL = (0, {', '.join(str(w_int[N_FEATS + i]) for i in range(5))}, 0)",
        f"BISHOP_PAIR_MG = {w_int[5]}",
        f"BISHOP_PAIR_EG = {w_int[N_FEATS + 5]}",
        f"PASSED_MG = (0, {', '.join(str(w_int[6 + i]) for i in range(6))}, 0)",
        f"PASSED_EG = (0, {', '.join(str(w_int[N_FEATS + 6 + i]) for i in range(6))}, 0)",
    ]

    p_specs = (
        ("_MG_PAWN", 0, 0), ("_EG_PAWN", N_FEATS, 0),
        ("_MG_KNIGHT", 0, 1), ("_EG_KNIGHT", N_FEATS, 1),
        ("_MG_BISHOP", 0, 2), ("_EG_BISHOP", N_FEATS, 2),
        ("_MG_ROOK", 0, 3), ("_EG_ROOK", N_FEATS, 3),
        ("_MG_QUEEN", 0, 4), ("_EG_QUEEN", N_FEATS, 4),
        ("_MG_KING", 0, 5), ("_EG_KING", N_FEATS, 5),
    )
    for var_name, off, pid in p_specs:
        lines.extend(fmt_pst_tuple(var_name, expand_pst(off, pid)))

    lines.append("# Tapered Scalar Weights (MG, EG) aligned with SCALAR_NAMES[6..50]:")
    lines.append("D8_SCALARS = {")
    for idx in range(6, N_SCALARS):
        lines.append(f'    "{SCALAR_NAMES[idx]}": ({w_int[idx]}, {w_int[N_FEATS + idx]}),')
    lines.append("}")
    return "\n".join(lines)


def train_and_export(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    tsv_path = Path(args.tsv)
    plain_path = Path(args.plain)

    records = load_tsv_dataset(tsv_path)
    print(f"Loaded {len(records):,} positions from {tsv_path}")

    plain_recs = load_plain_dataset(plain_path, max_records=args.max_plain)
    if plain_recs:
        print(f"Loaded {len(plain_recs):,} quiet positions from {plain_path}")
        records.extend(plain_recs)

    if not records:
        raise RuntimeError(f"No training positions found in {tsv_path} or {plain_path}")

    rng = random.Random(args.seed)
    rng.shuffle(records)
    if len(records) > args.max_total:
        records = records[:args.max_total]
    print(f"Total training pool: {len(records):,} positions")

    t_ext = time.perf_counter()
    X_np, cp_np, wdl_np = extract_all_parallel(records, args.workers)
    print(f"Extracted {len(X_np):,} x {TOTAL_WEIGHTS} feature matrix in {time.perf_counter() - t_ext:.1f}s")

    n = len(X_np)
    perm = np.random.default_rng(args.seed).permutation(n)
    split = int(0.9 * n)
    tr_idx, va_idx = perm[:split], perm[split:]

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(f"Training on device={device} (Train={len(tr_idx):,}, Val={len(va_idx):,})...")

    scale = math.log(10.0) / 400.0

    X_tr = torch.from_numpy(X_np[tr_idx]).to(device)
    cp_tr = torch.from_numpy(cp_np[tr_idx]).to(device)
    wdl_tr = torch.from_numpy(wdl_np[tr_idx]).to(device)
    target_tr = 0.75 * torch.sigmoid(cp_tr * scale) + 0.25 * wdl_tr

    X_va = torch.from_numpy(X_np[va_idx]).to(device)
    cp_va = torch.from_numpy(cp_np[va_idx]).to(device)
    wdl_va = torch.from_numpy(wdl_np[va_idx]).to(device)
    target_va = 0.75 * torch.sigmoid(cp_va * scale) + 0.25 * wdl_va

    weights = build_initial_weights().to(device)
    project_psts_and_mask(weights)
    weights.requires_grad_(True)

    # AdamW with weight_decay=0.0 keeps base piece values anchored to 100-cp Pawn scale
    optimizer = torch.optim.AdamW([weights], lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.02
    )

    batch_size = min(args.batch, len(X_tr))
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(X_tr), device=device)
        for start in range(0, len(X_tr), batch_size):
            b_idx = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred_cp = X_tr[b_idx] @ weights
            pred_prob = torch.sigmoid(pred_cp * scale)
            loss = F.mse_loss(pred_prob, target_tr[b_idx])
            loss.backward()
            optimizer.step()
            mask_unused_slots(weights)
        scheduler.step()

        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            project_psts_and_mask(weights)
            with torch.no_grad():
                va_pred = torch.sigmoid((X_va @ weights) * scale)
                va_loss = float(F.mse_loss(va_pred, target_va))
                p_mg, n_mg, b_mg, r_mg, q_mg = [float(weights[i]) for i in range(5)]
                p_eg, n_eg, b_eg, r_eg, q_eg = [float(weights[N_FEATS + i]) for i in range(5)]
            print(
                f"  Epoch {epoch:3d}/{args.epochs} | Val MSE = {va_loss:.6f} | "
                f"P={p_mg:.0f}/{p_eg:.0f} N={n_mg:.0f}/{n_eg:.0f} B={b_mg:.0f}/{b_eg:.0f} "
                f"R={r_mg:.0f}/{r_eg:.0f} Q={q_mg:.0f}/{q_eg:.0f} | {time.perf_counter() - t0:.1f}s"
            )

    project_psts_and_mask(weights)

    w_int = [int(round(float(v))) for v in weights.detach().cpu().tolist()]
    block = format_bot_constants(w_int)
    block_bytes = len(block.encode("utf-8"))

    print("\n=== PASTE INTO SAGAX BOT.PY ===")
    print(block)
    print("=== END PASTE BLOCK ===")
    print(f"\nConstant block byte size: {block_bytes:,} bytes ({block_bytes / 1024:.2f} KB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Kaggle GPU Texel Tuner for Sagax Draft 8.")
    ap.add_argument("--tsv", type=str, default="/kaggle/working/chess960_40k.tsv")
    ap.add_argument("--plain", type=str, default="/tmp/dfrc_unpacked.plain")
    ap.add_argument("--max-plain", type=int, default=300_000)
    ap.add_argument("--max-total", type=int, default=1_000_000)
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--batch", type=int, default=32_768)
    ap.add_argument("--lr", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 4))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true", help="Force CPU execution")
    args, _ = ap.parse_known_args()
    train_and_export(args)


if __name__ == "__main__":
    main()
