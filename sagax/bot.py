"""
Sagax (Draft 7) - Chess960 Engine for Chessbot League 2026 (Quant Club, IIT Bombay)

Single-file Python 3.11 engine built strictly on python-chess rules
(legal_moves, push, pop, outcome, is_repetition, is_fifty_moves).

Architecture overview:
  1. TimeManager: perf_counter deadlines scaled for worker move_stack replay
     overhead, with PV-instability extension and safe fail-low fallback.
  2. Iterative Deepening + Aspiration Windows (depth >= 4, fail-low midpoint
     shrink, fail-high root move promotion).
  3. Principal Variation Search (PVS / NegaScout) with Alpha-Beta pruning.
  4. Persistent Transposition Table (262,144 slots, mate-distance normalized,
     depth-protected at QS) + Static Eval Cache (65,536 slots).
  5. Fast Move Ordering: integer move-key matching + bitboard capture/pawn checks,
     tuple-key sort without Python lambda overhead, TT Move -> Winning/Equal
     Captures (fast-SEE + MVV-LVA) -> Q/N Promotions -> 2 Killer Moves ->
     Countermove -> History (+ Malus) -> Losing Captures.
  6. Selective Search: Check & Pawn-to-7th Extensions, IIR, TT-bound refined
     eval bounds for RFP/Razoring/NMP, Null Move Pruning (non-pawn zugzwang guard),
     Futility, LMP, LMR, and guarded insufficient-material / 50-move checks.
  7. Quiescence Search: TT Probe/Store (qs_ply <= 2), Stand-pat, Pseudo-legal
     delta/SEE filtering before legality checks, plus to_mask-filtered
     1st-ply safe quiet checks.
  8. Fast Bitboard Tapered Chess960 Evaluation: Texel-tuned Material+PST tables,
     local-bound bitboard lookups, Bishop Pair, Bitboard Pawn Structure,
     Tarrasch Rook-Behind-Passer, Unblocked 7th-Rank Passer, Passer-King Proximity,
     Opposite-Colored Bishop Draw Scaling, Safe Mobility, Threats, Outposts,
     Rook Open/7th/Battery, Dynamic King Safety, and Mop-Up.
"""

import math
import time

import chess

# ---------------------------------------------------------------------------
# Constants & Search Configuration
# ---------------------------------------------------------------------------
INF = 1_000_000
MATE_SCORE = 100_000
MATE_THRESHOLD = 90_000
MAX_PLY = 96

# Transposition table: 2^18 = 262,144 entries (bounded well below 256 MB RAM).
TT_BITS = 18
TT_SIZE = 1 << TT_BITS
TT_MASK = TT_SIZE - 1
TT_EXACT = 1
TT_LOWER = 2
TT_UPPER = 3

# Static evaluation cache: 2^16 = 65,536 entries.
EVAL_SIZE = 1 << 16
EVAL_MASK = EVAL_SIZE - 1

# Base piece values for SEE & MVV-LVA (centipawns).
SEE_VALUES = (0, 100, 380, 395, 575, 1180, 20_000)

# Texel-tuned tapered material values (MG, EG) — Draft 6 Chess960 22.9k fit
MG_VAL = (0, 85, 409, 460, 600, 1201, 0)
EG_VAL = (0, 69, 352, 333, 581, 1083, 0)
MAX_PHASE = 24

BISHOP_PAIR_MG = 44
BISHOP_PAIR_EG = 76

# ---------------------------------------------------------------------------
# Texel-Tuned Piece-Square Tables (White perspective: row 0 = rank 8, row 7 = rank 1)
# Symmetrized across files for Chess960 neutrality.
# ---------------------------------------------------------------------------
_MG_PAWN = (
    0,   0,   0,   0,   0,   0,   0,   0,
    40,  95, 107,  97,  97, 107,  95,  40,
    -18, 20,  43,  58,  58,  43,  20, -18,
    1,   11,  29,  45,  45,  29,  11,   1,
    -25, -2,  12,  28,  28,  12,  -2, -25,
    -34, -7,  -9,   2,   2,  -9,  -7, -34,
    -29,  6,   6,   1,   1,   6,   6, -29,
    0,   0,   0,   0,   0,   0,   0,   0,
)
_EG_PAWN = (
    0,   0,   0,   0,   0,   0,   0,   0,
    212, 207, 186, 169, 169, 186, 207, 212,
    87,  100,  84,  73,  73,  84, 100,  87,
    24,   16,  10,  16,  16,  10,  16,  24,
    18,    7,  10,  -5,  -5,  10,   7,  18,
    3,    -2,  16,   6,   6,  16,  -2,   3,
    26,   16,  18,  30,  30,  18,  16,  26,
    0,   0,   0,   0,   0,   0,   0,   0,
)
_MG_KNIGHT = (
    -147, -60, -73,   0,   0, -73, -60, -147,
    -52,  -16,  69,  34,  34,  69, -16,  -52,
    -5,    74,  85,  77,  77,  85,  74,   -5,
    10,    28,  47,  51,  51,  47,  28,   10,
    -1,    22,  18,  32,  32,  18,  22,   -1,
    -39,   -1,   6,  23,  23,   6,  -1,  -39,
    -29,  -24,  -7,   3,   3,  -7, -24,  -29,
    -56,  -27, -27, -22, -22, -27, -27,  -56,
)
_EG_KNIGHT = (
    -92, -61, -27, -37, -37, -27, -61, -92,
    -46, -20, -31, -12, -12, -31, -20, -46,
    -42, -24,  -6,  -2,  -2,  -6, -24, -42,
    -21,  10,  18,  25,  25,  18,  10, -21,
    -18,   0,  18,  27,  27,  18,   0, -18,
    -26,  -3,   6,  22,  22,   6,  -3, -26,
    -51, -19,  -5,  -6,  -6,  -5, -19, -51,
    -56, -62, -22, -25, -25, -22, -62, -56,
)
_MG_BISHOP = (
    -21,   2, -69, -36, -36, -69,   2, -21,
    -34,  23,  22,  12,  12,  22,  23, -34,
    -7,   42,  54,  45,  45,  54,  42,  -7,
    -10,   3,  28,  50,  50,  28,   3, -10,
    2,     3,  17,  27,  27,  17,   3,   2,
    12,   11,  16,  17,  17,  16,  11,  12,
    6,    18,  15,  10,  10,  15,  18,   6,
    -14, -10,   2,   2,   2,   2, -10, -14,
)
_EG_BISHOP = (
    -22, -24, -10, -10, -10, -10, -24, -22,
    -17,  -9,  -7,  -7,  -7,  -7,  -9, -17,
    1,    -8,   5,  -1,  -1,   5,  -8,   1,
    -5,    6,  11,  10,  10,  11,   6,  -5,
    -6,    0,  19,  16,  16,  19,   0,  -6,
    -14,  -2,   7,  10,  10,   7,  -2, -14,
    -26, -13, -15,   0,   0, -15, -13, -26,
    -28,  -4, -22,  -8,  -8, -22,  -4, -28,
)
_MG_ROOK = (
    44,  42,  23,  65,  65,  23,  42,  44,
    34,  36,  74,  82,  82,  74,  36,  34,
    9,   45,  41,  33,  33,  41,  45,   9,
    -28, -10, 26,  24,  24,  26, -10, -28,
    -36, -11, -8,   6,   6,  -8, -11, -36,
    -27, -14, -3,  -2,  -2,  -3, -14, -27,
    -64, -13, -18, -2,  -2, -18, -13, -64,
    -46, -16,  2,   6,   6,   2, -16, -46,
)
_EG_ROOK = (
    8,   9,  15,  13,  13,  15,   9,   8,
    -2, 17,  17,   6,   6,  17,  17,  -2,
    4,  -2,  -1,   8,   8,  -1,  -2,   4,
    5,   2,  14,   2,   2,  14,   2,   5,
    -7,  0,   3,   1,   1,   3,   0,  -7,
    -10, -10, -12, -4, -4, -12, -10, -10,
    -12, -12, -14, -5, -5, -14, -12, -12,
    -10,  2, -12, -4,  -4, -12,   2, -10,
)
_MG_QUEEN = (
    5,   22,  41,  39,  39,  41,  22,   5,
    10,  -6,  25, -12, -12,  25,  -6,  10,
    18,  19,  34,  19,  19,  34,  19,  18,
    -17, -13, -7, -11, -11,  -7, -13, -17,
    -6,  -11, -6, -13, -13,  -6, -11,  -6,
    -9,   12, -13, -6,  -6, -13,  12,  -9,
    -10,  -2,   9, 10,  10,   9,  -2, -10,
    -18, -18,  -9, -3,  -3,  -9, -18, -18,
)
_EG_QUEEN = (
    -1,  14,  20,  30,  30,  20,  14,  -1,
    -11, 25,  30,  54,  54,  30,  25, -11,
    -9,  13,  28,  54,  54,  28,  13,  -9,
    18,  46,  38,  60,  60,  38,  46,  18,
    2,   38,  30,  44,  44,  30,  38,   2,
    -10, -10, 18,  13,  13,  18, -10, -10,
    -30, -34, -30, -24, -24, -30, -34, -30,
    -44, -32, -32, -35, -35, -32, -32, -44,
)
_MG_KING = (
    -82, -55, -54, -68, -68, -54, -55, -82,
    -54, -41, -42, -56, -56, -42, -41, -54,
    -26, -14, -27, -42, -42, -27, -14, -26,
    -29, -29, -35, -49, -49, -35, -29, -29,
    -46, -24, -44, -56, -56, -44, -24, -46,
    -22, -21, -33, -58, -58, -33, -21, -22,
    18,   24, -14, -53, -53, -14,  24,  18,
    7,    37,  -4, -26, -26,  -4,  37,   7,
)
_EG_KING = (
    -83, -42, -20, -16, -16, -20, -42, -83,
    -16,  18,  18,  19,  19,  18,  18, -16,
    10,   21,  39,  31,  31,  39,  21,  10,
    -10,  18,  28,  32,  32,  28,  18, -10,
    -24,  -6,  25,  31,  31,  25,  -6, -24,
    -20,  -3,   4,  23,  23,   4,  -3, -20,
    -20,  -3,   6,   4,   4,   6,  -3, -20,
    -47, -29, -22, -12, -12, -22, -29, -47,
)


def _orient_mat(sym: tuple[int, ...], mat: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    black = tuple(mat + x for x in sym)
    white = tuple(mat + sym[sq ^ 56] for sq in range(64))
    return (black, white)


PST_MAT_MG = (
    ((), ()),
    _orient_mat(_MG_PAWN, MG_VAL[1]),
    _orient_mat(_MG_KNIGHT, MG_VAL[2]),
    _orient_mat(_MG_BISHOP, MG_VAL[3]),
    _orient_mat(_MG_ROOK, MG_VAL[4]),
    _orient_mat(_MG_QUEEN, MG_VAL[5]),
    _orient_mat(_MG_KING, 0),
)
PST_MAT_EG = (
    ((), ()),
    _orient_mat(_EG_PAWN, EG_VAL[1]),
    _orient_mat(_EG_KNIGHT, EG_VAL[2]),
    _orient_mat(_EG_BISHOP, EG_VAL[3]),
    _orient_mat(_EG_ROOK, EG_VAL[4]),
    _orient_mat(_EG_QUEEN, EG_VAL[5]),
    _orient_mat(_EG_KING, 0),
)

# ---------------------------------------------------------------------------
# Precomputed Bitboard Masks & Search Tables (Built Once at Import)
# ---------------------------------------------------------------------------
FILE_MASKS = tuple(chess.BB_FILES[f] for f in range(8))
ADJ_FILE_MASKS = tuple(
    (chess.BB_FILES[f - 1] if f > 0 else 0) | (chess.BB_FILES[f + 1] if f < 7 else 0)
    for f in range(8)
)

PASSED_MASKS = [[0] * 64, [0] * 64]
OUTPOST_MASKS = [[0] * 64, [0] * 64]
SHIELD_MASKS = [[0] * 64, [0] * 64]
STORM_MASKS = [[0] * 64, [0] * 64]
WEDGE_MASKS = [[0] * 64, [0] * 64]
BEHIND_FILE_MASKS = [[0] * 64, [0] * 64]
_CENTER_FILES = chess.BB_FILE_C | chess.BB_FILE_D | chess.BB_FILE_E | chess.BB_FILE_F
_W_SPACE_MASK = (chess.BB_RANK_2 | chess.BB_RANK_3 | chess.BB_RANK_4) & _CENTER_FILES
_B_SPACE_MASK = (chess.BB_RANK_5 | chess.BB_RANK_6 | chess.BB_RANK_7) & _CENTER_FILES
KING_ZONE = [0] * 64
CENTER_DIST = [0] * 64
SQ_DIST = [[0] * 64 for _ in range(64)]
CHEBY_DIST = [[0] * 64 for _ in range(64)]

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
    CENTER_DIST[_sq] = max(3 - _f, _f - 4) + max(3 - _r, _r - 4)
    for _sq2 in range(64):
        _df2 = abs(_f - (_sq2 & 7))
        _dr2 = abs(_r - (_sq2 >> 3))
        SQ_DIST[_sq][_sq2] = _df2 + _dr2
        CHEBY_DIST[_sq][_sq2] = max(_df2, _dr2)

LMR_TABLE = [[0] * 64 for _ in range(64)]
for _d in range(1, 64):
    for _m in range(1, 64):
        LMR_TABLE[_d][_m] = max(0, int(0.45 + math.log(_d) * math.log(_m) / 2.25))

PASSED_MG = (0, 12, 3, 9, 36, 66, 121, 0)
PASSED_EG = (0, 14, 35, 69, 79, 105, 157, 0)

# ---------------------------------------------------------------------------
# Persistent Transposition Table & Eval Cache (Per Game Process)
# ---------------------------------------------------------------------------
_tt_key = [0] * TT_SIZE
_tt_score = [0] * TT_SIZE
_tt_depth = [-1] * TT_SIZE
_tt_flag = [0] * TT_SIZE
_tt_move = [None] * TT_SIZE
_tt_age = [0] * TT_SIZE
_tt_generation = 0

_eval_key = [0] * EVAL_SIZE
_eval_val = [0] * EVAL_SIZE

# Local aliases for python-chess bitboard tables (avoids module attr lookup in hot loops)
_BB_FILES = chess.BB_FILES
_BB_PAWN_ATT = chess.BB_PAWN_ATTACKS
_BB_KNIGHT_ATT = chess.BB_KNIGHT_ATTACKS
_BB_DIAG_ATT = chess.BB_DIAG_ATTACKS
_BB_DIAG_MASK = chess.BB_DIAG_MASKS
_BB_FILE_ATT = chess.BB_FILE_ATTACKS
_BB_FILE_MASK = chess.BB_FILE_MASKS
_BB_RANK_ATT = chess.BB_RANK_ATTACKS
_BB_RANK_MASK = chess.BB_RANK_MASKS
_BB_LIGHT_SQ = chess.BB_LIGHT_SQUARES
_BB_DARK_SQ = chess.BB_DARK_SQUARES
_BB_FILE_A = chess.BB_FILE_A
_BB_FILE_H = chess.BB_FILE_H
_BB_ALL = chess.BB_ALL


def _tt_store(key: int, depth: int, flag: int, score: int, move: chess.Move | None, ply: int) -> None:
    idx = key & TT_MASK
    old_key = _tt_key[idx]
    if (
        old_key == 0
        or (old_key == key and (depth >= _tt_depth[idx] or (flag == TT_EXACT and depth > 0)))
        or (depth > 0 and (_tt_age[idx] != _tt_generation or depth >= _tt_depth[idx]))
        or _tt_depth[idx] <= 0
    ):
        _tt_key[idx] = key
        _tt_depth[idx] = depth
        _tt_flag[idx] = flag
        _tt_score[idx] = _score_to_tt(score, ply)
        if move is not None or old_key != key:
            _tt_move[idx] = move
        _tt_age[idx] = _tt_generation


def _score_to_tt(score: int, ply: int) -> int:
    if score > MATE_THRESHOLD:
        return score + ply
    if score < -MATE_THRESHOLD:
        return score - ply
    return score


def _score_from_tt(score: int, ply: int) -> int:
    if score > MATE_THRESHOLD:
        return score - ply
    if score < -MATE_THRESHOLD:
        return score + ply
    return score


def _move_id(m: chess.Move) -> int:
    """Compact integer key for fast move comparison without dataclass __eq__."""
    return m.from_square | (m.to_square << 6) | ((m.promotion or 0) << 12) | ((m.drop or 0) << 16)


# ---------------------------------------------------------------------------
# Static Exchange Evaluation (SEE)
# ---------------------------------------------------------------------------
def _see(board: chess.Board, move: chess.Move) -> int:
    """Compute material gain/loss of a capture/check sequence on move.to_square."""
    if move.drop is not None:
        return 0
    to_sq = move.to_square
    from_sq = move.from_square
    attacker = board.piece_type_at(from_sq)
    if attacker is None:
        return 0

    victim = board.piece_type_at(to_sq)
    if victim is None:
        if board.is_en_passant(move):
            victim = chess.PAWN
        elif move.promotion:
            return SEE_VALUES[move.promotion] - SEE_VALUES[chess.PAWN]
        else:
            victim = 0

    gain = [0] * 32
    gain[0] = SEE_VALUES[victim]
    if move.promotion:
        gain[0] += SEE_VALUES[move.promotion] - SEE_VALUES[chess.PAWN]
        cur_val = SEE_VALUES[move.promotion]
    else:
        cur_val = SEE_VALUES[attacker]

    occ = board.occupied ^ (1 << from_sq)
    if victim != 0 and board.is_en_passant(move):
        ep_cap_sq = to_sq - 8 if board.turn == chess.WHITE else to_sq + 8
        occ ^= (1 << ep_cap_sq)

    pawns = board.pawns
    knights = board.knights
    diag_sliders = board.bishops | board.queens
    orth_sliders = board.rooks | board.queens
    kings = board.kings
    occ_co = board.occupied_co

    side = not board.turn
    d = 1

    while d < 32:
        side_occ = occ_co[side] & occ
        att = chess.BB_PAWN_ATTACKS[not side][to_sq] & pawns & side_occ
        if att:
            pt = chess.PAWN
        else:
            att = chess.BB_KNIGHT_ATTACKS[to_sq] & knights & side_occ
            if att:
                pt = chess.KNIGHT
            else:
                diag_att = chess.BB_DIAG_ATTACKS[to_sq][occ & chess.BB_DIAG_MASKS[to_sq]] & diag_sliders & side_occ
                att = diag_att & board.bishops
                if att:
                    pt = chess.BISHOP
                else:
                    orth_att = (
                        chess.BB_FILE_ATTACKS[to_sq][occ & chess.BB_FILE_MASKS[to_sq]]
                        | chess.BB_RANK_ATTACKS[to_sq][occ & chess.BB_RANK_MASKS[to_sq]]
                    ) & orth_sliders & side_occ
                    att = orth_att & board.rooks
                    if att:
                        pt = chess.ROOK
                    else:
                        att = (diag_att | orth_att) & board.queens
                        if att:
                            pt = chess.QUEEN
                        else:
                            att = chess.BB_KING_ATTACKS[to_sq] & kings & side_occ
                            if att:
                                pt = chess.KING
                            else:
                                break

        lsb = att & -att
        occ ^= lsb
        gain[d] = cur_val - gain[d - 1]
        if max(-gain[d - 1], gain[d]) < 0:
            break
        cur_val = SEE_VALUES[pt]
        side = not side
        d += 1

    for i in range(d - 1, 0, -1):
        gain[i - 1] = -max(-gain[i - 1], gain[i])
    return gain[0]


# ---------------------------------------------------------------------------
# Tapered Chess960 Evaluation (Draft 4: Endgame & Speed Upgrades)
# ---------------------------------------------------------------------------
def _evaluate_standard(
    board: chess.Board,
    _BB_FILES=_BB_FILES,
    _BB_PAWN_ATT=_BB_PAWN_ATT,
    _BB_KNIGHT_ATT=_BB_KNIGHT_ATT,
    _BB_DIAG_ATT=_BB_DIAG_ATT,
    _BB_DIAG_MASK=_BB_DIAG_MASK,
    _BB_FILE_ATT=_BB_FILE_ATT,
    _BB_FILE_MASK=_BB_FILE_MASK,
    _BB_RANK_ATT=_BB_RANK_ATT,
    _BB_RANK_MASK=_BB_RANK_MASK,
    _BB_LIGHT_SQ=_BB_LIGHT_SQ,
    _BB_DARK_SQ=_BB_DARK_SQ,
    _BB_FILE_A=_BB_FILE_A,
    _BB_FILE_H=_BB_FILE_H,
    _BB_ALL=_BB_ALL,
    _FILE_MASKS=FILE_MASKS,
    _ADJ_FILE_MASKS=ADJ_FILE_MASKS,
    _PASSED_MASKS=PASSED_MASKS,
    _OUTPOST_MASKS=OUTPOST_MASKS,
    _BEHIND_FILE_MASKS=BEHIND_FILE_MASKS,
    _SHIELD_MASKS=SHIELD_MASKS,
    _STORM_MASKS=STORM_MASKS,
    _WEDGE_MASKS=WEDGE_MASKS,
    _KING_ZONE=KING_ZONE,
    _CHEBY_DIST=CHEBY_DIST,
    _CENTER_DIST=CENTER_DIST,
    _SQ_DIST=SQ_DIST,
    _PST_MAT_MG=PST_MAT_MG,
    _PST_MAT_EG=PST_MAT_EG,
    _PASSED_MG=PASSED_MG,
    _PASSED_EG=PASSED_EG,
) -> int:
    """
    Bitboard tapered evaluation (MG <-> EG) from side-to-move's perspective.
    Precomputed Material+PST tables, Tarrasch rook-behind-passer, unblocked
    7th-rank passers, opposite-colored bishop draw scaling, and dynamic Chess960
    king safety.
    """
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
    wr_all = rooks & w_occ
    br_all = rooks & b_occ
    w_majors = wr_all | (queens & w_occ)
    b_majors = br_all | (queens & b_occ)

    wk_bb = kings & w_occ
    bk_bb = kings & b_occ
    wk_sq = (wk_bb & -wk_bb).bit_length() - 1
    bk_sq = (bk_bb & -bk_bb).bit_length() - 1
    w_kzone = _KING_ZONE[wk_sq]
    b_kzone = _KING_ZONE[bk_sq]
    cheby_bk = _CHEBY_DIST[bk_sq]
    cheby_wk = _CHEBY_DIST[wk_sq]

    mg = 0
    eg = 0
    phase = 0

    w_pst_p_mg, w_pst_p_eg = _PST_MAT_MG[1][1], _PST_MAT_EG[1][1]
    b_pst_p_mg, b_pst_p_eg = _PST_MAT_MG[1][0], _PST_MAT_EG[1][0]
    w_pass_m = _PASSED_MASKS[1]
    b_pass_m = _PASSED_MASKS[0]
    w_behind_m = _BEHIND_FILE_MASKS[1]
    b_behind_m = _BEHIND_FILE_MASKS[0]

    # --- Pawns, Phalanx, Space, Blocked Center, Threats ---
    w_pawn_att = (((w_pawns << 7) & ~_BB_FILE_H) | ((w_pawns << 9) & ~_BB_FILE_A)) & _BB_ALL
    b_pawn_att = ((b_pawns >> 7) & ~_BB_FILE_A) | ((b_pawns >> 9) & ~_BB_FILE_H)
    w_all_att = w_pawn_att
    b_all_att = b_pawn_att
    w_safe_mob = ~(w_occ | b_pawn_att)
    b_safe_mob = ~(b_occ | w_pawn_att)

    w_threats = (w_pawn_att & (b_occ ^ b_pawns ^ bk_bb)).bit_count()
    b_threats = (b_pawn_att & (w_occ ^ w_pawns ^ wk_bb)).bit_count()
    mg += (w_threats - b_threats) * 44
    eg += (w_threats - b_threats) * 15

    phalanx_diff = ((w_pawns << 1) & ~_BB_FILE_A & w_pawns).bit_count() - ((b_pawns << 1) & ~_BB_FILE_A & b_pawns).bit_count()
    mg -= phalanx_diff * 2
    eg += phalanx_diff * 28

    blk_diff = (
        int(bool((w_pawns & chess.BB_D2) and (w_occ & chess.BB_D3)))
        + int(bool((w_pawns & chess.BB_E2) and (w_occ & chess.BB_E3)))
        - int(bool((b_pawns & chess.BB_D7) and (b_occ & chess.BB_D6)))
        - int(bool((b_pawns & chess.BB_E7) and (b_occ & chess.BB_E6)))
    )
    mg -= blk_diff * 12
    eg -= blk_diff * 11

    space_diff = (_W_SPACE_MASK & ~w_pawns & ~b_pawn_att).bit_count() - (_B_SPACE_MASK & ~b_pawns & ~w_pawn_att).bit_count()
    mg -= space_diff * 2
    eg -= space_diff * 8

    wp = w_pawns
    while wp:
        lsb = wp & -wp
        sq = lsb.bit_length() - 1
        wp ^= lsb
        mg += w_pst_p_mg[sq]
        eg += w_pst_p_eg[sq]
        f = sq & 7
        r = sq >> 3
        if not (w_pass_m[sq] & b_pawns):
            mg += _PASSED_MG[r]
            eg += _PASSED_EG[r]
            if not (_BB_FILES[f] & occ & ~((1 << (sq + 1)) - 1)):
                mg -= 25
                eg -= 11
                if r == 6:
                    mg += 55
                    eg += 105
            elif r >= 3 and ((occ >> (sq + 8)) & 1):
                mg -= 19
                eg -= 53
            if r >= 4:
                k_diff = cheby_bk[sq] - cheby_wk[sq]
                mg += k_diff * 6
                eg += k_diff * 22
            if r >= 3:
                behind = w_behind_m[sq]
                if behind & wr_all:
                    mg += 10
                    eg += 18
                if behind & br_all:
                    eg -= 14
        if not (_ADJ_FILE_MASKS[f] & w_pawns):
            mg -= 14
            eg -= 15
        if (_FILE_MASKS[f] & w_pawns) ^ lsb:
            mg -= 13
            eg -= 2
        if _BB_PAWN_ATT[0][sq] & w_pawns:
            mg += 14
            eg += 6

    bp = b_pawns
    while bp:
        lsb = bp & -bp
        sq = lsb.bit_length() - 1
        bp ^= lsb
        mg -= b_pst_p_mg[sq]
        eg -= b_pst_p_eg[sq]
        f = sq & 7
        r = 7 - (sq >> 3)
        if not (b_pass_m[sq] & w_pawns):
            mg -= _PASSED_MG[r]
            eg -= _PASSED_EG[r]
            if not (_BB_FILES[f] & occ & ((1 << sq) - 1)):
                mg += 25
                eg += 11
                if r == 6:
                    mg -= 55
                    eg -= 105
            elif r >= 3 and ((occ >> (sq - 8)) & 1):
                mg += 19
                eg += 53
            if r >= 4:
                k_diff = cheby_wk[sq] - cheby_bk[sq]
                mg -= k_diff * 6
                eg -= k_diff * 22
            if r >= 3:
                behind = b_behind_m[sq]
                if behind & br_all:
                    mg -= 10
                    eg -= 18
                if behind & wr_all:
                    eg += 14
        if not (_ADJ_FILE_MASKS[f] & b_pawns):
            mg += 14
            eg += 15
        if (_FILE_MASKS[f] & b_pawns) ^ lsb:
            mg += 13
            eg += 2
        if _BB_PAWN_ATT[1][sq] & b_pawns:
            mg -= 14
            eg -= 6

    w_att_units = w_att_cnt = 0
    w_q_att = False
    b_att_units = b_att_cnt = 0
    b_q_att = False

    # --- Knights ---
    w_pst_n_mg, w_pst_n_eg = _PST_MAT_MG[2][1], _PST_MAT_EG[2][1]
    b_pst_n_mg, b_pst_n_eg = _PST_MAT_MG[2][0], _PST_MAT_EG[2][0]
    w_out_m = _OUTPOST_MASKS[1]
    b_out_m = _OUTPOST_MASKS[0]

    wn_all = knights & w_occ
    wn_cnt = wn_all.bit_count()
    wn = wn_all
    while wn:
        lsb = wn & -wn
        sq = lsb.bit_length() - 1
        wn ^= lsb
        phase += 1
        mg += w_pst_n_mg[sq]
        eg += w_pst_n_eg[sq]
        att = _BB_KNIGHT_ATT[sq]
        w_all_att |= att
        mob = (att & w_safe_mob).bit_count()
        mg += (mob - 4) * 4
        eg += (mob - 4) * 3
        if mob <= 1:
            mg -= 14
            eg -= 29
        if att & b_majors:
            t_cnt = (att & b_majors).bit_count()
            mg += t_cnt * 45
            eg += t_cnt * 9
        if (sq >> 3) >= 3 and not (w_out_m[sq] & b_pawns):
            if _BB_PAWN_ATT[0][sq] & w_pawns:
                mg += 8
                eg += 17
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
        mg -= b_pst_n_mg[sq]
        eg -= b_pst_n_eg[sq]
        att = _BB_KNIGHT_ATT[sq]
        b_all_att |= att
        mob = (att & b_safe_mob).bit_count()
        mg -= (mob - 4) * 4
        eg -= (mob - 4) * 3
        if mob <= 1:
            mg += 14
            eg += 29
        if att & w_majors:
            t_cnt = (att & w_majors).bit_count()
            mg -= t_cnt * 45
            eg -= t_cnt * 9
        if (sq >> 3) <= 4 and not (b_out_m[sq] & w_pawns):
            if _BB_PAWN_ATT[1][sq] & b_pawns:
                mg -= 8
                eg -= 17
        if att & w_kzone:
            b_att_units += 2
            b_att_cnt += 1

    k_scale = (pawns.bit_count() - 10) * (wn_cnt - bn_cnt)
    mg += k_scale
    eg += k_scale * 10

    # --- Bishops ---
    w_pst_b_mg, w_pst_b_eg = _PST_MAT_MG[3][1], _PST_MAT_EG[3][1]
    b_pst_b_mg, b_pst_b_eg = _PST_MAT_MG[3][0], _PST_MAT_EG[3][0]

    wb_all = bishops & w_occ
    wb_cnt = wb_all.bit_count()
    if wb_cnt >= 2:
        mg += BISHOP_PAIR_MG
        eg += BISHOP_PAIR_EG
    wb = wb_all
    while wb:
        lsb = wb & -wb
        sq = lsb.bit_length() - 1
        wb ^= lsb
        phase += 1
        mg += w_pst_b_mg[sq]
        eg += w_pst_b_eg[sq]
        att = _BB_DIAG_ATT[sq][occ & _BB_DIAG_MASK[sq]]
        w_all_att |= att
        mob = (att & w_safe_mob).bit_count()
        mg += (mob - 6) * 8
        eg -= (mob - 6) * 2
        if mob <= 1:
            mg -= 14
            eg -= 29
        if att & b_majors:
            t_cnt = (att & b_majors).bit_count()
            mg += t_cnt * 45
            eg += t_cnt * 9
        sq_mask = _BB_LIGHT_SQ if (lsb & _BB_LIGHT_SQ) else _BB_DARK_SQ
        bp_cnt = (w_pawns & sq_mask).bit_count()
        mg -= bp_cnt * 7
        eg -= bp_cnt * 4
        if att & b_kzone:
            w_att_units += 2
            w_att_cnt += 1

    bb_all = bishops & b_occ
    bb_cnt = bb_all.bit_count()
    if bb_cnt >= 2:
        mg -= BISHOP_PAIR_MG
        eg -= BISHOP_PAIR_EG
    bb = bb_all
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        phase += 1
        mg -= b_pst_b_mg[sq]
        eg -= b_pst_b_eg[sq]
        att = _BB_DIAG_ATT[sq][occ & _BB_DIAG_MASK[sq]]
        b_all_att |= att
        mob = (att & b_safe_mob).bit_count()
        mg -= (mob - 6) * 8
        eg += (mob - 6) * 2
        if mob <= 1:
            mg += 14
            eg += 29
        if att & w_majors:
            t_cnt = (att & w_majors).bit_count()
            mg -= t_cnt * 45
            eg -= t_cnt * 9
        sq_mask = _BB_LIGHT_SQ if (lsb & _BB_LIGHT_SQ) else _BB_DARK_SQ
        bp_cnt = (b_pawns & sq_mask).bit_count()
        mg += bp_cnt * 7
        eg += bp_cnt * 4
        if att & w_kzone:
            b_att_units += 2
            b_att_cnt += 1

    # --- Rooks ---
    w_pst_r_mg, w_pst_r_eg = _PST_MAT_MG[4][1], _PST_MAT_EG[4][1]
    b_pst_r_mg, b_pst_r_eg = _PST_MAT_MG[4][0], _PST_MAT_EG[4][0]

    wr = wr_all
    while wr:
        lsb = wr & -wr
        sq = lsb.bit_length() - 1
        wr ^= lsb
        phase += 2
        mg += w_pst_r_mg[sq]
        eg += w_pst_r_eg[sq]
        fmask = _FILE_MASKS[sq & 7]
        if not (fmask & w_pawns):
            if not (fmask & b_pawns):
                mg += 29
                eg -= 5
            else:
                mg += 10
                eg += 25
        if (sq >> 3) == 6:
            mg -= 10
            eg += 3
        att = (
            _BB_FILE_ATT[sq][occ & _BB_FILE_MASK[sq]]
            | _BB_RANK_ATT[sq][occ & _BB_RANK_MASK[sq]]
        )
        w_all_att |= att
        mob = (att & w_safe_mob).bit_count()
        mg += (mob - 7) * 7
        eg -= (mob - 7) * 4
        if mob <= 1:
            mg -= 14
            eg -= 29
        if att & wr_all:
            mg -= 6
            eg += 6
        if att & b_kzone:
            w_att_units += 3
            w_att_cnt += 1
        k_dist = cheby_bk[sq]
        if k_dist <= 3:
            kd = 4 - k_dist
            mg += kd * 10
            eg -= kd * 10

    br = br_all
    while br:
        lsb = br & -br
        sq = lsb.bit_length() - 1
        br ^= lsb
        phase += 2
        mg -= b_pst_r_mg[sq]
        eg -= b_pst_r_eg[sq]
        fmask = _FILE_MASKS[sq & 7]
        if not (fmask & b_pawns):
            if not (fmask & w_pawns):
                mg -= 29
                eg += 5
            else:
                mg -= 10
                eg -= 25
        if (sq >> 3) == 1:
            mg += 10
            eg -= 3
        att = (
            _BB_FILE_ATT[sq][occ & _BB_FILE_MASK[sq]]
            | _BB_RANK_ATT[sq][occ & _BB_RANK_MASK[sq]]
        )
        b_all_att |= att
        mob = (att & b_safe_mob).bit_count()
        mg -= (mob - 7) * 7
        eg += (mob - 7) * 4
        if mob <= 1:
            mg += 14
            eg += 29
        if att & br_all:
            mg += 6
            eg -= 6
        if att & w_kzone:
            b_att_units += 3
            b_att_cnt += 1
        k_dist = cheby_wk[sq]
        if k_dist <= 3:
            kd = 4 - k_dist
            mg -= kd * 10
            eg += kd * 10

    # --- Queens ---
    w_pst_q_mg, w_pst_q_eg = _PST_MAT_MG[5][1], _PST_MAT_EG[5][1]
    b_pst_q_mg, b_pst_q_eg = _PST_MAT_MG[5][0], _PST_MAT_EG[5][0]

    wq = queens & w_occ
    while wq:
        lsb = wq & -wq
        sq = lsb.bit_length() - 1
        wq ^= lsb
        phase += 4
        mg += w_pst_q_mg[sq]
        eg += w_pst_q_eg[sq]
        att = (
            _BB_DIAG_ATT[sq][occ & _BB_DIAG_MASK[sq]]
            | _BB_FILE_ATT[sq][occ & _BB_FILE_MASK[sq]]
            | _BB_RANK_ATT[sq][occ & _BB_RANK_MASK[sq]]
        )
        w_all_att |= att
        mob = (att & w_safe_mob).bit_count()
        mg += (mob - 14) * 7
        eg -= (mob - 14) * 16
        if att & b_kzone:
            w_att_units += 5
            w_att_cnt += 1
            w_q_att = True
        k_dist = cheby_bk[sq]
        if k_dist <= 3:
            kd = 4 - k_dist
            mg += kd * 20
            eg -= kd * 20

    bq = queens & b_occ
    while bq:
        lsb = bq & -bq
        sq = lsb.bit_length() - 1
        bq ^= lsb
        phase += 4
        mg -= b_pst_q_mg[sq]
        eg -= b_pst_q_eg[sq]
        att = (
            _BB_DIAG_ATT[sq][occ & _BB_DIAG_MASK[sq]]
            | _BB_FILE_ATT[sq][occ & _BB_FILE_MASK[sq]]
            | _BB_RANK_ATT[sq][occ & _BB_RANK_MASK[sq]]
        )
        b_all_att |= att
        mob = (att & b_safe_mob).bit_count()
        mg -= (mob - 14) * 7
        eg += (mob - 14) * 16
        if att & w_kzone:
            b_att_units += 5
            b_att_cnt += 1
            b_q_att = True
        k_dist = cheby_wk[sq]
        if k_dist <= 3:
            kd = 4 - k_dist
            mg -= kd * 20
            eg += kd * 20

    # --- Loose / Undefended Non-Pawn Piece Threats ---
    loose_diff = (
        ((b_occ ^ b_pawns ^ bk_bb) & w_all_att & ~b_pawn_att).bit_count()
        - ((w_occ ^ w_pawns ^ wk_bb) & b_all_att & ~w_pawn_att).bit_count()
    )
    mg += loose_diff * 9
    eg += loose_diff * 25

    # --- Kings & Dynamic Chess960 King Safety ---
    mg += _PST_MAT_MG[6][1][wk_sq] - _PST_MAT_MG[6][0][bk_sq]
    eg += _PST_MAT_EG[6][1][wk_sq] - _PST_MAT_EG[6][0][bk_sq]

    if queens or phase >= 8:
        w_shield = (_SHIELD_MASKS[1][wk_sq] & w_pawns).bit_count()
        b_shield = (_SHIELD_MASKS[0][bk_sq] & b_pawns).bit_count()
        mg += (w_shield - b_shield) * 14

        if queens:
            if w_shield < 2:
                eg -= (2 - w_shield) * 10
            if b_shield < 2:
                eg += (2 - b_shield) * 10

        wk_f = wk_sq & 7
        bk_f = bk_sq & 7
        if not (_FILE_MASKS[wk_f] & w_pawns):
            mg -= 28
            eg -= 25 if not (_FILE_MASKS[wk_f] & b_pawns) else 3
        if not (_FILE_MASKS[bk_f] & b_pawns):
            mg += 28
            eg += 25 if not (_FILE_MASKS[bk_f] & w_pawns) else 3

        for df in (-1, 1):
            fw = wk_f + df
            if 0 <= fw < 8 and not (_FILE_MASKS[fw] & w_pawns):
                mg -= 6
                eg -= 20
            fb = bk_f + df
            if 0 <= fb < 8 and not (_FILE_MASKS[fb] & b_pawns):
                mg += 6
                eg += 20

        w_storm = (_STORM_MASKS[1][wk_sq] & b_pawns).bit_count()
        b_storm = (_STORM_MASKS[0][bk_sq] & w_pawns).bit_count()
        mg -= (w_storm - b_storm) * 28

        wedge_diff = (w_pawns & _WEDGE_MASKS[0][bk_sq]).bit_count() - (b_pawns & _WEDGE_MASKS[1][wk_sq]).bit_count()
        mg += wedge_diff * 19
        eg -= wedge_diff * 34

        mg -= (w_att_units - b_att_units) * 4
        if b_att_cnt >= 2 or b_q_att:
            mg -= (b_att_units * b_att_units * 14) // 16
            eg -= (b_att_units * b_att_units * 10) // 16
        if w_att_cnt >= 2 or w_q_att:
            mg += (w_att_units * w_att_units * 14) // 16
            eg += (w_att_units * w_att_units * 10) // 16

    # Endgame scaling: opposite-colored bishops are drawish; otherwise apply mop-up
    if phase == 2 and wb_cnt == 1 and bb_cnt == 1:
        if bool(wb_all & _BB_LIGHT_SQ) != bool(bb_all & _BB_LIGHT_SQ):
            eg = (eg * 58) // 100
    elif phase <= 6:
        if eg > 180:
            eg += _CENTER_DIST[bk_sq] * 10 + (14 - _SQ_DIST[wk_sq][bk_sq]) * 5
        elif eg < -180:
            eg -= _CENTER_DIST[wk_sq] * 10 + (14 - _SQ_DIST[wk_sq][bk_sq]) * 5

    # Tempo bonus
    if board.turn == chess.WHITE:
        mg += 30
        eg += 10
    else:
        mg -= 30
        eg -= 10

    if phase > MAX_PHASE:
        phase = MAX_PHASE
    score = (mg * phase + eg * (MAX_PHASE - phase)) // MAX_PHASE
    return score if board.turn == chess.WHITE else -score


def _evaluate_variant(board: chess.Board) -> int:
    """Generic rule-agnostic material + centralization fallback for non-standard variants."""
    score = 0
    for sq, piece in board.piece_map().items():
        val = SEE_VALUES[piece.piece_type] if piece.piece_type != chess.KING else 0
        f = sq & 7
        r = sq >> 3
        center = 6 - (abs(3 - f) + abs(3 - r))
        total = val + center * 3
        if piece.color == board.turn:
            score += total
        else:
            score -= total
    return score


# ---------------------------------------------------------------------------
# Search Engine
# ---------------------------------------------------------------------------
class _SearchTimeout(Exception):
    pass


class _Searcher:
    def __init__(self, board: chess.Board, hard_deadline: float, is_standard: bool):
        self.board = board
        self.hard_deadline = hard_deadline
        self.is_standard = is_standard
        self.nodes = 0
        self.eval_fn = _evaluate_standard if is_standard else _evaluate_variant

        self.killers = [[None, None] for _ in range(MAX_PLY)]
        self.history = [[[0] * 64 for _ in range(64)] for _ in range(2)]
        self.countermoves = [[None] * 64 for _ in range(64)]
        self.eval_stack = [INF] * MAX_PLY

        root_eval = self.eval_fn(board)
        self.root_turn = board.turn
        if root_eval > 120:
            self.contempt = -20
        elif root_eval < -120:
            self.contempt = 20
        else:
            self.contempt = 0

    def _draw_score(self) -> int:
        return self.contempt if self.board.turn == self.root_turn else -self.contempt

    def _eval_cached(self, key: int) -> int:
        if not self.is_standard:
            return self.eval_fn(self.board)
        idx = key & EVAL_MASK
        if _eval_key[idx] == key:
            return _eval_val[idx]
        val = _evaluate_standard(self.board)
        _eval_key[idx] = key
        _eval_val[idx] = val
        return val

    def _check_time(self) -> None:
        self.nodes += 1
        if (self.nodes & 63) == 0 and time.perf_counter() >= self.hard_deadline:
            raise _SearchTimeout

    def _has_non_pawn_material(self, color: bool) -> bool:
        b = self.board
        return bool(b.occupied_co[color] & (b.knights | b.bishops | b.rooks | b.queens))

    def _order_moves(
        self,
        moves: list[chess.Move],
        tt_move: chess.Move | None,
        ply: int,
        prev_move: chess.Move | None,
    ) -> list[tuple[int, chess.Move]]:
        b = self.board
        turn = int(b.turn)
        hist_side = self.history[turn]
        opp_occ = b.occupied_co[not b.turn]
        ep_sq = b.ep_square
        pawns = b.pawns

        tt_id = _move_id(tt_move) if tt_move is not None else -1
        k0, k1 = self.killers[ply] if ply < MAX_PLY else (None, None)
        k0_id = _move_id(k0) if k0 is not None else -1
        k1_id = _move_id(k1) if k1 is not None else -1
        cm = (
            self.countermoves[prev_move.from_square][prev_move.to_square]
            if prev_move is not None
            else None
        )
        cm_id = _move_id(cm) if cm is not None else -1

        is_std = self.is_standard
        scored: list[tuple[int, int, chess.Move]] = []

        for idx, m in enumerate(moves):
            mid = m.from_square | (m.to_square << 6) | ((m.promotion or 0) << 12) | ((m.drop or 0) << 16)
            if mid == tt_id:
                s = 10_000_000
            elif m.drop is not None:
                s = 400_000 + SEE_VALUES[m.drop]
            elif is_std and m.promotion in (chess.ROOK, chess.BISHOP):
                s = -2_000_000 + SEE_VALUES[m.promotion]
            else:
                if is_std:
                    is_cap = bool((opp_occ >> m.to_square) & 1) or (
                        ep_sq == m.to_square and bool((pawns >> m.from_square) & 1)
                    )
                else:
                    is_cap = b.is_capture(m)

                if is_cap:
                    victim = b.piece_type_at(m.to_square)
                    v_val = SEE_VALUES[victim] if victim is not None else 100
                    attacker = b.piece_type_at(m.from_square)
                    a_val = SEE_VALUES[attacker] if attacker is not None else 100
                    mvv_lva = v_val * 10 - a_val
                    if is_std:
                        # Lazy SEE: defer SEE until move is actually reached if a_val > v_val
                        if a_val <= v_val:
                            s = 2_000_000 + (v_val - a_val) * 10 + mvv_lva
                        else:
                            s = 1_850_000 + mvv_lva
                    else:
                        s = 2_000_000 + mvv_lva
                    if m.promotion:
                        s += SEE_VALUES[m.promotion]
                elif m.promotion:
                    s = 1_500_000 + SEE_VALUES[m.promotion]
                elif mid == k0_id:
                    s = 900_000
                elif mid == k1_id:
                    s = 800_000
                elif mid == cm_id:
                    s = 700_000
                else:
                    s = hist_side[m.from_square][m.to_square]
            scored.append((s, -idx, m))

        scored.sort(reverse=True)
        return [(s, m) for s, _, m in scored]

    def _order_captures(self, stand_pat: int = 0, alpha: int = -INF) -> list[tuple[int, int, chess.Move, int]]:
        b = self.board
        is_std = self.is_standard
        scored: list[tuple[int, int, chess.Move, int]] = []
        if is_std:
            cutoff = alpha - stand_pat - 200
            for idx, m in enumerate(b.generate_pseudo_legal_captures()):
                if m.promotion in (chess.ROOK, chess.BISHOP):
                    continue
                victim = b.piece_type_at(m.to_square)
                v_val = SEE_VALUES[victim] if victim is not None else 100
                promo_val = SEE_VALUES[m.promotion] - 100 if m.promotion else 0
                gain = v_val + promo_val
                if gain < cutoff:
                    continue
                attacker = b.piece_type_at(m.from_square)
                a_val = SEE_VALUES[attacker] if attacker is not None else 100
                if v_val < a_val and _see(b, m) < 0:
                    continue
                if not b.is_legal(m):
                    continue
                s = v_val * 10 - a_val
                if m.promotion:
                    s += SEE_VALUES[m.promotion]
                scored.append((s, -idx, m, gain))
        else:
            for idx, m in enumerate(b.generate_legal_captures()):
                if m.drop is not None:
                    continue
                victim = b.piece_type_at(m.to_square)
                v_val = SEE_VALUES[victim] if victim is not None else 100
                attacker = b.piece_type_at(m.from_square)
                a_val = SEE_VALUES[attacker] if attacker is not None else 100
                s = v_val * 10 - a_val
                if m.promotion:
                    s += SEE_VALUES[m.promotion]
                scored.append((s, -idx, m, v_val))
        scored.sort(reverse=True)
        return scored

    def _safe_quiet_checks(self) -> list[chess.Move]:
        """Generate non-capture checking moves using O(1) bitboard to_mask filtering."""
        b = self.board
        ek_bb = b.kings & b.occupied_co[not b.turn]
        if not ek_bb:
            return []
        ek_sq = (ek_bb & -ek_bb).bit_length() - 1
        occ = b.occupied

        n_chk = chess.BB_KNIGHT_ATTACKS[ek_sq]
        b_chk = chess.BB_DIAG_ATTACKS[ek_sq][occ & chess.BB_DIAG_MASKS[ek_sq]]
        r_chk = (
            chess.BB_FILE_ATTACKS[ek_sq][occ & chess.BB_FILE_MASKS[ek_sq]]
            | chess.BB_RANK_ATTACKS[ek_sq][occ & chess.BB_RANK_MASKS[ek_sq]]
        )
        q_chk = b_chk | r_chk
        p_chk = chess.BB_PAWN_ATTACKS[not b.turn][ek_sq]
        all_chk = (n_chk | q_chk | p_chk) & ~occ

        if not all_chk:
            return []

        checks: list[chess.Move] = []
        for m in b.generate_pseudo_legal_moves(to_mask=all_chk):
            if m.promotion:
                continue
            pt = b.piece_type_at(m.from_square)
            if pt == chess.QUEEN:
                hit = bool((1 << m.to_square) & q_chk)
            elif pt == chess.ROOK:
                hit = bool((1 << m.to_square) & r_chk)
            elif pt == chess.BISHOP:
                hit = bool((1 << m.to_square) & b_chk)
            elif pt == chess.KNIGHT:
                hit = bool((1 << m.to_square) & n_chk)
            elif pt == chess.PAWN:
                hit = bool((1 << m.to_square) & p_chk)
            else:
                hit = False
            if hit and b.is_legal(m) and _see(b, m) >= 0:
                checks.append(m)
        return checks

    def _update_history(self, color: int, move: chess.Move, bonus: int) -> None:
        if move.drop is not None:
            return
        tbl = self.history[color][move.from_square]
        cur = tbl[move.to_square]
        clamped = max(-16_384, min(16_384, bonus))
        tbl[move.to_square] = cur + clamped - (cur * abs(clamped)) // 16_384

    def _quiescence(self, alpha: int, beta: int, ply: int, qs_ply: int) -> int:
        self._check_time()
        b = self.board

        if b.ply() >= 200 or (b.halfmove_clock >= 100 and b.is_fifty_moves()):
            return self._draw_score()
        if not self.is_standard:
            outcome = b.outcome()
            if outcome is not None:
                if outcome.winner is None:
                    return self._draw_score()
                return (MATE_SCORE - ply) if outcome.winner == b.turn else (-MATE_SCORE + ply)

        in_check = b.is_check()
        stand_pat = -INF
        qs_key = 0
        orig_alpha = alpha

        if not in_check:
            qs_key = hash(b._transposition_key()) & 0xFFFFFFFFFFFFFFFF
            if self.is_standard:
                tt_idx = qs_key & TT_MASK
                if _tt_key[tt_idx] == qs_key:
                    tt_flag = _tt_flag[tt_idx]
                    tt_val = _score_from_tt(_tt_score[tt_idx], ply)
                    if tt_flag == TT_EXACT:
                        return tt_val
                    if tt_flag == TT_LOWER and tt_val >= beta:
                        return beta
                    if tt_flag == TT_UPPER and tt_val <= alpha:
                        return alpha
            stand_pat = self._eval_cached(qs_key)
            if stand_pat >= beta:
                return beta
            if stand_pat > alpha:
                alpha = stand_pat

        if ply >= MAX_PLY - 1:
            return stand_pat if not in_check else self.eval_fn(b)

        if in_check:
            evasions = list(b.legal_moves)
            if not evasions:
                if not self.is_standard:
                    outcome = b.outcome()
                    if outcome is not None and outcome.winner == b.turn:
                        return MATE_SCORE - ply
                    if outcome is not None and outcome.winner is None:
                        return self._draw_score()
                return -MATE_SCORE + ply
            ordered = self._order_moves(evasions, None, ply, None)
            best = -INF
            for _, move in ordered:
                b.push(move)
                try:
                    score = -self._quiescence(-beta, -alpha, ply + 1, qs_ply + 1)
                finally:
                    b.pop()
                if score >= beta:
                    return beta
                if score > best:
                    best = score
                    if score > alpha:
                        alpha = score
            return best

        is_std = self.is_standard
        qs_best_move: chess.Move | None = None
        for _, _, move, gain in self._order_captures(stand_pat, alpha):
            if is_std and stand_pat + gain + 200 < alpha:
                continue

            b.push(move)
            try:
                score = -self._quiescence(-beta, -alpha, ply + 1, qs_ply + 1)
            finally:
                b.pop()

            if score >= beta:
                if qs_key and qs_ply <= 2 and is_std:
                    _tt_store(qs_key, 0, TT_LOWER, beta, move, ply)
                return beta
            if score > alpha:
                alpha = score
                qs_best_move = move

        # 1st-ply safe quiet checks in QS to spot horizon forks / mates
        if is_std and qs_ply == 0 and alpha < MATE_THRESHOLD and stand_pat + 280 >= alpha:
            for move in self._safe_quiet_checks():
                b.push(move)
                try:
                    score = -self._quiescence(-beta, -alpha, ply + 1, qs_ply + 1)
                finally:
                    b.pop()
                if score >= beta:
                    if qs_key:
                        _tt_store(qs_key, 0, TT_LOWER, beta, move, ply)
                    return beta
                if score > alpha:
                    alpha = score
                    qs_best_move = move

        if qs_key and qs_ply <= 2 and is_std:
            _tt_store(qs_key, 0, TT_EXACT if alpha > orig_alpha else TT_UPPER, alpha, qs_best_move, ply)
        return alpha

    def negamax(
        self,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        prev_move: chess.Move | None,
        allow_null: bool,
    ) -> int:
        self._check_time()
        b = self.board
        is_pv = (beta - alpha) > 1
        orig_alpha = alpha

        if ply > 0:
            if b.ply() >= 200 or (b.halfmove_clock >= 100 and b.is_fifty_moves()) or b.is_repetition(2):
                return self._draw_score()
            if self.is_standard and not (b.pawns | b.rooks | b.queens) and b.is_insufficient_material():
                return 0

        if not self.is_standard:
            outcome = b.outcome()
            if outcome is not None:
                if outcome.winner is None:
                    return self._draw_score()
                return (MATE_SCORE - ply) if outcome.winner == b.turn else (-MATE_SCORE + ply)

        if ply > 0:
            alpha = max(alpha, -MATE_SCORE + ply)
            beta = min(beta, MATE_SCORE - ply - 1)
            if alpha >= beta:
                return alpha

        # --- Transposition Table Probe ---
        key = hash(b._transposition_key()) & 0xFFFFFFFFFFFFFFFF
        tt_idx = key & TT_MASK
        tt_move: chess.Move | None = None
        tt_hit_flag = 0
        tt_hit_val = 0
        if _tt_key[tt_idx] == key:
            tt_move = _tt_move[tt_idx]
            tt_hit_flag = _tt_flag[tt_idx]
            tt_hit_val = _score_from_tt(_tt_score[tt_idx], ply)
            if ply > 0 and not is_pv and _tt_depth[tt_idx] >= depth:
                if tt_hit_flag == TT_EXACT:
                    return tt_hit_val
                if tt_hit_flag == TT_LOWER and tt_hit_val >= beta:
                    return tt_hit_val
                if tt_hit_flag == TT_UPPER and tt_hit_val <= alpha:
                    return tt_hit_val

        in_check = b.is_check()
        if in_check and ply < MAX_PLY - 4:
            depth += 1

        if depth <= 0 or ply >= MAX_PLY - 1:
            return self._quiescence(alpha, beta, ply, 0)

        if tt_move is None and depth >= 4 and not in_check:
            depth -= 1

        # --- Static Eval & Improving Flag (Standard Chess960 Only) ---
        static_eval = INF
        search_eval = INF
        improving = False
        if self.is_standard and not in_check:
            static_eval = self._eval_cached(key)
            search_eval = static_eval
            if tt_hit_flag != 0 and abs(tt_hit_val) < MATE_THRESHOLD:
                if (
                    tt_hit_flag == TT_EXACT
                    or (tt_hit_flag == TT_LOWER and tt_hit_val > static_eval)
                    or (tt_hit_flag == TT_UPPER and tt_hit_val < static_eval)
                ):
                    search_eval = tt_hit_val
            if ply < MAX_PLY:
                self.eval_stack[ply] = static_eval
                if ply >= 2 and self.eval_stack[ply - 2] != INF:
                    improving = static_eval > self.eval_stack[ply - 2]
        elif ply < MAX_PLY:
            self.eval_stack[ply] = INF

        # --- Pre-Move Pruning ---
        if self.is_standard and not in_check and not is_pv:
            rfp_margin = (105 if improving else 80) * depth
            if depth <= 5 and search_eval - rfp_margin >= beta:
                return search_eval

            if depth == 1 and search_eval + 260 <= alpha:
                return self._quiescence(alpha, beta, ply, 0)

            if allow_null and depth >= 3 and search_eval >= beta and self._has_non_pawn_material(b.turn):
                r = 2 + (1 if depth >= 6 else 0)
                b.push(chess.Move.null())
                try:
                    null_score = -self.negamax(depth - 1 - r, -beta, -beta + 1, ply + 1, None, False)
                finally:
                    b.pop()
                if null_score >= beta:
                    return beta if null_score > MATE_THRESHOLD else null_score

        # --- TT-First Move Execution (Skip legal_moves + ordering on TT cutoffs) ---
        opp_occ = b.occupied_co[not b.turn]
        ep_sq = b.ep_square
        pawns = b.pawns
        turn_idx = int(b.turn)
        best_score = -INF
        best_move: chess.Move | None = None
        quiet_searched: list[chess.Move] = []
        tried_tt_id = -1

        if ply > 0 and tt_move is not None and b.is_legal(tt_move):
            tried_tt_id = _move_id(tt_move)
            if self.is_standard:
                tt_cap = bool((opp_occ >> tt_move.to_square) & 1) or (
                    ep_sq == tt_move.to_square and bool((pawns >> tt_move.from_square) & 1)
                )
            else:
                tt_cap = b.is_capture(tt_move)
            tt_quiet = (tt_move.drop is None) and (not tt_cap) and (tt_move.promotion is None)
            tt_ext = (
                1
                if (
                    self.is_standard
                    and ply < MAX_PLY - 6
                    and tt_move.promotion is None
                    and (tt_move.to_square >> 3) in (1, 6)
                    and bool((pawns >> tt_move.from_square) & 1)
                )
                else 0
            )
            b.push(tt_move)
            try:
                score = -self.negamax(depth - 1 + tt_ext, -beta, -alpha, ply + 1, tt_move, True)
            finally:
                b.pop()

            best_score = score
            best_move = tt_move
            if score >= beta:
                if tt_quiet and ply < MAX_PLY:
                    self._update_history(turn_idx, tt_move, depth * depth)
                    k = self.killers[ply]
                    if k[0] != tt_move:
                        k[1] = k[0]
                        k[0] = tt_move
                    if prev_move is not None:
                        self.countermoves[prev_move.from_square][prev_move.to_square] = tt_move
                _tt_store(key, depth, TT_LOWER, score, tt_move, ply)
                return score
            if score > alpha:
                alpha = score
            if tt_quiet:
                quiet_searched.append(tt_move)

        # --- Move Generation & Terminal Detection ---
        moves = list(b.legal_moves)
        if not moves:
            if not self.is_standard:
                outcome = b.outcome()
                if outcome is not None and outcome.winner == b.turn:
                    return MATE_SCORE - ply
                if outcome is not None and outcome.winner is None:
                    return self._draw_score()
            return (-MATE_SCORE + ply) if in_check else 0

        if tried_tt_id != -1:
            rem_moves = [m for m in moves if _move_id(m) != tried_tt_id]
            ordered = self._order_moves(rem_moves, None, ply, prev_move)
        else:
            if tt_move is not None and tt_move not in moves:
                tt_move = None
            ordered = self._order_moves(moves, tt_move, ply, prev_move)
            best_move = ordered[0][1]

        can_futility = self.is_standard and not is_pv and not in_check and depth <= 3 and alpha < MATE_THRESHOLD
        lmp_limit = (3 + depth * depth) if improving else (2 + depth + (depth * depth) // 2)
        can_lmp = self.is_standard and not is_pv and not in_check and depth <= 3

        # Precompute check-candidate mask once if LMP/Futility may prune quiet moves
        chk_to_mask = 0
        chk_ray_mask = 0
        if can_lmp or can_futility:
            ek_bb = b.kings & opp_occ
            if ek_bb:
                ek_sq = (ek_bb & -ek_bb).bit_length() - 1
                occ_now = b.occupied
                chk_to_mask = (
                    chess.BB_KNIGHT_ATTACKS[ek_sq]
                    | chess.BB_DIAG_ATTACKS[ek_sq][occ_now & chess.BB_DIAG_MASKS[ek_sq]]
                    | chess.BB_FILE_ATTACKS[ek_sq][occ_now & chess.BB_FILE_MASKS[ek_sq]]
                    | chess.BB_RANK_ATTACKS[ek_sq][occ_now & chess.BB_RANK_MASKS[ek_sq]]
                    | chess.BB_PAWN_ATTACKS[not b.turn][ek_sq]
                )
                chk_ray_mask = (
                    chess.BB_DIAG_MASKS[ek_sq]
                    | chess.BB_FILE_MASKS[ek_sq]
                    | chess.BB_RANK_MASKS[ek_sq]
                )

        losing_caps: list[chess.Move] = []
        moves_tried = 1 if tried_tt_id != -1 else 0
        cutoff = False

        for ord_score, move in ordered:
            # Lazy SEE on uncertain captures (a_val > v_val): defer losing captures after quiets
            if 1_800_000 <= ord_score < 1_999_999:
                if _see(b, move) < 0:
                    losing_caps.append(move)
                    continue

            if self.is_standard:
                is_cap = bool((opp_occ >> move.to_square) & 1) or (
                    ep_sq == move.to_square and bool((pawns >> move.from_square) & 1)
                )
            else:
                is_cap = b.is_capture(move)
            is_quiet = (move.drop is None) and (not is_cap) and (move.promotion is None)

            if moves_tried > 0 and is_quiet and best_score > -MATE_THRESHOLD:
                if can_lmp and len(quiet_searched) >= lmp_limit:
                    may_chk = bool(((1 << move.to_square) & chk_to_mask) or ((1 << move.from_square) & chk_ray_mask))
                    if not may_chk or not b.gives_check(move):
                        continue
                if can_futility and static_eval + 135 * depth <= alpha:
                    may_chk = bool(((1 << move.to_square) & chk_to_mask) or ((1 << move.from_square) & chk_ray_mask))
                    if not may_chk or not b.gives_check(move):
                        continue

            ext = 0
            if (
                self.is_standard
                and ply < MAX_PLY - 6
                and move.promotion is None
                and (move.to_square >> 3) in (1, 6)
                and bool((pawns >> move.from_square) & 1)
            ):
                ext = 1

            idx = moves_tried
            moves_tried += 1
            b.push(move)
            try:
                next_depth = depth - 1 + ext
                if idx == 0:
                    score = -self.negamax(next_depth, -beta, -alpha, ply + 1, move, True)
                else:
                    reduction = 0
                    if (
                        self.is_standard
                        and depth >= 3
                        and idx >= 3
                        and is_quiet
                        and ext == 0
                        and not in_check
                        and not b.is_check()
                    ):
                        reduction = LMR_TABLE[min(depth, 63)][min(idx, 63)]
                        if is_pv:
                            reduction = max(0, reduction - 1)
                        if not improving:
                            reduction += 1
                        hist_val = self.history[turn_idx][move.from_square][move.to_square]
                        if hist_val > 2000:
                            reduction = max(0, reduction - 1)
                        elif hist_val < -2000:
                            reduction += 1
                        reduction = min(max(0, next_depth - 1), reduction)

                    score = -self.negamax(next_depth - reduction, -alpha - 1, -alpha, ply + 1, move, True)
                    if reduction > 0 and score > alpha:
                        score = -self.negamax(next_depth, -alpha - 1, -alpha, ply + 1, move, True)
                    if is_pv and alpha < score < beta:
                        score = -self.negamax(next_depth, -beta, -alpha, ply + 1, move, True)
            finally:
                b.pop()

            if score > best_score:
                best_score = score
                best_move = move

            if score > alpha:
                alpha = score
                if alpha >= beta:
                    if is_quiet and ply < MAX_PLY:
                        bonus = depth * depth
                        self._update_history(turn_idx, move, bonus)
                        for qm in quiet_searched:
                            self._update_history(turn_idx, qm, -bonus)
                        k = self.killers[ply]
                        if k[0] != move:
                            k[1] = k[0]
                            k[0] = move
                        if prev_move is not None:
                            self.countermoves[prev_move.from_square][prev_move.to_square] = move
                    cutoff = True
                    break

            if is_quiet:
                quiet_searched.append(move)

        # Search deferred losing captures only if no beta cutoff occurred
        if not cutoff and losing_caps:
            for move in losing_caps:
                idx = moves_tried
                moves_tried += 1
                b.push(move)
                try:
                    if idx == 0:
                        score = -self.negamax(depth - 1, -beta, -alpha, ply + 1, move, True)
                    else:
                        score = -self.negamax(depth - 1, -alpha - 1, -alpha, ply + 1, move, True)
                        if is_pv and alpha < score < beta:
                            score = -self.negamax(depth - 1, -beta, -alpha, ply + 1, move, True)
                finally:
                    b.pop()
                if score > best_score:
                    best_score = score
                    best_move = move
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break

        if best_score >= beta:
            flag = TT_LOWER
        elif best_score <= orig_alpha:
            flag = TT_UPPER
        else:
            flag = TT_EXACT
        _tt_store(key, depth, flag, best_score, best_move, ply)
        return best_score


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------
def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    """
    Choose the best legal move for `board` within `time_limit` seconds.
    Strictly uses python-chess for all rules and legality.
    """
    global _tt_generation
    start_t = time.perf_counter()

    legal_moves = list(board.legal_moves)
    if len(legal_moves) == 1:
        return legal_moves[0]

    _tt_generation = (_tt_generation + 1) & 0xFF
    is_standard = type(board) is chess.Board

    replay_overhead = min(0.025, 0.00015 * len(board.move_stack))
    usable = max(0.015, time_limit * 0.75 - 0.008 - replay_overhead)
    hard_deadline = start_t + usable
    base_soft = start_t + usable * 0.58
    ext_soft = start_t + usable * 0.72

    searcher = _Searcher(board, hard_deadline, is_standard)
    best_move = legal_moves[0]
    prev_score = 0
    unstable = False

    try:
        for depth in range(1, 32):
            if depth > 1:
                deadline_now = ext_soft if unstable else base_soft
                if time.perf_counter() >= deadline_now:
                    break

            key = hash(board._transposition_key()) & 0xFFFFFFFFFFFFFFFF
            tt_move = _tt_move[key & TT_MASK] if _tt_key[key & TT_MASK] == key else None
            root_first = best_move if depth > 1 else tt_move
            ordered_root = searcher._order_moves(legal_moves, root_first, 0, None)

            if depth >= 4 and abs(prev_score) < MATE_THRESHOLD:
                delta = 40
                alpha = prev_score - delta
                beta = prev_score + delta
            else:
                delta = INF
                alpha = -INF
                beta = INF

            prev_iter_move = best_move
            prev_iter_score = prev_score

            while True:
                cur_alpha = alpha
                cur_best_move = ordered_root[0][1]
                cur_best_score = -INF

                for idx, (_, move) in enumerate(ordered_root):
                    board.push(move)
                    try:
                        if idx == 0:
                            score = -searcher.negamax(depth - 1, -beta, -cur_alpha, 1, move, True)
                        else:
                            score = -searcher.negamax(depth - 1, -cur_alpha - 1, -cur_alpha, 1, move, True)
                            if cur_alpha < score < beta:
                                score = -searcher.negamax(depth - 1, -beta, -cur_alpha, 1, move, True)
                    except _SearchTimeout:
                        if depth == 1 and cur_best_score > -INF:
                            best_move = cur_best_move
                        raise
                    finally:
                        board.pop()

                    if score > cur_best_score:
                        cur_best_score = score
                        cur_best_move = move
                        if score > cur_alpha:
                            cur_alpha = score

                if cur_best_score <= alpha and alpha > -INF:
                    delta *= 3
                    beta = (alpha + beta) // 2
                    alpha = -INF if delta > 800 else max(-INF, prev_score - delta)
                    if time.perf_counter() >= hard_deadline:
                        break
                    continue

                best_move = cur_best_move
                prev_score = cur_best_score

                if cur_best_score >= beta and beta < INF:
                    delta *= 3
                    beta = INF if delta > 800 else min(INF, prev_score + delta)
                    if cur_best_move != ordered_root[0][1]:
                        for ri in range(1, len(ordered_root)):
                            if ordered_root[ri][1] == cur_best_move:
                                ordered_root.insert(0, ordered_root.pop(ri))
                                break
                    if time.perf_counter() >= hard_deadline:
                        break
                    continue
                break

            unstable = (depth >= 2) and (
                best_move != prev_iter_move or (prev_score - prev_iter_score) < -35
            )
            _tt_store(key, depth, TT_EXACT, prev_score, best_move, 0)

            if abs(prev_score) >= MATE_THRESHOLD:
                break

    except _SearchTimeout:
        pass

    return best_move
