"""
Sagax (Draft 4) - Chess960 Engine for Chessbot League 2026 (Quant Club, IIT Bombay)

Single-file Python 3.11 engine built strictly on python-chess rules
(legal_moves, push, pop, outcome, is_repetition, is_fifty_moves).

Architecture overview:
  1. TimeManager: perf_counter deadlines scaled for worker move_stack replay
     overhead, with PV-instability extension and anytime legal move fallback.
  2. Iterative Deepening + Aspiration Windows (depth >= 4).
  3. Principal Variation Search (PVS / NegaScout) with Alpha-Beta pruning.
  4. Persistent Fixed-Size Transposition Table (262,144 slots, mate-distance normalized)
     + Static Eval Cache (65,536 slots).
  5. Fast Move Ordering: integer move-key matching + bitboard capture checks,
     TT Move -> Winning/Equal Captures (fast-SEE + MVV-LVA) -> Q/N Promotions ->
     2 Killer Moves -> Countermove -> History (+ Malus) -> Losing Captures.
  6. Selective Search: Check & Pawn-to-7th Extensions, IIR, Improving-aware RFP,
     Null Move Pruning (non-pawn zugzwang guard), Razoring, Futility, LMP, LMR.
  7. Quiescence Search: Stand-pat, Delta Pruning, SEE filtering, MVV-LVA captures,
     plus to_mask-filtered 1st-ply safe quiet checks.
  8. Texel-Tuned Tapered Chess960 Evaluation: Precomputed Material+PST tables,
     Bishop Pair, Bitboard Pawn Structure, Tarrasch Rook-Behind-Passer,
     Unblocked 7th-Rank Passer, Passer-King Proximity, Opposite-Colored Bishop
     Draw Scaling, Safe Mobility, Pawn & Minor Threats, Knight Outposts,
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

# Texel-tuned tapered material values (MG, EG) scaled to ~95 cp pawn anchor.
MG_VAL = (0, 95, 430, 445, 585, 1210, 0)
EG_VAL = (0, 85, 305, 320, 560, 1110, 0)
MAX_PHASE = 24

BISHOP_PAIR_MG = 78
BISHOP_PAIR_EG = 55

# ---------------------------------------------------------------------------
# Texel-Tuned Piece-Square Tables (White perspective: row 0 = rank 8, row 7 = rank 1)
# Symmetrized across files for Chess960 neutrality.
# ---------------------------------------------------------------------------
_MG_PAWN = (
    0,   0,   0,   0,   0,   0,   0,   0,
    37,  83,  94,  87,  87,  94,  83,  37,
    -17, 19,  37,  51,  51,  37,  19, -17,
    -12, 18,  27,  28,  28,  27,  18, -12,
    -23, 13,  13,  20,  20,  13,  13, -23,
    -30,  5,  -7,  -2,  -2,  -7,   5, -30,
    -30,  5,   4,  -3,  -3,   4,   5, -30,
    0,   0,   0,   0,   0,   0,   0,   0,
)
_EG_PAWN = (
    0,   0,   0,   0,   0,   0,   0,   0,
    193, 183, 166, 151, 151, 166, 183, 193,
    87,  94,  74,  65,  65,  74,  94,  87,
    20,  20,   7,  11,  11,   7,  20,  20,
    12,   4,   2,  -3,  -3,   2,   4,  12,
    2,  -6,  16,   5,   5,  16,  -6,   2,
    12,   1,  14,  25,  25,  14,   1,  12,
    0,   0,   0,   0,   0,   0,   0,   0,
)
_MG_KNIGHT = (
    -127, -51, -62,   0,   0, -62, -51, -127,
    -45, -12,  62,  30,  30,  62, -12,  -45,
    -3,  65,  79,  69,  69,  79,  65,   -3,
    12,  20,  46,  41,  41,  46,  20,   12,
    -5,  15,  20,  29,  29,  20,  15,   -5,
    -27, -1,  16,  11,  11,  16,  -1,  -27,
    -25, -23, -9,   5,   5,  -9, -23,  -25,
    -59, -24, -28, -20, -20, -28, -24,  -59,
)
_EG_KNIGHT = (
    -78, -51, -22, -31, -31, -22, -51, -78,
    -39, -16, -24,  -8,  -8, -24, -16, -39,
    -34, -20,   1,   0,   0,   1, -20, -34,
    -18,   9,  14,  24,  24,  14,   9, -18,
    -17,  -2,  19,  25,  25,  19,  -2, -17,
    -23,  -7,   3,  12,  12,   3,  -7, -23,
    -44, -21, -10,  -5,  -5, -10, -21, -44,
    -50, -51, -20, -22, -22, -20, -51, -50,
)
_MG_BISHOP = (
    -22,   4, -59, -30, -30, -59,   4, -22,
    -30,  19,  19,   9,   9,  19,  19, -30,
    -8,  37,  48,  37,  37,  48,  37,  -8,
    -7,   5,  27,  42,  42,  27,   5,  -7,
    -2,   6,  14,  23,  23,  14,   6,  -2,
    9,  16,  14,  12,  12,  14,  16,   9,
    6,  17,  15,  12,  12,  15,  17,   6,
    -22,  -9,   2,  -4,  -4,   2,  -9, -22,
)
_EG_BISHOP = (
    -20, -20,  -9,  -9,  -9,  -9, -20, -20,
    -12,  -7,  -5,  -7,  -7,  -5,  -7, -12,
    3,  -5,   5,  -1,  -1,   5,  -5,   3,
    -2,   5,  11,   9,   9,  11,   5,  -2,
    -7,   2,  14,  12,  12,  14,   2,  -7,
    -12,  -8,   8,  12,  12,   8,  -8, -12,
    -22, -15,  -9,   3,   3,  -9, -15, -22,
    -21,  -5, -19,  -8,  -8, -19,  -5, -21,
)
_MG_ROOK = (
    38,  37,  21,  57,  57,  21,  37,  38,
    35,  32,  61,  68,  68,  61,  32,  35,
    5,  40,  35,  27,  27,  35,  40,   5,
    -25,  -9,  22,  23,  23,  22,  -9, -25,
    -30, -11,  -9,   7,   7,  -9, -11, -30,
    -35, -15,  -4,  -5,  -5,  -4, -15, -35,
    -51, -10,  -9,  -7,  -7,  -9, -10, -51,
    -30, -12,  -1,  12,  12,  -1, -12, -30,
)
_EG_ROOK = (
    8,  10,  16,  13,  13,  16,  10,   8,
    5,  14,  11,   2,   2,  11,  14,   5,
    0,  -2,   0,   6,   6,   0,  -2,   0,
    1,   1,  11,   2,   2,  11,   1,   1,
    -7,  -2,   2,   1,   1,   2,  -2,  -7,
    -10,  -7,  -5,  -2,  -2,  -5,  -7, -10,
    -6, -11,  -9,  -6,  -6,  -9, -11,  -6,
    -8,   9,  -8,  -8,  -8,  -8,   9,  -8,
)
_MG_QUEEN = (
    7,  20,  36,  34,  34,  36,  20,   7,
    10,  -5,  24,  -7,  -7,  24,  -5,  10,
    20,  15,  32,  17,  17,  32,  15,  20,
    -14, -12,  -4,  -7,  -7,  -4, -12, -14,
    -9,  -9,  -8,  -9,  -9,  -8,  -9,  -9,
    -5,   8,  -7,  -2,  -2,  -7,   8,  -5,
    -12,  -7,   7,   9,   9,   7,  -7, -12,
    -20, -22, -14,   5,   5, -14, -22, -20,
)
_EG_QUEEN = (
    2,  12,  19,  26,  26,  19,  12,   2,
    -9,  22,  27,  49,  49,  27,  22,  -9,
    -6,  12,  25,  47,  47,  25,  12,  -6,
    16,  40,  34,  50,  50,  34,  40,  16,
    2,  34,  25,  39,  39,  25,  34,   2,
    -7, -10,  15,  11,  11,  15, -10,  -7,
    -26, -30, -27, -17, -17, -27, -30, -26,
    -37, -26, -27, -27, -27, -27, -26, -37,
)
_MG_KING = (
    -71, -48, -47, -59, -59, -47, -48, -71,
    -47, -35, -36, -48, -48, -36, -35, -47,
    -23, -12, -23, -36, -36, -23, -12, -23,
    -24, -24, -30, -41, -41, -30, -24, -24,
    -37, -19, -37, -48, -48, -37, -19, -37,
    -20, -14, -27, -49, -49, -27, -14, -20,
    11,  16,  -5, -44, -44,  -5,  16,  11,
    -4,  28,  -2, -21, -21,  -2,  28,  -4,
)
_EG_KING = (
    -72, -37, -19, -17, -17, -19, -37, -72,
    -14,  16,  14,  16,  16,  14,  16, -14,
    9,  16,  30,  27,  27,  30,  16,   9,
    -9,  18,  25,  33,  33,  25,  18,  -9,
    -20,  -5,  22,  27,  27,  22,  -5, -20,
    -16,   2,   7,  20,  20,   7,   2, -16,
    -20,  -5,   8,   8,   8,   8,  -5, -20,
    -44, -30, -23,  -7,  -7, -23, -30, -44,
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
BEHIND_FILE_MASKS = [[0] * 64, [0] * 64]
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

PASSED_MG = (0, 8, 14, 24, 44, 82, 138, 0)
PASSED_EG = (0, 14, 26, 48, 86, 132, 210, 0)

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


def _tt_store(key: int, depth: int, flag: int, score: int, move: chess.Move | None, ply: int) -> None:
    idx = key & TT_MASK
    old_key = _tt_key[idx]
    if (
        old_key == 0
        or (old_key == key and (depth >= _tt_depth[idx] or flag == TT_EXACT))
        or _tt_age[idx] != _tt_generation
        or depth >= _tt_depth[idx]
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
def _evaluate_standard(board: chess.Board) -> int:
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
    w_kzone = KING_ZONE[wk_sq]
    b_kzone = KING_ZONE[bk_sq]

    mg = 0
    eg = 0
    phase = 0

    w_pst_p_mg, w_pst_p_eg = PST_MAT_MG[1][1], PST_MAT_EG[1][1]
    b_pst_p_mg, b_pst_p_eg = PST_MAT_MG[1][0], PST_MAT_EG[1][0]

    # --- Pawns & Pawn Threats ---
    w_pawn_att = (((w_pawns << 7) & ~chess.BB_FILE_H) | ((w_pawns << 9) & ~chess.BB_FILE_A)) & chess.BB_ALL
    b_pawn_att = ((b_pawns >> 7) & ~chess.BB_FILE_A) | ((b_pawns >> 9) & ~chess.BB_FILE_H)

    w_threats = (w_pawn_att & (b_occ ^ b_pawns ^ bk_bb)).bit_count()
    b_threats = (b_pawn_att & (w_occ ^ w_pawns ^ wk_bb)).bit_count()
    mg += (w_threats - b_threats) * 58
    eg += (w_threats - b_threats) * 14

    wp = w_pawns
    while wp:
        lsb = wp & -wp
        sq = lsb.bit_length() - 1
        wp ^= lsb
        mg += w_pst_p_mg[sq]
        eg += w_pst_p_eg[sq]
        f = sq & 7
        r = sq >> 3
        if not (PASSED_MASKS[1][sq] & b_pawns):
            mg += PASSED_MG[r]
            eg += PASSED_EG[r]
            if not (chess.BB_FILES[f] & occ & ~((1 << (sq + 1)) - 1)):
                eg += 12
                if r == 6:
                    mg += 55
                    eg += 105
            if r >= 4:
                k_diff = CHEBY_DIST[sq][bk_sq] - CHEBY_DIST[sq][wk_sq]
                mg += k_diff * 15
                eg += k_diff * 15
            if r >= 3:
                behind = BEHIND_FILE_MASKS[1][sq]
                if behind & wr_all:
                    mg += 10
                    eg += 18
                if behind & br_all:
                    eg -= 14
        if not (ADJ_FILE_MASKS[f] & w_pawns):
            mg -= 4
            eg -= 17
        if (FILE_MASKS[f] & w_pawns) ^ lsb:
            mg -= 9
            eg -= 13
        if chess.BB_PAWN_ATTACKS[chess.BLACK][sq] & w_pawns:
            mg += 9
            eg += 9

    bp = b_pawns
    while bp:
        lsb = bp & -bp
        sq = lsb.bit_length() - 1
        bp ^= lsb
        mg -= b_pst_p_mg[sq]
        eg -= b_pst_p_eg[sq]
        f = sq & 7
        r = 7 - (sq >> 3)
        if not (PASSED_MASKS[0][sq] & w_pawns):
            mg -= PASSED_MG[r]
            eg -= PASSED_EG[r]
            if not (chess.BB_FILES[f] & occ & ((1 << sq) - 1)):
                eg -= 12
                if r == 6:
                    mg -= 55
                    eg -= 105
            if r >= 4:
                k_diff = CHEBY_DIST[sq][wk_sq] - CHEBY_DIST[sq][bk_sq]
                mg -= k_diff * 15
                eg -= k_diff * 15
            if r >= 3:
                behind = BEHIND_FILE_MASKS[0][sq]
                if behind & br_all:
                    mg -= 10
                    eg -= 18
                if behind & wr_all:
                    eg += 14
        if not (ADJ_FILE_MASKS[f] & b_pawns):
            mg += 4
            eg += 17
        if (FILE_MASKS[f] & b_pawns) ^ lsb:
            mg += 9
            eg += 13
        if chess.BB_PAWN_ATTACKS[chess.WHITE][sq] & b_pawns:
            mg -= 9
            eg -= 9

    w_att_units = w_att_cnt = 0
    w_q_att = False
    b_att_units = b_att_cnt = 0
    b_q_att = False

    # --- Knights ---
    w_pst_n_mg, w_pst_n_eg = PST_MAT_MG[2][1], PST_MAT_EG[2][1]
    b_pst_n_mg, b_pst_n_eg = PST_MAT_MG[2][0], PST_MAT_EG[2][0]

    wn = knights & w_occ
    while wn:
        lsb = wn & -wn
        sq = lsb.bit_length() - 1
        wn ^= lsb
        phase += 1
        mg += w_pst_n_mg[sq]
        eg += w_pst_n_eg[sq]
        att = chess.BB_KNIGHT_ATTACKS[sq]
        mob = (att & ~w_occ & ~b_pawn_att).bit_count()
        mg += (mob - 4) * 5
        eg += (mob - 4) * 2
        if att & b_majors:
            t_cnt = (att & b_majors).bit_count()
            mg += t_cnt * 42
            eg += t_cnt * 16
        if (sq >> 3) >= 3 and not (OUTPOST_MASKS[1][sq] & b_pawns):
            if chess.BB_PAWN_ATTACKS[chess.BLACK][sq] & w_pawns:
                mg += 26
                eg += 15
        if att & b_kzone:
            w_att_units += 2
            w_att_cnt += 1

    bn = knights & b_occ
    while bn:
        lsb = bn & -bn
        sq = lsb.bit_length() - 1
        bn ^= lsb
        phase += 1
        mg -= b_pst_n_mg[sq]
        eg -= b_pst_n_eg[sq]
        att = chess.BB_KNIGHT_ATTACKS[sq]
        mob = (att & ~b_occ & ~w_pawn_att).bit_count()
        mg -= (mob - 4) * 5
        eg -= (mob - 4) * 2
        if att & w_majors:
            t_cnt = (att & w_majors).bit_count()
            mg -= t_cnt * 42
            eg -= t_cnt * 16
        if (sq >> 3) <= 4 and not (OUTPOST_MASKS[0][sq] & w_pawns):
            if chess.BB_PAWN_ATTACKS[chess.WHITE][sq] & b_pawns:
                mg -= 26
                eg -= 15
        if att & w_kzone:
            b_att_units += 2
            b_att_cnt += 1

    # --- Bishops ---
    w_pst_b_mg, w_pst_b_eg = PST_MAT_MG[3][1], PST_MAT_EG[3][1]
    b_pst_b_mg, b_pst_b_eg = PST_MAT_MG[3][0], PST_MAT_EG[3][0]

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
        att = chess.BB_DIAG_ATTACKS[sq][occ & chess.BB_DIAG_MASKS[sq]]
        mob = (att & ~w_occ & ~b_pawn_att).bit_count()
        mg += (mob - 6) * 9
        eg += (mob - 6) * 3
        if att & b_majors:
            t_cnt = (att & b_majors).bit_count()
            mg += t_cnt * 42
            eg += t_cnt * 16
        sq_mask = chess.BB_LIGHT_SQUARES if (lsb & chess.BB_LIGHT_SQUARES) else chess.BB_DARK_SQUARES
        eg -= (w_pawns & sq_mask).bit_count() * 5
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
        att = chess.BB_DIAG_ATTACKS[sq][occ & chess.BB_DIAG_MASKS[sq]]
        mob = (att & ~b_occ & ~w_pawn_att).bit_count()
        mg -= (mob - 6) * 9
        eg -= (mob - 6) * 3
        if att & w_majors:
            t_cnt = (att & w_majors).bit_count()
            mg -= t_cnt * 42
            eg -= t_cnt * 16
        sq_mask = chess.BB_LIGHT_SQUARES if (lsb & chess.BB_LIGHT_SQUARES) else chess.BB_DARK_SQUARES
        eg += (b_pawns & sq_mask).bit_count() * 5
        if att & w_kzone:
            b_att_units += 2
            b_att_cnt += 1

    # --- Rooks ---
    w_pst_r_mg, w_pst_r_eg = PST_MAT_MG[4][1], PST_MAT_EG[4][1]
    b_pst_r_mg, b_pst_r_eg = PST_MAT_MG[4][0], PST_MAT_EG[4][0]

    wr = wr_all
    while wr:
        lsb = wr & -wr
        sq = lsb.bit_length() - 1
        wr ^= lsb
        phase += 2
        mg += w_pst_r_mg[sq]
        eg += w_pst_r_eg[sq]
        fmask = FILE_MASKS[sq & 7]
        if not (fmask & w_pawns):
            if not (fmask & b_pawns):
                mg += 28
                eg += 14
            else:
                mg += 8
                eg += 24
        if (sq >> 3) == 6:
            mg += 14
            eg += 22
        att = (
            chess.BB_FILE_ATTACKS[sq][occ & chess.BB_FILE_MASKS[sq]]
            | chess.BB_RANK_ATTACKS[sq][occ & chess.BB_RANK_MASKS[sq]]
        )
        mob = (att & ~w_occ & ~b_pawn_att).bit_count()
        mg += (mob - 7) * 6
        eg += (mob - 7) * 2
        if att & wr_all:
            mg += 14
        if att & b_kzone:
            w_att_units += 3
            w_att_cnt += 1
        if CHEBY_DIST[sq][bk_sq] <= 3:
            mg += (4 - CHEBY_DIST[sq][bk_sq]) * 18

    br = br_all
    while br:
        lsb = br & -br
        sq = lsb.bit_length() - 1
        br ^= lsb
        phase += 2
        mg -= b_pst_r_mg[sq]
        eg -= b_pst_r_eg[sq]
        fmask = FILE_MASKS[sq & 7]
        if not (fmask & b_pawns):
            if not (fmask & w_pawns):
                mg -= 28
                eg -= 14
            else:
                mg -= 8
                eg -= 24
        if (sq >> 3) == 1:
            mg -= 14
            eg -= 22
        att = (
            chess.BB_FILE_ATTACKS[sq][occ & chess.BB_FILE_MASKS[sq]]
            | chess.BB_RANK_ATTACKS[sq][occ & chess.BB_RANK_MASKS[sq]]
        )
        mob = (att & ~b_occ & ~w_pawn_att).bit_count()
        mg -= (mob - 7) * 6
        eg -= (mob - 7) * 2
        if att & br_all:
            mg -= 14
        if att & w_kzone:
            b_att_units += 3
            b_att_cnt += 1
        if CHEBY_DIST[sq][wk_sq] <= 3:
            mg -= (4 - CHEBY_DIST[sq][wk_sq]) * 18

    # --- Queens ---
    w_pst_q_mg, w_pst_q_eg = PST_MAT_MG[5][1], PST_MAT_EG[5][1]
    b_pst_q_mg, b_pst_q_eg = PST_MAT_MG[5][0], PST_MAT_EG[5][0]

    wq = queens & w_occ
    while wq:
        lsb = wq & -wq
        sq = lsb.bit_length() - 1
        wq ^= lsb
        phase += 4
        mg += w_pst_q_mg[sq]
        eg += w_pst_q_eg[sq]
        att = (
            chess.BB_DIAG_ATTACKS[sq][occ & chess.BB_DIAG_MASKS[sq]]
            | chess.BB_FILE_ATTACKS[sq][occ & chess.BB_FILE_MASKS[sq]]
            | chess.BB_RANK_ATTACKS[sq][occ & chess.BB_RANK_MASKS[sq]]
        )
        mob = (att & ~w_occ & ~b_pawn_att).bit_count()
        mg += (mob - 14) * 5
        eg += (mob - 14) * 1
        if att & b_kzone:
            w_att_units += 5
            w_att_cnt += 1
            w_q_att = True
        if CHEBY_DIST[sq][bk_sq] <= 3:
            mg += (4 - CHEBY_DIST[sq][bk_sq]) * 36

    bq = queens & b_occ
    while bq:
        lsb = bq & -bq
        sq = lsb.bit_length() - 1
        bq ^= lsb
        phase += 4
        mg -= b_pst_q_mg[sq]
        eg -= b_pst_q_eg[sq]
        att = (
            chess.BB_DIAG_ATTACKS[sq][occ & chess.BB_DIAG_MASKS[sq]]
            | chess.BB_FILE_ATTACKS[sq][occ & chess.BB_FILE_MASKS[sq]]
            | chess.BB_RANK_ATTACKS[sq][occ & chess.BB_RANK_MASKS[sq]]
        )
        mob = (att & ~b_occ & ~w_pawn_att).bit_count()
        mg -= (mob - 14) * 5
        eg -= (mob - 14) * 1
        if att & w_kzone:
            b_att_units += 5
            b_att_cnt += 1
            b_q_att = True
        if CHEBY_DIST[sq][wk_sq] <= 3:
            mg -= (4 - CHEBY_DIST[sq][wk_sq]) * 36

    # --- Kings & Dynamic Chess960 King Safety ---
    mg += PST_MAT_MG[6][1][wk_sq] - PST_MAT_MG[6][0][bk_sq]
    eg += PST_MAT_EG[6][1][wk_sq] - PST_MAT_EG[6][0][bk_sq]

    if queens or phase >= 8:
        w_shield = (SHIELD_MASKS[1][wk_sq] & w_pawns).bit_count()
        b_shield = (SHIELD_MASKS[0][bk_sq] & b_pawns).bit_count()
        mg += (w_shield - b_shield) * 16

        if queens:
            if w_shield < 2:
                eg -= (2 - w_shield) * 12
            if b_shield < 2:
                eg += (2 - b_shield) * 12

        wk_f = wk_sq & 7
        bk_f = bk_sq & 7
        if not (FILE_MASKS[wk_f] & w_pawns):
            mg -= 34 if not (FILE_MASKS[wk_f] & b_pawns) else 36
        if not (FILE_MASKS[bk_f] & b_pawns):
            mg += 34 if not (FILE_MASKS[bk_f] & w_pawns) else 36

        for df in (-1, 1):
            fw = wk_f + df
            if 0 <= fw < 8 and not (FILE_MASKS[fw] & w_pawns):
                mg -= 15
            fb = bk_f + df
            if 0 <= fb < 8 and not (FILE_MASKS[fb] & b_pawns):
                mg += 15

        w_storm = (STORM_MASKS[1][wk_sq] & b_pawns).bit_count()
        b_storm = (STORM_MASKS[0][bk_sq] & w_pawns).bit_count()
        mg -= (w_storm - b_storm) * 15

        if b_att_cnt >= 2 or b_q_att:
            mg -= b_att_units * 3 + (b_att_units * b_att_units * 13) // 16
        if w_att_cnt >= 2 or w_q_att:
            mg += w_att_units * 3 + (w_att_units * w_att_units * 13) // 16

    # Endgame scaling: opposite-colored bishops are drawish; otherwise apply mop-up
    if phase == 2 and wb_cnt == 1 and bb_cnt == 1:
        if bool(wb_all & chess.BB_LIGHT_SQUARES) != bool(bb_all & chess.BB_LIGHT_SQUARES):
            eg = (eg * 58) // 100
    elif phase <= 6:
        if eg > 180:
            eg += CENTER_DIST[bk_sq] * 10 + (14 - SQ_DIST[wk_sq][bk_sq]) * 5
        elif eg < -180:
            eg -= CENTER_DIST[wk_sq] * 10 + (14 - SQ_DIST[wk_sq][bk_sq]) * 5

    # Tempo bonus
    if board.turn == chess.WHITE:
        mg += 24
        eg += 12
    else:
        mg -= 24
        eg -= 12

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
        if (self.nodes & 127) == 0 and time.perf_counter() >= self.hard_deadline:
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
        scored: list[tuple[int, chess.Move]] = []

        for m in moves:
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
                        ep_sq == m.to_square and b.piece_type_at(m.from_square) == chess.PAWN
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
            scored.append((s, m))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def _order_captures(self) -> list[tuple[int, chess.Move, int]]:
        b = self.board
        is_std = self.is_standard
        scored: list[tuple[int, chess.Move, int]] = []
        for m in b.generate_legal_captures():
            if m.drop is not None:
                continue
            if is_std and m.promotion in (chess.ROOK, chess.BISHOP):
                continue
            victim = b.piece_type_at(m.to_square)
            v_val = SEE_VALUES[victim] if victim is not None else 100
            attacker = b.piece_type_at(m.from_square)
            a_val = SEE_VALUES[attacker] if attacker is not None else 100
            s = v_val * 10 - a_val
            if m.promotion:
                s += SEE_VALUES[m.promotion]
            scored.append((s, m, v_val - a_val))
        scored.sort(key=lambda item: item[0], reverse=True)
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

        if b.ply() >= 200 or b.is_fifty_moves():
            return self._draw_score()
        if not self.is_standard:
            outcome = b.outcome()
            if outcome is not None:
                if outcome.winner is None:
                    return self._draw_score()
                return (MATE_SCORE - ply) if outcome.winner == b.turn else (-MATE_SCORE + ply)

        in_check = b.is_check()
        stand_pat = -INF

        if not in_check:
            key = hash(b._transposition_key()) & 0xFFFFFFFFFFFFFFFF
            stand_pat = self._eval_cached(key)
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
        for _, move, diff in self._order_captures():
            if is_std:
                victim = b.piece_type_at(move.to_square)
                v_val = SEE_VALUES[victim] if victim is not None else 100
                promo_val = SEE_VALUES[move.promotion] - 100 if move.promotion else 0
                if stand_pat + v_val + promo_val + 200 < alpha:
                    continue
                if diff < 0 and _see(b, move) < 0:
                    continue

            b.push(move)
            try:
                score = -self._quiescence(-beta, -alpha, ply + 1, qs_ply + 1)
            finally:
                b.pop()

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

        # 1st-ply safe quiet checks in QS to spot horizon forks / mates
        if is_std and qs_ply == 0 and alpha < MATE_THRESHOLD and stand_pat + 280 >= alpha:
            for move in self._safe_quiet_checks():
                b.push(move)
                try:
                    score = -self._quiescence(-beta, -alpha, ply + 1, qs_ply + 1)
                finally:
                    b.pop()
                if score >= beta:
                    return beta
                if score > alpha:
                    alpha = score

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
            if b.ply() >= 200 or b.is_fifty_moves() or b.is_repetition(2):
                return self._draw_score()
            if self.is_standard and b.is_insufficient_material():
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
        if _tt_key[tt_idx] == key:
            tt_move = _tt_move[tt_idx]
            if ply > 0 and not is_pv and _tt_depth[tt_idx] >= depth:
                tt_flag = _tt_flag[tt_idx]
                tt_val = _score_from_tt(_tt_score[tt_idx], ply)
                if tt_flag == TT_EXACT:
                    return tt_val
                if tt_flag == TT_LOWER and tt_val >= beta:
                    return tt_val
                if tt_flag == TT_UPPER and tt_val <= alpha:
                    return tt_val

        in_check = b.is_check()
        if in_check and ply < MAX_PLY - 4:
            depth += 1

        if depth <= 0 or ply >= MAX_PLY - 1:
            return self._quiescence(alpha, beta, ply, 0)

        if tt_move is None and depth >= 4 and not in_check:
            depth -= 1

        # --- Static Eval & Improving Flag (Standard Chess960 Only) ---
        static_eval = INF
        improving = False
        if self.is_standard and not in_check:
            static_eval = self._eval_cached(key)
            if ply < MAX_PLY:
                self.eval_stack[ply] = static_eval
                if ply >= 2 and self.eval_stack[ply - 2] != INF:
                    improving = static_eval > self.eval_stack[ply - 2]
        elif ply < MAX_PLY:
            self.eval_stack[ply] = INF

        # --- Pre-Move Pruning ---
        if self.is_standard and not in_check and not is_pv:
            rfp_margin = (105 if improving else 80) * depth
            if depth <= 3 and static_eval - rfp_margin >= beta:
                return static_eval

            if depth == 1 and static_eval + 260 <= alpha:
                return self._quiescence(alpha, beta, ply, 0)

            if allow_null and depth >= 3 and static_eval >= beta and self._has_non_pawn_material(b.turn):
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
        turn_idx = int(b.turn)
        best_score = -INF
        best_move: chess.Move | None = None
        quiet_searched: list[chess.Move] = []
        tried_tt_id = -1

        if ply > 0 and tt_move is not None and b.is_legal(tt_move):
            tried_tt_id = _move_id(tt_move)
            if self.is_standard:
                tt_cap = bool((opp_occ >> tt_move.to_square) & 1) or (
                    ep_sq == tt_move.to_square and b.piece_type_at(tt_move.from_square) == chess.PAWN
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
                    and b.piece_type_at(tt_move.from_square) == chess.PAWN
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

        can_futility = self.is_standard and not is_pv and not in_check and depth <= 2 and alpha < MATE_THRESHOLD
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
                    ep_sq == move.to_square and b.piece_type_at(move.from_square) == chess.PAWN
                )
            else:
                is_cap = b.is_capture(move)
            is_quiet = (move.drop is None) and (not is_cap) and (move.promotion is None)

            if moves_tried > 0 and is_quiet and best_score > -MATE_THRESHOLD:
                if can_lmp and len(quiet_searched) >= lmp_limit:
                    may_chk = bool(((1 << move.to_square) & chk_to_mask) or ((1 << move.from_square) & chk_ray_mask))
                    if not may_chk or not b.gives_check(move):
                        continue
                if can_futility and static_eval + 140 * depth <= alpha:
                    may_chk = bool(((1 << move.to_square) & chk_to_mask) or ((1 << move.from_square) & chk_ray_mask))
                    if not may_chk or not b.gives_check(move):
                        continue

            ext = 0
            if (
                self.is_standard
                and ply < MAX_PLY - 6
                and move.promotion is None
                and (move.to_square >> 3) in (1, 6)
                and b.piece_type_at(move.from_square) == chess.PAWN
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

                best_move = cur_best_move
                prev_score = cur_best_score

                if cur_best_score <= alpha and alpha > -INF:
                    delta *= 3
                    alpha = -INF if delta > 800 else max(-INF, prev_score - delta)
                    if time.perf_counter() >= hard_deadline:
                        break
                    continue
                if cur_best_score >= beta and beta < INF:
                    delta *= 3
                    beta = INF if delta > 800 else min(INF, prev_score + delta)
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
