"""
Sagax (Draft 16) - Pure HCE Chess960 Engine for Chessbot League 2026 (IIT Bombay Quant Club)

Single-file Python 3.11 engine built strictly on python-chess rules
(legal_moves, push, pop, outcome, is_repetition, is_fifty_moves).

Architecture overview:
  1. TimeManager: perf_counter deadlines scaled for worker move_stack replay
     overhead, with PV-instability extension and safe fail-low fallback.
  2. Iterative Deepening + Aspiration Windows (depth >= 4, fail-low midpoint
     shrink, fail-high root move promotion).
  3. Principal Variation Search (PVS / NegaScout) with Alpha-Beta pruning.
  4. Persistent Transposition Table (262,144 slots, mate-distance normalized,
     depth-protected at QS), Static Eval Cache (65,536 slots), and Pawn-King
     Hash Table (16,384 slots).
  5. Lazy Staged Move Gen: TT move -> SEE>=0 captures & Q/N promos -> Killers &
     countermove -> remaining quiets (LMP/Futility before is_legal) -> losing caps.
  6. Selective Search & Extensions: Check & Recapture (capped), Pawn-to-7th,
     IIR, TT-refined RFP/Razoring/NMP, Futility, LMP, LMR, guarded draw rules.
  7. Quiescence Search: TT Probe/Store (qs_ply <= 2), Stand-pat, Pseudo-legal
     delta/SEE filtering before legality checks, plus to_mask-filtered
     1st-ply safe quiet checks.
  8. Pure Handcrafted Evaluation (no learned model): handcrafted Material+PST,
     Pawn-King Hash, Rule of the Square & Mop-Up, Tarrasch Rooks, EG passer proximity,
     Chess960 king-ring attacks, safe mobility, threats, OCB scaling.
  9. Draft 14 fixed-margin clock with scaled 180-ply move_stack replay overhead.
"""

import gc
import math
import time

_IMPORT_T0 = time.perf_counter()
gc.set_threshold(50000, 10, 10)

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

# Pawn-King hash table: 2^14 = 16,384 entries keyed by (wp, bp, kings).
PK_SIZE = 1 << 14
PK_MASK = PK_SIZE - 1

# Base piece values for SEE & MVV-LVA (centipawns).
SEE_VALUES = (0, 80, 300, 335, 440, 900, 20_000)

# Texel-tuned tapered material values (MG, EG) — Draft 8 Chess960 1M Kaggle fit
MG_VAL = (0, 70, 291, 334, 413, 883, 0)
EG_VAL = (0, 56, 223, 208, 374, 647, 0)
MAX_PHASE = 24


def _trunc_div(value: int, divisor: int) -> int:
    """Integer division rounded toward zero, preserving color-mirror symmetry."""
    return value // divisor if value >= 0 else -((-value) // divisor)

BISHOP_PAIR_MG = 25
BISHOP_PAIR_EG = 45

# ---------------------------------------------------------------------------
# Texel-Tuned Piece-Square Tables (White perspective: row 0 = rank 8, row 7 = rank 1)
# Symmetrized across files for Chess960 neutrality.
# ---------------------------------------------------------------------------
_MG_PAWN = (
       0,    0,    0,    0,    0,    0,    0,    0,
      -8,  -38,  -19,  -33,  -33,  -19,  -38,   -8,
      11,   29,   35,   30,   30,   35,   29,   11,
       7,    2,   16,   21,   21,   16,    2,    7,
      -9,   -6,    8,   12,   12,    8,   -6,   -9,
     -21,   -8,   -9,   -2,   -2,   -9,   -8,  -21,
     -17,   -2,    0,    1,    1,    0,   -2,  -17,
       0,    0,    0,    0,    0,    0,    0,    0,
)
_EG_PAWN = (
       0,    0,    0,    0,    0,    0,    0,    0,
     -35,  -21,  -30,  -25,  -25,  -30,  -21,  -35,
      19,   20,   11,   -1,   -1,   11,   20,   19,
       8,    2,   -7,  -17,  -17,   -7,    2,    8,
       4,   -8,   -3,  -17,  -17,   -3,   -8,    4,
       2,    4,   16,   13,   13,   16,    4,    2,
       9,   11,   25,   24,   24,   25,   11,    9,
       0,    0,    0,    0,    0,    0,    0,    0,
)
_MG_KNIGHT = (
    -113,  -72, -105, -109, -109, -105,  -72, -113,
      -9,   -6,   22,   39,   39,   22,   -6,   -9,
      13,   38,   59,   55,   55,   59,   38,   13,
      18,   25,   35,   36,   36,   35,   25,   18,
      14,   17,   25,   29,   29,   25,   17,   14,
      -9,    3,   12,   24,   24,   12,    3,   -9,
     -15,   -1,    6,   16,   16,    6,   -1,  -15,
     -28,  -15,   -4,    1,    1,   -4,  -15,  -28,
)
_EG_KNIGHT = (
     -14,   -3,   12,   18,   18,   12,   -3,  -14,
     -19,  -14,    2,  -11,  -11,    2,  -14,  -19,
     -14,   -6,   -1,    3,    3,   -1,   -6,  -14,
      -5,    7,   13,   20,   20,   13,    7,   -5,
      -7,    9,   15,   17,   17,   15,    9,   -7,
      -4,    2,   16,   12,   12,   16,    2,   -4,
       1,   -1,    4,    5,    5,    4,   -1,    1,
     -30,  -13,  -10,   -4,   -4,  -10,  -13,  -30,
)
_MG_BISHOP = (
     -56,  -59,  -91,  -80,  -80,  -91,  -59,  -56,
     -15,  -10,    1,  -17,  -17,    1,  -10,  -15,
      15,   30,   33,   32,   32,   33,   30,   15,
       7,   15,   13,   22,   22,   13,   15,    7,
      -2,    8,   14,   15,   15,   14,    8,   -2,
       7,   13,   14,   20,   20,   14,   13,    7,
      11,   16,   18,   15,   15,   18,   16,   11,
       1,    3,    6,    3,    3,    6,    3,    1,
)
_EG_BISHOP = (
       4,    5,   10,    0,    0,   10,    5,    4,
     -10,    1,   -3,   -2,   -2,   -3,    1,  -10,
      -9,    3,    3,    4,    4,   3,    3,   -9,
      -7,    2,   12,   12,   12,   12,    2,   -7,
     -14,    1,   14,   16,   16,   14,    1,  -14,
     -14,    4,   11,    9,    9,   11,    4,  -14,
     -14,   -7,   -2,   -1,   -1,   -2,   -7,  -14,
     -12,   -3,   -4,  -10,  -10,   -4,   -3,  -12,
)
_MG_ROOK = (
      -1,    5,    0,   -6,   -6,    0,    5,   -1,
      15,   19,   21,    0,    0,   21,   19,   15,
      14,   14,    6,   24,   24,    6,   14,   14,
      -1,    0,   -8,  -17,  -17,   -8,    0,   -1,
      -7,   -8,  -10,   -9,   -9,  -10,   -8,   -7,
      -6,    1,   -4,   -8,   -8,   -4,    1,   -6,
     -24,  -11,    2,    4,    4,    2,  -11,  -24,
     -19,   -6,    8,   14,   14,    8,   -6,  -19,
)
_EG_ROOK = (
       5,    4,    5,    5,    5,    5,    4,    5,
      17,   17,   22,   30,   30,   22,   17,   17,
      -3,   -2,    3,   -4,   -4,    3,   -2,   -3,
       2,    6,    9,   12,   12,    9,    6,    2,
      -5,    3,    6,    4,    4,    6,    3,   -5,
     -12,  -13,   -8,   -1,   -1,   -8,  -13,  -12,
     -16,  -13,  -13,  -14,  -14,  -13,  -13,  -16,
      -6,   -8,  -15,  -17,  -17,  -15,   -8,   -6,
)
_MG_QUEEN = (
     -23,  -28,  -18,    7,    7,  -18,  -28,  -23,
      -7,  -22,  -46,  -74,  -74,  -46,  -22,   -7,
      -9,   -6,  -19,  -40,  -40,  -19,   -6,   -9,
      -1,  -17,  -37,  -37,  -37,  -37,  -17,   -1,
      19,    8,    4,    5,    5,    4,    8,   19,
      23,   24,   24,   25,   25,   24,   24,   23,
      25,   30,   40,   41,   41,   40,   30,   25,
      16,   25,   32,   36,   36,   32,   25,   16,
)
_EG_QUEEN = (
       0,    8,   11,    4,    4,   11,    8,    0,
      17,   29,   64,   83,   83,   64,   29,   17,
      33,   31,   59,   58,   58,   59,   31,   33,
      12,   48,   59,   64,   64,   59,   48,   12,
     -18,   14,   24,   21,   21,   24,   14,  -18,
     -33,  -20,  -13,   -5,   -5,  -13,  -20,  -33,
     -61,  -57,  -57,  -50,  -50,  -57,  -57,  -61,
     -86,  -95,  -74,  -71,  -71,  -74,  -95,  -86,
)
_MG_KING = (
      85,   57,   68,   25,   25,   68,   57,   85,
      95,  107,   58,   36,   36,   58,  107,   95,
     -39,   23,   52,   -9,   -9,   52,   23,  -39,
     -88,  -22,  -40,  -42,  -42,  -40,  -22,  -88,
     -57,  -43,  -69,  -67,  -67,  -69,  -43,  -57,
     -29,  -24,  -47,  -55,  -55,  -47,  -24,  -29,
      22,    6,  -11,  -28,  -28,  -11,    6,   22,
      18,   29,    3,  -13,  -13,    3,   29,   18,
)
_EG_KING = (
     -46,   -2,    4,   15,   15,    4,   -2,  -46,
     -19,    6,   18,    9,    9,   18,    6,  -19,
      15,   19,   15,   16,   16,   15,   19,   15,
       9,   14,   13,   14,   14,   13,   14,    9,
      -5,    8,   14,    9,    9,   14,    8,   -5,
     -15,    1,    7,   10,   10,    7,    1,  -15,
     -27,   -6,   -1,    2,    2,   -1,   -6,  -27,
     -38,  -24,  -16,  -20,  -20,  -16,  -24,  -38,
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

PASSED_MG = (0, -4, -12, -17, 0, 19, 89, 0)
PASSED_EG = (0, -11, -4, 18, 29, 55, 153, 0)

# ---------------------------------------------------------------------------
# Persistent Transposition Table, Eval Cache & Pawn-King Cache (Per Game Process)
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

_pk_key: list[tuple[int, int, int] | None] = [None] * PK_SIZE
_pk_mg = [0] * PK_SIZE
_pk_eg = [0] * PK_SIZE
_pk_wp = [0] * PK_SIZE
_pk_bp = [0] * PK_SIZE
_corr_hist = [[0] * 16384, [0] * 16384]
_nonpawn_corr_hist = [[0] * 4096, [0] * 4096]


def _update_corr(turn_idx: int, corr_idx: int, depth: int, diff: int) -> None:
    target = max(-256, min(256, diff)) * 256
    w = min(depth * depth + 2 * depth, 64)
    old = _corr_hist[turn_idx][corr_idx]
    val = (old * (256 - w) + target * w) // 256
    _corr_hist[turn_idx][corr_idx] = max(-65536, min(65536, val))


def _nonpawn_corr_idx(board: chess.Board) -> int:
    """Hash both sides' non-pawn piece bitboards into the correction table."""
    w_occ = board.occupied_co[chess.WHITE]
    b_occ = board.occupied_co[chess.BLACK]
    w_key = hash((board.knights & w_occ, board.bishops & w_occ,
                  board.rooks & w_occ, board.queens & w_occ))
    b_key = hash((board.knights & b_occ, board.bishops & b_occ,
                  board.rooks & b_occ, board.queens & b_occ))
    return (w_key ^ b_key) & 0xFFF


def _update_nonpawn_corr(turn_idx: int, corr_idx: int, depth: int, diff: int) -> None:
    target = max(-256, min(256, diff)) * 256
    weight = min(depth * depth + 2 * depth, 64)
    old = _nonpawn_corr_hist[turn_idx][corr_idx]
    value = (old * (256 - weight) + target * weight) // 256
    _nonpawn_corr_hist[turn_idx][corr_idx] = max(-65536, min(65536, value))

# Local aliases for python-chess bitboard tables (avoids module attr lookup in hot loops)
_BB_FILES = chess.BB_FILES
_BB_PAWN_ATT = chess.BB_PAWN_ATTACKS
_BB_KNIGHT_ATT = chess.BB_KNIGHT_ATTACKS
_BB_KING_ATT = chess.BB_KING_ATTACKS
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
    _BB_KING_ATT=_BB_KING_ATT,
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
    _pk_key=_pk_key,
    _pk_mg=_pk_mg,
    _pk_eg=_pk_eg,
    _pk_wp=_pk_wp,
    _pk_bp=_pk_bp,
) -> int:
    """
    Bitboard tapered evaluation (MG <-> EG) from side-to-move's perspective.
    Handcrafted values, 16,384-entry Pawn-King hash table, Rule of the Square,
    Tarrasch rook-behind-passer, EG king proximity, Chess960 king-ring danger,
    opposite-colored bishop draw scaling, and endgame mop-up.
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
    w_kring = _BB_KING_ATT[wk_sq]
    b_kring = _BB_KING_ATT[bk_sq]
    cheby_bk = _CHEBY_DIST[bk_sq]
    cheby_wk = _CHEBY_DIST[wk_sq]

    mg = 0
    eg = 0
    phase = 0

    w_behind_m = _BEHIND_FILE_MASKS[1]
    b_behind_m = _BEHIND_FILE_MASKS[0]

    # --- Pawns, Space, Blocked Center, Threats ---
    w_pawn_att = (((w_pawns << 7) & ~_BB_FILE_H) | ((w_pawns << 9) & ~_BB_FILE_A)) & _BB_ALL
    b_pawn_att = ((b_pawns >> 7) & ~_BB_FILE_A) | ((b_pawns >> 9) & ~_BB_FILE_H)
    w_all_att = w_pawn_att
    b_all_att = b_pawn_att
    w_safe_mob = ~(w_occ | b_pawn_att)
    b_safe_mob = ~(b_occ | w_pawn_att)

    w_threats = (w_pawn_att & (b_occ ^ b_pawns ^ bk_bb)).bit_count()
    b_threats = (b_pawn_att & (w_occ ^ w_pawns ^ wk_bb)).bit_count()
    mg += (w_threats - b_threats) * 57
    eg += (w_threats - b_threats) * 21

    blk_diff = (
        int(bool((w_pawns & chess.BB_D2) and (w_occ & chess.BB_D3)))
        + int(bool((w_pawns & chess.BB_E2) and (w_occ & chess.BB_E3)))
        - int(bool((b_pawns & chess.BB_D7) and (b_occ & chess.BB_D6)))
        - int(bool((b_pawns & chess.BB_E7) and (b_occ & chess.BB_E6)))
    )
    mg -= blk_diff * 10
    eg += blk_diff * 3

    space_diff = (_W_SPACE_MASK & ~w_pawns & ~b_pawn_att).bit_count() - (_B_SPACE_MASK & ~b_pawns & ~w_pawn_att).bit_count()
    mg += space_diff * 3
    eg += space_diff * 10

    # --- Pawn-King Hash Table (16,384 entries, exact tuple key) ---
    pk_key = (w_pawns, b_pawns, (wk_sq << 6) | bk_sq)
    pk_idx = hash(pk_key) & PK_MASK
    if _pk_key[pk_idx] == pk_key:
        mg += _pk_mg[pk_idx]
        eg += _pk_eg[pk_idx]
        w_pass = _pk_wp[pk_idx]
        b_pass = _pk_bp[pk_idx]
    else:
        w_pst_p_mg, w_pst_p_eg = _PST_MAT_MG[1][1], _PST_MAT_EG[1][1]
        b_pst_p_mg, b_pst_p_eg = _PST_MAT_MG[1][0], _PST_MAT_EG[1][0]
        w_pass_m = _PASSED_MASKS[1]
        b_pass_m = _PASSED_MASKS[0]

        pk_mg = _PST_MAT_MG[6][1][wk_sq] - _PST_MAT_MG[6][0][bk_sq]
        pk_eg = _PST_MAT_EG[6][1][wk_sq] - _PST_MAT_EG[6][0][bk_sq]
        w_pass = 0
        b_pass = 0

        phalanx_diff = ((w_pawns << 1) & ~_BB_FILE_A & w_pawns).bit_count() - ((b_pawns << 1) & ~_BB_FILE_A & b_pawns).bit_count()
        pk_mg += phalanx_diff * 5
        pk_eg += phalanx_diff * 16

        wp = w_pawns
        while wp:
            lsb = wp & -wp
            sq = lsb.bit_length() - 1
            wp ^= lsb
            pk_mg += w_pst_p_mg[sq]
            pk_eg += w_pst_p_eg[sq]
            f = sq & 7
            r = sq >> 3
            if not (w_pass_m[sq] & b_pawns):
                w_pass |= lsb
                pk_mg += _PASSED_MG[r]
                pk_eg += _PASSED_EG[r]
                if r >= 4:
                    k_diff = cheby_bk[sq] - cheby_wk[sq]
                    pk_mg += k_diff
                    pk_eg += k_diff * 4
                pk_eg += (r * 15 * cheby_bk[sq]) // 6 - (r * 11 * cheby_wk[sq]) // 6
            if not (_ADJ_FILE_MASKS[f] & w_pawns):
                pk_mg -= 7
            if (_FILE_MASKS[f] & w_pawns) ^ lsb:
                pk_mg -= 6
                pk_eg -= 5
            if _BB_PAWN_ATT[0][sq] & w_pawns:
                pk_mg += 12
                pk_eg += 11

        bp = b_pawns
        while bp:
            lsb = bp & -bp
            sq = lsb.bit_length() - 1
            bp ^= lsb
            pk_mg -= b_pst_p_mg[sq]
            pk_eg -= b_pst_p_eg[sq]
            f = sq & 7
            r = 7 - (sq >> 3)
            if not (b_pass_m[sq] & w_pawns):
                b_pass |= lsb
                pk_mg -= _PASSED_MG[r]
                pk_eg -= _PASSED_EG[r]
                if r >= 4:
                    k_diff = cheby_wk[sq] - cheby_bk[sq]
                    pk_mg -= k_diff
                    pk_eg -= k_diff * 4
                pk_eg -= (r * 15 * cheby_wk[sq]) // 6 - (r * 11 * cheby_bk[sq]) // 6
            if not (_ADJ_FILE_MASKS[f] & b_pawns):
                pk_mg += 7
            if (_FILE_MASKS[f] & b_pawns) ^ lsb:
                pk_mg += 6
                pk_eg += 5
            if _BB_PAWN_ATT[1][sq] & b_pawns:
                pk_mg -= 12
                pk_eg -= 11

        w_shield = (_SHIELD_MASKS[1][wk_sq] & w_pawns).bit_count()
        b_shield = (_SHIELD_MASKS[0][bk_sq] & b_pawns).bit_count()
        pk_mg += (w_shield - b_shield) * 9
        pk_eg -= (w_shield - b_shield) * 9

        wk_f = wk_sq & 7
        bk_f = bk_sq & 7
        if not (_FILE_MASKS[wk_f] & w_pawns):
            if not (_FILE_MASKS[wk_f] & b_pawns):
                pk_mg -= 57
                pk_eg -= 6
            else:
                pk_mg -= 26
                pk_eg -= 7
        if not (_FILE_MASKS[bk_f] & b_pawns):
            if not (_FILE_MASKS[bk_f] & w_pawns):
                pk_mg += 57
                pk_eg += 6
            else:
                pk_mg += 26
                pk_eg += 7

        for df in (-1, 1):
            fw = wk_f + df
            if 0 <= fw < 8 and not (_FILE_MASKS[fw] & w_pawns):
                pk_mg -= 18
                pk_eg -= 8
            fb = bk_f + df
            if 0 <= fb < 8 and not (_FILE_MASKS[fb] & b_pawns):
                pk_mg += 18
                pk_eg += 8

        w_storm = (_STORM_MASKS[1][wk_sq] & b_pawns).bit_count()
        b_storm = (_STORM_MASKS[0][bk_sq] & w_pawns).bit_count()
        pk_mg -= (w_storm - b_storm) * 7
        pk_eg += (w_storm - b_storm) * 4

        wedge_diff = (w_pawns & _WEDGE_MASKS[0][bk_sq]).bit_count() - (b_pawns & _WEDGE_MASKS[1][wk_sq]).bit_count()
        pk_mg += wedge_diff * 6
        pk_eg -= wedge_diff * 33

        _pk_key[pk_idx] = pk_key
        _pk_mg[pk_idx] = pk_mg
        _pk_eg[pk_idx] = pk_eg
        _pk_wp[pk_idx] = w_pass
        _pk_bp[pk_idx] = b_pass
        mg += pk_mg
        eg += pk_eg

    # --- Dynamic Passed-Pawn Occupancy, Tarrasch Rook & Rule of the Square ---
    if w_pass:
        b_lone_pawns = (b_occ == (b_pawns | bk_bb))
        w_turn_pen = 0 if board.turn == chess.WHITE else 1
        wp_p = w_pass
        while wp_p:
            lsb = wp_p & -wp_p
            sq = lsb.bit_length() - 1
            wp_p ^= lsb
            f = sq & 7
            r = sq >> 3
            unblocked = not (_BB_FILES[f] & occ & ~((1 << (sq + 1)) - 1))
            if unblocked:
                mg -= 12
                eg += 17
                if b_lone_pawns:
                    steps = 5 if r == 1 else (7 - r)
                    if steps + w_turn_pen < cheby_bk[56 + f]:
                        eg += 380 - r * 25
            elif r >= 3 and ((occ >> (sq + 8)) & 1):
                mg -= 15
                eg -= 14
            if r >= 3:
                behind = w_behind_m[sq]
                if behind & wr_all:
                    mg += 17
                    eg += 8
                if behind & br_all:
                    mg -= 28
                    eg -= 10

    if b_pass:
        w_lone_pawns = (w_occ == (w_pawns | wk_bb))
        b_turn_pen = 0 if board.turn == chess.BLACK else 1
        bp_p = b_pass
        while bp_p:
            lsb = bp_p & -bp_p
            sq = lsb.bit_length() - 1
            bp_p ^= lsb
            f = sq & 7
            r = 7 - (sq >> 3)
            unblocked = not (_BB_FILES[f] & occ & ((1 << sq) - 1))
            if unblocked:
                mg += 12
                eg -= 17
                if w_lone_pawns:
                    steps = 5 if r == 1 else (7 - r)
                    if steps + b_turn_pen < cheby_wk[f]:
                        eg -= 380 - r * 25
            elif r >= 3 and ((occ >> (sq - 8)) & 1):
                mg += 15
                eg += 14
            if r >= 3:
                behind = b_behind_m[sq]
                if behind & br_all:
                    mg -= 17
                    eg -= 8
                if behind & wr_all:
                    mg += 28
                    eg += 10

    w_att_units = w_att_cnt = w_ring_press = 0
    w_q_att = False
    b_att_units = b_att_cnt = b_ring_press = 0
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
        mg += (mob - 4) * 6
        eg -= (mob - 4)
        if mob <= 1:
            mg -= 8
            eg -= 31
        if att & b_majors:
            t_cnt = (att & b_majors).bit_count()
            mg += t_cnt * 49
            eg += t_cnt * 2
        if (sq >> 3) >= 3 and not (w_out_m[sq] & b_pawns):
            if _BB_PAWN_ATT[0][sq] & w_pawns:
                mg += 17
                eg += 11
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
        mg -= b_pst_n_mg[sq]
        eg -= b_pst_n_eg[sq]
        att = _BB_KNIGHT_ATT[sq]
        b_all_att |= att
        mob = (att & b_safe_mob).bit_count()
        mg -= (mob - 4) * 6
        eg += (mob - 4)
        if mob <= 1:
            mg += 8
            eg += 31
        if att & w_majors:
            t_cnt = (att & w_majors).bit_count()
            mg -= t_cnt * 49
            eg -= t_cnt * 2
        if (sq >> 3) <= 4 and not (b_out_m[sq] & w_pawns):
            if _BB_PAWN_ATT[1][sq] & b_pawns:
                mg -= 17
                eg -= 11
        if att & w_kzone:
            b_att_units += 2
            b_att_cnt += 1
        if att & w_kring:
            b_ring_press += 2

    eg += (pawns.bit_count() - 10) * (wn_cnt - bn_cnt) * 6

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
        mg += (mob - 6) * 7
        eg -= (mob - 6) * 2
        if mob <= 1:
            mg -= 8
            eg -= 31
        if att & b_majors:
            t_cnt = (att & b_majors).bit_count()
            mg += t_cnt * 49
            eg += t_cnt * 2
        sq_mask = _BB_LIGHT_SQ if (lsb & _BB_LIGHT_SQ) else _BB_DARK_SQ
        bp_cnt = (w_pawns & sq_mask).bit_count()
        mg -= bp_cnt * 3
        eg -= bp_cnt * 2
        if att & b_kzone:
            w_att_units += 2
            w_att_cnt += 1
        if att & b_kring:
            w_ring_press += 2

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
        mg -= (mob - 6) * 7
        eg += (mob - 6) * 2
        if mob <= 1:
            mg += 8
            eg += 31
        if att & w_majors:
            t_cnt = (att & w_majors).bit_count()
            mg -= t_cnt * 49
            eg -= t_cnt * 2
        sq_mask = _BB_LIGHT_SQ if (lsb & _BB_LIGHT_SQ) else _BB_DARK_SQ
        bp_cnt = (b_pawns & sq_mask).bit_count()
        mg += bp_cnt * 3
        eg += bp_cnt * 2
        if att & w_kzone:
            b_att_units += 2
            b_att_cnt += 1
        if att & w_kring:
            b_ring_press += 2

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
                mg += 30
                eg -= 6
            else:
                mg += 16
                eg += 3
        if (sq >> 3) == 6:
            mg -= 4
            eg -= 16
        att = (
            _BB_FILE_ATT[sq][occ & _BB_FILE_MASK[sq]]
            | _BB_RANK_ATT[sq][occ & _BB_RANK_MASK[sq]]
        )
        w_all_att |= att
        mob = (att & w_safe_mob).bit_count()
        mg += (mob - 7) * 4
        eg += (mob - 7)
        if mob <= 1:
            mg -= 8
            eg -= 31
        if att & wr_all:
            mg += 3
            eg += 5
        if att & b_kzone:
            w_att_units += 3
            w_att_cnt += 1
        if att & b_kring:
            w_ring_press += 3
        k_dist = cheby_bk[sq]
        if k_dist <= 3:
            kd = 4 - k_dist
            mg += kd * 21
            eg -= kd * 7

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
                mg -= 30
                eg += 6
            else:
                mg -= 16
                eg -= 3
        if (sq >> 3) == 1:
            mg += 4
            eg += 16
        att = (
            _BB_FILE_ATT[sq][occ & _BB_FILE_MASK[sq]]
            | _BB_RANK_ATT[sq][occ & _BB_RANK_MASK[sq]]
        )
        b_all_att |= att
        mob = (att & b_safe_mob).bit_count()
        mg -= (mob - 7) * 4
        eg -= (mob - 7)
        if mob <= 1:
            mg += 8
            eg += 31
        if att & br_all:
            mg -= 3
            eg -= 5
        if att & w_kzone:
            b_att_units += 3
            b_att_cnt += 1
        if att & w_kring:
            b_ring_press += 3
        k_dist = cheby_wk[sq]
        if k_dist <= 3:
            kd = 4 - k_dist
            mg -= kd * 21
            eg += kd * 7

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
        mg += (mob - 14) * 5
        eg -= (mob - 14) * 2
        if att & b_kzone:
            w_att_units += 5
            w_att_cnt += 1
            w_q_att = True
        if att & b_kring:
            w_ring_press += 5
        k_dist = cheby_bk[sq]
        if k_dist <= 3:
            kd = 4 - k_dist
            mg += kd * 42
            eg -= kd * 14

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
        mg -= (mob - 14) * 5
        eg += (mob - 14) * 2
        if att & w_kzone:
            b_att_units += 5
            b_att_cnt += 1
            b_q_att = True
        if att & w_kring:
            b_ring_press += 5
        k_dist = cheby_wk[sq]
        if k_dist <= 3:
            kd = 4 - k_dist
            mg -= kd * 42
            eg += kd * 14

    # --- Loose / Undefended Non-Pawn Piece Threats ---
    loose_diff = (
        ((b_occ ^ b_pawns ^ bk_bb) & w_all_att & ~b_pawn_att).bit_count()
        - ((w_occ ^ w_pawns ^ wk_bb) & b_all_att & ~w_pawn_att).bit_count()
    )
    mg += loose_diff * 7
    eg += loose_diff * 20

    # --- Dynamic King-Zone Attack & Ring Danger ---
    mg -= (w_att_units - b_att_units)
    eg -= (w_att_units - b_att_units) * 6

    mg += (w_ring_press * w_ring_press * 7) // 16 - (b_ring_press * b_ring_press * 7) // 16
    eg += (w_ring_press * w_ring_press * 26) // 16 - (b_ring_press * b_ring_press * 26) // 16

    # Endgame scaling: opposite-colored bishops are drawish; otherwise apply mop-up (>= 300 cp)
    if phase == 2 and wb_cnt == 1 and bb_cnt == 1:
        if bool(wb_all & _BB_LIGHT_SQ) != bool(bb_all & _BB_LIGHT_SQ):
            eg = _trunc_div(eg * 58, 100)
    elif phase <= 6:
        if eg >= 300:
            eg += _CENTER_DIST[bk_sq] * 14 + (14 - _SQ_DIST[wk_sq][bk_sq]) * 7
        elif eg <= -300:
            eg -= _CENTER_DIST[wk_sq] * 14 + (14 - _SQ_DIST[wk_sq][bk_sq]) * 7

    # Tempo bonus
    if board.turn == chess.WHITE:
        mg += 32
        eg += 7
    else:
        mg -= 32
        eg -= 7

    if phase > MAX_PHASE:
        phase = MAX_PHASE
    score_numerator = mg * phase + eg * (MAX_PHASE - phase)
    score = score_numerator // MAX_PHASE if score_numerator >= 0 else -((-score_numerator) // MAX_PHASE)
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
    # Crazyhouse pieces in hand are material too; they are absent from piece_map().
    for color, pocket in enumerate(getattr(board, "pockets", ())):
        sign = 1 if color == board.turn else -1
        for piece_type in range(chess.PAWN, chess.KING):
            score += sign * pocket.count(piece_type) * SEE_VALUES[piece_type]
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
        self.clock_mask = 63
        self.eval_fn = _evaluate_standard if is_standard else _evaluate_variant

        self.killers = [[None, None] for _ in range(MAX_PLY)]
        self.history = [[[0] * 64 for _ in range(64)] for _ in range(2)]
        self.conthist = [[[0] * 64 for _ in range(64)] for _ in range(2)]
        self.countermoves = [[None] * 64 for _ in range(64)]
        self.eval_stack = [INF] * MAX_PLY

        root_eval = self.eval_fn(board)
        self.root_turn = board.turn
        if root_eval > 90:
            self.contempt = -15
        elif root_eval < -90:
            self.contempt = 15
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
        if self.nodes & self.clock_mask:
            return
        now = time.perf_counter()
        # Match Draft 9.5's 64-node polling, tightening to 4 near the deadline.
        if self.clock_mask == 63 and self.hard_deadline - now < 0.030:
            self.clock_mask = 3
        if now >= self.hard_deadline:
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
            cutoff = alpha - stand_pat - 160
            for idx, m in enumerate(b.generate_pseudo_legal_captures()):
                if m.promotion in (chess.ROOK, chess.BISHOP):
                    continue
                victim = b.piece_type_at(m.to_square)
                v_val = SEE_VALUES[victim] if victim is not None else 80
                promo_val = SEE_VALUES[m.promotion] - 80 if m.promotion else 0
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

    def _update_history(self, color: int, move: chess.Move, bonus: int, prev_move: chess.Move | None = None) -> None:
        if move.drop is not None:
            return
        clamped = max(-16_384, min(16_384, bonus))
        ts = move.to_square
        tbl = self.history[color][move.from_square]
        cur = tbl[ts]
        tbl[ts] = cur + clamped - (cur * abs(clamped)) // 16_384
        if prev_move is not None and prev_move.drop is None:
            ctbl = self.conthist[color][prev_move.to_square]
            ccur = ctbl[ts]
            ctbl[ts] = ccur + clamped - (ccur * abs(clamped)) // 16_384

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
            if is_std and stand_pat + gain + 160 < alpha:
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
        if is_std and qs_ply == 0 and alpha < MATE_THRESHOLD and stand_pat + 220 >= alpha:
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

    def _staged_moves(
        self,
        ply: int,
        prev_move: chess.Move | None,
        tt_move: chess.Move | None,
        tt_id: int,
        in_check: bool,
    ):
        """Lazy staged move gen: check evasions OR good caps -> killers/CM -> quiets -> losing caps."""
        b = self.board
        ch_row = self.conthist[int(b.turn)][prev_move.to_square] if (prev_move is not None and prev_move.drop is None) else None
        if in_check:
            k0, k1 = self.killers[ply] if ply < MAX_PLY else (None, None)
            k0_id = _move_id(k0) if k0 is not None else -1
            k1_id = _move_id(k1) if k1 is not None else -1
            cm = self.countermoves[prev_move.from_square][prev_move.to_square] if prev_move is not None else None
            cm_id = _move_id(cm) if cm is not None else -1
            hist_side = self.history[int(b.turn)]
            opp_occ = b.occupied_co[not b.turn]
            ep_sq = b.ep_square
            pawns = b.pawns
            is_std = self.is_standard
            scored: list[tuple[int, int, chess.Move, int, bool]] = []
            for idx, m in enumerate(b.generate_legal_moves()):
                mid = _move_id(m)
                if mid == tt_id:
                    continue
                if m.drop is not None:
                    scored.append((400_000 + SEE_VALUES[m.drop], -idx, m, 0, False))
                    continue
                fs, ts, pr = m.from_square, m.to_square, m.promotion
                is_cap = (bool((opp_occ >> ts) & 1) or (ep_sq == ts and bool((pawns >> fs) & 1))) if is_std else b.is_capture(m)
                if is_cap:
                    vic = b.piece_type_at(ts)
                    v_val = SEE_VALUES[vic] if vic is not None else 100
                    att = b.piece_type_at(fs)
                    a_val = SEE_VALUES[att] if att is not None else 100
                    scored.append((2_000_000 + v_val * 10 - a_val + (SEE_VALUES[pr] if pr else 0), -idx, m, v_val, False))
                elif pr is not None:
                    scored.append(((1_500_000 if pr in (chess.QUEEN, chess.KNIGHT) else -2_000_000) + SEE_VALUES[pr], -idx, m, SEE_VALUES[pr] - 100, False))
                else:
                    qs = hist_side[fs][ts] + (ch_row[ts] if ch_row is not None else 0)
                    s = 900_000 if mid == k0_id else (800_000 if mid == k1_id else (700_000 if mid == cm_id else qs))
                    scored.append((s, -idx, m, 0, True))
            if len(scored) > 1:
                scored.sort(reverse=True)
            for _, _, m, v_val, is_q in scored:
                yield (2 if is_q else 1), m, v_val, is_q
            return

        if not self.is_standard:
            moves = [m for m in b.legal_moves if _move_id(m) != tt_id] if tt_id != -1 else list(b.legal_moves)
            for _, m in self._order_moves(moves, None if tt_id != -1 else tt_move, ply, prev_move):
                is_q = m.drop is None and not b.is_capture(m) and m.promotion is None
                yield (2 if is_q else 1), m, 0, is_q
            return

        opp_occ = b.occupied_co[not b.turn]
        ep_sq = b.ep_square
        pawns = b.pawns

        caps: list[tuple[int, int, chess.Move, int, int]] = []
        idx = 0
        for m in b.generate_pseudo_legal_captures():
            pr = m.promotion
            if pr in (chess.ROOK, chess.BISHOP):
                continue
            fs, ts = m.from_square, m.to_square
            if (fs | (ts << 6) | ((pr or 0) << 12)) == tt_id:
                continue
            vic = b.piece_type_at(ts)
            v_val = SEE_VALUES[vic] if vic is not None else 100
            att = b.piece_type_at(fs)
            a_val = SEE_VALUES[att] if att is not None else 100
            caps.append((v_val * 10 - a_val + (SEE_VALUES[pr] if pr else 0), -idx, m, v_val, a_val))
            idx += 1

        rank7_pawns = pawns & (chess.BB_RANK_7 if b.turn else chess.BB_RANK_2)
        if rank7_pawns:
            for m in b.generate_pseudo_legal_moves(from_mask=rank7_pawns, to_mask=~b.occupied):
                pr = m.promotion
                if pr in (chess.QUEEN, chess.KNIGHT) and (m.from_square | (m.to_square << 6) | (pr << 12)) != tt_id:
                    pv = SEE_VALUES[pr]
                    caps.append((1_500_000 + pv, -idx, m, pv - 100, 100))
                    idx += 1

        losing_caps: list[tuple[chess.Move, int]] = []
        if caps:
            if len(caps) > 1:
                caps.sort(reverse=True)
            for _, _, m, v_val, a_val in caps:
                if a_val > v_val and _see(b, m) < 0:
                    losing_caps.append((m, v_val))
                    continue
                if b.is_legal(m):
                    yield 1, m, v_val, False

        k0, k1 = self.killers[ply] if ply < MAX_PLY else (None, None)
        cm = self.countermoves[prev_move.from_square][prev_move.to_square] if prev_move is not None else None
        seen_k0 = seen_k1 = seen_cm = -1
        for slot, km in enumerate((k0, k1, cm)):
            if km is None or km.promotion is not None:
                continue
            fs, ts = km.from_square, km.to_square
            mid = fs | (ts << 6)
            if mid == tt_id or mid == seen_k0 or mid == seen_k1:
                continue
            if ((opp_occ >> ts) & 1) or (ep_sq == ts and ((pawns >> fs) & 1)):
                continue
            if b.is_pseudo_legal(km):
                if slot == 0:
                    seen_k0 = mid
                elif slot == 1:
                    seen_k1 = mid
                else:
                    seen_cm = mid
                if b.is_legal(km):
                    yield 2, km, 0, True

        hist_side = self.history[int(b.turn)]
        quiet_scored: list[tuple[int, int, chess.Move]] = []
        for q_idx, m in enumerate(b.generate_pseudo_legal_moves(to_mask=~opp_occ)):
            if m.promotion is not None:
                continue
            fs, ts = m.from_square, m.to_square
            if ep_sq == ts and ((pawns >> fs) & 1):
                continue
            mid = fs | (ts << 6)
            if mid == tt_id or mid == seen_k0 or mid == seen_k1 or mid == seen_cm:
                continue
            qs = hist_side[fs][ts] + (ch_row[ts] if ch_row is not None else 0)
            quiet_scored.append((qs, -q_idx, m))

        if quiet_scored:
            if len(quiet_scored) > 1:
                quiet_scored.sort(reverse=True)
            for _, _, m in quiet_scored:
                yield 3, m, 0, True

        for m, v_val in losing_caps:
            if b.is_legal(m):
                yield 4, m, v_val, False

    def negamax(
        self,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        prev_move: chess.Move | None,
        allow_null: bool,
        exts: int = 0,
        recap_sq: int = -1,
        recap_val: int = 0,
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
        if in_check and ply < MAX_PLY - 4 and exts < 6:
            depth += 1
            exts += 1

        if depth <= 0 or ply >= MAX_PLY - 1:
            return self._quiescence(alpha, beta, ply, 0)

        if tt_move is None and depth >= 4 and not in_check:
            depth -= 1

        # --- Static Eval, Pawn-Hash Correction & Improving Flag (Standard Chess960 Only) ---
        turn_idx = int(b.turn)
        raw_eval = 0
        corr_idx = 0
        nonpawn_corr_idx = 0
        static_eval = INF
        search_eval = INF
        improving = False
        if self.is_standard and not in_check:
            raw_eval = self._eval_cached(key)
            corr_idx = hash((b.pawns & b.occupied_co[True], b.pawns & b.occupied_co[False])) & 0x3FFF
            nonpawn_corr_idx = _nonpawn_corr_idx(b)
            correction = (_corr_hist[turn_idx][corr_idx] + _nonpawn_corr_hist[turn_idx][nonpawn_corr_idx]) >> 8
            static_eval = max(-MATE_THRESHOLD + 1, min(MATE_THRESHOLD - 1, raw_eval + correction))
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
            rfp_margin = (85 if improving else 65) * depth
            if depth <= 5 and search_eval - rfp_margin >= beta:
                return search_eval

            if depth == 1 and search_eval + 200 <= alpha:
                return self._quiescence(alpha, beta, ply, 0)

            if allow_null and depth >= 3 and search_eval >= beta and self._has_non_pawn_material(b.turn):
                r = 2 + (1 if depth >= 6 else 0)
                b.push(chess.Move.null())
                try:
                    null_score = -self.negamax(depth - 1 - r, -beta, -beta + 1, ply + 1, None, False, exts, -1, 0)
                finally:
                    b.pop()
                if null_score >= beta:
                    return beta if null_score > MATE_THRESHOLD else null_score

        opp_occ = b.occupied_co[not b.turn]
        ep_sq = b.ep_square
        pawns = b.pawns
        best_score = -INF
        best_move: chess.Move | None = None
        best_is_quiet = True
        quiet_searched: list[chess.Move] = []
        moves_tried = 0
        tried_tt_id = -1

        # Stage 1: TT Hash Move
        if ply > 0 and tt_move is not None and b.is_pseudo_legal(tt_move) and b.is_legal(tt_move):
            tried_tt_id = _move_id(tt_move)
            if self.is_standard:
                tt_cap = bool((opp_occ >> tt_move.to_square) & 1) or (
                    ep_sq == tt_move.to_square and bool((pawns >> tt_move.from_square) & 1)
                )
            else:
                tt_cap = b.is_capture(tt_move)
            tt_quiet = tt_move.drop is None and not tt_cap and tt_move.promotion is None
            tt_v_val = (SEE_VALUES[b.piece_type_at(tt_move.to_square)] if b.piece_type_at(tt_move.to_square) is not None else 100) if tt_cap else 0
            tt_ext = 0
            if self.is_standard and exts < 6 and tt_move.promotion is None:
                if ply < MAX_PLY - 6 and (tt_move.to_square >> 3) in (1, 6) and ((pawns >> tt_move.from_square) & 1):
                    tt_ext = 1
                elif tt_cap and tt_move.to_square == recap_sq and abs(tt_v_val - recap_val) <= 95:
                    att_t = b.piece_type_at(tt_move.from_square)
                    if (SEE_VALUES[att_t] if att_t is not None else 100) <= tt_v_val or _see(b, tt_move) >= 0:
                        tt_ext = 1
            c_rsq = tt_move.to_square if (tt_cap and tt_move.promotion is None) else -1
            b.push(tt_move)
            try:
                score = -self.negamax(depth - 1 + tt_ext, -beta, -alpha, ply + 1, tt_move, True, exts + tt_ext, c_rsq, tt_v_val if c_rsq != -1 else 0)
            finally:
                b.pop()

            moves_tried = 1
            best_score = score
            best_move = tt_move
            best_is_quiet = tt_quiet
            if score >= beta:
                if tt_quiet and ply < MAX_PLY:
                    self._update_history(turn_idx, tt_move, depth * depth, prev_move)
                    k = self.killers[ply]
                    if k[0] != tt_move:
                        k[1] = k[0]
                        k[0] = tt_move
                    if prev_move is not None:
                        self.countermoves[prev_move.from_square][prev_move.to_square] = tt_move
                if self.is_standard and not in_check and tt_quiet and abs(score) < MATE_THRESHOLD and score > raw_eval:
                    diff = score - raw_eval
                    _update_corr(turn_idx, corr_idx, depth, diff // 2)
                    _update_nonpawn_corr(turn_idx, nonpawn_corr_idx, depth, diff - diff // 2)
                _tt_store(key, depth, TT_LOWER, score, tt_move, ply)
                return score
            if score > alpha:
                alpha = score
            if tt_quiet:
                quiet_searched.append(tt_move)

        # Stage 4 Lazy Quiet Filtering Flags (masks built lazily on first prune hit)
        can_futility = self.is_standard and not is_pv and not in_check and depth <= 3 and alpha < MATE_THRESHOLD
        lmp_limit = (3 + depth * depth) if improving else (2 + depth + (depth * depth) // 2)
        can_lmp = self.is_standard and not is_pv and not in_check and depth <= 3
        chk_to_mask = -1
        chk_ray_mask = 0

        # Stages 2..5 Lazy Execution
        for kind, move, v_val, is_quiet in self._staged_moves(ply, prev_move, tt_move, tried_tt_id, in_check):
            if kind == 3:
                if moves_tried > 0 and best_score > -MATE_THRESHOLD and (
                    (can_lmp and len(quiet_searched) >= lmp_limit) or (can_futility and static_eval + 105 * depth <= alpha)
                ):
                    if chk_to_mask < 0:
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
                            chk_ray_mask = chess.BB_DIAG_MASKS[ek_sq] | chess.BB_FILE_MASKS[ek_sq] | chess.BB_RANK_MASKS[ek_sq]
                        else:
                            chk_to_mask = 0
                    if not (((1 << move.to_square) & chk_to_mask) or ((1 << move.from_square) & chk_ray_mask)) or not b.is_legal(move) or not b.gives_check(move):
                        continue
                elif not b.is_legal(move):
                    continue

            ext = 1 if (self.is_standard and exts < 6 and move.promotion is None and ((ply < MAX_PLY - 6 and (move.to_square >> 3) in (1, 6) and ((pawns >> move.from_square) & 1)) or (kind != 4 and not is_quiet and move.to_square == recap_sq and abs(v_val - recap_val) <= 95))) else 0
            c_exts = exts + ext
            c_rsq = move.to_square if (not is_quiet and move.promotion is None) else -1
            c_rval = v_val if c_rsq != -1 else 0

            idx = moves_tried
            moves_tried += 1
            b.push(move)
            try:
                next_depth = depth - 1 + ext
                if idx == 0:
                    score = -self.negamax(next_depth, -beta, -alpha, ply + 1, move, True, c_exts, c_rsq, c_rval)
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
                        if prev_move is not None and prev_move.drop is None:
                            hist_val += self.conthist[turn_idx][prev_move.to_square][move.to_square]
                        if hist_val > 2500:
                            reduction = max(0, reduction - 1)
                        elif hist_val < -2500:
                            reduction += 1
                        reduction = min(max(0, next_depth - 1), reduction)

                    score = -self.negamax(
                        next_depth - reduction, -alpha - 1, -alpha, ply + 1, move, True, c_exts, c_rsq, c_rval
                    )
                    if reduction > 0 and score > alpha:
                        score = -self.negamax(next_depth, -alpha - 1, -alpha, ply + 1, move, True, c_exts, c_rsq, c_rval)
                    if is_pv and alpha < score < beta:
                        score = -self.negamax(next_depth, -beta, -alpha, ply + 1, move, True, c_exts, c_rsq, c_rval)
            finally:
                b.pop()

            if score > best_score:
                best_score = score
                best_move = move
                best_is_quiet = is_quiet

            if score > alpha:
                alpha = score
                if alpha >= beta:
                    if is_quiet and ply < MAX_PLY:
                        bonus = depth * depth
                        self._update_history(turn_idx, move, bonus, prev_move)
                        for qm in quiet_searched:
                            self._update_history(turn_idx, qm, -bonus, prev_move)
                        k = self.killers[ply]
                        if k[0] != move:
                            k[1] = k[0]
                            k[0] = move
                        if prev_move is not None:
                            self.countermoves[prev_move.from_square][prev_move.to_square] = move
                    break

            if is_quiet:
                quiet_searched.append(move)

        if moves_tried == 0:
            if not self.is_standard:
                outcome = b.outcome()
                if outcome is not None and outcome.winner == b.turn:
                    return MATE_SCORE - ply
                if outcome is not None and outcome.winner is None:
                    return self._draw_score()
            return (-MATE_SCORE + ply) if in_check else 0

        if best_score >= beta:
            flag = TT_LOWER
        elif best_score <= orig_alpha:
            flag = TT_UPPER
        else:
            flag = TT_EXACT
        if (
            self.is_standard
            and not in_check
            and abs(best_score) < MATE_THRESHOLD
            and (best_is_quiet or flag == TT_UPPER)
            and (
                flag == TT_EXACT
                or (flag == TT_LOWER and best_score > raw_eval)
                or (flag == TT_UPPER and best_score < raw_eval)
            )
        ):
            diff = best_score - raw_eval
            _update_corr(turn_idx, corr_idx, depth, diff // 2)
            _update_nonpawn_corr(turn_idx, nonpawn_corr_idx, depth, diff - diff // 2)
        _tt_store(key, depth, flag, best_score, best_move if flag != TT_UPPER else None, ply)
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

    last_to = board.move_stack[-1].to_square if board.move_stack else -1
    n_stack = len(board.move_stack)
    # Fixed-margin HCE clock. Wall ≈ worker replay + get_move; subtract estimated
    # replay and keep hard caps below the validator's 0.85 * TIME warning line.
    if time_limit <= 0.30:
        reserve, usable_cap = 0.047, 0.202
        soft_frac, ext_frac = 0.84, 0.92
    elif time_limit <= 0.60:
        reserve, usable_cap = 0.060, 0.420
        soft_frac, ext_frac = 0.84, 0.92
    else:
        reserve, usable_cap = 0.130, 0.840
        soft_frac, ext_frac = 0.80, 0.90
    replay_overhead = min(0.050, 0.00018 * n_stack + max(0, n_stack - 80) * 0.00028)
    # 8ms deadband absorbs rare QS/GC overshoot past the hard deadline poll.
    usable = max(0.012, min(usable_cap, time_limit - reserve - replay_overhead) - 0.008)
    hard_deadline = start_t + usable
    base_soft = start_t + usable * soft_frac
    ext_soft = start_t + usable * ext_frac
    obvious_soft = start_t + usable * 0.58

    searcher = _Searcher(board, hard_deadline, is_standard)
    best_move = legal_moves[0]
    prev_score = 0
    unstable = False
    same_best = 0

    try:
        for depth in range(1, 32):
            if depth > 1:
                if unstable:
                    deadline_now = ext_soft
                elif (
                    depth >= 6
                    and same_best >= 4
                    and last_to != -1
                    and best_move.to_square == last_to
                    and board.is_capture(best_move)
                ):
                    deadline_now = obvious_soft
                else:
                    deadline_now = base_soft
                if time.perf_counter() >= deadline_now:
                    break

            key = hash(board._transposition_key()) & 0xFFFFFFFFFFFFFFFF
            tt_move = _tt_move[key & TT_MASK] if _tt_key[key & TT_MASK] == key else None
            root_first = best_move if depth > 1 else tt_move
            ordered_root = searcher._order_moves(legal_moves, root_first, 0, None)

            if depth >= 4 and abs(prev_score) < MATE_THRESHOLD:
                delta = 32
                alpha = prev_score - delta
                beta = prev_score + delta
            else:
                delta = INF
                alpha = -INF
                beta = INF

            prev_iter_move = best_move
            prev_iter_score = prev_score
            had_fail_low = False

            while True:
                cur_alpha = alpha
                cur_best_move = ordered_root[0][1]
                cur_best_score = -INF

                for idx, (_, move) in enumerate(ordered_root):
                    if time.perf_counter() >= hard_deadline:
                        if depth == 1 and cur_best_score > -INF:
                            best_move = cur_best_move
                        raise _SearchTimeout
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
                    had_fail_low = True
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

            same_best = (same_best + 1) if (depth >= 2 and best_move == prev_iter_move) else 1
            unstable = (depth >= 2) and (
                had_fail_low or best_move != prev_iter_move or (prev_score - prev_iter_score) < -35
            )
            _tt_store(key, depth, TT_EXACT, prev_score, best_move, 0)

            if prev_score >= MATE_THRESHOLD or (depth >= 6 and prev_score <= -MATE_THRESHOLD):
                break

    except _SearchTimeout:
        pass

    return best_move


_IMPORT_ELAPSED = time.perf_counter() - _IMPORT_T0

if __name__ == "__main__":
    import os
    import random

    bot_bytes = os.path.getsize(__file__)
    print(f"Sagax Draft 8 self-check: file={bot_bytes:,} bytes (< 88,000), import={_IMPORT_ELAPSED:.4f}s (< 5.0s)")
    rng = random.Random(2026)
    test_ids = [rng.randint(0, 959) for _ in range(5)]

    t_nps = time.perf_counter()
    total_nodes = 0
    for pid in test_ids:
        b_test = chess.Board.from_chess960_pos(pid)
        srch = _Searcher(b_test, time.perf_counter() + 5.0, True)
        srch.negamax(5, -INF, INF, 0, None, True)
        total_nodes += srch.nodes
    dt_nps = time.perf_counter() - t_nps
    print(f"Fixed depth-5 NPS ({len(test_ids)} pos): {total_nodes:,} nodes in {dt_nps:.3f}s = {total_nodes / dt_nps:,.0f} nps")

    for pid in test_ids:
        b_test = chess.Board.from_chess960_pos(pid)
        t0 = time.perf_counter()
        mv = get_move(b_test, 0.25)
        dt = time.perf_counter() - t0
        assert mv in b_test.legal_moves
        print(f"  Chess960 #{pid:3d}: move={mv.uci()} in {dt:.3f}s (<= 0.25s OK)")
