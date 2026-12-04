"""
House bot, Level 2 (Knight).

Minimax with alpha-beta pruning, 2 moves deep (its move + your reply),
scoring positions by material only. It stops early if time runs short.
In Round 1, every bot plays 2 games against this level (2 points per win).

Levels 3 (Rook) and 4 (Queen) are stronger and are not included in the kit.
"""

import random
import time

import chess

VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
MATE = 100_000


class _OutOfTime(Exception):
    pass


def _evaluate(board):
    """Material from the point of view of the side to move."""
    outcome = board.outcome()
    if outcome:
        if outcome.winner is None:
            return 0
        return MATE if outcome.winner == board.turn else -MATE
    return sum(VALUES[p.piece_type] * (1 if p.color == board.turn else -1) for p in board.piece_map().values())


def _ordered(board):
    """Captures first: they are the moves most likely to cause a cut-off."""
    return sorted(board.legal_moves, key=lambda m: not board.is_capture(m))


def _negamax(board, depth, alpha, beta, deadline):
    if time.perf_counter() > deadline:
        raise _OutOfTime
    if depth == 0 or board.is_game_over():
        return _evaluate(board)
    best = -10 * MATE
    for move in _ordered(board):
        board.push(move)
        try:
            score = -_negamax(board, depth - 1, -beta, -alpha, deadline)
        finally:
            board.pop()                       # always undo, even when time runs out
        best = max(best, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    deadline = time.perf_counter() + time_limit * 0.7
    moves = list(board.legal_moves)
    random.shuffle(moves)                     # vary play between games
    best_move, best_score = moves[0], -10 * MATE
    try:
        for move in moves:
            board.push(move)
            try:
                score = -_negamax(board, 1, -10 * MATE, -best_score, deadline)
            finally:
                board.pop()
            if score > best_score:
                best_move, best_score = move, score
    except _OutOfTime:
        pass                                  # return the best move found so far
    return best_move
