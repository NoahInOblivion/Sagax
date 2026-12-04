"""
House bot, Level 1 (Pawn).

Looks one move ahead for material, but makes a random move 25% of the time.
In Round 1, every bot plays 2 games against this level (1 point per win).
"""

import random

import chess

VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def _material(board, color):
    return sum(VALUES[p.piece_type] * (1 if p.color == color else -1) for p in board.piece_map().values())


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    moves = list(board.legal_moves)
    if random.random() < 0.25:
        return random.choice(moves)

    me = board.turn
    best, best_score = [], None
    for move in moves:
        board.push(move)
        score = 10**6 if board.is_checkmate() else _material(board, me)
        board.pop()
        if best_score is None or score > best_score:
            best, best_score = [move], score
        elif score == best_score:
            best.append(move)
    return random.choice(best)
