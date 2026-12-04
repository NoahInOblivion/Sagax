"""
A greedy bot: looks ONE move ahead.

For every legal move it plays the move on the board, scores the resulting
position by material, then takes the move back. It picks the best score,
and always takes a checkmate if one is available.

Its weakness: it never looks at what the opponent can do next, so it will
happily grab a pawn and lose its queen. Fixing that is your job: look up
minimax and alpha-beta pruning.
"""

import random

import chess

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def material(board: chess.Board, color: chess.Color) -> int:
    """My material minus the opponent's material."""
    score = 0
    for piece in board.piece_map().values():
        value = PIECE_VALUES[piece.piece_type]
        score += value if piece.color == color else -value
    return score


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    me = board.turn
    best_score, best_moves = None, []

    for move in board.legal_moves:
        board.push(move)                     # try the move
        if board.is_checkmate():
            board.pop()
            return move                      # mate in one: take it
        score = material(board, me)
        board.pop()                          # take it back

        if best_score is None or score > best_score:
            best_score, best_moves = score, [move]
        elif score == best_score:
            best_moves.append(move)

    return random.choice(best_moves)         # random among equally good moves
