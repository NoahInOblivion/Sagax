"""The simplest valid bot: plays a random legal move."""

import random

import chess


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    return random.choice(list(board.legal_moves))
