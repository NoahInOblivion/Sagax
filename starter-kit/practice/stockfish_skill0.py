"""Practice opponent: Stockfish, Skill Level 0 (the weakest Stockfish setting; no real rating). Needs Stockfish installed (see _stockfish.py).
PRACTICE ONLY: engines are not allowed in submissions."""

from _stockfish import StockfishBot

_bot = StockfishBot(skill=0)


def get_move(board, time_limit):
    return _bot.move(board, time_limit)
