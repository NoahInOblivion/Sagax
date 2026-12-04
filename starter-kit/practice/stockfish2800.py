"""Practice opponent: Stockfish, about 2800 Elo (good luck). Needs Stockfish installed (see _stockfish.py).
PRACTICE ONLY: engines are not allowed in submissions."""

from _stockfish import StockfishBot

_bot = StockfishBot(elo=2800)


def get_move(board, time_limit):
    return _bot.move(board, time_limit)
