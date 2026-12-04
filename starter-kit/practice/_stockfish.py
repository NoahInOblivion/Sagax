"""
Stockfish practice opponents: shared helper.

PRACTICE ONLY. Stockfish (and any other engine) is NOT allowed inside your
submission: the arena has no Stockfish, and the code check rejects chess.engine.

Needs Stockfish installed on your computer:
  Linux:    sudo apt install stockfish
  Mac:      brew install stockfish
  Windows:  download from https://stockfishchess.org/download/ and run
            play_local.py with --stockfish "C:\\path\\to\\stockfish.exe"

Ratings are approximate: Stockfish calibrates them against other engines at a
longer time control, in normal chess, not at a fraction of a second per move in Chess960.
"""

import atexit
import os
import shutil
import sys

import chess
import chess.engine

COMMON_PATHS = ["/usr/games/stockfish", "/usr/local/bin/stockfish", "/opt/homebrew/bin/stockfish",
                "/usr/bin/stockfish"]


def find_stockfish():
    path = os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish") or shutil.which("stockfish.exe")
    if not path:
        path = next((p for p in COMMON_PATHS if os.path.isfile(p)), None)
    if not path or not os.path.isfile(path):
        raise RuntimeError(
            "Stockfish not found. Install it (Linux: sudo apt install stockfish, Mac: brew install stockfish, "
            "Windows: stockfishchess.org/download) or give its location with --stockfish PATH")
    return path


class StockfishBot:
    def __init__(self, elo=None, skill=None):
        self.engine = chess.engine.SimpleEngine.popen_uci(find_stockfish())
        atexit.register(self.close)
        opts = self.engine.options
        config = {k: v for k, v in (("Threads", 1), ("Hash", 16)) if k in opts}
        if elo is not None:
            lo, hi = opts["UCI_Elo"].min, opts["UCI_Elo"].max
            used = max(lo, min(hi, elo))
            if used != elo:
                print(f"[practice] this Stockfish supports Elo {lo}-{hi}; using {used} instead of {elo}",
                      file=sys.stderr)
            config.update({"UCI_LimitStrength": True, "UCI_Elo": used})
        elif skill is not None:
            config["Skill Level"] = skill
        self.engine.configure(config)

    def move(self, board, time_limit):
        if type(board) is not chess.Board:
            raise RuntimeError("Stockfish practice bots only play normal Chess960 rules. "
                               "For rule variants, practise against level1 / level2.")
        return self.engine.play(board, chess.engine.Limit(time=max(0.02, time_limit * 0.5))).move

    def close(self):
        try:
            self.engine.quit()
        except Exception:
            pass
