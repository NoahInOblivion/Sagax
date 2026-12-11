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
import subprocess
import sys

import chess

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
        self.process = subprocess.Popen(
            [find_stockfish()], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        atexit.register(self.close)
        self._send("uci")
        uci_lines = self._read_until("uciok")
        options = {line.split(" name ", 1)[1].split(" type ", 1)[0]
                   for line in uci_lines if line.startswith("option name ") and " type " in line}
        config = {k: v for k, v in (("Threads", 1), ("Hash", 16)) if k in options}
        if elo is not None:
            lo, hi = 0, 10000
            for line in uci_lines:
                if line.startswith("option name UCI_Elo "):
                    fields = line.split()
                    if "min" in fields:
                        lo = int(fields[fields.index("min") + 1])
                    if "max" in fields:
                        hi = int(fields[fields.index("max") + 1])
                    break
            used = max(lo, min(hi, elo))
            if used != elo:
                print(f"[practice] this Stockfish supports Elo {lo}-{hi}; using {used} instead of {elo}",
                      file=sys.stderr)
            if "UCI_LimitStrength" in options:
                config["UCI_LimitStrength"] = True
            if "UCI_Elo" in options:
                config["UCI_Elo"] = used
        elif skill is not None:
            if "Skill Level" in options:
                config["Skill Level"] = skill
        for name, value in config.items():
            self._send(f"setoption name {name} value {str(value).lower() if isinstance(value, bool) else value}")
        self._send("isready")
        self._read_until("readyok")

    def _send(self, command):
        if self.process.poll() is not None or self.process.stdin is None:
            raise RuntimeError("Stockfish process is not running")
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def _read_until(self, token):
        lines = []
        if self.process.stdout is None:
            raise RuntimeError("Stockfish stdout is unavailable")
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("Stockfish exited before replying to UCI command")
            line = line.strip()
            lines.append(line)
            if line == token:
                return lines

    def move(self, board, time_limit):
        if type(board) is not chess.Board:
            raise RuntimeError("Stockfish practice bots only play normal Chess960 rules. "
                               "For rule variants, practise against level1 / level2.")
        chess960 = bool(board.chess960)
        self._send(f"setoption name UCI_Chess960 value {str(chess960).lower()}")
        self._send("position fen " + board.fen(shredder=chess960))
        self._send(f"go movetime {max(20, int(time_limit * 500))}")
        lines = self._read_until_bestmove()
        move = lines.split()[1]
        if move == "(none)" or move == "0000":
            raise RuntimeError("Stockfish returned no move in a non-terminal position")
        return board.parse_uci(move)

    def _read_until_bestmove(self):
        if self.process.stdout is None:
            raise RuntimeError("Stockfish stdout is unavailable")
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("Stockfish exited before returning a move")
            line = line.strip()
            if line.startswith("bestmove "):
                return line

    def close(self):
        try:
            if self.process.poll() is None:
                if self.process.stdin is not None:
                    self.process.stdin.write("quit\n")
                    self.process.stdin.flush()
                self.process.wait(timeout=1)
        except Exception:
            if self.process.poll() is None:
                self.process.terminate()
