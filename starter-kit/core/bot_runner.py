"""
Runs a bot in its own process and asks it for moves, with a hard time limit.

Why a separate process?
  * A bot that crashes, hangs or loops forever can't take the referee down.
  * When time is up we simply kill the process, so there is no way around the clock.
  * Each bot has its own memory, so bots can't interfere with each other.

The clock is measured HERE, from the moment the request is sent until the
answer arrives, so it can't be faked by the bot.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from . import config

WORKER = Path(__file__).with_name("worker.py")


class BotFailure(Exception):
    """The bot loses the game. `reason` is one of: load, timeout, crash, invalid."""

    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason
        self.message = message


@dataclass
class MoveResult:
    uci: str
    seconds: float


def resolve_bot_file(path):
    """Accepts a bot folder (containing bot.py) or a .py file."""
    p = Path(path).resolve()
    if p.is_dir():
        p = p / "bot.py"
    if not p.is_file():
        raise FileNotFoundError(f"No bot found at {path} (expected a folder with bot.py, or a .py file)")
    return p


class BotProcess:
    def __init__(self, path, name=None, stderr=None):
        self.file = resolve_bot_file(path)
        self.name = name or (self.file.parent.name if self.file.name == "bot.py" else self.file.stem)
        self._stderr = stderr          # None = show the bot's prints/errors in this terminal
        self.proc = None
        self._lines = queue.Queue()

    # -- lifecycle ---------------------------------------------------------
    def start(self):
        """Start the process and wait (up to IMPORT_TIMEOUT) for bot.py to import."""
        self._lines = queue.Queue()    # fresh queue for each game
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.proc = subprocess.Popen(
            [sys.executable, str(WORKER), str(self.file)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
            text=True, encoding="utf-8", bufsize=1, env=env,
        )
        threading.Thread(target=self._read_stdout, daemon=True).start()
        msg = self._receive(config.IMPORT_TIMEOUT, what="import bot.py")
        if msg.get("type") != "ready":
            raise BotFailure("load", msg.get("message", "bot failed to start"))

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps({"type": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=1)
            except Exception:
                pass
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
        if self.proc and self.proc.stdin and not self.proc.stdin.closed:
            try:
                self.proc.stdin.close()
            except OSError:
                pass

    # -- asking for a move -------------------------------------------------
    def request_move(self, start_fen, moves, time_limit, variant="standard"):
        request = {"type": "move", "start_fen": start_fen, "moves": moves,
                   "variant": variant, "time_limit": time_limit}
        t0 = time.perf_counter()
        try:
            self.proc.stdin.write(json.dumps(request) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            raise BotFailure("crash", "bot process has exited")
        msg = self._receive(time_limit + config.TIME_TOLERANCE, what="move")
        elapsed = time.perf_counter() - t0
        if msg.get("type") == "error":
            raise BotFailure("crash" if "crashed" in msg["message"] else "invalid", msg["message"])
        return MoveResult(msg["uci"], elapsed)

    # -- internals -------------------------------------------------------
    def _read_stdout(self):
        try:
            for line in self.proc.stdout:
                self._lines.put(line)
        except (OSError, ValueError):
            pass
        finally:
            self._lines.put(None)      # process ended
            try:
                self.proc.stdout.close()
            except OSError:
                pass

    def _receive(self, timeout, what):
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            self.proc.kill()
            raise BotFailure("timeout" if what == "move" else "load",
                             f"no {what} within {timeout:.2f}s" if what == "move"
                             else f"bot.py took longer than {timeout:.0f}s to import")
        if line is None:
            code = self.proc.wait()
            raise BotFailure("crash" if what == "move" else "load",
                             f"bot process exited unexpectedly (exit code {code})")
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            raise BotFailure("crash", f"unreadable message from bot: {line[:200]!r}")


class HumanPlayer:
    """Lets you play against a bot in the terminal (no time limit for humans)."""

    name = "You"

    def start(self):
        pass

    def close(self):
        pass

    def request_move(self, start_fen, moves, time_limit, variant="standard"):
        import chess
        from .positions import board_class
        board = board_class(variant)(start_fen, chess960=True)
        for m in moves:
            board.push_uci(m)
        print("\n" + board.unicode(borders=True, empty_square="·", orientation=board.turn))
        while True:
            text = input(f"Your move ({'White' if board.turn else 'Black'}), e.g. e4 / Nf3 / e2e4: ").strip()
            try:
                return MoveResult(board.parse_san(text).uci(), 0.0)
            except ValueError:
                try:
                    mv = chess.Move.from_uci(text)
                    if mv in board.legal_moves:
                        return MoveResult(mv.uci(), 0.0)
                except ValueError:
                    pass
            print("  Not a legal move here. Legal moves:", " ".join(board.san(m) for m in board.legal_moves))
