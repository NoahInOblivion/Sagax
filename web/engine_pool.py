"""
Bounded BotProcess worker pool for concurrent web arena sessions.
Prevents concurrent requests from sharing sagax/bot.py module globals
and caps total engine RAM usage on small hosts.
"""

import os
import queue
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KIT = ROOT / "starter-kit"
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))

from core.bot_runner import BotFailure, BotProcess, MoveResult  # noqa: E402


class EnginePool:
    """Thread-safe bounded pool of persistent BotProcess workers."""

    def __init__(self, bot_path: Path | None = None, size: int | None = None):
        self.bot_path = bot_path or (ROOT / "sagax" / "bot.py")
        self.size = max(1, int(size or os.environ.get("SAGAX_WORKERS") or 2))
        self._pool: queue.Queue[BotProcess] = queue.Queue()
        for idx in range(self.size):
            self._pool.put(self._spawn(idx))

    def _spawn(self, idx: int = 0) -> BotProcess:
        proc = BotProcess(self.bot_path, name=f"sagax-{idx}", stderr=open(os.devnull, "w"))
        proc.start()
        return proc

    def request_move(self, start_fen: str, moves: list[str], time_limit: float) -> MoveResult:
        proc = self._pool.get()
        try:
            return proc.request_move(start_fen, moves, time_limit, variant="standard")
        except BotFailure:
            try:
                proc.close()
            except Exception:
                pass
            proc = self._spawn()
            raise
        finally:
            if proc.proc is None or proc.proc.poll() is not None:
                try:
                    proc.close()
                except Exception:
                    pass
                proc = self._spawn()
            self._pool.put(proc)

    def close(self) -> None:
        while not self._pool.empty():
            try:
                proc = self._pool.get_nowait()
                proc.close()
            except Exception:
                pass
