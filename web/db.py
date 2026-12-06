"""
SQLite persistence for Team Sagax Crowd-Test Arena.
Stores player handles (with salted PBKDF2-HMAC passcodes) and ranked game outcomes.
Scoring: Win = +1.0, Draw = +0.5, Loss / Resign = -1.0.
"""

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "data" / "leaderboard.db"

HANDLE_RE = re.compile(r"^[a-zA-Z0-9_-]{2,24}$")


class ArenaDB:
    """Thread-safe WAL SQLite store for players and ranked games."""

    def __init__(self, db_path: Path | str | None = None):
        self.path = Path(db_path or os.environ.get("SAGAX_DB_PATH") or DEFAULT_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS players (
                    handle TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    pass_hash TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS games (
                    id TEXT PRIMARY KEY,
                    handle TEXT NOT NULL,
                    position_id INTEGER NOT NULL,
                    player_color TEXT NOT NULL,
                    time_limit REAL NOT NULL,
                    ranked INTEGER NOT NULL,
                    result TEXT NOT NULL,
                    termination TEXT NOT NULL,
                    player_points REAL NOT NULL,
                    plies INTEGER NOT NULL,
                    pgn TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_games_handle ON games(handle);
                CREATE INDEX IF NOT EXISTS idx_games_created ON games(created_at DESC);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _hash_pass(passcode: str, salt: str) -> str:
        return hashlib.pbkdf2_hmac("sha256", passcode.encode("utf-8"), salt.encode("utf-8"), 50_000).hex()

    def auth_player(self, raw_handle: str, passcode: str) -> tuple[bool, dict | str]:
        """Register a new handle or authenticate an existing one."""
        display = raw_handle.strip()
        if not HANDLE_RE.match(display):
            return False, "Handle must be 2–24 characters (letters, numbers, _ or -)."
        if len(passcode) < 2 or len(passcode) > 64:
            return False, "Passcode must be at least 2 characters."

        handle = display.lower()
        with self._lock:
            row = self._conn.execute(
                "SELECT handle, display_name, salt, pass_hash FROM players WHERE handle = ?",
                (handle,),
            ).fetchone()
            if row is None:
                salt = secrets.token_hex(16)
                ph = self._hash_pass(passcode, salt)
                self._conn.execute(
                    "INSERT INTO players(handle, display_name, salt, pass_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                    (handle, display, salt, ph, int(time.time())),
                )
                self._conn.commit()
                return True, {"handle": handle, "display_name": display, "is_new": True}

            expected = self._hash_pass(passcode, row["salt"])
            if not hmac.compare_digest(expected, row["pass_hash"]):
                return False, "Incorrect passcode for this handle."
            return True, {"handle": row["handle"], "display_name": row["display_name"], "is_new": False}

    def record_game(
        self,
        game_id: str,
        handle: str,
        position_id: int,
        player_color: str,
        time_limit: float,
        ranked: bool,
        result: str,
        termination: str,
        player_points: float,
        plies: int,
        pgn: str,
    ) -> None:
        """Persist a completed game idempotently."""
        if not handle:
            return
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO games
                (id, handle, position_id, player_color, time_limit, ranked,
                 result, termination, player_points, plies, pgn, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    game_id,
                    handle.lower(),
                    position_id,
                    player_color,
                    time_limit,
                    1 if ranked else 0,
                    result,
                    termination,
                    float(player_points),
                    plies,
                    pgn,
                    int(time.time()),
                ),
            )
            self._conn.commit()

    def get_leaderboard(self, highlight_handle: str | None = None, recent_limit: int = 12) -> dict:
        """Return ranked leaderboard rows, caller summary card, and recent ranked games."""
        norm = highlight_handle.lower() if highlight_handle else None
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    p.handle,
                    p.display_name,
                    COUNT(g.id) AS games_played,
                    COALESCE(SUM(g.player_points), 0.0) AS points,
                    SUM(CASE WHEN g.player_points > 0.9 THEN 1 ELSE 0 END) AS wins,
                    SUM(CASE WHEN g.player_points > 0.1 AND g.player_points < 0.9 THEN 1 ELSE 0 END) AS draws,
                    SUM(CASE WHEN g.player_points < 0 THEN 1 ELSE 0 END) AS losses,
                    MIN(CASE WHEN g.player_points > 0.9 THEN g.plies ELSE NULL END) AS best_win_plies
                FROM players p
                JOIN games g ON g.handle = p.handle AND g.ranked = 1
                GROUP BY p.handle
                ORDER BY points DESC, wins DESC,
                         COALESCE(best_win_plies, 9999) ASC, games_played ASC, p.created_at ASC
                """
            ).fetchall()

            standings = []
            me_summary = None
            for idx, r in enumerate(rows, 1):
                gp = int(r["games_played"])
                wins = int(r["wins"] or 0)
                draws = int(r["draws"] or 0)
                losses = int(r["losses"] or 0)
                pts = round(float(r["points"]), 1)
                win_pct = round(100.0 * wins / gp, 1) if gp else 0.0
                entry = {
                    "rank": idx,
                    "handle": r["handle"],
                    "display_name": r["display_name"],
                    "points": pts,
                    "games": gp,
                    "wins": wins,
                    "draws": draws,
                    "losses": losses,
                    "win_pct": win_pct,
                    "best_win_plies": r["best_win_plies"],
                    "is_me": (norm == r["handle"]),
                }
                standings.append(entry)
                if norm == r["handle"]:
                    me_summary = entry

            if norm and me_summary is None:
                p_row = self._conn.execute(
                    "SELECT handle, display_name FROM players WHERE handle = ?", (norm,)
                ).fetchone()
                if p_row is not None:
                    me_summary = {
                        "rank": None,
                        "handle": p_row["handle"],
                        "display_name": p_row["display_name"],
                        "points": 0.0,
                        "games": 0,
                        "wins": 0,
                        "draws": 0,
                        "losses": 0,
                        "win_pct": 0.0,
                        "best_win_plies": None,
                        "is_me": True,
                    }

            recent_rows = self._conn.execute(
                """
                SELECT g.id, p.display_name, g.position_id, g.player_color,
                       g.result, g.termination, g.player_points, g.plies, g.created_at
                FROM games g
                JOIN players p ON p.handle = g.handle
                WHERE g.ranked = 1
                ORDER BY g.created_at DESC
                LIMIT ?
                """,
                (recent_limit,),
            ).fetchall()
            recent = [dict(r) for r in recent_rows]

        return {"standings": standings, "me": me_summary, "recent": recent}

    def export_pgns(self, losses_only: bool = False) -> tuple[str, dict]:
        """Return concatenated Chess960 PGNs and summary stats for offline analysis."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT ranked, player_points, pgn FROM games ORDER BY created_at ASC"
            ).fetchall()

        total = len(rows)
        ranked_cnt = sum(1 for r in rows if r["ranked"])
        h_wins = sum(1 for r in rows if r["player_points"] > 0.9)
        h_draws = sum(1 for r in rows if 0.1 < r["player_points"] < 0.9)
        h_losses = sum(1 for r in rows if r["player_points"] < 0)
        selected = [r["pgn"] for r in rows if (not losses_only or r["player_points"] >= 0.5)]
        pgn_text = ("\n\n".join(selected) + "\n") if selected else ""
        stats = {
            "total": total,
            "ranked": ranked_cnt,
            "practice": total - ranked_cnt,
            "human_wins": h_wins,
            "human_draws": h_draws,
            "human_losses": h_losses,
            "exported": len(selected),
        }
        return pgn_text, stats
