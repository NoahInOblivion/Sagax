#!/usr/bin/env python3
"""
Export collected human vs Sagax games from data/leaderboard.db to PGN
and print summary stats for offline Stockfish diagnosis (coach_eval.py).
"""

import argparse
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "data" / "leaderboard.db"
DEFAULT_OUT = ROOT / "data" / "human_games.pgn"


def main():
    ap = argparse.ArgumentParser(description="Export collected Crowd-Test Arena games to PGN.")
    ap.add_argument("--db", default=str(DEFAULT_DB), help="SQLite DB path (default: data/leaderboard.db)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output PGN path (default: data/human_games.pgn)")
    ap.add_argument("--losses-only", action="store_true", help="Export only games where Sagax lost or drew")
    args = ap.parse_args()

    db_path = Path(args.db)
    if not db_path.is_file():
        raise SystemExit(f"No database found at {db_path}")

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, handle, position_id, player_color, ranked, result, termination, player_points, plies, pgn "
        "FROM games ORDER BY created_at ASC"
    ).fetchall()
    conn.close()

    total = len(rows)
    ranked_cnt = sum(1 for r in rows if r["ranked"])
    h_wins = sum(1 for r in rows if r["player_points"] > 0.9)
    h_draws = sum(1 for r in rows if 0.1 < r["player_points"] < 0.9)
    h_losses = sum(1 for r in rows if r["player_points"] < 0)

    print(f"Collected games: {total} (ranked={ranked_cnt}, practice={total - ranked_cnt})")
    print(f"Human vs Sagax: +{h_wins} ={h_draws} -{h_losses}")

    selected = [r for r in rows if (not args.losses_only or r["player_points"] >= 0.5)]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n\n".join(r["pgn"] for r in selected) + ("\n" if selected else ""), encoding="utf-8")
    print(f"Exported {len(selected)} game(s) to {out_path}")
    if selected:
        print(f"Diagnose with Stockfish: .venv/bin/python tools/coach_eval.py {out_path}")


if __name__ == "__main__":
    main()
