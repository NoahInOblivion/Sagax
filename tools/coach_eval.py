#!/usr/bin/env python3
"""
Stockfish Coaching & Blunder Diagnostic Tool (Offline Only).

Analyzes Sagax's games (PGNs) and sampled Chess960 starting orientations using
local Stockfish 19 to identify:
  1. Biggest centipawn drops by phase (opening / middlegame / endgame)
  2. Tactical misses (checks/captures/mates missed in search) vs positional errors
  3. Static eval correlation against Stockfish's shallow evaluation
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SF = ROOT / ".bin" / "stockfish" / "stockfish-linux-x86-64-universal"
SF_PATH = os.environ.get("STOCKFISH_PATH") or (str(DEFAULT_SF) if DEFAULT_SF.is_file() else shutil.which("stockfish"))

sys.path.insert(0, str(ROOT / "sagax"))
import bot as sagax_bot  # noqa: E402


def score_to_cp(score: chess.engine.PovScore, color: chess.Color) -> int:
    s = score.pov(color)
    if s.is_mate():
        m = s.mate()
        return 10_000 - abs(m) * 100 if m > 0 else -10_000 + abs(m) * 100
    return max(-9000, min(9000, s.score(mate_score=10_000) or 0))


def analyze_pgn(pgn_path: Path, engine: chess.engine.SimpleEngine, depth: int = 10, min_loss: int = 100):
    blunders = []
    phase_losses = {"opening": [], "middlegame": [], "endgame": []}
    total_moves = 0

    with pgn_path.open("r", encoding="utf-8") as fh:
        game_idx = 0
        while True:
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            game_idx += 1
            white_name = game.headers.get("White", "")
            black_name = game.headers.get("Black", "")
            sagax_color = chess.WHITE if "sagax" in white_name.lower() else (
                chess.BLACK if "sagax" in black_name.lower() else None
            )
            if sagax_color is None:
                continue

            board = game.board()
            for move in game.mainline_moves():
                if board.turn == sagax_color:
                    total_moves += 1
                    info_best = engine.analyse(board, chess.engine.Limit(depth=depth))
                    best_cp = score_to_cp(info_best["score"], sagax_color)
                    sf_best = info_best.get("pv", [None])[0]

                    if sf_best is not None and move != sf_best:
                        board.push(move)
                        info_played = engine.analyse(board, chess.engine.Limit(depth=max(6, depth - 1)))
                        played_cp = score_to_cp(info_played["score"], sagax_color)
                        board.pop()
                    else:
                        played_cp = best_cp

                    loss = max(0, best_cp - played_cp)
                    ply = board.ply()
                    phase = "opening" if ply < 16 else ("middlegame" if ply < 56 else "endgame")
                    phase_losses[phase].append(loss)

                    if loss >= min_loss and sf_best is not None:
                        static_before = sagax_bot._evaluate_standard(board)
                        blunders.append({
                            "game": game_idx,
                            "pos_id": game.headers.get("Chess960Position", "?"),
                            "ply": ply,
                            "phase": phase,
                            "loss": loss,
                            "best_cp": best_cp,
                            "played_cp": played_cp,
                            "played": board.san(move),
                            "sf_best": board.san(sf_best),
                            "is_cap": board.is_capture(sf_best),
                            "gives_chk": board.gives_check(sf_best),
                            "static_eval": static_before,
                            "fen": board.fen(),
                        })
                board.push(move)

    print(f"\n=== PGN Diagnosis: {pgn_path.name} ({total_moves} Sagax moves) ===")
    for ph, losses in phase_losses.items():
        avg_l = (sum(losses) / len(losses)) if losses else 0.0
        big = sum(1 for x in losses if x >= min_loss)
        print(f"  {ph:10s}: {len(losses):3d} moves | avg_cp_loss={avg_l:5.1f} | errors(>={min_loss}cp)={big}")

    blunders.sort(key=lambda x: x["loss"], reverse=True)
    print(f"\nTop {min(15, len(blunders))} Mistakes (>={min_loss} cp):")
    for b in blunders[:15]:
        tags = []
        if b["is_cap"]:
            tags.append("CAP")
        if b["gives_chk"]:
            tags.append("CHK")
        tag_str = ",".join(tags) if tags else "QUIET"
        print(
            f"  [g#{b['game']} pos#{b['pos_id']} ply={b['ply']:3d} {b['phase'][:3]}] "
            f"loss={b['loss']:4d}cp ({b['best_cp']:+d} -> {b['played_cp']:+d}) | "
            f"played {b['played']:6s} vs SF {b['sf_best']:6s} [{tag_str}] | static={b['static_eval']:+d}"
        )
        print(f"     FEN: {b['fen']}")


def main():
    ap = argparse.ArgumentParser(description="Analyze Sagax games with local Stockfish.")
    ap.add_argument("pgn", help="PGN file to diagnose")
    ap.add_argument("--depth", type=int, default=10, help="Stockfish analysis depth (default: 10)")
    ap.add_argument("--min-loss", type=int, default=100, help="Minimum cp loss to display (default: 100)")
    args = ap.parse_args()

    engine = chess.engine.SimpleEngine.popen_uci(SF_PATH)
    engine.configure({"Threads": 2, "Hash": 64})
    try:
        analyze_pgn(Path(args.pgn), engine, depth=args.depth, min_loss=args.min_loss)
    finally:
        engine.quit()


if __name__ == "__main__":
    main()
