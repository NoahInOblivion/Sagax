#!/usr/bin/env python3
"""
Team Sagax local sparring & A/B gauntlet harness.
Uses starter-kit/core/referee.py (exact arena referee) with paired Chess960 openings.
"""

import argparse
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KIT = ROOT / "starter-kit"
DEFAULT_SF = ROOT / ".bin" / "stockfish" / "stockfish-linux-x86-64-universal"
if "STOCKFISH_PATH" not in os.environ:
    if DEFAULT_SF.is_file():
        os.environ["STOCKFISH_PATH"] = str(DEFAULT_SF)
    elif shutil.which("stockfish"):
        os.environ["STOCKFISH_PATH"] = shutil.which("stockfish")

sys.path.insert(0, str(KIT))

from core.bot_runner import BotProcess
from core.positions import pick_positions
from core.referee import play_game

ALIASES = {
    "sagax": ROOT / "sagax" / "bot.py",
    "random": KIT / "examples" / "random_bot.py",
    "greedy": KIT / "examples" / "greedy_bot.py",
    "level1": KIT / "house_bots" / "level1.py",
    "level2": KIT / "house_bots" / "level2.py",
    "stockfish-skill0": KIT / "practice" / "stockfish_skill0.py",
    "stockfish1320": KIT / "practice" / "stockfish1320.py",
    "stockfish1500": KIT / "practice" / "stockfish1500.py",
    "stockfish2100": KIT / "practice" / "stockfish2100.py",
    "stockfish2800": KIT / "practice" / "stockfish2800.py",
}


def resolve_bot(spec: str) -> Path:
    if spec in ALIASES:
        return ALIASES[spec]
    p = Path(spec).resolve()
    if p.is_dir():
        p = p / "bot.py"
    if not p.is_file():
        raise FileNotFoundError(f"Bot not found: {spec}")
    return p


def _play_one(args):
    bot_a, bot_b, name_a, name_b, pid, a_white, time_limit, variant = args
    pa = BotProcess(bot_a, name=name_a, stderr=open(os.devnull, "w"))
    pb = BotProcess(bot_b, name=name_b, stderr=open(os.devnull, "w"))
    w, b = (pa, pb) if a_white else (pb, pa)
    res = play_game(w, b, pid, time_limit=time_limit, variant=variant)
    score_a = res.score_for(a_white)
    times_a = res.think_times.get(name_a, [])
    max_t = max(times_a) if times_a else 0.0
    avg_t = (sum(times_a) / len(times_a)) if times_a else 0.0
    return {
        "pid": pid,
        "a_white": a_white,
        "score_a": score_a,
        "result": res.result,
        "reason": res.reason,
        "plies": res.plies,
        "max_t": max_t,
        "avg_t": avg_t,
        "error": res.error,
        "pgn": res.pgn,
    }


def elo_diff(score_rate: float) -> str:
    if score_rate <= 0.0:
        return "-INF"
    if score_rate >= 1.0:
        return "+INF"
    elo = -400.0 * math.log10(1.0 / score_rate - 1.0)
    return f"{elo:+.0f}"


def main():
    ap = argparse.ArgumentParser(description="Run paired Chess960 gauntlet.")
    ap.add_argument("--bot-a", default="sagax", help="Bot A path or alias (default: sagax)")
    ap.add_argument("--bot-b", default="level2", help="Bot B path or alias (default: level2)")
    ap.add_argument("--pairs", type=int, default=5, help="Number of position pairs (2 games each)")
    ap.add_argument("--time", type=float, default=0.25, help="Seconds per move (default: 0.25)")
    ap.add_argument("--seed", type=int, default=42, help="Position sampling seed")
    ap.add_argument("--workers", type=int, default=2, help="Parallel game workers (default: 2)")
    ap.add_argument("--variant", default="standard", help="Rule variant (default: standard)")
    ap.add_argument("--pgn", default="", help="Optional path to save PGNs")
    args = ap.parse_args()

    path_a = resolve_bot(args.bot_a)
    path_b = resolve_bot(args.bot_b)
    pids = pick_positions(args.pairs, args.seed)

    jobs = []
    for pid in pids:
        jobs.append((path_a, path_b, args.bot_a, args.bot_b, pid, True, args.time, args.variant))
        jobs.append((path_a, path_b, args.bot_a, args.bot_b, pid, False, args.time, args.variant))

    print(
        f"Match: {args.bot_a} vs {args.bot_b} | {len(jobs)} games ({args.pairs} Chess960 pairs) "
        f"| {args.time:.2f}s/move | workers={args.workers}"
    )
    t0 = time.perf_counter()

    wins = draws = losses = 0
    max_t = 0.0
    avg_ts = []
    pgns = []
    failures = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_play_one, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            pgns.append(r["pgn"])
            max_t = max(max_t, r["max_t"])
            avg_ts.append(r["avg_t"])
            if r["score_a"] == 1.0:
                wins += 1
            elif r["score_a"] == 0.5:
                draws += 1
            else:
                losses += 1
            if r["error"]:
                failures.append(f"pos#{r['pid']} ({'W' if r['a_white'] else 'B'}): {r['reason']} - {r['error']}")
            side = "W" if r["a_white"] else "B"
            print(
                f"  [{idx:2d}/{len(jobs)}] pos #{r['pid']:3d} ({side}): {r['result']} "
                f"({r['reason']}, {r['plies']}p, max={r['max_t']:.3f}s)"
            )

    total = len(jobs)
    pts = wins + 0.5 * draws
    pct = pts / total
    elapsed = time.perf_counter() - t0
    print("-" * 64)
    print(
        f"Result ({args.bot_a} vs {args.bot_b}): +{wins} ={draws} -{losses} | "
        f"{pts:.1f}/{total} ({pct * 100:.1f}%) | Elo diff: {elo_diff(pct)}"
    )
    print(
        f"Timing ({args.bot_a}): avg={sum(avg_ts)/len(avg_ts):.3f}s, max={max_t:.3f}s "
        f"(limit={args.time:.2f}s) | wall={elapsed:.1f}s"
    )
    if failures:
        print("Errors:")
        for f in failures:
            print(" ", f)
    if args.pgn:
        Path(args.pgn).write_text("\n\n".join(pgns) + "\n", encoding="utf-8")
        print(f"Saved PGNs to {args.pgn}")


if __name__ == "__main__":
    main()
