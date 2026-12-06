#!/usr/bin/env python3
"""
Team Sagax Crowd-Test Arena Web Server.

Multi-session Chess960 / Standard Chess server with:
  - Bounded BotProcess pool (web/engine_pool.py)
  - Persistent SQLite leaderboard & salted passcode auth (web/db.py)
  - HMAC-signed session tokens so batchmates cannot spoof each other's handles
  - Strict server-side move validation, resign (-1), and ranked vs practice mode
"""

import argparse
import hashlib
import hmac
import json
import mimetypes
import os
import random
import secrets
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent
KIT = ROOT / "starter-kit"
STATIC_DIR = Path(__file__).resolve().parent / "static"
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.bot_runner import BotFailure  # noqa: E402
from core.positions import start_board  # noqa: E402
from core.referee import REASONS, game_over  # noqa: E402
from db import ArenaDB  # noqa: E402
from engine_pool import EnginePool  # noqa: E402

ALLOWED_TIMES = (0.25, 0.5, 1.0)
SESSION_TTL_SECS = 1800


def _load_or_create_secret(db_path: Path) -> bytes:
    env_secret = os.environ.get("SAGAX_SESSION_SECRET", "").strip()
    if env_secret:
        return env_secret.encode("utf-8")
    secret_file = db_path.parent / ".token_secret"
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    if secret_file.is_file():
        return secret_file.read_bytes().strip()
    raw = secrets.token_hex(32).encode("utf-8")
    secret_file.write_bytes(raw)
    return raw


class ArenaState:
    def __init__(self, db: ArenaDB, pool: EnginePool):
        self.db = db
        self.pool = pool
        self.secret = _load_or_create_secret(db.path)
        self.sessions: dict[str, dict] = {}
        self.lock = threading.Lock()

    def sign_token(self, handle: str, display_name: str) -> str:
        payload = f"{handle}:{display_name}"
        sig = hmac.new(self.secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{handle}|{display_name}|{sig}"

    def verify_token(self, token: str | None) -> tuple[str, str] | None:
        if not token or "|" not in token:
            return None
        parts = token.split("|", 2)
        if len(parts) != 3:
            return None
        handle, display_name, sig = parts
        payload = f"{handle}:{display_name}"
        expected = hmac.new(self.secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        if hmac.compare_digest(sig, expected):
            return handle, display_name
        return None

    def prune_stale_sessions(self) -> None:
        now = time.time()
        with self.lock:
            stale = [gid for gid, s in self.sessions.items() if now - s["last_active"] > SESSION_TTL_SECS]
            for gid in stale:
                del self.sessions[gid]

    def get_session(self, game_id: str | None) -> dict | None:
        if not game_id:
            return None
        with self.lock:
            s = self.sessions.get(game_id)
            if s is not None:
                s["last_active"] = time.time()
            return s


def _legal_moves_payload(board: chess.Board) -> list[dict]:
    out = []
    for m in board.legal_moves:
        is_castle = board.is_castling(m)
        castle_dest = None
        if is_castle:
            kingside = chess.square_file(m.to_square) > chess.square_file(m.from_square)
            rank_base = 0 if board.turn == chess.WHITE else 56
            castle_dest = chess.square_name(rank_base + (6 if kingside else 2))
        out.append({
            "uci": m.uci(),
            "san": board.san(m),
            "from": chess.square_name(m.from_square),
            "to": chess.square_name(m.to_square),
            "promo": chess.piece_symbol(m.promotion) if m.promotion else None,
            "is_capture": board.is_capture(m),
            "is_castling": is_castle,
            "castle_dest": castle_dest,
        })
    return out


def _board_pieces(board: chess.Board) -> dict[str, str]:
    return {
        chess.square_name(sq): ("w" if p.color == chess.WHITE else "b") + p.symbol().upper()
        for sq, p in board.piece_map().items()
    }


def _captured_pieces(board: chess.Board) -> dict[str, list[str]]:
    start_counts = {chess.PAWN: 8, chess.KNIGHT: 2, chess.BISHOP: 2, chess.ROOK: 2, chess.QUEEN: 1}
    cur = {chess.WHITE: {}, chess.BLACK: {}}
    for p in board.piece_map().values():
        cur[p.color][p.piece_type] = cur[p.color].get(p.piece_type, 0) + 1
    by_white, by_black = [], []
    for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
        sym = chess.piece_symbol(pt).upper()
        by_white.extend(["b" + sym] * max(0, start_counts[pt] - cur[chess.BLACK].get(pt, 0)))
        by_black.extend(["w" + sym] * max(0, start_counts[pt] - cur[chess.WHITE].get(pt, 0)))
    return {"by_white": by_white, "by_black": by_black}


def _evaluate_outcome(session: dict) -> tuple[bool, str, str, float | None]:
    """Return (is_over, result, status_text, player_points_if_over)."""
    if session.get("error"):
        return True, "*", session["error"], None
    b: chess.Board = session["board"]
    p_color: chess.Color = session["player_color"]
    if session["resigned"]:
        res = "0-1" if p_color == chess.WHITE else "1-0"
        return True, res, f"You resigned ({res})", -1.0

    out = game_over(b)
    if out is not None:
        reason = REASONS.get(out.termination, out.termination.name.lower())
        res = out.result()
        if out.winner is None:
            pts = 0.5
        elif out.winner == p_color:
            pts = 1.0
        else:
            pts = -1.0
        return True, res, f"Game over: {res} ({reason})", pts

    if b.ply() >= 200:
        return True, "1/2-1/2", "Game over: 1/2-1/2 (200-ply limit)", 0.5

    turn_str = "White" if b.turn == chess.WHITE else "Black"
    chk = " · Check" if b.is_check() else ""
    return False, "*", f"{turn_str} to move{chk}", None


def _build_pgn(session: dict, result: str, termination: str) -> str:
    b: chess.Board = session["board"]
    game = chess.pgn.Game.from_board(b)
    p_name = session.get("display_name") or "Guest"
    game.headers["Event"] = f"Sagax Crowd-Test (Chess960 #{session['position_id']})"
    game.headers["Chess960Position"] = str(session["position_id"])
    game.headers["White"] = p_name if session["player_color"] == chess.WHITE else "Sagax"
    game.headers["Black"] = p_name if session["player_color"] == chess.BLACK else "Sagax"
    game.headers["Result"] = result
    if termination:
        game.headers["Termination"] = termination
    return str(game)


def _finalize_if_over(session: dict, db: ArenaDB) -> tuple[bool, str, str, float | None]:
    over, res, status, pts = _evaluate_outcome(session)
    if over and pts is not None and not session["recorded"]:
        session["recorded"] = True
        b: chess.Board = session["board"]
        if session["resigned"]:
            term = "resignation"
        else:
            out = game_over(b)
            term = REASONS.get(out.termination, out.termination.name.lower()) if out else "200-ply limit"
        pgn = _build_pgn(session, res, term)
        session["pgn"] = pgn
        db.record_game(
            game_id=session["id"],
            handle=session.get("handle") or "__guest__",
            position_id=session["position_id"],
            player_color="white" if session["player_color"] == chess.WHITE else "black",
            time_limit=session["time_limit"],
            ranked=session["ranked"],
            result=res,
            termination=term,
            player_points=pts,
            plies=b.ply(),
            pgn=pgn,
        )
    return over, res, status, pts


def _bot_reply_if_needed(session: dict, state: ArenaState) -> None:
    b: chess.Board = session["board"]
    over, _, _, _ = _finalize_if_over(session, state.db)
    if over or b.turn == session["player_color"]:
        return
    try:
        ans = state.pool.request_move(
            session["start_fen"],
            [m.uci() for m in b.move_stack],
            session["time_limit"],
        )
        mv = chess.Move.from_uci(ans.uci)
        if mv not in b.legal_moves:
            session["error"] = f"Engine returned illegal move: {ans.uci}"
            return
        session["san_history"].append(b.san(mv))
        b.push(mv)
        session["last_bot_time"] = round(ans.seconds, 3)
        _finalize_if_over(session, state.db)
    except BotFailure as e:
        session["error"] = f"Engine error ({e.reason}): {e.message}"


def _game_payload(session: dict, state: ArenaState) -> dict:
    b: chess.Board = session["board"]
    over, res, status, pts = _finalize_if_over(session, state.db)
    last_mv = None
    if b.move_stack:
        lm = b.move_stack[-1]
        last_mv = [chess.square_name(lm.from_square), chess.square_name(lm.to_square)]
    check_sq = None
    if b.is_check():
        ksq = b.king(b.turn)
        if ksq is not None:
            check_sq = chess.square_name(ksq)
    pgn = session.get("pgn") or _build_pgn(session, res, "")
    return {
        "game_id": session["id"],
        "pieces": _board_pieces(b),
        "turn": "white" if b.turn == chess.WHITE else "black",
        "player_color": "white" if session["player_color"] == chess.WHITE else "black",
        "position_id": session["position_id"],
        "is_chess960": session["position_id"] != 518,
        "time_limit": session["time_limit"],
        "ranked": session["ranked"],
        "ply": b.ply(),
        "game_over": over,
        "result": res,
        "status": status,
        "player_points": pts,
        "last_move": last_mv,
        "check_square": check_sq,
        "legal_moves": [] if over else _legal_moves_payload(b),
        "history": list(session["san_history"]),
        "last_bot_time": session["last_bot_time"],
        "captured": _captured_pieces(b),
        "pgn": pgn,
    }


def make_handler(arena: ArenaState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, payload: dict, code: int = 200):
            data = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > 65_536:
                return {}
            try:
                return json.loads(self.rfile.read(n).decode("utf-8"))
            except json.JSONDecodeError:
                return {}

        def _check_admin(self, qs: dict) -> bool:
            expected = os.environ.get("SAGAX_ADMIN_TOKEN", "").strip()
            if not expected:
                self.send_error(404)
                return False
            auth_hdr = self.headers.get("Authorization", "")
            bearer = auth_hdr[7:].strip() if auth_hdr.startswith("Bearer ") else ""
            supplied = (qs.get("token") or [None])[0] or self.headers.get("X-Admin-Token") or bearer
            if not supplied or not hmac.compare_digest(supplied.strip(), expected):
                self._send_json({"error": "Unauthorized"}, code=403)
                return False
            return True

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json({"ok": True})
                return

            if parsed.path in ("/", "/index.html") or parsed.path.startswith("/assets/"):
                rel = "index.html" if parsed.path in ("/", "/index.html") else parsed.path.lstrip("/")
                fpath = (STATIC_DIR / rel).resolve()
                static_root = STATIC_DIR.resolve()
                if static_root not in fpath.parents or not fpath.is_file():
                    self.send_error(404)
                    return
                ctype, _ = mimetypes.guess_type(str(fpath))
                data = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if parsed.path == "/api/leaderboard":
                qs = parse_qs(parsed.query)
                handle = (qs.get("handle") or [None])[0]
                self._send_json(arena.db.get_leaderboard(highlight_handle=handle))
                return

            if parsed.path in ("/api/admin/pgn", "/api/admin/stats"):
                qs = parse_qs(parsed.query)
                if not self._check_admin(qs):
                    return
                losses_only = ((qs.get("losses") or ["0"])[0] in ("1", "true", "yes"))
                pgn_text, stats = arena.db.export_pgns(losses_only=losses_only)
                if parsed.path == "/api/admin/stats":
                    self._send_json(stats)
                    return
                raw = pgn_text.encode("utf-8")
                fname = "sagax_losses.pgn" if losses_only else "sagax_games.pgn"
                self.send_response(200)
                self.send_header("Content-Type", "application/x-chess-pgn; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_error(404)

        def do_POST(self):
            parsed = urlparse(self.path)
            body = self._read_json()

            if parsed.path == "/api/auth":
                raw_handle = str(body.get("handle") or "")
                passcode = str(body.get("passcode") or "")
                ok, res = arena.db.auth_player(raw_handle, passcode)
                if not ok:
                    self._send_json({"error": res}, code=401)
                    return
                token = arena.sign_token(res["handle"], res["display_name"])
                lb = arena.db.get_leaderboard(highlight_handle=res["handle"])
                self._send_json({
                    "handle": res["handle"],
                    "display_name": res["display_name"],
                    "is_new": res["is_new"],
                    "token": token,
                    "leaderboard": lb,
                })
                return

            if parsed.path == "/api/new_game":
                arena.prune_stale_sessions()
                ranked = bool(body.get("ranked", True))
                verified = arena.verify_token(body.get("token"))
                if ranked and verified is None:
                    self._send_json({"error": "Sign in with a handle & passcode to play ranked games."}, code=401)
                    return

                handle, display_name = verified if verified else (None, "Guest")
                raw_pid = body.get("position_id", -1)
                try:
                    pid = int(raw_pid)
                except (TypeError, ValueError):
                    pid = -1
                if pid < 0 or pid > 959:
                    pid = random.randint(0, 959)

                color_pref = str(body.get("color", "random")).lower()
                if color_pref == "white":
                    p_color = chess.WHITE
                elif color_pref == "black":
                    p_color = chess.BLACK
                else:
                    p_color = random.choice((chess.WHITE, chess.BLACK))

                try:
                    req_t = float(body.get("time_limit", 0.25))
                except (TypeError, ValueError):
                    req_t = 0.25
                time_limit = req_t if req_t in ALLOWED_TIMES else 0.25

                b = start_board(pid, "standard")
                gid = uuid.uuid4().hex
                session = {
                    "id": gid,
                    "lock": threading.Lock(),
                    "handle": handle,
                    "display_name": display_name,
                    "board": b,
                    "start_fen": b.fen(),
                    "position_id": pid,
                    "player_color": p_color,
                    "time_limit": time_limit,
                    "ranked": ranked,
                    "san_history": [],
                    "last_bot_time": None,
                    "resigned": False,
                    "recorded": False,
                    "error": "",
                    "pgn": "",
                    "last_active": time.time(),
                }
                with arena.lock:
                    arena.sessions[gid] = session

                with session["lock"]:
                    _bot_reply_if_needed(session, arena)
                    payload = _game_payload(session, arena)
                payload["leaderboard"] = arena.db.get_leaderboard(highlight_handle=handle)
                self._send_json(payload)
                return

            if parsed.path == "/api/move":
                session = arena.get_session(body.get("game_id"))
                if session is None:
                    self._send_json({"error": "Game session expired or not found. Start a new game."}, code=404)
                    return
                with session["lock"]:
                    b: chess.Board = session["board"]
                    over, _, _, _ = _evaluate_outcome(session)
                    if over:
                        self._send_json({"error": "Game is already over."}, code=400)
                        return
                    if b.turn != session["player_color"]:
                        self._send_json({"error": "Not your turn."}, code=400)
                        return
                    uci = str(body.get("uci") or "")
                    try:
                        mv = chess.Move.from_uci(uci)
                    except ValueError:
                        mv = None
                    if mv is None or mv not in b.legal_moves:
                        self._send_json({"error": f"Illegal move: {uci}"}, code=400)
                        return
                    session["san_history"].append(b.san(mv))
                    b.push(mv)
                    _bot_reply_if_needed(session, arena)
                    payload = _game_payload(session, arena)
                payload["leaderboard"] = arena.db.get_leaderboard(highlight_handle=session.get("handle"))
                self._send_json(payload)
                return

            if parsed.path == "/api/resign":
                session = arena.get_session(body.get("game_id"))
                if session is None:
                    self._send_json({"error": "Game session expired or not found."}, code=404)
                    return
                with session["lock"]:
                    over, _, _, _ = _evaluate_outcome(session)
                    if not over:
                        session["resigned"] = True
                    payload = _game_payload(session, arena)
                payload["leaderboard"] = arena.db.get_leaderboard(highlight_handle=session.get("handle"))
                self._send_json(payload)
                return

            if parsed.path == "/api/undo":
                session = arena.get_session(body.get("game_id"))
                if session is None:
                    self._send_json({"error": "Game session expired or not found."}, code=404)
                    return
                with session["lock"]:
                    if session["ranked"]:
                        self._send_json({"error": "Undo is disabled in Ranked games."}, code=403)
                        return
                    b: chess.Board = session["board"]
                    over, _, _, _ = _evaluate_outcome(session)
                    if not over:
                        if len(b.move_stack) >= 2:
                            b.pop()
                            b.pop()
                            session["san_history"] = session["san_history"][:-2]
                        elif len(b.move_stack) == 1 and b.turn == session["player_color"]:
                            b.pop()
                            session["san_history"] = session["san_history"][:-1]
                    payload = _game_payload(session, arena)
                payload["leaderboard"] = arena.db.get_leaderboard(highlight_handle=session.get("handle"))
                self._send_json(payload)
                return

            self.send_error(404)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Start Team Sagax Crowd-Test Arena Web Server.")
    ap.add_argument("--host", default=os.environ.get("SAGAX_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SAGAX_WORKERS", "2")))
    ap.add_argument("--db", default=os.environ.get("SAGAX_DB_PATH", ""))
    args = ap.parse_args()

    db = ArenaDB(args.db or None)
    pool = EnginePool(size=args.workers)
    arena = ArenaState(db, pool)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(arena))
    print(f"Sagax Crowd-Test Arena running on http://{args.host}:{args.port} (workers={pool.size}, db={db.backend})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        pool.close()
        db.close()
        srv.server_close()


if __name__ == "__main__":
    main()
