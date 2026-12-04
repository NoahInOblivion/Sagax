#!/usr/bin/env python3
"""
Local Web UI for playing & testing Team Sagax (Chess960 + variants).
Uses Python's built-in http.server and starter-kit's exact BotProcess referee wrapper.

Usage:
  python tools/play_ui.py
  Then open http://127.0.0.1:8765 in your browser.
"""

import argparse
import json
import os
import random
import shutil
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent
KIT = ROOT / "starter-kit"
DEFAULT_SF = ROOT / ".bin" / "stockfish" / "stockfish-linux-x86-64-universal"
if "STOCKFISH_PATH" not in os.environ:
    if DEFAULT_SF.is_file():
        os.environ["STOCKFISH_PATH"] = str(DEFAULT_SF)
    elif shutil.which("stockfish"):
        os.environ["STOCKFISH_PATH"] = shutil.which("stockfish")

sys.path.insert(0, str(KIT))

from core import variants  # noqa: E402
from core.bot_runner import BotFailure, BotProcess  # noqa: E402
from core.positions import start_board  # noqa: E402
from core.referee import REASONS, game_over  # noqa: E402

BOTS = {
    "sagax": ROOT / "sagax" / "bot.py",
    "level1": KIT / "house_bots" / "level1.py",
    "level2": KIT / "house_bots" / "level2.py",
    "greedy": KIT / "examples" / "greedy_bot.py",
    "random": KIT / "examples" / "random_bot.py",
    "stockfish-skill0": KIT / "practice" / "stockfish_skill0.py",
    "stockfish1500": KIT / "practice" / "stockfish1500.py",
    "stockfish2100": KIT / "practice" / "stockfish2100.py",
}

STATE_LOCK = threading.Lock()
GAME = {
    "board": start_board(518, "standard"),
    "start_fen": "",
    "position_id": 518,
    "variant": "standard",
    "human_color": chess.WHITE,
    "opponent": "sagax",
    "time_limit": 0.25,
    "bot_proc": None,
    "san_history": [],
    "last_bot_time": None,
    "error": "",
}


def _close_bot():
    proc = GAME.get("bot_proc")
    if proc is not None:
        try:
            proc.close()
        except Exception:
            pass
        GAME["bot_proc"] = None


def _start_bot(opponent: str):
    _close_bot()
    path = BOTS.get(opponent, KIT / "my_bot" / "bot.py")
    proc = BotProcess(path, name=opponent, stderr=None)
    proc.start()
    GAME["bot_proc"] = proc


def _legal_moves_payload(board: chess.Board) -> list[dict]:
    out = []
    for m in board.legal_moves:
        is_castle = board.is_castling(m)
        castle_dest = None
        if is_castle:
            # Map Chess960 King->Rook move to the King's visual landing square (g1/c1/g8/c8) as alias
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
    pieces = {}
    for sq, p in board.piece_map().items():
        pieces[chess.square_name(sq)] = ("w" if p.color == chess.WHITE else "b") + p.symbol().upper()
    return pieces


def _captured_pieces(board: chess.Board) -> dict[str, list[str]]:
    start_counts = {chess.PAWN: 8, chess.KNIGHT: 2, chess.BISHOP: 2, chess.ROOK: 2, chess.QUEEN: 1}
    cur = {chess.WHITE: {}, chess.BLACK: {}}
    for p in board.piece_map().values():
        cur[p.color][p.piece_type] = cur[p.color].get(p.piece_type, 0) + 1
    cap_by_white = []
    cap_by_black = []
    for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
        diff_b = max(0, start_counts[pt] - cur[chess.BLACK].get(pt, 0))
        diff_w = max(0, start_counts[pt] - cur[chess.WHITE].get(pt, 0))
        sym = chess.piece_symbol(pt).upper()
        cap_by_white.extend(["b" + sym] * diff_b)
        cap_by_black.extend(["w" + sym] * diff_w)
    return {"by_white": cap_by_white, "by_black": cap_by_black}


def _game_status(board: chess.Board) -> tuple[bool, str, str]:
    if GAME["error"]:
        return True, "*", GAME["error"]
    out = game_over(board)
    if out is not None:
        reason = REASONS.get(out.termination, out.termination.name.lower())
        return True, out.result(), f"Game Over: {out.result()} ({reason})"
    if board.ply() >= 200:
        return True, "1/2-1/2", "Game Over: 1/2-1/2 (200-ply limit)"
    turn_str = "White" if board.turn == chess.WHITE else "Black"
    chk = " (Check!)" if board.is_check() else ""
    return False, "*", f"{turn_str} to move{chk}"


def _build_state() -> dict:
    b: chess.Board = GAME["board"]
    over, res, status = _game_status(b)
    last_mv = None
    if b.move_stack:
        lm = b.move_stack[-1]
        last_mv = [chess.square_name(lm.from_square), chess.square_name(lm.to_square)]
    check_sq = None
    if b.is_check():
        ksq = b.king(b.turn)
        if ksq is not None:
            check_sq = chess.square_name(ksq)
    pgn_game = chess.pgn.Game.from_board(b)
    pgn_game.headers["Event"] = f"Sagax Local UI (Chess960 #{GAME['position_id']})"
    pgn_game.headers["White"] = "You" if GAME["human_color"] == chess.WHITE else GAME["opponent"]
    pgn_game.headers["Black"] = "You" if GAME["human_color"] == chess.BLACK else GAME["opponent"]
    pgn_game.headers["Result"] = res
    return {
        "pieces": _board_pieces(b),
        "turn": "white" if b.turn == chess.WHITE else "black",
        "human_color": "white" if GAME["human_color"] == chess.WHITE else "black",
        "position_id": GAME["position_id"],
        "opponent": GAME["opponent"],
        "time_limit": GAME["time_limit"],
        "variant": GAME["variant"],
        "ply": b.ply(),
        "game_over": over,
        "result": res,
        "status": status,
        "last_move": last_mv,
        "check_square": check_sq,
        "legal_moves": [] if over else _legal_moves_payload(b),
        "history": GAME["san_history"],
        "last_bot_time": GAME["last_bot_time"],
        "captured": _captured_pieces(b),
        "pgn": str(pgn_game),
    }


def _bot_move_if_needed():
    b: chess.Board = GAME["board"]
    over, _, _ = _game_status(b)
    if over or b.turn == GAME["human_color"]:
        return
    proc: BotProcess = GAME["bot_proc"]
    try:
        ans = proc.request_move(
            GAME["start_fen"],
            [m.uci() for m in b.move_stack],
            GAME["time_limit"],
            GAME["variant"],
        )
        mv = chess.Move.from_uci(ans.uci)
        if mv not in b.legal_moves:
            GAME["error"] = f"Bot played illegal move: {ans.uci}"
            return
        GAME["san_history"].append(b.san(mv))
        b.push(mv)
        GAME["last_bot_time"] = round(ans.seconds, 3)
    except BotFailure as e:
        GAME["error"] = f"Bot error ({e.reason}): {e.message}"


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Team Sagax — Chess960 Arena</title>
<style>
  :root {
    --bg: #0f1419;
    --panel: #171e26;
    --border: #273240;
    --text: #e6edf3;
    --muted: #8b9bb0;
    --accent: #38bdf8;
    --light-sq: #e6d5b8;
    --dark-sq: #9e734e;
    --last-sq: rgba(250, 204, 21, 0.42);
    --sel-sq: rgba(56, 189, 248, 0.48);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 20px; background: var(--bg); color: var(--text);
    font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    display: flex; justify-content: center;
  }
  .layout {
    display: grid; grid-template-columns: minmax(340px, 580px) 360px;
    gap: 22px; width: 100%; max-width: 980px; align-items: start;
  }
  @media (max-width: 860px) { .layout { grid-template-columns: 1fr; } }
  .board-wrap {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 14px; box-shadow: 0 12px 32px rgba(0,0,0,0.45);
  }
  .player-bar {
    display: flex; justify-content: space-between; align-items: center;
    padding: 6px 4px; font-size: 14px; font-weight: 600;
  }
  .captured { display: flex; gap: 2px; font-size: 16px; min-height: 22px; opacity: 0.9; }
  .board {
    display: grid; grid-template-columns: repeat(8, 1fr);
    aspect-ratio: 1 / 1; width: 100%; border-radius: 8px; overflow: hidden;
    border: 2px solid #303c4b; user-select: none; position: relative;
  }
  .sq {
    position: relative; display: flex; align-items: center; justify-content: center;
    cursor: pointer; font-size: clamp(28px, 5.2vw, 48px); line-height: 1;
  }
  .sq.light { background: var(--light-sq); }
  .sq.dark { background: var(--dark-sq); }
  .sq.last::after {
    content: ""; position: absolute; inset: 0; background: var(--last-sq); pointer-events: none;
  }
  .sq.selected::after {
    content: ""; position: absolute; inset: 0; background: var(--sel-sq); pointer-events: none;
  }
  .sq.check { box-shadow: inset 0 0 16px 4px rgba(239, 68, 68, 0.85); }
  .coord-r {
    position: absolute; top: 3px; left: 4px; font-size: 10px; font-weight: 700; opacity: 0.65;
    pointer-events: none;
  }
  .coord-f {
    position: absolute; bottom: 2px; right: 4px; font-size: 10px; font-weight: 700; opacity: 0.65;
    pointer-events: none;
  }
  .sq.light .coord-r, .sq.light .coord-f { color: #6e4e34; }
  .sq.dark .coord-r, .sq.dark .coord-f { color: #f1e3cb; }
  .piece {
    position: relative; z-index: 2; pointer-events: none;
    transition: transform 0.08s ease;
  }
  .piece.w { color: #ffffff; text-shadow: 0 1px 3px rgba(0,0,0,0.85), 0 0 1px #000; }
  .piece.b { color: #15181c; text-shadow: 0 1px 1px rgba(255,255,255,0.28); }
  .dot {
    position: absolute; z-index: 3; width: 28%; height: 28%; border-radius: 50%;
    background: rgba(15, 23, 42, 0.34); pointer-events: none;
  }
  .ring {
    position: absolute; z-index: 3; width: 84%; height: 84%; border-radius: 50%;
    border: 4px solid rgba(15, 23, 42, 0.38); pointer-events: none;
  }
  .castle-tag {
    position: absolute; z-index: 4; top: 3px; right: 3px; font-size: 9px; font-weight: 800;
    background: #0284c7; color: #fff; padding: 1px 4px; border-radius: 4px; pointer-events: none;
  }
  .panel {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 16px; display: flex; flex-direction: column; gap: 14px;
  }
  h1 { margin: 0; font-size: 18px; display: flex; justify-content: space-between; align-items: center; }
  .badge { font-size: 11px; background: #1e293b; color: var(--accent); padding: 3px 8px; border-radius: 99px; border: 1px solid #2b3b52; }
  .status-box {
    background: #11171f; border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px; font-size: 14px; font-weight: 600;
  }
  .sub { font-size: 12px; color: var(--muted); font-weight: 400; margin-top: 3px; }
  .controls { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  label { font-size: 11px; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }
  select, input, button {
    background: #0f1419; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 10px; font-size: 13px;
  }
  button { cursor: pointer; font-weight: 600; background: #1e293b; }
  button:hover { border-color: var(--accent); }
  button.primary { background: #0284c7; border-color: #0ea5e9; color: #fff; }
  button.primary:hover { background: #0369a1; }
  .btn-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .moves {
    background: #0f1419; border: 1px solid var(--border); border-radius: 10px;
    padding: 10px; height: 220px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, monospace;
    font-size: 13px; line-height: 1.6;
  }
  .move-row { display: grid; grid-template-columns: 36px 1fr 1fr; gap: 6px; }
  .move-num { color: var(--muted); }
  .modal-bg {
    position: fixed; inset: 0; background: rgba(0,0,0,0.65); display: none;
    align-items: center; justify-content: center; z-index: 50;
  }
  .modal-bg.open { display: flex; }
  .modal {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; display: flex; gap: 10px;
  }
  .promo-btn { font-size: 32px; width: 56px; height: 56px; display: flex; align-items: center; justify-content: center; }
</style>
</head>
<body>
<div class="layout">
  <div class="board-wrap">
    <div class="player-bar">
      <span id="top-name">Sagax</span>
      <div id="top-cap" class="captured"></div>
    </div>
    <div id="board" class="board"></div>
    <div class="player-bar">
      <span id="bot-name">You</span>
      <div id="bot-cap" class="captured"></div>
    </div>
  </div>

  <div class="panel">
    <h1>Team Sagax <span class="badge" id="pos-badge">Chess960 #518</span></h1>

    <div class="status-box">
      <div id="status-text">Loading...</div>
      <div class="sub" id="status-sub">Click a piece or drag to move</div>
    </div>

    <div class="controls">
      <label>Opponent
        <select id="opt-opp">
          <option value="sagax" selected>Sagax (Latest)</option>
          <option value="level1">House Level 1</option>
          <option value="level2">House Level 2</option>
          <option value="stockfish1500">Stockfish ~1500</option>
          <option value="stockfish2100">Stockfish ~2100</option>
        </select>
      </label>
      <label>Play As
        <select id="opt-color">
          <option value="white" selected>White</option>
          <option value="black">Black</option>
        </select>
      </label>
      <label>Time / Move
        <select id="opt-time">
          <option value="0.25" selected>0.25s (Round 1)</option>
          <option value="0.5">0.50s (Round 2)</option>
          <option value="1.0">1.00s (Finals)</option>
        </select>
      </label>
      <label>Chess960 ID (-1=Rnd, 518=Std)
        <input id="opt-pid" type="number" min="-1" max="959" value="-1" />
      </label>
    </div>

    <button class="primary" onclick="newGame()">New Game</button>
    <div class="btn-row">
      <button onclick="flipBoard()">Flip Board</button>
      <button onclick="undoMove()">Undo</button>
      <button onclick="copyPgn()">Copy PGN</button>
    </div>

    <div id="moves" class="moves"></div>
  </div>
</div>

<div id="promo-modal" class="modal-bg">
  <div class="modal">
    <button class="promo-btn" onclick="pickPromo('q')">♛</button>
    <button class="promo-btn" onclick="pickPromo('r')">♜</button>
    <button class="promo-btn" onclick="pickPromo('b')">♝</button>
    <button class="promo-btn" onclick="pickPromo('n')">♞</button>
  </div>
</div>

<script>
const GLYPHS = {
  wK: "♔", wQ: "♕", wR: "♖", wB: "♗", wN: "♘", wP: "♙",
  bK: "♚", bQ: "♛", bR: "♜", bB: "♝", bN: "♞", bP: "♟",
};
const FILES = "abcdefgh";
let state = null;
let flipped = false;
let selectedSq = null;
let pendingPromoMoves = [];
let busy = false;

async function api(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  return await res.json();
}

function legalTargetsFor(sq) {
  if (!state || state.game_over || state.turn !== state.human_color) return [];
  return state.legal_moves.filter(m => m.from === sq);
}

function render() {
  if (!state) return;
  document.getElementById("pos-badge").textContent = `Chess960 #${state.position_id}`;
  document.getElementById("status-text").textContent = busy ? "Sagax is thinking..." : state.status;
  document.getElementById("status-sub").textContent =
    state.last_bot_time !== null ? `Last bot move: ${state.last_bot_time.toFixed(3)}s (limit ${state.time_limit}s)` : "Click a piece to move";

  const topIsBlack = !flipped;
  document.getElementById("top-name").textContent = (topIsBlack === (state.human_color === "black")) ? "You" : state.opponent;
  document.getElementById("bot-name").textContent = (topIsBlack === (state.human_color === "black")) ? state.opponent : "You";
  const topCaps = topIsBlack ? state.captured.by_black : state.captured.by_white;
  const botCaps = topIsBlack ? state.captured.by_white : state.captured.by_black;
  document.getElementById("top-cap").textContent = topCaps.map(c => GLYPHS[c]).join("");
  document.getElementById("bot-cap").textContent = botCaps.map(c => GLYPHS[c]).join("");

  const targets = selectedSq ? legalTargetsFor(selectedSq) : [];
  const targetMap = {};
  for (const m of targets) {
    targetMap[m.to] = targetMap[m.to] || [];
    targetMap[m.to].push(m);
    if (m.castle_dest) {
      targetMap[m.castle_dest] = targetMap[m.castle_dest] || [];
      targetMap[m.castle_dest].push(m);
    }
  }

  const boardEl = document.getElementById("board");
  boardEl.innerHTML = "";
  for (let rIdx = 0; rIdx < 8; rIdx++) {
    const r = flipped ? (rIdx + 1) : (8 - rIdx);
    for (let fIdx = 0; fIdx < 8; fIdx++) {
      const f = flipped ? (7 - fIdx) : fIdx;
      const sqName = FILES[f] + r;
      const isLight = ((f + r) % 2 === 0);
      const div = document.createElement("div");
      div.className = "sq " + (isLight ? "light" : "dark");
      if (state.last_move && (state.last_move[0] === sqName || state.last_move[1] === sqName)) div.classList.add("last");
      if (selectedSq === sqName) div.classList.add("selected");
      if (state.check_square === sqName) div.classList.add("check");

      if (fIdx === 0) {
        const cr = document.createElement("span");
        cr.className = "coord-r"; cr.textContent = r; div.appendChild(cr);
      }
      if (rIdx === 7) {
        const cf = document.createElement("span");
        cf.className = "coord-f"; cf.textContent = FILES[f]; div.appendChild(cf);
      }

      const p = state.pieces[sqName];
      if (p) {
        const sp = document.createElement("span");
        sp.className = "piece " + p[0];
        sp.textContent = GLYPHS[p];
        div.appendChild(sp);
      }

      const tMoves = targetMap[sqName];
      if (tMoves && tMoves.length) {
        const m0 = tMoves[0];
        if (m0.is_castling) {
          const tag = document.createElement("span");
          tag.className = "castle-tag";
          tag.textContent = m0.san;
          div.appendChild(tag);
        }
        const mark = document.createElement("div");
        mark.className = p ? "ring" : "dot";
        div.appendChild(mark);
      }

      div.onclick = () => onSquareClick(sqName, tMoves);
      boardEl.appendChild(div);
    }
  }

  const movesEl = document.getElementById("moves");
  movesEl.innerHTML = "";
  for (let i = 0; i < state.history.length; i += 2) {
    const row = document.createElement("div");
    row.className = "move-row";
    row.innerHTML = `<span class="move-num">${i/2 + 1}.</span><span>${state.history[i] || ""}</span><span>${state.history[i+1] || ""}</span>`;
    movesEl.appendChild(row);
  }
  movesEl.scrollTop = movesEl.scrollHeight;
}

async function onSquareClick(sq, tMoves) {
  if (busy || !state || state.game_over || state.turn !== state.human_color) return;
  if (tMoves && tMoves.length) {
    if (tMoves.length > 1 && tMoves[0].promo) {
      pendingPromoMoves = tMoves;
      document.getElementById("promo-modal").classList.add("open");
      return;
    }
    await submitMove(tMoves[0].uci);
    return;
  }
  const p = state.pieces[sq];
  if (p && ((p[0] === "w" && state.human_color === "white") || (p[0] === "b" && state.human_color === "black"))) {
    selectedSq = (selectedSq === sq) ? null : sq;
  } else {
    selectedSq = null;
  }
  render();
}

async function pickPromo(pChar) {
  document.getElementById("promo-modal").classList.remove("open");
  const found = pendingPromoMoves.find(m => m.promo === pChar) || pendingPromoMoves[0];
  pendingPromoMoves = [];
  if (found) await submitMove(found.uci);
}

async function submitMove(uci) {
  selectedSq = null;
  busy = true;
  render();
  state = await api("/api/move", { uci });
  busy = false;
  render();
}

async function newGame() {
  selectedSq = null;
  busy = true;
  render();
  const opp = document.getElementById("opt-opp").value;
  const color = document.getElementById("opt-color").value;
  const timeLimit = parseFloat(document.getElementById("opt-time").value);
  const pid = parseInt(document.getElementById("opt-pid").value, 10);
  flipped = (color === "black");
  state = await api("/api/new_game", {
    opponent: opp,
    human_color: color,
    time_limit: timeLimit,
    position_id: isNaN(pid) ? -1 : pid,
  });
  busy = false;
  render();
}

async function undoMove() {
  if (busy) return;
  selectedSq = null;
  state = await api("/api/undo", {});
  render();
}

function flipBoard() {
  flipped = !flipped;
  render();
}

function copyPgn() {
  if (!state) return;
  navigator.clipboard?.writeText(state.pgn);
  document.getElementById("status-sub").textContent = "Copied PGN to clipboard!";
}

newGame();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, payload: dict, code: int = 200):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            data = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        with STATE_LOCK:
            if self.path == "/api/new_game":
                pid = int(body.get("position_id", -1))
                if pid < 0 or pid > 959:
                    pid = random.randint(0, 959)
                variant = body.get("variant", "standard")
                opponent = body.get("opponent", "sagax")
                human_color = chess.BLACK if body.get("human_color") == "black" else chess.WHITE
                time_limit = float(body.get("time_limit", 0.25))

                b = start_board(pid, variant)
                GAME["board"] = b
                GAME["start_fen"] = b.fen()
                GAME["position_id"] = pid
                GAME["variant"] = variant
                GAME["human_color"] = human_color
                GAME["opponent"] = opponent
                GAME["time_limit"] = time_limit
                GAME["san_history"] = []
                GAME["last_bot_time"] = None
                GAME["error"] = ""
                _start_bot(opponent)
                _bot_move_if_needed()
                self._send_json(_build_state())
                return

            if self.path == "/api/move":
                b: chess.Board = GAME["board"]
                over, _, _ = _game_status(b)
                if not over and b.turn == GAME["human_color"]:
                    uci = body.get("uci", "")
                    try:
                        mv = chess.Move.from_uci(uci)
                    except ValueError:
                        mv = None
                    if mv is not None and mv in b.legal_moves:
                        GAME["san_history"].append(b.san(mv))
                        b.push(mv)
                        _bot_move_if_needed()
                self._send_json(_build_state())
                return

            if self.path == "/api/undo":
                b: chess.Board = GAME["board"]
                GAME["error"] = ""
                if len(b.move_stack) >= 2:
                    b.pop()
                    b.pop()
                    GAME["san_history"] = GAME["san_history"][:-2]
                elif len(b.move_stack) == 1 and b.turn == GAME["human_color"]:
                    b.pop()
                    GAME["san_history"] = GAME["san_history"][:-1]
                self._send_json(_build_state())
                return

        self.send_error(404)


def main():
    ap = argparse.ArgumentParser(description="Start Team Sagax local Web Chess960 UI.")
    ap.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = ap.parse_args()

    variants.find("standard")
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Sagax Chess960 UI running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping UI...")
    finally:
        _close_bot()
        srv.server_close()


if __name__ == "__main__":
    main()
