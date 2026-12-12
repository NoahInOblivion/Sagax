from pathlib import Path

import chess
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .engine_service import choose_move, replay_game, snapshot
from .schemas import BotMoveRequest, GameRequest, MoveRequest

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "frontend" / "dist"


app = FastAPI(title="Sagax Chess Arena", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "engine": "Sagax (Pure HCE)", "commit": "0e86042"}


def _state(req: GameRequest) -> dict:
    start, board, sans, captured, pgn = replay_game(req)
    return snapshot(req, start, board, sans, captured, pgn)


@app.post("/api/game/state")
async def game_state(req: GameRequest) -> dict:
    return _state(req)


@app.post("/api/game/move")
async def game_move(req: MoveRequest) -> dict:
    start, board, sans, captured, pgn = replay_game(req)
    if board.is_game_over(claim_draw=True):
        raise HTTPException(status_code=409, detail="Game is already over")
    try:
        move = board.parse_uci(req.uci)
        if move not in board.legal_moves:
            raise ValueError("Illegal move")
    except (ValueError, chess.InvalidMoveError, chess.IllegalMoveError, chess.AmbiguousMoveError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    updated = req.model_copy(update={"moves": [*req.moves, board.uci(move, chess960=board.chess960)]})
    return _state(updated)


@app.post("/api/game/bot-move")
async def bot_move(req: BotMoveRequest) -> dict:
    start, board, _, _, _ = replay_game(req)
    if board.is_game_over(claim_draw=True):
        raise HTTPException(status_code=409, detail="Game is already over")
    limit = max(0.10, min(2.00, req.time_limit))
    move, think_ms = await choose_move(board, limit)
    if move not in board.legal_moves:
        raise HTTPException(status_code=500, detail="Sagax returned an illegal move")
    move_uci = board.uci(move, chess960=board.chess960)
    move_san = board.san(move)
    updated = req.model_copy(update={"moves": [*req.moves, move_uci]})
    return {"move_uci": move_uci, "move_san": move_san, "think_ms": think_ms, "state": _state(updated)}


if DIST.is_dir():
    assets = DIST / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def frontend(path: str):
        if path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (DIST / path).resolve()
        if candidate.is_file() and DIST.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(DIST / "index.html")
