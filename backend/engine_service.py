import asyncio
import importlib.util
import io
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import chess.variant
from fastapi import HTTPException

from .schemas import GameRequest

ROOT = Path(__file__).resolve().parents[1]
BOT_PATH = ROOT / "sagax" / "bot.py"
_spec = importlib.util.spec_from_file_location("sagax_submission_bot", BOT_PATH)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"Could not load Sagax from {BOT_PATH}")
_bot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bot)

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sagax-engine")
_engine_lock = asyncio.Lock()

VARIANT_CLASSES: dict[str, type[chess.Board]] = {
    "standard": chess.Board,
    "chess960": chess.Board,
    "threecheck": chess.variant.ThreeCheckBoard,
    "kingofthehill": chess.variant.KingOfTheHillBoard,
    "atomic": chess.variant.AtomicBoard,
    "crazyhouse": chess.variant.CrazyhouseBoard,
    "racingkings": chess.variant.RacingKingsBoard,
    "antichess": chess.variant.AntichessBoard,
    "horde": chess.variant.HordeBoard,
}

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def _new_board(variant: str, start_fen: str | None, position_id: int | None) -> chess.Board:
    cls = VARIANT_CLASSES[variant]
    try:
        if start_fen:
            return cls(start_fen, chess960=variant == "chess960") if variant in ("standard", "chess960") else cls(start_fen)
        if variant == "chess960":
            board = chess.Board.from_chess960_pos(518 if position_id is None else position_id)
            board.chess960 = True
            return board
        return cls()
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid starting FEN: {exc}") from exc


def _uci(board: chess.Board, move: chess.Move) -> str:
    return board.uci(move, chess960=board.chess960)


def _castle_geometry(board: chess.Board, move: chess.Move) -> dict[str, str | None]:
    if not board.is_castling(move):
        return {"castle_king_to": None, "castle_rook_from": None, "castle_rook_to": None}
    rank = chess.square_rank(move.from_square)
    if board.chess960:
        rook_from = move.to_square
        kingside = chess.square_file(rook_from) > chess.square_file(move.from_square)
    else:
        kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)
        rook_from = chess.square(7 if kingside else 0, rank)
    king_to = chess.square(6 if kingside else 2, rank)
    rook_to = chess.square(5 if kingside else 3, rank)
    return {
        "castle_king_to": chess.square_name(king_to),
        "castle_rook_from": chess.square_name(rook_from),
        "castle_rook_to": chess.square_name(rook_to),
    }


def _move_info(board: chess.Board, move: chess.Move) -> dict[str, Any]:
    is_castling = board.is_castling(move)
    castle = _castle_geometry(board, move)
    visual_to = castle["castle_king_to"] or chess.square_name(move.to_square)
    return {
        "uci": _uci(board, move),
        "san": board.san(move),
        "from": "" if move.drop else chess.square_name(move.from_square),
        "to": visual_to,
        "visual_to": visual_to,
        "promotion": chess.piece_symbol(move.promotion) if move.promotion else None,
        "drop": chess.piece_symbol(move.drop).upper() if move.drop else None,
        "is_capture": board.is_capture(move),
        "is_castling": is_castling,
        **castle,
    }


def replay_game(request: GameRequest) -> tuple[chess.Board, chess.Board, list[str], dict[str, list[str]], str]:
    start = _new_board(request.variant, request.start_fen, request.position_id)
    board = start.copy(stack=False)
    game = chess.pgn.Game()
    game.setup(start)
    game.headers["Variant"] = request.variant
    node = game
    sans: list[str] = []
    captured: dict[str, list[str]] = {"white": [], "black": []}
    normalized: list[str] = []
    try:
        for uci in request.moves:
            move = board.parse_uci(uci)
            if move not in board.legal_moves:
                raise ValueError(f"Illegal move: {uci}")
            san = board.san(move)
            mover = board.turn
            before = board.piece_map()
            was_capture = board.is_capture(move)
            was_en_passant = board.is_en_passant(move)
            node = node.add_variation(move)
            board.push(move)
            after = board.piece_map()
            if board.uci(move, chess960=board.chess960) != uci:
                # Accept equivalent legal UCI spellings and retain canonical form.
                uci = board.uci(move, chess960=board.chess960)
            normalized.append(uci)
            sans.append(san)
            if request.variant == "atomic":
                removed = [piece for sq, piece in before.items() if sq not in after]
                captured["white" if mover == chess.WHITE else "black"].extend(
                    piece.symbol().upper() if piece.color == chess.WHITE else piece.symbol().lower()
                    for piece in removed
                    if piece.color != mover
                )
            elif was_capture:
                capture_square = move.to_square
                if was_en_passant:
                    capture_square = move.to_square - 8 if mover == chess.WHITE else move.to_square + 8
                piece = before.get(capture_square)
                if piece:
                    captured["white" if mover == chess.WHITE else "black"].append(
                        piece.symbol().upper() if piece.color == chess.WHITE else piece.symbol().lower()
                    )
    except (ValueError, chess.InvalidMoveError, chess.IllegalMoveError, chess.AmbiguousMoveError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return start, board, sans, captured, game.accept(exporter)


async def choose_move(board: chess.Board, time_limit: float) -> tuple[chess.Move, float]:
    loop = asyncio.get_running_loop()
    async with _engine_lock:
        started = loop.time()
        move = await loop.run_in_executor(_executor, _bot.get_move, board, time_limit)
        return move, (loop.time() - started) * 1000.0


def _white_eval(board: chess.Board) -> int:
    try:
        score = _bot._evaluate_standard(board) if type(board) is chess.Board or board.chess960 else _bot._evaluate_variant(board)
        white_score = score if board.turn == chess.WHITE else -score
        return max(-10000, min(10000, int(white_score))) if math.isfinite(white_score) else 0
    except (ArithmeticError, ValueError, IndexError):
        return 0


def _last_move(board: chess.Board) -> dict[str, Any] | None:
    if not board.move_stack:
        return None
    move = board.peek()
    prev = board.copy(stack=True)
    prev.pop()
    info = _move_info(prev, move)
    info["blast_squares"] = []
    if isinstance(board, chess.variant.AtomicBoard) and info["is_capture"]:
        center = move.to_square
        if prev.is_en_passant(move):
            center = move.to_square - 8 if prev.turn == chess.WHITE else move.to_square + 8
        info["blast_squares"] = [
            chess.square_name(sq)
            for sq in chess.scan_forward(chess.BB_KING_ATTACKS[center] | chess.BB_SQUARES[center])
        ]
    return info


def snapshot(
    request: GameRequest,
    start: chess.Board,
    board: chess.Board,
    sans: list[str],
    captured: dict[str, list[str]],
    pgn: str,
) -> dict[str, Any]:
    legal_moves = [_move_info(board, move) for move in board.legal_moves] if not board.is_game_over(claim_draw=True) else []
    by_square: dict[str, list[dict[str, Any]]] = {}
    for move in legal_moves:
        key = move["from"] or f"@{move['drop']}"
        by_square.setdefault(key, []).append(move)
    in_check = board.is_check()
    king = board.king(board.turn) if in_check else None
    outcome = board.outcome(claim_draw=True)
    termination = outcome.termination.name.lower().replace("_", " ") if outcome else None
    result = outcome.result() if outcome else "*"
    pockets = None
    if isinstance(board, chess.variant.CrazyhouseBoard):
        pockets = {
            color: {chess.piece_symbol(pt).upper(): board.pockets[chess.WHITE if color == "white" else chess.BLACK].count(pt) for pt in range(chess.PAWN, chess.KING)}
            for color in ("white", "black")
        }
    checks = None
    if isinstance(board, chess.variant.ThreeCheckBoard):
        checks = {"white": board.remaining_checks[chess.WHITE], "black": board.remaining_checks[chess.BLACK]}
    white_value = sum(PIECE_VALUES[p.piece_type] for p in board.piece_map().values() if p.color == chess.WHITE)
    black_value = sum(PIECE_VALUES[p.piece_type] for p in board.piece_map().values() if p.color == chess.BLACK)
    for color, pocket in ((chess.WHITE, "white"), (chess.BLACK, "black")):
        if pockets:
            board_pocket = board.pockets[color]
            value = sum(PIECE_VALUES[pt] * board_pocket.count(pt) for pt in range(chess.PAWN, chess.KING))
            if color == chess.WHITE:
                white_value += value
            else:
                black_value += value
    return {
        "variant": request.variant,
        "position_id": request.position_id,
        "start_fen": start.fen(en_passant="fen", shredder=start.chess960),
        "fen": board.fen(en_passant="fen", shredder=board.chess960),
        "pieces": {
            chess.square_name(square): ("w" if piece.color == chess.WHITE else "b") + piece.symbol().upper()
            for square, piece in board.piece_map().items()
        },
        "turn": "white" if board.turn == chess.WHITE else "black",
        "in_check": in_check,
        "check_square": chess.square_name(king) if king is not None else None,
        "legal_moves": legal_moves,
        "legal_moves_by_square": by_square,
        "pockets": pockets,
        "remaining_checks": checks,
        "captured_material": {
            "by_white": captured["white"],
            "by_black": captured["black"],
            "white_value": white_value,
            "black_value": black_value,
            "diff": white_value - black_value,
        },
        "eval_cp": _white_eval(board),
        "game_over": outcome is not None,
        "result": result,
        "termination": termination,
        "pgn": pgn,
        "san_history": sans,
        "last_move": _last_move(board),
        "ply": len(board.move_stack),
    }
