"""
Plays one game between two players and decides the result.

The referee keeps the ONLY real board. Bots receive the position, send back
a move, and the referee checks it is legal before playing it. Any failure
(illegal move, timeout, crash, invalid return value) loses the game at once.
"""

from dataclasses import dataclass, field

import chess
import chess.pgn

from . import config
from .bot_runner import BotFailure
from .positions import start_board

REASONS = {
    chess.Termination.CHECKMATE: "checkmate",
    chess.Termination.STALEMATE: "stalemate",
    chess.Termination.INSUFFICIENT_MATERIAL: "insufficient material",
    chess.Termination.SEVENTYFIVE_MOVES: "75-move rule",
    chess.Termination.FIVEFOLD_REPETITION: "fivefold repetition",
    chess.Termination.FIFTY_MOVES: "50-move rule",
    chess.Termination.THREEFOLD_REPETITION: "threefold repetition",
    chess.Termination.VARIANT_WIN: "variant win",
    chess.Termination.VARIANT_LOSS: "variant loss",
    chess.Termination.VARIANT_DRAW: "variant draw",
}


@dataclass
class GameResult:
    result: str                 # "1-0", "0-1" or "1/2-1/2"
    reason: str                 # e.g. "checkmate", "timeout (Black)", "200-ply limit"
    plies: int
    pgn: str
    position_id: int
    error: str = ""             # details when a bot failed
    think_times: dict = field(default_factory=dict)   # name -> list of seconds per move

    def score_for(self, white: bool):
        if self.result == "1/2-1/2":
            return 0.5
        return 1.0 if (self.result == "1-0") == white else 0.0


def game_over(board):
    """
    The game's Outcome, or None if it goes on.

    Draws by threefold repetition and the 50-move rule are applied
    automatically, but only once they have actually HAPPENED: the position
    has occurred 3 times / 100 half-moves have passed. (python-chess's
    outcome(claim_draw=True) would also end the game when the side to move
    merely COULD repeat, taking the decision away from a winning side.)
    Variants can change these rules by overriding the board methods.
    """
    outcome = board.outcome()
    if outcome:
        return outcome
    if board.is_fifty_moves():
        return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
    if board.is_repetition(3):
        return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    return None


def play_game(white, black, position_id, time_limit=config.DEFAULT_TIME_PER_MOVE,
              variant="standard", max_plies=config.MAX_PLIES, on_move=None, event="Chessbot League"):
    """
    white, black : BotProcess or HumanPlayer (anything with start/request_move/close)
    on_move      : optional callback(board, move, seconds) for printing progress
    """
    board = start_board(position_id, variant)
    start_fen = board.fen()
    players = {chess.WHITE: white, chess.BLACK: black}
    times = {white.name: [], black.name: []}
    result = reason = error = None

    # 1. Start both bots. A bot that fails to load loses.
    failed = {}
    for color, p in players.items():
        try:
            p.start()
        except BotFailure as e:
            failed[color] = e
    if failed:
        for p in players.values():
            p.close()
        if len(failed) == 2:
            result, reason = "1/2-1/2", "both bots failed to load"
        else:
            color, e = next(iter(failed.items()))
            result = "0-1" if color == chess.WHITE else "1-0"
            reason = f"failed to load ({'White' if color else 'Black'})"
        error = "; ".join(e.message for e in failed.values())
        return _finish(board, start_fen, white, black, result, reason, error, position_id, times, event)

    # 2. Play until the game ends.
    try:
        while True:
            outcome = game_over(board)
            if outcome:
                result, reason = outcome.result(), REASONS.get(outcome.termination, outcome.termination.name.lower())
                if outcome.winner is not None and outcome.termination in (chess.Termination.VARIANT_WIN,
                                                                          chess.Termination.VARIANT_LOSS):
                    reason = f"variant win ({'White' if outcome.winner == chess.WHITE else 'Black'})"
                break
            if board.ply() >= max_plies:
                result, reason = "1/2-1/2", f"{max_plies}-ply limit"
                break

            mover = players[board.turn]
            side = "White" if board.turn else "Black"
            loss = "0-1" if board.turn == chess.WHITE else "1-0"
            try:
                answer = mover.request_move(start_fen, [m.uci() for m in board.move_stack], time_limit, variant)
            except BotFailure as e:
                result, reason, error = loss, f"{e.reason} ({side})", e.message
                break

            try:
                move = chess.Move.from_uci(answer.uci)
            except ValueError:
                move = None
            if move is None or move not in board.legal_moves:
                result, reason = loss, f"illegal move ({side})"
                error = f"{mover.name} played {answer.uci!r}, which is not legal in {board.fen()}"
                break

            times[mover.name].append(answer.seconds)
            if on_move:
                on_move(board, move, answer.seconds)
            board.push(move)
    finally:
        for p in players.values():
            p.close()

    return _finish(board, start_fen, white, black, result, reason, error, position_id, times, event)


def _finish(board, start_fen, white, black, result, reason, error, position_id, times, event):
    game = chess.pgn.Game.from_board(board)
    game.headers.update({
        "Event": event, "White": white.name, "Black": black.name, "Result": result,
        "Termination": reason, "Chess960Position": str(position_id),
    })
    if error:
        game.headers["Error"] = error.strip().splitlines()[-1][:200]
    return GameResult(result, reason, board.ply(), str(game), position_id, error or "", times)
