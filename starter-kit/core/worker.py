"""
Runs ONE bot inside its own process. Started by bot_runner.py; you never run this yourself.

How it talks to the referee (one JSON message per line):

    worker -> referee   {"type": "ready"}                       bot.py imported fine
    referee -> worker   {"type": "move", "start_fen": ..., "moves": [...],
                         "variant": "standard", "time_limit": 0.25}
    worker -> referee   {"type": "move", "uci": "e2e4"}         the bot's answer
    worker -> referee   {"type": "error", "message": ...}       the bot crashed

The bot's own print() output is sent to stderr, so it can never corrupt
these messages.
"""

import importlib.util
import json
import os
import sys
import traceback


def main():
    bot_file = os.path.abspath(sys.argv[1])
    bot_dir = os.path.dirname(bot_file)

    # Messages to the referee go through a private copy of stdout.
    # Everything the bot prints (fd 1 or sys.stdout) is redirected to stderr.
    proto = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def send(msg):
        proto.write(json.dumps(msg) + "\n")
        proto.flush()

    # Rule variants (variants.py next to this file), loaded under a private name
    # so a bot's own helper module can never shadow it.
    try:
        import chess
        vspec = importlib.util.spec_from_file_location(
            "_cbl_variants", os.path.join(os.path.dirname(os.path.abspath(__file__)), "variants.py"))
        variants = importlib.util.module_from_spec(vspec)
        sys.modules["_cbl_variants"] = variants
        vspec.loader.exec_module(variants)
    except BaseException:
        send({"type": "error", "message": "arena worker failed to start:\n" + traceback.format_exc(limit=8)})
        return

    # The bot's folder comes first on the path, so its helper modules import normally.
    sys.path[0] = bot_dir
    os.chdir(bot_dir)

    try:
        spec = importlib.util.spec_from_file_location("bot", bot_file)
        module = importlib.util.module_from_spec(spec)
        sys.modules["bot"] = module
        spec.loader.exec_module(module)
        get_move = getattr(module, "get_move", None)
        if not callable(get_move):
            send({"type": "error", "message": "bot.py does not define a function get_move(board, time_limit)"})
            return
    except BaseException:
        send({"type": "error", "message": "bot.py failed to import:\n" + traceback.format_exc(limit=8)})
        return

    send({"type": "ready"})

    for line in sys.stdin:
        req = json.loads(line)
        if req.get("type") == "quit":
            return
        try:
            cls = variants.find(req.get("variant", "standard"))
            board = cls(req["start_fen"], chess960=True)
            for uci in req["moves"]:
                board.push_uci(uci)

            move = get_move(board, float(req["time_limit"]))

            if not isinstance(move, chess.Move):
                send({"type": "error",
                      "message": f"get_move returned {type(move).__name__} ({move!r}), not a chess.Move"})
            else:
                send({"type": "move", "uci": move.uci()})
        except BaseException:
            send({"type": "error", "message": "get_move crashed:\n" + traceback.format_exc(limit=8)})


if __name__ == "__main__":
    main()
