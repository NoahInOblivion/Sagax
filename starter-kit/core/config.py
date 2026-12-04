"""
Competition settings. These match the official arena exactly.
"""

# Seconds a bot may think per move, by round.
# Kept short on purpose: the league is about simple, hand-written search + evaluation.
TIME_PER_MOVE = {"round1": 0.25, "round2": 0.5, "round3": 1.0}
DEFAULT_TIME_PER_MOVE = TIME_PER_MOVE["round1"]

# Extra allowance for process overhead before a move counts as a timeout.
TIME_TOLERANCE = 0.05

# Seconds allowed to import bot.py (including any set-up code at the top level, e.g. building tables).
IMPORT_TIMEOUT = 5.0

# A game that reaches this many plies (half-moves) is a draw.
MAX_PLIES = 200

# Submission limits. A submission is ONE file, bot.py (zipped), of at most 100 KB.
MAX_SUBMISSION_BYTES = 100 * 1024
MEMORY_LIMIT_MB = 256      # python + chess + numpy alone use ~40 MB; bots keep big caches

# String / bytes literals longer than this are flagged for a person to look at (packed data?).
# A warning only: the 100 KB limit on bot.py is what caps embedded data.
MAX_LITERAL_CHARS = 2000

# Third-party packages available in the arena. Everything else must be the standard library.
ALLOWED_PACKAGES = {"chess", "numpy"}

# Standard-library modules that are not allowed (no extra processes, threads, network or code loading).
BANNED_MODULES = {
    "subprocess", "multiprocessing", "threading", "_thread", "concurrent", "asyncio",
    "socket", "ssl", "http", "urllib", "ftplib", "smtplib", "telnetlib", "xmlrpc",
    "ctypes", "importlib", "pty", "signal", "webbrowser",
    # no loading code or data packed into the source (weights, books, hidden engines)
    "builtins", "pickle", "marshal", "shelve", "copyreg", "dbm", "sqlite3",
    "base64", "binascii", "codecs", "zlib", "gzip", "bz2", "lzma", "zipfile", "tarfile", "zipimport",
    "runpy", "code", "codeop",
}

# Banned parts of allowed packages: chess.engine runs outside engines such as Stockfish.
# (chess.polyglot / syzygy / gaviota stay allowed: zobrist_hash is common, and books and
# endgame tables are files, which a bot.py-only submission cannot bring.)
BANNED_SUBMODULES = {"chess.engine"}

# Names that give a back door to banned modules or calls (also globals() / vars() / locals(),
# unless the bot defines a name like that itself; see core/checks.py).
BANNED_NAMES = {"__builtins__", "__import__", "__loader__", "__spec__", "__doc__",
                "__subclasses__", "__globals__", "__code__", "__closure__"}   # classic sandbox-escape routes

# Banned calls: os.system(...), exec(...), etc.
BANNED_CALLS = {
    "os": {"system", "popen", "fork", "forkpty", "kill", "killpg", "execv", "execve",
           "execl", "execle", "execlp", "execlpe", "execvp", "execvpe",
           "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve",
           "spawnvp", "spawnvpe", "posix_spawn", "posix_spawnp"},
    "builtins": {"exec", "eval", "compile", "__import__"},
}
