"""
Static checks on a submission's source code (no code is run).

A submission is ONE file: bot.py. This reads it with Python's own parser (ast).

ERRORS (disqualify): only things an honest bot never needs:
  * bot.py over the size limit (config.MAX_SUBMISSION_BYTES), or not valid Python
  * imports of banned modules (processes, threads, network, loading packed code
    or data) or of packages the arena doesn't have; chess.engine (runs outside
    engines such as Stockfish)
  * calls of the built-in exec / eval / compile / __import__, os.system & co.,
    and back doors to them (__builtins__, globals(), getattr(os, ...), sys.modules)

WARNINGS (for a person to look at; the bot stays OK):
  * other files next to bot.py (they are never used: the arena keeps bot.py only)
  * very long string / bytes literals (could be packed data)
  * imports of unavailable packages inside `try: ... except ImportError` or
    under `if __name__ == "__main__":` (they never run in the arena)

Names the bot defines itself are never mistaken for built-ins: a bot may have its
own eval(board), or a variable called vars.
"""

import ast
import sys
from pathlib import Path

from . import config

BOT_FILE = "bot.py"
STDLIB = set(sys.stdlib_module_names)
_BACKDOOR_FUNCS = {"globals", "vars", "locals"}          # only when called and not the bot's own
_DUNDERS = config.BANNED_NAMES


def scan(root):
    """Returns (errors, warnings): lists of strings. root: the bot's folder."""
    root = Path(root)
    errors, warnings = [], []

    extra = [p.relative_to(root).as_posix() for p in sorted(root.rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts and p.relative_to(root).as_posix() != BOT_FILE]
    if extra:
        warnings.append(f"ignored (only bot.py is used): {', '.join(extra[:5])}"
                        + (f" and {len(extra) - 5} more" if len(extra) > 5 else ""))

    bot = root / BOT_FILE
    if not bot.is_file():
        errors.append("no bot.py found")
        return errors, warnings
    data = bot.read_bytes()
    if len(data) > config.MAX_SUBMISSION_BYTES:
        errors.append(f"bot.py is {len(data) / 1024:.0f} KB (limit {config.MAX_SUBMISSION_BYTES // 1024} KB)")
    try:
        tree = ast.parse(data, filename=BOT_FILE)     # bytes: honours a BOM / coding line like Python does
    except (SyntaxError, ValueError) as e:
        errors.append(f"bot.py:{getattr(e, 'lineno', '?')}: not valid Python: {e}")
        return errors, warnings
    _Checker(tree, errors, warnings).run()
    return errors, warnings


def _defined_names(tree):
    """Every name the bot binds itself: defs, classes, assignments, arguments, imports..."""
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
        elif isinstance(n, ast.arg):
            names.add(n.arg)
        elif isinstance(n, ast.alias):
            names.add((n.asname or n.name).split(".")[0])
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            names.update(n.names)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            names.add(n.name)
    return names


def _docstrings(tree):
    """ids of docstring nodes: they may be long (and __doc__ is banned, so they can't hold data)."""
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
            first = n.body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                out.add(id(first.value))
    return out


def _is_main_guard(node):
    """if __name__ == "__main__":"""
    t = node.test
    return (isinstance(node, ast.If) and isinstance(t, ast.Compare) and isinstance(t.left, ast.Name)
            and t.left.id == "__name__" and len(t.comparators) == 1
            and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value == "__main__")


def _catches_import_error(node):
    for h in node.handlers:
        types = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
        if h.type is None or any(isinstance(x, ast.Name) and x.id in ("ImportError", "ModuleNotFoundError",
                                                                     "Exception", "BaseException")
                                 for x in types):
            return True
    return False


class _Checker:
    def __init__(self, tree, errors, warnings):
        self.tree, self.errors, self.warnings = tree, errors, warnings
        self.own = _defined_names(tree)
        self.docs = _docstrings(tree)
        self.aliases = {}       # local name -> module, e.g. {"o": "os"} for `import os as o`
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    self.aliases[(a.asname or a.name).split(".")[0]] = a.name.split(".")[0]
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                for a in n.names:       # from os import path as p -> p is (part of) os
                    self.aliases.setdefault(a.asname or a.name, f"{n.module}.{a.name}")

    def run(self):
        self.visit(self.tree, main=False, optional=False)

    # main: inside `if __name__ == "__main__":` (never runs in the arena)
    # optional: inside `try: ... except ImportError:` (a missing package is handled)
    def visit(self, node, main, optional):
        if isinstance(node, ast.If) and _is_main_guard(node):
            for child in node.body:
                self.visit(child, True, optional)
            for child in node.orelse:
                self.visit(child, main, optional)
            return
        if isinstance(node, ast.Try) and _catches_import_error(node):
            for child in node.body:
                self.visit(child, main, True)
            for child in node.handlers + node.orelse + node.finalbody:
                self.visit(child, main, optional)
            return
        self.check(node, main, optional)
        for child in ast.iter_child_nodes(node):
            self.visit(child, main, optional)

    def problem(self, node, msg, main):
        text = f"bot.py:{getattr(node, 'lineno', '?')}: {msg}"
        if main:
            self.warnings.append(text + " (only under __main__: never runs in the arena)")
        else:
            self.errors.append(text)

    def _module_of(self, name):
        return self.aliases.get(name, name).split(".")[0] if name in self.aliases else None

    def check(self, node, main, optional):
        if isinstance(node, ast.Import):
            for a in node.names:
                self.check_module(node, a.name, main, optional)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                self.problem(node, "relative import: bot.py must be self-contained", main)
            elif node.module:
                self.check_module(node, node.module, main, optional)
                top = node.module.split(".")[0]
                for a in node.names:
                    full = f"{node.module}.{a.name}"
                    if full in config.BANNED_SUBMODULES:
                        self.problem(node, f"'{full}' is not allowed (no outside engines)", main)
                    elif a.name in config.BANNED_CALLS.get(top, ()) or (top == "sys" and a.name == "modules"):
                        self.problem(node, f"'{top}.{a.name}' is not allowed", main)
        elif isinstance(node, ast.Name):
            if node.id in _DUNDERS and node.id not in self.own:
                self.problem(node, f"'{node.id}' is not allowed", main)
        elif isinstance(node, ast.Attribute):
            if node.attr in _DUNDERS:
                self.problem(node, f"'.{node.attr}' is not allowed", main)
            elif (node.attr == "modules" and isinstance(node.value, ast.Name)
                  and self._module_of(node.value.id) == "sys"):
                self.problem(node, "'sys.modules' is not allowed", main)
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)) and id(node) not in self.docs:
            if len(node.value) > config.MAX_LITERAL_CHARS:
                self.warnings.append(f"bot.py:{node.lineno}: a {len(node.value)}-character literal: "
                                     f"check it is not packed data")
        elif isinstance(node, ast.Call):
            self.check_call(node, main)

    def check_call(self, node, main):
        f = node.func
        if isinstance(f, ast.Name) and f.id not in self.own:
            if f.id in config.BANNED_CALLS["builtins"] or f.id in _BACKDOOR_FUNCS:
                self.problem(node, f"'{f.id}()' is not allowed", main)
            elif f.id in ("getattr", "setattr", "delattr") and node.args:
                target = node.args[0]
                mod = self._module_of(target.id) if isinstance(target, ast.Name) else None
                name = node.args[1] if len(node.args) > 1 else None
                literal = name.value if isinstance(name, ast.Constant) else None
                if (mod in config.BANNED_CALLS or mod in config.BANNED_MODULES
                        or (mod == "sys" and (literal is None or literal == "modules"))):
                    self.problem(node, f"'{f.id}()' on the '{mod}' module is not allowed", main)
        elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            mod = self._module_of(f.value.id)
            if mod and f.attr in config.BANNED_CALLS.get(mod, ()):
                self.problem(node, f"'{mod}.{f.attr}()' is not allowed", main)

    def check_module(self, node, name, main, optional):
        top = name.split(".")[0]
        if any(name == b or name.startswith(b + ".") for b in config.BANNED_SUBMODULES):
            self.problem(node, f"'import {name}' is not allowed (no outside engines)", main)
        elif top in config.BANNED_MODULES:
            self.problem(node, f"'import {name}' is not allowed", main)
        elif top not in STDLIB and top not in config.ALLOWED_PACKAGES:
            msg = (f"'import {name}': only the standard library, "
                   f"{', '.join(sorted(config.ALLOWED_PACKAGES))} are available in the arena "
                   f"(if {top} is your own file: only bot.py is submitted, so move its code into bot.py)")
            if optional and not main:
                self.warnings.append(f"bot.py:{node.lineno}: {msg} (inside try/except ImportError: "
                                     f"check the bot works without it)")
            else:
                self.problem(node, msg, main)
