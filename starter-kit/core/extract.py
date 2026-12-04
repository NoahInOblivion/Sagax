"""
Taking the bot out of an upload. Shared by the arena (arena/submissions.py) and the
kit's validate.py, so both treat a submission in exactly the same way.

A submission is ONE file, bot.py. Packaging is lenient, so nobody is disqualified for
how they zipped: bot.py anywhere in the zip, a single misnamed .py file, or a bare .py
upload are all accepted. An optional README.md is kept for the judges; it never runs.
"""

import ast
import zipfile
from pathlib import Path, PurePosixPath

from . import config

SKIP = {"__pycache__", "__MACOSX", ".git", ".DS_Store", "venv", ".venv", ".ipynb_checkpoints"}


class BadZip(Exception):
    pass


def extract_bot(upload, dest):
    """
    Write the team's bot file to dest; return (name it had in the upload, [other files ignored]).

    Lenient on packaging, so nobody is disqualified for how they zipped:
      * bot.py anywhere in the zip (the shallowest one); a .venv, .git, tests, README ... are ignored
      * no bot.py but exactly one .py file (e.g. Bot.py, my_bot.py, bot.py.py): that file is used
      * an upload that is a plain Python file rather than a zip: used as it is
    Raises BadZip with the reason (-> DQ) if no single bot file can be found.
    """
    upload = Path(upload)
    if not zipfile.is_zipfile(upload):
        data = upload.read_bytes()
        try:
            ast.parse(data)
        except (SyntaxError, ValueError):
            raise BadZip("cannot extract: not a zip file (nor a Python file)")
        dest.write_bytes(data)
        dest.chmod(0o644)
        return "upload (a .py file, not a zip)", []
    try:
        with zipfile.ZipFile(upload) as z:
            files = [i for i in z.infolist() if not i.is_dir()]
            for i in files:      # no zip tool makes these: a crafted upload
                rel = PurePosixPath(i.filename.replace("\\", "/"))
                if rel.is_absolute() or ".." in rel.parts or ":" in i.filename:
                    raise BadZip(f"unsafe path in zip: {i.filename}")
            usable = [i for i in files if not (SKIP | {"__pycache__"}) & set(_parts(i))]
            bots = [i for i in usable if _parts(i)[-1] == "bot.py"]
            if not bots:
                bots = [i for i in usable if _parts(i)[-1].lower() == "bot.py"]
            if not bots:
                py = [i for i in usable if _parts(i)[-1].lower().endswith(".py")]
                if len(py) != 1:
                    raise BadZip("no bot.py found" + (f" ({len(py)} .py files: "
                                                       f"{', '.join(i.filename for i in py[:5])})" if py else ""))
                bots = py
            depth = min(len(_parts(i)) for i in bots)
            top = [i for i in bots if len(_parts(i)) == depth]
            if len(top) > 1:
                raise BadZip(f"several bot.py files: {', '.join(i.filename for i in top[:5])}")
            chosen = top[0]
            if chosen.file_size > 20 * config.MAX_SUBMISSION_BYTES:     # don't even unpack it
                raise BadZip(f"bot.py is {chosen.file_size / 1024:.0f} KB "
                             f"(limit {config.MAX_SUBMISSION_BYTES // 1024} KB)")
            dest.write_bytes(z.read(chosen))
    except (zipfile.BadZipFile, RuntimeError, OSError, EOFError) as ex:   # RuntimeError: encrypted zip
        raise BadZip(f"cannot extract: {ex}")
    dest.chmod(0o644)
    others = [i.filename for i in usable if i is not chosen and not _is_doc(_parts(i)[-1])]
    return chosen.filename, others


def extract_readme(upload, dest, max_bytes=200 * 1024):
    """
    Save the team's README (README.md / readme.txt, the shallowest one) to dest for the judges.
    It never goes near the bot: dest is outside the bots folder. Returns True if one was saved.
    """
    try:
        if not zipfile.is_zipfile(upload):
            return False
        with zipfile.ZipFile(upload) as z:
            docs = [i for i in z.infolist() if not i.is_dir()
                    and not (SKIP | {"__pycache__"}) & set(_parts(i))
                    and _parts(i)[-1].lower() in ("readme.md", "readme.txt", "readme")
                    and i.file_size <= max_bytes]
            if not docs:
                return False
            best = min(docs, key=lambda i: len(_parts(i)))
            dest.write_bytes(z.read(best))
            return True
    except (zipfile.BadZipFile, RuntimeError, OSError, EOFError):
        return False


def _is_doc(name):
    """README.md, notes.txt, LICENSE ...: harmless, not worth a warning."""
    n = name.lower()
    return n.endswith((".md", ".txt", ".rst")) or n.startswith(("license", "readme", ".ds_store"))


def _parts(info):
    return PurePosixPath(info.filename.replace("\\", "/")).parts
