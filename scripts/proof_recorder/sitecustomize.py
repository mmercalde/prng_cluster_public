"""Bootstrap for d7b's Python audit stream. Imported only in recorded children."""

import atexit
import importlib.machinery
import importlib.util
import json
import os
import sys
import time

_SPOOL = os.environ.get("D7B_SPOOL")
_CONTEXT = tuple(os.environ.get("D7B_" + key) for key in ("PROOF", "COPY", "SUITE"))
_busy = False
_fd = None
_seen = set()


def _write(kind, *fields):
    frame = json.dumps([kind, *fields], ensure_ascii=True).encode() + b"\n"
    if os.write(_fd, frame) != len(frame):
        raise OSError("short d7b audit write")


def _start():
    global _fd, _busy, _seen
    _busy = True
    try:
        if _fd is not None:
            os.close(_fd)
        stamp = time.time_ns()
        name = f"{os.getpid()}-{stamp}.jsonl"
        _fd = os.open(os.path.join(_SPOOL, name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        _seen = set()
        _write("start", *_CONTEXT, os.getpid(), os.getppid(), stamp, sys.executable)
    finally:
        _busy = False


def _finish():
    _write("end", len(_seen))
    os.close(_fd)


def _audit(event, args):
    global _busy
    if _busy:
        return
    index = {
        "open": 0, "import": 1, "compile": 1,
        "exec": 0, "subprocess.Popen": 0, "os.exec": 0,
        "os.posix_spawn": 0, "os.system": 0, "mmap.__new__": 0,
        "sqlite3.connect": 0,
    }.get(event)
    if index is None:
        return
    _busy = True
    try:
        value = args[index]
        if event == "exec":
            value = value.co_filename
        if isinstance(value, (str, bytes)):
            value = os.fsdecode(value)
        elif isinstance(value, int):
            try:
                value = os.readlink(f"/proc/self/fd/{value}")
            except OSError:
                value = f"<fd:{value}>"
        else:
            return
        key = (event, value, os.getcwd())
        if key not in _seen:
            _write("event", *key)
            _seen.add(key)
    finally:
        _busy = False


if _SPOOL:
    _start()
    sys.addaudithook(_audit)
    os.register_at_fork(after_in_child=_start)
    atexit.register(_finish)
    # Retain a sitecustomize supplied by the original startup path.
    here = os.path.realpath(os.path.dirname(__file__))
    other = importlib.machinery.PathFinder.find_spec(
        "sitecustomize", [entry for entry in sys.path if os.path.realpath(entry) != here]
    )
    if other is not None and other.loader is not None:
        module = importlib.util.module_from_spec(other)
        sys.modules[__name__] = module
        other.loader.exec_module(module)
