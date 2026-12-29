"""s958a (Beta R2 Q1 and finding 2): the dispatch tells the loop workspace once, on the bound real-mode workspace of
tests/test_loop_real_mode.py (its fixture `real`, written by make_loop_workspace.py create --real). Everything is made
up inside the test's temporary folder. Nothing here measures hit rate."""
import errno
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_loop_real_mode import Real, no_network, real  # noqa: E402,F401
from agents import watcher_dispatch as dispatch         # noqa: E402
from agents import watcher_loop as WL                   # noqa: E402


@pytest.mark.parametrize("state", ["real", "EIO", "directory", "dangling", "mode real alone", "replay", "none",
                                   "mode replay alone", "replay of another folder"])
def test_the_workspace_is_told_once(real, monkeypatch, state):
    monkeypatch.chdir(real.ws)
    WL.require_real_binding(real.load())                # the bound real workspace of Beta's fixture
    path = real.ws / WL.MARKER_NAME
    raw = path.read_bytes()
    if state == "directory":
        path.unlink()
        path.mkdir()
    elif state == "dangling":
        path.unlink()
        path.symlink_to(real.ws / "nowhere.json")
    elif state == "mode real alone":
        path.write_text(json.dumps({"mode": "real"}))
    elif state == "replay":
        real.marker(lambda m: m.update(mode="replay"))
    elif state == "mode replay alone":
        path.write_text(json.dumps({"mode": "replay"}))
    elif state == "replay of another folder":  # [s967a] a practice marker copied over
        real.marker(lambda m: m.update(mode="replay", workspace=str(real.ws.parent)))
    elif state == "none":
        path.unlink()
    reads, read = [], Path.read_bytes

    def counted(self):
        if self.name == WL.MARKER_NAME:
            reads.append(1)
            if state == "EIO" and len(reads) == 1:
                raise OSError(errno.EIO, "made-up marker read fault", str(self))
        return read(self)

    monkeypatch.setattr(Path, "read_bytes", counted)
    kind, seen = dispatch._workspace_kind()
    if state in ("real", "replay"):
        assert (kind, seen["path"]) == ("pair" if state == "real" else "single", str(path))
        assert seen["sha256"] == hashlib.sha256(read(path)).hexdigest()
        if state == "real":
            assert seen["sha256"] == hashlib.sha256(raw).hexdigest()
    elif state == "none":
        assert (kind, seen) == ("pair", "absent") and not reads
    else:
        assert kind == "unknown" and "cannot be told for a workspace" in seen, seen
        assert ("made-up marker read fault" in seen) == (state == "EIO")
        assert ("NOT_A_LOOP_WORKSPACE" in seen) == (state in ("mode real alone", "mode replay alone"))
        assert ("WORKSPACE_PATH_MISMATCH" in seen) == (state == "replay of another folder")
