"""Shared helpers for attack s404a (real processes, real git, throwaway repos under /tmp)."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(os.environ.get("S404A_SCRIPT", ROOT / "scripts" / "owner_land.py"))


def load():
    spec = importlib.util.spec_from_file_location("owner_land_s404a", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


STUB = r'''
import os, sys
sys.stdout.write("ready %d\n" % os.getpid()); sys.stdout.flush()
for line in sys.stdin:
    cmd, _, arg = line.strip().partition(" ")
    if cmd == "cd":
        os.chdir(arg)
    sys.stdout.write("ok\n"); sys.stdout.flush()
'''

GITENV = {"GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": "a@a", "GIT_COMMITTER_NAME": "a",
          "GIT_COMMITTER_EMAIL": "a@a", "LC_ALL": "C"}


def git(*args, cwd=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GITENV)
    subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True)


def make_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    git("init", "-q", "-b", "main", str(path))
    (path / "scripts").mkdir(exist_ok=True)
    (path / "scripts" / "f.txt").write_text("x\n")
    git("add", "-A", cwd=path)
    git("commit", "-q", "-m", "init", cwd=path)
    return path


def stub_file(base: Path, name="scripts_coordinator.py") -> Path:
    d = base / f"stubbin-{uuid.uuid4().hex[:8]}"
    d.mkdir(parents=True)
    f = d / name
    f.write_text(STUB)
    return f


def find_pid(token: str, timeout=10.0) -> int:
    end = time.time() + timeout
    while time.time() < end:
        for d in Path("/proc").iterdir():
            if not d.name.isdigit():
                continue
            try:
                argv = (d / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if argv and os.path.basename(argv[0].decode()).startswith("python") and \
                    token.encode() in argv:
                return int(d.name)
        time.sleep(0.05)
    raise RuntimeError(f"no process with token {token}")


class Coord:
    """A coordinator-named python process sitting in `cwd`; `prefix` wraps it (e.g. unshare)."""

    def __init__(self, base: Path, cwd: Path, prefix=None, shell_pre="", name="scripts_coordinator.py"):
        self.token = "tok" + uuid.uuid4().hex
        self.stub = stub_file(base, name)
        py = sys.executable
        if prefix is None:
            self.p = subprocess.Popen([py, str(self.stub), self.token], cwd=str(cwd),
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        else:
            cmd = f"{shell_pre} cd {cwd} && exec {py} {self.stub} {self.token}"
            self.p = subprocess.Popen([*prefix, "sh", "-c", cmd], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, text=True)
        line = self.p.stdout.readline()
        assert line.startswith("ready"), line
        self.pid = find_pid(self.token)
        self.argv = [py, str(self.stub), self.token]

    def cd(self, path):
        self.p.stdin.write(f"cd {path}\n"); self.p.stdin.flush()
        assert self.p.stdout.readline().strip() == "ok"

    def close(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        try:
            self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.p.kill()


def check(mod, repo: Path, coord_pid: int, argv):
    deps = mod.Deps(processes=lambda: [(coord_pid, argv)], self_pid=-1, env={})
    return mod.check_processes(deps, repo)


def verdict(probs, ignored):
    if ignored and not probs:
        return "ignored"
    if probs and not ignored:
        return "unknown" if "working directory unknown" in probs[0] else "refused"
    return f"mixed {probs} {ignored}"
