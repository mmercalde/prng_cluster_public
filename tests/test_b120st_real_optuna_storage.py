#!/usr/bin/env python3
"""B120 follow-up (live study storage per child), attack s465a: real-Optuna checks.

tests/test_b120_default_obj_scratch.py proves the routing with a SQLite study double and a faked
pinned arm. These two tests run the real G-DEFAULT-OBJ gate (`--only G-DEFAULT-OBJ`) of this
checkout's tests/test_step1_random_screen.py with the real Optuna stack:

1. test_real_gate_leaves_checkout_store_untouched: the gate passes, and the checkout's
   optuna_studies/ and every window_opt_*.db under the checkout are the same before and after.
   The B120 follow-up removed the parent's CREATED clean-up of the live studies, so a launcher
   that stored them in the checkout again would now leave them there with the gate still green.
2. test_two_invocations_one_checkout_same_child_clock: two invocations in this one checkout, each
   with its own S90D_SCRATCH, started together, with every G-DEFAULT-OBJ child's time.time()
   starting at the same epoch (a sitecustomize in a scratch folder, children only), so the live
   studies get the same window_opt_<int(time)> names. Both must pass. On the launcher before the
   follow-up the second live create_study raises DuplicatedStudyError (DEF-ran).

Synthetic fixtures only (the gate's own), CPU only (CUDA_VISIBLE_DEVICES=''), no draw data.
Scratch under $B120ST_TEST_SCRATCH_BASE or <checkout>/data, removed on pass. Skips (exit 0, SKIP
line) when Optuna is not importable. Script form and pytest form.
"""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RS = os.path.join(HERE, "test_step1_random_screen.py")

_FORCED_CLOCK = r'''
import os, sys
if sys.argv and sys.argv[0].endswith("default_obj_child.py") and os.environ.get("B120ST_EPOCH"):
    import time as _t
    _real = _t.time
    _start = _real()
    _t.time = lambda: float(os.environ["B120ST_EPOCH"]) + (_real() - _start)
'''


def _have_optuna():
    return importlib.util.find_spec("optuna") is not None


def _scratch_parent():
    base = os.environ.get("B120ST_TEST_SCRATCH_BASE") or os.path.join(ROOT, "data")
    os.makedirs(base, exist_ok=True)
    return base


def _store_state(exclude):
    d = os.path.join(ROOT, "optuna_studies")
    listing = sorted(os.listdir(d)) if os.path.isdir(d) else None
    dbs = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [n for n in dirnames if n != ".git" and os.path.join(dirpath, n) != exclude]
        dbs += [os.path.join(dirpath, f) for f in filenames
                if f.startswith("window_opt_") and f.endswith(".db")]
    return listing, sorted(dbs)


def _gate(scratch, extra_env=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", S90D_SCRATCH=scratch, PYTHONDONTWRITEBYTECODE="1")
    env.update(extra_env or {})
    return subprocess.Popen([sys.executable, "-B", "-u", RS, "--only", "G-DEFAULT-OBJ"], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _skip(why):
    try:
        import pytest
        pytest.skip(why)
    except ImportError:
        raise _Skip(why)


class _Skip(Exception):
    pass


def test_real_gate_leaves_checkout_store_untouched():
    if not _have_optuna():
        _skip("optuna not importable")
    parent = tempfile.mkdtemp(prefix="b120st_store_", dir=_scratch_parent())
    try:
        before = _store_state(parent)
        p = _gate(os.path.join(parent, "s"))
        out, _ = p.communicate(timeout=900)
        after = _store_state(parent)
        assert p.returncode == 0 and "PASS G-DEFAULT-OBJ" in out, out[-1500:]
        assert before == after, f"checkout study store changed: before={before} after={after}"
    finally:
        shutil.rmtree(parent, ignore_errors=True)


def test_two_invocations_one_checkout_same_child_clock():
    if not _have_optuna():
        _skip("optuna not importable")
    parent = tempfile.mkdtemp(prefix="b120st_pair_", dir=_scratch_parent())
    try:
        hook = os.path.join(parent, "hook")
        os.makedirs(hook)
        with open(os.path.join(hook, "sitecustomize.py"), "w") as f:
            f.write(_FORCED_CLOCK)
        pp = os.pathsep.join([hook] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
        extra = {"PYTHONPATH": pp, "B120ST_EPOCH": "1700000000.3"}
        before = _store_state(parent)
        procs = [_gate(os.path.join(parent, f"s{i}"), extra) for i in (1, 2)]
        outs = [p.communicate(timeout=900)[0] for p in procs]
        after = _store_state(parent)
        for i, (p, out) in enumerate(zip(procs, outs), 1):
            assert p.returncode == 0 and "PASS G-DEFAULT-OBJ" in out, f"invocation {i}: {out[-1500:]}"
        assert before == after, f"checkout study store changed: before={before} after={after}"
        # the forced clock took effect: the two pinned arms share at least one study name (start
        # jitter under load can still split one of the two names across a second boundary)
        names = [set(os.listdir(os.path.join(parent, f"s{i}", "head_src", "optuna_studies"))) for i in (1, 2)]
        assert names[0] & names[1], f"clock not forced, no shared study name: {names}"
    finally:
        shutil.rmtree(parent, ignore_errors=True)


if __name__ == "__main__":
    bad = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}", flush=True)
            except _Skip as e:
                print(f"SKIP {name}: {e}", flush=True)
            except AssertionError as e:
                bad += 1
                print(f"FAIL {name}: {e}", flush=True)
    print("RESULT", "FAIL" if bad else "PASS", flush=True)
    sys.exit(1 if bad else 0)
