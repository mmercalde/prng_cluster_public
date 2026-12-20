"""[s457a attack, B120] G-DEFAULT-OBJ: the two children (pinned base and live/R10) must not
share a working folder.

The real gate's race is timing-dependent (both studies write optimal_window_config.tmp in the
child's cwd and rename it). These tests make it deterministic without Optuna: the gate's
subprocess.run is replaced by a fake child that does exactly the study callback's file steps
(open <cwd>/optimal_window_config.tmp, write, then rename to optimal_window_config.json) with a
two-party barrier between the write and the rename, so both children have opened the temp file
before either renames. In a shared folder the second rename raises FileNotFoundError and the
gate reports DEF-ran; with one folder per child both succeed.

Synthetic only: no Optuna, no study, no draw data. CPU only. Script form and pytest form.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _load(scratch):
    old = os.environ.get("S90D_SCRATCH")
    os.environ["S90D_SCRATCH"] = scratch
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    # B120_RS_FILE: load a mutated copy of the gate file (mutation runs); ROOT stays this tree
    path = os.environ.get("B120_RS_FILE") or os.path.join(HERE, "test_step1_random_screen.py")
    spec = importlib.util.spec_from_file_location("_b120_rs", path)
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
    finally:
        if old is None:
            os.environ.pop("S90D_SCRATCH", None)
        else:
            os.environ["S90D_SCRATCH"] = old
    m.SCRATCH = scratch
    m.ROOT = ROOT
    return m


def _fake_result(m, src_arg, hs):
    if src_arg == "LIVE":
        f = os.path.join(m.ROOT, "window_optimizer_bayesian.py")
    else:
        f = os.path.join(src_arg, "window_optimizer_bayesian.py")
    part = {"seen": [[8, 1, ["midday"]]], "strategy": m.DEFAULT,
            "sampler": [["sampler_class", "TPESampler"]], "best": 1.0, "attrs": [["a"]],
            "study": "window_opt_b120fake.db"}
    if src_arg == hs:
        os.makedirs(os.path.join(hs, "optuna_studies"), exist_ok=True)
        open(os.path.join(hs, "optuna_studies", part["study"]), "w").close()
    return {"file": f, "default": dict(part), "screen": dict(part)}


def _run_gate(m, mut=None):
    """Run m.gate_default_obj with a fake child. Returns (failure or None, calls)."""
    real = subprocess
    hs = os.path.join(m.SCRATCH, "head_src")
    barrier = threading.Barrier(2, timeout=20)
    calls = []
    lock = threading.Lock()

    def fake_run(argv, capture_output=True, text=True, timeout=None, env=None, **k):
        child, root, wd, fx, src = argv[2:7]
        with lock:
            calls.append({"child": child, "root": root, "wd": wd, "fx": fx, "src": src,
                          "wd_exists_during": os.path.isdir(wd),
                          "env_mut": (env or {}).get("S90D_MUT_BAYES")})
        rc, err = 0, ""
        try:
            tmp = os.path.join(wd, "optimal_window_config.tmp")
            with open(tmp, "w") as fh:          # the study callback's write
                fh.write(json.dumps({"src": src}))
            barrier.wait()                      # both opened the temp file before any rename
            os.rename(tmp, os.path.join(wd, "optimal_window_config.json"))
        except Exception as e:                  # noqa: BLE001
            rc, err = 1, f"{type(e).__name__}: {e}"
            try:
                barrier.abort()
            except Exception:                   # noqa: BLE001
                pass
        out = "RESULT " + json.dumps(_fake_result(m, src, hs)) + "\n" if rc == 0 else ""
        return types.SimpleNamespace(returncode=rc, stdout=out, stderr=err)

    m.subprocess = types.SimpleNamespace(run=fake_run, check_output=real.check_output)
    old = os.environ.pop("S90D_MUT_BAYES", None)
    if mut:
        os.environ["S90D_MUT_BAYES"] = mut
    try:
        m.gate_default_obj(os.path.join(m.SCRATCH, "fixture_unused.json"))
        failure = None
    except m.GateFail as e:
        failure = str(e)
    finally:
        os.environ.pop("S90D_MUT_BAYES", None)
        if old is not None:
            os.environ["S90D_MUT_BAYES"] = old
        m.subprocess = real
    return failure, calls


def _scratch():
    base = os.environ.get("B120_TEST_SCRATCH_BASE") or os.path.join(ROOT, "data")
    os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix="b120_attack_", dir=base)


def test_children_do_not_race_on_config_tmp():
    s = _scratch()
    try:
        m = _load(s)
        failure, calls = _run_gate(m)
        assert failure is None, f"gate failed under the forced rename race: {failure}"
        assert len(calls) == 2
    finally:
        shutil.rmtree(s, ignore_errors=True)


def test_each_child_gets_its_own_folder_under_scratch_removed_after():
    s = _scratch()
    try:
        m = _load(s)
        failure, calls = _run_gate(m)
        assert failure is None, failure
        wds = [c["wd"] for c in calls]
        assert len(set(wds)) == 2, f"children share a folder: {wds}"
        for c in calls:
            assert c["wd_exists_during"], c
            assert os.path.realpath(c["wd"]) != os.path.realpath(s), c
            assert os.path.commonpath([os.path.realpath(c["wd"]), os.path.realpath(s)]) \
                == os.path.realpath(s), c
            assert not os.path.exists(c["wd"]), f"child folder left behind: {c['wd']}"
            assert c["child"] == os.path.join(s, "default_obj_child.py"), c
            assert c["root"] == m.ROOT, c
        srcs = sorted(c["src"] for c in calls)
        assert srcs == sorted([os.path.join(s, "head_src"), "LIVE"]), srcs
    finally:
        shutil.rmtree(s, ignore_errors=True)


def test_r10_route_live_side_uses_mutant_source_and_own_folder():
    s = _scratch()
    try:
        m = _load(s)
        mut = os.path.join(s, "mut_R10", "src")
        os.makedirs(os.path.join(mut, "optuna_studies"), exist_ok=True)
        failure, calls = _run_gate(m, mut=mut)
        assert failure is None, failure
        srcs = sorted(c["src"] for c in calls)
        assert srcs == sorted([os.path.join(s, "head_src"), mut]), srcs
        wds = [c["wd"] for c in calls]
        assert len(set(wds)) == 2 and mut not in wds, wds
        assert all(c["env_mut"] == mut for c in calls), calls
    finally:
        shutil.rmtree(s, ignore_errors=True)


if __name__ == "__main__":
    bad = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}", flush=True)
            except AssertionError as e:
                bad += 1
                print(f"FAIL {name}: {e}", flush=True)
    print("RESULT", "FAIL" if bad else "PASS", flush=True)
    sys.exit(1 if bad else 0)
