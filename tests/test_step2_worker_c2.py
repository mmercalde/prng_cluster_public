#!/usr/bin/env python3
"""test_step2_worker_c2.py: Step 2 repair C2, worker correctness in scorer_trial_worker.py
(docs/drafts/step2_repair_v1/READY_C2.md; plan C2 of the 2026-11-22 Step 2 repair plan).

Run from the repository root:   python3 -B -u tests/test_step2_worker_c2.py

CPU only: no GPU (torch/cupy imports are blocked, CUDA/HIP devices hidden), no rig, no
network, no main-tree write. Temporary files go under <root>/logs/test_step2_worker_c2/
(ignored), removed and recreated each run.

The changed worker is compared with the baseline's worker, loaded from `git show
BASE:scorer_trial_worker.py` beside it as a separate module. BASE is STEP2_TEST_BASE if set,
else 435a46b (main before item 4); the suite refuses a BASE that already holds the item-4
code. "HEAD" in the gate names and messages below means that baseline.

GATES
  G-F5-SMALL        rows <= sample_size (rows == sample_size and rows < sample_size): run_trial
                    returns a finite objective equal to the v4.3 formula computed here
                    independently, and the mask equals the k-of-3 mask computed here
  G-F5-HEAD-RED     HEAD's run_trial raises UnboundLocalError (sm_arr) on the same input:
                    the defect the fix closes (Ch3 audit F5 / N1)
  G-PARITY-SAMPLED  rows > sample_size, 60 parameter sets on synthetic arrays: the changed
                    run_trial returns the same objective (float.hex) and the same scores list
                    as HEAD's (the sampling branch is untouched)
  G-F14-CALL        load_data calls load_survivors with allow_fallback=False
  G-F14-NPZ-OK      a valid NPZ loads; format npz; row count kept
  G-F14-NO-FALLBACK a missing .npz with a .json sibling raises FileNotFoundError; the JSON is
                    not loaded and the module cache stays empty
  G-F14-JSON-PATH   an existing .json path is refused (ValueError "NPZ only"); the module cache
                    stays empty
  G-F6-KEPT         (owner word 2026-11-22) every HEAD line of run_trial that assigns bc_arr,
                    ir_arr, fwd_arr, rev_arr, tw_size, LAMBDA_SIZE or IR_WEIGHT is present
                    verbatim, as often as at HEAD, each group under the owner comment line;
                    the signature equals HEAD's. Replaces G-F6-DEAD, which asserted
                    them removed (lead correction, owner 20:26 / 20:35).
  G-F6-DOC          module docstring line 1 and run_trial's docstring describe v4.3; the
                    HISTORICAL v4.2 heading follows the v4.3 formula, and HEAD's v4.2 block
                    (header, CHANGE FROM v4.1, TB FORMULA) follows it verbatim
  G-SEARCH-SPACE    generate_scorer_jobs.py is unchanged from HEAD (no parameter removed)
MUTANTS: one source change each; each must make its named gate fail.
"""
import ast
import contextlib
import importlib.util
import inspect
import io
import json
import logging
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
for _m in ("torch", "cupy", "cupyx", "pycuda"):
    sys.modules[_m] = None            # import raises ImportError; the worker's cleanup swallows it

import atexit                          # noqa: E402
import numpy as np                     # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
OUT = os.path.join(ROOT, "logs", "test_step2_worker_c2")
STW_PATH = os.path.join(ROOT, "scorer_trial_worker.py")
KEPT = ("bc_arr", "ir_arr", "fwd_arr", "rev_arr", "tw_size", "LAMBDA_SIZE", "IR_WEIGHT")
OWNER_COMMENT = ("# kept on the owner word 2026-11-22; unused by the v4.3 objective; "
                 "see the v4.2 note in the docstring")
HIST_HEADING = ("HISTORICAL v4.2 (S107, superseded by TB ruling; retained on the owner word")


# [testbase 2026-11-29] The baseline is a fixed commit: 435a46b, main just before item 4
# (4135951) landed this fix. The old default, merge-base HEAD main, became 4135951 itself once
# item 4 was on main, so G-F5-HEAD-RED compared the fix with itself and went red.
DEFAULT_BASE = "435a46b"
# Item-4 code the baseline must NOT hold (else the suite would test the fix against itself):
BASE_MUST_LACK = (
    ("scorer_trial_worker.py", "# Ch3 audit F5 / N1: was unassigned here"),       # the F5 fix (M1)
    ("scorer_trial_worker.py", "allow_fallback=False, return_format='array'"),    # the F14 fix (M2)
)
BASE_MUST_LACK_FILES = ("utils/step2_config.py",)                                # new in item 4


def base_ref():
    """The reviewed baseline: STEP2_TEST_BASE if set, else DEFAULT_BASE (435a46b). Not HEAD and
    not merge-base HEAD main: once the fix is on main, both already hold it, and the comparison
    would test the code against itself. Refuses (SystemExit, rc 1) if the ref does not resolve or if it
    already holds the item-4 code."""
    ref = os.environ.get("STEP2_TEST_BASE") or DEFAULT_BASE
    src = "STEP2_TEST_BASE" if os.environ.get("STEP2_TEST_BASE") else "default"
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"REFUSED: baseline {ref!r} ({src}) is not a commit in {ROOT}; set "
                         f"STEP2_TEST_BASE to a commit before item 4 (default {DEFAULT_BASE})")
    full = r.stdout.strip()
    held = []
    for rel in BASE_MUST_LACK_FILES:
        if subprocess.run(["git", "-C", ROOT, "cat-file", "-e", f"{full}:{rel}"],
                          capture_output=True).returncode == 0:
            held.append(f"{rel} exists")
    for rel, marker in BASE_MUST_LACK:
        txt = subprocess.check_output(["git", "-C", ROOT, "show", f"{full}:{rel}"], text=True)
        if marker in txt:
            held.append(f"{rel} holds {marker!r}")
    if held:
        raise SystemExit(f"REFUSED: baseline {ref} ({src}, {full[:12]}) already holds the item-4 "
                         f"code ({'; '.join(held)}), so it cannot stand for the code before the "
                         f"fix. Use a commit before item 4 (default {DEFAULT_BASE}).")
    return full


BASE_REF = base_ref()


def head(rel):
    return subprocess.check_output(["git", "-C", ROOT, "show", f"{BASE_REF}:{rel}"], text=True)


def load(src, name):
    spec = importlib.util.spec_from_loader(name, loader=None, origin=STW_PATH)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = STW_PATH
    sys.modules[name] = mod
    saved = sys.argv
    sys.argv = [saved[0]]              # the worker scans argv for --gpu-id at import
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src, STW_PATH, "exec"), mod.__dict__)
    finally:
        sys.argv = saved
    atexit.unregister(mod._best_effort_gpu_cleanup)
    mod.logger.setLevel(logging.CRITICAL)   # expected-failure gates log tracebacks at ERROR
    return mod


SRC = Path(STW_PATH).read_text(encoding="utf-8")
HEAD_SRC = head("scorer_trial_worker.py")
CUR = {"src": SRC}                    # the source under test (live, or a mutant)


def live():
    return load(CUR["src"], "stw_live")


def base():
    return load(HEAD_SRC, "stw_head")


def call_run_trial(mod, seeds, tn, sm, params):
    mod.npz_skip_mode = sm             # run_trial reads this module global (set by load_data)
    n = len(seeds)
    f32 = np.zeros(n, dtype=np.float32)
    return mod.run_trial(list(seeds), f32, f32, f32, f32, tn, params)


# ----------------------------------------------------------------- F5 fixture (small pool)
def small_pool():
    """100 rows: 10 multiples of 1000 pass all three residue conditions, 90 rows 1000k+7 pass none."""
    sel = [1000 * k for k in range(1, 11)]
    rest = [1000 * k + 7 for k in range(11, 101)]
    seeds = np.array(sel + rest, dtype=np.int64)
    sm = np.zeros(100, dtype=np.int32)
    sm[0:5] = 1                        # 5 of the 10 selected
    sm[10:15] = 1                      # 5 of the 90 others
    tn = np.array([1, 2] * 5 + [1, 2, 3, 4] * 22 + [3, 4], dtype=np.int32)
    params = {"residue_mod_1": 10, "residue_mod_2": 100, "residue_mod_3": 1000, "max_offset": 5,
              "temporal_window_size": 77, "temporal_num_windows": 4,
              "min_confidence_threshold": 0.1, "hidden_layers": "128_64", "dropout": 0.2,
              "learning_rate": 0.001, "batch_size": 64, "optuna_trial_number": 11}
    return seeds, tn, sm, params


def expected_small(seeds, tn, sm, params):
    rm = (params["residue_mod_1"], params["residue_mod_2"], params["residue_mod_3"])
    votes = sum(((seeds % r) < max(1, min(params["max_offset"], max(r - 1, 1)))).astype(int) for r in rm)
    mask = votes >= 2
    keep = mask.sum() / len(seeds)
    p_g = float((sm == 1).astype(np.float32).mean()) + 1e-6
    p_s = float((sm[mask] == 1).astype(np.float32).mean()) + 1e-6
    cov = len(np.unique(tn[mask])) / max(len(np.unique(tn)), 1)
    pen = min(abs(math.log((keep + 1e-9) / 0.10)), 5.0)
    obj = float(np.clip(0.70 * float(np.tanh(math.log(p_s / p_g))) + 0.20 * cov - 0.10 * pen, -1, 1))
    return obj, mask


def g_f5_small():
    seeds, tn, sm, params = small_pool()
    want_obj, want_mask = expected_small(seeds, tn, sm, params)
    assert want_mask.sum() == 10 and want_obj > 0.5, "fixture does not pass the degenerate guards"
    out = []
    for ss in (100, 5000):             # rows == sample_size, rows < sample_size
        obj, scores = call_run_trial(live(), seeds, tn, sm, dict(params, sample_size=ss))
        assert math.isfinite(obj) and obj != -1.0, f"sample_size {ss}: objective {obj}"
        assert math.isclose(obj, want_obj, rel_tol=0, abs_tol=1e-12), f"{obj!r} != {want_obj!r}"
        assert len(scores) == len(seeds)
        assert (np.asarray(scores) > 0).tolist() == want_mask.tolist(), "mask differs"
        out.append(f"ss={ss} objective={obj:.6f}")
    return "; ".join(out) + f" (independent formula {want_obj:.6f}, kept 10/100)"


def g_f5_head_red():
    seeds, tn, sm, params = small_pool()
    try:
        call_run_trial(base(), seeds, tn, sm, dict(params, sample_size=5000))
    except UnboundLocalError as e:
        assert "sm_arr" in str(e), str(e)
        return f"HEAD raises UnboundLocalError: {e}"
    raise AssertionError("HEAD did not raise: the fixture no longer reaches the F5 branch")


# ----------------------------------------------------------------- parity, sampling branch
def g_parity_sampled():
    rng = np.random.default_rng(20261122)
    n, ss = 3000, 1000
    seeds = rng.integers(0, 2**32, size=n, dtype=np.int64)
    sm = (rng.random(n) < 0.15).astype(np.int32)
    tn = rng.integers(0, 25, size=n).astype(np.int32)
    a, b = live(), base()
    scored = rejected = 0
    for t in range(60):
        params = {"residue_mod_1": int(rng.integers(5, 21)), "residue_mod_2": int(rng.integers(50, 151)),
                  "residue_mod_3": int(rng.integers(500, 1501)), "max_offset": int(rng.integers(1, 16)),
                  "temporal_window_size": int(rng.integers(50, 101)),
                  "temporal_num_windows": int(rng.integers(3, 11)),
                  "min_confidence_threshold": float(rng.uniform(0.05, 0.25)),
                  "hidden_layers": "256_128_64", "dropout": 0.3, "learning_rate": 0.001,
                  "batch_size": 32, "sample_size": ss, "optuna_trial_number": t}
        oa, sa = call_run_trial(a, seeds, tn, sm, dict(params))
        ob, sb = call_run_trial(b, seeds, tn, sm, dict(params))
        assert float(oa).hex() == float(ob).hex(), f"trial {t}: {oa!r} vs HEAD {ob!r}"
        assert sa == sb, f"trial {t}: scores differ from HEAD"
        if oa == -1.0:
            rejected += 1
        else:
            scored += 1
    assert scored >= 10, f"only {scored} scored trials: the fixture does not exercise the objective"
    return f"60/60 equal to HEAD (scored {scored}, rejected -1.0 {rejected})"


# ----------------------------------------------------------------- F14
def write_npz(path, n=40):
    rng = np.random.default_rng(3)
    np.savez(path, seeds=rng.integers(0, 2**32, size=n).astype(np.uint32),
             forward_matches=rng.random(n).astype(np.float32),
             reverse_matches=rng.random(n).astype(np.float32),
             bidirectional_count=np.ones(n, dtype=np.float32),
             intersection_ratio=np.zeros(n, dtype=np.float32),
             trial_number=np.ones(n, dtype=np.int32),
             skip_mode=np.ones(n, dtype=np.int32))


def write_json(path, n=40):
    rows = [{"seed": 1000 + i, "forward_matches": 0.5, "reverse_matches": 0.5,
             "bidirectional_count": 1, "intersection_ratio": 0.0, "trial_number": 1,
             "skip_mode": 1} for i in range(n)]
    Path(path).write_text(json.dumps(rows))


def case_dir(name):
    d = os.path.join(OUT, name)
    os.makedirs(d)
    return d


def g_f14_call():
    d = case_dir("f14_call")
    p = os.path.join(d, "s.npz")
    write_npz(p)
    m = live()
    seen = []
    real = m.load_survivors

    def spy(*a, **k):
        seen.append(k)
        return real(*a, **k)
    m.load_survivors = spy
    m.load_data(p)
    assert len(seen) == 1, f"load_survivors called {len(seen)} times"
    assert seen[0].get("allow_fallback") is False, f"kwargs {seen[0]}"
    return f"kwargs {seen[0]}"


def g_f14_npz_ok():
    d = case_dir("f14_npz_ok")
    p = os.path.join(d, "s.npz")
    write_npz(p, n=40)
    m = live()
    out = m.load_data(p)
    assert len(out[0]) == 40 and len(m.npz_skip_mode) == 40
    return "40 rows loaded from npz"


def g_f14_no_fallback():
    d = case_dir("f14_no_fallback")
    write_json(os.path.join(d, "s.json"))
    m = live()
    try:
        m.load_data(os.path.join(d, "s.npz"))
    except FileNotFoundError as e:
        assert m.survivors is None and m.seeds_to_score is None, "module cache was set"
        return f"FileNotFoundError: {str(e).splitlines()[0]}"
    raise AssertionError("missing NPZ with a JSON sibling did not raise FileNotFoundError")


def g_f14_json_path():
    d = case_dir("f14_json_path")
    p = os.path.join(d, "bidirectional_survivors.json")
    write_json(p)
    m = live()
    try:
        m.load_data(p)
    except ValueError as e:
        assert "NPZ only" in str(e), str(e)
        assert m.survivors is None and m.seeds_to_score is None, "module cache was set"
        return f"ValueError: {e}"
    raise AssertionError("a .json survivor path was accepted")


# ----------------------------------------------------------------- F6 code-only part
def _run_trial_node(src):
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == "run_trial":
            return node
    raise AssertionError("run_trial not found")


def _src_lines(src, node):
    return src.splitlines()[node.lineno - 1:node.end_lineno]


def _kept_lines(lines):
    """Indices of lines that assign one of KEPT (the line's first token is the name)."""
    return [i for i, l in enumerate(lines)
            if l.strip().split(" ")[0] in KEPT and "=" in l and not l.strip().startswith("#")]


def g_f6_kept():
    live_lines = _src_lines(CUR["src"], _run_trial_node(CUR["src"]))
    head_lines = _src_lines(HEAD_SRC, _run_trial_node(HEAD_SRC))
    want = [head_lines[i] for i in _kept_lines(head_lines)]
    got_idx = _kept_lines(live_lines)
    got = [live_lines[i] for i in got_idx]
    assert len(want) == 11, f"HEAD baseline changed: {len(want)} kept-name lines"
    assert sorted(got) == sorted(want), (f"kept lines differ from HEAD: missing "
                                         f"{sorted(set(want) - set(got))}, extra {sorted(set(got) - set(want))}")
    # each group sits under the owner comment: the line before every kept line is the
    # comment or another kept line
    for i in got_idx:
        prev = live_lines[i - 1].strip()
        assert prev == OWNER_COMMENT or (i - 1) in got_idx, \
            f"no owner comment above {live_lines[i].strip()!r} (line before: {prev!r})"
    names = {n.id for n in ast.walk(_run_trial_node(CUR["src"])) if isinstance(n, ast.Name)}
    assert set(KEPT) <= names, f"missing names: {sorted(set(KEPT) - names)}"
    sa, sb = inspect.signature(live().run_trial), inspect.signature(base().run_trial)
    assert str(sa) == str(sb), f"signature changed: {sa} vs HEAD {sb}"
    n_comment = sum(l.strip() == OWNER_COMMENT for l in live_lines)
    return (f"{len(got)} HEAD lines for {len(KEPT)} names present verbatim; owner comment x{n_comment}; "
            f"signature equals HEAD")


def g_f6_doc():
    tree = ast.parse(CUR["src"])
    mod_doc = ast.get_docstring(tree, clean=False) or ""
    rt_doc = ast.get_docstring(_run_trial_node(CUR["src"]), clean=False) or ""
    first = mod_doc.strip().splitlines()[0]
    assert "v4.3" in first and "v4.2" not in first, f"module docstring line 1: {first!r}"
    assert rt_doc.lstrip().startswith("v4.3"), f"run_trial docstring: {rt_doc[:60]!r}"
    h = rt_doc.find(HIST_HEADING)
    assert h > 0, "HISTORICAL v4.2 heading missing"
    assert rt_doc.find("TB FORMULA (v4.3") < h, "the v4.3 formula must come before the historical block"
    head_doc = ast.get_docstring(_run_trial_node(HEAD_SRC), clean=False)
    v42 = head_doc[head_doc.index("    v4.2: Subset-Selection"):head_doc.index("\n\n    PRESERVED:")]
    assert v42.count("\n") >= 20, "HEAD v4.2 block not found"
    assert rt_doc.find(v42, h) > h, "HEAD's v4.2 block is not present verbatim after the heading"
    return f"module: {first!r}; HEAD v4.2 block ({v42.count(chr(10)) + 1} lines) verbatim under the heading"


def g_search_space():
    r = subprocess.run(["git", "-C", ROOT, "diff", "--quiet", BASE_REF, "--", "generate_scorer_jobs.py"])
    assert r.returncode == 0, "generate_scorer_jobs.py differs from HEAD"
    return "generate_scorer_jobs.py == HEAD"


GATES = [
    ("G-F5-SMALL", g_f5_small),
    ("G-F5-HEAD-RED", g_f5_head_red),
    ("G-PARITY-SAMPLED", g_parity_sampled),
    ("G-F14-CALL", g_f14_call),
    ("G-F14-NPZ-OK", g_f14_npz_ok),
    ("G-F14-NO-FALLBACK", g_f14_no_fallback),
    ("G-F14-JSON-PATH", g_f14_json_path),
    ("G-F6-KEPT", g_f6_kept),
    ("G-F6-DOC", g_f6_doc),
    ("G-SEARCH-SPACE", g_search_space),
]

MUTANTS = [
    ("M1 F5 fix removed (else branch leaves sm_arr unassigned)",
     "        sm_arr     = npz_skip_mode   # Ch3 audit F5 / N1: was unassigned here\n", "", g_f5_small),
    ("M2 F14 fallback re-enabled",
     "survivors_file, allow_fallback=False, return_format='array'",
     "survivors_file, allow_fallback=True, return_format='array'", g_f14_call),
    ("M3 F14 fallback re-enabled (behaviour)",
     "survivors_file, allow_fallback=False, return_format='array'",
     "survivors_file, allow_fallback=True, return_format='array'", g_f14_no_fallback),
    ("M4 F14 format check removed",
     "            if survivor_result.format != 'npz':", "            if False:", g_f14_json_path),
    ("M5 objective weight changed (0.20 -> 0.21 coverage)",
     "        + 0.20 * coverage\n", "        + 0.21 * coverage\n", g_parity_sampled),
    ("M6 per-trial sampling seed changed",
     "        random.seed(trial_num)\n", "        random.seed(trial_num + 1)\n", g_parity_sampled),
    ("M7 kept local tw_size removed",
     "    tw_size     = int(params.get('temporal_window_size', 100))\n", "", g_f6_kept),
    ("M8 kept local bc_arr removed from the not-sampled branch",
     "        bc_arr     = npz_bidirectional_count\n", "", g_f6_kept),
    ("M9 owner comment dropped above LAMBDA_SIZE",
     "    # kept on the owner word 2026-11-22; unused by the v4.3 objective; see the v4.2 note in the docstring\n    LAMBDA_SIZE",
     "    LAMBDA_SIZE", g_f6_kept),
    ("M10 historical v4.2 formula altered (0.30*size_pen -> 0.20*size_pen)",
     "+ 0.10*ir_score - 0.30*size_pen, -1, 1)", "+ 0.10*ir_score - 0.20*size_pen, -1, 1)", g_f6_doc),
]


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    import hashlib
    print("VERIFICATION test_step2_worker_c2 START", flush=True)
    print(f"  scorer_trial_worker.py sha256 {hashlib.sha256(SRC.encode()).hexdigest()}")
    print(f"  base {BASE_REF} (STEP2_TEST_BASE, else {DEFAULT_BASE}; checked: lacks the item-4 code)")
    print(f"  {BASE_REF[:7]}:scorer_trial_worker.py sha256 {hashlib.sha256(HEAD_SRC.encode()).hexdigest()}")
    passed = 0
    for name, fn in GATES:
        try:
            print(f"[PASS] {name}: {fn()}", flush=True)
            passed += 1
        except Exception as exc:                                       # noqa: BLE001
            print(f"[FAIL] {name}: {type(exc).__name__}: {str(exc)[:400]}", flush=True)
    killed = 0
    for name, old, new, gate in MUTANTS:
        n = SRC.count(old)
        if n != 1:
            print(f"[FAIL] {name}: anchor found {n} times", flush=True)
            continue
        CUR["src"] = SRC.replace(old, new)
        shutil.rmtree(OUT)
        os.makedirs(OUT)
        why = ""
        try:
            gate()
            caught = False
        except Exception as exc:                                       # noqa: BLE001
            caught, why = True, f"{type(exc).__name__}: {str(exc)[:160]}"
        finally:
            CUR["src"] = SRC
        print(f"[{'KILLED' if caught else 'SURVIVED'}] {name} (by {gate.__name__}) {why}", flush=True)
        killed += caught
    total = len(GATES) + len(MUTANTS)
    gpu = [m for m in ("torch", "cupy") if sys.modules.get(m) is not None]
    print(f"\n{passed}/{len(GATES)} gates PASS; {killed}/{len(MUTANTS)} mutants KILLED; "
          f"GPU modules loaded: {gpu or 'none'}")
    ok = passed + killed == total and not gpu
    print("RESULT: PASS" if ok else "RESULT: FAIL")
    print("VERIFICATION test_step2_worker_c2 COMPLETE", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
