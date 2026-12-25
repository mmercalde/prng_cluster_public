#!/usr/bin/env python3
"""
tests/test_step5_old_vmap_guard.py - Step 5 old persistent-worker/vmap path guard (2026-11-28).

Governing design: docs/drafts/step5_vmap_guard_v1/DESIGN_STEP5_OLD_VMAP_GUARD_20261127_REV2.md point 6,
with Beta X-STEP5-VMAP-GUARD R2 Q3 (each removal mutant has a sentinel before the next guard).

Code under test: the two production files in STEP5_GUARD_CODE_DIR (default: this tree):
  meta_prediction_optimizer_anti_overfit.py (mpo) and nn_gpu_worker.py (worker).
Every other module (training_diagnostics, agents/watcher_agent.py, manifests) comes from this tree.

Gates (each runs its code in a fresh subprocess, CUDA_VISIBLE_DEVICES="", no bytecode):
  G.sites                 every guard named in design points 1-4 is present (found by its reason text)
  G.cli_single_nn         single-family NN argv + --persistent-workers: exit 1, reason on stderr, no input read,
                          no study, no child, no process, no device init, zero files written
  G.cli_single_xgb        same, xgboost argv (would otherwise reach the optimizer's device init)
  G.cli_compare           --compare-models argv + --persistent-workers: same, compare child never launched
  G.cli_watcher           WATCHER's own emitted Step 5 argv (its formatter, run_step) with persistent_workers on
  G.cli_order             --no-persistent-workers --persistent-workers (last wins: on) refused
  G.run_entry             run() with the attribute set: neural_net and xgboost, degenerate and trainable input,
                          compare on and off, _enable_vmap True and False (16 cases); RuntimeError(reason), no
                          sidecar, no training, no write
  G.spawn                 _spawn_persistent_workers([0]) direct: RuntimeError(reason), no process spawned
  G.spawn_sites           the worker script is named only inside _spawn_persistent_workers, and the first launch
                          and both restarts call it (static)
  G.worker_script         python nn_gpu_worker.py: exit 1, reason on stderr, no "ready" line, no write (audit hook
                          and root inventory)
  G.worker_main_spy       the __main__ block with _run_worker and _init_cuda spied: exit 1, neither called
  G.worker_run_worker     _run_worker() direct: RuntimeError(reason), _init_cuda not called, no torch.cuda call
  G.worker_train_fold     _train_fold(job) direct: RuntimeError(reason), NPZ not read
  G.worker_train_batch    _train_batch([job, job]) direct: RuntimeError(reason), NPZ not read
  G.worker_serial         _serial_fallback([job]) direct: RuntimeError(reason), fold call and cleanup not run
  G.default_controls      the guard does not block the default: --enable-vmap alone, the switch pair
                          "--persistent-workers --no-persistent-workers", and WATCHER's default argv all pass
                          to their next sentinel with no reason; run() with the attribute off trains (NN and xgboost)
  G.default_vs_base       33f21ea versus the code under test, WATCHER's default argv through main(): exit 0
                          both, the same 4 child argvs, the same output files (fields that differ between
                          two 33f21ea runs are reported and excluded); the one added summary field,
                          sidecar_sha256, must equal each family's archived sidecar (B94 U1)
  G.private_optuna        a direct _run_optuna_optimization call with the attribute set: RuntimeError(reason), no
                          sentinel, no optuna_studies/ directory, no write (Beta R3 Q3, attack T1); neural_net and
                          xgboost, _enable_vmap True and False (attack 2 T4, T5)
  G.private_optuna_off    the same call with the attribute off reaches its first boundary (NN: the GPU probe, then
                          the study; xgboost: the study) and stops at the study sentinel (Beta R3 Q3 additional gap)
  G.write_spy_live        in both drivers: the in-process spy records each python-level boundary and not a read;
                          the audit hook records each audited op (open for write, io.FileIO, os.open, pathlib,
                          rename/replace/remove/truncate, rmtree, np.save, mkstemp, sqlite3, os.system, subprocess,
                          posix_spawn, fork+exec) and not a read; the root inventory shows the writes one folder up
                          made by os.system, by a subprocess and by torch.save (no audit event)

  G.cli_abbrev            shortened flags (--persistent, --pers) and the full flag, first and last in argv, and after
                          --no-persistent-workers: each refused like G.cli_single_nn (attack 2 T3)

Every refusal gate claims zero writes in three ways (Beta R3 Q3, attack 2 T6):
  1. an audit hook (sys.addaudithook, installed by a scratch sitecustomize before any driver or code under test
     runs; Python gives no way to remove it) logs every write-class event of the whole child process and of any
     python grandchild to a file outside the sandbox: open in a write mode (builtins.open, io.open, io.FileIO,
     os.open), os.mkdir/rename/replace/remove/rmdir/truncate/chmod/..., shutil.*, tempfile.mkstemp/mkdtemp,
     sqlite3.connect, subprocess.Popen, os.system, os.exec*, os.posix_spawn, os.spawn*, os.fork. The refusal
     gates require that log to be empty of such events and to carry the hook's install and exit markers;
  2. a sha256 + mode inventory of the whole case root, taken before and after. The child runs with HOME,
     TMPDIR, XDG_* and cwd inside that root, and cwd is two levels down (root/w/cwd), so writes made in C code
     (torch.save with a path, xgboost save_model) or by a non-python child (touch), in cwd or one or two folders
     up, show as a new or changed path;
  3. the older in-process spy (SPY below), which records python-level write calls during the call.
The audit hook and the inventory do not depend on any switch the driver or the code under test can turn off.

Mutants: for each guard found by G.sites, a copy of the code under test with that guard removed (the
smallest enclosing `if`, or the refusal statements) must turn its gate red with its sentinel reached (the private
Optuna one must, in every family and vmap case, reach its boundary in OPTUNA_REACH, and the audit hook must log
its real os.mkdir of optuna_studies). Unconditional mutants: each conditional guard
(main, run, _run_optuna_optimization) with its test replaced by True must turn the matching default gates red
with the refusal seen.

On a tree with no guard (33f21ea), the refusal gates and G.sites are red and the mutant tests fail at
"guard not found"; the default gates are green.

Scratch: data/step5_vmap_guard_tests/<run>/ in this tree, removed at the end (STEP5_GUARD_KEEP=1 keeps it).
No test here commits, pushes, launches the pipeline or WATCHER, or touches a GPU.
"""

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parent.parent
BASE_REV = "33f21ea"
CODE = Path(os.environ.get("STEP5_GUARD_CODE_DIR", str(REPO))).resolve()
MPO = "meta_prediction_optimizer_anti_overfit.py"
WRK = "nn_gpu_worker.py"
REASON_KEY = "old persistent-worker/vmap path is disabled by owner direction 2026-11-27"
PY = sys.executable
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", W3_REPO=str(REPO))

MPO_GUARDS = {"main": "cli", "run": "run", "_spawn_persistent_workers": "spawn",
              "_run_optuna_optimization": "private_optuna"}   # the last: Beta R2 Q2, kept by the lead
WRK_GUARDS = {"__main__": "worker_main_spy", "_run_worker": "worker_run_worker", "_train_fold": "worker_train_fold",
              "_train_batch": "worker_train_batch", "_serial_fallback": "worker_serial"}
OPTIONAL = set()   # was {"_run_optuna_optimization"}; that guard is now bound (Beta R3 Q3, attack T1)

_SCRATCH = []


def scratch():
    if not _SCRATCH:
        p = REPO / "data" / "step5_vmap_guard_tests" / f"run_{os.getpid()}_{int(time.time())}"
        p.mkdir(parents=True)
        _SCRATCH.append(p)
    return _SCRATCH[0]


def newdir(tag):
    d = scratch() / tag
    i = 0
    while d.exists():
        i += 1
        d = scratch() / f"{tag}_{i}"
    d.mkdir(parents=True)
    return d


@pytest.fixture(scope="session", autouse=True)
def _cleanup():
    yield
    if _SCRATCH and os.environ.get("STEP5_GUARD_KEEP") != "1":
        shutil.rmtree(_SCRATCH[0], ignore_errors=True)
        parent = _SCRATCH[0].parent
        if parent.exists() and not any(parent.iterdir()):
            parent.rmdir()


# ── drivers (written to scratch, run as subprocesses) ───────────────────────

# Beta R3 Q3: a write/directory spy that is on only during the call under test. It records (does not block)
# open for write (builtins.open, io.open, os.open with write flags), mkdir/makedirs, replace/rename,
# remove/unlink/rmdir/rmtree, shutil move/copy, and numpy save/savez/savez_compressed. pathlib goes through
# io.open, os.mkdir and os.open (on 3.10 through _NormalAccessor, wrapped below); tempfile goes through os.open.
# Not seen by this spy (attack 2 T6, spy_probe.txt): torch.save with a str path (C++ writer), io.FileIO,
# sqlite3.connect, xgboost save_model, os.system, subprocess, os.truncate, os.mkfifo, a handle opened before the
# spy was turned on, and anything after the code under test sets _SPY["on"] to False. Those are covered by the
# audit hook (AUDIT_SITE) and the whole-root inventory (_inventory), which this spy only backs up.
SPY = r'''
import builtins as _b, io as _io, os as _os, shutil as _sh, numpy as _np
writes = []
_SPY = {"on": False}
_WFL = _os.O_WRONLY | _os.O_RDWR | _os.O_CREAT | _os.O_TRUNC | _os.O_APPEND
def _wmode(*a, **k):
    mode = a[1] if len(a) > 1 else k.get("mode", "r")
    return isinstance(mode, str) and any(c in mode for c in "wax+")
def _wflags(*a, **k):
    fl = a[1] if len(a) > 1 else k.get("flags", 0)
    return isinstance(fl, int) and bool(fl & _WFL)
def _spy(owner, name, label, test=None):
    real = getattr(owner, name, None)
    if real is None:
        return
    def f(*a, **k):
        if _SPY["on"] and (test is None or test(*a, **k)):
            writes.append(label + ":" + str(a[0] if a else "")[-160:])
        return real(*a, **k)
    setattr(owner, name, f)
_spy(_b, "open", "open", _wmode); _spy(_io, "open", "io.open", _wmode); _spy(_os, "open", "os.open", _wflags)
for _n in ("mkdir", "makedirs", "replace", "rename", "renames", "remove", "unlink", "rmdir", "symlink", "link"):
    _spy(_os, _n, "os." + _n)
for _n in ("rmtree", "move", "copy", "copy2", "copyfile", "copytree"):
    _spy(_sh, _n, "shutil." + _n)
for _n in ("save", "savez", "savez_compressed", "savetxt"):
    _spy(_np, _n, "np." + _n)
import pathlib as _pl
if hasattr(_pl, "_NormalAccessor"):   # Python <= 3.10: pathlib bound io.open/os.* at import; spy those too
    for _n in ("open", "mkdir", "unlink", "rmdir", "rename", "replace", "symlink", "link"):
        _r = vars(_pl._NormalAccessor).get(_n)
        if _r is not None and not hasattr(_r, "__get__"):     # a builtin: wrap it as a staticmethod
            def _mk(real, label, test):
                def f(*a, **k):
                    if _SPY["on"] and (test is None or test(*a, **k)):
                        writes.append(label + ":" + str(a[0] if a else "")[-160:])
                    return real(*a, **k)
                return staticmethod(f)
            setattr(_pl._NormalAccessor, _n, _mk(_r, "pathlib." + _n, _wmode if _n == "open" else None))
def spy_selftest(d):
    """Each write/directory operation adds a record and the read adds none (G.write_spy_live)."""
    from pathlib import Path
    j = lambda *x: _os.path.join(d, *x)
    ops = [("open_w", lambda: open(j("t.txt"), "w").close()), ("io_open_a", lambda: _io.open(j("t.txt"), "a").close()),
           ("READ", lambda: open(j("t.txt"), "r").close()), ("path_write_text", lambda: Path(j("p.txt")).write_text("x")),
           ("path_mkdir", lambda: Path(j("pm")).mkdir()), ("path_touch", lambda: Path(j("pt")).touch()),
           ("os_open_creat", lambda: _os.close(_os.open(j("o.bin"), _os.O_CREAT | _os.O_WRONLY))),
           ("os_mkdir", lambda: _os.mkdir(j("m"))), ("os_makedirs", lambda: _os.makedirs(j("a", "b"))),
           ("os_replace", lambda: _os.replace(j("t.txt"), j("t.r"))), ("os_rename", lambda: _os.rename(j("t.r"), j("t.txt"))),
           ("np_save", lambda: _np.save(j("x.npy"), _np.zeros(2))), ("np_savez", lambda: _np.savez(j("x.npz"), a=_np.zeros(2))),
           ("os_remove", lambda: _os.remove(j("o.bin"))), ("shutil_rmtree", lambda: _sh.rmtree(j("a")))]
    res = {}
    _SPY["on"] = True
    try:
        for name, op in ops:
            n = len(writes); op(); res[name] = len(writes) - n
    finally:
        _SPY["on"] = False
    return res
import subprocess as _sp
_REAL_POPEN = _sp.Popen    # taken before the drivers stub subprocess
def audit_selftest(d):
    """Each op runs after a step5guard.op marker; the parent counts the audit events per op (G.write_spy_live).
    Three ops write one folder up (still inside the case root) through C code or a non-python child: the
    inventory must show them."""
    import sys, shlex, sqlite3, tempfile
    from pathlib import Path
    up = _os.path.dirname(d)
    j = lambda *x: _os.path.join(d, *x)
    open(j("a_seed.txt"), "w").close()
    def fork_exec():
        pid = _os.fork()
        if pid == 0:
            try:
                _os.execv("/bin/true", ["true"])
            finally:
                _os._exit(127)
        _os.waitpid(pid, 0)
    def torch_save_up():
        import torch
        torch.save({"a": 1}, _os.path.join(up, "T_torch.pth"))
    ops = [("READ", lambda: open(j("a_seed.txt"), "r").close()),
           ("open_w", lambda: open(j("a_t.txt"), "w").close()),
           ("io_FileIO_w", lambda: _io.FileIO(j("a_f.bin"), "w").close()),
           ("os_open_creat", lambda: _os.close(_os.open(j("a_o.bin"), _os.O_CREAT | _os.O_WRONLY))),
           ("path_write_text", lambda: Path(j("a_p.txt")).write_text("x")),
           ("path_mkdir", lambda: Path(j("a_pm")).mkdir()),
           ("os_replace", lambda: _os.replace(j("a_t.txt"), j("a_t.r"))),
           ("os_remove", lambda: _os.remove(j("a_o.bin"))),
           ("os_truncate", lambda: _os.truncate(j("a_seed.txt"), 0)),
           ("shutil_rmtree", lambda: _sh.rmtree(j("a_pm"))),
           ("np_save", lambda: _np.save(j("a_x.npy"), _np.zeros(2))),
           ("tempfile_mkstemp", lambda: _os.close(tempfile.mkstemp(dir=d)[0])),
           ("sqlite3_connect", lambda: sqlite3.connect(j("a_s.db")).close()),
           ("os_system_up", lambda: _os.system("touch " + shlex.quote(_os.path.join(up, "T_system")))),
           ("subprocess_popen_up", lambda: _REAL_POPEN(["touch", _os.path.join(up, "T_popen")]).wait()),
           ("os_posix_spawn", lambda: _os.waitpid(_os.posix_spawn("/bin/true", ["true"], dict(_os.environ)), 0)),
           ("os_fork_exec", fork_exec),
           ("torch_save_up_C_level", torch_save_up)]
    for name, op in ops:
        sys.audit("step5guard.op", name)
        op()
    sys.audit("step5guard.op", "<done>")
    return [n for n, _ in ops]
'''

# Attack 2 T6: the audit hook. Written as sitecustomize.py into scratch/drv/audit_site and put on PYTHONPATH of
# every audited child, so it is installed before the driver's first line and before the code under test is
# imported, and python grandchildren install it too (they inherit the env). sys.addaudithook has no remove call.
# Each event is written at once with os.write (no buffer) to STEP5_AUDIT_LOG, a file outside the case root. The
# exit marker is written at interpreter exit; a run whose code closes the log, unregisters atexit or calls
# os._exit loses it, and the gates then fail closed.
AUDIT_SITE = r'''
import sys as _s, os as _o, atexit as _ax
def _step5guard_install():
    path = _o.environ.get("STEP5_AUDIT_LOG")
    if not path:
        return
    fd = _o.open(path, _o.O_WRONLY | _o.O_CREAT | _o.O_APPEND, 0o644)
    wfl = _o.O_WRONLY | _o.O_RDWR | _o.O_CREAT | _o.O_TRUNC | _o.O_APPEND
    evs = frozenset(("os.mkdir", "os.rename", "os.remove", "os.rmdir", "os.symlink", "os.link", "os.truncate",
                     "os.chmod", "os.chown", "os.utime", "os.chflags", "os.lchflags", "os.setxattr",
                     "os.removexattr", "os.system", "os.fork", "os.forkpty", "os.startfile", "subprocess.Popen",
                     "tempfile.mkstemp", "tempfile.mkdtemp", "sqlite3.connect", "pty.spawn"))
    pre = ("os.exec", "os.spawn", "os.posix_spawn", "shutil.", "step5guard.")
    getpid, write = _o.getpid, _o.write
    def emit(ev, args):
        line = "%d\t%s\t%s\n" % (getpid(), ev, repr(args)[:300].replace("\n", " ").replace("\t", " "))
        write(fd, line.encode("utf-8", "backslashreplace"))
    def hook(ev, args):
        if ev == "open":
            mode = args[1] if len(args) > 1 else None
            fl = args[2] if len(args) > 2 else 0
            if not ((isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(fl, int) and fl & wfl)):
                return
        elif ev not in evs and not ev.startswith(pre):
            return
        emit(ev, args)
    _s.addaudithook(hook)
    emit("step5guard.install", (getpid(),))
    _ax.register(_s.audit, "step5guard.end", getpid())
_step5guard_install()
del _step5guard_install
'''

DRV_MPO = r'''
import contextlib, io, json, logging, os, sys, importlib.util as u, subprocess, traceback
code_dir, repo, case_path = sys.argv[1:4]
sys.dont_write_bytecode = True
sys.path[:0] = [code_dir, repo]
case = json.load(open(case_path))
os.chdir(case["cwd"])
#SPY#
hits = []
class Stop(BaseException):
    pass
def rec(tag, ret=None, stop=True):
    def f(*a, **k):
        hits.append(tag)
        if stop:
            raise Stop(tag)
        return ret
    return f
s = u.spec_from_file_location("mpo_guard_drv", os.path.join(code_dir, "meta_prediction_optimizer_anti_overfit.py"))
m = u.module_from_spec(s); s.loader.exec_module(m)
Real = m.AntiOverfitMetaOptimizer
import optuna
optuna.create_study = rec("study_create")
subprocess.run = rec("process_spawn"); subprocess.Popen = rec("process_spawn"); subprocess.call = rec("process_spawn")
out = {"hits": hits, "writes": writes}
kind = case["kind"]
if kind == "spy_selftest":
    sys.audit("step5guard.phase", "call")
    out["selftest"] = spy_selftest(case["cwd"])
    out["audit_ops"] = audit_selftest(case["cwd"])
elif kind == "cli":
    import builtins
    inputs = {os.path.abspath(p) for p in case["inputs"]}
    def opn(p, *a, **k):
        if isinstance(p, (str, os.PathLike)) and os.path.abspath(p) in inputs:
            hits.append("input_read"); raise Stop("input_read")
        return builtins.open(p, *a, **k)
    m.open = opn
    m.AntiOverfitMetaOptimizer = rec("input_read")
    m._s88_run_compare_models = rec("child_launch")
    m.initialize_cuda_early = rec("device_init")
    sys.argv = ["meta_prediction_optimizer_anti_overfit.py"] + case["argv"]
    e_buf, o_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stderr(e_buf), contextlib.redirect_stdout(o_buf):
        sys.audit("step5guard.phase", "call")
        _SPY["on"] = True
        try:
            r = m.main(); out["rc"] = 0 if r is None else r
        except SystemExit as e:
            out["rc"] = e.code
        except Stop as e:
            out["rc"] = "STOP:" + str(e)
        except Exception as e:
            out["rc"] = "EXC:" + repr(e)[:300]
        finally:
            _SPY["on"] = False
    out["stderr"] = e_buf.getvalue()[-3000:]
else:
    o = object.__new__(Real)
    o.logger = logging.getLogger("guard_drv")
    o.model_type = case.get("model_type", "neural_net")
    o._s96b_use_persistent_workers = case.get("flag", True)
    if "enable_vmap" in case:          # attack 2 T4: both values are tried by G.run_entry and G.private_optuna
        o._enable_vmap = case["enable_vmap"]
    sys.audit("step5guard.phase", "call")
    _SPY["on"] = True
    try:
        if kind == "run":
            o.signal_quality = {"prediction_allowed": case["trainable"], "signal_status": "drv",
                                "unique_target_values": 1, "target_variance": 0.0, "nonzero_ratio": 0.0}
            o.compare_models = case["compare"]
            o._save_degenerate_sidecar = rec("sidecar_write")
            o._run_model_comparison = rec("training")
            o._run_single_model = rec("training")
            o.run(n_trials=1)
        elif kind == "spawn":
            o._spawn_persistent_workers([0])
        elif kind == "optuna_private":
            o.feature_schema, o.data_context = {}, {}
            o._s95_detect_cuda_gpus_no_torch = rec("device_probe", ret=1, stop=False)
            o._run_optuna_optimization(2)
        out["exc_type"] = None
    except Stop as e:
        out["exc_type"] = "STOP:" + str(e)
    except Exception as e:
        out["exc_type"] = type(e).__name__; out["msg"] = str(e)[:2000]
    finally:
        _SPY["on"] = False
    if kind == "optuna_private":
        out["optuna_studies_dir"] = os.path.isdir("optuna_studies")
print("RESULT " + json.dumps(out))
'''

DRV_WRK = r'''
import ast, contextlib, io, json, os, sys, traceback
code_dir, case_path = sys.argv[1:3]
sys.dont_write_bytecode = True
case = json.load(open(case_path))
os.chdir(case["cwd"])
#SPY#
path = os.path.join(code_dir, "nn_gpu_worker.py")
src = open(path).read()
tree = ast.parse(src)
def is_main(n):
    return (isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name)
            and n.test.left.id == "__name__")
mains = [n for n in tree.body if is_main(n)]
ns = {"__name__": "nn_gpu_worker_drv", "__file__": path}
exec(compile(ast.Module(body=[n for n in tree.body if not is_main(n)], type_ignores=[]), path, "exec"), ns)
hits = []
class Stop(BaseException):
    pass
def rec(tag, stop=True, ret=None):
    def f(*a, **k):
        hits.append(tag)
        if stop:
            raise Stop(tag)
        return ret
    return f
import torch, numpy
for n in ("set_device", "synchronize", "empty_cache", "get_device_properties", "init"):
    if hasattr(torch.cuda, n):
        setattr(torch.cuda, n, rec("torch_cuda." + n))
torch.cuda.is_available = rec("torch_cuda.is_available", stop=False, ret=False)
class NP:
    def __getattr__(self, k):
        return getattr(numpy, k)
    def load(self, *a, **k):
        hits.append("npz_read"); raise Stop("npz_read")
ns["np"] = NP()
ns["_init_cuda"] = rec("cuda_init")
kind = case["kind"]
job = {"command": "train", "trial_number": 0, "fold_idx": 0, "X_train_path": case.get("npz", "x.npz"),
       "params": {"hidden_layers": [8], "dropout": 0.3, "epochs": 1, "learning_rate": 0.01, "batch_size": 32}}
out = {"hits": hits, "writes": writes}
e_buf = io.StringIO()
sys.audit("step5guard.phase", "call")
_SPY["on"] = kind != "spy_selftest"
try:
    with contextlib.redirect_stderr(e_buf):
        if kind == "spy_selftest":
            out["selftest"] = spy_selftest(case["cwd"])
            out["audit_ops"] = audit_selftest(case["cwd"])
        elif kind == "worker_main_spy":
            ns["_run_worker"] = rec("run_worker")
            ns["__name__"] = "__main__"
            try:
                for b in mains:
                    exec(compile(ast.Module(body=[b], type_ignores=[]), path, "exec"), ns)
                out["rc"] = 0
            except SystemExit as e:
                out["rc"] = e.code
        elif kind == "worker_run_worker":
            ns["_run_worker"]()
        elif kind == "worker_train_fold":
            ns["_train_fold"](job, "cpu", "cpu")
        elif kind == "worker_train_batch":
            ns["_train_batch"]([job, dict(job, fold_idx=1)], "cpu", "cpu")
        elif kind == "worker_serial":
            ns["_train_fold"] = rec("fold_call")
            ns["_vram_cleanup"] = rec("cleanup", stop=False)
            ns["_serial_fallback"]([job], "cpu", "cpu")
    out["exc_type"] = None
except Stop as e:
    out["exc_type"] = "STOP:" + str(e)
except Exception as e:
    out["exc_type"] = type(e).__name__; out["msg"] = str(e)[:2000]
finally:
    _SPY["on"] = False
out["stderr"] = e_buf.getvalue()[-3000:]
print("RESULT " + json.dumps(out))
'''

DRV_WATCHER = r'''
import contextlib, io, json, os, sys, types
repo, root = sys.argv[1:3]
sys.path[:0] = [repo]
import importlib.util as u
s = u.spec_from_file_location("wa_guard", os.path.join(repo, "agents", "watcher_agent.py"))
W = u.module_from_spec(s); sys.modules["wa_guard"] = W; s.loader.exec_module(W)
cfg = W.WatcherConfig(use_llm=False, manifests_dir=os.path.join(repo, "agent_manifests"),
                      history_file=os.path.join(root, "h.json"), log_file=os.path.join(root, "d.jsonl"),
                      pid_file=os.path.join(root, "p.pid"), daemon_state_file=os.path.join(root, "s.json"),
                      pending_approval_file=os.path.join(root, "pa.json"), halt_file=os.path.join(root, "halt"))
agent = W.WatcherAgent(cfg)
agent.llm_lifecycle = agent.llm_router = None
argvs = []
class Done:
    returncode, stdout, stderr = 0, "", ""
def stream(cmd, step, timeout):
    argvs.append(list(cmd)); return Done()
agent._ensure_execution_set = lambda p=None: object()
agent._run_preflight_check = lambda s: (True, "GUARD-DRV")
agent._run_step_streaming = stream
agent._run_post_step_cleanup = lambda *a, **k: None
agent._find_results = lambda *a, **k: {"from_disk": True}
W.check_output_freshness = lambda s: (False, "GUARD-DRV", False)
W.p05_freeze_dataset = lambda run_label="watcher": types.SimpleNamespace(
    path="daily3.json", sha256="0" * 64, size=0, record_count=0, manifest_id="GUARD-DRV")
W.p05_resolve_dataset_path = lambda p: str(p)
import miner.dataset_authority as _ds
for n, v in (("_active_execution_set", lambda: None), ("load_provisioning_nodes", lambda *a, **k: []),
             ("fleet_preflight", lambda *a, **k: []), ("resolve_absent_fleet_status", lambda *a, **k: "NOT_APPLICABLE"),
             ("default_provisioning_manifest_path", lambda *a, **k: "<GUARD-DRV>"),
             ("write_run_provenance", lambda *a, **k: None)):
    setattr(_ds, n, v)
W.__dict__.update(check_safety=lambda: True, notify_telegram=lambda m, *a, **k: None, PROGRESS_DISPLAY_AVAILABLE=False)
os.chdir(root)
with contextlib.redirect_stdout(io.StringIO()):
    agent.run_step(5, None)
    agent.run_step(5, {"persistent_workers": True})
print("RESULT " + json.dumps({"default": argvs[0], "workers_on": argvs[1]}))
'''

STUB = r'''
import json, os, sys, hashlib
sys.path.insert(0, os.environ["W3_REPO"])
import training_diagnostics as td
a = sys.argv[1:]
with open(os.environ["GUARD_ARGV_LOG"], "a") as f:
    f.write(json.dumps(a) + "\n")
def opt(k):
    return a[a.index(k) + 1] if k in a else None
fam = opt("--model-type")
ext = {"neural_net": ".pth", "xgboost": ".json", "lightgbm": ".txt", "catboost": ".cbm"}[fam]
score = {"neural_net": 0.1, "lightgbm": 0.2, "xgboost": 0.3, "catboost": 0.9}[fam]
ckb = f"{fam} model bytes".encode()
os.makedirs("models/reinforcement", exist_ok=True)
os.makedirs("diagnostics_outputs", exist_ok=True)
open(f"models/reinforcement/best_model{ext}", "wb").write(ckb)
json.dump({"model_type": fam, "checkpoint_path": f"models/reinforcement/best_model{ext}",
           "training_metrics": {"r2": score}},   # [B94 R2 Q4] where the parent says; BASE_REV names no file
          open(os.environ.get("S88_COMPARE_CHILD_SIDECAR") or "models/reinforcement/best_model.meta.json", "w"))
rep = {"model_type": fam, "diagnosis": {"severity": "ok"}}
rid = opt("--binding-run-id")
if rid:
    req = td.w3_request(rid, opt("--binding-run-started-at"), opt("--binding-model-id"), fam)
    os.makedirs(req["stage_dir"], exist_ok=True)
    open(os.path.join(req["stage_dir"], f"best_model{ext}"), "wb").write(ckb)
    rep.update(diagnostics_run_id=rid, binding_model_id=req["model_id"])
    if fam == "neural_net":
        rep["checkpoint_sha256"] = hashlib.sha256(ckb).hexdigest()
    open(os.path.join(req["stage_dir"], f"{fam}_diagnostics.json"), "w").write(json.dumps(rep, indent=2))
    td.w3_write_pending(req, fam, f"best_model{ext}", f"{fam}_diagnostics.json", fam == "neural_net")
if fam == "neural_net":
    open("diagnostics_outputs/training_diagnostics.json", "w").write(json.dumps(rep, indent=2))
sys.exit(0)
'''

DRV_CMP = r'''
import json, os, sys, importlib.util as u
mpo_path, repo, stub, argv_json = sys.argv[1:5]
sys.dont_write_bytecode = True
sys.path[:0] = [os.path.dirname(mpo_path), repo]
s = u.spec_from_file_location("mpo_cmp_drv", mpo_path)
m = u.module_from_spec(s); s.loader.exec_module(m)
sys.argv = [stub] + json.loads(argv_json)
try:
    rc = m.main()
except SystemExit as e:
    rc = e.code
print("RESULT " + json.dumps({"rc": rc}))
'''


def _drv(name, text):
    p = scratch() / "drv" / name
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text.replace("#SPY#", SPY))
    return p


def _result(p, tag):
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    if not line:
        raise RuntimeError(f"{tag}: driver rc {p.returncode}, no RESULT: {p.stderr[-1500:]}")
    return json.loads(line[-1][7:])


def _inventory(root):
    """{relative path: sha256 + mode, '<dir>' + mode, or the node type} of every path under root, so an overwrite,
    a chmod, a new FIFO or a symlink shows, not only a new regular file (a FIFO is never opened)."""
    import hashlib
    import stat as st
    inv = {}
    for dp, dns, fns in os.walk(root):
        for n in dns + fns:
            x = Path(dp) / n
            m = os.lstat(x)
            if st.S_ISREG(m.st_mode):
                v = hashlib.sha256(x.read_bytes()).hexdigest()
            elif st.S_ISDIR(m.st_mode):
                v = "<dir>"
            elif st.S_ISLNK(m.st_mode):
                v = "<link>" + os.readlink(x)
            else:
                v = f"<node {st.S_IFMT(m.st_mode):o}>"
            inv[str(x.relative_to(root))] = f"{v} {st.S_IMODE(m.st_mode):o}"
    return inv


def _changed(before, after):
    return sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))


def _audit_site():
    p = scratch() / "drv" / "audit_site" / "sitecustomize.py"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(AUDIT_SITE)
    return p.parent


def sandbox(tag):
    """Attack 2 T6: one case root holding HOME, TMPDIR, XDG dirs and cwd (two levels down: root/w/cwd). The audit
    log is outside the root (a sibling file) so it is not an output. Returns (root, cwd, env, log)."""
    root = newdir(tag)
    cwd = root / "w" / "cwd"
    for sub in ("home", "tmp", "w/cwd"):
        (root / sub).mkdir(parents=True)
    log = root.parent / f"{root.name}.audit.log"
    env = {k: v for k, v in ENV.items() if not k.startswith(("XDG_", "MPLCONFIG", "PYTHONPATH", "PYTHONSTARTUP",
                                                                "PYTHONUSERBASE", "TMP", "TEMP"))}
    env.update(HOME=str(root / "home"), TMPDIR=str(root / "tmp"), TMP=str(root / "tmp"), TEMP=str(root / "tmp"),
               XDG_CACHE_HOME=str(root / "home" / ".cache"), XDG_CONFIG_HOME=str(root / "home" / ".config"),
               XDG_DATA_HOME=str(root / "home" / ".local" / "share"), PYTHONPATH=str(_audit_site()),
               STEP5_AUDIT_LOG=str(log))
    return root, cwd, env, log


def read_audit(log):
    """The audit log of one case: write-class events (all processes), the per-op counts of audit_selftest, and
    whether the hook was live (install marker, call-phase marker, exit marker of the first process)."""
    rows = []
    for line in (log.read_text(errors="replace").splitlines() if log.exists() else []):
        parts = line.split("\t", 2)
        if len(parts) == 3 and parts[0].isdigit():
            rows.append((int(parts[0]), parts[1], parts[2]))
    installs = [p for p, e, _ in rows if e == "step5guard.install"]
    main = installs[0] if installs else None
    per_op, op = {}, None
    writes = []
    for p, e, a in rows:
        if e == "step5guard.op":
            op = a.strip("(),' \"")
            per_op.setdefault(op, 0)
            continue
        if e.startswith("step5guard."):
            continue
        writes.append(f"{e}:{a}"[:200])
        if op is not None:
            per_op[op] += 1
    return {"audit_writes": writes, "audit_per_op": per_op,
            "audit_installed": main is not None,
            "audit_call_marker": any(e == "step5guard.phase" for _, e, _ in rows),
            "audit_exit_marker": any(e == "step5guard.end" and p == main for p, e, _ in rows),
            "audit_processes": sorted(set(installs))}


def _audit_ok(r):
    """The hook was live for the whole driver run, and saw no write-class event in any process."""
    return (r.get("audit_installed") and r.get("audit_call_marker") and r.get("audit_exit_marker")
            and not r.get("audit_writes"))


def _run_audited(argv, tag, prepare=None, timeout=300):
    root, cwd, env, log = sandbox(tag)
    if prepare:
        prepare(root, cwd)
    before = _inventory(root)
    p = subprocess.run(argv(root, cwd), cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, capture_output=True,
                       text=True, timeout=timeout)
    return p, root, before, log


def _finish(r, root, before, log):
    r["files_written"] = _changed(before, _inventory(root))
    r.update(read_audit(log))
    return r


def run_mpo(code, case, tag):
    def prep(root, cwd):
        for name in case.get("fixtures", []):
            (cwd / name).write_text("[]")
        if case.get("fixtures"):
            (cwd / HOLDOUT_FIX).write_text("[0]")   # [R1-6]
        c = dict(case, cwd=str(cwd), inputs=[str(cwd / n) for n in case.get("fixtures", [])])
        (root / "case.json").write_text(json.dumps(c))
    p, root, before, log = _run_audited(
        lambda root, cwd: [PY, "-B", str(_drv("drv_mpo.py", DRV_MPO)), str(code), str(REPO), str(root / "case.json")],
        tag, prep)
    return _finish(_result(p, tag), root, before, log)


def run_wrk(code, kind, tag):
    def prep(root, cwd):
        (root / "case.json").write_text(json.dumps({"kind": kind, "cwd": str(cwd), "npz": str(cwd / "x.npz")}))
    p, root, before, log = _run_audited(
        lambda root, cwd: [PY, "-B", str(_drv("drv_wrk.py", DRV_WRK)), str(code), str(root / "case.json")], tag, prep)
    return _finish(_result(p, tag), root, before, log)


_WATCHER = {}


def watcher_argv():
    """WATCHER's own Step 5 argv, from run_step's formatter: default, and with persistent_workers on."""
    if not _WATCHER:
        d = newdir("watcher")
        p = subprocess.run([PY, "-B", str(_drv("drv_watcher.py", DRV_WATCHER)), str(REPO), str(d)], cwd=str(REPO),
                           env=ENV, capture_output=True, text=True, timeout=300)
        r = _result(p, "watcher")
        for k, cmd in r.items():
            i = next(j for j, a in enumerate(cmd) if a.endswith(MPO))
            _WATCHER[k] = cmd[i + 1:]
    return _WATCHER


# ── checks ───────────────────────────────────────────────────────────────────

REFUSAL_SENTINELS = ("input_read", "study_create", "child_launch", "process_spawn", "device_init")
FIX = ["survivors_with_scores.json", "train_history.json"]
# [R1-6, 2026-12-05] Step 5 reads the holdout file (default holdout_history.json in cwd) to record the
# holdout window and refuses without it. Written next to FIX, but kept off the spied input list: its
# read is not the input_read this suite watches for, and the compare control must still reach child_launch.
HOLDOUT_FIX = "holdout_history.json"


def single_argv(*extra, family="neural_net"):
    return ["--survivors", "survivors_with_scores.json", "--lottery-data", "train_history.json",
            "--model-type", family, "--trials", "1", "--output-dir", "models/reinforcement", *extra]


def _write_det(r):
    """The three write records of a case (Beta R3 Q3, attack 2 T6)."""
    return {"files_written": r["files_written"][:10], "writes_during_call": r["writes"][:10],
            "audit_writes": r["audit_writes"][:10],
            "audit_live": bool(r["audit_installed"] and r["audit_call_marker"] and r["audit_exit_marker"])}


def _no_write(r):
    return not r["files_written"] and not r["writes"] and _audit_ok(r)


def cli_refused(code, argv, tag):
    r = run_mpo(code, {"kind": "cli", "argv": argv, "fixtures": FIX}, tag)
    ok = r["rc"] == 1 and REASON_KEY in r["stderr"] and not r["hits"] and _no_write(r)
    return ok, dict({"rc": r["rc"], "reason_on_stderr": REASON_KEY in r["stderr"], "sentinels": r["hits"]},
                    **_write_det(r))


def g_cli_single_nn(code):
    return cli_refused(code, single_argv("--persistent-workers"), "cli_nn")


def g_cli_single_xgb(code):
    return cli_refused(code, single_argv("--persistent-workers", family="xgboost"), "cli_xgb")


def g_cli_compare(code):
    return cli_refused(code, ["--survivors", "survivors_with_scores.json", "--lottery-data", "train_history.json",
                              "--compare-models", "--trials", "1", "--enable-diagnostics", "--persistent-workers"],
                       "cli_cmp")


def g_cli_watcher(code):
    a = watcher_argv()["workers_on"]
    if "--persistent-workers" not in a:
        return False, {"error": "WATCHER's formatter did not emit --persistent-workers", "argv": a}
    ok, det = cli_refused(code, a, "cli_watcher")
    det["watcher_argv"] = a
    return ok, det


def g_cli_order(code):
    return cli_refused(code, single_argv("--no-persistent-workers", "--persistent-workers"), "cli_order")


# attack 2 T3: argparse takes a unique prefix (allow_abbrev), so the guard must read the parsed value, not argv text
CLI_ABBREV = [("persistent_last", single_argv("--persistent")),
              ("pers_last", single_argv("--pers")),
              ("full_first", ["--persistent-workers"] + single_argv()),
              ("persistent_first", ["--persistent"] + single_argv()),
              ("pers_first", ["--pers"] + single_argv()),
              ("no_full_then_persistent", single_argv("--no-persistent-workers", "--persistent")),
              ("no_full_then_pers", single_argv("--no-persistent-workers", "--pers")),
              ("pers_then_vmap", single_argv("--pers", "--enable-vmap")),
              ("compare_pers", ["--pers", "--survivors", "survivors_with_scores.json", "--lottery-data",
                                "train_history.json", "--compare-models", "--trials", "1"])]


def g_cli_abbrev(code):
    det, ok = {}, True
    for tag, argv in CLI_ABBREV:
        good, d = cli_refused(code, argv, f"cli_ab_{tag}")
        ok &= good
        det[tag] = d
    return ok, det


def _refused_exc(r):
    return r.get("exc_type") == "RuntimeError" and REASON_KEY in r.get("msg", "")


def _clean_refusal(r):
    """Refused with the reason, no sentinel, no write-class audit event in any process, nothing new or changed
    under the case root, and the in-process spy saw nothing."""
    return _refused_exc(r) and not r["hits"] and _no_write(r)


def _refusal_det(r):
    return dict({"exc": r.get("exc_type"), "reason": REASON_KEY in r.get("msg", ""), "sentinels": r["hits"]},
                **_write_det(r))


RUN_FAMILIES = ("neural_net", "xgboost")   # Beta R3 Q3 / attack T2: a tree family alongside the NN


VMAP_VALUES = (True, False)   # attack 2 T4: workers on with vmap off is the old serial S96B case


def g_run_entry(code):
    det, ok = {}, True
    for fam in RUN_FAMILIES:
        for trainable in (False, True):
            for compare in (False, True):
                for vmap in VMAP_VALUES:
                    r = run_mpo(code, {"kind": "run", "trainable": trainable, "compare": compare, "model_type": fam,
                                       "enable_vmap": vmap}, f"run_{fam[:3]}_{int(trainable)}{int(compare)}{int(vmap)}")
                    ok &= _clean_refusal(r)
                    det[f"{fam},trainable={trainable},compare={compare},vmap={vmap}"] = _refusal_det(r)
    return ok, det


def g_spawn(code):
    r = run_mpo(code, {"kind": "spawn"}, "spawn")
    return _clean_refusal(r), _refusal_det(r)


def g_spawn_sites(code):
    tree = ast.parse((code / MPO).read_text())
    named_in, callers = set(), []
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        for n in ast.walk(fn):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "nn_gpu_worker" in n.value \
                    and n.value.endswith(".py"):
                named_in.add(fn.name)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                    and n.func.attr == "_spawn_persistent_workers":
                callers.append((fn.name, n.lineno))
    ok = named_in == {"_spawn_persistent_workers"} and len(callers) == 3
    return ok, {"worker_script_named_in": sorted(named_in), "spawn_calls": callers}


def g_worker_script(code):
    """python nn_gpu_worker.py as WATCHER's spawn would run it, in the sandbox with the audit hook (no driver, so
    no call-phase marker is required here)."""
    p, root, before, log = _run_audited(lambda root, cwd: [PY, "-B", str(code / WRK)], "worker_script")
    r = _finish({"writes": []}, root, before, log)
    ok = (p.returncode == 1 and REASON_KEY in p.stderr and '"ready"' not in p.stdout and not r["files_written"]
          and r["audit_installed"] and r["audit_exit_marker"] and not r["audit_writes"])
    return ok, {"rc": p.returncode, "reason_on_stderr": REASON_KEY in p.stderr, "stdout": p.stdout[-300:],
                "files_written": r["files_written"][:10], "audit_writes": r["audit_writes"][:10],
                "audit_installed": r["audit_installed"], "audit_exit_marker": r["audit_exit_marker"]}


def g_worker_main_spy(code):
    r = run_wrk(code, "worker_main_spy", "w_main")
    ok = r.get("rc") == 1 and REASON_KEY in r["stderr"] and not r["hits"] and _no_write(r)
    return ok, dict({"rc": r.get("rc"), "exc": r.get("exc_type"), "reason_on_stderr": REASON_KEY in r["stderr"],
                     "sentinels": r["hits"]}, **_write_det(r))


def _wrk_refused(code, kind):
    r = run_wrk(code, kind, kind)
    return _clean_refusal(r), _refusal_det(r)


def g_worker_run_worker(code):
    return _wrk_refused(code, "worker_run_worker")


def g_worker_train_fold(code):
    return _wrk_refused(code, "worker_train_fold")


def g_worker_train_batch(code):
    return _wrk_refused(code, "worker_train_batch")


def g_worker_serial(code):
    return _wrk_refused(code, "worker_serial")


def g_default_controls(code):
    det, ok = {}, True
    for tag, argv, want in (("enable_vmap_only", single_argv("--enable-vmap"), "input_read"),
                            ("switch_pair_off_last", single_argv("--persistent-workers", "--no-persistent-workers",
                                                                 "--enable-vmap"), "input_read"),
                            # [B136 s311a] the compare parent now reads the survivors file (the input check before
                            # any family runs) before it launches children: its next sentinel is input_read.
                            # G.default_vs_base still checks the default reaches all 4 child argvs.
                            ("watcher_default", watcher_argv()["default"], "input_read")):
        r = run_mpo(code, {"kind": "cli", "argv": argv, "fixtures": FIX}, f"ctl_{tag}")
        good = r["hits"][:1] == [want] and REASON_KEY not in r["stderr"]
        ok &= good
        det[tag] = {"rc": r["rc"], "sentinels": r["hits"], "reason_on_stderr": REASON_KEY in r["stderr"]}
    a = watcher_argv()["default"]
    det["watcher_default_has_enable_vmap"] = "--enable-vmap" in a
    det["watcher_default_has_persistent_workers"] = "--persistent-workers" in a
    ok &= det["watcher_default_has_enable_vmap"] and not det["watcher_default_has_persistent_workers"]
    for fam in RUN_FAMILIES:
        r = run_mpo(code, {"kind": "run", "trainable": True, "compare": False, "flag": False, "model_type": fam},
                    f"ctl_run_{fam[:3]}")
        det[f"run_attribute_off_{fam}"] = {"sentinels": r["hits"], "exc": r.get("exc_type"),
                                           "reason": REASON_KEY in r.get("msg", "")}
        ok &= r["hits"] == ["training"]
    return ok, det


def _flat(x, pre=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(_flat(v, f"{pre}/{k}"))
        return out
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out.update(_flat(v, f"{pre}[{i}]"))
        return out
    return {pre: x}


_CMP_ROOT = {}   # [R1-6] tag -> run root (the new children's --holdout-history is checked against it)


def _cmp_run(mpo_path, argv, tag):
    root = newdir(tag)
    _CMP_ROOT[tag] = root
    for n in FIX:
        (root / n).write_text("[]")
    (root / HOLDOUT_FIX).write_text("[0]")   # [R1-6]
    stub = root.parent / f"{tag}_stub.py"   # outside the run root so it is not an output
    stub.write_text(STUB)
    log = root.parent / f"{tag}_argv.jsonl"
    p = subprocess.run([PY, "-B", str(_drv("drv_cmp.py", DRV_CMP)), str(mpo_path), str(REPO), str(stub),
                        json.dumps(argv)], cwd=str(root), env=dict(ENV, GUARD_ARGV_LOG=str(log)),
                       capture_output=True, text=True, timeout=600)
    r = _result(p, tag)
    files = {}
    stamps = sorted({m for f in root.rglob("*") for m in re.findall(r"\d{8}_\d{6}", str(f.relative_to(root)))})
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.name not in FIX and f.name != HOLDOUT_FIX:
            # archive dir stamps (S88_YYYYMMDD_HHMMSS) are run-dependent: renamed T0, T1, ... in time order
            rel = re.sub(r"\d{8}_\d{6}", lambda mm: f"<T{stamps.index(mm.group(0))}>", str(f.relative_to(root)))
            b = f.read_bytes()
            try:
                obj = json.loads(b)
                if f.name.startswith("compare_models_summary"):
                    obj.pop("compare_k_folds", None)  # [B119] Covered by the fold-specific suite.
                files[rel] = _flat(obj)
            except Exception:
                files[rel] = {"<bytes>": b.decode("latin-1")}
    argvs = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    return r["rc"], argvs, files, REASON_KEY in p.stderr


def _take_sidecar_sha(files, root):
    """[B94 U1] sidecar_sha256 is the one summary field added since BASE_REV. It is checked, then removed from
    `files`: each compare summary under root must give, for each of the four families, the sha256 of that
    family's own archived sidecar. A missing, null or wrong value is False. Anywhere else it is left in place."""
    good = {}
    for p in sorted(root.rglob("compare_models_summary*.json")):
        s = json.loads(p.read_bytes())
        arch = root / "models" / "reinforcement" / "compare_models" / s["run_id"]
        for m in ("catboost", "lightgbm", "neural_net", "xgboost"):
            side = arch / m / "best_model.meta.json"
            want = hashlib.sha256(side.read_bytes()).hexdigest() if side.is_file() else "no archived sidecar"
            good[f"{p.name}:{m}"] = s["models"].get(m, {}).get("sidecar_sha256") == want
    for rel, kv in files.items():
        if Path(rel).name.startswith("compare_models_summary"):
            for k in [k for k in kv if re.fullmatch(r"/models/[^/]+/sidecar_sha256", k)]:
                del kv[k]
    return bool(good) and all(good.values()), sorted(k for k, v in good.items() if not v)


def g_default_vs_base(code):
    base = newdir("base_copy") / MPO
    base.write_bytes(subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_REV}:{MPO}"], check=True,
                                    capture_output=True).stdout)
    argv = watcher_argv()["default"]
    # BASE_REV predates the shipped B119 switch. Keep WATCHER's full argv for the new script.
    switch = "--apply-compare-k-folds"
    assert argv.count(switch) == 1, argv
    base_argv = argv.copy()
    base_argv.remove(switch)
    rb1, ab1, fb1, _ = _cmp_run(base, base_argv, "cmp_base1")
    rb2, ab2, fb2, _ = _cmp_run(base, base_argv, "cmp_base2")
    rn, an, fn, reason_new = _cmp_run(code / MPO, argv, "cmp_new")
    sha_ok, sha_bad = _take_sidecar_sha(fn, _CMP_ROOT["cmp_new"])   # [B94 U1]
    run_dep = {}
    for rel in set(fb1) | set(fb2):
        a, b = fb1.get(rel, {}), fb2.get(rel, {})
        keys = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
        if keys:
            run_dep[rel] = sorted(keys)
    def scrub(files):
        return {rel: {k: v for k, v in kv.items() if k not in run_dep.get(rel, ())} for rel, kv in files.items()}
    fams = sorted(a[a.index("--model-type") + 1] for a in an if "--model-type" in a)
    # [grading fix 6] Step 5 --record-training-input defaults to on (owner ruling 2026-11-29 21:00) and
    # the compare parent passes it to each child; BASE_REV has no such flag. That pair alone is removed
    # before the child command lines are compared, and each new child must carry it as on.
    def _no_rti(a):
        return [x for i, x in enumerate(a) if not (x == "--record-training-input" or
                                                    (i > 0 and a[i - 1] == "--record-training-input"))]
    rti_on = bool(an) and all(any(a[i:i + 2] == ["--record-training-input", "on"] for i in range(len(a)))
                              for a in an)
    an = [_no_rti(a) for a in an]
    # [R1-6, 2026-12-05] the compare parent passes the holdout file to each child (each child writes its
    # own sidecar); BASE_REV has no such flag. That pair alone is removed, and each new child must carry it.
    hold_abs = os.path.abspath(str(_CMP_ROOT["cmp_new"] / HOLDOUT_FIX))
    def _no_hold(a):
        return [x for i, x in enumerate(a) if not (x == "--holdout-history" or
                                                    (i > 0 and a[i - 1] == "--holdout-history"))]
    hold_on = bool(an) and all(any(a[i:i + 2] == ["--holdout-history", hold_abs] for i in range(len(a))) for a in an)
    an = [_no_hold(a) for a in an]
    # B119 forwards the shipped fold count to each new child. Check the pair before removing it.
    for a in an:
        assert a.count("--k-folds") == 1, a
        i = a.index("--k-folds")
        assert a[i + 1:i + 2] == ["20"], a
        del a[i:i + 2]
    det = {"rc_base": rb1, "rc_new": rn, "reason_on_stderr_new": reason_new, "children": len(an), "families": fams,
           "child_argv_equal": an == ab1 == ab2, "file_set_equal": set(fn) == set(fb1),
           "contents_equal_after_scrub": scrub(fn) == scrub(fb1), "run_dependent_fields_excluded": run_dep,
           "n_files": len(fn), "any_child_has_persistent_workers": any("--persistent-workers" in a for a in an),
           "new_children_record_training_input_on": rti_on, "new_children_holdout_history": hold_on,
           "new_sidecar_sha256_ok": sha_ok, "new_sidecar_sha256_bad": sha_bad}
    ok = (rb1 == rb2 == rn == 0 and not reason_new and len(an) == 4 and det["child_argv_equal"] and det["file_set_equal"]
          and rti_on and hold_on and sha_ok
          and det["contents_equal_after_scrub"] and not det["any_child_has_persistent_workers"])
    return ok, det


# ── guard sites (for G.sites and the mutants) ───────────────────────────────

def _is_main_if(n):
    return (isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name)
            and n.test.left.id == "__name__")


def guard_sites(src, expected):
    """{function name or '__main__': [(first_line, last_line), ...]} of the guard statements."""
    tree = ast.parse(src)
    consts = set()
    for n in tree.body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None and any(
                isinstance(c, ast.Constant) and isinstance(c.value, str) and REASON_KEY in c.value
                for c in ast.walk(n.value)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                if isinstance(t, ast.Name):
                    consts.add(t.id)

    def mentions(node):
        for c in ast.walk(node):
            if isinstance(c, ast.Name) and c.id in consts:
                return True
            if isinstance(c, ast.Constant) and isinstance(c.value, str) and REASON_KEY in c.value:
                return True
        return False

    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    helpers = {f.name for f in funcs if f.name not in expected and mentions(f)}

    def is_ref(c):
        if isinstance(c, ast.Name) and (c.id in consts or c.id in helpers):
            return True
        if isinstance(c, ast.Attribute) and c.attr in helpers:
            return True
        return isinstance(c, ast.Constant) and isinstance(c.value, str) and REASON_KEY in c.value

    scopes = [(f.name, f) for f in funcs if f.name in expected]
    scopes += [("__main__", n) for n in tree.body if _is_main_if(n)]
    sites = {}
    for name, scope in scopes:
        parents = {}
        for p in ast.walk(scope):
            for ch in ast.iter_child_nodes(p):
                parents[ch] = p
        found = []
        for c in ast.walk(scope):
            if not is_ref(c):
                continue
            chain, x = [], c
            while x is not scope and x in parents:
                x = parents[x]
                if isinstance(x, ast.stmt) and x is not scope:
                    chain.append(x)
            # skip a reference nested in a function defined inside the scope
            if any(isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for s in chain):
                continue
            ifs = [s for s in chain if isinstance(s, ast.If) and not _is_main_if(s)]
            if ifs:
                found.append((ifs[0].lineno, ifs[0].end_lineno))
                continue
            st = chain[0]
            body = next(getattr(parents[st], f) for f in ("body", "orelse", "finalbody", "handlers")
                        if isinstance(getattr(parents[st], f, None), list) and st in getattr(parents[st], f))
            i = body.index(st)
            end = st.end_lineno
            for nxt in body[i + 1:]:     # the refusal's following exit or raise
                if isinstance(nxt, ast.Raise) or (isinstance(nxt, ast.Expr) and isinstance(nxt.value, ast.Call) and
                                                 ast.unparse(nxt.value.func) in ("sys.exit", "exit", "os._exit",
                                                                                 "_sys.exit", "raise_")):
                    end = nxt.end_lineno
                else:
                    break
            found.append((st.lineno, end))
        if found:
            # drop ranges inside another range
            found = sorted(set(found))
            keep = [r for r in found if not any(o != r and o[0] <= r[0] and r[1] <= o[1] for o in found)]
            sites.setdefault(name, []).extend(keep)
    return sites


def remove_sites(src, ranges):
    lines = src.splitlines(keepends=True)
    for a, b in sorted(ranges, reverse=True):
        indent = lines[a - 1][:len(lines[a - 1]) - len(lines[a - 1].lstrip())]
        lines[a - 1:b] = [f"{indent}pass  # MUTANT: guard removed (lines {a}-{b})\n"]
    return "".join(lines)


def g_sites(code):
    ms = guard_sites((code / MPO).read_text(), set(MPO_GUARDS) | OPTIONAL)
    ws = guard_sites((code / WRK).read_text(), set(WRK_GUARDS))
    miss = [f"{MPO}:{k}" for k in MPO_GUARDS if k not in ms] + [f"{WRK}:{k}" for k in WRK_GUARDS if k not in ws]
    return not miss, {"mpo": ms, "worker": ws, "missing": miss}


# with the guard removed, what each family's private Optuna call reaches first (Beta R3 Q3 / attack T1, attack 2 T5):
# the NN probes the GPUs before the study; a tree family goes straight to the study
OPTUNA_REACH = {"neural_net": ["device_probe", "study_create"], "xgboost": ["study_create"]}


def g_private_optuna(code):
    """Beta R3 Q3 / attack T1, attack 2 T4/T5: a direct _run_optuna_optimization call with the attribute set is
    refused before the study directory, the GPU probe and the study, and writes nothing, for the NN and a tree
    family, with _enable_vmap True and False."""
    det, ok = {}, True
    for fam in RUN_FAMILIES:
        for vmap in VMAP_VALUES:
            r = run_mpo(code, {"kind": "optuna_private", "model_type": fam, "enable_vmap": vmap},
                        f"optuna_private_{fam[:3]}_{int(vmap)}")
            ok &= _clean_refusal(r) and r.get("optuna_studies_dir") is False
            det[f"{fam},vmap={vmap}"] = dict(_refusal_det(r), optuna_studies_dir_made=r.get("optuna_studies_dir"),
                                             family=fam)
    return ok, det


def g_private_optuna_off(code):
    """Beta R3 Q3 additional gap: with the attribute off the same call is not blocked; it reaches its first
    boundary (OPTUNA_REACH) and stops at the study sentinel (so an unconditional guard here goes red)."""
    det, ok = {}, True
    for fam in RUN_FAMILIES:
        r = run_mpo(code, {"kind": "optuna_private", "flag": False, "model_type": fam}, f"optuna_private_off_{fam[:3]}")
        ok &= r.get("exc_type") == "STOP:study_create" and r["hits"] == OPTUNA_REACH[fam]
        det[fam] = {"exc": r.get("exc_type"), "reason": REASON_KEY in r.get("msg", ""), "sentinels": r["hits"],
                    "optuna_studies_dir_made": r.get("optuna_studies_dir"), "audit_writes": r["audit_writes"][:10],
                    "writes_during_call": r["writes"][:10]}
    return ok, det


# attack 2 T6: audit_selftest ops the audit hook must see (>= 1 event each), and the paths the inventory must see
AUDIT_OPS_SEEN = ["open_w", "io_FileIO_w", "os_open_creat", "path_write_text", "path_mkdir", "os_replace",
                  "os_remove", "os_truncate", "shutil_rmtree", "np_save", "tempfile_mkstemp", "sqlite3_connect",
                  "os_system_up", "subprocess_popen_up", "os_posix_spawn", "os_fork_exec"]
INVENTORY_SEEN = ["w/T_system", "w/T_popen", "w/T_torch.pth"]


def g_write_spy_live(code):
    """The write records are live in both drivers: the in-process spy records each python-level boundary; the
    audit hook records each audited op (and not a read), including io.FileIO, sqlite3, os.system, subprocess,
    posix_spawn and fork+exec; the root inventory shows the writes made one folder up by os.system, by a
    subprocess and by torch.save (C++ writer, no audit event)."""
    det, ok = {}, True
    for name, r in (("mpo_driver", run_mpo(code, {"kind": "spy_selftest"}, "spy_mpo")),
                    ("worker_driver", run_wrk(code, "spy_selftest", "spy_wrk"))):
        st = r.get("selftest") or {}
        unseen = sorted(k for k, n in st.items() if k != "READ" and n < 1)
        ops = r.get("audit_ops") or []
        po = r["audit_per_op"]
        audit_unseen = sorted(k for k in AUDIT_OPS_SEEN if po.get(k, 0) < 1)
        inv_unseen = [k for k in INVENTORY_SEEN if k not in r["files_written"]]
        good = (len(st) == 15 and not unseen and st.get("READ") == 0 and r["files_written"] != []
                and set(AUDIT_OPS_SEEN) | {"READ", "torch_save_up_C_level"} == set(ops)
                and not audit_unseen and po.get("READ") == 0 and not inv_unseen
                and r["audit_installed"] and r["audit_call_marker"] and r["audit_exit_marker"])
        ok &= good
        det[name] = {"records_per_op": st, "unseen_ops": unseen, "audit_per_op": po, "audit_unseen_ops": audit_unseen,
                     "inventory_unseen": inv_unseen, "audit_processes": len(r["audit_processes"])}
    return ok, det


GATES = {
    "G.sites": g_sites, "G.cli_single_nn": g_cli_single_nn, "G.cli_single_xgb": g_cli_single_xgb,
    "G.cli_compare": g_cli_compare, "G.cli_watcher": g_cli_watcher, "G.cli_order": g_cli_order,
    "G.run_entry": g_run_entry, "G.spawn": g_spawn, "G.spawn_sites": g_spawn_sites,
    "G.worker_script": g_worker_script, "G.worker_main_spy": g_worker_main_spy,
    "G.worker_run_worker": g_worker_run_worker, "G.worker_train_fold": g_worker_train_fold,
    "G.worker_train_batch": g_worker_train_batch, "G.worker_serial": g_worker_serial,
    "G.default_controls": g_default_controls, "G.default_vs_base": g_default_vs_base,
    "G.private_optuna": g_private_optuna, "G.private_optuna_off": g_private_optuna_off,
    "G.write_spy_live": g_write_spy_live, "G.cli_abbrev": g_cli_abbrev,
}

CLI_GATES = ["G.cli_single_nn", "G.cli_single_xgb", "G.cli_compare", "G.cli_watcher", "G.cli_order", "G.cli_abbrev"]
# (file, guarded function) -> the gates that must turn red, each with a sentinel reached
MUTANTS = [(MPO, "main", CLI_GATES), (MPO, "run", ["G.run_entry"]), (MPO, "_spawn_persistent_workers", ["G.spawn"]),
           (MPO, "_run_optuna_optimization", ["G.private_optuna"])]
MUTANTS += [(WRK, k, ["G." + v]) for k, v in WRK_GUARDS.items()]
# Beta R3 Q3 / attack T1: with its guard removed the private Optuna call must reach the study/device boundary,
# in every case of G.private_optuna (per family, OPTUNA_REACH), and the audit hook must see its real
# Path("optuna_studies").mkdir (attack 2 T6: binds "the hook sees writes during the call" to a real code path)
MUST_REACH = {"_run_optuna_optimization": OPTUNA_REACH}
MUST_AUDIT_WRITE = {"_run_optuna_optimization": ("os.mkdir:", "optuna_studies")}
# Beta R3 Q3 additional gap: each conditional guard made unconditional ("if True:") must turn these default
# gates red with the reason seen, so a guard that refuses everything cannot pass
UNCONDITIONAL = [(MPO, "main", ["G.default_controls", "G.default_vs_base"]), (MPO, "run", ["G.default_controls"]),
                 (MPO, "_run_optuna_optimization", ["G.private_optuna_off"])]


def run_gate(name, code):
    try:
        return GATES[name](code)
    except Exception as e:
        import traceback
        return False, f"gate raised {e!r}: {traceback.format_exc()[-900:]}"


def _sentinel_reached(det):
    s = json.dumps(det)
    return any(f'"{t}' in s for t in REFUSAL_SENTINELS + ("sidecar_write", "training", "run_worker", "cuda_init",
                                                          "npz_read", "fold_call", "cleanup", "torch_cuda.",
                                                          "device_probe"))


def _reason_seen(x):
    """True if any key naming 'reason' holds True anywhere in a gate detail."""
    if isinstance(x, dict):
        return any((("reason" in str(k)) and v is True) or _reason_seen(v) for k, v in x.items())
    if isinstance(x, list):
        return any(_reason_seen(v) for v in x)
    return False


def make_unconditional(src, site):
    """Replace the test of the guard's `if` at site[0] with True (the guard then refuses every call)."""
    node = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.If) and n.lineno == site[0])
    t = node.test
    assert t.lineno == t.end_lineno == node.lineno, "guard test spans lines"
    lines = src.splitlines(keepends=True)
    ln = lines[t.lineno - 1]
    b = ln.encode()
    lines[t.lineno - 1] = (b[:t.col_offset] + b"True" + b[t.end_col_offset:]).decode()
    return "".join(lines)


@pytest.mark.parametrize("name", list(GATES))
def test_gate(name):
    ok, detail = run_gate(name, CODE)
    print(f"{name}: {json.dumps(detail, default=str)[:3000]}")
    if ok == "INFO":
        return
    assert ok is True, f"{name}: {detail}"


@pytest.mark.parametrize("fname,func,gates", MUTANTS, ids=[f"{f.split('.')[0][:3]}:{g}" for f, g, _ in MUTANTS])
def test_mutant(fname, func, gates):
    expected = set(MPO_GUARDS) | OPTIONAL if fname == MPO else set(WRK_GUARDS)
    src = (CODE / fname).read_text()
    sites = guard_sites(src, expected)
    assert func in sites, f"guard not found in {fname}:{func} (nothing to mutate)"
    mdir = newdir(f"mutant_{func.strip('_')}")
    for f in (MPO, WRK):
        shutil.copy2(CODE / f, mdir / f)
    (mdir / fname).write_text(remove_sites(src, sites[func]))
    print(f"mutant {fname}:{func} removes lines {sites[func]}")
    for g in gates:
        ok, detail = run_gate(g, mdir)
        print(f"  {g} on mutant: ok={ok} {json.dumps(detail, default=str)[:1500]}")
        assert ok is False, f"mutant {fname}:{func} NOT killed by {g}: {detail}"
        assert not str(detail).startswith("gate raised"), f"mutant {func}: gate crashed, not a clean red: {detail}"
        assert _sentinel_reached(detail), f"mutant {func}: {g} red but no sentinel reached: {detail}"
        if func in MUST_REACH:
            cases = {k: v for k, v in detail.items() if isinstance(v, dict) and "family" in v}
            assert len(cases) == len(RUN_FAMILIES) * len(VMAP_VALUES), f"mutant {func}: cases {sorted(cases)}"
            for k, v in cases.items():
                need = set(MUST_REACH[func][v["family"]])
                assert need <= set(v["sentinels"]), f"mutant {func}: {g} {k} must reach {sorted(need)}: {v}"
                want = MUST_AUDIT_WRITE[func]
                assert any(w.startswith(want[0]) and want[1] in w for w in v["audit_writes"]), \
                    f"mutant {func}: {g} {k}: the audit hook did not see {want!r}: {v}"


@pytest.mark.parametrize("fname,func,gates", UNCONDITIONAL,
                         ids=[f"uncond:{f.split('.')[0][:3]}:{g}" for f, g, _ in UNCONDITIONAL])
def test_unconditional_mutant(fname, func, gates):
    src = (CODE / fname).read_text()
    sites = guard_sites(src, set(MPO_GUARDS) | OPTIONAL)
    assert func in sites and len(sites[func]) == 1, f"one guard expected in {fname}:{func}: {sites.get(func)}"
    mdir = newdir(f"uncond_{func.strip('_')}")
    for f in (MPO, WRK):
        shutil.copy2(CODE / f, mdir / f)
    msrc = make_unconditional(src, sites[func][0])
    assert msrc != src
    (mdir / fname).write_text(msrc)
    print(f"unconditional mutant {fname}:{func} at line {sites[func][0][0]}")
    for g in gates:
        ok, detail = run_gate(g, mdir)
        print(f"  {g} on mutant: ok={ok} {json.dumps(detail, default=str)[:1500]}")
        assert ok is False, f"unconditional mutant {func} NOT killed by {g}: {detail}"
        assert not str(detail).startswith("gate raised"), f"unconditional {func}: {g} crashed: {detail}"
        assert _reason_seen(detail), f"unconditional {func}: {g} red but the refusal was not seen: {detail}"
