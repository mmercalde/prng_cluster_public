#!/usr/bin/env python3
"""[s418a attack, d4 round 2] An independent write tracer and loss injector for one real Step 1
run (the B123 harness of tests/test_step1_b123_published_trial_config.py: only the coordinator
and the sieve are stubbed). Not a test; driven by tests/attack_s418a/test_s418a_*.py and by
/tmp/s418a runners. CPU only, no network.

It does NOT use s414a's named loss hooks (tests/b123_d4_lock_probe.py LOSS_POINTS). Instead:

* every write the process makes after its first folder lock is an EVENT, seen at the moment it
  is about to happen (pre-op):
    - audit hook: `open` for writing (any O_WRONLY/O_RDWR/O_CREAT/O_TRUNC or w/a/x/+ mode),
      `os.rename` (also os.replace), `os.remove`, `os.truncate`, `os.mkdir`, `os.rmdir`,
      `os.chmod`, `shutil.*`;
    - SQLite: every connection made through `sqlite3.connect` (Optuna's SQLAlchemy engine and
      database_system's direct connections) gets a trace callback; INSERT/UPDATE/DELETE/
      REPLACE/CREATE/DROP/ALTER/COMMIT/BEGIN IMMEDIATE/EXCLUSIVE statements are events;
* every call of the lock self-check (`stop_unless_held`, `verify_checkpoint_folder_held`) is
  a GUARD line, with its `where`;
* `--lose-at-event K` loses the lock right before event K ([s424a] checkpoint.lock replaced by
  rename, the only loss an OFD lock has; s418a: the POSIX hazard, an open and close of
  checkpoint.lock in this process), starts a REAL second process that takes the folder and
  holds it, snapshots the sha256 of every file under --tmp and --ckpt-root (checkpoint.lock
  not opened), and lets the run go on. Every later event is logged as AFTER_LOSS.
* `--lose-at-guard N` loses the lock right AFTER the N-th guard returned (the check passed),
  i.e. inside the check-then-write window of that guard.
* `--lose-at-seconds S` loses the lock from a timer thread S seconds after the first lock.

The log (--log, one JSON object per line, written with os.write so that it survives os._exit)
holds EVENT, GUARD, LOSS and END records.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

A = None
LOG_FD = None
STATE = {"n": 0, "guards": 0, "lost": False, "busy": False, "armed": False, "t0": None}
ME = os.path.abspath(__file__)


def _log(rec):
    rec["t_ns"] = time.perf_counter_ns()
    rec["pid"] = os.getpid()
    os.write(LOG_FD, (json.dumps(rec, default=str) + "\n").encode())


def _where():
    """innermost frames of repository code (not optuna/sqlalchemy/this file)."""
    out = []
    f = sys._getframe(2)
    tree = A.tree
    while f is not None and len(out) < 4:
        fn = f.f_code.co_filename
        if fn.startswith(tree) and "/tests/attack_s418a/" not in fn and fn != ME:
            out.append(f"{os.path.relpath(fn, tree)}:{f.f_lineno} {f.f_code.co_name}")
        f = f.f_back
    return out


def _snapshot():
    out = {}
    for top in (A.tmp, A.ckpt_root):
        for q in sorted(Path(top).rglob("*")):
            if q.is_file() and q.name != "checkpoint.lock" and "__pycache__" not in str(q):
                try:
                    out[str(q)] = hashlib.sha256(q.read_bytes()).hexdigest()
                except OSError as e:
                    out[str(q)] = f"unreadable {e}"
    return out


def lose(how):
    if STATE["lost"]:
        return
    STATE["lost"] = True
    STATE["busy"] = True
    try:
        from utils import checkpoint_folder_lock as L
        held = list(L.held_checkpoint_folders())
        folder = held[0]
        # [s424a] the only loss an OFD lock has left: checkpoint.lock replaced by rename (a hand
        # action or a deliberate lock-break); s418a: an open and close (the POSIX hazard)
        new = os.path.join(folder, "checkpoint.lock.s424a-replacement")
        with open(new, "w"):
            pass
        os.rename(new, os.path.join(folder, "checkpoint.lock"))
        x = subprocess.Popen([sys.executable, ME, "holdx", "--tree", A.tree, "--dir", folder],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                             cwd=A.tree)
        line = x.stdout.readline().strip()
        snap = _snapshot()
        rep = {"how": how, "x_pid": x.pid, "x_line": line, "folder": folder, "snapshot": snap,
               "event_n": STATE["n"], "guards": STATE["guards"]}
        tmp = A.loss_report + ".tmp"
        with open(tmp, "w") as fh:
            fh.write(json.dumps(rep))
        os.replace(tmp, A.loss_report)
        _log({"kind": "LOSS", "how": how, "x_line": line, "x_pid": x.pid})
    finally:
        STATE["busy"] = False


WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


def _is_write_open(args):
    path, mode, flags = (list(args) + [None, None, None])[:3]
    if isinstance(path, int) or path is None:
        return None
    p = os.fsdecode(path) if not isinstance(path, str) else path
    if p.startswith(("/proc", "/dev", "/sys")) or "__pycache__" in p:
        return None
    w = False
    if isinstance(mode, str):
        w = any(c in mode for c in "wax+")
    elif isinstance(flags, int):
        w = bool(flags & WRITE_FLAGS)
    return p if w else None


def _event(kind, target):
    if STATE["busy"] or not STATE["armed"]:
        return
    STATE["busy"] = True
    try:
        STATE["n"] += 1
        n = STATE["n"]
        lost = STATE["lost"]
        if A.lose_at_event and n == A.lose_at_event and not lost:
            STATE["busy"] = False
            lose(f"event {n}")
            STATE["busy"] = True
        _log({"kind": "EVENT", "n": n, "what": kind, "target": target,
              "after_loss": STATE["lost"], "at": _where()})
    finally:
        STATE["busy"] = False


PROC = {"/proc/locks": 0, "/proc/self/mountinfo": 0}


def _audit_count(name, args):
    if name == "open" and args and args[0] in PROC:
        PROC[args[0]] += 1


def _audit(name, args):
    if name == "open" and args and args[0] in PROC:
        PROC[args[0]] += 1
    if STATE["busy"] or not STATE["armed"]:
        return
    if name == "open":
        p = _is_write_open(args)
        if p:
            _event("open-w", p)
    elif name in ("os.rename", "os.remove", "os.truncate", "os.mkdir", "os.rmdir", "os.chmod",
                  "os.link", "os.symlink") or name.startswith("shutil."):
        tgt = [os.fsdecode(a) if isinstance(a, (bytes, str)) else a for a in args[:2]]
        if any(isinstance(t, str) and t.startswith(("/proc", "/dev")) for t in tgt):
            return
        _event(name, tgt)


SQL_WRITE = ("INSERT", "UPDATE", "DELETE", "REPLACE", "CREATE", "DROP", "ALTER", "COMMIT",
             "BEGIN IMMEDIATE", "BEGIN EXCLUSIVE")


def _patch_sqlite():
    import sqlite3
    real = sqlite3.connect

    def connect(database, *a, **k):
        con = real(database, *a, **k)
        db = str(database)

        def cb(sql):
            s = sql.lstrip().upper()
            if s.startswith(SQL_WRITE):
                _event("sql", [db, sql.strip()[:120]])
        try:
            con.set_trace_callback(cb)
        except Exception:
            pass
        return con
    sqlite3.connect = connect
    sqlite3.dbapi2.connect = connect


def _patch_guards():
    from utils import checkpoint_folder_lock as L

    def wrap(name):
        real = getattr(L, name, None)
        if real is None:
            return

        def w(*x, **k):
            where = k.get("where", name)
            if not STATE["busy"]:
                _log({"kind": "GUARD", "fn": name, "where": where, "n_before": STATE["n"],
                      "at": _where()})
            out = real(*x, **k)
            if name == ("stop_unless_held" if hasattr(L, "stop_unless_held")
                        else "verify_checkpoint_folder_held"):
                STATE["guards"] += 1
                if A.lose_at_guard and STATE["guards"] == A.lose_at_guard and STATE["armed"]:
                    lose(f"after guard {STATE['guards']} ({where})")
                if A.lose_after_where and where == A.lose_after_where and STATE["armed"]:
                    lose(f"right after the {where!r} check passed")
            return out
        setattr(L, name, w)
    wrap("stop_unless_held")
    wrap("verify_checkpoint_folder_held")
    real_take = L.take_checkpoint_folder_lock

    def take(*x, **k):
        out = real_take(*x, **k)
        if not STATE["armed"]:
            STATE["armed"] = True
            STATE["t0"] = time.time()
            _log({"kind": "ARMED", "folder": x[0] if x else k.get("checkpoint_dir")})
            if A.lose_at_seconds:
                t = threading.Timer(A.lose_at_seconds, lambda: lose(f"timer {A.lose_at_seconds}s"))
                t.daemon = True
                t.start()
        return out
    L.take_checkpoint_folder_lock = take


def _open_search(tmp, trials):
    """A search in this run's own ledger (tmp/prng_analysis.db) that the run is the first chunk
    of (step1_search_id set). Its dataset needs a full identity; the frozen alias gets one."""
    import agents.watcher_agent as W
    from database_system import DistributedPRNGDatabase
    from miner.dataset_authority import get_frozen_dataset
    fz = get_frozen_dataset()
    final = {"prng_type": "java_lcg", "test_both_modes": False, "window_trials": trials,
             "max_seeds": 1000, "strategy": "bayesian", "n_parallel": 1,
             "enable_pruning": False}
    led = DistributedPRNGDatabase().step1_search_ledger()
    rec, _ = led.open_search(
        configuration=W.step1_presented_configuration(final, None), range_start=0,
        range_end_exclusive=2 ** 32,
        dataset={"dataset_version_id": fz.version_id or "", "dataset_sha256": fz.sha256,
                 "input_manifest_sha256": fz.manifest_sha256 or "",
                 "dataset_lineage_id": fz.dataset_lineage_id or ""},
        opened_reason="operator", opened_by_ref="s418a-attack", repository_commit="attack")
    return rec.search_id


def run(a):
    global A, LOG_FD
    A = a
    LOG_FD = os.open(a.log, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o644)
    sys.path[:0] = [a.tree, os.path.join(a.tree, "tests")]
    os.chdir(a.tree)
    import pytest
    tmp = Path(a.tmp)
    (tmp / "optuna_studies").mkdir(parents=True, exist_ok=True)
    os.environ["PRNG_CHECKPOINT_ROOT"] = a.ckpt_root
    os.environ["PRNG_CHECKPOINT_RUN_ID"] = a.run_id
    if not a.no_trace:
        _patch_sqlite()
    import test_step1_b123_published_trial_config as base
    import optuna
    wob, wif, wo, da, rf = base.wob, base.wif, base.wo, base.da, base.rf
    mp = pytest.MonkeyPatch()
    mp.chdir(tmp)
    mp.setattr(wob, "_OPTUNA_STORAGE_BASE", str(tmp))
    mp.setattr(wif, "_repository_state", lambda *x, **k: ("0" * 40, True))
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    _patch_guards()
    sys.addaudithook(_audit_count if a.no_trace else _audit)
    root = base.Root(tmp, mp)
    root.legacy_checkpoint = False
    root.drop_locks_at_end = False
    da.clear_frozen_dataset()
    da.freeze_for_run(root.lottery, run_label="b123", allow_unpublished_alias=True)
    kw = {}
    if a.search:
        import dataclasses
        mp.setattr(da, "_RUN_FREEZE", dataclasses.replace(
            da.get_frozen_dataset(), version_id="s418a-v1", manifest_sha256="0" * 64,
            dataset_lineage_id="s418a-lineage"))
    trials = [(base.B if a.resume_study else base.A, 4, {"first_seed": 500})]
    if a.two_trials:
        trials.append((base.B, 3, {"first_seed": 700}))
    for i in range(1, a.n_trials):
        trials.append(((base.A, base.B, base.C)[i % 3], 2, {"first_seed": 10 + 40 * i}))
    if a.pruned_second:
        trials.append((base.B, None, {}))
    if a.survivors:
        class TR(wo.TestResult):
            def __init__(self, *x, **k):
                super().__init__(*x, **k)
                self.bidirectional_survivors = [{"seed": 4242, "score": 0.5}]
        mp.setattr(wo, "TestResult", TR)
    if a.search:
        kw["step1_search_id"] = _open_search(tmp, len(trials))
    if a.lose_after_binding:
        real_bind = wob.write_row_run_binding

        def bind(*x, **k):
            out = real_bind(*x, **k)
            if a.lose_after_binding - 1 == len(root.ordinals):
                lose("after the row binding of record ordinal %d" % len(root.ordinals))
            return out
        mp.setattr(wob, "write_row_run_binding", bind)
    if a.raise_when_lost or a.lose_in_sieve:
        # --lose-in-sieve N: the loss happens in the N-th trial's sieve (at its flush call);
        # --raise-when-lost: then an accident in the sieve (a route error) raises instead of the
        # flush; on s409a this reaches Optuna's FAIL tell and the S7 `search_raised` record
        real_flush = wif._flush_npz_incremental

        def flush(*x, **k):
            if a.lose_in_sieve and a.lose_in_sieve == len(root.ordinals):
                lose("in the sieve of trial %d" % len(root.ordinals))
            if a.raise_when_lost and STATE["lost"]:
                raise RuntimeError("s418a: the sieve failed after the loss")
            return real_flush(*x, **k)
        mp.setattr(wif, "_flush_npz_incremental", flush)
    _s550a_hooks(a, wif, wo, rf)
    rc_note = "ok"
    t_start = time.perf_counter()
    if a.resume_checkpoint:
        kw["resume_checkpoint"] = a.resume_checkpoint
    if a.checkpoint_only:
        def refuse(*x, **k):
            raise rf.PublicationError("s418a: publication refused (checkpoint only)")
        mp.setattr(rf, "finalize_run", refuse)
    try:
        if a.checkpoint_only:
            try:
                root.run(trials, resume=None, **kw)
            except rf.PublicationError:
                pass
            _log({"kind": "END", "how": "checkpoint-only", "studies": root.studies})
            Path(a.tmp, "s418a_study_name").write_text(root.studies[0])
            return
        cfg = root.run(trials, resume=(True if a.auto_resume else (a.resume_study or None)),
                       **kw)   # [s550a] --auto-resume: resume with no study name
        rc_note = "returned"
    except BaseException as e:   # recorded, then re-raised: the process exits non-zero
        _log({"kind": "END", "how": "raised", "exc": f"{type(e).__name__}: {e}"[:400]})
        raise
    _log({"kind": "END", "how": rc_note, "published": cfg.get("published_generation_id"),
          "run_seconds": time.perf_counter() - t_start, "proc_reads": dict(PROC),
          "trials": len(trials)})
    if a.hold_after:
        time.sleep(a.hold_after)


def _s550a_hooks(a, wif, wo, rf):
    """[s550a; Beta R5 Q3-Q5] the three counterexamples of Beta's round 5, as driver options.

    --rename-eio {after-loss,always}: the rename of `optimal_window_config.tmp` in the trial-end
        callback raises OSError(EIO) once (after-loss: only once the lock is lost; always: at the
        first such rename, the intact-lock control). Combine after-loss with
        --lose-after-where 'trial-end optimal_window_config.json'.
    --lose-at-finalizer-return: the real finalizer runs and returns; the lock is lost; its
        artifact is returned unchanged.
    --lose-after-set-run-folder: the lock is lost right after the run names its folder
        (WOIF set_run_folder).
    --auto-resume: resume_study True with no study name (automatic candidate selection).
    --empty-candidate NAME: an empty `optuna_studies/NAME.db` before the run (an interrupted
        study creation)."""
    import errno as _errno
    if a.rename_eio:
        real_rename = os.rename
        done = {"n": 0}

        def rename(src, dst, *x, **k):
            if (os.fsdecode(src).endswith("optimal_window_config.tmp") and not done["n"]
                    and STATE["armed"] and (a.rename_eio == "always" or STATE["lost"])):
                done["n"] = 1
                _log({"kind": "INJECT", "what": "rename EIO", "src": os.fsdecode(src)})
                raise OSError(_errno.EIO, "s550a: injected I/O error on rename")
            return real_rename(src, dst, *x, **k)
        os.rename = rename
        import pathlib
        if hasattr(pathlib, "_NormalAccessor"):      # Python <= 3.10: Path.rename goes through it
            pathlib._NormalAccessor.rename = staticmethod(rename)
    if a.lose_at_finalizer_return:
        real_fin = rf.finalize_run

        def fin(*x, **k):
            out = real_fin(*x, **k)
            lose("at the finalizer's return")
            return out
        rf.finalize_run = fin
    if a.lose_after_set_run_folder:
        from utils import checkpoint_folder_lock as L
        real_set = L.set_run_folder

        def set_rf(d):
            real_set(d)
            if d:
                lose("right after the run named its folder")
        L.set_run_folder = set_rf
    if a.auto_resume:
        real_rbo = wo.run_bayesian_optimization

        def rbo(*x, **k):
            if k.get("study_name") is True:
                k["study_name"] = ""
            return real_rbo(*x, **k)
        wo.run_bayesian_optimization = rbo
    if a.empty_candidate:
        Path(a.tmp, "optuna_studies", a.empty_candidate + ".db").write_bytes(b"")


def holdx(a):
    sys.path.insert(0, a.tree)
    from utils import checkpoint_folder_lock as L
    try:
        L.take_checkpoint_folder_lock(a.dir, run_id="X-s418a-second", role="s418a-x")
        print("TAKEN", flush=True)
    except L.CheckpointFolderLockError as e:
        print("BUSY " + str(e)[:300], flush=True)
        return
    time.sleep(a.hold)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["run", "holdx"])
    p.add_argument("--tree", default=str(Path(ME).resolve().parents[2]))
    p.add_argument("--dir")
    p.add_argument("--hold", type=float, default=600)
    p.add_argument("--tmp")
    p.add_argument("--ckpt-root")
    p.add_argument("--run-id", default="ck")
    p.add_argument("--log")
    p.add_argument("--loss-report")
    p.add_argument("--lose-at-event", type=int, default=0)
    p.add_argument("--lose-at-guard", type=int, default=0)
    p.add_argument("--lose-at-seconds", type=float, default=0)
    p.add_argument("--two-trials", action="store_true")
    p.add_argument("--pruned-second", action="store_true")
    p.add_argument("--survivors", action="store_true")
    p.add_argument("--search", action="store_true")
    p.add_argument("--lose-after-binding", type=int, default=0)
    p.add_argument("--checkpoint-only", action="store_true")
    p.add_argument("--resume-study", default="")
    p.add_argument("--resume-checkpoint", default="")
    p.add_argument("--lose-after-where", default="")
    p.add_argument("--lose-in-sieve", type=int, default=0)
    p.add_argument("--raise-when-lost", action="store_true")
    p.add_argument("--n-trials", type=int, default=0)
    p.add_argument("--no-trace", action="store_true")
    p.add_argument("--hold-after", type=float, default=0)
    p.add_argument("--rename-eio", choices=["after-loss", "always"], default="")   # [s550a]
    p.add_argument("--lose-at-finalizer-return", action="store_true")             # [s550a]
    p.add_argument("--lose-after-set-run-folder", action="store_true")            # [s550a]
    p.add_argument("--auto-resume", action="store_true")                          # [s550a]
    p.add_argument("--empty-candidate", default="")                               # [s550a]
    a = p.parse_args()
    {"run": run, "holdx": holdx}[a.mode](a)


if __name__ == "__main__":
    main()
