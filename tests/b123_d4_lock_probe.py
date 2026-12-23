#!/usr/bin/env python3
"""[B123 d4, row B166; s384a, ported by s409a] A real second process for
tests/test_step1_b123_d4_s409a_lock.py and the four flipped tests. Not a test.

Modes:
  hold  --dir D --run-id X [--fork-child-sleep S] [--exec-report F] [--fork-child-check F]
        [--drop-by-close] [--replace-lock-file] [--verify-after F] [--verify-report F] [--hold S]
        take the folder lock with the production helper. Options, in this order:
          --fork-child-sleep  fork a child that sleeps ([s424a] the at-fork hook has closed its
                              copy of the fd);
          --exec-report       fork+exec a python that reports whether the fd is open in it;
          --fork-child-check  fork a child that reports (JSON to F) what it believes it holds,
                              what the self-check says, and what a take says;
          --drop-by-close     open and close a second fd of checkpoint.lock in THIS process
                              (the POSIX hazard of s409a/s414a; [s424a] the OFD lock is NOT lost);
          --replace-lock-file [s424a] rename a new file over checkpoint.lock (a hand action or a
                              deliberate lock-break: the only way left to separate the holder
                              from the folder's lock file);
          --verify-after      [s424a] wait until F exists before the verify report;
          --verify-report     run the self-check and write its outcome (JSON) to F.
        Prints one JSON line, then holds for S seconds and exits with os._exit(0).
  try   --dir D --run-id X [--hold S]
        try to take the lock once; print TAKEN or BUSY <message>; when TAKEN, hold S seconds.
  run   --tmp T --ckpt-root R --run-id X [--modern] [--resume-study S --resume-checkpoint X]
        [--checkpoint-only] [--hold-after S] [--ready F] [--mountinfo F]
        one real Step 1 run (run_bayesian_optimization; the harness of
        tests/test_step1_b123_published_trial_config.py replaces only the coordinator and the
        sieve), with PRNG_CHECKPOINT_ROOT=R and PRNG_CHECKPOINT_RUN_ID=X. --modern: B160's
        checkpoint ids (`X--step1_<hex>`); without it the harness's legacy ids (`X`). An
        exception is not caught: the process exits non-zero as the CLI does. On success prints
        RAN <json>, writes the same JSON to F, and holds S seconds.
        [s414a] --lose-at POINT --lose-report F [--two-trials] [--survivors] [--search]:
        the run loses its folder's lock at POINT ([s424a] the lock file is replaced by rename,
        the only loss an OFD lock still has), a REAL second process (`try --hold 600`) takes the
        folder at once and keeps it, and the sha256 of every file under --tmp and --ckpt-root
        (checkpoint.lock excepted: the second process writes its holder record there) is written
        with the second process's pid to F. The run then goes on; it is expected to end, non-zero,
        at its next guarded write. POINTS (see LOSS_POINTS) name where the loss happens.
        --two-trials: params A then B. --survivors: each trial's result carries one survivor
        (so the trial-end bidirectional_survivors.json write is reached). --search: the run is a
        chunk of a search opened in this run's search ledger (step1_search_id set).
CPU only; no network.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))


def replace_lock_file(d):
    """[s424a] The one way left to separate a holder from its folder's lock: a new file renamed
    over checkpoint.lock (a hand action or a deliberate lock-break). The holder's OFD lock stays on
    the old inode; a second process can take the new file."""
    real = os.path.realpath(d)
    new = os.path.join(real, "checkpoint.lock.s424a-replacement")
    with open(new, "w"):
        pass
    os.rename(new, os.path.join(real, "checkpoint.lock"))


def _verify_outcome(L, d):
    try:
        L.verify_checkpoint_folder_held(str(d))
        return {"held": True}
    except L.CheckpointFolderLockLostError as e:
        return {"held": False, "error": str(e)}


def _hold(a):
    from utils import checkpoint_folder_lock as L
    L.take_checkpoint_folder_lock(a.dir, run_id=a.run_id, role="probe-hold")
    fd = [e[0] for e in L._HELD.values()][0]
    out = {"pid": os.getpid(), "fd": fd}
    if a.fork_child_sleep:
        child = os.fork()
        if child == 0:                       # keeps the inherited fd open, holds nothing
            time.sleep(a.fork_child_sleep)
            os._exit(0)
        out["fork_child"] = child
    if a.exec_report:
        child = os.fork()
        if child == 0:
            code = ("import os,sys,json,time\n"
                    f"fd={fd}\n"
                    "try:\n    os.fstat(fd); has=True\nexcept OSError:\n    has=False\n"
                    f"open({a.exec_report!r},'w').write(json.dumps({{'pid':os.getpid(),'fd_open':has}}))\n"
                    "time.sleep(30)\n")
            os.execv(sys.executable, [sys.executable, "-c", code])
        out["exec_child"] = child
        for _ in range(500):
            if os.path.exists(a.exec_report) and os.path.getsize(a.exec_report):
                break
            time.sleep(0.02)
    if a.fork_child_check:
        child = os.fork()
        if child == 0:
            rep = {"pid": os.getpid(), "held_before": list(L.held_checkpoint_folders())}
            rep["verify"] = _verify_outcome(L, a.dir)
            try:
                L.take_checkpoint_folder_lock(a.dir, run_id="child", role="probe-child")
                rep["take"] = "TAKEN"
            except L.CheckpointFolderBusyError as e:
                rep["take"] = "BUSY " + str(e)
            Path(a.fork_child_check).write_text(json.dumps(rep))
            os._exit(0)
        os.waitpid(child, 0)
        out["fork_check_child"] = child
    if a.drop_by_close:
        os.close(os.open(os.path.join(os.path.realpath(a.dir), L.CHECKPOINT_LOCK_NAME), os.O_RDONLY))
        out["dropped"] = True
    if a.replace_lock_file:
        replace_lock_file(a.dir)
        out["replaced"] = True
    print(json.dumps(out), flush=True)
    if a.verify_after:
        while not os.path.exists(a.verify_after):
            time.sleep(0.05)
    if a.verify_report:
        Path(a.verify_report).write_text(json.dumps(_verify_outcome(L, a.dir)))
    time.sleep(a.hold)
    os._exit(0)


def _try(a):
    from utils import checkpoint_folder_lock as L
    try:
        L.take_checkpoint_folder_lock(a.dir, run_id=a.run_id, role="probe-try")
        print("TAKEN", flush=True)
    except L.CheckpointFolderBusyError as e:
        print("BUSY " + str(e), flush=True)
        return
    time.sleep(a.hold)


#: [s414a] where `--lose-at` loses the lock, and the guarded write each point reaches next
LOSS_POINTS = (
    "after-run-folder",       # right after the run names its folder (before the study exists)
    "before-trial-start",     # in trial 0, after Optuna's ask and suggests, before its start check
    "after-trial-start",      # after trial 0's start check and chunk-open, before its row binding
    "before-sieve",           # after trial 0's row binding and "started" run record: the sieve
    "in-sieve",               # in trial 0's sieve, rows in memory, before its first flush
    "after-flush-1",          # after trial 0's own flush, before its run record and Optuna tell
    "after-tell",             # after Optuna's tell of trial 0, before the trial-end callback
    "after-flush-2",          # after the trial-end forced flush (the trial's last flush)
    "between-trials",         # before Optuna's ask of trial 1 (needs --two-trials)
    "after-trials",           # after study.optimize returns
    "after-finalize",         # after the in-study final write of optimal_window_config.json
    "after-finalizer-input",  # after the finalizer input is read, before the diagnostics
    "after-diagnostics",      # after the diagnostics files, before the credit gate
    "before-publication",     # after the credit gate, just before the publication check
)


def _snapshot(*tops):
    """sha256 of every file under `tops` except checkpoint.lock (never opened here: closing an
    fd of it would drop a lock of this process; the second process rewrites it anyway)."""
    import hashlib
    out = {}
    for top in tops:
        for q in sorted(Path(top).rglob("*")):
            if q.is_file() and q.name != "checkpoint.lock":
                out[str(q)] = hashlib.sha256(q.read_bytes()).hexdigest()
    return out


def _install_loss(a, mp, root, ckpt_root, tmp):
    """[s414a] Arrange the loss at `a.lose_at`. Every hook calls the real code; `lose()` runs
    once."""
    import subprocess
    import optuna
    import test_step1_b123_published_trial_config as base
    from utils import checkpoint_folder_lock as L
    wob, wif, wo = base.wob, base.wif, base.wo
    done = {}

    def lose():
        if done:
            return
        mine = str(Path(ckpt_root).resolve() / ".s172_checkpoint") + "/"
        folder, = [f for f in L.held_checkpoint_folders() if f.startswith(mine)]
        done["folder"] = folder
        replace_lock_file(folder)                    # [s424a] the only loss left (see top)
        x = subprocess.Popen([sys.executable, __file__, "try", "--dir", folder, "--run-id",
                              "X-second-process", "--hold", "600"], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, cwd=str(HERE.parent))
        line = x.stdout.readline().strip()
        rep = {"point": a.lose_at, "x_pid": x.pid, "x_line": line, "folder": folder,
               "ordinals_at_loss": list(root.ordinals),
               "snapshot": _snapshot(tmp, ckpt_root)}
        tmp_rep = Path(f"{a.lose_report}.tmp")
        tmp_rep.write_text(json.dumps(rep))
        os.replace(tmp_rep, a.lose_report)
        print(f"PROBE-LOSS at {a.lose_at}: second process {x.pid} {line}", flush=True)

    def after(fn):
        def w(*x, **k):
            out = fn(*x, **k)
            lose()
            return out
        return w

    def before(fn):
        def w(*x, **k):
            lose()
            return fn(*x, **k)
        return w
    pt = a.lose_at
    if pt not in LOSS_POINTS:
        raise SystemExit(f"probe: unknown --lose-at {pt!r}")
    if pt == "after-run-folder":
        mp.setattr(L, "set_run_folder", after(L.set_run_folder))
    elif pt == "before-trial-start":
        real_r, n = wif.resolve_directional_threshold, []

        def resolve(*x, **k):
            out = real_r(*x, **k)
            n.append(1)
            # forward, then reverse, per trial: the loss comes before the LAST trial's check
            if len(n) == 2 * (2 if a.two_trials else 1):
                lose()
            return out
        mp.setattr(wif, "resolve_directional_threshold", resolve)
    elif pt == "after-trial-start":
        mp.setattr(wif.Step1ChunkState, "before_trial", after(wif.Step1ChunkState.before_trial))
    elif pt == "before-sieve":
        # the first call stores the trial's "started" run record (its row binding inside); the
        # sieve runs right after it returns
        mp.setattr(wif, "_b123_store_run_record", after(wif._b123_store_run_record))
    elif pt in ("in-sieve", "after-flush-1", "after-flush-2"):
        real, n = wif._flush_npz_incremental, []

        def flush(*x, **k):
            n.append(1)
            if pt == "in-sieve" and len(n) == 1:
                lose()
            out = real(*x, **k)
            if (pt, len(n)) in (("after-flush-1", 1), ("after-flush-2", 2)):
                lose()
            return out
        mp.setattr(wif, "_flush_npz_incremental", flush)
    elif pt == "after-tell":
        import optuna.study._optimize as _oo
        mp.setattr(_oo, "_tell_with_warning", after(_oo._tell_with_warning))
    elif pt == "between-trials":
        real_ask, n = optuna.Study.ask, []

        def ask(study, *x, **k):
            n.append(1)
            if len(n) == 2:
                lose()
            return real_ask(study, *x, **k)
        mp.setattr(optuna.Study, "ask", ask)
    elif pt == "after-trials":
        mp.setattr(optuna.Study, "optimize", after(optuna.Study.optimize))
    elif pt == "after-finalize":
        mp.setattr(wob, "finalize_incremental_output", after(wob.finalize_incremental_output))
    elif pt == "after-finalizer-input":
        mp.setattr(wif, "_checkpoint_finalizer_input", after(wif._checkpoint_finalizer_input))
    elif pt == "after-diagnostics":
        import builtins

        def pr(*x, **k):
            builtins.print(*x, **k)
            if x and str(x[0]).startswith("⚠️  reverse_survivors.json"):
                lose()
        mp.setattr(wif, "print", pr, raising=False)
    elif pt == "before-publication":
        def repo_state(*x, **k):
            if root.ordinals:                # the call after the credit gate, not the preflights
                lose()
            return ("0" * 40, True)
        mp.setattr(wif, "_repository_state", repo_state)
    if a.survivors:
        class TR(wo.TestResult):
            def __init__(self, *x, **k):
                super().__init__(*x, **k)
                self.bidirectional_survivors = [{"seed": 4242, "score": 0.5}]
        mp.setattr(wo, "TestResult", TR)
    return done


def _open_search(a, tmp, trials):
    """[s414a] Open a search in this run's ledger (tmp/prng_analysis.db) that this run is the
    first chunk of; returns its id."""
    import agents.watcher_agent as W
    from database_system import DistributedPRNGDatabase
    from miner.dataset_authority import get_frozen_dataset
    fz = get_frozen_dataset()
    final = {"prng_type": "java_lcg", "test_both_modes": False, "window_trials": trials,
             "max_seeds": 1000, "strategy": "bayesian", "n_parallel": 1,
             "enable_pruning": False}
    led = DistributedPRNGDatabase().step1_search_ledger()
    rec, _created = led.open_search(
        configuration=W.step1_presented_configuration(final, None), range_start=0,
        range_end_exclusive=2 ** 32,
        dataset={"dataset_version_id": fz.version_id or "", "dataset_sha256": fz.sha256,
                 "input_manifest_sha256": fz.manifest_sha256 or "",
                 "dataset_lineage_id": fz.dataset_lineage_id or ""},
        opened_reason="operator", opened_by_ref="s414a-probe", repository_commit="probe")
    return rec.search_id


def _run(a):
    import pytest
    tmp = Path(a.tmp)
    (tmp / "optuna_studies").mkdir(parents=True, exist_ok=True)
    os.environ["PRNG_CHECKPOINT_ROOT"] = a.ckpt_root
    os.environ["PRNG_CHECKPOINT_RUN_ID"] = a.run_id
    import test_step1_b123_published_trial_config as base
    import optuna
    wob, wif, da, rf = base.wob, base.wif, base.da, base.rf
    mp = pytest.MonkeyPatch()
    mp.chdir(tmp)
    mp.setattr(wob, "_OPTUNA_STORAGE_BASE", str(tmp))
    mp.setattr(wif, "_repository_state", lambda *x, **k: ("0" * 40, True))
    if a.mountinfo:
        from utils import checkpoint_folder_lock as L
        text = Path(a.mountinfo).read_text()
        mp.setattr(L, "read_mountinfo", lambda: text)
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    root = base.Root(tmp, mp)
    root.legacy_checkpoint = not a.modern
    root.drop_locks_at_end = False          # a real process: it holds its folder until it ends
    da.clear_frozen_dataset()
    da.freeze_for_run(root.lottery, run_label="b123", allow_unpublished_alias=True)
    if a.search:
        # [s414a] a search needs a full dataset identity, which an unpublished alias lacks: the
        # probe gives the frozen dataset one (test seam; the run never reaches its publication)
        import dataclasses
        mp.setattr(da, "_RUN_FREEZE", dataclasses.replace(
            da.get_frozen_dataset(), version_id="s414a-probe-v1",
            manifest_sha256="0" * 64, dataset_lineage_id="s414a-probe-lineage"))
    params = getattr(base, a.params)
    trials = [(params, a.bidi, {"first_seed": a.first_seed})]
    if a.two_trials:
        trials.append((base.B, 3, {"first_seed": a.first_seed + 1000}))
    kw = {}
    if a.lose_at:
        _install_loss(a, mp, root, a.ckpt_root, tmp)
    if a.search:
        kw["step1_search_id"] = _open_search(a, tmp, len(trials))
    if a.resume_checkpoint:
        kw["resume_checkpoint"] = a.resume_checkpoint
    if a.checkpoint_only:
        def refuse(*x, **k):
            raise rf.PublicationError("probe: publication refused (checkpoint only)")
        mp.setattr(rf, "finalize_run", refuse)
        try:
            root.run(trials, resume=a.resume_study or None, **kw)
            raise SystemExit("probe: expected PublicationError")
        except rf.PublicationError:
            cfg = {}
    else:
        cfg = root.run(trials, resume=a.resume_study or None, **kw)
    from utils import checkpoint_folder_lock as L
    ran = json.dumps({"pid": os.getpid(), "studies": root.studies,
                      "held": list(L.held_checkpoint_folders()),
                      "published_generation_id": cfg.get("published_generation_id")})
    print("RAN " + ran, flush=True)
    if a.ready:
        tmp_ready = Path(f"{a.ready}.tmp")
        tmp_ready.write_text(ran)
        os.replace(tmp_ready, a.ready)
    time.sleep(a.hold_after)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["hold", "try", "run"])
    p.add_argument("--dir")
    p.add_argument("--run-id", default="ck")
    p.add_argument("--fork-child-sleep", type=float, default=0)
    p.add_argument("--exec-report")
    p.add_argument("--fork-child-check")
    p.add_argument("--drop-by-close", action="store_true")
    p.add_argument("--replace-lock-file", action="store_true")
    p.add_argument("--verify-after")
    p.add_argument("--verify-report")
    p.add_argument("--hold", type=float, default=0)
    p.add_argument("--tmp")
    p.add_argument("--ckpt-root")
    p.add_argument("--modern", action="store_true")
    p.add_argument("--resume-study", default="")
    p.add_argument("--resume-checkpoint", default="")
    p.add_argument("--checkpoint-only", action="store_true")
    p.add_argument("--hold-after", type=float, default=0)
    p.add_argument("--ready")
    p.add_argument("--mountinfo")
    p.add_argument("--params", default="A")
    p.add_argument("--bidi", type=int, default=4)
    p.add_argument("--first-seed", type=int, default=500)
    p.add_argument("--lose-at", default="")
    p.add_argument("--lose-report")
    p.add_argument("--two-trials", action="store_true")
    p.add_argument("--survivors", action="store_true")
    p.add_argument("--search", action="store_true")
    a = p.parse_args()
    {"hold": _hold, "try": _try, "run": _run}[a.mode](a)


if __name__ == "__main__":
    main()
