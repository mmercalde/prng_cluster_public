#!/usr/bin/env python3
"""[s552b attack on B166 d4 fix round s550a] A driver around tests/attack_s418a/s418a_writes.py
(the write tracer and loss injector Beta also used in round 5). s550a's own injection hooks
(`_s550a_hooks`) are REPLACED by this file's hooks, written from Beta's review text, so these
cases do not reuse s550a's injection code. Not a test; driven by tests/test_d4_attack_s552b*.py.
CPU only, no network, synthetic data under the caller's tmp folder.

Options (in addition to every s418a_writes option):
  --q3 {path-rename-eio,open-enospc,surv-rename-eio}
        After the loss, the trial-end callback fails: Path.rename of optimal_window_config.tmp
        raises EIO (path-rename-eio), open() of optimal_window_config.tmp for writing raises
        ENOSPC (open-enospc), or Path.rename of bidirectional_survivors.tmp raises EIO
        (surv-rename-eio). Add --q3-always for the intact-lock control (fail with no loss).
  --q4 {finalizer-return,in-snapshot}
        Loss when the real finalizer returns (Beta's case), or inside the read of the study
        snapshot that follows the new settings-pair check (the check-then-write window).
  --q5 {after-set-run-folder,after-first-candidate}
        Loss right after the run names its folder (Beta's case), or right after the FIRST
        candidate's check passed (a second candidate must still be protected).
  --s552b-auto-resume   automatic study resume (resume_study True, no study name).
  --candidates NAME[,NAME...]   empty optuna_studies/NAME.db files, the first one the newest.
"""
import argparse
import errno
import importlib.util
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("s418a_writes",
                                               HERE / "attack_s418a" / "s418a_writes.py")
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)

MINE = None


def _inject(what):
    W._log({"kind": "INJECT", "what": what})


def hooks(a, wif, wo, rf):
    """Replaces s418a_writes._s550a_hooks: none of s550a's injection code runs."""
    m = MINE
    import pathlib
    import builtins
    import window_optimizer_bayesian as wob
    state = {"done": False}

    def due():
        return (not state["done"]) and W.STATE["armed"] and (m.q3_always or W.STATE["lost"])

    if m.q3 in ("path-rename-eio", "surv-rename-eio"):
        suffix = ("optimal_window_config.tmp" if m.q3 == "path-rename-eio"
                  else "bidirectional_survivors.tmp")
        real_prename = pathlib.Path.rename

        def prename(self, target):
            if str(self).endswith(suffix) and due():
                state["done"] = True
                _inject(f"Path.rename EIO {self}")
                raise OSError(errno.EIO, "s552b: injected EIO on Path.rename")
            return real_prename(self, target)
        pathlib.Path.rename = prename
    if m.q3 == "open-enospc":
        real_open = builtins.open

        def wopen(file, mode="r", *x, **k):
            if (str(file).endswith("optimal_window_config.tmp") and "w" in str(mode)
                    and due()):
                state["done"] = True
                _inject(f"open ENOSPC {file}")
                raise OSError(errno.ENOSPC, "s552b: injected ENOSPC on open")
            return real_open(file, mode, *x, **k)
        wob.open = wopen          # the callback's module only
    if m.q4 == "finalizer-return":
        real_fin = rf.finalize_run

        def fin(*x, **k):
            art = real_fin(*x, **k)
            W.lose("s552b: the finalizer returned")
            return art
        rf.finalize_run = fin
    if m.q4 == "in-snapshot":
        real_snap = wob.read_study_snapshot

        def snap(*x, **k):
            if W.STATE["armed"] and not W.STATE["lost"]:
                W.lose("s552b: inside read_study_snapshot")
            return real_snap(*x, **k)
        wob.read_study_snapshot = snap
    if m.q5 == "after-set-run-folder":
        from utils import checkpoint_folder_lock as L
        real_set = L.set_run_folder

        def set_rf(d):
            real_set(d)
            if d:
                W.lose("s552b: right after set_run_folder")
        L.set_run_folder = set_rf
    if m.s552b_auto_resume:
        real_rbo = wo.run_bayesian_optimization

        def rbo(*x, **k):
            if k.get("study_name") is True:
                k["study_name"] = ""
            return real_rbo(*x, **k)
        wo.run_bayesian_optimization = rbo
    if m.candidates:
        names = m.candidates.split(",")
        now = time.time()
        for i, n in enumerate(names):
            p = Path(a.tmp, "optuna_studies", n + ".db")
            p.write_bytes(b"")
            os.utime(p, (now - 100 * i, now - 100 * i))   # the first name is the newest


def main():
    global MINE
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--q3", default="")
    p.add_argument("--q3-always", action="store_true")
    p.add_argument("--q4", default="")
    p.add_argument("--q5", default="")
    p.add_argument("--s552b-auto-resume", action="store_true")
    p.add_argument("--candidates", default="")
    MINE, rest = p.parse_known_args()
    if MINE.s552b_auto_resume:
        rest.append("--auto-resume")     # only selects resume=True in s418a_writes.run
    sys.argv = [W.ME] + rest
    W._s550a_hooks = hooks
    W.main()


if __name__ == "__main__":
    main()
