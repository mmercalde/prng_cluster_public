"""s411a ATTACK on the d4 build s409a (row B166), at the level of a real Step 1 run (the B123
harness: only the coordinator and the sieve are stubbed) and real second processes.

Wrong behaviour: `xfail(strict=True, raises=AssertionError)`. Plain tests record a measured status
(the P1 worst case, P3, F2's remaining half) and pass; their assertions are the measured facts.
CPU only, no network. Nothing here measures hit rate.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parents[1]
REPO = TESTS.parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(TESTS / "attack_s332a"))
sys.path.insert(0, str(REPO))
import test_step1_b123_published_trial_config as base      # noqa: E402
from test_step1_b123_published_trial_config import root, A, B   # noqa: E402,F401
from utils import checkpoint_folder_lock as L              # noqa: E402

wob, wif, rf = base.wob, base.wif, base.rf
PROBE = str(TESTS / "b123_d4_lock_probe.py")
PY = sys.executable
XF = dict(strict=True, raises=AssertionError)


def _spawn_try(folder, hold=120):
    p = subprocess.Popen([PY, PROBE, "try", "--dir", str(folder), "--run-id", "X",
                          "--hold", str(hold)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, cwd=str(REPO))
    return p, p.stdout.readline().strip()


def _kill(p):
    if p is not None and p.poll() is None:
        p.kill()
    if p is not None:
        p.wait(10)


def _my_folder(root):
    mine = str((root.tmp / "ckpt" / ".s172_checkpoint").resolve())
    folder, = [f for f in L.held_checkpoint_folders() if f.startswith(mine + "/")]
    return folder


def _files(folder):
    """Names and sizes under `folder`, by stat only (never opens checkpoint.lock)."""
    return {str(p.relative_to(folder)): p.stat().st_size
            for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def _tree_state(top):
    """(size, mtime_ns) of every file under `top` except lock files (stat only, never opened)."""
    return {str(p.relative_to(top)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(Path(top).rglob("*"))
            if p.is_file() and p.name != L.CHECKPOINT_LOCK_NAME}


def _study_trials(root):
    import optuna
    out = {}
    for db in sorted((root.tmp / "optuna_studies").glob("*.db")):
        for s in optuna.get_all_study_summaries(f"sqlite:///{db}"):
            st = optuna.load_study(study_name=s.study_name, storage=f"sqlite:///{db}")
            out[s.study_name] = [(t.number, t.state.name, t.value) for t in st.trials]
    return out


# =============================== item 2 / P1: what a run writes after a loss, with a real holder
def _hashes(*tops):
    import hashlib
    return {str(q): hashlib.sha256(q.read_bytes()).hexdigest()
            for top in tops for q in sorted(Path(top).rglob("*"))
            if q.is_file() and q.name != L.CHECKPOINT_LOCK_NAME}


def test_p1_measured_writes_between_a_mid_trial_loss_and_the_next_trial_start(tmp_path):
    """MEASUREMENT, RE-PINNED by s414a (owner 2026-12-19 08:49, P1 option B). s411a pinned, on
    s409a: after a loss during trial 1's sieve the run wrote the study (trial 0 COMPLETE, then
    trial 1 FAIL), optimal_window_config.json and prng_analysis.db before trial 2's start check
    stopped it. On s414a the same loss (a real Step 1 run, now in its own process because a lost
    lock ends the process; a real second process X takes the folder at once and holds it):
      - trial 1's flush runs the self-check and the PROCESS ENDS there, non-zero, with
        `[B123-D4-LOCK] checkpoint flush: REFUSED B148_CAUSE=checkpoint_folder_lock_lost`;
      - NOTHING changes after the loss: every file under the run's working folder (the study,
        prng_analysis.db, optimal_window_config.json, ...) and the checkpoint folder (its lock
        file excepted, which X rewrote) is byte-identical to the moment of the loss;
      - Optuna never told the trial: the study holds trial 0 RUNNING (as after a crash) and
        trial 1 WAITING (enqueued by the harness, never asked);
      - nothing is published, and X held the folder throughout."""
    import optuna
    t, ck, rep = tmp_path / "t", tmp_path / "ckpt", tmp_path / "loss.json"
    r = subprocess.run([PY, PROBE, "run", "--modern", "--tmp", str(t), "--ckpt-root", str(ck),
                        "--run-id", "ck", "--two-trials", "--lose-at", "in-sieve",
                        "--lose-report", str(rep)],
                       capture_output=True, text=True, timeout=300, cwd=str(REPO))
    assert rep.exists(), (r.returncode, r.stderr[-3000:])
    report = json.loads(rep.read_text())
    try:
        assert report["x_line"] == "TAKEN"
        assert r.returncode == L.LOCK_LOST_EXIT_CODE and "RAN " not in r.stdout, r.returncode
        assert (f"[B123-D4-LOCK] checkpoint flush: REFUSED B148_CAUSE="
                f"{L.B148_CAUSE_CHECKPOINT_FOLDER_LOCK_LOST}:") in r.stderr
        # [s424a] the loss is now a replaced lock file (the only one an OFD lock has): check ii
        assert "replaced by another file" in r.stderr and "(check ii)" in r.stderr
        assert report["ordinals_at_loss"] == [1]                       # trial 2 never ran
        after = _hashes(t, ck)
        changed = sorted(k for k in set(after) | set(report["snapshot"])
                         if after.get(k) != report["snapshot"].get(k))
        print("S411A_CHANGED_AFTER_LOSS", json.dumps(changed))
        assert changed == [], changed                                  # s409a: three files
        assert not (t / rf.ACCUMULATOR_DIRNAME / rf.CURRENT_POINTER_NAME).exists()
        assert _alive_pid(report["x_pid"])                             # X held it throughout
        states = []
        for db in sorted((t / "optuna_studies").glob("*.db")):
            for sm in optuna.get_all_study_summaries(f"sqlite:///{db}"):
                st = optuna.load_study(study_name=sm.study_name, storage=f"sqlite:///{db}")
                states += [(tr.number, tr.state.name) for tr in st.trials]
        # trial 0 never told; trial 1 still as the harness enqueued it (never asked)
        assert states == [(0, "RUNNING"), (1, "WAITING")], states
    finally:
        try:
            os.kill(report["x_pid"], signal.SIGKILL)
        except ProcessLookupError:
            pass


def _alive_pid(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"


# ================================== fork: the flush's self-check is skipped in a forked child
# [s414a] gap 3 fixed (the flush checks every folder taken under the lock, so a forked child
# fails check i and ENDS, having written nothing): the mark is off. The child can no longer
# report after its flush, so the parent records `before` (before the fork), the child's held
# folders (through a pipe, before the flush) and `after` (once the child has ended).
def test_g3_a_forked_child_flushes_into_the_parents_held_folder_without_any_check(root):
    """The flush checks the lock only `if _flush_folder_taken_by_this_process(_ckpt_dir)`
    (WOIF:856, :944-950): an entry of THIS pid in `_HELD`. A child forked by a holding run after
    its flush context was installed inherits the context, finds no entry of its own pid, so the
    self-check is SKIPPED (check i fails open at the flush tier), and it writes the checkpoint
    members into the folder its parent holds. READY: "A context installed without the lock (the
    D6.2 unit harness) is not checked in the flush"; the forked child is the other case that
    gate lets through. No production code forks after `_install_flush_run_context` and then
    flushes (searched: WOIF, window_optimizer_bayesian.py), so this needs a fork: fault/fork-only.
    Wanted: a process that does not hold the folder writes nothing there."""
    root.legacy_checkpoint = False
    real = wif._flush_npz_incremental
    rep = root.tmp / "child.json"

    def fork_then_flush(*a, **k):
        if not rep.exists():
            folder = _my_folder(root)
            before = _files(folder)
            r_fd, w_fd = os.pipe()
            pid = os.fork()
            if pid == 0:
                try:
                    os.close(r_fd)
                    os.write(w_fd, json.dumps(list(L.held_checkpoint_folders())).encode())
                    os.close(w_fd)
                    real(*a, **k)
                finally:
                    os._exit(0)
            os.close(w_fd)
            held = json.loads(os.read(r_fd, 65536).decode())
            os.close(r_fd)
            os.waitpid(pid, 0)
            rep.write_text(json.dumps({"before": before, "after": _files(folder),
                                       "held": held}))
        return real(*a, **k)
    with root.mp.context() as m:
        m.setattr(wif, "_flush_npz_incremental", fork_then_flush)
        try:
            root.run([(A, 4)])
        except Exception:
            pass
    r = json.loads(rep.read_text())
    assert r["held"] == []                                      # the child holds nothing
    new = sorted(set(r["after"]) - set(r["before"]))
    assert new == [], new                                       # measured: the member pair


# ======================================= F2: the half d4 cannot close is no longer pinned
def test_f2_status_the_non_live_half_of_the_limit_still_behaves_as_before(root):
    """STATUS PIN (measured on this tree). The s372a probe that d4 flipped pinned the F2 limit
    for every case where the clashing record is not visible to the writer's lookup. d4 closes
    it only while the clashing run is ALIVE. With the old probe's set-up (A's record hidden from
    the lookup, A no longer running; B on a hand copy, O5), the old behaviour is unchanged on
    this tree: the binding's retry identity (B's) is sealed. After the flip no test in the tree
    pins this remaining half; READY proposes "closed for live processes" as the F2 note."""
    import test_step1_b123_s370a_round as r370
    atk = r370.atk

    def hide_a(root, m, ctx):
        real = wob._B123Studies._load

        def load(self):
            real(self)
            self.studies = [(n, s, a, [t for t in ts if ((t.user_attrs or {}).get(
                wob.STEP1_RUN_RECORD_ATTR) or {}).get("run_identity") != ctx["a_id"]])
                for n, s, a, ts in self.studies]
        m.setattr(wob._B123Studies, "_load", load)
    ctx, c = r370._scenario(root, before_c=hide_a)
    e, r = r370._row2(root, c)
    assert r["retry_checkpoint_run_id"] == "ck", r
    assert r["retry_run_identity"] == ctx["b_id"], r
    (atk._studies(root) / "stray.db").unlink()
    mid = atk._by_row(wob.describe_published_generation()["published_trials"], 2)
    assert mid["settings_source"] == "unavailable", atk._show(mid)


# ================================================== P3: legacy id, measured (READY only read it)
def test_p3_measured_selection_of_a_folder_that_holds_only_the_lock(root):
    """MEASUREMENT. A real process takes the lock of a folder and is SIGKILLed before any write
    (a fresh run killed at its start; d4 now makes the folder at lock time). Then:
      - legacy exact id 'lg' (folder `.s172_checkpoint/lg`): `_select_checkpoint_run_id('lg')`
        returns 'lg' (before d4 no folder existed and it returned '': the run went fresh);
        recovery of that folder reports missing members, so a resume now refuses;
      - B160 id under label 'ck' (`ck--step1_<hex>`): the label selection ignores it ('' when
        no other unfinished checkpoint exists), as before d4.
    Production fresh runs always carry a B160 id (WOIF:3272), so the legacy case needs a
    legacy-named folder: pre-B160 data or the test harness."""
    from utils import checkpoint_d6_2 as ck
    d = root.tmp / "ckpt" / ".s172_checkpoint"
    for name in ("lg", "ck--step1_" + "0" * 32):
        h = subprocess.Popen([PY, PROBE, "hold", "--dir", str(d / name), "--run-id", name,
                              "--hold", "60"], stdout=subprocess.PIPE, text=True, cwd=str(REPO))
        assert json.loads(h.stdout.readline())["pid"] == h.pid
        h.send_signal(signal.SIGKILL)
        h.wait(10)
        assert os.listdir(d / name) == [L.CHECKPOINT_LOCK_NAME]
    assert wif._select_checkpoint_run_id("lg") == "lg"
    with pytest.raises(ck.CheckpointRecoveryError, match=r"row7_b_missing_or_invalid"):
        ck.recover_checkpoint(d / "lg", run_id="lg", run_context_digest="0" * 64)
    assert wif._select_checkpoint_run_id("ck") == ""


# ============================== finding 5: a writer killed between write and rename (NIT)
@pytest.mark.xfail(**XF)
def test_f5_a_writer_killed_before_its_rename_leaves_a_temp_that_nothing_removes(tmp_path):
    """Gemini finding 5, crash case. A real writer is SIGKILLed after its temp file is written
    and fsynced, before os.replace. The next writer of the same row number succeeds and the row's
    JSON is whole (HELD). But the killed writer's `.<row>.json.<pid>.<hex>.tmp` stays in
    step1_b123_row_runs/ for good: nothing removes it (the crashed-temp purge,
    WOIF:700-730, matches only `*.flush-<pid>.tmp` in the checkpoint folder itself). Before d4 the
    shared `<row>.tmp` was overwritten by the next writer. No reader lists it (`*.json` glob, and a
    dot name). NIT: debris that grows by one file per crash."""
    folder = tmp_path / "ck"
    code = ("import os,sys,time\n"
            f"sys.path.insert(0,{str(REPO)!r})\n"
            "import window_optimizer_bayesian as wob\n"
            "def stop(*a,**k):\n    print('BEFORE_RENAME',flush=True); time.sleep(60)\n"
            "wob._storage_os.replace=stop\n"
            "b=wob.step1_row_run_binding(checkpoint_run_id='ck',record_trial_number=2,"
            "run_identity='a'*32,study_name='s')\n"
            f"wob.write_row_run_binding({str(folder)!r},b)\n")
    w = subprocess.Popen([PY, "-c", code], stdout=subprocess.PIPE, text=True, cwd=str(REPO))
    try:
        assert w.stdout.readline().strip() == "BEFORE_RENAME"
        w.send_signal(signal.SIGKILL)
        w.wait(10)
    finally:
        _kill(w)
    runs = folder / wob.STEP1_ROW_RUNS_DIRNAME
    assert [p.name for p in runs.iterdir()][0].startswith(".2.json.")
    wob.write_row_run_binding(str(folder), wob.step1_row_run_binding(
        checkpoint_run_id="ck", record_trial_number=2, run_identity="b" * 32, study_name="s"))
    assert set(wob.read_row_run_bindings(str(folder), "ck")) == {2}      # HELD: whole JSON
    left = sorted(p.name for p in runs.iterdir() if p.name.endswith(".tmp"))
    assert left == [], left                                              # measured: one temp


# ================================ P2: a refused cross-study resume, then the legitimate resume
def test_p2_refused_cross_study_resume_leaves_only_the_holder_record_and_does_not_harm_the_next(
        root):
    """HELD (measured). B160's cross-study wall refuses AFTER the resume lock point. Measured: the
    refused run changed exactly one file in the folder, checkpoint.lock (its holder record: pid,
    run id; same inode), and no member, binding, provenance or study (B160's snapshot, as the
    package's harness compares it). Its process (here: its `run`) ended, so the lock is free; the
    legitimate same-study resume then takes the folder, recovers it and publishes, naming one
    checkpoint id."""
    sys.path.insert(0, str(TESTS / "attack_s393a"))
    import test_attack_s393a_merge as s393
    from test_step1_b123_published_trial_config import C
    x1 = s393._crash(root, [(A, 8)], "crashed")
    study0 = root.studies[0]
    s393._crash(root, [(B, 5)], "other")
    folder = root.tmp / "ckpt" / ".s172_checkpoint" / x1
    lock = folder / L.CHECKPOINT_LOCK_NAME
    ino, rec_before = lock.stat().st_ino, lock.read_text()     # nobody holds it: safe to read
    base._assert_cross_study_refusal(root, [(C, 0)], resume=root.studies[-1],
                                     resume_checkpoint=x1)
    assert lock.stat().st_ino == ino and lock.read_text() != rec_before   # the one change
    assert json.loads(lock.read_text())["role"] == "resume"
    c = root.run([(C, 0)], resume=study0, resume_checkpoint=x1)
    assert c["status"] == "complete" and c.get("published_generation_id")
    assert s393._ckpt_ids(root) >= {x1}


# ========================= item 1: what a refused second process writes ANYWHERE before refusal
def test_item1_refused_resume_writes_nothing_anywhere_in_its_working_tree(root):
    """Owner answer 1 / item 8 ("refused ... writes nothing"). The package's tests compare the
    checkpoint folder and optuna_studies/ only. Here a real holder A holds 'ck'; a real second
    process B (a full Step 1 resume of 'ck', the CLI's path) is refused. Every file under the
    run's working folder (cwd, ckpt root, studies, prng_analysis.db, optimal_window_config.json)
    is compared by stat before and after B, lock files excepted."""
    base._checkpoint_only(root, [(B, 3)], run_id="ck")
    s0 = root.studies[-1]
    ck = root.tmp / "ckpt" / ".s172_checkpoint" / "ck"
    a = subprocess.Popen([PY, PROBE, "hold", "--dir", str(ck), "--run-id", "ck", "--hold", "120"],
                         stdout=subprocess.PIPE, text=True, cwd=str(REPO))
    try:
        assert json.loads(a.stdout.readline())["pid"] == a.pid
        before = _tree_state(root.tmp)
        time.sleep(0.05)
        r = subprocess.run([PY, PROBE, "run", "--tmp", str(root.tmp), "--ckpt-root",
                            str(root.tmp / "ckpt"), "--run-id", "ck", "--resume-study", s0,
                            "--resume-checkpoint", "ck", "--params", "A"],
                           capture_output=True, text=True, timeout=300, cwd=str(REPO))
        assert r.returncode != 0 and "checkpoint_folder_busy" in r.stderr, r.stderr[-2000:]
        after = _tree_state(root.tmp)
        changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        # lottery.json is rewritten by the probe's own harness (Root.__init__, the dataset of
        # tests/test_step1_b123_published_trial_config.py), not by Step 1
        assert [c for c in changed if c != "lottery.json"] == [], changed     # HELD
    finally:
        _kill(a)
