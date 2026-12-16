#!/usr/bin/env python3
"""
tests/test_item4c_history_binding.py -- item 4c (2026-11-29): under step2_apply on, bind every
Step 3 job, row, aggregate and Step 5 fit to the train and holdout history bytes named on the
Step 3 CLI. Beta X-ITEM4-STEP2 R2 Q4 ("verify the histories consumed by Step 3 on each scoring
host, including any localhost retry ... require the current successful Step 3 result and its
recorded SHA to match the scored file handed to Step 5"),
docs/exchange/from_beta/X-ITEM4-STEP2_R2_BETA_REVIEW.md:49.

Run from the worktree root, torch venv, CPU only, inside a private /dev/shm if you can:
    CUDA_VISIBLE_DEVICES="" python3 -B -u tests/test_item4c_history_binding.py [--keep]
Options: --out DIR (default logs/test_item4c_history_binding/run; removed and recreated; must
be under <worktree>/logs/), --baseline-rev REV (default 12751d0, main with item 4b; source = e29271d),
--only-gates (no mutants, no base runs).

WHAT IS UNDER TEST (on only; off must equal e29271d):
  H1 generator  every on job carries --train-history-sha256 / --holdout-history-sha256 = the
                sha256 of the CLI-named files; refuses a missing holdout and two different
                files with one basename.
  H2 worker     hashes the bytes it parses; a mismatch or a missing value -> refused, no rows.
                Rows carry metadata.step2_history = both hashes.
  H3 shell      Phase 2 (on) copies the CLI-named files to the ramdisk the jobs read ([item 4c
                fix 3] the on-only dir; [fix 4] the .ready sentinel is left alone); a stale
                default-named file kept by the preload (by name and sentinel) is not read; a
                localhost copy failure or hash mismatch stops the run (rc 3, no dispatch); a remote history copy failure drops that node; a real on run
                removes the last binding record first.
  H4 aggregate  checks the TRAIN_HISTORY bytes it reads and every row's history hashes; the
                sidecar records both next to aggregate_sha256.
  H5 Step 5     one train and one holdout hash across rows, equal to the current Step 3
                record's; the scored file's sha256 = its aggregate_sha256; records all three.

  FIX 1 (s12o, attack s12n B1/B2, gaps G-1/G-2):
  B1 shell      a real on run removes the last binding record at the very top, before the
                preload and the PYTHON_LOCAL check, so a stop there leaves no record (G1.preload_*,
                G1.python_local_*); off and on --dry-run keep it (K.*).
  B2 Step 5     --compare-models passes --step3-binding to every child; under on a refused or
                failed child makes the parent exit 1 (G2.compare_*); off exit unchanged
                (G0.compare_off_*). --prefix-src DIR: the fix-1 gates must be red on DIR's files.

  FIX 2 (s12s, Beta X-ITEM4C R1 Q2/Q4, findings 2 and 3):
  F2 shell      Phase 5 writes the record as .pending; it is published (temp file + rename, with
                step3_result) only after Phase 6 passes; a refused Phase 6 leaves no record and
                Step 5 on refuses (G2.phase6_refusal_publishes_no_record, a constructed
                malformed row -- features emptied, no 'error' key, which the s83b merge would
                refuse at Phase 5 -- first in the aggregate); Step 5 refuses a record without
                step3_result
                (G2.step5_refuses_unvalidated_record); a failed rename leaves none (G2.publish_*).
  F3 shell      .ready goes before either history file is touched, on localhost and on each
                remote; a remote whose .ready cannot go is left out before any copy. A failed
                on copy (local part-done, remote part-done) followed by an off preload gives the
                default bytes at the default job paths (G1.partial_local_*, G1.remote_*).
                --fix1-src DIR: the fix-2 gates must be red on DIR's files (F. rows).

  FIX 3 (s12u, attack s12t B-1):
  F3b shell+gen under on the CLI histories go only to an on-only dir of the ramdisk,
                <ramdisk>/step2_on_history/<train sha256>_<holdout sha256>/<basename>, on localhost
                and each remote; the on jobs name it (bind_history); the shell refuses jobs that
                name another dir (on_history_layout). A good on run, then an off run the preload
                does not reload (85% /dev/shm, local or remote; WATCHER-managed partial remote
                copy): the off job paths give the default bytes and the off aggregate equals the
                same sequence at --baseline-rev (G0.b1_*). The on jobs read exactly the CLI bytes
                from the on-only dir on both hosts (G2.on_jobs_read_on_only_dir).
                --fix2-src DIR: the fix-3 gates must be red on DIR's files (F2. rows).

  FIX 4 (s12w, Beta X-ITEM4C R3 Q3 / finding 2):
  F4 shell      an on run never touches the default cache or its .ready sentinel (the fix-2
                removal, kept in fix 3, is gone on localhost and on each remote). A good on run,
                then the default history sources are rewritten (as Step 1 does,
                window_optimizer.py:1272-1278), then an off run (remote headroom skip; WATCHER-
                managed with a failed remote holdout copy; no skip): the bytes at the off job
                paths on every node, the off rc and the off aggregate equal the same sequence at
                --baseline-rev, and both nodes hold the same generation (G0.refresh_*; [s43r] the
                two skip cases are RD.refresh_* now: the stale node is left out). The
                .ready sentinel is unchanged after an on run (G1.stale_default_ramdisk_not_read,
                G1.partial_local_copy_then_off_gets_defaults,
                G1.remote_history_fail_then_off_gets_defaults). Retired with the removal:
                G1.sentinel_not_removable_stops, G1.remote_invalidation_fail_skips_node and
                their mutants. --fix3-src DIR: the fix-4 gates must be red on DIR's files (F3. rows).

  [s43r] ramdisk (2026-12-02, map MAP_B17_AND_RAMDISK_20261202.md B1-B3, Beta X-ITEM4C R1 finding 3):
  RD            the preload's "already loaded" is .ready + sha256 equal to the sources on every node
                (not the name); after copying it verifies again; an off run dispatches only to the
                verified nodes (WARNING names the others); no verified node or an unverified
                localhost stops (ERROR); a remote whose .ready cannot go gets no copy and no jobs; N1:
                the node list reaches a child shell (RD.*). A correct cache gives the start state's
                stdout, coordinator argv and aggregate (G0.rd_*). S. rows: each RD gate red with the
                start state's preload + Step 3 shell (git show RD_START_REV, pinned to d6b4235).
                --rd-only runs just these.
                stale_ramdisk now also writes the same other bytes into the run dir's default files,
                so the cache it builds is one the fixed preload keeps (the on gates' premise).

REAL CODE, SYNTHETIC DATA. Helpers (fixtures, trees, worker runner, aggregate heredoc, Step 5
CLI) come from tests/test_item4b_input_binding.py (imported, not copied). Shell gates run the
real run_step3_full_scoring.sh with the REAL ramdisk_preload.sh, its RAMDISK_BASE pointed at a
private <run>/_ramdisk/prng, stub ssh/scp, and a coordinator stub that runs the real worker
with the ramdisk path mapped to that private dir and retries failures on localhost once (as
scripts_coordinator.py:739-741,1068-1111). Never writes /dev/shm.

FAILS ON THE CURRENT CODE. Each non-G0 gate is also run with the five changed files at
--baseline-rev ("B." rows); each must be red there. MUTANTS ("M." rows) are one text change
each in a scratch copy; the old text must be found exactly once (else PENDING = FAIL).
Writes only under --out (logs/, git-ignored). No .py under data/.
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TFM_RIG_PROFILE"] = "config"   # [s42a] opt-out: config addresses (75dc413), so the base-identity gates compare like with like
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("t4b", REPO / "tests" / "test_item4b_input_binding.py")
t4b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t4b)

BASELINE_REV = "12751d0"        # main with item 4b (e29271d) + docs-only commits
CHANGED = ["generate_step3_scoring_jobs.py", "full_scoring_worker.py", "run_step3_full_scoring.sh",
           "utils/step2_config.py", "meta_prediction_optimizer_anti_overfit.py"]
TRAIN_ARG, HOLD_ARG = "--train-history-sha256", "--holdout-history-sha256"
HIST_KEY = "step2_history"
SIDECAR = t4b.SIDECAR
SHM = "/dev/shm/prng/step3/"
PRELOAD_BASE_LINE = 'RAMDISK_BASE="/dev/shm/prng"'          # ramdisk_preload.sh:20
RESULTS, MUTANTS, BASES = [], [], []
sha_b, sha_f, env0 = t4b.sha_b, t4b.sha_f, t4b.env0


def gate(name, ok, detail=""):
    RESULTS.append({"gate": name, "ok": bool(ok), "detail": str(detail)[:700]})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {str(detail)[:320]}", flush=True)
    return ok


class Ctx:
    pass


# ---------------------------------------------------------------- fixtures and trees
def make_alt(C):
    """Other train and holdout bytes (same length, other values)."""
    tr = json.loads((C.fx / "train_history.json").read_text())
    ho = json.loads((C.fx / "holdout_history.json").read_text())
    C.alt_train = json.dumps([(v + 7) % 1000 for v in tr]).encode()
    C.alt_hold = json.dumps([(v + 11) % 1000 for v in ho]).encode()
    C.def_train = (C.fx / "train_history.json").read_bytes()
    C.def_hold = (C.fx / "holdout_history.json").read_bytes()


def tree(C, name, ov=None, remote_node=False, real_preload=False, coord=None):
    ov = dict(ov or {})
    if coord is not None:
        ov["scripts_coordinator.py"] = coord
    dst = C.T / name
    if real_preload:
        text = ov.get("ramdisk_preload.sh") or (REPO / "ramdisk_preload.sh").read_text()   # [s43r] mutants
        if text.count(PRELOAD_BASE_LINE) != 1:
            raise SystemExit("ramdisk_preload.sh: RAMDISK_BASE line not found once")
        ov["ramdisk_preload.sh"] = text.replace(PRELOAD_BASE_LINE, f'RAMDISK_BASE="{dst}/_ramdisk/prng"')
    r = t4b.build_tree(REPO, dst, ov)
    t4b.place(r, C, "B", remote_node=remote_node)
    return r


def ramdisk(r):
    return r / "_ramdisk" / "prng" / "step3"


ON_DIR = "step2_on_history"          # [item 4c fix 3] utils/step2_config.ON_HISTORY_DIR


def on_dir(cache, train_b, hold_b):
    """[item 4c fix 3] the on-only history dir for one train + holdout pair inside a cache dir
    (utils/step2_config.on_history_subdir)."""
    return cache / ON_DIR / f"{sha_b(train_b)}_{sha_b(hold_b)}"


def run_gen(r, train="train_history.json", hold="holdout_history.json", mode="on", tag="gen"):
    argv = t4b.tree_python(r, "generate_step3_scoring_jobs.py") + [
        "--survivors", "bidirectional_survivors_binary.npz", "--train-history", train,
        "--holdout-history", hold, "--chunk-size", str(t4b.CHUNK),
        "--remote-base-path", str(t4b.remote_of(r)), "--output-file", "scoring_jobs.json",
        "--config", "optimal_scorer_config.json"]
    if mode == "on":
        argv += ["--step2-apply", "on"]
    p = subprocess.run(argv, cwd=r, capture_output=True, text=True, env=env0())
    (r / f"{tag}.txt").write_text(f"argv {argv}\nrc {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p


def score(r, tag):
    """Stage the chunks, run every job with the real worker. Returns (runs, results bytes)."""
    t4b.stage(r)
    runs = t4b.run_jobs(r, tag)
    return runs, {x[2].name: x[2].read_bytes() for x in runs if x[2].is_file()}


def drop_pair(argv, flag):
    a = list(argv)
    i = a.index(flag)
    return a[:i] + a[i + 2:]


def run_step5(r, d, survivors, extra=(), mode="on"):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    lot = d / "lottery.json"
    lot.write_text(json.dumps(list(range(300))))
    (d / "holdout_history.json").write_text(json.dumps(list(range(60))))  # [R1-6] holdout file Step 5 reads (cwd d)
    argv = t4b.tree_python(r, "meta_prediction_optimizer_anti_overfit.py") + [
        "--survivors", str(survivors), "--lottery-data", str(lot), "--model-type", "lightgbm",
        "--trials", "1", "--k-folds", "2", "--holdout-draws", "60",
        "--output-dir", str(d / "models"), "--study-name", "item4c_s5",
        "--storage", f"sqlite:///{d / 'optuna.db'}"]
    if mode == "on":
        argv += ["--step2-apply", "on", "--step2-config", str(r / "optimal_scorer_config.json")]
    argv += list(extra)
    p = subprocess.run(argv, cwd=d, capture_output=True, text=True, timeout=1200,
                       env=env0(S88_FORCE_LGBM_CPU="1", PYTHONPATH=str(r)))
    (d / "cli.txt").write_text(f"argv {argv}\nrc {p.returncode}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}")
    side = d / "models" / "best_model.meta.json"
    return p, (json.loads(side.read_text()) if side.is_file() else None)


def refused(p, d, keyword):
    low = (p.stdout + p.stderr).lower()
    wrote = (d / "models").exists() or (d / "optuna.db").exists()
    ok = p.returncode != 0 and "refused" in low and keyword in low and not wrote
    return ok, (f"rc {p.returncode}; {keyword!r} {'found' if keyword in low else 'ABSENT'}; wrote "
                f"{'models/optuna' if wrote else 'nothing'}; "
                f"{[l[:240] for l in (p.stdout + p.stderr).splitlines() if 'refused' in l.lower()][-1:]}")


def refused_stale(p, d, result):
    """[lead 2026-12-13, owner 08:35; package_s321a] Step 3 now removes survivors_with_scores.json
    on every non-zero exit (EXIT trap, run_step3_full_scoring.sh, s295a), so Step 5 on stops on the
    missing result before it reaches the binding record. Either refusal passes: the "binding record"
    one, or a refusal that names the missing result file, which must really be gone. Step 5 must
    still exit non-zero and write nothing. The record-removal check stays in each gate."""
    ok, det = refused(p, d, "binding record")
    if ok:
        return ok, det
    low = (p.stdout + p.stderr).lower()
    wrote = (d / "models").exists() or (d / "optuna.db").exists()
    gone = not result.exists()
    named = "no such file" in low and result.name.lower() in low
    ok = p.returncode != 0 and "refused" in low and named and gone and not wrote
    return ok, (f"rc {p.returncode}; 'binding record' ABSENT; result file removed by Step 3 {gone}; "
                f"refused on the missing result {named}; wrote {'models/optuna' if wrote else 'nothing'}; "
                f"{[l[:240] for l in (p.stdout + p.stderr).splitlines() if 'refused' in l.lower()][-1:]}")

def wrefused(res, outf, kw="history refused"):
    t = res.get("text", "").lower()
    return res.get("rc") not in (0, None) and not outf.exists() and kw in t


# coordinator stub: t4b's run stub with the ramdisk path mapped to the private stand-in
# [item 4c fix 3] t4b's run stub folds the on-only history dir onto its flat run tree (one line
# marked T4B_FLAT_ON); here job paths map onto the private ramdisk stand-in as they are, so the
# on jobs read <stand-in>/step2_on_history/<key>/ and the off jobs the default names.
_FLAT = [l for l in t4b.COORD_RUN_STUB.splitlines(keepends=True) if "T4B_FLAT_ON" in l]
assert len(_FLAT) == 1, "t4b run stub: T4B_FLAT_ON line not found once"
COORD_RUN_NOFLAT = t4b.COORD_RUN_STUB.replace(_FLAT[0], "")
COORD = COORD_RUN_NOFLAT.replace("x.replace(shm, str(run) + '/')",
                                 "x.replace(shm, str(run) + '/_ramdisk/prng/step3/')")
assert COORD != COORD_RUN_NOFLAT, "coordinator stub mapping not found"
# [item 4c, s12m] retry: a remote node reads its own ramdisk (STUB_ROOT/<host>/_ramdisk/), so a
# stale history there is seen only by that node's worker; localhost reads the run's stand-in.
COORD_RETRY = COORD_RUN_NOFLAT.replace(
    "x.replace(shm, str(run) + '/')",
    "x.replace(shm, (str(run) + '/_ramdisk/prng/step3/') if host == 'localhost' "
    "else (str(root(host)) + '/_ramdisk/'))")
assert COORD_RETRY != COORD_RUN_NOFLAT, "coordinator retry mapping not found"
# scp: chunk copies land in STUB_ROOT/<host>/scoring_chunks; a copy into a remote ramdisk
# 'succeeds' without copying (the node keeps what it had); pulls from a node find nothing
SCP_RETRY_STUB = "\n".join([
    "#!/bin/bash",
    'echo "scp $*" >> "$STUB_LOG"',
    'args=("$@"); n=${#args[@]}; dest="${args[$((n-1))]}"',
    'if [[ "$dest" == *:* ]]; then',
    '  host="${dest%%:*}"; host="${host#*@}"',
    '  case "$dest" in *_ramdisk*) exit 0;; esac',
    '  mkdir -p "$STUB_ROOT/$host/scoring_chunks"',
    '  for s in "${args[@]:0:$((n-1))}"; do [[ "$s" == -* ]] && continue; cp "$s" "$STUB_ROOT/$host/scoring_chunks/"; done',
    "  exit 0",
    "fi",
    "exit 1",
    ""])
SSH_STUB = "#!/bin/bash\necho \"ssh $*\" >> \"$STUB_LOG\"\nexit 0\n"
SCP_STUB = ("#!/bin/bash\necho \"scp $*\" >> \"$STUB_LOG\"\n"
            "case \"$*\" in *history*) echo 'stub: history copy failed' >&2; exit 1;; esac\nexit 0\n")
CP_STUB = ("#!/bin/bash\n# 'succeeds' without copying into the stand-in ramdisk; any other cp is real\n"
           "case \"${@: -1}\" in *_ramdisk/*) exit 0;; esac\nexec /bin/cp \"$@\"\n")


def stubs(r, cp_stub=False, scp=None):
    sb = r / "stubbin"
    sb.mkdir(exist_ok=True)
    (sb / "ssh").write_text(SSH_STUB)
    (sb / "scp").write_text(scp or SCP_STUB)
    names = ["ssh", "scp"]
    if cp_stub:
        (sb / "cp").write_text(CP_STUB)
        names.append("cp")
    for f in names:
        os.chmod(sb / f, 0o755)
    return env0(PATH=f"{sb}:{os.environ.get('PATH', '')}", STUB_LOG=str(r / "stub_calls.txt"),
                STUB_ROOT=str(r / "stubroot"), STUB_SCP_NOCOPY="", REAL_COORD=str(REPO / "scripts_coordinator.py"),
                T4B_TEST=str(REPO / "tests" / "test_item4b_input_binding.py"))


def run_shell(r, env, mode="on", cli=None, tag="shell"):
    argv = ["bash", str(r / "run_step3_full_scoring.sh"), "--chunk-size", str(t4b.CHUNK)] + list(cli or [])
    if mode == "on":
        argv += ["--step2-apply", "on"]
    for f in ("DISPATCHED", "COORD_LOG.json"):
        if (r / f).exists():
            (r / f).unlink()
    p = subprocess.run(argv, cwd=r, capture_output=True, text=True, timeout=1800, env=env)
    (r / f"{tag}.txt").write_text(f"argv {argv}\nrc {p.returncode}\n{p.stdout}\n--- stderr\n{p.stderr}")
    cl = r / "COORD_LOG.json"
    return p, (json.loads(cl.read_text()) if cl.is_file() else None)


def stale_ramdisk(r, C):
    """What the real preload (run_step3_full_scoring.sh:49-53) leaves from an earlier run: the
    four default names + .ready, here with OLD history bytes. It then reports 'Already loaded
    (verified)' (ramdisk_preload.sh:108-112) and keeps them."""
    d = ramdisk(r)
    d.mkdir(parents=True)
    shutil.copyfile(r / "bidirectional_survivors_binary.npz", d / "bidirectional_survivors_binary.npz")
    shutil.copyfile(r / "optimal_scorer_config.json", d / "optimal_scorer_config.json")
    (d / "train_history.json").write_bytes(C.alt_train)          # stale
    (d / "holdout_history.json").write_bytes(C.alt_hold)         # stale
    (d / ".ready").write_text("")
    # [s43r] the preload keeps a cache only when its sha256 equals the run dir's default files, so
    # those hold the same OTHER bytes: the default names stay != the CLI files (cli_files), as here
    # before, and the cache is one the fixed preload keeps (RD. gates cover a non-matching cache)
    for n, b in (("train_history.json", C.alt_train), ("holdout_history.json", C.alt_hold)):
        (r / n).unlink()                          # a real file (t4b.place copies it); never a symlink target
        (r / n).write_bytes(b)


def lock_ramdisk(r, mode):
    """mode 'ro': the stale files and the dir read-only (the copy into the ramdisk fails);
    'files_ro': the files read-only, the dir writable ([item 4c fix 2] the sentinel can go, the
    copy fails); 'rw': back to writable (so the tree can be removed)."""
    d = ramdisk(r)
    for f in d.iterdir():
        if f.is_file():                          # [item 4c fix 3] not the on-only history dir
            os.chmod(f, 0o644 if mode == "rw" else 0o444)
    os.chmod(d, 0o555 if mode == "ro" else 0o755)


def cli_files(r, C):
    """Non-default CLI files: cli/train_history.json (default basename, other dir) and
    cli/holdout_history.json; bytes = the fixture's (not the stale ones)."""
    d = r / "cli"
    d.mkdir()
    (d / "train_history.json").write_bytes(C.def_train)
    (d / "holdout_history.json").write_bytes(C.def_hold)
    return ["--train-history", "cli/train_history.json", "--holdout-history", "cli/holdout_history.json"]


# ================================================================ scenarios
def sc_gen(C, ov=None, tag="gen"):
    out = {}
    r = tree(C, tag, ov)
    (r / "hold_alt.json").write_bytes(C.alt_hold)
    p = run_gen(r)
    jobs = t4b.jobs_of(r) or []
    want = {TRAIN_ARG: sha_b(C.def_train), HOLD_ARG: sha_b(C.def_hold)}
    probs = [] if (p.returncode == 0 and jobs) else [f"rc {p.returncode}"]
    for j in jobs:
        a = j["args"]
        for flag, field in ((TRAIN_ARG, "train_history_sha256"), (HOLD_ARG, "holdout_history_sha256")):
            if a.count(flag) != 1 or a[a.index(flag) + 1] != want[flag] or j.get(field) != want[flag]:
                probs.append(f"{j['job_id']} {flag} x{a.count(flag)}")
    out["G1.gen_binds_history"] = (not probs, f"{len(jobs)} jobs; train {want[TRAIN_ARG][:12]} holdout "
                                   f"{want[HOLD_ARG][:12]}; problems {probs[:3]}")
    for name, hold, kw in (("missing_holdout", "nope_holdout.json", "missing"),
                           ("basename_clash", "sub/train_history.json", "basename")):
        (r / "scoring_jobs.json").unlink(missing_ok=True)
        if name == "basename_clash":
            (r / "sub").mkdir(exist_ok=True)
            (r / "sub" / "train_history.json").write_bytes(C.alt_hold)
        p = run_gen(r, hold=hold, tag=f"gen_{name}")
        low = (p.stdout + p.stderr).lower()
        out[f"G1.gen_refuses_{name}"] = (
            p.returncode != 0 and "history binding failed" in low and kw in low
            and not (r / "scoring_jobs.json").exists(),
            f"rc {p.returncode}; jobs written {(r / 'scoring_jobs.json').exists()}; "
            f"{[l for l in low.splitlines() if 'error' in l][-1:]}")
    return out


def sc_worker(C, ov=None, tag="wk"):
    out = {}
    r = tree(C, tag, ov)
    run_gen(r)
    jobs = t4b.jobs_of(r) or []
    if not jobs:
        bad = (False, "no jobs")
        return {k: bad for k in ("G2.rows_carry_history", "G1.worker_refuses_wrong_train",
                                 "G1.worker_refuses_wrong_holdout", "G1.worker_refuses_missing_hash",
                                 "G1.worker_refuses_half_bound_history")}
    t4b.stage(r)
    argv = t4b.remap(jobs[0]["args"], r)
    o = t4b.out_of(argv)
    # matching bytes
    res = t4b.run_worker(r, argv, "good")
    rows = json.loads(o.read_text()) if o.is_file() else []
    want = {"train_history_sha256": sha_b(C.def_train), "holdout_history_sha256": sha_b(C.def_hold)}
    okr = res.get("rc") == 0 and bool(rows) and all((x.get("metadata") or {}).get(HIST_KEY) == want for x in rows)
    out["G2.rows_carry_history"] = (okr, f"rc {res.get('rc')}; {len(rows)} rows; first "
                                    f"{(rows[0].get('metadata') or {}).get(HIST_KEY) if rows else None}")
    for which, fname, alt in (("train", "train_history.json", C.alt_train),
                              ("holdout", "holdout_history.json", C.alt_hold)):
        orig = (r / fname).read_bytes()
        (r / fname).write_bytes(alt)                 # a stale or other file under the job's name
        if o.exists():
            o.unlink()
        res = t4b.run_worker(r, argv, f"wrong_{which}")
        (r / fname).write_bytes(orig)
        out[f"G1.worker_refuses_wrong_{which}"] = (wrefused(res, o) and f"{which} history" in res.get("text", "").lower(),
                                                   f"rc {res.get('rc')}; rows written {o.exists()}; "
                                                   f"{res.get('text', '')[-260:].strip()!r}")
    det, ok = [], True
    for flag in (TRAIN_ARG, HOLD_ARG):
        if o.exists():
            o.unlink()
        res = t4b.run_worker(r, drop_pair(argv, flag), f"missing{flag}")
        good = wrefused(res, o) and flag in res.get("text", "")
        ok = ok and good
        det.append(f"{flag} dropped: rc {res.get('rc')} refused {good}")
    out["G1.worker_refuses_missing_hash"] = (ok, "; ".join(det))
    half = argv
    for flag in ("--scorer-config-json", "--chunk-sha256", "--step2-pin-digest"):
        half = drop_pair(half, flag)
    if o.exists():
        o.unlink()
    res = t4b.run_worker(r, half, "half")
    out["G1.worker_refuses_half_bound_history"] = (wrefused(res, o) and "need --scorer-config-json" in res.get("text", ""),
                                                   f"history args without the delivery: rc {res.get('rc')}; "
                                                   f"rows written {o.exists()}")
    return out


def pair(C, ov, tag):
    """One tree: X = scored with the default holdout, Y = scored with hold_alt.json (same pin,
    same NPZ, same chunks). Returns dict with jobs/results/aggregate for each."""
    r = tree(C, tag, ov)
    (r / "hold_alt.json").write_bytes(C.alt_hold)
    got = {}
    for k, hold in (("X", "holdout_history.json"), ("Y", "hold_alt.json")):
        run_gen(r, hold=hold, tag=f"gen_{k}")
        jobs = t4b.jobs_of(r) or []
        runs, res = score(r, k)
        got[k] = {"jobs": jobs, "res": res, "rc": [x[1].get("rc") for x in runs],
                  "jobs_bytes": (r / "scoring_jobs.json").read_bytes() if (r / "scoring_jobs.json").is_file() else b""}
    return r, got


def agg_in(r, jobs_bytes, res, tag, train_bytes=None):
    (r / "scoring_jobs.json").write_bytes(jobs_bytes)
    orig = (r / "train_history.json").read_bytes()
    if train_bytes is not None:
        (r / "train_history.json").write_bytes(train_bytes)
    try:
        return t4b.run_aggregate(r, res, "on", tag)
    finally:
        (r / "train_history.json").write_bytes(orig)


def sc_aggregate(C, ov=None, tag="ag"):
    out = {}
    r, g = pair(C, ov, tag)
    # train bytes the aggregate reads differ from the jobs'
    p, sv, sc = agg_in(r, g["X"]["jobs_bytes"], g["X"]["res"], "train_mismatch", train_bytes=C.alt_train)
    out["G1.aggregate_refuses_train_mismatch"] = (
        p.returncode != 0 and sv is None and sc is None and "train history the aggregate reads" in p.stdout.lower(),
        f"rc {p.returncode}; written {sv is not None}; {[l[:220] for l in p.stdout.splitlines() if 'refused' in l][-1:]}")
    # Y's results (holdout alt) under X's jobs: same pin, same chunk bytes, other holdout
    p, sv, sc = agg_in(r, g["X"]["jobs_bytes"], g["Y"]["res"], "rows_other_holdout")
    out["G1.aggregate_refuses_rows_other_holdout"] = (
        p.returncode != 0 and sv is None and sc is None and HIST_KEY in p.stdout,
        f"rc {p.returncode}; written {sv is not None}; {[l[:220] for l in p.stdout.splitlines() if 'refused' in l][-1:]}")
    # matching: sidecar records both hashes next to aggregate_sha256
    p, sv, sc = agg_in(r, g["X"]["jobs_bytes"], g["X"]["res"], "good")
    ok = (p.returncode == 0 and sv is not None and isinstance(sc, dict)
          and sc.get("train_history_sha256") == sha_b(C.def_train)
          and sc.get("holdout_history_sha256") == sha_b(C.def_hold)
          and sc.get("aggregate_sha256") == sha_b(sv))
    out["G2.sidecar_records_history"] = (ok, f"rc {p.returncode}; sidecar train "
                                         f"{str((sc or {}).get('train_history_sha256'))[:12]} holdout "
                                         f"{str((sc or {}).get('holdout_history_sha256'))[:12]} aggregate "
                                         f"{str((sc or {}).get('aggregate_sha256'))[:12]}")
    return out


def sc_step5(C, ov=None, tag="s5", which=("other_holdout", "two_holdouts", "not_current", "match", "explicit")):
    out = {}
    r, g = pair(C, ov, tag)
    keep = C.T / f"{tag}_keep"
    keep.mkdir()
    # X: aggregate + record kept aside (an earlier Step 3 result)
    p, svx, scx = agg_in(r, g["X"]["jobs_bytes"], g["X"]["res"], "X")
    (keep / "X").mkdir()
    if svx is not None:
        (keep / "X" / "survivors_with_scores.json").write_bytes(svx)
    rec_x = (r / SIDECAR).read_bytes() if (r / SIDECAR).is_file() else b"{}"
    # Y: the current Step 3 result (in the run tree, record beside it)
    p, svy, scy = agg_in(r, g["Y"]["jobs_bytes"], g["Y"]["res"], "Y")
    cur, cur_rec = r / "survivors_with_scores.json", r / SIDECAR
    cur_rec_b = cur_rec.read_bytes() if cur_rec.is_file() else b"{}"
    rx = json.loads(svx) if svx else []
    ry = json.loads(svy) if svy else []
    same_bind = bool(rx) and sorted(json.dumps((x["metadata"] or {}).get("step2_binding"), sort_keys=True) for x in rx) == \
        sorted(json.dumps((x["metadata"] or {}).get("step2_binding"), sort_keys=True) for x in ry)
    pre = f"X/Y same pin+chunk bindings {same_bind}; "
    if "other_holdout" in which:
        # X's file handed to Step 5 with the current (Y) record beside it
        (keep / "X" / SIDECAR).write_bytes(cur_rec_b)
        d = C.T / f"{tag}_other_holdout"
        p5, _ = run_step5(r, d, keep / "X" / "survivors_with_scores.json")
        ok, det = refused(p5, d, "holdout history")
        out["G2.step5_refuses_other_holdout_same_pin_chunks"] = (ok and same_bind, pre + det)
    if "two_holdouts" in which:
        # chunk 0 rows from X, chunk 1 rows from Y, with a record that matches the file's bytes
        mix_dir = keep / "mix"
        mix_dir.mkdir()
        j0 = Path(g["X"]["jobs"][0]["expected_output"]).name if g["X"]["jobs"] else ""
        mixed = [x for x in json.loads(g["X"]["res"].get(j0, b"[]"))] + \
            [x for n, b in sorted(g["Y"]["res"].items()) if n != j0 for x in json.loads(b)]
        mf = mix_dir / "survivors_with_scores.json"
        mf.write_text(json.dumps(mixed, indent=2))
        rec = dict(scy or {})
        rec["aggregate_sha256"] = sha_f(mf)
        (mix_dir / SIDECAR).write_text(json.dumps(rec, indent=2, sort_keys=True))
        d = C.T / f"{tag}_two_holdouts"
        p5, _ = run_step5(r, d, mf)
        ok, det = refused(p5, d, "more than one holdout history")
        out["G2.step5_refuses_two_holdouts"] = (ok, det)
    if "not_current" in which:
        # the current rows, re-serialised: same rows and histories, other bytes
        nd = keep / "reser"
        nd.mkdir()
        nf = nd / "survivors_with_scores.json"
        nf.write_text(json.dumps(ry, indent=1))
        (nd / SIDECAR).write_bytes(cur_rec_b)
        d = C.T / f"{tag}_not_current"
        p5, _ = run_step5(r, d, nf)
        ok, det = refused(p5, d, "aggregate_sha256")
        out["G2.step5_refuses_not_current_aggregate"] = (ok and sha_f(nf) != sha_b(svy or b""), det)
    if "match" in which:
        d = C.T / f"{tag}_match"
        p5, side = run_step5(r, d, cur)                 # default record: beside --survivors
        rec = ((side or {}).get("data_context") or {}).get("step2") or {}
        ok = (p5.returncode == 0 and side is not None
              and rec.get("rows_train_history_sha256") == sha_b(C.def_train)
              and rec.get("rows_holdout_history_sha256") == sha_b(C.alt_hold)
              and rec.get("step3_aggregate_sha256") == sha_b(svy or b"")
              and rec.get("rows_pin_digest") == C.pins["B"]["digest"])
        out["G3.step5_matching_passes_records"] = (
            ok, f"rc {p5.returncode}; record train {str(rec.get('rows_train_history_sha256'))[:12]} holdout "
                f"{str(rec.get('rows_holdout_history_sha256'))[:12]} aggregate {str(rec.get('step3_aggregate_sha256'))[:12]}")
    if "explicit" in which:
        # --step3-binding names the record: the current file + X's record named explicitly
        xr = keep / "X_record.json"
        xr.write_bytes(rec_x)
        d = C.T / f"{tag}_explicit"
        p5, _ = run_step5(r, d, cur, ["--step3-binding", str(xr)])
        ok, det = refused(p5, d, "holdout history")
        out["G2.step5_reads_explicit_record"] = (ok, det)
    return out


def sentinel_state(d):
    """[item 4c fix 4] (exists, mtime_ns, bytes) of a cache's .ready sentinel."""
    f = d / ".ready"
    return (True, f.stat().st_mtime_ns, f.read_bytes()) if f.is_file() else (False, None, None)


def sc_shell(C, ov=None, tag="sh", which=("stale", "localfail", "unverified", "remote", "norecord", "retry")):
    out = {}
    if "stale" in which:
        r = tree(C, f"{tag}_stale", ov, real_preload=True, coord=COORD)
        stale_ramdisk(r, C)
        cli = cli_files(r, C)
        ready0 = sentinel_state(ramdisk(r))
        p, log = run_shell(r, stubs(r), "on", cli)
        ready1 = sentinel_state(ramdisk(r))
        d = ramdisk(r)
        od = on_dir(d, C.def_train, C.def_hold)          # [item 4c fix 3] where the on jobs read
        rows = t4b.result_rows(r)
        want = {"train_history_sha256": sha_b(C.def_train), "holdout_history_sha256": sha_b(C.def_hold)}
        rs = [x for v in rows.values() for x in v]
        sc = json.loads((r / SIDECAR).read_text()) if (r / SIDECAR).is_file() else {}
        runs = (log or {}).get("runs", [])
        rd = lambda f: f.read_bytes() if f.is_file() else None
        # [item 4c fix 3] the on run reads the CLI bytes from the on-only dir and leaves the
        # stale default names alone (the preload's business)
        # [item 4c fix 4] and the .ready sentinel unchanged (Beta X-ITEM4C R3 finding 2)
        ok = (p.returncode == 0 and "already loaded" in p.stdout.lower()
              and rd(od / "train_history.json") == C.def_train
              and rd(od / "holdout_history.json") == C.def_hold
              and rd(d / "train_history.json") == C.alt_train
              and rd(d / "holdout_history.json") == C.alt_hold
              and ready0[0] and ready1 == ready0 and bool(rs)
              and all((x.get("metadata") or {}).get(HIST_KEY) == want for x in rs)
              and bool(runs) and all(x["rc"] == 0 for x in runs)
              and sc.get("train_history_sha256") == want["train_history_sha256"]
              and sc.get("holdout_history_sha256") == want["holdout_history_sha256"])
        det = (f"rc {p.returncode}; preload kept the stale dir by name+sentinel "
               f"{'already loaded' in p.stdout.lower()}; on-only dir = CLI bytes "
               f"{rd(od / 'train_history.json') == C.def_train}/{rd(od / 'holdout_history.json') == C.def_hold}; "
               f"default names untouched {rd(d / 'train_history.json') == C.alt_train}/{rd(d / 'holdout_history.json') == C.alt_hold}; "
               f".ready unchanged by the on run {ready0[0] and ready1 == ready0} (present {ready1[0]}); worker runs {[(x['job_id'], x['rc']) for x in runs]}; "
               f"{len(rs)} rows bound to the CLI hashes; sidecar hashes ok "
               f"{sc.get('train_history_sha256') == want['train_history_sha256']}")
        # and the chain into Step 5 (default record beside survivors_with_scores.json)
        p5, side = run_step5(r, C.T / f"{tag}_stale_s5", r / "survivors_with_scores.json") \
            if (r / "survivors_with_scores.json").is_file() else (None, None)
        rec = ((side or {}).get("data_context") or {}).get("step2") or {}
        ok5 = p5 is not None and p5.returncode == 0 and rec.get("rows_holdout_history_sha256") == want["holdout_history_sha256"]
        out["G1.stale_default_ramdisk_not_read"] = (ok and ok5, det + f"; Step 5 rc {p5.returncode if p5 else None}")
    if "localfail" in which:
        r = tree(C, f"{tag}_localfail", ov, real_preload=True, coord=COORD)
        stale_ramdisk(r, C)
        cli = cli_files(r, C)
        # [item 4c fix 2] files read-only, dir writable: the copy fails ([item 4c fix 4] the
        # sentinel is no longer touched)
        lock_ramdisk(r, "files_ro")                  # the copy into the ramdisk fails
        od = on_dir(ramdisk(r), C.def_train, C.def_hold)   # [item 4c fix 3] and into the on-only dir
        od.mkdir(parents=True)
        os.chmod(od, 0o555)
        try:
            p, log = run_shell(r, stubs(r), "on", cli)
        finally:
            lock_ramdisk(r, "rw")
            os.chmod(od, 0o755)
        out["G1.localhost_copy_fail_stops"] = (
            p.returncode == 3 and "history copy to localhost" in p.stdout and not (r / "DISPATCHED").exists(),
            f"rc {p.returncode}; dispatched {(r / 'DISPATCHED').exists()}; "
            f"{[l for l in p.stdout.splitlines() if 'item 4c' in l][-1:]}")
    # [item 4c fix 4] "sentinel" (G1.sentinel_not_removable_stops) is retired: an on run no
    # longer removes .ready, so there is no removal that can fail.
    if "unverified" in which:
        r = tree(C, f"{tag}_unverified", ov, real_preload=True, coord=COORD)
        stale_ramdisk(r, C)
        cli = cli_files(r, C)
        p, log = run_shell(r, stubs(r, cp_stub=True), "on", cli)   # cp 'succeeds', bytes stay stale
        out["G1.localhost_copy_unverified_stops"] = (
            p.returncode == 3 and "localhost history check failed" in p.stdout and not (r / "DISPATCHED").exists(),
            f"rc {p.returncode}; dispatched {(r / 'DISPATCHED').exists()}; "
            f"{[l[:200] for l in p.stdout.splitlines() if 'item 4c' in l][-2:]}")
    if "remote" in which:
        r = tree(C, f"{tag}_remote", ov, remote_node=True, real_preload=True, coord=t4b.COORD_STUB)
        p, _ = run_shell(r, stubs(r), "on")
        cfgp = r / t4b.DISPATCH_CFG
        cfg = json.loads(cfgp.read_text()) if cfgp.is_file() else {}
        hosts = [n.get("hostname") for n in cfg.get("nodes", [])]
        excl = (cfg.get("step2_dispatch") or {}).get("excluded_nodes")
        out["G1.history_transfer_fail_drops_node"] = (
            (r / "DISPATCHED").exists() and hosts == ["localhost"] and excl == ["stubnode"]
            and "history transfer to stubnode failed" in p.stdout,
            f"rc {p.returncode}; dispatched {(r / 'DISPATCHED').exists()}; nodes {hosts}; excluded {excl}")
    if "retry" in which:
        # stubnode's ramdisk holds OLD train bytes (holdout current) under the default names and the
        # history scp 'succeeds' without replacing them; its worker must refuse (no rows), the
        # localhost retry (scripts_coordinator.py:739-741,1068-1111) must score with the CLI bytes
        r = tree(C, f"{tag}_retry", ov, remote_node=True, real_preload=True, coord=COORD_RETRY)
        rd = r / "stubroot" / "stubnode" / "_ramdisk"
        rd.mkdir(parents=True)
        (rd / "train_history.json").write_bytes(C.alt_train)
        (rd / "holdout_history.json").write_bytes(C.def_hold)   # only the train file is stale
        # [item 4c fix 3] the on jobs read the on-only dir; the same stale train there
        od = on_dir(rd, C.def_train, C.def_hold)
        od.mkdir(parents=True)
        (od / "train_history.json").write_bytes(C.alt_train)
        (od / "holdout_history.json").write_bytes(C.def_hold)
        p, log = run_shell(r, stubs(r, scp=SCP_RETRY_STUB), "on")
        runs = (log or {}).get("runs", [])
        rem = [x for x in runs if x["node"] == "stubnode"]
        ret = [x for x in runs if x.get("retry")]
        rem_txt = " ".join((r / f"coord_stubnode_{x['job_id']}.log").read_text()
                           for x in rem if (r / f"coord_stubnode_{x['job_id']}.log").is_file())
        want = {"train_history_sha256": sha_b(C.def_train), "holdout_history_sha256": sha_b(C.def_hold)}
        rs = [x for v in t4b.result_rows(r).values() for x in v]
        sc = json.loads((r / SIDECAR).read_text()) if (r / SIDECAR).is_file() else {}
        ok = (p.returncode == 0 and len(rem) >= 1 and all(x["rc"] != 0 and not x["output"] for x in rem)
              and "history refused" in rem_txt.lower()
              and {x["job_id"] for x in ret} == {x["job_id"] for x in rem}
              and all(x["rc"] == 0 and x["output"] and x["node"] == "localhost" for x in ret)
              and bool(rs) and all((x.get("metadata") or {}).get(HIST_KEY) == want for x in rs)
              and sc.get("train_history_sha256") == want["train_history_sha256"])
        out["G1.remote_stale_history_refused_retry_rescores"] = (
            ok, f"rc {p.returncode}; stubnode runs {[(x['job_id'], x['rc'], x['output']) for x in rem]}; "
                f"refused text {'history refused' in rem_txt.lower()}; retries "
                f"{[(x['job_id'], x['node'], x['rc']) for x in ret]}; {len(rs)} rows bound to the CLI hashes "
                f"{bool(rs) and all((x.get('metadata') or {}).get(HIST_KEY) == want for x in rs)}")
    if "norecord" in which:
        # a previous good Step 3 result + record are in the tree; this on run stops before its
        # aggregate (localhost copy fails); Step 5 on must not train on the previous result
        src = C.T / f"{tag}_norecord_src"
        if not getattr(C, "good_result", None):
            rs = tree(C, f"{tag}_norecord_src", None, real_preload=True, coord=COORD)
            ps, _ = run_shell(rs, stubs(rs), "on")
            if ps.returncode == 0 and (rs / SIDECAR).is_file():
                C.good_result = ((rs / "survivors_with_scores.json").read_bytes(), (rs / SIDECAR).read_bytes())
        r = tree(C, f"{tag}_norecord", ov, real_preload=True, coord=COORD)
        if getattr(C, "good_result", None):
            (r / "survivors_with_scores.json").write_bytes(C.good_result[0])
            (r / SIDECAR).write_bytes(C.good_result[1])
        stale_ramdisk(r, C)
        lock_ramdisk(r, "ro")
        try:
            p, _ = run_shell(r, stubs(r), "on")
        finally:
            lock_ramdisk(r, "rw")
        gone = not (r / SIDECAR).exists()
        d = C.T / f"{tag}_norecord_s5"
        p5, _ = run_step5(r, d, r / "survivors_with_scores.json")
        ok, det = refused_stale(p5, d, r / "survivors_with_scores.json")
        out["G1.refused_step3_leaves_no_record"] = (
            bool(getattr(C, "good_result", None)) and p.returncode == 3 and gone and ok,
            f"earlier result present {bool(getattr(C, 'good_result', None))}; shell rc {p.returncode}; "
            f"record removed {gone}; Step 5: {det}")
    return out


def good_result(C, tag):
    """One finished on Step 3 run (real shell, real preload, run stub): (scored bytes, record bytes)."""
    if not getattr(C, "good_result", None):
        rs = tree(C, f"{tag}_good_src", None, real_preload=True, coord=COORD)
        ps, _ = run_shell(rs, stubs(rs), "on")
        if ps.returncode == 0 and (rs / SIDECAR).is_file():
            C.good_result = ((rs / "survivors_with_scores.json").read_bytes(), (rs / SIDECAR).read_bytes())
    return getattr(C, "good_result", None)


def early_stop_setup(r, C, kind):
    """[item 4c fix 1, B1] make the on shell stop BEFORE the old record line (s12m :170-175).
    Returns (cli, cleanup, marker text the shell must print)."""
    if kind == "preload_missing":       # ramdisk_preload.sh:97-99, a default name absent in the run dir
        cli = cli_files(r, C)
        (r / "cli" / "holdout_history.json").write_bytes(C.alt_hold)   # a new label block named on the CLI
        (r / "holdout_history.json").unlink()
        return cli, (lambda: None), "source file not found: holdout_history.json"
    if kind == "preload_ro":            # ramdisk_preload.sh:125-128, no .ready and a read-only ramdisk
        d = ramdisk(r)
        d.mkdir(parents=True)
        os.chmod(d, 0o555)
        return [], (lambda: os.chmod(d, 0o755)), "permission denied"
    if kind == "pylocal":               # run_step3_full_scoring.sh PYTHON_LOCAL check
        cfg = json.loads((r / "distributed_config.json").read_text())
        for n in cfg["nodes"]:
            if n.get("hostname") == "localhost":
                n["python_env"] = str(r / "no_such_python")
        (r / "distributed_config.json").write_text(json.dumps(cfg))
        return [], (lambda: None), "failed to resolve local python interpreter"
    raise ValueError(kind)


EARLY = {"preload_missing": "G1.preload_missing_source_leaves_no_record",
         "preload_ro": "G1.preload_readonly_ramdisk_leaves_no_record",
         "pylocal": "G1.python_local_fail_leaves_no_record"}


def sc_early(C, ov=None, tag="es", which=tuple(EARLY)):
    """[item 4c fix 1, B1, closes G-1] an old good result + record in the run dir; the new on
    run stops before the old record line; the record must be gone and Step 5 on must refuse."""
    out = {}
    good = good_result(C, tag)
    for kind in which:
        r = tree(C, f"{tag}_{kind}", ov, real_preload=True, coord=COORD)
        if good:
            (r / "survivors_with_scores.json").write_bytes(good[0])
            (r / SIDECAR).write_bytes(good[1])
        cli, cleanup, marker = early_stop_setup(r, C, kind)
        try:
            p, _ = run_shell(r, stubs(r), "on", cli, tag=f"shell_{kind}")
        finally:
            cleanup()
        txt = (p.stdout + p.stderr).lower()
        gone = not (r / SIDECAR).exists()
        d = C.T / f"{tag}_{kind}_s5"
        p5, _ = run_step5(r, d, r / "survivors_with_scores.json")
        ok, det = refused_stale(p5, d, r / "survivors_with_scores.json")
        out[EARLY[kind]] = (
            bool(good) and p.returncode != 0 and marker in txt and not (r / "DISPATCHED").exists()
            and gone and ok,
            f"earlier result present {bool(good)}; shell rc {p.returncode}; stopped at {marker!r} "
            f"{marker in txt}; record removed {gone}; Step 5: {det}")
    return out


def sc_keep(C, ov=None, tag="kp"):
    """[item 4c fix 1] what must NOT remove the record: an off run (here one that stops in the
    preload, as base 12751d0: untouched) and an on --dry-run (as s12m: untouched)."""
    out = {}
    good = good_result(C, "es")
    for name, mode, cli, kind in (("K.off_stop_keeps_old_record", "off", None, "preload_missing"),
                                  ("K.dry_run_on_keeps_old_record", "on", ["--dry-run"], None)):
        r = tree(C, f"{tag}_{name.split('.')[1]}", ov, real_preload=True, coord=COORD)
        if good:
            (r / "survivors_with_scores.json").write_bytes(good[0])
            (r / SIDECAR).write_bytes(good[1])
        extra, cleanup = list(cli or []), (lambda: None)
        if kind:
            c2, cleanup, _ = early_stop_setup(r, C, kind)
            extra = c2 + extra
        try:
            p, _ = run_shell(r, stubs(r), mode, extra, tag=f"shell_{name.split('.')[1]}")
        finally:
            cleanup()
        kept = (r / SIDECAR).is_file() and good is not None and (r / SIDECAR).read_bytes() == good[1]
        out[name] = (bool(good) and kept and (p.returncode != 0 if kind else p.returncode == 0),
                     f"earlier result present {bool(good)}; shell rc {p.returncode}; record kept byte-equal {kept}")
    return out


# ================================================================ item 4c fix 2
# [F2, Beta X-ITEM4C R1 Q2 / finding 2] a coordinator stub that runs the real worker (as COORD),
# then turns the row the aggregate will put first (Phase 5's own order: sorted chunk files,
# stable sort by score, descending) into a malformed row (features emptied) that keeps its seed,
# score and identity stamps. Phase 5 accepts it; Phase 6 refuses the output (fewer than 46
# features on the first row). [s83b, 2026-12-03] the row carries NO 'error' key: a row with one
# is refused at Phase 5 by the s83b merge refusal (owner 12:04/12:07 rulings; tested in
# tests/test_s81b_stale_chunk_off.py G12/G13), so this Phase-6 gate uses a row that still
# reaches Phase 6.
COORD_ERRROW = COORD.replace(
    "Path('COORD_LOG.json').write_text(json.dumps(log, indent=1))",
    "\n".join([
        "_files = sorted(rd.glob('chunk_*.json'))",
        "_rows = [(f, i, r) for f in _files for i, r in enumerate(json.loads(f.read_text()))]",
        "_rows.sort(key=lambda x: x[2].get('score', 0), reverse=True)",
        "_f, _i, _r = _rows[0]",
        "_data = json.loads(_f.read_text())",
        "_data[_i]['features'] = {}",
        "_f.write_text(json.dumps(_data))",
        "log['malformed_row'] = {'file': _f.name, 'seed': _r.get('seed')}",
        "Path('COORD_LOG.json').write_text(json.dumps(log, indent=1))"]))
assert COORD_ERRROW != COORD, "coordinator error-row hook not found"

# [F3, Beta X-ITEM4C R1 Q4 / finding 3] a remote node without ssh: commands that name the run's
# ramdisk stand-in ($STUB_RD) run locally on STUB_ROOT/<host>/_ramdisk (everything else is logged
# and 'succeeds', as SSH_STUB); a command containing $STUB_SSH_FAIL fails (rc 255). scp into
# host:$STUB_RD[/sub/] copies the sources in order into STUB_ROOT/<host>/_ramdisk[/sub/] (which must
# exist, as for real scp; [item 4c fix 3] the sub-path is kept) and fails (rc 1) at
# the first source containing $STUB_SCP_FAIL (a part-done multi-file copy); chunk copies land in
# STUB_ROOT/<host>/scoring_chunks; pulls find nothing.
SSH_EXEC_STUB = "\n".join([
    "#!/bin/bash",
    'echo "ssh $*" >> "$STUB_LOG"',
    'host="${1#*@}"; shift; cmd="$*"',
    'if [[ -n "${STUB_SSH_FAIL:-}" && "$cmd" == *"$STUB_SSH_FAIL"* ]]; then exit 255; fi',
    'case "$cmd" in *"$STUB_RD"*) ;; *) exit 0;; esac',
    'mkdir -p "$STUB_ROOT/$host/_ramdisk"',
    'rd="$STUB_RD"; to="$STUB_ROOT/$host/_ramdisk"; mapped=${cmd//"$rd"/$to}',
    'exec bash -c "$mapped"',
    ""])
SCP_EXEC_STUB = "\n".join([
    "#!/bin/bash",
    'echo "scp $*" >> "$STUB_LOG"',
    'args=("$@"); n=${#args[@]}; dest="${args[$((n-1))]}"',
    'if [[ "$dest" == *:* ]]; then',
    '  host="${dest%%:*}"; host="${host#*@}"; path="${dest#*:}"',
    '  case "$path" in',
    '    *"$STUB_RD"*) to="$STUB_ROOT/$host/_ramdisk/${path#*"$STUB_RD"}";;',
    '    *) to="$STUB_ROOT/$host/scoring_chunks/"; mkdir -p "$to";;',
    '  esac',
    '  [[ -d "$to" ]] || { echo "stub: scp target dir $to missing" >&2; exit 1; }',
    '  for s in "${args[@]:0:$((n-1))}"; do',
    '    [[ "$s" == -* ]] && continue',
    '    if [[ -n "${STUB_SCP_FAIL:-}" && "$s" == *"$STUB_SCP_FAIL"* ]]; then echo "stub: copy of $s failed" >&2; exit 1; fi',
    '    /bin/cp "$s" "$to" || exit 1',
    '  done',
    "  exit 0",
    "fi",
    "exit 1",
    ""])


def exec_stubs(r, ssh_fail="", scp_fail=""):
    env = stubs(r, scp=SCP_EXEC_STUB)
    (r / "stubbin" / "ssh").write_text(SSH_EXEC_STUB)
    env.update(STUB_RD=str(ramdisk(r)), STUB_SSH_FAIL=ssh_fail, STUB_SCP_FAIL=scp_fail)
    return env


def warm_cache(d, r, C):
    """A warm cache from an earlier run: the four default names with the DEFAULT bytes + .ready
    (what ramdisk_preload.sh leaves, :113-121)."""
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(r / "bidirectional_survivors_binary.npz", d / "bidirectional_survivors_binary.npz")
    shutil.copyfile(r / "optimal_scorer_config.json", d / "optimal_scorer_config.json")
    (d / "train_history.json").write_bytes(C.def_train)
    (d / "holdout_history.json").write_bytes(C.def_hold)
    (d / ".ready").write_text("")


def alt_cli(r, C):
    """CLI files with OTHER bytes under the normal basenames (Beta finding 3's setup)."""
    d = r / "cli"
    d.mkdir(exist_ok=True)
    (d / "train_history.json").write_bytes(C.alt_train)
    (d / "holdout_history.json").write_bytes(C.alt_hold)
    return ["--train-history", "cli/train_history.json", "--holdout-history", "cli/holdout_history.json"]


def default_job_bytes(r, cache):
    """An off --dry-run's jobs name the histories at /dev/shm/prng/step3/<default name>
    (generate_step3_scoring_jobs.py:240-241); read what those paths resolve to in `cache`."""
    jobs = t4b.jobs_of(r) or []
    if not jobs:
        return None, None, "no jobs"
    a = jobs[0]["args"]
    paths = [a[a.index(f) + 1] for f in ("--train-history", "--holdout-history")]
    if not all(x.startswith(SHM) for x in paths):
        return None, None, f"job paths {paths}"
    got = [(cache / x[len(SHM):]).read_bytes() if (cache / x[len(SHM):]).is_file() else None for x in paths]
    return got[0], got[1], f"job paths {[x[len(SHM) - 1:] for x in paths]}"


def sc_cache(C, ov=None, tag="ca", which=("local", "remote")):
    """[item 4c fix 2, F3] a failed on history copy, then an off run on the same hosts: the default
    job paths must give the defaults. [item 4c fix 4] the on run leaves the default cache and its
    .ready sentinel unchanged, so the off preload keeps it ('Already loaded', as at the baseline).
    "remote_inval" (G1.remote_invalidation_fail_skips_node) is retired with the removal."""
    out = {}
    if "local" in which:
        r = tree(C, f"{tag}_local", ov, real_preload=True, coord=COORD)
        warm_cache(ramdisk(r), r, C)
        cli = alt_cli(r, C)
        os.chmod(ramdisk(r) / "holdout_history.json", 0o444)     # train copy works, holdout fails
        od = on_dir(ramdisk(r), C.alt_train, C.alt_hold)          # [item 4c fix 3] same, on-only dir
        od.mkdir(parents=True)
        (od / "holdout_history.json").write_bytes(b"[]")
        os.chmod(od / "holdout_history.json", 0o444)
        ready0 = sentinel_state(ramdisk(r))
        try:
            p, _ = run_shell(r, stubs(r), "on", cli, tag="shell_on")
        finally:
            os.chmod(ramdisk(r) / "holdout_history.json", 0o644)
            os.chmod(od / "holdout_history.json", 0o644)
        ready_same = ready0[0] and sentinel_state(ramdisk(r)) == ready0     # [item 4c fix 4]
        mixed = (ramdisk(r) / "train_history.json").read_bytes() == C.alt_train
        p2, _ = run_shell(r, stubs(r), "off", ["--dry-run"], tag="shell_off")
        tb, hb, where = default_job_bytes(r, ramdisk(r))
        kept = "already loaded" in p2.stdout.lower()
        out["G1.partial_local_copy_then_off_gets_defaults"] = (
            p.returncode == 3 and "history copy to localhost" in p.stdout and not (r / "DISPATCHED").exists()
            and p2.returncode == 0 and tb == C.def_train and hb == C.def_hold and kept and ready_same,
            f"on rc {p.returncode} (default-name train replaced before the failure {mixed}); "
            f".ready unchanged by the on run {ready_same}; off rc {p2.returncode}; "
            f"off preload 'Already loaded' {kept}; {where}: train default {tb == C.def_train} "
            f"(alt {tb == C.alt_train}), holdout default {hb == C.def_hold}")
    if "remote" in which:
        r = tree(C, f"{tag}_remote", ov, remote_node=True, real_preload=True, coord=COORD)
        rc_ = r / "stubroot" / "stubnode" / "_ramdisk"
        warm_cache(ramdisk(r), r, C)
        warm_cache(rc_, r, C)
        cli = alt_cli(r, C)
        env = exec_stubs(r, scp_fail="cli/holdout_history.json")   # train lands, holdout fails
        ready0 = sentinel_state(rc_)
        p, _ = run_shell(r, env, "on", cli, tag="shell_on")
        mixed = (rc_ / "train_history.json").read_bytes() == C.alt_train
        ready_same = ready0[0] and sentinel_state(rc_) == ready0    # [item 4c fix 4] sentinel unchanged
        cfgp = r / t4b.DISPATCH_CFG
        cfg = json.loads(cfgp.read_text()) if cfgp.is_file() else {}
        excl = (cfg.get("step2_dispatch") or {}).get("excluded_nodes")
        p2, _ = run_shell(r, exec_stubs(r), "off", ["--dry-run"], tag="shell_off")
        tb, hb, where = default_job_bytes(r, rc_)
        out["G1.remote_history_fail_then_off_gets_defaults"] = (
            "history transfer to stubnode failed" in p.stdout and excl == ["stubnode"]
            and ready_same
            and p2.returncode == 0 and tb == C.def_train and hb == C.def_hold,
            f"on rc {p.returncode}; stubnode excluded {excl}; stubnode .ready unchanged by the on run "
            f"{ready_same}; remote default-name train replaced before the failure "
            f"{mixed}; off rc {p2.returncode}; stubnode {where}: train default {tb == C.def_train} "
            f"(alt {tb == C.alt_train}), holdout default {hb == C.def_hold}")
    return out


# ================================================================ [item 4c fix 3] attack s12t B-1
# A GOOD on run (alt CLI bytes under the default basenames), then an off run whose preload does
# not reload a node: /dev/shm at 85% (ramdisk_preload.sh:53-55,106, local or remote) or, under
# WATCHER_MANAGED_RAMDISK, an incomplete remote copy (:136 no wipe, :148-150 non-fatal). The off
# job paths must give the default bytes and the off aggregate must equal the same sequence at
# --baseline-rev (d1dfa3f). Stubs ported from the attack probe
# (s12t docs/drafts/item4_v1/attack_s12t/probe_4cfix2.py.txt:38-49).
SSH_DF_STUB = SSH_EXEC_STUB.replace(
    'if [[ -n "${STUB_SSH_FAIL:-}"',
    'if [[ "$cmd" == *"df /dev/shm"* ]]; then [[ "$host" == "${STUB_DF_HOST:-}" ]] && echo 85; exit 0; fi\n'
    'if [[ -n "${STUB_SSH_FAIL:-}"', 1)
assert SSH_DF_STUB != SSH_EXEC_STUB, "ssh df hook not found"
DF_STUB = ("#!/bin/bash\nif [[ \"${STUB_DF_LOCAL:-}\" == 1 && \"$*\" == *\"/dev/shm\"* ]]; then\n"
           "  echo 'Filesystem 1K-blocks Used Available Use% Mounted on'\n"
           "  echo 'tmpfs 100 85 15 85% /dev/shm'\n  exit 0\nfi\nexec /bin/df \"$@\"\n")
B1_CASES = {   # gate -> (remote node, off env, off --dry-run, preload line that shows the skip)
    "G0.b1_remote_headroom_off_reads_defaults": (True, {"STUB_DF_HOST": "stubnode"}, False, "abort: /dev/shm at 85%"),
    "G0.b1_local_headroom_dryrun_off_reads_defaults": (False, {"STUB_DF_LOCAL": "1"}, True, "abort: /dev/shm at 85%"),
    "G0.b1_local_headroom_full_off_equals_base": (False, {"STUB_DF_LOCAL": "1"}, False, "abort: /dev/shm at 85%"),
    "G0.b1_watcher_partial_remote_off_reads_defaults": (
        True, {"WATCHER_MANAGED_RAMDISK": "1", "STUB_SCP_FAIL": "train_history.json"}, False,
        # [item 4c fix 4] the on run keeps stubnode's .ready, so the off preload keeps its cache
        # ('Already loaded', as at the baseline) and never reaches the failing copy; either line
        # shows the node was not reloaded
        ("incomplete: only 3/4 files copied to stubnode", "already loaded (verified)")),
}


def b1_env(r, **kw):
    env = exec_stubs(r)
    (r / "stubbin" / "ssh").write_text(SSH_DF_STUB)
    (r / "stubbin" / "df").write_text(DF_STUB)
    os.chmod(r / "stubbin" / "df", 0o755)
    env.update({k: str(v) for k, v in kw.items()})
    return env


def b1_run(C, name, ov, tag):
    """One case: warm caches (default bytes + .ready), a good on run with alt CLI files, then the
    off run with the skip. Returns the measured facts."""
    remote, extra, dry, _ = B1_CASES[name]
    r = tree(C, tag, ov, remote_node=remote, real_preload=True, coord=COORD_RETRY)
    rc_ = r / "stubroot" / "stubnode" / "_ramdisk"
    warm_cache(ramdisk(r), r, C)
    if remote:
        warm_cache(rc_, r, C)
    cli = alt_cli(r, C)
    p, _ = run_shell(r, b1_env(r), "on", cli, tag="shell_on")
    shutil.rmtree(r / "full_scoring_results", ignore_errors=True)
    if (r / "survivors_with_scores.json").exists():
        (r / "survivors_with_scores.json").unlink()
    p2, log2 = run_shell(r, b1_env(r, **extra), "off", ["--dry-run"] if dry else [], tag="shell_off")
    cache = rc_ if remote else ramdisk(r)
    tb, hb, where = default_job_bytes(r, cache)
    f = r / "survivors_with_scores.json"
    agg = t4b.strip_ts(json.loads(f.read_text())) if (f.is_file() and not dry) else None
    runs = (log2 or {}).get("runs", [])
    return {"on_rc": p.returncode, "off_rc": p2.returncode, "train": tb, "hold": hb, "where": where,
            "skip_seen": any(x in p2.stdout.lower() for x in
                             ((B1_CASES[name][3],) if isinstance(B1_CASES[name][3], str) else B1_CASES[name][3])),
            "agg": agg,
            "nodes": sorted({x["node"] for x in runs if not x.get("retry")}),
            "retries": len([x for x in runs if x.get("retry")])}


def sc_b1(C, ov=None, tag="b1", which=tuple(B1_CASES)):
    out = {}
    if not hasattr(C, "b1_base"):
        C.b1_base = {}
    for name in which:
        remote, _, dry, _ = B1_CASES[name]
        k = name.split(".", 1)[1]
        if name not in C.b1_base:
            C.b1_base[name] = b1_run(C, name, C.base4c_ov, f"b1base_{k}")
        bs = C.b1_base[name]
        n = b1_run(C, name, ov, f"{tag}_{k}")
        ok = (n["on_rc"] == 0 and n["off_rc"] == 0 and n["skip_seen"]
              and n["train"] == C.def_train and n["hold"] == C.def_hold)
        det = (f"on rc {n['on_rc']}; off rc {n['off_rc']}; skip seen {n['skip_seen']}; "
               f"{'stubnode' if remote else 'localhost'} {n['where']}: train default {n['train'] == C.def_train} "
               f"(alt {n['train'] == C.alt_train}), holdout default {n['hold'] == C.def_hold} "
               f"(alt {n['hold'] == C.alt_hold})")
        if not dry:
            same = n["agg"] is not None and bs["agg"] is not None and \
                json.dumps(n["agg"], sort_keys=True) == json.dumps(bs["agg"], sort_keys=True)
            diff = 0
            if n["agg"] and bs["agg"]:
                diff = sum(1 for x, y in zip(n["agg"], bs["agg"]) if json.dumps(x, sort_keys=True) != json.dumps(y, sort_keys=True))
            ok = ok and same and bs["off_rc"] == 0
            det += (f"; off aggregate == baseline's {same} ({len(n['agg'] or [])} vs {len(bs['agg'] or [])} rows, "
                    f"{diff} differ); baseline off rc {bs['off_rc']}; off worker nodes {n['nodes']}, retries {n['retries']}")
            if remote:
                ok = ok and "stubnode" in n["nodes"] and n["retries"] == 0
        out[name] = (ok, det)
    return out


# ================================================================ [item 4c fix 4] Beta X-ITEM4C R3 finding 2
# Warm caches (old default bytes + .ready) on localhost and stubnode; a GOOD on run (alt CLI
# files); then the default history sources in the run dir are rewritten with NEW bytes (what
# Step 1 does, window_optimizer.py:1272-1278); then a full off run. At the baseline the on run
# leaves the sentinels, so the off preload keeps the old bytes on every node (stale, but the same
# generation on every node). The fix-3 removal made the off preload reload; a node whose reload
# is skipped (headroom) or incomplete (WATCHER-managed failed copy) kept the old bytes while the
# others took the new ones. Each gate: per node, the bytes at the off job paths equal the
# baseline's for the same sequence, both nodes hold one generation, off rc and the off aggregate
# equal the baseline's, and stubnode ran an off job with no retry (its cache was really read).
# [s43r] the two skip cases are RD gates now: the off preload compares bytes, so stubnode (stale,
# reload skipped or incomplete) is left out with a WARNING; localhost reloads. Each: localhost
# holds the new bytes, stubnode ran no job, no retry, and the off aggregate equals the baseline's
# noskip aggregate (every row scored on the new bytes). Before s43r stubnode scored its old bytes.
REFRESH_CASES = {   # gate -> (on env, off env, preload line that must show in the off stdout or None)
    "RD.refresh_remote_headroom_stale_node_left_out": ({}, {"STUB_DF_HOST": "stubnode"}, "abort: /dev/shm at 85%"),
    "RD.refresh_watcher_partial_remote_node_left_out": (
        {"WATCHER_MANAGED_RAMDISK": "1"},
        {"WATCHER_MANAGED_RAMDISK": "1", "STUB_SCP_FAIL": "holdout_history.json"}, None),
    "G0.refresh_noskip_off_equals_base": ({}, {}, None),
}


NOSKIP_REFRESH = "G0.refresh_noskip_off_equals_base"


def refresh_bytes(C):
    """NEW default history bytes (as if Step 1 had rewritten the sources)."""
    if not hasattr(C, "new_train"):
        C.new_train = json.dumps([(v + 3) % 1000 for v in json.loads(C.def_train)]).encode()
        C.new_hold = json.dumps([(v + 5) % 1000 for v in json.loads(C.def_hold)]).encode()
    return C.new_train, C.new_hold


def refresh_run(C, name, ov, tag):
    on_env, off_env, _ = REFRESH_CASES[name]
    new_t, new_h = refresh_bytes(C)
    r = tree(C, tag, ov, remote_node=True, real_preload=True, coord=COORD_RETRY)
    rc_ = r / "stubroot" / "stubnode" / "_ramdisk"
    warm_cache(ramdisk(r), r, C)
    warm_cache(rc_, r, C)
    cli = alt_cli(r, C)
    p, _ = run_shell(r, b1_env(r, **on_env), "on", cli, tag="shell_on")
    shutil.rmtree(r / "full_scoring_results", ignore_errors=True)
    if (r / "survivors_with_scores.json").exists():
        (r / "survivors_with_scores.json").unlink()
    for n, b in (("train_history.json", new_t), ("holdout_history.json", new_h)):
        (r / n).unlink()                          # a real file (t4b.place copies it); never a symlink target
        (r / n).write_bytes(b)
    p2, log2 = run_shell(r, b1_env(r, **off_env), "off", tag="shell_off")
    nodes = {}
    for host, cache in (("localhost", ramdisk(r)), ("stubnode", rc_)):
        tb, hb, where = default_job_bytes(r, cache)
        nodes[host] = (tb, hb)
    gen = lambda b, old, new: "old" if b == old else ("new" if b == new else ("absent" if b is None else "other"))
    label = {h: (gen(v[0], C.def_train, new_t), gen(v[1], C.def_hold, new_h)) for h, v in nodes.items()}
    f = r / "survivors_with_scores.json"
    agg = t4b.strip_ts(json.loads(f.read_text())) if f.is_file() else None
    runs = (log2 or {}).get("runs", [])
    pre = [l.strip() for l in p2.stdout.splitlines()
           if any(k in l.lower() for k in ("already loaded", "preloaded", "abort:", "incomplete"))]
    return {"on_rc": p.returncode, "off_rc": p2.returncode, "nodes": nodes, "label": label, "agg": agg,
            "skip_seen": (REFRESH_CASES[name][2] or "") in p2.stdout.lower(), "preload": pre,
            "out": p2.stdout,                                    # [s43r]
            "workers": sorted({x["node"] for x in runs if not x.get("retry")}),
            "retries": len([x for x in runs if x.get("retry")])}


def sc_refresh(C, ov=None, tag="rf", which=tuple(REFRESH_CASES)):
    out = {}
    if not hasattr(C, "rf_base"):
        C.rf_base = {}
    for name in which:
        k = name.split(".", 1)[1]
        if name not in C.rf_base:
            C.rf_base[name] = refresh_run(C, name, C.base4c_ov, f"rfbase_{k}")
        bs = C.rf_base[name]
        n = refresh_run(C, name, ov, f"{tag}_{k}")
        same = n["agg"] is not None and bs["agg"] is not None and \
            json.dumps(n["agg"], sort_keys=True) == json.dumps(bs["agg"], sort_keys=True)
        diff = sum(1 for x, y in zip(n["agg"] or [], bs["agg"] or [])
                   if json.dumps(x, sort_keys=True) != json.dumps(y, sort_keys=True))
        one_gen = n["nodes"]["localhost"] == n["nodes"]["stubnode"] and None not in n["nodes"]["localhost"]
        if name.startswith("RD."):                               # [s43r] stale stubnode left out
            if NOSKIP_REFRESH not in C.rf_base:
                C.rf_base[NOSKIP_REFRESH] = refresh_run(C, NOSKIP_REFRESH, C.base4c_ov, "rfbase_" + NOSKIP_REFRESH.split(".", 1)[1])
            nb = C.rf_base[NOSKIP_REFRESH]
            same_new = n["agg"] is not None and nb["agg"] is not None and \
                json.dumps(n["agg"], sort_keys=True) == json.dumps(nb["agg"], sort_keys=True)
            warn = "no jobs go to stubnode" in n["out"]
            out[name] = (n["on_rc"] == 0 and n["off_rc"] == 0 and n["skip_seen"] and warn
                         and n["label"]["localhost"] == ("new", "new") and n["workers"] == ["localhost"]
                         and n["retries"] == 0 and same_new, (
                f"on rc {n['on_rc']}; off rc {n['off_rc']}; skip seen {n['skip_seen']}; WARNING names stubnode {warn}; "
                f"job-path generation {n['label']} (baseline scored stubnode's: {bs['label']['stubnode']}, workers "
                f"{bs['workers']}); off workers {n['workers']}, retries {n['retries']}; off aggregate == baseline noskip "
                f"(all new) {same_new} ({len(n['agg'] or [])} vs {len(nb['agg'] or [])} rows)"))
            continue
        ok = (n["on_rc"] == 0 and n["off_rc"] == bs["off_rc"] == 0 and n["skip_seen"]
              and n["nodes"] == bs["nodes"] and one_gen and same
              and "stubnode" in n["workers"] and n["retries"] == 0 == bs["retries"])
        out[name] = (ok, (
            f"on rc {n['on_rc']}; off rc {n['off_rc']} (baseline {bs['off_rc']}); skip seen {n['skip_seen']}; "
            f"job-path generation (train, holdout) {n['label']} vs baseline {bs['label']}; bytes equal baseline "
            f"{n['nodes'] == bs['nodes']}; one generation on all nodes {one_gen}; off aggregate == baseline's {same} "
            f"({len(n['agg'] or [])} vs {len(bs['agg'] or [])} rows, {diff} differ); off workers {n['workers']}, "
            f"retries {n['retries']}/{bs['retries']}; preload {n['preload']} vs baseline {bs['preload']}"))
    return out


# ================================================================ [s43r] ramdisk content check
# The preload's "already loaded" was by file name (+ .ready). [s43r] it is by sha256 against the
# source files on every node (one ssh per remote); after copying it verifies again and exports the
# nodes that verified; an off run sends no jobs to the others (WARNING names them); no verified
# node, or an unverified localhost (the retry target), stops the run (ERROR). N1: the node list
# reaches a child shell. Real preload, real shell, real ScriptsCoordinator assignment (COORD_RETRY).
RD_START_REV = "d6b4235"   # pre-batch main: the Step 2-3 batch landed at 2b71e40/71fc169, so HEAD
                           # no longer is the start state's preload + Step 3 shell for the S. rows
                           # (s42a leaves both unchanged under TFM_RIG_PROFILE=config, which this
                           # harness sets)
RD_ENV_DROP = ("_RAMDISK_NODES_CACHED", "_RAMDISK_NODE_LIST", "_RAMDISK_CLUSTER_NODES",
               "_RAMDISK_VERIFIED_NODES", "_RAMDISK_DOWN_NODES", "_RAMDISK_NODES_KEY")   # [s50c C1]


def rd_stale(d, C):
    """What an earlier run left: .ready and the four names, the histories with OTHER (alt) bytes."""
    (d / "train_history.json").write_bytes(C.alt_train)
    (d / "holdout_history.json").write_bytes(C.alt_hold)
    (d / ".ready").write_text("")


def rd_off(C, ov, tag, stale=True, env_kw=None, remote=True):
    """A full off run over warm caches (default bytes), the histories made stale when `stale`."""
    r = tree(C, tag, ov, remote_node=remote, real_preload=True, coord=COORD_RETRY)
    caches = {"localhost": ramdisk(r)}
    if remote:
        caches["stubnode"] = r / "stubroot" / "stubnode" / "_ramdisk"
    for d in caches.values():
        warm_cache(d, r, C)
        if stale:
            rd_stale(d, C)
    env = b1_env(r, **(env_kw or {}))
    for k in RD_ENV_DROP:
        env.pop(k, None)
    p, log = run_shell(r, env, "off", tag="shell_off")
    f = r / "survivors_with_scores.json"
    cfgp = r / t4b.DISPATCH_CFG
    runs = (log or {}).get("runs", [])
    return {"r": r, "rc": p.returncode, "out": p.stdout,
            "agg": t4b.strip_ts(json.loads(f.read_text())) if f.is_file() else None,
            "nodes": {h: default_job_bytes(r, d)[:2] for h, d in caches.items()},
            "cfg": json.loads(cfgp.read_text()) if cfgp.is_file() else None,
            "argv": (log or {}).get("argv"), "assign": sorted((log or {}).get("assign", {})),
            "workers": sorted({x["node"] for x in runs if not x.get("retry")}),
            "retries": len([x for x in runs if x.get("retry")]), "dispatched": (r / "DISPATCHED").exists()}


def rd_gen(b, C):
    return "default" if b == (C.def_train, C.def_hold) else ("STALE" if b == (C.alt_train, C.alt_hold) else "other")


def rd_same(a, b):
    return a is not None and b is not None and json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


RD_ALL = ("ident", "stale", "copyfail", "sentinel", "local", "none", "n1")


def s81b_expected(r):
    """[s85b] the exact s81b lines of a full off shell run with no failed copy: the generator's
    binding line (job count from the run's scoring_jobs.json), then the aggregate's NPZ line."""
    n_jobs = len(json.loads((Path(r) / "scoring_jobs.json").read_text()))
    return [t4b.s81b_bind_line(n_jobs), t4b.s81b_rows_line(r)]


def sc_rd(C, ov=None, tag="rd", which=RD_ALL):
    out = {}
    if not hasattr(C, "rd_ref"):       # the correct-cache off run (current code): the reference aggregate
        C.rd_ref = rd_off(C, None, "rd_ref", stale=False)
    ref = C.rd_ref
    if "ident" in which:
        # G0: a correct cache, full off run, current code vs the start state's preload + Step 3 shell
        st = rd_off(C, C.rd_start_ov, f"{tag}_ident_start", stale=False)
        new = ref if ov is None else rd_off(C, ov, f"{tag}_ident_new", stale=False)
        # [s81b] the s81b set-aside (checked), as in G0.shell_full_off_identical: the new shell's
        # stdout carries the two s81b marker lines the start state's shell does not print
        # [s85b] the removed lines are compared with the exact expected list (finding 8). The start
        # state swaps only the shell and the preload, so it runs the current generator and prints
        # its binding line, but not the aggregate's NPZ line.
        _s81b_side = lambda t: "\n".join(l for l in t.splitlines() if "[s81b]" not in l and "[s109f ramdisk re-check]" not in l)   # noqa: E731
        so = _s81b_side(new["out"]).replace(str(new["r"]), "<R>") == \
            _s81b_side(st["out"]).replace(str(st["r"]), "<R>") \
            and t4b.s81b_lines(new["out"]) == s81b_expected(new["r"]) \
            and t4b.s81b_lines(st["out"]) == s81b_expected(st["r"])[:1]
        same = rd_same(new["agg"], st["agg"])
        out["G0.rd_correct_cache_off_identical_to_start"] = (
            new["rc"] == st["rc"] == 0 and so and same and new["argv"] == st["argv"] and new["cfg"] is None
            and new["nodes"] == st["nodes"] and new["workers"] == st["workers"] == ["localhost", "stubnode"],
            f"rc {new['rc']}/{st['rc']}; stdout equal {so}; aggregate equal {same}; coordinator argv equal "
            f"{new['argv'] == st['argv']} ({new['argv']}); dispatch file written {new['cfg'] is not None}; "
            f"workers {new['workers']}/{st['workers']}")
    if "stale" in which:
        n = rd_off(C, ov, f"{tag}_stale")
        gens = {h: rd_gen(b, C) for h, b in n["nodes"].items()}
        same = rd_same(n["agg"], ref["agg"])
        kept = "already loaded" in n["out"].lower()
        out["RD.off_stale_same_named_cache_reloaded"] = (
            n["rc"] == 0 and not kept and set(gens.values()) == {"default"} and same
            and n["workers"] == ["localhost", "stubnode"] and n["retries"] == 0,
            f"rc {n['rc']}; 'Already loaded' printed {kept}; job-path bytes after the run {gens}; "
            f"off aggregate == correct-cache aggregate {same}; workers {n['workers']}, retries {n['retries']}")
    if "copyfail" in which:
        n = rd_off(C, ov, f"{tag}_copyfail", env_kw={"STUB_SCP_FAIL": "train_history.json"})
        excl = ((n["cfg"] or {}).get("ramdisk_dispatch") or {}).get("excluded_nodes")
        hosts = [x["hostname"] for x in (n["cfg"] or {}).get("nodes", [])]
        warn = "WARNING: ramdisk copies on stubnode do not match" in n["out"]
        same = rd_same(n["agg"], ref["agg"])
        out["RD.off_node_copy_fails_gets_no_jobs"] = (
            n["rc"] == 0 and warn and excl == ["stubnode"] and hosts == ["localhost"]
            and n["assign"] == ["localhost"] and "stubnode" not in n["workers"] and same,
            f"rc {n['rc']}; WARNING names stubnode {warn}; dispatch config nodes {hosts}, excluded {excl}; "
            f"real assignment {n['assign']}; workers {n['workers']}; stubnode job-path bytes "
            f"{rd_gen(n['nodes']['stubnode'], C)}; aggregate == correct-cache {same}")
    if "sentinel" in which:
        # Beta X-ITEM4C R1 Q4: a remote whose .ready cannot go is left out before any copy
        n = rd_off(C, ov, f"{tag}_sentinel", env_kw={"STUB_SSH_FAIL": "rm -f "})
        excl = ((n["cfg"] or {}).get("ramdisk_dispatch") or {}).get("excluded_nodes")
        warn = ".ready on stubnode could not be removed" in n["out"]
        out["RD.remote_ready_not_removable_no_copy_no_jobs"] = (
            n["rc"] == 0 and warn and excl == ["stubnode"] and "stubnode" not in n["workers"]
            and rd_gen(n["nodes"]["stubnode"], C) == "STALE",
            f"rc {n['rc']}; WARNING {warn}; excluded {excl}; workers {n['workers']}; stubnode bytes "
            f"{rd_gen(n['nodes']['stubnode'], C)} (STALE = nothing copied)")
    if "local" in which:
        # localhost cannot reload (/dev/shm 85%) and holds stale bytes; stubnode reloads fine
        n = rd_off(C, ov, f"{tag}_local", env_kw={"STUB_DF_LOCAL": "1"})
        err = "[ERROR] ramdisk preload: localhost copies not verified" in n["out"]
        out["RD.localhost_unverified_stops"] = (
            n["rc"] != 0 and err and not n["dispatched"],
            f"rc {n['rc']}; ERROR {err}; dispatched {n['dispatched']}; "
            f"WARNING names localhost {'copies on localhost do not match' in n['out']}")
    if "none" in which:
        # the real preload alone, stubnode the only node, its history copies failing
        r = tree(C, f"{tag}_none", ov, remote_node=True, real_preload=True, coord=COORD)
        cfg = json.loads((r / "distributed_config.json").read_text())
        cfg["nodes"] = [x for x in cfg["nodes"] if x["hostname"] == "stubnode"]
        (r / "distributed_config.json").write_text(json.dumps(cfg))
        env = exec_stubs(r, scp_fail="history")
        for k in RD_ENV_DROP:
            env.pop(k, None)
        p = subprocess.run(["bash", "-c", "export RAMDISK_STEP_ID=3; source ./ramdisk_preload.sh && preload_ramdisk "
                            "bidirectional_survivors_binary.npz optimal_scorer_config.json train_history.json "
                            "holdout_history.json; echo PRELOAD_RC=$?"], cwd=r, capture_output=True, text=True, env=env)
        (r / "preload_none.txt").write_text(p.stdout + "\n--- stderr\n" + p.stderr)
        out["RD.no_node_verified_stops"] = (
            "PRELOAD_RC=1" in p.stdout and "[ERROR] ramdisk preload: no node holds verified copies" in p.stdout,
            f"{[l for l in p.stdout.splitlines() if any(k in l for k in ('PRELOAD_RC', 'ERROR', 'WARNING', 'complete'))]}")
    if "n1" in which:
        r = tree(C, f"{tag}_n1", ov, remote_node=True, real_preload=True, coord=COORD)
        env = env0()
        for k in RD_ENV_DROP:
            env.pop(k, None)
        show = 'source ./ramdisk_preload.sh >/dev/null && echo "NODES=${CLUSTER_NODES[*]}"'
        p1 = subprocess.run(["bash", "-c", f"source ./ramdisk_preload.sh >/dev/null && bash -c '{show}'"],
                            cwd=r, capture_output=True, text=True, env=env)
        p2 = subprocess.run(["bash", "-c", show], cwd=r, capture_output=True, text=True,
                            env=dict(env, _RAMDISK_NODES_CACHED="1"))
        want = "NODES=localhost stubnode"
        out["RD.n1_child_shell_keeps_node_list"] = (
            p1.stdout.strip() == want and p2.stdout.strip() == want,
            f"child of a sourcing shell {p1.stdout.strip()!r}; flag set, list absent {p2.stdout.strip()!r}")
    return out


RD_NEW_CHECK = '''    if [ "$node" = "localhost" ]; then
        got=$(cd "$RAMDISK_DIR" 2>/dev/null && [ -f .ready ] && sha256sum -- "${names[@]}" 2>/dev/null)
    else
        got=$(ssh "$node" "cd $RAMDISK_DIR && [ -f .ready ] && sha256sum -- ${names[*]}" 2>/dev/null)
    fi
    [ -n "$want" ] && [ "$got" = "$want" ]'''
RD_OLD_CHECK = '''    if [ "$node" = "localhost" ]; then [ -f "$RAMDISK_SENTINEL" ] || return 1
    else ssh "$node" "[ -f $RAMDISK_SENTINEL ]" 2>/dev/null || return 1; fi
    for f in "${files[@]}"; do
        local bname=$(basename "$f")
        if [ "$node" = "localhost" ]; then
            [ ! -f "$RAMDISK_DIR/$bname" ] && return 1
        else
            ssh "$node" "[ ! -f $RAMDISK_DIR/$bname ]" 2>/dev/null && return 1
        fi
    done
    return 0'''


def rd_mutants():
    """[s43r] one change each: (id, file, [(old, new)], target gate, scenario keys)."""
    P, S = "ramdisk_preload.sh", "run_step3_full_scoring.sh"
    return [
        ("RD_name_only_check_restored", P, [(RD_NEW_CHECK, RD_OLD_CHECK)],
         "RD.off_stale_same_named_cache_reloaded", ("stale",)),
        ("RD_no_post_copy_verify", P,
         [('            _ramdisk_mark "$NODE" "${files[@]}"\n        fi\n    done',
           '            _RAMDISK_VERIFIED_NODES="$_RAMDISK_VERIFIED_NODES $NODE"\n        fi\n    done')],
         "RD.off_node_copy_fails_gets_no_jobs", ("copyfail",)),
        ("RD_off_dispatch_ignores_unverified", S,
         [('elif [[ "${_RAMDISK_DOWN_NODES:-}" =~ [^[:space:]] ]]; then\n    # [s43r] off:',
           'elif false; then\n    # [s43r] off:')],
         "RD.off_node_copy_fails_gets_no_jobs", ("copyfail",)),
        ("RD_ready_removal_unchecked", P,
         [('            if ! ssh "$NODE" "rm -f $RAMDISK_SENTINEL" 2>/dev/null; then',
           '            if false; then')],
         "RD.remote_ready_not_removable_no_copy_no_jobs", ("sentinel",)),
        ("RD_localhost_unverified_allowed", P,
         [('    if [[ " $_RAMDISK_DOWN_NODES " == *" localhost "* ]]; then', '    if false; then')],
         "RD.localhost_unverified_stops", ("local",)),
        ("RD_none_verified_allowed", P,
         [('    if [ -z "${_RAMDISK_VERIFIED_NODES// /}" ]; then', '    if false; then')],
         "RD.no_node_verified_stops", ("none",)),
        ("RD_N1_array_name_restored", P,
         [("CLUSTER_NODES=(${_RAMDISK_NODE_LIST})", "CLUSTER_NODES=(${_RAMDISK_CLUSTER_NODES})")],
         "RD.n1_child_shell_keeps_node_list", ("n1",)),
        ("RD_N1_no_reresolve_on_empty_list", P,
         [('elif [ -z "${_RAMDISK_NODES_CACHED:-}" ] || [ -z "${_RAMDISK_NODE_LIST:-}" ]; then',
           'elif [ -z "${_RAMDISK_NODES_CACHED:-}" ]; then')],
         "RD.n1_child_shell_keeps_node_list", ("n1",)),
    ]


def run_rd(C, only_gates):
    """[s43r] RD gates; S. rows (each non-G0 RD gate red at the start state); RD mutants."""
    for k, v in sc_rd(C).items():
        gate(k, *v)
    if only_gates:
        return
    for k, (ok, det) in sc_rd(C, C.rd_start_ov, "rdst", RD_ALL[1:]).items():
        BASES.append({"gate": k, "red_on_start": not ok, "detail": det[:300]})
        gate(f"S.{k} red at the start state ({RD_START_REV} preload + Step 3 shell)", not ok, det)
    for i, (mid, rel, pairs, target, keys) in enumerate(rd_mutants()):
        ov = mutate(rel, pairs)
        if ov is None:
            MUTANTS.append({"mutant": mid, "target": target, "status": "PENDING (old text not found once)"})
            gate(f"M.{mid}", False, f"PENDING: old text not found exactly once in {rel}")
            continue
        try:
            ok, det = sc_rd(C, ov, f"mrd{i:02d}", keys)[target]
        except Exception as e:                            # noqa: BLE001
            ok, det = False, f"scenario raised {type(e).__name__}: {e}"
        MUTANTS.append({"mutant": mid, "file": rel, "target": target, "killed": not ok, "detail": det[:300]})
        gate(f"M.{mid} -> {target}", not ok, f"{'KILLED' if not ok else 'SURVIVED'}: {det}")


LAYOUT_UNIT = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import utils.step2_config as s2
h = {"train_history_sha256": "a" * 64, "holdout_history_sha256": "b" * 64}
sub = s2.on_history_subdir(h)
def job(tp, hp):
    return {"job_id": "j", "args": ["--train-history", tp, "--holdout-history", hp], **h}
res = {}
good = [job(f"/dev/shm/prng/step3/{sub}/t.json", f"/dev/shm/prng/step3/{sub}/h.json")]
res["good"] = s2.on_history_layout(good)
for name, jobs in (("default_path", [job("/dev/shm/prng/step3/t.json", "/dev/shm/prng/step3/h.json")]),
                   ("other_key", [job(f"/dev/shm/prng/step3/{s2.ON_HISTORY_DIR}/{'c' * 64}_{'b' * 64}/t.json",
                                      f"/dev/shm/prng/step3/{sub}/h.json")]),
                   ("mixed_jobs", good + [job(f"/dev/shm/prng/step3/{sub}/t2.json", f"/dev/shm/prng/step3/{sub}/h.json")])):
    try:
        s2.on_history_layout(jobs)
        res[name] = "accepted"
    except s2.Step2ConfigError as e:
        res[name] = "refused: " + str(e)[:120]
print(json.dumps(res))
"""


def sc_onloc(C, ov=None, tag="ol", which=("read", "layout")):
    """[item 4c fix 3] the on jobs read exactly the CLI bytes, from the on-only dir, on localhost
    and on a remote (its own cache); the default names keep the default bytes; and the shell's
    layout check refuses jobs that name another dir."""
    out = {}
    if "read" in which:
        r = tree(C, f"{tag}_read", ov, remote_node=True, real_preload=True, coord=COORD_RETRY)
        rc_ = r / "stubroot" / "stubnode" / "_ramdisk"
        warm_cache(ramdisk(r), r, C)
        warm_cache(rc_, r, C)
        cli = alt_cli(r, C)
        p, log = run_shell(r, exec_stubs(r), "on", cli, tag="shell_on")
        want = {"train_history_sha256": sha_b(C.alt_train), "holdout_history_sha256": sha_b(C.alt_hold)}
        sub = f"{ON_DIR}/{want['train_history_sha256']}_{want['holdout_history_sha256']}"
        jobs = t4b.jobs_of(r) or []
        paths_ok = bool(jobs) and all(
            j["args"][j["args"].index(f) + 1] == f"{SHM}{sub}/{n}"
            for j in jobs for f, n in (("--train-history", "train_history.json"),
                                       ("--holdout-history", "holdout_history.json")))
        rd = lambda f: sha_b(f.read_bytes()) if f.is_file() else None
        on_ok = all(rd(c / sub / "train_history.json") == want["train_history_sha256"]
                    and rd(c / sub / "holdout_history.json") == want["holdout_history_sha256"]
                    for c in (ramdisk(r), rc_))
        def_ok = all(rd(c / "train_history.json") == sha_b(C.def_train)
                     and rd(c / "holdout_history.json") == sha_b(C.def_hold) for c in (ramdisk(r), rc_))
        runs = (log or {}).get("runs", [])
        nodes = sorted({x["node"] for x in runs})
        runs_ok = bool(runs) and all(x["rc"] == 0 and x["output"] and not x.get("retry") for x in runs) \
            and nodes == ["localhost", "stubnode"]
        rs = [x for v in t4b.result_rows(r).values() for x in v]
        rows_ok = bool(rs) and all((x.get("metadata") or {}).get(HIST_KEY) == want for x in rs)
        sc = json.loads((r / SIDECAR).read_text()) if (r / SIDECAR).is_file() else {}
        rec_ok = sc.get("train_history_sha256") == want["train_history_sha256"] and \
            sc.get("holdout_history_sha256") == want["holdout_history_sha256"]
        out["G2.on_jobs_read_on_only_dir"] = (
            p.returncode == 0 and paths_ok and on_ok and def_ok and runs_ok and rows_ok and rec_ok,
            f"rc {p.returncode}; job paths = {SHM}{ON_DIR}/<train sha>_<holdout sha>/<name> {paths_ok}; "
            f"on-only dir sha256 = CLI (localhost, stubnode) {on_ok}; default names keep default bytes {def_ok}; "
            f"worker runs {[(x['node'], x['job_id'], x['rc'], bool(x.get('retry'))) for x in runs]}; "
            f"rows bound to CLI hashes {rows_ok}; record hashes {rec_ok}")
    if "layout" in which:
        r = tree(C, f"{tag}_layout", ov)
        p = subprocess.run([sys.executable, "-B", "-c", LAYOUT_UNIT, str(r)], capture_output=True, text=True,
                           env=env0(), cwd=r)
        try:
            res = json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            res = {}
        good = res.get("good") or {}
        out["G1.on_layout_refuses_other_dirs"] = (
            p.returncode == 0 and good.get("train") == "t.json" and good.get("holdout") == "h.json"
            and all(str(res.get(k, "")).startswith("refused") for k in ("default_path", "other_key", "mixed_jobs")),
            f"rc {p.returncode}; {json.dumps(res)[:400]} {p.stderr[-200:]}")
    return out


PUBLISH_UNIT = r"""
import json, os, sys
from pathlib import Path
tree, work = sys.argv[1:3]
sys.path.insert(0, tree)
import utils.step2_config as s2
w = Path(work)
sv = w / "survivors_with_scores.json"
sv.write_text("[]")
pend = s2.pending_path_for(sv)
pend.write_text(json.dumps({"aggregate_sha256": s2.sha256_file(sv)}))
def boom(*a, **k):
    raise OSError("stub: rename failed")
os.replace = boom
try:
    s2.publish_step3_record(sv)
    raised = False
except OSError:
    raised = True
print(json.dumps({"raised": raised, "final": s2.sidecar_path_for(sv).exists(),
                  "pending": pend.exists(), "listing": sorted(p.name for p in w.iterdir())}))
"""


def sc_p6(C, ov=None, tag="p6", which=("p6fail", "marked", "atomic")):
    """[item 4c fix 2, F2] the record is published only after Phase 6 passes, atomically, with
    step3_result; Step 5 on refuses a record without it."""
    out = {}
    if "p6fail" in which:
        good = good_result(C, "es")
        r = tree(C, f"{tag}_p6fail", ov, real_preload=True, coord=COORD_ERRROW)
        if good:                                         # the old pair, as fix 1's gates
            (r / "survivors_with_scores.json").write_bytes(good[0])
            (r / SIDECAR).write_bytes(good[1])
        p, log = run_shell(r, stubs(r), "on", tag="shell_p6fail")
        pend = r / (SIDECAR + ".pending")
        gone = not (r / SIDECAR).exists() and not pend.exists()
        d = C.T / f"{tag}_p6fail_s5"
        p5, _ = run_step5(r, d, r / "survivors_with_scores.json")
        ok5, det5 = refused_stale(p5, d, r / "survivors_with_scores.json")
        p5_ok = p.returncode != 0 and "AGGREGATION COMPLETE" in p.stdout and "VALIDATION FAILED" in p.stdout
        out["G2.phase6_refusal_publishes_no_record"] = (
            bool(good) and p5_ok and gone and ok5,
            f"old pair present {bool(good)}; malformed row {(log or {}).get('malformed_row')}; shell rc {p.returncode}; "
            f"Phase 5 passed {'AGGREGATION COMPLETE' in p.stdout}; Phase 6 refused {'VALIDATION FAILED' in p.stdout}; "
            f"record absent {not (r / SIDECAR).exists()}, pending absent {not pend.exists()}; Step 5: {det5}")
    if "marked" in which:
        r = tree(C, f"{tag}_marked", ov, real_preload=True, coord=COORD)
        p, _ = run_shell(r, stubs(r), "on", tag="shell_marked")
        sc = json.loads((r / SIDECAR).read_text()) if (r / SIDECAR).is_file() else {}
        res = sc.get("step3_result") or {}
        sv = r / "survivors_with_scores.json"
        stray = sorted(x.name for x in r.iterdir() if ".step2_binding.json" in x.name and x.name != SIDECAR)
        ok = (p.returncode == 0 and res.get("status") == "validated"
              and sv.is_file() and res.get("aggregate_sha256") == sha_f(sv) == sc.get("aggregate_sha256")
              and res.get("aggregate_file") == str(sv.resolve())
              and res.get("record_file") == str((r / SIDECAR).resolve())
              and res.get("scoring_jobs_sha256") == sha_f(r / "scoring_jobs.json")
              and str(res.get("results_dir", "")).startswith("full_scoring_results/")
              and res.get("train_history_sha256") == sha_b(C.def_train)
              and res.get("holdout_history_sha256") == sha_b(C.def_hold)
              and not stray and "published after Phase 6" in p.stdout)
        out["G2.record_published_validated_with_paths"] = (
            ok, f"rc {p.returncode}; step3_result {json.dumps(res, sort_keys=True)[:300]}; stray {stray}")
        # the same record without step3_result (as a record written before Phase 6 ran)
        nd = C.T / f"{tag}_unval"
        nd.mkdir()
        if sv.is_file():
            shutil.copyfile(sv, nd / "survivors_with_scores.json")
        bare = {k: v for k, v in sc.items() if k != "step3_result"}
        (nd / SIDECAR).write_text(json.dumps(bare, indent=2, sort_keys=True))
        d = C.T / f"{tag}_unval_s5"
        p5, _ = run_step5(r, d, nd / "survivors_with_scores.json")
        ok5, det5 = refused(p5, d, "not validated")
        out["G2.step5_refuses_unvalidated_record"] = (bool(sc) and ok5, det5)
    if "atomic" in which:
        r = tree(C, f"{tag}_atomic", ov)
        w = C.T / f"{tag}_atomic_w"
        w.mkdir()
        q = subprocess.run([sys.executable, "-B", "-c", PUBLISH_UNIT, str(r), str(w)],
                           capture_output=True, text=True, env=env0())
        (w.parent / f"{tag}_atomic.txt").write_text(f"rc {q.returncode}\n{q.stdout}\n{q.stderr}")
        try:
            got = json.loads(q.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            got = {}
        out["G2.publish_rename_failure_leaves_no_record"] = (
            q.returncode == 0 and got.get("raised") is True and got.get("final") is False
            and got.get("pending") is True
            and got.get("listing") == ["survivors_with_scores.json", SIDECAR + ".pending"],
            f"rc {q.returncode}; {got or q.stderr.strip()[-200:]}")
    return out


# [item 4c fix 1, B2] compare-models driver: the parent main() runs in-process for real; every
# child command is recorded; the lightgbm child runs for real (others are recorded, rc 0, not run,
# to save time). mode 'pass': as given; 'refuse': the lightgbm child's --step3-binding pair is
# dropped before it runs (a child refused after the parent passed); 'offfail': off, the lightgbm
# child returns rc 1 unrun, the others rc 0 unrun ([B136 s337a] was every child rc 1: with B136 a
# code fault in every family exits 1 by ruling, owner 2026-12-12 06:44, which would hide the item 4c
# off-path check; one failed child keeps the parent's exit at the base's 0 unless item 4c's check
# wrongly runs under off). Writes the result JSON to argv[6].
CMP_DRIVER = r"""
import importlib.util, json, os, subprocess, sys
tree, surv, rec, lot, work, mode, res = sys.argv[1:8]
os.chdir(work)
sys.path.insert(0, tree)
script = os.path.join(tree, "meta_prediction_optimizer_anti_overfit.py")
spec = importlib.util.spec_from_file_location("mpo_cmp", script)
mpo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mpo)
real_run = subprocess.run
CHILD = []
def wrapped(cmd, *a, **kw):
    if isinstance(cmd, list) and script in cmd and "--model-type" in cmd:
        m = cmd[cmd.index("--model-type") + 1]
        b = cmd[cmd.index("--step3-binding") + 1] if "--step3-binding" in cmd else None
        ent = {"model": m, "step3_binding": b}
        if mode == "offfail":
            ent["rc"] = 1 if m == "lightgbm" else "not run"
            CHILD.append(ent)
            return subprocess.CompletedProcess(cmd, 1 if m == "lightgbm" else 0)
        if m != "lightgbm":
            ent["rc"] = "not run"
            CHILD.append(ent)
            return subprocess.CompletedProcess(cmd, 0)
        c = list(cmd)
        if mode == "refuse" and "--step3-binding" in c:
            i = c.index("--step3-binding")
            c = c[:i] + c[i + 2:]
        e = dict(kw.get("env") or os.environ, PYTHONPATH=tree)
        p = real_run(c, cwd=work, capture_output=True, text=True, env=e, timeout=1200)
        open(os.path.join(work, "child_lightgbm.txt"), "w").write(
            f"argv {c}\nrc {p.returncode}\n{p.stdout}\n--- stderr\n{p.stderr}")
        ent["rc"] = p.returncode
        ent["refusal"] = [l[:240] for l in (p.stdout + p.stderr).splitlines() if "refused" in l.lower()][-1:]
        side = os.path.join(work, "models", "reinforcement", "best_model.meta.json")
        if os.path.isfile(side):
            ent["record"] = ((json.load(open(side)).get("data_context") or {}).get("step2") or {}).get("step3_binding_record")
        CHILD.append(ent)
        return subprocess.CompletedProcess(c, p.returncode)
    return real_run(cmd, *a, **kw)
subprocess.run = wrapped
argv = [script, "--survivors", surv, "--lottery-data", lot, "--trials", "1", "--compare-models",
        "--study-name", "item4c_cmp", "--storage", "sqlite:///" + os.path.join(work, "optuna.db")]
if mode != "offfail":
    argv += ["--step2-apply", "on", "--step2-config", os.path.join(tree, "optimal_scorer_config.json"),
             "--step3-binding", rec]
sys.argv = argv
try:
    rc = mpo.main() or 0
except SystemExit as ex:
    rc = ex.code if isinstance(ex.code, int) else 1
except Exception as ex:
    rc = f"raised {type(ex).__name__}: {ex}"
subprocess.run = real_run
open(res, "w").write(json.dumps({"parent_rc": rc, "children": CHILD}))
"""


def run_compare(r, d, survivors, rec, lot, mode):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "holdout_history.json").write_text(json.dumps(list(range(60))))  # [R1-6] holdout file Step 5 reads (cwd d)
    drv = d / "driver_compare.py.txt"
    drv.write_text(CMP_DRIVER)
    res = d / "result.json"
    p = subprocess.run([sys.executable, "-B", str(drv), str(r), str(survivors), str(rec), str(lot), str(d), mode, str(res)],
                       cwd=d, capture_output=True, text=True, timeout=2400,
                       env=env0(S88_FORCE_LGBM_CPU="1", PYTHONPATH=str(r)))
    (d / "cli.txt").write_text(f"rc {p.returncode}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}")
    return p, (json.loads(res.read_text()) if res.is_file() else {"parent_rc": f"driver rc {p.returncode}", "children": []})


def sc_compare(C, ov=None, tag="cm", which=("pass", "refuse")):
    """[item 4c fix 1, B2, closes G-2] Step 5 --compare-models (WATCHER route) with the record
    moved away from --survivors and named by --step3-binding."""
    out = {}
    good = good_result(C, "es")
    r = tree(C, f"{tag}_tree", ov)
    inp, recd = C.T / f"{tag}_in", C.T / f"{tag}_rec"
    inp.mkdir()
    recd.mkdir()
    surv, rec = inp / "survivors_with_scores.json", recd / "step3_record.json"
    if good:
        surv.write_bytes(good[0])
        rec.write_bytes(good[1])
    lot = inp / "lottery.json"
    lot.write_text(json.dumps(list(range(300))))
    nobeside = not (inp / SIDECAR).exists()
    if "pass" in which:
        p, res = run_compare(r, C.T / f"{tag}_pass", surv, rec, lot, "pass")
        ch = res.get("children", [])
        lg = [c for c in ch if c["model"] == "lightgbm"]
        ok = (bool(good) and nobeside and res.get("parent_rc") == 0 and len(ch) == 4
              and all(c.get("step3_binding") == str(rec) for c in ch)
              and bool(lg) and lg[0].get("rc") == 0 and lg[0].get("record") == str(rec))
        out["G2.compare_children_get_step3_binding"] = (
            ok, f"record beside survivors {not nobeside}; parent rc {res.get('parent_rc')}; children "
                f"{[(c['model'], c.get('step3_binding') == str(rec), c.get('rc')) for c in ch]}; lightgbm "
                f"recorded {lg[0].get('record') if lg else None}; {lg[0].get('refusal') if lg else ''}")
    if "refuse" in which:
        p, res = run_compare(r, C.T / f"{tag}_refuse", surv, rec, lot, "refuse")
        ch = res.get("children", [])
        lg = [c for c in ch if c["model"] == "lightgbm"]
        low = (p.stdout + p.stderr).lower()
        ok = (bool(good) and bool(lg) and lg[0].get("rc") not in (0, None, "not run")
              and res.get("parent_rc") not in (0, None) and "compare-models child refused" in low
              and not (C.T / f"{tag}_refuse" / "models" / "reinforcement" / "best_model.meta.json").exists())
        out["G2.compare_refused_child_fails_parent"] = (
            ok, f"lightgbm child rc {lg[0].get('rc') if lg else None} {lg[0].get('refusal') if lg else ''}; "
                f"parent rc {res.get('parent_rc')}")
    return out


def sc_compare_off(C, ov=None, tag="cmo"):
    """[item 4c fix 1] off: a failed child leaves the compare parent's exit as base (0). [B136 s337a] one child
    fails (CMP_DRIVER 'offfail'), not all four: every family failing is B136's exit 1 by ruling."""
    good = good_result(C, "es")
    res_by = {}
    for k, o in (("new", ov), ("base", C.base4c_ov)):
        r = tree(C, f"{tag}_{k}_tree", o)
        inp = C.T / f"{tag}_{k}_in"
        inp.mkdir()
        if good:  # off rows carry no Step 2 stamp (an off run refuses stamped rows, item 4 fix B1)
            rows = json.loads(good[0])
            for x in rows:
                md = x.get("metadata") or {}
                for key in [k for k in md if k.startswith("step2")]:
                    md.pop(key)
            (inp / "survivors_with_scores.json").write_text(json.dumps(rows))
        (inp / "lottery.json").write_text(json.dumps(list(range(300))))
        p, res = run_compare(r, C.T / f"{tag}_{k}", inp / "survivors_with_scores.json", inp / "none.json",
                             inp / "lottery.json", "offfail")
        res_by[k] = res
    n, b = res_by["new"], res_by["base"]
    return {"G0.compare_off_child_fail_rc_unchanged": (
        bool(good) and n.get("parent_rc") == b.get("parent_rc") == 0 and len(n.get("children", [])) == 4
        and all(c.get("step3_binding") is None for c in n.get("children", [])),
        f"parent rc new {n.get('parent_rc')} base {b.get('parent_rc')}; children {len(n.get('children', []))}")}


def mask(t, r, d):
    return [re.sub(r"[0-9]+", "N", l) for l in t.replace(str(d), "<D>").replace(str(r), "<R>").splitlines()]


def dc_core(side):
    dc = json.loads(json.dumps((side or {}).get("data_context") or {}))
    for k in list(dc):
        if "time" in k or k.endswith("_at"):
            dc.pop(k)
    # [hash policy B4, 2026-12-02] data_context.lottery_data is new; the baseline never writes it
    # (gated in tests/test_hash_policy_b1_b6.py, B4)
    dc.pop("lottery_data", None)
    # [R1-6, 2026-12-05] data_context.holdout_data (the --holdout-history file) is new; the base never writes it (gated in tests/test_r16_holdout_window.py)
    dc.pop("holdout_data", None)
    # [grading fix 6, d1dfa3f] data_context.training_input is new (--record-training-input,
    # default on); the 12751d0 baseline never writes it
    dc.pop("training_input", None)
    src = dict(dc.get("survivor_source") or {})
    src.pop("file_path", None)
    dc["survivor_source"] = src
    return dc


def sc_off(C, ov=None, tag="off"):
    """G0.*: off vs --baseline-rev. Generator jobs+chunks+stdout, worker rows, aggregate bytes,
    shell --dry-run (t4b.sc_off with this base); a full off shell run through the real preload
    and the run stub (stdout, rows, aggregate bytes, ramdisk listing); Step 5 off (rc,
    data_context, feature_schema, masked stdout/stderr)."""
    save = C.base_ov
    C.base_ov = C.base4c_ov
    try:
        out = t4b.sc_off(C, ov, tag)
    finally:
        C.base_ov = save
    # full off shell run, new vs base
    trees = {}
    for k, o in (("new", ov), ("base", C.base4c_ov)):
        r = tree(C, f"{tag}_sh_{k}", o, real_preload=True, coord=COORD)
        p, log = run_shell(r, stubs(r), "off", tag="shell_off")
        trees[k] = (r, p, log)
    (rn, pn, ln), (rb, pb, lb) = trees["new"], trees["base"]

    def s81b_side(text):
        """[s81b] a stdout capture with the s81b marker lines removed (presence checked here)."""
        return "\n".join(l for l in text.splitlines() if "[s81b]" not in l and "[s109f ramdisk re-check]" not in l)
    # [s85b] the removed lines are compared with the exact expected list (finding 8)
    so = s81b_side(pn.stdout.replace(str(rn), "<R>")) == s81b_side(pb.stdout.replace(str(rb), "<R>")) \
        and t4b.s81b_lines(pn.stdout) == s81b_expected(rn) and t4b.s81b_lines(pb.stdout) == [] \
        and pn.stderr.replace(str(rn), "<R>") == pb.stderr.replace(str(rb), "<R>")
    rown = {k: t4b.strip_ts(v) for k, v in t4b.result_rows(rn).items()}
    rowb = {k: t4b.strip_ts(v) for k, v in t4b.result_rows(rb).items()}
    ra = bool(rown) and json.dumps(rown, sort_keys=True) == json.dumps(rowb, sort_keys=True)
    fn, fb = rn / "survivors_with_scores.json", rb / "survivors_with_scores.json"
    sa = fn.is_file() and fb.is_file() and \
        json.dumps(t4b.strip_ts(json.loads(fn.read_text())), sort_keys=True) == \
        json.dumps(t4b.strip_ts(json.loads(fb.read_text())), sort_keys=True)

    def listing(r):
        d = ramdisk(r)
        return sorted((p.name, p.read_bytes() if p.is_file() else None) for p in d.iterdir()) if d.is_dir() else None
    la = listing(rn) == listing(rb) and listing(rn) is not None
    out["G0.shell_full_off_identical"] = (
        pn.returncode == pb.returncode == 0 and so and ra and sa and la and not (rn / SIDECAR).exists(),
        f"rc {pn.returncode}/{pb.returncode}; stdout+stderr equal {so}; rows equal {ra}; aggregate equal {sa}; "
        f"ramdisk files equal {la}")
    # Step 5 off on the off aggregate, new vs base
    s5in = C.T / f"{tag}_s5in"
    s5in.mkdir()
    if fn.is_file():
        shutil.copyfile(fn, s5in / "survivors_with_scores.json")
    dn5, db5 = C.T / f"{tag}_s5_new", C.T / f"{tag}_s5_base"
    pn5, sn = run_step5(rn, dn5, s5in / "survivors_with_scores.json", mode="off")
    pb5, sb = run_step5(rb, db5, s5in / "survivors_with_scores.json", mode="off")
    eq = sn is not None and sb is not None and dc_core(sn) == dc_core(sb) and \
        sn.get("feature_schema") == sb.get("feature_schema") and "step2" not in (sn.get("data_context") or {})
    lg = mask(pn5.stdout, rn, dn5) == mask(pb5.stdout, rb, db5) and mask(pn5.stderr, rn, dn5) == mask(pb5.stderr, rb, db5)
    out["G0.step5_off_identical"] = (pn5.returncode == pb5.returncode == 0 and eq and lg,
                                     f"rc {pn5.returncode}/{pb5.returncode}; data_context+feature_schema equal {eq}; "
                                     f"stdout/stderr equal (digits masked) {lg}")
    return out


# ================================================================ main
def base_overrides(rev):
    ov = {}
    for f in CHANGED:
        p = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:{f}"], capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(f"git show {rev}:{f} failed: {p.stderr.strip()}")
        ov[f] = p.stdout
    return ov


def mutate(rel, pairs):
    src = (REPO / rel).read_text()
    for old, new in pairs:
        if src.count(old) != 1:
            return None
        src = src.replace(old, new)
    return {rel: src}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "logs" / "test_item4c_history_binding" / "run"))
    ap.add_argument("--baseline-rev", default=BASELINE_REV)
    ap.add_argument("--only-gates", action="store_true")
    ap.add_argument("--rd-only", action="store_true",
                    help="[s43r] only the ramdisk content-check gates (RD., G0.rd_*), their S. rows and mutants")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--fix1-src", default=None,
                    help="[item 4c fix 2] a tree holding the five files with fix 1 and without fix 2 "
                         "(the copy Beta reviewed in X-ITEM4C R1); the fix-2 gates must be red there (F. rows)")
    ap.add_argument("--fix2-src", default=None,
                    help="[item 4c fix 3] a tree holding the five files with fix 2 and without fix 3 "
                         "(_land_item4c_v2, attacked by s12t); the fix-3 gates must be red there (F2. rows)")
    ap.add_argument("--fix3-src", default=None,
                    help="[item 4c fix 4] a tree holding the five files with fix 3 and without fix 4 "
                         "(_land_item4c_v3, Beta X-ITEM4C R3); the fix-4 gates must be red there (F3. rows)")
    ap.add_argument("--prefix-src", default=None,
                    help="[item 4c fix 1] a tree holding the five files as they were before fix 1 "
                         "(s12m item 4c); the fix-1 gates must be red there (R. rows)")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if not str(out).startswith(str(REPO / "logs") + "/"):
        raise SystemExit(f"--out must be under {REPO / 'logs'}")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t0 = time.time()
    status0 = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True).stdout
    shm0 = t4b.shm_listing()

    C = Ctx()
    t4b.C_GLOBAL = C
    C.T = out / "t"
    C.T.mkdir()
    C.fx = out / "fx"
    t4b.make_fixtures(C.fx)
    make_alt(C)
    C.params = json.loads(t4b.FX_CONFIG.read_text())
    space = t4b.recording_space()
    C.pins = {g: t4b.make_pin(C.params, sha_f(C.fx / f"{g}.npz"), space, f"item4c_{g}") for g in ("A", "B")}
    C.base4c_ov = base_overrides(a.baseline_rev)
    C.base_ov = C.base4c_ov
    C.rd_start_ov = {f: subprocess.run(["git", "-C", str(REPO), "show", f"{RD_START_REV}:{f}"], capture_output=True,
                                       text=True, check=True).stdout
                     for f in ("ramdisk_preload.sh", "run_step3_full_scoring.sh")}     # [s43r]
    gate("P0.baseline_has_4b_not_4c",
         all(TRAIN_ARG not in C.base4c_ov[f] for f in CHANGED) and "--chunk-sha256" in C.base4c_ov["full_scoring_worker.py"],
         f"{a.baseline_rev}: item 4b present, no {TRAIN_ARG}")

    SCEN = {} if a.rd_only else {"gen": sc_gen, "worker": sc_worker, "agg": sc_aggregate, "s5": sc_step5, "shell": sc_shell,
            "early": sc_early, "cmp": sc_compare,        # [item 4c fix 1] early, cmp
            "p6": sc_p6, "cache": sc_cache,              # [item 4c fix 2] F2, F3
            "onloc": sc_onloc}                           # [item 4c fix 3]
    gate_of = {}
    for key, fn in SCEN.items():
        for k, v in fn(C).items():
            gate(k, *v)
            gate_of[k] = key
    for k, v in ({} if a.rd_only else sc_off(C)).items():
        gate(k, *v)
    for k, v in ({} if a.rd_only else {**sc_keep(C), **sc_compare_off(C)}).items():   # [item 4c fix 1]
        gate(k, *v)
    for k, v in ({} if a.rd_only else sc_b1(C)).items():         # [item 4c fix 3] attack s12t B-1
        gate(k, *v)
    for k, v in ({} if a.rd_only else sc_refresh(C)).items():    # [item 4c fix 4] Beta R3 finding 2
        gate(k, *v)
    run_rd(C, a.only_gates)                                      # [s43r] ramdisk content check

    if a.prefix_src and not a.only_gates:
        # [item 4c fix 1] each fix-1 gate must be red on the code before fix 1
        pre = Path(a.prefix_src).resolve()
        pre_ov = {f: (pre / f).read_text() for f in CHANGED}
        gate("P1.prefix_src_is_4c_without_fix1",
             TRAIN_ARG in pre_ov["full_scoring_worker.py"] and "_I4C_APPLY" not in pre_ov["run_step3_full_scoring.sh"]
             and "'step3_binding': getattr" not in pre_ov["meta_prediction_optimizer_anti_overfit.py"],
             f"{pre}: item 4c present, fix 1 absent")
        for key in ("early", "cmp"):
            try:
                res = SCEN[key](C, pre_ov, f"pre_{key}")
            except Exception as e:                            # noqa: BLE001
                res = {k: (False, f"scenario raised {type(e).__name__}: {e}") for k, g in gate_of.items() if g == key}
            for k, (ok, det) in res.items():
                BASES.append({"gate": k, "red_on_prefix": not ok, "detail": det[:300]})
                gate(f"R.{k} red before fix 1", not ok, det)

    if a.fix1_src and not a.only_gates:
        # [item 4c fix 2] each fix-2 gate must be red on the code with fix 1 (Beta reviewed it)
        f1 = Path(a.fix1_src).resolve()
        f1_ov = {f: (f1 / f).read_text() for f in CHANGED}
        gate("P2.fix1_src_is_fix1_without_fix2",
             "_I4C_APPLY" in f1_ov["run_step3_full_scoring.sh"]
             and "PUBLISH_EOF" not in f1_ov["run_step3_full_scoring.sh"]
             and "publish_step3_record" not in f1_ov["utils/step2_config.py"],
             f"{f1}: fix 1 present, fix 2 absent")
        for key in ("p6", "cache"):
            try:
                res = SCEN[key](C, f1_ov, f"f1_{key}")
            except Exception as e:                            # noqa: BLE001
                res = {k: (False, f"scenario raised {type(e).__name__}: {e}") for k, g in gate_of.items() if g == key}
            for k, (ok, det) in res.items():
                BASES.append({"gate": k, "red_on_fix1": not ok, "detail": det[:300]})
                gate(f"F.{k} red on fix 1", not ok, det)

    if a.fix2_src and not a.only_gates:
        # [item 4c fix 3] the B-1 gates and the on-only-dir gates must be red on fix 2
        f2 = Path(a.fix2_src).resolve()
        f2_ov = {f: (f2 / f).read_text() for f in CHANGED}
        gate("P3.fix2_src_is_fix2_without_fix3",
             "PUBLISH_EOF" in f2_ov["run_step3_full_scoring.sh"]
             and "publish_step3_record" in f2_ov["utils/step2_config.py"]
             and "on_history_subdir" not in f2_ov["utils/step2_config.py"]
             and "STEP2_HIST_SUB" not in f2_ov["run_step3_full_scoring.sh"],
             f"{f2}: fix 2 present, fix 3 absent")
        for key, fn in (("b1", sc_b1), ("onloc", sc_onloc)):
            try:
                res = fn(C, f2_ov, f"f2_{key}")
            except Exception as e:                            # noqa: BLE001
                names = list(B1_CASES) if key == "b1" else [k for k, g in gate_of.items() if g == key]
                res = {k: (False, f"scenario raised {type(e).__name__}: {e}") for k in names}
            for k, (ok, det) in res.items():
                BASES.append({"gate": k, "red_on_fix2": not ok, "detail": det[:300]})
                gate(f"F2.{k} red on fix 2", not ok, det)

    if a.fix3_src and not a.only_gates:
        # [item 4c fix 4] the refresh gates and the sentinel-unchanged gates must be red on fix 3
        f3 = Path(a.fix3_src).resolve()
        f3_ov = {f: (f3 / f).read_text() for f in CHANGED}
        gate("P4.fix3_src_is_fix3_without_fix4",
             "STEP2_HIST_SUB" in f3_ov["run_step3_full_scoring.sh"]
             and "on_history_subdir" in f3_ov["utils/step2_config.py"]
             and 'if ! rm -f "$RAMDISK_DIR/.ready"; then' in f3_ov["run_step3_full_scoring.sh"]
             and 'rm -f ${RAMDISK_DIR}/.ready' in f3_ov["run_step3_full_scoring.sh"],
             f"{f3}: fix 3 present, both .ready removals present (fix 4 absent)")
        for key, fn in (("refresh", lambda ov, t: sc_refresh(C, ov, t)),
                        ("shell", lambda ov, t: sc_shell(C, ov, t, ("stale",))),
                        ("cache", lambda ov, t: sc_cache(C, ov, t))):
            try:
                res = fn(f3_ov, f"f3_{key}")
            except Exception as e:                            # noqa: BLE001
                names = {"refresh": list(REFRESH_CASES), "shell": ["G1.stale_default_ramdisk_not_read"],
                         "cache": ["G1.partial_local_copy_then_off_gets_defaults",
                                   "G1.remote_history_fail_then_off_gets_defaults"]}[key]
                res = {k: (False, f"scenario raised {type(e).__name__}: {e}") for k in names}
            for k, (ok, det) in res.items():
                BASES.append({"gate": k, "red_on_fix3": not ok, "detail": det[:300]})
                gate(f"F3.{k} red on fix 3", not ok, det)

    if not a.only_gates and not a.rd_only:
        # each non-G0 gate must be red on the current code (the five files at the baseline)
        for key, fn in SCEN.items():
            try:
                res = fn(C, C.base4c_ov, f"base_{key}")
            except Exception as e:                            # noqa: BLE001
                res = {k: (False, f"scenario raised {type(e).__name__}: {e}") for k, g in gate_of.items() if g == key}
            for k, (ok, det) in res.items():
                BASES.append({"gate": k, "red_on_base": not ok, "detail": det[:300]})
                gate(f"B.{k} red at {a.baseline_rev}", not ok, det)

        W, G, S, U, M = ("full_scoring_worker.py", "generate_step3_scoring_jobs.py", "run_step3_full_scoring.sh",
                         "utils/step2_config.py", "meta_prediction_optimizer_anti_overfit.py")
        # [item 4c fix 4] put a fix-3 .ready removal back (localhost / remote), as in _land_item4c_v3
        RM_LOCAL = [("    mkdir -p \"$RAMDISK_DIR\"\n    # [item 4c fix 4; Beta",
                     "    mkdir -p \"$RAMDISK_DIR\"\n    rm -f \"$RAMDISK_DIR/.ready\"\n    # [item 4c fix 4; Beta")]
        RM_REMOTE = [("        # [item 4c fix 4] the node's default cache and .ready are left alone (see localhost above).\n",
                      "        ssh ${REMOTE_USER}@${NODE} \"rm -f ${RAMDISK_DIR}/.ready\" 2>/dev/null || true\n")]
        MUT = [
            ("CM_gen_no_history_bind", G,
             [("            hs = bind_history(jobs, args.train_history, args.holdout_history)\n",
               "            hs = {'train_history_sha256': '', 'holdout_history_sha256': ''}\n")],
             "G1.gen_binds_history", lambda ov, t: sc_gen(C, ov, t)),
            ("CM_gen_missing_unchecked", U,
             [("        if not p or not Path(p).is_file():\n            raise Step2ConfigError(f\"{which} history {p!r} missing",
               "        if False:\n            raise Step2ConfigError(f\"{which} history {p!r} missing")],
             "G1.gen_refuses_missing_holdout", lambda ov, t: sc_gen(C, ov, t)),
            ("CM_gen_no_basename_check", U,
             [("    if Path(train_path).name == Path(holdout_path).name and \\\n",
               "    if False and \\\n")],
             "G1.gen_refuses_basename_clash", lambda ov, t: sc_gen(C, ov, t)),
            ("CM_worker_train_unchecked", W,
             [("                \"train\": read_verified_history(args.train_history,\n",
               "                \"train\": (lambda p, h, w: open(p, 'rb').read())(args.train_history,\n")],
             "G1.worker_refuses_wrong_train", lambda ov, t: sc_worker(C, ov, t)),
            ("CM_worker_train_unchecked_remote", W,
             [("                \"train\": read_verified_history(args.train_history,\n",
               "                \"train\": (lambda p, h, w: open(p, 'rb').read())(args.train_history,\n")],
             "G1.remote_stale_history_refused_retry_rescores", lambda ov, t: sc_shell(C, ov, t, ("retry",))),
            ("CM_worker_holdout_unchecked", W,
             [("                \"holdout\": read_verified_history(args.holdout_history,\n",
               "                \"holdout\": (lambda p, h, w: open(p, 'rb').read())(args.holdout_history,\n")],
             "G1.worker_refuses_wrong_holdout", lambda ov, t: sc_worker(C, ov, t)),
            ("CM_worker_history_optional", W,
             [("    if step2_delivery is not None or args.train_history_sha256 is not None \\\n"
               "            or args.holdout_history_sha256 is not None:\n",
               "    if args.train_history_sha256 is not None and args.holdout_history_sha256 is not None:\n")],
             "G1.worker_refuses_missing_hash", lambda ov, t: sc_worker(C, ov, t)),
            ("CM_worker_half_bound_ok", W,
             [("            if step2_delivery is None:\n                raise Step2ConfigError(\"--train-history-sha256/",
               "            if False:\n                raise Step2ConfigError(\"--train-history-sha256/")],
             "G1.worker_refuses_half_bound_history", lambda ov, t: sc_worker(C, ov, t)),
            ("CM_worker_no_history_stamp", W,
             [("                r['metadata'][HISTORY_KEY] = dict(step2_history)\n",
               "                pass\n")],
             "G2.rows_carry_history", lambda ov, t: sc_worker(C, ov, t)),
            ("CM_worker_history_ungated", W,
             [("    if step2_delivery is not None or args.train_history_sha256 is not None \\\n",
               "    if True or args.train_history_sha256 is not None \\\n")],
             "G0.worker_off_identical", lambda ov, t: sc_off(C, ov, t)),
            ("CM_agg_train_unchecked", U,
             [("    if got != want[\"train_history_sha256\"]:\n", "    if False:\n")],
             "G1.aggregate_refuses_train_mismatch", lambda ov, t: sc_aggregate(C, ov, t)),
            ("CM_agg_rows_unchecked", U,
             [("            if rec != want:\n                raise Step2ConfigError(f\"{j.get('job_id')}: row seed \"\n",
               "            if False:\n                raise Step2ConfigError(f\"{j.get('job_id')}: row seed \"\n")],
             "G1.aggregate_refuses_rows_other_holdout", lambda ov, t: sc_aggregate(C, ov, t)),
            ("CM_agg_sidecar_no_history", S,
             [("        _step2_summary.update(check_aggregate_history(_step2_jobs, results_dir, _step2_train_bytes))\n",
               "        check_aggregate_history(_step2_jobs, results_dir, _step2_train_bytes)\n")],
             "G2.sidecar_records_history", lambda ov, t: sc_aggregate(C, ov, t)),
            ("CM_s5_no_history_compare", U,
             [("        if side.get(field) != rows_h[field]:\n", "        if False:\n")],
             "G2.step5_refuses_other_holdout_same_pin_chunks",
             lambda ov, t: sc_step5(C, ov, t, ("other_holdout",))),
            ("CM_s5_no_one_value", U,
             [("            if len(seen[field]) > 1:\n", "            if False:\n")],
             "G2.step5_refuses_two_holdouts", lambda ov, t: sc_step5(C, ov, t, ("two_holdouts",))),
            ("CM_s5_no_aggregate_sha", U,
             [("    if not _is_hex64(side.get(\"aggregate_sha256\")) or got != side.get(\"aggregate_sha256\"):\n",
               "    if False:\n")],
             "G2.step5_refuses_not_current_aggregate", lambda ov, t: sc_step5(C, ov, t, ("not_current",))),
            ("CM_s5_ignores_explicit_record", M,
             [("step3_binding or sidecar_path_for(survivors_path)", "sidecar_path_for(survivors_path)")],
             "G2.step5_reads_explicit_record", lambda ov, t: sc_step5(C, ov, t, ("explicit",))),
            ("CM_s5_no_record", M,
             [("    rec.update(handoff)", "    pass  # ")],
             "G3.step5_matching_passes_records", lambda ov, t: sc_step5(C, ov, t, ("match",))),
            ("CM_shell_no_reload", S,
             [("if [[ \"$STEP2_APPLY\" == \"on\" ]]; then\n    if [[ -z \"${RAMDISK_DIR:-}\" ]]; then\n",
               "if false; then\n    if [[ -z \"${RAMDISK_DIR:-}\" ]]; then\n")],
             "G1.stale_default_ramdisk_not_read", lambda ov, t: sc_shell(C, ov, t, ("stale",))),
            ("CM_shell_copy_fail_ignored", S,
             [("        echo \"ERROR: [item 4c] history copy to localhost $RAMDISK_DIR failed; stopping before dispatch\"\n"
               "        exit 3\n", "        true\n")],
             "G1.localhost_copy_fail_stops", lambda ov, t: sc_shell(C, ov, t, ("localfail",))),
            ("CM_shell_no_local_verify", S,
             [("    if ! \"$PYTHON_LOCAL\" -c \"\nimport json, sys\n", "    if false && ! \"$PYTHON_LOCAL\" -c \"\nimport json, sys\n")],
             "G1.localhost_copy_unverified_stops", lambda ov, t: sc_shell(C, ov, t, ("unverified",))),
            ("CM_shell_remote_fail_ignored", S,
             [("        if ! scp -q \"$TRAIN_HISTORY\" \"$HOLDOUT_HISTORY\" ${REMOTE_USER}@${NODE}:${RAMDISK_DIR}/${STEP2_HIST_SUB}/; then\n",
               "        if scp -q \"$TRAIN_HISTORY\" \"$HOLDOUT_HISTORY\" ${REMOTE_USER}@${NODE}:${RAMDISK_DIR}/${STEP2_HIST_SUB}/; false; then\n")],
             "G1.history_transfer_fail_drops_node", lambda ov, t: sc_shell(C, ov, t, ("remote",))),
            ("CM_shell_keeps_old_record", S,
             [("    rm -f survivors_with_scores.step2_binding.json\n", "    true\n")],
             "G1.refused_step3_leaves_no_record", lambda ov, t: sc_shell(C, ov, t, ("norecord",))),
            ("CM_shell_reload_off_too", S,
             [("if [[ \"$STEP2_APPLY\" == \"on\" ]]; then\n    if [[ -z \"${RAMDISK_DIR:-}\" ]]; then\n",
               "if true; then\n    if [[ -z \"${RAMDISK_DIR:-}\" ]]; then\n")],
             "G0.shell_full_off_identical", lambda ov, t: sc_off(C, ov, t)),
            # [item 4c fix 1] B1: the record line back after the preload (= the code before fix 1)
            *[(f"CM_shell_record_after_preload_{k}", S,
               [("if [[ \"$_I4C_APPLY\" == \"on\" && \"$_I4C_DRY\" != \"true\" ]]; then\n"
                 "    rm -f survivors_with_scores.step2_binding.json\n"
                 "    rm -f survivors_with_scores.step2_binding.json.pending     # [item 4c fix 2, F2] an unpublished one\n"
                 "fi\n", ""),
                ("# [item 4c] on (not --dry-run): the last run's binding record was removed at the top of this\n",
                 "if [[ \"$STEP2_APPLY\" == \"on\" && \"$DRY_RUN\" != \"true\" ]]; then\n"
                 "    rm -f survivors_with_scores.step2_binding.json\nfi\n"
                 "# [item 4c] on (not --dry-run): the last run's binding record was removed at the top of this\n")],
               g, (lambda kk: (lambda ov, t: sc_early(C, ov, t, (kk,))))(k)) for k, g in EARLY.items()],
            ("CM_shell_prescan_misses_on", S,
             [('            _I4C_APPLY="${_I4C_ARGS[$((_I4C_N + 1))]:-}"\n', '            _I4C_APPLY="off"\n')],
             "G1.preload_missing_source_leaves_no_record", lambda ov, t: sc_early(C, ov, t, ("preload_missing",))),
            ("CM_shell_prescan_ignores_dry_run", S,
             [("            _I4C_DRY=true\n", "            _I4C_DRY=false\n")],
             "K.dry_run_on_keeps_old_record", lambda ov, t: sc_keep(C, ov, t)),
            ("CM_shell_prescan_removes_off_too", S,
             [('if [[ "$_I4C_APPLY" == "on" && "$_I4C_DRY" != "true" ]]; then\n',
               'if [[ "$_I4C_DRY" != "true" ]]; then\n')],
             "K.off_stop_keeps_old_record", lambda ov, t: sc_keep(C, ov, t)),
            # [item 4c fix 1] B2
            ("CM_cmp_child_no_step3_binding", M,
             [('                cmd.extend(["--step3-binding", str(args_dict["step3_binding"])])\n',
               "                pass\n")],
             "G2.compare_children_get_step3_binding", lambda ov, t: sc_compare(C, ov, t, ("pass",))),
            ("CM_cmp_args_no_step3_binding", M,
             [("            'step3_binding': getattr(args, 'step3_binding', None),", "            'step3_binding_x': None,")],
             "G2.compare_children_get_step3_binding", lambda ov, t: sc_compare(C, ov, t, ("pass",))),
            ("CM_cmp_child_fail_ignored", M,
             [("        if _i4c_failed:\n", "        if False:\n")],
             "G2.compare_refused_child_fails_parent", lambda ov, t: sc_compare(C, ov, t, ("refuse",))),
            # [item 4c fix 2] F2
            ("CM_p5_publishes_record", S,
             [("    _side = pending_path_for(output_file)\n",
               "    _side = output_file.with_name(output_file.stem + '.step2_binding.json')\n")],
             "G2.phase6_refusal_publishes_no_record", lambda ov, t: sc_p6(C, ov, t, ("p6fail",))),
            ("CM_publish_ignores_p6_rc", S,
             [("if [[ $_I4C_P6_RC -ne 0 ]]; then\n", "if false; then\n")],
             "G2.phase6_refusal_publishes_no_record", lambda ov, t: sc_p6(C, ov, t, ("p6fail",))),
            ("CM_publish_no_status", U,
             [('        "status": STEP3_VALIDATED,\n', '        "status": None,\n')],
             "G2.record_published_validated_with_paths", lambda ov, t: sc_p6(C, ov, t, ("marked",))),
            ("CM_s5_no_validated_check", U,
             [("    if not isinstance(res, dict) or res.get(\"status\") != STEP3_VALIDATED \\\n"
               "            or res.get(\"aggregate_sha256\") != side.get(\"aggregate_sha256\"):\n",
               "    if False:\n")],
             "G2.step5_refuses_unvalidated_record", lambda ov, t: sc_p6(C, ov, t, ("marked",))),
            ("CM_publish_not_atomic", U,
             [("        with open(tmp, \"wb\") as f:\n", "        with open(final, \"wb\") as f:\n")],
             "G2.publish_rename_failure_leaves_no_record", lambda ov, t: sc_p6(C, ov, t, ("atomic",))),
            # [item 4c fix 2] F3 -- [item 4c fix 4] CM_local_sentinel_after_copy,
            # CM_remote_sentinel_after_copy and CM_remote_inval_fail_ignored are retired with the
            # removals they moved; the re-aimed mutants below put a removal back.
            # [item 4c fix 4] Beta X-ITEM4C R3 finding 2: a .ready removal reinstated
            *[(mid, S, pairs, g, fn) for mid, pairs, g, fn in (
                ("CM_ready_rm_local_back_stale", RM_LOCAL, "G1.stale_default_ramdisk_not_read",
                 lambda ov, t: sc_shell(C, ov, t, ("stale",))),
                ("CM_ready_rm_local_back_partial", RM_LOCAL, "G1.partial_local_copy_then_off_gets_defaults",
                 lambda ov, t: sc_cache(C, ov, t, ("local",))),
                ("CM_ready_rm_remote_back_fail", RM_REMOTE, "G1.remote_history_fail_then_off_gets_defaults",
                 lambda ov, t: sc_cache(C, ov, t, ("remote",))),
                # [s43r] re-aimed: with the content check a removed .ready only costs a reload, so the
                # refresh gates no longer see it; the gates that check the sentinel itself do
                # [s57f W-3] attack s54x: three of the s43r re-aims were exact duplicates of the three
                # mutants above. The headroom and WATCHER mutants now target their named scenario:
                # a good on run, then an off run whose preload skips a reload (85% headroom) or gets
                # an incomplete remote copy (WATCHER-managed), the G0.b1_* gates. With the removal
                # back, that node's .ready is gone, so the skipped/failed node no longer verifies:
                # localhost stops the off run (ERROR), stubnode is left out. Both are red on those
                # gates. CM_ready_rm_local_back_watcher is REMOVED (no longer counted): no WATCHER-
                # partial scenario exists for localhost (an incomplete localhost copy stops the
                # preload whatever .ready says, ramdisk_preload.sh "INCOMPLETE" + return 1), and its
                # old target duplicated CM_ready_rm_local_back_partial.
                ("CM_ready_rm_local_back_headroom", RM_LOCAL, "G0.b1_local_headroom_full_off_equals_base",
                 lambda ov, t: sc_b1(C, ov, t, ("G0.b1_local_headroom_full_off_equals_base",))),
                ("CM_ready_rm_both_back_headroom", RM_LOCAL + RM_REMOTE, "G0.b1_remote_headroom_off_reads_defaults",
                 lambda ov, t: sc_b1(C, ov, t, ("G0.b1_remote_headroom_off_reads_defaults",))),
                ("CM_ready_rm_remote_back_watcher", RM_REMOTE, "G0.b1_watcher_partial_remote_off_reads_defaults",
                 lambda ov, t: sc_b1(C, ov, t, ("G0.b1_watcher_partial_remote_off_reads_defaults",))),
                ("CM_ready_rm_both_back_noskip", RM_LOCAL + RM_REMOTE, "G1.stale_default_ramdisk_not_read",
                 lambda ov, t: sc_shell(C, ov, t, ("stale",))))],
            # [item 4c fix 3] attack s12t B-1: an on run that also writes the default names
            ("CM_on_local_also_default_names", S,
             [("            || ! cp \"$HOLDOUT_HISTORY\" \"$STEP2_HIST_DIR/$(basename \"$HOLDOUT_HISTORY\")\"; then\n",
               "            || ! cp \"$HOLDOUT_HISTORY\" \"$STEP2_HIST_DIR/$(basename \"$HOLDOUT_HISTORY\")\" "
               "|| ! cp \"$TRAIN_HISTORY\" \"$RAMDISK_DIR/$(basename \"$TRAIN_HISTORY\")\" "
               "|| ! cp \"$HOLDOUT_HISTORY\" \"$RAMDISK_DIR/$(basename \"$HOLDOUT_HISTORY\")\"; then\n")],
             "G0.b1_local_headroom_full_off_equals_base",
             lambda ov, t: sc_b1(C, ov, t, ("G0.b1_local_headroom_full_off_equals_base",))),
            ("CM_on_local_also_default_names_dry", S,
             [("            || ! cp \"$HOLDOUT_HISTORY\" \"$STEP2_HIST_DIR/$(basename \"$HOLDOUT_HISTORY\")\"; then\n",
               "            || ! cp \"$HOLDOUT_HISTORY\" \"$STEP2_HIST_DIR/$(basename \"$HOLDOUT_HISTORY\")\" "
               "|| ! cp \"$TRAIN_HISTORY\" \"$RAMDISK_DIR/$(basename \"$TRAIN_HISTORY\")\"; then\n")],
             "G0.b1_local_headroom_dryrun_off_reads_defaults",
             lambda ov, t: sc_b1(C, ov, t, ("G0.b1_local_headroom_dryrun_off_reads_defaults",))),
            *[(f"CM_on_remote_also_default_names_{k}", S,
               [("${REMOTE_USER}@${NODE}:${RAMDISK_DIR}/${STEP2_HIST_SUB}/; then\n",
                 "${REMOTE_USER}@${NODE}:${RAMDISK_DIR}/${STEP2_HIST_SUB}/ "
                 "|| ! scp -q \"$TRAIN_HISTORY\" \"$HOLDOUT_HISTORY\" ${REMOTE_USER}@${NODE}:${RAMDISK_DIR}/; then\n")],
               g, (lambda gg: (lambda ov, t: sc_b1(C, ov, t, (gg,))))(g))
              for k, g in (("headroom", "G0.b1_remote_headroom_off_reads_defaults"),
                           ("watcher", "G0.b1_watcher_partial_remote_off_reads_defaults"))],
            ("CM_gen_no_on_subdir", U,
             [("            a[i] = str(p.parent / sub / p.name)\n", "            a[i] = str(p)\n")],
             # the shell runs the generator; a symlinked generator imports utils/ from REPO
             # (Python resolves the script's symlink for sys.path[0]), so the generator is put
             # into the tree as a real file for this utils/ mutant to reach it
             "G2.on_jobs_read_on_only_dir",
             lambda ov, t: sc_onloc(C, {**ov, G: (REPO / G).read_text()}, t, ("read",))),
            ("CM_remote_hist_to_cache_root", S,
             [("${REMOTE_USER}@${NODE}:${RAMDISK_DIR}/${STEP2_HIST_SUB}/; then\n",
               "${REMOTE_USER}@${NODE}:${RAMDISK_DIR}/; then\n")],
             "G2.on_jobs_read_on_only_dir", lambda ov, t: sc_onloc(C, ov, t, ("read",))),
            ("CM_layout_dir_unchecked", U,
             [("            if p.parent.name != sub.split(\"/\", 1)[1] or p.parent.parent.name != ON_HISTORY_DIR:\n",
               "            if False:\n")],
             "G1.on_layout_refuses_other_dirs", lambda ov, t: sc_onloc(C, ov, t, ("layout",))),
            ("CM_cmp_fail_check_off_too", M,
             [('    if args_dict.get("step2_apply") == "on":\n        _i4c_failed', "    if True:\n        _i4c_failed")],
             "G0.compare_off_child_fail_rc_unchanged", lambda ov, t: sc_compare_off(C, ov, t)),
        ]
        for i, (mid, rel, pairs, target, fn) in enumerate(MUT):
            ov = mutate(rel, pairs)
            if ov is None:
                MUTANTS.append({"mutant": mid, "target": target, "status": "PENDING (old text not found once)"})
                gate(f"M.{mid}", False, f"PENDING: old text not found exactly once in {rel}")
                continue
            try:
                ok, det = fn(ov, f"m{i:02d}_{mid}")[target]
            except Exception as e:                            # noqa: BLE001
                ok, det = False, f"scenario raised {type(e).__name__}: {e}"
            killed = not ok
            MUTANTS.append({"mutant": mid, "file": rel, "target": target, "killed": killed, "detail": det[:300]})
            gate(f"M.{mid} -> {target}", killed, f"{'KILLED' if killed else 'SURVIVED'}: {det}")

    status1 = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True).stdout
    gate("Z.worktree_unchanged", status0 == status1, "git status --porcelain equal before/after")
    shm1 = t4b.shm_listing()
    gate("Z.dev_shm_prng_unchanged", shm0 == shm1, f"/dev/shm/prng listing before == after")
    npy = [str(p) for p in (REPO / "data").rglob("*.py")] if (REPO / "data").exists() else []
    gate("Z.no_py_under_data", not npy, f"{len(npy)} .py under data/")

    gates = [r for r in RESULTS if not r["gate"].startswith(("M.", "B."))]
    summary = {"gates_pass": sum(r["ok"] for r in gates), "gates": len(gates),
               "base_red": sum(b.get("red_on_base", b.get("red_on_prefix", b.get("red_on_fix1",
                                     b.get("red_on_fix2", b.get("red_on_fix3", b.get("red_on_start", False))))))
                               for b in BASES),
               "base_rows": len(BASES),
               "mutants_killed": sum(1 for m in MUTANTS if m.get("killed")), "mutants": len(MUTANTS),
               "seconds": round(time.time() - t0)}
    (out / "results.json").write_text(json.dumps({"summary": summary, "results": RESULTS,
                                                  "base": BASES, "mutants": MUTANTS}, indent=1))
    print(f"SUMMARY gates {summary['gates_pass']}/{summary['gates']} red-on-base {summary['base_red']}/"
          f"{summary['base_rows']} mutants {summary['mutants_killed']}/{summary['mutants']} in "
          f"{summary['seconds']} s", flush=True)
    if not a.keep:
        shutil.rmtree(C.T, ignore_errors=True)
    return 0 if all(r["ok"] for r in RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
