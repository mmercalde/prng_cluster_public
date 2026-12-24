#!/usr/bin/env python3
"""tests/test_step3_history_guard.py -- Step 3's history guard, default mode (one-dataset repair,
piece R3; s203a, s209a, s245a, s249a, s255a, s277a). Plan: docs/drafts/one_dataset_b2_20261210/PLAN_s199a.md section 3.1, T4.

In default mode every job names /dev/shm/prng/step3/<file name>, and that copy is filled from the
default-named files of the working folder. Histories given from another folder never reached a
worker, and nothing said so. The guard exits 3 before the preload: no ssh, no scp, no job.

REAL here: run_step3_full_scoring.sh end to end, ramdisk_preload.sh (only RAMDISK_BASE is pointed at
the run tree), generate_step3_scoring_jobs.py, full_scoring_worker.py main() on CPU reading the
ramdisk copies, the aggregate and the validation. STUBBED: ssh and scp (the rig answers nothing, so
the preload drops it) and the job executor (tests/test_step3_stale_chunk_repro.py COORD_STUB).
Synthetic draws only; no GPU, no rig, nothing written to /dev/shm.

    python3 -B -m pytest -q tests/test_step3_history_guard.py
Any mismatch after the first check ends the run failed (exit 3), "pinned" (histories given from another
folder) or default (the folder's own files; owner ruling 2026-12-11 07:10: "yes to ... failing
default-mode runs on a mismatch"). Until then default only warned; the tests that held that were turned
round and each says so. Every ERROR line holds one "What to do:" sentence (same ruling).
BASE (the script before the guard) is read with `git show da96766:run_step3_full_scoring.sh`.
"""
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

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO))
import test_step3_stale_chunk_repro as R                     # noqa: E402  (tree, stubs, real worker child)

SCRIPT = "run_step3_full_scoring.sh"
BASE_REV = "da96766"
DEFAULTS = ("train_history.json", "holdout_history.json")
GUARD = "[one-dataset guard]"
NPZ_NAME, CFG_NAME = "bidirectional_survivors_binary.npz", "optimal_scorer_config.json"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def live():
    return (REPO / SCRIPT).read_text()


def base():
    return subprocess.run(["git", "show", f"{BASE_REV}:{SCRIPT}"], cwd=REPO, check=True,
                          capture_output=True, text=True).stdout


def tree(tmp, script):
    run = Path(tmp) / "run"
    pre = (REPO / "ramdisk_preload.sh").read_text()
    line = 'RAMDISK_BASE="/dev/shm/prng"'
    assert pre.count(line) == 1
    old, new = "x.replace(SHM, str(run) + '/')", "x.replace(SHM, str(run) + '/_ramdisk/step3/')"
    assert R.COORD_STUB.count(old) == 1           # jobs read the RAMDISK copies, as on a node
    # the per-job runner records the sha256 of the two histories the worker opens
    coord = R.COORD_STUB.replace(old, new).replace(
        "    sp = run / f'coord_{tag}.spec.json'",
        "    import hashlib\n"
        "    (run / 'WORKER_OPENED.json').write_text(json.dumps([hashlib.sha256(Path(args[args.index(f)"
        " + 1]).read_bytes()).hexdigest() if Path(args[args.index(f) + 1]).is_file() else None"
        " for f in ('--train-history', '--holdout-history')]))\n"
        "    sp = run / f'coord_{tag}.spec.json'")
    # the jobs per node, as the real manifest has them (test_the_real_manifest_counts_jobs_per_node)
    man = "'output_dir': str(local_rd)}"
    assert coord.count(man) == 1
    coord = coord.replace(man, man[:-1] + ", 'nodes': {n.hostname: {'jobs': len(assign.get(n.hostname, []))} "
                                          "for n in sc.nodes}}")
    # [s297a; attack s293a A1; owner 2026-12-11 20:29] the stand-in makes its results folder the way the real
    # coordinator now does: through the real claim_run_dir (exist_ok=False), refused with an ERROR line and rc 2
    # (scripts_coordinator.py main()) before any job when it is already there. The stand-in keeps one fixed name
    # (R.RUN_NAME), so a second start in one tree is exactly the same-name collision the real run id now avoids.
    mk = "local_rd.mkdir(parents=True, exist_ok=True)"
    assert coord.count(mk) == 1
    # [B137] the re-score call (--continue-manifest) works in the folder the first call claimed
    coord = coord.replace(mk, "if '--continue-manifest' not in a:\n  try:\n    rc.claim_run_dir(local_rd)\n"
                              "  except rc.RunDirExistsError as e:\n    print(f'ERROR: {e}', flush=True)\n    sys.exit(2)")
    R.build_tree(run, {SCRIPT: script, "scripts_coordinator.py": coord,
                       "ramdisk_preload.sh": pre.replace(line, f'RAMDISK_BASE="{run}/_ramdisk"')})
    R.place_inputs(run)
    (run / CFG_NAME).write_text("{}")
    (run / NPZ_NAME).write_bytes(b"synthetic, only copied by the preload")
    return run


def go(run, train=DEFAULTS[0], holdout=DEFAULTS[1], *extra, **env):
    argv = ["bash", SCRIPT, "--chunk-size", "3", "--survivors", "survivors_input.json",
            "--train-history", str(train), "--holdout-history", str(holdout), *extra]
    return subprocess.run(argv, cwd=run, capture_output=True, text=True, timeout=600,
                          env=dict(R.shell_env(run, 0), **env))


def given(run, train=None, holdout=None, names=DEFAULTS):
    """A cycle folder beside the run, as the loop makes it; None = the default file's bytes."""
    d = run.parent / "cyc"
    d.mkdir()
    for name, b, default in zip(names, (train, holdout), DEFAULTS):
        (d / name).write_bytes((run / default).read_bytes() if b is None else b)
    return d / names[0], d / names[1]


OTHER = json.dumps(list(range(300)), indent=2).encode()


def calls(run):
    f = run / "stub_calls.txt"
    return f.read_text() if f.exists() else ""


def sent_nothing(run):
    """No ssh, no scp, no ramdisk copy, no job, no chunk, no output."""
    return calls(run) == "" and not any((run / n).exists() for n in (
        "_ramdisk", "scoring_jobs.json", "DISPATCHED", "scoring_chunks", "survivors_with_scores.json"))


def check_refuses(script, tmp, which, *extra):
    run = tree(tmp, script)
    t, h = given(run, train=OTHER if which == "train" else None,
                 holdout=OTHER if which == "holdout" else None)
    p = go(run, t, h, *extra)
    assert p.returncode == 3, f"rc {p.returncode}\n{p.stdout[-1500:]}"
    lines = [ln for ln in (p.stdout + p.stderr).splitlines() if GUARD in ln]
    assert len(lines) == 1, lines
    bad, default = (t, DEFAULTS[0]) if which == "train" else (h, DEFAULTS[1])
    said(lines[0])
    for want in ("ERROR", str(bad), default, sha(OTHER), sha((run / default).read_bytes())):
        assert want in lines[0], f"{want} not in {lines[0]}"
    assert sent_nothing(run), "a job was generated or sent"


def check_refuses_train(script, tmp):
    check_refuses(script, tmp, "train")


def check_refuses_holdout(script, tmp):
    check_refuses(script, tmp, "holdout")


def check_refuses_dry_run(script, tmp):
    check_refuses(script, tmp, "holdout", "--dry-run")


def check_refuses_missing_holdout(script, tmp):
    run = tree(tmp, script)
    p = go(run, DEFAULTS[0], run.parent / "nowhere" / DEFAULTS[1])
    assert p.returncode == 3 and GUARD in p.stdout and sent_nothing(run), p.stdout[-1500:]


def check_refuses_missing_everywhere(script, tmp):
    """The default holdout file itself is gone: given and default hash the same ("missing")."""
    run = tree(tmp, script)
    (run / DEFAULTS[1]).unlink()
    p = go(run)
    assert p.returncode == 3 and GUARD in p.stdout and sent_nothing(run), p.stdout[-1500:]


def check_refuses_other_file_name(script, tmp):
    """Same bytes, another file name: the job would name a ramdisk file no node has."""
    for i, names in enumerate((("train_v2.json", DEFAULTS[1]), (DEFAULTS[0], "holdout_v2.json"))):
        (Path(tmp) / str(i)).mkdir()
        run = tree(Path(tmp) / str(i), script)
        t, h = given(run, names=names)
        p = go(run, t, h)
        assert p.returncode == 3 and GUARD in p.stdout and sent_nothing(run), p.stdout[-1500:]


def check_last_argument_wins(script, tmp):
    """The guard reads the arguments itself; it must read them as the script does (last one wins)."""
    run = tree(tmp, script)
    t, h = given(run, train=OTHER)
    p = go(run, DEFAULTS[0], DEFAULTS[1], "--train-history", str(t))
    assert p.returncode == 3 and str(t) in p.stdout and sent_nothing(run), p.stdout[-1500:]
    p = go(run, t, DEFAULTS[1], "--train-history", DEFAULTS[0], "--dry-run")
    assert p.returncode == 0, p.stdout[-1500:]


def check_changed_after_the_start(script, tmp):
    """A default file replaced after the guard and before the preload copies it: the copies verify
    against the new file, so only the second check can see it. No job is generated."""
    run = tree(tmp, script)
    with open(run / "ramdisk_preload.sh", "a") as f:             # runs when the script sources it
        f.write("\necho '[1, 2, 3, 4, 5]' > holdout_history.json\n")
    p = go(run)
    assert p.returncode == 3 and GUARD in p.stdout, p.stdout[-1500:]
    assert not any((run / n).exists() for n in ("scoring_jobs.json", "DISPATCHED"))


MERGED = "survivors_with_scores.json"


def errors(p):
    return [x for x in (p.stdout + p.stderr).splitlines() if x.startswith("ERROR: " + GUARD)]


def said(line):
    """(what happened, what to do) of one ERROR line. WATCHER's alert keeps TELEGRAM_REASON_LINE_CHARS
    characters of a line and TELEGRAM_REASON_LINES lines: both parts must be inside."""
    from agents.watcher_agent import step_reason_lines
    cut, = step_reason_lines(line)
    assert cut.count(" What to do: ") == cut.count(" Details: ") == 1, cut
    what, todo = cut[len("ERROR: " + GUARD) + 1:].split(" Details: ")[0].split(" What to do: ")
    assert todo.endswith(".") and todo.count(". ") == 0 and "start Step 3 again" in todo, todo
    return what.removeprefix("Step 3 FAILED, nothing merged: "), todo


def ends_failed(run, p, n=1):
    """Exit 3 with n ERROR lines of the guard (one per reason), each saying what to do; no "passed", and
    no result file, old or new."""
    text = p.stdout + p.stderr
    assert p.returncode == 3, f"rc {p.returncode}\n{p.stdout[-1500:]}"
    assert len(errors(p)) == n, text[-1500:]
    assert "VALIDATION PASSED" not in text and "WARNING: " + GUARD not in text and not (run / MERGED).exists()
    return [said(x) for x in errors(p)]


def replacing(run, names, rigs_only=False):
    """Python text: OTHER goes into the working folder's `names` and every ramdisk copy of them, as a
    second start in the same folder would do."""
    here = "" if rigs_only else (f"[Path({str(run)!r}, d, n).write_bytes({OTHER!r}) "
                                 f"for n in {names!r} for d in ('', '_ramdisk/step3')]\n")
    return ("from pathlib import Path\n" + here +
            f"[q.write_bytes({OTHER!r}) for n in {names!r} for q in Path({str(run)!r}, 'remote').rglob('step3/' + n)]\n")


def before(run, name, text):
    """`text` runs just before the tree's `name` (a Python program) does its work."""
    f = run / name
    body = f.read_text()
    if f.is_symlink():                       # the repository's file: never written through the link
        f.unlink()
        body = f"import runpy\nrunpy.run_path({str(REPO / name)!r}, run_name='__main__')\n"
    f.write_text(text + body)


def with_rig(run):
    """ssh runs the command, so that "stubrig" has its own ramdisk copies and is sent jobs. A number N
    in the file "silent": the next N calls get no answer. sleep is logged and does not wait."""
    R.shell_env(run, 0)
    rig = run / "remote" / "stubrig"
    f = run / "ssh_rig"
    f.write_text(f'''#!/bin/bash
echo "ssh $*" >> "$STUB_LOG"
n=$(cat "{run}/silent" 2>/dev/null || echo 0)
if [ "$n" -gt 0 ]; then echo $((n - 1)) > "{run}/silent"; exit 255; fi
case "$2" in
  *scoring_chunks*|*full_scoring_results*) exit 0;;
  "df "*) echo 1; exit 0;;
esac
mkdir -p "{rig}{run}"
exec bash -c "${{2//"{run}/_ramdisk"/"{rig}{run}/_ramdisk"}}"
''')
    f.chmod(0o755)
    (run / "bash_env").write_text(f'ssh() {{ "{f}" "$@"; }}\nsleep() {{ echo "sleep $*" >> "$STUB_LOG"; }}\n')
    return {"BASH_ENV": str(run / "bash_env")}


def check_pinned_both_replaced_before_dispatch(script, tmp):
    """F1: working folder and ramdisk copies replaced alike after the second check. The copies match
    the folder's files again; only the hashes checked at the start show it. No job is sent."""
    for i, names in enumerate((DEFAULTS, DEFAULTS[:1], DEFAULTS[1:])):
        (Path(tmp) / str(i)).mkdir()
        run = tree(Path(tmp) / str(i), script)
        t, h = given(run)
        before(run, "generate_step3_scoring_jobs.py", replacing(run, names))
        p = go(run, t, h)
        ends_failed(run, p)
        assert not (run / "DISPATCHED").exists() and sha(OTHER) in p.stdout, names


def check_pinned_copies_replaced_after_dispatch(script, tmp):
    """F1, later: the same replacement when the jobs are already out. The worker opens other bytes."""
    for i, names in enumerate((DEFAULTS[:1], DEFAULTS[1:])):
        (Path(tmp) / str(i)).mkdir()
        run = tree(Path(tmp) / str(i), script)
        t, h = given(run)
        (run / MERGED).write_text("[]")                           # an earlier result must not stay
        before(run, "scripts_coordinator.py", replacing(run, names))
        ends_failed(run, go(run, t, h))
        assert sha(OTHER) in json.loads((run / "WORKER_OPENED.json").read_text())
        rec = manifest(run)["history_inputs"]
        assert rec["matched"] is False and "localhost" in rec["mismatch"], rec


def check_pinned_rig_copy_replaced(script, tmp):
    """F1 on a rig: only the rig's copy is replaced while the jobs are out."""
    for hit in (True, False):
        (Path(tmp) / str(hit)).mkdir()
        run = tree(Path(tmp) / str(hit), script)
        env = with_rig(run)
        t, h = given(run)
        if hit:
            before(run, "scripts_coordinator.py", replacing(run, DEFAULTS[1:], rigs_only=True))
        p = go(run, t, h, **env)
        assert len(list((run / "remote").rglob("step3/holdout_history.json"))) == 1, p.stdout[-2500:]
        assert "dispatch nodes: stubrig localhost" in p.stdout, p.stdout[-2500:]
        if hit:
            ends_failed(run, p)
            rec = manifest(run)["history_inputs"]
            assert rec["copies_after_jobs"]["stubrig"] == "mismatch" and "stubrig" in rec["mismatch"], rec
        else:
            assert p.returncode == 0 and manifest(run)["history_inputs"]["matched"] is True, p.stdout[-1500:]


def after_jobs(run, text):
    """`text` (Python) runs when the job executor has done everything, its manifest included."""
    with open(run / "scripts_coordinator.py", "a") as f:
        f.write("\n" + text)


def rereads(run):
    """The calls after the jobs: (reads of the rig's copies, waits)."""
    late = calls(run).split("JOBS DONE\n")[1].splitlines()
    return sum("sha256sum" in x for x in late), [x for x in late if x.startswith("sleep")]


def rig_run(tmp, script, name, silent=0, pinned=True, text="", prep=None, **env):
    """One run with a rig that takes the one job; `silent` calls after the jobs get no answer."""
    (Path(tmp) / name).mkdir()
    run = tree(Path(tmp) / name, script)
    env = dict(with_rig(run), **env)
    hist = given(run) if pinned else DEFAULTS
    (run / MERGED).write_text("[]")                               # an earlier result
    if prep:
        prep(run)
    after_jobs(run, f"open(os.environ['STUB_LOG'], 'a').write('JOBS DONE\\n')\n"
                    f"(run / 'silent').write_text('{silent}')\n" + text)
    return run, go(run, *hist, **env)


def discarded(run, p, value):
    """[B137; owner 2026-12-11 08:57, 12:11] the rig's results were discarded, its job re-scored on localhost,
    the run passed with one WARNING naming it; the record keeps what the check saw there."""
    assert p.returncode == 0 and "VALIDATION PASSED" in p.stdout, p.stdout[-2500:]
    w = [x for x in p.stdout.splitlines() if x.startswith("WARNING: [B137] Step 3 finishes without stubrig:")]
    assert len(w) == 1 and value in w[0], p.stdout[-2500:]
    man = manifest(run)
    assert [d["node"] for d in man["discarded"]] == ["stubrig"] and man["discarded"][0]["reason"] == value, man
    assert man["rescored"][0]["nodes"] == ["stubrig"] and man["rescored"][0]["failed"] == [], man["rescored"]
    rec = man["history_inputs"]
    assert rec["matched"] is True and rec["copies_after_jobs"]["stubrig"] == value, rec
    return man


def check_rig_is_asked_again(script, tmp):
    """B3: two lost ssh calls after the jobs do not fail a good pinned run; after three the rig is no_answer.
    [B137] Turned round: three no longer fail the run; the rig is discarded and its job re-scored on localhost."""
    run, p = rig_run(tmp, script, "two", silent=2)
    assert p.returncode == 0 and "VALIDATION PASSED" in p.stdout, p.stdout[-2500:]
    assert rereads(run) == (3, ["sleep 5"] * 2), rereads(run)
    rec = manifest(run)["history_inputs"]
    assert rec["matched"] is True and rec["copies_after_jobs"] == {"stubrig": "matched", "localhost": "matched"}, rec
    run, p = rig_run(tmp, script, "three", silent=3)
    discarded(run, p, "no_answer")
    assert rereads(run)[0] == 3, "a fourth try, or fewer than three"


TODO_NO_ANSWER = ("check these rigs, then start Step 3 again; WATCHER's preflight blocks Step 3 while a rig is silent "
                  "unless the preflight is missing or stops on an error, and a start by hand leaves a "
                  "silent rig out but goes ahead only while localhost holds verified copies; another rig answering is "
                  "not enough.")   # [s287a, Beta R1 Q6] qualified; [s316a, Beta R2 Q4] localhost; both halves are tested:
# test_watcher_blocks_step3_while_a_rig_is_silent, check_alert_names_the_rigs ([B137])


def check_default_silent_rig_is_discarded(script, tmp):
    """Attack s268a D1: no history named, a rig ran the job and is silent. Until B137 this stopped the run (owner
    2026-12-11 08:53: "Not proven" stops a default run) and the owner had to start again by hand. [B137] Turned
    round (owner 2026-12-11 08:57, "a dead rig's results for the run are discarded, all of its jobs are re-scored
    on a checked machine"): the run finishes, with a WARNING and the record, and merges nothing of the rig."""
    run, p = rig_run(tmp, script, "x", silent=99, pinned=False)
    man = discarded(run, p, "no_answer")
    assert man["history_inputs"]["copies_after_jobs"] == {"stubrig": "no_answer", "localhost": "matched"}
    assert man["copies_after_rescore"] == {"localhost": "matched"}
    assert not errors(p) and "ERROR" not in p.stdout


def check_default_rig_mismatch_fails(script, tmp):
    """Attack s268a D1: no history named, and only the rig's copies are replaced while the jobs are out."""
    for names in (DEFAULTS[:1], DEFAULTS[1:]):
        run, p = rig_run(tmp, script, names[0], pinned=False,
                         prep=lambda run: before(run, "scripts_coordinator.py", replacing(run, names, rigs_only=True)))
        (what, todo), = ends_failed(run, p)
        assert "the history copies on stubrig are not the ones" in what, what
        assert "make sure no other run uses" in todo and "copies the files afresh" in todo, todo
        rec = manifest(run)["history_inputs"]
        assert rec["matched"] is False and rec["copies_after_jobs"] == {"stubrig": "mismatch", "localhost": "matched"}, rec


def check_no_answer_is_its_own_case(script, tmp):
    """B4: a rig that ran the job and stays silent: never called a mismatch. [B137] Turned round: it no longer
    fails the run (it is discarded and its job re-scored); a mismatch on localhost beside it still does, alone."""
    run, p = rig_run(tmp, script, "dead", silent=99)
    man = discarded(run, p, "no_answer")
    rec = man["history_inputs"]
    assert "mismatch" not in rec and "not_confirmed" not in rec, rec
    assert rec["copies_after_jobs"] == {"stubrig": "no_answer", "localhost": "matched"}, rec
    # with a real mismatch beside it: the mismatch is said, the silent rig is not a failure
    run, p = rig_run(tmp, script, "both", silent=99, text=replacing(Path(tmp) / "both" / "run", DEFAULTS[1:]))
    ends_failed(run, p, n=1)
    rec = manifest(run)["history_inputs"]
    assert rec["matched"] is False and "localhost" in rec["mismatch"] and "stubrig" not in rec["mismatch"], rec
    assert rec["copies_after_jobs"] == {"stubrig": "no_answer", "localhost": "mismatch"}, rec


def localhost_first(run):
    f = run / "distributed_config.json"
    c = json.loads(f.read_text())
    f.write_text(json.dumps({"nodes": c["nodes"][::-1]}))


NO_NODES = ("m = json.loads((local_rd / 'scripts_run_manifest.json').read_text())\ndel m['nodes']\n"
            "(local_rd / 'scripts_run_manifest.json').write_text(json.dumps(m))\n")


def check_rig_without_jobs_cannot_fail(script, tmp):
    """B3: a verified rig that was sent no job is not read and cannot fail the run: the one job went to
    localhost; or its chunk copy failed, also when the manifest has no count per node."""
    for name, kw in (("one_job", dict(prep=localhost_first)),
                     ("chunk_copy_failed", dict(text=NO_NODES, STUB_SCP_CHUNK_RC="1"))):
        run, p = rig_run(tmp, script, name, silent=99, **kw)
        log = json.loads((run / "COORD_LOG.json").read_text())
        assert {x["node"] for x in log["runs"]} == {"localhost"}, log
        assert p.returncode == 0 and rereads(run) == (0, []), (name, p.stdout[-2500:])
        rec = manifest(run)["history_inputs"]
        assert rec["matched"] is True, rec
        assert rec["copies_after_jobs"] == {"stubrig": "no_jobs", "localhost": "matched"}, rec


def check_unknown_job_counts_read_every_rig(script, tmp):
    """No count per node, or counts that are not this run's number of jobs: the rig is read. [B137] Turned
    round: it is silent, so it is discarded and its job re-scored, no longer a failure."""
    zero = NO_NODES.replace("del m['nodes']", "m['nodes'] = {'stubrig': {'jobs': 0}, 'localhost': {'jobs': 7}}")
    for name, text in (("none", NO_NODES), ("other_run", zero)):
        assert text != NO_NODES or name == "none"
        run, p = rig_run(tmp, script, name, silent=99, text=text)
        assert rereads(run)[0] == 3, rereads(run)
        discarded(run, p, "no_answer")


OLDER = "full_scoring_results_20991231_000000"       # sorts after this run's folder, and dated later


def older_folder(run):
    """A results folder of an earlier start in this run folder: the same seeds and the same job count as the
    next start, its rows marked OLD, its own record taken out, its date one hour ahead."""
    p = go(run)
    assert p.returncode == 0, p.stdout[-1500:]
    res = run / "full_scoring_results"
    old = res / OLDER
    (res / R.RUN_NAME).rename(old)
    for f in old.glob("chunk_*.json"):
        f.write_text(json.dumps([dict(r, OLD=1) for r in json.loads(f.read_text())]))
    m = json.loads((old / "scripts_run_manifest.json").read_text())
    del m["history_inputs"]
    (old / "scripts_run_manifest.json").write_text(json.dumps(m, indent=2))
    later = time.time() + 3600
    os.utime(old, (later, later))
    return old, (old / "scripts_run_manifest.json").read_bytes()


def check_this_runs_folder_only(script, tmp):
    """[s287a, Beta R1 Q9 and Q8; open point 2 (B5)] Phase 4 to the record take this start's results folder,
    never "the newest by date": an earlier start's folder with the same seeds and the same job count is
    not merged and gets no record. Two folders written during the run, or none: refused, nothing merged."""
    for case in ("older_later_date", "two_written", "none_made"):
        (Path(tmp) / case).mkdir()
        run = tree(Path(tmp) / case, script)
        old, old_bytes = older_folder(run)
        if case == "older_later_date":           # and a second older folder whose manifest goes during the run
            other = old.with_name(OLDER.replace("1231", "1230"))
            shutil.copytree(old, other)
            before(run, "scripts_coordinator.py", f"import os\nos.unlink({str(other / 'scripts_run_manifest.json')!r})\n")
        elif case == "two_written":
            after_jobs(run, f"Path({str(old / 'scripts_run_manifest.json')!r}).write_text('{{}}')\n")
        else:
            after_jobs(run, "import shutil\nshutil.rmtree(local_rd)\n")
        p = go(run)
        if case == "older_later_date":
            assert p.returncode == 0 and f"Latest run: full_scoring_results/{R.RUN_NAME}\n" in p.stdout, p.stdout[-2500:]
            rows = json.loads((run / MERGED).read_text())
            assert rows and not any("OLD" in r for r in rows), "an earlier start's rows were merged"
            mine = manifest(run)
            assert json.loads(old_bytes)["jobs_expected"] == mine["jobs_expected"]       # same job count
            assert mine["history_inputs"]["matched"] is True, mine["history_inputs"]
        else:
            assert p.returncode == 1 and not (run / MERGED).exists() and "VALIDATION PASSED" not in p.stdout, \
                p.stdout[-2500:]
            assert ("more than one results folder was made or written" if case == "two_written" else
                    "No run directory found in full_scoring_results/ that this run made") in p.stdout, p.stdout[-1500:]
        if case != "two_written":
            assert (old / "scripts_run_manifest.json").read_bytes() == old_bytes, "the earlier folder got this run's record"


def check_refused_start_drops_old_result(script, tmp):
    """[s287a, Beta R1 finding 3] a start the guard refuses before any job is sent leaves no earlier
    survivors_with_scores.json, as a refused merge does (s89a). A dry run writes nothing, so it keeps it."""
    for case, extra in (("start", ()), ("dry_run", ("--dry-run",)), ("before_dispatch", ())):
        (Path(tmp) / case).mkdir()
        run = tree(Path(tmp) / case, script)
        (run / MERGED).write_text('[{"seed": 1, "EARLIER": 1}]')
        if case == "before_dispatch":
            before(run, "generate_step3_scoring_jobs.py", replacing(run, DEFAULTS[1:]))
            t, h = DEFAULTS
        else:
            t, h = given(run, train=OTHER)
        p = go(run, t, h, *extra)
        assert p.returncode == 3 and GUARD in p.stdout and not (run / "DISPATCHED").exists(), p.stdout[-1500:]
        assert (run / MERGED).exists() == (case == "dry_run"), case


def check_default_reads_the_rigs_again(script, tmp):
    """Turned round (owner ruling 2026-12-11 07:10): default mode reads a rig that ran jobs again too, so a
    match is a match. Before, the record said "NOT read again"."""
    run, p = rig_run(tmp, script, "x", pinned=False)
    assert p.returncode == 0 and "WARNING: " + GUARD not in p.stdout and rereads(run) == (1, []), p.stdout[-1500:]
    rec = manifest(run)["history_inputs"]
    assert rec["matched"] is True and "mismatch" not in rec and "not_confirmed" not in rec, rec
    assert rec["copies_after_jobs"] == {"stubrig": "matched", "localhost": "matched"}, rec


def check_no_record_fails(script, tmp):
    """B6, B7: no manifest, or one that cannot be written: the run fails. Turned round for default mode
    (owner ruling 2026-12-11 07:10): it used to go on."""
    for how, text, want in (
            ("gone", "(local_rd / 'scripts_run_manifest.json').unlink()\n", "there is no run manifest"),
            ("write_fails", "(local_rd / 'scripts_run_manifest.json.tmp').mkdir()\n", "failed")):
        for pinned in (True, False):
            run, p = rig_run(tmp, script, f"{how}{pinned}", pinned=pinned, text=text)
            (what, todo), = ends_failed(run, p)
            assert "were not recorded" in what and want in what, (how, pinned, what)
            # [s287a, Beta R1 Q6] no manifest: compare the path the coordinator printed with this run's folder
            assert (f"compare the manifest path scripts_coordinator.py printed in this run's output with "
                    f"full_scoring_results/{R.RUN_NAME} and read" if how == "gone"
                    else "the Python error in this run's output") in todo, todo


def check_changed_before_the_merge(script, tmp):
    """F2: a given file replaced while the jobs run: failed, not passed, and the record says so."""
    for which in (0, 1):
        (Path(tmp) / str(which)).mkdir()
        run = tree(Path(tmp) / str(which), script)
        g = given(run)
        (run / MERGED).write_text("[]")
        was = sha(g[which].read_bytes())
        before(run, "scripts_coordinator.py",
               f"from pathlib import Path\nPath({str(g[which])!r}).write_bytes({OTHER!r})\n")
        (what, _), = ends_failed(run, go(run, *g))
        # [s287a] the shell's check names it, not only the merge's last read (which now also records it)
        assert "while the jobs ran" in what, what
        rec = manifest(run)["history_inputs"]
        assert rec[("train", "holdout")[which]]["sha256"] == was and rec["matched"] is False, rec
        assert str(g[which]) in rec["mismatch"], rec
        assert rec["train_at_merge_sha256"] == (sha(OTHER) if which == 0 else rec["train"]["sha256"]), rec


def check_merge_uses_the_checked_bytes(script, tmp):
    """F2, the last gap: the train file replaced, or removed, between that check and the merge's own read.
    Given files and the folder's own (attack s268a D2)."""
    # [B137] the record's writers after the check now include utils/step3_results.py (decide, after-rescore), so the
    # unwritable record is made after its last call ("after-rescore"), just before the merge, as this case means
    for name, pinned, act, words, when in (
            ("given", True, 'cp "{run}/other" "{t}"', "was changed just before", "*scripts_run_manifest.json"),
            ("own", False, 'cp "{run}/other" "{t}"', "was changed just before", "*scripts_run_manifest.json"),
            ("own_gone", False, 'rm "{t}"', "cannot be read for the merge", "*scripts_run_manifest.json"),
            ("record_unwritable", False, 'mkdir "$4.tmp"', "the merge's history record was not written", "after-rescore")):
        (Path(tmp) / name).mkdir()
        run = tree(Path(tmp) / name, script)
        hist = given(run) if pinned else DEFAULTS
        was = sha((run / hist[0]).read_bytes())
        py = run / "pylocal"
        py.write_text(f'#!/bin/bash\n"{sys.executable}" "$@"; rc=$?\ncase "$2" in {when}) '
                      + act.format(run=run, t=run / hist[0]) + f'; touch "{run}/hooked";; esac\nexit $rc\n')
        py.chmod(0o755)
        (run / "other").write_bytes(OTHER)
        cfg = run / "distributed_config.json"
        c = json.loads(cfg.read_text())
        for n in c["nodes"]:
            n["python_env"] = str(py)
        cfg.write_text(json.dumps(c))
        p = go(run, *hist)
        assert (run / "hooked").exists(), p.stdout[-1500:]
        (what, todo), = ends_failed(run, p)
        assert words in what and ("put" in todo or "Python error" in todo), (what, todo)
        if words.startswith("was"):                       # the hash the advice names is inside the alert
            assert "first sha256 below" in todo and f"sha256 {was}" in errors(p)[0][:600], errors(p)[0]
        # [s287a, Beta R1 Q10] the record tells what the merge's own read found; never matched: true, never
        # the digest the shell saw before that read
        rec = manifest(run)["history_inputs"]
        assert rec["matched"] is not True, (name, rec)
        if name in ("given", "own"):
            assert rec["matched"] is False and rec["train_at_merge_sha256"] == sha(OTHER), rec
            assert "just before the merge" in rec["mismatch"] and "not_confirmed" not in rec, rec
        elif name == "own_gone":
            assert rec["matched"] is None and rec["train_at_merge_sha256"] is None, rec
            assert "the merge could not read" in rec["not_confirmed"], rec
        else:                                             # the merge's write failed: the shell's "not yet"
            assert rec["matched"] is None and "has not read the train history yet" in rec["not_confirmed"], rec
            assert [q.name for q in (run / "full_scoring_results" / R.RUN_NAME).glob("*.tmp")] == \
                ["scripts_run_manifest.json.tmp"], "only the folder put there by the hook"


def check_default_mismatch_fails(script, tmp):
    """Turned round (owner ruling 2026-12-11 07:10): the folder's own files are held to the same rule as given
    ones. Replaced before dispatch: no job, exit 3. Replaced while the jobs run: exit 3, nothing merged.
    Before, exit code, rows and calls had to equal the base script's, with a WARNING."""
    for tag, name, names in (("copies", "generate_step3_scoring_jobs.py", DEFAULTS[1:]),
                             ("both", "generate_step3_scoring_jobs.py", DEFAULTS),
                             ("late", "scripts_coordinator.py", DEFAULTS[1:])):
        (Path(tmp) / tag).mkdir()
        run = tree(Path(tmp) / tag, script)
        before(run, name, replacing(run, names))
        # late: the copies and the folder's holdout file differ, two reasons
        ends_failed(run, go(run, f"../run/{DEFAULTS[0]}" if tag == "both" else DEFAULTS[0]), n=1 + (tag == "late"))
        assert (run / "DISPATCHED").exists() == (tag == "late"), tag


def check_copies_gone_is_not_a_mismatch(script, tmp):
    """s250a 2b: copies missing after the jobs (a rig that restarted), no other bytes seen."""
    rig = "[p.unlink() for p in (Path.cwd() / 'remote').rglob('step3/%s')]\n"
    for name, pinned, text, node in (
            ("dir", True, "import shutil\n[shutil.rmtree(p) for p in (Path.cwd() / 'remote').rglob('step3')]\n", "stubrig"),
            ("ready", False, rig % ".ready", "stubrig"), ("file", False, rig % DEFAULTS[1], "stubrig"),
            ("here", False, "import shutil\nshutil.rmtree('_ramdisk/step3')\n", "localhost"),
            ("here_ready", False, "Path('_ramdisk/step3/.ready').unlink()\n", "localhost")):
        run, p = rig_run(tmp, script, name, pinned=pinned, text="from pathlib import Path\n" + text)
        if node == "stubrig":     # [B137] turned round: a rig that cannot be proven is discarded and its job
            # re-scored; not a mismatch either. ready_gone on a rig: turned round by owner 2026-12-19 12:55
            # (point 1), discarded and re-scored like copies_gone (s420a: it stopped)
            discarded(run, p, "ready_gone" if name == "ready" else "copies_gone")
            assert "mismatch" not in manifest(run)["history_inputs"]
            continue
        if name == "here_ready":  # [s287a, Beta R1 Q5] right bytes, only the ready mark gone: on localhost (the
            (what, todo), = ends_failed(run, p)          # checked machine) still refused, and said as it is
            assert what.startswith("the ready mark of the history copies on localhost is gone after the jobs; both "
                                   "copies there still hold the right bytes") and "not proven" in what, what
            assert "gone or incomplete" not in what and "restarted" in todo and "afresh" in todo, todo
            rec = manifest(run)["history_inputs"]
            assert rec["copies_after_jobs"][node] == "ready_gone" and rec["matched"] is None, rec
            assert "mismatch" not in rec and "ready mark" in rec["not_confirmed"], rec
            continue
        (what, todo), = ends_failed(run, p)
        assert node in what and "gone or incomplete" in what and "not the ones" not in what, what
        assert "restarted" in todo, todo
        rec = manifest(run)["history_inputs"]
        assert rec["copies_after_jobs"][node] == "copies_gone" and rec["matched"] is None, rec
        assert "mismatch" not in rec and node in rec["not_confirmed"], rec


TODO_READY_GONE = ("see whether these machines restarted or their ramdisk was cleared or reloaded, then start Step 3 "
                   "again to copy them afresh; a start by hand needs verified copies on localhost, not just another "
                   "rig answering.")   # [s321a; Beta R2 Q4, owner 2026-12-12 09:59] the hand start, as on no_answer


def check_ready_gone_names_the_hand_start(script, tmp):
    """s321a: the ready_gone advice carries the hand-start sentence (localhost must hold verified copies).
    Retargeted to localhost (owner 2026-12-19 12:55, point 1): a rig's ready_gone is discarded, not stopped."""
    run, p = rig_run(tmp, script, "ready_hand", pinned=False,
                     text="from pathlib import Path\nPath('_ramdisk/step3/.ready').unlink()\n")
    (what, todo), = ends_failed(run, p)
    assert what.startswith("the ready mark of the history copies on localhost"), what
    assert todo == TODO_READY_GONE, todo
    assert manifest(run)["history_inputs"]["copies_after_jobs"]["localhost"] == "ready_gone"
    # the longest form (7 rigs: 6 names and "and 1 more") still ends "What to do" inside WATCHER's 600
    body = script.split("_r3_names() {")[1].split("\nif [[ \"$STEP2_APPLY\" != \"on\" ]]; then\n")[0]
    a = script.index('        if [[ -n "${R3_NODES[ready_gone]:-}" ]]; then')
    names = " ".join(f"192.168.103.{101 + i}" for i in range(7))
    code = ("R3_REREAD_TRIES=3\nRAMDISK_DIR=/dev/shm/prng/step3\nR3_ERRORS=\n_r3_names() {" + body +
            f"\ndeclare -A R3_NODES=([ready_gone]='{names}') R3_SAID=([ready_gone]='{'x' * 300}')\n"
            f"{script[a:script.index(chr(10) + '        fi' + chr(10), a) + 12]}\nprintf %s \"$R3_ERRORS\"\n")
    line = subprocess.run(["bash", "-e"], input=code, text=True, capture_output=True).stdout.strip()
    assert "and 1 more" in line and TODO_READY_GONE in line and line.index(" Details: ") <= 600, line


def check_local_put_back(script, tmp):
    """s250a target 7: localhost's copies replaced while the jobs run and put back before they end. The
    sha256 is right again; the record used to say matched: true. (A rig's copies: open, B1 of s247a.)"""
    for pinned, i in ((True, 1), (False, 1), (False, 0)):       # each of the two copies (attack s268a D2)
        (Path(tmp) / f"{pinned}{i}").mkdir()
        run = tree(Path(tmp) / f"{pinned}{i}", script)
        keep = (run / DEFAULTS[i]).read_bytes()
        hist = given(run) if pinned else DEFAULTS
        copy = str(run / "_ramdisk" / "step3" / DEFAULTS[i])
        before(run, "scripts_coordinator.py", f"import os\nfrom pathlib import Path\nKEPT = os.stat({copy!r})\n"
                                              f"Path({copy!r}).write_bytes({OTHER!r})\n")
        # put back with its old modification time too, as cp -p does: only the change time still shows it
        after_jobs(run, f"Path({copy!r}).write_bytes({keep!r})\nos.utime({copy!r}, ns=(KEPT.st_atime_ns, KEPT.st_mtime_ns))\n")
        p = go(run, *hist)
        assert json.loads((run / "WORKER_OPENED.json").read_text())[i] == sha(OTHER)
        (what, todo), = ends_failed(run, p)
        assert "localhost were written to while the jobs ran" in what and "no other run uses" in todo, what
        rec = manifest(run)["history_inputs"]
        assert rec["matched"] is None and rec["copies_after_jobs"] == {"localhost": "rewritten"}, rec


def check_what_to_do_at_the_start(script, tmp):
    """The refusals before any job: what to do, true for that case. The advice is followed and the next
    start passes the guard (--dry-run: no job)."""
    def copy_over(run, t, h):
        (run / DEFAULTS[0]).write_bytes(t.read_bytes())
    cases = (  # name, what, what to do, prepare(run) -> argument, follow the advice -> argument
        ("gone_here", "is missing", "or start again from Step 1, which writes both history files",
         lambda run, t: (run / DEFAULTS[0]).unlink() or DEFAULTS[0],
         lambda run, t: (run / DEFAULTS[0]).write_bytes(t.read_bytes()) and DEFAULTS[0]),
        ("gone_there", "is missing", "put that file back, then", lambda run, t: t.rename(t.with_suffix(".x")) and t,
         lambda run, t: t.with_suffix(".x").rename(t) and t),
        ("empty_name", "is an empty name", "give the option a file name or leave it out",
         lambda run, t: "", lambda run, t: DEFAULTS[0]),
        ("other_name", "another file name than train_history.json", "leave the option out",
         lambda run, t: t.rename(t.with_name("v2.json")), lambda run, t: copy_over(run, t.with_name("v2.json"), 0) or DEFAULTS[0]),
        ("default_gone", "they read train_history.json of the run folder, which is missing", "copy the given file to",
         lambda run, t: (run / DEFAULTS[0]).unlink() or t, lambda run, t: copy_over(run, t, 0) or t),
        ("other_bytes", "is not the train_history.json of the run folder", "decide which of the two is right",
         lambda run, t: t.write_bytes(OTHER) and t, lambda run, t: copy_over(run, t, 0) or t))
    for name, want, advice, prepare, follow in cases:
        (Path(tmp) / name).mkdir()
        run = tree(Path(tmp) / name, script)
        t, _ = given(run)
        p = go(run, prepare(run, t))
        assert p.returncode == 3 and sent_nothing(run), (name, p.stdout[-900:])
        what, todo = said(errors(p)[0])
        assert want in what and "no job generated or sent" in what and advice in todo, (name, what, todo)
        assert ("Step 1" in todo) == (name == "gone_here"), todo
        p = go(run, follow(run, t), DEFAULTS[1], "--dry-run")
        assert p.returncode == 0, (name, p.stdout[-900:])


def check_what_to_do_later(script, tmp):
    """A changed file names itself, says changed or missing, and Step 1 only for the folder's own files."""
    for name, pinned, text in (
            ("own_gone", False, "Path('holdout_history.json').unlink()\n"),
            ("own_both", False, f"[Path(n).write_bytes({OTHER!r}) for n in {DEFAULTS!r}]\n"),
            ("given_both", True, f"[(Path.cwd().parent / 'cyc' / n).write_bytes({OTHER!r}) for n in {DEFAULTS!r}]\n"),
            ("own_both_no_manifest", False, f"[Path(n).write_bytes({OTHER!r}) for n in {DEFAULTS!r}]\n"
                                            "(local_rd / 'scripts_run_manifest.json').unlink()\n"),
            ("own_both_no_manifest_write", False, f"[Path(n).write_bytes({OTHER!r}) for n in {DEFAULTS!r}]\n"
                                                  "(local_rd / 'scripts_run_manifest.json.tmp').mkdir()\n"),
            ("given_gone", True, "(Path.cwd().parent / 'cyc' / 'holdout_history.json').unlink()\n")):
        first = []
        run, p = rig_run(tmp, script, name, pinned=pinned, text="from pathlib import Path\n" + text, prep=lambda run:
                         first.extend(sha((run / n).read_bytes()) for n in DEFAULTS))
        *_, (what, todo) = ends_failed(run, p, n=1 + ("no_manifest" in name))
        want = "holdout_history.json was removed or made unreadable while" if "gone" in name else \
            "train_history.json was changed and holdout_history.json was changed"
        assert what.startswith(want) and "make sure no other run writes to these files, put back the ones with" in todo
        assert ("Step 1" in todo) != pinned, (what, todo)
        assert "now missing" in errors(p)[-1] or "gone" not in name
        if "no_manifest" in name:                                  # nowhere else to point to than the output
            assert "with the earlier sha256 given for each under Details in this run's output" in todo, todo
            assert [x.split(", now ")[0] for x in errors(p)[-1].split(" Details: ")[1].split(" sha256 ")[1:]] == first, errors(p)[-1]
            continue
        # attack s268a C2: the alert is cut, so the advice names the file that holds both first hashes
        where = re.search(r"with history_inputs\.train\.sha256 and history_inputs\.holdout\.sha256 in "
                          r"(\S+scripts_run_manifest\.json)", todo)   # [s287a, Beta R1 Q6] the two keys by name
        assert where, todo
        kept = json.loads((run / where[1]).read_text())["history_inputs"]
        assert [kept["train"]["sha256"], kept["holdout"]["sha256"]] == first, (todo, kept)
        rec = manifest(run)["history_inputs"]                      # a file that is gone shows no other draws
        assert rec["matched"] is (None if "gone" in name else False) and ("mismatch" in rec) == ("gone" not in name), rec
    run = tree(Path(tmp), script)                                  # before dispatch: the same two words
    before(run, "generate_step3_scoring_jobs.py", replacing(run, DEFAULTS[1:]))
    (what, todo), = ends_failed(run, go(run))
    assert what.startswith("holdout_history.json was changed after this run checked it") and "no job sent" in what, what
    assert "both history files in it are the right ones" in todo, todo


def check_no_manifest_names_the_affected_hashes(script, tmp):
    """[s316a; Beta X-ONE-DATASET R2 Q4] No run manifest (or its write failed): the advice points to the Details
    of the same line, and the Details hold the earlier sha256 of each affected file and of no other. Affected =
    the files _r3_compare found changed or gone (was != now): train only, holdout only, or both. Beta's fixture
    (manifest removed, only train changed) gave the train digest and no holdout digest while the advice asked
    for both."""
    for name, which, extra in (
            ("train_no_manifest", (0,), "(local_rd / 'scripts_run_manifest.json').unlink()\n"),
            ("holdout_no_manifest", (1,), "(local_rd / 'scripts_run_manifest.json').unlink()\n"),
            ("both_no_manifest", (0, 1), "(local_rd / 'scripts_run_manifest.json').unlink()\n"),
            ("train_no_write", (0,), "(local_rd / 'scripts_run_manifest.json.tmp').mkdir()\n")):
        first = []
        names = [DEFAULTS[i] for i in which]
        run, p = rig_run(tmp, script, name, pinned=False,
                         text=f"from pathlib import Path\n[Path(n).write_bytes({OTHER!r}) for n in {names!r}]\n" + extra,
                         prep=lambda run: first.extend(sha((run / n).read_bytes()) for n in DEFAULTS))
        *_, (what, todo) = ends_failed(run, p, n=2)
        assert what.startswith(" and ".join(f"{n} was changed" for n in names) + " while the jobs ran"), what
        assert "put back the ones with the earlier sha256 given for each under Details in this run's output" in todo, todo
        assert "each file" not in todo and "history_inputs" not in todo, todo
        details = errors(p)[-1].split(" Details: ")[1].split("; ")
        got = [(Path(d.split(" sha256 ")[0]).name, d.split(" sha256 ")[1].split(", now ")[0]) for d in details]
        assert got == [(DEFAULTS[i], first[i]) for i in which], (name, got)
        assert all(d.endswith(", now " + sha(OTHER)) for d in details), details


def check_what_to_do_after_the_recheck(script, tmp):
    """The s109f re-check (main's) stops the run when a file differs from the copies before dispatch; its last
    line says what to do too."""
    run = tree(tmp, script)
    before(run, "generate_step3_scoring_jobs.py", f"from pathlib import Path\nPath('holdout_history.json').write_bytes({OTHER!r})\n")
    p = go(run)
    line, = [x for x in p.stdout.splitlines() if x.startswith("ERROR: Step 3 ramdisk copies failed")]
    assert p.returncode == 3 and not (run / "DISPATCHED").exists(), p.stdout[-900:]
    assert line.count("What to do: see the re-check lines in this run's output") == 1 and "start Step 3 again" in line, line


def check_alert_names_the_rigs(script, tmp):
    """WATCHER's alert for any number of rigs: every name up to 6, then "and N more", and what to do."""
    body = script.split("_r3_names() {")[1].split("\nif [[ \"$STEP2_APPLY\" != \"on\" ]]; then\n")[0]
    for n in (1, 3, 6, 7, 40):
        names = [f"192.168.103.{100 + i}" for i in range(n)]
        for value, words in (("mismatch", "are not the ones"), ("copies_gone", "gone or incomplete"), ("no_answer", "no answer")):
            a = script.index(f'        if [[ -n "${{R3_NODES[{value}]:-}}" ]]; then')
            text = script[a:script.index("\n        fi\n", a) + 12]
            code = ("R3_REREAD_TRIES=3\nRAMDISK_DIR=/dev/shm/prng/step3\nR3_ERRORS=\n_r3_names() {" + body +
                    f"\ndeclare -A R3_NODES=([{value}]='{' '.join(names)}') R3_SAID=([{value}]='{'x' * 3000}')\n"
                    f"{text}\nprintf %s \"$R3_ERRORS\"\n")
            p = subprocess.run(["bash", "-e"], input=code + 'printf "\\nNC %s" "${R3_NOT_CONFIRMED:-}"\n',
                               text=True, capture_output=True)
            out, nc = p.stdout.rsplit("\nNC ", 1)
            assert out.strip().startswith("ERROR: "), (value, p.stdout[-600:])   # the block said it at all
            what, todo = said(out.strip())
            assert p.returncode == 0 and words in what and all(x in what for x in names[:6]), what
            # [B137] a silent rig no longer reaches the no_answer line (it is discarded), so its advice and record
            # text are held here, where the block runs alone
            if value == "no_answer":
                assert todo == TODO_NO_ANSWER and nc.startswith(what.rstrip(".")) and nc.endswith(f"({'x' * 3000})"), (todo, nc[:300])
            elif value == "copies_gone":
                assert nc.startswith(what.rstrip(".")), nc[:300]
            assert ("and %d more" % (n - 6) in what) == (n > 6) and (n < 7 or names[6] not in what), what


def check_failed_write_leaves_no_temporary_file(script, tmp):
    """s250a 5b: the record's writer runs out of space; the manifest stays whole, no .tmp beside it."""
    code = script.split("<< 'HISTORY_RECORD_EOF'\n")[1].split("\nHISTORY_RECORD_EOF\n")[0]
    man = Path(tmp) / "scripts_run_manifest.json"
    man.write_text(json.dumps({"x": "y" * 4000}))
    for limit, rc in (("ulimit -f 1; ", 1), ("", 0)):
        p = subprocess.run(["bash", "-c", limit + 'exec "$0" - "$@"', sys.executable, str(man), "t", "a", "h", "b",
                            "a", "", "", "localhost=matched"], input=code, text=True, capture_output=True)
        assert (p.returncode != 0) == bool(rc), p.stderr
        assert [q.name for q in Path(tmp).iterdir()] == [man.name] and json.loads(man.read_text())["x"], p.stderr


def check_refuses_under_watcher(script, tmp):
    run = tree(tmp, script)
    t, h = given(run, train=OTHER)
    p = go(run, t, h, WATCHER_MANAGED_RAMDISK="1")
    assert p.returncode == 3 and GUARD in p.stdout and sent_nothing(run), p.stdout[-1500:]


def check_option_values_are_skipped(script, tmp):
    """--survivors takes the next word, here --step2-apply, as its value: the run is an off run."""
    run = tree(tmp, script)
    t, h = given(run, train=OTHER)
    p = go(run, t, h, "--survivors", "--step2-apply", "on")
    assert p.returncode == 3 and GUARD in p.stdout and sent_nothing(run), p.stdout[-1500:]


def check_only_on_is_exempt(script, tmp):
    run = tree(tmp, script)
    t, h = given(run, train=OTHER)
    p = go(run, t, h, "--step2-apply", "ON")
    assert p.returncode == 3 and GUARD in p.stdout and sent_nothing(run), p.stdout[-1500:]


def check_same_bytes_elsewhere_passes(script, tmp):
    run = tree(tmp, script)
    t, h = given(run)
    p = go(run, t, h)
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-500:]
    assert json.loads((run / "WORKER_OPENED.json").read_text()) == \
        [sha(t.read_bytes()), sha(h.read_bytes())], "the worker did not open the given bytes"


def check_on_not_guarded(script, tmp):
    """--step2-apply on goes past the guard (its jobs are bound to the given files by hash). It then
    stops in the generator, which refuses a config with no pin."""
    run = tree(tmp, script)
    t, h = given(run, train=OTHER)
    p = go(run, t, h, "--step2-apply", "on")
    assert GUARD not in p.stdout + p.stderr and "Phase 1: Generating" in p.stdout, p.stdout[-800:]


def manifest(run):
    return json.loads((run / "full_scoring_results" / R.RUN_NAME / "scripts_run_manifest.json").read_text())


def check_records_hashes(script, tmp):
    run = tree(tmp, script)
    t, h = given(run)
    p = go(run, t, h)
    assert p.returncode == 0, p.stdout[-1500:]
    rec = manifest(run).get("history_inputs")
    opened = json.loads((run / "WORKER_OPENED.json").read_text())
    assert rec == {"train": {"path": str(t), "sha256": opened[0]},
                   "holdout": {"path": str(h), "sha256": opened[1]},
                   "train_at_merge_sha256": opened[0], "copies_after_jobs": {"localhost": "matched"},
                   "matched": True}, rec


def check_normal_run_as_base(script, tmp):
    """Default-named histories, and no rig that takes jobs: every output, the printed text and every ssh/scp
    call equal the base script's apart from history provenance. (Each rig that ran jobs
    gets one more read-only ssh call: check_default_reads_the_rigs_again.)"""
    got = []
    for tag, text in (("new", script), ("base", base())):
        (Path(tmp) / tag).mkdir()
        run = tree(Path(tmp) / tag, text)
        p = go(run)
        assert p.returncode == 0, f"{tag}: {p.stdout[-1500:]}{p.stderr[-500:]}"
        assert "ssh " in calls(run), "the stub saw no call: sent_nothing() would prove nothing"
        man = manifest(run)
        assert ("history_inputs" in man) == (tag == "new")
        man.pop("history_inputs", None)
        for r in man.get("jobs", {}).values():         # [B137] each accepted file's sha256 goes into the job record
            assert ("accepted_sha256" in r) == (tag == "new"), r
            r.pop("accepted_sha256", None)

        def norm(s):
            s = s.replace(str(run), "<RUN>")
            s = re.sub(r"/tmp/tmp\w+|/dev/fd/\d+", "<TMP>", s)
            return re.sub(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(\.\d+)?", "<TIME>", s)
        rows = json.loads((run / "survivors_with_scores.json").read_text())
        for r in rows:                                       # per-run worker stamps, not scores
            for k in ("timestamp", "scored_at", "hostname"):
                r.get("metadata", {}).pop(k, None)
        listing = sorted(str(q.relative_to(run)).replace(str(run)[1:], "<RUN>") for q in run.rglob("*")
                         if q.is_file() and not q.is_symlink() and "__pycache__" not in q.parts
                         and q.name not in {".step3_run.lock.json",
                                            "survivors_with_scores.history_inputs.json"})
        got.append({"stdout": norm(p.stdout), "stderr": norm(p.stderr),
                    "jobs": norm((run / "scoring_jobs.json").read_text()), "rows": norm(json.dumps(rows)),
                    "calls": norm((run / "stub_calls.txt").read_text()), "manifest": norm(json.dumps(man)),
                    "files": listing, "opened": (run / "WORKER_OPENED.json").read_text()})
    for k in got[0]:
        assert got[0][k] == got[1][k], f"{k} differs from base"


CHECKS = {f.__name__: f for f in (
    check_refuses_train, check_refuses_holdout, check_refuses_dry_run, check_refuses_missing_holdout,
    check_refuses_missing_everywhere, check_refuses_other_file_name, check_last_argument_wins,
    check_changed_after_the_start, check_changed_before_the_merge, check_same_bytes_elsewhere_passes,
    check_on_not_guarded, check_records_hashes, check_normal_run_as_base,
    check_pinned_both_replaced_before_dispatch, check_pinned_copies_replaced_after_dispatch,
    check_pinned_rig_copy_replaced, check_merge_uses_the_checked_bytes, check_default_mismatch_fails,
    check_refuses_under_watcher, check_option_values_are_skipped, check_only_on_is_exempt,
    check_rig_is_asked_again, check_no_answer_is_its_own_case, check_rig_without_jobs_cannot_fail,
    check_unknown_job_counts_read_every_rig, check_default_reads_the_rigs_again, check_no_record_fails,
    check_default_silent_rig_is_discarded, check_default_rig_mismatch_fails,
    check_copies_gone_is_not_a_mismatch, check_local_put_back, check_what_to_do_at_the_start,
    check_what_to_do_later, check_no_manifest_names_the_affected_hashes, check_what_to_do_after_the_recheck,
    check_alert_names_the_rigs, check_failed_write_leaves_no_temporary_file,
    check_this_runs_folder_only, check_refused_start_drops_old_result, check_ready_gone_names_the_hand_start)}


@pytest.mark.parametrize("name", list(CHECKS))
def test_gate(name, tmp_path):
    CHECKS[name](live(), tmp_path)


def test_the_real_manifest_counts_jobs_per_node(tmp_path, monkeypatch):
    """The real scripts_coordinator.py writes the count the guard reads, also for a rig that gets none and
    for one whose job failed and was run again on localhost. Only the job itself and ssh are stand-ins."""
    import scripts_coordinator as SC
    monkeypatch.chdir(tmp_path)
    for f in ("clear_hip_cache_on_nodes", "warmup_rocm_on_nodes"):
        monkeypatch.setattr(SC, f, lambda *a: None)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_create_output_dirs", lambda self: None)

    def job(self, node, j, gpu_id):
        ok = node.is_localhost
        return SC.JobResult(job_id=j.job_id, node=node.hostname, gpu_id=gpu_id, success=ok, runtime=0.0,
                            output_file=j.expected_output)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_execute_job", job)
    (tmp_path / "c.json").write_text(json.dumps({"nodes": [
        {"hostname": h, "gpu_count": 1, "script_path": str(tmp_path), "python_env": "x"}
        for h in ("localhost", "rig-a", "rig-b")]}))
    (tmp_path / "j.json").write_text(json.dumps([
        {"job_id": f"j{i}", "script": "s.py", "args": [], "expected_output": f"o{i}.json"} for i in range(2)]))
    SC.ScriptsCoordinator(config_file="c.json", jobs_file="j.json").run()
    man, = tmp_path.rglob("scripts_run_manifest.json")
    code = live().split("<< 'SENT_JOBS_EOF'\n")[1].split("\nSENT_JOBS_EOF\n")[0]
    for n, want in (("2", "known localhost rig-a"), ("3", "")):       # 3: not this run's number of jobs
        p = subprocess.run([sys.executable, "-", "sent-jobs", str(man), n], input=code, text=True, capture_output=True)
        assert (p.returncode, p.stdout.strip()) == (0, want), p.stderr


@pytest.mark.parametrize("silent", [False, True])
def test_watcher_blocks_step3_while_a_rig_is_silent(silent, monkeypatch):
    """The WATCHER half of TODO_NO_ANSWER: the real preflight, where only one rig's ssh answer differs."""
    import preflight_check as P
    from agents import watcher_agent as W
    rigs = [dict(hostname=h, gpu_count=1, ramdisk_path="/x", ssh_user="u") for h in ("rig-a", "rig-b")]
    for name, got in (("_parse_nodes", rigs), ("check_gpu_health", {"all_healthy": True, "issues": []}),
                      ("check_login_linger", {"all_yes": True, "nodes": {"rig-a": 1, "rig-b": 1}}),
                      ("check_ramdisk", {"populated": True, "missing": []}),
                      ("check_step_inputs", {"all_present": True, "missing": []})):
        monkeypatch.setattr(P.PreflightChecker, name, lambda self, *a, _got=got, **k: _got)

    def ssh(cmd, **k):
        dead = silent and "rig-b" in cmd
        return subprocess.CompletedProcess(cmd, 255 if dead else 0, b"" if dead else b"OK\n", b"")
    monkeypatch.setattr(P.subprocess, "run", ssh)
    ok, msg = W.WatcherAgent.__new__(W.WatcherAgent)._run_preflight_check(3)
    assert ok is not silent, msg
    if silent:
        assert "SSH unreachable: ['rig-b']" in msg and W.classify_preflight_failure(msg) == "HARD", msg


def test_base_scores_the_old_files_silently(tmp_path):
    """The fault on the base script: rc 0, and the workers opened the default files, not the given."""
    run = tree(tmp_path, base())
    t, h = given(run, train=OTHER)
    p = go(run, t, h)
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-500:]
    opened = json.loads((run / "WORKER_OPENED.json").read_text())
    assert opened[0] == sha((run / DEFAULTS[0]).read_bytes()) != sha(t.read_bytes())


def test_loop_pinned_histories_are_refused(tmp_path):
    """The loop's own builder (agents/watcher_loop.derive_histories) into a cycle folder: exit 3."""
    from agents.watcher_loop import derive_histories
    run = tree(tmp_path, live())
    cyc = tmp_path / "cyc"
    cyc.mkdir()
    out = derive_histories(str(cyc), [{"date": "2022-01-01", "session": "midday", "draw": i % 1000}
                                      for i in range(400)])
    p = go(run, out["train"]["path"], out["holdout"]["path"])
    assert p.returncode == 3 and out["train"]["sha256"] in p.stdout and sent_nothing(run)


_CALL_T = '    _r3_guard "$_R3_TRAIN" "$R3_TRAIN_SHA" train_history.json\n'
_CALL_H = '    _r3_guard "$_R3_HOLDOUT" "$R3_HOLDOUT_SHA" holdout_history.json\n'
_IF = 'if [[ "$_I4C_APPLY" != "on" ]]; then\n    R3_TRAIN_SHA'
_UNSET = "unset _I4C_APPLY _I4C_DRY _I4C_ARGS _I4C_N _R3_TRAIN _R3_HOLDOUT\n"
_AFTER_PRELOAD = "    train_history.json \\\n    holdout_history.json\n\n# [one-dataset guard] off: the preload"
_DISPATCH = ('        "${_RC_WANT[holdout_history.json]:-$(_r3_sha holdout_history.json)}"\n'
             '    if [[ -n "$R3_CHANGED" ]]; then')
_NO_JOBS = ('if [[ " $STEP2_DOWN_NODES " == *" $NODE "* ]] ||\n'
            '                   [[ "$R3_SENT_JOBS" == known* && " $R3_SENT_JOBS " != *" $NODE "* ]]; then\n')
_ANY = 'if [[ -n "$R3_ERRORS" ]]; then'            # a mutant that lets runs with the folder's own files pass
_ANY_GIVEN = 'if [[ -n "$R3_ERRORS" && "$TRAIN_HISTORY" == /* ]]; then'
_NO_MANIFEST = '    if [[ ! -f "$R3_MANIFEST" ]]; then\n'
_NO_WRITE = "\nHISTORY_RECORD_EOF\n    then\n"
_SILENT = '        if [[ -n "${R3_NODES[no_answer]:-}" ]]; then'
_OTHER_BYTES = '        if [[ -n "${R3_NODES[mismatch]:-}" ]]; then'
_REREAD = 'R3_BAD=$(_ramdisk_recheck_node "$NODE" "$RAMDISK_DIR" train_history.json holdout_history.json)'
_SECOND = '"$(_r3_sha train_history.json)" "$(_r3_sha holdout_history.json)"\n    if [[ -n "$R3_CHANGED" ]]; then'


def below_the_preload(text):
    """The whole guard moved to just after the preload call (where s203a's draft was: too late)."""
    assert text.count(_IF) == text.count(_UNSET) == text.count(_AFTER_PRELOAD) == 1
    a, b = text.index(_IF), text.index(_UNSET) + len(_UNSET)
    block, rest = text[a:b], text[:a] + text[b:]
    at = rest.index(_AFTER_PRELOAD) + _AFTER_PRELOAD.index("\n\n") + 1
    return rest[:at] + block + rest[at:]


MUTANTS = [           # (name, check that must go red, old text or a function of the text, new text)
    ("guard_below_the_preload", "check_refuses_train", below_the_preload, None),
    ("guard_below_the_preload_missing", "check_refuses_missing_holdout", below_the_preload, None),
    ("missing_equals_missing", "check_refuses_missing_everywhere", ' || "$2" == "missing"', ""),
    ("train_argument_not_read", "check_refuses_train",
     '_R3_TRAIN="${_I4C_ARGS[$((_I4C_N + 1))]:-}"', ":"),
    ("holdout_argument_not_read", "check_refuses_missing_holdout",
     '_R3_HOLDOUT="${_I4C_ARGS[$((_I4C_N + 1))]:-}"', ":"),
    ("first_argument_wins", "check_last_argument_wins",
     '_R3_TRAIN="${_I4C_ARGS[$((_I4C_N + 1))]:-}"',
     '[[ -n "${_SEEN:-}" ]] || _R3_TRAIN="${_I4C_ARGS[$((_I4C_N + 1))]:-}"; _SEEN=1'),
    ("no_second_check", "check_changed_after_the_start", _SECOND, _SECOND.replace('[[ -n "$R3_CHANGED" ]]', "false")),
    # s245a: F1
    ("f1_not_compared_with_the_start", "check_pinned_both_replaced_before_dispatch", _DISPATCH,
     _DISPATCH.replace('[[ -n "$R3_CHANGED" ]]', "false")),
    ("f1_train_only", "check_pinned_both_replaced_before_dispatch", _DISPATCH,
     _DISPATCH.replace('"${_RC_WANT[holdout_history.json]:-$(_r3_sha holdout_history.json)}"', '"$R3_HOLDOUT_SHA"')),
    ("f1_copies_not_reread", "check_pinned_copies_replaced_after_dispatch", _REREAD, 'R3_BAD=""'),
    ("f1_rigs_not_reread", "check_pinned_rig_copy_replaced",
     _NO_JOBS, "if true; then\n" + _NO_JOBS.split("\n", 2)[2]),
    # s249a: B3, B4, B2, B6, B7 of attack s247a
    ("b3_one_try", "check_rig_is_asked_again", "R3_REREAD_TRIES=3\n", "R3_REREAD_TRIES=1\n"),
    ("b3_four_tries", "check_rig_is_asked_again", "R3_REREAD_TRIES=3\n", "R3_REREAD_TRIES=4\n"),
    ("b3_no_wait", "check_rig_is_asked_again", '                sleep "$R3_REREAD_WAIT_S"\n', ""),
    ("b3_rig_without_jobs_is_read", "check_rig_without_jobs_cannot_fail",
     '[[ "$R3_SENT_JOBS" == known* &&', '[[ "" == known* &&'),
    ("b3_rig_without_chunks_is_read", "check_rig_without_jobs_cannot_fail",
     'if [[ " $STEP2_DOWN_NODES " == *" $NODE "* ]] ||\n', 'if false ||\n'),
    ("b3_unknown_counts_as_no_jobs", "check_unknown_job_counts_read_every_rig",
     '"$R3_SENT_JOBS" == known* && ', ""),
    ("b3_any_count_is_believed", "check_unknown_job_counts_read_every_rig",
     "if sum(jobs.values()) == int(sys.argv[3]):", "if True:"),
    ("b4_no_answer_is_a_mismatch", "check_no_answer_is_its_own_case",
     '"UNAVAILABLE:"* ]]; then\n                R3_VALUE=no_answer',
     '"UNAVAILABLE:"* ]]; then\n                R3_VALUE=mismatch'),
    ("b4_no_answer_passes", "check_alert_names_the_rigs",                         # [B137] retargeted
     '            _r3_failed "$R3_WHAT" "check these rigs', '            : "$R3_WHAT" "check these rigs'),
    ("b4_recorded_as_matched", "check_alert_names_the_rigs",                      # [B137] retargeted
     '$R3_WHAT (${R3_SAID[no_answer]})"', '"'),
    ("b2_default_not_read_again", "check_default_reads_the_rigs_again", _NO_JOBS,
     'if [[ "$TRAIN_HISTORY" != /* ]] ||\n' + _NO_JOBS.split("\n", 1)[1]),
    ("b6_write_failure_only_warned", "check_no_record_fails",
     '        _r3_failed "the history sha256s were not recorded: writing', '        echo "WARNING: writing'),
    ("b7_no_manifest_only_warned", "check_no_record_fails",
     '        _r3_failed "the history sha256s were not recorded: there', '        echo "WARNING: there'),
    ("b6_b7_default_only_warns", "check_no_record_fails", _ANY, _ANY_GIVEN),
    # s245a: F2
    ("f2_warning_only", "check_changed_before_the_merge", "        printf '%s' \"$R3_ERRORS\"\n        exit 3\n",
     "        printf '%s' \"$R3_ERRORS\"\n"),
    ("f2_merge_change_silent", "check_changed_before_the_merge",
     '"$HOLDOUT_HISTORY" "$R3_MERGE_SHA" "$(_r3_sha', '"$HOLDOUT_HISTORY" "$R3_TRAIN_SHA" "$(_r3_sha'),
    ("f2_holdout_not_checked", "check_changed_before_the_merge",
     '"$R3_MERGE_SHA" "$(_r3_sha "$HOLDOUT_HISTORY")"', '"$R3_MERGE_SHA" "$R3_HOLDOUT_SHA"'),
    # [s295a] the EXIT trap removes the old result on every non-zero exit (it replaced the rm at each stop)
    ("f2_old_result_stays", "check_changed_before_the_merge",
     'then rm -f survivors_with_scores.json "$_S3_HISTORY_RECORD" "$_S3_HISTORY_RECORD.pending" || true; fi\n}\n_s3_on_signal',
     'then rm -f "$_S3_HISTORY_RECORD" "$_S3_HISTORY_RECORD.pending" || true; fi\n}\n_s3_on_signal'),
    ("f2_merge_reads_unchecked", "check_merge_uses_the_checked_bytes",
     'R3_BOUND_TRAIN_SHA="${R3_TRAIN_SHA:-}"', 'R3_BOUND_TRAIN_SHA=""'),
    # s277a: the wrong builds that survived attack s268a
    # [B137] retired: "default_silent_rig_passes" (a silent rig left out of R3_NODES[no_answer]); B137 leaves every
    # silent rig out of it on purpose and discards the rig (check_default_silent_rig_is_discarded)
    ("default_rig_mismatch_passes", "check_default_rig_mismatch_fails", _OTHER_BYTES,
     '        [[ "$TRAIN_HISTORY" == /* || "${R3_NODES[mismatch]:-}" == *localhost* ]] || unset "R3_NODES[mismatch]"\n'
     + _OTHER_BYTES),
    ("todo_silent_rig_always_left_out", "check_alert_names_the_rigs",          # [B137] retargeted
     "WATCHER's preflight blocks Step 3 while a rig is silent unless the preflight is missing or stops on an error, "
     "and a start by hand leaves a silent rig out but goes ahead only while localhost holds verified "
     "copies; another rig answering is not enough",
     "a rig that does not answer at the start is left out"),
    ("todo_silent_rig_unqualified", "check_alert_names_the_rigs",          # [B137] retargeted
     " unless the preflight is missing or stops on an error, and a start by hand leaves a silent rig "
     "out but goes ahead only while localhost holds verified copies; another rig answering is not enough",
     ", a start without WATCHER leaves a silent rig out"),
    # s316a: Beta R2 Q4, the hand start (localhost) and the missing-manifest fallback (affected files only)
    ("todo_hand_start_any_machine", "check_alert_names_the_rigs",          # [B137] retargeted
     "leaves a silent rig out but goes ahead only while localhost holds verified copies; another rig answering is "
     "not enough", "leaves a silent rig out when another machine answers"),
    ("todo_hand_start_no_localhost", "check_alert_names_the_rigs",          # [B137] retargeted
     "goes ahead only while localhost holds verified copies; another rig answering is not enough",
     "goes ahead while any machine holds verified copies"),
    ("no_manifest_todo_each_file", "check_no_manifest_names_the_affected_hashes",
     _NO_MANIFEST + '        R3_PUT_BACK="the earlier sha256 given for each under Details in this run\'s output"',
     _NO_MANIFEST + '        R3_PUT_BACK="the first sha256 of each file in this run\'s output"'),
    ("no_manifest_details_both_always", "check_no_manifest_names_the_affected_hashes",
     'R3_CHANGED_SHA="${R3_CHANGED_SHA:+$R3_CHANGED_SHA; }$path sha256 $was, now $now"',
     'R3_CHANGED_SHA="$1 sha256 $R3_TRAIN_SHA, now $3; $2 sha256 $R3_HOLDOUT_SHA, now $4"'),
    ("no_manifest_details_train_only", "check_no_manifest_names_the_affected_hashes",
     'R3_CHANGED_SHA="${R3_CHANGED_SHA:+$R3_CHANGED_SHA; }$path sha256 $was, now $now"',
     '[[ "$name" != train* ]] || R3_CHANGED_SHA="${R3_CHANGED_SHA:+$R3_CHANGED_SHA; }$path sha256 $was, now $now"'),
    ("no_manifest_details_now_not_was", "check_no_manifest_names_the_affected_hashes",
     'R3_CHANGED_SHA="${R3_CHANGED_SHA:+$R3_CHANGED_SHA; }$path sha256 $was, now $now"',
     'R3_CHANGED_SHA="${R3_CHANGED_SHA:+$R3_CHANGED_SHA; }$path sha256 $now, now $now"'),
    ("todo_mismatch_is_empty_talk", "check_default_rig_mismatch_fails", "make sure no other run uses $RAMDISK_DIR on "
     "these machines, then start Step 3 again, which copies the files afresh", "start Step 3 again"),
    ("todo_points_below_the_cut", "check_what_to_do_later",
     "history_inputs.train.sha256 and history_inputs.holdout.sha256 in $R3_MANIFEST", "the first sha256 below"),
    # s287a: Beta round 1 (Q5, Q6, Q8, Q9, Q10, finding 3)
    ("todo_any_sha256_in_history_inputs", "check_what_to_do_later",
     "history_inputs.train.sha256 and history_inputs.holdout.sha256 in $R3_MANIFEST",
     "the sha256 in history_inputs of $R3_MANIFEST"),
    ("todo_no_manifest_names_no_folder", "check_no_record_fails", "output with $LATEST_RUN and read", "output and read"),
    ("folder_newest_by_date", "check_this_runs_folder_only", 'LATEST_RUN="$_S3_MINE"\n',
     'LATEST_RUN=$(ls -td full_scoring_results/full_scoring_results_* 2>/dev/null | head -1)\n'),
    ("folder_without_manifest_counts", "check_this_runs_folder_only",     # [s295a] now: counts as written
     ' && "$_S3_L" != *" -" ]]; then', ' ]]; then'),
    ("two_folders_take_the_last", "check_this_runs_folder_only",
     'if [[ "$_S3_MINE" == *" "* || ( -n "$_S3_MINE" && -n "$_S3_WRITTEN" ) ]]; then',
     '_S3_MINE="${_S3_MINE##* }"\n_S3_WRITTEN=""\nif false; then'),
    ("no_folder_takes_the_newest", "check_this_runs_folder_only", 'LATEST_RUN="$_S3_MINE"\n',
     'LATEST_RUN="${_S3_MINE:-$(ls -td full_scoring_results/full_scoring_results_* 2>/dev/null | head -1)}"\n'),
    ("record_true_before_the_merge", "check_merge_uses_the_checked_bytes",
     '"matched": False if mismatch else None}', '"matched": False if mismatch else None if not_confirmed else True}'),
    ("merge_change_not_recorded", "check_merge_uses_the_checked_bytes",
     '        _r3_record(_r3_got, False, "mismatch"', '        (_r3_got, False, "mismatch"'),
    ("merge_unreadable_not_recorded", "check_merge_uses_the_checked_bytes",
     '        _r3_record(None, None, "not_confirmed"', '        (None, None, "not_confirmed"'),
    ("record_failure_passes", "check_merge_uses_the_checked_bytes", 'Details: {_r3_err}")\n        sys.exit(3)',
     'Details: {_r3_err}")'),
    ("merge_pass_not_recorded", "check_records_hashes", "    _r3_err = _r3_record(_r3_got, True)", "    _r3_err = None"),
    ("ready_gone_called_copies_gone", "check_copies_gone_is_not_a_mismatch", "R3_VALUE=ready_gone ", "R3_VALUE=copies_gone "),
    ("ready_gone_passes", "check_copies_gone_is_not_a_mismatch",
     '            _r3_failed "$R3_WHAT" "see whether', '            : "$R3_WHAT" "see whether'),
    # s321a: Beta R2 Q4 (owner 2026-12-12 09:59), the hand start on ready_gone
    ("ready_gone_todo_no_hand_start", "check_ready_gone_names_the_hand_start",
     'to copy them afresh; a start by hand needs verified copies on localhost, not just another rig answering"',
     'to copy them afresh"'),
    ("refused_start_keeps_old_result", "check_refused_start_drops_old_result",      # [s295a] the trap
     "trap _s3_on_exit EXIT\n", "\n"),
    ("dry_run_drops_old_result", "check_refused_start_drops_old_result",
     'if [[ $rc -ne 0 && "$_S3_KEEP_RESULT" != "true" ]]; then', 'if [[ $rc -ne 0 ]]; then'),
    ("todo_names_a_manifest_that_is_not_there", "check_what_to_do_later",
     _NO_MANIFEST + '        R3_PUT_BACK="the earlier sha256 given for each under Details in this run\'s output"   # [s316a; Beta R2 Q4] affected files only\n', _NO_MANIFEST),
    ("todo_names_a_record_that_was_not_written", "check_what_to_do_later",
     _NO_WRITE + '        R3_PUT_BACK="the earlier sha256 given for each under Details in this run\'s output"   # [s316a; Beta R2 Q4] affected files only\n', _NO_WRITE),
    ("todo_second_hash", "check_what_to_do_later",
     _NO_MANIFEST + '        R3_PUT_BACK="the earlier', _NO_MANIFEST + '        R3_PUT_BACK="the later'),   # [s316a] retargeted
    ("mark_holdout_only", "check_local_put_back",
     '"$RAMDISK_DIR/train_history.json" "$RAMDISK_DIR/holdout_history.json" 2>', '"$RAMDISK_DIR/holdout_history.json" 2>'),
    ("mark_mtime_not_ctime", "check_local_put_back", "'%n %i %s %z'", "'%n %i %s %y'"),
    ("default_merge_unchecked", "check_merge_uses_the_checked_bytes", 'R3_BOUND_TRAIN_SHA="${R3_TRAIN_SHA:-}"',
     'R3_BOUND_TRAIN_SHA="$([[ "$TRAIN_HISTORY" != /* ]] || echo "${R3_TRAIN_SHA:-}")"'),
    ("merge_unreadable_exit_0", "check_merge_uses_the_checked_bytes", 'Details: {e}")\n        sys.exit(3)',
     'Details: {e}")\n        sys.exit(0)'),
    ("default_mode_only_warns", "check_default_mismatch_fails", _ANY, _ANY_GIVEN),
    # s255a: copies gone, put back, what to do, the alert, the temporary file
    ("gone_is_a_mismatch", "check_copies_gone_is_not_a_mismatch", "R3_VALUE=copies_gone\n", "R3_VALUE=mismatch\n"),
    ("gone_passes", "check_copies_gone_is_not_a_mismatch",
     '            _r3_failed "$R3_WHAT" "check whether', '            : "$R3_WHAT" "check whether'),
    ("other_bytes_are_gone", "check_pinned_rig_copy_replaced", 'elif [[ "$R3_BAD" == *": sha256 "* ]]; then', "elif false; then"),
    ("put_back_not_seen", "check_local_put_back", '&& "$(_r3_mark)" != "$R3_MARK" ]]', '&& "" != "" ]]'),
    ("mark_without_the_change_time", "check_local_put_back", "'%n %i %s %z'", "'%n %i %s'"),
    ("step1_for_any_file", "check_what_to_do_at_the_start", '"$(dirname -- "$f")" -ef . && ', ""),
    ("step1_for_any_name", "check_what_to_do_later", '    for f in "$@"; do\n', '    for f in; do\n'),
    ("gone_file_is_a_mismatch", "check_what_to_do_later", '[[ "$R3_CHANGED" == *"was changed"* ]]', "true"),
    ("missing_called_changed", "check_what_to_do_later", '[[ "$now" == "missing" ]] && echo', "false && echo"),
    ("recheck_says_nothing", "check_what_to_do_after_the_recheck", " What to do: see the re-check", " See"),
    ("names_cut_silently", "check_alert_names_the_rigs", 'out="$out and $((${#n[@]} - 6)) more"', ":"),
    ("details_before_what_to_do", "check_alert_names_the_rigs", "nothing merged: $1. What to do: $2. Details: ${3//$'\\n'/; }",
     "nothing merged: $1. Details: ${3//$'\\n'/; }. What to do: $2"),
    ("temporary_file_stays", "check_failed_write_leaves_no_temporary_file", "        os.unlink(tmp)\n", "        pass\n"),
    # s245a: the three guard mutants of attack s232a that stayed green
    ("guard_off_under_watcher", "check_refuses_under_watcher", _IF,
     _IF.replace('"on" ]]', '"on" && "${WATCHER_MANAGED_RAMDISK:-0}" != 1 ]]')),
    ("values_not_skipped", "check_option_values_are_skipped",
     "--forward-survivors|--reverse-survivors)\n            _I4C_N=$((_I4C_N + 2))",
     "--forward-survivors|--reverse-survivors)\n            _I4C_N=$((_I4C_N + 1))"),
    ("only_the_word_off", "check_only_on_is_exempt", _IF, _IF.replace('!= "on"', '== "off"')),
    ("no_train_guard", "check_refuses_train", _CALL_T, ""),
    ("no_holdout_guard", "check_refuses_holdout", _CALL_H, ""),
    ("holdout_dry_run", "check_refuses_dry_run", _CALL_H,
     '    [[ "$_I4C_DRY" == "true" ]] ||' + _CALL_H[3:]),
    ("names_only", "check_refuses_train", '"$2" != "$want" || ', ""),
    ("bytes_only", "check_refuses_other_file_name",
     ' || "$(basename -- "$1")" != "$3"', ""),
    ("paths_not_bytes", "check_same_bytes_elsewhere_passes", '"$2" != "$want"', '"$1" != "$3"'),
    ("warning_only", "check_refuses_train", "$PWD/$3 sha256 $want\"\n        exit 3\n",
     "$PWD/$3 sha256 $want\"\n"),
    ("hash_of_default_twice", "check_refuses_holdout", 'R3_HOLDOUT_SHA=$(_r3_sha "$_R3_HOLDOUT")',
     "R3_HOLDOUT_SHA=$(_r3_sha holdout_history.json)"),
    ("on_guarded_too", "check_on_not_guarded", _IF, "if true; then\n    R3_TRAIN_SHA"),
    ("guard_after_generation", "check_refuses_train", _CALL_T,
     "    mkdir -p scoring_chunks; echo '[]' > scoring_jobs.json\n" + _CALL_T),
    ("not_recorded", "check_records_hashes", 'manifest["history_inputs"] =', "_unused ="),
    ("prints_on_normal_run", "check_normal_run_as_base", _CALL_T, _CALL_T + "    echo checked\n"),
]


@pytest.mark.parametrize("name,check,old,new", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutant(name, check, old, new, tmp_path):
    text = live()
    if callable(old):
        bad = old(text)
    else:
        assert text.count(old) == 1, f"mutant text found {text.count(old)} times"
        bad = text.replace(old, new)
    ok = subprocess.run(["bash", "-n"], input=bad, text=True, capture_output=True)
    assert ok.returncode == 0, f"the mutant is not valid bash: {ok.stderr}"      # red for the right reason
    with pytest.raises(AssertionError):
        CHECKS[check](bad, tmp_path)


def test_built_histories_reach_the_workers(tmp_path):
    """R1 and R3 together, as the retrain route (R2) will use them: a new version is built under the
    default names in the run folder, Step 3 passes the guard, and the workers open those bytes."""
    import datetime
    from utils.dataset_histories import build_histories, verify_histories
    run = tree(tmp_path, live())
    old = [sha((run / n).read_bytes()) for n in DEFAULTS]
    day = datetime.date(2022, 1, 1)
    ds = tmp_path / "v2.json"
    ds.write_text(json.dumps([{"date": (day + datetime.timedelta(days=i // 2)).isoformat(),
                               "session": ("midday", "evening")[i % 2], "draw": (i * 37) % 1000}
                              for i in range(400)]))
    rec = build_histories(str(ds), sha(ds.read_bytes()), str(run))
    p = go(run)
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-500:]
    opened = json.loads((run / "WORKER_OPENED.json").read_text())
    assert opened == [rec["train"]["sha256"], rec["holdout"]["sha256"]] != old
    assert manifest(run)["history_inputs"]["holdout"]["sha256"] == rec["holdout"]["sha256"]
    assert verify_histories(str(run), sha(ds.read_bytes())).ok
