#!/usr/bin/env python3
"""M1 item 20: Chapter 13 keeps `.previous_diagnostics.json` safe (P1 of
docs/drafts/grading_v1/ATTACK_GRADING_FIX6_20261130.md; P4 of docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md).

Each Chapter 13 run compares itself with the run before, read from that file. Rules proven here,
through both programs that write it (chapter_13_diagnostics.py and chapter_13_orchestrator.py --once):
  - a run killed or failing while it writes the file leaves the last complete one;
  - two runs at once cannot lose a miss: the second is refused before it grades or saves anything;
  - the daemon does not start a cycle it cannot lock: the new draw waits and is processed later;
  - only a file that is truly absent starts the count over: a lookup that fails stops the run;
  - a file that cannot be used stops the run, is left as it was, and the error names it;
  - an output may not be the file itself or its lock;
  - a good run writes the same bytes as before, and a dry run writes nothing and takes no lock.

CPU only, synthetic inputs in pytest's temporary folder. Real processes; the hooks below only hold,
kill or fail a run at a named point, and work on the code before the change too.

  python3 -m pytest -p no:cacheprovider tests/test_chapter13_previous_result.py
"""
import errno
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PREV = ".previous_diagnostics.json"
LOCK = PREV + ".lock"
ENTRIES = ("diagnostics", "orchestrator")

# argv: entry, hook, then the program's own arguments
BOOT = r"""
import fcntl, json, os, signal, sys, time
entry, hook, args = sys.argv[1], sys.argv[2], sys.argv[3:]
import chapter_13_diagnostics as D
P = D
if entry == "orchestrator":
    import chapter_13_orchestrator as P
real_dump, dumps = json.dump, [0]

def half_dump(obj, f, **kw):
    # the 1st json.dump of a run is the current output, the 2nd the previous diagnostics
    dumps[0] += 1
    if dumps[0] != 2:
        return real_dump(obj, f, **kw)
    text = json.dumps(obj, **kw)
    f.write(text[:len(text) // 2]); f.flush()
    if hook == "kill_half_written":
        os.kill(os.getpid(), signal.SIGKILL)
    raise OSError(28, "No space left on device (injected)")

if hook in ("kill_half_written", "fail_half_written"):
    json.dump = half_dump
elif hook == "hold_after_read":
    real = D.compute_prediction_validation           # runs right after the previous file is read
    def held(*a, **k):
        open("held", "w").close()
        end = time.time() + 60
        while not os.path.exists("go"):
            if time.time() > end:
                os._exit(97)
            time.sleep(0.02)
        return real(*a, **k)
    D.compute_prediction_validation = held
elif hook == "hold_before_save":
    real_s = P.save_diagnostics
    def held_s(*a, **k):
        open("held", "w").close()
        end = time.time() + 60
        while not os.path.exists("go"):
            if time.time() > end:
                os._exit(97)
            time.sleep(0.02)
        return real_s(*a, **k)
    P.save_diagnostics = held_s
elif hook == "fail_rename":
    def no_rename(*a, **k):
        raise OSError(5, "rename failed (injected)")
    os.replace = no_rename
elif hook in ("daemon", "daemon_lookup"):
    if hook == "daemon_lookup":                      # the first lookup of the previous file fails once
        real_l, looked = os.lstat, []
        def lstat_once(path, *a, **k):
            if not looked and os.path.basename(str(path)) == D.PREVIOUS_DIAGNOSTICS:
                looked.append(1)
                raise OSError(5, "Input/output error", str(path))
            return real_l(path, *a, **k)
        os.lstat = lstat_once
    real_t = P.Chapter13TriggerManager.evaluate_triggers
    def triggers(self, *a, **k):
        with open(D.PREVIOUS_DIAGNOSTICS + ".lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)      # an error here fails the cycle
        return real_t(self, *a, **k)
    P.Chapter13TriggerManager.evaluate_triggers = triggers
    P.HALT_FLAG = "agent_halt"                          # a stand-in: never the real /tmp name
    P.Chapter13Orchestrator(use_llm=False).run_daemon(poll_interval=0.2)
    sys.exit(0)
elif hook.startswith("lookup"):
    # one failing lookup (os.stat or os.lstat) of the previous file: "lookup <where> <errno> <n>".
    # where: "read" counts those made inside load_previous_diagnostics, "any" those of the whole run
    _, where, err, nth = hook.split()
    seen = [0]
    def faulty(real_l):
        def look(path, *a, **k):
            if isinstance(path, (str, os.PathLike)) and os.path.basename(path) == D.PREVIOUS_DIAGNOSTICS:
                f, inside = sys._getframe(1), where == "any"
                while f and not inside:
                    inside, f = f.f_code.co_name == "load_previous_diagnostics", f.f_back
                seen[0] += inside
                if inside and seen[0] == int(nth):
                    open("lookup_failed", "w").close()
                    raise OSError(int(err), os.strerror(int(err)), str(path))
            return real_l(path, *a, **k)
        return look
    os.stat, os.lstat = faulty(os.stat), faulty(os.lstat)
if hook == "log_generate" or hook.startswith("lookup"):
    real_g = P.generate_diagnostics
    def logged(*a, **k):
        open("generate_called", "w").close()
        return real_g(*a, **k)
    P.generate_diagnostics = logged
sys.argv = [P.__file__] + args
sys.exit(P.main())
"""


def make_folder(path, streak=None):
    """A working folder whose every run is a miss (the pool holds 1, the draw is 700)."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "prediction_pool.json").write_text(json.dumps({"predictions": [{"value": 1, "rank": 1}]}))
    (path / "lottery_history.json").write_text(json.dumps({"draws": [{"draw": 700}]}))
    if streak is not None:
        (path / PREV).write_text(json.dumps({"run_id": "seed", "pipeline_health": {
            "consecutive_misses": streak}}, indent=2))
    return path


def start(entry, d, *extra, hook="none"):
    args = ["--once", "--json", "--no-llm"] if entry == "orchestrator" else []
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO))
    return subprocess.Popen([sys.executable, "-c", BOOT, entry, hook, *args, *extra], cwd=str(d), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def finish(p):
    out = p.communicate(timeout=120)[0]
    return p.returncode, out


def run(entry, d, *extra, hook="none"):
    return finish(start(entry, d, *extra, hook=hook))


def last_cycle(d):
    return json.loads((d / "chapter13_cycle_history.jsonl").read_text().splitlines()[-1])


def failed(entry, d, rc):
    """The run said it failed: exit code, or for --once (exit 0 by today's convention) the cycle."""
    return rc != 0 if entry == "diagnostics" else last_cycle(d)["outcome"] == "error"


def streak(d):
    return json.loads((d / PREV).read_text())["pipeline_health"]["consecutive_misses"]


def temps(d):
    return sorted(x.name for x in d.iterdir() if ".tmp." in x.name)


def wait_for(path, p):
    end = time.time() + 60
    while not path.exists():
        assert p.poll() is None and time.time() < end, f"the held run ended early: {p.communicate()[0][-800:]}"
        time.sleep(0.02)


def module():
    sys.path.insert(0, str(REPO))
    import chapter_13_diagnostics
    return chapter_13_diagnostics


# ------------------------------------------------------------------ a crash or a failed write ----
@pytest.mark.parametrize("first_run", (False, True))
@pytest.mark.parametrize("entry", ENTRIES)
def test_killed_while_writing_leaves_the_last_complete_file(tmp_path, entry, first_run):
    """Broken rule: the file is cut in half and every later run stops until someone repairs it."""
    d = make_folder(tmp_path / "w", None if first_run else 1)
    before = None if first_run else (d / PREV).read_bytes()
    rc, out = run(entry, d, hook="kill_half_written")
    assert rc == -signal.SIGKILL, out[-800:]
    assert ((d / PREV).read_bytes() if (d / PREV).exists() else None) == before
    rc, out = run(entry, d)                          # no repair, and the dead run's lock is gone
    assert not failed(entry, d, rc), out[-800:]
    assert streak(d) == (0 if first_run else 2)        # a first run saves 0 (today's rule)


@pytest.mark.parametrize("hook", ("fail_half_written", "fail_rename"))
@pytest.mark.parametrize("entry", ENTRIES)
def test_failed_write_keeps_the_old_file_and_no_temporary(tmp_path, entry, hook):
    """Broken rule: a full disk destroys the comparison state, or leaves debris behind."""
    d = make_folder(tmp_path / "w", 1)
    before = (d / PREV).read_bytes()
    rc, out = run(entry, d, hook=hook)
    assert failed(entry, d, rc), out[-800:]
    assert (d / PREV).read_bytes() == before
    assert temps(d) == []


def test_sync_order_and_a_failed_folder_sync(tmp_path, monkeypatch):
    """File sync, rename, folder sync. If the folder sync fails the run says so and the complete new
    file stays. Broken rule: after a power loss a run that reported success may be gone."""
    D = module()
    monkeypatch.chdir(make_folder(tmp_path / "w", 1))
    events, real_fsync, real_replace, fail = [], os.fsync, os.replace, []

    def fsync(fd):
        kind = "folder" if os.path.isdir(f"/proc/self/fd/{fd}") else "file"
        events.append(f"sync {kind}")
        if kind == "folder" and fail:
            raise OSError(5, "injected")
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", lambda a, b: (events.append("rename"), real_replace(a, b))[1])
    D.save_diagnostics({"run_id": "one"}, archive=False)
    assert events == ["sync file", "rename", "sync folder"]
    fail.append(1)
    with pytest.raises(OSError, match="folder sync failed.*already counted"):
        D.save_diagnostics({"run_id": "two"}, archive=False)
    assert json.loads(Path(PREV).read_text()) == {"run_id": "two"}


# ------------------------------------------------------------------------- two runs at once ----
@pytest.mark.parametrize("hold", ("hold_after_read", "hold_before_save"))
@pytest.mark.parametrize("second", ENTRIES)
@pytest.mark.parametrize("first", ENTRIES)
def test_two_runs_at_once_lose_no_miss(tmp_path, first, second, hold):
    """The first run is held just after it read a streak of 0, or just before it saves (the lock must
    cover both ends); the second starts. Every run that
    says it succeeded must be in the streak. Broken rule: both read 0, both save 1, one miss is gone."""
    d = make_folder(tmp_path / "w", 0)
    a = start(first, d, hook=hold)
    wait_for(d / "held", a)
    rc_b, out_b = run(second, d)
    b_failed = failed(second, d, rc_b)
    other = make_folder(tmp_path / "other", 0)       # another folder is not held up
    rc_o, out_o = run(second, other)
    assert not failed(second, other, rc_o) and streak(other) == 1, out_o[-800:]
    (d / "go").touch()
    rc_a, out_a = finish(a)
    assert rc_a == 0 and "Cycle error" not in out_a, out_a[-800:]
    assert streak(d) == 1 + (not b_failed)
    assert b_failed and f"pid {a.pid}" in out_b, out_b[-800:]     # refused, naming the holder
    rc_b, out_b = run(second, d)                     # run again after the first ended
    assert not failed(second, d, rc_b) and streak(d) == 2, out_b[-800:]


@pytest.mark.parametrize("entry", ENTRIES)
def test_refused_run_grades_and_saves_nothing(tmp_path, entry):
    """Grades are written inside generate_diagnostics, so a refused run must stop before it. Broken
    rule: a refused run leaves a grade with no diagnostics beside it."""
    d = make_folder(tmp_path / "w", 1)
    before = (d / PREV).read_bytes()
    with open(d / LOCK, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        rc, out = run(entry, d, hook="log_generate")
    assert not (d / "generate_called").exists()
    assert failed(entry, d, rc), out[-800:]
    assert (d / PREV).read_bytes() == before and not (d / "post_draw_diagnostics.json").exists()


def start_daemon(d, hook="daemon"):
    """The real daemon loop on a folder where new_draw.flag is up; what it prints goes to a file."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO))
    with open(d / "daemon.log", "w") as log:
        return subprocess.Popen([sys.executable, "-c", BOOT, "orchestrator", hook], cwd=str(d),
                                env=env, stdout=log, stderr=subprocess.STDOUT)


def cycles(d):
    f = d / "chapter13_cycle_history.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def until(what, seconds=60):                         # ends at once when it is so; long, for a busy machine
    end = time.time() + seconds
    while not what() and time.time() < end:
        time.sleep(0.05)
    return what()


def stop(p):
    p.send_signal(signal.SIGTERM)
    try:
        return p.wait(timeout=30)
    finally:
        p.kill()


def new_draw(d):
    (d / "lottery_history.json").write_text(json.dumps({"draws": [
        {"draw": 700, "draw_id": "OLD"}, {"draw": 701, "draw_id": "NEW"}]}))
    (d / "new_draw.flag").write_text("x")


def test_daemon_refused_by_a_run_in_progress_keeps_the_new_draw(tmp_path):
    """s675a B1. A run by hand has read the draws; a new draw and its flag arrive; the daemon cannot
    have the lock. Broken rule: the daemon clears the flag and the new draw is never processed."""
    d = make_folder(tmp_path / "w", 0)
    a = start("diagnostics", d, hook="hold_before_save")
    wait_for(d / "held", a)
    new_draw(d)
    p = start_daemon(d)
    try:
        until(lambda: cycles(d) or "New draw kept" in (d / "daemon.log").read_text())
        time.sleep(1)                                # several more polls while the other run goes on
        (d / "go").touch()
        rc_a, out_a = finish(a)
        assert rc_a == 0, out_a[-800:]
        done = until(lambda: any(c["steps"].get("diagnostics", {}).get("draw_id") == "NEW"
                                 for c in cycles(d)) and not (d / "new_draw.flag").exists())
    finally:
        rc = stop(p)
    said = (d / "daemon.log").read_text()
    assert done, said[-1500:]
    assert rc == 0 and len(cycles(d)) == 1 and cycles(d)[0]["outcome"] != "error", said[-1500:]
    assert f"pid {a.pid}" in said and streak(d) == 2     # both runs are in the count


def test_daemon_with_an_unusable_lock_keeps_the_new_draw(tmp_path):
    """The lock cannot be taken at all (here a folder has its name). The daemon can still be stopped,
    the flag stays, and the draw is processed once the lock is repaired."""
    d = make_folder(tmp_path / "w", 0)
    (d / LOCK).mkdir()
    new_draw(d)
    p = start_daemon(d)
    try:
        until(lambda: cycles(d) or "New draw kept" in (d / "daemon.log").read_text())
    finally:
        rc = stop(p)
    assert rc == 0 and cycles(d) == [] and (d / "new_draw.flag").exists()
    assert f"New draw kept, trying again in 0.2s: Chapter 13 lock file {d / LOCK}" in (
        d / "daemon.log").read_text()
    (d / LOCK).rmdir()
    p = start_daemon(d)
    try:
        done = until(lambda: cycles(d) and not (d / "new_draw.flag").exists())
    finally:
        stop(p)
    assert done and cycles(d)[0]["steps"]["diagnostics"]["draw_id"] == "NEW" and streak(d) == 1
    assert cycles(d)[0]["outcome"] != "error", cycles(d)[0]   # the lock was free again at the triggers


def test_daemon_clears_the_flag_after_a_cycle_that_failed(tmp_path):
    """Control (green before too): a cycle that started and then failed still clears the flag."""
    d = make_folder(tmp_path / "w")
    (d / PREV).write_bytes(BAD["cut"])
    new_draw(d)
    p = start_daemon(d)
    try:
        until(lambda: cycles(d) and not (d / "new_draw.flag").exists())
        time.sleep(1)
    finally:
        rc = stop(p)
    assert rc == 0 and [c["outcome"] for c in cycles(d)] == ["error"]
    assert not (d / "new_draw.flag").exists()


@pytest.mark.parametrize("kind", ("link", "folder", "pipe"))
def test_unusable_lock_file_is_named(tmp_path, kind):
    """Broken rule: the run stops with a bare system error, or writes its name into another file."""
    d = make_folder(tmp_path / "w", 1)
    (d / "victim.txt").write_text("KEEP")
    {"link": lambda: (d / LOCK).symlink_to("victim.txt"), "folder": (d / LOCK).mkdir,
     "pipe": lambda: os.mkfifo(d / LOCK)}[kind]()
    rc, out = run("diagnostics", d)
    assert rc == 99 and f"lock file {d / LOCK} cannot be used" in out, out[-800:]
    assert streak(d) == 1 and (d / "victim.txt").read_text() == "KEEP"


def test_dry_run_takes_no_lock_and_writes_nothing(tmp_path):
    """Control (green before too): a dry run works beside a run that holds the lock."""
    d = make_folder(tmp_path / "w", 1)
    rc, out = run("diagnostics", d, "--dry-run")
    assert rc == 0, out[-800:]
    assert sorted(x.name for x in d.iterdir()) == sorted([PREV, "lottery_history.json", "prediction_pool.json"])
    with open(d / LOCK, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        rc, out = run("diagnostics", d, "--dry-run")
    assert rc == 0, out[-800:]


def test_lock_file_is_git_ignored():
    """Broken rule: the lock file a run leaves in the repository folder makes the tree dirty, and
    the gate-12 clean-tree check then refuses a launch."""
    assert LOCK in (REPO / ".gitignore").read_text().splitlines()


# ---------------------------------------------------------------- a file that cannot be used ----
BAD = {"cut": b'{"pipeline_health": {"consec', "two objects": b'{"run_id": "a"}{"run_id": "b"}',
       "not text": b"\xff\xfe\x00", "list": b"[]", "null": b"null", "section": b'{"pipeline_health": [1]}',
       "section 2": b'{"feature_diagnostics": 1}', "section 3": b'{"survivor_performance": "x"}',
       "deep": b"[" * 200000, "text count": b'{"pipeline_health": {"consecutive_misses": "x"}}',
       "null rate": b'{"pipeline_health": {"current_hit_rate": null}}',
       "text survivors": b'{"pipeline_health": {"survivor_count": "x"}}',
       "text entropy": b'{"feature_diagnostics": {"entropy": "x"}}',
       "features list": b'{"feature_diagnostics": {"top_features": [1]}}',
       "hits number": b'{"survivor_performance": {"hit_survivors": 3}}'}


@pytest.mark.parametrize("bad", sorted(BAD))
@pytest.mark.parametrize("entry", ENTRIES)
def test_unusable_file_stops_the_run_and_is_named(tmp_path, entry, bad):
    """Broken rule: the run stops with an error that does not say which file, or (a list or null)
    carries on as a first run and writes over the evidence."""
    d = make_folder(tmp_path / "w")
    (d / PREV).write_bytes(BAD[bad])
    rc, out = run(entry, d)
    assert failed(entry, d, rc), out[-800:]
    assert (d / PREV).read_bytes() == BAD[bad]
    said = out if entry == "diagnostics" else last_cycle(d)["error"]
    assert str(d / PREV) in said and "To repair" in said, said[-800:]
    if entry == "diagnostics":
        assert rc == 2
    else:
        assert "triggers" not in last_cycle(d)["steps"]
    (d / PREV).rename(d / "damaged.json")            # the repair the message gives
    rc, out = run(entry, d)
    assert not failed(entry, d, rc) and streak(d) == 0, out[-800:]


def test_read_error_names_the_file(tmp_path, monkeypatch):
    """A disk read error, not bad content: same stop, still an OSError (exit 99 as before)."""
    D = module()
    d = make_folder(tmp_path / "w", 1)
    monkeypatch.chdir(d)

    def broken(*a, **k):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(D, "load_json_safe", broken)
    with pytest.raises(OSError) as e:
        D.load_previous_diagnostics()
    assert str(d / PREV) in str(e.value) and "fix the permission" in str(e.value)


def folder_after_five_misses(path):
    d = make_folder(path)
    for _ in range(5):
        rc, out = run("diagnostics", d)
        assert rc == 0, out[-800:]
    assert streak(d) == 4                            # a first run saves 0 (today's rule)
    return d


def flags(d):
    return json.loads((d / "post_draw_diagnostics.json").read_text())["summary_flags"]


@pytest.mark.parametrize("nth", (1, 2))
@pytest.mark.parametrize("err", (errno.EIO, errno.EACCES), ids=("EIO", "EACCES"))
@pytest.mark.parametrize("entry", ENTRIES)
def test_failed_lookup_is_not_an_absent_file(tmp_path, entry, err, nth):
    """Beta X-M1-ITEM20 R1, Q1: five ordinary misses, then one storage error while the sixth run looks
    the file up to read it (1), or on the lookup after that one found it (2). Broken rule: the run
    reports success as a first run, saves 0 over a good file, and the miss-limit flag never comes."""
    d = folder_after_five_misses(tmp_path / "w")
    before = (d / PREV).read_bytes()
    rc, out = run(entry, d, hook=f"lookup read {err} {nth}")
    assert (d / "lookup_failed").exists()            # the fault was reached
    assert failed(entry, d, rc) and (d / PREV).read_bytes() == before, out[-800:]
    said = out if entry == "diagnostics" else last_cycle(d)["error"]
    assert f"{d / PREV} cannot be used" in said and "The file was left as it is" in said, said[-800:]
    assert "keep it; fix the permission or the disk fault" in said, said[-800:]
    assert rc == (99 if entry == "diagnostics" else 0)
    rc, out = run(entry, d)                          # an ordinary retry
    assert not failed(entry, d, rc) and streak(d) == 5, out[-800:]
    assert "CONSECUTIVE_MISS_LIMIT" in flags(d)


@pytest.mark.parametrize("entry", ENTRIES)
def test_no_single_failed_lookup_loses_the_count(tmp_path, entry):
    """The same error on the 1st, 2nd, 3rd ... lookup of the whole run, until a run makes fewer. Each
    run either stops and leaves the file alone, or succeeds with the right count. Broken rule: some
    other lookup (the check before the lock, the one before the save) still takes an error for "absent"."""
    d = folder_after_five_misses(tmp_path / "w")
    before, stops = (d / PREV).read_bytes(), 0
    for nth in range(1, 40):
        for name in ("lookup_failed", "generate_called"):
            (d / name).unlink(missing_ok=True)
        rc, out = run(entry, d, hook=f"lookup any {errno.EIO} {nth}")
        if not (d / "lookup_failed").exists():
            break
        if failed(entry, d, rc):
            stops += 1
            assert (d / PREV).read_bytes() == before and temps(d) == [], (nth, out[-800:])
            assert "cannot be used" in out, (nth, out[-800:])
        else:
            assert streak(d) == 5, (nth, out[-800:])
            (d / PREV).write_bytes(before)
        if nth == 1:                                 # the check before the lock: nothing graded yet
            assert failed(entry, d, rc) and not (d / "generate_called").exists(), out[-800:]
    else:
        pytest.fail("the faults never ran out")
    assert stops >= 4 and not failed(entry, d, rc) and streak(d) == 5, (stops, out[-800:])


@pytest.mark.parametrize("entry", ENTRIES)
def test_absent_file_still_starts_over(tmp_path, entry):
    """Control (green before too): a file that is truly gone is no error."""
    d = folder_after_five_misses(tmp_path / "w")
    (d / PREV).unlink()
    rc, out = run(entry, d)
    assert not failed(entry, d, rc) and streak(d) == 0, out[-800:]


def test_daemon_keeps_the_draw_when_the_first_lookup_fails(tmp_path):
    """The check before the cycle meets one storage error: the draw waits for the next poll."""
    d = make_folder(tmp_path / "w", 1)
    new_draw(d)
    p = start_daemon(d, "daemon_lookup")
    try:
        done = until(lambda: cycles(d) and not (d / "new_draw.flag").exists())
    finally:
        stop(p)
    said = (d / "daemon.log").read_text()
    assert done and said.count("New draw kept") == 1 and "looking it up failed" in said, said[-1500:]
    assert [c["outcome"] == "error" for c in cycles(d)] == [False] and streak(d) == 2


@pytest.mark.parametrize("dry", (False, True))
@pytest.mark.parametrize("kind", ("dangling link", "folder"))
def test_a_name_that_is_taken_is_not_absent(tmp_path, kind, dry):
    """A dangling link or a folder in the file's place stops the run, a dry run too. Broken rule: a dry
    run calls a dangling link a missing file and shows a first-run result."""
    d = make_folder(tmp_path / "w")
    (d / PREV).mkdir() if kind == "folder" else (d / PREV).symlink_to("nowhere.json")
    rc, out = run("diagnostics", d, *(["--dry-run"] if dry else []))
    assert rc == (99 if dry else 2) and f"{d / PREV} cannot be used" in out, out[-800:]
    assert (d / PREV).is_symlink() or (d / PREV).is_dir()
    assert not (d / "nowhere.json").exists() and not (d / "post_draw_diagnostics.json").exists()


def test_partial_previous_file_is_still_accepted(tmp_path):
    """Control (green before too): sections or values that are absent keep today's starting values."""
    for i, content in enumerate((b"{}", b'{"pipeline_health": {}, "feature_diagnostics": '
                                        b'{"top_features": null}}')):
        d = make_folder(tmp_path / f"w{i}")
        (d / PREV).write_bytes(content)
        rc, out = run("diagnostics", d)
        assert rc == 0 and streak(d) == i, out[-800:]


def test_missing_file_is_not_called_a_first_run(tmp_path):
    """The file is removed after a run. The run rebuilds it with today's starting values, and the
    text does not claim a first run. Broken rule: a lost comparison looks normal."""
    d = make_folder(tmp_path / "w")
    assert run("diagnostics", d)[0] == 0
    (d / PREV).unlink()
    rc, out = run("diagnostics", d)
    assert rc == 0, out[-800:]
    saved = json.loads((d / PREV).read_text())
    assert saved["input_sha256"]["previous_diagnostics"]["sha256"] is None
    assert "is missing" in out and "or the file was removed" in out


# ------------------------------------------------------------------- outputs and special files ----
@pytest.mark.parametrize("kind", ("name", "symlink", "hard link", "lock"))
def test_output_may_not_be_the_previous_file(tmp_path, kind):
    """Broken rule: `--output` writes the current result in place over the protected file, or over
    the lock."""
    d = make_folder(tmp_path / "w", 1)
    before = (d / PREV).read_bytes()
    target = {"name": "./" + PREV, "lock": LOCK}.get(kind, "out.json")
    if kind == "symlink":
        (d / target).symlink_to(PREV)
    elif kind == "hard link":
        os.link(d / PREV, d / target)
    rc, out = run("diagnostics", d, "--output", target, hook="log_generate")
    assert rc == 2 and "is the same file as" in out, out[-800:]
    assert (d / PREV).read_bytes() == before and not (d / "generate_called").exists()


def test_archive_may_not_be_the_previous_file(tmp_path, monkeypatch):
    """Same for the archive name a run is about to use; nothing is written first."""
    D = module()
    d = make_folder(tmp_path / "w", 1)
    monkeypatch.chdir(d)
    (d / "diagnostics_history").mkdir()
    os.link(PREV, "diagnostics_history/20260102_030405_diagnostics.json")
    before = Path(PREV).read_bytes()
    with pytest.raises(ValueError, match="is the same file as"):
        D.save_diagnostics({"generated_at": "2026-01-02T03:04:05+00:00"})
    assert Path(PREV).read_bytes() == before and not Path("post_draw_diagnostics.json").exists()


@pytest.mark.parametrize("kind", ("folder", "pipe"))
def test_special_previous_file_is_refused_and_named(tmp_path, kind):
    """Broken rule: a pipe under that name hangs the run, a folder stops it without a repair text."""
    d = make_folder(tmp_path / "w")
    (d / PREV).mkdir() if kind == "folder" else os.mkfifo(d / PREV)
    p = start("diagnostics", d)
    try:
        out = p.communicate(timeout=20)[0]
    finally:
        p.kill()
    assert p.returncode == 2 and str(d / PREV) in out and "To repair" in out, out[-800:]


@pytest.mark.parametrize("entry", ENTRIES)
def test_linked_previous_file_is_refused(tmp_path, entry):
    """A rename would replace the link and leave its target stale. Broken rule: two places each
    believe they hold the previous result."""
    d = make_folder(tmp_path / "w", 1)
    (d / PREV).rename(d / "elsewhere.json")
    (d / PREV).symlink_to("elsewhere.json")
    before = (d / "elsewhere.json").read_bytes()
    rc, out = run(entry, d)
    assert failed(entry, d, rc), out[-800:]
    assert (d / PREV).is_symlink() and (d / "elsewhere.json").read_bytes() == before


# ------------------------------------------------------------------- what must not change ----
def test_same_bytes_and_permissions(tmp_path, monkeypatch):
    """Control (green before too): the saved bytes, the archive and the permission bits."""
    D = module()
    monkeypatch.chdir(make_folder(tmp_path / "w"))
    diag = {"b": 1, "a": "é\u2028", "x": float("nan"), "n": [1.5, None],
            "generated_at": "2026-01-02T03:04:05+00:00"}
    old = os.umask(0o027)
    try:
        assert D.save_diagnostics(diag) == ("post_draw_diagnostics.json",
                                            "diagnostics_history/20260102_030405_diagnostics.json")
        assert os.stat(PREV).st_mode & 0o777 == 0o640              # first write: the umask
        os.chmod(PREV, 0o604)
        D.save_diagnostics(diag)
    finally:
        os.umask(old)
    want = json.dumps(diag, indent=2).encode()
    for p in (PREV, "post_draw_diagnostics.json", "diagnostics_history/20260102_030405_diagnostics.json"):
        assert Path(p).read_bytes() == want, p
    assert os.stat(PREV).st_mode & 0o777 == 0o604                  # kept


@pytest.mark.parametrize("entry", ENTRIES)
def test_runs_one_after_another_count_as_before(tmp_path, entry):
    """Control (green before too): three runs from nothing give 0, 1, 2 (a
    first run has nothing to add to); all three outputs agree."""
    d = make_folder(tmp_path / "w")
    for want in (0, 1, 2):
        rc, out = run(entry, d)
        assert not failed(entry, d, rc) and streak(d) == want, out[-800:]
        assert (d / PREV).read_bytes() == (d / "post_draw_diagnostics.json").read_bytes()
    assert temps(d) == []
