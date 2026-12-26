#!/usr/bin/env python3
"""M1 item 20 part b: one storage error is not "no file" (s748a B1, B2). Rules proven here:
  - one draw is counted once by the daemon, whichever call on new_draw.flag or on the cycle history
    fails after the count is saved, and the log says so;
  - a flag raised for another draw in the meantime is processed;
  - a failed look at a halt file does not let the daemon run through a halt;
  - a prediction pool that cannot be looked up or read stops the run and saves nothing; an ordinary
    retry gives the right count; a pool that is truly absent is an empty pool, as before;
  - a cooldown state that cannot be looked up or read stops the run before it grades; it is not "no
    cooldown", which lets a trigger fire early;
  - an error that stops a cycle names its file and says what a person does; who follows the daemon's log
    to the letter counts the draw once (l078a B1);
  - a retrain that another program records between two cycles, or inside one before its save, is kept
    (l078a B2); a retrain the daemon knew is not forgotten when the file is gone, not whole or older, and
    another program's damage is never written over (l112a B1, B2);
  - one, two or three stop signals inside any log write end the daemon and lose no draw (l078a B3).

CPU only, made-up inputs in pytest's temporary folder, real processes. Each fault is raised by the
call itself (os.stat, open, read, os.remove, os.replace), once unless said otherwise.

  python3 -m pytest -p no:cacheprovider tests/test_chapter13_storage_errors.py
"""
import errno
import json
import os
import signal
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_chapter13_previous_result import (ENTRIES, PREV, REPO, cycles, failed, last_cycle,  # noqa: E402
                                            make_folder, new_draw, run as plain_run, stop, streak, until)

FLAG, POOL, HISTORY = "new_draw.flag", "prediction_pool.json", "chapter13_cycle_history.jsonl"
ERRNOS = (errno.EIO, errno.EACCES, errno.ESTALE)
COOLDOWN = ".chapter13_cooldown_state.json"

# argv: mode (daemon, diagnostics, orchestrator, triggers), the faults as JSON, then the program's arguments.
# A fault: call, file (base name), err, nth (which call fails, from 1), inside (only below this
# function), while (fails for as long as this file is there, in place of once). Beside the calls by
# name: "sync" is the sync of the folder ".", "write" is the first write to a file
BOOT = r"""
import builtins, json, os, sys
mode, faults, args = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3:]
import chapter_13_diagnostics as D
P = D
if mode == "triggers":
    import chapter_13_triggers as P
elif mode != "diagnostics":
    import chapter_13_orchestrator as P
    P.HALT_FLAG = "agent_halt"                       # not the real /tmp name
real_open, real_stat = builtins.open, os.stat

def below(name):
    f = sys._getframe(3)
    while f and f.f_code.co_name != name:
        f = f.f_back
    return f is not None

def hit(call, path):
    for x in faults:
        if (x["call"] != call or not isinstance(path, (str, os.PathLike))
                or os.path.basename(path) != x["file"] or (x.get("inside") and not below(x["inside"]))):
            continue
        x["seen"] = x.get("seen", 0) + 1
        if x.get("while"):
            try:
                real_stat(x["while"])
            except FileNotFoundError:
                continue
        elif x["seen"] != x.get("nth", 1):
            continue
        with real_open("fault_reached", "a") as f:
            f.write(call + "\n")
        raise OSError(x["err"], os.strerror(x["err"]), str(path))

def faulty(call, real, arg=0):
    def g(*a, **k):
        hit(call, a[arg] if len(a) > arg else None)
        return real(*a, **k)
    return g

class BadRead:
    def __init__(self, f, path): self.f, self.path = f, path
    def __enter__(self): return self
    def __exit__(self, *a): self.f.close()
    def read(self, *a):
        hit("read", self.path)
        return self.f.read(*a)
    def write(self, *a):
        hit("write", self.path)
        return self.f.write(*a)
    def fileno(self): return self.f.fileno()
    def flush(self): self.f.flush()

def opened(path, *a, **k):
    hit("open", path)
    f = real_open(path, *a, **k)
    bad = any(x["call"] in ("read", "write") and os.path.basename(str(path)) == x["file"] for x in faults)
    return BadRead(f, path) if bad else f

os.stat, os.remove, builtins.open = faulty("stat", os.stat), faulty("remove", os.remove), opened
os.replace = faulty("replace", os.replace, 1)
import stat as S
real_sync = os.fsync
def sync(fd):
    if S.S_ISDIR(os.fstat(fd).st_mode):
        hit("sync", ".")
    return real_sync(fd)
os.fsync = sync
if any(a.startswith("signals=") for a in args):      # signals=N,K: K stop signals inside the N-th write
    import io, logging, signal
    at, many = map(int, next(a for a in args if a.startswith("signals="))[8:].split(","))
    n = [0]
    class Raw(io.RawIOBase):
        def __init__(self, fd): self.fd = fd
        def writable(self): return True
        def write(self, b):
            n[0] += 1
            if n[0] == at:
                with real_open("fault_reached", "a") as f:
                    f.write("signal\n")
                for _ in range(many):
                    os.kill(os.getpid(), signal.SIGTERM)
                    len(b)                           # the handler runs here, inside the write
            return os.write(self.fd, b)
    sys.stdout, sys.stderr = (io.TextIOWrapper(io.BufferedWriter(Raw(fd)), encoding="utf-8", line_buffering=True)
                              for fd in (1, 2))
    for h in logging.getLogger().handlers:
        h.setStream(sys.stderr)
if mode != "daemon":
    sys.argv = [P.__file__] + args
    sys.exit(P.main())
for a in args:                                       # retrain_at=WHERE: another program's save inside the cycle
    if a.startswith("retrain_at="):
        def spoiled(real, text=os.environ["RETRAIN"], done=[]):
            def g(self, *x, **k):
                if not done:
                    done.append(1)
                    with real_open(".chapter13_cooldown_state.json", "w") as f:
                        f.write(text)
                return real(self, *x, **k)
            return g
        name = a[11:]
        setattr(P.Chapter13TriggerManager, name, spoiled(getattr(P.Chapter13TriggerManager, name)))
if "raise_flag_in_cycle" in args:
    real_t, raised = P.Chapter13TriggerManager.evaluate_triggers, []
    def triggers(self, *a, **k):                     # runs after the save, inside the cycle
        if not raised:
            raised.append(1)
            with real_open("lottery_history.json", "w") as f:
                json.dump({"draws": [{"draw": 700, "draw_id": "NEW"}, {"draw": 702, "draw_id": "NEXT"}]}, f)
            with real_open("new_draw.flag", "w") as f:
                f.write("next")
        return real_t(self, *a, **k)
    P.Chapter13TriggerManager.evaluate_triggers = triggers
kw = {"pool_source": "sealed"} if "sealed" in args else {}
if kw:                                               # the sealed route's message only: grade as legacy
    real_g = P.generate_diagnostics
    P.generate_diagnostics = lambda **k: real_g()
P.Chapter13Orchestrator(use_llm=False, policies_path="watcher_policies.json", **kw).run_daemon(poll_interval=0.1)
"""


def boot(d, mode, faults, *args):
    return ([sys.executable, "-c", BOOT, mode, json.dumps(faults), *args],
            dict(cwd=str(d), stderr=subprocess.STDOUT,
                 env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO))))


def once(d, entry, faults, *args):
    named = [] if entry == "diagnostics" else ["--policies", "watcher_policies.json"]  # diagnostics takes it from the cwd
    cmd, kw = boot(d, entry, faults, *(["--once", "--json", "--no-llm"] if entry == "orchestrator" else []), *named, *args)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, timeout=60, **kw)
    return p.returncode, p.stdout


class Daemon:
    def __init__(self, d, faults, *args):
        self.d, (cmd, kw) = d, boot(d, "daemon", faults, *args)
        with open(d / "daemon.log", "w") as log:
            self.p = subprocess.Popen(cmd, stdout=log, **kw)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        stop(self.p)

    def said(self):
        return (self.d / "daemon.log").read_text()

    def polls_on(self):
        """The daemon has gone round several times more: what it would repeat, it has repeated."""
        until(lambda: False, 0.6)


def graded(d):
    """The draw id of every counted run, in order (each count is archived under its own second)."""
    return [c["steps"].get("diagnostics", {}).get("draw_id") for c in cycles(d)]


def one_draw(tmp_path):
    d = make_folder(tmp_path / "w", 4)
    new_draw(d)
    return d


# ------------------------------------------------------------------------------- the daemon ----
@pytest.mark.parametrize("err", ERRNOS)
@pytest.mark.parametrize("fault", (dict(call="stat", file=FLAG, inside="_clear_new_draw_flag"),
                                   dict(call="remove", file=FLAG), dict(call="open", file=HISTORY)),
                         ids=("flag look", "flag removal", "cycle history"))
def test_one_draw_is_counted_once(tmp_path, fault, err):
    """Broken rule: the flag stays, the next poll counts the same draw again (4 to 6)."""
    d = one_draw(tmp_path)
    with Daemon(d, [dict(fault, err=err)]) as p:
        until(lambda: (d / "fault_reached").exists() and not (d / FLAG).exists())
        p.polls_on()
    said = p.said()
    assert (d / "fault_reached").exists() and not (d / FLAG).exists(), said[-1500:]
    assert said.count("CHAPTER 13 DIAGNOSTICS —") == 1 and streak(d) == 5, said[-1500:]
    assert f"The draw of {d / FLAG} is already counted" in said, said[-1500:]
    assert "fix the permission or the disk fault" in said and "by hand" in said
    assert os.strerror(err) in said and "no new cycle" in said


def test_no_single_failed_look_at_the_flag_counts_twice_or_loses_the_draw(tmp_path):
    """The 1st, 2nd ... look at the flag fails, and the log says so. A processed draw makes two: the
    poll, the removal; the 3rd is the next poll's."""
    for nth in (1, 2, 3):
        d = make_folder(tmp_path / f"w{nth}", 4)
        new_draw(d)
        with Daemon(d, [dict(call="stat", file=FLAG, err=errno.EIO, nth=nth)]) as p:
            until(lambda: cycles(d) and not (d / FLAG).exists())
            p.polls_on()
        assert (d / "fault_reached").exists() and "Input/output error" in p.said(), (nth, p.said()[-1500:])
        assert streak(d) == 5 and graded(d) == ["NEW"] and not (d / FLAG).exists(), (nth, p.said()[-1500:])


def test_a_newer_flag_is_processed_while_the_old_one_cannot_be_removed(tmp_path):
    """The removal fails for as long as `stuck` is there. Broken rule: the daemon takes the flag of
    the next draw for the one it has already counted, and that draw is lost."""
    d = one_draw(tmp_path)
    (d / "stuck").touch()
    with Daemon(d, [dict(call="remove", file=FLAG, err=errno.EACCES, **{"while": "stuck"})]) as p:
        until(lambda: p.said().count("already counted") >= 3)
        assert streak(d) == 5 and graded(d) == ["NEW"], p.said()[-1500:]
        (d / "lottery_history.json").write_text(json.dumps({"draws": [
            {"draw": 701, "draw_id": "NEW"}, {"draw": 702, "draw_id": "NEXT"}]}))
        (d / FLAG).write_text("x")                   # same text, same file, written in place
        until(lambda: len(cycles(d)) == 2)
        p.polls_on()
        assert streak(d) == 6 and graded(d) == ["NEW", "NEXT"], p.said()[-1500:]
        assert (d / FLAG).exists()
        (d / "stuck").unlink()
        until(lambda: not (d / FLAG).exists())
        p.polls_on()
    assert not (d / FLAG).exists() and streak(d) == 6 and graded(d) == ["NEW", "NEXT"], p.said()[-1500:]


@pytest.mark.parametrize("call", ("stat", "remove"))
def test_a_flag_raised_during_the_cycle_survives_the_fault(tmp_path, call):
    """The next draw comes after this one is saved and before the flag is cleared; the clearing
    fails. Both draws are counted, each once."""
    d = one_draw(tmp_path)
    fault = dict(call=call, file=FLAG, err=errno.EIO, inside="_clear_new_draw_flag")
    with Daemon(d, [fault], "raise_flag_in_cycle") as p:
        until(lambda: len(cycles(d)) == 2 and not (d / FLAG).exists())
        p.polls_on()
    assert streak(d) == 6 and graded(d) == ["NEW", "NEXT"], p.said()[-1500:]
    assert not (d / FLAG).exists()


def test_a_draw_that_was_not_saved_is_tried_again(tmp_path):
    """Control (green before too): a full disk fails the save and the cycle history. Nothing was
    counted, so the flag stays for the next poll. Broken rule: "already counted" said of such a draw."""
    d = one_draw(tmp_path)
    with Daemon(d, [dict(call="replace", file=PREV, err=errno.ENOSPC),
                    dict(call="open", file=HISTORY, err=errno.ENOSPC)]) as p:
        until(lambda: cycles(d) and not (d / FLAG).exists())
        p.polls_on()
    assert (d / "fault_reached").read_text().split() == ["replace", "open"]
    assert streak(d) == 5 and graded(d) == ["NEW"] and "already counted" not in p.said(), p.said()[-1500:]


@pytest.mark.parametrize("err", ERRNOS)
@pytest.mark.parametrize("halt", (".chapter13_halt", "agent_halt"))
def test_a_failed_look_does_not_lift_a_halt(tmp_path, halt, err):
    """Broken rule: one storage error reads as "no halt" and the daemon counts a draw during a halt."""
    d = one_draw(tmp_path)
    (d / halt).write_text("stop")
    with Daemon(d, [dict(call="stat", file=halt, err=err)]) as p:
        until(lambda: p.said().count("Safety check failed") >= 2)
        assert (d / "fault_reached").exists() and streak(d) == 4 and cycles(d) == [], p.said()[-1500:]
        assert (d / FLAG).exists() and f"looking up {d / halt} failed" in p.said()
        (d / halt).unlink()                          # lifted by a person: the draw is still there
        until(lambda: cycles(d) and not (d / FLAG).exists())
    assert streak(d) == 5 and graded(d) == ["NEW"], p.said()[-1500:]


# ----------------------------------------------------------------------- the prediction pool ----
def hit_folder(tmp_path):
    d = make_folder(tmp_path / "w", 4)
    (d / POOL).write_text(json.dumps({"predictions": [{"value": 700, "rank": 1}]}))
    return d


@pytest.mark.parametrize("err", ERRNOS)
@pytest.mark.parametrize("call", ("stat", "open", "read"))
@pytest.mark.parametrize("entry", ENTRIES)
def test_pool_with_a_storage_error_stops_the_run(tmp_path, entry, call, err):
    """Broken rule: a hit is saved as a miss (5 in place of 0), exit 0, no error."""
    d = hit_folder(tmp_path)
    before = (d / PREV).read_bytes()
    rc, out = once(d, entry, [dict(call=call, file=POOL, err=err)])
    assert (d / "fault_reached").exists() and failed(entry, d, rc), out[-800:]
    assert rc == (99 if entry == "diagnostics" else 0)
    assert (d / PREV).read_bytes() == before and not (d / "post_draw_diagnostics.json").exists()
    assert not (d / "diagnostics_history").exists()
    said = out if entry == "diagnostics" else last_cycle(d)["error"]
    assert f"prediction pool {d / POOL} cannot be read" in said and os.strerror(err) in said, said[-800:]
    assert "fix the permission or the disk fault, then run the same command again" in said
    rc, out = plain_run(entry, d)                    # an ordinary retry
    assert not failed(entry, d, rc) and streak(d) == 0, out[-800:]


@pytest.mark.parametrize("err", (errno.EIO, errno.ENOENT))
@pytest.mark.parametrize("entry", ENTRIES)
def test_pool_found_and_then_not_found_stops_the_run(tmp_path, entry, err):
    """The look after the one that found it fails, or finds nothing."""
    d = hit_folder(tmp_path)
    rc, out = once(d, entry, [dict(call="stat", file=POOL, err=err, nth=2)])
    assert (d / "fault_reached").exists() and failed(entry, d, rc) and streak(d) == 4, out[-800:]
    assert f"prediction pool {d / POOL} cannot be read" in out


@pytest.mark.parametrize("call", ("stat", "read"))
def test_pool_with_a_storage_error_in_the_daemon(tmp_path, call):
    """Beta's sequence: four misses, a hit whose pool fails once, then the next draw, a miss; nobody runs
    anything by hand. Broken rule: the flag is thrown away, the hit is never counted, the streak goes 4, 5."""
    d = hit_folder(tmp_path)
    (d / FLAG).write_text("x")
    with Daemon(d, [dict(call=call, file=POOL, err=errno.EIO)]) as p:
        until(lambda: cycles(d) and not (d / FLAG).exists())
        p.polls_on()
        assert streak(d) == 0 and [c["outcome"] == "error" for c in cycles(d)] == [True, False], p.said()[-1500:]
        next_draw(d)
        (d / FLAG).write_text("next")
        until(lambda: len(cycles(d)) == 3 and not (d / FLAG).exists())
        p.polls_on()
    assert streak(d) == 1 and graded(d) == [None, "draw_1", "NEXT"], p.said()[-1500:]
    assert f"Cycle error: prediction pool {d / POOL} cannot be read" in p.said()
    assert p.said().count("is still there, so do nothing for this draw: the daemon tries it again") == 1


def test_dry_run_with_a_pool_storage_error_stops(tmp_path):
    d = hit_folder(tmp_path)
    rc, out = once(d, "diagnostics", [dict(call="stat", file=POOL, err=errno.EIO)], "--dry-run")
    assert rc == 99 and "cannot be read" in out and "DRY RUN" not in out, out[-800:]


@pytest.mark.parametrize("kind", ("gone", "dangling link", "below a file"))
def test_absent_pool_is_an_empty_pool(tmp_path, kind):
    """Control (green before too): truly absent is no error; the run counts a miss, as on main."""
    d = hit_folder(tmp_path)
    (d / POOL).unlink()
    args = []
    if kind == "dangling link":
        (d / POOL).symlink_to("nowhere.json")
    elif kind == "below a file":
        args = ["--predictions", "lottery_history.json/pool.json"]
    rc, out = once(d, "diagnostics", [], *args)
    assert rc == 0 and streak(d) == 5 and "Predictions: 0 loaded" in out, out[-800:]
    saved = json.loads((d / PREV).read_text())
    assert saved["input_sha256"]["prediction_pool"]["sha256"] is None


def test_model_meta_is_not_on_the_counted_path(tmp_path):
    """Control (green before too): it moves no grade, count or trigger, so its failed look stops nothing."""
    d = hit_folder(tmp_path)
    (d / "best_model.meta.json").write_text(json.dumps({"model_type": "x"}))
    rc, out = once(d, "diagnostics", [dict(call="stat", file="best_model.meta.json", err=errno.EIO)])
    assert (d / "fault_reached").exists() and rc == 0 and streak(d) == 0, out[-800:]


# ------------------------------------------------ planted faults of attack l063a that stayed green ----
def next_draw(d):
    (d / "lottery_history.json").write_text(json.dumps({"draws": [
        {"draw": 701, "draw_id": "NEW"}, {"draw": 702, "draw_id": "NEXT"}]}))


def test_a_flag_moved_into_place_with_the_same_time_and_size_is_new(tmp_path):
    """X1. Broken rule: only time and size are compared, and the next draw is lost."""
    d = one_draw(tmp_path)
    (d / "stuck").touch()
    with Daemon(d, [dict(call="remove", file=FLAG, err=errno.EACCES, **{"while": "stuck"})]) as p:
        until(lambda: "is already counted" in p.said())
        next_draw(d)
        old = (d / FLAG).stat()
        (d / "f.tmp").write_bytes((d / FLAG).read_bytes())
        os.utime(d / "f.tmp", ns=(old.st_atime_ns, old.st_mtime_ns))
        os.replace(d / "f.tmp", d / FLAG)
        until(lambda: len(cycles(d)) == 2)
        p.polls_on()
    assert streak(d) == 6 and graded(d) == ["NEW", "NEXT"], p.said()[-1500:]


def test_a_halt_does_not_make_the_daemon_forget_a_counted_flag(tmp_path):
    """X4. The removal fails, a halt comes and goes. Broken rule: the draw counts again after it."""
    d = one_draw(tmp_path)
    (d / "stuck").touch()
    with Daemon(d, [dict(call="remove", file=FLAG, err=errno.EACCES, **{"while": "stuck"})]) as p:
        until(lambda: "is already counted" in p.said())
        (d / ".chapter13_halt").write_text("stop")
        until(lambda: p.said().count("Safety check failed") >= 2)
        (d / ".chapter13_halt").unlink()
        p.polls_on()
        (d / "stuck").unlink()
        until(lambda: not (d / FLAG).exists())
        p.polls_on()
    assert not (d / FLAG).exists() and streak(d) == 5 and graded(d) == ["NEW"], p.said()[-1500:]


def test_folder_sync_and_history_fail_together(tmp_path):
    """X6. The file was replaced, so the draw is counted, whatever fails after it."""
    d = one_draw(tmp_path)
    with Daemon(d, [dict(call="sync", file=".", err=errno.EIO), dict(call="open", file=HISTORY, err=errno.EIO)]) as p:
        until(lambda: (d / "fault_reached").exists() and not (d / FLAG).exists())
        p.polls_on()
    assert (d / "fault_reached").read_text().split() == ["sync", "open"], p.said()[-1500:]
    assert streak(d) == 5 and p.said().count("CHAPTER 13 DIAGNOSTICS —") == 1, p.said()[-1500:]
    assert "This cycle had already saved: do not run Chapter 13 again" in p.said()


def test_a_failed_look_after_a_failed_removal(tmp_path):
    """X7. Broken rule: the failed look reads as "no flag", the mark is dropped, the draw counts twice."""
    d = one_draw(tmp_path)
    with Daemon(d, [dict(call="remove", file=FLAG, err=errno.EIO),
                    dict(call="stat", file=FLAG, err=errno.EIO, nth=3)]) as p:
        until(lambda: (d / "fault_reached").exists() and not (d / FLAG).exists())
        p.polls_on()
    assert (d / "fault_reached").read_text().split() == ["remove", "stat"], p.said()[-1500:]
    assert streak(d) == 5 and graded(d) == ["NEW"], p.said()[-1500:]


@pytest.mark.parametrize("err", ERRNOS + (errno.ELOOP, errno.ENOTCONN, errno.ETIMEDOUT))
def test_only_no_such_name_is_absent(monkeypatch, err):
    """X11. Any other error is not "no file"."""
    sys.path.insert(0, str(REPO))
    import chapter_13_diagnostics as D
    path, real = "/made/up", os.stat

    def bad(p, *a, **k):
        if p == path:
            raise OSError(err, os.strerror(err), p)
        return real(p, *a, **k)
    monkeypatch.setattr(os, "stat", bad)
    with pytest.raises(OSError, match="looking up /made/up failed"):
        D.look_up(path)
    for absent in (errno.ENOENT, errno.ENOTDIR):
        err = absent
        assert D.look_up(path) is None


@pytest.mark.parametrize("halt", (".chapter13_halt", "agent_halt"))
def test_a_halt_look_that_keeps_failing_never_lifts_the_halt(tmp_path, halt):
    """X12, and B1's message: the log says what the waiting costs."""
    d = one_draw(tmp_path)
    (d / halt).write_text("stop")
    (d / "bad").touch()
    with Daemon(d, [dict(call="stat", file=halt, err=errno.EIO, **{"while": "bad"})]) as p:
        until(lambda: p.said().count("A halt cannot be ruled out") >= 12)
        assert p.said().count("A halt cannot be ruled out") >= 12 and cycles(d) == [], p.said()[-1500:]
    assert streak(d) == 4 and (d / FLAG).exists()
    assert "A draw that waits is not counted if a newer one comes first" in p.said()


# --------------------------------------------------------------------------- the cooldown state ----
COOLING = {"last_retrain_at": "2026-01-01T00:00:00+00:00", "runs_since_retrain": 0, "last_parameter_change_at": None,
           "runs_since_param_change": 7, "consecutive_triggers_blocked": 0}


def cooling_folder(tmp_path):
    """A miss makes the streak 5, which fires a trigger; the cooldown (3 runs) must hold it back."""
    d = one_draw(tmp_path)
    (d / COOLDOWN).write_text(json.dumps(COOLING))
    return d


@pytest.mark.parametrize("err", ERRNOS)
@pytest.mark.parametrize("call", ("stat", "open", "read"))
@pytest.mark.parametrize("entry", ("orchestrator", "daemon", "triggers"))
def test_cooldown_with_a_storage_error_stops_before_grading(tmp_path, entry, call, err):
    """Broken rule: the cooldown is forgotten, saved over, and a trigger fires early."""
    d = cooling_folder(tmp_path)
    if entry == "triggers":
        (d / "post_draw_diagnostics.json").write_text(json.dumps({"pipeline_health": {"consecutive_misses": 5}}))
    before = {n: (d / n).read_bytes() for n in (COOLDOWN, PREV)}
    fault = [dict(call=call, file=COOLDOWN, err=err)]
    args = ["--evaluate", "--request-approval"] if entry == "triggers" else []
    if entry == "daemon":
        with Daemon(d, fault) as p:
            until(lambda: p.p.poll() is not None or cycles(d))
            rc, out = p.p.poll(), p.said()
        assert (d / FLAG).exists(), out[-800:]                        # the draw is still there
    else:
        rc, out = once(d, entry, fault, *args)
    assert (d / "fault_reached").exists() and rc == 1, out[-800:]
    assert {n: (d / n).read_bytes() for n in before} == before and not (d / "pending_approval.json").exists()
    assert cycles(d) == [] and "Trigger fired" not in out
    assert f"{d / COOLDOWN} cannot be used" in out and os.strerror(err) in out, out[-800:]
    assert "Fix the permission or the disk fault, then run the same command again" in out
    assert "Do not remove the file: that forgets the cooldown" in out
    if entry != "daemon":                                             # an ordinary retry
        rc, out = once(d, entry, [], *args)
        assert rc == 0 and "Cooldown active: 3 runs remaining" in out, out[-800:]
        assert not (d / "pending_approval.json").exists()


@pytest.mark.parametrize("kind", ("gone", "dangling link"))
def test_absent_cooldown_is_no_cooldown(tmp_path, kind):
    """Control (green before too): truly absent is no cooldown, as on main; the trigger fires."""
    d = one_draw(tmp_path)
    if kind == "dangling link":
        (d / COOLDOWN).symlink_to("nowhere.json")
    rc, out = once(d, "orchestrator", [])
    assert rc == 0 and last_cycle(d)["outcome"] == "pending_approval", out[-800:]
    assert json.loads((d / COOLDOWN).read_text())["runs_since_retrain"] == 1


def test_a_cooldown_save_that_fails_says_what_the_file_should_hold(tmp_path):
    d = cooling_folder(tmp_path)
    rc, out = once(d, "orchestrator", [dict(call="write", file=COOLDOWN, err=errno.ENOSPC)])
    said = last_cycle(d)["error"]
    assert (d / "fault_reached").exists() and streak(d) == 5, out[-800:]
    assert f"{d / COOLDOWN} cannot be used" in said
    assert "before the next draw, unless the file was written again since, make it hold this by hand" in said    # P17
    assert json.loads(said[said.index("{"):]) == dict(COOLING, runs_since_retrain=1, runs_since_param_change=8)
    assert "This cycle had already saved: do not run Chapter 13 again" in out


# ------------------------------------------------------------------------ what the log says ----
HIST, OUT, LOCK = "lottery_history.json", "post_draw_diagnostics.json", PREV + ".lock"


@pytest.mark.parametrize("call, file", (("stat", HIST), ("open", HIST), ("read", HIST), ("open", OUT),
                                        ("write", OUT), ("stat", LOCK), ("replace", PREV),
                                        ("open", "confidence_map.json"), ("read", "watcher_policies.json")))
def test_an_error_that_stops_a_cycle_names_the_file_and_the_repair(tmp_path, call, file):
    """Broken rule: `Cycle error: [Errno 5] Input/output error`, and the draw is lost without a word."""
    d = one_draw(tmp_path)
    if file in ("confidence_map.json", "watcher_policies.json"):
        (d / file).write_text("{}")
    fault = dict(call=call, file=file, err=errno.EIO)
    if file == LOCK:
        (d / LOCK).touch()
        fault.update(inside="save_diagnostics", nth=2)                # the look before it passes
    if file == "watcher_policies.json":
        fault.update(inside="generate_diagnostics")
    with Daemon(d, [fault]) as p:
        until(lambda: cycles(d) and not (d / FLAG).exists())
        p.polls_on()
    said = [x for x in p.said().splitlines() if "Cycle error" in x]
    read = file not in (OUT, LOCK, PREV)             # before the grade: the next poll counts the draw
    assert (d / "fault_reached").exists() and streak(d) == 4 + read and len(said) == 1, p.said()[-1500:]
    assert str(d / file) in said[0] and "ix the permission or the disk fault" in said[0], said
    assert "Input/output error" in said[0]
    assert ("a legacy draw is not counted. Fix the cause named above, then run Chapter 13 again" in p.said()) is not read
    assert (f"{d / FLAG} is still there, so do nothing for this draw" in p.said()) is read


def test_a_failed_history_write_says_that_the_line_is_missing(tmp_path):
    d = one_draw(tmp_path)
    (d / "bad").touch()
    with Daemon(d, [dict(call="open", file=HISTORY, err=errno.EIO, **{"while": "bad"})]) as p:
        until(lambda: not (d / FLAG).exists())
        p.polls_on()
    assert not (d / HISTORY).exists() and streak(d) == 5, p.said()[-1500:]
    assert f"{d / HISTORY} cannot be used" in p.said() and "no later cycle writes it" in p.said()


def test_the_log_warns_of_a_touched_flag_and_is_true_on_the_sealed_route(tmp_path):
    for args in ((), ("sealed",)):
        d = one_draw(tmp_path / (args or ("legacy",))[0])
        with Daemon(d, [dict(call="remove", file=FLAG, err=errno.EIO)], *args) as p:
            until(lambda: "Do not touch or rewrite the flag" in p.said())
        assert ("is already counted" in p.said()) is (not args), p.said()[-1500:]
        assert ("no grade was counted" in p.said()) is bool(args), p.said()[-1500:]


@pytest.mark.parametrize("name, key", ((FLAG, "new_draw_flag_present"), (".chapter13_halt", "halt_active")))
def test_status_does_not_call_a_file_absent_after_a_failed_look(tmp_path, name, key):
    d = one_draw(tmp_path)
    (d / name).write_text("x")
    for faults in ([], [dict(call="stat", file=name, err=errno.EIO)]):
        cmd, kw = boot(d, "orchestrator", faults, "--status", "--json", "--no-llm")
        r = subprocess.run(cmd, text=True, timeout=60, **dict(kw, stdout=subprocess.PIPE, stderr=subprocess.PIPE))
        if not faults:
            assert r.returncode == 0 and json.loads(r.stdout)[key] is True, r.stderr[-800:]
        else:
            assert r.returncode == 99 and f"looking up {d / name} failed" in r.stdout, r.stdout[-800:]


# --------------------------------------------- l078a B1: who follows the log counts the draw once ----
def follow(d, said):
    """The person does what the last advice of the log says, to the letter."""
    advice = [x for x in said.splitlines() if "stopped before it saved" in x or "had already saved" in x][-1]
    if "do nothing for this draw" in advice or "do not run Chapter 13 again" in advice:
        return False
    assert "run Chapter 13 again by hand before the next draw" in advice, advice
    rc, out = plain_run("orchestrator", d)
    assert not failed("orchestrator", d, rc), out[-800:]
    return True


NO_POOL = dict(call="stat", file=POOL, err=errno.EIO)
ADVICE = {                                           # the faults; is the flag gone, so a person must run it
    "full disk: the save, then the cycle history": (
        [dict(call="replace", file=PREV, err=errno.ENOSPC), dict(call="open", file=HISTORY, err=errno.ENOSPC)], False),
    "the pool, then the flag's removal": ([NO_POOL, dict(call="remove", file=FLAG, err=errno.EIO)], False),
    "the draw history, then the cycle history": (
        [dict(call="open", file="lottery_history.json", err=errno.EIO), dict(call="open", file=HISTORY, err=errno.EIO)], False),
    "the pool alone": ([NO_POOL], False),
    "the save alone": ([dict(call="replace", file=PREV, err=errno.ENOSPC)], True)}


@pytest.mark.parametrize("case", ADVICE)
def test_following_the_log_counts_the_draw_once(tmp_path, case):
    """Broken rule: the log says "run Chapter 13 again by hand" while the daemon repeats the draw."""
    faults, by_hand = ADVICE[case]
    d = one_draw(tmp_path)
    with Daemon(d, faults) as p:
        until(lambda: cycles(d) and not (d / FLAG).exists())
        p.polls_on()
        assert follow(d, p.said()) is by_hand, p.said()[-2500:]
        p.polls_on()
    assert len((d / "fault_reached").read_text().split()) == len(faults)
    assert streak(d) == 5 and p.said().count("stopped before it saved") == 1, p.said()[-2500:]
    assert (f"{d / FLAG} is still there, so do nothing for this draw" in p.said()) is not by_hand
    # no other line sends the person off to run it again without pointing at that advice
    for line in p.said().splitlines():
        if "run the same command again" in line:
            assert "in a running daemon, do only what its next line says" in line, line
        assert "then run again" not in line and "run it again" not in line, line


def test_the_advice_when_the_flag_cannot_be_looked_up(tmp_path):
    d = one_draw(tmp_path)
    with Daemon(d, [NO_POOL, dict(call="remove", file=FLAG, err=errno.EIO),
                    dict(call="stat", file=FLAG, err=errno.EIO, inside="_advise_not_saved")]) as p:
        until(lambda: cycles(d) and not (d / FLAG).exists())
        p.polls_on()
    assert len((d / "fault_reached").read_text().split()) == 3 and streak(d) == 5, p.said()[-1500:]
    assert f"It is not known whether {d / FLAG} is still there" in p.said() and "If it is gone: Fix" in p.said()


@pytest.mark.parametrize("flag", (False, True))
def test_the_advice_of_a_run_by_hand(tmp_path, flag):
    """With a flag there a daemon may count the draw; without one nothing but the person does."""
    d = one_draw(tmp_path)
    if not flag:
        (d / FLAG).unlink()
    rc, out = once(d, "orchestrator", [NO_POOL])
    assert failed("orchestrator", d, rc) and streak(d) == 4
    assert "a legacy draw is not counted" in out and "run Chapter 13 again by hand before the next draw" in out
    assert ("If a daemon runs here, do nothing for this draw" in out) is flag
    assert ("If none runs, remove that flag first" in out) is flag


# ------------------------------------- l078a B2: a retrain recorded while the daemon runs is kept ----
def retrain(d, how):
    if how == "--execute":                           # a stand-in script in the made-up folder is "Step 6"
        (d / "prediction_generator.py").write_text("print('stand-in')\n")
        rc, out = once(d, "triggers", [], "--execute", "--steps", "6")
        assert rc == 0 and "stand-in" in out, out[-800:]
    else:
        sys.path.insert(0, str(REPO))
        from agents.watcher_loop import record_cooldown
        record_cooldown(SimpleNamespace(root=str(d)), "made-up")


@pytest.mark.parametrize("how", ("--execute", "record_cooldown"))
def test_a_retrain_recorded_between_two_cycles_is_kept(tmp_path, how):
    """Broken rule: the daemon saves the values of its own start over it, and the 5th miss fires."""
    d = make_folder(tmp_path / "w", 3)
    (d / COOLDOWN).write_text(json.dumps(dict(COOLING, last_retrain_at=None, runs_since_retrain=2)))
    new_draw(d)
    with Daemon(d, []) as p:
        until(lambda: len(cycles(d)) == 1 and not (d / FLAG).exists())
        (d / "pending_approval.json").unlink(missing_ok=True)      # cycle 1 is under no cooldown
        retrain(d, how)
        at = json.loads((d / COOLDOWN).read_text())
        assert at["last_retrain_at"] and at["runs_since_retrain"] == 0
        next_draw(d)
        (d / FLAG).write_text("next")
        until(lambda: len(cycles(d)) == 2 and not (d / FLAG).exists())
    now = json.loads((d / COOLDOWN).read_text())
    assert streak(d) == 5 and now["last_retrain_at"] == at["last_retrain_at"], p.said()[-1500:]
    assert now["runs_since_retrain"] == 1 and not (d / "pending_approval.json").exists()
    assert "Cooldown active: 3 runs remaining" in json.dumps(cycles(d)[-1])


@pytest.mark.parametrize("call", ("stat", "open", "read"))
def test_a_failed_read_of_the_cooldown_at_the_cycle_keeps_the_draw(tmp_path, call):
    """The daemon's own later read, under the same rule: stop before grading, the flag stays."""
    d = cooling_folder(tmp_path)
    (d / "bad").touch()
    fault = dict(call=call, file=COOLDOWN, err=errno.EIO, inside="run_cycle", **{"while": "bad"})
    with Daemon(d, [fault]) as p:
        until(lambda: p.said().count("Daemon error") >= 2)
        assert streak(d) == 4 and cycles(d) == [] and (d / FLAG).exists(), p.said()[-1500:]
        assert f"{d / COOLDOWN} cannot be used" in p.said() and "so do nothing for this draw" in p.said()
        (d / "bad").unlink()
        until(lambda: cycles(d) and not (d / FLAG).exists())
        p.polls_on()
    assert streak(d) == 5 and graded(d) == ["NEW"] and not (d / "pending_approval.json").exists()
    assert json.loads((d / COOLDOWN).read_text()) == dict(COOLING, runs_since_retrain=1, runs_since_param_change=8)


def test_a_daemon_goes_on_after_its_own_cooldown_save_was_cut_short(tmp_path):
    """As on main: a disk that is full for a moment does not stop the daemon for good."""
    d = cooling_folder(tmp_path)
    with Daemon(d, [dict(call="write", file=COOLDOWN, err=errno.ENOSPC)]) as p:
        until(lambda: len(cycles(d)) == 1 and not (d / FLAG).exists())
        assert (d / COOLDOWN).read_text() == ""
        next_draw(d)
        (d / FLAG).write_text("next")
        until(lambda: len(cycles(d)) == 2 and not (d / FLAG).exists())
    assert streak(d) == 6 and graded(d) == ["NEW", "NEXT"] and p.said().count("own save that failed") == 1, p.said()[-1500:]
    assert json.loads((d / COOLDOWN).read_text()) == dict(COOLING, runs_since_retrain=2, runs_since_param_change=9)


@pytest.mark.parametrize("text", ("", json.dumps(COOLING)[:60], "null"))
def test_a_cooldown_that_is_cut_short_is_not_no_cooldown(tmp_path, text):
    """Z16. Broken rule: a cut file reads as "no cooldown", and a trigger fires early."""
    for entry in ("orchestrator", "triggers"):
        d = cooling_folder(tmp_path / entry)
        (d / COOLDOWN).write_text(text)
        rc, out = once(d, entry, [])
        assert rc == 1 and streak(d) == 4 and (d / COOLDOWN).read_text() == text, out[-800:]
        assert f"{d / COOLDOWN} cannot be used, it is cut short or damaged" in out and "Do not remove the file" in out
        assert not (d / "pending_approval.json").exists()
    d = cooling_folder(tmp_path / "daemon")          # another program cuts it while the daemon runs
    with Daemon(d, []) as p:
        until(lambda: cycles(d) and not (d / FLAG).exists())          # after a good save of its own
        (d / COOLDOWN).write_text(text)
        next_draw(d)
        (d / FLAG).write_text("next")
        until(lambda: p.said().count("Daemon error") >= 2)
        assert streak(d) == 5 and (d / FLAG).exists() and len(cycles(d)) == 1, p.said()[-1500:]
        (d / COOLDOWN).write_text(json.dumps(COOLING))
        until(lambda: len(cycles(d)) == 2 and not (d / FLAG).exists())
    assert streak(d) == 6 and graded(d) == ["NEW", "NEXT"] and not (d / "pending_approval.json").exists()


# ------------------------------- l112a B1, B2, G2, G3: what the daemon knows is not forgotten ----
LATER = "2026-02-02T00:00:00+00:00"
STAYS = "The values this process holds stay"


def two_cycles(d, between, faults=(), *args):
    """The 5th miss, which fires a trigger, comes at cycle 2; `between` runs before it."""
    d.joinpath(PREV).write_text(json.dumps({"run_id": "seed", "pipeline_health": {"consecutive_misses": 3}}))
    with Daemon(d, list(faults), *args) as p:
        until(lambda: len(cycles(d)) == 1 and not (d / FLAG).exists())
        (d / "pending_approval.json").unlink(missing_ok=True)
        between()
        next_draw(d)
        (d / FLAG).write_text("next")
        until(lambda: (len(cycles(d)) == 2 and not (d / FLAG).exists()) or p.said().count("Daemon error") >= 2)
    return p.said()


def state(d):
    return json.loads((d / COOLDOWN).read_text())


OLDER = {"gone": None, "{}": "{}", "an older copy, never retrained": json.dumps(dict(COOLING, last_retrain_at=None, runs_since_retrain=9)),
         "an older copy, an earlier retrain": json.dumps(dict(COOLING, last_retrain_at="2025-12-31T00:00:00+00:00", runs_since_retrain=9)),
         "without last_retrain_at": json.dumps({"runs_since_retrain": 9}),
         "without the count": json.dumps({"last_retrain_at": LATER})}


@pytest.mark.parametrize("case", OLDER)
def test_a_running_daemon_keeps_the_retrain_it_knew(tmp_path, case):
    """Broken rule (l112a B1): the file's word replaces what the daemon held, and a trigger fires early."""
    d = cooling_folder(tmp_path)

    def between():
        (d / COOLDOWN).unlink()
        if OLDER[case] is not None:
            (d / COOLDOWN).write_text(OLDER[case])
    said = two_cycles(d, between)
    assert streak(d) == 5 and graded(d) == ["NEW", "NEXT"] and not (d / "pending_approval.json").exists(), said[-1500:]
    assert state(d) == dict(COOLING, runs_since_retrain=2, runs_since_param_change=9)
    lines = [x for x in said.splitlines() if STAYS in x]
    assert len(lines) == 1 and str(d / COOLDOWN) in lines[0], lines          # said once, with the values
    assert json.dumps(dict(COOLING, runs_since_retrain=1, runs_since_param_change=8)) in lines[0]
    assert "If not, stop this process, correct the file and start it again" in lines[0]
    assert ("holds an older state" in lines[0]) is ("older copy" in case)


def test_it_is_said_again_after_a_good_save(tmp_path):
    d = cooling_folder(tmp_path)
    with Daemon(d, []) as p:
        for n in (1, 2, 3):
            if n > 1:
                (d / COOLDOWN).unlink()
                (d / FLAG).write_text(f"flag {n}")
            until(lambda: len(cycles(d)) == n and not (d / FLAG).exists())
    assert p.said().count(STAYS) == 2 and state(d)["runs_since_retrain"] == 3, p.said()[-1500:]


def test_one_wrong_not_found_does_not_forget_the_retrain(tmp_path):
    d = cooling_folder(tmp_path)
    fault = dict(call="stat", file=COOLDOWN, err=errno.ENOENT, inside="run_cycle", nth=3)     # cycle 2's first look
    said = two_cycles(d, lambda: None, [fault])
    assert (d / "fault_reached").exists() and streak(d) == 5 and said.count(STAYS) == 1, said[-1500:]
    assert state(d)["runs_since_retrain"] == 2 and not (d / "pending_approval.json").exists()


@pytest.mark.parametrize("by_hand", (dict(COOLING, runs_since_retrain=1, runs_since_param_change=8),
                                     dict(COOLING, last_retrain_at=LATER, runs_since_retrain=0),
                                     dict(COOLING, runs_since_retrain=2),
                                     dict(COOLING, runs_since_retrain=1, runs_since_param_change=50)))
def test_a_state_that_is_as_new_or_newer_is_taken(tmp_path, by_hand):
    """The held values put back by hand, a later retrain with its smaller count, one more counted draw,
    the same age with another field changed."""
    d = cooling_folder(tmp_path)
    said = two_cycles(d, lambda: (d / COOLDOWN).write_text(json.dumps(by_hand)))
    assert state(d) == dict(by_hand, runs_since_retrain=by_hand["runs_since_retrain"] + 1,
                            runs_since_param_change=by_hand["runs_since_param_change"] + 1), said[-1500:]
    assert STAYS not in said and not (d / "pending_approval.json").exists()


def test_the_count_of_a_run_beside_the_daemon_is_used_at_once(tmp_path):
    """l139a G2. Runs by hand ended the cooldown, so the request comes at cycle 2. Broken rules: it comes a
    draw late; the log speaks of a retrain "during this cycle" at any cooling draw."""
    d = cooling_folder(tmp_path)
    said = two_cycles(d, lambda: (d / COOLDOWN).write_text(json.dumps(dict(COOLING, runs_since_retrain=3))))
    assert (d / "pending_approval.json").exists() and state(d)["runs_since_retrain"] == 4, said[-1500:]
    assert "Cooldown active: 3 runs remaining" in json.dumps(cycles(d)[0])
    assert "A retrain was recorded during this cycle" not in said, said[-1500:]


@pytest.mark.parametrize("where", ("between", "increment_run_counter"))
def test_a_retrain_after_the_clock_was_ahead_is_kept(tmp_path, monkeypatch, where):
    """l139a G1. The held time is an hour ahead; then a true retrain, between two cycles or inside the
    second. Broken rule: it is called older and written over, and a request goes out in its cooldown."""
    d, ahead = one_draw(tmp_path), (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    (d / COOLDOWN).write_text(json.dumps(dict(COOLING, last_retrain_at=ahead, runs_since_retrain=4)))
    if where == "between":
        said = two_cycles(d, lambda: retrain(d, "record_cooldown"))
    else:
        monkeypatch.setenv("RETRAIN", json.dumps(dict(COOLING, last_retrain_at=LATER)))
        with Daemon(d, [], f"retrain_at={where}") as p:
            until(lambda: cycles(d) and not (d / FLAG).exists())
        said = p.said()
    at = state(d)["last_retrain_at"]
    assert streak(d) == 5 and LATER <= at < ahead and state(d)["runs_since_retrain"] == 1, said[-1500:]
    assert STAYS not in said and not (d / "pending_approval.json").exists(), said[-1500:]
    (d / FLAG).write_text("after a restart")
    n = len(cycles(d))
    with Daemon(d, []) as p:
        until(lambda: len(cycles(d)) == n + 1 and not (d / FLAG).exists())
    assert streak(d) == 6 and state(d)["last_retrain_at"] == at and state(d)["runs_since_retrain"] == 2, p.said()[-1500:]
    assert not (d / "pending_approval.json").exists()


def test_an_older_copy_is_not_taken_for_a_retrain_after_the_clock_was_ahead(tmp_path):
    """The held time is an hour ahead, and a copy from before that retrain, with its larger count, comes back."""
    d, ahead = one_draw(tmp_path), (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    (d / COOLDOWN).write_text(json.dumps(dict(COOLING, last_retrain_at=ahead)))
    said = two_cycles(d, lambda: (d / COOLDOWN).write_text(OLDER["an older copy, an earlier retrain"]))
    assert state(d) == dict(COOLING, last_retrain_at=ahead, runs_since_retrain=2, runs_since_param_change=9), said[-1500:]
    assert said.count(STAYS) == 1 and not (d / "pending_approval.json").exists()


def test_a_first_start_without_a_file_says_nothing(tmp_path):
    """Control (green before too): nothing was known, so nothing is kept and nothing is said."""
    d = one_draw(tmp_path)
    said = two_cycles(d, lambda: None)
    assert streak(d) == 5 and STAYS not in said and state(d)["runs_since_retrain"] == 2, said[-1500:]
    assert (d / "pending_approval.json").exists()


@pytest.mark.parametrize("text", ('{"last_retrain_at": 5, "runs_since_retrain": 0}',
                                  json.dumps(dict(COOLING, runs_since_retrain="0"))))
def test_a_value_of_a_wrong_kind_is_damage(tmp_path, text):
    d = cooling_folder(tmp_path)
    (d / COOLDOWN).write_text(text)
    rc, out = once(d, "orchestrator", [])
    assert rc == 1 and streak(d) == 4 and (d / COOLDOWN).read_text() == text, out[-800:]
    assert f"{d / COOLDOWN} cannot be used, it is cut short or damaged" in out


HALF = json.dumps(dict(COOLING, last_retrain_at=LATER))[:50]


def own_save(call="write", **k):
    return dict(dict(call=call, file=COOLDOWN, err=errno.ENOSPC, inside="save"), **k)


@pytest.mark.parametrize("call", ("open", "write"))
@pytest.mark.parametrize("text", (HALF, ""))
@pytest.mark.parametrize("how", ("renamed", "in place"))
def test_damage_by_another_program_after_an_own_failed_save_stops_the_cycle(tmp_path, call, text, how):
    """Broken rule (l112a B2): the daemon takes it for its own and writes its older values over it."""
    d = cooling_folder(tmp_path)

    def other():                                     # in place the file keeps its inode, and "" its size
        (d / ("theirs" if how == "renamed" else COOLDOWN)).write_text(text)
        if how == "renamed":
            os.replace(d / "theirs", d / COOLDOWN)
    said = two_cycles(d, other, [own_save(call)])
    assert (d / "fault_reached").exists() and (d / COOLDOWN).read_text() == text, said[-1500:]
    assert streak(d) == 4 and (d / FLAG).exists() and len(cycles(d)) == 1 and STAYS not in said, said[-1500:]
    assert f"{d / COOLDOWN} cannot be used, it is cut short or damaged" in said
    assert not (d / "pending_approval.json").exists()


@pytest.mark.parametrize("call", ("open", "write"))
def test_a_retrain_recorded_after_an_own_failed_save_is_taken(tmp_path, call):
    d = cooling_folder(tmp_path)
    said = two_cycles(d, lambda: retrain(d, "record_cooldown") if call == "open" else
                      (d / COOLDOWN).write_text(json.dumps(dict(COOLING, last_retrain_at=LATER))), [own_save(call)])
    assert streak(d) == 5 and state(d)["runs_since_retrain"] == 1 and STAYS not in said, said[-1500:]
    assert state(d)["last_retrain_at"] >= LATER and not (d / "pending_approval.json").exists()


def test_a_failed_save_whose_file_cannot_be_looked_up_claims_no_damage(tmp_path):
    """The look that notes what the failed save left fails, and every later one of its kind: then no
    damage is the daemon's own."""
    d = cooling_folder(tmp_path)
    said = two_cycles(d, lambda: None, [own_save(), dict(call="stat", file=COOLDOWN, err=errno.EIO, inside="_stamp", **{"while": PREV})])
    assert len((d / "fault_reached").read_text().split()) >= 2 and (d / COOLDOWN).read_text() == "", said[-1500:]
    assert streak(d) == 4 and (d / FLAG).exists() and not (d / "pending_approval.json").exists()


@pytest.mark.parametrize("call", ("open", "write"))
def test_draws_whose_save_failed_are_in_the_next_good_save(tmp_path, call):
    """l112a G3. Broken rule: each failed save drops its draw from the count."""
    d = cooling_folder(tmp_path)
    (d / "bad").touch()
    with Daemon(d, [own_save(call, **{"while": "bad"})]) as p:
        for n in (1, 2, 3):
            if n == 3:
                (d / "bad").unlink()
            if n > 1:
                (d / HIST).write_text(json.dumps({"draws": [{"draw": 700 + n, "draw_id": f"D{n}"}]}))
                (d / FLAG).write_text(f"flag {n}")
            until(lambda: len(cycles(d)) == n and not (d / FLAG).exists())
            assert "last_retrain_at" not in (d / COOLDOWN).read_text() or state(d)["runs_since_retrain"] == 3 * (n == 3)
    assert streak(d) == 7 and state(d) == dict(COOLING, runs_since_retrain=3, runs_since_param_change=10), p.said()[-1500:]


@pytest.mark.parametrize("where", ("evaluate_triggers", "increment_run_counter"))
def test_a_retrain_recorded_inside_the_cycle_is_kept_and_nothing_is_requested(tmp_path, monkeypatch, where):
    """l112a G2. Before the evaluation and after it: the last read is just before the count is written."""
    d = one_draw(tmp_path)
    (d / COOLDOWN).write_text(json.dumps(dict(COOLING, last_retrain_at=None, runs_since_retrain=9)))
    monkeypatch.setenv("RETRAIN", json.dumps(dict(COOLING, last_retrain_at=LATER)))
    with Daemon(d, [], f"retrain_at={where}") as p:
        until(lambda: cycles(d) and not (d / FLAG).exists())
    assert streak(d) == 5 and not (d / "pending_approval.json").exists(), p.said()[-1500:]
    assert state(d) == dict(COOLING, last_retrain_at=LATER, runs_since_retrain=1, runs_since_param_change=8)
    said = cycles(d)[0]
    assert said["outcome"] == "no_action_needed" and said["steps"]["triggers"]["cooldown_remaining"] == 3, said
    assert "A retrain was recorded during this cycle. Cooldown active: 3 runs remaining" in p.said()


def test_a_retrain_inside_the_cycle_stops_no_request_without_a_cooldown(tmp_path, monkeypatch):
    """Control: with cooldown_runs 0 nothing holds the trigger back, whoever retrained when."""
    d = one_draw(tmp_path)
    (d / "watcher_policies.json").write_text(json.dumps({"acceptance_rules": {"cooldown_runs": 0}}))
    monkeypatch.setenv("RETRAIN", json.dumps(dict(COOLING, last_retrain_at=LATER)))
    with Daemon(d, [], "retrain_at=increment_run_counter") as p:
        until(lambda: cycles(d) and not (d / FLAG).exists())
    assert (d / "pending_approval.json").exists() and state(d)["last_retrain_at"] == LATER, p.said()[-1500:]


@pytest.mark.parametrize("how", ("stat", "open", "read", "cut short"))
def test_a_last_read_that_fails_after_the_grade(tmp_path, monkeypatch, how):
    """The draw stays counted once, the file is not written over, and the log says what it should hold."""
    d, inside = cooling_folder(tmp_path), "increment_run_counter"
    faults, args = [dict(call=how, file=COOLDOWN, err=errno.EIO, inside=inside)], ()
    if how == "cut short":
        faults, args = [], (f"retrain_at={inside}",)
        monkeypatch.setenv("RETRAIN", HALF)
    with Daemon(d, faults, *args) as p:
        until(lambda: cycles(d) and not (d / FLAG).exists())
        assert (d / COOLDOWN).read_text() == (HALF if how == "cut short" else json.dumps(COOLING)), p.said()[-1500:]
        error, held = cycles(d)[0]["error"], dict(COOLING, runs_since_retrain=1, runs_since_param_change=8)
        assert f"{d / COOLDOWN} cannot be used" in error and "The draw is counted" in error, error
        assert "graded anything" not in error and "un the same command again" not in error, error
        assert "unless the file holds a later last_retrain_at, make it hold this by hand" in error, error
        assert json.loads(error[error.index("{"):]) == held
        assert follow(d, p.said()) is False and streak(d) == 5
        if how == "cut short":                       # the person does what the line says
            (d / COOLDOWN).write_text(json.dumps(held))
        next_draw(d)
        (d / FLAG).write_text("next")
        until(lambda: len(cycles(d)) == 2 and not (d / FLAG).exists())
    assert streak(d) == 6 and state(d) == dict(COOLING, runs_since_retrain=2, runs_since_param_change=9), p.said()[-1500:]
    assert not (d / "pending_approval.json").exists()


def test_the_unsaved_mark_ends_with_its_cycle(tmp_path):
    """P11 of l112a. Broken rule: a later error, with no cycle behind it, says again that a draw was not counted."""
    d = one_draw(tmp_path)
    with Daemon(d, [dict(call="replace", file=PREV, err=errno.EIO), dict(call="remove", file=FLAG, err=errno.EIO),
                    dict(call="stat", file="agent_halt", err=errno.EIO, **{"while": HISTORY})]) as p:
        until(lambda: p.said().count("A halt cannot be ruled out") >= 3)
        assert p.said().count("stopped before it saved") == 1, p.said()[-1500:]
        assert streak(d) == 4 and (d / FLAG).exists()


# --------------------------------------------------------------- l078a B3: no stop signal is lost ----
@pytest.mark.parametrize("many", (1, 2, 3))
def test_stop_signals_inside_every_log_write(tmp_path, many):
    """Broken rule: the handler's own log line fails inside another one, the cycle is thrown away with
    its flag, or the stop is forgotten."""
    def started(at):
        d = one_draw(tmp_path / f"n{at}")
        cmd, kw = boot(d, "daemon", [], f"signals={at},{many}")
        with open(d / "daemon.log", "w") as log:
            return at, d, subprocess.Popen(cmd, stdout=log, **kw)

    first, in_cycle, more = 1, 0, True
    while more:                                      # six small daemons side by side, each in its own folder
        batch = [started(at) for at in range(first, first + 6)]
        first += 6
        try:
            for at, d, p in batch:
                until(lambda: p.poll() is not None or (d / "fault_reached").exists()
                      or (cycles(d) and not (d / FLAG).exists()))
                if not (d / "fault_reached").exists():
                    more = False                     # more writes than one draw makes: done
                    continue
                until(lambda: p.poll() is not None)
                rc, said = p.poll(), (d / "daemon.log").read_text()
                begun = "New draw detected" in said
                assert rc == 0 or (rc == -signal.SIGTERM and not begun), (at, rc, said[-1500:])  # before the handler
                assert (streak(d), (d / FLAG).exists()) == ((5, False) if begun else (4, True)), (at, said[-1500:])
                assert "reentrant" not in said, (at, said[-1500:])
                assert said.count("Shutdown signal received") == (rc == 0), (at, said[-1500:])
                in_cycle += begun
        finally:
            for _, _, p in batch:
                p.kill()
                p.wait()
    assert in_cycle >= 10, (first, in_cycle)


# ----------------------------------------------------- faults of attack l078a that stayed green ----
@pytest.mark.parametrize("kind", (FileNotFoundError, PermissionError, OSError))
def test_the_kind_of_a_storage_error_stays(kind):
    """Z1. Broken rule: every error becomes a plain OSError, and exit code 1 becomes 99."""
    sys.path.insert(0, str(REPO))
    import chapter_13_diagnostics as D
    with pytest.raises(OSError, match="/made/up cannot be used") as e:
        with D.storage("/made/up"):
            raise kind("x")
    assert type(e.value) is kind


def test_a_draw_history_that_vanishes_is_still_exit_code_1(tmp_path):
    """Z1, by the program: found, then not there at the open."""
    rc, out = once(one_draw(tmp_path), "diagnostics", [dict(call="open", file="lottery_history.json", err=errno.ENOENT)])
    assert rc == 1 and "File not found" in out, out[-800:]


@pytest.mark.parametrize("call", ("ftruncate", "pwrite"))
def test_a_lock_that_cannot_be_written_is_named(tmp_path, monkeypatch, call):
    """Z5."""
    sys.path.insert(0, str(REPO))
    import chapter_13_diagnostics as D

    def bad(*a):
        raise OSError(errno.EIO, os.strerror(errno.EIO))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(D.os, call, bad)
    with pytest.raises(OSError, match="lock file .* cannot be used; this run stopped before grading .*Input/output"):
        with D.previous_diagnostics_lock():
            pass


def test_an_archive_that_fails_never_says_run_again(tmp_path):
    """Z7. The draw is saved before the copy; who follows the log counts it once."""
    d = one_draw(tmp_path)
    with Daemon(d, [dict(call="open", file="post_draw_diagnostics.json", err=errno.EIO, nth=2)]) as p:
        until(lambda: cycles(d) and not (d / FLAG).exists())
        p.polls_on()
        assert follow(d, p.said()) is False
    said = [x for x in p.said().splitlines() if "Cycle error" in x]
    assert (d / "fault_reached").exists() and streak(d) == 5 and len(said) == 1, p.said()[-1500:]
    assert f"{d}/diagnostics_history/" in said[0] and "do not run again for this draw" in said[0], said
    assert "un the same command again" not in said[0] and "un again." not in said[0].replace("not run again", ""), said


def test_a_request_that_cannot_be_written_is_named(tmp_path):
    """Z18. The trigger fires and its request cannot be written."""
    d = one_draw(tmp_path)
    rc, out = once(d, "orchestrator", [dict(call="open", file="pending_approval.json", err=errno.EACCES)])
    said = last_cycle(d)["error"]
    assert streak(d) == 5 and f"{d / 'pending_approval.json'} cannot be used" in said, out[-800:]
    assert "Fix the permission or the disk fault" in said and "This cycle had already saved" in out


def test_a_trigger_history_that_cannot_be_written_is_named(tmp_path):
    """Z19."""
    d = make_folder(tmp_path / "w", 4)
    (d / "pending_approval.json").write_text(json.dumps({"request_id": "r", "status": "pending"}))
    cmd, kw = boot(d, "orchestrator", [dict(call="open", file="retrain_history.json", err=errno.EACCES)], "--reject", "--no-llm")
    p = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, timeout=60, **kw)
    assert p.returncode == 99 and f"{d / 'retrain_history.json'} cannot be used" in p.stdout, p.stdout[-800:]
    assert "Fix the permission or the disk fault" in p.stdout


def test_a_flag_rewritten_within_the_same_second_is_new(tmp_path):
    """l063a's X2, every time: same file, same size, the same second."""
    d, t = one_draw(tmp_path), 1_700_000_000 * 10**9
    os.utime(d / FLAG, ns=(t, t))
    (d / "stuck").touch()
    with Daemon(d, [dict(call="remove", file=FLAG, err=errno.EACCES, **{"while": "stuck"})]) as p:
        until(lambda: "is already counted" in p.said())
        next_draw(d)
        os.utime(d / FLAG, ns=(t, t + 400_000_000))
        until(lambda: len(cycles(d)) == 2)
        p.polls_on()
    assert streak(d) == 6 and graded(d) == ["NEW", "NEXT"], p.said()[-1500:]


@pytest.mark.parametrize("file, rc", ((POOL, 0), ("lottery_history.json", 0), ("watcher_policies.json", 1),
                                      ("retrain_history.json", 1)))
def test_an_input_that_is_cut_short_is_named(tmp_path, file, rc):
    """l078a G4. Broken rule: the run stops with only "Expecting value: line 1 column 1"."""
    d = one_draw(tmp_path)
    (d / file).write_text('{"dra')
    got, out = once(d, "orchestrator", [])
    said = out if rc else last_cycle(d)["error"]
    assert got == rc and streak(d) == 4, out[-800:]
    assert f"{d / file} cannot be used, it is cut short or damaged" in said and "Put back a good copy" in said
    if file in (POOL, "lottery_history.json"):
        got, out = once(d, "diagnostics", [])
        assert got == 2 and f"{d / file} cannot be used" in out, out[-800:]
    else:                                            # the other program reads them too
        got, out = once(d, "triggers", [])
        assert got == 1 and f"{d / file} cannot be used, it is cut short" in out, out[-800:]


def test_a_previous_file_that_is_cut_short_keeps_its_own_repair(tmp_path):
    """Control (green before too): item 20's message, once, with no second repair inside it."""
    d = one_draw(tmp_path)
    (d / PREV).write_text('{"run')
    rc, out = once(d, "orchestrator", [])
    said = last_cycle(d)["error"]
    assert f"previous diagnostics {d / PREV} cannot be used: JSONDecodeError" in said and said.count("cannot be used") == 1
    assert "Put back a good copy" not in said and "stopped before it saved" not in out


def test_a_busy_lock_in_the_daemon_asks_nothing_of_a_person(tmp_path):
    """The refusal ends in "run it again"; in the daemon the flag stays and the next poll tries again."""
    import fcntl
    d = one_draw(tmp_path)
    with open(d / (PREV + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with Daemon(d, []) as p:
            until(lambda: "New draw kept" in p.said())
            assert "another Chapter 13 run is using" in p.said() and "by itself, so do nothing for this draw" in p.said()
            assert streak(d) == 4 and (d / FLAG).exists() and cycles(d) == []
            fcntl.flock(lock, fcntl.LOCK_UN)
            until(lambda: cycles(d) and not (d / FLAG).exists())
    assert streak(d) == 5 and graded(d) == ["NEW"], p.said()[-1500:]
