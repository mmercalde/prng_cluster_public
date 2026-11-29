#!/usr/bin/env python3
"""
step0_landing_refresh.py — the one Step 0 (TRSE) refresh at landing.

Step 0 repair, 2026-11-28, fix pass 1 (B1). Owner ruling 2026-11-28 item 4: "one Step 0
refresh at landing, written to a temporary file first; the live file is replaced only if
regime_type, regime_type_confidence, regime_stable and n_draws all match; otherwise stop
and report."

Why a script and not shell lines: the stop rules have to be enforced by the commands. In
one process every check is an `if` that exits; nothing can be lost to a pipe into `tee`,
an `a && echo OK` list, or a block pasted out of order (attack E1). The live context is
replaced by one os.replace, as the last write; every check runs before it.

Run it in the main tree, right after the landing commit and BEFORE any WATCHER
`--start-step 0` run (a Step 0 run first would replace the live file with no four-field
check, attack N4). The owner runs it, by hand, once:

    cd /home/michael/distributed_prng_analysis
    source ~/venvs/torch/bin/activate
    CUDA_VISIBLE_DEVICES="" python3 scripts/step0_landing_refresh.py

Exit codes:
    0  all checks passed; the live context was replaced; the after-checks passed
    1  STOP before the replace: the live trse_context.json is byte-identical to before
    2  bad arguments
    3  the live context was replaced, but an after-check failed (report; do not undo)

Ctrl-C, SIGTERM and SIGHUP are stops too (fix pass 2): the run undoes what it made (the
history file goes to the evidence folder), prints a RESULT line and exits 1 (3 if the
replace had already happened). The history lock file is never removed; it is git-ignored.

A SIGKILL (or a power loss) cannot be caught: the run leaves no RESULT line, and if it
was killed after the carry the history file stays in the tree, so a rerun stops at "no
history file yet" and says what the last run left (fix pass 3, attack 3 N2). If the live
context was not replaced, finish the undo with

    python3 scripts/step0_landing_refresh.py --undo-interrupted <that run's evidence folder>

then rerun. The runbook section "Interrupted run" has every case.

Locks (fix pass 3, Beta R2 finding 4): the run holds the context lock
(trse_context.json.lock, the lock Step 0 holds from its carry through its replace) from
its preconditions through its undo or swap, and rechecks just before the swap that the
pointer still names the dataset Step 0 used (Beta R2 finding 5).

Paths: every path is under --root (default: the repository this script sits in). The
dataset comes from miner/dataset_authority.py (pointer daily3_current.json beside
daily3.json); k_clusters and recommended_window_size from agent_manifests/trse.json
default_params. Nothing is typed in.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

FOUR_FIELDS = ("regime_type", "regime_type_confidence", "regime_stable", "n_draws")
CONTEXT = "trse_context.json"
MANIFEST = os.path.join("agent_manifests", "trse.json")
ALIAS = "daily3.json"
# [fix pass 2, item 4] run_pipeline added; window_optimizer matches its module family too
RUNNING_RE = re.compile(r"watcher_agent|window_optimizer|trse_step0|run_pipeline")


class Stop(Exception):
    """A stop rule fired. The message says which."""


class Log:
    def __init__(self):
        self.lines = []
        self.path = None

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.lines.append(msg)
        if self.path:
            with open(self.path, "a") as f:
                f.write(msg + "\n")

    def attach(self, path):
        self.path = path
        with open(path, "w") as f:
            f.write("\n".join(self.lines) + ("\n" if self.lines else ""))


log = Log()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(cond, what):
    if not cond:
        raise Stop(f"check failed: {what}")
    log(f"OK   {what}")


def _under(path, root):
    return path == root or path.startswith(root + os.sep)


def _open_files(pid):
    """Real paths of the files /proc/<pid>/fd points at (sockets, pipes and unreadable
    entries are skipped)."""
    found = []
    try:
        fds = os.listdir(f"/proc/{pid}/fd")
    except OSError:
        return found
    for fd in fds:
        try:
            target = os.readlink(f"/proc/{pid}/fd/{fd}")
        except OSError:
            continue
        if target.startswith("/"):
            found.append(os.path.realpath(target.replace(" (deleted)", "")))
    return found


def running_in_tree(root, watched=()):
    """Processes (other than this one) that may write in root. [fix pass 2, item 4]

    A process is listed when its command line names a pipeline entry point
    (RUNNING_RE) and any one of these holds:
      - its working directory is inside root;
      - an argument of its command line resolves to a path inside root (WATCHER is
        started as `python3 ~/distributed_prng_analysis/agents/watcher_agent.py` from
        any directory and never changes directory, attack 2 K4);
      - it has a file inside root open (/proc/<pid>/fd).
    Any process at all is listed when it has one of the `watched` files open (the live
    context, the history file and its lock)."""
    hits = []
    me = os.getpid()
    watched = {os.path.realpath(w) for w in watched}
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = [a.decode("utf-8", "replace") for a in f.read().split(b"\0") if a]
        except OSError:
            continue
        cmd = " ".join(argv)
        try:
            cwd = os.path.realpath(os.readlink(f"/proc/{pid}/cwd"))
        except OSError:
            cwd = None
        why = None
        files = _open_files(pid)
        held = sorted(p for p in files if p in watched)
        if held:
            why = f"has {held[0]} open"
        elif RUNNING_RE.search(cmd):
            if cwd and _under(cwd, root):
                why = f"cwd {cwd}"
            if why is None:
                for a in argv:
                    if a.startswith("-") and "=" in a:
                        a = a.split("=", 1)[1]
                    if "/" not in a and not a.endswith(".py"):
                        continue
                    p = os.path.realpath(os.path.join(cwd or "/", os.path.expanduser(a)))
                    if _under(p, root):
                        why = f"argument {a}"
                        break
            if why is None:
                inside = [p for p in files if _under(p, root)]
                if inside:
                    why = f"has {inside[0]} open"
        if why:
            hits.append(f"pid {pid} {why}: {cmd[:160]}")
    return hits


class Interrupted(BaseException):
    """SIGTERM or SIGHUP arrived; raised in the main thread like KeyboardInterrupt."""


def _raise_interrupted(signum, frame):
    raise Interrupted(signal.Signals(signum).name)


def move_file(src, dst):
    """Move src to dst on any filesystem: copy, check the sha256, fsync, then remove src.
    [fix pass 2, item 3] os.replace fails with EXDEV across filesystems (attack 2 K3)."""
    if os.path.lexists(dst):
        raise FileExistsError(dst)
    want = sha256_file(src)
    shutil.copy2(src, dst)
    with open(dst, "rb") as f:
        os.fsync(f.fileno())
    if sha256_file(dst) != want:
        os.unlink(dst)
        raise OSError(f"copy of {src} to {dst} does not match; {src} left in place")
    os.unlink(src)


@contextlib.contextmanager
def _try_history_lock(lock_path, timeout):
    """Take the history lock (the same flock the writers take), waiting up to timeout s.
    Yields True when held, False when it could not be taken. The lock file is never
    created or removed here."""
    try:
        fd = os.open(lock_path, os.O_RDWR)
    except OSError:
        yield False             # no lock file (or not a file): no writer can hold it
        return
    try:
        end = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= end:
                    yield False
                    return
                time.sleep(0.05)
        yield True
    finally:
        os.close(fd)


def take_context_lock(lock_path, timeout):
    """[fix pass 3, Beta R2 finding 4] Take the context lock (trse_context_io.context_lock_path,
    the lock Step 0 holds from its carry through its context replace), waiting up to
    timeout s. Returns the open descriptor (closing it releases the lock), or None if
    another process held it all that time. Creates the lock file if needed and never
    removes it (git-ignored)."""
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o666)
    end = time.monotonic() + timeout
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.monotonic() >= end:
                os.close(fd)
                return None
            time.sleep(0.05)


POINTER_IDENTITY_KEYS = ("sha256", "record_count", "version_id", "filename", "last_draw")


def pointer_identity(root):
    """[fix pass 3, Beta R2 finding 5] The dataset identity the pointer names now, read fresh
    (no freeze): the fields of daily3_current.json that name the dataset."""
    from miner import dataset_authority as dsa
    p = dsa.read_pointer_manifest(os.path.join(root, dsa.POINTER_MANIFEST_NAME))
    return {k: p.get(k) for k in POINTER_IDENTITY_KEYS}


def last_landing_state(root):
    """[fix pass 3, attack 3 N2] What the newest landing evidence folder under the default
    place (logs/e2e_session/step0_landing_refresh_*) says about how that run ended.
    Returns (folder or None, text)."""
    base = os.path.join(root, "logs", "e2e_session")
    try:
        runs = sorted(d for d in os.listdir(base) if d.startswith("step0_landing_refresh_")
                      and os.path.isdir(os.path.join(base, d)))
    except OSError:
        runs = []
    if not runs:
        return None, ("no landing evidence folder under logs/e2e_session/ (a custom "
                      "--evidence-dir is not searched)")
    ev = os.path.join(base, runs[-1])
    try:
        with open(os.path.join(ev, "refresh.log")) as f:
            text = f.read()
    except OSError:
        return ev, f"the last landing run ({ev}) has no refresh.log: it was killed at its start"
    res = [ln for ln in text.splitlines() if ln.startswith("RESULT:")]
    if not res:
        return ev, (f"the last landing run ({ev}) has no RESULT line: it was killed (SIGKILL or "
                    f"power loss) before it finished, and the history file is most likely its "
                    f"own carry. See the runbook section 'Interrupted run'; to undo it: "
                    f"python3 scripts/step0_landing_refresh.py --undo-interrupted {ev}")
    if "(exit 3;" in res[-1]:
        return ev, (f"the last landing run ({ev}) ended with exit 3: the live context WAS "
                    f"replaced and an after-check failed, so the landing is done but not "
                    f"verified, and the history file is its carry. See the runbook section "
                    f"'Interrupted run'; do not rerun")
    return ev, f"the last landing run ({ev}) ended: {res[-1]}"


def undo_interrupted(root, ev, lock_timeout=60.0):
    """[fix pass 3, attack 3 N2] `--undo-interrupted EV`: finish the undo of a landing run
    that was killed (no RESULT line in EV/refresh.log) before it replaced the live context.

    Under the context lock: refuses (exit 1, nothing changed) unless EV/refresh.log has no
    RESULT line, the live context's sha256 equals EV/before.sha256 (not replaced), and the
    history file exists. Then undo_this_run moves the history file to
    EV/history.not_landed.json (only if it holds nothing but carried legacy entries, under
    the history lock). Exit 0 when moved; a plain rerun of the refresh is then allowed."""
    sys.path.insert(0, root)
    import trse_context_io as tcio
    live = os.path.join(root, CONTEXT)
    hist = tcio.history_path_for(live)
    fd = take_context_lock(tcio.context_lock_path(live), lock_timeout)
    if fd is None:
        print(f"UNDO REFUSED: the context lock {tcio.context_lock_path(live)} is held "
              f"(a Step 0 is writing); nothing changed", flush=True)
        return 1
    try:
        ev = os.path.abspath(ev)
        try:
            with open(os.path.join(ev, "refresh.log")) as f:
                text = f.read()
        except OSError as e:
            print(f"UNDO REFUSED: {ev}/refresh.log unreadable ({e}); nothing changed", flush=True)
            return 1
        if any(ln.startswith("RESULT:") for ln in text.splitlines()):
            print(f"UNDO REFUSED: {ev}/refresh.log has a RESULT line; that run finished its own "
                  f"undo or replaced the live context; nothing changed", flush=True)
            return 1
        before = None
        try:
            with open(os.path.join(ev, "before.sha256")) as f:
                for ln in f:
                    parts = ln.split()
                    if len(parts) == 2 and parts[1] == CONTEXT:
                        before = parts[0]
        except OSError:
            pass
        now = sha256_file(live) if os.path.isfile(live) else None
        if before is None or now != before:
            print(f"UNDO REFUSED: the live context sha256 {now} is not the killed run's "
                  f"before value {before}: it was replaced (by that run or another writer); "
                  f"nothing changed. Report.", flush=True)
            return 1
        if not os.path.lexists(hist):
            print(f"UNDO REFUSED: no history file {hist}; nothing to undo", flush=True)
            return 1
        lines = undo_this_run(tcio, hist, ev, lock_timeout=lock_timeout)
        for ln in lines:
            print(ln, flush=True)
        if os.path.lexists(hist):
            print("UNDO NOT DONE: the history file is still in the tree (see the line above); "
                  "report", flush=True)
            return 1
        with open(os.path.join(ev, "UNDO_INTERRUPTED.txt"), "w") as f:
            f.write(f"undone {datetime.now(timezone.utc).isoformat()}\n" + "\n".join(lines) + "\n")
        print(f"UNDONE: the killed run's history file is in {ev}; the live context is "
              f"unchanged ({now}); a plain rerun of the refresh is allowed", flush=True)
        return 0
    finally:
        os.close(fd)


def undo_this_run(tcio, hist, ev, lock_timeout=60.0):
    """The stop path's undo. [fix pass 2, items 2, 3, 5]

    The history file this run's carry made is moved (copy, check, remove) to
    <ev>/history.not_landed.json, so the tree is as before and a rerun is not blocked by
    the "no history file yet" precondition. The same entries are still in the live context.

    It is moved under the history lock, and only if every entry in it is a carried legacy
    entry. If another writer added an entry, the file is left in place and that is
    reported: nothing a writer wrote is taken out of the tree.

    The lock file is never removed (trse_context_io.py: removing it lets a waiting writer
    and a new writer lock two different files, attack 2 N-a). It is git-ignored and does
    not block a rerun. Returns a list of log lines."""
    out = []
    if not os.path.lexists(hist):
        return out
    lock_path = tcio.history_lock_path(hist)
    with _try_history_lock(lock_path, lock_timeout) as held:
        if not held and os.path.isfile(lock_path):
            out.append(f"     history file LEFT in the tree: could not take its lock in "
                       f"{lock_timeout:.0f} s (a writer holds it); report")
            return out
        try:
            with open(hist) as f:
                ents = json.load(f).get("entries")
        except Exception as e:                      # noqa: BLE001
            out.append(f"     history file LEFT in the tree: unreadable ({type(e).__name__}: {e}); report")
            return out
        ours = isinstance(ents, list) and all(
            isinstance(e, dict) and isinstance(e.get(tcio.LEGACY_TAG_KEY), dict)
            and e[tcio.LEGACY_TAG_KEY].get("source") == tcio.LEGACY_SOURCE for e in ents)
        if not ours:
            out.append("     history file LEFT in the tree: it holds entries this run did not "
                       "carry (another writer ran); report")
            return out
        dst = os.path.join(ev, "history.not_landed.json")
        move_file(hist, dst)
        out.append(f"     moved the history file this run made to {dst}")
    if os.path.lexists(lock_path):
        out.append(f"     lock file left in place (git-ignored, never removed): {lock_path}")
    return out


def main(argv=None):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=here, help="repository root (default: %(default)s)")
    ap.add_argument("--evidence-dir", default=None,
                    help="new folder for the evidence (default: logs/e2e_session/"
                         "step0_landing_refresh_<UTC time>, under --root); must not exist")
    ap.add_argument("--python", default=sys.executable, help="python for the Step 0 run")
    ap.add_argument("--undo-interrupted", default=None, metavar="EVIDENCE_DIR",
                    help="only finish the undo of a landing run that was killed before it "
                         "replaced the live context (runbook 'Interrupted run'), then exit")
    ap.add_argument("--lock-timeout", type=float, default=60.0, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    root = os.path.realpath(args.root)
    if args.undo_interrupted:
        return undo_interrupted(root, args.undo_interrupted, lock_timeout=args.lock_timeout)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ev = os.path.abspath(args.evidence_dir or os.path.join(
        root, "logs", "e2e_session", f"step0_landing_refresh_{stamp}"))
    live = os.path.join(root, CONTEXT)
    live_sha0 = None
    cand_sha = None
    swapped = False
    made_hist = False
    tcio = hist = None
    stopped_by = None
    ctx_lock_fd = None
    rc = None
    # [fix pass 2, item 2] SIGTERM / SIGHUP become an exception, so the undo below runs
    # for them as for Ctrl-C (KeyboardInterrupt) and for a stop (attack 2 K2).
    old_handlers = {}
    try:
        old_handlers[signal.SIGINT] = signal.getsignal(signal.SIGINT)
    except ValueError:
        pass
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            old_handlers[sig] = signal.signal(sig, _raise_interrupted)
        except ValueError:                       # not the main thread: leave as is
            pass
    try:
        # ---------------------------------------------------------------- preconditions
        log(f"root {root}")
        os.chdir(root)
        sys.path.insert(0, root)
        for rel in ("trse_context_io.py", "trse_step0.py", CONTEXT, MANIFEST,
                    os.path.join("miner", "dataset_authority.py")):
            check(os.path.isfile(os.path.join(root, rel)), f"present: {rel}")
        import trse_context_io as tcio
        check(os.path.realpath(tcio.__file__) == os.path.join(root, "trse_context_io.py"),
              f"trse_context_io imported from this tree ({tcio.__file__})")
        hist = tcio.history_path_for(live)
        # [fix pass 3, Beta R2 finding 4] the context lock, held from here (before the live
        # context is read and before the carry) through the undo or the swap, released at
        # the very end. A Step 0 holds the same lock from its carry through its replace, so
        # none can carry and then replace inside this run, and none can have half-finished.
        ctx_lock = tcio.context_lock_path(live)
        ctx_lock_fd = take_context_lock(ctx_lock, args.lock_timeout)
        check(ctx_lock_fd is not None,
              f"context lock taken ({os.path.basename(ctx_lock)}; a Step 0 holds it from its "
              f"carry through its replace)")
        if os.path.lexists(hist):
            _ev_last, _why = last_landing_state(root)
            log(f"     history file {os.path.basename(hist)} exists: {_why}")
        check(not os.path.lexists(hist),
              f"no history file yet ({os.path.basename(hist)}); if it exists, a landing run "
              f"or a Step 0 or Step 1 write ran since landing (see the line above)")
        busy = running_in_tree(root, watched=(live, hist, tcio.history_lock_path(hist), ctx_lock))
        for b in busy:
            log(f"     running: {b}")
        check(not busy, "no watcher_agent / window_optimizer / trse_step0 / run_pipeline process "
                        "on this tree (cwd, command line or open files)")
        check(not os.path.lexists(ev), f"evidence folder is new: {ev}")

        # ---------------------------------------------------------------- 1. evidence, before
        os.makedirs(ev)
        log.attach(os.path.join(ev, "refresh.log"))
        live_sha0 = sha256_file(live)
        shutil.copy2(live, os.path.join(ev, "trse_context.before.json"))   # evidence only
        with open(os.path.join(ev, "before.sha256"), "w") as f:
            for rel in (CONTEXT, ALIAS, "daily3_current.json"):
                p = os.path.join(root, rel)
                f.write(f"{sha256_file(p) if os.path.isfile(p) else 'MISSING'}  {rel}\n")
        log(f"     live {CONTEXT} sha256 {live_sha0}")
        with open(live) as f:
            live_ctx = json.load(f)
        check(isinstance(live_ctx, dict), "live context is a JSON object")
        legacy = live_ctx.get("confirmed_windows")
        check(isinstance(legacy, list), "live context holds a confirmed_windows list")
        log(f"     live confirmed_windows: {len(legacy)} entries")

        # ---------------------------------------------------------------- 2. inputs
        from miner import dataset_authority as dsa
        frozen = dsa.resolve_dataset_path(ALIAS)
        V = frozen.path
        with open(os.path.join(root, dsa.POINTER_MANIFEST_NAME)) as f:
            pointer = json.load(f)
        pointer_id0 = {k: pointer.get(k) for k in POINTER_IDENTITY_KEYS}
        check(os.path.isabs(V) and os.path.isfile(V), f"dataset resolves to an absolute file: {V}")
        check(bool(dsa.VERSION_FILENAME_RE.match(os.path.basename(V))),
              "dataset file name is a published version name")
        v_sha = sha256_file(V)
        check(v_sha == pointer.get("sha256") == frozen.sha256,
              f"dataset sha256 equals the pointer's ({v_sha})")
        with open(os.path.join(root, MANIFEST)) as f:
            dp = json.load(f).get("default_params", {})
        K, W = dp.get("k_clusters"), dp.get("recommended_window_size")
        check(type(K) is int and type(W) is int,
              f"manifest default_params k_clusters={K!r} recommended_window_size={W!r} are integers")
        with open(os.path.join(ev, "inputs.txt"), "w") as f:
            f.write(f"V={V}\nV_sha256={v_sha}\nK={K}\nW={W}\n")

        # ---------------------------------------------------------------- 3. Step 0 -> candidate
        cand = os.path.join(ev, "trse_context.candidate.json")
        cmd = [args.python, os.path.join(root, "trse_step0.py"), "--lottery-data", V,
               "--output", cand, "--k-clusters", str(K), "--recommended-window-size", str(W),
               "--force"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        log("     run: " + " ".join(cmd))
        with open(os.path.join(ev, "step0_run.log"), "w") as out:
            rc = subprocess.run(cmd, cwd=root, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
        log(f"     Step 0 exit {rc}")
        check(rc == 0, "Step 0 exited 0")
        check(os.path.isfile(cand), "candidate written")
        cand_sha = sha256_file(cand)
        with open(os.path.join(ev, "candidate.sha256"), "w") as f:
            f.write(f"{cand_sha}  trse_context.candidate.json\n")
        with open(cand) as f:
            cand_ctx = json.load(f)
        check(isinstance(cand_ctx, dict), "candidate is a JSON object")
        ident = cand_ctx.get("context_identity") or {}
        ds = ident.get("dataset") or {}
        check(ds.get("sha256") == pointer.get("sha256"), "candidate identity sha256 = pointer sha256")
        check(ds.get("record_count") == pointer.get("record_count"),
              f"candidate identity record_count = pointer record_count ({ds.get('record_count')})")
        cut, plast = ident.get("historical_cutoff") or {}, pointer.get("last_draw") or {}
        check((cut.get("date"), cut.get("session")) == (plast.get("date"), plast.get("session")),
              f"candidate cut-off = pointer last draw ({cut.get('date')} {cut.get('session')})")
        check(ident.get("params") == {"k_clusters": K, "recommended_window_size": W},
              "candidate identity params = manifest params")
        check(sha256_file(live) == live_sha0, "live context unchanged by the Step 0 run")

        # ---------------------------------------------------------------- 4. four-field check
        bad = []
        with open(os.path.join(ev, "four_field_check.txt"), "w") as f:
            for k in FOUR_FIELDS:
                same = (k in cand_ctx and k in live_ctx and type(cand_ctx[k]) is type(live_ctx[k])
                        and cand_ctx[k] == live_ctx[k])
                line = (f"{k:24s} live={live_ctx.get(k)!r:24s} candidate={cand_ctx.get(k)!r:24s} "
                        f"{'MATCH' if same else 'DIFFERENT'}")
                f.write(line + "\n")
                log("     " + line)
                if not same:
                    bad.append(k)
            f.write("RESULT: " + ("ALL FOUR MATCH" if not bad else f"DIFFERENT: {bad}") + "\n")
        check(not bad, "all four fields match exactly (value and type)")

        # ---------------------------------------------------------------- 5. carry + verify
        made_hist = True            # precondition: it did not exist
        r = tcio.carry_legacy_windows(live, hist)
        log(f"     carry: {r.summary()}")
        with open(hist) as f:
            hdoc = json.load(f)
        ents = hdoc.get("entries")
        check(isinstance(ents, list) and len(ents) == len(legacy),
              f"history holds {len(ents) if isinstance(ents, list) else 'no'} entries "
              f"= {len(legacy)} live confirmed_windows")
        check(int(r) == len(legacy) and r.trimmed == 0, f"carry kept {int(r)}, trimmed {r.trimmed}")
        same_vals = all(isinstance(e, dict) and isinstance(e.get(tcio.LEGACY_TAG_KEY), dict)
                        and e[tcio.LEGACY_TAG_KEY].get("source") == tcio.LEGACY_SOURCE
                        and {k: v for k, v in e.items() if k != tcio.LEGACY_TAG_KEY} == w
                        for e, w in zip(ents, legacy))
        check(same_vals, "every history entry = its live entry as JSON values, plus the carried_from tag")
        with open(os.path.join(ev, "carry.txt"), "w") as f:
            f.write(f"history={hist}\n{r.summary()}\nentries={len(ents)} live={len(legacy)} "
                    f"equal_as_json_values={same_vals}\nhistory_sha256={sha256_file(hist)}\n")

        # ---------------------------------------------------------------- 6. the swap (last write)
        check(sha256_file(live) == live_sha0, "live context still unchanged just before the swap")
        check(sha256_file(cand) == cand_sha, "candidate unchanged since it was checked")
        mode = os.stat(live).st_mode & 0o7777
        fd, tmp = tempfile.mkstemp(prefix="." + CONTEXT + ".landing.", suffix=".tmp", dir=root)
        try:
            with os.fdopen(fd, "wb") as out, open(cand, "rb") as src:
                shutil.copyfileobj(src, out)
                out.flush()
                os.fsync(out.fileno())
            os.chmod(tmp, mode)
            check(sha256_file(tmp) == cand_sha, "temp copy = candidate")
            # [fix pass 3, Beta R2 finding 5] a publication seen by now stops before the
            # swap; one after this line is caught by the after-check (exit 3).
            try:
                pointer_now = pointer_identity(root)
            except Exception as e:                  # noqa: BLE001
                raise Stop(f"check failed: pointer readable just before the swap "
                           f"({type(e).__name__}: {e})")
            check(pointer_now == pointer_id0,
                  f"pointer still names the dataset Step 0 used, just before the swap "
                  f"(then {pointer_id0.get('version_id')}, now {pointer_now.get('version_id')})")
            os.replace(tmp, live)
            swapped = True
        except BaseException:
            if not swapped and os.path.exists(tmp):
                os.unlink(tmp)
            raise
        dfd = os.open(root, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
        after = sha256_file(live)
        with open(os.path.join(ev, "after.sha256"), "w") as f:
            f.write(f"{after}  {CONTEXT}\n")
        log(f"SWAP live {CONTEXT} replaced: {live_sha0} -> {after}")

        # ---------------------------------------------------------------- 7. after-checks (read only)
        check(after == cand_sha, "live context = candidate")
        ok, why = tcio.context_matches(json.load(open(live)), tcio.dataset_identity(V),
                                       params={"k_clusters": K, "recommended_window_size": W})
        check(ok, f"Step 0 would read the live context as fresh by identity ({why})")
        frz = dsa.freeze_for_run(ALIAS, run_label="step0_landing_check")
        c = tcio.load_accepted_context(live)
        check(c is not None, f"Step 1 loader accepts it with the frozen dataset {frz.version_id}")
        a = (c["regime_type"] == "short_persistence" and c["regime_type_confidence"] >= 0.70
             and c["regime_stable"])
        log(f"     Rule A inputs: {c['regime_type']} {c['regime_type_confidence']} "
            f"{c['regime_stable']} -> {'ACTIVE' if a else 'SKIPPED'} (restated here for the check only)")
        check(sha256_file(live) == after, "live context unchanged by the after-checks")
    except Stop as e:
        log(f"STOP {e}")
        rc = 3 if swapped else 1
    except Exception as e:                       # any other failure is a stop too
        log(f"STOP {type(e).__name__}: {e}")
        rc = 3 if swapped else 1
    except BaseException as e:                   # [fix pass 2, item 2] Ctrl-C, SIGTERM, SIGHUP
        stopped_by = type(e).__name__ + (f" {e}" if str(e) else "")
        log(f"STOP interrupted: {stopped_by}")
        rc = 3 if swapped else 1
    else:
        rc = 0
    finally:
        # [fix pass 2, items 2, 3, 5] the undo runs on every way out of the try. A second
        # signal during it is ignored, so the undo is not cut short.
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            try:
                signal.signal(sig, signal.SIG_IGN)
            except ValueError:
                pass
        try:
            if rc is None:                           # an exception escaped (cannot happen)
                rc = 3 if swapped else 1
            if live_sha0 is not None and not swapped:
                # the replace may have landed just before `swapped = True` was set
                now = sha256_file(live) if os.path.isfile(live) else None
                if cand_sha is not None and now == cand_sha and now != live_sha0:
                    swapped = True
                    rc = 3
            if live_sha0 is not None and not swapped:
                if made_hist and tcio is not None and hist is not None:
                    try:
                        for line in undo_this_run(tcio, hist, ev):
                            log(line)
                    except Exception as e:           # noqa: BLE001
                        log(f"     undo FAILED, history file left in the tree: "
                            f"{type(e).__name__}: {e}; report")
                same = os.path.isfile(live) and sha256_file(live) == live_sha0
                log(f"live {CONTEXT} byte-identical to before: {same}")
                if rc == 0 or not same:
                    rc = 1
            if os.path.isdir(ev) and log.path:
                with open(os.path.join(ev, "EVIDENCE.sha256"), "w") as f:
                    for name in sorted(os.listdir(ev)):
                        if name != "EVIDENCE.sha256" and os.path.isfile(os.path.join(ev, name)):
                            f.write(f"{sha256_file(os.path.join(ev, name))}  {name}\n")
            why = f" [interrupted: {stopped_by}]" if stopped_by else ""
            log({0: "RESULT: DONE - live context replaced, all checks passed",
                 1: "RESULT: STOPPED - live context NOT replaced; report the evidence folder to the owner",
                 3: "RESULT: REPLACED BUT AN AFTER-CHECK FAILED - the landing is done but not "
                    "verified and the history file is this run's carry; report; do not undo by "
                    "hand and do not rerun (runbook 'Interrupted run')"}[rc]
                + why + f" (exit {rc}; evidence {ev})")
        finally:
            if ctx_lock_fd is not None:               # [fix pass 3] released after the undo
                os.close(ctx_lock_fd)
                ctx_lock_fd = None
            for sig, h in old_handlers.items():
                try:
                    signal.signal(sig, h if h is not None else signal.SIG_DFL)
                except ValueError:
                    pass
    return rc


if __name__ == "__main__":
    sys.exit(main())
