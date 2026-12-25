#!/usr/bin/env python3
"""GATE-12 COORDINATOR WITNESS: is the coordinator on the port the one THIS launch started?

gate12_launch.sh section 5 releases the parked fleet when anything listens on port 5700. If this launch's
WATCHER was refused (B109, exit 3) while another run's coordinator listens there, the fleet would be released
to that other run (row B129 item 5; X-B109-LIMITS_R1 finding 4).

This script answers one question and changes nothing: it starts, stops and releases nothing. It passes only
if every process that holds a listening socket on exactly that port is the given WATCHER or a descendant of
it. Step 1 runs in its own session (agents/watcher_agent.py, _run_step_streaming, start_new_session), so the
parent chain in /proc is followed, not the session or process group. The coordinator binds inside the Step 1
process itself (miner/range_miner_coordinator.py, listen_sock).

gate12_launch.sh section 5 calls it before every release (owner ruling 2026-12-22 on P5). It does not read
the B109 switch: another run's coordinator is the wrong one in both positions of it.

Exit codes: 0 ours; 10 WATCHER has ended; 11 another process has the port; 12 the owner cannot be read;
13 nobody listens; 2 usage. Only 0 means that the fleet may be released.
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

OURS, WATCHER_ENDED, FOREIGN, UNREADABLE, NOT_BOUND = 0, 10, 11, 12, 13


def process(pid):
    """(state, parent pid, kernel start time), or None if there is no such process."""
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return f[0], int(f[1]), f[19]


def alive(pid, started):
    """Is it still that same process? One that ended but was not collected yet (Z, X) is not."""
    p = process(pid)
    return p is not None and p[0] not in "ZX" and p[2] == started


def listeners(port):
    """The pids that listen on exactly `port`; [] if nobody does. Raises if an owner cannot be read."""
    out = subprocess.run(["ss", "-H", "-ltnp"], capture_output=True, text=True, timeout=10)
    if out.returncode != 0:
        raise RuntimeError(f"ss ended with {out.returncode}: {out.stderr.strip()[:200]}")
    pids = set()
    for line in out.stdout.splitlines():
        fields = line.split()
        if len(fields) < 4 or fields[3].rpartition(":")[2] != str(port):
            continue
        found = re.findall(r"\bpid=(\d+)", line)
        if not found:
            raise RuntimeError(f"ss names no process for: {' '.join(fields[:5])}")
        pids.update(map(int, found))
    return sorted(pids)


def descends(pid, ancestor):
    """Is `pid` the process `ancestor` or below it, by the parent chain?"""
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == ancestor:
            return True
        seen.add(pid)
        p = process(pid)
        if p is None:
            return False
        pid = p[1]
    return False


def look(watcher, started, port):
    """One look: (exit code, reason)."""
    if not alive(watcher, started):
        return WATCHER_ENDED, f"WATCHER pid {watcher} has ended"
    try:
        pids = listeners(port)
    except Exception as e:
        return UNREADABLE, f"the owner of port {port} cannot be read: {type(e).__name__}: {e}"
    if not pids:
        return NOT_BOUND, f"nobody listens on port {port}"
    others = [p for p in pids if not descends(p, watcher)]
    if others:
        return FOREIGN, f"port {port} is held by pid {others}, not by WATCHER pid {watcher} or a child of it"
    if not alive(watcher, started):
        return WATCHER_ENDED, f"WATCHER pid {watcher} has ended"
    return OURS, f"port {port} is held by pid {pids}, below WATCHER pid {watcher}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--watcher-pid", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--wait-seconds", type=float, default=40)
    a = ap.parse_args(argv)
    first = process(a.watcher_pid)
    deadline = time.monotonic() + a.wait_seconds
    while True:
        code, why = look(a.watcher_pid, first and first[2], a.port)
        if code == OURS:  # again, just before it passes
            code, why = look(a.watcher_pid, first[2], a.port)
        if code in (OURS, WATCHER_ENDED, UNREADABLE) or time.monotonic() >= deadline:
            break
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    print(f"COORDINATOR WITNESS {'PASS' if code == OURS else 'FAIL'} ({code}): {why}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
