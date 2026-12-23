#!/usr/bin/env python3
"""[B123 d4, row B166; s384a design, s409a port, s414a fix round, s424a OFD lock] The
per-checkpoint-folder lock.

One Step 1 process at a time may use one checkpoint folder `<root>/.s172_checkpoint/<run_id>/`.

THE LOCK KIND [s424a; owner 2026-12-19 11:18 AM, option (b)]: an OPEN-FILE-DESCRIPTION (OFD) write
lock (`fcntl(fd, F_OFD_SETLK, ...)`, Linux >= 3.15) over the whole of `checkpoint.lock`, taken
through one fd that is opened O_CLOEXEC and kept private to this module for the life of the
process. Unlike the POSIX record lock of s409a/s414a, the holder cannot lose it silently: it is
NOT dropped when any other fd of the file is closed, in this process or another (the POSIX hazard
that made the /proc/locks self-check necessary). It is dropped only when every fd that refers to
the one open file description is closed: this module's own fd, or a copy of it in a forked child,
or at exit of the process (any end: exit, crash, kill -9, OOM kill; the kernel closes the fds).

Owner answers 2026-12-14 13:58, and where each is honoured:
  1. Refuse at once, non-zero exit, naming the holder: `take_checkpoint_folder_lock` never waits
     (F_OFD_SETLK, not F_OFD_SETLKW) and raises `CheckpointFolderBusyError`. The kernel reports
     no pid for an OFD lock (F_OFD_GETLK gives l_pid -1), so the holder is named from its holder
     record in the lock file (pid, host, run id, role, process start time), with whether that pid
     is alive with the recorded start time. Nothing catches it on the Step 1 path, so the process
     exits non-zero.
  2. Lock both fresh and resume runs: `_prepare_checkpoint_run_context` takes it in both branches
     (window_optimizer_integration_final.py); a fresh n_parallel > 1 run takes it before its
     partition phase as well (owner 2026-12-18 21:45, O2).
  3. Hold until the process ends: the fd is kept in `_HELD` for the life of the process and is
     never closed or unlocked by this module while its lock file exists. Every end of the process
     closes it, and the kernel drops the lock with it, so there is no stale lock to clean. No
     forked child keeps it (the fork requirement, below), so the lock ends with the process.
  4. Refuse to start when the checkpoint root is not on a local filesystem (owner rule
     2026-08-06): `require_local_filesystem` reads the folder's filesystem type from
     /proc/self/mountinfo and refuses any type not in `LOCAL_FILESYSTEM_TYPES`, and refuses when
     the type cannot be read. There is no override: no flag, no environment variable. [s424a] A
     kernel or filesystem that rejects the OFD lock call (EINVAL, ENOSYS, EOPNOTSUPP), or a
     platform without it, is refused the same way, naming
     `B148_CAUSE_CHECKPOINT_LOCK_UNSUPPORTED`; nothing falls back to another lock kind.
  5. A busy folder is a named B148 cause (`B148_CAUSE_CHECKPOINT_FOLDER_BUSY`). [s550a, Beta R5
     Q7; owner 2026-12-22 1:40 PM item 10] Step 1 stopped. B148 policy calls for owner escalation
     without automatic retry. (Row B148 is not built; this module promises nothing about what
     WATCHER does.) The refusal text carries the cause and `REFUSED`, so WATCHER's reason lines
     (agents/watcher_agent.py `step_reason_lines`) keep it.
  6. Steps 2-6 readers stay lock-free: nothing here is called on a read path.

THE FORK REQUIREMENT (owner 2026-12-14 13:58: no process forked after the lock is taken keeps it).
An OFD lock belongs to the open file description, which a fork SHARES with the child: a child that
kept its copy would hold the folder after its parent ended. Three guards, each by construction:
  * fork without exec (os.fork, multiprocessing's `fork` context, os.forkpty, subprocess with a
    preexec_fn): `os.register_at_fork(after_in_child=...)` closes every inherited fd of `_HELD`
    in the child before any child code runs, and empties `_HELD` there. The parent's fd is
    untouched, so the parent keeps the lock. `_FORK_GUARD` (taken in `before=`) makes a take and
    a fork exclude each other, so no child is made between the lock call and the recording of
    its fd.
  * exec (subprocess, multiprocessing `spawn`/`forkserver`, C libraries that fork+exec): the fd
    is O_CLOEXEC, so the program started by exec() does not have it.
  * same process: every held entry records the pid that took it; the self-check refuses any
    other pid (check i), and the module never trusts an inherited entry.

THE SELF-CHECK, FAIL CLOSED: `verify_checkpoint_folder_held` [owner 2026-12-18 O1; s424a]. With
the OFD lock, what can still separate this process from its lock is that it is not the process
that took it, or that `checkpoint.lock` at the path is no longer the file it locked. Two checks,
both must hold, else `CheckpointFolderLockLostError` (a named B148 cause, escalate, never retry):
  (i)  same process: an entry in `_HELD` whose pid is this pid;
  (ii) same file: the held fd is open and is the inode taken (fstat), and the path
       `checkpoint.lock` is still that inode (stat). A path that cannot be read for a storage
       reason raises `CheckpointLockStorageError` instead.
  [s424a] s414a's check (iii) (/proc/locks) and check (iv) (the holder nonce) are removed: (iii)
  answered a POSIX lock lost by a close, which an OFD lock cannot suffer, and /proc/locks is not a
  consistent snapshot under other processes' lock churn (s418a finding 2: held locks were
  reported lost). Removed with them: `read_proc_locks`, `_kernel_lists_my_lock`, the nonce.
  What a replaced or removed lock file means: the run's lock stays on the old inode, and a second
  process can take the new file. Nothing in this code base renames or removes `checkpoint.lock`
  (searched, s424a READY); it takes a hand action or a deliberate lock-break. Check (ii) catches
  it at the next check, and a re-take refuses too (s424a: `_forget_vanished` forgets only a
  vanished FOLDER, so the s414a gap-5 re-take of the new file is gone).

[s414a, owner 2026-12-19 08:49, P1 option B] WHAT A LOST LOCK DOES TO THE RUN: `stop_unless_held`.
  At every guarded write of a run (each trial start, each flush, every Optuna storage write of
  the run's study, the trial-end writes, each row binding, the end of the trials, the credit gate,
  the publication and [s424a] every write after the publication; [s550a, Beta R5 Q3-Q5] the entry
  of the search ledger's non-certifying record, the published-trial settings pair after the
  finalizer returns, and each candidate study file before automatic resume opens it) the
  self-check runs; a failed
  check prints the REFUSED line with the B148 cause and ends the process AT ONCE with os._exit
  (non-zero), so no exception handler, `finally` block, Optuna `tell` or ledger record runs after
  it. Nothing more is written by the run.

The holder record written into the lock file is information for the refusal message (answer 1);
the kernel decides who holds the lock.
"""
from __future__ import annotations

import errno
import fcntl
import json
import os
import socket
import struct
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple

#: The lock file inside the checkpoint folder. Never removed.
CHECKPOINT_LOCK_NAME = "checkpoint.lock"

#: [s424a] The Linux fcntl command of an OFD lock, set without waiting. Source: the Linux uapi
#: header include/uapi/asm-generic/fcntl.h (`#define F_OFD_SETLK 37`; F_OFD_GETLK 36,
#: F_OFD_SETLKW 38), the same number on every Linux architecture (no arch header overrides it),
#: Linux >= 3.15; glibc's bits/fcntl-linux.h carries the same value. Python's fcntl names it
#: from 3.9 on; the number is used directly so that a Python without the name still works, and
#: a kernel or filesystem that rejects it is refused (`CheckpointLockUnsupportedError`).
LINUX_F_OFD_SETLK = 37

#: [owner answer 5] The named B148 cause of a busy folder. B148 policy calls for owner
#: escalation without automatic retry [s550a].
B148_CAUSE_CHECKPOINT_FOLDER_BUSY = "checkpoint_folder_busy"
#: [owner answer 4] The named cause of a checkpoint root that is not on a local filesystem.
B148_CAUSE_CHECKPOINT_ROOT_NOT_LOCAL = "checkpoint_root_not_local"
#: [owner 2026-12-18 O1] The named cause of a run that no longer holds its folder's lock.
B148_CAUSE_CHECKPOINT_FOLDER_LOCK_LOST = "checkpoint_folder_lock_lost"
#: [s414a, gap 1; NEW name, for the owner] A storage error at the lock file (it could not be
#: opened, its holder record could not be written, or its path could not be read; or the lock
#: call failed for a reason other than another holder): not another process, not a lost lock.
B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR = "checkpoint_lock_storage_error"
#: [s424a; NEW name, for the owner] The kernel or filesystem rejects the OFD lock call (answer 4's
#: spirit: no lock that is not trusted, no fallback, no override).
B148_CAUSE_CHECKPOINT_LOCK_UNSUPPORTED = "checkpoint_lock_unsupported"
#: The causes of this module that recovery (row B148) must escalate to the owner and never retry.
B148_ESCALATE_NEVER_RETRY_CAUSES = frozenset({B148_CAUSE_CHECKPOINT_FOLDER_BUSY,
                                              B148_CAUSE_CHECKPOINT_ROOT_NOT_LOCAL,
                                              B148_CAUSE_CHECKPOINT_FOLDER_LOCK_LOST,
                                              B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR,
                                              B148_CAUSE_CHECKPOINT_LOCK_UNSUPPORTED})
#: [s414a, P1] The exit status of a run stopped by `stop_unless_held` (Step 1 stopped; B148 policy
#: calls for owner escalation without automatic retry [s550a]; the cause is named in the REFUSED
#: line, not in the status).
LOCK_LOST_EXIT_CODE = 1

#: [s550a; Beta R5 Q7, its sentence as written; owner 2026-12-22 1:40 PM item 10] The closing
#: sentence of every refusal of this module. It replaces "WATCHER escalates this to the owner and
#: never retries it", which nothing did (row B148 is not built). The cause token
#: (`B148_CAUSE=<cause>`) is unchanged; tests check the token and the behaviour, not this text.
STOP_SENTENCE = "Step 1 stopped. B148 policy calls for owner escalation without automatic retry."

#: [owner answer 4] Filesystem types accepted as local (an allow-list: anything else refuses).
LOCAL_FILESYSTEM_TYPES = frozenset({
    "ext2", "ext3", "ext4", "xfs", "btrfs", "f2fs", "zfs", "bcachefs", "jfs", "reiserfs",
    "tmpfs", "ramfs",
})

MOUNTINFO_PATH = "/proc/self/mountinfo"

# errnos of the OFD lock call that mean "the kernel or filesystem does not do this lock kind"
_UNSUPPORTED_ERRNOS = frozenset({errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP,
                                 getattr(errno, "ENOTSUP", errno.EOPNOTSUPP)})
_BUSY_ERRNOS = frozenset({errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK})


class CheckpointFolderLockError(RuntimeError):
    """The checkpoint folder lock refused this run. Always fail-closed; the run takes no trial."""

    cause = ""


class CheckpointFolderBusyError(CheckpointFolderLockError):
    """[owner answer 1] Another live process holds this checkpoint folder."""

    cause = B148_CAUSE_CHECKPOINT_FOLDER_BUSY


class CheckpointRootNotLocalError(CheckpointFolderLockError):
    """[owner answer 4] The checkpoint folder is not on a local filesystem."""

    cause = B148_CAUSE_CHECKPOINT_ROOT_NOT_LOCAL


class CheckpointFolderLockLostError(CheckpointFolderLockError):
    """[owner 2026-12-18 O1] This process does not (or no longer) hold its folder's lock."""

    cause = B148_CAUSE_CHECKPOINT_FOLDER_LOCK_LOST


class CheckpointLockStorageError(CheckpointFolderLockError):
    """[s414a, gap 1; s424a] The lock file's storage failed (not opened, holder record not
    written, its path not readable, or the lock call failed with a storage errno): the run is
    refused with the storage error named; never reported as another process taking the lock."""

    cause = B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR


class CheckpointLockUnsupportedError(CheckpointFolderLockError):
    """[s424a] The kernel or filesystem rejects the OFD lock call: refuse to start (answer 4's
    spirit), never fall back to another lock kind."""

    cause = B148_CAUSE_CHECKPOINT_LOCK_UNSUPPORTED


# {(st_dev, st_ino) of the lock file: (fd, folder realpath, pid that took it)}
_HELD: Dict[Tuple[int, int], Tuple[int, str, int]] = {}
# [s414a, gap 3] {folder realpath: pid that took it}. Never cleared by this module, and inherited
# by a forked child: a folder named here may be written only by a process that passes the
# self-check (a forked child fails check i). See `folder_requires_lock`.
_TAKEN: Dict[str, int] = {}
# [s414a, P1] The checkpoint folder of the Step 1 run in progress in this process (set by
# window_optimizer_integration_final.py once the run's folder is known); the run's writes outside
# the folder are guarded against it (`guard_run_write`, `guard_optuna_storage`).
_RUN_FOLDER: Optional[str] = None
# [s424a, fork requirement] a take and a Python-level fork exclude each other (see the top).
_FORK_GUARD = threading.RLock()


# ---------------------------------------------------------------------------------- fork
def _before_fork() -> None:
    _FORK_GUARD.acquire()


def _after_fork_in_parent() -> None:
    _FORK_GUARD.release()


def _after_fork_in_child() -> None:
    """[s424a, fork requirement] Close every inherited fd of the lock file in the child, before
    any child code runs. The child's copy and the parent's fd share one open file description;
    closing the copy drops one reference, not the lock, so the parent keeps it."""
    for fd, _real, _pid in list(_HELD.values()):
        try:
            os.close(fd)
        except OSError:
            pass
    _HELD.clear()
    try:
        _FORK_GUARD.release()
    except RuntimeError:
        pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork, after_in_parent=_after_fork_in_parent,
                        after_in_child=_after_fork_in_child)


# ---------------------------------------------------------------------------------- answer 4
def read_mountinfo() -> str:
    """The text of /proc/self/mountinfo. A seam: tests hand in the text of another filesystem."""
    with open(MOUNTINFO_PATH, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def _unescape_mount_path(p: str) -> str:
    # mountinfo escapes space, tab, newline and backslash as \ooo
    out, i = [], 0
    while i < len(p):
        if p[i] == "\\" and len(p[i + 1:i + 4]) == 3 and p[i + 1:i + 4].isdigit():
            out.append(chr(int(p[i + 1:i + 4], 8)))
            i += 4
        else:
            out.append(p[i])
            i += 1
    return "".join(out)


def filesystem_of(path: str, mountinfo_text: str) -> Tuple[Optional[str], Optional[str]]:
    """(filesystem type, mount point) of the mount holding `path` (a realpath), by the longest
    mount point that contains it; the last such line wins (a later mount covers an earlier one).
    (None, None) when no line matches."""
    best: Tuple[int, int, Optional[str], Optional[str]] = (-1, -1, None, None)
    for n, line in enumerate(mountinfo_text.splitlines()):
        parts = line.split()
        if "-" not in parts:
            continue
        sep = parts.index("-")
        if sep < 5 or sep + 1 >= len(parts):
            continue
        mnt, fstype = _unescape_mount_path(parts[4]), parts[sep + 1]
        inside = path == mnt or mnt == "/" or path.startswith(mnt.rstrip("/") + "/")
        if inside and (len(mnt), n) > best[:2]:
            best = (len(mnt), n, fstype, mnt)
    return best[2], best[3]


def require_local_filesystem(folder: str, *, mountinfo_text: Optional[str] = None) -> str:
    """[owner answer 4] Return the filesystem type of `folder`, or raise CheckpointRootNotLocalError
    when it is not in LOCAL_FILESYSTEM_TYPES or cannot be read. No override exists."""
    real = os.path.realpath(folder)
    try:
        text = read_mountinfo() if mountinfo_text is None else mountinfo_text
        fstype, mnt = filesystem_of(real, text)
    except Exception as e:                                  # unreadable: refuse, never guess
        fstype, mnt = None, f"unread ({type(e).__name__}: {e})"
    if fstype in LOCAL_FILESYSTEM_TYPES:
        return fstype
    raise CheckpointRootNotLocalError(
        f"REFUSED B148_CAUSE={B148_CAUSE_CHECKPOINT_ROOT_NOT_LOCAL}: the checkpoint folder {real} "
        f"is on filesystem type {fstype or 'UNKNOWN'} (mount {mnt or 'not found'}), which is not "
        f"a local filesystem ({', '.join(sorted(LOCAL_FILESYSTEM_TYPES))}). Checkpoints must be "
        f"on a local filesystem (owner rule 2026-08-06; owner 2026-12-14 13:58 item 4); the "
        f"folder lock is not trusted elsewhere. There is no override. Set PRNG_CHECKPOINT_ROOT "
        f"to a local folder. This run takes no trial and writes nothing to the checkpoint "
        f"folder; work done earlier in this invocation, before the lock, is not covered by this "
        f"refusal. {STOP_SENTENCE}")


# ---------------------------------------------------------------------------------- the lock call
def _flock_request() -> bytes:
    """struct flock for a write lock over the whole file. Linux x86_64 layout: short l_type,
    short l_whence, off_t l_start, off_t l_len, pid_t l_pid, padded to 32 bytes. l_pid must be 0
    for an OFD request (the kernel answers EINVAL otherwise)."""
    return struct.pack("hhqqi", fcntl.F_WRLCK, os.SEEK_SET, 0, 0, 0) + b"\0" * 8


def _ofd_setlk(fd: int) -> None:
    """The lock call (a seam: tests replace it to show each errno's refusal). Raises OSError."""
    fcntl.fcntl(fd, LINUX_F_OFD_SETLK, _flock_request())


# ---------------------------------------------------------------------------------- answer 1
def _read_holder_record(fd: int) -> Dict[str, Any]:
    raw = os.pread(fd, 65536, 0)
    info = json.loads(raw.decode("utf-8")) if raw else {}
    if not isinstance(info, dict):
        raise ValueError(f"not a JSON object: {raw[:200]!r}")
    return info


def _process_start_ticks(pid: int) -> Optional[int]:
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
            return int(fh.read().rsplit(")", 1)[1].split()[19])
    except Exception:
        return None


def _proc_stat_error(pid: int) -> str:
    """[s550a, Beta R5 Q7] Why /proc/<pid>/stat gave no start time, for the refusal text only."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
            fh.read()
        return "its start time could not be parsed"
    except Exception as e:
        return f"{type(e).__name__}: {getattr(e, 'strerror', None) or e}"


def _holder_text(fd: int) -> str:
    """[answer 1] The holder, named from its holder record (the kernel names no pid for an OFD
    lock), with whether the recorded pid is alive with the recorded start time on this host."""
    # [s550a, Beta R5 Q7] an unreadable or empty record, or an unreadable /proc record, is not
    # evidence of who holds the lock, whether a pid is dead, or when a record was written: the
    # text says "holder unknown" or "liveness unverified", nothing more
    try:
        info = _read_holder_record(fd)
    except Exception as e:
        return (f"holder unknown: the holder record is unreadable ({type(e).__name__}: {e}); the "
                f"kernel names no pid for this lock kind")
    pid = info.get("pid")
    if not info:
        alive = ("holder unknown: the holder record is empty (not yet written, or its write "
                 "failed)")
    elif info.get("host") not in (None, socket.gethostname()) or not isinstance(pid, int):
        alive = "not checked (another host or no pid)"
    else:
        ticks = _process_start_ticks(pid)
        if ticks is not None and info.get("process_start_ticks") is None:
            # [s557a, s552b NIT-1] the record has no start time to compare: no claim either way
            alive = f"pid {pid} alive, start time not recorded; holder unknown"
        elif ticks is None:
            alive = (f"pid {pid}: liveness unverified, /proc/{pid}/stat gave no start time "
                     f"({_proc_stat_error(pid)}); holder unknown")
        elif ticks != info.get("process_start_ticks"):
            alive = f"pid {pid} is now another process: the record is from an earlier holder"
        else:
            alive = f"pid {pid} is alive with the recorded start time"
    return (f"holder record {json.dumps(info, sort_keys=True)} ({alive}; the kernel names no pid "
            f"for this lock kind)")


# ---------------------------------------------------------------------------------- answers 1-3
def take_checkpoint_folder_lock(checkpoint_dir: str, *, run_id: str, role: str,
                                mountinfo_text: Optional[str] = None) -> Dict[str, Any]:
    """Take the lock of `checkpoint_dir` for the life of this process, or raise.

    Order: refuse a non-local filesystem (answer 4) on the nearest existing ancestor, so nothing
    is created on a non-local root; create the folder; check it again; open `checkpoint.lock`
    O_CLOEXEC once per process (an open error: CheckpointLockStorageError); fstat it (an error:
    the fd is closed, nothing is locked, CheckpointLockStorageError); F_OFD_SETLK a write lock on
    the whole file without waiting; on busy raise CheckpointFolderBusyError naming the holder
    (answer 1); on a rejected call raise CheckpointLockUnsupportedError; on another errno
    CheckpointLockStorageError. On success write the holder record and return it. The lock is
    never released by this module (answer 3), except that a take whose holder record cannot be
    written gives it up and refuses (s414a, gap 1).

    A second take of a folder this process already holds reuses its fd and first runs the
    self-check (O1): a lost lock raises CheckpointFolderLockLostError and is not re-taken; it
    writes nothing and returns the holder record written by the first take. [s424a] This holds
    also when `checkpoint.lock` was removed or replaced by another file (a hand action or a
    deliberate lock-break): the re-take refuses at check ii (s414a's gap-5 exception is gone);
    only a vanished folder's entry is forgotten (`_forget_vanished`)."""
    probe = os.path.abspath(checkpoint_dir)          # nothing is created on a non-local root
    while not os.path.exists(probe) and os.path.dirname(probe) != probe:
        probe = os.path.dirname(probe)
    require_local_filesystem(probe, mountinfo_text=mountinfo_text)
    real = os.path.abspath(checkpoint_dir)       # named in a refusal before the folder exists

    def storage(at: str, e: OSError, *, place: str = "the lock file") -> CheckpointLockStorageError:
        return CheckpointLockStorageError(
            f"REFUSED B148_CAUSE={B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR}: {at} of the checkpoint "
            f"folder {real} (run id {run_id}, {role}) failed: "
            f"{errno.errorcode.get(e.errno, e.errno)} ({e.strerror or e}). This is a storage "
            f"failure at {place}. This run takes no trial and writes "
            f"nothing more to the folder. {STOP_SENTENCE}")

    try:                                # [s550a, Beta R5 Q7] named, never a bare OSError
        os.makedirs(checkpoint_dir, exist_ok=True)
    except OSError as e:
        raise storage("the creation", e, place="the checkpoint folder") from None
    fstype = require_local_filesystem(checkpoint_dir, mountinfo_text=mountinfo_text)
    real = os.path.realpath(checkpoint_dir)
    path = os.path.join(real, CHECKPOINT_LOCK_NAME)

    with _FORK_GUARD:
        _forget_vanished()
        mine = _own_entry(real)
        if mine is not None:            # this process holds it already: never reopen (see top)
            # the self-check (O1); the holder record is NOT rewritten: a re-take writes nothing
            verify_checkpoint_folder_held(real)
            # [s550a, Beta R5 Q7] the reread is inside the error translation: an unreadable or
            # empty record is a named storage refusal, never a traceback or an empty mapping
            try:
                again = _read_holder_record(mine[1][0])
            except OSError as e:
                raise storage(f"the reread of the holder record in {CHECKPOINT_LOCK_NAME}",
                              e) from None
            except (ValueError, UnicodeDecodeError) as e:
                raise storage(f"the reread of the holder record in {CHECKPOINT_LOCK_NAME}",
                              OSError(errno.EIO, f"not a holder record: {e}")) from None
            except RecursionError as e:     # [s557a, s552b GAP-1] a deeply nested record
                raise storage(f"the reread of the holder record in {CHECKPOINT_LOCK_NAME}",
                              OSError(errno.EIO, f"not a holder record: RecursionError: {e}")
                              ) from None
            if not again or not isinstance(again.get("pid"), int):
                raise storage(f"the reread of the holder record in {CHECKPOINT_LOCK_NAME}",
                              OSError(errno.EIO, "the holder record is empty or has no pid"))
            return again
        if sys.platform != "linux":
            raise CheckpointLockUnsupportedError(
                f"REFUSED B148_CAUSE={B148_CAUSE_CHECKPOINT_LOCK_UNSUPPORTED}: the checkpoint "
                f"folder lock needs Linux open-file-description locks; this platform is "
                f"{sys.platform}. No other lock kind is used and there is no override. This run "
                f"takes no trial. {STOP_SENTENCE}")
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
        except OSError as e:            # [s418a NIT 5] named, never raw
            raise storage(f"the open of {CHECKPOINT_LOCK_NAME}", e) from None
        try:
            st = os.fstat(fd)           # [s418a NIT 3] before the lock: an error leaks nothing
        except OSError as e:
            os.close(fd)
            raise storage(f"the fstat of {CHECKPOINT_LOCK_NAME}", e) from None
        try:
            _ofd_setlk(fd)
        except OSError as e:
            try:
                if e.errno in _BUSY_ERRNOS:
                    raise CheckpointFolderBusyError(
                        f"REFUSED B148_CAUSE={B148_CAUSE_CHECKPOINT_FOLDER_BUSY}: the checkpoint "
                        f"folder {real} (run id {run_id}, {role}) is held by another live "
                        f"process: {_holder_text(fd)}. Two processes may not use one checkpoint "
                        f"folder at once (B123 d4; owner 2026-12-14 13:58 items 1-2). This run "
                        f"takes no trial and writes nothing to the folder; it is not retried. "
                        f"Work done earlier in this invocation, before the lock, is not covered "
                        f"by this refusal. {STOP_SENTENCE}"
                    ) from None
                if e.errno in _UNSUPPORTED_ERRNOS:
                    raise CheckpointLockUnsupportedError(
                        f"REFUSED B148_CAUSE={B148_CAUSE_CHECKPOINT_LOCK_UNSUPPORTED}: the kernel "
                        f"or the filesystem ({fstype}) of the checkpoint folder {real} rejects "
                        f"the open-file-description lock (F_OFD_SETLK): "
                        f"{errno.errorcode.get(e.errno, e.errno)} ({e.strerror}). The folder "
                        f"lock is not trusted here (owner 2026-12-14 13:58 item 4, owner rule "
                        f"2026-08-06); no other lock kind is used and there is no override. This "
                        f"run takes no trial. {STOP_SENTENCE}") from None
                raise storage("the lock call (F_OFD_SETLK)", e) from None
            finally:
                # the lock call failed, so this description holds no lock: closing releases nothing
                os.close(fd)
        key = (st.st_dev, st.st_ino)
        _HELD[key] = (fd, real, os.getpid())
    holder = {"pid": os.getpid(), "host": socket.gethostname(),
              "process_start_ticks": _process_start_ticks(os.getpid()),
              "since": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "run_id": run_id, "role": role, "filesystem": fstype,
              "lock_kind": "ofd"}
    data = json.dumps(holder, sort_keys=True).encode("utf-8")
    try:                                # information for answer 1
        os.ftruncate(fd, 0)
        wrote = os.pwrite(fd, data, 0)
        if wrote != len(data):
            raise OSError(errno.ENOSPC, f"short write: {wrote} of {len(data)} bytes")
        os.fsync(fd)
    except OSError as e:
        # [s414a, gap 1] fail closed, naming the storage error: a run whose holder record is not
        # on disk could not be named to a second process (answer 1), so it does not start. The
        # lock is given up (the fd closed: the only reference, since no fork keeps a copy).
        _HELD.pop(key, None)
        try:
            os.close(fd)
        except OSError:
            pass
        raise storage(f"the holder record write to {CHECKPOINT_LOCK_NAME}", e) from None
    _TAKEN[real] = os.getpid()
    return holder


def _own_entry(real: str):
    """(key, entry) of the folder `real` taken by THIS process, else None. Entries of another pid
    (a forked child whose at-fork hook did not run) are dropped here and their fd closed: the
    child's copy shares the parent's open file description, so closing it drops one reference,
    not the parent's lock."""
    me = os.getpid()
    for key, entry in list(_HELD.items()):
        if entry[2] != me:
            del _HELD[key]
            try:
                os.close(entry[0])
            except OSError:
                pass
    for key, entry in _HELD.items():
        if entry[1] == real:
            return key, entry
    return None


def _forget_vanished() -> None:
    """Drop held entries whose checkpoint FOLDER is gone (a removed test folder). Closing the fd of
    a vanished folder's lock file releases only the lock on that inode, never one on a live folder.

    [s414a, gap 2] Only what has VANISHED is forgotten (`os.stat` says ENOENT or ENOTDIR); any other
    error (EIO, ESTALE, ENOMEM, EACCES, ...) says nothing, so the entry and its fd are kept, and the
    lock with them. [s424a, s411a A2 and s418a item 6] The test is on the FOLDER, not on
    `checkpoint.lock`: a lock file removed or replaced while its folder exists (a hand action or a
    deliberate lock-break; a transient ENOENT) keeps the entry, so the take's self-check refuses
    (check ii) instead of locking the new file without a word (s414a gap 5)."""
    for key, (fd, real, _pid) in list(_HELD.items()):
        try:
            os.stat(real)
            continue
        except OSError as e:
            if e.errno not in (errno.ENOENT, errno.ENOTDIR):
                continue
        del _HELD[key]
        try:
            os.close(fd)
        except OSError:
            pass


def held_checkpoint_folders() -> Tuple[str, ...]:
    """The folders this process holds (for records and tests); never a parent's after fork."""
    me = os.getpid()
    return tuple(sorted(real for _fd, real, pid in _HELD.values() if pid == me))


# ---------------------------------------------------------------------------------- O1
def verify_checkpoint_folder_held(checkpoint_dir: str) -> None:
    """[owner 2026-12-18 O1; s424a] Fail closed unless this process still holds the lock of
    `checkpoint_dir`: check (i) same process, check (ii) same file (module text). Raises
    CheckpointFolderLockLostError, or CheckpointLockStorageError when the path cannot be read."""
    real = os.path.realpath(checkpoint_dir)

    def lost(why: str) -> CheckpointFolderLockLostError:
        return CheckpointFolderLockLostError(
            f"REFUSED B148_CAUSE={B148_CAUSE_CHECKPOINT_FOLDER_LOCK_LOST}: this process (pid "
            f"{os.getpid()}) does not hold the lock of the checkpoint folder {real}: {why}. "
            f"This run writes nothing more (no checkpoint, study, ledger, publication or output "
            f"file write after this line), does not take the lock again and stops (owner "
            f"2026-12-18 O1, fail closed). {STOP_SENTENCE}")

    mine = _own_entry(real)
    if mine is None:
        taker = _TAKEN.get(real)
        if taker is not None and taker != os.getpid():
            raise lost(f"the lock was taken by pid {taker}, and this process is not that process "
                       f"(a forked child holds no copy of its parent's lock) (check i)")
        raise lost("this process never took it (check i)")
    key, (fd, _real, _pid) = mine
    try:
        st = os.fstat(fd)
    except OSError as e:
        raise lost(f"its held fd {fd} is closed ({e.strerror}) (check ii)") from None
    if (st.st_dev, st.st_ino) != key:
        raise lost(f"its held fd {fd} is now another file (check ii)")
    try:
        pst = os.stat(os.path.join(real, CHECKPOINT_LOCK_NAME))
    except OSError as e:
        if e.errno not in (errno.ENOENT, errno.ENOTDIR):
            # [s414a, gap 2] a storage error, named as such; never "another process"
            raise CheckpointLockStorageError(
                f"REFUSED B148_CAUSE={B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR}: this process "
                f"(pid {os.getpid()}) cannot read the path of the lock file of the checkpoint "
                f"folder {real}: {errno.errorcode.get(e.errno, e.errno)} ({e.strerror}) "
                f"(check ii). This is a storage failure; whether the lock is still held cannot "
                f"be shown, so this run writes nothing more there and stops (fail closed). "
                f"{STOP_SENTENCE}") from None
        raise lost(f"{CHECKPOINT_LOCK_NAME} is gone ({e.strerror}): its lock no longer guards "
                   f"the folder, and another process may take a new lock file (check ii)") from None
    if (pst.st_dev, pst.st_ino) != key:
        raise lost(f"{CHECKPOINT_LOCK_NAME} was replaced by another file: its lock no longer "
                   f"guards the folder, and another process may hold the new file (check ii)")


# ---------------------------------------------------------------------------------- s414a, P1
def folder_requires_lock(checkpoint_dir) -> bool:
    """[s414a, gap 3] True when `checkpoint_dir` was taken by this process or by a process this one
    was forked from: a write there must pass the self-check first. A folder never taken (the
    D6.2 unit harness installs a flush context without a lock) is not checked."""
    if not checkpoint_dir:
        return False
    return os.path.realpath(checkpoint_dir) in _TAKEN


def set_run_folder(checkpoint_dir) -> None:
    """[s414a, P1] Name the checkpoint folder of the Step 1 run now in progress in this process
    (None: no run folder). The run's writes outside the folder are guarded against it."""
    global _RUN_FOLDER
    _RUN_FOLDER = os.path.realpath(checkpoint_dir) if checkpoint_dir else None


def run_folder() -> Optional[str]:
    return _RUN_FOLDER


def _stop_process(code: int) -> None:      # a seam only so that a test can see the call
    os._exit(code)


def stop_unless_held(checkpoint_dir, *, where: str) -> None:
    """[s414a, owner 2026-12-19 08:49, P1 option B] The self-check before a write of a run. If this
    process does not hold the lock of `checkpoint_dir` (any CheckpointFolderLockError of
    `verify_checkpoint_folder_held`), print the REFUSED line with its B148 cause and END THE
    PROCESS AT ONCE (os._exit, status LOCK_LOST_EXIT_CODE).

    Why os._exit and not an exception (owner rule 2026-08-06, the stronger mechanism): an
    exception can be caught and the run go on (the trial-history write catches every Exception);
    raised in the objective it makes Optuna write the trial FAIL into the study; raised anywhere
    it runs every `finally` and `except` on the way out (the S7 "search_raised" ledger record).
    os._exit runs none of them: the write that was about to happen, and every later one, never
    happens. To the checkpoint this is the same as a crash, which D6.2 recovers.

    [s418a NIT 4, s424a] Python's stdout/stderr buffers are flushed only in the process that took
    the folder: in a forked child they still hold the parent's unflushed text, which the parent
    writes itself, so a stopped child flushes nothing (its own unflushed text is dropped)."""
    try:
        verify_checkpoint_folder_held(checkpoint_dir)
        return
    except CheckpointFolderLockError as exc:
        msg = f"[B123-D4-LOCK] {where}: {exc}"
    if _TAKEN.get(os.path.realpath(checkpoint_dir)) == os.getpid():
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
    try:
        os.write(2, (msg + "\n").encode("utf-8", "replace"))
    except OSError:
        pass
    _stop_process(LOCK_LOST_EXIT_CODE)


def guard_run_write(where: str) -> None:
    """[s414a, P1] `stop_unless_held` for the run folder named by `set_run_folder` (no run folder:
    nothing to check)."""
    if _RUN_FOLDER is not None:
        stop_unless_held(_RUN_FOLDER, where=where)


#: The write methods of an Optuna storage (optuna.storages.BaseStorage, Optuna 4.x).
OPTUNA_STORAGE_WRITE_METHODS = frozenset({
    "create_new_study", "delete_study", "set_study_user_attr", "set_study_system_attr",
    "create_new_trial", "set_trial_param", "set_trial_state_values",
    "set_trial_intermediate_value", "set_trial_user_attr", "set_trial_system_attr",
    "record_heartbeat", "fail_stale_trials",
})


class _LockGuardedStorage:
    """[s414a, P1] Wraps the Optuna storage of a run's study: every write method first runs
    `stop_unless_held` on the run's checkpoint folder (ask, tell, user attributes, run records,
    enqueue). Reads pass through unchecked."""

    def __init__(self, inner, checkpoint_dir):
        self.__dict__["_d4_inner"] = inner
        self.__dict__["_d4_dir"] = os.path.realpath(checkpoint_dir)

    def __getattr__(self, name):
        attr = getattr(self.__dict__["_d4_inner"], name)
        if name in OPTUNA_STORAGE_WRITE_METHODS and callable(attr):
            folder = self.__dict__["_d4_dir"]

            def guarded(*a, **k):
                stop_unless_held(folder, where=f"Optuna storage {name}")
                return attr(*a, **k)
            return guarded
        return attr

    def __setattr__(self, name, value):
        setattr(self.__dict__["_d4_inner"], name, value)


def guard_optuna_storage(study, checkpoint_dir=None):
    """[s414a, P1] Put the guard around `study`'s storage (the run folder when `checkpoint_dir` is
    None; nothing when there is none). Returns `study`."""
    folder = checkpoint_dir or _RUN_FOLDER
    if folder and not isinstance(getattr(study, "_storage", None), _LockGuardedStorage):
        study._storage = _LockGuardedStorage(study._storage, folder)
    return study
