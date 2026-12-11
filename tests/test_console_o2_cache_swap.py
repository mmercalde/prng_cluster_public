#!/usr/bin/env python3
"""s266a: the receiver's live/ folder is never moved aside or deleted by a copy, an undo or a cut between two steps
(owner ruling 2026-12-11 08:20), plus the copy script's start folder and its dry run. s275a: no form of live/ loses data,
and one copy at a time.

Temporary folders only; a stand-in for ssh, nothing is sent to any machine. The runbook's own commands are run from its
text. A cut is a real kill -9 of the shell before or after one file command (a stand-in for mv, rm or mkdir on PATH).
Run: python3 -m pytest tests/test_console_o2_cache_swap.py -q
"""
import fcntl
import glob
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
import unittest

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS)
import test_console_o2_ingest as ti  # noqa: E402
import test_console_o2_serve as ts  # noqa: E402

ROOT = os.path.dirname(TESTS)
SCRIPT = os.path.join(ti.INGEST, "copy_to_ser8.sh")
SWAP = os.path.join(ti.INGEST, "cache_swap.sh")
NAME = "tfm_observation_cache"
DAY = "live/proxmox/pve-rig6600/2026-12-11.jsonl"

SHIM = """#!/bin/bash
# stand-in for {cmd}: counts the calls and kills the calling shell before or after call $CUT_AT
n=$(( $(cat "$CUT_COUNT" 2>/dev/null || echo 0) + 1 )); echo $n > "$CUT_COUNT"
[ "$n" = "$CUT_AT" ] && [ "$CUT_WHEN" = fail ] && exit 1
[ "$n" = "$CUT_AT" ] && [ "$CUT_WHEN" = start ] && mkdir -p "$CUT_LIVE" && echo late > "$CUT_LIVE/late.jsonl"
[ "$n" = "$CUT_AT" ] && [ "$CUT_WHEN" = before ] && {{ kill -9 $PPID; exit 1; }}
{real} "$@"; rc=$?
[ "$n" = "$CUT_AT" ] && [ "$CUT_WHEN" = after ] && kill -9 $PPID
exit $rc
"""


@unittest.skipIf(shutil.which("rsync") is None, "needs rsync")
class Base(unittest.TestCase):
    build = ti.CopyScript.build

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="s266a_")
        self.addCleanup(shutil.rmtree, self.tmp)
        self.home = os.path.join(self.tmp, "ser8home")
        self.dest = os.path.join(self.home, NAME)
        self.src = os.path.join(self.tmp, "build")
        os.makedirs(self.home)
        self.new_build(1)

    def new_build(self, n):
        """A source whose cache_manifest.json differs from every other build's."""
        shutil.rmtree(self.src, ignore_errors=True)
        self.build(manifest_tweak=lambda man: man.update(built_at="2026-12-0%dT00:00:00Z" % n))

    def copy(self, *extra, env=None):
        return subprocess.run(["bash", SCRIPT, "--src", self.src, "--local-dest", self.dest] + list(extra),
                              capture_output=True, text=True, timeout=120, env=env)

    def undo(self, env=None):
        return subprocess.run(["bash", SWAP, "undo", NAME], cwd=self.home, capture_output=True, text=True, timeout=60,
                              env=env)

    def ok(self, p):
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return p

    def put(self, rel, text="data\n"):
        path = os.path.join(self.home, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            fh.write(text)
        return path

    def sha(self, folder=None):
        """Which cache is in this folder."""
        with open(os.path.join(folder or self.dest, "cache_manifest.json"), "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()

    def files(self, name):
        return sorted(os.path.relpath(p, self.home) for p in
                      glob.glob(os.path.join(self.home, "**", name), recursive=True))

    def snapshot(self):
        return sorted((os.path.relpath(os.path.join(d, x), self.home), os.lstat(os.path.join(d, x)).st_ino)
                      for d, ds, fs in os.walk(self.home) for x in ds + fs)

    def cut_env(self, at, when):
        shims = os.path.join(self.tmp, "shims")
        os.makedirs(shims, exist_ok=True)
        for cmd in ("mv", "rm", "mkdir"):
            with open(os.path.join(shims, cmd), "w") as fh:
                fh.write(SHIM.format(cmd=cmd, real=shutil.which(cmd)).replace("&& mkdir -p", "&& %s -p" % shutil.which("mkdir")))
            os.chmod(os.path.join(shims, cmd), 0o755)
        count = os.path.join(self.tmp, "count")
        if os.path.exists(count):
            os.remove(count)
        return dict(os.environ, PATH=shims + ":" + os.environ["PATH"], CUT_AT=str(at), CUT_WHEN=when, CUT_COUNT=count,
                    CUT_LIVE=os.path.join(self.dest, "live", "proxmox"))


class LiveFolder(Base):
    def test_live_stays_in_the_cache_in_use_and_is_the_same_folder(self):
        self.ok(self.copy())
        day = self.put(NAME + "/" + DAY)
        inode = os.stat(os.path.join(self.dest, "live")).st_ino
        with open(day, "a") as receiver:                          # a receiver that keeps its file open all the time
            for n in (2, 3, 4):
                self.new_build(n)
                self.ok(self.copy())
                receiver.write("more\n")
                receiver.flush()
                self.assertEqual(self.sha(), self.sha(self.src))
                self.assertEqual(self.files("*.jsonl"), [NAME + "/" + DAY])
                self.assertEqual(os.stat(os.path.join(self.dest, "live")).st_ino, inode, "renamed, not copied")
                self.assertFalse(os.path.lexists(self.dest + ".prev/live"))
        with open(day) as fh:
            self.assertEqual(fh.read(), "data\n" + "more\n" * 3)

    def test_live_before_the_first_cache(self):
        self.put(NAME + "/" + DAY)
        self.ok(self.copy())
        self.assertEqual(self.files("*.jsonl"), [NAME + "/" + DAY])

    def cuts(self, act, name):
        """Run act() cut before and after each of its file commands. After every cut: the data is still there, never
        in .prev; a dry run changes nothing; the next act and the next copy end well."""
        done = 0
        for when in ("before", "after", "fail"):
            for at in range(1, 30):
                for d in glob.glob(self.dest + "*"):
                    shutil.rmtree(d)
                for n in (1, 2):                                  # an old cache, the cache in use, live/
                    self.new_build(n)
                    self.ok(self.copy())
                self.put(NAME + "/" + DAY)
                old = {self.sha(), self.sha(self.dest + ".prev")}
                self.new_build(3)
                with self.subTest(name, when=when, at=at):
                    p = act(self.cut_env(at, when))
                    with open(os.path.join(self.tmp, "count")) as fh:
                        if int(fh.read()) < at:
                            self.ok(p)
                            break
                    done += 1
                    self.assertNotEqual(p.returncode, 0)
                    where = self.files("*.jsonl")
                    self.assertEqual(len(where), 1, where)
                    self.assertIn(where[0], (NAME + "/" + DAY, NAME + ".next/" + DAY))
                    if when == "fail":                            # no crash: the command put things back itself
                        if "Run the same command again" not in p.stderr:
                            self.assertEqual(where, [NAME + "/" + DAY])
                            self.assertIn(self.sha(), old | {self.sha(self.src)})
                    before = self.snapshot()
                    self.ok(self.copy("--dry-run"))
                    self.assertEqual(self.snapshot(), before)
                    if name == "undo":
                        kept = os.path.isdir(self.dest + ".prev")
                        p = self.undo()
                        self.assertEqual(p.returncode == 0, kept, p.stdout + p.stderr)
                        self.assertEqual(self.files("*.jsonl"), [NAME + "/" + DAY])
                        self.assertIn(self.sha(), old)
                    self.ok(self.copy())
                    self.assertEqual(self.sha(), self.sha(self.src))
                    self.assertEqual(self.files("*.jsonl"), [NAME + "/" + DAY])
            else:
                self.fail("no end")
        return done

    def test_a_cut_at_every_step_of_a_copy(self):
        self.assertGreaterEqual(self.cuts(lambda env: self.copy(env=env), "copy"), 15)

    def test_a_cut_at_every_step_of_an_undo(self):
        self.assertGreaterEqual(self.cuts(lambda env: self.undo(env=env), "undo"), 12)

    def test_undo(self):
        self.ok(self.copy())
        first = self.sha()
        self.assertEqual(self.undo().returncode, 1)               # no earlier cache: nothing changes
        self.assertEqual(self.sha(), first)
        day = self.put(NAME + "/" + DAY)
        self.new_build(2)
        self.ok(self.copy())
        self.assertNotEqual(self.sha(), first)
        inode = os.stat(day).st_ino
        self.ok(self.undo())
        self.assertEqual(self.sha(), first)
        self.assertEqual(os.stat(day).st_ino, inode)
        self.assertEqual(os.listdir(self.home), [NAME])

    def test_undo_refuses_an_earlier_cache_that_is_not_whole(self):
        for n in (1, 2):
            self.new_build(n)
            self.ok(self.copy())
        os.remove(self.dest + ".prev/records/SYN_1/catboost.json")
        before = self.snapshot()
        self.assertEqual(self.undo().returncode, 1)
        self.assertEqual(self.snapshot(), before)

    def test_a_prev_that_holds_live_is_never_removed(self):
        for n in (1, 2):
            self.new_build(n)
            self.ok(self.copy())
        self.put(NAME + ".prev/" + DAY, "old\n")
        for both in (False, True):
            if both:
                self.put(NAME + "/" + DAY, "new\n")
            before = self.snapshot()
            for act in (self.copy, lambda: self.copy("--dry-run"), self.undo):
                p = act()
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertIn(NAME + ".prev/live holds receiver data", p.stderr)
                self.assertIn("Stop the receiver" if both else "Run: mv ", p.stderr)
                self.assertEqual(self.snapshot(), before)
        shutil.rmtree(os.path.join(self.dest, "live"))
        subprocess.run(re.search(r"Run: (mv \S+ \S+)", self.copy().stderr).group(1).split(), check=True)
        self.ok(self.copy())                                      # the printed advice works
        self.assertEqual(self.files("*.jsonl"), [NAME + "/" + DAY])

    def test_a_receiver_that_starts_between_two_renames_loses_nothing(self):
        late = 0
        for act, name in ((self.copy, "copy"), (self.undo, "undo")):
            for at in range(1, 10):
                for d in glob.glob(self.dest + "*"):
                    shutil.rmtree(d)
                for n in (1, 2):
                    self.new_build(n)
                    self.ok(self.copy())
                self.put(NAME + "/" + DAY)
                with self.subTest(name, at=at):
                    p = act(env=self.cut_env(at, "start"))
                    self.assertEqual(len(self.files("2026-12-11.jsonl")), 1)
                    self.assertEqual(len(self.files("late.jsonl")), 1 if int(open(os.path.join(self.tmp, "count")).read()) >= at else 0)
                    late += p.returncode != 0
                    if p.returncode:
                        self.assertIn("Nothing was deleted", p.stderr)
                    again = self.copy()
                    self.assertEqual(len(self.files("2026-12-11.jsonl")), 1)
                    if p.returncode:
                        self.assertEqual(again.returncode, 1)
                        self.assertRegex(again.stderr, "two places|so does the cache")
        self.assertGreaterEqual(late, 2)

    def test_two_runs_at_once_are_refused(self):
        self.ok(self.copy())
        self.put(NAME + "/" + DAY)
        fd = os.open(self.home, os.O_RDONLY)
        self.addCleanup(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX)
        before = self.snapshot()
        for p in (self.copy(), self.undo(), self.copy("--dry-run")):
            self.assertEqual(p.returncode, 1)
            self.assertIn("another copy or undo", p.stderr)
        self.assertEqual(self.snapshot(), before)

    LINKS = {"a folder in the cache": ("live", "live_data"), "the same, absolute": ("live", "{dest}/live_data"),
             "a folder in .prev": ("live", "../" + NAME + ".prev/live_data"), "a folder outside": ("live", "../outside"),
             "nothing": ("live", "nowhere"), "a link inside live": ("live/proxmox", "../live_data")}

    def test_no_form_of_live_loses_data(self):
        """s275a (attack s271a, break 1). A live/ that is a link, or holds one, is refused by every command and nothing
        changes, also with a shell that is killed at any step."""
        for form, (link, target) in self.LINKS.items():
            for d in glob.glob(self.home + "/*"):
                shutil.rmtree(d)
            for n in (1, 2):
                self.new_build(n)
                self.ok(self.copy())
            target = target.format(dest=self.dest)
            self.put(os.path.normpath(os.path.join(NAME, os.path.dirname(link), target, "day.jsonl"))
                     if not os.path.isabs(target) else os.path.join(target, "day.jsonl"))
            if form == "nothing":
                os.rename(os.path.join(self.dest, target), os.path.join(self.dest, "live_data"))
            os.makedirs(os.path.dirname(os.path.join(self.dest, link)), exist_ok=True)
            os.symlink(target, os.path.join(self.dest, link))
            before = self.snapshot()
            self.new_build(3)
            acts = [("copy", self.copy), ("copy", self.copy), ("undo", self.undo), ("dry run", lambda: self.copy("--dry-run"))]
            for at in (1, 2, 3):
                for when in ("before", "after"):
                    env = self.cut_env(at, when)
                    acts += [("cut copy", lambda env=env: self.copy(env=env)), ("cut undo", lambda env=env: self.undo(env=env))]
            for name, act in acts:
                with self.subTest(form=form, act=name):
                    p = act()
                    self.assertNotEqual(p.returncode, 0)
                    self.assertEqual(self.snapshot(), before)
                    if not name.startswith("cut"):
                        self.assertIn("is a link", p.stderr)
            # the printed advice: the real folder in the place of the link
            real = os.path.realpath(os.path.join(self.dest, link))
            if os.path.isdir(real):
                os.remove(os.path.join(self.dest, link))
                os.rename(real, os.path.join(self.dest, link))
                for n in (4, 5):
                    self.new_build(n)
                    self.ok(self.copy())
                self.assertEqual(self.files("day.jsonl"), [os.path.join(NAME, link, "day.jsonl")], form)

    def test_a_cache_that_is_a_link_is_refused_and_untouched(self):
        self.ok(self.copy())
        os.rename(self.dest, os.path.join(self.tmp, "elsewhere"))
        os.symlink(os.path.join(self.tmp, "elsewhere"), self.dest)
        for extra in ((), ("--dry-run",)):
            p = self.copy(*extra)
            self.assertEqual(p.returncode, 1)
            self.assertIn("not a plain folder", p.stderr)
        self.assertTrue(os.path.islink(self.dest))


RSYNC = """#!/bin/bash
# stand-in for rsync: the transfer into NAME.incoming copies one file, says so, waits for the word to go on, then runs.
# The far half of an rsync (--server) is the real one.
case " $* " in *" --server "*) exec {real} "$@";; esac
for last; do :; done
case "$last" in *.incoming/) ;; *) exec {real} "$@";; esac
echo $$ > "$GATE/pid"; mv "$GATE/pid" "$GATE/waiting"
for i in $(seq 600); do [ -e "$GATE/go" ] && exec {real} "$@"; sleep 0.05; done
"""


def wait_for(check, seconds=20):
    end = time.time() + seconds
    while not check():
        if time.time() > end:
            raise AssertionError("waited %d seconds" % seconds)
        time.sleep(0.02)


class OneCopyAtATime(Base):
    """s275a (attack s271a, break 2): the lock is held from the first step of a copy to the last."""

    def setUp(self):
        super().setUp()
        self.gate, shims = os.path.join(self.tmp, "gate"), os.path.join(self.tmp, "bin")
        os.makedirs(self.gate)
        os.makedirs(shims)
        with open(os.path.join(shims, "rsync"), "w") as fh:
            fh.write(RSYNC.format(real=shutil.which("rsync")))
        with open(os.path.join(shims, "ssh"), "w") as fh:            # the far end: its home is self.home
            fh.write('#!/bin/bash\nwhile [ "${1#-}" != "$1" ]; do [ "$1" = -o ] && shift; [ "$1" = -l ] && shift; shift; done\n'
                     'shift\ncd %s && HOME=%s exec sh -c "$*"\n' % (self.home, self.home))
        for n in ("rsync", "ssh"):
            os.chmod(os.path.join(shims, n), 0o755)
        self.env = dict(os.environ, TMPDIR=self.tmp, GATE=self.gate, PATH=shims + ":" + os.environ["PATH"])
        self.ok(self.copy())
        self.new_build(2)
        self.ok(self.copy())
        self.put(NAME + "/" + DAY)
        self.old = self.sha()
        self.a = os.path.join(self.tmp, "A")                         # copy A's source; self.src becomes copy B's
        self.new_build(3)
        shutil.copytree(self.src, self.a)
        self.new_build(4)

    def start_a(self, where):
        """Copy A, stopped in the middle of its transfer."""
        p = subprocess.Popen(["bash", SCRIPT, "--src", self.a] + where, env=self.env, start_new_session=True, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.addCleanup(self.end, p)
        wait_for(lambda: os.path.exists(self.gate + "/waiting"))
        return p

    def end(self, p):
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.stdout.close()
        p.wait()

    def refused(self):
        before = self.snapshot()
        for act in (self.copy, self.undo, lambda: self.copy("--dry-run")):
            p = act()
            self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
            self.assertIn("another copy or undo is working on", p.stderr)
            self.assertIn("The lock ends by itself", p.stderr)
        self.assertEqual(self.snapshot(), before)

    def free(self):
        fd = os.open(self.home, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
        finally:
            os.close(fd)

    def ways(self):
        return (("local", ["--local-dest", self.dest]), ("ssh", []))

    def again(self):
        for f in glob.glob(self.gate + "/*"):
            os.remove(f)

    def test_a_second_copy_is_refused_during_the_whole_copy(self):
        for name, where in self.ways():
            with self.subTest(name):
                p = self.start_a(where)
                self.refused()
                open(self.gate + "/go", "w").close()
                out = p.communicate(timeout=60)[0]
                self.assertEqual(p.returncode, 0, out)
                self.assertEqual(self.sha(), self.sha(self.a))
                self.ok(self.copy())                                  # afterwards it is free, and B can run
                self.assertEqual(self.sha(), self.sha(self.src))
                self.assertEqual(self.files("*.jsonl"), [NAME + "/" + DAY])
                self.again()

    def test_a_killed_copy_frees_the_lock(self):
        for name, where in self.ways():
            with self.subTest(name):
                old = self.sha()
                p = self.start_a(where)
                self.end(p)                                           # kill -9 of everything that belongs to the copy
                wait_for(self.free)
                self.assertEqual(self.sha(), old)
                self.ok(self.copy())
                self.assertEqual(self.sha(), self.sha(self.src))
                self.assertEqual(self.files("*.jsonl"), [NAME + "/" + DAY])
                self.again()
                self.new_build(5)

    def test_the_lock_stays_while_the_rsync_of_a_killed_copy_still_runs(self):
        for name, where in self.ways():
            with self.subTest(name):
                old = self.sha()
                p = self.start_a(where)
                os.kill(p.pid, signal.SIGKILL)                        # the script only; its rsync goes on
                time.sleep(0.3)
                self.refused()
                open(self.gate + "/go", "w").close()
                wait_for(self.free)
                self.assertEqual(self.sha(), old, "files that nobody ordered to swap are not swapped in")
                self.ok(self.copy())
                self.assertEqual(self.files("*.jsonl"), [NAME + "/" + DAY])
                self.again()
                self.new_build(5)

    def test_a_copy_whose_transfer_fails_says_so_and_frees_the_lock(self):
        for name, where in self.ways():
            with self.subTest(name):
                old = self.sha()
                p = self.start_a(where)
                with open(self.gate + "/waiting") as fh:
                    os.kill(int(fh.read()), signal.SIGKILL)
                out = p.communicate(timeout=60)[0]
                self.assertEqual(p.returncode, 1)
                self.assertIn("the files could not be copied", out)
                self.assertIn("Nothing was swapped", out)
                self.assertTrue(self.free())
                self.assertEqual(self.sha(), old)
                self.again()

    def test_a_session_that_gets_no_order_gives_up(self):
        with open(SWAP, encoding="utf-8") as fh:
            text = fh.read()
        self.assertEqual(text.count("\nORDER_WAIT=3600 "), 1)
        p = subprocess.Popen(["bash", "-c", text.replace("\nORDER_WAIT=3600 ", "\nORDER_WAIT=1 "), "x", "session", NAME],
                             cwd=self.home, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (p.stdin.close(), p.stdout.close(), p.stderr.close()))
        self.assertEqual(p.stdout.readline(), "ready\n")
        self.assertFalse(self.free())
        self.assertEqual(p.wait(timeout=20), 1)                       # stdin was never closed
        self.assertIn("Nothing was swapped", p.stderr.read())
        self.assertTrue(self.free())
        self.assertEqual(self.sha(), self.old)

    def test_writing_into_incoming_never_reaches_the_cache_in_use(self):
        """Also without the lock: a process that has NAME.incoming open before the swap still writes outside the cache."""
        step = lambda *a: subprocess.run(["bash", SWAP] + list(a), cwd=self.home, capture_output=True, text=True, timeout=60)
        self.ok(step("begin", NAME))
        subprocess.run(["rsync", "-a", self.a + "/", self.dest + ".incoming/"], check=True)
        fd = os.open(self.dest + ".incoming/records/SYN_1", os.O_RDONLY)
        late = open(self.dest + ".incoming/cache_manifest.json", "a")
        self.addCleanup(os.close, fd)
        self.ok(step("swap", NAME, self.sha(self.a), "a"))
        late.write("late")
        late.close()
        with self.assertRaises(FileNotFoundError):
            os.open("late.json", os.O_CREAT | os.O_WRONLY, dir_fd=fd)
        self.assertEqual(self.sha(), self.sha(self.a))
        self.ok(step("verify", NAME))

    def test_two_copies_started_together(self):
        """Real timing: a copy that says it succeeded is the cache in use, or an earlier one that the other replaced."""
        wins = {self.a: 0, self.src: 0}
        for i in range(12):
            first, second = (self.a, self.src) if i % 2 else (self.src, self.a)
            run = lambda src: subprocess.Popen(["bash", SCRIPT, "--src", src, "--local-dest", self.dest], text=True,
                                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            p = run(first)
            time.sleep(0.02 * (i // 2))
            q = run(second)
            outs = [(x.communicate(timeout=60)[0], x.returncode, src) for x, src in ((p, first), (q, second))]
            good = [src for _out, rc, src in outs if rc == 0]
            self.assertTrue(good, outs)
            self.assertIn(self.sha(), [self.sha(s) for s in good])
            for s in good:
                wins[s] += 1
            for out, rc, _src in outs:
                if rc:
                    self.assertIn("another copy or undo is working on", out)
                    self.assertEqual(len(good), 1)
            self.ok(subprocess.run(["bash", SWAP, "verify", NAME], cwd=self.home, capture_output=True, text=True))
            self.assertEqual(self.files("*.jsonl"), [NAME + "/" + DAY])


class Runbook(Base):
    """The commands in the runbook, as written there, with a stand-in for ssh."""

    def setUp(self):
        super().setUp()
        path = os.path.join(ROOT, "docs/drafts/console_o2_20261211/RUNBOOK_SER8_CACHE_s275a.md")
        if not os.path.exists(path):
            self.skipTest("the runbook draft is not in this tree")
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        self.blocks = {k: re.search(r"<!-- %s -->\n```\n(.*?)```" % k, text, re.S).group(1) for k in ("pull-block", "undo-block")}
        self.vm = os.path.join(self.tmp, "vm101home")
        os.makedirs(os.path.join(self.vm, "distributed_prng_analysis", "observation_console"))
        os.symlink(ti.INGEST, os.path.join(self.vm, "distributed_prng_analysis/observation_console/ingest"))
        os.symlink(self.src, os.path.join(self.vm, "tfm_observation_build"))
        shims = os.path.join(self.tmp, "bin")
        os.makedirs(shims)
        with open(os.path.join(shims, "ssh"), "w") as fh:
            fh.write('#!/bin/bash\nwhile [ "${1#-}" != "$1" ]; do [ "$1" = -o ] && shift; [ "$1" = -l ] && shift; shift; done\n'
                     'shift\ncd %s && HOME=%s exec bash -c "$*"\n' % (self.vm, self.vm))
        os.chmod(os.path.join(shims, "ssh"), 0o755)
        self.env = dict(os.environ, HOME=self.home, PATH=shims + ":" + os.environ["PATH"])

    def run_block(self, name, want=None):
        text = self.blocks[name].replace("PASTE_THE_FINGERPRINT_FROM_PART_1", want or self.sha(self.src))
        self.assertIn("-eq 47 ", self.blocks["pull-block"])
        text = text.replace("-eq 47 ", "-eq 5 ")                    # two records here, 44 there
        return subprocess.run(["bash"], input=text, cwd=self.home, env=self.env, capture_output=True, text=True, timeout=60)

    def test_pull_twice_undo_and_live(self):
        shas = []
        for n in (1, 2, 3):
            self.new_build(n)
            p = self.run_block("pull-block")
            self.assertIn("COPY DONE", p.stdout, p.stderr)
            if n == 1:
                self.put(NAME + "/" + DAY)
            shas.append(self.sha())
            self.assertEqual(self.files("*.jsonl"), [NAME + "/" + DAY])
            with open(os.path.join(self.dest, "copy_receipt.json")) as fh:
                self.assertEqual(json.load(fh)["cache_manifest_sha256"], self.sha(self.src))
        p = self.run_block("undo-block")
        self.assertIn("UNDO DONE", p.stdout, p.stderr)
        self.assertEqual(self.sha(), shas[1])
        self.assertEqual(self.files("*.jsonl"), [NAME + "/" + DAY])

    def test_a_second_block_is_refused_while_one_copies(self):
        self.run_block("pull-block")
        self.new_build(2)
        gate = os.path.join(self.tmp, "gate")
        os.makedirs(gate)
        with open(os.path.join(self.tmp, "bin", "rsync"), "w") as fh:
            fh.write(RSYNC.format(real=shutil.which("rsync")))
        os.chmod(os.path.join(self.tmp, "bin", "rsync"), 0o755)
        self.env["GATE"] = gate
        for killed in (True, False):
            text = self.blocks["pull-block"].replace("PASTE_THE_FINGERPRINT_FROM_PART_1", self.sha(self.src)).replace("-eq 47 ", "-eq 5 ")
            p = subprocess.Popen(["bash", "-c", text], cwd=self.home, env=self.env, stdout=subprocess.PIPE, text=True,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            wait_for(lambda: os.path.exists(gate + "/waiting"))
            before = self.snapshot()
            for block, word in (("pull-block", "COPY FAILED"), ("undo-block", "UNDO FAILED")):
                q = self.run_block(block)
                self.assertIn(word, q.stdout)
                self.assertIn("another copy or undo is working on", q.stderr)
            self.assertEqual(self.snapshot(), before)
            if killed:
                os.killpg(p.pid, signal.SIGKILL)
            else:
                open(gate + "/go", "w").close()
            out = p.communicate(timeout=60)[0]
            if not killed:
                self.assertIn("COPY DONE", out)
                self.assertEqual(self.sha(), self.sha(self.src))
            os.remove(gate + "/waiting")

    def test_a_refusal_says_so_and_keeps_everything(self):
        self.run_block("pull-block")
        self.put(NAME + "/" + DAY)
        here = self.sha()
        self.new_build(2)
        p = self.run_block("pull-block", want="0" * 64)
        self.assertIn("COPY FAILED", p.stdout)
        self.assertEqual((self.sha(), self.files("*.jsonl")), (here, [NAME + "/" + DAY]))
        self.put(NAME + ".prev/" + DAY)
        before = self.snapshot()
        for block, word in (("pull-block", "COPY FAILED"), ("undo-block", "UNDO FAILED")):
            p = self.run_block(block)
            self.assertIn(word, p.stdout)
            self.assertIn("holds receiver data", p.stderr)
            self.assertEqual(self.snapshot(), before)


class StartAndDryRun(Base):
    def test_started_from_anywhere_it_finds_its_own_folder(self):
        chain = os.path.join(self.tmp, "a link")
        os.symlink(SCRIPT, chain + "1")
        os.symlink("a link1", chain)
        decoy = os.path.join(self.tmp, "decoy")
        os.makedirs(os.path.join(decoy, "observation_console/ingest"))
        for cwd, start, src in ((self.tmp, "a link", self.src), (ROOT, "observation_console/ingest/copy_to_ser8.sh", self.src),
                                (ti.INGEST, "copy_to_ser8.sh", self.src), (self.tmp, SCRIPT, "build")):
            os.makedirs(os.path.join(decoy, "build"), exist_ok=True)
            with self.subTest(start=start, src=src):
                self.ok(subprocess.run(["bash", start, "--src", src, "--local-dest", self.dest], cwd=cwd, text=True,
                                       capture_output=True, timeout=120, env=dict(os.environ, CDPATH=decoy)))

    def test_dry_run_and_copy_give_the_same_verdict(self):
        def listed(rel, data=b"x"):
            path = os.path.join(self.src, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as fh:
                fh.write(data)
            with open(os.path.join(self.src, "SHA256SUMS"), "a") as fh:
                fh.write("%s  %s\n" % (hashlib.sha256(data).hexdigest(), rel))

        def wrong_sidecar():
            with open(os.path.join(self.src, "cache_manifest.json.sha256"), "w") as fh:
                fh.write("%s  SHA256SUMS\n" % hashlib.sha256(open(os.path.join(self.src, "SHA256SUMS"), "rb").read()).hexdigest())
        cases = {"good": lambda: None,
                 "stray file in records": lambda: listed("records/SYN_1/notes.txt"),
                 "file directly in records": lambda: listed("records/loose.json"),
                 "folder inside an experiment": lambda: listed("records/SYN_1/deep/x.json"),
                 "empty folder inside an experiment": lambda: os.makedirs(os.path.join(self.src, "records/SYN_1/a/b")),
                 "hash list names a file that is not copied": lambda: listed("not_copied.log"),
                 "fingerprint file names another file": wrong_sidecar,
                 "unlisted file outside records": lambda: open(os.path.join(self.src, "x.log"), "w").close(),
                 "too large": lambda: listed("records/SYN_1/big.json", b" " * (101 * 1024 * 1024))}
        verdicts = {}
        for name, change in cases.items():
            with self.subTest(name):
                self.new_build(1)
                change()
                dry, real = self.copy("--dry-run"), self.copy()
                self.assertEqual(dry.returncode, real.returncode, dry.stderr + real.stderr)
                verdicts[name] = real.returncode
        self.assertEqual([n for n, rc in verdicts.items() if rc == 0], ["good", "unlisted file outside records"])

    def test_nothing_is_left_in_the_temporary_folder(self):
        t = os.path.join(self.tmp, "t")
        os.makedirs(t)
        for extra in ((), ("--dry-run",)):
            self.ok(self.copy(*extra, env=dict(os.environ, TMPDIR=t)))
            self.assertEqual(os.listdir(t), [])

    def test_the_ssh_way_gives_the_same_result(self):
        shims = os.path.join(self.tmp, "bin")
        os.makedirs(shims)
        with open(os.path.join(shims, "ssh"), "w") as fh:           # the far login shell is sh, its home is self.home
            fh.write('#!/bin/bash\nwhile [ "${1#-}" != "$1" ]; do [ "$1" = -o ] && shift; [ "$1" = -l ] && shift; shift; done\n'
                     'shift\ncd %s && HOME=%s exec sh -c "$*"\n' % (self.home, self.home))
        os.chmod(os.path.join(shims, "ssh"), 0o755)
        env = dict(os.environ, PATH=shims + ":" + os.environ["PATH"])
        for extra in (["--dry-run"], [], []):
            self.ok(subprocess.run(["bash", SCRIPT, "--src", self.src] + extra, capture_output=True, text=True, env=env, timeout=120))
            if not extra:
                self.assertEqual(self.sha(), self.sha(self.src))
                self.put(NAME + "/" + DAY)
        self.assertEqual(self.files("*.jsonl"), [NAME + "/" + DAY])


if __name__ == "__main__":
    unittest.main()
