"""s271a: attack on the Console O2 package of s266a. Each test fails on the package and names one break.

Synthetic records in temporary folders only; nothing is sent to any machine.
Run: python3 -m pytest tests/test_s271a_console_o2_attack.py -q
"""
import os
import shutil
import subprocess
import sys
import time
import unittest

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS)
import test_console_o2_cache_swap as tc  # noqa: E402
import test_console_o2_trust as tt  # noqa: E402
import test_console_o2_view as tv  # noqa: E402
import test_s263a_console_o2_attack as ta  # noqa: E402

NAME = tc.NAME


class Swap(tc.Base):
    def step(self, *args, env=None):
        return subprocess.run(["bash", tc.SWAP] + list(args), cwd=self.home, capture_output=True, text=True,
                              timeout=60, env=env)

    def test_live_that_is_a_link_into_the_cache_keeps_its_data(self):
        """The receiver accepts this layout. A refusal is fine, a deletion is not."""
        self.ok(self.copy())
        self.put(NAME + "/live_data/proxmox/day.jsonl")
        os.symlink("live_data", self.dest + "/live")
        for n in (2, 3):
            self.new_build(n)
            self.copy()
        self.assertTrue(self.files("day.jsonl"), "the receiver's data was deleted by the second copy")

    def test_another_copy_cannot_write_into_the_cache_in_use(self):
        """Two copies: both past "begin". A's swap succeeds while B's rsync is open in .incoming; the folder it has
        open becomes the cache in use. B is then cut. The lock is held inside each step only, not from begin to swap."""
        a, b = os.path.join(self.tmp, "A"), os.path.join(self.tmp, "B")
        for n, d in ((2, a), (3, b)):
            self.new_build(n)
            shutil.copytree(self.src, d)
        self.new_build(1)
        self.ok(self.copy())                                     # the cache in use, and an earlier one
        self.ok(self.copy())
        self.ok(self.step("begin", NAME))                        # B
        self.ok(self.step("begin", NAME))                        # A
        into = self.dest + ".incoming/"
        subprocess.run(["rsync", "-a", "--checksum", a + "/", into], check=True)
        # B's real rsync starts when A has finished its check (A's first rm) and is slow, as over a network.
        shims = os.path.join(self.tmp, "shims")
        os.makedirs(shims)
        with open(os.path.join(shims, "rm"), "w") as fh:
            fh.write("#!/bin/bash\nrsync -a --checksum --bwlimit=1 '%s/' '%s' >/dev/null 2>&1 9<&- & echo $! > '%s/pid'\n"
                     "sleep 0.3\n%s \"$@\"\n" % (b, into, self.tmp, shutil.which("rm")))
        os.chmod(os.path.join(shims, "rm"), 0o755)
        p = self.step("swap", NAME, self.sha(a), "a", env=dict(os.environ, PATH=shims + ":" + os.environ["PATH"]))
        with open(os.path.join(self.tmp, "pid")) as fh:
            pid = int(fh.read())
        end = time.time() + 30
        while time.time() < end and os.path.exists("/proc/%d" % pid) and self.sha() != self.sha(b):
            time.sleep(0.01)
        subprocess.run(["kill", "-9", str(pid)], capture_output=True)
        if p.returncode == 0:
            self.assertEqual(self.sha(), self.sha(a), "A's swap ended well, and B's file is now in the cache in use")
            self.ok(self.step("verify", NAME))


@unittest.skipUnless(tv.NODE, "node not available in this environment")
class CommandLine(ta.SentencesFromUncheckedText):
    def test_command_line_is_not_claimed_from_the_first_words_of_a_sentence(self):
        r = tt.rec_for("SYN_1")
        r["configuration"]["configured"]["overrides"] = {
            "dropout": {"source": "cli --dropout was not given; manifest default"}}
        visible, _ = self.shown(r, "o2-config-stages")
        self.assertNotIn("given on the command line", visible)


for _name in [n for n in dir(ta.SentencesFromUncheckedText) if n.startswith("test_")]:
    setattr(CommandLine, _name, None)
del ta.CopyScriptAttack

if __name__ == "__main__":
    unittest.main()
