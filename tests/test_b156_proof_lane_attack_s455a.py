"""B156 attack tests (s455a, Claude attack of the Codex-built proof-lane runner).

Run: python3 -B tests/test_b156_proof_lane_attack_s455a.py -v   (needs pytest only for py-form cases)
Scratch: $B156_ATTACK_SCRATCH, default /tmp/b156f_scratch/attack.

Holds pins round-zero behaviour. Breaks verifies the round-one fixes.
Limits documents the F6 and F11 behaviours accepted for this round.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_b156_proof_lane as shipped  # noqa: E402

shipped.SCRATCH = Path(os.environ.get("B156_ATTACK_SCRATCH",
                                      shipped.SCRATCH_ROOT / "attack"))
SERIAL = shipped.SERIAL_SUITE


class Harness(shipped.ProofLaneTest):
    """Reuses the shipped fixture (tool copy, private lock, synthetic source) without its tests."""

    def run_lane(self, lane, suites, env=None, expected=None, timeout=30):
        process = self.start(lane, suites, env=env)
        output, _ = process.communicate(timeout=timeout)
        if expected is not None:
            self.assertEqual(process.returncode, expected, (output, self.events(lane)))
        return process.returncode, output

    def ends(self, lane):
        return [e for e in self.events(lane) if e["event"] == "suite_end"]

    def kill_pidfile(self, path):
        def kill():
            if path.exists():
                try:
                    os.kill(int(path.read_text()), signal.SIGKILL)
                except (ProcessLookupError, ValueError):
                    pass
        self.addCleanup(kill)

    def snapshot_tree(self, repo):
        snapshot = {}
        for path in repo.rglob("*"):
            mode = path.lstat().st_mode
            payload = None
            if stat.S_ISLNK(mode):
                payload = os.readlink(path)
            elif stat.S_ISREG(mode):
                payload = hashlib.sha256(path.read_bytes()).hexdigest()
            snapshot[path.relative_to(repo)] = (mode, payload)
        return snapshot

    def assert_disposable_refusal(self, lane, repo, reason, env=None, via=None):
        before = self.snapshot_tree(repo)
        self.finish(self.start(lane, "sc tests/ok.py\n", env=env, repo=via or repo), expected=2)
        self.assertIn(reason, self.event(lane, "stopped")["error"])
        self.assertEqual(self.snapshot_tree(repo), before)
        self.assertFalse(any(e["event"] == "push_probe" for e in self.events(lane)))


for _name in [n for n in dir(shipped.ProofLaneTest) if n.startswith("test_")]:
    setattr(Harness, _name, None)


ESCAPE = """
import os, sys, time
from pathlib import Path
root = Path(sys.argv[1])
pid = os.fork()
if pid == 0:
    os.setsid()
    (root / "daemon.pid").write_text(str(os.getpid()))
    if sys.argv[2] == "wait":
        deadline = time.monotonic() + 10
        while not (root / "daemon.release").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
    else:
        time.sleep(float(sys.argv[2]))
    print("late write from escaped child", flush=True)
    (root / "daemon.done").touch()
    os._exit(0)
while not (root / "daemon.pid").exists():
    time.sleep(0.01)
"""


class Holds(Harness):
    def test_package_under_data_is_refused(self):
        write = shipped.write
        write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        write(self.source, "data/planted.txt", "x\n")
        shipped.git(self.source, "add", "-f", "--", "data/planted.txt")
        self.package.write_bytes(subprocess.check_output(
            ["git", "-C", str(self.source), "diff", "--cached", "--binary", "--", "data"]))
        self.assertIn(b"data/planted.txt", self.package.read_bytes())
        self.run_lane("NEW", "sc tests/ok.py\n", expected=2)
        self.assertEqual(shipped.git(self.root / "NEW", "rev-parse", "HEAD"), self.base)
        self.assertFalse(any(e["event"] == "suite_start" for e in self.events("NEW")))

    def test_package_with_parent_path_is_refused(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        self.package.write_text(
            "diff --git a/../escape.txt b/../escape.txt\nnew file mode 100644\n"
            "--- /dev/null\n+++ b/../escape.txt\n@@ -0,0 +1 @@\n+x\n")
        self.run_lane("NEW", "sc tests/ok.py\n", expected=2)
        self.assertFalse((self.root / "escape.txt").exists())

    def test_inherited_git_dir_is_ignored(self):
        shipped.write(self.source, "tests/ok.py",
                      "import os\nassert not [k for k in os.environ if k.startswith('GIT_D')]\n")
        self.lanes("BASE", "DECOY")
        decoy = self.root / "DECOY"
        (decoy / "data").mkdir()
        (decoy / "data" / "keep").write_text("decoy")
        env = dict(os.environ, GIT_DIR=str(decoy / ".git"), GIT_WORK_TREE=str(decoy))
        self.run_lane("BASE", "sc tests/ok.py\n", env=env, expected=0)
        self.assertEqual((decoy / "data" / "keep").read_text(), "decoy")

    def test_branch_not_moved_and_single_parent(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        repo = self.root / "NEW"
        shipped.git(repo, "checkout", "-q", "-B", "main")
        branch = shipped.git(repo, "symbolic-ref", "HEAD")
        self.make_package("tests/added.py", "pass\n")
        self.run_lane("NEW", "sc tests/added.py\n", expected=0)
        self.assertEqual(shipped.git(repo, "rev-parse", branch), self.base)
        parents = shipped.git(repo, "rev-list", "--parents", "-n1", "HEAD").split()[1:]
        self.assertEqual(parents, [self.base])
        self.assertEqual(shipped.git(repo, "remote"), "")

    def test_data_file_or_symlink_stops_and_leaves_target(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        repo = self.root / "BASE"
        outside = self.root / "outside_dir"
        outside.mkdir()
        (repo / "data").symlink_to(outside)
        self.run_lane("BASE", "sc tests/ok.py\n", expected=2)
        self.assertEqual(list(outside.iterdir()), [])
        (repo / "data").unlink()
        (repo / "data").write_text("a file")
        shutil.rmtree(self.root / "BASE-out")
        self.run_lane("BASE", "sc tests/ok.py\n", expected=2)
        self.assertEqual((repo / "data").read_text(), "a file")

    def test_awkward_names_readonly_dirs_and_outward_dir_link_are_emptied_safely(self):
        shipped.write(self.source, "tests/check.py",
                      "from pathlib import Path\nassert not list(Path('data').iterdir())\n")
        self.lanes("BASE")
        data = self.root / "BASE" / "data"
        data.mkdir()
        (data / "-rf").write_text("dash")
        (data / "new\nline").write_text("nl")
        ro = data / "ro" / "deep"
        ro.mkdir(parents=True)
        (ro / "f").write_text("x")
        ro.chmod(0o500)
        (data / "ro").chmod(0o500)
        outside = self.root / "outside_tree"
        (outside / "sub").mkdir(parents=True)
        (outside / "sub" / "precious").write_text("keep")
        (data / "link_dir").symlink_to(outside)
        self.run_lane("BASE", "sc tests/check.py\n", expected=0)
        self.assertEqual((outside / "sub" / "precious").read_text(), "keep")

    def test_dash_spelled_and_dot_spelled_serial_suite_still_matches(self):
        shipped.write(self.source, "tests/test_s172_fake.py", "pass\n")
        self.lanes("BASE")
        self.run_lane("BASE", "sc ./tests/test_s172_fake.py\nsc tests//test_s172_fake.py\n",
                      expected=0)
        starts = [e for e in self.events("BASE") if e["event"] == "suite_start"]
        self.assertEqual([e["serial"] for e in starts], [True, True])

    def test_quoted_args_and_comments_do_not_reach_a_shell(self):
        shipped.write(self.source, "tests/args.py",
                      "import sys, json\nprint(json.dumps(sys.argv[1:]))\n")
        self.lanes("BASE")
        self.run_lane("BASE", "# comment\n\n  sc tests/args.py 'a; touch pwned' \"$(id)\" # tail\n",
                      expected=0)
        log = (self.root / "BASE-out" / "0001" / "suite.log").read_text()
        self.assertIn('["a; touch pwned", "$(id)"]', log)
        self.assertFalse((self.root / "BASE" / "pwned").exists())

    def test_missing_suite_is_absent_and_lane_exits_one(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        self.run_lane("BASE", "sc tests/nope.py\nsc tests/ok.py\n", expected=1)
        self.assertEqual([e["status"] for e in self.ends("BASE")], ["ABSENT", "PASS"])

    def test_suite_parent_component_is_refused_even_when_it_stays_inside(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        shipped.write(self.source, "examples/readme.txt", "tracked directory\n")
        self.lanes("BASE")
        self.run_lane("BASE", "sc examples/../tests/ok.py\n", expected=2)
        self.assertIn("expected a clone-relative Python file", self.event("BASE", "stopped")["error"])

    def test_term_ignoring_suite_is_killed_after_grace(self):
        shipped.write(self.source, "tests/stubborn.py",
                      "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                      "time.sleep(30)\n")
        self.lanes("BASE")
        policy = json.loads(self.policy.read_text())
        policy["suite_seconds"]["tests/stubborn.py"] = 1
        policy["kill_grace_seconds"] = 1
        self.policy.write_text(json.dumps(policy))
        t0 = time.monotonic()
        self.run_lane("BASE", "sc tests/stubborn.py\n", expected=1)
        self.assertLess(time.monotonic() - t0, 10)
        self.assertNotEqual(self.ends("BASE")[0]["status"], "PASS")

    def test_prepare_refuses_wrong_head_and_dirty_tracked_file(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        repo = self.root / "NEW"
        self.make_package("tests/added.py", "pass\n")
        (repo / "tests/ok.py").write_text("raise SystemExit(0)  # dirty\n")
        self.run_lane("NEW", "sc tests/ok.py\n", expected=2)
        self.assertIn("local changes", self.events("NEW")[-1]["error"])
        shipped.git(repo, "checkout", "-q", "--", "tests/ok.py")
        other = shipped.git(repo, "commit-tree", shipped.git(repo, "write-tree"), "-p",
                            self.base, "-m", "not base")
        shipped.git(repo, "update-ref", "--no-deref", "HEAD", other)
        shutil.rmtree(self.root / "NEW-out")
        self.run_lane("NEW", "sc tests/ok.py\n", expected=2)
        self.assertIn("HEAD must equal", self.events("NEW")[-1]["error"])
        self.assertEqual(shipped.git(repo, "rev-parse", "HEAD"), other)

    def test_suite_that_moves_head_stops_the_next_reset(self):
        shipped.write(self.source, "tests/mover.py", """
import subprocess
subprocess.check_call(["git", "-c", "user.name=x", "-c", "user.email=x@x",
                       "commit", "-q", "--allow-empty", "-m", "moved"])
""")
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        self.run_lane("BASE", "sc tests/mover.py\nsc tests/ok.py\n", expected=2)
        self.assertIn("HEAD changed", self.event("BASE", "stopped")["error"])

    def test_second_runner_on_same_clone_is_refused_at_once(self):
        shipped.write(self.source, "tests/hold.py", """
import sys, time
from pathlib import Path
Path(sys.argv[1], "held").touch()
while not Path(sys.argv[1], "go").exists():
    time.sleep(0.02)
""")
        self.lanes("BASE")
        first = self.start("BASE", f"sc tests/hold.py {self.root}\n")
        self.assertTrue(self.wait_for((self.root / "held").exists))
        command = [sys.executable, "-B", str(self.tool), "BASE", "--repo", str(self.root / "BASE"),
                   "--base", self.base, "--suites", str(self.root / "BASE.list"),
                   "--output", str(self.root / "BASE-out2")]
        try:
            second = subprocess.run(command, capture_output=True, timeout=5)
        finally:
            (self.root / "go").touch()
        first.communicate(timeout=15)
        self.assertEqual(second.returncode, 2)

    def test_output_inside_clone_and_tool_inside_clone_are_refused(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        repo = self.root / "BASE"
        shipped.write(self.root, "s.list", "sc tests/ok.py\n")
        base = [sys.executable, "-B", str(self.tool), "BASE", "--repo", str(repo),
                "--base", self.base, "--suites", str(self.root / "s.list")]
        (repo / "untracked.keep").write_text("refusal must come before any reset")
        r = subprocess.run(base + ["--output", str(repo / "results")], capture_output=True)
        self.assertEqual(r.returncode, 2)
        self.assertTrue((repo / "untracked.keep").exists())
        inner = repo / "scripts" / "proof_lane.py"
        inner.parent.mkdir()
        shutil.copyfile(self.tool, inner)
        shutil.copyfile(self.policy, inner.with_name("proof_lane_policy.conf"))
        r = subprocess.run([sys.executable, "-B", str(inner)] + base[3:] +
                           ["--output", str(self.root / "o2"), "--policy", str(self.policy)],
                           capture_output=True)
        self.assertEqual(r.returncode, 2, r.stderr)

    def test_background_child_in_suite_group_is_killed_and_status_is_failed(self):
        shipped.write(self.source, "tests/bg.py", """
import os, sys, time
from pathlib import Path
if os.fork() == 0:
    time.sleep(1.5)
    Path(sys.argv[1], "bg.alive").touch()
    os._exit(0)
""")
        shipped.write(self.source, "tests/fail.py", "raise SystemExit(1)\n")
        self.lanes("BASE")
        self.run_lane("BASE", f"sc tests/bg.py {self.root}\nsc tests/fail.py\n", expected=1)
        time.sleep(2)
        self.assertFalse((self.root / "bg.alive").exists())
        self.assertEqual([e["status"] for e in self.ends("BASE")],
                         ["PASS", "FAILED_OR_INCOMPLETE"])

    def test_killed_runner_leaves_lock_with_orphan_suite(self):
        shipped.write(self.source, SERIAL, """
import os, sys, time
from pathlib import Path
root, side = Path(sys.argv[1]), sys.argv[2]
(root / ("entered-" + side)).touch()
deadline = time.monotonic() + 10
while not (root / "release").exists() and time.monotonic() < deadline:
    time.sleep(0.02)
""")
        self.lanes("BASE", "NEW")
        self.make_package("candidate.txt", "x\n")
        base = self.start("BASE", f"sc {SERIAL} {self.root} BASE\n")
        self.assertTrue(self.wait_for((self.root / "entered-BASE").exists))
        base.kill()
        base.communicate(timeout=5)
        new = self.start("NEW", f"sc {SERIAL} {self.root} NEW\n")
        try:
            overlap = self.wait_for((self.root / "entered-NEW").exists, 1)
        finally:
            (self.root / "release").touch()
        new.communicate(timeout=15)
        self.assertFalse(overlap, "orphaned BASE suite lost the shared lock when its runner died")


class Breaks(Harness):
    def test_F1_missing_marker_leaves_clone_unchanged(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        repo = self.root / "NEW"
        (repo / ".git" / "proof-lane-disposable").unlink()
        shipped.write(repo, "data/synthetic.bin", "keep")
        shipped.write(repo, "scratch.txt", "keep")
        self.make_package("candidate.txt", "candidate\n")
        self.assert_disposable_refusal("NEW", repo, "marker missing")

    def test_F1_protected_remote_urls_leave_marked_clone_unchanged(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE", "PUBLIC", "REWRITE", "MASKED")
        origin = self.root / "BASE"
        public = self.root / "PUBLIC"
        rewritten = self.root / "REWRITE"
        masked = self.root / "MASKED"
        shipped.git(origin, "remote", "add", "arbitrary",
                    "git@GitHub.COM:MMercalde/prng_cluster_project.GIT/")
        shipped.git(public, "remote", "set-url", "--push", "origin",
                    "ssh://git@github.com/MMercalde/prng_cluster_public.git/")
        shipped.git(rewritten, "remote", "set-url", "origin", "synthetic:prng_cluster_public.git")
        shipped.git(rewritten, "config",
                    "url.https://github.com/mmercalde/.insteadOf", "synthetic:")
        protected = "ssh://git@ssh.github.com:443/mmercalde/prng_cluster_public.git"
        shipped.git(masked, "remote", "set-url", "origin", protected)
        shipped.git(masked, "config", f"url.{self.source}.insteadOf", protected)
        for lane, repo, reason in (("BASE", origin, "uses a protected"),
                                   ("PUBLIC", public, "uses a protected"),
                                   ("REWRITE", rewritten, "resolves to a protected"),
                                   ("MASKED", masked, "uses a protected")):
            # BASE never probes a push. The configured URLs are used only for comparison.
            with self.subTest(repo=repo.name):
                shipped.write(repo, "data/synthetic.bin", "keep")
                try:
                    self.assert_disposable_refusal("BASE", repo, reason)
                finally:
                    out = self.root / "BASE-out"
                    if out.exists():
                        out.rename(self.root / f"refusal-{lane}")

    def test_F1_real_checkout_and_symlink_leave_marked_clone_unchanged(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        home = self.root / "home"
        home.mkdir()
        repo = home / "distributed_prng_analysis"
        (self.root / "BASE").rename(repo)
        shipped.write(repo, "data/synthetic.bin", "keep")
        self.protect_checkout(repo)
        env = dict(os.environ, HOME=str(home))
        self.assert_disposable_refusal("BASE", repo, "real checkout", env=env)
        (self.root / "BASE-out").rename(self.root / "direct-refusal")
        alias = self.root / "BASE"
        alias.symlink_to(repo)
        self.assert_disposable_refusal("BASE", repo, "real checkout", env=env, via=alias)

    def test_F2_last_suite_moves_head_and_adds_remote_but_lane_stops(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        self.make_package("tests/rogue.py", """
import subprocess
g = ["git", "-c", "user.name=x", "-c", "user.email=x@x"]
subprocess.check_call(g + ["commit", "-q", "--allow-empty", "-m", "rogue"])
subprocess.check_call(g + ["remote", "add", "origin", "../source"])
""")
        self.run_lane("NEW", "sc tests/ok.py\nsc tests/rogue.py\n", expected=2)
        self.assertIn("Git state changed", self.event("NEW", "stopped")["error"])
        final = self.events("NEW")[-1]
        self.assertEqual(final["event"], "final_state")
        self.assertEqual(final["remotes"], ["origin"])
        self.assertNotEqual(final["head"], self.event("NEW", "ready")["head"])

    def test_F2_checks_individual_git_state_fields_after_last_suite(self):
        commands = (
            (["symbolic-ref", "HEAD", "refs/heads/same-commit"], "head_ref"),
            (["update-ref", "refs/tags/lane-side-effect", "HEAD"], "refs"),
            (["config", "prooflane.sideeffect", "changed"], "local_config_sha256"),
        )
        for args, field in commands:
            with self.subTest(field=field):
                path = f"tests/{field}.py"
                shipped.write(self.source, path,
                              f"import subprocess\nsubprocess.check_call({['git', *args]!r})\n")
        self.lanes("BASE", "REF", "CONFIG")
        shipped.git(self.root / "BASE", "update-ref", "refs/heads/same-commit", self.base)
        for (_, field), clone in zip(commands, ("BASE", "REF", "CONFIG")):
            with self.subTest(field=field):
                self.finish(self.start("BASE", f"sc tests/{field}.py\n",
                                       repo=self.root / clone), expected=2)
                self.assertIn(field, self.event("BASE", "stopped")["error"])
                (self.root / "BASE-out").rename(self.root / f"drift-{field}")

    def test_F3_nested_git_repo_survives_reset(self):
        shipped.write(self.source, "tests/leave.py", """
import subprocess
from pathlib import Path
Path("tests/leftover").mkdir()
subprocess.check_call(["git", "init", "-q", "tests/leftover"])
Path("tests/leftover/state.txt").write_text("from suite 1")
""")
        shipped.write(self.source, "tests/see.py",
                      "from pathlib import Path\nassert not Path('tests/leftover').exists()\n")
        self.lanes("BASE")
        self.run_lane("BASE", "sc tests/leave.py\nsc tests/see.py\n")
        self.assertEqual([e["status"] for e in self.ends("BASE")], ["PASS", "PASS"],
                         "suite 2 saw suite 1's nested repo: reset did not remove it")

    def test_F2_unreadable_final_config_stops_with_an_event(self):
        shipped.write(self.source, "tests/ok.py",
                      "from pathlib import Path\nPath('.git/config').write_text('[invalid')\n")
        self.lanes("BASE")
        self.run_lane("BASE", "sc tests/ok.py\n", expected=2)
        self.assertIn("cannot read final Git state", self.event("BASE", "stopped")["error"])
        self.assertEqual(self.events("BASE")[-1]["event"], "final_state")

    def test_F4_only_root_daily3_fixtures_survive_and_are_hashed(self):
        shipped.write(self.source, "tests/leave.py",
                      "from pathlib import Path\nPath('tests/daily3_out.json').write_text('{}')\n")
        shipped.write(self.source, "tests/see.py",
                      "from pathlib import Path\nassert not Path('tests/daily3_out.json').exists()\n")
        self.lanes("BASE")
        repo = self.root / "BASE"
        shipped.write(repo, "daily3-synthetic.json", "root fixture")
        shipped.write(repo, "schemas/field_mappings.json", "schema fixture")
        self.run_lane("BASE", "sc tests/leave.py\nsc tests/see.py\n", expected=0)
        self.assertEqual([e["status"] for e in self.ends("BASE")], ["PASS", "PASS"])
        first, second = [e["fixture_sha256"] for e in self.events("BASE") if e["event"] == "fixtures"]
        expected = {
            name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
            for name in ("daily3-synthetic.json", "schemas/field_mappings.json")
        }
        self.assertEqual(first, expected)
        self.assertEqual(second, expected)

    def test_F5_escaped_child_keeps_lock_and_waiter_stops_on_timeout(self):
        shipped.write(self.source, SERIAL, ESCAPE)
        self.lanes("BASE", "NEW")
        self.make_package("candidate.txt", "x\n")
        self.kill_pidfile(self.root / "daemon.pid")
        self.run_lane("BASE", f"sc {SERIAL} {self.root} wait\n", expected=0)
        policy = json.loads(self.policy.read_text())
        policy["shared_lock_wait_seconds"] = 1
        self.policy.write_text(json.dumps(policy))
        begun = time.monotonic()
        self.run_lane("NEW", f"sc {SERIAL} {self.root} 0\n", expected=2, timeout=6)
        self.assertLess(time.monotonic() - begun, 6)
        self.assertIn("shared lock wait timed out", self.event("NEW", "stopped")["error"])
        self.assertFalse(any(e["event"] == "suite_start" for e in self.events("NEW")))

    def test_F4_excluded_fixture_symlink_must_stay_inside_the_clone(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        outside = self.root / "synthetic-fixture.json"
        outside.write_text("fixture outside the lane")
        (self.root / "BASE/daily3-synthetic.json").symlink_to(outside)
        self.run_lane("BASE", "sc tests/ok.py\n", expected=2)
        self.assertIn("excluded fixture must resolve to a file in the lane",
                      self.event("BASE", "stopped")["error"])

    def test_F7_dash_named_files_are_operands_in_both_forms(self):
        script = "-cimport sys;sys.exit(0)#.py"
        pytest_file = "-k.py"
        (self.source / script).write_text("raise SystemExit(3)\n")
        (self.source / pytest_file).write_text("def test_dash_file():\n    assert True\n")
        self.lanes("BASE")
        self.run_lane("BASE", f"sc '{script}'\npy '{pytest_file}'\n", expected=1)
        self.assertEqual([e["rc"] for e in self.ends("BASE")], [3, 0])
        self.assertIn("1 passed", (self.root / "BASE-out/0002/suite.log").read_text())

    def test_F8_malformed_policies_stop_before_prepare(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        valid = json.loads(self.policy.read_text())
        variants = [
            "null", "{",
            dict(valid, unknown_key=True),
            dict(valid, real_checkouts={"host": "relative"}),
            dict(valid, suite_env=["GIT_DIR"]),
            dict(valid, suite_env=["TFM_*"]),
            dict(valid, suite_seconds={"tests/unused.py": "60"}),
            dict(valid, suite_seconds={"tests/unused.py": {"compare": 0}}),
            dict(valid, serial_suites=[42]),
            dict(valid, serial_suites="tests/*"),
            dict(valid, default_seconds=True),
            dict(valid, kill_grace_seconds=-1),
            dict(valid, shared_lock_wait_seconds=1.5),
            dict(valid, protected_remote_urls=[]),
            dict(valid, protected_remote_urls=[42]),
        ]
        for index, policy in enumerate(variants):
            with self.subTest(policy=policy):
                self.policy.write_text(policy if isinstance(policy, str) else json.dumps(policy))
                self.run_lane("BASE", "sc tests/ok.py\n", expected=2)
                self.assertEqual([e["event"] for e in self.events("BASE")], ["stopped"])
                out = self.root / "BASE-out"
                out.rename(self.root / f"bad-policy-{index}")

    def test_F9_runner_signals_stop_the_suite_group(self):
        shipped.write(self.source, "tests/beat.py", """
import os, sys, time
from pathlib import Path
root = Path(sys.argv[1])
pid = os.fork()
if pid == 0:
    (root / "child.pid").write_text(str(os.getpid()))
    while True:
        time.sleep(0.1)
(root / "beat.pid").write_text(str(os.getpid()))
while True:
    time.sleep(0.1)
""")
        self.lanes("BASE", "INT")
        for signum, clone in ((signal.SIGTERM, "BASE"), (signal.SIGINT, "INT")):
            with self.subTest(signal=signum):
                scratch = self.root / signum.name
                scratch.mkdir()
                pidfiles = [scratch / name for name in ("beat.pid", "child.pid")]
                for pidfile in pidfiles:
                    self.kill_pidfile(pidfile)
                runner = self.start("BASE", f"sc tests/beat.py {scratch}\n", repo=self.root / clone)
                self.assertTrue(self.wait_for(lambda: all(p.exists() for p in pidfiles)))
                runner.send_signal(signum)
                self.finish(runner, expected=2)
                for pidfile in pidfiles:
                    status = Path("/proc") / pidfile.read_text() / "status"
                    def stopped():
                        try:
                            return any(line.startswith("State:") and "Z (zombie)" in line
                                       for line in status.read_text().splitlines())
                        except FileNotFoundError:
                            return True
                    self.assertTrue(self.wait_for(stopped), f"{pidfile.name} still running")
                self.assertIn(signum.name, self.event("BASE", "stopped")["error"])
                self.assertEqual(self.events("BASE")[-1]["event"], "final_state")
                (self.root / "BASE-out").rename(scratch / "out")

    def test_F10_url_rewrites_are_removed_and_probe_uses_plain_env(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        repo = self.root / "NEW"
        bare = self.root / "rewrite-target.git"
        shipped.git(self.root, "init", "-q", "--bare", str(bare))
        for suffix in ("insteadOf", "pushInsteadOf"):
            shipped.git(repo, "config", "--add", f"url.{bare}.{suffix}", "origin")
            shipped.git(repo, "config", "--add", f"url.{bare}.{suffix}", "unused")
        self.make_package("candidate.txt", "candidate\n")
        probe_env = self.root / "probe-env.json"
        shim = self.root / "bin/git"
        shipped.write(self.root, "bin/git", f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
if sys.argv[3] == "push":
    target = Path(sys.argv[-2])
    Path({str(probe_env)!r}).write_text(json.dumps(dict(
        argv=sys.argv[4:], allow=os.environ.get("GIT_ALLOW_PROTOCOL"),
        prompt=os.environ.get("GIT_TERMINAL_PROMPT"),
        blocked=target.is_absolute() and target.parent.is_file() and not target.exists())))
    if not target.is_absolute() or not target.parent.is_file():
        sys.exit("synthetic push guard: unexpected target")
os.execv({shutil.which("git")!r}, ["git", *sys.argv[1:]])
""")
        shim.chmod(0o700)
        env = dict(os.environ, GIT_ALLOW_PROTOCOL="", PATH=f"{shim.parent}:{os.environ['PATH']}")
        self.run_lane("NEW", "sc tests/ok.py\n", env=env, expected=0)
        observed = json.loads(probe_env.read_text())
        self.assertIsNone(observed["allow"])
        self.assertEqual(observed["prompt"], "0")
        self.assertTrue(observed["blocked"])
        self.assertIn("--dry-run", observed["argv"])
        self.assertIn("--no-verify", observed["argv"])
        self.assertTrue(Path(observed["argv"][-2]).is_relative_to(self.root / "NEW-out"))
        probe = self.event("NEW", "push_probe")
        self.assertNotEqual(probe["rc"], 0)
        self.assertIn("does not appear to be a git repository", probe["output"])
        self.assertNotIn(f"url.{bare}", shipped.git(repo, "config", "--local", "--list"))
        self.assertEqual(shipped.git(bare, "for-each-ref"), "")

    def test_F10_included_url_rewrite_stops_before_probe(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        self.make_package("candidate.txt", "candidate\n")
        included = self.root / "included.conf"
        before = f'[url "{self.source}"]\n    insteadOf = origin\n'
        included.write_text(before)
        shipped.git(self.root / "NEW", "config", "--local", "include.path", str(included))
        self.run_lane("NEW", "sc tests/ok.py\n", expected=2)
        self.assertIn("URL rewrite in included config", self.event("NEW", "stopped")["error"])
        self.assertFalse(any(e["event"] == "push_probe" for e in self.events("NEW")))
        self.assertEqual(included.read_text(), before)

    def test_F12_events_hash_inputs_and_end_with_git_and_tracked_state(self):
        shipped.write(self.source, "tests/ok.py",
                      "from pathlib import Path\nPath('tracked.txt').write_text('changed')\n")
        shipped.write(self.source, "tracked.txt", "original")
        self.lanes("BASE")
        self.run_lane("BASE", "sc tests/ok.py\n", expected=0)
        inputs = self.event("BASE", "inputs")
        self.assertEqual(inputs["runner_sha256"], hashlib.sha256(self.tool.read_bytes()).hexdigest())
        self.assertEqual(inputs["interpreter_path"], sys.executable)
        self.assertEqual(inputs["interpreter_version"], sys.version)
        self.assertEqual(inputs["interpreter_sha256"],
                         hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest())
        self.assertEqual(inputs["interpreter_path_sha256"],
                         hashlib.sha256(os.fsencode(sys.executable)).hexdigest())
        self.assertEqual(inputs["interpreter_version_sha256"],
                         hashlib.sha256(sys.version.encode()).hexdigest())
        start = self.event("BASE", "suite_start")
        suite = self.root / "BASE/tests/ok.py"
        self.assertEqual(start["suite_sha256"], hashlib.sha256(suite.read_bytes()).hexdigest())
        final = self.events("BASE")[-1]
        self.assertEqual(final["event"], "final_state")
        self.assertEqual(final["head"], self.base)
        self.assertEqual(final["remotes"], ["origin"])
        self.assertEqual(final["tracked_status"], " M tracked.txt")

    def test_G13_pytest_import_failure_stops_before_prepare(self):
        shipped.write(self.source, "tests/test_ok.py", "def test_ok(): pass\n")
        self.lanes("NEW")
        self.make_package("candidate.txt", "candidate\n")
        repo = self.root / "NEW"
        before = self.snapshot_tree(repo)
        wrapper = self.root / "no-pytest" / "python"
        shipped.write(self.root, "no-pytest/python", f"""#!{sys.executable}
import os, sys
os.execv({sys.executable!r}, [{sys.executable!r}, "-S", *sys.argv[1:]])
""")
        wrapper.chmod(0o700)
        shipped.write(self.root, "no-pytest/sitecustomize.py",
                      f"import sys\nsys.executable = {str(wrapper)!r}\n")
        env = dict(os.environ, PYTHONPATH=str(wrapper.parent))
        self.run_lane("NEW", "py tests/test_ok.py\n", env=env, expected=2)
        self.assertIn("pytest preflight failed", self.event("NEW", "stopped")["error"])
        self.assertEqual(self.snapshot_tree(repo), before)


class Limits(Harness):
    def test_F6_log_hash_precedes_escaped_child_write(self):
        shipped.write(self.source, "tests/esc.py", ESCAPE)
        self.lanes("BASE")
        self.kill_pidfile(self.root / "daemon.pid")
        self.run_lane("BASE", f"sc tests/esc.py {self.root} wait\n", expected=0)
        end = self.ends("BASE")[0]
        log = Path(end["log"])
        self.assertEqual(end["log_sha256"], hashlib.sha256(log.read_bytes()).hexdigest())
        (self.root / "daemon.release").touch()
        self.assertTrue(self.wait_for((self.root / "daemon.done").exists, 5))
        self.assertNotEqual(end["log_sha256"], hashlib.sha256(log.read_bytes()).hexdigest())

    def test_F11_unlinking_lock_allows_a_second_inode(self):
        shipped.write(self.source, SERIAL, """
from pathlib import Path
import sys, time
root, side = Path(sys.argv[1]), sys.argv[2]
(root / ("entered-" + side)).touch()
deadline = time.monotonic() + 10
while not (root / "release").exists() and time.monotonic() < deadline:
    time.sleep(0.02)
""")
        self.lanes("BASE", "NEW")
        self.make_package("candidate.txt", "x\n")
        base = self.start("BASE", f"sc {SERIAL} {self.root} BASE\n")
        self.assertTrue(self.wait_for((self.root / "entered-BASE").exists))
        (self.root / "shared.lock").unlink()  # e.g. a /tmp cleaner
        new = self.start("NEW", f"sc {SERIAL} {self.root} NEW\n")
        overlap = self.wait_for((self.root / "entered-NEW").exists, 2)
        (self.root / "release").touch()
        base.communicate(timeout=15)
        new.communicate(timeout=15)
        self.assertEqual((base.returncode, new.returncode), (0, 0))
        self.assertTrue(overlap, "replacing the lock inode is a documented limit")



if __name__ == "__main__":
    unittest.main()
