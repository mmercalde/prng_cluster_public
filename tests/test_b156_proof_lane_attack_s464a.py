"""B156 attack tests, round 1 (s464a, Claude attack of the Codex-built proof-lane runner).

Run: python3 -B tests/test_b156_proof_lane_attack_s464a.py -v
Scratch: $B156_S464A_SCRATCH, default /tmp/b156f_scratch/s464a.

Breaks: each test asserts the behaviour the owner's G1/F rulings call for. A failing test
here is the finding. Holds: pins behaviour that held under attack.

Every repository is synthetic. No test pushes: the lanes whose remote config points at a
protected URL are BASE lanes (no probe, no network) or NEW lanes whose protected URL is a
nonexistent local path named in a synthetic policy.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_b156_proof_lane as shipped  # noqa: E402
import test_b156_proof_lane_attack_s455a as attack  # noqa: E402

shipped.SCRATCH = Path(os.environ.get("B156_S464A_SCRATCH", shipped.SCRATCH_ROOT / "s464a"))

ORIGIN = "https://github.com/mmercalde/prng_cluster_project.git"
PUBLIC = "https://github.com/mmercalde/prng_cluster_public.git"
FAKE_PROTECTED = "/nonexistent/s464a/protected.git"


class S464a(attack.Harness):
    def protect_local_path(self):
        """Add a nonexistent local path to the synthetic policy's protected URLs."""
        policy = json.loads(self.policy.read_text())
        policy["protected_remote_urls"].append(FAKE_PROTECTED)
        self.policy.write_text(json.dumps(policy))

    def branch(self, repo):
        """Fixture clones start detached; real lane clones sit on main."""
        shipped.git(repo, "checkout", "-q", "-B", "main")
        return shipped.git(repo, "symbolic-ref", "--short", "HEAD")

    def run_repo(self, lane, repo, suites, keep_as):
        """Run lane BASE or NEW against any synthetic repo, then keep its output aside."""
        process = self.start(lane, suites, repo=repo)
        output, _ = process.communicate(timeout=30)
        events = self.events(lane)
        out = self.root / f"{lane}-out"
        if out.exists():
            out.rename(self.root / keep_as)
        return process.returncode, (output, events)


class Breaks(S464a):
    # --- item 1: remote URLs that the disposability check never reads -------------------

    def test_S1_legacy_remote_files_naming_protected_urls_are_refused(self):
        """.git/branches/<name> and .git/remotes/<name> define remotes that `git remote`
        does not list but `git remote get-url`, fetch and push resolve."""
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        repo = self.root / "BASE"
        shipped.git(repo, "remote", "remove", "origin")
        (repo / ".git" / "branches").mkdir()
        (repo / ".git" / "branches" / "origin").write_text(ORIGIN + "\n")
        (repo / ".git" / "remotes").mkdir()
        (repo / ".git" / "remotes" / "pub").write_text(f"URL: {PUBLIC}\n")
        self.assertEqual(shipped.git(repo, "remote", "get-url", "origin"), ORIGIN)
        self.assertEqual(shipped.git(repo, "remote"), "")
        shipped.write(repo, "data/synthetic.bin", "keep")
        before = self.snapshot_tree(repo)
        rc, output = self.run_lane("BASE", "sc tests/ok.py\n")
        self.assertEqual(rc, 2, f"clone whose origin resolves to {ORIGIN} was accepted: {output}")
        self.assertEqual(self.snapshot_tree(repo), before)

    def test_S1_new_lane_keeps_a_legacy_origin_and_probes_it(self):
        """NEW removes only listed remotes. The probe's `origin` resolves to the protected
        URL, the probe fails only because that path does not exist, and origin survives."""
        self.protect_local_path()
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        repo = self.root / "NEW"
        (repo / ".git" / "branches").mkdir()
        (repo / ".git" / "branches" / "origin").write_text(FAKE_PROTECTED + "\n")
        self.make_package("candidate.txt", "candidate\n")
        rc, output = self.run_lane("NEW", "sc tests/ok.py\n")
        probes = [e for e in self.events("NEW") if e["event"] == "push_probe"]
        survivor = subprocess.run(["git", "-C", str(repo), "remote", "get-url", "origin"],
                                  capture_output=True, text=True).stdout.strip()
        self.assertEqual(rc, 2, f"NEW accepted; probe={probes}; origin now {survivor!r}")

    def test_S2_url_valued_push_default_and_branch_remote_are_refused(self):
        """remote.pushDefault and branch.<b>.remote accept a URL directly. Neither is a
        named remote, so neither is checked or removed."""
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE", "PUBLIC", "PUSH")
        for name, key, url in (("BASE", "remote.pushDefault", ORIGIN),
                               ("PUBLIC", "branch.{}.remote", PUBLIC),
                               ("PUSH", "branch.{}.pushRemote", PUBLIC)):
            repo = self.root / name
            shipped.git(repo, "remote", "remove", "origin")
            if "{}" in key:
                key = key.format(self.branch(repo))
            shipped.git(repo, "config", key, url)
            with self.subTest(key=key):
                rc, output = self.run_repo("BASE", repo, "sc tests/ok.py\n", f"out-{name}")
                self.assertEqual(rc, 2, f"{key}={url} was accepted: {output}")

    def test_S2_new_lane_keeps_url_valued_push_default(self):
        self.protect_local_path()
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        repo = self.root / "NEW"
        shipped.git(repo, "config", "remote.pushDefault", FAKE_PROTECTED)
        shipped.git(repo, "config", f"branch.{self.branch(repo)}.pushRemote", FAKE_PROTECTED)
        self.make_package("candidate.txt", "candidate\n")
        rc, _ = self.run_lane("NEW", "sc tests/ok.py\n")
        kept = shipped.git(repo, "config", "--get", "remote.pushDefault")
        self.assertEqual(rc, 2, f"NEW accepted with remote.pushDefault={kept} still set")

    def test_S6_real_checkout_refusal_depends_on_HOME(self):
        """The real-checkout check compares against $HOME/distributed_prng_analysis. A marked
        checkout is prepared when the runner's HOME differs (another user, sudo, a sandbox)."""
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        home = self.root / "home"
        home.mkdir()
        repo = home / "distributed_prng_analysis"
        (self.root / "BASE").rename(repo)
        shipped.write(repo, "data/synthetic.bin", "keep")
        shipped.write(repo, "logs/OWNER_RULING_x.txt", "keep")
        before = self.snapshot_tree(repo)
        self.protect_checkout(repo)
        (self.root / "elsewhere").mkdir()
        env = dict(os.environ, HOME=str(self.root / "elsewhere"))
        process = self.start("BASE", "sc tests/ok.py\n", env=env, repo=repo)
        process.communicate(timeout=30)
        self.assertTrue(self.events("BASE"), "runner stopped before writing events")
        lost = sorted(str(p) for p in set(before) - set(self.snapshot_tree(repo)))
        self.assertEqual(process.returncode, 2,
                         f"real checkout prepared under another HOME; removed {lost}")

    def test_S6_clone_whose_remote_is_the_real_checkout_is_refused(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE", "REAL")
        home = self.root / "home"
        home.mkdir()
        real = home / "distributed_prng_analysis"
        (self.root / "REAL").rename(real)
        (real / ".git" / "proof-lane-disposable").unlink()
        self.protect_checkout(real)
        shipped.git(self.root / "BASE", "remote", "set-url", "origin", f"file://{real}/")
        env = dict(os.environ, HOME=str(home))
        rc, output = self.run_lane("BASE", "sc tests/ok.py\n", env=env)
        self.assertEqual(rc, 2, f"clone with origin = the real checkout was accepted: {output}")

    # --- item 2: the NEW commit carries something other than the package ---------------

    def test_S5_local_apply_config_cannot_change_the_committed_package(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        repo = self.root / "NEW"
        shipped.git(repo, "config", "apply.whitespace", "fix")
        body = "x = 1   \n"
        self.make_package("ws.py", body)
        rc, output = self.run_lane("NEW", "sc tests/ok.py\n")
        self.assertEqual(rc, 2, output)
        stopped = self.event("NEW", "stopped")
        self.assertRegex(stopped["expected_tree"], r"^[0-9a-f]{40}$")
        self.assertNotEqual(stopped["expected_tree"], stopped["committed_tree"])
        self.assertEqual(shipped.git(repo, "rev-parse", "HEAD"), self.base)

    # --- item 4: state that survives the reset into the next suite ----------------------

    def test_S3_skip_worktree_edit_survives_reset_into_next_suite(self):
        shipped.write(self.source, "tests/victim.py", "raise SystemExit(3)\n")
        shipped.write(self.source, "tests/flag.py", """
import shlex
import shutil
import signal
import subprocess
open("tests/victim.py", "w").write("pass\\n")
subprocess.check_call(["git", "update-index", "--skip-worktree", "tests/victim.py"])
""")
        self.lanes("BASE")
        rc, output = self.run_lane("BASE", "sc tests/flag.py\nsc tests/victim.py\n")
        victim = [e for e in self.ends("BASE") if e["suite"] == "tests/victim.py"]
        stopped = [e for e in self.events("BASE") if e["event"] == "stopped"]
        self.assertEqual(rc, 1, output)
        self.assertFalse(stopped)
        self.assertEqual([event["rc"] for event in victim], [3])

    def test_S4_root_daily3_fixture_written_by_a_suite_reaches_the_next_suite(self):
        shipped.write(self.source, "tests/writer.py", """
from pathlib import Path
Path("daily3_fixture.json").write_text("[\\"changed\\"]")
Path("daily3_planted.json").write_text("[]")
Path("daily3_removed.json").unlink()
""")
        shipped.write(self.source, "tests/reader.py", """
from pathlib import Path
import sys
sys.exit(3 if Path("daily3_planted.json").exists()
         or Path("daily3_fixture.json").read_text() != "[]" else 0)
""")
        self.lanes("BASE")
        shipped.write(self.root / "BASE", "daily3_fixture.json", "[]")
        shipped.write(self.root / "BASE", "daily3_removed.json", "[]")
        self.run_lane("BASE", "sc tests/writer.py\nsc tests/reader.py\n", expected=2)
        stopped = self.event("BASE", "stopped")
        self.assertEqual(stopped["suite"], "tests/writer.py")
        self.assertEqual(stopped["fixtures_changed"],
                         ["daily3_fixture.json", "daily3_planted.json", "daily3_removed.json"])
        self.assertEqual([e["suite"] for e in self.ends("BASE")], ["tests/writer.py"])


class Holds(S464a):
    def test_H1_read_only_directory_outside_data_stops_the_lane(self):
        shipped.write(self.source, "tests/ro.py", """
import os
os.makedirs("junk/sub")
open("junk/sub/f", "w").write("x")
os.chmod("junk/sub", 0o555)
""")
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        try:
            rc, _ = self.run_lane("BASE", "sc tests/ro.py\nsc tests/ok.py\n")
            self.assertEqual(rc, 2)
            self.assertIn("clean", self.event("BASE", "stopped")["error"])
        finally:
            junk = self.root / "BASE" / "junk" / "sub"
            if junk.exists():
                junk.chmod(0o755)

    def test_H2_assume_unchanged_edit_is_restored_by_reset(self):
        shipped.write(self.source, "tests/victim.py", "raise SystemExit(3)\n")
        shipped.write(self.source, "tests/flag.py", """
import shlex
import shutil
import signal
import subprocess
open("tests/victim.py", "w").write("pass\\n")
subprocess.check_call(["git", "update-index", "--assume-unchanged", "tests/victim.py"])
""")
        self.lanes("BASE")
        self.run_lane("BASE", "sc tests/flag.py\nsc tests/victim.py\n")
        victim = [e for e in self.ends("BASE") if e["suite"] == "tests/victim.py"]
        self.assertEqual(victim[0]["status"], "FAILED_OR_INCOMPLETE")

    def test_H3_symlinked_marker_and_directory_marker_are_refused(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE", "DIR")
        target = self.root / "marker-target"
        target.touch()
        marker = self.root / "BASE" / ".git" / "proof-lane-disposable"
        marker.unlink()
        marker.symlink_to(target)
        dir_marker = self.root / "DIR" / ".git" / "proof-lane-disposable"
        dir_marker.unlink()
        dir_marker.mkdir()
        for name in ("BASE", "DIR"):
            with self.subTest(repo=name):
                rc, (_, events) = self.run_repo("BASE", self.root / name, "sc tests/ok.py\n",
                                                f"out-{name}")
                self.assertEqual(rc, 2)
                stopped = [e for e in events if e["event"] == "stopped"]
                self.assertIn("marker missing", stopped[0]["error"])

    def test_H4_protected_url_spellings_normalise_to_the_policy_entry(self):
        import importlib.util
        runner = Path(os.environ.get("B156_RUNNER", shipped.ROOT / "scripts/proof_lane.py"))
        spec = importlib.util.spec_from_file_location("proof_lane_s464a", runner)
        proof_lane = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(proof_lane)
        protected = {proof_lane.normalize_remote(ORIGIN)}
        for spelling in ("https://user:token@github.com/mmercalde/prng_cluster_project.git",
                         "HTTPS://GITHUB.COM:443/MMERCALDE/PRNG_CLUSTER_PROJECT",
                         "https://github.com./mmercalde/prng_cluster_project.git/",
                         "https://github.com/mmercalde/%70rng_cluster_project.git",
                         "ssh://git@ssh.github.com:443/mmercalde/prng_cluster_project.git",
                         "git@github.com:/mmercalde/prng_cluster_project.git",
                         "github.com:mmercalde/prng_cluster_project",
                         "https://github.com/mmercalde/prng_cluster_project.git?x=1#y"):
            with self.subTest(spelling=spelling):
                self.assertIn(proof_lane.normalize_remote(spelling), protected)

    def test_H5_push_insteadof_rewrite_to_protected_url_is_refused(self):
        """Kills effective_fetch_only: only `get-url --push` shows a pushInsteadOf rewrite."""
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        repo = self.root / "BASE"
        shipped.git(repo, "remote", "set-url", "origin", "synthetic:prng_cluster_public.git")
        shipped.git(repo, "config", "url.https://github.com/mmercalde/.pushInsteadOf", "synthetic:")
        rc, _ = self.run_lane("BASE", "sc tests/ok.py\n")
        self.assertEqual(rc, 2)
        self.assertIn("resolves to a protected", self.event("BASE", "stopped")["error"])

    def test_H6_operator_global_git_config_does_not_reach_the_runner(self):
        """Kills no_global_null: a global insteadOf in $HOME/.gitconfig is not read."""
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        home = self.root / "operator-home"
        home.mkdir()
        (home / ".gitconfig").write_text(f'[url "{ORIGIN}"]\n\tinsteadOf = {self.source}\n')
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env["HOME"] = str(home)
        process = self.start("BASE", "sc tests/ok.py\n", env=env)
        output, _ = process.communicate(timeout=30)
        self.assertEqual(process.returncode, 0, (output, self.events("BASE")))

    def test_H7_dangling_fixture_symlink_stops_the_lane(self):
        """Kills fixture_no_dangling."""
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        (self.root / "BASE/daily3-dangling.json").symlink_to(self.root / "missing.json")
        rc, _ = self.run_lane("BASE", "sc tests/ok.py\n")
        self.assertEqual(rc, 2)
        self.assertIn("excluded fixture", self.event("BASE", "stopped")["error"])


class BreaksEnv(S464a):
    def test_S7_inherited_PYTEST_ADDOPTS_turns_a_failing_suite_into_PASS(self):
        """command_env() strips only GIT_*. PYTEST_ADDOPTS=--co collects without running."""
        shipped.write(self.source, "tests/test_fails.py", "def test_fails():\n    assert False\n")
        self.lanes("BASE")
        env = dict(os.environ, PYTEST_ADDOPTS="--collect-only")
        rc, output = self.run_lane("BASE", "py tests/test_fails.py\n", env=env)
        ends = self.ends("BASE")
        self.assertEqual(rc, 1, output)
        self.assertEqual([e["status"] for e in ends], ["FAILED_OR_INCOMPLETE"])
        print(f"pytest environment proof: inherited collect-only, lane rc={rc}, "
              f"suite rc={ends[0]['rc']}, status={ends[0]['status']}")


class RoundTwo(S464a):
    def runner_module(self):
        spec = importlib.util.spec_from_file_location("proof_lane_round_two", self.tool)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_each_legacy_source_is_checked_independently(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BRANCH", "REMOTE")
        for name, file, contents in (
                ("BRANCH", "branches/arbitrary", ORIGIN + "#main\n"),
                ("REMOTE", "remotes/arbitrary", f"URL: {PUBLIC}\nPull: refs/heads/main\n")):
            repo = self.root / name
            shipped.write(repo, f".git/{file}", contents)
            before = self.snapshot_tree(repo)
            with self.subTest(source=file):
                rc, (_, events) = self.run_repo("BASE", repo, "sc tests/ok.py\n", f"out-{name}")
                self.assertEqual(rc, 2, events)
                self.assertIn(file, events[0]["error"])
                self.assertEqual(self.snapshot_tree(repo), before)

    def test_new_removes_unprotected_routes(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        repo = self.root / "NEW"
        for file, contents in (
                ("branches/arbitrary", f"{self.source}#main\n"),
                ("remotes/another", f"URL: {self.source}\n")):
            shipped.write(repo, f".git/{file}", contents)
        for key in ("remote.pushDefault", "branch.other.remote", "branch.other.pushRemote"):
            shipped.git(repo, "config", key, str(self.source))
        self.make_package("candidate.txt", "candidate\n")
        self.run_lane("NEW", "sc tests/ok.py\n", expected=0)
        self.assertFalse(list((repo / ".git" / "branches").iterdir()))
        self.assertFalse(list((repo / ".git" / "remotes").iterdir()))
        config = shipped.git(repo, "config", "--local", "--list").lower()
        for key in ("remote.pushdefault", "branch.other.remote", "branch.other.pushremote"):
            self.assertNotIn(key, config)
        self.assertEqual(shipped.git(repo, "remote"), "")

    def test_standalone_worktree_config_is_checked_and_cleared(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE", "NEW")
        for name in ("BASE", "NEW"):
            repo = self.root / name
            shipped.git(repo, "config", "extensions.worktreeConfig", "true")
            shipped.git(repo, "config", "--worktree", "remote.extra.url",
                        PUBLIC if name == "BASE" else str(self.source))
            shipped.git(repo, "config", "--worktree", "remote.extra.fetch",
                        "+refs/heads/*:refs/remotes/extra/*")
        self.assert_disposable_refusal("BASE", self.root / "BASE", "remote.extra.url")
        self.make_package("candidate.txt", "candidate\n")
        self.run_lane("NEW", "sc tests/ok.py\n", expected=0)
        self.assertEqual(shipped.git(self.root / "NEW", "remote"), "")

    def test_masked_included_remote_is_refused(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        repo = self.root / "BASE"
        include = self.root / "routes.conf"
        include.write_text(f'[remote "masked"]\n    url = {PUBLIC}\n')
        shipped.git(repo, "config", "include.path", str(include))
        shipped.git(repo, "config", f"url.{self.source}/.insteadOf", "https://github.com/mmercalde/")
        self.assertEqual(shipped.git(repo, "remote", "get-url", "masked"),
                         f"{self.source}/prng_cluster_public.git")
        self.assert_disposable_refusal("BASE", repo, "remote.masked.url")

    def test_config_hashes_track_raw_and_included_changes_independently(self):
        shipped.write(self.source, "tests/edit.py", """
from pathlib import Path
import sys
with Path(sys.argv[1]).open("a") as config:
    config.write(sys.argv[2].replace(chr(92) + "n", chr(10)))
""")
        self.lanes("RAW", "INCLUDED")
        for name, field, edit in (
                ("RAW", "local_config_sha256", " # comment only"),
                ("INCLUDED", "effective_local_config_sha256", "[prooflane]\n\tvalue = second")):
            repo = self.root / name
            include = self.root / f"{name}.conf"
            include.write_text("")
            shipped.git(repo, "config", "include.path", str(include))
            with self.subTest(state=field):
                target = repo / ".git" / "config" if name == "RAW" else include
                if name == "INCLUDED":
                    include.write_text("[prooflane]\n\tvalue = first\n")
                argument = shlex.quote(edit.replace("\n", r"\n"))
                suites = f"sc tests/edit.py {shlex.quote(str(target))} {argument}\n"
                rc, (_, events) = self.run_repo("BASE", repo, suites, f"out-{name}")
                self.assertEqual(rc, 2, events)
                stopped = next(event for event in events if event["event"] == "stopped")
                self.assertTrue(stopped["error"].endswith(f": {field}"), stopped)

    def test_final_state_sees_legacy_route_added_by_a_suite(self):
        shipped.write(self.source, "tests/edit.py", """
from pathlib import Path
routes = Path(".git/remotes")
routes.mkdir(exist_ok=True)
(routes / "synthetic").write_text("URL: ../source" + chr(10))
""")
        self.lanes("BASE")
        self.run_lane("BASE", "sc tests/edit.py\n", expected=2)
        self.assertIn("legacy_remotes_sha256", self.event("BASE", "stopped")["error"])
        self.assertIn(".git/remotes/synthetic",
                      self.event("BASE", "final_state")["legacy_remotes_sha256"])

    def test_stat_identity_refuses_distinct_checkout_alias(self):
        self.lanes("BASE", "REAL")
        repo, real = self.root / "BASE", self.root / "REAL"
        self.protect_checkout(real)
        runner = self.runner_module()
        policy = runner.read_policy(self.policy.read_bytes())
        real_stat = real.stat()
        self.assertNotEqual(repo.stat().st_ino, real_stat.st_ino)
        original_stat = type(repo).stat

        def bind_alias(path, *args, **kwargs):
            return real_stat if path == repo else original_stat(path, *args, **kwargs)

        with mock.patch.object(type(repo), "stat", autospec=True, side_effect=bind_alias):
            with self.assertRaisesRegex(ValueError, "real checkout"):
                runner.verify_disposable(repo, policy)

    def test_policy_path_symlink_uses_target_identity(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        repo = self.root / "BASE"
        alias = self.root / "policy-alias"
        alias.symlink_to(repo)
        self.protect_checkout(alias)
        self.assert_disposable_refusal("BASE", repo, "real checkout")

    def test_index_flags_after_the_last_suite_stop_the_lane(self):
        shipped.write(self.source, "tests/flag.py", """
import subprocess
subprocess.check_call(["git", "update-index", "--assume-unchanged", "tests/flag.py"])
""")
        self.lanes("BASE")
        self.run_lane("BASE", "sc tests/flag.py\n", expected=2)
        self.assertIn("index_sha256", self.event("BASE", "stopped")["error"])
        self.assertNotEqual(self.event("BASE", "ready")["index_sha256"],
                            self.event("BASE", "final_state")["index_sha256"])

    def test_S3_reset_clears_both_index_flags(self):
        shipped.write(self.source, "tests/skip.py", "pass\n")
        shipped.write(self.source, "tests/assume.py", "pass\n")
        self.lanes("BASE")
        runner = self.runner_module()
        repo = self.root / "BASE"
        prepared = runner.git_state(repo)
        identity = runner.lane_identity(repo)
        shipped.git(repo, "update-index", "--skip-worktree", "tests/skip.py")
        shipped.git(repo, "update-index", "--assume-unchanged", "tests/assume.py")
        paths = ("tests/assume.py", "tests/skip.py")
        self.assertEqual(shipped.git(repo, "ls-files", "-v", "--", *paths).splitlines(),
                         ["h tests/assume.py", "S tests/skip.py"])
        for path in paths:
            shipped.write(repo, path, "raise SystemExit(3)\n")
        with (self.root / "reset.log").open("wb") as log:
            runner.reset(repo, self.base, log, prepared, identity)
        self.assertEqual(shipped.git(repo, "ls-files", "-v", "--", *paths).splitlines(),
                         ["H tests/assume.py", "H tests/skip.py"])
        for path in paths:
            self.assertEqual((repo / path).read_text(), "pass\n")

    def test_suite_allowlist_keeps_thread_budget(self):
        variables = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "3",
                     "OPENBLAS_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "5"}
        body = ("import os\n"
                f"counts = [int(os.environ[key]) for key in {list(variables)!r}]\n"
                "assert sum(counts) == 14\n"
                "print(sum(counts))\n")
        shipped.write(self.source, "tests/threads.py", body)
        self.lanes("BASE")
        repo = self.root / "BASE"
        env = dict(os.environ, **variables)
        plain = subprocess.run([sys.executable, "-B", "./tests/threads.py"], cwd=repo,
                               env=env, text=True, capture_output=True, check=True)
        self.run_lane("BASE", "sc tests/threads.py\n", env=env, expected=0)
        event = self.ends("BASE")[0]
        allowed = Path(event["log"]).read_text()
        self.assertEqual(allowed, plain.stdout)
        print(f"thread-budget proof: plain rc={plain.returncode} output={plain.stdout.strip()}, "
              f"allowlist rc={event['rc']} output={allowed.strip()}")

    def test_synthetic_system_git_config_does_not_reach_runner(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        system = self.root / "system-git.conf"
        system.write_text(f'[url "{ORIGIN}"]\n    insteadOf = {self.source}\n')
        # The fixture shim supplies the alternate system config path once inside Git's env.
        shim = self.root / "bin" / "git"
        shipped.write(self.root, "bin/git", f"""#!{sys.executable}
import os, sys
os.environ["GIT_CONFIG_SYSTEM"] = {str(system)!r}
os.execv({shutil.which("git")!r}, ["git", *sys.argv[1:]])
""")
        shim.chmod(0o700)
        env = dict(os.environ, PATH=f"{shim.parent}:{os.environ['PATH']}")
        self.run_lane("BASE", "sc tests/ok.py\n", env=env, expected=0)

    def test_standalone_checks_runner_descendant_common_dir_and_worktree(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("CHILD", "COMMON", "TOP", "OTHER")
        child = self.tool.parent.parent / "nested"
        (self.root / "CHILD").rename(child)
        common = self.root / "COMMON"
        (common / ".git" / "commondir").write_text(str(self.root / "OTHER" / ".git") + "\n")
        top = self.root / "TOP"
        shipped.git(top, "config", "core.worktree", str(self.root / "OTHER"))
        for repo in (child, common, top):
            with self.subTest(repo=repo):
                rc, (_, events) = self.run_repo("BASE", repo, "sc tests/ok.py\n", f"out-{repo.name}")
                self.assertEqual(rc, 2, events)
                self.assertIn("separate, standalone", events[0]["error"])

    def test_stop_is_checked_while_waiting_for_lock(self):
        runner = self.runner_module()
        runner.request_stop(signal.SIGTERM, None)
        lock_path = self.root / "wait.lock"
        with mock.patch.object(runner.fcntl, "flock", side_effect=BlockingIOError):
            with self.assertRaisesRegex(ValueError, "received SIGTERM"):
                with runner.locked(lock_path, wait_seconds=0.01):
                    self.fail("lock unexpectedly acquired")

    def test_stop_is_checked_after_child_wait_returns(self):
        runner = self.runner_module()

        def wait(timeout):
            runner.request_stop(signal.SIGTERM, None)
            return 0

        process = mock.MagicMock()
        process.__enter__.return_value.wait.side_effect = wait
        with mock.patch.object(runner.subprocess, "Popen", return_value=process):
            with mock.patch.object(runner.os, "killpg"):
                with self.assertRaisesRegex(ValueError, "received SIGTERM"):
                    runner.execute([], self.root, {}, None, ())

    def test_stop_is_checked_after_reading_final_state(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        runner = self.runner_module()
        final = runner.final_git_state

        def interrupt(repo, prepared):
            state = final(repo, prepared)
            runner.request_stop(signal.SIGTERM, None)
            return state

        suite_list = self.root / "synthetic.list"
        suite_list.write_text("sc tests/ok.py\n")
        options = argparse.Namespace(repo=self.root / "BASE", output=self.root / "BASE-out",
                                     suites=suite_list, package=None, base=self.base,
                                     lane="BASE", policy=self.policy)
        with mock.patch.object(runner, "final_git_state", side_effect=interrupt):
            with self.assertRaisesRegex(ValueError, "received SIGTERM"):
                runner.run(options)
        self.assertIn("received SIGTERM", self.event("BASE", "stopped")["error"])

    def test_empty_pytest_version_stops_preflight(self):
        runner = self.runner_module()
        empty = subprocess.CompletedProcess([], 0, stdout="\n", stderr="")
        policy = runner.read_policy(self.policy.read_bytes())
        with mock.patch.object(runner.subprocess, "run", return_value=empty):
            with self.assertRaisesRegex(ValueError, "pytest preflight failed"):
                runner.interpreter_record([("py", "tests/ok.py", [])], self.root, policy)


if __name__ == "__main__":
    unittest.main()
