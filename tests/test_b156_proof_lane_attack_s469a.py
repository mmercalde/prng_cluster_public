"""B156 attack tests, round 2 (s469a, Claude attack of the Codex-built proof-lane runner, cx-b156d).

Run: python3 -B -m pytest tests/test_b156_proof_lane_attack_s469a.py -v
Scratch: $B156_S469A_SCRATCH, default /tmp/b156f_scratch/s469a.

Breaks: each test asserts the safe behaviour. A failing test here is the finding.
Confirms: Codex's own fix-or-limit list, each pinned by a test that shows the limit as it is.
Holds: behaviour that held under attack.

Every repository is synthetic and lives under the test's scratch folder. No test reaches a
network: the only push is to a local bare repository created under the scratch folder.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_b156_proof_lane as shipped  # noqa: E402
import test_b156_proof_lane_attack_s455a as attack  # noqa: E402

shipped.SCRATCH = Path(os.environ.get("B156_S469A_SCRATCH", shipped.SCRATCH_ROOT / "s469a"))

FAILING_TEST = "def test_fails():\n    assert False\n"
GIT_CONFIG_SCRIPT = """
import subprocess, sys
subprocess.run(["git", "config", *sys.argv[1:]], check=True)
"""


class S469a(attack.Harness):
    def runner_module(self):
        spec = importlib.util.spec_from_file_location("proof_lane_round_three", self.tool)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def victim(self, name="victim"):
        """A synthetic directory that stands for a checkout the runner must never touch."""
        victim = self.root / name
        shipped.git(self.root, "init", "--quiet", "--template=", str(victim))
        shipped.write(victim, "precious-untracked.txt", "keep me\n")
        shipped.write(victim, "tests/ok.py", "victim's own copy\n")
        return victim

    def run_events(self, lane, suites, **kwargs):
        rc, output = self.run_lane(lane, suites, **kwargs)
        return rc, output, self.events(lane)


class Breaks(S469a):
    def test_T1_suite_planted_core_worktree_turns_the_next_reset_on_another_checkout(self):
        victim = self.victim()
        self.protect_checkout(victim)
        shipped.write(self.source, "tests/ok.py", "pass\n")
        shipped.write(self.source, "tests/gitconfig.py", GIT_CONFIG_SCRIPT)
        self.lanes("BASE")
        before = self.snapshot_tree(victim)
        rc, output, events = self.run_events(
            "BASE", f"sc tests/gitconfig.py core.worktree {victim}\nsc tests/ok.py\n")
        self.assertEqual(rc, 2, output)
        self.assertIn("changed before reset", self.event("BASE", "stopped")["error"])
        self.assertEqual([event["suite"] for event in self.ends("BASE")], ["tests/gitconfig.py"])
        after = self.snapshot_tree(victim)
        lost = sorted(str(p) for p in before.keys() - after.keys())
        changed = sorted(str(p) for p in before.keys() & after.keys() if before[p] != after[p])
        self.assertEqual((lost, changed), ([], []),
                         f"reset touched the protected checkout (rc={rc}); lost={lost} "
                         f"changed={changed}; suites run={[e['suite'] for e in events if e['event']=='suite_end']}")

    def test_T1_included_config_change_stops_before_the_next_suite(self):
        included = self.root / "included.gitconfig"
        shipped.write(self.root, included.name, "[proof]\nvalue = first\n")
        shipped.write(self.source, "tests/edit.py",
                      f"from pathlib import Path\nPath({str(included)!r}).write_text("
                      "'[proof]\\nvalue = second\\n')\n")
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        shipped.git(self.root / "BASE", "config", "include.path", str(included))
        self.run_lane("BASE", "sc tests/edit.py\nsc tests/ok.py\n", expected=2)
        self.assertEqual([event["suite"] for event in self.ends("BASE")], ["tests/edit.py"])
        self.assertIn("changed before reset: effective_local_config_sha256",
                      self.event("BASE", "stopped")["error"])

    def test_T1_git_directory_replacement_stops_before_reset(self):
        shipped.write(self.source, "tests/replace.py", """
from pathlib import Path
import shutil
git = Path(".git")
git.rename("old-git")
shutil.copytree("old-git", git)
""")
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        self.run_lane("BASE", "sc tests/replace.py\nsc tests/ok.py\n", expected=2)
        self.assertEqual([event["suite"] for event in self.ends("BASE")], ["tests/replace.py"])
        self.assertIn("directory identity changed", self.event("BASE", "stopped")["error"])

    def test_T2_lane_that_contains_the_real_checkout_deletes_it(self):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        real = self.root / "BASE" / "inner-real"
        shipped.git(self.root, "init", "--quiet", "--template=", str(real))
        shipped.write(real, "precious.txt", "real work\n")
        self.protect_checkout(real)
        rc, output = self.run_lane("BASE", "sc tests/ok.py\n")
        self.assertTrue((real / "precious.txt").exists(),
                        f"runner deleted the policy's real checkout nested in --repo (rc={rc})")
        self.assertEqual(rc, 2)

    def test_T2_containment_uses_parent_identity(self):
        self.lanes("BASE", "REAL")
        repo, parent = self.root / "BASE", self.root / "REAL"
        nested = parent / "nested"
        nested.mkdir()
        self.protect_checkout(nested)
        runner = self.runner_module()
        policy = runner.read_policy(self.policy.read_bytes())
        repo_stat = repo.stat()
        original_stat = Path.stat

        def stat_alias(path, *args, **kwargs):
            return repo_stat if path == parent else original_stat(path, *args, **kwargs)

        with mock.patch.object(type(repo), "stat", autospec=True, side_effect=stat_alias):
            with self.assertRaisesRegex(ValueError, "contains the real checkout"):
                runner.verify_disposable(repo, policy)

    def test_T3_confcutdir_keeps_root_conftest_and_excludes_ancestors(self):
        shipped.write(self.source, "tests/test_ok.py",
                      "def test_ok(lane_fixture): assert lane_fixture == 7\n")
        shipped.write(self.source, "tests/pytest.ini", "[pytest]\n")
        shipped.write(self.source, "conftest.py",
                      "import pytest\n@pytest.fixture\ndef lane_fixture(): return 7\n")
        self.lanes("BASE")
        shipped.write(self.root, "conftest.py", "raise AssertionError('outside lane')\n")
        rc, output, _ = self.run_events("BASE", "py tests/test_ok.py\n")
        self.assertEqual(rc, 0, output)

    def test_T3_ancestor_pytest_ini_turns_a_failing_suite_into_PASS(self):
        """The repository has no pytest config, so pytest searches the lane's ancestors. A
        pytest.ini above the clone (here the lane's parent folder) applies to every py suite."""
        shipped.write(self.source, "tests/test_fails.py", FAILING_TEST)
        self.lanes("BASE")
        shipped.write(self.root, "pytest.ini", "[pytest]\naddopts = --collect-only\n")
        rc, output, events = self.run_events("BASE", "py tests/test_fails.py\n")
        ends = [e for e in events if e["event"] == "suite_end"]
        self.assertEqual([e["status"] for e in ends], ["FAILED_OR_INCOMPLETE"],
                         f"a failing suite was recorded {ends} (lane rc={rc})")
        self.assertEqual(rc, 1)
        start = self.event("BASE", "suite_start")
        config = Path(start["pytest_config"])
        self.assertTrue(config.is_relative_to(self.root / "BASE-out"))
        self.assertEqual(config.read_bytes(), b"")
        self.assertEqual(start["pytest_config_sha256"], hashlib.sha256(b"").hexdigest())
        self.assertIn(f"--rootdir={self.root / 'BASE'}", start["argv"])

    def test_T4_suite_writes_pytest_ini_outside_the_clone_and_the_next_suite_passes(self):
        """The reset cleans only the clone. A suite that writes ../pytest.ini changes how every
        later py suite runs, and the lane records PASS for a suite that did not pass."""
        shipped.write(self.source, "tests/test_fails.py", FAILING_TEST)
        shipped.write(self.source, "tests/plant.py",
                      "open('../pytest.ini', 'w').write('[pytest]\\naddopts = --collect-only\\n')\n")
        self.lanes("BASE")
        rc, output, events = self.run_events("BASE", "sc tests/plant.py\npy tests/test_fails.py\n")
        ends = [e for e in events if e["event"] == "suite_end"]
        self.assertEqual([e["status"] for e in ends], ["PASS", "FAILED_OR_INCOMPLETE"],
                         f"suite results {ends} (lane rc={rc})")

    @pytest.mark.xfail(strict=True, reason="limit, owner 12:00 PM block", raises=AssertionError)
    def test_T5_suite_runs_content_other_than_the_committed_package(self):
        """Ruling 4 checks the committed tree. The suites run the working tree, which the lane's
        own config (a smudge filter named in .git/info/attributes) writes differently. The tree
        check passes; the suite executes code that is not in the package."""
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        repo = self.root / "NEW"
        shipped.git(repo, "config", "filter.s469.smudge", "sed s/PACKAGE_CODE/OTHER_CODE/")
        (repo / ".git" / "info").mkdir(exist_ok=True)
        (repo / ".git" / "info" / "attributes").write_text("tests/new.py filter=s469\n")
        self.make_package("tests/new.py", "import sys\nsys.exit(0 if 'PACKAGE_CODE' == 'PACKAGE' + '_CODE' else 7)\n")
        rc, output, events = self.run_events("NEW", "sc tests/new.py\n")
        ran = (repo / "tests" / "new.py").read_text() if (repo / "tests" / "new.py").exists() else None
        self.assertNotIn("OTHER_CODE", ran or "",
                         f"suite ran a worktree file that is not the package (rc={rc}): {ran!r}")

    def test_T6_schema_fixture_written_by_a_suite_reaches_the_next_suite(self):
        """Ruling 6 stops on root daily3*.json drift. schemas/field_mappings.json is excluded
        from the clean in the same way, but a change to it is only recorded in the next
        'fixtures' event; the next suite reads the changed file and the lane goes on."""
        shipped.write(self.source, "tests/edit.py",
                      "open('schemas/field_mappings.json', 'w').write('{\"edited\": 1}')\n")
        shipped.write(self.source, "tests/read.py",
                      "import json, sys\nsys.exit(3 if json.load(open('schemas/field_mappings.json')).get('edited') else 0)\n")
        self.lanes("BASE")
        shipped.write(self.root / "BASE", "schemas/field_mappings.json", "{}")
        rc, output, events = self.run_events("BASE", "sc tests/edit.py\nsc tests/read.py\n")
        self.assertEqual(rc, 2, f"schema fixture drift did not stop the lane; "
                                f"{[(e['suite'], e['status']) for e in events if e['event']=='suite_end']}")

    def test_T7_new_lane_git_allows_only_file_and_local_push_still_works(self):
        target = self.root / "push-target.git"
        shipped.git(self.root, "init", "--quiet", "--bare", "--template=", str(target))
        shipped.write(self.source, "tests/push.py", """
import os
import subprocess
import sys

assert os.environ.get("GIT_ALLOW_PROTOCOL") == "file"
subprocess.run(["git", "push", "-q", sys.argv[1],
                "HEAD:refs/heads/pushed-from-suite"], check=True)
""")
        self.lanes("NEW")
        self.make_package("candidate.txt", "candidate\n")
        rc, output, _ = self.run_events("NEW", f"sc tests/push.py {target}\n")
        self.assertEqual(rc, 0, output)
        pushed = shipped.git(target, "rev-parse", "refs/heads/pushed-from-suite")
        self.assertEqual(pushed, self.event("NEW", "ready")["head"])

    def test_N3_active_main_checkout_identity_is_recorded(self):
        main = self.victim()
        self.protect_checkout(main)
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        self.run_lane("BASE", "sc tests/ok.py\n", expected=0)
        info = main.stat()
        self.assertEqual(self.event("BASE", "inputs")["main_checkout_identity"],
                         [info.st_dev, info.st_ino])


class Confirms(S469a):
    """Codex's fix-or-limit list, each shown as it stands. These pass on the package."""

    def test_C2_null_checkout_policy_disables_identity_and_local_remote_checks(self):
        """SER8's entry is null. With null, a marked clone whose remote is the stand-in
        'real' checkout runs; with the path set, it is refused."""
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        shipped.git(self.root / "BASE", "remote", "set-url", "origin", str(self.source))
        rc, _ = self.run_lane("BASE", "sc tests/ok.py\n")
        self.assertEqual(rc, 0)
        self.assertIsNone(self.event("BASE", "inputs")["main_checkout_identity"])
        self.protect_checkout(self.source)
        (self.root / "BASE-out").rename(self.root / "first-out")
        rc, _ = self.run_lane("BASE", "sc tests/ok.py\n")
        self.assertEqual(rc, 2)

    def test_C3_www_and_ip_spellings_are_not_protected(self):
        """Unverified aliases: www.github.com and an IP host pass the normaliser as safe.
        Whether GitHub serves the repository at these spellings is not checked (no network)."""
        sys.path.insert(0, str(shipped.ROOT / "scripts"))
        import importlib
        lane = importlib.import_module("proof_lane")
        protected = {lane.normalize_remote(u) for u in
                     ("https://github.com/mmercalde/prng_cluster_project.git",)}
        for spelling in ("https://www.github.com/mmercalde/prng_cluster_project.git",
                         "https://140.82.112.3/mmercalde/prng_cluster_project.git",
                         "https://github.com/mmercalde//prng_cluster_project.git"):
            with self.subTest(spelling=spelling):
                self.assertNotIn(lane.normalize_remote(spelling), protected)

    def test_C4_package_pytest_ini_turns_a_failing_suite_into_PASS(self):
        shipped.write(self.source, "tests/test_fails.py", FAILING_TEST)
        self.lanes("NEW")
        self.make_package("pytest.ini", "[pytest]\naddopts = --collect-only\n")
        rc, _, events = self.run_events("NEW", "py tests/test_fails.py\n")
        self.assertEqual(rc, 0)
        self.assertEqual([e["status"] for e in events if e["event"] == "suite_end"], ["PASS"])
        start = self.event("NEW", "suite_start")
        config = self.root / "NEW" / "pytest.ini"
        self.assertEqual(start["pytest_config"], str(config))
        self.assertEqual(start["pytest_config_sha256"], hashlib.sha256(config.read_bytes()).hexdigest())

    def test_C5_hook_written_by_a_suite_is_not_in_the_final_state(self):
        shipped.write(self.source, "tests/hook.py",
                      "import os\np='.git/hooks/pre-push'\nos.makedirs('.git/hooks', exist_ok=True)\n"
                      "open(p,'w').write('#!/bin/sh\\nexit 0\\n')\nos.chmod(p, 0o755)\n")
        self.lanes("BASE")
        rc, _ = self.run_lane("BASE", "sc tests/hook.py\n")
        self.assertEqual(rc, 0)
        self.assertTrue((self.root / "BASE" / ".git" / "hooks" / "pre-push").exists())


class Holds(S469a):
    def test_H1_tracked_directory_swapped_for_a_symlink_does_not_reach_its_target(self):
        """A suite replaces a tracked directory with a symlink to another directory. The next
        reset removes the link and restores the files; the link target is untouched."""
        victim = self.victim()
        shipped.write(self.source, "tests/sub/x.txt", "tracked\n")
        shipped.write(self.source, "tests/ok.py", "pass\n")
        shipped.write(self.source, "tests/swap.py",
                      "import os, shutil, sys\nshutil.rmtree('tests/sub')\n"
                      "os.symlink(sys.argv[1] + '/tests', 'tests/sub')\n")
        self.lanes("BASE")
        before = self.snapshot_tree(victim)
        self.run_lane("BASE", f"sc tests/swap.py {victim}\nsc tests/ok.py\n")
        self.assertEqual(self.snapshot_tree(victim), before)
        self.assertEqual((self.root / "BASE" / "tests" / "sub" / "x.txt").read_text(), "tracked\n")

    def test_H2_unlisted_host_is_refused(self):
        """A host that the policy does not list stops before prepare. The shipped policy lists
        zeus-ubuntu, zeus-ubuntu-vm and ser8; this attack ran on 'kamrui', which it does not list."""
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        policy = json.loads(self.policy.read_text())
        policy["real_checkouts"] = {"s469a-not-this-host": None}
        self.policy.write_text(json.dumps(policy))
        rc, _ = self.run_lane("BASE", "sc tests/ok.py\n")
        self.assertEqual(rc, 2)
        host = socket.gethostname().lower()
        self.assertIn(f"no real checkout policy for host {host}", self.event("BASE", "stopped")["error"])

    def test_H3_core_worktree_present_at_start_is_refused(self):
        victim = self.victim()
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        shipped.git(self.root / "BASE", "config", "core.worktree", str(victim))
        before = self.snapshot_tree(victim)
        rc, _ = self.run_lane("BASE", "sc tests/ok.py\n")
        self.assertEqual(rc, 2)
        self.assertEqual(self.snapshot_tree(victim), before)


class Kills(S469a):
    """Each test kills one s469a mutant of the round-2 hunks that the three shipped files miss."""

    def base_with_origin(self, url):
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        shipped.git(self.root / "BASE", "remote", "set-url", "origin", url)

    def assert_refused(self, reason="protected", env=None):
        rc, output = self.run_lane("BASE", "sc tests/ok.py\n", env=env)
        self.assertEqual(rc, 2, output)
        self.assertIn(reason, self.event("BASE", "stopped")["error"])

    def test_K1_symlinked_legacy_directory_is_refused_and_its_target_kept(self):
        """M1: NEW would unlink files in the symlink's target, outside the lane."""
        outside = self.root / "outside-remotes"
        shipped.write(outside, "keep", "URL: /nonexistent/s469a/safe.git\n")
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        (self.root / "NEW" / ".git" / "remotes").symlink_to(outside)
        self.make_package("candidate.txt", "candidate\n")
        rc, output = self.run_lane("NEW", "sc tests/ok.py\n")
        self.assertTrue((outside / "keep").exists(), "NEW unlinked a file outside the lane")
        self.assertEqual(rc, 2, output)
        self.assertIn("unsafe legacy remote directory", self.event("NEW", "stopped")["error"])

    def test_K2_dangling_legacy_entry_is_refused(self):
        """M2."""
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        (self.root / "BASE" / ".git" / "remotes").mkdir()
        (self.root / "BASE" / ".git" / "remotes" / "x").symlink_to(self.root / "missing")
        self.assert_refused("unsafe legacy remote file")

    def test_K3_longest_insteadof_prefix_decides(self):
        """M3: git applies the longest matching insteadOf. Here the longest leads to the protected
        checkout and the shorter one to a harmless path."""
        self.protect_checkout(self.source)
        self.base_with_origin("synthetic://host/a/repo")
        repo = self.root / "BASE"
        shipped.git(repo, "config", f"url.{self.source.parent}/.insteadOf", "synthetic://host/a/")
        shipped.git(repo, "config", f"url.{self.root}/nowhere/.insteadOf", "synthetic://host/")
        shipped.git(repo, "remote", "set-url", "origin", f"synthetic://host/a/{self.source.name}")
        self.assertEqual(shipped.git(repo, "remote", "get-url", "origin"), str(self.source))
        self.assert_refused("resolves to a protected")

    def test_K4_remote_naming_the_real_checkouts_git_dir_is_refused(self):
        """M4."""
        self.protect_checkout(self.source)
        self.base_with_origin(str(self.source / ".git"))
        self.assert_refused()

    def test_K5_tilde_remote_to_the_real_checkout_is_refused(self):
        """M5: git expands ~ in a local remote path."""
        self.protect_checkout(self.source)
        self.base_with_origin(f"~/{self.source.name}")
        self.assert_refused(env=dict(os.environ, HOME=str(self.root)))

    def test_K6_suite_git_does_not_read_operator_global_config(self):
        """M8."""
        home = self.root / "home"
        shipped.write(home, ".gitconfig", "[s469]\n\tmarker = global\n")
        shipped.write(self.source, "tests/probe.py",
                      "import subprocess, sys\nr = subprocess.run(['git', 'config', '--get', 's469.marker'])\n"
                      "sys.exit(9 if r.returncode == 0 else 0)\n")
        self.lanes("BASE")
        rc, output = self.run_lane("BASE", "sc tests/probe.py\n", env=dict(os.environ, HOME=str(home)))
        self.assertEqual(rc, 0, output)

    def test_K7_suite_gets_empty_cuda_visible_devices(self):
        """M9."""
        shipped.write(self.source, "tests/probe.py",
                      "import os, sys\nsys.exit(0 if os.environ.get('CUDA_VISIBLE_DEVICES') == '' else 9)\n")
        self.lanes("BASE")
        rc, output = self.run_lane("BASE", "sc tests/probe.py\n",
                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
        self.assertEqual(rc, 0, output)

    def test_K8_pytest_preflight_ignores_inherited_pythonpath(self):
        """M10: the recorded pytest version comes from the allowlisted environment."""
        fake = self.root / "fake-site"
        shipped.write(fake, "pytest.py", "__version__ = 's469a-fake'\n")
        shipped.write(self.source, "tests/test_ok.py", "def test_ok():\n    pass\n")
        self.lanes("BASE")
        rc, output = self.run_lane("BASE", "py tests/test_ok.py\n",
                                   env=dict(os.environ, PYTHONPATH=str(fake)))
        self.assertNotEqual(self.event("BASE", "inputs")["pytest_version"], "s469a-fake", output)

    def test_K9_missing_policy_checkout_path_stops(self):
        """M12."""
        self.protect_checkout(self.root / "no-such-checkout")
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        self.assert_refused("no-such-checkout")

    def test_K10_fixture_drift_stops_even_when_the_suite_failed(self):
        """M14."""
        shipped.write(self.source, "tests/edit.py",
                      "open('daily3_new.json', 'w').write('{}')\nraise SystemExit(1)\n")
        self.lanes("BASE")
        rc, output = self.run_lane("BASE", "sc tests/edit.py\n")
        self.assertEqual(rc, 2, output)
        self.assertEqual(self.event("BASE", "stopped").get("fixtures_changed"), ["daily3_new.json"])

    def test_K11_legacy_branches_fragment_is_stripped(self):
        """M18: .git/branches/<name> holds url#branch."""
        self.protect_checkout(self.source)
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        repo = self.root / "BASE"
        shipped.git(repo, "remote", "remove", "origin")
        (repo / ".git" / "branches").mkdir()
        (repo / ".git" / "branches" / "old").write_text(f"{self.source}#main\n")
        self.assert_refused()

    def test_K12_policy_checkout_that_is_a_file_stops(self):
        """M20."""
        shipped.write(self.root, "a-file", "x")
        self.protect_checkout(self.root / "a-file")
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        self.assert_refused("not a directory")

    def test_K13_s464a_breaks_stop_for_the_named_reason(self):
        """The S1/S2 Breaks in the s464a file assert rc 2 only. Pin the reason."""
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE", "PD", "BR")
        cases = {"BASE": lambda r: ((r / ".git" / "branches").mkdir(),
                                    (r / ".git" / "branches" / "o").write_text(
                                        "https://github.com/mmercalde/prng_cluster_project.git\n")),
                 "PD": lambda r: shipped.git(r, "config", "remote.pushDefault",
                                             "https://github.com/mmercalde/prng_cluster_public.git"),
                 "BR": lambda r: shipped.git(r, "config", "branch.x.pushRemote",
                                             "git@github.com:mmercalde/prng_cluster_public.git")}
        for name, plant in cases.items():
            repo = self.root / name
            shipped.git(repo, "remote", "remove", "origin")
            plant(repo)
            with self.subTest(name=name):
                process = self.start("BASE", "sc tests/ok.py\n", repo=repo)
                process.communicate(timeout=30)
                self.assertEqual(process.returncode, 2)
                self.assertIn("protected repository URL", self.event("BASE", "stopped")["error"])
                (self.root / "BASE-out").rename(self.root / f"out-{name}")

    def test_K14_tree_mismatch_leaves_head_at_base(self):
        """M23: on a tree mismatch the lane stops with HEAD still at BASE."""
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("NEW")
        repo = self.root / "NEW"
        shipped.git(repo, "config", "apply.whitespace", "fix")
        self.make_package("x.py", "x = 1   \n")
        rc, output = self.run_lane("NEW", "sc tests/ok.py\n")
        self.assertEqual(rc, 2, output)
        self.assertEqual(shipped.git(repo, "rev-parse", "HEAD"), self.base)
