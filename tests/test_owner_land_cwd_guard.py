"""Pytest checks for the coordinator cwd guard without running Git."""
from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "owner_land.py"
SPEC = importlib.util.spec_from_file_location("owner_land_cwd_guard_under_test", SCRIPT)
owner_land = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = owner_land
SPEC.loader.exec_module(owner_land)


class TestCoordinatorCwd(unittest.TestCase):
    """Run the cwd guard and landing checks without executing git commands."""

    def setUp(self):
        self.mod = owner_land
        temp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.repo = self.base / "main"
        self.inside = self.repo / "scripts"
        self.proof = self.base / "main-proof"
        self.inside.mkdir(parents=True)
        self.proof.mkdir()
        (self.repo / self.mod.PARITY_GATE_REL).write_text("GOVERNED_FILES = ()\n")

        self.procs = [(81, ["python3", "scripts_coordinator.py"])]
        self.lines = []
        self.deps = self.mod.Deps(
            isatty=lambda: True, ask=Mock(return_value=""), env={},
            processes=lambda: list(self.procs), process_cwd=Mock(return_value=self.proof),
            git_common_dir=Mock(return_value=None),
            out=self.lines.append, self_pid=-1,
        )

    def check_processes(self, repo=None):
        return self.mod.check_processes(self.deps, repo or self.repo)

    def assert_coordinator_refused(self, repo=None):
        problems, ignored = self.check_processes(repo)
        self.assertEqual(ignored, [])
        self.assertEqual(len(problems), 1)
        self.assertIn("PROCESS-RUNNING: pid 81", problems[0])
        return problems[0]

    def land(self):
        plan = self.mod.Plan("exchange", "test cwd guard",
                             [self.mod.Entry("notes.md", "new", None, hashlib.sha256(b"notes").hexdigest())])
        git = Mock(spec=self.mod.Git)
        git.repo = self.repo
        git.head_blob.return_value = None

        def run(*args):
            self.assertEqual(args, ("status", "--porcelain", "-z", "--untracked-files=all"))
            return Mock(stdout=b"")

        def text(*args):
            if args == ("rev-parse", "HEAD"):
                raise RuntimeError("guard checks passed")
            return {
                ("symbolic-ref", "--quiet", "--short", "HEAD"): "main",
                ("rev-parse", "--absolute-git-dir"): str(self.repo / ".git"),
                ("rev-parse", "--git-common-dir"): ".git",
                ("rev-parse", "--show-toplevel"): str(self.repo),
                ("remote",): "origin\npublic",
            }[args]

        git.run.side_effect = run
        git.text.side_effect = text
        return self.mod.land(plan, git, self.deps)

    def test_main_tree_refused(self):
        self.deps.process_cwd.return_value = self.repo
        self.assert_coordinator_refused()

    def test_inside_main_tree_refused(self):
        self.deps.process_cwd.return_value = self.inside
        self.assert_coordinator_refused()

    def test_symlink_into_main_tree_refused(self):
        link = self.proof / "alias"
        link.symlink_to(self.inside, target_is_directory=True)
        self.deps.process_cwd.return_value = link
        self.deps.cwd_in_tree = Mock(wraps=self.mod.cwd_in_tree)
        self.assert_coordinator_refused()
        self.deps.cwd_in_tree.assert_called_once_with(self.inside, self.repo)

    def test_main_tree_symlink_resolved(self):
        alias = self.base / "main-alias"
        alias.symlink_to(self.repo, target_is_directory=True)
        self.deps.process_cwd.return_value = self.inside
        self.assert_coordinator_refused(alias)

    def test_unreadable_cwd_refused(self):
        for error in (FileNotFoundError, PermissionError, RuntimeError):
            with self.subTest(error=error):
                self.deps.process_cwd.side_effect = error
                self.assertIn("working directory unknown", self.assert_coordinator_refused())

    def test_unresolvable_cwd_refused(self):
        self.deps.process_cwd.return_value = self.proof / "vanished"
        self.assertIn("working directory unknown", self.assert_coordinator_refused())

    def test_proc_cwd_ancestry_uses_device_and_inode(self):
        self.deps.process_cwd = self.mod.default_process_cwd
        proc = Path("/proc/81/cwd")
        stats = {
            self.repo: SimpleNamespace(st_dev=1, st_ino=10, st_nlink=2),
            proc: SimpleNamespace(st_dev=2, st_ino=10, st_nlink=2),
            proc / "..": SimpleNamespace(st_dev=1, st_ino=10, st_nlink=2),
        }
        with patch.object(self.mod.os, "readlink", return_value=str(self.proof)), \
                patch.object(Path, "stat", autospec=True, side_effect=stats.__getitem__) as stat:
            self.assert_coordinator_refused()
        self.assertEqual([call.args[0] for call in stat.call_args_list], list(stats))
        self.deps.git_common_dir.assert_not_called()

    def test_stat_error_blocks(self):
        self.deps.cwd_in_tree = Mock(side_effect=PermissionError)
        self.assertIn("working directory unknown", self.assert_coordinator_refused())
        self.deps.git_common_dir.assert_not_called()

    def test_common_dir_is_shared_after_resolving_both_paths(self):
        common = self.base / "common"
        common.mkdir()
        left, right = self.base / "left", self.base / "right"
        for alias in (left, right):
            alias.symlink_to(common, target_is_directory=True)
        self.deps.git_common_dir.side_effect = {self.repo: left, self.proof: right}.__getitem__
        self.assert_coordinator_refused()

    def test_different_common_dir_is_ignored(self):
        self.deps.git_common_dir.side_effect = {self.repo: self.inside,
                                              self.proof: self.proof}.__getitem__
        problems, ignored = self.check_processes()
        self.assertEqual(problems, [])
        self.assertEqual(len(ignored), 1)
        self.assertIn(str(self.proof), ignored[0])

    def test_no_git_work_tree_is_ignored(self):
        problems, ignored = self.check_processes()
        self.assertEqual(problems, [])
        self.assertEqual(len(ignored), 1)
        self.assertIn(str(self.proof), ignored[0])
        self.deps.git_common_dir.assert_called_once_with(self.proof)

    def test_git_error_blocks(self):
        self.deps.git_common_dir.side_effect = RuntimeError("malformed worktree metadata")
        self.assertIn("working directory unknown", self.assert_coordinator_refused())

    def test_git_common_dir_has_20_second_timeout(self):
        result = subprocess.CompletedProcess(
            ["git", "rev-parse"], 0, b"true\n" + bytes(self.proof) + b"\n", b"",
        )
        with patch.object(self.mod.subprocess, "run", return_value=result) as run:
            self.assertEqual(self.mod.default_git_common_dir(self.proof), self.proof)
        run.assert_called_once()
        self.assertEqual(run.call_args.kwargs.get("timeout"), 20)

    def test_git_timeout_refuses_landing(self):
        self.deps.git_common_dir = self.mod.default_git_common_dir
        error = subprocess.TimeoutExpired(["git", "rev-parse"], 20)
        with patch.object(self.mod.subprocess, "run", side_effect=error) as run:
            self.assertEqual(self.land(), self.mod.EXIT_REFUSED)
        run.assert_called_once()
        self.assertTrue(any(line.startswith("REFUSED  PROCESS-RUNNING: pid 81")
                            and "working directory unknown" in line for line in self.lines))
        self.deps.ask.assert_not_called()
        self.assertFalse((self.repo / "notes.md").exists())

    def test_reader_interrupts_abort_landing(self):
        for exception in (KeyboardInterrupt, SystemExit):
            with self.subTest(exception=exception):
                self.deps.process_cwd.side_effect = exception
                with self.assertRaises(exception):
                    self.land()
                self.assertNotIn("working directory unknown", "\n".join(self.lines))
        self.deps.ask.assert_not_called()

    def test_other_watched_programs_refused_outside(self):
        for script in ("watcher_agent.py", "window_optimizer.py", "beta_relay.py",
                       "window_optimizer_coordinator.py"):
            with self.subTest(script=script):
                self.procs[:] = [(81, ["python3", script])]
                problems, ignored = self.check_processes()
                self.assertEqual(ignored, [])
                self.assertEqual(len(problems), 1)
                self.assertIn(f"PROCESS-RUNNING: pid 81 is running {script}", problems[0])
        self.deps.process_cwd.assert_not_called()

    def test_outside_coordinators_printed_before_confirmation(self):
        self.procs.append((82, ["python3", "range_miner_coordinator.py"]))

        def ask(prompt):
            notices = [line for line in self.lines if "outside the main tree" in line]
            self.assertEqual(len(notices), 2)
            for pid, notice in zip((81, 82), notices):
                self.assertIn(f"pid {pid}", notice)
                self.assertIn(str(self.proof), notice)
                self.assertIn("outside the main tree (owner 2026-12-15 20:41)", notice)
            return ""

        self.deps.ask.side_effect = ask
        self.assertEqual(self.land(), self.mod.EXIT_ABORTED)
        self.deps.ask.assert_called_once()

    def test_recheck_refuses_new_outside_coordinator(self):
        def ask(prompt):
            self.procs.append((82, ["python3", "range_miner_coordinator.py"]))
            return "land"

        self.deps.ask.side_effect = ask
        self.assertEqual(self.land(), self.mod.EXIT_REFUSED)
        self.assertIn("state changed after the plan", "\n".join(self.lines))
        self.assertIn("coordinator pid 82 was absent from the plan", "\n".join(self.lines))
        notices = [line for line in self.lines if "outside the main tree" in line]
        self.assertEqual(len(notices), 1)
        self.assertIn("pid 81", notices[0])

    def test_recheck_refuses_coordinator_that_moves_inside(self):
        def ask(prompt):
            self.deps.process_cwd.return_value = self.inside
            return "land"

        self.deps.ask.side_effect = ask
        self.assertEqual(self.land(), self.mod.EXIT_REFUSED)
        self.assertTrue(any("REFUSED  PROCESS-RUNNING: pid 81" in line for line in self.lines))
        self.assertTrue(any("state changed after the plan" in line for line in self.lines))

    def test_default_cwd_reads_proc_link(self):
        with patch.object(self.mod.os, "readlink", return_value=str(self.proof)) as readlink:
            self.assertEqual(self.mod.Deps().process_cwd(81), self.proof)
        readlink.assert_called_once_with("/proc/81/cwd")
