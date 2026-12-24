"""B156 integration tests. Run with python3 -B tests/test_b156_proof_lane.py -v."""

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SCRATCH_ROOT = Path("/tmp/b156f_scratch")
SCRATCH = Path(os.environ.get("B156_SCRATCH", SCRATCH_ROOT / "shipped"))
SERIAL_SUITE = "tests/test_step3_stale_chunk_repro.py"
LAND_SUITE = "tests/test_ch14_diag_land_defaults.py"
MUTANTS = {
    "commit": ('    git(repo, "update-ref", "--no-deref", "HEAD", candidate, base)\n'
               '    return candidate', '    return base'),
    "serialize": ('locked(SHARED_LOCK, wait_seconds=policy["shared_lock_wait_seconds"])'
                  ' if serial else nullcontext(None)', "nullcontext(None)"),
    "reset": ("    empty_data(data, log)\n", ""),
    "timeout": ('return ["timeout", "--verbose", "--kill-after", f"{grace}s", f"{seconds}s", *argv]',
                "return argv"),
}


def git(repo, *args, input_text=None):
    env = dict(os.environ, GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=B156 fixture", "-c",
         "user.email=fixture@localhost", *args],
        input=input_text, text=True, capture_output=True, check=True, env=env,
    ).stdout.strip()


def write(repo, name, body):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)


class ProofLaneFixture(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRATCH.resolve().is_relative_to(SCRATCH_ROOT))
        SCRATCH.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(prefix="case-", dir=SCRATCH)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.tool = self.root / "runner" / "scripts" / "proof_lane.py"
        self.tool.parent.mkdir(parents=True)
        runner = Path(os.environ.get("B156_RUNNER", ROOT / "scripts/proof_lane.py"))
        if "B156_RUNNER" in os.environ:
            self.assertTrue(runner.resolve().is_relative_to(SCRATCH_ROOT))
        code = runner.read_text()
        # The two lane processes share one lock inode under this test's scratch root.
        original = 'Path(f"/tmp/tfm-proof-lane-{os.getuid()}.lock")'
        self.assertEqual(code.count(original), 1)
        code = code.replace(original, f"Path({str(self.root / 'shared.lock')!r})")
        mutant = os.environ.get("B156_MUTANT")
        if mutant:
            before, after = MUTANTS[mutant]
            self.assertEqual(code.count(before), 1)
            code = code.replace(before, after)
        self.tool.write_text(code)
        self.policy = self.tool.with_name("proof_lane_policy.conf")
        shutil.copyfile(ROOT / "scripts/proof_lane_policy.conf", self.policy)
        self.protect_checkout(None)
        self.source = self.root / "source"
        self.source.mkdir()
        git(self.source, "init", "--quiet", "--template=")
        write(self.source, ".gitignore", "/data/\n/daily3*.json\n/schemas/field_mappings.json\n")
        self.package = self.root / "package.diff"

    def protect_checkout(self, path):
        policy = json.loads(self.policy.read_text())
        policy["real_checkouts"] = {socket.gethostname().lower(): str(path) if path else None}
        self.policy.write_text(json.dumps(policy))

    def lanes(self, *names):
        git(self.source, "add", ".")
        tree = git(self.source, "write-tree")
        self.base = git(self.source, "commit-tree", tree, "-m", "Synthetic BASE")
        git(self.source, "update-ref", "--no-deref", "HEAD", self.base)
        for name in names:
            git(self.source, "clone", "--quiet", "--local", "--template=", str(self.source),
                str(self.root / name))
            (self.root / name / ".git" / "proof-lane-disposable").touch()

    def make_package(self, name, body):
        write(self.source, name, body)
        git(self.source, "add", "--", name)
        patch = subprocess.check_output(
            ["git", "-C", str(self.source), "diff", "--cached", "--binary", "--", name]
        )
        self.assertTrue(patch)
        self.package.write_bytes(patch)

    def start(self, lane, suites, env=None, repo=None):
        write(self.root, f"{lane}.list", suites)
        repo = self.root / lane if repo is None else repo
        self.assertTrue(repo.resolve().is_relative_to(SCRATCH_ROOT))
        command = [sys.executable, "-B", str(self.tool), lane, "--repo", str(repo),
                   "--base", self.base, "--suites", str(self.root / f"{lane}.list"),
                   "--output", str(self.root / f"{lane}-out")]
        if lane == "NEW":
            command += ["--package", str(self.package)]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, env=env)
        self.addCleanup(self.reap, process)
        return process

    @staticmethod
    def reap(process):
        if process.poll() is None:
            process.terminate()
        process.communicate(timeout=15)

    def finish(self, process, expected=0):
        output, _ = process.communicate(timeout=15)
        self.assertEqual(process.returncode, expected, output)

    def events(self, lane):
        path = self.root / f"{lane}-out" / "events.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.endswith("}")]

    def event(self, lane, name):
        return next(event for event in self.events(lane) if event["event"] == name)

    def wait_for(self, predicate, seconds=5):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.02)
        return bool(predicate())

class ProofLaneTest(ProofLaneFixture):
    def test_new_package_is_committed_after_push_refusal(self):
        write(self.source, "tests/base.py", "print('BASE suite ran')\n")
        self.lanes("BASE", "NEW")
        self.make_package("tests/new.py", """
import subprocess
import sys

def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()

assert git("rev-parse", "HEAD^") == sys.argv[1], "NEW HEAD is not the candidate commit"
assert git("show", "HEAD:tests/new.py")
assert not git("remote")
assert not git("status", "--porcelain")
""")
        self.finish(self.start("BASE", "sc tests/base.py\n"))
        new = self.start("NEW", f"sc tests/new.py {self.base}\nsc tests/base.py\n")
        new.communicate(timeout=15)
        self.assertEqual(git(self.root / "BASE", "rev-parse", "HEAD"), self.base)
        events = self.events("NEW")
        probe = self.event("NEW", "push_probe")
        self.assertNotEqual(probe["rc"], 0)
        self.assertTrue(probe["output"])
        ready = self.event("NEW", "ready")
        candidate = ready["head"]
        self.assertNotEqual(candidate, self.base, "NEW stayed at BASE after the push refusal")
        start = self.event("NEW", "suite_start")
        self.assertLess(events.index(probe), events.index(ready))
        self.assertLess(events.index(ready), events.index(start))
        self.assertEqual(self.event("NEW", "lane_end")["passed"], 2)
        self.assertEqual(new.returncode, 0)
        self.assertEqual(git(self.root / "NEW", "rev-parse", "HEAD"), candidate)
        self.assertEqual(git(self.source, "rev-parse", "HEAD"), self.base)

    def test_bad_package_stops_before_any_suite(self):
        write(self.source, "tests/ok.py", "print('should not run')\n")
        self.lanes("NEW")
        self.package.write_text("this is not a patch\n")
        self.finish(self.start("NEW", "sc tests/ok.py\n"), expected=2)
        self.assertEqual([event["event"] for event in self.events("NEW")],
                         ["inputs", "push_probe", "stopped"])
        self.assertEqual(git(self.root / "NEW", "rev-parse", "HEAD"), self.base)

    def test_pytest_form_runs_in_synthetic_clone(self):
        write(self.source, "tests/test_ok.py", """
from pathlib import Path

def test_ok():
    assert Path("data").is_dir()
""")
        self.lanes("BASE")
        self.finish(self.start("BASE", "py tests/test_ok.py\n"))
        self.assertIn("1 passed", (self.root / "BASE-out/0001/suite.log").read_text())
        import pytest
        inputs = self.event("BASE", "inputs")
        self.assertEqual(inputs["pytest_version"], pytest.__version__)
        self.assertEqual(inputs["pytest_version_sha256"],
                         hashlib.sha256(pytest.__version__.encode()).hexdigest())

    def pair(self, name, serial):
        write(self.source, name, """
from pathlib import Path
import sys
import time

root, side = Path(sys.argv[1]), sys.argv[2]
(root / ("entered-" + side)).touch()
deadline = time.monotonic() + 10
while not (root / "release").exists():
    assert time.monotonic() < deadline, "test controller did not release the suite"
    time.sleep(0.02)
""")
        self.lanes("BASE", "NEW")
        self.make_package("candidate.txt", "independent NEW commit\n")
        base = self.start("BASE", f"sc {name} {self.root} BASE\n")
        self.assertTrue(self.wait_for((self.root / "entered-BASE").exists))
        new = self.start("NEW", f"sc {name} {self.root} NEW\n")
        try:
            if serial:
                self.assertTrue(self.wait_for(lambda: any(
                    item["event"] == "waiting_for_lock" for item in self.events("NEW")
                )))
            entered = self.wait_for((self.root / "entered-NEW").exists, 1)
        finally:
            (self.root / "release").touch()
        self.finish(base)
        self.finish(new)
        self.assertEqual(entered, not serial, "NEW entry while BASE still held the suite")
        self.assertTrue((self.root / "entered-NEW").exists())

    def test_machine_wide_suite_serializes(self):
        self.pair(SERIAL_SUITE, serial=True)

    def test_ordinary_suites_can_overlap(self):
        self.pair("tests/ordinary.py", serial=False)

    def test_reset_empties_data_before_git_clean_and_keeps_directory(self):
        write(self.source, "tests/reset.py", """
from pathlib import Path
import sys

data = Path("data")
assert data.stat().st_ino == int(sys.argv[1]), "data/ directory was replaced"
assert not list(data.iterdir()), "stale data survived"
assert Path("tracked.txt").read_text() == "original"
assert Path("daily3-synthetic.json").is_file()
assert not Path("stray.txt").exists()
(data / "out_land_single").mkdir()
(data / "out_land_single" / "loop").symlink_to("loop")
(data / ".new-hidden-output").touch()
Path("tracked.txt").write_text("suite residue")
""")
        write(self.source, "tracked.txt", "original")
        self.lanes("BASE")
        repo = self.root / "BASE"
        data = repo / "data"
        write(repo, "data/.hidden", "old")
        write(repo, "data/other-output/file", "old")
        write(repo, "data/out_land_single/loop", "unused")
        (data / "out_land_single/loop").unlink()
        (data / "out_land_single/loop").symlink_to("loop")
        outside = self.root / "outside"
        outside.write_text("keep me")
        (data / "outside").symlink_to(outside)
        write(repo, "stray.txt", "clean removes this")
        write(repo, "daily3-synthetic.json", "synthetic fixture")
        shim = self.root / "bin" / "git"
        write(self.root, "bin/git", f"""#!{sys.executable}
import os
from pathlib import Path
import sys

args = sys.argv[1:]
if args[2] == "clean":
    data = Path(args[1]) / "data"
    assert data.is_dir() and not list(data.iterdir()), "git clean saw stale data"
os.execv({shutil.which("git")!r}, ["git", *args])
""")
        shim.chmod(0o700)
        env = dict(os.environ, PATH=f"{shim.parent}:{os.environ['PATH']}")
        line = f"sc tests/reset.py {data.stat().st_ino}\n"
        process = self.start("BASE", line * 2, env=env)
        output, _ = process.communicate(timeout=15)
        self.assertEqual(process.returncode, 0, (output, self.events("BASE")))
        self.assertEqual(outside.read_text(), "keep me")
        self.assertEqual(self.event("BASE", "lane_end")["passed"], 2)

    def test_compare_guard_uses_part_override_and_reports_deadline_failure(self):
        write(self.source, LAND_SUITE, "import time\nprint('started', flush=True)\ntime.sleep(2.5)\n")
        write(self.source, "tests/after.py", "print('continued')\n")
        self.lanes("BASE")
        policy = json.loads(self.policy.read_text())
        self.assertEqual(policy["suite_seconds"][LAND_SUITE]["compare"], 9000)
        self.assertEqual(policy["suite_seconds"][LAND_SUITE]["single"], 6000)
        policy["suite_seconds"][LAND_SUITE]["compare"] = 1
        self.policy.write_text(json.dumps(policy))
        process = self.start("BASE", f"sc {LAND_SUITE} --part=compare\nsc tests/after.py\n")
        process.communicate(timeout=15)
        events = self.events("BASE")
        first, second = [event for event in events if event["event"] == "suite_end"]
        self.assertEqual(first["rc"], 124, "compare overran its 1-second guard")
        self.assertEqual(second["rc"], 0)
        self.assertEqual(process.returncode, 1)
        start = next(event for event in events if event["event"] == "suite_start")
        self.assertEqual(start["timeout_seconds"], 1)
        log = Path(first["log"]).read_bytes()
        self.assertIn(b"started", log)
        self.assertEqual(first["log_sha256"], hashlib.sha256(log).hexdigest())


class RoundFive(ProofLaneFixture):
    def load_runner(self):
        spec = importlib.util.spec_from_file_location("proof_lane", self.tool)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        return runner

    def options(self, suites):
        write(self.root, "suites.list", suites)
        return SimpleNamespace(repo=self.root / "BASE", output=self.root / "BASE-out",
                               suites=self.root / "suites.list", policy=self.policy,
                               package=None, lane="BASE", base=self.base)

    def test_A2_reset_disables_hooks(self):
        self.lanes("BASE")
        runner = self.load_runner()
        repo = self.root / "BASE"
        configured = runner.git(repo, "config", "--get", "core.hooksPath",
                                env=runner.reset_git_env(repo), check=False)
        self.assertEqual((configured.returncode, configured.stdout), (0, b"/dev/null\n"))

    def test_A3_refuses_mounts_at_or_under_repo(self):
        self.lanes("BASE")
        runner = self.load_runner()
        repo = self.root / "BASE"
        real_open = Path.open
        for mount in (repo, repo / "folder with space" / "back\\slash"):
            with self.subTest(mount=mount):
                encoded = os.fsencode(mount).replace(b"\\", rb"\134").replace(b" ", rb"\040")

                def open_with_mountinfo(path, *args, **kwargs):
                    if path == Path("/proc/self/mountinfo"):
                        return io.BytesIO(
                            b"10 1 0:1 / / rw - tmpfs tmpfs rw\n"
                            b"11 10 0:1 / " + os.fsencode(repo) + b"-peer rw - tmpfs tmpfs rw\n"
                            b"12 10 0:1 / " + encoded + b" rw - tmpfs tmpfs rw\n"
                        )
                    return real_open(path, *args, **kwargs)

                with mock.patch.object(Path, "open", open_with_mountinfo):
                    output = io.BytesIO()
                    with self.assertRaisesRegex(ValueError, "mount point at or under --repo") as stop:
                        runner.reset(repo, self.base, output, runner.git_state(repo),
                                     runner.lane_identity(repo))
                self.assertEqual(stop.exception.fields["mount_point"], str(mount))

    def test_A1_attributes_change_stops_before_reset(self):
        self.lanes("BASE")
        runner = self.load_runner()
        repo = self.root / "BASE"
        prepared = runner.git_state(repo)
        attributes = "# Synthetic attribute metadata\n"
        write(repo, ".git/info/attributes", attributes)
        with self.assertRaisesRegex(ValueError, "before reset: info_attributes_sha256"):
            runner.reset(repo, self.base, io.BytesIO(), prepared, runner.lane_identity(repo))
        self.assertIsNone(prepared["info_attributes_sha256"])
        self.assertEqual(runner.git_state(repo)["info_attributes_sha256"],
                         hashlib.sha256(attributes.encode()).hexdigest())

    def test_A6_pre_suite_fixtures_checked_against_first_snapshot(self):
        write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        runner = self.load_runner()
        options = self.options("sc tests/ok.py\nsc tests/ok.py second\n")
        path = "schemas/field_mappings.json"
        changed = {path: hashlib.sha256(b"{}").hexdigest()}
        with mock.patch.object(runner, "fixture_hashes", side_effect=[{}, {}, changed, changed]):
            with self.assertRaisesRegex(ValueError, "fixtures changed before tests/ok.py"):
                runner.run(options)
        events = self.events("BASE")
        self.assertEqual(sum(event["event"] == "suite_start" for event in events), 1)
        stopped = self.event("BASE", "stopped")
        self.assertEqual(stopped["suite"], "tests/ok.py")
        self.assertEqual(stopped["fixtures_changed"], [path])

    def test_A8_duplicate_host_key_is_refused(self):
        runner = self.load_runner()
        host = socket.gethostname().lower()
        original = json.dumps({host: None})
        duplicate = "{" + ", ".join([original[1:-1]] * 2) + "}"
        contents = self.policy.read_text().replace(original, duplicate)
        self.assertIn(duplicate, contents)
        with self.assertRaisesRegex(ValueError, "duplicate policy key"):
            runner.read_policy(contents)


if __name__ == "__main__":
    unittest.main()
