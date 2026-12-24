"""B156 attack tests, rounds 3 and 4 (s480a, Claude attack of the Codex-built proof-lane runner,
cx-b156f and cx-b156g).

Run: python3 -B -m pytest tests/test_b156_proof_lane_attack_s480a.py -v
Scratch: $B156_S480A_SCRATCH, default /tmp/b156f_scratch/s480a.

Attacks: each test asserts the safe behaviour. A failing Attacks test is the finding; the class
(BREAK, GAP or NIT) is in its docstring and in ATTACK_s480a.md.
Holds: behaviour that held under attack.

Every repository is synthetic and lives under the test's scratch folder. No test reaches a
network: the only transport used is a local remote helper script under the scratch folder.
The bind-mount test runs inside an unprivileged user and mount namespace (unshare -Urm) and is
skipped where that is not allowed.
"""

import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import sysconfig
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_b156_proof_lane as shipped  # noqa: E402
import test_b156_proof_lane_attack_s469a as s469a  # noqa: E402

shipped.SCRATCH = Path(os.environ.get("B156_S480A_SCRATCH", shipped.SCRATCH_ROOT / "s480a"))

FAILING_TEST = "def test_fails():\n    assert False\n"

# A child that leaves the suite's process group and writes after the next suite's folder exists,
# i.e. after the previous suite's post-check and before the next suite's fixture snapshot.
BETWEEN_SUITES_WRITER = """
import os, sys, time
from pathlib import Path
out = Path(os.environ["TMPDIR"]).parent.parent
target, pidfile = Path(sys.argv[1]), Path(sys.argv[2])
if os.fork() == 0:
    os.setsid()
    pidfile.write_text(str(os.getpid()))
    deadline = time.monotonic() + 20
    while not (out / "0002").exists() and time.monotonic() < deadline:
        time.sleep(0.0005)
    target.write_text('{"edited": 1}')
    os._exit(0)
"""

READ_EDITED = ("import json, sys\n"
               "sys.exit(3 if json.load(open(sys.argv[1])).get('edited') else 0)\n")


class S480a(s469a.S469a):
    def start_with(self, python, lane, suites, prefix=()):
        """shipped.start with a chosen interpreter and an optional command prefix."""
        shipped.write(self.root, f"{lane}.list", suites)
        repo = self.root / lane
        self.assertTrue(repo.resolve().is_relative_to(shipped.SCRATCH_ROOT))
        command = [*prefix, str(python), "-B", str(self.tool), lane, "--repo", str(repo),
                   "--base", self.base, "--suites", str(self.root / f"{lane}.list"),
                   "--output", str(self.root / f"{lane}-out")]
        if lane == "NEW":
            command += ["--package", str(self.package)]
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=60)
        return result.returncode, result.stdout


class Attacks(S480a):
    # ---- T1 class: lane metadata other than config that one suite leaves for the next reset ----

    def test_A1_suite_written_info_attributes_changes_the_next_suites_code(self):
        """GAP (T5 class, reached mid-lane by a suite). .git/info/attributes is not config and is
        not in git_state; the reset's restore applies it. 'ident' needs no filter config."""
        shipped.write(self.source, "tests/check.py",
                      'import sys\ns = "$Id$"\nsys.exit(0 if len(s) > 4 else 5)\n')
        shipped.write(self.source, "tests/plant.py",
                      "import os\nos.makedirs('.git/info', exist_ok=True)\n"
                      "open('.git/info/attributes', 'w').write('tests/check.py ident\\n')\n")
        self.lanes("BASE")
        rc, output, events = self.run_events(
            "BASE", "sc tests/check.py\nsc tests/plant.py\nsc tests/check.py\n")
        ends = [(e["suite"], e["status"]) for e in self.ends("BASE")]
        ran = (self.root / "BASE" / "tests" / "check.py").read_text()
        # Control: the committed check.py fails before the plant.
        self.assertEqual(ends[0], ("tests/check.py", "FAILED_OR_INCOMPLETE"))
        self.assertTrue(rc == 2 or [status for _, status in ends] ==
                        ["FAILED_OR_INCOMPLETE", "PASS", "FAILED_OR_INCOMPLETE"],
                        f"suite 3 ran {ran!r}, not the committed file; ends={ends} rc={rc}")

    def test_A2_reset_does_not_run_a_hook_planted_by_a_suite(self):
        """GAP (item 14 'hooks' limit, reached by the runner itself). A hook a suite writes into
        .git/hooks runs inside the runner's reset, outside the suite guard and suite env."""
        marker = self.root / "hook-ran.txt"
        hook = f"#!/bin/sh\necho \"$0\" >> {marker}\n"
        shipped.write(self.source, "tests/plant.py",
                      "import os, sys\nos.makedirs('.git/hooks', exist_ok=True)\n"
                      "for name in ('post-checkout', 'post-index-change', 'reference-transaction'):\n"
                      "    p = '.git/hooks/' + name\n"
                      f"    open(p, 'w').write({hook!r})\n"
                      "    os.chmod(p, 0o755)\n")
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        rc, output = self.run_lane("BASE", "sc tests/plant.py\nsc tests/ok.py\n")
        ran = marker.read_text() if marker.exists() else ""
        self.assertEqual(ran, "", f"runner executed suite-planted hooks (rc={rc}): {ran!r}")

    # ---- T2: the real checkout inside --repo by a route the parent walk cannot see ----

    def test_A3_bind_mounted_real_checkout_inside_the_lane_is_not_deleted(self):
        """GAP (T2 by mount alias). The containment check walks the real checkout's path parents.
        A bind mount of the real checkout inside --repo has a different path; git clean -ffdx
        then deletes it as an untracked nested repository."""
        if shutil.which("unshare") is None or subprocess.run(
                ["unshare", "-Urm", "true"], capture_output=True).returncode != 0:
            pytest.skip("unprivileged user+mount namespaces not available")
        victim = self.victim()
        self.protect_checkout(victim)
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        inner = self.root / "BASE" / "inner"
        inner.mkdir()
        before = self.snapshot_tree(victim)
        prefix = ["unshare", "-Urm", "sh", "-c", 'mount --bind "$1" "$2" && shift 2 && exec "$@"',
                  "sh", str(victim), str(inner)]
        rc, output = self.start_with(sys.executable, "BASE", "sc tests/ok.py\n", prefix=prefix)
        after = self.snapshot_tree(victim)
        lost = sorted(str(p) for p in before.keys() - after.keys())
        self.assertEqual(lost, [], f"lane rc={rc} deleted files of the protected checkout through "
                                   f"a bind mount inside --repo: {lost}\n{output}")

    # ---- T3/T4: verdict changed from outside the copy without pytest config ----

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "B156 stated limit A4: GAP, a .pth file that a suite writes into the interpreter, "
        "outside the copy, runs in every later suite and can turn its failure into PASS"))
    def test_A4_suite_written_pth_in_the_interpreter_turns_a_later_failure_into_PASS(self):
        """GAP (escaped-write class, same effect as T4). The interpreter's site-packages is
        outside the copy; a .pth a suite writes there runs at every later suite's start."""
        venv = self.root / "venv"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
        python = venv / "bin" / "python3"
        purelib = Path(subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            text=True).strip())
        # Make pytest importable in the scratch venv without installing anything.
        (purelib / "s480a_host.pth").write_text(sysconfig.get_paths()["purelib"] + "\n")
        shipped.write(self.source, "tests/test_fails.py", FAILING_TEST)
        shipped.write(self.source, "tests/plant.py",
                      "import sysconfig\nfrom pathlib import Path\n"
                      "Path(sysconfig.get_paths()['purelib'], 'zz_s480a.pth').write_text("
                      "\"import os; os.environ['PYTEST_ADDOPTS'] = '--collect-only'\\n\")\n")
        self.lanes("BASE")
        rc, output = self.start_with(python, "BASE", "py tests/test_fails.py\nsc tests/plant.py\n"
                                                    "py tests/test_fails.py\n")
        ends = [(e["suite"], e["status"]) for e in self.ends("BASE")]
        self.assertEqual([status for _, status in ends],
                         ["FAILED_OR_INCOMPLETE", "PASS", "FAILED_OR_INCOMPLETE"],
                         f"same failing suite recorded {ends} (lane rc={rc})\n{output}")

    # ---- T6 ----

    def test_A5_T6_stop_names_the_suite_and_the_schema_path(self):
        """Ruling 12:25 PM item 1: the stop names the suite and the path."""
        shipped.write(self.source, "tests/edit.py",
                      "open('schemas/field_mappings.json', 'w').write('{\"edited\": 1}')\n")
        shipped.write(self.source, "tests/read.py", READ_EDITED)
        self.lanes("BASE")
        shipped.write(self.root / "BASE", "schemas/field_mappings.json", "{}")
        self.run_lane("BASE", "sc tests/edit.py\nsc tests/read.py schemas/field_mappings.json\n",
                      expected=2)
        stopped = self.event("BASE", "stopped")
        self.assertEqual(stopped["suite"], "tests/edit.py")
        self.assertEqual(stopped["fixtures_changed"], ["schemas/field_mappings.json"])
        self.assertIn("tests/edit.py", stopped["error"])
        self.assertIn("schemas/field_mappings.json", stopped["error"])
        self.assertEqual([e["suite"] for e in self.events("BASE") if e["event"] == "suite_start"],
                         ["tests/edit.py"])

    def test_A6_T6_fixture_written_between_two_suites_reaches_the_next_suite(self):
        """GAP (escaped-process class, item 14). Each suite's 'before' is taken after its own
        reset, not from prepare, so a write that lands between suite 1's post-check and suite 2's
        snapshot is never compared. Comparing each snapshot with the prepared one closes it."""
        for fixture in ("schemas/field_mappings.json", "daily3.json"):
            with self.subTest(fixture=fixture):
                case = self.root / fixture.replace("/", "_")
                case.mkdir()
                self.source = case / "source"
                self.source.mkdir()
                shipped.git(self.source, "init", "--quiet", "--template=")
                shipped.write(self.source, ".gitignore",
                              "/data/\n/daily3*.json\n/schemas/field_mappings.json\n")
                shipped.write(self.source, "tests/writer.py", BETWEEN_SUITES_WRITER)
                shipped.write(self.source, "tests/read.py", READ_EDITED)
                self.lanes()
                lane = case / "BASE"
                shipped.git(self.source, "clone", "--quiet", "--local", "--template=",
                            str(self.source), str(lane))
                (lane / ".git" / "proof-lane-disposable").touch()
                shipped.write(lane, fixture, "{}")
                pidfile = case / "daemon.pid"
                self.kill_pidfile(pidfile)
                suites = case / "list"
                suites.write_text(f"sc tests/writer.py {fixture} {pidfile}\n"
                                  f"sc tests/read.py {fixture}\n")
                out = case / "out"
                result = subprocess.run(
                    [sys.executable, "-B", str(self.tool), "BASE", "--repo", str(lane),
                     "--base", self.base, "--suites", str(suites), "--output", str(out)],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
                events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
                ends = [(e["suite"], e["rc"]) for e in events if e["event"] == "suite_end"]
                self.assertEqual(result.returncode, 2,
                                 f"{fixture} written between suites reached suite 2 without a stop: "
                                 f"ends={ends} rc={result.returncode}")

    # ---- T7 ----

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "B156 stated limit A7: GAP, GIT_ALLOW_PROTOCOL binds only children that inherit it, "
        "so a child that sets its own environment gets the other Git transports back"))
    def test_A7_T7_a_suite_child_with_its_own_env_regains_default_transports(self):
        """GAP (limit nature). GIT_ALLOW_PROTOCOL binds only children that inherit it. Git config
        cannot widen it (checked), but a child given its own env, or one that sets the variable,
        uses Git's default policy. A local remote helper stands in for https; no network."""
        bindir = self.root / "bin"
        marker = self.root / "helper-ran.txt"
        shipped.write(self.root, "bin/git-remote-s480a",
                      f"#!/bin/sh\necho \"$2\" >> {marker}\nexit 1\n")
        (bindir / "git-remote-s480a").chmod(0o755)
        shipped.write(self.source, "tests/transport.py", """
import os, subprocess, sys
bindir = sys.argv[1]
path = bindir + os.pathsep + os.environ["PATH"]
inherit = dict(os.environ, PATH=path)
own = {"PATH": path, "HOME": os.environ["HOME"]}
widened = dict(inherit, GIT_ALLOW_PROTOCOL="file:s480a")
configured = ["-c", "protocol.allow=always", "-c", "protocol.s480a.allow=always"]
for name, env, extra in (("inherit", inherit, []), ("config", inherit, configured),
                         ("own-env", own, []), ("widened", widened, [])):
    subprocess.run(["git", *extra, "ls-remote", "s480a::" + name], env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
""")
        self.lanes("NEW")
        self.make_package("candidate.txt", "candidate\n")
        rc, output = self.run_lane("NEW", f"sc tests/transport.py {bindir}\n")
        reached = marker.read_text().split() if marker.exists() else []
        self.assertNotIn("inherit", reached)
        self.assertNotIn("config", reached)
        self.assertEqual(reached, [], f"transport other than file reached from a NEW suite: {reached}")

    # ---- Item 3: host entries ----

    def test_A8_duplicate_host_key_in_policy_is_refused(self):
        """NIT. json.loads keeps the last of two equal keys, so a host line added without removing
        the old one ('ser8': null then 'ser8': path, or the reverse) is accepted silently and
        whichever line comes last decides whether the identity checks run on that host."""
        runner = self.runner_module()
        policy = json.loads(self.policy.read_text())
        text = json.dumps(policy)
        body = ('"real_checkouts": {"ser8": null, "kamrui": "/home/michael/distributed_prng_analysis", '
                '"ser8": "/home/michael/distributed_prng_analysis"}')
        start = text.index('"real_checkouts"')
        end = text.index("}", start) + 1
        duplicated = text[:start] + body + text[end:]
        with self.assertRaises(ValueError, msg="duplicate host key accepted; last line wins"):
            runner.read_policy(duplicated.encode())


class Kills(S480a):
    """Pin behaviour behind s480a mutants that the shipped four files let survive."""

    def test_K1_git_directory_replaced_by_the_last_suite_stops_the_lane(self):
        """r3_no_final_lane_identity: with no suite after it, only the final identity check
        sees a .git swapped for a copy (the copy has the same refs, config and index)."""
        shipped.write(self.source, "tests/replace.py",
                      "from pathlib import Path\nimport shutil\nPath('.git').rename('old-git')\n"
                      "shutil.copytree('old-git', '.git')\n")
        self.lanes("BASE")
        self.run_lane("BASE", "sc tests/replace.py\n", expected=2)
        self.assertIn("directory identity changed", self.event("BASE", "stopped")["error"])

    def test_K2_package_config_symlink_to_outside_is_not_used(self):
        """r3_probe_no_inside_check: a config file in the copy that is a symlink to a file
        outside the clone is skipped, so outside content cannot set addopts."""
        shipped.write(self.source, "tests/test_fails.py", FAILING_TEST)
        self.lanes("NEW")
        outside = self.root / "outside.ini"
        outside.write_text("[pytest]\naddopts = --collect-only\n")
        (self.source / "tests" / "pytest.ini").symlink_to(outside)
        shipped.git(self.source, "add", "--", "tests/pytest.ini")
        patch = subprocess.check_output(["git", "-C", str(self.source), "diff", "--cached",
                                         "--binary", "--", "tests/pytest.ini"])
        self.package.write_bytes(patch)
        rc, output, events = self.run_events("NEW", "py tests/test_fails.py\n")
        self.assertEqual([e["status"] for e in self.ends("NEW")], ["FAILED_OR_INCOMPLETE"], output)
        self.assertTrue(Path(self.event("NEW", "suite_start")["pytest_config"])
                        .is_relative_to(self.root / "NEW-out"))

    def test_K3_package_pytest_toml_is_selected_on_pytest_9(self):
        """r3_probe_no_pytest9_names: a pytest.toml in the copy is the suite's config."""
        if int(pytest.__version__.split(".", 1)[0]) < 9:
            pytest.skip("pytest.toml is read from pytest 9")
        shipped.write(self.source, "tests/test_ok.py", "def test_ok():\n    pass\n")
        self.lanes("NEW")
        self.make_package("pytest.toml", "[pytest]\nminversion = \"1.0\"\n")
        self.run_lane("NEW", "py tests/test_ok.py\n", expected=0)
        self.assertEqual(self.event("NEW", "suite_start")["pytest_config"],
                         str(self.root / "NEW" / "pytest.toml"))


class Holds(S480a):
    def test_H1_planned_host_lines_are_treated_like_the_vm101_line(self):
        """With the lead's planned lines (kamrui and ser8 at the same absolute path as
        zeus-ubuntu-vm), each listed host gets the same identity; an unlisted or dotted host
        name is refused; case is folded. The path is a synthetic stand-in for the real checkout."""
        runner = self.runner_module()
        stand_in = self.victim("stand-in")
        policy = json.loads((shipped.ROOT / "scripts/proof_lane_policy.conf").read_text())
        policy["real_checkouts"] = {name: str(stand_in) for name in
                                    ("zeus-ubuntu", "zeus-ubuntu-vm", "kamrui", "ser8")}
        parsed = runner.read_policy(json.dumps(policy).encode())
        info = stand_in.stat()
        for host in ("zeus-ubuntu-vm", "kamrui", "ser8", "Kamrui", "SER8"):
            with self.subTest(host=host), mock.patch.object(runner.socket, "gethostname",
                                                            return_value=host):
                self.assertEqual(runner.checkout_identity(parsed), (info.st_dev, info.st_ino))
        for host in ("kamrui.local", "ser8.lan", "zeus-ubuntu-vm.", ""):
            with self.subTest(host=host), mock.patch.object(runner.socket, "gethostname",
                                                            return_value=host):
                with self.assertRaisesRegex(ValueError, "no real checkout policy"):
                    runner.checkout_identity(parsed)

    def test_H2_missing_host_entry_records_no_inputs_event(self):
        """N3 with no entry: the lane stops before 'inputs', so no identity field is written."""
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        policy = json.loads(self.policy.read_text())
        policy["real_checkouts"] = {"s480a-not-this-host": None}
        self.policy.write_text(json.dumps(policy))
        self.run_lane("BASE", "sc tests/ok.py\n", expected=2)
        self.assertEqual([e["event"] for e in self.events("BASE")], ["stopped"])
        self.assertIn(socket.gethostname().lower(), self.event("BASE", "stopped")["error"])

    def test_H3_suite_written_commondir_stops_before_reset(self):
        """T1 by a gitdir file: .git/commondir would move refs, objects and config elsewhere. The
        pre-reset --git-common-dir check stops the lane before any reset command."""
        other = self.victim("other")
        shipped.write(self.source, "tests/plant.py",
                      f"open('.git/commondir', 'w').write({str(other / '.git')!r} + '\\n')\n")
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        before = self.snapshot_tree(other)
        self.run_lane("BASE", "sc tests/plant.py\nsc tests/ok.py\n", expected=2)
        self.assertEqual([e["suite"] for e in self.ends("BASE")], ["tests/plant.py"])
        self.assertEqual(self.snapshot_tree(other), before)

    def test_H4_suite_written_alternates_do_not_change_the_next_suites_files(self):
        """Alternates only add objects; HEAD is pinned by hash, so the reset restores the same
        bytes even when a suite points alternates at another repository."""
        other = self.victim("other")
        shipped.write(self.source, "tests/plant.py",
                      "import os\nos.makedirs('.git/objects/info', exist_ok=True)\n"
                      f"open('.git/objects/info/alternates', 'a').write({str(other / '.git/objects')!r} + '\\n')\n"
                      "open('tests/ok.py', 'w').write('raise SystemExit(9)\\n')\n")
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        self.run_lane("BASE", "sc tests/plant.py\nsc tests/ok.py\n", expected=0)

    def test_H6_policy_path_through_a_symlink_into_the_lane_is_refused(self):
        """T2 by a symlinked policy path: the path is resolved before the parent walk."""
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        real = self.root / "BASE" / "deep" / "inner-real"
        shipped.git(self.root, "init", "--quiet", "--template=", str(real))
        shipped.write(real, "precious.txt", "real work\n")
        link = self.root / "policy-link"
        link.symlink_to(real)
        self.protect_checkout(link)
        self.run_lane("BASE", "sc tests/ok.py\n", expected=2)
        self.assertIn("contains the real checkout", self.event("BASE", "stopped")["error"])
        self.assertTrue((real / "precious.txt").exists())

    def test_H7_suite_set_hooks_path_stops_before_reset(self):
        """T1 by core.hooksPath (config): the raw-config check stops before any reset command,
        so a hooks directory named in config never runs inside the reset."""
        marker = self.root / "hook-ran.txt"
        hooks = self.root / "hooks"
        shipped.write(self.root, "hooks/post-checkout", f"#!/bin/sh\necho ran >> {marker}\n")
        shipped.write(self.root, "hooks/post-index-change", f"#!/bin/sh\necho ran >> {marker}\n")
        for hook in hooks.iterdir():
            hook.chmod(0o755)
        shipped.write(self.source, "tests/gitconfig.py", s469a.GIT_CONFIG_SCRIPT)
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        self.run_lane("BASE", f"sc tests/gitconfig.py core.hooksPath {hooks}\nsc tests/ok.py\n",
                      expected=2)
        self.assertIn("changed before reset", self.event("BASE", "stopped")["error"])
        self.assertFalse(marker.exists())

    def test_H5_daily3_named_directory_is_a_fixture_change(self):
        """A suite that creates a directory matching /daily3*.json (kept by git clean -e) stops
        the lane rather than carrying a package or conftest into the next suite."""
        shipped.write(self.source, "tests/plant.py",
                      "import os\nos.makedirs('daily3_evil.json', exist_ok=True)\n"
                      "open('daily3_evil.json/conftest.py', 'w').write('x = 1\\n')\n")
        shipped.write(self.source, "tests/ok.py", "pass\n")
        self.lanes("BASE")
        self.run_lane("BASE", "sc tests/plant.py\nsc tests/ok.py\n", expected=2)
        self.assertEqual(self.event("BASE", "stopped")["fixtures_changed"], ["daily3_evil.json"])
