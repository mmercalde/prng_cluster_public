"""Attack s404a on the owner_land coordinator-cwd guard, fix round 1.

Real coordinator-named processes, real git, real /proc; throwaway repositories under the
pytest basetemp. Desired-behaviour tests for a BREAK or GAP are strict xfails.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _s404a_common as c  # noqa: E402

mod = c.load()
HERE = Path(__file__).resolve().parent
_unshare_ok = subprocess.run(["unshare", "-rm", "true"], capture_output=True).returncode == 0
needs_ns = pytest.mark.skipif(not _unshare_ok, reason="unprivileged user+mount namespaces unavailable")


@pytest.fixture
def base(tmp_path):
    return tmp_path


@pytest.fixture
def main(base):
    return c.make_repo(base / "main")


def run_case(base, main, cwd, **kw):
    co = c.Coord(base, cwd, **kw)
    try:
        return c.verdict(*c.check(mod, main, co.pid, co.argv))
    finally:
        co.close()


# ---- item 2 / item 3: one real process per case, default Deps -------------------------------
def test_inside_main_subdir_refused(base, main):
    assert run_case(base, main, main / "scripts") == "refused"


def test_separate_clone_ignored(base, main):
    c.git("clone", "-q", str(main), str(base / "proof"))
    assert run_case(base, main, base / "proof" / "scripts") == "ignored"


def test_plain_dir_ignored(base, main):
    (base / "plain").mkdir()
    assert run_case(base, main, base / "plain") == "ignored"


def test_linked_worktree_refused(base, main):
    c.git("worktree", "add", "-q", str(base / "wt"), cwd=main)
    assert run_case(base, main, base / "wt" / "scripts") == "refused"


def test_linked_worktree_via_symlink_refused(base, main):
    c.git("worktree", "add", "-q", str(base / "wt"), cwd=main)
    (base / "link").symlink_to(base / "wt", target_is_directory=True)
    assert run_case(base, main, base / "link" / "scripts") == "refused"


def test_cwd_in_main_dotgit_refused(base, main):
    assert run_case(base, main, main / ".git" / "refs") == "refused"


def test_gitfile_pointing_at_main_refused(base, main):
    d = base / "gf"; d.mkdir()
    (d / ".git").write_text(f"gitdir: {main / '.git'}\n")
    assert run_case(base, main, d) == "refused"


def test_garbage_gitfile_blocks(base, main):
    d = base / "bad"; d.mkdir(); (d / ".git").write_text("garbage\n")
    assert run_case(base, main, d) == "unknown"


def test_gitfile_to_missing_dir_blocks(base, main):
    d = base / "bad2"; d.mkdir(); (d / ".git").write_text("gitdir: /nonexistent-s404a\n")
    assert run_case(base, main, d) == "unknown"


def test_pruned_linked_worktree_blocks(base, main):
    c.git("worktree", "add", "-q", str(base / "wt"), cwd=main)
    shutil.rmtree(main / ".git" / "worktrees" / "wt")
    assert run_case(base, main, base / "wt" / "scripts") == "unknown"


def test_bare_repo_ignored(base, main):
    c.git("init", "-q", "--bare", str(base / "bare.git"))
    assert run_case(base, main, base / "bare.git") == "ignored"


def test_bare_clone_of_main_ignored(base, main):
    c.git("clone", "-q", "--bare", str(main), str(base / "mb.git"))
    assert run_case(base, main, base / "mb.git") == "ignored"


def test_submodule_of_main_refused(base, main):
    sub = c.make_repo(base / "subsrc")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(c.GITENV)
    subprocess.run(["git", "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(sub), "sm"],
                   cwd=main, env=env, check=True, capture_output=True)
    assert run_case(base, main, main / "sm" / "scripts") == "refused"


@pytest.mark.xfail(strict=True, reason="GAP: main repo with a separate git dir; a cwd inside that "
                   "git dir (shared index, index.lock) reports is-inside-work-tree=false -> ignored")
def test_cwd_in_separate_gitdir_of_main_refused(base):
    main = base / "main"
    c.git("init", "-q", "-b", "main", f"--separate-git-dir={base / 'maingit'}", str(main))
    (main / "f").write_text("x"); c.git("add", "-A", cwd=main); c.git("commit", "-q", "-m", "i", cwd=main)
    assert run_case(base, main, base / "maingit" / "refs") == "refused"


def test_deleted_cwd_blocks(base, main):
    d = base / "gone"; d.mkdir()
    co = c.Coord(base, d)
    try:
        d.rmdir()
        assert c.verdict(*c.check(mod, main, co.pid, co.argv)) == "unknown"
    finally:
        co.close()


def test_git_missing_from_path_blocks(base, main, monkeypatch):
    (base / "plain").mkdir()
    co = c.Coord(base, base / "plain")
    try:
        empty = base / "emptybin"; empty.mkdir()
        monkeypatch.setenv("PATH", str(empty))
        assert c.verdict(*c.check(mod, main, co.pid, co.argv)) == "unknown"
    finally:
        co.close()


def test_landing_shell_git_dir_is_stripped(base, main, monkeypatch):
    c.git("clone", "-q", str(main), str(base / "proof"))
    co = c.Coord(base, base / "proof")
    try:
        for k, v in (("GIT_DIR", str(main / ".git")), ("GIT_WORK_TREE", str(base / "proof")),
                     ("GIT_CEILING_DIRECTORIES", str(base))):
            monkeypatch.setenv(k, v)
        assert c.verdict(*c.check(mod, main, co.pid, co.argv)) == "ignored"
    finally:
        co.close()


def test_main_not_a_git_repo_blocks(base):
    main = base / "notrepo"; (main / "scripts").mkdir(parents=True)
    c.git("clone", "-q", str(c.make_repo(base / "other")), str(base / "proof"))
    assert run_case(base, main, base / "proof") == "unknown"


def test_exact_stderr_text_on_this_host(base):
    (base / "plain").mkdir()
    cp = subprocess.run(["git", "rev-parse", "--is-inside-work-tree", "--path-format=absolute",
                         "--git-common-dir"], cwd=base / "plain", capture_output=True,
                        env={"PATH": os.environ["PATH"], "LC_ALL": "C",
                             "GIT_DISCOVERY_ACROSS_FILESYSTEM": "1"})
    assert cp.returncode == 128
    assert cp.stderr.rstrip(b"\n") == b"fatal: not a git repository (or any of the parent directories): .git"
    assert mod.default_git_common_dir(base / "plain") is None


def test_hanging_git_does_not_hang_the_check(base, main):
    (base / "plain").mkdir()
    fake = base / "fakebin"; fake.mkdir()
    (fake / "git").write_text("#!/bin/sh\nexec sleep 60\n"); (fake / "git").chmod(0o755)
    co = c.Coord(base, base / "plain")
    code = textwrap.dedent(f"""
        import sys; sys.path.insert(0, {str(HERE)!r})
        import _s404a_common as c
        mod = c.load()
        print(c.verdict(*c.check(mod, __import__('pathlib').Path({str(main)!r}), {co.pid}, {co.argv!r})))
    """)
    env = dict(os.environ, PATH=f"{fake}:{os.environ['PATH']}")
    try:
        try:
            cp = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                                text=True, timeout=40)
        except subprocess.TimeoutExpired:
            pytest.fail("check_processes still running after 40 s (git hang)")
        assert cp.stdout.strip() == "unknown"
    finally:
        co.close()
        subprocess.run(["pkill", "-f", str(fake)], capture_output=True)


def test_cwd_moves_out_during_walk(base, main):
    """A cwd that changes mid-walk: the walk mixes two directories. Measured, not a pass/fail on intent."""
    deep = main / "scripts" / "a" / "b"; deep.mkdir(parents=True)
    out = base / "x" / "y" / "z"; out.mkdir(parents=True)
    co = c.Coord(base, deep)
    real_stat = Path.stat
    moved = []

    def stat(self, *a, **k):
        if str(self).endswith("/cwd/..") and not moved:
            co.cd(out); moved.append(1)
        return real_stat(self, *a, **k)
    try:
        with patch.object(Path, "stat", autospec=True, side_effect=stat):
            probs, ignored = c.check(mod, main, co.pid, co.argv)
        assert moved
        # Record: the process left the tree mid-walk; it is ignored, and the notice names the
        # readlink taken before the walk (inside the main tree).
        assert probs == [] and len(ignored) == 1 and str(deep) in ignored[0]
    finally:
        co.close()


def test_injected_wrapper_of_default_reader_takes_resolve_branch(base, main):
    """A wrapper around default_process_cwd is not `is` the default: it resolves the readlink
    path in the lander's namespace. Same namespace here, so the verdict is still right."""
    co = c.Coord(base, main / "scripts")
    try:
        deps = mod.Deps(processes=lambda: [(co.pid, co.argv)], self_pid=-1, env={},
                        process_cwd=lambda pid: mod.default_process_cwd(pid))
        assert c.verdict(*mod.check_processes(deps, main)) == "refused"
    finally:
        co.close()


# ---- cross-namespace: coordinator in its own namespace, lander in this one -------------------
@needs_ns
def test_private_ns_bind_whole_main_refused(base, main):
    t = base / "nsbindmain"; t.mkdir()
    v = run_case(base, main, t / "scripts", prefix=["unshare", "-rm"],
                 shell_pre=f"mount --bind {main} {t} &&")
    assert v == "refused"


@needs_ns
@pytest.mark.xfail(strict=True, reason="BREAK: coordinator in its own mount namespace with cwd in a "
                   "bind mount of a SUBFOLDER of the main tree is ignored")
def test_private_ns_bind_subfolder(base, main):
    t = base / "nsbindsub"; t.mkdir()
    v = run_case(base, main, t, prefix=["unshare", "-rm"],
                 shell_pre=f"mount --bind {main / 'scripts'} {t} &&")
    assert v == "refused", v


@needs_ns
def test_pid_and_mount_ns_inside_main_refused(base, main):
    v = run_case(base, main, main / "scripts", prefix=["unshare", "-rmpf", "--mount-proc"])
    assert v == "refused"


@needs_ns
def test_private_ns_tmpfs_over_main_subdir_refused(base, main):
    v = run_case(base, main, main / "scripts", prefix=["unshare", "-rm"],
                 shell_pre=f"mount -t tmpfs none {main / 'scripts'} &&")
    assert v == "refused"


# ---- same namespace (lander and coordinator both inside one unshare -rm) ----------------------
def ns(base, case):
    c.make_repo(base / "main")
    cp = subprocess.run(["unshare", "-rm", sys.executable, str(HERE / "ns_case.py"), str(base), case],
                        capture_output=True, text=True, timeout=60,
                        env=dict(os.environ, S404A_SCRIPT=str(c.SCRIPT)))
    line = [l for l in cp.stdout.splitlines() if l.startswith("VERDICT")]
    assert line, cp.stdout + cp.stderr
    return line[0].split(" ", 1)[1]


@needs_ns
def test_same_ns_bind_whole_main_refused(base):
    assert ns(base, "bind_whole_main_subdir") == "refused"


@needs_ns
@pytest.mark.xfail(strict=True, reason="BREAK: a bind mount of a SUBFOLDER of the main tree, in the "
                   "lander's own namespace, is ignored: inode walk leaves via the mountpoint, git sees no repo")
def test_same_ns_bind_subfolder_refused(base):
    assert ns(base, "bind_subfolder") == "refused"


@needs_ns
def test_same_ns_tmpfs_inside_main_refused(base):
    assert ns(base, "tmpfs_inside_main") == "refused"


@needs_ns
def test_same_ns_proof_clone_on_other_fs_ignored(base):
    assert ns(base, "proof_clone_on_other_fs") == "ignored"


@needs_ns
def test_same_ns_plain_dir_on_other_fs_ignored(base):
    assert ns(base, "plain_dir_on_other_fs") == "ignored"


# ---- item 4: the second check (injected readers, as in the package's own tests) ---------------
class Land:
    def __init__(self, base):
        self.repo = base / "m"; (self.repo / "scripts").mkdir(parents=True)
        (self.repo / mod.PARITY_GATE_REL).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / mod.PARITY_GATE_REL).write_text("GOVERNED_FILES = ()\n")
        self.out1, self.out2 = base / "o1", base / "o2"; self.out1.mkdir(); self.out2.mkdir()
        self.procs = [(81, ["python3", "scripts_coordinator.py"])]
        self.cwd = {81: self.out1}
        self.lines = []
        self.deps = mod.Deps(isatty=lambda: True, ask=Mock(return_value="land"), env={},
                             processes=lambda: list(self.procs),
                             process_cwd=lambda pid: self.cwd[pid],
                             git_common_dir=lambda p: None, out=self.lines.append, self_pid=-1)

    def land(self):
        import hashlib
        plan = mod.Plan("exchange", "t", [mod.Entry("notes.md", "new", None,
                                                     hashlib.sha256(b"n").hexdigest())])
        git = Mock(spec=mod.Git); git.repo = self.repo; git.head_blob.return_value = None
        git.run.side_effect = lambda *a: Mock(stdout=b"")

        def text(*args):
            if args == ("rev-parse", "HEAD"):
                raise RuntimeError("guard checks passed")
            return {("symbolic-ref", "--quiet", "--short", "HEAD"): "main",
                    ("rev-parse", "--absolute-git-dir"): str(self.repo / ".git"),
                    ("rev-parse", "--git-common-dir"): ".git",
                    ("rev-parse", "--show-toplevel"): str(self.repo),
                    ("remote",): "origin\npublic"}[args]
        git.text.side_effect = text
        try:
            return mod.land(plan, git, self.deps)
        except RuntimeError as e:
            assert str(e) == "guard checks passed"
            return "PASSED-GUARD"


def test_recheck_pid_reused_by_other_coordinator_same_cwd_passes_silently(base):
    L = Land(base)

    def ask(prompt):
        L.procs[:] = [(81, ["python3", "range_miner_coordinator.py", "--other-job"])]
        return "land"
    L.deps.ask = ask
    assert L.land() == "PASSED-GUARD"
    assert not any("range_miner_coordinator" in l for l in L.lines)   # never shown to the owner


def test_recheck_coordinator_moves_between_outside_dirs_passes_notice_after(base):
    L = Land(base)

    def ask(prompt):
        L.cwd[81] = L.out2
        return "land"
    L.deps.ask = ask
    assert L.land() == "PASSED-GUARD"
    notices = [l for l in L.lines if "ignored coordinator pid 81" in l]
    assert len(notices) == 2 and str(L.out2) in notices[1]


def test_recheck_ignored_then_unknown_refuses(base):
    L = Land(base)

    def ask(prompt):
        L.cwd[81] = L.out1 / "vanished"
        return "land"
    L.deps.ask = ask
    assert L.land() == mod.EXIT_REFUSED
    assert any("working directory unknown" in l for l in L.lines)


def test_recheck_coordinator_exits_passes(base):
    L = Land(base)

    def ask(prompt):
        L.procs[:] = []
        return "land"
    L.deps.ask = ask
    assert L.land() == "PASSED-GUARD"


def test_first_check_refusal_still_prints_notices(base):
    L = Land(base)
    L.procs.append((82, ["python3", "watcher_agent.py"]))
    assert L.land() == mod.EXIT_REFUSED
    assert any("ignored coordinator pid 81" in l for l in L.lines)
    L.deps.ask  # never asked: refusal before the prompt


# ---- item 5: label forms --------------------------------------------------------------------
@pytest.mark.parametrize("argv,exempt", [
    (["python3", "scripts_coordinator.py"], True),
    (["python3", "/x/miner/range_miner_coordinator.py", "--a"], True),
    (["python3", "-m", "miner.range_miner_coordinator"], True),
    (["/usr/bin/python3.10", "-u", "scripts_coordinator.py"], True),
    (["python3", "window_optimizer_coordinator.py"], False),
    (["python3", "watcher_agent.py"], False),
    (["python3", "coordinator_notes.txt"], None),
    (["bash", "scripts_coordinator.py"], None),   # classifier unchanged: non-python argv0 is not watched (Beta Q6 status)
])
def test_label_forms_exemption(base, argv, exempt):
    L = Land(base)
    L.procs[:] = [(81, argv)]
    probs, ignored = mod.check_processes(L.deps, L.repo)
    if exempt is None:
        assert probs == [] and ignored == []
    elif exempt:
        assert probs == [] and len(ignored) == 1
    else:
        assert len(probs) == 1 and ignored == []


# ---- added after the first mutant pass (kill M01, M16; probe a relocated linked worktree) ----
def test_deleted_cwd_inside_main_reports_unknown(base, main):
    d = main / "scripts" / "gone"; d.mkdir()
    co = c.Coord(base, d)
    try:
        d.rmdir()
        assert c.verdict(*c.check(mod, main, co.pid, co.argv)) == "unknown"
    finally:
        co.close()


@needs_ns
def test_private_ns_tmpfs_outside_ignored(base, main):
    """The cwd exists only in the coordinator's namespace; git, started on the procfs link, walks
    `..` in that mount tree. Kills M16 (git cwd = realpath of the link: chdir fails, blocks)."""
    t = base / "nstmp"; t.mkdir()
    v = run_case(base, main, t / "d", prefix=["unshare", "-rm"],
                 shell_pre=f"mount -t tmpfs none {t} && mkdir {t / 'd'} &&")
    assert v == "ignored"


@needs_ns
def test_private_ns_linked_worktree_relocated_refused(base, main):
    c.git("worktree", "add", "-q", str(base / "wt"), cwd=main)
    t = base / "nswt"; t.mkdir()
    v = run_case(base, main, t / "scripts", prefix=["unshare", "-rm"],
                 shell_pre=f"mount --bind {base / 'wt'} {t} &&")
    assert v == "refused", v
