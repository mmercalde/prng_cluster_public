#!/usr/bin/env python3
"""Run a lead-selected suite list in a clone marked by lane setup at
.git/proof-lane-disposable.
"""

import argparse
from contextlib import contextmanager, nullcontext
import fcntl
from fnmatch import fnmatchcase
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import signal
import stat
import subprocess
import sys
import tempfile
import time
from urllib.parse import unquote, urlsplit


POLICY = Path(__file__).with_name("proof_lane_policy.conf")
SHARED_LOCK = Path(f"/tmp/tfm-proof-lane-{os.getuid()}.lock")
DISPOSABLE_MARKER = "proof-lane-disposable"
REMOTE_SETTINGS = (r"^(remote\..+\.(url|pushurl)|remote\.pushdefault|"
                   r"branch\..+\.(remote|pushremote)|url\..+\.(insteadof|pushinsteadof))$")
URL_REWRITES = ("insteadof", "pushinsteadof")
stop_signal = None


def digest(contents):
    return hashlib.sha256(contents).hexdigest()


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def request_stop(signum, _frame):
    global stop_signal
    stop_signal = signum


def check_stop():
    if stop_signal is not None:
        raise ValueError(f"received {signal.Signals(stop_signal).name}")


def command_env():
    env = {key: val for key, val in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null")
    return env


def suite_env(policy, tmp):
    env = {key: value for key, value in os.environ.items()
           if any(fnmatchcase(key, pattern) for pattern in policy["suite_env"])}
    env.update(TMPDIR=str(tmp), CUDA_VISIBLE_DEVICES="",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null",
               GIT_ALLOW_PROTOCOL="file")
    return env


def git(repo, *args, check=True, input_bytes=None, env=None):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        env=command_env() if env is None else env, input=input_bytes,
        stdin=subprocess.DEVNULL if input_bytes is None else None,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=check,
    )


def git_text(repo, *args):
    return git(repo, *args).stdout.decode().strip()


@contextmanager
def locked(path, *, nonblocking=False, wait_seconds=None):
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise ValueError(f"unsafe lock file: {path}")
        if wait_seconds is None:
            flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0)
            fcntl.flock(fd, flags)
        else:
            deadline = time.monotonic() + wait_seconds
            while True:
                check_stop()
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ValueError(f"shared lock wait timed out after {wait_seconds}s: {path}")
                    time.sleep(min(remaining, 0.05))
        yield fd
    finally:
        os.close(fd)


def read_suites(contents):
    suites = []
    for number, line in enumerate(contents.decode().splitlines(), 1):
        fields = shlex.split(line, comments=True)
        if not fields:
            continue
        if len(fields) < 2 or fields[0] not in ("sc", "py"):
            raise ValueError(f"suite list line {number}: expected py|sc path [args...]")
        kind, name, *args = fields
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".py":
            raise ValueError(f"suite list line {number}: expected a clone-relative Python file")
        suites.append((kind, path.as_posix(), args))
    if not suites:
        raise ValueError("empty suite list")
    return suites


def guard_seconds(policy, name, args):
    override = policy["suite_seconds"].get(name, {})
    if isinstance(override, int):
        return override
    part = "default"
    for index, arg in enumerate(args):
        if arg == "--part" and index + 1 < len(args):
            part = args[index + 1]
        elif arg.startswith("--part="):
            part = arg.split("=", 1)[1]
    return override.get(part, override.get("default", policy["default_seconds"]))


def valid_seconds(value):
    if type(value) is not int or not 1 <= value <= sys.maxsize:
        raise ValueError("timeouts, lock wait and kill grace must be positive integer seconds")
    return value


def normalize_remote(url):
    url = url.strip()
    if "://" in url:
        parsed = urlsplit(url)
        host, path = parsed.hostname, unquote(parsed.path)
        if parsed.scheme.lower() == "file" and host in (None, "localhost"):
            return path.rstrip("/").removesuffix(".git")
    else:
        scp = re.fullmatch(r"(?:[^@/:]+@)?([^/:]+):(.+)", url)
        if scp is None:
            return url.rstrip("/").removesuffix(".git")
        host, path = scp.groups()
    if not host or not path.strip("/"):
        raise ValueError("expected a repository URL with a host and path")
    host = host.rstrip(".").lower()
    path = path.strip("/")
    if host in ("github.com", "ssh.github.com"):
        host = "github.com"
        path = path.lower()
    return f"{host}/{path.removesuffix('.git')}"


def read_policy(contents):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate policy key {key!r}")
            result[key] = value
        return result

    policy = json.loads(contents, object_pairs_hook=unique_keys)
    required = {"serial_suites", "default_seconds", "suite_seconds",
                "kill_grace_seconds", "shared_lock_wait_seconds", "protected_remote_urls",
                "real_checkouts", "suite_env"}
    if not isinstance(policy, dict) or policy.keys() != required:
        raise ValueError(f"policy must contain exactly {', '.join(sorted(required))}")
    for key in ("serial_suites", "protected_remote_urls"):
        if not isinstance(policy[key], list) or any(
                not isinstance(item, str) or not item.strip() or "\x00" in item
                for item in policy[key]):
            raise ValueError(f"policy {key} must be a list of nonempty strings")
    if not policy["protected_remote_urls"]:
        raise ValueError("policy must name the protected remote URLs")
    policy["protected_remote_urls"] = {normalize_remote(url)
                                       for url in policy["protected_remote_urls"]}
    checkouts = policy["real_checkouts"]
    if not isinstance(checkouts, dict) or not checkouts or any(
            not host or host != host.lower() or
            (path is not None and (not isinstance(path, str) or "\x00" in path
                                   or not Path(path).is_absolute()))
            for host, path in checkouts.items()):
        raise ValueError("policy real_checkouts must map lowercase hostnames to absolute paths or null")
    names = policy["suite_env"]
    if not isinstance(names, list) or any(
            not isinstance(name, str) or (name != "LC_*" and
                                         not re.fullmatch(r"[A-Z_][A-Z0-9_]*", name))
            or (name.startswith("GIT_") and name not in
                ("GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL"))
            for name in names):
        raise ValueError("policy suite_env must list environment names (LC_* is allowed)")
    for key in ("default_seconds", "kill_grace_seconds", "shared_lock_wait_seconds"):
        valid_seconds(policy[key])
    overrides = policy["suite_seconds"]
    if not isinstance(overrides, dict):
        raise ValueError("policy suite_seconds must be a mapping")
    for override in overrides.values():
        if isinstance(override, dict):
            for seconds in override.values():
                valid_seconds(seconds)
        else:
            valid_seconds(override)
    return policy


def checkout_identity(policy):
    host = socket.gethostname().lower()
    if host not in policy["real_checkouts"]:
        raise ValueError(f"no real checkout policy for host {host}")
    path = policy["real_checkouts"][host]
    if path is None:
        return None
    info = Path(path).stat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"policy real checkout is not a directory: {path}")
    return info.st_dev, info.st_ino


def path_identity(path, *, follow_symlinks=True):
    info = path.stat(follow_symlinks=follow_symlinks)
    return info.st_dev, info.st_ino


def has_identity(path, identity):
    if identity is None:
        return False
    try:
        return path_identity(path) == identity
    except (FileNotFoundError, NotADirectoryError):
        return False


def remote_settings(repo, includes, *scope, pattern=REMOTE_SETTINGS):
    result = git(repo, "config", *scope, includes, "--null",
                 "--get-regexp", pattern, check=False)
    if result.returncode == 1:
        return []
    result.check_returncode()
    entries = []
    for record in result.stdout.decode().split("\0")[:-1]:
        key, _, value = record.partition("\n")
        entries.append((key, value))
    return entries


def legacy_remotes(repo):
    for kind in ("branches", "remotes"):
        directory = repo / ".git" / kind
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise ValueError(f"unsafe legacy remote directory: {directory}")
        for path in sorted(directory.rglob("*")):
            if not path.is_symlink() and path.is_dir():
                continue
            if not path.is_file():
                raise ValueError(f"unsafe legacy remote file: {path}")
            yield kind, path


def local_destination(repo, url):
    if "://" in url:
        parsed = urlsplit(url)
        if parsed.scheme.lower() != "file" or parsed.hostname not in (None, "localhost"):
            return None
        url = unquote(parsed.path)
    elif re.match(r"^[^/]+:", url):
        return None
    return repo / Path(url).expanduser()


def verify_disposable(repo, policy):
    identity = checkout_identity(policy)
    if has_identity(repo, identity):
        raise ValueError("--repo resolves to the real checkout")
    if identity is not None:
        checkout = Path(policy["real_checkouts"][socket.gethostname().lower()]).resolve(strict=True)
        repo_identity = path_identity(repo)
        if any(has_identity(parent, repo_identity) for parent in checkout.parents):
            raise ValueError("--repo contains the real checkout")
    verify_marker(repo)
    routes = []
    rewrites = {kind: [] for kind in URL_REWRITES}
    for key, value in remote_settings(repo, "--includes"):
        if key.startswith("url."):
            target, kind = key[4:].rsplit(".", 1)
            rewrites[kind].append((value, target))
            routes.extend(((key, target), (key, value)))
        else:
            routes.append((key, value))
    for kind, path in legacy_remotes(repo):
        lines = path.read_text().splitlines()
        label = str(path.relative_to(repo))
        if kind == "branches" and lines:
            routes.append((label, lines[0].split("#", 1)[0].strip()))
        elif kind == "remotes":
            routes.extend((label, line[4:].strip()) for line in lines if line.startswith("URL:"))

    def protected(url):
        if not url:
            return False
        try:
            normalized = normalize_remote(url)
        except ValueError:
            normalized = None
        if normalized in policy["protected_remote_urls"]:
            return True
        local = local_destination(repo, url)
        return local is not None and (has_identity(local, identity) or
                                      (local.name == ".git" and has_identity(local.parent, identity)))

    for label, url in routes:
        if protected(url):
            raise ValueError(f"remote source {label!r} uses a protected repository URL")
        for rules in rewrites.values():
            match = max(((prefix, target) for prefix, target in rules if url.startswith(prefix)),
                        key=lambda rule: len(rule[0]), default=None)
            if match is not None and protected(match[1] + url[len(match[0]):]):
                raise ValueError(f"remote source {label!r} resolves to a protected repository URL")
    return identity


def verify_marker(repo):
    marker = repo / ".git" / DISPOSABLE_MARKER
    if marker.is_symlink() or not marker.is_file():
        raise ValueError(f"disposable lane marker missing: .git/{DISPOSABLE_MARKER}")


def disable_routes(repo):
    worktree_config = git(repo, "config", "--local", "--includes", "--type=bool",
                          "--get", "extensions.worktreeConfig", check=False)
    if worktree_config.returncode != 1:
        worktree_config.check_returncode()
        if worktree_config.stdout.strip() == b"true":
            # git remote remove only edits the local config, so clear this scope first.
            worktree_pattern = REMOTE_SETTINGS + r"|^remote\..+\..+$"
            worktree_keys = {key for key, _ in remote_settings(
                repo, "--no-includes", "--worktree", pattern=worktree_pattern)}
            for key in sorted(worktree_keys):
                git(repo, "config", "--worktree", "--unset-all", key)
    for remote in git_text(repo, "remote").splitlines():
        git(repo, "remote", "remove", remote)
    for key in sorted({key for key, _ in remote_settings(repo, "--no-includes", "--local")}):
        git(repo, "config", "--local", "--unset-all", key)
    remaining = remote_settings(repo, "--includes")
    if any(key.startswith("url.") for key, _ in remaining):
        raise ValueError("NEW still has a Git URL rewrite in included config")
    if remaining or git_text(repo, "remote"):
        raise ValueError("NEW still has a Git remote source in included config")
    for _, path in list(legacy_remotes(repo)):
        path.unlink()


def package_tree(repo, base, package, scratch):
    # The temporary repository shares objects only. Its config and index are independent.
    with tempfile.TemporaryDirectory(prefix="package-tree-", dir=scratch) as folder:
        reference = Path(folder)
        object_format = git_text(repo, "rev-parse", "--show-object-format")
        git(reference, "init", "--quiet", "--bare", "--template=", f"--object-format={object_format}")
        env = dict(command_env(), GIT_INDEX_FILE=str(reference / "package.index"),
                   GIT_OBJECT_DIRECTORY=str(repo / ".git" / "objects"))
        git(reference, "read-tree", base, env=env)
        git(reference, "apply", "--cached", "-", input_bytes=package, env=env)
        return git(reference, "write-tree", env=env).stdout.decode().strip()


class LaneStop(ValueError):
    def __init__(self, message, **fields):
        super().__init__(message)
        self.fields = fields


def prepare(repo, base, package, scratch, emit):
    if git_text(repo, "rev-parse", "--verify", "HEAD") != base:
        raise ValueError(f"{repo}: HEAD must equal the requested base {base}")
    if git_text(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"{repo}: tracked files or the index have local changes")
    if git_text(repo, "ls-files", "--", "data"):
        raise ValueError(f"{repo}: data/ must be untracked")
    if package is None:
        return base

    disable_routes(repo)
    # A path below a regular file cannot be a repository, even if it is created elsewhere.
    with tempfile.NamedTemporaryFile(prefix="push-probe-", dir=scratch) as blocker:
        target = str(Path(blocker.name) / "missing.git")
        env = dict(command_env(), GIT_TERMINAL_PROMPT="0")
        probe = git(repo, "push", "--dry-run", "--no-verify", target,
                    "HEAD:refs/heads/proof-lane-push-probe", check=False, env=env)
    emit("push_probe", rc=probe.returncode, target=target, output=probe.stdout.decode(errors="replace"))
    if probe.returncode == 0:
        raise ValueError("NEW push probe unexpectedly succeeded")

    git(repo, "apply", "--index", "-", input_bytes=package)
    if git_text(repo, "ls-files", "--", "data"):
        raise ValueError("the NEW package would track files under data/")
    tree = git_text(repo, "write-tree")
    identity = ("-c", "user.name=TFM proof lane", "-c", "user.email=proof-lane@localhost")
    candidate = git_text(repo, *identity, "commit-tree", tree, "-p", base,
                         "-m", "Local NEW proof package")
    expected = package_tree(repo, base, package, scratch)
    committed = git_text(repo, "rev-parse", f"{candidate}^{{tree}}")
    if committed != expected:
        raise LaneStop(f"NEW committed tree {committed} differs from package tree {expected}",
                       committed_tree=committed, expected_tree=expected)
    git(repo, "update-ref", "--no-deref", "HEAD", candidate, base)
    return candidate


def info_attributes_digest(repo):
    try:
        return file_digest(repo / ".git" / "info" / "attributes")
    except FileNotFoundError:
        return None


def git_state(repo):
    return {
        "head": git_text(repo, "rev-parse", "--verify", "HEAD"),
        "head_ref": (repo / ".git" / "HEAD").read_text().strip(),
        "refs": git_text(repo, "for-each-ref", "--format=%(refname) %(objectname) %(symref)").splitlines(),
        "remotes": git_text(repo, "remote").splitlines(),
        "legacy_remotes_sha256": {str(path.relative_to(repo)): file_digest(path)
                                  for _, path in legacy_remotes(repo)},
        # Ignore stat-cache refreshes while hashing staged entries and index flags.
        "index_sha256": digest(git(repo, "ls-files", "--stage", "-v", "-z").stdout),
        "local_config_sha256": file_digest(repo / ".git" / "config"),
        "info_attributes_sha256": info_attributes_digest(repo),
        "effective_local_config_sha256": digest(
            git(repo, "config", "--includes", "--null", "--list").stdout),
    }


def lane_identity(repo):
    return tuple(path_identity(path, follow_symlinks=False) for path in (repo, repo / ".git"))


def verify_lane_identity(repo, identity):
    if lane_identity(repo) != identity:
        raise ValueError("disposable lane directory identity changed")
    verify_marker(repo)


def reset_git_env(repo):
    return dict(command_env(), GIT_DIR=str(repo / ".git"),
                GIT_COMMON_DIR=str(repo / ".git"), GIT_WORK_TREE=str(repo),
                GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="core.hooksPath",
                GIT_CONFIG_VALUE_0="/dev/null")


def final_git_state(repo, prepared):
    try:
        state = git_state(repo)
        state["tracked_status"] = None
        if all(state[key] == prepared[key] for key in
               ("local_config_sha256", "effective_local_config_sha256", "info_attributes_sha256")):
            state["tracked_status"] = git(
                repo, "--no-optional-locks", "status", "--porcelain", "--untracked-files=no",
                env=reset_git_env(repo),
            ).stdout.decode().rstrip("\n")
        return state
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(head=None, remotes=None, tracked_status=None, error=error_message(exc))


def verify_mounts(repo):
    with Path("/proc/self/mountinfo").open("rb") as mountinfo:
        for line in mountinfo:
            # The fifth field is the mount point. The kernel octal-escapes whitespace and backslashes.
            encoded = line.split()[4]
            decoded = re.sub(rb"\\([0-7]{3})", lambda match: bytes([int(match[1], 8)]), encoded)
            mount = Path(os.fsdecode(decoded))
            if mount.is_relative_to(repo):
                raise LaneStop(f"mount point at or under --repo: {mount}", mount_point=str(mount))


def reset(repo, head, log, prepared, identity):
    verify_mounts(repo)
    verify_lane_identity(repo, identity)
    if file_digest(repo / ".git" / "config") != prepared["local_config_sha256"]:
        raise ValueError("lane Git state changed before reset: local_config_sha256")
    if info_attributes_digest(repo) != prepared["info_attributes_sha256"]:
        raise ValueError("lane Git state changed before reset: info_attributes_sha256")
    if (git_text(repo, "rev-parse", "--show-toplevel") != str(repo)
            or git_text(repo, "rev-parse", "--git-common-dir") != ".git"):
        raise ValueError("disposable lane Git paths changed before reset")
    config = git(repo, "config", "--includes", "--null", "--list").stdout
    if digest(config) != prepared["effective_local_config_sha256"]:
        raise ValueError("lane Git state changed before reset: effective_local_config_sha256")
    env = reset_git_env(repo)
    if git(repo, "rev-parse", "--verify", "HEAD", env=env).stdout.decode().strip() != head:
        raise ValueError("lane HEAD changed during the proof")
    data = repo / "data"
    if data.is_symlink():
        raise ValueError("refusing to empty a symlink at data/")
    data.mkdir(exist_ok=True)
    # Give rm access to read-only test output directories. find does not follow links.
    subprocess.run(["find", str(data), "-xdev", "-type", "d", "-exec", "chmod",
                    "u+rwx", "--", "{}", "+"], check=True, stdout=log, stderr=log)
    empty_data(data, log)
    if next(data.iterdir(), None) is not None:
        raise ValueError("data/ is not empty before git clean")
    for args in (
        # A plain read-tree rebuilds index entries without carrying over their flags.
        ("read-tree", "HEAD"),
        ("clean", "-ffdxq", "-e", "/data/", "-e", "/daily3*.json",
         "-e", "/schemas/field_mappings.json"),
        ("restore", "--source=HEAD", "--staged", "--worktree", "--", "."),
    ):
        result = git(repo, *args, check=False, env=env)
        log.write(result.stdout)
        result.check_returncode()


def fixture_hashes(repo, *, record_invalid=False):
    return fixture_records(repo, [*sorted(repo.glob("daily3*.json")),
                                  repo / "schemas" / "field_mappings.json"],
                           record_invalid=record_invalid)


def fixture_records(repo, fixtures, *, record_invalid=False):
    """Return fixture hashes. During a post-suite check, None means an invalid fixture."""
    hashes = {}
    for fixture in fixtures:
        if fixture.exists() or fixture.is_symlink():
            name = fixture.relative_to(repo).as_posix()
            try:
                if not fixture.resolve().is_relative_to(repo) or not fixture.is_file():
                    raise ValueError(f"excluded fixture must resolve to a file in the lane: {fixture}")
                hashes[name] = file_digest(fixture)
            except (OSError, RuntimeError, ValueError):
                if not record_invalid:
                    raise
                hashes[name] = None
    return hashes


def empty_data(data, log):
    subprocess.run(["find", str(data), "-mindepth", "1", "-maxdepth", "1",
                    "-exec", "rm", "-rf", "--one-file-system", "--", "{}", "+"],
                   check=True, stdout=log, stderr=log)


# Ask the suite's pytest version to interpret its own config formats. The search
# is bounded to directories in the lane and never loads plugins or conftest.
PYTEST_CONFIG_PROBE = """
import json
from pathlib import Path
import sys
from _pytest.config.findpaths import load_config_dict_from_file
names = ("pytest.ini", ".pytest.ini", "pyproject.toml", "tox.ini", "setup.cfg")
import pytest
if int(pytest.__version__.split(".", 1)[0]) >= 9:
    names = ("pytest.toml", ".pytest.toml", *names)
repo = Path(sys.argv[1])
for directory in Path(sys.argv[2]).parents:
    for name in names:
        path = directory / name
        if path.is_file() and path.resolve().is_relative_to(repo):
            config = load_config_dict_from_file(path)
            if config is not None:
                print(json.dumps(str(path)))
                sys.exit(0)
    if directory == repo:
        break
print("null")
"""


def pytest_config(repo, path, output, env):
    result = subprocess.run(
        [sys.executable, "-B", "-c", PYTEST_CONFIG_PROBE, str(repo), str(path)],
        cwd=output, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=True,
    )
    selected = json.loads(result.stdout)
    if selected is not None:
        return Path(selected)
    config = output / "pytest.ini"
    with config.open("xb"):
        pass
    return config


def check_fixture_changes(before, after, name, phase):
    changed = sorted(path for path in before.keys() | after.keys()
                     if path not in before or path not in after or before[path] != after[path])
    if changed:
        raise LaneStop(f"fixtures changed {phase} {name}: {', '.join(changed)}",
                       suite=name, fixtures_changed=changed)


def run_suite(repo, output, head, suite, policy, lane_fd, emit, prepared, identity,
              first_fixtures):
    kind, name, args = suite
    seconds = valid_seconds(guard_seconds(policy, name, args))
    grace = valid_seconds(policy["kill_grace_seconds"])
    serial = any(fnmatchcase(name, pattern) for pattern in policy["serial_suites"])
    if serial:
        emit("waiting_for_lock", suite=name, args=args)
    lock = locked(SHARED_LOCK, wait_seconds=policy["shared_lock_wait_seconds"]) if serial else nullcontext(None)
    with lock as shared_fd:
        check_stop()
        with (output / "reset.log").open("wb") as log:
            reset(repo, head, log, prepared, identity)
        fixtures = fixture_hashes(repo, record_invalid=first_fixtures is not None)
        if first_fixtures is None:
            first_fixtures = fixtures
        else:
            check_fixture_changes(first_fixtures, fixtures, name, "before")
        emit("fixtures", suite=name, fixture_sha256=fixtures)
        path = repo / name
        if not path.resolve().is_relative_to(repo) or not path.is_file():
            emit("suite_end", suite=name, args=args, status="ABSENT", rc=None)
            return False, first_fixtures

        tmp = output / "tmp"
        tmp.mkdir()
        operand = f"./{name}"
        env = suite_env(policy, tmp)
        config_record = {}
        if kind == "py":
            config = pytest_config(repo, path, output, env)
            config_record = {"pytest_config": str(config), "pytest_config_sha256": file_digest(config)}
            invocation = ["-m", "pytest", "-q", "-p", "no:cacheprovider",
                          f"--rootdir={repo}", "-c", str(config), f"--confcutdir={repo}",
                          f"--basetemp={output / 'pytest-tmp'}", operand, *args]
        else:
            invocation = ["-u", operand, *args]
        argv = [sys.executable, "-B", *invocation]
        fds = (lane_fd,) if shared_fd is None else (lane_fd, shared_fd)
        emit("suite_start", suite=name, argv=argv, timeout_seconds=seconds,
             kill_grace_seconds=grace, serial=serial, suite_sha256=file_digest(path),
             **config_record)
        start = time.monotonic()
        with (output / "suite.log").open("wb") as log:
            rc = execute(guard_command(argv, seconds, grace), repo, env, log, fds)
        status = "PASS" if rc == 0 else "FAILED_OR_INCOMPLETE"
        emit("suite_end", suite=name, args=args, status=status, rc=rc,
             seconds=round(time.monotonic() - start, 3), log_sha256=file_digest(output / "suite.log"),
             log=str(output / "suite.log"))
        after = fixture_hashes(repo, record_invalid=True)
        check_fixture_changes(fixtures, after, name, "after")
        return rc == 0, first_fixtures


def guard_command(argv, seconds, grace):
    return ["timeout", "--verbose", "--kill-after", f"{grace}s", f"{seconds}s", *argv]


def execute(argv, repo, env, log, fds):
    with subprocess.Popen(argv, cwd=repo, env=env, stdin=subprocess.DEVNULL, stdout=log,
                          stderr=subprocess.STDOUT, pass_fds=fds, start_new_session=True) as child:
        try:
            while True:
                check_stop()
                try:
                    rc = child.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    continue
                check_stop()
                return rc
        finally:
            # The monitored command can exit before a background child does.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def interpreter_record(suites, output, policy):
    executable = Path(sys.executable)
    version = sys.version
    pytest_version = None
    if any(kind == "py" for kind, _, _ in suites):
        probe = subprocess.run(
            [str(executable), "-B", "-c", "import pytest; print(pytest.__version__)"],
            cwd=output, env=suite_env(policy, output), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
        )
        if probe.returncode != 0 or not probe.stdout.strip():
            raise ValueError(f"pytest preflight failed for {executable}: {probe.stderr.strip()}")
        pytest_version = probe.stdout.strip()
    return {
        "interpreter_path": str(executable),
        "interpreter_path_sha256": digest(os.fsencode(executable)),
        "interpreter_sha256": file_digest(executable),
        "interpreter_version": version,
        "interpreter_version_sha256": digest(version.encode()),
        "pytest_version": pytest_version,
        "pytest_version_sha256": digest(pytest_version.encode()) if pytest_version else None,
    }


def run(options):
    repo = options.repo.resolve(strict=True)
    output = options.output.resolve()
    for path in (output, options.suites, options.policy, options.package):
        if path is not None and path.resolve().is_relative_to(repo):
            raise ValueError("suite lists, policy, package and output must be outside the lane clone")

    output.mkdir(parents=True, exist_ok=False)
    with (output / "events.jsonl").open("x", buffering=1) as events:
        def emit(event, **fields):
            print(json.dumps(dict(event=event, time=time.time(), **fields)), file=events)

        final = None
        try:
            check_stop()
            verify_mounts(repo)
            checkout = Path(__file__).resolve().parent.parent
            if (checkout.is_relative_to(repo) or repo.is_relative_to(checkout)
                    or not (repo / ".git").is_dir() or (repo / ".git").is_symlink()
                    or git_text(repo, "rev-parse", "--show-toplevel") != str(repo)
                    or git_text(repo, "rev-parse", "--git-common-dir") != ".git"):
                raise ValueError("--repo must be a separate, standalone disposable clone")
            suite_bytes = options.suites.read_bytes()
            policy_bytes = options.policy.read_bytes()
            package = options.package.read_bytes() if options.package else None
            suites = read_suites(suite_bytes)
            policy = read_policy(policy_bytes)
            main_identity = verify_disposable(repo, policy)
            interpreter = interpreter_record(suites, output, policy)
            emit("inputs", lane=options.lane, base=options.base, repo=str(repo),
                 suites_sha256=digest(suite_bytes), policy_sha256=digest(policy_bytes),
                 package_sha256=digest(package) if package is not None else None,
                 runner_sha256=file_digest(Path(__file__)), main_checkout_identity=main_identity,
                 **interpreter)

            with locked(repo / ".git" / "proof-lane.lock", nonblocking=True) as lane_fd:
                check_stop()
                head = prepare(repo, options.base, package, output, emit)
                identity = lane_identity(repo)
                prepared = git_state(repo)
                emit("ready", **prepared)
                passed = 0
                first_fixtures = None
                try:
                    for number, suite in enumerate(suites, 1):
                        directory = output / f"{number:04d}"
                        directory.mkdir()
                        succeeded, first_fixtures = run_suite(
                            repo, directory, head, suite, policy, lane_fd, emit,
                            prepared, identity, first_fixtures)
                        passed += succeeded
                    check_stop()
                finally:
                    verify_lane_identity(repo, identity)
                    final = final_git_state(repo, prepared)
                if "error" in final:
                    raise ValueError(f"cannot read final Git state: {final['error']}")
                changed = [key for key, value in prepared.items() if final[key] != value]
                if changed:
                    raise ValueError(f"lane Git state changed since prepare: {', '.join(changed)}")
                check_stop()
                emit("lane_end", passed=passed, total=len(suites))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            emit("stopped", error=error_message(exc), **getattr(exc, "fields", {}))
            raise
        finally:
            if final is not None:
                emit("final_state", **final)
    return 0 if passed == len(suites) else 1


def error_message(exc):
    if isinstance(exc, subprocess.CalledProcessError) and exc.output:
        return f"{exc}: {exc.output.decode(errors='replace').strip()}"
    return str(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", choices=("BASE", "NEW"))
    parser.add_argument("--repo", required=True, type=Path, help="disposable standalone clone")
    parser.add_argument("--base", required=True, help="full main commit ID expected at HEAD")
    parser.add_argument("--suites", required=True, type=Path, help="lines of py|sc path [args...]")
    parser.add_argument("--output", required=True, type=Path, help="new directory outside the clone")
    parser.add_argument("--policy", default=POLICY, type=Path)
    parser.add_argument("--package", type=Path, help="Git diff required for NEW")
    options = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", options.base):
        parser.error("--base must be a full Git object ID")
    if (options.lane == "NEW") != (options.package is not None):
        parser.error("--package is required for NEW and forbidden for BASE")
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, request_stop)
    try:
        return run(options)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"proof lane stopped: {error_message(exc)}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
