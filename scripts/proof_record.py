#!/usr/bin/env python3
"""Record measured proof invocations. Run scripts/proof_select_measured.py for paired proofs."""

from dataclasses import asdict, dataclass
import ast
from hashlib import sha256
import importlib.util
import json
import struct
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


VERSION = 1
HERE = Path(__file__).resolve().parent
HOOK = HERE / "proof_recorder"
TRACE_SYSCALLS = "%file,%process,mmap,fchdir,recvmsg,recvmmsg,io_uring_setup,pivot_root,mount,setns,unshare"
PATH_LITERAL = r'"(?:[^"\\]|\\.)*"'
TRACE_ROW = re.compile(r"(\d+)\s+(\d+\.\d+)\s+(.*)")
FD_PATH = re.compile(r"^-?\d+<([^<>]+)(?:<(?:char|block) \d+:\d+>)?>$")
TMPFILE_PATH = re.compile(r"^\d+<(/[^<>]*)?/#\d+ \(deleted\)>$")
COMPLETE = re.compile(r"\+\+\+ (?:exited with \d+|killed by \w+)(?: \(core dumped\))? \+\+\+")
PYTHON_NAME = re.compile(r"(?:python(?:\d+(?:\.\d+)*)?|pypy\d*)$")
BENCHING_CHECK = "tests.test_benching_switch.test_snapshot_detects_a_write"
BENCHING_ASSERTION = re.compile(
    r"(?P<message>AssertionError: git status failed in .*?)\n  \n"
    r"assert 128 == 0\n \+  where 128 = CompletedProcess\([^\n]*\)\.returncode",
    re.DOTALL,
)
BENCHING_MOUNT = re.compile(r"(?<= up to mount point )/[^\n)]*(?=\)\nStopping at filesystem boundary )")
STEP0_GATE = re.compile(
    r"(?m)^  \[(PASS |FAIL |ERROR)\] (.+?)  — (.*)"
    r"((?:\n(?!  \[(?:PASS |FAIL |ERROR)\] ).*)*)"
)
STEP0_SUMMARY = re.compile(r"(?m)^(\d+)/(\d+) passed\nCOMPLETION SENTINEL: (PASS|FAIL)\n?\Z")
BATTERY_GATE = re.compile(r"(?m)^  \[(PASS|FAIL)\] ([^\s:]+)(?: \(\d+s\))?:")


class EvidenceError(ValueError):
    """The evidence cannot authorize a narrow proof."""


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")) + "\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        result = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def put(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(canonical(value))
    temporary.replace(path)


def path_name(name):
    if (not isinstance(name, str) or not name or name.startswith("/") or "\0" in name
            or any(part in ("", ".", "..", ".git") for part in name.split("/"))):
        raise EvidenceError(f"invalid repo path {name!r}")
    return name


@dataclass(frozen=True, order=True)
class Suite:
    mode: str
    path: str
    args: tuple = ()

    def __post_init__(self):
        path_name(self.path)
        if self.mode not in ("py", "sc") or not self.path.endswith(".py"):
            raise EvidenceError(f"invalid invocation {self}")
        if not isinstance(self.args, tuple) or any(not isinstance(arg, str) or "\0" in arg
                                                   for arg in self.args):
            raise EvidenceError(f"invalid arguments for {self.path}")

    @property
    def key(self):
        return canonical([self.mode, self.path, self.args]).decode().rstrip("\n")

    @classmethod
    def from_key(cls, key):
        mode, path, args = json.loads(key)
        suite = cls(mode, path, tuple(args))
        if suite.key != key:
            raise EvidenceError(f"noncanonical invocation {key}")
        return suite


@dataclass
class Outcome:
    status: str
    count: object = None
    skipped: int = 0
    failures: tuple = ()
    rc: object = None
    checks: tuple | None = None
    skipped_checks: tuple = ()
    continuations: tuple = ()


def native_path(value):
    # strace -x uses C quotes and hex escapes for bytes outside printable ASCII.
    return os.fsdecode(ast.literal_eval("b" + value))


def fd_path(value):
    match = FD_PATH.fullmatch(value.strip())
    if match and match[1].startswith("/") and not match[1].endswith(" (deleted)"):
        return match[1]
    return None


def relative(root, path):
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return None


def resolve_access(root, observed, tracked):
    """Resolve components in filesystem order, retaining even intermediate links."""
    observed = Path(observed)
    if not observed.is_absolute():
        raise EvidenceError(f"relative access without cwd: {observed}")
    name = relative(root, observed)
    if name is None:
        target = relative(root, observed.resolve(strict=False))
        if target is not None:
            raise EvidenceError(f"external alias into proof copy: {observed}")
        return None, []
    if name.split("/")[0] == ".git":
        return None, []
    current, todo, links = root, list(Path(name).parts), []
    while todo:
        part = todo.pop(0)
        if part == "..":
            current = current.parent
            if relative(root, current) is None:
                raise EvidenceError(f"path escapes proof copy: {observed}")
            continue
        current /= part
        if current.is_symlink():
            if len(links) >= 40:
                raise EvidenceError(f"symlink loop: {observed}")
            links.append(relative(root, current))
            destination = Path(os.readlink(current))
            if destination.is_absolute():
                local = relative(root, destination)
                if local is None:
                    raise EvidenceError(f"symlink escapes proof copy: {observed}")
                current, parts = root, Path(local).parts
            else:
                current, parts = current.parent, destination.parts
            todo[:0] = parts
    target = relative(root, current)
    if target is None or target.split("/")[0] == ".git":
        raise EvidenceError(f"path resolves outside proof files: {observed}")
    names = [path for path in (name, *links) if path in tracked]
    return target, names


def access_set(root, tracked, accesses):
    deps = set()
    for observed, kernel_target in accesses:
        name, aliases = resolve_access(root, observed, tracked)
        if kernel_target is not None:
            actual = relative(root, Path(kernel_target))
            if actual and actual.split("/")[0] != ".git" and name != actual:
                raise EvidenceError(f"kernel path disagrees with snapshot: {observed} -> {kernel_target}")
            if (name in tracked or aliases) and actual != name:
                raise EvidenceError(f"tracked path changed while recording: {observed}")
        deps.update(aliases)
        if name in tracked:
            deps.add(name)
        if name and name.endswith(".pyc"):
            try:
                source = relative(root, Path(importlib.util.source_from_cache(str(root / name))))
            except ValueError:
                source = name[:-1]
            if source in tracked and (root / name).is_file():
                verify_bytecode(root / name, root / source)
                deps.add(source)
            elif kernel_target is not None and name not in tracked:
                raise EvidenceError(f"opened bytecode without verified provenance: {name}")
    return sorted(deps)


def verify_bytecode(cache, source):
    with cache.open("rb") as stream:
        header = stream.read(16)
    if len(header) != 16 or header[:4] != importlib.util.MAGIC_NUMBER:
        raise EvidenceError(f"invalid bytecode header: {cache}")
    flags = int.from_bytes(header[4:8], "little")
    info = source.stat()
    if flags == 0:
        verified = header[8:] == struct.pack("<II", int(info.st_mtime) & 0xffffffff,
                                             info.st_size & 0xffffffff)
    elif flags == 3:
        verified = header[8:] == importlib.util.source_hash(source.read_bytes())
    else:
        verified = False
    if not verified:
        raise EvidenceError(f"unverified bytecode source: {cache}")


def trace_calls(path):
    """Read timestamped -f output and reconstruct interrupted syscall lines."""
    pending = {}
    for line in path.read_text(errors="surrogateescape").splitlines():
        match = TRACE_ROW.fullmatch(line)
        if not match:
            raise EvidenceError(f"unrecognized strace line: {line[:160]}")
        pid, stamp, body = int(match[1]), int(match[2].replace(".", "")), match[3]
        if body.endswith("<unfinished ...>"):
            if pid in pending:
                raise EvidenceError(f"duplicate pending syscall for {pid}")
            pending[pid] = stamp, body.removesuffix("<unfinished ...>").rstrip()
        elif body.startswith("<... "):
            resumed = re.match(r"<\.\.\. (\w+) resumed>\s*(.*)", body)
            began, prior = pending.pop(pid, (None, ""))
            if not resumed or not prior.startswith(resumed[1] + "("):
                raise EvidenceError(f"unmatched resumed syscall for {pid}")
            yield pid, began, prior + resumed[2]
        else:
            yield pid, stamp, body
    if pending:
        raise EvidenceError("partial trace: unfinished syscall")


def kernel_evidence(path, root):
    # Child rows may precede a resumed clone in strace's interleaved output.
    rows = sorted(trace_calls(path), key=lambda row: row[1])
    parents, exits, execs = {}, {}, {}
    for pid, stamp, body in rows:
        child = re.match(r"(?:clone3?|vfork|fork)\(.*\)\s+=\s+(\d+)", body)
        if child:
            if "CLONE_UNTRACED" in body or int(child[1]) in parents:
                raise EvidenceError("unaccounted clone or reused process ID")
            if "CLONE_FS" in body:
                # Track shared cwd as a single object across threads.
                shared_cwd = True
            else:
                shared_cwd = False
            parents[int(child[1])] = (pid, shared_cwd)
        if COMPLETE.fullmatch(body):
            if pid in exits:
                raise EvidenceError("duplicate process exit")
            exits[pid] = body
    pids = {row[0] for row in rows}
    roots = pids - parents.keys()
    if len(roots) != 1 or (pids | parents.keys()) != exits.keys():
        raise EvidenceError("incomplete kernel process tree")
    cwd = {roots.pop(): [str(root)]}
    accesses = []
    mutations = []
    process_paths = {}

    for pid, stamp, body in rows:
        if pid not in cwd:
            raise EvidenceError("unaccounted child cwd")
        if COMPLETE.fullmatch(body) or body.startswith("--- "):
            continue
        call = re.match(r"(\w+)\((.*)\)\s+=\s+(.*)", body)
        if not call:
            raise EvidenceError(f"incomplete syscall for {pid}: {body[:120]}")
        op, args, result = call.groups()
        success = not result.startswith(("-1 ", "?"))
        if op in {"clone", "clone3", "vfork", "fork"} and success and result.strip().isdigit():
            child = int(result)
            if child in parents:
                cwd[child] = cwd[pid] if parents[child][1] else cwd[pid].copy()
        if op in {"chroot", "pivot_root", "mount", "setns", "unshare", "io_uring_setup", "open_by_handle_at"}:
            if success:
                raise EvidenceError(f"unsupported recording namespace or file API: {op}")
        if op in {"recvmsg", "recvmmsg"} and success and "SCM_RIGHTS" in args:
            raise EvidenceError("received descriptor has no open provenance")
        if op == "mmap":
            parts = args.split(", ", 5)
            if success and len(parts) == 6 and "MAP_ANON" not in parts[3] and parts[4] != "-1":
                mapped = fd_path(parts[4])
                if mapped is None:
                    raise EvidenceError("file-backed mmap without descriptor provenance")
                accesses.append((mapped, mapped))
            elif success and len(parts) != 6:
                raise EvidenceError("malformed mmap evidence")
            continue
        if op == "fchdir" and success:
            destination = fd_path(args)
            if destination is None:
                raise EvidenceError("fchdir without descriptor provenance")
            cwd[pid][0] = destination
            continue
        if op == "fchdir":
            continue
        if op not in {"open", "openat", "openat2", "creat", "execve", "execveat", "chdir",
                      "rename", "renameat", "renameat2", "unlink", "unlinkat", "rmdir",
                      "symlink", "symlinkat", "link", "linkat"}:
            continue
        match = re.search(PATH_LITERAL, args)
        if not match:
            raise EvidenceError(f"path missing in {op}")
        value = native_path(match[0])
        prefix = args[:match.start()].removesuffix(", ")
        if not value and op == "execveat" and "AT_EMPTY_PATH" in args:
            value = fd_path(prefix)
        if not value:
            if success:
                raise EvidenceError(f"{op}: empty path lacks descriptor provenance")
            continue
        if not value.startswith("/"):
            base = cwd[pid][0]
            if prefix and prefix != "AT_FDCWD":
                base = fd_path(prefix)
                if base is None and prefix.startswith("AT_FDCWD<") and prefix.endswith(">"):
                    base = prefix[len("AT_FDCWD<"):-1]
                if base is None or not base.startswith("/"):
                    raise EvidenceError(f"{op}: unresolved directory descriptor {prefix}")
            value = os.path.join(base, value)
        if op == "chdir":
            if success:
                cwd[pid][0] = str(Path(value).resolve())
            continue
        if op in {"rename", "renameat", "renameat2", "unlink", "unlinkat", "rmdir",
                  "symlink", "symlinkat", "link", "linkat"}:
            if success:
                mutations.append((op, value, args[match.end():], cwd[pid][0]))
            continue
        if op in {"execve", "execveat"} and success:
            process_paths[pid] = value
            execs.setdefault(pid, []).append((stamp, value))
        target = None
        if success and op in {"open", "openat", "openat2", "creat"}:
            target = fd_path(result)
            # An anonymous tmpfile has no snapshot name. The path argument
            # names its containing directory, which still has provenance.
            if op in {"open", "openat", "openat2"} and re.search(
                    r"(?<=[|= ,])O_TMPFILE(?=[|, }]|$)", args[match.end():]):
                anonymous = TMPFILE_PATH.fullmatch(result)
                if anonymous:
                    target = anonymous[1] or "/"
            if target is None and not re.match(r"\d+<(?:pipe|socket|anon_inode|memfd):", result):
                raise EvidenceError(f"{op}: missing kernel descriptor path: {value}")
        accesses.append((value, target))
    if not process_paths:
        raise EvidenceError("trace has no successful exec")
    return accesses, execs, parents, exits, mutations


def python_image(path):
    candidate = Path(path)
    if PYTHON_NAME.fullmatch(candidate.name) or PYTHON_NAME.fullmatch(candidate.resolve().name):
        return True
    if candidate.is_file():
        try:
            with candidate.open("rb") as stream:
                line = stream.read(256).split(b"\n", 1)[0]
        except OSError as exc:
            raise EvidenceError(f"cannot identify executable image {path}") from exc
        if line.startswith(b"#!"):
            return any(PYTHON_NAME.fullmatch(Path(os.fsdecode(word)).name)
                       for word in line[2:].split())
    return False


def audit_evidence(spool, context, trace):
    execs, parents, exits = trace
    starts = {}
    events = []
    for path in sorted(spool.glob("*.jsonl")):
        data = path.read_bytes()
        if not data.endswith(b"\n"):
            raise EvidenceError("truncated audit frame")
        frames = [json.loads(row) for row in data.splitlines()]
        start, *body = frames
        if len(start) != 8 or start[0] != "start" or tuple(start[1:4]) != context:
            raise EvidenceError("audit startup identity mismatch")
        pid, ppid, stamp, executable = start[4:]
        if path.name != f"{pid}-{stamp}.jsonl" or pid not in exits:
            raise EvidenceError(f"untraced audit process {pid}")
        if pid in parents and parents[pid][0] != ppid:
            raise EvidenceError(f"audit parent mismatch for {pid}")
        ended = bool(body and body[-1][0] == "end")
        if ended and body.pop() != ["end", len(body)]:
            raise EvidenceError(f"audit event count mismatch for {pid}")
        for frame in body:
            if len(frame) != 4 or frame[0] != "event":
                raise EvidenceError("invalid audit frame")
            events.append(tuple(frame[1:]))
        starts.setdefault(pid, []).append((stamp // 1000, ended, executable))

    for pid in exits:
        images = execs.get(pid, [])
        registrations = sorted(starts.get(pid, []))
        boundaries = [stamp for stamp, _ in images]
        for index, (stamp, image) in enumerate(images):
            upper = boundaries[index + 1] if index + 1 < len(images) else float("inf")
            registrations_here = [row for row in registrations if stamp <= row[0] < upper]
            if python_image(image) and len(registrations_here) != 1:
                raise EvidenceError(f"Python exec image missing startup handshake: {pid} {image}")
            if len(registrations_here) > 1:
                raise EvidenceError(f"duplicate startup handshake: {pid} {image}")
        if pid in parents and not images and not registrations:
            # Native threads/forks do not install a Python hook. The kernel
            # tree is authoritative for their opens and executable transitions.
            continue
        for stamp, ended, _ in registrations:
            if not ended and not any(boundary > stamp for boundary in boundaries):
                raise EvidenceError(f"audit stream has no completion frame: {pid}")
    if not starts:
        raise EvidenceError("missing primary audit handshake")
    return events


def configured_script_outcome(output, rc, contract):
    summary = list(re.finditer(contract["summary"], output, re.MULTILINE))
    if len(summary) != 1:
        return Outcome("unparsed", rc=rc)
    groups = summary[0].groupdict()
    count, failed, skipped = (int(groups.get(key) or "0") for key in ("count", "failed", "skipped"))
    failures = tuple(sorted((match["check"], match["message"]) for match in
                            re.finditer(contract["failure"], output, re.MULTILINE)))
    if (not 0 <= failed + skipped <= count or failed != len(failures)
            or any(not name or not message for name, message in failures) or rc != bool(failed)):
        return Outcome("unparsed", rc=rc)
    return Outcome("red" if failed else "pass", count, skipped, failures, rc)


def script_outcome(output, rc, contract=None):
    if contract is not None:
        try:
            return configured_script_outcome(output, rc, contract)
        except (KeyError, ValueError):
            return Outcome("unparsed", rc=rc)
    if output.startswith("Step 0 TRSE repair suite — "):
        summary = STEP0_SUMMARY.search(output)
        if not summary:
            return Outcome("unparsed", rc=rc)
        rows = STEP0_GATE.findall(output[:summary.start()].removesuffix("\n"))
        checks = tuple(sorted(name for _, name, _, _ in rows))
        failures = tuple(sorted((name, message) for status, name, message, _ in rows
                                if status == "FAIL "))
        if (rows and len(set(checks)) == len(rows)
                and all(status != "ERROR" for status, _, _, _ in rows)
                and all(message or detail for status, _, message, detail in rows if status == "FAIL ")):
            passed, total, sentinel = summary.groups()
            if (int(total) == len(rows) and int(passed) == len(rows) - len(failures)
                    and sentinel == ("FAIL" if failures else "PASS") and rc == bool(failures)):
                continuations = tuple(sorted((name, detail) for _, name, _, detail in rows if detail))
                return Outcome("red" if failures else "pass", len(rows), failures=failures, rc=rc,
                               checks=checks, continuations=continuations)
        return Outcome("unparsed", rc=rc)
    # These formats emit both machine-checkable totals and completion markers.
    gate_summary = list(re.finditer(r"(?m)^GATES (\d+)/(\d+)\s+MUTANTS (\d+)/(\d+) detected$", output))
    sentinels = re.findall(r"(?m)^COMPLETION SENTINEL: (PASS|FAIL)$", output)
    failures = tuple(sorted(re.findall(r"(?m)^--- FAIL (\S+)\n(.*?)(?=\n--- FAIL |\nCOMPLETION SENTINEL:|\Z)",
                                       output, re.DOTALL)))
    if len(gate_summary) == len(sentinels) == 1:
        summary = gate_summary[0]
        passed, total, killed, mutants = map(int, summary.groups())
        # Unidentified mutant failures cannot be matched to recorded main reds.
        if 0 <= passed <= total and killed == mutants and len(failures) == total - passed:
            rows = BATTERY_GATE.findall(output[:summary.start()])
            names = {name for _, name in rows}
            failed_names = {name for status, name in rows if status == "FAIL"}
            checks = (tuple(sorted(names)) if len(rows) == len(names) == total
                      and failed_names == {name for name, _ in failures} else None)
            if rc == 0 and sentinels[0] == "PASS" and not failures:
                return Outcome("pass", total + mutants, rc=rc, checks=checks)
            if rc == 1 and sentinels[0] == "FAIL" and failures:
                return Outcome("red", total + mutants, failures=failures, rc=rc, checks=checks)
    if output.strip() == "todo landing check: pass against base HEAD" and rc == 0:
        return Outcome("pass", 1, rc=rc)
    d1_rows = re.findall(r"(?m)^\[(PASS|FAIL)\] (?!MUTANT )(\S+) (.*)$", output)
    # d1's named gate rows are followed by a separate completion summary.
    d1_summary = re.search(r"(?m)^(\d+)/(\d+) gates pass; mutants killed \d+/\d+;", output)
    if d1_rows and d1_summary and len(d1_rows) == int(d1_summary[2]):
        failures = tuple(sorted((name, message) for verdict, name, message in d1_rows
                                if verdict == "FAIL"))
        if len(d1_rows) - len(failures) == int(d1_summary[1]) and rc == bool(failures):
            checks = tuple(sorted(name for _, name, _ in d1_rows))
            return Outcome("red" if failures else "pass", len(d1_rows), failures=failures, rc=rc,
                           checks=checks)
    return Outcome("unparsed", rc=rc)


def pytest_failure_message(check, message):
    if check == BENCHING_CHECK:
        # Pytest appends its rewritten expression and a truncated object repr.
        # Decode the explicit assertion message from that display. The raw
        # message, including the diagnostic, remains in the JUnit artifact.
        match = BENCHING_ASSERTION.fullmatch(message)
        if match:
            return match["message"].replace("\n  ", "\n") + "\n"
    return message


def pytest_outcome(xml, rc, output=""):
    # JUnit excludes deselected cases and folds xfails into skips. Its total
    # counts executed cases. Keep the separately reported deselected count.
    try:
        case_list = ET.parse(xml).findall(".//testcase")
    except (OSError, ET.ParseError):
        return Outcome("unparsed", rc=rc)
    if any(case.find("error") is not None for case in case_list):
        return Outcome("unparsed", rc=rc)
    if rc == 5 and not case_list:
        return Outcome("empty", 0, rc=rc, checks=())
    checks, skipped_checks, failures = [], [], []
    for case in case_list:
        name = ".".join((case.get("classname", ""), case.get("name", "")))
        checks.append(name)
        if case.find("skipped") is not None:
            skipped_checks.append(name)
        for fail in case.findall("failure"):
            failures.append((name, pytest_failure_message(name, fail.get("message", ""))))
    if ((not failures and rc != 0) or (failures and rc != 1) or not case_list
            or any(not message for _, message in failures)):
        return Outcome("unparsed", rc=rc)
    deselected = re.findall(r"(\d+) deselected", output.splitlines()[-1] if output.splitlines() else "")
    count = len(case_list) + (int(deselected[0]) if deselected else 0)
    return Outcome("red" if failures else "pass", count, len(skipped_checks), tuple(sorted(failures)),
                   rc, tuple(sorted(checks)), tuple(sorted(skipped_checks)))


def command(suite, log):
    python = [sys.executable, "-B"]
    if suite.mode == "py":
        return python + ["-m", "pytest", "-q", "-p", "no:cacheprovider",
                         f"--basetemp={log / 'pytest-tmp'}", f"--junitxml={log / 'pytest.xml'}",
                         "./" + suite.path, *suite.args]
    return python + ["-u", "./" + suite.path, *suite.args]


def normalize_failures(outcome, root, pytest_temp=None, *, script_temp=None):
    """Mask the invocation roots and the path fields in the recorded diagnostics."""
    roots = {str(root): "<copy>"}
    if pytest_temp is not None:
        roots[str(pytest_temp)] = "<pytest-tmp>"
    paths = "|".join(re.escape(path) for path in sorted(roots, key=len, reverse=True))
    pattern = re.compile(r"(?<![\w./-])(?:" + paths + r")(?=$|[/\s\x22\x27,:;()\[\]])")
    undo_path = None if script_temp is None else re.compile(
        r"(?<=--undo-interrupted )" + re.escape(str(script_temp))
        + r"/step0_trse_repair_[a-z0-9_]{8}(?=/)"
    )

    def normalize(message):
        if undo_path is not None:
            message = undo_path.sub("<TMP>", message)
        return pattern.sub(lambda match: roots[match[0]], message)

    outcome.continuations = tuple((check, normalize(detail)) for check, detail in outcome.continuations)
    normalized = []
    for check, message in outcome.failures:
        message = normalize(message)
        if check == BENCHING_CHECK:
            message = BENCHING_MOUNT.sub("<mount>", message)
        normalized.append((check, message))
    outcome.failures = tuple(sorted(normalized))


def listed_signature(outcome, approved):
    """Return the recorded signature only if every failure matches its rule."""
    if outcome.status != "red" or not outcome.failures:
        return None
    continuations = dict(outcome.continuations)
    for signature in approved:
        if len(signature) == len(outcome.failures) and all(
            check == rule[0] and (
                message + continuations.get(check, "") == rule[1] if len(rule) == 2 else
                message == rule[1] or message.endswith(" " + rule[1])
            )
            for (check, message), rule in zip(outcome.failures, signature)
        ):
            return signature
    return None


def reject_link_mutations(root, mutations, tracked):
    for op, first, rest, cwd in mutations:
        candidates = [first]
        if op in {"symlink", "symlinkat", "rename", "renameat", "renameat2", "link", "linkat"}:
            match = re.search(PATH_LITERAL, rest)
            if not match:
                raise EvidenceError(f"unresolved {op} destination")
            value = native_path(match[0])
            prefix = rest[:match.start()].strip(", ")
            base = cwd if not prefix or prefix == "AT_FDCWD" else fd_path(prefix)
            if not value.startswith("/") and base is None:
                raise EvidenceError(f"unresolved {op} destination descriptor")
            candidates.append(value if value.startswith("/") else os.path.join(base, value))
        for value in candidates[1:] if op.startswith("symlink") else candidates:
            name = relative(root, Path(os.path.normpath(value)))
            if name is not None and (
                op.startswith("symlink")
                or name in tracked
                or any(path.startswith(name + "/") for path in tracked)
            ):
                raise EvidenceError(f"filesystem identity may have changed during recording: {name}")


def reconcile(log, root, tracked, context):
    accesses, execs, parents, exits, mutations = kernel_evidence(log / "kernel.log", root)
    reject_link_mutations(root, mutations, tracked)
    audit = audit_evidence(log / "audit", context, (execs, parents, exits))
    # Kernel events corroborate Python hints, and supply cwd/dirfd and native
    # opens. Audit-only hints, such as compile("...", filename), grant no paths.
    return {"dependencies": access_set(root, tracked, accesses),
            "audit_events": len(audit), "processes": len(exits),
            "exec_images": sum(map(len, execs.values()))}


def audit_only_evidence(log, root, tracked):
    # For calibration only. Relative os.open with a dirfd, native access,
    # pre-site startup, and unregistered children can be absent from this set.
    streams = sorted((log / "audit").glob("*.jsonl"))
    paths = []
    errors = []
    for stream in streams:
        try:
            for row in stream.read_bytes().splitlines():
                frame = json.loads(row)
                if frame[0] == "event" and frame[1] in {"open", "import"}:
                    _, _, observed, cwd = frame
                    if not observed.startswith("<"):
                        paths.append((os.path.join(cwd, observed), None))
        except (OSError, ValueError, IndexError) as exc:
            errors.append(str(exc))
    try:
        dependencies = access_set(root, tracked, paths)
    except (OSError, ValueError, RuntimeError) as exc:
        dependencies = []
        errors.append(str(exc))
    return {"status": "audit-calibration", "stream_count": len(streams),
            "dependencies": dependencies, "errors": errors}


def invoke(root, suite, log, timeout, tracked, context, *, recording, missing=False,
           result_contract=None):
    log.mkdir(parents=True)
    result, execution = None, {}
    suite_file = root / suite.path
    target = suite_file.resolve()
    if not target.is_relative_to(root):
        result = Outcome("unparsed")
        execution["reason"] = "suite path escapes proof copy"
    elif not suite_file.is_file():
        result = Outcome("missing" if missing else "unparsed")
    else:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=str(log / "tmp"))
        (log / "tmp").mkdir()
        cmd = command(suite, log)
        if recording:
            spool = log / "audit"
            spool.mkdir()
            env.update(dict(zip(("D7B_PROOF", "D7B_COPY", "D7B_SUITE"), context)))
            env["D7B_SPOOL"] = str(spool)
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(HOOK), env.get("PYTHONPATH"))))
            if recording is True:
                cmd = ["strace", "-f", "-ttt", "-yy", "-x", "-s", "65536",
                       "-o", str(log / "kernel.log"), "-e", "trace=" + TRACE_SYSCALLS, "--", *cmd]
        start = time.monotonic()
        with (log / "command.log").open("wb") as output:
            try:
                with subprocess.Popen(cmd, cwd=root, env=env, stdin=subprocess.DEVNULL,
                                      stdout=output, stderr=subprocess.STDOUT,
                                      start_new_session=True) as process:
                    try:
                        process.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
                        result = Outcome("timeout")
                    rc = process.returncode
            except OSError:
                result = Outcome("unparsed")
        elapsed = time.monotonic() - start
        if not result:
            output = (log / "command.log").read_text(errors="replace")
            result = (pytest_outcome(log / "pytest.xml", rc, output) if suite.mode == "py"
                      else script_outcome(output, rc, result_contract))
            if result.failures or result.continuations:
                normalize_failures(result, root, log / "pytest-tmp" if suite.mode == "py" else None,
                                   script_temp=log / "tmp" if suite.mode == "sc" else None)
        execution = {"seconds": elapsed, "argv": cmd}
    evidence = {"status": "off"}
    if recording == "audit":
        evidence = audit_only_evidence(log, root, tracked)
    if recording is True:
        try:
            if result.status in {"missing", "timeout", "unparsed"}:
                raise EvidenceError(f"invocation status {result.status}")
            evidence = {"status": "complete", **reconcile(log, root, tracked, context)}
        except (OSError, ValueError, SyntaxError, RuntimeError, TypeError) as exc:
            evidence = {"status": "ineligible", "reason": str(exc)}
    put(log / "outcome.json", {"outcome": asdict(result), "recorder": evidence, **execution})
    return result, evidence


def proof_identity(root, inventory, preserved):
    # Avoid including the scratch copy name or recording-only environment.
    environment = {key: value.replace(str(root), "<copy>")
                   for key, value in os.environ.items() if not key.startswith("D7B_")}
    environment["CUDA_VISIBLE_DEVICES"] = ""
    dependencies = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"],
                                           cwd=root, text=True)
    tracer = shutil.which("strace")
    return {
        "implementation": platform.python_implementation(),
        "python": platform.python_version(),
        "interpreter_sha256": file_hash(Path(sys.executable)),
        "environment": digest(canonical([platform.platform(), environment, dependencies])),
        "preserved": preserved,
        "inventory": digest(canonical(inventory)),
        "core": file_hash(root / "docs/PROOF_CORE_LIST.md"),
        "harness": file_hash(HERE / "proof_select_measured.py"),
        "policy": file_hash(HERE / "proof_select.py"),
        "recorder": file_hash(Path(__file__)),
        "hook": file_hash(HOOK / "sitecustomize.py"),
        "main_reds": file_hash(HERE / "proof_main_reds.json"),
        "tracer": file_hash(Path(tracer)) if tracer else None,
    }


def proof_files(folder):
    retained = {"command.log", "kernel.log", "pytest.xml", "outcome.json", "map.json"}
    return {path.relative_to(folder).as_posix(): file_hash(path)
            for path in sorted(folder.rglob("*"))
            if path.is_file() and (path.name in retained
                                   or path.parent.name == "audit" and path.suffix == ".jsonl")}


def complete_artifacts(folder, key):
    suite = folder / digest(key.encode())
    artifacts = [suite / name for name in ("command.log", "kernel.log", "outcome.json")]
    if Suite.from_key(key).mode == "py":
        artifacts.append(suite / "pytest.xml")
    return all(path.is_file() and not path.is_symlink() for path in artifacts) and any(
        path.is_file() and not path.is_symlink() for path in (suite / "audit").glob("*.jsonl")
    )


def publish(folder, metadata, inventory, results, approved_reds):
    """Keep failed or NEW maps as evidence. Return a manifest digest only for main BASE."""
    expected = {key for key in inventory}
    eligible = expected == results.keys()
    checked = {key for key, (outcome, _) in results.items()
               if (outcome.status == "pass" and bool(outcome.count)
                   or listed_signature(outcome, approved_reds.get(key, ())))}
    for key, (outcome, evidence) in results.items():
        suite = Suite.from_key(key)
        rule = inventory.get(key, {})
        counterpart = Suite("sc", suite.path, suite.args).key
        expected_empty = (suite.mode == "py" and outcome.status == "empty" and outcome.count == 0
                          and rule.get("empty") is True and counterpart in checked)
        if ((key not in checked and not expected_empty) or outcome.skipped != rule.get("skipped", 0)
                or evidence.get("status") != "complete" or not complete_artifacts(folder, key)
                or ("count" in rule and outcome.count != rule["count"])):
            eligible = False
    eligible &= (metadata["copy"] == "BASE" and metadata["kind"] == "main-full"
                 and metadata.get("package") is None)
    model = {
        "version": VERSION, "metadata": metadata, "eligible": eligible,
        "inventory": inventory,
        "suites": {key: {"outcome": asdict(outcome), "recorder": evidence}
                   for key, (outcome, evidence) in results.items()},
    }
    put(folder / "map.json", model)
    manifest = {"version": VERSION, "files": proof_files(folder)}
    put(folder / "manifest.json", manifest)
    return file_hash(folder / "manifest.json") if eligible else None
