"""d7b recorder tests. The kernel logs are fixed, strace-format fixture evidence."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import proof_record as record


def write(root, name, contents=""):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents)
    return path


@pytest.fixture
def fixture(tmp_path):
    root, log = tmp_path / "copy", tmp_path / "log"
    root.mkdir()
    (log / "audit").mkdir(parents=True)
    return root, log


def trace(log, rows):
    write(log, "kernel.log", "\n".join(f"{pid} 1000.{stamp:06d} {body}"
                                      for stamp, (pid, body) in enumerate(rows, 1)) + "\n")


def exec_image(path):
    return f'execve("{path}", ["{path}"], 0x0 /* 0 vars */) = 0'


def audit(log, pid=20, stamp=1000000010000, parent=1, context=("proof", "BASE", "suite"),
          events=(), end=True):
    rows = [["start", *context, pid, parent, stamp, sys.executable], *events]
    if end:
        rows.append(["end", len(events)])
    write(log, f"audit/{pid}-{stamp}.jsonl", "".join(json.dumps(row) + "\n" for row in rows))


def test_live_bootstrap_direct_delayed_cached_and_data(fixture):
    root, log = fixture
    write(root, "direct.py", "sentinel = 1")
    write(root, "late.py", "sentinel = 2")
    write(root, "data.json", "{}")
    site = write(root, "custom/sitecustomize.py", 'import os\nos.environ["CUSTOM_SITE"] = "yes"\n')
    script = write(root, "probe.py", """
import importlib, mmap, os
import direct
assert importlib.import_module("direct") is direct
assert importlib.import_module("late").sentinel == 2
assert os.environ["CUSTOM_SITE"] == "yes"
with open("data.json") as original:
    assert original.read() == "{}"
fd = os.open("data.json", os.O_RDONLY)
with mmap.mmap(fd, 0, access=mmap.ACCESS_READ) as contents:
    assert contents[:] == b"{}"
os.close(fd)
exec(compile("value = 3", "hallucinated.py", "exec"))
""")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(record.HOOK), str(site.parent)]),
               D7B_SPOOL=str(log / "audit"), D7B_PROOF="proof", D7B_COPY="BASE", D7B_SUITE="suite")
    subprocess.run([sys.executable, "-B", str(script)], cwd=root, env=env, check=True)
    stream, = (log / "audit").glob("*.jsonl")
    rows = [json.loads(line) for line in stream.read_text().splitlines()]
    assert rows[0][:4] == ["start", "proof", "BASE", "suite"]
    assert rows[-1] == ["end", len(rows) - 2]
    paths = {(row[1], Path(row[2]).name) for row in rows[1:-1]}
    assert {("open", "direct.py"), ("open", "late.py"), ("open", "data.json"),
            ("mmap.__new__", "data.json"), ("compile", "hallucinated.py")} <= paths


def test_kernel_native_and_descriptor_io(fixture):
    root, log = fixture
    for name in ("module.py", "deep/data.json", "store.db", "store.db-wal", "store.db-shm", "libdemo.so"):
        write(root, name)
    trace(log, [
        (20, exec_image(sys.executable)),
        (20, f'openat(AT_FDCWD, "module.py", O_RDONLY) = 3<{root}/module.py>'),
        (20, f'openat(AT_FDCWD, "deep", O_RDONLY|O_DIRECTORY) = 4<{root}/deep>'),
        (20, f'openat2(4<{root}/deep>, "data.json", {{flags=O_RDONLY}}, 24) = 5<{root}/deep/data.json>'),
        (20, f'fchdir(4<{root}/deep>) = 0'),
        (20, f'openat(AT_FDCWD, "../store.db", O_RDWR) = 3<{root}/store.db>'),
        (20, f'openat(AT_FDCWD, "../store.db-wal", O_RDWR) = 5<{root}/store.db-wal>'),
        (20, f'openat(AT_FDCWD, "../store.db-shm", O_RDWR) = 6<{root}/store.db-shm>'),
        (20, f'mmap(NULL, 16, PROT_READ, MAP_SHARED, 6<{root}/store.db-shm>, 0) = 0x123'),
        (20, f'mmap(NULL, 16, PROT_READ, MAP_PRIVATE, 8<{root}/libdemo.so>, 0) = 0x523'),
        (20, '+++ exited with 0 +++'),
    ])
    audit(log, events=[["event", "compile", str(root / "fake.py"), str(root)]])
    paths = {"module.py", "deep/data.json", "store.db", "store.db-wal", "store.db-shm", "libdemo.so",
             "fake.py"}
    data = record.reconcile(log, root, paths, ("proof", "BASE", "suite"))
    assert data["dependencies"] == sorted(paths - {"fake.py"})


def test_live_cpu_native_and_sqlite_workload(fixture):
    root, log = fixture
    write(root, "native.txt", "native")
    source = write(root, "fixture.c", "int fixture_value(void) { return 23; }")
    subprocess.run(["cc", "-shared", "-fPIC", "-o", str(root / "fixture.so"), str(source)],
                   check=True, capture_output=True)
    script = write(root, "probe.py", """
import ctypes, os, sqlite3
assert ctypes.CDLL("./fixture.so").fixture_value() == 23
native = ctypes.CDLL(None)
fd = native.open(b"native.txt", 0)
assert os.read(fd, 6) == b"native"
os.close(fd)
db = sqlite3.connect("store.db")
db.execute("pragma journal_mode=wal")
db.execute("create table probe (id int)")
db.commit()
assert os.path.exists("store.db-shm")
assert os.path.exists("store.db-wal")
db.close()
""")
    env = dict(os.environ, PYTHONPATH=str(record.HOOK), D7B_SPOOL=str(log / "audit"))
    subprocess.run([sys.executable, "-B", str(script)], cwd=root, env=env, check=True)
    stream, = (log / "audit").glob("*.jsonl")
    frames = [json.loads(row) for row in stream.read_text().splitlines()]
    assert ["event", "sqlite3.connect", "store.db", str(root)] in frames
    assert ["event", "open", "native.txt", str(root)] not in frames


def test_traces_fork_nested_shell_and_exec(fixture):
    root, log = fixture
    write(root, "child.py")
    trace(log, [
        (20, exec_image(sys.executable)),
        (20, "clone(child_stack=NULL, flags=SIGCHLD <unfinished ...>"),
        (21, exec_image("/bin/sh")),
        (20, "<... clone resumed>) = 21"),
        (21, "vfork() = 22"),
        (22, exec_image(sys.executable)),
        (22, f'openat(AT_FDCWD, "child.py", O_RDONLY) = 3<{root}/child.py>'),
        (22, "+++ exited with 0 +++"),
        (21, "+++ exited with 0 +++"),
        (20, exec_image(sys.executable)),
        (20, "+++ exited with 0 +++"),
    ])
    audit(log, stamp=1000000002000, end=False)
    audit(log, pid=22, parent=21, stamp=1000000006500)
    audit(log, stamp=1000000011000)
    data = record.reconcile(log, root, {"child.py"}, ("proof", "BASE", "suite"))
    assert data == {"dependencies": ["child.py"], "audit_events": 0, "processes": 3, "exec_images": 4}


def test_kernel_detects_sanitized_python_child(fixture):
    root, log = fixture
    trace(log, [(20, exec_image(sys.executable)), (20, "fork() = 21"),
                (21, exec_image(sys.executable)), (21, "+++ exited with 0 +++"),
                (20, "+++ exited with 0 +++")])
    audit(log)
    with pytest.raises(record.EvidenceError, match="missing startup handshake: 21"):
        record.reconcile(log, root, set(), ("proof", "BASE", "suite"))


def test_partial_kernel_log_blocks_recorder(fixture):
    root, log = fixture
    trace(log, [(20, exec_image(sys.executable)), (20, "fork() = 21"), (20, "+++ exited with 0 +++")])
    audit(log)
    with pytest.raises(record.EvidenceError, match="incomplete kernel process tree"):
        record.reconcile(log, root, set(), ("proof", "BASE", "suite"))


def test_lost_event_blocks_recorder(fixture):
    root, log = fixture
    trace(log, [(20, exec_image(sys.executable)), (20, "+++ exited with 0 +++")])
    audit(log)
    path, = (log / "audit").glob("*.jsonl")
    path.write_text(path.read_text().replace('["end", 0]', '["end", 1]'))
    with pytest.raises(record.EvidenceError, match="event count mismatch"):
        record.reconcile(log, root, set(), ("proof", "BASE", "suite"))


def test_unknown_inherited_mmap_blocks_recorder(fixture):
    root, log = fixture
    trace(log, [(20, exec_image(sys.executable)),
                (20, "mmap(NULL, 16, PROT_READ, MAP_PRIVATE, 8, 0) = 0x523"),
                (20, "+++ exited with 0 +++")])
    audit(log)
    with pytest.raises(record.EvidenceError, match="descriptor provenance"):
        record.reconcile(log, root, set(), ("proof", "BASE", "suite"))


def test_alias_retarget_during_trace_blocks_recorder(fixture):
    root, log = fixture
    write(root, "first.py")
    write(root, "second.py")
    (root / "alias.py").symlink_to("second.py")
    trace(log, [(20, exec_image(sys.executable)),
                (20, f'openat(AT_FDCWD, "alias.py", O_RDONLY) = 3<{root}/first.py>'),
                (20, "+++ exited with 0 +++")])
    audit(log)
    with pytest.raises(record.EvidenceError, match="kernel path disagrees"):
        record.reconcile(log, root, {"first.py"}, ("proof", "BASE", "suite"))


def test_timeout_is_explicit_and_kills_session(fixture):
    root, log = fixture
    write(root, "probe.py", "import time\ntime.sleep(30)")
    outcome, _ = record.invoke(root, record.Suite("sc", "probe.py"), log / "run", 0.1,
                               {"probe.py"}, ("proof", "BASE", "suite"), recording=False)
    assert outcome.status == "timeout"


def test_concurrent_spools_are_identity_bound(fixture):
    root, log = fixture
    write(root, "probe.py", "")
    def run(copy):
        spool = log / copy
        spool.mkdir()
        env = dict(os.environ, PYTHONPATH=str(record.HOOK), D7B_SPOOL=str(spool), D7B_PROOF="proof",
                   D7B_COPY=copy, D7B_SUITE="suite")
        result = subprocess.Popen([sys.executable, "-B", "probe.py"], cwd=root, env=env)
        return result.wait(), spool
    with ThreadPoolExecutor(max_workers=2) as pool:
        for copy, (rc, spool) in zip(("BASE", "NEW"), pool.map(run, ("BASE", "NEW"))):
            assert rc == 0
            path, = spool.glob("*.jsonl")
            start = json.loads(path.read_text().splitlines()[0])
            pid = start[4]
            assert record.audit_evidence(spool, ("proof", copy, "suite"),
                                         ({pid: [(0, sys.executable)]}, {}, {pid: ""}))
            with pytest.raises(record.EvidenceError, match="identity mismatch"):
                record.audit_evidence(spool, ("proof", "other", "suite"),
                                      ({pid: [(0, sys.executable)]}, {}, {pid: ""}))


def test_publish_is_all_or_nothing_and_invocation_keyed(fixture):
    _, log = fixture
    py = record.Suite("py", "tests/test_same.py").key
    sc = record.Suite("sc", "tests/test_same.py").key
    other = record.Suite("sc", "tests/test_same.py", ("--extra",)).key
    evidence = {"status": "complete", "dependencies": []}
    metadata = {"copy": "BASE", "kind": "main-full", "package": None}
    inventory = {py: {"empty": True}, sc: {}, other: {}}
    completed = {py: (record.Outcome("empty", 0), evidence), sc: (record.Outcome("pass", 1), evidence)}
    from_evidence(log, completed)
    assert record.publish(log, metadata, inventory, completed, {}) is None
    completed[other] = (record.Outcome("pass", 2), evidence)
    from_evidence(log, completed)
    assert record.publish(log, metadata, inventory, completed, {}) == record.file_hash(log / "manifest.json")
    assert len(json.loads((log / "map.json").read_bytes())["suites"]) == 3
    assert record.publish(log, dict(metadata, copy="NEW"), inventory, completed, {}) is None

def from_evidence(log, suites):
    for key in suites:
        sub = log / record.digest(key.encode())
        for name in ("command.log", "kernel.log", "outcome.json", "audit/fixture.jsonl"):
            write(sub, name, "synthetic publication input")
        if record.Suite.from_key(key).mode == "py":
            write(sub, "pytest.xml", "<testsuites/>")


def test_script_contract_requires_all_named_failures():
    contract = {"summary": r"^total (?P<count>\d+) failed (?P<failed>\d+)$",
                "failure": r"^FAIL (?P<check>[^:]+): (?P<message>.+)$"}
    log = "FAIL gate-a: exact message\ntotal 3 failed 1\n"
    outcome = record.script_outcome(log, 1, contract)
    assert outcome == record.Outcome("red", 3, failures=(("gate-a", "exact message"),), rc=1)
    assert record.script_outcome("total 3 failed 1\n", 1, contract).status == "unparsed"


def test_named_script_battery_outcomes_retain_the_gate_names():
    battery = ("  [PASS] G-ONE (2s): ok\n  [FAIL] G-TWO: changed\n"
               "GATES 1/2  MUTANTS 1/1 detected\n--- FAIL G-TWO\nchanged\n"
               "COMPLETION SENTINEL: FAIL\n")
    outcome = record.script_outcome(battery, 1)
    assert outcome.checks == ("G-ONE", "G-TWO")
    assert outcome.failures == (("G-TWO", "changed"),)
    assert record.script_outcome(battery.replace("  [PASS] G-ONE (2s): ok\n", ""), 1).checks is None

    d1 = "[PASS] G-ONE ok\n[PASS] MUTANT example killed\n1/1 gates pass; mutants killed 1/1;\n"
    outcome = record.script_outcome(d1, 0)
    assert outcome.status == "pass"
    assert outcome.checks == ("G-ONE",)


# Syscall forms transcribed from ATTACK_s387a.md, section "Live tracing on the Kamrui".
DEVICE_OPEN = 'openat(AT_FDCWD, "/dev/null", O_RDONLY|O_CLOEXEC) = 5</dev/null<char 1:3>>'


def tmpfile_open(root, directory):
    return (f'openat(AT_FDCWD<{root}>, "{directory}", O_RDWR|O_EXCL|O_CLOEXEC|O_TMPFILE, 0600) '
            f'= 7<{directory}/#10382778 (deleted)>')


def cwd_open(root):
    return f'openat(AT_FDCWD<{root}>, ".", O_RDONLY|O_DIRECTORY|O_CLOEXEC) = 3<{root}>'


def test_fixture_device_open(fixture):
    root, log = fixture
    trace(log, [(20, exec_image(sys.executable)), (20, DEVICE_OPEN),
                (20, "+++ exited with 0 +++")])
    accesses, *_ = record.kernel_evidence(log / "kernel.log", root)
    assert accesses[-1] == ("/dev/null", "/dev/null")
    assert record.access_set(root, set(), accesses) == []


def test_fixture_tmpfile_open(fixture):
    root, log = fixture
    target = root / "directory"
    target.mkdir()
    link = root / "alias"
    link.symlink_to(target)
    row = tmpfile_open(root, link).replace(f"7<{link}/", f"7<{target}/")
    trace(log, [(20, exec_image(sys.executable)), (20, row), (20, "+++ exited with 0 +++")])
    accesses, *_ = record.kernel_evidence(log / "kernel.log", root)
    assert accesses[-1] == (str(link), str(target))
    assert record.access_set(root, {"alias"}, accesses) == ["alias"]
    trace(log, [(20, exec_image(sys.executable)), (20, row.replace("|O_TMPFILE", "")),
                (20, "+++ exited with 0 +++")])
    with pytest.raises(record.EvidenceError, match="missing kernel descriptor path"):
        record.kernel_evidence(log / "kernel.log", root)


def test_fixture_cwd_open(fixture):
    root, log = fixture
    trace(log, [(20, exec_image(sys.executable)), (20, cwd_open(root)),
                (20, "+++ exited with 0 +++")])
    accesses, *_ = record.kernel_evidence(log / "kernel.log", root)
    assert record.access_set(root, set(), accesses) == []


def test_fixture_one_test_pytest_recording(tmp_path, monkeypatch):
    root, log = tmp_path / "copy", tmp_path / "log"
    path = "tests/test_trivial.py"
    write(root, path, "def test_ok():\n    assert True\n")
    suite = record.Suite("py", path)
    real_popen = subprocess.Popen

    def fixture_strace(argv, **kwargs):
        assert argv[0] == "strace" and "-yy" in argv
        process = real_popen(argv[argv.index("--") + 1:], **kwargs)
        process.wait(timeout=30)
        pid = process.pid
        trace(log, [
            (pid, exec_image(sys.executable)), (pid, DEVICE_OPEN),
            (pid, tmpfile_open(root, log / "tmp")), (pid, cwd_open(root)),
            (pid, f'openat(AT_FDCWD, "{path}", O_RDONLY|O_CLOEXEC) = 4<{root / path}>'),
            (pid, f"+++ exited with {process.returncode} +++"),
        ])
        return process

    monkeypatch.setattr(record.subprocess, "Popen", fixture_strace)
    outcome, evidence = record.invoke(root, suite, log, 30, {path}, ("p", "BASE", suite.key),
                                      recording=True)
    assert outcome == record.Outcome("pass", 1, rc=0, checks=("tests.test_trivial.test_ok",))
    assert evidence["status"] == "complete", evidence
    assert evidence["dependencies"] == [path]


def test_listed_red_script_twin_allows_only_its_exact_failure(fixture):
    _, log = fixture
    py = record.Suite("py", "tests/test_same.py").key
    sc = record.Suite("sc", "tests/test_same.py").key
    evidence = {"status": "complete", "dependencies": []}
    metadata = {"copy": "BASE", "kind": "main-full", "package": None}
    inventory = {py: {"empty": True}, sc: {}}
    failure = (("gate", "exact"),)
    results = {py: (record.Outcome("empty", 0, rc=5), evidence),
               sc: (record.Outcome("red", 1, failures=failure, rc=1), evidence)}
    from_evidence(log, results)
    assert record.publish(log, metadata, inventory, results, {sc: [failure]})
    assert record.publish(log, metadata, inventory, results, {}) is None
