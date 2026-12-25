"""B109 round A, item 5b: Gate 12 must not release the fleet to another run's coordinator. s704a.

Real short-lived local processes on a free port, and section 5 of the real gate12_launch.sh with stand-ins for
ss, ssh, pkill, sleep and the release script. No fleet, no network, nothing outside the test's folder.

The launcher part is the owner's ruling of 2026-12-22 on P5: no release, no pkill and exit 1 when the port is
not this WATCHER's or WATCHER has ended, and an exact port. The two test_fault_ tests are the faults on main.
ROUND_A_LAUNCHER=<another gate12_launch.sh> runs the same tests on that file (the base, for the red result)."""
import hashlib
import os
import re
import signal
import socket
import subprocess
import sys
import textwrap
import time
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WITNESS = REPO / "scripts" / "gate12_coordinator_witness.py"
LAUNCHER = Path(os.environ.get("ROUND_A_LAUNCHER", REPO / "gate12_launch.sh"))
LISTEN = ("import socket,sys,time\ns=socket.socket()\ns.bind(('127.0.0.1',int(sys.argv[1])))\ns.listen()\n"
          "print('up',flush=True)\ntime.sleep(60)\n")
# a stand-in WATCHER: starts its child in a new session, as _run_step_streaming does
PARENT = ("import subprocess,sys,time\n"
          "p=subprocess.Popen([sys.executable,'-c',sys.argv[2],sys.argv[1]],start_new_session=True)\n"
          "print(p.pid,flush=True)\ntime.sleep(60)\n")
# the same with one process more between them
MIDDLE = "import subprocess,sys\nsubprocess.run([sys.executable,'-c',%r,sys.argv[1]])\n" % LISTEN


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def procs():
    started, pids = [], []

    def start(*args):
        p = subprocess.Popen([sys.executable, "-c", *map(str, args)], stdout=subprocess.PIPE, text=True)
        started.append(p)
        return p
    start.also = pids
    yield start
    for p in started:
        p.kill()
        p.wait()
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGKILL)      # the stand-in's child leads its own session
        except ProcessLookupError:
            pass


def watcher_with_child(procs, port, child):
    w = procs(PARENT, port, child)
    procs.also.append(int(w.stdout.readline()))
    return w


def witness(source, watcher, port, wait=5, path=None):
    env = {**os.environ, **({"PATH": f"{path}:{os.environ['PATH']}"} if path else {})}
    out = subprocess.run([sys.executable, "-c", source, "--watcher-pid", str(watcher), "--port", str(port),
                          "--wait-seconds", str(wait)], capture_output=True, text=True, env=env, timeout=50)
    assert out.stdout.startswith("COORDINATOR WITNESS"), out
    return out.returncode, out.stdout


def fake_ss(tmp, line, before=""):
    """An `ss` that prints `line`. `before`: shell lines it runs first; $N is the number of this call."""
    d = tmp / "bin"
    d.mkdir(exist_ok=True)
    (d / "ss").write_text(f"#!/bin/sh\necho x >> '{d}/n'; N=$(wc -l < '{d}/n')\n{before}\ncat <<'X'\n{line}\nX\n")
    (d / "ss").chmod(0o755)
    return d


def g_own_grandchild_passes(source, procs, tmp):
    port = free_port()
    w = watcher_with_child(procs, port, MIDDLE)
    code, text = witness(source, w.pid, port, wait=4)
    assert code == 0 and "PASS" in text, text


def g_foreign_listener_fails(source, procs, tmp):
    """WATCHER lives and does not listen; another process has the port."""
    port = free_port()
    f = procs(LISTEN, port)
    assert f.stdout.readline() == "up\n"
    w = procs("import time; time.sleep(60)")
    code, text = witness(source, w.pid, port, wait=1)
    assert code == 11 and str(f.pid) in text, text


def g_ended_watcher_fails_at_once(source, procs, tmp):
    """The refused WATCHER (exit 3) has ended, and its parent has not collected it yet."""
    port = free_port()
    assert procs(LISTEN, port).stdout.readline() == "up\n"
    w = procs("import sys; sys.exit(3)")
    while Path(f"/proc/{w.pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z":
        time.sleep(0.02)
    t = time.monotonic()
    code, text = witness(source, w.pid, port, wait=4)
    assert code == 10 and str(w.pid) in text and time.monotonic() - t < 3, text


def g_nobody_listens(source, procs, tmp):
    w = procs("import time; time.sleep(60)")
    assert witness(source, w.pid, free_port(), wait=1)[0] == 13


def g_port_is_exact(source, procs, tmp):
    """5700 is not 57000, 15700 or a peer's port."""
    w = procs("import time; time.sleep(60)")
    lines = "\n".join(f'LISTEN 0 5 {a} {b} users:(("python3",pid={w.pid},fd=3))' for a, b in (
        ("0.0.0.0:57000", "0.0.0.0:*"), ("[::]:15700", "[::]:*"), ("0.0.0.0:22", "0.0.0.0:5700")))
    assert witness(source, w.pid, 5700, wait=0, path=fake_ss(tmp, lines))[0] == 13
    ours = f'LISTEN 0 5 [::]:5700 [::]:* users:(("python3",pid={w.pid},fd=3))'
    assert witness(source, w.pid, 5700, wait=0, path=fake_ss(tmp, ours))[0] == 0


def g_unreadable_owner_fails(source, procs, tmp):
    w = procs("import time; time.sleep(60)")
    t = time.monotonic()
    code, _ = witness(source, w.pid, 5700, wait=4, path=fake_ss(tmp, "LISTEN 0 5 0.0.0.0:5700 0.0.0.0:*"))
    assert code == 12 and time.monotonic() - t < 3


def g_one_foreign_holder_is_enough(source, procs, tmp):
    """Two sockets on the port, one of them another run's."""
    w, f = (procs("import time; time.sleep(60)") for _ in "ab")
    lines = "\n".join(f'LISTEN 0 5 {a}:5700 *:* users:(("p",pid={p.pid},fd=3))'
                      for a, p in (("0.0.0.0", w), ("[::]", f)))
    assert witness(source, w.pid, 5700, wait=0, path=fake_ss(tmp, lines))[0] == 11


# the four witness faults that s721a planted and no test caught (fix round 1, s727a)
def g_it_looks_twice(source, procs, tmp):
    """The port changes hands right after the first look: the second one sees it."""
    w, f = (procs("import time; time.sleep(60)") for _ in "ab")
    path = fake_ss(tmp, held_by(f.pid), f"if [ $N -eq 1 ]; then echo '{held_by(w.pid)}'; exit 0; fi")
    code, text = witness(source, w.pid, 5700, wait=0, path=path)
    assert code == 11 and str(f.pid) in text, text


def g_watcher_ends_during_the_last_look(source, procs, tmp):
    """WATCHER ends while the second look asks who has the port."""
    w = procs("import time; time.sleep(60)")
    path = fake_ss(tmp, held_by(w.pid), f"if [ $N -eq 2 ]; then kill -9 {w.pid}; "
                                        f"while ! grep -q ') Z' /proc/{w.pid}/stat; do :; done; fi")
    assert witness(source, w.pid, 5700, wait=0, path=path)[0] == 10
    assert (path / "n").read_text().count("x") == 2


def g_a_pid_used_again_is_not_watcher(source, procs, tmp):
    """WATCHER ended and its pid went to another process, which has the port: same pid, another start time. Pids
    cannot be reused on demand, so the reader of /proc is told the later start time after its first answer."""
    w = procs("import time; time.sleep(60)")
    path = fake_ss(tmp, held_by(w.pid))
    later = ("real, asked = process, []\n\n\ndef process(pid):\n    p = real(pid)\n    asked.append(pid)\n"
             "    return p if len(asked) == 1 else (p[0], p[1], str(int(p[2]) + 1))\n\n\n")
    assert source.count(MAIN) == 1
    assert witness(source, w.pid, 5700, wait=0, path=path)[0] == 0      # control: the same process still
    assert witness(source.replace(MAIN, later + MAIN), w.pid, 5700, wait=0, path=path)[0] == 10


def g_a_failed_ss_is_not_nobody(source, procs, tmp):
    """`ss` fails and prints nothing: the owner cannot be read (12), which is not that nobody listens (13)."""
    w = procs("import time; time.sleep(60)")
    code, text = witness(source, w.pid, 5700, wait=0, path=fake_ss(tmp, "", "echo broken >&2; exit 1"))
    assert code == 12 and "broken" in text, text


MAIN = 'if __name__ == "__main__":'
GATES = {k: v for k, v in list(globals().items()) if k.startswith("g_")}
MUTANTS = [
    ("g_own_grandchild_passes", "        pid = p[1]\n", "        return p[1] == ancestor\n"),
    ("g_foreign_listener_fails", "if not descends(p, watcher)]", "if False]"),
    ("g_ended_watcher_fails_at_once", 'p[0] not in "ZX"', "True"),
    ("g_nobody_listens", "    if not pids:\n", "    if False:\n"),
    ("g_port_is_exact", 'fields[3].rpartition(":")[2] != str(port)', "str(port) not in line"),
    ("g_unreadable_owner_fails", "        if not found:\n", "        if False:\n"),
    ("g_one_foreign_holder_is_enough", "    if others:\n", "    if len(others) == len(pids):\n"),
    ("g_it_looks_twice", "if code == OURS:  # again", "if False:  # again"),
    ("g_watcher_ends_during_the_last_look",
     '    if not alive(watcher, started):\n        return WATCHER_ENDED, f"WATCHER pid {watcher} has ended"\n    return OURS', "    return OURS"),
    ("g_a_pid_used_again_is_not_watcher", 'p[0] not in "ZX" and p[2] == started', 'p[0] not in "ZX"'),
    ("g_a_failed_ss_is_not_nobody", "    if out.returncode != 0:", "    if False:"),
]


@pytest.mark.parametrize("gate", sorted(GATES))
def test_gate(gate, procs, tmp_path):
    GATES[gate](WITNESS.read_text(), procs, tmp_path)


@pytest.mark.parametrize("gate,anchor,replacement", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutant_is_red(gate, anchor, replacement, procs, tmp_path):
    source = WITNESS.read_text()
    assert source.count(anchor) == 1, anchor
    with pytest.raises(AssertionError):
        GATES[gate](source.replace(anchor, replacement), procs, tmp_path)


def test_every_gate_has_a_mutant():
    assert {m[0] for m in MUTANTS} == set(GATES)


# ------------------------------------------------------------------ section 5 of the launcher
def section5(tmp, procs, ss_line, watcher, text=None):
    """Runs section 5, cut from the real launcher, in `tmp`; what it called and its exit code. `watcher`: a
    pid, or the exit code of a WATCHER that this shell itself started and that has ended, as in the launcher."""
    m = re.search(r"^# -+ 5\. WAIT FOR BIND.*?(?=^# -+ 6\. LIVE VIEW)", text or LAUNCHER.read_text(), re.S | re.M)
    assert m, "section 5 not found"
    d, calls = fake_ss(tmp, ss_line), tmp / "calls"
    (tmp / "scripts").mkdir()
    (tmp / "scripts" / WITNESS.name).write_text(WITNESS.read_text())
    for name in ("ssh", "pkill", "killall"):
        (d / name).write_text(f'#!/bin/sh\necho "{name} $*" >> "{calls}"\n')
    (d / "sleep").write_text("#!/bin/sh\nexit 0\n")
    # the witness runs for real, but looks only once; what the launcher asked for is kept
    (d / "python3").write_text(textwrap.dedent(f"""\
        #!/bin/sh
        case "$*" in
          *gate12_sentinel_gate.py*) echo "release $*" >> "{calls}"; exit 0;;
          *gate12_coordinator_witness.py*) echo "$*" >> "{tmp}/witness"; set -- "$@" --wait-seconds 0;;
        esac
        exec {sys.executable} "$@"
        """))
    for f in d.iterdir():
        f.chmod(0o755)
    (tmp / "run.log").write_text("")
    sampler = procs("import time; time.sleep(60)")
    start = f"WATCHER={watcher.pid}" if hasattr(watcher, "pid") else (
        f"(exit {watcher}) & WATCHER=$!; while [ -d /proc/$WATCHER ] && ! grep -q ') Z' /proc/$WATCHER/stat; do :; done")
    head = f"RUN_NONCE=mynonce EVID={tmp}/evid LOG={tmp}/run.log SAMPLER={sampler.pid}\n{start}\n"
    out = subprocess.run(["bash", "-c", head + m.group(0)], cwd=tmp, capture_output=True, text=True, timeout=50,
                         env={**os.environ, "PATH": f"{d}:{os.environ['PATH']}"})
    evid = tmp / "evid"
    ended = False
    if out.returncode:
        try:
            ended = sampler.wait(10) is not None
        except subprocess.TimeoutExpired:
            pass
    return types.SimpleNamespace(
        rc=out.returncode, out=out.stdout, evid=evid.read_text() if evid.exists() else "", sampler_ended=ended,
        asked=(tmp / "witness").read_text() if (tmp / "witness").exists() else "",
        calls=calls.read_text().splitlines() if calls.exists() else [])


def held_by(pid, address="0.0.0.0:5700"):
    return f'LISTEN 0 5 {address} 0.0.0.0:* users:(("python3",pid={pid},fd=3))'


def refused(r):
    """P5: no release, nothing killed on any machine, exit 1, the sampler stopped, the reason in the evidence."""
    assert r.rc == 1 and r.calls == [], r
    assert r.sampler_ended and "not releasing the fleet" in r.evid and "COORDINATOR WITNESS FAIL" in r.evid, r


def s_released_to_a_foreign_coordinator(text, procs, tmp):
    """Another run's coordinator listens and this launch's WATCHER was refused (exit 3)."""
    r = section5(tmp, procs, held_by(1), 3, text)
    refused(r)
    assert "watcher exit status: 3" in r.evid, r.evid


def s_never_bound_kills_every_worker(text, procs, tmp):
    """Nobody binds. The old branch ran pkill for every range-miner worker, here and on the three rigs."""
    refused(section5(tmp, procs, "", procs("import time; time.sleep(60)"), text))


def s_foreign_while_watcher_lives(text, procs, tmp):
    refused(section5(tmp, procs, held_by(1), procs("import time; time.sleep(60)"), text))


def s_port_57000_is_not_5700(text, procs, tmp):
    """This WATCHER's own process listens on 57000, nobody on 5700."""
    w = procs("import time; time.sleep(60)")
    refused(section5(tmp, procs, held_by(w.pid, "0.0.0.0:57000"), w, text))


def s_unreadable_owner(text, procs, tmp):
    refused(section5(tmp, procs, "LISTEN 0 5 0.0.0.0:5700 0.0.0.0:*", procs("import time; time.sleep(60)"), text))


def s_own_coordinator_is_released(text, procs, tmp):
    """Control, green on the base as well: this WATCHER has the port, the fleet is released once."""
    w = procs("import time; time.sleep(60)")
    r = section5(tmp, procs, held_by(w.pid), w, text)
    assert r.rc == 0 and len(r.calls) == 1 and "--phase release --run-nonce mynonce" in r.calls[0], r
    if r.asked:
        assert f"--watcher-pid {w.pid} --port 5700 --wait-seconds 40" in r.asked, r.asked


def s_witness_hash_is_in_the_evidence(text, procs, tmp):
    """G7 of s721a: the evidence names the sha256 of the witness script that decided."""
    w = procs("import time; time.sleep(60)")
    r = section5(tmp, procs, held_by(w.pid), w, text)
    assert hashlib.sha256(WITNESS.read_bytes()).hexdigest() in r.evid, r.evid


def test_fault_released_to_a_foreign_coordinator(procs, tmp_path):
    """Fault on main, row B129 item 5."""
    s_released_to_a_foreign_coordinator(None, procs, tmp_path)


def test_fault_never_bound_kills_every_worker(procs, tmp_path):
    """Fault on main (owner 2026-12-22, P5): gate12_launch.sh:505-513."""
    s_never_bound_kills_every_worker(None, procs, tmp_path)


@pytest.mark.parametrize("case", [s_foreign_while_watcher_lives, s_port_57000_is_not_5700, s_unreadable_owner,
                                  s_own_coordinator_is_released, s_witness_hash_is_in_the_evidence],
                         ids=lambda f: f.__name__)
def test_section5(case, procs, tmp_path):
    case(None, procs, tmp_path)


PASSES = 'if [ "$WITNESS_RC" -eq 0 ]; then'
NO_KILL = '  echo "no worker was killed;'
SECTION5_MUTANTS = [
    (s_released_to_a_foreign_coordinator, PASSES, "if ss -ltn | grep -q 5700; then"),
    (s_released_to_a_foreign_coordinator, 'wait "$WATCHER"; echo', "true; echo"),
    (s_never_bound_kills_every_worker, NO_KILL, '  pkill -f "[r]ange_miner_worker"\n' + NO_KILL),
    (s_never_bound_kills_every_worker, NO_KILL, "  ssh -n michael@192.0.2.1 'pkill -f \"[r]ange_miner_worker\"'\n" + NO_KILL),
    (s_foreign_while_watcher_lives, PASSES, 'if [ "$WITNESS_RC" -ne 10 ]; then'),
    (s_foreign_while_watcher_lives, "WITNESS_RC=${PIPESTATUS[0]}", "WITNESS_RC=$?"),
    (s_port_57000_is_not_5700, PASSES, "if ss -ltn | grep -q 5700; then"),
    (s_unreadable_owner, PASSES, 'if [ "$WITNESS_RC" -eq 0 ] || [ "$WITNESS_RC" -eq 12 ]; then'),
    (s_own_coordinator_is_released, '--watcher-pid "$WATCHER"', '--watcher-pid "$SAMPLER"'),
    (s_own_coordinator_is_released, "--port 5700 --wait-seconds 40", "--port 57000 --wait-seconds 40"),
    (s_witness_hash_is_in_the_evidence, 'sha256sum "$WITNESS" 2>&1 | tee -a "$EVID"\n', ""),
]


@pytest.mark.skipif("ROUND_A_LAUNCHER" in os.environ, reason="mutants are made from the live launcher")
@pytest.mark.parametrize("case,anchor,replacement", SECTION5_MUTANTS,
                         ids=[f"{i}-{m[0].__name__}" for i, m in enumerate(SECTION5_MUTANTS)])
def test_section5_mutant_is_red(case, anchor, replacement, procs, tmp_path):
    text = LAUNCHER.read_text()
    assert text.count(anchor) == 1, anchor
    with pytest.raises(AssertionError):
        case(text.replace(anchor, replacement), procs, tmp_path)
