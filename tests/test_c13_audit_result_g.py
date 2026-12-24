#!/usr/bin/env python3
"""
Self-test for item 6 lane G (Chapter 13 side). CPU only, synthetic draws only.

Plan:    docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md §3.5, §4, §5, §8 lane G.
Owner:   logs/e2e_session/OWNER_RULING_no_manual_approval_20261130.txt (Q12 = yes: requests Chapter
         13 writes during the loop are record-only through two default-off settings).
Beta R3: docs/exchange/from_beta/X-ITEM6-PLAN_R3_BETA_REVIEW.md Q2 (machine-readable result with the
         selected grade; genesis), Q3 (creation watched by a filesystem event watch, not a poll;
         --no-llm, the escalated unit case).

  --approval-requests actionable|audit_only   (default actionable = today)
  --audit-request-path ABS                    (audit_only only; must not exist)
  --result-json ABS                           (--once only; must not exist; written once)
  --loop-cycle-id ID                          (echoed in the result and the audit record)

Run:  python3 -u tests/test_c13_audit_result_g.py                 all gates
      python3 -u tests/test_c13_audit_result_g.py --only GA5       one gate (prefix match)
      python3 -u tests/test_c13_audit_result_g.py --mutants        every mutant against its gate
      G_CODE_ROOT=<tree of main 2eb65de> ... --only GA5             red-on-old

A gate fails as MISSING, INTERFACE, BEHAVIOUR or CRASH. Mutants are weakenings of the code under
test, applied in memory (never written as .py), in this process and in every Chapter 13 child the
gate starts (through this file's --launch mode). KILLED = the credited gate fails on its own tag and
the mutated text was found (hit counter > 0; for child processes the child reports the hit).

Fixtures and outputs go under G_SELFTEST_DIR (default <repo>/data/c13_audit_result_g_selftest/
<stamp>/). No .py file is written there. Draw values come from a seeded rng (synthetic). Nothing
here measures hit rate. No gate judges a seed.
"""
import contextlib
import ctypes
import hashlib
import io
import json
import os
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import time
import traceback
import types
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO = Path(__file__).resolve().parents[1]
CODE = Path(os.environ.get("G_CODE_ROOT", REPO)).resolve()
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
PY = sys.executable
BASE = Path(os.environ.get("G_BASE_ROOT", "")).resolve() if os.environ.get("G_BASE_ROOT") else None
WORK = Path(os.environ.get("G_SELFTEST_DIR",
                           REPO / "data" / "c13_audit_result_g_selftest" / time.strftime("run_%Y%m%dT%H%M%S")))
MUTANT = os.environ.get("G_MUTANT") or None
MUT_HITS = {"n": 0}


class Missing(Exception):
    pass


class Interface(Exception):
    pass


def check(cond, tag, msg=""):
    if not cond:
        raise AssertionError(f"[{tag}] {msg}")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ===================================================================== MUTANTS =============
T_ = "chapter_13_triggers.py"
O_ = "chapter_13_orchestrator.py"
MUTANTS = {
    "MG01": (T_, '        if getattr(self, "approval_requests", "actionable") == "audit_only":\n            return self._write_audit_only_request(evaluation)',
             '        if False:\n            return self._write_audit_only_request(evaluation)',
             "GA4", "audit_only is ignored by request_approval (escalated and proposal routes write pending)"),
    "MG02": (T_, '            "status": AUDIT_ONLY_STATUS,\n            "record_only": True,',
             '            "status": "pending",\n            "record_only": True,',
             "GA3", "the audit record says status pending"),
    "MG03": (T_, '            "steps_requested": self._get_steps_for_action(evaluation.action),',
             '            "steps_to_run": self._get_steps_for_action(evaluation.action),',
             "GA3", "the audit record carries the reader's steps_to_run key"),
    "MG04": (T_, '            return self._write_audit_only_request(evaluation)\n        request = {',
             '            self._write_audit_only_request(evaluation)\n        request = {',
             "GA5", "audit_only writes the record and then also the actionable request"),
    "MG05": (T_, '        sha = write_json_once(path, record)\n        self.last_request = {"mode": AUDIT_ONLY_STATUS',
             '        open(APPROVAL_REQUEST_FILE, "w").write(json.dumps(dict(record, status="pending", steps_to_run=record["steps_requested"])))\n'
             '        time.sleep(0.4)\n        os.replace(APPROVAL_REQUEST_FILE, path)\n        sha = "moved"\n'
             '        self.last_request = {"mode": AUDIT_ONLY_STATUS',
             "GA6", "v3's withdrawn design: write pending_approval.json, then move it to the audit path"),
    "MG06": (O_, '        "sealed": sg,\n        "grading_identity": identity,',
             '        "sealed": None,\n        "grading_identity": identity,',
             "GA7", "the result drops the selected sealed grade"),
    "MG07": (O_, '        "loop_cycle_id": getattr(orchestrator, "loop_cycle_id", None),',
             '        "loop_cycle_id": None,',
             "GA7", "the result is not bound to the caller's cycle id"),
    "MG08": (O_, '    if isinstance(sg, dict):\n        identity = {',
             '    if isinstance(sg, dict) and (sg.get("due_grade") or {}).get("ledger_line"):\n        identity = {',
             "GA8", "no grading identity when nothing was sealed (genesis)"),
    "MG09": (O_, '    if want != got:\n        raise ValueError(f"result payload_sha256 mismatch',
             '    if False:\n        raise ValueError(f"result payload_sha256 mismatch',
             "GA9", "the reader does not check payload_sha256"),
    "MG10": (O_, '        if os.path.lexists(args.result_json):\n            parser.error(f"--result-json already exists',
             '        if False:\n            parser.error(f"--result-json already exists',
             "GA9", "an existing --result-json is not refused before grading"),
    "MG11": (T_, '    dfd = os.open(d, os.O_RDONLY)\n    try:\n        os.fsync(dfd)',
             '    dfd = os.open(d, os.O_RDONLY)\n    try:\n        pass',
             "GA10", "the directory is not fsynced after the record is linked"),
    "MG12": (T_, '        os.link(tmp, path)\n',
             '        os.replace(tmp, path)\n',
             "GA10", "the record write overwrites an existing file"),
    "MG13": (O_, '    if args.approval_requests == "audit_only":\n        from chapter_13_triggers import check_audit_request_path\n        try:\n            check_audit_request_path(args.audit_request_path)\n        except ValueError as e:\n            parser.error(str(e))',
             '    if args.approval_requests == "audit_only":\n        from chapter_13_triggers import check_audit_request_path',
             "GA1", "audit_only without a valid path is not refused at the command line"),
    "MG14": (O_, '    parser.add_argument("--approval-requests", choices=["actionable", "audit_only"],\n                        default="actionable",',
             '    parser.add_argument("--approval-requests", choices=["actionable", "audit_only"],\n                        default="audit_only",',
             "GA2", "the default becomes audit_only"),
    "MG15": (O_, "        _req_kwargs = ({} if approval_requests == 'actionable' and audit_request_path is None\n                       and loop_cycle_id is None else",
             "        _req_kwargs = ({} if False else",
             "GA2", "the trigger manager gets new keywords on the default path"),
    "MG17": (O_, '            result["approval_request_record_only"] = dict(_tm.last_request, approval_requested=False)',
             '            pass',
             "GA5", "the cycle result does not mark an audit-only request as record-only"),
    "MG16": (T_, '        if approval_requests == "audit_only":\n            check_audit_request_path(audit_request_path)',
             '        if approval_requests == "audit_only":\n            pass',
             "GA3", "the trigger manager accepts audit_only without a valid path"),
}


def _patched_source(fname):
    path = CODE / fname
    if not path.is_file():
        raise Missing(f"{path} does not exist")
    src = path.read_text(encoding="utf-8")
    m = MUTANTS.get(MUTANT)
    if m and m[0] == fname and m[1] in src:
        MUT_HITS["n"] += 1
        src = src.replace(m[1], m[2], 1)
    return src, path


def _load(fname, modname):
    src, path = _patched_source(fname)
    mod = types.ModuleType(modname)
    mod.__file__ = str(path)
    sys.modules[modname] = mod
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


_MODS = {}


def TRG():
    if "t" not in _MODS:
        if str(CODE) not in sys.path:
            sys.path.insert(0, str(CODE))
        _MODS["t"] = _load(T_, "chapter_13_triggers")
    return _MODS["t"]


def ORC():
    if "o" not in _MODS:
        TRG()
        _MODS["o"] = _load(O_, "chapter_13_orchestrator")
    return _MODS["o"]


def PC():
    if "pc" not in _MODS:
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        import pool_contract as m
        _MODS["pc"] = m
    return _MODS["pc"]


def launch_main(argv):
    """--launch mode: run Chapter 13's main() from (possibly mutated) source; used by child
    processes of gates when a mutant is set. Reports the mutant hit count on stderr."""
    sys.path.insert(0, str(CODE))
    TRG()
    O = ORC()
    sys.argv = ["chapter_13_orchestrator.py"] + argv
    sys.stderr.write(f"G_MUTANT_HITS {MUT_HITS['n']}\n")
    sys.stderr.flush()
    return O.main()


def c13_cmd(argv, code=None):
    """argv of a real Chapter 13 child. Without a mutant: the real script of the code root. With a
    mutant: this file's --launch mode (same main(), mutated source)."""
    code = Path(code or CODE)
    if MUTANT and code == CODE:
        return [PY, "-u", str(Path(__file__).resolve()), "--launch"] + argv
    return [PY, "-u", str(code / O_)] + argv


def child_env(code=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               G_CODE_ROOT=str(code or CODE))
    if code is not None and Path(code) != CODE:
        env.pop("G_MUTANT", None)
    return env


def _note_child_hits(stderr):
    for ln in (stderr or "").splitlines():
        if ln.startswith("G_MUTANT_HITS "):
            MUT_HITS["n"] += int(ln.split()[1])


# ================================================================ inotify (ctypes) ==========
IN_MODIFY, IN_CLOSE_WRITE, IN_MOVED_TO, IN_CREATE = 0x2, 0x8, 0x80, 0x100
IN_Q_OVERFLOW, IN_ISDIR = 0x4000, 0x40000000
_libc = ctypes.CDLL("libc.so.6", use_errno=True)


class TreeWatch:
    """A Linux inotify watch on every directory under each root, set up before the child starts.
    Records every create / move-in / write event as (dir, name, mask). New directories are added
    as they appear (and scanned once). A queue overflow is an error, never a pass."""

    def __init__(self, roots):
        self.fd = _libc.inotify_init1(os.O_NONBLOCK | 0o2000000)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), "inotify_init1")
        self.wds, self.events, self.overflow = {}, [], False
        for r in roots:
            for d, _subs, _files in os.walk(r):
                self._add(d)

    def _add(self, d):
        wd = _libc.inotify_add_watch(self.fd, str(d).encode(), IN_CREATE | IN_MOVED_TO | IN_CLOSE_WRITE | IN_MODIFY)
        if wd < 0:
            raise OSError(ctypes.get_errno(), f"inotify_add_watch {d}")
        self.wds[wd] = str(d)

    def pump(self, timeout=0.02):
        new = []
        r, _, _ = select.select([self.fd], [], [], timeout)
        if not r:
            return new
        while True:
            try:
                buf = os.read(self.fd, 65536)
            except BlockingIOError:
                break
            i = 0
            while i < len(buf):
                wd, mask, _cookie, ln = struct.unpack_from("iIII", buf, i)
                name = buf[i + 16:i + 16 + ln].split(b"\0", 1)[0].decode(errors="replace")
                i += 16 + ln
                if mask & IN_Q_OVERFLOW:
                    self.overflow = True
                    continue
                d = self.wds.get(wd, "?")
                ev = (d, name, mask)
                self.events.append(ev)
                new.append(ev)
                if mask & IN_ISDIR and mask & (IN_CREATE | IN_MOVED_TO):
                    sub = os.path.join(d, name)
                    with contextlib.suppress(OSError):
                        self._add(sub)
                        for dd, _s, files in os.walk(sub):
                            for f in files:
                                ev2 = (dd, f, -1)       # found by the scan of a new directory
                                self.events.append(ev2)
                                new.append(ev2)
        return new

    def names(self):
        return [os.path.join(d, n) for d, n, _m in self.events]

    def close(self):
        os.close(self.fd)


def run_watched(cmd, cwd, roots, on_event=None, timeout=240):
    """Start the watch, then the child; pump events until the child exits; drain. on_event(ev,
    proc) may kill the child. Returns (rc, stdout, stderr, events)."""
    tw = TreeWatch(roots)
    try:
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=child_env())
        out_chunks, err_chunks = [], []
        import threading

        def _rd(stream, acc):
            for chunk in iter(lambda: stream.read(4096), b""):
                acc.append(chunk)
        th = [threading.Thread(target=_rd, args=(proc.stdout, out_chunks), daemon=True),
              threading.Thread(target=_rd, args=(proc.stderr, err_chunks), daemon=True)]
        for t in th:
            t.start()
        t0 = time.time()
        while proc.poll() is None:
            for ev in tw.pump(0.01):
                if on_event:
                    on_event(ev, proc)
            if time.time() - t0 > timeout:
                proc.kill()
        proc.wait()
        for t in th:
            t.join(10)
        for _ in range(5):
            tw.pump(0.02)
        check(not tw.overflow, "WATCH", "inotify queue overflow: the creation record is incomplete")
        stdout = b"".join(out_chunks).decode(errors="replace")
        stderr = b"".join(err_chunks).decode(errors="replace")
        _note_child_hits(stderr)
        return proc.returncode, stdout, stderr, list(tw.events)
    finally:
        tw.close()


# ================================================================== synthetic data =========
D0 = date(2000, 1, 1)
N_DAYS = 10


def dkey(day, session):
    return ((D0 + timedelta(days=day)).isoformat(), session)


def _values(seed=20261130):
    import random
    rng = random.Random(seed)
    return {dkey(d, s): rng.randrange(1000) for d in range(N_DAYS + 3) for s in ("midday", "evening")}


VAL = _values()


def pairs(d0, d1):
    out = []
    for d in range(d0, d1):
        out += [dkey(d, "evening"), dkey(d, "midday")]
    return out


def rows_of(keys):
    return [{"date": d, "session": s, "draw": VAL[(d, s)]} for (d, s) in keys]


KEYS_V1 = pairs(0, N_DAYS)
TARGET = dkey(N_DAYS, "midday")
V1, V2 = rows_of(KEYS_V1), rows_of(KEYS_V1 + [TARGET])
ARM = "g_arm"
T = {"v1": "2000-01-11T08:00:00.000000Z", "gen": "2000-01-11T09:00:00.000000Z",
     "seal": "2000-01-11T09:00:01.000000Z", "known": "2000-01-11T20:00:00.000000Z",
     "v2": "2000-01-11T21:00:00.000000Z"}


def publish(pubdir, rows, when, predecessor=None):
    pubdir.mkdir(parents=True, exist_ok=True)
    body = json.dumps(rows).encode()
    sha = sha256_bytes(body)
    stamp = when.replace("-", "").replace(":", "").replace(".", "")[:21]
    version_id = f"daily3-{stamp}Z-{sha[:12]}"
    (pubdir / f"{version_id}.json").write_bytes(body)
    ptr = {"manifest_schema_version": 1, "version_id": version_id, "filename": f"{version_id}.json",
           "sha256": sha, "size_bytes": len(body), "record_count": len(rows),
           "published_utc": when, "dataset_lineage_id": "g-selftest",
           "predecessor_sha256": predecessor,
           "first_draw": {"date": rows[0]["date"], "session": rows[0]["session"]},
           "last_draw": {"date": rows[-1]["date"], "session": rows[-1]["session"]},
           "notes": "synthetic, tests/test_c13_audit_result_g.py"}
    (pubdir / "daily3_current.json").write_text(json.dumps(ptr, indent=2))
    return sha, version_id


def fresh(name):
    d = WORK / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def stream(d, sealed=True):
    """A sealed stream under d/stream: v1, v2 (+ pointer); with sealed, one record of ARM for the
    target with its receipt (the real sealer) and the outcome-known log (the real K1 writer);
    without, an empty ledger (genesis). Returns (paths, record or None, v2 sha, v2 version id)."""
    s = d / "stream"
    s1, _ = publish(s, V1, T["v1"])
    s2, vid2 = publish(s, V2, T["v2"], s1)
    pred = s / "predictions"
    pred.mkdir(parents=True, exist_ok=True)
    P = PC()
    rec = None
    if sealed:
        v = VAL[TARGET]
        pool = [v] + [(v + 1 + j) % 1000 for j in range(19)]
        rec = P.build_pool_record(arm_id=ARM, settings={"selftest": "g"}, dataset_sha256=s1,
                                  history_rows=V1, target_date=TARGET[0], target_session=TARGET[1],
                                  pool=pool, k_requested=len(pool), generated_at_utc=T["gen"])
        P.append_sealed(pred / "sealed_pools.jsonl", [rec], _now=lambda: T["seal"])
    else:
        (pred / "sealed_pools.jsonl").write_bytes(b"")
    P.append_outcome_known(pred / "outcome_known.jsonl", KEYS_V1 + [TARGET], T["known"],
                           source="practice:g", run_id="fixture")
    paths = {"pointer": s / "daily3_current.json", "ledger": pred / "sealed_pools.jsonl",
             "grades": pred / "pool_grades.jsonl", "known": pred / "outcome_known.jsonl"}
    return paths, rec, s2, vid2


def policies(d, fire=True):
    p = d / "policies.json"
    p.write_text(json.dumps({"retrain_triggers": {"retrain_after_n_draws": 0 if fire else 10 ** 6}}))
    return p


def sealed_argv(paths, pol):
    return ["--once", "--no-llm", "--policies", str(pol), "--pool-source", "sealed",
            "--dataset-pointer", str(paths["pointer"]), "--sealed-arm", ARM,
            "--sealed-ledger", str(paths["ledger"]), "--pool-grades", str(paths["grades"]),
            "--outcome-known-log", str(paths["known"])]


def tree_sha(d):
    return {str(p.relative_to(d)): sha256_bytes(p.read_bytes()) for p in sorted(Path(d).rglob("*")) if p.is_file()}


def pending_files(root):
    return [str(p) for p in Path(root).rglob("pending_approval.json")]


def any_pending_status(root):
    """Every JSON file under root whose top-level status is 'pending'."""
    hits = []
    for p in Path(root).rglob("*"):
        if p.is_file():
            with contextlib.suppress(Exception):
                o = json.loads(p.read_bytes())
                if isinstance(o, dict) and o.get("status") == "pending":
                    hits.append(str(p))
    return hits


# ======================================================================= GATES ==============
def _run(argv, cwd, code=None, timeout=240):
    p = subprocess.run(c13_cmd(argv, code), cwd=str(cwd), capture_output=True, text=True,
                       env=child_env(code), timeout=timeout)
    _note_child_hits(p.stderr)
    return p


def test_GA1_cli_rules():
    """--help lists the four settings; each misuse is refused at the command line (exit 2, the
    rule named on stderr) before anything is written in the cwd or the stream."""
    h = _run(["--help"], CODE)
    for f in ("--approval-requests", "--audit-request-path", "--result-json", "--loop-cycle-id"):
        check(f in h.stdout, "GA1", f"--help lists no {f}")
    d = fresh("ga1")
    paths, _rec, _s, _v = stream(d)
    pol = policies(d)
    base = sealed_argv(paths, pol)
    exists = d / "exists.json"
    exists.write_text("{}")
    legs = {
        "audit_only_no_path": (base + ["--approval-requests", "audit_only"], "audit_only needs --audit-request-path"),
        "audit_relative": (base + ["--approval-requests", "audit_only", "--audit-request-path", "a.json"], "must be absolute"),
        "audit_named_pending": (base + ["--approval-requests", "audit_only", "--audit-request-path", str(d / "x" / "pending_approval.json")], "may not be named pending_approval.json"),
        "audit_exists": (base + ["--approval-requests", "audit_only", "--audit-request-path", str(exists)], "--audit-request-path already exists"),
        "audit_path_without_mode": (base + ["--audit-request-path", str(d / "a.json")], "only used with --approval-requests audit_only"),
        "audit_only_not_once": ([a for a in base if a != "--once"] + ["--status", "--approval-requests", "audit_only", "--audit-request-path", str(d / "a.json")], "only used with --once"),
        "result_not_once": ([a for a in base if a != "--once"] + ["--status", "--result-json", str(d / "r.json")], "--result-json is only used with --once"),
        "result_relative": (base + ["--result-json", "r.json"], "--result-json must be absolute"),
        "result_exists": (base + ["--result-json", str(exists)], "--result-json already exists"),
        "result_same_as_audit": (base + ["--result-json", str(d / "same.json"), "--approval-requests", "audit_only", "--audit-request-path", str(d / "same.json")], "same file"),
        "cycle_id_alone": (base + ["--loop-cycle-id", "c1"], "--loop-cycle-id is only used with"),
    }
    out = {}
    for name, (argv, msg) in legs.items():
        before = tree_sha(d)
        p = _run(argv, d)
        after = tree_sha(d)
        out[name] = (p.returncode, msg in p.stderr)
        check(p.returncode == 2 and msg in p.stderr, "GA1", f"{name}: rc {p.returncode}, stderr {p.stderr[-300:]!r}")
        check(before == after, "GA1", f"{name}: files changed {sorted(set(before) ^ set(after))}")
    return out


_TS = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\+00:00|Z)?|\d{8}_\d{6}")
_DUR = re.compile(r'("duration_seconds": )[0-9.e-]+')


_DUR2 = re.compile(r"(Duration: )[0-9.]+s")


# s423a (row B133): the grade summaries gained "seal_damaged" and a counts entry for the new state
# ERROR_SEAL_DAMAGED, both reported zero included (REV9 §5.4.5 "seal damaged: N"). Only these two
# keys, and only with the value 0, are dropped before the byte comparison; any other value differs.
_B133_ZERO = re.compile(r',\s*"(?:seal_damaged|ERROR_SEAL_DAMAGED)": 0(?=\s*[,}\]])')


# M1 item 20: a run that saves leaves the Chapter 13 lock file beside .previous_diagnostics.json, which
# the base does not have. Only this one name is set aside, and only a --once run may leave it.
_ITEM20_LOCK = ".previous_diagnostics.json.lock"
# and the one printed line it reworded: a missing file is no longer called a first run.
_ITEM20_LINE = ("No previous diagnostics to compare with (.previous_diagnostics.json is missing or empty): "
                "a first run, or the file was removed", "No previous diagnostics (first run)")


def _norm(text):
    text = text.replace(*_ITEM20_LINE)
    return _B133_ZERO.sub("", _DUR2.sub(r"\1<dur>s", _DUR.sub(r"\1<dur>", _TS.sub("<ts>", text))))


def test_GA2_default_parity():
    """Default byte-identity against BASE (main 2eb65de): (a) request_approval with a frozen clock
    writes pending_approval.json byte-identical and prints the same; (b) the default CLI builds the
    trigger manager with the same arguments; (c) the real orchestrator --once --json, sealed, with a
    firing trigger, in two identical fresh fixtures: the same set of files, every file byte-identical
    after one rule (wall-clock time stamps and duration_seconds replaced), the same stdout under the
    same rule, the same rc (the rule also applies to file names: diagnostics_history/<stamp>).
    Also --status --json and the default --once without --json."""
    check(BASE is not None and (BASE / O_).is_file(), "GA2", "G_BASE_ROOT (a tree of main 2eb65de) not set")
    out = {}

    class FixedDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2000, 1, 2, 3, 4, 5, tzinfo=timezone.utc)

    def load_base_triggers():
        src = (BASE / T_).read_text()
        m = types.ModuleType("chapter_13_triggers_base")
        exec(compile(src, str(BASE / T_), "exec"), m.__dict__)
        return m
    Tn, Tb = TRG(), load_base_triggers()
    files = {}
    for tag, M in (("new", Tn), ("base", Tb)):
        d = fresh(f"ga2a_{tag}")
        old = os.getcwd()
        os.chdir(d)
        try:
            M.datetime = FixedDT
            mgr = M.Chapter13TriggerManager(policies_path=str(d / "none.json"))
            ev = M.TriggerEvaluation(should_trigger=True, trigger_type=M.TriggerType.N_DRAWS,
                                     action=M.TriggerAction.LEARNING_LOOP, confidence=0.7, reasoning="r")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ret = mgr.request_approval(ev)
            files[tag] = ((d / "pending_approval.json").read_bytes(), buf.getvalue(), ret)
        finally:
            os.chdir(old)
    check(files["new"] == files["base"], "GA2", "(a) request_approval output differs from base")
    out["a_pending_sha256"] = sha256_bytes(files["new"][0])

    # (b) the trigger manager's constructor arguments on the default CLI path
    calls = {}
    O = ORC()

    class _Stop(Exception):
        pass

    def rec_tm(*a, **kw):
        calls["tm"] = (a, kw)
        raise _Stop()
    d = fresh("ga2b")
    with mock.patch.object(O, "Chapter13TriggerManager", rec_tm), \
            mock.patch.object(sys, "argv", ["x", "--once", "--no-llm", "--policies", str(d / "p.json")]), \
            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            O.main()
        except _Stop:
            pass
        except SystemExit as e:
            calls["exit"] = e.code
    check(calls.get("tm") == ((), {"watcher_agent": None, "policies_path": str(d / "p.json")}), "GA2",
          f"(b) trigger manager built with {calls.get('tm')} (exit {calls.get('exit')})")

    # (c) subprocess parity
    legs = {"once_json_sealed_fire": lambda p, pol: sealed_argv(p, pol) + ["--json"],
            "once_sealed_fire": lambda p, pol: sealed_argv(p, pol),
            "status_json": lambda p, pol: ["--status", "--json", "--no-llm", "--policies", str(pol)]}
    for leg, mk in legs.items():
        res = {}
        for tag, code in (("new", CODE), ("base", BASE)):
            d = fresh(f"ga2c_{leg}_{tag}")
            paths, _r, _s, _v = stream(d)
            pol = policies(d)
            # PYTHONHASHSEED pinned: --status prints a set (frozen_parameters) whose order follows
            # hash randomisation in the code of both trees
            p = subprocess.run(c13_cmd(mk(paths, pol), code), cwd=str(d), capture_output=True, text=True,
                               env=dict(child_env(code), PYTHONHASHSEED="0"), timeout=240)
            _note_child_hits(p.stderr)
            tree = {_norm(k): _norm(Path(d, k).read_text(errors="replace")) for k in tree_sha(d)}
            res[tag] = (p.returncode, _norm(p.stdout).replace(str(d), "<d>"),
                        {k: v.replace(str(d), "<d>") for k, v in tree.items()})
        n, b = res["new"], res["base"]
        check(n[0] == b[0], "GA2", f"(c) {leg}: rc {n[0]} != base {b[0]}")
        locked = n[2].pop(_ITEM20_LOCK, None) is not None
        check(locked == (leg != "status_json"), "GA2", f"(c) {leg}: lock file left: {locked}")
        check(sorted(n[2]) == sorted(b[2]), "GA2", f"(c) {leg}: file set differs {sorted(set(n[2]) ^ set(b[2]))}")
        diff = [k for k in n[2] if n[2][k] != b[2][k]]
        check(diff == [], "GA2", f"(c) {leg}: files differ after the time-stamp rule: {diff}")
        check(n[1] == b[1], "GA2", f"(c) {leg}: stdout differs after the time-stamp rule")
        out[leg] = {"rc": n[0], "files": sorted(n[2])}
    return out


def _ev(Tm):
    return Tm.TriggerEvaluation(should_trigger=True, trigger_type=Tm.TriggerType.N_DRAWS,
                                action=Tm.TriggerAction.LEARNING_LOOP, confidence=0.7, reasoning="r")


def test_GA3_audit_only_unit():
    """The real request_approval under audit_only: the record is written at the absolute path with
    status audit_only, record_only true, steps under steps_requested (no steps_to_run key), the
    caller's cycle id; pending_approval.json is never created; check_approval() finds nothing; a
    second write to the same path is refused and leaves the first unchanged; the setting rules
    (unknown mode, no path, relative, named pending_approval.json, a path without audit_only) raise."""
    Tm = TRG()
    d = fresh("ga3")
    ap = d / "audit" / "c13_request_audit_only.json"
    old = os.getcwd()
    os.chdir(d)
    try:
        try:
            mgr = Tm.Chapter13TriggerManager(policies_path=str(d / "none.json"), approval_requests="audit_only",
                                             audit_request_path=str(ap), audit_context={"loop_cycle_id": "cyc-7"})
        except TypeError as e:
            raise Interface(f"[GA3] Chapter13TriggerManager(approval_requests=...): {e}")
        with contextlib.redirect_stdout(io.StringIO()):
            ret = mgr.request_approval(_ev(Tm))
        check(Path(ret) == ap and ap.is_file(), "GA3", f"returned {ret}; audit file exists {ap.is_file()}")
        rec = json.loads(ap.read_bytes())
        check(rec.get("status") == "audit_only" and rec.get("record_only") is True, "GA3", f"status {rec.get('status')}")
        check("steps_to_run" not in rec and rec.get("steps_requested") == [3, 5, 6], "GA3",
              f"keys {sorted(rec)}")
        check((rec.get("audit_context") or {}).get("loop_cycle_id") == "cyc-7", "GA3", "cycle id not recorded")
        check(pending_files(d) == [] and mgr.check_approval() is None, "GA3", "an approval reader finds a request")
        check(mgr.last_request and mgr.last_request.get("sha256") == sha256_bytes(ap.read_bytes()), "GA3",
              f"last_request {mgr.last_request}")
        first = ap.read_bytes()
        raised = False
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                mgr.request_approval(_ev(Tm))
        except FileExistsError:
            raised = True
        check(raised and ap.read_bytes() == first, "GA3", "a second write was not refused or changed the record")
        bad = {"mode": dict(approval_requests="auto"),
               "no_path": dict(approval_requests="audit_only"),
               "relative": dict(approval_requests="audit_only", audit_request_path="a.json"),
               "named_pending": dict(approval_requests="audit_only", audit_request_path=str(d / "pending_approval.json")),
               "path_without_mode": dict(audit_request_path=str(d / "b.json"))}
        refused = {}
        for k, kw in bad.items():
            try:
                Tm.Chapter13TriggerManager(policies_path=str(d / "none.json"), **kw)
                refused[k] = False
            except ValueError:
                refused[k] = True
        check(all(refused.values()), "GA3", f"settings accepted: {[k for k, v in refused.items() if not v]}")
        check(pending_files(d) == [], "GA3", "pending_approval.json appeared")
    finally:
        os.chdir(old)
    return {"record_keys": sorted(rec), "refused": refused}


def test_GA4_escalated_and_proposal_routes():
    """Every request route in run_cycle under audit_only (unit, the real orchestrator and trigger
    manager, diagnostics and the LLM stubbed): ESCALATE -> outcome 'escalated'; ACCEPT with
    approval_route watcher -> 'pending_approval'; ACCEPT on the v1 route -> 'pending_approval';
    no proposal (--no-llm) -> 'pending_approval'. Each writes the audit record and never
    pending_approval.json; the outcome string is the one the actionable mode gives."""
    O, Tm = ORC(), TRG()
    VR = O.ValidationResult
    out = {}
    routes = {"escalated": (VR.ESCALATE, {}), "accepted_watcher": (VR.ACCEPT, {"approval_route": "watcher"}),
              "accepted_v1": (VR.ACCEPT, {}), "no_llm": (None, {})}
    for name, (vr, pol) in routes.items():
        res = {}
        for mode in ("actionable", "audit_only"):
            d = fresh(f"ga4_{name}_{mode}")
            ap = d / "audit.json"
            old = os.getcwd()
            os.chdir(d)
            try:
                kw = dict(approval_requests="audit_only", audit_request_path=str(ap)) if mode == "audit_only" else {}
                try:
                    orch = O.Chapter13Orchestrator(policies_path=str(d / "none.json"), use_llm=False, **kw)
                except TypeError as e:
                    raise Interface(f"[GA4] Chapter13Orchestrator(approval_requests=...): {e}")
                orch.policies = pol
                tm = orch.trigger_manager
                tm.evaluate_triggers = lambda _d: _ev(Tm)
                tm.increment_run_counter = lambda: None
                orch._detect_hit_regression = lambda _d: False
                orch._log_cycle = lambda _r: None
                if vr is not None:
                    orch.use_llm = True
                    orch.llm_advisor = types.SimpleNamespace(analyze_diagnostics=lambda _d: types.SimpleNamespace(
                        to_dict=lambda: {}, recommended_action=types.SimpleNamespace(value="RETRAIN")))
                    orch._check_llm_server = lambda: True
                    orch.acceptance_engine = types.SimpleNamespace(validate_proposal=lambda _p, _d: types.SimpleNamespace(
                        result=vr, reason="stub", to_dict=lambda: {"result": str(vr)}))
                with mock.patch.object(O, "generate_diagnostics", lambda **k: {"draw_id": "x", "summary_flags": []}), \
                        mock.patch.object(O, "save_diagnostics", lambda _d: None), \
                        contextlib.redirect_stdout(io.StringIO()):
                    r = orch.run_cycle()
            finally:
                os.chdir(old)
            res[mode] = (r.get("outcome"), (d / "pending_approval.json").is_file(), ap.is_file())
        out[name] = res
        check(res["actionable"][1] and not res["actionable"][2], "GA4", f"{name}: actionable control {res['actionable']}")
        a = res["audit_only"]
        check(a[0] == res["actionable"][0] and not a[1] and a[2], "GA4",
              f"{name}: audit_only outcome {a[0]}, pending written {a[1]}, audit written {a[2]}")
        if name == "escalated":
            check(a[0] == "escalated", "GA4", f"escalated route gave {a[0]}")
    return out


def _fire_fixture(name):
    d = fresh(name)
    paths, rec, s2, vid2 = stream(d)
    pol = policies(d)
    loop = d / "loop_runs" / "cyc-1"
    loop.mkdir(parents=True)
    return d, paths, rec, s2, vid2, pol, loop


def test_GA5_real_child_audit_only_watched():
    """The real Chapter 13 child (--once --no-llm, sealed, counted grade, trigger met) under
    audit_only, watched by inotify on the whole cwd tree from before the child starts to its exit:
    no event ever names pending_approval.json, no JSON file with status pending exists after, the
    audit record exists with status audit_only, the result says pending_approval. Control: the
    same child with the default setting creates pending_approval.json and the watch sees it (the
    watch can see the event it guards against)."""
    out = {}
    d, paths, rec, _s2, _v, pol, loop = _fire_fixture("ga5_control")
    rc, so, se, evs = run_watched(c13_cmd(sealed_argv(paths, pol)), d, [d])
    seen = [n for n in (os.path.join(a, b) for a, b, _m in evs) if n.endswith("pending_approval.json")]
    check(rc == 0 and seen and pending_files(d), "GA5",
          f"control: rc {rc}, watch saw {seen}, files {pending_files(d)}; stderr {se[-300:]!r}")
    out["control_seen"] = len(seen)
    d, paths, rec, _s2, _v, pol, loop = _fire_fixture("ga5_audit")
    ap, rj = loop / "c13_request_audit_only.json", loop / "c13_result.json"
    argv = sealed_argv(paths, pol) + ["--approval-requests", "audit_only", "--audit-request-path", str(ap),
                                      "--result-json", str(rj), "--loop-cycle-id", "cyc-1"]
    rc, so, se, evs = run_watched(c13_cmd(argv), d, [d])
    seen = [os.path.join(a, b) for a, b, _m in evs if b == "pending_approval.json"]
    check(rc == 0, "GA5", f"rc {rc}; stderr {se[-400:]!r}")
    check(seen == [], "GA5", f"the watch saw pending_approval.json events: {seen}")
    check(pending_files(d) == [] and any_pending_status(d) == [], "GA5",
          f"after: {pending_files(d)} {any_pending_status(d)}")
    check(ap.is_file() and json.loads(ap.read_bytes()).get("status") == "audit_only", "GA5", "no audit record")
    r = json.loads(rj.read_bytes())
    check(r.get("outcome") == "pending_approval" and (r.get("approval_request") or {}).get("path") == str(ap)
          and (r.get("approval_request") or {}).get("sha256") == sha256_bytes(ap.read_bytes()), "GA5",
          f"result outcome {r.get('outcome')}, approval_request {r.get('approval_request')}")
    ro = (r.get("result") or {}).get("approval_request_record_only") or {}
    check(ro.get("approval_requested") is False and ro.get("path") == str(ap), "GA5",
          f"cycle result does not mark the request record-only: {ro}")
    out["events"] = len(evs)
    out["audit_events"] = [b for a, b, m in evs if "c13_request" in b]
    return out


def test_GA6_kill_after_audit_write():
    """The real child under audit_only is SIGKILLed at the first inotify event for the audit record
    (or for pending_approval.json, whichever comes first). Watched from before the start to after
    the kill: no event names pending_approval.json; afterwards no file is named so and no JSON file
    says pending; the audit record is retained whole; Chapter 13's own --approve run from that cwd
    exits 1 ('No pending approval request'); check_approval() there finds nothing."""
    d, paths, rec, _s2, _v, pol, loop = _fire_fixture("ga6")
    ap = loop / "c13_request_audit_only.json"
    argv = sealed_argv(paths, pol) + ["--approval-requests", "audit_only", "--audit-request-path", str(ap)]
    killed = {}

    def on_event(ev, proc):
        dname, name, _m = ev
        if not killed and (name == ap.name or name == "pending_approval.json" or name.startswith(f".{ap.name}.")):
            if name.startswith(f".{ap.name}."):
                return                       # the temp file: wait for the record itself
            proc.send_signal(signal.SIGKILL)
            killed["at"] = name
    rc, so, se, evs = run_watched(c13_cmd(argv), d, [d], on_event=on_event)
    seen = [os.path.join(a, b) for a, b, _m in evs if b == "pending_approval.json"]
    check(killed, "GA6", f"the kill point was never reached (rc {rc}; stderr {se[-300:]!r})")
    check(rc == -9, "GA6", f"child rc {rc} (expected killed, -9)")
    check(seen == [], "GA6", f"pending_approval.json events: {seen}")
    check(pending_files(d) == [] and any_pending_status(d) == [], "GA6",
          f"after kill: {pending_files(d)} {any_pending_status(d)}")
    check(ap.is_file() and json.loads(ap.read_bytes()).get("status") == "audit_only", "GA6", "audit record not retained whole")
    p = subprocess.run([PY, str(CODE / O_), "--approve", "--no-llm", "--policies", str(pol)], cwd=str(d),
                       capture_output=True, text=True, env=child_env(), timeout=120)
    check(p.returncode == 1 and "No pending approval request" in p.stdout, "GA6",
          f"--approve rc {p.returncode} stdout {p.stdout[-200:]!r}")
    Tm = TRG()
    old = os.getcwd()
    os.chdir(d)
    try:
        none = Tm.Chapter13TriggerManager(policies_path=str(pol)).check_approval()
    finally:
        os.chdir(old)
    check(none is None, "GA6", "check_approval found a request")
    return {"killed_at": killed.get("at"), "rc": rc, "approve_rc": p.returncode}


_DRAW_KEYS = {"draw", "draws", "raw_value", "actual_draw", "pool", "predictions", "value"}


def _keys(o, acc):
    if isinstance(o, dict):
        for k, v in o.items():
            acc.add(k)
            _keys(v, acc)
    elif isinstance(o, list):
        for v in o:
            _keys(v, acc)
    return acc


def _read(O, path, cyc, tag):
    """read_once_result under the gate's tag (a refusal of a file the gate expects good is a fail)."""
    try:
        return O.read_once_result(str(path), loop_cycle_id=cyc)
    except ValueError as e:
        raise AssertionError(f"[{tag}] read_once_result refused the result: {e}")


def test_GA7_result_json_success():
    """--result-json on the real success path (counted grade, real child): the file parses as one
    object through read_once_result (schema, payload_sha256, cycle id); it carries the caller's
    cycle id, the outcome the cycle took, the selected due grade (state GRADED_HIT, arm, the sealed
    record's sha256 and ledger line, newly written) equal to the grade line written, and the
    grading identity (version id and sha256 of the pinned dataset, due target, primary arm, the
    three stream paths). It holds no key that carries a draw value. Fact kept: stdout under --json
    is not one JSON document (progress is printed before it)."""
    O = ORC()
    d, paths, rec, s2, vid2, pol, loop = _fire_fixture("ga7")
    rj = loop / "c13_result.json"
    p = _run(sealed_argv(paths, pol) + ["--json", "--result-json", str(rj), "--loop-cycle-id", "cyc-1"], d)
    check(p.returncode == 0 and rj.is_file(), "GA7", f"rc {p.returncode}; file {rj.is_file()}; {p.stderr[-300:]!r}")
    r = _read(O, rj, "cyc-1", "GA7")
    check(r.get("loop_cycle_id") == "cyc-1", "GA7", f"cycle id {r.get('loop_cycle_id')}")
    sg = r.get("sealed") or {}
    dg = sg.get("due_grade") or {}
    grades = [json.loads(x) for x in paths["grades"].read_bytes().splitlines() if x.strip()]
    gl = [g for g in grades if g.get("record_sha256") == rec["record_sha256"]]
    check(dg.get("state") == "GRADED_HIT" and dg.get("arm_id") == ARM and dg.get("newly_written") is True
          and dg.get("record_sha256") == rec["record_sha256"] and isinstance(dg.get("ledger_line"), int)
          and len(gl) == 1 and gl[0].get("ledger_line") == dg.get("ledger_line"), "GA7",
          f"due_grade {dg}; grade lines {[(g.get('state'), g.get('ledger_line')) for g in gl]}")
    gi = r.get("grading_identity") or {}
    check(gi.get("grading_version_id") == vid2 and gi.get("grading_dataset_sha256") == s2
          and gi.get("due_target") == {"date": TARGET[0], "session": TARGET[1]} and gi.get("primary_arm") == ARM
          and gi.get("sealed_ledger") == str(paths["ledger"]) and gi.get("pool_grades") == str(paths["grades"])
          and gi.get("outcome_known_log") == str(paths["known"]), "GA7", f"grading_identity {gi}")
    check(r.get("outcome") == "pending_approval" and sg.get("counted_due_new") is True, "GA7",
          f"outcome {r.get('outcome')}, counted_due_new {sg.get('counted_due_new')}")
    bad = _keys(r, set()) & _DRAW_KEYS
    check(not bad, "GA7", f"draw-carrying keys in the result: {bad}")
    stdout_one_doc = True
    try:
        json.loads(p.stdout)
    except ValueError:
        stdout_one_doc = False
    return {"due_state": dg.get("state"), "identity": gi.get("grading_version_id"),
            "stdout_is_one_json_document": stdout_one_doc}


def test_GA8_result_json_genesis():
    """Genesis (fresh empty seal ledger, declared arm), the real child: the result carries the
    selected due grade as Chapter 13 chose it (ERROR_MISSING, arm, ledger_line null, counted_due
    false), outcome no_counted_grade, and the full grading identity (version, sha256, due target,
    primary arm), so the loop can admit the exact expected absence (Beta R3 Q2)."""
    O = ORC()
    d = fresh("ga8")
    paths, _rec, s2, vid2 = stream(d, sealed=False)
    pol = policies(d)
    rj = d / "loop_runs" / "c13_result.json"
    p = _run(sealed_argv(paths, pol) + ["--result-json", str(rj), "--loop-cycle-id", "cyc-g"], d)
    check(p.returncode == 0 and rj.is_file(), "GA8", f"rc {p.returncode}; {p.stderr[-300:]!r}")
    r = _read(O, rj, "cyc-g", "GA8")
    sg = r.get("sealed") or {}
    dg = sg.get("due_grade") or {}
    gi = r.get("grading_identity") or {}
    check(r.get("outcome") == "no_counted_grade", "GA8", f"outcome {r.get('outcome')}")
    check(dg.get("state") == "ERROR_MISSING" and dg.get("arm_id") == ARM and dg.get("ledger_line") is None
          and sg.get("counted_due") is False, "GA8", f"due_grade {dg}, counted_due {sg.get('counted_due')}")
    check(gi.get("grading_version_id") == vid2 and gi.get("grading_dataset_sha256") == s2
          and gi.get("due_target") == {"date": TARGET[0], "session": TARGET[1]} and gi.get("primary_arm") == ARM,
          "GA8", f"grading_identity {gi}")
    return {"due_state": dg.get("state"), "reason": dg.get("reason")}


def test_GA9_result_json_error_and_reader():
    """(i) an error cycle (pointer missing) still writes the result: outcome error with the error
    text, sealed null, rc 0 (as today); (ii) a --result-json path that exists is refused (exit 2)
    before any grading: the file unchanged, no grade file, no diagnostics; (iii) read_once_result
    refuses missing, empty, truncated, a flipped byte, trailing bytes, another schema, another cycle
    id, a non-object; accepts the untouched file."""
    O = ORC()
    d, paths, rec, _s2, _v, pol, loop = _fire_fixture("ga9")
    rj = loop / "c13_result_err.json"
    argv = sealed_argv(paths, pol)
    i = argv.index("--dataset-pointer")
    argv[i + 1] = str(d / "missing_pointer.json")
    p = _run(argv + ["--result-json", str(rj), "--loop-cycle-id", "cyc-e"], d)
    check(p.returncode == 0 and rj.is_file(), "GA9", f"(i) rc {p.returncode}, file {rj.is_file()}")
    r = _read(O, rj, "cyc-e", "GA9")
    check(r.get("outcome") == "error" and r.get("error") and r.get("sealed") is None, "GA9", f"(i) {r.get('outcome')} {r.get('error')}")
    d2, paths2, _r2, _s, _v, pol2, loop2 = _fire_fixture("ga9_exists")
    ex = loop2 / "c13_result.json"
    ex.write_text('{"stale": true}')
    before = ex.read_bytes()
    p2 = _run(sealed_argv(paths2, pol2) + ["--result-json", str(ex)], d2)
    check(p2.returncode == 2 and ex.read_bytes() == before and not paths2["grades"].exists()
          and not (d2 / "post_draw_diagnostics.json").exists(), "GA9",
          f"(ii) rc {p2.returncode}; grades {paths2['grades'].exists()}; diag {(d2 / 'post_draw_diagnostics.json').exists()}")
    good = rj.read_bytes()
    cases = {"missing": None, "empty": b"", "truncated": good[: len(good) // 2],
             "flipped": good.replace(b'"outcome": "error"', b'"outcome": "errox"'),
             "trailing": good + b"{}", "schema": None, "cycle": None, "list": b"[]"}
    obj = json.loads(good)
    cases["schema"] = json.dumps(dict(obj, schema="other")).encode()
    refused = {}
    for k, b in cases.items():
        f = loop / f"case_{k}.json"
        if b is not None:
            f.write_bytes(b)
        try:
            O.read_once_result(str(f), loop_cycle_id="other" if k == "cycle" else "cyc-e")
            refused[k] = False
        except ValueError:
            refused[k] = True
    refused.pop("cycle")
    try:
        O.read_once_result(str(rj), loop_cycle_id="other")
        refused["cycle"] = False
    except ValueError:
        refused["cycle"] = True
    check(all(refused.values()), "GA9", f"(iii) accepted: {[k for k, v in refused.items() if not v]}")
    _read(O, rj, "cyc-e", "GA9")
    return {"refused": refused}


def test_GA10_write_once_durability():
    """write_json_once (used by the audit record and the result): the file is fsynced and then the
    directory is fsynced after the link; an existing path raises FileExistsError and is left
    unchanged; a failure at the link leaves neither the final file nor the temp file."""
    Tm = TRG()
    w = getattr(Tm, "write_json_once", None)
    if w is None:
        raise Missing("[GA10] chapter_13_triggers.write_json_once")
    d = fresh("ga10")
    f = d / "sub" / "r.json"
    order = []
    real_fsync, real_link = os.fsync, os.link

    def spy_fsync(fd):
        order.append(("fsync", os.path.isdir(os.readlink(f"/proc/self/fd/{fd}"))))
        return real_fsync(fd)

    def spy_link(a, b):
        order.append(("link", None))
        return real_link(a, b)
    with mock.patch.object(Tm.os, "fsync", spy_fsync), mock.patch.object(Tm.os, "link", spy_link):
        sha = w(str(f), {"a": 1})
    kinds = [(k, isdir) for k, isdir in order]
    check(kinds[:1] == [("fsync", False)] and ("link", None) in kinds
          and kinds.index(("link", None)) < len(kinds) - 1 and kinds[-1] == ("fsync", True), "GA10",
          f"sync order {kinds}")
    check(sha == sha256_bytes(f.read_bytes()), "GA10", "returned sha256 is not the file's")
    before = f.read_bytes()
    raised = False
    try:
        w(str(f), {"a": 2})
    except FileExistsError:
        raised = True
    check(raised and f.read_bytes() == before, "GA10", "an existing file was overwritten or no error raised")
    g = d / "sub" / "g.json"

    def bad_link(a, b):
        raise OSError(5, "injected")
    raised = False
    with mock.patch.object(Tm.os, "link", bad_link):
        try:
            w(str(g), {"a": 3})
        except OSError:
            raised = True
    left = sorted(p.name for p in (d / "sub").iterdir())
    check(raised and not g.exists() and left == ["r.json"], "GA10", f"after a failed link: {left}")
    return {"order": kinds}


GATES = [test_GA1_cli_rules, test_GA2_default_parity, test_GA3_audit_only_unit,
         test_GA4_escalated_and_proposal_routes, test_GA5_real_child_audit_only_watched,
         test_GA6_kill_after_audit_write, test_GA7_result_json_success, test_GA8_result_json_genesis,
         test_GA9_result_json_error_and_reader, test_GA10_write_once_durability]


# ======================================================================= runner =============
def classify(e):
    if isinstance(e, (Missing, ModuleNotFoundError)):
        return "MISSING"
    if isinstance(e, Interface):
        return "INTERFACE"
    if isinstance(e, AssertionError):
        return "BEHAVIOUR"
    return "CRASH"


def run_gate(fn):
    try:
        res = fn()
        return {"gate": fn.__name__, "status": "PASS", "detail": res}
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc(limit=4)
        return {"gate": fn.__name__, "status": "FAIL", "class": classify(e),
                "error": f"{type(e).__name__}: {e}"[:600], "tb": tb[-900:] if classify(e) == "CRASH" else None}


def _gate_id(fn):
    return fn.__name__.split("_")[1]


def main(argv):
    if argv[:1] == ["--launch"]:
        return launch_main(argv[1:])
    WORK.mkdir(parents=True, exist_ok=True)
    if "--mutants" in argv:
        i = argv.index("--mutants")
        only = argv[i + 1].split(",") if i + 1 < len(argv) and argv[i + 1].startswith("M") else None
        return run_mutants(only)
    sel = GATES
    if "--only" in argv:
        pfx = argv[argv.index("--only") + 1]
        sel = [g for g in GATES if _gate_id(g) == pfx]
    results = []
    for fn in sel:
        t = time.time()
        r = run_gate(fn)
        r["seconds"] = round(time.time() - t, 2)
        results.append(r)
        line = f"{r['status']:4s} {fn.__name__:44s} {r['seconds']:7.2f}s"
        if r["status"] == "FAIL":
            line += f"  {r['class']}: {r['error'][:300]}"
            if r.get("tb"):
                line += "\n" + r["tb"]
        print(line, flush=True)
    summary = {"work": str(WORK), "code": str(CODE), "mutant": MUTANT, "mutant_hits": MUT_HITS["n"],
               "results": results}
    (WORK / (f"result_{MUTANT}.json" if MUTANT else "result.json")).write_text(
        json.dumps(summary, indent=2, default=str))
    print(f"RESULT_JSON {json.dumps({'mutant': MUTANT, 'hits': MUT_HITS['n'], 'status': [(r['gate'], r['status'], r.get('error', '')[:200]) for r in results]})}", flush=True)
    n_fail = sum(r["status"] == "FAIL" for r in results)
    print(f"{len(results) - n_fail} passed, {n_fail} failed; outputs {WORK}", flush=True)
    return 1 if n_fail else 0


def run_mutants(only=None):
    rows, unmutated = [], {}

    def _plain(gid):
        if gid not in unmutated:
            env0 = dict(os.environ, G_SELFTEST_DIR=str(WORK / f"plain_{gid}"), CUDA_VISIBLE_DEVICES="")
            env0.pop("G_MUTANT", None)
            p0 = subprocess.run([PY, "-u", __file__, "--only", gid], capture_output=True, text=True, env=env0, timeout=1800)
            l0 = next((x for x in p0.stdout.splitlines() if x.startswith("RESULT_JSON ")), None)
            unmutated[gid] = bool(l0) and all(x[1] == "PASS" for x in json.loads(l0[12:])["status"])
        return unmutated[gid]

    for mid, (_f, _o, _n, gid, desc) in MUTANTS.items():
        if only and mid not in only:
            continue
        if not _plain(gid):
            rows.append((mid, gid, desc, "GATE FAILS UNMUTATED (no verdict)", ""))
            print(f"{mid} {gid} GATE FAILS UNMUTATED  {desc}", flush=True)
            continue
        env = dict(os.environ, G_MUTANT=mid, G_SELFTEST_DIR=str(WORK / f"mut_{mid}"), CUDA_VISIBLE_DEVICES="")
        p = subprocess.run([PY, "-u", __file__, "--only", gid], capture_output=True, text=True, env=env, timeout=1800)
        line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT_JSON ")), None)
        if line is None:
            rows.append((mid, gid, desc, "ERROR", p.stderr[-300:]))
            print(f"{mid} {gid} ERROR  {p.stderr[-300:]}", flush=True)
            continue
        res = json.loads(line[len("RESULT_JSON "):])
        stat = res["status"][0] if res["status"] else (gid, "NONE", "")
        if res["hits"] == 0:
            verdict = "NOT APPLIED (mutated text not found)"
        elif stat[1] == "PASS":
            verdict = "SURVIVED"
        elif f"[{gid}]" in stat[2]:
            verdict = "KILLED"
        else:
            verdict = "FAILED OTHERWISE"
        rows.append((mid, gid, desc, verdict, stat[2][:200]))
        print(f"{mid} {gid} {verdict:10s} {desc} | {stat[2][:160]}", flush=True)
    (WORK / "mutants.json").write_text(json.dumps(rows, indent=2))
    n_k = sum(r[3] == "KILLED" for r in rows)
    print(f"MUTANTS {n_k}/{len(rows)} killed", flush=True)
    return 0 if n_k == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
