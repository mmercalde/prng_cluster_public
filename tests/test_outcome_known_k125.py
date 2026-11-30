#!/usr/bin/env python3
"""
Self-test for K1, K2 and K5 of the outcome-known log plan. CPU only, synthetic draws only.

Plan:    docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md (worktree s15c_plan_outcomelog)
         §2-§4. Owner ruling 2026-11-30 10:52 (logs/e2e_session/
         OWNER_RULING_outcome_log_before_item6_20261130.txt): K1 + K2 + K5 before item 6.

  K1  pool_contract.append_outcome_known(log_path, keys, known_utc, *, source, run_id)
  K2  chapter_13_orchestrator --outcome-known-log / --sealed-ledger / --pool-grades (and the same
      Chapter13Orchestrator keywords), passed to generate_diagnostics only when given
  K5  a live sealed grade is ERROR_SEAL_UNPROVEN when the first version holding the target was
      published before the target's outcome-known time ("intake order not shown")

Run:  python3 -u tests/test_outcome_known_k125.py                 all gates
      python3 -u tests/test_outcome_known_k125.py --only KA1      one gate (prefix match)
      python3 -u tests/test_outcome_known_k125.py --mutants       every mutant against its gate
      python3 -u tests/test_outcome_known_k125.py --mutants MK01  some mutants

Every assertion carries a tag "[<gate id>]". A gate fails as MISSING (the function or file under
test does not exist), INTERFACE (the switch or keyword is not accepted), BEHAVIOUR (it ran and did
the wrong thing) or CRASH. Mutants are one-line weakenings of the code under test, run from memory
(never written as .py). A mutant is KILLED only if its credited gate fails on that gate's own tag
and the mutated line was found and replaced (hit counter > 0).

Fixtures and outputs go under OK_SELFTEST_DIR (default <repo>/data/outcome_known_k125_selftest/
<stamp>/). No .py file is written there. No real draw is read; values come from a seeded rng.
Seeds are vehicles; no gate judges a seed. Nothing here measures hit rate.
"""
import contextlib
import hashlib
import importlib.util
import inspect
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import types
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""      # no GPU anywhere in this test

REPO = Path(__file__).resolve().parents[1]
CODE = Path(os.environ.get("OK_CODE_ROOT", REPO)).resolve()
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(CODE))
PY = sys.executable
BASELINE_REV = os.environ.get("OK_BASELINE_REV", "d1dfa3f")
WORK = Path(os.environ.get("OK_SELFTEST_DIR",
                           REPO / "data" / "outcome_known_k125_selftest" / time.strftime("run_%Y%m%dT%H%M%S")))
MUTANT = os.environ.get("OK_MUTANT") or None
MUT_HITS = {"n": 0}


class Missing(Exception):
    """The function or file under test does not exist."""


class Interface(Exception):
    """The switch or keyword the plan names is not accepted."""


def check(cond, tag, msg=""):
    if not cond:
        raise AssertionError(f"[{tag}] {msg}")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ===================================================================== MUTANTS =============
# id: (file, old text, new text, credited gate, description). Each is a weaker version of one line.
MUTANTS = {
    "MK01": ("pool_contract.py", "            f.flush()\n            os.fsync(f.fileno())\n        if new_file:\n            _fsync_dir(lp)\n    return new",
             "            f.flush()\n        if new_file:\n            _fsync_dir(lp)\n    return new",
             "KA3", "K1: the log write is not fsynced"),
    "MK02": ("pool_contract.py", "    lp.parent.mkdir(parents=True, exist_ok=True)\n    with file_lock(lp):\n        close_open_tail(lp)\n        have = OutcomeKnown(lp)",
             "    lp.parent.mkdir(parents=True, exist_ok=True)\n    with contextlib.nullcontext():\n        close_open_tail(lp)\n        have = OutcomeKnown(lp)",
             "KA4", "K1: no lock around read-check-append (two writers duplicate keys)"),
    "MK03": ("pool_contract.py", "    with file_lock(lp):\n        close_open_tail(lp)\n        have = OutcomeKnown(lp)",
             "    with file_lock(lp):\n        have = OutcomeKnown(lp)",
             "KA5", "K1: a torn tail is not closed before the append"),
    "MK04": ("pool_contract.py", "        new = [k for k in want if have.known(k) is None]",
             "        new = list(want)",
             "KA2", "K1: keys already in the log are written again"),
    "MK05": ("pool_contract.py", "        data = b\"\".join(json.dumps(dict(outcome_known_line(d, s, known_utc), source=source,",
             "        data = b\"\".join(json.dumps(dict(outcome_known_line(d, s, known_utc), source=source, draw=0,",
             "KA1", "K1: a value field is added to the line"),
    "MK06": ("pool_contract.py", "        if new_file:\n            _fsync_dir(lp)\n    return new",
             "    return new",
             "KA3", "K1: a new log's directory entry is not fsynced"),
    "MK07": ("pool_contract.py", "    if parse_utc(known_utc) is None:\n        raise ValueError(f\"known_utc {known_utc!r} is not a UTC time stamp\")",
             "    known_utc = known_utc or utc_now_z()",
             "KA2", "K1: known_utc unchecked / stamped at write time when not given"),
    "MK08": ("chapter_13_orchestrator.py", "        pool_grades=args.pool_grades,              # [K2]",
             "        pool_grades=None,              # [K2]",
             "KB1", "K2: --pool-grades is not passed from the CLI to the orchestrator"),
    "MK09": ("chapter_13_orchestrator.py", "                                 if v is not None}})",
             "                                 }})",
             "KB2", "K2: unset paths are passed as None (sealed defaults change)"),
    "MK10": ("chapter_13_orchestrator.py", "((\"outcome_known_log\", outcome_known_log),\n                                                   (\"sealed_ledger\", sealed_ledger),",
             "((\"sealed_ledger\", sealed_ledger),",
             "KB3", "K2: the orchestrator drops the outcome-known path (grader falls back to the default log)"),
    "MK11": ("chapter_13_orchestrator.py", "                                                   (\"sealed_ledger\", sealed_ledger),\n                                                   (\"pool_grades\", pool_grades))",
             "                                                   )",
             "KB3", "K2: the orchestrator drops the ledger and grades paths (real-tree files are used)"),
    "MK12": ("pool_contract.py", "        why = _published_before_known(tkey, known_t, publications)\n        if why:",
             "        why = None\n        if why:",
             "KC1", "K5: the order check is removed"),
    "MK13": ("pool_contract.py", "        if e[\"published\"] is None or e[\"published\"] >= known_t:",
             "        if e[\"published\"] is None or e[\"published\"] > known_t:",
             "KC1", "K5: published AT the known time is refused (plan: at or after is in order)"),
    "MK14": ("pool_contract.py", "    for e in publications.entries:\n        if e[\"published\"] is None or e[\"published\"] >= known_t:",
             "    for e in ():\n        if e[\"published\"] is None or e[\"published\"] >= known_t:",
             "KC2", "K5: only the grading version is checked (an earlier holder is missed)"),
    "MK15": ("pool_contract.py", "        if \"error\" in inf:\n            return (f\"intake order not shown: publication record",
             "        if \"error\" in inf:\n            continue\n            return (f\"intake order not shown: publication record",
             "KC2", "K5: an unreadable version published before the known time is passed over"),
}


def _load_from_source(fname, modname):
    """Load CODE/fname as module modname; under a mutant of that file, from patched source."""
    path = CODE / fname
    if not path.is_file():
        raise Missing(f"{path} does not exist")
    src = path.read_text(encoding="utf-8")
    m = MUTANTS.get(MUTANT)
    if m and m[0] == fname:
        if m[1] in src:
            MUT_HITS["n"] += 1
            src = src.replace(m[1], m[2], 1)
    mod = types.ModuleType(modname)
    mod.__file__ = str(path)
    sys.modules[modname] = mod
    exec(compile(src, str(path) + ("@mutant" if m and m[0] == fname else ""), "exec"), mod.__dict__)
    return mod


_MODS = {}


def PC():
    if "pc" not in _MODS:
        _MODS["pc"] = _load_from_source("pool_contract.py", "pool_contract")
    return _MODS["pc"]


def C13():
    if "c13" not in _MODS:
        PC()
        import chapter_13_diagnostics as m     # binds sys.modules["pool_contract"] at call time
        _MODS["c13"] = m
    return _MODS["c13"]


def ORC():
    if "orc" not in _MODS:
        PC()
        C13()
        _MODS["orc"] = _load_from_source("chapter_13_orchestrator.py", "chapter_13_orchestrator")
    return _MODS["orc"]


def writer():
    f = getattr(PC(), "append_outcome_known", None)
    if f is None:
        raise Missing("pool_contract has no append_outcome_known (plan §3 K1)")
    return f


def baseline_orc():
    """chapter_13_orchestrator at BASELINE_REV, from git, in memory (never written as .py)."""
    if "orc_base" not in _MODS:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASELINE_REV}:chapter_13_orchestrator.py"],
                             capture_output=True, check=True).stdout.decode("utf-8")
        mod = types.ModuleType("chapter_13_orchestrator_baseline")
        mod.__file__ = str(CODE / "chapter_13_orchestrator.py")
        exec(compile(src, f"{BASELINE_REV}:chapter_13_orchestrator.py", "exec"), mod.__dict__)
        _MODS["orc_base"] = mod
    return _MODS["orc_base"]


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


def rows_of(keys):
    return [{"date": d, "session": s, "draw": VAL[(d, s)]} for (d, s) in keys]


def pairs(d0, d1):
    """Canonical file order: per date, evening before midday."""
    out = []
    for d in range(d0, d1):
        out += [dkey(d, "evening"), dkey(d, "midday")]
    return out


KEYS_V1 = pairs(0, N_DAYS)                    # 20 draws; the next draw is day 10 midday
TARGET = dkey(N_DAYS, "midday")
KEYS_V2 = KEYS_V1 + [TARGET]
V1, V2 = rows_of(KEYS_V1), rows_of(KEYS_V2)
T = {"v1": "2000-01-11T08:00:00.000000Z",     # v1 published (before the seal)
     "gen": "2000-01-11T09:00:00.000000Z",    # pool built
     "seal": "2000-01-11T09:00:01.000000Z",   # durable seal receipt
     "k_early": "2000-01-11T20:00:00.000000Z",
     "v2": "2000-01-11T21:00:00.000000Z",     # v2 (holds the target) published
     "k_late": "2000-01-11T22:00:00.000000Z",
     "v3": "2000-01-12T08:00:00.000000Z"}


def publish(pubdir, rows, when, predecessor=None, pointer="daily3_current.json", lineage="ok-k125-selftest"):
    """One immutable version file daily3-<stamp>Z-<sha12>.json + a pointer to it."""
    pubdir.mkdir(parents=True, exist_ok=True)
    body = json.dumps(rows).encode()
    sha = sha256_bytes(body)
    stamp = when.replace("-", "").replace(":", "").replace(".", "")[:21]
    version_id = f"daily3-{stamp}Z-{sha[:12]}"
    (pubdir / f"{version_id}.json").write_bytes(body)
    ptr = {"manifest_schema_version": 1, "version_id": version_id, "filename": f"{version_id}.json",
           "sha256": sha, "size_bytes": len(body), "record_count": len(rows),
           "published_utc": when, "dataset_lineage_id": lineage,
           "predecessor_sha256": predecessor,
           "first_draw": {"date": rows[0]["date"], "session": rows[0]["session"]},
           "last_draw": {"date": rows[-1]["date"], "session": rows[-1]["session"]},
           "notes": "synthetic, tests/test_outcome_known_k125.py"}
    (pubdir / pointer).write_text(json.dumps(ptr, indent=2))
    return sha, version_id


def identity(rows, when, predecessor=None):
    sha = sha256_bytes(json.dumps(rows).encode())
    return {"sha256": sha, "version_id": f"v-{sha[:12]}", "published_utc": when,
            "record_count": len(rows), "predecessor_sha256": predecessor}


def make_record(pool, gen=None):
    v1sha = sha256_bytes(json.dumps(V1).encode())
    return PC().build_pool_record(arm_id="k125_arm", settings={"selftest": "k125"}, dataset_sha256=v1sha,
                                  history_rows=V1, target_date=TARGET[0], target_session=TARGET[1],
                                  pool=pool, k_requested=len(pool), generated_at_utc=gen or T["gen"])


def pool_hit(k=20):
    v = VAL[TARGET]
    return [v] + [(v + 1 + j) % 1000 for j in range(k - 1)]


def fresh(name):
    d = WORK / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def stream_root(d, known_target):
    """A complete sealed stream under d: v1, v2 (+ pointer), the sealed ledger with its receipt
    (the real sealer, time injected), and the known log written through K1 (fixtures only)."""
    s1, _ = publish(d, V1, T["v1"])
    publish(d, V2, T["v2"], s1)
    pred = d / "predictions"
    rec = make_record(pool_hit())
    PC().append_sealed(pred / "sealed_pools.jsonl", [rec], _now=lambda: T["seal"])
    writer()(pred / "outcome_known.jsonl", KEYS_V1, T["v1"], source="practice:k125", run_id="fixture-v1")
    if known_target:
        writer()(pred / "outcome_known.jsonl", [TARGET], known_target, source="practice:k125",
                 run_id="fixture-v2")
    return rec


def read_grades(p):
    out = []
    for x in (Path(p).read_bytes().split(b"\n") if Path(p).is_file() else []):
        try:
            o = json.loads(x)
        except ValueError:
            continue
        if isinstance(o, dict) and o.get("schema") == "tfm.e2e.pool_grade.v1":
            out.append(o)
    return out


def tree_sha(d):
    return {str(p.relative_to(d)): sha256_bytes(p.read_bytes()) for p in sorted(d.rglob("*")) if p.is_file()}


def valid_lines(p):
    """[(key, obj)] of the closed lines of p that parse as outcome-known JSON objects."""
    raw = Path(p).read_bytes() if Path(p).is_file() else b""
    parts = raw.split(b"\n")
    parts.pop()                                    # the open tail (or b"")
    out = []
    for x in parts:
        try:
            o = json.loads(x.decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(o, dict) and o.get("schema") == "tfm.e2e.outcome_known.v1":
            out.append(((o.get("date"), o.get("session")), o))
    return out


def call_writer(tag, *a, **kw):
    try:
        return writer()(*a, **kw)
    except TypeError as e:
        raise Interface(f"[{tag}] append_outcome_known(log_path, keys, known_utc, *, source, run_id): {e}")


# ======================================================================= GATES: K1 =========
def test_KA1_line_format():
    """K1: one ASCII line per key, sorted keys, compact, '\\n' ended, fields exactly schema, date,
    session, known_utc, source, run_id (never a value); the grader's reader reads them back; the
    return value lists the keys written; known_utc is required, source and run_id keyword-only."""
    d = fresh("ka1")
    log = d / "predictions" / "outcome_known.jsonl"
    sig = inspect.signature(writer())
    ps = sig.parameters
    check(list(ps)[:3] == ["log_path", "keys", "known_utc"], "KA1", f"positional params {list(ps)}")
    check(ps["known_utc"].default is inspect.Parameter.empty, "KA1", "known_utc has a default")
    check(all(ps[n].kind is inspect.Parameter.KEYWORD_ONLY and ps[n].default is inspect.Parameter.empty
              for n in ("source", "run_id")), "KA1", "source/run_id are not required keyword-only")
    keys = [dkey(1, "midday"), dkey(0, "evening")]
    got = call_writer("KA1", log, keys, T["k_early"], source="practice:k125", run_id="r1")
    check(got == keys, "KA1", f"returned {got}")
    raw = log.read_bytes()
    check(raw.endswith(b"\n") and all(b < 128 for b in raw), "KA1", "not ASCII / not newline ended")
    lines = raw.split(b"\n")[:-1]
    check(len(lines) == 2, "KA1", f"{len(lines)} lines")
    allowed = ["date", "known_utc", "run_id", "schema", "session", "source"]
    for ln, k in zip(lines, keys):
        o = json.loads(ln)
        check(sorted(o) == allowed, "KA1", f"fields {sorted(o)} (a value or other field written)")
        check(ln == json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(),
              "KA1", "line is not sorted compact JSON")
        check((o["date"], o["session"]) == k and o["known_utc"] == T["k_early"]
              and o["schema"] == "tfm.e2e.outcome_known.v1" and o["source"] == "practice:k125"
              and o["run_id"] == "r1", "KA1", f"line {o}")
    ok = PC().OutcomeKnown(log)
    check(ok.error is None and set(ok.first) == set(keys), "KA1", f"reader sees {sorted(ok.first)}")
    check(all(ok.known(k) == PC().parse_utc(T["k_early"]) for k in keys), "KA1", "reader time differs")
    return {"lines": len(lines), "fields": allowed}


def test_KA2_new_keys_only_and_checks():
    """K1: a key already in the log is not written again (earliest time kept), a key repeated in
    one call is written once, a call with nothing new writes no byte; every argument is checked
    before any byte is written (bad key, bad time, missing time, empty source/run_id)."""
    d = fresh("ka2")
    log = d / "outcome_known.jsonl"
    a, b, c = dkey(0, "midday"), dkey(0, "evening"), dkey(1, "midday")
    call_writer("KA2", log, [a, b], T["k_early"], source="s", run_id="r1")
    got = call_writer("KA2", log, [b, c, c], T["k_late"], source="s", run_id="r2")
    check(got == [c], "KA2", f"second call wrote {got}")
    vl = valid_lines(log)
    counts = {k: sum(1 for kk, _ in vl if kk == k) for k in (a, b, c)}
    check(counts == {a: 1, b: 1, c: 1}, "KA2", f"lines per key {counts}")
    ok = PC().OutcomeKnown(log)
    check(ok.known(b) == PC().parse_utc(T["k_early"]), "KA2", "earliest time of b not kept")
    before = log.read_bytes()
    got = call_writer("KA2", log, [a, b], T["k_late"], source="s", run_id="r3")
    check(got == [] and log.read_bytes() == before, "KA2", "a call with nothing new changed the log")
    refused = 0
    for args, ku, src, rid in (([dkey(5, "midday"), ("2000-02-30", "midday")], T["k_early"], "s", "r"),
                               ([dkey(5, "midday"), ("2000-01-05", "noon")], T["k_early"], "s", "r"),
                               ([dkey(5, "midday")], "yesterday", "s", "r"),
                               ([dkey(5, "midday")], None, "s", "r"),
                               ([dkey(5, "midday")], T["k_early"], "", "r"),
                               ([dkey(5, "midday")], T["k_early"], "s", "")):
        try:
            writer()(log, args, ku, source=src, run_id=rid)
        except (ValueError, TypeError):
            refused += 1
        check(log.read_bytes() == before, "KA2", f"bytes written for a refused call ({args}, {ku!r}, {src!r}, {rid!r})")
    check(refused == 6, "KA2", f"refused {refused} of 6 bad calls")
    return {"counts": {f"{k[0]}/{k[1]}": v for k, v in counts.items()}, "refused": refused}


def test_KA3_fsync():
    """K1: the log's fd is fsynced after the write and before the call returns; a new log's
    directory is fsynced too."""
    d = fresh("ka3")
    log = d / "sub" / "outcome_known.jsonl"
    events = []
    real_fsync = os.fsync

    def spy(fd):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            target = "?"
        events.append((target, os.fstat(fd).st_size if os.path.isfile(target) else None))
        return real_fsync(fd)

    with mock.patch.object(PC().os, "fsync", spy):
        call_writer("KA3", log, [dkey(2, "midday")], T["k_early"], source="s", run_id="r")
    size = log.stat().st_size
    log_syncs = [e for e in events if e[0] == str(log.resolve())]
    dir_syncs = [e for e in events if e[0] == str(log.parent.resolve())]
    check(any(sz == size for _, sz in log_syncs), "KA3", f"log not fsynced at its final size ({events})")
    check(len(dir_syncs) >= 1, "KA3", f"new log's directory not fsynced ({events})")
    return {"log_fsyncs": len(log_syncs), "dir_fsyncs": len(dir_syncs)}


def test_KA4_lock():
    """K1: two threads write overlapping keys at the same time (the read of the log is slowed so
    both would read it before either writes): one line per key, and the lock file exists."""
    P = PC()
    d = fresh("ka4")
    log = d / "outcome_known.jsonl"
    keys1 = [dkey(3, "midday"), dkey(3, "evening")]
    keys2 = [dkey(3, "evening"), dkey(4, "midday")]
    real = P.OutcomeKnown

    class Slow(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            time.sleep(0.4)

    errs = []

    def run(keys, rid):
        try:
            writer()(log, keys, T["k_early"], source="s", run_id=rid)
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e))

    with mock.patch.object(P, "OutcomeKnown", Slow):
        th = [threading.Thread(target=run, args=(keys1, "t1")), threading.Thread(target=run, args=(keys2, "t2"))]
        for t in th:
            t.start()
        for t in th:
            t.join()
    check(not errs, "KA4", f"writer raised {errs}")
    vl = valid_lines(log)
    counts = {}
    for k, _ in vl:
        counts[k] = counts.get(k, 0) + 1
    check(sorted(counts) == sorted(set(keys1 + keys2)) and set(counts.values()) == {1}, "KA4",
          f"lines per key {counts}")
    check(P.lock_path(log).is_file(), "KA4", "no lock file beside the log")
    return {"lines": len(vl)}


def test_KA5_crash_every_byte():
    """K1 crash safety. (i) The append is cut after every byte n of its one write: the reader
    sees only keys whose line is complete, each with its own time; a retry with the same keys and
    time then leaves every key read with that time and exactly one valid line per key. (ii) A log
    whose tail is torn (every cut of a line, incl. a complete object without its newline) has its
    closing write itself cut after every byte j of TORN_CLOSER: a retry still leaves one valid
    line per key and the torn bytes never read as a line."""
    P = PC()
    d = fresh("ka5")
    k0, k1, k2 = dkey(6, "midday"), dkey(6, "evening"), dkey(7, "midday")
    base = d / "base.jsonl"
    call_writer("KA5", base, [k0], T["v1"], source="s", run_id="r0")
    L0 = base.read_bytes()
    full = d / "full.jsonl"
    full.write_bytes(L0)
    call_writer("KA5", full, [k1, k2], T["k_early"], source="s", run_id="r1")
    B = full.read_bytes()[len(L0):]
    line1_end = B.index(b"\n") + 1
    want = {k0: P.parse_utc(T["v1"]), k1: P.parse_utc(T["k_early"]), k2: P.parse_utc(T["k_early"])}
    n_cases = 0
    log = d / "cut.jsonl"
    for n in range(len(B) + 1):
        log.write_bytes(L0 + B[:n])
        ok = P.OutcomeKnown(log)
        complete = {k0} | ({k1} if n >= line1_end else set()) | ({k2} if n == len(B) else set())
        check(set(ok.first) == complete and all(ok.first[k] == want[k] for k in complete), "KA5",
              f"cut at byte {n}: reader sees {sorted(ok.first)}")
        writer()(log, [k1, k2], T["k_early"], source="s", run_id="retry")
        ok = P.OutcomeKnown(log)
        vl = valid_lines(log)
        per = {k: sum(1 for kk, _ in vl if kk == k) for k in want}
        check(ok.first == want and per == {k0: 1, k1: 1, k2: 1} and log.read_bytes().endswith(b"\n"),
              "KA5", f"cut at byte {n}, after retry: keys {sorted(ok.first)}, lines {per}")
        n_cases += 1
    closer = P.TORN_CLOSER
    for m in sorted({1, line1_end // 2, line1_end - 1}):
        for j in range(len(closer) + 1):
            log.write_bytes(L0 + B[:m] + closer[:j])
            ok = P.OutcomeKnown(log)
            check(set(ok.first) == {k0}, "KA5", f"torn {m} + closer[:{j}]: reader sees {sorted(ok.first)}")
            writer()(log, [k1, k2], T["k_early"], source="s", run_id="retry")
            ok = P.OutcomeKnown(log)
            vl = valid_lines(log)
            per = {k: sum(1 for kk, _ in vl if kk == k) for k in want}
            check(ok.first == want and per == {k0: 1, k1: 1, k2: 1}, "KA5",
                  f"torn {m} + closer[:{j}], after retry: keys {sorted(ok.first)}, lines {per}")
            n_cases += 1
    return {"cases": n_cases, "append_bytes": len(B)}


# ======================================================================= GATES: K2 =========
def _cli_kwargs(O, argv, d):
    """Run O.main() with argv (--once --no-llm prepended) in d; return the kwargs it passes to
    generate_diagnostics (the call is stopped there)."""
    calls = {}

    class _Stop(Exception):
        pass

    def rec(*a, **kw):
        calls["kw"] = kw
        raise _Stop()

    real = O.generate_diagnostics
    O.generate_diagnostics = rec
    old_argv, cwd = sys.argv, os.getcwd()
    sys.argv = ["chapter_13_orchestrator.py", "--once", "--no-llm"] + argv
    os.chdir(d)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                O.main()
            except SystemExit as e:
                if e.code == 2:
                    raise Interface(f"orchestrator refused {argv}")
    finally:
        O.generate_diagnostics = real
        sys.argv = old_argv
        os.chdir(cwd)
    return calls.get("kw")


K2_FLAGS = ["--outcome-known-log", "/x/ok.jsonl", "--sealed-ledger", "/x/sp.jsonl",
            "--pool-grades", "/x/pg.jsonl"]


def test_KB1_cli_passes_paths():
    """K2: --help lists the three flags; under --pool-source sealed each given path reaches
    generate_diagnostics under the grader's keyword, and a path not given is not passed."""
    h = subprocess.run([PY, str(CODE / "chapter_13_orchestrator.py"), "--help"], capture_output=True,
                       text=True, cwd=str(CODE), env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), timeout=120)
    for f in ("--outcome-known-log", "--sealed-ledger", "--pool-grades"):
        check(f in h.stdout, "KB1", f"--help lists no {f}")
    O = ORC()
    d = fresh("kb1")
    kw = _cli_kwargs(O, ["--pool-source", "sealed"] + K2_FLAGS, d)
    exp = {"outcome_known_log": "/x/ok.jsonl", "sealed_ledger": "/x/sp.jsonl", "pool_grades": "/x/pg.jsonl"}
    check(kw is not None and {k: kw.get(k) for k in exp} == exp, "KB1", f"all three given: passed {kw}")
    kw1 = _cli_kwargs(O, ["--pool-source", "sealed", "--outcome-known-log", "/x/ok.jsonl"], d)
    check(kw1 is not None and kw1.get("outcome_known_log") == "/x/ok.jsonl"
          and "sealed_ledger" not in kw1 and "pool_grades" not in kw1, "KB1", f"one given: passed {kw1}")
    return {"all": kw, "one": kw1}


def test_KB2_defaults_unchanged():
    """K2 defaults: without the new flags the kwargs to generate_diagnostics equal those of the
    baseline orchestrator (git BASELINE_REV) for default, legacy, sealed, and sealed with
    --dataset-pointer and --sealed-arm; legacy with the new flags still passes nothing."""
    O, B = ORC(), baseline_orc()
    d = fresh("kb2")
    out = {}
    for name, argv in (("default", []), ("legacy", ["--pool-source", "legacy"]),
                       ("sealed", ["--pool-source", "sealed"]),
                       ("sealed_ptr_arm", ["--pool-source", "sealed", "--dataset-pointer", "/x/p.json",
                                           "--sealed-arm", "arm1"])):
        new, old = _cli_kwargs(O, argv, d), _cli_kwargs(B, argv, d)
        out[name] = new
        check(new == old, "KB2", f"{name}: kwargs {new} != baseline {old}")
    kl = _cli_kwargs(O, ["--pool-source", "legacy"] + K2_FLAGS, d)
    check(kl == {}, "KB2", f"legacy with the K2 flags passes {kl}")
    ctor = O.Chapter13Orchestrator.__init__
    ps = inspect.signature(ctor).parameters
    check(all(ps[n].default is None for n in ("outcome_known_log", "sealed_ledger", "pool_grades")),
          "KB2", "constructor keywords missing or not defaulting to None")
    return out


def _cycle(O, cwd, **ctor):
    """The real Chapter13Orchestrator (real __init__, LLM off) and run_cycle in cwd, with the
    trigger manager's approval side effects stubbed (as tests/test_grading_link.py _orch)."""
    import chapter_13_triggers as Tm
    old = os.getcwd()
    os.chdir(cwd)
    try:
        try:
            orch = O.Chapter13Orchestrator(policies_path=str(cwd / "no_policies.json"), use_llm=False, **ctor)
        except TypeError as e:
            raise Interface(f"Chapter13Orchestrator({sorted(ctor)}): {e}")
        approvals = []
        mgr = object.__new__(Tm.Chapter13TriggerManager)
        mgr.policies = {}
        mgr.cooldown = Tm.CooldownState()
        mgr.increment_run_counter = lambda: None
        mgr.request_approval = lambda ev: approvals.append(ev)
        orch.trigger_manager = mgr
        orch._detect_hit_regression = lambda _d: False
        orch._log_cycle = lambda _r: None
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            res = orch.run_cycle()
    finally:
        os.chdir(old)
    return res, orch


def test_KB3_separate_stream():
    """K2 separation (plan G-K8): a cycle of the real orchestrator in a 'real tree' directory with
    --pool-source sealed and the K2 paths (plus --dataset-pointer) set to a separate stream's root
    grades that stream (counted, known time from the stream's own log) and leaves every file of the
    real tree byte-identical (its ledger, grades, known log and pointer)."""
    O = ORC()
    base = fresh("kb3")
    real, prac = base / "real", base / "practice" / "s1"
    real.mkdir(parents=True)
    stream_root(real, None)                    # the real tree's own files (no known line for the target)
    rec = stream_root(prac, T["k_early"])
    before = tree_sha(real)
    pp = prac / "predictions"
    res, orch = _cycle(O, real, pool_source="sealed", dataset_pointer=str(prac / "daily3_current.json"),
                       outcome_known_log=str(pp / "outcome_known.jsonl"),
                       sealed_ledger=str(pp / "sealed_pools.jsonl"), pool_grades=str(pp / "pool_grades.jsonl"))
    gs = [g for g in read_grades(pp / "pool_grades.jsonl") if g.get("record_sha256") == rec["record_sha256"]]
    states = [g.get("state") for g in gs]
    check(states == ["GRADED_HIT"], "KB3", f"stream grades {states} (cycle {res.get('outcome')})")
    check(gs[0].get("outcome_known_utc", "").startswith(T["k_early"][:19]), "KB3",
          f"known time {gs[0].get('outcome_known_utc')} is not the stream's")
    after = tree_sha(real)
    changed = sorted(k for k in set(before) | set(after)
                     if before.get(k) != after.get(k) and not k.startswith(("post_draw_diagnostics",
                                                                             "diagnostics_history",
                                                                             ".previous_diagnostics")))
    check(changed == [], "KB3", f"real-tree files changed: {changed}")
    return {"states": states, "real_tree_changed": changed, "outcome": res.get("outcome")}


# ======================================================================= GATES: K5 =========
def _grade_unit(pub_dir, grading_rows, ident, known):
    P = PC()
    rec = make_record(pool_hit())
    return P.grade_record(rec, grading_rows, ident, V1, publications=P.Publications([pub_dir]),
                          sealed_utc=T["seal"], outcome_known={TARGET: known})


def test_KC1_order_grading_version():
    """K5 on the grading version: seal < known; grading version (first holder of the target)
    published after the known time -> counted; AT the known time -> counted; before it ->
    ERROR_SEAL_UNPROVEN 'intake order not shown' (not final)."""
    P = PC()
    d = fresh("kc1")
    s1, _ = publish(d, V1, T["v1"])
    publish(d, V2, T["v2"], s1)
    ident = identity(V2, T["v2"], s1)
    out = {}
    for name, known in (("after", T["k_early"]), ("at", T["v2"]), ("before", T["k_late"])):
        g = _grade_unit(d, V2, ident, known)
        out[name] = (g["state"], g.get("reason"))
    check(out["after"][0] == "GRADED_HIT", "KC1", f"published after known: {out['after']}")
    check(out["at"][0] == "GRADED_HIT", "KC1", f"published at known: {out['at']}")
    check(out["before"][0] == "ERROR_SEAL_UNPROVEN" and "intake order" in (out["before"][1] or ""),
          "KC1", f"published before known: {out['before']}")
    check("ERROR_SEAL_UNPROVEN" not in P.FINAL_STATES, "KC1", "unproven is final")
    return out


def test_KC2_order_earlier_holder():
    """K5 on the publication records: the grading version v3 is published after the known time,
    but an earlier version v2 that holds the target was published between the seal and the known
    time -> ERROR_SEAL_UNPROVEN. A version published before the known time that cannot be read
    (content does not match its digest) -> ERROR_SEAL_UNPROVEN; the same broken file published
    after the known time changes nothing (counted)."""
    d = fresh("kc2")
    s1, _ = publish(d, V1, T["v1"])
    s2, _ = publish(d, V2, T["v2"], s1)
    V3 = rows_of(KEYS_V2 + [dkey(N_DAYS, "evening")])
    publish(d, V3, T["v3"], s2)
    ident = identity(V3, T["v3"], s2)
    out = {}
    g = _grade_unit(d, V3, ident, T["k_late"])                 # v2 (21:00) < known (22:00) < v3
    out["earlier_holder"] = (g["state"], g.get("reason"))
    check(g["state"] == "ERROR_SEAL_UNPROVEN" and "intake order" in (g.get("reason") or ""), "KC2",
          f"earlier holder before known: {out['earlier_holder']}")
    # broken records: a lineage that skips v2 (v1 -> v3 directly) plus one unreadable file
    for name, when, exp in (("broken_before_known", "2000-01-11T21:30:00.000000Z", "ERROR_SEAL_UNPROVEN"),
                            ("broken_after_known", "2000-01-11T23:00:00.000000Z", "GRADED_HIT")):
        e = fresh(f"kc2_{name}")
        s1, _ = publish(e, V1, T["v1"])
        publish(e, V3, T["v3"], s1)
        stamp = when.replace("-", "").replace(":", "").replace(".", "")[:21]
        (e / f"daily3-{stamp}Z-{'0' * 12}.json").write_bytes(b"[]")
        g = _grade_unit(e, V3, identity(V3, T["v3"], s1), T["k_late"])
        out[name] = (g["state"], g.get("reason"))
        check(g["state"] == exp, "KC2", f"{name}: {out[name]} (expected {exp})")
    return out


def test_KC3_order_through_chapter13():
    """K5 through Chapter 13 (generate_diagnostics, sealed, the real sealer and K1 fixtures): the
    known line is later than v2's publication -> the grade line is ERROR_SEAL_UNPROVEN 'intake
    order not shown' and nothing is counted; the same stream with the known line before v2's
    publication -> GRADED_HIT counted."""
    out = {}
    for name, known, exp in (("late_known", T["k_late"], "ERROR_SEAL_UNPROVEN"),
                             ("in_order", T["k_early"], "GRADED_HIT")):
        d = fresh(f"kc3_{name}")
        rec = stream_root(d, known)
        PC()
        m = C13()
        cwd = os.getcwd()
        os.chdir(d)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                diag = m.generate_diagnostics(pool_source="sealed")
        finally:
            os.chdir(cwd)
        gs = [g for g in read_grades(d / "predictions" / "pool_grades.jsonl")
              if g.get("record_sha256") == rec["record_sha256"]]
        sm = (diag.get("sealed_grading") or {}).get("summary_current") or {}
        out[name] = ([g.get("state") for g in gs], sm.get("graded"))
        check([g.get("state") for g in gs] == [exp], "KC3", f"{name}: {out[name]}")
        if exp == "ERROR_SEAL_UNPROVEN":
            check("intake order" in (gs[0].get("reason") or "") and not sm.get("graded"), "KC3",
                  f"{name}: reason {gs[0].get('reason')!r}, counted {sm.get('graded')}")
        else:
            check(sm.get("graded") == 1, "KC3", f"{name}: counted {sm.get('graded')}")
    return out


GATES = [test_KA1_line_format, test_KA2_new_keys_only_and_checks, test_KA3_fsync, test_KA4_lock,
         test_KA5_crash_every_byte, test_KB1_cli_passes_paths, test_KB2_defaults_unchanged,
         test_KB3_separate_stream, test_KC1_order_grading_version, test_KC2_order_earlier_holder,
         test_KC3_order_through_chapter13]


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
    except Exception as e:  # noqa: BLE001 — every outcome is reported, none hidden
        tb = traceback.format_exc(limit=4)
        return {"gate": fn.__name__, "status": "FAIL", "class": classify(e),
                "error": f"{type(e).__name__}: {e}"[:600], "tb": tb[-900:] if classify(e) == "CRASH" else None}


def _gate_id(fn):
    return fn.__name__.split("_")[1]


def main(argv):
    WORK.mkdir(parents=True, exist_ok=True)
    if "--mutants" in argv:
        i = argv.index("--mutants")
        only = argv[i + 1].split(",") if i + 1 < len(argv) and argv[i + 1].startswith("M") else None
        return run_mutants(only)
    sel = GATES
    if "--only" in argv:
        pfx = argv[argv.index("--only") + 1]
        sel = [g for g in GATES if _gate_id(g).startswith(pfx)]
    results = []
    for fn in sel:
        t = time.time()
        r = run_gate(fn)
        r["seconds"] = round(time.time() - t, 2)
        results.append(r)
        line = f"{r['status']:4s} {fn.__name__:40s} {r['seconds']:7.2f}s"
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
    """Each mutant against its credited gate, in a fresh process. KILLED = the gate failed on its
    own tag and the mutated line was replaced. Gates must pass unmutated first."""
    rows, unmutated = [], {}

    def _plain(gid):
        if gid not in unmutated:
            env0 = dict(os.environ, OK_SELFTEST_DIR=str(WORK / f"plain_{gid}"), CUDA_VISIBLE_DEVICES="")
            env0.pop("OK_MUTANT", None)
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
        env = dict(os.environ, OK_MUTANT=mid, OK_SELFTEST_DIR=str(WORK / f"mut_{mid}"), CUDA_VISIBLE_DEVICES="")
        p = subprocess.run([PY, "-u", __file__, "--only", gid], capture_output=True, text=True, env=env, timeout=1800)
        line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT_JSON ")), None)
        if line is None:
            rows.append((mid, gid, desc, "ERROR", p.stderr[-300:]))
            print(f"{mid} {gid} ERROR  {p.stderr[-300:]}", flush=True)
            continue
        res = json.loads(line[len("RESULT_JSON "):])
        stat = res["status"][0] if res["status"] else (gid, "NONE", "")
        if res["hits"] == 0:
            verdict = "NOT APPLIED (mutated line not found)"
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
