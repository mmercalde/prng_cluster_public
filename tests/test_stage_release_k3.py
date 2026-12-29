#!/usr/bin/env python3
"""
Self-test for K3 of the outcome-known log plan: the candidate pointer, the stage-and-release
tool scripts/stage_release.py, and the K1 items Beta set as due before an intake relies on K1.
CPU only, synthetic draws only.

Plan:   docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md §2, §3 (K3), §4 (G-K2..G-K5).
Beta:   docs/exchange/from_beta/X-OUTCOME-K125_R1_BETA_REVIEW.md Finding 2, Finding 3, Finding 4, Q5.
Owner:  grade before release (logs/e2e_session/OWNER_RULING_next_work_20261126.txt:9-12).

  KD1  Finding 2a  a retry after a failed log fsync syncs the log before it returns success
  KD2  Finding 2b  a directory fsync error is raised; a retry syncs the directory again
  KD3  Finding 4   a torn (or never written) first known line keeps the first cutoff on retry
  KD4  Q5 / G-K3   the intake takes known_utc itself, before the read; run_id is made inside;
                   source is checked against a grammar; no value reaches the log
  KD5  Finding 3   a digest-matching version with a malformed key gives a per-target error
  KD6  Q1 (Beta)   two intakes on one log are serialised (fetch to durable append)
  KE1  --dry-run is the default, writes nothing and never opens the vault
  KE2  G-K2        every value-bearing write of --stage starts after the known line is fsynced
  KE3  G-K4        no draw value in any log line, pointer, release record, stdout or stderr
  KE4  G-K5        one draw: seal -> stage -> Chapter 13 on the candidate -> release; a grade
                   against the release pointer does not release; a seal after stage is NOT_FROZEN
  KE5  refusals: no grade, wrong version, wrong arm, delay, lineage, no known line, pending
                   candidate, real-tree guards, vault inside the root
  KE6  release crash: pointer replace fails -> nothing released; record cut -> recovered;
                   (c) Beta X-ITEM6 R1 F3: 'released' append fails, then a NEW stage runs
                   before any retry: stage finishes the record under the lock; one completed
                   record per moved pointer, grade refs kept
  KE7  lane A interface candidate_status(); Publications sees the candidate's version file
  KE8  a step that WATCHER starts in a practice workspace has the card setting WATCHER was given
  KE9  the tool run as a program hides the card before the project modules load
  KE10 items 52/53: Chapter 13 on a stream whose own switch is on: sealed a second before the draw
                   time counts (draw_time_utc recorded), exactly at or a second after it is
                   ERROR_NOT_FROZEN although the outcome became known only later; midday and evening
                   and the two days the clocks change; an unreadable config or a session with no time
                   grades nothing and fails
  KE11 items 52/53: without the switch every grade line is the same as on 9691f25 (K3_BASE_TREE, or
                   git show 9691f25)
  KX0  CONTROL (not a gate): default byte-identity against the base pool_contract

Run:  python3 -u tests/test_stage_release_k3.py                 all gates
      python3 -u tests/test_stage_release_k3.py --only KD1      one gate (prefix match)
      python3 -u tests/test_stage_release_k3.py --mutants       every mutant against its gate
      python3 -u tests/test_stage_release_k3.py --mutants MS01  some mutants

Mutants are one-line (or one-block) weakenings, applied in memory, never written as .py. A
mutant is KILLED only if its credited gate fails on that gate's own tag and the mutated text was
found (hit counter > 0). Outputs under K3_SELFTEST_DIR (default <repo>/data/stage_release_k3_selftest/
<stamp>/); no .py file is written there. Draw values come from a seeded rng. Nothing here
measures hit rate.
"""
import contextlib
import errno
import hashlib
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import types
from datetime import date, timedelta, datetime, timezone
from pathlib import Path
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO = Path(__file__).resolve().parents[1]
CODE = Path(os.environ.get("K3_CODE_ROOT", REPO)).resolve()
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(CODE))
PY = sys.executable
BASELINE_REV = os.environ.get("K3_BASELINE_REV", "2eb65de")
WORK = Path(os.environ.get("K3_SELFTEST_DIR",
                           REPO / "data" / "stage_release_k3_selftest" / time.strftime("run_%Y%m%dT%H%M%S")))
MUTANT = os.environ.get("K3_MUTANT") or None
MUT_HITS = {"n": 0}


class Missing(Exception):
    """The function or file under test does not exist."""


def check(cond, tag, msg=""):
    if not cond:
        raise AssertionError(f"[{tag}] {msg}")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ===================================================================== MUTANTS =============
PCF, SRF = "pool_contract.py", "scripts/stage_release.py"
MUTANTS = {
    "MS01": (PCF, "            _fsync_file_strict(lp)\n", "            pass\n",
             "KD1", "K1 retry with nothing new returns without syncing the log"),
    "MS02": (PCF, "        _fsync_dir_strict(lp)\n    return new", "        _fsync_dir(lp)\n    return new",
             "KD2", "K1 directory fsync errors are swallowed again"),
    "MS03": (PCF, "        adopted = open_intake_intents(lp)", "        adopted = []",
             "KD3", "intake ignores an earlier open intent (first cutoff lost)"),
    "MS04": (PCF, "        cutoff = min([t_req] + [t for _r, t in adopted], key=parse_utc)",
             "        cutoff = min([clock()] + [t for _r, t in adopted], key=parse_utc)",
             "KD4", "known_utc taken after the read, not at the pre-request boundary"),
    "MS05": (PCF, "    if not isinstance(source, str) or not INTAKE_SOURCE_RE.match(source):",
             "    if not isinstance(source, str):",
             "KD4", "intake source not checked against its grammar"),
    "MS06": (PCF, "                    if not isinstance(r[\"date\"], str) or not isinstance(r[\"session\"], str):\n"
                  "                        raise ValueError(\"a row's date/session is not a string\")\n",
             "", "KD5", "Publications.info key shape check removed (TypeError escapes)"),
    "MS07": (PCF, "    with file_lock(intake_lock_path(lp)):", "    with contextlib.nullcontext():",
             "KD6", "intakes not serialised"),
    "MS08": (SRF, "        info, row = PC.outcome_known_intake(p[\"known\"], _vault_reader(vault, last),\n"
                  "                                            source=f\"practice:{a.stream_id}\")",
             "        _k, row = _vault_reader(vault, last)()\n"
             "        info = {\"keys_read\": _k, \"known_utc\": PC.utc_now_z(), \"run_id\": \"m\", \"adopted\": []}",
             "KE2", "stage reads the vault outside the intake (no known line before the version file)"),
    "MS09": (SRF, "        if not g:\n            missing.append(k)", "        if False:\n            missing.append(k)",
             "KE4", "release without a grade line"),
    "MS10": (SRF, "             and x.get(\"grading_version_id\") == cand.version_id\n"
                  "             and x.get(\"grading_dataset_sha256\") == cand.sha256\n", "",
             "KE4", "release accepts a grade made against another version (e.g. the release pointer)"),
    "MS11": (SRF, "    if not eligible and not (waiting or hard):", "    if False:",
             "KE5", "release delay not checked"),
    "MS12": (SRF, '        if cand.sha256 != cur.sha256:\n            publication = _publication_state(a, p, cur, policy, cand=cand)',
             '        if False:\n            publication = _publication_state(a, p, cur, policy, cand=cand)',
             "KE5", "stage overwrites a pending unreleased candidate"),
    "MS13": (SRF, "    if (r / LEGACY_ALIAS_NAME).exists():", "    if False:",
             "KE5", "real-tree guard (legacy alias) removed"),
    "MS14": (SRF, "    say(f\"[stage] staged {_key_txt(key)} as candidate", "    say(f\"[stage] staged {row} as candidate",
             "KE3", "stage prints the staged row"),
    "MS15": (SRF, '            _append_line(p["release"], dict(decision, phase="releasing"))\n', "            pass\n",
             "KE6", "release writes no 'releasing' line before the pointer move"),
    "MS16": (SRF, "def do_dry_run(a):\n    p = guard_root(a.root, a.stream_id)",
             "def do_dry_run(a):\n    p = guard_root(a.root, a.stream_id); PC.file_lock(p[\"lock\"]).__enter__()",
             "KE1", "dry-run takes the stage lock (writes a file)"),
    "MS17": (SRF, "    pending = cand is not None and cand.sha256 != cur.sha256",
             "    pending = cand is not None", "KE7", "candidate_status reports a released candidate as pending"),
    "MS18": (SRF, "    if cand.dataset_lineage_id != cur.dataset_lineage_id or cand.predecessor_sha256 != cur.sha256:",
             "    if False:", "KE5", "release does not check the same-lineage successor"),
    "MS19": (SRF, "    if nk:\n        raise EvidenceFault(\"INTAKE_RECEIPT_MISSING\", \"intake log\"", "    if False:\n        raise EvidenceFault(\"INTAKE_RECEIPT_MISSING\", \"intake log\"",
             "KE5", "release without an outcome-known line"),
    "MS20": (SRF, "    if vp == r or r in vp.parents:", "    if False:", "KE5", "vault inside the root accepted"),
    "MS21": (SRF, "        reconciled = _reconcile_release_record(p, cur)\n", "        reconciled = False\n",
             "KE6", "stage does not finish the released pointer's release record (Beta X-ITEM6 F3)"),
    "MS22": (SRF, '    vault = _vault_path(a.source, p["root"])\n    policy = _release_context(a, p)\n',
             '    vault = _vault_path(a.source, p["root"])\n    policy = _release_context(a, p)\n'
             '    _reconcile_release_record(p, read_pointer(p["current"], a.stream_id))\n',
             "KE6", "stage reconciles the release record outside the stage lock (Beta X-ITEM6 F3)"),
}


def _load_from_source(fname, modname):
    path = CODE / fname
    if not path.is_file():
        raise Missing(f"{path} does not exist")
    src = path.read_text(encoding="utf-8")
    m = MUTANTS.get(MUTANT)
    if m and m[0] == fname and m[1] in src:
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
        _MODS["pc"] = _load_from_source(PCF, "pool_contract")
    return _MODS["pc"]


def SR():
    if "sr" not in _MODS:
        PC()
        _MODS["sr"] = _load_from_source(SRF, "stage_release")
    return _MODS["sr"]


def C13():
    if "c13" not in _MODS:
        PC()
        import chapter_13_diagnostics as m     # imports pool_contract at call time (sys.modules)
        _MODS["c13"] = m
    return _MODS["c13"]


def need(mod, name):
    f = getattr(mod, name, None)
    if f is None:
        raise Missing(f"{mod.__name__} has no {name}")
    return f


def baseline_pc():
    if "pc_base" not in _MODS:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASELINE_REV}:pool_contract.py"],
                             capture_output=True, check=True).stdout.decode("utf-8")
        mod = types.ModuleType("pool_contract_baseline")
        mod.__file__ = str(CODE / "pool_contract.py")
        exec(compile(src, f"{BASELINE_REV}:pool_contract.py", "exec"), mod.__dict__)
        _MODS["pc_base"] = mod
    return _MODS["pc_base"]


# ================================================================== synthetic data =========
D0 = date(2000, 1, 1)
N_DAYS = 10


def dkey(day, session):
    return ((D0 + timedelta(days=day)).isoformat(), session)


def _values(seed=20261130 + 3):
    import random
    rng = random.Random(seed)
    vals, used = {}, set()
    for d in range(N_DAYS + 4):
        for s in ("midday", "evening"):
            v = rng.randrange(100, 1000)
            while v in used:
                v = rng.randrange(100, 1000)
            used.add(v)
            vals[dkey(d, s)] = v
    return vals


VAL = _values()


def rows_of(keys):
    return [{"date": d, "session": s, "draw": VAL[(d, s)]} for (d, s) in keys]


def pairs(d0, d1):
    out = []
    for d in range(d0, d1):
        out += [dkey(d, "midday"), dkey(d, "evening")]
    return out


KEYS_V1 = pairs(0, N_DAYS)
TARGET = dkey(N_DAYS, "midday")
NEXT2 = dkey(N_DAYS, "evening")
V1 = rows_of(KEYS_V1)
V2 = rows_of(KEYS_V1 + [TARGET])
T = {"v1": "2000-01-11T08:00:00.000000Z", "pre": "2000-01-11T08:15:00.000000Z",
     "k1": "2000-01-11T08:30:00.000000Z", "seal": "2000-01-11T09:00:01.000000Z",
     "bad": "2000-01-11T10:00:00.000000Z", "k2": "2000-01-11T20:00:00.000000Z",
     "v2": "2000-01-11T21:00:00.000000Z"}
LINEAGE = "practice-k3t-L001"
STREAM = "k3t"


def fresh(name):
    d = WORK / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def publish(pubdir, rows, when, predecessor=None, pointer="daily3_current.json", lineage=LINEAGE):
    pubdir.mkdir(parents=True, exist_ok=True)
    body = json.dumps(rows).encode()
    sha = sha256_bytes(body)
    stamp = when.replace("-", "").replace(":", "").replace(".", "")[:21]
    version_id = f"daily3-{stamp}Z-{sha[:12]}"
    (pubdir / f"{version_id}.json").write_bytes(body)
    if pointer:
        ptr = {"manifest_schema_version": 1, "version_id": version_id, "filename": f"{version_id}.json",
               "sha256": sha, "size_bytes": len(body), "record_count": len(rows),
               "published_utc": when, "dataset_lineage_id": lineage, "predecessor_sha256": predecessor,
               "first_draw": {"date": rows[0]["date"], "session": rows[0]["session"]},
               "last_draw": {"date": rows[-1]["date"], "session": rows[-1]["session"]},
               "notes": "synthetic, tests/test_stage_release_k3.py"}
        (pubdir / pointer).write_text(json.dumps(ptr, indent=2))
    return sha, version_id


def make_record(pool, gen, arm="step6_k20"):
    v1sha = sha256_bytes(json.dumps(V1).encode())
    return PC().build_pool_record(arm_id=arm, settings={"selftest": "k3"}, dataset_sha256=v1sha,
                                  history_rows=V1, target_date=TARGET[0], target_session=TARGET[1],
                                  pool=pool, k_requested=len(pool), generated_at_utc=gen)


def pool_hit(k=20):
    v = VAL[TARGET]
    return [v] + [(v + 1 + j) % 1000 for j in range(k - 1)]


def grade_due(d, pointer="daily3_current.json", arm="step6_k20", c13=None, **more):
    pred = d / "predictions"
    _p, _a, blk = (c13 or C13()).load_sealed_grading(dataset_pointer=str(d / pointer),
                                                     sealed_ledger=str(pred / "sealed_pools.jsonl"),
                                                     pool_grades=str(pred / "pool_grades.jsonl"),
                                                     sealed_arm=arm,
                                                     outcome_known_log=str(pred / "outcome_known.jsonl"), **more)
    return blk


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


def tree_sha(d, locks=True):
    """{relative path: sha256}; locks=False leaves out the empty advisory *.lock files."""
    return {str(p.relative_to(d)): sha256_bytes(p.read_bytes()) for p in sorted(Path(d).rglob("*"))
            if p.is_file() and (locks or p.suffix != ".lock")}


def counter_clock(stamps):
    it = iter(stamps)
    calls = []

    def clock():
        s = next(it)
        calls.append(s)
        return s
    clock.calls = calls
    return clock


class Crash(Exception):
    pass


def fsync_spy(fail=None):
    """Patch for os.fsync: records (target, size); fail(target) -> True raises EIO once per call."""
    real = os.fsync
    events = []

    def spy(fd):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            target = "?"
        if fail is not None and fail(target):
            events.append((target, "EIO"))
            raise OSError(errno.EIO, "injected EIO")
        events.append((target, os.fstat(fd).st_size if os.path.isfile(target) else None))
        return real(fd)
    return spy, events


# ======================================================================= Beta K1 items =======
def test_KD1_retry_after_failed_file_fsync():
    """Finding 2a: EIO at the log fsync after the flush -> the call raises; the line is readable;
    a retry with the same key must fsync the log (at its full size) and the directory before it
    returns success; a retry whose fsync fails again must raise."""
    P = PC()
    d = fresh("kd1")
    log = d / "outcome_known.jsonl"
    k = dkey(2, "midday")
    state = {"n": 0}

    def fail_log_once(target):
        if target == str(log.resolve()) and state["n"] == 0:
            state["n"] += 1
            return True
        return False
    spy, ev = fsync_spy(fail_log_once)
    raised = False
    with mock.patch.object(P.os, "fsync", spy):
        try:
            P.append_outcome_known(log, [k], T["k1"], source="s", run_id="r1")
        except OSError:
            raised = True
    check(raised, "KD1", "a failed log fsync did not raise")
    check(P.OutcomeKnown(log).known(k) is not None, "KD1", "fixture: line not visible after the failed fsync")
    spy, ev = fsync_spy()
    with mock.patch.object(P.os, "fsync", spy):
        got = P.append_outcome_known(log, [k], T["k2"], source="s", run_id="r2")
    size = log.stat().st_size
    log_ok = [e for e in ev if e[0] == str(log.resolve()) and e[1] == size]
    dir_ok = [e for e in ev if e[0] == str(d.resolve())]
    check(got == [], "KD1", f"retry wrote {got}")
    check(log_ok, "KD1", f"retry returned without syncing the log at its size {size} ({ev})")
    check(dir_ok, "KD1", f"retry returned without syncing the directory ({ev})")
    spy, ev = fsync_spy(lambda t: t == str(log.resolve()))
    raised2 = False
    with mock.patch.object(P.os, "fsync", spy):
        try:
            P.append_outcome_known(log, [k], T["k2"], source="s", run_id="r3")
        except OSError:
            raised2 = True
    check(raised2, "KD1", "a retry whose log fsync fails returned success")
    return {"retry_log_fsyncs": len(log_ok), "retry_dir_fsyncs": len(dir_ok)}


def test_KD2_directory_fsync_error_propagates():
    """Finding 2b: EIO at the directory fsync of a new log -> the call raises (not swallowed);
    a retry (file now exists, nothing new) fsyncs the directory again before success."""
    P = PC()
    d = fresh("kd2")
    log = d / "sub" / "outcome_known.jsonl"
    k = dkey(3, "midday")
    state = {"n": 0}

    def fail_dir_once(target):
        if target == str(log.parent.resolve()) and state["n"] == 0:
            state["n"] += 1
            return True
        return False
    spy, ev = fsync_spy(fail_dir_once)
    raised = False
    with mock.patch.object(P.os, "fsync", spy):
        try:
            P.append_outcome_known(log, [k], T["k1"], source="s", run_id="r1")
        except OSError:
            raised = True
    check(state["n"] == 1, "KD2", f"fixture: the directory fsync was never reached ({ev})")
    check(raised, "KD2", "a failed directory fsync was swallowed (the call returned success)")
    spy, ev = fsync_spy()
    with mock.patch.object(P.os, "fsync", spy):
        P.append_outcome_known(log, [k], T["k2"], source="s", run_id="r2")
    check(any(e[0] == str(log.parent.resolve()) for e in ev), "KD2",
          f"retry did not fsync the directory ({ev})")
    return {"raised": raised}


def _stream(d, seal_at, gen_at):
    """v1 (published T.v1), the seal for TARGET (receipt at seal_at), K1 lines for V1's keys."""
    s1, _ = publish(d, V1, T["v1"])
    pred = d / "predictions"
    rec = make_record(pool_hit(), gen_at)
    PC().append_sealed(pred / "sealed_pools.jsonl", [rec], _now=lambda: seal_at)
    PC().append_outcome_known(pred / "outcome_known.jsonl", KEYS_V1, T["v1"], source="practice:k3t",
                              run_id="fixture-v1")
    return s1


def test_KD3_torn_first_line_keeps_cutoff():
    """Finding 4: intake 1 at 08:30 reads TARGET and stops (a) inside the known-line write (torn
    tail) or (b) after the read, before any known byte. A seal is made at 09:00:01 (between the
    first read and the retry). The retry intake at 20:00 must keep 08:30 as the known time, so
    that seal grades ERROR_NOT_FROZEN at the 21:00 publication. A seal made before the first
    read (08:15) still grades GRADED_HIT."""
    P = PC()
    intake = need(P, "outcome_known_intake")
    out = {}
    for case in ("torn", "no_byte"):
        for seal, want in ((T["seal"], "ERROR_NOT_FROZEN"), (T["pre"], "GRADED_HIT")):
            d = fresh(f"kd3_{case}_{seal[11:13]}{seal[14:16]}")
            gen = "2000-01-11T08:10:00.000000Z" if seal == T["pre"] else "2000-01-11T09:00:00.000000Z"
            s1 = _stream(d, seal, gen)
            log = d / "predictions" / "outcome_known.jsonl"
            real_append = P.append_outcome_known

            def crashing(lp, keys, ku, *, source, run_id):
                if case == "torn":
                    line = json.dumps(dict(P.outcome_known_line(keys[0][0], keys[0][1], ku), source=source,
                                           run_id=run_id), sort_keys=True, separators=(",", ":")).encode()
                    with open(lp, "ab") as f:
                        f.write(line[:len(line) // 2])
                raise Crash()
            with mock.patch.object(P, "append_outcome_known", crashing):
                try:
                    intake(log, lambda: ([TARGET], None), source="practice:k3t",
                           _now=counter_clock([T["k1"]]))
                except Crash:
                    pass
            check(P.OutcomeKnown(log).known(TARGET) is None, "KD3", f"{case}: fixture wrote a whole line")
            check(real_append is P.append_outcome_known, "KD3", "fixture: patch not undone")
            info, _ = intake(log, lambda: ([TARGET], None), source="practice:k3t",
                             _now=counter_clock([T["k2"]]))
            publish(d, V2, T["v2"], s1)
            blk = grade_due(d)
            g = blk["due_grade"] or {}
            check(P.OutcomeKnown(log).known(TARGET) == P.parse_utc(T["k1"]), "KD3",
                  f"{case}: retry stamped {info.get('known_utc')}, not the first cutoff {T['k1']}")
            check(g.get("state") == want, "KD3",
                  f"{case}, seal {seal}: grade {g.get('state')} ({g.get('reason')}), want {want}")
            out[f"{case}/{seal[11:19]}"] = g.get("state")
    return out


def test_KD4_controlled_boundary():
    """Q5 and G-K3: outcome_known_intake has no known_utc or run_id parameter; known_utc is a
    clock reading taken before read_keys is entered (injected clock); run_id is made inside and
    differs between intakes; source must match the grammar (bad sources refused, no byte
    written); the payload (a value) never reaches the log; an error names no value."""
    P = PC()
    intake = need(P, "outcome_known_intake")
    ps = inspect.signature(intake).parameters
    check("known_utc" not in ps and "run_id" not in ps, "KD4", f"caller can supply {list(ps)}")
    d = fresh("kd4")
    log = d / "predictions" / "outcome_known.jsonl"
    stamps = [f"2000-01-12T0{i}:00:00.000000Z" for i in range(1, 9)]
    clock = counter_clock(stamps)
    seen = {}
    val = VAL[TARGET]

    def read_keys():
        seen["calls_at_entry"] = list(clock.calls)
        return [TARGET], {"date": TARGET[0], "session": TARGET[1], "draw": val}
    info, payload = intake(log, read_keys, source="practice:k3t", _now=clock)
    check(payload["draw"] == val, "KD4", "payload not handed back")
    check(seen["calls_at_entry"] and info["known_utc"] in seen["calls_at_entry"], "KD4",
          f"known_utc {info['known_utc']} is not a clock reading taken before the read "
          f"({seen['calls_at_entry']})")
    check(P.OutcomeKnown(log).known(TARGET) == P.parse_utc(info["known_utc"]), "KD4", "log time differs")
    info2, _ = intake(log, lambda: ([NEXT2], None), source="practice:k3t", _now=clock)
    check(info["run_id"] != info2["run_id"] and info["run_id"].startswith("intake-"), "KD4",
          f"run ids {info['run_id']} {info2['run_id']}")
    raw = log.read_bytes()
    check(not re.search(rb"(?<![0-9A-Za-z])%d(?![0-9A-Za-z])" % val, raw) and b'"draw"' not in raw,
          "KD4", "a value reached the log")
    allowed = {"tfm.e2e.outcome_known.v1": {"schema", "date", "session", "known_utc", "source", "run_id"},
               "tfm.e2e.outcome_known_intent.v1": {"schema", "run_id", "source", "t_req"},
               "tfm.e2e.outcome_known_intent_done.v1": {"schema", "run_id", "resolves", "keys_read",
                                                        "keys_written"}}
    for ln in raw.split(b"\n")[:-1]:
        o = json.loads(ln)
        check(set(o) == allowed.get(o.get("schema"), set()), "KD4", f"line fields {sorted(o)}")
    refused = 0
    d2 = fresh("kd4_bad")
    for src in ("x", "", "practice:", "practice:BAD", "practice:s1;rm", "fetch:", None, "backfill_floor"):
        try:
            intake(d2 / "ok.jsonl", lambda: ([TARGET], None), source=src)
        except (ValueError, TypeError):
            refused += 1
    check(refused == 8 and not (d2 / "ok.jsonl").exists(), "KD4", f"refused {refused} of 8 bad sources")
    d3 = fresh("kd4_err")

    def bad_read():
        raise ValueError("vault row 3 has no valid date/session/draw")
    try:
        intake(d3 / "ok.jsonl", bad_read, source="practice:k3t")
    except ValueError:
        pass
    check(P.open_intake_intents(d3 / "ok.jsonl"), "KD4", "a failed read left no open intent")
    return {"known_utc": info["known_utc"], "refused": refused}


def test_KD5_malformed_publication_key():
    """Finding 3: a correctly named, digest-matching version with an array-valued date, published
    between the seal and the known time, gives a per-target ERROR_SEAL_UNPROVEN, not a TypeError."""
    P = PC()
    d = fresh("kd5")
    s1 = _stream(d, T["seal"], "2000-01-11T09:00:00.000000Z")
    bad = V1 + [{"date": ["2000-01-11"], "session": "midday", "draw": 1}]
    publish(d, bad, T["bad"], pointer=None)
    P.append_outcome_known(d / "predictions" / "outcome_known.jsonl", [TARGET], T["k2"],
                           source="practice:k3t", run_id="fixture-t")
    publish(d, V2, T["v2"], s1)
    try:
        blk = grade_due(d)
    except TypeError as e:
        raise AssertionError(f"[KD5] TypeError escaped the publication scan: {e}")
    g = blk["due_grade"] or {}
    check(g.get("state") == "ERROR_SEAL_UNPROVEN" and "cannot be read" in (g.get("reason") or ""),
          "KD5", f"grade {g.get('state')} ({g.get('reason')})")
    return {"state": g.get("state")}


def test_KD6_intakes_serialised():
    """Beta Q1: two intakes on one log: the second takes its t_req only after the first has made
    its known line durable (fetch to durable append is serialised on one clock)."""
    P = PC()
    intake = need(P, "outcome_known_intake")
    d = fresh("kd6")
    log = d / "predictions" / "outcome_known.jsonl"
    marks = {}

    def slow():
        marks["a_in"] = time.monotonic()
        time.sleep(0.6)
        marks["a_out"] = time.monotonic()
        return [TARGET], None

    def clock_b():
        marks.setdefault("b_clock", time.monotonic())
        return P.utc_now_z()
    errs = []

    def run_a():
        try:
            intake(log, slow, source="practice:k3t")
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e))

    def run_b():
        time.sleep(0.2)
        try:
            intake(log, lambda: ([NEXT2], None), source="practice:k3t", _now=clock_b)
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e))
    th = [threading.Thread(target=run_a), threading.Thread(target=run_b)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    check(not errs, "KD6", f"intake raised {errs}")
    check(marks["b_clock"] >= marks["a_out"], "KD6",
          f"intake B took its time {marks['b_clock'] - marks['a_in']:.2f}s after A entered its read, "
          f"before A finished ({marks['a_out'] - marks['a_in']:.2f}s)")
    return {"b_after_a_s": round(marks["b_clock"] - marks["a_out"], 3)}


# ======================================================================= K3 tool ============
def practice_root(name, delay=0):
    """A practice stream root with one released version (V1), a vault outside it holding TARGET
    and NEXT2, and a delay config."""
    w = fresh(name)
    root = w / "root"
    publish(root, V1, T["v1"])
    vault = w / "vault.json"
    vault.write_text(json.dumps(rows_of([TARGET, NEXT2])))
    dc = w / "delay.json"
    dc.write_text(json.dumps({"schema": "tfm.e2e.release_delay.v1", "release_delay_seconds": delay}))
    return w, root, vault, dc


def run_sr(argv):
    """SR().main(argv) in process; returns (rc, stdout, stderr)."""
    o, e = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
        rc = SR().main(argv)
    return rc, o.getvalue(), e.getvalue()


def base_args(root):
    """These gates check the ordinary release: item 24's wait is off here, whatever the shipped file says."""
    off = WORK / "release_wait_off.json"
    WORK.mkdir(parents=True, exist_ok=True)
    off.write_text('{"schema": "tfm.e2e.release_wait.v1", "enabled": false}')
    return ["--root", str(root), "--stream-id", STREAM, "--release-wait-config", str(off)]


def seal_now(root, arm="step6_k20"):
    rec = make_record(pool_hit(), PC().utc_now_z(), arm=arm)
    PC().append_sealed(root / "predictions" / "sealed_pools.jsonl", [rec])
    return rec


def test_KE1_dry_run_default():
    """--dry-run is the default: with no mode flag the tool reports and writes nothing (tree
    sha256 unchanged, no lock file), and never opens the vault (unreadable vault, open spied);
    with a pending candidate it reports readiness, still writing nothing."""
    need(SR(), "main")
    w, root, vault, dc = practice_root("ke1")
    before = tree_sha(w)
    opened = []
    real_open = open

    def spy_open(f, *a, **k):
        opened.append(str(f))
        return real_open(f, *a, **k)
    with mock.patch("builtins.open", spy_open):
        rc, out, err = run_sr(base_args(root) + ["--source", f"vault:{vault}"])
    check(rc == 0 and "[dry-run]" in out, "KE1", f"rc {rc}, out {out!r} err {err!r}")
    check(tree_sha(w) == before, "KE1", "dry-run changed a file")
    check(not any(str(vault) in x for x in opened), "KE1", "dry-run opened the vault")
    rc, out, err = run_sr(base_args(root) + ["--stage", "--source", f"vault:{vault}"])
    check(rc == 0, "KE1", f"fixture stage rc {rc} {err}")
    before = tree_sha(w)
    rc, out, err = run_sr(base_args(root) + ["--delay-config", str(dc)])
    check(rc == 0 and "pending and not ready" in out, "KE1", f"pending dry-run: rc {rc} {out!r}")
    check(tree_sha(w) == before, "KE1", "dry-run with a pending candidate changed a file")
    h = subprocess.run([PY, str(CODE / SRF), "--help"], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), timeout=120)
    check(h.returncode == 0 and "--dry-run" in h.stdout and "--stage" in h.stdout and "--release" in h.stdout,
          "KE1", "CLI --help does not list the modes")
    return {"files": len(before)}


def test_KE2_write_ahead_order():
    """G-K2: during --stage, the first write-open of any value-bearing file (version temp file,
    candidate pointer temp) happens after the outcome-known log was fsynced at a size that holds
    the target's known line."""
    S = SR()
    w, root, vault, dc = practice_root("ke2")
    log = root / "predictions" / "outcome_known.jsonl"
    events = []
    real_fsync, real_open = os.fsync, open

    def spy_fsync(fd):
        try:
            t = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            t = "?"
        events.append(("fsync", t, os.fstat(fd).st_size if os.path.isfile(t) else None))
        return real_fsync(fd)

    def spy_open(f, mode="r", *a, **k):
        if any(c in mode for c in "wax") and Path(f).name.startswith(".daily3"):
            events.append(("open_w", str(Path(f).resolve()), None))
        return real_open(f, mode, *a, **k)
    S.open = spy_open
    try:
        with mock.patch.object(os, "fsync", spy_fsync):
            rc, out, err = run_sr(base_args(root) + ["--stage", "--source", f"vault:{vault}"])
    finally:
        del S.open
    check(rc == 0, "KE2", f"stage rc {rc} {err}")
    raw = log.read_bytes() if log.is_file() else b""
    end = None
    off = 0
    for ln in raw.split(b"\n")[:-1]:
        off += len(ln) + 1
        try:
            o = json.loads(ln)
        except ValueError:
            continue
        if o.get("schema") == "tfm.e2e.outcome_known.v1" and (o["date"], o["session"]) == TARGET:
            end = off
            break
    check(end is not None, "KE2", "no known line for the staged key")
    first_w = next((i for i, e in enumerate(events) if e[0] == "open_w"), None)
    check(first_w is not None, "KE2", f"fixture: no value-bearing write seen ({events})")
    synced = [i for i, e in enumerate(events) if e[0] == "fsync" and e[1] == str(log.resolve())
              and e[2] is not None and e[2] >= end]
    check(synced and synced[0] < first_w, "KE2",
          f"value-bearing write at event {first_w} before the known line was fsynced ({synced[:1]})")
    return {"first_value_write_event": first_w, "known_fsync_event": synced[0]}


def test_KE3_no_values():
    """G-K4: across stage, Chapter 13 grading, release and dry-run, no vault value appears in
    stdout/stderr, the outcome-known log, either pointer or the release record (version files
    hold values by design and are excluded)."""
    w, root, vault, dc = practice_root("ke3")
    vals = [VAL[TARGET], VAL[NEXT2]]
    seal_now(root)
    outs = []
    for argv in (base_args(root) + ["--stage", "--source", f"vault:{vault}"],
                 base_args(root) + ["--delay-config", str(dc)]):
        outs.append(run_sr(argv))
    grade_due(root, pointer="daily3_candidate.json")
    for argv in (base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", "step6_k20"],
                 base_args(root) + ["--stage", "--source", f"vault:{vault}"],
                 base_args(root) + ["--delay-config", str(dc)]):
        outs.append(run_sr(argv))
    check(outs[0][0] == 0 and outs[2][0] == 0, "KE3", f"fixture rcs {[o[0] for o in outs]}")
    pid = str(os.getpid())

    def has_val(txt):
        return any(str(v) != pid and re.search(r"(?<![0-9A-Za-z])%d(?![0-9A-Za-z])" % v, txt) for v in vals)
    for rc, o, e in outs:
        check(not has_val(o + e) and "'draw'" not in o + e and '"draw"' not in o + e, "KE3",
              f"a value reached stdout/stderr: {o!r} {e!r}")
    for f in ("daily3_current.json", "daily3_candidate.json", "predictions/outcome_known.jsonl",
              "predictions/release_record.jsonl"):
        txt = (root / f).read_text()
        check(not has_val(txt) and '"draw"' not in txt, "KE3", f"a value reached {f}")
    return {"outputs": len(outs)}


def test_KE4_loop_one_draw():
    """G-K5: arm step6_k20 seals TARGET before --stage; arm late_k20 seals after it. --stage
    makes the candidate. Chapter 13 on daily3_current.json (the release) writes a PENDING line for
    the target against the old version: --release must stay NOT READY (MK7: grade after release).
    Chapter 13 on daily3_candidate.json grades step6_k20 GRADED_HIT with outcome_known_utc set and
    late_k20 ERROR_NOT_FROZEN. --release then moves daily3_current.json to the candidate's bytes
    and writes 'releasing' + 'released' lines."""
    w, root, vault, dc = practice_root("ke4")
    seal_now(root)
    rc, out, err = run_sr(base_args(root) + ["--stage", "--source", f"vault:{vault}"])
    check(rc == 0, "KE4", f"stage rc {rc} {err}")
    seal_now(root, arm="late_k20")
    blk = grade_due(root, pointer="daily3_current.json")
    g = read_grades(root / "predictions" / "pool_grades.jsonl")
    check(any(x["state"] == "PENDING" for x in g), "KE4", f"fixture: no PENDING line ({[x['state'] for x in g]})")
    rc, out, err = run_sr(base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", "step6_k20"])
    check(rc == 3 and "grade before release" in err, "KE4",
          f"released on a grade made against the release pointer: rc {rc} {err!r}")
    blk = grade_due(root, pointer="daily3_candidate.json")
    g = blk["due_grade"] or {}
    check(g.get("state") == "GRADED_HIT", "KE4", f"candidate grade {g.get('state')} ({g.get('reason')})")
    grades = read_grades(root / "predictions" / "pool_grades.jsonl")
    late = [x for x in grades if x.get("arm_id") == "late_k20" and x.get("grading_version_id") == blk["grading_version_id"]]
    check(late and late[0]["state"] == "ERROR_NOT_FROZEN", "KE4",
          f"seal after stage graded {[x['state'] for x in late]}")
    hit = [x for x in grades if x.get("arm_id") == "step6_k20" and x["state"] == "GRADED_HIT"]
    check(hit and hit[0].get("outcome_known_utc"), "KE4", "no outcome_known_utc on the counted grade")
    cand = (root / "daily3_candidate.json").read_bytes()
    rc, out, err = run_sr(base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", "step6_k20"])
    check(rc == 0, "KE4", f"release rc {rc} {err!r}")
    check((root / "daily3_current.json").read_bytes() == cand, "KE4", "release pointer is not the candidate")
    recs = [json.loads(x) for x in (root / "predictions" / "release_record.jsonl").read_text().splitlines()]
    check([r["phase"] for r in recs] == ["releasing", "released"] and recs[-1]["version_id"] == blk["grading_version_id"],
          "KE4", f"release record {[(r.get('phase'), r.get('version_id')) for r in recs]}")
    return {"candidate_grade": g.get("state"), "late": late[0]["state"]}


def test_KE5_refusals():
    """Each refusal leaves the stream unchanged (the empty advisory .lock files aside): no grade; a grade for another arm than
    --primary-arm; delay not passed; candidate not the same-lineage successor; no known line;
    --stage while a candidate is pending; a root with daily3.json; a non-practice lineage; a vault
    inside the root."""
    S = SR()
    res = {}
    w, root, vault, dc = practice_root("ke5", delay=3600)
    seal_now(root)
    check(run_sr(base_args(root) + ["--stage", "--source", f"vault:{vault}"])[0] == 0, "KE5", "fixture stage")
    before = tree_sha(w, False)
    rc, _o, e = run_sr(base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", "step6_k20"])
    res["no_grade"] = rc
    check(rc == 3 and tree_sha(w, False) == before, "KE5", f"release with no grade: rc {rc} {e!r}")
    grade_due(root, pointer="daily3_candidate.json")
    before = tree_sha(w, False)
    rc, _o, e = run_sr(base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", "other_k5"])
    res["wrong_arm"] = rc
    check(rc == 3 and tree_sha(w, False) == before, "KE5", f"release with another arm's grade: rc {rc} {e!r}")
    rc, _o, e = run_sr(base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", "step6_k20"])
    res["delay"] = rc
    check(rc == 3 and "delay" in e and tree_sha(w, False) == before, "KE5", f"release before the delay: rc {rc} {e!r}")
    rc, _o, e = run_sr(base_args(root) + ["--stage", "--source", f"vault:{vault}"])
    res["pending"] = rc
    check(rc == 3 and tree_sha(w, False) == before, "KE5", f"stage over a pending candidate: rc {rc} {e!r}")
    # candidate not the successor: rewrite the candidate pointer's predecessor
    w2, root2, vault2, dc2 = practice_root("ke5b")
    seal_now(root2)
    run_sr(base_args(root2) + ["--stage", "--source", f"vault:{vault2}"])
    grade_due(root2, pointer="daily3_candidate.json")
    cp = root2 / "daily3_candidate.json"
    m = json.loads(cp.read_text())
    m["predecessor_sha256"] = "0" * 64
    cp.write_text(json.dumps(m))
    before = tree_sha(w2, False)
    rc, _o, e = run_sr(base_args(root2) + ["--release", "--delay-config", str(dc2), "--primary-arm", "step6_k20"])
    res["lineage"] = rc
    check(rc == 2 and "successor" in e and tree_sha(w2, False) == before, "KE5", f"non-successor released: rc {rc} {e!r}")
    # no known line: a candidate made by hand (no intake), graded
    w3, root3, vault3, dc3 = practice_root("ke5c")
    s1 = sha256_bytes(json.dumps(V1).encode())
    seal_now(root3)
    publish(root3, V2, PC().utc_now_z(), s1, pointer="daily3_candidate.json")
    grade_due(root3, pointer="daily3_candidate.json")
    before = tree_sha(w3, False)
    rc, _o, e = run_sr(base_args(root3) + ["--release", "--delay-config", str(dc3), "--primary-arm", "step6_k20"])
    res["no_known"] = rc
    check(rc == 2 and "outcome-known" in e and tree_sha(w3, False) == before, "KE5", f"released with no known line: rc {rc} {e!r}")
    # real-tree guards
    w4, root4, vault4, dc4 = practice_root("ke5d")
    (root4 / "daily3.json").write_text("[]")
    before = tree_sha(w4, False)
    rc, _o, e = run_sr(base_args(root4) + ["--stage", "--source", f"vault:{vault4}"])
    res["alias"] = rc
    check(rc == 2 and tree_sha(w4, False) == before, "KE5", f"root with daily3.json accepted: rc {rc} {e!r}")
    w5 = fresh("ke5e")
    root5 = w5 / "root"
    publish(root5, V1, T["v1"], lineage="daily3-combined-L001")
    (w5 / "vault.json").write_text(json.dumps(rows_of([TARGET])))
    before = tree_sha(w5, False)
    rc, _o, e = run_sr(base_args(root5) + ["--stage", "--source", f"vault:{w5 / 'vault.json'}"])
    res["lineage_real"] = rc
    check(rc == 2 and tree_sha(w5, False) == before, "KE5", f"non-practice lineage accepted: rc {rc} {e!r}")
    w6, root6, vault6, dc6 = practice_root("ke5f")
    inside = root6 / "vault_in.json"
    inside.write_text(vault6.read_text())
    before = tree_sha(w6, False)
    rc, _o, e = run_sr(base_args(root6) + ["--stage", "--source", f"vault:{inside}"])
    res["vault_inside"] = rc
    check(rc == 2 and tree_sha(w6, False) == before, "KE5", f"vault inside the root accepted: rc {rc} {e!r}")
    rc, _o, e = run_sr(["--root", str(S._REPO), "--stream-id", STREAM])
    res["repo_root"] = rc
    check(rc == 2, "KE5", f"repository root accepted: rc {rc}")
    return res


def test_KE6_release_crash():
    """(a) os.replace of daily3_current.json fails: rc != 0, the release pointer is unchanged, the
    record holds 'releasing' only; a rerun releases. (b) the 'released' line is cut (crash after
    the move): a rerun writes a recovered 'released' line, without moving anything again."""
    S = SR()
    w, root, vault, dc = practice_root("ke6")
    seal_now(root)
    run_sr(base_args(root) + ["--stage", "--source", f"vault:{vault}"])
    grade_due(root, pointer="daily3_candidate.json")
    cur0 = (root / "daily3_current.json").read_bytes()
    cand = (root / "daily3_candidate.json").read_bytes()
    real_replace = os.replace

    def bad_replace(src, dst, *a, **k):
        if Path(dst).name == "daily3_current.json":
            raise OSError(errno.EIO, "injected")
        return real_replace(src, dst, *a, **k)
    with mock.patch.object(S.os, "replace", bad_replace):
        rc, _o, e = run_sr(base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", "step6_k20"])
    rr = root / "predictions" / "release_record.jsonl"
    phases = [json.loads(x)["phase"] for x in rr.read_text().splitlines()] if rr.is_file() else []
    check(rc != 0 and (root / "daily3_current.json").read_bytes() == cur0, "KE6", f"(a) rc {rc}, pointer moved")
    check(phases == ["releasing"], "KE6", f"(a) record phases {phases}")
    rc, _o, e = run_sr(base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", "step6_k20"])
    check(rc == 0 and (root / "daily3_current.json").read_bytes() == cand, "KE6", f"(a) rerun rc {rc} {e!r}")
    # (b)
    w2, root2, vault2, dc2 = practice_root("ke6b")
    seal_now(root2)
    run_sr(base_args(root2) + ["--stage", "--source", f"vault:{vault2}"])
    grade_due(root2, pointer="daily3_candidate.json")
    real_append = S._append_line

    def cut(path, obj):
        if obj.get("phase") == "released":
            raise Crash()
        return real_append(path, obj)
    S._append_line = cut
    try:
        try:
            run_sr(base_args(root2) + ["--release", "--delay-config", str(dc2), "--primary-arm", "step6_k20"])
        except Crash:
            pass
    finally:
        S._append_line = real_append
    cand2 = (root2 / "daily3_candidate.json").read_bytes()
    check((root2 / "daily3_current.json").read_bytes() == cand2, "KE6", "(b) fixture: pointer not moved")
    rc, out, e = run_sr(base_args(root2) + ["--release", "--delay-config", str(dc2), "--primary-arm", "step6_k20"])
    recs = [json.loads(x) for x in (root2 / "predictions" / "release_record.jsonl").read_text().splitlines()]
    check(rc == 0 and [r["phase"] for r in recs] == ["releasing", "released"] and recs[-1].get("recovered") is True,
          "KE6", f"(b) rerun rc {rc}, record {[(r['phase'], r.get('recovered')) for r in recs]}")
    c = _ke6c_stage_before_retry(S)
    return {"a": phases, "b": [r["phase"] for r in recs], "c": c}


def _ke6c_stage_before_retry(S):
    """(c) Beta X-ITEM6 R1 Finding 3. Release 1 moves the pointer and its 'released' append raises
    OSError (rc 2). A seal for NEXT2 is made, then a NEW --stage runs before any release retry,
    while the test holds the stage lock: nothing may be appended until the lock is free; then
    stage finishes release 1's record and stages NEXT2. Release before grading -> 3; grade;
    release -> 0; retry -> 0 with no new line. Every moved pointer has exactly one 'releasing'
    and one 'released' line, the 'released' line keeps the 'releasing' grade refs, every ref
    names a grade line for its key against its version, and no grade line changed."""
    w, root, vault, dc = practice_root("ke6c")
    rr = root / "predictions" / "release_record.jsonl"
    gp = root / "predictions" / "pool_grades.jsonl"

    def recs():
        return [json.loads(x) for x in rr.read_text().splitlines()] if rr.is_file() else []
    seal_now(root)
    rc, _o, e = run_sr(base_args(root) + ["--stage", "--source", f"vault:{vault}"])
    check(rc == 0, "KE6", f"(c) stage 1 rc {rc} {e!r}")
    grade_due(root, pointer="daily3_candidate.json")
    cand1 = (root / "daily3_candidate.json").read_bytes()
    real_append = S._append_line

    def fail_released(path, obj):
        if obj.get("phase") == "released":
            raise OSError(errno.EIO, "injected")
        return real_append(path, obj)
    S._append_line = fail_released
    try:
        rc, _o, e = run_sr(base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", "step6_k20"])
    finally:
        S._append_line = real_append
    check(rc == 2 and (root / "daily3_current.json").read_bytes() == cand1
          and [r["phase"] for r in recs()] == ["releasing"], "KE6",
          f"(c) fixture: rc {rc}, phases {[r['phase'] for r in recs()]}")
    v1 = S.read_pointer(root / "daily3_current.json", STREAM)
    hist = PC().load_rows(v1.path)
    rec2 = PC().build_pool_record(arm_id="step6_k20", settings={"selftest": "k3"}, dataset_sha256=v1.sha256,
                                  history_rows=hist, target_date=NEXT2[0], target_session=NEXT2[1],
                                  pool=[VAL[NEXT2]] + [(VAL[NEXT2] + 1 + j) % 1000 for j in range(19)],
                                  k_requested=20, generated_at_utc=PC().utc_now_z())
    PC().append_sealed(root / "predictions" / "sealed_pools.jsonl", [rec2])
    grades0 = gp.read_bytes()
    # the stage runs while the test holds the stage lock: no release line may appear until it is free
    box = {}
    n0 = len(recs())
    with PC().file_lock(root / S.STAGE_LOCK_REL):
        t = threading.Thread(target=lambda: box.update(r=run_sr(base_args(root) + ["--stage", "--source",
                                                                                   f"vault:{vault}"])))
        t.start()
        t_end = time.time() + 2.0
        while time.time() < t_end and len(recs()) == n0:
            time.sleep(0.05)
        under_lock = len(recs()) - n0
        alive = t.is_alive()
    t.join(60)
    check(under_lock == 0 and alive, "KE6", f"(c) stage wrote {under_lock} release line(s) while the "
          f"stage lock was held by another holder (thread alive {alive})")
    rc, out, e = box.get("r", (None, "", "no result"))
    check(rc == 0 and "recovered the release record" in out, "KE6", f"(c) stage 2 rc {rc} {out!r} {e!r}")
    check([r["phase"] for r in recs()] == ["releasing", "released"] and recs()[-1].get("recovered") is True,
          "KE6", f"(c) after stage 2 record {[(r['phase'], r.get('recovered')) for r in recs()]}")
    rc, _o, e = run_sr(base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", "step6_k20"])
    check(rc == 3, "KE6", f"(c) release before grading rc {rc} (want 3) {e!r}")
    grade_due(root, pointer="daily3_candidate.json")
    cand2 = (root / "daily3_candidate.json").read_bytes()
    rc, _o, e = run_sr(base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", "step6_k20"])
    check(rc == 0 and (root / "daily3_current.json").read_bytes() == cand2, "KE6", f"(c) release 2 rc {rc} {e!r}")
    n_before = len(recs())
    rc, _o, e = run_sr(base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", "step6_k20"])
    check(rc == 0 and len(recs()) == n_before, "KE6", f"(c) retry rc {rc}, lines {n_before} -> {len(recs())}")
    grades = read_grades(gp)
    check(gp.read_bytes().startswith(grades0), "KE6", "(c) an earlier grade line changed")
    moved = [json.loads(cand1)["sha256"], json.loads(cand2)["sha256"]]
    by = {}
    for r in recs():
        by.setdefault(r["sha256"], []).append(r)
    check(sorted(by) == sorted(moved), "KE6", f"(c) record names {sorted(by)}, moved {moved}")
    for sha in moved:
        ph = [r["phase"] for r in by[sha]]
        check(ph == ["releasing", "released"], "KE6", f"(c) {sha[:12]} phases {ph}")
        a_, b_ = by[sha]
        check(b_["grade_refs"] == a_["grade_refs"] and b_["grade_refs"], "KE6", f"(c) {sha[:12]} grade refs differ")
        for ref in b_["grade_refs"]:
            g = [x for x in grades if x.get("grade_key") == ref["grade_key"]]
            check(len(g) == 1 and g[0].get("grading_dataset_sha256") == sha
                  and [g[0]["target"]["date"], g[0]["target"]["session"]] == [b_["keys"][0]["date"],
                                                                              b_["keys"][0]["session"]]
                  and g[0].get("state") == ref["state"], "KE6", f"(c) {sha[:12]} ref {ref} has no matching grade")
    return {sha[:12]: [r["phase"] for r in by[sha]] for sha in moved}


def test_KE7_lane_a_interface():
    """candidate_status(root): no candidate -> pending False; after --stage -> pending True with
    the staged key and the candidate's identity; after --release -> pending False and current ==
    candidate. Publications(root) lists the candidate's version file and not the two pointers;
    resolve_pointer(daily3_candidate.json) gives the identity candidate_status reports."""
    S = SR()
    status = need(S, "candidate_status")
    w, root, vault, dc = practice_root("ke7")
    s0 = status(root)
    check(s0["candidate"] is None and s0["pending"] is False, "KE7", f"before stage {s0}")
    seal_now(root)
    run_sr(base_args(root) + ["--stage", "--source", f"vault:{vault}"])
    s1 = status(root)
    check(s1["pending"] is True and s1["pending_keys"] == [list(TARGET)], "KE7", f"after stage {s1}")
    from miner.dataset_authority import resolve_pointer
    fd = resolve_pointer(s1["candidate_pointer"])
    check(fd.sha256 == s1["candidate"]["sha256"] and fd.version_id == s1["candidate"]["version_id"]
          and s1["candidate"]["predecessor_sha256"] == s1["current"]["sha256"], "KE7", "identity differs")
    pubs = PC().Publications([root])
    names = {e["filename"] for e in pubs.entries}
    check(fd.filename in names and "daily3_candidate.json" not in names and "daily3_current.json" not in names,
          "KE7", f"publication records {sorted(names)}")
    grade_due(root, pointer="daily3_candidate.json")
    run_sr(base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", "step6_k20"])
    s2 = status(root)
    check(s2["pending"] is False and s2["current"]["sha256"] == s1["candidate"]["sha256"], "KE7", f"after release {s2}")
    return {"pending_after_stage": s1["pending"], "pending_after_release": s2["pending"]}


_KE8_WATCHER = '''
import json, sys
from pathlib import Path
from types import SimpleNamespace
code, ws, probe = sys.argv[1:4]
sys.path.insert(0, code)
from agents import watcher_agent as A, watcher_loop as L
import pool_contract
A.REPO_ROOT, L.__file__ = ws, ws + "/agents/watcher_loop.py"
L.load_workspace = lambda *a, **k: SimpleNamespace(root=ws)
L.require_practice_running = lambda root: None

class Watcher(A.WatcherAgent):
    def __init__(self, config):
        pass

    def _write_progress_atomic(self, *a, **k):
        pass

def approved(watcher, args):
    # main() has imported the practice runner itself by now; this is the start of a real step.
    assert "scripts.practice.run_practice_loop" in sys.modules
    return watcher._run_step_streaming([sys.executable, probe], 5, 60).returncode

A.WatcherAgent, L.main_entry = Watcher, approved

class Finder:
    """The runner's workspace check is not under test: replaced as soon as main() has loaded it."""
    def find_spec(self, name, path=None, target=None):
        if name != "scripts.practice.run_practice_loop":
            return None
        sys.meta_path.remove(self)
        import importlib.util
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module
        def load(module):
            run(module)
            module.receivers = lambda out: None
        spec.loader.exec_module = load
        return spec

sys.meta_path.insert(0, Finder())
sys.argv = ["watcher_agent", "--approve-loop", "made-up", "--request-id", "made-up"]
A.main()
'''
_CARD_PROBE = ("import json, os\nfrom pathlib import Path\n"
               "Path(__file__).with_name('seen.json').write_text("
               "json.dumps(os.environ.get('CUDA_VISIBLE_DEVICES')))\n")


def _card_env(value):
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    return env if value is None else dict(env, CUDA_VISIBLE_DEVICES=value)


def test_KE8_step_keeps_watchers_card_setting():
    """WATCHER's own main() approves a retrain in a made-up practice workspace and starts a small
    program as the step: not set stays not set, 0 stays 0, empty stays empty."""
    w = fresh("ke8")
    (w / "loop_workspace.json").write_text(json.dumps({"practice": {}}))
    (w / "watcher.py").write_text(_KE8_WATCHER)
    (w / "step.py").write_text(_CARD_PROBE)
    got = {}
    for name, value in (("not set", None), ("0", "0"), ("empty", "")):
        (w / "seen.json").unlink(missing_ok=True)
        r = subprocess.run([PY, "-B", str(w / "watcher.py"), str(CODE), str(w), str(w / "step.py")],
                           capture_output=True, text=True, cwd=w, env=_card_env(value), timeout=120)
        check(r.returncode == 0 and (w / "seen.json").exists(), "KE8",
              f"{name}: no step ran, rc {r.returncode} {r.stdout[-300:]} {r.stderr[-300:]}")
        got[name] = json.loads((w / "seen.json").read_text())
        check(got[name] == value, "KE8", f"WATCHER was started with {name}, the step got {got[name]!r}")
    return got


def test_KE9_program_hides_card_first():
    """Run as a program, the tool hides the card before the first project module (here a made-up
    pool_contract that writes down what it sees and stops)."""
    w = fresh("ke9")
    (w / "scripts").mkdir()
    shutil.copy(CODE / SRF, w / SRF)
    (w / "pool_contract.py").write_text(_CARD_PROBE + "raise SystemExit(7)\n")
    r = subprocess.run([PY, "-B", str(w / SRF), "--root", str(w), "--stream-id", "made-up"],
                       capture_output=True, text=True, cwd=w, env=_card_env(None), timeout=120)
    check(r.returncode == 7, "KE9", f"rc {r.returncode} {r.stderr[-300:]}")
    seen = json.loads((w / "seen.json").read_text())
    check(seen == "", "KE9", f"the project module saw {seen!r}")
    return {"seen": seen}


def _draw_cfg(d, midday, evening="18:30:00", tz="UTC", mode="on"):
    """The stream folder's own scraper config (the committed one) with these draw times, and its switch."""
    raw = json.loads((CODE / "configs" / "scraper_6p2.json").read_text())
    raw["schedule"] = {"timezone": tz, "midday": midday, "evening": evening}
    p = d / "configs" / "scraper_6p2.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(raw))
    (d / "watcher_policies.json").write_text(json.dumps({"grade_draw_time": {"mode": mode}}))
    return p


def _late_stream(d):
    """TARGET (2000-01-11 midday) sealed at T.seal (09:00:01), its outcome known at T.k2 (20:00) and
    published in V2 at T.v2 (21:00): the grader without the draw times counts it."""
    s1 = _stream(d, T["seal"], "2000-01-11T08:59:00.000000Z")
    PC().append_outcome_known(d / "predictions" / "outcome_known.jsonl", [TARGET], T["k2"],
                              source="practice:k3t", run_id="t")
    publish(d, V2, T["v2"], s1)


def test_KE10_draw_time_in_the_grader():
    """Items 52/53 (owner 2026-12-27 2:16 PM): the seal against the draw's time, given a scraper config."""
    need(C13(), "_draw_times_from")
    out = {}
    for name, midday, want in (("before", "09:00:02", "GRADED_HIT"), ("at", "09:00:01", "ERROR_NOT_FROZEN"),
                               ("after", "09:00:00", "ERROR_NOT_FROZEN"), ("off", "09:00:00", "GRADED_HIT"),
                               ("workspace", "09:00:00", "GRADED_HIT"), ("stray", "09:00:00", "ERROR_NOT_FROZEN")):
        d = fresh(f"ke10_{name}")
        _late_stream(d)
        cfg = _draw_cfg(d, midday, mode="off" if name == "off" else "on")
        if name == "workspace":            # a replay workspace's own stream, whatever the setting says
            (d / "loop_workspace.json").write_text(json.dumps({
                "schema": "tfm.loop.workspace.v1", "mode": "replay", "workspace": str(d),
                "stream": {"ledger_dir": str(d / "predictions")}}))
        if name == "stray":                # a file of that name says nothing by itself
            (d / "loop_workspace.json").write_text("{}")
        blk = grade_due(d)
        g, = [x for x in read_grades(d / "predictions" / "pool_grades.jsonl") if x.get("arm_id") == "step6_k20"]
        check((blk["due_grade"] or {}).get("state") == g.get("state") == want, "KE10", f"{name}: {g.get('state')} ({g.get('reason')})")
        if want == "ERROR_NOT_FROZEN":
            check(f"draw time 2000-01-11T{midday}Z" in (g.get("reason") or ""), "KE10", f"{name}: reason {g.get('reason')!r}")
            check(g.get("outcome_known_utc") is None and "draw_time_utc" not in g, "KE10", f"{name}: times on a refused grade")
        elif name == "before":
            check(g.get("draw_time_utc") == f"2000-01-11T{midday}.000000Z" and g.get("seal_durable_utc")
                  and g.get("outcome_known_utc"), "KE10", f"{name}: times {g}")
            check((blk.get("draw_times_config") or {}).get("sha256") == sha256_bytes(cfg.read_bytes()),
                  "KE10", f"{name}: the config read is not recorded by its sha256: {blk.get('draw_times_config')}")
        else:
            check("draw_time_utc" not in g and "draw_times_config" not in blk, "KE10", f"{name}: a draw time was recorded")
        policy = d / ("loop_workspace.json" if name == "workspace" else "watcher_policies.json")   # s950a: the marker
        check(blk.get("draw_time_policy") == {"path": str(policy.resolve()), "sha256": sha256_bytes(policy.read_bytes())},
            "KE10", f"{name}: the switch as read is not recorded: {blk.get('draw_time_policy')}")
        out[name] = g.get("state")
    # midday and evening, and the two days the clocks change (America/Los_Angeles, the committed zone)
    d = fresh("ke10_zone")
    at = C13()._draw_times_from(str(_draw_cfg(d, "13:00:00", "18:30:00", "America/Los_Angeles")))
    for key, utc in ((("2026-03-07", "midday"), "2026-03-07T21:00:00"), (("2026-03-08", "midday"), "2026-03-08T20:00:00"),
                     (("2026-03-08", "evening"), "2026-03-09T01:30:00"), (("2026-10-31", "evening"), "2026-11-01T01:30:00"),
                     (("2026-11-01", "midday"), "2026-11-01T21:00:00"), (("2026-11-01", "evening"), "2026-11-02T02:30:00")):
        check(at(key).strftime("%Y-%m-%dT%H:%M:%S") == utc, "KE10", f"{key}: {at(key)} not {utc}")
    try:
        at(("2026-03-08", "night"))
        check(False, "KE10", "a session with no time gave a time")
    except ValueError as e:
        check("no draw time" in str(e), "KE10", f"no-time reason {e}")
    # Beta R1 Q1: the switch is on and its file cannot be read for a moment, is damaged, or holds another word:
    # nothing is graded, and once it is put right the late seal is refused (never a final counted hit before)
    import builtins
    import errno
    real_open = builtins.open
    for name in ("read error", "no permission", "damaged", "no object", "another word", "no block object", "link to nothing",
                 "word twice, off last", "word twice, on last", "block twice, off last", "block twice, on last", "put above the shipped"):
        d = fresh("ke10_policy_" + name.replace(" ", "_"))
        _late_stream(d)
        _draw_cfg(d, "09:00:00")
        policy = d / "watcher_policies.json"
        good = policy.read_bytes()
        fault = {"damaged": "{", "no object": "[]", "another word": '{"grade_draw_time": {"mode": "On"}}',
                 "no block object": '{"grade_draw_time": "on"}',
                 # Beta R2 Q1: json keeps the last of two and says nothing
                 "word twice, off last": '{"grade_draw_time": {"mode": "on", "mode": "off"}}',
                 "word twice, on last": '{"grade_draw_time": {"mode": "off", "mode": "on"}}',
                 "block twice, off last": '{"grade_draw_time": {"mode": "on"}, "grade_draw_time": {"mode": "off"}}',
                 "block twice, on last": '{"grade_draw_time": {"mode": "off"}, "grade_draw_time": {"mode": "on"}}',
                 "put above the shipped": (CODE / "watcher_policies.json").read_text().replace(
                     "{", '{"grade_draw_time": {"mode": "on"},', 1)}.get(name)
        if fault is not None:
            policy.write_text(fault)
        elif name == "link to nothing":
            policy.unlink()
            policy.symlink_to(d / "gone.json")

        def failing(file, *a, **k):
            if str(file) == str(policy.resolve()) and name in ("read error", "no permission"):
                raise (OSError(errno.EIO, "Input/output error") if name == "read error"
                       else PermissionError(errno.EACCES, "Permission denied"))
            return real_open(file, *a, **k)
        for all_new in (False, True):
            try:
                with mock.patch("builtins.open", failing):
                    grade_due(d, all_new_draws=all_new)
                check(False, "KE10", f"{name}: graded without the switch")
            except (OSError, ValueError) as e:
                check("watcher_policies.json" in str(e) or "gone.json" in str(e), "KE10", f"{name}: reason {e}")
            gl = d / "predictions" / "pool_grades.jsonl"
            check(not gl.exists() or not gl.read_bytes().strip(), "KE10", f"{name}: a grade line was written")
        policy.unlink()
        policy.write_bytes(good)
        blk = grade_due(d)
        check(blk["due_grade"]["state"] == "ERROR_NOT_FROZEN" and not blk["counted_due"] and not blk["counted_due_new"],
              "KE10", f"{name}: after it is put right: {blk['due_grade']}")
    # a name twice in a block that is not the switch's is no concern of the switch
    d = fresh("ke10_policy_twice_elsewhere")
    _late_stream(d)
    _draw_cfg(d, "09:00:00")
    (d / "watcher_policies.json").write_text('{"x": {"mode": 1, "mode": 2}, "y": 1, "y": 2, "grade_draw_time": {"mode": "on"}}')
    blk = grade_due(d)
    check(blk["due_grade"]["state"] == "ERROR_NOT_FROZEN" and blk["draw_time_policy"]["sha256"] == sha256_bytes(
        (d / "watcher_policies.json").read_bytes()), "KE10", f"twice elsewhere: {blk['due_grade']}")
    # Beta R2 Q2: a declaration that leaves its folder out, or says two things, frees no stream from the check
    here = os.getcwd()
    for name in ("no workspace", "empty workspace", "dot workspace", "ledger by a relative path", "mode twice", "workspace twice",
                 "schema twice", "whole"):
        d = fresh("ke10_marker_" + name.replace(" ", "_"))
        _late_stream(d)
        _draw_cfg(d, "09:00:00")
        said = {"schema": "tfm.loop.workspace.v1", "mode": "replay",
                "workspace": {"empty workspace": "", "dot workspace": "."}.get(name, str(d)),
                "stream": {"ledger_dir": "predictions" if name.startswith("ledger") else str(d / "predictions")}}
        if name == "no workspace":
            del said["workspace"]
        raw = json.dumps(said)
        if name.endswith(" twice"):
            said_twice = f'"{name.split()[0]}": '
            raw = raw.replace(said_twice, f'{said_twice}"/elsewhere", {said_twice}')
        (d / "loop_workspace.json").write_text(raw)
        real_lstat = os.lstat

        def no_look(path, *a, **k): # Q4: the setting of a made-up stream is not even looked up
            if name == "whole" and str(path).endswith("watcher_policies.json"):
                raise OSError(errno.EIO, "Input/output error")
            return real_lstat(path, *a, **k)
        os.chdir(d)
        try:
            with mock.patch("os.lstat", no_look):
                got = grade_due(d)["due_grade"]["state"]
        finally:
            os.chdir(here)
        check(got == ("GRADED_HIT" if name == "whole" else "ERROR_NOT_FROZEN"), "KE10", f"marker, {name}: {got}")
    # an unreadable config, or one without a usable schedule: nothing is graded, the call fails
    for name in ("missing", "broken"):
        d = fresh(f"ke10_{name}")
        _late_stream(d)
        cfg = _draw_cfg(d, "09:00:02")
        cfg.unlink()
        if name == "broken":
            cfg.write_text(json.dumps(dict(json.loads((CODE / "configs" / "scraper_6p2.json").read_text()), schedule={})))
        grades = d / "predictions" / "pool_grades.jsonl"
        try:
            grade_due(d)
            check(False, "KE10", f"{name}: graded with an unreadable config")
        except ValueError as e:
            check("cannot be read" in str(e) and "nothing is graded" in str(e), "KE10", f"{name}: reason {e}")
        check(not grades.exists() or not grades.read_bytes().strip(), "KE10", f"{name}: a grade line was written")
    # the session of the target has no time: nothing is graded either
    d = fresh("ke10_nosession")
    _late_stream(d)
    with mock.patch("utils.draw_source_decide.scheduled_epoch", side_effect=KeyError("midday")):
        try:
            _draw_cfg(d, "09:00:02")
            grade_due(d)
            check(False, "KE10", "graded without a time for the session")
        except ValueError as e:
            check("no draw time" in str(e), "KE10", f"no-session reason {e}")
    gl = d / "predictions" / "pool_grades.jsonl"
    check(not gl.exists() or not gl.read_bytes().strip(), "KE10", "no-session: a grade line was written")
    return out


def _base_module(fname, modname):
    """The module as it is on 9691f25: from K3_BASE_TREE (a git archive of it), else git show."""
    tree = os.environ.get("K3_BASE_TREE")
    src = (Path(tree) / fname).read_text(encoding="utf-8") if tree else subprocess.run(
        ["git", "-C", str(REPO), "show", f"9691f25:{fname}"], capture_output=True, check=True).stdout.decode()
    mod = types.ModuleType(modname)
    mod.__file__ = str(CODE / fname)
    exec(compile(src, f"9691f25:{fname}", "exec"), mod.__dict__)
    return mod


def test_KE11_switch_off_bytes_as_base():
    """Items 52/53: no switch in the stream's folder, the grade lines (graded_at_utc aside) and the sealed block are
    those of 9691f25, for a late seal (counted), a seal in time and a seal after the publication."""
    N = PC()
    B = _base_module(PCF, "pool_contract")
    sys.modules["pool_contract"] = N
    BC = _base_module("chapter_13_diagnostics.py", "chapter_13_diagnostics_base")
    grades, blocks = {}, {}
    for tag, M, c13 in (("base", B, BC), ("new", N, C13())):
        sys.modules["pool_contract"] = M
        try:
            d = fresh(f"ke11_{tag}")
            _late_stream(d)
            M.append_sealed(d / "predictions" / "sealed_pools.jsonl", [make_record(pool_hit(), T["bad"], arm="late_k20")],
                            _now=lambda: T["v2"])
            blk = grade_due(d, c13=c13)
        finally:
            sys.modules["pool_contract"] = N
        grades[tag] = [{k: v for k, v in g.items() if k != "graded_at_utc"}
                       for g in read_grades(d / "predictions" / "pool_grades.jsonl")]
        blocks[tag] = json.dumps({k: v for k, v in blk.items() if k not in ("graded_at_utc",)}, sort_keys=True,
                                 default=str).replace(f"ke11_{tag}", "ke11_X")
    check([g["state"] for g in grades["new"]] == ["GRADED_HIT", "ERROR_NOT_FROZEN"], "KE11",
          f"fixture: {[g['state'] for g in grades['new']]}")
    check(json.dumps(grades["base"], sort_keys=True).replace("ke11_base", "X")
          == json.dumps(grades["new"], sort_keys=True).replace("ke11_new", "X"), "KE11", "grade lines differ from 9691f25")
    check(blocks["base"] == blocks["new"], "KE11", "the sealed block differs from 9691f25")
    return {"grade_lines": len(grades["new"]), "states": [g["state"] for g in grades["new"]]}


def test_KE12_made_up_stream_marker():
    """s950a (items 52/53 switched on; Beta R3): the stream of a replay or practice workspace keeps the grades of a
    tree without the package and its sealed block names the marker by its sha256; a marker that is there and cannot
    be read stops before the grader, and a later look grades; the two folders are compared by os.path.samefile:
    two spellings and a link of one folder free the stream, a path that leads nowhere frees nothing."""
    import builtins
    N = PC()
    B = _base_module(PCF, "pool_contract")
    BC = _base_module("chapter_13_diagnostics.py", "chapter_13_diagnostics_base")
    out = {}

    def layout(name, practice=False, workspace=None, ledger=None):
        root = fresh("ke12_" + name.replace(" ", "_")).resolve()
        d = root / "data" / "practice" / "s" if practice else root
        d.mkdir(parents=True, exist_ok=True)
        _late_stream(d)
        _draw_cfg(d, "09:00:00")                          # the switch on, and a draw time before the seal
        marker = root / "loop_workspace.json"
        marker.write_text(json.dumps({"schema": "tfm.loop.workspace.v1", "mode": "replay",
                                      "workspace": workspace(root) if workspace else str(root),
                                      "stream": {"ledger_dir": ledger(d) if ledger else str(d / "predictions")}}))
        return d, marker

    def graded(d, c13=None, base=False):
        sys.modules["pool_contract"] = B if base else N
        try:
            blk = grade_due(d, c13=c13)
        finally:
            sys.modules["pool_contract"] = N
        return blk, [{k: v for k, v in g.items() if k != "graded_at_utc"} for g in read_grades(d / "predictions" / "pool_grades.jsonl")]

    # replay and practice: the grades of the tree without the package; the marker by its sha256
    for kind in ("replay", "practice"):
        got = {}
        for tag, c13 in (("base", BC), ("new", C13())):
            d, marker = layout(f"{kind}_{tag}", practice=kind == "practice")
            got[tag] = graded(d, c13, base=tag == "base") + (d, marker)
        (bb, bg, bd, _), (nb, ng, nd, nm) = got["base"], got["new"]
        check([g["state"] for g in ng] == ["GRADED_HIT"], "KE12", f"{kind}: {[g['state'] for g in ng]}")
        check(json.dumps(bg, sort_keys=True).replace(f"ke12_{kind}_base", "X")
              == json.dumps(ng, sort_keys=True).replace(f"ke12_{kind}_new", "X"), "KE12", f"{kind}: grade lines differ from base")
        check(nb.get("draw_time_policy") == {"path": str(nm.resolve()), "sha256": sha256_bytes(nm.read_bytes())}
              and "draw_times_config" not in nb, "KE12", f"{kind}: marker not recorded: {nb.get('draw_time_policy')}")
        rest = {k: v for k, v in nb.items() if k not in ("graded_at_utc", "draw_time_policy")}
        check(json.dumps(rest, sort_keys=True, default=str).replace(f"ke12_{kind}_new", "X") == json.dumps(
            {k: v for k, v in bb.items() if k != "graded_at_utc"}, sort_keys=True, default=str).replace(
            f"ke12_{kind}_base", "X"), "KE12", f"{kind}: the sealed block differs from base beyond the marker")
        out[kind] = ng[0]["state"]
    # one read error on the marker: nothing graded, nothing final; then a clean look grades
    real_open = builtins.open
    for fault in (OSError(errno.EIO, "Input/output error"), PermissionError(errno.EACCES, "Permission denied")):
        d, marker = layout("read_error_" + type(fault).__name__)

        def failing(file, *a, **k):
            if str(file) == str(marker):
                raise fault
            return real_open(file, *a, **k)
        try:
            with mock.patch("builtins.open", failing):
                grade_due(d)
            check(False, "KE12", f"{type(fault).__name__}: graded with the marker unread")
        except OSError as e:
            check("loop_workspace.json" in str(e), "KE12", f"read error reason {e}")
        gl = d / "predictions" / "pool_grades.jsonl"
        check(not gl.exists() or not gl.read_bytes().strip(), "KE12", "read error: a grade line was written")
        blk = grade_due(d)
        check(blk["due_grade"]["state"] == "GRADED_HIT", "KE12", f"the later look: {blk['due_grade']}")
    out["read_error"] = "stopped, then graded"
    # s968a (SEAL-ON R1 Q3): one EIO or permission fault at either folder lookup of os.path.samefile, replay and
    # nested practice: it stops before the grader, nothing is written, and the next look grades as usual
    real_stat = os.stat
    for kind in ("replay", "practice"):
        for which in ("workspace", "ledger"):
            for fault in (OSError(errno.EIO, "Input/output error"), PermissionError(errno.EACCES, "Permission denied")):
                d, marker = layout(f"lookup_{kind}_{which}_{type(fault).__name__}", practice=kind == "practice")
                target = json.loads(marker.read_text())["workspace" if which == "workspace" else "stream"]
                target = target if which == "workspace" else target["ledger_dir"]
                hit = []

                def failing_stat(p, *a, **k):
                    if not hit and str(p) == target and sys._getframe(1).f_code.co_name == "samefile":
                        hit.append(p)
                        raise fault
                    return real_stat(p, *a, **k)
                tag = f"lookup {kind} {which} {type(fault).__name__}"
                try:
                    with mock.patch("os.stat", failing_stat):
                        blk = grade_due(d)
                    check(False, "KE12", f"{tag}: not stopped: {(blk.get('due_grade') or {}).get('state')}")
                except OSError as e:
                    check(target in str(e), "KE12", f"{tag}: reason {e}")
                check(hit, "KE12", f"{tag}: the fault was not met")
                gl = d / "predictions" / "pool_grades.jsonl"
                check(not gl.exists() or not gl.read_bytes().strip(), "KE12", f"{tag}: a grade line was written")
                blk = grade_due(d)
                check(blk["due_grade"]["state"] == "GRADED_HIT", "KE12", f"{tag}: the later look: {blk['due_grade']}")
                check(len(read_grades(gl)) == 1, "KE12", f"{tag}: {len(read_grades(gl))} grade lines after the later look")
    out["lookup_error"] = "stopped, then graded (8 cases)"
    # spellings, a link, paths that lead nowhere
    for name, ws, ledger, want in (
            ("dot", lambda r: str(r) + "/.", lambda d: str(d) + "//predictions/.", "GRADED_HIT"),
            ("link", lambda r: str(_link(r, r.parent / (r.name + "_alias"))), None, "GRADED_HIT"),
            ("missing dotdot", lambda r: str(r / "missing" / ".."), None, "ERROR_NOT_FROZEN"),
            ("file dotdot", None, lambda d: str(d / "watcher_policies.json" / ".." / "predictions"), "ERROR_NOT_FROZEN"),
            ("alias dotdot", lambda r: str(_link(r.parent / "ke12_other" / "child", r / "alias") / ".."), None, "ERROR_NOT_FROZEN"),
            ("nowhere", lambda r: str(r.parent / "ke12_no_such_folder"), None, "ERROR_NOT_FROZEN")):
        d, _ = layout(name, workspace=ws, ledger=ledger)
        got = grade_due(d)["due_grade"]["state"]
        check(got == want, "KE12", f"marker, {name}: {got}, want {want}")
        out[name] = got
    return out


def _link(target, at):
    Path(target).mkdir(parents=True, exist_ok=True)
    if not os.path.lexists(at):
        os.symlink(target, at)
    return Path(at)


def control_KX0_default_parity():
    """CONTROL, not a gate (green on base and candidate by design): the base pool_contract
    (BASELINE_REV) and this one give identical bytes for K1 first writes, identical
    Publications.info on valid version files, and identical grade lines (graded_at_utc aside)
    for a sealed live grade."""
    B, N = baseline_pc(), PC()
    out = {}
    d = fresh("kx0")
    for tag, M in (("base", B), ("new", N)):
        p = d / tag / "ok.jsonl"
        M.append_outcome_known(p, KEYS_V1[:4], T["k1"], source="practice:k3t", run_id="r")
        M.append_outcome_known(p, KEYS_V1[2:6], T["k2"], source="practice:k3t", run_id="r2")
        out[tag] = p.read_bytes()
    check(out["base"] == out["new"], "KX0", "K1 bytes differ")
    for tag in ("base", "new"):
        _stream(d / f"s_{tag}", T["seal"], "2000-01-11T09:00:00.000000Z")
    infos = {}
    for tag, M in (("base", B), ("new", N)):
        root = d / f"s_{tag}"
        s1 = sha256_bytes(json.dumps(V1).encode())
        N.append_outcome_known(root / "predictions" / "outcome_known.jsonl", [TARGET], T["k2"],
                               source="practice:k3t", run_id="t")
        publish(root, V2, T["v2"], s1)
        pubs = M.Publications([root])
        infos[tag] = sorted((e["filename"], json.dumps({k: (sorted(v) if isinstance(v, frozenset) else v)
                                                        for k, v in M.Publications.info(pubs, e).items()}))
                            for e in pubs.entries)
    check(infos["base"] == infos["new"], "KX0", "Publications.info differs")
    grades = {}
    for tag, M in (("base", B), ("new", N)):
        sys.modules["pool_contract"] = M
        try:
            grade_due(d / f"s_{tag}")
        finally:
            sys.modules["pool_contract"] = N
        gl = read_grades(d / f"s_{tag}" / "predictions" / "pool_grades.jsonl")
        grades[tag] = [{k: v for k, v in g.items() if k != "graded_at_utc"} for g in gl]
    check(grades["base"] == grades["new"] and grades["new"], "KX0", "grade lines differ")
    return {"k1_bytes": len(out["new"]), "grade_lines": len(grades["new"]),
            "state": grades["new"][0]["state"]}


GATES = [test_KD1_retry_after_failed_file_fsync, test_KD2_directory_fsync_error_propagates,
         test_KD3_torn_first_line_keeps_cutoff, test_KD4_controlled_boundary,
         test_KD5_malformed_publication_key, test_KD6_intakes_serialised,
         test_KE1_dry_run_default, test_KE2_write_ahead_order, test_KE3_no_values,
         test_KE4_loop_one_draw, test_KE5_refusals, test_KE6_release_crash, test_KE7_lane_a_interface,
         test_KE8_step_keeps_watchers_card_setting, test_KE9_program_hides_card_first,
         test_KE10_draw_time_in_the_grader, test_KE11_switch_off_bytes_as_base,
         test_KE12_made_up_stream_marker, control_KX0_default_parity]


def gate_id(fn):
    return fn.__name__.split("_")[1]


def run_gates(only=None):
    results = []
    for fn in GATES:
        gid = gate_id(fn)
        if only and not gid.startswith(only):
            continue
        t0 = time.time()
        try:
            detail = fn()
            status, msg = "PASS", json.dumps(detail, default=str)[:300]
        except Missing as e:
            status, msg = "MISSING", str(e)
        except AssertionError as e:
            status, msg = "BEHAVIOUR", str(e)[:600]
        except Exception as e:  # noqa: BLE001
            status, msg = "CRASH", f"{type(e).__name__}: {e} | {traceback.format_exc()[-600:]}"
        results.append((gid, status, msg))
        print(f"{gid:5s} {status:9s} {time.time() - t0:6.1f}s  {msg}", flush=True)
    return results


def run_one_mutant(mid):
    env = dict(os.environ, K3_MUTANT=mid, K3_SELFTEST_DIR=str(WORK / f"mut_{mid}"), CUDA_VISIBLE_DEVICES="")
    gate = MUTANTS[mid][3]
    r = subprocess.run([PY, "-u", __file__, "--only", gate, "--report-hits"], capture_output=True,
                       text=True, env=env, timeout=900)
    hits = re.search(r"MUT_HITS=(\d+)", r.stdout)
    hits = int(hits.group(1)) if hits else 0
    line = next((x for x in r.stdout.splitlines() if x.startswith(gate + " ")), "")
    parts = line.split()
    killed = hits > 0 and len(parts) > 1 and parts[1] == "BEHAVIOUR" and f"[{gate}]" in line
    return killed, hits, line[:300]


def main():
    args = sys.argv[1:]
    if "--mutants" in args:
        sel = [a for a in args[args.index("--mutants") + 1:] if a.startswith("MS")] or sorted(MUTANTS)
        killed_n = 0
        for mid in sel:
            killed, hits, line = run_one_mutant(mid)
            killed_n += killed
            print(f"{mid} {'KILLED' if killed else 'SURVIVED'} hits={hits} gate={MUTANTS[mid][3]} "
                  f"({MUTANTS[mid][4]}) :: {line}", flush=True)
        print(f"MUTANTS {killed_n}/{len(sel)} KILLED", flush=True)
        return 0 if killed_n == len(sel) else 1
    only = args[args.index("--only") + 1] if "--only" in args else None
    WORK.mkdir(parents=True, exist_ok=True)
    print(f"# K3 self-test  code={CODE}  work={WORK}  mutant={MUTANT}", flush=True)
    res = run_gates(only)
    if "--report-hits" in args:
        print(f"MUT_HITS={MUT_HITS['n']}", flush=True)
    gates = [r for r in res if not r[0].startswith("KX")]
    ok = sum(1 for r in gates if r[1] == "PASS")
    ctl = [r for r in res if r[0].startswith("KX")]
    print(f"GATES {ok}/{len(gates)} PASS; CONTROL {'PASS' if all(r[1] == 'PASS' for r in ctl) else 'FAIL'} "
          f"({len(ctl)})", flush=True)
    return 0 if ok == len(gates) and all(r[1] == "PASS" for r in ctl) else 1


if __name__ == "__main__":
    sys.exit(main())
