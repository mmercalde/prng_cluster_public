#!/usr/bin/env python3
"""
CD-17 trend record gates (task s90b-cd17-trend, 2026-12-04). CPU only, no network, no real draw
history, fixtures and synthetic diagnostics only. Writes only under a temporary folder.

Subject: selfplay_orchestrator._check_episode_training_trend calls self.telemetry.record_event(...)
(the Ch14 Section 9.2 trend check, S83). Before CD-17 the method did not exist and a bare
"except Exception: pass" hid the AttributeError. Governing record:
docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md section 12;
docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md Q4; docs/TODO_CONSOLIDATED.md row CD-17.

Each file under test is executed from its source (mutants are applied in memory, never written).

Gates:
  T01  modules/learning_telemetry.py LearningTelemetry.record_event: appends exactly one line with the
       same envelope as the other records (schema_version, type, run_id, host, pid, data), the details
       kept; the snapshot file bytes, counters and has_logged are unchanged (observe-only); an empty or
       reserved type (inner_episode, policy_emission, promotion) is refused; a write error propagates
  T02  the call site on a real SelfplayOrchestrator (telemetry on, tmp folders): a degrading history
       returns 'DEGRADING' and writes one training_quality_degrading line carrying the ratios,
       severities, episode numbers and run_storage_id; no error line; failure count 0
  T03  write failure is never silent: with a health log that cannot be written (a directory in its
       place; a read-only file when not root) and with failures that are not an OSError (a telemetry
       object without record_event: AttributeError; a detail json cannot encode: TypeError) the check
       still returns 'DEGRADING', raises nothing, prints exactly one stderr line per failure naming
       the file and the error, counts 1 then 2, the run summary prints the count at 1 and at 2 (and
       no such line at 0), and a later check on a writable log writes normally (fix pass 1)
  T04  default path unchanged against a pristine copy of the base commit (TR_BASE_REF, default
       f66b534): for short, stable, warning, critical and degrading histories the return values,
       stdout and stderr are identical (stderr added in fix pass 1); the health log of the base equals the new log minus the new
       training_quality_degrading line (exactly one); the snapshot is identical after
       record_inner_episode, record_policy_emission and record_promotion
  T05  (fix pass 1, attack s90bx #1) a write cut short (a fragment with no newline; a real file-size
       limit mid-write) does not swallow the next record: the next append starts a new line, the
       fragment stays one bad line, the next record parses and a file reader finds it; on a healthy
       log _append_to_log writes the same bytes as the base for keyed and unkeyed records

Run:   CUDA_VISIBLE_DEVICES= python3 -B tests/test_selfplay_trend_record.py [--only T01]
       ... --mutants        each mutant against its gate (KILLED = applied, executed, gate red on its tag)
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
import types
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = Path(__file__).resolve().parents[1]
CODE = Path(os.environ.get("TR_CODE_ROOT", REPO)).resolve()
MUTANT = os.environ.get("TR_MUTANT") or None
BASE_REF = os.environ.get("TR_BASE_REF", "f66b534")
HITS = {"n": 0}
TEL = "modules/learning_telemetry.py"
ORC = "selfplay_orchestrator.py"
EVENT = "training_quality_degrading"

# Histories (synthetic). Ratios strictly falling and the last < 0.2 -> DEGRADING.
H_SHORT = [{"episode": 1, "severity": "ok", "best_round_ratio": 0.9}]
H_STABLE = [{"episode": i, "severity": "ok", "best_round_ratio": 0.8} for i in (1, 2, 3)]
H_WARN = [{"episode": 1, "severity": "warning", "best_round_ratio": 0.5},
          {"episode": 2, "severity": "warning", "best_round_ratio": 0.6},
          {"episode": 3, "severity": "ok", "best_round_ratio": 0.7}]
H_CRIT = [{"episode": 1, "severity": "critical", "best_round_ratio": 0.5},
          {"episode": 2, "severity": "critical", "best_round_ratio": 0.6},
          {"episode": 3, "severity": "ok", "best_round_ratio": 0.7}]
H_DEGR = [{"episode": 4, "severity": "ok", "best_round_ratio": 0.6},
          {"episode": 5, "severity": "warning", "best_round_ratio": 0.4},
          {"episode": 6, "severity": "critical", "best_round_ratio": 0.1}]
# the same, with an episode value json cannot encode (a TypeError inside the write, not an OSError)
H_DEGR_NONJSON = [dict(d, episode=object()) for d in H_DEGR]
ERRNAME = {"directory": "IsADirectoryError", "read-only file": "PermissionError",
           "no record_event": "AttributeError", "non-JSON detail": "TypeError"}
HISTORIES = [("short", H_SHORT), ("stable", H_STABLE), ("warning", H_WARN), ("critical", H_CRIT),
             ("degrading", H_DEGR)]

_CALL_EXCEPT_NEW = """                except Exception as e:
                    self.trend_record_failures = getattr(self, 'trend_record_failures', 0) + 1
                    log_path = getattr(self.telemetry, 'health_log_path', '<unknown telemetry log>')
                    print(f"      [DIAG] ERROR: trend record write failed, record missing or partly "
                          f"written, in {log_path}: "
                          f"{type(e).__name__}: {e} "
                          f"(trend write failures this run: {self.trend_record_failures})",
                          file=sys.stderr, flush=True)
"""

# id: (file, old, new, gate, description)
MUTANTS = {
    "MT01": (TEL, "    def record_event(self, event_type", "    def _record_event_gone(self, event_type",
             "T01", "record_event absent (the pre-CD-17 state)"),
    "MT02": (ORC, _CALL_EXCEPT_NEW, "                except Exception:\n                    pass\n",
             "T03", "call site back to a silent except/pass"),
    "MT03": (ORC, "self.trend_record_failures = getattr(self, 'trend_record_failures', 0) + 1",
             "self.trend_record_failures = getattr(self, 'trend_record_failures', 0)",
             "T03", "failure not counted"),
    "MT04": (ORC, "written, in {log_path}: ", "written: ",
             "T03", "error line does not name the file"),
    "MT05": (TEL, "            self._append_to_log(event_type, data)\n",
             "            self._append_to_log(event_type, data)\n            self._update_snapshot()\n",
             "T01", "record_event rewrites the snapshot"),
    "MT06": (TEL, "        if event_type in self.RESERVED_RECORD_TYPES:\n",
             "        if False:\n", "T01", "reserved record types accepted"),
    "MT07": (ORC, "                          file=sys.stderr, flush=True)\n            return 'DEGRADING'",
             "                          file=sys.stderr, flush=True)\n"
             "                    return 'WRITE_FAILED'\n            return 'DEGRADING'",
             "T03", "a write failure changes the trend result"),
    "MT08": (ORC, "                          file=sys.stderr, flush=True)\n            return 'DEGRADING'",
             "                          file=sys.stderr, flush=True)\n"
             "                    raise\n            return 'DEGRADING'",
             "T03", "a write failure escapes into the run"),
    "MT09": (TEL, "            self._append_to_log(event_type, data)\n",
             "            try:\n                self._append_to_log(event_type, data)\n"
             "            except OSError:\n                pass\n",
             "T01", "record_event swallows its own write error"),
    "MT10": (ORC, "                            'recent_episodes': [d.get('episode') for d in recent],\n", "",
             "T02", "episode identity dropped from the record"),
    "MT11": (TEL, "        with self._lock:\n            self._append_to_log(event_type, data)\n",
             "        with self._lock:\n            self._models_trained_total += 1\n"
             "            self._append_to_log(event_type, data)\n",
             "T01", "record_event moves a counter"),
    "MT12": (ORC, "            return 'CRITICAL_OVERFIT'", "            return 'DEGRADING'",
             "T04", "a non-degrading trend result changed"),
    "MT13": (ORC, "            print(f\"   Trend record writes failed (CD-17): {self.trend_record_failures}\")\n",
             "            pass\n", "T03", "summary drops the failure count"),
    "MT14": (TEL, "            \"details\": dict(details or {}),\n", "            \"details\": {},\n",
             "T02", "details not written"),
    # fix pass 1 (attack s90bx): MX1, MX5, MX2 from the attack, and the finding-1 BREAK
    "MT15": (ORC, "                except Exception as e:\n                    self.trend_record_failures",
             "                except OSError as e:\n                    self.trend_record_failures",
             "T03", "attack MX1: call site catches OSError only (a TypeError/AttributeError escapes)"),
    "MT16": (ORC, "        if getattr(self, 'trend_record_failures', 0):\n",
             "        if getattr(self, 'trend_record_failures', 0) > 1:\n",
             "T03", "attack MX5: summary line only when the count is above 1"),
    "MT17": (ORC, "                except Exception as e:\n                    self.trend_record_failures",
             "                    print('      [DIAG] trend record written', file=sys.stderr)\n"
             "                except Exception as e:\n                    self.trend_record_failures",
             "T04", "attack MX2: an extra stderr line on every good write"),
    "MT18": (TEL, "            lead = '' if self._log_ends_with_newline() else '\\n'\n", "            lead = ''\n",
             "T05", "attack finding 1: partial line not closed (next record glued to the fragment)"),
    "MT19": (TEL, "            lead = '' if self._log_ends_with_newline() else '\\n'\n", "            lead = '\\n'\n",
             "T05", "a new line started even on a healthy log (bytes differ from base)"),
}


def check(cond, tag, msg=""):
    if not cond:
        raise AssertionError(f"[{tag}] {msg}")


def source(rel, ref=None):
    if ref:
        return subprocess.run(["git", "-C", str(REPO), "show", f"{ref}:{rel}"], capture_output=True,
                              text=True, check=True).stdout
    return (CODE / rel).read_text()


def load(rel, name, ref=None):
    src = source(rel, ref)
    m = MUTANTS.get(MUTANT) if ref is None else None
    if m and m[0] == rel and m[1] in src:
        HITS["n"] += 1
        src = src.replace(m[1], m[2], 1)
    mod = types.ModuleType(name)
    mod.__file__ = str(CODE / rel)
    sys.modules[name] = mod
    exec(compile(src, str(CODE / rel) + ("@mutant" if m and m[0] == rel else ""), "exec"), mod.__dict__)
    return mod


_MODS = {}


def modules(ref=None):
    """Load telemetry, then the orchestrator (which imports modules.learning_telemetry)."""
    if "orc" not in _MODS:
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        with contextlib.redirect_stdout(io.StringIO()):
            _MODS["tel"] = load(TEL, "modules.learning_telemetry", ref)
            _MODS["orc"] = load(ORC, "selfplay_orchestrator", ref)
    return _MODS["tel"], _MODS["orc"]


def quiet(fn, *a, **k):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        r = fn(*a, **k)
    return r, out.getvalue(), err.getvalue()


def make_orch(orc, tmp):
    cfg = orc.SelfplayConfig(telemetry_dir=str(Path(tmp) / "telemetry"), fold_work_root=str(Path(tmp) / "runs"),
                             project_root=str(tmp), max_episodes=1)
    o, _out, _err = quiet(orc.SelfplayOrchestrator, cfg, run_id="trend_probe")
    return o


def log_lines(path):
    p = Path(path)
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


# ---------------------------------------------------------------- gates


def t01_record_event_unit():
    tel, _orc = modules()
    tmp = tempfile.mkdtemp(prefix="tr_t01_")
    try:
        t, _o, _e = quiet(tel.LearningTelemetry, output_dir=tmp, run_id="t01")
        check(hasattr(t, "record_event"), "T01", "LearningTelemetry has no record_event")
        quiet(t.record_inner_episode, model_type="lightgbm", training_time_ms=10.0, fitness=0.4, val_r2=0.3,
              policy_id="p1")
        snap = t.latest_snapshot_path.read_bytes()
        before = log_lines(t.health_log_path)
        counters = (t._models_trained_total, t._policies_emitted_total, len(t._episode_buffer),
                    dict(t._logged_events))
        det = {"recent_ratios": [0.6, 0.4, 0.1], "n": 3}
        quiet(t.record_event, "unit_event", det)
        after = log_lines(t.health_log_path)
        check(len(after) == len(before) + 1, "T01", f"lines {len(before)} -> {len(after)}")
        rec = after[-1]
        check(set(rec) == set(before[-1]), "T01", f"envelope keys {sorted(rec)} vs {sorted(before[-1])}")
        check(rec["type"] == "unit_event" and rec["run_id"] == "t01" and rec["pid"] == os.getpid(), "T01",
              f"envelope {rec}")
        check(rec["data"].get("details") == det and "timestamp" in rec["data"], "T01", f"data {rec['data']}")
        check(t.latest_snapshot_path.read_bytes() == snap, "T01", "snapshot changed by record_event")
        now = (t._models_trained_total, t._policies_emitted_total, len(t._episode_buffer), dict(t._logged_events))
        check(now == counters, "T01", f"counters changed {counters} -> {now}")
        check(t.has_logged("inner_episode", "p1"), "T01", "has_logged lost the earlier record")
        for bad in ("", None, "inner_episode", "policy_emission", "promotion"):
            try:
                quiet(t.record_event, bad, {})
            except ValueError:
                continue
            check(False, "T01", f"event_type {bad!r} accepted")
        check(len(log_lines(t.health_log_path)) == len(after), "T01", "a refused type wrote a line")
        t.health_log_path = Path(tmp) / "a_directory"
        t.health_log_path.mkdir()
        try:
            quiet(t.record_event, "unit_event", det)
            check(False, "T01", "write error did not propagate")
        except OSError:
            pass
        return "one enveloped line; snapshot and counters unchanged; bad types refused; errors propagate"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def t02_call_site_writes():
    _tel, orc = modules()
    tmp = tempfile.mkdtemp(prefix="tr_t02_")
    try:
        o = make_orch(orc, tmp)
        check(o.telemetry is not None, "T02", "telemetry not built")
        r, out, err = quiet(o._check_episode_training_trend, H_DEGR)
        check(r == "DEGRADING", "T02", f"returned {r!r}")
        check("ERROR" not in err, "T02", f"error line on a writable log: {err!r}")
        ev = [x for x in log_lines(o.telemetry.health_log_path) if x["type"] == EVENT]
        check(len(ev) == 1, "T02", f"{len(ev)} {EVENT} lines")
        d = ev[0]["data"].get("details", {})
        check(d.get("recent_ratios") == [0.6, 0.4, 0.1], "T02", f"ratios {d}")
        check(d.get("recent_severities") == ["ok", "warning", "critical"], "T02", f"severities {d}")
        check(d.get("recent_episodes") == [4, 5, 6], "T02", f"episodes {d}")
        check(d.get("run_storage_id") == o.run_storage_id and ev[0]["run_id"] == "trend_probe", "T02",
              f"identity {d.get('run_storage_id')} / {ev[0]['run_id']}")
        check(o.trend_record_failures == 0, "T02", f"count {o.trend_record_failures}")
        return "DEGRADING; one line with ratios, severities, episodes, run_storage_id"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _summary_text(o):
    _r, out, _e = quiet(o._print_summary, [])
    return out


def t03_write_failure_diagnostic():
    _tel, orc = modules()
    tmp = tempfile.mkdtemp(prefix="tr_t03_")
    forms = []
    try:
        o = make_orch(orc, tmp)
        check("Trend record writes failed" not in _summary_text(o), "T03", "summary line printed at count 0")
        # form 1: a directory where the health log should be
        o.telemetry.health_log_path = Path(tmp) / "log_is_a_directory"
        o.telemetry.health_log_path.mkdir()
        forms.append(("directory", o))
        # form 2: a read-only log file (root can write anyway; skipped then)
        if os.geteuid() != 0:
            o2 = make_orch(orc, Path(tmp) / "ro")
            p = o2.telemetry.health_log_path
            p.write_text("")
            os.chmod(p, 0o444)
            forms.append(("read-only file", o2))
        # forms 3 and 4 (attack s90bx #2): failures that are not an OSError
        ok_tel = make_orch(orc, Path(tmp) / "ok2").telemetry
        o3 = make_orch(orc, Path(tmp) / "noattr")
        # every telemetry method the run uses except record_event (the pre-CD-17 state)
        o3.telemetry = types.SimpleNamespace(health_log_path=o3.telemetry.health_log_path,
                                             get_health_summary=o3.telemetry.get_health_summary)
        forms.append(("no record_event", o3))
        forms.append(("non-JSON detail", make_orch(orc, Path(tmp) / "nonjson")))
        _r0, ref_out, _e0 = quiet(make_orch(orc, Path(tmp) / "ok")._check_episode_training_trend, H_DEGR)
        for label, ob in forms:
            hist = H_DEGR_NONJSON if label == "non-JSON detail" else H_DEGR
            path = str(ob.telemetry.health_log_path)
            for n in (1, 2):
                try:
                    r, out, err = quiet(ob._check_episode_training_trend, hist)
                except Exception as e:  # noqa: BLE001
                    check(False, "T03", f"{label}: write failure escaped: {e!r}")
                check(r == "DEGRADING", "T03", f"{label}: returned {r!r}")
                check(out == ref_out, "T03", f"{label}: stdout differs from a writable run: {out!r}")
                lines = [x for x in err.splitlines() if x.strip()]
                check(len(lines) == 1, "T03", f"{label}: {len(lines)} stderr lines: {err!r}")
                check(f"record missing or partly written, in {path}: " in lines[0], "T03",
                      f"{label}: line lacks file: {lines}")
                check(ERRNAME[label] in lines[0], "T03", f"{label}: line lacks the error: {lines}")
                check(ob.trend_record_failures == n, "T03", f"{label}: count {ob.trend_record_failures} != {n}")
                check(f"failures this run: {n}" in lines[0], "T03", f"{label}: count not in line: {lines}")
                s = _summary_text(ob)
                check(f"Trend record writes failed (CD-17): {n}" in s, "T03", f"{label}: summary lacks count {n}")
            # the run carries on: a later trend check on a writable log still writes its record
            if label in ("no record_event", "non-JSON detail"):
                ob.telemetry = ok_tel
                r, _out, err = quiet(ob._check_episode_training_trend, H_DEGR)
                check(r == "DEGRADING" and "ERROR" not in err and ob.trend_record_failures == 2, "T03",
                      f"{label}: no recovery after the failure: {r!r} {err!r}")
        return (f"forms {[f[0] for f in forms]}: DEGRADING, one named line each, counted 1,2, "
                f"summary count at 1 and 2, run carries on")
    finally:
        for p in Path(tmp).rglob("*"):
            try:
                os.chmod(p, 0o755)
            except OSError:
                pass
        shutil.rmtree(tmp, ignore_errors=True)


def _normal_snapshot(d):
    drop = ("time", "ago", "hour", "throughput", "generated", "timestamp")
    return {k: v for k, v in d.items() if not any(x in k for x in drop)}


def _normal_line(rec):
    r = {k: v for k, v in rec.items() if k not in ("pid", "host")}
    data = dict(r.get("data", {}))
    for k in list(data):
        if "time" in k:
            data.pop(k)
    r["data"] = data
    return r


def probe(ref):
    """Child: run the fixed probe against base (ref) or the working code, print PROBE_JSON."""
    _tel, orc = modules(ref)
    tmp = tempfile.mkdtemp(prefix="tr_probe_")
    try:
        o = make_orch(orc, tmp)
        res = []
        for name, h in HISTORIES:
            r, out, err = quiet(o._check_episode_training_trend, h)
            res.append([name, r, out, err])
        t = o.telemetry
        quiet(t.record_inner_episode, model_type="lightgbm", training_time_ms=12.0, fitness=0.42, val_r2=0.31,
              survivor_count=50, feature_count=7, policy_id="probe_p1")
        quiet(t.record_policy_emission, policy_id="probe_p1", fitness=0.42, model_type="lightgbm")
        quiet(t.record_promotion, "probe_p1", 0.42)
        snap = json.loads(t.latest_snapshot_path.read_text())
        print("PROBE_JSON " + json.dumps({
            "hits": HITS["n"], "results": res,
            "log": [_normal_line(x) for x in log_lines(t.health_log_path)],
            "snapshot": _normal_snapshot(snap)}), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_probe(ref, mutant):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("TR_MUTANT", None)
    if mutant:
        env["TR_MUTANT"] = mutant
    args = [sys.executable, "-B", __file__, "--probe"] + ([ref] if ref else [])
    p = subprocess.run(args, capture_output=True, text=True, env=env, timeout=900)
    line = next((x for x in p.stdout.splitlines() if x.startswith("PROBE_JSON ")), None)
    if line is None:
        raise RuntimeError(f"probe {ref or 'working'} failed rc={p.returncode}: {p.stderr[-600:]}")
    return json.loads(line[len("PROBE_JSON "):])


def t04_default_unchanged_vs_base():
    src = source(TEL, BASE_REF)
    check("def record_event" not in src, "T04", f"base {BASE_REF} already has record_event; set TR_BASE_REF")
    base = _run_probe(BASE_REF, None)
    new = _run_probe(None, MUTANT)
    HITS["n"] += new["hits"]
    check(base["results"] == new["results"], "T04",
          f"trend results/stdout/stderr differ: base {[r[:2] for r in base['results']]} new {[r[:2] for r in new['results']]}")
    ev = [x for x in new["log"] if x["type"] == EVENT]
    check(len(ev) == 1 and not [x for x in base["log"] if x["type"] == EVENT], "T04",
          f"{len(ev)} new {EVENT} lines")
    rest = [x for x in new["log"] if x["type"] != EVENT]
    check(rest == base["log"], "T04", "the other log lines differ from the base")
    check(new["snapshot"] == base["snapshot"], "T04", "snapshot differs from the base")
    return (f"vs {BASE_REF}: {len(HISTORIES)} trend results, stdout and stderr identical; "
            f"{len(base['log'])} log lines identical + 1 {EVENT}; snapshot identical")


def _fresh_reader(tel, t):
    r = tel.LearningTelemetry.__new__(tel.LearningTelemetry)
    r.health_log_path, r.run_id, r.pid = t.health_log_path, t.run_id, t.pid
    return r


def _parse(path):
    good, bad = [], []
    for raw in Path(path).read_bytes().split(b"\n")[:-1]:
        try:
            good.append(json.loads(raw))
        except ValueError:
            bad.append(raw)
    return good, bad


def t05_partial_line_closed():
    """Fix pass 1, attack s90bx #1: a write cut short leaves a fragment with no newline; the next
    append of any record type must start a new line, so the fragment stays one bad line that readers
    skip and the next record is whole. With a healthy log the bytes are identical to the base."""
    tel, _orc = modules()
    base = load(TEL, "tr_base_learning_telemetry", BASE_REF)
    tmp = tempfile.mkdtemp(prefix="tr_t05_")
    try:
        t, _o, _e = quiet(tel.LearningTelemetry, output_dir=tmp, run_id="t05")
        # (a) healthy log: base _append_to_log and this one write the same bytes (absent log and a
        # log that already ends with a complete line)
        recs = [("inner_episode", {"policy_id": "p1", "fitness": 0.4}), ("policy_emission", {"policy_id": "p1"}),
                (EVENT, {"timestamp": "fixed", "details": {"recent_ratios": [0.6, 0.4, 0.1]}}),
                ("promotion", {"policy_id": "p1", "fitness": 0.4}), ("inner_episode", {"policy_id": "p2"})]
        for pre in (None, b'{"seed_line": 1}\n'):
            out = {}
            for side, fn in (("base", base.LearningTelemetry._append_to_log), ("new", tel.LearningTelemetry._append_to_log)):
                t._logged_events = {}
                t.health_log_path = Path(tmp) / f"healthy_{side}_{pre is None}.jsonl"
                if pre is not None:
                    t.health_log_path.write_bytes(pre)
                for rt, d in recs:
                    fn(t, rt, dict(d))
                out[side] = t.health_log_path.read_bytes()
            check(out["new"] == out["base"], "T05", f"healthy-log bytes differ from base (pre={pre!r})")
        # (b) a fragment left by a cut-short trend write, then records of every kind
        t._logged_events = {}
        t.health_log_path = Path(tmp) / "fragment.jsonl"
        quiet(t.record_inner_episode, model_type="lightgbm", training_time_ms=1.0, fitness=0.4, val_r2=0.3,
              policy_id="p0")
        frag = b'{"schema_version": "1.1.0", "type": "' + EVENT.encode() + b'", "run_id": "t0'
        with open(t.health_log_path, "ab") as f:
            f.write(frag)
        quiet(t.record_inner_episode, model_type="lightgbm", training_time_ms=1.0, fitness=0.5, val_r2=0.3,
              policy_id="p1")
        quiet(t.record_event, EVENT, {"n": 1})
        good, bad = _parse(t.health_log_path)
        check(bad == [frag], "T05", f"fragment not kept as exactly one bad line: {bad!r}")
        check([g["data"].get("policy_id") for g in good if g["type"] == "inner_episode"] == ["p0", "p1"], "T05",
              f"record after the fragment lost: {[g['type'] for g in good]}")
        check(sum(g["type"] == EVENT for g in good) == 1, "T05", "event after the fragment lost")
        check(_fresh_reader(tel, t)._line_in_log("inner_episode", "p1", 0), "T05", "a file reader misses p1")
        # (c) the real thing: the trend write cut short by a file-size limit, then the next record
        try:
            import resource
            import signal
        except ImportError:
            return "healthy bytes == base; fragment closed (no resource module: size-limit form skipped)"
        t._logged_events = {}
        t.health_log_path = Path(tmp) / "cut_short.jsonl"
        quiet(t.record_inner_episode, model_type="lightgbm", training_time_ms=1.0, fitness=0.4, val_r2=0.3,
              policy_id="q0")
        size0 = os.path.getsize(t.health_log_path)
        old_h = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        raised = None
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (size0 + 40, hard))
            try:
                quiet(t.record_event, EVENT, {"recent_ratios": [0.6, 0.4, 0.1]})
            except OSError as e:
                raised = e
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
            signal.signal(signal.SIGXFSZ, old_h)
        added = os.path.getsize(t.health_log_path) - size0
        check(raised is not None and added > 0, "T05", f"cut-short write not produced: raised={raised!r} added={added}")
        quiet(t.record_inner_episode, model_type="lightgbm", training_time_ms=1.0, fitness=0.5, val_r2=0.3,
              policy_id="q1")
        good, bad = _parse(t.health_log_path)
        check(len(bad) == 1, "T05", f"{len(bad)} bad lines after a cut-short write")
        check([g["data"].get("policy_id") for g in good] == ["q0", "q1"], "T05", "record after the cut-short write lost")
        check(t.has_logged("inner_episode", "q1") and _fresh_reader(tel, t)._line_in_log("inner_episode", "q1", 0),
              "T05", "has_logged / file reader disagree on q1")
        return (f"healthy-log bytes == {BASE_REF} (absent and non-empty log); fragment and a real cut-short "
                f"write ({added} bytes) each stay one bad line, the next record whole")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


GATES = {"T01": t01_record_event_unit, "T02": t02_call_site_writes, "T03": t03_write_failure_diagnostic,
         "T04": t04_default_unchanged_vs_base, "T05": t05_partial_line_closed}


def run(sel):
    out = []
    for gid in sel:
        try:
            out.append((gid, "PASS", GATES[gid]()))
        except AssertionError as e:
            out.append((gid, "FAIL", str(e)[:400]))
        except Exception as e:  # noqa: BLE001
            out.append((gid, "CRASH", f"{e!r} {traceback.format_exc(limit=3)[-400:]}"))
    for r in out:
        print(f"{r[1]:5s} {r[0]}  {r[2]}", flush=True)
    print("RESULT_JSON " + json.dumps({"mutant": MUTANT, "hits": HITS["n"], "status": out}), flush=True)
    n = sum(r[1] != "PASS" for r in out)
    print(f"{len(out) - n} passed, {n} failed", flush=True)
    return 1 if n else 0


def _one_mutant(mid):
    _f, _o, _n, gid, desc = MUTANTS[mid]
    env = dict(os.environ, TR_MUTANT=mid, CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, "-B", __file__, "--only", gid], capture_output=True, text=True,
                       env=env, timeout=1800)
    line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT_JSON ")), None)
    if line is None:
        return mid, gid, "ERROR", desc, p.stderr[-300:], 0
    res = json.loads(line[12:])
    st = res["status"][0]
    if res["hits"] == 0:
        v = "NOT APPLIED"
    elif st[1] == "FAIL" and f"[{gid}]" in st[2]:
        v = "KILLED"
    elif st[1] == "PASS":
        v = "SURVIVED"
    else:
        v = "FAILED OTHERWISE"
    return mid, gid, v, desc, st[2][:200], res["hits"]


def run_mutants():
    from concurrent.futures import ThreadPoolExecutor
    workers = max(1, min(len(MUTANTS), (os.cpu_count() or 2) // 2))
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(_one_mutant, MUTANTS))
    killed = 0
    for mid, gid, v, desc, msg, hits in rows:
        killed += v == "KILLED"
        print(f"{mid} {gid} {v:10s} hits={hits} {desc} | {msg}", flush=True)
    print(f"MUTANTS {killed}/{len(MUTANTS)} killed", flush=True)
    return 0 if killed == len(MUTANTS) else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--probe" in a:
        i = a.index("--probe")
        probe(a[i + 1] if len(a) > i + 1 else None)
        sys.exit(0)
    if "--mutants" in a:
        sys.exit(run_mutants())
    sel = list(GATES)
    if "--only" in a:
        sel = [g for g in GATES if g.startswith(a[a.index("--only") + 1].upper())]
    sys.exit(run(sel))
