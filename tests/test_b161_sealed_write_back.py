#!/usr/bin/env python3
"""
Row B161: the sealed pool record names its Step 1 generation (step1_generation, Step 6), and Chapter
13 appends each counted sealed grade to step1_sealed_grade, one row per contributing Step 1 trial,
behind --sealed-write-back (default off). CPU only; synthetic draws and temporary databases only.
Nothing here measures hit rate. Credit is shared: every contributing trial gets the same grade.

Owner 2026-12-19 12:06 PM: credit option (b), behind a setting, default off; rank by trial_score only;
the Step 2-bound generation, and "a record whose two values disagree carries none, is skipped and
logged". Owner 2026-12-22 2:01 PM: "Yes to all twelve recommendations" (P1-P12).

Run:  pytest tests/test_b161_sealed_write_back.py                 gates g1-g29
      python3 tests/test_b161_sealed_write_back.py --mutants      every mutant against its gate
      python3 tests/test_b161_sealed_write_back.py --mutants W1a,W4b
A mutant is one source text replaced in memory (never written as .py). KILLED = its gate fails and the
replaced text was found and run; the plain gate must pass first. Step 6 runs in this process (its real
main()), on the fixture of tests/test_grading_link.py; g15 and g24 use the real Step 1 publication
route of tests/test_step1_b123_published_trial_config.py. Fixture files go under B161_SELFTEST_DIR
(default <repo>/data/b161_selftest/<stamp>/).
"""
import contextlib
import copy
import io
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("B161_SELFTEST_DIR", REPO / "data" / "b161_selftest" / time.strftime("run_%Y%m%dT%H%M%S")))
os.environ["GRADING_SELFTEST_DIR"] = str(WORK / "gl")
for _p in (str(REPO), str(REPO / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BASE_SHA = "7e990950e4a9f9ef7ccd8c3ee112d909b0dc1a03"
SCHEMA = "tfm.e2e.pool_step1_generation.v1"
PG, C13, ORC, DB, WOB = ("prediction_generator", "chapter_13_diagnostics", "chapter_13_orchestrator",
                         "database_system", "window_optimizer_bayesian")

# id: (module, gate, text in the code, weaker text, what it weakens)
MUTANTS = {
    "W1a": (PG, "g2", "    elif want != bound:\n", "    elif False:\n", "bound without comparing the two digests"),
    "W1b": (PG, "g2", "    elif want != bound:\n", "    elif want != want:\n", "the config digest compared with itself"),
    "W1c": (PG, "g6", '    up = getattr(config, "_b161_upstream", None)\n',
            '    _r = _read_json_hashed(config.upstream_config_file)\n'
            '    up = {"sha256": _r[1], "published": {k: _r[0].get(k) for k in _B161_CONFIG_KEYS}}\n',
            "the config read a second time"),
    "W1d": (PG, "g7", "    sidecar = sidecar or {}\n",
            '    _r = _read_json_hashed(Path(config.models_dir) / "best_model.meta.json")\n'
            '    sidecar = {"sha256": _r[1], "step2": _r[0]["data_context"].get("step2")}\n',
            "the sidecar read a second time"),
    "W1e": (PG, "g1", '             "trial_number": t.get("trial_number"), ', '             "trial_number": t.get("row_trial_number"), ',
            "the row ordinal used as the trial number"),
    "W1f": (PG, "g1", '        w2x["step1_generation"] = generation  # [B161]\n',
            '        settings["step1_generation"] = w2x["step1_generation"] = generation\n'
            '        common["settings"] = settings\n', "the field also inside settings (config_id moves)"),
    "W1g": (PG, "g2", '    if generation["state"] == "none":\n',
            '    if generation["state"] == "none":\n        raise RuntimeError("none")\n', "a none state stops the seal"),
    "W1h": (PG, "g1", "        out.append(c)\n    return out, None\n", "        out.append(c)\n    return out[:1], None\n",
            "newest contributor only (credit option (c))"),
    "W1i": (PG, "g3", "    elif s2 is None:\n", "    elif s2 is None and False:\n", "the no-Step-2 case loses its reason"),
    "W1j": (PG, "g4", '    if config.survivor_source != "scored":\n', "    if False:\n", "intersection not named as the reason"),
    "W1k": (PG, "g5", '    elif pub["published_generation_error"] is not None:\n', "    elif False:\n",
            "a published_generation_error ignored"),
    "W2a": (C13, "g25", 'if lineno == grade["ledger_line"] and _lsha == grade.get("line_sha256"):',
            'if lineno == grade["ledger_line"]:', "the graded record found by line number only"),
    "W2b": (C13, "g10", 'if lineno == grade["ledger_line"] and _lsha == grade.get("line_sha256"):',
            "if True:", "the field taken from another record"),
    "W2c": (C13, "g8", 'rec.get("step1_generation", STEP1_GENERATION_ABSENT)', 'rec.get("step1_generation")',
            "an old record not told from a malformed one"),
    "W2d": (C13, "g9", "        if carry_step1_generation and isinstance(rec, dict): ", "        if isinstance(rec, dict): ",
            "the field in the diagnostics with the switch off"),
    "W3a": (ORC, "g13", '            if sg.get("counted_due_new") is not True:\n', '            if sg.get("counted_due") is not True:\n',
            "write-back on a grade another run wrote"),
    "W3b": (ORC, "g12", '            if sg.get("counted_due_new") is not True:\n',
            '            if not any(s.startswith("GRADED_") for s in sg["new_grades_by_state"]):\n',
            "write-back on any new GRADED_* (another arm)"),
    "W3c": (ORC, "g9", "# Chapter 13 module imports\n", "from database_system import DistributedPRNGDatabase\n",
            "database_system imported at module level"),
    "W3d": (ORC, "g9", "sealed_write_back: str = 'off',", "sealed_write_back: str = 'on',", "the switch on by default"),
    "W3e": (ORC, "g8", '            logger.warning("[B161] sealed write-back skipped record_sha256=%s reason=%s",\n'
                       '                           grade.get("record_sha256"), out["reason"])\n', "            pass\n",
            "a skip is not logged"),
    "W3f": (ORC, "g16", "            out.update(written=False, reason=f\"write-back failed: {type(e).__name__}: {e}\")\n",
            "            raise\n", "an exception of the writer ends the cycle"),
    "W3g": (ORC, "g18", '                out["reason"] = _b161_field_problem(sg["due_record_step1_generation"])\n',
            '                out["reason"] = None\n', "the carried field is not checked"),
    "W4a": (DB, "g13", """f"INSERT INTO step1_sealed_grade ({','.join(row)}) "
                        f"VALUES ({','.join('?' * len(row))}) ON CONFLICT DO NOTHING",
""", """f"INSERT OR REPLACE INTO step1_sealed_grade ({','.join(row)}) "
                        f"VALUES ({','.join('?' * len(row))})",
""",
            "a rerun replaces the first rows"),
    "W4b": (DB, "g20", '            conn.execute("PRAGMA journal_mode=WAL")  # [S142] WAL: concurrent NP2 writers\n',
            '            conn.execute("PRAGMA journal_mode=WAL")\n'
            '            conn.execute("CREATE TABLE IF NOT EXISTS step1_sealed_grade (id INTEGER)")\n',
            "the table created in init_database (every reader)"),
    "W4c": (DB, "g16", "                            \"\"\", key).fetchone() is None:\n",
            "                            \"\"\", key).fetchone() is Ellipsis:\n", "the history row is not required"),
    "W4d": (DB, "g16", "WHERE run_id=? AND trial_number=? AND run_id_verified=1", "WHERE run_id=? AND trial_number=?",
            "an unverified history row is accepted"),
    "W4e": (DB, "g21", "        try:\n            g = {k: grade[k]",
            "        self = types_ns(self)\n        try:\n            g = {k: grade[k]", "no BEGIN IMMEDIATE"),
    "W4f": (DB, "g14", "                if first is not None and tuple(first) != now:\n", "                if False:\n",
            "a later grading version adds rows with another result"),
    "W5a": (DB, "g22", "ORDER BY trial_score DESC, recorded_at DESC",
            "ORDER BY COALESCE(downstream_score,trial_score) DESC, recorded_at DESC", "COALESCE kept"),
    "W5b": (DB, "g22", "ORDER BY trial_score DESC, recorded_at DESC", "ORDER BY trial_score DESC", "tie-break dropped"),
    "W5c": (DB, "g22", "                           downstream_score,run_id,seed_range_start,seed_range_end\n",
            "                           run_id,seed_range_start,seed_range_end\n", "downstream_score not returned"),
    "F1a": (DB, "g26", '                    elif not c["study_name"] or conn.execute("""\n', '                    elif False and conn.execute("""\n',
            "the study name is not compared"),
    "F1b": (DB, "g27", 'elif not c["study_name"] or conn', "elif conn", "two empty study names count as a match"),
    "F2a": (DB, "g28", '            if g["membership_hit"] is None: ', "            if False: ", "a null membership_hit stored as 0"),
    "F3a": (ORC, "g29", "not os.path.exists(STEP1_DATABASE)", "False", "an empty database made in the working folder"),
    "W6a": (WOB, "g24", '"run_id": sc["run_id"],', '"run_id": tip["run_id"],', "every trial given the newest run"),
}
MUTANT = os.environ.get("B161_MUTANT") or None


def source_of(name):
    """A module's source text, with the mutant applied when it is this module's."""
    src = (REPO / f"{name}.py").read_text(encoding="utf-8")
    if MUTANT and MUTANTS[MUTANT][0] == name:
        old, new = MUTANTS[MUTANT][2:4]
        assert src.count(old) == 1, f"mutant {MUTANT}: text found {src.count(old)} times"
        src = src.replace(old, new)
        print(f"MUTANT-APPLIED {MUTANT}", flush=True)
    return src


def load(name, src=None, register=True):
    mod = types.ModuleType(name)
    mod.__file__ = str(REPO / f"{name}.py")
    if register:
        sys.modules[name] = mod
    if MUTANT == "W4e" and name == DB:         # a self whose lock step does nothing but migrate
        class NoLock:
            def __init__(self, real):
                self._real = real

            def __getattr__(self, k):
                return (lambda conn: None) if k == "_begin_step1_history_write" else getattr(self._real, k)
        mod.types_ns = NoLock
    exec(compile(source_of(name) if src is None else src, mod.__file__, "exec"), mod.__dict__)
    return mod


if MUTANT:      # before anything else imports it, so every caller gets the weaker one
    load(MUTANTS[MUTANT][0])

import test_grading_link as L                     # noqa: E402  (its fixtures; no gate is run by import)
from utils.step1_run_identity import new_step1_run_id  # noqa: E402

A64, B64, C64, D64, E64 = ("a" * 64, "b" * 64, "c" * 64, "d" * 64, "e" * 64)
R1, R2, R3 = (f"step1_{c * 32}" for c in "123")
GEN = {"published_generation_id": "gen-3", "published_artifact_sha256": A64, "published_sidecar_sha256": B64}


def pub_trial(run_id, trial, rows, *, ordinal=None, gen="gen-1", study="s", **over):
    """One published_trials entry with the keys Step 6 reads, and one it does not."""
    return {"run_id": run_id, "trial_number": trial, "study_name": study, "generation_id": gen,
            "row_trial_number": trial + 1 if ordinal is None else ordinal,
            "generation_artifact_sha256": C64, "rows_in_published_generation": rows, "score": 0.5, **over}


TRIALS = [pub_trial(R3, 4, 7, gen="gen-3"), pub_trial(R1, 1, 20), pub_trial(R1, 0, 13)]


# ================================================================================ Step 6 (W1) ====
def models(name, *, step2="default", base="lightgbm"):
    """A copy of a fixture model whose sidecar carries data_context.step2 (None = no Step 2)."""
    m = WORK / "models" / name
    if not m.exists():
        shutil.copytree(L.F6()["models"][base], m)
        p = m / "best_model.meta.json"
        sc = json.loads(p.read_text())
        if step2 is not None:
            sc.setdefault("data_context", {})["step2"] = (
                {"step2_apply": "on", "config_sha256": D64, "pin_digest": E64, "survivors_npz_sha256": A64}
                if step2 == "default" else step2)
        p.write_text(json.dumps(sc, indent=2))
    return m


def stamped(rows):
    rows = copy.deepcopy(rows)
    for r in rows:
        r["metadata"] = dict(r.get("metadata") or {}, step2={"config_sha256": D64, "applied": True})
    return rows


def step6(name, mdir, *, upstream=None, trials=TRIALS, scored=True, stamp=True, ks=(5, 20), hook=None):
    """Step 6's real main() in this process. upstream: None = the config with the GEN fields and
    `trials`; a dict = these fields instead; "absent"; or raw text. hook(pg, d) may wrap the module.
    Returns (exit code, ledger records or None, stderr, run folder)."""
    d = L.s6_dir(f"b161_{name}", stamped(L.F6()["rows"]) if stamp else None)
    cp = d / "optimal_window_config.json"
    if upstream == "absent":
        cp.unlink()
    elif isinstance(upstream, str):
        cp.write_text(upstream)
    else:
        cfg = json.loads(cp.read_text())
        cfg.update({**GEN, "published_trials": trials} if upstream is None else upstream)
        cp.write_text(json.dumps(cfg))
    pg = load(PG, register=False)
    if hook:
        hook(pg, d)
    argv = ["prediction_generator.py", "--config", "prediction_config.json", "--lottery-history", "dataset.json",
            "--models-dir", str(mdir), "--log-level", "WARNING",
            *(L.SCORED if scored else ["--survivors-forward", "survivors_with_scores.json"]), *L.seal_args(k=ks)]
    old_argv, cwd, err = sys.argv, os.getcwd(), io.StringIO()
    sys.argv = argv
    os.chdir(d)
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            try:
                rc = pg.main() or 0
            except SystemExit as e:
                rc = e.code
    finally:
        sys.argv = old_argv
        os.chdir(cwd)
    return rc, L.ledger(d), err.getvalue(), d


def same_field(recs):
    f = recs[0]["step1_generation"]
    assert all(r["step1_generation"] == f for r in recs)
    return f


def is_none(f, *words):
    assert f["schema"] == SCHEMA and f["state"] == "none"
    assert all(w in f["reason"] for w in words), f["reason"]
    assert [f[k] for k in ("generation_id", "generation_artifact_sha256", "generation_sidecar_sha256",
                           "step2_bound_artifact_sha256", "step2_pin_digest", "rows_total")] == [None] * 6
    assert f["contributors"] == []


def test_g1_seal_bound():
    m = models("bound")
    rc, recs, err, d = step6("g1", m)
    assert rc == 0 and [r["k_requested"] for r in recs] == [5, 20], err[-500:]
    f = same_field(recs)
    want = {"schema": SCHEMA, "state": "bound", "reason": None, "generation_id": "gen-3",
            "generation_artifact_sha256": A64, "generation_sidecar_sha256": B64,
            "step2_bound_artifact_sha256": A64, "step2_pin_digest": E64,
            "upstream_config_sha256": L.G.sha256_file(d / "optimal_window_config.json"),
            "model_sidecar_sha256": L.G.sha256_file(m / "best_model.meta.json"), "rows_total": 40,
            "contributors": [
                {"generation_id": g, "generation_artifact_sha256": C64, "run_id": r, "trial_number": t,
                 "study_name": "s", "row_trial_number": t + 1, "rows": n}
                for g, r, t, n in (("gen-3", R3, 4, 7), ("gen-1", R1, 1, 20), ("gen-1", R1, 0, 13))]}
    assert f == want
    PC = L.PC()
    hist = json.loads((d / "dataset.json").read_text())
    for r in recs:
        assert "step1_generation" not in r["settings"] and r["config_id"] == PC.config_id_for(r["settings"])
        # the record grades live: history published before the seal, the grading version after it
        rows = hist + [{"date": L.TARGET[0], "session": L.TARGET[1], "draw": r["pool"][0]}]
        body = json.dumps(rows).encode()
        pd = d / f"pub_{r['k_requested']}"
        pd.mkdir()
        (pd / f"daily3-20000101T000000000000Z-{r['dataset_sha256'][:12]}.json").write_bytes(
            (d / "dataset.json").read_bytes())
        (pd / f"daily3-29990101T000000000000Z-{L.sha256_bytes(body)[:12]}.json").write_bytes(body)
        ident = {"sha256": L.sha256_bytes(body), "version_id": "g1", "published_utc": "2999-01-01T00:00:00.000000Z",
                 "record_count": len(rows), "filename": "g1.json", "predecessor_sha256": r["dataset_sha256"]}
        assert L.st(L.grade(r, rows, ident, hist, publications=PC.Publications([pd]))) == "GRADED_HIT"
    # an abstention carries it too
    rc, recs, err, _ = step6("g1_abstain", models("bound_gate", base="gate_blocked"))
    assert rc == 3 and len(recs) == 2 and all(r["abstain"] for r in recs), err[-500:]
    assert same_field(recs)["state"] == "bound" and same_field(recs)["contributors"] == want["contributors"]


def test_g2_seal_disagree(caplog):
    m = models("disagree", step2={"step2_apply": "on", "config_sha256": D64, "pin_digest": E64,
                                  "survivors_npz_sha256": B64})
    rc, recs, err, _ = step6("g2", m)
    assert rc == 0 and len(recs) == 2, err[-500:]
    f = same_field(recs)
    is_none(f, A64, B64, "disagree")
    line = f"[B161] step1_generation none: {f['reason']}"
    assert err.count(line) >= 1 and [r.getMessage() for r in caplog.records].count(line) == 1


def test_g3_seal_no_step2():
    rc, recs, err, _ = step6("g3", models("nostep2", step2=None), stamp=False)
    assert rc == 0 and len(recs) == 2, err[-500:]
    f = same_field(recs)
    is_none(f, "no Step 2 binding", "no data_context.step2")
    assert f["model_sidecar_sha256"] and f["upstream_config_sha256"]


def test_g4_seal_intersection():
    rc, recs, err, _ = step6("g4", models("bound"), scored=False)
    assert rc == 0 and len(recs) == 2, err[-500:]
    f = same_field(recs)
    is_none(f, "intersection source: the pool is not built from the Step 2-bound rows")
    assert f["model_sidecar_sha256"] is None          # that source reads no sidecar for B161


@pytest.mark.parametrize("case,upstream,words", [
    ("absent", "absent", ["no upstream config was read"]),
    ("null", {**dict.fromkeys(GEN), "published_trials": []}, ["names no published generation"]),
    ("no_keys", {}, ["names no published generation"]),
    ("error", {**GEN, "published_trials": TRIALS, "published_generation_error": "unreadable tip"},
     ["published_generation_error", "unreadable tip"]),
    ("empty", {**GEN, "published_trials": []}, ["published_trials", "empty"]),
    ("no_run_id", {**GEN, "published_trials": [TRIALS[0], {k: v for k, v in TRIALS[1].items() if k != "run_id"}]},
     ["published_trials[1] has no run_id"]),
    ("bad_rows", {**GEN, "published_trials": [pub_trial(R1, 0, "7")]}, ["published_trials[0] is malformed"]),
])
def test_g5_seal_config_cases(case, upstream, words):
    rc, recs, err, _ = step6(f"g5_{case}", models("bound"), upstream=upstream)
    assert rc == 0 and len(recs) == 2, err[-500:]
    is_none(same_field(recs), *words)


def test_g5_config_not_an_object_is_refused_as_today():
    rc, recs, err, _ = step6("g5_list", models("bound"), upstream="[1]")
    assert rc == 1 and recs is None and "not a JSON object" in err


def test_g6_one_config_read():
    seen = {}

    def hook(pg, d):
        cp, real = d / "optimal_window_config.json", pg.setup_logging

        def swap(config):                              # runs after from_json returned
            seen["first"] = L.G.sha256_file(cp)
            cfg = json.loads(cp.read_text())
            cfg.update(published_generation_id="gen-9", published_trials=TRIALS[:1])
            cp.write_text(json.dumps(cfg))
            seen["second"] = L.G.sha256_file(cp)
            return real(config)
        pg.setup_logging = swap

    rc, recs, err, d = step6("g6", models("bound"), hook=hook)
    assert rc == 0 and seen["first"] != seen["second"], err[-500:]
    f = same_field(recs)
    assert (f["state"], f["generation_id"], len(f["contributors"])) == ("bound", "gen-3", 3)
    assert f["upstream_config_sha256"] == seen["first"]
    canon = json.loads((d / "predictions" / "next_draw_prediction.json").read_text())
    b6 = [i["hash"] for i in canon["agent_metadata"]["inputs"] if i.get("role") == "upstream_config"]
    assert b6 == ["sha256:" + seen["first"]]


def test_g7_one_sidecar_read():
    m = models("swapped")
    p = m / "best_model.meta.json"
    first = p.read_bytes()

    def hook(pg, d):
        real = pg._w2_input_identity

        def then_swap(*a, **k):
            out = real(*a, **k)
            sc = json.loads(first)
            sc["data_context"]["step2"]["survivors_npz_sha256"] = B64
            p.write_text(json.dumps(sc))
            return out
        pg._w2_input_identity = then_swap

    try:
        rc, recs, err, _ = step6("g7", m, hook=hook)
        assert p.read_bytes() != first
    finally:
        p.write_bytes(first)
    assert rc == 0, err[-500:]
    f = same_field(recs)
    assert f["state"] == "bound" and f["model_sidecar_sha256"] == L.sha256_bytes(first)


# ============================================================== Chapter 13 (W2, W3) and the table ====
def bound(contributors=None, **over):
    cs = [{"generation_id": t["generation_id"], "generation_artifact_sha256": C64, "run_id": t["run_id"],
           "trial_number": t["trial_number"], "study_name": t["study_name"],
           "row_trial_number": t["row_trial_number"], "rows": t["rows_in_published_generation"]}
          for t in TRIALS] if contributors is None else contributors
    return {"schema": SCHEMA, "state": "bound", "reason": None, "generation_id": "gen-3",
            "generation_artifact_sha256": A64, "generation_sidecar_sha256": B64, "step2_bound_artifact_sha256": A64,
            "step2_pin_digest": E64, "upstream_config_sha256": C64, "model_sidecar_sha256": D64,
            "contributors": cs, "rows_total": sum(c["rows"] for c in cs), **over}


def record(pool, field=None, target=L.EV199, **kw):
    r = L.rec_next(target, pool, **kw)
    return r if field is None else L.seal({**r, "step1_generation": field})


def hit(field=None, **kw):
    return record(L.incl(L.y(L.EV199)), field, **kw)


def cdir(name, recs, **kw):
    return L.c13_dir(f"b161_{name}", [(L.V1, "v1"), (L.A2_ROWS, "a2")], recs, **kw)


def database(d):
    if DB not in sys.modules:
        load(DB)
    return sys.modules[DB].DistributedPRNGDatabase(str(d / "prng_analysis.db"))


def add_history(d, trials):
    """step1_trial_history rows through the real writer."""
    db = database(d)
    for run_id, n in trials:
        db.write_step1_trial(run_id, "s", n, "java_lcg", 0, 9, dict(window_size=8, offset=1, skip_min=0, skip_max=5,
                             session="evening", forward_threshold=0.5, reverse_threshold=0.5), 3.0, 1, 1, 3)


ALL3 = [(R3, 4), (R1, 1), (R1, 0)]


def table(d, cols="*"):
    """The rows of step1_sealed_grade as dicts; None when there is no table (or no database)."""
    p = d / "prng_analysis.db"
    if not p.exists():
        return None
    with contextlib.closing(sqlite3.connect(p)) as c:
        c.row_factory = sqlite3.Row
        if not c.execute("SELECT 1 FROM sqlite_master WHERE name='step1_sealed_grade'").fetchone():
            return None
        return [dict(r) for r in c.execute(f"SELECT {cols} FROM step1_sealed_grade ORDER BY id")]


def orc_module():
    L.PC()                                             # one pool_contract for the grader and the fixtures
    if ORC not in sys.modules:
        load(ORC)
    return sys.modules[ORC]


def cycle(d, switch="on", arm=None, mod=None):
    """One real sealed run_cycle in d, built by the real constructor. Returns its result."""
    mod = mod or orc_module()
    cwd = os.getcwd()
    os.chdir(d)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            kw = {} if switch is None else {"sealed_write_back": switch}
            o = mod.Chapter13Orchestrator(use_llm=False, pool_source="sealed", sealed_arm=arm, **kw)
            o._detect_hit_regression = lambda _d: False
            o.trigger_manager.request_approval = lambda ev: None
            res = o.run_cycle()
        res["sealed"] = o._last_sealed_grading
        assert res["outcome"] != "error" and "error" not in res, res
        return res
    finally:
        os.chdir(cwd)


def grades_of(d):
    return [json.loads(x) for x in (d / "predictions" / "pool_grades.jsonl").read_text().splitlines()]


def not_written(res, caplog, *words, sha=None):
    """No row, and one log line that names the record and the reason."""
    s = res["steps"]["s140b"]
    assert s["written"] is False and s["rows_written"] == 0 and all(w in s["reason"] for w in words), s
    lines = [r.getMessage() for r in caplog.records if "[B161] sealed write-back skipped" in r.getMessage()]
    assert len(lines) == 1 and s["reason"] in lines[0], lines
    if sha:
        assert sha in lines[0]
    caplog.clear()


STABLE = ("state", "arm_id", "record_sha256", "ledger_line", "line_sha256", "membership_hit", "k_distinct", "baseline_p",
          "target", "grading_version_id")


def test_g8_old_record(caplog):
    rec = hit()
    assert "step1_generation" not in rec
    on, off = cdir("g8_on", [rec]), cdir("g8_off", [rec])
    add_history(on, ALL3)
    res = cycle(on)
    not_written(res, caplog, "sealed before B161", sha=rec["record_sha256"])
    cycle(off, None, mod=base_orchestrator())
    assert [{k: g.get(k) for k in STABLE} for g in grades_of(on)] == \
        [{k: g.get(k) for k in STABLE} for g in grades_of(off)]
    assert res["sealed"]["due_grade"]["state"] == "GRADED_HIT" and table(on) is None


def base_orchestrator():
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_SHA}:chapter_13_orchestrator.py"],
                         capture_output=True, check=True).stdout.decode("utf-8")
    L.PC()
    return load(ORC, src, register=False)


def test_g9_off_equals_base(caplog, monkeypatch):
    abst = L.seal({**L.rec_next(L.EV199, [], abstain=True, reason="signal_gate"), "step1_generation": bound()})
    near = record([(L.y(L.EV199) + 1) % 1000], bound())
    used = []

    class Recorder(types.ModuleType):
        def __getattr__(self, k):
            if not k.startswith("__"):
                used.append(k)
                return object
            raise AttributeError(k)

    monkeypatch.setitem(sys.modules, DB, Recorder(DB))
    L.PC()
    new = load(ORC, register=False)                    # loaded with the recorder in place
    base = base_orchestrator()
    for name, recs in (("missing", []), ("abstain", [abst]), ("near", [near]), ("hit", [hit(bound())])):
        got = []
        for who, mod, switch in (("base", base, None), ("default", new, None), ("off", new, "off")):
            d = cdir(f"g9_{name}_{who}", recs)
            caplog.clear()
            with caplog.at_level(logging.INFO):
                res = cycle(d, switch, mod=mod)
            lines = [(r.levelname, r.getMessage()) for r in caplog.records
                     if "S140b" in r.getMessage() or "B161" in r.getMessage()]
            got.append((res["steps"]["s140b"], lines, res["outcome"], sorted(res["steps"])))
            assert not (d / "prng_analysis.db").exists()
            # the diagnostics files keep their form too (test_c13_audit_result_g.py GA2)
            assert not [k for k in res["sealed"] if k.startswith("due_record")]
        assert got[0] == got[1] == got[2], name
        assert len(got[0][1]) == 1
    assert used == []


def expected_rows(d, res, state_hit):
    sg = res["sealed"]
    g = next(x for x in grades_of(d) if x.get("record_sha256") == sg["due_grade"]["record_sha256"])
    common = {"record_sha256": g["record_sha256"], "ledger_line": g["ledger_line"], "line_sha256": g["line_sha256"],
              "arm_id": g["arm_id"], "target_date": g["target"]["date"], "target_session": g["target"]["session"],
              "grading_dataset_sha256": sg["grading_dataset_sha256"], "grading_version_id": g["grading_version_id"],
              "state": g["state"], "membership_hit": state_hit, "k_distinct": g["k_distinct"],
              "baseline_p": g["baseline_p"], "generation_id": "gen-3", "generation_artifact_sha256": A64,
              "study_name": "s", "rows_total": 40, "rows_skipped": 0}
    return [{**common, "run_id": r, "trial_number": t, "rows": n} for r, t, n in ((R3, 4, 7), (R1, 1, 20), (R1, 0, 13))]


def rows_only(d):
    return [{k: v for k, v in r.items() if k not in ("id", "written_at")} for r in table(d) or []]


def history_bytes(d):
    with contextlib.closing(sqlite3.connect(d / "prng_analysis.db")) as c:
        return c.execute("SELECT * FROM step1_trial_history ORDER BY id").fetchall()


def test_g10_on_counted_hit():
    # an earlier line and a later line of other records carry other contributors
    other = record(L.excl(L.y(L.dkey(199, "midday"))), bound([dict(bound()["contributors"][0], rows=1)]),
                   target=L.dkey(199, "midday"), generated_at=L.GEN_OK_V0)
    later = hit(bound([dict(bound()["contributors"][0], rows=2)]), generated_at="2000-07-20T11:00:00.000000Z")
    rec = hit(bound())
    d = cdir("g10", [other, rec, later])
    add_history(d, ALL3)
    before = history_bytes(d)
    res = cycle(d)
    assert res["sealed"]["due_grade"]["record_sha256"] == rec["record_sha256"]
    assert res["sealed"]["due_record_sha256"] == rec["record_sha256"]
    assert res["steps"]["s140b"] == {"written": True, "reason": None, "rows_written": 3, "contributors_skipped": []}
    assert rows_only(d) == expected_rows(d, res, 1)
    assert history_bytes(d) == before                  # trial rows are not updated


def test_g11_on_counted_miss():
    d = cdir("g11", [record([(L.y(L.EV199) + 1) % 1000], bound())])
    add_history(d, ALL3)
    res = cycle(d)
    assert res["sealed"]["due_grade"]["state"] == "GRADED_MISS"
    rows = rows_only(d)
    assert rows == expected_rows(d, res, 0) and not any("near" in k for k in rows[0])
    assert all(r[-1] == 1 and r[23] is None for r in history_bytes(d))      # downstream_score stays NULL


def test_g12_on_not_counted(caplog):
    good = hit(bound())
    rr = L.PC().RELEASE_RECORD_NAME

    def case(name, recs, want_state, *, arm=None, prep=None, words=(), **kw):
        d = cdir(f"g12_{name}", recs, **kw)
        add_history(d, ALL3)
        if prep:
            prep(d)
        caplog.clear()
        res = cycle(d, arm=arm)
        dg = res["sealed"]["due_grade"] or {}
        assert dg.get("state") == want_state, (name, dg)
        not_written(res, caplog, "no counted grade", *words, sha=dg.get("record_sha256"))
        assert table(d) is None, name
        return res

    def damage(d):
        p = d / "predictions" / "sealed_pools.jsonl"
        p.write_bytes(p.read_bytes()[1:])

    case("missing", [], "ERROR_MISSING")
    case("abstained", [L.seal({**L.rec_next(L.EV199, [], abstain=True, reason="signal_gate"),
                               "step1_generation": bound()})], "ABSTAINED")
    case("damaged", [good], "ERROR_SEAL_DAMAGED", arm="step6_k20", prep=damage)
    # the counted hit is another arm's; the primary arm sealed nothing for the draw
    res = case("other_arm", [good], "ERROR_MISSING", arm="step6_k5")
    assert res["sealed"]["primary_arm"] == "step6_k5"

    def unreadable_after_grade(d):
        cycle(d, "off")
        (d / "predictions" / rr).mkdir()
    # the counted hit already in the file is held as unsettled: no due grade this run
    res = case("release_unreadable", [good], None, arm="step6_k20", prep=unreadable_after_grade)
    assert res["sealed"].get("due_unsettled") and res["sealed"]["counted_due"] is False

    def loss_seen(d):
        unreadable_after_grade(d)
        (d / "predictions" / "sealed_pools.receipts.jsonl").write_bytes(b"")
    d = cdir("g12_loss", [good])
    add_history(d, ALL3)
    loss_seen(d)
    caplog.clear()
    res = cycle(d, arm="step6_k20")
    assert res["sealed"].get("seal_loss_seen"), res["sealed"]
    not_written(res, caplog, "no counted grade")
    assert table(d) is None


def grade_dict(**over):
    return {"record_sha256": A64, "ledger_line": 1, "line_sha256": B64, "arm_id": "step6_k20",
            "target_date": "2000-01-01", "target_session": "evening", "grading_dataset_sha256": C64,
            "grading_version_id": "v1", "state": "GRADED_HIT", "membership_hit": True, "k_distinct": 20,
            "baseline_p": 0.02, "generation_id": "gen-3", "generation_artifact_sha256": A64, **over}


def test_g13_rerun(caplog):
    # the grade was written by a run with the switch off: a later run with it on writes nothing
    d = cdir("g13", [hit(bound())])
    add_history(d, ALL3)
    cycle(d, "off")
    caplog.clear()
    res = cycle(d)
    assert res["sealed"]["counted_due"] is True and res["sealed"]["counted_due_new"] is False
    not_written(res, caplog, "no counted grade")
    assert table(d) is None
    # the same cycle twice with it on: the rows once
    d = cdir("g13b", [hit(bound())])
    add_history(d, ALL3)
    assert cycle(d)["steps"]["s140b"]["rows_written"] == 3
    first = table(d)
    assert cycle(d)["steps"]["s140b"]["written"] is False and table(d) == first
    # the writer called twice directly
    db, cs = database(d), bound()["contributors"]
    assert db.write_sealed_grade(grade_dict(), cs, 40)["rows_written"] == 3
    before = table(d)
    again = db.write_sealed_grade(grade_dict(), cs, 40)
    assert again["rows_written"] == 0 and "already on record" in again["reason"] and table(d) == before


def test_g14_later_version(tmp_path, caplog):
    add_history(tmp_path, ALL3[:2])
    db, cs = database(tmp_path), bound()["contributors"]
    assert db.write_sealed_grade(grade_dict(), cs, 40)["rows_written"] == 2
    first = table(tmp_path)
    add_history(tmp_path, ALL3[2:])                    # now tied: still no row with the later result
    caplog.clear()
    out = db.write_sealed_grade(grade_dict(grading_version_id="v2", grading_dataset_sha256=D64, state="GRADED_MISS",
                                           membership_hit=False), cs, 40)
    assert out["rows_written"] == 0 and "earlier grade" in out["reason"] and table(tmp_path) == first
    line, = [r.getMessage() for r in caplog.records if "earlier grade" in r.getMessage()]
    assert all(w in line for w in ("version=v1", "version=v2", "GRADED_HIT", "GRADED_MISS", A64))


def test_g16_untied_contributor(caplog, monkeypatch):
    unverified = new_step1_run_id()
    cs = bound()["contributors"]
    bad = [(dict(cs[0], trial_number=None, rows=1), "trial_number_unavailable"),
           (dict(cs[0], trial_number=77, rows=2), "no_verified_trial_history_row"),
           (dict(cs[0], run_id="step1_java_lcg_0", rows=4), "unverified_step1_run_id"),
           (dict(cs[0], run_id=unverified, trial_number=0, rows=8), "no_verified_trial_history_row"),
           (dict(cs[1], rows=16), "same_run_and_trial_listed_twice")]
    d = cdir("g16", [hit(bound(cs + [b for b, _ in bad]))])
    add_history(d, ALL3 + [(unverified, 0), ("step1_java_lcg_0", 4)])
    with contextlib.closing(sqlite3.connect(d / "prng_analysis.db")) as c:
        c.execute("UPDATE step1_trial_history SET run_id_verified=0 WHERE run_id=?", (unverified,))
        c.commit()
    s = cycle(d)["steps"]["s140b"]
    assert s["written"] is True and s["rows_written"] == 3
    assert s["contributors_skipped"] == [{"run_id": b["run_id"], "trial_number": b["trial_number"], "rows": b["rows"],
                                          "reason": why} for b, why in bad]
    assert [(r["run_id"], r["trial_number"], r["rows"], r["rows_total"], r["rows_skipped"]) for r in table(d)] == [
        (R3, 4, 7, 71, 31), (R1, 1, 20, 71, 31), (R1, 0, 13, 71, 31)]
    msgs = [r.getMessage() for r in caplog.records if "contributor skipped" in r.getMessage()]
    assert len(msgs) == 5 and all(f"cause={why} " in m for m, (_b, why) in zip(msgs, bad))
    # none tied: no row and no table
    d = cdir("g16_none", [hit(bound(cs[:1]))])
    add_history(d, [(R1, 0)])
    caplog.clear()
    not_written(cycle(d), caplog, "no contributor tied")
    assert table(d) is None
    # a failing database never fails the cycle, and the triggers still run
    d = cdir("g16_fail", [hit(bound())])
    (d / "prng_analysis.db").mkdir()
    caplog.clear()
    res = cycle(d)
    not_written(res, caplog, "write-back failed", "OperationalError")
    assert "triggers" in res["steps"] and not res["steps"]["triggers"].get("skipped")
    # a writer that fails inside returns the reason
    db = database(cdir("g16_drop", []))
    with contextlib.closing(sqlite3.connect(db.db_path)) as c:
        c.execute("DROP TABLE step1_trial_history")
        c.commit()
    out = db.write_sealed_grade(grade_dict(), cs, 40)
    assert out["rows_written"] == 0 and "write_sealed_grade failed" in out["reason"]


def test_g27_study_name_is_part_of_the_match(tmp_path, caplog):
    """Run id and trial number match; the study name decides. Empty or null never matches: such a row
    or entry does not say which study it is (before fix round 1 each of these was written)."""
    c0 = bound()["contributors"][0]
    for i, (in_history, in_entry, written) in enumerate((
            ("s", "s", 1), ("s", "other", 0), ("s", "S", 0), ("", "s", 0), ("", "", 0), ("", None, 0), ("s", "", 0),
            ("s", None, 0))):
        d = tmp_path / str(i)
        d.mkdir()
        db = database(d)
        db.write_step1_trial(R3, in_history, 4, "java_lcg", 0, 9, {"window_size": 8}, 3.0, 1, 1, 3)
        caplog.clear()
        out = db.write_sealed_grade(grade_dict(), [dict(c0, study_name=in_entry)], 7)
        assert out["rows_written"] == written, (in_history, in_entry, out)
        if written:
            assert out["contributors_skipped"] == [] and [r["study_name"] for r in table(d)] == ["s"]
        else:
            assert [s["reason"] for s in out["contributors_skipped"]] == ["study_name_mismatch"] and table(d) is None
            assert sum("cause=study_name_mismatch " in r.getMessage() for r in caplog.records) == 1
    # the column refuses a null study name, so a history row can only hold an empty one
    with contextlib.closing(sqlite3.connect(db.db_path)) as c, pytest.raises(sqlite3.IntegrityError):
        c.execute("UPDATE step1_trial_history SET study_name=NULL")


@pytest.mark.parametrize("value,stored", [(None, None), (0, 0), (1, 1), (False, 0), (True, 1)])
def test_g28_null_membership_hit(value, stored, tmp_path, caplog):
    add_history(tmp_path, ALL3)
    out = database(tmp_path).write_sealed_grade(grade_dict(membership_hit=value), bound()["contributors"], 40)
    if stored is None:                                 # membership_hit is NOT NULL: skipped, not stored
        assert out == {"rows_written": 0, "contributors_skipped": [], "reason": "membership_hit is null"}
        assert table(tmp_path) is None
        assert sum("membership_hit is null" in r.getMessage() for r in caplog.records) == 1
    else:
        assert out["rows_written"] == 3 and [r["membership_hit"] for r in table(tmp_path)] == [stored] * 3


def test_g29_no_database_is_made(tmp_path, monkeypatch, caplog):
    why = "no prng_analysis.db in the working folder"
    on, off = cdir("g29_on", [hit(bound())]), cdir("g29_off", [hit(bound())])
    res = cycle(on)
    not_written(res, caplog, why)
    assert res["sealed"]["counted_due_new"] is True and res["steps"]["s140b"]["reason"] == why
    cycle(off, "off")
    names = lambda d: sorted(p.name for p in d.iterdir())
    assert names(on) == names(off) and not [n for n in names(on) if n.startswith("prng_analysis.db")]
    # the write-back alone, from an empty folder: still empty after it
    monkeypatch.chdir(on)
    with contextlib.redirect_stdout(io.StringIO()):
        o = orc_module().Chapter13Orchestrator(use_llm=False, pool_source="sealed", sealed_write_back="on")
    empty = tmp_path / "elsewhere"
    empty.mkdir()
    monkeypatch.chdir(empty)
    assert o._b161_write_back(res["sealed"])["reason"] == why and list(empty.iterdir()) == []
    # the same call where the database is: written
    add_history(empty, ALL3)
    assert o._b161_write_back(res["sealed"])["rows_written"] == 3


def test_g17_join_by_optuna_number():
    c = dict(bound()["contributors"][1], trial_number=5, row_trial_number=2)
    d = cdir("g17", [hit(bound([c]))])
    add_history(d, [(R1, 2), (R1, 5)])
    assert cycle(d)["steps"]["s140b"]["rows_written"] == 1
    assert [(r["run_id"], r["trial_number"]) for r in table(d)] == [(R1, 5)]


@pytest.mark.parametrize("name,field", [
    ("schema", bound(schema="tfm.e2e.pool_step1_generation.v2")), ("not_object", [1]), ("null", {"schema": None}),
    ("null_id", bound(generation_id=None)), ("null_sidecar", bound(model_sidecar_sha256=None)),
    ("disagree", bound(step2_bound_artifact_sha256=B64)), ("contributors", {**bound(), "contributors": {"a": 1}}),
    ("empty", bound([])), ("rows", bound([dict(bound()["contributors"][0], rows=True)], rows_total=1)),
    ("total", bound(rows_total=41)), ("state", bound(state="maybe"))])
def test_g18_malformed_field(name, field, caplog):
    d = cdir(f"g18_{name}", [hit(field)])
    add_history(d, ALL3)
    res = cycle(d)
    not_written(res, caplog, "malformed step1_generation")
    assert res["sealed"]["due_grade"]["state"] == "GRADED_HIT" and res["sealed"]["counted_due_new"] is True
    assert table(d) is None


def test_g18_none_field_is_skipped_with_its_reason(caplog):
    f = {**bound([]), **dict.fromkeys(GEN), "state": "none", "reason": "the two generation values disagree", "rows_total": None}
    d = cdir("g18_none", [hit(f)])
    add_history(d, ALL3)
    not_written(cycle(d), caplog, "step1_generation none", "values disagree")
    assert table(d) is None


def test_g19_tampered_field(caplog):
    rec = hit(bound())
    bad = copy.deepcopy(rec)
    bad["step1_generation"]["contributors"][0]["rows"] = 6
    # the record itself: its digest covers the field
    h = L.hist_before(L.EV199)
    g = L.grade(bad, L.A2_ROWS, L.identity(L.A2_ROWS, "a2", L.file_sha(L.V1)), h)
    assert L.st(g) == "ERROR_MALFORMED" and L.st(L.grade(rec, L.A2_ROWS, L.identity(
        L.A2_ROWS, "a2", L.file_sha(L.V1)), h)) != "ERROR_MALFORMED"
    # through the ledger, with the receipt of the sealed bytes: never counted, no row
    d = cdir("g19", [rec])
    (d / "predictions" / "sealed_pools.jsonl").write_text(json.dumps(bad) + "\n")
    add_history(d, ALL3)
    res = cycle(d, arm="step6_k20")
    assert res["sealed"]["due_grade"]["state"] in ("ERROR_MALFORMED", "ERROR_SEAL_DAMAGED")
    not_written(res, caplog, "no counted grade")
    assert table(d) is None


def test_g25_record_bytes_changed():
    """The ledger line changes between the grading and the read of the graded record."""
    d = cdir("g25", [hit(bound())])
    add_history(d, ALL3)
    other = json.dumps(hit(bound([dict(bound()["contributors"][0], rows=1)]))) + "\n"
    PC = L.PC()
    real = PC.grade_sealed_ledger

    def then_change(*a, **k):
        out = real(*a, **k)
        (d / "predictions" / "sealed_pools.jsonl").write_text(other)
        return out
    PC.grade_sealed_ledger = then_change
    try:
        res = cycle(d)
    finally:
        PC.grade_sealed_ledger = real
    assert res["sealed"]["counted_due_new"] is True
    assert not [k for k in res["sealed"] if k.startswith("due_record")]
    assert "could not be read" in res["steps"]["s140b"]["reason"] and table(d) is None


# ==================================================================================== database ====
def test_g20_reader_never_creates(tmp_path):
    add_history(tmp_path, ALL3)
    assert table(tmp_path) is None
    with contextlib.closing(sqlite3.connect(tmp_path / "prng_analysis.db")) as holder:
        holder.execute("BEGIN IMMEDIATE")
        t = time.monotonic()
        got = database(tmp_path).get_best_step1_params("java_lcg")
        assert time.monotonic() - t < 1.0 and len(got) == 3
        holder.rollback()
    assert table(tmp_path) is None


def test_g21_first_writers_create_once(tmp_path, monkeypatch):
    add_history(tmp_path, ALL3)
    cs, gate, out = bound()["contributors"], threading.Barrier(2), []
    dbs = [database(tmp_path), database(tmp_path)]
    connect, sent = sqlite3.connect, {}

    def traced(*a, **k):
        c = connect(*a, **k)
        c.set_trace_callback(sent.setdefault(threading.get_ident(), []).append)
        return c

    def write(db, sha):
        gate.wait()
        out.append(db.write_sealed_grade(grade_dict(record_sha256=sha), cs, 40))

    monkeypatch.setattr(sqlite3, "connect", traced)
    for shas in ((A64, A64), (B64, C64)):
        ts = [threading.Thread(target=write, args=x) for x in zip(dbs, shas)]
        [t.start() for t in ts]
        [t.join() for t in ts]
    monkeypatch.setattr(sqlite3, "connect", connect)
    assert sorted(o["rows_written"] for o in out[:2]) == [0, 3] and [o["rows_written"] for o in out[2:]] == [3, 3]
    assert sorted(r["record_sha256"] for r in table(tmp_path)) == [A64] * 3 + [B64] * 3 + [C64] * 3
    for stmts in sent.values():                        # the lock is taken before the table is looked at
        s = [" ".join(x.split()) for x in stmts]
        begin = s.index("BEGIN IMMEDIATE")
        assert all(i > begin for i, x in enumerate(s) if "step1_sealed_grade" in x)


def test_g22_rank_trial_score(tmp_path):
    db = database(tmp_path)
    params = dict(window_size=8, offset=1, skip_min=0, skip_max=5, session="evening", forward_threshold=0.5,
                  reverse_threshold=0.5)
    for n, score in enumerate((100.0, 300.0, 200.0, 300.0)):
        db.write_step1_trial(R1, "s", n, "java_lcg", n, n + 9, params, score, 1, 1, 3)
    with contextlib.closing(sqlite3.connect(db.db_path)) as c:       # a pre-B160 stamp on the lowest
        c.execute("UPDATE step1_trial_history SET downstream_score=999 WHERE trial_number=0")
        c.commit()
    got = db.get_best_step1_params("java_lcg")
    assert [(r["trial_score"], r["seed_range_start"]) for r in got] == [(300, 3), (300, 1), (200, 2), (100, 0)]
    assert all(list(r) == ["window_size", "offset", "skip_min", "skip_max", "session", "forward_threshold",
                           "reverse_threshold", "trial_score", "downstream_score", "run_id", "seed_range_start",
                           "seed_range_end"] for r in got)
    assert got[-1]["downstream_score"] == 999


def test_g23_switch_values(tmp_path, monkeypatch, capsys):
    m = orc_module()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="sealed_write_back='maybe'"):
        m.Chapter13Orchestrator(use_llm=False, pool_source="sealed", sealed_write_back="maybe")
    with pytest.raises(ValueError, match="needs pool_source='sealed'"):
        m.Chapter13Orchestrator(use_llm=False, pool_source="legacy", sealed_write_back="on")
    assert m.Chapter13Orchestrator(use_llm=False).sealed_write_back == "off"
    monkeypatch.setattr(sys, "argv", ["c13", "--help"])
    with pytest.raises(SystemExit):
        m.main()
    assert "--sealed-write-back {off,on}" in capsys.readouterr().out
    seen = []

    class Stop(Exception):
        pass

    def fake(**kw):
        seen.append(kw)
        raise Stop

    monkeypatch.setattr(m, "Chapter13Orchestrator", fake)
    for extra in ([], ["--sealed-write-back", "off"], ["--sealed-write-back", "on"]):
        monkeypatch.setattr(sys, "argv", ["c13", "--status", "--pool-source", "sealed", *extra])
        with pytest.raises(Stop):
            m.main()
    assert [kw.get("sealed_write_back", "not passed") for kw in seen] == ["not passed", "not passed", "on"]


# =========================================================== the real Step 1 publication route ====
def three_generations(request):
    """Run 1 contributes, run 2 publishes and contributes nothing, run 3 contributes (the B123 Run 3
    shape). Returns (root, config, [run_id of each generation, oldest first])."""
    import test_step1_b123_published_trial_config as T
    root = request.getfixturevalue("root")
    root.run([(T.A, 6), (T.B, 4)])
    root.run([(T.C, 0)], seed_start=5000)
    cfg = root.run([(T.C, 5)], seed_start=9000)
    gens = sorted((root.current.parent).glob("*/*.json")) if root.current.parent.name == "generations" else []
    ids = []
    for p in gens:
        o = json.loads(p.read_text())
        if isinstance(o, dict) and "parent_generation_id" in o:
            ids.append((o["created_at"], o["generation_id"], o["run_id"]))
    return root, cfg, [(g, r) for _t, g, r in sorted(ids)]


@pytest.fixture
def root(tmp_path, monkeypatch):
    import test_step1_b123_published_trial_config as T
    fn = getattr(T.root, "__wrapped__", None) or T.root.__pytest_wrapped__.obj
    yield from fn(tmp_path, monkeypatch)


def test_g24_w6_run_id(request):
    root, cfg, gens = three_generations(request)
    assert len(gens) == 3 and len({r for _g, r in gens}) == 3
    by_gen = dict(gens)
    assert [t["generation_id"] for t in cfg["published_trials"]] == [gens[2][0], gens[0][0], gens[0][0]]
    assert [t["run_id"] for t in cfg["published_trials"]] == [by_gen[t["generation_id"]] for t in cfg["published_trials"]]
    # nothing else in the published fields changes: BASE's function on the same disk
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_SHA}:window_optimizer_bayesian.py"],
                         capture_output=True, check=True).stdout.decode("utf-8")
    was = load(WOB, src, register=False).describe_published_generation()
    now = sys.modules[WOB].describe_published_generation()
    assert was == {**now, "published_trials": [{k: v for k, v in t.items() if k != "run_id"}
                                               for t in now["published_trials"]]}


def test_g15_cumulative_chain(request):
    root, cfg, gens = three_generations(request)
    pg = load(PG, register=False)
    conf = pg.PredictionConfig(survivor_source="scored")
    conf._b161_upstream = {"sha256": C64, "published": {k: cfg.get(k) for k in pg._B161_CONFIG_KEYS}}
    f = pg._step1_generation_record(conf, {"sha256": D64, "step2": {
        "survivors_npz_sha256": cfg["published_artifact_sha256"], "pin_digest": E64}})
    assert f["state"] == "bound" and f["generation_id"] == gens[2][0] and f["rows_total"] == 15
    want = [(gens[2][1], 0, 5), (gens[0][1], 1, 4), (gens[0][1], 0, 6)]
    assert [(c["run_id"], c["trial_number"], c["rows"]) for c in f["contributors"]] == want
    # the trial history is the one the real Step 1 callback wrote in this folder
    d = cdir("g15", [hit(f)])
    shutil.copy(root.tmp / "prng_analysis.db", d / "prng_analysis.db")
    assert cycle(d)["steps"]["s140b"]["rows_written"] == 3
    assert [(r["run_id"], r["trial_number"], r["rows"], r["rows_total"]) for r in table(d)] == [(*w, 15) for w in want]
    assert gens[1][1] not in {r["run_id"] for r in table(d)}


@pytest.mark.parametrize("own_rows", [0, 5])
def test_g26_no_credit_to_another_studys_trial(root, own_rows, caplog):
    """Attack s582a F1. Study S0 checkpoints 8 rows of its trial 1 in the pre-B160 format and is not
    published. Study S1 resumes that checkpoint; its own next trial is also number 1."""
    import test_step1_b123_published_trial_config as T
    root.legacy_checkpoint = True
    T._checkpoint_only(root, [(T.B, 0), (T.A2, 8)])
    s0 = root.studies[-1]
    T._checkpoint_only(root, [(T.B, 0)], run_id="other")
    s1 = root.studies[-1]
    cfg = root.run([(T.C, own_rows, {"first_seed": 700})], resume=s1, resume_checkpoint="crashed")
    pg = load(PG, register=False)
    conf = pg.PredictionConfig(survivor_source="scored")
    conf._b161_upstream = {"sha256": C64, "published": {k: cfg.get(k) for k in pg._B161_CONFIG_KEYS}}
    f = pg._step1_generation_record(conf, {"sha256": D64, "step2": {
        "survivors_npz_sha256": cfg["published_artifact_sha256"], "pin_digest": E64}})
    run, = {c["run_id"] for c in f["contributors"]}
    assert s0 != s1 and [(c["trial_number"], c["study_name"], c["rows"]) for c in f["contributors"]] == (
        [(1, s1, 5)] if own_rows else []) + [(1, s0, 8)]
    d = cdir(f"g26_{own_rows}", [hit(f)])
    shutil.copy(root.tmp / "prng_analysis.db", d / "prng_analysis.db")
    with contextlib.closing(sqlite3.connect(d / "prng_analysis.db")) as c:
        assert c.execute("SELECT study_name FROM step1_trial_history WHERE run_id=? AND trial_number=1 "
                         "AND run_id_verified=1", (run,)).fetchall() == [(s1,)]
    caplog.clear()
    s = cycle(d)["steps"]["s140b"]
    assert s["contributors_skipped"] == [{"run_id": run, "trial_number": 1, "rows": 8, "reason": "study_name_mismatch"}]
    assert sum("cause=study_name_mismatch " in r.getMessage() for r in caplog.records) == 1
    if own_rows:
        assert [(r["trial_number"], r["study_name"], r["rows"], r["rows_total"], r["rows_skipped"])
                for r in table(d)] == [(1, s1, 5, 13, 8)]
    else:
        assert s["written"] is False and "no contributor tied" in s["reason"] and table(d) is None


# ===================================================================================== mutants ====
def test_g30_b213_save_fails_after_a_counted_grade(caplog, monkeypatch):
    """[B213] The grade is counted, then saving the diagnostics fails: one warning names the record, and no row."""
    mod = orc_module()
    d = cdir("g30", [hit(bound())])
    add_history(d, ALL3)

    def full(_diagnostics):
        raise OSError("diagnostics_history is a file")
    monkeypatch.setattr(mod, "save_diagnostics", full)
    cwd = os.getcwd()
    os.chdir(d)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            o = mod.Chapter13Orchestrator(use_llm=False, pool_source="sealed", sealed_write_back="on")
            o._detect_hit_regression = lambda _d: False
            res = o.run_cycle()
    finally:
        os.chdir(cwd)
    sg = o._last_sealed_grading
    assert sg["counted_due_new"] is True and res["outcome"] == "error"
    lines = [r.getMessage() for r in caplog.records if "[B213]" in r.getMessage()]
    assert lines == [f"[B213] sealed write-back not reached record_sha256={sg['due_record_sha256']}: the grade was "
                     "counted, then saving the diagnostics failed"]
    assert table(d) is None
    caplog.clear()
    d = cdir("g30_off", [hit(bound())])
    os.chdir(d)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mod.Chapter13Orchestrator(use_llm=False, pool_source="sealed").run_cycle()
    finally:
        os.chdir(cwd)
    assert not [r for r in caplog.records if "[B213]" in r.getMessage()]      # switched off: as before


@pytest.mark.parametrize("case,change", [
    ("no generation_id", lambda c: c.pop("generation_id")),
    ("null generation_artifact_sha256", lambda c: c.update(generation_artifact_sha256=None)),
    ("no study_name", lambda c: c.pop("study_name")),
    ("no trial_number", lambda c: c.pop("trial_number")),
    ("trial number 2**63", lambda c: c.update(trial_number=2 ** 63)),
    ("rows 2**63", lambda c: c.update(rows=2 ** 63))])
def test_g31_b214_contributor_fields_whole(case, change, caplog):
    """[B214] A contributor without a key Step 6 writes, with a null where Step 6 writes a value, or with an integer
    SQLite cannot hold: the record is malformed, no row and no table; before, one wrote all credits or logged a
    KeyError or an overflow. An explicit null trial number still skips that contributor alone (g16)."""
    cs = copy.deepcopy(bound()["contributors"])
    change(cs[0])
    d = cdir(f"g31_{case.replace(' ', '_').replace('*', '')}", [hit(bound(cs, rows_total=sum(
        c["rows"] for c in cs)))])
    add_history(d, ALL3)
    not_written(cycle(d), caplog, "malformed step1_generation", "a contributor is malformed")
    assert table(d) is None


def test_g32_b213_a_fresh_grade_file_adds_only_the_missing_credit():
    """[B213, Beta X-M1-REGIME-RERUN R1 Q4] Through the public cycle: two verified histories, two credits; the third
    history added, the same grade file adds none; a fresh grade file adds only the missing credit for the same record,
    the two first rows kept as they were; the same again adds none."""
    d = cdir("g32", [hit(bound())])
    add_history(d, ALL3[:2])
    assert cycle(d)["steps"]["s140b"]["rows_written"] == 2
    first = table(d)
    add_history(d, ALL3[2:])
    assert cycle(d)["steps"]["s140b"].get("rows_written", 0) == 0 and table(d) == first
    (d / "predictions" / "pool_grades.jsonl").unlink()           # a fresh grade file
    assert cycle(d)["steps"]["s140b"]["rows_written"] == 1
    rows = table(d)
    assert rows[:2] == first and len(rows) == 3 and len({r["record_sha256"] for r in rows}) == 1
    (d / "predictions" / "pool_grades.jsonl").unlink()
    assert cycle(d)["steps"]["s140b"].get("rows_written", 0) == 0 and table(d) == rows

def run_mutants(only=None):
    """Each mutant in a forked child of this process, one after the other. The imports and the Step 6
    fixture (built in its own process, before) are shared; every child loads the code under test anew."""
    import pickle
    WORK.mkdir(parents=True, exist_ok=True)
    pk = WORK / "fixture.pickle"
    subprocess.run([sys.executable, "-c", "import sys, pickle; sys.path.insert(0, sys.argv[1]); "
                    "import test_b161_sealed_write_back as T; pickle.dump(T.L.F6(), open(sys.argv[2], 'wb'))",
                    str(REPO / "tests"), str(pk)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   env=dict(os.environ, B161_SELFTEST_DIR=str(WORK)))
    L._F["F"] = pickle.loads(pk.read_bytes())
    import lightgbm, optuna, torch  # noqa: F401,E401  (imported once, for the children)

    def gate(gid, mid=None):
        log = WORK / f"m_{mid or 'plain'}_{gid}.log"
        sys.stdout.flush()
        pid = os.fork()
        if pid == 0:
            rc = 99
            try:
                fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                os.dup2(fd, 1), os.dup2(fd, 2)
                os.environ["B161_SELFTEST_DIR"] = str(WORK / f"m_{mid or 'plain'}")
                os.environ.pop("B161_MUTANT", None)
                if mid:
                    os.environ["B161_MUTANT"] = mid
                rc = int(pytest.main(["-q", "-x", "-s", "-p", "no:cacheprovider", "--tb=line", "--basetemp",
                                      str(WORK / "bt"), str(Path(__file__).resolve()), "-k", f"test_{gid}_"]))
            finally:
                sys.stdout.flush()
                os._exit(rc)
        rc = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        return rc, log.read_text(errors="replace")

    plain, bad = {}, 0
    for mid, (mod, gid, _o, _n, desc) in MUTANTS.items():
        if only and mid not in only:
            continue
        if gid not in plain:
            plain[gid] = gate(gid)[0]
        rc, out = gate(gid, mid) if plain[gid] == 0 else (None, "")
        verdict = ("GATE FAILS UNMUTATED" if plain[gid] else "SURVIVED" if rc == 0 else
                   "KILLED" if rc == 1 and f"MUTANT-APPLIED {mid}" in out and " failed" in out else f"NO VERDICT rc={rc}")
        bad += verdict != "KILLED"
        why = next((x for x in out.splitlines() if x.startswith(("E ", "/")) and "Error" in x), "")
        print(f"{mid} {mod} {gid} {verdict}  {desc} | {why[-170:]}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    if "--mutants" in sys.argv:
        i = sys.argv.index("--mutants")
        sys.exit(run_mutants(sys.argv[i + 1].split(",") if len(sys.argv) > i + 1 else None))
    sys.exit(pytest.main([__file__, "-q"]))
