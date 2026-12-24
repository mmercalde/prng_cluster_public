"""Attack s582a on B161 (package_b161.diff of s577a, on 9f3db39). Each test states what SHOULD hold.
strict xfail = a real fault found by this attack; everything else is expected green. CPU only; synthetic
fixtures and temporary databases only. Nothing here measures hit rate.

Run from the root of a tree with the package applied:
  B161_SELFTEST_DIR=<scratch> pytest -p no:cacheprovider --basetemp <scratch>/bt <this file>
"""
import contextlib
import copy
import io
import json
import logging
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(os.environ.get("B161_REPO", os.getcwd())).resolve()
for _p in (str(REPO), str(REPO / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import test_b161_sealed_write_back as T                    # noqa: E402
import test_step1_b123_published_trial_config as S         # noqa: E402

root = T.root
L, A64, B64, C64, D64, E64 = T.L, T.A64, T.B64, T.C64, T.D64, T.E64


def base_src(name):
    return subprocess.run(["git", "-C", str(REPO), "show", f"{T.BASE_SHA}:{name}.py"],
                          capture_output=True, check=True).stdout.decode("utf-8")


def s2(**kw):
    return {"step2_apply": "on", "config_sha256": D64, "pin_digest": E64, "survivors_npz_sha256": A64, **kw}


# ------------------------------------------------------------------------------------ READY point 1
def _legacy_cross_study(root, own_rows):
    """Study S0 checkpoints rows of its trial 1 under a pre-B160 checkpoint and is not published. Another
    study S1 (one trial) resumes that checkpoint; its own next trial is also number 1."""
    root.legacy_checkpoint = True
    S._checkpoint_only(root, [(S.B, 0), (S.A2, 8)])                  # S0 trials 0, 1
    s0 = root.studies[-1]
    S._checkpoint_only(root, [(S.B, 0)], run_id="other")             # S1 trial 0
    s1 = root.studies[-1]
    assert s0 != s1
    cfg = root.run([(S.C, own_rows, {"first_seed": 700})], resume=s1, resume_checkpoint="crashed")
    return s0, s1, cfg


def _bound_cycle(root, cfg, name):
    pg = T.load(T.PG, register=False)
    conf = pg.PredictionConfig(survivor_source="scored")
    conf._b161_upstream = {"sha256": C64, "published": {k: cfg.get(k) for k in pg._B161_CONFIG_KEYS}}
    f = pg._step1_generation_record(conf, {"sha256": D64, "step2": s2(
        survivors_npz_sha256=cfg["published_artifact_sha256"])})
    assert f["state"] == "bound", f
    d = T.cdir(name, [T.hit(f)])
    import shutil
    shutil.copy(root.tmp / "prng_analysis.db", d / "prng_analysis.db")
    out = T.cycle(d)["steps"]["s140b"]
    with contextlib.closing(sqlite3.connect(d / "prng_analysis.db")) as c:
        hist = c.execute("SELECT run_id, trial_number, study_name, window_size FROM step1_trial_history "
                         "WHERE run_id_verified=1 ORDER BY id").fetchall()
    return f, out, T.table(d) or [], hist


@pytest.mark.parametrize("own_rows", [
    pytest.param(0, marks=pytest.mark.xfail(strict=True, reason="s582a F1: the join ignores study_name; "
                                            "reproduces READY 'For the owner' 1")),
    5])     # 5: this run's own trial is listed first, so the other study's rows are skipped as a duplicate
def test_f1_no_credit_to_another_studys_trial(root, own_rows):
    s0, s1, cfg = _legacy_cross_study(root, own_rows)
    f, out, rows, hist = _bound_cycle(root, cfg, f"s582a_f1_{own_rows}")
    print("F1 contributors", [(c["run_id"][-6:], c["trial_number"], c["study_name"], c["rows"]) for c in f["contributors"]])
    print("F1 outcome", out)
    print("F1 table", [(r["run_id"][-6:], r["trial_number"], r["study_name"], r["rows"]) for r in rows])
    print("F1 history", [(h[0][-6:], *h[1:]) for h in hist], "s0", s0, "s1", s1)
    by = {(h[0], h[1]): h[2] for h in hist}
    # SHOULD: a written row's study is the study of the history row it is tied to
    assert all(by[(r["run_id"], r["trial_number"])] == r["study_name"] for r in rows)


# ------------------------------------------------------------------------------------------- P1, P11
@pytest.mark.parametrize("case", ["bound", "disagree", "no_step2", "intersection", "abstain", "config_error"])
def test_p1_p11_records_equal_base_but_for_the_field(case):
    """P1, P3, P4, P11 and item 6: exit code, records, config_id and the canonical file as on BASE."""
    kw = {}
    if case == "disagree":
        m = T.models("s582a_dis", step2=s2(survivors_npz_sha256=B64))
    elif case == "no_step2":
        m, kw = T.models("s582a_no2", step2=None), {"stamp": False}
    elif case == "abstain":
        m = T.models("s582a_gate", base="gate_blocked")
    else:
        m = T.models("s582a_bound")
    if case == "intersection":
        kw = {"scored": False}
    if case == "config_error":
        kw = {"upstream": {**T.GEN, "published_trials": [], "published_generation_error": "x"}}
    got, real = {}, T.load
    for who in ("new", "base"):
        if who == "base":
            T.load = lambda n, src=None, register=True: real(n, base_src(n), register)
        try:
            rc, recs, err, d = T.step6(f"s582a_p11_{case}_{who}", m, **kw)
        finally:
            T.load = real
        canon = d / "predictions" / "next_draw_prediction.json"
        got[who] = (rc, recs, json.loads(canon.read_text()) if canon.exists() else None, err)
    (rn, new, cn, en), (rb, base, cb, _eb) = got["new"], got["base"]
    assert rn == rb == (3 if case == "abstain" else 0), en[-400:]
    f = T.same_field(new)
    assert f["state"] == ("bound" if case in ("bound", "abstain") else "none")
    assert en.count("[B161] step1_generation none") >= (f["state"] == "none")
    vary = {"generated_at_utc", "record_sha256", "step1_generation"}
    assert len(new) == len(base) == 2
    for n, b in zip(new, base):
        assert "step1_generation" not in b and n["config_id"] == b["config_id"]
        assert {k for k in set(n) | set(b) if k not in vary and n.get(k) != b.get(k)} == set()
    # the pool in the canonical file
    pick = lambda c: None if c is None else {k: c.get(k) for k in ("predictions", "status", "raw_scores", "confidence_scores")}
    assert pick(cn) == pick(cb)


# ------------------------------------------------------------------------------------------------ P2
@pytest.mark.parametrize("case,cfg_sha,step2,words", [
    ("upper_sidecar", A64, s2(survivors_npz_sha256="A" * 64), "no survivors_npz_sha256"),
    ("upper_config", "A" * 64, s2(), "null or malformed"),
    ("upper_both", "A" * 64, s2(survivors_npz_sha256="A" * 64), "null or malformed"),
    ("short_both", "a" * 63, s2(survivors_npz_sha256="a" * 63), "null or malformed"),
    ("short_sidecar", A64, s2(survivors_npz_sha256="a" * 63), "no survivors_npz_sha256")])
def test_p2_digest_forms_never_bind(case, cfg_sha, step2, words):
    up = {**T.GEN, "published_artifact_sha256": cfg_sha, "published_trials": T.TRIALS}
    rc, recs, err, _ = T.step6(f"s582a_p2_{case}", T.models(f"s582a_{case}", step2=step2), upstream=up)
    assert rc == 0 and len(recs) == 2, err[-400:]
    T.is_none(T.same_field(recs), words)


def test_p2_digest_outside_data_context_step2_is_not_used():
    m = T.models("s582a_outside", step2={k: v for k, v in s2().items() if k != "survivors_npz_sha256"})
    p = m / "best_model.meta.json"
    sc = json.loads(p.read_text())
    sc["survivors_npz_sha256"] = A64
    sc["step2"] = s2()
    sc["data_context"]["survivors_npz_sha256"] = A64
    p.write_text(json.dumps(sc))
    rc, recs, err, _ = T.step6("s582a_p2_outside", m)
    assert rc == 0, err[-400:]
    T.is_none(T.same_field(recs), "no survivors_npz_sha256")


# ------------------------------------------------------------------------------------------- P5 (W6)
@pytest.mark.parametrize("run_id", ["GONE", "step1_java_lcg_0", "x", "", None, 7])
def test_p5_odd_run_id_raises_only_where_base_raised(root, run_id):
    """One generation whose sidecar run_id is absent or odd (renamed so that its digest fits)."""
    import hashlib
    rf = S.rf
    root.run([(S.A, 6)])
    gdir = root.current
    p = gdir / rf.SIDECAR_NAME
    sc = json.loads(p.read_text())
    if run_id == "GONE":
        del sc["run_id"]
    else:
        sc["run_id"] = run_id
    data = json.dumps(sc, indent=2, sort_keys=True).encode()
    p.chmod(0o644)
    p.write_bytes(data)
    new = gdir.parent / f"{gdir.name.split('--')[0]}--{hashlib.sha256(data).hexdigest()}"
    ptr = root.tmp / rf.ACCUMULATOR_DIRNAME / rf.CURRENT_POINTER_NAME
    link = os.readlink(ptr)
    gdir.rename(new)
    ptr.unlink()
    ptr.symlink_to(link.replace(gdir.name, new.name))

    def run(mod):
        try:
            return "ok", mod.describe_published_generation()
        except Exception as e:
            return "raised", f"{type(e).__name__}: {e}"
    was = run(T.load(T.WOB, base_src(T.WOB), register=False))
    now = run(sys.modules[T.WOB])
    print("P5", repr(run_id), was[0], now[0], was[1][:150] if was[0] == "raised" else "")
    assert was[0] == now[0]
    if was[0] == "raised":
        assert was[1] == now[1]
    else:
        assert now[1]["published_trials"][0]["run_id"] == run_id
        assert was[1] == {**now[1], "published_trials": [{k: v for k, v in t.items() if k != "run_id"}
                                                         for t in now[1]["published_trials"]]}


# ------------------------------------------------------------------------------------------- P6, P8
def test_p6_append_only_and_p8_same_result_on_a_later_version(tmp_path, caplog):
    T.add_history(tmp_path, T.ALL3)
    db, cs = T.database(tmp_path), T.bound()["contributors"]
    before = T.history_bytes(tmp_path)
    assert db.write_sealed_grade(T.grade_dict(), cs, 40)["rows_written"] == 3
    first = T.table(tmp_path)
    caplog.clear()
    out = db.write_sealed_grade(T.grade_dict(grading_version_id="v2", grading_dataset_sha256=D64), cs, 40)
    print("P8 same result, later version:", out["reason"])
    assert out["rows_written"] == 0 and "earlier grade" in out["reason"] and T.table(tmp_path) == first
    assert T.history_bytes(tmp_path) == before


# ------------------------------------------------------------------------------- a null membership_hit
@pytest.mark.xfail(strict=True, reason="s582a F2: int(bool(None)) stores a GRADED_HIT as membership_hit 0")
def test_f2_null_membership_hit_is_not_written_as_a_miss(tmp_path):
    T.add_history(tmp_path, T.ALL3)
    T.database(tmp_path).write_sealed_grade(T.grade_dict(membership_hit=None), T.bound()["contributors"], 40)
    assert not [r for r in T.table(tmp_path) or [] if r["state"] == "GRADED_HIT" and r["membership_hit"] == 0]


def test_missing_membership_hit_writes_nothing(tmp_path):
    T.add_history(tmp_path, T.ALL3)
    g = T.grade_dict()
    del g["membership_hit"]
    out = T.database(tmp_path).write_sealed_grade(g, T.bound()["contributors"], 40)
    assert out["rows_written"] == 0 and "KeyError" in out["reason"] and T.table(tmp_path) is None


# ------------------------------------------------------------------- the relative default database path
def test_relative_database_is_made_in_the_cwd():
    """States today's behaviour with the switch on from a folder that holds no database."""
    d = T.cdir("s582a_cwd", [T.hit(T.bound())])
    assert not (d / "prng_analysis.db").exists()
    out = T.cycle(d)["steps"]["s140b"]
    print("CWD", out["reason"], {c["reason"] for c in out["contributors_skipped"]}, (d / "prng_analysis.db").exists())
    assert (d / "prng_analysis.db").exists() and out["written"] is False
    assert {c["reason"] for c in out["contributors_skipped"]} == {"no_verified_trial_history_row"}


def test_writer_that_raises_never_ends_the_cycle(monkeypatch, caplog):
    d = T.cdir("s582a_raise", [T.hit(T.bound())])
    T.add_history(d, T.ALL3)
    off = T.cdir("s582a_raise_off", [T.hit(T.bound())])

    def boom(*a, **k):
        raise RuntimeError("injected")
    monkeypatch.setattr(sys.modules[T.DB].DistributedPRNGDatabase, "write_sealed_grade", boom)
    caplog.clear()
    on = T.cycle(d)
    T.not_written(on, caplog, "write-back failed", "injected")
    ref = T.cycle(off, "off")
    assert on["outcome"] == ref["outcome"] and on["steps"]["triggers"] == ref["steps"]["triggers"]


# ---------------------------------------------------------------- default off: every file as on BASE
def _files(d):
    import re
    out = {}
    for p in sorted(d.rglob("*")):
        if p.is_file():
            t = p.read_bytes().decode("utf-8", "replace").replace(str(d), "<D>")
            t = re.sub(r"20\d\d-\d\d-\d\d[T ]\d\d:\d\d:\d\d(\.\d+)?(Z|\+00:00)?", "<T>", t)
            t = re.sub(r'("duration_seconds": )[0-9.e-]+', r"\1<S>", t)
            out[re.sub(r"\d{8}_\d{6}", "<T>", str(p.relative_to(d)))] = t
    return out


def test_default_off_every_file_as_on_base(monkeypatch):
    base = T.base_orchestrator()
    diag_new = sys.modules[T.C13]
    diag_base = T.load(T.C13, base_src(T.C13), register=False)
    for name, rec in (("hit", T.hit(T.bound())), ("near", T.record([(L.y(L.EV199) + 1) % 1000], T.bound()))):
        got = []
        for who, mod, sw in (("a", base, None), ("b", T.orc_module(), None), ("c", T.orc_module(), "off")):
            monkeypatch.setitem(sys.modules, T.C13, diag_base if who == "a" else diag_new)
            for f in ("generate_diagnostics", "save_diagnostics", "load_json_safe"):
                monkeypatch.setattr(mod, f, getattr(diag_base if who == "a" else diag_new, f))
            d = T.cdir(f"s582a_off_{name}_{who}", [rec])
            T.cycle(d, sw, mod=mod)
            got.append(_files(d))
        print("OFF", name, sorted(got[0]))
        assert sorted(got[0]) == sorted(got[1]) == sorted(got[2])
        for k in got[0]:
            assert got[0][k] == got[1][k] == got[2][k], k


def test_switch_on_files_that_carry_the_new_keys():
    d = T.cdir("s582a_onfiles", [T.hit(T.bound())])
    T.add_history(d, T.ALL3)
    T.cycle(d)
    fs = _files(d)
    print("ON files", sorted(fs))
    print("ON files with due_record_*", sorted(k for k, v in fs.items() if "due_record_" in v))


@pytest.mark.parametrize("bad", ["ON", True, 1, "", None])
def test_switch_other_values_refused(bad, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        T.orc_module().Chapter13Orchestrator(use_llm=False, pool_source="sealed", sealed_write_back=bad)


# --------------------------------------------------------------------------- hand-made sealed fields
def test_bound_with_two_digests_that_differ_is_refused(caplog):
    d = T.cdir("s582a_two", [T.hit(T.bound(step2_bound_artifact_sha256=B64))])
    T.add_history(d, T.ALL3)
    T.not_written(T.cycle(d), caplog, "disagree")
    assert T.table(d) is None


def test_self_consistent_wrong_field_is_not_stopped():
    """States today's behaviour: digests that agree with each other but with no config Step 6 read."""
    d = T.cdir("s582a_wrong", [T.hit(T.bound(generation_id="gen-never", generation_artifact_sha256=E64,
                                             step2_bound_artifact_sha256=E64))])
    T.add_history(d, T.ALL3)
    out = T.cycle(d)["steps"]["s140b"]
    print("SELF-CONSISTENT WRONG", out)
    assert out["rows_written"] == 3


def test_literal_absent_marker(caplog):
    d = T.cdir("s582a_absent", [T.hit("absent")])
    out = T.cycle(d)["steps"]["s140b"]
    print("LITERAL absent:", out["reason"])
    assert out["written"] is False and T.table(d) is None


def test_negative_trial_number_in_the_config():
    """W1 binds a contributor with trial_number -1; the write-back then refuses the whole record."""
    rc, recs, err, _ = T.step6("s582a_neg", T.models("bound"), trials=[T.pub_trial(T.R1, -1, 3, ordinal=1), *T.TRIALS])
    f = T.same_field(recs)
    print("NEG state", f["state"], "| write-back:", T.orc_module()._b161_field_problem(f))


# ------------------------------------------------------------------------- the reason text; the seal
@pytest.mark.parametrize("err_text", ["x" * 5000, "two\nlines", "\ud800 lone", {"a": 1}, ""],
                         ids=["long", "lines", "surrogate", "object", "empty"])
def test_error_text_never_stops_the_seal(err_text):
    up = {**T.GEN, "published_trials": T.TRIALS, "published_generation_error": err_text}
    rc, recs, err, _ = T.step6("s582a_err", T.models("bound"), upstream=up)
    assert rc == 0 and len(recs) == 2, err[-400:]
    f = T.same_field(recs)
    print("REASON len", len(f["reason"]), "stderr lines", err.count("\n"))
    T.is_none(f, "published_generation_error")


# --------------------------------------------------------------------------- the sidecar's encoding
_CHILD = r"""
import sys, json, types, locale
from pathlib import Path
repo, base, sc, n = sys.argv[1:5]
sys.path.insert(0, repo)
out = []
for src, name in ((Path(repo, 'prediction_generator.py').read_bytes(), 'new'), (Path(base).read_bytes(), 'base')):
    m = types.ModuleType('pg_' + name); m.__file__ = repo + '/prediction_generator.py'
    exec(compile(src, m.__file__, 'exec'), m.__dict__)
    try:
        r = m._w2_input_identity([{'seed': 1, 'features': {}}], sc, 10)
    except ValueError as e:
        r = 'ValueError: ' + str(e)
    out.append(json.dumps(r, sort_keys=True))
print('ENCODING', locale.getpreferredencoding(False)); print('SAME' if out[0] == out[1] else 'DIFFER', out[0][:300]); print(out[1][:300])
"""


@pytest.mark.parametrize("name,raw", [
    ("nonascii", '{"note": "caf\u00e9", "data_context": {}}'.encode()),
    ("latin1", b'{"note": "caf\xe9", "data_context": {}}'),
    ("bom", b'\xef\xbb\xbf{"data_context": {}}'),
    ("crlf", b'{\r\n"data_context": {}\r\n}'),
    ("cr_in_string", b'{"note": "a\rb", "data_context": {}}')])
@pytest.mark.parametrize("env", [{"LC_ALL": "C.UTF-8"}, {"LC_ALL": "C"},
                                 {"LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}])
def test_sidecar_bytes_read_as_on_base(name, raw, env, tmp_path):
    (tmp_path / "m.json").write_bytes(raw)
    (tmp_path / "base.txt").write_text(base_src(T.PG), encoding="utf-8")
    e = {k: v for k, v in os.environ.items() if not k.startswith(("LC_", "LANG", "PYTHONUTF8"))}
    r = subprocess.run([sys.executable, "-c", _CHILD, str(REPO), str(tmp_path / "base.txt"), str(tmp_path / "m.json"), "1"],
                       env={**e, **env}, capture_output=True, text=True, errors="replace", cwd=tmp_path)
    print("ENC", name, env, r.stdout[:260].replace("\n", " | "))
    assert r.returncode == 0 and "SAME" in r.stdout, r.stdout + r.stderr[-800:]


# ----------------------------------------------------------------------------------------------- g7+
def test_second_sidecar_read_never_feeds_the_field():
    """w2_input.sidecar_sha256 is a second read of the file (as on BASE). Swap the file between the two."""
    m = T.models("s582a_mid")
    p = m / "best_model.meta.json"
    first = p.read_bytes()

    def hook(pg, d):
        real = pg._w2_training_input_binding

        def then_swap(*a, **k):
            out = real(*a, **k)
            sc = json.loads(first)
            sc["data_context"]["step2"]["survivors_npz_sha256"] = B64
            p.write_text(json.dumps(sc))
            return out
        pg._w2_training_input_binding = then_swap
    try:
        rc, recs, err, _ = T.step6("s582a_mid", m, hook=hook)
        second = p.read_bytes()
    finally:
        p.write_bytes(first)
    assert rc == 0, err[-400:]
    f = T.same_field(recs)
    print("w2_input.sidecar_sha256 is", "second" if recs[0]["w2_input"]["sidecar_sha256"] == L.sha256_bytes(second) else "first",
          "read; field holds first:", f["model_sidecar_sha256"] == L.sha256_bytes(first))
    assert f["model_sidecar_sha256"] == L.sha256_bytes(first) and f["state"] == "bound"
    assert recs[0]["w2_input"]["sidecar_sha256"] == L.sha256_bytes(second)


# --------------------------------------------------------------- a write that is locked out for a while
def test_locked_database_ends_in_a_skip(caplog):
    import time
    d = T.cdir("s582a_lock", [T.hit(T.bound())])
    T.add_history(d, T.ALL3)
    with contextlib.closing(sqlite3.connect(d / "prng_analysis.db")) as c:
        c.execute("BEGIN IMMEDIATE")
        t = time.monotonic()
        res = T.cycle(d)
        print("LOCK waited %.1fs" % (time.monotonic() - t), res["steps"]["s140b"]["reason"])
        c.rollback()
    T.not_written(res, caplog, "locked")
    # L9: the grade is final now; the next cycle does not write it back
    assert T.cycle(d)["steps"]["s140b"]["written"] is False and T.table(d) is None


# ------------------------------------------------------------------------------ P7, back-fill; B179
def test_p7_backfilled_counted_grade_is_not_written():
    other = T.record(L.excl(L.y(L.dkey(199, "midday"))), T.bound(), target=L.dkey(199, "midday"), generated_at=L.GEN_OK_V0)
    rec = T.hit(T.bound())
    d = T.cdir("s582a_backfill", [other, rec])
    T.add_history(d, T.ALL3)
    T.cycle(d)
    st = {g["record_sha256"]: g["state"] for g in T.grades_of(d) if g.get("record_sha256")}
    print("BACKFILL", st[other["record_sha256"]], "| due", st[rec["record_sha256"]])
    assert st[other["record_sha256"]].startswith("GRADED_")
    assert {r["record_sha256"] for r in T.table(d)} == {rec["record_sha256"]}


# ------------------------------------------------------- the line match alone (g25, mutant W2 form)
def test_carried_record_is_the_graded_one_by_line_and_digest():
    """The graded record moves to another line after the grading: line and digest no longer agree."""
    rec = T.hit(T.bound())
    d = T.cdir("s582a_moved", [rec])
    T.add_history(d, T.ALL3)
    PC = L.PC()
    real = PC.grade_sealed_ledger
    p = d / "predictions" / "sealed_pools.jsonl"

    def then_move(*a, **k):
        out = real(*a, **k)
        p.write_text(json.dumps(T.hit(T.bound(), generated_at="2000-07-20T11:00:00.000000Z")) + "\n" + p.read_text())
        return out
    PC.grade_sealed_ledger = then_move
    try:
        res = T.cycle(d)
    finally:
        PC.grade_sealed_ledger = real
    assert "could not be read" in res["steps"]["s140b"]["reason"] and T.table(d) is None


# ------------------------------------------------- P5: rows_skipped of rows written at another time
def test_same_version_second_call_with_a_newly_tied_contributor(tmp_path):
    """Direct call only (a cycle never calls twice): the late row is added, the first rows keep theirs."""
    T.add_history(tmp_path, T.ALL3[:2])
    db, cs = T.database(tmp_path), T.bound()["contributors"]
    db.write_sealed_grade(T.grade_dict(), cs, 40)
    T.add_history(tmp_path, T.ALL3[2:])
    out = db.write_sealed_grade(T.grade_dict(), cs, 40)
    print("LATE TIE", out, [(r["trial_number"], r["rows_skipped"]) for r in T.table(tmp_path)])
    assert out["rows_written"] == 1
