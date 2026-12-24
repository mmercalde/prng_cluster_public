"""Attack s589a on B161 fix round 1 (package_b161_r1.diff of s588a, on 9f3db39). CPU only; synthetic
fixtures and temporary databases only. Nothing here measures hit rate.
A test named states_* pins what the code does today; it does not say that it is right.

Run from the root of a tree with the package applied:
  B161_SELFTEST_DIR=<scratch> pytest -p no:cacheprovider --basetemp <scratch>/bt <this file>
"""
import contextlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

REPO = Path(os.environ.get("B161_REPO", os.getcwd())).resolve()
for _p in (str(REPO), str(REPO / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import test_b161_sealed_write_back as T                    # noqa: E402
import test_step1_b123_published_trial_config as S         # noqa: E402

root = T.root
L, C64, D64, E64, R3 = T.L, T.C64, T.D64, T.E64, T.R3
CODE = ("chapter_13_diagnostics.py", "chapter_13_orchestrator.py", "database_system.py")


def write(db, *entries, **over):
    cs = [dict(T.bound()["contributors"][0], study_name=n, rows=r) for n, r in entries]
    out = db.write_sealed_grade(T.grade_dict(**over), cs, sum(c["rows"] for c in cs))
    return out, [s["reason"] for s in out["contributors_skipped"]]


def history(d, study, trial=4):
    d.mkdir(exist_ok=True)
    db = T.database(d)
    db.write_step1_trial(R3, study, trial, "java_lcg", 0, 9, {"window_size": 8}, 3.0, 1, 1, 3)
    return db


# =============================================================================================== F1
NFC, NFD = unicodedata.normalize("NFC", "\u00e9tude"), unicodedata.normalize("NFD", "\u00e9tude")


@pytest.mark.parametrize("hist,entry,ok", [
    ("Study", "study", 0), ("study", "study ", 0), ("study ", "study", 0), ("study", " study", 0),
    ("study", "study\n", 0), ("study", "study\0x", 0), ("study\0x", "study", 0), (NFC, NFD, 0), (NFD, NFC, 0),
    ("study", "stud%", 0), ("study", "stud_", 0), ("study", "' OR 1=1 --", 0), ("study", "", 0), ("study", None, 0),
    ("", "", 0), ("", None, 0), ("", "study", 0), (NFC, NFC, 1), ("study ", "study ", 1), ("unknown", "unknown", 1)])
def test_f1_names(hist, entry, ok, tmp_path):
    out, why = write(history(tmp_path, hist), (entry, 7))
    print("F1 NAME", ascii(hist), ascii(entry), out["rows_written"], why)
    assert (out["rows_written"], why) == ((1, []) if ok else (0, ["study_name_mismatch"]))
    assert (T.table(tmp_path) is None) is (not ok)


@pytest.mark.parametrize("order", ["own_first", "other_first"])
def test_f1_entry_order(order, tmp_path):
    es = [("mine", 5), ("other", 8)]
    out, why = write(history(tmp_path, "mine"), *(es if order == "own_first" else es[::-1]))
    row, = T.table(tmp_path)
    assert (row["study_name"], row["rows"], row["rows_total"], row["rows_skipped"], why) == (
        "mine", 5, 13, 8, ["study_name_mismatch"])


def test_f1_states_same_name_listed_twice(tmp_path):
    """Two entries with one run, trial and name cannot be told apart: the first listed is written."""
    for i, es in enumerate(([("s", 5), ("s", 8)], [("s", 8), ("s", 5)])):
        d = tmp_path / str(i)
        out, why = write(history(d, "s"), *es)
        assert out["rows_written"] == 1 and why == ["same_run_and_trial_listed_twice"]
        assert [r["rows"] for r in T.table(d)] == [es[0][1]]


def test_f1_unverified_row_and_surrogate(tmp_path, caplog):
    db = history(tmp_path, "s")
    with contextlib.closing(sqlite3.connect(db.db_path)) as c:
        c.execute("UPDATE step1_trial_history SET run_id_verified=0")
        c.commit()
    assert write(db, ("s", 7))[1] == ["no_verified_trial_history_row"]
    with contextlib.closing(sqlite3.connect(db.db_path)) as c:
        c.execute("UPDATE step1_trial_history SET run_id_verified=1")
        c.commit()
    out, _ = write(db, ("\ud800", 3), ("s", 7))      # a name SQLite cannot take: refused whole, never raises
    print("SURROGATE", ascii(out["reason"]))
    assert out["rows_written"] == 0 and "UnicodeEncodeError" in out["reason"] and T.table(tmp_path) is None


def field_of(root, cfg):
    pg = T.load(T.PG, register=False)
    conf = pg.PredictionConfig(survivor_source="scored")
    conf._b161_upstream = {"sha256": C64, "published": {k: cfg.get(k) for k in pg._B161_CONFIG_KEYS}}
    return pg._step1_generation_record(conf, {"sha256": D64, "step2": {
        "survivors_npz_sha256": cfg["published_artifact_sha256"], "pin_digest": E64}})


def graded(root, f, name):
    d = T.cdir(name, [T.hit(f)])
    shutil.copy(root.tmp / "prng_analysis.db", d / "prng_analysis.db")
    out = T.cycle(d)["steps"]["s140b"]
    with contextlib.closing(sqlite3.connect(d / "prng_analysis.db")) as c:
        hist = c.execute("SELECT run_id, trial_number, study_name, window_size FROM step1_trial_history "
                         "WHERE run_id_verified=1 ORDER BY id").fetchall()
    print(name, "CONTRIBUTORS", [(c["run_id"][-6:], c["trial_number"], c["study_name"], c["rows"]) for c in f["contributors"]])
    print(name, "HISTORY", [(h[0][-6:], *h[1:]) for h in hist])
    print(name, "OUT", out["rows_written"], [(s["trial_number"], s["rows"], s["reason"]) for s in out["contributors_skipped"]])
    return out, T.table(d) or [], hist


@pytest.mark.parametrize("own,rev", [(0, False), (5, False), (5, True)])
def test_f1_old_checkpoint_other_study(root, own, rev):
    root.legacy_checkpoint = True
    S._checkpoint_only(root, [(S.B, 0), (S.A2, 8)])
    s0 = root.studies[-1]
    S._checkpoint_only(root, [(S.B, 0)], run_id="other")
    s1 = root.studies[-1]
    f = field_of(root, root.run([(S.C, own, {"first_seed": 700})], resume=s1, resume_checkpoint="crashed"))
    if rev:
        f = {**f, "contributors": f["contributors"][::-1]}
    out, rows, _ = graded(root, f, f"s589a_old_{own}_{rev}")
    assert s0 != s1 and [(r["study_name"], r["rows"]) for r in rows] == ([(s1, 5)] if own else [])
    assert [(s["rows"], s["reason"]) for s in out["contributors_skipped"]] == [(8, "study_name_mismatch")]


def test_f1_new_checkpoint_other_study_is_refused_by_step1(root):
    root.legacy_checkpoint = False
    S._checkpoint_only(root, [(S.B, 0), (S.A2, 8)])
    S._checkpoint_only(root, [(S.B, 0)], run_id="other")
    S._assert_cross_study_refusal(root, [(S.C, 0)], resume=root.studies[-1], resume_checkpoint="crashed")


@pytest.mark.parametrize("legacy", [True, False])
def test_f1_states_same_study_resumed_twice(root, legacy):
    """One study, crashed twice and resumed twice: every written row is its own trial's."""
    root.legacy_checkpoint = legacy
    S._checkpoint_only(root, [(S.B, 0), (S.A2, 8)])
    s0 = root.studies[-1]
    S._checkpoint_only(root, [(S.A, 3, {"first_seed": 500})], resume=s0, resume_checkpoint="crashed")
    cfg = root.run([(S.C, 5, {"first_seed": 700})], resume=s0, resume_checkpoint="crashed")
    f = field_of(root, cfg)
    assert f["state"] == "bound", f
    out, rows, hist = graded(root, f, f"s589a_twice_{'old' if legacy else 'new'}")
    by = {h[:2]: h[2:] for h in hist}
    want = {t["trial_number"]: t["window_size"] for t in cfg["published_trials"]}
    assert rows and all(by[(r["run_id"], r["trial_number"])] == (r["study_name"], want[r["trial_number"]]) for r in rows)
    assert "study_name_mismatch" not in [s["reason"] for s in out["contributors_skipped"]]


def test_f1_states_study_deleted_and_made_again_with_the_same_name(root):
    """The old checkpoint's study file is deleted and another study gets its name. What is credited?"""
    import optuna
    root.legacy_checkpoint = True
    S._checkpoint_only(root, [(S.B, 0), (S.A2, 8)])
    s0 = root.studies[-1]
    S._checkpoint_only(root, [(S.B, 0)], run_id="other")
    s1 = root.studies[-1]
    p = root.tmp / "optuna_studies"
    for x in p.glob(f"{s0}.db*"):
        x.unlink()
    optuna.copy_study(from_study_name=s1, from_storage=f"sqlite:///{p}/{s1}.db", to_study_name=s0,
                      to_storage=f"sqlite:///{p}/{s0}.db")
    cfg = root.run([(S.C, 0, {"first_seed": 700})], resume=s0, resume_checkpoint="crashed")
    f = field_of(root, cfg)
    out, rows, hist = graded(root, f, "s589a_samename")
    by, want = {h[:2]: h[3] for h in hist}, {t["trial_number"]: t["window_size"] for t in cfg["published_trials"]}
    assert all(by[(r["run_id"], r["trial_number"])] == want[r["trial_number"]] for r in rows), (rows, hist)


# =============================================================================================== F2
@pytest.mark.parametrize("value,stored", [
    (None, None), ("GONE", None), (0, 0), (1, 1), (0.0, 0), (1.0, 1), (0.5, 1), (float("nan"), 1), ("", 0), ("1", 1),
    ("0", 1), ("false", 1), (2, 1), (-1, 1)])
def test_f2_states_values(value, stored, tmp_path):
    db = history(tmp_path, "s")
    g = T.grade_dict(membership_hit=value)
    if value == "GONE":
        del g["membership_hit"]
    out = db.write_sealed_grade(g, [dict(T.bound()["contributors"][0], study_name="s")], 7)
    got = T.table(tmp_path)
    print("F2", repr(value), None if got is None else got[0]["membership_hit"], out["reason"])
    assert (None if got is None else got[0]["membership_hit"]) == stored
    if stored is None:
        assert out["rows_written"] == 0 and out["reason"] == (
            "write_sealed_grade failed: KeyError: 'membership_hit'" if value == "GONE" else "membership_hit is null")


def test_f2_null_through_the_cycle_then_the_real_grade(caplog):
    """A null in the cycle's own block writes nothing, and does not block a later true grade."""
    on = T.cdir("s589a_null_on", [T.hit(T.bound())])
    T.add_history(on, T.ALL3)
    sg = T.cycle(on)["sealed"]
    with contextlib.closing(sqlite3.connect(on / "prng_analysis.db")) as c:
        c.execute("DROP TABLE step1_sealed_grade")
        c.commit()
    cwd = os.getcwd()
    os.chdir(on)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            o = T.orc_module().Chapter13Orchestrator(use_llm=False, pool_source="sealed", sealed_write_back="on")
        out = o._b161_write_back({**sg, "due_grade": {**sg["due_grade"], "membership_hit": None}})
        assert out == {"written": False, "reason": "membership_hit is null", "rows_written": 0, "contributors_skipped": []}
        assert T.table(on) is None
        assert o._b161_write_back(sg)["rows_written"] == 3
    finally:
        os.chdir(cwd)
    assert {r["membership_hit"] for r in T.table(on)} == {1}


# =============================================================================================== F3
WHY = "no prng_analysis.db in the working folder"
CHILD = """import contextlib, io, json, os, sys
sys.dont_write_bytecode = True
tree, sg = sys.argv[1], json.load(open(sys.argv[2]))
sys.path.insert(0, tree)
import chapter_13_orchestrator as m
assert os.path.dirname(os.path.abspath(m.__file__)) == tree
with contextlib.redirect_stdout(io.StringIO()):
    o = m.Chapter13Orchestrator(use_llm=False, pool_source="sealed", sealed_write_back="on")
opened = []
sys.addaudithook(lambda e, a: opened.append([e, os.fsdecode(a[0])]) if e == "sqlite3.connect" or (
    e == "open" and isinstance(a[1], str) and set(a[1]) & set("wax+")) else None)
out = o._b161_write_back(sg)
print(json.dumps({"out": out, "opened": opened}))
"""


@pytest.fixture(scope="module")
def sg(tmp_path_factory):
    d = T.cdir("s589a_sg", [T.hit(T.bound())])
    T.add_history(d, T.ALL3)
    p = tmp_path_factory.mktemp("sg") / "sg.json"
    p.write_text(json.dumps(T.cycle(d)["sealed"]))
    return p


@pytest.fixture(scope="module")
def trees(tmp_path_factory):
    """(NEW tree, BASE tree): clones of the repository, NEW with this tree's three Chapter 13 files."""
    out = []
    for who in ("new", "base"):
        t = tmp_path_factory.mktemp("trees") / who
        subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", str(REPO), str(t)], check=True)
        subprocess.run(["git", "-C", str(t), "checkout", "-q", "--detach", T.BASE_SHA], check=True)
        out.append(t.resolve())
    for n in CODE:
        shutil.copy(REPO / n, out[0] / n)
    return out


def names(d):
    return sorted(str(p.relative_to(d)) for p in d.rglob("*") if ".git/" not in str(p.relative_to(d)) + "/")


def child(tree, sg, cwd):
    r = subprocess.run([sys.executable, "-B", "-c", CHILD, str(tree), str(sg)], cwd=cwd, capture_output=True, text=True,
                       env={**os.environ, "PWD": str(cwd)})
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout.splitlines()[-1])


@pytest.mark.parametrize("where", ["repo_root", "temp", "read_only", "symlinked", "dangling_db_link", "deleted_cwd"])
def test_f3_missing_database(where, trees, sg, tmp_path):
    new, real = trees[0], tmp_path / "work"
    real.mkdir()
    cwd = {"repo_root": new, "symlinked": tmp_path / "link"}.get(where, real)
    if where == "symlinked":
        cwd.symlink_to(real)
    if where == "dangling_db_link":
        (real / "prng_analysis.db").symlink_to(tmp_path / "nowhere.db")
    if where == "read_only":
        real.chmod(0o555)
    if where == "deleted_cwd":
        code = CHILD.replace("out = o._b161", f"os.rmdir({str(real)!r}); out = o._b161")
        r = subprocess.run([sys.executable, "-B", "-c", code, str(new), str(sg)], cwd=real, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-800:]
        got = json.loads(r.stdout.splitlines()[-1])
        assert got["out"]["reason"] == WHY and got["opened"] == [] and not real.exists()
        return
    before = (names(new), names(tmp_path))
    got = child(new, sg, cwd)
    assert got["out"]["reason"] == WHY and got["opened"] == [], got
    assert (names(new), names(tmp_path)) == before


@pytest.mark.parametrize("where", ["repo_root", "temp", "symlinked", "db_is_a_link", "no_history_table", "zero_bytes",
                                   "read_only", "db_is_a_folder", "not_a_database"])
def test_f3_states_database_present(where, trees, sg, tmp_path):
    new, real = trees[0], tmp_path / "work"
    real.mkdir()
    home = new if where == "repo_root" else real
    cwd, p = home, home / "prng_analysis.db"
    want = 3
    if where == "zero_bytes":
        p.touch()
        want = 0
    elif where == "db_is_a_folder":
        p.mkdir()
        want = 0
    elif where == "not_a_database":
        p.write_bytes(b"not a database" * 99)
        want = 0
    else:
        T.add_history(home, T.ALL3)
        if where == "no_history_table":
            with contextlib.closing(sqlite3.connect(p)) as c:
                c.execute("DROP TABLE step1_trial_history")
                c.commit()
            want = 0
    if where == "symlinked":
        cwd = tmp_path / "link"
        cwd.symlink_to(real)
    if where == "db_is_a_link":
        (tmp_path / "far").mkdir()
        p.rename(tmp_path / "far" / "prng_analysis.db")
        p.symlink_to(tmp_path / "far" / "prng_analysis.db")
    if where == "read_only":
        p.chmod(0o444)
        real.chmod(0o555)
        want = 0
    before = (names(new), names(tmp_path))
    try:
        got = child(new, sg, cwd)
    finally:
        real.chmod(0o755)
        p.is_file() and p.chmod(0o644)
        after = (names(new), names(tmp_path))
        if where == "repo_root":
            [x.unlink() for x in new.glob("prng_analysis.db*")]
    print("F3", where, got["out"]["rows_written"], got["out"]["reason"],
          sorted({s["reason"] for s in got["out"]["contributors_skipped"]}))
    assert got["out"]["rows_written"] == want
    side = lambda ns: [n for n in ns if not n.endswith(("-wal", "-shm", "-journal"))]
    assert tuple(map(side, after)) == tuple(map(side, before))       # nothing new but SQLite's side files
    assert {a for _e, a in got["opened"]} <= {"prng_analysis.db"}


def test_f3_full_command_line(trees, tmp_path):
    """The real command, switch on, in a folder with no database: exit 0, no database, one reason."""
    d = T.cdir("s589a_cli_on", [T.hit(T.bound())])
    rc, out, err, files = cli(trees[0], d, "--pool-source", "sealed", "--sealed-write-back", "on")
    assert rc == 0, err[-500:]
    assert not [n for n in files if "prng_analysis" in n] and WHY in out + err


def test_new_reason_through_every_reader(trees):
    """--result-json and its two readers, the cycle history, --status and WATCHER's digest take the new word."""
    from agents import watcher_loop as W
    d = T.cdir("s589a_readers", [T.hit(T.bound([dict(c, study_name="other") for c in T.bound()["contributors"]]))])
    T.add_history(d, T.ALL3)
    rc, _o, err, _f = cli(trees[0], d, "--pool-source", "sealed", "--sealed-write-back", "on")
    assert rc == 0, err[-500:]
    res = T.orc_module().read_once_result(str(d / "result.json"))
    s = res["result"]["steps"]["s140b"]
    assert [c["reason"] for c in s["contributors_skipped"]] == ["study_name_mismatch"] * 3 and s["written"] is False
    assert W.c13_payload_sha256(res) == res["payload_sha256"]
    last = json.loads((d / "chapter13_cycle_history.jsonl").read_text().splitlines()[-1])
    assert last["steps"]["s140b"] == s and T.table(d) is None
    r = subprocess.run([sys.executable, "-B", str(trees[0] / "chapter_13_orchestrator.py"), "--status", "--no-llm", "--json"],
                       cwd=d, capture_output=True, text=True)
    assert r.returncode == 0 and '"total_cycles_logged": 1' in r.stdout, r.stderr[-500:]


# ===================================================================================== switched off
def cli(tree, d, *extra):
    r = subprocess.run([sys.executable, "-B", str(tree / "chapter_13_orchestrator.py"), "--once", "--no-llm", "--json",
                        "--result-json", str(d / "result.json"), *extra], cwd=d, capture_output=True, text=True)

    def clean(t):
        t = t.replace(str(tree), "<TREE>").replace(str(d), "<D>")
        t = re.sub(r"20\d\d-\d\d-\d\d[T ]\d\d:\d\d:\d\d([.,]\d+)?(Z|\+00:00)?", "<T>", t)
        t = re.sub(r"\d{8}_\d{6}", "<T>", t)
        # code line numbers in a traceback move with any edit; payload_sha256 covers the times and pid
        t = re.sub(r'(\.py", line )\d+', r"\1<N>", t)
        t = re.sub(r'("payload_sha256": ")[0-9a-f]{64}', r"\1<S>", t)
        return re.sub(r'("(?:duration_seconds|pid)": )[0-9.e-]+', r"\1<N>", t)
    files = {clean(str(p.relative_to(d))): p.read_bytes() if p.name.startswith("prng_analysis") else
             clean(p.read_bytes().decode("utf-8", "replace")) for p in sorted(d.rglob("*")) if p.is_file()}
    return r.returncode, clean(r.stdout), clean(r.stderr), files


@pytest.mark.parametrize("case", ["sealed_miss_with_database", "legacy_source", "sealed_bad_ledger_line"])
def test_off_command_line_equals_base(case, trees):
    """Exit code, stdout, stderr and every file of the real command, NEW against BASE."""
    y, got = L.y(L.EV199), []
    for who, tree in (("base", trees[1]), ("new", trees[0])):
        if case == "sealed_bad_ledger_line":
            d = T.cdir(f"s589a_{case}_{who}", [T.hit(T.bound())], lines=["{broken\n"])
        else:
            d = T.cdir(f"s589a_{case}_{who}", [T.record(L.excl(y), T.bound())])
        if case == "sealed_miss_with_database":
            db = got[0][4] if got else None
            if db is None:
                T.add_history(d, T.ALL3)
                with contextlib.closing(sqlite3.connect(d / "prng_analysis.db")) as c:
                    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                db = (d / "prng_analysis.db").read_bytes()
            else:
                (d / "prng_analysis.db").write_bytes(db)
        else:
            db = None
        got.append((*cli(tree, d, *(() if case == "legacy_source" else ("--pool-source", "sealed"))), db))
    (rb, ob, eb, fb, db), (rn, on, en, fn, _) = got
    print("OFF", case, "exit", rb, rn, "files", len(fb), "\n" + eb[-700:])
    assert rb == rn and ob == on and eb == en
    assert sorted(fb) == sorted(fn) and [k for k in fb if fb[k] != fn[k]] == []
    if db:
        assert fn["prng_analysis.db"] == db
