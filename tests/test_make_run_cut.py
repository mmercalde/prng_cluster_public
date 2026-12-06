#!/usr/bin/env python3
"""tests/test_make_run_cut.py - gates and mutants for scripts/make_run_cut.py.

Every gate builds its own synthetic dataset (made-up rows, no real draw) in a fresh temporary
folder under $TMPDIR and removes it at the end. No gate reads the main tree's dataset.

G01 checks byte identity against the one-off P07a script (s106p's make_cut.py), whose exact
text is embedded below and pinned by its sha256 (7ba5afb8...). The real-data proof (the cut's
sha256 6a4d1a9c... from the main tree's version file) is a recorded command, not a gate:
docs/drafts/item7_v1/READY_CUT_SCRIPT_20261205.md section 3.

Run:  PYTHONDONTWRITEBYTECODE=1 python3 -u tests/test_make_run_cut.py
      (or: python3 -m pytest -q tests/test_make_run_cut.py --basetemp=<folder>)
Prints one line per gate and per mutant and `COMPLETION SENTINEL: PASS` only if every gate
passed on the real script and every mutant was caught by at least one gate.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE_REPO = HERE.parent
SRC = LIVE_REPO / "scripts" / "make_run_cut.py"

ONE_OFF_SHA256 = "7ba5afb8fa6f81ef3cec79597dea2cd014ffa0c043cb00238c47b3d7c019ea41"
ONE_OFF_TEXT = '''# Draft of the proposed P07a cut (run here only as a dry check in s106p/tmp). Prints no draw value.
import json, hashlib, os, sys, datetime
SRC_DIR, OUT_DIR, START = sys.argv[1], sys.argv[2], int(sys.argv[3])
ptr = json.load(open(os.path.join(SRC_DIR, "daily3_current.json")))
raw = open(os.path.join(SRC_DIR, ptr["filename"]), "rb").read()
assert hashlib.sha256(raw).hexdigest() == ptr["sha256"], "source digest"
rows = json.loads(raw); assert len(rows) == ptr["record_count"]
assert (rows[START-1]["date"], rows[START-1]["session"]) == ("2021-03-16", "midday"), "row before cut"
assert (rows[START]["date"], rows[START]["session"]) == ("2021-03-17", "evening"), "first row of cut"
cut = rows[START:]
b = json.dumps(cut).encode(); sha = hashlib.sha256(b).hexdigest()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
ver = f"daily3-{stamp}Z-{sha[:12]}"
for name, data in ((ver + ".json", b), ("daily3.json", b)):
    p = os.path.join(OUT_DIR, name); assert not os.path.exists(p), p
    with open(p, "wb") as f: f.write(data); f.flush(); os.fsync(f.fileno())
man = {"manifest_schema_version": 1, "version_id": ver, "filename": ver + ".json", "sha256": sha,
       "size_bytes": len(b), "record_count": len(cut),
       "first_draw": {"date": cut[0]["date"], "session": cut[0]["session"]},
       "last_draw": {"date": cut[-1]["date"], "session": cut[-1]["session"]},
       "published_utc": stamp, "dataset_lineage_id": f"{ptr['dataset_lineage_id']}-cut{START}-run06r1",
       "predecessor_sha256": None,
       "notes": {"derivative": f"rows [{START}, {len(rows)}) of {ptr['filename']} (sha256 {ptr['sha256']}); "
                 "run-local, not a publication; owner ruling runs123 2026-12-05 item 2"}}
with open(os.path.join(OUT_DIR, "daily3_current.json"), "w") as f: json.dump(man, f, indent=2)
print("cut", ver, "rows", len(cut), "bytes", len(b), "sha256", sha)
'''

# Synthetic dataset: START rows before the boundary, then the boundary pair, then more rows.
START = 7
N_ROWS = 15
BEFORE = ("2021-03-16", "midday")
FIRST = ("2021-03-17", "evening")
STAMP = "20261205T120000123456"
SRC_VER = "daily3-20260801T000000000000Z-000000000000.json"   # name only; the reader never checks it
LINEAGE = "daily3-synthetic-L001"

TMP_ROOT: Path = None


def tmpdir(tag: str) -> Path:
    global TMP_ROOT
    if TMP_ROOT is None:
        TMP_ROOT = Path(tempfile.mkdtemp(prefix="test_make_run_cut_"))
    return Path(tempfile.mkdtemp(prefix=tag + "_", dir=TMP_ROOT))


def synth_rows():
    rows = []
    for i in range(N_ROWS):
        if i == START - 1:
            d, s = BEFORE
        elif i == START:
            d, s = FIRST
        else:
            d, s = f"2020-01-{i + 1:02d}", ("midday" if i % 2 == 0 else "evening")
        rows.append({"date": d, "session": s, "draw": [i % 10, (i * 3) % 10, (i * 7) % 10],
                     "note": "synthé"})          # a non-ASCII byte to pin ensure_ascii behaviour
    return rows


def make_source(rows=None, *, ptr_edit=None, raw_edit=None) -> tuple:
    """Write a source dir (pointer + version file). Return (dir, source sha256)."""
    d = tmpdir("src")
    rows = synth_rows() if rows is None else rows
    raw = json.dumps(rows).encode()
    sha = hashlib.sha256(raw).hexdigest()
    ptr = {"manifest_schema_version": 1, "version_id": SRC_VER[:-5], "filename": SRC_VER, "sha256": sha,
           "size_bytes": len(raw), "record_count": len(rows), "dataset_lineage_id": LINEAGE,
           "predecessor_sha256": None}
    if ptr_edit:
        ptr_edit(ptr)
    if raw_edit:
        raw = raw_edit(raw)
    (d / SRC_VER).write_bytes(raw)
    (d / "daily3_current.json").write_text(json.dumps(ptr, indent=2))
    return d, sha


def listing(d: Path) -> dict:
    return {p.name: (("link", os.readlink(p)) if p.is_symlink() else p.read_bytes()) for p in sorted(d.iterdir())}


def load_module(src_text: str, name: str):
    path = tmpdir("mod") / f"{name}.py"
    path.write_text(src_text)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def kwargs(src_sha, **over):
    kw = dict(expect_source_sha256=src_sha, expect_count=N_ROWS, before=BEFORE, first=FIRST, stamp=STAMP)
    kw.update(over)
    return kw


def expect_refusal(M, src, out, start, kw, needle):
    """Call make_cut; require CutRefused containing needle and an unchanged target."""
    before = listing(out) if out.is_dir() else None
    try:
        M.make_cut(str(src), str(out), start, **kw)
    except M.CutRefused as e:
        after = listing(out) if out.is_dir() else None
        if after != before:
            return False, f"refused ({e}) but the target changed"
        if needle not in str(e):
            return False, f"refused for another reason: {e}"
        return True, f"refused: {e}"
    return False, "did not refuse"


# --------------------------------------------------------------------------- gates

def g01_byte_identity_with_one_off(M):
    if hashlib.sha256(ONE_OFF_TEXT.encode()).hexdigest() != ONE_OFF_SHA256:
        return False, "embedded one-off text is not the pinned sha256"
    src, sha = make_source()
    ref_dir, new_dir = tmpdir("ref"), tmpdir("new")
    script = tmpdir("oneoff") / "make_cut_run1_20261205.py"
    script.write_bytes(ONE_OFF_TEXT.encode())
    p = subprocess.run([sys.executable, "-I", str(script), str(src), str(ref_dir), str(START)],
                       capture_output=True, text=True)
    if p.returncode != 0:
        return False, f"one-off failed: {p.stderr.strip()[-200:]}"
    stamp = p.stdout.split()[1][len("daily3-"):].split("Z-")[0]
    M.make_cut(str(src), str(new_dir), START, **kwargs(sha, stamp=stamp))
    a, b = listing(ref_dir), listing(new_dir)
    if a != b:
        return False, f"files differ: one-off {sorted(a)} vs script {sorted(b)}"
    return True, f"3 files byte-identical ({', '.join(sorted(a))})"


def g02_cli_success_and_pointer_resolves(M):
    src, sha = make_source()
    out = tmpdir("out")
    cut_sha = hashlib.sha256(json.dumps(synth_rows()[START:]).encode()).hexdigest()
    argv = ["--src", str(src), "--out", str(out), "--start", str(START), "--expect-source-sha256", sha,
            "--expect-count", str(N_ROWS), "--before-date", BEFORE[0], "--before-session", BEFORE[1],
            "--first-date", FIRST[0], "--first-session", FIRST[1], "--expect-cut-sha256", cut_sha]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        rc = M.main(argv)
    if rc != 0:
        return False, f"rc={rc}"
    files = listing(out)
    ptr = json.loads(files["daily3_current.json"])
    ver = ptr["filename"]
    if set(files) != {ver, "daily3.json", "daily3_current.json"}:
        return False, f"files {sorted(files)}"
    if files[ver] != files["daily3.json"] or hashlib.sha256(files[ver]).hexdigest() != cut_sha:
        return False, "alias/version bytes or sha wrong"
    if not ver.endswith(f"Z-{cut_sha[:12]}.json") or ptr["record_count"] != N_ROWS - START:
        return False, "version name or record_count wrong"
    if ptr["first_draw"] != {"date": FIRST[0], "session": FIRST[1]}:
        return False, "first_draw wrong"
    lines = buf.getvalue().splitlines()
    if [l.split()[0] for l in lines] != ["source", "cut", "pointer"] or "draw" in buf.getvalue():
        return False, f"unexpected output: {lines}"
    sys.path.insert(0, str(LIVE_REPO))
    try:
        from miner import dataset_authority as D
        fz = D.resolve_pointer(str(out / "daily3_current.json"))
    finally:
        sys.path.remove(str(LIVE_REPO))
    if fz.sha256 != cut_sha:
        return False, "resolve_pointer sha differs"
    # a second run into the same tree must refuse (rc 2) and change nothing
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        rc2 = M.main(argv)
    if rc2 != 2 or listing(out) != files:
        return False, f"rerun rc={rc2} or target changed"
    return True, "rc 0, 3 files, resolve_pointer ok, rerun refused rc 2"


def g03_wrong_expected_source_sha(M):
    src, sha = make_source()
    return expect_refusal(M, src, tmpdir("out"), START, kwargs("f" * 64), "names another dataset")


def g04_tampered_source_bytes(M):
    src, sha = make_source(raw_edit=lambda b: b.replace(b'"synth', b'"SYNTH', 1))
    return expect_refusal(M, src, tmpdir("out"), START, kwargs(sha), "source digest")


def g05_count_not_pointer(M):
    src, sha = make_source(ptr_edit=lambda p: p.__setitem__("record_count", N_ROWS + 1))
    return expect_refusal(M, src, tmpdir("out"), START, kwargs(sha), "pointer record_count")


def g06_count_not_expected(M):
    src, sha = make_source()
    return expect_refusal(M, src, tmpdir("out"), START, kwargs(sha, expect_count=N_ROWS - 1), "expected count")


def g07_row_before_wrong(M):
    src, sha = make_source()
    r1 = expect_refusal(M, src, tmpdir("out"), START, kwargs(sha, before=("2021-03-15", "midday")), "row before cut")
    r2 = expect_refusal(M, src, tmpdir("out"), START, kwargs(sha, before=("2021-03-16", "evening")), "row before cut")
    return r1[0] and r2[0], f"{r1[1]} | {r2[1]}"


def g08_first_row_wrong(M):
    src, sha = make_source()
    r1 = expect_refusal(M, src, tmpdir("out"), START, kwargs(sha, first=("2021-03-18", "evening")), "first row of cut")
    r2 = expect_refusal(M, src, tmpdir("out"), START, kwargs(sha, first=("2021-03-17", "midday")), "first row of cut")
    return r1[0] and r2[0], f"{r1[1]} | {r2[1]}"


def g09_start_out_of_range(M):
    src, sha = make_source()
    msgs = []
    for s in (0, -1, N_ROWS, N_ROWS + 5):
        ok, m = expect_refusal(M, src, tmpdir("out"), s, kwargs(sha), "out of range")
        if not ok:
            return False, f"start {s}: {m}"
        msgs.append(str(s))
    # the edges inside the range are accepted (boundaries moved onto them)
    for s in (1, N_ROWS - 1):
        rows = synth_rows()
        for r in rows:
            if (r["date"], r["session"]) in (BEFORE, FIRST):
                r["date"] = "2019-01-01"
        rows[s - 1]["date"], rows[s - 1]["session"] = BEFORE
        rows[s]["date"], rows[s]["session"] = FIRST
        src2, sha2 = make_source(rows)
        try:
            M.make_cut(str(src2), str(tmpdir("out")), s, **kwargs(sha2))
        except M.CutRefused as e:
            return False, f"start {s} refused: {e}"
    return True, f"refused starts {', '.join(msgs)}; accepted 1 and {N_ROWS - 1}"


def g10_existing_outputs(M):
    src, sha = make_source()
    cut_sha = hashlib.sha256(json.dumps(synth_rows()[START:]).encode()).hexdigest()
    ver = f"daily3-{STAMP}Z-{cut_sha[:12]}.json"
    for name in (ver, "daily3.json", "daily3_current.json"):
        out = tmpdir("out")
        (out / name).write_bytes(b"x")
        ok, m = expect_refusal(M, src, out, START, kwargs(sha), "already holds")
        if not ok:
            return False, f"{name}: {m}"
    out = tmpdir("out")
    os.symlink("nowhere", out / "daily3.json")           # a dangling link counts as present
    ok, m = expect_refusal(M, src, out, START, kwargs(sha), "already holds")
    if not ok:
        return False, f"dangling alias link: {m}"
    return True, "each of version file, alias, pointer, dangling link: refused, target unchanged"


def g11_wrong_expected_cut_sha(M):
    src, sha = make_source()
    return expect_refusal(M, src, tmpdir("out"), START, kwargs(sha, expect_cut_sha256="0" * 64), "cut sha256")


def g12_bad_target(M):
    src, sha = make_source()
    r1 = expect_refusal(M, src, tmpdir("out") / "missing", START, kwargs(sha), "not an existing directory")
    r2 = expect_refusal(M, src, src, START, kwargs(sha), "is the source directory")
    return r1[0] and r2[0], f"{r1[1]} | {r2[1]}"


def g13_pointer_filename_not_plain(M):
    src, sha = make_source()
    sub = src / "sub"
    sub.mkdir()
    (sub / SRC_VER).write_bytes((src / SRC_VER).read_bytes())
    p = json.loads((src / "daily3_current.json").read_text())
    p["filename"] = "sub/" + SRC_VER
    (src / "daily3_current.json").write_text(json.dumps(p))
    return expect_refusal(M, src, tmpdir("out"), START, kwargs(sha), "plain file name")


def g14_lineage_tag(M):
    src, sha = make_source()
    o1, o2 = tmpdir("out"), tmpdir("out")
    M.make_cut(str(src), str(o1), START, **kwargs(sha))
    M.make_cut(str(src), str(o2), START, **kwargs(sha, lineage_tag="run06r2"))
    l1 = json.loads((o1 / "daily3_current.json").read_text())["dataset_lineage_id"]
    l2 = json.loads((o2 / "daily3_current.json").read_text())["dataset_lineage_id"]
    ok = l1 == f"{LINEAGE}-cut{START}-run06r1" and l2 == f"{LINEAGE}-cut{START}-run06r2"
    r = expect_refusal(M, src, tmpdir("out"), START, kwargs(sha, lineage_tag="a/b"), "lineage tag")
    return ok and r[0], f"default {l1}; given {l2}; {r[1]}"


def g15_cleanup_on_write_failure(M):
    src, sha = make_source()
    out = tmpdir("out")
    real = M._write_new
    calls = []

    def failing(path, data):
        calls.append(path)
        if len(calls) == 3:
            raise OSError("injected write failure")
        real(path, data)
    M._write_new = failing
    try:
        M.make_cut(str(src), str(out), START, **kwargs(sha))
        return False, "no error raised"
    except OSError:
        pass
    finally:
        M._write_new = real
    left = sorted(p.name for p in out.iterdir())
    return (not left), f"after a failed third write the target holds {left}"


def g16_write_is_exclusive(M):
    d = tmpdir("x")
    (d / "f").write_bytes(b"old")
    try:
        M._write_new(str(d / "f"), b"new")
    except FileExistsError:
        return (d / "f").read_bytes() == b"old", "existing file kept"
    return False, "overwrote an existing file"


def g17_missing_pointer_or_bad_rows(M):
    d = tmpdir("empty")
    r1 = expect_refusal(M, d, tmpdir("out"), START, kwargs("a" * 64), "unreadable")
    src, sha = make_source(ptr_edit=lambda p: p.pop("dataset_lineage_id"))
    r2 = expect_refusal(M, src, tmpdir("out"), START, kwargs(sha), "lacks")
    rows = synth_rows()
    rows[START - 1] = [1, 2, 3]
    src, sha = make_source(rows)
    r3 = expect_refusal(M, src, tmpdir("out"), START, kwargs(sha), "no date/session")
    return r1[0] and r2[0] and r3[0], f"{r1[1]} | {r2[1]} | {r3[1]}"


GATES = [g01_byte_identity_with_one_off, g02_cli_success_and_pointer_resolves, g03_wrong_expected_source_sha,
         g04_tampered_source_bytes, g05_count_not_pointer, g06_count_not_expected, g07_row_before_wrong,
         g08_first_row_wrong, g09_start_out_of_range, g10_existing_outputs, g11_wrong_expected_cut_sha,
         g12_bad_target, g13_pointer_filename_not_plain, g14_lineage_tag, g15_cleanup_on_write_failure,
         g16_write_is_exclusive, g17_missing_pointer_or_bad_rows]

# Each mutant removes or bends one check; at least one gate must fail on it.
MUTANTS = {
    "M_SRC_SHA": ('    if ptr["sha256"] != expect_source_sha256:\n', "    if False:\n"),
    "M_DIGEST": ('    if src_sha != ptr["sha256"]:\n', "    if False:\n"),
    "M_PTR_COUNT": ('    if len(rows) != ptr["record_count"]:\n', "    if False:\n"),
    "M_EXP_COUNT": ("    if len(rows) != expect_count:\n", "    if False:\n"),
    "M_RANGE_LO": ("not (1 <= start <= len(rows) - 1)", "not (0 <= start <= len(rows) - 1)"),
    "M_RANGE_HI": ("not (1 <= start <= len(rows) - 1)", "not (1 <= start <= len(rows))"),
    "M_BEFORE": ('    if _row_key(rows, start - 1, "row before cut") != tuple(before):\n', "    if False:\n"),
    "M_FIRST": ('    if _row_key(rows, start, "first row of cut") != tuple(first):\n', "    if False:\n"),
    "M_CUT_SHA": ("    if expect_cut_sha256 is not None and sha != expect_cut_sha256:\n", "    if False:\n"),
    "M_EXISTS": ("    if present:\n", "    if False:\n"),
    "M_LEXISTS": ("os.path.lexists(os.path.join(out_dir, n))", "os.path.exists(os.path.join(out_dir, n))"),
    "M_SAME_DIR": ("    if os.path.realpath(out_dir) == os.path.realpath(src_dir):\n", "    if False:\n"),
    "M_OUT_DIR": ("    if not os.path.isdir(out_dir):\n", "    if False:\n"),
    "M_PLAIN_NAME": ("os.path.basename(fname) != fname", "False"),
    "M_SEPARATORS": ("    data = json.dumps(cut).encode()\n", '    data = json.dumps(cut, separators=(",", ":")).encode()\n'),
    "M_ASCII": ("    data = json.dumps(cut).encode()\n", "    data = json.dumps(cut, ensure_ascii=False).encode()\n"),
    "M_INDENT": ("json.dumps(man, indent=2)", "json.dumps(man, indent=1)"),
    "M_LINEAGE": ('-cut{start}-{lineage_tag}"', '-cut{start}-run06r1"'),
    "M_NOTE": ("run-local, not a publication; {ruling_note}", "run-local; {ruling_note}"),
    "M_ALIAS": ("(ALIAS_NAME, data)", "(ALIAS_NAME, man_bytes)"),
    "M_XB": ('open(path, "xb")', 'open(path, "wb")'),
    "M_CLEANUP": ("                os.unlink(p)\n", "                pass\n"),
    "M_SOURCE_ROWS_END": ("build_manifest(ptr, len(rows), cut,", "build_manifest(ptr, len(cut), cut,"),
}


def run_gates(M, verbose=False):
    results = {}
    for g in GATES:
        try:
            ok, msg = g(M)
        except Exception as e:                              # a crash is a failed gate
            ok, msg = False, f"{type(e).__name__}: {e}"
        results[g.__name__] = (ok, msg)
        if verbose:
            print(f"{'PASS' if ok else 'FAIL'} {g.__name__}: {msg}")
    return results


def run_mutants(src_text):
    caught = {}
    for name, (old, new) in MUTANTS.items():
        if src_text.count(old) != 1:
            caught[name] = (False, f"anchor found {src_text.count(old)} times")
            continue
        try:
            mod = load_module(src_text.replace(old, new), f"mut_{name}")
        except Exception as e:
            caught[name] = (True, f"does not load: {e}")
            continue
        failed = [g for g, (ok, _) in run_gates(mod).items() if not ok]
        caught[name] = (bool(failed), f"failed gates {failed}" if failed else "NOT CAUGHT")
    return caught


def _cleanup():
    global TMP_ROOT
    if TMP_ROOT is not None:
        shutil.rmtree(TMP_ROOT, ignore_errors=True)
        TMP_ROOT = None


def test_gates():
    try:
        M = load_module(SRC.read_text(), "make_run_cut_live")
        bad = {k: v for k, v in run_gates(M).items() if not v[0]}
        assert not bad, bad
    finally:
        _cleanup()


def test_mutants():
    try:
        bad = {k: v for k, v in run_mutants(SRC.read_text()).items() if not v[0]}
        assert not bad, bad
    finally:
        _cleanup()


def main():
    src_text = SRC.read_text()
    print(f"script {SRC.relative_to(LIVE_REPO)} sha256 {hashlib.sha256(src_text.encode()).hexdigest()}")
    try:
        M = load_module(src_text, "make_run_cut_live")
        gates = run_gates(M, verbose=True)
        muts = run_mutants(src_text)
        for name, (ok, msg) in muts.items():
            print(f"{'CAUGHT' if ok else 'MISSED'} {name}: {msg}")
    finally:
        _cleanup()
    g_ok = all(ok for ok, _ in gates.values())
    m_ok = all(ok for ok, _ in muts.values())
    print(f"gates {sum(ok for ok, _ in gates.values())}/{len(gates)}; "
          f"mutants caught {sum(ok for ok, _ in muts.values())}/{len(muts)}")
    print("COMPLETION SENTINEL: " + ("PASS" if g_ok and m_ok else "FAIL"))
    return 0 if g_ok and m_ok else 1


if __name__ == "__main__":
    sys.exit(main())
