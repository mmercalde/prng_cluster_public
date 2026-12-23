#!/usr/bin/env python3
"""
B183: the sealed ledger's approved setup header (master list row B183). CPU only, synthetic files
only, no network, no GPU. Nothing here measures hit rate.

Owner rulings (word for word in docs/drafts/b183_ledger_header_20261219/READY_b183.md):
  2026-12-19 7:28 PM  read_ledger skips only the exact approved header bytes, only on physical
                      line 1, physical line numbers kept; anything else on line 1 read as today.
  2026-12-19 8:54 PM  (a) approved header = the exact template with only the time varying in its
                      fixed format. (b) the loop treats a header-only ledger as empty.
  2026-12-20 7:55 AM  A1: (b) covers a header-only receipts file too (same predicate, same template,
                      same exact-bytes rule); gate H16. A3: a leap second (:60) stays rejected.
  2026-12-20          on the 9:12 AM check-in: "your calls stand" (attack s462a A01, A06 into
                      this package): gates H17, H18.
Refit s538a (2026-12-22) on main after B133 (34caccf); reader survey: test_b183_reader_survey.py.

Run:  python3 -u tests/test_b183_ledger_header.py              all gates (script form)
      python3 -u tests/test_b183_ledger_header.py --only H05   one gate (prefix)
      python3 -u tests/test_b183_ledger_header.py --mutants    every mutant (copies of this tree
                                                               under B183_SELFTEST_DIR, in parallel)
      pytest tests/test_b183_ledger_header.py                  the same gates under pytest

Each assertion carries "[Hnn]". The base reader for the "read as today" comparisons is main's
pool_contract.py at B183_BASE_REV (git show), or the file named by B183_BASE_POOL_CONTRACT.
Outputs under B183_SELFTEST_DIR (default <repo>/data/b183_selftest/<stamp>/).
The Chapter 13 gates use tests/test_grading_link.py's fixture builder and the loop gates use
tests/test_watcher_loop_lane_a.py's harness, both imported from this tree.
"""
import concurrent.futures
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

REPO = Path(__file__).resolve().parents[1]
THIS = str(Path(__file__).resolve())
PY = sys.executable
BASE_REV = os.environ.get("B183_BASE_REV", "e0b341cfb5d28e7e57e324cd11d1ced1704525ef")
WORK = Path(os.environ.get("B183_SELFTEST_DIR", REPO / "data" / "b183_selftest"
                           / time.strftime("run_%Y%m%dT%H%M%S"))).resolve()
os.environ.setdefault("GRADING_SELFTEST_DIR", str(WORK / "gl"))
os.environ.setdefault("WL_SELFTEST_DIR", str(WORK / "wl"))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

HDR_TEMPLATE = b'{"format_version":1,"created_by":"outcome-known-setup","created_utc":"%s"}'


def H(t=b"2026-12-19T00:00:00Z"):
    return HDR_TEMPLATE % (t if isinstance(t, bytes) else t.encode())


def check(cond, tag, msg=""):
    if not cond:
        raise AssertionError(f"[{tag}] {msg}")


def sha(b):
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------ loaders ----
_M = {}


def GL():
    """tests/test_grading_link.py as a library (its PC() loads this tree's pool_contract)."""
    if "gl" not in _M:
        spec = importlib.util.spec_from_file_location("b183_grading_link", REPO / "tests" / "test_grading_link.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)
        _M["gl"] = m
    return _M["gl"]


def PC():
    return GL().PC()


def LA():
    """tests/test_watcher_loop_lane_a.py as a library (its WL() loads this tree's watcher_loop)."""
    if "la" not in _M:
        PC()                                  # one pool_contract module for every harness
        spec = importlib.util.spec_from_file_location("b183_lane_a", REPO / "tests" / "test_watcher_loop_lane_a.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)
        _M["la"] = m
    return _M["la"]


def WL():
    return LA().WL()


def BASE():
    """main's pool_contract at BASE_REV, loaded under another name (never 'pool_contract')."""
    if "base" not in _M:
        p = os.environ.get("B183_BASE_POOL_CONTRACT")
        if p:
            src = Path(p).read_text(encoding="utf-8")
        else:
            src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_REV}:pool_contract.py"],
                                 capture_output=True, text=True, check=True).stdout
        m = types.ModuleType("b183_base_pool_contract")
        exec(compile(src, f"base:{BASE_REV}:pool_contract.py", "exec"), m.__dict__)
        check(not hasattr(m, "is_setup_header"), "BASE", "base reader already has the B183 matcher")
        _M["base"] = m
    return _M["base"]


def scratch(name):
    d = WORK / "files" / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


# ------------------------------------------------------------------------------ fixtures ---
VALID_TIMES = [b"2026-12-19T00:00:00Z", b"2024-02-29T23:59:59Z", b"0001-01-01T00:00:00Z",
               b"9999-12-31T23:59:59Z", b"2027-06-30T12:34:56Z"]

_good = H()
NEAR_MISSES = {
    "key_order": b'{"created_by":"outcome-known-setup","format_version":1,"created_utc":"2026-12-19T00:00:00Z"}',
    "spaces_default_json": json.dumps({"format_version": 1, "created_by": "outcome-known-setup",
                                       "created_utc": "2026-12-19T00:00:00Z"}).encode(),
    "space_after_comma": _good.replace(b",", b", "),
    "leading_space": b" " + _good,
    "trailing_space": _good + b" ",
    "trailing_cr": _good + b"\r",
    "bom": b"\xef\xbb\xbf" + _good,
    "format_version_2": _good.replace(b'"format_version":1', b'"format_version":2'),
    "format_version_str": _good.replace(b'"format_version":1', b'"format_version":"1"'),
    "format_version_float": _good.replace(b'"format_version":1', b'"format_version":1.0'),
    "created_by_other": _good.replace(b"outcome-known-setup", b"outcome-known-setuP"),
    "created_by_escaped": _good.replace(b"outcome-known-setup", b"outcome\\u002dknown-setup"),
    "lowercase_z": H(b"2026-12-19T00:00:00z"),
    "lowercase_t": H(b"2026-12-19t00:00:00Z"),
    "no_z": H(b"2026-12-19T00:00:00"),
    "offset": H(b"2026-12-19T00:00:00+00:00"),
    "fraction": H(b"2026-12-19T00:00:00.000Z"),
    "space_sep": H(b"2026-12-19 00:00:00Z"),
    "date_only": H(b"2026-12-19"),
    "short_year": H(b"26-12-19T00:00:00Z"),
    "feb_29_non_leap": H(b"2026-02-29T00:00:00Z"),
    "month_13": H(b"2026-13-01T00:00:00Z"),
    "month_00": H(b"2026-00-10T00:00:00Z"),
    "day_32": H(b"2026-12-32T00:00:00Z"),
    "hour_24": H(b"2026-12-19T24:00:00Z"),
    "minute_60": H(b"2026-12-19T23:60:00Z"),
    "leap_second_60": H(b"2026-12-19T23:59:60Z"),
    "year_0000": H(b"0000-01-01T00:00:00Z"),
    "fullwidth_digit": H("2026-12-19T00:00:0\uff10Z".encode("utf-8")),
    "extra_key": _good[:-1] + b',"x":1}',
    "missing_key": b'{"format_version":1,"created_by":"outcome-known-setup"}',
    "twice": _good + _good,
    "pretty_cut": b"{",
    "empty": b"",
    "nul_inside": _good.replace(b"Z", b"Z\x00"),
}


def rec(i, **kw):
    o = {"schema": "tfm.e2e.pool.v1", "i": i, "record_sha256": sha(str(i).encode())}
    o.update(kw)
    return json.dumps(o, sort_keys=True, separators=(",", ":")).encode()


R1, R2, R3 = rec(1), rec(2), rec(3)
TORN = b"#TORN-TAIL-CLOSED\n"


def corpus():
    """name -> (file bytes, line 1 is an approved header)."""
    c = {
        "empty": (b"", False),
        "records": (R1 + b"\n" + R2 + b"\n", False),
        "records_tail": (R1 + b"\n" + R2, False),
        "blank_bad_list": (b"\n" + R1 + b"\n{bad\n[1,2]\n   \n" + R2 + b"\n", False),
        "torn_record": (R1[:7] + TORN + R2 + b"\n", False),
        "hdr_only": (_good + b"\n", True),
        "hdr_records": (_good + b"\n" + R1 + b"\n" + R2 + b"\n" + R3 + b"\n", True),
        "hdr_records_tail": (_good + b"\n" + R1 + b"\n" + R2, True),
        "hdr_blank_bad": (_good + b"\n\n{bad\n" + R1 + b"\n[1]\n", True),
        "hdr_hdr": (_good + b"\n" + _good + b"\n" + R1 + b"\n", True),
        "rec_hdr": (R1 + b"\n" + _good + b"\n", False),
        "hdr_unterminated": (_good, False),
        "hdr_crlf": (_good + b"\r\n" + R1 + b"\r\n", False),
        "hdr_torn": (_good[:40] + TORN + R1 + b"\n", False),
        "hdr_torn_whole": (_good + TORN, False),  # header cut before its LF, then closed: bad JSON
        "hdr_lf_lf": (_good + b"\n\n", True),
        "hdr_other_time_records": (H(b"2030-01-02T03:04:05Z") + b"\n" + R1 + b"\n", True),
    }
    for t in VALID_TIMES:
        c[f"hdr_time_{t.decode()}"] = (H(t) + b"\n" + R1 + b"\n", True)
    for k, v in NEAR_MISSES.items():
        c[f"near_{k}"] = (v + b"\n" + R1 + b"\n", False)
        c[f"near_{k}_only"] = (v + b"\n", False)
    return c


def write(p, b):
    Path(p).write_bytes(b)
    return str(p)


# ================================================================== GATES: matcher ========
def test_H01_matcher_accepts_template():
    """The exact template with any valid UTC time in the fixed form is a header."""
    P = PC()
    for t in VALID_TIMES:
        check(P.is_setup_header(H(t)), "H01", f"refused {H(t)!r}")
        check(P.is_setup_header(bytearray(H(t))), "H01", "bytearray refused")
    check(len(_good) == P.SETUP_HEADER_LEN == 92, "H01", f"length {len(_good)} {P.SETUP_HEADER_LEN}")
    return {"accepted": len(VALID_TIMES)}


def test_H02_matcher_refuses_near_misses():
    """Every near miss is not a header (bytes not equal to the template, or an invalid time)."""
    P = PC()
    bad = [k for k, v in NEAR_MISSES.items() if P.is_setup_header(v)]
    check(not bad, "H02", f"accepted near misses: {bad}")
    check(not P.is_setup_header(_good.decode()), "H02", "a str is accepted")
    check(not P.is_setup_header(None), "H02", "None is accepted")
    check(not P.is_setup_header(_good + b"\n"), "H02", "the line WITH its LF is accepted")
    return {"refused": len(NEAR_MISSES) + 3}


# ================================================================== GATES: read_ledger ====
def test_H03_header_only_reads_as_empty():
    """Header-only reads as [] - the same as a 0-byte and a missing ledger."""
    P = PC()
    d = scratch("h03")
    a = P.read_ledger(write(d / "hdr.jsonl", _good + b"\n"))
    b = P.read_ledger(write(d / "zero.jsonl", b""))
    c = P.read_ledger(str(d / "missing.jsonl"))
    check(a == b == c == [], "H03", f"{a} {b} {c}")
    return {"header_only": a}


def test_H04_line_numbers_kept():
    """Header + records: every later line keeps its physical number and digest."""
    P = PC()
    d = scratch("h04")
    body = R1 + b"\n\n{bad\n" + R2 + b"\n" + R3
    with_h = P.read_ledger(write(d / "h.jsonl", _good + b"\n" + body))
    without = P.read_ledger(write(d / "n.jsonl", body))
    check([e[0] for e in with_h] == [2, 3, 4, 5, 6], "H04", f"line numbers {[e[0] for e in with_h]}")
    check([(n + 1, s, o, e) for n, s, o, e in without] == with_h, "H04", "entries differ beyond +1")
    check(with_h[-1][3] == P.OPEN_TAIL and with_h[0][1] == sha(R1), "H04", "tail or digest")
    return {"lines": [e[0] for e in with_h]}


def test_H05_read_as_today():
    """Over the corpus: the reader's result equals main's, except that an approved line 1 is
    missing from it; every other entry (number, digest, object, error) is identical."""
    P, B = PC(), BASE()
    d = scratch("h05")
    rows = {}
    for name, (raw, approved) in corpus().items():
        p = write(d / f"{abs(hash(name))}.jsonl", raw)
        new, base = P.read_ledger(p), B.read_ledger(p)
        if approved:
            check(base and base[0][0] == 1 and base[0][3] is None and isinstance(base[0][2], dict),
                  "H05", f"{name}: main does not read line 1 as a record: {base[:1]}")
            check(new == base[1:], "H05", f"{name}: not main minus line 1\nnew={new}\nbase={base}")
        else:
            check(new == base, "H05", f"{name}: differs from main\nnew={new}\nbase={base}")
        rows[name] = (approved, len(new))
    check(sum(a for a, _ in rows.values()) >= 10 and sum(not a for a, _ in rows.values()) >= 60,
          "H05", "corpus too small")
    return {"files": len(rows), "approved_line1": sum(a for a, _ in rows.values())}


def test_H06_header_not_on_line_1():
    """An approved header on line 2 or later is read as today (a dict entry), never skipped."""
    P = PC()
    d = scratch("h06")
    e = P.read_ledger(write(d / "a.jsonl", R1 + b"\n" + _good + b"\n"))
    check([x[0] for x in e] == [1, 2] and e[1][2] == json.loads(_good) and e[1][3] is None,
          "H06", f"{e}")
    e = P.read_ledger(write(d / "b.jsonl", _good + b"\n" + _good + b"\n"))
    check([x[0] for x in e] == [2] and e[0][2] == json.loads(_good), "H06", f"twice: {e}")
    e = P.read_ledger(write(d / "c.jsonl", b"\n" + _good + b"\n"))
    check([x[0] for x in e] == [1, 2] and e[0][3] == "blank line", "H06", f"after blank: {e}")
    return {"ok": True}


def test_H07_damaged_header_read_as_today():
    """Unterminated, CRLF, torn-and-closed header on line 1: read exactly as today."""
    P = PC()
    d = scratch("h07")
    e = P.read_ledger(write(d / "u.jsonl", _good))
    check(e == [(1, sha(_good), None, P.OPEN_TAIL)], "H07", f"unterminated: {e}")
    e = P.read_ledger(write(d / "crlf.jsonl", _good + b"\r\n"))
    check(len(e) == 1 and e[0][0] == 1 and e[0][3] is None and e[0][1] == sha(_good + b"\r"),
          "H07", f"CRLF: {e}")
    e = P.read_ledger(write(d / "torn.jsonl", _good[:50] + TORN))
    check(len(e) == 1 and e[0][0] == 1 and str(e[0][3]).startswith("bad JSON"), "H07", f"torn: {e}")
    return {"ok": True}


# ================================================================== GATES: append path ====
def test_H08_append_sealed_names_line_2():
    """append_sealed on a header-only ledger: the header stays, the first record's receipt names
    physical line 2 with that line's digest, and read_ledger/read_receipts agree. The writer's
    output equals main's writer on an identical copy (append_sealed counts LF; unchanged)."""
    P, B = PC(), BASE()
    d = scratch("h08")
    recs = [{"arm_id": "step6_k20", "record_sha256": "a" * 64, "x": 1},
            {"arm_id": "step6_k10", "record_sha256": "b" * 64, "x": 2}]
    now = lambda: "2026-12-19T01:02:03.000000Z"  # noqa: E731
    out = {}
    for tag, start in (("hdr", _good + b"\n"), ("hdr_nolf", _good), ("zero", b"")):
        (d / "new").mkdir(exist_ok=True)
        (d / "base").mkdir(exist_ok=True)
        pn, pb = d / "new" / f"{tag}.jsonl", d / "base" / f"{tag}.jsonl"
        pn.write_bytes(start)
        pb.write_bytes(start)
        rn = P.append_sealed(pn, recs, _now=now)
        rb = B.append_sealed(pb, recs, _now=now)
        check(rn == rb and pn.read_bytes() == pb.read_bytes()
              and P.receipts_path(pn).read_bytes() == B.receipts_path(pb).read_bytes(),
              "H08", f"{tag}: writer differs from main")
        out[tag] = [r["ledger_line"] for r in rn]
    pn = d / "new" / "hdr.jsonl"
    raw = pn.read_bytes()
    check(raw.startswith(_good + b"\n"), "H08", "header not kept")
    rn = P.read_receipts(P.receipts_path(pn))
    ent = P.read_ledger(pn)
    check(out["hdr"] == [2, 3] and [e[0] for e in ent] == [2, 3], "H08", f"{out} {ent}")
    check(all((e[0], e[1]) in rn for e in ent), "H08", "a record's receipt does not match its line")
    check(out["zero"] == [1, 2], "H08", f"0-byte start: {out['zero']}")
    # a second seal goes on numbering physically
    r2 = P.append_sealed(pn, recs[:1], _now=now)
    check(r2[0]["ledger_line"] == 4 and P.read_ledger(pn)[-1][0] == 4, "H08", f"second seal: {r2}")
    return out


def test_H09_header_only_predicate():
    """ledger_is_header_only: exactly one approved header line and its LF; nothing else."""
    P = PC()
    d = scratch("h09")
    yes = {"hdr": _good + b"\n", "hdr_other_time": H(b"2030-01-01T00:00:00Z") + b"\n"}
    no = {"zero": b"", "hdr_nolf": _good, "hdr_lf_lf": _good + b"\n\n", "hdr_rec": _good + b"\n" + R1 + b"\n",
          "hdr_crlf": _good + b"\r\n", "rec": R1 + b"\n", "lf": b"\n", "hdr_torn": _good + TORN,
          "rec_hdr": R1 + b"\n" + _good + b"\n"}
    for k, v in NEAR_MISSES.items():
        no[f"near_{k}"] = v + b"\n"
    for k, v in yes.items():
        check(P.ledger_is_header_only(write(d / f"y_{k}", v)), "H09", f"{k} not header-only")
    for k, v in no.items():
        check(not P.ledger_is_header_only(write(d / f"n_{k}", v)), "H09", f"{k} taken as header-only")
    check(not P.ledger_is_header_only(str(d / "missing")), "H09", "missing")
    check(not P.ledger_is_header_only(str(d)), "H09", "a directory")
    return {"yes": len(yes), "no": len(no) + 2}


# ================================================================== GATES: Chapter 13 =====
def _norm_grades(gs):
    return [{k: v for k, v in g.items() if k not in ("graded_at_utc",)} for g in gs]


def _norm_sealed(diag):
    sg = dict(diag.get("sealed_grading") or {})
    for k in ("sealed_ledger", "pool_grades", "dataset_pointer"):
        sg.pop(k, None)
    return sg


def test_H10_c13_header_only_is_empty():
    """Chapter 13 (load_sealed_grading -> grade_sealed_ledger -> grade_ledger) on a header-only
    ledger gives the same grades and sealed block as on a 0-byte ledger and a missing one."""
    G = GL()
    res = {}
    for tag in ("zero", "hdr", "missing"):
        d = G.c13_dir(f"h10_{tag}", [(G.V1, "v1"), (G.V2, "v2")], [] if tag != "missing" else None)
        lp = d / "predictions" / "sealed_pools.jsonl"
        if tag == "hdr":
            lp.write_bytes(_good + b"\n")
        check(lp.exists() == (tag != "missing"), "H10", f"fixture {tag}")
        diag, grades, _ = G.run_c13(d)
        res[tag] = (_norm_grades(grades), _norm_sealed(diag))
        if tag == "hdr":
            check(lp.read_bytes() == _good + b"\n", "H10", "Chapter 13 changed the header-only ledger")
    check(res["hdr"] == res["zero"], "H10", f"header-only != 0-byte\n{res['hdr']}\n{res['zero']}")
    check(res["hdr"] == res["missing"], "H10", f"header-only != missing\n{res['hdr']}\n{res['missing']}")
    st = [g["state"] for g in res["hdr"][0]]
    check("ERROR_MALFORMED" not in st and st and set(st) == {"ERROR_MISSING"}, "H10", f"states {st}")
    return {"states": st, "due_grade": res["hdr"][1].get("due_grade")}


def test_H11_c13_header_plus_records():
    """Records after a header grade as the same records without it, one physical line later, with
    the same line digests; no grade names line 1."""
    G = GL()
    R = G._release_records()
    recs = [R["E1"], R["E2"], R["F"], R["A"], R["B"]]
    out = {}
    for tag in ("plain", "hdr"):
        d = G.c13_dir(f"h11_{tag}", [(G.V1, "v1"), (G.V2, "v2")], recs, seal=(tag == "plain"))
        if tag == "hdr":
            lp = d / "predictions" / "sealed_pools.jsonl"
            body = lp.read_bytes()
            lp.write_bytes(_good + b"\n" + body)
            lines = [json.dumps(r) for r in recs]
            G.write_receipts(d, [(i, x, r.get("generated_at_utc"))
                                 for i, (x, r) in enumerate(zip(lines, recs), 2)])
        diag, grades, _ = G.run_c13(d)
        out[tag] = grades
    gp, gh = out["plain"], out["hdr"]
    check(len(gp) == len(gh) and gp, "H11", f"{len(gp)} vs {len(gh)} grades")
    for a, b in zip(gp, gh):
        if a.get("ledger_line") is None:
            check(b.get("ledger_line") is None, "H11", f"missing grade moved: {b}")
        else:
            check(b.get("ledger_line") == a["ledger_line"] + 1, "H11", f"line {a['ledger_line']} -> {b.get('ledger_line')}")
        for k in ("state", "line_sha256", "record_sha256", "arm_id", "first_for_key"):
            check(a.get(k) == b.get(k), "H11", f"{k}: {a.get(k)} vs {b.get(k)}")
        ra = re.sub(r"line (\d+)", lambda m: f"line {int(m.group(1)) + 1}", a.get("reason") or "")
        check(ra == (b.get("reason") or ""), "H11", f"reason: {ra!r} vs {b.get('reason')!r}")
    check(all(g.get("ledger_line") != 1 for g in gh), "H11", "a grade names the header line")
    return {"states": [g["state"] for g in gh], "lines": [g.get("ledger_line") for g in gh]}


# ================================================================== GATES: the loop =======
def _ws(d):
    led = d / "ledger"
    led.mkdir(parents=True, exist_ok=True)
    return types.SimpleNamespace(
        root=str(d), stream_id="s-b183", watch_pointer=str(d / "pub" / "daily3_current.json"),
        ledger_dir=str(led), ledger=str(led / "sealed_pools.jsonl"),
        receipts=str(led / "sealed_pools.receipts.jsonl"), grades=str(led / "pool_grades.jsonl"),
        known_log=str(led / "outcome_known.jsonl"))


def test_H12_bind_stream_header_only_is_empty():
    """Ruling (b): an unbound header-only ledger binds as fresh (like missing or 0-byte); a header
    with anything else, a damaged or near-miss header, still refuses STREAM_UNBOUND_LEDGER."""
    W = WL()
    res = {}
    cases = {"missing": None, "zero": b"", "hdr": _good + b"\n",
             "hdr_rec": _good + b"\n" + R1 + b"\n", "hdr_nolf": _good, "hdr_crlf": _good + b"\r\n",
             "near_key_order": NEAR_MISSES["key_order"] + b"\n", "rec": R1 + b"\n",
             "hdr_lf_lf": _good + b"\n\n"}
    for k, v in cases.items():
        d = scratch(f"h12_{k}")
        ws = _ws(d)
        if v is not None:
            write(ws.ledger, v)
        try:
            want, fresh = W.bind_stream(ws)
            res[k] = ("bound", fresh)
        except W.LoopRefusal as e:
            res[k] = (e.code, None)
        if v is not None:
            check(Path(ws.ledger).read_bytes() == v, "H12", f"{k}: ledger changed")
    for k in ("missing", "zero", "hdr"):
        check(res[k] == ("bound", True), "H12", f"{k}: {res[k]}")
    for k in ("hdr_rec", "hdr_nolf", "hdr_crlf", "near_key_order", "rec", "hdr_lf_lf"):
        check(res[k][0] == "STREAM_UNBOUND_LEDGER", "H12", f"{k}: {res[k]}")
    # owner 2026-12-20 7:55 AM (A1): ruling (b) covers a header-only receipts file too
    d = scratch("h12_receipts_hdr")
    ws = _ws(d)
    write(ws.ledger, _good + b"\n")
    write(ws.receipts, _good + b"\n")
    try:
        _want, fresh = W.bind_stream(ws)
        res["receipts_hdr"] = ("bound", fresh)
    except W.LoopRefusal as e:
        res["receipts_hdr"] = (e.code, None)
    check(res["receipts_hdr"] == ("bound", True), "H12",
          f"header-only ledger and receipts file: {res['receipts_hdr']} (A1: binds as fresh)")
    return res


def _ctx():
    return {"seal_k": [20], "target_draw": {"date": "2001-01-05", "session": "midday"},
            "dataset": {"sha256": "d" * 64, "version_id": "daily3-x"}}


def _seal_rec(ctx):
    return {"schema": "tfm.e2e.pool.v1", "arm_id": "step6_k20", "record_sha256": "e" * 64,
            "target": dict(ctx["target_draw"]), "dataset_sha256": ctx["dataset"]["sha256"],
            "dataset_version_id": ctx["dataset"]["version_id"], "abstain": False}


def test_H13_preseal_and_seal_class():
    """_ledger_stats / write_pre_seal_boundary / seal_class on a header-only ledger: the pre-dispatch
    tail check passes, nothing appended is UNSEALED (as 0-byte and missing), a seal is SEALED at
    line 2, a changed header after the boundary is PARTIAL_SEAL."""
    W, P = WL(), PC()
    ctx = _ctx()
    out = {}
    for k, start in (("missing", None), ("zero", b""), ("hdr", _good + b"\n")):
        d = scratch(f"h13_{k}")
        ws = _ws(d)
        if start is not None:
            write(ws.ledger, start)
        st = W._ledger_stats(ws.ledger)
        check(st["ends_newline"] is True, "H13", f"{k}: pre-dispatch tail check would stop: {st}")
        b = W.write_pre_seal_boundary(str(d), ws)
        check((d / "pre_seal.json").is_file(), "H13", "boundary not written")
        sc = W.seal_class(ws, ctx, b)
        out[k] = (sc["class"], sc["unexplained"])
        check(W.seal_class(ws, ctx, None)["class"] == W.UNSEALED, "H13", f"{k}: no boundary")
    check(all(v == (W.UNSEALED, []) for v in out.values()), "H13", f"empty states: {out}")
    st = W._ledger_stats(_ws(WORK / "files" / "h13_hdr").ledger)
    check(st["exists"] and st["lines"] == 1 and st["bytes"] == 93, "H13", f"stats {st}")
    # a seal after a header-only boundary
    d = scratch("h13_seal")
    ws = _ws(d)
    write(ws.ledger, _good + b"\n")
    b = W.write_pre_seal_boundary(str(d), ws)
    P.append_sealed(ws.ledger, [_seal_rec(ctx)])
    sc = W.seal_class(ws, ctx, b)
    arm = sc["arms"]["step6_k20"]
    check(sc["class"] == W.SEALED and len(arm) == 1 and arm[0]["ledger_line"] == 2 and arm[0]["receipt"],
          "H13", f"seal: {sc}")
    out["sealed_line"] = arm[0]["ledger_line"]
    # the header is inside the protected prefix: changing it after the boundary is unexplained
    d = scratch("h13_changed")
    ws = _ws(d)
    write(ws.ledger, _good + b"\n")
    b = W.write_pre_seal_boundary(str(d), ws)
    write(ws.ledger, H(b"2030-01-01T00:00:00Z") + b"\n")
    sc = W.seal_class(ws, ctx, b)
    check(sc["class"] == W.PARTIAL_SEAL and any("prefix changed" in str(u) for u in sc["unexplained"]),
          "H13", f"changed header: {sc}")
    # measured limit: a header written after a boundary taken on a 0-byte ledger is not noticed
    d = scratch("h13_late_header")
    ws = _ws(d)
    write(ws.ledger, b"")
    b = W.write_pre_seal_boundary(str(d), ws)
    write(ws.ledger, _good + b"\n")
    out["late_header_on_zero_byte"] = W.seal_class(ws, ctx, b)["class"]
    check(out["late_header_on_zero_byte"] == W.UNSEALED, "H13", "limit changed: see READY Limits")
    return out


def _lane_a_flow(name, header, receipts_header=None):
    """Two loop cycles through lane A's harness (fake Step 6 with the real append_sealed; Chapter 13
    stub with the real load_sealed_grading), optionally starting from a header-only ledger and/or a
    header-only receipts file."""
    A = LA()
    f = A.make_ws(name)
    lp = f["led"] / "sealed_pools.jsonl"
    if header is not None:
        lp.write_bytes(header)
    if receipts_header is not None:
        (f["led"] / "sealed_pools.receipts.jsonl").write_bytes(receipts_header)
    rc1, _w = A.run_loop(f)
    cy1 = A.cycle_state(f)
    A.publish_next(f)
    rc2, _w = A.run_loop(f)
    cy2 = A.cycle_state(f)
    return f, lp, (rc1, cy1), (rc2, cy2)


def test_H14_loop_two_cycles_from_header_only():
    """End to end: a loop started on a header-only ledger binds, seals at line 2, grades the
    genesis target ERROR_MISSING, and on the next cycle selects and counts the line-2 seal; the
    states equal the same flow started with no ledger, one line earlier."""
    P = PC()
    f, lp, c1, c2 = _lane_a_flow("h14_hdr", _good + b"\n")
    g, lq, d1, d2 = _lane_a_flow("h14_plain", None)
    for tag, (rc, cy) in (("hdr c1", c1), ("hdr c2", c2), ("plain c1", d1), ("plain c2", d2)):
        check(rc == 0 and cy and cy["state"] == "COMPLETE", "H14",
              f"{tag}: {rc} {cy and (cy['state'], cy.get('reason'), cy.get('detail'))}")
    check(c1[1]["due_grade"]["state"] == "ERROR_MISSING" and c1[1]["due_grade"]["ledger_line"] is None,
          "H14", f"genesis: {c1[1]['due_grade']}")
    raw = lp.read_bytes()
    check(raw.startswith(_good + b"\n"), "H14", "header not kept")
    ent = P.read_ledger(lp)
    check(ent and ent[0][0] == 2 and all(e[3] is None for e in ent), "H14", f"ledger entries {ent}")
    dg, dq = c2[1]["due_grade"], d2[1]["due_grade"]
    k20 = next(e for e in ent if e[2].get("arm_id") == "step6_k20")
    check(dg["state"] in ("GRADED_HIT", "GRADED_MISS") and dg["ledger_line"] == k20[0], "H14",
          f"counted: {dg} (k20 at {k20[0]})")
    check(dg["state"] == dq["state"] and dg["ledger_line"] == dq["ledger_line"] + 1, "H14",
          f"vs plain: {dg} {dq}")
    plain = P.read_ledger(lq)
    check([(e[0], e[2].get("arm_id")) for e in plain] == [(n - 1, o.get("arm_id")) for n, _s, o, _e in ent],
          "H14", f"the plain ledger's records are not the header ledger's one line earlier: {plain} {ent}")
    return {"cycle1": c1[1]["due_grade"]["state"], "cycle2": (dg["state"], dg["ledger_line"]),
            "plain": (dq["state"], dq["ledger_line"])}


def test_H15_loop_refuses_damaged_header():
    """End to end: a near-miss or unterminated header, or a header with a record, is not the empty
    state; the loop refuses STREAM_UNBOUND_LEDGER and writes nothing."""
    A = LA()
    out = {}
    for tag, b in (("near", NEAR_MISSES["key_order"] + b"\n"), ("nolf", _good),
                   ("hdr_rec", _good + b"\n" + R1 + b"\n")):
        f = A.make_ws(f"h15_{tag}")
        lp = f["led"] / "sealed_pools.jsonl"
        lp.write_bytes(b)
        h0 = A.tree_hash(f["root"], exclude=(".loop_workspace.claim",))
        rc, w = A.run_loop(f)
        out[tag] = rc
        check(rc == "STREAM_UNBOUND_LEDGER", "H15", f"{tag}: {rc}")
        check(not A.cycles(f) and not w.calls, "H15", f"{tag}: a cycle ran")
        check(A.tree_hash(f["root"], exclude=(".loop_workspace.claim",)) == h0, "H15", f"{tag}: changed")
    return out


def _receipt(ln, line, du="2001-01-04T12:00:00.000000Z"):
    return json.dumps({"schema": "tfm.e2e.pool_seal_receipt.v1", "ledger_line": ln,
                       "line_sha256": sha(line), "record_sha256": None, "durable_utc": du},
                      sort_keys=True, separators=(",", ":")).encode()


def _bind(W, ws):
    try:
        _want, fresh = W.bind_stream(ws)
        return ("bound", fresh)
    except W.LoopRefusal as e:
        return (e.code, None)


def test_H16_receipts_header_only_is_empty():
    """A1 (owner 2026-12-20 7:55 AM): a header-only receipts file is the empty state, by the same
    predicate as the ledger (ledger_is_header_only). bind_stream binds it fresh with a missing,
    0-byte or header-only ledger; anything else on the receipts file's line 1 is refused
    STREAM_UNBOUND_LEDGER with both files unchanged. read_receipts, the pre-seal boundary,
    seal_class and the loop give the same result as for a 0-byte or missing receipts file.
    Chapter 13 gives the same result as for a 0-byte receipts file only: a missing receipts
    file beside ledger lines stays seal damage, as B133 grades it (part 4 below). A receipted
    seal after a receipts header still matches its ledger line."""
    W, P, G = WL(), PC(), GL()
    out = {}
    # ---- 1. bind_stream: receipts header-only binds; anything else on its line 1 is refused
    led_starts = {"l_missing": None, "l_zero": b"", "l_hdr": _good + b"\n"}
    rbind = {"r_hdr": _good + b"\n", "r_hdr_other_time": H(b"2030-01-02T03:04:05Z") + b"\n"}
    rrefuse = {"r_nolf": _good, "r_crlf": _good + b"\r\n", "r_hdr_lf_lf": _good + b"\n\n",
               "r_hdr_rec": _good + b"\n" + _receipt(2, R1) + b"\n", "r_rec": _receipt(1, R1) + b"\n",
               "r_lf": b"\n", "r_hdr_torn": _good + TORN, "r_hdr_hdr": _good + b"\n" + _good + b"\n"}
    for k, v in NEAR_MISSES.items():
        if v:
            rrefuse[f"r_near_{k}"] = v + b"\n"
    bind = {}
    for lk, lv in led_starts.items():
        for rk, rv in list(rbind.items()) + list(rrefuse.items()):
            d = scratch(f"h16_bind_{lk}_{rk}")
            ws = _ws(d)
            if lv is not None:
                write(ws.ledger, lv)
            write(ws.receipts, rv)
            r = _bind(W, ws)
            bind[(lk, rk)] = r
            check(Path(ws.receipts).read_bytes() == rv, "H16", f"{lk}/{rk}: receipts file changed")
            check((Path(ws.ledger).read_bytes() if lv is not None else None) == lv
                  and (lv is not None or not Path(ws.ledger).exists()), "H16", f"{lk}/{rk}: ledger changed")
            if rk in rbind:
                check(r == ("bound", True), "H16", f"{lk}/{rk}: {r} (A1: header-only receipts binds fresh)")
            else:
                check(r[0] == "STREAM_UNBOUND_LEDGER", "H16", f"{lk}/{rk}: {r} (not the empty state)")
    # a header-only receipts file does not excuse a ledger that holds anything else
    for lk, lv in (("l_hdr_rec", _good + b"\n" + R1 + b"\n"), ("l_hdr_lf_lf", _good + b"\n\n"),
                   ("l_rec", R1 + b"\n"), ("l_near", NEAR_MISSES["key_order"] + b"\n")):
        d = scratch(f"h16_bind_{lk}_r_hdr")
        ws = _ws(d)
        write(ws.ledger, lv)
        write(ws.receipts, _good + b"\n")
        r = _bind(W, ws)
        bind[(lk, "r_hdr")] = r
        check(r[0] == "STREAM_UNBOUND_LEDGER", "H16", f"{lk}/r_hdr: {r}")
    out["bind_cases"] = len(bind)
    out["bound"] = sorted(f"{a}/{b}" for (a, b), r in bind.items() if r[0] == "bound")
    # ---- 2. read_receipts and OutcomeKnown: header-only = 0-byte = missing
    d = scratch("h16_readers")
    rr = {"missing": P.read_receipts(str(d / "missing")),
          "zero": P.read_receipts(write(d / "zero", b"")),
          "hdr": P.read_receipts(write(d / "hdr", _good + b"\n"))}
    check(rr["hdr"] == rr["zero"] == rr["missing"] == {}, "H16", f"read_receipts {rr}")
    body = _receipt(1, R1) + b"\n" + _receipt(2, R2) + b"\n"
    plain = P.read_receipts(write(d / "plain", body))
    hdr = P.read_receipts(write(d / "hdr_body", _good + b"\n" + body))
    check(plain and hdr == plain, "H16", f"receipts after a header: {hdr} vs {plain}")
    ok = {k: P.OutcomeKnown(p) for k, p in (("missing", str(d / "missing")), ("zero", str(d / "zero")),
                                            ("hdr", str(d / "hdr")))}
    check(all(o.first == {} and o.error is None for o in ok.values()), "H16",
          f"OutcomeKnown {[(k, o.first, o.error) for k, o in ok.items()]}")
    # ---- 3. boundary and seal_class, receipts missing / 0-byte / header-only
    ctx = _ctx()
    now = lambda: "2001-01-05T00:00:00.000000Z"  # noqa: E731
    sc_res = {}
    for lk, lv in (("l_missing", None), ("l_hdr", _good + b"\n")):
        for rk, rv in (("r_missing", None), ("r_zero", b""), ("r_hdr", _good + b"\n")):
            d = scratch(f"h16_seal_{lk}_{rk}")
            ws = _ws(d)
            if lv is not None:
                write(ws.ledger, lv)
            if rv is not None:
                write(ws.receipts, rv)
            b = W.write_pre_seal_boundary(str(d), ws)
            sc0 = W.seal_class(ws, ctx, b)
            check((sc0["class"], sc0["unexplained"]) == (W.UNSEALED, []), "H16", f"{lk}/{rk} before: {sc0}")
            rcp = P.append_sealed(ws.ledger, [_seal_rec(ctx)], _now=now)
            sc = W.seal_class(ws, ctx, b)
            arm = sc["arms"]["step6_k20"]
            want_line = 2 if lv else 1
            check(sc["class"] == W.SEALED and len(arm) == 1 and arm[0]["ledger_line"] == want_line
                  and arm[0]["receipt"], "H16", f"{lk}/{rk} seal: {sc}")
            raw = Path(ws.receipts).read_bytes()
            check(raw.startswith(rv or b"") and raw.count(b"\n") == (2 if rv else 1), "H16",
                  f"{lk}/{rk}: receipts bytes {raw!r}")
            ent = {e[0]: e[1] for e in P.read_ledger(ws.ledger)}
            rd = P.read_receipts(ws.receipts)
            check(list(rd) == [(want_line, ent[want_line])] and rcp[0]["ledger_line"] == want_line,
                  "H16", f"{lk}/{rk}: receipt {rd} does not match ledger line {want_line} {ent}")
            sc_res[(lk, rk)] = (sc["class"], arm[0]["ledger_line"], arm[0]["receipt"])
        rows = {rk: v for (l2, rk), v in sc_res.items() if l2 == lk}
        check(rows["r_hdr"] == rows["r_zero"] == rows["r_missing"], "H16", f"{lk}: {rows}")
    out["seal"] = {f"{a}/{b}": v[:2] for (a, b), v in sc_res.items()}
    # ---- 4. Chapter 13: receipts header-only = 0-byte (missing differs: B133); header + receipts = receipts
    R = G._release_records()
    recs = [R["E1"], R["E2"], R["F"], R["A"], R["B"]]
    lines = [json.dumps(r) for r in recs]
    c13 = {}
    for tag in ("sealed", "r_hdr_sealed", "both_hdr_sealed", "r_missing", "r_zero", "r_hdr"):
        d = G.c13_dir(f"h16_{tag}", [(G.V1, "v1"), (G.V2, "v2")], recs, seal=(tag == "sealed"))
        rp = d / "predictions" / "sealed_pools.receipts.jsonl"
        lp = d / "predictions" / "sealed_pools.jsonl"
        if tag == "r_zero":
            rp.write_bytes(b"")
        elif tag in ("r_hdr", "r_hdr_sealed", "both_hdr_sealed"):
            rp.write_bytes(_good + b"\n")
        if tag == "r_hdr_sealed":
            G.write_receipts(d, [(i, x, r.get("generated_at_utc")) for i, (x, r) in enumerate(zip(lines, recs), 1)])
        if tag == "both_hdr_sealed":
            lp.write_bytes(_good + b"\n" + lp.read_bytes())
            G.write_receipts(d, [(i, x, r.get("generated_at_utc")) for i, (x, r) in enumerate(zip(lines, recs), 2)])
        r0 = rp.read_bytes() if rp.exists() else None
        _diag, grades, _ = G.run_c13(d)
        check((rp.read_bytes() if rp.exists() else None) == r0, "H16", f"c13 {tag}: receipts file changed")
        c13[tag] = _norm_grades(grades)
    # refit s538a: since B133 (34caccf) a MISSING receipts file beside ledger lines is seal damage
    # (pool_contract._read_seal_files, RECEIPTS_FILE_LOST), while a 0-byte one is not. A header-only
    # receipts file is the empty state (A1), so it is compared with the 0-byte file only; the missing
    # case is kept as B133 grades it and must differ from both
    check(c13["r_hdr"] == c13["r_zero"], "H16",
          f"c13 unreceipted: header-only != 0-byte\n{c13['r_hdr']}\n{c13['r_zero']}")
    check(c13["r_missing"] != c13["r_zero"]
          and any(g["state"] == "ERROR_SEAL_DAMAGED" for g in c13["r_missing"])
          and not any(g["state"] == "ERROR_SEAL_DAMAGED" for g in c13["r_hdr"]), "H16",
          f"c13 unreceipted: B133's lost-receipts case\n{c13['r_missing']}")
    check(c13["r_hdr_sealed"] == c13["sealed"], "H16",
          f"c13 receipts after a header differ\n{c13['r_hdr_sealed']}\n{c13['sealed']}")
    check(c13["sealed"] != c13["r_missing"], "H16", "fixture: receipts change nothing (the test is blind)")
    for a, b in zip(c13["sealed"], c13["both_hdr_sealed"]):
        check((a.get("ledger_line") is None and b.get("ledger_line") is None)
              or b.get("ledger_line") == a["ledger_line"] + 1, "H16", f"both headers: line {a} {b}")
        for k in ("state", "line_sha256", "record_sha256", "arm_id", "first_for_key"):
            check(a.get(k) == b.get(k), "H16", f"both headers {k}: {a.get(k)} vs {b.get(k)}")
    out["c13_states"] = {k: [g["state"] for g in v] for k, v in c13.items()}
    # ---- 5. the loop end to end from header-only ledger and receipts / header-only receipts only
    for tag, lh in (("both", _good + b"\n"), ("receipts_only", None)):
        f, lp, c1, c2 = _lane_a_flow(f"h16_loop_{tag}", lh, _good + b"\n")
        for ct, (rc, cy) in (("c1", c1), ("c2", c2)):
            check(rc == 0 and cy and cy["state"] == "COMPLETE", "H16",
                  f"loop {tag} {ct}: {rc} {cy and (cy['state'], cy.get('reason'), cy.get('detail'))}")
        rp = f["led"] / "sealed_pools.receipts.jsonl"
        check(rp.read_bytes().startswith(_good + b"\n"), "H16", f"loop {tag}: receipts header not kept")
        ent = {e[0]: e[1] for e in P.read_ledger(lp)}
        rd = P.read_receipts(rp)
        check(rd and all(ent.get(ln) == ls for ln, ls in rd), "H16", f"loop {tag}: receipts {rd} vs ledger {ent}")
        dg = c2[1]["due_grade"]
        check(dg["state"] in ("GRADED_HIT", "GRADED_MISS") and dg["ledger_line"] == (2 if lh else 1),
              "H16", f"loop {tag}: counted {dg}")
        out[f"loop_{tag}"] = (c1[1]["due_grade"]["state"], dg["state"], dg["ledger_line"])
    return out



# ---------------------------------------------------------------- H17, H18 (attack s462a A01, A06) --
_PREFIX = b'{"format_version":1,"created_by":"outcome-known-setup","created_utc":"'
_SUFFIX = b'"}'


def _oracle(line):
    """Independent reading of the approved template (owner 2026-12-19 8:54 PM (a)): the fixed
    prefix and suffix, a strict strptime time, and a zero-padded re-render equal to the bytes."""
    from datetime import datetime
    if not isinstance(line, bytes) or not (line.startswith(_PREFIX) and line.endswith(_SUFFIX)):
        return False
    t = line[len(_PREFIX):-len(_SUFFIX)]
    try:
        s = t.decode("ascii")
        d = datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
    except (UnicodeDecodeError, ValueError):
        return False
    return s == (f"{d.year:04d}-{d.month:02d}-{d.day:02d}T{d.hour:02d}:{d.minute:02d}:"
                 f"{d.second:02d}Z")


def test_H17_matcher_exhaustive_vs_oracle():
    """Attack s462a A01 (owner 2026-12-20, on the 9:12 AM check-in: A01 and A06 into the package). Every
    single-byte substitution, insertion and deletion of an approved header, and a sweep of months
    00-13 x days 00-39 x six time edge values x seven years, is accepted by is_setup_header exactly
    when the independent oracle accepts it. Pins the template's fixed bytes (s462a F1: X15-X18)."""
    P = PC()
    good = H()
    cands = []
    for i in range(len(good) + 1):
        for v in range(256):
            bv = bytes([v])
            if i < len(good):
                cands.append(good[:i] + bv + good[i + 1:])       # substitution
            cands.append(good[:i] + bv + good[i:])               # insertion
        if i < len(good):
            cands.append(good[:i] + good[i + 1:])                # deletion
    for y in (b"0000", b"0001", b"1900", b"2000", b"2024", b"2026", b"9999"):
        for mo in range(0, 14):
            for dd in range(0, 40):
                for hms in (b"00:00:00", b"23:59:59", b"24:00:00", b"23:60:00", b"23:59:60",
                            b"99:99:99"):
                    cands.append(H(y + b"-%02d-%02dT" % (mo, dd) + hms + b"Z"))
    wrong = [(c, g, w) for c in cands for g, w in [(P.is_setup_header(c), _oracle(c))] if g != w]
    check(not wrong, "H17", f"{len(wrong)} disagreements with the oracle, first {wrong[:3]!r}")
    return {"candidates": len(cands), "accepted_by_both": sum(1 for c in cands if _oracle(c))}


def _dir_snap(ws):
    d = Path(ws.ledger_dir)
    return {p.name: (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in sorted(d.iterdir())}


def test_H18_header_only_grades_or_known_log():
    """Attack s462a A06. Rulings (b) and A1 name the ledger and the receipts file only. A header-only
    grades file is 'anything else' and stays refused STREAM_UNBOUND_LEDGER, files unchanged, with
    the ledger and receipts missing or header-only (s462a F2: X1). A header-only known log binds,
    as before B183 (the known log was already outside the refusal)."""
    W = WL()
    res = {}
    for gk, want in (("grades_hdr", "STREAM_UNBOUND_LEDGER"), ("known_hdr", "bound")):
        for lk, lv in (("ledger_missing", None), ("both_hdr", H() + b"\n")):
            ws = _ws(scratch(f"h18_{gk}_{lk}"))
            if lv is not None:
                write(ws.ledger, lv)
                write(ws.receipts, lv)
            write(ws.grades if gk == "grades_hdr" else ws.known_log, H() + b"\n")
            before = _dir_snap(ws)
            r = _bind(W, ws)
            check(_dir_snap(ws) == before, "H18", f"{gk}/{lk}: bind_stream changed a file")
            check(r[0] == want, "H18", f"{gk}/{lk}: {r}, want {want}")
            res[f"{gk}/{lk}"] = r[0]
    return res

GATES = [test_H01_matcher_accepts_template, test_H02_matcher_refuses_near_misses,
         test_H03_header_only_reads_as_empty, test_H04_line_numbers_kept, test_H05_read_as_today,
         test_H06_header_not_on_line_1, test_H07_damaged_header_read_as_today,
         test_H08_append_sealed_names_line_2, test_H09_header_only_predicate,
         test_H10_c13_header_only_is_empty, test_H11_c13_header_plus_records,
         test_H12_bind_stream_header_only_is_empty, test_H13_preseal_and_seal_class,
         test_H14_loop_two_cycles_from_header_only, test_H15_loop_refuses_damaged_header,
         test_H16_receipts_header_only_is_empty, test_H17_matcher_exhaustive_vs_oracle,
         test_H18_header_only_grades_or_known_log]


# ================================================================== MUTANTS ==============
# id: (file, [(old, new), ...], credited gates, guard)
MUTANTS = {
    "MB1": ("pool_contract.py",
            [("        if lineno == 1 and is_setup_header(line):\n",
              "        if is_setup_header(line):\n")],
            ("H05", "H06"), "line 1 only"),
    "MB2": ("pool_contract.py",
            [("    if not isinstance(line, (bytes, bytearray)) or len(line) != SETUP_HEADER_LEN:\n",
              "    if not isinstance(line, (bytes, bytearray)):\n"),
             ("    m = SETUP_HEADER_RE.fullmatch(line)\n", "    m = SETUP_HEADER_RE.fullmatch(line.strip())\n")],
            ("H02", "H05", "H07"), "exact bytes (surrounding whitespace, CR tolerated)"),
    "MB3": ("pool_contract.py",
            [("        datetime(*(int(g) for g in m.groups()), tzinfo=timezone.utc)\n",
              "        pass\n")],
            ("H02", "H05"), "time is a valid UTC time"),
    "MB4": ("pool_contract.py",
            [("    if not isinstance(line, (bytes, bytearray)) or len(line) != SETUP_HEADER_LEN:\n",
              "    if not isinstance(line, (bytes, bytearray)):\n"),
             ("([0-9]{2})Z\"\\}')", "([0-9]{2})(?:\\.[0-9]{1,6})?Z\"\\}')")],
            ("H02", "H05"), "time form (fractional seconds tolerated)"),
    "MB5": ("pool_contract.py",
            [("    closed, tail = _jsonl_closed_lines(p)\n    out = []\n",
              "    closed, tail = _jsonl_closed_lines(p)\n"
              "    if closed and is_setup_header(closed[0][1]):\n"
              "        closed = [(i, x) for i, (_n, x) in enumerate(closed[1:], 1)]\n"
              "        tail = (tail[0] - 1, tail[1]) if tail else None\n"
              "    out = []\n")],
            ("H04", "H05", "H08", "H11", "H13", "H14"), "physical line numbers kept"),
    "MB6": ("agents/watcher_loop.py",
            [("            if os.path.isfile(p) and os.path.getsize(p) > 0\n"
              "            and not (p in (ws.ledger, ws.receipts) and PC.ledger_is_header_only(p))]\n",
              "            if os.path.isfile(p) and os.path.getsize(p) > 0]\n")],
            ("H12", "H14", "H16"), "the loop's empty test (header-only binds as empty)"),
    "MB7": ("pool_contract.py",
            [("        if not p.is_file() or p.stat().st_size != SETUP_HEADER_LEN + 1:\n",
              "        if not p.is_file():\n"),
             ("    return raw.endswith(b\"\\n\") and raw.count(b\"\\n\") == 1 and is_setup_header(raw[:-1])\n",
              "    return is_setup_header(raw.split(b\"\\n\")[0])\n")],
            ("H09", "H12", "H15"), "the loop's empty test (header plus anything is not empty)"),
    "MB8": ("pool_contract.py",
            [("        n0 = _count_lines(lp)\n",
              "        n0 = _count_lines(lp) - (1 if ledger_is_header_only(lp) else 0)\n")],
            ("H08", "H14"), "receipts name physical lines (append path)"),
    "MB9": ("agents/watcher_loop.py",
            [("            and not (p in (ws.ledger, ws.receipts) and PC.ledger_is_header_only(p))]\n",
              "            and not (p == ws.ledger and PC.ledger_is_header_only(p))]\n")],
            ("H12", "H16"), "A1: a header-only receipts file is the empty state (receipts in the predicate)"),
    # s538a refit: s462a's mutants X15-X18 and X1, which only s462a's A01 and A06 (H17, H18) kill
    "MB10": ("pool_contract.py",
             [("    rb'\\{\"format_version\":1,", "    rb'.\"format_version\":1,")],
             ("H17",), "template fixed bytes: the opening brace (s462a X15)"),
    "MB11": ("pool_contract.py",
             [("    rb'\"created_utc\":\"(", "    rb'\"created_utc\".\"(")],
             ("H17",), "template fixed bytes: the colon before the time (s462a X16)"),
    "MB12": ("pool_contract.py",
             [("-([0-9]{2})T([0-9]{2})", "-([0-9]{2})[T_]([0-9]{2})")],
             ("H17",), "template fixed bytes: the T of the time (s462a X17)"),
    "MB13": ("pool_contract.py",
             [("\"created_by\":\"outcome-known-setup\",'", "\"created_by\":\"outcome.known-setup\",'")],
             ("H17",), "template fixed bytes: the hyphen in created_by (s462a X18)"),
    "MB14": ("agents/watcher_loop.py",
             [("            and not (p in (ws.ledger, ws.receipts) and PC.ledger_is_header_only(p))]\n",
               "            and not (p in (ws.ledger, ws.receipts, ws.grades) and PC.ledger_is_header_only(p))]\n")],
             ("H18",), "a header-only grades file stays refused (s462a X1)"),
}


def _copy_tree(dst):
    """This tree's files (no .git, no data/) into dst: a real copy, never hard links."""
    dst.mkdir(parents=True)
    skip = {".git", "data", "__pycache__"}
    for p in REPO.iterdir():
        if p.name in skip:
            continue
        if p.is_dir() and not p.is_symlink():
            shutil.copytree(p, dst / p.name, symlinks=True,
                            ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(p, dst / p.name, follow_symlinks=False)


def _base_file():
    p = WORK / "base_pool_contract.py"
    if not p.is_file():
        src = os.environ.get("B183_BASE_POOL_CONTRACT")
        if src:
            shutil.copy(src, p)
        else:
            p.write_text(subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_REV}:pool_contract.py"],
                                        capture_output=True, text=True, check=True).stdout)
    return p


def _run_mutant(mid):
    rel, pairs, gates, guard = MUTANTS[mid]
    root = WORK / f"mut_{mid}"
    if root.exists():
        shutil.rmtree(root)
    code = root / "code"
    _copy_tree(code)
    f = code / rel
    src = f.read_text(encoding="utf-8")
    hits = 0
    for old, new in pairs:
        if src.count(old) == 1:
            hits += 1
            src = src.replace(old, new, 1)
    f.unlink()
    f.write_text(src, encoding="utf-8")
    if hits != len(pairs):
        return mid, guard, "NOT APPLIED", f"{hits}/{len(pairs)} replacements found", gates
    env = dict(os.environ, B183_SELFTEST_DIR=str(root / "work"), B183_BASE_POOL_CONTRACT=str(_base_file()),
               CUDA_VISIBLE_DEVICES="")
    env.pop("GRADING_SELFTEST_DIR", None)
    env.pop("WL_SELFTEST_DIR", None)
    p = subprocess.run([PY, "-u", str(code / "tests" / Path(THIS).name)], capture_output=True,
                       text=True, env=env, timeout=3600, cwd=str(code))
    (root / "stdout.log").write_text(p.stdout + "\n--- stderr\n" + p.stderr)
    line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT_JSON ")), None)
    if line is None:
        return mid, guard, "ERROR", p.stderr[-300:], gates
    res = json.loads(line[len("RESULT_JSON "):])
    failed = {gid: err for gid, status, err in res["status"] if status == "FAIL"}
    killed_by = [g for g in gates if g in failed and f"[{g}]" in failed[g]]
    verdict = "KILLED" if killed_by else ("FAILED OTHERWISE" if failed else "SURVIVED")
    return mid, guard, verdict, {"killed_by": killed_by, "failed": sorted(failed)}, gates


def run_mutants(only=None):
    WORK.mkdir(parents=True, exist_ok=True)
    _base_file()
    ids = [m for m in MUTANTS if not only or m in only]
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(ids))) as ex:
        for r in ex.map(_run_mutant, ids):
            rows.append(r)
            print(f"{r[0]} {r[2]:16s} {r[1]} | credited {','.join(r[4])} | {r[3]}", flush=True)
    (WORK / "mutants.json").write_text(json.dumps(rows, indent=2, default=str))
    n_k = sum(r[2] == "KILLED" for r in rows)
    print(f"MUTANTS {n_k}/{len(rows)} killed; outputs {WORK}", flush=True)
    return 0 if n_k == len(rows) else 1


# ================================================================== main =================
def _gid(fn):
    return fn.__name__.split("_")[1]


def main(argv):
    WORK.mkdir(parents=True, exist_ok=True)
    if "--mutants" in argv:
        i = argv.index("--mutants")
        only = argv[i + 1].split(",") if i + 1 < len(argv) and argv[i + 1].startswith("MB") else None
        return run_mutants(only)
    sel = GATES
    if "--only" in argv:
        pfx = argv[argv.index("--only") + 1].upper()
        sel = [g for g in GATES if _gid(g).startswith(pfx)]
    results = []
    for fn in sel:
        t = time.time()
        try:
            detail = fn()
            r = {"gate": _gid(fn), "status": "PASS", "detail": detail}
        except Exception as e:  # noqa: BLE001 - a crash is a result the gate reports
            r = {"gate": _gid(fn), "status": "FAIL", "error": f"{type(e).__name__}: {e}",
                 "tb": traceback.format_exc()}
        r["seconds"] = round(time.time() - t, 2)
        results.append(r)
        line = f"{r['status']:4s} {fn.__name__:44s} {r['seconds']:7.2f}s"
        if r["status"] == "FAIL":
            line += f"  {r['error'][:600]}"
        print(line, flush=True)
    (WORK / "result.json").write_text(json.dumps({"code": str(REPO), "results": results}, indent=2, default=str))
    print("RESULT_JSON " + json.dumps({"status": [(r["gate"], r["status"], r.get("error", "")[:400])
                                                  for r in results]}), flush=True)
    n_fail = sum(r["status"] == "FAIL" for r in results)
    print(f"{len(results) - n_fail} passed, {n_fail} failed; outputs {WORK}", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
