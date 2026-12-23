"""[B149 attack s472a] gates added by the attack round on the B149 guard (`_b149_long_int_fault`,
meta_prediction_optimizer_anti_overfit.py). CPU only; every fixture is synthetic, under pytest's tmp_path.
Nothing here measures hit rate.

Two kinds of gate:
- plain gates: pass on the package; each kills a mutant the shipped tests leave alive (ATTACK_s472a.md, Own mutants).
- findings (BREAK / GAP): strict xfail on the package, so the file passes while the finding stands and goes red
  (XPASS strict) when it is fixed. S472A_STRICT=1 removes the xfail marks, so each finding shows as a plain failure.

B149_MPO=<path> runs every gate against another copy of the Step 5 file (BASE, or a mutant).
"""
import importlib.util
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MPO_PATH = Path(os.environ.get("B149_MPO") or (REPO / "meta_prediction_optimizer_anti_overfit.py"))
LIMIT = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else 0
REFUSED = "ERROR: [B149] Step 5 refused before any family ran: "
STRICT = os.environ.get("S472A_STRICT") == "1"

pytestmark = pytest.mark.skipif(not LIMIT, reason="this interpreter has no int string limit")


def finding(reason):
    """strict xfail while the finding stands; a plain gate under S472A_STRICT=1"""
    return (lambda f: f) if STRICT else pytest.mark.xfail(strict=True, reason=reason)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MPO = _load(MPO_PATH, "b149_attack_mpo_under_test")


def _rows(n=20):
    r = random.Random(11)
    return [{"seed": i, "features": {"f1": r.random(), "f2": r.random(), "holdout_quality": r.random()}}
            for i in range(n)]


def _with(token, at=3, key="note", n=20):
    """JSON text of n rows; row `at` carries the raw `token` as top-level field `key`"""
    rows = _rows(n)
    rows[at][key] = "__S472A__"
    return json.dumps(rows).replace('"__S472A__"', token)


def _fault(tmp_path, text, name="s.json"):
    p = tmp_path / name
    p.write_bytes(text.encode() if isinstance(text, str) else text)
    return MPO._b149_long_int_fault(str(p))


LONG_STRING = '"' + "9" * (LIMIT + 1) + '"'
DEEP = "[" * 3000 + "]" * 3000   # deeper than json's recursion limit; ijson (every backend) streams it


# ------------------------------------------------------------------ plain gates (kill surviving mutants)
@pytest.mark.parametrize("chunk", [97, 4096, 1 << 22])
@pytest.mark.parametrize("at", [0, 1, 5])
def test_a1_byte_offset_is_the_first_digit_of_the_run(tmp_path, monkeypatch, chunk, at):
    """the offset the message names is exact, whether the run starts mid-read, spans whole-digit reads or not"""
    monkeypatch.setattr(MPO, "B149_CHUNK_BYTES", chunk)
    text = _with("7" * (LIMIT + 1), at=at)
    msg = _fault(tmp_path, text)
    assert msg and f"at byte offset {text.index('7' * 100):,}" in msg and f"first digit run at byte offset " \
        f"{text.index('7' * 100):,}" in msg, msg


@pytest.mark.parametrize("chunk", [97, 1 << 22])
def test_a8_offset_skips_earlier_runs_at_the_limit(tmp_path, monkeypatch, chunk):
    """runs of exactly `limit` digits (one signed) before the long one are not the run the message points at"""
    monkeypatch.setattr(MPO, "B149_CHUNK_BYTES", chunk)
    rows = _rows(6)
    rows[1]["note"], rows[2]["note"], rows[4]["note"] = "__A__", "__B__", "__C__"
    text = (json.dumps(rows).replace('"__A__"', "-" + "5" * LIMIT).replace('"__B__"', "6" * LIMIT)
            .replace('"__C__"', "7" * (LIMIT + 1)))
    msg = _fault(tmp_path, text)
    assert msg and f"at byte offset {text.index('7' * 50):,}" in msg and "row 4, field 'note'" in msg, msg


def test_a2_long_integer_beside_deep_nesting_is_refused_without_a_traceback(tmp_path):
    """the confirming json pass hits RecursionError; the guard still refuses cleanly (a message, not an exception)"""
    msg = _fault(tmp_path, _with('{"n": %s, "deep": %s}' % ("7" * (LIMIT + 1), DEEP)))
    assert msg and "cannot be read as JSON (RecursionError" in msg, msg


def test_a3_first_location_in_document_order_across_rows(tmp_path):
    """two long integers in different rows: the message names the earlier one"""
    rows = _rows(10)
    rows[2]["note"] = "__A__"
    rows[8]["features"]["f2"] = "__B__"
    text = json.dumps(rows).replace('"__A__"', "1" * (LIMIT + 1)).replace('"__B__"', "2" * (LIMIT + 5))
    msg = _fault(tmp_path, text)
    assert msg and "row 2, field 'note'" in msg and "2 integer token(s)" in msg, msg
    assert f"'note': {'1' * 12}... ({LIMIT + 1:,} digits)" in msg, msg   # the first 12 characters of the token


def test_a7_duplicate_key_count_includes_the_replaced_token(tmp_path):
    """a long integer under a key a later value replaces is still counted (ijson would still convert it)"""
    msg = _fault(tmp_path, '[{"features": {"a": %s, "a": 1}}]' % ("7" * (LIMIT + 1)))
    assert msg and "holds 1 integer token(s)" in msg and "duplicate key" in msg, msg


def test_a4_list_positions_are_located(tmp_path):
    msg = _fault(tmp_path, _with("[0, [1, %s]]" % ("7" * (LIMIT + 1)), at=4))
    assert msg and "row 4, field 'note[1][1]'" in msg, msg


def _step5_env(tmp_path, no_ijson, **extra):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("S88_", "TFM_")) and k != "PYTHONINTMAXSTRDIGITS"}
    path = [str(REPO)]
    if no_ijson:
        stub = tmp_path / "_no_ijson"
        stub.mkdir(exist_ok=True)
        (stub / "ijson.py").write_text("raise ImportError('ijson hidden for the s472a no-ijson gates')\n")
        path.insert(0, str(stub))
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(path), PYTHONDONTWRITEBYTECODE="1", **extra)
    return env


def _step5(tmp_path, text, no_ijson, **extra):
    d = tmp_path / "run"
    d.mkdir()
    (d / "survivors_with_scores.json").write_text(text)
    (d / "train_history.json").write_text("[1, 2, 3]")
    (d / "holdout_history.json").write_text("[0]")
    return subprocess.run([sys.executable, "-B", str(MPO_PATH), "--survivors", "survivors_with_scores.json",
                           "--lottery-data", "train_history.json", "--trials", "1", "--model-type", "xgboost",
                           "--output-dir", "models/reinforcement"], cwd=str(d), env=_step5_env(tmp_path, no_ijson, **extra),
                          capture_output=True, text=True, timeout=600)


@pytest.mark.parametrize("no_ijson", [False, True], ids=["ijson", "no_ijson"])
def test_a5_env_limit_is_honoured_end_to_end(tmp_path, no_ijson):
    """PYTHONINTMAXSTRDIGITS=640 (the smallest the interpreter accepts): a 641-digit integer kills ijson's C backend
    (rc -11 at BASE); the guard reads the same limit and refuses it, exit 1, on both paths alike"""
    p = _step5(tmp_path, _with("7" * 641, key="f9", at=4), no_ijson, PYTHONINTMAXSTRDIGITS="640")
    assert p.returncode == 1, (p.returncode, p.stderr[-2000:])
    line, = [l for l in p.stderr.splitlines() if l.startswith(REFUSED)]
    assert "limit of 640 digits" in line and "row 4, field 'f9'" in line and "Traceback" not in p.stderr, line


# ------------------------------------------------------------------ findings (strict xfail on the package)
@finding("BREAK F1: ijson reads this file (BASE ijson path trains, rc 0); the guard's json pass hits RecursionError "
         "on the deep value and refuses the file for a long digit run that is only inside a string")
def test_f1_long_digit_string_beside_deep_nesting_is_not_refused(tmp_path):
    assert _fault(tmp_path, _with('{"s": %s, "deep": %s}' % (LONG_STRING, DEEP))) is None


def test_f2_refusal_message_does_not_claim_an_integer_when_the_run_is_in_a_string(tmp_path):
    """[F2 fixed, s481a; was strict xfail] a file json cannot read whose only long run is in a string: refused,
    without the integer-crash wording"""
    msg = _fault(tmp_path, _with(LONG_STRING)[:-1])   # cut the closing bracket: not JSON
    assert msg is None or "crashes on such an integer" not in msg, msg
    assert msg is not None and "cannot be read as JSON" in msg and "no integer token" in msg, msg


def test_f3_scan_of_an_endless_non_regular_file_returns(tmp_path):
    if not os.path.exists("/dev/zero"):
        pytest.skip("no /dev/zero")
    code = ("import sys; sys.path.insert(0, sys.argv[2]); import importlib.util as u\n"
            "s = u.spec_from_file_location('m', sys.argv[1]); m = u.module_from_spec(s); s.loader.exec_module(m)\n"
            "print('RESULT', m._b149_long_int_fault('/dev/zero'))\n")
    try:
        p = subprocess.run([sys.executable, "-c", code, str(MPO_PATH), str(REPO)], capture_output=True, text=True,
                           timeout=60, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    except subprocess.TimeoutExpired:
        pytest.fail("the B149 scan of /dev/zero did not return within 60 s")
    assert "RESULT" in p.stdout, p.stderr[-2000:]
    assert "is not a regular file" in p.stdout, p.stdout[-2000:]   # [F3 fixed, s481a; was strict xfail]


def _long_exponent_target_run(tmp_path, no_ijson):
    rows = _rows(60)
    rows[4]["features"]["holdout_quality"] = "__E__"
    return _step5(tmp_path, json.dumps(rows).replace('"__E__"', "1e" + "7" * 30), no_ijson)


def test_a6_long_exponent_target_plain_json_path_is_refused_by_b136(tmp_path):
    """the reference verdict for F4: json reads 1e<30 digits> as inf, and B136 refuses an infinite target, exit 1"""
    p = _long_exponent_target_run(tmp_path, True)
    assert p.returncode == 1 and "Traceback" not in p.stderr and "1 NaN/Infinity" in p.stderr, p.stderr[-2000:]


@finding("GAP F4 (pre-existing, outside B149's integer-token scope): a number with a long exponent (30 digits) makes "
         "ijson raise decimal.InvalidOperation, which no handler catches (it is not a ValueError): the ijson path ends "
         "in a traceback, rc 1, where the plain-json path refuses with B136's message (gate a6)")
def test_f4_long_exponent_in_the_target_ijson_path_is_refused_like_plain_json(tmp_path):
    p = _long_exponent_target_run(tmp_path, False)
    assert p.returncode == 1 and "Traceback" not in p.stderr and "1 NaN/Infinity" in p.stderr, \
        (p.returncode, p.stderr[-2000:])
