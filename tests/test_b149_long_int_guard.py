"""[B149 s461a] Step 5 refuses, before any read of the scored file, an integer token longer than the interpreter's
int string limit (sys.get_int_max_str_digits(); 4,300 on VM101), which kills ijson's yajl2_c backend (segfault,
rc -11, no message; row B149, attack s346a F2). Exit 1, one line naming the location, on both read paths (ijson
present, ijson hidden). No change for a file without such a token: same exits, same messages, same model bytes.

B149_MPO=<path> runs every gate against another copy of the Step 5 file (BASE, or a mutant). CPU only, synthetic
files under pytest's tmp_path. Nothing here measures hit rate.
"""
import hashlib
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
BASE_SHA = "53e19fc774968e7b22d2963c0729bf22d156ee5a"   # main before B149
LIMIT = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else 0
REFUSED = "ERROR: [B149] Step 5 refused before any family ran: "

pytestmark = pytest.mark.skipif(not LIMIT, reason="this interpreter has no int string limit")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MPO = _load(MPO_PATH, "b149_mpo_under_test")


def _row(i, r, **extra):
    f = {"f1": r.random(), "f2": r.random(), "f3": r.randint(0, 9), "holdout_quality": r.random()}
    f.update(extra.pop("features", {}))
    return {"seed": i, "features": f, **extra}


def _file(n=60, at=None, token=None, where="features", key="f9"):
    """JSON text of n synthetic rows; row `at` carries the raw `token` (spliced in, not via json.dumps) at `where`."""
    r = random.Random(7)
    rows = [_row(i, r) for i in range(n)]
    if at is None:
        return json.dumps(rows)
    marker = "__B149_TOKEN__"
    if where == "features":
        rows[at]["features"][key] = marker
    else:
        rows[at][key] = marker
    return json.dumps(rows).replace(json.dumps(marker), token)


# ------------------------------------------------------------------ the helper (unit gates)
def _fault(tmp_path, text, name="s.json"):
    p = tmp_path / name
    p.write_text(text)
    return MPO._b149_long_int_fault(str(p))


def test_u1_at_the_limit_passes_one_over_is_refused_with_its_location(tmp_path):
    assert _fault(tmp_path, _file(at=3, token="7" * LIMIT)) is None
    assert _fault(tmp_path, _file(at=3, token="-" + "7" * LIMIT)) is None   # the sign is not a digit
    msg = _fault(tmp_path, _file(at=3, token="7" * (LIMIT + 1)))
    assert msg and "row 3, field 'features.f9'" in msg and f"({LIMIT + 1:,} digits)" in msg, msg
    assert f"limit of {LIMIT:,} digits" in msg and "B149" in msg and "1 integer token(s)" in msg
    msg = _fault(tmp_path, _file(at=5, token="-" + "7" * (LIMIT + 1)))
    assert msg and "row 5, field 'features.f9'" in msg and "-7777" in msg, msg


@pytest.mark.parametrize("where, key, path", [("top", "holdout_quality", "holdout_quality"),
                                              ("features", "holdout_quality", "features.holdout_quality"),
                                              ("top", "extra", "extra")])
def test_u2_target_and_top_level_fields_are_located(tmp_path, where, key, path):
    msg = _fault(tmp_path, _file(at=0, token="9" * (LIMIT + 50), where=where, key=key))
    assert msg and f"row 0, field '{path}'" in msg, msg


def test_u3_nested_and_counted(tmp_path):
    big = "8" * (LIMIT + 1)
    msg = _fault(tmp_path, _file(at=7, token=f"[1, {{\"x\": {big}}}, {big}]"))
    assert msg and "row 7, field 'features.f9[1].x'" in msg and "2 integer token(s)" in msg, msg
    assert _fault(tmp_path, big).count("the top-level value") == 1


@pytest.mark.parametrize("token", ['"' + "7" * 9000 + '"', "7" * 9000 + ".5", "7" * 9000 + "e2", "0." + "7" * 9000,
                                   "-" + "7" * 9000 + "E-3"], ids=["string", "fraction", "exponent", "decimal",
                                                                    "neg_exp"])
def test_u4_a_long_run_that_is_not_an_integer_token_passes(tmp_path, token):
    """Not an integer token: ijson reads it (gate r3 runs Step 5 on such a file); no refusal."""
    assert _fault(tmp_path, _file(at=2, token=token)) is None


def test_u5_a_run_across_reads_is_found(tmp_path, monkeypatch):
    monkeypatch.setattr(MPO, "B149_CHUNK_BYTES", 97)
    for at in range(0, 6):   # the token starts at a different offset in each chunk
        assert _fault(tmp_path, _file(n=8, at=at, token="7" * (LIMIT + 1))), at
        assert _fault(tmp_path, _file(n=8, at=at, token="7" * LIMIT)) is None, at
    assert _fault(tmp_path, "7" * (LIMIT + 1))     # one bare run, many whole-digit reads
    assert _fault(tmp_path, "7" * LIMIT) is None


def test_u6_no_file_or_no_limit_leaves_it_to_the_checks_after(tmp_path, monkeypatch):
    assert MPO._b149_long_int_fault(str(tmp_path / "absent.json")) is None
    p = tmp_path / "s.json"
    p.write_text(_file(at=0, token="7" * (LIMIT + 1)))
    monkeypatch.setattr(sys, "get_int_max_str_digits", lambda: 0)
    assert MPO._b149_long_int_fault(str(p)) is None


def test_u7_the_interpreter_limit_is_the_one_used(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "get_int_max_str_digits", lambda: 100)
    assert _fault(tmp_path, _file(at=1, token="7" * 100)) is None
    msg = _fault(tmp_path, _file(at=1, token="7" * 101))
    assert msg and "limit of 100 digits" in msg, msg


def test_u8_damaged_file_with_a_long_run_is_refused_by_offset(tmp_path):
    text = _file(at=1, token="7" * (LIMIT + 1))
    msg = _fault(tmp_path, text[: text.index("7" * 50) + LIMIT + 10])   # cut just after the run: not JSON
    assert msg and "cannot be read as JSON" in msg and "byte offset" in msg, msg
    msg = _fault(tmp_path, '[{"features": {"a": ' + "7" * (LIMIT + 1) + ', "a": 1}}]')   # duplicate key
    assert msg and "duplicate key" in msg, msg


def test_u9_confirm_pass_keeps_the_exact_limit(tmp_path):
    """A long string sends the file to the confirming json pass; there, integers of exactly `limit` digits (signed
    or not) still pass, and one more digit is refused (the sign is not counted)."""
    s = '"' + "9" * 9000 + '"'
    ok = f"[1, {s}, {'7' * LIMIT}, -{'7' * LIMIT}]"
    assert _fault(tmp_path, _file(at=1, token=ok)) is None
    msg = _fault(tmp_path, _file(at=1, token=f"[{s}, -{'7' * (LIMIT + 1)}]"))
    assert msg and "row 1, field 'features.f9[1]'" in msg, msg


# ------------------------------------------------------------------ real Step 5 (subprocess), both read paths
def _inputs(d: Path, text):
    (d / "survivors_with_scores.json").write_text(text)
    (d / "train_history.json").write_text("[1, 2, 3]")
    (d / "holdout_history.json").write_text("[0]")


def _env(tmp_path, no_ijson):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("S88_", "TFM_"))}
    path = [str(REPO)]
    if no_ijson:
        stub = tmp_path / "_no_ijson"
        stub.mkdir(exist_ok=True)
        (stub / "ijson.py").write_text("raise ImportError('ijson hidden for the B149 no-ijson gates')\n")
        path.insert(0, str(stub))
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(path), PYTHONDONTWRITEBYTECODE="1")
    return env


def _step5(d, env, *args, mpo=None):
    return subprocess.run([sys.executable, "-B", str(mpo or MPO_PATH), "--survivors", "survivors_with_scores.json",
                           "--lottery-data", "train_history.json", "--trials", "1",
                           "--output-dir", "models/reinforcement", *args],
                          cwd=str(d), env=env, capture_output=True, text=True, timeout=600)


MODES = [["--model-type", "xgboost"], ["--compare-models"]]
PATHS = [False, True]


@pytest.mark.parametrize("no_ijson", PATHS, ids=["ijson", "no_ijson"])
@pytest.mark.parametrize("mode", MODES, ids=["single", "compare"])
@pytest.mark.parametrize("where, key", [("features", "f9"), ("features", "holdout_quality")], ids=["feature", "target"])
def test_r1_long_integer_exits_1_with_one_line_before_any_family(tmp_path, no_ijson, mode, where, key):
    d = tmp_path / "run"
    d.mkdir()
    _inputs(d, _file(at=4, token="7" * (LIMIT + 1), where=where, key=key))
    p = _step5(d, _env(tmp_path, no_ijson), *mode)
    out = p.stdout + p.stderr
    assert p.returncode == 1, (p.returncode, out[-2000:])
    line, = [l for l in p.stderr.splitlines() if l.startswith(REFUSED)]
    assert f"row 4, field 'features.{key}'" in line and f"({LIMIT + 1:,} digits)" in line, line
    assert "Traceback" not in out and "[B136]" not in out and "[item 4]" not in out, out[-2000:]
    assert "Mode:" not in out and not (d / "models").exists() and not (d / "diagnostics_outputs").exists()


@pytest.mark.parametrize("no_ijson", PATHS, ids=["ijson", "no_ijson"])
def test_r2_step2_apply_on_is_refused_by_b149_first(tmp_path, no_ijson):
    """the earliest reads of the scored file (row stamps, then the item 4 checks) come after the guard"""
    d = tmp_path / "run"
    d.mkdir()
    _inputs(d, _file(at=0, token="7" * (LIMIT + 1)))
    p = _step5(d, _env(tmp_path, no_ijson), "--model-type", "xgboost", "--step2-apply", "on")
    assert p.returncode == 1 and p.stderr.count(REFUSED) == 1 and "[item 4]" not in p.stderr, p.stderr[-2000:]


def _published(d: Path):
    """the canonical model bytes, and the meta with run times, durations and run ids removed"""
    rin = d / "models" / "reinforcement"
    model = hashlib.sha256((rin / "best_model.json").read_bytes()).hexdigest()
    drop = {"run_id", "timestamp", "started_at", "completed_at", "duration_seconds"}

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items() if k not in drop}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return x
    return model, clean(json.loads((rin / "best_model.meta.json").read_text()))


@pytest.mark.parametrize("no_ijson", PATHS, ids=["ijson", "no_ijson"])
@pytest.mark.parametrize("token", ['"' + "9" * 9000 + '"', "7" * 9000 + ".5", "7" * LIMIT, None],
                         ids=["long_string", "long_fraction", "at_limit", "plain"])
def test_r3_valid_file_trains_and_publishes_as_on_base(tmp_path, no_ijson, token):
    """No refusal, rc 0, and the same model bytes and meta (times aside) as the Step 5 file at BASE_SHA."""
    base = tmp_path / "mpo_base.py"
    g = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_SHA}:meta_prediction_optimizer_anti_overfit.py"],
                       capture_output=True)
    if g.returncode != 0:
        pytest.skip(f"BASE {BASE_SHA[:7]} not in this clone's history")
    base.write_bytes(g.stdout)
    text = _file(at=6, token=token, where="top", key="note") if token else _file()
    got = {}
    for name, mpo in (("base", base), ("new", MPO_PATH)):
        d = tmp_path / "run"      # the same path for both, so the recorded paths match
        if d.exists():
            subprocess.run(["rm", "-rf", str(d)], check=True)
        d.mkdir()
        _inputs(d, text)
        p = _step5(d, _env(tmp_path, no_ijson), "--model-type", "xgboost", mpo=mpo)
        assert p.returncode == 0 and "[B149]" not in p.stderr, (name, p.stderr[-2000:])
        got[name] = _published(d)
    assert got["new"] == got["base"]


@pytest.mark.parametrize("no_ijson", PATHS, ids=["ijson", "no_ijson"])
def test_r4_missing_file_message_unchanged(tmp_path, no_ijson):
    d = tmp_path / "run"
    d.mkdir()
    _inputs(d, "[]")
    (d / "survivors_with_scores.json").unlink()
    p = _step5(d, _env(tmp_path, no_ijson), "--model-type", "xgboost")
    assert p.returncode == 1 and "[B149]" not in p.stderr and "ERROR: [B136]" in p.stderr, p.stderr[-2000:]
