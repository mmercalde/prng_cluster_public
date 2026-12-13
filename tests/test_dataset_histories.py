#!/usr/bin/env python3
"""tests/test_dataset_histories.py -- the shared history builder (one-dataset repair, piece R1; s203a,
s209a, s245a, s249a).

Plan: docs/drafts/one_dataset_b2_20261210/PLAN_s199a.md section 3.1 and tests T1, T9, T10, T11.
CPU only. Synthetic draws only. No value is printed. Writes only under pytest's tmp_path.

Every gate is a function check_*(H, tmp) that takes the module under test. test_gate runs it on the
real module; test_mutant runs it on a copy of the module with one edit and it must go red.

    python3 -B -m pytest -q tests/test_dataset_histories.py
"""
import datetime
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SRC = REPO / "utils" / "dataset_histories.py"
NAMES = ("train_history.json", "holdout_history.json")
RECORD = "history_build.json"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load(path=SRC, name="dh_real"):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m                    # dataclasses look their module up here
    spec.loader.exec_module(m)
    return m


def rows(n, seed=1, start=datetime.date(2022, 1, 1)):
    """Synthetic draws, two sessions a day, after every reserved slice's dates."""
    rng = random.Random(seed)
    return [{"date": (start + datetime.timedelta(days=i // 2)).isoformat(),
             "session": ("midday", "evening")[i % 2], "draw": rng.randrange(1000)}
            for i in range(n)]


def dataset(tmp, n=187, name="v1.json", **kw):
    p = Path(tmp) / name
    r = rows(n, **kw)
    p.write_bytes(json.dumps(r).encode())
    return p, sha(p.read_bytes()), r


def out(tmp, name="run"):
    d = Path(tmp) / name
    d.mkdir()
    return d


def files(d):
    return sorted(p.name for p in Path(d).iterdir())


def refused(fn, exc, code=None):
    try:
        fn()
    except exc as e:
        assert code is None or e.code == code, f"refused with {e.code}, expected {code}"
        return str(e)
    raise AssertionError("not refused")


# ------------------------------------------------------------------------------ T1
def step1_files(tmp, ds):
    """The two files the REAL window_optimizer.run_bayesian_optimization writes for `ds`. Only the
    window search itself is faked (as tests/test_chapter1_p0_corrections.py does)."""
    import window_optimizer as WO
    import window_optimizer_integration_final as WOIF

    class Coord:
        def __init__(self, *a, **k):
            pass

        def optimize_window(self, **k):
            return {"best_config": {"window_size": 12, "offset": 0, "sessions": ["midday"],
                                    "skip_min": 0, "skip_max": 16, "forward_threshold": 0.5,
                                    "reverse_threshold": 0.5},
                    "best_result": {}, "best_score": 5.0, "all_results": [], "iterations": 1}

    d = out(tmp, "step1_cwd")
    saved = (WO.MultiGPUCoordinator, WOIF.add_window_optimizer_to_coordinator, os.getcwd())
    WO.MultiGPUCoordinator = Coord
    WOIF.add_window_optimizer_to_coordinator = lambda *a, **k: None
    try:
        os.chdir(d)
        WO.run_bayesian_optimization(lottery_file=str(ds), trials=1,
                                     output_config=str(d / "cfg.json"), seed_count=1000,
                                     prng_type="java_lcg", trse_context_file=str(d / "none.json"))
    finally:
        os.chdir(saved[2])
        WO.MultiGPUCoordinator, WOIF.add_window_optimizer_to_coordinator = saved[:2]
    return {n: (d / n).read_bytes() for n in NAMES}


def check_t1_step1_bytes(H, tmp):
    for n in (187, 188, 190):                       # 0.79 and 0.8 give other splits at each size
        t = out(tmp, f"n{n}")
        ds, s, _ = dataset(t, n)
        want = step1_files(t, ds)
        d = out(t)
        H.build_histories(str(ds), s, str(d))
        assert files(d) == sorted(NAMES + (RECORD,)), files(d)
        for name in NAMES:
            assert (d / name).read_bytes() == want[name], f"{name} differs from Step 1's at n={n}"


# ------------------------------------------------------------------------------ refusals
def check_wrong_sha(H, tmp):
    ds, s, _ = dataset(tmp)
    d = out(tmp)
    refused(lambda: H.build_histories(str(ds), "0" * 64, str(d)), H.HistoryBuildError,
            "DATASET_SHA_MISMATCH")
    assert files(d) == []


def check_refusal_keeps_old_build(H, tmp):
    """A refused build leaves the earlier build exactly as it was."""
    ds, s, _ = dataset(tmp)
    d = out(tmp)
    H.build_histories(str(ds), s, str(d))
    before = {n: (d / n).read_bytes() for n in files(d)}
    refused(lambda: H.build_histories(str(ds), "0" * 64, str(d)), H.HistoryBuildError)
    refused(lambda: H.build_histories(str(ds), s, str(d), leave_out_last=10 ** 6), H.HistoryBuildError)
    assert {n: (d / n).read_bytes() for n in files(d)} == before


def check_bad_inputs(H, tmp):
    ds, s, _ = dataset(tmp)
    d = out(tmp)
    b = H.build_histories
    refused(lambda: b("v1.json", s, str(d)), H.HistoryBuildError, "BAD_INPUT")      # not absolute
    refused(lambda: b(str(ds), s[:12], str(d)), H.HistoryBuildError, "BAD_INPUT")
    refused(lambda: b(str(ds), None, str(d)), H.HistoryBuildError, "BAD_INPUT")
    refused(lambda: b(str(ds), s, str(d / "absent")), H.HistoryBuildError, "BAD_INPUT")
    for m in (-1, True, 1.0, "3", 38, 187):         # n=187: split 149, holdout 38
        refused(lambda: b(str(ds), s, str(d), leave_out_last=m), H.HistoryBuildError, "BAD_INPUT")
    refused(lambda: b(str(ds), s, str(d), version_id="another"), H.HistoryBuildError, "BAD_INPUT")
    secret = 987654
    for name, data in (("e.json", []), ("o.json", {"a": 1}), ("k.json", rows(20) + [{"date": "x"}]),
                       ("v.json", [secret] * 20), ("t.json", None)):
        p = Path(tmp) / name
        p.write_bytes(b"[1," if data is None else json.dumps(data).encode())
        msg = refused(lambda: b(str(p), sha(p.read_bytes()), str(d)), H.HistoryBuildError, "DATASET_SHAPE")
        assert str(secret) not in msg, "a value reached the message"
    assert files(d) == []


# ------------------------------------------------------------------------------ T9
def check_t9_leave_out(H, tmp):
    ds, s, r = dataset(tmp)
    d = out(tmp)
    rec = H.build_histories(str(ds), s, str(d), leave_out_last=10)
    draws = [x["draw"] for x in r]
    assert json.loads((d / NAMES[0]).read_bytes()) == draws[:149], "split is not the full version's"
    assert json.loads((d / NAMES[1]).read_bytes()) == draws[149:177], "holdout does not end at n - M"
    assert (rec["split_index"], rec["leave_out_last"], rec["record_count"]) == (149, 10, 187)
    assert rec["label_range"] == [149, 177]
    assert H.verify_histories(str(d), s, leave_out_last=10).ok


# ------------------------------------------------------------------------------ T11
def reserve(tmp, r, ds_sha, slices):
    """A gate config that reserves `r` (synthetic), as configs/walk_forward_gate.json does."""
    from utils.gate_reservation import date_session_map_sha256
    p = Path(tmp) / "gate.json"
    p.write_text(json.dumps({
        "slices": {k: {"start": a, "end": b, "state": st, "dates": [r[a]["date"], r[b - 1]["date"]]}
                   for k, (a, b, st) in slices.items()},
        "reservation": {"dataset_path": None, "dataset_sha256": ds_sha, "record_count": len(r),
                        "date_session_map_sha256": date_session_map_sha256(r)},
        "reservation_dataset_match": "sha_or_key_prefix"}))
    return p


def check_t11_sealed(H, tmp):
    import utils.gate_reservation as GR
    ds, s, r = dataset(tmp)
    saved = GR.default_config_path
    try:
        # sealed slice over the last rows of the holdout [149, 187)
        cfg = reserve(tmp, r, s, {"B": (180, 187, "sealed")})
        GR.default_config_path = lambda: cfg
        d = out(tmp)
        refused(lambda: H.build_histories(str(ds), s, str(d)), GR.ReservationError, "RESERVATION_OVERLAP")
        assert files(d) == [], f"written before the check: {files(d)}"
        # the range checked is the one written: without the last 7 the labels miss the slice
        rec = H.build_histories(str(ds), s, str(d), leave_out_last=7)
        assert rec["reservation"]["config_sha256"] == sha(cfg.read_bytes())
        refused(lambda: H.build_histories(str(ds), s, str(out(tmp, "r2")), leave_out_last=6),
                GR.ReservationError, "RESERVATION_OVERLAP")
        # a slice inside the training rows is not a label range (Step 1's rule)
        cfg = reserve(tmp, r, s, {"B": (100, 149, "sealed")})
        H.build_histories(str(ds), s, str(out(tmp, "r3")))
    finally:
        GR.default_config_path = saved


def check_reservation_first_label(H, tmp):
    """The slice holds only the FIRST label row (149): a check that starts one row late misses it."""
    import utils.gate_reservation as GR
    ds, s, r = dataset(tmp)
    saved = GR.default_config_path
    try:
        cfg = reserve(tmp, r, s, {"B": (149, 150, "sealed")})
        GR.default_config_path = lambda: cfg
        d = out(tmp)
        refused(lambda: H.build_histories(str(ds), s, str(d)), GR.ReservationError, "RESERVATION_OVERLAP")
        assert files(d) == []
    finally:
        GR.default_config_path = saved


def check_reservation_told_the_dataset(H, tmp):
    """Another dataset that holds the sealed DATES at other positions (its labels are rows the index
    numbers alone would allow). Only a check that is told the dataset can refuse it."""
    import utils.gate_reservation as GR
    ds, s, r = dataset(tmp)
    late, ls, _ = dataset(tmp, name="late.json", start=datetime.date(2022, 1, 1) - datetime.timedelta(days=20))
    saved = GR.default_config_path
    try:
        cfg = reserve(tmp, r, s, {"B": (110, 149, "sealed")})      # its dates are late.json's rows 150-189
        GR.default_config_path = lambda: cfg
        rec = H.build_histories(str(ds), s, str(out(tmp, "own")))
        assert rec["reservation"]["match"] and rec["reservation"]["checked_against"] == "reserved_slices", rec
        d = out(tmp)
        refused(lambda: H.build_histories(str(late), ls, str(d)), GR.ReservationError)
        assert files(d) == []
    finally:
        GR.default_config_path = saved


def check_empty_train_refused(H, tmp):
    ds, s, _ = dataset(tmp, 1)                                     # one row: the split is 0
    d = out(tmp)
    refused(lambda: H.build_histories(str(ds), s, str(d)), H.HistoryBuildError, "BAD_INPUT")
    assert files(d) == []


def check_verify_schema(H, tmp):
    ds, s, _ = dataset(tmp)
    d = out(tmp)
    H.build_histories(str(ds), s, str(d))
    rec = json.loads((d / RECORD).read_bytes())
    (d / RECORD).write_text(json.dumps(dict(rec, schema="tfm.dataset_histories.v2")))
    c = H.verify_histories(str(d), s)
    assert not c.ok and "not built" in c.reason, c.reason


def check_temp_files(H, tmp):
    """Every file is flushed to disk under its temporary name before it is renamed, and the temporary
    name holds the process number, so two processes cannot take each other's file. (That the calls
    are made is shown here; a real power loss is not tested.)"""
    ds, s, _ = dataset(tmp)
    synced, renamed, real_sync, real_rep = [], [], os.fsync, os.replace

    def fsync(fd):
        synced.append(os.path.basename(os.readlink(f"/proc/self/fd/{fd}")))
        return real_sync(fd)

    def rep(a, b, **k):
        renamed.append((os.path.basename(str(a)), os.path.basename(str(a)) in synced))
        return real_rep(a, b, **k)
    os.fsync, os.replace = fsync, rep
    try:
        H.build_histories(str(ds), s, str(out(tmp)))
    finally:
        os.fsync, os.replace = real_sync, real_rep
    assert len(renamed) == 3 and all(ok for _, ok in renamed), renamed
    assert all(str(os.getpid()) in n for n, _ in renamed), renamed


# ------------------------------------------------------------------------------ record
def leaves(x, at=""):
    if not isinstance(x, (dict, list)):
        return {at: x}
    items = x.items() if isinstance(x, dict) else enumerate(x)
    return {k: v for n, y in items for k, v in leaves(y, f"{at}/{n}").items()}


MAY_DIFFER = {"/dataset_path", "/dataset_sha256", "/train/sha256", "/holdout/sha256"}


def check_record(H, tmp):
    ds, s, r = dataset(tmp, name="daily3_v1.json")
    d = out(tmp)
    ptr = "a" * 64
    ret = H.build_histories(str(ds), s, str(d), version_id="daily3_v1", pointer_sha256=ptr)
    rec = json.loads((d / RECORD).read_bytes())
    assert rec == ret
    assert (rec["version_id"], rec["dataset_path"], rec["dataset_sha256"], rec["pointer_sha256"]) == \
        ("daily3_v1", str(ds), s, ptr)
    assert (rec["record_count"], rec["split_index"], rec["leave_out_last"]) == (187, 149, 0)
    assert rec["last_training_key"] == {"date": r[148]["date"], "session": r[148]["session"]}, \
        "the key must hold date and session of row split-1 and nothing else"
    for key, name, n in (("train", NAMES[0], 149), ("holdout", NAMES[1], 38)):
        assert rec[key] == {"file": name, "sha256": sha((d / name).read_bytes()), "rows": n}
    assert rec["builder_sha256"] == sha(Path(H.__file__).read_bytes())
    assert "draw" not in json.dumps(rec).replace("draws", ""), "record must hold no draw field"
    # nor a draw under another name: the same keys with other draws give the same record, except the
    # hashes and names of the files; and no value equals one of the draws put in
    marks = (271828, 314159)
    recs = []
    for i, m in enumerate(marks):
        (Path(tmp) / f"m{i}").mkdir()
        raw = json.dumps([dict(x, draw=m) for x in r]).encode()
        (Path(tmp) / f"m{i}" / "v.json").write_bytes(raw)
        H.build_histories(str(Path(tmp) / f"m{i}" / "v.json"), sha(raw), str(Path(tmp) / f"m{i}"),
                          version_id="v", pointer_sha256=ptr)
        recs.append(leaves(json.loads((Path(tmp) / f"m{i}" / RECORD).read_bytes())))
        assert not [k for k, v in recs[i].items() if str(m) in str(v)], "a draw value in the record"
    differ = {k for k in recs[0] if recs[0][k] != recs[1][k]}
    assert recs[0].keys() == recs[1].keys() and differ <= MAY_DIFFER, differ


def check_verify(H, tmp):
    ds, s, _ = dataset(tmp)
    d = out(tmp)
    v = lambda: H.verify_histories(str(d), s, leave_out_last=4)          # noqa: E731
    assert not v().ok and "not built" in v().reason
    H.build_histories(str(ds), s, str(d), leave_out_last=4)
    good = {n: (d / n).read_bytes() for n in files(d)}
    c = v()
    assert c.ok and c.record["dataset_sha256"] == s
    for name in NAMES:
        (d / name).write_bytes(good[name] + b" ")
        other = NAMES[1 - NAMES.index(name)]
        assert not v().ok and name in v().reason and "sha256" in v().reason, v().reason
        assert other not in v().reason, f"the good file is named too: {v().reason}"
        (d / name).unlink()
        assert not v().ok and name in v().reason and other not in v().reason, v().reason
        (d / name).write_bytes(good[name])
    for bad in (b"", b"{", b"[]", b"null", b"{}", b"\xff\xfe"):
        (d / RECORD).write_bytes(bad)
        assert not v().ok and "not built" in v().reason, (bad, v().reason)
    (d / RECORD).write_bytes(good[RECORD])
    assert v().ok
    # M is compared; a caller that names none expects a full build
    c = H.verify_histories(str(d), s)
    assert not c.ok and "leave_out_last 4" in c.reason


def check_verify_needs_the_runs_dataset(H, tmp):
    """A complete folder of an OLDER dataset version matches its own record. It must not pass: not
    when the run's hash is another one, and not when the caller gives no hash at all."""
    _, s2, _ = dataset(tmp, 189, "v2.json")
    v1, s1, _ = dataset(tmp, 187, "v1.json")
    d = out(tmp)
    H.build_histories(str(v1), s1, str(d))
    assert H.verify_histories(str(d), s1).ok
    c = H.verify_histories(str(d), s2)
    assert not c.ok and s1 in c.reason and s2 in c.reason, c.reason
    for nothing in (None, "", "sha256:" + s1, s1[:12], True):
        c = H.verify_histories(str(d), nothing)
        assert not c.ok and "not given" in c.reason, (nothing, c.reason)
    try:
        H.verify_histories(str(d))
    except TypeError:
        return
    raise AssertionError("the run's dataset hash may be forgotten")


# ------------------------------------------------------------------------------ T10
KILL = r"""
import importlib.util, os, sys
src, repo, ds, sha, out, nth = sys.argv[1:7]
sys.path.insert(0, repo)
spec = importlib.util.spec_from_file_location("dh_kill", src)
H = importlib.util.module_from_spec(spec); sys.modules["dh_kill"] = H; spec.loader.exec_module(H)
real, seen = os.replace, [0]
def rep(a, b, **k):
    real(a, b, **k)
    seen[0] += 1
    if seen[0] == int(nth):
        os._exit(77)
os.replace = rep
H.build_histories(ds, sha, out)
"""


def check_t10_killed(H, tmp):
    """Killed right after the 1st / 2nd rename, over an older good build: not built, then rebuilt."""
    v1, s1, _ = dataset(tmp, 187, "v1.json")
    v2, s2, _ = dataset(tmp, 189, "v2.json", seed=2)
    for nth in (1, 2):
        d = out(tmp, f"k{nth}")
        H.build_histories(str(v1), s1, str(d))
        p = subprocess.run([sys.executable, "-B", "-c", KILL, H.__file__, str(REPO), str(v2), s2, str(d),
                            str(nth)], capture_output=True, text=True, cwd=str(tmp))
        assert p.returncode == 77, p.stderr[-800:]
        assert not (d / RECORD).exists(), f"a record exists after a kill at rename {nth}"
        c = H.verify_histories(str(d), s2)
        assert not c.ok and "not built" in c.reason
        H.build_histories(str(v2), s2, str(d))
        assert H.verify_histories(str(d), s2).ok
    d = out(tmp, "order")
    seen, real = [], os.replace
    os.replace = lambda a, b, **k: (seen.append(os.path.basename(str(b))), real(a, b, **k))[1]
    try:
        H.build_histories(str(v1), s1, str(d))
    finally:
        os.replace = real
    assert seen == [NAMES[1], NAMES[0], RECORD], seen


def check_failed_write_leaves_no_temp(H, tmp):
    ds, s, _ = dataset(tmp)
    d = out(tmp)
    (d / NAMES[0]).mkdir()                                     # the second rename fails
    refused(lambda: H.build_histories(str(ds), s, str(d)), OSError)
    assert files(d) == sorted(NAMES), files(d)


def check_read_once(H, tmp):
    """The bytes hashed are the bytes split: the version file is opened once by the builder."""
    import builtins
    ds, s, _ = dataset(tmp)
    real, n = builtins.open, [0]
    import utils.gate_reservation as GR
    saved = GR.check_range
    GR.check_range = lambda *a, **k: {"config_sha256": "c" * 64, "binding": None}

    def op(f, *a, **k):
        n[0] += str(f) == str(ds)
        return real(f, *a, **k)
    builtins.open = op
    try:
        H.build_histories(str(ds), s, str(out(tmp)))
    finally:
        builtins.open, GR.check_range = real, saved
    assert n[0] == 1, f"opened {n[0]} times"


def check_from_frozen(H, tmp):
    """Fed by the real dataset authority: pointer -> FrozenDataset -> builder."""
    from miner.dataset_authority import resolve_pointer
    body = json.dumps(rows(187)).encode()
    s = sha(body)
    vid = f"daily3-20260101T000000000000Z-{s[:12]}"
    (Path(tmp) / f"{vid}.json").write_bytes(body)
    ptr = Path(tmp) / "daily3_current.json"
    man = dict(manifest_schema_version=1, version_id=vid, filename=f"{vid}.json", sha256=s,
               size_bytes=len(body), record_count=187)
    ptr.write_text(json.dumps(man))
    fz = resolve_pointer(str(ptr))
    d = out(tmp)
    rec = H.build_from_frozen(fz, str(d))
    assert (rec["version_id"], rec["pointer_sha256"], rec["dataset_sha256"]) == \
        (vid, sha(ptr.read_bytes()), s)


CHECKS = {f.__name__: f for f in (
    check_t1_step1_bytes, check_wrong_sha, check_refusal_keeps_old_build, check_bad_inputs,
    check_t9_leave_out, check_t11_sealed, check_record, check_verify,
    check_verify_needs_the_runs_dataset, check_t10_killed,
    check_failed_write_leaves_no_temp, check_read_once, check_from_frozen,
    check_reservation_first_label, check_reservation_told_the_dataset, check_empty_train_refused,
    check_verify_schema, check_temp_files)}


@pytest.mark.parametrize("name", list(CHECKS))
def test_gate(name, tmp_path):
    CHECKS[name](load(), tmp_path)


# ------------------------------------------------------------------------------ derive_histories
def old_derive_histories(cycle_dir, rws):
    """agents/watcher_loop.py derive_histories as it stood at da96766, verbatim."""
    import window_optimizer as WO
    from agents.watcher_loop import sha256_bytes, write_bytes_atomic
    draws = [r["draw"] for r in rws]
    split = WO.step1_holdout_split_point(len(draws))
    res = {"mode": "pinned", "split_index": split, "rows": len(draws),
           "cutoff_key": {"date": rws[split - 1]["date"], "session": rws[split - 1]["session"]}
           if split > 0 else None}
    for name, part in (("train", draws[:split]), ("holdout", draws[split:])):
        p = os.path.join(cycle_dir, f"{name}_history.json")
        data = json.dumps(part, indent=2).encode("ascii")
        write_bytes_atomic(p, data)
        res[name] = {"path": p, "sha256": sha256_bytes(data), "rows": len(part)}
    return res


def test_derive_histories_is_a_pure_refactor(tmp_path):
    from agents import watcher_loop as WL
    assert "dataset_histories" in Path(WL.__file__).read_text()
    for n in (0, 1, 2, 4, 5, 6, 187, 18642):
        a, b = out(tmp_path, f"a{n}"), out(tmp_path, f"b{n}")
        r = rows(n)
        x, y = old_derive_histories(str(a), r), WL.derive_histories(str(b), r)
        assert json.dumps(x).replace(str(a), "D") == json.dumps(y).replace(str(b), "D"), n
        assert files(a) == files(b) == sorted(NAMES)
        for name in NAMES:
            assert (a / name).read_bytes() == (b / name).read_bytes(), (n, name)


def test_loop_and_builder_write_the_same_bytes(tmp_path):
    from agents import watcher_loop as WL
    ds, s, r = dataset(tmp_path)
    a, b = out(tmp_path, "loop"), out(tmp_path, "built")
    WL.derive_histories(str(a), r)
    load().build_histories(str(ds), s, str(b))
    for name in NAMES:
        assert (a / name).read_bytes() == (b / name).read_bytes()


# ------------------------------------------------------------------------------ mutants
MUTANTS = [           # (name, check that must go red, old text, new text)
    ("own_split_079", "check_t1_step1_bytes", "split = WO.step1_holdout_split_point(len(draws))",
     "split = int(len(draws) * 0.79)"),
    ("other_indent", "check_t1_step1_bytes", "json.dumps(values, indent=2)", "json.dumps(values, indent=1)"),
    ("trailing_newline", "check_t1_step1_bytes", '.encode("utf-8")', '.encode("utf-8") + b"\\n"'),
    ("other_file_name", "check_t1_step1_bytes", 'TRAIN_NAME = "train_history.json"',
     'TRAIN_NAME = "train.json"'),
    ("no_sha_check", "check_wrong_sha", "if got != dataset_sha256:", "if False:"),
    ("second_read", "check_read_once", "    got = _sha256(raw)\n",
     "    got = _sha256(open(dataset_path, 'rb').read())\n"),
    ("split_cut_again", "check_t9_leave_out", "WO.step1_holdout_split_point(len(draws))",
     "WO.step1_holdout_split_point(len(draws) - leave_out_last)"),
    ("m_ignored", "check_t9_leave_out", "draws[split:len(draws) - leave_out_last]", "draws[split:]"),
    # s249a: the two faults of attack s247a (B8) that this suite did not see
    ("record_holds_a_draw_value", "check_record", '"leave_out_last": leave_out_last, "label_range"',
     '"last_value": rows[-1]["draw"], "leave_out_last": leave_out_last, "label_range"'),
    ("verify_names_the_good_file_too", "check_verify", 'f"{p} has sha256 {got}; its build record says {sha}"',
     'f"{TRAIN_NAME}, {HOLDOUT_NAME}: {p} has sha256 {got}; its build record says {sha}"'),
    ("bool_m_accepted", "check_bad_inputs", "type(leave_out_last) is not int or leave_out_last < 0",
     "leave_out_last < 0"),
    ("no_empty_holdout_check", "check_bad_inputs", "if not 0 < split < end:", "if False:"),
    ("value_in_message", "check_bad_inputs", "row {i} has no draw, date and session",
     "row {i} is {r}"),
    ("old_record_removed_before_checks", "check_refusal_keeps_old_build",
     "    with open(dataset_path, \"rb\") as f:          #",
     "    if os.path.exists(os.path.join(out_dir, RECORD_NAME)):\n"
     "        os.unlink(os.path.join(out_dir, RECORD_NAME))\n"
     "    with open(dataset_path, \"rb\") as f:          #"),
    ("no_reservation_check", "check_t11_sealed",
     "    chk = check_range(split, end, purpose=\"step1_split\", dataset_path=dataset_path,\n"
     "                      dataset_sha256=dataset_sha256)\n",
     "    chk = {\"config_sha256\": None}\n"),
    ("reservation_checked_after_write", "check_t11_sealed",
     "    from utils.gate_reservation import check_range\n",
     "    from utils.gate_reservation import check_range\n"
     "    _write_atomic(os.path.join(out_dir, TRAIN_NAME), encode_history(train))\n"),
    ("reservation_full_holdout_with_m", "check_t11_sealed", "check_range(split, end,",
     "check_range(split, n,"),
    ("reservation_whole_file", "check_t11_sealed", "check_range(split, end,", "check_range(0, end,"),
    ("key_of_first_label", "check_record", "rows[split - 1][\"date\"]", "rows[split + 1][\"date\"]"),
    ("draw_in_key", "check_record", "{\"date\": rows[split - 1][\"date\"],",
     "{\"draw\": 0, \"date\": rows[split - 1][\"date\"],"),
    ("pointer_dropped", "check_record", "\"pointer_sha256\": pointer_sha256,", "\"pointer_sha256\": None,"),
    ("pointer_not_passed", "check_from_frozen", "pointer_sha256=frozen.manifest_sha256",
     "pointer_sha256=None"),
    ("verify_skips_hash", "check_verify", "if got != sha:", "if False:"),
    ("verify_skips_holdout", "check_verify", "for name, sha in want:", "for name, sha in want[:1]:"),
    ("verify_any_dataset", "check_verify_needs_the_runs_dataset", "if built_from != dataset_sha256:",
     "if False:"),
    ("verify_no_hash_not_named", "check_verify_needs_the_runs_dataset",
     "if not (isinstance(dataset_sha256, str) and _HEX64.fullmatch(dataset_sha256)):", "if False:"),
    ("verify_hash_optional", "check_verify_needs_the_runs_dataset",
     "dataset_sha256: Optional[str], *,\n                     leave_out_last: int = 0)",
     "dataset_sha256: Optional[str] = None, *,\n                     leave_out_last: int = 0)"),
    ("verify_any_m", "check_verify", "type(built_m) is not int or built_m != leave_out_last", "False"),
    ("verify_trusts_missing_record", "check_verify", "return HistoryCheck(False, f\"not built",
     "return HistoryCheck(True, f\"not built"),
    ("old_record_kept", "check_t10_killed", "        os.unlink(record_path)\n", "        pass\n"),
    ("record_first", "check_t10_killed",
     "    for key, name, part in ((\"holdout\", HOLDOUT_NAME, holdout), (\"train\", TRAIN_NAME, train)):\n"
     "        data = encode_history(part)\n",
     "    for key, name, part in ((\"holdout\", HOLDOUT_NAME, holdout), (\"train\", TRAIN_NAME, train)):\n"
     "        data = encode_history(part)\n"
     "        record[key] = {\"file\": name, \"sha256\": _sha256(data), \"rows\": len(part)}\n"
     "    _write_atomic(record_path, json.dumps(record).encode())\n"
     "    for key, name, part in ((\"holdout\", HOLDOUT_NAME, holdout), (\"train\", TRAIN_NAME, train)):\n"
     "        data = encode_history(part)\n"),
    ("train_first", "check_t10_killed",
     "((\"holdout\", HOLDOUT_NAME, holdout), (\"train\", TRAIN_NAME, train)):",
     "((\"train\", TRAIN_NAME, train), (\"holdout\", HOLDOUT_NAME, holdout)):"),
    ("no_rename", "check_t10_killed", "        os.replace(tmp, path)\n",
     "        open(path, 'wb').write(data); os.unlink(tmp)\n"),
    ("temp_left_behind", "check_failed_write_leaves_no_temp", "            os.unlink(tmp)\n",
     "            pass\n"),
    # s245a: the six builder mutants of attack s232a that stayed green
    ("reservation_starts_late", "check_reservation_first_label", "check_range(split, end,",
     "check_range(split + 1, end,"),
    ("reservation_not_told_the_dataset", "check_reservation_told_the_dataset",
     "purpose=\"step1_split\", dataset_path=dataset_path,\n                      dataset_sha256=dataset_sha256)",
     "purpose=\"step1_split\")"),
    ("empty_train_allowed", "check_empty_train_refused", "if not 0 < split < end:", "if not 0 <= split < end:"),
    ("verify_any_schema", "check_verify_schema", 'if rec["schema"] != SCHEMA:', "if False:"),
    ("temp_name_without_pid", "check_temp_files", 'f".{name}.tmp.{os.getpid()}"', 'f".{name}.tmp"'),
    ("no_file_fsync", "check_temp_files", "            f.flush()\n            os.fsync(f.fileno())\n", ""),
]


@pytest.mark.parametrize("name,check,old,new", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutant(name, check, old, new, tmp_path):
    text = SRC.read_text()
    assert text.count(old) == 1, f"mutant text found {text.count(old)} times"
    p = tmp_path / "dataset_histories_mut.py"
    p.write_text(text.replace(old, new))
    w = tmp_path / "w"
    w.mkdir()
    from utils.gate_reservation import ReservationError
    with pytest.raises((AssertionError, ReservationError)):      # never an import or fixture error
        CHECKS[check](load(p, f"dh_mut_{name}"), w)
