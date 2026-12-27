#!/usr/bin/env python3
"""
Self-test for scripts/practice/practice_streams.py (CPU only, small sizes, synthetic only).

Ported from branch practice-streams f2c3b1e (tests/test_practice_streams.py and
tests/mutate_practice_streams.py, now one file). Added for the main landing (task s90a, Beta
X-SELFPLAY-DESIGN R2 Q4): the workspace / truth-folder split, the refusals that run before
anything is written, the real-stream path guard, the opt-in check (no importer) and the
additive-landing check against the pinned base (fix pass 2: the landing adds its listed files and
edits none; files outside the list are not compared).

Every assertion carries a tag "[A-...]" so a mutant kill is credited to the assertion meant to
catch it. Mutants are one-line weakenings of the library, applied in memory (no mutant .py file
is written). PR mutants are repo-state cases of the landing applied inside the additive gate
(no library text). A mutant is KILLED only if the mutated text was found once, the mutated code ran
(_MUT_HIT was called) and its credited gate failed on its credited tag.

Run:
    python3 -u tests/test_practice_streams.py                  all gates
    python3 -u tests/test_practice_streams.py --only NAME      one gate
    python3 -u tests/test_practice_streams.py --mutants [--workers N] [IDS]
Env: PRACTICE_SELFTEST_DIR   scratch folder under data/, kept (default: a temp folder under data/,
                             removed at exit)
     PRACTICE_MUTANT         mutant id (set by the mutant runner)
     PRACTICE_PRISTINE_REV   revision the additive gate probes (default PINNED_BASE)
No real draw is read. Seeds are vehicles; no gate judges a seed. Nothing here measures hit rate.
"""
import ast
import atexit
import contextlib
import hashlib
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
MOD_PATH = REPO / "scripts" / "practice" / "practice_streams.py"
# Fix pass 1 (attack s90ax #11): with no PRACTICE_SELFTEST_DIR, scratch is a fresh temp folder
# under data/ (the tool only writes inside data/) and is removed when the run ends, so a run
# leaves nothing under data/. A folder given in PRACTICE_SELFTEST_DIR is kept (the mutant runner
# gives its children folders inside its own temp folder, removed with it).
_DATA_CREATED = not (REPO / "data").exists()
if os.environ.get("PRACTICE_SELFTEST_DIR"):
    WORK, WORK_OWNED = Path(os.environ["PRACTICE_SELFTEST_DIR"]).resolve(), False
else:
    (REPO / "data").mkdir(exist_ok=True)
    WORK = Path(tempfile.mkdtemp(prefix="practice_selftest_tmp_", dir=REPO / "data")).resolve()
    WORK_OWNED = True


def _cleanup_work():
    if WORK_OWNED:
        shutil.rmtree(WORK, ignore_errors=True)     # rmtree never follows the test's links
        if _DATA_CREATED:
            with contextlib.suppress(OSError):
                (REPO / "data").rmdir()


atexit.register(_cleanup_work)
MUTANT = os.environ.get("PRACTICE_MUTANT") or None
MUT_RAN = set()
MUT_FOUND = {"n": 0}

# The files this landing adds. The default-path gate checks each is new at the pinned base.
LANDING_FILES = ("scripts/practice/practice_streams.py", "tests/test_practice_streams.py",
                 "docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md",
                 "docs/drafts/item6_v1/READY_s90a-practice-lib_20261204.md")


def _mut_hit(tag):
    MUT_RAN.add(tag)
    return True


def _load_module():
    """Load the library from source; under PRACTICE_MUTANT, with that one text replaced."""
    src = MOD_PATH.read_text(encoding="utf-8")
    if MUTANT and MUTANTS[MUTANT][0] is None:     # repo-state mutant: no library text
        MUT_FOUND["n"] = 1
    elif MUTANT:
        old, new = MUTANTS[MUTANT][0], MUTANTS[MUTANT][1]
        MUT_FOUND["n"] = src.count(old)
        if MUT_FOUND["n"] == 1:
            src = src.replace(old, new, 1)
    mod = types.ModuleType("practice_streams")
    mod.__file__ = str(MOD_PATH)
    mod.__dict__["_MUT_HIT"] = _mut_hit
    sys.modules["practice_streams"] = mod
    exec(compile(src, str(MOD_PATH) + ("@" + MUTANT if MUTANT else ""), "exec"), mod.__dict__)
    return mod


import prng_registry  # noqa: E402

GATES = []


def gate(f):
    GATES.append(f)
    return f


def A(cond, tag, msg=""):
    if not cond:
        raise AssertionError(f"[{tag}] {msg}")


def draws(spec):
    return [r["draw"] for r in ps.build_practice(spec)[0]]


def midday(n, **kw):
    s = {"calendar": {"n_days": n, "sessions": ["midday"]}}
    s.update(kw)
    return s


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


def raised_type(fn):
    """The exception class fn raised, or None. Used where the guard under test must raise its
    own typed error rather than be caught later by a second layer (validate_dataset)."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return type(e)
    return None


# ----------------------------------------------------------------------------- gates
@gate
def test_registry_signature():
    # CLAUDE.md 1.7: inspect.signature before calling a production function
    for fam in ["java_lcg", "lcg32", "minstd", "xorshift32", "xorshift128", "pcg32", "mt19937",
                "xorshift64", "xoshiro256pp", "philox4x32", "sfc64"]:
        sig = inspect.signature(prng_registry.get_cpu_reference(fam))
        A(list(sig.parameters)[:3] == ["seed", "n", "skip"], "A-SIG", f"{fam}: {sig}")


@gate
def test_known_answer_skip():
    # Kernel-semantics values recorded in docs/KNOWN_ANSWER_VALIDATION_INVENTORY.md section 5
    A(draws(midday(5)) == [875, 331, 694, 737, 468], "A-KA-SKIP0", str(draws(midday(5))))
    got = draws(midday(5, consumption={"default": {"pre": 3}}))
    A(got == [737, 265, 282, 985, 776], "A-KA-SKIP3", str(got))


@gate
def test_identity_matches_registry():
    cases = [("java_lcg", 12345, {}), ("xorshift32", 99, {}), ("pcg32", 2 ** 40 + 7, {}),
             ("mt19937", 5489, {}), ("minstd", 17, {}), ("lcg32", 3, {"m": 65536}),
             ("xoshiro256pp", 11, {}), ("sfc64", 5, {}), ("philox4x32", 9, {}),
             ("xorshift128", 77, {}), ("xorshift64", 123, {})]
    for fam, seed, kw in cases:
        for burn in (0, 4):
            sp = midday(30, machines=[{"family": fam, "seed": seed, "kwargs": kw, "burn_in": burn}])
            ref = prng_registry.get_cpu_reference(fam)
            raw = ref(seed, 30 + burn, skip=0, **kw) if kw else ref(seed, 30 + burn, skip=0)
            want = [int(x) % 1000 for x in raw[burn:]]
            A(draws(sp) == want, "A-IDENT" if burn == 0 else "A-BURN", f"{fam} burn {burn}")


@gate
def test_variable_skip():
    sp = midday(60, consumption={"default": {"pre": {"uniform": [2, 9]}, "post": {"choice": [0, 1]}}})
    recs, truth = ps.build_practice(sp)
    pos = 0
    for row in truth["rows"]:
        A(2 <= row["pre"] <= 9 and row["post"] in (0, 1), "A-VAR-RANGE", str(row))
        pos += row["pre"] + row["anomaly"]
        A(row["used"][0][0] == pos, "A-VAR-IDX", f"{row['used'][0][0]} != {pos}")
        pos += len(row["used"]) + row["post"]
    raw = prng_registry.get_cpu_reference("java_lcg")(12345, pos + 1, skip=0)
    A([r["draw"] for r in recs] == [raw[t["used"][0][0]] % 1000 for t in truth["rows"]],
      "A-VAR-IDX", "values")
    A(len({t["pre"] for t in truth["rows"]}) > 3, "A-VAR-RANGE", "gaps not variable")
    A(draws(sp) == [r["draw"] for r in recs], "A-DET", "same spec, different output")
    sp2 = dict(sp, variable_rng_seed=99)
    A(draws(sp2) != [r["draw"] for r in recs], "A-DET-SEED", "variable_rng_seed ignored")
    # anomaly: set-quantised extra units with a declared probability
    sp3 = midday(200, consumption={"default": {"anomaly": {"prob": 0.25, "units": 4}}})
    rows = ps.build_practice(sp3)[1]["rows"]
    n_an = sum(1 for r in rows if r["anomaly"] == 4)
    A(all(r["anomaly"] in (0, 4) for r in rows) and 25 <= n_an <= 75, "A-ANOMALY", str(n_an))


@gate
def test_per_digit():
    raw = prng_registry.get_cpu_reference("java_lcg")(12345, 40, skip=0)
    sp = midday(10, construction={"mode": "per_digit", "digit_map": "mod10"})
    want = [100 * (raw[3 * i] % 10) + 10 * (raw[3 * i + 1] % 10) + raw[3 * i + 2] % 10 for i in range(10)]
    A(draws(sp) == want, "A-PD-MOD", f"{draws(sp)[:3]} vs {want[:3]}")
    hi = lambda v: (v * 10) >> 32  # noqa: E731  PM rule M1
    sp = midday(10, construction={"mode": "per_digit", "digit_map": "hi"})
    want = [100 * hi(raw[3 * i]) + 10 * hi(raw[3 * i + 1]) + hi(raw[3 * i + 2]) for i in range(10)]
    A(draws(sp) == want, "A-PD-HI", "hi rule")
    sp = midday(10, construction={"mode": "per_digit", "digit_order": "lsb"})
    want = [100 * (raw[3 * i + 2] % 10) + 10 * (raw[3 * i + 1] % 10) + raw[3 * i] % 10 for i in range(10)]
    A(draws(sp) == want, "A-PD-LSB", "lsb order")
    for phi in (1, 2):
        sp = midday(10, construction={"mode": "per_digit", "phase": phi})
        want = [100 * (raw[phi + 3 * i] % 10) + 10 * (raw[phi + 3 * i + 1] % 10) + raw[phi + 3 * i + 2] % 10
                for i in range(10)]
        A(draws(sp) == want, "A-PD-PHASE", f"phi {phi}")
    A(raises(lambda: ps.normalise_spec(midday(3, construction={"phase": 1})), ps.PracticeSpecError),
      "A-PD-PHASE-ONLY", "phase accepted for mod1000")
    big = midday(3, machines=[{"family": "xoshiro256pp", "seed": 1}],
                 construction={"mode": "per_digit", "digit_map": "hi"})
    t = raised_type(lambda: ps.build_practice(big))
    A(t is ps.PracticeSpecError, "A-PD-HI-64", f"hi rule on 64-bit outputs gave {t}, not the typed refusal")


@gate
def test_rung0():
    base = midday(20, machines=[{"family": "java_lcg", "seed": 4242}])
    arms = ps.rung0_arms(base)
    A(set(arms) == {"a_mod1000"} | {f"b_{r}_phi{p}" for r in ("mod10", "hi") for p in (0, 1, 2)},
      "A-R0-ARMS", str(sorted(arms)))
    for k, sp in arms.items():
        for f in ("calendar", "machines", "consumption", "assignment", "reseed", "noise"):
            A(sp[f] == arms["a_mod1000"][f], "A-R0-SAME", f"{k}.{f} differs")
        rows = ps.build_practice(sp)[1]["rows"]
        per = 1 if k == "a_mod1000" else 3
        A(all(len(r["used"]) == per for r in rows), "A-R0-CONS", f"{k} uses {len(rows[0]['used'])}")
        if k.startswith("b_"):
            phi = int(k[-1])
            A(rows[0]["used"][0][0] == phi, "A-R0-PHASE", f"{k} first index {rows[0]['used'][0][0]}")
    A(raises(lambda: ps.rung0_arms(dict(base, construction={"mode": "scale1000"})),
             ps.PracticeSpecError), "A-R0-BASE", "non-mod1000 base accepted")


@gate
def test_pm_tight():
    base = {"calendar": {"n_days": 40},
            "machines": [{"family": "lcg32", "seed": 11}, {"family": "java_lcg", "seed": 22}]}
    for phi in (0, 2):
        sp = ps.pm_tight_spec(base, digit_map="mod10", phase=phi)
        rows = ps.build_practice(sp)[1]["rows"]
        for sess, mi, stride in (("midday", 0, 6), ("evening", 1, 36)):
            starts = [r["used"][0][0] for r in rows if r["session"] == sess]
            A(all(r["machine"] == mi for r in rows if r["session"] == sess), "A-PMT-MACHINE", sess)
            A(all(len(r["used"]) == 3 for r in rows), "A-PMT-THREE", "not 3 outputs per draw")
            A([b - a for a, b in zip(starts, starts[1:])] == [stride] * (len(starts) - 1),
              "A-PMT-STRIDE", f"{sess} strides {[b - a for a, b in zip(starts, starts[1:])][:3]}")
            first = 3 if sess == "midday" else 18
            A(starts[0] == first + phi, "A-PMT-PHASE", f"{sess} first {starts[0]}")
        raw = prng_registry.get_cpu_reference("lcg32")(11, 3 + phi + 3, skip=0)
        mid0 = next(r for r in ps.build_practice(sp)[0] if r["session"] == "midday")["draw"]
        o = raw[3 + phi:3 + phi + 3]
        A(mid0 == 100 * (o[0] % 10) + 10 * (o[1] % 10) + o[2] % 10, "A-PMT-VALUE", str(mid0))
    try:
        ps.pm_tight_spec(base, evening_pre=34)
        msg = None
    except ps.PracticeSpecError as e:
        msg = str(e)
    # the dedicated guard must refuse it by name, not leave it to the generic post >= 0 check
    A(msg is not None and "evening_pre" in msg, "A-PMT-BOUND", f"evening_pre=34 gave {msg!r}")


@gate
def test_reject_and_range():
    # lcg32 with a small declared modulus, through the registry reference (no re-implementation)
    m = {"family": "lcg32", "seed": 7, "kwargs": {"m": 1500}, "output_range": 1500}
    sp = midday(40, machines=[m], construction={"mode": "reject1000"})
    recs, truth = ps.build_practice(sp)
    for r, t in zip(recs, truth["rows"]):
        A(all(v >= 1000 for _, v in t["used"][:-1]) and t["used"][-1][1] < 1000, "A-REJ", str(t["used"]))
        A(r["draw"] == t["used"][-1][1] % 1000, "A-REJ", "value")
    A(any(len(t["used"]) > 1 for t in truth["rows"]), "A-REJ", "no rejection exercised")
    A(raises(lambda: ps.normalise_spec(midday(3, construction={"mode": "reject1000"})),
             ps.PracticeSpecError), "A-RANGE-DECL", "missing output_range accepted")
    over = midday(3, machines=[{"family": "java_lcg", "seed": 1, "output_range": 1000}],
                  construction={"mode": "scale1000"})
    t = raised_type(lambda: ps.build_practice(over))
    A(t is ps.PracticeSpecError, "A-RANGE-OVER", f"output above the declared range gave {t}")


@gate
def test_scale_and_bits():
    raw = prng_registry.get_cpu_reference("java_lcg")(12345, 10, skip=0)
    sp = midday(10, machines=[{"family": "java_lcg", "seed": 12345, "output_range": 2 ** 32}],
                construction={"mode": "scale1000"})
    A(draws(sp) == [(v * 1000) >> 32 for v in raw], "A-SCALE", "scale1000")
    sp = midday(10, construction={"mode": "bits", "shift": 7, "width": 12})
    A(draws(sp) == [((v >> 7) & 4095) % 1000 for v in raw], "A-BITS", "bits")


@gate
def test_java_nextint():
    # cross-check against the repo's own Java Random port (synthetic_pattern_generator_enhanced.py)
    import synthetic_pattern_generator_enhanced as enh
    for seed in (42, 1042, 987654321):
        j = enh.JavaLCG(seed)
        want = [j.next_int(1000) for _ in range(50)]
        sp = midday(50, machines=[{"family": "java_lcg", "seed": seed, "seed_transform": "java_scramble"}],
                    construction={"mode": "java_nextint"})
        A(draws(sp) == want, "A-JNI", f"seed {seed}: {draws(sp)[:4]} vs {want[:4]}")
    # a stream that can never be accepted must stop at the declared cap, not spin
    never = midday(1, machines=[{"family": "lcg32", "seed": 1, "kwargs": {"m": 2 ** 31},
                                 "output_range": 2 ** 31}],
                   construction={"mode": "reject1000", "max_rejections": 5})
    import unittest.mock as um
    import signal

    def _alarm(*_):   # watchdog: an unbounded loop fails at the credited tag instead of hanging
        raise AssertionError("[A-REJ-CAP] rejection loop did not stop within 10 s")
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(10)
    try:
        with um.patch.object(ps.RawStream, "next", lambda self: (0, 2 ** 31 - 1)):
            t = raised_type(lambda: ps.build_practice(never))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    A(t is ps.RejectionLimitError, "A-REJ-CAP", f"rejection loop gave {t}")
    big = midday(2, machines=[{"family": "xoshiro256pp", "seed": 1}], construction={"mode": "java_nextint"})
    t = raised_type(lambda: ps.build_practice(big))
    A(t is ps.PracticeSpecError, "A-JNI-64", f"64-bit outputs gave {t}")


@gate
def test_transforms():
    vals = {ps.apply_transforms(x, [{"kind": "affine", "a": 7, "b": 3}]) for x in range(1000)}
    A(len(vals) == 1000, "A-AFF-BIJ", f"{len(vals)} distinct")
    A(ps.apply_transforms(10, [{"kind": "affine", "a": 7, "b": 3}]) == 73, "A-AFF-BIJ", "value")
    A(raises(lambda: ps.normalise_spec(midday(3, transforms=[{"kind": "affine", "a": 2}])),
             ps.PracticeSpecError), "A-AFF-GCD", "a=2 accepted")
    A(ps.apply_transforms(123, [{"kind": "digit_perm", "perm": [2, 0, 1]}]) == 312, "A-PERM", "perm")
    A(ps.apply_transforms(199, [{"kind": "digit_add", "c": [1, 1, 1]}]) == 200, "A-DADD", "digit_add")


@gate
def test_sessions_two_machines():
    two = {"calendar": {"n_days": 30}, "machines": [{"family": "java_lcg", "seed": 111},
                                                    {"family": "xorshift32", "seed": 222}],
           "assignment": {"mode": "fixed", "map": {"midday": 0, "evening": 1}}}
    recs = ps.build_practice(two)[0]
    mid = [r["draw"] for r in recs if r["session"] == "midday"]
    eve = [r["draw"] for r in recs if r["session"] == "evening"]
    A(mid == draws(midday(30, machines=[{"family": "java_lcg", "seed": 111}])), "A-SESS-ISO", "midday")
    A(eve == [v % 1000 for v in prng_registry.get_cpu_reference("xorshift32")(222, 30, skip=0)],
      "A-SESS-ISO", "evening")


@gate
def test_coin_assignment():
    sp = {"calendar": {"n_days": 300}, "machines": [{"family": "java_lcg", "seed": 1},
                                                    {"family": "java_lcg", "seed": 2}],
          "assignment": {"mode": "coin", "p": [0.5, 0.5], "rng_seed": 5}}
    rows = ps.build_practice(sp)[1]["rows"]
    n0 = sum(r["machine"] == 0 for r in rows)
    A(240 <= n0 <= 360, "A-COIN-P", str(n0))
    for mi in (0, 1):
        idx = [r["used"][0][0] for r in rows if r["machine"] == mi]
        A(idx == list(range(len(idx))), "A-COIN-IDX", f"machine {mi} cursor not contiguous")


@gate
def test_reseed():
    rows = ps.build_practice(midday(20, reseed={"every_sessions": 1}))[1]["rows"]
    A([r["regime"] for r in rows] == list(range(20)), "A-RESEED", "regimes")
    A(len({r["seed"] for r in rows}) == 20 and all(r["used"][0][0] == 0 for r in rows),
      "A-RESEED", "seeds or cursors")
    rows = ps.build_practice(midday(20, reseed={"every_sessions": 5}))[1]["rows"]
    A([r["regime"] for r in rows] == [i // 5 for i in range(20)], "A-RESEED-N", "every 5")
    rows = ps.build_practice(midday(20))[1]["rows"]
    A({r["regime"] for r in rows} == {0} and {r["seed"] for r in rows} == {12345}, "A-NORESEED", "")


@gate
def test_noise():
    recs, truth = ps.build_practice(midday(200, noise={"replace_frac": 0.1, "drop_frac": 0.05}))
    A(len(truth["replaced"]) == 20, "A-NOISE-REP", str(len(truth["replaced"])))
    A(len(truth["dropped"]) == 10 and len(recs) == 190, "A-NOISE-DROP", f"{len(recs)}")
    clean = draws(midday(200))
    kept = [i for i in range(200) if i not in set(truth["dropped"])]
    diff = sum(1 for j, i in enumerate(kept) if recs[j]["draw"] != clean[i])
    A(diff <= 20, "A-NOISE-REP", f"{diff} values changed")


@gate
def test_format_and_loader():
    recs = ps.build_practice({"calendar": {"n_days": 40}})[0]
    A(all(set(r) == {"date", "session", "draw"} for r in recs), "A-FMT-KEYS", "keys")
    keys = [(r["date"], r["session"]) for r in recs]
    A(keys == sorted(keys) and recs[0]["session"] == "evening", "A-FMT-ORDER",
      "not in daily3 sort order (evening before midday on a date)")
    A(raises(lambda: ps.validate_dataset([{"date": "2020-01-01", "session": "midday", "draw": 1,
                                           "full_state": 5}]), ValueError), "A-FMT-FULLSTATE", "")
    A(raises(lambda: ps.validate_dataset([{"date": "2020-01-01", "session": "midday", "draw": 1000}]),
             ValueError), "A-FMT-RANGE", "")
    A(raises(lambda: ps.validate_dataset([{"date": "2020-01-01", "session": "midday", "draw": True}]),
             ValueError), "A-FMT-RANGE", "bool draw")
    WORK.mkdir(parents=True, exist_ok=True)
    p = WORK / "fmt.json"
    p.write_text(json.dumps(recs))
    import sieve_filter  # existing consumer, contract section 3.A row 3
    A(list(inspect.signature(sieve_filter.load_draws_from_daily3).parameters) ==
      ["path", "window_size", "sessions", "offset"], "A-FMT-LOADER", "signature changed")
    got = sieve_filter.load_draws_from_daily3(str(p), window_size=40, sessions=["midday"], offset=0)
    want = [r["draw"] for r in recs if r["session"] == "midday"]
    A(got == want, "A-FMT-LOADER", "loader disagrees")


@gate
def test_chronological_consumption():
    rows = ps.build_practice({"calendar": {"n_days": 5}})[1]["rows"]
    A([(r["session"], r["used"][0][0]) for r in rows[:4]] ==
      [("midday", 0), ("evening", 1), ("midday", 2), ("evening", 3)], "A-CHRONO", str(rows[:2]))
    rows = ps.build_practice({"calendar": {"n_days": 5}, "consumption_order": "file_order"})[1]["rows"]
    A(rows[0]["session"] == "midday" and rows[0]["used"][0][0] == 1, "A-FILE-ORDER", str(rows[0]))


@gate
def test_controls():
    recs = ps.build_practice(midday(300))[0]
    sh = ps.shuffled_control(recs, 1)
    A(sorted(r["draw"] for r in sh) == sorted(r["draw"] for r in recs), "A-SHUF-MULTI", "")
    A([r["draw"] for r in sh] != [r["draw"] for r in recs], "A-SHUF-ORDER", "not shuffled")
    A([(r["date"], r["session"]) for r in sh] == [(r["date"], r["session"]) for r in recs],
      "A-SHUF-CAL", "calendar changed")
    un = ps.uniform_control(recs, 2)
    A(all(0 <= r["draw"] <= 999 for r in un) and len({r["draw"] for r in un}) > 200, "A-UNIF", "")


@gate
def test_fail_closed():
    E = ps.PracticeSpecError
    A(raises(lambda: ps.normalise_spec({"colour": 1}), E), "A-UNKNOWN-KEY", "top level")
    A(raises(lambda: ps.normalise_spec({"construction": {"mod": "x"}}), E), "A-UNKNOWN-KEY", "nested")
    A(raises(lambda: ps.normalise_spec({"machines": [{"family": "nope"}]}), E), "A-FAMILY", "")
    A(raises(lambda: ps.normalise_spec({"machines": [{"family": "java_lcg_reverse"}]}), E),
      "A-REVERSE", "")
    A(raises(lambda: ps.normalise_spec({"machines": [{"family": "java_lcg", "seed": True}]}), E),
      "A-BOOL", "")
    A(raises(lambda: ps.normalise_spec(midday(3, consumption={"default": {"pre": -1}})), E),
      "A-NEG", "")
    A(raises(lambda: ps.normalise_spec({"assignment": {"mode": "fixed", "map": {"midday": 3}}}), E),
      "A-MACHINE-IDX", "")


@gate
def test_seed_transform_and_m19():
    sp = midday(5, machines=[{"family": "java_lcg", "seed": 12345, "seed_transform": "java_scramble"}])
    want = [v % 1000 for v in prng_registry.get_cpu_reference("java_lcg")(
        (12345 ^ 0x5DEECE66D) & ((1 << 48) - 1), 5, skip=0)]
    A(draws(sp) == want, "A-SCRAMBLE", "")
    # M19 (PM index): pcg32's first output is 0 for every seed below 2^27
    for seed in (1, 12345, 2 ** 27 - 1):
        A(draws(midday(1, machines=[{"family": "pcg32", "seed": seed}]))[0] == 0, "A-M19", str(seed))
    A(draws(midday(1, machines=[{"family": "pcg32", "seed": 12345, "burn_in": 1}]))[0] != 0,
      "A-M19-BURN", "burn_in does not remove the degenerate first output")


@gate
def test_calendar_file():
    WORK.mkdir(parents=True, exist_ok=True)
    cal = WORK / "cal.json"
    cal.write_text(json.dumps([{"date": "2001-01-02", "session": "evening", "draw": 5},
                               {"date": "2001-01-02", "session": "midday", "draw": 6},
                               {"date": "2001-01-01", "session": "evening", "draw": 7}]))
    recs, truth = ps.build_practice({"calendar": {"source": "daily3_file", "path": str(cal)}})
    A([(r["date"], r["session"]) for r in recs] ==
      [("2001-01-01", "evening"), ("2001-01-02", "evening"), ("2001-01-02", "midday")],
      "A-CAL-FILE", str(recs))
    A([r["draw"] for r in recs] != [7, 5, 6] and len(truth["calendar"]["sha256"]) == 64,
      "A-CAL-FILE", "draws copied or no sha")


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _fresh(name):
    d = WORK / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


@gate
def test_write_split():
    """The workspace gets the published draws only; the truth folder gets everything else."""
    base = _fresh("split")
    ws, tr = base / "practice" / "s1", base / "practice_vault" / "s1"
    sp = midday(50, consumption={"default": {"pre": 2}})
    man = ps.write_practice(sp, str(ws), str(tr), controls_seed=7, holdout=5)
    recs, truth = ps.build_practice(sp)
    A(sorted(os.listdir(ws)) == [ps.WORKSPACE_FILE], "A-WS-ONLY", str(sorted(os.listdir(ws))))
    pub = json.loads((ws / ps.WORKSPACE_FILE).read_text())
    chrono = sorted(recs, key=lambda r: (r["date"], {"midday": 0, "evening": 1}[r["session"]]))
    A(pub == [r for r in recs if r in chrono[:45]] and len(pub) == 45, "A-WS-PUB",
      f"{len(pub)} published")
    A(all(set(r) == {"date", "session", "draw"} for r in pub), "A-WS-PUB", "keys")
    A(man["held_out_keys"] == [[r["date"], r["session"]] for r in chrono[45:]], "A-HOLDOUT",
      str(man["held_out_keys"][:2]))
    A(json.loads((tr / ps.FULL_STREAM_FILE).read_text()) == recs, "A-TR-FULL", "full stream")
    t = json.loads((tr / ps.TRUTH_FILE).read_text())
    A(t["spec"]["machines"][0]["seed"] == 12345 and t["rows"] == json.loads(json.dumps(truth["rows"])),
      "A-TR-TRUTH", "truth rows or seed missing")
    m2 = json.loads((tr / ps.MANIFEST_FILE).read_text())
    A(m2 == json.loads(json.dumps(man)), "A-TR-MAN", "manifest on disk differs")
    for name, h in man["workspace_files"].items():
        A(_sha((ws / name).read_bytes()) == h, "A-SHA", name)
    for name, h in man["truth_files"].items():
        A(_sha((tr / name).read_bytes()) == h, "A-SHA", name)
    A(set(man["truth_files"]) == {ps.FULL_STREAM_FILE, ps.TRUTH_FILE, "controls/daily3_shuffled.json",
                                  "controls/daily3_uniform.json"}, "A-SHA", str(man["truth_files"]))
    A("full_state" not in (ws / ps.WORKSPACE_FILE).read_text(), "A-FMT-FULLSTATE", "")
    # default holdout 0: the workspace holds the whole stream, still nothing else
    ws0, tr0 = base / "practice" / "s0", base / "practice_vault" / "s0"
    ps.write_practice(midday(20), str(ws0), str(tr0))
    A(json.loads((ws0 / ps.WORKSPACE_FILE).read_text()) == ps.build_practice(midday(20))[0]
      and sorted(os.listdir(ws0)) == [ps.WORKSPACE_FILE]
      and not (tr0 / "controls").exists(), "A-WS-PUB", "holdout 0")
    A(raises(lambda: ps.split_published(recs, len(recs)), ps.PracticeSpecError), "A-HOLDOUT",
      "a holdout that leaves nothing published is accepted")
    # fix pass 1 (attack s90ax #3): two sessions a day. Evening follows midday on the same date,
    # so a holdout of 1 holds out the last evening and a holdout of 3 the last evening, midday
    # and the evening before; the learner never sees a draw later than a held-out one.
    sp2 = {"calendar": {"n_days": 4, "sessions": ["midday", "evening"]}}
    ws2, tr2 = base / "practice" / "s2", base / "practice_vault" / "s2"
    man2 = ps.write_practice(sp2, str(ws2), str(tr2), holdout=1)
    recs2 = ps.build_practice(sp2)[0]
    last = max(r["date"] for r in recs2)
    A(man2["held_out_keys"] == [[last, "evening"]], "A-HOLDOUT-2S", str(man2["held_out_keys"]))
    pub2 = json.loads((ws2 / ps.WORKSPACE_FILE).read_text())
    A(len(pub2) == len(recs2) - 1 and [last, "midday"] in [[r["date"], r["session"]] for r in pub2]
      and [last, "evening"] not in [[r["date"], r["session"]] for r in pub2], "A-HOLDOUT-2S",
      "published set wrong on a two-session stream")
    prev = sorted({r["date"] for r in recs2})[-2]
    _p3, out3 = ps.split_published(recs2, 3)
    A(sorted((r["date"], r["session"]) for r in out3)
      == sorted([(prev, "evening"), (last, "midday"), (last, "evening")]), "A-HOLDOUT-2S",
      str([(r["date"], r["session"]) for r in out3]))


def _rule(fn):
    try:
        fn()
    except ps.PracticePathError as e:
        return e.rule
    except Exception as e:  # noqa: BLE001
        return f"other:{type(e).__name__}"
    return None


@gate
def test_refuse_truth_in_workspace():
    """A truth folder inside (or equal to, or holding) the workspace is refused before anything
    is written, links resolved first."""
    base = _fresh("overlap")
    ws = base / "ws"
    for tr in (ws / "truth", ws, base):
        A(_rule(lambda: ps.check_output_dirs(str(ws), str(tr))) == "overlap", "A-OVERLAP", str(tr))
    A(_rule(lambda: ps.write_practice(midday(5), str(ws), str(ws / "truth"))) == "overlap",
      "A-OVERLAP", "write_practice")
    A(not ws.exists(), "A-NOWRITE", "something was written before the refusal")
    # a link that looks separate but resolves into the workspace
    ws.mkdir()
    (base / "vault_link").symlink_to(ws / "hidden")
    A(_rule(lambda: ps.check_output_dirs(str(ws), str(base / "vault_link"))) == "overlap",
      "A-LINK", "linked truth folder inside the workspace accepted")
    A(_rule(lambda: ps.write_practice(midday(5), str(ws), str(base / "vault_link"))) == "overlap"
      and os.listdir(ws) == [], "A-NOWRITE", "linked truth folder: something written")
    A(_rule(lambda: ps.check_output_dirs(str(ws), str(base / "vault"))) is None, "A-OVERLAP",
      "a separate truth folder is refused")


@gate
def test_refuse_real_stream():
    """No real-stream path: predictions/, the daily3 dataset files at the repo root or data/,
    the outcome-known log; links resolved first. Pure checks (nothing is written)."""
    base = _fresh("real")
    rs = ps.real_stream_paths()
    A(rs["repo"] == REPO.resolve(), "A-REAL", str(rs))
    for p in (REPO / "predictions", REPO / "predictions" / "outcome_known.jsonl",
              REPO / "daily3.json", REPO / "daily3_current.json", REPO / "data" / "daily3.json",
              REPO / "daily3-20261203T000000000000Z-0123456789ab.json"):
        A(ps.is_real_stream_path(p.resolve()), "A-REAL", f"{p} not seen as real")
    for p in (WORK / "daily3.json", REPO / "data" / "practice" / "x" / "daily3_practice.json",
              REPO / "daily3.jsonl"):
        A(not ps.is_real_stream_path(p.resolve()), "A-REAL", f"{p} seen as real")
    tr = base / "vault"
    for ws in (REPO / "predictions", REPO / "predictions" / "x", REPO, REPO / "data"):
        A(_rule(lambda: ps.check_output_dirs(str(ws), str(tr))) == "real_stream", "A-REAL",
          f"workspace {ws}")
        A(_rule(lambda: ps.check_output_dirs(str(tr), str(ws))) == "real_stream", "A-REAL",
          f"truth folder {ws}")
    # links inside data/ that resolve to a real-stream path (predictions/ need not exist)
    (base / "pred_link").symlink_to(REPO / "predictions")
    (base / "repo_link").symlink_to(REPO)
    for ln in ("pred_link", "repo_link"):
        A(_rule(lambda: ps.check_output_dirs(str(base / ln), str(tr))) == "real_stream", "A-LINK",
          f"{ln} accepted as a workspace")
        A(_rule(lambda: ps.check_output_dirs(str(base / "ws"), str(base / ln))) == "real_stream",
          "A-LINK", f"{ln} accepted as a truth folder")
    A(_rule(lambda: ps.check_output_dirs(str(base / "pred_link" / "sub"), str(tr))) == "real_stream",
      "A-LINK", "path under a link to predictions/ accepted")


@gate
def test_refuse_outside_data():
    base = _fresh("outside")
    for d in (REPO / "docs" / "nope", Path("/tmp") / "practice_nope", REPO / "datax" / "w"):
        A(_rule(lambda: ps.check_output_dirs(str(d), str(base / "vault"))) == "outside_data",
          "A-OUTDIR", f"workspace {d}")
        A(_rule(lambda: ps.check_output_dirs(str(base / "ws"), str(d))) == "outside_data",
          "A-OUTDIR", f"truth folder {d}")
    A(not (REPO / "docs" / "nope").exists(), "A-NOWRITE", "docs/nope created")


@gate
def test_no_clobber():
    base = _fresh("clobber")
    decoy = base / "decoy.json"
    decoy.write_text("DECOY\n")
    ws, tr = base / "ws", base / "vault"
    ws.mkdir()
    (ws / ps.WORKSPACE_FILE).symlink_to(decoy)
    A(_rule(lambda: ps.write_practice(midday(5), str(ws), str(tr))) in ("exists", "link"), "A-EXISTS",
      "a planted link at the workspace file is not refused")
    A(decoy.read_text() == "DECOY\n" and not tr.exists(), "A-EXISTS", "written through the link")
    A(raises(lambda: ps._create(ws / ps.WORKSPACE_FILE, b"x"), FileExistsError), "A-EXCL",
      "_create follows an existing link")
    A(decoy.read_text() == "DECOY\n", "A-EXCL", "decoy overwritten")
    # a second run into the same folders is refused, the first run's bytes kept
    ws2, tr2 = base / "ws2", base / "vault2"
    ps.write_practice(midday(5), str(ws2), str(tr2))
    before = (tr2 / ps.MANIFEST_FILE).read_bytes()
    A(_rule(lambda: ps.write_practice(midday(6), str(ws2), str(tr2))) == "exists", "A-EXISTS",
      "second run not refused")
    A((tr2 / ps.MANIFEST_FILE).read_bytes() == before, "A-EXISTS", "manifest rewritten")


@gate
def test_cli():
    base = _fresh("cli")
    spec = base / "spec.json"
    spec.write_text(json.dumps(midday(12)))
    ws, tr = base / "ws", base / "vault"
    py = [sys.executable, "-I", str(MOD_PATH), "--spec", str(spec)]
    # the refusal path runs in this process, so a mutant of main() is exercised
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = ps.main(["--spec", str(spec), "--workspace", str(ws), "--truth-dir", str(ws / "t")])
    A(rc == 2 and "overlap" in err.getvalue() and not ws.exists(), "A-CLI-REFUSE",
      f"rc {rc} {err.getvalue()[-200:]}")
    p = subprocess.run(py + ["--workspace", str(ws), "--truth-dir", str(tr), "--holdout", "2"],
                       capture_output=True, text=True, timeout=120)
    A(p.returncode == 0, "A-CLI", p.stderr[-300:])
    out = json.loads(p.stdout)
    A(out["published_records"] == 10 and out["held_out_records"] == 2, "A-CLI", str(out))
    A("12345" not in p.stdout and "seed" not in p.stdout, "A-CLI", "seed printed on stdout")
    # fix pass 1 (attack s90ax #9): a spec that is not JSON, or missing, is REFUSED rc 2
    bad = base / "bad_spec.json"
    bad.write_text("not json\n")
    for sp_path in (bad, base / "no_such_spec.json"):
        rc, err, _o = _main(["--spec", str(sp_path), "--workspace", str(base / "wsb"),
                             "--truth-dir", str(base / "trb")])
        A(rc == 2 and err.startswith("REFUSED: ") and not (base / "wsb").exists()
          and not (base / "trb").exists(), "A-CLI-SPEC", f"rc {rc} {err[-200:]}")
    # fix pass 1 (#7): a plain file named controls in the truth folder: REFUSED rc 2, nothing
    # written (the old code left an empty workspace and a traceback)
    trc = base / "trc"
    trc.mkdir()
    (trc / ps.CONTROLS_DIR).write_text("plain file\n")
    rc, err, _o = _main(["--spec", str(spec), "--workspace", str(base / "wsc"), "--truth-dir",
                         str(trc), "--controls-seed", "3"])
    A(rc == 2 and "not_a_folder" in err and not (base / "wsc").exists()
      and sorted(os.listdir(trc)) == [ps.CONTROLS_DIR], "A-NOTDIR", f"rc {rc} {err[-200:]}")
    # fix pass 1 (#6): a workspace that already holds something is accepted, and the run says so
    wsn = base / "wsn"
    wsn.mkdir()
    (wsn / "stale.txt").write_text("old\n")
    rc, err, _o = _main(["--spec", str(spec), "--workspace", str(wsn), "--truth-dir", str(base / "trn")])
    A(rc == 0 and json.loads((base / "trn" / ps.MANIFEST_FILE).read_text())["workspace_preexisting"]
      == ["stale.txt"], "A-WS-PRE", f"rc {rc}; manifest does not record the workspace's earlier entries")
    A("NOTE: the workspace already held 1 other entries" in err and "stale.txt" in err,
      "A-CLI-NOTE", f"rc {rc} {err[-200:]}")


@gate
def test_refuse_links():
    """Fix pass 1 (attack s90ax #1, #6): a link at or under either folder is refused before
    anything is written, and never followed."""
    base = _fresh("links")
    decoy = base / "decoy_dir"
    decoy.mkdir()
    # #1: a controls link inside an existing truth folder (the attack pointed it at predictions/)
    ws, tr = base / "ws1", base / "vault1"
    tr.mkdir()
    (tr / ps.CONTROLS_DIR).symlink_to(decoy)
    A(_rule(lambda: ps.write_practice(midday(5), str(ws), str(tr), controls_seed=3)) == "link",
      "A-LINK-CTRL", "a controls link in the truth folder is followed")
    A(os.listdir(decoy) == [] and not ws.exists() and sorted(os.listdir(tr)) == [ps.CONTROLS_DIR],
      "A-LINK-CTRL", "written through the controls link")
    pred = REPO / "predictions"
    pred_existed = pred.exists()
    tr_p = base / "vault_p"
    tr_p.mkdir()
    (tr_p / ps.CONTROLS_DIR).symlink_to(pred)       # dangling if predictions/ is absent
    A(_rule(lambda: ps.write_practice(midday(5), str(base / "ws_p"), str(tr_p), controls_seed=3))
      == "link" and pred.exists() == pred_existed
      and not os.path.lexists(pred / "daily3_shuffled.json"), "A-LINK-CTRL",
      "controls link to predictions/ not refused")
    # a link deeper in the truth folder, not on an output path
    tr2 = base / "vault2"
    (tr2 / "a" / "b").mkdir(parents=True)
    (tr2 / "a" / "b" / "x").symlink_to(decoy)
    A(_rule(lambda: ps.write_practice(midday(5), str(base / "ws2"), str(tr2))) == "link",
      "A-LINK-TREE", "a link deep in the truth folder accepted")
    # #6: a link inside the workspace that points at the truth folder
    ws3, tr3 = base / "ws3", base / "vault3"
    ws3.mkdir()
    (ws3 / "peek").symlink_to(Path("..") / "vault3")
    A(_rule(lambda: ps.write_practice(midday(5), str(ws3), str(tr3))) == "link"
      and not tr3.exists() and os.listdir(ws3) == ["peek"], "A-LINK-TREE",
      "a workspace link to the truth folder accepted")
    # the folder as given is a link (to a folder that would otherwise pass every check)
    real_ws = base / "real_ws"
    (base / "ws_link").symlink_to(real_ws)
    A(_rule(lambda: ps.write_practice(midday(5), str(base / "ws_link"), str(base / "vault4"))) == "link"
      and not real_ws.exists() and not (base / "vault4").exists(), "A-LINK-AT",
      "a workspace given as a link accepted")
    (base / "tr_link").symlink_to(base / "real_tr")
    A(_rule(lambda: ps.write_practice(midday(5), str(base / "ws5"), str(base / "tr_link"))) == "link"
      and not (base / "real_tr").exists() and not (base / "ws5").exists(), "A-LINK-AT",
      "a truth folder given as a link accepted")


@gate
def test_refuse_not_a_folder():
    """Fix pass 1 (attack s90ax #2, #7): a folder path that is, or sits under, an existing file
    is REFUSED before anything is written (the old code crashed in mkdir)."""
    base = _fresh("notdir")
    f = base / "afile"
    f.write_text("x\n")
    for ws in (f, f / "sub"):
        A(_rule(lambda: ps.write_practice(midday(5), str(ws), str(base / "vault"))) == "not_a_folder"
          and not (base / "vault").exists(), "A-NOTDIR", f"workspace {ws}")
        A(_rule(lambda: ps.write_practice(midday(5), str(base / "ws"), str(ws))) == "not_a_folder"
          and not (base / "ws").exists(), "A-NOTDIR", f"truth folder {ws}")
    A(f.read_text() == "x\n", "A-NOTDIR", "file changed")


@gate
def test_refuse_dataset_named_folder():
    """Fix pass 1 (attack s90ax #2): a folder that is, or sits under, a path named like a real
    draws file is refused, whether or not that file exists. Pure checks: nothing is created at
    those paths (the test never makes a daily3*.json name under the repository)."""
    data = REPO / "data"
    tr = WORK / "vault"
    for d in (data / "daily3.json", data / "daily3.json" / "sub", data / "daily3_current.json",
              REPO / "daily3.json" / "x"):
        A(_rule(lambda: ps.check_output_dirs(str(d), str(tr))) == "real_stream", "A-REAL-NAME",
          f"workspace {d}")
        A(_rule(lambda: ps.check_output_dirs(str(WORK / "ws"), str(d))) == "real_stream",
          "A-REAL-NAME", f"truth folder {d}")
        A(_rule(lambda: ps.write_practice(midday(5), str(d), str(tr))) == "real_stream"
          and not tr.exists(), "A-REAL-NAME", f"write_practice {d}")
    A(not os.path.isdir(data / "daily3.json"), "A-REAL-NAME", "data/daily3.json made a folder")


def _main(args):
    """ps.main in this process (so a mutant of main() is exercised); an exception is returned as
    rc "exc:<type>" so a crash fails the credited assertion instead of the whole gate."""
    err, out = io.StringIO(), io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
        try:
            rc = ps.main(args)
        except Exception as e:  # noqa: BLE001
            rc = f"exc:{type(e).__name__}"
    return rc, err.getvalue(), out.getvalue()


def _sources_text(rel):
    return (REPO / rel).read_text(encoding="utf-8")


@gate
def test_real_stream_names_from_sources():
    """The real-stream names are checked against the committed files that define them."""
    m = re.search(r'^DEFAULT_OUTCOME_KNOWN = "([^"]+)"', _sources_text("chapter_13_diagnostics.py"), re.M)
    A(m and m.group(1).split("/")[0] == ps.REAL_PREDICTIONS_DIR, "A-NAMES", "chapter_13_diagnostics")
    st = _sources_text("scripts/stage_release.py")
    for key in ("OUTCOME_KNOWN_REL", "POOL_GRADES_REL", "RELEASE_RECORD_REL"):
        m = re.search(rf'^{key} = "([^"]+)"', st, re.M)
        A(m and m.group(1).split("/")[0] == ps.REAL_PREDICTIONS_DIR, "A-NAMES", key)
    m = re.search(r'^CANDIDATE_POINTER_NAME = "([^"]+)"', st, re.M)
    A(m and ps.is_real_stream_path(REPO.resolve() / m.group(1)), "A-NAMES", "candidate pointer")
    da = _sources_text("miner/dataset_authority.py")
    for key in ("POINTER_MANIFEST_NAME", "LEGACY_ALIAS_NAME"):
        m = re.search(rf'^{key} = "([^"]+)"', da, re.M)
        A(m and ps.is_real_stream_path(REPO.resolve() / m.group(1)), "A-NAMES", key)
    A(re.search(r'r"\^daily3-', da) is not None, "A-NAMES", "version file grammar no longer daily3-")
    A("data/daily3.json" in _sources_text("digit_sequential_sieve.py"), "A-NAMES",
      "digit_sequential_sieve default moved")


def _git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=120)


@gate
def test_opt_in_no_importer():
    """Allow the practice runner and the workspace-guarded approval caller."""
    runner = "scripts/practice/run_practice_loop.py"
    p = _git("grep", "--untracked", "-l", "-I", "-E",
             r"practice_streams|scripts/practice|run_practice_loop",
             "--", "*.py", "*.sh", "agent_manifests", "configs", ":!docs",
             ":!scripts/practice/practice_streams.py", ":!tests/test_practice_streams.py",
             ":!tests/test_practice_loop_item54.py", ":!tests/test_why_report_flags.py",
             ":!tests/test_stage_release_k3.py",
             ":!tests/test_play_once.py", ":!tests/test_practice_random_control.py",
             ":!tests/test_practice_loop_aligned_s911a.py", ":!tests/test_sequence_alignment_lines_s913a.py",
             ":!data", ":!logs", ":!inputs_launcher")
    A(p.returncode in (0, 1), "A-OPTIN", p.stderr)
    A(p.stdout.split() == ["agents/watcher_agent.py", "agents/watcher_loop.py",
                           "scripts/practice/play_once.py", "scripts/practice/random_control.py", runner],
      "A-OPTIN", f"named by: {p.stdout.split()}")
    tree = ast.parse((REPO / runner).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names]
            if isinstance(node, ast.ImportFrom):
                names.append(node.module or "")
            A(all("practice_streams" not in name.split(".") for name in names),
              "A-OPTIN", "direct practice_streams import")
    generate = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "generate")
    setup = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "setup")
    nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == "load_generator"]
    A(len(nodes) == 1 and nodes[0] in ast.walk(generate), "A-OPTIN", "generator load outside setup")
    loads = [node for node in ast.walk(tree)
             if isinstance(node, ast.Name) and node.id == "generate"]
    A(len(loads) == 1 and loads[0] in ast.walk(setup), "A-OPTIN", "generator can run outside setup")


# Fix pass 1 (attack s90ax #10): the build's base, pinned. HEAD would contain the landing after
# the commit and the gate would compare the tree to itself.
PINNED_BASE = "f66b534"
# Fix pass 2 (task s90g-gatefix): the files the landing may add, named exactly. Kept apart from
# LANDING_FILES so the gate checks the list itself and is not checking a constant against itself.
EXPECTED_LANDING = ("scripts/practice/practice_streams.py", "tests/test_practice_streams.py",
                    "docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md",
                    "docs/drafts/item6_v1/READY_s90a-practice-lib_20261204.md")


def _r_mut(mid):
    """True when repo-state mutant mid is active (records that its code ran)."""
    return MUTANT == mid and _mut_hit(mid)


def _scratch_base_with(rev, path):
    """Repo-state mutant PR1: a real tree object equal to rev plus the landing file at path,
    written to a scratch object folder under WORK (git alternates; the repo's objects, index
    and refs are not written). Probing it is probing a base that already tracks path."""
    objs = (REPO / _git("rev-parse", "--git-path", "objects").stdout.strip()).resolve()
    (WORK / "pr1_objects").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GIT_OBJECT_DIRECTORY=str(WORK / "pr1_objects"),
               GIT_ALTERNATE_OBJECT_DIRECTORIES=str(objs), GIT_INDEX_FILE=str(WORK / "pr1_index"))
    run = lambda *a: subprocess.run(["git", *a], cwd=REPO, env=env, capture_output=True,
                                    text=True, timeout=120, check=True).stdout.strip()
    run("read-tree", rev)
    blob = run("hash-object", "-w", "--", path)
    run("update-index", "--add", "--cacheinfo", f"100644,{blob},{path}")
    return run("write-tree"), env


@gate
def test_default_path_unchanged():
    """The practice landing is purely additive (fix pass 2, task s90g-gatefix). Against
    PRACTICE_PRISTINE_REV (default the pinned base f66b534): (1) no file on the landing list
    exists at that revision (git cat-file -e), so the landing adds files and edits none, and every
    one exists in the tree; (2) the list is exactly the library, its test, its design doc and its
    READY report, and every file present under scripts/practice/ is on it. Files outside the list
    are not compared: other work on main moves them. That nothing outside the tool names it is
    test_opt_in_no_importer [A-OPTIN]."""
    rev = os.environ.get("PRACTICE_PRISTINE_REV", PINNED_BASE)
    A(_git("rev-parse", "--verify", "--quiet", rev + "^{commit}").returncode == 0, "A-PRISTINE",
      f"pinned base {rev} not found")
    landing = tuple(LANDING_FILES)
    if _r_mut("PR4"):                         # the list drifts: one more file allowed
        landing = landing + ("scripts/practice/__init__.py",)
    # (2a) the list is exactly the four named files
    A(sorted(landing) == sorted(EXPECTED_LANDING) and len(set(landing)) == len(landing),
      "A-PRISTINE", f"landing list is not exactly {list(EXPECTED_LANDING)}: {list(landing)}")
    # (1) each listed file is new: absent at the base, present in the tree
    probe, env = rev, None
    if _r_mut("PR1"):                         # the base already tracks a landing file: an edit
        probe, env = _scratch_base_with(rev, "tests/test_practice_streams.py")
    for f in landing:
        q = subprocess.run(["git", "cat-file", "-e", f"{probe}:{f}"], cwd=REPO, env=env,
                           capture_output=True, text=True, timeout=120)
        A(q.returncode != 0, "A-PRISTINE", f"{f} exists at {rev}: the landing edits it")
    present = [f for f in landing if os.path.isfile(REPO / f) and not os.path.islink(REPO / f)]
    if _r_mut("PR3"):                         # a listed file not delivered
        present = [f for f in present if not f.startswith("docs/drafts/masking_v1/")]
    A(sorted(present) == sorted(landing), "A-PRISTINE",
      f"landing files missing from the tree: {sorted(set(landing) - set(present))}")
    # (2b) nothing else under scripts/practice/ (tracked, or untracked and not ignored)
    p = _git("ls-files", "--cached", "--others", "--exclude-standard", "--", "scripts/practice")
    A(p.returncode == 0, "A-PRISTINE", p.stderr)
    under = p.stdout.split()
    if _r_mut("PR2"):                         # an extra module added beside the library
        under = under + ["scripts/practice/extra_tool.py"]
    extra = sorted(f for f in under if f not in (*landing, "scripts/practice/play_once.py", "scripts/practice/random_control.py",
                                                     "scripts/practice/run_practice_loop.py"))
    A(extra == [], "A-PRISTINE", f"files under scripts/practice/ not on the landing list: {extra}")


# ===================================================================== MUTANTS ==============
# id: (old text, new text, credited gate, credited tag, what it breaks). PM ids from the branch
# runner (PM24 retired with the single out_dir); PW ids are new with the workspace split.
MUTANTS = {
    "PM1": ("        st.burn(pre + anom)",
            "        st.burn((pre + anom) if (_MUT_HIT(\"PM1\") and idx == order[0]) else 0)",
            "test_known_answer_skip", "A-KA-SKIP3", "skip applied once, as java_lcg_cpu does, not between draws (P1)"),
    "PM2": ("        v = self._buf[self.burn_in + i]",
            "        v = self._buf[(0 if _MUT_HIT(\"PM2\") else self.burn_in) + i]",
            "test_identity_matches_registry", "A-BURN", "burn_in ignored"),
    "PM3": ("    return 100 * d[0] + 10 * d[1] + d[2], used",
            "    return (_MUT_HIT(\"PM3\") and 100 * d[2] + 10 * d[1] + d[0]), used",
            "test_per_digit", "A-PD-MOD", "composite joined lsb-first by default (M3)"),
    "PM4": ("        stream.phase_done = True",
            "        stream.phase_done = not _MUT_HIT(\"PM4\")",
            "test_per_digit", "A-PD-PHASE", "phase dropped before every draw, not once (M4)"),
    "PM5": ("            return (v * 10) >> 32",
            "            return ((_MUT_HIT(\"PM5\") and (v * 10) >> 31)) % 10",
            "test_per_digit", "A-PD-HI", "hi rule wrong (M1)"),
    "PM6": ("            if v >= (1 << 32):\n                raise PracticeSpecError(f\"{stream.family}: output {v} has more than 32 bits; \"",
            "            if _MUT_HIT(\"PM6\") and False:\n                raise PracticeSpecError(f\"{stream.family}: output {v} has more than 32 bits; \"",
            "test_per_digit", "A-PD-HI-64", "hi rule applied to 64-bit outputs"),
    "PM7": ("            if v < limit:\n                return v % 1000, used",
            "            if _MUT_HIT(\"PM7\") or v < limit:\n                return v % 1000, used",
            "test_reject_and_range", "A-REJ", "reject1000 never rejects"),
    "PM8": ("        if self.output_range is not None and v >= self.output_range:",
            "        if _MUT_HIT(\"PM8\") and False:",
            "test_reject_and_range", "A-RANGE-OVER", "output above the declared range accepted"),
    "PM9": ("    if needs_range:",
            "    if _MUT_HIT(\"PM9\") and False:",
            "test_reject_and_range", "A-RANGE-DECL", "range-dependent construction without a declared range"),
    "PM10": ("            if math.gcd(t[\"a\"], 1000) != 1:",
             "            if _MUT_HIT(\"PM10\") and False:",
             "test_transforms", "A-AFF-GCD", "non-bijective affine map accepted"),
    "PM11": ("            x = 100 * d[p[0]] + 10 * d[p[1]] + d[p[2]]",
             "            x = (_MUT_HIT(\"PM11\") and 100 * d[p[1]] + 10 * d[p[0]] + d[p[2]])",
             "test_transforms", "A-PERM", "digit permutation applied wrongly"),
    "PM12": ("            mi = s[\"assignment\"][\"map\"].get(sess)",
             "            mi = 0 if _MUT_HIT(\"PM12\") else s[\"assignment\"][\"map\"].get(sess)",
             "test_sessions_two_machines", "A-SESS-ISO", "session map ignored; all sessions on machine 0"),
    "PM13": ("        if every is not None and sessions_on[mi] > 0 and sessions_on[mi] % every == 0:",
             "        if _MUT_HIT(\"PM13\") and False:",
             "test_reseed", "A-RESEED", "reseed never happens"),
    "PM14": ("        sess = sorted(cal[\"sessions\"], key=_SESSION_TIME_ORDER.__getitem__)",
             "        sess = sorted(cal[\"sessions\"]) if _MUT_HIT(\"PM14\") else None",
             "test_chronological_consumption", "A-CHRONO", "generator consumes evening before midday (P5)"),
    "PM15": ("        records.sort(key=_daily3_key)",
             "        _MUT_HIT(\"PM15\")",
             "test_format_and_loader", "A-FMT-ORDER", "file not written in daily3 sort order (P5)"),
    "PM16": ("        if set(r) != {\"date\", \"session\", \"draw\"}:",
             "        if _MUT_HIT(\"PM16\") and not {\"date\", \"session\", \"draw\"} <= set(r):",
             "test_format_and_loader", "A-FMT-FULLSTATE", "extra keys such as full_state accepted (P2)"),
    "PM17": ("not 0 <= r[\"draw\"] <= 999:",
             "not 0 <= r[\"draw\"] <= (1000 if _MUT_HIT(\"PM17\") else 999):",
             "test_format_and_loader", "A-FMT-RANGE", "draw 1000 accepted"),
    "PM18": ("        if isinstance(r[\"draw\"], bool) or not isinstance(",
             "        if (_MUT_HIT(\"PM18\") and False) or not isinstance(",
             "test_format_and_loader", "A-FMT-RANGE", "bool accepted as a draw"),
    "PM19": ("            if k not in default and not free:",
             "            if _MUT_HIT(\"PM19\") and False:",
             "test_fail_closed", "A-UNKNOWN-KEY", "unknown spec keys accepted (P3)"),
    "PM20": ("        if \"reverse\" in m2[\"family\"]:",
             "        if _MUT_HIT(\"PM20\") and False:",
             "test_fail_closed", "A-REVERSE", "reverse sieve entry accepted as a generator"),
    "PM21": ("    n_rep = int(round(s[\"noise\"][\"replace_frac\"] * n))",
             "    n_rep = int(s[\"noise\"][\"replace_frac\"] * n * (0.5 if _MUT_HIT(\"PM21\") else 1))",
             "test_noise", "A-NOISE-REP", "replacement count not the declared fraction"),
    "PM22": ("               for i in range(n) if i not in drop]",
             "               for i in range(n) if _MUT_HIT(\"PM22\") or i not in drop]",
             "test_noise", "A-NOISE-DROP", "declared drops not applied"),
    "PM23": ("    perm = rng.permutation(len(vals))",
             "    perm = (_MUT_HIT(\"PM23\") and list(range(len(vals))))",
             "test_controls", "A-SHUF-ORDER", "shuffled control not shuffled"),
    "PM25": ("        st.ref_seed = (seed ^ JAVA_SCRAMBLE) & ((1 << 48) - 1)",
             "        st.ref_seed = (_MUT_HIT(\"PM25\") and seed)",
             "test_seed_transform_and_m19", "A-SCRAMBLE", "java seed scramble not applied (M17)"),
    "PM26": ("                                      digit_order=digit_order, phase=phi)",
             "                                      digit_order=digit_order, phase=(0 if _MUT_HIT(\"PM26\") else phi))",
             "test_rung0", "A-R0-PHASE", "rung-0 b arms all at phase 0"),
    "PM27": ("            sp[\"name\"] = f\"{base['name']}_b_{rule}_phi{phi}\"",
             "            sp[\"name\"] = f\"{base['name']}_b_{rule}_phi{phi}\"\n"
             "            sp[\"machines\"][0][\"burn_in\"] += 1 if _MUT_HIT(\"PM27\") else 0",
             "test_rung0", "A-R0-SAME", "rung-0 arms differ in more than construction"),
    "PM28": ("        return int(rng.integers(lo, hi + 1))",
             "        return int(rng.integers(lo, hi + (2 if _MUT_HIT(\"PM28\") else 1)))",
             "test_variable_skip", "A-VAR-RANGE", "uniform gap exceeds its declared upper bound"),
    "PM29": ("        if cons[\"anomaly\"][\"prob\"] > 0.0 and rng_var.random() < cons[\"anomaly\"][\"prob\"]:",
             "        if _MUT_HIT(\"PM29\") and False:",
             "test_variable_skip", "A-ANOMALY", "declared anomalies never injected"),
    "PM30": ("            mi = int(rng_assign.choice(len(machines), p=s[\"assignment\"][\"p\"]))",
             "            mi = (_MUT_HIT(\"PM30\") and 0)",
             "test_coin_assignment", "A-COIN-P", "coin assignment ignores p"),
    "PM31": ("        st.burn(post)",
             "        _MUT_HIT(\"PM31\")",
             "test_variable_skip", "A-VAR-IDX", "post units not burned"),
    "PM32": ("                         \"evening\": {\"pre\": evening_pre, \"post\": 33 - evening_pre,",
             "                         \"evening\": {\"pre\": evening_pre, \"post\": (_MUT_HIT(\"PM32\") and 36) - evening_pre,",
             "test_pm_tight", "A-PMT-STRIDE", "evening stride not tight_12 (36 raw)"),
    "PM33": ("                         \"midday\": {\"pre\": 3, \"post\": 0, \"anomaly\": dict(zero)},",
             "                         \"midday\": {\"pre\": 3 if not _MUT_HIT(\"PM33\") else 0, \"post\": 3, \"anomaly\": dict(zero)},",
             "test_pm_tight", "A-PMT-PHASE", "midday pre-test burned after the draw, not before"),
    "PM34": ("    if evening_pre > 33:",
             "    if _MUT_HIT(\"PM34\") and False:",
             "test_pm_tight", "A-PMT-BOUND", "evening_pre above the stride accepted"),
    "PM35": ("            bits = v >> 1\n",
             "            bits = v >> (2 if _MUT_HIT(\"PM35\") else 1)\n",
             "test_java_nextint", "A-JNI", "java nextInt reads next(30), not next(31)"),
    "PM36": ("                raise PracticeSpecError(f\"{stream.family}: java_nextint needs 32-bit outputs, got {v}\")",
             "                _MUT_HIT(\"PM36\")",
             "test_java_nextint", "A-JNI-64", "java_nextint silently applied to 64-bit outputs"),
    "PM37": ("    if n > limit:\n        raise RejectionLimitError",
             "    if _MUT_HIT(\"PM37\") and False:\n        raise RejectionLimitError",
             "test_java_nextint", "A-REJ-CAP", "rejection loops unbounded"),
    # ---- workspace / truth split (new)
    "PW1": ("        if _within(d, rs[\"predictions\"]) or _within(rs[\"predictions\"], d) or d == rs[\"data\"]:",
            "        if _MUT_HIT(\"PW1\") and False:",
            "test_refuse_real_stream", "A-REAL", "a real-stream folder is not refused as one"),
    "PW2": ("    return (p.parent in (rs[\"repo\"], rs[\"data\"]) and p.name.startswith(REAL_DATASET_PREFIX)",
            "    return _MUT_HIT(\"PW2\") and False and (p.parent in (rs[\"repo\"], rs[\"data\"]) and p.name.startswith(REAL_DATASET_PREFIX)",
            "test_refuse_real_stream", "A-REAL", "daily3 dataset files not seen as real-stream paths"),
    "PW3": ("        if not (rs[\"data\"] in d.parents):",
            "        if _MUT_HIT(\"PW3\") and False:",
            "test_refuse_outside_data", "A-OUTDIR", "folders outside data/ accepted"),
    "PW4": ("    if _within(tr, ws) or _within(ws, tr):",
            "    if _MUT_HIT(\"PW4\") and False:",
            "test_refuse_truth_in_workspace", "A-OVERLAP", "truth folder inside the workspace accepted"),
    "PW5": ("    ws, tr = Path(workspace).resolve(), Path(truth_dir).resolve()",
            "    ws, tr = (Path(workspace).absolute(), Path(truth_dir).absolute()) if _MUT_HIT(\"PW5\") else None",
            "test_refuse_truth_in_workspace", "A-LINK", "links not resolved before the checks"),
    "PW6": ("    ws, tr = check_output_dirs(workspace, truth_dir)\n",
            "    Path(workspace).mkdir(parents=True, exist_ok=True) if _MUT_HIT(\"PW6\") else None\n"
            "    ws, tr = check_output_dirs(workspace, truth_dir)\n",
            "test_refuse_truth_in_workspace", "A-NOWRITE", "a folder is created before the refusal"),
    "PW7": ("            if os.path.lexists(d / name):",
            "            if _MUT_HIT(\"PW7\") and False:",
            "test_no_clobber", "A-EXISTS", "existing outputs not refused up front"),
    "PW8": ("    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)",
            "    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if _MUT_HIT(\"PW8\") else os.O_EXCL), 0o644)",
            "test_no_clobber", "A-EXCL", "an existing file or link is overwritten"),
    "PW9": ("    files_ws = {WORKSPACE_FILE: _dumps_daily3(published)}",
            "    files_ws = {WORKSPACE_FILE: _dumps_daily3(records if _MUT_HIT(\"PW9\") else published)}",
            "test_write_split", "A-WS-PUB", "held-out draws reach the workspace"),
    "PW10": ("    held = {(r[\"date\"], r[\"session\"]) for r in chrono[len(chrono) - holdout:]} if holdout else set()",
             "    held = {(r[\"date\"], r[\"session\"]) for r in chrono[:holdout]} if (_MUT_HIT(\"PW10\") and holdout) else set()",
             "test_write_split", "A-WS-PUB", "the first draws are held out, not the last"),
    "PW11": ("        files_tr[f\"{CONTROLS_DIR}/daily3_uniform.json\"] = _dumps_daily3(",
             "        files_ws[\"daily3_uniform.json\"] = b\"[]\\n\" if _MUT_HIT(\"PW11\") else b\"\"\n"
             "        files_tr[f\"{CONTROLS_DIR}/daily3_uniform.json\"] = _dumps_daily3(",
             "test_write_split", "A-WS-ONLY", "a generator-side file lands in the workspace"),
    "PW12": ("    if holdout >= len(records) and holdout > 0:",
             "    if _MUT_HIT(\"PW12\") and False:",
             "test_write_split", "A-HOLDOUT", "a holdout that leaves nothing published accepted"),
    "PW13": ("    except PracticeSpecError as e:\n        print(f\"REFUSED: {e}\", file=sys.stderr, flush=True)\n        return 2",
             "    except PracticeSpecError as e:\n        print(f\"REFUSED: {e}\", file=sys.stderr, flush=True)\n        return 2 if not _MUT_HIT(\"PW13\") else 0",
             "test_cli", "A-CLI-REFUSE", "the CLI exits 0 on a refusal"),
    # ---- fix pass 1 (attack s90ax)
    "PW14": ("    return (rec[\"date\"], _SESSION_TIME_ORDER[rec[\"session\"]])",
             "    return (rec[\"date\"], (1 - _SESSION_TIME_ORDER[rec[\"session\"]]) if _MUT_HIT(\"PW14\") else 0)",
             "test_write_split", "A-HOLDOUT-2S", "midday and evening swapped in the holdout order (#3, X1)"),
    "PW15": ("            if is_real_stream_path(a):",
             "            if _MUT_HIT(\"PW15\") and False:",
             "test_refuse_dataset_named_folder", "A-REAL-NAME", "a folder named like a draws file accepted (#2)"),
    "PW16": ("        if os.path.lexists(a) and not a.is_dir():",
             "        if _MUT_HIT(\"PW16\") and False:",
             "test_refuse_not_a_folder", "A-NOTDIR", "a folder path at or under a file crashes (#2, #7)"),
    "PW17": ("    if g.is_symlink():",
             "    if _MUT_HIT(\"PW17\") and False:",
             "test_refuse_links", "A-LINK-AT", "a folder given as a link accepted (#1)"),
    "PW18": ("            if os.path.islink(os.path.join(root, n)):",
             "            if _MUT_HIT(\"PW18\") and False:",
             "test_refuse_links", "A-LINK-CTRL", "a link under a folder followed (#1, #6)"),
    "PW19": ("            if os.path.lexists(p) and not p.is_dir():",
             "            if _MUT_HIT(\"PW19\") and False:",
             "test_cli", "A-NOTDIR", "a plain file named controls crashes (#7)"),
    "PW20": ("        except (OSError, ValueError) as e:",
             "        except (() if _MUT_HIT(\"PW20\") else (OSError, ValueError)) as e:",
             "test_cli", "A-CLI-SPEC", "a spec that is not JSON crashes (#9)"),
    "PW21": ("    if m[\"workspace_preexisting\"]:",
             "    if _MUT_HIT(\"PW21\") and False:",
             "test_cli", "A-CLI-NOTE", "a non-empty workspace is not reported (#6)"),
    "PW22": ("                \"workspace_preexisting\": ws_before,",
             "                \"workspace_preexisting\": [] if _MUT_HIT(\"PW22\") else ws_before,",
             "test_cli", "A-WS-PRE", "the manifest drops the workspace's earlier entries (#6)"),
    # ---- fix pass 2 (task s90g-gatefix): repo-state mutants of the landing, no library text
    # (old text None). Each is applied inside test_default_path_unchanged by _r_mut(id).
    "PR1": (None, None, "test_default_path_unchanged", "A-PRISTINE",
            "a landing-list file is an edit of a file the base already tracks"),
    "PR2": (None, None, "test_default_path_unchanged", "A-PRISTINE",
            "a file added under scripts/practice/ that is not on the landing list"),
    "PR3": (None, None, "test_default_path_unchanged", "A-PRISTINE",
            "a landing-list file not delivered to the tree"),
    "PR4": (None, None, "test_default_path_unchanged", "A-PRISTINE",
            "the landing list allows a file beyond the four named"),
}


# ===================================================================== RUNNER ===============
def run_gates(only=None):
    sel = [g for g in GATES if only is None or g.__name__ == only]
    if not sel:
        print(f"no gate named {only}", flush=True)
        return 2
    WORK.mkdir(parents=True, exist_ok=True)
    fails, status = 0, []
    t0 = time.time()
    for g in sel:
        try:
            g()
            print(f"PASS {g.__name__}", flush=True)
            status.append((g.__name__, "PASS", ""))
        except AssertionError as e:
            fails += 1
            print(f"FAIL {g.__name__}: AssertionError: {e}", flush=True)
            status.append((g.__name__, "FAIL", f"AssertionError: {e}"))
        except Exception as e:  # an unrelated crash is not a credited kill
            fails += 1
            print(f"FAIL {g.__name__}: {type(e).__name__}: {e}", flush=True)
            status.append((g.__name__, "CRASH", f"{type(e).__name__}: {e}"))
            traceback.print_exc()
    print(f"{len(sel) - fails}/{len(sel)} gates pass, {time.time() - t0:.1f} s; scratch {WORK}", flush=True)
    print("RESULT_JSON " + json.dumps({"mutant": MUTANT, "found": MUT_FOUND["n"],
                                       "ran": sorted(MUT_RAN), "status": status}), flush=True)
    return 1 if fails else 0


def _run_one(gate_name, env_extra, work):
    env = dict(os.environ, PRACTICE_SELFTEST_DIR=str(work), CUDA_VISIBLE_DEVICES="", **env_extra)
    if "PRACTICE_MUTANT" not in env_extra:
        env.pop("PRACTICE_MUTANT", None)
    try:
        p = subprocess.run([sys.executable, "-u", __file__, "--only", gate_name], env=env,
                           capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:      # a hang is recorded, never credited as a kill
        return None, "TIMEOUT"
    line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT_JSON ")), None)
    return (json.loads(line[len("RESULT_JSON "):]) if line else None), p.stdout[-400:] + p.stderr[-400:]


def run_mutants(ids=None, workers=None):
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    chosen = {k: v for k, v in MUTANTS.items() if not ids or k in ids}
    src = MOD_PATH.read_text(encoding="utf-8")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        plain = dict(zip(sorted({m[2] for m in chosen.values()}),
                         ex.map(lambda g: _run_one(g, {}, WORK / f"plain_{g}"),
                                sorted({m[2] for m in chosen.values()}))))
    base_ok = {g: bool(r[0]) and all(s[1] == "PASS" for s in r[0]["status"]) for g, r in plain.items()}

    def one(item):
        mid, (old, _new, g, tag, what) = item
        row = {"id": mid, "gate": g, "tag": tag, "breaks": what, "occurrences": 1 if old is None else src.count(old)}
        if not base_ok[g]:
            row["verdict"] = "GATE FAILS UNMUTATED (no verdict)"
            return row
        if row["occurrences"] != 1:
            row["verdict"] = "NOT APPLIED"
            return row
        res, tail = _run_one(g, {"PRACTICE_MUTANT": mid}, WORK / f"mut_{mid}")
        if res is None:
            row["verdict"], row["detail"] = "ERROR", tail
            return row
        st = res["status"][0] if res["status"] else (g, "NONE", "")
        row["ran"] = mid in res["ran"]
        row["detail"] = st[2][:200]
        if res["found"] != 1 or not row["ran"]:
            row["verdict"] = "NOT RUN (mutated code never executed)"
        elif st[1] == "PASS":
            row["verdict"] = "SURVIVED"
        elif st[1] == "FAIL" and f"[{tag}]" in st[2]:
            row["verdict"] = "KILLED"
        else:
            row["verdict"] = "FAILED OTHERWISE"
        return row

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(one, chosen.items()))
    for r in rows:
        print(f"{r['id']:5} {r['verdict']:12} {r['gate']} [{r['tag']}] {r['breaks']}"
              + ("" if r["verdict"] == "KILLED" else f" | {r.get('detail', '')}"), flush=True)
    killed = sum(r["verdict"] == "KILLED" for r in rows)
    WORK.mkdir(parents=True, exist_ok=True)
    rep = {"source_sha256": _sha(src.encode()), "test_sha256": _sha(Path(__file__).read_bytes()),
           "baseline": base_ok, "mutants": rows, "killed": killed, "total": len(rows),
           "seconds": round(time.time() - t0, 1)}
    print("MUTANTS_REPORT_JSON " + json.dumps({k: v for k, v in rep.items() if k != "mutants"}),
          flush=True)
    where = "not kept (temp scratch; set PRACTICE_SELFTEST_DIR to keep it)"
    if not WORK_OWNED:
        (WORK / "mutants_report.json").write_text(json.dumps(rep, indent=2) + "\n")
        where = str(WORK / "mutants_report.json")
    print(f"MUTANTS {killed}/{len(rows)} killed by their credited assertion; {rep['seconds']} s; "
          f"report {where}", flush=True)
    return 0 if killed == len(rows) and all(base_ok.values()) else 1


def main(argv):
    if "--mutants" in argv:
        w = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else None
        ids = [a for a in argv if a in MUTANTS]
        return run_mutants(ids or None, w)
    only = argv[argv.index("--only") + 1] if "--only" in argv else None
    return run_gates(only)


ps = _load_module()

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
