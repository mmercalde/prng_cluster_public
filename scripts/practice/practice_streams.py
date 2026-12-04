#!/usr/bin/env python3
"""
practice_streams.py: practice streams for TFM (stage 2, CPU only, small sizes).

Builds a draw dataset in exactly the daily3.json shape, a list of {"date", "session", "draw"}
(docs/DAILY3_CONSUMER_CONTRACT_v1.md section 2), from generators we choose and masking we
declare, so the whole TFM loop can be run and graded on streams whose construction is known.
Judged only by pool hits and rank on held-out practice draws against k/1000 and against the
shuffled and uniform controls built here. Nothing here tests whether a seed is "found".

Rules this file keeps (design note docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md):
  P1  Raw outputs come only from prng_registry.get_cpu_reference(family), always called with
      skip=0. All skip striding is done here on the host, because java_lcg_cpu applies `skip`
      once rather than between draws (docs/KNOWN_ANSWER_VALIDATION_INVENTORY.md section 5).
      No generator is re-implemented.
  P2  The published dataset carries only date, session and draw. It never carries full_state,
      because every sieve loader would read it instead of draw (contract section 2).
      What generated each record goes to a separate truth file that no pipeline step reads.
  P3  Every masking choice is a declared field in the spec, with a default. Unknown keys are
      refused, and so are out-of-range values.
  P4  Every random choice the masking makes (variable gaps, machine coin, reseeds, noise) comes
      from numpy Generators seeded from declared spec fields, so a spec always gives the same
      bytes again.
  P5  The generator consumes outputs in true time order (midday before evening on a date).
      The file is written in daily3's own sort order, (date, session) as strings, which puts
      evening first on each date (contract section 4.1). Both orders are settings.
  P6  Opt-in tool, run by name. No step of Steps 0-6, WATCHER or the loop imports or calls it.
  P7  Two folders (Beta X-SELFPLAY-DESIGN R2 Q4). The learner's workspace gets the published
      draws only. The full stream, the truth (generator, seeds, masking settings), the controls
      and the manifest go to a separate truth folder. Both are checked before anything is
      written: no real-stream path (predictions/, the daily3 dataset files, the outcome-known
      log), both strictly inside data/, and the truth folder never inside the workspace
      (links resolved first). Files are created, never overwritten.

Run:
  python3 scripts/practice/practice_streams.py --spec SPEC.json \
      --workspace data/practice/<id> --truth-dir data/practice_vault/<id> [--holdout N] \
      [--controls-seed S]

Consumption model (one machine = one generator instance with its own cursor):
  each session runs on one machine and consumes, in order:
    pre units (burned), anomaly units (burned, with a declared probability),
    the published draw's construction outputs, then post units (burned).
  Constant skip s is pre=s, post=0. With the kernel's convention, draw i is raw output
  s + i*(s+1) (prng_registry.py:974-989). The CA-procedure accountings H-A and H-B
  (docs/CLAUDE_CODE_REPORT_ATTACK_PLAN_FROM_PROCEDURES.md B.1, B.2) are pre/post settings.
"""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import prng_registry  # noqa: E402  (governed file; read-only use of get_cpu_reference)

SPEC_VERSION = "practice_streams/1"

# ----------------------------------------------------------------------------- defaults
DEFAULT_SPEC: Dict[str, Any] = {
    "spec_version": SPEC_VERSION,
    "name": "practice",
    # calendar: where the (date, session) skeleton comes from. Draw values are never copied.
    "calendar": {
        "source": "synthetic",          # "synthetic" | "daily3_file"
        "path": None,                   # daily3_file: path of a daily3.json (read only)
        "start_date": "2020-01-01",     # synthetic
        "n_days": 400,                  # synthetic
        "sessions": ["midday", "evening"],  # synthetic: sessions per day
    },
    "machines": [
        {"family": "java_lcg", "seed": 12345, "kwargs": {}, "burn_in": 0,
         "output_range": None,
         # M17 (PM index section 6): "raw" or "java_scramble" = (seed ^ 0x5DEECE66D) & (2^48 - 1)
         "seed_transform": "raw"},
    ],
    # which machine runs each session
    "assignment": {"mode": "fixed", "map": {"midday": 0, "evening": 0},
                   "p": None, "rng_seed": 0},
    # consumption per session, per session name; a missing session name uses "default"
    "consumption": {"default": {"pre": 0, "post": 0,
                                "anomaly": {"prob": 0.0, "units": 0}}},
    "consumption_order": "chronological",   # "chronological" | "file_order"
    "variable_rng_seed": 1,                  # draws for dist-valued pre/post and anomalies
    # reseed (power cycle / regime): every N sessions on a machine, a new seed
    "reseed": {"every_sessions": None, "rng_seed": 2, "seed_bits": 32},
    # how outputs become a three-digit draw
    "construction": {"mode": "mod1000",     # mod1000 | per_digit | scale1000 | reject1000 | bits | java_nextint
                     # per_digit: mod10 | hi | scale10 | reject10.  hi = (raw*10) >> 32, PM's rule
                     # (PM/mapping/mappings.py:71-78 via PM_RECORD_INDEX section 6 M1)
                     "digit_map": "mod10",
                     "digit_order": "msb",  # per_digit: msb | lsb (M3)
                     "phase": 0,            # per_digit: raw outputs dropped before the first group (M4)
                     "shift": 0, "width": 32,   # bits mode
                     # every rejection loop (reject1000, reject10, java_nextint) refuses after this
                     # many consecutive rejections instead of spinning forever
                     "max_rejections": 1000},
    "transforms": [],                       # list of {"kind": affine|digit_perm|digit_add, ...}
    "noise": {"replace_frac": 0.0, "drop_frac": 0.0, "rng_seed": 3},
    "file_order": "daily3_sort",            # "daily3_sort" | "chronological"
}

_SESSION_TIME_ORDER = {"midday": 0, "evening": 1}   # CA draw timing, attack-plan report A.1
_ALLOWED_SESSIONS = set(_SESSION_TIME_ORDER)


class PracticeSpecError(ValueError):
    """Raised for a spec that is malformed, unknown or out of range (fail closed)."""


# ----------------------------------------------------------------------------- spec handling
def _merge(default: Any, given: Any, path: str) -> Any:
    if isinstance(default, dict) and given is not None:
        if not isinstance(given, dict):
            raise PracticeSpecError(f"{path}: expected an object, got {type(given).__name__}")
        free = path in ("spec.consumption", "spec.assignment.map") or path.endswith(".kwargs")
        out = copy.deepcopy(default)
        for k, v in given.items():
            if k not in default and not free:
                raise PracticeSpecError(f"{path}: unknown key {k!r}")
            out[k] = _merge(default.get(k), v, f"{path}.{k}") if k in default else v
        return out
    return copy.deepcopy(given) if given is not None else copy.deepcopy(default)


def _check_int(v: Any, name: str, lo: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise PracticeSpecError(f"{name}: expected an int >= {lo}, got {v!r}")
    return v


def _check_frac(v: Any, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (0.0 <= float(v) <= 1.0):
        raise PracticeSpecError(f"{name}: expected a fraction in [0, 1], got {v!r}")
    return float(v)


def _check_dist(d: Any, name: str) -> None:
    """A unit count is an int, {"uniform": [lo, hi]} (inclusive) or {"choice": [...], "weights": [...]}."""
    if isinstance(d, bool):
        raise PracticeSpecError(f"{name}: bool is not a unit count")
    if isinstance(d, int):
        _check_int(d, name)
        return
    if isinstance(d, dict) and set(d) == {"uniform"}:
        lo, hi = d["uniform"]
        _check_int(lo, f"{name}.uniform[0]")
        _check_int(hi, f"{name}.uniform[1]")
        if hi < lo:
            raise PracticeSpecError(f"{name}: uniform hi < lo")
        return
    if isinstance(d, dict) and set(d) <= {"choice", "weights"} and "choice" in d:
        vals = d["choice"]
        if not vals:
            raise PracticeSpecError(f"{name}: empty choice")
        for i, x in enumerate(vals):
            _check_int(x, f"{name}.choice[{i}]")
        w = d.get("weights")
        if w is not None:
            if len(w) != len(vals) or any((not isinstance(x, (int, float))) or x < 0 for x in w) \
                    or sum(w) <= 0:
                raise PracticeSpecError(f"{name}: bad weights")
        return
    raise PracticeSpecError(f"{name}: unknown unit-count form {d!r}")


def normalise_spec(spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge a user spec onto DEFAULT_SPEC and validate it. Returns a new dict."""
    s = _merge(DEFAULT_SPEC, spec or {}, "spec")
    if s["spec_version"] != SPEC_VERSION:
        raise PracticeSpecError(f"spec_version {s['spec_version']!r} != {SPEC_VERSION!r}")
    cal = s["calendar"]
    if cal["source"] not in ("synthetic", "daily3_file"):
        raise PracticeSpecError(f"calendar.source {cal['source']!r} unknown")
    if cal["source"] == "synthetic":
        _check_int(cal["n_days"], "calendar.n_days", 1)
        if not cal["sessions"] or any(x not in _ALLOWED_SESSIONS for x in cal["sessions"]) \
                or len(set(cal["sessions"])) != len(cal["sessions"]):
            raise PracticeSpecError(f"calendar.sessions {cal['sessions']!r} invalid")
        _dt.date.fromisoformat(cal["start_date"])
    elif not cal["path"]:
        raise PracticeSpecError("calendar.path required for daily3_file")

    if not s["machines"]:
        raise PracticeSpecError("machines: at least one machine required")
    known = set(prng_registry.list_available_prngs())
    for i, m in enumerate(s["machines"]):
        m2 = _merge(DEFAULT_SPEC["machines"][0], m, f"spec.machines[{i}]")
        if m2["family"] not in known:
            raise PracticeSpecError(f"machines[{i}].family {m2['family']!r} not in the registry")
        if "reverse" in m2["family"]:
            raise PracticeSpecError(f"machines[{i}].family: reverse entries are sieve modes, "
                                    "not generators")
        _check_int(m2["seed"], f"machines[{i}].seed")
        _check_int(m2["burn_in"], f"machines[{i}].burn_in")
        if m2["seed_transform"] not in ("raw", "java_scramble"):
            raise PracticeSpecError(f"machines[{i}].seed_transform {m2['seed_transform']!r} unknown")
        if m2["output_range"] is not None:
            _check_int(m2["output_range"], f"machines[{i}].output_range", 2)
        s["machines"][i] = m2

    a = s["assignment"]
    if a["mode"] == "fixed":
        for sess, mi in a["map"].items():
            if sess not in _ALLOWED_SESSIONS:
                raise PracticeSpecError(f"assignment.map: unknown session {sess!r}")
            _check_int(mi, f"assignment.map[{sess}]")
            if mi >= len(s["machines"]):
                raise PracticeSpecError(f"assignment.map[{sess}] = {mi}: no such machine")
    elif a["mode"] == "coin":
        p = a["p"]
        if not isinstance(p, list) or len(p) != len(s["machines"]) or any(
                (not isinstance(x, (int, float))) or x < 0 for x in p) or not math.isclose(sum(p), 1.0):
            raise PracticeSpecError("assignment.p: one non-negative weight per machine, sum 1")
        _check_int(a["rng_seed"], "assignment.rng_seed")
    else:
        raise PracticeSpecError(f"assignment.mode {a['mode']!r} unknown")

    for sess, c in s["consumption"].items():
        if sess != "default" and sess not in _ALLOWED_SESSIONS:
            raise PracticeSpecError(f"consumption: unknown session {sess!r}")
        c2 = _merge(DEFAULT_SPEC["consumption"]["default"], c, f"spec.consumption.{sess}")
        _check_dist(c2["pre"], f"consumption.{sess}.pre")
        _check_dist(c2["post"], f"consumption.{sess}.post")
        _check_frac(c2["anomaly"]["prob"], f"consumption.{sess}.anomaly.prob")
        _check_dist(c2["anomaly"]["units"], f"consumption.{sess}.anomaly.units")
        s["consumption"][sess] = c2
    if "default" not in s["consumption"]:
        s["consumption"]["default"] = copy.deepcopy(DEFAULT_SPEC["consumption"]["default"])

    if s["consumption_order"] not in ("chronological", "file_order"):
        raise PracticeSpecError(f"consumption_order {s['consumption_order']!r} unknown")
    if s["file_order"] not in ("daily3_sort", "chronological"):
        raise PracticeSpecError(f"file_order {s['file_order']!r} unknown")
    _check_int(s["variable_rng_seed"], "variable_rng_seed")

    r = s["reseed"]
    if r["every_sessions"] is not None:
        _check_int(r["every_sessions"], "reseed.every_sessions", 1)
    _check_int(r["rng_seed"], "reseed.rng_seed")
    _check_int(r["seed_bits"], "reseed.seed_bits", 1)
    if r["seed_bits"] > 64:
        raise PracticeSpecError("reseed.seed_bits > 64")

    c = s["construction"]
    if c["mode"] not in ("mod1000", "per_digit", "scale1000", "reject1000", "bits", "java_nextint"):
        raise PracticeSpecError(f"construction.mode {c['mode']!r} unknown")
    if c["digit_map"] not in ("mod10", "hi", "scale10", "reject10"):
        raise PracticeSpecError(f"construction.digit_map {c['digit_map']!r} unknown")
    if c["digit_order"] not in ("msb", "lsb"):
        raise PracticeSpecError(f"construction.digit_order {c['digit_order']!r} unknown")
    _check_int(c["phase"], "construction.phase")
    if c["mode"] != "per_digit" and c["phase"] != 0:
        raise PracticeSpecError("construction.phase applies only to per_digit")
    _check_int(c["shift"], "construction.shift")
    _check_int(c["width"], "construction.width", 1)
    _check_int(c["max_rejections"], "construction.max_rejections", 1)
    needs_range = c["mode"] in ("scale1000", "reject1000") or (
        c["mode"] == "per_digit" and c["digit_map"] in ("scale10", "reject10"))
    if needs_range:
        for i, m in enumerate(s["machines"]):
            if m["output_range"] is None:
                raise PracticeSpecError(
                    f"machines[{i}].output_range must be declared for construction "
                    f"{c['mode']}/{c['digit_map']} (no default range is assumed)")

    for i, t in enumerate(s["transforms"]):
        k = t.get("kind")
        if k == "affine":
            _check_int(t.get("a"), f"transforms[{i}].a", 1)
            _check_int(t.get("b", 0), f"transforms[{i}].b")
            if math.gcd(t["a"], 1000) != 1:
                raise PracticeSpecError(f"transforms[{i}]: affine a={t['a']} is not a bijection "
                                        "mod 1000 (gcd with 1000 must be 1)")
        elif k == "digit_perm":
            if sorted(t.get("perm", [])) != [0, 1, 2]:
                raise PracticeSpecError(f"transforms[{i}]: perm must be a permutation of [0,1,2]")
        elif k == "digit_add":
            c3 = t.get("c")
            if not isinstance(c3, list) or len(c3) != 3:
                raise PracticeSpecError(f"transforms[{i}]: digit_add needs c = [c0, c1, c2]")
            for j, x in enumerate(c3):
                _check_int(x, f"transforms[{i}].c[{j}]")
        else:
            raise PracticeSpecError(f"transforms[{i}]: unknown kind {k!r}")

    n = s["noise"]
    _check_frac(n["replace_frac"], "noise.replace_frac")
    _check_frac(n["drop_frac"], "noise.drop_frac")
    _check_int(n["rng_seed"], "noise.rng_seed")
    return s


# ----------------------------------------------------------------------------- calendar
def build_calendar(cal: Dict[str, Any]) -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    """(date, session) pairs in true time order, plus provenance. Never copies draw values."""
    if cal["source"] == "synthetic":
        d0 = _dt.date.fromisoformat(cal["start_date"])
        sess = sorted(cal["sessions"], key=_SESSION_TIME_ORDER.__getitem__)
        out = [((d0 + _dt.timedelta(days=i)).isoformat(), s)
               for i in range(cal["n_days"]) for s in sess]
        return out, {"source": "synthetic"}
    raw = Path(cal["path"]).read_bytes()
    data = json.loads(raw)
    pairs = []
    for e in data:
        if e.get("session") not in _ALLOWED_SESSIONS:
            raise PracticeSpecError(f"calendar file: unknown session {e.get('session')!r}")
        pairs.append((str(e["date"]), e["session"]))
    if len(set(pairs)) != len(pairs):
        raise PracticeSpecError("calendar file: duplicate (date, session)")
    pairs.sort(key=lambda p: (p[0], _SESSION_TIME_ORDER[p[1]]))
    return pairs, {"source": "daily3_file", "path": str(cal["path"]),
                   "sha256": hashlib.sha256(raw).hexdigest(), "records": len(pairs)}


# ----------------------------------------------------------------------------- raw streams
class RawStream:
    """One generator instance. Outputs come only from the registry CPU reference at skip=0 (P1).

    The reference is called once for a prefix of the stream. When more is needed the prefix is
    regenerated at double length, so the total cost stays linear.
    """

    def __init__(self, family: str, seed: int, kwargs: Dict[str, Any], burn_in: int,
                 output_range: Optional[int]):
        self.family, self.seed, self.kwargs = family, seed, dict(kwargs)
        self.ref_seed = seed
        self.burn_in, self.output_range = burn_in, output_range
        self._ref = prng_registry.get_cpu_reference(family)
        self._buf: List[int] = []
        self.cursor = 0              # index of the next output, counted after burn-in
        self.phase_done = False      # per_digit phase is dropped once per stream (and per reseed)

    def _ensure(self, upto: int) -> None:
        need = self.burn_in + upto
        if need <= len(self._buf):
            return
        n = max(need, 2 * len(self._buf), 1024)
        if self.kwargs:
            out = self._ref(self.ref_seed, n, skip=0, **self.kwargs)
        else:
            out = self._ref(self.ref_seed, n, skip=0)
        out = [int(x) for x in out]
        if len(out) != n:
            raise RuntimeError(f"{self.family} reference returned {len(out)} of {n} outputs")
        self._buf = out

    def next(self) -> Tuple[int, int]:
        """(index, value) of the next output after burn-in."""
        i = self.cursor
        self._ensure(i + 1)
        v = self._buf[self.burn_in + i]
        if v < 0:
            raise RuntimeError(f"{self.family}: negative output {v}")
        if self.output_range is not None and v >= self.output_range:
            raise PracticeSpecError(f"{self.family}: output {v} >= declared output_range "
                                    f"{self.output_range}")
        self.cursor += 1
        return i, v

    def burn(self, k: int) -> None:
        self._ensure(self.cursor + k)
        self.cursor += k


JAVA_SCRAMBLE = 0x5DEECE66D      # java.util.Random setSeed scramble, as PM used it (M17)


def _make_stream(m: Dict[str, Any], seed: int) -> RawStream:
    st = RawStream(m["family"], seed, m["kwargs"], m["burn_in"], m["output_range"])
    if m["seed_transform"] == "java_scramble":
        st.ref_seed = (seed ^ JAVA_SCRAMBLE) & ((1 << 48) - 1)
    return st


# ----------------------------------------------------------------------------- construction
def _draw_units(d: Any, rng: np.random.Generator) -> int:
    if isinstance(d, int):
        return d
    if "uniform" in d:
        lo, hi = d["uniform"]
        return int(rng.integers(lo, hi + 1))
    vals = d["choice"]
    w = d.get("weights")
    p = None if w is None else np.asarray(w, float) / float(sum(w))
    return int(vals[int(rng.choice(len(vals), p=p))])


class RejectionLimitError(RuntimeError):
    """A rejection loop exceeded construction.max_rejections (fail closed, never spin)."""


def _rejection_guard(n: int, limit: int, where: str) -> None:
    if n > limit:
        raise RejectionLimitError(f"{where}: more than {limit} consecutive rejections")


def _one_digit(stream: RawStream, digit_map: str, used: List[Tuple[int, int]],
               max_rej: int = 1000) -> int:
    n = 0
    while True:
        n += 1
        _rejection_guard(n, max_rej, "reject10")
        i, v = stream.next()
        used.append((i, v))
        if digit_map == "mod10":
            return v % 10
        if digit_map == "hi":
            if v >= (1 << 32):
                raise PracticeSpecError(f"{stream.family}: output {v} has more than 32 bits; "
                                        "the hi rule (raw*10)>>32 is defined for 32-bit outputs")
            return (v * 10) >> 32
        R = stream.output_range
        if digit_map == "scale10":
            return (v * 10) // R
        limit = R - (R % 10)                    # reject10
        if v < limit:
            return v % 10


def construct_draw(stream: RawStream, c: Dict[str, Any]) -> Tuple[int, List[Tuple[int, int]]]:
    """Consume outputs for one published draw; return (value in 0..999, [(index, raw)])."""
    used: List[Tuple[int, int]] = []
    mode = c["mode"]
    if mode == "mod1000":
        i, v = stream.next()
        used.append((i, v))
        return v % 1000, used
    if mode == "bits":
        i, v = stream.next()
        used.append((i, v))
        return ((v >> c["shift"]) & ((1 << c["width"]) - 1)) % 1000, used
    if mode == "java_nextint":
        # java.util.Random.nextInt(1000): bits = next(31) = raw >> 1 for the registry's java_lcg
        # raw output (state >> 16); reject while bits - val + 999 overflows int32. The repo's
        # existing generator synthetic_pattern_generator_enhanced.py:19-42 implements the same
        # call (its Python loop can never see the overflow; rejection odds are 648 / 2^31).
        n = 0
        while True:
            n += 1
            _rejection_guard(n, c["max_rejections"], "java_nextint")
            i, v = stream.next()
            used.append((i, v))
            if v >= (1 << 32):
                raise PracticeSpecError(f"{stream.family}: java_nextint needs 32-bit outputs, got {v}")
            bits = v >> 1
            val = bits % 1000
            if bits - val + 999 < (1 << 31):
                return val, used
    if mode == "scale1000":
        i, v = stream.next()
        used.append((i, v))
        return (v * 1000) // stream.output_range, used
    if mode == "reject1000":
        R = stream.output_range
        limit = R - (R % 1000)
        n = 0
        while True:
            n += 1
            _rejection_guard(n, c["max_rejections"], "reject1000")
            i, v = stream.next()
            used.append((i, v))
            if v < limit:
                return v % 1000, used
    # per_digit (H-B; PM composite): three selections joined msb-first (or lsb-first)
    if not stream.phase_done:
        stream.burn(c["phase"])
        stream.phase_done = True
    d = [_one_digit(stream, c["digit_map"], used, c["max_rejections"]) for _ in range(3)]
    if c["digit_order"] == "lsb":
        d = d[::-1]
    return 100 * d[0] + 10 * d[1] + d[2], used


def apply_transforms(x: int, transforms: List[Dict[str, Any]]) -> int:
    for t in transforms:
        if t["kind"] == "affine":
            x = (t["a"] * x + t.get("b", 0)) % 1000
        elif t["kind"] == "digit_perm":
            d = [x // 100, (x // 10) % 10, x % 10]
            p = t["perm"]
            x = 100 * d[p[0]] + 10 * d[p[1]] + d[p[2]]
        elif t["kind"] == "digit_add":
            d = [x // 100, (x // 10) % 10, x % 10]
            d = [(d[j] + t["c"][j]) % 10 for j in range(3)]
            x = 100 * d[0] + 10 * d[1] + d[2]
    return x


def _daily3_key(rec: Dict[str, Any]) -> Tuple[str, str]:
    return (rec["date"], rec["session"])


# ----------------------------------------------------------------------------- build
def build_practice(spec: Optional[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Return (dataset records in daily3 shape, truth). The truth is never part of the dataset."""
    s = normalise_spec(spec)
    pairs, cal_prov = build_calendar(s["calendar"])
    if s["consumption_order"] == "file_order":
        order = sorted(range(len(pairs)), key=lambda i: pairs[i])
    else:
        order = list(range(len(pairs)))

    machines = [_make_stream(m, m["seed"]) for m in s["machines"]]
    rng_assign = np.random.default_rng(s["assignment"]["rng_seed"])
    rng_var = np.random.default_rng(s["variable_rng_seed"])
    rng_reseed = np.random.default_rng(s["reseed"]["rng_seed"])
    sessions_on = [0] * len(machines)
    regime = [0] * len(machines)
    every = s["reseed"]["every_sessions"]
    seed_hi = 1 << s["reseed"]["seed_bits"]

    values: Dict[int, int] = {}
    truth_rows: Dict[int, Dict[str, Any]] = {}
    for idx in order:
        date, sess = pairs[idx]
        if s["assignment"]["mode"] == "fixed":
            mi = s["assignment"]["map"].get(sess)
            if mi is None:
                raise PracticeSpecError(f"assignment.map has no machine for session {sess!r}")
        else:
            mi = int(rng_assign.choice(len(machines), p=s["assignment"]["p"]))
        st = machines[mi]
        if every is not None and sessions_on[mi] > 0 and sessions_on[mi] % every == 0:
            new_seed = int(rng_reseed.integers(0, seed_hi, dtype=np.uint64))
            m = s["machines"][mi]
            st = machines[mi] = _make_stream(m, new_seed)
            regime[mi] += 1
        sessions_on[mi] += 1
        cons = s["consumption"].get(sess, s["consumption"]["default"])
        pre = _draw_units(cons["pre"], rng_var)
        anom = 0
        if cons["anomaly"]["prob"] > 0.0 and rng_var.random() < cons["anomaly"]["prob"]:
            anom = _draw_units(cons["anomaly"]["units"], rng_var)
        st.burn(pre + anom)
        v, used = construct_draw(st, s["construction"])
        post = _draw_units(cons["post"], rng_var)
        st.burn(post)
        v = apply_transforms(v, s["transforms"])
        values[idx] = v
        truth_rows[idx] = {"date": date, "session": sess, "machine": mi, "regime": regime[mi],
                           "seed": st.seed, "pre": pre, "anomaly": anom, "post": post,
                           "used": used, "value_before_noise": v}

    # noise: replacement then deletion, from their own generator (P4)
    n = len(pairs)
    rng_noise = np.random.default_rng(s["noise"]["rng_seed"])
    n_rep = int(round(s["noise"]["replace_frac"] * n))
    rep = set(int(i) for i in rng_noise.choice(n, size=n_rep, replace=False)) if n_rep else set()
    for i in sorted(rep):
        values[i] = int(rng_noise.integers(0, 1000))
        truth_rows[i]["replaced"] = True
    n_drop = int(round(s["noise"]["drop_frac"] * n))
    drop = set(int(i) for i in rng_noise.choice(n, size=n_drop, replace=False)) if n_drop else set()

    records = [{"date": pairs[i][0], "session": pairs[i][1], "draw": int(values[i])}
               for i in range(n) if i not in drop]
    if s["file_order"] == "daily3_sort":
        records.sort(key=_daily3_key)
    validate_dataset(records)
    truth = {"spec": s, "calendar": cal_prov, "dropped": sorted(drop),
             "replaced": sorted(rep),
             "rows": [dict(truth_rows[i], dropped=(i in drop)) for i in range(n)]}
    return records, truth


# ----------------------------------------------------------------------------- validation
def validate_dataset(records: List[Dict[str, Any]]) -> None:
    """The daily3 shape (contract section 2): exactly {date, session, draw}, draw an int in
    0..999, unique (date, session), and no full_state. Fails closed."""
    seen = set()
    for j, r in enumerate(records):
        if set(r) != {"date", "session", "draw"}:
            raise ValueError(f"record {j}: keys {sorted(r)} are not exactly date/session/draw")
        if isinstance(r["draw"], bool) or not isinstance(r["draw"], int) or not 0 <= r["draw"] <= 999:
            raise ValueError(f"record {j}: draw {r['draw']!r} is not an int in 0..999")
        if r["session"] not in _ALLOWED_SESSIONS:
            raise ValueError(f"record {j}: session {r['session']!r}")
        _dt.date.fromisoformat(r["date"])
        k = (r["date"], r["session"])
        if k in seen:
            raise ValueError(f"record {j}: duplicate {k}")
        seen.add(k)


# ----------------------------------------------------------------------------- controls
def shuffled_control(records: List[Dict[str, Any]], rng_seed: int) -> List[Dict[str, Any]]:
    """Same calendar, same multiset of draws, order destroyed (within the whole file)."""
    rng = np.random.default_rng(rng_seed)
    vals = [r["draw"] for r in records]
    perm = rng.permutation(len(vals))
    out = [{"date": r["date"], "session": r["session"], "draw": int(vals[p])}
           for r, p in zip(records, perm)]
    validate_dataset(out)
    return out


def uniform_control(records: List[Dict[str, Any]], rng_seed: int) -> List[Dict[str, Any]]:
    """Same calendar, draws iid uniform on 0..999 from a declared numpy seed."""
    rng = np.random.default_rng(rng_seed)
    out = [{"date": r["date"], "session": r["session"], "draw": int(rng.integers(0, 1000))}
           for r in records]
    validate_dataset(out)
    return out


# ----------------------------------------------------------------------------- rung 0
def rung0_arms(base_spec: Optional[Dict[str, Any]], digit_maps=("mod10", "hi"),
               phases=(0, 1, 2), digit_order: str = "msb") -> Dict[str, Dict[str, Any]]:
    """Rung 0 (lead note 2026-11-23): the same machines, seeds, calendar and consumption emitted
    two ways. Arm "a_mod1000": one output % 1000 per draw (what the TFM kernels test,
    prng_registry.py:984). Arms "b_<rule>_phi<k>": three consecutive outputs, each reduced to a
    digit by <rule>, joined (PM composite, PM_RECORD_INDEX section 2.1, M1/M2/M4). Only the
    construction differs between arms; every other field is copied unchanged."""
    base = normalise_spec(base_spec)
    if base["construction"]["mode"] != "mod1000" or base["transforms"]:
        raise PracticeSpecError("rung0_arms: the base spec must use mod1000 and no transforms, "
                                "so that the arms differ only in construction")
    arms = {"a_mod1000": copy.deepcopy(base)}
    for rule in digit_maps:
        for phi in phases:
            sp = copy.deepcopy(base)
            sp["construction"] = dict(sp["construction"], mode="per_digit", digit_map=rule,
                                      digit_order=digit_order, phase=phi)
            sp["name"] = f"{base['name']}_b_{rule}_phi{phi}"
            arms[f"b_{rule}_phi{phi}"] = normalise_spec(sp)
    arms["a_mod1000"]["name"] = f"{base['name']}_a_mod1000"
    return arms


def pm_tight_spec(base_spec: Optional[Dict[str, Any]], digit_map: str = "mod10", phase: int = 0,
                  evening_pre: int = 18) -> Dict[str, Any]:
    """The one candidate mask on record (owner direction 2026-11-23 18:46; PM index section 2.1):
    three outputs per draw, one digit each, joined msb-first; tight consumption on separate
    midday and evening streams. PM's bands are start-to-start offsets in units of 3 raw outputs
    (PM/extract/policy.py BANDS tight_2, tight_12; PM/kernels/build.py:291-295):
      midday  tight_2  = 6 raw per draw  -> pre 3 (the D3 pre-test), post 0
      evening tight_12 = 36 raw per draw -> pre + post = 33; where D3 sits in the evening
              live set is not stated by the procedures (attack-plan A.1), so `evening_pre`
              is a declared setting (18 = the pre-test set, then D3 first in the live set).
    The base spec supplies the calendar and two machines (index 0 midday, index 1 evening)."""
    base = normalise_spec(base_spec)
    if len(base["machines"]) != 2:
        raise PracticeSpecError("pm_tight_spec: declare two machines (0 = midday, 1 = evening)")
    _check_int(evening_pre, "evening_pre")
    if evening_pre > 33:
        raise PracticeSpecError("pm_tight_spec: evening_pre must be <= 33 (stride 36, 3 per draw)")
    sp = copy.deepcopy(base)
    sp["assignment"] = {"mode": "fixed", "map": {"midday": 0, "evening": 1},
                        "p": None, "rng_seed": base["assignment"]["rng_seed"]}
    zero = {"prob": 0.0, "units": 0}
    sp["consumption"] = {"default": {"pre": 0, "post": 0, "anomaly": dict(zero)},
                         "midday": {"pre": 3, "post": 0, "anomaly": dict(zero)},
                         "evening": {"pre": evening_pre, "post": 33 - evening_pre,
                                     "anomaly": dict(zero)}}
    sp["construction"] = dict(sp["construction"], mode="per_digit", digit_map=digit_map,
                              digit_order="msb", phase=phase)
    sp["name"] = f"{base['name']}_pm_tight_{digit_map}_phi{phase}"
    return normalise_spec(sp)


# ----------------------------------------------------------------------------- writing
#
# Two folders, kept apart (Beta X-SELFPLAY-DESIGN R2 Q4; reconciliation 2026-12-03 section 12):
#   workspace  what a real learner would see: the published draws, one file in daily3 shape,
#              and nothing else (no spec, no seeds, no manifest, no truth, no held-out draws).
#   truth_dir  the generator side: the full stream (published plus held out), the truth rows
#              (generator, seeds, masking settings, raw outputs used), the controls and a
#              manifest with every sha256.
# Both are checked before anything is written (check_output_dirs). Every file is created with
# O_EXCL, so nothing already there is overwritten and a planted link is never followed.

def _dumps_daily3(records: List[Dict[str, Any]]) -> bytes:
    return (json.dumps(records, indent=2) + "\n").encode()


WORKSPACE_FILE = "daily3_practice.json"
TRUTH_FILE = "TRUTH_DO_NOT_FEED_TO_PIPELINE.json"
FULL_STREAM_FILE = "FULL_STREAM_DO_NOT_FEED_TO_PIPELINE.json"
MANIFEST_FILE = "manifest.json"
CONTROLS_DIR = "controls"

# Real-stream paths of the repository this file sits in (never written by this tool):
#   <repo>/predictions/            the live predictions tree, which holds the outcome-known log
#                                  (chapter_13_diagnostics.py:75, scripts/stage_release.py:60-62)
#   <repo>/daily3*.json            the draw dataset, its pointer, candidate pointer, version files
#                                  and session files (miner/dataset_authority.py:68-79,
#                                  scripts/stage_release.py:59, docs/DATASET_PUBLICATION_SCHEMA_v1.md:5-7,24-26)
#   <repo>/data/daily3*.json       the draws default of digit_sequential_sieve.py:200
# The test file checks these names against those sources, so they are not values from memory.
REAL_PREDICTIONS_DIR = "predictions"
REAL_DATASET_PREFIX = "daily3"
REAL_DATASET_SUFFIX = ".json"


class PracticePathError(PracticeSpecError):
    """An output folder is refused (fail closed, before anything is written). `rule` names the
    check: real_stream, outside_data, overlap."""

    def __init__(self, rule: str, msg: str):
        super().__init__(f"{rule}: {msg}")
        self.rule = rule


def _within(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def real_stream_paths(repo: Optional[Path] = None) -> Dict[str, Path]:
    r = (repo or _REPO).resolve()
    return {"repo": r, "predictions": (r / REAL_PREDICTIONS_DIR).resolve(),
            "data": (r / "data").resolve()}


def is_real_stream_path(p: Path, repo: Optional[Path] = None) -> bool:
    """True if the resolved path p is a real-stream path: inside or equal to <repo>/predictions,
    or a daily3*.json name directly under <repo> or <repo>/data."""
    rs = real_stream_paths(repo)
    if _within(p, rs["predictions"]):
        return True
    return (p.parent in (rs["repo"], rs["data"]) and p.name.startswith(REAL_DATASET_PREFIX)
            and p.name.endswith(REAL_DATASET_SUFFIX))


def check_output_dirs(workspace: str, truth_dir: str) -> Tuple[Path, Path]:
    """Resolve both folders (links followed) and refuse, before anything is written:
      real_stream   a folder that is, holds or sits inside a real-stream path, or a file this tool
                    would write that is one;
      outside_data  a folder not strictly inside <repo>/data (CLAUDE.md: never /tmp);
      overlap       a truth folder equal to, inside, or holding the workspace."""
    rs = real_stream_paths()
    ws, tr = Path(workspace).resolve(), Path(truth_dir).resolve()
    names = {"workspace": (ws, [WORKSPACE_FILE]),
             "truth folder": (tr, [TRUTH_FILE, FULL_STREAM_FILE, MANIFEST_FILE])}
    for label, (d, files) in names.items():
        if _within(d, rs["predictions"]) or _within(rs["predictions"], d) or d == rs["data"]:
            raise PracticePathError("real_stream", f"{label} {d} is, holds or sits inside a "
                                    f"real-stream path ({rs['predictions']}, {rs['repo']}, "
                                    f"{rs['data']})")
        # fix pass 1 (attack s90ax #2): the folder itself, or any folder above it, named like a
        # dataset file (data/daily3.json, data/daily3.json/sub) is refused, existing or not
        for a in (d, *d.parents):
            if is_real_stream_path(a):
                raise PracticePathError("real_stream", f"{label} {d} is or sits under the "
                                        f"real-stream path {a}")
        for f in files:
            if is_real_stream_path(d / f):
                raise PracticePathError("real_stream", f"{label} file {d / f} is a real-stream path")
    for label, (d, _) in names.items():
        if not (rs["data"] in d.parents):
            raise PracticePathError("outside_data", f"{label} {d} is not inside {rs['data']}")
    if _within(tr, ws) or _within(ws, tr):
        raise PracticePathError("overlap", f"truth folder {tr} and workspace {ws} overlap; the "
                                "truth must not sit inside the learner's workspace")
    return ws, tr


def check_output_tree(given: str, d: Path, names: List[str]) -> List[str]:
    """Fix pass 1 (attack s90ax #1, #6, #7). Before anything is written, refuse:
      link          the folder as given is a link, or anything at any depth under the existing
                    folder is a link (a link is never followed, so a planted `controls` link
                    cannot carry a write into predictions/ or out of data/);
      not_a_folder  the folder, a folder above it, or a sub-folder an output needs (controls/)
                    exists and is not a directory.
    Returns the names of the entries already in the folder (sorted, top level)."""
    g = Path(given)
    if g.is_symlink():
        raise PracticePathError("link", f"{given} is a link; give the real folder")
    for a in (d, *d.parents):
        if os.path.lexists(a) and not a.is_dir():
            raise PracticePathError("not_a_folder", f"{a} exists and is not a folder")
    if not d.exists():
        return []
    for root, dirs, files in os.walk(d, followlinks=False):
        for n in dirs + files:
            if os.path.islink(os.path.join(root, n)):
                raise PracticePathError("link", f"{os.path.join(root, n)} is a link inside "
                                        f"{d}; nothing written")
    for name in names:                     # no link is left; a sub-folder must be a folder
        p = d
        for part in Path(name).parts[:-1]:
            p = p / part
            if os.path.lexists(p) and not p.is_dir():
                raise PracticePathError("not_a_folder", f"{p} exists and is not a folder")
    return sorted(os.listdir(d))


def _create(path: Path, data: bytes) -> None:
    """Create a new file; refuse one that already exists, a link included (O_EXCL)."""
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _chrono_key(rec: Dict[str, Any]) -> Tuple[str, int]:
    return (rec["date"], _SESSION_TIME_ORDER[rec["session"]])


def split_published(records: List[Dict[str, Any]], holdout: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(published, held_out): the last `holdout` records in true time order are held out. Both
    lists keep the records' own order."""
    _check_int(holdout, "holdout")
    if holdout >= len(records) and holdout > 0:
        raise PracticeSpecError(f"holdout {holdout} leaves no published draw ({len(records)} records)")
    chrono = sorted(records, key=_chrono_key)
    held = {(r["date"], r["session"]) for r in chrono[len(chrono) - holdout:]} if holdout else set()
    pub = [r for r in records if (r["date"], r["session"]) not in held]
    out = [r for r in records if (r["date"], r["session"]) in held]
    return pub, out


def write_practice(spec: Dict[str, Any], workspace: str, truth_dir: str,
                   controls_seed: Optional[int] = None, holdout: int = 0) -> Dict[str, Any]:
    """Write the learner's workspace and the separate truth folder. Returns the manifest (which
    is written only to the truth folder).

    workspace  gets WORKSPACE_FILE only: the published draws (all but the last `holdout` in time
               order), daily3 shape.
    truth_dir  gets the truth (spec with seeds, rows), the full stream, the controls (built on
               the full stream) and the manifest."""
    ws, tr = check_output_dirs(workspace, truth_dir)
    _check_int(holdout, "holdout")
    if controls_seed is not None:
        _check_int(controls_seed, "controls_seed")
    records, truth = build_practice(spec)
    published, held = split_published(records, holdout)
    validate_dataset(published)
    files_ws = {WORKSPACE_FILE: _dumps_daily3(published)}
    files_tr = {FULL_STREAM_FILE: _dumps_daily3(records),
                TRUTH_FILE: (json.dumps(truth, indent=1) + "\n").encode()}
    if controls_seed is not None:
        files_tr[f"{CONTROLS_DIR}/daily3_shuffled.json"] = _dumps_daily3(
            shuffled_control(records, controls_seed))
        files_tr[f"{CONTROLS_DIR}/daily3_uniform.json"] = _dumps_daily3(
            uniform_control(records, controls_seed + 1))
    ws_before = check_output_tree(workspace, ws, list(files_ws))
    check_output_tree(truth_dir, tr, list(files_tr) + [MANIFEST_FILE])
    for d, files in ((ws, files_ws), (tr, files_tr)):
        for name in list(files) + ([MANIFEST_FILE] if d == tr else []):
            if os.path.lexists(d / name):
                raise PracticePathError("exists", f"{d / name} already exists; nothing written")
    manifest = {"spec_version": SPEC_VERSION, "workspace": str(ws), "truth_dir": str(tr),
                "holdout": holdout, "published_records": len(published),
                "held_out_records": len(held), "controls_seed": controls_seed,
                "workspace_files": {n: hashlib.sha256(b).hexdigest() for n, b in files_ws.items()},
                "truth_files": {n: hashlib.sha256(b).hexdigest() for n, b in files_tr.items()},
                "held_out_keys": [[r["date"], r["session"]] for r in sorted(held, key=_chrono_key)],
                # fix pass 1 (#6): entries the workspace held before this run (the learner sees
                # them too); main() prints a NOTE when this is not empty
                "workspace_preexisting": ws_before,
                "spec": truth["spec"]}
    ws.mkdir(parents=True, exist_ok=True)
    tr.mkdir(parents=True, exist_ok=True)
    if controls_seed is not None:
        (tr / CONTROLS_DIR).mkdir(exist_ok=True)
    for d, files in ((ws, files_ws), (tr, files_tr)):
        for name, b in files.items():
            _create(d / name, b)
    _create(tr / MANIFEST_FILE, (json.dumps(manifest, indent=2) + "\n").encode())
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--spec", required=True, help="JSON spec file (merged onto DEFAULT_SPEC)")
    ap.add_argument("--workspace", required=True,
                    help="learner's folder under data/: gets the published draws only")
    ap.add_argument("--truth-dir", required=True,
                    help="truth folder under data/, outside the workspace: full stream, truth, "
                         "seeds, controls, manifest")
    ap.add_argument("--holdout", type=int, default=0,
                    help="last N draws in time order kept out of the workspace (default 0)")
    ap.add_argument("--controls-seed", type=int, default=None,
                    help="also write shuffled and uniform controls (truth folder) from this seed")
    a = ap.parse_args(argv)
    try:
        try:
            spec = json.loads(Path(a.spec).read_text())
        except (OSError, ValueError) as e:     # fix pass 1 (#9): unreadable or not JSON
            raise PracticeSpecError(f"spec {a.spec}: {type(e).__name__}: {e}") from e
        m = write_practice(spec, a.workspace, a.truth_dir, a.controls_seed, a.holdout)
    except PracticeSpecError as e:
        print(f"REFUSED: {e}", file=sys.stderr, flush=True)
        return 2
    if m["workspace_preexisting"]:
        print(f"NOTE: the workspace already held {len(m['workspace_preexisting'])} other "
              f"entries, which the learner also sees: {m['workspace_preexisting'][:10]}",
              file=sys.stderr, flush=True)
    # stdout names files and hashes only; the spec and seeds stay in the truth folder
    print(json.dumps({"workspace_files": m["workspace_files"], "truth_files": m["truth_files"],
                      "published_records": m["published_records"],
                      "held_out_records": m["held_out_records"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
