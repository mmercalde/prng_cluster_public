#!/usr/bin/env python3
"""Discovery-boundary refusal for the Step 1 cheap screen (task s95a): gates and mutants.

Run: python3 -u tests/test_discovery_boundary.py   (VM 101, ~/venvs/torch, CPU only)

Synthetic fixtures only. No GPU, no rig, no real draws, no Step 1 run: the optimize_window
gates use the random-screen suite's stub harness (_ow_capture: run context, search and save
stubbed; nothing is sieved). The committed settings file is read for its fields only; the real
draw history is never opened. Scratch under <worktree>/data/test_discovery_boundary/.

Fixtures: F6 = 6,000 synthetic rows (holdout split 4,800): the trace gates call trace_reachable
with end 4402 so the edges 4401/4402 are tested at the real numbers. [s95c] P = F6's first 4402
rows, the synthetic prefix (json.dumps bytes, as the prefix tool writes them), named by the
fixture settings file; a synthetic committed file (draw_history P, source_history F6) mirrors the
real one. The random suite's 2,000-row fixture for the optimize_window gates (its boundary file
end_exclusive 2000 = its row count: a screen run needs a prefix history).
[s95e] Fixture settings reach the module only by setting utils.discovery_boundary.SETTINGS_PATH
inside the test process (committed_at, setup); the module reads no environment.

Gates
  G-COMMITTED      configs/discovery_boundary.json: schema v2, 4402, draw_history = the 4402-row
                   prefix (sha256 a682d322...), source_history = the 18,068-row history (provenance),
                   boundary rows, the ruling file; no 4402 constant in the module's code
  G-INSIDE         a screen whose every reader lies inside passes; the largest selection index
                   read is 4401 exactly
  G-EDGE           a selection block ending at 4402 (last index 4401) passes; one ending at 4403
                   (reads 4402) is refused naming 4402 and the limit
  G-SELEND         selection_end_max 4403 refused (names 4402) even when no anchor reaches it;
                   the default selection_end_max (holdout split 4800) is refused (names 4799)
  G-WINDOW         a sieve window reaching past the limit is refused, the message names the sieve
                   window and the index
  G-WS-MAX         a bad reach at the largest window size only is refused
  G-SESSIONS       a bad reach in one session option only (evening) is refused
  G-ANCHOR-MIN     an anchor below 0 is refused
  G-SETTINGS       missing, unreadable, wrong schema (v1 included), bad end, end past the history,
                   bad source_history, other sha256, other record count, no matching file: all
                   refused. [s95c] M21: malformed files (not JSON, not UTF-8, too
                   deep, a list, draw_history not an object) give the named refusal, never a raw
                   error (refused() turns any other exception into a failed assertion)
  G-PREFIX         [s95c] point 1: a loaded history with more rows than end_exclusive is refused
                   naming the prefix tool (6000 rows; 4403 rows, the edge); the source history
                   named as provenance is refused the same way; the 4402-row prefix passes
  G-NO-RELAX       the removed variable, exported naming a wider file, cannot widen the settings
  G-PLAN-DOMAIN    plan and anchor domain on different histories: refused
  G-TRSE           Step 0 context horizon: absent/empty path pass; past the limit, unreadable,
                   no identity: refused; inside: passes
  G-OW-BAYES       optimize_window, bayesian screen arm: inside reaches the search; outside, and an
                   unnamed history, refused before the search (no study, no trial, no sieve)
  G-OW-RANDOM      the same on the random-sampler arm
  G-OW-TRSE        optimize_window refuses a screen run whose Step 0 context runs past the limit
  G-OW-NP2         n_parallel 2 with a screen: refused by the existing Brief II check before the
                   boundary is reached (the boundary itself is not on that route)
  G-STUDY          [s95c] point 4: the screen study tag carries the dataset sha256 and the boundary
                   settings sha256; a study tagged on another dataset or settings file is refused
  G-TOOL           [s95c] point 3: scripts/make_discovery_prefix.py through a synthetic pointer:
                   writes the prefix (sha256 = settings), read-only, same bytes twice, never
                   overwrites, prints only the report keys; refuses wrong boundary rows, order,
                   repeats, too few rows, a prefix the settings file does not name (nothing written)
  G-NONSCREEN      a run without a screen objective never calls the boundary (it is sabotaged and
                   the run still reaches the search); the only change to the three Step 1 files
                   against base 549b73a is the guarded block; plain and screen optimize_window
                   runs capture identically under base and live code ([s95e] the live screen
                   capture's step1_screen.discovery_boundary is popped and checked first)
  G-NO-ENV         [s95e] attack A1-A3: the module names no environ/getenv/argv/argparse; no
                   environment key is read during the boundary call; F6 plus one byte and a
                   relabelled 4402-row non-prefix are refused with widening files exported under
                   twelve names, in process and in a child that inherits them, same outcome as
                   with none; the 4402-row prefix still passes
  G-PLAN-ONE-READ  [s95e] attack B1: the dataset replaced right after the plan's read: the plan's
                   sha256 and draws are both the first file's; the worker refuses the swapped file
  G-STUDY-PRUNED   [s95e] attack C1: an untagged study with only PRUNED trials, or a stale trial
                   with intermediate values, is refused; a fresh study is tagged
  G-TOOL-REPO      [s95e] attack D1-D3: the prefix tool refuses OUT inside any git work tree (this
                   repo, a non-.json name, via a symlink, a .git file); its temp is 0600; a temp
                   left by a killed run is removed by the next run
  G-ENTRY-ADMIT    [s95f] Beta R1 Q2: window_optimizer.main() in process, the ordinary entry
                   order (fleet stubbed; P0.5 replaced by the real path resolver, which resolves
                   the alias and counts rows; hop 2 stopped), under a read/decode recorder.
                   [s95g] Beta R3 Q1: the recorder also counts os.open and every byte read. The
                   explicit published version file, the 6000-row source history, a renamed copy
                   of the publication and a 4403-row history are refused on size with ZERO opens
                   and ZERO bytes read: no decode, no P0.5, no hop 2. The publication alias (even
                   holding the prefix bytes) and the pointer: zero opens. A file of the prefix's
                   size with other bytes: one open by utils/discovery_boundary.py, exactly
                   size_bytes hashed, refused, nothing decoded. Each refusal message says what
                   was read. The prefix is admitted (size_bytes hashed), then read by P0.5, then
                   reaches hop 2. A P0.5 that freezes another file than the one admitted is
                   refused. A file that grows after the size check: at most size_bytes + 1 read
  RUNNER           [s95g] Beta R3 Finding 2: a mutant is DETECTED only when the credited gate's
                   first red line is its named assertion (or one listed for it); a precondition
                   or environment failure is UNAVAILABLE; anything else is UNEXPECTED. Both fail
                   the run. The rule is self-tested on fixed text before the mutants run
  G-RESUME-SCREEN  [s95f] Beta R1 Q4: the real study body (BayesianOptimization ->
                   OptunaBayesianSearch, TPE, synthetic draws, stub sieve; the objective calls
                   screen_study_check first, as Step1ChunkState.before_trial does). A named resume
                   of a study tagged for another boundary file, and of an untagged count study,
                   is refused with the study's rows unchanged (numbers, states, params, values,
                   attrs), the sieve called 0 times and no trial asked. Automatic selection skips
                   both and starts fresh. A matching named resume adds exactly one COMPLETE trial
                   per launch, launches 2-30 of one study
  G-TOOL-GROWTH    [s95f] Beta R1 Q5: an append-only refresh of the source (6000 + 50 rows) gives
                   the identical prefix bytes, source_matches_settings false, and the entry
                   admission accepts it; a change inside [0, 4402) is refused, nothing written
  G-ADMIT-CHECK    [s95f] item 4: scripts/check_discovery_admission.py gives the same boundary
                   record, anchor-domain record and screen study tag as optimize_window on the
                   same inputs, exit 0; exit 1 with REFUSED on the source history (entry), a
                   narrower boundary (boundary check) and a Step 0 context past the end; the CLI
                   refuses a non-prefix file with exit 1
  G-NONSCREEN      [s95f] also: window_optimizer.py and window_optimizer_bayesian.py differ from
                   base only by blocks guarded by a screen objective or the screen study tag; a
                   plain CLI run never calls the entry admission (sabotaged) and hands P0.5 and
                   hop 2 the path as before; the screen capture's strategy carries the tag seam
                   [s616a] B161's one line in window_optimizer_bayesian.py is registered by text
                   [l161a] items 43 and 35: their lines in window_optimizer.py are registered by text
  E1 is asserted in G-OW-BAYES / G-OW-RANDOM ({tag}-record): the saved results carry
                   step1_screen.discovery_boundary (end_exclusive, settings and dataset sha256)
"""
import ast
import concurrent.futures as cf
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRATCH = os.environ.get("S95A_SCRATCH") or os.path.join(ROOT, "data", "test_discovery_boundary")
os.environ["S90D_SCRATCH"] = os.path.join(SCRATCH, "rs")
sys.path.insert(0, ROOT)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

BASE = "549b73a26fd565a8d9551091f399cb1dfb116ca2"   # main before this change (task base)
SCHEMA = "tfm.discovery_boundary.v2"
END = 4402
N6 = 6000
OPTS = [["midday", "evening"], ["midday"], ["evening"]]
EXTRA_ENV = "TFM_DISCOVERY_BOUNDARY_EXTRA"   # [s95e] removed from the module; kept to prove it inert
REAL_SETTINGS = os.path.join(ROOT, "configs", "discovery_boundary.json")
STEP1_FILES = ("window_optimizer.py", "window_optimizer_bayesian.py",
               "window_optimizer_integration_final.py")


def out(msg):
    os.write(1, (msg + "\n").encode())


class GateFail(AssertionError):
    pass


def check(cond, aid, detail=""):
    if not cond:
        raise GateFail(f"[{aid}] {detail}")


class Unavailable(Exception):
    """[s95g] Beta R3 Finding 2: a fixture precondition or the environment failed, so the gate
    could not test what it names. Never a pass and never mutant credit."""


def precondition(cond, aid, detail=""):
    if not cond:
        raise Unavailable(f"[{aid}] {detail}")


_RS = None


def rs():
    """The random-screen suite: _ow_capture, _ow_good, fixtures (its SCRATCH is ours/rs)."""
    global _RS
    if _RS is None:
        spec = importlib.util.spec_from_file_location(
            "_rs_suite", os.path.join(ROOT, "tests", "test_step1_random_screen.py"))
        _RS = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_RS)
    return _RS


def db():
    return importlib.import_module("utils.discovery_boundary")


# ---------------------------------------------------------------- fixtures --------
def make_f6(path):
    import datetime as dt
    # [s99f] synthetic dates start 1990-01-01 so all 6000 rows (to 1998) lie before the item 7
    # slice reservation's date spans (configs/walk_forward_gate.json slices A/B "dates"): the
    # reservation admits the synthetic history as foreign (admit_disjoint_dates) and the
    # discovery boundary is what these gates test. Fixture data only; no gate logic changed.
    d0 = dt.date(1990, 1, 1)
    recs = [{"date": (d0 + dt.timedelta(days=i // 2)).isoformat(),
             "session": "evening" if i % 2 == 0 else "midday",
             "draw": (i * 37 + 11) % 1000} for i in range(N6)]
    with open(path, "w") as f:
        json.dump(recs, f)


_SIZE_BY_SHA = {}     # [s95g] sha256 -> byte size of every file sha_of has hashed


def sha_of(path):
    b = open(path, "rb").read()
    h = hashlib.sha256(b).hexdigest()
    _SIZE_BY_SHA[h] = len(b)
    return h


def prefix_rows(n):
    return json.loads(open(Ctx.f6).read())[:n]


def sha_size(path):
    return os.path.getsize(path)


def write_rows(path, rows):
    data = json.dumps(rows).encode()            # the prefix tool's bytes
    with open(path, "wb") as f:
        f.write(data)
    return path


def write_settings(path, end, sha, n, size=None, **over):
    """[s95g] draw_history.size_bytes: `size`, else the size of the file sha_of hashed to
    `sha`, else 1 (a made-up sha256 names no file)."""
    obj = {"schema": SCHEMA, "end_exclusive": end,
           "draw_history": {"sha256": sha, "record_count": n,
                            "size_bytes": size if size is not None else _SIZE_BY_SHA.get(sha, 1)}}
    obj.update(over)
    with open(path, "w") as f:
        json.dump(obj, f)
    return path


class env_extra:
    """Export (or clear, with None) the removed seam variable for the block. [s95e] The module
    reads no environment, so this must change nothing (G-NO-ENV; attack probe A1-A3)."""
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.old = os.environ.get(EXTRA_ENV)
        if self.path is None:
            os.environ.pop(EXTRA_ENV, None)
        else:
            os.environ[EXTRA_ENV] = self.path

    def __exit__(self, *a):
        if self.old is None:
            os.environ.pop(EXTRA_ENV, None)
        else:
            os.environ[EXTRA_ENV] = self.old


class committed_at:
    """[s95e] The test-only way in: point the module attribute SETTINGS_PATH at a fixture file
    inside this process. No production entry point sets it."""
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.old = db().SETTINGS_PATH
        db().SETTINGS_PATH = self.path

    def __exit__(self, *a):
        db().SETTINGS_PATH = self.old


def plan6(fx, **cfg_over):
    from utils.step1_screen import build_screen_plan
    from window_optimizer import step1_holdout_split_point
    c = rs().ts().cfg(**cfg_over)
    return build_screen_plan("screen_hits", c, fx, OPTS, split_point_fn=step1_holdout_split_point)


def domain6(fx, plan, hook=None, guard=False, **over):
    from utils.window_anchor_domain import resolve_anchor_domain
    from window_optimizer import step1_holdout_split_point
    d = resolve_anchor_domain(fx, OPTS, window_size_min=6, window_size_max=50,
                              bounded_anchor_max=100, anchor_bounds={"min": 0, "max_cap": None},
                              holdout_guard=guard, holdout_split_point_fn=step1_holdout_split_point)
    return dataclasses.replace(d, anchor_max_hook=(plan.anchor_max if hook is None else hook),
                               **over)


def refused(fn, *needles):
    """Run fn; return the DiscoveryBoundaryError message, or None if it did not raise one.
    [s95c] Any other exception is returned as WRONG EXCEPTION (a failed assertion, so a raw
    JSON error is credited to the check that should have named it: M21)."""
    try:
        fn()
    except db().DiscoveryBoundaryError as e:
        msg = str(e)
        return msg if all(n in msg for n in needles) else "WRONG MESSAGE: " + msg
    except Exception as e:                                              # noqa: BLE001
        return f"WRONG EXCEPTION {type(e).__name__}: {e}"
    return None


def trace(p, d, end=END):
    """[s95c] the trace alone: enforce_screen_run now refuses F6 (6000 rows > 4402) first."""
    return db().trace_reachable(p, d, end, "trace-gate")


CONF_P = [[3808, END]]       # the runbook draft's held-back block on the prefix


def planP(fx=None, **over):
    kw = dict(selection_end_max=3808, confirmation_blocks=CONF_P)
    kw.update(over)
    return plan6(fx or Ctx.p, **kw)


class Ctx:
    """Per-process fixtures, built once."""
    f6 = p = p_settings = syn_committed = rs_fx = rs_settings = None


def setup():
    os.makedirs(SCRATCH, exist_ok=True)
    os.makedirs(os.environ["S90D_SCRATCH"], exist_ok=True)
    Ctx.f6 = os.path.join(SCRATCH, "fixture_6000.json")
    if not os.path.exists(Ctx.f6):
        make_f6(Ctx.f6)
    Ctx.p = os.path.join(SCRATCH, "prefix_4402.json")
    if not os.path.exists(Ctx.p):
        write_rows(Ctx.p, prefix_rows(END))
    Ctx.p_settings = write_settings(os.path.join(SCRATCH, "boundary_p.json"), END,
                                    sha_of(Ctx.p), END)
    Ctx.syn_committed = write_settings(
        os.path.join(SCRATCH, "boundary_syn_committed.json"), END, sha_of(Ctx.p), END,
        source_history={"sha256": sha_of(Ctx.f6), "record_count": N6})
    Ctx.rs_fx = os.path.join(os.environ["S90D_SCRATCH"], "fixture_daily3.json")
    if not os.path.exists(Ctx.rs_fx):
        rs().ts().make_fixture(Ctx.rs_fx)
    Ctx.rs_settings = write_settings(os.path.join(SCRATCH, "boundary_rs.json"), 2000,
                                     sha_of(Ctx.rs_fx), 2000)
    os.environ.pop(EXTRA_ENV, None)
    db().SETTINGS_PATH = Ctx.p_settings      # [s95e] in-process only; was the env seam


CONF_LATE = [[4500, N6]]     # a confirmation block that lets selection_end_max reach 4402+


# ---------------------------------------------------------------- gates -----------
def gate_committed():
    m = db()
    s = m.load_settings(REAL_SETTINGS)
    fresh = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, %r); "
                            "import utils.discovery_boundary as m; print(m.SETTINGS_PATH)"
                            % ROOT], capture_output=True, text=True, cwd=SCRATCH)
    check(os.path.realpath(fresh.stdout.strip()) == os.path.realpath(REAL_SETTINGS),
          "COM-path", f"{fresh.stdout.strip()} {fresh.stderr[-300:]}")
    dh, sh = s["draw_history"], s["source_history"]
    check(s["schema"] == "tfm.discovery_boundary.v2" and s["end_exclusive"] == 4402
          and dh["record_count"] == 4402 and dh["size_bytes"] == 257537          # [s95g]
          and dh["sha256"] == "a682d322e6f01864b3dd1502d3ee914aa22c7005d0938316d908d0f6e83f77d6"
          and sh["record_count"] == 18068
          and sh["sha256"] == "513648160d356617c22a1e543ae1c9c65f4921ec21718989308b1f70c00768f6",
          "COM-values", json.dumps(s)[:400])
    check(dh["first_row"] == {"index": 0, "date": "2000-01-01", "session": "evening"}
          and dh["last_row"] == {"index": 4401, "date": "2007-06-12", "session": "midday"}
          and sh["first_row_outside"] == {"index": 4402, "date": "2007-06-13",
                                          "session": "evening"}
          and dh["made_by"] == "scripts/make_discovery_prefix.py",
          "COM-rows", json.dumps(s)[:400])
    check(not any(k in json.dumps(s) for k in ('"draw"', '"draws"', '"value"')),
          "COM-no-values", "the settings file names no draw value")
    check("OWNER_RULING_s90_landing_20261204.txt" in s["ruling"]["file"]
          and s["ruling"]["date"] == "2026-12-04", "COM-ruling", str(s.get("ruling")))
    tree = ast.parse(open(m.__file__).read())
    consts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
              and isinstance(n.value, int) and not isinstance(n.value, bool)]
    check(4402 not in consts and 18068 not in consts, "COM-no-literal", str(consts))


def gate_inside():
    p = plan6(Ctx.f6, selection_end_max=END, confirmation_blocks=CONF_LATE)
    d = domain6(Ctx.f6, p)
    rec = trace(p, d)
    check(rec["max_selection_index"] == END - 1
          and rec["max_window_index"] < END and rec["window_choices_traced"] == 3 * 45,
          "IN-pass", json.dumps(rec))
    # the whole call on the prefix: every reader inside, the record names the settings
    pp = planP()
    rec = db().enforce_screen_run(pp, domain6(Ctx.p, pp), "")
    check(rec["end_exclusive"] == END and rec["max_selection_index"] < 3808
          and rec["settings_file"] == Ctx.p_settings and rec["trse_context_rows"] is None
          and rec["settings_sha256"] == sha_of(Ctx.p_settings)
          and rec["dataset_sha256"] == sha_of(Ctx.p), "IN-record", json.dumps(rec))
    # the default screen config on F6 traced against the holdout split passes too
    p2 = plan6(Ctx.f6)
    rec2 = trace(p2, domain6(Ctx.f6, p2), 4800)
    check(rec2["max_selection_index"] == 4799, "IN-default", json.dumps(rec2))


def gate_edge():
    p = plan6(Ctx.f6, selection_end_max=END, confirmation_blocks=CONF_LATE)
    both = tuple(sorted(OPTS[0]))

    def hook_plus(k):
        # all-sessions: combined index == filtered index, so +k on the anchor moves the
        # selection block's end by +k; the single-session options keep the plan's hook
        return lambda ws, s: p.anchor_max(ws, s) + (k if tuple(sorted(s)) == both else 0)
    try:                     # [s95g] a refusal here is the named failure, not UNEXPECTED (M6)
        rec = trace(p, domain6(Ctx.f6, p, hook_plus(0)))
    except db().DiscoveryBoundaryError as e:
        rec = {"refused": str(e)}
    check(rec.get("max_selection_index") == 4401, "EDGE-4401-pass", json.dumps(rec))
    msg = refused(lambda: trace(p, domain6(Ctx.f6, p, hook_plus(1))),
                  "draw index 4402", "[0, 4402)", "selection block")
    check(msg is not None and not msg.startswith("WRONG"), "EDGE-4402-refused", str(msg))


def gate_selend():
    p = plan6(Ctx.f6, selection_end_max=END + 1, confirmation_blocks=CONF_LATE)
    d = domain6(Ctx.f6, p, hook=lambda ws, s: 10)   # no anchor reaches the block's limit
    msg = refused(lambda: trace(p, d),
                  "selection_end_max 4403", "draw index 4402", "[0, 4402)")
    check(msg is not None and not msg.startswith("WRONG"), "SELEND-refused", str(msg))
    p_ok = plan6(Ctx.f6, selection_end_max=END, confirmation_blocks=CONF_LATE)
    trace(p_ok, domain6(Ctx.f6, p_ok, hook=lambda ws, s: 10))
    p2 = plan6(Ctx.f6)                              # default: holdout split 4800
    msg = refused(lambda: trace(p2, domain6(Ctx.f6, p2)),
                  "selection_end_max 4800", "draw index 4799")
    check(msg is not None and not msg.startswith("WRONG"), "SELEND-default", str(msg))


def gate_window():
    p = plan6(Ctx.f6, selection_end_max=END, confirmation_blocks=CONF_LATE)
    d = domain6(Ctx.f6, p, hook=lambda ws, s: 10 ** 9)   # anchors up to derived_max
    msg = refused(lambda: trace(p, d), "sieve window", "draw index 5999",
                  "[0, 4402)")
    check(msg is not None and not msg.startswith("WRONG"), "WINDOW-named", str(msg))


def gate_ws_max():
    p = plan6(Ctx.f6, selection_end_max=END, confirmation_blocks=CONF_LATE)
    d = domain6(Ctx.f6, p, hook=lambda ws, s: p.anchor_max(ws, s) + (1 if ws == 50 else 0))
    msg = refused(lambda: trace(p, d), "window_size 50", "draw index 4402")
    check(msg is not None and not msg.startswith("WRONG"), "WSMAX-refused", str(msg))


def gate_sessions():
    p = plan6(Ctx.f6, selection_end_max=END, confirmation_blocks=CONF_LATE)
    d = domain6(Ctx.f6, p, hook=lambda ws, s: p.anchor_max(ws, s) + (1 if list(s) == ["evening"] else 0))
    msg = refused(lambda: trace(p, d), "['evening']")
    check(msg is not None and not msg.startswith("WRONG"), "SESS-refused", str(msg))


def gate_anchor_min():
    p = plan6(Ctx.f6, selection_end_max=END, confirmation_blocks=CONF_LATE)
    d = domain6(Ctx.f6, p, anchor_min=-1)
    msg = refused(lambda: trace(p, d), "anchor -1", "draw index -1")
    check(msg is not None and not msg.startswith("WRONG"), "AMIN-refused", str(msg))


def gate_settings():
    p = planP()
    d = domain6(Ctx.p, p)
    run = lambda: db().enforce_screen_run(p, d, "")                      # noqa: E731
    sha, N = sha_of(Ctx.p), END
    # the committed file missing: refused
    with committed_at(os.path.join(SCRATCH, "no_such_boundary.json")):
        m = refused(run, "missing or unreadable")
        check(m is not None and not m.startswith("WRONG"), "SET-missing", str(m))
    bad = os.path.join(SCRATCH, "boundary_garbage.json")
    open(bad, "w").write("{not json")
    with committed_at(bad):
        m = refused(run, "missing or unreadable")
        check(m is not None and not m.startswith("WRONG"), "SET-unreadable", str(m))
    with committed_at(SCRATCH):                                         # a directory
        m = refused(run, "missing or unreadable")
        check(m is not None and not m.startswith("WRONG"), "SET-unreadable-dir", str(m))
    # [s95c] M21: malformed files give the named refusal, never a raw error
    for aid, raw, needle in (("SET-malformed-utf8", b"\xff\xfe{}", "missing or unreadable"),
                             ("SET-malformed-deep", b"[" * 200000, "missing or unreadable"),
                             ("SET-malformed-list", b"[1, 2]", "not schema"),
                             ("SET-malformed-empty", b"", "missing or unreadable"),
                             ("SET-malformed-dh", json.dumps(
                                 {"schema": SCHEMA, "end_exclusive": END,
                                  "draw_history": "x"}).encode(), "draw_history")):
        f = os.path.join(SCRATCH, f"boundary_{aid}.json")
        open(f, "wb").write(raw)
        with committed_at(f):
            m = refused(run, needle)
        check(m is not None and not m.startswith("WRONG"), aid, f"committed: {m}")
    cases = [("SET-schema", dict(schema="tfm.other.v1"), "not schema"),
             ("SET-schema-v1", dict(schema="tfm.discovery_boundary.v1"), "not schema"),
             ("SET-end-type", dict(end_exclusive=True), "end_exclusive"),
             ("SET-end-type", dict(end_exclusive="4402"), "end_exclusive"),
             ("SET-end-type", dict(end_exclusive=0), "end_exclusive"),
             ("SET-end-gt-count", dict(end_exclusive=N + 1), "> record_count"),
             ("SET-history", dict(draw_history={"sha256": sha}), "draw_history"),
             ("SET-source", dict(source_history={"sha256": "ab", "record_count": N6}),
              "source_history"),
             ("SET-source", dict(source_history={"sha256": "a" * 64, "record_count": N - 1}),
              "source_history"),
             ("SET-source", dict(source_history=[1]), "source_history"),
             ("SET-sha", dict(draw_history={"sha256": "0" * 64, "record_count": N,
                                            "size_bytes": 7}), "is not the history"),
             ("SET-count", dict(end_exclusive=N - 1,
                                draw_history={"sha256": sha, "record_count": N - 1,
                                              "size_bytes": 7}),
              "is not the history"),
             # [s95g] Beta R3 Q1: size_bytes is required (the entry admission's stat check)
             ("SET-size-missing", dict(draw_history={"sha256": sha, "record_count": N}),
              "size_bytes"),
             ("SET-size-type", dict(draw_history={"sha256": sha, "record_count": N,
                                                  "size_bytes": True}), "size_bytes"),
             ("SET-size-type", dict(draw_history={"sha256": sha, "record_count": N,
                                                  "size_bytes": "257537"}), "size_bytes"),
             ("SET-size-type", dict(draw_history={"sha256": sha, "record_count": N,
                                                  "size_bytes": 0}), "size_bytes")]
    for aid, over, needle in cases:
        f = write_settings(os.path.join(SCRATCH, f"boundary_{aid}.json"), END, sha, N, **over)
        with committed_at(f):
            m = refused(run, needle)
        check(m is not None and not m.startswith("WRONG"), aid, f"{over}: {m}")
    with committed_at(REAL_SETTINGS):                      # the real file does not name P
        m = refused(run, "is not the history", "a682d322e6f0")
        check(m is not None and not m.startswith("WRONG"), "SET-no-match", str(m))


def gate_prefix():
    """[s95c] point 1: discovery is given the prefix file, never the full history."""
    p = plan6(Ctx.f6, selection_end_max=END, confirmation_blocks=CONF_LATE)   # trace passes
    d = domain6(Ctx.f6, p)
    trace(p, d)
    full = write_settings(os.path.join(SCRATCH, "boundary_committed_f6.json"), END,
                          sha_of(Ctx.f6), N6)
    with committed_at(full):
        m = refused(lambda: db().enforce_screen_run(p, d, ""), "6000 rows",
                    "more than end_exclusive 4402", "scripts/make_discovery_prefix.py",
                    "prefix file [0, 4402)")
    check(m is not None and not m.startswith("WRONG"), "PFX-rows", str(m))
    # the source history, named as provenance: the same refusal
    with committed_at(Ctx.syn_committed):
        m = refused(lambda: db().enforce_screen_run(p, d, ""), "6000 rows",
                    "scripts/make_discovery_prefix.py")
    check(m is not None and not m.startswith("WRONG"), "PFX-source", str(m))
    # the edge: 4403 rows refused, 4402 rows pass
    f3 = os.path.join(SCRATCH, "prefix_4403.json")
    if not os.path.exists(f3):
        write_rows(f3, prefix_rows(END + 1))
    s3 = write_settings(os.path.join(SCRATCH, "boundary_4403.json"), END, sha_of(f3), END + 1)
    p3 = planP(f3)
    with committed_at(s3):
        m = refused(lambda: db().enforce_screen_run(p3, domain6(f3, p3), ""), "4403 rows",
                    "more than end_exclusive 4402")
    check(m is not None and not m.startswith("WRONG"), "PFX-edge", str(m))
    pp = planP()
    with committed_at(Ctx.syn_committed):
        try:
            rec = db().enforce_screen_run(pp, domain6(Ctx.p, pp), "")
        except Exception as e:                                          # noqa: BLE001
            rec = {"exc": f"{type(e).__name__}: {e}"}
    check(rec.get("settings_file") == Ctx.syn_committed
          and rec.get("end_exclusive") == END, "PFX-prefix-pass", json.dumps(rec))


# [s95e] attack s95x A1-A3: names a real operator shell might export to widen the boundary
ENV_NAMES = (EXTRA_ENV, "TFM_DISCOVERY_BOUNDARY", "TFM_DISCOVERY_BOUNDARY_SETTINGS",
             "TFM_DISCOVERY_BOUNDARY_FILE", "TFM_DISCOVERY_BOUNDARY_PATH", "DISCOVERY_BOUNDARY",
             "DISCOVERY_BOUNDARY_SETTINGS", "TFM_BOUNDARY", "TFM_BOUNDARY_EXTRA",
             "TFM_DISCOVERY_END", "TFM_SETTINGS_PATH", "SETTINGS_PATH")


def _attack_files():
    """The attack's two crossings, rebuilt synthetically: F6 plus one byte (a newline: the same
    6000 rows under other bytes) and a 4402-row non-prefix (F6 rows [1598, 6000) relabelled with
    the dates and sessions of rows [0, 4402)). Each with a settings file that would let it
    through if anything outside SETTINGS_PATH were read."""
    raw = open(Ctx.f6, "rb").read()
    full2 = os.path.join(SCRATCH, "f6_plus_newline.json")
    open(full2, "wb").write(raw + b"\n")
    rows = json.loads(raw)
    relab = [{"date": rows[i]["date"], "session": rows[i]["session"],
              "draw": rows[i + (N6 - END)]["draw"]} for i in range(END)]
    rel = write_rows(os.path.join(SCRATCH, "relabelled_4402.json"), relab)
    w_full = write_settings(os.path.join(SCRATCH, "widen_full2.json"), N6, sha_of(full2), N6)
    w_rel = write_settings(os.path.join(SCRATCH, "widen_relab.json"), END, sha_of(rel), END)
    return full2, rel, w_full, w_rel


def _no_env_outcomes(full2, rel, log=None):
    """Run the boundary on the two crossings and on P, the committed file mirroring the real
    one (draw_history P, source_history F6). Returns {case: message or 'PASS end=...'}."""
    res = {}
    with committed_at(Ctx.syn_committed):
        for case, fx, mk in (("full2", full2, lambda f: plan6(f)),
                             ("relabelled", rel, lambda f: planP(f)),
                             ("prefix", Ctx.p, lambda f: planP(f))):
            pl = mk(fx)
            dm = domain6(fx, pl)
            real_env = os.environ
            if log is not None:          # record every environment read of the call itself
                os.environ = _RecEnv(real_env, log)
            try:
                r = db().enforce_screen_run(pl, dm, "")
                res[case] = f"PASS end={r['end_exclusive']} file={r['settings_file']}"
            except Exception as e:                                      # noqa: BLE001
                res[case] = f"{type(e).__name__}: {e}"
            finally:
                os.environ = real_env
    return res


class _RecEnv(dict):
    """os.environ stand-in that records every key read or listed."""
    def __init__(self, base, log):
        super().__init__(base)
        self.log = log

    def __getitem__(self, k):
        self.log.append(k)
        return super().__getitem__(k)

    def get(self, k, d=None):
        self.log.append(k)
        return super().get(k, d)

    def __contains__(self, k):
        self.log.append(k)
        return super().__contains__(k)

    def __iter__(self):
        self.log.append("<iter>")
        return super().__iter__()

    def keys(self):
        self.log.append("<keys>")
        return super().keys()

    def items(self):
        self.log.append("<items>")
        return super().items()


_NO_ENV_CHILD = r"""
import importlib.util, json, os, sys
suite, scratch = sys.argv[1:3]
os.environ["S95A_SCRATCH"] = scratch
spec = importlib.util.spec_from_file_location("_db_suite", suite)
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
T.setup()
os.write(1, ("RESULT " + json.dumps(T._no_env_outcomes(*sys.argv[3:5]), sort_keys=True)
             + "\n").encode())
"""


def gate_no_env():
    """[s95e] attack s95x A1-A3: no environment variable, of any name, supplies or widens the
    boundary. (a) The module's code names no environment, argv or argparse. (b) During the
    whole boundary call not one environment key is read or listed. (c) The two crossings the
    attack built (one byte added to the full history; a relabelled 4402-row non-prefix) are
    refused with the variables exported under twelve names, each pointing at a file that
    would let them through, in this process and in a child process that really inherits
    them, with the same outcome as with none set; the 4402-row prefix still passes."""
    m = db()
    src = getattr(m, "__mutated_source__", None) or open(m.__file__).read()
    names = {n.attr if isinstance(n, ast.Attribute) else n.id for n in ast.walk(ast.parse(src))
             if isinstance(n, (ast.Attribute, ast.Name))}
    bad = names & {"environ", "environb", "getenv", "getenvb", "argv", "argparse", "putenv"}
    check(not bad, "NOENV-ast", f"utils/discovery_boundary.py names {sorted(bad)}")
    full2, rel, w_full, w_rel = _attack_files()
    for k in ENV_NAMES:
        os.environ.pop(k, None)
    clean = _no_env_outcomes(full2, rel)
    check(clean["full2"].startswith("DiscoveryBoundaryError") and "is not the history"
          in clean["full2"] and clean["relabelled"].startswith("DiscoveryBoundaryError")
          and "is not the history" in clean["relabelled"]
          and clean["prefix"].startswith("PASS end=4402"), "NOENV-clean", json.dumps(clean))
    log = []
    recorded = _no_env_outcomes(full2, rel, log)
    check(recorded == clean, "NOENV-reads", json.dumps(recorded))
    check(not log, "NOENV-reads", f"environment keys read during the boundary call: {log[:20]}")
    for widen in (w_full, w_rel):
        old = {k: os.environ.get(k) for k in ENV_NAMES}
        try:
            for k in ENV_NAMES:
                os.environ[k] = widen
            dirty = _no_env_outcomes(full2, rel)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        check(dirty == clean, "NOENV-A1", f"exported {os.path.basename(widen)}: "
              f"{json.dumps(dirty)} != {json.dumps(clean)}")
    if os.environ.get("S95A_MUT"):
        return                       # the child reads files from disk, not the mutant
    child = os.path.join(SCRATCH, "no_env_child.py")
    open(child, "w").write(_NO_ENV_CHILD)
    outs = []
    for env_add in ({}, {k: w_full for k in ENV_NAMES}, {k: w_rel for k in ENV_NAMES}):
        env = {k: v for k, v in os.environ.items() if k not in ENV_NAMES}
        env.update(env_add, CUDA_VISIBLE_DEVICES="")
        p = subprocess.run([sys.executable, "-u", child, os.path.abspath(__file__), SCRATCH,
                            full2, rel], capture_output=True, text=True, timeout=600, env=env)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        check(p.returncode == 0 and line, "NOENV-child", p.stderr[-600:])
        outs.append(json.loads(line[-1][7:]))
    check(outs[0] == outs[1] == outs[2] == clean, "NOENV-child",
          json.dumps(outs)[:900])


def gate_no_relax():
    p = planP(selection_end_max=3000, confirmation_blocks=[[3000, END]])
    d = domain6(Ctx.p, p)
    tight = write_settings(os.path.join(SCRATCH, "boundary_committed_tight.json"), 4300,
                           sha_of(Ctx.p), END)
    # [s95e] the removed variable exported, naming the same history with 4402: ignored
    with committed_at(tight), env_extra(Ctx.p_settings):
        m = refused(lambda: db().enforce_screen_run(p, d, ""), "[0, 4300)")
    check(m is not None and not m.startswith("WRONG"), "NORELAX-refused", str(m))


def gate_plan_domain():
    p = planP()
    d = domain6(Ctx.p, p, dataset_sha256="f" * 64)
    m = refused(lambda: db().enforce_screen_run(p, d, ""), "anchor domain sha256")
    check(m is not None and not m.startswith("WRONG"), "PD-refused", str(m))
    m = refused(lambda: db().enforce_screen_run(None, d, ""), "no plan")
    check(m is not None and not m.startswith("WRONG"), "PD-none", str(m))


def _trse(path, n=None, raw=None):
    with open(path, "w") as f:
        if raw is not None:
            f.write(raw)
        else:
            json.dump({"trse_version": "1.15.0",
                       "context_identity": {"dataset": {"sha256": "x", "record_count": n}}}, f)
    return path


def gate_trse():
    m = db()
    check(m.check_trse_context("", END) is None, "TRSE-empty", "")
    check(m.check_trse_context(os.path.join(SCRATCH, "absent_ctx.json"), END) is None,
          "TRSE-absent", "")
    check(m.check_trse_context(_trse(os.path.join(SCRATCH, "ctx_in.json"), END), END) == END,
          "TRSE-inside", "")
    for aid, kw, needle in (("TRSE-past", dict(n=END + 1), "draw index 4402"),
                            ("TRSE-past", dict(n=18068), "draw index 18067"),
                            ("TRSE-unreadable", dict(raw="{bad"), "cannot be read"),
                            ("TRSE-unreadable", dict(raw='{"trse_version": "1.15.0"}'),
                             "cannot be read"),
                            ("TRSE-past", dict(n="4402"), "outside")):
        f = _trse(os.path.join(SCRATCH, f"ctx_{aid}.json"), **kw)
        r = refused(lambda: m.check_trse_context(f, END), needle)
        check(r is not None and not r.startswith("WRONG"), aid, f"{kw}: {r}")
    p = planP()
    f = _trse(os.path.join(SCRATCH, "ctx_full.json"), N6)
    r = refused(lambda: m.enforce_screen_run(p, domain6(Ctx.p, p), f), "Step 0 context")
    check(r is not None and not r.startswith("WRONG"), "TRSE-enforce", str(r))


def _ow_kw(sampler, **over):
    R = rs()
    cfgp = R.screen_cfg_file()
    kw = R._ow_good(Ctx.rs_fx, cfgp, **over)
    if sampler == "bayes":
        kw.update(step1_sampler=R.DEFAULT, step1_sampler_seed=None)
    return kw


def _gate_ow(sampler, tag):
    R = rs()
    with committed_at(Ctx.rs_settings):
        cap, exc = R._ow_capture(_ow_kw(sampler))
    check(cap["optimize"] is not None and cap["optimize"]["scorer"] == "ScreenScorer",
          f"{tag}-inside", f"{type(exc).__name__}: {exc}")
    want = "OptunaRandomSearch" if sampler == "random" else "OptunaBayesianSearch"
    check(cap["optimize"]["entry"] == want, f"{tag}-arm", str(cap["optimize"]["entry"]))
    attrs0 = cap["optimize"]["strategy_attrs"]     # [s95g] seam checked last (W2, W3)
    # [s95e] attack s95x E1: the saved results carry the boundary that governed the run
    # (window_optimizer.py hop 2 copies results['step1_screen'] into optimal_window_config)
    rec = ((cap["saved"] or {}).get("step1_screen") or {}).get("discovery_boundary")
    tight = write_settings(os.path.join(SCRATCH, f"boundary_rs_1000_{tag}.json"), 1000,
                           sha_of(Ctx.rs_fx), 2000)
    with committed_at(tight):        # [s95c] the seam refuses a file this wide; committed it is
        cap, exc = R._ow_capture(_ow_kw(sampler))
    check(cap["optimize"] is None and isinstance(exc, db().DiscoveryBoundaryError)
          and "[0, 1000)" in str(exc) and "2000 rows" in str(exc),
          f"{tag}-refused", f"optimize={cap['optimize'] is not None} {type(exc).__name__}: {exc}")
    with committed_at(REAL_SETTINGS):
        cap, exc = R._ow_capture(_ow_kw(sampler))
    check(cap["optimize"] is None and isinstance(exc, db().DiscoveryBoundaryError)
          and "is not the history" in str(exc), f"{tag}-identity",
          f"optimize={cap['optimize'] is not None} {type(exc).__name__}: {exc}")
    # [s95g] the saved record (E1) is checked after the refusals as well, for the same reason
    check(rec == {"end_exclusive": 2000, "settings_sha256": sha_of(Ctx.rs_settings),
                  "dataset_sha256": sha_of(Ctx.rs_fx), "settings_file": Ctx.rs_settings},
          f"{tag}-record", f"saved step1_screen.discovery_boundary = {rec}")
    wo_src = open(os.path.join(ROOT, "window_optimizer.py")).read()
    check("        optimal_config['step1_screen'] = results.get('step1_screen') or {" in wo_src,
          f"{tag}-record", "hop 2 no longer copies results['step1_screen'] verbatim")
    # [s95f] Beta R1 Q4: the search is handed the screen study tag for the resume check.
    # [s95g] Checked after the refusals, so a mutant that skips the whole boundary block (W2,
    # W3) is caught by the refusal it removes, and Q4e (the seam line alone) still lands here.
    check("_step1_screen_study_tag" in attrs0, f"{tag}-tag-seam", str(attrs0))


def gate_ow_bayes():
    _gate_ow("bayes", "OWB")


def gate_ow_random():
    _gate_ow("random", "OWR")


def gate_ow_trse():
    R = rs()
    f = _trse(os.path.join(SCRATCH, "ctx_rs.json"), 2001)     # [s95c] end is now 2000
    for sampler in ("bayes", "random"):
        with committed_at(Ctx.rs_settings):
            cap, exc = R._ow_capture(_ow_kw(sampler, trse_context_file=f))
        check(cap["optimize"] is None and isinstance(exc, db().DiscoveryBoundaryError)
              and "Step 0 context" in str(exc), "OWT-refused",
              f"{sampler}: optimize={cap['optimize'] is not None} {type(exc).__name__}: {exc}")


def gate_study():
    """[s95c] point 4: a resumed bayesian screen study is bound to the dataset sha256 and the
    boundary settings sha256 (both in the screen study tag the first trial stores)."""
    import optuna
    from utils.step1_screen import screen_study_check, Step1ScreenError
    R = rs()
    wif, _ = R._ow()
    made = []
    base_cls = wif.Step1ChunkState

    class Rec(base_cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
    alt = os.path.join(SCRATCH, "boundary_rs_alt.json")      # same values, other bytes
    obj = json.load(open(Ctx.rs_settings))
    obj["note"] = "same boundary, other file bytes"
    json.dump(obj, open(alt, "w"))
    tags = []
    wif.Step1ChunkState = Rec
    try:
        for f in (Ctx.rs_settings, alt):
            del made[:]
            with committed_at(f):
                cap, exc = R._ow_capture(_ow_kw("bayes"))
            check(cap["optimize"] is not None and len(made) == 1, "STUDY-ran",
                  f"{type(exc).__name__}: {exc}")
            tags.append(made[0].screen_tag)
    finally:
        wif.Step1ChunkState = base_cls
    want = (f"|dataset_sha256={sha_of(Ctx.rs_fx)}|boundary_sha256={sha_of(Ctx.rs_settings)}")
    check(tags[0].startswith("screen_hits:") and tags[0].endswith(want), "STUDY-tag",
          f"{tags[0]} !endswith {want}")
    check(tags[1] != tags[0] and tags[1].endswith(sha_of(alt)), "STUDY-tag", str(tags))
    other_ds = tags[0].replace(sha_of(Ctx.rs_fx), "d" * 64)
    st = optuna.create_study(study_name="s95c_study_bind", storage=None)
    screen_study_check(st, tags[0], 0)                       # first trial stores the tag
    screen_study_check(st, tags[0], 1)                       # same run identity resumes
    for aid, t in (("STUDY-boundary", tags[1]), ("STUDY-dataset", other_ds)):
        try:
            screen_study_check(st, t, 2)
            ok = False
        except Step1ScreenError as e:
            ok = "is tagged" in str(e)
        check(ok, aid, f"a study tagged {tags[0]!r} accepted {t!r}")


# ---------------------------------------------------------------- prefix tool -----
def tool():
    return importlib.import_module("scripts.make_discovery_prefix")


def _pub(dirname, rows):
    """A synthetic publication: version file + daily3_current.json pointer. Returns the pointer."""
    os.makedirs(dirname, exist_ok=True)
    data = json.dumps(rows).encode()
    sha = hashlib.sha256(data).hexdigest()
    fn = f"daily3-20260101T000000000000Z-{sha[:12]}.json"
    open(os.path.join(dirname, fn), "wb").write(data)
    ptr = os.path.join(dirname, "daily3_current.json")
    json.dump({"manifest_schema_version": 1, "version_id": fn[:-5], "filename": fn,
               "sha256": sha, "size_bytes": len(data), "record_count": len(rows)},
              open(ptr, "w"))
    return ptr


def _tool_settings(path, src_rows, pre_sha, **dh_over):
    pre = src_rows[:END]
    dh = {"sha256": pre_sha, "record_count": END,
          "size_bytes": len(json.dumps(pre).encode()),                  # [s95g]
          "first_row": {"index": 0, "date": pre[0]["date"], "session": pre[0]["session"]},
          "last_row": {"index": END - 1, "date": pre[-1]["date"],
                       "session": pre[-1]["session"]}}
    dh.update(dh_over)
    out = src_rows[END]
    src_data = json.dumps(src_rows).encode()
    return write_settings(path, END, pre_sha, END, draw_history=dh, source_history={
        "sha256": hashlib.sha256(src_data).hexdigest(), "record_count": len(src_rows),
        "first_row_outside": {"index": END, "date": out["date"], "session": out["session"]}})


def _run_tool(out_path, ptr, settings):
    import contextlib
    import io
    o, e = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
        rc = tool().main([out_path, "--pointer", ptr, "--settings", settings])
    return rc, o.getvalue(), e.getvalue()


REPORT_KEYS = {"end_exclusive", "first", "first_outside", "last", "out", "prefix_rows",
               "prefix_sha256", "prefix_size_bytes", "settings_file", "settings_sha256", "source_file",
               "source_matches_settings", "source_rows", "source_sha256", "written_sha256"}


def _outside_tmp(tag):
    """[s95e] a fresh folder outside any git work tree (the tool refuses one inside)."""
    import tempfile
    d = tempfile.mkdtemp(prefix=f"s95e_{tag}_")
    precondition(tool().git_work_tree_of(os.path.join(d, "x")) is None, "TOOL-outside",
                 f"{d} is inside a git work tree; set TMPDIR outside any repository")
    return d


def gate_tool():
    T = _outside_tmp("tool")          # [s95e] D1: the tool refuses a folder inside a work tree
    src = prefix_rows(N6)
    ptr = _pub(os.path.join(T, "pub"), src)
    psha = sha_of(Ctx.p)
    st = _tool_settings(os.path.join(T, "settings.json"), src, psha)
    o1, o2 = os.path.join(T, "a.json"), os.path.join(T, "b.json")
    rc, so, se = _run_tool(o1, ptr, st)
    check(rc == 0, "TOOL-ok", se[-600:])
    rep = json.loads(so)
    check(set(rep) == REPORT_KEYS and rep["first"] == [src[0]["date"], src[0]["session"]]
          and rep["last"] == [src[END - 1]["date"], src[END - 1]["session"]],
          "TOOL-print", f"report keys {sorted(rep)}")
    check(sha_of(o1) == psha == rep["written_sha256"] == rep["prefix_sha256"]
          and json.load(open(o1)) == src[:END], "TOOL-ok", "prefix bytes or rows differ")
    check(os.stat(o1).st_mode & 0o777 == 0o444 and os.stat(o1).st_nlink == 1
          and sorted(os.listdir(T)) == ["a.json", "pub", "settings.json"],
          "TOOL-mode", f"{oct(os.stat(o1).st_mode)} {os.listdir(T)}")
    rc, so, se = _run_tool(o2, ptr, st)
    check(rc == 0 and sha_of(o2) == sha_of(o1), "TOOL-determinism", se[-300:])
    # never overwrites: the CLI and the writer itself
    before = open(o1, "rb").read()
    rc, so, se = _run_tool(o1, ptr, st)
    check(rc == 2 and "never overwritten" in se and open(o1, "rb").read() == before,
          "TOOL-no-overwrite", se[-300:])
    try:
        tool().write_new(o1, b"[]")
        ok = False
    except tool().PrefixError as e:
        ok = "never overwritten" in str(e)
    check(ok and open(o1, "rb").read() == before
          and sorted(os.listdir(T)) == ["a.json", "b.json", "pub", "settings.json"],
          "TOOL-no-overwrite", "write_new replaced an existing file")

    def refuses(aid, rows, settings, needle):
        d = os.path.join(T, aid)
        p_ = _pub(os.path.join(d, "pub"), rows)
        out_ = os.path.join(d, "out.json")
        rc_, so_, se_ = _run_tool(out_, p_, settings)
        check(rc_ == 2 and needle in se_ and not os.path.exists(out_)
              and [f for f in os.listdir(d) if f != "pub"] == [], aid, se_[-400:])
    refuses("TOOL-sha", src, _tool_settings(os.path.join(T, "s_sha.json"), src, "c" * 64),
            "not the settings file's draw_history.sha256")
    refuses("TOOL-size", src, _tool_settings(os.path.join(T, "s_size.json"), src, psha,
                                             size_bytes=sha_size(Ctx.p) + 1),
            "not the settings file's draw_history.size_bytes")              # [s95g]
    refuses("TOOL-rows", src, _tool_settings(os.path.join(T, "s_rows.json"), src, psha,
                                             last_row={"index": END - 1, "date": "1999-01-01",
                                                       "session": "midday"}), "draw_history.last_row")
    refuses("TOOL-count", src[:END], st, "needs more than end_exclusive")
    swapped = [dict(r) for r in src]
    swapped[100], swapped[101] = swapped[101], swapped[100]
    refuses("TOOL-order", swapped, st, "not in (date, session) order")
    rep_rows = [dict(r) for r in src]
    rep_rows[100].update(date=rep_rows[99]["date"], session=rep_rows[99]["session"])
    refuses("TOOL-repeat", rep_rows, st, "repeated (date, session)")
    shutil.rmtree(T, ignore_errors=True)


_KILL_CHILD = r"""
import os, signal, sys
root, out = sys.argv[1:3]
sys.path.insert(0, root)
import scripts.make_discovery_prefix as M
M.os.chmod = lambda *a: os.kill(os.getpid(), signal.SIGKILL)   # killed after the temp write
M.write_new(out, b"[1, 2, 3]")
"""


def gate_tool_repo():
    """[s95e] attack s95x D1-D3: the prefix tool refuses an OUT inside any git work tree (this
    repository, a name *.json does not cover, through a symlink, another work tree whose .git
    is a file), writing and reading nothing; its temp file is mode 0600; a temp file left by a
    killed run is removed by the next run."""
    t = tool()
    inside = os.path.join(ROOT, "data", f"s95e_tool_repo_{os.getpid()}")
    shutil.rmtree(inside, ignore_errors=True)
    os.makedirs(inside)
    T = _outside_tmp("repo")
    try:
        other = os.path.join(T, "other_wt")
        os.makedirs(os.path.join(other, "sub"))
        open(os.path.join(other, ".git"), "w").write("gitdir: /nowhere\n")   # a linked work tree
        os.symlink(inside, os.path.join(T, "link_in"))
        ptr = os.path.join(T, "no_such_pointer.json")      # never read: refused first
        for aid, outp in (("REPO-refused", os.path.join(inside, "discovery_prefix")),
                          ("REPO-refused", os.path.join(inside, "p.json")),
                          ("REPO-refused", os.path.join(T, "link_in", "p.json")),
                          ("REPO-refused", os.path.join(other, "sub", "p.json"))):
            rc, so, se = _run_tool(outp, ptr, REAL_SETTINGS)
            check(rc == 2 and "inside the git work tree" in se, aid, f"{outp}: rc={rc} {se[-300:]}")
            try:
                t.write_new(outp, b"[1]")
                ok = False
            except t.PrefixError as e:
                ok = "inside the git work tree" in str(e)
            check(ok, aid, f"write_new accepted {outp}")
        check(os.listdir(inside) == [] and sorted(os.listdir(os.path.join(other, "sub"))) == [],
              "REPO-refused", f"written: {os.listdir(inside)}")
        # D3: SIGKILL after the temp write leaves OUT.tmp.<pid> (0600); the next run removes it
        out_ = os.path.join(T, "killed.json")
        child = os.path.join(T, "kill_child.py")
        open(child, "w").write(_KILL_CHILD)
        subprocess.run([sys.executable, child, ROOT, out_])
        left = [f for f in os.listdir(T) if f.startswith("killed.json.tmp.")]
        check(len(left) == 1 and not os.path.exists(out_), "REPO-killed-left",
              f"after SIGKILL: {sorted(os.listdir(T))}")
        mode = os.stat(os.path.join(T, left[0])).st_mode & 0o777
        check(mode == 0o600, "REPO-tmp-mode", oct(mode))
        seen = {}                     # in process too (a mutant is not in the child's file)
        real_chmod = os.chmod

        def spy(path, mode, *a, **k):
            seen.setdefault("mode", os.stat(path).st_mode & 0o777)
            return real_chmod(path, mode, *a, **k)
        os.chmod = spy
        try:
            t.write_new(os.path.join(T, "spy.json"), b"[1]")
        finally:
            os.chmod = real_chmod
        check(seen.get("mode") == 0o600, "REPO-tmp-mode", f"temp mode {seen}")
        live = os.path.join(T, "killed.json.tmp.1")          # pid 1 is running: not ours
        open(live, "w").write("x")
        t.write_new(out_, b"[1, 2, 3]")
        check(sorted(f for f in os.listdir(T) if f.startswith("killed.json")) ==
              ["killed.json", "killed.json.tmp.1"] and open(out_, "rb").read() == b"[1, 2, 3]",
              "REPO-killed-cleaned", f"after the next run: {sorted(os.listdir(T))}")
    finally:
        shutil.rmtree(inside, ignore_errors=True)
        shutil.rmtree(T, ignore_errors=True)


def gate_plan_one_read():
    """[s95e] attack s95x B1: build_screen_plan hashes and parses the same bytes. The file is
    replaced (os.replace, as a concurrent writer would) the moment the first read of it is
    closed; the plan's sha256 and its draws must both be the first file's."""
    import builtins
    import utils.step1_screen as S
    from window_optimizer import step1_holdout_split_point
    rows = json.loads(open(Ctx.f6).read())
    relab = [{"date": rows[i]["date"], "session": rows[i]["session"],
              "draw": rows[i + (N6 - END)]["draw"]} for i in range(END)]
    X = os.path.join(SCRATCH, "one_read_X.json")
    shutil.copyfile(Ctx.p, X)
    swap = write_rows(os.path.join(SCRATCH, "one_read_swap.json"), relab)
    p_draws = [r["draw"] for r in json.loads(open(Ctx.p).read())]
    state = {"swapped": False}

    class _F:
        def __init__(self, f):
            self.f = f

        def __getattr__(self, a):
            return getattr(self.f, a)

        def __iter__(self):
            return iter(self.f)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()

        def close(self):
            self.f.close()
            if not state["swapped"]:
                state["swapped"] = True
                os.replace(swap, X)

    def hooked(file, *a, **k):
        f = builtins.open(file, *a, **k)
        same = isinstance(file, str) and os.path.abspath(file) == X
        return _F(f) if same and not state["swapped"] else f
    S.open = hooked                       # module global: shadows builtins.open in step1_screen
    try:
        plan = S.build_screen_plan("screen_hits", rs().ts().cfg(selection_end_max=3808,
                                   confirmation_blocks=CONF_P), X, OPTS,
                                   split_point_fn=step1_holdout_split_point,
                                   expected_sha256=sha_of(Ctx.p))
    finally:
        del S.open
    check(state["swapped"] and sha_of(X) != sha_of(Ctx.p), "ONEREAD-swapped",
          "the swap did not happen: the gate proves nothing")
    check(plan.dataset_sha256 == sha_of(Ctx.p) and plan._draws == p_draws
          and len(plan.sessions_by_row) == END, "ONEREAD-draws",
          "the plan's sha256 is the first file's but its draws are another file's")
    # attack B2 (unchanged code): the miner worker hashes the path per trial and refuses the
    # file now in place, so a swap after the plan cannot reach the sieve either
    from miner.range_miner_worker import ResidueResolver, ResidueVerificationError
    try:
        ResidueResolver().resolve({"dataset_path": X, "window_size": 10, "window_anchor": 0,
                                   "generator_phase": 0, "dataset_sha256": sha_of(Ctx.p)})
        ok = False
    except ResidueVerificationError:
        ok = True
    check(ok, "ONEREAD-worker", "the worker accepted the swapped file")


def gate_study_pruned():
    """[s95e] attack s95x C1: an untagged derived-anchor study whose earlier trials were all
    PRUNED (TPE reads their intermediate values), or that holds a stale trial with
    intermediate values, is refused by the screen study check; a fresh study (only the
    current trial, or a waiting enqueued pin) is accepted and tagged."""
    import optuna
    from optuna.distributions import IntDistribution
    from optuna.trial import TrialState, create_trial
    from utils.step1_screen import screen_study_check, Step1ScreenError
    from utils.window_anchor_domain import (anchor_domain_study_check, anchor_domain_tag,
                                            ANCHOR_DOMAIN_STUDY_ATTR)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    atag = anchor_domain_tag(True, True)
    run_tag = "screen_hits:abc|dataset_sha256=" + "1" * 64 + "|boundary_sha256=" + "2" * 64
    dist = {"window_size": IntDistribution(2, 50)}
    cases = []
    st = optuna.create_study(direction="maximize")
    st.set_user_attr(ANCHOR_DOMAIN_STUDY_ATTR, atag)
    for v in (5.0, 900.0):
        st.add_trial(create_trial(state=TrialState.PRUNED, params={"window_size": 8},
                                  distributions=dist, intermediate_values={0: v}))
    cases.append(("PRUNED-refused", st))
    st2 = optuna.create_study(direction="maximize")
    st2.set_user_attr(ANCHOR_DOMAIN_STUDY_ATTR, atag)
    st2.add_trial(create_trial(state=TrialState.FAIL, params={"window_size": 8},
                               distributions=dist, intermediate_values={0: 7.0}))
    cases.append(("PRUNED-stale-values", st2))
    for aid, s_ in cases:
        anchor_domain_study_check(s_, atag, 2)
        try:
            screen_study_check(s_, run_tag, 2)
            ok = False
        except Step1ScreenError as e:
            ok = "untagged" in str(e)
        check(ok and "step1_objective" not in s_.user_attrs, aid,
              f"study with {[t.state.name for t in s_.trials]} accepted on resume")
    fresh = optuna.create_study(direction="maximize")
    fresh.enqueue_trial({"window_size": 9})
    fresh.enqueue_trial({"window_size": 10})
    cur = fresh.ask()
    screen_study_check(fresh, run_tag, cur.number)
    check(fresh.user_attrs.get("step1_objective") == run_tag, "PRUNED-fresh-ok",
          str(fresh.user_attrs))




class _Sentinel(Exception):
    pass


def _sabotage():
    m = db()
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise _Sentinel("boundary called")
    old = m.enforce_screen_run
    m.enforce_screen_run = boom
    return calls, lambda: setattr(m, "enforce_screen_run", old)


def gate_ow_np2():
    from utils.window_anchor_domain import WindowAnchorDomainError
    R = rs()
    calls, undo = _sabotage()
    try:
        with committed_at(Ctx.rs_settings):
            cap, exc = R._ow_capture(_ow_kw("bayes", n_parallel=2))
    finally:
        undo()
    check(cap["optimize"] is None and isinstance(exc, WindowAnchorDomainError)
          and "n_parallel=2" in str(exc) and not calls, "NP2-refused-before",
          f"calls={len(calls)} {type(exc).__name__}: {exc}")


def gate_nonscreen():
    R = rs()
    calls, undo = _sabotage()
    try:
        with committed_at(os.path.join(SCRATCH, "no_such_boundary.json")):
            kw = dict(dataset_path=Ctx.rs_fx, seed_start=0, seed_count=1000, max_iterations=4)
            cap, exc = R._ow_capture(kw)
    finally:
        undo()
    check(not calls and cap["optimize"] is not None and cap["saved"] is not None
          and cap["optimize"]["scorer"] == "BidirectionalCountScorer", "NS-not-called",
          f"calls={len(calls)} {type(exc).__name__}: {exc}")
    # text: the Step 1 files differ from base only by guarded blocks and registered hunks
    for rel in STEP1_FILES:
        base = subprocess.check_output(["git", "-C", ROOT, "show", f"{BASE}:{rel}"]).decode()
        for commit, hunks in _NONSCREEN_HUNKS[rel]:
            base = _register_nonscreen_hunks(base, rel, commit, hunks)
        live = _nonscreen_live(rel)
        if rel != "window_optimizer_integration_final.py":
            # [s95f] the entry admission and the resume check: every new line sits in a block
            # whose guard is a screen objective or the screen study tag (absent off a screen)
            if rel == "window_optimizer.py":
                live = _strip_item43(live)             # [l161a] registered: items 43 and 35
            stripped, guards = _strip_s95f(live)
            if rel == "window_optimizer.py":
                stripped = _strip_item7_u4(stripped)   # [s99f] registered: item 7 U4 split check
            if rel == "window_optimizer_bayesian.py":
                stripped = _strip_b161(stripped)       # [s616a] registered: B161 run id line
            want = {"window_optimizer.py": 3, "window_optimizer_bayesian.py": 2}[rel]
            check(base == stripped, "NS-text", f"{rel} differs from {BASE[:7]} outside the "
                  f"s95f screen-guarded blocks")
            check(len(guards) == want and all(any(g in x for g in _S95F_GUARDS) for x in guards),
                  "NS-text", f"{rel}: s95f blocks {guards}")
            continue
        start = live.index("        if _s1_screen_cfg is not None:\n            # [DISCOVERY BOUNDARY]")
        end = live.index("        if _s1_sampler != 'optuna_bayesian':\n            # [STEP1 SAMPLER] placed")
        block = live[start:end]
        check(base == live[:start] + live[end:] and base != live, "NS-text",
              f"{rel} differs from {BASE[:7]} outside the guarded block and registered hunks")
        check(block.count("\n") == 13 and "_db_enforce(" in block   # [s95f] +1: the tag seam
              and "strategy._step1_screen_study_tag = _s1_chunk.screen_tag" in block,
              "NS-text", block)
    _nonscreen_cli()                                              # [s95f] the CLI entry
    # runtime: plain and screen captures under base and live code are identical
    if os.environ.get("S95A_MUT"):
        return                       # the subprocess comparison reads files, not the mutant
    hs = os.path.join(SCRATCH, "base_ow")
    os.makedirs(hs, exist_ok=True)
    for rel in STEP1_FILES:
        open(os.path.join(hs, rel), "w").write(subprocess.check_output(
            ["git", "-C", ROOT, "show", f"{BASE}:{rel}"]).decode())
    child = os.path.join(SCRATCH, "default_ow_child.py")
    open(child, "w").write(R._DEFAULT_OW_CHILD)
    cfgp = R.screen_cfg_file()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")      # [s95e] the child sets SETTINGS_PATH

    def run(src):
        p = subprocess.run([sys.executable, "-u", child, ROOT, os.environ["S90D_SCRATCH"],
                            Ctx.rs_fx, src, cfgp], capture_output=True, text=True,
                           timeout=600, env=env)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        check(p.returncode == 0 and line, "NS-ran", f"{src}: {p.stderr[-800:]}")
        return json.loads(line[-1][7:])
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        b, l = ex.map(run, (hs, "LIVE"))
    for part in ("plain", "screen"):
        bb, lb = R._pop_boundary_record(b[part]), R._pop_boundary_record(l[part])  # [s95e] E1
        bt, lt = R._pop_screen_tag_attr(b[part]), R._pop_screen_tag_attr(l[part])  # [s95f]
        check(not bt and lt == (part == "screen"), "NS-identical",
              f"{part}: screen study tag seam base={bt} live={lt}")
        check(bb is None and (lb is None if part == "plain" else lb is not None),
              "NS-identical", f"{part}: boundary record base={bb} live={lb}")
        # B160 (59256bd) deliberately changed trial_history_context.run_id.
        for capture in (b[part], l[part]):
            call = capture["cap"]["optimize"] or {}
            call.get("kw", {}).get("trial_history_context", {}).pop("run_id", None)
        check(b[part]["exc"] == "_Reached" and b[part] == l[part], "NS-identical",
              f"{part}: base={json.dumps(b[part], sort_keys=True)[:500]} "
              f"live={json.dumps(l[part], sort_keys=True)[:500]}")


# ---------------------------------------------------------------- fix pass 3 [s95f] ----
class _ReachedRBO(Exception):
    pass


class _Counted:
    """[s95g] Beta R3 Q1: a file object of a watched file that counts what is read from it."""
    def __init__(self, f, rec, rp, who):
        self._f, self._rec, self._rp, self._who = f, rec, rp, who

    def _add(self, n):
        if n:
            k = (self._rp, self._who)
            self._rec.nbytes[k] = self._rec.nbytes.get(k, 0) + n
        return n

    def read(self, *a):
        b = self._f.read(*a)
        self._add(len(b) if b else 0)
        return b

    def read1(self, *a):
        b = self._f.read1(*a)
        self._add(len(b) if b else 0)
        return b

    def readline(self, *a):
        b = self._f.readline(*a)
        self._add(len(b))
        return b

    def readlines(self, *a):
        ls = self._f.readlines(*a)
        self._add(sum(len(x) for x in ls))
        return ls

    def readinto(self, buf):
        return self._add(self._f.readinto(buf) or 0) or 0

    def readinto1(self, buf):
        return self._add(self._f.readinto1(buf) or 0) or 0

    def __iter__(self):
        return self

    def __next__(self):
        line = next(self._f)
        self._add(len(line))
        return line

    def __enter__(self):
        self._f.__enter__()
        return self

    def __exit__(self, *a):
        return self._f.__exit__(*a)

    def __getattr__(self, name):
        return getattr(self._f, name)


class _Recorder:
    """[s95f] Beta R1 Q2: records every open of a watched file (path, mode, calling file), every
    JSON decode of a watched file's bytes, and the P0.5 gate and hop 2 calls, in order.
    [s95g] Beta R3 Q1: also os.open of a watched file ("osopen"), and the bytes read from each
    watched file per opener (nbytes[(path, opener)]: file-object reads and os.read)."""
    def __init__(self, paths):
        self.watch = {os.path.realpath(p): open(p, "rb").read() for p in paths}
        self.events = []
        self.nbytes = {}
        self._fds = {}

    def bytes_read(self, path, who=None):
        rp = os.path.realpath(path)
        return sum(n for (p_, w), n in self.nbytes.items() if p_ == rp and who in (None, w))

    def _rp(self, f):
        try:
            return os.path.realpath(f) if isinstance(f, (str, bytes, os.PathLike)) else None
        except Exception:                                               # noqa: BLE001
            return None

    def _caller(self):
        f = sys._getframe(2)
        while f is not None and f.f_code.co_filename in (__file__, json.__file__):
            f = f.f_back
        return os.path.relpath(f.f_code.co_filename, ROOT) if f is not None else "?"

    def __enter__(self):
        import builtins
        import io as _io
        self.saved = (builtins.open, _io.open, json.loads, json.load, os.open, os.read)
        real_open, real_loads, real_load = builtins.open, json.loads, json.load
        real_osopen, real_osread = os.open, os.read
        rec = self

        def r_open(file, mode="r", *a, **k):
            rp = rec._rp(file)
            f = real_open(file, mode, *a, **k)
            if rp in rec.watch:
                who = rec._caller()
                rec.events.append(("open", rp, mode, who))
                return _Counted(f, rec, rp, who)
            return f

        def r_osopen(path, flags, *a, **k):
            rp = rec._rp(path)
            fd = real_osopen(path, flags, *a, **k)
            if rp in rec.watch:
                who = rec._caller()
                rec.events.append(("osopen", rp, "", who))
                rec._fds[fd] = (rp, who)
            return fd

        def r_osread(fd, n):
            b = real_osread(fd, n)
            if fd in rec._fds and b:
                k = rec._fds[fd]
                rec.nbytes[k] = rec.nbytes.get(k, 0) + len(b)
            return b

        def r_loads(s, *a, **k):
            b = s.encode() if isinstance(s, str) else bytes(s) if isinstance(
                s, (bytes, bytearray)) else None
            for rp, c in rec.watch.items():
                if b is not None and b == c:
                    rec.events.append(("decode", rp, "", rec._caller()))
            return real_loads(s, *a, **k)

        def r_load(fp, *a, **k):
            rp = rec._rp(getattr(fp, "name", None))
            if rp in rec.watch:
                rec.events.append(("decode", rp, "", rec._caller()))
            return real_load(fp, *a, **k)
        (builtins.open, _io.open, json.loads, json.load, os.open,
         os.read) = r_open, r_open, r_loads, r_load, r_osopen, r_osread
        return self

    def __exit__(self, *a):
        import builtins
        import io as _io
        (builtins.open, _io.open, json.loads, json.load, os.open, os.read) = self.saved


def _main_run(argv, watch, p05=None):
    """window_optimizer.main() in process, the ordinary entry order, with the fleet stubbed
    (execution set: one local node), the P0.5 gate replaced by the real path resolver
    (miner.dataset_authority.resolve_dataset_path: alias -> pointer, row count) or `p05`, and
    hop 2 (run_bayesian_optimization) stopped. Returns (exit code or 'REACHED', stderr, rec)."""
    import contextlib
    import io
    import execution_set
    import window_optimizer as wo
    from miner import dataset_authority as dsa
    rec = _Recorder(watch)
    xs = types.SimpleNamespace(remote_execution=False, describe=lambda: "s95f-stub-set")

    def gate(path, **k):
        rec.events.append(("p05", os.path.realpath(path), "", ""))
        return p05(path) if p05 else dsa.resolve_dataset_path(path, allow_unpublished_alias=True)

    def rbo(**k):
        rec.events.append(("rbo", os.path.realpath(k["lottery_file"]), "", ""))
        raise _ReachedRBO()
    patches = [(execution_set, "resolve_execution_set", lambda **k: xs),
               (execution_set, "freeze_execution_set", lambda x: x),
               (dsa, "run_start_dataset_gate", gate), (wo, "run_bayesian_optimization", rbo)]
    saved = [(o, n, getattr(o, n)) for o, n, _ in patches]
    for o, n, v in patches:
        setattr(o, n, v)
    old_argv, err = sys.argv, io.StringIO()
    sys.argv = ["window_optimizer.py"] + argv
    code = None
    try:
        with rec, contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            wo.main()
    except SystemExit as e:
        code = e.code
    except _ReachedRBO:
        code = "REACHED"
    except Exception as e:                                              # noqa: BLE001
        code = f"EXC {type(e).__name__}: {e}"
    finally:
        sys.argv = old_argv
        for o, n, v in saved:
            setattr(o, n, v)
    return code, err.getvalue(), rec


def _screen_argv(path, cfgp):
    return ["--strategy", "bayesian", "--use-range-miner", "--derived-anchor-domain",
            "--anchor-holdout-guard", "--step1-objective", "screen_hits",
            "--screen-config", cfgp, "--lottery-file", path]


def gate_entry_admit():
    """[s95f] Beta R1 Q2; [s95g] Beta R3 Q1: through the ordinary CLI entry order, a full
    publication (the explicit version file, the source history, a renamed copy) and a 4403-row
    file are refused on size with ZERO opens and ZERO bytes read (builtins/io open, os.open,
    file-object reads, os.read), no decode, no P0.5, no hop 2; the alias and pointer by name with
    zero opens. A file of the prefix's size but other bytes is opened once by the admission,
    exactly size_bytes bytes are hashed, it is refused and nothing is decoded. Positive control:
    the prefix is admitted (size_bytes bytes hashed), then P0.5 reads it, then hop 2. Each
    refusal message says what was read and nothing more."""
    cfgp = rs().screen_cfg_file()
    adm = "utils/discovery_boundary.py"
    want = sha_size(Ctx.p)
    E = os.path.join(SCRATCH, "entry")
    shutil.rmtree(E, ignore_errors=True)
    os.makedirs(E)
    ptr = _pub(os.path.join(E, "pub"), prefix_rows(N6))         # a synthetic publication
    ver = os.path.join(E, "pub", json.load(open(ptr))["filename"])  # the explicit version file
    alias = os.path.join(E, "pub", "daily3.json")
    shutil.copyfile(Ctx.p, alias)        # the alias holds the prefix bytes; P0.5 would swap
    renamed = os.path.join(E, "tfm_discovery_prefix_0_4402.json")
    shutil.copyfile(ver, renamed)        # a renamed copy of the full publication
    f4403 = write_rows(os.path.join(E, "rows_4403.json"), prefix_rows(END + 1))
    other = prefix_rows(END)
    other[0]["draw"] = 12 if other[0]["draw"] != 12 else 13     # synthetic; same width as 11
    same = write_rows(os.path.join(E, "same_size_other.json"), other)
    precondition(sha_size(same) == want and sha_of(same) != sha_of(Ctx.p), "ENTRY-fixture",
                 "the same-size fixture is not the prefix's size, or is the prefix")

    def msg_ok(err, aid, must, must_not):
        check(all(m_ in err for m_ in must) and not any(m_ in err for m_ in must_not), aid,
              f"message must say {must}, never {must_not}: {err[-500:]}")
    with committed_at(Ctx.syn_committed):
        for aid, path in (("ENTRY-version", ver), ("ENTRY-full", Ctx.f6),
                          ("ENTRY-renamed", renamed), ("ENTRY-4403", f4403)):
            code, err, rec = _main_run(_screen_argv(path, cfgp), [path])
            check(rec.events == [] and rec.bytes_read(path) == 0, "ENTRY-zero-read",
                  f"{aid}: events {rec.events}, bytes read {rec.nbytes}")
            check(code == 2 and "DISCOVERY_BOUNDARY_ADMISSION" in err
                  and f"is {os.path.getsize(path)} bytes, not the prefix's {want} bytes" in err,
                  aid, f"code={code} {err[-400:]}")
            msg_ok(err, "ENTRY-msg-size", ["Refused on size: the file was not opened and no "
                                           "byte of it was read"], ["hashed", "decoded"])
        # the alias and the pointer: refused by name, nothing opened, even when the alias
        # bytes are the prefix itself
        for aid, path, needle in (("ENTRY-alias", alias, "publication alias"),
                                  ("ENTRY-pointer", ptr, "publication pointer")):
            code, err, rec = _main_run(_screen_argv(path, cfgp), [alias, ptr, ver])
            check(code == 2 and needle in err and rec.events == [] and not rec.nbytes, aid,
                  f"code={code} events={rec.events} bytes={rec.nbytes} {err[-300:]}")
            msg_ok(err, "ENTRY-msg-name", ["Refused by name: the file was not opened"],
                   ["hashed", "decoded"])
        # the same size, other bytes: opened once by the admission, size_bytes hashed, refused
        code, err, rec = _main_run(_screen_argv(same, cfgp), [same])
        rp = os.path.realpath(same)
        check(code == 2 and "the same size as the prefix but other bytes" in err
              and rec.events == [("open", rp, "rb", adm)]
              and rec.bytes_read(same) == rec.bytes_read(same, adm) == want, "ENTRY-same-size",
              f"code={code} events={rec.events} bytes={rec.nbytes} {err[-300:]}")
        msg_ok(err, "ENTRY-msg-hash", [f"Refused after hashing: {want} bytes were read in "
                                       f"binary and hashed; nothing was decoded"],
               ["not opened", "no byte"])
        # positive control: the prefix is admitted first, then P0.5 reads it, then hop 2
        code, err, rec = _main_run(_screen_argv(Ctx.p, cfgp), [Ctx.p])
        rp = os.path.realpath(Ctx.p)
        kinds = [e[0] for e in rec.events]
        check(code == "REACHED" and rec.events[0] == ("open", rp, "rb", adm)
              and rec.bytes_read(Ctx.p, adm) == want
              and "p05" in kinds and "decode" in kinds
              and kinds.index("p05") < kinds.index("decode") and kinds[-1] == "rbo"
              and rec.bytes_read(Ctx.p) > want, "ENTRY-prefix-ok",
              f"code={code} events={rec.events} bytes={rec.nbytes} {err[-300:]}")
        # the file P0.5 freezes must be the file admitted
        from miner import dataset_authority as dsa
        swap = lambda p: dsa.resolve_dataset_path(Ctx.f6)                # noqa: E731
        code, err, rec = _main_run(_screen_argv(Ctx.p, cfgp), [Ctx.p], p05=swap)
        check(code == 2 and "P0.5 froze" in err and "rbo" not in [e[0] for e in rec.events],
              "ENTRY-p05-same", f"code={code} {err[-300:]}")
        # a file that grows after the size check: at most size_bytes + 1 bytes are read
        grew = os.path.join(E, "grew.json")
        open(grew, "wb").write(open(Ctx.p, "rb").read() + b" " * 4096)
        m, real_stat = db(), os.stat
        rg = os.path.realpath(grew)

        def stat_once(pth, *a, **k):
            r = real_stat(pth, *a, **k)
            if os.path.realpath(pth) == rg:
                lst = list(r)
                lst[6] = want                        # st_size as it was at the stat
                return os.stat_result(lst)
            return r
        os.stat = stat_once
        try:
            with _Recorder([grew]) as rec:
                msg = refused(lambda: m.admit_prefix_file(grew), "size changed after the size check")
        finally:
            os.stat = real_stat
        check(msg is not None and not msg.startswith("WRONG")
              and rec.bytes_read(grew) == want + 1 and "nothing was decoded" in msg,
              "ENTRY-grew-bounded", f"bytes={rec.nbytes} {msg}")


def _plain_argv(path):
    return ["--strategy", "bayesian", "--use-range-miner", "--lottery-file", path]


def _nonscreen_cli():
    """[s95f] G-NONSCREEN, CLI: a plain run never calls the entry admission (sabotaged) and
    hands P0.5 and hop 2 the path exactly as before."""
    m = db()
    calls = []
    old = m.admit_prefix_file

    def boom(*a, **k):
        calls.append(1)
        raise _Sentinel("admission called")
    m.admit_prefix_file = boom
    try:
        with committed_at(os.path.join(SCRATCH, "no_such_boundary.json")):
            code, err, rec = _main_run(_plain_argv(Ctx.f6), [Ctx.f6])
    finally:
        m.admit_prefix_file = old
    rp = os.path.realpath(Ctx.f6)
    check(code == "REACHED" and not calls and rec.events[0] == ("p05", rp, "", "")
          and rec.events[-1] == ("rbo", rp, "", ""), "NS-cli-not-called",
          f"code={code} calls={len(calls)} events={rec.events[:3]} {err[-300:]}")


def _study_rows(st):
    return [(t.number, t.state.name, sorted(t.params.items()), t.values,
             sorted(t.user_attrs), sorted(t.intermediate_values.items()))
            for t in st.get_trials(deepcopy=False)]


def _screen_search(tag, trials, calls, probes, **kw):
    """The real study body (BayesianOptimization.search -> OptunaBayesianSearch), synthetic
    draws, the screen suite's stub sieve. The objective does what Step1ChunkState.before_trial
    does first (screen_study_check), then the stub sieve. tag None = a survivor-count run."""
    import contextlib
    import io
    from window_optimizer import ScreenScorer
    from utils.step1_screen import screen_study_check
    R = rs()
    bo = R._bo_default()
    plan = R.ts().plan_for(Ctx.rs_fx, "screen_hits")
    _, dom = R.ts().domain_with_hook(Ctx.rs_fx, plan)
    bo._window_anchor_domain = dom
    if tag is not None:
        bo._step1_screen_study_tag = tag
    f0 = R.ts()._stub_objective(calls, plan)

    def f(config, optuna_trial=None):
        probes.append(optuna_trial.number)
        screen_study_check(optuna_trial.study, tag, optuna_trial.number)
        return f0(config, optuna_trial)
    with contextlib.redirect_stdout(io.StringIO()):
        return bo.search(f, R._bounds(), trials, ScreenScorer(plan),
                         trse_context_file=os.path.join(SCRATCH, "none.json"), **kw)


def _studies(wd):
    return sorted(n[:-3] for n in os.listdir(os.path.join(wd, "optuna_studies")))


def gate_resume_screen():
    """[s95f] Beta R1 Q4: the screen study check runs before Optuna asks an existing study for
    a trial. Named mismatch: refused, the study's rows unchanged, no sieve. Automatic selection:
    the mismatched study is skipped. Matching named resume: one trial per launch, 30 launches."""
    from utils.step1_screen import Step1ScreenError
    R = rs()
    A = "screen_hits:aaa|dataset_sha256=" + "1" * 64 + "|boundary_sha256=" + "2" * 64
    B = A.replace("2" * 64, "3" * 64)             # same run, another boundary file
    calls, probes = [], []
    with R._iso("s95f_resume") as wd:
        time.sleep(1.1)
        _screen_search(A, 1, calls, probes)                         # launch 1: fresh, tagged A
        (sA,) = _studies(wd)
        time.sleep(1.1)
        _screen_search(None, 1, [], [])                             # an untagged count study
        sU = [n for n in _studies(wd) if n != sA][0]
        before = {n: _study_rows(R._iso_load(wd, n)) for n in (sA, sU)}
        for aid, name, tag in (("RESUME-named-other", sA, B), ("RESUME-named-count", sU, A)):
            c, p = [], []
            time.sleep(1.1)          # [s95g] a fallback fresh study gets its own name (Q4f)
            try:
                _screen_search(tag, 5, c, p, resume_study=True, study_name=name)
                msg = None
            except Step1ScreenError as e:
                msg = str(e)
            except Exception as e:   # noqa: BLE001  [s95g] any other way out: the named failure
                msg = f"WRONG EXCEPTION {type(e).__name__}: {e}"
            after = _study_rows(R._iso_load(wd, name))
            check(msg is not None and "refused before any trial" in msg
                  and "Nothing was appended" in msg, aid, f"refusal: {msg}")
            check(after == before[name] and not c and not p, aid,
                  f"rows changed or trial asked: sieve={len(c)} trials asked={p} "
                  f"before={before[name]} after={after}")
        # automatic selection skips both mismatched studies and starts fresh
        time.sleep(1.1)
        c, p = [], []
        try:                         # [s95g] Q4b: resuming a mismatched study is refused by the
            _screen_search(B, 3, c, p, resume_study=True, study_name="")   # per-trial check
            auto_err = None
        except Exception as e:                                          # noqa: BLE001
            auto_err = f"{type(e).__name__}: {e}"
        check(auto_err is None, "RESUME-auto-skip",
              f"automatic selection did not start a fresh study: {auto_err}")
        new = [n for n in _studies(wd) if n not in (sA, sU)]
        for n in (sA, sU):
            check(_study_rows(R._iso_load(wd, n)) == before[n], "RESUME-auto-skip",
                  f"automatic selection changed {n}")
        check(len(new) == 1 and len(c) == 3 and R._iso_load(wd, new[0]).user_attrs.get(
            "step1_objective") == B, "RESUME-auto-skip", f"new={new} sieve={len(c)}")
        # matching named resume: launches 2..30 each add exactly one COMPLETE trial
        # [s120a option i] --trials means the trials this run ADDS: 1 per launch here.
        for k in range(1, 30):
            c, p = [], []
            try:                     # [s95g] Q4c: a refused matching resume is this failure
                _screen_search(A, 1, c, p, resume_study=True, study_name=sA)
            except Exception as e:                                      # noqa: BLE001
                check(False, "RESUME-match-30", f"launch {k + 1} refused or failed: "
                      f"{type(e).__name__}: {e}")
            st = R._iso_load(wd, sA)
            states = [t.state.name for t in st.trials]
            check(states == ["COMPLETE"] * (k + 1) and len(c) == 1 and p == [k]
                  and st.user_attrs.get("step1_objective") == A, "RESUME-match-30",
                  f"launch {k + 1}: states={states} sieve={len(c)} asked={p}")


def gate_tool_growth():
    """[s95f] Beta R1 Q5 correction: an append-only refresh of the canonical history gives the
    identical prefix (the tool is NOT refused; source_matches_settings is false) and the run
    admits it. A change inside [0, end) changes the prefix and is refused, nothing written."""
    T = _outside_tmp("growth")
    src = prefix_rows(N6)
    psha = sha_of(Ctx.p)
    st = _tool_settings(os.path.join(T, "settings.json"), src, psha)
    o1 = os.path.join(T, "a.json")
    rc, so, se = _run_tool(o1, _pub(os.path.join(T, "pub1"), src), st)
    check(rc == 0, "GROWTH-base", se[-400:])
    import datetime as dt
    last = dt.date.fromisoformat(src[-1]["date"])
    grown = src + [{"date": (last + dt.timedelta(days=1 + i // 2)).isoformat(),
                    "session": "evening" if i % 2 == 0 else "midday", "draw": (i * 7) % 1000}
                   for i in range(50)]
    o2 = os.path.join(T, "b.json")
    rc, so, se = _run_tool(o2, _pub(os.path.join(T, "pub2"), grown), st)
    rep = json.loads(so) if rc == 0 else {}
    check(rc == 0 and open(o1, "rb").read() == open(o2, "rb").read()
          and rep.get("source_matches_settings") is False and rep.get("source_rows") == N6 + 50
          and rep.get("prefix_sha256") == psha, "GROWTH-same-prefix",
          f"rc={rc} report={rep} {se[-300:]}")
    with committed_at(st):
        check(db().admit_prefix_file(o2)["admitted_sha256"] == psha, "GROWTH-admitted")
    bad = [dict(r) for r in grown]
    bad[10]["draw"] = (bad[10]["draw"] + 1) % 1000
    o3 = os.path.join(T, "c.json")
    rc, so, se = _run_tool(o3, _pub(os.path.join(T, "pub3"), bad), st)
    check(rc != 0 and not os.path.exists(o3) and "nothing written" in (so + se),
          "GROWTH-changed-refused", f"rc={rc} {(so + se)[-300:]}")


def _admit_tool():
    return importlib.import_module("scripts.check_discovery_admission")


def _admit_main(argv):
    """The operator check's main() in process, bounds as the optimize_window stub uses."""
    import contextlib
    import io
    import window_optimizer as wo
    R = rs()
    saved = wo.SearchBounds.__dict__["from_config"]
    wo.SearchBounds.from_config = classmethod(lambda cls, *a, **k: R._bounds())
    o = io.StringIO()
    try:
        with contextlib.redirect_stdout(o):
            rc = _admit_tool().main(argv)
    finally:
        wo.SearchBounds.from_config = saved
    return rc, json.loads(o.getvalue().strip().splitlines()[-1])


def gate_admit_check():
    """[s95f] item 4: scripts/check_discovery_admission.py runs the run's own admission and
    boundary check (same record and study tag as optimize_window on the same inputs), exits 0
    when admitted and 1 on a refusal (admission or boundary), with no GPU, study or sieve."""
    R = rs()
    cfgp = R.screen_cfg_file()
    none = os.path.join(SCRATCH, "none_ctx.json")
    wif, _ = R._ow()
    m = db()
    got, made, base_cls, real = [], [], wif.Step1ChunkState, m.enforce_screen_run

    class Rec(base_cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    def rec_enforce(*a, **k):
        r = real(*a, **k)
        got.append(dict(r))
        return r
    wif.Step1ChunkState, m.enforce_screen_run = Rec, rec_enforce
    try:
        with committed_at(Ctx.rs_settings):
            cap, exc = R._ow_capture(_ow_kw("bayes", trse_context_file=none))
    finally:
        wif.Step1ChunkState, m.enforce_screen_run = base_cls, real
    check(cap["optimize"] is not None and len(got) == 1 and len(made) == 1, "ADMIT-run",
          f"{type(exc).__name__}: {exc}")
    args = ["--lottery-file", Ctx.rs_fx, "--step1-objective", "screen_hits",
            "--screen-config", cfgp, "--trse-context", none]
    with committed_at(Ctx.rs_settings):
        rc, rec = _admit_main(args)
    check(rc == 0 and rec.get("result") == "ADMITTED" and rec.get("boundary") == got[0]
          and rec.get("screen_study_tag") == made[0].screen_tag
          and rec.get("anchor_domain") == cap["optimize"]["domain"]
          and rec["admission"]["admitted_sha256"] == sha_of(Ctx.rs_fx), "ADMIT-same-as-run",
          f"rc={rc} check={json.dumps(rec, sort_keys=True)[:600]} run={got} "
          f"tag={made[0].screen_tag}")
    tight = write_settings(os.path.join(SCRATCH, "boundary_rs_1000_admit.json"), 1000,
                           sha_of(Ctx.rs_fx), 2000)
    ctx = _trse(os.path.join(SCRATCH, "ctx_admit.json"), 2001)
    for aid, settings, a, needle in (
            ("ADMIT-refused-entry", Ctx.syn_committed,
             ["--lottery-file", Ctx.f6] + args[2:], "Refused on size: the file was not opened"),
            ("ADMIT-refused-boundary", tight, args, "more than end_exclusive 1000"),
            ("ADMIT-refused-trse", Ctx.rs_settings, args[:-1] + [ctx], "Step 0 context")):
        with committed_at(settings), _Recorder([Ctx.f6]) as rr:
            rc, rec = _admit_main(a)
        check(rc == 1 and rec.get("result") == "REFUSED" and needle in rec.get("message", ""),
              aid, f"rc={rc} {rec}")
        if aid == "ADMIT-refused-entry":     # [s95g] Beta R3 Q5: the same helper, same result
            check(rr.events == [] and not rr.nbytes, "ADMIT-zero-read",
                  f"events {rr.events} bytes {rr.nbytes}")
    if os.environ.get("S95A_MUT"):
        return                       # the CLI child reads files, not the mutant
    p = subprocess.run([sys.executable, "-u", os.path.join(ROOT, "scripts",
                                                           "check_discovery_admission.py")]
                       + ["--lottery-file", Ctx.f6] + args[2:], capture_output=True, text=True,
                       timeout=300, cwd=SCRATCH, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    last = (p.stdout.strip().splitlines() or [""])[-1]
    check(p.returncode == 1 and '"REFUSED"' in last and "not the prefix" in last,
          "ADMIT-cli", f"rc={p.returncode} {last[:300]} {p.stderr[-300:]}")


# [s99f] item 7 Lane 1 U4 (walk-forward gate): the Step 1 split's slice-reservation check in
# run_bayesian_optimization, registered here as earlier patches are. It runs on every Step 1
# run (no screen guard): it reads no draw and only refuses. Exactly these code lines may sit
# between its markers; everything else in the block must be a comment.
_ITEM7_U4_CODE = [
    "from utils.gate_reservation import check_range as _gr_check_range",
    "_gr_check_range(int(split_point), int(len(full_history)), purpose=\"step1_split\",",
    "dataset_path=lottery_file)",
]


def _strip_item7_u4(src):
    lines = src.split("\n")
    starts = [i for i, x in enumerate(lines) if x.strip().startswith("# [ITEM 7 U4] slice reservation")]
    ends = [i for i, x in enumerate(lines) if x.strip() == "# [ITEM 7 U4 end]"]
    check(len(starts) == 1 and len(ends) == 1 and starts[0] < ends[0], "NS-text",
          f"item 7 U4 block markers: starts {starts} ends {ends}")
    block = lines[starts[0]:ends[0] + 1]
    code = [x.strip() for x in block if x.strip() and not x.strip().startswith("#")]
    check(code == _ITEM7_U4_CODE, "NS-text", f"item 7 U4 block holds other code: {code}")
    del lines[starts[0]:ends[0] + 1]
    return "\n".join(lines)


# [s616a] B161 (sealed write-back): describe_published_generation also names the run that
# published each generation. Registered by text, as item 7 U4 is, because it lands in the same
# commit as this registration and so has no sha to name here. Exactly this line, between exactly
# these two neighbours, once: (line before, B161's line, line after).
_B161_LINES = (
    '            **settings, "row_trial_number": g["row_trial_number"],\n',
    '            "run_id": sc["run_id"],     # [B161] the run that published this generation\n',
    '            "generation_id": sc["generation_id"], "generation_created_at": sc["created_at"],\n',
)


def _strip_b161(src):
    before, line, after = _B161_LINES
    n = src.count("\n" + before + line + after)
    check(n == 1, "NS-text", f"window_optimizer_bayesian.py: B161's registered line is there {n} "
          f"times between its two neighbours, not once")
    return src.replace("\n" + before + line + after, "\n" + before + after)


# [l161a] M1 items 43 and 35: a Step 1 child that WATCHER started checks the dataset record it was handed.
# Registered by text, as B161 is: it lands in the same commit as this registration. Each pair is (the lines
# before the package, the package's lines), with two unchanged lines around them, exactly once in the file.
_ITEM43_HUNKS = [
    (
     'from datetime import datetime\n'
     'import inspect\n'
     'import sys\n'
     'import argparse\n',
     'from datetime import datetime\n'
     'import inspect\n'
     'import re\n'
     'import sys\n'
     'import argparse\n',
    ),
    (
     '\n'
     '\n'
     'def main():\n'
     '    parser = argparse.ArgumentParser(\n',
     '\n'
     '\n'
     'def _locked_step1_dataset(parser, dataset_path):\n'
     '    """Verify the named version against the record handed down by WATCHER."""\n'
     '    from miner import dataset_authority as authority\n'
     '\n'
     '    def refuse(reason):\n'
     '        parser.error(f"DATASET_AUTHORITY_P0_5: STEP1_MANIFEST_{reason}")\n'
     '\n'
     '    record = os.environ.get("TFM_STEP1_PARENT_FROZEN_DATASET")\n'
     '    if not record:\n'
     '        refuse("PIN_INVALID missing_lock")\n'
     '    manifest_digest = os.environ.get("TFM_STEP1_PARENT_MANIFEST_SHA256", "")\n'
     '    if not re.fullmatch(r"[0-9a-f]{64}", manifest_digest):\n'
     '        refuse("PIN_INVALID digest")\n'
     '    try:\n'
     '        locked = authority.FrozenDataset(**json.loads(record))\n'
     '    except (TypeError, ValueError, RecursionError):\n'
     '        refuse("PIN_INVALID malformed_lock")\n'
     '    if locked.manifest_sha256 != manifest_digest:\n'
     '        refuse("MISMATCH manifest_digest")\n'
     '\n'
     '    path = Path(os.path.abspath(dataset_path))\n'
     '    if authority.VERSION_FILENAME_RE.fullmatch(path.name) is None:\n'
     '        refuse("PIN_INVALID dataset_name")\n'
     '    dataset_folder = Path(__file__).resolve().parent\n'
     '    try:\n'
     '        if path.parent.resolve() != dataset_folder or path.resolve().parent != dataset_folder:\n'
     '            refuse("PIN_INVALID dataset_folder")\n'
     '    except (OSError, RuntimeError):\n'
     '        refuse("PIN_INVALID dataset_folder")\n'
     '    if str(path) != locked.path:\n'
     '        refuse("PIN_INVALID dataset_path")\n'
     '    if (locked.filename != path.name or locked.version_id != path.stem\n'
     '            or locked.dataset_logical_name != "daily3"\n'
     '            or locked.manifest_path != str(path.parent / authority.POINTER_MANIFEST_NAME)):\n'
     '        refuse("MISMATCH dataset_labels")\n'
     '    try:\n'
     '        with authority._open_named_version(str(path), locked.manifest_path) as dataset:\n'
     '            raw = dataset.read()\n'
     '    except FileNotFoundError:\n'
     '        refuse("VERSION_MISSING")\n'
     '    except (OSError, authority.DatasetIdentityError):\n'
     '        refuse("VERSION_DAMAGED")\n'
     '    try:\n'
     '        draws = json.loads(raw)\n'
     '    except (ValueError, RecursionError):\n'
     '        refuse("VERSION_DAMAGED")\n'
     '    if hashlib.sha256(raw).hexdigest() != locked.sha256:\n'
     '        refuse("MISMATCH dataset_digest")\n'
     '    if not isinstance(draws, list):\n'
     '        refuse("VERSION_DAMAGED")\n'
     '    if (type(locked.size_bytes) is not int or locked.size_bytes != len(raw)\n'
     '            or type(locked.record_count) is not int or locked.record_count != len(draws)):\n'
     '        refuse("MISMATCH dataset_size_or_count")\n'
     '    return locked\n'
     '\n'
     '\n'
     'def _verify_locked_step1_fleet(locked, *, run_label, execution_set, miner_backed, require_fleet):\n'
     '    """Run the P0.5 fleet and provenance checks for an already verified version."""\n'
     '    from miner import dataset_authority as authority\n'
     '\n'
     '    frozen = authority.freeze_run_dataset(locked, run_label=run_label)\n'
     '    nodes = authority.load_provisioning_nodes()\n'
     '    if nodes or not execution_set.remote_execution:\n'
     '        records = authority.fleet_preflight(frozen, execution_set.dataset_verification_targets())\n'
     '        status = authority.FLEET_STATUS_PASS\n'
     '    else:\n'
     '        records = []\n'
     '        manifest_path = authority.default_provisioning_manifest_path()\n'
     '        status = authority.resolve_absent_fleet_status(\n'
     '            nodes,\n'
     '            manifest_path=manifest_path,\n'
     '            miner_backed=miner_backed,\n'
     '            remote_execution=execution_set.remote_execution,\n'
     '            require_fleet=require_fleet,\n'
     '            context=run_label,\n'
     '        )\n'
     '        authority.logger.warning(\n'
     '            "[P0.5] provisioning manifest %s at %s — per-node dataset "\n'
     '            "verification did NOT run for %s. Recorded as %s.",\n'
     '            "missing" if nodes is None else "declares no nodes",\n'
     '            manifest_path, frozen.dataset_logical_name, status,\n'
     '        )\n'
     '    authority.write_run_provenance(run_label, frozen, records, fleet_status=status)\n'
     '    return frozen\n'
     '\n'
     '\n'
     'def main():\n'
     '    parser = argparse.ArgumentParser(\n',
    ),
    (
     "    parser.add_argument('--lottery-file', type=str, required=True,\n"
     "                       help='Path to lottery data JSON file')\n"
     '\n'
     '    # Bayesian mode parameters\n',
     "    parser.add_argument('--lottery-file', type=str, required=True,\n"
     "                       help='Path to lottery data JSON file')\n"
     "    parser.add_argument('--require-parent-manifest', action='store_true',\n"
     "                        help='Internal, set by WATCHER.')\n"
     '\n'
     '    # Bayesian mode parameters\n',
    ),
    (
     '\n'
     '    args = parser.parse_args()\n'
     '\n'
     '    # ========================================================================\n',
     '\n'
     '    args = parser.parse_args()\n'
     '    require_parent_manifest = getattr(args, "require_parent_manifest", False)\n'
     '    if require_parent_manifest and any(\n'
     '            "--require-parent-manifest".startswith(option)\n'
     '            for option in sys.argv[1:]\n'
     '            if option.startswith("--") and option not in ("--", "--require-parent-manifest")):\n'
     '        parser.error("--require-parent-manifest must be spelled in full")\n'
     '    locked_dataset = (_locked_step1_dataset(parser, args.lottery_file)\n'
     '                      if require_parent_manifest else None)\n'
     '\n'
     '    # ========================================================================\n',
    ),
    (
     '    _p05_label = (f"window_opt_{args.prng_type}_"\n'
     '                  f"{args.strategy or \'config\'}_{os.getpid()}")\n'
     '    try:\n'
     '        _p05_frozen = _dsauth.run_start_dataset_gate(\n'
     '            args.lottery_file,\n'
     '            run_label=_p05_label,\n'
     "            miner_backed=bool(getattr(args, 'use_range_miner', False)),\n"
     '            remote_execution=_xset.remote_execution,\n'
     '            execution_set=_xset,\n'
     '            # [PWC-STAGE3] PWC fails closed on a missing provisioning manifest, as the\n'
     "            # miner does; for every other route this is the function's own default\n"
     "            require_fleet=bool(getattr(args, 'use_persistent_workers', False)),\n"
     '        )\n'
     '    except (_dsauth.DatasetAuthorityError, _DatasetProvErr) as _p05_err:\n'
     '        parser.error(f"DATASET_AUTHORITY_P0_5: {_p05_err}")\n'
     '\n'
     '    if _p05_frozen.path != os.path.abspath(args.lottery_file):\n',
     '    _p05_label = (f"window_opt_{args.prng_type}_"\n'
     '                  f"{args.strategy or \'config\'}_{os.getpid()}")\n'
     "    # A marked child already has WATCHER's verified identity. The ordinary\n"
     '    # resolver also examines the live pointer for explicit paths, so use the\n'
     '    # same P0.5 fleet checks directly on the locked record.\n'
     "    miner_backed = bool(getattr(args, 'use_range_miner', False))\n"
     "    require_fleet = bool(getattr(args, 'use_persistent_workers', False))\n"
     '    try:\n'
     '        if locked_dataset is not None:\n'
     '            _p05_frozen = _verify_locked_step1_fleet(\n'
     '                locked_dataset,\n'
     '                run_label=_p05_label,\n'
     '                execution_set=_xset,\n'
     '                miner_backed=miner_backed,\n'
     '                require_fleet=require_fleet,\n'
     '            )\n'
     '        else:\n'
     '            _p05_frozen = _dsauth.run_start_dataset_gate(\n'
     '                args.lottery_file,\n'
     '                run_label=_p05_label,\n'
     "                miner_backed=bool(getattr(args, 'use_range_miner', False)),\n"
     '                remote_execution=_xset.remote_execution,\n'
     '                execution_set=_xset,\n'
     '                # [PWC-STAGE3] PWC also fails closed without a provisioning manifest.\n'
     "                require_fleet=bool(getattr(args, 'use_persistent_workers', False)),\n"
     '            )\n'
     '    except (_dsauth.DatasetAuthorityError, _DatasetProvErr) as _p05_err:\n'
     '        if require_parent_manifest and isinstance(_p05_err, _dsauth.DatasetAuthorityError):\n'
     '            parser.error(f"DATASET_AUTHORITY_P0_5: STEP1_MANIFEST_UNVERIFIED gate_error: {_p05_err}")\n'
     '        parser.error(f"DATASET_AUTHORITY_P0_5: {_p05_err}")\n'
     '    except (OSError, ValueError) as _p05_err:\n'
     '        if not require_parent_manifest:\n'
     '            raise\n'
     '        parser.error(f"DATASET_AUTHORITY_P0_5: STEP1_MANIFEST_UNVERIFIED gate_error: {_p05_err}")\n'
     '\n'
     '    if _p05_frozen.path != os.path.abspath(args.lottery_file):\n',
    ),
]


def _strip_item43(src):
    for before, after in reversed(_ITEM43_HUNKS):
        n = src.count(after)
        check(n == 1, "NS-text", f"window_optimizer.py: a registered item 43 hunk is there {n} times, not once: "
              f"{after[:120]!r}")
        src = src.replace(after, before)
    return src


def _nonscreen_live(rel):
    """[s616a] The text the gate compares: the file on disk, or the mutated source when the
    mutant being run is credited to NS-text on this file. Every other mutant leaves the text
    check on the disk file, so it still reaches the assertion it is credited to (Q2e)."""
    mut = MUTANTS.get(os.environ.get("S95A_MUT"))
    if mut and mut[0] == rel and mut[2] == "NS-text":
        return sys.modules[rel[:-3]].__mutated_source__
    return open(os.path.join(ROOT, rel)).read()


# Each tuple is (pin start, removed count, landed start, added count), using zero-based
# line offsets. Pin offsets exclude s95f, item 7 U4 and B161 (registered by text above), and
# include earlier registrations.
# Landed offsets come from the exact parent-to-commit diff with zero lines of context.
_ROWS_THIS_COMMIT = "step1-rows-this-commit"  # see _register_nonscreen_hunks
_ROWS_LINES_SHA256 = {  # the added lines of the listed ranges, in order
    "window_optimizer.py":
        "9f6cb0432f3424d6650806f5686d6b69a33e1c7e41ca7553caee346ab0d9ec89",
    "window_optimizer_bayesian.py":
        "af8233e11b4b85e62b3de03ff136466302f2d6eebb78e04fb60800fe152869ee",
    "window_optimizer_integration_final.py":
        "e28de5110c33a78aeeab17c43345bc05872ec86dcf43af570b7155023e0786a0",
}
_NONSCREEN_HUNKS = {
    "window_optimizer.py": (
        # Land 8 70dedf8, B106/B107 and Run 3 option (i).
        ("70dedf8e8a41f9e277b88584963e8d67e9d0bcfd", (
            (1226, 0, 1231, 3),
            (1227, 0, 1235, 2),
            (1519, 0, 1537, 26),
            (1753, 1, 1797, 2),
            (1787, 2, 1832, 2),
            (1792, 1, 1837, 8),
        )),
        # B123 e170f9b, published-trial settings.
        ("e170f9b55806d4547ea85280cab6645d36c58689", (
            (133, 0, 133, 8),
            (177, 1, 185, 25),
            (1184, 0, 1221, 23),
            (1198, 1, 1258, 13),
            (1261, 1, 1333, 1),
            (1281, 1, 1353, 2),
            (1286, 1, 1359, 1),
            (1449, 0, 1530, 166),
            (1576, 0, 1823, 6),
            (1591, 1, 1844, 1),
            (1637, 0, 1890, 2),
            (1638, 1, 1893, 2),
            (1640, 1, 1896, 10),
            (1649, 2, 1914, 2),
            (2198, 0, 2463, 10),
        )),
        # B160 59256bd, Step 1 run identity.
        ("59256bdaa4520b7cdd8c84d724705e71462bcd90", (
            (2087, 5, 2100, 7),
        )),
        # B166 d4 (checkpoint-folder lock), the landing of row B166. [s550a] Registered before its commit
        # existed; it landed as aafa0c0.
        ("aafa0c09e7b9eacc56762ff55225ef9f1540bbb7", (
            (1180, 0, 1185, 2),
            (1381, 0, 1396, 2),
            (1416, 0, 1433, 2),
            (1433, 0, 1452, 2),
            (1482, 0, 1503, 2),
            (1490, 1, 1513, 4),
        )),
        # Step 1's rows (corrections B1 and B2), landed with this registration.
        (_ROWS_THIS_COMMIT, (
            (165, 1, 166, 32),
            (264, 1, 296, 2),
            (1012, 0, 1050, 4),
            (1178, 0, 1220, 2),
            (1371, 1, 1415, 1),
        )),
    ),
    "window_optimizer_bayesian.py": (
        # B39 75b4e8c, remove the S149 per-trial alias writes.
        ("75b4e8ceb8c996005b9f49673eb19a75d54b96c4", (
            (231, 69, 231, 12),
        )),
        # Land 8 70dedf8, B106/B107 and Run 3 option (i).
        ("70dedf8e8a41f9e277b88584963e8d67e9d0bcfd", (
            (77, 0, 77, 159),
            (179, 0, 338, 1),
            (184, 1, 344, 12),
            (186, 1, 357, 3),
            (190, 0, 363, 1),
            (191, 0, 365, 1),
            (192, 0, 367, 3),
            (234, 9, 412, 19),
            (423, 1, 611, 2),
            (447, 1, 636, 2),
            (463, 1, 653, 2),
            (471, 1, 662, 4),
            (488, 0, 682, 17),
            (601, 0, 812, 6),
            (731, 0, 948, 1),
            (769, 1, 1005, 22),
            (775, 2, 1032, 7),
            (785, 0, 1056, 9),
            (839, 0, 1119, 25),
            (852, 0, 1157, 23),
            (891, 1, 1219, 5),
            (893, 1, 1225, 1),
            (899, 0, 1231, 6),
            (903, 0, 1241, 1),
            (1060, 1, 1399, 2),
            (1071, 1, 1411, 2),
        )),
        # B123 e170f9b, published-trial settings.
        ("e170f9b55806d4547ea85280cab6645d36c58689", (
            (327, 0, 327, 1253),
            (355, 0, 1608, 1),
            (373, 0, 1627, 1),
            (395, 0, 1650, 1),
            (442, 0, 1698, 1),
            (1084, 0, 2368, 7),
            (1264, 0, 2555, 4),
            (1275, 0, 2570, 1),
            (1298, 0, 2594, 1),
        )),
        # B160 59256bd, Step 1 run identity.
        ("59256bdaa4520b7cdd8c84d724705e71462bcd90", (
            (173, 0, 173, 4),
            (2190, 0, 2194, 5),
            (2206, 0, 2215, 1),
            (2217, 0, 2227, 8),
            (2292, 0, 2337, 3),
            (2324, 0, 2372, 4),
            (2419, 0, 2471, 10),
        )),
        # B166 d4 (checkpoint-folder lock), the landing of row B166. [s550a] Registered before its commit
        # existed; it landed as aafa0c0.
        # [s557a, s552b GAP-3; owner 2026-12-22 3:24 PM item 1] one hunk added, (1254, 0, 1284, 4):
        # the guard before the settings-pair loop in write_published_trials_record; the landed
        # starts after it move by 4. Recomputed against the pin and checked by replay.
        # [s633a] B166 landed as aafa0c0: its lines are read from that commit, not from the working
        # tree, where B161's line shifts every line after it by one. The offsets are unchanged.
        ("aafa0c09e7b9eacc56762ff55225ef9f1540bbb7", (
            (477, 1, 477, 9),
            (481, 0, 489, 5),
            (484, 3, 497, 20),
            (1254, 0, 1284, 4),
            (1615, 0, 1649, 5),
            (1696, 0, 1735, 1),
            (1715, 0, 1755, 2),
            (2222, 0, 2264, 6),
            (2347, 0, 2422, 2),
            (2358, 0, 2435, 6),
            (2366, 0, 2449, 1),
            (2530, 0, 2614, 1),
        )),
        # Step 1's rows (corrections B1 and B2), landed with this registration.
        (_ROWS_THIS_COMMIT, (
            (635, 2, 635, 2),
            (652, 2, 652, 2),
            (715, 0, 715, 24),
            (2052, 3, 2077, 1),
            (2061, 4, 2084, 2),
            (2105, 1, 2126, 1),
            (2225, 1, 2246, 0),
            (2244, 1, 2264, 8),
            (2250, 0, 2277, 6),
            (2251, 1, 2284, 1),
            (2259, 1, 2292, 3),
            (2262, 0, 2297, 2),
            (2270, 0, 2307, 1),
            (2297, 0, 2335, 2),
            (2315, 0, 2373, 3),
            (2332, 0, 2393, 3),
            (2348, 1, 2412, 1),
            (2350, 1, 2414, 3),
            (2352, 0, 2418, 2),
            (2808, 2, 2885, 1),
            (2878, 1, 2954, 2),
        )),
    ),
    "window_optimizer_integration_final.py": (
        # Land 8 70dedf8, B106/B107 and Run 3 option (i).
        ("70dedf8e8a41f9e277b88584963e8d67e9d0bcfd", (
            (694, 1, 694, 2),
            (699, 0, 700, 10),
            (761, 0, 772, 3),
            (766, 1, 780, 7),
            (879, 0, 899, 12),
            (1264, 2, 1296, 10),
            (1363, 1, 1403, 6),
            (1662, 8, 1707, 12),
            (1671, 4, 1720, 14),
            (2660, 0, 2719, 7),
            (2803, 2, 2869, 3),
            (3290, 1, 3357, 3),
            (3310, 3, 3379, 5),
            (3315, 1, 3386, 2),
            (3323, 1, 3395, 1),
            (3797, 0, 3882, 18),
        )),
        # B123 e170f9b, published-trial settings.
        ("e170f9b55806d4547ea85280cab6645d36c58689", (
            (2005, 1, 2005, 4),
            (2015, 0, 2018, 23),
            (2028, 0, 2054, 8),
            (2057, 0, 2091, 8),
            (2768, 0, 2810, 63),
            (2890, 0, 2995, 2),
            (3688, 0, 3795, 3),
            (3751, 0, 3861, 14),
            (3766, 0, 3890, 5),
            (4135, 0, 4277, 2),
        )),
        # B160 59256bd, Step 1 run identity.
        ("59256bdaa4520b7cdd8c84d724705e71462bcd90", (
            (46, 0, 46, 1),
            (49, 0, 50, 33),
            (384, 0, 418, 2),
            (429, 0, 465, 1),
            (579, 1, 616, 1),
            (582, 0, 619, 1),
            (992, 0, 1030, 31),
            (995, 1, 1064, 3),
            (1054, 3, 1125, 6),
            (1102, 2, 1176, 1),
            (1118, 1, 1191, 12),
            (1122, 3, 1206, 2),
            (2916, 3, 2999, 2),
            (3047, 0, 3129, 9),
            (3120, 0, 3211, 1),
            (3326, 0, 3418, 7),
            (3572, 1, 3671, 1),
            (3617, 1, 3716, 1),
            (3686, 2, 3785, 2),
            (3691, 41, 3790, 2),
            (3733, 1, 3793, 1),
            (3792, 0, 3852, 4),
            (3793, 1, 3857, 9),
            (4018, 1, 4103, 1),
            (4033, 0, 4118, 7),
            (4038, 0, 4130, 1),
            (4052, 0, 4145, 2),
            (4256, 1, 4351, 1),
            (4412, 0, 4507, 5),
        )),
        # B37 / U-34(b), f7546c4, allocation mode.
        ("f7546c42a5dfa48bb92838ac5edd5a4651b91302", (
            (520, 0, 520, 1),
            (808, 1, 809, 1),
            (883, 0, 884, 2),
            (1399, 0, 1402, 196),
            (2303, 0, 2502, 4),
            (2421, 0, 2624, 2),
            (2422, 0, 2627, 8),
            (2439, 0, 2652, 4),
            (3213, 0, 3430, 3),
            (4118, 0, 4351, 5),
            (4140, 0, 4378, 4),
        )),
        # B166 d4 (checkpoint-folder lock), the landing of row B166. [s550a] Registered before its commit
        # existed; it landed as aafa0c0.
        ("aafa0c09e7b9eacc56762ff55225ef9f1540bbb7", (
            (807, 0, 807, 11),
            (852, 0, 863, 8),
            (940, 0, 959, 10),
            (983, 0, 1012, 37),
            (1130, 4, 1196, 7),
            (1136, 2, 1205, 1),
            (1165, 0, 1233, 4),
            (2405, 0, 2477, 8),
            (3429, 0, 3509, 12),
            (4087, 0, 4179, 6),
            (4143, 0, 4241, 4),
            (4369, 0, 4484, 4),
            (4450, 0, 4569, 3),
            (4529, 0, 4651, 3),
            (4551, 0, 4676, 4),
            (4575, 0, 4704, 7),
            (4621, 0, 4757, 2),
            (4652, 0, 4790, 2),
            (4662, 0, 4802, 2),
            (4698, 0, 4840, 2),
            (4726, 0, 4870, 5),
        )),
        # Step 1's rows (corrections B1 and B2), landed with this registration.
        (_ROWS_THIS_COMMIT, (
            (2262, 0, 2262, 29),
            (2430, 0, 2459, 2),
            (3295, 0, 3326, 1),
            (3388, 0, 3420, 6),
            (3440, 0, 3478, 2),
            (3526, 1, 3566, 0),
            (3693, 0, 3732, 2),
            (3709, 2, 3750, 2),
            (3725, 1, 3766, 1),
            (3775, 2, 3816, 3),
            (3787, 0, 3829, 8),
            (3788, 1, 3838, 1),
            (3844, 0, 3894, 2),
            (4194, 0, 4246, 1),
            (4218, 0, 4271, 5),
            (4219, 0, 4277, 5),
            (4222, 1, 4285, 1),
        )),
    ),
}


# [step 1's rows, 2026-12-29] Their hunks land in the same commit as this registration, so that commit
# cannot be named here (a commit cannot carry its own sha). _ROWS_THIS_COMMIT stands for it: the listed
# ranges are read from the working tree and must hold exactly the lines whose sha256 stands above. After
# the landing the landed sha can take its place, as it did for B166 d4; the offsets stay as they are.
def _register_nonscreen_hunks(src, rel, commit, hunks):
    """Replay only the listed landed hunks on the comparison base."""
    if commit == _ROWS_THIS_COMMIT:
        with open(os.path.join(ROOT, rel), "rb") as fh:
            landed = fh.read()
        rows = landed.decode().splitlines(keepends=True)
        added = "".join("".join(rows[at:at + n]) for _, _, at, n in hunks)
        check(hashlib.sha256(added.encode()).hexdigest() == _ROWS_LINES_SHA256[rel], "NS-text",
              f"{rel}: the registered lines of Step 1's rows are not the ones that landed")
    else:
        landed = subprocess.check_output(["git", "-C", ROOT, "show", f"{commit}:{rel}"])
    landed_lines = landed.decode().splitlines(keepends=True)
    lines = src.splitlines(keepends=True)
    for start, removed, landed_start, added in reversed(hunks):
        lines[start:start + removed] = landed_lines[landed_start:landed_start + added]
    return "".join(lines)


_S95F_GUARDS = ("getattr(args, 'step1_objective', 'bidirectional_count') != 'bidirectional_count'",
                "_step1_screen_study_tag")


def _strip_s95f(src):
    """[s95f] G-NONSCREEN text: remove every block that ends in '# [s95f end]', from the guard
    line at the marker's indent; return (stripped source, the guard lines)."""
    lines = src.split("\n")
    guards = []
    i = 0
    while True:
        ends = [j for j in range(i, len(lines)) if lines[j].strip() == "# [s95f end]"]
        if not ends:
            break
        j = ends[0]
        ind = len(lines[j]) - len(lines[j].lstrip())
        k = j - 1
        while k >= 0 and not (len(lines[k]) - len(lines[k].lstrip()) == ind
                              and lines[k].lstrip().startswith("if ")):
            check(not lines[k].strip() or len(lines[k]) - len(lines[k].lstrip()) > ind,
                  "NS-text", f"s95f block ending at line {j + 1} has a line outside its guard")
            k -= 1
        guards.append(lines[k].strip())
        del lines[k:j + 1]
        i = k
    return "\n".join(lines), guards


GATES = [
    ("G-COMMITTED", gate_committed), ("G-INSIDE", gate_inside), ("G-EDGE", gate_edge),
    ("G-SELEND", gate_selend), ("G-WINDOW", gate_window), ("G-WS-MAX", gate_ws_max),
    ("G-SESSIONS", gate_sessions), ("G-ANCHOR-MIN", gate_anchor_min),
    ("G-SETTINGS", gate_settings), ("G-PREFIX", gate_prefix),
    ("G-NO-RELAX", gate_no_relax),
    ("G-PLAN-DOMAIN", gate_plan_domain), ("G-TRSE", gate_trse),
    ("G-OW-BAYES", gate_ow_bayes), ("G-OW-RANDOM", gate_ow_random),
    ("G-OW-TRSE", gate_ow_trse), ("G-OW-NP2", gate_ow_np2), ("G-STUDY", gate_study),
    ("G-TOOL", gate_tool), ("G-NONSCREEN", gate_nonscreen),
    ("G-NO-ENV", gate_no_env), ("G-PLAN-ONE-READ", gate_plan_one_read),      # [s95e]
    ("G-STUDY-PRUNED", gate_study_pruned), ("G-TOOL-REPO", gate_tool_repo),
    ("G-ENTRY-ADMIT", gate_entry_admit), ("G-RESUME-SCREEN", gate_resume_screen),   # [s95f]
    ("G-TOOL-GROWTH", gate_tool_growth), ("G-ADMIT-CHECK", gate_admit_check),
]

# ---------------------------------------------------------------- mutants ---------
B, W = "utils/discovery_boundary.py", "window_optimizer_integration_final.py"
TP = "scripts/make_discovery_prefix.py"
AC = "scripts/check_discovery_admission.py"                       # [s95f]
_GUARD = "        if _s1_screen_cfg is not None:\n            # [DISCOVERY BOUNDARY]"
ADM_BLOCK = (lambda t: t[t.index("    if getattr(args, 'step1_objective', 'bidirectional_count') "
                                   "!= 'bidirectional_count':\n        # [s95f DISCOVERY BOUNDARY "
                                   "ENTRY ADMISSION] Beta"):
                         t.index("    # [s95f end]\n", t.index("[s95f DISCOVERY BOUNDARY ENTRY "
                                                              "ADMISSION] Beta"))
                         + len("    # [s95f end]\n")])(
    open(os.path.join(ROOT, "window_optimizer.py")).read())                # [s95f] Q2a
MUTANTS = {
    "M1": (B, "G-SELEND", "SELEND-refused", "    if plan.selection_end_max > end:", "    if False:"),
    "M2": (B, "G-SELEND", "SELEND-refused", "    if plan.selection_end_max > end:",
           "    if plan.selection_end_max > end + 1:"),
    "M3": (B, "G-WINDOW", "WINDOW-named", "            if c_last >= end:", "            if False:"),
    "M4": (B, "G-EDGE", "EDGE-4402-refused", "            if s1 > end:", "            if False:"),
    "M5": (B, "G-EDGE", "EDGE-4402-refused", "            if s1 > end:", "            if s1 > end + 1:"),
    "M6": (B, "G-EDGE", "EDGE-4401-pass", "            if s1 > end:", "            if s1 >= end:"),
    "M7": (B, "G-WS-MAX", "WSMAX-refused", "int(domain.window_size_max) + 1)",
           "int(domain.window_size_max))"),
    "M8": (B, "G-SESSIONS", "SESS-refused", "    for opt in domain.session_options:",
           "    for opt in domain.session_options[:1]:"),
    "M9": (B, "G-ANCHOR-MIN", "AMIN-refused", "            if lo < 0:", "            if False:"),
    "M10": (B, "G-SETTINGS", "SET-sha",
            '    return dh["sha256"].lower() == str(sha256).lower() and dh["record_count"] == record_count',
            "    return True"),
    "M11": (B, "G-SETTINGS", "SET-count", ' and dh["record_count"] == record_count', ""),
    "M12": (B, "G-SETTINGS", "SET-missing", "    committed = load_settings(SETTINGS_PATH)\n",
            "    try:\n        committed = load_settings(SETTINGS_PATH)\n"
            "    except DiscoveryBoundaryError:\n"
            "        committed = {'draw_history': {'sha256': '', 'record_count': -1}}\n"),
    "M13": (B, "G-NO-RELAX", "NORELAX-refused",
            "    if _names(committed, dataset_sha256, record_count):\n        return committed",
            "    if False:\n        return committed"),
    "M14": (B, "G-SETTINGS", "SET-schema", ' or obj.get("schema") != SCHEMA', ""),
    "M15": (B, "G-SETTINGS", "SET-end-gt-count", '    if end > dh["record_count"]:', "    if False:"),
    "M16": (B, "G-SETTINGS", "SET-end-type", "    if not _is_int(end) or end < 1:",
            "    if end is None:"),
    "M17": (B, "G-TRSE", "TRSE-past", "    if not _is_int(n) or n > end:", "    if not _is_int(n):"),
    "M18": (B, "G-TRSE", "TRSE-unreadable",
            "    except Exception as exc:                                    # noqa: BLE001\n"
            "        raise DiscoveryBoundaryError(\n            f\"discovery boundary: Step 0",
            "    except Exception as exc:                                    # noqa: BLE001\n"
            "        return None\n"
            "        raise DiscoveryBoundaryError(\n            f\"discovery boundary: Step 0"),
    "M19": (B, "G-OW-TRSE", "OWT-refused",
            'rec["trse_context_rows"] = check_trse_context(trse_context_file, end)',
            'rec["trse_context_rows"] = None'),
    "M20": (B, "G-PLAN-DOMAIN", "PD-refused",
            "    if str(domain.dataset_sha256).lower() != str(plan.dataset_sha256).lower():",
            "    if False:"),
    "M21": (B, "G-SETTINGS", "SET-unreadable",
            "    except (OSError, ValueError, RecursionError) as exc:", "    except OSError as exc:"),
    # [s95c] fix pass 1
    "M23": (B, "G-SETTINGS", "SET-malformed-deep",
            "    except (OSError, ValueError, RecursionError) as exc:",
            "    except (OSError, ValueError) as exc:"),
    "P1": (B, "G-PREFIX", "PFX-rows", "    if n_rows > end:", "    if False:"),
    "P2": (B, "G-PREFIX", "PFX-edge", "    if n_rows > end:", "    if n_rows > end + 1:"),
    "P3": (B, "G-PREFIX", "PFX-prefix-pass", "    if n_rows > end:", "    if n_rows >= end:"),
    "P4": (B, "G-PREFIX", "PFX-source",
           '    if _names(committed, dataset_sha256, record_count, "source_history"):',
           "    if False:"),
    "P5": (B, "G-SETTINGS", "SET-schema-v1", ' or obj.get("schema") != SCHEMA',
           ' or obj.get("schema") not in (SCHEMA, "tfm.discovery_boundary.v1")'),
    "P6": (B, "G-SETTINGS", "SET-source", "    if src is not None and (",
           "    if False and ("),
    "S3": (B, "G-STUDY", "STUDY-tag", '    obj["_sha256"] = hashlib.sha256(raw).hexdigest()',
           '    obj["_sha256"] = ""'),
    "W7": (W, "G-STUDY", "STUDY-tag",
           "            _s1_chunk.screen_tag += (f\"|dataset_sha256={_db_rec['dataset_sha256']}\"   # [s95c]\n"
           "                                     f\"|boundary_sha256={_db_rec['settings_sha256']}\")",
           "            pass"),
    "W8": (W, "G-STUDY", "STUDY-tag",
           "f\"|boundary_sha256={_db_rec['settings_sha256']}\")", "\"\")"),
    "T1": (TP, "G-TOOL", "TOOL-order", "    if keys != sorted(keys):", "    if False:"),
    "T2": (TP, "G-TOOL", "TOOL-repeat", "    if len(set(keys)) != len(keys):", "    if False:"),
    "T3": (TP, "G-TOOL", "TOOL-sha", '    if sha != dh["sha256"].lower():', "    if False:"),
    "T4": (TP, "G-TOOL", "TOOL-mode", "        os.chmod(tmp, 0o444)", "        pass"),
    "T5": (TP, "G-TOOL", "TOOL-rows",
           "        if idx != idx_expect or _key(src[idx]) != want:", "        if False:"),
    "T6": (TP, "G-TOOL", "TOOL-count", "    if len(src) <= end:", "    if False:"),
    "T7": (TP, "G-TOOL", "TOOL-ok", '    data = json.dumps(pre).encode("utf-8")',
           '    data = (" " * (os.urandom(1)[0] % 5 + 1) + json.dumps(pre)).encode("utf-8")'),
    # [s95e] fix pass 2 (attack s95x)
    "N1": (B, "G-NO-ENV", "NOENV-ast",           # the removed seam, put back as it was
           "    raise DiscoveryBoundaryError(\n        f\"discovery boundary: the loaded draw history",
           "    extra = os.environ.get(\"TFM_DISCOVERY_BOUNDARY_EXTRA\")\n"
           "    if extra:\n        s = load_settings(extra)\n"
           "        if s[\"draw_history\"][\"record_count\"] > s[\"end_exclusive\"]:\n"
           "            raise DiscoveryBoundaryError(\"seam rows\")\n"
           "        if _names(s, dataset_sha256, record_count):\n            return s\n"
           "    raise DiscoveryBoundaryError(\n        f\"discovery boundary: the loaded draw history"),
    "N2": (B, "G-NO-ENV", "NOENV-ast",           # a seam under another name, never exported here
           "    committed = load_settings(SETTINGS_PATH)\n",
           "    committed = load_settings(os.getenv(\"TFM_DB_OTHER_NAME\") or SETTINGS_PATH)\n"),
    "N3": (B, "G-NO-ENV", "NOENV-ast",           # the path itself from the environment at import
           'SETTINGS_PATH = os.path.join(_ROOT, "configs", "discovery_boundary.json")',
           'SETTINGS_PATH = os.environ.get("TFM_DISCOVERY_BOUNDARY", '
           'os.path.join(_ROOT, "configs", "discovery_boundary.json"))'),
    "N4": (B, "G-NO-ENV", "NOENV-reads",         # a seam the name scan cannot see
           "    committed = load_settings(SETTINGS_PATH)\n",
           "    committed = load_settings(getattr(os, \"env\" + \"iron\").get(\"TFM_DB_X\") "
           "or SETTINGS_PATH)\n"),
    "R1": ("utils/step1_screen.py", "G-PLAN-ONE-READ", "ONEREAD-draws",   # B1: two reads again
           '    with open(dataset_path, "rb") as f:     # [s95e] attack s95x B1: one read, hashed and parsed\n'
           '        raw = f.read()\n    sha = hashlib.sha256(raw).hexdigest()\n',
           "    sha = sha256_file(dataset_path)\n    with open(dataset_path, \"rb\") as f:\n"
           "        raw = f.read()\n"),
    "C1": ("utils/step1_screen.py", "G-STUDY-PRUNED", "PRUNED-refused",
           '                    if t.state.name in ("COMPLETE", "PRUNED") or t.intermediate_values]',
           '                    if t.state.name == "COMPLETE"]'),
    "C2": ("utils/step1_screen.py", "G-STUDY-PRUNED", "PRUNED-stale-values",
           '                    if t.state.name in ("COMPLETE", "PRUNED") or t.intermediate_values]',
           '                    if t.state.name in ("COMPLETE", "PRUNED")]'),
    "E1": ("utils/step1_screen.py", "G-OW-BAYES", "OWB-record",
           '            rec["discovery_boundary"] = dict(self.discovery_boundary)', "            pass"),
    "W9": (W, "G-OW-RANDOM", "OWR-record",
           "            _s1_screen_plan.discovery_boundary = {k: _db_rec[k] for k in (   # [s95e] E1\n"
           "                \"end_exclusive\", \"settings_sha256\", \"dataset_sha256\", \"settings_file\")}\n",
           ""),
    "T8": (TP, "G-TOOL-REPO", "REPO-refused",
           '        if os.path.lexists(os.path.join(d, ".git")):\n            return d',
           "        if False:\n            return d"),
    "T9": (TP, "G-TOOL-REPO", "REPO-killed-cleaned",
           "    _clean_stale_tmp(out)                      # [s95e] D3", "    pass"),
    "T10": (TP, "G-TOOL-REPO", "REPO-tmp-mode",
            "os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)", "os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)"),
    # [s95g] W1 was a bare stub record that crashed the positive run (red at OWB-inside,
    # KeyError), so it never reached the refusal it names. Now the refusal is swallowed and a
    # full stub record returned: the positive run passes and OWB-refused must catch it.
    "W1": (W, "G-OW-BAYES", "OWB-refused",
           "            _db_rec = _db_enforce(_s1_screen_plan, _wad_domain, trse_context_file)",
           "            try:\n"
           "                _db_rec = _db_enforce(_s1_screen_plan, _wad_domain, trse_context_file)\n"
           "            except ValueError:\n"
           "                _db_rec = {'end_exclusive': 0, 'dataset_sha256': '', "
           "'settings_sha256': '', 'settings_file': ''}"),
    "W2": (W, "G-OW-RANDOM", "OWR-refused", _GUARD,
           _GUARD.replace("is not None:", "is not None and _s1_sampler == 'optuna_bayesian':")),
    "W3": (W, "G-OW-BAYES", "OWB-refused", _GUARD,
           _GUARD.replace("is not None:", "is not None and _s1_sampler != 'optuna_bayesian':")),
    "W4": (W, "G-NONSCREEN", "NS-not-called", _GUARD, _GUARD.replace("_s1_screen_cfg is not None:", "True:")),
    "W5": (W, "G-OW-TRSE", "OWT-refused",
           "_db_enforce(_s1_screen_plan, _wad_domain, trse_context_file)",
           "_db_enforce(_s1_screen_plan, _wad_domain, '')"),
    "W6": (W, "G-OW-RANDOM", "OWR-identity",
           "            _db_rec = _db_enforce(_s1_screen_plan, _wad_domain, trse_context_file)",
           "            try:\n"
           "                _db_rec = _db_enforce(_s1_screen_plan, _wad_domain, trse_context_file)\n"
           "            except ValueError as _db_e:\n"
           "                if 'is not the history' not in str(_db_e): raise\n"
           "                _db_rec = {'end_exclusive': 0}"),
    # [s95f] fix pass 3 (Beta R1 Q2, Q4, Q5; item 4)
    # [s95g] ENTRY-before-read (one binary open) is replaced by ENTRY-zero-read (no open, no byte)
    "Q2a": ("window_optimizer.py", "G-ENTRY-ADMIT", "ENTRY-zero-read",     # the check moved later
            [ADM_BLOCK, "    args.lottery_file = _p05_frozen.path\n"],
            ["", "    args.lottery_file = _p05_frozen.path\n" + ADM_BLOCK]),
    # [s95g] the size check now refuses the full history before the hash; the sha check is
    # reached by the same-size file only
    "Q2b": (B, "G-ENTRY-ADMIT", "ENTRY-same-size", '    if n != want or sha != dh["sha256"].lower():',
            "    if n != want:"),
    "Q2c": (B, "G-ENTRY-ADMIT", "ENTRY-alias",
            "        if name in (LEGACY_ALIAS_NAME, POINTER_MANIFEST_NAME):", "        if False:"),
    "Q2d": ("window_optimizer.py", "G-ENTRY-ADMIT", "ENTRY-p05-same",
            "        if (_p05_frozen.path != _dba_rec['admitted_path']",
            "        if False and (_p05_frozen.path != _dba_rec['admitted_path']"),
    "Q2e": ("window_optimizer.py", "G-NONSCREEN", "NS-cli-not-called", "\n".join(ADM_BLOCK.split("\n")[:2]),
            "    if True:\n" + ADM_BLOCK.split("\n")[1]),
    # [l161a] the registration of items 43 and 35 accepts their lines and nothing else
    "L4": ("window_optimizer.py", "G-NONSCREEN", "NS-text",    # one character changed
           'refuse("MISMATCH manifest_digest")', 'refuse("MISMATCH manifest_digesT")'),
    # [s616a] the B161 registration accepts B161's line and nothing else
    "L1": ("window_optimizer_bayesian.py", "G-NONSCREEN", "NS-text",   # one character changed
           _B161_LINES[1], _B161_LINES[1].replace('"run_id": sc', '"run_iD": sc')),
    "L2": ("window_optimizer_bayesian.py", "G-NONSCREEN", "NS-text",   # an extra line beside it
           _B161_LINES[1], _B161_LINES[1] + '            "run_id_2": sc["run_id"],\n'),
    "L3": ("window_optimizer_bayesian.py", "G-NONSCREEN", "NS-text",   # an extra line elsewhere
           '            "rows_in_published_generation": g["rows"],\n',
           '            "rows_in_published_generation": g["rows"],\n'
           '            "rows_2": g["rows"],\n'),
    "Q4a": ("window_optimizer_bayesian.py", "G-RESUME-SCREEN", "RESUME-named-other",
            "                    if getattr(self, '_step1_screen_study_tag', None) is not None:\n"
            "                        # [s95f SCREEN RESUME CHECK]",
            "                    if False:\n                        # [s95f SCREEN RESUME CHECK]"),
    "Q4b": ("window_optimizer_bayesian.py", "G-RESUME-SCREEN", "RESUME-auto-skip",
            "                            continue\n                    # [s95f end]",
            "                            pass\n                    # [s95f end]"),
    "Q4c": ("utils/step1_screen.py", "G-RESUME-SCREEN", "RESUME-match-30",
            '                f"run is {run_tag!r}")\n    return None\n',
            '                f"run is {run_tag!r}")\n    return "always"\n'),
    "Q4d": ("window_optimizer.py", "G-RESUME-SCREEN", "RESUME-named-other",
            "                self.optuna_search._step1_screen_study_tag = self._step1_screen_study_tag",
            "                pass"),
    "Q4e": (W, "G-OW-BAYES", "OWB-tag-seam",
            "            strategy._step1_screen_study_tag = _s1_chunk.screen_tag   # [s95f] Beta R1 Q4\n",
            ""),
    "Q4f": ("window_optimizer_bayesian.py", "G-RESUME-SCREEN", "RESUME-named-other",
            "                raise _S1ScrResumeErr(_s1o_msg)", "                pass"),
    "Q4g": ("utils/step1_screen.py", "G-RESUME-SCREEN", "RESUME-named-count",
            '        if done:\n            return (f"study', '        if False:\n            return (f"study'),
    "Q5a": (TP, "G-TOOL-GROWTH", "GROWTH-same-prefix", '    if sha != dh["sha256"].lower():',
            '    if sha != dh["sha256"].lower() or sh.get("sha256") != fd.sha256:'),
    "A1": (AC, "G-ADMIT-CHECK", "ADMIT-refused-entry",
           "    adm = admit_prefix_file(lottery_file)                       # 1. entry admission first",
           '    adm = {"admitted_path": os.path.abspath(lottery_file), "admitted_sha256": '
           '__import__("hashlib").sha256(open(lottery_file, "rb").read()).hexdigest()}'),
    "A2": (AC, "G-ADMIT-CHECK", "ADMIT-same-as-run",
           "    rec = enforce_screen_run(plan, domain, trse_context)        # 2. the run's boundary check",
           '    rec = {"dataset_sha256": sha, "settings_sha256": ""}'),
    "A3": (AC, "G-ADMIT-CHECK", "ADMIT-refused-entry",
           "        return 1\n    print(json.dumps(rec", "        return 0\n    print(json.dumps(rec"),
    "A4": (AC, "G-ADMIT-CHECK", "ADMIT-refused-trse",
           "    rec = enforce_screen_run(plan, domain, trse_context)", '    rec = enforce_screen_run(plan, domain, "")'),
    "A5": (AC, "G-ADMIT-CHECK", "ADMIT-same-as-run", "expected_sha256=sha, holdout_guard=True,",
           "expected_sha256=sha, holdout_guard=False,"),
    # [s95g] fix pass 4 (Beta R3 Q1: zero opens and zero bytes before a size refusal)
    "Q1a": (B, "G-ENTRY-ADMIT", "ENTRY-zero-read",                 # size check off
            "    if st.st_size != want:", "    if False:"),
    "Q1b": (B, "G-ENTRY-ADMIT", "ENTRY-zero-read",                 # size check after the hash
            ["    if st.st_size != want:", "    sha = h.hexdigest()\n"],
            ["    if False:", "    sha = h.hexdigest()\n    if st.st_size != want:\n"
             "        raise DiscoveryBoundaryError(f\"discovery boundary: --lottery-file is "
             "{st.st_size} bytes, not the prefix's {want} bytes. Refused on size: the file was "
             "not opened and no byte of it was read\")\n"]),
    "Q1c": (B, "G-ENTRY-ADMIT", "ENTRY-msg-hash",                  # hash refusal claims no open
            'f"bytes: {what}. {tail}. Refused after hashing: {n} bytes were read in binary and "\n'
            '            f"hashed; nothing was decoded")',
            'f"bytes: {what}. {tail}. Refused: the file was not opened")'),
    "Q1d": (B, "G-ENTRY-ADMIT", "ENTRY-msg-size",                  # size refusal claims a hash
            'f"the prefix\'s {want} bytes. {tail}. Refused on size: the file was not opened and "\n'
            '            f"no byte of it was read")',
            'f"the prefix\'s {want} bytes. {tail}. Refused after hashing; nothing decoded")'),
    "Q1e": (B, "G-SETTINGS", "SET-size-missing",                   # size_bytes not required
            '    if not _is_int(dh.get("size_bytes")) or dh["size_bytes"] < 1:', "    if False:"),
    "Q1f": (B, "G-ENTRY-ADMIT", "ENTRY-grew-bounded",              # unbounded hash read
            "            while n <= want:\n                chunk = f.read(min(1 << 20, want + 1 - n))",
            "            while True:\n                chunk = f.read(1 << 20)"),
    "Q1g": (B, "G-ENTRY-ADMIT", "ENTRY-msg-name",                  # name refusal claims a hash
            'f"would resolve it to the full history. {tail}. Refused by name: the file was "\n'
            '                f"not opened")',
            'f"would resolve it to the full history. {tail}. Refused after hashing")'),
    "T11": (TP, "G-TOOL", "TOOL-size", '    if len(data) != dh["size_bytes"]:', "    if False:"),
    "A6": (AC, "G-ADMIT-CHECK", "ADMIT-zero-read",                 # check reads before admitting
           "    adm = admit_prefix_file(lottery_file)                       # 1. entry admission first",
           '    open(lottery_file, "rb").read()\n'
           "    adm = admit_prefix_file(lottery_file)                       # 1. entry admission first"),
}


def apply_mutant(mid):
    rel, _, _, old, new = MUTANTS[mid]
    path = os.path.join(ROOT, rel)
    src = open(path).read()
    # [s95f] a mutant may be several edits applied in order (Q2a moves a block): old is a list
    pairs = list(zip(old, new)) if isinstance(old, list) else [(old, new)]
    for o, n in pairs:
        cnt = src.count(o)
        if cnt != 1:
            out(f"MUTANT NOT APPLIED count={cnt}")
            sys.exit(3)
        src = src.replace(o, n)
    old, new = src, src
    modname = rel[:-3].replace("/", ".")
    mod = types.ModuleType(modname)
    mod.__file__ = path
    sys.modules[modname] = mod
    if "." in modname:
        pkg = importlib.import_module(modname.rsplit(".", 1)[0])
        setattr(pkg, modname.rsplit(".", 1)[1], mod)
    mod.__dict__["__mutated_source__"] = src.replace(old, new)     # [s95e] G-NO-ENV ast
    exec(compile(src.replace(old, new), path, "exec"), mod.__dict__)
    out("MUTANT APPLIED")


def _expected(aid):
    """[s95g] the assertion ids that credit a mutant: one id, or a tuple listing each verified
    failure mechanism for that mutant."""
    return set(aid) if isinstance(aid, (tuple, list, set)) else {aid}


def classify(gate, aid, applied, stdout):
    """[s95g] Beta R3 Finding 2. DETECTED only when the credited gate's FIRST red line names an
    expected assertion. A precondition or environment failure (UNAVAILABLE line) is
    UNAVAILABLE, never DETECTED. A passing gate is SURVIVED. Anything else (another
    assertion, an unexpected exception, no line for the gate, a crash) is UNEXPECTED.
    Returns (status, the red assertion id or '-')."""
    if not applied:
        return "NOT APPLIED", "-"
    lines = stdout.splitlines()
    if any(l.startswith(f"UNAVAILABLE {gate} [") for l in lines):
        red = [l for l in lines if l.startswith(f"UNAVAILABLE {gate} [")][0]
        return "UNAVAILABLE", red[len(gate) + 14:].split("]")[0]
    red = [l for l in lines if l.startswith(f"FAIL {gate} [")]
    if red:
        got = red[0][len(gate) + 7:].split("]")[0]
        return ("DETECTED" if got in _expected(aid) else "UNEXPECTED"), got
    if any(l.startswith(f"PASS {gate} (") for l in lines):
        return "SURVIVED", "-"
    return "UNEXPECTED", "-"


def run_mutants():
    def one(mid):
        rel, gate, aid, _, _ = MUTANTS[mid]
        env = dict(os.environ, S95A_SCRATCH=os.path.join(SCRATCH, "mut", mid), S95A_MUT=mid)
        env.pop(EXTRA_ENV, None)
        env.pop("S90D_SCRATCH", None)
        try:
            p = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--mutant", mid,
                                "--only", gate], capture_output=True, text=True, timeout=900,
                               env=env)
        except subprocess.TimeoutExpired as e:      # an environment failure: never credited
            p = types.SimpleNamespace(stdout=(e.stdout or b"").decode() if isinstance(
                e.stdout, bytes) else (e.stdout or ""), stderr="TIMEOUT")
            return mid, "UNAVAILABLE", "timeout", p
        status, got = classify(gate, aid, "MUTANT APPLIED" in p.stdout, p.stdout)
        return mid, status, got, p
    res = {}
    with cf.ThreadPoolExecutor(max_workers=min(len(MUTANTS), max(2, (os.cpu_count() or 4) - 2))) as ex:
        for mid, status, got, p in ex.map(one, sorted(MUTANTS)):
            res[mid] = status
            rel, gate, aid, _, _ = MUTANTS[mid]
            exp = "|".join(sorted(_expected(aid)))
            out(f"  {mid:4s} {status:12s} {rel} credited={gate} expected=[{exp}] red=[{got}]")
            if status != "DETECTED":
                out("     stdout tail: " + p.stdout[-700:].replace("\n", " | "))
                out("     stderr tail: " + p.stderr[-700:].replace("\n", " | "))
    return res


def _self_test_classify():
    """[s95g] the runner's rule, checked on fixed text before any mutant is run."""
    g = "G-X"
    cases = [((True, "MUTANT APPLIED\nFAIL G-X [A-1] d\n"), ("DETECTED", "A-1")),
             ((True, "MUTANT APPLIED\nFAIL G-X [B-2] d\n"), ("UNEXPECTED", "B-2")),
             ((True, "MUTANT APPLIED\nFAIL G-X [UNEXPECTED] KeyError\n"), ("UNEXPECTED", "UNEXPECTED")),
             ((True, "MUTANT APPLIED\nUNAVAILABLE G-X [TOOL-outside] d\n"), ("UNAVAILABLE", "TOOL-outside")),
             ((True, "MUTANT APPLIED\nPASS G-X (1.0s)\n"), ("SURVIVED", "-")),
             ((True, "MUTANT APPLIED\n"), ("UNEXPECTED", "-")),
             ((False, "MUTANT NOT APPLIED count=0\n"), ("NOT APPLIED", "-"))]
    for (applied, text), want in cases:
        got = classify(g, "A-1", applied, text)
        check(got == want, "RUNNER-rule", f"{text!r}: {got} != {want}")
    check(classify(g, ("A-1", "C-3"), True, "MUTANT APPLIED\nFAIL G-X [C-3] d\n")[0]
          == "DETECTED", "RUNNER-rule", "listed mechanism not credited")


# ---------------------------------------------------------------- driver ----------
def main():
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    if "--mutant" in sys.argv:
        apply_mutant(sys.argv[sys.argv.index("--mutant") + 1])
    setup()
    passed = failed = unavailable = 0
    for name, fn in GATES:
        if only and name != only:
            continue
        t0 = time.time()
        try:
            fn()
            passed += 1
            out(f"PASS {name} ({time.time() - t0:.1f}s)")
        except GateFail as e:
            failed += 1
            out(f"FAIL {name} {e}")
        except Unavailable as e:                                        # [s95g]
            unavailable += 1
            out(f"UNAVAILABLE {name} {e}")
        except Exception as e:                                          # noqa: BLE001
            failed += 1
            out(f"FAIL {name} [UNEXPECTED] {type(e).__name__}: {e}")
            out(traceback.format_exc()[-1500:])
    if only:
        return 1 if (failed or unavailable) else 0
    out(f"GATES {passed}/{passed + failed + unavailable}"
        + (f" ({unavailable} UNAVAILABLE)" if unavailable else ""))
    _self_test_classify()
    out("MUTANTS")
    mres = run_mutants()
    det = sum(1 for v in mres.values() if v == "DETECTED")
    counts = {k: sum(1 for v in mres.values() if v == k) for k in sorted(set(mres.values()))}
    out(f"MUTANTS {det}/{len(mres)} DETECTED {json.dumps(counts, sort_keys=True)}")
    ok = failed == 0 and unavailable == 0 and det == len(mres)
    if ok:
        shutil.rmtree(SCRATCH, ignore_errors=True)
    out("COMPLETION SENTINEL: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
