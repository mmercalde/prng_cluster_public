#!/usr/bin/env python3
"""
Self-test for the grading link (Step 6 writes a sealed pool, Chapter 13 grades it) and W2
(Step 6 reads Step 3's scored survivors). CPU only, synthetic draws only.

Plan:    docs/drafts/grading_v1/PLAN_GRADING_LINK_W2_20261128.md (worktree s10b_grading),
         proof list §4 items 1-8.
Rulings: logs/e2e_session/OWNER_RULING_grading_link_20261128.txt (W2 built here; the earliest
         sealed pool for a target counts, later ones are SUPERSEDED).

Run:  python3 -u tests/test_grading_link.py                  all gates
      python3 -u tests/test_grading_link.py --only G05       one gate (prefix match)
      python3 -u tests/test_grading_link.py --mutants        every mutant against its gate
      python3 -u tests/test_grading_link.py --mutants M01,M19 some mutants
      pytest tests/test_grading_link.py                      the same gates under pytest

Interface under test (plan names; the build keeps them):
  pool_contract.grade_record(record, grading_rows, grading_identity, producer_rows) -> dict
      state in grade["state"] (or grade["grade_state"]); membership_hit, k_distinct, baseline_p
  prediction_generator.py  --seal-pool-ledger PATH --target-date D --target-session S
                           --seal-k K [K ...] --survivor-source intersection|scored
                           --survivors-scored PATH
  chapter_13_diagnostics.generate_diagnostics(pool_source="legacy"|"sealed"); sealed reads
      ./daily3_current.json (pointer), ./predictions/sealed_pools.jsonl and appends
      ./predictions/pool_grades.jsonl; prediction_validation gains grade_state,
      membership_hit, k_distinct, baseline_p.
  chapter_13_orchestrator.py  --pool-source legacy|sealed (default legacy), passed on to
      generate_diagnostics.

Every assertion carries a tag "[Gnn]". A gate fails as one of:
  MISSING    the module or file under test does not exist
  INTERFACE  the switch or argument named by the plan is not accepted
  BEHAVIOUR  the code ran and did the wrong thing
Mutants (--mutants) are weaker versions of the code, applied at the public boundary:
  WRAP  a real function is wrapped so it behaves worse
  OUT   the code's output is rewritten the way a weaker code would write it
  IN    the code is fed the input a weaker code would effectively use
A mutant is KILLED only if its credited gate fails on that gate's own tag and the mutated
path ran (hit counter > 0).

Fixtures and outputs go under <repo>/data/grading_link_selftest/<stamp>/ (never /tmp). No .py
file is written there; the baseline sources from git are written as *.src. The Step 6 fixture
(Step 3 rows from the real worker, LightGBM sidecar) is the vote-harness self-test's
build_fixture (tests/test_e2e_vote_harness.py:80). Seeds are vehicles; no gate judges a seed.
"""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import date, timedelta
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""      # no GPU anywhere in this test

import numpy as np

REPO = Path(__file__).resolve().parents[1]
# CODE: the tree whose pool_contract / Step 6 / Chapter 13 are under test (default this repo).
# The grader, H6 and the fixture builder always come from REPO (files this item does not edit).
CODE = Path(os.environ.get("GRADING_CODE_ROOT", REPO)).resolve()
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(REPO))
if CODE != REPO:
    sys.path.insert(0, str(CODE))
PY = sys.executable
BASELINE_REV = os.environ.get("GRADING_BASELINE_REV", "fcd2aeb")
POOL_CONTRACT_PATH = Path(os.environ.get("GRADING_POOL_CONTRACT_PATH", CODE / "pool_contract.py"))
WORK = Path(os.environ.get("GRADING_SELFTEST_DIR",
                           REPO / "data" / "grading_link_selftest" / time.strftime("run_%Y%m%dT%H%M%S")))
MUTANT = os.environ.get("GRADING_MUTANT") or None
MUT_HITS = {"n": 0}

# the landed grader: the hit-rule oracle and the canonical hashes
_gspec = importlib.util.spec_from_file_location(
    "e2e_grader_for_grading_link", REPO / "scripts" / "diagnostics" / "e2e_grader.py")
G = importlib.util.module_from_spec(_gspec)
sys.modules[_gspec.name] = G
_gspec.loader.exec_module(G)


class Missing(Exception):
    """The module or file under test does not exist."""


class Interface(Exception):
    """The switch or argument the plan names is not accepted."""


def check(cond, tag, msg=""):
    if not cond:
        raise AssertionError(f"[{tag}] {msg}")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def st(g):
    """The grade state, whichever of the two plan names the build uses."""
    if not isinstance(g, dict):
        return None
    return g.get("state", g.get("grade_state"))


# --------------------------------------------------------------------- modules under test --
_MODS = {}


def PC():
    """pool_contract, loaded once; mutants applied on load."""
    if "pc" not in _MODS:
        if not POOL_CONTRACT_PATH.is_file():
            raise Missing(f"{POOL_CONTRACT_PATH} does not exist (plan §3.2 new file)")
        spec = importlib.util.spec_from_file_location("pool_contract", POOL_CONTRACT_PATH)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["pool_contract"] = mod
        if MUTANT in PC_SRC_PATCHES:      # fix 2: one line weakened, run from memory
            exec(compile(pc_source(), str(POOL_CONTRACT_PATH), "exec"), mod.__dict__)
        else:
            spec.loader.exec_module(mod)
        if not hasattr(mod, "grade_record"):
            raise Missing("pool_contract has no grade_record (plan §3.2)")
        _MODS["pc"] = mod
        _apply_pc_mutants(mod)
    return _MODS["pc"]


def C13():
    if "c13" not in _MODS:
        if MUTANT in C13_MEM_PATCHES:          # fix 4: one line weakened, run from memory
            import types as _t
            src = (CODE / "chapter_13_diagnostics.py").read_text()
            old, new = C13_MEM_PATCHES[MUTANT]
            if old in src:
                _mut(MUTANT)
                src = src.replace(old, new)
            m = _t.ModuleType("chapter_13_diagnostics")
            m.__file__ = str(CODE / "chapter_13_diagnostics.py")
            sys.modules["chapter_13_diagnostics"] = m
            exec(compile(src, m.__file__ + "@src", "exec"), m.__dict__)
        else:
            import chapter_13_diagnostics as m
        _MODS["c13"] = m
        _apply_c13_mutants(m)
    return _MODS["c13"]


def known_from_pubs(pubs):
    """fix 4 (F1): an outcome-known map for fixtures whose outcomes became known the moment they
    were first published (no gap between known and released): per draw, the earliest publication
    time of a version file holding it."""
    out = {}
    for e in pubs.entries:
        inf = pubs.info(e)
        if "error" in inf or e["published"] is None:
            continue
        t = e["published"].strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        for k in inf["keys"]:
            if k not in out or t < out[k]:
                out[k] = t
    return out


def grade(record, grading_rows, identity, producer_rows, mode="live", publications="unit",
          sealed_utc="record", outcome_known="pubs"):
    """fix 1: live grades get the unit publication records (v0, v1, v2) unless told otherwise;
    the replay gates (G11, G12, G30) grade in replay mode, as their fixtures are one fixed file.
    fix 4 (F1): live grades get a durable seal time (default: the record's own generated_at_utc,
    i.e. a seal that reached disk as it was built) and an outcome-known map (default: known when
    first published, known_from_pubs). Gates of F1 pass their own."""
    kw = {}
    if mode != "live":
        kw["mode"] = mode
    if publications == "unit":
        publications = unit_pubs()
    if publications is not None:
        kw["publications"] = publications
    if mode == "live":
        if sealed_utc == "record":
            sealed_utc = record.get("generated_at_utc") if isinstance(record, dict) else None
            if not isinstance(sealed_utc, str):
                sealed_utc = None
        if outcome_known == "pubs":
            outcome_known = known_from_pubs(publications) if publications is not None else None
        if sealed_utc is not None:
            kw["sealed_utc"] = sealed_utc
        if outcome_known is not None:
            kw["outcome_known"] = outcome_known
    try:
        return PC().grade_record(record, grading_rows, identity, producer_rows, **kw)
    except TypeError as e:
        raise Interface(f"grade_record(record, grading_rows, grading_identity, producer_rows): {e}")


def baseline_source(relpath):
    """The file at BASELINE_REV (today's main), written as .src under WORK (never .py)."""
    out = WORK / "baseline_src" / (relpath.replace("/", "__") + ".src")
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASELINE_REV}:{relpath}"],
                             capture_output=True, check=True).stdout
        out.write_bytes(src)
    return out


def load_baseline_module(relpath, name):
    """Exec the baseline source into a fresh module object (no file written as .py)."""
    src = baseline_source(relpath).read_text()
    import types
    mod = types.ModuleType(name)
    mod.__file__ = str(REPO / relpath)
    exec(compile(src, f"{BASELINE_REV}:{relpath}", "exec"), mod.__dict__)
    return mod


# ------------------------------------------------------------------- synthetic datasets ----
D0 = date(2000, 1, 1)


def dkey(day, session):
    return ((D0 + timedelta(days=day)).isoformat(), session)


def _value_table(seed=20261128, days=260):
    rng = np.random.default_rng(seed)
    tab = {}
    for d in range(days):
        for s in ("evening", "midday"):
            tab[dkey(d, s)] = int(rng.integers(0, 1000))
    tab[dkey(200, "evening")] = 0                      # a draw of 000 among the new draws
    # the index-shift pair must differ, so a wrong-row lookup is visible
    if tab[dkey(199, "evening")] == tab[dkey(199, "midday")]:
        tab[dkey(199, "midday")] = (tab[dkey(199, "evening")] + 1) % 1000
    return tab


VAL = _value_table()


def rows_of(keys):
    return [{"date": d, "session": s, "draw": VAL[(d, s)]} for (d, s) in keys]


def pairs(d0, d1):
    """Canonical order (DAILY3 contract :445): per date, evening BEFORE midday."""
    out = []
    for d in range(d0, d1):
        out += [dkey(d, "evening"), dkey(d, "midday")]
    return out


# v0: dates 0..198 complete (398 rows).
# v1: v0 + (199 midday) = 399 rows; 199's evening is not drawn yet.
# v2: v1 + 6 new draws in canonical order: (199 evening) sorts BEFORE (199 midday), so the
#     row index of (199 midday) moves 398 -> 399 and index 399 changes meaning. Plan §2 item 5.
KEYS_V0 = pairs(0, 199)
KEYS_V1 = KEYS_V0 + [dkey(199, "midday")]
KEYS_V2 = pairs(0, 202) + [dkey(202, "midday")]
V0, V1, V2 = rows_of(KEYS_V0), rows_of(KEYS_V1), rows_of(KEYS_V2)
assert len(V1) == 399 and len(V2) == 405 and len(V2) - len(V1) == 6
assert V2.index(rows_of([dkey(199, "evening")])[0]) == 398
PUB = {"v0": "2000-07-17T12:00:00.000000Z", "v1": "2000-07-19T12:00:00.000000Z",
       "v2": "2000-07-23T12:00:00.000000Z",
       # fix 1: a2 = v1 + (199 evening), published between v1 and v2; v3 after v2
       "a2": "2000-07-21T12:00:00.000000Z", "v3": "2000-07-25T12:00:00.000000Z"}
GEN_LATE_A2 = "2000-07-21T13:00:00.000000Z"        # after a2 (which holds 199 evening) is out
GEN_OK = "2000-07-20T10:00:00.000000Z"             # after v1 is out, before v2 is out
GEN_OK_V0 = "2000-07-18T10:00:00.000000Z"


def file_sha(rows):
    return sha256_bytes(json.dumps(rows).encode())


def identity(rows, tag, predecessor=None):
    sha = file_sha(rows)
    return {"sha256": sha, "version_id": f"daily3-{tag}-{sha[:12]}", "published_utc": PUB[tag],
            "record_count": len(rows), "filename": f"daily3-{tag}-{sha[:12]}.json",
            "predecessor_sha256": predecessor}


def _tkey(k):
    return (k[0], 0 if k[1] == "midday" else 1)


def hist_before(target, base=None):
    """fix 1 (B2): the history whose next draw is `target`: every row of `base` (default V2,
    canonical file order kept) before the target in real time (midday before evening)."""
    base = V2 if base is None else base
    return [r for r in base if _tkey((r["date"], r["session"])) < _tkey(target)]


def publish(pubdir, rows, tag, predecessor=None):
    """One immutable version file + the pointer daily3_current.json (fields of
    miner/dataset_authority.py REQUIRED_MANIFEST_FIELDS plus the published ones)."""
    pubdir.mkdir(parents=True, exist_ok=True)
    body = json.dumps(rows).encode()
    sha = sha256_bytes(body)
    stamp = PUB[tag].replace("-", "").replace(":", "").replace(".", "")[:21]   # YYYYMMDDThhmmssffffff
    version_id = f"daily3-{stamp}Z-{sha[:12]}"
    (pubdir / f"{version_id}.json").write_bytes(body)
    ptr = {"manifest_schema_version": 1, "version_id": version_id, "filename": f"{version_id}.json",
           "sha256": sha, "size_bytes": len(body), "record_count": len(rows),
           "published_utc": PUB[tag], "dataset_lineage_id": "grading-link-selftest",
           "predecessor_sha256": predecessor, "first_draw": {"date": rows[0]["date"], "session": rows[0]["session"]},
           "last_draw": {"date": rows[-1]["date"], "session": rows[-1]["session"]},
           "notes": "synthetic, tests/test_grading_link.py"}
    (pubdir / "daily3_current.json").write_text(json.dumps(ptr, indent=2))
    return sha


def unit_pubs():
    """fix 1 (B1): publication records for the unit gates: v0 -> v1 -> v2, as published."""
    if "pubs" not in _MODS:
        d = WORK / "unit_pub"
        if d.exists():
            shutil.rmtree(d)
        s0 = publish(d, V0, "v0")
        s1 = publish(d, V1, "v1", s0)
        publish(d, V2, "v2", s1)
        _MODS["pubs"] = PC().Publications([d])
    return _MODS["pubs"]


# ---------------------------------------------------------------------------- records ------
def seal(rec):
    rec = {k: v for k, v in rec.items() if k != "record_sha256"}
    rec["record_sha256"] = sha256_bytes(G.canonical_json(rec).encode("ascii"))
    return rec


PRODUCERS = {}      # fix 1: sha256 -> producer rows, so c13_dir can place each producer file


def make_record(target, combined_index, pool, producer_rows, *, arm="step6_k20",
                generated_at=GEN_OK, abstain=False, reason=None, producer_sha=None, cutoff=None):
    settings = {"survivor_source": "scored", "pool_size": 20, "skip_rule": "holdout_quality.get_survivor_skip",
                "survivors_sha256": "0" * 64, "sidecar_sha256": "1" * 64,
                "source_commit": "selftest", "source_tree_dirty": False}
    distinct = sorted(set(v for v in pool if isinstance(v, int) and not isinstance(v, bool)))
    last = producer_rows[-1] if producer_rows else {"date": None, "session": None}
    rec = {"schema": "tfm.e2e.pool.v1", "arm_id": arm,
           "config_id": sha256_bytes(G.canonical_json(settings).encode("ascii")),
           "dataset_sha256": producer_sha or file_sha(producer_rows),
           "data_cutoff_index": len(producer_rows) if cutoff is None else cutoff,
           "target": {"combined_index": combined_index, "date": target[0], "session": target[1]},
           "pool": pool, "pool_sha256": G.pool_sha256(pool),
           "abstain": abstain, "abstain_reason": reason, "pool_order": "step6_quality_desc",
           "producer": "prediction_generator.py", "generated_at_utc": generated_at,
           "dataset_version_id": None, "history_record_count": len(producer_rows),
           "history_last": {"date": last["date"], "session": last["session"]},
           "k_requested": 20, "k_distinct": len(distinct), "settings": settings}
    if producer_sha is None:
        PRODUCERS[rec["dataset_sha256"]] = producer_rows
    return seal(rec)


def rec_next(target, pool, **kw):
    """fix 1 (B2): a record sealed on the history that ends right before its target."""
    h = hist_before(target)
    return make_record(target, len(h), pool, h, **kw)


def incl(y, k=20):
    return [y] + [(y + 1 + j) % 1000 for j in range(k - 1)]


def excl(y, k=20):
    return [(y + 1 + j) % 1000 for j in range(k)]


def y(key):
    return VAL[key]


# =================================================================== MUTANTS (boundary) ====
MUTANTS = {
    # id: (kind, credited gate, description)
    "M01": ("WRAP", "G01", "PENDING graded as GRADED_MISS"),
    "M02": ("WRAP", "G02", "ABSTAINED graded as GRADED_MISS"),
    "M03": ("WRAP", "G03", "baseline from the raw pool length, not distinct k"),
    "M04": ("WRAP", "G04", "a value outside [0,999] is wrapped into range (value not checked)"),
    "M05": ("WRAP", "G05", "record_sha256 / pool_sha256 not checked (record re-sealed first)"),
    "M06": ("WRAP", "G06", "producer rows trusted as an index prefix of the grading version"),
    "M07": ("WRAP", "G07", "target already in producer history not caught"),
    "M08": ("WRAP", "G08", "generated_at_utc not checked against published_utc"),
    "M09": ("WRAP", "G09", "outcome looked up by row index, not (date, session)"),
    "M10": ("WRAP", "G10", "draw 000 treated as no outcome (miss)"),
    "M11": ("WRAP", "G11", "near hits (|v - outcome| <= 1) counted as hits"),
    "M12": ("WRAP", "G12", "hit computed on pool[:-1] (last value dropped)"),
    "M13": ("WRAP", "G13", "Chapter 13 sealed: ledger read in reverse (latest record wins)"),
    "M14": ("WRAP", "G14", "Chapter 13 sealed: grade lines appended again on every run"),
    "M15": ("WRAP", "G15", "Chapter 13 sealed: missing ledger reported as GRADED_MISS"),
    "M16": ("WRAP", "G16", "consecutive_misses advances on every exact_hits == 0, any state"),
    "M17": ("OUT", "G17", "Chapter 13 legacy output gains a key"),
    "M18": ("WRAP", "G18", "orchestrator does not pass --pool-source on"),
    "M19": ("OUT", "G19", "default Step 6 run gains a key in next_draw_prediction.json"),
    "M20": ("OUT", "G19", "default Step 6 run also writes a ledger"),
    "M21": ("OUT", "G20", "sealed record pool not the pool Step 6 voted (rotated by one)"),
    "M22": ("OUT", "G21", "refused run still appends a record"),
    "M23": ("OUT", "G22", "second run rewrites the ledger instead of appending"),
    "M24": ("OUT", "G23", "signal-gate skip writes no abstain record"),
    "M25": ("OUT", "G24", "sealed record pool differs from H6's (order reversed)"),
    "M26": ("IN", "G25", "--survivor-source scored ignored: the file goes the intersection path"),
    "M27": ("IN", "G26", "scored rows vote with the default skip, not the Step 3 rule"),
    "M28": ("OUT", "G27", "one record for several --seal-k values"),
    "M29": ("WRAP", "G28", "grade_record turns ERROR_STALE (producer not found) into a grade"),
    "M30": ("WRAP", "G29", "sealed grading ignores the ledger line's identity: no SUPERSEDED for same arm"),
    "M31": ("WRAP", "G30", "pool_contract counts near hits (as M11), seen against the landed grader"),
    "M32": ("OUT", "G31", "Chapter 13 writes a PENDING grade as GRADED_MISS"),
    "M33": ("OUT", "G32", "Chapter 13 grades a bad ledger line as GRADED_MISS"),
    "M34": ("OUT", "G33", "prediction_validation without grade_state"),
    "M35": ("WRAP", "G34", "a target row with no usable draw value is graded as a miss"),
    # ---- fix 1 (2026-11-28, s11e): B1, B2, B3, N2, N7 ----
    "M36": ("WRAP", "G35", "B1: frozen check reads only the grading version's published_utc (old 'bound' rule)"),
    "M37": ("WRAP", "G36", "B1: the old 'bound' rule, seen end to end through Chapter 13"),
    "M38": ("WRAP", "G35", "B1: target checked against producer rows[:cutoff] only, not the whole dataset"),
    "M39": ("WRAP", "G37", "B1: an unreadable version file published before the seal is skipped"),
    "M40": ("WRAP", "G37", "N2: no published_utc on the grading version is final (ERROR_NOT_FROZEN)"),
    "M41": ("WRAP", "G38", "B2: declared target trusted (no follows-the-history check)"),
    "M42": ("WRAP", "G38", "B2: target only required to be after the producer's latest draw"),
    "M43": ("WRAP", "G39", "B2: declared target trusted, seen end to end through Chapter 13"),
    "M44": ("SRC", "G40", "B2: Step 6 seals a target that is not the draw after its history"),
    "M45": ("SRC", "G40", "N7: Step 6 ignores --survivors-scored under survivor_source intersection"),
    "M46": ("WRAP", "G41", "B3/F8: consecutive_misses from previous diagnostics + the due grade "
                           "(old rule), not derived from the durable grades"),
    # ---- fix 2 (2026-11-28, s11g): B4, B5, attack-2 n1 and n2 ----
    "M47": ("C13SRC", "G42", "B4: Chapter 13 --dry-run grades with writing on (old behaviour)"),
    "M48": ("PCSRC", "G42", "B4: grade_sealed_ledger ignores write=False"),
    "M49": ("PCSRC", "G43", "B5: the old 'exact' shortcut (direct successor skips the publication records)"),
    "M50": ("PCSRC", "G44", "n1: a torn last grade line stops grading (raises, as before)"),
    "M51": ("PCSRC", "G44", "n1: the torn line is not closed, so the next grade is glued onto it"),
    "M52": ("PCSRC", "G44", "n1: every bad grade line is skipped (a hand edit is no longer refused)"),
    "M53": ("PCSRC", "G45", "n2: no hash guard on (arm, date, session): a list date stops all grading"),
    "M54": ("PCSRC", "G45", "n2: no guard on dataset_sha256: a list there stops all grading"),
    # ---- fix 3 (2026-11-28, s11h): unbound _get_survivor_skip(None, ...) ----
    "M55": ("PGSRC", "G46", "W2 check reads self.config unguarded: self=None raises AttributeError"),
    # ---- fix 4 (2026-11-29, s11i): Beta X-GRADING-LINK R1, F1-F8 ----
    "M56": ("PCSRC", "G47", "F1: the seal time is generated_at_utc (build time), receipt ignored"),
    "M57": ("PCSRC", "G48", "F1: the outcome-known time is not compared (release time only)"),
    "M58": ("PCSRC", "G49", "F1: the seal is compared at grading time (a valid early seal never counts)"),
    "M59": ("PCSRC", "G50", "F2: the unterminated last ledger line is read as a line"),
    "M60": ("PCSRC", "G50", "F2: the sealer does not close a torn tail (the retry is glued onto it)"),
    "M61": ("PCSRC", "G50", "F2: a torn tail is closed with a bare newline (the torn line becomes valid)"),
    "M62": ("PCSRC", "G50", "F2: the first decision in the grade file is not pinned (repair moves it)"),
    "M63": ("PCSRC", "G51", "F3: the grade-file lock is a no-op"),
    "M64": ("C13MEM", "G52", "F4: the counted summary pools every arm"),
    "M65": ("ORSRC", "G53", "F5: a sealed cycle still writes the S140b rank score back"),
    "M66": ("ORSRC", "G53", "F5: triggers run on an unavailable sealed grade"),
    "M67": ("SRC", "G54", "F6: Step 6 does not check the scored rows against the model sidecar"),
    "M68": ("SRC", "G55", "F7: required paths checked on the raw flag, before the config is read"),
    "M69": ("PCSRC", "G56", "F8: the streak counts only the latest counted draw"),
    # ---- fix 5 (2026-11-29, s11l): attack 3 B1, B2 ----
    "M70": ("PCSRC", "G57", "B1: a whole grade cut before its newline is not ended (the next grade is glued on)"),
    "M71": ("PCSRC", "G57", "B1: the whole cut grade is ended with the torn closer (the grade line turns bad)"),
    "M72": ("PCSRC", "G57", "B1: the reader treats a whole cut grade as torn (the grade and its pin are dropped)"),
    "M73": ("SRC", "G58", "B2: Step 6 does not bind the scored rows to the model's training input"),
    "M74": ("SRC", "G58", "B2: training_input checked on the row count only (file sha256 ignored)"),
    "M75": ("SRC", "G58", "B2: today's sidecar: survivor_source.survivor_count not compared"),
    "M76": ("SRC", "G58", "B2: a sidecar that records no training input is accepted"),
    "M77": ("MPOSRC", "G59", "B2: Step 5 does not record data_context.training_input when asked"),
    "M78": ("MPOSRC", "G59", "B2: compare-models does not pass the switch to its children"),
    "M79": ("MPOSRC", "G59", "fix 6: Step 5's default is off again (no switch writes no training_input)"),
    # ---- fix 6 (2026-11-29, s17c): attack-5 X1, owner ruling default on ----
    "M80": ("PCSRC", "G60", "X1: the reader keeps fix 2's rule (only an open last line is torn)"),
    "M81": ("PCSRC", "G60", "X1: the closer names only the first torn line (a cut marker stays unnamed)"),
    "M82": ("PCSRC", "G60", "X1: the reader takes every unnamed bad line as torn, grades after it too"),
    "M83": ("MPOSRC", "G61", "default on: the sidecar also loses data_context.survivor_source"),
    "M84": ("MPOSRC", "G62", "default on: Step 5's default is off again (the rescored file seals)"),
    "M85": ("SRC", "G62", "default on: Step 6 ignores data_context.training_input (count only)"),
}

# PGSRC mutants: prediction_generator run in memory from its source with one line weakened
PG_SRC_PATCHES = {
    "M55": ("        _cfg = getattr(self, 'config', None)\n"
            "        if getattr(_cfg, 'survivor_source', 'intersection') == 'scored':\n",
            "        if getattr(self.config, 'survivor_source', 'intersection') == 'scored':\n"),
}

# PCSRC / C13SRC mutants: pool_contract / chapter_13_diagnostics run from their source with one
# line weakened (kept in memory, or written as .src for a subprocess; never .py)
PC_SRC_PATCHES = {
    "M48": ("        if write:\n            if torn is not None:", "        if True:\n            if torn is not None:"),
    "M49": ("        state, why, extra = _frozen_by_publications(tkey, seal_t, pub, identity, publications)\n",
            "        state, why, extra = ((None, None, {}) if _ident(identity, 'predecessor_sha256') == "
            "record['dataset_sha256'] else _frozen_by_publications(tkey, seal_t, pub, identity, publications))\n"),
    "M50": ("        if not later:\n", "        if False:\n"),     # fix 6: re-anchored (the torn branch)
    "M51": ("            _close_torn_line(grades_path, torn, stamp)\n", "            pass\n"),
    "M52": ('        raise ValueError(f"{path} line {n}: bad JSON ({e}); the grade file is append-only "\n',
            '        continue\n        raise ValueError(f"{path} line {n}: bad JSON ({e}); the grade file is append-only "\n'),
    "M53": ("    try:\n        hash(key)\n    except TypeError:\n        return None\n    return key\n",
            "    return key\n"),
    "M54": ("        dsha = dsha if isinstance(dsha, str) else None   # fix 2: never a dict key if unhashable\n",
            "        pass\n"),
    # fix 4
    "M56": ("        sealed = parse_utc(sealed_utc) if sealed_utc is not None else None\n",
            "        sealed = gen\n"),
    "M57": ("        if seal_t >= known_t:\n", "        if False:\n"),
    "M58": ("        seal_t = max(sealed, gen)\n", "        seal_t = parse_utc(utc_now_z())\n"),
    "M59": ("        if tail is not None and lineno == tail[0]:\n", "        if False:\n"),
    "M60": ("        close_open_tail(lp)\n        n0 = _count_lines(lp)\n", "        n0 = _count_lines(lp)\n"),
    "M61": ('TORN_CLOSER = b"#TORN-TAIL-CLOSED\\n"', 'TORN_CLOSER = b"\\n"'),
    "M62": ('                pinned.setdefault(k, g["ledger_line"])\n', "                pass\n"),
    "M63": ("        fcntl.flock(fd, fcntl.LOCK_EX)\n", "        pass\n"),
    "M69": ("        streak += 1\n", "        streak = 1\n"),
    # fix 5
    "M70": ("                tail_closed = _end_whole_grade_tail(grades_path)\n",
            "                tail_closed = None\n"),
    "M71": ('    with open(p, "ab") as f:\n        f.write(b"\\n")\n        f.flush()\n        os.fsync(f.fileno())\n'
            '    return raw.count(b"\\n") + 1\n',
            '    with open(p, "ab") as f:\n        f.write(TORN_CLOSER)\n        f.flush()\n        os.fsync(f.fileno())\n'
            '    return raw.count(b"\\n") + 1\n'),
    "M72": ('    tail_open = not raw.endswith(b"\\n")\n    if not tail_open:\n        lines = lines[:-1]\n',
            '    tail_open = not raw.endswith(b"\\n")\n    if not tail_open:\n        lines = lines[:-1]\n'
            '    elif lines and lines[-1].rstrip().endswith(b"}"):\n        lines[-1] = lines[-1] + b"~"\n'),
    # fix 6
    "M80": ("        if not later:\n", "        if not later and n == len(lines) and tail_open:\n"),
    "M81": ('    for t in [torn] + list(torn.get("more") or ()):\n', "    for t in [torn]:\n"),
    "M82": ("        later = [m for m, o in parsed if m > n and not is_marker(o)]\n", "        later = []\n"),
}
# fix 4: C13MEM mutants: chapter_13_diagnostics run in memory from its source with one line
# weakened; ORSRC: the same for chapter_13_orchestrator (never written as .py)
C13_MEM_PATCHES = {
    "M64": ('        "summary_current": PC.summarize(primary_grades),\n',
            '        "summary_current": PC.summarize(out["current"]),\n'),
}
ORC_MEM_PATCHES = {
    "M65": ("            if _sealed_cycle:\n", "            if False:\n"),
    "M66": ('            if _sealed_cycle and not _sg.get("counted_due_new"):\n', "            if False:\n"),
}
C13_SRC_PATCHES = {
    "M47": ("                write_grades=not args.dry_run)),", "                write_grades=True)),"),
}


def pc_source():
    """pool_contract source text, with the PCSRC mutant applied (fix 2)."""
    src = POOL_CONTRACT_PATH.read_text()
    if MUTANT in PC_SRC_PATCHES:
        old, new = PC_SRC_PATCHES[MUTANT]
        if old in src:
            _mut(MUTANT)
            src = src.replace(old, new)
    return src

# SRC mutants: Step 6 is run from its source with one line weakened (written as .src, never .py)
SRC_PATCHES = {
    # fix 4
    "M67": ("    if config.survivor_source == 'scored':  # [grading fix 4, F6] refuse before any work\n",
            "    if False:\n"),
    "M68": ("    _src_hint = args.survivor_source or _peek_config_survivor_source(args.config)\n",
            "    _src_hint = args.survivor_source\n"),
    "M44": ("        if (args.target_date, args.target_session) != _want:\n",
            "        if False:\n"),
    "M45": ("    if config.survivor_source == 'intersection' and args.survivors_scored:  # fix 1 (N7)\n",
            "    if False:\n"),
    # fix 5
    # Strict mode passes the consumed digest to the same training-input binding.
    "M73": ("    binding = (_w2_training_input_binding(len(rows), dc, scored_path) if scored_sha256 is None\n"
            "               else _w2_training_input_binding(len(rows), dc, scored_path, "
            "scored_sha256=scored_sha256))\n", "    binding = None\n"),
    "M74": ('        if fsha != ti["file_sha256"] or n_rows != ti["rows"]:\n',
            '        if n_rows != ti["rows"]:\n'),
    "M75": ("    if cnt != n_rows:\n", "    if False:\n"),
    "M76": ('        raise ValueError("model sidecar data_context records neither training_input nor "\n',
            '        return {"binding": None}\n'
            '        raise ValueError("model sidecar data_context records neither training_input nor "\n'),
    # fix 6
    "M85": ('    ti = dc.get("training_input")\n', "    ti = None\n"),
}
# fix 5: MPOSRC mutants: Step 5's CLI run from its source with one line weakened (.src, never .py)
MPO_SRC_PATCHES = {
    "M77": ("    if getattr(args, 'record_training_input', 'on') == 'on':\n        from utils.training_input",
            "    if False:\n        from utils.training_input"),
    # fix 6: the parent's value (on or off) is passed to each child
    "M78": ('            cmd.extend(["--record-training-input", args_dict["record_training_input"]])\n',
            "            pass\n"),
    # fix 6: default on (owner ruling 2026-11-29 21:00); the mutant puts back fix 5's default off
    "M79": ("    parser.add_argument('--record-training-input', choices=['off', 'on'], default='on',\n",
            "    parser.add_argument('--record-training-input', choices=['off', 'on'], default='off',\n"),
    "M83": ("        optimizer.data_context['training_input'] = record_for_file(args.survivors, len(optimizer.X))\n",
            "        optimizer.data_context['training_input'] = record_for_file(args.survivors, len(optimizer.X))\n"
            "        optimizer.data_context.pop('survivor_source', None)\n"),
    "M84": ("    parser.add_argument('--record-training-input', choices=['off', 'on'], default='on',\n",
            "    parser.add_argument('--record-training-input', choices=['off', 'on'], default='off',\n"),
}


def _mut(name):
    if MUTANT == name:
        MUT_HITS["n"] += 1
        return True
    return False


def _apply_pc_fix1_mutants(mod):
    """fix 1 mutants: weaker versions of the module's own functions (looked up as globals by
    grade_record, grade_ledger and grade_sealed_ledger, so Chapter 13 sees them too)."""
    if MUTANT in ("M36", "M37", "M38", "M40"):
        real_one = mod._grade_one

        def one(record, gidx, identity, prod_rows, cache, mode, publications=None, *rest):
            if MUTANT in ("M36", "M37") and isinstance(record, dict) and \
                    mod._ident(identity, "predecessor_sha256") != record.get("dataset_sha256"):
                _mut(MUTANT)
                identity = dict(sha256=mod._ident(identity, "sha256"),
                                version_id=mod._ident(identity, "version_id"),
                                published_utc=mod._ident(identity, "published_utc"),
                                predecessor_sha256=record.get("dataset_sha256"))
            if MUTANT == "M38" and isinstance(prod_rows, list) and isinstance(record, dict) and \
                    isinstance(record.get("data_cutoff_index"), int) and \
                    len(prod_rows) > record["data_cutoff_index"]:
                _mut("M38")
                prod_rows = prod_rows[:record["data_cutoff_index"]]
            g = real_one(record, gidx, identity, prod_rows, cache, mode, publications, *rest)
            if MUTANT == "M40" and g.get("state") == mod.ERROR_SEAL_UNPROVEN and \
                    "published_utc" in (g.get("reason") or "") and "no usable" in g["reason"]:
                _mut("M40")
                g["state"] = mod.ERROR_NOT_FROZEN
            return g

        mod._grade_one = one
    if MUTANT in ("M41", "M42", "M43"):
        real_tf = mod._target_follows

        def tf(prod_keys, prod_last, tkey, gidx):
            why = real_tf(prod_keys, prod_last, tkey, gidx)
            if why is None:
                return None
            if MUTANT == "M42":
                if prod_last is not None and mod.time_order_key(prod_last) >= mod.time_order_key(tkey):
                    return why
            _mut(MUTANT)
            return None

        mod._target_follows = tf
    if MUTANT == "M39":
        real_info = mod.Publications.info

        def info(self, entry):
            i = real_info(self, entry)
            if "error" in i:
                _mut("M39")
                return {"sha256": None, "keys": frozenset()}
            return i

        mod.Publications.info = info


def _apply_pc_mutants(mod):
    _apply_pc_fix1_mutants(mod)
    if not MUTANT or MUTANT not in MUTANTS or MUTANTS[MUTANT][0] != "WRAP":
        return
    real = mod.grade_record

    def setst(g, s):
        if "state" in g:
            g["state"] = s
        else:
            g["grade_state"] = s
        return g

    def wrapped(record, grading_rows, ident, producer_rows, *a, **kw):
        r, gr, pr = record, grading_rows, producer_rows
        if MUTANT == "M04" and isinstance(r, dict) and isinstance(r.get("pool"), list) and \
                any(isinstance(v, int) and not isinstance(v, bool) and not 0 <= v <= 999 for v in r["pool"]):
            _mut("M04")
            r = dict(r, pool=[v % 1000 if isinstance(v, int) else v for v in r["pool"]])
            r["pool_sha256"] = G.pool_sha256(r["pool"])
            r = seal(r)
        if MUTANT == "M05" and isinstance(r, dict) and isinstance(r.get("pool"), list):
            r2 = seal(dict(r, pool_sha256=G.pool_sha256(r["pool"])))
            if r2 != r:
                _mut("M05")
            r = r2
        if MUTANT == "M06" and isinstance(pr, list) and isinstance(r, dict):
            n = r.get("data_cutoff_index", len(pr))
            if pr != gr[:n]:
                _mut("M06")
                pr = [dict(x) for x in gr[:n]]
        if MUTANT == "M07" and isinstance(pr, list) and isinstance(r, dict):
            t = (r["target"]["date"], r["target"]["session"])
            if any((x["date"], x["session"]) == t for x in pr):
                _mut("M07")
                pr = [x for x in pr if (x["date"], x["session"]) != t]
                r = seal(dict(r, data_cutoff_index=len(pr)))
        if MUTANT == "M08" and isinstance(r, dict) and r.get("generated_at_utc", "") >= str(
                (ident or {}).get("published_utc", "~")):
            _mut("M08")
            r = seal(dict(r, generated_at_utc="1999-01-01T00:00:00.000000Z"))
            if "sealed_utc" in kw:        # fix 4 (F1): the seal time is the one compared now
                kw["sealed_utc"] = "1999-01-01T00:00:00.000000Z"
        if MUTANT == "M09" and isinstance(r, dict):
            ci = r["target"]["combined_index"]
            if ci < len(gr) and (gr[ci]["date"], gr[ci]["session"]) != (r["target"]["date"], r["target"]["session"]):
                _mut("M09")
                r = seal(dict(r, target=dict(r["target"], date=gr[ci]["date"], session=gr[ci]["session"])))
        if MUTANT == "M29" and pr is None:
            _mut("M29")
            pr = [dict(x) for x in gr[:r.get("data_cutoff_index", 0)]] if isinstance(r, dict) else pr
        g = real(r, gr, ident, pr, *a, **kw)
        s = st(g)
        if MUTANT == "M35" and isinstance(r, dict) and s not in ("GRADED_HIT", "GRADED_MISS") and any(
                (x.get("date"), x.get("session")) == (r["target"]["date"], r["target"]["session"])
                and not (isinstance(x.get("draw"), int) and not isinstance(x.get("draw"), bool)) for x in gr):
            _mut("M35")
            setst(g, "GRADED_MISS")
        if MUTANT == "M01" and s == "PENDING":
            _mut("M01")
            setst(g, "GRADED_MISS")
        if MUTANT == "M02" and s == "ABSTAINED":
            _mut("M02")
            setst(g, "GRADED_MISS")
        if MUTANT == "M03" and s in ("GRADED_HIT", "GRADED_MISS") and isinstance(r.get("pool"), list):
            if len(r["pool"]) != len(set(r["pool"])):
                _mut("M03")
            g["baseline_p"] = len(r["pool"]) / 1000
            g["k_distinct"] = len(r["pool"])
        if MUTANT in ("M10", "M11", "M12", "M31") and s in ("GRADED_HIT", "GRADED_MISS"):
            out = {(x["date"], x["session"]): x["draw"] for x in gr}.get(
                (r["target"]["date"], r["target"]["session"]))
            pool = r["pool"]
            if MUTANT == "M10" and out == 0:
                _mut("M10")
                setst(g, "GRADED_MISS")
                g["membership_hit"] = False
            if MUTANT in ("M11", "M31") and s == "GRADED_MISS" and any(abs(v - out) <= 1 for v in pool):
                _mut(MUTANT)
                setst(g, "GRADED_HIT")
                g["membership_hit"] = True
            if MUTANT == "M12":
                h = out in set(pool[:-1])
                if h != (s == "GRADED_HIT"):
                    _mut("M12")
                setst(g, "GRADED_HIT" if h else "GRADED_MISS")
                g["membership_hit"] = h
        return g

    mod.grade_record = wrapped


def _apply_c13_mutants(mod):
    if MUTANT in ("M13", "M14", "M15", "M30", "M32", "M33", "M34"):
        real = mod.generate_diagnostics

        def wrapped(*a, **kw):
            ledger = Path("predictions/sealed_pools.jsonl")
            grades = Path("predictions/pool_grades.jsonl")
            before = grades.read_bytes() if grades.is_file() else b""
            saved = None
            if MUTANT == "M13" and ledger.is_file() and kw.get("pool_source") == "sealed":
                _mut("M13")
                saved = ledger.read_bytes()
                ledger.write_bytes(b"".join(reversed(saved.splitlines(keepends=True))))
            if MUTANT == "M30" and ledger.is_file() and kw.get("pool_source") == "sealed":
                saved = ledger.read_bytes()
                lines, seen, out = saved.splitlines(keepends=True), {}, []
                for ln in lines:          # give each later same-arm same-target line its own arm
                    try:
                        o = json.loads(ln)
                        k = (o["arm_id"], o["target"]["date"], o["target"]["session"])
                        if k in seen:
                            _mut("M30")
                            o = seal(dict(o, arm_id=o["arm_id"] + f"_dup{seen[k]}"))
                            ln = (json.dumps(o) + "\n").encode()
                        seen[k] = seen.get(k, 0) + 1
                    except Exception:
                        pass
                    out.append(ln)
                ledger.write_bytes(b"".join(out))
            try:
                res = real(*a, **kw)
            finally:
                if saved is not None:
                    ledger.write_bytes(saved)
            if MUTANT == "M14" and grades.is_file():
                after = grades.read_bytes()
                new = after[len(before):]
                if new or before:
                    _mut("M14")
                    grades.write_bytes(after + (new or before))
            if MUTANT in ("M32", "M33") and grades.is_file():
                want = "PENDING" if MUTANT == "M32" else "ERROR_MALFORMED"
                lines = grades.read_text().splitlines()
                new = []
                for ln in lines:
                    o = json.loads(ln)
                    if st(o) == want:
                        _mut(MUTANT)
                        o["state" if "state" in o else "grade_state"] = "GRADED_MISS"
                    new.append(json.dumps(o))
                grades.write_text("".join(x + "\n" for x in new))
            if MUTANT == "M34" and isinstance(res, dict) and "grade_state" in res.get("prediction_validation", {}):
                _mut("M34")
                res["prediction_validation"].pop("grade_state")
            if MUTANT == "M15" and isinstance(res, dict):
                pv = res.get("prediction_validation", {})
                if pv.get("grade_state") == "ERROR_MISSING":
                    _mut("M15")
                    pv["grade_state"] = "GRADED_MISS"
            return res

        mod.generate_diagnostics = wrapped
    if MUTANT == "M46":
        real_h46 = mod.compute_pipeline_health

        def wrapped_h46(pv, survivors, previous=None, *a, **kw):
            # fix 4: the old B3 mutant (grade_new dropped) is moot once the streak is derived;
            # M46 now drops the derived streak, so the old previous + due-grade rule runs
            if isinstance(pv, dict) and "sealed_consecutive_misses" in pv:
                _mut("M46")
                pv = {k: v for k, v in pv.items()
                      if k not in ("sealed_consecutive_misses", "sealed_counted_hit_rate")}
            return real_h46(pv, survivors, previous, *a, **kw)

        mod.compute_pipeline_health = wrapped_h46
    if MUTANT == "M16":
        real_h = mod.compute_pipeline_health

        def wrapped_h(pv, survivors, previous=None, *a, **kw):
            out = real_h(pv, survivors, previous, *a, **kw)
            if previous and pv.get("exact_hits", 0) == 0:
                _mut("M16")
                out["consecutive_misses"] = previous.get("pipeline_health", {}).get("consecutive_misses", 0) + 1
            return out

        mod.compute_pipeline_health = wrapped_h


# ============================================================== GATES: pool_contract ======
def _gv2():
    return identity(V2, "v2", file_sha(V1))      # fix 1: as published, v2 follows v1


def test_G01_pending():
    """A target not yet in the grading version is PENDING, not a miss (plan §3.2)."""
    tgt = dkey(202, "evening")                        # not in v2
    r = make_record(tgt, 399, incl(5), V1)
    g = grade(r, V2, _gv2(), V1)
    check(st(g) == "PENDING", "G01", f"state {st(g)}")
    check(not g.get("membership_hit"), "G01", "a pending grade carries no hit")
    tgt2 = dkey(230, "midday")
    g2 = grade(make_record(tgt2, 399, excl(5), V1), V2, _gv2(), V1)
    check(st(g2) == "PENDING", "G01", f"far target: state {st(g2)}")
    return {"states": [st(g), st(g2)]}


def test_G02_abstained():
    """abstain: true is ABSTAINED (signal gate, empty pool), never a miss."""
    tgt = dkey(201, "midday")
    out = []
    for reason in ("signal_gate", "empty_pool"):
        r = make_record(tgt, 399, [], V1, abstain=True, reason=reason)
        g = grade(r, V2, _gv2(), V1)
        check(st(g) == "ABSTAINED", "G02", f"{reason}: state {st(g)}")
        out.append(st(g))
    return {"states": out}


def test_G03_hit_rule():
    """Distinct k, one membership hit per draw, baseline k_distinct/1000 (WP-3; grader R4-R6)."""
    tgt = dkey(200, "midday")
    yy = y(tgt)
    other = [(yy + 1) % 1000, (yy + 2) % 1000]
    H = hist_before(tgt)          # fix 1 (B2): history ends right before the target
    g = grade(rec_next(tgt, [yy, yy, yy] + other), V2, _gv2(), H)
    check(st(g) == "GRADED_HIT", "G03", f"repeats: state {st(g)}")
    check(g.get("k_distinct") == 3, "G03", f"k_distinct {g.get('k_distinct')} (want 3)")
    check(abs(float(g.get("baseline_p")) - 0.003) < 1e-12, "G03", f"baseline_p {g.get('baseline_p')}")
    check(g.get("membership_hit") in (1, True), "G03", "membership_hit must be 1/True")
    g2 = grade(rec_next(tgt, excl(yy, 20) + excl(yy, 20)), V2, _gv2(), H)
    check(st(g2) == "GRADED_MISS", "G03", f"miss: state {st(g2)}")
    check(g2.get("k_distinct") == 20 and abs(float(g2["baseline_p"]) - 0.02) < 1e-12, "G03",
          f"doubled pool: k_distinct {g2.get('k_distinct')} baseline {g2.get('baseline_p')}")
    check(g2.get("membership_hit") in (0, False), "G03", "membership_hit must be 0/False")
    return {"hit": st(g), "miss": st(g2)}


def test_G04_value_errors():
    """A pool value that is not an int in [0, 999] is ERROR_VALUE (grader R4, R6)."""
    tgt = dkey(200, "midday")
    out = {}
    for name, bad in (("1000", 1000), ("-1", -1), ("str", "5"), ("bool", True), ("float", 3.0),
                      ("null", None)):
        r = make_record(tgt, 399, incl(y(tgt), 5) + [bad], V1)
        g = grade(r, V2, _gv2(), V1)
        check(st(g) == "ERROR_VALUE", "G04", f"value {name}: state {st(g)}")
        out[name] = st(g)
    # parity with the grader's own validator on the same values
    for bad in (1000, -1, "5", True, 3.0):
        try:
            G.validate_pool_values([1, bad], 1000, "x")
            raise AssertionError("[G04] grader accepted a bad value; fixture wrong")
        except G.GraderError:
            pass
    return out


def test_G05_malformed():
    """Bad record_sha256, bad pool_sha256, wrong schema, no target: ERROR_MALFORMED."""
    tgt = dkey(200, "midday")
    H = hist_before(tgt)          # fix 1 (B2): history ends right before the target
    good = rec_next(tgt, incl(y(tgt)))
    out = {}
    tampered = dict(good, pool=excl(y(tgt)))                       # sha no longer matches
    out["record_sha"] = st(grade(tampered, V2, _gv2(), H))
    bad_pool_sha = seal(dict(good, pool_sha256="0" * 64))          # record sha re-made
    out["pool_sha"] = st(grade(bad_pool_sha, V2, _gv2(), H))
    out["schema"] = st(grade(seal(dict(good, schema="tfm.e2e.pool.v0")), V2, _gv2(), H))
    nt = {k: v for k, v in good.items() if k != "target"}
    out["no_target"] = st(grade(seal(nt), V2, _gv2(), H))
    for k, s in out.items():
        check(s == "ERROR_MALFORMED", "G05", f"{k}: state {s}")
    check(st(grade(good, V2, _gv2(), H)) == "GRADED_HIT", "G05", "the untampered record must grade")
    return out


def test_G06_stale_values():
    """Producer rows not inside the grading version key for key, value for value: ERROR_STALE."""
    tgt = dkey(200, "midday")          # not in v2[:399] either, so an index-prefix reading would pass
    out = {}
    changed = [dict(r) for r in V1]
    changed[50]["draw"] = (changed[50]["draw"] + 7) % 1000
    r = make_record(tgt, 399, incl(y(tgt)), changed)
    out["value_changed"] = st(grade(r, V2, _gv2(), changed))
    extra = V1 + [{"date": dkey(240, "midday")[0], "session": "midday", "draw": 1}]
    r2 = make_record(tgt, 400, incl(y(tgt)), extra)
    out["key_not_in_grading"] = st(grade(r2, V2, _gv2(), extra))
    for k, s in out.items():
        check(s == "ERROR_STALE", "G06", f"{k}: state {s}")
    return out


def test_G07_stale_target_in_history():
    """The producer history already held the target: not a forecast, ERROR_STALE."""
    tgt = dkey(199, "midday")                         # in v1
    r = make_record(tgt, 399, incl(y(tgt)), V1)
    s = st(grade(r, V2, _gv2(), V1))
    check(s == "ERROR_STALE", "G07", f"state {s}")
    return {"state": s}


def test_G08_not_frozen():
    """generated_at_utc >= published_utc of the first version holding the target: ERROR_NOT_FROZEN."""
    tgt = dkey(199, "evening")
    out = {}
    for name, ts in (("after", "2000-07-23T13:00:00.000000Z"), ("equal", PUB["v2"])):
        r = make_record(tgt, 399, incl(y(tgt)), V1, generated_at=ts)
        out[name] = st(grade(r, V2, _gv2(), V1))
        check(out[name] == "ERROR_NOT_FROZEN", "G08", f"{name}: state {out[name]}")
    r = make_record(tgt, 399, incl(y(tgt)), V1, generated_at=GEN_OK)
    out["before"] = st(grade(r, V2, _gv2(), V1))
    check(out["before"] == "GRADED_HIT", "G08", f"before: state {out['before']}")
    return out


def test_G09_index_shift():
    """Evening before midday: a pool sealed on v1 for (199 evening) at index 399 is graded by
    key on v2, where that index now holds (199 midday). Not stale, and the right outcome."""
    ev, md = dkey(199, "evening"), dkey(199, "midday")
    check(y(ev) != y(md), "FIX", "fixture: the two draws must differ")
    out = {}
    pool_e = [y(ev)] + [v for v in excl(y(md), 12) if v != y(ev)][:10]
    check(y(md) not in set(pool_e), "FIX", "fixture: pool must not hold the index row's draw")
    r_hit = make_record(ev, 399, pool_e, V1)
    out["hit"] = st(grade(r_hit, V2, _gv2(), V1))
    check(out["hit"] == "GRADED_HIT", "G09", f"key lookup: state {out['hit']} (index 399 now holds 199 midday)")
    pool_m = [y(md)] + [v for v in excl(y(ev), 12) if v != y(md)][:10]
    check(y(ev) not in set(pool_m), "FIX", "fixture")
    r_miss = make_record(ev, 399, pool_m, V1)
    out["miss"] = st(grade(r_miss, V2, _gv2(), V1))
    check(out["miss"] == "GRADED_MISS", "G09", f"pool holds only the index row's draw: state {out['miss']}")
    # a pool sealed on v0 for (199 midday) at index 398, which is 399 on v2
    pool_v0 = [y(md)] + [v for v in excl(y(ev), 12) if v != y(md)][:10]
    r0 = make_record(md, 398, pool_v0, V0, generated_at=GEN_OK_V0)
    out["v0_midday"] = st(grade(r0, V2, _gv2(), V0))
    check(out["v0_midday"] == "GRADED_HIT", "G09", f"v0 pool for 199 midday: state {out['v0_midday']}")
    return out


def test_G10_zero_outcome():
    """Draw 000 is a valid value and a valid outcome (grader R5)."""
    tgt = dkey(200, "evening")
    check(y(tgt) == 0, "FIX", "fixture: 000 at (200 evening)")
    H = hist_before(tgt)          # fix 1 (B2): history ends right before the target
    g = grade(rec_next(tgt, [0, 17, 42]), V2, _gv2(), H)
    check(st(g) == "GRADED_HIT", "G10", f"000 in pool: state {st(g)}")
    g2 = grade(rec_next(tgt, [17, 42]), V2, _gv2(), H)
    check(st(g2) == "GRADED_MISS", "G10", f"000 not in pool: state {st(g2)}")
    return {"in": st(g), "out": st(g2)}


def _replay_set(n_rows=2400, t0=400, seed=11):
    """One fixed dataset (replay): row order fixed, producer rows = rows[:t]."""
    rng = np.random.default_rng(seed)
    keys = pairs(0, n_rows // 2)
    rows = [{"date": d, "session": s, "draw": int(rng.integers(0, 1000))} for (d, s) in keys]
    return rows, t0


def test_G11_chance_control():
    """Uniform random pools: hits within 4 SE of the sum of k_distinct/1000 (grader :235).
    Known-count fixture: exact."""
    rows, t0 = _replay_set()
    ident = {"sha256": file_sha(rows), "version_id": "replay", "published_utc": "2100-01-01T00:00:00Z",
             "record_count": len(rows), "filename": "replay.json", "predecessor_sha256": None}
    rng = np.random.default_rng(20261128)
    hits, exp, var, n = 0, 0.0, 0.0, 0
    known_hits, known_want = 0, 0
    for t in range(t0, len(rows)):
        prod = rows[:t]
        key = (rows[t]["date"], rows[t]["session"])
        pool = [int(v) for v in rng.integers(0, 1000, 20)]
        g = grade(make_record(key, t, pool, prod, generated_at="2050-01-01T00:00:00Z",
                              producer_sha=ident["sha256"]), rows, ident, prod, mode="replay")
        check(st(g) in ("GRADED_HIT", "GRADED_MISS"), "G11", f"t={t}: state {st(g)}")
        p = len(set(pool)) / 1000
        hits += st(g) == "GRADED_HIT"
        exp += p
        var += p * (1 - p)
        n += 1
        if t % 4 == 0:        # known count on a quarter of the draws (keeps the run short)
            yy = rows[t]["draw"]
            want = (t // 4) % 2 == 0
            kp = incl(yy) if want else excl(yy)
            gk = grade(make_record(key, t, kp, prod, generated_at="2050-01-01T00:00:00Z",
                                    producer_sha=ident["sha256"]), rows, ident, prod, mode="replay")
            known_hits += st(gk) == "GRADED_HIT"
            known_want += want
    se = var ** 0.5
    check(abs(hits - exp) <= 4 * se, "G11", f"random pools: {hits} hits vs {exp:.2f} expected (SE {se:.2f})")
    check(known_hits == known_want, "G11", f"known count: {known_hits} != {known_want}")
    return {"draws": n, "hits": hits, "expected": round(exp, 2), "se": round(se, 2),
            "known": f"{known_hits}/{known_want}"}


def test_G12_parity_grader():
    """pool_contract vs e2e_grader.validate_pool_values + grade_draw on the same replay
    fixture: same hit and same distinct k per record, same totals."""
    rows, t0 = _replay_set(n_rows=800, t0=400, seed=12)
    ident = {"sha256": file_sha(rows), "version_id": "replay", "published_utc": "2100-01-01T00:00:00Z",
             "record_count": len(rows), "filename": "replay.json", "predecessor_sha256": None}
    rng = np.random.default_rng(5)
    tot_pc, tot_g, exp_pc, exp_g, n = 0, 0, 0.0, 0.0, 0
    for t in range(t0, len(rows)):
        yy = rows[t]["draw"]
        m = t % 5
        if m == 0:
            pool = excl(yy, 9) + [yy]                    # the outcome is the LAST value
        elif m == 1:
            pool = incl(yy, 4) * 3                       # repeats
        elif m == 2:
            pool = [0, 0] + excl(yy, 3)                  # 000 in the pool
        else:
            pool = [int(v) for v in rng.integers(0, 1000, 1 + t % 30)]
        prod = rows[:t]
        key = (rows[t]["date"], rows[t]["session"])
        g = grade(make_record(key, t, pool, prod, generated_at="2050-01-01T00:00:00Z",
                              producer_sha=ident["sha256"]), rows, ident, prod, mode="replay")
        distinct, _, _ = G.validate_pool_values(pool, 1000, "parity")
        hg = G.grade_draw(distinct, yy)
        hp = 1 if st(g) == "GRADED_HIT" else 0
        check(st(g) in ("GRADED_HIT", "GRADED_MISS"), "G12", f"t={t}: state {st(g)}")
        check(hp == hg, "G12", f"t={t}: pool_contract hit {hp} != grader {hg}")
        check(g.get("k_distinct") == len(distinct), "G12", f"t={t}: k_distinct {g.get('k_distinct')} != {len(distinct)}")
        tot_pc += hp
        tot_g += hg
        exp_pc += float(g.get("baseline_p"))
        exp_g += len(distinct) / 1000
        n += 1
    check(tot_pc == tot_g and abs(exp_pc - exp_g) < 1e-9, "G12", "totals differ")
    return {"records": n, "hits": tot_pc, "expected": round(exp_g, 3)}


def test_G34_target_row_without_value():
    """Stage A control N14: the grading row for the target has no usable draw value. That is an
    error, never a hit or a miss (the plan names no state for it; any ERROR_* passes)."""
    tgt = dkey(199, "evening")
    out = {}
    for name, bad in (("null", None), ("str", "436"), ("float", 4.5), ("range", 1436)):
        rows = [dict(x) for x in V2]
        i = next(j for j, x in enumerate(rows) if (x["date"], x["session"]) == tgt)
        rows[i]["draw"] = bad
        ident = dict(_gv2(), sha256=file_sha(rows))
        s = st(grade(make_record(tgt, 399, incl(y(tgt)), V1), rows, ident, V1))
        out[name] = s
        check(isinstance(s, str) and s.startswith("ERROR_"), "G34", f"draw {name}: state {s}")
    return out


def test_G28_producer_not_found():
    """The producer dataset cannot be found (producer_rows None): ERROR_STALE, not a grade."""
    tgt = dkey(200, "midday")
    s = st(grade(make_record(tgt, 399, incl(y(tgt)), V1), V2, _gv2(), None))
    check(s == "ERROR_STALE", "G28", f"state {s}")
    return {"state": s}


def test_G30_grader_reads_sealed_records():
    """Sealed records (H6's fields plus the identity fields) are read by the landed grader
    unchanged, and its counts equal pool_contract's on the same replay (plan §3.5)."""
    rows, t0 = _replay_set(n_rows=600, t0=400, seed=13)
    rows.sort(key=lambda r: (r["date"], r["session"] == "evening"))   # the grader counts record t for the draw at place t in time
    d = WORK / "g30"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    ds = d / "dataset.json"
    ds.write_text(json.dumps(rows))
    sha = G.sha256_file(ds)
    ident = {"sha256": sha, "version_id": "replay", "published_utc": "2100-01-01T00:00:00Z",
             "record_count": len(rows), "filename": "dataset.json", "predecessor_sha256": None}
    recs, hits_pc = [], 0
    for t in range(t0, len(rows)):
        yy = rows[t]["draw"]
        pool = incl(yy, 10) if t % 3 == 0 else excl(yy, 10)
        r = make_record((rows[t]["date"], rows[t]["session"]), t, pool, rows[:t], producer_sha=sha,
                        generated_at="2050-01-01T00:00:00Z")
        recs.append(r)
        hits_pc += st(grade(r, rows, ident, rows[:t], mode="replay")) == "GRADED_HIT"
    (d / "pools.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (d / "gb.json").write_text(json.dumps({"schema": G.SCHEMA_GRADE_BLOCK, "name": "g30", "start_index": t0,
                                           "end_index": len(rows), "sessions": ["evening", "midday"],
                                           "frequency_control_block": {"start_index": 0, "end_index": t0}}))
    (d / "arms.json").write_text(json.dumps({"schema": G.SCHEMA_ARMS, "arms": [
        {"arm_id": "step6_k20", "config_id": recs[0]["config_id"], "upstream_unseen_from_index": t0}]}))
    (d / "abst.json").write_text(json.dumps({"schema": G.SCHEMA_ABSTENTION, "allow_abstention": False,
                                             "allowed_reasons": None, "empty_pool": "error"}))
    # fix 4 (Beta R1 evidence: G30 failed with the work dir under /tmp): the pinned grader's own
    # read / resolve / membership path runs in process in every case, so the gate does not depend
    # on where WORK or TMPDIR is; the CLI (which writes an out-dir) runs only where R21 allows it
    # (never under /tmp, /dev/shm, /var/tmp). The grader is not changed.
    g_rows, g_sha = G.load_dataset(ds, sha, 1000)
    blk = G.parse_grade_block(json.loads((d / "gb.json").read_text()))
    arms = G.parse_arms(json.loads((d / "arms.json").read_text()))
    abst = G.parse_abstention(json.loads((d / "abst.json").read_text()))
    per_arm, _elig = G.resolve_records(G.read_pool_records(d / "pools.jsonl"), arms, blk, abst,
                                       g_rows, g_sha, {"draw_space": 1000,
                                                       "require_record_dataset_sha256": True,
                                                       "duplicate_policy": "error"})
    gh_inproc = sum(G.grade_draw(it["distinct"], g_rows[it["combined_index"]][2])
                    for it in per_arm["step6_k20"]["graded"])
    check(gh_inproc == hits_pc, "G30", f"grader (in process) hits {gh_inproc} != pool_contract {hits_pc}")
    out_dir = (d / "out").resolve()
    forbidden = next((pf for pf in G.FORBIDDEN_OUT_PREFIXES
                      if str(out_dir) == pf or str(out_dir).startswith(pf + "/")), None)
    if forbidden:
        return {"grader_cli": f"not run: out-dir under {forbidden} (grader R21)",
                "hits": gh_inproc, "in_process": True}
    argv = ["--pools", str(d / "pools.jsonl"), "--dataset", str(ds), "--dataset-sha256", sha,
            "--grade-block", str(d / "gb.json"), "--arms", str(d / "arms.json"),
            "--abstention", str(d / "abst.json"), "--out-dir", str(out_dir), "--control-reps", "20",
            "--workers", "1", "--no-provenance"]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        rc = G.main(argv)
    check(rc in (0, 3), "G30", f"grader refused sealed records: rc {rc}")
    summ = json.loads((out_dir / "summary.json").read_text())
    res = next(r for r in summ["results"] if r["arm_id"] == "step6_k20")
    gh = res["stats"]["hits"]
    check(gh == hits_pc, "G30", f"grader hits {gh} != pool_contract {hits_pc}")
    return {"grader_rc": rc, "hits": gh, "expected": round(res["stats"]["expected_hits"], 2),
            "in_process_hits": gh_inproc}


# ============================================================== GATES: Chapter 13 =========
def c13_dir(name, versions, records, lines=None, seal=True, known=True):
    """A Chapter 13 working dir: publication (version files + pointer to the last), ledger."""
    d = WORK / "c13" / name
    if d.exists():
        shutil.rmtree(d)
    (d / "predictions").mkdir(parents=True)
    prev = None
    published = set()
    for rows, tag in versions:
        prev = publish(d, rows, tag, prev)
        published.add(prev)
    for r in records or []:      # fix 1: unpublished producer histories, found by sha256
        sha = r.get("dataset_sha256")
        if sha in PRODUCERS and sha not in published:
            (d / f"producer-{sha[:12]}.json").write_bytes(json.dumps(PRODUCERS[sha]).encode())
    if records is not None or lines is not None:
        rec_lines = [json.dumps(r) for r in (records or [])]
        body = "".join(x + "\n" for x in rec_lines)
        body += "".join(lines or [])
        (d / "predictions" / "sealed_pools.jsonl").write_text(body)
        # fix 4 (F1): each fixture record reached disk when it was built: one receipt per record
        # line, durable_utc = its generated_at_utc (raw `lines` get none: they are not seals)
        if seal and rec_lines:
            write_receipts(d, [(i, x, r.get("generated_at_utc"))
                               for i, (x, r) in enumerate(zip(rec_lines, records), 1)])
    if known:
        # fix 4 (F1): every outcome known the moment its first version was published
        kn = {}
        for rows, tag in versions:
            for r in rows:
                k = (r["date"], r["session"])
                kn[k] = min(kn.get(k, PUB[tag]), PUB[tag])
        write_known(d, kn)
    return d


def write_receipts(d, items, name="sealed_pools.receipts.jsonl"):
    """fix 4 (F1): append seal receipts [(ledger line, line text, durable_utc)] for c13 dirs."""
    p = d / "predictions" / name
    with open(p, "a") as f:
        for ln, text, du in items:
            f.write(json.dumps({"schema": "tfm.e2e.pool_seal_receipt.v1", "ledger_line": ln,
                                "line_sha256": sha256_bytes(text.encode() if isinstance(text, str) else text),
                                "record_sha256": None, "durable_utc": du}) + "\n")


def write_known(d, known, name="outcome_known.jsonl"):
    """fix 4 (F1): append outcome-known lines {(date, session): known_utc} for c13 dirs."""
    p = d / "predictions" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        for (dd, ss), ku in sorted(known.items()):
            f.write(json.dumps({"schema": "tfm.e2e.outcome_known.v1", "date": dd, "session": ss,
                                "known_utc": ku}) + "\n")


def run_c13(d, pool_source="sealed", previous=None, save=True, **gkw):
    PC()        # fix 1: Chapter 13's 'import pool_contract' must get this (maybe mutated) module
    m = C13()
    cwd = os.getcwd()
    os.chdir(d)
    try:
        if previous is not None:
            Path(m.PREVIOUS_DIAGNOSTICS).write_text(json.dumps(previous))
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                diag = m.generate_diagnostics(pool_source=pool_source, **gkw)
            except TypeError as e:
                if "pool_source" in str(e):
                    raise Interface(f"generate_diagnostics(pool_source=...): {e}")
                raise
            if save:                  # fix 4 (F8): save=False = a crash after the grade write
                m.save_diagnostics(diag, archive=False)
    finally:
        os.chdir(cwd)
    gp = d / "predictions" / "pool_grades.jsonl"
    grades = []
    for x in (gp.read_bytes().split(b"\n") if gp.is_file() else []):
        try:
            o = json.loads(x)
        except ValueError:
            continue                  # fix 2 (G44): a torn line kept in the file is not a grade
        if o.get("schema") != "tfm.e2e.pool_grade_torn.v1":
            grades.append(o)
    return diag, grades, (gp.read_bytes() if gp.is_file() else b"")


def grades_for(grades, rec):
    return [g for g in grades if g.get("record_sha256") == rec["record_sha256"]]


def _release_records():
    ev, md = dkey(199, "evening"), dkey(199, "midday")
    A = make_record(ev, 399, [y(ev)] + [v for v in excl(y(md), 12) if v != y(ev)][:10], V1)   # index shift, hit
    # fix 1 (B2): B, E1, E2, F were sealed on V1 (last draw 199 midday) for targets that do not
    # follow it (199 evening lies between); each is now sealed on the history ending right
    # before its target, which Step 6 would have written
    B = rec_next(dkey(200, "midday"), excl(y(dkey(200, "midday"))))                            # miss
    C = make_record(dkey(202, "evening"), 399, incl(3), V1)                                    # pending
    D = make_record(dkey(201, "midday"), 399, [], V1, abstain=True, reason="signal_gate")      # abstained
    E1 = rec_next(dkey(201, "evening"), incl(y(dkey(201, "evening"))),
                  generated_at="2000-07-20T10:00:00.000000Z")                                  # earliest: hit
    E2 = rec_next(dkey(201, "evening"), excl(y(dkey(201, "evening"))),
                  generated_at="2000-07-20T11:00:00.000000Z")                                  # later: superseded
    F = rec_next(dkey(201, "evening"), excl(y(dkey(201, "evening"))), arm="step6_k10",
                 generated_at="2000-07-20T11:30:00.000000Z")                                   # other arm: graded
    return dict(A=A, B=B, C=C, D=D, E1=E1, E2=E2, F=F)


def test_G13_earliest_rule():
    """Two sealed pools for one (arm, target): the earliest is graded, the later is SUPERSEDED
    (owner ruling 2026-11-28 (2)). Another arm for the same target is graded on its own."""
    R = _release_records()
    d = c13_dir("g13", [(V1, "v1"), (V2, "v2")], [R["E1"], R["E2"], R["F"]])
    _, grades, _ = run_c13(d)
    s = {k: [st(g) for g in grades_for(grades, R[k])] for k in ("E1", "E2", "F")}
    check(s["E1"] == ["GRADED_HIT"], "G13", f"earliest: {s['E1']}")
    check(s["E2"] == ["SUPERSEDED"], "G13", f"later: {s['E2']}")
    check(s["F"] == ["GRADED_MISS"], "G13", f"other arm: {s['F']}")
    return s


def test_G29_superseded_same_arm_only():
    """SUPERSEDED is decided per (arm_id, target): the same rule seen from the other side."""
    R = _release_records()
    d = c13_dir("g29", [(V1, "v1"), (V2, "v2")], [R["E1"], R["E2"]])
    _, grades, _ = run_c13(d)
    s2 = [st(g) for g in grades_for(grades, R["E2"])]
    check(s2 == ["SUPERSEDED"], "G29", f"later same-arm record: {s2}")
    return {"E2": s2}


def test_G14_release_and_idempotence():
    """A release of several back draws at once grades every record; running again on the same
    version adds nothing; one grade line per (record, grading version)."""
    R = _release_records()
    recs = [R[k] for k in ("A", "B", "C", "D", "E1", "E2", "F")]
    d = c13_dir("g14", [(V1, "v1"), (V2, "v2")], recs)
    _, g1, b1 = run_c13(d)
    want = {"A": "GRADED_HIT", "B": "GRADED_MISS", "C": "PENDING", "D": "ABSTAINED",
            "E1": "GRADED_HIT", "E2": "SUPERSEDED", "F": "GRADED_MISS"}
    got = {k: [st(g) for g in grades_for(g1, R[k])] for k in want}
    for k, w in want.items():
        check(got[k] == [w], "G14", f"record {k}: {got[k]} (want [{w}])")
    _, g2, b2 = run_c13(d)
    check(b2 == b1, "G14", f"second run changed pool_grades.jsonl ({len(b1)} -> {len(b2)} bytes)")
    def gkey(g):
        gs = g.get("grading_dataset_sha256", g.get("grading_sha256"))
        if g.get("record_sha256") is None:          # a set-level grade (ERROR_MISSING): by arm and target
            t = g.get("target") or {}
            return ("missing", g.get("arm_id"), t.get("date"), t.get("session"), gs)
        return (g.get("record_sha256"), gs)
    keys = [gkey(g) for g in g2]
    check(len(keys) == len(set(keys)), "G14", "a (record, grading version) key appears twice")
    return {"states": {k: v[0] if v else None for k, v in got.items()}, "lines": len(g2)}


def test_G31_pending_then_final():
    """Graded on v1 the target is PENDING; after v2 is published it gets its final grade; each
    later run on the same version adds nothing."""
    ev = dkey(199, "evening")
    r = make_record(ev, 399, incl(y(ev)), V1)
    d = c13_dir("g31", [(V1, "v1")], [r])
    _, ga, ba = run_c13(d)
    check([st(g) for g in grades_for(ga, r)] == ["PENDING"], "G31", f"on v1: {[st(g) for g in ga]}")
    _, _, ba2 = run_c13(d)
    check(ba2 == ba, "G31", "second run on v1 added lines")
    publish(d, V2, "v2", file_sha(V1))
    write_known(d, {k: PUB["v2"] for k in KEYS_V2 if k not in set(KEYS_V1)})   # fix 4 (F1)
    _, gb, bb = run_c13(d)
    sb = [st(g) for g in grades_for(gb, r)]
    check(sb == ["PENDING", "GRADED_HIT"], "G31", f"after v2: {sb}")
    _, _, bb2 = run_c13(d)
    check(bb2 == bb, "G31", "second run on v2 added lines")
    return {"states": sb}


def test_G15_missing_ledger():
    """Sealed mode with no ledger: ERROR_MISSING, not a miss (Ch13 audit B1: today a missing
    pool becomes an empty pool and a miss); consecutive_misses unchanged."""
    d = c13_dir("g15", [(V1, "v1"), (V2, "v2")], None)
    prev = {"pipeline_health": {"consecutive_misses": 4, "current_hit_rate": 0.0, "survivor_count": 0}}
    diag, _, _ = run_c13(d, previous=prev)
    pv = diag.get("prediction_validation", {})
    check(pv.get("grade_state") == "ERROR_MISSING", "G15", f"grade_state {pv.get('grade_state')}")
    cm = diag.get("pipeline_health", {}).get("consecutive_misses")
    check(cm == 4, "G15", f"consecutive_misses {cm} (want 4, unchanged)")
    return {"grade_state": pv.get("grade_state"), "consecutive_misses": cm}


def test_G32_malformed_line():
    """A bad JSON line in the ledger does not stop the good records and is never a hit or miss."""
    ev = dkey(199, "evening")
    r = make_record(ev, 399, incl(y(ev)), V1)
    d = c13_dir("g32", [(V1, "v1"), (V2, "v2")], [r], lines=['{"schema": "tfm.e2e.pool.v1", "pool": [1,\n'])
    _, grades, _ = run_c13(d)
    check([st(g) for g in grades_for(grades, r)] == ["GRADED_HIT"], "G32", "good record not graded")
    others = [st(g) for g in grades if g.get("record_sha256") != r["record_sha256"]]
    check(all(s not in ("GRADED_HIT", "GRADED_MISS") for s in others), "G32", f"bad line graded: {others}")
    check("ERROR_MALFORMED" in others, "G32", f"bad line not reported as ERROR_MALFORMED: {others}")
    return {"bad_line": others}


def test_G33_validation_fields():
    """prediction_validation gains grade_state, membership_hit, k_distinct, baseline_p beside
    the legacy fields, which keep their meaning (Stage A §8.2 rule 5)."""
    ev = dkey(199, "evening")
    d = c13_dir("g33", [(V1, "v1"), (V2, "v2")], [make_record(ev, 399, incl(y(ev)), V1)])
    diag, _, _ = run_c13(d)
    pv = diag.get("prediction_validation", {})
    for k in ("grade_state", "membership_hit", "k_distinct", "baseline_p"):
        check(k in pv, "G33", f"prediction_validation has no '{k}'")
    for k in ("exact_hits", "pool_size"):
        check(k in pv, "G33", f"legacy field '{k}' gone")
    return {k: pv.get(k) for k in ("grade_state", "membership_hit", "k_distinct", "baseline_p")}


def test_G16_consecutive_misses():
    """GRADED_MISS +1, GRADED_HIT reset, every other state unchanged; no grade_state = today."""
    m = C13()
    prev = {"pipeline_health": {"consecutive_misses": 4, "current_hit_rate": 0.0, "survivor_count": 0}}
    out = {}
    for s in ("PENDING", "ABSTAINED", "ERROR_MISSING", "ERROR_MALFORMED", "ERROR_VALUE",
              "ERROR_STALE", "ERROR_NOT_FROZEN", "SUPERSEDED", "GRADED_MISS", "GRADED_HIT", None):
        pv = {"exact_hits": 1 if s == "GRADED_HIT" else 0, "pool_size": 20}
        if s is not None:
            pv["grade_state"] = s
        out[str(s)] = m.compute_pipeline_health(pv, [], copy.deepcopy(prev))["consecutive_misses"]
    for s in ("PENDING", "ABSTAINED", "ERROR_MISSING", "ERROR_MALFORMED", "ERROR_VALUE",
              "ERROR_STALE", "ERROR_NOT_FROZEN", "SUPERSEDED"):
        check(out[s] == 4, "G16", f"{s}: consecutive_misses {out[s]} (want 4)")
    check(out["GRADED_MISS"] == 5, "G16", f"GRADED_MISS: {out['GRADED_MISS']}")
    check(out["GRADED_HIT"] == 0, "G16", f"GRADED_HIT: {out['GRADED_HIT']}")
    check(out["None"] == 5, "G16", f"legacy (no grade_state): {out['None']} (today: 5)")
    # fix 1 (B3): a grade this run did not write moves nothing; one this run wrote moves as above
    for s, want in (("GRADED_MISS", 4), ("GRADED_HIT", 4)):
        pv = {"exact_hits": 1 if s == "GRADED_HIT" else 0, "pool_size": 20, "grade_state": s,
              "grade_new": False}
        got = m.compute_pipeline_health(pv, [], copy.deepcopy(prev))["consecutive_misses"]
        out[f"{s}_old"] = got
        check(got == want, "G16", f"{s} not newly written: consecutive_misses {got} (want {want})")
    pv = {"exact_hits": 0, "pool_size": 20, "grade_state": "GRADED_MISS", "grade_new": True}
    out["GRADED_MISS_new"] = m.compute_pipeline_health(pv, [], copy.deepcopy(prev))["consecutive_misses"]
    check(out["GRADED_MISS_new"] == 5, "G16", f"GRADED_MISS newly written: {out['GRADED_MISS_new']}")
    return out


_VOLATILE = {"generated_at", "run_id", "timestamp", "timestamp_injected"}


# [hash policy B6, 2026-12-02] Step 6 appends the files it read to agent_metadata.inputs, each
# {file, hash, required, role}, after the two legacy entries (kept unchanged). The baseline never
# writes them. Those entries alone are set aside before the canonical file is compared; they are
# gated in tests/test_hash_policy_b1_b6.py (B6).
# [hash policy W7, s53f] Only the expected entries are set aside: exactly `roles`, in that order and
# count, right after the two legacy entries, each {file, hash, required, role} with a sha256 hash.
# Anything else (an extra, a duplicate, another order) is left in place and fails the comparison.
_HASH_POLICY_KEYS = {"file", "hash", "required", "role"}


def drop_hash_policy_inputs(obj, roles):
    import re
    am = obj.get("agent_metadata") if isinstance(obj, dict) else None
    inp = am.get("inputs") if isinstance(am, dict) else None
    if not isinstance(inp, list) or len(inp) != 2 + len(roles):
        return obj
    if all(isinstance(e, dict) and set(e) == _HASH_POLICY_KEYS and e["role"] == r and e["required"] is True
           and isinstance(e["hash"], str) and re.fullmatch(r"sha256:[0-9a-f]{64}", e["hash"])
           for e, r in zip(inp[2:], roles)):
        am["inputs"] = inp[:2]
    return obj


# appended roles per G19 case (intersection, forward only; the signal-gate skip loads no model).
# [R2 fix, Beta X-HASH-POLICY R1 Finding 3] step6_config and upstream_config come first: the two
# config files from_json parsed (both are in the G19 run folder)
G19_ROLES = {"vote": ["step6_config", "upstream_config", "survivors_forward", "lottery_history",
                      "model_sidecar", "model_checkpoint"],
             "skip": ["step6_config", "upstream_config", "survivors_forward", "lottery_history",
                      "model_sidecar"]}


def _norm(o):
    if isinstance(o, dict):
        return {k: _norm(v) for k, v in o.items() if k not in _VOLATILE}
    if isinstance(o, list):
        return [_norm(v) for v in o]
    return o


def _c13_legacy_dir(name):
    d = WORK / "c13_legacy" / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    draws = [{"draw_id": f"d{i}", "draw": int(v), "timestamp": "2000-01-01T00:00:00Z"}
             for i, v in enumerate(np.random.default_rng(3).integers(0, 1000, 50))]
    last = draws[-1]["draw"]
    (d / "lottery_history.json").write_text(json.dumps({"draws": draws}))
    (d / "prediction_pool.json").write_text(json.dumps({"predictions": [
        {"value": int(v), "confidence": 0.5, "rank": i + 1} for i, v in enumerate([last, 1, 2, last, 7])],
        "pool_size": 5}))
    (d / "survivors_with_scores.json").write_text(json.dumps({"survivors": []}))
    (d / ".previous_diagnostics.json").write_text(json.dumps(
        {"pipeline_health": {"consecutive_misses": 2, "current_hit_rate": 0.1, "survivor_count": 0}}))
    return d


def test_G17_c13_legacy_unchanged():
    """Chapter 13 legacy output equals today's (fcd2aeb) on the same inputs, apart from time
    stamps: with no switch and with pool_source='legacy'."""
    base = load_baseline_module("chapter_13_diagnostics.py", "c13_baseline")
    m = C13()
    outs = {}
    for name, fn in (("baseline", lambda: base.generate_diagnostics()),
                     ("current_default", lambda: m.generate_diagnostics()),
                     ("current_legacy", lambda: m.generate_diagnostics(pool_source="legacy"))):
        d = _c13_legacy_dir(name)
        cwd = os.getcwd()
        os.chdir(d)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    o = fn()
                except TypeError as e:
                    raise Interface(f"{name}: {e}")
        finally:
            os.chdir(cwd)
        if name != "baseline":
            # [hash policy B10, s48h 2026-12-02] the one added legacy key (input sha256s), checked
            # here and set aside; every other key must still equal fcd2aeb
            _ih = o.get("input_sha256")
            check(isinstance(_ih, dict) and _ih["lottery_history"]["sha256"] == hashlib.sha256(
                (d / "lottery_history.json").read_bytes()).hexdigest(), "G17",
                f"{name}: input_sha256 missing or not the history's bytes")
            o = {k: v for k, v in o.items() if k != "input_sha256"}
        if _mut("M17") and name != "baseline":
            o = dict(o, grade_state=None)
        outs[name] = json.dumps(_norm(o), sort_keys=True)
    check(outs["current_default"] == outs["baseline"], "G17", "default output differs from fcd2aeb")
    check(outs["current_legacy"] == outs["baseline"], "G17", "pool_source='legacy' differs from fcd2aeb")
    return {"bytes": len(outs["baseline"])}


def test_G18_orchestrator_switch():
    """chapter_13_orchestrator --pool-source legacy|sealed, default legacy, passed on to
    generate_diagnostics."""
    h = subprocess.run([PY, str(CODE / "chapter_13_orchestrator.py"), "--help"], capture_output=True,
                       text=True, cwd=str(CODE), env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), timeout=120)
    check("--pool-source" in h.stdout, "G18", "--help lists no --pool-source")
    import chapter_13_orchestrator as O
    calls = {}
    out = {}
    for name, extra in (("default", []), ("sealed", ["--pool-source", "sealed"]),
                        ("legacy", ["--pool-source", "legacy"])):
        d = WORK / "orch" / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

        class _Stop(Exception):
            pass

        def rec(*a, **kw):
            calls[name] = kw
            raise _Stop()

        real = O.generate_diagnostics
        O.generate_diagnostics = rec
        old_argv, cwd = sys.argv, os.getcwd()
        sys.argv = ["chapter_13_orchestrator.py", "--once", "--no-llm"] + extra
        os.chdir(d)
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                try:
                    O.main()
                except SystemExit as e:
                    if e.code == 2:
                        raise Interface(f"orchestrator refused {extra}")
        finally:
            O.generate_diagnostics = real
            sys.argv = old_argv
            os.chdir(cwd)
        kw = calls.get(name, {})
        if _mut("M18"):
            kw = {}
        out[name] = kw.get("pool_source", "legacy")
    check(out["default"] == "legacy", "G18", f"default passes {out['default']}")
    check(out["sealed"] == "sealed", "G18", f"--pool-source sealed passes {out['sealed']}")
    check(out["legacy"] == "legacy", "G18", f"--pool-source legacy passes {out['legacy']}")
    return out


# ============================================================== GATES: Step 6 + W2 ========
_F = {}
TARGET = ("2020-05-30", "midday")           # the key after the fixture's last row (pending)


def F6():
    """The vote-harness fixture (Step 3 rows from the real worker, LightGBM sidecar)."""
    if "F" not in _F:
        spec = importlib.util.spec_from_file_location("tvh_fixture", REPO / "tests" / "test_e2e_vote_harness.py")
        tvh = importlib.util.module_from_spec(spec)
        sys.modules["tvh_fixture"] = tvh
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            spec.loader.exec_module(tvh)
            F = tvh.build_fixture(WORK / "step6_fixture")
        _F["F"], _F["tvh"] = F, tvh
        ds = json.loads((F["fx"] / "dataset.json").read_text())
        check(ds[-1]["date"] == "2020-05-29" and ds[-1]["session"] == "evening", "FIX",
              "fixture's last row moved; TARGET must be the key after it")
        # fix 4 (F6): a Step 5 sidecar records its training/label windows (compute_data_context,
        # meta_prediction_optimizer_anti_overfit.py); the vote-harness fixture's sidecar has only a
        # fingerprint, so the windows are added here, ending at the fixture's last row (the model
        # never saw TARGET). No step2 key: the fixture rows are unstamped (step2_apply off).
        for mdir in F["models"].values():
            mp = Path(mdir) / "best_model.meta.json"
            if not mp.is_file():
                continue
            sc = json.loads(mp.read_text())
            dc = sc.setdefault("data_context", {})
            if "holdout_window" not in dc:
                dc["training_window"] = {"start_draw": 1, "end_draw": len(ds) - 20, "draw_count": len(ds) - 20}
                dc["holdout_window"] = {"start_draw": len(ds) - 19, "end_draw": len(ds), "draw_count": 20}
                # fix 5 (attack-3 B2): every Step 5 sidecar records survivor_source (file, resolved
                # path, survivor_count = rows loaded; compute_data_context,
                # meta_prediction_optimizer_anti_overfit.py); the fixture models were fit on the
                # fixture's scored file. No training_input here (a fix-5-era sidecar, as Step 5
                # --record-training-input off writes); fix 6's default on is G61/G62.
                sv = F["fx"] / "survivors_with_scores.json"
                dc["survivor_source"] = {"file": sv.name, "file_path": str(sv.resolve()),
                                         "survivor_count": len(F["rows"])}
                mp.write_text(json.dumps(sc, indent=2))
    return _F["F"]


def s6_dir(name, survivors_rows=None):
    F = F6()
    d = WORK / "s6" / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for f in ("prediction_config.json", "optimal_window_config.json", "dataset.json"):
        shutil.copy(F["fx"] / f, d / f)
    rows = survivors_rows if survivors_rows is not None else F["rows"]
    (d / "survivors_with_scores.json").write_text(json.dumps(rows))
    return d


def run_s6(d, extra, models="lightgbm", baseline=False, survivors_arg="forward"):
    F = F6()
    args = ["--config", "prediction_config.json", "--lottery-history", "dataset.json",
            "--models-dir", str(F["models"][models]), "--log-level", "WARNING"]
    if survivors_arg == "forward":
        args += ["--survivors-forward", "survivors_with_scores.json"]
    args += extra
    boot = ("import sys; src=open(sys.argv[1]).read(); f=sys.argv[2]; sys.argv=[f]+sys.argv[3:]; "
            "import os; sys.path.insert(0, os.path.dirname(f)); g={'__name__':'__main__','__file__':f}; exec(compile(src, f+'@baseline', 'exec'), g)")
    if baseline:
        cmd = [PY, "-c", boot, str(baseline_source("prediction_generator.py")),
               str(REPO / "prediction_generator.py")] + args
    elif MUTANT in SRC_PATCHES:          # fix 1: Step 6 with one line weakened (.src, never .py)
        old, new = SRC_PATCHES[MUTANT]
        src = (CODE / "prediction_generator.py").read_text()
        if old in src:
            _mut(MUTANT)
            src = src.replace(old, new)
        msrc = WORK / "mut_src" / f"prediction_generator.{MUTANT}.src"
        msrc.parent.mkdir(parents=True, exist_ok=True)
        msrc.write_text(src)
        cmd = [PY, "-c", boot, str(msrc), str(CODE / "prediction_generator.py")] + args
    else:
        cmd = [PY, str(CODE / "prediction_generator.py")] + args
    p = subprocess.run(cmd, cwd=str(d), capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    if p.returncode == 2 and "unrecognized arguments" in p.stderr:
        raise Interface(f"Step 6 CLI: {p.stderr.strip().splitlines()[-1]}")
    return p


def ledger(d, name="sealed_pools.jsonl"):
    p = d / name
    return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else None


def seal_args(target=TARGET, k=None, path="sealed_pools.jsonl"):
    a = ["--seal-pool-ledger", path, "--target-date", target[0], "--target-session", target[1]]
    if k:
        a += ["--seal-k"] + [str(x) for x in k]
    return a


SCORED = ["--survivor-source", "scored", "--survivors-scored", "survivors_with_scores.json"]


def _tree(d):
    return sorted(str(p.relative_to(d)) for p in d.rglob("*")
                  if p.is_file() and "history" not in p.parts)


def test_G19_step6_default_unchanged():
    """With no new switch, Step 6's canonical file equals fcd2aeb's apart from time stamps, the
    exit code is the same and no ledger is written. Also the signal-gate skip case."""
    out = {}
    for case, models in (("vote", "lightgbm"), ("skip", "gate_blocked")):
        res = {}
        for who in ("baseline", "current"):
            d = s6_dir(f"g19_{case}_{who}")
            p = run_s6(d, [], models=models, baseline=(who == "baseline"))
            canon = d / "predictions" / "next_draw_prediction.json"
            obj = json.loads(canon.read_text()) if canon.is_file() else None
            if who == "current" and _mut("M19") and obj is not None:
                obj["seal"] = None
            if who == "current" and _mut("M20"):
                (d / "predictions" / "sealed_pools.jsonl").write_text("")
            if who == "current":
                obj = drop_hash_policy_inputs(obj, G19_ROLES[case])
            res[who] = (p.returncode, json.dumps(_norm(obj), sort_keys=True), _tree(d))
        check(res["current"][0] == res["baseline"][0], "G19", f"{case}: exit {res['current'][0]} vs {res['baseline'][0]}")
        check(res["current"][1] == res["baseline"][1], "G19", f"{case}: next_draw_prediction.json differs")
        check(res["current"][2] == res["baseline"][2], "G19",
              f"{case}: files differ {sorted(set(res['current'][2]) ^ set(res['baseline'][2]))}")
        out[case] = {"exit": res["current"][0]}
    return out


def test_G20_sealed_record():
    """Scored + ledger: one record per k, the declared target, identity fields, hashes that
    verify, and the pool Step 6 voted. Then the record grades through pool_contract."""
    d = s6_dir("g20")
    p = run_s6(d, SCORED + seal_args(), survivors_arg=None)
    check(p.returncode == 0, "G20", f"exit {p.returncode}: {p.stderr[-800:]}")
    L = ledger(d)
    check(L is not None and len(L) == 1, "G20", f"ledger lines {None if L is None else len(L)} (want 1)")
    r = L[0]
    if _mut("M21"):
        r["pool"] = r["pool"][1:] + r["pool"][:1]
    canon = json.loads((d / "predictions" / "next_draw_prediction.json").read_text())
    hist = json.loads((d / "dataset.json").read_text())
    check(r.get("schema") == "tfm.e2e.pool.v1", "G20", f"schema {r.get('schema')}")
    check(r.get("target") == {"combined_index": len(hist), "date": TARGET[0], "session": TARGET[1]},
          "G20", f"target {r.get('target')}")
    check(r.get("data_cutoff_index") == len(hist), "G20", f"cutoff {r.get('data_cutoff_index')}")
    check(r.get("dataset_sha256") == G.sha256_file(d / "dataset.json"), "G20", "dataset_sha256 is not the history file's")
    check(r.get("pool") == canon["predictions"], "G20", "record pool is not the pool Step 6 wrote")
    check(r.get("pool_sha256") == G.pool_sha256(r["pool"]), "G20", "pool_sha256 does not verify")
    body = {k: v for k, v in r.items() if k != "record_sha256"}
    check(r.get("record_sha256") == sha256_bytes(G.canonical_json(body).encode("ascii")), "G20",
          "record_sha256 does not verify")
    check(r.get("abstain") is False, "G20", "abstain must be false")
    check(r.get("k_requested") == 20 and r.get("k_distinct") == len(set(r["pool"])), "G20",
          f"k_requested {r.get('k_requested')} k_distinct {r.get('k_distinct')}")
    check(r.get("history_record_count") == len(hist), "G20", "history_record_count")
    check(r.get("history_last") == {"date": hist[-1]["date"], "session": hist[-1]["session"]}, "G20",
          f"history_last {r.get('history_last')}")
    check(r.get("producer") == "prediction_generator.py", "G20", f"producer {r.get('producer')}")
    check(str(r.get("generated_at_utc", "")).endswith("Z"), "G20", "generated_at_utc is not UTC 'Z'")
    check(isinstance(r.get("arm_id"), str) and r["arm_id"] and isinstance(r.get("config_id"), str), "G20", "arm/config id")
    st_ = r.get("settings") or {}
    check(st_.get("survivor_source") == "scored", "G20", f"settings.survivor_source {st_.get('survivor_source')}")
    # the link: this record grades through pool_contract once its target is drawn
    yv = next(v for v in range(1000) if v not in set(r["pool"]))
    grading = hist + [{"date": TARGET[0], "session": TARGET[1], "draw": r["pool"][0]}]
    gid = {"sha256": sha256_bytes(json.dumps(grading).encode()), "version_id": "g20",
           "published_utc": "2999-01-01T00:00:00.000000Z", "record_count": len(grading),
           "filename": "g20.json", "predecessor_sha256": r["dataset_sha256"]}
    grading2 = hist + [{"date": TARGET[0], "session": TARGET[1], "draw": yv}]
    # fix 2 (B5): the direct successor is graded against publication records too: the history
    # file (published before the seal) and both grading versions (published at 2999-01-01)
    pd = WORK / "g20_pub"
    shutil.rmtree(pd, ignore_errors=True)
    pd.mkdir(parents=True)
    (pd / f"daily3-20000101T000000000000Z-{r['dataset_sha256'][:12]}.json").write_bytes(
        (d / "dataset.json").read_bytes())
    for rows in (grading, grading2):
        b = json.dumps(rows).encode()
        (pd / f"daily3-29990101T000000000000Z-{sha256_bytes(b)[:12]}.json").write_bytes(b)
    pubs = PC().Publications([pd])
    g = grade(r, grading, gid, hist, publications=pubs)
    check(st(g) == "GRADED_HIT", "G20", f"own record, outcome = its first value: {st(g)}")
    g2 = grade(r, grading2, dict(gid, sha256=sha256_bytes(json.dumps(grading2).encode())), hist,
               publications=pubs)
    check(st(g2) == "GRADED_MISS", "G20", f"own record, outcome outside the pool: {st(g2)}")
    return {"pool_len": len(r["pool"]), "k_distinct": r["k_distinct"], "graded": [st(g), st(g2)]}


def test_G21_refuse_target_in_history():
    """Step 6 refuses a target already in its history (not a forecast) and a ledger without a
    target; no record is appended."""
    d = s6_dir("g21")
    out = {}
    p = run_s6(d, SCORED + seal_args(target=("2020-05-29", "evening")), survivors_arg=None)
    L = ledger(d)
    if _mut("M22"):
        L = (L or []) + [{"schema": "tfm.e2e.pool.v1"}]
    check(p.returncode != 0, "G21", "target in history: run succeeded")
    check(not L, "G21", f"target in history: {len(L or [])} record(s) appended")
    out["in_history_exit"] = p.returncode
    p2 = run_s6(d, SCORED + ["--seal-pool-ledger", "sealed_pools.jsonl"], survivors_arg=None)
    check(p2.returncode != 0, "G21", "ledger without --target-date/--target-session: run succeeded")
    check(not ledger(d), "G21", "ledger without target: record appended")
    out["no_target_exit"] = p2.returncode
    return out


def test_G22_append_only():
    """A second sealed run appends; the first line is never rewritten."""
    d = s6_dir("g22")
    p = run_s6(d, SCORED + seal_args(), survivors_arg=None)
    check(p.returncode == 0, "G22", f"first run exit {p.returncode}")
    first = (d / "sealed_pools.jsonl").read_bytes()
    # fix 1 (B2): a second run on the same history may only seal the same next draw
    p = run_s6(d, SCORED + seal_args(), survivors_arg=None)
    check(p.returncode == 0, "G22", f"second run exit {p.returncode}")
    both = (d / "sealed_pools.jsonl").read_bytes()
    if _mut("M23"):
        both = both[len(first):]
    check(both.startswith(first) and len(both) > len(first), "G22", "the ledger was rewritten, not appended")
    check(len(both.splitlines()) == 2, "G22", f"lines {len(both.splitlines())}")
    return {"lines": len(both.splitlines())}


def test_G23_signal_gate_abstain():
    """Signal-gate skip with a ledger: an abstain record (reason signal_gate); exit code as today (3)."""
    d = s6_dir("g23")
    p = run_s6(d, SCORED + seal_args(), models="gate_blocked", survivors_arg=None)
    check(p.returncode == 3, "G23", f"exit {p.returncode} (today's skip exit is 3)")
    L = ledger(d) or []
    if _mut("M24"):
        L = []
    check(len(L) == 1 and L[0].get("abstain") is True and L[0].get("abstain_reason") == "signal_gate",
          "G23", f"ledger {L}")
    return {"exit": p.returncode, "reason": L[0].get("abstain_reason")}


def _h6(extra, survivors):
    F = F6()
    tvh = _F["tvh"]
    out_root = WORK / "h6_runs"
    out_root.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        rec, lines = tvh.run_harness(F, out_root, ["--models-dir", str(F["models"]["lightgbm"]),
                                                   "--block-start", "300", "--block-end", "301"] + extra,
                                     survivors=survivors)
    return lines[0]["rec"]


def test_G24_parity_h6():
    """A Step 6 sealed record and H6's record for the same inputs at t = len(history) carry the
    same schema, target, cutoff, dataset sha, pool and pool sha (plan §4 item 7; TODO-E2E-8)."""
    F = F6()
    d = s6_dir("g24")
    p = run_s6(d, SCORED + seal_args(), survivors_arg=None)
    check(p.returncode == 0, "G24", f"exit {p.returncode}: {p.stderr[-500:]}")
    r = ledger(d)[0]
    h = _h6([], F["fx"] / "survivors_with_scores.json")
    if _mut("M25"):
        r = dict(r, pool=list(reversed(r["pool"])))
    for k in ("schema", "target", "data_cutoff_index", "dataset_sha256", "pool", "pool_sha256", "abstain"):
        check(r.get(k) == h.get(k), "G24", f"field {k}: sealed {r.get(k)!r} != H6 {h.get(k)!r}")
    check(set(h) <= set(r) | {"abstain_reason"}, "G24", f"H6 fields missing in sealed record: {set(h) - set(r)}")
    return {"pool_len": len(r["pool"]), "fields_shared": sorted(set(h) & set(r))}


def test_G25_w2_scored_source():
    """--survivor-source scored reads survivors_with_scores.json with no --survivors-forward, uses
    the stored features, no intersection, method scored_rows."""
    d = s6_dir("g25")
    if _mut("M26"):
        p = run_s6(d, seal_args())                     # the file goes the intersection path
    else:
        p = run_s6(d, SCORED + seal_args(), survivors_arg=None)
    check(p.returncode == 0, "G25", f"exit {p.returncode}: {p.stderr[-500:]}")
    canon = json.loads((d / "predictions" / "next_draw_prediction.json").read_text())
    meth = canon.get("metadata", {}).get("method")
    check(meth == "scored_rows", "G25", f"metadata.method {meth}")
    r = (ledger(d) or [{}])[0]
    check((r.get("settings") or {}).get("survivor_source") == "scored", "G25", "record settings.survivor_source")
    # the scored path refuses rows that are not dicts with seed and features
    d2 = s6_dir("g25_ints", survivors_rows=[int(x["seed"]) for x in F6()["rows"]])
    p2 = run_s6(d2, SCORED, survivors_arg=None)
    check(p2.returncode != 0, "G25", "scored source accepted bare seed integers")
    return {"method": meth, "int_rows_exit": p2.returncode}


def test_G26_w2_skip_rule():
    """Scored rows vote with the Step 3 skip rule (holdout_quality.get_survivor_skip: skip_best,
    then skip_min, then 0); a variable-skip row votes with one skip (S2.7 TODO #6). Oracle: H6
    with the same rows carrying that skip as a top-level 'skip'."""
    from holdout_quality import get_survivor_skip
    rows = copy.deepcopy(F6()["rows"])
    for i, r in enumerate(rows):
        f = r["features"]
        f.pop("skip_best", None)
        if i % 3 == 0:
            f["skip_min"], f["skip_max"] = 2.0, 5.0         # variable skip
        else:
            f["skip_min"], f["skip_max"] = 3.0, 3.0         # constant skip
    feed = copy.deepcopy(rows)
    if _mut("M27"):
        for r in feed:
            r["features"]["skip_min"] = r["features"]["skip_max"] = 0.0
    d = s6_dir("g26", survivors_rows=feed)
    p = run_s6(d, SCORED + seal_args(), survivors_arg=None)
    check(p.returncode == 0, "G26", f"exit {p.returncode}: {p.stderr[-500:]}")
    pool = ledger(d)[0]["pool"]
    want_rows = [dict(r, skip=get_survivor_skip(r["features"])) for r in rows]
    check({w["skip"] for w in want_rows} == {2, 3}, "FIX", "fixture skips")
    o = WORK / "g26_oracle"
    o.mkdir(parents=True, exist_ok=True)
    (o / "with_skip.json").write_text(json.dumps(want_rows))
    (o / "skip0.json").write_text(json.dumps([dict(r, skip=0) for r in rows]))
    want = _h6([], o / "with_skip.json")["pool"]
    zero = _h6([], o / "skip0.json")["pool"]
    check(want != zero, "FIX", "fixture: skip must change the pool (else the gate is vacuous)")
    check(pool == want, "G26", f"scored pool {pool} != Step 3 skip oracle {want}")
    rule = (ledger(d)[0].get("settings") or {}).get("skip_rule")
    check(isinstance(rule, str) and rule, "G26", "settings.skip_rule not recorded")
    return {"skip_rule": rule, "pool_len": len(pool)}


def test_G27_seal_k_list():
    """--seal-k 10 20: one record per k, k_requested as declared, each pool equal to H6's for that k."""
    F = F6()
    d = s6_dir("g27")
    p = run_s6(d, SCORED + seal_args(k=[10, 20]), survivors_arg=None)
    check(p.returncode == 0, "G27", f"exit {p.returncode}: {p.stderr[-500:]}")
    L = ledger(d) or []
    if _mut("M28"):
        L = L[:1]
    check(sorted(r.get("k_requested") for r in L) == [10, 20], "G27", f"k_requested {[r.get('k_requested') for r in L]}")
    by_k = {r["k_requested"]: r for r in L}
    h10 = _h6(["--k", "10"], F["fx"] / "survivors_with_scores.json")
    check(by_k[10]["pool"] == h10["pool"], "G27", "k=10 pool differs from H6 --k 10")
    check(len({r["record_sha256"] for r in L}) == 2 and len({r["arm_id"] for r in L}) == 2, "G27",
          "the two records must differ in arm_id and record_sha256")
    return {"k": sorted(by_k)}


# ============================================================== GATES: fix 1 (s11e) =======
# B1 (a pool counts only if sealed before the first version holding its target was published),
# B2 (the declared target is the draw that follows the producer's history), B3
# (consecutive_misses moves once per target draw), N2 (no published_utc is retryable), N7.
EV199 = dkey(199, "evening")
A2_ROWS = V1 + rows_of([EV199])            # v1 + (199 evening): the first version holding it


def _b1_pub(name, with_corrupt=False):
    """v1 (07-19) -> a2 = v1 + (199 evening) (07-21) -> v2 (07-23), as published."""
    d = WORK / "fix1" / name
    if d.exists():
        shutil.rmtree(d)
    s1 = publish(d, V1, "v1")
    s2 = publish(d, A2_ROWS, "a2", s1)
    publish(d, V2, "v2", s2)
    if with_corrupt:      # a version file published before the seal whose bytes do not match
        (d / "daily3-20000719T180000000000Z-000000000000.json").write_text("[not json")
    return d, s1, s2


def test_G35_b1_first_publication():
    """B1 (attack [A1]): a pool sealed on v1 after a2 (which holds the target) was published,
    graded on v2 (not v1's direct successor), is ERROR_NOT_FROZEN, not a grade. The same pool
    sealed before a2 counts. Without publication records it cannot be shown: ERROR_SEAL_UNPROVEN.
    A target held in the producer's dataset after data_cutoff_index is ERROR_STALE."""
    d, s1, s2 = _b1_pub("g35")
    pubs = PC().Publications([d])
    gid = identity(V2, "v2", s2)
    out = {}
    late = make_record(EV199, len(V1), incl(y(EV199)), V1, generated_at=GEN_LATE_A2)
    out["late"] = st(grade(late, V2, gid, V1, publications=pubs))
    check(out["late"] == "ERROR_NOT_FROZEN", "G35", f"sealed after a2 was published: {out['late']}")
    ok = make_record(EV199, len(V1), incl(y(EV199)), V1, generated_at=GEN_OK)
    g = grade(ok, V2, gid, V1, publications=pubs)
    out["ok"] = (st(g), g.get("frozen_check"))
    check(out["ok"] == ("GRADED_HIT", "publication_records"), "G35", f"sealed before a2: {out['ok']}")
    out["no_records"] = st(grade(ok, V2, gid, V1, publications=None))
    check(out["no_records"] == "ERROR_SEAL_UNPROVEN", "G35", f"no publication records: {out['no_records']}")
    # the producer's file holds the target after its cutoff (Step 6 cannot write it; N6)
    short = seal(dict(make_record(EV199, len(V1), incl(y(EV199)), A2_ROWS, cutoff=len(V1)),
                      history_record_count=len(V1)))
    out["held_after_cutoff"] = st(grade(short, V2, identity(V2, "v2", file_sha(A2_ROWS)), A2_ROWS,
                                        publications=pubs))
    check(out["held_after_cutoff"] == "ERROR_STALE", "G35",
          f"target in the producer dataset after the cutoff: {out['held_after_cutoff']}")
    return out


def test_G36_b1_chapter13():
    """B1 end to end (attack [A1]): Chapter 13 'sealed' on v2 grades a late seal ERROR_NOT_FROZEN
    and an early seal (another arm) GRADED_HIT with frozen_check publication_records."""
    late = make_record(EV199, len(V1), incl(y(EV199)), V1, generated_at=GEN_LATE_A2)
    ok = make_record(EV199, len(V1), incl(y(EV199)), V1, generated_at=GEN_OK, arm="step6_k10")
    d = c13_dir("g36", [(V1, "v1"), (A2_ROWS, "a2"), (V2, "v2")], [late, ok])
    _, grades, _ = run_c13(d)
    s_late = [st(g) for g in grades_for(grades, late)]
    s_ok = [(st(g), g.get("frozen_check")) for g in grades_for(grades, ok)]
    check(s_late == ["ERROR_NOT_FROZEN"], "G36", f"late seal: {s_late}")
    check(s_ok == [("GRADED_HIT", "publication_records")], "G36", f"early seal: {s_ok}")
    return {"late": s_late, "ok": s_ok}


def test_G37_seal_unproven_retryable():
    """B1: a version file published before the seal that cannot be read makes the first
    publication unknown: ERROR_SEAL_UNPROVEN, not final. N2 (attack [A5]): a grading version
    with no published_utc is ERROR_SEAL_UNPROVEN, not final; the next version with one grades it."""
    d, s1, s2 = _b1_pub("g37u", with_corrupt=True)
    pubs = PC().Publications([d])
    ok = make_record(EV199, len(V1), incl(y(EV199)), V1, generated_at=GEN_OK)
    out = {}
    out["corrupt_record"] = st(grade(ok, V2, identity(V2, "v2", s2), V1, publications=pubs))
    check(out["corrupt_record"] == "ERROR_SEAL_UNPROVEN", "G37", f"unreadable version: {out['corrupt_record']}")
    check("ERROR_SEAL_UNPROVEN" not in PC().FINAL_STATES, "G37", "ERROR_SEAL_UNPROVEN is final")
    # N2 through Chapter 13: v2 published with no published_utc, then v3 with one
    r = make_record(EV199, len(V1), incl(y(EV199)), V1, generated_at=GEN_OK)
    c = c13_dir("g37n", [(V1, "v1"), (V2, "v2")], [r])
    ptr = json.loads((c / "daily3_current.json").read_text())
    ptr.pop("published_utc")
    (c / "daily3_current.json").write_text(json.dumps(ptr))
    _, g1, _ = run_c13(c)
    out["no_pub"] = [st(g) for g in grades_for(g1, r)]
    check(out["no_pub"] == ["ERROR_SEAL_UNPROVEN"], "G37", f"no published_utc: {out['no_pub']}")
    V3 = V2 + rows_of([dkey(202, "evening")])
    publish(c, V3, "v3", file_sha(V2))
    _, g2, _ = run_c13(c)
    out["after_v3"] = [st(g) for g in grades_for(g2, r)]
    check(out["after_v3"] == ["ERROR_SEAL_UNPROVEN", "GRADED_HIT"], "G37",
          f"next version with published_utc: {out['after_v3']}")
    return out


GAP = dkey(150, "evening")


def test_G38_b2_target_follows():
    """B2 (attack [A2b], [A2c]): the declared target must be the draw that follows the producer's
    history in the grading version, by date and session (midday before evening). A target with
    a draw between it and the history, or before the history's latest draw, is
    ERROR_TARGET_MISMATCH (final), never a grade. The right next draw grades."""
    out = {}
    md200 = dkey(200, "midday")
    skip = make_record(md200, len(V1), incl(y(md200)), V1)          # 199 evening lies between
    out["skip_ahead"] = st(grade(skip, V2, _gv2(), V1))
    check(out["skip_ahead"] == "ERROR_TARGET_MISMATCH", "G38", f"target two draws ahead: {out['skip_ahead']}")
    prod = [r for r in hist_before(dkey(201, "midday")) if (r["date"], r["session"]) != GAP]
    back = make_record(GAP, len(prod), incl(y(GAP)), prod)           # target 50 days before history end
    out["before_history"] = st(grade(back, V2, _gv2(), prod))
    check(out["before_history"] == "ERROR_TARGET_MISMATCH", "G38", f"target before history: {out['before_history']}")
    out["next"] = st(grade(rec_next(md200, incl(y(md200))), V2, _gv2(), hist_before(md200)))
    check(out["next"] == "GRADED_HIT", "G38", f"the next draw: {out['next']}")
    check("ERROR_TARGET_MISMATCH" in PC().FINAL_STATES, "G38", "ERROR_TARGET_MISMATCH is not final")
    return out


def test_G39_b2_chapter13():
    """B2 end to end: Chapter 13 'sealed' grades both mismatched records ERROR_TARGET_MISMATCH
    on v2 and does not grade them again on v3."""
    md200 = dkey(200, "midday")
    skip = make_record(md200, len(V1), incl(y(md200)), V1)
    prod = [r for r in hist_before(dkey(201, "midday")) if (r["date"], r["session"]) != GAP]
    back = make_record(GAP, len(prod), incl(y(GAP)), prod, arm="step6_k10")
    d = c13_dir("g39", [(V1, "v1"), (V2, "v2")], [skip, back])
    _, g1, _ = run_c13(d)
    s1 = {k: [st(g) for g in grades_for(g1, r)] for k, r in (("skip", skip), ("back", back))}
    for k, v in s1.items():
        check(v == ["ERROR_TARGET_MISMATCH"], "G39", f"{k} on v2: {v}")
    publish(d, V2 + rows_of([dkey(202, "evening")]), "v3", file_sha(V2))
    _, g2, _ = run_c13(d)
    s2 = {k: [st(g) for g in grades_for(g2, r)] for k, r in (("skip", skip), ("back", back))}
    for k, v in s2.items():
        check(v == ["ERROR_TARGET_MISMATCH"], "G39", f"{k} after v3: {v} (final; one line)")
    return {"v2": s1, "v3": s2}


def test_G40_step6_refusals():
    """B2 (attack [S5]): Step 6 refuses a declared target that is not the draw after its history
    (exit 5, nothing appended). N7: --survivors-scored under survivor_source intersection is
    refused with a clear message (exit 2), not ignored."""
    out = {}
    d = s6_dir("g40")
    for tgt in (("2020-05-30", "evening"), ("2020-05-31", "midday"), ("1990-01-01", "midday")):
        p = run_s6(d, SCORED + seal_args(target=tgt), survivors_arg=None)
        out[f"{tgt[0]} {tgt[1]}"] = p.returncode
        check(p.returncode == 5, "G40", f"target {tgt}: exit {p.returncode} (want 5)")
        check("not the draw that follows the history" in p.stderr, "G40", f"target {tgt}: message")
        check(not ledger(d), "G40", f"target {tgt}: a record was appended")
    p = run_s6(d, ["--survivors-scored", "survivors_with_scores.json"])
    out["n7_exit"] = p.returncode
    check(p.returncode == 2 and "--survivors-scored is read only with survivor_source 'scored'"
          in p.stderr, "G40", f"--survivors-scored with intersection: exit {p.returncode}")
    return out


def test_G41_b3_one_move_per_draw():
    """B3 (attack [A3a], [A3b]): consecutive_misses moves once per target draw, when the grade
    line is first written. A rerun on the same version and a back-fill version that adds no new
    draw re-read the old grade (grade_new False) and leave it unchanged. fix 4 (F8): the count is
    derived from the durable grades, so the prior state's 4 is not added to."""
    gap = dkey(100, "evening")
    P = [r for r in V1 if (r["date"], r["session"]) != gap]
    v2 = P + rows_of([EV199])                      # the due draw: 199 evening
    v3 = v2 + rows_of([gap])                       # back-fills an old row; due draw unchanged
    r = make_record(EV199, len(P), excl(y(EV199)), P)
    d = c13_dir("g41", [(P, "v1"), (v2, "v2")], [r])
    prev = {"pipeline_health": {"consecutive_misses": 4, "current_hit_rate": 0.0, "survivor_count": 0}}
    seen = []
    d1, _, _ = run_c13(d, previous=prev)
    seen.append((d1["prediction_validation"].get("grade_state"), d1["prediction_validation"].get("grade_new"),
                 d1["pipeline_health"]["consecutive_misses"]))
    d2, _, _ = run_c13(d)
    seen.append((d2["prediction_validation"].get("grade_state"), d2["prediction_validation"].get("grade_new"),
                 d2["pipeline_health"]["consecutive_misses"]))
    publish(d, v3, "v3", file_sha(v2))
    d3, _, _ = run_c13(d)
    seen.append((d3["prediction_validation"].get("grade_state"), d3["prediction_validation"].get("grade_new"),
                 d3["pipeline_health"]["consecutive_misses"]))
    # fix 4 (F8): the streak is derived in draw order from the primary arm's durable grades (one
    # counted miss -> 1), not carried from the previous diagnostics (the prior 4 is not a grade)
    check(seen[0] == ("GRADED_MISS", True, 1), "G41", f"first grade: {seen[0]}")
    check(seen[1] == ("GRADED_MISS", False, 1), "G41", f"rerun on the same version: {seen[1]}")
    check(seen[2] == ("GRADED_MISS", False, 1), "G41", f"back-fill version: {seen[2]}")
    return {"runs": seen}


# ==================================================================== fix 2 (s11g) =========
def run_c13_cli(d, *extra):
    """Chapter 13 CLI, sealed, in d. With a PCSRC / C13SRC mutant, both modules run from their
    (weakened) source text, written as .src under WORK (never .py)."""
    args = ["--pool-source", "sealed", "--no-archive", *extra]
    c13_path = CODE / "chapter_13_diagnostics.py"
    if MUTANT in PC_SRC_PATCHES or MUTANT in C13_SRC_PATCHES:
        c13 = c13_path.read_text()
        if MUTANT in C13_SRC_PATCHES:
            old, new = C13_SRC_PATCHES[MUTANT]
            if old in c13:
                _mut(MUTANT)
                c13 = c13.replace(old, new)
        msd = WORK / "mut_src"
        msd.mkdir(parents=True, exist_ok=True)
        (msd / f"pool_contract.{MUTANT}.src").write_text(pc_source())
        (msd / f"chapter_13_diagnostics.{MUTANT}.src").write_text(c13)
        boot = ("import sys, os, types; pc=open(sys.argv[1]).read(); c=open(sys.argv[2]).read(); "
                "f=sys.argv[3]; sys.argv=[f]+sys.argv[4:]; sys.path.insert(0, os.path.dirname(f)); "
                "m=types.ModuleType('pool_contract'); m.__file__=os.path.join(os.path.dirname(f), "
                "'pool_contract.py'); sys.modules['pool_contract']=m; "
                "exec(compile(pc, m.__file__+'@src', 'exec'), m.__dict__); "
                "g={'__name__':'__main__','__file__':f}; exec(compile(c, f+'@src', 'exec'), g)")
        cmd = [PY, "-c", boot, str(msd / f"pool_contract.{MUTANT}.src"),
               str(msd / f"chapter_13_diagnostics.{MUTANT}.src"), str(c13_path)] + args
    else:
        cmd = [PY, str(c13_path)] + args
    p = subprocess.run(cmd, cwd=str(d), capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"))
    return p


def tagged(tag, fn, *a, **kw):
    """fix 2: a crash inside a gate's own step is that gate's failure (tagged), so the mutant
    runner credits it: e.g. Chapter 13 stopping on a torn grade line or an unhashable field."""
    try:
        return fn(*a, **kw)
    except AssertionError:
        raise
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"[{tag}] stopped: {type(e).__name__}: {str(e)[:200]}")


def _tree_bytes(d):
    return {str(p.relative_to(d)): (p.read_bytes() if p.is_file() else None)
            for p in sorted(d.rglob("*"))}


def _counter(d):
    p = d / ".previous_diagnostics.json"
    return json.loads(p.read_text())["pipeline_health"]["consecutive_misses"] if p.is_file() else None


def test_G42_dry_run_writes_nothing():
    """B4 (attack-2 [P1]): Chapter 13 --dry-run writes nothing at all (no grade line, no
    diagnostics, no state); the real run after it writes the grade and moves
    consecutive_misses for that miss (fix 4, F8: derived from the grades, so 1)."""
    r = make_record(EV199, len(V1), excl(y(EV199)), V1)
    d = c13_dir("g42", [(V1, "v1"), (A2_ROWS, "a2")], [r])
    prev = {"pipeline_health": {"consecutive_misses": 4, "current_hit_rate": 0.0, "survivor_count": 0}}
    (d / ".previous_diagnostics.json").write_text(json.dumps(prev))
    before = _tree_bytes(d)
    p = run_c13_cli(d, "--dry-run")
    out = {"dry_rc": p.returncode}
    check(p.returncode == 0, "G42", f"dry run exit {p.returncode}: {p.stdout[-400:]}")
    after = _tree_bytes(d)
    changed = sorted(k for k in set(before) | set(after) if before.get(k, b"?") != after.get(k, b"?"))
    out["dry_changed"] = changed
    check(not changed, "G42", f"--dry-run wrote or changed {changed}")
    p = run_c13_cli(d)
    out["real_rc"] = p.returncode
    check(p.returncode == 0, "G42", f"real run exit {p.returncode}: {p.stdout[-400:]}")
    gp = d / "predictions" / "pool_grades.jsonl"
    g = [json.loads(x) for x in gp.read_text().splitlines()] if gp.is_file() else []
    out["grades"] = [st(x) for x in g]
    out["counter"] = _counter(d)
    check(out["grades"] == ["GRADED_MISS"], "G42", f"grades after the real run: {out['grades']}")
    # fix 4 (F8): derived from the durable grades (one counted miss), not prior 4 + 1
    check(out["counter"] == 1, "G42", f"consecutive_misses after dry run + real run: {out['counter']} (want 1)")
    return out


C1_ROWS = [dict(r) for r in V1]
C1_ROWS[5]["draw"] = (C1_ROWS[5]["draw"] + 1) % 1000          # the corrected row (lineage L002)
C2_ROWS = C1_ROWS + rows_of([EV199])
PUB["c1"] = "2000-07-21T14:00:00.000000Z"     # correction lineage, first version, after a2
PUB["c2"] = "2000-07-22T12:00:00.000000Z"     # c1 + (199 evening), predecessor c1
GEN_C1 = "2000-07-21T15:00:00.000000Z"        # sealed on c1, after a2 had published the target


def _b5_dir(name, with_a2):
    d = WORK / "fix2" / name
    if d.exists():
        shutil.rmtree(d)
    (d / "predictions").mkdir(parents=True)
    s1 = publish(d, V1, "v1")
    if with_a2:
        publish(d, A2_ROWS, "a2", s1)                     # L001 publishes the target at 07-21 12:00
    sc1 = publish(d, C1_ROWS, "c1", None)                 # schema §4: a correction, predecessor null
    publish(d, C2_ROWS, "c2", sc1)                        # the grading version, direct successor
    return d, sc1


def test_G43_b5_exact_reads_records():
    """B5 (attack-2 [P2-exact]): the grading version is the producer's direct successor, but
    an older lineage published the target before the seal: ERROR_NOT_FROZEN, unit and through
    Chapter 13. With no such earlier version it grades (frozen_check 'exact'); with no
    publication records at all it is ERROR_SEAL_UNPROVEN (not final)."""
    out = {}
    rec = make_record(EV199, len(C1_ROWS), incl(y(EV199)), C1_ROWS, generated_at=GEN_C1)
    for name, with_a2, want in (("a2_first", True, ("ERROR_NOT_FROZEN", None)),
                                ("no_a2", False, ("GRADED_HIT", "exact"))):
        d, sc1 = _b5_dir(f"g43_{name}", with_a2)
        gid = identity(C2_ROWS, "c2", sc1)
        # fix 4: the outcome-known time is set at c2 (this lineage's intake learned it then), so
        # only the publication records (a2, another lineage) can show the seal was late
        kn = {EV199: PUB["c2"]}
        g = tagged("G43", grade, rec, C2_ROWS, gid, C1_ROWS, publications=PC().Publications([d]),
                   outcome_known=kn)
        out[f"unit_{name}"] = (st(g), g.get("frozen_check"))
        check(out[f"unit_{name}"] == want, "G43", f"unit {name}: {out[f'unit_{name}']} (want {want})")
        (d / "predictions" / "sealed_pools.jsonl").write_text(json.dumps(rec) + "\n")
        # fix 4 (F1): the record's receipt, and outcomes known when first published
        write_receipts(d, [(1, json.dumps(rec), rec["generated_at_utc"])])
        write_known(d, kn)
        _, grades, _ = tagged("G43", run_c13, d)
        out[f"c13_{name}"] = [(st(x), x.get("frozen_check")) for x in grades_for(grades, rec)]
        check(out[f"c13_{name}"] == [want], "G43", f"Chapter 13 {name}: {out[f'c13_{name}']}")
        if not with_a2:
            out["no_records"] = st(grade(rec, C2_ROWS, gid, C1_ROWS, publications=None, outcome_known=kn))
            check(out["no_records"] == "ERROR_SEAL_UNPROVEN", "G43",
                  f"direct successor, no publication records: {out['no_records']}")
    check("ERROR_SEAL_UNPROVEN" not in PC().FINAL_STATES, "G43", "ERROR_SEAL_UNPROVEN is final")
    return out


TORN = b'{"schema": "tfm.e2e.pool_grade.v1", "sta'


def test_G44_torn_grade_line():
    """attack-2 n1 ([P4]): a torn last line in pool_grades.jsonl does not stop Chapter 13: it is
    skipped with a warning, kept in the file, closed with a newline and named by a marker; the
    grade is written; the next run adds nothing and does not stop. A bad line that no marker
    names (a hand edit) is still refused."""
    out = {}
    r = make_record(EV199, len(V1), excl(y(EV199)), V1)
    d = c13_dir("g44", [(V1, "v1"), (A2_ROWS, "a2")], [r])
    gp = d / "predictions" / "pool_grades.jsonl"
    gp.write_bytes(TORN)
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        diag, _, b1 = tagged("G44", run_c13, d)
    out["warned"] = "torn" in err.getvalue()
    check(out["warned"], "G44", "no warning for the torn line")
    check(b1.startswith(TORN + b"\n"), "G44", "the torn bytes were not kept in place")
    lines = b1.split(b"\n")[1:-1]
    objs = [json.loads(x) for x in lines]
    out["after_run1"] = [o.get("schema")[-12:] if o.get("schema") else None for o in objs]
    check(len(objs) == 2 and objs[0].get("torn_line") == 1, "G44", f"no torn-line marker: {out['after_run1']}")
    check(st(objs[1]) == "GRADED_MISS", "G44", f"grade not written: {[st(o) for o in objs]}")
    check((diag.get("sealed_grading") or {}).get("torn_grade_line", {}).get("line") == 1, "G44",
          "sealed_grading does not report the torn line")
    diag2, _, b2 = tagged("G44", run_c13, d)
    out["run2_same_bytes"] = b2 == b1
    check(b2 == b1, "G44", "the second run changed the grade file")
    check(diag2["prediction_validation"].get("grade_state") == "GRADED_MISS", "G44", "second run lost the grade")
    # a bad line in the middle that no marker names is a hand edit: refused
    hand = d / "predictions" / "hand_edited.jsonl"
    hand.write_bytes(lines[1] + b"\n{bad\n" + lines[1] + b"\n")
    try:
        PC()._read_grades(hand)
        refused = False
    except ValueError:
        refused = True
    out["hand_edit_refused"] = refused
    check(refused, "G44", "a bad middle line that no marker names was accepted")
    return out


def test_G45_malformed_ledger_line():
    """attack-2 n2 ([P3]): ledger lines whose target date is a list, session a dict, arm_id a
    list, or dataset_sha256 a list are each refused ERROR_MALFORMED with a reason naming the
    field; the good line beside them is still graded."""
    good = make_record(EV199, len(V1), excl(y(EV199)), V1)
    bads = {}
    for name, mut in (("date_list", lambda o: o["target"].__setitem__("date", [EV199[0]])),
                      ("session_dict", lambda o: o["target"].__setitem__("session", {"s": 1})),
                      ("arm_list", lambda o: o.__setitem__("arm_id", ["step6_k20"])),
                      ("sha_list", lambda o: o.__setitem__("dataset_sha256", [o["dataset_sha256"]]))):
        o = copy.deepcopy(good)
        o["arm_id"] = "step6_bad"
        mut(o)
        bads[name] = seal(o)
    d = c13_dir("g45", [(V1, "v1"), (A2_ROWS, "a2")], [good],
                lines=[json.dumps(b) + "\n" for b in bads.values()])
    _, grades, _ = tagged("G45", run_c13, d)
    out = {"good": [st(g) for g in grades_for(grades, good)]}
    check(out["good"] == ["GRADED_MISS"], "G45", f"good line: {out['good']}")
    want = {"date_list": "target", "session_dict": "target", "arm_list": "arm_id", "sha_list": "dataset_sha256"}
    for i, name in enumerate(bads, 2):
        g = [x for x in grades if x.get("ledger_line") == i]
        out[name] = [(st(x), (x.get("reason") or "")[:60]) for x in g]
        check(len(g) == 1 and st(g[0]) == "ERROR_MALFORMED" and want[name] in (g[0].get("reason") or ""),
              "G45", f"{name}: {out[name]}")
    return out


# ==================================================================== fix 4 (s11i) =========
# Beta X-GRADING-LINK R1: F1 durable seal, F2 torn seal line, F3 lock, F4 arms, F5 orchestrator,
# F6 scored input identity, F7 config-only route, F8 miss counter.
PUB["r3"] = "2000-07-24T12:00:00.000000Z"     # fix 4: a later version for regrades (after v2)
PUB["r2"] = "2000-07-22T12:00:00.000000Z"     # fix 4 (G56): one release holding two new draws
GEN_EARLY = "2000-07-20T10:00:00.000000Z"     # = GEN_OK: built, appended, receipted at once


def _ledger_p(d):
    return d / "predictions" / "sealed_pools.jsonl"


def _rcpt_p(d):
    return d / "predictions" / "sealed_pools.receipts.jsonl"


def _counted(diag):
    return ((diag.get("sealed_grading") or {}).get("summary_current") or {}).get("graded")


def _states_at(grades, line):
    return [st(g) for g in grades if g.get("ledger_line") == line]


def test_G47_f1_delayed_append():
    """F1 (Beta R1 Q1 'durable seal'): a record built before the outcome was published but
    appended after the truth pointer was written must not count. (a) appended with a plain
    append (no seal receipt): not sealed, ERROR_SEAL_UNPROVEN; (b) appended by the real sealer
    after publication: its durable time is after the pointer, ERROR_NOT_FROZEN; (c) unit: the
    compared time is the durable one, not generated_at_utc."""
    out = {}
    hit = rec_next(EV199, incl(y(EV199)))
    # (a) Beta's probe: truth version + pointer first, then a plain append of an early-stamped record
    d = c13_dir("g47a", [(V1, "v1"), (A2_ROWS, "a2")], [])
    for sha, rows in PRODUCERS.items():
        if sha == hit["dataset_sha256"]:
            (d / f"producer-{sha[:12]}.json").write_bytes(json.dumps(rows).encode())
    PC().append_records(_ledger_p(d), [hit])
    diag, grades, _ = tagged("G47", run_c13, d)
    out["plain_append"] = [st(g) for g in grades_for(grades, hit)]
    check(out["plain_append"] == ["ERROR_SEAL_UNPROVEN"], "G47",
          f"a record appended with no durable seal receipt: {out['plain_append']}")
    check(_counted(diag) == 0, "G47", f"counted {_counted(diag)}")
    # (b) the real sealer, after the pointer: durable_utc is now, after a2's publication
    d = c13_dir("g47b", [(V1, "v1"), (A2_ROWS, "a2")], [])
    for sha, rows in PRODUCERS.items():
        if sha == hit["dataset_sha256"]:
            (d / f"producer-{sha[:12]}.json").write_bytes(json.dumps(rows).encode())
    rc = tagged("G47", PC().append_sealed, _ledger_p(d), [hit])
    check(len(rc) == 1 and rc[0]["ledger_line"] == 1, "G47", f"receipt {rc}")
    diag, grades, _ = tagged("G47", run_c13, d)
    out["late_sealed"] = [st(g) for g in grades_for(grades, hit)]
    check(out["late_sealed"] == ["ERROR_NOT_FROZEN"], "G47",
          f"sealed (durably) after the truth pointer: {out['late_sealed']}")
    # (c) unit: same record, generated before; durable time after a2
    P = PC().Publications([d])
    g = grade(hit, A2_ROWS, identity(A2_ROWS, "a2", file_sha(V1)), PRODUCERS[hit["dataset_sha256"]],
              publications=P, sealed_utc="2000-07-21T12:30:00.000000Z")
    out["unit_late"] = st(g)
    check(st(g) == "ERROR_NOT_FROZEN", "G47", f"unit, durable after publication: {st(g)}")
    g = grade(hit, A2_ROWS, identity(A2_ROWS, "a2", file_sha(V1)), PRODUCERS[hit["dataset_sha256"]],
              publications=P, sealed_utc=None)
    out["unit_no_receipt"] = st(g)
    check(st(g) == "ERROR_SEAL_UNPROVEN", "G47", f"unit, no durable time: {st(g)}")
    return out


def test_G48_f1_known_before_release():
    """F1: the outcome was known to TFM (outcome-known log) before the seal, but released
    (published) after it. The window between knowing and releasing is not a forecast window:
    ERROR_NOT_FROZEN, final."""
    rec = rec_next(EV199, incl(y(EV199)))                       # built + sealed 07-20 10:00
    d = c13_dir("g48", [(V1, "v1"), (A2_ROWS, "a2")], [rec], known=False)
    write_known(d, {EV199: "2000-07-20T09:00:00.000000Z"})      # known 1 h before the seal
    diag, grades, _ = tagged("G48", run_c13, d)
    out = {"states": [st(g) for g in grades_for(grades, rec)]}
    check(out["states"] == ["ERROR_NOT_FROZEN"], "G48", f"known before the seal: {out['states']}")
    check("known" in (grades_for(grades, rec)[0].get("reason") or ""), "G48", "reason does not name it")
    check(_counted(diag) == 0, "G48", f"counted {_counted(diag)}")
    check("ERROR_NOT_FROZEN" in PC().FINAL_STATES, "G48", "not final")
    return out


def test_G49_f1_valid_seal_counts():
    """F1: a seal durably appended before the outcome was known and before release still counts,
    and the grade records both times. With no outcome-known entry for the target the grade is
    ERROR_SEAL_UNPROVEN (not final); once the entry exists, a new version grades it."""
    out = {}
    rec = rec_next(EV199, incl(y(EV199)))
    d = c13_dir("g49", [(V1, "v1"), (A2_ROWS, "a2")], [rec], known=False)
    write_known(d, {k: PUB["v1"] for k in KEYS_V1})             # the target is not in it
    diag, grades, _ = tagged("G49", run_c13, d)
    out["no_known_entry"] = [st(g) for g in grades_for(grades, rec)]
    check(out["no_known_entry"] == ["ERROR_SEAL_UNPROVEN"], "G49", f"no known entry: {out['no_known_entry']}")
    check("ERROR_SEAL_UNPROVEN" not in PC().FINAL_STATES, "G49", "unproven is final")
    write_known(d, {EV199: "2000-07-21T11:00:00.000000Z"})      # known after the seal, before a2
    v3 = A2_ROWS + rows_of([dkey(200, "evening")])
    publish(d, v3, "r3", file_sha(A2_ROWS))
    write_known(d, {dkey(200, "evening"): PUB["r3"]})
    diag, grades, _ = tagged("G49", run_c13, d)
    gs = grades_for(grades, rec)
    out["after_known"] = [st(g) for g in gs]
    check(out["after_known"] == ["ERROR_SEAL_UNPROVEN", "GRADED_HIT"], "G49", f"after: {out['after_known']}")
    check(gs[-1].get("seal_durable_utc", "").startswith("2000-07-20T10:00:00")
          and gs[-1].get("outcome_known_utc", "").startswith("2000-07-21T11:00:00"), "G49",
          f"times not recorded: {gs[-1].get('seal_durable_utc')} {gs[-1].get('outcome_known_utc')}")
    # the real sealer: a receipt that predates known and publication counts (time injected)
    d2 = c13_dir("g49b", [(V1, "v1"), (A2_ROWS, "a2")], [])
    for sha, rows in PRODUCERS.items():
        if sha == rec["dataset_sha256"]:
            (d2 / f"producer-{sha[:12]}.json").write_bytes(json.dumps(rows).encode())
    PC().append_sealed(_ledger_p(d2), [rec], _now=lambda: "2000-07-20T10:00:01.000000Z")
    diag2, grades2, _ = tagged("G49", run_c13, d2)
    out["sealer_early"] = [st(g) for g in grades_for(grades2, rec)]
    check(out["sealer_early"] == ["GRADED_HIT"], "G49", f"early durable seal: {out['sealer_early']}")
    check(_counted(diag2) == 1, "G49", f"counted {_counted(diag2)}")
    return out


def test_G50_f2_torn_seal_line():
    """F2: an incomplete or unterminated ledger (or receipt) append never changes which record is
    first for an arm and target, and the first counted decision survives repair. Cases: (A)
    partial object, (B) complete object without its final newline (Beta's probe), each followed by
    two retries with the real sealer; (E) an unterminated line with a receipt; (C) a complete
    receipt without its final newline, then a retry; (D) a repair that makes an earlier line
    sealed after a later line was counted."""
    out = {}
    hit = rec_next(EV199, incl(y(EV199)))
    miss = rec_next(EV199, excl(y(EV199)))
    miss2 = rec_next(EV199, excl(y(EV199), 5))

    def fresh(name):
        d = c13_dir(name, [(V1, "v1"), (A2_ROWS, "a2")], [])
        for sha, rows in PRODUCERS.items():
            if sha == hit["dataset_sha256"]:
                (d / f"producer-{sha[:12]}.json").write_bytes(json.dumps(rows).encode())
        return d

    early = lambda: "2000-07-20T10:00:01.000000Z"
    for case, tail in (("A", json.dumps(hit).encode()[:70]), ("B", json.dumps(hit).encode())):
        d = fresh(f"g50{case}")
        _ledger_p(d).write_bytes(tail)
        diag, grades, _ = tagged("G50", run_c13, d)
        out[f"{case}_run1"] = [st(g) for g in grades if g.get("ledger_line") is not None]
        check(out[f"{case}_run1"] == [], "G50", f"{case}: the open tail was graded: {out[f'{case}_run1']}")
        check(_counted(diag) == 0, "G50", f"{case}: counted {_counted(diag)} before the retry")
        tagged("G50", PC().append_sealed, _ledger_p(d), [miss], _now=early)
        lines = _ledger_p(d).read_bytes().split(b"\n")
        try:
            json.loads(lines[0])
            l1_valid = True
        except ValueError:
            l1_valid = False
        check(not l1_valid, "G50", f"{case}: the closed torn line reads as JSON")
        diag, grades, _ = tagged("G50", run_c13, d)
        out[f"{case}_retry1"] = (_states_at(grades, 1), _states_at(grades, 2), _counted(diag))
        check(_states_at(grades, 1) == ["ERROR_MALFORMED"] and _states_at(grades, 2) == ["GRADED_MISS"]
              and _counted(diag) == 1, "G50", f"{case}: after retry 1 {out[f'{case}_retry1']}")
        tagged("G50", PC().append_sealed, _ledger_p(d), [hit], _now=early)
        diag, grades, _ = tagged("G50", run_c13, d)
        sm = (diag.get("sealed_grading") or {}).get("summary_current") or {}
        out[f"{case}_retry2"] = (_states_at(grades, 3), sm.get("graded"), sm.get("hits"))
        check(_states_at(grades, 3) == ["SUPERSEDED"] and sm.get("graded") == 1 and sm.get("hits") == 0,
              "G50", f"{case}: after retry 2 {out[f'{case}_retry2']}")
    # (E) an unterminated line is never a record, even with a matching receipt
    d = fresh("g50E")
    body = json.dumps(hit)
    _ledger_p(d).write_bytes(body.encode())
    write_receipts(d, [(1, body, hit["generated_at_utc"])])
    diag, grades, _ = tagged("G50", run_c13, d)
    out["E_run1"] = [st(g) for g in grades if g.get("ledger_line") is not None]
    check(out["E_run1"] == [] and _counted(diag) == 0, "G50", f"E: unterminated line graded {out['E_run1']}")
    # (C) a complete receipt without its newline: never a receipt, before or after the retry
    d = fresh("g50C")
    body = json.dumps(hit)
    _ledger_p(d).write_bytes(body.encode() + b"\n")
    rline = json.dumps({"schema": "tfm.e2e.pool_seal_receipt.v1", "ledger_line": 1,
                        "line_sha256": sha256_bytes(body.encode()), "record_sha256": None,
                        "durable_utc": hit["generated_at_utc"]})
    _rcpt_p(d).write_bytes(rline.encode())
    diag, grades, _ = tagged("G50", run_c13, d)
    out["C_run1"] = (_states_at(grades, 1), _counted(diag))
    check(_states_at(grades, 1) == ["ERROR_SEAL_UNPROVEN"] and _counted(diag) == 0, "G50",
          f"C: line 1 with a torn receipt {out['C_run1']}")
    tagged("G50", PC().append_sealed, _ledger_p(d), [miss], _now=early)
    diag, grades, _ = tagged("G50", run_c13, d)        # same grading version: line 1 stays as it was
    out["C_retry"] = (_states_at(grades, 1), _states_at(grades, 2), _counted(diag))
    check(_states_at(grades, 2) == ["GRADED_MISS"] and "GRADED_HIT" not in _states_at(grades, 1)
          and _counted(diag) == 1, "G50", f"C: after the retry {out['C_retry']}")
    # (D) a repair (a valid receipt for line 1 appears later): line 2 was counted first; it stays,
    # when line 1 (still not final) is graded again on the next version
    write_receipts(d, [(1, body, hit["generated_at_utc"])])
    publish(d, A2_ROWS + rows_of([dkey(200, "evening")]), "r3", file_sha(A2_ROWS))
    write_known(d, {dkey(200, "evening"): PUB["r3"]})
    diag, grades, _ = tagged("G50", run_c13, d)
    sm = (diag.get("sealed_grading") or {}).get("summary_current") or {}
    out["D_repair"] = (_states_at(grades, 1), _states_at(grades, 2), sm.get("graded"), sm.get("hits"))
    check(_states_at(grades, 1)[-1:] == ["SUPERSEDED"] and sm.get("graded") == 1 and sm.get("hits") == 0,
          "G50", f"D: the first counted decision moved after repair {out['D_repair']}")
    return out


def _orch(d, fake_db, approvals, arm=None, quiet=True):
    """The real Chapter13Orchestrator.run_cycle in d, sealed, with the DB writer and the approval
    side effects stubbed (Beta R1 probe shape)."""
    import types as _t
    from unittest.mock import patch
    import chapter_13_triggers as T
    O = ORC()
    orch = object.__new__(O.Chapter13Orchestrator)
    orch._diag_kwargs = {"pool_source": "sealed", **({"sealed_arm": arm} if arm else {})}
    orch.use_llm = False
    orch.cycles_completed = 0
    orch._detect_hit_regression = lambda _d: False
    orch._log_cycle = lambda _r: None
    mgr = object.__new__(T.Chapter13TriggerManager)
    mgr.policies = {}
    mgr.cooldown = T.CooldownState()
    mgr.increment_run_counter = lambda: None
    mgr.request_approval = lambda ev: approvals.append(ev)
    orch.trigger_manager = mgr
    cwd = os.getcwd()
    os.chdir(d)
    try:
        Path("optimal_window_config.json").write_text("{}")
        with (contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()), \
                patch.dict("sys.modules", {"database_system": _t.SimpleNamespace(DistributedPRNGDatabase=fake_db)}):
            res = orch.run_cycle()
        diag = json.loads(Path(C13().PREVIOUS_DIAGNOSTICS).read_text())
    finally:
        os.chdir(cwd)
    return res, diag


def ORC():
    """chapter_13_orchestrator, after PC() and C13() (so it binds their, maybe mutated, code);
    ORSRC mutants run it from its source with one line weakened (in memory, never .py)."""
    if "orc" not in _MODS:
        PC()
        C13()
        if MUTANT in ORC_MEM_PATCHES:
            import types as _t
            src = (CODE / "chapter_13_orchestrator.py").read_text()
            old, new = ORC_MEM_PATCHES[MUTANT]
            if old in src:
                _mut(MUTANT)
                src = src.replace(old, new)
            m = _t.ModuleType("chapter_13_orchestrator")
            m.__file__ = str(CODE / "chapter_13_orchestrator.py")
            sys.modules["chapter_13_orchestrator"] = m
            exec(compile(src, m.__file__ + "@src", "exec"), m.__dict__)
        else:
            import chapter_13_orchestrator as m
        _MODS["orc"] = m
    return _MODS["orc"]


def test_G51_f3_one_lock():
    """F3: two invocations on the same paths, one through chapter_13_diagnostics and one through
    the real chapter_13_orchestrator cycle, held so that each would read the same empty grade
    file: exactly one counted grade row is persisted and exactly one caller sees a new event."""
    import threading
    hit = rec_next(EV199, incl(y(EV199)))
    d = c13_dir("g51", [(V1, "v1"), (A2_ROWS, "a2")], [hit])
    mod = PC()
    real_read = mod._read_grades_ex

    def slow_read(*a, **kw):
        r = real_read(*a, **kw)
        time.sleep(0.6)                  # both callers would hold the same snapshot
        return r

    D = C13()
    O = ORC()
    seen = {}
    real_gd = O.generate_diagnostics

    def rec_gd(*a, **kw):
        r = real_gd(*a, **kw)
        seen["orch"] = (r.get("sealed_grading") or {}).get("new_grades")
        return r

    class FakeDB:
        def write_downstream_score(self, **kw):
            return 1

    errs = []

    def via_diag():
        try:
            r = D.generate_diagnostics(pool_source="sealed")
            seen["diag"] = (r.get("sealed_grading") or {}).get("new_grades")
        except Exception as e:  # noqa: BLE001
            errs.append(f"diag: {type(e).__name__}: {e}")

    def via_orch():
        try:
            _orch(d, FakeDB, [], quiet=False)
        except Exception as e:  # noqa: BLE001
            errs.append(f"orch: {type(e).__name__}: {e}")

    mod._read_grades_ex = slow_read
    O.generate_diagnostics = rec_gd
    cwd = os.getcwd()
    saved_out = sys.stdout
    os.chdir(d)
    try:
        with contextlib.redirect_stdout(io.StringIO()):     # one redirect, outside the threads
            ta, tb = threading.Thread(target=via_diag), threading.Thread(target=via_orch)
            ta.start(); time.sleep(0.05); tb.start()
            ta.join(120); tb.join(120)
    finally:
        sys.stdout = saved_out
        os.chdir(cwd)
        mod._read_grades_ex = real_read
        O.generate_diagnostics = real_gd
    check(not errs, "G51", f"an invocation stopped: {errs}")
    rows = [json.loads(x) for x in (d / "predictions" / "pool_grades.jsonl").read_text().splitlines()]
    counted = [g for g in rows if st(g) in ("GRADED_HIT", "GRADED_MISS")]
    out = {"counted_rows": len(counted), "new_events": seen}
    check(len(counted) == 1, "G51", f"{len(counted)} counted rows persisted for one arm and draw")
    check(sorted([seen.get("diag"), seen.get("orch")]) == [0, 1], "G51", f"new events {seen}")
    return out


def test_G52_f4_primary_arm():
    """F4: a two-k call for one draw (arms step6_k20 miss, step6_k1 hit). With the primary arm
    declared, the counted summary has one observation; per-arm results stay separate; the
    cross-arm total is labelled arm-draw pairs. With two arms and none declared nothing counts."""
    miss = rec_next(EV199, excl(y(EV199)))
    hit1 = rec_next(EV199, [y(EV199)], arm="step6_k1")
    out = {}
    d = c13_dir("g52", [(V1, "v1"), (A2_ROWS, "a2")], [miss, hit1])
    diag, _, _ = tagged("G52", run_c13, d, sealed_arm="step6_k20")
    sg = diag.get("sealed_grading") or {}
    sm = sg.get("summary_current") or {}
    out["primary"] = (sg.get("primary_arm"), sm.get("graded"), sm.get("hits"))
    check(sm.get("graded") == 1 and sm.get("hits") == 0, "G52", f"primary summary {out['primary']}")
    ba = sg.get("summary_by_arm") or {}
    out["by_arm"] = {a: (v.get("graded"), v.get("hits")) for a, v in ba.items()}
    check(out["by_arm"] == {"step6_k1": (1, 1), "step6_k20": (1, 0)}, "G52", f"by arm {out['by_arm']}")
    pairs = sg.get("summary_arm_draw_pairs") or {}
    check(pairs.get("unit") == "arm-draw pairs" and pairs.get("graded") == 2, "G52", f"pairs {pairs}")
    check(diag["prediction_validation"].get("grade_state") == "GRADED_MISS", "G52", "due grade not the primary arm's")
    d = c13_dir("g52n", [(V1, "v1"), (A2_ROWS, "a2")], [miss, hit1])
    diag, _, _ = tagged("G52", run_c13, d)
    sg = diag.get("sealed_grading") or {}
    out["undeclared"] = (sg.get("primary_arm"), (sg.get("summary_current") or {}).get("graded"))
    check(sg.get("primary_arm") is None and out["undeclared"][1] == 0, "G52", f"undeclared {out['undeclared']}")
    return out


def test_G53_f5_orchestrator_consumers():
    """F5: in a sealed cycle of the real orchestrator (DB writer and approvals stubbed), a missing
    seal, an abstention and a near-only miss never reach the S140b write-back (so never Step 1's
    warm-start), and the unavailable grades fire no trigger. The near-only miss is a counted miss:
    the hit rate given to the triggers is the membership rate 0.0, not a near-hit score."""
    out = {}
    abst = rec_next(EV199, [], abstain=True, reason="signal_gate")
    near = rec_next(EV199, [(y(EV199) + 1) % 1000])
    for name, recs in (("missing", []), ("abstain", [abst]), ("near_miss", [near])):
        writes, approvals = [], []

        class FakeDB:
            def write_downstream_score(self, **kw):
                writes.append(kw)
                return 1

        d = c13_dir(f"g53_{name}", [(V1, "v1"), (A2_ROWS, "a2")], recs)
        res, diag = tagged("G53", _orch, d, FakeDB, approvals)
        gs = diag["prediction_validation"].get("grade_state")
        trig = res["steps"].get("triggers") or {}
        out[name] = {"state": gs, "s140b_writes": len(writes), "trigger": trig.get("trigger_type"),
                     "skipped": trig.get("skipped"), "approvals": len(approvals),
                     "hit_rate": diag["pipeline_health"].get("current_hit_rate")}
        check(not writes, "G53", f"{name}: S140b received {writes}")
        if name == "near_miss":
            check(gs == "GRADED_MISS", "G53", f"near: {gs}")
            check(diag["pipeline_health"].get("current_hit_rate") == 0.0, "G53",
                  f"near: hit rate {diag['pipeline_health'].get('current_hit_rate')}")
            check(diag["pipeline_health"].get("consecutive_misses") == 1, "G53", "near: streak")
        else:
            check(gs in ("ERROR_MISSING", "ABSTAINED"), "G53", f"{name}: {gs}")
            check(trig.get("skipped") is True and not approvals, "G53",
                  f"{name}: triggers ran on an unavailable grade: {trig.get('trigger_type')}")
    return out


def test_G54_f6_scored_identity():
    """F6 (Beta R1 finding 3, on item 4): with --survivor-source scored, Step 6 refuses scored
    rows whose Step 2 stamp is not the one the model's sidecar recorded (a same-schema foreign
    file), and a model whose label history reaches the target; nothing is sealed. A matching
    pair seals, and the seal records both identities."""
    F = F6()
    out = {}
    base = Path(F["models"]["lightgbm"])

    def models_with(name, step2=None, end_shift=0):
        m = WORK / "s6_models" / name
        if m.exists():
            shutil.rmtree(m)
        shutil.copytree(base, m)
        sc = json.loads((m / "best_model.meta.json").read_text())
        dc = sc.setdefault("data_context", {})
        if step2 is not None:
            dc["step2"] = {"step2_apply": "on", "config_sha256": step2}
        dc["holdout_window"] = dict(dc["holdout_window"], end_draw=dc["holdout_window"]["end_draw"] + end_shift)
        (m / "best_model.meta.json").write_text(json.dumps(sc, indent=2))
        F["models"][name] = str(m)
        return name

    def stamped(sha):
        rows = copy.deepcopy(F["rows"])
        for r in rows:
            md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
            md["step2"] = {"config_sha256": sha, "applied": True}
            r["metadata"] = md
        return rows

    A, B = "a" * 64, "b" * 64
    cases = (("foreign", stamped(A), models_with("w2_b", step2=B), 1),
             ("unstamped_vs_on", None, models_with("w2_b2", step2=B), 1),
             ("label_reaches_target", None, models_with("w2_late", end_shift=1), 1),
             ("match", stamped(B), models_with("w2_b3", step2=B), 0))
    for name, rows, mk, want_rc in cases:
        d = s6_dir(f"g54_{name}", rows)
        p = run_s6(d, SCORED + seal_args(), models=mk, survivors_arg=None)
        led = ledger(d)
        out[name] = {"rc": p.returncode, "records": None if led is None else len(led)}
        if want_rc:
            check(p.returncode == 1 and "STEP 6 REFUSED" in p.stderr and led is None, "G54",
                  f"{name}: rc {p.returncode}, ledger {out[name]['records']}: {p.stderr[-300:]}")
        else:
            check(p.returncode == 0 and led and len(led) == 1, "G54", f"{name}: rc {p.returncode} {p.stderr[-300:]}")
            w = led[0].get("w2_input") or {}
            out[name]["w2_input"] = {k: w.get(k) for k in ("scored_rows_step2_config_sha256",
                                                          "model_step2_config_sha256", "model_label_end_draw")}
            check(w.get("scored_rows_step2_config_sha256") == B and w.get("model_step2_config_sha256") == B
                  and isinstance(w.get("model_label_end_draw"), int), "G54", f"seal lacks identities {w}")
    return out


def test_G55_f7_config_only_scored():
    """F7 (Beta R1 finding 4): survivor_source 'scored' from the config, with --survivors-scored
    and --lottery-history and no source flag, is accepted (dry run and a sealed run); the flag
    spelling is accepted too; the required paths are checked on the effective source."""
    out = {}
    d = s6_dir("g55")
    cfg = json.loads((d / "prediction_config.json").read_text())
    (cfg["prediction"] if isinstance(cfg.get("prediction"), dict) else cfg)["survivor_source"] = "scored"
    (d / "prediction_config.json").write_text(json.dumps(cfg))
    sc = ["--survivors-scored", "survivors_with_scores.json"]
    p = run_s6(d, sc + ["--dry-run"], survivors_arg=None)
    out["config_dry"] = p.returncode
    check(p.returncode == 0, "G55", f"config-only scored, dry run: rc {p.returncode} {p.stderr[-300:]}")
    p = run_s6(d, sc + seal_args(), survivors_arg=None)
    led = ledger(d)
    out["config_sealed"] = (p.returncode, led and led[0]["settings"].get("survivor_source"))
    check(p.returncode == 0 and led and led[0]["settings"].get("survivor_source") == "scored", "G55",
          f"config-only scored, sealed: {out['config_sealed']} {p.stderr[-300:]}")
    d2 = s6_dir("g55_flag")
    p = run_s6(d2, SCORED + ["--dry-run"], survivors_arg=None)
    out["flag_dry"] = p.returncode
    check(p.returncode == 0, "G55", f"flag spelling, dry run: rc {p.returncode}")
    p = run_s6(d, ["--dry-run"], survivors_arg=None)
    out["config_no_scored_path"] = p.returncode
    check(p.returncode == 2 and "--survivors-scored" in p.stderr, "G55",
          f"config scored without --survivors-scored: rc {p.returncode} {p.stderr[-200:]}")
    return out


def test_G56_f8_miss_counter():
    """F8 (Beta R1 Q3): consecutive_misses is derived in draw order from the primary arm's durable
    grades. (a) a fresh state's first miss counts 1; (b) a failure after the grade write (no
    diagnostics save) and a restart give the same count as one clean run; (c) two new draws in
    one release, both misses, count 2."""
    out = {}
    m1 = rec_next(EV199, excl(y(EV199)))
    d = c13_dir("g56a", [(V1, "v1"), (A2_ROWS, "a2")], [m1])
    diag, _, _ = tagged("G56", run_c13, d)
    out["fresh_first_miss"] = diag["pipeline_health"]["consecutive_misses"]
    check(out["fresh_first_miss"] == 1, "G56", f"fresh first miss: {out['fresh_first_miss']}")
    prev = {"pipeline_health": {"consecutive_misses": 4, "current_hit_rate": 0.0, "survivor_count": 0}}
    d = c13_dir("g56b", [(V1, "v1"), (A2_ROWS, "a2")], [m1])
    d1, _, _ = tagged("G56", run_c13, d, previous=prev, save=False)     # grade written, then a crash
    d2, _, _ = tagged("G56", run_c13, d)                                 # restart from the same prior
    out["crash_restart"] = (d1["pipeline_health"]["consecutive_misses"], d2["pipeline_health"]["consecutive_misses"])
    check(out["crash_restart"] == (1, 1), "G56", f"crash after the grade write, restart: {out['crash_restart']}")
    t2 = dkey(200, "midday")
    rel = hist_before(dkey(200, "evening"))
    m2 = rec_next(t2, excl(y(t2)))
    d = c13_dir("g56c", [(V1, "v1"), (rel, "r2")], [m1, m2])
    diag, grades, _ = tagged("G56", run_c13, d)
    out["two_in_one_release"] = (diag["pipeline_health"]["consecutive_misses"],
                                 [st(g) for g in grades if g.get("ledger_line")])
    check(out["two_in_one_release"] == (2, ["GRADED_MISS", "GRADED_MISS"]), "G56",
          f"two new draws in one release: {out['two_in_one_release']}")
    return out


# ============================================================ fix 5 (attack 3) =============
# B1: a whole grade line cut before its newline. B2: with step2_apply off, Step 6 scored rows are
# bound to the model's recorded training input.
def test_G57_b1_whole_grade_tail():
    """attack-3 B1: the last grade line holds a whole JSON object but lost its newline (a write
    cut just after its closing brace). Through the real generate_diagnostics path:
    (a) a dry run reads the cut grade and writes nothing; (b) the next real cycle ends that line
    first (a bare newline, bytes kept), then appends its own grade on a new line: no '}{', every
    line one JSON object, no torn marker, the cut grade and its F2 first_for_key pin kept, all
    counted; (c) a rerun adds nothing and does not raise."""
    out = {}
    m1 = rec_next(EV199, incl(y(EV199)))                          # hit
    t2 = dkey(200, "midday")
    m2 = rec_next(t2, excl(y(t2)))                                # miss
    rel = hist_before(dkey(200, "evening"))
    d = c13_dir("g57", [(V1, "v1"), (rel, "r2")], [m1, m2])
    diag1, g1, b1 = tagged("G57", run_c13, d)
    out["run1"] = [st(g) for g in g1 if g.get("ledger_line")]
    check(out["run1"] == ["GRADED_HIT", "GRADED_MISS"], "FIX", f"run 1 grades {out['run1']}")
    check(_counted(diag1) == 2, "FIX", f"run 1 counted {_counted(diag1)}")
    gp = d / "predictions" / "pool_grades.jsonl"
    cut = b1[:-1]                       # the crash: the closing brace landed, its newline did not
    last = json.loads(cut.rsplit(b"\n", 1)[-1])
    check(cut.endswith(b"}") and last.get("first_for_key") is True, "FIX",
          "the cut line is not a whole first-for-key grade")
    gp.write_bytes(cut)
    # (a) a dry run (write_grades=False): the cut grade is read, the file is not touched
    diag_dry, _, b_dry = tagged("G57", run_c13, d, save=False, write_grades=False)
    out["dry_counted"] = _counted(diag_dry)
    check(b_dry == cut, "G57", "a dry run changed the grade file")
    check(out["dry_counted"] == 2, "G57", f"dry run counted {out['dry_counted']}")
    # (b) the next draw: a third sealed record, a new version holding its outcome
    t3 = dkey(200, "evening")
    m3 = rec_next(t3, incl(y(t3)))                                # hit
    line3 = json.dumps(m3)
    with open(_ledger_p(d), "a") as f:
        f.write(line3 + "\n")
    write_receipts(d, [(3, line3, m3["generated_at_utc"])])
    for sha, rows in PRODUCERS.items():
        if sha == m3["dataset_sha256"]:
            (d / f"producer-{sha[:12]}.json").write_bytes(json.dumps(rows).encode())
    v3 = hist_before(dkey(201, "midday"))
    publish(d, v3, "r3", file_sha(rel))
    write_known(d, {t3: PUB["r3"]})
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        diag2, g2, b2 = tagged("G57", run_c13, d)
    lines = b2.split(b"\n")
    out["glued"] = any(b"}{" in x for x in lines)
    check(not out["glued"], "G57", "the new grade was glued onto the cut line ('}{')")
    check(b2.endswith(b"\n"), "G57", "grade file does not end with a newline")
    check(b2.startswith(cut + b"\n"), "G57", "the cut grade's bytes were not kept in place")
    objs = []
    for i, x in enumerate(lines[:-1], 1):
        try:
            objs.append(json.loads(x))
        except ValueError as e:
            check(False, "G57", f"grade file line {i} is not one JSON object: {e}")
    out["torn_markers"] = sum(o.get("schema") == "tfm.e2e.pool_grade_torn.v1" for o in objs)
    check(out["torn_markers"] == 0, "G57", "the whole cut grade was treated as torn (grade dropped)")
    pins = sorted((g.get("ledger_line"), st(g)) for g in objs if g.get("first_for_key") is True)
    out["pins"] = pins
    check(pins == [(1, "GRADED_HIT"), (2, "GRADED_MISS"), (3, "GRADED_HIT")], "G57",
          f"first_for_key pins {pins}")
    out["counted"] = _counted(diag2)
    out["hits"] = ((diag2.get("sealed_grading") or {}).get("summary_current") or {}).get("hits")
    check(out["counted"] == 3 and out["hits"] == 2, "G57",
          f"counted {out['counted']} hits {out['hits']} (want 3, 2: hit, miss, hit)")
    out["grade_tail_closed"] = (diag2.get("sealed_grading") or {}).get("grade_tail_closed")
    check(out["grade_tail_closed"] == 2, "G57",
          f"sealed_grading.grade_tail_closed {out['grade_tail_closed']} (want line 2)")
    # (c) rerun: no raise, nothing added
    diag3, _, b3 = tagged("G57", run_c13, d)
    check(b3 == b2, "G57", "the rerun changed the grade file")
    check(_counted(diag3) == 3, "G57", f"rerun counted {_counted(diag3)}")
    ex, torn = tagged("G57", PC()._read_grades_ex, gp, warn=False)
    out["reader"] = (len(ex), torn)
    check(torn is None and len(ex) == 3, "G57", f"reader: {len(ex)} grades, torn {torn}")
    return out


def _s6_model(name, *, training_input_file=None, training_rows=None, survivor_count="fixture",
              survivor_path=None, dc_from=None):
    """fix 5 (B2): a copy of the fixture's LightGBM model whose sidecar records a training input.
    training_input_file: write data_context.training_input for that file (as Step 5
    --record-training-input on does, utils/training_input.record_for_file). survivor_count:
    'fixture' keeps F6's survivor_source, None drops it, an int sets it (path survivor_path)."""
    F = F6()
    m = WORK / "s6_models" / name
    if m.exists():
        shutil.rmtree(m)
    shutil.copytree(F["models"]["lightgbm"], m)
    sc = json.loads((m / "best_model.meta.json").read_text())
    dc = sc.setdefault("data_context", {})
    dc.pop("training_input", None)
    if survivor_count is None:
        dc.pop("survivor_source", None)
    elif survivor_count != "fixture":
        dc["survivor_source"] = {"file": "survivors_with_scores.json",
                                 "file_path": survivor_path or "/elsewhere/run_A/survivors_with_scores.json",
                                 "survivor_count": survivor_count}
    if training_input_file is not None:
        from utils.training_input import record_for_file
        dc["training_input"] = record_for_file(training_input_file, training_rows)
    if dc_from is not None:       # fix 6: the binding keys exactly as a real Step 5 sidecar wrote them
        for k in ("training_input", "survivor_source"):
            if k in dc_from:
                dc[k] = copy.deepcopy(dc_from[k])
            else:
                dc.pop(k, None)
    (m / "best_model.meta.json").write_text(json.dumps(sc, indent=2))
    F["models"][name] = str(m)
    return name


def _foreign(rows, n=20):
    """attack-3 r3: another generation's scored rows: same schema, 20 rows, every seed different."""
    f = copy.deepcopy(rows[:n])
    for i, r in enumerate(f):
        r["seed"] = int(r["seed"]) + 7919 * (i + 1)
    return f


def test_G58_b2_scored_rows_bound_to_training_input():
    """attack-3 B2 (Beta R1 finding 3): with step2_apply off (rows unstamped, no
    data_context.step2), Step 6 --survivor-source scored binds the rows to the model's recorded
    training input. Refused (rc 1, 'STEP 6 REFUSED', nothing sealed): the attack's 20-row foreign
    set under today's sidecar (survivor_source.survivor_count 41 at another path, the attack's
    own shape) and under a training_input sidecar; a same-count set with one feature changed
    under a training_input sidecar; a sidecar that records neither. Sealed: the model's own rows
    under both sidecar shapes, the binding written into w2_input. F6 (Step 2 on) stays G54."""
    F = F6()
    rows = F["rows"]
    out = {"model_rows": len(rows)}
    check(len(rows) == 41, "FIX", f"the fixture has {len(rows)} rows, the attack's has 41")
    foreign = _foreign(rows)
    check(len(foreign) == 20 and not ({int(r["seed"]) for r in rows} & {int(r["seed"]) for r in foreign}),
          "FIX", "the foreign set is not 20 rows with every seed different")
    tweaked = copy.deepcopy(rows)
    k0 = sorted(tweaked[0]["features"])[0]
    tweaked[0]["features"][k0] = float(tweaked[0]["features"][k0]) + 0.5
    # the own scored file, as s6_dir writes it; the training_input record is of these bytes
    own_dir = s6_dir("g58_own_file", rows)
    own_file = own_dir / "survivors_with_scores.json"
    # today's sidecar shapes first (they need nothing new), then the training_input record
    attack_shape = lambda: _s6_model("g58_count41", survivor_count=41)
    bare = lambda: _s6_model("g58_bare", survivor_count=None)
    ti_model = lambda: _s6_model("g58_ti", training_input_file=own_file, training_rows=len(rows))
    cases = (("foreign20_today_sidecar", foreign, attack_shape, 1, None),
             ("own_today_sidecar", rows, attack_shape, 0, "survivor_count_only"),
             ("sidecar_records_nothing", rows, bare, 1, None),
             ("foreign20_training_input", foreign, ti_model, 1, None),
             ("same_count_feature_changed", tweaked, ti_model, 1, None),
             ("own_training_input", rows, ti_model, 0, "training_input"))
    for name, rws, make, want_rc, want_binding in cases:
        mk = make()
        d = s6_dir(f"g58_{name}", rws)
        p = run_s6(d, SCORED + seal_args() + ["--schema-check", "fail"], models=mk, survivors_arg=None)
        led = ledger(d)
        out[name] = {"rc": p.returncode, "records": None if led is None else len(led)}
        if want_rc:
            out[name]["reason"] = next((x for x in p.stderr.splitlines() if "STEP 6 REFUSED" in x), "")[:200]
            check(p.returncode == 1 and "STEP 6 REFUSED" in p.stderr and led is None, "G58",
                  f"{name}: rc {p.returncode}, ledger {out[name]['records']}: {p.stderr[-300:]}")
        else:
            check(p.returncode == 0 and led and len(led) == 1, "G58",
                  f"{name}: rc {p.returncode}: {p.stderr[-300:]}")
            b = (led[0].get("w2_input") or {}).get("training_input_binding") or {}
            out[name]["binding"] = {k: b.get(k) for k in ("binding", "rows", "file_path_match")}
            check(b.get("binding") == want_binding and b.get("rows") == len(rows)
                  and b.get("scored_file_sha256") == PC().sha256_file(d / "survivors_with_scores.json"),
                  "G58", f"{name}: binding {b}")
    return out


def run_s5(d, extra, survivors, base_src=None):
    """fix 5 (B2): Step 5's real CLI (meta_prediction_optimizer_anti_overfit.py from CODE), cwd d
    (outside the repo), CPU, one trial, its own study db. Under an MPOSRC mutant the parent runs
    from a .src copy with one line weakened (never .py); compare-models children run the file."""
    d.mkdir(parents=True, exist_ok=True)
    lot = d / "lottery.json"
    lot.write_text(json.dumps(list(range(300))))
    (d / "holdout_history.json").write_text(json.dumps(list(range(60))))  # [R1-6] holdout file Step 5 reads (cwd d)
    path = CODE / "meta_prediction_optimizer_anti_overfit.py"
    args = ["--survivors", str(survivors), "--lottery-data", str(lot), "--trials", "1",
            "--k-folds", "2", "--holdout-draws", "60", "--study-name", "fix5_s5",
            "--storage", f"sqlite:///{d / 'optuna.db'}"] + list(extra)
    src_file = path
    if base_src is not None:      # fix 6 (G61): main's Step 5 source (.src), no mutant applied
        src_file = base_src
    elif MUTANT in MPO_SRC_PATCHES:
        old, new = MPO_SRC_PATCHES[MUTANT]
        src = path.read_text()
        if old in src:
            _mut(MUTANT)
            src = src.replace(old, new)
        src_file = WORK / "mut_src" / f"meta_prediction_optimizer_anti_overfit.{MUTANT}.src"
        src_file.parent.mkdir(parents=True, exist_ok=True)
        src_file.write_text(src)
    boot = ("import sys; src=open(sys.argv[1]).read(); f=sys.argv[2]; sys.argv=[f]+sys.argv[3:]; "
            "import os; sys.path.insert(0, os.path.dirname(f)); g={'__name__':'__main__','__file__':f}; "
            "exec(compile(src, f+'@src', 'exec'), g)")
    cmd = [PY, "-c", boot, str(src_file), str(path)] + args
    p = subprocess.run(cmd, cwd=str(d), capture_output=True, text=True, timeout=1800,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="", S88_FORCE_LGBM_CPU="1",
                                PYTHONDONTWRITEBYTECODE="1"))
    (d / "cli.txt").write_text(f"argv {cmd}\nrc {p.returncode}\n--- stdout\n{p.stdout[-20000:]}\n"
                               f"--- stderr\n{p.stderr[-20000:]}")
    return p


def test_G59_b2_step5_records_training_input():
    """attack-3 B2, Step 5 side, through Step 5's real CLI on the fixture's scored file. fix 6
    (owner ruling 2026-11-29 21:00): the default is on.
    (a) no switch and --record-training-input on: data_context.training_input = {schema, file,
    file_sha256 of the --survivors file, rows loaded}; off: no training_input (nothing written);
    the rest of data_context is the same in all three (fingerprint unchanged);
    (b) --compare-models with no switch: the kept sidecar (models/reinforcement) carries the
    record; --compare-models with off: the switch reaches the per-model children, so the kept
    sidecar has none (a child left on its own default would write it);
    (c) Step 6's binding accepts that real record for the file it names and refuses it for the
    attack's 20-row foreign set."""
    F = F6()
    sv = F["fx"] / "survivors_with_scores.json"
    out = {}
    side = {}
    for name, extra in (("default", ["--model-type", "lightgbm"]),
                        ("off", ["--model-type", "lightgbm", "--record-training-input", "off"]),
                        ("on", ["--model-type", "lightgbm", "--record-training-input", "on"]),
                        ("compare_default", ["--compare-models"]),
                        ("compare_off", ["--compare-models", "--record-training-input", "off"])):
        d = WORK / "s5" / name
        if d.exists():
            shutil.rmtree(d)
        if not name.startswith("compare"):
            extra = extra + ["--output-dir", str(d / "models")]
        p = run_s5(d, extra, sv)
        out[name] = {"rc": p.returncode}
        check(p.returncode == 0, "G59", f"Step 5 {name}: rc {p.returncode}: {p.stderr[-400:]}")
        sp = (d / "models" / "best_model.meta.json") if not name.startswith("compare") else \
            (d / "models" / "reinforcement" / "best_model.meta.json")
        check(sp.is_file(), "G59", f"Step 5 {name}: no sidecar at {sp}")
        side[name] = json.loads(sp.read_text()).get("data_context") or {}
        out[name]["training_input"] = side[name].get("training_input")
    from utils.training_input import SCHEMA
    want = {"schema": SCHEMA, "file": sv.name, "file_sha256": PC().sha256_file(sv),
            "rows": len(json.loads(sv.read_text()))}
    check(side["default"].get("training_input") == want, "G59",
          f"no switch (default on): training_input {side['default'].get('training_input')} != {want}")
    ti = side["on"].get("training_input")
    check(ti == want, "G59", f"--record-training-input on: training_input {ti} != {want}")
    check("training_input" not in side["off"], "G59",
          "--record-training-input off wrote training_input (off must write nothing)")
    strip = lambda dc: {k: v for k, v in dc.items() if k not in ("training_input", "timestamp")}
    check(strip(side["on"]) == strip(side["off"]) == strip(side["default"]), "G59",
          "data_context changed beyond training_input")
    check(side["compare_default"].get("training_input") == want, "G59",
          f"compare-models, no switch: kept sidecar training_input {side['compare_default'].get('training_input')}")
    check("training_input" not in side["compare_off"], "G59",
          "compare-models with off: the kept sidecar carries training_input (the children did not get off)")
    pg = _pg_from_source("pg_fix5_g59")
    b = tagged("G59", pg._w2_training_input_binding, want["rows"], {"training_input": ti}, str(sv))
    out["own_binding"] = b.get("binding")
    check(b.get("binding") == "training_input", "G59", f"own file binding {b}")
    fd = WORK / "s5" / "foreign"
    fd.mkdir(parents=True, exist_ok=True)
    (fd / "survivors_with_scores.json").write_text(json.dumps(_foreign(F["rows"])))
    try:
        pg._w2_training_input_binding(20, {"training_input": ti}, str(fd / "survivors_with_scores.json"))
        refused = False
    except ValueError:
        refused = True
    out["foreign_refused"] = refused
    check(refused, "G59", "Step 6 binding accepted the foreign set against a real Step 5 record")
    return out


# ------------------------------------------------ fix 6 (2026-11-29, s17c) ---------------
G60_PINS = [(1, "GRADED_HIT"), (2, "GRADED_MISS"), (3, "GRADED_HIT")]


def _g60_inputs(d, rel):
    """The next draw (G57's cycle 2): a third sealed record and a version holding its outcome."""
    t3 = dkey(200, "evening")
    m3 = rec_next(t3, incl(y(t3)))                                # hit
    line3 = json.dumps(m3)
    with open(_ledger_p(d), "a") as f:
        f.write(line3 + "\n")
    write_receipts(d, [(3, line3, m3["generated_at_utc"])])
    for sha, rows in PRODUCERS.items():
        if sha == m3["dataset_sha256"]:
            (d / f"producer-{sha[:12]}.json").write_bytes(json.dumps(rows).encode())
    v3 = hist_before(dkey(201, "midday"))
    publish(d, v3, "r3", file_sha(rel))
    write_known(d, {t3: PUB["r3"]})


def _g60_closing(full, start):
    """The torn-line closing the run wrote at byte `start` of its grade file: an optional newline,
    then the marker lines. Returns (closing bytes, marker objects)."""
    i = start + (1 if full[start:start + 1] == b"\n" else 0)
    markers = []
    while True:
        j = full.find(b"\n", i)
        if j < 0:
            break
        try:
            o = json.loads(full[i:j])
        except ValueError:
            break
        if o.get("schema") != "tfm.e2e.pool_grade_torn.v1":
            break
        markers.append(o)
        i = j + 1
    return full[start:i], markers


def _g60_state(tmpl, tag, state):
    """Restore the crash state, run the next real cycle, then a rerun. Returns a verdict dict."""
    d = WORK / "c13" / f"g60_{tag}"
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(tmpl, d)
    gp = d / "predictions" / "pool_grades.jsonl"
    gp.write_bytes(state)
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            diag, _, b = run_c13(d)
            diag2, _, b2 = run_c13(d)
            ex, torn = PC()._read_grades_ex(gp, warn=False)
    except Exception as e:  # noqa: BLE001 — the crash is the finding
        return {"ok": False, "why": f"{type(e).__name__}: {str(e)[:200]}"}, None
    objs, badl = [], 0
    for x in b.split(b"\n")[:-1]:
        try:
            objs.append(json.loads(x))
        except ValueError:
            badl += 1
    pins = sorted((o.get("ledger_line"), st(o)) for o in objs
                  if o.get("first_for_key") is True and o.get("schema") != "tfm.e2e.pool_grade_torn.v1")
    sm = (diag.get("sealed_grading") or {}).get("summary_current") or {}
    v = {"counted": _counted(diag), "hits": sm.get("hits"), "pins": pins,
         "glued": any(b"}{" in x for x in b.split(b"\n")), "kept": b.startswith(state),
         "rerun_same": b2 == b, "rerun_counted": _counted(diag2), "reader_torn": torn,
         "reader_grades": len(ex)}
    v["ok"] = (v["counted"] == 3 and v["hits"] == 2 and pins == G60_PINS and not v["glued"]
               and v["kept"] and v["rerun_same"] and v["rerun_counted"] == 3 and torn is None
               and b.endswith(b"\n"))
    if not v["ok"]:
        v["why"] = {k: v[k] for k in ("counted", "hits", "pins", "glued", "kept", "rerun_same",
                                      "rerun_counted", "reader_torn")}
    return v, b


def test_G60_x1_cut_inside_torn_closer():
    """attack-5 X1 (s17b ATTACK_GRADING_FIX5 target 1; repro a5_r4): G57's draws, but cycle 1's
    last grade line is cut mid-object (the fix-2 torn shape, a5_r1 family B). The next real cycle
    closes it: newline + a marker naming line 2, then its grades. The machine is stopped at EVERY
    byte inside that closing (0 .. all of it): each state is restored and the next real cycle and
    a rerun run through generate_diagnostics. Each must not raise, keep the state's bytes, glue
    nothing, count 3 with 2 hits, keep the F2 first_for_key pins (1 HIT) (2 MISS) (3 HIT), and
    the rerun adds nothing. Then one state cut inside the marker is closed again by that next
    run (two markers: the torn grade and the cut marker); every byte inside THAT closing is cut
    the same way. Last, a bad line with a grade after it (a hand edit) is still refused, with or
    without markers in between."""
    out = {}
    m1 = rec_next(EV199, incl(y(EV199)))                          # hit
    t2 = dkey(200, "midday")
    m2 = rec_next(t2, excl(y(t2)))                                # miss
    rel = hist_before(dkey(200, "evening"))
    d = c13_dir("g60", [(V1, "v1"), (rel, "r2")], [m1, m2])
    diag1, g1, b1 = tagged("G60", run_c13, d)
    out["run1"] = [st(g) for g in g1 if g.get("ledger_line")]
    check(out["run1"] == ["GRADED_HIT", "GRADED_MISS"], "FIX", f"run 1 grades {out['run1']}")
    last_start = b1[:-1].rfind(b"\n") + 1
    cut = b1[:last_start + (len(b1) - last_start) // 2]           # line 2 cut mid-object
    try:
        json.loads(cut[last_start:])
        check(False, "FIX", "the cut line still parses")
    except ValueError:
        pass
    gp = d / "predictions" / "pool_grades.jsonl"
    gp.write_bytes(cut)
    _g60_inputs(d, rel)
    tmpl = WORK / "c13" / "g60_tmpl"
    if tmpl.exists():
        shutil.rmtree(tmpl)
    shutil.copytree(d, tmpl)
    # the clean next cycle, to learn the closing's bytes
    v_full, full = _g60_state(tmpl, "full", cut)
    check(v_full["ok"], "G60", f"the uncut next cycle: {v_full.get('why')}")
    closing, markers = _g60_closing(full, len(cut))
    out["closing_bytes"] = len(closing)
    check(closing.startswith(b"\n") and [(o.get("torn_line")) for o in markers] == [2], "G60",
          f"closing {closing[:80]!r}: markers {[o.get('torn_line') for o in markers]} (want a newline, then line 2's)")
    bad = []
    for n in range(len(closing) + 1):
        v, _ = _g60_state(tmpl, f"c{n}", cut + closing[:n])
        if not v["ok"]:
            bad.append((n, v.get("why")))
    out["states"] = len(closing) + 1
    out["not_clean"] = len(bad)
    check(not bad, "G60", f"{len(bad)}/{len(closing) + 1} cuts inside the closing not recovered; "
                          f"first {bad[:2]}")
    # a cut inside the marker: the next run closes the torn grade AND the cut marker
    k = 1 + (len(closing) - 1) // 2
    state1 = cut + closing[:k]
    v1, full1 = _g60_state(tmpl, "nested_full", state1)
    check(v1["ok"], "G60", f"cut at closing byte {k}: {v1.get('why')}")
    closing1, markers1 = _g60_closing(full1, len(state1))
    out["nested_closing_bytes"] = len(closing1)
    out["nested_markers"] = [o.get("torn_line") for o in markers1]
    check(out["nested_markers"] == [2, 3], "G60",
          f"re-closing names {out['nested_markers']} (want the torn grade, line 2, and the cut marker, line 3)")
    bad1 = []
    for n in range(len(closing1) + 1):
        v, _ = _g60_state(tmpl, f"n{n}", state1 + closing1[:n])
        if not v["ok"]:
            bad1.append((n, v.get("why")))
    out["nested_states"] = len(closing1) + 1
    out["nested_not_clean"] = len(bad1)
    check(not bad1, "G60", f"{len(bad1)}/{len(closing1) + 1} cuts inside the re-closing not recovered; "
                           f"first {bad1[:2]}")
    # still refused: a bad line with a grade after it (a hand edit), with or without markers between
    g_line = full.split(b"\n")[0]
    mk = closing.split(b"\n")[1]
    refused = {}
    for name, body in (("bad_then_grade", g_line + b"\n{bad\n" + g_line + b"\n"),
                       ("bad_marker_then_grade", g_line + b"\n{bad\n" + mk + b"\n" + g_line + b"\n")):
        hp = d / "predictions" / f"g60_{name}.jsonl"
        hp.write_bytes(body)
        try:
            PC()._read_grades_ex(hp, warn=False)
            refused[name] = False
        except ValueError:
            refused[name] = True
    out["hand_edit_refused"] = refused
    check(all(refused.values()), "G60", f"a bad line with a grade after it was accepted: {refused}")
    return out


def _main_step5_src():
    """fix 6 (G61): main 12751d0's Step 5 file, from git (written as .src, never .py)."""
    dst = WORK / "mut_src" / "meta_prediction_optimizer_anti_overfit.main_12751d0.src"
    if not dst.is_file():
        p = subprocess.run(["git", "-C", str(REPO), "show", "12751d0:meta_prediction_optimizer_anti_overfit.py"],
                           capture_output=True)
        if p.returncode != 0:
            raise Missing(f"git show 12751d0:meta_prediction_optimizer_anti_overfit.py: {p.stderr[-200:]}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(p.stdout)
    return dst


_G61_VOLATILE = {"timestamp", "created_at", "saved_at", "duration_seconds", "training_duration",
                 "start_time", "end_time", "generated_at", "elapsed", "study_name", "storage"}


def _g61_flat(o, path=""):
    """{dotted path: value} of a sidecar, wall-clock keys dropped."""
    if isinstance(o, dict):
        r = {}
        for k, v in o.items():
            if k in _G61_VOLATILE or k.endswith("_utc"):
                continue
            r.update(_g61_flat(v, f"{path}.{k}"))
        return r
    return {path: o}


def test_G61_default_sidecar_equals_main():
    """fix 6 (attack-5 test gap 2): Step 5's default sidecar (no switch) equals the sidecar main
    12751d0's Step 5 writes on the same input, except data_context.training_input: the same keys
    at every level, data_context equal key by key (timestamp aside), and every other value equal
    unless it differs between two runs of main itself or is a training_metrics score (training
    noise: the control). The new key
    is the fix-5 record of the --survivors file. Real CLI, single lightgbm, CPU."""
    F = F6()
    sv = F["fx"] / "survivors_with_scores.json"
    base = _main_step5_src()
    out = {}
    side = {}
    for name, b in (("main_a", base), ("main_b", base), ("new_default", None)):
        d = WORK / "s5" / f"g61_{name}"
        if d.exists():
            shutil.rmtree(d)
        p = run_s5(d, ["--model-type", "lightgbm", "--output-dir", str(d / "models")], sv, base_src=b)
        check(p.returncode == 0, "G61", f"Step 5 {name}: rc {p.returncode}: {p.stderr[-400:]}")
        sp = d / "models" / "best_model.meta.json"
        check(sp.is_file(), "G61", f"Step 5 {name}: no sidecar")
        side[name] = json.loads(sp.read_text())
    from utils.training_input import SCHEMA
    want = {"schema": SCHEMA, "file": sv.name, "file_sha256": PC().sha256_file(sv),
            "rows": len(json.loads(sv.read_text()))}
    new = copy.deepcopy(side["new_default"])
    ti = (new.get("data_context") or {}).pop("training_input", None)
    out["training_input"] = ti
    # [hash policy B4, 2026-12-02] data_context.lottery_data (sha256 of --lottery-data) is new and
    # main never writes it; set aside here, gated in tests/test_hash_policy_b1_b6.py (B4)
    (new.get("data_context") or {}).pop("lottery_data", None)
    # [R1-6, 2026-12-05] data_context.holdout_data (the --holdout-history file the holdout_window
    # is taken from) is new and main never writes it; set aside here, gated in
    # tests/test_r16_holdout_window.py. The holdout_window itself is still compared (60 = 60).
    (new.get("data_context") or {}).pop("holdout_data", None)
    check(ti == want, "G61", f"default sidecar training_input {ti} != {want}")
    check("training_input" not in (side["main_a"].get("data_context") or {}), "FIX",
          "main's Step 5 wrote training_input")
    fa, fb, fn = _g61_flat(side["main_a"]), _g61_flat(side["main_b"]), _g61_flat(new)
    # training noise: what differs between main's two runs, and the fit scores (the 80/20 split is
    # unseeded, docs/CHAPTER_6_AUDIT.md:140; measured, attack-5 a5_r3: only r2/train_mae/val_mae move)
    noise = sorted(k for k in set(fa) | set(fb) | set(fn)
                   if fa.get(k) != fb.get(k) or k.startswith(".training_metrics."))
    out["control_noise"] = noise
    check(not [k for k in noise if k.startswith(".data_context")], "FIX",
          f"main's data_context differs run to run: {noise}")
    only = sorted(set(fa) ^ set(fn))
    out["only_in_one"] = only
    check(not only, "G61", f"keys only in one of main / new default: {only[:8]}")
    dcm = {k: v for k, v in (side["main_a"].get("data_context") or {}).items() if k != "timestamp"}
    dcn = {k: v for k, v in (new.get("data_context") or {}).items() if k != "timestamp"}
    # survivor_source.file_path names the --survivors file: the same path in both runs
    differ_dc = sorted(k for k in set(dcm) | set(dcn) if dcm.get(k) != dcn.get(k))
    out["data_context_differs"] = differ_dc
    check(not differ_dc, "G61", f"data_context differs from main's beyond training_input: {differ_dc}")
    differ = sorted(k for k in fa if k not in noise and fa.get(k) != fn.get(k))
    out["values_differ"] = differ
    check(not differ, "G61", f"values differ from main's (outside run-to-run noise): {differ[:8]}")
    return out


def test_G62_default_sidecar_refuses_rescored():
    """fix 6 (attack-5 test gap 3, the a5_r2 probe shape): Step 5 run with no switch on the scored
    file Step 6 reads writes the default sidecar; with its binding keys (training_input,
    survivor_source as written), a same-count rescored file (every feature value changed, the
    same seeds, the same 41 rows) is refused at Step 6 (rc 1, STEP 6 REFUSED, nothing sealed),
    and the own file seals bound by training_input. Control: the same sidecar without
    training_input (what main or --record-training-input off writes) seals the rescored file by
    count only, so the refusal is the default's doing."""
    F = F6()
    rows = F["rows"]
    out = {"rows": len(rows)}
    own_dir = s6_dir("g62_own_file", rows)
    own_file = own_dir / "survivors_with_scores.json"
    d5 = WORK / "s5" / "g62_default"
    if d5.exists():
        shutil.rmtree(d5)
    p = run_s5(d5, ["--model-type", "lightgbm", "--output-dir", str(d5 / "models")], own_file)
    check(p.returncode == 0, "G62", f"Step 5 default: rc {p.returncode}: {p.stderr[-400:]}")
    dc = json.loads((d5 / "models" / "best_model.meta.json").read_text()).get("data_context") or {}
    out["step5_training_input"] = dc.get("training_input")
    check(isinstance(dc.get("training_input"), dict), "G62",
          "Step 5 with no switch wrote no data_context.training_input")
    resc = copy.deepcopy(rows)
    nchg = 0
    for r in resc:
        for k, v in list(r["features"].items()):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                r["features"][k] = float(v) * 1.5 + 0.25
                nchg += 1
    out["features_changed"] = nchg
    check(nchg > 0 and [r["seed"] for r in resc] == [r["seed"] for r in rows], "FIX",
          "the rescored copy changed no feature or moved a seed")
    dc_off = {k: v for k, v in dc.items() if k != "training_input"}
    cases = (("rescored_default", resc, dc, 1, None),
             ("own_default", rows, dc, 0, "training_input"),
             ("rescored_off_control", resc, dc_off, 0, "survivor_count_only"))
    for name, rws, dcf, want_rc, want_binding in cases:
        mk = _s6_model(f"g62_{name}", dc_from=dcf)
        d = s6_dir(f"g62_{name}", rws)
        p = run_s6(d, SCORED + seal_args() + ["--schema-check", "fail"], models=mk, survivors_arg=None)
        led = ledger(d)
        out[name] = {"rc": p.returncode, "records": None if led is None else len(led)}
        if want_rc:
            out[name]["reason"] = next((x for x in p.stderr.splitlines() if "STEP 6 REFUSED" in x), "")[:200]
            check(p.returncode == 1 and "STEP 6 REFUSED" in p.stderr and led is None, "G62",
                  f"{name}: rc {p.returncode}, ledger {out[name]['records']}: {p.stderr[-300:]}")
        else:
            check(p.returncode == 0 and led and len(led) == 1, "G62" if name.startswith("own") else "FIX",
                  f"{name}: rc {p.returncode}: {p.stderr[-300:]}")
            b = (led[0].get("w2_input") or {}).get("training_input_binding") or {}
            out[name]["binding"] = b.get("binding")
            check(b.get("binding") == want_binding, "G62" if name.startswith("own") else "FIX",
                  f"{name}: binding {b}")
    return out


# ==================================================================== runner ==============
def _pg_from_source(name):
    """prediction_generator from CODE's source, run in memory (PGSRC mutant applied); no file."""
    import types
    src = (CODE / "prediction_generator.py").read_text()
    if MUTANT in PG_SRC_PATCHES:
        old, new = PG_SRC_PATCHES[MUTANT]
        if old in src:
            _mut(MUTANT)
            src = src.replace(old, new)
    mod = types.ModuleType(name)
    mod.__file__ = str(CODE / "prediction_generator.py")
    exec(compile(src, str(CODE / "prediction_generator.py"), "exec"), mod.__dict__)
    return mod


def test_G46_unbound_survivor_skip():
    """fix 3: _get_survivor_skip called unbound with self=None (utils/step1_screen.py:299,
    scripts/diagnostics/e2e_step5_ranker.py:181) or on a stub with no config gives today's
    result (the 'intersection' rule: skip, metadata.skip, features.skip_hypothesis, fallback),
    equal to the baseline module's; and the real caller, the Step 1 screen's _skips, runs.
    A config with survivor_source 'scored' still takes the Step 3 rule."""
    import types
    from holdout_quality import get_survivor_skip
    cur = _pg_from_source("pg_fix3_current")
    base = load_baseline_module("prediction_generator.py", "pg_fix3_baseline")
    fb = 9
    cases = [{"seed": 1, "skip": 7}, {"seed": 2, "metadata": {"skip": 4}},
             {"seed": 3, "features": {"skip_hypothesis": 3}}, {"seed": 4, "features": {}},
             {"seed": 5, "skip": 0, "features": {"skip_best": 6.0}}, 5]
    want_rule = [7, 4, 3, fb, 0, fb]
    want = [base.PredictionGenerator._get_survivor_skip(None, copy.deepcopy(c), fb) for c in cases]
    check(want == want_rule, "FIX", f"baseline {want} != rule {want_rule}")
    for label, slf in (("None", None), ("no-config stub", types.SimpleNamespace()),
                       ("config None", types.SimpleNamespace(config=None)),
                       ("default config", types.SimpleNamespace(config=cur.PredictionConfig()))):
        got = [tagged("G46", cur.PredictionGenerator._get_survivor_skip, slf, copy.deepcopy(c), fb)
               for c in cases]
        check(got == want, "G46", f"self={label}: {got} != today's {want}")
    # the real caller: Step 1 screen's _skips (imports PredictionGenerator at call time)
    import utils.step1_screen as S1
    recs = [c for c in cases if isinstance(c, dict)]
    saved = sys.modules.get("prediction_generator")
    sys.modules["prediction_generator"] = cur
    try:
        got = tagged("G46", S1.ScreenPlan._skips, types.SimpleNamespace(settings={"default_skip": fb}), recs)
    finally:
        if saved is not None:
            sys.modules["prediction_generator"] = saved
        else:
            sys.modules.pop("prediction_generator", None)
    check(got == want[:len(recs)], "G46", f"step1_screen _skips {got} != today's {want[:len(recs)]}")
    # W2 still on when asked for
    scfg = cur.PredictionConfig()
    scfg.survivor_source = "scored"
    r = {"seed": 6, "skip": 7, "features": {"skip_best": 6.0}}
    got_s = cur.PredictionGenerator._get_survivor_skip(types.SimpleNamespace(config=scfg), r, fb)
    check(got_s == get_survivor_skip(r["features"]) == 6, "G46", f"scored rule gave {got_s}")
    return {"today": want, "scored": got_s}


GATES = [v for k, v in sorted(globals().items()) if k.startswith("test_G") and callable(v)]


def classify(e):
    if isinstance(e, Missing) or isinstance(e, ModuleNotFoundError):
        return "MISSING"
    if isinstance(e, Interface):
        return "INTERFACE"
    if isinstance(e, AssertionError):
        return "BEHAVIOUR"
    return "CRASH"


def run_gate(fn):
    try:
        res = fn()
        return {"gate": fn.__name__, "status": "PASS", "detail": res}
    except Exception as e:  # noqa: BLE001 — every outcome is reported, none hidden
        tb = traceback.format_exc(limit=3)
        return {"gate": fn.__name__, "status": "FAIL", "class": classify(e),
                "error": f"{type(e).__name__}: {e}"[:600], "tb": tb[-800:] if classify(e) == "CRASH" else None}


def _gate_id(fn):
    return fn.__name__.split("_")[1]


def main(argv):
    WORK.mkdir(parents=True, exist_ok=True)
    if "--mutants" in argv:
        i = argv.index("--mutants")
        only = argv[i + 1].split(",") if i + 1 < len(argv) and argv[i + 1].startswith("M") else None
        return run_mutants(only)
    sel = GATES
    if "--only" in argv:
        pfx = argv[argv.index("--only") + 1]
        sel = [g for g in GATES if _gate_id(g).startswith(pfx) or g.__name__.startswith(pfx)]
    results = []
    for fn in sel:
        t = time.time()
        r = run_gate(fn)
        r["seconds"] = round(time.time() - t, 2)
        results.append(r)
        line = f"{r['status']:4s} {fn.__name__:40s} {r['seconds']:7.2f}s"
        if r["status"] == "FAIL":
            line += f"  {r['class']}: {r['error'][:300]}"
        print(line, flush=True)
    summary = {"work": str(WORK), "mutant": MUTANT, "mutant_hits": MUT_HITS["n"], "results": results}
    (WORK / (f"result_{MUTANT}.json" if MUTANT else "result.json")).write_text(json.dumps(summary, indent=2, default=str))
    print(f"RESULT_JSON {json.dumps({'mutant': MUTANT, 'hits': MUT_HITS['n'], 'status': [(r['gate'], r['status'], r.get('error', '')[:200]) for r in results]})}", flush=True)
    n_fail = sum(r["status"] == "FAIL" for r in results)
    print(f"{len(results) - n_fail} passed, {n_fail} failed; outputs {WORK}", flush=True)
    return 1 if n_fail else 0


def run_mutants(only=None):
    """Each mutant against its credited gate, in a fresh process. KILLED = the gate failed on its
    own tag and the mutant's path ran. Gates must pass unmutated first, or the row says so."""
    rows = []
    unmutated = {}

    def _plain(gid):
        if gid not in unmutated:
            env0 = dict(os.environ, GRADING_SELFTEST_DIR=str(WORK / f"plain_{gid}"), CUDA_VISIBLE_DEVICES="")
            env0.pop("GRADING_MUTANT", None)
            p0 = subprocess.run([PY, "-u", __file__, "--only", gid], capture_output=True, text=True, env=env0, timeout=1800)
            l0 = next((l for l in p0.stdout.splitlines() if l.startswith("RESULT_JSON ")), None)
            unmutated[gid] = bool(l0) and all(x[1] == "PASS" for x in json.loads(l0[12:])["status"])
        return unmutated[gid]

    for mid, (kind, gid, desc) in MUTANTS.items():
        if only and mid not in only:
            continue
        if not _plain(gid):
            rows.append((mid, kind, gid, desc, "GATE FAILS UNMUTATED (no verdict)", ""))
            print(f"{mid} {kind:4s} {gid} GATE FAILS UNMUTATED  {desc}", flush=True)
            continue
        env = dict(os.environ, GRADING_MUTANT=mid, GRADING_SELFTEST_DIR=str(WORK / f"mut_{mid}"),
                   CUDA_VISIBLE_DEVICES="")
        p = subprocess.run([PY, "-u", __file__, "--only", gid], capture_output=True, text=True, env=env, timeout=1800)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON ")), None)
        if line is None:
            rows.append((mid, kind, gid, desc, "ERROR", p.stderr[-300:]))
            continue
        res = json.loads(line[len("RESULT_JSON "):])
        stat = res["status"][0] if res["status"] else (gid, "NONE", "")
        if stat[1] == "PASS":
            verdict = "SURVIVED"
        elif f"[{gid}]" in stat[2] and res["hits"] > 0:
            verdict = "KILLED"
        elif res["hits"] == 0:
            verdict = "NOT RUN (gate failed before the mutated path)"
        else:
            verdict = "FAILED OTHERWISE"
        rows.append((mid, kind, gid, desc, verdict, stat[2][:160]))
        print(f"{mid} {kind:4s} {gid} {verdict:10s} {desc}", flush=True)
    (WORK / "mutants.json").write_text(json.dumps(rows, indent=2))
    return 0 if all(r[4] == "KILLED" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
