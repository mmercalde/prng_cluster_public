#!/usr/bin/env python3
"""tests/test_hash_fields_b7_b9_b10_b11.py - file-hash policy, survey items B7, B9, B10, B11 (task s48h).

Written 2026-12-02 (Team Alpha build agent s48h). Owner ruling 2026-12-02 (file hashes are policy; no
rewrite; add fields to records that already exist). These four additions RECORD only; they refuse nothing.

    python3 tests/test_hash_fields_b7_b9_b10_b11.py --out <dir under the worktree, not /tmp>

Each gate runs the real CLI of the file in a scratch folder on synthetic inputs, CPU only, and checks:
  (1) the new key holds the sha256 of the exact bytes of each input (or the written history, B11);
  (2) a missing optional input records null and does not fail;
  (3) every existing key and value is unchanged against the BASELINE source (git show BASE:<file>),
      apart from time stamps, on the same inputs.

  B7   adaptive_meta_optimizer.py --mode full --apply (WATCHER's ml_meta args): input_sha256 in
       optimization_results/meta_optimization_results.json (config, window results, lottery history,
       reinforcement feedback absent -> null; all four with CRLF line ends -> the sha of their bytes;
       feedback with a UTF-8 BOM, which text mode does not parse -> null, results as BASE)
  B9   selfplay_orchestrator.py --single-episode: survivors_sha256 beside survivors_source in
       learned_policy_candidate.json and in the policy_history copy
       (s122d) since land 2 (c265d3c) selfplay refuses a survivors input with no generation
       provenance, so the scratch survivors carry a synthetic generation + dataset
       (tests/fixtures/wf_gate/u4, as test_selfplay_nn.py); the fixture is asserted to resolve the
       item 7 reservation check, and a generation with no search record must refuse HORIZON_UNKNOWN
  B10_ALL8ROLES  chapter_13_diagnostics.py (legacy route): input_sha256 in the diagnostics output holds
       exactly the eight roles (prediction_pool, confidence_map, lottery_history, model_meta, survivors,
       policies, learning_telemetry, previous_diagnostics) and checks path and sha of every one of them
       in three scenarios: absent (defaults, 4 optional absent = null, previous_diagnostics null then
       run 1's bytes), present (s54f: all eight present, six under flag-given names with decoys at the
       default names, CRLF bytes) and bom (telemetry with a UTF-8 BOM, not parsed = null). G17/S5 check
       one role; this gate is where all eight are checked (s49x A5, s52x V3).
  B11  draw_ingestion_daemon.py --ingest: history_sha256 in new_draw.flag = sha256 of lottery_history.json
       as written; history bytes and .history_fingerprint equal to the baseline's
  ENC  (s51f, fix A1) the seven loaders that now read bytes once and hash them (amo config, window
       results, lottery history, feedback; Ch13 load_json_safe, telemetry; selfplay survivors) accept
       and reject exactly what the BASE text-mode json.load did: per loader x input encoding, the
       outcome class (parsed value, None, or exception type) and the exception message (s54f, s52x V6;
       malformed CRLF and CR inputs show the newline translation) equal BASE's, in the default locale and
       in an ASCII locale (LC_ALL=C, PYTHONUTF8=0, PYTHONCOERCECLOCALE=0). Same exception type means
       every caller's except clause behaves as on BASE.
  B9_PATHS  (s54f, s52x V1/V2/V4) selfplay with an outer episode stubbed to return a path (no
       coordinator is started), and optionally one change to the files right after the load:
       survivors_sha256 is decided by hash, never by name, size or date (owner 2026-12-02 07:55). The
       read sha is recorded when survivors_source holds the same bytes at emit: plain, ./, absolute,
       symlink, hard link, identical copy, CRLF file, rewritten with identical bytes, atomically
       replaced with identical bytes, touched. Null for: another file, different bytes, the s52x R5
       inode-reuse sequence (other bytes, same length and mtime), a missing and an unreadable source.
       (s58h, attack s56y G1/G3) a survivors file over 1 MiB records the sha (MQ2); survivors_source a FIFO
       with no writer or /dev/zero (outer route): the run completes and records null, never blocks.
  B9_SOURCE_KINDS  (s58h, attack s56y G1/G2/G3) the emit check itself, in a child with a time limit: a FIFO,
       /dev/zero, a directory and a process-substitution pipe (/dev/fd/N, after the real _load_survivors_raw
       read it) record null at once; an int source records null and leaves that descriptor open; a read sha
       sharing its first 12 hex digits with the file's records null; a 2 MiB identical file records the sha.
       (R2 fix, Beta Q14 / s60x P2-2) a FIFO with a live writer holding a small known payload whose bytes
       match the expected digest: null, and the bytes stay queued (a mutant that hashes the FIFO returns
       the sha or drains it; one that drains it returns null and the read-back shows the queue is gone).
       End to end: selfplay --survivors <(cat survivors.json) (inner route) completes, survivors_source
       /dev/fd/N, survivors_sha256 null in the candidate and the policy_history copy.

Mutants (each must turn its gate red for its reason):
  M7   B7 records the lottery history's sha under window_optimizer_results (hash of the wrong file)
  M9   B9 never stores the loaded bytes' sha (hash missing)
  M10  B10 maps lottery_history to the prediction pool path (hash of the wrong file)
  M11  B11 drops the written sha before the flag (hash missing)
  MA1_AMO, MA1_C13, MA1_SP  one file each: json.loads on the bytes restored (the s48h code)
  MA1_UTF8 Ch13 decodes the bytes as UTF-8 always (s49x's first suggestion): red in the ASCII locale
  MA2_STR  B9 compares the path strings again (the s48h code)
  MA2_ANY  B9 records the read sha whatever the source now holds (hash of other bytes)
  s54f: MV2_V2_IDENTITY (the V2 identity tuple), MP1-MP5 (s52x P1-P4 rebuilt on the V3 code; P5's fstat
  no longer exists, replaced by a size-only check), MV4_HASH_NOW, MV5_* (hash on the decoded text at each
  B7/B10/B9 site; utf-8-sig decodes), MV6_* (newline translation dropped), MV3_* (s52x B1-B5 + a default-path
  report). s58h (attack s56y G3 and the G1/G2 fix): MQ1_PREFIX, MQ2_FIRST_MIB, MQ3_NO_GUARD, MG1_BLOCKING_OPEN
  (the V3 blocking open, no regular-file check), MG2_NO_REGCHECK. R2 fix (Beta Q14): MQ5_DRAIN (the check
  reads the source to decide). R3 fix (Beta Q14's name; attack s66x MF2): MQ4_FIFO_HASH (the regular-file
  test also lets FIFOs through). Each line in MUTANTS names its reason.

Fixtures are synthetic; nothing here is evidence about hit rate.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = "75dc413"
PY = sys.executable
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
           PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1")
TIME_KEYS = re.compile(r"(time|stamp|_at$|^created|generated_at|run_id|last_updated|last_calibration|_ms$)")


class GateFail(Exception):
    pass


def check(cond, msg):
    if not cond:
        raise GateFail(msg)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def strip_time(o):
    if isinstance(o, dict):
        return {k: strip_time(v) for k, v in o.items() if not TIME_KEYS.search(str(k))}
    if isinstance(o, list):
        return [strip_time(v) for v in o]
    return o


def source(rel, out, tag, mutant=None):
    """Script to run: the worktree file, the BASE blob, or the worktree file with one replacement.
    Variants are written as .src under out (never .py), and run with PYTHONPATH=REPO."""
    if tag == "current":
        return REPO / rel
    if tag == "baseline":
        txt = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE}:{rel}"], capture_output=True,
                             text=True, check=True).stdout
    else:
        txt = (REPO / rel).read_text()
        pairs = mutant if isinstance(mutant[0], tuple) else (mutant,)  # one (old, new) pair or several
        for old, new in pairs:
            check(txt.count(old) == 1, f"mutant pattern not found once in {rel}: {old[:60]!r}")
            txt = txt.replace(old, new)
    p = Path(out) / "src" / f"{tag}_{rel.replace('/', '_')}.src"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.part")
    tmp.write_text(txt)
    os.replace(tmp, p)  # gates and mutants run side by side and share the baseline file: never half-written
    return p


def run(script, args, cwd, log, timeout=900):
    p = subprocess.run([PY, str(script)] + list(args), cwd=str(cwd), env=ENV, capture_output=True,
                       text=True, timeout=timeout)
    Path(log).write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    return p


def fresh(d):
    d = Path(d)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


# ------------------------------------------------------------------------------------------- B7 --
def crlf(txt):
    """Same text with CRLF line ends (a file edited on Windows). Decoding in text mode turns it back
    into LF, so a hash taken on the decoded text differs from the hash of the file's bytes (s52x V5)."""
    return txt.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")


def write_json(p, obj, as_crlf=False):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    if as_crlf:
        p.write_bytes(crlf(json.dumps(obj, indent=1)))
        check(b"\r\n" in p.read_bytes(), f"fixture {p.name} has no CRLF")
    else:
        p.write_text(json.dumps(obj))


def b7_inputs(d, as_crlf=False):
    """as_crlf: all three inputs (and the config) with CRLF line ends."""
    import random
    rnd = random.Random(7)
    write_json(d / "optimal_window_config.json",
               {"best_result": {"bidirectional_count": 800, "precision": 0.4},
                "all_results": [{"bidirectional_count": c} for c in (200, 500, 800, 600, 750)]}, as_crlf)
    write_json(d / "train_history.json", [{"draw": rnd.randrange(1000)} for _ in range(300)], as_crlf)
    if as_crlf:
        (d / "adaptive_meta_optimizer_config.json").write_bytes(
            crlf((REPO / "adaptive_meta_optimizer_config.json").read_text()))
    else:
        shutil.copy(REPO / "adaptive_meta_optimizer_config.json", d / "adaptive_meta_optimizer_config.json")


B7_CASES = ("nofb", "fb_crlf", "fb_bom")
B7_ARGS = ["--config", "adaptive_meta_optimizer_config.json", "--mode", "full",
           "--window-results", "optimal_window_config.json", "--lottery-data", "train_history.json", "--apply"]


def gate_b7(out, tag="current", mutant=None):
    g = Path(out) / f"b7_{tag}"
    script = source("adaptive_meta_optimizer.py", out, tag, mutant)
    base = source("adaptive_meta_optimizer.py", out, "baseline")
    res = {}
    for name, scr in (("cur", script), ("base", base)):
        for case in B7_CASES:
            d = fresh(g / f"{name}_{case}")
            b7_inputs(d, as_crlf=(case == "fb_crlf"))
            fbp = d / "optimization_results" / "reinforcement_feedback.json"
            fbobj = [{"survivor_count": 600, "hit_rate": 0.01}]
            if case == "fb_crlf":
                write_json(fbp, fbobj, as_crlf=True)
            elif case == "fb_bom":
                # UTF-8 BOM: text mode does not parse it (JSONDecodeError, caught: no feedback), so the
                # file's bytes were never used and its sha must be null, as on BASE (same results)
                fbp.parent.mkdir(parents=True)
                fbp.write_bytes(b"\xef\xbb\xbf" + json.dumps(fbobj).encode())
            p = run(scr, B7_ARGS, d, d / "run.log")
            check(p.returncode == 0, f"B7 {name}/{case} exit {p.returncode}: {p.stderr[-400:]}")
            res[(name, case)] = (d, json.loads((d / "optimization_results" / "meta_optimization_results.json")
                                               .read_text()),
                                 json.loads((d / "reinforcement_engine_config.json").read_text()))
    for case in B7_CASES:
        d, r, tgt = res[("cur", case)]
        _, rb, tgtb = res[("base", case)]
        ih = r.get("input_sha256")
        check(isinstance(ih, dict), f"B7 {case}: input_sha256 missing: {sorted(r)}")
        check(ih["config"]["sha256"] == sha(d / "adaptive_meta_optimizer_config.json"), "B7 config sha")
        check(ih["window_optimizer_results"]["sha256"] == sha(d / "optimal_window_config.json"),
              "B7 window_optimizer_results sha is not the window config's")
        check(ih["lottery_history"]["sha256"] == sha(d / "train_history.json"), "B7 lottery_history sha")
        fb = d / "optimization_results" / "reinforcement_feedback.json"
        want_fb = sha(fb) if case == "fb_crlf" else None
        check(ih["reinforcement_feedback"]["sha256"] == want_fb,
              f"B7 {case}: feedback sha {ih['reinforcement_feedback']['sha256']} != {want_fb}")
        rr = dict(r)
        rr.pop("input_sha256")
        check(strip_time(rr) == strip_time(rb), f"B7 {case}: existing result keys/values differ from {BASE}")
        check(strip_time(tgt) == strip_time(tgtb), f"B7 {case}: reinforcement_engine_config differs from {BASE}")
        stamped = [p for p in (d / "optimization_results").glob("meta_optimization_2*.json")]
        check(len(stamped) == 1 and json.loads(stamped[0].read_text()).get("input_sha256") == ih,
              "B7 timestamped copy lacks the same input_sha256")
    return ("input_sha256 = file bytes of config/window/history (LF, and CRLF); feedback null when absent "
            "or UTF-8-BOM (not parsed, as BASE), sha of the CRLF bytes when present")


# ------------------------------------------------------------------------------------------- B9 --
def b9_generation(d):
    """[s122d] Generation provenance for the scratch survivors. Item 7 (land 2, c265d3c) makes
    selfplay refuse a survivors input whose producing search cannot be shown to have kept clear of
    a protected slice (selfplay_orchestrator._check_survivors_reservation; HORIZON_UNKNOWN). The
    survivors here are synthetic, so each case folder gets a synthetic generation record exactly as
    land 2's own selfplay tests do (tests/test_selfplay_nn.py _s99f_generation, via
    tests/fixtures/wf_gate/u4): provenance.json + a pinned Step 1 search record in the run's
    prng_analysis.db, over a 200-row synthetic dataset dated 2001 (before every protected slice).
    The same resolution the orchestrator makes is asserted here (b9_horizon_check), so a fixture
    that could not pass the reservation check fails the gate even if the check were skipped.
    Returns (generation_dir, dataset)."""
    sys.path.insert(0, str(REPO / "tests" / "fixtures" / "wf_gate" / "u4"))
    import u4_fixtures as fx
    base = d / "_s99f_generation"
    run = fx.make_run(base / "run", fx.make_rows(200))
    g = fx.add_generation(run, "hash-fields-b9-fixture", search_space=fx.pinned_space(1, 3, ["midday"]))
    b9_horizon_check(g, run["dataset"])
    return g, run["dataset"]


def b9_bad_generation(d):
    """[s122d] A generation with provenance but no Step 1 search record: the reservation check must
    refuse it (HORIZON_UNKNOWN). The negative control in gate_b9 proves the check is live on the
    exact CLI route the gate uses, not skipped."""
    sys.path.insert(0, str(REPO / "tests" / "fixtures" / "wf_gate" / "u4"))
    import u4_fixtures as fx
    base = d / "_s99f_generation_bad"
    run = fx.make_run(base / "run", fx.make_rows(200))
    g = fx.add_generation(run, "hash-fields-b9-no-search")    # no search_space: no search record
    return g, run["dataset"]


def b9_horizon_check(gdir, ds):
    """[s122d] The exact resolution selfplay_orchestrator._check_survivors_reservation makes for
    these survivors, run here in the suite process: utils.search_horizon.horizon_exclusive at the
    gate config's horizon_source (configs/walk_forward_gate.json), require_agreement, then
    utils.gate_reservation.check_read_span. The fixture must resolve and pass here."""
    sys.path.insert(0, str(REPO))
    from utils import gate_reservation as GR
    from utils import search_horizon as SH
    h = SH.horizon_exclusive(Path(gdir), source=GR.configured_horizon_source(), dataset_path=Path(ds))
    SH.require_agreement(h)
    GR.check_read_span(h["read_span"], purpose="selfplay_sieve_params", dataset_path=Path(ds))
    check(isinstance(h.get("horizon_exclusive"), int) and isinstance(h.get("read_span"), list)
          and len(h["read_span"]) == 2, f"B9 fixture horizon record: {h}")
    return h


def b9_inputs(d):
    import numpy as np
    r = np.random.default_rng(5)
    rows = []
    for i in range(160):
        f = {f"f{j:02d}": float(r.normal()) for j in range(6)}
        rows.append({"seed": i, "features": f, "holdout_hits": float(f["f00"] * 0.3 + r.normal() * 0.1),
                     "score": 0.1})
    (d / "survivors.json").write_text(json.dumps(rows))
    cfg = json.loads((REPO / "configs" / "selfplay_config.json").read_text())
    cfg.update(model_types=["lightgbm"], n_estimators=20, n_jobs=4)   # small; the record path is the same
    (d / "selfplay_config.json").write_text(json.dumps(cfg))
    return b9_generation(d)


def gate_b9(out, tag="current", mutant=None):
    g = Path(out) / f"b9_{tag}"
    script = source("selfplay_orchestrator.py", out, tag, mutant)
    base = source("selfplay_orchestrator.py", out, "baseline")
    cands = {}
    for name, scr in (("cur", script), ("base", base)):
        d = fresh(g / name)
        gen, ds = b9_inputs(d)
        args = ["--config", "selfplay_config.json", "--survivors", "survivors.json",
                "--single-episode", "--run-id", "h48"]
        if name == "cur":   # [s122d] the current orchestrator resolves the survivors' generation;
            args += ["--survivors-generation-dir", str(gen), "--survivors-dataset", str(ds)]
        # the BASE blob predates those flags and the item 7 reservation check
        p = run(scr, args, d, d / "run.log")
        check(p.returncode == 0, f"B9 {name} exit {p.returncode}: {p.stderr[-400:]}")
        c = json.loads((d / "learned_policy_candidate.json").read_text())
        hist = sorted((d / "policy_history").glob("*.json"))
        check(len(hist) == 1, f"B9 {name}: policy_history {hist}")
        cands[name] = (d, c, json.loads(hist[0].read_text()))
    d, c, h = cands["cur"]
    want = sha(d / "survivors.json")
    check(c.get("survivors_source") == "survivors.json", f"B9 survivors_source {c.get('survivors_source')}")
    check(c.get("survivors_sha256") == want, f"B9 candidate survivors_sha256 {c.get('survivors_sha256')} != {want}")
    check(h.get("survivors_sha256") == want, "B9 policy_history copy survivors_sha256 differs")
    _, cb, hb = cands["base"]
    for got, ref, what in ((c, cb, "candidate"), (h, hb, "policy_history")):
        g2 = dict(got)
        g2.pop("survivors_sha256")
        # fitness and metrics come from a seeded tree fit; compare keys exactly, values minus volatiles
        check(set(g2) == set(ref), f"B9 {what} keys differ from {BASE}: {sorted(set(g2) ^ set(ref))}")
        check(strip_time({k: v for k, v in g2.items() if k != "metrics"})
              == strip_time({k: v for k, v in ref.items() if k != "metrics"}),
              f"B9 {what} values differ from {BASE}")
    # [s122d] the item 7 reservation check is live on this exact route, not skipped: the same CLI
    # with a generation that has provenance but no Step 1 search record refuses (HORIZON_UNKNOWN)
    # before any training, while the fixture above resolves it.
    d = fresh(g / "no_search_record")
    b9_inputs(d)
    bad, ds = b9_bad_generation(d)
    p = run(script, ["--config", "selfplay_config.json", "--survivors", "survivors.json",
                     "--single-episode", "--run-id", "h48",
                     "--survivors-generation-dir", str(bad), "--survivors-dataset", str(ds)],
            d, d / "run.log")
    check(p.returncode != 0 and "HORIZON_UNKNOWN" in (p.stdout + p.stderr),
          f"B9 negative control: a generation with no search record must refuse HORIZON_UNKNOWN; "
          f"exit {p.returncode}: {(p.stdout + p.stderr)[-400:]}")
    return "survivors_sha256 = bytes of survivors.json, candidate and policy_history; other keys as baseline"


# ------------------------------------------------------------------------------------------ B10 --
def b10_inputs(d):
    draws = [{"draw_id": f"d{i}", "draw": (i * 37) % 1000, "timestamp": "2000-01-01T00:00:00Z"} for i in range(40)]
    (d / "lottery_history.json").write_text(json.dumps({"draws": draws}))
    last = draws[-1]["draw"]
    (d / "prediction_pool.json").write_text(json.dumps({"predictions": [
        {"value": v, "confidence": 0.5, "rank": i + 1} for i, v in enumerate([last, 1, 2, 7])], "pool_size": 4}))
    (d / "survivors_with_scores.json").write_text(json.dumps({"survivors": [{"seed": 1, "score": 0.2}]}))
    # absent on purpose: confidence_map.json, best_model.meta.json, watcher_policies.json, telemetry/


B10_ROLES = ("prediction_pool", "confidence_map", "lottery_history", "model_meta", "survivors", "policies",
             "learning_telemetry", "previous_diagnostics")


# Default path each role records when no flag is given (chapter_13_diagnostics.py DEFAULT_*, LEARNING_TELEMETRY_FILE,
# PREVIOUS_DIAGNOSTICS); the telemetry and previous-diagnostics paths have no flag.
B10_DEFAULT_PATHS = {"prediction_pool": "prediction_pool.json", "confidence_map": "confidence_map.json",
                     "lottery_history": "lottery_history.json", "model_meta": "best_model.meta.json",
                     "survivors": "survivors_with_scores.json", "policies": "watcher_policies.json",
                     "learning_telemetry": "telemetry/learning_health_latest.json",
                     "previous_diagnostics": ".previous_diagnostics.json"}
# s54f (s52x V3): the second scenario names every flag-settable input by another file name, so a role that
# reports the default (or another role's) file is caught; the default-named files there hold other bytes.
B10_PRESENT_FLAGS = {"prediction_pool": "--predictions", "confidence_map": "--confidence",
                     "lottery_history": "--history", "model_meta": "--model-meta",
                     "survivors": "--survivors", "policies": "--policies"}


def b10_present_inputs(d):
    """All eight inputs present, each with its own bytes, several with CRLF line ends (s52x V3, V5).
    Returns {role: path as passed}. Default-named decoys hold other bytes."""
    b10_inputs(d)  # default-named files: decoys for the flag-named ones below
    paths = {r: f"in_{r}.json" for r in B10_PRESENT_FLAGS}
    draws = [{"draw_id": f"e{i}", "draw": (i * 53) % 1000, "timestamp": "2000-02-01T00:00:00Z"} for i in range(30)]
    write_json(d / paths["lottery_history"], {"draws": draws}, as_crlf=True)
    last = draws[-1]["draw"]
    write_json(d / paths["prediction_pool"], {"predictions": [
        {"value": v, "confidence": 0.0, "rank": i + 1} for i, v in enumerate([3, last, 9])], "pool_size": 3},
        as_crlf=True)
    write_json(d / paths["confidence_map"], {str(last): 0.61, "3": 0.25, "9": 0.14}, as_crlf=True)
    write_json(d / paths["model_meta"], {"model_type": "lightgbm", "feature_hash": "f00dfeed",
                                         "trained_at": "2000-02-01T00:00:00Z"}, as_crlf=True)
    write_json(d / paths["survivors"], {"survivors": [{"seed": 5, "score": 0.4}, {"seed": 6, "score": 0.3}]})
    write_json(d / paths["policies"], {"note": "present"}, as_crlf=True)
    paths["learning_telemetry"] = B10_DEFAULT_PATHS["learning_telemetry"]
    write_json(d / paths["learning_telemetry"], {"models_trained_total": 3, "fitness_best": 0.2,
                                                 "health_warnings": []}, as_crlf=True)
    for r in ("confidence_map", "model_meta", "policies"):  # decoys at the default names
        write_json(d / B10_DEFAULT_PATHS[r], {"decoy": r})
    return paths


def gate_b10(out, tag="current", mutant=None):
    """Three scenarios, each on the current source and on BASE:
      absent   two runs on default paths; the four optional inputs absent (null); previous_diagnostics
               null then the bytes run 1 wrote.
      present  (s52x V3) all eight present, six under flag-given names; CRLF inputs (V5).
      bom      (s52x V5) learning telemetry with a UTF-8 BOM: text mode does not parse it, so null."""
    g = Path(out) / f"b10_{tag}"
    script = source("chapter_13_diagnostics.py", out, tag, mutant)
    base = source("chapter_13_diagnostics.py", out, "baseline")
    outs = {}
    for name, scr in (("cur", script), ("base", base)):
        runs = []
        d = fresh(g / f"{name}_absent")
        b10_inputs(d)
        for i in (1, 2):
            prev = d / ".previous_diagnostics.json"
            prev_sha = sha(prev) if prev.exists() else None
            p = run(scr, ["--output", f"post{i}.json", "--no-archive"], d, d / f"run{i}.log")
            check(p.returncode == 0, f"B10 {name} absent run {i} exit {p.returncode}: {p.stdout[-400:]}")
            runs.append(("absent", i, d, json.loads((d / f"post{i}.json").read_text()), prev_sha,
                         dict(B10_DEFAULT_PATHS)))
        d = fresh(g / f"{name}_present")
        paths = b10_present_inputs(d)
        args = [a for r, fl in B10_PRESENT_FLAGS.items() for a in (fl, paths[r])]
        p = run(scr, args + ["--output", "post.json", "--no-archive"], d, d / "run.log")
        check(p.returncode == 0, f"B10 {name} present exit {p.returncode}: {p.stdout[-400:]}")
        runs.append(("present", 1, d, json.loads((d / "post.json").read_text()), None,
                     dict(B10_DEFAULT_PATHS, **paths)))
        d = fresh(g / f"{name}_bom")
        b10_inputs(d)
        tel = d / B10_DEFAULT_PATHS["learning_telemetry"]
        tel.parent.mkdir(parents=True)
        tel.write_bytes(b"\xef\xbb\xbf" + json.dumps({"models_trained_total": 4}).encode())
        p = run(scr, ["--output", "post.json", "--no-archive"], d, d / "run.log")
        check(p.returncode == 0, f"B10 {name} bom exit {p.returncode}: {p.stdout[-400:]}")
        runs.append(("bom", 1, d, json.loads((d / "post.json").read_text()), None, dict(B10_DEFAULT_PATHS)))
        outs[name] = runs
    for (scen, i, d, o, prev_sha, paths) in outs["cur"]:
        w = f"B10 {scen} run {i}"
        ih = o.get("input_sha256")
        check(isinstance(ih, dict), f"{w}: input_sha256 missing")
        check(set(ih) == set(B10_ROLES), f"{w}: roles {sorted(ih)} != the eight {sorted(B10_ROLES)}")
        for role in B10_ROLES:
            check(ih[role].get("path") == paths[role], f"{w}: {role} path {ih[role].get('path')!r} != {paths[role]!r}")
            f = d / paths[role]
            if role == "previous_diagnostics":
                want = prev_sha
            elif scen == "present" or role in ("prediction_pool", "lottery_history", "survivors"):
                want = sha(f)  # present and parsed: the sha256 of the file's bytes
            else:
                want = None    # absent (absent scenario) or not parsed (bom scenario)
            check(ih[role]["sha256"] == want, f"{w}: {role} sha {ih[role]['sha256']} != {want} ({paths[role]})")
    check(outs["cur"][1][4] is not None, "B10: second run had no previous diagnostics to hash")
    # the present files were really used, and the BOM telemetry really was not
    sh = {r[0]: r[3].get("selfplay_health", {}) for r in outs["cur"]}
    check(sh["present"].get("available") is True and sh["present"].get("models_trained_total") == 3,
          f"B10 present: telemetry not used: {sh['present']}")
    check(sh["bom"].get("available") is False, f"B10 bom: BOM telemetry was parsed: {sh['bom']}")
    for k, (cur, ref) in enumerate(zip(outs["cur"], outs["base"])):
        o = dict(cur[3])
        o.pop("input_sha256")
        ob = ref[3]
        check("input_sha256" not in ob, "baseline already has input_sha256")
        check(strip_time(o) == strip_time(ob), f"B10 {cur[0]} run {cur[1]}: existing keys/values differ from {BASE}")
    return ("8 roles x 4 runs, path and sha each: absent (defaults; 4 optional null; previous null then run 1's "
            "bytes), present (all 8, 6 by flag-given names, CRLF bytes), bom (BOM telemetry not parsed = null)")


# ------------------------------------------------------------------------------------------ B11 --
def gate_b11(out, tag="current", mutant=None):
    g = Path(out) / f"b11_{tag}"
    script = source("draw_ingestion_daemon.py", out, tag, mutant)
    base = source("draw_ingestion_daemon.py", out, "baseline")
    res = {}
    for name, scr in (("cur", script), ("base", base)):
        d = fresh(g / name)
        (d / "lottery_history.json").write_text(json.dumps(
            {"draws": [{"draw": [1, 2, 3], "draw_id": "D-1", "timestamp": "2000-01-01T00:00:00Z"}],
             "metadata": {"note": "x"}}))
        (d / "draw.json").write_text(json.dumps({"draw": [4, 5, 6], "draw_id": "D-2",
                                                 "timestamp": "2000-01-02T00:00:00Z"}))
        p = run(scr, ["--ingest", "draw.json", "--history", "lottery_history.json"], d, d / "ingest.log")
        check(p.returncode == 0, f"B11 {name} ingest exit {p.returncode}: {p.stdout[-400:]}")
        flag = json.loads((d / "new_draw.flag").read_text())
        hist_sha = sha(d / "lottery_history.json")
        hist_bytes = (d / "lottery_history.json").read_bytes()
        p = run(scr, ["--check-fingerprint", "--history", "lottery_history.json"], d, d / "fp.log")
        fp = (d / ".history_fingerprint").read_text() if (d / ".history_fingerprint").exists() else None
        res[name] = (flag, hist_sha, hist_bytes, fp)
    flag, hist_sha, hist_bytes, fp = res["cur"]
    check(flag.get("history_sha256") == hist_sha,
          f"B11 flag history_sha256 {flag.get('history_sha256')} != sha256(lottery_history.json) {hist_sha}")
    check(flag.get("history_path") == "lottery_history.json", f"B11 flag history_path {flag.get('history_path')}")
    fb, _, hb, fpb = res["base"]
    f2 = {k: v for k, v in flag.items() if k not in ("history_sha256", "history_path")}
    check(strip_time(f2) == strip_time(fb), f"B11 flag existing keys/values differ from {BASE}")
    norm = lambda b: re.sub(rb'"(last_updated|ingested_at)": "[^"]*"', rb'"\1": "T"', b)
    check(norm(hist_bytes) == norm(hb),
          "B11 lottery_history.json bytes differ from baseline (apart from last_updated, ingested_at)")
    check(fp is not None and fp == fpb and len(fp) == 8, f"B11 .history_fingerprint {fp!r} vs baseline {fpb!r}")
    return "flag history_sha256 = sha256 of written history; history bytes and 8-hex fingerprint as baseline"


# ------------------------------------------------------------------------------ ENC (fix A1) --
ENC_FILES = {"amo": "adaptive_meta_optimizer.py", "c13": "chapter_13_diagnostics.py",
             "sp": "selfplay_orchestrator.py"}
ENC_LOADERS = ("c13.load_json_safe", "c13.load_learning_telemetry", "amo.MetaOptimizerConfig.from_json",
               "amo.WindowOptimizerAnalyzer", "amo.HistoricalPatternAnalyzer",
               "amo.ReinforcementFeedbackAnalyzer", "selfplay._load_survivors_raw")
ENC_LOCALES = {"default": {},
               "ascii": {"LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}}
# the five R1 cases of the s49x attack first, then edges of text mode (newlines, non-ASCII, bad bytes)
ENC_R1 = ("utf8_plain", "utf8_bom", "utf16_bom", "utf16le_nobom", "utf32_bom")


def enc_cases():
    import codecs
    obj = {"predictions": [{"value": 7, "rank": 1}], "survivors": [{"seed": 1, "score": 0.5}],
           "draws": [{"draw": 7}], "sources": {}, "output": {}}
    txt = json.dumps(obj)
    pretty = json.dumps(obj, indent=1)
    na = dict(obj, note="café")
    return {
        "utf8_plain": txt.encode("utf-8"),
        "utf8_bom": codecs.BOM_UTF8 + txt.encode("utf-8"),
        "utf16_bom": txt.encode("utf-16"),
        "utf16le_nobom": txt.encode("utf-16-le"),
        "utf32_bom": txt.encode("utf-32"),
        "utf16be_nobom": txt.encode("utf-16-be"),
        "utf8_nonascii": json.dumps(na, ensure_ascii=False).encode("utf-8"),
        "latin1_nonascii": json.dumps(na, ensure_ascii=False).encode("latin-1"),
        "crlf_newlines": pretty.replace("\n", "\r\n").encode("utf-8"),
        "cr_newlines": pretty.replace("\n", "\r").encode("utf-8"),
        "raw_cr_in_string": (txt[:-1] + ', "note": "a\rb"}').encode("utf-8"),
        "escaped_cr_in_string": (txt[:-1] + ', "note": "a\\r\\nb"}').encode("utf-8"),
        "empty": b"",
        "not_json": b"{nope",
        # s54f (s52x V6): malformed with CRLF / CR line ends. Text mode translates the line ends, so the
        # JSONDecodeError message (line, column, char offset) shows whether the translation is kept.
        "crlf_malformed": b'{\r\n "survivors": [\r\n  {"seed": 1,\r\n   "score": }\r\n ]\r\n}',
        "cr_malformed": b'{\r "survivors": [\r  {"seed": 1,\r   "score": }\r ]\r}',
    }


def enc_child(srcdir, casesdir, outp):
    """Child process: load amo/c13/sp from srcdir, run every loader on every case file, write outcomes."""
    import contextlib
    import dataclasses
    import importlib.machinery
    import importlib.util
    import io
    sys.path.insert(0, str(REPO))
    sink = io.StringIO()
    mods = {}
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        for key in ENC_FILES:
            loader = importlib.machinery.SourceFileLoader(f"enc_{key}", str(Path(srcdir) / f"{key}.src"))
            m = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
            sys.modules[loader.name] = m
            loader.exec_module(m)
            mods[key] = m
    amo, c13, sp = mods["amo"], mods["c13"], mods["sp"]

    class _S:  # stand-in self for _load_survivors_raw
        pass

    loaders = {
        "c13.load_json_safe": lambda p: c13.load_json_safe(p, {}),
        "c13.load_learning_telemetry": lambda p: c13.load_learning_telemetry(p),
        "amo.MetaOptimizerConfig.from_json": lambda p: dataclasses.asdict(amo.MetaOptimizerConfig.from_json(p)),
        "amo.WindowOptimizerAnalyzer": lambda p: amo.WindowOptimizerAnalyzer(p).results,
        "amo.HistoricalPatternAnalyzer": lambda p: amo.HistoricalPatternAnalyzer(p).lottery_history,
        "amo.ReinforcementFeedbackAnalyzer": lambda p: amo.ReinforcementFeedbackAnalyzer(p).feedback_history,
        "selfplay._load_survivors_raw": lambda p: sp.SelfplayOrchestrator._load_survivors_raw(_S(), p),
    }
    with open(os.devnull) as f:
        res = {"_encoding": {"open": f.encoding, "wrapper": io.TextIOWrapper(io.BytesIO()).encoding}}
    for cf in sorted(Path(casesdir).glob("*.json")):
        for ln, fn in loaders.items():
            try:
                with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                    v = fn(str(cf))
                if v is None:
                    r = {"cls": "None", "value": None}
                else:
                    r = {"cls": "ok", "value": hashlib.sha256(json.dumps(v, sort_keys=True, default=repr)
                                                              .encode()).hexdigest()[:16]}
                    if isinstance(v, (list, dict)) and ln == "amo.ReinforcementFeedbackAnalyzer":
                        r["cls"] = f"ok({len(v)})"
            except Exception as e:  # the class is what the caller's except clause sees
                # s54f (s52x V6): the message too; AMO prints it ("Could not load config: {e}")
                if ln == "c13.load_json_safe" and " cannot be used, it is cut short or damaged: " in str(e):
                    e = e.__cause__  # M1 item 20 part b names the file and keeps the loader's own error as the cause
                r = {"cls": type(e).__name__, "value": None, "msg": str(e)}
            res[f"{cf.stem}|{ln}"] = r
    Path(outp).write_text(json.dumps(res))


def gate_enc(out, tag="current", mutant=None):
    g = fresh(Path(out) / f"enc_{tag}")
    cases = g / "cases"
    cases.mkdir()
    allcases = enc_cases()
    for n, b in allcases.items():
        (cases / f"{n}.json").write_bytes(b)
    sets = {"base": g / "base", "cur": g / "cur"}
    for d in sets.values():
        d.mkdir()
    for key, rel in ENC_FILES.items():
        (sets["base"] / f"{key}.src").write_text(subprocess.run(
            ["git", "-C", str(REPO), "show", f"{BASE}:{rel}"], capture_output=True, text=True, check=True).stdout)
        txt = (REPO / rel).read_text()
        if mutant and mutant[0] == key:
            check(txt.count(mutant[1]) >= 1, f"mutant pattern not found in {rel}: {mutant[1]!r}")
            txt = txt.replace(mutant[1], mutant[2])
        (sets["cur"] / f"{key}.src").write_text(txt)
    procs = {}
    for sname, sdir in sets.items():
        for loc, lenv in ENC_LOCALES.items():
            o = g / f"{sname}_{loc}.json"
            procs[(sname, loc)] = (o, subprocess.Popen(
                [PY, str(Path(__file__).resolve()), "--enc-child", str(sdir), str(cases), str(o)],
                cwd=str(g), env=dict(ENV, **lenv), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    res = {}
    for k, (o, pr) in procs.items():
        log, _ = pr.communicate(timeout=600)
        check(pr.returncode == 0 and o.exists(), f"ENC child {k} rc {pr.returncode}: {log[-400:]}")
        res[k] = json.loads(o.read_text())
    lines, diffs, n = [], [], 0
    order = list(ENC_R1) + [c for c in allcases if c not in ENC_R1]
    for loc in ENC_LOCALES:
        b, c = res[("base", loc)], res[("cur", loc)]
        enc = c["_encoding"]
        check(enc["open"] == enc["wrapper"] == b["_encoding"]["open"],
              f"ENC {loc}: text-mode encoding open={enc['open']} wrapper={enc['wrapper']}")
        if loc == "ascii":
            check(enc["open"].lower().replace("-", "") not in ("utf8",),
                  f"ENC ascii pass is not a non-UTF-8 locale here ({enc['open']})")
        lines.append(f"locale={loc} (text-mode encoding {enc['open']})")
        lines.append("| case | " + " | ".join(ENC_LOADERS) + " |")
        lines.append("|" + "---|" * (len(ENC_LOADERS) + 1))
        for case in order:
            cells = []
            for ln in ENC_LOADERS:
                kk = f"{case}|{ln}"
                n += 1
                same = b[kk] == c[kk]
                if not same:
                    diffs.append(f"{loc} {kk}: base {b[kk]['cls']} {b[kk].get('msg', '')!r} "
                                 f"new {c[kk]['cls']} {c[kk].get('msg', '')!r}")
                cells.append(f"{b[kk]['cls']} / {c[kk]['cls']}" + ("" if same else " CHANGED"))
            lines.append(f"| {case} | " + " | ".join(cells) + " |")
        lines.append("")
    (g / "enc_table.md").write_text("\n".join(lines))
    check(not diffs, f"ENC {len(diffs)} of {n} cells differ from {BASE}: " + "; ".join(diffs[:6]))
    return (f"{n} cells ({len(allcases)} inputs x {len(ENC_LOADERS)} loaders x {len(ENC_LOCALES)} locales) "
            f"equal to {BASE} in class, value and exception message; table {g / 'enc_table.md'}")


# ----------------------------------------------------------------- B9_PATHS (fix A2; s54f V1/V2/V4) --
# The rule under test (owner 2026-12-02 07:55, "checks by hash, never by name, size or date"): survivors_sha256 =
# sha256 of the bytes the episode read, recorded only when the file named by survivors_source holds those same
# bytes at emit time; else null. Missing or unreadable source = null, never an error.
# (case, path the stubbed outer episode returns, what happens to the files after the load, expect sha?)
B9P_CASES = (
    ("plain", "survivors.json", None, True),
    ("dot", "./survivors.json", None, True),                 # other spelling of the path
    ("abs", "ABS", None, True),
    ("symlink", "link.json", None, True),
    ("hardlink", "hard.json", None, True),
    ("copy", "copy.json", None, True),                       # identical copy: same bytes, so the sha (s54f)
    ("other", "other.json", None, False),                    # another file, other bytes
    ("crlf", "survivors.json", None, True),                  # CRLF survivors: hash on bytes, not decoded text
    ("rewrite_same", "survivors.json", "rewrite_same", True),   # rewritten in place, identical bytes (V2)
    ("replace_same", "survivors.json", "replace_same", True),   # atomic replace, identical bytes (V2)
    ("touch", "survivors.json", "touch", True),              # only the date changes (V2)
    ("different", "survivors.json", "different", False),     # rewritten, same length, other bytes
    ("inode_reuse", "x.json", "inode_reuse", False),         # s52x R5: other bytes on the read file's inode
    ("missing", "survivors.json", "missing", False),         # source deleted after the load
    ("unreadable", "survivors.json", "unreadable", False),   # source mode 000 after the load
    # s58h, attack s56y G3 MQ2: over 1 MiB, identical -> the sha (a first-MiB hash would give null)
    ("big_2mib", "survivors.json", None, True),
    # s58h, attack s56y G1: survivors_source is not a regular file (outer route reads survivors.json):
    # null at once, the run completes
    ("fifo_source", "survivors.json", None, False, "fifo.json"),
    ("dev_zero_source", "survivors.json", None, False, "/dev/zero"),
)


def b9p_after_load(action):
    """Runs in the case folder once, after the survivors were loaded and before the candidate is emitted."""
    src = Path("survivors.json")
    keep = src.read_bytes()
    if action == "rewrite_same":
        with open(src, "r+b") as f:
            f.truncate(0)
            f.write(keep)
        os.utime(src, ns=(1, 1))  # a date no read could have seen
    elif action == "replace_same":
        Path("tmp.json").write_bytes(keep)
        os.replace("tmp.json", src)
    elif action == "touch":
        os.utime(src, ns=(10 ** 18, 10 ** 18))
    elif action == "different":
        src.write_bytes(Path("other.json").read_bytes())
    elif action == "inode_reuse":
        # x.json (read) is removed; survivors.json is re-made with other bytes of x's length and x's mtime,
        # on x's freed inode when the filesystem hands it out again (ext4 does): the s52x R5 sequence
        st = os.stat("x.json")
        os.unlink("x.json")
        Path("tmp.json").write_bytes(Path("other.json").read_bytes())
        os.utime("tmp.json", ns=(st.st_mtime_ns, st.st_mtime_ns))
        reused = os.stat("tmp.json").st_ino == st.st_ino
        os.replace("tmp.json", src)
        print(f"B9P inode reused: {reused}", flush=True)
    elif action == "missing":
        src.unlink()
    elif action == "unreadable":
        src.chmod(0)
    print(f"B9P after-load action done: {action}", flush=True)


def b9p_child(script, spelling, action, survivors="survivors.json", gdir=None, ds=None):
    """Child process, run in a case folder: selfplay main() with the outer episode stubbed to return
    `spelling` (no coordinator is started) and, when `action` is not '-', one change to the files made
    right after the load (hooked on _survivors_to_xy, which runs after _load_survivors_raw)."""
    import importlib.machinery
    import importlib.util
    sys.path.insert(0, str(REPO))
    loader = importlib.machinery.SourceFileLoader("b9p_sp", str(script))
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    sys.modules[loader.name] = m
    loader.exec_module(m)
    O = m.SelfplayOrchestrator
    O._should_run_outer_episode = lambda self: True
    O._run_outer_episode = lambda self, episode_id: spelling
    if action != "-":
        orig, done = O._survivors_to_xy, []

        def hooked(self, survivors):
            if not done:
                done.append(1)
                b9p_after_load(action)
            return orig(self, survivors)
        O._survivors_to_xy = hooked
    argv = [str(script), "--config", "selfplay_config.json", "--survivors", survivors,
            "--single-episode", "--run-id", "a2"]
    if gdir is not None:      # [s122d] item 7 reservation check: name the synthetic generation
        argv += ["--survivors-generation-dir", str(gdir), "--survivors-dataset", str(ds)]
    sys.argv = argv
    return m.main()


def b9p_case(g, script, case, spelling, action, want_sha, survivors="survivors.json"):
    d = fresh(g / case)
    gen, ds = b9_inputs(d)
    rows = json.loads((d / "survivors.json").read_text())
    if case == "crlf":
        (d / "survivors.json").write_bytes(crlf(json.dumps(rows, indent=1)))
    if case == "big_2mib":   # the same rows, padded with spaces past 2 MiB (still one JSON array)
        (d / "survivors.json").write_bytes(json.dumps(rows).encode() + b" " * ((2 << 20) + 3))
    if survivors == "fifo.json":
        os.mkfifo(d / "fifo.json")
    os.link(d / "survivors.json", d / "hard.json")
    (d / "link.json").symlink_to("survivors.json")
    shutil.copyfile(d / "survivors.json", d / "copy.json")
    read_bytes = (d / "survivors.json").read_bytes()
    # other.json: same length as survivors.json, other bytes (first score 0.1 -> 0.9)
    (d / "other.json").write_bytes(read_bytes.replace(b'"score": 0.1', b'"score": 0.9', 1))
    check(len((d / "other.json").read_bytes()) == len(read_bytes) and (d / "other.json").read_bytes() != read_bytes,
          f"B9_PATHS {case}: other.json fixture not same-length other bytes")
    if case == "inode_reuse":
        (d / "x.json").write_bytes(read_bytes)    # what the outer episode reads
    sp = str((d / "survivors.json").resolve()) if spelling == "ABS" else spelling
    try:
        p = subprocess.run([PY, str(Path(__file__).resolve()), "--b9p-child", str(script), sp, action or "-", survivors,
                            str(gen), str(ds)],
                           cwd=str(d), env=ENV, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        check(False, f"B9_PATHS {case}: the run did not finish in 900 s (survivors_source {survivors})")
    (d / "run.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    if case == "unreadable" and (d / "survivors.json").exists():
        (d / "survivors.json").chmod(0o644)
    check(p.returncode == 0, f"B9_PATHS {case} exit {p.returncode}: {p.stderr[-400:]}")
    check("Running outer episode" in p.stdout, f"B9_PATHS {case}: the stubbed outer episode did not run")
    if action:
        check(f"B9P after-load action done: {action}" in p.stdout, f"B9_PATHS {case}: after-load action did not run")
    c = json.loads((d / "learned_policy_candidate.json").read_text())
    hist = sorted((d / "policy_history").glob("*.json"))
    check(len(hist) == 1, f"B9_PATHS {case}: policy_history {hist}")
    h = json.loads(hist[0].read_text())
    check(c.get("survivors_source") == survivors, f"B9_PATHS {case}: source {c.get('survivors_source')}")
    want = hashlib.sha256(read_bytes).hexdigest() if want_sha else None
    for what, rec in (("candidate", c), ("policy_history", h)):
        check("survivors_sha256" in rec, f"B9_PATHS {case}: {what} has no survivors_sha256 key")
        check(rec["survivors_sha256"] == want,
              f"B9_PATHS {case} (loaded {sp!r}, then {action}): {what} survivors_sha256 {rec['survivors_sha256']} "
              f"!= {want}")
    note = ""
    if case == "inode_reuse":
        note = "(inode reused)" if "B9P inode reused: True" in p.stdout else "(inode NOT reused)"
    return f"{case}={'sha' if want else 'null'}{note}"


def gate_b9_paths(out, tag="current", mutant=None):
    g = Path(out) / f"b9p_{tag}"
    script = source("selfplay_orchestrator.py", out, f"b9p_{tag}" if mutant else tag, mutant)
    got = [b9p_case(g, script, *c) for c in B9P_CASES]
    return "survivors_sha256 by bytes, not by name, size or date: " + ", ".join(got)


# ----------------------------------------------------- B9_SOURCE_KINDS (s58h; attack s56y G1/G2/G3) --
def b9k_child(script, kind, path, sha_read):
    """Child: the real emit check (and, for procsubst, the real _load_survivors_raw read first)."""
    import importlib.machinery
    import importlib.util
    sys.path.insert(0, str(REPO))
    loader = importlib.machinery.SourceFileLoader("b9k_sp", str(script))
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    sys.modules[loader.name] = m
    loader.exec_module(m)
    O = m.SelfplayOrchestrator
    fn = O._sha_if_source_holds_read_bytes
    if kind == "procsubst":
        o = O.__new__(O)
        rows = o._load_survivors_raw(path)
        print("READ", len(rows), o._survivors_read[1], flush=True)
        r = fn(o._survivors_read, path)
    elif kind == "int":
        fd = os.open(path, os.O_RDONLY)
        r = fn(("x.json", sha_read), fd)
        os.fstat(fd)   # raises when the check closed the descriptor
        print("FD_OPEN", flush=True)
    elif kind == "fifo_writer":
        # [R2 fix, Beta Q14 / s60x P2-2] a FIFO with a live writer holding a small known payload
        # whose bytes match the expected digest: the check must record null and leave the bytes
        # queued (a mutant that hashes the FIFO drains it; one that drains it returns null and
        # the read-back shows the queue is gone)
        import threading
        import time
        payload = Path(path + ".payload").read_bytes()
        # a held read end lets the writer's open complete before the check runs
        holder = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        wrote = {}

        def _writer():
            w = os.open(path, os.O_WRONLY)
            try:
                os.write(w, payload)
                wrote["n"] = len(payload)
                while not wrote.get("done"):
                    time.sleep(0.005)
            finally:
                os.close(w)

        t = threading.Thread(target=_writer, daemon=True)
        t.start()
        while "n" not in wrote:
            time.sleep(0.005)
        r = fn(("x.json", sha_read), path)
        wrote["done"] = True
        t.join(timeout=30)
        # open the read-back end BEFORE closing the holder: closing the last read end discards
        # the FIFO's buffered bytes
        rb = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        os.close(holder)
        try:
            try:
                back = os.read(rb, 1 << 20)
            except BlockingIOError:
                back = b""
        finally:
            os.close(rb)
        print("QUEUED", "ok" if back == payload else f"drained ({len(back)} of {len(payload)} bytes)",
              flush=True)
    else:
        r = fn(("x.json", sha_read), path)
    print("RET", json.dumps(r), flush=True)


def gate_b9_source_kinds(out, tag="current", mutant=None):
    g = fresh(Path(out) / f"b9k_{tag}")
    script = source("selfplay_orchestrator.py", out, f"b9k_{tag}" if mutant else tag, mutant)
    small = g / "small.json"
    small.write_bytes(b'[{"seed": 1, "score": 0.1, "features": {"a": 1.0}}]')
    s_small = sha(small)
    big = g / "big.json"
    big.write_bytes(b"[1" + b" " * ((2 << 20) + 3) + b"]")
    os.mkfifo(g / "fifo.json")
    (g / "adir").mkdir()
    flip = "".join("1" if ch == "0" else "0" for ch in s_small[12:])
    cases = (  # (name, kind, path, read sha, expected return)
        ("regular", "path", small, s_small, s_small),
        ("big_2mib", "path", big, sha(big), sha(big)),
        ("prefix12", "path", small, s_small[:12] + flip, None),
        ("fifo_no_writer", "path", g / "fifo.json", s_small, None),
        ("dev_zero", "path", "/dev/zero", s_small, None),
        ("directory", "path", g / "adir", s_small, None),
        ("int_fd", "int", small, s_small, None),
    )
    got = []
    for name, kind, path, sread, want in cases:
        try:
            p = subprocess.run([PY, str(Path(__file__).resolve()), "--b9k-child", str(script), kind, str(path), sread],
                               cwd=str(g), env=ENV, capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            check(False, f"B9_SOURCE_KINDS {name}: the emit check did not return in 60 s (blocked or endless read)")
        (g / f"{name}.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
        ret = [ln[4:] for ln in p.stdout.splitlines() if ln.startswith("RET ")]
        check(p.returncode == 0 and len(ret) == 1, f"B9_SOURCE_KINDS {name}: rc {p.returncode}: {p.stderr[-300:]}")
        check(json.loads(ret[0]) == want, f"B9_SOURCE_KINDS {name}: returned {ret[0]}, want {want}")
        if kind == "int":
            check("FD_OPEN" in p.stdout, f"B9_SOURCE_KINDS {name}: the descriptor was closed")
        got.append(f"{name}={'sha' if want else 'null'}")
    # process substitution: the real read of the pipe, then the emit check on the drained /dev/fd/N
    try:
        p = subprocess.run(["bash", "-c", 'exec "$0" "$1" --b9k-child "$2" procsubst <(cat "$3") -',
                            PY, str(Path(__file__).resolve()), str(script), str(small)],
                           cwd=str(g), env=ENV, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        check(False, "B9_SOURCE_KINDS procsubst: did not return in 60 s")
    (g / "procsubst.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    check(p.returncode == 0 and f"READ 1 {s_small}" in p.stdout and "RET null" in p.stdout,
          f"B9_SOURCE_KINDS procsubst: rc {p.returncode} out {p.stdout[-300:]} err {p.stderr[-300:]}")
    got.append("procsubst=null")
    # [R2 fix, Beta Q14 / s60x P2-2] a FIFO with a live writer holding a small known payload whose
    # bytes match the expected digest: the check records null and the bytes stay queued (a mutant
    # that hashes the FIFO returns the sha or drains it; one that drains it returns null and the
    # read-back shows the queue is gone)
    fifo = g / "fifo_writer.json"
    if fifo.exists():
        fifo.unlink()
    os.mkfifo(fifo)
    payload = b'[{"seed": 7, "score": 0.7, "features": {"a": 7.0}}]'
    Path(str(fifo) + ".payload").write_bytes(payload)
    try:
        p = subprocess.run([PY, str(Path(__file__).resolve()), "--b9k-child", str(script), "fifo_writer",
                            str(fifo), hashlib.sha256(payload).hexdigest()],
                           cwd=str(g), env=ENV, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        check(False, "B9_SOURCE_KINDS fifo_writer: did not return in 60 s (blocked or endless read)")
    (g / "fifo_writer.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    ret = [ln[4:] for ln in p.stdout.splitlines() if ln.startswith("RET ")]
    check(p.returncode == 0 and len(ret) == 1 and json.loads(ret[0]) is None,
          f"B9_SOURCE_KINDS fifo_writer: rc {p.returncode}, ret {ret}: {p.stderr[-300:]}")
    check("QUEUED ok" in p.stdout,
          f"B9_SOURCE_KINDS fifo_writer: the queued bytes were drained: {p.stdout[-300:]}")
    got.append("fifo_writer=null+queued")
    # end to end, inner route: --survivors <(cat survivors.json)
    d = fresh(g / "e2e_procsubst")
    gen, ds = b9_inputs(d)
    try:
        p = subprocess.run(["bash", "-c", 'exec "$0" "$1" --config selfplay_config.json --survivors <(cat survivors.json) '
                            '--single-episode --run-id ps --survivors-generation-dir "$2" --survivors-dataset "$3"',
                            PY, str(script), str(gen), str(ds)],
                           cwd=str(d), env=ENV, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        check(False, "B9_SOURCE_KINDS e2e procsubst: the run did not finish in 900 s")
    (d / "run.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    check(p.returncode == 0, f"B9_SOURCE_KINDS e2e procsubst: exit {p.returncode}: {p.stderr[-400:]}")
    c = json.loads((d / "learned_policy_candidate.json").read_text())
    hist = sorted((d / "policy_history").glob("*.json"))
    check(len(hist) == 1, f"B9_SOURCE_KINDS e2e procsubst: policy_history {hist}")
    h = json.loads(hist[0].read_text())
    check(str(c.get("survivors_source", "")).startswith("/dev/fd/"),
          f"B9_SOURCE_KINDS e2e procsubst: survivors_source {c.get('survivors_source')}")
    for what, rec in (("candidate", c), ("policy_history", h)):
        check("survivors_sha256" in rec and rec["survivors_sha256"] is None,
              f"B9_SOURCE_KINDS e2e procsubst: {what} survivors_sha256 {rec.get('survivors_sha256', 'MISSING')}")
    got.append("e2e_procsubst=null")
    return "emit check by source kind: " + ", ".join(got)


# ----------------------------------------------------------------------------------------- main --
GATES = {"B7": gate_b7, "B9": gate_b9, "B10_ALL8ROLES": gate_b10, "B11": gate_b11, "ENC": gate_enc,
         "B9_PATHS": gate_b9_paths, "B9_SOURCE_KINDS": gate_b9_source_kinds}
_SP_READ = "        self._survivors_read = (path, hashlib.sha256(raw).hexdigest())  # [hash policy B9]\n"
_SP_EMIT = ("        candidate_dict['survivors_sha256'] = self._sha_if_source_holds_read_bytes(\n"
            "            _read, candidate.survivors_source)\n")
_SP_LOAD = ("        with open(path, 'rb') as f:\n            raw = f.read()\n"
            "        data = json.loads(_text_mode_str(raw))\n")
# s58h: the emit check opens without blocking and re-reads only a regular file (attack s56y G1/G2)
_SP_CMP = ("        try:\n            fd = os.open(source, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0))\n"
           "        except (OSError, ValueError):\n            return None\n"
           "        h = hashlib.sha256()\n        try:\n"
           "            if not stat.S_ISREG(os.fstat(fd).st_mode):\n                return None\n"
           "            with open(fd, 'rb', closefd=False) as f:\n"
           "                for chunk in iter(lambda: f.read(1 << 20), b''):\n                    h.update(chunk)\n"
           "        except (OSError, ValueError):\n            return None\n"
           "        finally:\n            os.close(fd)\n"
           "        return read[1] if h.hexdigest() == read[1] else None\n")
_SP_V3_CMP = ("        h = hashlib.sha256()\n        try:\n            with open(source, 'rb') as f:\n"
              "                for chunk in iter(lambda: f.read(1 << 20), b''):\n                    h.update(chunk)\n"
              "        except (OSError, ValueError):\n            return None\n"
              "        return read[1] if h.hexdigest() == read[1] else None\n")
_SP_GUARD = "        if not read or not isinstance(source, (str, bytes, os.PathLike)) or not os.fspath(source):\n"
_SP_LOOP = ("                for chunk in iter(lambda: f.read(1 << 20), b''):\n"
            "                    h.update(chunk)\n")


def _sp_identity(expr):
    """The V2 (s51f) decision by file identity, with `expr` (over st = os.stat(source) now and r = the fstat
    tuple taken at read time) as the test: s52x P1-P5 rebuilt against the V3 code."""
    return ((_SP_LOAD, "        with open(path, 'rb') as f:\n            raw = f.read()\n"
                       "            _st = os.fstat(f.fileno())\n        data = json.loads(_text_mode_str(raw))\n"),
            (_SP_READ, "        self._survivors_read = (path, hashlib.sha256(raw).hexdigest(),\n"
                       "            (_st.st_dev, _st.st_ino, _st.st_size, _st.st_mtime_ns))\n"),
            (_SP_CMP, "        try:\n            st = os.stat(source)\n        except (OSError, ValueError):\n"
                      "            return None\n        r = read[2]\n"
                      f"        return read[1] if ({expr}) else None\n"))


_LOADS = "json.loads(_text_mode_str(raw))"
_HELPER = "    return io.TextIOWrapper(io.BytesIO(raw)).read()"
_DECODED = "hashlib.sha256(_text_mode_str(raw).encode())"
_C13_SAFE_SHA = "    if sha_sink is not None:\n        sha_sink[path] = hashlib.sha256(raw).hexdigest()\n    return data\n"
_C13_TEL_SHA = "            sha_sink[path] = hashlib.sha256(raw).hexdigest()\n        return data\n"
_AMO_WIN = "            self.sha256 = hashlib.sha256(raw).hexdigest()\n            self.results = json.loads"
_AMO_HIST = "            self.sha256 = hashlib.sha256(raw).hexdigest()\n            data = json.loads"
_AMO_FB = "            self.sha256 = hashlib.sha256(raw).hexdigest()\n        except (json.JSONDecodeError"
_AMO_CFG = "cfg.source_path, cfg.source_sha256 = path, hashlib.sha256(raw).hexdigest()"
# (gate, mutant id, reason, mutant spec as the gate takes it)
MUTANTS = (
    ("B7", "M7", "window_optimizer_results gets the lottery history's sha (wrong file)",
     ("'sha256': self.window_analyzer.sha256}", "'sha256': self.pattern_analyzer.sha256}")),
    ("B9", "M9", "loaded survivors sha never stored (hash missing)", (_SP_READ, "        pass\n")),
    ("B10_ALL8ROLES", "M10", "lottery_history role mapped to the prediction pool path (wrong file)",
     ('("lottery_history", lottery_history_path)', '("lottery_history", prediction_pool_path)')),
    ("B11", "M11", "written history sha dropped before the flag (hash missing)",
     ('        written["history_sha256"] = sha\n', "        pass\n")),
    ("ENC", "MA1_AMO", "adaptive_meta_optimizer.py parses the bytes with json.loads again (s48h)",
     ("amo", _LOADS, "json.loads(raw)")),
    ("ENC", "MA1_C13", "chapter_13_diagnostics.py parses the bytes with json.loads again (s48h)",
     ("c13", _LOADS, "json.loads(raw)")),
    ("ENC", "MA1_SP", "selfplay_orchestrator.py parses the bytes with json.loads again (s48h)",
     ("sp", _LOADS, "json.loads(raw)")),
    ("ENC", "MA1_UTF8", "Ch13 decodes as UTF-8 always, not as text mode did (differs in a non-UTF-8 locale)",
     ("c13", _HELPER, "    return raw.decode('utf-8')")),
    # s54f, s52x V6: newline translation dropped (seen only in the exception message)
    ("ENC", "MV6_NO_XLATE", "Ch13 decodes with the locale encoding, no newline translation (s52x E1)",
     ("c13", _HELPER, "    return raw.decode(__import__('locale').getpreferredencoding(False))")),
    ("ENC", "MV6_NEWLINE_EMPTY", "selfplay TextIOWrapper(newline=''): no translation (s52x E2)",
     ("sp", _HELPER, "    return io.TextIOWrapper(io.BytesIO(raw), newline='').read()")),
    # s54f, s52x V5: hash on the decoded text, or a BOM-stripping decode
    ("B7", "MV5_AMO_CFG", "AMO config sha on the decoded text, not the bytes",
     (_AMO_CFG, _AMO_CFG.replace("hashlib.sha256(raw)", _DECODED))),
    ("B7", "MV5_AMO_WIN", "AMO window results sha on the decoded text (s52x B7_HASH_DECODED_TEXT)",
     (_AMO_WIN, _AMO_WIN.replace("hashlib.sha256(raw)", _DECODED))),
    ("B7", "MV5_AMO_HIST", "AMO lottery history sha on the decoded text",
     (_AMO_HIST, _AMO_HIST.replace("hashlib.sha256(raw)", _DECODED))),
    ("B7", "MV5_AMO_FB", "AMO feedback sha on the decoded text",
     (_AMO_FB, _AMO_FB.replace("hashlib.sha256(raw)", _DECODED))),
    ("B7", "MV5_AMO_FB_SIG", "AMO feedback decoded as utf-8-sig: a BOM file loads (accepts what BASE rejected)",
     ("self.feedback_history = json.loads(_text_mode_str(raw))",
      "self.feedback_history = json.loads(raw.decode('utf-8-sig'))")),
    ("B10_ALL8ROLES", "MV5_C13_SAFE", "Ch13 load_json_safe sha on the decoded text (s52x B6/E3)",
     (_C13_SAFE_SHA, _C13_SAFE_SHA.replace("hashlib.sha256(raw)", _DECODED))),
    ("B10_ALL8ROLES", "MV5_C13_TEL", "Ch13 telemetry sha on the decoded text",
     (_C13_TEL_SHA, _C13_TEL_SHA.replace("hashlib.sha256(raw)", _DECODED))),
    ("B10_ALL8ROLES", "MV5_C13_TEL_SIG", "Ch13 telemetry decoded as utf-8-sig: a BOM file loads",
     ("        data = json.loads(_text_mode_str(raw))\n        if sha_sink is not None:\n            sha_sink",
      "        data = json.loads(raw.decode('utf-8-sig'))\n        if sha_sink is not None:\n            sha_sink")),
    # s54f, s52x V3 (B1-B5): the four optional roles present, and each role's path
    ("B10_ALL8ROLES", "MV3_CONFMAP_NO_SINK", "confidence_map never hashed even when present (s52x B1)",
     ("    return load_json_safe(path, {}, sha_sink)\n", "    return load_json_safe(path, {})\n")),
    ("B10_ALL8ROLES", "MV3_POLICIES_NO_SINK", "policies never hashed even when present (s52x B2)",
     ("policies = load_json_safe(policies_path, {}, shas)", "policies = load_json_safe(policies_path, {})")),
    ("B10_ALL8ROLES", "MV3_TELEMETRY_NO_SHA", "learning_telemetry never hashed even when present (s52x B3)",
     (_C13_TEL_SHA, "            pass\n        return data\n")),
    ("B10_ALL8ROLES", "MV3_MODELMETA_WRONG_FILE", "model_meta role reports the confidence_map file (s52x B4)",
     ('("model_meta", model_meta_path)', '("model_meta", confidence_map_path)')),
    ("B10_ALL8ROLES", "MV3_PATH_FIELD_NULL", "every role's path written as null (s52x B5)",
     ('{r: {"path": p, "sha256": shas.get(p)}', '{r: {"path": None, "sha256": shas.get(p)}')),
    ("B10_ALL8ROLES", "MV3_PATH_DEFAULT", "policies role reports the default file name, not the one read",
     ('("policies", policies_path)', '("policies", DEFAULT_POLICIES)')),
    # B9 by hash (s54f; s52x V1, V2, V4)
    ("B9_PATHS", "MA2_STR", "B9 compares path strings (s48h): ./survivors.json, symlink, copy get null",
     (_SP_EMIT, "        candidate_dict['survivors_sha256'] = (_read[1] if _read and str(_read[0]) == "
                "str(candidate.survivors_source) else None)\n")),
    ("B9_PATHS", "MA2_ANY", "B9 records the read sha whatever the source now holds",
     (_SP_EMIT, "        candidate_dict['survivors_sha256'] = _read[1] if _read else None\n")),
    ("B9_PATHS", "MV2_V2_IDENTITY", "the V2 (dev, ino, size, mtime) identity restored (s52x V1/V2)",
     _sp_identity("(st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) == r")),
    ("B9_PATHS", "MP1_DEV_INO_ONLY", "identity = (dev, ino) only (s52x P1)",
     _sp_identity("(st.st_dev, st.st_ino) == r[:2]")),
    ("B9_PATHS", "MP2_SAMEFILE_NOW", "os.path.samefile(read path, source) at emit (s52x P2)",
     ((_SP_CMP, "        try:\n            return read[1] if os.path.samefile(read[0], source) else None\n"
                "        except (OSError, ValueError):\n            return None\n"),)),
    ("B9_PATHS", "MP3_ERROR_SHA", "a missing or unreadable source records the read sha (s52x P3)",
     (_SP_CMP, _SP_CMP.replace("        except (OSError, ValueError):\n            return None\n",
                               "        except (OSError, ValueError):\n            return read[1]\n"))),
    ("B9_PATHS", "MP4_SIZE_MTIME_ONLY", "identity = (size, mtime_ns) only (s52x P4)",
     _sp_identity("(st.st_size, st.st_mtime_ns) == r[2:]")),
    ("B9_PATHS", "MP5_SIZE_ONLY", "same size counts as the same file (P5's fstat no longer exists; size check)",
     _sp_identity("st.st_size == r[2]")),
    ("B9_PATHS", "MV4_HASH_NOW", "records the sha of the source as it is now, not of the bytes read",
     (_SP_CMP, _SP_CMP.replace("return read[1] if h.hexdigest() == read[1] else None", "return h.hexdigest()"))),
    ("B9_PATHS", "MV5_SP_DECODED", "selfplay hashes the decoded text at read, not the bytes",
     (_SP_READ, _SP_READ.replace("hashlib.sha256(raw)", _DECODED))),
    # s58h: attack s56y G3 (MQ1-MQ3) and the G1/G2 fix (MG1, MG2)
    ("B9_SOURCE_KINDS", "MQ1_PREFIX", "(attack s56y MQ1) compare only a 12-hex prefix of the two sha256",
     ("        return read[1] if h.hexdigest() == read[1] else None\n",
      "        return read[1] if h.hexdigest()[:12] == read[1][:12] else None\n")),
    ("B9_PATHS", "MQ2_FIRST_MIB", "(attack s56y MQ2) hash only the first 1 MiB of the source",
     (_SP_LOOP, "                h.update(f.read(1 << 20))\n")),
    ("B9_SOURCE_KINDS", "MQ3_NO_GUARD", "(attack s56y MQ3) the str/bytes/PathLike guard removed (int source)",
     (_SP_GUARD, "        if not read:\n")),
    ("B9_SOURCE_KINDS", "MG1_BLOCKING_OPEN", "(attack s56y G1) the V3 check: blocking open, no regular-file test",
     (_SP_CMP, _SP_V3_CMP)),
    ("B9_SOURCE_KINDS", "MG2_NO_REGCHECK", "(attack s56y G1) non-blocking open kept, regular-file test removed",
     ("            if not stat.S_ISREG(os.fstat(fd).st_mode):\n                return None\n", "")),
    ("B9_SOURCE_KINDS", "MQ5_DRAIN", "(R2 fix, Beta Q14) the check reads the source to decide and returns "
     "null: the FIFO's queued bytes are drained",
     (_SP_CMP, ("        try:\n            fd = os.open(source, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0))\n"
                "        except (OSError, ValueError):\n            return None\n"
                "        try:\n"
                "            with open(fd, 'rb', closefd=False) as f:\n                f.read()\n"
                "        except (OSError, ValueError):\n            return None\n"
                "        finally:\n            os.close(fd)\n        return None\n"))),
    # R3 fix, attack s66x MF2, Beta Q14's name: the regular-file test also lets FIFOs through
    ("B9_SOURCE_KINDS", "MQ4_FIFO_HASH", "(Beta Q14; attack s66x MF2) the regular-file test also lets FIFOs "
     "through: the check crashes on the fifo_writer case (TypeError: object supporting the buffer API "
     "required, at h.update(chunk) on the non-blocking read's None)",
     ("            if not stat.S_ISREG(os.fstat(fd).st_mode):\n                return None\n",
      "            _m = os.fstat(fd).st_mode\n"
      "            if not stat.S_ISREG(_m) and not stat.S_ISFIFO(_m):\n                return None\n")),
)


def one(job, out):
    kind, name, mid, label, spec = job
    fn = GATES[name]
    try:
        if kind == "gate":
            return (name, "PASS", fn(out))
        fn(out, tag=f"mut_{mid}", mutant=spec)
        return (mid, "SURVIVED", label)
    except GateFail as e:
        return (name, "FAIL", str(e)) if kind == "gate" else (mid, "KILLED", f"{label}: {e}")
    except Exception as e:  # an error is a failure for a gate, and NOT a kill for a mutant
        return (name if kind == "gate" else mid, "ERROR", f"{type(e).__name__}: {e}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--enc-child":
        enc_child(*sys.argv[2:5])
        return 0
    if len(sys.argv) > 1 and sys.argv[1] == "--b9p-child":
        b9p_child(*sys.argv[2:8])
        return 0
    if len(sys.argv) > 1 and sys.argv[1] == "--b9k-child":
        b9k_child(*sys.argv[2:6])
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", choices=sorted(GATES), default=list(GATES))
    a = ap.parse_args()
    out = Path(a.out).resolve()
    for bad in ("/tmp", "/dev/shm", "/var/tmp"):
        check(not str(out).startswith(bad), f"--out under {bad} refused")
    fresh(out)
    jobs = [("gate", n, None, None, None) for n in a.only] + \
        [("mutant", g, mid, label, spec) for g, mid, label, spec in MUTANTS if g in a.only]
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        results = list(ex.map(lambda j: one(j, out), jobs))
    gates = [r for r, j in zip(results, jobs) if j[0] == "gate"]
    muts = [r for r, j in zip(results, jobs) if j[0] == "mutant"]
    print("\nGATES")
    for n, st, msg in gates:
        print(f"  {n:13s} {st}  {msg}")
    print("\nMUTANTS")
    for n, st, msg in muts:
        print(f"  {n:8s} {st:8s} {msg}")
    ok = all(st == "PASS" for _, st, _ in gates) and all(st == "KILLED" for _, st, _ in muts)
    print(f"\n{sum(st == 'PASS' for _, st, _ in gates)}/{len(gates)} gates PASS, "
          f"{sum(st == 'KILLED' for _, st, _ in muts)}/{len(muts)} mutants KILLED")
    print("RESULT:", "ALL PASS, ALL MUTANTS KILLED" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
