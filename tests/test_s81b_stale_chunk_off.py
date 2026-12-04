#!/usr/bin/env python3
"""
tests/test_s81b_stale_chunk_off.py -- s81b (2026-12-03): close the Step 3 stale-chunk fault on
the OFF arm (TODO_CONSOLIDATED.md:74; Beta X-ITEM4-STEP2 R1 Q2; owner ruling 2026-12-03 11:29).
On arm unchanged (item 4b, tests/test_item4b_input_binding.py).

Run from the worktree root, torch venv, CPU only:
    python3 -B -u tests/test_s81b_stale_chunk_off.py [--out DIR] [--only-gates] [--keep]

WHAT IS UNDER TEST (step2_apply off; the on arm must not change):
  a  node drop      a node whose chunk copy fails gets no jobs for this run and one WARNING
                    naming it carries the copy's error text (the off arm of Phase 2, like the
                    on arm's item 4b fix 1); dispatch and pull exclude it.
  b  chunk binding  every off job carries --chunk-sha256 (its chunk bytes, no pin); the worker
                    scores only bytes that hash to it, else the job fails with a named error
                    and the existing retry-on-localhost path re-runs it on the fresh bytes.
  c  aggregate      off: the scored rows and their seed set must equal the NPZ's, else the
                    aggregate refuses (non-zero exit, named message) before writing.
  e  [s85a]         s84x attack findings 6 and 11: G7b duplicated rows refused, G7c a non-int
                    row seed refused (never coerced), G3b a leftover dispatch config ignored,
                    G4b the worker scores the bytes it checked (file swapped after the check).
  d  error rows     [s83b] the merge refuses on ANY row carrying an 'error' key (the worker's
                    {'seed', 'score': 0.0, 'features': {}, 'error': ...} form,
                    full_scoring_worker.py:528), off AND on, with the named message
                    "STEP3 MERGE REFUSED: N error row(s)", the count per chunk file and the
                    first error text; survivors_with_scores.json is not written. Owner rulings
                    2026-12-03 12:04/12:07 (strict: no tolerance).

REAL CODE, SYNTHETIC DATA, like the item 4b suite (whose machinery is imported): the generator,
the worker main() in a child of tests/test_item4b_input_binding.py, the aggregate heredoc cut
out of run_step3_full_scoring.sh, the shell with the ramdisk preload stub, and the run-stub
coordinator that runs the real load_config/assign and executes jobs with the real worker,
retrying failed jobs on localhost (tests/test_item4b_input_binding.py COORD_RUN_STUB).

MUTANTS: one text change in a scratch copy of one source file; each must turn its gate red.
Writes only under --out (logs/, git-ignored). Never writes /dev/shm.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TFM_RIG_PROFILE"] = "config"      # opt-out: config addresses, no resolver needed
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location("t4b", REPO / "tests" / "test_item4b_input_binding.py")
t4b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t4b)

CHANGED = ["generate_step3_scoring_jobs.py", "full_scoring_worker.py",
           "run_step3_full_scoring.sh", "utils/step2_config.py"]
DISPATCH_CFG = t4b.DISPATCH_CFG
CHUNK_ARG, PIN_ARG, JOB_ARG = t4b.CHUNK_ARG, t4b.PIN_ARG, t4b.JOB_ARG
BINDING_KEY, ROW_KEY = t4b.BINDING_KEY, t4b.ROW_KEY
OFF_ERR = "off-mode chunk refused"            # the named worker error (s81b, off)
HISTORY_KEY = "step2_history"                 # [s83b] metadata.step2_history (utils/step2_config.py)

RESULTS, MUTANTS = t4b.RESULTS, t4b.MUTANTS      # the gate() tally and the mutant register
gate, env0, sha_b, sha_f = t4b.gate, t4b.env0, t4b.sha_b, t4b.sha_f


# ================================================================ trees and scenarios
class Ctx:
    pass


C_GLOBAL = None


def new_tree(C, name, overrides=None, gen="B", remote_node=False, extra=None):
    ov = dict(overrides or {})
    ov.update(extra or {})
    r = t4b.build_tree(REPO, C.T / name, ov)
    t4b.place(r, C, gen, remote_node=remote_node)
    return r


def stale_chunks_a(C):
    """Generation A's chunk bytes (a stale copy left at a node's chunk path)."""
    if getattr(C, "chunks_a", None) is None:
        r = new_tree(C, "gen_a", None, "A")
        p = t4b.run_gen(r, "off")
        if p.returncode != 0:
            raise RuntimeError(f"gen A rc {p.returncode}")
        C.chunks_a = {f.name: f.read_bytes() for f in sorted((r / "scoring_chunks").glob("*.json"))}
    return C.chunks_a


# ---------------------------------------------------------------- (a) transfer, off
def sc_transfer_off(C, ov=None, tag="tr"):
    """G1.off_copy_fail_drops_node: stub scp fails only the chunk copy to stubnode -> one
    WARNING naming it, no success line for it, dispatch reached with step3_dispatch_nodes.json
    holding localhost only, stubnode recorded as left out.
    G2.off_copy_fail_keeps_error: the WARNING carries the stub scp's stderr text.
    G3.off_all_copies_ok_dispatch_config: no failure -> no dispatch config is written and
    dispatch uses distributed_config.json (the off success path is unchanged)."""
    out = {}
    extra = {"scripts_coordinator.py": t4b.COORD_STUB}
    r = new_tree(C, f"{tag}_fail", ov, "B", remote_node=True, extra=extra)
    p, disp = t4b.run_shell(r, "off", 1, chunks_only=True)
    argv = (r / "DISPATCHED").read_text().split() if disp else []
    cfgp = r / DISPATCH_CFG
    cfg = json.loads(cfgp.read_text()) if cfgp.is_file() else {}
    hosts = [n.get("hostname") for n in cfg.get("nodes", [])]
    excl = (cfg.get("step2_dispatch") or {}).get("excluded_nodes")
    reason = (cfg.get("step2_dispatch") or {}).get("reason", "")
    used = argv[argv.index("--config") + 1] if "--config" in argv else None
    warn = [l for l in p.stdout.splitlines() if "no jobs go to stubnode" in l]
    out["G1.off_copy_fail_drops_node"] = (
        disp and used == DISPATCH_CFG and hosts == ["localhost"] and excl == ["stubnode"]
        and "off" in reason and len(warn) == 1 and "[s81b]" in warn[0]
        and "(--step2-apply off)" in warn[0]
        and "✓ Chunks distributed to stubnode" not in p.stdout,
        f"dispatched {disp}; --config {used}; nodes {hosts}; excluded {excl}; reason {reason!r}; "
        f"warning lines {warn}")
    out["G2.off_copy_fail_keeps_error"] = (
        bool(warn) and "stub scp" in warn[0] and "scoring_chunks" in warn[0],
        f"warning carries the copy's error text: {warn[0][:160] if warn else None}")
    r2 = new_tree(C, f"{tag}_ok", ov, "B", remote_node=True, extra=extra)
    p2, disp2 = t4b.run_shell(r2, "off", 0, chunks_only=True)
    argv2 = (r2 / "DISPATCHED").read_text().split() if disp2 else []
    used2 = argv2[argv2.index("--config") + 1] if "--config" in argv2 else None
    out["G3.off_all_copies_ok_dispatch_config"] = (
        disp2 and used2 == "distributed_config.json" and not (r2 / DISPATCH_CFG).exists()
        and "no jobs go to" not in p2.stdout,
        f"dispatched {disp2}; --config {used2}; dispatch config written {(r2 / DISPATCH_CFG).exists()}")
    # [s85a] G3b.off_stale_dispatch_config_ignored: a dispatch config left by an earlier run
    # (localhost only, marked) sits in the tree before a healthy off run -> the run still
    # dispatches with distributed_config.json and the leftover is gone.
    r3 = new_tree(C, f"{tag}_stalecfg", ov, "B", remote_node=True, extra=extra)
    dc = json.loads((r3 / "distributed_config.json").read_text())
    dc["nodes"] = [n for n in dc.get("nodes", []) if n.get("hostname") == "localhost"]
    dc["step2_dispatch"] = {"source": "s85a stale leftover", "excluded_nodes": ["stubnode"]}
    (r3 / DISPATCH_CFG).write_text(json.dumps(dc))
    p3, disp3 = t4b.run_shell(r3, "off", 0, chunks_only=True)
    argv3 = (r3 / "DISPATCHED").read_text().split() if disp3 else []
    used3 = argv3[argv3.index("--config") + 1] if "--config" in argv3 else None
    out["G3b.off_stale_dispatch_config_ignored"] = (
        disp3 and used3 == "distributed_config.json" and not (r3 / DISPATCH_CFG).exists()
        and "no jobs go to" not in p3.stdout,
        f"leftover {DISPATCH_CFG} placed; dispatched {disp3}; --config {used3}; "
        f"leftover still present {(r3 / DISPATCH_CFG).exists()}")
    return out


# ---------------------------------------------------------------- (b) worker, off
def sc_worker_off(C, ov=None, tag="w"):
    """G4.off_worker_refuses_stale_chunk: generation B's job, generation A's bytes at the
    seeds path (same seeds, other bytes) -> rc 1, no rows, the named off error.
    G5.off_worker_scores_fresh: B's bytes -> rc 0, rows, no step2 stamp of any kind.
    G6.off_worker_half_bound_refused: --step2-pin-digest without a delivery -> refused (named);
    a legacy off job (no binding args at all) still scores -> rc 0."""
    out = {}
    r = new_tree(C, f"{tag}", ov, "A")
    if t4b.run_gen(r, "off").returncode != 0:
        return {k: (False, "gen A failed") for k in ("G4", "G5", "G6")}
    t4b.stage(r)                                  # A's bytes at the remote path
    chunks_a = {f.name: f.read_bytes() for f in sorted((r / "scoring_chunks").glob("*.json"))}
    shutil.copyfile(C.fx / "B.npz", r / "bidirectional_survivors_binary.npz")
    if t4b.run_gen(r, "off").returncode != 0:
        return {k: (False, "gen B failed") for k in ("G4", "G5", "G6")}
    jobs = t4b.jobs_of(r) or []
    j0 = jobs[0]
    a0 = t4b.remap(j0["args"], r)
    o = t4b.out_of(a0)
    if o.exists():
        o.unlink()
    stale = t4b.run_worker(r, a0, "stale")        # the remote still holds A's chunk_0000
    pre = (chunks_a["chunk_0000.json"] != (r / "scoring_chunks" / "chunk_0000.json").read_bytes()
           and sorted(x["seed"] for x in json.loads(chunks_a["chunk_0000.json"]))
           == sorted(x["seed"] for x in json.loads((r / "scoring_chunks" / "chunk_0000.json").read_text())))
    out["G4.fixture_chunk0_same_seeds_other_bytes"] = (pre, "chunk 0 of A and B: same seeds, other bytes")
    out["G4.off_worker_refuses_stale_chunk"] = (
        pre and stale.get("rc") not in (0, None) and not o.exists()
        and OFF_ERR in stale.get("text", "").lower() and "stale" in stale.get("text", "").lower(),
        f"rc {stale.get('rc')}, rows written {o.exists()}, text {stale.get('text', '')[-220:]}")
    t4b.stage(r)                                  # B's bytes now at the remote path
    if o.exists():
        o.unlink()
    fresh = t4b.run_worker(r, a0, "fresh")
    rows = json.loads(o.read_text()) if o.is_file() else []
    out["G5.off_worker_scores_fresh"] = (
        fresh.get("rc") == 0 and o.is_file() and bool(rows)
        and not any((x.get("metadata") or {}).get(BINDING_KEY) for x in rows)
        and not any((x.get("metadata") or {}).get(ROW_KEY) for x in rows),
        f"rc {fresh.get('rc')}, {len(rows)} rows, no step2 stamp")
    if CHUNK_ARG in a0:
        i = a0.index(CHUNK_ARG)
        half = a0[:i + 2] + [PIN_ARG, "0" * 64]           # chunk + pin, no delivery (half-bound)
        legacy = a0[:i] + a0[i + 2:]                      # a pre-s81b off job: no binding args
    else:
        half, legacy = None, list(a0)                     # pre-s81b base: every off job is "legacy"
    if half is None:
        hb_ok, hb_det = False, "no --chunk-sha256 on off jobs (pre-s81b base code)"
    else:
        if o.exists():
            o.unlink()
        hb = t4b.run_worker(r, half, "half")
        hb_ok = hb.get("rc") not in (0, None) and not o.exists() \
            and OFF_ERR in hb.get("text", "").lower()
        hb_det = f"half-bound rc {hb.get('rc')}, rows {o.exists()}, text {hb.get('text', '')[-160:]}"
    if o.exists():
        o.unlink()
    lg = t4b.run_worker(r, legacy, "legacy")
    out["G6.off_worker_half_bound_refused"] = (hb_ok, hb_det)
    out["G6.legacy_off_job_scores"] = (
        lg.get("rc") == 0 and o.is_file(),
        f"legacy off job (no --chunk-sha256) rc {lg.get('rc')}, rows {o.is_file()}")
    return out


# [s85a] the worker as t4b.runner_main runs it, with verify_chunk_bytes wrapped: after the real
# hash check passes, the file at the checked path is overwritten with other bytes (spec "swap").
SWAP_RUNNER = r'''
import json, os, sys
spec = json.loads(open(sys.argv[1]).read())
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.chdir(spec["tree"])
sys.path.insert(0, spec["tree"])
out = {"rc": None, "error": None, "swapped": 0}
import torch
torch.set_num_threads(2)
if torch.cuda.is_available():
    raise SystemExit("runner is CPU-only but torch sees CUDA")
import utils.step2_config as s2
_orig = s2.verify_chunk_bytes
_swap = open(spec["swap"], "rb").read()
def _verify_then_swap(data, binding, path=""):
    _orig(data, binding, path)
    with open(path, "wb") as f:
        f.write(_swap)
    out["swapped"] += 1
s2.verify_chunk_bytes = _verify_then_swap
import full_scoring_worker as fsw
fsw.setup_gpu_environment = lambda gpu_id: None
sys.argv = ["full_scoring_worker.py"] + spec["argv"]
try:
    fsw.main()
    out["rc"] = 0
except SystemExit as e:
    out["rc"] = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
except Exception as e:
    out["rc"] = 99
    out["error"] = f"{type(e).__name__}: {e}"
open(spec["result"], "w").write(json.dumps(out))
'''


def sc_worker_swap(C, ov=None, tag="ws"):
    """G4b.off_worker_scores_checked_bytes: generation B's off job 0; once the worker's hash
    check of chunk_0000 passes, the file at that path is swapped for chunk_0001's bytes (other
    seeds) -> rc 0 and the rows' seeds are chunk_0000's (the checked bytes), not chunk_0001's."""
    r = new_tree(C, f"{tag}", ov, "B")
    if t4b.run_gen(r, "off").returncode != 0:
        return {"G4b.off_worker_scores_checked_bytes": (False, "gen B failed")}
    t4b.stage(r)
    j0 = (t4b.jobs_of(r) or [])[0]
    a0 = t4b.remap(j0["args"], r)
    o = t4b.out_of(a0)
    if o.exists():
        o.unlink()
    src = r / "scoring_chunks"
    want = sorted(int(x["seed"]) for x in json.loads((src / "chunk_0000.json").read_text()))
    other = sorted(int(x["seed"]) for x in json.loads((src / "chunk_0001.json").read_text()))
    seeds_path = Path(a0[a0.index("--seeds-file") + 1])
    runner = r / "s85a_swap_runner.py"
    runner.write_text(SWAP_RUNNER)
    spec = {"tree": str(r), "argv": a0, "result": str(r / "w_swap.json"),
            "swap": str(src / "chunk_0001.json")}
    sp = r / "w_swap.spec.json"
    sp.write_text(json.dumps(spec))
    p = subprocess.run([sys.executable, "-B", str(runner), str(sp)],
                       capture_output=True, text=True, env=env0())
    (r / "w_swap.log").write_text(p.stdout[-20000:] + "\n--- stderr\n" + p.stderr[-20000:])
    res = json.loads(Path(spec["result"]).read_text()) if Path(spec["result"]).is_file() else \
        {"rc": p.returncode, "error": "runner wrote no result"}
    rows = json.loads(o.read_text()) if o.is_file() else []
    got = sorted(int(x["seed"]) for x in rows)
    swapped = (res.get("swapped") == 1 and seeds_path.read_bytes() == (src / "chunk_0001.json").read_bytes())
    return {"G4b.off_worker_scores_checked_bytes": (
        want != other and CHUNK_ARG in a0 and swapped and res.get("rc") == 0 and got == want,
        f"swap after check {swapped}; rc {res.get('rc')} {res.get('error') or ''}; "
        f"{len(got)} rows; seeds == checked chunk_0000 {got == want}; "
        f"== swapped-in chunk_0001 {got == other}")}


# ---------------------------------------------------------------- (c) aggregate, off
def good_results_b(C):
    """Generation B scored end to end in a clean tree: the result bytes for run_aggregate."""
    if getattr(C, "res_b", None) is None:
        r = new_tree(C, "good_b", None, "B")
        if t4b.run_gen(r, "off").returncode != 0:
            raise RuntimeError("gen B failed")
        t4b.stage(r)
        runs = t4b.run_jobs(r, "B")
        if not all(x[1].get("rc") == 0 and x[2].is_file() for x in runs):
            raise RuntimeError(f"B workers failed: {[x[1].get('rc') for x in runs]}")
        C.res_b = {x[2].name: x[2].read_bytes() for x in runs if x[2].is_file()}
    return C.res_b


def npz_seeds_b(C):
    if getattr(C, "npz_b", None) is None:
        sys.path.insert(0, str(REPO))
        from utils.survivor_loader import load_survivors
        C.npz_b = sorted(int(s) for s in load_survivors(
            C.fx / "B.npz", return_format="array").data["seeds"].tolist())
    return C.npz_b


def sc_aggregate_off(C, ov=None, tag="ag"):
    """G7.off_aggregate_refuses_short: one row dropped from chunk 0 -> refuse, named message,
    no survivors_with_scores.json.
    G8.off_aggregate_refuses_foreign: chunk 1's rows replaced by seeds not in the NPZ -> refuse.
    G9.off_aggregate_passes_good: the good set -> rc 0, written, seeds and count equal the NPZ's."""
    out = {}
    r = new_tree(C, f"{tag}", ov, "B")
    if t4b.run_gen(r, "off").returncode != 0:
        return {k: (False, "gen B failed") for k in ("G7", "G8", "G9")}
    res = good_results_b(C)
    p9, sv9, _ = t4b.run_aggregate(r, res, "off", "good")
    seeds = sorted(int(x["seed"]) for x in json.loads(sv9)) if sv9 is not None else None
    out["G9.off_aggregate_passes_good"] = (
        p9.returncode == 0 and sv9 is not None and seeds == npz_seeds_b(C)
        and len(seeds) == len(npz_seeds_b(C)),
        f"rc {p9.returncode}; survivors written {sv9 is not None}; {len(seeds or [])} seeds "
        f"== NPZ {len(npz_seeds_b(C))}")
    short = dict(res)
    rows0 = json.loads(short["chunk_0000.json"])
    short["chunk_0000.json"] = json.dumps(rows0[:-1]).encode()
    p7, sv7, _ = t4b.run_aggregate(r, short, "off", "short")
    out["G7.off_aggregate_refuses_short"] = (
        p7.returncode != 0 and sv7 is None and "[s81b]" in p7.stdout and "refused" in p7.stdout
        and "differ from the NPZ" in p7.stdout,
        f"rc {p7.returncode}; survivors written {sv7 is not None}; "
        f"{[l for l in p7.stdout.splitlines() if 'refused' in l][-1:]}")
    foreign = dict(res)
    for_chunk1 = json.loads(foreign["chunk_0001.json"])
    want = set(npz_seeds_b(C))
    other = 1
    while other in want:
        other += 1
    for x in for_chunk1:
        x["seed"] = other
    foreign["chunk_0001.json"] = json.dumps(for_chunk1).encode()
    p8, sv8, _ = t4b.run_aggregate(r, foreign, "off", "foreign")
    out["G8.off_aggregate_refuses_foreign"] = (
        p8.returncode != 0 and sv8 is None and "[s81b]" in p8.stdout and "refused" in p8.stdout,
        f"rc {p8.returncode}; survivors written {sv8 is not None}; "
        f"{[l for l in p8.stdout.splitlines() if 'refused' in l][-1:]}")
    # [s85a] G7b.off_aggregate_refuses_duplicated: chunk 0's rows appear twice (the seed set is
    # unchanged, the row count is not) -> refuse, named message, nothing written.
    dup = dict(res)
    dup["chunk_0000.json"] = json.dumps(rows0 + rows0).encode()
    p7b, sv7b, _ = t4b.run_aggregate(r, dup, "off", "dup")
    out["G7b.off_aggregate_refuses_duplicated"] = (
        p7b.returncode != 0 and sv7b is None and "[s81b]" in p7b.stdout
        and "differ from the NPZ" in p7b.stdout,
        f"rc {p7b.returncode}; survivors written {sv7b is not None}; "
        f"{[l for l in p7b.stdout.splitlines() if 'refused' in l][-1:]}")
    # [s85a] G7c.off_aggregate_refuses_non_int_seed: one chunk-0 row's seed written as a string
    # ("11"), or as a float that truncates to it (11.9) -> refuse with the named not-integers
    # message, nothing written; never coerced.
    seed0 = int(rows0[0]["seed"])
    det7c, ok7c = [], True
    for kind, val in (("str", str(seed0)), ("float", seed0 + 0.9)):
        bad = dict(res)
        rows_bad = json.loads(bad["chunk_0000.json"])
        rows_bad[0]["seed"] = val
        bad["chunk_0000.json"] = json.dumps(rows_bad).encode()
        pc, svc, _ = t4b.run_aggregate(r, bad, "off", f"nonint_{kind}")
        ok_k = (pc.returncode != 0 and svc is None and "[s81b]" in pc.stdout
                and "not integers" in pc.stdout and "refusing to coerce" in pc.stdout)
        ok7c = ok7c and ok_k
        det7c.append(f"{kind} {val!r}: rc {pc.returncode}, written {svc is not None}, "
                     f"{[l for l in pc.stdout.splitlines() if 'refused' in l][-1:]}")
    out["G7c.off_aggregate_refuses_non_int_seed"] = (ok7c, "; ".join(det7c))
    return out


# ---------------------------------------------------------------- (d) error rows [s83b]
def sc_merge_error_row(C, ov=None, tag="er"):
    """G12.merge_refuses_error_row_off: the good off set with one chunk-0 row replaced by the
    worker's error-row form (full_scoring_worker.py:528) -> the merge refuses (non-zero exit,
    the named STEP3 MERGE REFUSED message with the per-chunk count and the first error text)
    and survivors_with_scores.json is not written.
    G13.merge_refuses_error_row_on: the same error row under on, stamped as the real worker
    stamps it (metadata.step2_binding + metadata.step2_history, applied to every row including
    error rows, full_scoring_worker.py:810-819) -> the merge refuses. The on arm's
    check_aggregate ACCEPTS a stamped error row (its seed is the chunk's and its stamps match),
    so the merge check is what must catch it on that arm too.
    G14.merge_passes_zero_error_rows_on: the same stamped set without the error row -> rc 0,
    survivors written (the G13 setup is itself a valid on run)."""
    out = {}
    r = new_tree(C, f"{tag}_off", ov, "B")
    if t4b.run_gen(r, "off").returncode != 0:
        return {k: (False, "gen B off failed") for k in ("G12", "G13", "G14")}
    res = good_results_b(C)
    err = dict(res)
    rows0 = json.loads(err["chunk_0000.json"])
    err_row = {"seed": rows0[0]["seed"], "score": 0.0, "features": {},
               "error": "injected scoring failure"}
    rows0[0] = err_row                                # the worker writes it INSTEAD of the row
    err["chunk_0000.json"] = json.dumps(rows0).encode()
    p, sv, _ = t4b.run_aggregate(r, err, "off", "error_row")
    out["G12.merge_refuses_error_row_off"] = (
        p.returncode != 0 and sv is None and "STEP3 MERGE REFUSED: 1 error row(s)" in p.stdout
        and "chunk_0000.json: 1 error row(s)" in p.stdout
        and "injected scoring failure" in p.stdout,
        f"rc {p.returncode}; survivors written {sv is not None}; "
        f"{[l for l in p.stdout.splitlines() if 'REFUSED' in l or 'error row' in l][:3]}")
    # ---- the on arm, with the stamps the real worker applies to every row
    r2 = new_tree(C, f"{tag}_on", ov, "B")
    if t4b.run_gen(r2, "on").returncode != 0:
        return {**out, "G13.merge_refuses_error_row_on": (False, "gen B on failed"),
                "G14.merge_passes_zero_error_rows_on": (False, "gen B on failed")}
    pin = C.pins["B"]["digest"]
    res_on = {}
    for j in (t4b.jobs_of(r2) or []):
        chunk = json.loads((r2 / j["chunk_file"]).read_text())
        rows = [{"seed": s["seed"] if isinstance(s, dict) else s, "score": 0.85,
                 "features": {f"f{i}": 0.5 for i in range(50)},
                 "metadata": {
                     BINDING_KEY: {"pin_digest": pin, "chunk_sha256": j["chunk_sha256"]},
                     HISTORY_KEY: {"train_history_sha256": j["train_history_sha256"],
                                   "holdout_history_sha256": j["holdout_history_sha256"]}}}
                for s in chunk]
        res_on[Path(j["expected_output"]).name] = json.dumps(rows).encode()
    name0 = "chunk_0000.json"
    stamped = json.loads(res_on[name0])
    err_row_on = dict(err_row, metadata=stamped[0]["metadata"])
    stamped[0] = err_row_on
    res_err = dict(res_on)
    res_err[name0] = json.dumps(stamped).encode()
    p13, sv13, _ = t4b.run_aggregate(r2, res_err, "on", "error_row")
    out["G13.merge_refuses_error_row_on"] = (
        p13.returncode != 0 and sv13 is None and "STEP3 MERGE REFUSED: 1 error row(s)" in p13.stdout
        and "injected scoring failure" in p13.stdout,
        f"rc {p13.returncode}; survivors written {sv13 is not None}; "
        f"{[l for l in p13.stdout.splitlines() if 'REFUSED' in l][:2]}")
    p14, sv14, _ = t4b.run_aggregate(r2, res_on, "on", "zero_errors")
    out["G14.merge_passes_zero_error_rows_on"] = (
        p14.returncode == 0 and sv14 is not None,
        f"rc {p14.returncode}; survivors written {sv14 is not None}")
    return out


# ---------------------------------------------------------------- (e) s88x findings 1-3 [s89a]
# The worker main() in a child, with a stub survivor_scorer module whose batch call raises
# (stands in for a GPU fault or OOM in extract_ml_features_batch) and whose per-seed call
# raises for odd seeds (s88x tests/attack_s88x/b3_worker_error_rows.py), so the per-seed
# fallback writes error rows. The real survivor_scorer module is imported and only its
# SurvivorScorer class is replaced. CPU only.
FAILING_WORKER_RUNNER = r'''
import json, os, sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
spec = json.loads(Path(sys.argv[1]).read_text())
os.chdir(spec["tree"])
sys.path.insert(0, spec["tree"])
class StubScorer:
    def __init__(self, prng_type=None, mod=None, config_dict=None, **kw):
        pass
    def extract_ml_features_batch(self, *a, **kw):
        raise RuntimeError("HIP error: out of memory (s89a stub, batch path)")
    def extract_ml_features(self, seed, *a, **kw):
        if int(seed) % 2:
            raise RuntimeError(f"s89a stub per-seed failure for {seed}")
        return {"score": 0.5}
import survivor_scorer as mod                  # the real module (other names the worker imports)
mod.SurvivorScorer = StubScorer
import full_scoring_worker as fsw
fsw.setup_gpu_environment = lambda gpu_id: None
sys.argv = ["full_scoring_worker.py"] + spec["argv"]
rc = 0
try:
    fsw.main()
except SystemExit as e:
    rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
Path(spec["result"]).write_text(json.dumps({"rc": rc}))
sys.exit(rc)
'''


def run_failing_worker(run, argv, name):
    spec = {"tree": str(run), "argv": argv, "result": str(run / f"fw_{name}.json")}
    sp = run / f"fw_{name}.spec.json"
    sp.write_text(json.dumps(spec))
    p = subprocess.run([sys.executable, "-B", "-c", FAILING_WORKER_RUNNER, str(sp)],
                       capture_output=True, text=True, env=env0())
    (run / f"fw_{name}.log").write_text(p.stdout[-20000:] + "\n--- stderr\n" + p.stderr[-20000:])
    status = None
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and '"status"' in line:
            try:
                status = json.loads(line)
            except ValueError:
                pass
    return p, status


def sc_worker_error_rows(C, ov=None, tag="fw"):
    """G15.worker_error_rows_fail_off / G16.worker_error_rows_fail_on: the real worker main()
    whose per-seed fallback writes error rows (stub scorer, see FAILING_WORKER_RUNNER), with an
    earlier attempt's file planted at the output path -> exit 1, one JSON status line with
    status "error", error_count equal to the odd seeds of the chunk and the first error text,
    and NO file at the output path (s88x finding 1)."""
    out = {}
    for mode, gname in (("off", "G15.worker_error_rows_fail_off"),
                        ("on", "G16.worker_error_rows_fail_on")):
        r = new_tree(C, f"{tag}_{mode}", ov, "B")
        if t4b.run_gen(r, mode).returncode != 0:
            out[gname] = (False, f"gen B {mode} failed")
            continue
        t4b.stage(r)
        j0 = (t4b.jobs_of(r) or [])[0]
        argv = t4b.remap(j0["args"], r)
        o = t4b.out_of(argv)
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text("[]")                         # an earlier attempt's file at the name
        chunk = json.loads((r / j0["chunk_file"]).read_text())
        seeds = [int(s["seed"] if isinstance(s, dict) else s) for s in chunk]
        n_odd = sum(1 for s in seeds if s % 2)
        p, st = run_failing_worker(r, argv, mode)
        ok = (n_odd > 0 and p.returncode == 1 and st is not None
              and st.get("status") == "error" and st.get("error_count") == n_odd
              and "s89a stub per-seed failure" in str(st.get("first_error"))
              and "s89a stub per-seed failure" in str(st.get("error"))
              and not o.exists())
        out[gname] = (ok, f"rc {p.returncode}; status {(st or {}).get('status')}; "
                          f"error_count {(st or {}).get('error_count')} (odd seeds {n_odd}); "
                          f"first_error {str((st or {}).get('first_error'))[:80]!r}; "
                          f"output left {o.exists()}")
    return out


def on_results_b(C, r2):
    """Stamped on-arm result bytes for tree r2 (as sc_merge_error_row builds them)."""
    pin = C.pins["B"]["digest"]
    res_on = {}
    for j in (t4b.jobs_of(r2) or []):
        chunk = json.loads((r2 / j["chunk_file"]).read_text())
        rows = [{"seed": s["seed"] if isinstance(s, dict) else s, "score": 0.85,
                 "features": {f"f{i}": 0.5 for i in range(50)},
                 "metadata": {
                     BINDING_KEY: {"pin_digest": pin, "chunk_sha256": j["chunk_sha256"]},
                     HISTORY_KEY: {"train_history_sha256": j["train_history_sha256"],
                                   "holdout_history_sha256": j["holdout_history_sha256"]}}}
                for s in chunk]
        res_on[Path(j["expected_output"]).name] = json.dumps(rows).encode()
    return res_on


def sc_on_non_int_seed(C, ov=None, tag="ni"):
    """G17.on_aggregate_refuses_non_int_seed: a valid stamped on set with chunk 0's first seed
    written as a string, an integral float or a truncating float -> refused with the named
    not-integers message, nothing written, never coerced (s88x finding 2; check_aggregate
    itself coerces with int())."""
    r2 = new_tree(C, f"{tag}_on", ov, "B")
    if t4b.run_gen(r2, "on").returncode != 0:
        return {"G17.on_aggregate_refuses_non_int_seed": (False, "gen B on failed")}
    res_on = on_results_b(C, r2)
    det, ok = [], True
    rows0 = json.loads(res_on["chunk_0000.json"])
    seed0 = int(rows0[0]["seed"])
    for kind, val in (("str", str(seed0)), ("float_int", float(seed0)), ("float", seed0 + 0.9)):
        bad = dict(res_on)
        rb = json.loads(bad["chunk_0000.json"])
        rb[0]["seed"] = val
        bad["chunk_0000.json"] = json.dumps(rb).encode()
        pc, svc, _ = t4b.run_aggregate(r2, bad, "on", f"nonint_{kind}")
        ok_k = (pc.returncode != 0 and svc is None and "[s81b]" in pc.stdout
                and "not integers" in pc.stdout and "refusing to coerce" in pc.stdout)
        ok = ok and ok_k
        det.append(f"{kind} {val!r}: rc {pc.returncode}, written {svc is not None}, "
                   f"{[l for l in pc.stdout.splitlines() if 'refus' in l][-1:]}")
    return {"G17.on_aggregate_refuses_non_int_seed": (ok, "; ".join(det))}


def run_aggregate_over_stale(run, results, mode, tag):
    """As t4b.run_aggregate, but an earlier run's survivors_with_scores.json is planted first
    (t4b.run_aggregate removes it). Returns (proc, survivors bytes or None)."""
    rd = run / "full_scoring_results"
    if rd.exists():
        shutil.rmtree(rd)
    d = rd / "full_scoring_results_test"
    d.mkdir(parents=True)
    for n, b in results.items():
        (d / n).write_bytes(b)
    sv = run / "survivors_with_scores.json"
    if sv.is_symlink():
        sv.unlink()
    sv.write_text(json.dumps([{"seed": 1, "score": 0.1, "features": {}, "stale": tag}]))
    env = env0(TRAIN_HISTORY="train_history.json")
    env["LATEST_RUN"] = "full_scoring_results/full_scoring_results_test"
    env["STEP2_APPLY"] = mode
    p = subprocess.run([sys.executable, "-B", "-"], input=t4b.aggregate_script(run), cwd=run,
                       capture_output=True, text=True, env=env)
    return p, (sv.read_bytes() if sv.exists() else None)


def sc_refused_leaves_none(C, ov=None, tag="sl"):
    """G18.refused_merge_leaves_no_survivors_off / G19..._on: an earlier run's
    survivors_with_scores.json at the name, then a merge refused for one error row -> rc != 0
    and no survivors_with_scores.json remains (s88x finding 3).
    G20.good_merge_over_stale_writes_new_off: the good off set over the same planted file ->
    rc 0, the file holds this run's seeds (the planted row is gone), and stdout is identical to
    the same good merge with no planted file (nothing printed on a good run)."""
    out = {}
    r = new_tree(C, f"{tag}_off", ov, "B")
    if t4b.run_gen(r, "off").returncode != 0:
        return {k: (False, "gen B off failed") for k in ("G18", "G19", "G20")}
    res = good_results_b(C)
    err = dict(res)
    rows0 = json.loads(err["chunk_0000.json"])
    rows0[0] = {"seed": rows0[0]["seed"], "score": 0.0, "features": {}, "error": "injected s89a"}
    err["chunk_0000.json"] = json.dumps(rows0).encode()
    p, sv = run_aggregate_over_stale(r, err, "off", "off_err")
    out["G18.refused_merge_leaves_no_survivors_off"] = (
        p.returncode != 0 and sv is None and "STEP3 MERGE REFUSED" in p.stdout,
        f"rc {p.returncode}; survivors_with_scores.json remains {sv is not None}")
    pg, svg = run_aggregate_over_stale(r, res, "off", "off_good")
    pclean, svclean, _ = t4b.run_aggregate(r, res, "off", "off_good_clean")
    seeds = sorted(int(x["seed"]) for x in json.loads(svg)) if svg is not None else None
    out["G20.good_merge_over_stale_writes_new_off"] = (
        pg.returncode == 0 and seeds == npz_seeds_b(C) and b'"stale"' not in (svg or b"")
        and pg.stdout == pclean.stdout,
        f"rc {pg.returncode}; seeds == NPZ {seeds == npz_seeds_b(C)}; "
        f"stdout equal to the clean run {pg.stdout == pclean.stdout}")
    r2 = new_tree(C, f"{tag}_on", ov, "B")
    if t4b.run_gen(r2, "on").returncode != 0:
        out["G19.refused_merge_leaves_no_survivors_on"] = (False, "gen B on failed")
        return out
    res_on = on_results_b(C, r2)
    st = json.loads(res_on["chunk_0000.json"])
    st[0] = {"seed": st[0]["seed"], "score": 0.0, "features": {}, "error": "injected s89a",
             "metadata": st[0]["metadata"]}
    res_on["chunk_0000.json"] = json.dumps(st).encode()
    p2, sv2 = run_aggregate_over_stale(r2, res_on, "on", "on_err")
    out["G19.refused_merge_leaves_no_survivors_on"] = (
        p2.returncode != 0 and sv2 is None and "STEP3 MERGE REFUSED" in p2.stdout,
        f"rc {p2.returncode}; survivors_with_scores.json remains {sv2 is not None}")
    return out


# ---------------------------------------------------------------- on arm unchanged
def sc_on_unchanged(C, ov=None, tag="on"):
    """G10.1..3: the on arm's job contract, its worker refusal text and its shell WARNING text
    are exactly the item 4b forms (s81b must not touch them)."""
    out = {}
    r = new_tree(C, f"{tag}_jobs", ov, "B")
    p = t4b.run_gen(r, "on")
    jobs = t4b.jobs_of(r) or []
    ok = p.returncode == 0 and bool(jobs)
    for j in jobs:
        a = j["args"]
        ok = ok and a.count(JOB_ARG) == 1 and a.count(CHUNK_ARG) == 1 and a.count(PIN_ARG) == 1
        ok = ok and a[a.index(CHUNK_ARG) + 1] == sha_f(r / j["chunk_file"]) \
            and j.get("chunk_sha256") == sha_f(r / j["chunk_file"]) \
            and a[a.index(PIN_ARG) + 1] == C.pins["B"]["digest"] \
            and j.get("step2_pin_digest") == C.pins["B"]["digest"]
    out["G10.on_jobs_unchanged"] = (
        ok, f"{len(jobs)} on jobs: --scorer-config-json + --chunk-sha256 + --step2-pin-digest as in item 4b")
    r2 = new_tree(C, f"{tag}_worker", ov, "A")
    if t4b.run_gen(r2, "on").returncode != 0:
        return {**out, "G10.on_worker_text_unchanged": (False, "gen A on failed")}
    t4b.stage(r2)
    shutil.copyfile(C.fx / "B.npz", r2 / "bidirectional_survivors_binary.npz")
    (r2 / "optimal_scorer_config.pin.json").write_text(json.dumps(C.pins["B"], indent=2, sort_keys=True))
    if t4b.run_gen(r2, "on").returncode != 0:
        return {**out, "G10.on_worker_text_unchanged": (False, "gen B on failed")}
    j0 = (t4b.jobs_of(r2) or [])[0]
    a0 = t4b.remap(j0["args"], r2)
    o = t4b.out_of(a0)
    if o.exists():
        o.unlink()
    st = t4b.run_worker(r2, a0, "on_stale")       # A's bytes still at the remote path
    txt = st.get("text", "")
    out["G10.on_worker_text_unchanged"] = (
        st.get("rc") not in (0, None) and not o.exists() and "Step 2 chunk refused" in txt
        and "off-mode" not in txt,
        f"rc {st.get('rc')}; on-arm text unchanged: {'Step 2 chunk refused' in txt}")
    extra = {"scripts_coordinator.py": t4b.COORD_STUB}
    r3 = new_tree(C, f"{tag}_shell", ov, "B", remote_node=True, extra=extra)
    p3, _ = t4b.run_shell(r3, "on", 1, chunks_only=True)
    out["G10.on_shell_warning_unchanged"] = (
        any("[item 4b] chunk transfer to stubnode failed (--step2-apply on); no jobs go to stubnode" in l
            for l in p3.stdout.splitlines()),
        f"on-arm WARNING text unchanged; rc {p3.returncode}")
    return out


# ---------------------------------------------------------------- full off run with retry
def sc_off_run(C, ov=None, tag="run"):
    """G11.off_stale_node_run_completes: downnode's chunk copy fails (WARNING, no jobs, no pull);
    stubnode's copy 'succeeds' but leaves generation A's bytes -> its jobs are refused with the
    named error and retried on localhost; the run completes rc 0 and the survivors equal the NPZ."""
    r, env = t4b.down_tree(C, f"{tag}", ov, nocopy="stubnode", stale_from=stale_chunks_a(C))
    p, log, calls = t4b.run_down_shell(r, env, "off")
    if log is None:
        return {"G11.off_stale_node_run_completes": (False, f"no coordinator log (rc {p.returncode})")}
    hosts = [n["hostname"] for n in log["config"]["nodes"]]
    excl = (log["config"].get("step2_dispatch") or {}).get("excluded_nodes")
    used = log["argv"][log["argv"].index("--config") + 1]
    runs_down = [x for x in log["runs"] if x["node"] == "downnode"]
    st = [x for x in log["runs"] if x["node"] == "stubnode"]
    rt = [x for x in log["runs"] if x.get("retry")]
    pulls_down = [c for c in calls if c.startswith("scp ") and any(t.startswith("michael@downnode:")
                                                                   for t in c.split()[1:-1])]
    sv = r / "survivors_with_scores.json"
    seeds = sorted(int(x["seed"]) for x in json.loads(sv.read_text())) if sv.is_file() else None
    warn = [l for l in p.stdout.splitlines() if "no jobs go to downnode" in l]
    # the run stub's "chunk_refused" flag keys on the on-arm text; read the worker logs for the
    # off-arm named error (coord_<node>_<job_id>.log, written by the run stub)
    st_text = "\n".join((r / f"coord_{x['node']}_{x['job_id']}.log").read_text()
                        for x in st if (r / f"coord_{x['node']}_{x['job_id']}.log").is_file())
    st_named = bool(st) and all(x["rc"] == 1 and not x["output"] for x in st) \
        and OFF_ERR in st_text.lower() and "stale" in st_text.lower()
    ok = (p.returncode == 0 and used == DISPATCH_CFG and "downnode" not in hosts
          and excl == ["downnode"] and len(warn) == 1 and not runs_down and not pulls_down
          and st_named
          and {x["job_id"] for x in rt} == {x["job_id"] for x in st}
          and all(x["rc"] == 0 and x["output"] for x in rt)
          and sv.is_file() and seeds == npz_seeds_b(C))
    return {"G11.off_stale_node_run_completes": (
        ok, f"rc {p.returncode}; --config {used}; nodes {hosts}; excluded {excl}; "
            f"warnings {len(warn)}; downnode runs {len(runs_down)} pulls {len(pulls_down)}; "
            f"stubnode runs {[(x['job_id'], x['rc']) for x in st]} named-refusal {st_named}; "
            f"retries {[(x['job_id'], x['rc']) for x in rt]}; survivors seeds == NPZ {seeds == npz_seeds_b(C)}")}


# ================================================================ main
def mutate(C, rel, old, new):
    src = (REPO / rel).read_text()
    if src.count(old) != 1:
        return None
    return {rel: src.replace(old, new)}


def main():
    global C_GLOBAL
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "logs" / "test_s81b_stale_chunk_off" / "run"))
    ap.add_argument("--only-gates", action="store_true")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if not str(out).startswith(str(REPO / "logs") + "/"):
        raise SystemExit(f"--out must be under {REPO / 'logs'}")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t0 = time.time()
    status0 = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                             capture_output=True, text=True).stdout

    C = Ctx()
    C_GLOBAL = C
    t4b.C_GLOBAL = C                              # t4b.stub_bin/run_shell use it
    C.T = out / "t"
    C.T.mkdir()
    C.fx = out / "fx"
    t4b.make_fixtures(C.fx)
    C.params = json.loads(t4b.FX_CONFIG.read_text())
    space = t4b.recording_space()
    C.pins = {g: t4b.make_pin(C.params, sha_f(C.fx / f"{g}.npz"), space, f"s81b_{g}") for g in ("A", "B")}

    # ---------------- gates (real code)
    for k, v in sc_transfer_off(C).items():
        gate(k, *v)
    for k, v in sc_worker_off(C).items():
        gate(k, *v)
    for k, v in sc_worker_swap(C).items():
        gate(k, *v)
    for k, v in sc_aggregate_off(C).items():
        gate(k, *v)
    for k, v in sc_merge_error_row(C).items():
        gate(k, *v)
    for k, v in sc_worker_error_rows(C).items():          # [s89a] s88x findings 1-3
        gate(k, *v)
    for k, v in sc_on_non_int_seed(C).items():
        gate(k, *v)
    for k, v in sc_refused_leaves_none(C).items():
        gate(k, *v)
    for k, v in sc_on_unchanged(C).items():
        gate(k, *v)
    for k, v in sc_off_run(C).items():
        gate(k, *v)

    # ---------------- mutants
    W, G, S, U = ("full_scoring_worker.py", "generate_step3_scoring_jobs.py",
                  "run_step3_full_scoring.sh", "utils/step2_config.py")
    MUT = [
        ("CM_shell_off_scp_swallowed", S,
         "        if ! _S81B_ERR=$(scp -q scoring_chunks/*.json ${REMOTE_USER}@${NODE}:${REMOTE_BASE}/scoring_chunks/ 2>&1); then\n",
         "        if false; then\n",
         "G1.off_copy_fail_drops_node", lambda ov, t: sc_transfer_off(C, ov, t)["G1.off_copy_fail_drops_node"]),
        ("CM_shell_off_dispatch_ignored", S,
         'elif [[ -f "$STEP2_DISPATCH_CONFIG" ]]; then\n',
         "elif false; then\n",
         "G1.off_copy_fail_drops_node", lambda ov, t: sc_transfer_off(C, ov, t)["G1.off_copy_fail_drops_node"]),
        ("CM_shell_off_pull_includes_down", S,
         '        [[ " $_RAMDISK_DOWN_NODES " == *" $N "* || " $STEP2_DOWN_NODES " == *" $N "* ]] || echo "$N"\n',
         '        [[ " $_RAMDISK_DOWN_NODES " == *" $N "* ]] || echo "$N"\n',
         "G11.off_stale_node_run_completes", lambda ov, t: sc_off_run(C, ov, t)["G11.off_stale_node_run_completes"]),
        ("CM_worker_off_no_verify", W,
         "            verify_chunk_bytes(step2_chunk_bytes, binding, args.seeds_file)\n",
         "            pass\n",
         "G4.off_worker_refuses_stale_chunk", lambda ov, t: sc_worker_off(C, ov, t)["G4.off_worker_refuses_stale_chunk"]),
        ("CM_gen_off_no_bind", G,
         "            bind_off_chunks(jobs)\n",
         "            pass\n",
         "G4.off_worker_refuses_stale_chunk", lambda ov, t: sc_worker_off(C, ov, t)["G4.off_worker_refuses_stale_chunk"]),
        ("CM_agg_off_no_check", S,
         "if _step2_summary is None:\n",
         "if False:\n",
         "G7.off_aggregate_refuses_short", lambda ov, t: sc_aggregate_off(C, ov, t)["G7.off_aggregate_refuses_short"]),
        ("CM_agg_off_no_seed_compare", S,
         "        if _s81b_got != _s81b_want:\n",
         "        if False:\n",
         "G8.off_aggregate_refuses_foreign", lambda ov, t: sc_aggregate_off(C, ov, t)["G8.off_aggregate_refuses_foreign"]),
        ("CM_worker_off_pin_ok", U,
         "    if pin_digest is not None:\n",
         "    if False:\n",
         "G6.off_worker_half_bound_refused", lambda ov, t: sc_worker_off(C, ov, t)["G6.off_worker_half_bound_refused"]),
        ("CM_merge_error_row_ok", S,
         "if _error_rows:\n",
         "if False:\n",
         "G12.merge_refuses_error_row_off", lambda ov, t: sc_merge_error_row(C, ov, t)["G12.merge_refuses_error_row_off"]),
        # [s85a] s84x attack finding 6 (M1-M3) and finding 11
        ("CM_agg_off_set_compare", S,
         "        if _s81b_got != _s81b_want:\n",
         "        if set(_s81b_got) != set(_s81b_want):\n",
         "G7b.off_aggregate_refuses_duplicated", lambda ov, t: sc_aggregate_off(C, ov, t)["G7b.off_aggregate_refuses_duplicated"]),
        ("CM_shell_off_stale_cfg_kept", S,
         "rm -f step3_dispatch_nodes.json\n",
         ":\n",
         "G3b.off_stale_dispatch_config_ignored", lambda ov, t: sc_transfer_off(C, ov, t)["G3b.off_stale_dispatch_config_ignored"]),
        ("CM_worker_off_reparse_by_name", W,
         "            verify_chunk_bytes(step2_chunk_bytes, binding, args.seeds_file)\n",
         "            verify_chunk_bytes(step2_chunk_bytes, binding, args.seeds_file)\n            step2_chunk_bytes = None\n",
         "G4b.off_worker_scores_checked_bytes", lambda ov, t: sc_worker_swap(C, ov, t)["G4b.off_worker_scores_checked_bytes"]),
        ("CM_agg_off_seed_coerced", S,
         "if _s81b_bad:\n",                         # [s89a] now at top level, both arms
         "if False:\n",
         "G7c.off_aggregate_refuses_non_int_seed", lambda ov, t: sc_aggregate_off(C, ov, t)["G7c.off_aggregate_refuses_non_int_seed"]),
        # [s89a] s88x findings 1-3
        ("CM_worker_error_rows_success", W,
         "    if error_rows:\n",
         "    if False:\n",
         "G15.worker_error_rows_fail_off", lambda ov, t: sc_worker_error_rows(C, ov, t)["G15.worker_error_rows_fail_off"]),
        ("CM_worker_error_rows_success_on", W,
         "    if error_rows:\n",
         "    if False:\n",
         "G16.worker_error_rows_fail_on", lambda ov, t: sc_worker_error_rows(C, ov, t)["G16.worker_error_rows_fail_on"]),
        ("CM_worker_error_rows_file_kept", W,
         "            Path(args.output_file).unlink()\n",
         "            pass\n",
         "G15.worker_error_rows_fail_off", lambda ov, t: sc_worker_error_rows(C, ov, t)["G15.worker_error_rows_fail_off"]),
        ("CM_agg_seed_check_off_only", S,
         "if _s81b_bad:\n",
         "if _s81b_bad and _step2_summary is None:\n",
         "G17.on_aggregate_refuses_non_int_seed", lambda ov, t: sc_on_non_int_seed(C, ov, t)["G17.on_aggregate_refuses_non_int_seed"]),
        ("CM_agg_stale_kept_off", S,
         '    Path("survivors_with_scores.json").unlink()\n',
         "    pass\n",
         "G18.refused_merge_leaves_no_survivors_off", lambda ov, t: sc_refused_leaves_none(C, ov, t)["G18.refused_merge_leaves_no_survivors_off"]),
        ("CM_agg_stale_kept_on", S,
         '    Path("survivors_with_scores.json").unlink()\n',
         "    pass\n",
         "G19.refused_merge_leaves_no_survivors_on", lambda ov, t: sc_refused_leaves_none(C, ov, t)["G19.refused_merge_leaves_no_survivors_on"]),
    ]
    if not a.only_gates:
        for i, (mid, rel, old, new, target, fn) in enumerate(MUT):
            ov = mutate(C, rel, old, new)
            if ov is None:
                MUTANTS.append({"mutant": mid, "target": target, "status": "PENDING (old text not found once)"})
                gate(f"M.{mid}", False, f"PENDING: old text not found exactly once in {rel}")
                continue
            try:
                ok, det = fn(ov, f"m{i:02d}_{mid}")
            except Exception as e:                # noqa: BLE001
                ok, det = False, f"scenario raised {type(e).__name__}: {e}"
            killed = not ok
            MUTANTS.append({"mutant": mid, "file": rel, "target": target, "killed": killed,
                            "detail": det[:300]})
            gate(f"M.{mid} -> {target}", killed, f"{'KILLED' if killed else 'SURVIVED'}: {det}")

    status1 = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                             capture_output=True, text=True).stdout
    gate("Z.worktree_unchanged", status0 == status1, "git status --porcelain equal before/after")

    n_ok = sum(r["ok"] for r in RESULTS)
    gates = [r for r in RESULTS if not r["gate"].startswith("M.")]
    kills = [m for m in MUTANTS if m.get("killed")]
    summary = {"gates_pass": sum(r["ok"] for r in gates), "gates": len(gates),
               "mutants_killed": len(kills), "mutants": len(MUTANTS),
               "seconds": round(time.time() - t0)}
    (out / "results.json").write_text(json.dumps({"summary": summary, "results": RESULTS,
                                                  "mutants": MUTANTS}, indent=1))
    print(f"SUMMARY gates {summary['gates_pass']}/{summary['gates']} "
          f"mutants {summary['mutants_killed']}/{summary['mutants']} in {summary['seconds']} s",
          flush=True)
    if not a.keep:
        shutil.rmtree(C.T, ignore_errors=True)
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
