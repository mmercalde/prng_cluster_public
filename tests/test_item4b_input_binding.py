#!/usr/bin/env python3
"""
tests/test_item4b_input_binding.py -- item 4b (2026-11-29): close the Step 2 "on" worker-input
gap. Beta X-ITEM4-STEP2 R1 Q2 and Q4 (docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md).

Run from the worktree root, torch venv, CPU only, with a private /dev/shm if you can:
    CUDA_VISIBLE_DEVICES="" python3 -B -u tests/test_item4b_input_binding.py [--keep]
Options: --out DIR (default logs/test_item4b_input_binding/run, removed and recreated; must
be under <worktree>/logs/), --baseline-rev REV (default 435a46b), --only-gates (no mutants).

WHAT IS UNDER TEST (step2_apply on only; off changes only in the s81b ways):
  B1 chunk binding  every on job carries --chunk-sha256 (the sha256 of the chunk bytes it was
                    generated with) and --step2-pin-digest; the worker scores only bytes that
                    hash to it, else it refuses and writes no rows; under on a node whose
                    chunk transfer fails gets no jobs and no pull, and its jobs go to the
                    nodes that took the chunks (fix 1, 2026-11-29: attack B-1, one down node
                    no longer stops the run); the Step 3 aggregate (on) refuses a missing,
                    stale or foreign result before writing.
  B2 pin binding    rows carry metadata.step2_binding = {pin_digest, chunk_sha256}; the
                    aggregate writes survivors_with_scores.step2_binding.json; Step 5 (on)
                    refuses rows whose pin digest is not the supplied pin's, even when the
                    config bytes are equal (recorded N1), and records rows_pin_digest.

BETA'S ACCEPTANCE FIXTURE (G1.*). Generation A (NPZ A, pin A) is generated, staged, scored and
aggregated. Generation B (NPZ B, pin B) is then generated in the same tree, and its staging
"fails": A's chunk bytes stay at the remote chunk path. Chunk 0 of A and of B hold the SAME
seeds with other metadata, so only the byte binding can tell them apart; pins A and B bind the
SAME config bytes (equal config_sha256), so only the pin digest can tell them apart. The
suite requires refusal at the worker, at the aggregate and at Step 5 before any fit, then a
pass end to end once B's bytes are staged.

REAL CODE, SYNTHETIC DATA. The generator, the worker main() (in a child of this file that
blanks CUDA and makes setup_gpu_environment a no-op), the aggregate heredoc cut out of
run_step3_full_scoring.sh, the shell itself (ramdisk_preload.sh replaced by a stub in every
run tree, ssh/scp/scripts_coordinator.py stubbed in the transfer gates), and Step 5
(lightgbm CPU, 1 trial, 2 folds). Synthetic seeds and histories; lottery file list(range(300)).
The off baseline is the same files at --baseline-rev (git show), not HEAD.

[s81b, 2026-12-03] The G0 off-vs-baseline gates now set aside the s81b off-arm change (checked:
every off job carries --chunk-sha256 = its chunk bytes and nothing else; the two s81b stdout
lines; the shell off-arm drop of a node whose copy fails). Everything else about off must still
equal the baseline. The new suite for the s81b behaviours themselves is
tests/test_s81b_stale_chunk_off.py.

MUTANTS: CM_* = one text change in a scratch copy of one source file; the old text must be
found exactly once, else the row is PENDING and counts as FAIL. Each must turn its gate red.
Writes only under --out (logs/, git-ignored). No .py under data/. Never writes /dev/shm.
"""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TFM_RIG_PROFILE"] = "config"   # [s42a] opt-out: config addresses (75dc413), so the base-identity gates compare like with like
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parent.parent
FX_CONFIG = REPO / "tests" / "fixtures" / "item4_step2_config_nondefault.json.txt"
BASELINE_REV = "435a46b"
# [s81b] the fix-1 off-vs-4135951 comparison is gone: off now changes deliberately (s81b),
# and G0.down_node_off_drops_node asserts the new behaviour instead
DISPATCH_CFG = "step3_dispatch_nodes.json"

# interface (utils/step2_config.py, item 4 + 4b)
APPLY = "--step2-apply"
JOB_ARG = "--scorer-config-json"
CHUNK_ARG = "--chunk-sha256"
PIN_ARG = "--step2-pin-digest"
ROW_KEY = "step2"
BINDING_KEY = "step2_binding"
SIDECAR = "survivors_with_scores.step2_binding.json"
PIN_SCHEMA = "step2_pin/1"
SHM = "/dev/shm/prng/step3"          # hard-coded in the generator; remapped, never used
# [item 4c fix 3] an on job names its histories in the on-only dir SHM/step2_on_history/<key>/
# (utils/step2_config.bind_history). This suite maps job paths onto a flat run tree that holds
# the CLI files under their basenames, so that dir is folded back onto SHM before the map
# (the item 4c suite maps it onto its real ramdisk stand-in instead).
ON_FLAT_RE = SHM + r"/step2_on_history/[0-9a-f]{64}_[0-9a-f]{64}/"
N_SEEDS, CHUNK, N_TRAIN, N_HOLD = 40, 20, 800, 120
CHANGED = ["generate_step3_scoring_jobs.py", "full_scoring_worker.py", "run_step3_full_scoring.sh"]
SKIP_TOP = {".git", "docs", "data", "logs", "tests", "backups", "diagnostics_outputs",
            "scoring_chunks", "full_scoring_results", "scoring_jobs.json", "__pycache__",
            "optimal_scorer_config.json", "optimal_scorer_config.pin.json",
            "distributed_config.json", "train_history.json", "holdout_history.json",
            "bidirectional_survivors_binary.npz", "bidirectional_survivors.json",
            "optuna_studies", "optuna_studies.db", "survivors_with_scores.json",
            "ramdisk_preload.sh", "scripts_coordinator.py"}
PRELOAD_STUB = ("# test stub (item 4b): the real ramdisk_preload.sh writes /dev/shm/prng\n"
                "# [item 4c] RAMDISK_DIR is the run tree's private stand-in (Phase 2 on copies the\n"
                "# CLI histories there); the real one is /dev/shm/prng/step3\n"
                "RAMDISK_DIR=\"$PWD/_ramdisk_stub/step3\"\n"
                "preload_ramdisk() { echo \"[TEST STUB] preload skipped: $*\"; return 0; }\n"
                # [s57f B-1] the shells push, dispatch and pull only to the nodes the preload
                # verified; this stub skips the preload, so every node of the run tree's config counts
                # as verified (item 4b's own node drops, chunk transfer, stay the subject)
                "export _RAMDISK_DOWN_NODES=\"\" _RAMDISK_VERIFIED_NODES=\" $(python3 -c 'import json; "
                "print(\" \".join(n[\"hostname\"] for n in json.load(open(\"distributed_config.json\"))[\"nodes\"]))')\"\n"
                "ramdisk_verified_only() { echo \"$*\"; }\n")

RESULTS, MUTANTS = [], []


def gate(name, ok, detail=""):
    RESULTS.append({"gate": name, "ok": bool(ok), "detail": str(detail)[:600]})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {str(detail)[:300]}", flush=True)
    return ok


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def sha_f(p):
    return sha_b(Path(p).read_bytes())


def canonical(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def config_bytes(params):
    return json.dumps(params, indent=2).encode()


def env0(**kw):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    e.update(kw)
    return e


# ================================================================ child: run the worker
def runner_main(spec_path):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    spec = json.loads(Path(spec_path).read_text())
    os.chdir(spec["tree"])
    sys.path.insert(0, spec["tree"])
    out = {"rc": None, "error": None}
    import torch
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        raise SystemExit("runner is CPU-only but torch sees CUDA")
    import full_scoring_worker as fsw
    out["loaded"] = os.path.abspath(fsw.__file__)
    fsw.setup_gpu_environment = lambda gpu_id: None
    sys.argv = ["full_scoring_worker.py"] + spec["argv"]
    try:
        fsw.main()
        out["rc"] = 0
    except SystemExit as e:
        out["rc"] = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except Exception as e:                                    # noqa: BLE001
        out["rc"] = 99
        out["error"] = f"{type(e).__name__}: {e}"
    Path(spec["result"]).write_text(json.dumps(out))


# ================================================================ trees and fixtures
def build_tree(src: Path, dst: Path, overrides=None):
    """dst = symlinks to src's top-level entries (minus SKIP_TOP) + overridden files; the
    ramdisk preload is always the stub."""
    dst.mkdir(parents=True)
    for e in sorted(src.iterdir()):
        if e.name in SKIP_TOP:
            continue
        os.symlink(e, dst / e.name)
    ov = {"ramdisk_preload.sh": PRELOAD_STUB}
    ov.update(overrides or {})
    for rel, text in ov.items():
        parts = Path(rel).parts
        cur = dst
        for part in parts[:-1]:
            nxt = cur / part
            if nxt.is_symlink():
                real = Path(os.readlink(nxt))
                nxt.unlink()
                nxt.mkdir()
                for e in sorted(real.iterdir()):
                    if e.name != "__pycache__":
                        os.symlink(e, nxt / e.name)
            cur = nxt
        f = cur / parts[-1]
        if f.is_symlink() or f.exists():
            f.unlink()
        f.write_text(text)
    return dst


def tree_python(run: Path, script: str):
    code = ("import runpy,sys; s=sys.argv[1]; sys.argv=sys.argv[1:]; "
            f"sys.path.insert(0,{str(run)!r}); runpy.run_path(s, run_name='__main__')")
    return [sys.executable, "-B", "-c", code, str(run / script)]


def recording_space():
    code = (
        "import json,sys\n"
        f"sys.path.insert(0,{str(REPO)!r})\n"
        "from generate_scorer_jobs import define_search_space\n"
        "class T:\n"
        "  def __init__(s): s.space={}\n"
        "  def suggest_int(s,n,lo,hi,step=1,log=False):\n"
        "    s.space[n]={'type':'int','low':int(lo),'high':int(hi),'step':int(step),'log':bool(log)}; return int(lo)\n"
        "  def suggest_float(s,n,lo,hi,step=None,log=False):\n"
        "    s.space[n]={'type':'float','low':float(lo),'high':float(hi),'step':step,'log':bool(log)}; return float(lo)\n"
        "  def suggest_categorical(s,n,ch):\n"
        "    s.space[n]={'type':'categorical','choices':list(ch)}; return ch[0]\n"
        "t=T(); define_search_space(t); print(json.dumps(t.space))\n")
    p = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env0())
    if p.returncode != 0:
        raise SystemExit(f"cannot read the Step 2 search space: {p.stderr[-400:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def make_pin(params, npz_sha, space, study):
    """Built here from the documented format, not with the code's writer."""
    body = {"schema_version": PIN_SCHEMA, "config_file": "optimal_scorer_config.json",
            "config_sha256": sha_b(config_bytes(params)), "study_name": study,
            "best_trial_number": 3, "survivors_npz_sha256": npz_sha, "params": dict(params),
            "search_space": space,
            "producer": {"study_name": study, "best_trial_number": 3, "made_by": "test"},
            "inputs": {"survivors_npz": {"sha256": npz_sha}}}
    body["digest"] = sha_b(canonical(body))
    return body


def java_seq(seed, n):
    sys.path.insert(0, str(REPO))
    from prng_registry import get_cpu_reference
    f = get_cpu_reference("java_lcg")
    return [int(v) % 1000 for v in f(seed=int(seed), n=n, skip=0)]


def make_fixtures(fx: Path):
    """NPZ A and NPZ B: the same 40 seeds except the last (chunk 1); every metadata column
    differs. So chunk 0 of A and B has the same seeds and other bytes."""
    import numpy as np
    fx.mkdir(parents=True)
    r = random.Random(29)
    planted = [r.randrange(1, 2 ** 31) for _ in range(4)]
    seeds = planted + [r.randrange(1, 2 ** 31) for _ in range(N_SEEDS - 4)]
    seqs = [java_seq(s, N_TRAIN + N_HOLD) for s in planted]
    hist = [seqs[i % 4][i] if r.random() < 0.6 else r.randrange(1000) for i in range(N_TRAIN + N_HOLD)]
    (fx / "train_history.json").write_text(json.dumps(hist[:N_TRAIN]))
    (fx / "holdout_history.json").write_text(json.dumps(hist[N_TRAIN:]))

    def cols_for(rng, sd):
        c = {"seeds": np.array(sd, dtype=np.uint32)}
        for k, lo, hi in (("forward_matches", 0.3, 0.7), ("reverse_matches", 0.3, 0.7),
                          ("forward_count", 50, 150), ("reverse_count", 50, 150),
                          ("bidirectional_count", 5, 20), ("intersection_count", 5, 20),
                          ("intersection_ratio", 0, 1), ("intersection_weight", 0, 1),
                          ("bidirectional_selectivity", 0, 1), ("forward_only_count", 40, 90),
                          ("reverse_only_count", 40, 90), ("survivor_overlap_ratio", 0, 1),
                          ("score", 0.3, 0.5), ("window_size", 12, 12), ("offset", 25, 25),
                          ("trial_number", 1, 1)):
            c[k] = np.array([lo + (hi - lo) * rng.random() for _ in sd], dtype=np.float64)
        c["skip_min"] = np.zeros(len(sd), dtype=np.int64)
        c["skip_max"] = np.full(len(sd), 16, dtype=np.int64)
        c["skip_range"] = np.full(len(sd), 16, dtype=np.int64)
        return c
    seeds_b = list(seeds)
    seeds_b[-1] = seeds_b[-1] ^ 1
    np.savez(fx / "A.npz", **cols_for(random.Random(101), seeds))
    np.savez(fx / "B.npz", **cols_for(random.Random(202), seeds_b))


class Ctx:
    pass


def place(run: Path, C, gen: str, remote_node=False):
    """Inputs of generation `gen` ('A' or 'B') into a run tree (config bytes equal for both)."""
    for n in ("train_history.json", "holdout_history.json"):
        shutil.copyfile(C.fx / n, run / n)
    shutil.copyfile(C.fx / f"{gen}.npz", run / "bidirectional_survivors_binary.npz")
    (run / "optimal_scorer_config.json").write_bytes(config_bytes(C.params))
    (run / "optimal_scorer_config.pin.json").write_text(json.dumps(C.pins[gen], indent=2, sort_keys=True))
    nodes = [{"hostname": "localhost", "username": "michael", "gpu_count": 1, "gpu_type": "cpu",
              "script_path": str(run), "python_env": sys.executable}]
    if remote_node:
        nodes.append({"hostname": "stubnode", "username": "michael", "gpu_count": 1,
                      "gpu_type": "cpu", "script_path": "/nowhere", "python_env": sys.executable})
    (run / "distributed_config.json").write_text(json.dumps({"nodes": nodes}))


def remote_of(run: Path):
    return run / "remote"


def run_gen(run: Path, mode: str):
    argv = tree_python(run, "generate_step3_scoring_jobs.py") + [
        "--survivors", "bidirectional_survivors_binary.npz", "--train-history", "train_history.json",
        "--holdout-history", "holdout_history.json", "--chunk-size", str(CHUNK),
        "--remote-base-path", str(remote_of(run)), "--output-file", "scoring_jobs.json",
        "--config", "optimal_scorer_config.json"]
    if mode == "on":
        argv += [APPLY, "on"]
    p = subprocess.run(argv, cwd=run, capture_output=True, text=True, env=env0())
    (run / f"gen_{mode}.log").write_text(f"argv {argv}\nrc {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p


def jobs_of(run: Path):
    f = run / "scoring_jobs.json"
    return json.loads(f.read_text()) if f.is_file() else None


def stage(run: Path):
    """The chunk 'transfer' to the remote path (a successful scp)."""
    d = remote_of(run) / "scoring_chunks"
    d.mkdir(parents=True, exist_ok=True)
    for f in sorted((run / "scoring_chunks").glob("*.json")):
        shutil.copyfile(f, d / f.name)


def remap(args, run: Path):
    return [re.sub(ON_FLAT_RE, SHM + "/", a).replace(SHM + "/", str(run) + "/") for a in args]


def run_worker(run: Path, argv, name):
    spec = {"tree": str(run), "argv": argv, "result": str(run / f"w_{name}.json")}
    sp = run / f"w_{name}.spec.json"
    sp.write_text(json.dumps(spec))
    p = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--_runner", str(sp)],
                       capture_output=True, text=True, env=env0())
    (run / f"w_{name}.log").write_text(p.stdout[-20000:] + "\n--- stderr\n" + p.stderr[-20000:])
    res = json.loads(Path(spec["result"]).read_text()) if Path(spec["result"]).is_file() else \
        {"rc": p.returncode, "error": "runner wrote no result"}
    res["text"] = (p.stdout[-6000:] + p.stderr[-6000:])
    return res


def out_of(argv):
    return Path(argv[argv.index("--output-file") + 1])


def run_jobs(run: Path, tag, which=None):
    """Run the worker on each job. Returns [(job, res, outfile)]."""
    got = []
    for j in (jobs_of(run) or [])[: which or None]:
        argv = remap(j["args"], run)
        o = out_of(argv)
        if o.exists():
            o.unlink()
        got.append((j, run_worker(run, argv, f"{tag}_{j['job_id']}"), o))
    return got


def aggregate_script(run: Path):
    s = (run / "run_step3_full_scoring.sh").read_text()
    a = s.split("<< 'AGGREGATE_EOF'\n", 1)[1].split("\nAGGREGATE_EOF\n", 1)[0]
    return a + "\n"


def heredoc(text: str, name: str):
    """[item 4c fix 2] the body of the shell heredoc << 'NAME' ... NAME."""
    return text.split(f"<< '{name}'", 1)[1].split("\n", 1)[1].split(f"\n{name}\n", 1)[0] + "\n"


def run_aggregate(run: Path, results: dict, mode: str, tag: str):
    """Run the shell's aggregate heredoc in `run` (cwd), over a fresh results dir holding
    `results` {filename: bytes}. Returns (proc, survivors bytes or None, sidecar or None)."""
    rd = run / "full_scoring_results"
    if rd.exists():
        shutil.rmtree(rd)
    d = rd / "full_scoring_results_test"
    d.mkdir(parents=True)
    for n, b in results.items():
        (d / n).write_bytes(b)
    for n in ("survivors_with_scores.json", SIDECAR, SIDECAR + ".pending"):
        if (run / n).exists():
            (run / n).unlink()
    env = env0(TRAIN_HISTORY="train_history.json")
    # [s50c C5] the shell hands Phase 4's pick to the heredoc (LATEST_RUN); a baseline heredoc ignores it
    env["LATEST_RUN"] = "full_scoring_results/full_scoring_results_test"
    if mode == "on":
        env["STEP2_APPLY"] = "on"
    elif mode == "off":
        env["STEP2_APPLY"] = "off"
    else:
        env.pop("STEP2_APPLY", None)          # baseline heredoc: the variable did not exist
    p = subprocess.run([sys.executable, "-B", "-"], input=aggregate_script(run), cwd=run,
                       capture_output=True, text=True, env=env)
    # [item 4c fix 2, F2] as the shell: on, the record is published only after Phase 6 passes
    # (VALIDATE_EOF, then PUBLISH_EOF). A shell without PUBLISH_EOF (before fix 2) wrote the
    # record in Phase 5; nothing more runs for it.
    full = (run / "run_step3_full_scoring.sh").read_text()
    pend = run / (SIDECAR + ".pending")
    if mode == "on" and p.returncode == 0 and "<< 'PUBLISH_EOF'" in full:
        out, err, rc = p.stdout, p.stderr, 0
        for name in ("VALIDATE_EOF", "PUBLISH_EOF"):
            q = subprocess.run([sys.executable, "-B", "-"], input=heredoc(full, name), cwd=run,
                               capture_output=True, text=True, env=env)
            out, err, rc = out + q.stdout, err + q.stderr, q.returncode
            if rc != 0:
                break
        if rc != 0 and pend.exists():
            pend.unlink()
        p = subprocess.CompletedProcess(p.args, rc, out, err)
    (run / f"agg_{tag}.log").write_text(f"rc {p.returncode}\n{p.stdout}\n--- stderr\n{p.stderr}")
    sv = run / "survivors_with_scores.json"
    sc = run / SIDECAR
    return p, (sv.read_bytes() if sv.is_file() else None), (json.loads(sc.read_text()) if sc.is_file() else None)


def run_step5(run: Path, d: Path, survivors: Path, cfg: Path, mode="on"):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    lot = d / "lottery.json"
    lot.write_text(json.dumps(list(range(300))))
    (d / "holdout_history.json").write_text(json.dumps(list(range(60))))  # [R1-6] holdout file Step 5 reads (cwd d)
    argv = tree_python(run, "meta_prediction_optimizer_anti_overfit.py") + [
        "--survivors", str(survivors), "--lottery-data", str(lot), "--model-type", "lightgbm",
        "--trials", "1", "--k-folds", "2", "--holdout-draws", "60",
        "--output-dir", str(d / "models"), "--study-name", "item4b_s5",
        "--storage", f"sqlite:///{d / 'optuna.db'}"]
    if mode == "on":
        argv += [APPLY, "on", "--step2-config", str(cfg)]
    p = subprocess.run(argv, cwd=d, capture_output=True, text=True, timeout=1200,
                       env=env0(S88_FORCE_LGBM_CPU="1", PYTHONPATH=str(run)))
    (d / "cli.log").write_text(f"argv {argv}\nrc {p.returncode}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}")
    side = d / "models" / "best_model.meta.json"
    return p, (json.loads(side.read_text()) if side.is_file() else None)


def s5_refused(p, d: Path, keyword):
    low = (p.stdout + p.stderr).lower()
    wrote = (d / "models").exists() or (d / "optuna.db").exists()
    ok = p.returncode != 0 and "refused" in low and keyword in low and not wrote
    return ok, (f"rc {p.returncode}; keyword {keyword!r} {'found' if keyword in low else 'ABSENT'}; "
                f"wrote {'models/ or optuna.db' if wrote else 'nothing'}; "
                f"{[l for l in (p.stdout + p.stderr).splitlines() if 'refused' in l.lower()][-1:]}")


def cfg_dir(base: Path, C, gen):
    d = base / f"cfg_{gen}"
    if not d.exists():
        d.mkdir(parents=True)
        (d / "optimal_scorer_config.json").write_bytes(config_bytes(C.params))
        (d / "optimal_scorer_config.pin.json").write_text(json.dumps(C.pins[gen], indent=2, sort_keys=True))
    return d / "optimal_scorer_config.json"


def stub_bin(base: Path, scp_rc: int, chunks_only=False):
    """scp exits scp_rc. chunks_only [item 4c]: only the chunk copy (scoring_chunks/) gets
    scp_rc and every other scp succeeds, so the chunk check alone must drop the node."""
    d = base / f"stubbin_scp{scp_rc}{'_chunks' if chunks_only else ''}"
    if not d.exists():
        d.mkdir(parents=True)
        (d / "ssh").write_text("#!/bin/bash\necho \"[stub ssh] $*\" >&2\nexit 0\n")
        body = (f'case "$*" in *scoring_chunks/*) exit {scp_rc};; esac\nexit 0\n' if chunks_only
                else f"exit {scp_rc}\n")
        (d / "scp").write_text("#!/bin/bash\necho \"[stub scp] $*\" >&2\n" + body)
        for f in ("ssh", "scp"):
            os.chmod(d / f, 0o755)
    return d


COORD_STUB = ("import pathlib, sys\n"
              "pathlib.Path('DISPATCHED').write_text(' '.join(sys.argv))\n"
              "print('[stub coordinator] dispatched')\n")


# ================================================================ scenarios (gate bodies)
def mutate(C, rel, old, new):
    """Scratch tree with one text change; None if the old text is not found exactly once."""
    src = (REPO / rel).read_text()
    if src.count(old) != 1:
        return None
    return {rel: src.replace(old, new)}


def new_tree(C, name, overrides=None, gen="A", remote_node=False, extra=None):
    ov = dict(overrides or {})
    ov.update(extra or {})
    r = build_tree(REPO, C.T / name, ov)
    place(r, C, gen, remote_node=remote_node)
    return r


def sc_generator_binds(C, ov=None, tag="gb"):
    """G1.gen_binds: each on job carries --chunk-sha256 = sha256 of its chunk file and
    --step2-pin-digest = the pin's digest, once each, plus the same job fields."""
    r = new_tree(C, f"{tag}", ov, "B")
    p = run_gen(r, "on")
    jobs = jobs_of(r)
    if p.returncode != 0 or not jobs:
        return False, f"generator rc {p.returncode}: {(p.stdout + p.stderr).strip().splitlines()[-1:]}"
    for j in jobs:
        a = j["args"]
        if a.count(CHUNK_ARG) != 1 or a.count(PIN_ARG) != 1:
            return False, f"{j['job_id']}: {CHUNK_ARG} x{a.count(CHUNK_ARG)}, {PIN_ARG} x{a.count(PIN_ARG)}"
        want = sha_f(r / j["chunk_file"])
        if a[a.index(CHUNK_ARG) + 1] != want or j.get("chunk_sha256") != want:
            return False, f"{j['job_id']}: chunk sha {a[a.index(CHUNK_ARG) + 1][:12]} != file {want[:12]}"
        if a[a.index(PIN_ARG) + 1] != C.pins["B"]["digest"] or j.get("step2_pin_digest") != C.pins["B"]["digest"]:
            return False, f"{j['job_id']}: pin digest {a[a.index(PIN_ARG) + 1][:12]} != pin B"
    return True, f"{len(jobs)} jobs bound: chunk sha256 = file bytes, pin digest {C.pins['B']['digest'][:12]}"


def sc_acceptance(C, ov=None, tag="acc", parts=("worker", "agg", "s5", "pass")):
    """Beta's acceptance fixture. Returns {gate: (ok, detail)} for the parts run."""
    out = {}
    r = new_tree(C, tag, ov, "A")
    # generation A: generate, stage, score, aggregate (the stale results/aggregate to keep)
    pa = run_gen(r, "on")
    if pa.returncode != 0:
        return {"setup": (False, f"gen A rc {pa.returncode}: {(pa.stdout + pa.stderr)[-300:]}")}
    stage(r)
    chunks_a = {f.name: f.read_bytes() for f in sorted((r / "scoring_chunks").glob("*.json"))}
    ra = run_jobs(r, "A")
    if not all(x[1].get("rc") == 0 and x[2].is_file() for x in ra):
        return {"setup": (False, f"A workers: {[x[1].get('rc') for x in ra]} {ra[0][1].get('text', '')[-300:]}")}
    res_a = {x[2].name: x[2].read_bytes() for x in ra}
    if ov is None:
        C.res_a = res_a                        # shared state: only from the real-code run
    need_agg_a = "s5" in parts
    if need_agg_a:
        pg, sv_a, _ = run_aggregate(r, res_a, "on", "A")
        if pg.returncode != 0 or sv_a is None:
            return {"setup": (False, f"aggregate A rc {pg.returncode}: {pg.stdout[-300:]}")}
        (C.T / f"{tag}_agg_A").mkdir()
        (C.T / f"{tag}_agg_A" / "survivors_with_scores.json").write_bytes(sv_a)
    # generation B in the same tree; its staging FAILS: A's chunk bytes stay at the remote path
    shutil.copyfile(C.fx / "B.npz", r / "bidirectional_survivors_binary.npz")
    (r / "optimal_scorer_config.pin.json").write_text(json.dumps(C.pins["B"], indent=2, sort_keys=True))
    pb = run_gen(r, "on")
    if pb.returncode != 0:
        return {"setup": (False, f"gen B rc {pb.returncode}: {(pb.stdout + pb.stderr)[-300:]}")}
    chunks_b = {f.name: f.read_bytes() for f in sorted((r / "scoring_chunks").glob("*.json"))}
    rem0 = (remote_of(r) / "scoring_chunks" / "chunk_0000.json").read_bytes()
    seeds_a0 = sorted(s["seed"] for s in json.loads(chunks_a["chunk_0000.json"]))
    seeds_b0 = sorted(s["seed"] for s in json.loads(chunks_b["chunk_0000.json"]))
    pre = (rem0 == chunks_a["chunk_0000.json"] and chunks_a["chunk_0000.json"] != chunks_b["chunk_0000.json"]
           and seeds_a0 == seeds_b0)
    out["P.fixture"] = (pre, "remote chunk_0000 = A's bytes; A and B chunk 0: same seeds "
                        f"({len(seeds_a0)}), other bytes; config sha A == B: "
                        f"{C.pins['A']['config_sha256'] == C.pins['B']['config_sha256']}; "
                        f"pin digest A != B: {C.pins['A']['digest'] != C.pins['B']['digest']}")
    if "worker" in parts:
        rb = run_jobs(r, "Bstale")
        bad = [(x[0]["job_id"], x[1].get("rc"), x[2].is_file(), "chunk refused" in x[1].get("text", "").lower())
               for x in rb]
        ok = bool(rb) and all(rc not in (0, None) and not f and kw for _, rc, f, kw in bad)
        out["G1.stale_chunk_worker_refuses"] = (ok, f"B jobs on A's bytes: (job, rc, wrote rows, 'chunk refused') {bad}")
    if "agg" in parts:
        # the worker wrote nothing: the aggregate under B's jobs must refuse a missing result
        pg, sv, sc = run_aggregate(r, {}, "on", "B_missing")
        out["G1.aggregate_refuses_missing_all"] = (
            pg.returncode != 0 and sv is None and sc is None and "missing" in pg.stdout.lower(),
            f"rc {pg.returncode}; survivors written {sv is not None}; {[l for l in pg.stdout.splitlines() if 'refused' in l][-1:]}")
        # A's results left in the run dir under B's jobs (chunk 0: same seeds) must be refused
        pg, sv, sc = run_aggregate(r, res_a, "on", "B_staleA")
        out["G1.aggregate_refuses_stale_results"] = (
            pg.returncode != 0 and sv is None and sc is None and "stale" in pg.stdout.lower(),
            f"rc {pg.returncode}; survivors written {sv is not None}; {[l for l in pg.stdout.splitlines() if 'refused' in l][-1:]}")
    if "s5" in parts:
        # A's aggregate offered to Step 5 with B's config and pin: equal config bytes, other pin
        d = C.T / f"{tag}_s5_staleA"
        p5, _ = run_step5(r, d, C.T / f"{tag}_agg_A" / "survivors_with_scores.json", cfg_dir(C.T, C, "B"))
        out["G1.step5_refuses_stale_aggregate"] = s5_refused(p5, d, "pin digest")
    if "pass" in parts:
        stage(r)                               # B's bytes now at the remote path
        rb = run_jobs(r, "Bgood")
        okw = bool(rb) and all(x[1].get("rc") == 0 and x[2].is_file() for x in rb)
        rows = [row for x in rb if x[2].is_file() for row in json.loads(x[2].read_text())]
        res_b = {x[2].name: x[2].read_bytes() for x in rb if x[2].is_file()}
        pg, sv, sc = run_aggregate(r, res_b, "on", "B_good")
        oka = pg.returncode == 0 and sv is not None and sc is not None
        d = C.T / f"{tag}_s5_good"
        sv_path = C.T / f"{tag}_agg_B" / "survivors_with_scores.json"
        sv_path.parent.mkdir(exist_ok=True)
        if sv is not None:
            sv_path.write_bytes(sv)
            if (r / SIDECAR).is_file():        # [item 4c] Step 5 on reads the Step 3 record beside it
                shutil.copyfile(r / SIDECAR, sv_path.parent / SIDECAR)
        p5, side = run_step5(r, d, sv_path, cfg_dir(C.T, C, "B")) if sv is not None else (None, None)
        ok5 = p5 is not None and p5.returncode == 0 and side is not None
        out["G1.pass_with_B_bytes"] = (okw and oka and ok5,
                                       f"workers rc {[x[1].get('rc') for x in rb]}; aggregate rc {pg.returncode}; "
                                       f"Step 5 rc {p5.returncode if p5 else None}, sidecar {'present' if side else 'absent'}")
        # B2 records along the same chain
        pin_b = C.pins["B"]["digest"]
        want_ch = {j["job_id"]: j["chunk_sha256"] for j in (jobs_of(r) or [])}
        badrows = []
        for x in rb:
            for row in (json.loads(x[2].read_text()) if x[2].is_file() else []):
                md = row.get("metadata") or {}
                if md.get(BINDING_KEY) != {"pin_digest": pin_b, "chunk_sha256": want_ch.get(x[0]["job_id"])} \
                        or md.get(ROW_KEY) != {"config_sha256": C.pins["B"]["config_sha256"], "applied": True}:
                    badrows.append(row.get("seed"))
        out["G2.rows_carry_pin_digest"] = (bool(rows) and not badrows,
                                           f"{len(rows)} rows; metadata.{BINDING_KEY} = {{pin B, own chunk sha}} and "
                                           f"metadata.{ROW_KEY} unchanged shape; bad {badrows[:3]}")
        oks = (sc is not None and sc.get("pin_digest") == pin_b
               and sc.get("config_sha256") == C.pins["B"]["config_sha256"]
               and sv is not None and sc.get("aggregate_sha256") == sha_b(sv)
               and sc.get("rows") == len(rows) and sc.get("jobs") == len(rb)
               and sorted(c["chunk_sha256"] for c in sc.get("chunks", [])) == sorted(want_ch.values()))
        out["G2.aggregate_carries_pin_digest"] = (oks, f"sidecar {json.dumps(sc)[:240] if sc else None}")
        rec = ((side or {}).get("data_context") or {}).get(ROW_KEY) or {}
        okr = rec.get("pin_digest") == pin_b and rec.get("rows_pin_digest") == pin_b \
            and rec.get("config_sha256") == C.pins["B"]["config_sha256"] and rec.get("rows_bound_chunks") == len(rb)
        out["G2.step5_record_carries_pin_digest"] = (okr, f"data_context.step2 pin_digest {str(rec.get('pin_digest'))[:12]}, "
                                                     f"rows_pin_digest {str(rec.get('rows_pin_digest'))[:12]}, "
                                                     f"rows_bound_chunks {rec.get('rows_bound_chunks')}")
        if ov is None:                         # shared state: only from the real-code run
            C.rows_b = rows
            C.agg_b = sv_path
            C.tree_b = r
    return out


def sc_step5_other_pin(C, ov=None, tag="n1"):
    """G2.step5_refuses_other_pin_same_config (N1): B's good rows, Step 5 given config + pin A
    (config bytes equal to B's, digest differs)."""
    r = new_tree(C, tag, ov, "B")
    d = C.T / f"{tag}_s5"
    cfg_a = cfg_dir(C.T, C, "A")
    same = cfg_a.read_bytes() == cfg_dir(C.T, C, "B").read_bytes()
    p5, _ = run_step5(r, d, C.agg_b, cfg_a)
    ok, det = s5_refused(p5, d, "pin digest")
    return ok and same, f"config bytes equal {same}; {det}"


def sc_step5_unbound(C, ov=None, tag="ub"):
    """G2.step5_refuses_unbound_rows: item-4 rows (metadata.step2 right, no step2_binding)."""
    r = new_tree(C, tag, ov, "B")
    rows = json.loads(C.agg_b.read_text())
    for row in rows:
        row["metadata"].pop(BINDING_KEY, None)
    f = C.T / f"{tag}_in" / "survivors_with_scores.json"
    f.parent.mkdir()
    f.write_text(json.dumps(rows))
    d = C.T / f"{tag}_s5"
    p5, _ = run_step5(r, d, f, cfg_dir(C.T, C, "B"))
    return s5_refused(p5, d, "pin digest")


def sc_aggregate_extra(C, ov=None, tag="ax"):
    """G1.aggregate_refuses_extra_result: the bound results plus one result file no job names."""
    r = new_tree(C, tag, ov, "B")
    p = run_gen(r, "on")
    if p.returncode != 0:
        return False, f"gen rc {p.returncode}"
    src = C.tree_b / "remote" / "full_scoring_results"
    res = {f.name: f.read_bytes() for f in sorted(src.glob("chunk_*.json"))}
    # the tree_b chunk files and these jobs are the same generation B (same NPZ, same code)
    for f in sorted((C.tree_b / "scoring_chunks").glob("*.json")):
        if f.read_bytes() != (r / "scoring_chunks" / f.name).read_bytes():
            return False, "generation B chunks are not reproducible across trees"
    pg0, sv0, _ = run_aggregate(r, res, "on", "control")
    res2 = dict(res)
    res2["chunk_0009.json"] = res["chunk_0000.json"]
    pg, sv, sc = run_aggregate(r, res2, "on", "extra")
    return (pg0.returncode == 0 and sv0 is not None and pg.returncode != 0 and sv is None
            and "no job" in pg.stdout.lower(),
            f"control rc {pg0.returncode}; with chunk_0009.json rc {pg.returncode}, survivors written {sv is not None}")


def b_results():
    src = C_GLOBAL.tree_b / "remote" / "full_scoring_results"
    return {f.name: f.read_bytes() for f in sorted(src.glob("chunk_*.json"))}


def sc_aggregate_partial(C, ov=None, tag="ap"):
    """G1.aggregate_refuses_partial: job 1's good B result present, job 0's missing (its
    worker refused). Today's code would aggregate the 20 rows it has."""
    r = new_tree(C, tag, ov, "B")
    if run_gen(r, "on").returncode != 0:
        return False, "gen failed"
    res = b_results()
    res.pop("chunk_0000.json")
    pg, sv, _ = run_aggregate(r, res, "on", "partial")
    return (pg.returncode != 0 and sv is None and "missing" in pg.stdout.lower(),
            f"rc {pg.returncode}; survivors written {sv is not None}; {[l for l in pg.stdout.splitlines() if 'refused' in l][-1:]}")


def sc_aggregate_mixed_stale(C, ov=None, tag="am"):
    """G1.aggregate_refuses_stale_chunk0: job 0's result is generation A's (same seeds as B's
    chunk 0, other bytes), job 1's is B's good one. Only the row binding tells them apart."""
    r = new_tree(C, tag, ov, "B")
    if run_gen(r, "on").returncode != 0:
        return False, "gen failed"
    res = b_results()
    res["chunk_0000.json"] = C.res_a["chunk_0000.json"]
    sa = sorted(x["seed"] for x in json.loads(C.res_a["chunk_0000.json"]))
    sb = sorted(x["seed"] for x in json.loads(b_results()["chunk_0000.json"]))
    pg, sv, _ = run_aggregate(r, res, "on", "mixed")
    return (sa == sb and pg.returncode != 0 and sv is None and "stale" in pg.stdout.lower(),
            f"seeds equal {sa == sb}; rc {pg.returncode}; survivors written {sv is not None}; "
            f"{[l for l in pg.stdout.splitlines() if 'refused' in l][-1:]}")


def sc_aggregate_seeds(C, ov=None, tag="as"):
    """G1.aggregate_refuses_wrong_seeds: a bound result with one row dropped."""
    r = new_tree(C, tag, ov, "B")
    if run_gen(r, "on").returncode != 0:
        return False, "gen failed"
    src = C.tree_b / "remote" / "full_scoring_results"
    res = {f.name: f.read_bytes() for f in sorted(src.glob("chunk_*.json"))}
    rows0 = json.loads(res["chunk_0000.json"])
    res["chunk_0000.json"] = json.dumps(rows0[:-1]).encode()
    pg, sv, _ = run_aggregate(r, res, "on", "seeds")
    return (pg.returncode != 0 and sv is None and "seeds" in pg.stdout.lower(),
            f"rc {pg.returncode}; survivors written {sv is not None}; {[l for l in pg.stdout.splitlines() if 'refused' in l][-1:]}")


def sc_half_bound(C, ov=None, tag="hb"):
    """G1.worker_refuses_half_bound: (a) delivery without the binding args, (b) binding args
    without the delivery. Both refused, no rows."""
    r = new_tree(C, tag, ov, "B")
    if run_gen(r, "on").returncode != 0:
        return False, "gen failed"
    stage(r)
    j = jobs_of(r)[0]
    a = remap(j["args"], r)
    i = a.index(CHUNK_ARG)
    no_bind = a[:i] + a[i + 4:]
    k = no_bind.index(JOB_ARG)
    no_deliv = no_bind[:k] + no_bind[k + 2:] + a[i:i + 4]
    det, ok = [], True
    for name, argv in (("delivery_no_binding", no_bind), ("binding_no_delivery", no_deliv)):
        o = out_of(argv)
        if o.exists():
            o.unlink()
        res = run_worker(r, argv, name)
        refused = res.get("rc") not in (0, None) and not o.exists() and "chunk refused" in res.get("text", "").lower()
        ok = ok and refused
        det.append(f"{name}: rc {res.get('rc')}, rows {o.exists()}")
    return ok, "; ".join(det)


def run_shell(run: Path, mode, scp_rc, dry=False, chunks_only=False):
    stub = stub_bin(C_GLOBAL.T, scp_rc, chunks_only)
    argv = ["bash", str(run / "run_step3_full_scoring.sh"), "--chunk-size", str(CHUNK)]
    if dry:
        argv.append("--dry-run")
    if mode == "on":
        argv += [APPLY, "on"]
    if (run / "DISPATCHED").exists():
        (run / "DISPATCHED").unlink()
    p = subprocess.run(argv, cwd=run, capture_output=True, text=True, timeout=600,
                       env=env0(PATH=f"{stub}:{os.environ.get('PATH', '')}"))
    (run / f"shell_{mode}_scp{scp_rc}{'_dry' if dry else ''}.log").write_text(
        f"argv {argv}\nrc {p.returncode}\n{p.stdout}\n--- stderr\n{p.stderr}")
    return p, (run / "DISPATCHED").exists()


def sc_transfer(C, ov=None, tag="tr", which=("fail_on", "ok_on", "fail_off")):
    """G1.transfer_fail_drops_node (on, the one remote's scp fails: dispatch is reached with a
    config that holds localhost only and records the node as left out; fix 1 -- before it,
    rc 3 and no dispatch), G1.transfer_ok_dispatches (on, scp ok: dispatch reached),
    G0.transfer_fail_off_drops_node (off, [s81b]: the same drop as the on arm — one WARNING
    naming the node, dispatch config without it; before s81b the failure was ignored)."""
    out = {}
    extra = {"scripts_coordinator.py": COORD_STUB}
    if "fail_on" in which:
        r = new_tree(C, f"{tag}_fail_on", ov, "B", remote_node=True, extra=extra)
        # [item 4c] only the chunk copy fails: the history copy (item 4c) succeeds, so a
        # swallowed chunk failure would keep stubnode (mutant CM_shell_scp_swallowed)
        p, disp = run_shell(r, "on", 1, chunks_only=True)
        argv = (r / "DISPATCHED").read_text().split() if disp else []
        cfgp = r / DISPATCH_CFG
        cfg = json.loads(cfgp.read_text()) if cfgp.is_file() else {}
        hosts = [n.get("hostname") for n in cfg.get("nodes", [])]
        excl = (cfg.get("step2_dispatch") or {}).get("excluded_nodes")
        used = argv[argv.index("--config") + 1] if "--config" in argv else None
        out["G1.transfer_fail_drops_node"] = (
            disp and used == DISPATCH_CFG and hosts == ["localhost"] and excl == ["stubnode"]
            and "no jobs go to stubnode" in p.stdout and "stopping before dispatch" not in p.stdout,
            f"rc {p.returncode}; dispatched {disp}; --config {used}; nodes {hosts}; excluded {excl}")
    if "ok_on" in which:
        r = new_tree(C, f"{tag}_ok_on", ov, "B", remote_node=True, extra=extra)
        p, disp = run_shell(r, "on", 0)
        out["G1.transfer_ok_dispatches"] = (disp, f"rc {p.returncode} (stops later: no run dir from the stub); dispatched {disp}")
    if "fail_off" in which:
        r = new_tree(C, f"{tag}_fail_off", ov, "B", remote_node=True, extra=extra)
        p, disp = run_shell(r, "off", 1)
        argv = (r / "DISPATCHED").read_text().split() if disp else []
        cfgp = r / DISPATCH_CFG
        cfg = json.loads(cfgp.read_text()) if cfgp.is_file() else {}
        hosts = [n.get("hostname") for n in cfg.get("nodes", [])]
        excl = (cfg.get("step2_dispatch") or {}).get("excluded_nodes")
        used = argv[argv.index("--config") + 1] if "--config" in argv else None
        out["G0.transfer_fail_off_drops_node"] = (
            disp and used == DISPATCH_CFG and hosts == ["localhost"] and excl == ["stubnode"]
            and any("[s81b] chunk transfer to stubnode failed (--step2-apply off); no jobs go to stubnode" in l
                    for l in p.stdout.splitlines()),
            f"rc {p.returncode}; dispatched {disp}; --config {used}; nodes {hosts}; excluded {excl} "
            f"(before s81b: the scp failure was ignored)")
    return out


# ---------------------------------------------------------------- fix 1: one down node (attack B-1)
# The config holds localhost, downnode (ssh and scp fail: a rig not booted on its config
# address) and stubnode (scp works and lands the chunks in STUB_ROOT/stubnode). downnode sits
# second, so with 2 jobs the round-robin of the real ScriptsCoordinator.assign_jobs_to_nodes
# (scripts_coordinator.py:534-558) gives it a job whenever it is in the config handed over.
# The coordinator stub runs the REAL load_config / load_jobs / assign_jobs_to_nodes on the
# config the shell hands it, then runs each assigned job with the real worker (CPU runner),
# reading the chunk from that node's copy root, and retries every failed job on localhost
# once, as ScriptsCoordinator._retry_on_localhost does (scripts_coordinator.py:739-741,
# 1068-1111). The real coordinator is not run: it writes to the hard-coded live tree path
# (scripts_coordinator.py:499) and would bind a GPU.
DOWN_SSH = ("#!/bin/bash\necho \"ssh $*\" >> \"$STUB_LOG\"\n"
            "[[ -n \"$STUB_ALL_UP\" ]] || case \"$*\" in *downnode*) exit 255;; esac\nexit 0\n")
DOWN_SCP = "\n".join([
    "#!/bin/bash",
    'echo "scp $*" >> "$STUB_LOG"',
    # [s85b] STUB_ALL_UP=1: downnode is up too (the clean off reference run, every node copies)
    "[[ -n \"$STUB_ALL_UP\" ]] || case \"$*\" in *downnode*) echo 'ssh: connect to host downnode: No route to host' >&2; exit 1;; esac",
    'args=("$@"); n=${#args[@]}; dest="${args[$((n-1))]}"',
    'if [[ "$dest" == *:* ]]; then',
    '  host="${dest%%:*}"; host="${host#*@}"',
    '  case " $STUB_SCP_NOCOPY " in *" $host "*) exit 0;; esac',
    '  mkdir -p "$STUB_ROOT/$host/scoring_chunks"',
    '  for s in "${args[@]:0:$((n-1))}"; do [[ "$s" == -* ]] && continue; cp "$s" "$STUB_ROOT/$host/scoring_chunks/"; done',
    "  exit 0",
    "fi",
    "exit 1",
    ""])
COORD_RUN_STUB = "\n".join([
    "import importlib.util, json, os, re, subprocess, sys",
    "from pathlib import Path",
    "a = sys.argv[1:]",
    # [B137] the re-score call (--continue-manifest) names no --config: the real one reads it from the manifest
    "jobs_file = a[a.index('--jobs-file') + 1]",
    "cfg = a[a.index('--config') + 1] if '--config' in a else 'distributed_config.json'",
    "run = Path.cwd()",
    "spec = importlib.util.spec_from_file_location('real_coord', os.environ['REAL_COORD'])",
    "rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)",
    "sc = rc.ScriptsCoordinator(config_file=cfg, jobs_file=jobs_file, preserve_paths=True)",
    "sc.load_config(); sc.load_jobs()",
    "assign = sc.assign_jobs_to_nodes()",
    "rd = run / 'full_scoring_results' / 'full_scoring_results_stubrun'",
    "rd.mkdir(parents=True, exist_ok=True)",
    # [B137] True: every node's result is written into the local results folder (no pull), so the job record
    # names localhost as the machine of each file. False (sc_b137_on): a rig's result stays in its own folder
    # under STUB_ROOT, as on a real rig, and must come by the pull.
    "LOCAL_OUT = True",
    "shm = '/dev/shm/prng/step3/'",
    "def root(host):",
    "    return run if host == 'localhost' else Path(os.environ['STUB_ROOT']) / host",
    "def go(host, job, tag):",
    "    args = list(job.args)",
    "    base = args[args.index('--seeds-file') + 1].split('/scoring_chunks/')[0] + '/'",
    "    args = [re.sub(" + repr(ON_FLAT_RE) + ", shm, x) for x in args]  # [item 4c fix 3] T4B_FLAT_ON",
    "    args = [x.replace(shm, str(run) + '/').replace(base, str(root(host)) + '/') for x in args]",
    "    out = (rd if LOCAL_OUT or host == 'localhost' else",
    "           Path(os.environ['STUB_ROOT']) / host / 'full_scoring_results' / rd.name) / Path(job.expected_output).name",
    "    out.parent.mkdir(parents=True, exist_ok=True)",
    "    args[args.index('--output-file') + 1] = str(out)",
    "    if out.exists():",
    "        out.unlink()",
    "    sp, res = run / f'coord_{tag}.spec.json', run / f'coord_{tag}.res.json'",
    "    sp.write_text(json.dumps({'tree': str(run), 'argv': args, 'result': str(res)}))",
    "    p = subprocess.run([sys.executable, '-B', os.environ['T4B_TEST'], '--_runner', str(sp)],",
    "                       capture_output=True, text=True)",
    "    (run / f'coord_{tag}.log').write_text(p.stdout[-20000:] + '\\n--- stderr\\n' + p.stderr[-20000:])",
    "    r = json.loads(res.read_text()) if res.is_file() else {'rc': p.returncode}",
    "    text = p.stdout[-6000:] + p.stderr[-6000:]",
    "    return {'job_id': job.job_id, 'node': host, 'rc': r.get('rc'), 'output': out.is_file(),",
    "            'chunk_refused': 'Step 2 chunk refused' in text,",
    "            'seeds_file': args[args.index('--seeds-file') + 1].replace(str(run), '<R>')}",
    # [B137] --continue-manifest: the jobs whose accepted machine is in --redo-nodes, again on localhost
    "if '--continue-manifest' in a:",
    "    mp = Path(a[a.index('--continue-manifest') + 1])",
    "    man = json.loads(mp.read_text())",
    "    redo = set(a[a.index('--redo-nodes') + 1].split())",
    "    done, bad = [], []",
    "    for j in sc.jobs:",
    "        rec = man['jobs'][j.job_id]",
    "        if rec['accepted_node'] not in redo:",
    "            continue",
    "        r = go('localhost', j, f'rescore_{j.job_id}')",
    "        ok = r['rc'] == 0 and r['output']",
    "        rec['attempts'].append({'phase': 'rescore', 'node': 'localhost', 'success': bool(ok)})",
    "        rec['accepted_node'] = 'localhost' if ok else None",
    "        (done if ok else bad).append(j.job_id)",
    "    man.setdefault('rescored', []).append({'nodes': sorted(redo), 'machine': 'localhost',",
    "                                           'jobs': done + bad, 'failed': bad})",
    "    mp.write_text(json.dumps(man, indent=2))",
    "    sys.exit(1 if bad else 0)",
    "log = {'argv': a, 'config': json.loads(Path(cfg).read_text()),",
    "       'assign': {h: [j.job_id for j in js] for h, js in assign.items()}, 'runs': []}",
    "failed = []",
    "for h, js in assign.items():",
    "    for j in js:",
    "        r = go(h, j, f'{h}_{j.job_id}')",
    "        log['runs'].append(r)",
    "        if r['rc'] != 0 or not r['output']:",
    "            failed.append(j)",
    "for j in failed:",
    "    r = go('localhost', j, f'retry_{j.job_id}')",
    "    r['retry'] = True",
    "    log['runs'].append(r)",
    "Path('COORD_LOG.json').write_text(json.dumps(log, indent=1))",
    # [B137] the real one always writes it, with the job record (which job went to which machine)
    "jrec = {j.job_id: {'output_file': Path(j.expected_output).name, 'planned_node': h, 'accepted_node': None,",
    "                   'attempts': []} for h, js in assign.items() for j in js}",
    "for r in log['runs']:",
    "    ok = r.get('rc') == 0 and bool(r.get('output'))",
    "    jrec[r['job_id']]['attempts'].append({'node': r['node'], 'success': ok})",
    "    jrec[r['job_id']]['accepted_node'] = ('localhost' if LOCAL_OUT else r['node']) if ok else None",
    "(rd / 'scripts_run_manifest.json').write_text(json.dumps({'run_id': 'stubrun', 'jobs_expected': len(sc.jobs),",
    "                                                          'jobs': jrec}))",
    "Path('DISPATCHED').write_text(' '.join(sys.argv))",
    "print('[stub coordinator] ran', len(log['runs']), 'worker runs', flush=True)",
    ""])


def down_tree(C, name, ov, nocopy="", stale_from=None, all_up=False, coord=None):
    """Run tree (gen B) with the 3-node config, stub ssh/scp and the run stub coordinator.
    all_up ([s85b]): downnode answers too, so every node copies (the clean off reference)."""
    r = new_tree(C, name, ov, "B", remote_node=True, extra={"scripts_coordinator.py": coord or COORD_RUN_STUB})
    cfg = json.loads((r / "distributed_config.json").read_text())
    cfg["nodes"].insert(1, {"hostname": "downnode", "username": "michael", "gpu_count": 1, "gpu_type": "cpu",
                            "script_path": "/nowhere", "python_env": sys.executable})
    (r / "distributed_config.json").write_text(json.dumps(cfg))
    sb = r / "stubbin"
    sb.mkdir()
    (sb / "ssh").write_text(DOWN_SSH)
    (sb / "scp").write_text(DOWN_SCP)
    for f in ("ssh", "scp"):
        os.chmod(sb / f, 0o755)
    sr = r / "stubroot"
    sr.mkdir()
    if stale_from:
        d = sr / "stubnode" / "scoring_chunks"
        d.mkdir(parents=True)
        for n, b in stale_from.items():
            (d / n).write_bytes(b)
    env = env0(PATH=f"{sb}:{os.environ.get('PATH', '')}", STUB_LOG=str(r / "stub_calls.txt"),
               STUB_ROOT=str(sr), STUB_SCP_NOCOPY=nocopy, REAL_COORD=str(REPO / "scripts_coordinator.py"),
               STUB_ALL_UP="1" if all_up else "",
               T4B_TEST=str(Path(__file__).resolve()))
    return r, env


def run_down_shell(r, env, mode):
    argv = ["bash", str(r / "run_step3_full_scoring.sh"), "--chunk-size", str(CHUNK)]
    if mode == "on":
        argv += [APPLY, "on"]
    p = subprocess.run(argv, cwd=r, capture_output=True, text=True, timeout=1800, env=env)
    (r / f"shell_down_{mode}.log").write_text(f"argv {argv}\nrc {p.returncode}\n{p.stdout}\n--- stderr\n{p.stderr}")
    cl = r / "COORD_LOG.json"
    log = json.loads(cl.read_text()) if cl.is_file() else None
    calls = (r / "stub_calls.txt").read_text().splitlines() if (r / "stub_calls.txt").is_file() else []
    return p, log, calls


def sc_b137_on(C, ov=None, tag="b137on"):
    """[B137; owner 2026-12-11 12:11, answer 2: cover --step2-apply on too] on: stubnode runs its job, its result
    stays in its own folder and never arrives (the pull fails: a rig dead after its jobs). G1.b137_on_rescored:
    the rig is discarded, its job is re-scored on localhost, the aggregate's binding checks pass, and every row
    carries {pin B, its chunk sha}; one WARNING names the rig. Before B137 this run stopped (rows missing)."""
    pin_b = C.pins["B"]["digest"]
    assert COORD_RUN_STUB.count("\nLOCAL_OUT = True\n") == 1
    r, env = down_tree(C, tag, ov, coord=COORD_RUN_STUB.replace("\nLOCAL_OUT = True\n", "\nLOCAL_OUT = False\n"))
    p, log, calls = run_down_shell(r, env, "on")
    sc = r / SIDECAR
    side = json.loads(sc.read_text()) if sc.is_file() else {}
    mf = r / "full_scoring_results" / "full_scoring_results_stubrun" / "scripts_run_manifest.json"
    man = json.loads(mf.read_text()) if mf.is_file() else {}
    jobs = jobs_of(r) or []
    rows = result_rows(r)
    bound = bool(jobs) and len(rows) == len(jobs) and all(
        all((x.get("metadata") or {}).get(BINDING_KEY) == {"pin_digest": pin_b, "chunk_sha256": j.get("chunk_sha256")}
            for x in rows.get(Path(j["expected_output"]).name) or [None])
        for j in jobs)
    stub_jobs = sorted(j for j, x in (man.get("jobs") or {}).items() if x.get("planned_node") == "stubnode")
    warned = [x for x in p.stdout.splitlines() if x.startswith("WARNING: [B137] Step 3 finishes without stubnode:")]
    ok = (p.returncode == 0 and side.get("pin_digest") == pin_b and side.get("jobs") == len(jobs) == 2 and bound
          and bool(stub_jobs) and [d.get("node") for d in man.get("discarded", [])] == ["stubnode"]
          and (man.get("rescored") or [{}])[0].get("jobs") == stub_jobs and len(warned) == 1)
    return {"G1.b137_on_rescored": (ok, f"rc {p.returncode}; sidecar jobs {side.get('jobs')}; bound {bound}; "
                                        f"stubnode jobs {stub_jobs}; discarded {man.get('discarded')}; "
                                        f"rescored {man.get('rescored')}; warnings {len(warned)}; "
                                        f"{[l for l in p.stdout.splitlines() if 'ERROR' in l][-2:]}")}


def result_rows(r):
    d = r / "full_scoring_results" / "full_scoring_results_stubrun"
    return {f.name: json.loads(f.read_text()) for f in sorted(d.glob("chunk_*.json"))} if d.is_dir() else {}


def stale_chunks_a(C):
    """Generation A's chunk bytes (a stale copy left at a node's chunk path)."""
    if getattr(C, "chunks_a_down", None) is None:
        r = new_tree(C, "down_gen_a", None, "A")
        p = run_gen(r, "on")
        if p.returncode != 0:
            raise RuntimeError(f"gen A rc {p.returncode}")
        C.chunks_a_down = {f.name: f.read_bytes() for f in sorted((r / "scoring_chunks").glob("*.json"))}
    return C.chunks_a_down


def sc_down_node(C, ov=None, tag="dn", which=("on", "stale", "off")):
    """Fix 1 gates (attack B-1). Returns {gate: (ok, detail)} for the parts run.
    G1.down_node_run_completes  on: the run ends rc 0 with the aggregate and its sidecar.
    G1.down_node_gets_no_jobs   on: the coordinator gets the dispatch config (localhost +
                                stubnode, downnode recorded as left out); the real assignment
                                gives downnode nothing; no job runs there; no pull from it.
    G1.rerouted_jobs_verified   on: every job, the one that would have gone to downnode
                                included, ran bound (--chunk-sha256 = its chunk, pin B), was
                                not refused, and its rows carry {pin B, its chunk sha}.
    G1.reroute_target_stale_refused  on: stubnode's scp 'succeeds' but leaves generation A's
                                bytes: its worker refuses (rc 1, no rows), the localhost retry
                                scores the fresh bytes, rows equal the clean run's.
    G0.down_node_off_drops_node  off ([s81b]): the same drop as the on arm — downnode gets no
                                job and no pull (one WARNING names it), the dispatch config
                                excludes it, the off jobs carry --chunk-sha256 (no pin), and
                                the run completes with the aggregate. Before s81b: downnode
                                was assigned and its job retried on localhost."""
    out = {}
    pin_b = C.pins["B"]["digest"]
    if "on" in which:
        r, env = down_tree(C, f"{tag}_on", ov)
        p, log, calls = run_down_shell(r, env, "on")
        sv, sc = r / "survivors_with_scores.json", r / SIDECAR
        side = json.loads(sc.read_text()) if sc.is_file() else {}
        jobs = jobs_of(r) or []
        out["G1.down_node_run_completes"] = (
            p.returncode == 0 and sv.is_file() and side.get("pin_digest") == pin_b
            and side.get("jobs") == len(jobs) == 2 and "no jobs go to downnode" in p.stdout,
            f"rc {p.returncode}; survivors written {sv.is_file()}; sidecar jobs {side.get('jobs')} pin "
            f"{str(side.get('pin_digest'))[:12]}; {[l for l in p.stdout.splitlines() if 'item 4b' in l][-2:]}")
        if log is None:
            bad = (False, f"no coordinator log (rc {p.returncode})")
            out["G1.down_node_gets_no_jobs"] = bad
            out["G1.rerouted_jobs_verified"] = bad
        else:
            hosts = [n["hostname"] for n in log["config"]["nodes"]]
            excl = (log["config"].get("step2_dispatch") or {}).get("excluded_nodes")
            used = log["argv"][log["argv"].index("--config") + 1]
            pulls_down = [c for c in calls if c.startswith("scp ")
                          and any(t.startswith("michael@downnode:") for t in c.split()[1:-1])]
            runs_down = [x for x in log["runs"] if x["node"] == "downnode"]
            ok = (used == DISPATCH_CFG and hosts == ["localhost", "stubnode"] and excl == ["downnode"]
                  and not log["assign"].get("downnode") and bool(log["assign"].get("stubnode"))
                  and not runs_down and not pulls_down)
            out["G1.down_node_gets_no_jobs"] = (
                ok, f"--config {used}; nodes {hosts}; excluded {excl}; assign {log['assign']}; "
                    f"downnode runs {len(runs_down)}; pulls from downnode {len(pulls_down)}")
            rows = result_rows(r)
            det, ok = [], bool(jobs) and len(rows) == len(jobs)
            for j in jobs:
                a = j["args"]
                bound = (CHUNK_ARG in a and a[a.index(CHUNK_ARG) + 1] == j.get("chunk_sha256") == sha_f(r / j["chunk_file"])
                         and PIN_ARG in a and a[a.index(PIN_ARG) + 1] == pin_b)
                rr = rows.get(Path(j["expected_output"]).name) or []
                want = {"pin_digest": pin_b, "chunk_sha256": j.get("chunk_sha256")}
                stamped = bool(rr) and all((x.get("metadata") or {}).get(BINDING_KEY) == want for x in rr)
                rn = [x for x in log["runs"] if x["job_id"] == j["job_id"]]
                ran_ok = bool(rn) and rn[-1]["rc"] == 0 and rn[-1]["output"] and not rn[-1]["chunk_refused"]
                ok = ok and bound and stamped and ran_ok
                det.append(f"{j['job_id']}@{[x['node'] for x in rn]}: bound {bound}, rows {len(rr)} "
                           f"stamped {stamped}, rc {[x['rc'] for x in rn]}")
            stub_run = [x for x in log["runs"] if x["node"] == "stubnode"]
            ok = ok and bool(stub_run) and all(x["seeds_file"].startswith("<R>/stubroot/stubnode/") for x in stub_run)
            out["G1.rerouted_jobs_verified"] = (ok, "; ".join(det) + f"; stubnode read {[x['seeds_file'] for x in stub_run]}")
            if ov is None:
                C.down_on_rows = rows
    if "stale" in which:
        r, env = down_tree(C, f"{tag}_stale", ov, nocopy="stubnode", stale_from=stale_chunks_a(C))
        p, log, calls = run_down_shell(r, env, "on")
        if log is None:
            out["G1.reroute_target_stale_refused"] = (False, f"no coordinator log (rc {p.returncode})")
        else:
            st = [x for x in log["runs"] if x["node"] == "stubnode"]
            rt = [x for x in log["runs"] if x.get("retry")]
            rows = result_rows(r)
            ref = getattr(C, "down_on_rows", None) or {}
            fresh = bool(ref) and set(rows) == set(ref) and all(
                json.dumps(strip_ts(rows[n]), sort_keys=True) == json.dumps(strip_ts(json.loads(json.dumps(ref[n]))), sort_keys=True)
                for n in ref)
            ok = (bool(st) and all(x["rc"] == 1 and x["chunk_refused"] and not x["output"] for x in st)
                  and {x["job_id"] for x in rt} == {x["job_id"] for x in st}
                  and all(x["rc"] == 0 and x["output"] for x in rt)
                  and p.returncode == 0 and fresh)
            out["G1.reroute_target_stale_refused"] = (
                ok, f"stubnode (generation A bytes, scp 'ok') runs {[(x['job_id'], x['rc'], x['chunk_refused']) for x in st]}; "
                    f"localhost retries {[(x['job_id'], x['rc']) for x in rt]}; shell rc {p.returncode}; "
                    f"rows equal the fresh-bytes run {fresh}")
    if "off" in which:
        r, env = down_tree(C, f"{tag}_off_new", ov)
        p, log, calls = run_down_shell(r, env, "off")
        # [s85b] the clean off reference: same tree and code, downnode up, every node copies
        rcl, envc = down_tree(C, f"{tag}_off_clean", ov, all_up=True)
        pc, logc, callsc = run_down_shell(rcl, envc, "off")
        if log is None:
            out["G0.down_node_off_drops_node"] = (False, f"no coordinator log (rc {p.returncode})")
        elif logc is None:
            out["G0.down_node_off_drops_node"] = (False, f"no coordinator log in the clean off run (rc {pc.returncode})")
        else:
            hosts = [n["hostname"] for n in log["config"]["nodes"]]
            excl = (log["config"].get("step2_dispatch") or {}).get("excluded_nodes")
            used = log["argv"][log["argv"].index("--config") + 1]
            runs_down = [x for x in log["runs"] if x["node"] == "downnode"]
            pulls_down = [c for c in calls if c.startswith("scp ")
                          and any(t.startswith("michael@downnode:") for t in c.split()[1:-1])]
            rows = result_rows(r)
            sv = r / "survivors_with_scores.json"
            jobs = jobs_of(r) or []
            bound = bool(jobs) and all(
                CHUNK_ARG in j["args"] and j["args"][j["args"].index(CHUNK_ARG) + 1] == sha_f(r / j["chunk_file"])
                and PIN_ARG not in j["args"] for j in jobs)
            # [s85b] the aggregate (timestamps stripped) equals the clean run's, and the ssh/scp
            # calls to the nodes that were not dropped equal the clean run's (run path masked)
            svc = rcl / "survivors_with_scores.json"
            agg_same = sv.is_file() and svc.is_file() and \
                json.dumps(strip_ts(json.loads(sv.read_text())), sort_keys=True) == \
                json.dumps(strip_ts(json.loads(svc.read_text())), sort_keys=True)
            kept = lambda cs, run: [c.replace(str(run), "<R>") for c in cs if "downnode" not in c]  # noqa: E731
            calls_same = bool(kept(calls, r)) and kept(calls, r) == kept(callsc, rcl)
            clean_ok = (pc.returncode == 0 and logc["argv"][logc["argv"].index("--config") + 1] == "distributed_config.json"
                        and any(x["node"] == "downnode" and x["rc"] == 0 for x in logc["runs"]))
            # [s85b] exact s81b lines (finding 8): binding, the drop WARNING, the dispatch line, rows;
            # the clean run prints only binding and rows (nothing left out)
            want_lines = [s81b_bind_line(len(jobs)), S81B_DOWN_WARN, S81B_DOWN_DISPATCH, s81b_rows_line(r)]
            lines_ok = s81b_lines(p.stdout) == want_lines and \
                s81b_lines(pc.stdout) == [s81b_bind_line(len(jobs_of(rcl) or [])), s81b_rows_line(rcl)]
            ok = (p.returncode == 0 and used == DISPATCH_CFG and hosts == ["localhost", "stubnode"]
                  and excl == ["downnode"] and not runs_down and not pulls_down and bool(rows)
                  and "no jobs go to downnode" in p.stdout and lines_ok
                  and bound and sv.is_file() and clean_ok and agg_same and calls_same)
            out["G0.down_node_off_drops_node"] = (
                ok, f"rc {p.returncode}; --config {used}; nodes {hosts}; excluded {excl}; "
                    f"downnode runs {len(runs_down)} pulls {len(pulls_down)}; off jobs bound {bound}; "
                    f"clean run (every node copies) rc {pc.returncode} ok {clean_ok}; aggregate equal to the "
                    f"clean run's {agg_same}; calls to kept nodes equal {calls_same}; s81b lines exact {lines_ok}"
                    + ("" if lines_ok else f" {s81b_lines(p.stdout)} / clean {s81b_lines(pc.stdout)}")
                    + " (before s81b: downnode was assigned and retried on localhost)")
    return out


# ---------------------------------------------------------------- off identity (vs baseline)
def baseline_overrides(rev):
    ov = {}
    for f in CHANGED:
        p = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:{f}"], capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(f"git show {rev}:{f} failed: {p.stderr}")
        ov[f] = p.stdout
    return ov


def strip_ts(rows):
    for r in rows:
        (r.get("metadata") or {}).pop("timestamp", None)
    return rows


def s81b_strip(jobs, run):
    """[s81b] checked set-aside: an off job differs from the baseline only by the s81b chunk
    binding (--chunk-sha256 + the chunk_sha256 field, no pin). Checks the binding equals the
    job's chunk bytes, then removes it. Returns (jobs_without_binding, ok)."""
    ok = True
    out = []
    for j in jobs:
        j = dict(j)
        a = list(j.get("args") or [])
        want = sha_f(Path(run) / j["chunk_file"]) if j.get("chunk_file") else None
        if (len(a) >= 2 and a[-2] == CHUNK_ARG and len(str(a[-1])) == 64
                and a[-1] == want and j.get("chunk_sha256") == want):
            a = a[:-2]
        else:
            ok = False
        j.pop("chunk_sha256", None)
        j["args"] = a
        out.append(j)
    return out, ok


def s81b_lines_out(text):
    """[s81b] a stdout capture with the s81b marker lines removed (callers compare the removed
    lines with an exact expected list: s81b_lines)."""
    return "\n".join(l for l in text.splitlines() if "[s81b]" not in l)


def s81b_lines(text):
    """[s85b] the s81b lines s81b_lines_out removes, in order."""
    return [l for l in text.splitlines() if "[s81b]" in l]


def s81b_bind_line(n_jobs):
    """[s85b] generate_step3_scoring_jobs.py's off binding line, exact."""
    return f"  [s81b] off-mode binding: {n_jobs} jobs bound to their chunk sha256 (no Step 2 pin)"


def s81b_rows_line(run):
    """[s85b] the aggregate's off check line, exact; the seed count is read from the run's NPZ."""
    import numpy as np
    with np.load(Path(run) / "bidirectional_survivors_binary.npz") as z:
        n = int(z["seeds"].size)
    return f"  [s81b] scored rows equal the NPZ ({n} seeds)"


S81B_DOWN_WARN = ("WARNING: [s81b] chunk transfer to downnode failed (--step2-apply off); no jobs go to "
                  "downnode: ssh: connect to host downnode: No route to host")
S81B_DOWN_DISPATCH = "  [s81b] dispatch nodes: ['localhost', 'stubnode']; left out: ['downnode']"


def sc_off(C, ov=None, tag="off"):
    """G0.*: off, new code vs the baseline files: generator jobs + chunks equal the baseline's
    once the s81b chunk binding is set aside (checked); shell --dry-run jobs + chunks + stdout
    identical modulo the s81b line; worker rows identical (timestamp removed); aggregate output
    bytes identical and stdout identical modulo the s81b line, no sidecar."""
    out = {}
    rn = new_tree(C, f"{tag}_new", ov, "A")
    rb = new_tree(C, f"{tag}_base", C.base_ov, "A")
    pn, pb = run_gen(rn, "off"), run_gen(rb, "off")
    jn, jb = (rn / "scoring_jobs.json"), (rb / "scoring_jobs.json")
    if pn.returncode != 0 or not jn.is_file():
        bad = (False, f"new generator off rc {pn.returncode}: {(pn.stdout + pn.stderr).strip().splitlines()[-1:]}")
        return {k: bad for k in ("G0.gen_off_identical", "G0.worker_off_identical",
                                 "G0.aggregate_off_identical", "G0.shell_off_identical")}
    jn_data, ok_bind = s81b_strip(json.loads(jn.read_text()), rn)
    jb_data = json.loads(jb.read_text())
    same_jobs = (pn.returncode == 0 and pb.returncode == 0 and jb.is_file() and ok_bind
                 and json.dumps(jn_data, sort_keys=True).replace(str(rn), "<R>") ==
                 json.dumps(jb_data, sort_keys=True).replace(str(rb), "<R>")
                 and CHUNK_ARG not in jb.read_text())
    cn = {f.name: f.read_bytes() for f in (rn / "scoring_chunks").glob("*")}
    cb = {f.name: f.read_bytes() for f in (rb / "scoring_chunks").glob("*")}
    sout = s81b_lines_out(pn.stdout).replace(str(rn), "<R>") == \
        s81b_lines_out(pb.stdout).replace(str(rb), "<R>") \
        and s81b_lines(pn.stdout) == [s81b_bind_line(len(jn_data))] and s81b_lines(pb.stdout) == []
    out["G0.gen_off_identical"] = (same_jobs and cn == cb and bool(cn) and sout,
                                   f"rc {pn.returncode}/{pb.returncode}; jobs equal after the s81b set-aside "
                                   f"{same_jobs} (binding checked {ok_bind}); {len(cn)} chunks equal {cn == cb}; "
                                   f"stdout equal modulo the s81b line {sout}")
    # worker off
    stage(rn)
    stage(rb)
    wn, wb = run_jobs(rn, "off"), run_jobs(rb, "off")
    rows_n = strip_ts([row for x in wn if x[2].is_file() for row in json.loads(x[2].read_text())])
    rows_b = strip_ts([row for x in wb if x[2].is_file() for row in json.loads(x[2].read_text())])
    okw = bool(rows_n) and json.dumps(rows_n, sort_keys=True) == json.dumps(rows_b, sort_keys=True) \
        and not any(BINDING_KEY in (r.get("metadata") or {}) for r in rows_n)
    out["G0.worker_off_identical"] = (okw, f"rc new {[x[1].get('rc') for x in wn]} base {[x[1].get('rc') for x in wb]}; "
                                      f"{len(rows_n)} rows equal {okw}")
    # aggregate off: the same result bytes through both heredocs
    res = {x[2].name: x[2].read_bytes() for x in wn if x[2].is_file()}
    pgn, svn, scn = run_aggregate(rn, res, "off", "off")
    pgb, svb, scb = run_aggregate(rb, res, "base", "off")
    oka = pgn.returncode == 0 and pgb.returncode == 0 and svn is not None and svn == svb \
        and s81b_lines_out(pgn.stdout) == s81b_lines_out(pgb.stdout) \
        and s81b_lines(pgn.stdout) == [s81b_rows_line(rn)] and s81b_lines(pgb.stdout) == [] \
        and scn is None and not (rn / SIDECAR).exists()
    out["G0.aggregate_off_identical"] = (oka, f"rc {pgn.returncode}/{pgb.returncode}; output equal {svn == svb}; "
                                         f"stdout equal modulo the s81b line "
                                         f"{s81b_lines_out(pgn.stdout) == s81b_lines_out(pgb.stdout)}; "
                                         f"sidecar {scn is not None}")
    # shell dry-run off
    for r in (rn, rb):
        for n in ("scoring_jobs.json",):
            (r / n).unlink()
        shutil.rmtree(r / "scoring_chunks")
    sn, _ = run_shell(rn, "off", 0, dry=True)
    sb, _ = run_shell(rb, "off", 0, dry=True)
    jd_new, okd = s81b_strip(json.loads((rn / "scoring_jobs.json").read_text()), rn)
    jd_base = json.loads((rb / "scoring_jobs.json").read_text())
    eq = (sn.returncode == 0 and sb.returncode == 0 and okd
          and s81b_lines_out(sn.stdout).replace(str(rn), "<R>") ==
          s81b_lines_out(sb.stdout).replace(str(rb), "<R>")
          and s81b_lines(sn.stdout) == [s81b_bind_line(len(jd_new))] and s81b_lines(sb.stdout) == []
          and json.dumps(jd_new, sort_keys=True).replace(str(rn), "<R>") ==
          json.dumps(jd_base, sort_keys=True).replace(str(rb), "<R>")
          and {f.name: f.read_bytes() for f in (rn / "scoring_chunks").glob("*")} ==
          {f.name: f.read_bytes() for f in (rb / "scoring_chunks").glob("*")})
    out["G0.shell_off_identical"] = (sn.returncode == 0 and sb.returncode == 0 and eq,
                                     f"rc {sn.returncode}/{sb.returncode}; stdout + jobs + chunks equal after the "
                                     f"s81b set-aside {eq}")
    return out


# ================================================================ main
C_GLOBAL = None


def shm_listing():
    base = Path("/dev/shm/prng")
    if not base.exists():
        return "absent"
    return sorted(f"{p.relative_to(base)}:{p.stat().st_size}:{int(p.stat().st_mtime)}" for p in base.rglob("*"))


def main():
    global C_GLOBAL
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "logs" / "test_item4b_input_binding" / "run"))
    ap.add_argument("--baseline-rev", default=BASELINE_REV)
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
    status0 = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True).stdout
    shm0 = shm_listing()

    C = Ctx()
    C_GLOBAL = C
    C.T = out / "t"
    C.T.mkdir()
    C.fx = out / "fx"
    make_fixtures(C.fx)
    C.params = json.loads(FX_CONFIG.read_text())
    space = recording_space()
    C.pins = {g: make_pin(C.params, sha_f(C.fx / f"{g}.npz"), space, f"item4b_{g}") for g in ("A", "B")}
    C.base_ov = baseline_overrides(a.baseline_rev)
    gate("P0.baseline_is_pre_item4", all("--step2-apply" not in C.base_ov[f] for f in CHANGED),
         f"{a.baseline_rev}: {CHANGED} carry no --step2-apply")
    gate("P1.pins_equal_config_other_digest",
         C.pins["A"]["config_sha256"] == C.pins["B"]["config_sha256"] and C.pins["A"]["digest"] != C.pins["B"]["digest"],
         f"config_sha256 {C.pins['A']['config_sha256'][:12]} both; digests {C.pins['A']['digest'][:12]} / {C.pins['B']['digest'][:12]}")

    # ---------------- gates (real code)
    for k, v in sc_off(C).items():
        gate(k, *v)
    gate("G1.gen_binds", *sc_generator_binds(C))
    acc = sc_acceptance(C)
    for k, v in acc.items():
        gate(k, *v)
    if not hasattr(C, "agg_b"):
        gate("setup.acceptance_pass_chain", False, "no B aggregate; later gates cannot run")
    else:
        gate("G1.aggregate_refuses_extra_result", *sc_aggregate_extra(C))
        gate("G1.aggregate_refuses_wrong_seeds", *sc_aggregate_seeds(C))
        gate("G1.aggregate_refuses_partial", *sc_aggregate_partial(C))
        gate("G1.aggregate_refuses_stale_chunk0", *sc_aggregate_mixed_stale(C))
        gate("G2.step5_refuses_other_pin_same_config", *sc_step5_other_pin(C))
        gate("G2.step5_refuses_unbound_rows", *sc_step5_unbound(C))
    gate("G1.worker_refuses_half_bound", *sc_half_bound(C))
    for k, v in sc_transfer(C).items():
        gate(k, *v)
    for k, v in sc_down_node(C).items():
        gate(k, *v)
    for k, v in sc_b137_on(C).items():          # [B137]
        gate(k, *v)

    # ---------------- mutants
    W, G, S, U, M = ("full_scoring_worker.py", "generate_step3_scoring_jobs.py",
                     "run_step3_full_scoring.sh", "utils/step2_config.py",
                     "meta_prediction_optimizer_anti_overfit.py")
    MUT = [
        ("CM_gen_no_bind", G, "            bind_jobs(jobs, pinned.digest)\n", "            pass\n",
         "G1.gen_binds", lambda ov, t: sc_generator_binds(C, ov, t)),
        ("CM_gen_bind_off_too", G,
         "    if scorer_config_json is not None:\n        from utils.step2_config import Step2ConfigError, bind_jobs\n",
         "    if True:\n        from utils.step2_config import Step2ConfigError, bind_jobs\n",
         "G0.gen_off_identical", lambda ov, t: sc_off(C, ov, t)["G0.gen_off_identical"]),
        ("CM_worker_no_verify", W, "            verify_chunk_bytes(step2_chunk_bytes, step2_binding, args.seeds_file)\n",
         "            pass\n", "G1.stale_chunk_worker_refuses",
         lambda ov, t: sc_acceptance(C, ov, t, ("worker",))["G1.stale_chunk_worker_refuses"]),
        # [s85b] re-aimed: the on binding block made to run for an off job (it carries
        # --chunk-sha256 but no delivery) -> every off job refused, off rows change
        ("CM_worker_binding_ungated", W,
         "    step2_chunk_bytes = None\n    if step2_delivery is not None:\n",
         "    step2_chunk_bytes = None\n    if step2_delivery is not None or args.chunk_sha256 is not None:\n",
         "G0.worker_off_identical", lambda ov, t: sc_off(C, ov, t)["G0.worker_off_identical"]),
        # [s81b] the item-4 combined-condition seam is gone (the on arm and the off arm each
        # have their own block); the half-bound refusal now lives in check_off_chunk_arg
        ("CM_worker_binding_optional", U,
         "    if pin_digest is not None:\n", "    if False:\n",
         "G1.worker_refuses_half_bound", lambda ov, t: sc_half_bound(C, ov, t)),
        ("CM_worker_no_row_binding", W, "                r['metadata'][BINDING_KEY] = binding_record(step2_binding)\n",
         "                pass\n", "G2.rows_carry_pin_digest",
         lambda ov, t: sc_acceptance(C, ov, t, ("pass",))["G2.rows_carry_pin_digest"]),
        ("CM_shell_scp_swallowed", S,
         "        if ! scp -q scoring_chunks/*.json ${REMOTE_USER}@${NODE}:${REMOTE_BASE}/scoring_chunks/; then\n",
         "        if ! { scp -q scoring_chunks/*.json ${REMOTE_USER}@${NODE}:${REMOTE_BASE}/scoring_chunks/ || true; }; then\n",
         "G1.transfer_fail_drops_node", lambda ov, t: sc_transfer(C, ov, t, ("fail_on",))["G1.transfer_fail_drops_node"]),
        ("CM_shell_on_gate_everywhere", S, '    if [[ "$STEP2_APPLY" == "on" ]]; then\n        # [item 4b] on: a failed chunk transfer',
         '    if true; then\n        # [item 4b] on: a failed chunk transfer',
         "G0.transfer_fail_off_drops_node", lambda ov, t: sc_transfer(C, ov, t, ("fail_off",))["G0.transfer_fail_off_drops_node"]),
        ("CM_agg_no_check", S, 'if os.environ.get("STEP2_APPLY") == "on":\n    from utils.step2_config import Step2ConfigError, check_aggregate\n',
         'if False:\n    from utils.step2_config import Step2ConfigError, check_aggregate\n',
         "G1.aggregate_refuses_partial", lambda ov, t: sc_aggregate_partial(C, ov, t)),
        ("CM_agg_no_check_stale", S, 'if os.environ.get("STEP2_APPLY") == "on":\n    from utils.step2_config import Step2ConfigError, check_aggregate\n',
         'if False:\n    from utils.step2_config import Step2ConfigError, check_aggregate\n',
         "G1.aggregate_refuses_stale_results", lambda ov, t: sc_acceptance(C, ov, t, ("agg",))["G1.aggregate_refuses_stale_results"]),
        ("CM_agg_check_off_too", S, 'if os.environ.get("STEP2_APPLY") == "on":\n    from utils.step2_config import Step2ConfigError, check_aggregate\n',
         'if os.environ.get("STEP2_APPLY") in ("on", "off"):\n    from utils.step2_config import Step2ConfigError, check_aggregate\n',
         "G0.aggregate_off_identical", lambda ov, t: sc_off(C, ov, t)["G0.aggregate_off_identical"]),
        ("CM_agg_no_row_binding", U, "            if rec != want_rec:\n", "            if False:\n",
         "G1.aggregate_refuses_stale_chunk0", lambda ov, t: sc_aggregate_mixed_stale(C, ov, t)),
        ("CM_agg_missing_ok", U, "        if not rf.is_file():\n            raise",
         "        if not rf.is_file():\n            continue\n            raise",
         "G1.aggregate_refuses_partial", lambda ov, t: sc_aggregate_partial(C, ov, t)),
        ("CM_agg_extra_ok", U, "    if extra:\n        raise", "    if False:\n        raise",
         "G1.aggregate_refuses_extra_result", lambda ov, t: sc_aggregate_extra(C, ov, t)),
        ("CM_agg_no_seed_check", U, "        if got_seeds != want_seeds:\n", "        if False:\n",
         "G1.aggregate_refuses_wrong_seeds", lambda ov, t: sc_aggregate_seeds(C, ov, t)),
        ("CM_agg_sidecar_no_pin", S, "    _step2_summary[\"config_sha256\"] = _cs[0] if len(_cs) == 1 else _cs\n",
         "    _step2_summary[\"config_sha256\"] = _cs[0] if len(_cs) == 1 else _cs\n    _step2_summary.pop(\"pin_digest\")\n",
         "G2.aggregate_carries_pin_digest",
         lambda ov, t: sc_acceptance(C, ov, t, ("pass",))["G2.aggregate_carries_pin_digest"]),
        ("CM_s5_no_pin_check", M, "        bound = check_row_bindings(iter_rows(survivors_path), pinned.digest)\n",
         "        bound = {'rows': n, 'chunks': 2}\n", "G2.step5_refuses_other_pin_same_config",
         lambda ov, t: sc_step5_other_pin(C, ov, t)),
        ("CM_s5_no_pin_check_stale", M, "        bound = check_row_bindings(iter_rows(survivors_path), pinned.digest)\n",
         "        bound = {'rows': n, 'chunks': 2}\n", "G1.step5_refuses_stale_aggregate",
         lambda ov, t: sc_acceptance(C, ov, t, ("s5",))["G1.step5_refuses_stale_aggregate"]),
        ("CM_s5_binding_any_pin", U, "        if pd != expect_pin_digest or not _is_hex64(ch):\n",
         "        if not _is_hex64(ch):\n", "G2.step5_refuses_other_pin_same_config",
         lambda ov, t: sc_step5_other_pin(C, ov, t)),
        ("CM_s5_unbound_ok", U, "        if pd != expect_pin_digest or not _is_hex64(ch):\n",
         "        if rec is not None and pd != expect_pin_digest:\n", "G2.step5_refuses_unbound_rows",
         lambda ov, t: sc_step5_unbound(C, ov, t)),
        ("CM_s5_record_no_pin", M, '    rec["rows_pin_digest"] = pinned.digest', "    pass  # ",
         "G2.step5_record_carries_pin_digest",
         lambda ov, t: sc_acceptance(C, ov, t, ("pass",))["G2.step5_record_carries_pin_digest"]),
        # ---- fix 1 (attack B-1): one down node under on
        ("CM_fix_down_stops_all", S,
         '            echo "WARNING: [item 4b] chunk transfer to $NODE failed (--step2-apply on); no jobs go to $NODE"\n            STEP2_DOWN_NODES="$STEP2_DOWN_NODES $NODE"\n            continue\n',
         '            echo "WARNING: [item 4b] chunk transfer to $NODE failed (--step2-apply on); no jobs go to $NODE"\n            exit 3\n',
         "G1.down_node_run_completes",
         lambda ov, t: sc_down_node(C, ov, t, ("on",))["G1.down_node_run_completes"]),
        ("CM_fix_dispatch_full_config", S,
         'if [[ "$STEP2_APPLY" == "on" ]]; then\n    "$PYTHON_LOCAL" scripts_coordinator.py --jobs-file scoring_jobs.json --config "$STEP2_DISPATCH_CONFIG"\n',
         'if [[ "$STEP2_APPLY" == "on" ]]; then\n    "$PYTHON_LOCAL" scripts_coordinator.py --jobs-file scoring_jobs.json --config distributed_config.json\n',
         "G1.down_node_gets_no_jobs", lambda ov, t: sc_down_node(C, ov, t, ("on",))["G1.down_node_gets_no_jobs"]),
        ("CM_fix_down_kept", S,
         '            echo "WARNING: [item 4b] chunk transfer to $NODE failed (--step2-apply on); no jobs go to $NODE"\n            STEP2_DOWN_NODES="$STEP2_DOWN_NODES $NODE"\n',
         '            echo "WARNING: [item 4b] chunk transfer to $NODE failed (--step2-apply on); no jobs go to $NODE"\n            STEP2_GOOD_NODES="$STEP2_GOOD_NODES $NODE"\n',
         "G1.down_node_gets_no_jobs", lambda ov, t: sc_down_node(C, ov, t, ("on",))["G1.down_node_gets_no_jobs"]),
        ("CM_fix_filter_drops_good", S,
         'if n["hostname"] == "localhost" or (n["hostname"] in good and n["hostname"] not in down)]',
         'if n["hostname"] == "localhost"]',
         "G1.down_node_gets_no_jobs", lambda ov, t: sc_down_node(C, ov, t, ("on",))["G1.down_node_gets_no_jobs"]),
        ("CM_fix_pull_all", S, '    PULL_NODES="$STEP2_GOOD_NODES"\n', '    PULL_NODES="$REMOTE_NODES"\n',
         "G1.down_node_gets_no_jobs", lambda ov, t: sc_down_node(C, ov, t, ("on",))["G1.down_node_gets_no_jobs"]),
        ("CM_fix_gen_no_bind", G, "            bind_jobs(jobs, pinned.digest)\n", "            pass\n",
         "G1.rerouted_jobs_verified", lambda ov, t: sc_down_node(C, ov, t, ("on",))["G1.rerouted_jobs_verified"]),
        ("CM_fix_worker_no_verify", W, "            verify_chunk_bytes(step2_chunk_bytes, step2_binding, args.seeds_file)\n",
         "            pass\n", "G1.reroute_target_stale_refused",
         lambda ov, t: sc_down_node(C, ov, t, ("stale",))["G1.reroute_target_stale_refused"]),
        # [s81b] off now shares the dispatch/pull mechanism with on by design; the guarded
        # seams are the off branches themselves
        # [s85b] re-aimed: the on dispatch branch ungated -> an off run with no failed copy is
        # sent to a dispatch config that was never written (caught by the clean off reference run)
        ("CM_fix_dispatch_ungated", S,
         'if [[ "$STEP2_APPLY" == "on" ]]; then\n    "$PYTHON_LOCAL" scripts_coordinator.py --jobs-file scoring_jobs.json --config "$STEP2_DISPATCH_CONFIG"\n',
         'if true; then\n    "$PYTHON_LOCAL" scripts_coordinator.py --jobs-file scoring_jobs.json --config "$STEP2_DISPATCH_CONFIG"\n',
         "G0.down_node_off_drops_node", lambda ov, t: sc_down_node(C, ov, t, ("off",))["G0.down_node_off_drops_node"]),
        # [s85b] CM_fix_pull_ungated is not re-aimed: under off, s81b sets STEP2_GOOD_NODES to the
        # nodes that took the chunks, so "pull from STEP2_GOOD_NODES" equals the off filter whenever
        # no ramdisk copy failed -- an equivalent mutant in this fixture (see READY_S85B)
        ("CM_fix_dispatch_off_ignored", S,
         'elif [[ -f "$STEP2_DISPATCH_CONFIG" ]]; then\n', 'elif false; then\n',
         "G0.down_node_off_drops_node", lambda ov, t: sc_down_node(C, ov, t, ("off",))["G0.down_node_off_drops_node"]),
        ("CM_fix_pull_off_all", S,
         '        [[ " $_RAMDISK_DOWN_NODES " == *" $N "* || " $STEP2_DOWN_NODES " == *" $N "* ]] || echo "$N"\n',
         '        [[ " $_RAMDISK_DOWN_NODES " == *" $N "* ]] || echo "$N"\n',
         "G0.down_node_off_drops_node", lambda ov, t: sc_down_node(C, ov, t, ("off",))["G0.down_node_off_drops_node"]),
        ("CM_fix_off_scp_swallowed", S,
         '        if ! _S81B_ERR=$(scp -q scoring_chunks/*.json ${REMOTE_USER}@${NODE}:${REMOTE_BASE}/scoring_chunks/ 2>&1); then\n',
         '        if false; then\n',
         "G0.down_node_off_drops_node", lambda ov, t: sc_down_node(C, ov, t, ("off",))["G0.down_node_off_drops_node"]),
        # [B137] on: the discarded rig's job is not re-scored
        ("CM_b137_on_no_rescore", S,
         '        "$PYTHON_LOCAL" scripts_coordinator.py --jobs-file scoring_jobs.json --continue-manifest "$B137_MANIFEST" \\\n',
         '        true \\\n',
         "G1.b137_on_rescored", lambda ov, t: sc_b137_on(C, ov, t)["G1.b137_on_rescored"]),
    ]
    if not a.only_gates and hasattr(C, "agg_b"):
        for i, (mid, rel, old, new, target, fn) in enumerate(MUT):
            ov = mutate(C, rel, old, new)
            if ov is None:
                MUTANTS.append({"mutant": mid, "target": target, "status": "PENDING (old text not found once)"})
                gate(f"M.{mid}", False, f"PENDING: old text not found exactly once in {rel}")
                continue
            try:
                ok, det = fn(ov, f"m{i:02d}_{mid}")
            except Exception as e:                            # noqa: BLE001
                ok, det = False, f"scenario raised {type(e).__name__}: {e}"
            killed = not ok
            MUTANTS.append({"mutant": mid, "file": rel, "target": target, "killed": killed, "detail": det[:300]})
            gate(f"M.{mid} -> {target}", killed, f"{'KILLED' if killed else 'SURVIVED'}: {det}")

    status1 = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True).stdout
    gate("Z.worktree_unchanged", status0 == status1, "git status --porcelain equal before/after")
    shm1 = shm_listing()
    gate("Z.dev_shm_prng_unchanged", shm0 == shm1, f"/dev/shm/prng listing before == after ({len(shm0) if isinstance(shm0, list) else shm0})")
    npy = [str(p) for p in (REPO / "data").rglob("*.py")] if (REPO / "data").exists() else []
    gate("Z.no_py_under_data", not npy, f"{len(npy)} .py under data/")

    n_ok = sum(r["ok"] for r in RESULTS)
    gates = [r for r in RESULTS if not r["gate"].startswith("M.")]
    kills = [m for m in MUTANTS if m.get("killed")]
    summary = {"gates_pass": sum(r["ok"] for r in gates), "gates": len(gates),
               "mutants_killed": len(kills), "mutants": len(MUTANTS), "seconds": round(time.time() - t0)}
    (out / "results.json").write_text(json.dumps({"summary": summary, "results": RESULTS, "mutants": MUTANTS}, indent=1))
    print(f"SUMMARY gates {summary['gates_pass']}/{summary['gates']} mutants {summary['mutants_killed']}/{summary['mutants']} "
          f"in {summary['seconds']} s", flush=True)
    if not a.keep:
        shutil.rmtree(C.T, ignore_errors=True)
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--_runner":
        runner_main(sys.argv[2])
        sys.exit(0)
    sys.exit(main())
