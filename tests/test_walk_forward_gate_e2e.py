"""Item 7 Lane 1: one REAL gate try end to end on a small synthetic CPU fixture (task s99f).

scripts/walk_forward_gate.py --test (real agents/walk_forward_gate.py declare_try + run_try)
  -> the real U1 driver (scripts/diagnostics/e2e_walk_forward.py) with --arms-file (the gate's
     tfm.gate.arms_file.v1 body) and --gate-declaration, the real gate hooks (D13), the real
     reservation and horizon modules, Steps 3/5 and the vote on CPU
  -> the real grader per (arm, origin) in counted mode
  -> aggregate, gate_result.json, TRY_ENDED in the journal.

Nothing is stubbed: E2E_WF_GATE_HOOKS, E2E_WF_MUTANT and E2E_SHIM_MUTANT are removed from the
environment. The only test doubles are the synthetic data (dates in 2001, no real draw) and the
Step 2 route's scorer worker (tests/fixtures/wf_gate/u4/u4_fixtures.py FAKE_WORKER, same argv and
result path as scorer_trial_worker.py), as in tests/test_step2_provenance.py.

The run happens in a scratch tree under <repo>/data/wf_gate/ (ignored): agents/, utils/, scripts/
and configs/ are real copies, so every module that derives the repo root from its own file
(agents/walk_forward_gate.py REPO, utils/gate_reservation.py REPO_ROOT, the driver's WT) finds the
scratch tree and its configs/walk_forward_gate.json (this test's gate config); the rest of the
top level is symlinked. The gate state root is an absolute folder in that tree (not under /tmp,
which walk_forward_gate_io refuses). The scratch tree is removed when the test passes and kept
for evidence when it fails.

Yardstick: this checks that the instrument runs and records; the verdict on synthetic data says
nothing about TFM's hit rate. Run time: several minutes on CPU.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DIAG = REPO / "scripts" / "diagnostics"
COPIED = ("agents", "utils", "scripts", "configs")
SKIPPED = {"data", ".git", "logs", "gate_state", ".proof", ".runs", "__pycache__"} | set(COPIED)
SLICE_A, SLICE_B = (220, 300), (300, 360)       # fixture: 360 rows, 2 per date; edges on a date change
TRAIN_END_FOR_STEP2 = 180                       # the Step 2 route's train/holdout, all before A


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _tree(root: Path) -> Path:
    root.mkdir(parents=True)
    for e in REPO.iterdir():
        if e.name in SKIPPED:
            continue
        os.symlink(e, root / e.name)
    for d in COPIED:
        shutil.copytree(REPO / d, root / d, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
    (root / "data").mkdir()
    # its own (empty) git repository: walk_forward_gate_io.gate_paths refuses a state root inside
    # the main tree of the repository that holds the tree (STATE_ROOT_REFUSED), and this scratch
    # tree sits inside <repo>/data; with its own repository the scratch tree is its own main tree
    subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True)
    return root


def _env():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    for k in ("E2E_WF_GATE_HOOKS", "E2E_WF_MUTANT", "E2E_SHIM_MUTANT", "E2E_WF_STUB_RESERVATION",
              "E2E_WF_STUB_HORIZON", "WF_GATE_HOOK_CONTEXT"):
        env.pop(k, None)
    return env


# ===================================================================== fast driver checks
# Each runs the U1 driver in-process (--plan-only / --check-only: nothing past the plan runs) on
# a 200-row synthetic dataset (dates in 2001) that this test's own reservation config reserves,
# so offsets are valid and every range is checked. Slices: A [80, 120) active, B [120, 160) sealed.
SYN_A, SYN_B, SYN_N = (80, 120), (120, 160), 200


@pytest.fixture
def drv(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "tests" / "fixtures" / "wf_gate" / "u4"))
    import u4_fixtures as u4
    import utils.gate_reservation as gr
    wf = _load(DIAG / "e2e_walk_forward.py", "e2e_walk_forward_fast")
    rows = u4.make_rows(SYN_N)
    ds = tmp_path / "daily3.json"
    dsha = u4.write_rows(ds, rows)
    cfg = u4.make_config(tmp_path / "walk_forward_gate.json", rows, dsha,
                         u4.default_slices(SYN_A, SYN_B), state_root=tmp_path / "gate_state")
    monkeypatch.setattr(gr, "default_config_path", lambda: cfg)
    gr._BINDING_CACHE.clear()
    for k in ("E2E_WF_GATE_HOOKS", "E2E_WF_MUTANT", "E2E_SHIM_MUTANT", "E2E_WF_STUB_RESERVATION",
              "E2E_WF_STUB_HORIZON", "WF_GATE_HOOK_CONTEXT"):
        monkeypatch.delenv(k, raising=False)
    npz = tmp_path / "fake.npz"
    npz.write_bytes(b"not read before the plan")
    out = REPO / "data" / f"wf_fast_{tmp_path.name}_{os.getpid()}"
    vote, grader = DIAG / "e2e_vote_harness.py", DIAG / "e2e_grader.py"

    def argv(start, end, *extra, out_dir=None):
        return ["--dataset", str(ds), "--dataset-sha256", dsha, "--npz", str(npz),
                "--generation-digest", sha(npz), "--sieve-window-end-index", "20",
                "--min-train-draws", "30", "--label-draws", "20", "--range-start", str(start),
                "--range-end", str(end), "--blocks", "2", "--origins", "all",
                "--grade-sessions", "pooled", "--pool-sizes", "20", "--families", "lightgbm",
                "--step5-cuda", "hidden", "--vote-harness", str(vote), "--vote-harness-sha256", sha(vote),
                "--vote-config-sha256", sha(REPO / "prediction_generator_config.json"),
                "--grader", str(grader), "--grader-sha256", sha(grader),
                "--out-dir", str(out_dir or out)] + list(extra)

    yield {"wf": wf, "argv": argv, "out": out, "tmp": tmp_path, "rows": rows, "ds": ds, "sha": dsha,
           "u4": u4}
    shutil.rmtree(out, ignore_errors=True)


def _main(wf, argv, capsys):
    rc = wf.main(argv)
    cap = capsys.readouterr()
    return rc, cap.out + cap.err


def test_L3_plan_only_frame_over_active_slice_refused(drv, capsys):
    """L-3: a development (plan-only, no --arms-file) frame whose grade blocks lie in active A
    refuses before anything is planned or written; a sealed-B frame refuses too; the control
    frame before A plans (non-vacuity)."""
    rc, txt = _main(drv["wf"], drv["argv"](*SYN_A, "--plan-only"), capsys)
    assert rc == 2 and "ACTIVE_SLICE_OUTSIDE_TRY" in txt and "wf_frame" in txt, txt[-600:]
    assert not drv["out"].exists()
    rc, txt = _main(drv["wf"], drv["argv"](*SYN_B, "--plan-only"), capsys)   # its train runs through A
    assert rc == 2 and ("RESERVATION_OVERLAP" in txt or "ACTIVE_SLICE_OUTSIDE_TRY" in txt), txt[-600:]
    assert not drv["out"].exists()
    # control: [60, 80) lies before A; every origin's train and labels end before A too
    rc, txt = _main(drv["wf"], drv["argv"](60, 80, "--plan-only"), capsys)
    assert rc == 0 and (drv["out"] / "run_record.json").is_file(), txt[-600:]
    rec = json.loads((drv["out"] / "run_record.json").read_text())
    assert "arms" not in rec and "reservation" not in json.dumps(rec["frame"]), "G01: nothing new recorded"


def test_L3_label_window_reaching_into_active_slice_refused(drv, capsys):
    """L-3: a frame whose grade blocks lie after A but whose train/labels reach into A refuses."""
    rc, txt = _main(drv["wf"], drv["argv"](160, 200, "--plan-only"), capsys)
    assert rc == 2 and ("ACTIVE_SLICE_OUTSIDE_TRY" in txt or "RESERVATION_OVERLAP" in txt), txt[-600:]
    assert not drv["out"].exists()


# The U1 READY §C signatures exactly (no extra keyword: a driver that passes one fails with
# TypeError -> "reservation check refused"). The gate try reaches the hook the way the real
# agents/walk_forward_gate.py check_reservation gets it: from WF_GATE_HOOK_CONTEXT, which only the
# gate's run_try sets for its own wf child; the hook returns it in its record.
RECORDING_HOOKS = """
import json, os
def check_reservation(dataset_path, dataset_sha256, ranges, purpose):
    ctx = json.loads(os.environ.get("WF_GATE_HOOK_CONTEXT") or "{}")
    with open(os.environ["WF_FAST_HOOK_LOG"], "a") as f:
        f.write(json.dumps({"fn": "check_reservation", "purpose": purpose, "gate_try": ctx.get("gate_try"),
                            "ranges": ranges}) + "\\n")
    return {"recorded": True, "gate_try": ctx.get("gate_try")}
def search_input_horizon(npz_path, generation_digest, dataset_sha256):
    with open(os.environ["WF_FAST_HOOK_LOG"], "a") as f:
        f.write(json.dumps({"fn": "search_input_horizon", "dataset_sha256": dataset_sha256}) + "\\n")
    return 0
"""


def _gate_try_setup(drv, monkeypatch, span=SYN_A):
    """A gate declaration at <state>/tries/A/1/declaration.json and the gate's arms file
    (tfm.gate.arms_file.v1, agents/walk_forward_gate.py _arms_file), both arms Step 2 off."""
    t = drv["tmp"]
    dd = t / "gate_state" / "tries" / "A" / "1"
    dd.mkdir(parents=True)
    dp = dd / "declaration.json"
    dp.write_text(json.dumps({"schema": "tfm.gate.declaration.v1", "slice": "A", "try_index": 1,
                              "span": list(span), "abstention": {"allow_abstention": False}},
                             sort_keys=True))
    arms = t / "arms_gate.json"
    arms.write_text(json.dumps({"schema": "tfm.gate.arms_file.v1", "case": "S",
                                "gate_declaration_sha256": sha(dp), "device": "cpu", "primary_k": 20,
                                "arms": [{"arm_id": "incumbent", "role": "incumbent",
                                          "settings": {"step2_apply": "off", "step2_config": None}},
                                         {"arm_id": "challenger", "role": "challenger",
                                          "settings": {"step2_apply": "off", "step2_config": None}}],
                                "retrain_arms": None}))
    hooks = t / "recording_hooks.py"
    hooks.write_text(RECORDING_HOOKS)
    log = t / "hooks.jsonl"
    monkeypatch.setenv("E2E_WF_GATE_HOOKS", str(hooks))
    monkeypatch.setenv("WF_FAST_HOOK_LOG", str(log))
    return dp, arms, log


def _gate_ctx(monkeypatch, dp, **over):
    gt = {"slice": "A", "try_index": 1, "declaration_sha256": sha(dp)}
    gt.update(over)
    monkeypatch.setenv("WF_GATE_HOOK_CONTEXT", json.dumps({"config_path": "x", "gate_try": gt}))
    return gt


def test_R6_hooks_called_with_wf_arms_and_the_gate_try(drv, capsys, monkeypatch):
    """R-6 (driver side): inside a gate try the reservation hook is called with purpose wf_arms
    (U1 READY §C signature) and checks under the gate's try (from the gate's hook context); the
    driver requires the hook's record to name exactly its --gate-declaration's {slice, try_index,
    declaration_sha256}. A --check-only run writes nothing."""
    dp, arms, log = _gate_try_setup(drv, monkeypatch)
    gt = _gate_ctx(monkeypatch, dp)
    argv = drv["argv"](*SYN_A, "--arms-file", str(arms), "--gate-declaration", str(dp),
                       "--arms-distinct-k-rule", "raw_pool_size", "--gate-primary-k", "20", "--check-only")
    rc, txt = _main(drv["wf"], argv, capsys)
    assert rc == 0 and "PREFLIGHT OK" in txt, txt[-800:]
    calls = [json.loads(x) for x in log.read_text().splitlines()]
    cr = [c for c in calls if c["fn"] == "check_reservation"]
    assert len(cr) == 1 and cr[0]["purpose"] == "wf_arms" and cr[0]["gate_try"] == gt
    assert [r["grade"] for r in cr[0]["ranges"]] == [[80, 100], [100, 120]]
    assert [c["dataset_sha256"] for c in calls if c["fn"] == "search_input_horizon"] == [drv["sha"]]
    assert not drv["out"].exists()
    # the hook checked under no try (a hand-run wf: no gate context) -> refused
    monkeypatch.delenv("WF_GATE_HOOK_CONTEXT")
    rc, txt = _main(drv["wf"], argv, capsys)
    assert rc == 2 and "not this run's --gate-declaration" in txt, txt[-600:]
    # the hook checked under another try's declaration -> refused
    _gate_ctx(monkeypatch, dp, declaration_sha256="0" * 64)
    rc, txt = _main(drv["wf"], argv, capsys)
    assert rc == 2 and "not this run's --gate-declaration" in txt, txt[-600:]
    assert not drv["out"].exists()


def test_R6_outside_a_gate_try_the_hook_gets_gate_try_none(drv, capsys, monkeypatch):
    """R-6: a two-arm run without --gate-declaration checks under no gate try (the hook record's
    gate_try is None) and still meets the direct wf_frame check, so a frame over A refuses
    ACTIVE_SLICE_OUTSIDE_TRY."""
    dp, arms, log = _gate_try_setup(drv, monkeypatch)
    wf_arms = drv["tmp"] / "arms_wf.json"
    wf_arms.write_text(json.dumps({"schema": "tfm.wf_arms.v1", "declaration": {"path": str(dp), "sha256": sha(dp)},
                                   "device": "cpu", "primary_k": 20, "distinct_k_rule": "raw_pool_size",
                                   "abstention": {"allow": False},
                                   "arms": [{"name": "incumbent", "k": 20, "step2_apply": "off"},
                                            {"name": "challenger", "k": 20, "step2_apply": "off"}]}))
    rc, txt = _main(drv["wf"], drv["argv"](*SYN_A, "--arms-file", str(wf_arms), "--gate-primary-k", "20",
                                           "--check-only"), capsys)
    assert rc == 2 and "ACTIVE_SLICE_OUTSIDE_TRY" in txt, txt[-600:]
    rc, txt = _main(drv["wf"], drv["argv"](60, 80, "--arms-file", str(wf_arms), "--gate-primary-k", "20",
                                           "--check-only"), capsys)
    assert rc == 0, txt[-800:]
    cr = [json.loads(x) for x in log.read_text().splitlines() if '"check_reservation"' in x]
    assert cr and cr[-1]["purpose"] == "wf_arms" and cr[-1]["gate_try"] is None
    # a hook record naming a gate try in a run without --gate-declaration refuses
    _gate_ctx(monkeypatch, dp)
    rc, txt = _main(drv["wf"], drv["argv"](60, 80, "--arms-file", str(wf_arms), "--gate-primary-k", "20",
                                           "--check-only"), capsys)
    assert rc == 2 and "has no --gate-declaration" in txt, txt[-600:]


def test_gate_try_frame_must_tile_the_declared_span(drv, capsys, monkeypatch):
    """A gate try's grade blocks must tile its declared span exactly."""
    dp, arms, log = _gate_try_setup(drv, monkeypatch, span=(80, 110))
    rc, txt = _main(drv["wf"], drv["argv"](*SYN_A, "--arms-file", str(arms), "--gate-declaration", str(dp),
                                           "--arms-distinct-k-rule", "raw_pool_size", "--gate-primary-k", "20",
                                           "--check-only"), capsys)
    assert rc == 2 and "do not tile the declared span" in txt, txt[-600:]


def test_L4_gate_try_holdout_file_ends_at_the_span_end():
    """L-4 (static half; the e2e test below checks the written files): the per-origin split
    writes holdout_history up to hold_end, which is the origin b_i (the label block's end) inside
    a gate try ([s104a owner R12]; it was the declared span end) and the dataset end otherwise,
    and the builder is told that end (--holdout-end-index)."""
    src = (DIAG / "e2e_walk_forward.py").read_text()
    assert "write_json(hop, draws[cut:])" not in src
    assert "write_json(hop, draws[cut:hold_end])" in src
    assert 'hold_end = label_end if GT else len(draws)' in src          # [s104a owner R12]
    assert '"--holdout-end-index", str(hold_end)' in src


def test_gate_step2_blob_shapes(drv):
    """The gate's settings value step2_config, in every shape the gate and U3 write: the gate's own
    {config_sha256, pin_sha256}; U3's bare config sha or {config_sha256, pin_sha256: null}, whose
    pin then comes from the declaration's step2.blobs only when it names the same config."""
    wf = drv["wf"]
    c, p, o = "c" * 64, "d" * 64, "e" * 64
    G = {"content": {"step2": {"blobs": {"config": c, "pin": p}}}}
    assert wf.gate_step2_blobs(G, "challenger", {"config_sha256": c, "pin_sha256": p}) == (c, p)
    assert wf.gate_step2_blobs(G, "challenger", {"config_sha256": o, "pin_sha256": p}) == (o, p)
    assert wf.gate_step2_blobs(G, "challenger", c) == (c, p)
    assert wf.gate_step2_blobs(G, "challenger", {"config_sha256": c, "pin_sha256": None}) == (c, p)
    for bad in (o, {"config_sha256": o}, {"config_sha256": c, "pin_sha256": p, "x": 1}, "nope", None, 5):
        with pytest.raises(wf.Refused):
            wf.gate_step2_blobs(G, "challenger", bad)


def test_gate_wf_argv_pins_span_primary_k_distinct_rule_and_date_cut():
    """The gate's wf argv: base_args, then --range-start/--range-end = the try's span,
    --gate-primary-k = primary_k, --arms-distinct-k-rule exact (plan v3 :275; the aggregate refuses
    distinct k != primary_k) and --block-cut date; a differing base_args value refuses
    GEOMETRY_REFUSED (before any journal line: declare_try builds this argv)."""
    sys.path.insert(0, str(REPO))
    from agents import walk_forward_gate as G
    cfg = {"wf": {"driver": "scripts/diagnostics/e2e_walk_forward.py", "python": "py",
                  "base_args": ["--block-length", "600"], "arms_file_flag": "--arms-file",
                  "declaration_flag": "--gate-declaration"}, "primary_k": 100}
    argv = G._wf_argv(cfg, Path("/a.json"), Path("/o"), Path("/d.json"), span=[4402, 9428])
    tail = argv[argv.index("--gate-declaration") + 2:]
    assert tail == ["--range-start", "4402", "--range-end", "9428", "--gate-primary-k", "100",
                    "--arms-distinct-k-rule", "exact", "--block-cut", "date"], tail
    for flag, val in (("--range-start", "4400"), ("--range-end", "end"), ("--gate-primary-k", "20"),
                      ("--arms-distinct-k-rule", "raw_pool_size")):
        cfg["wf"]["base_args"] = ["--block-length", "600", flag, val]
        with pytest.raises(G.GateError) as ei:
            G._wf_argv(cfg, Path("/a.json"), Path("/o"), Path("/d.json"), span=[4402, 9428])
        assert "GEOMETRY_REFUSED" in str(ei.value), ei.value
    cfg["wf"]["base_args"] = ["--block-length", "600", "--range-start", "4402", "--range-end", "9428"]
    G._wf_argv(cfg, Path("/a.json"), Path("/o"), Path("/d.json"), span=[4402, 9428])     # same value: fine


def test_committed_geometry_gives_eight_origins_on_a():
    """The committed wf.base_args geometry (PLAN_ITEM7_v3 :126 "Block length default 600 ... slice
    A has 8 origins at that length"; :446 "8 origins of about 628 draws on A") on a dataset with
    the real shape (two sessions a date, rows enough for A): 8 origins tiling A."""
    sys.path.insert(0, str(REPO))
    from agents import walk_forward_gate as G
    cfg = G.load_gate_config(REPO / "configs" / "walk_forward_gate.json")
    a = cfg["slices"]["A"]
    import datetime as dt
    keys = [((dt.date(2000, 1, 1) + dt.timedelta(days=i // 2)).isoformat(), ("evening", "midday")[i % 2])
            for i in range(a["end"] + 10)]
    g = G.planned_geometry(cfg, [a["start"], a["end"]], keys)
    assert len(g["block_lengths"]) == 8 and sum(g["block_lengths"]) == a["end"] - a["start"], g
    assert all(620 <= b <= 640 for b in g["block_lengths"]), g


# ======================================================================= one real gate try
def test_real_gate_try_end_to_end():
    stamp = f"e2e_test_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    work = REPO / "data" / "wf_gate" / stamp
    T = _tree(work / "tree")
    sys.path.insert(0, str(REPO / "tests" / "fixtures" / "wf_gate" / "u4"))
    import u4_fixtures as u4

    # ---- synthetic data, survivor generation, Step 2 proposal -------------------------
    st3 = _load(DIAG / "e2e_step3_selftest.py", "e2e_step3_selftest_e2e")
    fx = st3.make_fixture(work / "fx", rows=80, n_train=200, n_hold=160)
    rows = json.loads(Path(fx["dataset"]).read_text())
    assert len(rows) == SLICE_B[1]
    sessions = sorted({r["session"] for r in rows})
    run = u4.make_run(work / "gen_run", rows)
    gdir = u4.add_generation(run, "e2e_gen", npz_bytes=Path(fx["npz"]).read_bytes(),
                             search_space=u4.pinned_space(0, 20, sessions),
                             dataset_sha=sha(fx["dataset"]))
    npz = gdir / "bidirectional_survivors_binary.npz"
    draws = [r["draw"] for r in rows]
    (work / "s2_train.json").write_text(json.dumps(draws[:TRAIN_END_FOR_STEP2]))
    (work / "s2_hold.json").write_text(json.dumps(draws[TRAIN_END_FOR_STEP2:SLICE_A[0]]))
    worker = u4.write_fake_worker(work / "fake_worker.py")
    s2 = work / "step2_route"
    p = subprocess.run([sys.executable, str(T / "scripts" / "diagnostics" / "e2e_step2_local.py"),
                        "--npz", str(npz), "--train-history", str(work / "s2_train.json"),
                        "--holdout-history", str(work / "s2_hold.json"), "--generation-dir", str(gdir),
                        "--dataset", str(fx["dataset"]), "--run-dir", str(s2), "--trials", "4",
                        "--jobs", "2", "--worker", str(worker)],
                       capture_output=True, text=True, timeout=600, env=_env())
    assert p.returncode == 0, f"Step 2 route: {p.stderr[-800:]}"

    # ---- the gate config: every value a config value (this test's) ---------------------
    cfg = json.loads((REPO / "configs" / "walk_forward_gate.json").read_text())
    C = T / "scripts" / "diagnostics"
    vote, grader = C / "e2e_vote_harness.py", C / "e2e_grader.py"
    base_args = ["--dataset", str(fx["dataset"]), "--dataset-sha256", sha(fx["dataset"]),
                 "--npz", str(npz), "--generation-digest", sha(npz), "--scorer-config", str(fx["config"]),
                 "--sieve-window-end-index", "20", "--min-train-draws", "100", "--label-draws", "40",
                 "--range-start", str(SLICE_A[0]), "--range-end", str(SLICE_A[1]), "--blocks", "2",
                 "--origins", "all", "--grade-sessions", "pooled", "--model-choice", "cv",
                 "--pool-sizes", "1,20", "--families", "lightgbm", "--trials", "2", "--k-folds", "3",
                 "--step5-cuda", "hidden", "--step3-workers", "2", "--step3-chunk-size", "40",
                 "--vote-harness", str(vote), "--vote-harness-sha256", sha(vote),
                 "--vote-config-sha256", sha(T / "prediction_generator_config.json"),
                 "--grader", str(grader), "--grader-sha256", sha(grader), "--vote-workers", "2",
                 "--grader-workers", "2", "--control-reps", "50", "--gate-primary-k", "1",
                 "--arms-distinct-k-rule", "exact"]
    cfg.update({
        "state_root": str(T / "gate_state"),
        "slices": {"A": {"start": SLICE_A[0], "end": SLICE_A[1], "state": "active"},
                   "B": {"start": SLICE_B[0], "end": SLICE_B[1], "state": "sealed"}},
        # the committed gate_try_purposes (D-GATETRY: a missing key admits no purpose)
        "reservation": {"dataset_sha256": sha(fx["dataset"]), "record_count": len(rows),
                        "date_session_map_sha256": u4.key_map_sha(rows),
                        "gate_try_purposes": cfg["reservation"]["gate_try_purposes"]},
        # k = 1: the gate pins --arms-distinct-k-rule exact (plan v3 :275), and a k = 20 pool on
        # this 80-survivor fixture has 19 distinct values on 6-9 of 36 draws (U1 READY :231), so
        # only a 1-value pool is sure to have exactly k distinct values. The verdict is not the
        # point (yardstick); the chain gate -> wf -> grader -> aggregate -> verdict is.
        "primary_k": 1, "view_k": [1], "n_min": 40,
        # [s105a owner 3q-1] the committed pass test is block_signflip; this try has 2 origins
        # (--blocks 2), where it can never pass (refused NO_POSSIBLE_PASS before the try). The
        # chain is the point here, so the per-draw test (a registered value) is named
        "pass_test": "per_draw_exact",
        "inspected_seed": {"source": "test_walk_forward_gate_e2e (synthetic)", "spans": []},
        "consumer": {"workspace_id": "e2e", "workspace": str(work), "lineage_id": "e2e",
                     "step3_manifest": "e2e", "step5_manifest": "e2e", "loop_identity": "e2e",
                     "survivor_npz": str(npz), "survivor_generation_dir": str(gdir)},
        "wf": dict(cfg["wf"], base_args=base_args, child_timeout_s=3600),
        "grader": dict(cfg["grader"], control_reps=50, workers=2),
    })
    cfg.pop("reservation_foreign_dataset", None)
    for s in cfg["slices"].values():
        s.pop("dates", None)
    cpath = T / "configs" / "walk_forward_gate.json"
    cpath.write_text(json.dumps(cfg, indent=1))
    ch = work / "challenger.json"
    ch.write_text(json.dumps({"schema": "tfm.gate.challenger.v1", "case": "S", "slice": "A",
                              "changes": {"step2_apply": "on",
                                          "step2_config": {"config": str(s2 / "optimal_scorer_config.json"),
                                                           "provenance": str(s2 / "step2_provenance.json")}}}))

    # ---- one real try ------------------------------------------------------------------
    p = subprocess.run([sys.executable, str(T / "scripts" / "walk_forward_gate.py"), "--config", str(cpath),
                        "--test", str(ch)], capture_output=True, text=True, timeout=7200, cwd=str(T),
                       env=_env())
    (work / "gate_cli.log").write_text(p.stdout + "\n--- stderr\n" + p.stderr)
    td = T / "gate_state" / "tries" / "A" / "1"
    gr = json.loads((td / "gate_result.json").read_text()) if (td / "gate_result.json").is_file() else {}
    wf_log = (td / "wf.log").read_text()[-3000:] if (td / "wf.log").is_file() else ""
    assert p.returncode == 0, (f"gate --test rc {p.returncode}: {p.stderr[-1500:]}\n"
                               f"gate_result error: {gr.get('error')}\nwf.log tail:\n{wf_log}\nkept: {work}")
    journal = [json.loads(x) for x in (T / "gate_state" / "journal.jsonl").read_text().splitlines() if x.strip()]
    kinds = [r.get("type") for r in journal]
    assert "TRY_DECLARED" in kinds and "TRY_ENDED" in kinds, kinds
    assert gr.get("verdict") in ("PASS", "FAIL", "INSUFFICIENT") and not gr.get("error"), gr.get("error")
    assert [o["block"] for o in gr["origins"]][0][0] == SLICE_A[0] and gr["origins"][-1]["block"][1] == SLICE_A[1]
    # the driver ran as the gate's child with the REAL hooks and the gate try
    out = T / "data" / "wf_gate" / "A" / "try_1"
    R = json.loads((out / "ARMS_RESULT.json").read_text())
    assert R["producer"]["gate_hooks"]["test_stub"] is False and R["producer"]["mutant"] in (None, "", [])
    assert R["gate_try"] == {"slice": "A", "try_index": 1, "declaration_sha256": sha(td / "declaration.json")}
    for o in R["origins"]:            # the grader's arm id is the one the pool lines carry
        for a in o["arms"]:
            first = json.loads(Path(a["pools_path"]).read_text().splitlines()[0])
            assert a["pools_arm_id"] == first["arm_id"], (a["pools_arm_id"], first["arm_id"])
    apply = {a["role"]: a["step2"]["apply"] for o in R["origins"] for a in o["arms"]}
    assert apply == {"incumbent": "off", "challenger": "on"}, apply
    # L-4 and [s104a owner R12]: no holdout file of the try reaches past its origin b_i (so
    # neither the origin's own block nor sealed B is written for Step 3's builder)
    starts = {f"origin_{o['origin']}": o["b_i"] for o in R["origins"]}
    hops = sorted(out.rglob("holdout_history.json"))
    assert hops, "no holdout_history.json written (L-4 check would be vacuous)"
    for hop in hops:
        n = len(json.loads(hop.read_text()))
        tr = len(json.loads((hop.parent / "train_history.json").read_text()))
        org = next(p.name for p in hop.parents if p.name.startswith("origin_"))
        assert tr + n == starts[org] <= SLICE_A[1], (hop, tr, n, starts[org])
    # [s104a owner R12] every Step 3 run copy of the try: its label block ends exactly at a
    # declared origin start, and it holds no grade row (nothing at or after the origin)
    cuts = json.loads((td / "declaration.json").read_text())["geometry"]["cuts"]
    copies = [p for p in out.rglob("run_record.json")
              if json.loads(p.read_text()).get("kind") == "e2e_run_copy"]
    assert copies, "no Step 3 run copy found (R12 check would be vacuous)"
    for rr in copies:
        bl = json.loads(rr.read_text())["blocks"]
        assert bl["label_block"]["combined_index"][1] in cuts[:-1], (rr, bl["label_block"])
        assert bl["grade_block"]["count_listed"] == 0, (rr, bl["grade_block"])
        # [s109e A3-4] the builder's --dataset was the per-origin prefix file, which stops at the
        # origin (row count only is compared; no value is printed)
        dsr = json.loads(rr.read_text())["inputs"]["dataset"]
        assert Path(dsr["path"]).name == "dataset_prefix.json", (rr, dsr["path"])
        assert sha(Path(dsr["path"])) == dsr["sha256"], rr
        assert dsr["count"] == len(json.loads(Path(dsr["path"]).read_text())) == \
            bl["label_block"]["combined_index"][1], rr
        assert dsr["prefix_of"]["sha256"] == sha(fx["dataset"]) and \
            dsr["prefix_of"]["records_compared"] == dsr["count"], (rr, dsr["prefix_of"])
        assert json.loads((rr.parent / "grade_block_records.json").read_text()) == []
    _rmtree_writable(work)


def _rmtree_writable(root: Path):
    """The driver makes frozen model folders read-only (e2e_walk_forward.make_read_only) and the
    gate makes its try folders owner-only: restore owner write on every folder, then remove."""
    for d, dirs, _files in os.walk(root):
        os.chmod(d, 0o700)
    shutil.rmtree(root)
