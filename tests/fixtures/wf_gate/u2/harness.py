"""Shared harness for U2's gate tests (tests/test_walk_forward_gate_core.py, _stats.py).

- install(): puts the doubles of OTHER units' modules into sys.modules. The io module (U3 M0)
  is used for real when it imports; set WF_GATE_U2_IO=double to force the double. U3's apply
  module and U4's modules are doubles unless WF_GATE_U2_REAL_UNITS=1 (their behaviour is the
  boundary these unit tests control; integration runs in the lead's fresh-copy proof).
- load_gate(): imports agents.walk_forward_gate(_stats) from WF_GATE_U2_CODE_DIR when set (the
  mutation runner points it at a patched copy), else from the repo.
- Sandbox(): a synthetic dataset, a test gate config and a state root under
  <repo>/data/wf_gate_u2_selftest/ (never /tmp). Synthetic draws only; no real draw value.
"""
import hashlib
import importlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
DOUBLES = HERE / "doubles"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

UNITS = {
    "agents.walk_forward_gate_io": "walk_forward_gate_io.py",
    "agents.walk_forward_gate_apply": "walk_forward_gate_apply.py",
    "utils.gate_reservation": "gate_reservation.py",
    "utils.search_horizon": "search_horizon.py",
    "utils.step2_provenance": "step2_provenance.py",
}
USED = {}


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    pkg, _, leaf = name.rpartition(".")
    setattr(importlib.import_module(pkg), leaf, mod)
    return mod


def install():
    real_units = os.environ.get("WF_GATE_U2_REAL_UNITS") == "1"
    for name, fname in UNITS.items():
        if name in sys.modules:
            continue
        force_double = (name == "agents.walk_forward_gate_io" and
                        os.environ.get("WF_GATE_U2_IO") == "double")
        if name == "agents.walk_forward_gate_io" or real_units:
            if not force_double:
                try:
                    importlib.import_module(name)
                    USED[name] = "real"
                    continue
                except ImportError:
                    pass
        _load_file(name, DOUBLES / fname)
        USED[name] = "double"


def load_gate():
    install()
    code = os.environ.get("WF_GATE_U2_CODE_DIR")
    if code:
        st = _load_file("agents.walk_forward_gate_stats", Path(code) / "walk_forward_gate_stats.py")
        g = _load_file("agents.walk_forward_gate", Path(code) / "walk_forward_gate.py")
    else:
        st = importlib.import_module("agents.walk_forward_gate_stats")
        g = importlib.import_module("agents.walk_forward_gate")
    return g, st


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def dsmap_sha(rows):
    ds = [[str(r["date"]), str(r["session"])] for r in rows]
    return hashlib.sha256(canon(ds).encode()).hexdigest()


class Sandbox:
    N = 3000

    def __init__(self, name, **over):
        self.root = REPO / "data" / "wf_gate_u2_selftest" / f"{name}-{os.getpid()}"
        if self.root.exists():
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True)
        rng = random.Random(20261201)
        d0 = date(2001, 1, 1)
        rows = [{"date": (d0 + timedelta(days=i // 2)).isoformat(),
                 "session": "evening" if i % 2 == 0 else "midday",
                 "draw": rng.randrange(1000)} for i in range(self.N)]
        self.dataset = self.root / "daily3_synthetic.json"
        self.dataset.write_text(json.dumps(rows))
        self.ds_sha = sha_file(self.dataset)
        self.ws = self.root / "ws"
        (self.ws / "loop_runs").mkdir(parents=True)
        # [s99f, U2 READY "Reconcile at merge" / attack §3] the survivor generation is a real
        # U4-shaped one (provenance.json, the run's prng_analysis.db with a pinned Step 1 search
        # record whose window [100, 500) ends before slice A), so the real utils.search_horizon
        # admits it (WF_GATE_U2_REAL_UNITS=1); horizon.json is the double's view of the same.
        sys.path.insert(0, str(HERE.parent / "u4"))
        import u4_fixtures as u4fx
        self.u4fx = u4fx
        self.rows = rows
        run = u4fx.make_run(self.root / "run", rows)
        self.run = run
        self.gen = u4fx.add_generation(run, "gen-u2", npz_bytes=b"synthetic npz bytes",
                                       search_space=u4fx.pinned_space(100, 400,
                                                                      ["midday", "evening"]),
                                       dataset_sha=self.ds_sha)
        (self.gen / "horizon.json").write_text(json.dumps({"horizon_exclusive": 1000}))
        self.npz = self.gen / "bidirectional_survivors_binary.npz"
        self.cfg_path = self.root / "walk_forward_gate.json"
        cfg = json.loads((REPO / "configs" / "walk_forward_gate.json").read_bytes())
        cfg.update({
            "state_root": str(self.root / "gate_state"),
            "slices": {"A": {"start": 1200, "end": 2400, "state": "active"},
                       "B": {"start": 2400, "end": 3000, "state": "sealed"}},
            # [s99f] U4's own reservation keys (e.g. gate_try_purposes, D-GATETRY) are kept
            # from the committed config; the dataset binding is the sandbox's
            "reservation": dict(cfg["reservation"], dataset_path=str(self.dataset),
                                dataset_sha256=self.ds_sha, record_count=self.N,
                                date_session_map_sha256=dsmap_sha(rows)),
            "consumer": {"workspace_id": "ws_test", "workspace": str(self.ws),
                         "lineage_id": "lineage_test", "step3_manifest": "m3",
                         "step5_manifest": "m5", "loop_identity": "loop_test",
                         "survivor_npz": str(self.npz), "survivor_generation_dir": str(self.gen)},
            "inspected_seed": {"source": "u2 fixture", "spans": [[0, 200]]},
            "calibration_replicates": 2000,
            # [s105a owner 3q-1] the committed pass test is block_signflip; the sandbox slices
            # give 2 origins, where block_signflip can never pass (1/2^2 > node alpha, refused
            # NO_POSSIBLE_PASS). These tests exercise the try machinery, so the sandbox names
            # the per-draw test explicitly (a registered value of the setting)
            "pass_test": "per_draw_exact",
        })
        cfg["wf"] = dict(cfg["wf"], driver=str(HERE / "fake_wf.py"),
                         base_args=["--dataset", str(self.dataset), "--dataset-sha256", self.ds_sha,
                                    "--block-length", "600", "--mode", "null"],
                         out_root=str(self.root / "wf_out"))
        cfg["grader"] = dict(cfg["grader"], path=str(REPO / "scripts/diagnostics/e2e_grader.py"),
                             control_reps=20, workers=1)
        for k, v in over.items():
            cfg[k] = v
        self.cfg_raw = cfg
        self.write_cfg()

    def write_cfg(self, **over):
        self.cfg_raw.update(over)
        # [s306a] The committed config gives case R its own block length (wf.retrain_block_length,
        # owner 2026-12-12 01:11). A u2 sandbox has one geometry: unless a test pins case R's block
        # length (pin_retrain_block_length), it follows the sandbox's base_args --block-length, as
        # every u2 sandbox test before s306a assumed.
        if not getattr(self, "_retrain_block_length_pinned", False):
            a = list(self.cfg_raw["wf"].get("base_args") or [])
            if a.count("--block-length") == 1 and a.index("--block-length") + 1 < len(a):
                v = a[a.index("--block-length") + 1]
                if isinstance(v, str) and v.isdigit() and int(v) > 0:
                    self.cfg_raw["wf"] = dict(self.cfg_raw["wf"], retrain_block_length=int(v))
        self.cfg_path.write_text(json.dumps(self.cfg_raw, indent=1))

    def pin_retrain_block_length(self, value):
        """[s306a] Set case R's block length (wf.retrain_block_length) apart from base_args."""
        self._retrain_block_length_pinned = True
        self.cfg_raw["wf"] = dict(self.cfg_raw["wf"], retrain_block_length=value)
        self.write_cfg()

    def set_mode(self, mode, *extra):
        a = ["--dataset", str(self.dataset), "--dataset-sha256", self.ds_sha,
             "--block-length", "600", "--mode", mode] + list(extra)
        self.cfg_raw["wf"] = dict(self.cfg_raw["wf"], base_args=a)
        self.write_cfg()

    def challenger(self, changes=None, **kw):
        ch = {"schema": "tfm.gate.challenger.v1", "case": "S", "slice": "A",
              "changes": {"step2_apply": "on"} if changes is None else changes}
        ch.update(kw)
        return ch

    def step2_files(self, refuse=None, horizon=0):
        if os.environ.get("WF_GATE_U2_REAL_UNITS") == "1":
            return self._real_step2_files(refuse)
        c = self.root / "optimal_scorer_config.json"
        c.write_text(canon({"fixture": 1}))
        (self.root / "optimal_scorer_config.pin.json").write_text(canon({"pin": "fixture"}))
        p = self.root / "provenance.json"
        body = {"schema": "tfm.step2.provenance.v1", "horizon_exclusive": horizon}
        if refuse:
            body["_double_refuse"] = refuse
        p.write_text(canon(body))
        return {"config": str(c), "provenance": str(p)}

    def _real_step2_files(self, refuse):
        """[s99f] With the real U4 modules: a real Step 2 config, pin and provenance made by U4's
        local route (scripts/diagnostics/e2e_step2_local.py, test worker double) on this
        sandbox's survivor generation; histories end before slice A. `refuse`: NO_PROVENANCE
        names a missing provenance file; SEARCH_SPACE_MISMATCH is applied by real_refusal()."""
        rd = self.root / "step2_route"
        if not (rd / "optimal_scorer_config.json").is_file():
            draws = [r["draw"] for r in self.rows]
            (self.root / "train.json").write_text(json.dumps(draws[:1000]))
            (self.root / "hold.json").write_text(json.dumps(draws[1000:1200]))
            worker = self.u4fx.write_fake_worker(self.root / "fake_worker.py")
            p = subprocess.run([sys.executable, str(REPO / "scripts" / "diagnostics" /
                                                    "e2e_step2_local.py"),
                                "--npz", str(self.npz), "--train-history", str(self.root / "train.json"),
                                "--holdout-history", str(self.root / "hold.json"),
                                "--generation-dir", str(self.gen), "--dataset", str(self.run["dataset"]),
                                "--run-dir", str(rd), "--trials", "6", "--jobs", "3",
                                "--worker", str(worker)], capture_output=True, text=True, timeout=300)
            if p.returncode != 0:
                raise RuntimeError(f"U4 Step 2 route failed: {p.stderr[-800:]}")
        prov = rd / "step2_provenance.json"
        if refuse == "NO_PROVENANCE":
            prov = self.root / "no_such_provenance.json"
        return {"config": str(rd / "optimal_scorer_config.json"), "provenance": str(prov)}

    def cleanup(self):
        shutil.rmtree(self.root, ignore_errors=True)


class real_refusal:
    """[s99f] With the real U4 modules, SEARCH_SPACE_MISMATCH is made as U4's own test does: the
    current declared search space differs from the pin's (utils.step2_config)."""

    def __init__(self, code):
        self.code, self.old = code, None

    def __enter__(self):
        if self.code == "SEARCH_SPACE_MISMATCH" and os.environ.get("WF_GATE_U2_REAL_UNITS") == "1":
            import utils.step2_config as s2
            self.s2, self.old = s2, s2.declared_search_space
            real = self.old()
            changed = dict(real, dropout=dict(real["dropout"], high=0.9))
            s2.declared_search_space = lambda: changed
        return self

    def __exit__(self, *exc):
        if self.old is not None:
            self.s2.declared_search_space = self.old
        return False


def stand_in_committed(monkeypatch, cfg_path):
    """[s104a owner F5] declare_try (and the wf hooks) refuse a gate config whose reservation is
    not the committed one (utils.gate_reservation.default_config_path()). In a sandbox the
    sandbox's config stands in for the committed one, in this process only (monkeypatch undoes
    it). The U2 double has no default_config_path: nothing to patch (raising=False)."""
    gr = sys.modules.get("utils.gate_reservation")
    if gr is not None:
        monkeypatch.setattr(gr, "default_config_path", lambda: Path(cfg_path), raising=False)


def cli(sb, *args, env_extra=None):
    """Runs the real CLI in a subprocess with the doubles installed (cli_with_doubles.py).
    [s104a owner F5] the sandbox config stands in for the committed one in that process too
    (WF_GATE_U2_COMMITTED_CONFIG, read only by the test wrapper cli_with_doubles.py)."""
    env = dict(os.environ)
    env["WF_GATE_U2_COMMITTED_CONFIG"] = str(sb.cfg_path)
    env.update(env_extra or {})
    p = subprocess.run([sys.executable, str(HERE / "cli_with_doubles.py"), "--config",
                        str(sb.cfg_path)] + list(args), capture_output=True, text=True, env=env,
                       cwd=str(REPO))
    return p


def write_cal_pools_record(pools_path, reserved_dataset_sha256):
    """[s301a B5] The gate reads calibration_real_arm_pools only with the record
    scripts/diagnostics/wf_arm_pools.py calibration-pools writes beside it (<file>.record.json,
    agents/walk_forward_gate.py _real_pools_record). Test pools written by hand get the same
    record here: schema, maker, output sha256 and line count, a synthetic dataset bound as
    unrelated, the sandbox's reservation, and the block count of the lines. Returns the path."""
    p = Path(pools_path)
    data = p.read_bytes()
    lines = [json.loads(x) for x in data.splitlines() if x.strip()]
    rec = {"schema": "tfm.wf.calibration_real_arm_pools_record.v1",
           "made_by": "scripts/diagnostics/wf_arm_pools.py calibration-pools",
           "dataset_sha256": hashlib.sha256(b"synthetic test dataset").hexdigest(),
           "reserved_dataset_sha256": reserved_dataset_sha256,
           "dataset_binding": {"match": "foreign_disjoint_dates", "offset_valid": False},
           "per_block_pool": "first_target", "blocks": len({r["block"] for r in lines}),
           "output": {"path": str(p), "sha256": hashlib.sha256(data).hexdigest(), "lines": len(lines)},
           "note": "written by the test harness for hand-made test pools"}
    Path(str(p) + ".record.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
    return str(p)
