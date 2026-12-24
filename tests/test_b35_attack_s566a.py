"""s566a attack tests on the B35 B8/P1 package (s564a). CPU only, synthetic fixtures; nothing launched.

Run from the repo root with the package applied:
    python -m pytest -q docs/drafts/b35_attack_20261222/test_s566a_attack.py
Tests named test_gap_* state what the ruling or READY asks for and are expected RED on the package as
shipped (they are the findings); every other test is expected green.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import watcher_agent as wa  # noqa: E402
from agents import watcher_step2_pin as pinmod  # noqa: E402
from utils import step2_config as s2  # noqa: E402

BASE_SHA = "ffdec6d21a755b3bac158caca93aa2f76d173315"
SCRIPT = "run_scorer_meta_optimizer.sh"
CONFIG = "optimal_scorer_config.json"
PIN = "optimal_scorer_config.pin.json"
PIN_TOKENS = ["--step2-config-mode", "pin"]
PARAMS = {"residue_mod_1": 8, "residue_mod_2": 100, "residue_mod_3": 1000, "max_offset": 5,
          "temporal_window_size": 60, "temporal_num_windows": 4, "min_confidence_threshold": 0.1,
          "hidden_layers": "128_64", "dropout": 0.2, "learning_rate": 0.001, "batch_size": 64}


def git_show(path):
    return subprocess.run(["git", "-C", str(ROOT), "show", f"{BASE_SHA}:{path}"],
                          check=True, capture_output=True).stdout


def write_pair(root: Path, study="scorer_meta_opt_1"):
    npz = root / "bidirectional_survivors_binary.npz"
    if not npz.exists():
        npz.write_bytes(b"synthetic npz")
    return s2.write_config_and_pin(dict(PARAMS), root / CONFIG,
                                   producer={"study_name": study, "best_trial_number": 0},
                                   inputs={"survivors_npz": s2.file_identity(npz)})


def make_agent(mod, root, manifests, recorder=None):
    a = mod.WatcherAgent.__new__(mod.WatcherAgent)
    a.config = SimpleNamespace(force_steps=set(), manifests_dir=str(manifests),
                               get_step_timeout_minutes=lambda step: 1, results_dir=str(root / "r"))
    a._ensure_execution_set = lambda params=None: None
    a._run_preflight_check = lambda step: (True, "fixture")
    a._run_post_step_cleanup = lambda step: None
    if recorder is not None:
        a._n1_record = recorder
    h = SimpleNamespace(agent=a, dispatched=[], rc=0, action=None)

    def dispatch(cmd, step, timeout):
        h.dispatched.append(list(cmd))
        if h.action:
            h.action(root)
        return subprocess.CompletedProcess(cmd, h.rc, stdout="", stderr="")
    a._run_step_streaming = dispatch
    return h


@pytest.fixture
def tree(monkeypatch, tmp_path):
    (tmp_path / "agent_manifests").mkdir()
    man = ROOT / "agent_manifests" / "scorer_meta.json"
    (tmp_path / "agent_manifests" / man.name).write_bytes(man.read_bytes())
    for name in json.loads(man.read_text())["required_inputs"]:
        (tmp_path / name).write_bytes(b"synthetic " + name.encode())
        os.utime(tmp_path / name, (10, 10))
    (tmp_path / SCRIPT).write_bytes((ROOT / SCRIPT).read_bytes())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wa, "REPO_ROOT", str(tmp_path))
    return tmp_path


def edit_manifest(root, fn):
    p = root / "agent_manifests" / "scorer_meta.json"
    m = json.loads(p.read_text())
    fn(m)
    p.write_text(json.dumps(m, indent=2))


# ------------------------------------------------------------------ answer 4: cases READY does not list
def _set_default(v):
    return lambda m: m["default_params"].__setitem__("step2_config_pin", v)


@pytest.mark.parametrize("name,edit,params", [
    ("manifest_null", _set_default(None), {}),
    ("manifest_list", _set_default([True]), {}),
    ("manifest_dict", _set_default({"x": 1}), {}),
    ("key_only_in_override", lambda m: m["default_params"].pop("step2_config_pin"), {"step2_config_pin": True}),
    ("tokens_twice_same_value", lambda m: m["bool_flag_args"].__setitem__("step2_config_pin", PIN_TOKENS * 2), {}),
    ("flag_as_positional_trials", None, {"trials": "--step2-config-mode"}),
    ("eq_form_as_positional", None, {"trials": "--step2-config-mode=off"}),
    ("caller_none", None, {"step2_config_pin": None}),
])
def test_a4_refused_before_dispatch(tree, name, edit, params):
    if edit:
        edit_manifest(tree, edit)
    h = make_agent(wa, tree, tree / "agent_manifests")
    res = h.agent.run_step(2, params)
    assert h.dispatched == [], name
    assert res == {"success": False, "error": pinmod.NOT_ROUTED_MSG, "blocked_by": "step2_pin_not_routed"}


def test_a4_pin_as_trials_passes_check_but_launcher_refuses(tree):
    """'pin' given as the positional: WATCHER's check passes (flag once, then 'pin'); the launcher then
    stops on TRIALS (exit 2) before any side effect. Fails closed, one layer later."""
    h = make_agent(wa, tree, tree / "agent_manifests")
    h.rc = 2
    h.agent.run_step(2, {"trials": "pin"})
    assert h.dispatched == [["bash", SCRIPT, "pin"] + PIN_TOKENS]


def test_a4_preexisting_workspace_old_manifest_is_refused(tree):
    """READY limit 6: a loop workspace cloned before the landing keeps BASE's scorer_meta.json."""
    (tree / "agent_manifests" / "scorer_meta.json").write_bytes(git_show("agent_manifests/scorer_meta.json"))
    h = make_agent(wa, tree, tree / "agent_manifests")
    res = h.agent.run_step(2, {})
    assert h.dispatched == [] and res.get("blocked_by") == "step2_pin_not_routed"


def test_a4_refusal_is_escalated_not_looped(tree):
    """The refusal is graded as an explicit step failure (escalate), as Step 1's is; no retry action."""
    a = make_agent(wa, tree, tree / "agent_manifests").agent
    a.config.manifests_dir = str(tree / "agent_manifests")
    res = {"success": False, "error": pinmod.NOT_ROUTED_MSG, "blocked_by": "step2_pin_not_routed"}
    decision, _ = wa.WatcherAgent.evaluate_results(a, 2, res, 1)
    assert decision.recommended_action == "escalate" and decision.parse_method == "step_failed"


def _recorder(tmp):
    from agents import watcher_applied_record as R
    return R, R.AppliedRecorder(str(tmp / "rec"), 2.0, run_id="s566a")


def _rows(tmp):
    rows = []
    for p in (tmp / "rec").rglob("*"):
        if p.is_file():
            for line in p.read_bytes().splitlines():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def test_gap_a4_applied_record_names_the_refusal_like_step1(tree):
    """Step 1's refusal is recorded blocked:step1_search_id_not_routed (BLOCK_REASONS); the Step 2 refusal
    should be recorded by its own name, not blocked:other. EXPECTED RED on the package."""
    R, rec = _recorder(tree)
    h = make_agent(wa, tree, tree / "agent_manifests", recorder=rec)
    res = h.agent.run_step(2, {"step2_config_pin": False})
    assert res.get("blocked_by") == "step2_pin_not_routed" and h.dispatched == []
    disp = {r.get("disposition") for r in _rows(tree)}
    assert disp, "no applied-values rows written"
    assert disp == {"blocked:step2_pin_not_routed"}, disp


def test_a4_applied_record_shape_today(tree):
    """What the record says today for the refusal: its own name (fix round 1, G1)."""
    R, rec = _recorder(tree)
    h = make_agent(wa, tree, tree / "agent_manifests", recorder=rec)
    h.agent.run_step(2, {"step2_config_pin": False})
    rows = _rows(tree)
    assert rows and {r["disposition"] for r in rows} == {"blocked:step2_pin_not_routed"}
    assert "step2_pin_not_routed" in R.BLOCK_REASONS
    assert all(r["argv_sha256"] is None and r["applied"] is False for r in rows)


# ------------------------------------------------------------------ answer 6: the pair check
def test_a6_exit0_writes_nothing_fails(tree):
    h = make_agent(wa, tree, tree / "agent_manifests")
    res = h.agent.run_step(2, {})
    assert res["success"] is False and res["error"].startswith(pinmod.PAIR_MSG_PREFIX)


def test_a6_config_written_old_pin_stays_fails(tree):
    write_pair(tree, "old")
    def act(root):
        (root / CONFIG).write_text(json.dumps(dict(PARAMS, max_offset=6), indent=2))
    h = make_agent(wa, tree, tree / "agent_manifests")
    h.action = act
    res = h.agent.run_step(2, {"force": 1})
    # fresh pair present -> Step 2 may be skipped by freshness; force it
    if h.dispatched == []:
        h.agent.config.force_steps = {2}
        res = h.agent.run_step(2, {})
    assert h.dispatched and res["success"] is False


def test_a6_pin_for_another_config_fails(tree):
    def act(root):
        write_pair(root, "new")
        (root / CONFIG).write_text(json.dumps(dict(PARAMS, max_offset=6), indent=2))
    h = make_agent(wa, tree, tree / "agent_manifests")
    h.action = act
    res = h.agent.run_step(2, {})
    assert res["success"] is False and "config_sha256" in res["error"]


@pytest.mark.parametrize("kind", ["symlink_to_old", "directory", "fifo"])
def test_a6_odd_pin_objects_fail_and_do_not_hang(tree, kind):
    write_pair(tree, "old")
    pin = tree / PIN
    if kind == "symlink_to_old":
        keep = tree / "old.pin.json"
        pin.rename(keep)
        pin.symlink_to(keep)
    else:
        pin.unlink()
        if kind == "directory":
            pin.mkdir()
        else:
            os.mkfifo(pin)
    h = make_agent(wa, tree, tree / "agent_manifests")
    h.agent.config.force_steps = {2}
    res = h.agent.run_step(2, {})   # the run writes nothing: an old or odd pin stays
    assert h.dispatched and res["success"] is False and res["error"].startswith(pinmod.PAIR_MSG_PREFIX)


def test_a6_symlinked_pin_replaced_by_run_passes(tree):
    write_pair(tree, "old")
    keep = tree / "old.pin.json"
    (tree / PIN).rename(keep)
    (tree / PIN).symlink_to(keep)
    h = make_agent(wa, tree, tree / "agent_manifests")
    h.agent.config.force_steps = {2}
    h.action = lambda root: write_pair(root, "new")     # os.replace puts a file over the link
    res = h.agent.run_step(2, {})
    assert res.get("success", True) is not False, res


def test_a6_same_bytes_rewritten_is_refused(tree):
    """READY's reading 'rewritten by this run' is by content hash: a run that writes the same pin bytes
    again is failed. The launcher's study name carries $(date +%s), so two real runs differ unless they
    start in the same second with the same result; recorded as a limit, not a break."""
    write_pair(tree, "same")
    h = make_agent(wa, tree, tree / "agent_manifests")
    h.agent.config.force_steps = {2}
    h.action = lambda root: write_pair(root, "same")
    res = h.agent.run_step(2, {})
    assert res["success"] is False and "not rewritten" in res["error"]


def test_a6_concurrent_other_run_pair_is_accepted(tree):
    """A pair written by another Step 2 (another study) in the same tree passes the check: the check binds
    config to pin, not pin to this run's study. Green: documents the limit."""
    h = make_agent(wa, tree, tree / "agent_manifests")
    h.action = lambda root: write_pair(root, "someone_elses_study")
    res = h.agent.run_step(2, {})
    assert res.get("success", True) is not False


def test_a6_no_second_hash_routine():
    src = (ROOT / "agents" / "watcher_step2_pin.py").read_text()
    assert "hashlib" not in src and "sha256_file" in src


# ------------------------------------------------------------------ answer 1: Steps 3-6 argv as BASE
def _load_base_watcher(tmp):
    p = tmp / "watcher_base_s566a.py"
    p.write_bytes(git_show("agents/watcher_agent.py"))
    spec = importlib.util.spec_from_file_location("watcher_base_s566a", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_TIMED = ("--binding-run-id", "--binding-run-started-at")


def _norm(cmd):
    """Step 5 carries a run id and start time made at dispatch; those two values are masked."""
    out = list(cmd)
    for i, t in enumerate(out[:-1]):
        if t in _TIMED:
            out[i + 1] = "<timed>"
    return out


@pytest.mark.parametrize("step", [3, 4, 5, 6])
def test_a1_other_steps_argv_byte_identical(monkeypatch, tmp_path, tmp_path_factory, step):
    base = _load_base_watcher(tmp_path_factory.mktemp(f"base{step}"))
    man = ROOT / "agent_manifests" / wa.STEP_MANIFESTS[step]
    (tmp_path / "agent_manifests").mkdir()
    (tmp_path / "agent_manifests" / man.name).write_bytes(man.read_bytes())
    for name in json.loads(man.read_text()).get("required_inputs", []):
        if "/" not in name:
            (tmp_path / name).write_text("[1]")
    monkeypatch.chdir(tmp_path)
    got, res = [], []
    for mod in (wa, base):
        monkeypatch.setattr(mod, "REPO_ROOT", str(tmp_path))
        # the dataset-authority gate needs a real pointer; take it out on both sides alike so the
        # command reaches the builder (it rewrites dataset paths, the same way in NEW and BASE)
        monkeypatch.setattr(mod, "_P05_DATASET_PARAM_KEYS", ())
        h = make_agent(mod, tmp_path, tmp_path / "agent_manifests")
        h.agent.config.force_steps = {step}
        h.rc = 3
        try:
            r = h.agent.run_step(step, {})
        except Exception as e:  # noqa: BLE001
            r = f"raised {type(e).__name__}: {e}"
        got.append([_norm(c) for c in h.dispatched])
        res.append(r if isinstance(r, str) else {k: r.get(k) for k in ("success", "blocked_by")})
    assert got[0] == got[1], (got, res)
    assert res[0] == res[1]
    assert len(got[0]) == 1, ("command did not reach the builder", res)
    print(f"step {step}: dispatched {got[0][:1]} result {res[0]}")


def test_a1_step2_argv_differs_only_by_pin_tokens(monkeypatch, tree, tmp_path_factory):
    base = _load_base_watcher(tmp_path_factory.mktemp("base2"))
    monkeypatch.setattr(base, "REPO_ROOT", str(tree))
    got = []
    for mod in (wa, base):
        h = make_agent(mod, tree, tree / "agent_manifests")
        h.rc = 3
        mod.WatcherAgent.run_step(h.agent, 2, {"trials": 9})
        got.append(h.dispatched)
    assert got[1] == [["bash", SCRIPT, "9"]]
    assert got[0] == [got[1][0] + PIN_TOKENS]
