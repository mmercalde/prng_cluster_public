"""B35 B8/P1 (s564a): WATCHER runs Step 2 with its pin by default.

Owner 2026-12-22 3:12 PM, point 2 (six answers). CPU only, synthetic fixtures, no real dataset, pointer or
draw file; no step is really launched (the dispatch is a stub that records argv and, where a test needs it,
writes a synthetic Step 2 pair with the existing writer utils.step2_config.write_config_and_pin).

  P1  route    the default reaches the built command through the three hops (manifest default ->
               step-scoped merge -> positional builder), as `--step2-config-mode pin`
  P3  shell    the launcher's mode is strict; conflicting mode flags and misspellings are usage errors
  P4  refusal  a Step 2 command without the pin flag is refused before dispatch (one fixed text)
  P5  type     the setting's type is recorded with WATCHER's applied-record types; no ParameterSpec (B34)
  P6  pair     after exit 0 the new config and its pin must match, and the pin must be new
  P2  nothing  freshness and reuse of an old Step 2 output are unchanged (left to H2)
  KEEP         a direct launcher run without the flag is off; Step 3 argv as BASE; step2_apply off

Run: python -m pytest -q tests/test_b35_step2_pin_default.py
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
from utils import step2_config as s2  # noqa: E402

SCRIPT = "run_scorer_meta_optimizer.sh"
CONFIG = "optimal_scorer_config.json"
PIN = "optimal_scorer_config.pin.json"
PIN_TOKENS = ["--step2-config-mode", "pin"]
NOT_ROUTED = ("STEP2_PIN_NOT_ROUTED: the built Step 2 command does not carry "
              "--step2-config-mode pin, or its launcher does not declare that flag. "
              "A Step 2 run through WATCHER writes its pin; refused before dispatch.")
PARAMS = {"residue_mod_1": 8, "residue_mod_2": 100, "residue_mod_3": 1000, "max_offset": 5,
          "temporal_window_size": 60, "temporal_num_windows": 4, "min_confidence_threshold": 0.1,
          "hidden_layers": "128_64", "dropout": 0.2, "learning_rate": 0.001, "batch_size": 64}


def write_pair(root: Path, study="scorer_meta_opt_1"):
    npz = root / "bidirectional_survivors_binary.npz"
    return s2.write_config_and_pin(dict(PARAMS), root / CONFIG,
                                   producer={"study_name": study, "best_trial_number": 0},
                                   inputs={"survivors_npz": s2.file_identity(npz)})


# ----------------------------------------------------------------------------- WATCHER harness
@pytest.fixture
def step2(monkeypatch, tmp_path):
    """A WATCHER agent in a synthetic run tree, Step 2 due (no output yet), dispatch stubbed."""
    (tmp_path / "agent_manifests").mkdir()
    man = ROOT / "agent_manifests" / "scorer_meta.json"
    (tmp_path / "agent_manifests" / man.name).write_bytes(man.read_bytes())
    for name in json.loads(man.read_text())["required_inputs"]:
        (tmp_path / name).write_bytes(b"synthetic " + name.encode())
        os.utime(tmp_path / name, (10, 10))
    (tmp_path / SCRIPT).write_bytes((ROOT / SCRIPT).read_bytes())   # read by the check, never run
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wa, "REPO_ROOT", str(tmp_path))
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.config = SimpleNamespace(force_steps=set(), manifests_dir=str(tmp_path / "agent_manifests"),
                                   get_step_timeout_minutes=lambda step: 1, results_dir=str(tmp_path / "r"))
    agent._ensure_execution_set = lambda params: None
    agent._run_preflight_check = lambda step: (True, "fixture")
    agent._run_post_step_cleanup = lambda step: None
    h = SimpleNamespace(agent=agent, root=tmp_path, dispatched=[], rc=0, action=None)

    def dispatch(cmd, step, timeout):
        h.dispatched.append(list(cmd))
        if h.action:
            h.action(tmp_path)
        return subprocess.CompletedProcess(cmd, h.rc, stdout="", stderr="")

    agent._run_step_streaming = dispatch
    return h


def edit_manifest(h, fn):
    p = h.root / "agent_manifests" / "scorer_meta.json"
    m = json.loads(p.read_text())
    fn(m)
    p.write_text(json.dumps(m, indent=2))


# ----------------------------------------------------------------------------- P1 route
def test_p1_default_route_carries_pin(step2):
    step2.action = write_pair
    res = step2.agent.run_step(2, {})
    assert step2.dispatched == [["bash", SCRIPT, "100"] + PIN_TOKENS]
    assert res.get("success", True) is not False, res
    s2.load_pinned(step2.root / CONFIG, compare_current_space=False)


def test_p1_caller_true_is_the_same_route(step2):
    step2.action = write_pair
    step2.agent.run_step(2, {"step2_config_pin": True, "trials": 7})
    assert step2.dispatched == [["bash", SCRIPT, "7"] + PIN_TOKENS]


def test_p1_manifest_declares_default_and_route():
    """Hop 1: the committed manifest declares the default (exactly True) and its route tokens."""
    m = json.loads((ROOT / "agent_manifests" / "scorer_meta.json").read_text())
    assert m["default_params"]["step2_config_pin"] is True
    assert m["bool_flag_args"] == {"step2_config_pin": PIN_TOKENS}
    assert m["arg_style"] == "positional" and m["positional_args"] == ["trials"]


@pytest.mark.parametrize("drop", ["default", "route"])
def test_p1_route_gate_not_the_parameter(step2, drop):
    """A default that never reaches the command fails: with either hop gone, nothing is dispatched."""
    edit_manifest(step2, (lambda m: m["default_params"].pop("step2_config_pin")) if drop == "default"
                  else (lambda m: m.pop("bool_flag_args")))
    res = step2.agent.run_step(2, {})
    assert step2.dispatched == []
    assert res == {"success": False, "error": NOT_ROUTED, "blocked_by": "step2_pin_not_routed"}


# ----------------------------------------------------------------------------- P4 refusal
@pytest.mark.parametrize("case", ["str_true", "str_false", "int_one", "explicit_false",
                                  "manifest_str", "manifest_missing_key", "script_without_flag",
                                  "script_missing", "forced_bad_manifest"])
def test_p4_refused_before_dispatch(step2, case):
    params = {}
    if case == "str_true":
        params = {"step2_config_pin": "true"}
    elif case == "str_false":
        params = {"step2_config_pin": "false"}
    elif case == "int_one":
        params = {"step2_config_pin": 1}
    elif case == "explicit_false":            # as built; the owner decides (READY, For the owner)
        params = {"step2_config_pin": False}
    elif case == "manifest_str":
        edit_manifest(step2, lambda m: m["default_params"].update(step2_config_pin="true"))
    elif case == "manifest_missing_key":
        edit_manifest(step2, lambda m: m["default_params"].pop("step2_config_pin"))
    elif case == "script_without_flag":
        p = step2.root / SCRIPT
        p.write_text(p.read_text().replace("--step2-config-mode)", "--some-other-flag)"))
    elif case == "script_missing":
        (step2.root / SCRIPT).unlink()
    elif case == "forced_bad_manifest":       # --force-step skips the freshness read of the manifest
        step2.agent.config.force_steps = {2}
        (step2.root / "agent_manifests" / "scorer_meta.json").write_text("{not json")
    res = step2.agent.run_step(2, params)
    assert step2.dispatched == []
    assert res == {"success": False, "error": NOT_ROUTED, "blocked_by": "step2_pin_not_routed"}


def test_p4_fixed_text_is_the_module_text():
    from agents import watcher_step2_pin as m
    assert m.NOT_ROUTED_MSG == NOT_ROUTED and m.NOT_ROUTED_KEY == "step2_pin_not_routed"


@pytest.mark.parametrize("cmd,ok", [
    (["bash", SCRIPT, "100", "--step2-config-mode", "pin"], True),
    (["bash", SCRIPT, "100"], False),
    (["bash", SCRIPT, "100", "--step2-config-mode", "off"], False),
    (["bash", SCRIPT, "100", "--step2-config-mode"], False),
    (["bash", SCRIPT, "100", "--step2-config-mode", "pin", "--step2-config-mode", "pin"], False),
    (["bash", SCRIPT, "100", "--step2-config-mode=pin"], False),
    (["bash", SCRIPT, "100", "--step2-config-mode", "pin", "--step2-config-mode=off"], False),
])
def test_p4_argv_check(cmd, ok):
    from agents import watcher_step2_pin as m
    assert m.argv_carries_pin(cmd, str(ROOT / SCRIPT)) is ok


def test_p4_refusal_reaches_the_pipeline_failure_exit():
    """The refusal has the Step 1 refusal's shape: no child return code, so the CLI exits 1."""
    assert wa._pipeline_failure_exit_code({"success": False, "failed_step": 2, "return_code": None}) == 1


# Fix round 2 (s574a, s571a's F1): the fail-closed branch of the Step 2 check (the `except` in
# agents/watcher_agent.py run_step). `script_missing` above never reaches it: a missing script makes
# argv_carries_pin return False without raising. Tests from s571a, fitted to this file's harness.
@pytest.mark.parametrize("broken", ["argv_carries_pin", "snapshot"])
def test_failclosed_check_raises(step2, monkeypatch, broken):
    """The check itself raises: Step 2 is refused before dispatch and the refusal is recorded by name."""
    from agents import watcher_step2_pin as pinmod
    from agents import watcher_applied_record as r

    def boom(*a, **k):
        raise RuntimeError("check broke")
    monkeypatch.setattr(pinmod, broken, boom)
    rec = r.AppliedRecorder(str(step2.root / "rec"), 2.0, run_id="s574a")
    step2.agent._n1_record = rec
    res = step2.agent.run_step(2, {"trials": 5})
    assert step2.dispatched == []
    assert res == {"success": False, "error": NOT_ROUTED, "blocked_by": "step2_pin_not_routed"}
    rows, _ = r.read_records(step2.root / "rec" / r.FILE_NAME)
    assert [(row["key"], row["disposition"], row["applied"]) for row in rows] == [
        ("trials", "blocked:step2_pin_not_routed", False)], rows


def test_failclosed_module_missing(step2, monkeypatch):
    """Landing order: agents/watcher_agent.py present without agents/watcher_step2_pin.py; the import
    fails inside the check and Step 2 is refused before dispatch."""
    import agents
    monkeypatch.setitem(sys.modules, "agents.watcher_step2_pin", None)
    monkeypatch.delattr(agents, "watcher_step2_pin", raising=False)
    res = step2.agent.run_step(2, {})
    assert step2.dispatched == []
    assert res == {"success": False, "error": NOT_ROUTED, "blocked_by": "step2_pin_not_routed"}


# ----------------------------------------------------------------------------- P6 pair after exit 0
def _stale(root):
    pass


def _config_only(root):
    (root / CONFIG).write_text(json.dumps(PARAMS, indent=2))


def _mismatch(root):
    write_pair(root)
    (root / CONFIG).write_text(json.dumps(dict(PARAMS, max_offset=6), indent=2))


def _garbage_pin(root):
    write_pair(root)
    (root / PIN).write_text("{garbage")


def _edited_pin(root):
    write_pair(root)
    pin = json.loads((root / PIN).read_text())
    pin["study_name"] = "edited"
    (root / PIN).write_text(json.dumps(pin))


@pytest.mark.parametrize("action,why", [
    (None, "no pin"), (_config_only, "no pin"), (_mismatch, "do not match"),
    (_garbage_pin, "not valid JSON"), (_edited_pin, "digest does not match"),
])
def test_p6_exit0_without_a_matching_pair_fails(step2, action, why):
    step2.action = action
    res = step2.agent.run_step(2, {})
    assert len(step2.dispatched) == 1
    assert res["success"] is False and res["error"].startswith("STEP2_PIN_PAIR_UNCHECKED: "), res
    assert why in res["error"], res
    assert res["reason_lines"] == [res["error"]]


def test_p6_old_pair_left_in_place_fails(step2):
    """A matching pair from before this run (the launcher exited 0 but wrote nothing) is not this run's."""
    write_pair(step2.root, study="old")
    os.utime(step2.root / CONFIG, (1, 1))   # older than the inputs: Step 2 is due
    step2.action = None
    res = step2.agent.run_step(2, {})
    assert len(step2.dispatched) == 1
    assert res["success"] is False and "not rewritten by this run" in res["error"], res


def test_p6_new_pair_over_old_pair_passes(step2):
    write_pair(step2.root, study="old")
    os.utime(step2.root / CONFIG, (1, 1))
    step2.action = lambda r: write_pair(r, study="new")
    res = step2.agent.run_step(2, {})
    assert res.get("success", True) is not False, res
    assert json.loads((step2.root / PIN).read_text())["study_name"] == "new"


def test_p6_nonzero_exit_keeps_its_own_failure(step2):
    step2.rc = 5
    res = step2.agent.run_step(2, {})
    assert res["success"] is False and res["return_code"] == 5 and "STEP2_PIN" not in str(res)


def test_p6_other_steps_not_checked(step2):
    """This one file only: no other step is pair-checked (the module is called for step 2 only)."""
    src = (ROOT / "agents" / "watcher_agent.py").read_text()
    calls = [l for l in src.splitlines() if "_b35.pair_error(" in l or "_b35.argv_carries_pin(" in l]
    assert len(calls) == 2
    assert src.count("if step == 2:  # [B35 B8/P1]") == 2


# ----------------------------------------------------------------------------- P5 type
def test_p5_type_recorded_strict_bool_and_no_registry_spec():
    from agents import watcher_applied_types as t
    from agents import watcher_applied_record as r
    spec = t.spec_for(2, "step2_config_pin")
    assert spec == {"t": "bool"}
    assert r.typed_value(spec, True)[0] is True
    for bad in ("true", "false", 1, 0, "pin"):
        assert r.typed_value(spec, bad)[0] is False, bad
    reg = (ROOT / "agents" / "registry" / "parameter_registry.py").read_text()
    assert "step2_config_pin" not in reg and "step2-config-mode" not in reg   # B34 registers it


@pytest.mark.parametrize("value,cmd_tail,disp", [
    (True, PIN_TOKENS, "in_argv"), (True, [], "unresolved"), (False, [], "suppressed_flag"),
])
def test_p5_applied_record_sees_the_route(tmp_path, value, cmd_tail, disp):
    """The applied-values record resolves the key against the built argv, not 'filtered:not_routed'."""
    from agents import watcher_applied_record as r
    man = json.loads((ROOT / "agent_manifests" / "scorer_meta.json").read_text())
    rec = r.AppliedRecorder(tmp_path)
    rec._prev = {}
    ctx = r._Dispatch(2, 1, "ln-b35", [r._Offer("o1", "operator", "step2_config_pin", value, "offered")], None)
    defaults = man["default_params"]
    final = dict(defaults, step2_config_pin=value)
    items = rec._resolve(ctx, defaults, final, {"step2_config_pin": value},
                         ["bash", SCRIPT, "100"] + cmd_tail, man, {})
    got = [it["disp"] for it in items if it["key"] == "step2_config_pin"]
    assert got == [disp], items


# Fix round 1 (s569a, s566a's G1): the refusal is recorded by its own name; the names that were there keep theirs.
R1_NAMES_BEFORE = (
    "execution_set", "preflight_hard_failure", "dataset_authority_p0_5", "freshness_hard_failure",
    "freshness_skip", "step1_search_lookup_failed", "step1_no_open_search", "step1_search_complete",
    "step1_search_mismatch", "seed_domain_preflight", "step1_search_id_not_routed",
    "step1_unauthorized_warm_start_pin", "step1_partial_warm_start_pin", "exception", "other")


@pytest.mark.parametrize("blocked_by,recorded", [(n, n) for n in R1_NAMES_BEFORE + ("step2_pin_not_routed",)]
                         + [("safety_halt", "other"), ("step2_pin_not_routed_x", "other"), (None, "other")])
def test_r1_block_reason_recorded_by_name(tmp_path, blocked_by, recorded):
    """The recorder's real dispatch wrapper, with a step that returns a refusal; the rows it writes are read back."""
    from agents import watcher_applied_record as r
    rec = r.AppliedRecorder(str(tmp_path / "rec"), 2.0, run_id="s569a")
    rec._pending[2] = [r._Offer("o1", "operator", "step2_config_pin", False, "offered")]
    res = {"success": False, "error": "fixture", "blocked_by": blocked_by}
    assert rec.dispatch(lambda *a, **k: res, SimpleNamespace(), 2, {"step2_config_pin": False}) is res
    rows = [json.loads(line) for p in (tmp_path / "rec").rglob("*.jsonl") for line in p.read_text().splitlines()]
    assert rows and {row["disposition"] for row in rows} == {"blocked:" + recorded}, rows


# ----------------------------------------------------------------------------- P3 shell (real parser)
def parser_only(tmp_path: Path) -> Path:
    """The real launcher text up to its first side effect (the input check), then print the mode."""
    lines = (ROOT / SCRIPT).read_text().splitlines(keepends=True)
    cut = next(i for i, l in enumerate(lines) if l.startswith('echo "Verifying Step 2 input binding'))
    p = tmp_path / "parser_only.sh"
    p.write_text("".join(lines[:cut]) + 'echo "MODE=$STEP2_CONFIG_MODE TRIALS=$TRIALS"\n')
    return p


def run_parser(tmp_path, *args):
    p = parser_only(tmp_path)
    before = sorted(x.name for x in tmp_path.iterdir())
    r = subprocess.run(["bash", str(p), *args], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert sorted(x.name for x in tmp_path.iterdir()) == before   # no file written
    return r


@pytest.mark.parametrize("args,mode", [
    ((), "off"), (("5",), "off"), (("5", "--step2-config-mode", "pin"), "pin"),
    (("--step2-config-mode", "off"), "off"),
    (("5", "--step2-config-mode", "pin", "--step2-config-mode", "pin"), "pin"),
    (("5", "--step2-config-mode", "off", "--step2-config-mode", "off"), "off"),
    (("5", "--unrelated-flag"), "off"),      # other unknown arguments: as before (dropped)
])
def test_p3_shell_accepts(tmp_path, args, mode):
    r = run_parser(tmp_path, *args)
    assert r.returncode == 0, r.stderr
    assert f"MODE={mode} " in r.stdout


@pytest.mark.parametrize("args,text", [
    (("--step2-config-mode", "false"), "must be off or pin"),
    (("--step2-config-mode", "0"), "must be off or pin"),
    (("--step2-config-mode", "yes"), "must be off or pin"),
    (("--step2-config-mode", "Pin"), "must be off or pin"),
    (("--step2-config-mode", ""), "must be off or pin"),
    (("5", "--step2-config-mode"), "needs a value"),
    (("--step2-config-mode", "pin", "--step2-config-mode", "off"), "given twice with different values"),
    (("--step2-config-mode", "off", "--step2-config-mode", "pin"), "given twice with different values"),
    (("--step2-config-mode=pin",), "unknown option"),
    (("5", "--step2-config-pin"), "unknown option"),
    (("5", "--step2_config_mode", "pin"), "unknown option"),
    (("5", "--step2-config-mod", "pin"), "unknown option"),
    (("--config-mode", "pin"), "unknown option"),
])
def test_p3_shell_usage_errors(tmp_path, args, text):
    r = run_parser(tmp_path, *args)
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
    assert text in r.stderr and "MODE=" not in r.stdout


# ----------------------------------------------------------------------------- P2 nothing built
def _load_base_watcher(tmp_path):
    src = subprocess.run(["git", "-C", str(ROOT), "show", "ffdec6d:agents/watcher_agent.py"],
                         check=True, capture_output=True).stdout
    p = tmp_path / "watcher_base_b35.py"
    p.write_bytes(src)
    spec = importlib.util.spec_from_file_location("watcher_base_b35", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("case", ["missing", "fresh", "stale", "fresh_no_pin", "input_missing"])
def test_p2_step2_freshness_unchanged(step2, tmp_path_factory, monkeypatch, case):
    base = _load_base_watcher(tmp_path_factory.mktemp("b35base"))
    monkeypatch.setattr(base, "REPO_ROOT", str(step2.root))
    if case in ("fresh", "stale", "fresh_no_pin"):
        if case == "fresh_no_pin":
            (step2.root / CONFIG).write_text(json.dumps(PARAMS))
        else:
            write_pair(step2.root)
        t = 5 if case == "stale" else 20
        os.utime(step2.root / CONFIG, (t, t))
    if case == "input_missing":
        (step2.root / "train_history.json").unlink()
    assert wa.check_output_freshness(2) == base.check_output_freshness(2)


def test_p2_fresh_output_still_skips_without_a_pin(step2):
    (step2.root / CONFIG).write_text(json.dumps(PARAMS))
    os.utime(step2.root / CONFIG, (20, 20))
    res = step2.agent.run_step(2, {})
    assert res.get("skipped") is True and step2.dispatched == []


# ----------------------------------------------------------------------------- KEEP
B119_MANIFEST_ENTRIES = (
    b'    "apply_compare_k_folds": {\n      "type": "bool",\n      "default": true,\n'
    b'      "description": "[B119] Pass the parent CV fold request to every Step 5 compare child"\n    },\n',
    b'    "apply_compare_k_folds": true,\n')
B137_MANIFEST_ENTRIES = (
    b',\n    "rescore_margin_s": null',)


def test_keep_other_manifests_have_no_bool_flag_args_and_apply_off():
    for fn in ("full_scoring.json", "reinforcement.json", "prediction.json", "ml_meta.json",
               "window_optimizer.json", "trse.json"):
        m = json.loads((ROOT / "agent_manifests" / fn).read_text())
        assert "bool_flag_args" not in m, fn
        assert m.get("default_params", {}).get("step2_apply") in (None, "off"), fn
    for fn in ("full_scoring.json", "reinforcement.json", "prediction.json"):
        now = (ROOT / "agent_manifests" / fn).read_bytes()
        if fn == "full_scoring.json":    # [B137] its one entry out first, there exactly once, word for word
            for entry in B137_MANIFEST_ENTRIES:
                assert now.count(entry) == 1, entry
                now = now.replace(entry, b"")
        if fn == "reinforcement.json":   # [B119] its two entries out first, each there exactly once, word for word
            # [M1 item 54] and the holdout file Step 5 of the loop is given
            for entry in (*B119_MANIFEST_ENTRIES, b'    "holdout_history": null,\n',
                          b',\n    "training_curves": false'):  # [B128 c]
                assert now.count(entry) == 1, entry
                now = now.replace(entry, b"")
        base = subprocess.run(["git", "-C", str(ROOT), "show", f"ffdec6d:agent_manifests/{fn}"],
                              check=True, capture_output=True).stdout
        if fn == "prediction.json":  # [B204] Step 6 reads Step 3's scored rows: these two values and nothing else
            old = b'"survivor_source": null,\n        "survivors_scored": null\n'
            assert base.count(old) == 1
            base = base.replace(old, b'"survivor_source": "scored",\n'
                                b'        "survivors_scored": "survivors_with_scores.json"\n')
            entry = b',\n        "strict_inputs": "on"'  # [item 50] on since its landing; out first, word for word
            assert now.count(entry) == 1
            now = now.replace(entry, b"")
        assert now == base, fn
    gate = json.loads((ROOT / "configs" / "walk_forward_gate.json").read_text())
    assert gate.get("apply") == "off"


def test_keep_step3_argv_as_base(monkeypatch, tmp_path, tmp_path_factory):
    """Step 3 through NEW and BASE WATCHER, same synthetic inputs: byte-identical argv."""
    base = _load_base_watcher(tmp_path_factory.mktemp("b35base3"))
    man = ROOT / "agent_manifests" / "full_scoring.json"
    (tmp_path / "agent_manifests").mkdir()
    (tmp_path / "agent_manifests" / man.name).write_bytes(man.read_bytes())
    for name in json.loads(man.read_text())["required_inputs"]:
        (tmp_path / name).write_text("[1]")
    monkeypatch.chdir(tmp_path)
    got = []
    for mod in (wa, base):
        monkeypatch.setattr(mod, "REPO_ROOT", str(tmp_path))
        a = mod.WatcherAgent.__new__(mod.WatcherAgent)
        a.config = SimpleNamespace(force_steps=set(), manifests_dir=str(tmp_path / "agent_manifests"),
                                   get_step_timeout_minutes=lambda step: 1)
        a._ensure_execution_set = lambda params: None
        a._run_preflight_check = lambda step: (True, "fixture")
        seen = []
        a._run_step_streaming = lambda cmd, step, t, seen=seen: (
            seen.append(list(cmd)) or subprocess.CompletedProcess(cmd, 3, stdout="", stderr=""))
        a.run_step(3, {})
        got.append(seen)
    assert got[0] == got[1] and len(got[0]) == 1
    assert "--step2-apply" not in got[0][0]


def test_keep_direct_launcher_default_is_off(tmp_path):
    r = run_parser(tmp_path, "100")
    assert r.returncode == 0 and "MODE=off " in r.stdout
