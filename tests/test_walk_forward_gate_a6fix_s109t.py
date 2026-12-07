"""s109t: item 7 Lane 1 root fix of s109s attack 6 (A6-1, A6-2).

Root: governed_config(..., committed=False) reloaded whatever file the caller's dict named and
skipped F5. The parameter is gone: governed_config always runs F5 first
(agents/walk_forward_gate.py governed_config), and the CLI runs F5 before every mode but --stop
(scripts/walk_forward_gate.py run()). Each test below holds one closed entry point: under a NAMED
config (one key changed from the committed config, F5 refuses it) the entry point is refused
CONFIG_NOT_COMMITTED and writes nothing. Mutants: docs/drafts/item7_v1/fixt_s109t/mutants_s109t.py.
Synthetic data and the blind suite's doubles only; no real draw value is read or printed.
"""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
from test_walk_forward_gate_blind import root, scen  # noqa: F401,E402  fixtures only
import test_walk_forward_gate_blind as B  # noqa: E402

G = B.wfg()
IO = B.io()
CODE = "CONFIG_NOT_COMMITTED"


def _named(s, root):
    raw = json.loads(s.cfg_path.read_text())
    raw["verdict_release"] = "full"            # not in named_config_free_keys (committed [])
    p = root / "named_a6fix.json"
    p.write_text(json.dumps(raw, indent=1, sort_keys=True))
    return p


def _snap(s):
    j, ins = Path(s.paths.journal), Path(s.paths.inspected)
    return (j.read_bytes() if j.is_file() else None, ins.read_bytes() if ins.is_file() else None)


def _refused(fn):
    with pytest.raises(IO.GateError) as ei:
        fn()
    e = ei.value
    code = getattr(e, "code", None) or getattr(e, "reason", None)
    assert code == CODE or CODE in str(e), f"refused {code!r}, not {CODE}: {e}"


SITES = {
    "seed_inspected": lambda s, c, r: G.seed_inspected(s.paths, c),
    "sync_closed_slices": lambda s, c, r: G.sync_closed_slices(s.paths, c),
    "reconcile_open_tries": lambda s, c, r: G.reconcile_open_tries(s.paths, c),
    "read_sealed": lambda s, c, r: G.read_sealed(s.paths, c, s.slice, reason="a6fix"),
    "set_intake_state": lambda s, c, r: G.set_intake_state(s.paths, c, "LIVE_INTAKE"),
    "intake_poll": lambda s, c, r: G.intake_poll(s.paths, c, r / "loop_runs"),
    "serve": lambda s, c, r: G.serve(s.paths, c, poll_seconds=0.0, max_cycles=1),
    "test_once": lambda s, c, r: G.test_once(s.paths, c, B.challenger_retrain(s.slice)),
}


@pytest.mark.parametrize("site", sorted(SITES))
def test_T6_entry_point_refuses_a_named_config_and_writes_nothing(scen, root, site):
    """Each former committed=False entry point runs F5 before anything else. serve/test_once:
    the instance lock is held, so a lock taken before F5 would show LOCK_BUSY instead."""
    s = scen()
    (root / "loop_runs").mkdir(exist_ok=True)
    cfg2 = G.load_gate_config(_named(s, root))
    before = _snap(s)
    if site in ("serve", "test_once"):
        with IO.instance_lock(s.paths, role="t6_holder"):
            _refused(lambda: SITES[site](s, cfg2, root))
    else:
        _refused(lambda: SITES[site](s, cfg2, root))
    assert _snap(s) == before, f"{site} wrote gate state under a named config"


def test_T6_control_committed_config_runs(scen, root):
    s = scen()
    (root / "loop_runs").mkdir(exist_ok=True)
    G.seed_inspected(s.paths, s.cfg)
    G.sync_closed_slices(s.paths, s.cfg)
    assert G.reconcile_open_tries(s.paths, s.cfg) == []
    G.intake_poll(s.paths, s.cfg, root / "loop_runs")
    G.read_sealed(s.paths, s.cfg, s.slice, reason="a6fix")
    assert G.status(s.paths, s.cfg)["slices"][s.slice]["state"] == "CLOSED"


CLI_MODES = {
    "status": ["--status"],
    "reconcile": ["--reconcile"],
    "read_sealed": ["--read-sealed", "--slice", "{slice}", "--reason", "a6fix"],
    "rollback": ["--rollback", "--reason", "a6fix"],
    "clear_stop": ["--clear-stop", "--reason", "a6fix"],
    "restore_active": ["--restore-active", "--reason", "a6fix"],
    "adopt_journal_head": ["--adopt-journal-head", "--reason", "a6fix"],
    "cancel_intent": ["--cancel-intent", "no_such_decision", "--reason", "a6fix"],
    "calibrate": ["--calibrate", "--blocks", "50,50"],
    "serve": ["--serve", "--max-cycles", "1", "--poll-seconds", "0"],
    "test": ["--test", "{challenger}"],
}


@pytest.mark.parametrize("mode", sorted(CLI_MODES))
def test_T6_cli_runs_F5_before_every_mode(scen, root, mode, capsys):
    import scripts.walk_forward_gate as CLI
    s = scen()
    ch = root / "ch.json"
    ch.write_text(json.dumps(B.challenger_retrain(s.slice)))
    named = _named(s, root)
    argv = [a.format(slice=s.slice, challenger=ch) for a in CLI_MODES[mode]]
    before = _snap(s)
    rc = CLI.main(["--config", str(named)] + argv)
    err = capsys.readouterr().err
    assert rc == 2 and CODE in err, f"--{mode} under a named config: rc={rc}; {err[-400:]}"
    assert _snap(s) == before, f"--{mode} wrote gate state under a named config"


def test_T6_control_cli_committed_status_and_named_stop(scen, root, capsys):
    """Controls: --status under the committed config runs; --stop (the one stop switch, P-8)
    is exempt from F5 and still writes STOP under a named config."""
    import scripts.walk_forward_gate as CLI
    s = scen()
    assert CLI.main(["--config", str(s.cfg_path), "--status"]) == 0
    assert CLI.main(["--config", str(_named(s, root)), "--stop", "--reason", "a6fix",
                     "--who", "t6"]) == 0
    assert IO.stop_present(s.paths)
