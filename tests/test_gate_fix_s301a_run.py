"""[s301a] B1 through a full case R try: the gate and the blind suite's wf double (fake_wf.py).
Kept apart from tests/test_gate_fix_s301a.py because the u2 harness installs module doubles this
suite must not see. Run: python -m pytest tests/test_gate_fix_s301a_run.py --basetemp <worktree>/data/...
CPU, synthetic only; roots under ~/.cache/tfm_wf_gate_blind (the blind suite's), removed after.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_walk_forward_gate_blind as B  # noqa: E402

root = B.root          # the blind suite's fixtures, reused
scen = B.scen


def test_B1_case_R_run_names_the_warmup(scen):
    """The declaration records the warm-up block (ending at the first origin); the pass record
    (gate_result retrain_arms) names its length. The next test: a driver that reports another
    warm-up block ends the try as ERROR (ARMS_MISMATCH)."""
    s = scen()
    s.plant_hits(set(range(0, 1200, 3)), set(range(0, 1200, 2)))
    s.write_plan()
    err, ended, gr = s.run()
    assert err is None, err
    decl = json.loads((Path(s.paths.tries) / s.slice / "1" / "declaration.json").read_bytes())
    wb = decl["retrain"]["warmup_block"]
    assert wb["end_index"] == s.start and wb["rows"] == wb["end_index"] - wb["start_index"] > 0
    assert abs(wb["rows"] - decl["retrain"]["cadence_draws"]) <= decl["retrain"]["max_stray_draws"]
    assert gr["retrain_arms"]["warmup_block_length"] == wb["rows"]
    assert gr["retrain_arms"]["block_lengths_tested"] == decl["retrain"]["block_lengths_tested"]


def test_B1_case_R_run_refuses_a_moved_warmup(scen):
    s2 = scen()
    s2.plant_hits(set(), set())
    s2.write_plan(warmup_shift=1)
    err2, ended2, gr2 = s2.run()
    assert len(ended2) == 1 and ended2[0]["verdict"] == "ERROR", (err2, ended2)
    why = str(err2) if err2 is not None else str((gr2 or {}).get("error"))
    assert "warm-up block" in why, why


def test_B1_entitlement_names_the_warmup_length(scen):
    s = scen()
    B.apply_mod().record_entitlement(s.paths, s.cfg, cadence_draws=300, trigger_policy="counter",
                                     due_rule="counter", state="standing", slice="A", try_index=1,
                                     block_lengths_tested=[300], warmup_block_length=299)
    ent = [r for r in B.journal(s.paths) if r.get("type") == "ENTITLEMENT"]
    assert ent[-1]["warmup_block_length"] == 299 and ent[-1]["block_lengths_tested"] == [300]
