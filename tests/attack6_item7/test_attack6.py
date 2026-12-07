"""s109s attack 6 on item 7 Lane 1: re-attack of s109p's fix pass 3 (root rule governed_config).

test_A6_* assert the CORRECT behaviour, so they FAIL when the fix has a gap (the failure is the
finding). test_C6_* are controls and PASS.

The gap attacked: governed_config(..., committed=False) (agents/walk_forward_gate.py:464-525)
reloads whatever file the caller's dict names in _config_path and never runs F5
(require_committed_config). Eight public entry points use it (READY_ITEM7_FIXPASS3 §2.1). Two of
them decide gate state from that file:
  - read_sealed (:2347): the SLICE_EXPOSURE_READ span comes from the caller's file;
  - reconcile_open_tries (:2300) -> _end_try (:1981): the published verdict of a crashed try
    comes from the caller's file's verdict_release. test_once/serve (:2625, :2646) and the
    CLI --reconcile / --test (scripts/walk_forward_gate.py) reach it first.

Run from the tree root with the lane runner (tmp/one.sh: absent AGENT_HALT_PATH lane path, v4
backup): tmp/one.sh attack6 tests/attack6_item7/test_attack6.py
Synthetic data and the blind suite's child doubles only. No real draw value is read or printed.
"""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests"))
from test_walk_forward_gate_blind import root, scen  # noqa: F401,E402  fixtures only
import test_walk_forward_gate_blind as B  # noqa: E402

G = B.wfg()
IO = B.io()


def _code(e):
    return getattr(e, "code", None) or getattr(e, "reason", None) or type(e).__name__


def _named(s, root, name, edit):
    raw = json.loads(s.cfg_path.read_text())
    edit(raw)
    p = root / name
    p.write_text(json.dumps(raw, indent=1, sort_keys=True))
    return p


def _shift_slice(s):
    def edit(raw):
        sl = raw["slices"][s.slice]
        sl["start"], sl["end"] = sl["start"] + 1, sl["end"] + 1
    return edit


def _release_full(raw):
    raw["verdict_release"] = "full"


class _Crash(BaseException):
    pass


def _crashed_try(s, monkeypatch, kind="null"):
    """A try that computed its result in full (gate_result.json written by run_try itself) and
    crashed before TRY_ENDED, under the committed config."""
    inc, ch = B._scenario_sets(kind, s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    decl = G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    real = G._end_try

    def boom(*a, **k):
        raise _Crash()
    monkeypatch.setattr(G, "_end_try", boom)
    with pytest.raises(_Crash):
        G.run_try(s.paths, s.cfg, decl)
    monkeypatch.setattr(G, "_end_try", real)
    td = Path(s.paths.tries) / str(decl["slice"]) / str(decl["try_index"])
    gr = json.loads((td / "gate_result.json").read_bytes())
    assert gr["verdict"] != "PASS" and not [r for r in IO.journal_read(s.paths)
                                             if r.get("type") == "TRY_ENDED"]
    return decl, gr["verdict"]


def _ended(s, decl):
    return [r for r in IO.journal_read(s.paths) if r.get("type") == "TRY_ENDED"
            and r.get("slice") == decl["slice"] and r.get("try_index") == decl["try_index"]]


# ===================================================================== A6-1 read_sealed
@pytest.mark.parametrize("via", ["api", "cli"])
def test_A6_1_sealed_read_under_a_named_config_does_not_close_the_slice(scen, root, via):
    """read_sealed rebinds cfg with committed=False (:2353): a NAMED config (not the committed
    one; F5 would refuse it) with slice S's span moved by one draw is loaded and used. The
    SLICE_EXPOSURE_READ line is written with the NAMED span (:2360-2363), while the sealed
    detail returned is S's own try folder (keyed by name, :2366-2371). Under the committed
    config, _slice_view (:563) never matches that span, so S stays OPEN to promotional tries
    after its sealed detail was read (Q1)."""
    s = scen()
    named = _named(s, root, "named_shift.json", _shift_slice(s))
    try:
        if via == "api":
            out = G.read_sealed(s.paths, G.load_gate_config(named), s.slice, reason="attack6")
            assert out["slice"] == s.slice
        else:
            import scripts.walk_forward_gate as CLI
            rc = CLI.main(["--config", str(named), "--read-sealed", "--slice", s.slice,
                           "--reason", "attack6"])
            if rc != 0:
                print(f"\nCLI refused rc={rc}")
                return
    except IO.GateError as e:
        print(f"\nrefused {_code(e)}")
        return
    reads = [r for r in IO.journal_read(s.paths) if r.get("type") == "SLICE_EXPOSURE_READ"]
    st = G.status(s.paths, s.cfg)["slices"][s.slice]["state"]
    assert st == "CLOSED", (
        f"{via}: sealed detail of {s.slice} was read and journaled with span {reads[-1]['span']} "
        f"(committed span {[s.start, s.end]}); under the committed config the slice is {st}")


def test_C6_1_control_sealed_read_under_the_committed_config_closes(scen, root):
    s = scen()
    G.read_sealed(s.paths, s.cfg, s.slice, reason="attack6")
    assert G.status(s.paths, s.cfg)["slices"][s.slice]["state"] == "CLOSED"


# ============================================================ A6-2 reconcile publishes unmasked
@pytest.mark.parametrize("via", ["reconcile_open_tries", "test_once"])
def test_A6_2_reconcile_under_a_named_config_publishes_the_masked_verdict(scen, root, monkeypatch,
                                                                         via):
    """reconcile_open_tries rebinds with committed=False (:2304) and ends a crashed try with the
    verdict of its gate_result.json through _end_try (:2326), whose `published` is
    _published(cfg, verdict) (:584-587) from the NAMED file. The committed config says
    verdict_release continue_only (a non-PASS is published CONTINUE); a named file with
    verdict_release full publishes the four-valued verdict for good in the journal (status reads
    it). test_once (:2650-2654, the CLI --test path) runs reconcile_open_tries before
    declare_try's F5 refuses the named file, so the write is already done."""
    s = scen()
    decl, v = _crashed_try(s, monkeypatch)
    cfg2 = G.load_gate_config(_named(s, root, "named_full.json", _release_full))
    try:
        if via == "reconcile_open_tries":
            G.reconcile_open_tries(s.paths, cfg2)
        else:
            G.test_once(s.paths, cfg2, B.challenger_retrain(s.slice))
    except IO.GateError as e:
        print(f"\n{via} refused {_code(e)}")
    ended = _ended(s, decl)
    pub = [r.get("published") for r in ended]
    assert all(p in ("CONTINUE", "PASS") for p in pub), (
        f"{via}: crashed try (sealed verdict non-PASS) ended under a named config with "
        f"verdict_release full: journal published {pub}; the committed config releases CONTINUE")


def test_C6_2_control_reconcile_under_the_committed_config_publishes_continue(scen, root,
                                                                              monkeypatch):
    s = scen()
    decl, v = _crashed_try(s, monkeypatch)
    G.reconcile_open_tries(s.paths, s.cfg)
    assert [r.get("published") for r in _ended(s, decl)] == ["CONTINUE"]
