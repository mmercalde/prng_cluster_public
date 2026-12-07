"""Item 7 Lane 1: tests for the owner's answers to the 19 questions (task s104a).
Ruling: logs/e2e_session/OWNER_RULING_item7_19q_20261205.txt (sha256 3ed677a5467480732de1ada4a86c7260d9533836c1e693dcefef809586730ab6).

Each test asserts the behaviour the ruling names; each names the mutant it kills (report
docs/drafts/item7_v1/READY_ITEM7_OWNER_ANSWERS_20261205.md, test table). Synthetic data only:
hit bits, row indices and fake values; no draw value is read or printed.
Run with --basetemp outside /tmp (the gate refuses a state root under /tmp).
"""
import json
import sys
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402
from unit_isolation import real, real_units  # noqa: E402,F401  real U3/U4 units in every test

G, S = harness.load_gate()
COMMITTED = TREE / "configs" / "walk_forward_gate.json"


# ----------------------------------------------------------------------------- F2 --------
def _decl():
    s = {"step2_apply": "off", "step2_config": None}
    return {"incumbent": {"settings": dict(s)}, "challenger_settings": dict(s)}


def _arm(s2_ok="absent", dr="absent"):
    s2 = {"apply": "off", "config_blob_sha256": None}
    if s2_ok != "absent":
        s2["ok"] = s2_ok
    a = {"arm_id": "challenger", "role": "challenger", "step2": s2}
    if dr != "absent":
        a["device_readback"] = dr
    return a


@pytest.mark.parametrize("s2_ok,dr", [
    ("absent", {"ok": True}),            # no step2.ok at all (was admitted before F2)
    (False, {"ok": True}), ("true", {"ok": True}), (1, {"ok": True}),
    (True, "absent"),                    # no device_readback (was admitted before F2)
    (True, {"step3": "cpu"}),            # device_readback without ok (was admitted before F2)
    (True, {"ok": False}), (True, {"ok": "yes"}), (True, ["ok"]),
])
def test_s104a_F2_absent_or_not_true_ok_flag_refused(s2_ok, dr):
    """[owner F2] a wf run whose arm carries no `ok` flag, or one that is not exactly True, is
    refused ARMS_MISMATCH (step2.ok: G07; device_readback.ok: G29). Kills: the s99f4 form
    `if "ok" in s2 and ...` / `if isinstance(dr, dict) and "ok" in dr and ...`."""
    with pytest.raises(G.ArmsMismatch) as e:
        G._check_arm_step2(_decl(), _arm(s2_ok, dr), 0)
    assert "ok" in str(e.value), e.value


def test_s104a_F2_control_both_flags_true_admitted():
    G._check_arm_step2(_decl(), _arm(True, {"ok": True}), 0)


# ----------------------------------------------------------------------------- F3 --------
import os  # noqa: E402
import subprocess  # noqa: E402

CLI = TREE / "scripts" / "walk_forward_gate.py"


def _cli(cfg_path, *argv):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E2E_", "WF_GATE_HOOK"))}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # [s109t A6] the CLI runs F5 first; the sandbox config stands in for the committed one
    sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate"))
    from cli_as_committed import as_committed
    p = subprocess.run(as_committed([sys.executable, "-B", str(CLI), "--config", str(cfg_path)]
                                    + list(argv), cfg_path),
                       capture_output=True, text=True, env=env, timeout=300)
    return p.returncode, p.stdout + p.stderr


def test_s104a_F3_cli_adopt_journal_head_needs_a_reason_and_is_the_only_way_out():
    """[owner F3] a journal whose head mark is missing is refused by every command (the real U3
    reconcile reads the journal first); `--adopt-journal-head` without a (non-blank) reason is
    refused and changes nothing; with a reason it journals one JOURNAL_HEAD_ADOPTED line carrying
    the reason, and the next command runs. Kills: dropping the CLI reason check; running
    reconcile before the adopt branch; adopting automatically when the mark is absent."""
    sb = harness.Sandbox("s104a_f3")
    cfg = G.load_gate_config(sb.cfg_path)
    io = G._io()
    paths = io.gate_paths(cfg, harness.REPO)
    with io.journal_lock(paths, timeout_s=5):
        io.journal_append(paths, {"type": "INTENT", "decision_id": "d1"})
        io.journal_append(paths, {"type": "ABORTED", "decision_id": "d1"})
    os.unlink(io.journal_head_path(paths))                      # a state folder without a mark
    before = Path(paths.journal).read_bytes()
    rc, out = _cli(sb.cfg_path, "--status")
    assert rc == 2 and "JOURNAL_HEAD_MISMATCH" in out, out[-800:]
    for bad in ([], ["--reason", "  "]):
        rc, out = _cli(sb.cfg_path, "--adopt-journal-head", *bad)
        assert rc == 2 and "needs --reason" in out, out[-800:]
        assert Path(paths.journal).read_bytes() == before and not io.journal_head_path(paths).exists()
    rc, out = _cli(sb.cfg_path, "--status")
    assert rc == 2 and "JOURNAL_HEAD_MISMATCH" in out, "the refusal does not lift by itself"
    rc, out = _cli(sb.cfg_path, "--adopt-journal-head", "--reason", "journal checked by hand")
    assert rc == 0, out[-800:]
    recs = io.journal_read(paths)
    assert recs[-1]["type"] == "JOURNAL_HEAD_ADOPTED" and recs[-1]["who"] == "owner"
    assert recs[-1]["reason"] == "journal checked by hand" and recs[-1]["adopted_lines"] == 2
    rc, out = _cli(sb.cfg_path, "--status")
    assert rc == 0, out[-800:]
    sb.cleanup()


# ----------------------------------------------------------------------------- F5 --------
def _journal_lines(paths):
    p = Path(paths.journal)
    return p.read_bytes().splitlines() if p.is_file() else []


def test_s104a_F5_try_under_a_non_committed_config_refused_before_declaring(monkeypatch):
    """[owner F5] the gate run under a config whose reservation is not the committed one
    (gate_reservation.default_config_path()) is refused RESERVATION_INVALID before any journal
    line: no try is declared or spent. Control: the same config standing in for the committed
    one declares the try. Kills: removing the declare_try check (the try would be declared and
    only its wf child would refuse, spending it as ERROR)."""
    sb = harness.Sandbox("s104a_f5_decl")
    cfg = G.load_gate_config(sb.cfg_path)
    io = G._io()
    paths = io.gate_paths(cfg, harness.REPO)
    with pytest.raises(G.TryRefused) as e:
        G.declare_try(paths, cfg, sb.challenger())
    assert "RESERVATION_INVALID" in str(e.value), e.value
    assert not [ln for ln in _journal_lines(paths) if b"TRY_DECLARED" in ln]
    harness.stand_in_committed(monkeypatch, sb.cfg_path)
    d = G.declare_try(paths, cfg, sb.challenger())
    assert isinstance(d, dict)
    assert [r["type"] for r in io.journal_read(paths)].count("TRY_DECLARED") == 1
    sb.cleanup()


def _hook_cfg(sb, name, **over):
    raw = json.loads(Path(sb.cfg_path).read_bytes())
    for k, v in over.items():
        raw[k] = dict(raw[k], **v) if isinstance(v, dict) else v
    p = sb.root / name
    p.write_text(json.dumps(raw, indent=1))
    return p


def test_s104a_F5_hook_horizon_tied_to_the_committed_config_and_the_survivor_file(monkeypatch):
    """[owner F5] search_input_horizon (wf's hook): (a) a hook-named config with another
    horizon_source is refused RESERVATION_INVALID; (b) a hook-named config whose
    consumer.survivor_generation_dir is another generation (not the NPZ's) is refused
    HORIZON_UNKNOWN; (c) a generation whose provenance artifact_sha256 is not the NPZ's sha256
    is refused HORIZON_UNKNOWN. Control: the committed sandbox config returns the horizon.
    Kills: dropping require_committed_reservation in the hook (a), dropping
    _require_generation_is_survivor_npz (b, c)."""
    sb = harness.Sandbox("s104a_f5_hook")
    harness.stand_in_committed(monkeypatch, sb.cfg_path)
    npz_sha = harness.sha_file(sb.npz)

    def hook(cp):
        monkeypatch.setenv(G.HOOK_CONTEXT_ENV, json.dumps({"config_path": str(cp)}))
        return G.search_input_horizon(str(sb.npz), npz_sha, sb.ds_sha)

    h0 = hook(sb.cfg_path)
    assert isinstance(h0, int) and h0 <= 1200, h0                        # control
    other_hs = next(x for x in G.ENUMS["horizon_source"] if x != sb.cfg_raw["horizon_source"])
    with pytest.raises(Exception) as e:                                   # (a)
        hook(_hook_cfg(sb, "hs.json", horizon_source=other_hs))
    assert "RESERVATION_INVALID" in str(e.value), e.value
    other = sb.u4fx.add_generation(sb.run, "gen-other", npz_bytes=b"other survivors",
                                   search_space=sb.u4fx.pinned_space(100, 400, ["midday", "evening"]),
                                   dataset_sha=sb.ds_sha)
    cp_other = _hook_cfg(sb, "gen.json", consumer={"survivor_generation_dir": str(other)})
    with pytest.raises(G.GateError) as e:                                 # (b)
        hook(cp_other)
    assert "HORIZON_UNKNOWN" in str(e.value) and "artifact_sha256" in str(e.value), e.value
    prov = Path(sb.gen) / "provenance.json"
    body = prov.read_bytes()
    pj = json.loads(body)
    assert pj.get("artifact_sha256") == npz_sha, "fixture: the generation is the NPZ's"
    prov.write_text(json.dumps(dict(pj, artifact_sha256="0" * 64)))
    with pytest.raises(G.GateError) as e:                                 # (c)
        hook(sb.cfg_path)
    assert "HORIZON_UNKNOWN" in str(e.value), e.value
    prov.write_bytes(body)
    assert hook(sb.cfg_path) == h0
    sb.cleanup()


# ----------------------------------------------------------------------------- R8 --------
def test_s104a_R8_skipped_draws_unit_unknown_block_and_missing_rows(tmp_path):
    """[owner R8] skipped_draws: a target without a `graded` row in BOTH arms counts (missing
    row, pending, abstained); a block whose grade was never produced counts null and makes the
    total null (not 0). Synthetic rows: indices and statuses only."""
    def pd(name, rows):
        d = tmp_path / name
        d.mkdir()
        (d / "per_draw.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return {"out_dir": str(d)}
    arms = [{"role": "challenger", "arm_id": "challenger"}, {"role": "incumbent", "arm_id": "incumbent"}]
    o0 = {"origin": 0, "b_i": 0, "b_next": 4, "arms": arms}
    o1 = {"origin": 1, "b_i": 4, "b_next": 8, "arms": arms}
    g = lambda arm, t, st="graded": {"arm_id": arm, "combined_index": t, "status": st}  # noqa: E731
    gidx = {("challenger", 0): pd("c0", [g("challenger", 0), g("challenger", 1, "pending"),
                                          g("challenger", 3)]),
            ("incumbent", 0): pd("i0", [g("incumbent", t) for t in range(4)] +
                                 [g("challenger", 2)])}         # a row of another arm counts not
    assert G.skipped_draws([o0], gidx) == {"count": 2, "blocks": [
        {"origin": 0, "block": [0, 4], "count": 2}]}            # t1 pending, t2 missing
    assert G.skipped_draws([o0, o1], gidx) == {"count": None, "blocks": [
        {"origin": 0, "block": [0, 4], "count": 2}, {"origin": 1, "block": [4, 8], "count": None}]}


# ----------------------------------------------------------------------------- R1 --------
def test_s104a_R1_committed_state_root_is_the_shared_folder():
    """[owner R1] the committed gate config names the one shared gate state folder
    /home/michael/tfm_gate_state (absolute, outside every tree); loading the config and resolving
    its paths creates nothing (the folder is made by the owner's first gate command, not here).
    Kills: the committed state_root left null or changed."""
    raw = json.loads(COMMITTED.read_bytes())
    assert raw["state_root"] == "/home/michael/tfm_gate_state"
    existed = Path(raw["state_root"]).exists()
    cfg = G.load_gate_config(COMMITTED)
    assert G.require_state_root(cfg) == "/home/michael/tfm_gate_state"
    paths = G._io().gate_paths(cfg, harness.REPO)
    assert str(paths.root) == "/home/michael/tfm_gate_state"
    assert Path(raw["state_root"]).exists() == existed, "a test created the shared state folder"
