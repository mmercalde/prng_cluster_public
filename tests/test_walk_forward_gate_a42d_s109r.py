"""[s109r] Item 7 Lane 1, A4-2d (calibration seed shopping), OWNER RULING 2026-12-06 07:17,
option (a): the first calibration run in a state folder, of ANY geometry, fixes calibration_seed
for every later geometry in that folder (agents/walk_forward_gate._seed_fixed_mismatch, read
folder-wide). And one state folder per committed config: a calibration made in, or looked up in,
gate paths that are not the committed config's state_root is refused / not passed
(require_config_state_folder), so a fresh folder cannot give a fresh seed.

Statistics stubbed (s109n's _fake_calibrate: only the named seeds pass). Synthetic data only; no
real draw value is read or printed. The WATCHER halt file points at an absent per-test path.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
from test_walk_forward_gate_blind import root  # noqa: F401,E402  fixture only
import test_walk_forward_gate_blind as B  # noqa: E402
import test_walk_forward_gate_fixpass2_s109n as N  # noqa: E402

G = B.wfg()
IO = B.io()
SLICE_A = N.SLICE_A_BLOCKS
SLICE_B = [628] * 8                      # another geometry under the same committed config


@pytest.fixture(autouse=True)
def _no_host_halt(monkeypatch, tmp_path):
    monkeypatch.setattr(IO, "AGENT_HALT_PATH", str(tmp_path / "no_agent_halt"))


def _reason(e):
    return getattr(e, "reason", None) or getattr(e, "code", None)


def _cal_try(paths, c, blocks, **kw):
    try:
        G.run_calibration(paths, c, block_lengths=blocks, **kw)
        return None
    except IO.GateError as e:
        return _reason(e)


def _geo(cfg, blocks):
    return G.gstats.geometry_record(blocks, cfg["primary_k"], cfg["draw_space"], cfg["pass_test"],
                                    cfg["node_alpha"], cfg["n_min"],
                                    cfg["supermartingale_lambda"])["geometry_sha256"]


# ============================================================================ (a) folder-wide seed
def test_short_peek_on_another_slice_fixes_the_seed_for_every_geometry(root, monkeypatch):
    """A one-replicate peek with seed 5 on slice B is the folder's first run: a full run on slice
    A with seed 777 (the one that passes) is refused CALIBRATION_SEED_FIXED and never counts;
    a full run on slice A with seed 5 is allowed. Kills: the first run looked up per geometry
    (journal, runs.jsonl or records)."""
    _, cfg, paths = N._cal_env(root, monkeypatch, passing=(5, 777))
    assert _cal_try(paths, dict(cfg, calibration_seed=5), SLICE_B, replicates=1) is None
    c777 = dict(cfg, calibration_seed=777)
    assert _cal_try(paths, c777, SLICE_A) == "CALIBRATION_SEED_FIXED"
    assert G.calibration_for(paths, c777, SLICE_A)["passed"] is False
    c5 = dict(cfg, calibration_seed=5)
    assert _cal_try(paths, c5, SLICE_A) is None
    assert G.calibration_for(paths, c5, SLICE_A)["passed"] is True
    assert [r["seed"] for r in N._cal(paths)[0]] == [5, 5]


def test_full_run_on_one_slice_fixes_the_seed_of_the_next_slice(root, monkeypatch):
    """The config seed governs slice A (full run). Slice B, a geometry with no run yet, may not
    be calibrated with another seed, full or (when the full one is then tried) short."""
    _, cfg, paths = N._cal_env(root, monkeypatch, passing=(20261201, 6))
    cfg_seed = 20261201
    assert _cal_try(paths, cfg, SLICE_A) is None
    c6 = dict(cfg, calibration_seed=6)
    assert _cal_try(paths, c6, SLICE_B) == "CALIBRATION_SEED_FIXED"
    assert G.calibration_for(paths, c6, SLICE_B)["passed"] is False
    assert _cal_try(paths, dict(cfg, calibration_seed=cfg_seed), SLICE_B) is None
    assert G.calibration_for(paths, cfg, SLICE_B)["passed"] is True


@pytest.mark.parametrize("tamper", ["delete_runs_jsonl", "drop_first_line", "delete_first_record",
                                    "delete_runs_jsonl_and_first_record"])
def test_folder_seed_survives_runs_jsonl_and_record_tamper(root, monkeypatch, tamper):
    """Peek seed 5 on slice B, then seed 777 on slice A (short, allowed: never governs). Whatever
    is done to runs.jsonl or the slice-B record, the gate journal's first CALIBRATION_RUN line
    (slice B, seed 5) still fixes the folder seed, or a disagreement lets no seed count: a full
    777 run on slice A is refused and never counts. Kills: the journal's first line looked up
    per geometry."""
    _, cfg, paths = N._cal_env(root, monkeypatch, passing=(777,))
    assert _cal_try(paths, dict(cfg, calibration_seed=5), SLICE_B, replicates=1) is None
    assert _cal_try(paths, dict(cfg, calibration_seed=777), SLICE_A, replicates=1) is None
    d = Path(paths.root) / "calibration"
    rp = d / "runs.jsonl"
    lines = rp.read_bytes().splitlines()
    if tamper == "delete_runs_jsonl_and_first_record":     # only the journal knows seed 5
        rp.unlink()
        p = d / "records" / f"{json.loads(lines[0])['record_sha256']}.json"
        os.chmod(p, 0o644)
        p.unlink()
    elif tamper == "delete_runs_jsonl":
        rp.unlink()
    elif tamper == "drop_first_line":
        rp.write_bytes(b"\n".join(lines[1:]) + b"\n")
    else:
        first = json.loads(lines[0])["record_sha256"]
        p = d / "records" / f"{first}.json"
        os.chmod(p, 0o644)
        p.unlink()
    c777 = dict(cfg, calibration_seed=777)
    assert _cal_try(paths, c777, SLICE_A) == "CALIBRATION_SEED_FIXED"
    assert G.calibration_for(paths, c777, SLICE_A)["passed"] is False


def test_legacy_folder_without_journal_lines_reads_runs_jsonl_folder_wide(root, monkeypatch):
    """A folder whose calibration runs predate the CALIBRATION_RUN journal line (runs.jsonl and
    records only): the first runs.jsonl line of ANY geometry and the earliest record of any
    geometry fix the seed. Simulated by journaling nothing (journal_append on CALIBRATION_RUN
    skipped). Kills: runs.jsonl / records looked up per geometry."""
    _, cfg, paths = N._cal_env(root, monkeypatch, passing=(777,))
    real = IO.journal_append

    def no_cal(p, rec):
        return None if rec.get("type") == "CALIBRATION_RUN" else real(p, rec)
    monkeypatch.setattr(IO, "journal_append", no_cal)
    assert _cal_try(paths, dict(cfg, calibration_seed=5), SLICE_B, replicates=1) is None
    assert G._journal_cal_runs(paths) == []
    assert "seed 5" in G._seed_fixed_mismatch(paths, _geo(cfg, SLICE_A), 777)
    d = Path(paths.root) / "calibration"
    os.replace(d / "records", d / "records.aside")        # runs.jsonl alone fixes it
    assert "seed 5" in G._seed_fixed_mismatch(paths, _geo(cfg, SLICE_A), 777)
    os.replace(d / "records.aside", d / "records")
    rp = d / "runs.jsonl"
    rp.unlink()                                           # the record alone still fixes it
    assert "seed 5" in G._seed_fixed_mismatch(paths, _geo(cfg, SLICE_A), 777)
    assert G._seed_fixed_mismatch(paths, _geo(cfg, SLICE_A), 5) is None


# ============================================================================ one state folder
def test_second_state_folder_is_refused_before_any_work(root, monkeypatch):
    """Gate paths of another folder (a fresh one, no run in it) with the committed config: run_
    calibration refuses STATE_FOLDER_NOT_CONFIGURED before any work (the stub is never called,
    nothing written there) and calibration_for there is not passed. Kills: no folder check."""
    _, cfg, paths = N._cal_env(root, monkeypatch, passing=(777,))
    assert _cal_try(paths, dict(cfg, calibration_seed=5), SLICE_A, replicates=1) is None
    other = B.gpaths(dict(cfg, state_root=str(root / "fresh_state")))
    called = []
    monkeypatch.setattr(G.gstats, "calibrate", lambda **kw: called.append(kw))
    c777 = dict(cfg, calibration_seed=777)
    assert _cal_try(other, c777, SLICE_A) == "STATE_FOLDER_NOT_CONFIGURED"
    assert called == [] and not (root / "fresh_state").exists()
    cal = G.calibration_for(other, c777, SLICE_A)
    assert cal["passed"] is False and "STATE_FOLDER_NOT_CONFIGURED" in cal["why"]


def test_copied_state_folder_does_not_count_but_a_symlink_to_the_folder_does(root, monkeypatch):
    """A governing pass in the configured folder counts there and through a symlink to it
    (realpath compared), but not in a copy of the folder. Kills: comparing paths without
    realpath; no folder check in calibration_for."""
    _, cfg, paths = N._cal_env(root, monkeypatch, passing=(20261201,))
    assert _cal_try(paths, cfg, SLICE_A) is None
    assert G.calibration_for(paths, cfg, SLICE_A)["passed"] is True
    shutil.copytree(paths.root, root / "copy_state", symlinks=True)
    copy = B.gpaths(dict(cfg, state_root=str(root / "copy_state")))
    assert G.calibration_for(copy, cfg, SLICE_A)["passed"] is False
    (root / "link_state").symlink_to(paths.root, target_is_directory=True)
    link = B.gpaths(dict(cfg, state_root=str(root / "link_state")))
    assert G.calibration_for(link, cfg, SLICE_A)["passed"] is True


def test_named_config_with_another_state_root_is_not_committed(root, monkeypatch):
    """The other way to a second folder, a named config naming another state_root, is refused by
    F5 (state_root is never a free key; the reservation check refuses it first) before the
    folder check."""
    cpath, cfg, paths = N._cal_env(root, monkeypatch)
    raw = json.loads(cpath.read_text())
    named = G.load_gate_config(N._write(root / "named_sr.json",
                                        dict(raw, state_root=str(root / "fresh_state"))))
    other = B.gpaths(named)
    assert _cal_try(other, named, SLICE_A) in ("CONFIG_NOT_COMMITTED", "RESERVATION_INVALID")
    assert not (root / "fresh_state" / "calibration").exists()
