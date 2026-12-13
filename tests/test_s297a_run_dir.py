#!/usr/bin/env python3
"""tests/test_s297a_run_dir.py -- s297a: each coordinator start gets its own results folder, and the
coordinator refuses, before any job is sent, when that folder already exists (owner ruling 2026-12-11 20:29;
attack s293a A1).

The real scripts_coordinator.py is used; only the job itself, the HIP cache clear and the ROCm warm-up are
stand-ins (as in tests/test_step3_history_guard.py test_the_real_manifest_counts_jobs_per_node). The Step 3
shell test uses the guard suite's tree and stand-ins. Synthetic files only; no GPU, no rig, no network.
Nothing here measures hit rate.

    python3 -B -m pytest -q tests/test_s297a_run_dir.py --basetemp logs/s297a/bt_own
"""
import json
import re
import sys
from datetime import datetime as _real_datetime
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

NEW_NAME = re.compile(r"full_scoring_results_\d{8}_\d{6}_[0-9a-f]{8}")


class _FrozenDatetime(_real_datetime):
    """Every start in the same second (the A1 collision on the old run id)."""
    @classmethod
    def now(cls, tz=None):
        return _real_datetime(2026, 11, 1, 1, 30, 0)


def _tree(tmp_path, monkeypatch, sc, *, fail_jobs=False):
    monkeypatch.chdir(tmp_path)
    calls = []
    for f in ("clear_hip_cache_on_nodes", "warmup_rocm_on_nodes"):
        monkeypatch.setattr(sc, f, lambda *a, _f=f: calls.append(_f))
    monkeypatch.setattr(sc.ScriptsCoordinator, "_create_output_dirs",
                        lambda self: calls.append("_create_output_dirs"))

    def job(self, node, j, gpu_id):
        calls.append(("job", j.job_id))
        return sc.JobResult(job_id=j.job_id, node=node.hostname, gpu_id=gpu_id, success=True, runtime=0.0,
                            output_file=j.expected_output)
    monkeypatch.setattr(sc.ScriptsCoordinator, "_execute_job", job)
    (tmp_path / "c.json").write_text(json.dumps({"nodes": [
        {"hostname": "localhost", "gpu_count": 1, "script_path": str(tmp_path), "python_env": "x"}]}))
    (tmp_path / "j.json").write_text(json.dumps([
        {"job_id": f"j{i}", "script": "s.py", "args": [], "expected_output": f"o{i}.json"} for i in range(2)]))
    return calls


def _listing(d):
    return {str(p.relative_to(d)): (p.read_bytes() if p.is_file() else None) for p in sorted(d.rglob("*"))}


def test_repeated_run_id_gets_a_new_folder(tmp_path, monkeypatch):
    """Two starts in one second (clock frozen) get two run ids and two folders, each with its own manifest.
    On main (5aea377) both took full_scoring_results_20261101_013000 and the second wrote into the first."""
    import scripts_coordinator as sc
    monkeypatch.setattr(sc, "datetime", _FrozenDatetime)
    _tree(tmp_path, monkeypatch, sc)
    a = sc.ScriptsCoordinator(config_file="c.json", jobs_file="j.json")
    b = sc.ScriptsCoordinator(config_file="c.json", jobs_file="j.json")
    assert a.run_id != b.run_id and a.output_dir != b.output_dir
    for c in (a, b):
        assert NEW_NAME.fullmatch(c.run_id), c.run_id
        assert c.run_id.startswith("full_scoring_results_20261101_013000_"), c.run_id
        c.run()
    mans = sorted((tmp_path / "full_scoring_results").glob("*/scripts_run_manifest.json"))
    assert [m.parent.name for m in mans] == sorted([a.run_id, b.run_id])
    assert {json.loads(m.read_text())["run_id"] for m in mans} == {a.run_id, b.run_id}


@pytest.mark.parametrize("dry_run", [False, True])
def test_existing_folder_is_refused_before_any_job(tmp_path, monkeypatch, dry_run):
    """The start's folder already exists (forced name): RunDirExistsError before the node folders are made,
    before the HIP clear and warm-up, before any job; the folder's contents are byte-identical after."""
    import scripts_coordinator as sc
    calls = _tree(tmp_path, monkeypatch, sc)
    monkeypatch.setattr(sc, "new_run_id", lambda output_dir: "full_scoring_results_fixed")
    d = tmp_path / "full_scoring_results" / "full_scoring_results_fixed"
    d.mkdir(parents=True)
    (d / "scripts_run_manifest.json").write_text('{"run_id": "EARLIER"}')
    (d / "chunk_0000.json").write_text('[{"seed": 1, "EARLIER": 1}]')
    before = _listing(d)
    c = sc.ScriptsCoordinator(config_file="c.json", jobs_file="j.json", dry_run=dry_run)
    with pytest.raises(sc.RunDirExistsError, match="already exists.*What to do next"):
        c.run()
    assert calls == [], calls
    assert _listing(d) == before


def test_main_refusal_is_one_error_line_rc_2(tmp_path, monkeypatch, capsys):
    """Through main(): one ERROR line with the "What to do next" text, rc 2, no job (the Step 3 shell's
    `set -e` then ends the start and its EXIT trap removes an earlier survivors_with_scores.json)."""
    import scripts_coordinator as sc
    calls = _tree(tmp_path, monkeypatch, sc)
    monkeypatch.setattr(sc, "new_run_id", lambda output_dir: "full_scoring_results_fixed")
    (tmp_path / "full_scoring_results" / "full_scoring_results_fixed").mkdir(parents=True)
    monkeypatch.setenv("TFM_RIG_PROFILE", "config")
    monkeypatch.delenv("TFM_RIG_SET_ID", raising=False)
    monkeypatch.delenv("TFM_STEP23_VERIFIED_NODES", raising=False)
    monkeypatch.setattr(sys, "argv", ["scripts_coordinator.py", "--jobs-file", "j.json", "--config", "c.json"])
    rc = sc.main()
    out = capsys.readouterr().out
    assert rc == 2, out[-1500:]
    err = [ln for ln in out.splitlines() if ln.startswith("ERROR:")]
    assert len(err) == 1 and "already exists" in err[0] and "What to do next" in err[0], out[-1500:]
    assert not any(isinstance(x, tuple) for x in calls), calls


def test_preserve_paths_is_unchanged(tmp_path, monkeypatch):
    """Reader kept: Step 2 (run_scorer_meta_optimizer.sh:445-448, --preserve-paths) makes no run folder and
    writes no manifest (scripts_coordinator.py run(): `if not self.preserve_paths: self._write_manifest`), as
    on main; a folder of that name that is already there is not refused and not written into."""
    import scripts_coordinator as sc
    calls = _tree(tmp_path, monkeypatch, sc)
    c = sc.ScriptsCoordinator(config_file="c.json", jobs_file="j.json", output_dir="scorer_trial_results",
                              preserve_paths=True)
    c.run()
    assert not (tmp_path / "scorer_trial_results" / c.run_id).exists()
    assert [x for x in calls if isinstance(x, tuple)] == [("job", "j0"), ("job", "j1")]
    monkeypatch.setattr(sc, "new_run_id", lambda output_dir: "scorer_trial_results_fixed")
    d = tmp_path / "scorer_trial_results" / "scorer_trial_results_fixed"
    d.mkdir(parents=True)
    sc.ScriptsCoordinator(config_file="c.json", jobs_file="j.json", output_dir="scorer_trial_results",
                          preserve_paths=True).run()
    assert list(d.iterdir()) == []


def test_new_name_matches_the_readers_patterns():
    """Readers that match the folder name: the Step 3 shell's glob full_scoring_results_* (run_step3_full_
    scoring.sh _step3_run_dirs) and the runtree proof's pattern (tests/test_step23_runtree_endpoints_proof.py,
    changed this round because it pinned the old name)."""
    import fnmatch
    import scripts_coordinator as sc
    name = sc.new_run_id("full_scoring_results")
    assert fnmatch.fnmatch(name, "full_scoring_results_*")
    assert re.fullmatch(r"full_scoring_results_\d{8}_\d{6}_[0-9a-f]{8}", name)
    assert not re.fullmatch(r"full_scoring_results_\d{8}_\d{6}", name)      # why the proof's pattern changed
    proof = (REPO / "tests" / "test_step23_runtree_endpoints_proof.py").read_text()
    assert r"full_scoring_results_\d{8}_\d{6}_[0-9a-f]{8}/chunk_\d{4}\.json" in proof


def test_step3_second_start_with_the_same_name_is_refused_by_the_coordinator(tmp_path):
    """Reader changed: the guard suite's coordinator stand-in (tests/test_step3_history_guard.py tree()) now
    makes its fixed-name folder through the real claim_run_dir. A second Step 3 start in one tree: the
    stand-in refuses (rc 2) before any job; the shell stops non-zero, nothing merged; every file in the first
    start's folder is byte-identical."""
    import test_step3_history_guard as G
    run = G.tree(tmp_path, G.live())
    p1 = G.go(run)
    assert p1.returncode == 0, p1.stdout[-1500:]
    folder = run / "full_scoring_results" / G.R.RUN_NAME
    first = _listing(folder)
    (run / "DISPATCHED").unlink()
    p2 = G.go(run)
    assert p2.returncode == 2, p2.stdout[-1500:]
    assert "already exists" in p2.stdout and "What to do next" in p2.stdout, p2.stdout[-1500:]
    assert not (run / "DISPATCHED").exists(), "a job was sent"
    assert not (run / G.MERGED).exists()
    assert _listing(folder) == first


def test_step3_reused_folder_message_after_the_coordinator_change(tmp_path):
    """Reader changed: run_step3_full_scoring.sh, the "no new results folder was made" stop (second line of
    defence). Something other than this run's coordinator writes an earlier folder's manifest while the jobs
    run, and this run's folder is gone: exit 1, nothing merged, the new text (no "wait one minute")."""
    import test_step3_history_guard as G
    run = G.tree(tmp_path, G.live())
    old, _ = G.older_folder(run)
    G.after_jobs(run, f"import shutil\nPath({str(old / 'scripts_run_manifest.json')!r}).write_text('{{}}')\n"
                      "shutil.rmtree(local_rd)\n")
    p = G.go(run)
    assert p.returncode == 1 and not (run / G.MERGED).exists(), p.stdout[-1500:]
    line, = [ln for ln in p.stdout.splitlines() if "no new results folder was made" in ln]
    assert "another process wrote it" in line and "wait one minute" not in line, line
    todo = line.split("What to do: ", 1)[1].split(" Details: ")[0]
    assert len(todo) < 600, len(todo)
