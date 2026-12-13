#!/usr/bin/env python3
"""tests/attack_s293a/test_s293a_attacks.py -- attack s293a on the one-dataset round s287a.

Each test states what the package (READY_s287a.md, run_step3_full_scoring.sh sha256 2fa9b452...) claims,
and fails where the claim does not hold. Stand-ins for ssh, scp and the job executor come from the guard
suite (tests/test_step3_history_guard.py, tests/test_step3_stale_chunk_repro.py). Synthetic draws only; no
GPU, no rig, nothing written to /dev/shm. Nothing here measures hit rate.

    python3 -B -m pytest -q tests/attack_s293a/test_s293a_attacks.py --basetemp logs/s293a/bt
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO))
import test_step3_history_guard as G          # noqa: E402
R = G.R
MERGED = G.MERGED


def _old(run):
    return f"Path({str(run / MERGED)!r})"


# --------------------------------------------------------------------------------------------------
# A1 (Q9). The real coordinator names its folder full_scoring_results_<YYYYmmdd_HHMMSS> in LOCAL time
# (scripts_coordinator.py:472) and creates it with exist_ok (:720, :1049). A start whose run_id equals an
# earlier start's (same second; or the repeated hour when daylight saving ends) writes into that earlier
# folder. Phase 4 then counts the earlier folder as "this run's" because its manifest was written again
# (run_step3_full_scoring.sh:850-851), against the claim at :179-181 ("a folder of an earlier start is never
# pulled into, read again, recorded or merged"). The stub coordinator always uses one name (R.RUN_NAME), so
# a second start in the same run folder is exactly that collision.
# --------------------------------------------------------------------------------------------------
def test_a1_earlier_start_folder_with_the_same_run_id_is_taken(tmp_path):
    run = G.tree(tmp_path, G.live())
    p1 = G.go(run)
    assert p1.returncode == 0, p1.stdout[-1500:]
    folder = run / "full_scoring_results" / R.RUN_NAME
    earlier = (folder / "scripts_run_manifest.json").read_bytes()
    assert json.loads(earlier)["history_inputs"]["matched"] is True
    p2 = G.go(run)                                 # second start; its coordinator reuses the folder
    print(p2.stdout[-800:])
    # the claim: an earlier start's folder is never this run's; not proven -> exit 1, nothing merged
    assert p2.returncode != 0 and not (run / MERGED).exists(), \
        "a folder that existed before this start was taken as this run's and merged (rc 0)"
    assert (folder / "scripts_run_manifest.json").read_bytes() == earlier, "the earlier start's record was replaced"


# --------------------------------------------------------------------------------------------------
# A2 (Q9). Two starts in one run folder whose coordinators begin in the same second share ONE results
# folder. Each shell then sees exactly one folder "made or written" and passes the "exactly one" rule,
# though the folder also holds the other start's rows. Here the other start writes its chunk (same seeds,
# rows marked OTHER) after this run's jobs. Seed-set check (s81b) accepts it: same survivors.
# --------------------------------------------------------------------------------------------------
def test_a2_same_second_concurrent_start_shares_the_one_folder(tmp_path):
    run = G.tree(tmp_path, G.live())
    G.after_jobs(run, "for f in local_rd.glob('chunk_*.json'):\n"
                      "    f.write_text(json.dumps([dict(r, OTHER=1) for r in json.loads(f.read_text())]))\n")
    p = G.go(run)
    print(p.stdout[-800:])
    rows = json.loads((run / MERGED).read_text()) if (run / MERGED).exists() else []
    assert not (p.returncode == 0 and any("OTHER" in r for r in rows)), \
        "exit 0 and the merged rows are another start's; 'exactly one folder' is not 'this run's folder'"


# --------------------------------------------------------------------------------------------------
# A3 (finding 3a). READY_s287a: "A start the guard refuses removes an earlier survivors_with_scores.json".
# The default-mode use-time re-check (s109f) refuses a start with exit 3, "no jobs dispatched"
# (run_step3_full_scoring.sh:780-788), but does not call _r3_drop_old_result: the earlier aggregate stays,
# and a later --start-step 4 takes it as this run's (the reason s287a gives for the rule).
# --------------------------------------------------------------------------------------------------
def test_a3_use_time_recheck_refusal_keeps_the_earlier_aggregate(tmp_path):
    run = G.tree(tmp_path, G.live())
    (run / MERGED).write_text('[{"seed": 1, "EARLIER": 1}]')
    G.before(run, "generate_step3_scoring_jobs.py",
             f"from pathlib import Path\nPath({str(run / '_ramdisk' / 'step3' / 'train_history.json')!r})"
             f".write_bytes({G.OTHER!r})\n")
    p = G.go(run)
    assert p.returncode == 3 and "use-time re-check" in p.stdout and not (run / "DISPATCHED").exists(), \
        p.stdout[-1500:]
    assert not (run / MERGED).exists(), "refused start (exit 3, no job sent) left the earlier aggregate"


# --------------------------------------------------------------------------------------------------
# A4 (finding 3a, wider). Other stops before the merge keep the earlier aggregate too: the preload's
# refusal (a source file missing; `set -e` ends the script at preload_ramdisk, :231) and a coordinator that
# exits non-zero (any failed job, scripts_coordinator.py:1496; `set -e` ends the script at :821-831).
# --------------------------------------------------------------------------------------------------
def test_a4a_preload_refusal_keeps_the_earlier_aggregate(tmp_path):
    run = G.tree(tmp_path, G.live())
    (run / MERGED).write_text('[{"seed": 1, "EARLIER": 1}]')
    (run / G.CFG_NAME).unlink()
    p = G.go(run)
    assert p.returncode != 0 and not (run / "DISPATCHED").exists(), p.stdout[-1500:]
    assert not (run / MERGED).exists(), f"rc {p.returncode}: start stopped, earlier aggregate kept"


def test_a4b_coordinator_failure_keeps_the_earlier_aggregate(tmp_path):
    run = G.tree(tmp_path, G.live())
    (run / MERGED).write_text('[{"seed": 1, "EARLIER": 1}]')
    G.after_jobs(run, "sys.exit(1)\n")
    p = G.go(run)
    assert p.returncode != 0 and (run / "DISPATCHED").exists(), p.stdout[-1500:]
    assert not (run / MERGED).exists(), f"rc {p.returncode}: failed run, earlier aggregate kept"
