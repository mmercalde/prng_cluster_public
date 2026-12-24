#!/usr/bin/env python3
"""
tests/test_s50c_c5_c1.py -- [s50c] gates and mutants for two Step 2-3 plumbing fixes.

C5 (plan PLAN_HASH_CHECKING_B8_C1_C5_20261202.md section 6; owner yes 2026-12-02 10:57):
  run_step3_full_scoring.sh chose the results directory twice. Phase 4 takes the newest by
  modification time (`ls -td`) and pulls the rigs' results into it; Phase 5 took the newest by
  NAME again. Fixed: Phase 5 aggregates the directory Phase 4 chose (LATEST_RUN handed to the
  heredoc). Real code: the shell's own text from "# Phase 4: Pull Results" through the
  AGGREGATE_EOF terminator, cut verbatim and run under bash `set -e` with no remote nodes.

C1 (s43x ATTACK_STEP23_AUTO_20261202.md section 1.6): ramdisk_preload.sh reused an inherited
  node-list cache whatever the rig profile. Fixed: the cache is keyed on TFM_RIG_PROFILE and
  TFM_RIG_SET_ID; a list inherited under another key, or with no key, is resolved again. Real
  code: the real ramdisk_preload.sh sourced in nested bash shells, the real step23_endpoints.py
  and execution_set.py, the fake fleet of tests/test_step23_runtree_endpoints_build.py
  (config hostnames RIG_A/RIG_B, proxmox endpoints CT_A/CT_B, map default proxmox). No ssh is
  made: only the source-time node list is read.

Mutants are text edits of a copy of the script inside tmp; each must turn its gate red.

    CUDA_VISIBLE_DEVICES="" python3 -m pytest -q -p no:cacheprovider tests/test_s50c_c5_c1.py
"""
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
import test_step23_runtree_endpoints_build as b   # noqa: E402  (fixture: _helper_tree, _env, RIG_*, CT_*)

STEP3 = REPO / "run_step3_full_scoring.sh"

# ------------------------------------------------------------------------------------------ C5
C5_NEW_PICK = 'run_dirs = [Path(os.environ["LATEST_RUN"])] if os.environ.get("LATEST_RUN") else []'
C5_OLD_PICK = 'run_dirs = sorted(Path("full_scoring_results").glob("full_scoring_results_*"), reverse=True)'
C5_HANDOFF = 'LATEST_RUN="$LATEST_RUN" TRAIN_HISTORY="$TRAIN_HISTORY"'
NAME_NEWEST = "full_scoring_results_20991231_000000"     # newest by name, older mtime
MTIME_NEWEST = "full_scoring_results_20200101_000000"    # older name, newest mtime (Phase 4's pick)


def _phase4_5_text(mutate=None) -> str:
    """The shell's Phase 4 + Phase 5 text, verbatim (optionally one mutant edit)."""
    lines = STEP3.read_text().splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if l.startswith("# Phase 4: Pull Results"))
    end = next(i for i in range(start, len(lines)) if lines[i].rstrip("\n") == "AGGREGATE_EOF")
    text = "".join(lines[start:end + 1])
    if mutate:
        assert text.count(mutate[0]) == 1, f"mutant anchor not found once: {mutate[0]!r}"
        text = text.replace(*mutate)
    return text


def _history_guard_text() -> str:
    """[s255a] The one-dataset guard's functions and its two hashes, verbatim from the top of the
    script: on an off run the cut piece checks the history files against them, and a run that cannot
    prove which histories it used fails (owner ruling 2026-12-11 07:10)."""
    text = STEP3.read_text()
    start, end = text.index("\n_r3_sha() {"), text.index("\nR3_RESTORE_TODO=")
    return text[start:end] + ('\nR3_TRAIN_SHA=$(_r3_sha "$TRAIN_HISTORY")'
                              '\nR3_HOLDOUT_SHA=$(_r3_sha "$HOLDOUT_HISTORY")\n')


def _c5_run(tmp: Path, mutate=None, name_newest_is_also_mtime_newest=False, npz_seed=None):
    res = tmp / "full_scoring_results"
    # [s287a, Beta R1 Q9] Phase 4 now takes the folder made after the jobs were sent (STEP3_DIRS_BEFORE),
    # not the newest by date: the folder the old pick chose is made in _new/ and moved in after the
    # snapshot, as the coordinator makes it; the other one was there before.
    this_run = NAME_NEWEST if name_newest_is_also_mtime_newest else MTIME_NEWEST
    for name, seed in ((NAME_NEWEST, 2), (MTIME_NEWEST, 1)):
        (res / name).mkdir(parents=True)
        (res / name / "chunk_0000.json").write_text(json.dumps([{"seed": seed, "score": 0.5}]))
        # [s255a] the real coordinator always writes it; the guard adds its record and fails without it
        # [B137] with its job record (which job went to which machine): here the one job is localhost's
        (res / name / "scripts_run_manifest.json").write_text(json.dumps({"jobs_expected": 1, "jobs": {
            "full_scoring_0000": {"output_file": "chunk_0000.json", "planned_node": "localhost",
                                  "accepted_node": "localhost", "attempts": []}}}))
    for history in ("train_history.json", "holdout_history.json"):
        (tmp / history).write_text("[]")
    old = time.time() - 3600
    stale = MTIME_NEWEST if name_newest_is_also_mtime_newest else NAME_NEWEST
    os.utime(res / stale, (old, old))
    # [s81b] the off aggregate now compares the scored seeds with the NPZ and refuses on a
    # mismatch or an unreadable one (fail-closed); give the heredoc the run's NPZ, as the real
    # shell does (Phase 1 reads the same file), and the repo on PYTHONPATH for its imports.
    picked_seed = 2 if name_newest_is_also_mtime_newest else 1
    if npz_seed is not None:     # [s85b] an NPZ matching another directory (the C5 mutant's pick)
        picked_seed = npz_seed
    np.savez(tmp / "bidirectional_survivors_binary.npz",
             seeds=np.array([picked_seed], dtype=np.uint32))
    env = {k: v for k, v in os.environ.items() if k not in ("LATEST_RUN", "STEP2_APPLY", "_RAMDISK_DOWN_NODES")}
    env.update(PYTHON_LOCAL=sys.executable, STEP2_APPLY="off", REMOTE_NODES="", STEP2_GOOD_NODES="",
               REMOTE_USER="nobody", REMOTE_BASE="/nonexistent", TRAIN_HISTORY="train_history.json", HOLDOUT_HISTORY="holdout_history.json",
               PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    (tmp / "utils").symlink_to(REPO / "utils")   # [B137] Phase 4 calls utils/step3_results.py from the run folder
    (tmp / "_new").mkdir()
    (res / this_run).rename(tmp / "_new" / this_run)
    made = ("STEP3_DIRS_BEFORE=$(_step3_run_dirs)\n"
            f"mv _new/{this_run} full_scoring_results/{this_run}\n")
    p = subprocess.run(["bash", "-c", "set -e\n" + _history_guard_text() + made + _phase4_5_text(mutate)], cwd=tmp,
                       env=env, capture_output=True, text=True, timeout=120)
    out = tmp / "survivors_with_scores.json"
    seeds = [s["seed"] for s in json.loads(out.read_text())] if out.exists() else None
    return p, seeds


def _c5_check(tmp: Path, mutate=None, npz_seed=None):
    p, seeds = _c5_run(tmp, mutate, npz_seed=npz_seed)
    picked = f"full_scoring_results/{MTIME_NEWEST}"
    assert p.returncode == 0, ("rc", p.returncode, p.stdout[-600:], p.stderr[-600:])
    assert f"Latest run: {picked}" in p.stdout, ("phase 4 pick", p.stdout[-600:])
    assert f"Scanning {picked} for result files" in p.stdout, ("phase 5 scanned", p.stdout[-600:])
    assert seeds == [1], ("aggregated seeds (1 = Phase 4's directory, 2 = the name-newest)", seeds)


def test_c5_phase5_aggregates_the_directory_phase4_chose(tmp_path):
    _c5_check(tmp_path)


def test_c5_agreeing_case_unchanged(tmp_path):
    """When the newest name is also the newest mtime, both picks agree (as before the fix)."""
    p, seeds = _c5_run(tmp_path, name_newest_is_also_mtime_newest=True)
    assert p.returncode == 0 and seeds == [2], (p.returncode, seeds, p.stdout[-400:])
    assert f"Scanning full_scoring_results/{NAME_NEWEST}" in p.stdout


def test_c5_mutant_second_pick_by_name_turns_red(tmp_path):
    """The pre-fix line: Phase 5 picks the name-newest directory, not Phase 4's. [s85b] the NPZ
    matches the directory the mutant picks (seed 2), so the s81b NPZ check passes and C5's own
    assertion is what fires (not the s81b refusal, not rc). [s287a] Or the merge's own record refuses
    first (exit 3): the folder the mutant picks holds no history_inputs of this run, so the merge
    cannot write its outcome there (Beta R1 Q10). Any other failure is still not accepted."""
    with pytest.raises(AssertionError,
                       match="(?s)^\\('phase 5 scanned'|^\\('rc', 3, .*full_scoring_results_20991231_000000/"
                             "scripts_run_manifest.json: KeyError: .history_inputs"):
        _c5_check(tmp_path, (C5_NEW_PICK, C5_OLD_PICK), npz_seed=2)


def test_c5_mutant_no_handoff_turns_red(tmp_path):
    """LATEST_RUN not handed to the heredoc: Phase 5 has no directory and stops."""
    with pytest.raises(AssertionError, match="'rc', 1"):
        _c5_check(tmp_path, (C5_HANDOFF, 'TRAIN_HISTORY="$TRAIN_HISTORY"'))


# ------------------------------------------------------------------------------------------ C1
BASE_LINE = 'RAMDISK_BASE="/dev/shm/prng"'
C1_KEY_CHECK = '[ "${_RAMDISK_NODES_KEY-<none>}" = "$_RAMDISK_KEY" ] || _RAMDISK_NODE_LIST=""\n'
C1_KEY_EXPORT = '    export _RAMDISK_NODES_KEY="$_RAMDISK_KEY"           # [s50c C1]\n'
DROP = ("_RAMDISK_NODES_CACHED", "_RAMDISK_NODE_LIST", "_RAMDISK_CLUSTER_NODES", "_RAMDISK_NODES_KEY",
        "_RAMDISK_VERIFIED_NODES", "_RAMDISK_DOWN_NODES", "TFM_RIG_PROFILE", "TFM_RIG_SET_ID")
SHOW = 'source ./ramdisk_preload.sh >/dev/null; rc=$?; echo "RC=$rc NODES=${CLUSTER_NODES[*]}"'
PROXMOX = ["localhost", b.CT_A, b.CT_B]
CONFIG = ["localhost", b.RIG_A, b.RIG_B]


def _c1_tree(tmp: Path, mutate=None, drop_all=False) -> Path:
    t = b._helper_tree(tmp)
    src = (t / "ramdisk_preload.sh").read_text()
    assert src.count(BASE_LINE) == 1
    src = src.replace(BASE_LINE, f'RAMDISK_BASE="{tmp}/_ramdisk/prng"')
    if mutate:
        n = src.count(mutate)
        assert n >= 1, f"mutant anchor not found: {mutate!r}"
        src = src.replace(mutate, "")
    (t / "ramdisk_preload.sh").write_text(src)
    return t


def _nested(t: Path, parent_env: dict, child_env: dict, parent_sources=True):
    """A parent bash (optionally sourcing the preload) starts a child bash that sources it."""
    exports = "".join(f"export {k}={shlex.quote(v)}; " for k, v in child_env.items())
    inner = exports + SHOW
    outer = ("source ./ramdisk_preload.sh >/dev/null; " if parent_sources else "") + f"bash -c {shlex.quote(inner)}"
    env = {k: v for k, v in b._env().items() if k not in DROP}
    env.update(parent_env)
    p = subprocess.run(["bash", "-c", outer], cwd=t, env=env, capture_output=True, text=True, timeout=120)
    last = [l for l in p.stdout.splitlines() if l.startswith("RC=")]
    assert last, ("no RC line", p.stdout, p.stderr)
    rc, nodes = last[-1].split(" NODES=", 1)
    return rc, nodes.split(), p.stdout


def _c1_checks(t: Path):
    # (a) parent sourced with the opt-out, child pinned proxmox: child gets the proxmox endpoints
    rc, nodes, _ = _nested(t, {"TFM_RIG_PROFILE": "config"}, {"TFM_RIG_PROFILE": "proxmox"})
    assert (rc, nodes) == ("RC=0", PROXMOX), ("config parent -> proxmox child", rc, nodes)
    # (b) keyless string cache inherited (s43x C1 case b): resolved again
    rc, nodes, _ = _nested(t, {"_RAMDISK_NODES_CACHED": "1", "_RAMDISK_NODE_LIST": " ".join(CONFIG)},
                           {"TFM_RIG_PROFILE": "proxmox"}, parent_sources=False)
    assert (rc, nodes) == ("RC=0", PROXMOX), ("keyless inherited cache", rc, nodes)
    # (c) parent proxmox, child opt-out: child gets the config hostnames
    rc, nodes, _ = _nested(t, {"TFM_RIG_PROFILE": "proxmox"}, {"TFM_RIG_PROFILE": "config"})
    assert (rc, nodes) == ("RC=0", CONFIG), ("proxmox parent -> config child", rc, nodes)
    # (d) a handed-down set id the parent's cache was not made under: resolved again, so the
    #     helper's set check runs (a bogus id is refused: the preload returns 1, no node list;
    #     its [ERROR] line goes to the discarded stdout of `source`)
    rc, nodes, out = _nested(t, {"TFM_RIG_PROFILE": "proxmox"},
                             {"TFM_RIG_PROFILE": "proxmox", "TFM_RIG_SET_ID": "not_the_frozen_set"})
    assert (rc, nodes) == ("RC=1", []), ("set id not part of the key", rc, nodes)


def _c1_cache_kept(t: Path):
    # (e) same key: the cache is honoured (A2 "resolve ONCE"): a sentinel list in the child is used
    rc, nodes, _ = _nested(t, {"TFM_RIG_PROFILE": "proxmox"}, {"_RAMDISK_NODE_LIST": "localhost SENTINEL"})
    assert (rc, nodes) == ("RC=0", ["localhost", "SENTINEL"]), ("same-key cache not reused", rc, nodes)


def test_c1_cache_follows_profile_and_set_id(tmp_path):
    _c1_checks(_c1_tree(tmp_path))


def test_c1_same_key_cache_still_reused(tmp_path):
    _c1_cache_kept(_c1_tree(tmp_path))


def test_c1_mutant_no_key_check_turns_red(tmp_path):
    """The s43r state: an inherited list is used whatever the profile."""
    with pytest.raises(AssertionError, match="config parent -> proxmox child"):
        _c1_checks(_c1_tree(tmp_path, C1_KEY_CHECK))


def test_c1_mutant_key_not_exported_turns_red(tmp_path):
    """Key never exported: every child resolves again, the A2 cache is lost."""
    with pytest.raises(AssertionError, match="same-key cache not reused"):
        _c1_cache_kept(_c1_tree(tmp_path, C1_KEY_EXPORT))
