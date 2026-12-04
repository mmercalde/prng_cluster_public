# Note: rig deploy of the Step 3 fix, and a code comparison of the rigs with main (lead, 2026-12-03)

## Prior record

Searched (main `b7f2a8c`, `/bin/grep -rn -i`): "full sync", "sync the whole", "rsync", "deploy" with "rig" or "CT" in
`docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/RUN4_LAUNCH_CHECKLIST.md`,
`docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md`. What already decides this subject:
- `docs/RUN4_LAUNCH_CHECKLIST.md` step 6: deploy named files from committed HEAD by `git archive`, with a rollback
  copy, verify by hash, no change to any rig environment.
- Runbook P01b and P02b (landed in `b7f2a8c`): the nine Step 2-3 files a CT needs, and their hash check.
- `scripts/gate12_parity_gate.py` `GOVERNED_FILES`: the ten Step 1 files checked before every miner launch.
- No row or document proposes a full code sync to the rigs.
Labels: the deploy is ALREADY RECORDED as a step (P01b), now done. The comparison and the full-sync item are NEW.
CHANGES A RULING: none. Not searched: ser8 archives, the private repository, project docs outside the repository.

## Owner's words (verbatim, `logs/e2e_session/OWNER_RULING_step06_three_runs_20261203.txt`)

- 12:22: "Before we run you post the code OR update the rigs(once they are up)."
- 18:20: "you can boot the rigs via their tuya commands- they wont have the gpus but you can update them"
- 18:37, on a full code sync to the rigs: "add it to the master todo list AFTER we run the 3 verstion of step-0-6"

## 1. The deploy (done 2026-12-03 18:26 PST)

- The lead switched the three rig outlets on with `rigpower.py` at 18:21. GPU power supplies off. All three rigs came
  up in Proxmox with CT100 running (`.121/.155/.163` and `.122/.156/.164` answered; `.120/.154/.162` did not).
  rig-6600b started from the outlet alone.
- Nine files were copied from `git archive` of `b7f2a8c` to each CT: `distributed_worker.py`,
  `full_scoring_worker.py`, `scorer_trial_worker.py`, `survivor_scorer.py`, `reinforcement_engine.py`,
  `holdout_quality.py`, `models/global_state_tracker.py`, `utils/survivor_loader.py`, `utils/step2_config.py`.
- Result on `rrig6600`, `rrig6600b`, `rrig6600c`: all nine sha256 values equal the landed commit's. No worker process
  was running on any CT before the copy. The nine files parse under the CT's own Python.
- Before the copy, the three CTs were alike and behind main: four of the nine files differed
  (`distributed_worker.py`, `full_scoring_worker.py`, `scorer_trial_worker.py`, `survivor_scorer.py`) and
  `utils/step2_config.py` was not there.
- Rollback copy on each CT: `~/rig_archive/pre_step3fix_20261204_022643Z/` (the eight files that existed).
- Each CT showed one render device, not eight: the cards have no power. A rig needs a restart after its GPU power
  supply comes on before its cards show up.
- Evidence on VM101 (outside the repository): `~/tfm_inbox/deploy_step3_cts.out`,
  `~/tfm_inbox/deploy_step3_want_20261204_022643Z.txt`, `~/tfm_inbox/deploy_step3_got_20261204_022643Z_<ip>.txt`.
  Script: `~/tfm_inbox/deploy_step3_cts.sh`.

## 2. The comparison (read-only, 18:31 PST)

Every tracked `.py` and `.sh` file on main `b7f2a8c`, leaving out `tests/`, `docs/` and `scripts/diagnostics/`: 900
files. Compared by sha256 with `~/distributed_prng_analysis` on each CT. The three CTs gave the same result.

| | Files |
|---|---|
| Same as main | 801 |
| Differ from main | 45 |
| Not on the CT | 54 |

What the rigs run, and everything those programs import (traced with `ast` on main): `distributed_worker.py`,
`full_scoring_worker.py`, `scorer_trial_worker.py`, `miner/range_miner_worker.py`, `sieve_gpu_worker.py`,
`sieve_filter.py`. None of the 45 or the 54 is among them. One exception: `reverse_sieve_filter.py` differs on the
CTs; `distributed_worker.py` calls it only on the old fused reverse path, which the RANGE-MINER runs do not use.

The 45 and the 54 are programs that run on VM101 (WATCHER, the window optimizer, Steps 4-6, the coordinators, the
gate and landing scripts) or old one-off scripts. The full lists: `~/tfm_inbox/rig_code_compare_20261203.txt` on
VM101.

Limits: file hashes only. Not checked: files on the CTs that are not tracked on main, JSON and config files, the
CT Python environments, the Proxmox hosts' own files.

## 3. The item for the to-do list

A full code sync to the rigs: copy every tracked code file of the landed commit to each CT, so a rig's tree equals
main and the pre-run check becomes one comparison. Not needed for the three Step 0-6 runs. To be written as a
script (export the landed commit; keep a rollback copy of every file it replaces; add and replace tracked code files
only; delete nothing; compare all hashes), tried on one rig first, then made a runbook step. The CT trees also hold
datasets, chunk folders and result folders, which a sync must leave alone.
