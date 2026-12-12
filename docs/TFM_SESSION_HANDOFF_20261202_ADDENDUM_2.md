# TFM session handoff 2026-12-02 — addendum 2 (07:50 PST)

New session picked up from `TFM_SESSION_HANDOFF_20261202.md` and addendum 1. Look-only; nothing changed on VM101, nothing committed, no GPU, no rigs.

## Agent state (read 07:42 from `http://127.0.0.1:7698/sub/`)

| Agent | State |
|---|---|
| s42a build (`20261202-072120-s42a_step23auto`) | **still running** — no `.done`, no deliverables in `docs/drafts/step06_v1/` yet. Check-in scheduled ~08:15 |
| s42t blind tests | done, report **read in full** |
| s42r B17/ramdisk map | done, report **read in full** |

## s42t (blind tests) — `tests/test_step23_auto_proof.py`, 21 tests

- At the start state (s38f patch on `75dc413`): 18 red, 3 guards green, as intended. Positive control 7 passed. Agent's numbers, not re-run by the lead.
- Constants s42a must match (test file `:47-51`): variable `TFM_RIG_PROFILE`; opt-out value `config`; override flag `--allow-configured-tree-paths`; refusal rc 2. If s42a chose other names, edit only those lines.
- WATCHER must hand down the **resolved** profile name (`proxmox`/`baremetal`), not the token `default`.
- Not tested (agent's list A3, A5, A8): opt-out with the map missing; whether the Step 3 shell passes rc 2 up unchanged; a map edit while a shell script is running.

## s42r (B17 and ramdisk map) — `MAP_B17_AND_RAMDISK_20261202.md`

- **B17 measured:** Step 2's worker writes results to `$HOME/distributed_prng_analysis/scorer_trial_results/` whatever the working folder is (`scorer_trial_worker.py:556-563`); the collector reads and deletes there (`coordinator.py:2599-2618`). Localhost trials also run the main tree's worker code (`scripts_coordinator.py:887-894`, `:991-996`). Moving the localhost working folder alone does not move the results.
- **Ramdisk measured:** "already loaded" is `[ -f name ]` only (`ramdisk_preload.sh:63-76`). A Step 3 run with `--step2-apply off` (the default) reads old same-named history files silently. Separate fault N1: a child shell inherits the "nodes cached" flag without the node list and preloads zero nodes.
- **Scope note from the agent:** the owner's ruling file names the two faults as B16 and O-6. B17 and the ramdisk check are not in that ruling and not in `docs/TODO_CONSOLIDATED.md:60`. Whether they block the Step 0-6 run is the owner's call.
- Fix options are in the report (B17-a..d; R-a..c; N1). None applied. Any ramdisk fix collides with s42a's edits to `ramdisk_preload.sh` and must be built on top of what lands.
- Open owner question carried from 11-22 (plan O5): Step 2 on VM101 alone or on the fleet. No answer on record.

## s40 (backup builder) — report located

`.../20261201-213716-s40_statebackup/docs/drafts/backup_v1/READY_STATE_BACKUP_20261201.md` (the folder is git-ignored by `.gitignore:89`, which is why the first listing missed it). **Only the agent's closing summary was read** (in `20261201-213716-s40_statebackup.result.json`); the report itself is still unread.

From the summary: dry-run only, nothing installed (matches addendum 1). One full snapshot 1.2 GB, later ones 16-19 MB; git copy 79 MB. **Before any first push:** 11 files were flagged as possibly holding a secret value and the cause was not confirmed; the agent removed the check rather than read the secret files, so those 11 files currently go into the git copy. Report §4.3 has a check that prints file names only. Also the agent's own choices on two selection rules, and a 3.5 GB test folder left at `/mnt/scratch/tfm_state_backup_dryrun_s40_final`.

## Still unread

s37b, s38_U2, s38_U3, s38_U4, s38_T (item 7 Lane 1); the s40 report body.

## Still owed

Ruling files for decisions 10 and 11 (phone, Kamrui key); the to-do lines in section 7 of the main handoff.
