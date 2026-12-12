# TFM file-hash policy: live tracker

**Last updated:** 2026-12-02 11:02 PST, by Team Alpha (Claude).
**Rule for this document:** every session that touches the hash work updates the status table and the "Last updated" line before it ends. One row per item. A row is only marked LANDED with a commit hash.

## 1. The policy (owner, 2026-12-02)

Owner, verbatim (07:48): "it should be apolicy as hash's can be traced and fo an automated learning code being able to trace files is important"

Owner, verbatim (07:55): "the wording is correct BUT i dont want a complete rewrite of the entire code to implment it. task an agent to check"

Owner, verbatim (09:47): "yes, if your plan fixes the major issues do it"

Wording accepted by the owner, **not yet in `CLAUDE.md` or `AGENTS.md`**:

> File hashes are policy. Every step records the sha256 of each file it reads as input and each file it writes as output, in that step's own record. A step that checks whether a file is "the right one" checks by hash, never by name, size or date. Reason (owner, 2026-12-02): an automated learning code must be able to trace its files. Existing gaps are listed in the hash survey of 2026-12-02 and are closed a few lines at a time, not by a rewrite.

Ruling file on VM101 (git-ignored): `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt`.

Main is now at `d8b4235` (the other TFM chat's docs landing, which added four lines to `CLAUDE.md` section 2). The policy wording must be based on that commit.

## 2. Two words used in this tracker

- **Record:** the step writes down the hash of a file it read or wrote. Afterwards we can prove which file a run used.
- **Check:** the step compares the hash before using the file. On a mismatch it prints ERROR and reports failure, and WATCHER then halts the pipeline at that step.

## 3. Where the facts come from

All paths are worktree drafts under `/mnt/scratch/tfm_worktrees/sub/` on VM101; none is landed.

| Document | Agent | Read in full by the lead? |
|---|---|---|
| Survey: `20261202-075543-s44h_hashsurvey/docs/drafts/hash_policy_v1/SURVEY_FILE_HASH_20261202.md` | s44h | yes |
| Build report B7, B9, B10, B11: `20261202-095605-s48h_hashfields2/docs/drafts/hash_policy_v1/READY_HASH_B7_B9_B10_B11_20261202.md` and its patch | s48h | yes (report and patch) |
| Plan for B8, C1-C5: `20261202-095607-s48d_hashcheckplan/docs/drafts/hash_policy_v1/PLAN_HASH_CHECKING_B8_C1_C5_20261202.md` | s48d | yes |
| Build report B1-B6: `20261202-094824-s47h_hashfields/` (`READY_HASH_B1_B6_20261202.md`) | s47h | **no, finished about 10:59** |

Survey counts: **A = 13** already done, **B = 15** one more field in an existing record, **C = 8** need a design. Agent numbers are the agents' own; the lead has not re-run them.

## 4. Status table

States: TO DO, BUILDING, BUILT (in a worktree, not landed), ATTACKING, ATTACKED, WITH BETA, LANDED (commit), DECISION NEEDED, PARKED.

### 4.1 The six gaps on the Step 0-6 run's path (not governed files)

| ID | What | File | State | Next action |
|---|---|---|---|---|
| B1 | Step 1 records the hashes of the training and holdout history files it writes | `window_optimizer.py` | BUILT (s47h, finished ~10:59) | Lead reads report |
| B2 | Step 1 records the hash of the dataset it used | `window_optimizer.py` | BUILT (s47h) | Lead reads report |
| B3 | Step 1 records the hash of the Step 0 regime file it read | `window_optimizer.py` | BUILT (s47h) | Lead reads report |
| B4 | Step 5 records the hash of the history file it trained on | `meta_prediction_optimizer_anti_overfit.py` | BUILT (s47h) | Lead reads report |
| B5 | Step 6 hashes the model file it loads and **checks** it against Step 5's record | `prediction_generator.py` | BUILT (s47h) | Lead reads report |
| B6 | Step 6 records real input paths with hashes | `prediction_generator.py` | BUILT (s47h) | Lead reads report |

s47h also edited five older test files; the lead must examine why before anything else. Then: attack agent, owner's yes, land. Beta reviews after commit unless a Beta-reviewed test rule changed.

### 4.2 Four one-field gaps off the test-run path

| ID | What | File | State | Next action |
|---|---|---|---|---|
| B7 | Step 4 records its input hashes | `adaptive_meta_optimizer.py` | ATTACKING (built by s48h; attack agent s49x launched 10:59) | Read attack report |
| B9 | Selfplay candidate records its survivor file hash | `selfplay_orchestrator.py` | ATTACKING (s49x) | Read attack report |
| B10 | Chapter 13 older route records its input hashes | `chapter_13_diagnostics.py` | ATTACKING (s49x) | Read attack report; then Beta, flagged |
| B11 | Draw-ingestion daemon records the hash of the history it writes | `draw_ingestion_daemon.py` | ATTACKING (s49x) | Read attack report |

**Test changes that came with these (owner said yes, 10:59):** three older tests compared output to an old version exactly. They now (1) require the new hash field and check it equals the real file hash, then (2) compare everything else to the old version as before.
- `input_sha256` in `tests/test_grading_link.py` (G17) and `tests/test_grading_code_gates.py` (S5). Beta reviewed this rule (X-GRADING-LINK), so it goes to Beta flagged. Fallback if Beta objects: hash in a side file (the lead thinks that is worse); both positions go to the owner.
- `survivors_sha256` in `tests/test_selfplay_nn.py` (DEF-KEYS, DEF-CLI-SAME).

### 4.3 Policy wording

| ID | What | State | Next action |
|---|---|---|---|
| W1 | Wording into `CLAUDE.md` and `AGENTS.md` | TO DO | Base on `d8b4235`; owner's yes at landing |
| W2 | Skill file `docs/TFM_PROJECT_FACTS_SKILL.md` gets a pointer to the policy | TO DO | After W1 (three copies to update, owner's side) |

### 4.4 Make Steps 2 and 3 check, and WATCHER compare hashes (after the Step 0-6 run)

Plan by s48d, read in full. Owner's answers of 10:57 are in the ruling file.

| ID | What | Size (agent's estimate) | State |
|---|---|---|---|
| B8 / P1 | WATCHER runs Step 2 with its hash record (pin) **by default: owner yes**. A boolean flag `--step2-config-pin` in `run_scorer_meta_optimizer.sh`, one manifest entry in `agent_manifests/scorer_meta.json` (owner lands by hand), a type fix in `agents/watcher_applied_types.py`, a new argv test. No change to `agents/watcher_agent.py`. `step2_apply` stays default off (ruling 2026-11-29) | ~8 lines in 3 files + tests | PARKED until after the Step 0-6 run; Beta before commit |
| H1 | Reader module `agents/watcher_hash_record.py`, called by nothing | ~100 lines + tests | PARKED (after the run) |
| H2 / C2 | Freshness: a recorded hash that differs makes the step stale (can only add re-runs) | ~10 lines in `watcher_agent.py` | PARKED; Beta before commit; owner lands by hand |
| H3 / C1 | Acceptance: output must match its recorded hash. **On mismatch: fail the step (owner yes)** | ~15 lines | PARKED; same |
| H4 / C3 | Results file taken from the step's record, not "newest file" | ~15 lines | PARKED; same |
| H5 | **A matching hash may override a newer file date (owner yes)**, after one pass of H2 | ~12 lines | PARKED; same |

Known before the first binding run (from the plan): about 15 new places a run can stop; the first such run must force Steps 2 and 3; rig worker code must be verified; `agents/watcher_loop.py` has no `step2_apply` handling yet.

### 4.5 Other items

| ID | What | State |
|---|---|---|
| C5 | Step 3 picks its results folder twice, two different ways. Two-line fix in `run_step3_full_scoring.sh` | **Owner yes (10:57): joins the Step 2-3 batch.** TO DO when the batch patches are combined |
| C4 | Hash taken on one read, file used from a second read. Seven places; five are a few lines each, two are behaviour changes (plan section 5) | ALREADY on `docs/TODO_CONSOLIDATED.md:51`; TO DO, some rows need Beta |
| B15 | Step 5 model-comparison archive records file hashes | TO DO (waited for s47h's file; s47h is now done) |
| B12 | Outcome-known lines carry the hash of their source | TO DO, needs Beta |
| B14 | Step 1 generation record carries the dataset hash | TO DO, needs the owner and Beta |
| B13 | Dataset check trusts 12 characters taken from the file name | TO DO, needs Beta |
| C6 | Optuna resume picks the newest study by file date | TO DO (design) |
| C7 | Model file falls back to "any file with that name" | TO DO (B5 detects a wrong file; removing the fallback is a behaviour change) |
| C8 | Regime file accepted unchecked when nothing is frozen, outside WATCHER | TO DO (design) |
| new | Step 3 with binding off writes no record of its inputs or output | TO DO line owed |
| new | Hash text is written two ways (`sha256:<hex>` and bare hex); the H1 reader accepts both | noted in the plan |

### 4.6 Fixed elsewhere (tracked in the Step 2-3 batch, listed here so nothing is lost)

| What | State |
|---|---|
| Ramdisk "already loaded" by name only | BUILT (agent s43r); report read; not attacked, not landed |
| B17: Step 2 results and worker code in the main tree; each trial result records worker and survivor-file hashes | BUILT (agent s43b); report read; not attacked, not landed |
| B16: Step 3 reads job files from the main tree | BUILT (s36a/s38f/s42a/s45f) |

## 5. What the fixes do and do not do

- **B1-B6 do:** every input and output on the Step 0-6 path gets a recorded hash, except Step 2 and 3 outputs. Step 6 refuses a model file that does not match Step 5's record.
- **B1-B6 do not:** make Steps 2 and 3 refuse a wrong history file (that is B8), or make WATCHER compare hashes (H1-H5), or close the read-twice gap (C4).
- **B7, B9, B10, B11** record only; they refuse nothing.

## 6. Log

| When (PST) | What |
|---|---|
| 12-02 07:48 | Owner states the policy |
| 12-02 07:55 | Owner accepts the wording, no rewrite; survey agent s44h launched |
| 12-02 08:07 | s44h finished |
| 12-02 09:40 | Lead read the survey in full |
| 12-02 09:47 | Owner approves the plan |
| 12-02 09:48 | Build agent s47h launched for B1-B6 |
| 12-02 09:55 | This tracker created |
| 12-02 09:56 | Build agent s48h (B7, B9, B10, B11) and plan agent s48d (B8, C1-C5) launched |
| 12-02 10:45 | Lead read the s48h report and the s48d plan in full |
| 12-02 10:52 | Other chat's docs landing on main: `d8b4235` |
| 12-02 10:57 | Owner: yes to pin by default, yes to hash over date, yes to fail on mismatch, yes to C5 in the Step 2-3 batch |
| 12-02 10:59 | Owner: yes to the two s48h test changes. Attack agent s49x launched on s48h. s47h finished |
