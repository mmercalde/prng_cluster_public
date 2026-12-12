# TFM file-hash policy: live tracker

**Last updated:** 2026-12-02 14:15 PST, by Team Alpha (Claude).
**Rule for this document:** every session that touches the hash work updates the status table and the "Last updated" line before it ends. One row per item. A row is only marked LANDED with a commit hash.

Main is at `d6b4235`.

## 1. The policy (owner, 2026-12-02)

Owner, verbatim (07:48): "it should be apolicy as hash's can be traced and fo an automated learning code being able to trace files is important"

Owner, verbatim (07:55): "the wording is correct BUT i dont want a complete rewrite of the entire code to implment it. task an agent to check"

Owner, verbatim (09:47): "yes, if your plan fixes the major issues do it"

Wording accepted by the owner, **drafted into `CLAUDE.md` (new hard rule 9) and `AGENTS.md` (section 2), not landed**:

> File hashes are policy. Every step records the sha256 of each file it reads as input and each file it writes as output, in that step's own record. A step that checks whether a file is "the right one" checks by hash, never by name, size or date. Reason (owner, 2026-12-02): an automated learning code must be able to trace its files. Existing gaps are listed in the hash survey of 2026-12-02 and are closed a few lines at a time, not by a rewrite.

Ruling file on VM101 (git-ignored): `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt`.

Owner (11:16): the master list `docs/TODO_CONSOLIDATED.md` stays the single place to look; each open hash item gets one line there pointing to this tracker.

## 2. Two words used in this tracker

- **Record:** the step writes down the hash of a file it read or wrote.
- **Check:** the step compares the hash before using the file. On a mismatch it prints ERROR and reports failure, and WATCHER then halts the pipeline at that step.

## 3. The current patch (one file replaces all earlier hash patches)

`/mnt/scratch/tfm_worktrees/sub/20261202-131235-s58h_hashcombine/docs/drafts/hash_policy_v1/HASH_POLICY_COMBINED_20261202.patch`
sha256 `3c9dacca69d6602ab88fbf2d468218054943ab76fd66cbfb2c416e92c76eedcf`, 16 files, against `d6b4235`. Report beside it: `READY_HASH_POLICY_COMBINED_20261202.md`. Not landed. Read in full by the lead; numbers are the agent's own.

History: built by s47h and s48h; fix-ups s51f, s53f, s54f; combined and finished by s58h. Attacked four times (s49x, s50x, s52x, s56y). The last attack (s56y) found 0 breaks. The s58h changes themselves are under attack by s60x (launched 14:12), and the whole patch is in a fresh-copy proof with the Step 2-3 batch (s60p, launched 14:12).

To-do rows, policy wording and "superseded" marks: `20261202-115727-s53d_todolines2/.../TODO_AND_POLICY_WORDING_V2_20261202.patch` (24 files; statuses are a 12:05 snapshot and need one touch at landing).

Other source documents: survey `20261202-075543-s44h_hashsurvey/.../SURVEY_FILE_HASH_20261202.md`; plan `20261202-095607-s48d_hashcheckplan/.../PLAN_HASH_CHECKING_B8_C1_C5_20261202.md`.

## 4. Status table

States: TO DO, BUILDING, BUILT, ATTACKING, PROOF, WITH BETA, LANDED (commit), DECISION NEEDED, PARKED.

### 4.1 In the combined patch. State of all ten: PROOF and ATTACKING (last round)

| ID | What it does | File |
|---|---|---|
| B1 | Step 1 records the hashes of the training and holdout history files it writes | `window_optimizer.py` |
| B2 | Step 1 records the frozen dataset hash and the hash of the bytes it read. **Fails before the window search starts if they differ (owner yes 11:56; moved before the search after attack s56y)** | `window_optimizer.py` |
| B3 | Step 1 records the hash of the Step 0 regime file it read | `window_optimizer.py` |
| B4 | Step 5 records the hash of the history file it trained on | `meta_prediction_optimizer_anti_overfit.py` |
| B5 | Step 6 refuses a model file that is not the one Step 5 recorded, in every mode (owner yes 11:20); named refusal when the recorded model file is missing (owner yes 11:56); an earlier prediction file is moved aside on refusal | `prediction_generator.py` |
| B6 | Step 6 records every input it read, with hash and role | `prediction_generator.py` |
| B7 | Step 4 records its input hashes | `adaptive_meta_optimizer.py` |
| B9 | Selfplay candidate records its survivor file hash, decided by hash; never blocks on an unusual input | `selfplay_orchestrator.py` |
| B10 | Chapter 13 older route records its input hashes (eight roles) | `chapter_13_diagnostics.py` |
| B11 | Draw-ingestion daemon records the hash of the history it writes | `draw_ingestion_daemon.py` |

Test results (s58h, 12 suites, each in its own copy): new suite B1-B6 11/11 gates, 38/38 mutants; new suite B7-B11 7/7 gates, 39/39 mutants; grading link 62 passed; grading code gates 13/13 and 13/13; selfplay 46/46 and 59/59; seven other suites green.

Changes to older tests that Beta must see (listed in the report's FOR BETA section): G17, S5, G19, `s1_defaults`, G61, DEF-KEYS, G-STEP6-SAME, one mutant anchor, and one new field in the sealed Step 6 record. The G17/S5 and DEF-KEYS changes have the owner's yes (10:59).

Known and left open:
- The model file is hashed on a second read after loading (C4, on the master list).
- The window search re-reads the dataset per trial, and those reads are not compared with the frozen hash. Workers verify their own copies at run start.
- The `--config-file` route of Step 1 has no hash.
- Step 6 with no Step 5 identity and a missing model still falls back (audit item, open).
- Survivors hash is dropped at promotion; `synthetic_draw_injector.py` writes no hash.

### 4.2 Policy wording and to-do lines. State: BUILT, waiting for the owner's yes to land

s53d patch: to-do rows, the policy wording in `CLAUDE.md` and `AGENTS.md`, and one "SUPERSEDED" line at the top of the 21 old `TODO_MASTER_*` files (owner yes 11:56). To-do landing check passes (22/22, 14/14). Still to do: skill file pointer to the policy (after landing).

### 4.3 After the Step 0-6 run (plan by s48d; owner answers 10:57)

| ID | What | State |
|---|---|---|
| B8 / P1 | WATCHER runs Step 2 with its hash record by default (owner yes). `step2_apply` stays default off | PARKED; Beta before commit |
| H1 | Reader module `agents/watcher_hash_record.py` | PARKED |
| H2 | Freshness: a differing recorded hash makes the step stale | PARKED; Beta; owner lands by hand |
| H3 | Acceptance: output must match its recorded hash; fail on mismatch (owner yes) | PARKED; same |
| H4 | Results file taken from the step's record | PARKED; same |
| H5 | A matching hash may override a newer file date (owner yes), after one pass of H2 | PARKED; same |

### 4.4 Hash items that live in the Step 2-3 batch

Patch: `20261202-130449-s57f_step23fix/docs/drafts/step06_v1/STEP23_BATCH_V2_20261202.patch` (sha256 `22523545…4a20`) plus `WATCHER_HANDDOWN_V2_20261202.patch` (owner applies by hand). Not landed.

| Item | State |
|---|---|
| C5: Step 3 picks its results folder once | BUILT (s50c) |
| Ramdisk copies checked by content; jobs only to rigs verified in this run (owner 13:04) | BUILT (s43r, s57f) |
| Step 2 refuses a trial whose survivors-file hash is not this run's file (owner yes 13:04) | BUILT (s57f) |
| B17: each Step 2 trial records worker and survivors-file hashes | BUILT (s43b) |
| Two runs sharing one ramdisk folder | TO DO after the Step 0-6 run (owner yes 13:04) |

### 4.5 Other items

| ID | What | State |
|---|---|---|
| C4 | Hash on one read, use on another | on the master list; row extended in the s53d patch |
| B15, B12, B13, B14 | see survey | TO DO (B12-B14 need Beta) |
| C6, C7, C8 | design | TO DO |

## 5. Log

| When (PST) | What |
|---|---|
| 12-02 07:48 | Owner states the policy |
| 12-02 07:55 | Owner accepts the wording, no rewrite; survey agent launched |
| 12-02 09:47 | Owner approves the plan; s47h launched 09:48; s48h and s48d 09:56 |
| 12-02 10:57 | Owner: yes to pin by default, hash over date, fail on mismatch, C5 in the Step 2-3 batch |
| 12-02 10:59 | Owner: yes to the two test changes |
| 12-02 11:16 | Owner: one to-do line per open hash item |
| 12-02 11:20 | Owner: Step 6 refuses a mismatched model in intersection mode too |
| 12-02 11:56 | Owner: fail on dataset mismatch; named refusal for a missing model; mark old to-do lists superseded |
| 12-02 12:11 | V3 of B7-B11 launched after attack s52x found the size/date comparison |
| 12-02 12:44 | Attack s56y on both fix-ups: 0 breaks, 7 weak points |
| 12-02 13:04 | Owner: jobs only to checked rigs; Step 2 refuses on survivors hash mismatch; shared ramdisk folder after the run |
| 12-02 13:12 | s58h launched: final fix-up and one combined patch |
| 12-02 14:11 | s58h finished; lead read the report in full |
| 12-02 14:12 | Fresh-copy proof s60p and last attack s60x launched |
