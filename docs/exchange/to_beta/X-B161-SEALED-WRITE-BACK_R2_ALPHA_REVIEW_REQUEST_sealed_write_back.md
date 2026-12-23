# X-B161-SEALED-WRITE-BACK R2: Alpha review request. CODE review before commit (row B161, the sealed pool names its Step 1 generation; Chapter 13 writes the sealed grade back, behind a switch, default off)

**Round 2, and why.** Round 1 of this thread ended with the relay verdict BOUNDARY VIOLATION: while the round 1 relay ran, the lead's own rig parity gate wrote two git-ignored files, `logs/rig_parity_20261223/parity_before.json` and `logs/rig_parity_20261223/parity_before.log`, into main's working tree. Nothing tracked changed. The owner ordered a second review regardless (2026-12-23 2:06 PM: "i would ather have B161 re-reviewed regardless"). The package, the review clone (`~/tfm_worktrees/b161-beta-r1-20261223`, unchanged since round 1) and the nine questions are the same as in round 1; only this paragraph and the round number in the title are new. Round 1's request and Beta's round 1 reply are on main at `a544355`; Beta may read them. During this round nothing of the lead's writes in main's working tree.

Nothing in this request measures hit rate.

## Prior record

**Thread check.** X-B161-SEALED-WRITE-BACK is a new thread. No file name under `docs/exchange/` holds `B161`, `WRITE-BACK` or `SEALED`, and `LEDGER.md` and `DEFERRED.md` have no line with `B161` or `write-back`. Beta has met the subject twice: `from_beta/X-STEP1-SEARCH_R1_BETA_REVIEW.md:121` ("append a separate evaluation record ... leave trial evidence immutable") and `from_beta/X-GRADING-LINK_R1_BETA_REVIEW.md:43` (the sealed orchestrator sent unavailable grades to the S140b writer; since fixed).

**Searches run** (s600a, worktree at `eb11b1b`; run again by s633a at `aafa0c0`: the same counts). Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange docs/drafts` (`TB_RULING_*` covers `TB_RULING_REQUEST_*`). Command: `/bin/grep -rl -- "<term>" S`.

| Term | Files | What they are |
|---|---|---|
| `B161` | 4 | the to-do list; `docs/drafts/b160_20261215/READY_cx_b160_r3/r4/r5.md` |
| `downstream_score` | 12 | the to-do list, B160's and B123's records, the two search-record proposals, the grading-link and Step 1 search threads |
| `get_best_step1_params` | 10 | the same groups, and two `item6_v1` drafts |
| `write_downstream_score` | 4 | the to-do list, B123's and B160's records |
| `step1_generation`, `sealed_write_back`, `sealed-write-back`, `step1_sealed_grade`, `write_sealed_grade`, `study_name_mismatch` | 0 | |
| `B203`, `B204` | 0 | see "The switch" |

Wider searches: `PRIOR_RECORD_b161.md` §1 (s549a, at `64f4242`); the prior-record sections of the two READYs and the two attacks.

**What decides the subject.** RF = `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored; quoted from the lead's extract).
- RF:1881-1884 (2026-12-15 1:36 PM): "So the positive write-back belongs on the sealed route: the sealed pool record carries the Step 1 generation it was built from, and the sealed grader writes back from that."
- RF:1871-1873 (the same block, for B160): "No write-back overwrites another run's score." "A write-back that cannot be tied to a run is skipped and logged, never guessed."
- RF:2519 (2026-12-19 12:06 PM): "B161: point 1, option (b), behind a setting, default off. Point 2, (a) now, (d) as the follow-up row. Point 3, the Step 2-bound generation, tracing first; a record whose two values disagree carries none, is skipped and logged. Point 4, after B133 or U7 lands on those files. It goes to Beta before commit, so Claude or Gemini builds it." Point 1 (b) = credit to every contributing (run, trial) with its row share. Point 2 (a) = rank by `trial_score` only and record the sealed counts; (d) = a separate ranker, row B180.
- RF:4572-4576 (2026-12-22 2:02 PM block): "Yes to all twelve recommendations" (P1 to P12, `OWNER_POINTS.md`), with notes on P3, P5 and P10, quoted where they apply below.
- RF:4983 (2026-12-22 6:58 PM): "B161: only switching it on waits on B203 and B204; the build does not."
- RF:5085 (2026-12-22 9:13 PM): "B161: yes, one Claude fix round on the Kamrui now, before Beta: F1 (the study name must match in the look-up, with its own skip reason) and the two small items next to it."
- RF:5098 (2026-12-22 9:42 PM): "B161 empty study name: keep the skip."
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:259-269` (§2.8, accepted by the owner 2026-11-14 as `PRIOR_RECORD_b161.md` §2 records it): "A hit-rate result is a separate append-only record ... Trial rows are not updated ... It is not attribution to a trial."
- Rows B160 (`docs/TODO_CONSOLIDATED.md:428`), B161 (`:429`), B180 (`:448`), B166 (`:434`), B35 (`:302`), B186 (`:454`, the G-NONSCREEN re-pin).

**Labels.**

| Item | Label |
|---|---|
| The record carries its Step 1 generation; write-back from the sealed grader; credit (b); ranking (a); default off | ALREADY RECORDED (RF:1881-1884, RF:2519) |
| P1 to P12 | ALREADY RECORDED (RF:4572-4576) |
| The append-only table; trial rows not updated | ALREADY RECORDED (§2.8; P6) |
| F1, F2, F3 fixed | ALREADY RECORDED (RF:5085) |
| Empty study name is skipped | ALREADY RECORDED (RF:5098) |
| F4, F5, F6 (s582a) and N1 to N5 (s589a), left as they are | NEW, stated limits |
| The `--result-json` fault on a damaged ledger line | NEW (s589a), on main, not made by B161 |
| Round 2: B161's line registered by text in `tests/test_discovery_boundary.py` | NEW (test only); the method is ALREADY RECORDED (`c265d3c`, row B186) |
| The refit after B166: package moved, B166's marker for `window_optimizer_bayesian.py` replaced by its sha | ALREADY RECORDED: the refit in RF:5004, the marker's replacement in `docs/drafts/d4_landing_prep_20261222/READY_D4.md:186` |
| Anything that changes a ruling | none |

**Not searched:** the owner's ruling file itself, VM101, SER8, the private repository, the lead's board, the Codex and Gemini inboxes, project files outside the repository.

## Request

- **Review class: BEFORE COMMIT** (owner, RF:2519).
- **Base commit:** `aafa0c09e7b9eacc56762ff55225ef9f1540bbb7` (main, B166 landed). The package is `package_b161_r3refit.diff`: round 2 (`package_b161_r2.diff`, on `eb11b1b902b2fcd89317cd3c74960e6df0755d99`) refitted. See "Refit after B166".
- **Does it apply:** yes. `git apply --check package_b161_r3refit.diff` on `aafa0c0` returns 0. `package_b161_r2.diff` does not apply there. B150 (in `eb11b1b`) changed `prediction_generator.py` too, at `:682`, `:716` and `:1160`, away from B161's hunks, and `utils/step2_config.py`, but only `iter_rows`; `check_row_stamps`, which the function B161 edits calls (`_w2_input_identity`), is not changed. B166 changed none of the five production files except `window_optimizer_bayesian.py`.
- **What was run where.** Reruns on `aafa0c0` are under "Refit after B166". Every other count in this request is from before the refit: under "Evidence" on `9f3db39` plus round 1, or on `7e99095` for the first build (no `.py` file differs between those two commits), and under "Round 2 and the landing proof" on `eb11b1b`.
- **Where the work is:** `~/tfm_worktrees/b161-beta-r1-20261223` on VM101, HEAD `aafa0c09e7b9eacc56762ff55225ef9f1540bbb7`, no remote, `package_b161_r3refit.diff` applied and not committed (git tree of base plus package: `e2d07d5921a57a596a4dd09ff298cf606cb2e880`). Records are in that clone, in `docs/drafts/b161_landing_prep_20261223/records/`, and are read-only.
- **Boundary:** write nothing except your review file. Run anything under a temp directory. Synthetic fixtures and temporary databases only: no real ledger, receipt, grade file or `prng_analysis.db`.

**Files** (sha256 and lines after `package_b161_r3refit.diff` on `aafa0c0`). `+`/`-` from `git apply --numstat`.

| File | +/- | Lines | sha256 |
|---|---|---|---|
| `prediction_generator.py` | 111/3 | 2150 | `16dd95680f8c2a9616fb07ac59265f20590e8e66dcfcffcebb2eb1d1f113ebce` (on `9f3db39`: 2132 lines, `c04c85cee153685842fa92fd3dd36cb6d180759d52cd321611c1073db2939829`) |
| `chapter_13_diagnostics.py` | 20/2 | 1470 | `90280f7ef5804e3632197bf4fd45d3cb6b1032701b1aaa64be46ec58983cc79c` |
| `chapter_13_orchestrator.py` | 101/1 | 1513 | `401d650460e21a8f78dcaf874c885784c4457247ad23cca79a13504871f0a06c` |
| `database_system.py` | 117/2 | 830 | `8c513b5a1e324a1ac4a87f115149d26d03a04adfcf10e2202facf90ecc7d8f54` |
| `window_optimizer_bayesian.py` | 1/0 | 3030 | `11410b315da2d022515f4d6e3d4d60ee6d969eaa1b65b75ccf7abbf1bd359e3e` |
| `tests/test_b161_sealed_write_back.py` (new) | 1094/0 | 1094 | `ff4e0b8e38b8249e017fe38623f588b688aef42ddd695f2f9ed0440c39e70e9f` |
| `tests/test_discovery_boundary.py` (round 2, refitted) | 47/3 | 2576 | `c0ae9b4c6bf305ec755367578573a57185eeaa6dcce620be913cb8f2c312ed94` |

How the hashes were checked: s633a computed all seven on `aafa0c0`. Five equal round 2's on `eb11b1b`; `window_optimizer_bayesian.py` and `tests/test_discovery_boundary.py` differ, because B166 changed both files. Before the refit: the first build's sum file (s577a) lists the six files of round 1. s600a hashed the files again in the working folders of s588a and s589a on the Kamrui. Three equal the first build's sums (`prediction_generator.py`, `chapter_13_diagnostics.py`, `window_optimizer_bayesian.py`). The other three differ from them, because the fix round changed them. The fix round's own sum file lists only its three documents, so for these three there is no sum file to compare with; the two folders agree with each other, and the git blob ids equal the ids in the diff's `index` lines.

**Records**, in `docs/drafts/b161_landing_prep_20261223/records/`. The last 18 passed `sha256sum -c` against the lead's sum files (s624a). The first three are s633a's, in that job's `SHA256SUMS`.

| Record | sha256 |
|---|---|
| `package_b161_r3refit.diff` (the whole change on `aafa0c0`: this is what you review) | `aec51043c968eec526ec27d222197f1701e1d8cae5d824454c610fac15e4695f` |
| `refit_only.diff` (the two files that differ from round 2 on `eb11b1b`; it holds B166's own changes too) | `0cc45d82bc8445887de649a7fedd04a0b8af3a882930e2762dd5c1ba7afc2e5a` |
| `READY_b161_refit.md` (s633a) | `8c89c7a8ea658fc3b17563ea5306b76ed3d445ebe7bbf933caadf060a1cd6623` |
| `package_b161_r2.diff` (round 2, before the refit) | `e910393fd47db5724158d392ea659e56aea4c151a459afeb4994d0ef33209858` |
| `r2_only.diff` (round 2 alone, one test file) | `e7cb424280f756413ddf32281bc05df4c3666954cb3f07594c5c58d3fa4e85a5` |
| `package_b161_r1.diff` (round 1) | `d8c1f897b12801d0b34bbd9920e6071cfa422fedebe4fc074d31c6e8235403df` |
| `fix1_only.diff` (the fix round alone) | `dca209b7649da4244fd6d6a709f472f495f99868d9dd5c022883b6385a78fb2a` |
| `package_b161.diff` (first build) | `5ab7ce2eeeecc5bf95309a05a471562fd5864d4aa83fad6855a85d3f1feb8e44` |
| `READY_b161.md` (s577a) | `399362363b7ebb982a05d655e6845996f213ac689dbdb7ff4183a7e3c30b88e7` |
| `ATTACK_s582a.md` | `d26c01a6b6adb12f59c1e5702ed27dcae8dbd1ce2951ded968a71d597d00494b` |
| `tests_s582a.py` | `35dd635e7cf1ab978e3fd5a312a408d78c1d944404567ace85add7f9c48d688b` |
| `READY_b161_fix1.md` (s588a) | `e8ad1d19191eaeacaec1a5b78c6ad4a5c1dc2c2ba876e98bdcf16736f9377146` |
| `READY_b161_fix2.md` (s616a) | `26918f3830071395bc4d925b52186d064bcd8d51194289c83cf0780e5fe1b74e` |
| `ATTACK_s589a.md` | `709ebb49a49d18ddbc3c27f5927e4d23d55598fe01d156a2518c4d5bc2b4b2ab` |
| `tests_s589a.py` | `1e92e2cc238e7df9534d5a5ecfbf8a5f974949d1045771007a30f74782fa6f36` |
| `BRIEF_b161.md` | `39b1da78e77fa4a1734d2dff8f6e99f07ab4adeba906bba30cb724d0607fb137` |
| `PRIOR_RECORD_b161.md` | `f57bcf894bebc9040980bcc220ddc04cbb82be36b29a5970e012ad29e142adbf` |
| `OWNER_POINTS.md` | `a533149955ad6f69b0a83804c81afa0d0f2812f7d607968952bd17cdd16682ac` |
| `OWNER_RULINGS_b161.txt` | `9dd5fddd1f801f74eefb23efb6c991b46a5bfe1a779aff94d717d8eaaa48b569` |
| `VERDICT_s620a.md` (the check of round 2 and of this request's draft) | `10b3f1436272be1ca0fbf72208f1579e78c176c5f052017a16fdf839dc250792` |
| `PROOF_NOTE2.md` (the lead's proof facts, 2026-12-23 10:10 AM) | `fa079c2004ff7bd74963e30142e7ce9eb5f35e82c05f6a62392344ac7bc79fac` |

`ATTACK_s589a.md` prints the start of a wrong sum for `package_b161_r1.diff` in its header (`dca209b7649d...`, which is `fix1_only.diff`). The code it attacked is the package's: the six files in its working folder have the hashes in the file table above (for `prediction_generator.py`, the one on `9f3db39`; for `window_optimizer_bayesian.py`, `6b9853070d88...`, before B166).

**Who did what.** Built by a Claude agent (s577a). Attacked by a Claude agent that wrote none of it (s582a: no BREAK). One fix round (s588a: F1, F2, F3). Attacked again by a Claude agent that wrote none of it (s589a: no BREAK, no GAP, "Ready for Beta: yes"). Round 2 (s616a, a Claude agent) changed one test file. s620a, a Claude agent that wrote none of it, checked it by reading: it holds. The refit (s633a, a Claude agent that wrote none of B161 or B166) moved the package onto `aafa0c0`; no other agent has checked the refit.

## Refit after B166

B166 landed as `aafa0c0`. It changed two files that B161 also changes: `window_optimizer_bayesian.py` and `tests/test_discovery_boundary.py`.

- **What was redone in production code: nothing but the position of one hunk.** In all five production files the added and removed lines are round 2's, line for line. B161's line in `window_optimizer_bayesian.py` moved from `:1539` to `:1573`. The other four files have the same sha256 as in round 2, and `tests/test_b161_sealed_write_back.py` is unchanged.
- **What was redone in `tests/test_discovery_boundary.py`.** Round 2's lines, its registration of B161's line and its three mutants L1 to L3 are carried over unchanged. One line of B166's registration had to change. B166 registered its own lines with a marker, `_D4_THIS_COMMIT`, that reads them from the working tree. B161's new line sits above eight of B166's twelve registered places in `window_optimizer_bayesian.py`, so with the marker the gate would read those eight one line too early and be red. The entry for that file now names the landed commit, `aafa0c0` (`:1996-1998`), as B166's own note asks (`:2121-2127`); its offsets are unchanged. The two entries for the other Step 1 files keep the marker, because B161 does not touch those files.
- **How that was checked.** The gate's text comparison, run by a script on the test file's own functions and tables (the test file itself was not run): equal for all three Step 1 files; with the marker left in, different for `window_optimizer_bayesian.py`. Changes to that file which the comparison accepts: 0 of 264 one-character changes in B161's line, 0 of 6008 extra lines at every place in the file, and not the file with B161's line missing.
- **Not run: `tests/test_discovery_boundary.py` itself.** It needs more than the Kamrui's 4 GB limit. Rerun on VM101 with this package: 28 of 28 gates, 86 of 86 mutants detected, COMPLETION SENTINEL: PASS, exit 0 (the lead, fresh clone of `aafa0c0` plus this package with no remote, 2026-12-23 1:09 to 1:10 PM, CPU only; log kept on VM101)..
- **What was rerun** (Kamrui, on `aafa0c0` with the package and on `aafa0c0` alone, one file at a time, 4 GB limit, no swap): the 31 files of B161's Kamrui proof list that import or name a path B166 changed. `tests/test_b161_sealed_write_back.py`: 52 passed (not on `aafa0c0` alone). With the package 20 of the 31 end with exit 0 and 11 do not; one of the 11, `tests/test_step1_search_record_stage1.py`, is red only for want of a dataset and passes in both trees with a made-up one. Every red name is the same in both trees, except two that come from the package being uncommitted there: finding C1 of `scripts/todo_landing_check.py` (no to-do edit), and Gate 22 of `tests/test_s172_phase4_coordinator.py`, which refuses uncommitted `.py` files (the other 62 checks pass). The table is in `READY_b161_refit.md`.
- **Limits of the rerun.** The real dataset was not opened. Three files that read it ran with a made-up one; one test of `tests/attack2_item7/test_res_leak.py` that reads the real file was left out. `tests/test_gate12_cleantree_admission.py`, `tests/test_loop_entry_replay.py` and `tests/test_loop_wiring.py` run on VM101 only and were not rerun. Four B166 test files that name a path B161 changes, one of them through a helper, are on no B161 list and were not run: `tests/attack_s411a/test_s411a_runs.py`, `tests/test_step1_b123_d4_s409a_lock.py`, `tests/test_step1_b123_d4_s434a_m10.py`, `tests/test_d4_attack_s552b.py`. B161's own mutants were not rerun.


## What the package does

Line numbers are in the tree after `package_b161_r3refit.diff` on `aafa0c0`, unless a line says otherwise.

**W1. Step 6 records the generation: `prediction_generator.py`.**
- `PredictionConfig.from_json` keeps the config's five `published_*` fields and the config's hash from the one existing read (`:254-255`, `:311`), on a private attribute. `to_dict` is unchanged.
- `_w2_input_identity` reads the model sidecar once as bytes, parses and hashes those bytes (`:1571-1574`), and hands out `data_context.step2` through a new optional argument (`:1580-1581`). The record it returns is unchanged.
- `_step1_generation_record` (`:1657-1701`) builds the field `step1_generation`. Its state is `bound` only when the config's `published_artifact_sha256` equals the sidecar's `data_context.step2.survivors_npz_sha256` (compared at `:1685`). Otherwise the state is `none`, with a reason. It reads no file.
- `_b161_contributors` (`:1627-1654`) lists every contributing trial: run id, Optuna trial number, study name, rows.
- `_seal_records` puts the same object on every record of the run, abstentions too (`:1745`, `:1776`). A `none` state logs one warning, prints one line on stderr (`:1746-1749`), and never stops the seal.

**W2. Chapter 13 carries the field: `chapter_13_diagnostics.py`.** From the one existing read of the graded record, `load_sealed_grading` adds four `due_record_*` keys (`:345-350`, `:402`), only when the caller passes `carry_step1_generation=True` (`:221`). The orchestrator passes it only with the switch on.

**W3. The switch and the write-back: `chapter_13_orchestrator.py`.** See "The switch". `_b161_field_problem` (`:112-149`) checks the carried field again. `_b161_write_back` (`:353-394`) calls the writer. The call site is in the sealed branch of `run_cycle` (`:458-460`).

**W4. The table and its writer: `database_system.py`.** `write_sealed_grade` (`:566-671`) appends one row per contributing (run, trial) to a new table, `step1_sealed_grade`. The table is created only there, after `BEGIN IMMEDIATE` (`:589`, `:621-636`). Insert only, `ON CONFLICT DO NOTHING` (`:659-662`). `step1_trial_history` is not updated and `downstream_score` is not written. A contributor is tied only when run id, trial number and study name match one verified history row (`:593-612`).

**W5. Ranking: `database_system.py:673-689`.** `get_best_step1_params` orders by `trial_score DESC, recorded_at DESC` (`:686`), where it was `COALESCE(downstream_score,trial_score) DESC, recorded_at DESC`. The returned keys are the same. Its one live caller found is the Route B warm start (`window_optimizer_integration_final.py:3536`).

**W6. The run id: `window_optimizer_bayesian.py:1573`.** Each `published_trials` entry in `optimal_window_config.json` gains `"run_id": sc["run_id"]`.

## The switch, and what it does not cover

`--sealed-write-back {off,on}`, default `off` (`chapter_13_orchestrator.py:1354-1357`). It is passed to the class only when `on` (`:1435`). The class refuses any other value, and refuses `on` without `pool_source='sealed'` (`:191-195`). It is read in one place in the cycle (`:459`).

**It is not wired into WATCHER's loop.** The loop's Chapter 13 command (`grade_argv`, `agents/watcher_loop.py:912`) does not name the flag, and the package changes nothing under `agents/`.

**When it is on.** Only a counted grade of the primary arm for the due draw, written by this cycle (`counted_due_new`, `:361`), is written back, and only from a `bound`, whole field. The four `due_record_*` keys then also reach three diagnostics files: `post_draw_diagnostics.json`, its copy in `diagnostics_history/`, and `.previous_diagnostics.json` (s582a, "Production files").

**The switch covers the write-back only. Three changes are active with it off:**

| Change | Where it shows |
|---|---|
| W1, always on (owner P1) | Every newly sealed record gains the top-level key `step1_generation`, so its bytes and `record_sha256` differ from what BASE would write. `config_id` does not change. A `none` state adds one warning and one stderr line per sealing run |
| W6, always on (owner P5 (i)) | `optimal_window_config.json` gains `run_id` in each `published_trials` entry |
| W5, always on (owner point 2 (a)) | The Route B warm start no longer uses `downstream_score`. The pick changes only where old `downstream_score` stamps exist; their count on VM101 was not read |

With the switch off, Chapter 13's own files, log line and result equal BASE's (Evidence, "Switched off").

**B161 lands switched off. What must hold before it is turned on (owner, 2026-12-22):**
- Rows B203 and B204, by ruling. RF:4983, the owner's words: "B161: only switching it on waits on B203 and B204; the build does not." Neither is on `docs/TODO_CONSOLIDATED.md` at `aafa0c0`, so this request cannot say what they hold.
- RF:4686 (2026-12-22 3:12 PM block), the same two rows by what they do: "Put on the M1 path list, each with its slot: the apply gate case and Step 6 reading `scored`. B161's sealed write-back waits on both." No ruling line makes B166 a condition of the switch-on (the lead searched the ruling file on 2026-12-23); B166 bears on B161 only through the landing order below.
- Owner note P10 (RF:4575): the switch "goes into the switched-off register the day it lands, with what must hold before it is turned on."
- Owner note P3 (RF:4573): "on WATCHER's default route (Step 2 off) nothing is written back until B35's pin default lands."
- Landing order (note P5, RF:4574: "Say which lands first and who refits"): B166 lands first and B161 is refitted after it. RF:5004 says of B161: "It is built on main and refitted after B150 and B166". Both have landed (B150 in `eb11b1b`, B166 in `aafa0c0`), and this package is the refit. See "Refit after B166".

## Findings of the two attacks

**s582a, on the first build.**

| # | What | Now |
|---|---|---|
| F1 | A sealed grade could be written for a trial that did not find the rows: a checkpoint from before B160, resumed into another study, with the same trial number | **Fixed.** Study name added to the match, its own reason `study_name_mismatch`, checked before the duplicate check (`database_system.py:602-608`). Tests g26 (both cases, through the real Step 1 route), g27 |
| F2 | A `GRADED_HIT` with a null `membership_hit` was stored as 0 | **Fixed.** Nothing is written, reason `membership_hit is null` (`database_system.py:582-586`). Test g28 |
| F3 | With the switch on, started outside the repo root, an empty `prng_analysis.db` was made in the working folder | **Fixed.** Nothing is made or written, reason `no prng_analysis.db in the working folder` (`chapter_13_orchestrator.py:81`, `:368-369`, `:373`). Test g29 |
| F4 | Step 6 binds a contributor with a negative trial number; the write-back then refuses the whole record | Stated limit, not changed (`prediction_generator.py:1649`, `chapter_13_orchestrator.py:144`) |
| F5 | A field that is the literal text "absent" is logged as "sealed before B161" | Stated limit, not changed (`chapter_13_orchestrator.py:125`) |
| F6 | A newline in `published_generation_error` splits the `[B161]` log line in two | Stated limit, not changed (`prediction_generator.py:1677`) |

**s589a, on the fixed package.** Five nits, none changed; "none of which needs a change before Beta".

| # | What | Where |
|---|---|---|
| N1 | The `study_name_mismatch` log line prints run, trial and rows, but neither study name. An entry with no name at all gets the same word | `database_system.py:602-606`, `:615` |
| N2 | `membership_hit` as text or a fraction is stored by truth value: `"0"`, `"false"` and `0.5` become 1. Not reachable today: `pool_contract.py:1307` always sets true or false | `database_system.py:587` |
| N3 | The builder's list of consumers of the reason words leaves out three: `chapter13_cycle_history.jsonl`, the `--result-json` file, and WATCHER's digest check of that file. s589a ran all three; none breaks | `chapter_13_orchestrator.py:648`, `:1249`; `agents/watcher_loop.py:966` |
| N4 | Two entries with the same run, trial and name cannot be told apart. The first listed is written. No Step 1 route found makes such a pair | `database_system.py:607-608` |
| N5 | One docstring line is 130 characters long | `database_system.py:575` |

**Three tests of `tests_s582a.py` are red after the fix.** They pin the old behaviour.

| Test | Why it is red |
|---|---|
| `test_f1_no_credit_to_another_studys_trial[0]` | It passes now. It is marked as a strict expected failure, and pytest reports a pass of such a test as red |
| `test_f2_null_membership_hit_is_not_written_as_a_miss` | The same |
| `test_relative_database_is_made_in_the_cwd` | It asserts that the empty database **is** made. F3's fix stops that |

`tests_s589a.py` holds the turned-around versions. Neither attack file is part of the package.

## Evidence

Kamrui, CPU, `~/venvs/torch`, one test file at a time under a 4 GB limit.

| Suite | Fixed package, builder (s588a, "Counts") | Fixed package, attacker (s589a, "Counts against READY") |
|---|---|---|
| `test_b161_sealed_write_back.py` | 52 passed | 52 passed |
| the same, `--mutants` | 36 of 36 killed | 36 of 36 killed, identical table |
| `test_grading_link.py` | 61 passed, red G61 | the same, same assertion text |
| `test_grading_code_gates.py` | all pass, all mutants killed | the same |
| `test_c13_audit_result_g.py` | 10 passed | 10 passed |
| `test_b160_step1_run_identity.py` | 20 passed | 20 passed |
| `attack_s386a`, `attack_s388a`, `attack_s390a` | 6, 10, 6 passed | 6, 10, 6 passed |
| `test_seal_damaged_b133.py` | 56 passed | 56 passed |
| `test_lost_receipt_b193.py` | 14 passed | 14 passed |
| `test_b183_ledger_header.py` | 18 passed | 18 passed |
| `test_hash_policy_b1_b6.py` | 11 of 12, red ENC | the same |
| `test_step1_b123_published_trial_config.py` | 530 passed | 530 passed |
| `tests_s582a.py` | 58 passed, 3 red (above) | the same 3 red |
| `tests_s589a.py` | | 66 passed |
| `test_hash_fields_b7_b9_b10_b11.py` | not run on the Kamrui. The lead's run on VM101, round 1: all pass, all mutants killed | not run |

- **The two known reds are also red on BASE** (s577a, "Suites"; s582a, "Suites"). They were not rerun on BASE after the fix round. G61: Step 5 sidecar keys that exist only in the new default. ENC: "`prediction_generator.py: 3 json.load/json.loads calls, want 4`"; BASE has 3 and the package keeps 3.
- **Red, then green.** First build: 41 of its 43 cases fail on BASE (s577a). Fix round: 5 of the 52 fail on the unfixed code: g26[0], g26[5], g27, g28[None], g29 (s588a). In s589a's own file, 31 of the 65 tests it then had failed on the package before the fix.
- **Mutants.** 32 from the first build and 4 new (F1a by g26, F1b by g27, F2a by g28, F3a by g29). The older 43 cases kill none of the four new ones (s588a; s589a did not rerun this).
- **Switched off.** The builder's g9, G53, GA2 (default files against `2eb65de`) and s582a's every-file test pass (s588a, s589a). s589a also ran the real command on BASE and on the package in three cases, comparing exit code, stdout, stderr and every file, with times, durations, process ids, folder names, traceback line numbers and `payload_sha256` masked: equal. One first run of the every-file test failed on a clock tick inside a file (s588a, "Stopped on"); it passed in every later run.
- **The attack on F1** (s589a §2): old and new checkpoints, reversed entry order, a study deleted and made again under the same name, names that differ in case, space or Unicode form. No grade was written for another study's trial.
- **With other packages** (s582a, on the first build): B161's 43 tests passed with an earlier B150 package applied, and with B166's package applied. Both applied in either order. Not repeated with the fix round.

**Round 2 and the landing proof.**

- **Round 2 is tests only** (s616a, a Claude agent). `tests/test_discovery_boundary.py` compares three Step 1 files with an old commit plus a list of registered changes. B161's one line in `window_optimizer_bayesian.py` (`:1539` on `eb11b1b`, `:1573` now) was not registered, so gate G-NONSCREEN was red. Round 2 registers that line by its exact text, between its two neighbours, once. It adds three mutants: the line changed by one character, an extra line beside it, an extra line elsewhere. No production file changed: the five production files are byte for byte those of round 1.
- **Run by the builder on the Kamrui:** all 28 gates, one at a time, pass. Q2e, W4 and the three new mutants are detected. The other 81 of the 86 mutants were not run there.
- **Checked** by a Claude agent that did not write it (s620a, by reading): it holds (`VERDICT_s620a.md`, answer 8). **VM101 rerun of the file with round 2**, in a fresh clone (`PROOF_NOTE2.md`): 28 of 28 gates, 86 of 86 mutants detected, sentinel PASS.
- **The landing proof** ran on the Kamrui on `eb11b1b` plus round 1, NEW only, one file at a time, each with a 4 GB memory limit and no swap. It ended at 9:44 AM on 2026-12-23. The list has 74 lines: 63 ended zero, 1 was stopped at the memory limit, 10 ended not zero. No proof file other than `tests/test_discovery_boundary.py` was rerun with round 2.
- **The 10 that ended not zero.** Each is also run on `eb11b1b` alone (BASE), on the same machine. State at 10:10 AM:

| File | With round 1 | BASE |
|---|---|---|
| `tests/test_grading_link.py` | 1 failed, 61 passed | the same (the known red G61 on main) |
| `tests/test_hash_policy_b1_b6.py` | 1 failed, 11 passed | the same (the known red ENC on main) |
| `tests/test_pwc_backup_stage3.py` | exit 1 | exit 1, same last line |
| `tests/test_s172_d6_2_checkpoint_reconciliation.py` | exit 1 | exit 1, same last line |
| `tests/test_s172_miner_seed_start.py` | not zero | not yet known |
| `tests/test_s172_phase6_p05_dataset_authority.py` | not zero | not yet known |
| `tests/test_s172_run4_routing_patch.py` | 25 of 26 pass | not yet known |
| `tests/test_seed_domain_cursor_amendment.py` | not zero | not yet known |
| `scripts/todo_landing_check.py` | 3 findings against base | not yet known |
| `tests/test_registry_ll_register.py` | 1 failed, 8 passed | not yet known |

  "Not yet known" is the state at 10:10 AM. All of these but `tests/test_grading_link.py` were run again after the refit, with and without the package; those results are under "Refit after B166".
- **The file stopped at the 4 GB limit there** is `tests/test_discovery_boundary.py`. That is neither a pass nor a red. Rerun alone on VM101, it was red with round 1 (G-NONSCREEN; 82 of 83 mutants) and green on `eb11b1b`. This is the red that round 2 answers. The file runs on VM101 only from now on.
- **The six host-dependent files, on VM101, with round 1:** `test_gate12_cleantree_admission` 31 of 31; `test_hash_fields_b7_b9_b10_b11` all pass, all mutants killed; `test_ll_feature_settings` 51 of 51 gates, 15 of 15 mutants; `test_step23_auto_proof` 21 passed; `test_loop_wiring` 10 of 10, the same as `eb11b1b`; `test_loop_entry_replay` 2 failed, 10 passed, the same two names as `eb11b1b` (E09, E28, known). The two loop files ran in a fresh clone each: in the runner's shared clone they had stopped in set-up on files `test_ll_feature_settings` left under `data/`.

## Stated limits (not asked to fix; listed so the review can say if one is wrong)

1. `tests/test_hash_fields_b7_b9_b10_b11.py` has a result on VM101 only: with round 1, all pass and all mutants killed (`PROOF_NOTE2.md`). On BASE it was killed at the 4 GB limit on the Kamrui (exit 137, s577a). Its B10 gate reads `chapter_13_diagnostics.py`.
2. L1: on WATCHER's default route (Step 2 off, B35) every record carries `none` and nothing is ever written back until B35's pin default lands. The learning loop's own Step 6 already uses the `scored` source, so there only the Step 2 binding is missing (s582a, "Limits").
3. L2: only the due draw's counted grade is written back. Draws graded in a back-fill are not (P7).
4. L3: Step 6 trusts the config's description of the published generation. Its hash is recorded; the accumulator is not read again. **A `bound` field whose two digests agree with each other and with nothing Step 6 read is written** (s582a, by a hand-made seal with a receipt). Only Step 6 makes this field.
5. L4: two generations with equal NPZ bytes are not told apart by the digest. The record names the newest.
6. L5: each record copies the contributors list, so a long-lived generation makes each ledger line longer.
7. L6: `downstream_score` stamps from before B160 stop affecting the Route B pick once W5 lands. Their count on VM101 was not read.
8. L7: credit is shared, not assigned. Every contributing trial gets the same grade, with its row share.
9. L8: nothing reads the new table yet. Ranking on it is row B180.
10. L9: the write-back runs only in the cycle that writes the grade. If it is skipped in that cycle, for any reason, or the switch is off, that grade is never written back later. The skips are logged.
11. L10: a record without `pin_digest` in its Step 2 block can still be `bound`, with `step2_pin_digest` null.
12. P8: the first grade of a record, target and arm stands. A later grading version writes nothing and is logged, also when its result is the same.
13. F3's edges: the database is checked and then opened; if it is deleted between the two, SQLite makes an empty one. A `prng_analysis.db` that exists but is empty or has no history gets its tables, as before. If Chapter 13 starts in a folder without `prng_analysis.db`, nothing is written back and one line is logged per cycle. This matters once the switch is wired into WATCHER's loop, which starts it in the workspace root.
14. In the same study resumed from a checkpoint older than B160, the first trial's credit is skipped (`no_verified_trial_history_row`). The study check does not cause that (s589a §2).
15. A locked database holds the cycle about 5 seconds, then the grade is skipped (s582a).
16. An empty or null study name never matches (owner RF:5098: "keep the skip").
17. F4, F5, F6 and N1 to N5, above.
18. B166 changed the same Step 1 file, `window_optimizer_bayesian.py`, and `tests/test_discovery_boundary.py` (P5; B166 first, RF:5004). B161 is refitted onto it. The proof files that import or name a path B166 changed were rerun on the Kamrui with the limits stated under "Refit after B166"; the files that run on VM101 only were not.
19. **On main, not made by B161:** with `--result-json` and a damaged ledger line, Chapter 13 ends with exit 99 and writes no result file (`TypeError: '<' not supported between instances of 'str' and 'NoneType'` in `_canonical_sha256`). BASE does the same (s589a, "For the lead").

## Questions

Answer each with one position: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION` or `NEEDS EVIDENCE`.

**Q1. The study-name match (F1).** Is the look-up at `database_system.py:591-617` complete: can a contributor whose study name is not that of the verified (run id, trial number) row still be tied? Does every such case get its own reason, `study_name_mismatch`, and not another one? One contributor credited to another study's trial is an OBJECTION.

**Q2. Two values that disagree.** The ruling is that such a record "carries none, is skipped and logged" (RF:2519). The checks are `prediction_generator.py:1685` at the seal and `chapter_13_orchestrator.py:137` at the write-back. Is there a path on which a record whose `published_artifact_sha256` and `survivors_npz_sha256` differ is written back? Is stated limit 4 (a hand-made field that agrees with itself) correctly a limit?

**Q3. No silent skip, no silent write.** With the switch on, does every path that writes no row log a line with a reason (`chapter_13_orchestrator.py:361-394`; `database_system.py:582-586`, `:613-620`, `:646-652`, `:663-671`)? Does every write leave a log line? Is there a case where only some contributors are written and the log or the row's `rows_skipped` does not show it?

**Q4. Default off.** With the switch off, does any byte of Chapter 13's output differ from BASE? Is the table under "The switch, and what it does not cover" (W1, W5, W6) the full list of what changes elsewhere? A fourth change is an OBJECTION.

**Q5. Only the sealed route.** Is the write-back confined to `pool_source='sealed'` (`chapter_13_orchestrator.py:193-194`, `:458-460`)? Can a legacy cycle, a near hit, an abstention, an `ERROR_*` state, another arm's grade or a back-filled grade reach `write_sealed_grade`?

**Q6. The table.** Is `step1_sealed_grade` append-only in every path, created by the writer only, and are trial rows left alone (`database_system.py:588-662`)? Does the unique key (`:633-634`) with "the first grade stands" (`:637-652`) keep a rerun or a later grading version from adding or changing a credit?

**Q7. Readers of what is always on.** Does any reader of a sealed record, of `optimal_window_config.json` or of `published_trials` on `aafa0c0` refuse or misread the new keys (W1, W6)? One such reader is an OBJECTION.

**Q8. The sidecar read and B150.** `_w2_input_identity` now parses the sidecar from bytes with the locale's encoding (`prediction_generator.py:1571-1574`). Is that the same result as `read_text()` for every sidecar? Does anything in B150's change to `prediction_generator.py` or `utils/step2_config.py` alter what B161 relies on?

**Q9. Round 2 and the refit.** Does the registration in `tests/test_discovery_boundary.py` (`:1237-1238`, `:1861-1883`) accept B161's one line and nothing else? Does `_nonscreen_live` leave every older mutant's check as it was? Is B166's registration of `window_optimizer_bayesian.py` still exact now that it names the landed commit (`:1998`)?

## Not asked

Row B180 (a ranker on the sealed counts). Rows B203 and B204. B35 (Step 2's pin default). B166's lock. B195 and B179, which touch neighbouring Chapter 13 and grading code. Wiring the switch into WATCHER's loop. Nothing here touches the sieve kernels, the coordinator or the rigs. Nothing here measures hit rate.
