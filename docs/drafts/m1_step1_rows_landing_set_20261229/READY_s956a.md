# READY s956a: second and last fix round on Step 1's rows (B1 + B2), after Beta X-M1-STEP1-ROWS R1

Base: 7c2942360e0505506646c60f057dd9d1f93979f3 (first command printed `7c29423`). The code is the code of `9691f25`. Between the two there are documents only.
Proof and scratch folders: none left. The test trees `/tmp/s956a_trees/{main,pkg,fix}`, the runner folder `/tmp/s956a_bin` and the logs folder `/tmp/s956a_logs` are removed at the end of this job. The logs were copied here first. pytest's own numbered folders under `/tmp/pytest-of-michael/` were left alone; pytest prunes them itself.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s956a_inputs` returned 0. Every input matched.
Line count: **24 program lines more than the R1 package** (limit 25; see "Lines by file").

## Prior record

**Searches run.** On main `7c29423`, 2026-12-28, in this worktree. Scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.

| Command (`grep -rlE <pattern> $S`) | Files found |
|---|---|
| `step1_session_index_range\|_session_options_study_check\|session_options_conflict` | none |
| `X-M1-STEP1-ROWS` | none (Beta's R1 review is not in the tree yet; it was read from `~/s956a_inputs/in/`) |
| `refused before any trial` | `docs/exchange/to_beta/X-RANDOM-SCREEN_R2_ALPHA_REVIEW_REQUEST_random_sampler_fixes.md:55`: the form "named: refused before any trial; automatic: skipped" for the sampler identity |
| `step1_complete\|_CHECKPOINT_COMPLETE` | `docs/exchange/to_beta/X-B123-SETTINGS_R5_ALPHA_REVIEW_REQUEST_d4_checkpoint_folder_lock.md:156` (L4, the marker's `mkdir`; not this subject) |
| `step1_study_identity_mixed` | `docs/exchange/to_beta/X-STEP1-RESUME_R2_ALPHA_REPLY.md:78-87` (the mixed-study decision, read below) |
| `defer_resume_writes\|persist_checkpoint_resume` | none |
| `or reverse threshold` | none |
| `KeyError\('forward'\)\|forward_count.*merge` | `docs/CHAPTER_14_AUDIT.md:204` (a field table; not this subject) |
| `B241\|partition.*row number\|n_parallel.*floor` in `docs/TODO_CONSOLIDATED.md` | row B241 (`:640`), correction 2 of the alignment. No row for the partition numbering yet (R1 limit 3 says it goes on the list). |

**Read whole or at their lines:** Beta's R1 review, `REQUEST_R1.md`, `package_step1_rows.diff`, `READY_s947a.md`, `ATTACK_s948a.md` (all in `~/s956a_inputs/in/`), and the five documents of point 6 at the lines Beta names.

**Labels**

| Item | Label |
|---|---|
| 1. The session refusal is asked where the study is selected (Q1, Q4) | NEW (Beta R1 findings 2, 3). The form is ALREADY RECORDED (`window_optimizer_bayesian.py:2305-2316` sampler identity; `:2324-2339` screen study; X-RANDOM-SCREEN R2 `:55`). |
| 2. An existing partition store is asked too (finding 4) | NEW, THEORETICAL. The rule is ALREADY RECORDED (s935a B2). |
| 3. The words "or reverse threshold" | NEW (Beta Q5) |
| 4. Two costs (finding 8) | NEW |
| 5. A singleton entry with contradicting provenance (Q2, finding 5) | NEW. Stated as a limit; not built. |
| 6. Documents the request did not name (finding 1) | ALREADY RECORDED. Read below; none is changed. |
| Partition merge `KeyError('forward')` (finding 9) | NEW in Beta's review. Not touched, as the order says. |
| CHANGES A RULING | none |

**Not searched:** the hosts, the ser8 archives, the private repository, project files outside the repository, live studies and run folders.

## What TFM can do with this that it cannot do now, and what turns it on

- **Before.** A resume refused for its session sets did damage before it refused. It reopened a finished checkpoint: the marker was removed and the provenance written, so the label then selected the finished run. It marked a named study mixed, so automatic selection would never take that study again. It also appended one FAIL trial. **Now** the refusal comes when the study is selected. The trial list, the study's attributes, the checkpoint folder and the label's answer stay byte for byte as they were. The check at the first trial still stands, and still tags a fresh study.
- **Before.** Automatic selection took a study opened under other session sets and was then refused inside that study's first trial. **Now** it skips that study with one line and goes on to the next candidate, or to a fresh study.
- **Before.** A partition run (`n_parallel` above 1) on an existing store mixed session offers in one study. **Now** it is refused before any worker starts.
- **What turns it on:** nothing. There is no switch. All of this acts in every Step 1 run.

## The points, one by one

### 1. Q1 and Q4: the refusal came too late. **Done.**
- **Red on the R1 package, shown first** (`logs/new_on_pkg.log`, 5 failed, 4 passed):
  - Beta's probe 1, `test_refused_exact_resume_leaves_a_finished_checkpoint_finished`, fails at `step1_complete` exists: False.
  - Beta's probe 2, `test_refused_named_resume_leaves_the_study_fit_for_automatic_selection`, fails at `step1_study_identity_mixed` not in user_attrs: it is there.
  - With the earlier order of assertions, the first red was the extra `(1, 'FAIL')` trial.
- **The rule exists once.** `_session_options_conflict(study, offered, trial_number=None)` is at `window_optimizer_integration_final.py:2266-2277`. It answers and writes nothing. `_session_options_study_check` (`:2279-2288`) is now that answer, plus the raise, plus the tag of a fresh study. `trial_number=None` counts every trial of the study as earlier, which is what the first-trial check sees in a study that is being resumed.
- **Asked at selection** in `window_optimizer_bayesian.py`, in the candidate loop:
  - The import is at `:2265-2266`.
  - The answer is taken at `:2319-2323`, before `_persist_resume()` (`:2450`), before the mixed mark (`:2507`) and before the first `ask`.
  - **Named:** `Step1SearchPreflightError("resume of study … refused before any trial: … Nothing was appended")`. The existing `except` passes it through (`:2396`), as it does for the sampler refusal.
  - **Automatic:** the study is skipped with one line, `📊 Study …: other session sets (…) — skipping` (`:2377-2379`). I placed this skip **after** the unchanged identity check, on purpose. A study of another dataset still refuses the whole automatic pick, exactly as RISK-3 does today. Only a study whose identity matches but whose offer differs is skipped. Today that is only an untagged older study on a one-session dataset.
- **An untagged older study:** the same answer the check gives today. On a dataset that holds every session it continues. On a dataset that offers fewer sets, with earlier trials, it is refused (named) or skipped (automatic). Before this round, the automatic case was taken and then refused at its first trial.
- **The legacy road** (`defer_resume_writes` false, `window_optimizer_integration_final.py:1267-1268`):
  - **Who takes it:**
    - `optimize_window` (`:4204-4216`), with a `--resume-checkpoint` whose run ID carries no Step 1 run identity (a checkpoint made before B160, `59256bd`).
    - Every fresh run, which returns at `:1213` before the write.
    - The direct test callers (`test_miner_skip_switch.py:545`, `test_s172_d6_2_checkpoint_reconciliation.py:1618,1647`, `test_b160_step1_run_identity.py:127`).
  - **Not moved, and why:**
    - On that road the write is the D6.2 §5 repaired pair and the §4.5 provenance, installed before optimization as D6.2 certifies it. The order forbids changing the D6.2 recovery.
    - The road removes no marker: `unlink` runs only for a Step 1 run ID (`:1277`). So Beta's Q1 harm, a finished run reopened by its label, does not arise there.
    - The callback that exists, `_persist_checkpoint_resume`, would carry it. But it is invoked only on the single-process path (B `:2450`), so a partition-complete run would lose the provenance. That is a D6.2 change.
  - **What does hold on the legacy road:** the new selection check stands before the mixed mark and before the first trial there too. Only the provenance and the repaired pair of a legacy checkpoint are written before a refusal, as on main.
- **Tests**, in `tests/test_s956a_session_refusal_order.py`. Beta's two probes, each with a matching resume beside it:
  - `test_refused_exact_resume_leaves_a_finished_checkpoint_finished` (`:54`). Before the run, the study is opened as main opened it (every set offered, no tag), on a one-session dataset, as a finished labelled run with a modern checkpoint. After the refused resume: the marker is there, there is no provenance, the label selects nothing, the folder's files are the same by sha256, the trials and attributes are the same, and no sieve ran.
  - `test_matching_exact_resume_of_a_finished_checkpoint_goes_on` (`:70`)
  - `test_refused_named_resume_leaves_the_study_fit_for_automatic_selection` (`:79`): no mixed mark, `_autopick_identity_conflict(study, its identity)` is None, and the trials and attributes are the same.
  - `test_matching_named_resume_goes_on` (`:95`)
  - `test_automatic_selection_skips_a_study_of_other_sets_with_one_line` (`:103`)
  - `test_the_answer_only_form_writes_nothing` (`:122`)
- **Planted faults, each caught** (`logs/plant_F1.log`, `logs/plant_F2.log`):
  - F1, the named refusal at selection taken out, reddens probe 1 and probe 2.
  - F2, the answer-only form counting no earlier trial at selection, reddens probe 1 and the automatic skip.

### 2. Q4, theoretical: existing partition studies. **Done.**
- **The change.** `window_optimizer_integration_final.py:3910-3913` adds an `else` to `if not os.path.exists(…db)`. It loads the existing store and asks `_session_options_study_check(…, _s1_chunk.session_tag, None)`.
  - This is outside the count's exception handler (`:3927-3944`) and before any worker. The workers load the store the same way (`:3740`).
  - The fresh branch's call (`:3887`) is unchanged and still tags a fresh store before its warm-start trial is queued.
- **No new rule.** Finding 9 (`KeyError('forward')`) is not touched.
- **Test.** `test_existing_partition_store_is_asked` (`:149`, three cases). It runs the real `if/else` statement taken from `optimize_window`, against a store in `tmp_path`.
  - Red on the R1 package: `[tag0-offered0-True]` did not raise.
  - Planted fault F3 (the call made a no-op) is caught (`logs/plant_F3.log`).
- **Stop.** A partition run whose existing store, named or automatically picked, has other session sets now stops before any worker with `Step1SearchPreflightError`. Partition automatic selection (`utils/step1_sampler.default_resume_pick`) refuses; it does not skip. Making it skip would mean new code in the picker, so it was not done.

### 3. Q5: the words. **Done.**
- **The change.** `utils/sequence_alignment.py:388` now reads "… with other sessions, and their skip range, skip mode and seed range do not tell them apart".
- **The test that names the text.** `tests/test_s947a_row_identity.py::test_other_sessions_without_provenance_is_refused_by_name` now matches `fits 2 published trials of the runs .* with other sessions, and their`. It is red on the R1 package (`logs/p3_on_pkg.log`) and green here (`logs/p3_on_fix.log`).

### 4. Q6: two costs. **Done, both of about two lines.**
- **The threshold loop** (`utils/sequence_alignment.py:411-413`) stops as soon as every count matches. The result is the same, because `np.where(back == saved, back, …)` already keeps the matches.
- **The floor read.**
  - `_b123_load_generation` takes `keys=None` (`window_optimizer_bayesian.py:636`, `:652-653`). The default list is unchanged.
  - `step1_generation_row_floor` reads only `("trial_number",)` (`:729-730`).
  - Both files are still checked by sha256 over all their bytes before use. So a damaged NPZ still stops Step 1 before its first trial (`test_unreadable_generation_stops_before_the_first_trial`, green).
- **Limits of this point:**
  - The NPZ is still read whole, because the hash needs every byte. Only the other arrays are no longer decompressed.
  - A generation that lacks a window or count column but has its row numbers no longer stops at the floor read. It is still refused by the finalizer at the end, as on main.
  - No timing or memory was measured.

### 5. Q2: a singleton with contradicting provenance. **Not built, a stated limit.**
`utils/sequence_alignment.py:375-392` checks provenance only when two or more published trials share the number and window.

Beta's example: a constant-only entry for seeds `[0,10)`, and variable survivor 555000111 still passed. Beta calls this inherited, and no fault of an intact publication. It can come only from a published entry that contradicts its own rows.

### 6. Finding 1: the documents. **Done (read; nothing in them is changed).**
- **`docs/CLAUDE_CODE_INSTRUCTIONS_S172_D6_2_BOUNDED_REPAIR.md:74-91`.** The record-ordinal floor only starts the record counter. A checkpoint resume plus a study resume must prove that an existing study was loaded, or reject before the first objective.
  - **Agrees.** The floor and the counter are untouched, and no Optuna number is compared. The new named refusal is raised before `create_study` and before the D6.2 wall (B `:2437`).
  - An automatic skip under a checkpoint resume leaves no loaded study, so the D6.2 wall itself refuses, still before the resume record (B `:2437` comes before `:2450`).
- **`…:128-142`.** D6.2 is certified for `n_parallel == 1`, and a checkpoint resume with `n_parallel > 1` is refused. **Agrees.** Point 2 touches only the partition study's session tag, never the checkpoint pair. The partition road cannot carry a checkpoint resume.
- **`docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:255-264`.** A resume inside a chunk follows D6.2 unchanged, with record ordinals kept apart from Optuna numbers and `n_parallel == 1`. **Agrees.** Nothing here changes.
- **`docs/BACKLOG.md:296-301` and `docs/TODO_CONSOLIDATED.md:1084`.** NP2 is separate work and `n_parallel=1` is binding. **Agrees.** This is why point 2 is THEORETICAL. It is the move of one call and makes no NP2 claim.
- **`docs/exchange/to_beta/X-STEP1-RESUME_R2_ALPHA_REPLY.md:78-87`.** A resume that appends trials under another identity marks the study mixed before any trial, and the `--study-name` route stays open.
  - **Agrees.** A session-set refusal appends nothing, so there is nothing to mark.
  - The named route stays open for every resume that the session rule allows. For example, the next seed range on the same dataset is still marked mixed, as before.
- **Step 2's coverage part does change.** This is the R1 package's numbering (B1), not this round. Beta's example: old `[1,1,1,2]` against new `[1,2,3,4]`, with only the first row selected, gives coverage 1/2 against 1/4, a weighted change of −0.05 before clipping (`scorer_trial_worker.py:488-505`, weight 0.20). Rows that still share a number count once.

## Every new stop or refusal, and who meets it
| Where | Who meets it |
|---|---|
| B `:2321-2323`, named resume refused at selection | An operator or WATCHER naming a study (`--study-name`, with or without `--resume-checkpoint`) whose session sets differ from what the dataset offers. Before this round the same run was refused inside its first trial. It also covers a named study whose trials are all FAIL or PRUNED: today such a study is skipped and a fresh study is opened; now it is refused by name if its sets differ. |
| B `:2377-2379`, automatic skip | An automatic `--resume-study` meeting a study whose identity matches but whose sets differ (in practice an untagged study made before s935a, on a one-session dataset). |
| I `:3910-3913`, partition existing store | A run with `n_parallel` above 1 on an existing store, named or automatically picked, opened under other sets. Not met in practice (`n_parallel=1` is binding). |

## Limits, plainly
1. The legacy-checkpoint road keeps writing its D6.2 repaired pair and provenance before selection, as on main (point 1, with the reason).
2. The partition picker refuses; it does not skip (point 2).
3. A singleton entry with contradicting provenance passes (point 5).
4. The floor read still reads the whole NPZ for its hash, and no cost was measured (point 4).
5. All of R1's limits 1-6 stand unchanged (`REQUEST_R1.md`, "Limits"). The one-session study opened before s935a is now skipped by automatic selection instead of being picked and refused.
6. No persistent worker, rig, card, real dataset or real search ran. Nothing here measures hit rate.

## Lines by file

All lines are counted, comments and docstrings included.

| File | R1 package | This package | More |
|---|---|---|---|
| `window_optimizer_bayesian.py` | +28 −11 | +44 −16 | +11 |
| `window_optimizer_integration_final.py` | +52 −4 | +64 −4 | +12 |
| `utils/sequence_alignment.py` | +42 −7 | +44 −7 | +2 |
| `window_optimizer.py` | +41 −3 | +41 −3 | 0 |
| **program total** | net 138 | net 162 | **+24** |
| `tests/test_s956a_session_refusal_order.py` (new) | — | +169 | |
| `tests/test_s947a_row_identity.py` | +331 | +331 (1 line changed) | |

New test file, full path: `/home/michael/.local/state/api-agents/worktrees/20261228-194832-s956a/tests/test_s956a_session_refusal_order.py`.

## Tests run

Each file ran alone, in the foreground, under `systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0`. Every command started with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=` and used `PYTHONPATH=.:tests`, with the torch venv first on `PATH`. The trees were `git archive HEAD` trees in `/tmp/s956a_trees/`. A private git index and object folder, on the pattern of `gitenv15.sh`, served the files that run `git show HEAD:`. Nothing was killed for memory.

Before running, I grepped every file for absolute paths into the repository and for real dataset, pointer, ledger and seal paths. Every hit in the files that ran stays inside `tmp_path` or the tree, or is a `/nonexistent/…` name.

| File | Form | Result on this package |
|---|---|---|
| `test_s956a_session_refusal_order` (new) | pytest | 9 passed (3 runs). R1 package: 5 failed, 4 passed |
| `test_s935a_row_number_sessions` | pytest | 17 passed |
| `test_s947a_row_identity` | pytest | 21 passed |
| `test_sequence_alignment_s909a` | pytest | 124 passed |
| `test_step1_b123_published_trial_config` | pytest, in 4 parts by test id (the whole file passed 9 minutes, `logs/fix_test_step1_b123_published_trial_config.log`, rc 124) | 143 + 124 + 133 + 130 = 530 passed |
| `test_miner_skip_switch` (names `persist_checkpoint_resume` and the others) | script (pytest collects nothing) | 32/32 gates PASS, 49/49 mutants KILLED |
| `test_step1_b123_d4_s409a_lock` (names them) | pytest | 59 passed |

- **No red** appeared in any file, so there was nothing to compare against a tree without the package.
- **The trim.** After a three-line trim of comments and docstrings only (B `:636`, `:2319`; I `:2267`), the new file, s935a and s947a were run again: 9, 17 and 21 passed (`logs/fix2_*.log`). The other files ran on the code as it was before that trim.

**Not run:**
- **Grep hits that rule a file out:**
  - `tests/test_step1_random_screen.py` (`:1362`, an absolute path into `/home/michael/distributed_prng_analysis`).
  - `tests/test_step1_search_record_stage1.py` (`:152`, it freezes `ROOT/daily3.json`, a real dataset name).
  - Both name the given terms.
- **Not needed:** none of the listed files needs ssh or a card.
- **Never run:** the forbidden list, and every other test file that names a changed path. Those belong to the landing proof.
- **Gate 22:** red from the untracked new test files is expected. Its allowlist was not touched.

## Logs (in `logs/`)
- `new_on_pkg.log`, `new_on_fix.log`: the new file on the R1 package and on this package.
- `plant_F1.log`, `plant_F2.log`, `plant_F3.log`: the planted faults.
- `p3_on_pkg.log`, `p3_on_fix.log`: point 3.
- `fix_*.log`, `fix_b123_0[0-3].log`, `fix2_*.log`: the runs on this package.
- `b123_part_0[0-3]`: the test ids of each part.

## Files here
`package_s956a.diff` (on `7c29423`; `git apply --check` passed in a fresh `git archive 7c29423` tree, and the result is byte-identical to this worktree), `delta_since_r1.diff` (applies on `7c29423` plus `package_step1_rows.diff`), `READY_s956a.md`, `logs/`, `SHA256SUMS`.

## The list, done or not
1. Done. 2. Done. 3. Done. 4. Done (both). 5. Not built: a stated limit, as ordered. 6. Done.
