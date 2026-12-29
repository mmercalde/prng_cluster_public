# READY s947a: the one fix round on B1 + B2 (Step 1's row numbers, the session sets the dataset holds)

Base: 4ed967a (full sha in `git rev-parse HEAD` of the worktree; `git rev-parse --short=7 HEAD` = `4ed967a`, checked first).
Proof and scratch folder: `/tmp/s947a_work.Qxgi4S` (the archive trees NOPKG, PKG, NEW, P2, N2, the mutant trees, the
git helper's private index and objects). Removed at the end of this job (see the last section). No other folder was used,
apart from pytest's own `/tmp/pytest-of-michael`.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s947a_inputs` gave rc=0 and printed nothing, so every file matched.
**Within the limit: 26 program lines added beyond the package (limit 40).** Nothing was stopped. No process was killed for memory.

## Prior record
Searches run (worktree, base 4ed967a):
- `grep -rl -- "<p>" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
  for p in `s935a`, `s940a`, `row_trial_number`, `per-process ordinal`, `two windows`, `records_of`, `offer_sessions_held`, `same row number`.
  Hits read:
  - `docs/LEADS.md:938` ("two windows share 900 draws"): another subject.
  - `docs/exchange/to_beta/X-B123-SETTINGS_R1_…:79,87` and `X-B123-SETTINGS_R2_…:134` (L-B): B123's own join of a row group to its
    Optuna trial (look-alike trials under one row number, window and seed range). That is B123's settings record, not Step 3's
    join. It is not changed here.
- `grep -n sequence_alignment docs/TODO_CONSOLIDATED.md`: row B241 (the alignment, Correction 2). No row names B1, B2 or GAP 1.
- Program code: `grep -rn trial_number` over the program files (not tests, docs, `apply_*`), and over `utils agents miner scripts/practice`; hits read (point 1e).
- The inputs: `ATTACK_s940a.md` (whole), `READY_s935a.md`, `PRIOR_s935a.md`, the diffs and probes.

Labels:
- GAP 1 (two windows under one row number), NIT 1, NIT 2: **ALREADY RECORDED** in `ATTACK_s940a.md`. The fixes here are **NEW**.
- GAP 2 (no test for the partition worker's line and the GP clip): **ALREADY RECORDED** (`ATTACK_s940a.md`). The tests are **NEW**.
- NIT 3, NIT 4, NIT 5: **ALREADY RECORDED** (`ATTACK_s940a.md`; NIT 4 and 5 also in `READY_s935a.md` refusal 3 and limit 7).
- The Step 2 coverage limit (1e): **ALREADY RECORDED** in the brief.
- The owner's ruling of 2026-12-28, 2:20 PM (Option A) is followed. **No item changes a ruling.**

Not searched: the host, ser8 archives, the private repository, project files outside the repository, any real dataset,
pointer, draw or ledger file (forbidden).

## What TFM can do with this that it cannot do now
- **Step 3 now accepts every road the attack found that puts two windows under one row number.** With alignment on, the s940a
  road (a crash, then another run publishes, then a checkpoint resume) passes Step 3. So do two Step 1 runs at once into one
  root, a checkpoint numbered before s935a, and a generation numbered 1, 1, 1, 2 as before s935a. On these roads:
  - Step 3's `attach` and `records_of`, and the readers of Steps 5 and 6 (`places_for`, `votes_at`), give the same places and
    votes as with numbers 1 to 4.
  - Today (with or without s935a) `records_of` stops each of these runs with "is of another window than the other survivors of
    trial N".
- **Step 3 no longer picks one of two published trials silently.** Two runs can publish the same row number and window with
  other settings. `attach` then takes the trial whose run's provenance holds the survivor: skip range, skip mode and the run's
  seed range. If the provenance cannot tell the two apart, `attach` refuses that group by name. Today it takes the first entry
  (`mine[0]`) for the reverse threshold.
- **A dataset row whose `session` is not a text no longer stops Step 1 with `TypeError`** (NIT 1). That row is left out of the
  offer, as a row without a session is.

**What turns it on: nothing.** There is no switch. The Step 3 change acts only where `sequence_alignment` is on, which today
means synthetic practice workspaces only (`utils/sequence_alignment.py` `setting_of`). The NIT 1 line acts on every dataset.
On a dataset whose sessions are all texts it gives the same offer as the package.

## The points

### 1. GAP 1: two windows under one row number (owner's Option A, 2026-12-28 2:20 PM)
**1b. What is written already (read, before any code).**

| Field | Where it is written | Tells two runs apart? | Can a row be joined to it? |
|---|---|---|---|
| `trial_number` (row number) | the 22 arrays (`utils/canonical_arrays.py:105`) | no: a per-process ordinal (`prediction_generator.py:1797`) | it is on the row |
| `window_size`, `offset`, `skip_min`, `skip_max`, `skip_mode`, `prng_type` | the 22 arrays; Step 3 groups by them (`GROUP_KEYS`, `utils/sequence_alignment.py:316`) | only if the settings differ | on the row |
| seeds, counts, scores | the 22 arrays | the seed lies in its run's seed range | on the row |
| `published_trials[*].run_id` | `describe_published_generation`, the sidecar of the generation the rows first came in (`window_optimizer_bayesian.py:1594`) | yes, one per publishing run | not directly: the row carries no run id |
| `published_trials[*].seed_start`, `seed_count` | the same sidecar (`:1599`) | yes, where the runs' seed ranges do not overlap | yes: the row's seed lies in it or not |
| `published_trials[*].window_size`, `offset`, `skip_min`, `skip_max` | from the generation's rows (`_b123_row_groups`, `:707-708`) | only if they differ | yes, by the row's fields |
| `published_trials[*].rows_by_skip_mode` | the generation's rows (`:1598`) | only if the modes differ | yes, by the row's `skip_mode` |
| `published_trials[*].sessions`, thresholds, Optuna `trial_number`, `study_name` | B123's settings file, from the trial's sealed run record (`_b123_settings_of`, `:1000-1010`) | yes, but these are the settings to be found, not provenance | only through the entry |
| run record, binding (`checkpoint_run_id`, `run_identity`) | the study and the checkpoint folder (`:557-609`, `:462-472`) | yes | no: the rows carry neither |
| generation parent chain | sidecars `parent_generation_id` (`:678-684`) | yes: the generation in which a row first came | B123 uses it to make one entry per (generation, number, window); Step 3 reads the entries |

**1a. The identity** (`utils/sequence_alignment.py:136-139`): `records_of` keys a window by `(trial_number, window_size, offset)`,
the identity that `GROUP_KEYS` (`:316`) and the published-trial join (`attach`, `:374`) already use. No new id.

**1c. No ambiguous settings** (`utils/sequence_alignment.py:332-346, 378-392, 401, 406`):
- `_used` lists the settings of a published trial that `attach` uses: its sessions, and its reverse threshold in variable mode.
- If all candidates under one number and window agree in these settings, nothing changes: the group goes through as before.
- If they differ, each survivor keeps only the candidates whose provenance holds it (`_of_run`): skip range, skip mode
  (`rows_by_skip_mode`) and the run's seed range. A field that an entry lacks narrows nothing, so it can only leave a doubt.
  The survivors are walked in parts, one part for each set of candidates. Each part uses its own trial's reverse threshold.
- If one survivor still fits candidates with other settings, the group is **refused by name**: "trial N (window S at O): survivor
  X fits K published trials of the runs [...] with other sessions or reverse threshold, and their skip range, skip mode and seed
  range do not tell them apart". If it fits none, the old refusal follows: "searched the sessions not known".

**1d. Not weaker. Still refused:**
- A row whose own window differs from its place's (`_fault`, `:116-118`, unchanged), also when a whole trial is shifted.
  Test: `test_a_whole_trial_shifted_or_one_place_shifted_is_refused`.
- One place among many shifted: refused by `_fault` and by the per-trial check (same test, with and without window fields).
- Rows without window fields under one number with two windows: refused as before, because the key is then `(N, None, None)`.
  Test: `test_rows_without_window_fields_under_one_number_and_two_windows_are_refused`.
- **One trial whose survivors carry two windows**: once the number is no key, this is seen in `attach`. B123 makes one published
  entry for each (generation, number, window), and each entry names one window. A group whose (number, window) has no entry, or
  none whose provenance holds its survivors, is refused ("searched the sessions not known").
  Test: `test_a_survivor_of_no_published_trial_is_refused`.
  `records_of` alone (Steps 5 and 6) cannot tell such rows from two runs' trials when the rows carry their windows. This is a
  limit (limit 1 below).

**1e. Other places that take the number alone** (read; no other is changed):
- `scorer_trial_worker.py:488-491` (Step 2's coverage part) counts a shared number once. **Stays, as a limit:**
  `coverage = uniq_sel / uniq_total` loses one count in each of the two terms for every extra trial under one number.
  - Since s935a this happens only on the roads above: one shared number for each crash-publish-resume, each pair of runs at once,
    and each checkpoint numbered before s935a.
  - In a generation published before s935a, L launches of T trials each share numbers 1..T, so `uniq_total` is as low as T
    instead of L×T.
  - Step 2 is not changed.
- `utils/run_finalizer.py:709-737` (L2 tiebreak, "two candidates share trial_number"): within one run's candidates. Not a cross-run key.
- `utils/checkpoint_d6_2.py:814-861` (replay key `(seed, trial_number, skip_mode)`): within one checkpoint. Not a cross-run key.
- `miner/allocation.py:1067-1091`: `(run_id, trial_number)`. Not the number alone.
- `database_system.py:592`: `(run_id, trial_number)` with Optuna's number. `prediction_generator.py:1795-1797`: Optuna's number is the join key, and the row number is "never a key".
- `scripts/extract_miner_bundle.py:435`, `scripts/extract_pwc_bundle.py:531`: one trial's NPZ within one run (a check that it holds that trial's number only).
- B123 (`window_optimizer_bayesian.py` `_b123_settings_from_file` `:1380`, binding and judge `:954-998`): number AND window, plus run identity and checkpoint id. Not changed.
- `utils/sequence_alignment.py` `_refuse_shared_seeds` (`:321`): keys by seed and only reports the number. Unchanged.

**Tests** (`/home/michael/.local/state/api-agents/worktrees/20261228-142237-s947a/tests/test_s947a_row_identity.py`, new):
- `test_roads_that_share_a_row_number_pass_step3_with_the_right_places`, four roads. Each road runs in the real B123 harness: real
  `run_bayesian_optimization`, Optuna, the finalizer and the checkpoint, with the stand-in sieve. The test checks that:
  - the road really gives the stated numbers and shares one;
  - the published record names each (number, window) once;
  - the numbers put on the s909a world pass `attach`, `records_of`, `places_for` and `votes_at` with the places and votes of
    numbers 1 to 4.

  The roads and the numbers they give:
  - s940a's road, crash, publish, checkpoint resume: [1, 2, 2, 3];
  - two runs at once: [1, 2, 2, 3];
  - a checkpoint numbered before s935a: [1, 1, 2, 3];
  - numbered as before s935a: [1, 1, 1, 2].
- The same number and window, two runs:
  - `test_other_threshold_without_provenance_is_refused_by_name` and `test_other_sessions_without_provenance_is_refused_by_name`:
    refused by name.
  - `test_other_settings_are_told_apart_by_provenance`: by seed range, by skip range or by skip mode, resolved rightly. The other
    run's entry is put first, so taking `mine[0]` would be wrong.
  - `test_equal_settings_go_through`: also a constant trial whose entries differ only in the reverse threshold, which is not used.
  - `test_one_survivor_held_by_both_runs_is_refused`: overlapping seed ranges with other settings.
- Changed tests, the new rule (and red on the package alone, `logs/PKG_changed_tests_red_before.log`):
  - `tests/test_s935a_row_number_sessions.py::test_collided_numbers_are_still_refused_by_records_of`: all numbers 1 with windows
    gives four trials (accepted). Without window fields it is refused.
  - `tests/test_sequence_alignment_s909a.py::test_a_rows_own_fields_fit_its_place`, last lines: row 2 at window 5 is accepted.
    Without window fields it is refused ("other survivors of trial 2").
  - No other test changed meaning.
- **Red before:** on the package without this fix, 13 of the 20 new tests fail (`logs/PKG_s947a_red_before.log`).
  - The four roads fail: "is of another window than the other survivors of trial 1/2".
  - The 1c tests fail: the package took the first entry, then failed with "the walk made again has [7, 0]: wrong window or wrong
    draws", or refused all sessions.
  - The NIT 1 test fails with `TypeError: unhashable type: 'list'`.
  - The 7 that pass there are the controls and the GAP 2 tests (the code they test is the package's own).
- **Planted faults for point 1, all caught** (`planted_s947a.py`; `logs/mut_F1..F4.log`):
  - F1a, the number alone is the key again: 5 red (the four roads and the rows-without-fields test).
  - F1c, the first published trial is taken: 7 red.
  - F1d1, a row's window is not checked against its place: 1 red (the whole trial shifted).
  - F1d2, the key takes the place's window: 2 red.

### 2. GAP 2
- `test_partition_worker_samples_only_the_offered_sets` (offers midday, evening and all) takes from `_partition_worker` (AST)
  two kinds of statement:
  - the statements of the body that holds `def _worker_obj` and set `_local_bounds.` attributes, which is the s935a line
    `window_optimizer_integration_final.py:3727-3728`;
  - `def _worker_obj` itself.

  It runs them with a stand-in `_local_test`, then 30 trials of a seeded Optuna study, and checks which sets were drawn. This
  is the same way as item6c, which runs the statements before `def _local_test` alone. The line sits after `def _local_test`,
  so item6c's block does not hold it. The new test therefore takes the statements by name.
- `test_gp_search_stays_inside_the_offer` (midday, evening): 25 GP draws (sklearn 1.7.1 present) all inside the offer.
- **s940a's PF2 and PF3 (`plant_s940a.py`, unchanged) are now caught:** PF2 by 2 GP tests and PF3 by 2 partition tests
  (`logs/mut_PF2.log`, `logs/mut_PF3.log`).

### 3. NITs
- **NIT 1:** `proposed_s940a.diff` applied as it is (`window_optimizer.py:179`). Test:
  `test_a_session_that_is_not_a_text_is_left_out_of_the_offer`. A list-valued row and a null row on a midday dataset give (1, 1).
- **NIT 2:** `tests/test_step1_b123_published_trial_config.py:360`, `_numbering_before_s935a(root)`. The test again puts two runs
  under row 1, and still passes (b123 part logs).
- **NIT 3:** the dashboard's "Trial #N" shows the generation-wide row number (`window_optimizer_integration_final.py:2995` to
  `web_dashboard.py:741`). It is display only, and the console still prints Optuna's number.
- **NIT 4:** a one-session study opened before s935a (with no tag) is refused when it is continued on a one-session dataset.
  This is by design (READY s935a, refusal 3); the way on is a fresh study. Practice never continues a study by name.
- **NIT 5:** one stray row of the other session brings back the whole offer, as on main. A minimum count per session would be a
  new rule, which is the owner's call.

### 4. What this changes in each mode of running (program lines named)
The s947a lines are only in `utils/sequence_alignment.py` (Step 3 and its readers, practice only) and in one line of
`window_optimizer.py:179` (the offer).
- **Recovery after a crash:** unchanged in Step 1. The checkpoint code, the D6.2 floor line and the finalizer are not touched;
  D6.2's suite gives RESULT: PASS. What changes is that the recovered run's rows, which may share a number with another run's,
  now pass Step 3 (road 1 and road 3).
- **Persistent workers** (`miner/allocation.py:1067-1091`): unchanged. They key by `(run_id, trial_number)` within a run, and
  s947a touches no miner or Step 1 file apart from the offer line. Not run on a card.
- **Distributed execution:** unchanged. `attach` runs in the Step 3 process on the rows it is given, and no fleet code is
  touched. Not run on rigs.
- **Several searches side by side:** two runs into one root at once still read the same floor (READY s935a limit 2, not
  changed). Their shared numbers now pass Step 3 (road 2). Runs in separate roots are unaffected.
- **Selfplay:** unchanged. Selfplay's episode runs `coordinator.py` with fixed parameters and no `attach` (s940a, read).
  `sequence_alignment` is off for real draws.
- **Not known:** how often real practice runs meet these roads. Whether two runs in one practice root ever get overlapping seed
  ranges with other settings under one number and window (a refusal by name) was not measured.

## New stops and refusals, and who meets them
- **One new refusal, in Step 3's `attach`, practice workspaces only.** It acts when two published trials share a row number and
  window with other sessions or reverse thresholds, and a survivor's skip range, skip mode and seed range fit both. It is met by
  whoever starts Step 3 in an aligned practice workspace: WATCHER's practice loop, `play_once`, or a person.
- Before this, that case either took the first entry silently or failed later with the misleading "wrong window or wrong
  draws". When the sessions differed, it was refused with "searched the sessions".
- No new id, field, file, argument or switch. No refusal of a resume, in any form.

## Limits, plainly
1. `records_of` alone (Steps 5 and 6) can no longer see "one trial, two windows" when the rows carry their windows. Such rows look
   like two runs' trials. Step 3's `attach` still refuses them through the published record. A row without window fields is
   checked as before.
2. Provenance can tell two runs apart only where their skip range, skip mode or seed range differ. Overlapping seed ranges with
   other settings are refused, not resolved. The B123 settings record itself is not changed. Its look-alike limits (L-B, R2 reply
   `:134`) stay as they were.
3. Step 2's coverage counts a shared number once (1e, with its size).
4. The window check takes the row's fields. A row whose `trial_number` is missing still keys by its place's window, as before.

## Count of program lines beyond the package (comments, blank lines and docstrings not counted)
- `utils/sequence_alignment.py`: 25 added, 7 removed (replaced lines).
- `window_optimizer.py`: 1 changed (NIT 1).
- **Total 26 added (limit 40).**
- Tests:
  - new file `tests/test_s947a_row_identity.py`, 305 lines;
  - `tests/test_s935a_row_number_sessions.py`, one test rewritten (+5 lines);
  - `tests/test_sequence_alignment_s909a.py`, +4 lines;
  - `tests/test_step1_b123_published_trial_config.py`, +1 line.

## Tests run (fixed tree = fresh `git archive` of 4ed967a + `package_s947a.diff`; one file at a time, foreground)
Each ran under `systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0` with `timeout 530`. Every command had the
`env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=` prefix and `PYTHONPATH=.:tests`, and
`~/venvs/torch/bin` first on PATH (`run1.sh`). The git helper is `gitenv_s947a.sh`, adapted from `gitenv15.sh`: a `.git` file
in the tree, a private index and object folder in the scratch folder, and the shared objects read only. The worktree's own index
was checked unchanged afterwards.
- `test_s947a_row_identity`: 20 passed.
- `test_sequence_alignment_s909a`: 124 passed.
- `test_sequence_alignment_lines_s913a`: 18 passed.
- `test_s935a_row_number_sessions`: 17 passed.
- `test_step1_b123_published_trial_config`, in 6 parts: 96 + 90 + 81 + 85 + 89 + 89 = **530 passed**.
- `test_s172_d6_2_checkpoint_reconciliation` (script form): RESULT: PASS. Its "KILLED M25" lines are its own mutants, not memory.
- `test_step0_switches_item6c` (script form): 16/16, COMPLETION SENTINEL: PASS.
- `test_step1_screen` (script form) and `test_window_anchor_brief2` (script form): COMPLETION SENTINEL: PASS.
- `test_play_once`: 59 passed.
- `test_practice_loop_item54`, in 4 parts: 21 + 19 + 19 + 15 = **74 passed**. The longest part took 6 min 35 s.
- **No red**, so no comparison with the tree without the package was needed.

**Path check before running:** each file was grepped for `/home/michael/distributed_prng_analysis` and for dataset, pointer,
ledger and seal paths. All hits stayed inside made-up temporary folders, so every file ran:
- `test_sequence_alignment_s909a` and `test_sequence_alignment_lines_s913a`: `daily3_current.json` under the world's tmp `ws`;
- `test_step0_switches_item6c`: `DATA` under its `mkdtemp`;
- `test_step1_screen` and `test_window_anchor_brief2`: `data/` of the `/tmp` tree;
- `test_practice_loop_item54`: `tmp_path / "real"`;
- `test_play_once`: names relative to its tmp workspace;
- `test_s172_d6_2`: made-up names.

## Not run
- **Forbidden files:** none run.
- Test files that import the changed `utils/sequence_alignment.py` but are not on this job's list:
  `tests/test_practice_loop_aligned_s911a.py`, `tests/test_console_o2_practice.py`, `tests/test_practice_streams.py`.
  `tests/test_ll8_attribution_cycle.py` also imports it, and is forbidden.
  These are the first to run in the landing's targeted proof.
- `docs/PROOF_CORE_LIST.md`, the to-do landing check and Gate 22. Gate 22 is expected red from the new untracked test file;
  its allowlist was not touched.
- No attack agent was run on this fix round. Hit rate was not measured and is not claimed.

## Files in `docs/drafts/m1_step1_b1_b2_fix_s947a/`
- `package_s947a.diff`: the whole package on 4ed967a (s935a + s940a's NIT 1 line + this round). Checked with `git apply --check` in a
  fresh `git archive` tree.
- `delta_since_s935a.diff`: what this round adds to the package (diff of two fresh trees).
- `READY_s947a.md`: this file.
- `planted_s947a.py`: the planted faults for point 1.
- `run1.sh`: the run helper. `gitenv_s947a.sh`: the git helper.
- `logs/`: every log named above.
- `SHA256SUMS`: every file in this folder.

## Points of the list
- 1a identity: **done.**
- 1b table: **done.**
- 1c no silent choice: **done.**
- 1d not weaker: **done**, with limit 1.
- 1e other places: **done.** Step 2 is not changed.
- 2 GAP 2 tests, PF2 and PF3 caught: **done.**
- 3 NIT 1 and NIT 2 with tests, NIT 3 to 5 sentences: **done.**
- 4 modes of running: **done.**
- Tests, planted faults (4 for point 1) and the listed files: **done.**
- `package_s947a.diff`, `delta_since_s935a.diff`, READY and SHA256SUMS: **done.**
- Scratch removal: **done at the end**. `/tmp/s947a_work.Qxgi4S` and `/tmp/s947a_workdir_name` were removed by their full names.
