**BREAK 0 · GAP 2 · NIT 5. The package can go on.** No road I could find gives a wrong result where main gave a right one.
GAP 1 is a road where two windows still share a row number (main gives the same, worse). It should be fixed, or written down as a
limit, before READY says "any mix of them". GAP 2 is a missing test.

# ATTACK s940a on s935a: B1 (row number in a cumulative generation) and B2 (session sets from the dataset)

Base: 99976d3c (`git rev-parse --short=7 HEAD` = `99976d3`, checked first). Package: `~/s940a_inputs/in/package_s935a.diff`.
It applies cleanly (`git apply --check`) to a `git archive` of 99976d3. The commits between 5af2b79 and 99976d3 are documents.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s940a_inputs` gave rc=0 and printed nothing, so every file matched.
Proof and scratch folder: `/tmp/s940a_work.S9fnMo` (BASE and NEW trees, mutant trees, logs). It is removed at the end of this job.
No other folder was used. pytest's own tmp folders under `/tmp/pytest-of-michael` hold the made-up roots.
I wrote none of this code. Nothing here measures hit rate, and nothing is judged by whether a seed is found.

## Prior record
Searches run (my worktree, base 99976d3, documents only):
- `grep -rln "<p>" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
  for p in `s935a`, `row number`, `session_index_range\|offer_sessions_held`, `two windows under one`, `unhashable`,
  `same_settings_in_two_runs`.
  Hits read: `docs/TODO_CONSOLIDATED.md:559` (B158, a lost run record: another subject); `:524` (B123, U-38: another subject).
  The `row number` hits in `docs/exchange/to_beta|to_gemini` are B123/ITEM review requests about the published-trial record
  and say nothing about a row number reused across launches. The `unhashable` hit (`from_beta/X-M1-ITEM20_R1_BETA_REVIEW.md:108`)
  is another item. `docs/exchange/from_beta/` was only read, never touched.
- The package's own record: `PRIOR_s935a.md` and `READY_s935a.md` (inputs). It states limits 1 to 8, quoted below where they touch a finding.
- Program code read at NEW (the base plus the package), with file:line in each finding.

Labels:
- GAP 1 (crash, then another launch, then the checkpoint resume): **NEW**. READY limit 2 names only two runs at the same time.
- GAP 2 (the n_parallel and GP lines of B2 untested): **NEW**.
- NIT 1 to 3: **NEW**.
- NIT 4 (an untagged study is refused on a one-session dataset): **ALREADY RECORDED** (READY, B2 refusal 3: "and the reverse too").
- NIT 5 (one stray row brings back every set): **ALREADY RECORDED** in substance (READY limit 7 and the offer's rule). Its consequence is NEW.
- READY limits 3 and 8: **ALREADY RECORDED**. Measured here (3) and run here (8); see "Tried and found right".
- None of these changes a ruling.

Not searched: the host, ser8 archives, the private repository, project files outside the repository, any real dataset, pointer,
draw, ledger or practice file (forbidden by the order).

## Findings

### GAP 1: a crashed run, then another launch into the same generation, then the crashed run's checkpoint resume: two windows share a row number
- **Where.** `window_optimizer_integration_final.py:4260-4263` (NEW). The floor is the maximum of the D6.2 checkpoint floor and the
  highest number in the current generation. `window_optimizer_bayesian.py:716-734` reads the generation's floor from published rows only.
- **Inputs.** One root, one study, `n_parallel` 1:
  1. Run 1 publishes, giving row 1.
  2. Run 2 (`--resume-study`) crashes after its trial. Its rows are only in checkpoint `ck`, numbered 2 (above the generation's 1).
  3. Run 3 (`--resume-study`, a fresh launch, no checkpoint) reads floor 1, because `ck` is not published. It numbers its trial 2 and publishes it.
  4. Run 4 (`--resume-checkpoint ck`): its floor is max(2, 2) = 2, so its new trial is 3. The recovered records keep their number 2.
     The finalizer merges them into the generation that already holds run 3's number 2.
- **What happens.** NEW: ordinals `[1, 2, 2, 3]`, and the generation holds `(2, 20, 5)` and `(2, 39, 99)`, two windows under row 2.
  Step 3's `records_of` refuses that ("another window"); the package's own control test shows the refusal. BASE on the same road:
  `[1, 1, 1, 2]`, three windows under 1. So the package does not cause it; it narrows it but does not close it.
- **Same cause, second road:** a checkpoint written before this package lands (numbered from 1), resumed after it lands into a root
  whose generation already has rows. The recovered records keep their old numbers, which the generation already uses. Read, not run.
- **Who meets it.** A person, or a WATCHER parameter set that names `resume_checkpoint` (declared key, `agents/watcher_agent.py:1022`).
  Nothing launches a checkpoint resume automatically (grep of `agents/`, `scripts/practice/`, `utils/`). Rare, but it stops Step 3 when the alignment is on.
- **How shown.** Run: `probes/test_attack_s940a.py::test_b1_checkpoint_resumed_after_another_run_published`, logs `logs/probeck_BASE.log`, `logs/probeck_NEW.log`.
- **Smallest correction (no diff: it touches the D6.2 resume and is more than a few lines).** Pick one:
  - (a) At a checkpoint resume, after the floor is read, refuse before the first trial if any recovered record's `trial_number`
    names a different window in the current generation. The generation's rows are already loaded by `step1_generation_row_floor`.
    The message should say the checkpoint can no longer be merged without a shared number.
  - (b) Or write it as READY limit 9: "a checkpoint whose run was overtaken by another publication in the same root, or that was
    written before this package, can publish a row number the generation already holds; Step 3 then refuses."
  - The owner decides. Option (a) is a new refusal, so it needs his yes under "necessity before development".

### GAP 2: the B2 lines in the n_parallel partition worker and in the GP search are covered by no test
- **Where.** `window_optimizer_integration_final.py:3727-3728`: the partition worker's `_local_bounds.session_index_range`.
  `window_optimizer_bayesian.py:2854`: the GP decode clip.
- **What happens.** Planted fault PF3 removes the partition worker's line: the package's 17 tests pass, and
  `test_step0_switches_item6c` passes 16/16. Planted fault PF2 puts the GP clip back to `(0, len-1)`: the 17 tests pass.
  A partition worker on a one-session dataset would then sample sets the dataset does not hold, and nothing would show it.
- **The code itself is right where I could check it.** GP by run (below). The partition worker by reading: the closure reaches it
  through `fork`, `:3961`. The partition warm start (`:3575-3582`) carries no `session_idx`.
- **How shown.** Run: `logs/PF2_s935a.log`, `logs/PF3_s935a.log`, `logs/PF3_item6c.log`; script `probes/plant_s940a.py`.
- **Smallest correction.** One assertion where `test_step0_switches_item6c` C-B2/C-B3 already execute the partition statements alone:
  with `_s1_chunk.session_tag = [1, 1]`, `_local_bounds.session_indices() == (1, 1)`. And one GP test like `probes/probe_gp.py`.
  The GP is reached only when Optuna is missing or `method='sklearn'` (`window_optimizer_bayesian.py:3023-3032`), so its test may be the smaller of the two.

### NIT 1: a dataset row whose `session` is not a string stops Step 1 with a TypeError
- **Where.** `window_optimizer.py:179-180` (NEW, `offer_sessions_held`).
- **Inputs.** Midday rows plus one row with `"session": ["midday"]`.
- **What happens.** `TypeError: unhashable type: 'list'` before the study, with no plain reason. Main never hashed the field.
  A `null` session is accepted and ignored.
- **How shown.** Run: `test_b2_offer_forms[list_session]`, `logs/probe_NEW.log`.
- **Correction (tried):** `proposed_s940a.diff`, one line: count a row's session only when it is a string. It applies on top of the
  package. With it: list row -> (1, 1), null row -> (1, 1), two sessions -> None, midday -> (1, 1), evening -> (2, 2), and the
  package's 17 tests pass (`logs/fix_s935a.log`).

### NIT 2: `test_same_settings_in_two_runs_stay_two_trials` no longer puts two runs under one row number
- **Where.** `tests/test_step1_b123_published_trial_config.py:358-362` (NEW).
- **What happens.** Before the package, both runs numbered their rows 1. Now they are 1 and 2, so the test no longer covers the
  shared number its docstring was about. **This loosened no real guard:**
  - The package put the old numbering (`_numbering_before_s935a`) on the two tests that assert the shared number
    (`:383`, `:400`), and those still assert `[1, 1]`.
  - My planted fault PF1 (the B123 reader ignores the parent generation) is caught by all three tests
    (`test_same_settings…`, `test_rows_join…`, `test_checkpointed_rows…`), `logs/PF1_b123.log`.
  - The same test under the old numbering passes on NEW and fails under PF1 (`test_q7_…`, `logs/NEW_q7.log`, `logs/PF1_q7.log`).
- **Correction.** One line, `_numbering_before_s935a(root)` at the top of that test, if the shared-number case is wanted there too. Optional.

### NIT 3: the dashboard's "Trial #N" now shows the generation-wide row number
- **Where.** `window_optimizer_integration_final.py:2995` sends `trial_num=trial_number` to `progress_display.py:700`.
  `web_dashboard.py:741` shows it.
- **What happens.** A run that adds to a generation with highest row 56 shows "Trial #57" on its first trial.
  Console lines use Optuna's own number (`window_optimizer_bayesian.py:2164-2168`) and are unchanged. Display only. Read, not run.
- **Correction.** None needed. A note in READY is enough.

### NIT 4: a one-session study opened before the package cannot be continued after it
- **Inputs.** A one-session dataset, and a study with earlier trials and no tag (as every study before s935a has).
- **What happens.** It is refused at its first new trial: "was searched with session_idx all offered (1 earlier trial(s)) … continued only
  under the session sets it was opened with". This is as designed (READY B2 refusal 3). Practice never continues a study by name
  (no `resume`/`study_name` in `scripts/practice/*.py`), so only a person continuing such a study by hand meets it. The way on is a fresh study.
- **How shown.** Run: `test_b2_old_one_session_study_continued`, `logs/probe_NEW.log`.
- **Also seen there.** The refusal comes after Optuna has created the trial, so each refused attempt leaves one FAIL trial in the
  study, as the skip-delivery and anchor study checks already do.

### NIT 5: one stray row of the other session brings back the whole offer
- **Inputs.** Midday rows plus one evening row.
- **What happens.** The offer is all three sets, as on main. Trials on "evening" then have one row to sieve.
  The rule "the sets the dataset holds" is met to the letter.
- **How shown.** Run: `test_b2_offer_forms[stray_evening]`.
- **Correction.** None proposed; changing it would be a new rule (a minimum count per session), which is the owner's call.

## Answers to the eight questions

**1. Two-session dataset, no generation, one trial after another: the same as main.**
- Optuna (run): BASE and NEW give the same row numbers `[1, 2]` and the same `session_idx` distribution `IntDistribution(0, 2)` on every
  trial. They give the same study attribute keys, except the per-run random `step1_history:<id>`. Same parameter keys, same config
  keys, same rows. No offer tag is written. Exit code 0 on both. `logs/q1_BASE.json`, `logs/q1_NEW.json`.
- Random (`SearchBounds.random_config`, seed 7, 50 draws): identical (`logs/q1_random_*.json`). Optuna's random sampler is the same
  objective with `RandomSampler` (`utils/step1_sampler.py`), and draws through the same `suggest_int`.
- GP (run, `PYTHONHASHSEED=0`): with every set offered, BASE and NEW give the same 25 draws in the same order (`logs/gp_*.log`).
- `n_parallel > 1` (read): the range is `None`, so `session_indices()` is `(0, 2)`, the same `suggest_int`. `offered_session(i)` is
  `session_options[i]` for 0 to 2. The setup-study check returns at once when the tag and the offer are both `None`.
- The call to `optimize_window` gains no argument when nothing narrows (`window_optimizer.py:1221-1222`).

**2. B1, the number.**
- Fresh run into an existing generation: `[1, 2]` (BASE `[1, 1]`).
- `--resume-study` chain: covered by the package's tests.
- Checkpoint resume: max of both floors (package test).
- Checkpoint plus another launch in between: **GAP 1**.
- A study name reused in another folder: the Optuna storage is one place (`_OPTUNA_STORAGE_BASE`), and the floor is per root, so the
  numbers stay unique per root's generation. Read.
- The persistent-worker allocation (`miner/allocation.py:1067-1091`) stores `(run_id, trial_number)` and assumes neither a start at 1
  nor contiguity. The miner run id carries a uuid (`miner/range_miner_coordinator.py:12897`). Read.
- The generation changes between the start of the run and its publication: two runs at once is READY limit 2; the crash road is GAP 1.
- Readers:
  - The console prints Optuna's number. The dashboard shows the row number: NIT 3.
  - The trial history database stores Optuna's number (`window_optimizer_integration_final.py:72`, `database_system.py:519-525`).
  - The search ledger credits Optuna numbers.
  - Best trial, warm start and Rule A read parameters, not the row number. Rule A touches only the window ceiling
    (`window_optimizer_bayesian.py:2174-2240`).
  - Step 2's pin `best_trial_number` is Step 2's own study. Step 3 keys by the row number and stays unique except on GAP 1.
  - The results files `results/window_opt_*_t{trial_number}.json` now carry the generation-wide number. Before, runs overwrote each
    other's `t1`. No reader of those names found apart from old scripts with fixed names.
- The folder: the floor reads `Path.cwd()` (`:4261`), and the finalizer publishes to `_Path_d3_5.cwd()` (`:4744`) in the same
  process. There is no `chdir` in the three Step 1 files (grep). So a practice root, a retrain clone or WATCHER's working folder is
  the same folder at both ends, by construction.

**3. B1, the new stop.**
- The floor reader (`_b123_load_generation`) asks less than the finalizer's own §9 prior checks (`utils/run_finalizer.py:1318-1380`):
  schema versions, `prng_base`, sorted seeds. Its 13 arrays are all among the canonical arrays (`utils/canonical_arrays.py:105-111`).
  So no generation main would publish into stops the start now. Main refuses the same generation at its end anyway. Read.
- A large generation (run): a made-up 2,000,000-row generation (164 MB) took 0.32 s to hash and load the same keys, with the whole
  test process at 614 MB peak (`logs/probe_NEW.log`, FLOOR_COST). Main already loads the full prior at the end (finalizer and
  B123 describe), so the start adds no higher peak.
- A pointer replaced at that moment: the pointer is resolved once, and the generation folder it named is read whole. Earlier
  generations are kept, so the read is consistent. Read.

**4. B2, the sets** (run, `test_b2_offer_forms`):
- No session in any row: every set (as before). Unknown plus midday: midday only. Dict form, plain numbers: every set (as before).
- One stray evening row: NIT 5. A list-valued session: NIT 1.
- Derived anchor domain and cheap screen on a one-session dataset (READY limit 8, **run here**, `logs/limit8.log`):
  - The domain resolves, with N_filtered both = 2000, midday = 2000, evening = 0.
  - Evening's anchor range is refused as empty, and it is never drawn because it is not offered.
  - The screen plan builds. The discovery-boundary trace skips the empty set and traced 90 window choices.
- Warm start: only an explicit seven-key pin reaches the study (`agents/watcher_agent.py:3596-3613` strips it otherwise), and a pin
  of an unheld set is refused before any study (package test). The partition warm start has no session. Rule A has no session.
- A one-session study opened before the package: NIT 4.

**5. Every sampler stays inside the offer.**
- Optuna (package test, 5 sampled trials all `session_idx` 1). GP (run: midday-only 25/25 midday, evening-only 25/25 evening).
  `random_config` (read). The partition worker (read; untested: GAP 2).
- The GP clip with a one-set range always reaches that set. With a wider range it reaches each set in it.
- Walk-forward and selfplay:
  - Selfplay's outer episode runs `coordinator.py` with fixed sieve parameters (`selfplay_orchestrator.py:979-1014`), with no sampler
    and no `session_idx`, so B2 has nothing to act on there.
  - Practice and WATCHER start Step 1 through `window_optimizer.py`.
  - `scripts/diagnostics/e2e_walk_forward.py` names no `window_optimizer`.

**6. The parse is now before the search.**
- A frozen dataset cannot be damaged that way: the freeze parses it (`freeze_for_run` refused JSON and UTF-8 damage in the probe).
- Without a freeze (a direct CLI run without WATCHER), a damaged file now stops before any study, with `JSONDecodeError` or
  `UnicodeDecodeError`: no study, no generation. On BASE in the same harness the search ran, a generation was published, and the run
  failed at the end with `AttributeError: 'NoneType' object has no attribute 'sha256'` (`logs/q6_*.log`).
- The exception kind a reader sees is the same family. The exit code is non-zero in both. I found no reader that parses the old message.
- An unreadable, unfrozen path still returns `(None, None, None)`. The offer is then every set and the split reads as before.

**7. The changed old test file.** Still tests what it did; no guard loosened. Details in NIT 2. 530/530 pass on NEW.

**8. Three planted faults of my own** (`probes/plant_s940a.py`):
- PF1, the B123 reader ignores the parent generation: caught (3 red).
- PF2, the GP decode over the full list: not caught (GAP 2).
- PF3, the partition worker without the offered range: not caught by the package or by item6c (GAP 2).

## Test files run on NEW, one at a time
Each ran in the foreground under `systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0`, behind
`env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`, with a 530 s timeout. No process was killed for memory or time.
- `test_s935a_row_number_sessions.py`: 17 passed.
- `test_step1_b123_published_trial_config.py` in 6 parts: 96 + 90 + 81 + 85 + 89 + 89 = **530 passed**.
- `test_s172_d6_2_checkpoint_reconciliation.py` (script form): RESULT: PASS.
- `test_step0_switches_item6c.py` (script form): 16/16 passed.
- `test_step1_screen.py` (script form): 16 PASS, COMPLETION SENTINEL: PASS.
- `test_window_anchor_brief2.py` (script form): 18 PASS, COMPLETION SENTINEL: PASS.
- `test_play_once.py`: 59 passed.
- `test_practice_loop_item54.py` in 2 parts: 40 + 34 = **74 passed**. Part 2 took 8 min 40 s, close to the 9-minute line.
- No red, so no BASE comparison was needed for these files. BASE was run only for my probes.

**Path check before running.** I grepped each file for absolute paths into `/home/michael/distributed_prng_analysis` and for real
dataset, pointer, ledger and seal paths:
- `test_step0_switches_item6c`: `daily3-…` names inside its own `mkdtemp`.
- `test_step1_screen` and `test_window_anchor_brief2`: `fixture_daily3.json` under the tree's `data/` in `/tmp`.
- `test_practice_loop_item54`: `daily3_current.json` stand-ins in `tmp_path`.
- `test_s172_d6_2…`: made-up `daily3-2026…` names.
- `test_watcher_loop_lane_a` (imported): two comments only.
- Every hit stayed inside a made-up temporary folder, so all ran.

**Git.** The files that call `git` ran with `probes/gitenv_s940a.sh` (adapted from `gitenv15.sh`):
- a `.git` file in the tree,
- a private index and object folder under `/tmp/s940a_work.S9fnMo`,
- the shared objects read only through alternates.
No commit, clone, `git config` or `git remote`. `test_practice_loop_item54` needed `PYTHONPATH=tests` to import its sibling module.

## Tried and found right
- READY limit 3 (a number whose rows all lost to L3 is used again) measured: `[1, 2, 2]`. Still unique in the generation, as stated
  (`test_b1_lost_trial_number_is_reused`).
- A fresh study in a root with a generation numbers above it (`test_b1_fresh_study_same_root`).
- The unreadable-generation test really damages the file the loader reads (`CANONICAL_NPZ_NAME == BINARY_NPZ_NAME`, `utils/run_finalizer.py:130,136`).
- `offered_session` gets an `int` from Optuna in every path, because `suggest_int` returns `int`.

## Not tried
- The `--config-file` route (READY limit 5).
- Two Step 1 runs publishing into one root at once (READY limit 2).
- The miner route with a real coordinator.
- Persistent workers on a card.
- The proof core list, the to-do landing check and Gate 22.
- A real-size generation: the size of real generations was not read, because real files are forbidden.
- No forbidden test file was run. No file was held back for a path hit.

## Files
- `ATTACK_s940a.md`: this report.
- `proposed_s940a.diff`: NIT 1, one line. Apply on top of the package; tried as shown.
- `probes/`: my probe tests and scripts, the planted-fault script, the run helper and the git helper. Run from a tree root.
- `logs/`: every log named above, and the Q1 and GP dumps.
- `SHA256SUMS`: every file in this folder.
