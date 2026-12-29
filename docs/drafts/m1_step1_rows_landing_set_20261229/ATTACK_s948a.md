**BREAK 0, GAP 3, NIT 4. The package can go on.** There are two corrections. GAP 1 is a refusal of honest practice runs that this round adds; the fix is about 5 program lines and is tried in `proposed_s948a.diff`. GAP 2 is one missing test (also in the diff). GAP 3 predates this round and is only recorded here.

# ATTACK s948a: the short read of s947a (fix round on B1 + B2, Step 1's row numbers and session sets)

Base: `b28bf93` (`git rev-parse --short=7 HEAD` = `b28bf93`, checked first).
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s948a_inputs` gave rc=0 and printed nothing, so every file matched.
Scratch folder: `/tmp/s948a_work.CU7T2b`, removed at the end of this job. It held these trees:
- NOPKG: `git archive` of b28bf93.
- PKG: NOPKG + `package_s947a.diff`.
- PREV: PKG minus `delta_since_s935a.diff`, i.e. the package before this round.
- MUT1, MUT2, FIX, FIXMUT2.
- The private git index and object folders.

Nothing was stopped and no process was killed for memory. Every test ran in the foreground under `systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0`, one at a time.

## Prior record
Searches run in this worktree at b28bf93:
- `grep -rlE -- "<p>" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
  for p in `s947a`, `s940a`, `_of_run`, `reverse_threshold`, `fits .* published trials`, `row_trial_number`, and `n_parallel.*row number|partition.*ordinal`.
  - No hits for s947a, s940a, `_of_run`, "fits … published trials", `row_trial_number` or the partition pattern.
  - `reverse_threshold` hit only older proposals and `TB_RULING_RUN4_ROUTING_AND_PINNED_GEOMETRY.md`, on other subjects.
- `grep -rlE "row_trial_number|per-process ordinal|sequence_alignment" docs/exchange/ docs/TODO_CONSOLIDATED.md docs/LEADS.md` found `docs/TODO_CONSOLIDATED.md`. I read rows B241 (correction 2, the alignment: off, practice only) and B240.
- `grep -n n_parallel docs/TODO_CONSOLIDATED.md docs/LEADS.md`: rows `—/5`, `—/not placed` (random screen), B32 and B160. None of them is about row numbers in partition workers.
- The inputs: `READY_s947a.md`, `ATTACK_s940a.md` (headings and the n_parallel lines), `delta_since_s935a.diff` and `package_s947a.diff` (applied).

Labels:
- GAP 1, the refusal for a reverse threshold alone: **NEW**. It is the other side of READY s947a limit 2, which says "overlapping seed ranges with other settings are refused, not resolved". The NEW facts are two:
  - that refusal meets honest practice runs, because practice always starts at seed 0;
  - the threshold never changes the place that is written.
- GAP 2 (no test for a group walked in two parts): **NEW**.
- GAP 3 (partition workers number their rows from 1): **NEW** as a record. The cause predates this round (s935a's B1 floor is applied only on the single-process path).
- NIT 1: **NEW**. It applies only to hand-edited records.
- NIT 2, NIT 3: **NEW**.
- NIT 4: a correction to READY s947a limit 1 (**ALREADY RECORDED** there as a limit; the record overstates it).
- No item changes a ruling. The proposed correction keeps the owner's words of 2026-12-28 2:20 PM:
  - only what is already written decides (the published entries and the saved counts);
  - nothing new is stored;
  - no resume is refused.

Not searched: the host, ser8 archives, the private repository, project files outside the repository, and every real dataset, pointer, draw or ledger file (forbidden).

## Findings

### GAP 1: the new refusal "fits N published trials" stops honest practice runs whose two trials differ only in reverse threshold, and the threshold never changes the place written
- **Where.**
  - `utils/sequence_alignment.py:332-335`: `_used` counts `reverse_threshold` as a setting that must agree.
  - `:383-388`: the refusal.
  - `:406`: the only use of the threshold.
- **Facts (read).**
  - In `_variable` (`:298-313`), the threshold acts only on `back`, the reverse count. The forward walk (hits, last hit, output, gap) does not depend on it.
  - The written place (`:412-416`) holds `reverse_hits = reverse`, and `reverse` must equal the sieve's saved count, or attach refuses (`:409-411`).
  - So **whichever entry's threshold is used, a place that attach writes is the same place.** A wrong threshold can only cause a refusal ("wrong window or wrong draws"), never a wrong place. The place does not name the trial or its threshold.
- **Facts (read, then run).** Practice always searches from seed 0: `scripts/practice/play_once.py:384` passes `--seed-start 0`. So two practice runs into one root have overlapping seed ranges, and provenance by seed range tells them apart in no practice run.
- **The road, run in the real B123 harness.** Probe `probes/test_probe_s948a_q1.py::test_practice_road_all_from_seed_zero`, log `logs/q1b.log`:
  - Run 1 publishes. Run 2 crashes; it holds window 12 at 34 with reverse threshold 0.55.
  - Run 3 resumes the same study, publishes the same window with threshold 0.60, and gets the same row number 2.
  - Run 2's checkpoint is resumed. Every run uses seed range 0..5000.
  - Ordinals are [1, 2, 2, 3]. `published_trials` holds two entries (2, 12, 34), both 0..5000, with run ids from two runs and thresholds 0.55 and 0.60.
- **What happens, run on the s909a world.** Probe `probes/test_probe_s948a_q3.py`; logs `logs/q3_PREV.log` and `logs/q3_PKG.log`. The world's trial 3 (variable, window 12 at 34, own threshold 0.0) gets a second entry from another run: same number and window, overlapping seed range, another threshold only.

  | other threshold | same reverse count as 0.0 | package before this round (PREV) | this round (PKG) |
  |---|---|---|---|
  | 0.05 | yes | accepted, the places equal those of the one-run world | **refused**: "fits 2 published trials … do not tell them apart" |
  | 0.4 / 0.5 / 0.75 | no | refused: "wrong window or wrong draws" (it took `mine[0]`, the other run's entry) | refused by name |

  - So this round refuses a case that the package before it accepted with the right places.
  - In both the threshold case and the other ones, the survivor's own trial is listed and its own threshold reproduces the sieve's counts, yet both versions refuse it.
- **How often:** not measured. It needs one of the collision roads that s947a was built for (a crash, then another publish, then a checkpoint resume; or two runs at once), plus the same window and offset with another threshold. A resumed Optuna study samples near its best trial, so the same window with another threshold is plausible. On this road, run 2 was a crash with its rows recovered: the run is refused at Step 3 and its draws do not reach a model.
- **Smallest correction (tried, `proposed_s948a.diff`, about 5 program lines).**
  1. `_used` keeps only `sessions`, which do decide whether a survivor may be placed.
  2. The provenance split runs whenever more than one entry shares the number and window. This keeps s947a's refusal of a survivor that fits none of them.
  3. In variable mode, the reverse count is taken under each threshold among the survivor's candidates, and it must equal the sieve's saved count under one of them. Otherwise the existing check refuses it.

  Nothing new is stored. No check is dropped: the counts check still refuses a survivor that matches no candidate's threshold, and the new test asserts that.

  Results with the correction, in the FIX tree:
  - The four PREV/PKG cases above are all accepted, with the places of the one-run world.
  - `test_s947a_row_identity`: 21 passed. Two tests are changed. The threshold-only test now asserts that the survivor is placed under its own threshold and refused when neither threshold fits. The "held by both runs" test now differs by sessions, and it still refuses.
  - `test_s935a_row_number_sessions`: 17 passed.
  - `test_sequence_alignment_s909a`: 123 passed. The one red is the git-history test, with the same text as on PKG, and it passed with the private git index.

### GAP 2: no test holds a group walked in two parts; a fault that drops every part but the first passes every test
- **Where.** `utils/sequence_alignment.py:401`: `for own, part in (... for own, p in parts for at in ...)`.
- **Planted fault MUT2.** The line was changed to `parts[:1]`.
  - `test_s947a_row_identity` still gave 20 passed, and `test_s935a_row_number_sessions` 17 passed (`logs/MUT2_*.log`).
  - Probe `probes/test_probe_s948a_parts.py` adds a second survivor (seed 1007, saved counts made by the same walk) of another run to trial 3. That run's entry has seed range [1007, 1008) and threshold 0.3; the real entry has [555000111, 555000112).
  - On PKG: every survivor is placed (`logs/parts_PKG.log`). So the package's code is right.
  - On MUT2: `attach` returns normally and seed 1007 has **no place** (`logs/parts_MUT2.log`). That breaks attach's contract: every row gets a place, or attach refuses and leaves every row as it was.
  - Downstream, Step 3's `records_of` (`full_scoring_worker.py:405`) would then refuse with "some survivors carry their place … and some do not". So the loss would be loud there, not silent.
- **Why no test sees it.** In the s909a world each variable trial has one survivor (`tests/test_sequence_alignment_s909a.py:108,122-127`). A constant group cannot be accepted in two parts: its parts differ only in sessions, and one of them must be refused.
- **Correction.** Add the test `test_a_group_walked_in_two_parts_places_every_survivor` (in `proposed_s948a.diff`). On FIX + MUT2 it is red (`logs/FIXMUT2_test_s947a_row_identity.log`: 1 failed, which is this test). On FIX it is green.

### GAP 3 (predates this round; read only, not run): partition workers number their rows from 1, ignoring s935a's generation floor
- **Where.**
  - `window_optimizer_integration_final.py:3689`: `_tctr = {'n': 0}`, then `trial_number=_tctr['n']` at `:3722`, in `_partition_worker`.
  - The floor of s935a is applied only on the single-process path (`:4260-4263`).
- **What follows (read).** With `n_parallel` 2, both partitions number their rows 1, 2, …. They collide with each other within one run, and with the generation's older numbers.
  - Since s947a, rows that differ in window pass Step 3 (a gain).
  - Two partitions that sample one number with the same window and offset land in one B123 entry. That entry is one (generation, number, window), so its settings are probably "unavailable". This was not traced and not run.
- **Who meets it.** Nobody with alignment on: practice runs with `n_parallel=1` (`scripts/practice/play_once.py:76`), and a checkpoint resume with `n_parallel > 1` is refused (`window_optimizer_integration_final.py:3359`). On real draws it affects Step 2's coverage count (READY s947a §1e) and B123's join.
- **Correction.** None proposed here. It is recorded so that it is not forgotten. The owner decides whether it is in B1's scope.

### NIT 1: a null `seed_start`, `seed_count` or `rows_by_skip_mode` in an entry gives a `TypeError`, not a named refusal
- **Where.** `utils/sequence_alignment.py:343-345`.
- **Run.** `probes/test_probe_s948a_q2q5.py`, `logs/q2q5.log`. The other entry had each field set to null in turn:
  - `seed_start`: TypeError `'<=' not supported`.
  - `seed_count`: TypeError on `+`.
  - `rows_by_skip_mode`: TypeError `not iterable`.
  - `{}` and `skip_min` null: that entry is ruled out, which is right.
  - `sessions` null (the "unavailable" form): refused, "searched the sessions [None]".
- **Real records never hold these nulls.** The finalizer requires integer seed ranges (`utils/run_finalizer.py:530-531`), and `describe_published_generation` always writes the sidecar's range and the generation's modes (`window_optimizer_bayesian.py:1598-1599`), also for "unavailable" entries. So only a hand edit gives them.
- **Effect.** Step 3 stops with a traceback (`generate_step3_scoring_jobs.py:234`, no catch). Rows are left as they were, because attach raises before it writes.
- **Correction, if wanted:** `t.get(k) is None` counts as "narrows nothing", or a ValueError names the entry. Not in the diff.

### NIT 2: a survivor that lies outside every candidate's provenance is refused as "searched the sessions not known"
- **Where.** `utils/sequence_alignment.py:390-392`, as the test `test_a_survivor_of_no_published_trial_is_refused` wants it.
- **Problem.** The trial was searched and its sessions are known. What is wrong is that the survivor lies outside every entry's skip range, mode or seed range. This happens only with hand-made records (see question 2). Wording only.

### NIT 3: the end of a seed range is not tested
- **Planted fault MUT1:** `seed < start + count` became `seed <= start + count`. Both new files stay green (`logs/MUT1_*.log`).
- **Effect.** Only a seed exactly at the end of one run's range, with another run's range starting there, would count as fitting both runs. The result is a refusal, never a wrong choice.

### NIT 4: READY s947a limit 1 overstates what changed for Steps 5 and 6
- **Facts (read).** Step 3's scored rows, which Steps 5 and 6 read, carry `seed`, `score`, `features`, `metadata`, targets and `sequence_alignment`. They carry no top-level `trial_number`, `window_size` or `offset` (`full_scoring_worker.py:456-468`; `survivor_scorer.py:61-68` merges no number into `features`).
- **So:** in Step 5 (`meta_prediction_optimizer_anti_overfit.py:5159`), Step 6 (`prediction_generator.py:1455`), the retrain check (through `places_for`) and the vote harness, `records_of` keyed each row by its place's own window **before and after** this round. Nothing these readers refuse has changed.
- **What did change.** Only the callers that pass survivor rows: Step 3's own `records_of` (`full_scoring_worker.py:405`) and attach's final check (`:419`). There, the per-trial window check now reduces to `_fault`'s row-against-place check.
- Answering question 4: "one trial with two windows" cannot be made without a hand edit (one Optuna trial is one config), and `attach` still refuses a (number, window) that has no entry.

## Answers to the questions
1. **The seed range as provenance.**
   - *Can a resuming run have another seed range than the crashed one?* **No: refused before any row is written.** Run: `probes/test_probe_s948a_q1.py` with resume seed_start 10000 against a checkpoint written at 0 (`logs/q1a.log`). The result was `CheckpointRecoveryError [row8_context_schema_encoding_disagreement] … run_context_digest … != requested` (`utils/checkpoint_d6_2.py:1044`).
   - With the same range (0), the recovered trial's entry carries the resuming run's run id and range 0..5000. That range holds its survivors. Run 3's entry under the same number and window carries 20000..25000. Each survivor therefore fits only its own entry.
   - B123 itself requires the record's seed range to equal the sidecar's (`window_optimizer_bayesian.py:944-946`).
   - **L3 merge** (read, `_b123_row_groups` `:658-713`): a row replaced by a strictly higher score belongs to the generation of the run that found it, so to that run's range. A row kept on an equal score stays the older run's. The harness test `test_rows_replaced_by_a_higher_score_change_owner` covers who owns the row; I did not run it (the builder ran the B123 file green).
   - **Ranges not in one piece:** partitions share the run's one range (`window_optimizer_integration_final.py:4016`). A sidecar holds one range for each run. Survivors lie inside the searched range, so the entry's range is a superset of them. Chunked searches were not run.
   - **Verdict:** no road found that gives another run's settings in silence. The practice road does give a refusal of an honest run (GAP 1).
2. **A wrong choice.** On real records the survivor's own entry always remains among its candidates: its range is a superset, and its skip range and modes come from its own rows.
   - With hand-made records, exactly one wrong candidate can remain. Probe `q2q5`, case "seed_start=0": the real entry's range was made to exclude its survivor. The other entry was then taken and refused as "wrong window or wrong draws".
   - Even so, **no wrong place can be written.** The choice decides only the sessions check and the threshold of the count check (GAP 1 facts).
   - Null fields: NIT 1.
   - Numpy against Python integers: `int(s["seed"])` and `==` on numpy scalars compare by value (read). Not a fault.
   - Older entries without a field narrow nothing (`.get` defaults): a doubt, so a refusal, never a wrong choice.
3. **An honest run refused.** Yes: GAP 1.
   - "Searched the sessions not known" meets no real survivor, because every survivor fits its own entry (NIT 2).
   - Two runs at once, chained launches and a resumed study: refused only through GAP 1.
   - Partitions side by side: GAP 3 (predates this round).
4. **Not weaker.** NIT 4. Main and PREV refused rows of one number with two windows that carry their window fields. Now they pass in Step 3. Steps 5 and 6, the retrain check and the voting program are unchanged. That road comes only from the collision roads, not from a hand edit, which is s947a's aim.
5. **The rest of attach.**
   - With `CHUNK` = 1 and with a group in two parts (from other sessions, then from skip range), the places are right (`q2q5`).
   - Two parts both accepted: right on PKG (`parts_PKG`), but not tested (GAP 2).
   - A refusal leaves every row as it was (`q2q5` `test_refusal_leaves_rows`).
   - The printed line for each group gives the group's whole survivor count and does not name the run or part. That matches what it says ("its trial, window and the number of draws compared").
   - Survivors' order: places are put on the row objects themselves, so the order of `made` does not matter.
6. **Planted faults.** MUT1 (seed-range end inclusive): not caught (NIT 3). MUT2 (only the first part walked): not caught (GAP 2), and caught by the proposed test.

## Tests run (one file at a time, foreground; prefix `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`, `PYTHONPATH=.:tests`)
Path check before running: each file was grepped for `/home/michael/distributed_prng_analysis` and for dataset, pointer, ledger and seal paths.
- s909a: `daily3_current.json` and `ledger_dir` lie under the world's tmp `ws`.
- s947a: `resolve_pointer` is stubbed to a tmp version file.
- s935a: no hit.
- My probes use the same helpers.

All hits stayed inside made-up temporary folders, so every file ran.

Results on PKG:
- `test_s947a_row_identity`: 20 passed.
- `test_s935a_row_number_sessions`: 17 passed.
- `test_sequence_alignment_s909a`: 123 passed, 1 failed.
  - The red was `test_setting_off_ten_target_draws_as_72128a7`: `git show 72128a7:full_scoring_worker.py` exit 128, because the tree has no git.
  - With a private index (`gitenv_s948a.sh`, adapted from `gitenv15.sh`: a `.git` file, a private index and object folder, shared objects read only) it passed on PKG, on NOPKG and on FIX.
  - The worktree's `git status` was clean afterwards.

Mutants:
- MUT1: s947a 20 passed, s935a 17 passed.
- MUT2: s947a 20 passed, s935a 17 passed.
- s909a was not run on the mutants: its worlds have one survivor per variable trial (read), so no part split arises.

With the proposed correction (FIX):
- s947a: 21 passed.
- s935a: 17 passed.
- s909a: 123 passed, plus the git test passed with the private index.
- Probes q3 and parts: green.
- FIX + MUT2: 1 failed, which is the new test.

## Tried and found right
- **Q1.** A resume refuses another seed range. A recovered entry's range holds its survivors. Two runs' entries under one number and window are told apart by seed range when the ranges differ (harness, `q1a`).
- **The provenance split.** Survivors go into parts, each part is walked under its own entry, and the result is right also with CHUNK = 1.
- **Refusals** leave the rows untouched.
- **Constant mode** ignores the threshold.
- **An "unavailable" entry** (sessions null) is refused by name.
- **Steps 5 and 6** are not weakened (NIT 4).

## Not tried
- The whole B123 file and the other suites (the builder ran them green). The forbidden files.
- A real n_parallel run (GAP 3 is by reading). Chunked Step 1 searches. A real GPU, rig, dataset or practice run.
- How often GAP 1's road happens: not measured.
- Hit rate: not measured and not claimed.

## Files in this folder
- `ATTACK_s948a.md`: this report.
- `proposed_s948a.diff`: against the package (`utils/sequence_alignment.py` and `tests/test_s947a_row_identity.py`). `patch -p1 --dry-run` was clean on PKG.
- `probes/`:
  - `test_probe_s948a_q1.py` (B123 harness roads);
  - `test_probe_s948a_q3.py` (threshold only);
  - `test_probe_s948a_q2q5.py` (null fields, CHUNK, refusal leaves rows);
  - `test_probe_s948a_parts.py` (two parts).

  They run from a tree's `tests/` folder, and `q2q5` imports `test_s947a_row_identity`.
- `logs/`: excerpts (pass and fail lines, errors, probe prints) of every run named above.
- `SHA256SUMS`.
