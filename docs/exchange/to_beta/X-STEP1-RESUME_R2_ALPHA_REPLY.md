# X-STEP1-RESUME R2 · Team Alpha reply (code, before commit)

Session s132a, 2026-12-07. Main `d97d26a`. Nothing is committed. CPU only; no GPU, rig, pipeline,
`~/miner_staging` or halt-file activity. `agents/watcher_agent.py` and `agent_manifests/*.json`
are untouched.

## Prior record

1. **Searches run** (from the worktree root):
   - `/bin/grep -lniE 'X-STEP1-RESUME|study_identity_mixed|undurable|checkpoint_durable|trial_count_scope'`
     over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`,
     `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`,
     `docs/BACKLOG.md`, `docs/LEADS.md`.
   - The same pattern, recursively, over `docs/exchange/`.
   - `/bin/grep -niE 'B107|B106' docs/TODO_CONSOLIDATED.md`.
2. **Documents found that record the subject:**
   - The R1 request: `docs/exchange/to_beta/X-STEP1-RESUME_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md`
     (sha256 `1541334f…a059`).
   - Beta's R1 review (sha256 `0bef5a9c…c392`). It is in the s129b worktree,
     `~/.local/state/api-agents/worktrees/20261207-141119-s129b/docs/exchange/from_beta/X-STEP1-RESUME_R1_BETA_REVIEW.md`.
     It is not copied into this worktree, because a session does not write to `from_beta/`.
   - `docs/exchange/LEDGER.md:125` (the R1 row) and `docs/exchange/DEFERRED.md:36` (the Q4
     THEORETICAL row).
   - `docs/TODO_CONSOLIDATED.md:272` (B106) and `:273` (B107).
   - The governing sources Beta cites in its Finding 1: `docs/PROPOSAL_Incremental_Output_Writing_v1_0.md:90-110,260-297`
     for the progress fields, and `docs/CLAUDE_CODE_INSTRUCTIONS_S172_D6_1_FLUSH_DURABILITY.md:97-106`
     with `docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79` for the D6 non-fatal write-failure contract.
     I read the hits Beta cites; I did not re-read the whole documents.
   - No other hits. The new attribute names are new.
3. **Labels:**
   - Q1 progress scope: ALREADY RECORDED as Beta's R1 Q1 objection. The fix is NEW. It keeps
     `total_trials` as the planned denominator (PROPOSAL_Incremental_Output_Writing) and puts the
     numerator in the same scope.
   - Q3 mixed-identity marker and field-type check: ALREADY RECORDED (R1 Q3). The fix is NEW.
   - Q5 undurable-trial record: ALREADY RECORDED (R1 Q5). The fix is NEW and keeps the D6
     non-fatal contract. It does **not** change a ruling.
   - Q4: ALREADY RECORDED (`DEFERRED.md:36`). Noted only.
4. **Not searched:** the host, ser8 archives, the private repository, `.127`, the rigs, and project
   files not in the repository.

## Starting point

I copied the s129b package into this worktree (16 package files, the R1 request and the relay's
LEDGER/DEFERRED rows). Before copying, I checked every file listed in s129b's `result.json`
against its sha256, and all matched. `cmp` confirmed that each copied file equals its source. The three
git-ignored `daily3*.json` dataset files were copied from the s129b tree (see the memory note on fresh worktrees).

## Q1 · Trial accounting (LIVE) — fixed

**What changed.** The progress record now gives the numerator and denominator one scope: this run.
- `window_optimizer_bayesian.py:318` adds the parameter `baseline_trial_numbers`. Lines `:321-330` state the contract.
- `:336-350` is the record itself:
  - `completed_trials` counts the COMPLETE trials this run produced.
  - `attempted_trials` counts every finished trial this run produced, so a PRUNED attempt uses a slot without completing.
  - `total_trials` is unchanged: this run's budget of new attempts.
  - `trial_count_scope: "this_run"` labels the scope.
  - The study-wide figures are labelled separately: `study_completed_trials` (cumulative COMPLETE) and `study_finished_trials_before_run`.
- `:1207-1215`: the study body passes the trial numbers already **finished** before `optimize()`. Enqueued warm-start trials are still WAITING, so they are not in the baseline and count as this run's when they execute.
- Fresh studies produce the same `completed_trials` value as before.
- `window_optimizer.py:1232-1238`: the CLI's final merge carries the four new fields forward with the old two, so the final file keeps one scope.
- The projected values are labelled:
  - `window_optimizer_bayesian.py:1013-1018` now prints "up to N new trial attempt(s)" and "Projected COMPLETE after: at most … (only if every attempt completes)".
  - `window_optimizer_integration_final.py:3380-3383` gives the NP2 message the same wording. It is text only; the NP2 allocation is unchanged.

**Test.** `tests/test_step1_search_record_stage1.py:668` adds `g2_progress_scope`, which drives the real
`optimize_window` (sieve stubbed). It checks three runs:
- A fresh `--trials 1` run records `this_run, 1, 1, 1, 1, 0`.
- The second `--trials 1` run (a named resume) records **1 of 1**, study 2. Before the fix this was 2 of 1.
- A pruned attempt records completed 0, attempted 1, total 1, study 2.

**Strict mutants**, starting at `:1889`. Each reds this gate on the asserted record:
- cumulative `completed_trials` reinstated (red: `completed_trials 2` of `total_trials 1`);
- baseline not passed (red: the same);
- attempts counted as completions (red: the pruned run has `attempted_trials 0`).

## Q3 · Automatic study identity (LIVE) — fixed for the serial route

**What changed.**
- `window_optimizer_bayesian.py:89-95` adds the new attribute `step1_study_identity_mixed`.
- `:1104-1124`: when a resume appends trials under an identity that the study's recorded identity does not describe, the study is marked mixed **before any trial**.
  - In practice this means a named continuation over the next seed range, or another dataset or PRNG.
  - The marker holds the reason, the run's identity and `study_trials_at_mark`.
  - The study's creation identity is not rewritten.
  - Only a study that recorded an identity is marked. One that recorded none is already refused by the automatic pick.
- `:176-186`: the automatic pick refuses a marked study **by name**, with the marker shown.
- The `--study-name` route stays open, as Beta asked.
- Field types are now checked as well as values (`:144-145`, `:169-173`, `:207-212`). A recorded `false`, `1000.0`, `0.0` or `null`, or a run-side bool, is refused. A bool never counts as an int.

**Test.**
- `tests/test_step1_search_record_stage1.py:799` adds `g2_named_continuation_marks_mixed`. It drives Beta's scenario through the real `optimize_window`:
  - Fresh `[0,1000)`, then a named run over `[1000,2000)`. The study is marked at 1 trial and its creation identity still reads `seed_start=0`.
  - Then an unnamed run over `[0,1000)`. It raises `Step1AutopickRefusal` naming the study and the marker, makes zero objective calls, and the study still holds 2 trials.
  - The named escape hatch then runs trial 2.
  - Control: a named resume with the **same** identity does not mark the study, and a later unnamed run still adopts it.
- `:845` adds `g2_identity_field_types`, which checks the type refusals directly.

**Strict mutants**, starting at `:1899`:
- the marker write removed (red: the study is not marked);
- the marker ignored by the pick (red: no refusal raised);
- the recorded-type check removed (red: `seed_start=False` accepted);
- bool accepted as int (red: the same).

**Not adopted, stated:**
- **`skip_modes_executed` in the identity, and screening by window-anchor tags.** Beta presents these as selection and evidence findings, with the hit-rate effect unmeasured. Adding a key changes the identity of every existing study: each would be refused by the automatic pick until named. That is a scope change for the owner.
- **NP2.** Its automatic selector is unchanged. The scope is stated in the CLI help (`window_optimizer.py:1835-1846`): with `--n-parallel > 1` the pick goes by sampler record only. The request already raised the alternative, refusing unnamed NP2 resumes. It stays an owner question.

## Q4 · B106 guard completeness (THEORETICAL) — noted only

No change. Beta's sidecar-symlink and hard-link cases are recorded in `DEFERRED.md:36`. The ordinary
B106 path stays closed, as Beta found.

## Q5 · B107 ordering and durability (LIVE) — fixed within the D6 contract

The owner's non-fatal D6 write-failure contract is kept. A failed forced flush still leaves the
trial COMPLETE, with its records in memory. B107 is now described as a forced pre-COMPLETE checkpoint
**attempt**, and the trial's durability is recorded before COMPLETE.

**What changed.**
- `window_optimizer_integration_final.py:900-910` adds `_flush_pending_count`, which is read-only. It returns the number of records not yet in a successfully written and validated checkpoint.
- `window_optimizer_bayesian.py:792-797`: at the end of the objective, after the route's forced flush and **before Optuna marks COMPLETE**, the trial records `step1_checkpoint_durable` and `step1_checkpoint_pending_records`.
- An undurable trial is added to the study attribute `step1_checkpoint_undurable_trials`, with a loud stderr warning (`:107-140`).
- Each entry carries the process that wrote it:
  - A later successful flush in the **same** process removes that process's entries. The checkpoint is cumulative and that process still held the records.
  - An entry left by a process that died stays.
  - The trial-end callback updates the list after its retry (`:408-411`).
- Any resume of the study names the trials that are still listed (`:1137-1153`). The listed trials are also kept on the search object.
- It warns and does not refuse. Whether a checkpoint resume should refuse over such trials is an owner question, because refusing would change the D6 contract's reach.
- The B107 wording in the flush docstring and comment changed from "never leaves records unflushed" to "attempts" (`integration_final:701-707`, `:773-774`; callback comment `bayesian:397-400`).
- No new flag was added.

**Test.** `tests/test_b107_trial_end_flush.py:408` onward drives the real `run_optimization` with
a stub objective that does what the route builders do: append the records, then force the flush.
- `test_q5_enospc_complete_trial_is_recorded_undurable` injects `OSError(ENOSPC)` at
  `_write_checkpoint_transaction`. The trial is COMPLETE with `durable=False` and `pending=3`, the
  study lists trial 0, no member was written, and the records stay in memory.
- `test_q5_success_control_is_durable` is the success control.
- `test_q5_resume_after_process_death_names_the_trial`: process 1 hits ENOSPC and its accumulator is
  dropped. Process 2 resumes by name and its own flush succeeds. Trial 0 stays listed, and the
  resume names `[0]`.
- `test_q5_same_process_later_success_clears_entry`: in one process, a later success makes trial 0's
  records durable (6 seeds in member B) and empties the list.

**Strict mutants.** Each must fail on the named assertion (`pytest.raises(..., match=...)`):
- the objective-end record removed;
- the pending count forced to 0;
- a success clearing every process's entries.

**Not covered (stated).** I did not kill a real process. The death is simulated by dropping the
accumulator and resuming from storage. The manual `--config-file` path (no D6.2 context) has no
Optuna trial, so nothing is recorded there. Beta noted this; it is unchanged.

## Q6–Q7 suggestions

**Adopted (inside scope):**
- **Q7, CLI help.**
  - `--trials` now reads "NEW Optuna trial attempts" (`window_optimizer.py:1797-1799`).
  - `--study-name` now describes the serial selection branches: eligible store with a COMPLETE trial, identity match, the mixed marker, refusal when candidates were checked, fresh when there were none, and NP2 by sampler record only, at `:1835-1846`.
- **Q7, manifest wording for the owner to hand-land** (`agent_manifests/window_optimizer.json` is not edited here):
  - `window_trials`: "Number of NEW Optuna trial attempts this run adds, fresh or resumed (a pruned attempt uses one without completing)."
  - `study_name`: the `--study-name` help text above, verbatim.
  - The displayed minimum of 10 should match the owner's valid `N=1` operation. That is a manifest value, so it is left for the owner.

**Not adopted:**
- **Q6, narrowing the PWC suite's whole-subtree allowance** (`tests/test_pwc_backup_stage3.py:145-157`) and adding a mutant inside it. That suite is red on pristine main (21/21), so its result could not show whether a narrowed allowance works. It is a valid follow-up for the suite's next repair.
- **Q6, independent unnamed-TPE ordering coverage in `test_step1_random_screen.py`.** It is outside the three LIVE objections. I left that suite untouched.

## Finding 2 · suite count

Corrected here. Before R2 the package modified nine existing test files and added two. R2 modifies
one more existing file (`test_step1_search_record_stage1.py`, which was already in the nine) and one of the two
added files (`test_b107_trial_end_flush.py`).

## sha256 (★ = changed in R2)

| file | sha256 |
|---|---|
| convert_survivors_to_binary.py | `cbd2a987161355433989dcb2fcf389deebf7d730c117a10af1dcd8c961566e50` |
| ★ window_optimizer.py | `60d50dad62f1e49b0255d998635ab9668ec4dacd9f0186eb9531142127c2fdcd` |
| ★ window_optimizer_bayesian.py | `992ca7166e934906c513a21176d72dfb49cc66545c8ec8e6ee02269b23e4e21c` |
| ★ window_optimizer_integration_final.py | `f40ded8b01d9607c3c515962ad2d7b083f3368c5c75ea8bcdfcd9da091946d5a` |
| utils/step1_search_ledger.py | `f965f4c5957df26b16c58986a15ab977e3abc7498c9335c8ae3857ab30b63dfc` |
| tests/test_b106_finalizer_alias_guard.py | `45da85408a6b3ec6ca860927e96c2f29beaea9e6ab228700041eddc63fce4629` |
| ★ tests/test_b107_trial_end_flush.py | `70de02dc1b9cd4232ee0b51e54360273e7f3a1a2981eef5032944adcb53cfd07` |
| tests/test_step1_random_screen.py | `93dadf93e50b699b9581c942c9b149585a9cfedfc46b29b6b27d054ca673bc31` |
| ★ tests/test_step1_search_record_stage1.py | `c018c2f800504415bd90cc598b5a3f1cdd10711ad23993d54e188e77b2335f43` |
| tests/test_pwc_backup_stage3.py | `f394cdc6a443dbf8dd9a2a6741b6362079a098cdf82c50962cb120eec30d44e5` |
| tests/test_s172_phase5_d6_production_adapter.py | `93ca443dafce80a5729b531116eab8137a102b8de4f915d3d1126f14d33b4fa8` |
| tests/test_miner_skip_switch.py | `8e81d7545702c76a28f83eb26a42df137283e20e31272f1374512c40fb8d961d` |
| tests/test_discovery_boundary.py | `5597a4654bbb5cc162fbb62a803412ff75b8fa69cb5736901a94393b12c488bd` |
| tests/test_s172_d6_1_flush_durability.py | `fb1b2dc7f9e0c19bd361fc19ce27cb48b92c5bb9061a0787308dd5ff999ce8c8` |
| tests/test_s172_d6_2_checkpoint_reconciliation.py | `f2617159960440a38dd304c3c29e0112befb7379f4ef8045b27cd1d1d43a0ed8` |
| tests/test_s172_phase5_d3_25_candidate_ingress.py | `f86f15c6ee82c8643f12b1e37be0c4101f8f42c3822933acfaf56a3e878f952c` |

## Tests (s132a)

Run one suite at a time in `~/venvs/torch` with `CUDA_VISIBLE_DEVICES=""`. Output went to log files under `_s132a/`.

| suite | result |
|---|---|
| test_step1_search_record_stage1.py | **46/46 gates, 45/45 mutants, PASS** (R1: 43/43, 38/38; +3 gates, +7 mutants) |
| test_b107_trial_end_flush.py | **21 passed** (R1: 14; +7 Q5 tests including 3 strict mutants) |
| test_b106_finalizer_alias_guard.py | **20 passed** |

**Not run in R2:** random_screen, miner_skip_switch, pwc, production_adapter, discovery, d6_1, d6_2
and ingress. They were not touched, per the task. Two of them read the edited source, so the lead's
fresh-copy proof must cover them:
- `test_step1_random_screen.py` G-RISK2-PLUMB exercises the identity comparison that now also checks types. The real-identity control in `g2_named_continuation_marks_mixed` passed, so the identity `optimize_window` builds has the expected types.
- The PWC and production-adapter suites compare the `window_optimizer_integration_final.py` source. R2 edits that file only at `:701-707` and `:773-774` (docstring and comment), `:900-910` (a new read-only helper) and `:3380-3383` (NP2 message text). Whether those suites' allowances admit these edits is **unverified**.

No new study appeared in the live `~/distributed_prng_analysis/optuna_studies/`. `git diff --check` is clean.
The relay was not run.
