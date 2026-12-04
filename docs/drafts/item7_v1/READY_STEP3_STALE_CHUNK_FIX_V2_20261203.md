# READY · s83b · Step 3 stale-chunk fix v2: error-row refusal, reproducer adopted, runbook deploy step · 2026-12-03

Team Alpha task agent s83b, worktree `/home/michael/.local/state/api-agents/worktrees/20261203-123434-s83b_stalechunkf`
at `e67ea98`, built on s81b's patch (`step3_stale_chunk_fix.patch`, sha256
`89cd78295812dbaf9edbfe2602b7cc808ddf495795f02ad18ed2749ba799c6b5` — verified before apply, no difference) and s82r's
independent reproducer (`tests/test_step3_stale_chunk_repro.py`, sha256 `6f9fc82b…`, verified after copy). No commit, no
push, no launch of any pipeline step, no GPU, no ssh, no ping, no network. Nothing written outside this worktree (one
scratch draft in /tmp, not cited). Synthetic data only; no draw value was read. Coordinator-path code: Beta reviews
before commit.

## Prior record

### 1. Searches run (this worktree, `/bin/grep`, read-only)

| # | Search | Scope | Found |
|---|---|---|---|
| S1 | `ls` of s81b's and s82r's `docs/drafts/item7_v1/`; sha256 of P against the task's digest | the two agent worktrees, read-only | P hash matches; DESIGN/READY (s81b) and REPRO (s82r) read in full |
| S2 | `/bin/grep -rn -i "deploy"` over `docs/` (`.md`) and `scripts/`; `ls` of `deploy_to_rigs.sh`, `deploy_to_remotes.sh`, `restore_and_deploy.sh`; `RUN4_LAUNCH_CHECKLIST`, the gate12 parity gate's redeploy text | repo | the recorded rig deploy procedure is `docs/RUN4_LAUNCH_CHECKLIST.md:160-197` (git archive export, `mkdir -p` before `scp`, `scp -p`, absolute paths, sha256 verify on the target, `__pycache__` clear). `deploy_to_rigs.sh`/`deploy_to_remotes.sh` are miner-era, bare-metal addresses — not used |
| S3 | Read in full: `run_step3_full_scoring.sh` Phase 5 heredoc and Phase 6; `full_scoring_worker.py` error-row writer (`:528`) and stamp loops (`:810-819`); `utils/step2_config.py` `check_aggregate`/`check_aggregate_history`; `utils/survivor_loader.py`; `generate_step3_scoring_jobs.py` | code at this tree | see Findings |
| S4 | `/bin/grep -rn "full_scoring_worker"` imports | code | the worker imports `utils/step2_config` at `:628-822` (both arms), `holdout_quality` (`:65`), `models.global_state_tracker` (`:82`), `survivor_scorer` inside `main()` (`:357`, `:705`) |
| S5 | Read: the runbook sections 3, 6.1 (P02b/P02c), 10, 11 and the Before-you-launch page; the owner ruling file `logs/e2e_session/OWNER_RULING_step06_three_runs_20261203.txt` in the main tree (read-only) | runbook + host | quoted below |

### 2. Documents that decide, authorise, schedule or record this subject

| Document | What it records |
|---|---|
| `docs/TODO_CONSOLIDATED.md:74` | The fault row: mechanism, fix options, coordinator-path, Beta before commit, OPEN (the landing closes it; not edited here) |
| `docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md` Q2, Q4; `X-ITEM4-STEP2_R2_BETA_REVIEW.md:28-29,43` | the mechanism; the on-arm fix; R2 NO OBJECTION |
| `docs/drafts/item4_v1/READY_ITEM4B*.md`, `ATTACK_ITEM4B*.md` | the on-arm fix as built |
| `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` section 3 | the fault CONFIRMED by reading, P02c/P15b/P15c as until-then checks — now rewritten: fixed in code, P02c/P15b/P15c stay as checks |
| `docs/drafts/item7_v1/DESIGN_STEP3_STALE_CHUNK_FIX_20261203.md` | s81b's design (the three off-arm guards) |
| `docs/drafts/item7_v1/READY_STEP3_STALE_CHUNK_FIX_20261203.md` | s81b's record (item4b/item4c rows were PLACEHOLDER — filled below from my own runs) |
| `docs/drafts/item7_v1/REPRO_STEP3_STALE_CHUNK_20261203.md` | s82r's independent reproducer record |
| Owner rulings 2026-12-03 (`OWNER_RULING_step06_three_runs_20261203.txt`, quoted verbatim): 11:29 "have the stale-chunk fix in before run 1 … So this fix lands BEFORE run 1 of the Step 0-6 tests. All three runs then use the same code."; 12:04 (on error rows being merged) "this needs fixed this round."; 12:07 "You are lead developer. If you feel this addresses the issue we will follow your implementation" → lead decision: the Step 3 merge refuses on ANY error row (strict, no tolerance); 12:22 "Before we run you post the code OR update the rigs(once they are up)." → after the fix lands and the owner says the rigs are up, the lead deploys the landed worker files to the three CTs and verifies them by hash | the authority for this task |
| `docs/TODO_CONSOLIDATED.md:67`; the hash-policy exchange rows | trace files by hash; hash what is read; reuse recorded digests (the on-arm `utils/step2_config` helpers reused) |

### 3. Labels

| Item | Label |
|---|---|
| The fault, its mechanism, the on-arm fix | ALREADY RECORDED (Beta X-ITEM4-STEP2 R1/R2; TODO row; item 4b) |
| s81b's off-arm three guards | ALREADY RECORDED (s81b READY/DESIGN; this worktree carries them) |
| The merge refusal on ANY error row (named message, per-chunk count, first error text, both arms, no tolerance) | NEW (implementation of the 12:04/12:07 rulings) |
| Adopting the s82r reproducer with A1/A4/A5 re-scoped to the end result, the B0 env addition and the n_ok placement fix | NEW (adoption of an existing test; each change commented in the file) |
| The P01b CT deploy step in the runbook (lead, 12:22 ruling; the RUN4 method) | NEW (procedure ALREADY RECORDED in `docs/RUN4_LAUNCH_CHECKLIST.md:160-197`; the Step 0-6 use of it is new) |
| Anything that changes a ruling | none |

### 4. Not searched

The rigs and CTs, the Proxmox hosts, deployed rig files (no ssh); the ser8 archives; the private repository; project files
outside the repository; other agents' worktrees beyond the two named inputs; `logs/` in the main tree beyond the ruling
file.

---

## What was built (plain words)

### A. The error-row refusal (owner 12:04/12:07 rulings)

The worker writes `{'seed': seed, 'score': 0.0, 'features': {}, 'error': ...}` when scoring one survivor fails
(`full_scoring_worker.py:528`). Today's merge keeps that row and only counts it. The on arm does NOT already refuse it:
the worker stamps EVERY row — error rows included — with the binding and history records
(`full_scoring_worker.py:810-819`), so `check_aggregate` accepts a stamped error row (its seed is the chunk's, its stamps
match), and the off arm's s81b NPZ comparison also passes it (the error row's seed IS in the NPZ). So both arms merge
error rows today. The Phase 5 merge now refuses on ANY row carrying an `error` key, both arms, no tolerance:
non-zero exit (the shell's `set -e` aborts at the heredoc), the named message `STEP3 MERGE REFUSED: N error row(s)`
with the count per chunk file and the first error text, and `survivors_with_scores.json` is not written
(`run_step3_full_scoring.sh:699-744`). A chunk file that fails to parse (no rows) is refused under on by
`check_aggregate` and under off by the s81b NPZ comparison; those paths are unchanged.

### B. The reproducer, adopted (task step 3, decision (i))
Ran T on the s81b-patched tree (before): A2/A3/B1/B2/C green; **A1 red** (the fix drops the node and completes rc 0 —
it self-heals, it does not refuse the run); **A4 crashed the case** (`TypeError` on the now-empty rig output path, so
A5/A6 never ran); **B0 red** (the aggregate's s81b check found no NPZ: the real shell hands `SURVIVORS_FILE` to the
heredoc, s82r's `run_aggregate` env did not). Adopted with four minimal changes, each with a one-line why in the file:
A1 re-scoped to "the run refuses OR the named WARNING is printed and the node is dropped" (the end result: a failed
copy is never silent); A4 reads the worker output wherever the fixed flow produced it (rig path pre-fix, the run tree's
`full_scoring_results/` after the drop); A5 re-scoped per the task's option (i) to the end result — no foreign-seed
output is produced at all, so foreign rows never reach `survivors_with_scores.json` (A6 asserts the survivors equal
the input seeds); B0 fixed by passing `SURVIVORS_FILE="survivors_input.json"` as the real shell does
(`run_step3_full_scoring.sh:586`); plus the summary count is taken after the Z gates (the original counted before them,
so an all-green run still exited 1). No coordinator change: I found no path where foreign rows pass BOTH the worker
byte check and the merge checks, so the coordinator's shape-only `_check_output` stays as built (its control is C4).

### B2. Three item4c suite updates required by the s83b behaviour change and by pre-existing baseline gaps

s81b never ran item4c (its READY holds a PLACEHOLDER), so these surfaced in my runs:
1. `G2.phase6_refusal_publishes_no_record` used a constructed ERROR row as the Phase-6 trigger. The s83b merge
   refuses an error row at Phase 5, so Phase 6 never ran and the gate went red (the end state — no record, Step 5
   refuses — was already correct). The gate's trigger row now has its features emptied WITHOUT an 'error' key, so it
   still reaches Phase 6 (whose refusal the gate is about); the error-row case is covered by the s81b suite's G12/G13.
   Its two mutants (CM_p5_publishes_record, CM_publish_ignores_p6_rc) stay killable.
2. `G0.step5_off_identical` compared Step 5's data_context against the 12751d0 baseline, which never writes
   `data_context.training_input` (grading fix 6, d1dfa3f, `--record-training-input` default on) — a pre-existing gap,
   not caused by s81b/s83b (the runbook's parent commit aa29a31 landed between the baseline and now). `dc_core` now
   strips `training_input` beside the hash-policy `lottery_data` strip, the same established pattern.
3. `G0.rd_correct_cache_off_identical_to_start` compared the new off run's stdout with the pre-s81b start state's
   (d6b4235) without the s81b set-aside; the two s81b marker lines made it red. The gate now strips and asserts them,
   the same set-aside as `G0.shell_full_off_identical` (which s81b had applied — never run, so this one was missed).

### C. The runbook

Section 3 rewritten: the fault is fixed in code (the three s81b guards + the s83b error-row refusal, with the landed
line numbers), P02c/P15b/P15c stay as checks, "Not part of these runs" removed. New step **P01b** before P02b: the lead
deploys the nine landed CT files (the P02b list plus `utils/step2_config.py`) from the landed commit in the main tree
only, by the recorded procedure (`docs/RUN4_LAUNCH_CHECKLIST.md:160-197`: `git archive` export, `mkdir -p` before
`scp`, `scp -p`, absolute paths, sha256 verify), ending with P02b's hash comparison as the pass test; P02b's file list
now includes `utils/step2_config.py`. No phrase said the fix comes before "runs 2 and 3" (grep: only "run 2 and run 3
reuse the names", which stays and now notes the fix). The Before-you-launch fleet table gained the deploy row; section
10's refusal list gained the three new Step 3 refusal messages. All 27 bash blocks `bash -n` clean.

## Files changed (line counts against `e67ea98`)

| File | Change |
|---|---|
| `run_step3_full_scoring.sh` | +94 −14 (s81b off-arm guards + s83b error-row refusal) |
| `full_scoring_worker.py` | +24 −9 (s81b off `--chunk-sha256` block) |
| `generate_step3_scoring_jobs.py` | +14 −1 (s81b `bind_off_chunks`) |
| `utils/step2_config.py` | +37 −3 (s81b `bind_off_chunks`/`check_off_chunk_arg`) |
| `tests/test_s81b_stale_chunk_off.py` | NEW, 547 lines (s81b suite + s83b G12-G14 and the CM_merge_error_row_ok mutant) |
| `tests/test_step3_stale_chunk_repro.py` | NEW, 609 lines (s82r reproducer, adopted) |
| `tests/test_item4b_input_binding.py` | +137 −79 (s81b set-aside gates) |
| `tests/test_item4_step2_reach.py` | +27 −4 (s81b set-aside) |
| `tests/test_item4c_history_binding.py` | +28 −11 (s81b set-aside + the three B2 fixes: COORD_ERRROW trigger row, `dc_core` training_input strip, the rd ident stdout set-aside) |
| `tests/test_s50c_c5_c1.py` | +12 −3 (s81b NPZ fixture) |
| `docs/drafts/item7_v1/DESIGN_STEP3_STALE_CHUNK_FIX_20261203.md` | NEW (s81b's, copied verbatim) |
| `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` | +92 −19 (not in the patch; the runbook edit of task step 5) |

## Tests — every suite's command and result (CPU only, torch venv, nothing set in the shell)

| Suite | Command | Result |
|---|---|---|
| `tests/test_s81b_stale_chunk_off.py` | `~/venvs/torch/bin/python3 -B -u tests/test_s81b_stale_chunk_off.py` | **19/19 gates, 9/9 mutants killed, rc 0** (`logs/s83b_evidence/GREEN_after_merge_refusal.log`, sha256 `231b00c6…`) |
| `tests/test_step3_stale_chunk_repro.py` | `~/venvs/torch/bin/python3 -B -u tests/test_step3_stale_chunk_repro.py` | **15/15 gates, rc 0** (`logs/s83b_evidence/repro_after_fix.log`, sha256 `955e3dd3…`) |
| `tests/test_item4b_input_binding.py` | `~/venvs/torch/bin/python3 -B -u tests/test_item4b_input_binding.py` | **34/34 gates, 30/30 mutants killed, rc 0** (`logs/s83b_evidence/lane_item4b_rerun.log`). First run: 33/34 + rc 1 — the only red was `Z.worktree_unchanged`, an artifact of my editing the tracked runbook mid-run; the quiescent re-run is the recorded one |
| `tests/test_item4c_history_binding.py` | `~/venvs/torch/bin/python3 -B -u tests/test_item4c_history_binding.py` | **68/68 gates, red-on-base 41/41, 61/61 mutants killed, rc 0, 1342 s** (`logs/s83b_evidence/lane_item4c_rerun2.log`, sha256 `8e1c241e…`). Run history: the first run was stopped at the 10-minute background limit mid-mutants (reported; not a suite failure); the second was 67/68 with the three findings in B2 (error-row trigger, training_input, the rd ident stdout set-aside); the third, with the three fixes, is the recorded one |
| `tests/test_item4_step2_reach.py` | `~/venvs/torch/bin/python3 -B -u tests/test_item4_step2_reach.py` | **80/80 gates, rc 0, 239 s** (`logs/s83b_evidence/lane_reach.log`, sha256 `559b2152…`) |
| `tests/test_s50c_c5_c1.py` | `CUDA_VISIBLE_DEVICES="" ~/venvs/torch/bin/python3 -m pytest -q -p no:cacheprovider tests/test_s50c_c5_c1.py` | **8 passed, rc 0, 4 s** (`logs/s83b_evidence/lane_s50c.log`, sha256 `cd18868f…`) |

## (f) evidence: RED on the s81b-patched tree, GREEN after the change

RED (`logs/s83b_evidence/RED_before_merge_refusal.log`, sha256 `e07e8cb9…`, `--only-gates`): the new gates
`G12.merge_refuses_error_row_off` and `G13.merge_refuses_error_row_on` RED (rc 0, survivors written — the error row was
merged), `G14.merge_passes_zero_error_rows_on` and every pre-existing gate GREEN (17/19).
GREEN (after the shell change): `G12`/`G13` refuse with the named message and no survivors; the new mutant
`CM_merge_error_row_ok` (`if _error_rows:` → `if False:`) is KILLED — under it the error row merges and survivors are
written. 19/19 gates, 9/9 mutants, rc 0.

## The reproducer's before and after (task step 3)

Before (s81b patch, s82r test as written; `logs/repro_before.log`, sha256 `541d175c…`): 8/13 — A1 red (the fix
self-heals, rc 0), `case_a` crashed at A4 (`TypeError`, the rig output path is now empty), B0 red (no NPZ for the s81b
check), A2/A3/B1/B2/C/Z green. After (adopted; `logs/s83b_evidence/repro_after_fix.log`): 15/15, rc 0. The A5 decision
is (i): the coordinator is left alone (no path found where foreign rows pass both the worker byte check and the merge
checks); A5 now asserts the end result with a one-line why in the file.

## The files a CT needs (the P01b deploy set, runbook)

`distributed_worker.py`, `full_scoring_worker.py`, `scorer_trial_worker.py`, `survivor_scorer.py`,
`reinforcement_engine.py`, `holdout_quality.py`, `models/global_state_tracker.py`, `utils/survivor_loader.py`,
`utils/step2_config.py` — the P02b list plus `utils/step2_config.py`, which a CT job now imports on both arms
(`full_scoring_worker.py:628-822`). The shell and the generator run on VM101 only; nothing else this patch changes is
imported by a CT job.

## What is UNVERIFIED (needs a real rig or the owner)

- **Real rigs.** Everything ran CPU-only with stubbed ssh/scp on localhost trees. A real CT: the shell's scp error text
  on a genuine failure; dispatch/pull exclusion on the fleet; the worker refusing a real stale chunk on a CT and the
  retry-on-localhost completing the run; a real error row appearing in a chunk (never observed in a real run).
- **The P01b deploy step.** Written from the recorded procedure (`docs/RUN4_LAUNCH_CHECKLIST.md:160-197`), which is a
  miner-era run; the Step 0-6 use of it has never been executed on a rig. Its pass test (P02b's hash comparison)
  requires the CTs up.
- **WATCHER end to end.** The shells were run directly, not through `watcher_agent.py` (unchanged by this patch).

## The patch

`docs/drafts/item7_v1/step3_stale_chunk_fix_v2.patch` — `git diff` (with intent-to-add) against `e67ea98` of the eleven
code and test files listed above plus the design note; the runbook, the READY notes and the repro note are NOT in it
(this note names the patch's sha256, so it cannot be inside it). sha256: `08d436ea16a753485490464bbebf0f25e1ad0f5081788f9a8a827f0667c1c2fa`. Checked: `git apply --check` and a
full apply on a fresh `e67ea98` clone, then byte-compare of every patched file against this worktree — all identical.
