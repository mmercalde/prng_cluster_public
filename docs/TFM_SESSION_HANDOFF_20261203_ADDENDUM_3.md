# TFM session handoff 2026-12-03, addendum 3 (state at 13:25 PST)

**A new session starts here.** Read this file first, then addendum 2 for the landed commits, lessons and working method. Where they differ, this file governs.

## 0. First actions for a new session

1. **No scheduled check carries over.** The old session's timers die with it. Two agents are running on VM101 with nobody watching: check them at once (section 2).
2. Connect to the VM101 browser (deviceId `337d9ee9-34bf-4c11-b6a3-c487c96374e1`), terminal `http://127.0.0.1:7681`, confirm host `zeus-ubuntu-vm`. The old session's shell variables may be gone; set them again:
   `WT=~/.local/state/api-agents/worktrees; RD=~/tfm_worktrees/_read; B1=$WT/20261203-113103-s81b_stalechunkfix; B2=$WT/20261203-113105-s82r_stalechunkrepro; B3=$WT/20261203-123434-s83b_stalechunkf; B4=$WT/20261203-123435-s84x_stalechunkattack`
3. `api-agent status | grep -E 's83b|s84x'` and `api-agent budget`. **Spend watch on s83b:** if it has passed about $5 with no `step3_stale_chunk_fix_v2.patch` written, stop it and tell the owner. DeepSeek floor is $2.00.
4. Confirm main is `e67ea98` and clean.
5. Then follow section 3 in order.

## 1. What changed since addendum 2 (11:10)

| Addendum 2 said | Now |
|---|---|
| Stale-chunk fix comes before runs 2 and 3; run 1 is covered by check P15b | **The fix lands before run 1.** Owner 11:29: "have the stale-chunk fix in before run 1 as well" that is the sensible thing to do. Why run 1 then fix then run 2 and 3? What if it breaks something |
| Run 1 waits only on the owner (power, fleet checks, one-off, go) | Run 1 also waits on: the fix landed, then the rigs updated with the new worker code |
| Fleet work on the rigs is the owner's | Owner 12:22: "Before we run you post the code OR update the rigs(once they are up)." The lead deploys the landed worker files to the three CTs and verifies by hash, after the fix has landed and the owner says the rigs are up. That deploy and its ssh only. Every other ssh to a rig still needs the owner's yes |
| Error rows not mentioned | Owner 12:04: "this needs fixed this round." 12:07: "You are lead developer. If you feel this addresses the issue we will follow your implementation". Lead decision: the Step 3 merge refuses on ANY error row (strict, no tolerance) |
| DeepSeek balance about $19.80 | $9.67 at 13:06 with one DeepSeek agent still running |

All four owner statements are verbatim in `logs/e2e_session/OWNER_RULING_step06_three_runs_20261203.txt` (main tree, git-ignored). No go to launch any run has been given.

## 2. The fix: where it stands

main is still `e67ea98`, clean. Nothing of the fix has landed.

| Agent | Job | State at 13:06 |
|---|---|---|
| s82r | Independent reproducer, written without seeing a fix | DONE, $0.59, 0 denials. Fault confirmed BY TEST on one machine (fake rig, synthetic seeds): failed copy hidden, rig still got the job, worker scored the old chunk, wrong seeds reached `survivors_with_scores.json` with exit 0. Test `tests/test_step3_stale_chunk_repro.py` and note `docs/drafts/item7_v1/REPRO_STEP3_STALE_CHUNK_20261203.md` in `$B2`. On today's code: 5 of 15 gates (A1-A6, B1, B2 red by design; C green) |
| s81b | First fix: copies the on arm's three guards to the off arm (failed copy drops the node; every job carries `--chunk-sha256` and the worker refuses other bytes; the merge refuses when scored seeds or row count differ from the NPZ) | DONE, $8.09, 602 turns, 0 denials. Final patch `$B1/docs/drafts/item7_v1/step3_stale_chunk_fix.patch`, sha256 `d5b5e700d815e455...`, written 12:51. Notes beside it: DESIGN and READY (both read in full by the lead). Suites: new suite 16/16 + 8/8 mutants; item 4b 34/34 + 30/30; item 4c 68/68 + 61/61; step2 reach 80/80 + 27/27; s50c 8 passed. Code diff NOT yet read line by line by the lead |
| s83b | Second build: s81b's patch + error-row refusal + the reproducer test kept as a permanent check + runbook step P01b (rig deploy) + "before run 1" wording | RUNNING at 13:06 (DeepSeek). Will write `step3_stale_chunk_fix_v2.patch` and `READY_STEP3_STALE_CHUNK_FIX_V2_20261203.md` in `$B3/docs/drafts/item7_v1/`. It started from s81b's 12:05 patch (`89cd7829...`); s81b's 12:51 change was in test files only |
| s84x | Attack on s81b's patch | RUNNING at 13:06 (subscription, Opus). Will write `ATTACK_STEP3_STALE_CHUNK_FIX_20261203.md` in `$B4/docs/drafts/item7_v1/`; demo scripts in `$B4/tests/attack_s84x/` (four written so far) |

Prompts: `~/tfm_inbox/s81b_stalechunk_fix.txt`, `s82r_stalechunk_repro.txt`, `s83b_stalechunk_f.txt`, `s84x_stalechunk_attack.txt`.

Other paths the reproducer listed by which Step 3 could hold rows that are not this run's: a failed pull-back from a rig (fewer rows; covered by the merge check), error rows (being fixed by s83b), a run-id that is second-granular (UNVERIFIED), stale forward/reverse survivor files (not used by these runs). Check that the attack and Beta see this list.

Reproducer gate A5 (the coordinator accepts a foreign-seed output on shape alone) will likely stay red after the fix, because the fix guards at the worker and the merge. s83b was told to re-scope A5 to the end result unless it finds a path past both guards.

## 3. Pending, in order

1. Read s83b's READY_V2 and s84x's ATTACK in full; check denials and cost; verify every BREAKS finding against the code.
2. Read the code diff line by line (four files: `run_step3_full_scoring.sh`, `generate_step3_scoring_jobs.py`, `full_scoring_worker.py`, `utils/step2_config.py`).
3. Reconcile: keep s81b's FINAL versions of `tests/test_item4b_input_binding.py` and `tests/test_item4c_history_binding.py`, add s83b's work, rebuild one combined patch in a scratch clone, rerun all six suites (at most two at once; CPU only).
4. Fix what the attack proved (follow-up build agent; split the job, see section 4).
5. Beta review (coordinator-path code, before commit). Sending needs the owner's yes.
6. Owner lands, in one landing folder: the fix and tests, the runbook changes (section 3, new step P01b, "before run 1" wording), the TODO row moved from "before runs 2 and 3" to "before run 1", the CLAUDE.md rule and AGENTS.md line of section 4, the notes (DESIGN, READY, REPRO, ATTACK). Run `scripts/todo_landing_check.py` first.
7. Owner powers the rigs and says so. Lead deploys the landed worker files to the CTs from the landed commit only, verifies by hash (runbook P02b), reports line by line.
8. Owner's fleet checks, volume gate P10 [GPU, tell the owner first], one-off if it refuses, owner's go. Run 1.
9. Post a fresh handoff when the combined patch is ready for Beta.

Known consequence of the fix: it changes `full_scoring_worker.py` (and `utils/step2_config.py`, which the worker imports), which run on the rigs, and Step 3 pushes no code. A rig on the old worker fails every Step 3 job loudly and the work falls back to VM101.

## 4. Agent cost lesson and the rule to land

s81b took 602 turns and re-read 265.7 million tokens of context over 83 minutes; the cost was the re-reading. Causes on the lead's side: one oversized prompt, whole documents read up front, no turn or cost limit. The launcher keeps no per-turn transcript, so the turns cannot be broken down.

Owner 13:19: the read-only-what-you-need rule "should be in agents.md or whatever ms file they get." Agents are handed `CLAUDE.md` (launcher prints `instructions CLAUDE.md`). Draft to land with the fix, plus one pointing line in `AGENTS.md`:

> Read only what the task needs. Open a named section or line range, not the whole file. Do not read a whole runbook, review or chapter to use one part of it. Every token read is paid again on every later turn.

For the lead, from now on: split build jobs (code and its own suite in one agent, older suites in another); name sections and line ranges in prompts, not whole files; check whether `api-agent` has a turn or cost cap and use it (NOT yet checked: read `~/claude-api-agents/README.md`); watch spend at each check; leave the route unforced.

Costs today so far: DeepSeek s78d $0.75, s80d $0.69, s82r $0.59, s81b $8.09; s83b running. Subscription: s79x (would have been $7.61), s84x running.

## 5. Everything else still open (carried from addendum 2, nothing dropped)

| Item | Status |
|---|---|
| Run 2 thresholds | Not chosen. Probes with the volume gate, about 30 s each, [GPU], owner's launch (runbook 8.2) |
| Run 3 | Form not chosen (keep pins or drop them). U-34: do miner workers serve a second trial? Settle by reading, read-only agent, before run 3 |
| Owner choices still unruled | `--step2-apply` (recommended off), Step 2 trial count (default 100), netconsole armed or not, no agents running at launch (or launcher edit S4) |
| Survivor-volume one-off for run 1 | Not given. Cannot be asked until P10 prints its figures |
| Full `wf_selftest` pass on current main | Not done. Do not run 8 suite pairs at once; memory guard floor 2048 MiB |
| Root `test_prediction_generator.py` | To retire, owner's hand (`git rm`) |
| s53d wording patch; Lane 1 reports unread | Carried from the first Dec 3 handoff |
| B-2 (two Step 2/3 runs on one host race `/dev/shm/prng/stepN`) | OPEN, `docs/TODO_CONSOLIDATED.md:63`; due after the Step 0-6 run. Runs are one after the other |
| Rig GPU fault leads L-6, L-7 | Open in `docs/LEADS.md`; rig-6600 boots with its new amdgpu load file at next boot; rig-6600b off at the outlet since 2026-12-01 22:00 |
| Scratch on VM101 | Not cleaned, owner said wait: `/mnt/scratch/s70p_lanes`, `s74p_lanes`, `alpha_wf`, `s73b`; `~/tfm_worktrees/land-hash-final`, `land-run06-docs`, `_read/*`; today's agent worktrees |
| 282 GB VM101 image delete | Not approved |
| The ruling file's 11:29 entry | Holds stray backslashes around the inner quote (a typing artifact). The words are right; tidy when next editing |

Still valid in addendum 2: section 2 (landed commits `df92f2e`, `aa29a31`, `e67ea98`), section 6 (lessons), section 8 (working method). Addendum 2's sections 4 and 5 are replaced by sections 3 and 5 here.
