# TFM session handoff, 2026-11-26 (Thursday) — addendum, evening session

Written by Claude (Team Alpha lead) at 23:25 PST on 26 Nov, corrected 06:55 PST on 27 Nov after unit W part 1 landed. Start at section 0.
It follows `claude/TFM_SESSION_HANDOFF_20261126.md` (written 19:50 PST) and replaces its to-do list.
This file is in the project documents only. It is NOT in the repo: landing it under `docs/` needs Michael's yes.

## 0. Start here next session

1. Clone `mmercalde/prng_cluster_public`. Main should be `689bc2b` on **both** remotes (`origin` = `prng_cluster_project`, `public` = `prng_cluster_public`). Michael's push output on 27 Nov 06:49 showed `689bc2b235ff` for both.
2. Read `CLAUDE.md` sections 0 and 1 in the clone before giving Michael any command. Rule 2: **Michael commits and pushes to both remotes, always**: `git push origin main && git push public main`. See section 6 for why this is step 2.
3. On VM101 read the owner's words first: `~/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_next_work_20261126.txt`, then section 5 of this file (his words from this evening).
4. Work the to-do list in section 2, in order, one item at a time. Next is **item 3, selfplay with the neural net**. Unit W part 2 is open and is Michael's to land by hand; ask him where he wants it in the order. Tell Michael the plan before acting.
5. Rigs: rig-6600 and rig-6600b are OFF. rig-6600c was ON and in use by Michael at close. Tell him before TFM needs any rig (section 7).

## 1. What landed this session (main, both remotes)

| Commit | What |
|---|---|
| `8128dcb` | **Item 1b: Step 6 refuses a neural net without its scaler or its `y_mean`/`y_std`.** Nine code and test files, plus the Beta request and review for X-1B-STEP6-NN. Parent `a85adb1`. |
| `689bc2b` | **Unit W part 1: the why-report runner (dormant) and the `why_report_failed` flag state.** Six code and test files, plus the exchange records (`DEFERRED.md`, `LEDGER.md`, the X-W1-RUNNER request and review) and the closing notes to Beta for 1b and unit W. 12 files. |

### 1b, what it does
- For a neural net, Step 6 reads the input scaler from the resolved checkpoint (the written path, else `models_dir/<file name>`), so a model folder that was moved still scores, scaled.
- It refuses, with a plain message, when the scaler was not loaded, when the scale values are damaged, when the arrays are the wrong shape or width or not finite, or when `y_mean`/`y_std` are missing or unusable. Error class `NNNormalisationError`; command-line exit code 4; message starts `STEP 6 REFUSED:`.
- On a refusal, a stale `predictions/next_draw_prediction.json` is moved to `predictions/history/retired_after_refusal_<stamp>_next_draw_prediction.json`.
- Tree models are untouched. New suite `tests/test_1b_step6_nn_refusal.py` (processor only): 8 gates, 9 mutants.
- Beta X-1B-STEP6-NN, one round; live items all fixed.
- Proof on a fresh clone of `a85adb1`: 1b 8/8 + 9/9; LL-6 14/14 + 13/13; LL-7 16/16 + 10/10; LL-8 30/30 + 23/23; vote harness on the processor 15/15 + 17/17; vote harness on VM101's card (`--gpu`) 3/3 gates + 3/3 mutants, 58 s, peak 1,110 MiB. Logs: `~/tfm_worktrees/_proof/1b_a85adb1_logs/`.

### Unit W part 1, what it does
- `python3 scripts/diagnostics/why_report_runner.py --flag-id ID | --all-open --wf-root DIR` finds the graded walk-forward block for a flagged model (by checkpoint hash), checks the inputs and the grade bindings, runs LL-8 (`attribution_cycle.py`) in a child process with a time limit, and attaches the report to the flag. On any failure it records a failed attempt with one of a fixed list of reasons and leaves the flag open.
- `why_report_flags.py` (additive): attempts file `diagnostics_outputs/why_report_attempts.jsonl` (git-ignored), `record_attempt()`, `flag_status()` = open / why_report_failed / closed, failed flags listed first.
- **Nothing calls the runner yet.** It is dormant on main until part 2.
- Built in three Opus agent passes; Beta X-W1-RUNNER, one round, five live objections and three suggestions, all fixed or built, each with a gate (list in `docs/exchange/to_beta/X-W1-RUNNER_R1_ALPHA_CLOSING_NOTE.md`).
- Proof on a fresh clone of `8128dcb`, six files copied in with hashes matching, processor only, one suite at a time: runner 35/35 gates + 11/11 mutants; flags 32 passed; benching 30 passed; flag mutants 25/25; benching mutants 21/21. Logs: `~/tfm_worktrees/_proof/w1_8128dcb_logs/`.
- Limits (from the agent's report, not re-run by the lead): on real data it ran on run H block 0 only, lightgbm and neural_net, both `ok` with a report attached. CatBoost, XGBoost and the family-arm fallback were not run on a real block. The out-of-memory kill is shown with a stand-in child.

## 2. To-do list, in the order Michael agreed (he checked this list at 23:21 PST, 26 Nov)

1. ~~LL-7 and LL-8~~ done (25 Nov).
   1b. ~~Step 6 refuses a neural net without its scaler~~ **done**, `8128dcb`.
2. **Unit W** (WATCHER runs the why-report by itself):
   - ~~Part 1, the runner~~ **done**, `689bc2b`.
   - **Part 2, the WATCHER hook: not started.** A default-off switch (`training_diagnostics.why_report_auto`), plus the flag recording which model was flagged (needs plumbing through 3 to 4 call levels in `training_health_check.py` and the WATCHER call at `agents/watcher_agent.py:3197`). Michael lands it by hand because it touches `agents/watcher_agent.py`. The agent's proposed text is `docs/drafts/unit_w/W2_PROPOSED_watcher_agent.diff` in the part 1 worktree (section 4); it is not applied, not tested, and not in the repo.
   - Known limit: until item 6 is done, most live flags will end as "no graded block". The runner records that as a failed attempt and leaves the flag open.
3. **Selfplay with the neural net.** Next item; not started.
4. **Step 2 repair**: Step 2's tuned settings must reach Steps 3 and 5.
5. **As many tree models at once as fit (Step 5).** Measure card against processor first (details in the 19:50 handoff, section 2 item 5).
6. **Loop wiring**: Steps 1 to 6 as one loop under WATCHER.
7. **Walk-forward comparison** `01_sieve_on` against `00_base` (about 9 h per variant on VM101's card; needs Michael's go).
8. **Practice streams** (waiting on Michael's answers to Q2 to Q5; bring them one at a time).

Separate track, **scraper (6-P2)**: unchanged. Design only; brief REV6 must be corrected before any build.

Small items:
- Closing notes to Beta: 1b and unit W part 1 are done and committed (`689bc2b`). Benching and LL-7/LL-8 are still owed.
- The Beta relay reported BOUNDARY VIOLATION (exit 3) on the 1b round because `logs/netconsole_all_rigs.log` and `logs/netconsole_listener.log` changed during the run. Those are rig console logs. The relay should ignore them. On the unit W round it returned clean (exit 0).
- Carried over unchanged: `cluster_notify.sh` always exits 0; lead L-11 to `docs/LEADS.md`; pointer-swap fix in `miner/dataset_authority.py`; the LL-7 test's fixed tolerance; clean-up of worktrees and proof clones (four more proof folders this session: `_proof/1b_a85adb1`, `1b_a85adb1_logs`, `w1_8128dcb`, `w1_8128dcb_logs`).
- `CLAUDE.md` rule 8 asks for a `SESSION_CHANGELOG` in `docs/` each session. None was written this session; the handoff in the project documents is the record Michael asked for. Ask him if he wants both.

## 3. Where things are on VM101 (nothing here is in the repo unless stated)

| What | Path |
|---|---|
| 1b worktree (pre-landing copy) | `~/tfm_worktrees/1b_step6_nn` |
| 1b patches as typed in | `~/tfm_inbox/1b_20261126/` |
| 1b proof clone, script, logs | `~/tfm_worktrees/_proof/1b_a85adb1`, `1b_proof_run.sh`, `1b_a85adb1_logs/` |
| 1b review copies | `~/tfm_worktrees/_review/1b_20261126/` |
| Unit W part 1 worktree (holds the READY note with all three passes, and the part 2 proposal) | `~/.local/state/api-agents/worktrees/20261126-213336-build-w1` (`docs/drafts/unit_w/`) |
| Unit W proof clone, script, logs | `~/tfm_worktrees/_proof/w1_8128dcb`, `w1_proof_run.sh`, `w1_8128dcb_logs/` |
| Unit W review copies (`beta_r1.txt`, `ready_r3.txt`) | `~/tfm_worktrees/_review/w1_20261126/` |
| Agent briefs | `~/tfm_inbox/prompts_20261126/` (`build_w1.txt`, `fix_w1_r2.txt`, `fix_w1_r3.txt`) |

Working notes for the lead:
- VM101 is reached only through Chrome on device `337d9ee9-34bf-4c11-b6a3-c487c96374e1`, terminal at `http://127.0.0.1:7681`.
- To read a long file from VM101: copy it under `~/tfm_worktrees/_review/...` and open it through the existing file server at `http://127.0.0.1:7699/` in a second tab, read as page text. Close the tab after.
- To send a file to VM101: heredoc in the terminal with `stty -echo`, then check it.
- Never export `CUDA_VISIBLE_DEVICES=""` in the interactive shell; set it inside the command or script.
- Unseen-draw rule still applies: never print or repeat any draw value after 2026-02-26 midday.

## 4. Unit W part 2: what the next lead needs

- The switch and its place: plan `~/tfm_worktrees/_staging/ll78/PLAN_LAND_LL7_LL8_20261126.md` §6.3; the agent's proposal puts one call after `logger.info("Pipeline execution finished")` at the end of `run_pipeline`, inside a try/except, so the pipeline result never changes.
- The flag must record which model was flagged (`models_dir`, `checkpoint_sha256`). Today the runner explains whatever model is live when it is called. The call chain and what it would take are in the READY note, section "Change 2".
- The `watcher_policies.json` keys and their `switch_check.py` registration are separate edits.
- Both `agents/watcher_agent.py` and `agent_manifests/` are landed by Michael by hand.

## 5. Owner's words this session (verbatim; short form of what they decide)

- On Beta for 1b: "run a Beta round first, as we did for LL-7 and LL-8." / "yes- lets get beta view".
- When the lead offered two options without a recommendation: "not sure on 1 or 2 we need beta input if you dont know" / "if you as lead developer dont know what to do then we need another opinion" / "you need to be more forcefull in your positions". **Decides:** lead with what you will do and why; bring him only the choices that are his.
- On load while he games: "i think using the processor on vm101 is fine the issue is when trying to use bth 3080tis". **Decides:** processor work on VM101 is fine while he is on VM100; card runs wait for his go.
- On Beta for unit W part 1: "one round on beta part one".
- On the rigs: "can you please shutdown rig-6600 and rig-6600b? Do not turn off rig-6600c as im doing work on that rig".
- Card test for 1b: "ive stopped gaming . you may proceed witht he test with the card".
- After the 1b push went to one remote only: "pleasebe carefull on what you are posting-the last thing we need is a mess up."
- On the length of the chat: he asked whether the chat was becoming too crowded. Agreed course: finish unit W part 1 in that chat, then a fresh session.
- Landing yes for 1b: "proceed". Landing yes for unit W part 1: "Yes".

## 6. Mistakes this session (so they are not repeated)

1. **Push to one remote only.** The landing command the lead gave Michael for 1b pushed to `origin` only. He caught it; `public` was pushed two minutes later. Cause: the command was written from habit after the chat had been compacted, without re-reading `CLAUDE.md` rule 2. Fix: section 0 step 2; before every landing command run `git remote -v` and check both mains; the command pushes to both and prints both ids. Done that way for unit W.
2. The 1b plan said the older suites would run unchanged. Wrong: the vote harness test expected the old best-effort scoring and had to be updated. Michael was told at the time.
3. The lead predicted a boundary violation for the unit W relay. It did not happen.
4. `git checkout -- .` in the sandbox clone wiped uncommitted edits there. Restored from the patches; VM101 was never affected.

## 7. Rigs

- rig-6600 (192.168.3.121) and rig-6600b (192.168.3.155): clean `poweroff` at 21:16, outlets off at 21:17 on 26 Nov (`~/smart-plugs/bin/python ~/tuya-config/rigpower.py off <rig>`). The GPU power supplies are switched by hand.
- rig-6600c (192.168.3.163): ON at close, untouched, Michael was working on it.
- Zeus: ON. The Zeus outlet and the strip are never switched.
- No miner run this session. One card run: the 1b vote harness suite on VM101's card, 58 s, with Michael's go.

## 8. Credits

api-agent, all Opus, unit W part 1: build $5.27, second pass $2.14, third pass $3.87, total $11.28. After the third pass: $79.82 spent this month, $135.18 available, nothing running (26 Nov 23:22 PST).
