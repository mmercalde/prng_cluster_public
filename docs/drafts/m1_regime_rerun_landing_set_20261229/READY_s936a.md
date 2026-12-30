# READY s936a — third and last fix round on the regime rerun (Beta X-M1-REGIME-RERUN R1: Q1, Q2, Q3; small: Q4, Q5, Q6)

**Line count: 45 program lines more than the package (206 against 161). That is the limit exactly, not above it.**

Base: 413b925 (`git rev-parse --short=7 HEAD` = `413b925`, checked first). Code of the base is the code of `9691f25` (the commits between are documents).
Inputs: `cd ~/s936a_inputs && sha256sum -c --quiet SHA256SUMS_lead`: no output, exit 0 (all match). Package as Beta read it: `package_regime_rerun.diff`, sum `7e857d9178213ef8…`, applied clean on the worktree.
Package: `docs/drafts/m1_regime_rerun_r3_s936a/package_s936a.diff` on `413b925` (sum prefix `b441ad2512de54a5`). `git apply --check` is clean in a fresh `git archive HEAD` tree, and the applied files are byte-identical to the tree the tests ran in.
Delta alone: `docs/drafts/m1_regime_rerun_r3_s936a/delta_since_r1.diff`, from Beta's R1 package to this one (`git apply --check` clean on HEAD + R1 package).
Proof and scratch folders: `/tmp/s936a_work/` (test trees `t_base`, `t_pkg`, `t_new`, `t_fault`, `t_r1`, `t_check`, `t_r1check`, pytest folders `pt_*`, private git index and objects `git/`, logs `logs/`). All are removed at the end of this job (last section). Nothing else.
No commit, push, branch, stash, `git clone`, `git remote` or `git config`. No network, no ssh, no real dataset, pointer, draw, ledger or key file, no GPU, no real step. No read or command was refused.

## Prior record

**Searches run** (read only, in this worktree on `413b925`; scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`):
`grep -rlE 'X-M1-REGIME-RERUN'`, `'B236'`, `'B213'`, `'decision_lost'`, `'s929a|s936a'`, `'regime_not_copied|regime_not_started'`; `grep -n` of rows B161, B203, B213 in `docs/TODO_CONSOLIDATED.md`. Read in full: Beta's review, the order `s922a_body.md`, `READY_s929a.md`. Read by section: the request, `ATTACK_s927a.md`, the package diff.

**Documents found:** Beta's review `docs/exchange/from_beta/X-M1-REGIME-RERUN_R1_BETA_REVIEW.md` (Q1–Q6), our request `docs/exchange/to_beta/X-M1-REGIME-RERUN_R1_ALPHA_REVIEW_REQUEST_full_rerun_practice.md`, `docs/exchange/LEDGER.md` (the exchange line); rows B161 (`docs/TODO_CONSOLIDATED.md:562`), B203 (`:604`, OPEN), B213 (`:615`), B236 (in the to-do list); `READY_s929a.md` (limits and stops of the last round). `decision_lost` is in no document.

| Item | Label |
|---|---|
| Q1 a, Q1 b, Q2, Q3 | ALREADY RECORDED (Beta R1, LIVE objections), corrected here |
| Q4 (the B213 regression case as a test) | ALREADY RECORDED (Beta R1 Q4; READY s929a "Rows": "Not met: the R1 Q6 test of the public cycle path"), met here |
| Q5 (the off-mode context key) | ALREADY RECORDED (Beta R1 Q5), corrected here |
| Q6 (the words of limit 1) | ALREADY RECORDED (Beta R1 Q6; READY s929a GAP-4), words taken over below |
| The new stop `decision_lost` and the new refusals of Q2 | NEW (each is the smallest form of what Beta asked; see the table of stops) |
| The other places of the same three kinds | NEW as a list; none changes a ruling |

**Not searched:** the ruling files under `logs/` (git-ignored), the host, SER8, the Kamrui, the private repository, project files outside the repository, any practice run of the owner's, the map `MAP_s892a.md` (not among my inputs).

## What TFM can do with this that it cannot do with the R1 package

Nothing new is switched on. With the R1 package the approved practice rerun already runs. This round makes three of its failure roads safe:

- **A rerun killed in the middle of its swap is put back even when its `decision.json` is lost.** The yes (`approval.json` with the steps `[1..6]`) and the journal's `COPIES` line are enough to put the old files back. The decision is then made again from the cycle's own evidence and held against `pending.json` and the yes before the old model may seal `[6]`. If it cannot be made again the same way, the cycle stops for a person with the old files back. Before this, new survivors stayed live beside the old model.
- **A rerun whose copy lacks a file it must have made does not go live.** The check runs before the first rename, so the old model seals `[6]`. Before this, the missing file was dropped from the list without a word, and the new model went live beside the old window.
- **One yes gives one search, even when a record cannot be read.** An `approval.json` or `cycle.json` that is there but cannot be read is refused before anything is written or removed. An `approval.json` that is gone while the cycle's journal or seal boundary is there is refused too. Before this, the same command after a kill started a second search, or ended a sealed cycle as `step_failed`.
- **The rerun learns only on the settings the person said yes to.** `watcher_policies.json` is read once and held against the sum the yes was given on. Those same bytes are parsed and put into the copy.

**What turns it on:** the same as before. `loop_regime_search.mode` `replay` in the practice workspace's `watcher_policies.json` (it ships `off`), and one person's yes per rerun by `--approve-loop <cycle> --request-id <id>`. Outside practice nothing changed.

## The points one by one (line numbers are in the applied tree)

| # | What | Where | Test (red on the R1 package → green here) |
|---|---|---|---|
| Q1 a | An unsealed, interrupted rerun is recognised from the yes when the decision is gone: `rerun = … or (dec is None and ap["steps"] == [1..6])`. The old files are put back from the `COPIES` line (unchanged `_regime_close`). | `agents/watcher_loop.py:2438-2439` (`_reconcile_approval`), used at `:2445` (no cooldown for an undone rerun) and `:2459` | `test_q1_two_renames_a_kill_and_a_lost_decision` (`tests/test_practice_loop_item54.py:2773`). Beta's own way: the first two renames, a kill, `decision.json` removed, replay switched off, the practice runner again. Red: run answers 2 (`interrupted`) and the survivors NPZ differs from before. Green: the old model seals, every live file is as before, `decision.json` is back byte-for-byte as a dict, and the cycle is `COMPLETE`. |
| Q1 a | The decision is made again before another seal, by item 27's rules: `_replay_decision(check_policy=False)` from `c13_result.json`, then `_pending_unbound` (pending's digest of the decision, its own sum, the binding, origin and request id, and `_decision_binding`, which derives it a second time), then the yes's `request_sha256`. If it differs or cannot be made: `STOPPED decision_lost`, nothing sealed, records left as they are. `CYCLE_RECORD_UNREADABLE` is passed on, not swallowed. `_advance(run6_after_reject)` checks it once more (`_decision_refused`, unchanged). | `_regime_decision_again` `:2414-2435`; called at `:2462` (unsealed only) | `test_q1_a_lost_decision_that_differs_stops_with_the_old_files_back` (`:2797`): red (the survivors differ); green (old files back, one seal, `decision_lost`, `c13_result.json` kept, no `decision.json` written) |
| Q1 a | Partial seal still stops for a person; a sealed cycle with a lost decision still stops (`binding_mismatch`), as item 27 stops a seal without a whole decision | unchanged, `:2455-2457` (partial seal), `:2472-2473` (sealed, lost decision) | lane A g50, g54 (green) |
| Q1 b | The needed files are checked before the first rename; a missing one raises `ValueError` → `regime_not_copied` (the failed-rerun road: `A_FAILED`, `_regime_close(undo)`, `[6]` with the old model) | `_regime_back` `:3704-3709` | `test_q1_a_needed_file_missing_in_the_copy_is_a_failed_rerun[window, npz, scorer config, rows, model]` (`:2817`). Red on the R1 package for 4 of the 5: approve answers 0 and the new model goes live. `[survivors_with_scores.json]` was already caught there by a later read, so it is green before and after. |
| Q2 | Practice: `approval.json` / `cycle.json` there but unreadable or malformed → `CYCLE_RECORD_UNREADABLE` (existing `_record_refused` text: put it back or make it readable, then the same command) before anything is written or removed | `_unreadable_refused` `:2408-2412`; preamble `:4258`; `reconcile` `:2137` | `test_q2_the_same_command_after_a_kill_starts_no_second_search[search opened, two renames, record_cooldown]` (`:2843`), Beta's way: a kill, then one `OSError` on reading `approval.json`, first at the loop's own start and then at the same `--approve-loop`. The test counts calls of `Step1SearchLedger.open_search` after the kill, `CLONE` lines and ledger lines. Red: the retry answers 0 (two renames: a second search) or 1 (record_cooldown: `STOPPED step_failed` though sealed). Green: refused (2), naming the I/O error, no search started, no line added; then the ordinary start ends the cycle (unsealed: old model, `COMPLETE`; sealed: `COMPLETE_RECOVERED` with its own seal). |
| Q2 | Practice: `approval.json` absent, but `pre_seal.json` or the regime journal `swap-regime-<cycle>.jsonl` is there → refused ("it is missing, but the cycle's journal or seal boundary shows that this yes was used"), not counted as unused | preamble `:4259-4262` | `test_q2_…[approval lost]`: red (approve 0, second search), green (refused 2; once the person puts the file back, the ordinary start ends the cycle) |
| Q3 | `watcher_policies.json` is read once, held against `ctx["regime_policy"]["sha256"]`, and the same bytes are parsed and written into the copy (`write_bytes_atomic`); no second read. Differs or unreadable → exception → `regime_not_started`, the old model seals `[6]` | `_regime_clone` `:3660-3670` | `test_q3_policy_changed_after_the_yes[before the one read]` (`:2902`): valid policy without `retrain_histories` written just before the read. Red: approve 0. Green: `regime_not_started`, no step ran in a copy, old model seals. `[after the one read]` (written just after the copy is made, Beta's moment): red, because Step 5 learned from the cycle's full histories (`--lottery-data` outside the copy). Green: Step 5's `--lottery-data` lies in the copy (the held-back histories). |
| Q3 | A settled person/off configuration uses the full histories on purpose; unchanged | `:3671-3675` (unchanged logic) | `test_retrain_behind_a_rerun_is_compared` (green) |
| Q4 | B213's regression case through the public cycle, beside g30 and g31: two verified histories give 2 credits; with the third added, the same grade file adds 0; a fresh grade file adds only the 1 missing credit for the same record, the two first rows kept; again 0 | test only | `test_g32_b213_a_fresh_grade_file_adds_only_the_missing_credit` (`tests/test_b161_sealed_write_back.py:1096`). **It cannot be red.** The behaviour was already right, as Beta found, so it is green on the R1 package too (`logs/PKG_b161_g32.log`) and here. With it, **row B213 is met whole**: the warning (g30) and the missing-credit case (g32). |
| Q5 | Switch off: the saved context's `c13_interface` is the one of `9691f25` (two keys). `write_back` is kept only when the context has `regime_policy` | `_new_cycle` context `:2785-2786` | `test_q5_switch_off_context_has_no_write_back_key` (`:2936`): red (three keys), green. `test_practice_with_the_switch_off_grades_as_before` stays green. |
| Q6 | Limit 1 in Beta's words, below | READY | — |

**Changed existing tests (not new behaviour):**
- `test_rerun_with_a_damaged_policy_file_does_not_start` (`:2377`): the damage is now made at `_remove_clone`, just before the one read. Before, it was made after the copy was made. Since Q3, a damage after the read no longer reaches the rerun, and `[after the one read]` shows that. Without this change the test was red on NEW: approve answered 0. Seen in part r02, and the log was overwritten by its green rerun `logs/i54_new_r02b.log`.
- `tests/test_b140_loop_staged_name.py` (the inventory of every message site): the new sites are listed. `("_regime_decision_again", "self.out")`; two `ValueError`s caught in `run_steps` (`_regime_clone`, `_regime_back`); two `self._record_refused` raises (`_unreadable_refused`, `_approval_preamble`). Before the listing it was red on NEW (`test_7_every_site_is_listed`).

## Planted faults (two or more for each objection), each caught

| Fault | Planted in `agents/watcher_loop.py` | Caught by | Log |
|---|---|---|---|
| F1a | the rerun known only from the decision (`dec is None and ap.steps …` → `False`) | `test_q1_two_renames_a_kill_and_a_lost_decision` | `logs/fault_F1a_*.log` |
| F1b | the package's silent filter back (`need` filtered by `is_file`, `gone = []`) | `test_q1_a_needed_file_missing…[window]` | `logs/fault_F1b_*.log` |
| F1c | the rebuilt decision not held against `pending.json` | `test_q1_a_lost_decision_that_differs…` | `logs/fault_F1c_*.log` |
| F2a | an unreadable record counts as none (`_unreadable_refused` does nothing) | `test_q2_…[search opened, two renames, record_cooldown]` (3 of 4) | `logs/fault_F2a_*.log` |
| F2b | an absent yes not compared with the journal and the seal boundary | `test_q2_…[approval lost]` | `logs/fault_F2b_*.log` |
| F3a | no sum check of the policy bytes | `test_q3_…[before the one read]` | `logs/fault_F3a_*.log` |
| F3b | the policy read a second time in the clone step | `test_q3_…[after the one read]` | `logs/fault_F3b_*.log` |

The script that plants them is `logs/faults_s936a.py`.

## Q1 b: which files are needed and which may be absent

| File (in the copy) | Needed? | Written by | Read by |
|---|---|---|---|
| `bidirectional_survivors_binary.npz` (`full_scoring.json` `default_params.survivors`) | needed | Step 1's run (`agent_manifests/window_optimizer.json` Step 1; `convert_survivors_to_binary.py`) | Step 3 (`agent_manifests/full_scoring.json:118`, its `survivors` argument) |
| `optimal_scorer_config.json` (`default_params.config`) | needed | Step 2, `run_scorer_meta_optimizer.sh:602-607` (off) or `write_config_and_pin` (pin) | Step 3 (`full_scoring.json` `config`), Step 5's `step2_config` (`agents/watcher_loop.py` `run_steps`, `step2_apply on`) |
| `optimal_window_config.json` | needed | Step 1, `window_optimizer_bayesian.py:1703-1706`, `finalize_incremental_output` `:1787-1819` | Step 6, `prediction_generator.py:245-250` (upstream identity) |
| `prng_analysis.db` | needed | copied into the copy by `_regime_clone`; Step 1 writes its trials; `open_search` | Step 1's ledger, Chapter 13's write-back (`chapter_13_orchestrator.py:414-420`) |
| `survivors_with_scores.json` | needed | Step 3 | Step 5, Step 6 |
| `models/reinforcement/<model>` and `best_model.meta.json` | needed (the record is read by `_names`, which raises if it is missing) | Step 5 | Step 6; `checkpoint_from_step5` |
| `optimal_scorer_config.pin.json` | **may be absent** | only in pin mode, `run_scorer_meta_optimizer.sh:481-484, 609-613` (`write_config_and_pin`) | Step 5 with `step2_apply on` (`meta_prediction_optimizer_anti_overfit.py:4754-4773`), which then fails in the copy before this check; `agents/retrain_check.py:626` |
| `survivors_with_scores.step2_binding.json` | **may be absent** (unchanged: item 26's `_names` leaves it out when it is not there, `agents/retrain_check.py:505-516`) | Step 3 with `step2_apply on` | the retrain check |

## Every new stop or refusal, with who meets it

| # | Where | Who meets it | What |
|---|---|---|---|
| N1 | `_approval_preamble :4258`, `reconcile :2137` | a person's same command, or the loop's own start, in a **practice** workspace whose `approval.json` or `cycle.json` is there but cannot be read | `CYCLE_RECORD_UNREADABLE` with the file and the error. Nothing written or removed. Put it back or make it readable, then the same command. |
| N2 | `_approval_preamble :4259-4262` | a person's `--approve-loop` / `--reject-loop` in practice whose `approval.json` is gone while `pre_seal.json` or `swap-regime-<cycle>.jsonl` is there | `CYCLE_RECORD_UNREADABLE` ("it is missing, but the cycle's journal or seal boundary shows that this yes was used"). Nothing written. |
| N3 | `_reconcile_approval :2462` → `_regime_decision_again` | the next start after a practice rerun was killed or failed unsealed with its `decision.json` lost, when the decision cannot be made again bound to `pending.json` and the yes | old files put back, then `STOPPED decision_lost` with the binding's detail; nothing sealed; records left |
| N4 | `_regime_clone :3660-3662` | a person's yes to a practice rerun when `watcher_policies.json` changed or cannot be read after the yes | `regime_not_started` (existing road S1): `A_FAILED`, `[6]` with the old model |
| N5 | `_regime_back :3705-3707` | a practice rerun whose copy lacks a needed file | `regime_not_copied` (existing road S2): `A_FAILED`, `[6]` with the old model |

Outside practice nothing new is met: N1 and N2 are under `self.practice_request`, N3 is under `rerun` (practice only), and N4 and N5 are on the rerun road, which outside practice is refused `REGIME_DISPATCH_UNAVAILABLE` as before. Lane A (40/40) and `test_loop_real_mode` (83) are green. Item 27's rules outside practice are unchanged.

## The same three kinds elsewhere in the package's own lines (looked for; listed)

| Kind | Place | What it does | Corrected? |
|---|---|---|---|
| read failure as "nothing there" | `_regime_close`: `read_jsonl(journal)` | A missing journal means no `COPIES` line, so nothing is put back. That is right, because `COPIES` is written before any copy beside (GAP-1). A journal that cannot be read raises (not swallowed). A torn last line is skipped, and a torn `COPIES` line means no copy beside was made. | no, nothing to correct |
| filter that drops a missing file | `_regime_clone`: `for path in [manifests…, prng_analysis.db]: if path.is_file()` | If the live workspace has no `prng_analysis.db`, the copy starts without one, `open_search` makes one, and N5 then needs the copy's database. It cannot go live half-made. | no (the copy starting empty is decided, point 3) |
| filter that drops a missing file | `_names` drops the binding when absent | item 26's own function; the binding is optional (table above) | no (not to be changed) |
| value read again after the yes | `_regime_clone`: `read_json(decision.json)[0]["regime_search"]` for `opened_by_ref` | The decision is bound by its digest in the preamble. If it is lost or changed between the preamble and here, the rerun either fails (`TypeError` → `regime_not_started`) or opens its search with the changed `opened_by_ref`. | **no: the line budget is used up (45 of 45).** The fix: hand `dec` from `approve` to `run_steps`, about 3 lines. |
| value read again after the yes | `_regime_back`: `read_json(<live>/agent_manifests/full_scoring.json)` | The names are read from the live manifest at the end. The copy holds the manifest copied at the start. A change between the two would pick other names, which then fail N5 or go live under the changed names. | **no: line budget.** The fix: read `clone / "agent_manifests/full_scoring.json"`, 1 line. |

## Limits (stated plainly)

- **Limit 1, in Beta's words (Q6, conditional on Q3, which is now closed):** keep the exposure warning. Only Steps 3 and 5 get the shortened paths (`agents/watcher_loop.py` `run_steps`, `held`). The later check's overlapping draws may favour settings selected with those draws. The direction and size are unmeasured. The 75-hit floor at k=300 applies to the **later challenger**. There is also a relative comparison at k=100 (`watcher_policies.json:61–69`, `agents/retrain_swap.py:403–414`). Report the actual overlap, and compare paired reruns with and without that exposure on identical targets. Separately, measure subsequent untouched sealed hit rates against k/1000. This is a proposed measurement only.
- **Q3 qualification (Beta):** the held-back histories are used only with WATCHER as approver and `retrain_histories.mode` `on`. A settled person/off configuration (the shipped defaults, `watcher_policies.json:17–20, 229–232`) uses the full histories on purpose.
- **L-Q1-sealed:** a **sealed** rerun cycle whose `decision.json` is lost still stops (`binding_mismatch`), as item 27 stops a seal without a whole decision. Its old files beside are removed by `_regime_close(undo=False)` before that stop, because the new model sealed and the live files are its own.
- **L-Q1-rebuild:** the decision is made again with `check_policy=False`, as `_decision_binding` does. A hold that was true only at the moment of the first decision cannot be checked again. Only a decision that proposed the rerun can stand behind a yes.
- **L-Q2-real:** N1 and N2 apply in practice only. The same kind of read in the real stream's approval preamble (an unreadable `approval.json` treated as none) is not changed, because item 27's rules outside practice are not to be changed. Outside practice a full rerun is refused anyway; a `[3,5,6]` fixture approval there keeps today's behaviour.
- **L-Q2-before-start:** a kill after `approval.json` (RUNNING) is written but before `_regime_clone` writes its first journal line leaves no evidence that the yes was used. An absent or unreadable approval is then refused (N1); a lost one with no journal counts as unused. No search had been opened then, so one yes still gives one search.
- From s929a, still true: GAP-4 (Steps 1, 2 and 4 see the held-back draws), NIT-2, NIT-3, NIT-4, NIT-6, L-WAL, L-NIT5, L-fold; B203 stays OPEN; actual end-to-end attribution is UNAVAILABLE (the integration test injects the generation field).

## Rows

- **B213: met whole.** g30 (the warning) and g32 (the missing credit through the public cycle).
- **B214: met** (g31, unchanged).
- **B203: OPEN** (unchanged).

## Program lines by file (comments and blank lines not counted; tests not counted)

| File | Added vs base | Removed vs base | R1 package | This round (delta) |
|---|---|---|---|---|
| `agents/watcher_loop.py` | 191 | 15 | 146 / 12 | +56 / −11 (net +45 added, from 146 to 191) |
| `chapter_13_orchestrator.py` | 14 | 4 | 14 / 4 | 0 |
| `scripts/practice/run_practice_loop.py` | 1 | 1 | 1 / 1 | 0 |
| **Total** | **206** | **20** | **161** / 17 | **+45 added lines** |

Counted the same way the package's 161 is counted (docstring lines included). Tests: `tests/test_practice_loop_item54.py` +760 −1 vs base (numstat) (this round: 13 new cases in 6 functions, 1 changed case), `tests/test_b161_sealed_write_back.py` +72 (numstat; this round: g32), `tests/test_b140_loop_staged_name.py` +6 −1 vs base (numstat) (this round: the listing). No new test file.

## Test runs (one at a time, foreground; NEW tree `/tmp/s936a_work/t_new` = `git archive HEAD` + this package)

Each run used `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES= PATH=~/venvs/torch/bin:$PATH PYTHONPATH=.:tests:/tmp/s936a_work/guard`, under `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0` and `timeout 530`. `guard/sitecustomize.py` turns any start of `cluster_notify*` or `api.telegram.org` into `true` and writes it down. It was never triggered (no `notify_blocked.txt`), so no Telegram text was sent. Peak memory was at most 770 MB (b161). Nothing was killed for memory. Git checkout for the trees: a `.git` file pointing at this worktree's gitdir, with a private index and object folder under `/tmp/s936a_work/git`, as in `gitenv15.sh`.

| File | Result | Log |
|---|---|---|
| `test_practice_loop_item54` whole, 110 cases in 10 parts | 110 passed (r02 after the damaged-policy test was moved, see above) | `logs/i54_new_p00..p02.log`, `i54_new_r00..r06.log` (`r02b`) |
| `test_b161_sealed_write_back` | 60 passed | `logs/b161_new.log` |
| `test_watcher_loop_lane_a` (script form) | 40 passed, 0 failed | `logs/lane_new.log` |
| `test_b140_loop_staged_name` | 38 passed, 151 subtests (after the listing) | `logs/b140_new.log` |
| `test_retrain_histories` | 257 passed | `logs/rh_new.log` |
| `test_loop_real_cycle`, 168 cases in 4 parts | 168 passed | `logs/lrc_new_p00..p03.log` |
| `test_loop_real_mode` | 83 passed | `logs/lrm_new.log` |
| `test_practice_random_control` | 34 passed | `logs/rc_new.log` |
| `test_loop_attribution` | 1 passed | `logs/attr_new.log` |
| `test_practice_streams` | 33 passed | `logs/streams_new.log` |
| `test_b179_no_final_before_target` | 13 passed | `logs/b179_new.log` |
| Red on the R1 package (tree `t_pkg`, with the new tests) | 12 failed, 1 passed (`[survivors_with_scores.json]`); Q2 again after its last change: 4 failed | `logs/RED_pkg_new_tests.log`, `logs/RED_pkg_q2.log` |

No red is left on NEW, so no comparison with a tree without the package was needed.

**Path check before every run:** each file was grepped for `/home/michael`, `distributed_prng_analysis`, and dataset, pointer, ledger and seal names. Every hit was one of three things: inside a folder the test makes itself (`tmp_path`, `WORK`, `REPO` = the test tree), a made-up name, or a comment (lane A `:1578`, `:1793`). All of them ran.

**Two of my commands went over the tool's 10-minute limit and were moved to the background by the harness.** The first was the planted-fault loop: a selector bug made it run the whole file. The second was a loop of three item54 parts. Each time I stopped my own processes by their numbers. Their partial logs were deleted, and the affected work was rerun in the foreground, one part per command. Nothing else ran in the background.

## What was not run

The forbidden list (not touched). The full proof list. Any real step, search, training, card or rig. `test_retrain_swap` and `test_sequence_alignment_s909a` were not in this round's list (no function of theirs changed in this round).

## Each point: done or not

| Point | Done? |
|---|---|
| Q1 a (recovery with a lost decision; rebuilt and checked before another seal; partial seal stops; evidence left with a plain reason) | done |
| Q1 b (needed files checked before the first rename; which may be absent, with writer and reader) | done |
| Q2 (unreadable approval or terminal record refused; absent one compared with journal and seal; Beta's second probe; counts of search starts and ledger lines) | done |
| Q3 (one read, held against the approved sum, those bytes parsed and copied; person/off unchanged) | done |
| Q5 (`write_back` only with the switch on) | done |
| Q4 (B213 regression test beside g30 and g31; B213 met whole) | done (cannot be red; stated) |
| Q6 (limit 1 in Beta's words) | done |
| Same three kinds elsewhere, listed | done; two "read again" places **not corrected** (line budget at 45/45), stated with their fix |
| Each red before and green after; two planted faults per objection | done (7 faults, all caught) |
| The test list, one file at a time | done, all green |
| `package_s936a.diff`, `delta_since_r1.diff`, READY, logs, `SHA256SUMS` | done |
| Scratch removed | done (see below) |

## Removal at the end

`/tmp/s936a_work` (my own folder, by its full name) is removed after the logs are copied here. The scratch folder is not git-tracked, and this worktree holds only the package and this folder.
