# READY s949a: the fourth fix round on the regime rerun (Beta X-M1-REGIME-RERUN R2: Q1, Q3, the damaged records, Q2 words, Q4 words)

**Line count: 28 program lines more than the package (counted as added minus removed, comments and blank lines not counted, tests not counted). That is under the limit of 30.** Counted only as added lines it is 46 added and 18 removed. 18 of the added lines replace package lines (`dec is None` becomes `not dec`, and `read_json` becomes `self._cycle_read`).

Base: `3d4189e` (`git rev-parse --short=7 HEAD`, checked first; full `3d4189e` of main). Its code is the code of `9691f25` (the commits between are documents).
Inputs: `cd ~/s949a_inputs && sha256sum -c --quiet SHA256SUMS_lead` gave no output and exit 0, so every file matches. The package as Beta read it, `package_regime_rerun.diff`, has sum `7c68accb8b0964c21eae805658d702bdb5d3f5f950ea6843ce414813a42a2b9c`. It applied cleanly on the worktree.
Package: `docs/drafts/m1_regime_rerun_r4_s949a/package_s949a.diff` on `3d4189e`, sum `f577f9ba0b89ab90263db67d50a096f08a6de3a319cbae99a772bc7c8358ae31`. `git apply --check` is clean in a fresh `git archive HEAD` tree. The applied files are byte-identical to the worktree and to the NEW test tree.
Delta alone: `docs/drafts/m1_regime_rerun_r4_s949a/delta_since_r2.diff`, from Beta's R2 package to this one, sum `7d4ba888d811e4dead2577266f891716f96e4e37b70618124e649f3e4f790eda`. `git apply --check` is clean on HEAD plus the R2 package, and the result is byte-identical.
Proof and scratch folders: `/tmp/s949a_work/`. It holds the trees `t_base` (HEAD), `t_pkg` (HEAD, the R2 package and the new test files), `t_new` (HEAD and this package), `t_d` and `t_check` (the apply checks) and `t_fault` (planted faults, one at a time). It also holds the private git index and object folders `git_*` (in the style of `gitenv15.sh`), `guard/`, `logs/` and the id lists. All of it is removed at the end of this job. Pytest's own folders under `/tmp/pytest-of-michael/` are left to pytest's own clean-up, because I cannot tell mine from another session's by full name.
I made no commit, push, branch or stash, and ran no `git clone`, `git remote` or `git config`. There was no network and no ssh. I read no real dataset, pointer, draw, ledger or key file. No GPU was used and no real step ran. **No read or command was refused or blocked.**

## Prior record

**Searches run.** All were read-only, in this worktree on `3d4189e`. The scope was `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. Each pattern ran with `grep -rlE`: `X-M1-REGIME-RERUN`, `B236`, `regime_histories`, `verify_histories`, `CONTEXT_UNREADABLE`, `no context`, `swap-regime`, `s949a`, `UnboundLocalError`. I read these in full: Beta's R2 review, our R2 request, READY s936a and the order s922a. I read these by section: ATTACK s942a (prior record, findings, what was found right), READY s929a (prior record, switch and off lines), `docs/drafts/m1_item27_landing_set_s858a/records/READY_i27_s819a.md:176-183` (limits 37 to 41) and `ATTACK_l146a.md:27-31` (G1 to G5).

**Documents found:**
- Beta's review `docs/exchange/from_beta/X-M1-REGIME-RERUN_R2_BETA_REVIEW.md` (Q1 to Q4, finding 1) and our request `docs/exchange/to_beta/X-M1-REGIME-RERUN_R2_ALPHA_REVIEW_REQUEST_recovery_and_one_yes.md`.
- `docs/exchange/DEFERRED.md:86`: Q2 is THEORETICAL and holds nothing.
- `docs/exchange/LEDGER.md` (the exchange lines).
- `docs/TODO_CONSOLIDATED.md:35`: item 27 landed and B236 is new. Rows B161, B203 (OPEN), B213 and B214 are cited by the request.
- Limit 39 and G3 of item 27, in the two records named above.
- `verify_histories` is recorded for the one-dataset builder (`docs/exchange/to_beta/X-ONE-DATASET_R1_…`, `…_R2_ALPHA_REPLY_…`) and in Gemini's item 59 reviews. Nothing about the rerun.
- `regime_histories`, `swap-regime` and `s949a` are in no document.

| Item | Label |
|---|---|
| Q1: a read error on `context.json` (and `pending.json`) in practice; a context gone beside a yes | ALREADY RECORDED as a limit (item 27 limit 39, `READY_i27_s819a.md:179`; Beta R2 Q1, LIVE). Corrected here in practice. |
| Q3: Step 1 writes over the shortened histories | ALREADY RECORDED (Beta R2 Q3, LIVE). Corrected here. |
| The three damaged records (`{}` decision, lost journal, decision and audit lost) | ALREADY RECORDED (Beta R2, Q1 probes). Corrected here. |
| Q2: the waiting words name the missing record | ALREADY RECORDED (Beta R2 Q2; `DEFERRED.md:86`). Words only. |
| Q4 and finding 1: narrow "off is unchanged"; carry limit 39 and G3 | ALREADY RECORDED (Beta R2 Q4 and finding 1; ATTACK s942a; G3 in `ATTACK_l146a.md:29`). Done in this page. |
| The new stop `regime_histories_changed`, and the refusals by name for the context and for the journal | NEW, the smallest form of what Beta asked. None changes a ruling. |
| The practice runner's own `cycle_for` read of `context.json` (below) | NEW as a statement. Not changed. |

**CHANGES A RULING:** none.
**Not searched:** the ruling files under `logs/` (git-ignored), the host, SER8, the Kamrui, the private repository, project files outside the repository, any practice run of the owner's, and the map `MAP_s892a.md` (not among my inputs).

## What TFM can do with this that it cannot do with the R2 package

Nothing new is switched on. The approved practice rerun runs already with the R2 package. This round closes Beta's two LIVE failures and three damaged-record roads:

- **A rerun's Steps 3 and 5 learn from the held-back cut even though the real Step 1 writes its own full split.** The shortened histories now lie in `regime_histories/` inside the copy. Steps 3 and 5 point there. `utils/dataset_histories.verify_histories` is asked right before Step 3 and right before Step 5, as item 26 does it. In Beta's probe with the true Step 1 writes, the next three retrains were refused ("has seen 298 … 296 … 292"). Now they are compared.
- **A cycle record that is there but cannot be read no longer ends a practice cycle as "no context" or "binding_mismatch".** The loop refuses before it writes anything, and the next clean start puts every file back and seals once. A context that is gone or is no JSON, beside a yes or the swap's journal, is refused by name. It is not abandoned.
- **Three damaged records are handled:**
  - An empty `decision.json` is treated as a lost one.
  - A swap journal lost after the renames is refused by name. It is no longer reported as "put back".
  - A lost decision together with its audit now ends `STOPPED decision_lost` with the old files back. It no longer crashes on `UnboundLocalError`.

**What turns it on:** the same as before. Set `loop_regime_search.mode` to `replay` in the practice workspace's `watcher_policies.json` (it ships `off`), and give one person's yes per rerun with `--approve-loop <cycle> --request-id <id>`.
**What still forbids "on" outside controlled synthetic practice:** B203 is OPEN, and B161's write-back waits on it (`docs/TODO_CONSOLIDATED.md:604`). The real `_make_clone` and the real Steps 1 to 5 have never run in a rerun. The owner's yes covers controlled synthetic practice development only ("No new substantive search or alteration of the current practice experiment is authorized").

## The points one by one (line numbers are in the applied tree, `agents/watcher_loop.py` unless named)

### 1. Q3, the history of a rerun. Done.
- **Red first.** The Step 1 stand-in of `rerun()` now writes `train_history.json` and `holdout_history.json` in the folder it runs in, as the real Step 1 does: Step 1's own split of the whole dataset (`utils/dataset_histories.split_history`, which calls `window_optimizer.step1_holdout_split_point`) and Step 1's bytes (`encode_history`, `json.dumps(…, indent=2)`). See `tests/test_practice_loop_item54.py:2236-2241`, and compare `window_optimizer.py:1373-1404`. On the R2 package, `test_r2_q3_step1_writes_its_split_and_three_retrains_are_compared` is red with Beta's numbers: "the live model was made with the first 1508 draws … it has seen 292 of them" (`logs/red_pkg_q3.log`). Before that I ran it with 7 draws, as Beta did. It gave three refusals on the package and one comparison on NEW, because a compared retrain is followed by the pause of 2 draws and a refused one is not. The test therefore plays 11 draws.
- **Correction.** In `_regime_clone`, `:3707-3712`, the cut is built in `clone / "regime_histories"`. The three paths `train_history`, `holdout_history` and `lottery_data` point there. A check `cut = verify_histories(hist, frozen.sha256, leave_out_last=left)` is handed back with them. In `run_steps`, `:3636-3638`, the check runs right before Step 3 and right before Step 5, after the paths are set, as in `agents/retrain_check.py:618-621`. If it fails, `return False, step, "regime_histories_changed"`. That is the road of a failed rerun: `A_FAILED`, then `_regime_close(undo)` puts the old files back, then `[6]` with the old model and one seal.
- **Tests, red on the package and green here:**
  - `test_r2_q3_step1_writes_its_split_and_three_retrains_are_compared` (`:3141`). Three retrains compared, none refused for overlap. Steps 3 and 5 of the copy read `--train-history`, `--lottery-data` and `--holdout-history` from `regime_histories/`. The rerun's model record has a holdout of fewer than 300 draws. The first retrain compared the rerun's model.
  - `test_r2_q3_histories_changed_in_the_copy_is_a_failed_rerun[3, 5]` (`:3171`). A changed cut file before Step 3 or before Step 5 gives `{"step": n, "rc": "regime_histories_changed"}`. The step does not run, the live files are as before, the old model seals once and the cycle ends `COMPLETE`.
- **Who opens the two files by their bare names in the copy.** Read in the code, not run with the real programs:

| Step | Program | What it reads now | Right? |
|---|---|---|---|
| 1 | `window_optimizer.py:1400-1404` | It writes both, its full split of the dataset, in the copy's top folder. It does not read them. | Yes. **Stated limit: Step 1 sees all draws.** |
| 2 | `run_scorer_meta_optimizer.sh:194-195` (WATCHER runs this shell for Step 2, `agents/watcher_agent.py:512`) | The bare names in the copy, so Step 1's full split, the held-back draws included | **Stated limit: Step 2 sees all draws.** Unchanged, as ordered. |
| 3 | `generate_full_scoring_jobs.py:26-27,85-86` with `--train-history`/`--holdout-history` from the params | `regime_histories/` (the test shows it) | Yes |
| 4 | `adaptive_meta_optimizer.py` `--lottery-data` from the params (`agent_manifests/ml_meta.json:27`) | The cycle's pinned `train_history.json` in the cycle folder (`_params`, `:3205-3206`). It is not a bare name in the copy. The train part is the same with or without the cut (`leave_out_last` only shortens the holdout, `utils/dataset_histories.py:58-63`). | Yes, it holds no held-back draw. Step 4 still reads the copy's Step 1 and Step 2 outputs, which saw all draws (limit 1). |
| 5 | `meta_prediction_optimizer_anti_overfit.py` `--lottery-data` and `--holdout-history` (the default `holdout_history.json` at `:4874` is not used, because the path is passed) | `regime_histories/` (the test shows it) | Yes |

- **Stand-ins of these tests that leave out a file the real step writes into the copy.** Named from the manifests' `outputs`; none of these is taken back by `_regime_back`:
  - Step 1 (stand-in in `rerun()`): `bidirectional_survivors.json` (s942a NIT-4, recorded). Also the real `optimal_window_config.json` carries the history sums, which the stand-in's window file does not.
  - Step 2 (stand-in in `rerun()`): `scorer_meta_results.json` and its Optuna study.
  - Step 3 (stand-in in `played()`): `scoring_statistics.json`.
  - Step 4 (stand-in in `rerun()`, which writes nothing): `reinforcement_engine_config.json` and `optimization_results/meta_optimization_results.json`. In a real rerun, Step 5 in the copy would find Step 4's `reinforcement_engine_config.json` there. That file is not taken back, so the live folder keeps its own.
  - Step 5 (stand-in in `played()`): the stand-in writes the model, its record and the four families' reports. The other files of the real Step 5 were not checked.

### 2. Q1, a record of the cycle that is there and cannot be read. Done.
- **Red first:** `test_r2_q1_one_read_error_after_two_renames[context.json]`, Beta's way. A kill after the first two renames, then one `OSError` on `context.json`, read by the loop. On the package the output says `ABANDONED_BEFORE_GRADE no context` and the next cycle says `STOPPED practice_release_unsettled` (`logs/red_pkg_r2.log`).
- **Correction, in one place.** `_cycle_read` (`:2412-2425`) is `read_json` for a cycle record. In practice (and not in real mode), an error of the READING raises the existing `_record_refused` (`CYCLE_RECORD_UNREADABLE`) before anything is written. Text that is no JSON returns `(None, "malformed: …")`, as `read_json` does on main. `_context_of` (`:2215-2221`) reads with it. When the context is then absent or no JSON in practice and `approval.json` or `swap-regime-<cycle>.jsonl` lies in the cycle, `_context_of` refuses by name ("it is missing, but approval.json or the swap's journal shows that this cycle's yes was used"). The cycle is not ended. Every caller of `_context_of` gets this: `reconcile :2131`, the loop's resume `:4177`, and the real-mode `_backlog_open :3045`, which is not reached in practice. Real mode is not changed. `_cycle_read` hands it to `read_json`, and `_context_of`'s real branch is untouched.
- **Tests:**
  - `test_r2_q1_one_read_error_after_two_renames[context.json, approval.json, decision.json]` (`:3070`). The fault hits a read made inside the loop's restart rule (`_fail_once(…, in_the_loop=True)`). The start is refused (2) with the I/O error, every live file has the sum it had after the kill, there is no `cycle.json` and there is one seal. The next clean start brings every file back, so the files at the old model's seal have the sums of before. The old model seals once and the cycle ends `COMPLETE`. `[approval.json]` and `[decision.json]` were green on the package already, because the package refuses them there. **`cycle.json` is not in this test:** a cycle killed in the middle of the swap has no `cycle.json`, so there is nothing to fail on reading. An unreadable `cycle.json` is refused by `reconcile :2116-2128` (main and package), and its read error at the person's command by the preamble (`:4299`; package test `test_q2_…`). An earlier cycle's `cycle.json` is covered by `test_one_read_error_while_the_decision_is_made_again[earlier cycle.json]` (package).
  - `test_r2_q1_context_gone_beside_a_yes_is_refused_by_name[missing, not json]` (`:3098`). Red on the package ("no context"). Green: refused (2), naming `context.json`. Once it is put back, every file comes back and there is one seal.
  - `test_r2_q1_pending_read_error_while_waiting_is_refused` (`:3124`). A waiting day, with a read error on `pending.json` in the practice runner and again in the loop's restart rule. Red on the package: `cycle.json` was written, `STOPPED binding_mismatch` for good. Green: refused and nothing written. Then the yes and the seal.
- **Every `read_json` on these roads whose error was dropped** (practice; the switch does not matter):

| Line | Record | A read error did (R2 package) | Now |
|---|---|---|---|
| `last_handing :2102` | an earlier `cycle.json` | `(None, True)`, so `pin` refuses `NO_HANDING_CYCLE` and nothing is written | unchanged (already a refusal) |
| `reconcile :2116` | `cycle.json` | refused `CYCLE_RECORD_UNREADABLE` | unchanged |
| `reconcile :2131` → `_context_of :2215` | `context.json` | the context taken as none: `ABANDONED_BEFORE_GRADE no context` was written | **refused before anything is written** |
| `reconcile :2135` | `decision.json` | refused (`_read_or_refuse`) | unchanged |
| `reconcile :2136` | `approval.json` | refused (package, `_unreadable_refused`) | unchanged |
| `reconcile :2140` | `pending.json` | `_pending_unbound(None)`, so `STOPPED binding_mismatch` was written for good | **refused**. Text that is no JSON stays as on main (binding_mismatch). |
| `_reconcile_seal :2304`, `_reconcile_approval :2459` | `pre_seal.json` | refused (`_read_or_refuse`) | unchanged |
| `_seal_without_decision :2338` | `pre_seal.json` | `ValueError`, then refused | unchanged |
| `_regime_decision_again :2435` | `pending.json` | refused (package) | unchanged |
| `_regime_decision_again :2437` | `c13_result.json` | refused (`_c13_or_refuse`) | unchanged |
| `:2489`, `_regime_close :3769` | the swap's journal (`read_jsonl`) | an `OSError` is raised, not dropped. A torn line is skipped. | unchanged; a lost journal: point 3 |
| `_terminal :2561` | `grade_check.json` | the terminal record was written without `due_grade` | **refused before the terminal record** |
| `_way_back :2623` | `cycle.json` | words of an advice only, just after the same file was read whole at `:2116` | unchanged (nothing written from it) |
| `_regime_clone :3713` | `decision.json` | `TypeError`, then `regime_not_started`. No search was opened; the old model seals `[6]` once. | unchanged. It is not dropped and ends on the failed-rerun road. Recorded in s936a, "read again after the yes". |
| `readback :4083` | `pre_seal.json` | `seal_class` without the boundary, which can give a terminal record | **refused** |
| `_approval_preamble :4310-4312` | `context.json`, `decision.json`, `pending.json` | `NOT_WAITING_APPROVAL`; nothing is written | unchanged (already a refusal) |
| not widened: `readback :4111` (the workspace's checkpoint), `run_steps :3626,:3657`, `_regime_back :3738` (manifest and model record), `_watcher_retrain :3792` (item 26's road), `_advance :4283` (the approval's state in the COMPLETE record, off the named roads) | — | as on the package | unchanged |

- **The practice runner's own reads** (`scripts/practice/run_practice_loop.py:420`, `cycle_for`) take an unreadable `context.json` as "not this cycle" and then start the loop, which reads again and now refuses. I saw this in my first run of the test. The fault was spent in the runner, and the loop then recovered rightly with whole files. Not changed: the runner ends nothing on that read.

### 3. The damaged records. Done.
- **An empty decision `{}`** (`:2461`, `:2484`): `rerun = … or (not dec and ap["steps"] == [1..6])`, and `if not dec and self._regime_decision_again(…)`. The yes with Steps 1 to 6 marks the rerun. The empty decision is lost, made again, bound to `pending.json` and the yes, and written over the `{}`.
  - Test `test_r2_3a_an_empty_decision_is_a_lost_one` (`:3201`). Red on the package: `(2, 2)`, `STOPPED interrupted`. Green: every file has its sum of before at the seal, the old model seals once, `decision.json` equals the first decision, and the cycle is `COMPLETE`.
- **A swap journal lost after the renames** (`_regime_close :3769-3775`). On the undo road, when old files lie beside the live ones (`.<name>.before` in the top folder or in `models/*/`) and the journal has no `COPIES` line, the call is refused by name through `_record_refused`, naming the journal: "it has no COPIES line, but … lie beside the live files; nothing was put back". No `PUT_BACK` line is written.
  - Test `test_r2_3b_journal_lost_after_the_renames_is_refused` (`:3221`). Red on the package: exit 0, reported as put back. Green: refused (2), the journal named, the files as after the kill, no `cycle.json`. Once the person puts the journal back, every file comes back and there is one seal.
- **Decision and audit both lost** (`:2437`): `dec` is set to `None` before the `try`.
  - Test `test_r2_3c_decision_and_audit_lost` (`:3250`). Red on the package: `UnboundLocalError: local variable 'dec' referenced before assignment`. Green: the run answers 2, the old files are back (each by its sum), there is one seal, and `cycle.json` is `decision_lost`.

### 4. Q2, the waiting words. Done.
`scripts/practice/run_practice_loop.py:463-465`: when `approval.json` is missing and `pre_seal.json` or `swap-regime-<cycle>.jsonl` is there, the waiting line adds "; approval.json is missing, but … show that this yes was used: put it back". There is no new rule. The runner still waits and answers 0, and `--approve-loop` refuses as in the package.
- Test `test_r2_q2_waiting_text_names_the_missing_approval` (`:3266`): red on the package, green here.

### 5. Q4 and finding 1, the words. Done (this page).
**"Off is unchanged" holds only as narrowed here.** Outside practice nothing in this round differs from main: every new line is under `self.practice_request` (with `real_of(self.ws) is None`), or on the rerun road, which outside practice is refused `REGIME_DISPATCH_UNAVAILABLE`. Lane A 40 of 40 and `test_loop_real_mode` 83 passed.

**In ordinary practice, with the switch off, these cases differ from main.** The owner has been told. Each one refuses, and none writes:
1. (package) An `approval.json` or `cycle.json` that is there and cannot be read or is malformed.
2. (package) An `approval.json` that is missing, beside `pre_seal.json` or the swap's journal, at the person's command.
3. (this round) An error of reading `context.json`. Main writes `ABANDONED_BEFORE_GRADE no context`.
4. (this round) A `context.json` that is missing or no JSON, beside `approval.json` or the swap's journal. Main abandons it. With the switch off this can be met in a practice cycle with a fixture or gate approval.
5. (this round) An error of reading `pending.json` in the restart rule. Main writes `STOPPED binding_mismatch`.
6. (this round) An error of reading `grade_check.json` while a terminal record is written. Main writes the record without `due_grade`.
7. (this round) An error of reading `pre_seal.json` in `readback`. Main classifies the seal without the boundary.
8. (this round) The runner's waiting line has more words when `approval.json` is missing beside its evidence.

The empty-decision, lost-journal and lost-audit roads act only on a rerun yes (`[1..6]`), which needs the switch on when the yes is given.
**Direct Chapter 13 callers** that pass `--sealed-write-back on` themselves get B213 (the warning) and B214 (the three cases) whatever the loop's switch says (`chapter_13_orchestrator.py:150-163,408-415,518-525,540-542`; package, unchanged here).

## Every new stop or refusal, with who meets it

| # | Where | Who meets it | What |
|---|---|---|---|
| N6 | `_cycle_read :2412-2425`, through `_context_of`, `reconcile`, `_terminal` and `readback` | the loop's start, or a person's command that reconciles, in a **practice** workspace, when one of the four records is there and its reading fails | `CYCLE_RECORD_UNREADABLE`, the file and the error, and the existing words ("put it back … or make it readable, then the same command"). Nothing is written or removed. |
| N7 | `_context_of :2216-2220` | the same people, when `context.json` is missing or no JSON while `approval.json` or the swap's journal is there | `CYCLE_RECORD_UNREADABLE` naming `context.json` ("…shows that this cycle's yes was used"). Nothing is written. |
| N8 | `_regime_close :3771-3773` | the next start after a practice rerun, killed or failed unsealed, whose swap journal has no `COPIES` line while old files lie beside the live ones | `CYCLE_RECORD_UNREADABLE` naming the journal and the files beside. Nothing is put back and no `PUT_BACK` line is written. |
| N9 | `run_steps :3636-3638` | a person's yes to a practice rerun with WATCHER as approver and `retrain_histories` on, when the cut in `regime_histories/` is not the approved one right before Step 3 or Step 5 | `regime_histories_changed`, the check's own reason in one line. Then the failed-rerun road: `A_FAILED`, the old files, `[6]` with the old model, one seal. |

## Planted faults (two for each of 1 and 2, one for each of 3), each caught

| Fault | Planted (script `logs/faults_s949a.py`) | Caught by | Log |
|---|---|---|---|
| F1a | `_cycle_read` hands every read to `read_json` (the read error dropped again) | `test_r2_q1_pending_read_error_while_waiting_is_refused`. The `[context.json]` case stays green under F1a, because N7 still refuses a context that reads as none beside the yes. Two layers. | `fault_F1a.log` |
| F1b | N7 removed (the context gone beside a yes is "no context" again) | `test_r2_q1_context_gone_…[missing, not json]` | `fault_F1b.log` |
| F3a | the cut back in the copy's top folder | `test_r2_q3_step1_…` (approve answers 1: the check finds Step 1's split there) | `fault_F3a.log` |
| F3b | the check before Steps 3 and 5 skipped | `test_r2_q3_histories_changed_…[3, 5]` | `fault_F3b.log` |
| F4 | `not dec` back to `dec is None` | `test_r2_3a_…` | `fault_F4.log` |
| F5 | N8 removed | `test_r2_3b_…` | `fault_F5.log` |
| F6 | `dec = None` removed | `test_r2_3c_…` (`UnboundLocalError`) | `fault_F6.log` |

## Limits (stated plainly)

- **Item 27, limit 39 (B236, `READY_i27_s819a.md:179`), now narrowed in practice only.** In practice, one read error on `context.json` or on a waiting day's `pending.json` is refused, and the same start again goes on. Outside practice (real mode, and loop workspaces that are not practice), it still stops the loop for good, as on main. Nothing is sealed twice.
- **G3 of item 27 (`ATTACK_l146a.md:29`), which stands.** With the switch on, one read error of `c13_request_audit_only.json`, `grade_call.json`, `train_history.json` or `holdout_history.json` also stops the loop for good. This holds on a waiting day, on a day cut off before its request and on a rejected day not yet sealed. With either switch, an error on the receipts file inside the seal's own write leaves a line without a receipt, and then `partial_seal` (`pool_contract.py:482`, not to be changed). This round does not change these.
- **Limit 1 (Beta R1 Q6), still true and now exact.** Only Steps 3 and 5 get the cut. Steps 1 and 2 see all draws: Step 2 through the bare names in the copy, which hold Step 1's full split. Step 4 learns from the train part, which holds no held-back draw, and from the outputs of Steps 1 and 2. The later check's overlapping draws may favour settings selected with those draws. Direction and size are unmeasured. The floor of 75 hits at 300 numbers applies to the later challenger, and there is a relative comparison at 100 numbers too.
- **N8 needs an old file beside.** If no live file had an old version (an empty workspace), a journal lost after the renames leaves no trace beside, and nothing can be put back. In a practice rerun the live folder always holds the old window, survivors and model.
- **N7 asks for the yes or the journal only.** A context gone beside `pre_seal.json` alone (no approval) is still abandoned as on main.
- **The runner's `cycle_for`** takes an unreadable `context.json` as "not this cycle" and hands the start to the loop, which refuses. Not changed.
- **No real run.** The real `_make_clone` and the real Steps 1 to 5 have not run in a rerun. The Step 1 stand-in now writes its split as the real one does; the others leave out the files named in point 1.
- From the R2 request, still true: limits 2 to 7, B203 OPEN, and actual end-to-end attribution UNAVAILABLE.

## Program lines by file (comments and blank lines not counted; tests not counted)

| File | vs base (`3d4189e`), added / removed | R2 package vs base | This round (delta), added / removed | Net more than the package |
|---|---|---|---|---|
| `agents/watcher_loop.py` | 237 / 19 | 205 / 15 | 43 / 17 | +26 |
| `scripts/practice/run_practice_loop.py` | 4 / 2 | 1 / 1 | 3 / 1 | +2 |
| `chapter_13_orchestrator.py` | 14 / 4 | 14 / 4 | 0 / 0 | 0 |
| **Total** | **255 / 25** | **220 / 20** | **46 / 18** | **+28** |

Counted with `diff -u`, docstring lines included. My count of the R2 package (220 added) differs from the request's (213). The counting rule is not written down, so both numbers are given.
Tests (`git diff --numstat` against base): `tests/test_practice_loop_item54.py` +1098 −1. This round adds 13 cases in 9 functions and the Step 1 stand-in's two files. `tests/test_b140_loop_staged_name.py` +7 −1: the new message sites are listed (`run_steps` `self.out` from 3 to 4; `_record_refused` raised in `_context_of`, `_cycle_read` and `_regime_close`). Before the listing, `test_7_every_site_is_listed` was red on NEW. `tests/test_b161_sealed_write_back.py` +72 (unchanged this round). **No new test file.**

## Test runs (one at a time, foreground, NEW tree `/tmp/s949a_work/t_new` = `git archive HEAD` + this package)

Each command started with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`, with `PATH=~/venvs/torch/bin:$PATH` (torch 2.5.1, Python 3.10.12) and `PYTHONPATH=.:tests:/tmp/s949a_work/guard`. Each ran under `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0` and `timeout 530` (`logs/run1.sh`). `guard/sitecustomize.py` turns any start of `cluster_notify*` or `telegram` into `true`, refuses any connection that is not to 127.0.0.1, and writes each block down. It was never triggered (no `notify_blocked.txt`), so no Telegram text was sent and nothing connected anywhere. Peak resident memory of the heaviest group (the 13 R2 cases) was 536 MB (`logs/new_r2_final.log`). Nothing was killed for memory. The git checkout for the trees is a `.git` file pointing at this worktree's gitdir, with a private index and object folder under `/tmp/s949a_work/git_*`, as in `gitenv15.sh` (`logs/gitenv.sh`).
**Path check before every file:** I grepped each file for `/home/michael`, `distributed_prng_analysis`, `expanduser`, `Path.home` and for absolute dataset, ledger and pointer paths. The only hits were two comments in lane A (`:1578`, `:1793`). Everything else stays in folders the tests make themselves, so all files ran.

| File | Result | Log |
|---|---|---|
| R2 cases on the R2 package (`t_pkg`, with the new tests) | 11 failed, 2 passed (`[approval.json]`, `[decision.json]`, already refused by the package) | `red_pkg_r2.log`, `red_pkg_q3.log` |
| R2 cases on NEW | 13 passed (twice; the second with the memory measurement) | `new_r2.log`, `new_r2_final.log`, `new_q3.log` |
| `test_practice_loop_item54` whole, 130 cases in 9 parts | 130 passed | `i54_new_p00`, `p01`, `p02` (14 passed, then its own 530 s limit: rc 124, nothing failed), `p02b` (the other 8), `p03`, `p04a`, `p04b`, `p05a`, `p05b` |
| `test_b161_sealed_write_back` | 60 passed | `b161_new.log` |
| `test_watcher_loop_lane_a` (script form) | 40 passed, 0 failed | `lane_new.log` |
| `test_b140_loop_staged_name` | 38 passed, 151 subtests (after the listing) | `b140_new.log` |
| `test_retrain_histories` | 257 passed | `rh_new.log` |
| `test_loop_real_cycle`, 168 cases in 4 parts | 167 passed, 1 failed: `test_a_silent_step_6_is_ended_at_the_draw_time[False]`, compared below | `lrc_new_p00..p03.log` |
| `test_loop_real_mode` | 83 passed | `lrm_new.log` |
| `test_practice_random_control` | 34 passed | `rc_new.log` |
| `test_loop_attribution` | 1 passed | `attr_new.log` |
| `test_practice_streams` | 33 passed | `streams_new.log` |
| `test_b179_no_final_before_target` | 13 passed | `b179_new.log` |
| Planted faults F1a to F6 | each caught | `fault_*.log` |

**The red in `test_loop_real_cycle`, compared by its text with the tree without the package:**
- The case is `test_a_silent_step_6_is_ended_at_the_draw_time[False]`, in real mode (none of this round's lines act there). The text is `AssertionError: (2, ['COMPLETE', 'sealed', None, None, None, None])`, `assert 2 == 0`.
- Alone it failed 3 of 7 times in NEW, 1 of 4 times in BASE (`3d4189e`, without the package) and 1 of 3 times in the R2 package. The text is the same in all three (`lrc_new_red_alone*.log`, `lrc_t_base_alone_*.log`, `lrc_base_red_alone.log`, `lrc_t_pkg_alone_*.log`).
- It is a case that depends on time and is red on main too. It is not from this package. I did not look into it further (out of scope).

**One command went over the tool's 10-minute limit and was moved to the background by the harness.** It was parts 02 and 03 of item54 in one command. I started nothing else while it ran and waited for it to end. Part 02 stopped at its own 530 s limit after 14 green cases. Its other 8 cases were rerun in the foreground (`p02b`). After that, one part per command. Two earlier diagnostic runs (`dbg.log`, `dbg_q3.log`) wrote a stack trace or the retrain records to a file. That code was only in those runs and is in no file of the package.

## What was not run

The forbidden list was not touched. I did not run the full proof list, any real step, search or training, any card or any rig. `test_retrain_swap` and `test_sequence_alignment_s909a` are not in this round's list, and no function of theirs changed. There was no comparison of a small practice loop with the switch off against base this round. The cases that differ are listed in point 5, and s929a's comparison stands for the rest.

## Each point: done or not

| Point | Done? |
|---|---|
| 1. Q3: own folder, three paths, the check right before Steps 3 and 5, a failed check on the failed-rerun road; the readers of the two names; the Step 1 stand-in writes them; the other stand-ins named | done |
| 2. Q1: read error refused in practice before anything is written; context absent beside a yes or journal refused by name; one place; the table; the cases that differ from main named | done. `cycle.json` cannot fail mid-swap (it does not exist then); stated, with the tests that hold it elsewhere. |
| 3. `{}` decision; journal lost after the renames; decision and audit lost | done |
| 4. Q2 waiting words | done |
| 5. Q4 and finding 1, with limit 39 and G3 | done |
| Each red before and green after, with Beta's way of making it; two faults for 1 and 2, one for each of 3 | done (`[approval.json]` and `[decision.json]` cannot be red: the package refuses them already) |
| The test list, one file at a time | done; one red, also red on base by the same text |
| `package_s949a.diff`, `delta_since_r2.diff`, READY, logs, `SHA256SUMS` | done |
| Scratch removed | done (last step) |

This round measures no hit rate.
