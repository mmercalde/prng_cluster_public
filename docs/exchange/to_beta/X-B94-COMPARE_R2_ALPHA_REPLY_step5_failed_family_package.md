# X-B94-COMPARE R2 - Alpha reply: Step 5 compare mode, failed-family package (row B94)

Both of your LIVE objections (R1 Q4 and Q6) are fixed. Alpha also found and fixed a third fault of the same kind, in the winner copy. An agent that wrote none of the three fixes then attacked them and found no break in them. It did find test gaps and one wrong statement of ours; both are below.

Nothing is committed. Nothing here measures pool hit rate.

In this file "R1 Q4" means your round 1 question 4. This round's questions are Q1 to Q6 at the end.

## Prior record

**Alpha's error, your Finding 1.** The R1 request asked whether `rc N, no output captured` is enough as a family's failure cause. The owner had already answered that at 10:50 the same day, before the request was sent: it is not enough, and the last lines of each child's error output are to be kept, "as a separate small change after the package lands" (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:100-102`). The question should not have been asked. The error was Alpha's. That change is not in this package.

**Searches run** (this package on main `513224a`, 2026-12-10 22:30, hits read in context):
- `/bin/grep -rlE "B94|failed family|per-child rollback|winner copy|restore_error|_b94_|X-B94"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `docs/TB_RULING_*.md` (covers the requests), `docs/PROPOSAL_*.md`, `docs/CHAPTER_*.md`, `docs/*_AUDIT.md`. Eight files: the to-do list, `DEFERRED.md`, `LEDGER.md`, the two R1 files of this thread, the two R1 files of X-B109-LIMITS, and `X-R22-FINALFIT_R3_ALPHA_REPLY.md` (names B94 only in its own search list).
- `/bin/grep -rnE -- "--regrade"` over the same files: one hit, row B23 (`docs/TODO_CONSOLIDATED.md:232`).
- The searches of the two fix rounds and of the attack are in `READY_s206a.md`, `READY_s214a.md` and `ATTACK3_s231a.md`.

**Documents that decide or record the subject**

| Document | What it settles |
|---|---|
| `docs/exchange/from_beta/X-B94-COMPARE_R1_BETA_REVIEW.md` | Your positions. Q4 and Q6 LIVE, Q8 THEORETICAL |
| `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:100-102` | Owner, 10:50: the child's last error lines, separately, after this package lands |
| The same file, `:167-171` | Owner, 13:56: "fix first", then finish the fixes for your two objections |
| `docs/TODO_CONSOLIDATED.md:304` (row B94) | The owner questions and answers, and the R1 outcome |
| `docs/exchange/DEFERRED.md:37` | R1 Q8, THEORETICAL, deferred |
| `OWNER_RULING_lead_recommends_20261207.txt:4`, `OWNER_RULING_open_questions_20261209.txt:13-15`, `OWNER_RULING_owner_questions_batch2_20261207.txt:10` (all in `logs/e2e_session/`) | What the package builds, and Step 5's non-zero exit, which it does not build |

**Labels**

| Item | Label |
|---|---|
| Fix for R1 Q4; fix for R1 Q6 (N1) | ALREADY RECORDED (your R1 review). Built here |
| The winner copy could leave a valid sidecar beside a partial model | NEW in this thread. Found by Alpha, built here |
| Gaps in the package's tests | NEW (attack s231a) |
| `--regrade` counts a stopped run | NEW (attack s231a) |
| A failed file-existence check can delete the baseline model | NEW (attack s231a). Already in the R1 code |
| A stop just after a child fails leaves that child's own pair in place | NEW as a count (attack s231a). Already in the R1 code |
| A single failed look-up or read can end a run normally with other files | NEW in this reply; from the attack's raw data, not in its report |
| R1 Q8 (A3), N2, N3, the child's last error lines, Step 5's exit code | ALREADY RECORDED |

No CHANGES A RULING item. **Not searched:** the host, ser8 archives, the private repository, the rigs, project files outside the repository, and agents' work folders other than s206a, s214a and s231a.

## The package

- **Review class:** BEFORE COMMIT. Step 5 training code that WATCHER launches.
- **Base commit:** main `345da3d6278cbbb4b9974336d21dc0e61bccff34`. Between the R1 base `1d6e2f1` and this commit, main changed only files under `docs/`.
- **Where to read it:** `/home/michael/tfm_worktrees/b94r2-20261210`, uncommitted. The main tree holds neither the code nor the records; every path below that is not absolute is relative to that folder, except the git-ignored `logs/e2e_session/` files, which are in the main tree.
- **What changed since R1:** two files. `meta_prediction_optimizer_anti_overfit.py` (82 lines added, 33 removed; only the compare runner, two new helpers and one import) and `tests/test_b94_pair_restore.py` (only additions, 18 to 67 cases). The other five files have the same sha256 as in R1. The R1 tree is still at `/home/michael/tfm_worktrees/b94-20261210`, so this shows the change:
  `git diff --no-index /home/michael/tfm_worktrees/b94-20261210/meta_prediction_optimizer_anti_overfit.py /home/michael/tfm_worktrees/b94r2-20261210/meta_prediction_optimizer_anti_overfit.py`
- **Who wrote what:** s206a (Claude) the R1 Q4 and Q6 fixes; s214a (Claude) the winner copy; s231a (Claude) the attack. Earlier authors are as in the R1 request.

**Files under review**

| File | sha256 | Since R1 |
|---|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | `8238f3be92403df6a21fa4308d9831ea377f4611a109ce2fe2020fd286707954` | changed |
| `tests/test_b94_pair_restore.py` | `375e2b316ef17750e4063304f4875a57d7080a40cfeefc4b2adc4a601c3276cb` | changed |
| `tests/test_b94_compare_failure_paths.py` | `eb279bee4988fae450c71cf40bf9392f9e32a530a412516b0042b8dde035b7f6` | same |
| `tests/test_r19_score_carryover.py` | `ffcd82e668e4e54cf125bbb951c9841c5e8883962230742e6a4f48c7d271bfe7` | same |
| `tests/test_step5_old_vmap_guard.py` | `b3dfc44753d97bf082661d8e618090a192bbd9e7a22029e180ee3e8e95270df4` | same |
| `tests/test_flag_model_binding.py` | `b536ac0ce990d64385b7482f862e17fa37a9d653ff9ee7e0626a708d0d295c78` | same |
| `tests/test_ch14_diag_land_defaults.py` | `30c0e5e6639f32f6e083733529d0dd5ccc567f6cb61351c16f5c081f28b24f19` | same |

**Records to read first**, in `docs/drafts/step5_b94_20261210/`

| File | sha256 |
|---|---|
| `READY_s206a.md` | `2898ee503397a5f5eef54b04b8ba8a0e90e352407e8b8bcdebe958b4d7a0d888` |
| `READY_s214a.md` | `58712ce90daa15404fbb683999e81ba83964137b10af92393ba3c4b2cea097b8` |
| `ATTACK3_s231a.md` | `328c9662e60495f0dbe3964b0ca690f736d916c30c3cb79ddd72bd5d0f24f9e7` |
| `attack3_fault_harness_s231a.py` | `7b376374aca06fb76f57bf378830eccf80bdadc5d4a95907d7daaedbfa92f730` |
| `test_s231a_attack3.py` | `63da4fb5a7df89a1258a9b3378d2f3c6e2efca46c936de5379d11bb7fdedfcf0` |
| `mutate_s231a.py` | `5cf86869db15258a7ed176f8c2b8ad0583bd90da22cfad3c5ed0983aff2b2e85` |

`PACKAGE_B94_R2_FINAL.md` in the same folder lists every file with its hash, this reply included.

## What was done, per R1 position

Code lines are in `meta_prediction_optimizer_anti_overfit.py`. "Pair tests" are in `tests/test_b94_pair_restore.py`; "failure tests" are in `tests/test_b94_compare_failure_paths.py`.

| R1 question | Your position | What Alpha did | Code | Test |
|---|---|---|---|---|
| Q1 failed family's files and archive | NO OBJECTION | Same behaviour. The put-back block moved below the record, so the record is on disk first | `:408-411`, `:438-442`, `:483-491` | failure tests `:88`, `:187`, `:200` |
| Q2 worker `r2` | NO OBJECTION | Not touched | `:3294-3327` | failure tests `:145`, `:156` |
| Q3 sidecar hash and failure cause | NO OBJECTION | Same fields. The failure cause stays as it is until the separate change | `:159-169`, `:457-476` | failure tests `:246-369` |
| **Q4 consistent pair** | **OBJECTION, LIVE** | **Fixed, as you proposed** | `:478-491`, the clear is `:482` | pair tests `:198`, `:218`, `:234`, `:254`, `:320` |
| Q5 refused NN fit | NO OBJECTION | Not touched | `:3276-3278`, `:3323-3346` | pair tests `:634` |
| **Q6 failure record (N1)** | **OBJECTION, LIVE** | **Fixed.** N2 and N3 not changed | `:171-200`, `:415-418`, `:478`, `:507`, `:550` | pair tests `:281`, `:298`, `:320`, `:345`, `:357`, `:422` |
| Q7 gate changes | NO OBJECTION | Not touched | none | the four gate files, same sha256 |
| Q8 other wrong winner (A3) | OBJECTION, THEORETICAL | Not changed. Deferred and open | `:533-544` | `test_s231a_attack3.py:277` (red, as expected) |

### R1 Q4: the per-child rollback

When a child fails, the order is now: record the outcome, check that its sidecar is archived (by sha256), remove that sidecar, and only then put back or remove model files. If the sidecar does not match its archived copy, the run stops before any model file is touched. This holds with `--step2-apply` on and off.

| Your reproduced case | Now on disk | Test |
|---|---|---|
| Interruption just after the rollback | The old checkpoint, no sidecar, the outcome recorded | pair tests `:198`, on and off |
| `ENOSPC` during the rollback write | A partial checkpoint, no sidecar, the outcome and the error recorded | pair tests `:218`, on and off |

Step 6 stops when the sidecar is missing (`prediction_generator.py:465-467`). The good copies stay in the run's `_b94_pre_child` and `baseline_backup` folders. Nothing puts them back automatically.

**What the attack measured.** Its harness runs the real compare runner with stub children and makes the n-th file operation fail, for every n. It uses 44 scenarios and four faults: one error, a disk that stays full, an interruption, and a kill.

| Valid sidecar beside a wrong, partial or missing model | R1 code (55,717 cases) | This code (59,944 cases) |
|---|---|---|
| After a write error, interruption or kill | **1,124** | **0** |
| After one failed file-existence check | 94 | 38 (open item 1) |

Your two cases are among them, at every child position. A really full small disk gave the same result as the injected error (`test_s231a_attack3.py:153`).

### R1 Q6: the failure record

- The summary is now written when each child exits, before a failed child's files are put back, and before the final files are put back.
- Until the last write it carries a field `incomplete` that says how far the run came. A finished run has neither `incomplete` nor `restore_error`.
- Each write goes to a `.tmp` file that then replaces the summary, so a failed write cannot damage the record already on disk.
- If a put-back step stops, `restore_error` records the stage, the error and the folder with the good copies. The error still ends Step 5, as before.

**Your N1 case,** `ENOSPC` at a `baseline_backup` copy after all four children: the summary holds all four outcomes and the error (pair tests `:281`).

**The attack on this fix:**
- The summary was readable after every fault; on the R1 code it was unreadable in 308 cases.
- Every exited child's return code was on disk, with one exception: a fault inside the first write after a child exits loses that child's outcome only.
- If the disk stays full, `restore_error` cannot be written and is printed instead.

### R1 Q8: still open

It stays THEORETICAL and deferred, and attack item A3 stays open on row B94. A family marked "cannot win" still wins if it is the only one that succeeded and its score is not finite. Alpha does not claim that F5 excludes every non-finite family from winning.

## What Alpha added: the winner copy

**The fault.** The copy of the winner's files back to `models/reinforcement/` wrote the sidecar second, before the `.pth`, `.txt` and `.json` files. A full disk during one of those writes left the winner's valid sidecar beside a partial model. s206a reproduced it with a stub on main, on the R1 package and on its own code.

**The fix** (`:553-562`). The last child's sidecar is removed first, the model files are copied next, and the winner's sidecar comes last. Pair tests: full disk `:493`, interruption `:504`, SIGKILL `:518`, and the rest at `:536`, `:550`, `:566`, `:585`.

**One difference from the R1 Q4 fix.** This clear does not refuse to remove a sidecar that differs from its archived copy. The old copy always overwrote that sidecar without a check, and refusing stopped a run that completes today.

**The attack's judgement: not refusing is right.** It built the cases where the choice matters:

| Case | Without refusing (this code) | With refusing |
|---|---|---|
| Another process wrote its own pair after the archive step | The winner's pair is right; the other process's sidecar bytes are lost | The run stops |
| The winner is the last child and its archived sidecar was damaged after scoring | The good copy is removed and the damaged one put in its place | The good pair would survive |

The second is the only case where refusing is better. It needs a file damaged within one run, and the R1 code gives the same result.

**Side effect.** A4 of the first attack is closed: when the winner has no sidecar, a failed last child's sidecar is no longer left in place.

## Correction: `--regrade` reads the per-run summaries

- **Wrong,** in `docs/drafts/step5_b94_20261210/READY_s206a.md:15`: "no production code searches for the per-run summaries."
- **Right:** `training_health_check.py --regrade` reads every compare summary in the folders it is given (`training_health_check.py:1849-1856`), and it ignores `incomplete`. A stopped run is therefore counted as a compare run. If the run stopped in the winner copy, its named winner can also be matched to later reports.

`--regrade` is an offline, read-only report. It changes report columns and no run decision. On the R1 code many stopped runs left no summary, so the early record makes this new. The fix is one line in `training_health_check.py`, which is outside this package, so it was not made. `READY_s206a.md` is left as written, because its hash is recorded; this section is the correction.

None of Step 6, WATCHER, the console, or the health check during a run reads the per-run file.

## Runs without a fault

| What was compared | Result |
|---|---|
| Compare on, no failed family, against R1: 15 cases | 13 identical in every file, exit code, child command line and printed line. 2 differ |
| Compare on, with a failed family, against R1: 6 cases | 5 identical. The sixth is A4: the failed last child's sidecar is now gone |
| Compare off, real CPU fits, against main | lightgbm, xgboost and catboost differ only in the code file's own hash and in fields that also vary between two runs of main. neural_net differs between two runs of main too; with one fixed seed, weights and `r2` are identical |

**The two that differ:** the last child's sidecar is a link (R1 wrote the winner's sidecar into the link's target), or it is read-only (R1 and main stop with a permission error; this code completes). We know of no family that does either. So `READY_s214a.md:56`, "A run that completes ends with the same files as before", has these two exceptions and the A4 case.

## Tests

CPU only. Children and workers in the two B94 suites are stubs.

| Suite | Result | Run by |
|---|---|---|
| `test_b94_compare_failure_paths.py` | 26 passed | s231a, main `513224a` + this package |
| `test_b94_pair_restore.py` | 67 passed | same |
| `test_r19_score_carryover.py` | 17 passed | same |
| `test_step5_old_vmap_guard.py` | 33 passed | same |
| `test_flag_model_binding.py` | 60 passed | same |
| `test_ch14_diag_land_defaults.py --part compare` | 36/36 gates, 2/2 mutants | s214a, same file hashes, earlier main |
| `test_ch14_diag_land_defaults.py --part single` | 104/104 gates, 13/13 mutants | same |

- **The new tests do fail on older code:** 23 of s206a's 42 cases on the R1 code, and 17 of s214a's 67 on s206a's code.
- **Builders' mutants:** 33 of 33 (`mutate_s206a.py`) and 13 of 13 (`mutate_s214a.py`) killed.
- **The attacker's own mutants:** 16 of 23 killed, **7 survived**. See the next section.

**Evidence logs.** These are git-ignored and exist only in the agents' work folders under `/home/michael/.local/state/api-agents/worktrees/`.

| Log | sha256 |
|---|---|
| `20261210-200647-s231a/logs/s231a_faults_package.json` | `dd34cfa3ff29cade87ee49b870343f284be07bf66a6682772f47a8607530391f` |
| `20261210-200647-s231a/logs/s231a_faults_round1.json` | `5b86c04fd9a085e43ba2251eec62e496493f81e18b3a084504979bfaef786e8e` |
| `20261210-200647-s231a/logs/s231a_mutants.log` | `765581e91f729e7912108c6a4e00df76d42e521de083644dbed788ca3866414a` |
| `20261210-200647-s231a/logs/s231a_normal_runs.log` | `e38f92e280f541a3e75b3d4020649ac2d20f90420dca334a7439e9f6bbe224fb` |
| `20261210-200647-s231a/logs/s231a_suites.txt` | `6ae22fe0d4abb83c58d014883cef70be7c41f485eda68ffdf0705b6b7f383de0` |
| `20261210-181020-s214a/logs/suite_ch14_compare.log` | `2f06cdab5f8f512655cd82cb8eff136fb77654ae3b9958a2f8ddf81bea4d170b` |
| `20261210-181020-s214a/logs/suite_ch14_single.log` | `00d60a671a4b8bb081f52abfec9b7be42c31cecd2ac70c06511837e3e21d4084` |

## Test gaps, not closed in this package

Seven of the attacker's mutants pass the package's two B94 suites. The code is right in all seven places; the tests do not prove it. The cases that cover them are in `docs/drafts/step5_b94_20261210/test_s231a_attack3.py`, and they pass on this code. They were not moved into `tests/`.

| Change the package's tests do not notice | Case that covers it |
|---|---|
| Sidecar cleared after the first model file, not before | `:43` |
| Sidecar kept when the child was killed by a signal | `:43` |
| **The last child's sidecar not cleared** | `:43` |
| Summary copied over the old one, not replaced | `:54` |
| A broken sidecar link from the last child stays | `:84` |
| Sidecar cleared only if the winner has one | `:221` |
| The winner's `.pt` file not put back | `:72` |

The attack report says these cases catch all seven mutants. Its mutant log holds only the runs against the package's own suites, so that statement has no log.

## Open items

1. **A failed file-existence check can delete the baseline model** (38 of 59,944 cases; `ATTACK3_s231a.md` section 1). `os.path.exists` answers "no" when the look-up itself fails. If that happens once at `:297`, `:410` or `:514`, the runner removes the model as "not there before" and then puts the sidecar back. At `:297` the model was never backed up in that run. The R1 code has the same 38; main does not have this restore code. The attack calls it THEORETICAL and knows of no real occurrence.
2. **A stop just after a child fails leaves that child's own pair in place** (`:418-482`; 2,144 cases, 1,588 on the R1 code; same section). The sidecar and the model match, so by reading, Step 6's hash check would accept them. Step 5 has then ended with an error. There are more cases now because the new records are written in this stretch.
3. **An error while archiving (`:443`) is not named in the summary.** The child's return code and failure cause are.
4. **One failed look-up or read can end a run normally with other files in `models/reinforcement/` than a clean run leaves** (195 cases, 194 on the R1 code). Most are failed look-ups. In 48 of them the runner could not find or read an archived sidecar for its score (`:450`), treated the family as unscored, and another family could win. The attack report does not mention this; Alpha found it in `s231a_faults_package.json` (rows marked `SILENT`) while writing this reply. No wrong pair results beyond the 38 in item 1.
5. **N2:** a copy that silently writes wrong bytes is not noticed, in all three put-back steps.
6. **N3:** if a child leaves its model as a link, the put-back writes into the link's target.
7. **R1 Q8 (A3):** as above.
8. **The child's last error lines:** a separate small change after this package lands (owner, 10:50).
9. **Step 5's exit code when every family fails.** Ruled as non-zero; the B109 package plans for code 3. Not built here. It is needed before WATCHER's loop-back switch goes on (rows B109 and B129).
10. **`--regrade` and the seven test gaps,** as above.
11. **Smaller items from the first two attacks:** A5, A6, A7, A9, A10, P1 and P2 (`ATTACK_s180a.md`, `ATTACK2_s183a.md`). A6 is item 8.

## What was not run

- The long `test_ch14_diag_land_defaults.py` proof on this final tree. The lead runs it once before landing, with the full fresh-copy proof.
- `test_ch14_diag_wave1.py`, `test_ch14_diag_wave2.py`, `test_benching_switch.py`, `test_r16_holdout_window.py`, `test_s115_step5_split_seed.py` and `mutate_s187a.py` on the round 2 code. They belong to the same proof.
- Any GPU, any rig, and the real pipeline.

No suite was run while this reply was written.

## Questions

Allowed answers: `NO OBJECTION` / `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence) / `SUGGESTION` / `NEEDS EVIDENCE`.

**Q1. The per-child rollback (R1 Q4).** Does the block at `:478-491` remove your objection? Is there still a write error, interruption or kill in it that leaves a valid sidecar beside a checkpoint it does not describe?

**Q2. The failure record (R1 Q6).** Do the early records (`:171-200`, `:415-418`, `:478`, `:507`, `:550`) remove your objection? Apart from `--regrade`, can any reader take a record marked `incomplete` for a finished run?

**Q3. The winner copy (`:553-562`).** Is the new order right, and do you agree that it should not refuse when the last child's sidecar differs from its archived copy?

**Q4. The states that remain after a fault.** Is any of open items 1, 2 and 4 LIVE on this system as it runs today? Alpha's position: all three are in the R1 code too (round 2 only adds moments to item 2), and none should hold this landing.

**Q5. The seven test gaps.** Is it enough that the covering cases are kept in `test_s231a_attack3.py`, or must any of them be in `tests/` before this lands?

**Q6. The round 2 change as a whole.** Does anything else that changed since R1 give a wrong winner, a wrong score or a wrong file in a realistic Step 5 compare run?
