# ATTACK_s965a — short read, regime rerun, fourth round (written as I go)

Base: e305c19 (checked first command). Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in ~/s965a_inputs: rc=0, all OK.
Left to the lead: test_hash_fields_b7_b9_b10_b11 (not run here, by the brief).
Proof and scratch folders: temporary folders under /tmp (listed at the end; removed).

(in progress)

## Runs so far
- Tree `/tmp/s965a_work/t_new` = `git archive HEAD` (e305c19) + `package_regime_rerun_r3.diff` (sum 49d27862…, applies cleanly). Own git folder via gitenv16.sh. Note: this sum is not READY's `package_s949a.diff` sum (f577f9…); the delta's sum matches READY (7d4ba888…). Program files between 3d4189e and e305c19 do not differ (`git diff --stat` empty), so the base is the same code.
- Path grep: `test_practice_loop_item54.py`, `test_b140_loop_staged_name.py`: no hit; their helper `test_watcher_loop_lane_a.py` has two comment hits only (:1578, :1793). Both ran.
- `test_practice_loop_item54.py -k r2_`: 13 passed, 117 deselected, 211 s, peak 577 MB (`logs/r2_new.log`).
- `test_b140_loop_staged_name.py`: 38 passed, 151 subtests, peak 104 MB (`logs/b140_new.log`).

## Q1. The new refusal in `_regime_close` ("beside and not copies")

**This rerun alone cannot trip it: right (reading).** `_regime_back` writes the `COPIES` line (`agents/watcher_loop.py:3748`) before `_copy_beside` (`:3749`) and `_promote` (`:3750`). A kill anywhere from the first copy on leaves a `COPIES` line, so `copies` is not empty.

**But the test looks at every `.<name>.before` in the top folder and in `models/*/` (`:3770`), not only this rerun's.** Item 26's retrain makes the same names in the same places (`agents/retrain_check.py:115-118,135`, journal `swap-<id>.jsonl` in the approval store, not in the cycle). An earlier rerun makes them too.

**FINDING G1 (GAP).** One `.before` left by an EARLIER swap of the workspace, then a later rerun that fails before its own renames (Step 3 refuses, `regime_histories_changed`, `regime_not_started`, a halt): the rerun is refused at `approve` and at every start after it, for good. Nothing of this rerun was renamed. The words say the rerun's journal "has no COPIES line", and the template asks the person to put the journal back. But the journal is not lost, so that cannot help. Nothing in the loop ever removes the leftover: item 26's `recover` runs only inside `_watcher_retrain` → `WD._trigger_approval` (`:3804`, the only call), and the loop never gets there again because every start is refused at reconcile first.
- **Roads that leave such a file (reading, not run with the real programs):**
  1. Item 26's own clean-up fails. `retrain_check.py:736-741`: the `finally` `_remove_clone` error is only logged ("is removed at the next look"). The next look is the next `[6]` cycle's `_watcher_retrain`. A regime day's cycle asks for `[1..6]`, and `_watcher_retrain` runs only for `[6]` without approval (`:3588-3589`). So it is not cleaned before the rerun.
  2. Item 26 `Unfinished` (a promotion still open, `promoting` stays true, so `finally` keeps its files on purpose, `:737-739`).
  3. An earlier rerun that ended `STOPPED partial_seal`, `readback_mismatch` or foreign seal. `_regime_close` runs only for a sealed class (`:4406-4407`), and `_reconcile_approval` returns before it for those (`:2472-2477`). Its `.before` files stay after the person's way back.
  - A kill of item 26 between `PROMOTED` and `finally` does **not** stay: the killed `[6]` cycle restarts through `_watcher_retrain` → `recover` → `_remove_clone` (`retrain_check.py:335-339`). This road heals itself.
- **Shown by a run.** `tests/test_probe_s965a.py` (my probe, `logs/probe_q1.log`, `logs/probe_q1b_t_new.log`). `rerun(..., step3_code=1)`, one `.best_model.cbm.before` planted, then approve and three starts: `approve` 2, starts `[2, 2, 2]`, no `cycle.json`; nothing of the live files changed. The control without the file: approve 1, then the old model seals (`[0, 0, 0]`, COMPLETE). With the file as item 26 leaves it (its journal in the approval store lists it in `COPIES`): still `2, [2, 2, 2]`.
- **Smallest correction (`proposed_s965a.diff`, +4 lines, tried).** A `.before` that another swap journal of the workspace lists in its `COPIES` belongs to that swap and is not counted. These are item 26's journals in the approval store, and other cycles' `swap-regime-*.jsonl`. A `.before` that no journal owns is still refused. Tried in `/tmp/s965a_work/t_fix`: the item-26 probe gives approve 1 and cycle 2 `COMPLETE` with the old model (`logs/probe_q1_fix.log`). The unowned plant is still refused. `-k "r2_ or journal or put_back or two_renames"`: 15 passed (`logs/r2_fix.log`), `test_r2_3b_…` included.
  - The probe's cycle 3 then refuses `PROMOTED_MODEL_NOT_COPIED`. That comes from my made-up `PROMOTED` row with made-up sums, not from the correction.
  - A limit of the correction: if THIS rerun's journal is lost and its `.before` has the same name as one an earlier journal owns, that one name is not counted. The rerun's other names (window, database, survivors, config) are not item 26's, so the refusal still comes.

## Q3. The cut

- **Who learns from held-back draws, besides Steps 1 and 2 (stated).** Read in the code, not run with the real programs.
  - Step 3 and Step 5 get the three paths into `regime_histories/` (`watcher_loop.py:3634-3635`).
  - Step 4 gets the cycle's pinned train part (`_params :3204-3206`), which holds no held-back draw.
  - Step 3 also reads Step 2's `optimal_scorer_config.json`, and Step 5 reads Step 3's rows. Both come from Steps 1 and 2, which saw all draws: that is READY's limit 1, ALREADY RECORDED.
  - **I found no other program that reads the bare names in the copy on the practice road.** One condition goes with that; see G2.
- **The check holds the files the steps open: right.** `verify_histories` hashes exactly `hist/train_history.json` and `hist/holdout_history.json` against `history_build.json`, the frozen dataset's sum and M (`utils/dataset_histories.py:187-224`). Those are the paths handed to Steps 3 and 5. `HistoryCheck.__bool__` is `.ok` (`:53-54`), so `not check` is right. Nothing in the copy writes into `regime_histories/` between the check and the step.
- **`regime_histories` goes with the copy: right.** It lies inside the copy. `_regime_back` removes the copy (`:3751`), and `_remove_clone` does too on every close (`retrain_check.py:91-93`).
- **FINDING G2 (GAP, a condition nobody stated).** The correction works only because practice workspaces run Step 3 with `step2_apply: "on"` (`scripts/practice/run_practice_loop.py:281`, passed on at `watcher_loop.py:3207-3209`).
  - **Off mode:** the real Step 3 (`run_step3_full_scoring.sh:227-232`, the one-dataset guard) requires the given history to be byte-identical to the bare-named file of its run folder, because its jobs read the preloaded bare names (`:236-240`). In the copy that bare-named file is now Step 1's full split.
  - **Shown by a run** on made-up files, off mode, `--dry-run`, in `/tmp/s965a_work/s3probe`: exit 3, "the history given to Step 3, …/regime_histories/holdout_history.json, is not the holdout_history.json of the run folder, which its jobs would read" (`logs/step3_guard_off.log`). The script stops there, before its rig profile, preload or any connection.
  - **On mode:** the guard is skipped. The jobs read a copy of the given paths (`:505-518`), so the cut is used. I did not run on mode: it goes on to the rigs.
  - So on the only road where the rerun can run (practice), it is right. If Step 3 ever ran off in a rerun, every rerun would fail at Step 3 and the old model would seal (safe, but the rerun would never work). Smallest action: one line in READY's limits. No code.

## Q1-reads. `_cycle_read` in every practice cycle, the switch off too

- **A folder in place of a file, a dangling link:** `is_file()` is false, so main's `read_json` gives "missing", as on main. **A link to a file** is read through, as on main.
- **A record that another process is just writing:** all four records are written by `write_json_atomic` (`pre_seal :1375`, `grade_check :3543`; I grepped for other writers and removals of context, pending, grade_check, pre_seal and approval and found none). A reader therefore sees the old whole file or the new whole file. Only a person's removal between `is_file` and `read_bytes` gives `FileNotFoundError`, and that is refused once.
- **Text that is no JSON, and bad UTF-8:** `(None, "malformed …")`, as on main (`UnicodeDecodeError` is a `ValueError`).
- **Is every refusal over at the next start once the file can be read?** Yes, by run. `tests/test_probe_s965a.py::test_q1r_read_error_after_the_seal`, switch off, ordinary practice: one read error on `pre_seal.json` inside `readback`, and on `grade_check.json` inside `_terminal`, both after Step 6 sealed. First start 2; the next three 0; `game.once(3)` holds (each draw sealed, graded and released once; `logs/probe_q1r.log`). Autonomous operation loses one start, no draw and no seal.
- **FINDING N1 (NIT, untrue words).** On those two roads, and on `_regime_close`'s N8, the refusal text from `_record_refused` (`watcher_loop.py:2401-2410`) says "After this error no step was run and nothing was written". Step 6 had already run and sealed (`readback`, `_terminal`), or Steps 1-3 had run and `approval.json` was written `A_FAILED` (N8 at approve). Seen word for word in `logs/probe_q1r.log`. Smallest correction: `_record_refused` takes a flag, or these three callers add "Step 6 has sealed; the next start finishes the record". Words only.

## Q4. The damaged records (kill after the first two renames, then one damage; `test_q4_damaged_after_two_renames`, `logs/probe_q4.log`)

| Damage | Starts | Files | Seal | End | Right? |
|---|---|---|---|---|---|
| `decision.json` = `{}` (Beta) | 0 0 0 | old at the seal | one per draw | COMPLETE | yes |
| journal lost (Beta) | 2 2 2 | as killed | none more | refused by name, N8 | yes (by design; see G1 for the other side) |
| decision and audit lost (Beta) | 2 2 2 | old files back | none more | STOPPED decision_lost | yes |
| `approval.json` = `{}` (mine) | 2 2 2 | as killed | none more | refused `APPROVAL_RECORD_UNKNOWN: state None` | safe; main's own refusal (`HEAD:agents/watcher_loop.py:2445`). The journal's COPIES would prove a put-back, but nothing is said about what to do. Pre-existing, NIT N2 |
| `decision.json` = `[]` (mine) | 0 0 0 | old at the seal | one per draw | COMPLETE | yes |
| `decision.json` = `[<the decision>]` (mine) | **AttributeError ×3** | as killed | none more | no record, a traceback at every start | **NIT N3** |

**FINDING N3 (NIT).** `watcher_loop.py:2460` (package line): `(dec or {}).get("regime_search")` on a decision that is valid JSON but a non-empty list raises `AttributeError: 'list' object has no attribute 'get'`. This happens at every start: no refusal, no record. It needs hand damage. Nothing is sealed with the mixed files. Smallest correction, one line, tried (`proposed_s965a.diff`, second hunk): `dec = dec if isinstance(dec, dict) else None` at the top of `_reconcile_approval`. With it: `0 0 0`, the old files at the seal, COMPLETE. The other five rows are unchanged (`logs/probe_q4_fix.log`).

## Q5. By the owner's question

- **A temporary limitation?** None new. Steps 1 and 2 still see all draws, as READY's limit 1 states. N7 and the read refusals act in practice only, and real mode keeps limit 39 (stated). G2 is a condition, not a limitation: it holds on the practice road.
- **A duplicate function?** Yes, a small one. `_cycle_read` (`:2412-2425`) does what main's `_read_or_refuse` (`:2169-2181`) already does: one read, an `OSError` refused, the same bytes parsed. The package's `_unreadable_refused` does it a third way. `_cycle_read` exists for the `(obj, err)` pair and for "practice only". NIT N5. Leave it: folding it in would change real mode, and that is out of scope.
- **An unnecessary performance restriction?** None. `verify_histories` re-hashes two small files twice per rerun. The `.before` glob and my correction's journal reads are small.

## Q6. Planted faults (mine; `logs/fault_fA.diff`, `logs/fault_fB.diff`)

| Fault | What | Caught by the package's tests? | Log |
|---|---|---|---|
| F-A | `readback` and `_terminal` back to `read_json` (READY's cases 6 and 7) | **No**: `-k r2_` 13 passed. My probe `test_q1r_…` catches it (first start 0, not 2) | `fault_fA.log`, `fault_fA_probe.log` |
| F-B | the cut checked before Step 5 only | yes: `test_r2_q3_histories_changed_in_the_copy_is_a_failed_rerun[3]` | `fault_fB.log` |

**FINDING N4 (NIT, test coverage).** READY's cases 6 and 7 are corrected in the code, but no test holds them. My `test_q1r_read_error_after_the_seal` (2 cases, about 35 s, `test_probe_s965a.py` here) holds both.

## Found right
- This rerun's own kill cannot trip N8 (read).
- The empty decision, the lost decision with its audit, and `[]` behave as READY says (run).
- The cut check hashes the files the steps open, and `regime_histories` goes with the copy (read).
- A read error after the seal costs one start and never a second seal (run).
- R2 cases: 13 passed. b140: 38 passed, 151 subtests.

## Not tried
- The real `_make_clone` and Steps 1 to 5.
- Step 3 in on mode (it goes to the rigs).
- A real item-26 retrain up to a failed clean-up: G1's leftovers are planted, and the roads are shown by reading.
- `test_hash_fields_b7_b9_b10_b11`: **left to the lead.** The other suites are the lead's.

## Counts and the package
BREAK 0, GAP 2 (G1, G2), NIT 5 (N1 to N5). The package can go on with G1 corrected (first hunk of `proposed_s965a.diff`, 4 lines) and G2 written into READY's limits. N3 is the second hunk (1 line). Both hunks together: `-k r2_` 13 passed (`logs/r2_fix_both.log`), b140 38 passed (`logs/b140_fix.log`). `patch -p1 --dry-run` is clean on HEAD plus the package.

## Evidence boundary
- Every test ran under `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0`, with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=` and `timeout 530`, one at a time, in the foreground. Peak 577 MB; nothing was killed for memory.
- Trees in `/tmp/s965a_work`: `t_new`, `t_fix`, `t_fA`, `t_fB`, `t_chk` and `s3probe`. Each had its own git folder or none, and GIT_DIR was never exported.
- No commit, push, branch, stash, clone, `git remote` or `git config`. No network, ssh, real data or GPU.
- **One command was blocked:** auto mode refused my first attempt to write these closing sections, as deceptive. Its text said that nothing had been blocked, which that block made untrue. Nothing of it was written. I did not send it again; this text replaces it. The prior record goes at the top in a separate step.
