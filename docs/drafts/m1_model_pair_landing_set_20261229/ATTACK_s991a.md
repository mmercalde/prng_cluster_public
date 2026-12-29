**BREAK 0, GAP 2, NIT 1. The package can go on once the one-line correction in `proposed_s991a.diff` (GAP 1) is taken or ruled a limit. Nothing else stops it.**

# ATTACK_s991a: model pair, fifth round, the six lines

## Prior record

Searches run (worktree at `fb42120`, read only):
- `ls -R docs/exchange | grep -i "MODEL-PAIR\|MODEL_PAIR"` found R1 to R4 requests (`to_beta/`) and R1 to R4 Beta reviews (`from_beta/`).
- `grep -rln "PROMOTION_UNFINISHED\|notice_once"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` found `docs/TODO_CONSOLIDATED.md` (row B225, points 8 to 10, closed at item 26), `docs/exchange/from_beta/X-M1-MODEL-PAIR_R4_BETA_REVIEW.md`, and three Gemini item-25B/26/59 files (older notice wording, not this road).
- I read `X-M1-MODEL-PAIR_R4_BETA_REVIEW.md` lines 3 to 7 and 37 to 63 (Q2, "The second diagnosis is lost before publication", and its smallest correction).

Documents that already decide or record the subject:
- Beta R4 Q2 (`from_beta/X-M1-MODEL-PAIR_R4_BETA_REVIEW.md:47-63`) asks for this delta: refresh the reason on an unfinished retry, and compare the diagnosis in the notice.
- The owner's limit for R5, 2026-12-29 10:08 AM (as quoted in the brief).
- TODO row B225, point 8 (each new reason of a refusal is told), closed at item 26.

Labels for each item below:
- GAP 1 (a clone-removal error overwrites a Step 6 diagnosis that is still true, and the record stays wrong): **NEW**. The three new lines add it. It does not reopen an R1 to R4 finding.
- GAP 2 (planted fault 4 is caught by no test): **NEW**.
- NIT 1 (when a diagnosis goes A, then B, then back to A, the return to A is not told again): **NEW**. It follows from "identical-notice suppression", which the owner said to keep.
- Nothing **CHANGES A RULING**.

Not searched: the host beyond this worktree, ser8 archives, the private repository, project files outside the repository, `logs/e2e_session/` rulings (git-ignored), and test files other than `tests/test_retrain_histories.py`.

## Setup

- First command: `git rev-parse --short=7 HEAD` gave `fb42120`.
- `sha256sum -c --quiet SHA256SUMS_lead` in `~/s991a_inputs` returned rc 0 with no output, so every file matched.
- `package_model_pair.diff` applied cleanly to the worktree (`git apply --check`, then `git apply`). The package itself is not changed.
- Test tree: `git archive HEAD` into `/tmp/s991a_tree`, with the package applied there. No git folder was needed, so `gitenv16.sh` was not used.
- Every test command was run under `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`, with `systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0`, in the foreground, one at a time, with PATH set to `~/venvs/torch/bin` first.
- I grepped `tests/test_retrain_histories.py` for real paths before running it. There is no `/home/michael` and no `distributed_prng_analysis`. Every dataset, pointer and seal name in it is a made-up file under pytest's `tmp_path`, so it may run.
- No process was killed for memory.
- `test_hash_fields_b7_b9_b10_b11` was **not run here. It is left to the lead** (it killed a job on 12-28).

## Findings

### GAP 1: after a clone-removal error, the saved reason loses a still-true Step 6 diagnosis and can stay wrong for good
`agents/retrain_check.py:357-359`. The three new lines are the cause; before them the reason stayed true.

**How it happens:**
1. First look: going live finishes.
2. Removing the clone fails. The `finally` at `:818-822` only logs it: "removed at the next look".
3. Step 6 then fails after its process started (`begun`). The reason is "RETRAIN_PROMOTION_UNFINISHED: the new model is live, but Step 6 failed (...)", with the action "WATCHER does not start this Step 6 again".
4. Next look: `recover` finds the CLONE line, and `_remove_clone` raises `OSError` again. That goes to the `except` branch, and the new loop overwrites the reason with "RETRAIN_PROMOTION_UNFINISHED: PermissionError: ... clone". Step 6 is not looked at, because the loop does `continue`. That part was already so before this delta.
5. Third look: the clone is removed. `_phase(...)[2]` is None, because the STEP6 line exists, so nothing touches the reason again.

**Result:** the decision record says forever that going live is unfinished because of a clone fault. The clone is gone. The true state is "model live, Step 6 failed, no new prediction, run Step 6 by hand". That is an untrue record under the owner's rule of 7:10 AM ("Diagnostic messages must accurately describe the actual recovered state"). The notices themselves are right: the clone fault is told once as a new diagnosis.

If Step 6 raised instead (`not begun`), the third look runs Step 6 again and writes a fresh reason, so the wrong reason lasts one look only.

**How shown:** by a run, probe `test_s991a_probe_clone_error_after_step6[fails]` (log `run2_probes.log`). The reasons were:
- look 1: "…Step 6 failed (Step 6: made-up reason)…"
- looks 2 and 3: "RETRAIN_PROMOTION_UNFINISHED: PermissionError: [Errno 13] made-up clone fault: 'clone'"

The same road gives the transient form for `[raises]`.

**Why GAP, not BREAK:** it needs two independent faults. The clone removal has to fail at the first look and again at a later look, and Step 6 has to fail after it started. The code does expect clone removal to fail sometimes (`:822`).

**Smallest correction (tried):** refresh the reason only when this look's fault came from going live, that is, when the journal still holds PROMOTING (`promoting` is truthy):
```
-            for launch in launches:  # [Beta R4 Q2] ...
+            for launch in launches if promoting else ():  # [Beta R4 Q2] ... going-live diagnosis ...
```
See `proposed_s991a.diff`. With it, the whole file `tests/test_retrain_histories.py` and my probes gave **332 passed, 1 failed** (`run3_fix_whole_file.log`). The 1 failure is my own A→B→A probe, which records NIT 1 and is not fixed. The 330 package tests and both clone probes pass.

When `promoting` is set and `_finish` succeeds, the reason is already "completed…" from `late` (`:331-337`), so it does not carry the prefix and the guard changes nothing there.

### GAP 2: no test catches the reason being overwritten outside an unfinished going-live
`agents/retrain_check.py:358`. Planted fault 4 replaced `if str(launch.get("reason")).startswith(PROMOTION_UNFINISHED):` with `if True:`. That would let a later look's fault overwrite a refusal ("RETRAIN_REFUSED: …"), HISTORIES_PREPARING, or a "completed" reason.

- The `-k` selection gave **63 passed**.
- The whole file gave **330 passed** (`fault4_whole_file.log`).

**How shown:** by runs. **Smallest correction:** the probe in GAP 1, with its assertion, covers half of it: a completed or Step 6 reason must survive a clone error. One more case with a closed refusal and a later clone error would cover the rest. I did not write it (no new tests beyond probes).

### NIT 1: A, then B, then A again: the return to A is not told
`agents/watcher_trigger_approval.py:487-490`. The match is against every earlier notice of the approval, not the latest one.

**How shown:** by a run, probe `test_s991a_probe_flip_flop` (`run2_probes.log`). The read fault went A, B, A. The saved reasons were A, B, A, which is correct. The notices were: the rename fault, then A, then B. The second A was not told, so the latest notice (B) is not the current state, while the saved reason is right.

This follows from "identical-notice suppression", which the owner told us to keep. Whether the second A should be told is his call. No correction is proposed.

## Answers to the five questions

**(1) `recover()`.**
- On the going-live road the saved reason now tells this look's diagnosis, with one model and with a pair. This covers the read fault, the rename and put-back fault, and the case where writing REFUSED fails. It was shown by `test_a_later_look_tells_its_own_diagnosis[False/True]` and by my A/B/A probe.
- On the Step 6-missing road, `:366-371` already wrote a fresh reason at each look, and the delta leaves it alone. After a kill, `cut` reads only `HISTORIES_PREPARING` and `CHILDREN_RECONCILED`; the new text has neither form, so `cut` is unchanged.
- The guard `startswith(PROMOTION_UNFINISHED)` does not overwrite a refusal, HISTORIES_PREPARING or a "completed" reason. I checked this by reading every line that writes or reads a reason, and planted fault 4 shows it matters.
- **But** it can overwrite a still-true Step 6 diagnosis with a clone-removal error that is not about going live: GAP 1.
- The new lines do not stop a later look from telling its own diagnosis. The notice comes from `problems`, which is appended before the loop.

**(2) `notice_once`.**
- Equal words stay quiet at every look: the `told_once` tests passed, and my probes showed no repeat for equal words.
- Notices saved by the old code already carry `detail`, because the old code added it after its check. So equal words match those too (read at `:490-492`).
- A changed diagnosis is told once, and is told again only if its words have never been told for this approval (NIT 1).
- Callers with the code PROMOTION_UNFINISHED:
  - `agents/watcher_trigger_approval.py:1004` (first look, `code` chosen at `:1002`)
  - `:1111` (`_recover_swaps`)
  - `:669` passes `launch["reason"]`, which is the bare code `INTERRUPTED_BEFORE_HANDOFF`, never PROMOTION_UNFINISHED.
- At `:1004` and `:1111` the detail and the action are the same for the same Step 6 diagnosis: `told_once` gave a single notice over 3 looks, and `[raises]` also does after the sentence change.
- **Words that can change from look to look by themselves:** I found no clock time, counter, process number or temporary path in the Unfinished texts of `_finish` (`:231-305`) or of `_step6_missing`. They change only when the files or the fault change. Three things can still vary:
  - (a) The last log line of Step 6 (`step_reason_lines`, `agents/watcher_agent.py:199`) on the "did not start" road. Step 6 is run again at every look, so if that line holds a run id or a duration, a notice is added at every look while the fault lasts: at most one per look. Step 6's freshness check is bypassed by `force_steps={6}`. Preflight texts are lists of hosts or files (`preflight_check.py:523-618`); a list of unreachable hosts can vary on a flaky rig.
  - (b) A clone or `_child_states` `OSError` names the one file that failed. `shutil.rmtree` can fail on a different file at each look, giving at most one notice per look until the clone is gone.
  - (c) If writing the STEP6 line fails (`:390-395`, a warning only), Step 6 is started again at each look, and its words can differ each time.

  I did not measure how often a WATCHER look happens.

**(3) The Step 6 sentence.** The later look now writes `Step 6 returned no result (Type: msg)`. That is the first look's text, `agents/watcher_dispatch.py:830` (`f"Step {step} returned no result{raised}"` with `raised = f" ({type(e).__name__}: {e})"`, `:824`). The sentence is true: `run_step` raised, so there was no result. `test_step6_that_does_not_run_is_told_once[raises-*]` checks it, and planted fault 3 fails that test.

**(4) Anything else different?** No. The delta changes only `launch["reason"]` text and the fields of the notice match. I found no code that branches on a reason starting with this code (`grep '["reason"]\|get("reason")' agents/*.py`). The places that read it:
- `cut` (`:341`)
- `_reconcile` (`agents/watcher_trigger_approval.py:673-675`), which keeps a reason that recover wrote
- the loop note (`agents/watcher_loop.py:3590-3606`), which shows it

Recovery, files, journal lines, the charge (`_charge_cycle`) and the `continue` are untouched. The 63-test selection and the whole file (330) pass on the package.

**(5) Planted faults, each caught or not:**

| Fault | Result | Log |
|---|---|---|
| F1: reason line → `pass` | caught: `test_a_later_look_tells_its_own_diagnosis[False,True]` | `fault1_no_reason.log` |
| F2: detail not in the match (`fields["detail"] = detail` → `pass`) | caught: same 2 tests | `fault2_no_detail_match.log` |
| F3: old Step 6 sentence | caught: `test_step6_that_does_not_run_is_told_once[raises-False]` | `fault3_old_sentence.log` |
| F4: guard → `if True` | **not caught**, selection and whole file (GAP 2) | `fault4_whole_file.log` |

## Tried and found right
- The requested selection `-k 'later_look or told_once or read_faults or half or kill'` gave 63 passed (`run1_selection.log`).
- Notices saved by the old code still match.
- The first-look and later-look Step 6 words are equal.
- No new notice appears for equal words.

## Not tried
- The whole test list (left to the lead).
- `test_hash_fields_b7_b9_b10_b11`: not run, **left to the lead**.
- Any other test file.
- A real Step 6 log.
- How often a WATCHER look happens.
- `LoopRunner._watcher_retrain` on this road.

## Cleanup
- I removed `/tmp/s991a_tree`, `/tmp/s991a_fix`, `/tmp/s991a_rc.orig` and `/tmp/s991a_wta.orig` by name.
- pytest's own `/tmp/pytest-of-michael/pytest-*` folders were left, because I cannot tell them apart from other sessions' with certainty.

## Files here
- `ATTACK_s991a.md`
- `proposed_s991a.diff`
- the logs `run1_selection.log`, `run2_probes.log`, `run3_fix_whole_file.log`, `fault1_no_reason.log`, `fault2_no_detail_match.log`, `fault3_old_sentence.log`, `fault4_whole_file.log` (see `SHA256SUMS`)
- `probes_s991a.py.txt`, the probe text (it was appended to the test file in the temporary tree only)
- `SHA256SUMS`
