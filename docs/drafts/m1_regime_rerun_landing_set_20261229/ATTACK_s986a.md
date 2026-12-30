# ATTACK_s986a — the regime rerun, the last correction (Beta R3 Q1, Q3, finding 2; owner 2026-12-29 6:37 AM)

**BREAK 0, GAP 2, NIT 1. The package can go on after the two-line correction in `proposed_s986a.diff`. Without it, its own new test for the owner's rule fails (measured), so that rule has no working test.**

Base: `c4d76518` (first command answered `c4d7651`). Main: `c4d76518`. Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s986a_inputs` gave rc 0 with no output, so every file matched.
Proof and scratch folders: `/tmp/s986a_tree` (git archive + package, its own git folder), `/tmp/s986a_watcher_loop.orig`, `/tmp/s986a_watcher_loop.proposed`, `/tmp/s986a_test.orig`. All four removed at the end of this job (checked by `ls`; no process was using them). pytest's own `/tmp/pytest-of-michael/pytest-9xx` folders are shared with other jobs and were not touched.
Left to the lead and not run here, as the brief says: `test_hash_fields_b7_b9_b10_b11`, which killed a job on 12-28. None of the forbidden files was run.

## Prior record

Searches run (worktree at `c4d7651` with the package applied):
- `grep -rln "REGIME-RERUN\|B236" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`: hit only in `docs/TODO_CONSOLIDATED.md`.
- `ls docs/exchange/*/ | grep -i REGIME-RERUN`: the R1 to R3 Alpha requests and the R1 to R3 Beta reviews.
- `grep -n B236 docs/TODO_CONSOLIDATED.md`: row B236 (`:652`) and its notes (`:11`, `:37`, `:39`). `ls docs/drafts | grep -i regime`: `m1_regime_rerun_map_s892a` (the map of this build).
- Read by section: `~/s986a_inputs/in/X-M1-REGIME-RERUN_R3_BETA_REVIEW.md` (table, Q1, Q3, finding 2 headings), `delta_since_r3.diff` in full.

Documents that already decide or record this subject: row B236 (`docs/TODO_CONSOLIDATED.md:652`, item 27, the full rerun in practice in a copy, map s892a); Beta R3 (`docs/exchange/from_beta/X-M1-REGIME-RERUN_R3_BETA_REVIEW.md`, Q1 OBJECTION LIVE, Q3 SUGGESTION, finding 2); the owner's words of 2026-12-29 6:37 AM (quoted in the brief).

Labels: GAP-1 (the owner-rule test is red) **NEW**. GAP-2 (the refusal text does not say what to do) **NEW**. NIT-1 ("nothing was written" after a put-back that moved files) **NEW** for this road; the text itself is the existing `_record_refused` text (`agents/watcher_loop.py:2401-2410`), **ALREADY RECORDED** as item 27's refusal. Nothing here **CHANGES A RULING**.

Not searched: the host outside this worktree, the ser8 archives, the private repository, project files that are not in the repository, `docs/CHAPTER_*` and `docs/*_AUDIT.md` (this is a five-question read of a 23-line delta), and `logs/e2e_session/`.

## Findings

### GAP-1 — the package's own test of the owner's rule fails at its first read (measured)
- `tests/test_s965a_regime_leftovers.py:169` (package): `(game.out / WINDOW).read_bytes()` before the first rerun. In the `rerun(tmp_path, monkeypatch, 3)` game, the live folder has no `optimal_window_config.json` before the first rerun. Its stand-in Step 1 runs only in the copy (`tests/test_practice_loop_item54.py:2245-2250`).
- What happens: `FileNotFoundError` at line 169. The test never reaches the code it is meant to guard. Run 1 gave 10 passed and 1 failed (`log_s965a_package.txt`).
- What it means: the owner's rule, "PUT_BACK only when every file is there again with its recorded sum", has no passing test in the package. A test that is red at landing would also fail the targeted proof.
- Smallest correction (in `proposed_s986a.diff`): take the window when it is there, else note that it was absent. Afterwards, restore it by writing it back, or by removing it when there was none. This also tests the "file that did not exist before" road of Q3. Tried: with the correction the test passes (`log_proposed_owner_rule_test.txt`). With the `if wrong:` check turned off (`if False:`), it fails (`log_fault3_no_wrong_check.txt`), so the test really guards the rule.

### GAP-2 — the refusal names the file but not what to do (by reading; the corrected test checks the new text)
- `agents/watcher_loop.py:3790-3791` (package) together with `_record_refused` (`:2401-2410`). The person reads "not the old file again, by the sums in swap-regime-X.jsonl: optimal_window_config.json". Then: "Put <live path> back exactly as it was, or make it readable again". Then: "If the file cannot be put right: start a new practice workspace".
- Inputs: the case GAP-1 tests. The window was absent before the rerun, and somebody wrote one by hand after the kill. "Put it back exactly as it was" here means "delete it", and the text does not say so. When the file was there before, the old bytes usually still lie beside it as `.<name>.before`, because the refusal comes before `_remove_clone`. The text does not say that either. A person who cannot work out what "as it was" means is led to the last line, which tells them to give up the workspace.
- Can the person do what it says: only by guessing. The words are true but not sufficient.
- Smallest correction (in `proposed_s986a.diff`, three lines): for each wrong file, say one of these:
  - "there was none before; remove it" when there was no file;
  - "the old one is .<name>.before; rename it to <name>" when that file holds the recorded sum;
  - otherwise "its old sha256 is …".

  Tried by the corrected test, which asserts the "remove it" text on its road. The whole file passes on the proposed state (11 passed, `log_s965a_proposed.txt`).

### NIT-1 — "After this error no step was run and nothing was written" is not quite true on the new road
- `agents/watcher_loop.py:2404-2405`. On the `wrong` road, `_put_back` (`:3786-3787`) has already moved the other files back before the refusal. No step ran, which is true, but files were moved. The moves are the right ones, they repeat harmlessly at the next start, and no PUT_BACK line is written. No record is untrue. Not corrected: this text is shared by every record refusal.

## The five questions

**1. Is Beta's Q1 closed? Yes, by reading and by run.** For any journal, `left` is cleared at each `REMOVED` (`:3779-3780`). A rerun that went well ends `REMOVED, CLONE, COPIES, REMOVED`, so it no longer claims the `.before` files of a later swap with the same names. Two such journals, or an item 26 journal (`CLONE, CHECK, COPIES, PROMOTING, PROMOTED, REMOVED, STEP6`; `agents/retrain_check.py:616,714,723,93`), likewise claim nothing.
Measured: `test_r3_q1_a_second_rerun_without_its_own_list`, with "journal gone" and "COPIES line torn", passes. Every start returns 2, nothing is put back, no PUT_BACK line or seal is written, and with the journal back the old files are back by sum at the old model's seal.
Planted fault 1 (the `elif REMOVED: left = []` deleted): both cases fail (`log_fault1_no_removed_reset.txt`).
I did not run "after two that went well" or "an item 26 retrain went live in between". By reading they are the same case: each of those journals ends in REMOVED, and `left` is a fresh list for each journal.
Removing the old exclusion of the own journal is harmless. The own journal either has COPIES (then no journal is read at all) or has none, and then it adds nothing to `left`.

**2. Who owns a leftover?** `.before` files are made only by `_copy_beside` (`agents/retrain_check.py:126-148`), after a COPIES line. They are removed only by `_remove_clone` (`:83-93`), which deletes them by the COPIES names before it writes REMOVED. So "from COPIES to REMOVED" is exactly the lifetime of a journal's own `.before` files.
- A false owner needs an earlier journal with COPIES and no REMOVED, plus a lost or torn own journal for a later swap of the same names. Two ways to get such an earlier journal, both by reading:
  - a regime cycle stopped as `partial_seal` or `readback_mismatch` (`:2470-2475`, before `_regime_close`). Its advice is to start a new workspace (`PRACTICE_RECOVERY_REASONS`, `:650`), so no later rerun follows in that workspace;
  - an item 26 promotion left `Unfinished`. The next look finishes it (`agents/retrain_check.py:311-339`).

  I found no honest order of events that keeps such a journal open while a later regime rerun runs and also loses its journal. Not proved by a run.
- No owner for a real leftover: a kill in the middle of `_remove_clone` leaves COPIES without REMOVED, so the owner stands until the next start finishes the removal. Item 26's `_remove_clone` failure is logged and redone at the next look (`agents/retrain_check.py:739-742`, `:338-339`). I found no road on which a real leftover has no owner.
- Finding 2 (the pin): `pin_path_for` gives `optimal_scorer_config.pin.json` in the same folder (`utils/step2_config.py:118-121`), so the `root.glob(".*.before")` search covers the pin's `.before`. The test now uses the real pin name (`tests/test_practice_loop_item54.py:2319-2322`). Closed by reading.

**3. PUT_BACK only when every file is back. No healthy practice is refused on any road I could find.**
- A rerun that failed at Step 6 after its files went live: Step 6 writes none of the swapped files. `prediction_generator.py` has no database code (grep). The only other writer of `prng_analysis.db` is Chapter 13's sealed write-back in the grade phase (`chapter_13_orchestrator.py:418-420`, `agents/watcher_loop.py:3214`), which comes before the decision of the same cycle, and the next cycle's grade comes only after the reconcile. So put-back restores every file and the check passes.
- A restart after PUT_BACK, or between PUT_BACK and REMOVED: `_put_back` skips files already old (`agents/retrain_check.py:167-168`), the check passes, and a second PUT_BACK line is written. Its reader uses `any(...)` (`agents/watcher_loop.py:2490`). The 19 regime and rerun tests of `test_practice_loop_item54.py` pass on the proposed state (`log_item54_regime_proposed.txt`).
- A file that did not exist before: `was` is None and `_put_back` removes the new one. If somebody wrote another one, it is refused until it is removed. Tested by the corrected GAP-1 test.
- A database somebody opened only to read: the bytes do not change. A database that took a row: refused until the old one is back. That is the owner's rule; with GAP-2 corrected the text says how to put it back.
- Is the text true? Yes, except NIT-1. Can the person do it? Only with GAP-2's correction.

**4. Beta's Q3: yes.** When the own COPIES list is there, `beside` is `[]` and the loop over the earlier journals runs over `()` (`:3772-3774`), so no earlier journal is read.
Measured: `test_r3_q3_an_earlier_journal_is_not_read_when_the_own_list_is_there` passes. Planted fault 2 (the journals read always) makes it fail (`log_fault2_reads_others.txt`).
When the own list is missing and leftovers lie there, a read error of an earlier journal raises before anything is written (`read_jsonl`, `:259-273`). That start is lost and the next one reads again, as Beta measured in R3. Not run again here.

**5. The owner's question.** No temporary limitation: the earlier journals are read only when the own list is missing and leftovers are there. No duplicate function: `_phase` (`agents/retrain_check.py:53-69`) follows CLONE and not COPIES, so it cannot be reused as it is. No performance restriction: one directory glob and nothing more when the own list is there. Fewer lines: the ownership loop could be written as a comprehension over the journals, saving about three lines with nothing gained in clarity. I propose no change there.

## What I tried and found right
- The package applies cleanly on `c4d7651`. Its new file has 11 tests: 10 pass on the package. The one failure is GAP-1. All 11 pass with `proposed_s986a.diff`.
- `test_practice_loop_item54.py -k "regime or rerun"` on the proposed state: 19 passed, 112 deselected, 6 min 20 s.
- Three planted faults, each caught by the matching test:
  1. no reset at REMOVED → Q1 tests fail;
  2. journals always read → Q3 test fails;
  3. the sum check turned off → the corrected owner-rule test fails.

## What I did not try
- The whole of `test_practice_loop_item54.py`, and the other changed test files (`test_b140_loop_staged_name.py`, `test_b161_sealed_write_back.py`). The delta does not touch their roads beyond `files_of`.
- A read error on an earlier journal when the own list is missing (Q3, second half), and runs of the two variants of Q1 named above.
- `test_hash_fields_b7_b9_b10_b11`: left to the lead, as the brief says.
- The decision edited by hand without `regime_search`: a stated limit, not worked on.
- No hit rate is measured here.

## Grep before each run
(running notes, as written during the job) (written as I went)
- Package laid on worktree with `git apply` (clean). Test tree: `git archive HEAD` + package in `/tmp/s986a_tree`, own git folder via gitenv16.sh.
- Grep of `tests/test_s965a_regime_leftovers.py` and `tests/test_practice_loop_item54.py` for `/home/michael`, `expanduser`, `Path.home`: no hit. Every "seal"/"ledger" hit is inside the made-up game under pytest's tmp_path. Both files may run.
- Run 1, package as given, `tests/test_s965a_regime_leftovers.py` whole: 10 passed, 1 FAILED (`test_put_back_is_written_only_when_every_file_is_the_old_one`, FileNotFoundError on `learner/optimal_window_config.json` at test line 169). Log: `log_s965a_package.txt`.

## Logs (in this folder)
`log_s965a_package.txt`, `log_fault1_no_removed_reset.txt`, `log_fault2_reads_others.txt`, `log_proposed_owner_rule_test.txt`, `log_fault3_no_wrong_check.txt`, `log_s965a_proposed.txt`, `log_item54_regime_proposed.txt`.
Every test ran in the foreground, one at a time, under `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 timeout 540`, with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`, `PATH` starting with `~/venvs/torch/bin`, and `PYTHONPATH=/tmp/s986a_tree/tests`. No job was killed for memory.

## SHA256SUMS
`SHA256SUMS` in this folder covers every other file here.
