# X-ONE-DATASET R2 - Alpha reply to Beta round 1: CODE review before commit (one builder for the two history files, and the Step 3 guard; audit finding B2, pieces R1 and R3)

2026-12-11. Build agent s287a; fix rounds s295a and s297a after attack s293a, and s300a after attack s299a. The lead filled the s300a entries and the staging line on 2026-12-12 at 08:3x PST. Nothing committed, pushed or launched. No GPU, rig, ssh, network or relay.
**The real rigs were not tested. Nothing here measures hit rate.**

## Prior record

**Searches run** (2026-12-11, worktree s287a at `f1fb8ca`; `/bin/grep -rlF` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`):
- "ls -td", "newest folder", "train_at_merge", "results folder": no hit outside this thread.
- "ready mark": three exchange files on other threads (miner skip switch, relay check, PWC stage 1); not this subject.
- "freshness skip": six Beta reviews on Step 5, W2, W3, B94 and Step 0; none about Step 3's history inputs.
- "execute_learning_loop": `docs/CHAPTER_13_AUDIT.md:99`, `:109`, `:441` (no-op and cooldown findings), and the X-B109-LIMITS R1 request `:141` ("`chapter_13_triggers.py:717-725` treats a refused start as a success").
- "process exit": hits on other subjects (Chapter 7, volume limit, PWC backup, Step 1 resume).
- Read: Beta's R1 review (whole), the R1 request, `READY_s277a.md`, `CHECK_s283a.md`, the owner's ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` lines 490-600.

| Item in this reply | Label |
|---|---|
| Q9 / open point 2 (B5), the results folder | ALREADY RECORDED (R1 request, open point 2). Fixed here |
| Q10, the record written before the merge's read | NEW (Beta R1). Fixed here |
| Q7, WATCHER's command exit 0 | NEW (Beta R1). Proposed, hand-landed file |
| Q7, Chapter 13 false success | ALREADY RECORDED (X-B109-LIMITS R1 request `:141`) |
| Finding 1, B137 order | ALREADY RECORDED (owner 08:57, 09:21) |
| Finding 3, refused start and freshness skip | NEW (Beta R1). Part fixed, part proposed |
| Q1, Q2, Q3 | Q2 ALREADY RECORDED (row B-2); Q1, Q3 NEW, deferred by the relay |

No item CHANGES A RULING. **Not searched:** `docs/TODO_CONSOLIDATED.md` (off limits to this agent; rows are cited from Beta's review and the ruling file), ser8, the private repository, Drive, the rigs, git history.

## Request

- **Review class:** BEFORE COMMIT. Step 3's launch path, for runs that count, and coordinator code (`scripts_coordinator.py`, this round).
- **Base commit:** `b7a0bc0`, the current main. The package was built on `5aea377`; none of its 14 files changed between `5aea377` and `b7a0bc0`, and it applies cleanly to `b7a0bc0` (both checked by the lead). The package is s287a's (`package_s287a.diff`, sha256 `8c37f8ce60d6f6ddde6db43cba1b450c93f76327a1c44b35445e56af1df85029`, made on `f1fb8ca`), plus s295a's round (`package_s295a.diff`, sha256 `f21f47153e93e462d111faa869799f3026927c190e26f5fd7caadc1bbce2446a`), plus s297a's round, plus s300a's round after attack s299a (B1: the WATCHER set-id refusal is checked after the EXIT trap; B2: the written-folder stop names its folders in the details; s299a's attack file and a copy of it pointed at this reply). Whole package against main: `docs/drafts/one_dataset_b2_20261210/package_s300a.diff`, sha256 `13fa7d8a4deecb82d7bd03c2f53ae9721b97879da8a1397ec3dc96a6ec470721`, also in `SHA256SUMS_s300a` beside it.
- **Where the work is:** `/home/michael/tfm_worktrees/onedata-20261212`, a clone of `b7a0bc0` with `package_s300a.diff` applied and uncommitted (its files match `SHA256SUMS_s300a`). The round records of s287a, s293a, s295a, s297a, s299a and s300a are copied in, untracked, under `docs/drafts/one_dataset_b2_20261210/`.
- **Changed after the attack:** s295a: `run_step3_full_scoring.sh`, `tests/test_step3_history_guard.py`, new `tests/test_s295a_lock_and_trap.py`, the attack's file `tests/attack_s293a/test_s293a_attacks.py` (unchanged copy). s297a: `scripts_coordinator.py`, `run_step3_full_scoring.sh` (one message and one comment), `tests/test_step3_history_guard.py` (the coordinator stand-in), `tests/test_step23_runtree_endpoints_proof.py` (one name pattern), new `tests/test_s297a_run_dir.py`. s300a (after attack s299a): `run_step3_full_scoring.sh` (B1: the WATCHER set-id refusal moved after the lock and the EXIT trap, `:137-145`; B2: the written-folder stop's What to do ends at character 488, `:893-896`), the attack's file `tests/attack_s299a/test_s299a_attacks.py` (unchanged copy) and `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` (a copy pointed at this reply's path and line numbers; the lead read the difference: only the reply path, the cited line numbers and the words for Finding 3 and Q9 changed).

| File | sha256 |
|---|---|
| `agents/watcher_loop.py` | `5107df5869861000c6d77f19e3567757e7672ca4c0ebee110a7ba7b2d0fa863b` |
| `run_step3_full_scoring.sh` (s287a, s295a, s297a, s300a) | `0efab6ce29ad285274cf7f1f0565e2c486352863ae1de2d1d8d212eb2bf6ef5e` |
| `scripts_coordinator.py` (s297a) | `51702d33a8c779846f8867c59f9491a4eb6847b4c8ed1ae7e420af7c6e0d674a` |
| `tests/attack_s293a/test_s293a_attacks.py` (new, the attack's file unchanged) | `b7ad7997469da02ab677f788ebbb140f2bd055d30df7b1796f84c637585f3bd9` |
| `tests/attack_s299a/test_s299a_attacks.py` (new, attack s299a's file unchanged) | `9c09db43e368bea397ecd25a3e9d308bd3c983cfe63f85b1eb8e03316419322f` |
| `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` (new, s300a: the same file pointed at this reply and its current line numbers) | `b989d9a5448cc483ae87cd81f277d35a86ee55568a00dee9a443656a7a4cb07e` |
| `tests/test_dataset_histories.py` (new) | `5a32f5efc03cf82b23363af5097c8fe1562ffc3a96ae4729893d10cc49670c87` |
| `tests/test_item4b_input_binding.py` | `a37bc85c10be2ab7473284013ca806e952b38b827f7a4f8efae20fe98255dd08` |
| `tests/test_s295a_lock_and_trap.py` (new, s295a) | `d9311a1ba24b5c2ed9455ee9d87f0e30537ec40795edfdda2db529dbd7d9130c` |
| `tests/test_s297a_run_dir.py` (new, s297a) | `3d2a4f879732945bee526b0b21cf5d243dc22b1ec81d6f3d6df55bc712f6460d` |
| `tests/test_s50c_c5_c1.py` | `ff0de85bd091877495f6460d3f8a8d30127ef9ec89e7991b4fd86fa18af4be73` |
| `tests/test_step23_runtree_endpoints_proof.py` (s297a) | `f821692db341be0f3ed8fc1c3ea0a968788d84d47d5a3f4af4294c8d205cc504` |
| `tests/test_step3_history_guard.py` (new; s287a, s295a, s297a) | `942c1de3473af6a067a5d14b9086240e4a81e36345c3efb1a01e4c99a88f67ff` |
| `utils/dataset_histories.py` (new) | `3d80c6cbacbb6578f103614b34771535a90359f1b3d9110e790cfaf334260c68` |

Each claim below was checked on my own fixture before anything changed (`docs/drafts/one_dataset_b2_20261210/verify_s287a.py`; results in `READY_s287a.md`).

## Answers, in round 1's order

**Finding 1 (B137 order). Agreed.** The R1 request left out the owner's 09:21 follow-up. Verbatim (`OWNER_RULING_four_track_lanes_20261209.txt`, 2026-12-11 09:21):

> Correct, B137 was sized; my line was out of date. Your reading is
> right: no interim, B137 goes ahead alone after the one-dataset
> package lands.

So: no interim restart. B137 is a requirement for switching B109 on (08:57), not for landing this package. Nothing in this round touches B137.

**Q1 (THEORETICAL, deferred). CONFIRMED.** `verify_histories` paused between its train and holdout reads, the folder rebuilt with other train bytes and the same holdout: it returns `ok` while the folder holds the new train file (`utils/dataset_histories.py:200-224`). Clean main has no builder. Not changed here: it belongs to piece R2, which must keep the checked pair stable through use or hand over the checked bytes. Row: R2's own (new row if R2 has none yet).

**Q2 (SUGGESTION). Not changed.** Recorded as row B-2 (overlapping preloads on one host). The guard cannot promise the jobs open only the checked bytes while another start can preload; R1 request open point 1 says the same.

**Q3 (THEORETICAL, deferred). CONFIRMED.** `scoring_jobs.json` rewritten between its write and the coordinator's read, every job naming another train file: the worker opened the other bytes, exit 0, `matched: true` for the default pair. Clean main: also exit 0, no record. **Size of the fix:** a run-specific job file (made with `mktemp` in the run folder, its sha256 taken at generation and checked again after the jobs) is about 15 lines of `run_step3_full_scoring.sh` (the six places that name `scoring_jobs.json`, and the item 4b read at the merge), plus fixture updates in the guard, item 4b and stale-chunk suites. No hand-landed file. Its own Beta round (launch path). New row.

**Q4 (NO OBJECTION).** Recorded. The 08:53 rule stands.

**Q5 (SUGGESTION). CONFIRMED and changed.** Only a used rig's `.ready` removed after scoring, both history copies right: exit 3 as `copies_gone` (s277a). Clean main: exit 0, no check. The refusal stays. The case is now its own value, `ready_gone`, with its own words: "the ready mark of the history copies on X is gone after the jobs; both copies there still hold the right bytes, but a reload that stopped part way is not ruled out, so what the jobs there read is not proven" (`run_step3_full_scoring.sh:1010-1011`, `:1033-1035`). Gate: `check_copies_gone_is_not_a_mismatch`, case `ready`.

**Q6 (SUGGESTION). Changed as asked.**
- The put-back advice names the keys: "put back the ones with history_inputs.train.sha256 and history_inputs.holdout.sha256 in <manifest>" (`:1059`).
- No manifest: "compare the manifest path scripts_coordinator.py printed in this run's output with <this run's folder> and read that output for why it is missing" (`:1063`). With the Q9 fix the folder is this run's by construction, so the second cause Beta names (Phase 4 picking another folder) is gone.
- Silent rig: "WATCHER's preflight blocks Step 3 while a rig is silent unless the preflight is missing or stops on an error, and a start without WATCHER leaves a silent rig out when another machine answers" (`:1040`). Both halves read at `agents/watcher_agent.py:2429-2431` (module missing) and `:2463-2465` (an error proceeds).
- Lengths, measured again on this package (`alert_length_s300a.sh`, run names in the new form with 8 random hex characters): the longest "What to do" ends at character 575 of WATCHER's 600 (both files removed, manifest form; 566 with the old names). The other forms: both files changed 537, one removed and one changed 556 (manifest form; the "this run's output" forms 430 to 468); the same six with a 111-character run folder 368 to 513; `ready_gone` and `no_answer` with 7 rigs 522; no manifest 353; the lock refusal 414 (111-character run folder); two folders made 239; a written older folder and none made 488 whatever the number of folders (the names are in the details since s300a; before, two such folders ended it at 601); no folder made 220; the coordinator's existing-folder refusal 327 (relative folder) and 438 (111-character run folder); the three pre-dispatch guard lines 311, 321 and 493 (a 111-character run folder; they name a path before "What to do", so a longer path moves the end). The recovery direction stays before the details in every form. The WATCHER set-id refusal (154 characters) has no "What to do" and is unchanged.

**Q7 (LIVE). CONFIRMED. Not in this package (hand-landed file).**
- WATCHER's command: `run_pipeline` returns `None` at its normal end, also after a halted step (`agents/watcher_agent.py:4539-4552`); `main()` exits non-zero only on `loopback_start_refused` (`:5523-5526`), otherwise it falls through to exit 0. My fixture (CLI `main()` with a stand-in pipeline that halted) returned normally: process exit 0. Clean main: the same code.
- Chapter 13: `execute_learning_loop` ignores `run_pipeline`'s result, resets the cooldown and returns True (`chapter_13_triggers.py:715-725`); my fixture: True, cooldown saved once. ALREADY RECORDED in X-B109-LIMITS R1 (request `:141`).
- Proposed as its own package, P-Q7: `run_pipeline` returns an outcome (`success`, `failed_step`), `main()` exits non-zero on a failure, `execute_learning_loop` counts only a finished run. Files: `agents/watcher_agent.py` (hand-landed), `chapter_13_triggers.py`. About 15 lines. Failing tests: `docs/drafts/one_dataset_b2_20261210/proposal_s287a_watcher_tests.py` (P1, P2; red today). New row; P2 joins the X-B109-LIMITS item.

**Q8 (SUGGESTION). Done.** The late-merge gate now asserts the record (Q10 below). Beside the assignment-count gates: `check_this_runs_folder_only`, an earlier start's folder with the same seeds, the same job count (asserted) and a later date.

**Q9 (LIVE). CONFIRMED and fixed.** Fixture: an earlier start's folder, same seeds, same job count, dated one hour later. s277a: exit 0, all 3 merged rows from the older folder, and the older manifest gained `history_inputs` with `matched: true`. Clean main: the same merge, exit 0, no record.
Fix (`run_step3_full_scoring.sh:206-221`, `:846`, `:873-903`): before dispatch the script lists the results folders and each manifest's inode and change time. After the jobs, this run's folder is the one folder that did not exist before the jobs were sent. Exactly one new folder and no older folder written: used for the pull, the after-jobs check, the record and the merge. No new folder, more than one, or an older folder whose manifest was written while the jobs ran: exit 1, nothing merged, and the EXIT trap (`:118-136`) removes any earlier `survivors_with_scores.json`. A folder that was there before is never taken. "The newest by date" is gone. This closes open point 2 (B5). The coordinator now changes (s297a, owner 2026-12-11 20:29): it names each start's folder with the date, time and 8 random hex characters (`new_run_id`, `scripts_coordinator.py:217-224`) and creates it with `exist_ok=False` before any node folder or job (`claim_run_dir`, `:227-240`, called at `:870-871`); a folder already there is refused, rc 2 (`:1529-1531`). So the written-older-folder stop is a second line. Gate `check_this_runs_folder_only` (three cases; red on s277a) and four wrong builds.
Limit: a second coordinator that writes into this run's folder during the jobs is not told apart (row B-2's two-starts case).

**Q10 (LIVE). CONFIRMED and fixed.** Fixture: the train file replaced, or removed, after the shell's record and before the merge's read. s277a: exit 3, no aggregate, record `matched: true` with the old digest, both times. Clean main: no record and no check.
Fix: the shell's record is never `true` (`:1074`; `not_confirmed` = "the merge has not read the train history yet", `:1080`). The merge writes its own read into the record (`:1192-1243`): a change, `matched: false`, the read digest and a `mismatch` text; unreadable, `matched: null`, digest null, a `not_confirmed` text; a match, `matched: true` and the digest. The step passes only after that last write; if it fails, exit 3 and the record stays "not proven". Gate `check_merge_uses_the_checked_bytes` now asserts the record in all four cases (one new: the record cannot be written).

**Finding 3. CONFIRMED in part fixed, in part proposed.**
- Refused start with an earlier `survivors_with_scores.json`: s277a left it (exit 3). Clean main does not refuse. Decision by the package's own rule (s89a removes it after a refused merge): a start the guard refuses now removes it too, so a later `--start-step 4` cannot take it as this run's. A dry run writes nothing and keeps it. Since s295a one EXIT trap does this (`:118-136`): any non-zero exit after the lock removes the file, whatever stopped the run (the guard refusals, the s109f use-time re-check at `:810-819`, the preload, the coordinator, the pick of this run's results folder, the merge, Phase 6); a signal does the same (`:128-132`). Since s300a the WATCHER set-id refusal (exit 2) is checked after the trap (`:137-145`), so it removes the file too. Exceptions: a dry run; a start refused by the lock (`:113-117`), which leaves the running start's file; and SIGKILL (Stated limits). Gate `check_refused_start_drops_old_result`.
- WATCHER's freshness skip: CONFIRMED with the real `run_step` (stand-in preflight): Step 3 given other histories returns `skipped` because the default inputs are older than the earlier aggregate (`agents/watcher_agent.py:2596-2621`); the history params are merged after (`:2639-2650`). Removing the file on a refused start does not reach this: the skip comes before Step 3 runs. Proposed as P-F3: for Step 3, a skip needs the earlier aggregate's recorded history hashes to equal the effective histories' (given or default); else Step 3 runs. Files: `agents/watcher_agent.py` (hand-landed), and Step 3 recording the aggregate's sha256 beside `history_inputs` (`run_step3_full_scoring.sh`, about 10 lines). Failing test P3 in the same file. New row.

## Evidence

Round s300a (after attack s299a), one suite at a time, `5aea377` + the whole package, CPU only:

| Suite | Result |
|---|---|
| `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` | 11 passed |
| `tests/attack_s299a/test_s299a_attacks.py` (the attack's file, unchanged) | 2 passed, 9 failed: each failure reads s297a's reply path or its old line numbers |
| `tests/attack_s293a/test_s293a_attacks.py` | 4 passed, 1 failed: A2, the stated limit |
| `tests/test_s295a_lock_and_trap.py` | 3 passed |
| `tests/test_s297a_run_dir.py` | 8 passed |
| `tests/test_dataset_histories.py` | 60 passed |
| `tests/test_s50c_c5_c1.py` | 8 passed |
| `tests/test_step3_history_guard.py` (alone) | 131 passed |
| Not run in this round | `tests/test_s57f_step23_fixup.py` (about 18 shells; it pins B1's ordering) and the runtree proof: both go in the full fresh-copy proof, which this package needs because Step 3 and the coordinator are shared paths |

Round s297a, one suite at a time, `5aea377` + the whole package, CPU only:

| Suite | Result |
|---|---|
| `tests/attack_s293a/test_s293a_attacks.py` (the attack's file, unchanged) | 4 passed, 1 failed: A2, the stated limit below. A1 passes: the second start's coordinator refuses the existing folder, rc 2, and the earlier manifest is byte-identical |
| `tests/test_s295a_lock_and_trap.py` | 3 passed |
| `tests/test_s297a_run_dir.py` (new) | 8 passed; all 8 red on `5aea377` + s295a's package |
| `tests/test_dataset_histories.py` | 60 passed |
| `tests/test_step3_history_guard.py` (alone) | 131 passed (13 min 56 s) |
| `tests/test_step23_runtree_endpoints_proof.py` (its name pattern changed) | 19 passed, none skipped |
| `tests/test_s50c_c5_c1.py` | 8 passed |

Round s287a, on `f1fb8ca` + s287a's package (kept for the record):

| Suite (one after another, `f1fb8ca` + package) | Result |
|---|---|
| `tests/test_step3_history_guard.py` | 131 passed (gates, whole-path tests, 16 new and all older wrong builds) |
| `tests/test_dataset_histories.py` | 60 passed |
| `tests/test_s50c_c5_c1.py` | 8 passed |
| `tests/test_item4b_input_binding.py` | 34 of 34 gates, 32 of 32 mutants |
| `test_s255a_routes.py` | 7 passed |
| `test_s255a_differences.py` | 63 passed (one expected text follows Q5) |
| `test_s268a_attacks.py` | 45 passed |
| `test_s247a_pinned.py` (Beta's Q9 test) | 9 passed, 5 failed. On s277a: 8 passed, 6 failed. `test_older_run_folder_is_merged` is the one that turned; the other five fail the same way on s277a and are not touched by this round (the rig put-back B1, the lost rig's jobs B137, three default-record cases) |

Wrong builds: the guard suite's list holds 16 new ones this round; all red. The changed and new gates are red on the s277a script (`before_s287a.py`).

Attack s293a (2026-12-11): Q10, Q5, Q8 and the `:975` advice (s283a's label; the put-back advice, now `:1059`) hold. Q9 is not closed for a reused run id: the coordinator names its folder by the second, so two starts in one second (or a repeated clock hour) share one folder and Step 3 merges with exit 0; and the use-time re-check's refusal (exit 3) keeps the earlier `survivors_with_scores.json`; failing tests in `tests/attack_s293a/`.

Fixed after the attack (s295a, `run_step3_full_scoring.sh` only): a run takes only a results folder that did not exist before its jobs were sent, and stops (exit 1, nothing merged) when an older folder's manifest is written during the run; one Step 3 at a time per run folder (`flock -n`, a second start is refused at once); one EXIT trap removes `survivors_with_scores.json` on any non-zero exit except a dry run. Still red in the attack file: A1's last check (the coordinator itself overwrites the reused folder's manifest; only `scripts_coordinator.py` can stop that) and A2 (its stand-in rewrites the chunks inside the coordinator, after its manifest; the lock stops a real second start).

Fixed after that (s297a, owner ruling 2026-12-11 20:29: "each start gets its own results folder, and the coordinator refuses if that folder already exists (no exist_ok on it)"): `scripts_coordinator.py` names each start's folder `<output-dir stem>_<YYYYmmdd_HHMMSS>_<8 random hex>` (`new_run_id`), and before it makes any node folder, clears any cache or sends any job it creates the local folder its manifest goes into with `exist_ok=False` (`claim_run_dir`). A folder that is already there: `ERROR: ... What to do next: ...`, rc 2, nothing written into it. Under `--preserve-paths` (Step 2) nothing changes: no run folder, no manifest, as before. Step 3's "no new results folder" stop stays as a second line; its text now says that only another process can have written the older folder. The guard suite's coordinator stand-in makes its fixed-name folder through the real `claim_run_dir`, so a second start in one test tree is the same-name collision and is refused. A1 now passes.

## Stated limits

- **A2 (attack s293a), stated limit by the owner's ruling of 2026-12-11 20:29 ("A2: stated limit in the reply").** The result files can be rewritten from inside a running coordinator after it finishes writing them. In that case no second Step 3 runs, so the lock cannot see it, and the shell cannot check those files: it has no view between the coordinator's writes and its exit. A real second start in the same run folder is refused by the lock (`tests/test_s295a_lock_and_trap.py::test_lock_refuses_a_second_start_without_waiting_or_touching_anything`). The attack's test `test_a2_same_second_concurrent_start_shares_the_one_folder` stays red on purpose.
- The run folders on the rigs are still made with `mkdir -p` over ssh (`scripts_coordinator.py` `_create_output_dirs`). Only the local folder, the one the manifest goes into, is made with `exist_ok=False`. A rig folder of the same name would need the same 8 random hex characters.
- The lock is an advisory `flock` on a local file (s295a): it does not stop a process that is not Step 3, and does not cover two run folders that share one ramdisk (row B-2's ramdisk half, unchanged).
- SIGKILL cannot be trapped: a `kill -9` leaves an earlier `survivors_with_scores.json` (as before).

## Questions for Beta (round 2)

**Q1. The results folder.** Can any realistic single start make Phase 4 take a folder that is not its own, or refuse its own good run, with the rule at `:873-903`? Is exit 1 (not 3) right for "no folder / two folders"?

**Q2. The merge's record.** After `:1192-1243`, can the step end exit 0 with a record that is not `matched: true`, or end with `matched: true` when the merge read other bytes?

**Q3. The refused start.** Is removing an earlier `survivors_with_scores.json` on a refused, non-dry start right, or should it be kept and marked instead?

**Q4. The texts.** Are the Q5 and Q6 sentences now true on both routes?

**Q5. Holding the commit.** With Q7 and finding 3's freshness skip as separate packages in hand-landed files, does any LIVE objection still hold this package?

**Q6. The coordinator's run folder.** Does `new_run_id` plus `claim_run_dir` (refuse, rc 2, before any node folder or job) close A1 for the real coordinator? Is leaving `--preserve-paths` (Step 2) and the rig folders as they were right?

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.
