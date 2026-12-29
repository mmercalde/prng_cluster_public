## Prior record

I repeated the six searches in request line 4 against tracked files at `e305c19` in the stated scope. Counts in order were 1, 3, 8, 5, 0 and 10. The request reports 12 for `loop_real_mode`. I could not reconstruct untracked files at that time. I also searched the owner logs, Four-Track documents, Beta rulings, proposals, chapter audits, TODO, drafts and exchange for B235, judged references, marker lookup errors, `lexists`, rollback, failed flushes and mixed-file notices. I checked the R1 and R2 records, `READY_s958a.md:7–22,43–57,103–114,144–157` and `ATTACK_s967a.md:10–33,43–63,85–115`. I did not search other hosts, private repositories or live runs.

**Finding 1 · ALREADY RECORDED governing sources omitted from the request's list.** The marker is a decision input under `AGENTS.md:177–181` and `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt:9–14`. Item 26 calls for reuse of the existing comparison in `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:87`. The same failed-lookup mechanism was reported for a different caller in `docs/exchange/from_beta/X-M1-SEAL-ON_R2_BETA_REVIEW.md:43–49`.

- **ALREADY RECORDED** — `CLAUDE.md:68–97`, `docs/TODO_CONSOLIDATED.md:547,649,651,654`, and `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8455,8465,8592–8594,8619,8626–8629`. The owner settled the model roles, held real draws and limited R3 to these corrections. R1 request lines 44–48 and R2 request lines 39–41 carry the earlier limitations.
- **NEW** — The replay promotion and false absence in Q1, and the two read failures in Q2. Nothing **CHANGES A RULING**.

# X-M1-MODEL-PAIR · R3 · Before commit · 2026-12-29

Main and review base were `c4d7651834e30c65e97e41535746cf7e499ca286`. Code anchors below refer to `/mnt/scratch/beta_copies/pair-r3d-20261229`. I computed staged tree `8c46966de238f3358de611024b73cfe76e97fe8a` in memory. The staged diff and supplied patch both hash to `34651444e8208df4d9e9fbcf658ef5c8b95a6a27d86ccfc04b4c50e917fb1bd8`. The earlier patch matched request line 18. Its added and removed source lines matched this one.

Main `git status --porcelain` at first read

```text
?? docs/exchange/to_beta/X-M1-MODEL-PAIR_R3_ALPHA_REVIEW_REQUEST_marker_words_and_checksum.md
```

Review clone `git status --porcelain`

```text
M  agents/retrain_check.py
M  agents/retrain_swap.py
M  agents/watcher_dispatch.py
M  agents/watcher_loop.py
M  tests/test_b140_loop_staged_name.py
A  tests/test_model_pair_workspace_s958a.py
M  tests/test_practice_loop_item54.py
M  tests/test_retrain_histories.py
M  tests/test_retrain_swap.py
M  watcher_policies.json
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Model selection | OBJECTION | LIVE — One failed lookup on an accepted replay request silently promoted the full-history refit and recorded an existing marker as absent. |
| Q2 · Recovery notices | OBJECTION | LIVE — A read error during rollback can produce a false flush diagnosis or report refusal with every new file already in place. |
| Q3 · Shipped value and autonomous practice | NO OBJECTION | — |
| Q4 · Reuse and performance | SUGGESTION | — |

## Q1 · A failed lookup still authorizes a pair

I used the accepted request, 1,511 made-up draws and stand-ins at `tests/test_retrain_histories.py:477–499,1220–1273,1302–1356,2456–2471`. I supplied a replay marker naming this fixture's directory, stream and local execution set. The actual `load_workspace` accepted it before and after each scan (`agents/watcher_loop.py:325–350,562–576`). I changed no marker bytes. This is the accepted replay case distinguished from automatic practice at `tests/test_retrain_histories.py:2708–2729`.

| Fault inside `_workspace_kind` | Stand-in steps | Last draw in operational record | Result |
|---|---|---:|---|
| None | 3, 5, 6 | 1,210 | Single, marker path and SHA-256 recorded |
| One `Path.read_bytes` EIO | None | 1,150 | Prevented, one notice naming the read fault |
| One `os.lstat` EIO inside `lexists` | 3, 5, 3, 5, 6 | 1,511 | Pair, completed, no reason or notice, `loop_marker` was `absent` |

Python 3.10 catches every `OSError` in `lexists` (`/usr/lib/python3.10/posixpath.py:174–180`). Dispatch returns the absent answer before it reaches the error handler. That answer bypasses the unknown-workspace refusal, selects the refit and enters CHECK (`agents/watcher_dispatch.py:509–524,550–563,570–573`, `agents/retrain_check.py:637–640,732–736,746–777`). The ordinary byte-read failure from R2 is fixed. The new bound test injects a byte-read error only (`tests/test_model_pair_workspace_s958a.py:42–64`).

**Smallest correction.** Use `path.lstat()` and return absent only for `FileNotFoundError` from that lookup. Route other lookup errors and every subsequent read failure through the existing unknown result. Keep dangling links refused. Cover one failed lookup on a valid replay marker and verify no training, unchanged files and the recorded error.

## Q2 · File hashes establish contents, not the cause of failure

I repeated both probes with a single model and with an existing pair followed by the next request (`tests/test_retrain_histories.py:1359–1364,2474–2531`). I checked the stored notices, compared every destination with both journal maps after removing the faults, checked the operational bindings and scanned again.

| Injected sequence | Measured state | Stored notice |
|---|---|---|
| Second promotion rename fails. First restore and its directory flush succeed. Reading the next unchanged binding fails once. | 4/4 or 9/9 old | Reports the read error, then says “only the flush of the folder failed” |
| Last promotion flush fails. The first destination cannot be hashed during rollback or the diagnostic recount. | 4/4 or 9/9 new, zero old | `RETRAIN_REFUSED` and “the live model stays” |

All four journals still ended at `PROMOTING`. Each next scan completed and ran the pending Step 6 stand-in once. I verified readable bytes. Crash durability after a failed flush is **UNAVAILABLE**.

Rollback reads each destination even after restoring the only changed file. Matching all old hashes cannot identify the failed operation (`agents/retrain_check.py:163–176,258–271`). If the recount itself raises, the raw error reaches ordinary refusal handling (`agents/watcher_dispatch.py:90–95,574–581,739–751`, `agents/watcher_trigger_approval.py:998–1006`). The journal still drives recovery (`agents/retrain_check.py:54–71,315–330,354–367`).

**Smallest correction.** Drop the inferred flush clause. Keep the original errors and report the observed hashes. If the recount fails, raise the existing `Unfinished` with the read error and say the current file state could not be verified. Leave recovery intact. The original R2 flush cases passed (`tests/test_retrain_histories.py:2988–3030`). The foreign judged-file wording at `agents/retrain_check.py:245–249` is already recorded in R1 request line 47.

## Q3 · Keep true and retain the real-draw hold

I read the packaged policy into four fresh synthetic accepted-request fixtures without a marker. As shipped and with only histories on, the scan ran no steps. With only WATCHER selected it refused for missing histories. With both enabled it ran 3, 5, 3, 5, 6 even with `loop_real_mode` off. That switch governs real loop workspaces. It does not protect an unmarked folder (`watcher_policies.json:17–20,70–71,231–242`, `agents/watcher_trigger_approval.py:1146–1168`, `agents/watcher_dispatch.py:515–516,642–660,739–744`, `agents/watcher_loop.py:357–374`).

Autonomous practice writes `loop_trigger`, which cannot select the refit. Practice still reads the marker for approval and training curves (`agents/watcher_loop.py:670–678,3490–3491,3623–3630`, `agents/watcher_trigger_approval.py:707–710`, `agents/watcher_dispatch.py:484–485,503–506,551–553`). The practice read-fault and checkpoint adoption cases passed (`tests/test_practice_loop_item54.py:2204–2242,2245–2286`). I found no reason to ship false. Correct Q1 at the lookup.

Real activation still needs the owner's release, B129 prerequisites, both item 26 settings, an accepted Chapter 13 request and an eligible incumbent or first deployment. An incumbent must exclude the held-back draws. Switching off after a pair can leave the refit ineligible until enough newer draws arrive. B238 separately governs the real loop. See `READY_s958a.md:148–155`, `chapter_13_orchestrator.py:702–709`, `agents/retrain_check.py:464–505,530–542,637–640` and `agents/watcher_loop.py:407–420,852–860`.

## Q4 · One decision still reads the marker twice

I counted two `Path.read_bytes` calls in a direct successful `_workspace_kind()`. The first supplies the digest. The second comes through `load_workspace`, and the comparison uses decoded objects. The recorded digest matched my unchanged file. The test counts reads but asserts zero only for absence (`agents/watcher_dispatch.py:518–522`, `agents/watcher_loop.py:245–253,325–350`, `tests/test_model_pair_workspace_s958a.py:42–59`). Reuse the existing validator on the same bytes that supply the digest, or describe this accurately as one decision with two reads. Keep the separate training-curve decision.

I found no new evaluation gate, temporary compute limit or artificial wait. The second fit follows a pass and reuses the existing training and promotion path (`docs/drafts/m1_item26_landing_set_s851a/records/way_for_real_draws_s847a.diff:593–608`, `agents/retrain_check.py:699–705,740–746,759–796`). A passed comparison says nothing about the refit's own hit rate.

## Verification boundary

I activated `~/venvs/torch`, unset both halt variables, hid GPUs and ran from temporary storage with the review clone and its tests on the project import path. Across the five changed test files I selected `test_b140_loop_staged_name or test_model_pair_workspace_s958a or refit or loop_takes_the_operational_model or failed_replacing_is_put_back or flush_fails_behind_the_last_file_put_back`. **128 passed, 388 deselected, 151 subtests passed.** I also ran the synthetic probes above and `git diff --cached --check`. All 11 supplied log hashes matched. I read their summaries. The supplied `test_retrain_swap.log:331,353–355` reports the missing NVIDIA driver. I did not rerun that case or the full suites. Real training, real Steps 3/5/6, GPU voting and real-draw outcomes were outside this review.
