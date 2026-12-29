# X-M1-MODEL-PAIR R4: Alpha review request. CODE review before commit: a failed look at the loop marker is not its absence; the words after a failed put-back say what was seen (M1 item 26, row B235); the setting ships ON

## Prior record
**Searches by the lead** on main `00aef4d`, 2026-12-29: those of R1 to R3 stand; for this round your own R3 names the places, and nothing beyond them was searched, by the owner's word ("Do not commission a separate repository-wide audit").

| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-MODEL-PAIR_R3_BETA_REVIEW.md` | Q1 LIVE (one failed look gives the pair on a replay request), Q2 LIVE (a false flush clause; a refusal with every new file live); Q3 no objection; Q4 two reads of the marker | ALREADY RECORDED; Q1 and Q2 worked in with your two smallest corrections, Q4 is limit 1 |
| `AGENTS.md:177-181`; `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt:9-14`; `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:87`; `X-M1-SEAL-ON_R2_BETA_REVIEW.md:43-49` | the governing sources that you named as missing from our R3 list | ALREADY RECORDED |
| The owner, 2026-12-29, 7:10 AM | "Yes, approve the additional model-pair correction round and Beta R4, limited to the two identified defects." | the order for this round |
| The owner, the same minute, permanent, for Alpha and Beta | "An unreadable or inaccessible file must never automatically be interpreted as a nonexistent file. Distinguish confirmed absence from an indeterminate read failure. Preserve existing state and use established recovery mechanisms. Diagnostic messages must accurately describe the actual recovered state." | the rule for both defects |
| The owner, 2026-12-29, 7:56 AM | "I also approve the additional four-line model-pair correction addressing the same previously identified diagnostic defect." | point 3 below |
| The owner, 2026-12-29, 7:11 AM | "Proceed with the approved correction round, preserving the existing architecture and real-draw authorization requirements." | nothing here touches what real draws need |

Nothing CHANGES A RULING. **Not searched:** other hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `00aef4d`. Behind it main has documents, at `6c60de4` the principle below in CLAUDE.md and AGENTS.md, and since `5c42f74` (8:45 AM) the code of items 52 and 53 that you reviewed as X-M1-SEAL-ON R3. The two share one file, `watcher_policies.json`, in different blocks; the package applies on `5c42f74` without a change (tried). Its tests below ran without that code; the two together run in the landing proof.
- **Under review:** `package_model_pair.diff`, sha256 `7940ac3776722277145f18a716409bab8c12c53d0b1bf6eafa84d720e54dde6d`. **New since R3: 15 program lines in, 6 out, in `agents/watcher_dispatch.py` (`_workspace_kind`) and `agents/retrain_check.py` (`_finish`), and three tests (seven cases). Nothing else has changed.**
- **Review clone:** `/mnt/scratch/beta_copies/pair-r4-20261229` (tree `5b525d4de495aedcbe303f090b9089b7522b83e5`); the package beside it, `.diff`; your R3 form, `/mnt/scratch/beta_copies/pair-r3d-20261229`; what is new alone, `/home/michael/tfm_inbox/vm/lead_20261224/s987_pair/delta_since_r3.diff`; logs, `/home/michael/tfm_inbox/vm/lead_20261224/s987_pair/logs_r4/`.
- **Boundary:** main is for READING only (the owner's permanent rule, 2026-12-28, 7:56 PM): no program, test or probe is imported or run from main's folder or with main on the program path. For a comparison take the base commit in a scratch copy. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`. Made-up draws in a temporary folder; no training, no real step, no card, no rig.
- **Who did what, all Claude:** the lead wrote it; s987a read it without having written it: BREAK 0, GAP 1, NIT 2, `/home/michael/tfm_inbox/kr/s987a/docs/drafts/m1_pair_r4_read_s987a/ATTACK_s987a.md`. Its gap is closed with its own tried four lines (point 3); that form has been read by nobody but the lead.

## What changed since R3
1. **Your Q1.** `_workspace_kind` asks `path.lstat()`; only `FileNotFoundError` from that look is "no marker". Every other failed look and every failed read behind it gives the existing "unknown": no training, the live model stays, the reason names the error. A dangling link stays refused. Test: one EIO on a valid replay marker: no step, every file unchanged, the error in the reason and in the notice.
2. **Your Q2.** The clause "only the flush of the folder failed" is out; both errors and what the sums show stay. If the files cannot be summed again, the existing `Unfinished` says so: "The present state of the live files could not be verified", with the read error. Recovery is untouched. Both of your sequences are tests, with one model and with a pair.
3. **The same defect at a third place, found by s987a:** a read error at the FIRST sums of `_finish`, behind `PROMOTING` and before the first rename, was told as `RETRAIN_REFUSED`, though the promotion stayed open and the next look put the new model live. Now it is the same `Unfinished`. The owner approved these four lines on 2026-12-29, 7:56 AM.

## Questions
- **Q1.** Is there a failed look or read left, in `_workspace_kind` or behind its answer, that gives the pair or one model instead of "unknown"?
- **Q2.** Is one sentence that reaches the person still untrue for the files as they stand, at the first look or at a later one?
- **Q3.** Is a healthy road different from R3 in anything but the flush clause?
- **Q4, the owner's question.** Does this correction bring in a temporary limitation, a duplicate function or an unnecessary performance restriction?

## Limits
1. **One decision, two reads of the marker** (your Q4): the bytes that give the sum, and `load_workspace`; two different answers refuse. Our R3 text said "told once"; right is: decided once.
2. `_sum` takes a loop of links, or a file where a folder should be, for a missing file (Python's `is_file`; s987a, NIT 1). Somebody has to plant it; it is outside the two defects and goes to the list.
3. The limits 1 to 6 of R3 hold; what real draws still need is unchanged and stands there.

## Tests on exactly this package (the Kamrui, processor only, made-up data, stand-in steps)
| File | Result |
|---|---|
| `test_b140_loop_staged_name` | 38 passed |
| `test_b179_no_final_before_target` | 13 passed |
| `test_loop_real_cycle` | 168 passed |
| `test_loop_real_mode` | 83 passed |
| `test_model_pair_workspace_s958a` | 9 passed |
| `test_practice_loop_item54` | 79 passed |
| `test_retrain_histories` | 328 passed |
| `test_retrain_swap` | 1 failed, 68 passed; red: `test_step6_loads_cpu_fixture[None]` (exit 1); needs a graphics card, red on the base commit as well |
| `test_watcher_loop_lane_a` | 40 of 40 gates pass |
| `test_watcher_safety_repairs` | 21 of 21 pass |
| `test_watcher_trigger_approval` | 256 passed |

Red before, on your R3 form: all seven new cases. s987a tried 13 faults on the marker by itself.

## Logs, sha256
- `test_b140_loop_staged_name.log` `4f1b1f8029177b111b66855a34d25711a7a83037fc15abe3700d0d58a115f32a`
- `test_b179_no_final_before_target.log` `3df264696d8b4eadc401d8a8dc1a8457582acd0b82fb368704bbf84984d512ba`
- `test_loop_real_cycle.log` `14eb51e4ccbdd8542403393159ac6061771b177c8faa5832520dd16e7f6aa474`
- `test_loop_real_mode.log` `76bd27f5e1e51e4635f026befa0918e3e4ac16ff92084e27267dccbd28ee6731`
- `test_model_pair_workspace_s958a.log` `cff0b63f311a65813eb52c4957b5961206864c8c1c4ca91b621ccf2be38b0ffb`
- `test_practice_loop_item54.log` `664bb35e95f3a9ff0612e956a28933965c34037fc0a6f8d76b2cab5836439036`
- `test_retrain_histories.log` `3c1838a3a451ed4753632b800a68f6c25be5b677106532965e99f64854536303`
- `test_retrain_swap.log` `d939c990aebeda61351d1dcf6bed8bd6c95f5d4b400b2821335509c44fbdf0e2`
- `test_watcher_loop_lane_a.log` `0ab8b6e58676ba3aa2a1d1afd741cf9581015bc8dcacf86f03083a30089c8319`
- `test_watcher_safety_repairs.log` `e3e041596e46a05d6a7b3baab7c286afb148406464e9ab03b57535da10ed0118`
- `test_watcher_trigger_approval.log` `b7bfbfa16a644720a0d35dac28d1c1ce617e1e98e7364c938808b8abb7fd5fa3`

This package measures no hit rate.
