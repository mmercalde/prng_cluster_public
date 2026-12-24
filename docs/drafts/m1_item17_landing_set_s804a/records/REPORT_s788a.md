# REPORT s788a: item 17, fix round 2 of 2, after Beta R1

## Prior record

**Searches run**, in this worktree at `4128f4f`:
- `grep -lE Q` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`, and `grep -rlE Q docs/exchange`, with Q = `X-M1-ITEM17|M1-ITEM17|ITEM17|withheld_digests|note_version|snapshot_changed_text|WORKSPACE_MODE|WORKSPACE_PATH_MISMATCH|WORKSPACE_EXECUTION_SET_UNDECLARED|shown_text`: no hit.
- `grep -nE "B140|B201|B222|B226|C25 " docs/TODO_CONSOLIDATED.md`: rows at 443, 504, 519, 527, 560.
- Read: Beta's review whole, READY_l077a whole, ATTACK_l079a whole, most of the review request; parts of the item 5 proof record, of Beta's item 5 review and of the v1.4a handoff.

| Item | Label |
|---|---|
| Q1, Q3, Q6, Q7, Q8, limit 9, linked metadata, the missing governing record | ALREADY RECORDED: Beta X-M1-ITEM17 R1 |
| D1 to D8, G1 to G8, N1 to N5 | ALREADY RECORDED: the two attacks |
| A context nested too deep also crashed the refusal outside replay | NEW (closed) |
| Limits 19 to 21 of the READY | NEW |
| Changes a ruling | none |

**Not searched:** `logs/` (the ruling file is git-ignored and not in my tree), other machines, archives, the private repository, REV9. ATTACK_l068a and READY_l072a were among the inputs and not opened.

## Result

All five points are done. Each fix was seen red first on the l077a package. No memory stop. Nothing here measures hit rate.

- **Replay equals main:** 17 refusal cases (16 replay, and the valid replay marker) gave the same text, the same `refusals.jsonl` text and the same file names on main and on the result.
- **Normal messages unchanged:** the same script ran 42 made-up cases on l077a and on the result (`logs/refusals_before.txt`, `refusals_after.txt`). Ten differ, all meant: four where the deep `context.json` crashed the package, and six damaged markers holding a name or digest. The mixed record is not among the 42; its test holds it.
- **The mixed record is closed for digests this process has seen, not for unseen ones.** See "For the lead".
- **What main prints for the three damaged markers:** the value as it stands in the marker, for example `mode 'daily3-20400103T120000000000Z-657d69610bd8.json'; v1 runs replay only` (made-up name). Now: `mode 'staged-20400103T120000000000Z'; ...`.
- **A deep `context.json` outside replay:** main does not read the file, refuses, and prints the name. l077a crashed with `RecursionError`. Now it refuses and prints the label.
- No new file, function, option or message. One internal field was needed for Q1: `withheld_beside` on the workspace object.

## For the lead

1. **Q1, the unseen digest (limit 19).** In a fresh process, a damaged context that pairs a released version with the digest of a staged pointer never read there is still printed whole. Your order asks for the short message wherever the digest "does not provably belong". The block holds nothing that proves it, so that rule would change the text for two released versions, which `test_3_after_the_release_todays_text` holds and your order keeps. I kept the text. Beta's review sets previously unseen digests apart as an existing limit.
2. **The two marked tests are ordinary tests now.** They pass while item 5's leak is there and fail when it is closed; item 5's package turns their last lines round (limit 3).
3. **The ruling file.** Beta's prior-record finding 1 needs the text of RF:5593-5600 and 5626. I could not read it; the READY names the lines and what Beta says of them.

## Suites

One file at a time, never two at once (checked from the log times). Highest peak 687 MB. "Same" means the same result on main and on the result.

| Test file | Main | Result |
|---|---|---|
| `tests/test_b140_loop_staged_name.py` (new; 31 tests) | 24 red | 31 pass |
| the same file on l077a | 5 red | |
| `tests/test_release_status.py` (new) | none | 13 pass |
| `tests/test_dataset_release.py` | 40 pass | 46 pass |
| `tests/test_dataset_histories.py` | 60 pass | same |
| `tests/test_watcher_loop_lane_a.py` (script) | 29 pass, G21 red: no git data in the tree | same; G21 alone, with read-only git data, passes on both |
| `tests/test_walk_forward_gate_loop_hook.py` | 17 pass | same |
| `tests/test_walk_forward_gate_apply.py` | 77 pass, 1 skipped | same |
| `tests/test_walk_forward_gate_blind.py`, one case left out | 225 pass | same (in two parts, 1 and 224) |
| `tests/test_b183_ledger_header.py`, three cases left out | 15 pass | same |
| `tests/test_b179_no_final_before_target.py` | 13 pass | same |
| `tests/test_attack_s519a.py` | 7 pass | same |
| `tests/test_why_report_flags.py`, with read-only git data | 32 pass | same |
| `tests/attack2_item7/test_io_apply.py` | 16 pass, 1 red | same: `test_X3_2_...`, `RESERVATION_INVALID`, the same text but for the folder name. **Main's own** |

13 files ran on the result. Red only with the package: 0.

**Paths looked at first.** No file that ran names `/home/michael/distributed_prng_analysis`. Lane A's two `/home/michael` hits are comments. Pointer, ledger and seal names lie under temporary folders. The blind file's default folder is `~/.cache`; I set it, and the other work folders, to scratch.

**Not run, and why:**

| File or case | Reason |
|---|---|
| the files you forbade | your order |
| `tests/test_loop_entry_replay.py` | starts the real loop and Step 6 as programs, in git clones it makes |
| `tests/test_b136_step5_all_families_failed.py` | its one case with the loop's file name trains with the real Step 5 |
| `tests/test_step3_history_guard.py` | runs the real Step 3 launcher |
| `test_b183_ledger_header.py` H10, H11, H16 | they load the forbidden `test_grading_link.py` |
| `test_walk_forward_gate_blind.py::test_io_state_root_refused_main_tree` | makes its own git repository and work tree |
| `tests/test_proof_select.py` | holds the loop's file name only as a string, and runs git writes in its own folders |
| `tests/test_watcher_b109_loopback.py` | only the word `watcher_loopback` matches; it does not use the loop |

## Each fix taken out

`checks/take_fix_out.py`, results in `logs/take_fix_out.txt`: 9 of 9 weakenings are caught (two for Q6, five for Q1, two for Q3). One of Q1's was not caught at first; I widened its test to both orders, and it is now.
Q7: with an unrelated error planted in the dataset code, the old freeze-log test still counted as the expected failure. The old traceback test already failed there. Both new tests fail.

## Blocked command and clean-up

- One command was refused by the safety check: it held `rm $S/$t/tests/_b140_new.py`, a delete through a shell variable, and none of it ran. I dropped that delete and ran the comparison without it.
- Your order to remove the test trees still stood, so at the end I removed the scratch folder `/var/tmp/s788a_scratch` (my own, 797 MB) by its full path, after listing it and seeing that no process used it. The three small copies went with it. My four edit scripts in `/tmp` are removed too.
- `checks/` holds the two scripts; they need trees made again. Nothing is left outside this folder and the five files of the package. No commit, push, branch, stash, network or GPU use.
