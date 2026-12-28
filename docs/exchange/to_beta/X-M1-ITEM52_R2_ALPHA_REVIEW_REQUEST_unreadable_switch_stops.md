# X-M1-ITEM52 R2: Alpha review request. CODE review before commit: your R1 objections closed; Chapter 13 compares a pool's seal with the draw time, the same for the loop and by hand (M1 items 52 and 53); off

## Prior record
| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-ITEM52_R1_BETA_REVIEW.md` | Q1 LIVE: a failed read of an enabled policy file counts a late pool for good; Q4 THEORETICAL: a stray marker file switches the check off; additional finding: the switch as read is not recorded | ALREADY RECORDED; closed here |
| The owner, 2026-12-28 | "Yes to the third fix round on items 52 + 53 for Beta's objection. A damaged or unreadable settings file must not silently disable an enabled seal-time integrity check. Reuse the existing validation mechanism. Preserve consistent validation across automatic and manual grading. Complete the smallest sufficient correction, perform targeted verification and return it to Beta." | the order |
| `docs/TFM_SCORE.md:3,16-21,47-49` | governs scoring; a prediction without proof is scored as unsealed. Omitted from the R1 request, as you found | ALREADY RECORDED. "Not counted" here means: out of the sealed hit rate. This package does not establish the all-draw score |

The searches of the R1 request hold; `chapter_13_diagnostics.py`, `scripts/make_loop_workspace.py`, `scripts/practice/run_practice_loop.py` and `agents/watcher_loop.py` were read again for this round. **Not searched:** the hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d` (main is `413b925`, documents only behind it; the package applies there too).
- **Under review:** `package_item52_53.diff`, sha256 `6d5726b417d98caf5b0733a41f320554bec552f8a806ff2f617bec8185f6161c`: `chapter_13_diagnostics.py` (75 lines in, 2 out), `pool_contract.py` (23, 7, unchanged since R1), `watcher_policies.json` (one block, `off`, its words brought up to date), three test files.
- **Review clone:** `/mnt/scratch/beta_copies/item52-r2-20261228` (`9691f25` with exactly this package laid in, tree `fd055c48922721da89039da01d6dbb39835f27b2`); the package beside it, `/mnt/scratch/beta_copies/package_item52_53_r2.diff`; what changed since R1, `/home/michael/tfm_inbox/vm/lead_20261224/s934_final/delta_since_r1.diff`; the logs, `/home/michael/tfm_inbox/vm/lead_20261224/s934_final/logs/`.
- **Boundary:** write nothing but your review file. Made-up draws in a temporary directory only; no `--loop` on a real folder, no training, no pipeline step, no card, no rig.
- **Who did what:** the lead (Claude) wrote this round. **No second agent has read it; you are its first independent reader.**

## What changed since R1, all in `chapter_13_diagnostics.py`
1. **Q1.** `stream_draw_times` reads the switch by the existing `load_json_safe` under the existing `storage`. Off is only: no such file in the stream's folder, no such block, or the word `off`. A file that is there and cannot be read, is damaged, is a link to nothing, holds no object, or says another word than `off` or `on`: an error that names the file, before the grader is called and before a line is written. Put right, the next run refuses the late pool.
2. **Q4.** `_made_up_stream`: a stream is left out only when a workspace declares it. The marker must pass the existing `load_marker` (its schema, and it names the folder it lies in), say `replay`, and name this ledger's folder as its own. It is looked for in the stream's folder (replay) and three folders up (`<workspace>/data/practice/<stream>`). A file of that name alone, a damaged one, one of another stream or a `real` one leaves nothing out. So practice is now left out by its own declaration and no longer because no policy file lies there.
3. **The record.** The policy file's path and sha256, from the same read, stand in the sealed block as `draw_time_policy`, with the switch on and with it off; absent when no file is there or the stream is made up.

## Questions
- **Q1.** With the switch on: is there still a road on which a failed read, a damaged file or a file changed in between counts a pool sealed at or after its draw?
- **Q2.** Is anything left out that should be checked, or checked that should be left out (`_made_up_stream`)?
- **Q3.** Does the refusal of a wrong word or a damaged file hold up more than it must? With the switch off a damaged policy file in the real stream's folder now stops the grading too, because nobody can tell that it said off.
- **Q4.** Without a policy file in the stream's folder, and in practice and replay: is anything different from `9691f25`?

## Limits
1. The file can be edited between two grades; each run's record says what it read.
2. A person who starts `chapter_13_orchestrator.py` on a version that is not released yet sees only `"outcome": "error"` and exit code 0, as on main for every grading error there: the reason is withheld with the draw. `chapter_13_diagnostics.py` prints it and ends with another code than 0.
3. In the loop two failed grades in one cycle stop that cycle for a person, as for any other fault of Chapter 13.
4. Grades that were final before the switch went on stay as they are.
5. The limits 2 to 4 of the R1 request hold (a copy graded from another folder; the config between Step 6 and the grade; what `draw_times_config` names).

## Tests on exactly this package (VM101, processor only, made-up files)
| File | Result |
|---|---|
| `test_stage_release_k3` | 17 of 17 gates; its control KX0 is red with the same text as on `9691f25` |
| `test_loop_real_cycle` (whole), `test_loop_real_mode` | 175 passed, 83 passed |
| `test_watcher_loop_lane_a` | 41 of 41 |
| `test_practice_loop_item54`, `test_practice_random_control`, `test_practice_streams` | 74 passed, 34 passed, 33 gates |
| `test_seal_damaged_b133`, `test_b161_sealed_write_back`, `test_b183_ledger_header`, `test_chapter13_previous_result` | 56, 52, 18, 89 passed |
| `test_chapter13_storage_errors`, `test_u5_grading_output`, `test_item24_release_wait` | 180, 42, 65 passed |
| `test_grading_code_gates` | ends with 0, all its planted faults caught |

New in them: seven faults of the policy file, each with both values of `all_new_draws`: no grade line, and one refusal once it is put right (KE10); a stray marker file no longer switches the check off (KE10, G58); eight layouts of marker and switch, practice, replay, real and another stream's among them (G58); both programs started by hand with the file damaged for a moment (`test_loop_real_cycle`). Against the R1 form of `chapter_13_diagnostics.py` those two are red, because it grades (`red_old_program.log`).

Not run on this form: the other tests that name a changed file; they belong to the landing proof.

## Logs, sha256
- `b133.log` `1df1645846b53407deccb981c998dbfd75c02bd4a3788e96ee81d88eb405a06f`
- `b161.log` `2c169a5a43c995abba0f8e29d183324416eb70b22045a588f6d874a058fd5fe5`
- `b183.log` `e8232d3897080b672569358b5d4bd9315974e6bfe2ba5e2121a6c39b8454d4e2`
- `control.log` `a2d006905ec68aa48ae890336a34674a78723408ca15ea3cd51fdd1309bcae42`
- `gates.log` `18167055ef4d9435363b9e499fd2cbb8d6f05ca509b8dd8cbaa98ee70ad6639b`
- `item24.log` `035e244dbf6f9a575e38262d4686ce141ff2911a6e166c2fffd5ebf80dc7e64c`
- `item54.log` `b57c1427663cc5293e7e25d5aa1a9082f80ac63ebb5a6b1634a254197570ef7f`
- `k3.log` `094d6513c0e3d8359bf4eebc98cd97ef20b9d6c120f4a0331727296215ac3eb5`
- `lane_a.log` `6f8c739af49051fe17f0f3c41f7db41b27b8453cd3dc4f647a64d488d6ff180b`
- `new_cases.log` `939875a5a52b02b106d5fe02a29a6ec7714f81a1692a78f4d737752d17442c6b`
- `prev.log` `05427039822794d41b98b36aec1194b06a2dfa4bcb9e31526dd591f81c4d820e`
- `real_cycle.log` `82865a719224599120bf9a031cc564122bc60506adb4e303d026df5e2ed3b68f`
- `real_mode.log` `a823998b94ea703a22fe6a75560dbd941d9a3d25d31151c5ea5fa6af3ecc0e1e`
- `red_old_program.log` `3ccf91152f74fb467aae34ee7482d2261b9f3c7fb1e68cee6aae2f4d68cee243`
- `storage.log` `20c0afbcd0262080e6e304730d7df87e9c18344573c60aa5ca3ce7c371a2763f`
- `streams.log` `20f8791e4abe55f5a7b2f6d317a95aa398282dc07fbee2b7625e02f7834fd787`
- `u5.log` `b4b68a665ddd2ec8d42f34c7ddd3590083c32cb6e00f1fb7fabb9c0e8558a3f8`

This package measures no hit rate.
