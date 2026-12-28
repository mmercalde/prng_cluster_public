# X-M1-ITEM52 R3: Alpha review request. CODE review before commit: the reading of the seal-time setting made strict at its one place; Chapter 13 compares a pool's seal with the draw time, the same for the loop and by hand (M1 items 52 and 53); off

## Prior record
| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-ITEM52_R2_BETA_REVIEW.md` | Q1 LIVE: a switch written twice, on and off, gives a final counted hit; Q2 THEORETICAL: a marker without its workspace frees a stream by the working directory; Q4: a failed lookup of the policy stops a declared replay; additional finding: a failed lookup of a ledger folder that is a link | ALREADY RECORDED; the first three closed here, the last a stated limit |
| The owner, 2026-12-28, 8:30 AM | "Yes to the fourth fix round. Correct the underlying configuration-validation defect, not merely its latest symptom." | the order |
| `docs/exchange/DEFERRED.md:82-83` | R1 Q4 and R2 Q2 as deferred limits | closed here |

The searches of the R1 and R2 requests hold; two readers (below) searched again for repeated names, relative markers and every caller of the reader. **Not searched:** the hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`; main has documents only behind it, the package applies there too.
- **Under review:** `package_item52_53.diff`, sha256 `5af7dae882c9c9257d5d686cd9071c2a34fb58da6ccb88464365dadd038498a8`: `chapter_13_diagnostics.py` (86 lines in, 4 out), `pool_contract.py` (23, 7, unchanged since R1), `watcher_policies.json` (one block, `off`), three test files.
- **Review clone:** `/mnt/scratch/beta_copies/item52-r3-20261228` (`9691f25` with exactly this package laid in, tree `571faaa39cfb8e4bcfc97eb1fdc9365dd74eb851`); the package beside it, `/mnt/scratch/beta_copies/item52-r3-20261228.diff`; what changed since R2, `/home/michael/tfm_inbox/vm/lead_20261224/s937_final/delta_since_r2.diff`; the logs, `/home/michael/tfm_inbox/vm/lead_20261224/s937_final/logs/`.
- **Boundary:** write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`: with them set, tests with a made-up halt path start the installed alert program. Made-up draws in a temporary directory only; no `--loop` on a real folder, no training, no pipeline step, no card, no rig.
- **Who did what, all Claude:** the lead wrote this round. s938a read its first form (the switch): BREAK 0, GAP 0, NIT 2. s941a read the second (the marker): BREAK 0, GAP 1, NIT 1; its correction is in, in a shorter form by the lead that reads the marker once. **That last form of `_made_up_stream` has been read by nobody but the lead; s941a's own probe was run on it.** Reports: `/home/michael/tfm_inbox/kr/s938a/docs/drafts/m1_read_item52_r4_s938a/ATTACK_s938a.md`, `/home/michael/tfm_inbox/kr/s941a/docs/drafts/m1_read2_item52_s941a/ATTACK_s941a.md`.

## What changed since R2, all in `chapter_13_diagnostics.py`
Both inputs of the one decision (`stream_draw_times`, asked by the loop, by `chapter_13_orchestrator.py` and by `chapter_13_diagnostics.py`) are now read by one rule: **what is not said once and clearly is not said.**
1. **The switch (Q1).** `load_json_safe` takes an optional `pairs`; only these two reads give it. `_said_once` makes a name that stands twice in one object `None`. A repeated `grade_draw_time` or a repeated `mode` in it then fails the existing check, names the file, and nothing is graded. Repeated names elsewhere in the file do not matter to it. The same word written twice is refused too.
2. **The declaration that frees a stream (Q2).** `_made_up_stream` reads the marker once, by the same strict read, and frees only if schema and mode are right, workspace and ledger folder are ABSOLUTE paths, the first is the folder in which the marker lies and the second is this ledger's folder. A missing, empty, relative or repeated entry frees nothing; the working directory plays no part any more. The three writers write absolute paths.
3. **The order (Q4).** The declaration is looked at first. A declared replay or practice stream no longer meets a fault of the policy file at all.

## Questions
- **Q1.** Is there still a content or a state of the two files, or a fault while they are read, by which a pool sealed at or after its draw is counted while the switch says on, or by which on is taken for off?
- **Q2.** Is an honest replay or practice stream now held against a draw time, or a real one freed?
- **Q3.** Does the strict read change anything for the other callers of `load_json_safe`?

## Limits
1. A read error on a LINK that stands for the ledger folder itself (your additional finding, THEORETICAL): `resolve` then takes the link's own place. The normal layout has no such link. Not changed.
2. The setting can be edited between two grades; each run's record says what it read, by path and sha256.
3. A person who starts `chapter_13_orchestrator.py` on a version that is not released yet sees only `"outcome": "error"` and exit code 0, as on main for every grading error there. `chapter_13_diagnostics.py` prints it and ends with another code than 0.
4. In the loop two failed grades in one cycle stop that cycle for a person, as for any other fault of Chapter 13.
5. Grades that were final before the switch went on stay as they are.
6. The limits 2 to 4 of the R1 request hold.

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

New in KE10: five doubled policy files, each with both values of `all_new_draws` (no grade line; one refusal once it is put right); names doubled elsewhere, with the recorded sum; eight markers, run from inside the stream's folder (missing, empty, dot, relative ledger, mode, workspace and schema twice: checked; the whole one: free, with a read error on the policy file). Red before each step: `k3_red.log` (the switch), `k3_red2.log` (no workspace), `k3_red3.log` (dot workspace). s941a's probe on this form: 31 rows as wanted; its two rows marked BAD change the marker between two reads, and there is only one read now (`probe_s941a.log`).

Not run on this form: the other tests that name a changed file; they belong to the landing proof.

## Logs, sha256
- `b133.log` `17c3c0cb89e33b764607467e6ff3c059e3741e595f71c187ebf5973a10d00f46`
- `b161.log` `c24be6d9acdfaf4243233c54c214fceee614c2a8f0efcc1fd2e748f9390541db`
- `b183.log` `24bf36b50073d238554824506ae58a984329632b5dca8b7c499bcacabab695f4`
- `control.log` `2a4abb5c92341ab9087acafa1e82262352338222ef53605cbc2957b3fdd24b91`
- `gates.log` `4f7ec016cc40cecab1ea851eb6d436522c31c38cf702dc0b051eef6bea9f3fae`
- `item24.log` `64df9f63796c46ab27eac0eb7c6cf8349c89b73309c70d905f309696792d2d66`
- `item54.log` `0c607fd5e2dd82c903b3339534372c478fa998fc8a4e463b6ef87fe364b5db5b`
- `k3.log` `4577a2cc5215066d23eb6b5f1cc3c5065b2f9c81747a6022b88042bdeb5f633a`
- `k3_red.log` `deb05df7dc41645678bf06afece13fa32991f85d294b58adee1c7a4219e63aa5`
- `k3_red2.log` `7d4434cab1ae1811f81d79f7b37351c8644f3ff72b1507c696bb29274e124606`
- `k3_red3.log` `f8611e56c585404feef5a820eb5ab199cb5ac299c473f321e4d8992ac33dd78e`
- `lane_a.log` `262352139871361405f91ad130364953b56391410199583a7cdd3427a409c1d9`
- `prev.log` `a9819553606011c8ab7d79174c44d3d39b979665e1bcd76b1170d4061cc35dc2`
- `probe_s941a.log` `75d0b685765311c4fa973583b5be7dd967a62af96c35d3ad6b6d4aa043e0c1a8`
- `real_cycle.log` `c738061dc77964ae3e58bf3c02502df639c82d89d9324ddaa7d03a2757981d3a`
- `real_mode.log` `87467cfe9eeb13342ef2e9007c1732d67576e99e2b5aca00008601fa817f0a01`
- `storage.log` `63851b23cb90b685cf98edb4c7cbcd89ebff8a7d5cedb7dc0d0255b52db452d0`
- `streams.log` `92d78518eed1941ad46d1a8953b06d0fa8fb8853a0a212c0e4ba710a341bf7b1`
- `u5.log` `2ffc86e56d05dc004e021c07c385373d25457fa7636cb6a4dc22b9830926d928`

This package measures no hit rate.
