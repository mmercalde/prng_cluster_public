# X-M1-ITEM52 R1: Alpha review request. CODE review before commit: Chapter 13 compares a pool's seal with the draw time, the same for the loop and for grading by hand (M1 items 52 and 53); off

## Prior record
Searched on `9691f25` by the builder (s923a) and again by the attacker (s926a): the project catalog, rulings and requests, proposals, chapters, audits, the to-do list, backlog, leads, `docs/exchange/`. By the lead for the last correction: every caller of `load_sealed_grading` and `grade_sealed_ledger` outside tests, `scripts/stage_release.py`, `scripts/make_loop_workspace.py`, `agents/watcher_loop.py`.

| Where | What | Label |
|---|---|---|
| `docs/TODO_CONSOLIDATED.md:299` | owner, 2026-12-09, 8:46 AM: "Q2 seal-before-draw-time as a switch, off by default, after the first practice runs" | ALREADY RECORDED; built here |
| Four-Track strategy v1.4a, execution handoff, `:66`, `:94` | "Preserve the owner-approved live-only scheduled cutoff extension in the existing seal machinery"; "Resolve the conflicting activation records with Michael once" | ALREADY RECORDED |
| `docs/exchange/from_beta/X-6P2-SCRAPER_R2_BETA_REVIEW.md:87`; `to_beta/X-6P2-SCRAPER_R3_ALPHA_REPLY_rev8.md:88`, `:122` | the switch as a condition of counting | the conflicting record |
| The owner, 2026-12-27, 2:16 PM | "5. Seal-time verification - YES. Implement the smallest necessary extension to the existing seal and grading mechanisms. Activation remains subject to my authorization." | the order |
| The owner, 2026-12-27, 8:23 PM | "Prediction validity must be enforced consistently, regardless of whether grading is initiated automatically or manually. Reuse the existing seal-time validation. Do not duplicate the validation logic." | the order for the last correction |

**Not searched:** the owner's ruling files under `logs/`, git history, the hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`.
- **Under review:** `package_item52_53.diff`, sha256 `2250f01d018ae0c5781acc32853f33f99bed9666a8aa96910c3d638b48f68203`: `chapter_13_diagnostics.py` (49 lines in, 2 out), `pool_contract.py` (23 in, 7 out), `watcher_policies.json` (one block, `off`), three test files.
- **Review clone:** `/mnt/scratch/beta_copies/item52-r1-20261227` (`9691f25` with exactly this package laid in, tree `3e8fa5d50a6944a5273177e6279500d29efc7bca`); the package beside it, `/mnt/scratch/beta_copies/package_item52_53.diff`; the test logs in `/home/michael/tfm_inbox/vm/lead_20261224/s931_final/logs/`
- **Boundary:** write nothing but your review file. Made-up draws in a temporary directory only; no `--loop`, no training, no pipeline step, no card, no rig.
- **Who did what, all Claude agents:** s923a built the first form; s926a, who wrote none of it, attacked it: BREAK 0, GAP 3, NIT 6. GAP 1 (a policy file reached through a link) and GAP 3 (a test for a cut grade) are closed. GAP 2 was: only the loop's own grade call made the comparison. The lead closed it on the owner's order of 8:23 PM. **No second agent has read that last correction; you are its first independent reader.**

## What TFM can do with it
Today the live grader refuses a pool whose durable seal is not older than the publication of the draw and than the time TFM learned the outcome. A pool sealed after the draw and before TFM knew the outcome still counts. With the switch on, such a pool is `ERROR_NOT_FROZEN`: final, not counted, the reason names the draw time; a counted grade carries `draw_time_utc`. It is the same answer whether the loop grades or a person starts either Chapter 13 program by hand; no option has to be remembered.

**What turns it on:** the owner's own edit, `"grade_draw_time": {"mode": "on"}` in the `watcher_policies.json` in the folder of the real stream, the folder that already holds its draw times. It ships off.

## The way of the draw time
1. `chapter_13_diagnostics.py`, `load_sealed_grading`: the one road to the grader for the loop, for `chapter_13_orchestrator.py` and for `chapter_13_diagnostics.py` (the only other caller of the grader is `scripts/practice/random_control.py`, practice). It takes the folder of the sealed ledger it was given and asks `stream_draw_times`.
2. `stream_draw_times`: the switch from that folder's `watcher_policies.json`, read by the existing `read_trigger_policy`; then the path of that folder's own scraper config. A folder with a loop-workspace marker (practice, replay) never gets the check, whatever its setting says.
3. `_draw_times_from`: the existing `load_config` and `scheduled_epoch`. A config that cannot be read, or a session without a time, raises before anything is written: nothing is graded, never a grade without the check.
4. `pool_contract.py`, `_grade_one`: one comparison, in the live part only, behind the publication check: `seal_t >= draw_t` is `ERROR_NOT_FROZEN`. `seal_t` is the durable seal time that the existing rules use.

**What the last correction took out:** the loop's own passing of the config, the option `--draw-times-config` and its parameters. `agents/watcher_loop.py` and `chapter_13_orchestrator.py` are as on `9691f25`.

## Questions
- **Q1.** With the switch on: is there a road on which Chapter 13, started by the loop or by hand, still counts a pool sealed at or after its draw time?
- **Q2.** With it on: can a pool sealed in time be refused, or a draw be held for good (days the clocks change, the evening draw behind midnight UTC, a target graded several versions late, a config that cannot be read for a while)?
- **Q3.** Off, and in practice and replay: is anything different from `9691f25`?
- **Q4.** Is the folder of the sealed ledger the right place to ask, and is the workspace marker enough to keep practice and replay out?
- **Q5.** Grades that were final before the switch went on stay counted. Is that the right reading of "final grades are never regraded" here, with `draw_time_utc` as the mark of the new rule?

## Limits
1. A wrong word in the setting (`On`, a bare string), a lost block, or the edit made in a workspace instead of the stream's folder is read as off, without a notice. Whoever switches it on looks at the first grade line: with the check it names `draw_time_utc`.
2. A copy of the ledger graded from another folder follows that folder's setting. Its grades go where the caller sends them.
3. The config can change between Step 6 and the grade. Its sha256 stands in Chapter 13's result, the draw time in the grade line or in the reason.
4. `draw_times_config` in the sealed block names the file that was read, not what each older grade was checked against.
5. If only Chapter 13's own read of the config fails, twice in one cycle, that cycle stops for a person; the ordinary case is told once and goes on by itself.

## Tests, processor only, made-up files, on exactly this package (VM101, logs beside this request)
| File | Result |
|---|---|
| `test_loop_real_cycle` (whole) | 175 passed; in it the late pool graded by the loop, by `chapter_13_diagnostics.py` and by `chapter_13_orchestrator.py` started by hand, each with the switch off and on, and the cut grade |
| `test_stage_release_k3` | 17 of 17 gates (KE10, KE11 are new). Its control KX0 is red, as on `9691f25` with the same text (`k3_on_main.log`) |
| `test_watcher_loop_lane_a` | 41 of 41 (G58: replay with the setting on, a folder with the workspace marker) |
| `test_practice_loop_item54`, `test_practice_random_control`, `test_practice_streams` | 74 passed, 34 passed, 33 of 33 gates |
| `test_loop_real_mode`, `test_seal_damaged_b133`, `test_b161_sealed_write_back`, `test_b183_ledger_header`, `test_chapter13_previous_result`, `test_u5_grading_output`, `test_item24_release_wait` | 83, 56, 52, 18, 89, 42, 65 passed |
| `test_grading_code_gates` | all pass, all its planted faults caught |

Planted fault, this correction alone (`draw_times_config = None` in `load_sealed_grading`): caught by all three switch-on cases (the loop and both programs by hand); the three switch-off cases stay green (`planted_fault.log`).

Not run on this form: the rest of the tests that name a changed file; they belong to the landing proof.

Logs, sha256:
- `b133.log` `6e71a2a2c10948420cc02a4eef82146c062f446c3448c9aceb52656712e47217`
- `b161.log` `71e9dc0c962fa47d8fc959ea4b206778c4c8d8362a5d0175d6f43f6a4c37b5d4`
- `b183.log` `20047e0b5221f1191c23eb6cbeb00b9176da132f14de4e30675fe12de62ec0d0`
- `control.log` `bbf2261c79b8a150eb4c109bd0e4c3c601e7e28767a797652227a0d8e7d1b0b0`
- `gates.log` `27cfd3e4284b0fc86fb90b202eeaaa4654130137bede05307ae0ab88e0e4c6dd`
- `item24.log` `49ed7b92993eeb204da101d3c22d2a681dafd14baf526127c987ad6ee70bfaa8`
- `item54.log` `72839c4f9e62eb428257ff31a436c2c8ab5133dabbb304137b252662edb440f5`
- `k3.log` `c087beac7465c36f2ccee285d6900bcf298e89db6e62bba410ef6fe6957fd856`
- `k3_on_main.log` `50cf23f4d2681c49802d871a99cd677412e956c1f637cb8c02ce670bbd7bdb2f`
- `lane_a.log` `a937caf2813bc555dd2fe21345a072c8384c2a3c9eca8e21326d2d100b1f30e2`
- `new_cases.log` `e896347d8fcd961d48d5687e8ebde893bcdf44b692ce586b65bf453a6eea6628`
- `planted_fault.log` `d177d26b71f0e095d68c71626a1f3bb946985bc623a994919da531a262b92769`
- `prev.log` `078bb6a5a9bf48eb6db30c24f6ef471145d54a9015f84d167f9801442a578910`
- `real_cycle.log` `a83ac1f88c57aa5ad3cf44345ba02b64e6ea523c9ec179f0cf8755705cf46aac`
- `real_mode.log` `957fcb6dc36dde27bafff1fadc7e7f297ebc93a5069a44eb0cf40d198beebbfa`
- `streams.log` `d144fb34717d37cea350609bb1db9cf59658d408f76ada08cefdb3b5983f37bb`
- `u5.log` `1b073f6eaa2ad08c7a1132944f9549523da92834024f75cb2d4cb9a1f6e49c63`

This package measures no hit rate.
