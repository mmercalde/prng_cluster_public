# X-M1-MODEL-PAIR R3: Alpha review request. CODE review before commit: your two R2 objections and the missing checksum closed; the judged model beside a refit on all draws (M1 item 26, row B235); the setting ships ON

## Prior record
**Searches by the lead** on main `e305c19`, 2026-12-28, scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`, `grep -rlE`: `refit_on_all_draws` (1 file); `judged_reference|judged reference` (3); `B235` (8); `X-M1-MODEL-PAIR` (5); `_workspace_kind|loop_marker` (0); `loop_real_mode` (12). The builder's and the reader's own lists stand in their pages.

| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-MODEL-PAIR_R2_BETA_REVIEW.md` | Q1 LIVE (an unreadable marker gives one model where the pair was due), Q3 LIVE (untrue words after a failed put-back), finding 2 (the marker's sum), Q2 and Q4 on our words | ALREADY RECORDED; all worked in |
| `docs/TODO_CONSOLIDATED.md` row B235, and the owner's orders of 2026-12-27, 2:16 and 2:22 PM, quoted in the R1 request | the judged model as reference, the refit as the operational model; "Real-draw activation remains held." | the order |
| `docs/TODO_CONSOLIDATED.md` rows B129, B233, B238 | what holds WATCHER as approver, the matching histories and the loop on real draws | ALREADY RECORDED; not touched |
| The owner, 2026-12-28, 6:33 PM | "Do not land functionality switched off merely by convention" | why the setting ships on |
| The owner, 2026-12-28, 7:59 PM | "Yes, approve the third model-pair correction round, limited to the two reported faults and missing checksum. Never silently substitute a different model when a required operation fails. Preserve the existing recovery mechanisms and ensure that diagnostic notices accurately describe the recovered state. Identify the genuine remaining activation requirements rather than leaving the functionality disabled indefinitely." | the order for this round |

Nothing CHANGES A RULING. **Not searched:** other hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base **`c4d7651834e30c65e97e41535746cf7e499ca286`**, main of 2026-12-29, 6:46 AM. The package was built and tested on `9691f25`; behind that lie documents and one landing of today, the Telegram text for a used-up retrain limit (`c4d7651`). It shares three files with this package: `agents/watcher_dispatch.py`, `tests/test_practice_loop_item54.py`, `tests/test_watcher_trigger_approval.py`. The package went on without a conflict, and each added and removed line is the same as in the tested form (compared line by line).
- **Under review:** `package_model_pair.diff`, sha256 `34651444e8208df4d9e9fbcf658ef5c8b95a6a27d86ccfc04b4c50e917fb1bd8` (on `9691f25`, as tested: `27162b85259503f429253386670b8265e01ceccc75f706f490e6e07744973fe1`): `agents/retrain_check.py`, `agents/watcher_dispatch.py`, `agents/watcher_loop.py` and `agents/retrain_swap.py` (both unchanged since R2), `watcher_policies.json`, five test files.
- **Review clone:** `/mnt/scratch/beta_copies/pair-r3d-20261229` (tree `8c46966de238f3358de611024b73cfe76e97fe8a`); the package beside it, `.diff`; the tested form on `9691f25`, `/mnt/scratch/beta_copies/pair-r3b-20261228`; your R2 form, `/mnt/scratch/beta_copies/pair-r2-20261228`; the last layer alone, `/home/michael/tfm_inbox/vm/lead_20261224/s967_pair/delta_since_s958a.diff`; logs, `/home/michael/tfm_inbox/vm/lead_20261224/s967_pair/logs/`.
- **Boundary:** main is for READING only (the owner's permanent rule, 2026-12-28, 7:56 PM): no program, test or probe is imported or run from main's folder or with main on the program path. For a comparison take the base commit in a scratch copy. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`: with them set a made-up halt path starts the installed alert program. Made-up draws in a temporary folder; no training, no real step, no card, no rig.
- **Who did what, all Claude:** s958a built the round, `/home/michael/tfm_inbox/kr/s958a/docs/drafts/` (READY_s958a.md, with the table of what "on" needs); s967a read it without having written it: BREAK 0, GAP 1, NIT 3, `/home/michael/tfm_inbox/kr/s967a/docs/drafts/m1_model_pair_r3_read_s967a/ATTACK_s967a.md`. The lead laid in its tried correction as it is, set the shipped value and brought the tests in line. **The shipped value and these test lines have been read by nobody but the lead;** s967a ran the same value in a copy.

## What changed since R2
1. **Q1, the workspace is told once.** `_workspace_kind` reads the marker one time and its answer decides to the end: no marker, or a real one that the existing `load_workspace` accepts: the pair; a replay one that it accepts: one model, as practice wants it; anything else: no training, the live model stays, the owner's notice names the file and the reason. Found by s967a and closed: a marker that only LOOKED like replay (a practice marker copied over, or the mode alone) still gave one model without a word.
2. **Q3, the words after a failed put-back** come from the sums of every file: all old, all new, or how many of each. Nothing is said of Step 6 or the reference unless the sums show it.
3. **Finding 2:** the CHECK line holds the marker's path and sha256, or "absent".
4. **The setting ships `true`.** What it means: when WATCHER approves a retrain on an accepted request, two trainings and a pair. **It starts nothing by itself:** both readers are reached only with `trigger_approver.retrain` = `watcher` and `retrain_histories.mode` = `on`; they ship as `person` and `off`, and the loop on real draws has its own switch. These hold real draws, and they are not touched. In practice one model is promoted as before, and a practice request is not even asked for its marker.

## Questions
- **Q1.** Is there still a road on which another model than the due one goes live without a word?
- **Q2.** Is one sentence of the notices still untrue in any mixture of files?
- **Q3.** Does the shipped `true` change anything on main as shipped, or in a practice that runs by itself? Is there one genuine reason, by a line, to ship `false`?
- **Q4, the owner's question.** Does this package bring in a temporary limitation, a duplicate function or an unnecessary performance restriction?

## Limits
1. **What real draws still need, in short** (the table in READY_s958a, ten rows): the owner's word on real-draw activation; the two switches of item 26 with the B129 list; a first live model that has not seen the held-back 300 draws, or 300 newer ones; and his decision that turning the setting off behind a pair is no clean way back. With `true` shipped, the first accepted retrain after those switches makes a pair, so the last point goes to him together with the first.
2. A marker that cannot be told uses up the approval; after the repair a new request is needed.
3. `load_workspace` does not compare a real marker's pinned binding with today's config; the loop's own start does.
4. After a failed put-back a file that is neither old nor new, or is missing, is not named; the counts are true.
5. With the setting off these differ from `9691f25`: the loop's digest check of the promoted model, a live record that changes while it is copied is refused before the training and not after it, and truer words.
6. The limits 2 and 4 of R2 hold. No real training, no real Step 3, 5 or 6 has run in this form.

## Tests on this package on `9691f25` (the Kamrui, processor only, made-up data, stand-in steps)
The files that both landings touch, and the loop and approval files, run again on `c4d7651` while you read; the landing proof runs the whole list there.

| File | Result |
|---|---|
| `test_b140_loop_staged_name` | 38 passed |
| `test_b179_no_final_before_target` | 13 passed |
| `test_loop_real_cycle` | 168 passed |
| `test_loop_real_mode` | 83 passed |
| `test_model_pair_workspace_s958a` | 9 passed |
| `test_practice_loop_item54` | 78 passed |
| `test_retrain_histories` | 321 passed |
| `test_retrain_swap` | 1 failed, 68 passed; red: `test_step6_loads_cpu_fixture[None]` (exit 1); the known case that wants a card, red on the base with the same text |
| `test_watcher_loop_lane_a` | 40 of 40 gates pass |
| `test_watcher_safety_repairs` | 21 of 21 pass |
| `test_watcher_trigger_approval` | 248 passed |

Red before: 16 cases of the histories file and 7 of the new one on your R2 form (s958a's page); the two markers that only look like replay on s958a's form (s967a's probe). Planted faults: four of s958a and two of s967a, each caught.

Known and not of this package: `test_step6_loads_cpu_fixture[None]` wants a card and is red on the base with the same text; `test_a_silent_step_6_is_ended_at_the_draw_time[False]` depends on time and is red now and then on the base too.

## Logs, sha256
- `test_b140_loop_staged_name.log` `3263cedf040f729e4ed3957c19c7082e96cc322bd6362690d3c6763742ae5d90`
- `test_b179_no_final_before_target.log` `06b2846602ba2516e155037737cf75db3232e11e39d70e4407688f6da66fa01b`
- `test_loop_real_cycle.log` `899e6639a9c5af55366aea2ca8b65c96d8b13b522af7efc1a37252c54ac61806`
- `test_loop_real_mode.log` `51ea9c71d6a6ade930d8983a7c6a13c3a3980714c84611bab78c1f27b5955496`
- `test_model_pair_workspace_s958a.log` `2f9255221fc22d21f2551e265b90514c18da84a08afb7f89add49f73074037fd`
- `test_practice_loop_item54.log` `edefd146c71f0c3dfb1e6341f2c7fcd459574bdcdb82d573adcf1c7813df5e28`
- `test_retrain_histories.log` `1b192fd468e98fceaf6e8defbe51d85b00a2991b331dd818b5ea39fadb899e38`
- `test_retrain_swap.log` `9b077d69193f2fbabcd44f7035ee18f733daf60ba0549cf0da2461f115f381ac`
- `test_watcher_loop_lane_a.log` `d2ee6056f9226b352b63988d036b3736a5d528a761384b4fbafbf2d635e04f0a`
- `test_watcher_safety_repairs.log` `4336e65da68fbb1e4dd62e0e03fea34227e8f7ecb3ba3a52d293172cb71ab438`
- `test_watcher_trigger_approval.log` `d03b1e570092e4bc7d835fb1d3330fe4fe61d6f39c25d7546bcc7fc73047aca4`

This package measures no hit rate.
