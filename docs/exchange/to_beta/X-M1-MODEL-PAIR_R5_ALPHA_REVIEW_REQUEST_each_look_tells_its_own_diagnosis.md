# X-M1-MODEL-PAIR R5: Alpha review request. CODE review before commit: a later look tells its own diagnosis (one point, your R4 Q2)

## Prior record
**Searches by the lead** on main `6fabcee`, 2026-12-29, `grep -n` in `agents/*.py` and `tests/*.py`: `PROMOTION_UNFINISHED`, `notice_once`, `_step6_missing`, `retrain_refusal`, `launch["reason"]`. Those of R1 to R4 stand. Nothing beyond the two places that your R4 names was searched, by the owner's word below.

| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-MODEL-PAIR_R4_BETA_REVIEW.md` | Q2 LIVE: a second fault's right diagnosis is lost, the saved reason and the notice keep the first one's words; Q1, Q3, Q4 no objection | ALREADY RECORDED; closed here |
| The owner, 2026-12-29, 10:08 AM | "Yes, I approve the model-pair correction and Beta R5, strictly limited to the remaining incorrect status message. Preserve identical-notice suppression, accurate reporting when the diagnosis changes, historical notices, existing recovery behavior and autonomous continuation. Keep R5 proportionate. Do not reopen previously resolved findings without new evidence." | the order for this round |
| The owner, 2026-12-29, 7:10 AM, permanent | "Diagnostic messages must accurately describe the actual recovered state." (the whole principle: AGENTS.md, section 4, rule 10) | the rule |

Nothing CHANGES A RULING. **Not searched:** other hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `fb42120` (main since then, `c11b2ac`: exchange documents only); your R4 form stood on `00aef4d`. Between them lie documents and the code of items 52 and 53 (your X-M1-SEAL-ON R3); the package applies without a change, and the tests below ran WITH that code.
- **Under review:** `package_model_pair.diff`, sha256 `aca7c3a7e7838f184134c2fd8785c9896fc366d1102d443fd98564c266f77398`. **New since R4, and alone under this review: 6 program lines in, 1 out, in `agents/retrain_check.py` and `agents/watcher_trigger_approval.py`, and two tests (three cases).** Nothing else has changed.
- **Review clone:** `/mnt/scratch/beta_copies/pair-r5b-20261229` (tree `da324bab1d4d609305eb5125a1e9386f19adeffc`); the package beside it, `.diff`; your R4 form, `/mnt/scratch/beta_copies/pair-r4-20261229`; what is new alone, `/home/michael/tfm_inbox/vm/lead_20261224/s991_pair/delta_since_r4.diff`; logs, `/home/michael/tfm_inbox/vm/lead_20261224/s991_pair/logs/`.
- **Boundary:** main is for READING only (the owner's permanent rule, 2026-12-28, 7:56 PM): no program, test or probe is imported or run from main's folder or with main on the program path. For a comparison take the base commit in a scratch copy. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`. Made-up draws in a temporary folder; no training, no real step, no card, no rig.
- **Who did what, all Claude:** the lead wrote it; s991a read it without having written it: BREAK 0, GAP 2, NIT 1, `/home/michael/tfm_inbox/kr/s991a/docs/drafts/m1_pair_r5_read_s991a/ATTACK_s991a.md`. Gap 1 (point 1, last sentence) is closed with its own tried half line, gap 2 with the second test; both are read since by nobody but the lead. Its nit is limit 1.

## What changed since R4
1. **The saved reason** (`recover()`, the branch for an open going-live): where a launch still says `RETRAIN_PROMOTION_UNFINISHED`, its reason gets the words of this look. A launch that says anything else (a refusal, a finished promotion, a start that a kill cut off) is left alone, so no other road reads a changed reason. Only a fault of going live itself does this (`if promoting`): a clone that cannot be removed later must not hide that Step 6 failed (s991a, gap 1); it is told by its own notice.
2. **The notice** (`notice_once`): for this one code the words belong to the comparison. Equal words stay quiet at every look; other words are told and saved once more; a notice that is there is never changed. It holds for the first look and for every later one, because both go through this function, and for notices saved before this change, because the words were always stored.
3. **One sentence made equal:** when Step 6 raised, the first look said "Step 6 returned no result (RuntimeError: ...)" and a later look "RuntimeError: ...". The same fault would now have been told twice. The later look uses the first one's words.

## Every text that the changed functions write
| Text (saved reason, notice, or both) | Moment | What is known then |
|---|---|---|
| "the present state of the live files could not be verified (error)" | the sums of the live files cannot be read | nothing of the files, and it says so |
| "going live is not finished and putting back failed (error). N of M live files are new, K old", or "All M ... as they were", or "The new model stands whole" | a rename or flush failed and so did putting back | the sums, counted after the failure |
| "... stands whole in the live folder, but going live is not finished" | the line PROMOTED could not be written | every rename is done |
| "RETRAIN_REFUSED: ...; the live model stays" | everything was put back, or never moved, and REFUSED is written | closed; this text is not changed |
| "the new model is live, but Step 6 failed" or "did not start (error)" | going live is done | whether Step 6's process began |
| the bare error of a clone that stays (notice only) | behind a finished or refused going live | the reason keeps its true words |

## Questions
- **Q1.** In your sequence of R4 (two different disk errors, one model and a pair): do the saved reason and the notice now tell what the last look saw?
- **Q2.** Are equal words quiet, and is recovery, the journal, the files and the next healthy look what they were?

## Limits
1. A diagnosis that comes BACK after another one (A, then B, then A again) gets no third notice: its words were told already. The saved reason is always the last look's.
2. The limits of R4 hold.
3. **Not shown on a graphics card.** `test_step6_loads_cpu_fixture[None]` wants one and has not run on this package; results on the processor do not establish that the pair is right on the card. The owner keeps this check open (12-29, 11:29 AM); such a run has its own yes.
4. Three texts can change by themselves from look to look and then give a notice at each look while the fault lasts: the last log line of a Step 6 that never started, the file name of a clone that cannot be removed, and the free bytes in the rare double fault "disk full and putting back failed". On your R4 form they were told once and went stale.

## Tests on exactly this package (the Kamrui, processor only, made-up data, stand-in steps)
| File | Result |
|---|---|
| `test_b140_loop_staged_name` | 38 passed |
| `test_b179_no_final_before_target` | 13 passed |
| `test_loop_real_cycle` | 178 passed |
| `test_loop_real_mode` | 83 passed |
| `test_model_pair_workspace_s958a` | 9 passed |
| `test_practice_loop_item54` | 79 passed |
| `test_retrain_histories` | 331 passed |
| `test_retrain_swap` | 1 failed, 68 passed; red: `test_step6_loads_cpu_fixture[None]` (exit 1); needs a graphics card, red on the base commit as well |
| `test_watcher_loop_lane_a` | 41 of 41 gates pass |
| `test_watcher_safety_repairs` | 21 of 21 pass |
| `test_watcher_trigger_approval` | 256 passed |

Red before: both cases of `test_a_later_look_tells_its_own_diagnosis` on your R4 form (`../logs_vm/new_test_on_r4_form.log`); `test_a_clone_that_stays_does_not_hide_a_failed_step6` without `if promoting`.

## Logs, sha256
- `test_b140_loop_staged_name.log` `cb678aaf1f6fd0123ef9a71c0b5474e0c60813a6c4acf1f15906b610c2cd3061`
- `test_b179_no_final_before_target.log` `74733036069c859a699eea1a82b919663fe2c7a83eeb9c90138edced85eb94f0`
- `test_loop_real_cycle.log` `e26bc699852a91592272ceda0cbbc1740ed5e6600fc88c40ed1623fd3d958e01`
- `test_loop_real_mode.log` `298ce955277c1a5b4b1236329dc8467e25d74377e7e72981820477d6fbb8ddc3`
- `test_model_pair_workspace_s958a.log` `07b700706112ed59f75d1629c95b9769c35c3dc333159df3dfb90184040ffb93`
- `test_practice_loop_item54.log` `25af5ebb1a017054a84c9da36ffcbfed2728f0c06279178e1addb3eebdd99dfb`
- `test_retrain_histories.log` `3b7fadeb6f192d8ee3023f5a0000f3091728719b33363dad084c19f611c6d6d4`
- `test_retrain_swap.log` `bd27b03d151856f4d0eebc1ff48fd2132831f9db3cd769bd8a2463a1e64e8de9`
- `test_watcher_loop_lane_a.log` `e5534cbc3ee416b0e96a2dd3365f8b6e0bfec6c1a62fa818f6bc534e34dfa303`
- `test_watcher_safety_repairs.log` `9b09a03db71fa30edc9cc739617eb59067739955f8f88a1c525dc4d271ec74a2`
- `test_watcher_trigger_approval.log` `6469440451e4744674b9a9830283b4485b5abd985b8c410d27ffa962e9b6264b`

This package measures no hit rate.
