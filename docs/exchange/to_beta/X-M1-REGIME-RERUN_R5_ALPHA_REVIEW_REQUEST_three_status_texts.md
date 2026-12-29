# X-M1-REGIME-RERUN R5: Alpha review request. CODE review before commit: three status texts tell the state at their own moment; nothing else; synthetic practice only; off

## Prior record
**Searches by the lead** on main `80fb74a` and `de88006`, 2026-12-29: those of R1 to R4 stand; for this round your own R4 names the two places. The reader's own searches stand in its page.

| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-REGIME-RERUN_R4_BETA_REVIEW.md`, Q2 LIVE | the approval says "the rerun is put back" before anything is put back; the refusal speaks for the checkpoint before it is looked at | ALREADY RECORDED; both worked in |
| the same review, Q1 and finding 1 THEORETICAL, Q4 SUGGESTION | | ALREADY RECORDED; not built, by the owner's word below; they go to the to-do list with your evidence and corrections |
| The owner, 2026-12-29, 11:29 AM | "approve the regime-rerun correction and short Beta R5, strictly limited to the two premature status messages and their corresponding verification tests. ... Preserve existing restoration, cooldown, journal, checkpoint and autonomous recovery behavior. Preserve the practice-only restriction and existing activation setting." | the order and the limit of this round |
| The owner, 2026-12-29, 12:57 PM, point D | "Approved: the additional inaccurate status-message correction and its corresponding test. Keep the existing recovery behavior unchanged. Include it within R5 without commissioning another review round." | the third text, found by our own reader |
| The owner, 2026-12-29, 7:10 AM, permanent | "Diagnostic messages must accurately describe the actual recovered state." | the rule |

Nothing CHANGES A RULING. **Not searched:** other hosts, the private repository, the owner's practice runs.

## Request
- **Review class: BEFORE COMMIT.** Base `de88006`; your R4 stood on `82dd435`. Between them landed items 52 and 53, Step 1's rows and the model pair, all with your reviews, and exchange documents. The model pair changes two of the same test files (`test_b140_loop_staged_name`, `test_practice_loop_item54`), so the package was fitted onto it: both sides' lines are kept, none of this package's lines differs but two empty ones. The tests below ran WITH the rows and the pair.
- **Please inspect only the delta since R4,** two files in `/home/michael/tfm_inbox/vm/lead_20261224/s994_regime/`: `delta_since_r4.diff` (2 program lines for 2 in `agents/watcher_loop.py`, one changed word in `tests/test_practice_loop_item54.py`, one new and one longer test in `tests/test_s965a_regime_leftovers.py`) and `third_sentence.diff` (1 program line for 1 in `agents/watcher_loop.py`, three asserts in `test_r2_3b_journal_lost_after_the_renames_is_refused`).
- **The whole package:** `package_regime_r5b.diff`, sha256 `65793ce617907356c80eb01f212d59944d85d1dd1ed9bab4b9e5df05c5bd8c56`. **Review clone:** `/mnt/scratch/beta_copies/regime-r5b-20261229` (tree `dc935ede9dbafe785971cc1e33795b5761f36dcc`); the package beside it, `.diff`; logs, `/home/michael/tfm_inbox/vm/lead_20261224/s994_regime/logs5b/` (the red ones of your R4 program: `s994_regime/logs/`).
- **Boundary:** main is for READING only (the owner's permanent rule, 2026-12-28, 7:56 PM): no program, test or probe is imported or run from main's folder or with main on the program path. For a comparison take the base commit in a scratch copy. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`. Made-up draws in a temporary folder; no card, no rig, no real step, no training.
- **Who did what, all Claude:** the lead wrote it; s993a read it without having written it: BREAK 0, GAP 1, NIT 2, `/home/michael/tfm_inbox/kr/s993a/docs/drafts/m1_regime_r5_read_s993a_s993a/ATTACK_s993a.md`. Both texts held at every moment it tried, no program reads the old words, and its three planted faults were caught. Its gap is the third text; that correction is the lead's and has been read by nobody else.

## What changed
1. The approval of a rerun that died before its seal says `not_due (rerun interrupted before seal)`.
2. The refusal, when a file is not the old one again, says "restoration is incomplete; the checkpoint has not yet been checked".
3. The refusal of a rerun whose swap journal is lost (no COPIES line, old files beside the live ones) ends with "approval.json already records that the rerun did not finish" and no longer with "nothing was written". It says "did not finish" and not "interrupted", because a rerun that failed by itself comes the same way with `APPROVAL_FAILED`. The state is handed to the same common function as in your F1.
4. Tests: a read error before the put-back (new: the approval tells the interruption, nothing is put back, no PUT_BACK; two clean starts finish it); a kill behind the new checkpoint as a third case of the refusal test.

## Every text that the approval's resume and `_regime_close` write
| Text | Moment | What is known then |
|---|---|---|
| `not_due (rerun interrupted before seal)` | a RUNNING approval whose process is dead, no seal | no seal and no cooldown was recorded; it says nothing of the files |
| `not the old file again: ...` and "restoration is incomplete; the checkpoint has not yet been checked" | behind the put-back, before the checkpoint | at least one file has not its old sum; the checkpoint is compared only in the next line |
| "it has no COPIES line, but ... lie beside the live files; nothing was put back", with "approval.json already records that the rerun did not finish" | before any put-back, behind the approval | nothing was put back; `approval.json` stands on `INTERRUPTED` (written by this same start) or `APPROVAL_FAILED` (written when the step failed) |
| journal `PUT_BACK` | behind the sums and the checkpoint | every file has its old sum; the checkpoint is written again if its sum differed (your finding 1) |
| "the rerun ended before its seal (...); the old model seals [6] at the next start" | behind `PUT_BACK` | the files are back, unsealed |
| "decision.json is lost ...; the old files are back, nothing was sealed" | behind a finished undo | the same |

## Questions
- **Q1.** Is each of the three texts true at every moment at which it is written or can be read?
- **Q2.** Did anything but the three texts change: restoration, cooldown, journal, checkpoint, recovery, the practice-only limit, the setting?

## Limits
1. The common advice around the second text fits a wrong sum badly ("or make it readable again") and does not say that the old bytes lie beside the file as `.<name>.before`; following it leads to one more refusal and to no loss (s993a, N1 and N2).
2. The limits of R4 hold.

## Tests on exactly this package (the Kamrui, processor only, made-up data, stand-in steps)
| File | Result |
|---|---|
| `red_before_third` | ended (exit 1); on the program WITHOUT the third correction, the new test alone: red as it should be |
| `test_b140_loop_staged_name` | 38 passed |
| `test_b161_sealed_write_back` | 60 passed |
| `test_loop_real_cycle` | 178 passed; run on the form without the third text (12:44 to 12:56 PM); an earlier run beside two other jobs had 2 reds, both one-second limits: test_a_silent_step_6_is_ended_at_the_draw_time[False], test_a_silent_step_of_a_rebuild_is_ended[5] |
| `test_loop_real_mode` | 83 passed |
| `test_practice_loop_aligned_s911a` | 15 passed |
| `test_practice_loop_item54` | 135 passed |
| `test_s965a_regime_leftovers` | 14 passed |

Red before, on your R4 program with the new tests: 4 of 14 cases of `test_s965a_regime_leftovers`, the read error and all three cases of the refusal. On the program without the third correction: `test_r2_3b_journal_lost_after_the_renames_is_refused` is red (`red_before_third.log`).

## Logs, sha256
- `red_before_third.log` `9b35aa27e175baf9a0c51c58b3478b2599acbcbd4cde73eadc6e1a1a5cbf4347`
- `test_b140_loop_staged_name.log` `297c47538fc101deff83a0da886700ad4562dea935a4212f88dc33411dd9730d`
- `test_b161_sealed_write_back.log` `e8e83a8170491afb0f5fc2b2ae09d6a5dc5d6e39c8654b54a0cfad11a33f8abf`
- `test_loop_real_cycle.log` `00ce45fb8e6cd043f016bab854f858a300dc622fdf362d0445729f4b25dfc60e`
- `test_loop_real_mode.log` `fd2299c8874b3fddcf19ec6aaf39c589bedb30f316bfe1b0b851569766f5b768`
- `test_practice_loop_aligned_s911a.log` `de418105242771a1556885b6f3040c0b3c46740b5d7539b669994f984dd08535`
- `test_practice_loop_item54.log` `71d7142fad09591603b8db08ad36ddc9aae3d77d24d3818f07e22b5db6ec2d42`
- `test_s965a_regime_leftovers.log` `dbde766928880ef7b8d59a505b4a5e36ab7de2cb89fce8eebd0df8d6d8baff81`

This package measures no hit rate.
