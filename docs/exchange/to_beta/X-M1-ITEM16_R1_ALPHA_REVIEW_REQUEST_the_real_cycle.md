# X-M1-ITEM16 R1: Alpha review request. CODE review before commit: the loop runs a real draw from check to seal by itself, also after a stop (M1 item 16, parts 1 to 3); off until the owner turns `loop_real_mode` on

## Prior record

**Searches run** (s842a; run again with part 3's terms by s846a, 2026-12-25, in a worktree at `e08f9ba`). `/bin/grep -rlE -- "<term>" S | sort -u`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` includes the requests). Counts are files.

| Term | Files | Read for this request |
|---|---|---|
| `M1-ITEM16\|ITEM16_R\|M1 item 16` | 1 | the to-do list only: no request or review of M1 item 16 stands |
| `M1-ITEM18\|ITEM18_R\|M1 item 18` | 0 | |
| `M1-ITEM6\|M1 item 6` | 9 | your R1 at `:1-60`; `DEFERRED.md:80` |
| `classify_first_seal\|first_seal` | 3 | row B176 |
| `loop_real_mode\|real_stream\.json`; `due_targets`; `post_draw_diagnostics`; `STREAM_CROSSED\|STREAM_UNBOUND_LEDGER`; `CHILD_STILL_RUNNING\|CHILD_UNKNOWN`; `step_timeout_minutes` | 1; 1; 14; 3; 3; 1 | file names only |
| `seal_too_late\|LOOP_NO_SEAL\|COMPLETE_UNSEALED`; `loop-cycle-retry\|LOOP_CYCLE_STOPPED\|LOOP_SYSTEM_ERROR`; `STREAM_FILES_NOT_SET_UP\|CONTEXT_UNREADABLE\|TFM_LOOP_CHILD`; `FileTrial\|SEAL_FILE_NOT_OPEN` | 0 each | |

**What already records this** (rows of `docs/TODO_CONSOLIDATED.md`)

| Where | What |
|---|---|
| row B129 (`:462`) | WATCHER as the autonomous operator; the activation checklist |
| row B133 (`:466`) | a damaged seal or a lost receipt never passes as "not sealed"; your X-B133-SEAL-DAMAGE R1 to R3 |
| row B139 (`:472`) | a staged file's name counts as an unreleased draw value |
| row B176 (`:509`) | the one-time set-up command for ledger, receipts and floor log; not on main |
| rows B226 (`:557`), B232 (`:563`) | items 6 and 17. B232 limits 1, 2 and 24 "must be closed before real mode, on item 16's brief" (Q4) |
| `docs/drafts/grading_v1/READY_GRADING_CODE_20261128.md:190-193` | a seal made after the draw and before its publication counts, "the rule as ruled" |

**Labels**

| Item | Label |
|---|---|
| The loop runs a real draw from check to seal by itself | ALREADY RECORDED as the requirement (rows B129, B232) |
| The code under review | NEW to you |
| The attacks' findings and the limits | ALREADY RECORDED (`att/`, `pkg/READY_l174a.md`) |
| Item 18's lock interval | ALREADY RECORDED (`DEFERRED.md:80`, your Q7b); its caller is NEW (Q6) |
| CHANGES A RULING | none found |

**Not searched:** the owner's ruling files under `logs/`, the hosts, SER8 archives, the private repository, files not in the repository, most of `docs/drafts/`.

## Request

- **Review class: BEFORE COMMIT.** The loop's launch path on real draws.
- **Base commit:** `56a15b1b77a267c2b245a61c5dc4de27c8d0c17e`.
- **Order on the base:** item 6 (`package_i6_land.diff`), item 18 (`package_lq18.diff`), item 16 parts 1 and 2 (`package_l171a.diff`), part 3 (`package_l174a.diff`), the card fix (`package_s841a.diff`). Items 6, 18 and the card fix are left out when on the base already.
- **Under review: `package_l171a.diff` and `package_l174a.diff` as one thing, and the card fix as the small second part.** Item 18 only as far as item 16 calls it.
- **Read by nobody but its builder:** `pkg/delta_since_l172a.diff`, part 3's corrections after its attack (in the loop +128/-45). Nor was any attack asked to read l171a's (`pkg/delta_since_l170a.diff`). Please look there first.
- **Review clone:** `/home/michael/tfm_inbox/vm/lead_20261224/beta_copies/i16-beta-r1-20261225` on VM101, made by `mk_i16_beta_r1.sh --base <the base>`. HEAD is the base, no remote, the packages applied and not committed. Records: `docs/drafts/m1_item16_beta_r1_20261225/`, in `pkg/` and `att/`.
- **Line places** are those on `e08f9ba` with the five packages. The script prints `MOVED` for a file that a later landing changed.
- **Boundary:** write nothing but your review file. Run things in a temporary directory, on made-up streams only. Start no real `--loop`, no training and no pipeline step. Nothing touches a rig, an outlet or the power of a machine, and no test of items 45 or 47 runs (owner, 2026-12-25, 11:38 AM).

**Who did what.** All are Claude agents; no attacker built what it attacked.

| Part | Built by | Attacked by |
|---|---|---|
| 1 and 2 | l167a, l171a | l163a, l170a |
| 3 | l172a, l174a | l173a (on l172a's form) |
| card fix | s841a | s843a |

Item 18 was built by Codex; the lead says Gemini reviewed it twice, and no such review stands on `e08f9ba`. This request is by s842a, s844a and s846a; none ran a test or a program of the repository. Nothing here measures hit rate.

## What it is

L = `agents/watcher_loop.py`, D = `chapter_13_diagnostics.py`, O = `chapter_13_orchestrator.py`.

On main the loop runs replay and practice only. With the switch on, one look at the real stream does this:

1. **Ask.** `_next_version` (L:2553) asks item 6's release program for its status. Until the owner's first release the loop waits.
2. **Check.** `_check_candidate` (L:2605) runs item 7's two checks on the staged version. Before the stream's first seal, a staged version is then released as backlog (L:2563-2571, `_backlog_open` L:2574).
3. **Pin and grade.** `_pin_real` (L:2391) notes what the pointer says and does not open the version. Chapter 13 grades every new draw of the version (D:262-274, `:282`).
4. **Judge and release.** `_judge` (L:2631) checks the grade, `_release_version` (L:2656) asks for the release, and only then `_open_released` (L:2408) opens the version, by its released digest.
5. **Seal.** Step 6 gets no more time than is left to the next draw (`_limit_step6`, L:2684). The seal's receipt time is compared with the draw time (`_sealed_late`, L:2698). A late or cut seal ends the cycle as `COMPLETE_UNSEALED` with a notice and is not handed on (`_unsealed`, L:2198).

**When something goes wrong:** a first failure of Chapter 13 or Step 6 is tried again at the next look (`_once_more`, L:2174), and so is a program that dies without an answer (`_answered`, L:2525). A second one ends the loop with a notice; for a stopped cycle it holds the step that opens it again (`_way_back`, L:2183). Other errors end the loop and are told once (`_system_error`, L:2227).

**Part 3.** After a stop at any step the next start reads the cycle's own records and goes on from there (`reconcile`, L:1914); by the builder's tests nothing is graded, released or sealed twice. While the ledger, the receipts file or the floor log does not open, or another program holds the ledger, the running loop waits and tells him (`_need_files`, L:2468). A program that hangs is ended: a silent Step 6 a second after the draw time (L:1045-1057), a short program after WATCHER's own 120 minutes and never later than a second after the next midday's draw time (`_child_seconds`, L:2787).

**What is off.** Real mode needs three things (L:341-358): `loop_real_mode` `"on"` (`watcher_policies.json:209-212`, lands `"off"`), `configs/real_stream.json` (not on main), and a workspace made by `make_loop_workspace.py create --real`. **The Chapter 13 lines are not behind it:** they act in every grade with `--pool-source sealed` (default `legacy`, O:1436) (Q5).

**What stands before the switch** (READY_l174a, last table):

- landing items 6 and 18, then these packages;
- row B176's set-up command: build it, then run it once. Without its header lines the loop refuses to start;
- `configs/real_stream.json` with its delay file, the halt path, the scraper's transport and pages, row B139's backup rules, the owner's first release, the real workspace and its checkpoint, row B129's checklist;
- the real Step 6's time, measured once; two test files on VM101;
- the owner's word on who starts the loop again, the step after `STOPPED`, and the gate's route, if he wants it.

## Files

All packages under review together. "Before" is `e08f9ba`; for `scripts/stage_release.py` and `utils/scraper_guards.py` it is `e08f9ba` with item 6.

| File | +/- | Lines before | after | sha256 before | sha256 after |
|---|---|---|---|---|---|
| `agents/safety/kill_switch.py` | 16/6 | 609 | 619 | `dea13a6d04c620fc6a157f2364867999248c7abce5fed6e55c69173f30a193ef` | `5e8d1460e688439099d34d7e24dc0158e68b77ba64d0b8fa4699549e990cbc37` |
| `agents/watcher_loop.py` | 1050/86 | 2623 | 3587 | `a0bbc7762cb80275f3e1a3b2bde718edc1b316eaa66fb805c0a50e3f40c18d3c` | `da46a4e9223454a71452613ea1d6eb622268e4dc5ad77f7e2863e39474a19c59` |
| `chapter_13_diagnostics.py` | 14/1 | 1749 | 1762 | `6d067a5d92af92f32ded80e77b7ebdc3aa2d2ddd253e03c4cc3d06746876340c` | `43260c2a0f5a8cad19868157706cf8f64ee1fa2aa20db1a1e8c4b9f58f12cd0c` |
| `chapter_13_orchestrator.py` | 40/2 | 1593 | 1631 | `0e66480f71cf574f862ff00881abfa89fb4f6cfc35d914c712cae8579c3d886d` | `47e4f65b7792fbd8ba2a4c9897b9af2fc7381e7aff540a703e2f8f53a94e99d1` |
| `scripts/make_loop_workspace.py` | 50/1 | 742 | 791 | `bc0801b25a0c2dcec54c24d7feedcaace64b5dd9d58be1be35280c193eefbe0d` | `6c43f502033936f78b1d4f88ed8893991c32492df07eb3b9e73cc9464190b7cf` |
| `scripts/stage_release.py` (card) | 2/3 | 1495 | 1494 | `491d222d178b4bbf6dcf1c2c145dce64288242c7fd2a44ac8ad54eab8230e756` | `cbe8c94e0afd60f9a1fbd0fa0ec5813f74b2f8a7ae5855e85d42779c22653c93` |
| `tests/test_b140_loop_staged_name.py` | 32/2 | 919 | 949 | `a4ca331e51f1df7f43e64b8330dd369a49354118a8a3064c6f565786b0e4f740` | `94d546cb4f33d21509fabb26767081a9c68cfc8b2f740da1811624cc871d5d30` |
| `tests/test_b183_ledger_header.py` | 13/4 | 1060 | 1069 | `5a6d172d3f2f4003f2f13fa573667f024bc48618b212d3a157577be0cb5ac3aa` | `c07a9d7d6113910f895f1faf765a801e4b6001126cea2e2df100d781f4d4a247` |
| `tests/test_loop_entry_real.py` | 124/0 | new | 124 | new | `cfb5db29dcf713d1b058cec19141d3bc91829340ee68f07af20bf0a7b6de001d` |
| `tests/test_loop_real_cycle.py` | 1664/0 | new | 1664 | new | `2c01cfe378ea7498f7618b8411b1d9510b7e8a7ab127a2d1c33bcc69d10d3510` |
| `tests/test_loop_real_mode.py` | 653/0 | new | 653 | new | `66756354b66169ee7cea09ebdaebb3843dd359a260dcff93094f44c6df8d3d96` |
| `tests/test_stage_release_k3.py` (card) | 92/0 | 1172 | 1264 | `60f575d1462bbcd57ab307ac5370f099977b9f67619a830eb950f77d50d7a404` | `0dcab404764a59b1e451cfebb38747b19fcb13b46355e35b4002b77016c84c48` |
| `tests/test_u5_grading_output.py` | 1/1 | 508 | 508 | `a38b22f1869057f4dba8e0403b265f77031bafa2bd8fa95c2ea970f83a326856` | `1da573cbc7fe4338e2abeefeefcdc92288a011deea989c11bc12c235375c0e80` |
| `utils/scraper_guards.py` | 5/2 | 599 | 602 | `6daf356e6f1f87f265175aa326bd1c9f4a57b8b151cbddab0459ac72d213dbc7` | `576da040616a67011c270a9e1869b94deb1107551fd146f70022798bb6e73578` |
| `watcher_policies.json` | 4/0 | 218 | 222 | `b987dc62a0ca7b028e03cdceb695bb113bf8925fcf96efbcac8aa7a107b5e58d` | `2f0e6080910f6dbf5f1f2155d6d74d23721d4ab613ddbe1637ca55e9e087cf92` |

| Record | What | sha256 |
|---|---|---|
| `pkg/package_i6_land.diff` | item 6; you reviewed an earlier form (X-M1-ITEM6 R1) | `e3cd3708cb8d49a8856f31191aa97f9c485094af4b98f182a58583e692a7d356` |
| `pkg/package_lq18.diff` | item 18 | `e6fe3cca98fb1aeebbf354f00d9549e383f5b82be949f74105a0b59e24a9e2de` |
| `pkg/package_l171a.diff` | **under review:** parts 1 and 2 | `f59212d2160d4723cdc6a921f09b0bde1470be5ae09f26812707255e1f921d2a` |
| `pkg/package_l174a.diff` | **under review:** part 3, whole | `e2f624c665faa4fe4507d877dec47bf5a4aa86c90b09863c50c454b715e006e0` |
| `pkg/package_s841a.diff` | **under review:** the card fix | `1c5829e6d8da886086f3b18ab37e5b36effd7eaaa17ebb29b4e7f49965b5d754` |
| `pkg/delta_since_l170a.diff` | l171a's corrections | `0ecfa4b42ce759350114159d55727616c997b683aead5390e8058d08b41ec90e` |
| `pkg/delta_since_l172a.diff` | l174a's corrections | `48fbbb6ab2e82ff2daaeb464384154a366ec123d9e20f960a91e1e592aefc94f` |
| `pkg/READY_l174a.md` | limits of the whole | `28a4884fc4a37284c8df8455e61017632d9d703d1b0457856bfa0690cea8dc98` |
| `pkg/READY_l171a.md` |  | `257a20d4d98ef66253ceba03c6e4d78875dfeee19258d00dd94c17c76ec52841` |
| `pkg/READY_l167a.md` |  | `0dc7f83ac931c68241a0f35fc461d7d5a58c53f25c68d2dd7dc35520be066b29` |
| `pkg/READY_lq18.md` |  | `4f8abd655018888f8d1ca319e41fe65173773278d6154ec524e3c26288fa0e1c` |
| `pkg/READY_s841a.md` |  | `f4c86b06e060626f7ea18affa1a46ec687d038aab21bc286a38cd2e5be8abe6a` |
| `att/ATTACK_l163a.md` |  | `0ca06fbc2e170b5049f3cc72601ee2dc0b55f4f2f9e154a07b4e2da958374f72` |
| `att/ATTACK_l170a.md` |  | `8866a242a5b2afc354b7ba6ecec4d1c33fc1592eaea9032a6c140704725f4def` |
| `att/ATTACK_l173a.md` |  | `efb0a3dbbe7033d432ec3c2d053cfd15bd95c53d4391df5c4126b0006024c492` |
| `att/ATTACK_s843a.md` |  | `fd5909c99edd64cc8146052c8fa3f65568a200f90f73c1227858f8c50947149e` |

**The advisor's two conditions** (2026-12-24, 9:23 PM):

1. *An ordinary run gives byte for byte the same with and without the ten lines in Chapter 13.* l163a, five one-draw days through the real orchestrator: the same **but for clocks, digests and process ids** (`att/ATTACK_l163a.md`, point 3). l170a repeated it with the later lines; of 28 ledger cases 25 are as on main and three differ as intended (several new draws or a filled-in old one). No Chapter 13 line has changed since.
2. *Beta gets both files.* Both stand whole in the clone; `git show HEAD:<file>` gives the form before.

## The attacks

**l163a:** "BREAK 3, GAP 9, NIT 4. Not ready for Beta." "Now" is by l170a's runs, or as named.

| # | Finding | Now |
|---|---|---|
| B1 | a pool sealed after its draw time was handed on without a word | fixed |
| B2, B3 | one ledger line with half a target stopped everything; an unreadable ledger crashed Chapter 13 | fixed |
| G1 to G4 | a cut grade; a wrong word in a notice; six red tests | fixed |
| G5, G6 | one passing fault stopped the loop; a full disk ended it without a notice | fixed but for limit 1 |
| G7 | three Chapter 13 files hold the draw's value before the release | stated, limit 7 |
| G8, G9 | 14 of 24 planted faults not caught; four rows missing before the switch | the nine that were briefed are caught (READY_l167a); added |
| N1 to N4 | a replaced candidate waits on; the config may be a link; two more | not changed |

**l170a:** "BREAK 0, GAP 8, NIT 3. Ready for Beta: yes, when READY states gaps 1 to 5 as limits or they are fixed." "Now" is by READY_l171a, or as named.

| # | Finding | Now |
|---|---|---|
| 1, 2 | one death of a short program ended the loop; Step 6 blocked before its child got no second try | asked or tried again once |
| 3 | an unreadable outcome-known log during one grade blocked the version for good | graded again once it can be read |
| 4 | the second look passed a pool from another model without a word | the model is asked again; stopped and told |
| 5, 6 | a second stop of one cycle, and errors that are no system errors, were not told | told once |
| 7 | on the walk-forward gate's route a cut seal stops the loop for good | not built; stands before the switch |
| 8, N2 | six of 25 planted faults not caught; test H16 looked past some grades | fixed |
| N1 | a seal both cut and late is told as cut only | stated |
| N3 | a Step 6 that hangs without printing | closed by part 3, by l173a's run |

**l173a,** on part 3 before its corrections: "BREAK 0, GAP 6, NIT 5. Ready for Beta: yes, when READY states gaps 1 to 4 as limits or they are fixed." "Now" is by READY_l174a; **no attacker has checked it.**

| # | Finding | Now |
|---|---|---|
| 1 | any other child that hangs, or a held ledger, held the loop without end and without a word | the child is ended at its limit; the ledger is waited for, told from the second look in a row |
| 2 | a ledger that shuts while Step 6 runs ended the loop | the loop waits |
| 3 | after a restart of the machine a dead child could be taken for a living one | a program in the group must carry the loop's mark |
| 4 | a damaged `context.json` stopped every start, with no word on what to do | the notice names the step; the file is made again |
| 5, 6 | no test failed when a reused number was ended, or when a pinned version went on after its pointer changed | two tests, red with those faults |
| N1 | the header notice did not fit a stream that had worked | two wordings |
| N2, N5 | another program with `--loop` among its words counts as the loop; a person makes the next start | stated |
| N3, N4 | a wrong note when the ending fails; a weaker test line | corrected |

**s843a,** on the card fix: "BREAK 0, GAP 1, NIT 1. Ready to land: yes." GAP-1: the practice learner's way has no test. NIT-1, older: the learner drops `CUDA_DEVICE_ORDER`. Both stand.

## Stated limits

They stand and are not asked again. The rest: `pkg/READY_l174a.md`, "Limits of the whole package".

1. **What still ends the loop until a person starts it again:** an error in its own process, such as a full disk; a program that answers a passing fault with a refusal; a missing Chapter 13 result file; a start while a child of the dead loop still runs (terminal only); before the first seal, an intake that was begun and not finished.
2. One hang can cost up to 120 minutes, and with it that midday's pool. A Step 6 that hangs early holds the loop until the draw time. A short program's first hang stands on the terminal only.
3. Three things can still hold it: a process the system cannot end, a notice file that another program holds locked, and a hung child whose loop was killed; that one a person must end.
4. A ledger that is shut during a grade gives a damaged grade for that version. A ledger or receipts file that was changed, not shut, has no notice from the loop's look.
5. **A pool sealed after its draw and before the publication is counted by the grader** (`READY_GRADING_CODE_20261128.md:190-193`). The owner's question, not asked. The loop tells him and does not hand the pool on.
6. A ledger line dated `9999-12-31`, or one with 200,000 brackets, ends the loop at every start; told once.
7. `post_draw_diagnostics.json`, `.previous_diagnostics.json` and `diagnostics_history/` hold the draw's value before the release. By reading, no step that this loop starts opens them.
8. If Chapter 13 dies between its run counter and its request, that counter goes up twice for the draw.
9. The gate's route refuses an open tail. The person's approval route was not run with a silent Step 6.
10. The real Step 6 was not run and its time not measured. The kills at Step 6 use a stand-in.

## Earlier Beta answers on this subject

| Review | Answer | This package |
|---|---|---|
| `X-M1-ITEM6_R1` Q7b (THEORETICAL, deferred) | item 18's lock interval ends before the pointer move; no caller | the loop is now a caller (Q6) |
| `X-M1-ITEM17_R1` Q1, Q3, Q6 (THEORETICAL) | names before the release in the loop's messages | same label functions used (Q4) |
| `X-B133-SEAL-DAMAGE_R3` Q2 (LIVE, since landed) | a lost receipt told nowhere | the grader still decides; the loop adds `LOOP_NO_SEAL` |

## Second part: importing the stage tool changes nothing

`scripts/stage_release.py` (`:132` with item 6) set `CUDA_VISIBLE_DEVICES` to empty at import, if it was not set. WATCHER's approval of a practice retrain imports it (`agents/watcher_agent.py:5685`) and hands its environment to the step (`:3927`); the practice runner hands its setting to its learner (`scripts/practice/run_practice_loop.py:312-316`). One line moved under `if __name__ == "__main__":` (`:131`); no switch. Gates KE8 (`tests/test_stage_release_k3.py:1114`, red with the old line) and KE9 (`:1133`). Item 16's own way round it (`scripts/make_loop_workspace.py:182-189`) stays. No real step has run with the fix.

## Test results

From the records; nothing was run again.

| File | Passed | Source |
|---|---|---|
| `test_loop_real_cycle` / `test_loop_real_mode` / `test_loop_entry_real` | 145 / 83 / 2 | READY_l174a |
| `test_b140_loop_staged_name` / `test_practice_loop_item54` / `test_watcher_loop_lane_a` (script) | 35 / 46 / 30 | READY_l174a |
| `test_scraper_u4` / `test_stage_release_u3` | 161 / 305 | READY_l174a |
| `test_u5_grading_output` / `test_seal_damaged_b133` / `test_b183_ledger_header` / `test_chapter13_previous_result` | 42 / 56 / 18 / 89 | READY_l171a, without part 3 |
| `test_stage_release_k3` (script) | 15 of 15 gates; control KX0 is red on main too | ATTACK_s843a, item 6 and the card fix only |

- Planted faults: l171a 19 of 20 caught; l174a 13 of 13.
- By the attackers: `test_c13_audit_result_g` GA2 is red with and without parts 1 and 2. Not run: `test_loop_entry_replay`, `test_loop_wiring` (they want VM101).

## Questions

Frame (`CLAUDE.md`, top): what would lose a draw or stop the learning, not every thinkable failure. Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. Lost or twice.** Can a draw be lost, graded twice or sealed twice, after a kill at any step, a second try or the written step? Places: the restart rule (L:1914-1974), with the pinned version that goes on (L:1970-1972); `context.json` made again (L:1986-1988, `:2417-2437`); the seal's second look, which runs Step 6 when no boundary file stands (L:2024-2046, `:2027`); the second grade (L:2738-2750; O:547-568, `:719-733`); several new draws in one version (D:262-274).

**Q2. Handed on without a word.** Can a late pool, half a seal or a pool from another model be handed on and the owner not told, also when the loop ended Step 6 or was itself killed? Places: `_complete` and `_sealed_late` (L:2244-2246, `:2698-2703`), `_unsealed` (L:2198-2212), the model check on the second look and its one exception (L:2033-2036, `:3181-3183`), the end of `_advance` (L:3313-3347).

**Q3. One fault, one missed day.** Beyond the stated limits, does one passing fault, one stop or one missed day still stop the loop? Places: `_tries` and `_once_more` (L:2164-2181), `_answered` (L:2525-2534), the wait after a file error (L:3246-3249), the scraper's config, which every look now reads and where one failed read ends the loop (L:2458-2464, `:2475`), a draw that is not in the version (L:1582-1603), the chain check left to the release program (L:2279-2280).

**Q4. Before the release.** Does an unreleased draw value reach a log, a notice, a learner or a step before the release, beyond limit 7? Places: the pin and the opening (L:2391-2437), Chapter 13's output in `c13_stdout.log` (L:2745) and the checks' `real_<step>.log` (L:2521), the notices (L:488-518, `:2214-2225`), the stop reason (`agents/safety/kill_switch.py:134-166`, B232 limit 24). Are B232's limits 1 and 2 closed in real mode by the order alone, since the loop freezes the version and starts WATCHER's step only after the release (L:1863-1871)?

**Q5. Chapter 13.** Are its lines without effect on an ordinary grade (one new draw, sealed for the arm)? Places: the due draws (D:262-274, `:282`), the decision after a retry (O:546-568), and the round trip through JSON before the digest of every `--result-json` (O:1344).

**Q6. Item 18's caller: does this answer hold?** Can a backlog release still pass after a first seal? **No, by run** (READY_l174a, point 7; `tests/test_loop_real_cycle.py:1587`): the first pool was sealed in time, sealed late, and sealed in time with the loop killed after it. Then ledger, receipts and floor log were put back to their header line, and each time the cycle's own journal kept the backlog closed. An "unknown" that stays holds nothing (`:1605`). **By reading only:** the lock that item 18 asks of a release caller (`scripts/outcome_known_backfill.py:613-627`) is not needed, because only a child of the root's one loop seals; the sibling evidence would matter only if the cycle folders were lost too, and then a new workspace is refused by the binding file. s846a reads that last point more narrowly: the binding holds the workspace's path (L:808-819), so a new one at the **same** path (`scripts/make_loop_workspace.py:248`) is not refused, and only the ledger still tells of a first seal. Also: `_backlog_open` (L:2574-2603); the release program does not ask again (`scripts/stage_release.py:1286-1289`).

**Q7. Off is off.** Does anything act while the switch is off? Lines that replay and practice share: the main loop with `Waiting` (L:3229-3259), `_run_child` (L:2752-2785), `_context` (L:2364-2384), `_halted` (L:1847-1861), the default of `probe_halt` (`agents/safety/kill_switch.py:139-144`). l173a found replay identical with the switch off, on part 3 before its corrections. New since then, and not behind the switch: whether a dead child's group still works (L:1080-1081).

**Q8. The card (second part).** Is there still a way by which a child gets another card setting than its starter? Places: `agents/watcher_agent.py:3927`, `run_practice_loop.py:312-316`, L:2763-2765 (Chapter 13), `make_loop_workspace.py:170` (empty on purpose). Does any program now open the card beside a training: an importer (`daily3_scraper.py:140`, `:760`, `scripts/outcome_known_backfill.py:22`, L:659, L:1802), or L:1235 (`prediction_generator.py`)?

**Q9. Its own children (part 3).** Can the loop end a program that is not its own, or refuse at its start because of one, beyond N2? Can it take a dead child for a living one, or a living one for dead? Can it wait without end and without a word, beyond limit 3? Places: `_end` (L:1050-1057), the group and the mark (L:1072-1098, `:1171-1190`), the refusal at the start (L:1193-1207), the end of a short program (L:2772-2780), the waits (L:2468-2494, `utils/scraper_guards.py:330-344`). Read there, not tried: the limit is worked out after the child has started (L:2773), so a scraper config that fails to open at that moment leaves the child running; programs outside a cycle have no journal (L:2757-2758), so the next start does not see one that hangs.

## Not asked

Items 6 and 18 themselves, the late pool's counting (limit 5), the owner's entries, the landing proof, and hit rate. Not binding; the owner decides.
