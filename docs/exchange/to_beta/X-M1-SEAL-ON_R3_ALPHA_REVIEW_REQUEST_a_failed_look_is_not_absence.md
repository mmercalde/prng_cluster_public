# X-M1-SEAL-ON R3: Alpha review request. CODE review before commit: a failed look at a settings file is no longer taken for its absence (M1 items 52 and 53, ON); the last round of this thread

## Prior record
**Searches by the lead** on main `dd0ad96`, 2026-12-29, scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`: those of R1 and R2; the builder's own list (`STREAM_SETTINGS_UNREADABLE`, `lexists`, `X-M1-SEAL-ON`, items 52 and 53) stands in its page.

| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-SEAL-ON_R2_BETA_REVIEW.md` | Q3 LIVE: one failed look in the source checkout records a false absence, writes a missing policy there or refuses right settings. Q1 THEORETICAL: a marker that is moved between the look and its opening. Q2, Q4: no objection | ALREADY RECORDED; Q3 worked in, Q1 is a stated limit |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:66,94`; `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8478-8490, 8501, 8515, 8588, 8592, 8619, 8679`; `OWNER_RULING_file_hash_policy_20261202.txt:9-14` | the governing sources that you named as missing from our R2 list: the cutoff in the existing machinery, the same check by hand and by itself, practice kept, no silent switching off, the ON order, isolation, the sums in the record | ALREADY RECORDED |
| The owner, 2026-12-28, 9:17 PM | "limited to Beta's identified defects. A temporary read failure must not produce an irreversible incorrect grading decision. ... Do not expand the scope." | the order for the round |
| The owner, 2026-12-29, 5:37 AM | "I approve the bounded seal-time correction." | the yes to exactly this correction |
| The owner, 2026-12-29, 7:10 AM, permanent, for Alpha and Beta | "An unreadable or inaccessible file must never automatically be interpreted as a nonexistent file. Distinguish confirmed absence from an indeterminate read failure. Preserve existing state and use established recovery mechanisms." | the rule that this correction follows |

Nothing CHANGES A RULING. **Not searched:** other hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base **`c4d7651834e30c65e97e41535746cf7e499ca286`**, main of 2026-12-29, 6:46 AM; your R2 stood on `9691f25`. Behind that lie documents and the Telegram text for a used-up retrain limit (`c4d7651`), which shares one file with this package, `tests/test_practice_loop_item54.py`. No conflict. Behind `c4d7651` main has documents only: two exchanges, and at `6c60de4` the owner's principle of 2026-12-29, 7:10 AM in CLAUDE.md and AGENTS.md.
- **Under review:** `package_item52_53_on.diff`, sha256 `3c839138ef0dc3fa737526e912aec3631480a549a9740e32eef3b01e47a4b04d`. **New since R2: 9 program lines in `scripts/make_loop_workspace.py` (`_look`, three lines of `stream_settings`) and one test with four cases. Nothing else has changed by a byte.**
- **Review clone:** `/mnt/scratch/beta_copies/item52-r8-20261229` (tree `b7437c3fa0d76e9f35bfd5e57e0aee09a8d2ae56`); the package beside it, `.diff`; your R2 form, `/mnt/scratch/beta_copies/item52-r5-20261228`; what is new alone, `/home/michael/tfm_inbox/kr/s984a/docs/drafts/m1_seal_on_q3_s984a_s984a/delta_s984a.diff`, and the one line of point 4 below; logs, `/home/michael/tfm_inbox/vm/lead_20261224/s984_seal/logs_r4/`.
- **Boundary:** main is for READING only (the owner's permanent rule, 2026-12-28, 7:56 PM): no program, test or probe is imported or run from main's folder or with main on the program path. For a comparison take the base commit in a scratch copy. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`. Made-up draws and folders only; no `create --real` against a real `configs/real_stream.json`, no `--loop` on a real folder, no training, no pipeline step, no card, no rig.
- **Who did what, all Claude:** s984a built it, `READY_s984a.md` in the folder of the delta; s985a read it without having written it: BREAK 0, GAP 1, NIT 2, `/home/michael/tfm_inbox/kr/s985a/docs/drafts/m1_seal_on_q3_read_s985a/ATTACK_s985a.md`. It ran your stand-ins through the whole `create --real`, one failed look at every place where one is made, the second look of `samefile` and the read behind a good look among them: 28 cases refused with nothing changed and right at the retry, 13 of them red without the correction. Its gap is closed with its own tried line (point 4).

## What changed since R2
1. **`_look(path)`** is `os.lstat`, and None only for a name that is truly missing (`FileNotFoundError`). Every other failure of the operating system goes to the refusal that exists already, `STREAM_SETTINGS_UNREADABLE`; nothing is copied, nothing recorded.
2. The three places that asked `lexists` ask it: the source folder, a settings file in the source checkout, a settings file in a stream folder of its own.
3. **One difference from your wording, said openly:** you proposed `samefile(root, src)` alone. A source folder that is TRULY gone still counts as "not the same folder", because a test stand-in moves the source to the clone (`tests/test_loop_entry_real.py:61-64`); a real `git clone` does not. A failed look at it is refused.
4. **Found by s985a and closed:** with the source checkout itself as the stream, a source that vanished between the clone and the look got both files written at its name. `or root == src`: equal names are always the source, and nothing is ever written there.
5. **Your four rows** are the four cases of the new test: each refused with nothing changed in the source, each right at the healthy retry. On the R2 form all four are red.

## Questions
- **Q1.** Is your Q3 closed, in all four rows and at every look and read behind them?
- **Q2.** Do points 3 and 4 leave a road on which the source checkout is written to or a false record is made?
- **Q3.** Does a healthy or an interrupted `create --real` do anything else than in R2?
- **Q4, the owner's question.** Does this correction bring in a temporary limitation, a duplicate function or an unnecessary performance restriction?

## Limits
1. **Your Q1 of R2:** a marker that is taken away between the look and its opening still counts as absent and makes a final wrong refusal on a replay. No program of ours does that during grading.
2. **The separate root:** a link in the place of `configs` AND a failed look at it inside `resolve` is still not seen (s969a N2, your R2). A link that points to itself ends with a `RuntimeError` and not with a named refusal; nothing is written.
3. The limits 1 to 5 of R2 hold: the whole policy file is compared; a linked practice layout made by hand; a loop of links in the marker stops the grading until a person puts it right; the two files are not laid down as one; the landing starts nothing on real draws, `loop_real_mode` is off and `configs/real_stream.json` does not exist.

## Tests on exactly this package, on `c4d7651` (the Kamrui, processor only, made-up files, one file at a time)
| File | Result |
|---|---|
| `silent_steps_vm101` | 4 passed, 174 deselected |
| `test_b183_reader_survey` | 16 passed |
| `test_b189_attack_s529a` | 57 passed, 2 xfailed |
| `test_create_real_stream_settings_s950a` | 20 passed |
| `test_item54_inputs` | 67 passed |
| `test_loop_entry_real` | 2 passed |
| `test_loop_real_cycle` | 2 failed, 176 passed; red: `test_a_silent_step_6_is_ended_at_the_draw_time[True]`, `test_a_silent_step_of_a_rebuild_is_ended[3]` (exit 1); both depend on time, see below |
| `test_loop_real_mode` | 83 passed |
| `test_play_once` | 59 passed |
| `test_practice_loop_aligned_s911a` | 15 passed |
| `test_practice_loop_item54` | 75 passed |
| `test_sequence_alignment_s909a` | 124 passed |
| `test_stage_release_k3` | 18 of 18 pass (exit 1); its control KX0 is red on main too |
| `test_u1_attack_s476a` | 113 passed, 2 xfailed |
| `test_watcher_loop_lane_a` | 41 of 41 gates pass |

`silent_steps_vm101` is the four `silent_step` cases of `test_loop_real_cycle` alone on VM101: the two that were red on the loaded Kamrui end by the clock, and two other cases of the same two tests (`[False]`, `[5]`) were red there in another package's run at the same time.

These are the files that open `make_loop_workspace.py`, but for two: `test_loop_wiring` (it makes a git clone and writes into a home folder) and `test_loop_entry_replay`, which belong to the landing proof. 415 of the 430 test files never open it; what ran green on the R2 form there stays valid, `test_hash_fields_b7_b9_b10_b11` gate by gate among them. Planted faults: `_look` that swallows every error, 4 red; the old `lexists` at the source folder, 2 red.

## Logs, sha256
- `silent_steps_vm101.log` `82ccddae80b4ed95395df9347907bd94761e555b830b92bb9e9a98bf9a928fa0`
- `test_b183_reader_survey.log` `0b059ee5b5321f45f3e2809d693c956b0272327c3bb716c868de4e8309ed3ebf`
- `test_b189_attack_s529a.log` `d62757bad9ad618da54a0b43cdd495252c9938ffb2ed41e21eb918169d9f44a3`
- `test_create_real_stream_settings_s950a.log` `7f31d4783d4220be52909037e06ce75e238586fbc5043730c8a28eaf39d03940`
- `test_item54_inputs.log` `5e4d8c35deb614af0e58bb5d7eea6bc7683890d7dcc866c52c5e48bb08dfcb94`
- `test_loop_entry_real.log` `304703b8876b950962f52225768ad2da2910c256fb4b7220e659240fe9f15d81`
- `test_loop_real_cycle.log` `613ef341bf00388ee97e4a9a7b6d9a33a1b15cb55870529f7249f39b30d41777`
- `test_loop_real_mode.log` `e08c8defab8ef2d8ac833f33abceab89ac4085547c222f9be74209d36420d707`
- `test_play_once.log` `d696087f963b73cf37379004ddf5c507622d11dc1d2e294e42dff0a24c84dede`
- `test_practice_loop_aligned_s911a.log` `f98a25a0517116a05dea723c0454a4dec2c11c90469ed816dc546b20cf2c9cf4`
- `test_practice_loop_item54.log` `a8e63b9dac97c4aa9616608512e98f2d77513494914d27632ff43eb89e9defa6`
- `test_sequence_alignment_s909a.log` `22c0a172bc618c3856e6a412d96b4b2823189e0af3899d0fe4d55a234085db64`
- `test_stage_release_k3.log` `e36397250a62e8cfe7089ad682a6c5637f3c20efa2aed95c06c56439ad41965f`
- `test_u1_attack_s476a.log` `08d5b32dbb234afac6713670eef86ce2b46ff997c710415bcaac0bcba757f35d`
- `test_watcher_loop_lane_a.log` `83552ce34da42001aa74a0d364bd5678b922dc98d0b1e2884204e5d03a68d28f`

This package measures no hit rate.
