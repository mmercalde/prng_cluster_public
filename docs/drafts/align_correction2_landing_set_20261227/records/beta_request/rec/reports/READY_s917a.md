# READY s917a: correction 2, the third and last fix round (practice only)

## Prior record
- Searches, in the worktree at `72128a7`, with `grep -rlE` / `-rnE` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`: `sequence_alignment|[Cc]orrection 2`; `marker.*(lost|missing|deleted)|lost.*marker|without a (workspace )?marker`; `_retrain_<|_retrain_\{|clone.*renamed`; `nothing_imports_attribution_cycle` (the first and last also over `docs/drafts`).
- Found: `docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md` numbers 48 to 57; `docs/TODO_CONSOLIDATED.md` rows B235, B240; `docs/drafts/stale_tests_v1/` for LL-8's gate. The other hits for "marker" are about other markers.
- **ALREADY RECORDED:** the seven cases, the four unnoticed faults and the link to nothing (`READ_s916a.md`, GAP 1 to 3); Step 5 taking placed rows in a folder without the setting (s912a, Limits; s916a, NIT 3); the short path and LL-8's gate (the order). **NEW:** folders that lost two things at once; moved folders; the count of the lines by requirement. Nothing **CHANGES A RULING**.
- Not searched: git history, the hosts, SER8, the private repository, project files outside the repository. Beta's texts of 8:51, 9:06 and 9:28 PM are known to me only as the order quotes them.

**What TFM can do now that it could not:** an aligned practice that lost its marker is refused by Steps 3, 5 and 6 and by the vote harness as long as anything in the folder, or the folder it was made from, still names the rule. Real folders behave as before.

Base: 72128a7d7302fee50e40621003cbb8838ba2b8e4 (first command printed `72128a7`), then `package_s917a.diff`, then `console_limitation.diff` (unchanged from s915a); both apply without a shift, and they belong together. Inputs: `sha256sum -c --quiet SHA256SUMS_lead` printed nothing, exit 0. Proof and scratch folder: `/home/michael/s917a_work` on the Kamrui, removed at the end.

**Two slips of mine:**
1. **A training ran that this job forbids.** A script of mine lost the gate's name, so `test_ll8_attribution_cycle.py` was called with a name it does not know. It then trained its small models on made-up rows, on the processor, 17 seconds. No real file was read, and that result is not used. The script now checks the name first.
2. Two calls of `test_practice_loop_item54` ran the whole file instead of a part and were stopped at their time limit; the file was then run in nine right parts. One call of `test_e2e_vote_harness` passed the shell's two minutes and was moved to the background; I waited for it and ran nothing beside it.

No read or command was refused. Nothing passed 3 GB (highest peak 1.39 GB).

## The list
1. **`proposal_s916a.diff`: done.** Its tests are in, and the fourth test is added (`test_step6_rows_and_the_models_record`, Step 6's own main). Each of the four faults was planted alone: red; taken out: green (`logs/faults.txt`). Its program line in Step 5 came out again: `setting_of` now always looks at the marker itself.
2. **Short path: done, 3 of 3 files green, and 3 of 3 with full paths.** `test_play_once` gets the folders and top programs; its copy of `miner/__init__.py` is empty, because main's own loads the worker, which is a stand-in there that never ends. The loop test's copies get `integration`. No program change.
3. **LL-8's gate: green; the allowed list is unchanged, no test is loosened.** The first way worked. The two checks of the loop's attribution now stand in `tests/test_ll8_attribution_cycle.py` as gates `LL8.loop_votes_from_each_survivors_place` (with the old counting planted as its control) and `LL8.loop_refuses_damaged_places` (37 kinds). The third check, the fixed sum, was there already (`LL8.miss_report_default_is_this_tree`), so the copy is gone.
   **To know:** `--only` with the old gate's name still trains the file's models first. I therefore ran that gate's own lines without them (`logs/scripts/ll8_gate.py`): red on s915a, green now. The two new gates end before any training. The whole file is owed on SER8.
4. **The lost marker: done, 7 of 7** (next section).
5. **Lines: done,** `LINES_s917a.md`.
6. **The test runs: done** (table below).

## The lost marker
All in `utils/sequence_alignment.py` `setting_of`; Steps 3, 5 and 6 now always ask it. No new file, record or switch.
- Where the marker does not name the setting, it asks the source's marker, then the model's record (`models/reinforcement/best_model.meta.json`) here and in the source. If one names the rule: refused.
- The source is the one the marker names. If it names none, it is the folder beside it that a clone's name gives. A renamed clone is still known by the name in its own marker.
- A clone whose source is gone is refused. **A source that is there without a marker stays off,** as every real retrain needs it.
- **Added beside the seven cases:** Step 5 refuses placed rows in a folder without the setting. Before, it made a model from them whose record did not name the rule. It looks at the first megabyte of the scored file; there is no second load.

Shown through the real programs at their own command lines (job maker, Step 5's main up to the fit, Step 6, harness), with clones made by the real `_make_clone`: **all seven cases** (eight tests; case 7 as "renamed" and as "made by hand") red on s915a, green now, nothing written, the old model's record untouched. Four faults planted in the new lines: all noticed.

**The other side** (live folder, real workspace, old practice, the clone of each, and a record that is missing, no JSON, or a list): they go on. 81 outputs compared with s915a: **0 different** once clock, memory use, the program's own sum and what is made of that sum are taken out. This was against s915a, not main; the comparison with main is the lead's.

**A damaged record as well as a lost marker:** if the clone's source or its name still tells, refused. If nothing does, bare rows are counted the old way by Step 3, and Step 5 trains from them and writes a new record in the damaged one's place. Step 6 refuses a damaged record itself, as on main.

**A folder in which nothing is left** (no marker, no readable record, no source, another name):
- It can still hold one aligned thing, the scored rows with their places. **Steps 3, 5 and 6 refuse them.** The harness votes them by the rule, not the old way.
- Rows without a place look like any live folder's there and are counted the old way. **This is the limit that stays.**

## Tests (short path, a tree with git, one file at a time)
| File | Result | File | Result |
|---|---|---|---|
| `test_sequence_alignment_s909a` | 114 | `test_practice_loop_item54` (9 parts) | 74 |
| `test_sequence_alignment_lines_s913a` | 18 | `test_practice_random_control` | 34 |
| `test_practice_loop_aligned_s911a` (4 parts) | 14 | `test_e2e_vote_harness` | 16 gates, 18 mutants |
| `test_loop_attribution` | 1 | `test_e2e_vote_ordering` | 6 gates, 3 mutants |
| `test_retrain_histories` | 257 | `test_console_o2_practice` | 17, 12 skipped (`node`) |
| `test_play_once` | 59 | `test_retrain_swap` | **63, 1 red** |

- **The red:** `test_step6_loads_cpu_fixture[None]`, "Found no NVIDIA driver"; the same red with the same text without the package.
- **Planted faults:** 20 of 20 of the earlier ones, 4 of 4 of the read, 4 of 4 new. The one in `attribution_cycle.py` was checked by comparing the sums as LL-8's gate does, not by running that gate.
- **Chain** (`chain_worlds.py`, 158 worlds): 116,268 comparisons, 0 different, 0 refused. One line of the script changed: the attribution's helper is now in LL-8's file. The first run, before that line, reported that missing helper once for each world.
- **Tests changed on purpose:** a folder without a marker now imports `utils/sequence_alignment.py`, so that test asks that the loop's program is not loaded; and the "real style" folder was made from an aligned practice, which is case 7, so it now names a checkout.
- Paths were searched first: every hit stays in made-up folders. `test_e2e_vote_harness` names `~/tfm_worktrees/e2e-map` as a fallback this tree does not need.

## Limits
- Only the record in `models/reinforcement/` is asked. A model written to another `--output-dir` does not tell.
- Marker and record are read as a check; their sums are not put into the step's own record (the marker's was not before either).
- `STOPS_s917a.md`: no new stop on a road that the loop or a retrain takes on real draws; three that a person can meet by hand.
- s912a's section "What an edited file can still do" stands.

## Owed
- SER8: `test_ll8_attribution_cycle` whole, and the other files the order names (`test_item4_step2_reach`, `test_item4b_input_binding`, `test_item4c_history_binding`, `test_training_curves`, `owed_step5_s911a.py`).
- The lead's comparison over the kinds of folder. **One kind more, an aligned practice without its marker:** in `real_unchanged.py`, `put` writes no marker for it, and `models/reinforcement/best_model.meta.json` is written with `{"data_context": {"sequence_alignment": {"rule": "last_hit_most_frequent_gap.v1", "status": "hypothesis"}}}` before the first program starts. Expected with the package: Step 3 exit 1, Step 5 exit 2, Step 6 exit 1, harness not 0, no output file. `compare.py` does not fit it, because main goes on there: read the exits.

## Lines (`count2.py`): 529 in 19 files, before 515; limit 541
The lost marker is **14 more lines, limit 25**. Counted as lines that are new or changed against s915a it is 30: 24 in `utils/sequence_alignment.py`, 6 in Step 5, some of them only moved or reworded.

FIX ROUND 3: lost marker, cases refused 7 of 7; real folders as before yes (81 outputs against s915a, 0 different; the comparison with main is the lead's); a folder with nothing left: rows with a place are refused by Steps 3, 5 and 6, rows without one are counted the old way (stated limit); planted faults noticed 4 of 4; short path green 3 of 3 files; LL-8 gate green yes, allowed list unchanged yes; program lines 529 (lost marker 14, limit 25; whole 529, limit 541), files 19; new stops on a real road 0 (by hand 3: a retrain's clone whose source is gone, a workspace made from an aligned practice, a workspace made from a folder with a damaged marker); tests green 11 files, red 1 (test_retrain_swap, one case: no NVIDIA driver, the same without the package); not done: test_ll8_attribution_cycle whole (it trains; owed on SER8); package sum 4590977622e4
