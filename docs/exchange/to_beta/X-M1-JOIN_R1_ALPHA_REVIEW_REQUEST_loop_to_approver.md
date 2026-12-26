# X-M1-JOIN R1: Alpha review request. CODE review before commit: in a practice run on made-up draws, the learning loop hands Chapter 13's retrain request to WATCHER's existing approver (M1 items 25 and 31); off until `trigger_approver.retrain` is `watcher` in that run's own workspace

**Item 26 stands in this tree with tonight's correction, which is not the subject of this request:** in one function (`_orderings`, `agents/retrain_check.py:493-503`; `pkg/delta_l223a.diff`; your own text of 2026-12-25, 10:58 PM) each draw of the retrain test now gets the vote that was made for it, also where the file holds a date's evening before its midday.

## Prior record

**Searches run** (again by s873a, 2026-12-25, on main `c6ed5ce`). `/bin/grep -rlE -- "<term>" S | sort -u`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` includes the requests). Counts are files.

| Term | Files | Read for this request |
|---|---|---|
| `M1-JOIN\|loop_trigger\|_watcher_retrain` | 0 | no request or review of the join stands |
| `retrain_check\|retrain_swap` | 0 | |
| `1:21 PM\|1:44 PM` | 2 | the row on audit-only triggers (`docs/TODO_CONSOLIDATED.md:257`), which names the 1:21 PM word; `CHAT_BETA_MESSAGES_20261224.md`, its section 20 (`:1011`), your own words on this join. The 1:44 PM words are in no document of S |
| `trigger_approver\|trigger_approval` | 12 | row B225; the answers table of Gemini X-M1-ITEM25 R1 |
| `M1-ITEM26\|item 26` | 12 | row B225 |
| `M1-ITEM54\|run_practice_loop` | 8 | row B234; findings 2 to 4 of Gemini X-M1-ITEM54 R2 |
| `record-only\|audit_only` | 24 | your X-M1-ITEM21 R1, from its start to Q2; the rest by name only |
| `cooldown_graded_draws\|max_streak` | 5 | row B225 |
| `human_check_unavailable` (also in capitals) | 2 | file names only |
| `has_live_model\|no live model\|record is missing` | 0 | |
| `M1-ITEM20B\|item 20 part b` | 4 | row B224; your X-M1-ITEM20B R1, only its lines on the cooldown |

**What already records this** (rows of `docs/TODO_CONSOLIDATED.md`)

| Where | What |
|---|---|
| `:264` (items 6 and 5, loop wiring) | the rule of 2026-11-30, word for word: "No manual approvals: loop requests are record-only" |
| row B129 (`:484`) | the owner, 2026-12-10, 10:23: "retrain moves to watcher after the per-swap check has landed, on sealed grading, with the cooldown and the cap." |
| row B224 (`:578`) | item 20 part b, landed as `53f2404`: Chapter 13 reads its cooldown file again in each cycle |
| row B225 (`:583`) | WATCHER's approver (item 25), its switch and its limits |
| row B234 (`:587`) | the practice loop (item 54) and its limits |
| row B129, note of 2026-12-25 | the first practice run: Chapter 13 asked for a retrain at every draw from the first graded miss on; only the pause held it back. Your word of 1:05 PM: keep the finding, do not redesign the triggers now. The second run has a pause of 50 |

**The owner's words of 2026-12-25**

- **1:21 PM**, as the package quotes them (`agents/watcher_loop.py:15-16`): "The November 30 record-only restriction is amended to allow the learning loop to pass retraining requests to the existing approval system."
- **1:44 PM**, point 2, whole, word for word: "2. WATCHER approval
  - Permit WATCHER to act directly on Chapter 13 retraining requests without LLM approval in synthetic practice runs only.
  - Preserve the agreed 50-draw cooldown, three-approval limit and existing model acceptance safeguards.
  - Real-draw approval requirements remain unchanged.
  - Autonomous operation still requires separate owner authorization."
- **1:44 PM**, of point 1 (item 26, model comparison): "If comparison cannot be completed reliably, retain the incumbent."

| Item | Label |
|---|---|
| The loop hands Chapter 13's request to the approver | CHANGES A RULING: that of 2026-11-30, by the owner's own amendment above |
| `loop_trigger`: no language model's check, in practice only | CHANGES A RULING (only an "accepted" request was eligible), by his words of 1:44 PM |
| The approver, its pause and its cap; the practice loop | ALREADY RECORDED (B225, B234) |
| The code under review | NEW to you |
| The base now holds item 20 part b (Q5) | ALREADY RECORDED (B224); how it meets the join is NEW |
| The switch set after the first draw (limit 1, Q6) | NEW, found by s856a while this was written; run again on item 26 before tonight's correction, and on `53f2404`; not run again on `c6ed5ce`, where of the programs it uses only `agents/retrain_check.py` has other bytes, in `_orderings` alone |

**Not searched:** the owner's ruling files under `logs/`, the full text of `docs/drafts/`, git history, the hosts, SER8 archives, the private repository, files not in the repository.

## Request

- **Review class: BEFORE COMMIT.** The loop's launch path and the approver's rule on who may ask.
- **Base commit:** `c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1`.
- **Order on the base:** item 26 (`pkg/package_i26.diff`), left out when it is on the base already; then the join.
- **Under review: `pkg/package_l181a.diff` alone.** Item 26 only as far as the join calls it.
- **Read by its builder only, as far as these records show:** `pkg/delta_since_l178a.diff`, the fit to the corrected item 26 (runner and tests); and in item 26 `pkg/delta_l186a.diff`, its correction before tonight's (8 lines in `agents/retrain_check.py`), and tonight's.
- **Attack on the join:** `att/ATTACK_l185a.md`, sha256 `a44ea383be4ccafae1222935d84e0e769baf0d9748ff4fd5246cd1c7598bd333`: BREAK 0, GAP 2, NIT 7, "can go to Team Beta". On `534cc49` with item 26 before l186a. 84 cuts in one retrain cycle: no draw lost, doubled or sealed with a wrong model; at `person` the same files and lines as without the join. The join was not changed after it; item 20 part b came into the base after it. GAP 1 (settings typed wrongly by hand refuse every retrain, loudly, and the look before the first draw does not name them) and GAP 2 (after a cut between checkpoint and seal `retrain.json` can say "the old model seals" although the new one does; the seal is right) stand as limits; so do the NITs, among them five of twelve planted faults that no test of the package catches.
- **Review clone:** `/home/michael/tfm_inbox/vm/lead_20261224/beta_copies/join-beta-r1-20261225` on VM101, made by `mk_join_beta_r1.sh`. HEAD is the base, no remote, the packages applied and not committed. Records: `docs/drafts/m1_join_beta_r1_20261225/`, in `pkg/` and `att/`.
- **Line places** are those on `c6ed5ce` with item 26 and the join; each was opened there. Since `53f2404` main has gained documents and the Observation Console's practice import; no program or test cited here changed a byte. The script refuses a base on which a file of the join, or one of the item 26 programs cited here, has other bytes. Item 20 part b moved only lines of T; item 26, made anew on `c6ed5ce`, and the join apply there with no shift.
- **Boundary:** write nothing but your review file. Run things in a temporary directory, on made-up draws only. Start no real `--loop`, no training and no pipeline step. Nothing touches a rig, an outlet or the power of a machine.
- **Tests you may run on VM101:** these four at most, one at a time, none on a card: `tests/test_practice_loop_item54.py` (65 tests, about 6 minutes; `-k` takes a part), `tests/test_b140_loop_staged_name.py` (2 seconds), `tests/test_watcher_trigger_approval.py` (7 seconds), `tests/test_chapter13_storage_errors.py` (3 minutes). The times are from the Kamrui; each needs under 0.6 GB. Run them in a copy of the clone in a temporary folder, because the first leaves a `watcher_decisions.jsonl` at the top of its tree. In that copy: `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR=<temporary folder> WL_SELFTEST_DIR=<temporary folder>/wl PYTHONPATH=$PWD:$PWD/tests ~/venvs/torch/bin/python3 -m pytest -q -p no:cacheprovider <file>`. Not `tests/test_retrain_histories.py`: one of its tests runs the real vote program with a small neural net and `--allow-gpu`.

**Who did what.** All are Claude agents. s848a wrote the route (`pkg/ROUTE_loop_approver.md`), l178a built the join, l181a fitted it to item 26 as corrected by l177a. l182a attacked item 26, not the join (`att/ATTACK_l182a.md`); l186a then closed its GAP 3: a model file without its record is a live model that cannot be compared. s856a wrote this request; s857a brought it onto that item 26; s860a brought it onto `53f2404`, s873a onto `c6ed5ce`; s879a brought it onto item 26 as corrected tonight by l223a, and ran the tests named below.

## What TFM can do with it

In a practice run on made-up draws, TFM retrains itself without a person. Chapter 13 asks; WATCHER's approver decides; item 26 trains in a clone and compares the new model with the live one on the same 300 draws; the same cycle then seals with whichever model is live. As shipped, nothing of this acts: the switch lands at `person` (`watcher_policies.json:215-217`).

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## The way of one request

L = `agents/watcher_loop.py`, A = `agents/watcher_trigger_approval.py`, R = `scripts/practice/run_practice_loop.py`, C = `agents/retrain_check.py`, D = `agents/watcher_dispatch.py`, T = `chapter_13_triggers.py`. C, D and T are not changed by the join.

0. **Before the first draw,** at `watcher` only: `prepare_retrains` (R:176) puts the first model where item 26 looks for the live one (R:161) and names what every retrain would miss.
1. **Chapter 13 grades and asks.** It is called with `--no-llm` and `audit_only` (L:1138-1151) and writes a record, not a request (T:689-714). `decide()` still gives `[6]` (L:1265-1289).
2. **Hand-over.** Just before the cycle's own Step 6, in practice only (L:2051-2052), `_watcher_retrain` (L:2121) fixes the machines to this one (L:2136).
3. **One bound request per cycle.** `_retrain_request` (L:2158) checks that Chapter 13's record is unchanged, binds the grade (`grade_reference`, A:92) and writes into the approver's own folder with the word `loop_trigger` (`write_bound`, A:351).
4. **WATCHER's approver,** the one call the daemon also uses (D:920, A:1114): what a kill cut is finished first (A:1123-1124); who may ask (A:691, `loop_trigger` at A:707-710); cap, repeat and pause (A:760-772); start (A:884).
5. **Item 26** (D:512, C:519): the live model votes (C:573-579), one training in a clone (C:586), the new model votes (C:597), the verdict (C:625-630), going live (C:651), one Step 6 without a seal (C:681; its parameters, D:475).
6. **The loop takes the live model over.** `_adopt_live_model` (L:2181) copies the files that went live into the cycle's folder, checks each sum, starts Chapter 13's pause (L:2200) and writes the checkpoint.
7. **The seal.** The parameters come from the checkpoint read again (L:2156); Step 6 seals (L:2063-2086); the readback compares the seal with the checkpoint (L:2403-2413). Any refusal or error leaves the old checkpoint, and the reason goes into `retrain.json` (L:2148-2155).

**What it is not.** There is no second approver, queue, training or switch. The request folder, decisions, pause, cap and recovery are item 25's; the comparison is item 26's. New are one word (`loop_trigger`), one test of the place (`is_practice_workspace`, L:396) and `--seal-k` in the practice runner, for pools of several sizes.

## What was tried, and what not

**Only stand-ins ran for Steps 3, 5 and 6.** The runner, the loop, Chapter 13, WATCHER's `run_step`, the approver and item 26's check were the real programs. The two votes, the maker of the clone, Step 6's own look at the new model and the check before each step were stand-ins too.

| Test in `tests/test_practice_loop_item54.py` | Shows |
|---|---|
| `test_three_retrains_in_the_loop` (`:1627`) | 108 draws; retrains after graded draws 3, 54 and 105; each seal names the model that went live; every step on `localhost` |
| `test_every_answer_once_through_the_loop` (`:1716`) | not comparable, passed, broken, worse, cap reached |
| `test_refused_retrain_goes_on_with_the_old_model` (`:1697`) | a failed check and a failed training |
| `test_kill_in_a_retrain_and_the_same_command` (`:1791`) | five kills; the same command goes on |
| `test_at_person_the_cycle_is_as_before` (`:1861`) | with and without the hand-over: the same files, commands, environments |
| `test_loop_trigger_counts_in_a_practice_workspace_only` (`:1888`) | nine changed markers, places or missing evidence, each refused |
| `test_missing_retrain_input_is_named_before_the_first_draw` (`:1916`) | six missing or unfit inputs |

**Run by s879a on the tree under review** (`c6ed5ce`, item 26, the join; one test process at a time; card hidden; highest memory 597 MiB):

| File | Passed |
|---|---|
| `test_practice_loop_item54.py`, in two parts | 65 |
| `test_b140_loop_staged_name.py` | 35 |
| `test_watcher_trigger_approval.py` | 248 |
| `test_retrain_histories.py`, without its one test of the real vote program | 236 |
| `test_chapter13_storage_errors.py` (item 20 part b's own) | 180 |

That tree had git's index of the base, so git did not list item 26's new files, as in your clone, where they are not committed. From the READY files, on an older base and not run again: `test_watcher_loop_lane_a.py` 30, `test_why_report_flags.py` 32, `test_walk_forward_gate_loop_hook.py` 17. Planted faults, all caught: 7 (l178a) and 5 (l181a).

**Not tried:** a real Step 3, 5 or 6, the real clone maker or vote program through the loop, a card, real draws, a run of 300 draws, a reboot of the machine.

## Files

"Before" is `c6ed5ce` with item 26; the same bytes as on `53f2404`. Item 20 part b changed none of these five.

| File | +/- | Lines before | after | sha256 before | sha256 after |
|---|---|---|---|---|---|
| `agents/watcher_loop.py` | 105/1 | 2623 | 2727 | `a0bbc7762cb80275f3e1a3b2bde718edc1b316eaa66fb805c0a50e3f40c18d3c` | `badd6a332445e14a28f25a1d1d34fe27608149d9ef4b716134a4dee7e9cd2d25` |
| `agents/watcher_trigger_approval.py` | 5/2 | 1173 | 1176 | `d20e4f06b609dd36ca6f3b475fd1fd67ad78c483c1252e8faec185f534dc0935` | `8d2f6a21427df6d2f72c12f1c9c3ba5a259bd9317bd5643093165226fb770d40` |
| `scripts/practice/run_practice_loop.py` | 66/3 | 673 | 736 | `bccc9a8b77884db0581f48dcb4a45540871bf1941922e71d8ff35488cb25bfcf` | `2db5860b8fa2dbc0154d76c143e71238e5428cd533a21b5a00dd4a43088e1360` |
| `tests/test_b140_loop_staged_name.py` | 5/1 | 919 | 923 | `a4ca331e51f1df7f43e64b8330dd369a49354118a8a3064c6f565786b0e4f740` | `c9fbfca4f781a3598f453c5a68a59ef38371a0109901e51b84576f9e8a69c3d3` |
| `tests/test_practice_loop_item54.py` | 565/3 | 1399 | 1961 | `bb0a7d4953e4680b84713583fe30562878e1e89c14ce3b8bdda582f2b20327f7` | `0e78c436c0699b5fee0a5be759af33ec8cc4669b25781677739641779a81e2fa` |

The three programs that item 20 part b changed. The join changes none of them; item 26 changes T. On `c6ed5ce` they have the bytes of `53f2404`.

| File | Lines | sha256 on `7e81968` | sha256 on `53f2404` |
|---|---|---|---|
| `chapter_13_triggers.py` | 1238, 1334 | `9a71fd5481d448b298bbe4974b1666a47aa799f5b6d227380ab6b02622205bbf` | `09f96c687e695fb5afe44ca121c6c5bfd2049b0c5aeb9a4e412a53b8072e9625` |
| the same with item 26 | 1246, 1342 | `4f6e0e85010d59ccee5c12bd14e861ada8cba93138ddf41db12b70ac756f8cbe` | `7d3b0ce12c02827606806821f05561bf5703890ae4dd04872563a4e8635a0cf5` |
| `chapter_13_orchestrator.py` | 1606, 1698 | `b1f81dff35d012c876a794f21c087714bab6ebc73eeea2f6f1d91d7acb17dae0` | `5bd12b7b5f3bd54f9f1addbb8dc34c7de9bb7456dce9e864ca3d918c5ed432aa` |
| `chapter_13_diagnostics.py` | 1749, 1814 | `6d067a5d92af92f32ded80e77b7ebdc3aa2d2ddd253e03c4cc3d06746876340c` | `eb91952c5a289439ec2aaf94fa55cd79198f563917fa8e87d11a8686653f1214` |

| Record | What | sha256 |
|---|---|---|
| `pkg/package_i26.diff` | item 26, as it lands | `0770926d387c066e746b783b0931e8ff0ba805db274fcfa78de0b350c8339eac` |
| `pkg/package_l181a.diff` | **under review:** the join, whole | `cc3efe9f2c6ef82e0402289f40935cdd2f534dffcb8060b41e26e550a7c94b2d` |
| `pkg/delta_since_l178a.diff` | l181a's part of it | `bcdeae1a42e536f16fea77ca5bd65345507d0f7ed5e72844ec578e9a85223584` |
| `pkg/READY_l181a.md` | | `d4e5f7cdce775c126b197ce7b1c3061a1c56119c1809b8cec2d384b5ca9c02bc` |
| `pkg/READY_l178a.md` | two lines out of date: limits 1, 2 | `7897fff011daf481320bed182bd01549f97e360b32622fb7e5f8cc208f09bbd7` |
| `pkg/READY_l177a.md` | item 26 | `9c9dd191b20306e91f45c5f7cb443edf30681e2b4aa6eef9a646e5776044b56f` |
| `pkg/READY_l186a.md` | item 26, its correction before tonight's | `c98ea819b38741f36a30390c8c5d4436c159f796954db37659151b09d10baba8` |
| `pkg/delta_l186a.diff` | the same, as a diff | `f50f0c819139d6bbd854852ac700f720a322009e6d90b49c900c7a9100f995ea` |
| `pkg/delta_l223a.diff` | item 26, tonight's correction, with its tests | `31f8f529dac11ca40f63896509b5087d5875c952f895b1015ebac313c443587b` |
| `pkg/ROUTE_loop_approver.md` | the route chosen, way (a) | `a14ad600a6a2c0ad6443d0c93de49a4c2921dc5b3b528c5f550ddac715c36760` |
| `pkg/probe_late_switch.py` | the run of limit 1 | `cb555d4d1631645bb6aa511a6f9e9dea63cf20104098da07c948d28cca2b8b4f` |
| `pkg/probe_live_folder.py` | the live folder at that moment | `66ebc607e6c5d250008236939b9d7283491989b3cc568f8281b1d68ae8f19baa` |
| `pkg/probe_late_switch.out` | what both printed on `7e81968`; the same answers on `53f2404` | `18f7f2c11161bda88ade2af19efb8892d6f5b6fd175c25001b043df3f2361452` |
| `att/ATTACK_l182a.md` | the attack on item 26 | `e3809dfcd0fccd1a783c1022ab433cd6139898b85edb42a46860b0d4db1f78d1` |

## Stated limits

They stand and are not asked again, except where a question names one. The rest is in the READY files, "Limits".

1. **The switch must be set before the first draw.** `READY_l178a.md` says that a later switch only gets every retrain refused. That is not so, and l186a's correction does not change it. The first model is installed only while no phase file stands (R:692-693); at `person` before the first draw nothing is written (R:182-183). So at a later switch the live folder holds neither a record nor a model file, not even the folder is there, and item 26 rightly takes that for "no live model" (C:397-407). By run (`probe_late_switch.out`): the switch was set after the first seal, and the first retrain went live on the floor of 75 alone, "no live model to compare with", and sealed. The model that had sealed until then stands in the loop's checkpoint, where item 26 does not look; it was never compared. In a second run a model file without its record was put into the live folder: refused, nothing trained, the old model sealed.
2. **The first model's command needs `--binding-run-id`.** The command in `READY_l178a.md`, point 2, leaves it out. The model then has no `step5_identity`, and the run now stops before the first draw and names it.
3. A kill between the approver's "intent" and "started" lines: later retrains wait for a person; the seals go on. By reading.
4. A training that outlives a killed loop may hold the card until it ends. An extra Step 6 that outlives it holds the next start.
5. A retrain refused before any child starts begins no pause: Chapter 13 asks, and WATCHER tells, at each graded draw. After a refused training, each request during the pause is a refused decision with its own log line. By reading.
6. A failure in Step 3 alone does not count towards the cap.
7. Practice trusts every local account that can write its folders (B234).
8. The health check of Chapter 14 does not run on this way; its report files are kept.

## Earlier answers on this subject

| Review | Answer | This package |
|---|---|---|
| your `X-M1-ITEM21_R1` Q2 | no path from the audit record to an actionable request | the loop now makes that path itself, in practice only (Q2, Q7) |
| Gemini `X-M1-ITEM25_R1`, `X-M1-ITEM25B_R2`, in your place | R1: no objection; 25B R2: objections called THEORETICAL while the switch is at `person` | this package is what sets it to `watcher`, in practice; item 26 took up the rest (`READY_l177a.md`, point 7) |
| Gemini `X-M1-ITEM54_R2`, finding 4 | the checkpoint names files that a later Step 3 removes | on this way the loop seals from its own copy (Q4) |

## Questions

Frame (`CLAUDE.md`, top): what would give a wrong seal, a wrong live model or stop the learning, not every thinkable failure. Each can be answered by lines or by a made-up run. Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. At `person`, is the loop byte for byte what it was?** Places: the call (L:2051-2052), which reads the policy and the decision and returns nothing (L:2129-2132); the approver is still called when its folder exists, to finish what was begun; `--seal-k` left out (R:366, R:397, R:551); `prepare_retrains` returns before it writes (R:181-183). Known difference: the set-up now always keeps `step5_record.json`, and Step 3's binding if there is one, in the **private** folder (R:245-248). The test at `:1861` compares the learner's folder only, on the new program with and without the hand-over; the comparison with the old program was l178a's, before l181a's part.

**Q2. Can a workspace on real draws be taken for a practice one?** `loop_trigger` counts only when `is_practice_workspace` says yes (A:707-710, L:396-404): mode `replay`, the practice schema, and the pointer of both workspace and evidence under `data/practice/<stream>`. It looks at the marker and the paths, not at the draws. The marker is written by the practice set-up alone (R:272), which refuses any calendar that is not synthetic (R:139-143), although its generator knows a `daily3_file` source (`scripts/practice/practice_streams.py:184`). Is there another way to such a marker, or to such a request, short of writing it by hand?

**Q3. After a refused, failed or cut-off retrain, does the same cycle seal with the model that was live, and once?** Places: the catch of every error and the new freeze (L:2148-2151), the parameters read again (L:2156), item 26's extra Step 6, which gets no ledger (D:475, C:681), a stop during the training (L:2056, C:641-644), and the restart (L:1643-1647).

**Q4. Is the model that went live the one the loop seals from, also after a kill between the two?** Places: the journal is matched by the live record's sum (L:2184-2190); four files copied and compared (L:2192-2199); pause first, checkpoint second (L:2200-2202); the readback (L:2403-2413). What if the live folder changes between the match and the copy, or item 26 leaves going live unfinished (C:213-233)?

**Q5. Do the pause and the cap count each request once, also after a restart?** Places: one request per cycle (L:2161-2163); the pause is written before the first child starts (A:940-943, A:770-772); the charge is kept by cycle (A:631-640) on three ways: at the end (A:1010-1011), after a kill (A:674-675) and after a finished going live (C:295-300); Chapter 13's own pause may be written twice for one retrain (L:2200). New on this base: Chapter 13 reads its cooldown file again in each cycle, before it grades (`chapter_13_orchestrator.py:488-490`, T:287) and once more before it saves its count (T:1048), and the join writes that same file, whole and in one step (L:2200, L:2642-2650), only after this cycle's Chapter 13 process has ended (L:1944) and before the next one starts, so by lines the next one finds the new time and the count 0. By lines, "three" means three charged retrains since the last hit (A:637-640, A:760), not three in the whole run.

**Q6. Is the stop before the first draw an existing check made early, or a new gate?** The owner allows no new gate without his word (`CLAUDE.md`, "Necessity before development"). `prepare_retrains` (R:187-209) calls item 26's own functions, at `watcher` only; without it the run would go on for hours with every retrain refused. By reading it is stricter in one case: a first model that has seen a few of the last 300 draws is refused for good (C:429), while item 26 alone would accept it once that many draws had been played. l181a names the smaller form: ask for the recipe alone. And the reverse, limit 1: with the switch set after the first draw, the model that seals is replaced without a comparison, also on item 26 as it lands. The owner's sentence is "If comparison cannot be completed reliably, retain the incumbent." Should `run` refuse such a switch, or install the model of the checkpoint then, or is the written instruction enough?

**Q7. Does the amendment stand where the old rule would be read?** It stands in the file's head (L:15-18), under the old rule (L:11-14), in `decide()` (L:1267-1269) and at the approver's test (A:707). It does not stand in Chapter 13: each record still says "nothing acts on it (owner Q12, 2026-11-30)" and `record_only: true` (T:700-702), also when WATCHER then acts on it. Is that misleading enough to change in this package?

## Not asked

Item 26 itself, the approver's older rules, real draws, items 16 and 27, the landing proof, and hit rate. Not binding; the owner decides.
