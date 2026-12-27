# X-ALIGN-PLACE R1: Alpha review request. CODE review before landing: a survivor keeps its place on the draws, in practice only (correction 2)

## Prior record

**Searches run** (the lead, 2026-12-26, main `72128a7`): `grep -rlE -- "<term>" S | sort -u`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/DAILY3_CONSUMER_CONTRACT_v1.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`. Counts are files.

| Term | Files | Read for this request |
|---|---|---|
| `sequence_alignment` | 0 | |
| `[Cc]orrection 2` | 3 | `TODO_CONSOLIDATED.md` (rows B235, B240), your messages, the request of correction 1 |
| `train_history_len` | 15 | `DAILY3_CONSUMER_CONTRACT_v1.md:180-190`; the others by name only |
| `THIS IS THE LAW` | 1 | the same |
| `last hit` | 2 | by name only |
| `X-ALIGN` | 5 | your review of correction 1 |
| `B240` | 2 | the row |

| Item | Label |
|---|---|
| The fault: behind its search window a survivor is laid on the draws by counting from the first row, not from where the sieve found it | ALREADY RECORDED (rows B203, B235; documents set 4). NEW: its correction for practice |
| `docs/DAILY3_CONSUMER_CONTRACT_v1.md:185`, "offset = train_history_len", "THIS IS THE LAW" | **CHANGED ONLY in a practice that is set up with the new setting. For everything else it stands, unchanged** |
| Step 3 writes a failed target as 0.0 when the setting is off | ALREADY RECORDED (row B240, since 12-07). A separate correction, not built, not in this package |
| Your texts of 2026-12-26, 3:18, 3:50, 5:01, 5:24, 5:28, 8:18, 8:51, 9:06, 9:28 PM, and of 2026-12-27, 7:28 AM | the orders for this package; numbers in `CHAT_BETA_MESSAGES_20261224.md` and behind it |

**Not searched:** the owner's ruling files under `logs/`, git history, the hosts, the private repository.

## Request

- **Review class: BEFORE COMMIT.**
- **Base commit:** `72128a7d7302fee50e40621003cbb8838ba2b8e4`.
- **Under review:** `pkg/package_correction2.diff`, sum `a4d71c29ef952df1f3fb942c7ae84c06fbace2f29223a9a849d541542ca139b8`, with `pkg/console_limitation.diff`, `bc16d58fb3e6` (the console page's sentence). **535 program lines in 19 files, 541 with the console patch's 6 Python lines; the console page's few JavaScript lines are not counted; the owner's limit is 541.**
- **New since the evidence that you reviewed on 2026-12-27** (frozen sum `5b25971d9c4d`, tree `7bd8f6f5025e`): `pkg/delta_from_frozen.diff` alone, sum `5d7cadfaadf0`. The part of it for the six test files lies apart, `pkg/six_tests.diff`, sum `e63b88c706e4`.
- `rec/LINES.md` says for each step from the first estimate of 89 (260, 388, 521, 515, 529, 535) who asked for it and what would be lost without it. You wrote that the growth concerns you: please say which line you would take out.
- **Review clone:** `/mnt/scratch/beta_copies/align-place-r1-20261226` on VM101, made with `git clone --shared`; records in it: `docs/drafts/align_place_beta_r1_20261226/`. HEAD is the base, no remote, the package applied and not committed.
- **Boundary:** write nothing but your review file. Run things in a temporary directory, on made-up data only. No training, no pipeline step, no card, no real dataset, pointer, draw or ledger file.

## What it does

One setting, `practice.sequence_alignment`, in the marker of a synthetic practice workspace. Off is the default; for real draws it cannot be turned on.

With it, inside the search window a survivor's outputs lie where the sieve's kernel laid them. Behind the window the survivor goes on from its last hit: draw h of the session took output p, so draw i gets output p + (i - h) x (gap + 1). The gap is the skip that the sieve found; where the skip varies, the most frequent gap among its hits, on a tie the latest. **Whether the draws follow that rule is a hypothesis. This package does not judge it and measures no hit rate.** It makes training, prediction, evaluation, attribution and retraining all use the same place.

From Step 3 on each survivor row carries its place. Step 3's inputs and target, Step 6's votes, the seal's gaps, the check of a retrain against the live model, the harness and the attribution read it from there. `rec/PATH_TABLE.md` holds each road with the test that covers it, or the words "read only".

## What the last delta changes (your text of 2026-12-27, 7:28 AM)

- **Finding B, the target.** In one place of `full_scoring_worker.py`, only for rows that carry a place: before the formula, each of the eight parts that it reads must be there and be a finite number. If not, Step 3 stops with the part's name and the number of target draws, and writes no file. A measured 0.0 passes. The formula (`holdout_quality.py`), the scorer, Step 5 and every run without the setting are unchanged. The program holds no number 50: the scorer's own rule decides.
- **The six test files** get a legitimate made-up scored file: three rows as Step 3 writes them without the setting, made by one new helper, `tests/scored_rows_stub.py`. One import and one call in four files; the other two use those. No assertion and no production line is changed for them.
- **The package's own made-up data** now has at least 50 target draws. New tests: 49 target draws refused, 50 accepted; each of the eight parts missing, NaN, infinite, true or a text is refused, a measured 0.0 is kept; the eight names are the ones that the formula really asks for; without the setting 10 target draws give the same file as the base; a retrain whose clone gets too few target draws trains nothing and the live model stays.
- One of the new tests reads the base's worker with `git show 72128a7:`. It needs a tree with that commit: the review clone has it, the early copy without git does not.
- **Read by somebody who wrote none of it (s920a):** it compared every assertion of the nine test files by syntax tree (none gone, weakened or made conditional), found no road from a missing or non-finite part to a target, and caught 6 of 6 planted faults, two of its own. **BREAK 1, closed:** it read the bytes of 7:58 AM, in which a new test reused the name `FAULTS` of an older test in the same file, so eight older planted-fault cases were red. The builder had renamed it at three places before he ended (`TARGET_FAULTS`); the lead and the advisor had both read the delta and not seen it. Nothing else differs between those bytes and the sum above. Its GAPs and NITs are limits 13 to 15.

## The faults that were found on the way, and by whom

| | Fault | Found by | Closed |
|---|---|---|---|
| BREAK 1 | An empty or damaged place was counted the old way without a word | attack s910a | round one, s912a |
| BREAK 2 | Placed rows were taken in a folder without the setting without a word | attack s910a | round one |
| BREAK 3 | The attribution refused the changed miss report by its fixed sum: no attribution in any practice cycle | SER8's proof; missed by builder, attack and lead | round one |
| BREAK 4 | Round one refused every real retrain, because the live folder has no marker | the advisor, by reading; missed by builder and lead | round two, s915a |
| Lost marker | An aligned practice without its marker, worked on by hand, was counted the old way without a word (seven ways, rows without a place) | read s916a | round three, s917a |
| Target | One of its eight parts counted 0.0 below 50 target draws, without a word | you, finding B; missed by builders, readers and lead | last delta, s919a |
| Tests | Four planted faults that no test noticed; two test files that ran only from the full path; LL-8's own rule broken by a new test file; two names missing in a list of test files | s916a; SER8's proof | round three |

Read and attacked by people who wrote none of it: s910a, s913a, s916a, s918a; the last delta by s920a. Each round's report lies in `rec/`.

## Real draws are unchanged

The final package against the base alone, made-up draws, processor only, all outputs kept (`rec/KINDS_LAST.md`, 2026-12-27, 8:59 to 9:01 AM). The run on the frozen package gave the same, name by name (`rec/KINDS_FINAL.md`, with the causes of the 48):

| Kind of folder | Files | Different |
|---|---|---|
| no marker; its retrain clone; an ordinary practice; its clone; a real workspace; its clone | 74 each | 0 each |
| a damaged marker, three kinds | 74 each | 48 each: Steps 3, 5 and 6 refuse, the rest is missing behind them. You asked for this refusal |
| an aligned practice without its marker | exits read | the base goes on; Steps 3, 5 and 6 of the package refuse and write nothing |

"0 different" leaves out clock, speed, memory and random ids; the masked fields are listed.

## Limits, stated

1. **A folder in which nothing names the rule any more cannot be recognized:** no marker, no model's record, no source, no telling name. A first training by hand in an aligned practice that lost its marker before any model was there is such a case: its rows without a place are counted the old way. Rows that carry a place are refused there.
2. **A damaged marker now stops a real workspace too,** in Steps 3, 5 and 6; the loop's own reader refuses it as before. You asked for that at 5:24 PM. No program writes such a marker. **The voting program and the attribution ask for the marker only when the rows carry NO place** (`utils/sequence_alignment.py:214`). With whole places and a model record that names the rule they vote by those places, whatever the marker says.
   - **Corrected 2026-12-26, after your finding A.** The early copy of this request said here: "in Steps 3, 5 and 6, the harness and the attribution". That was wrong. The log that the lead had named for it (s915a, `damaged_marker.log`) tries the job maker, Step 5 and the loop's reader only. For the voting program the refusal is shown for rows without a place (`_four_programs`, seven lost markers); for the attribution nothing was tried.
   - In a practice run this can be met when the marker is damaged in between: after Step 6 of the same cycle has read it (attribution), or during the fit (the new model's vote; Step 5 asks at its start). The places are then still the rows' own, checked whole against split, session and rule; the attribution's votes must also equal every sealed pool. The next Step 6 stops. By reading, lines in `rec/FINDINGS_A_B.md`.
   - The console's reading of old runs needs this way: it calls the voting program from main's folder, which has no marker.
3. **After the landing the first retrain check against a model made BEFORE it says "the recipe has changed" and trains nothing; the live model stays.** Four program files of Steps 3 and 5 are other files. That holds for real runs too, until a model is made with the new programs.
4. What an edited file can still pass: numbers in a place that were changed so that they fit each other. Only a hand call with `--record-training-input off` lets such a file through; everywhere else the file's sum is compared.
5. In the loop test the fit is a stand-in. The one real fit ran apart: on SER8, processor only, 11:33 PM: with places a CatBoost model is made and its record names the rule and "hypothesis"; without places Step 5 refuses and leaves no model. It needed a second start: the script's made-up places were older than the first fix round and had no `seed`, so Step 5 refused them, rightly, before any fit, and the script ended with 0 all the same. One line in the script, none in the package. Both logs: `logs/fit/`. **What it is, in your words of 2026-12-27: evidence of actual model fitting and of the rule in the model's record, on artificially generated features and targets; the full retraining recipe was not recorded, because the Step 2 pin was missing. It is NOT a complete end-to-end training verification.**
6. Not run: the shell scripts of Step 3 on the hosts, the rigs, a card, a real search. The later search inside a practice and the walk-forward gate's own copy of Step 3 do not know the setting (rows 26 to 28 of the table).
7. Row B240, Step 3's false zero with the setting off, is not part of this.
8. **Marker lost AND the model's record damaged,** with no source or name that tells: rows without a place are counted the old way, and Step 5 writes a new record over the damaged one. The same holds for a record that is there and cannot be read (cut off, no permission): Step 3 and Step 5 go on, as with no record. It cannot be refused without refusing a live folder whose record is damaged.
9. Only the record in `models/reinforcement/` is asked. A model that was written to another folder does not tell.
10. Three stops that a person can meet by hand without having set anything: a leftover clone of a retrain whose source folder is gone (this one holds for every folder with `_retrain_` in its own name and no source beside it, also one that never had the setting; the reader proposes one line that asks it only where a marker is; not built); a workspace made from an aligned practice; a workspace made from a folder with a damaged marker. No run of the loop or of a retrain on real draws meets one of them, by the list of `rec/STOPS.md`.
11. **A slip of the third round's builder:** a script of his called LL-8's test with a wrong name, and it trained its small models on made-up rows for 17 seconds, which his order forbade. No real file was read, the result is not used.
12. **Older than this round:** the voting program, called by hand in a folder without the setting and without a model record, on rows that carry a place, votes them by the rule and says nothing. It is not the old counting, but the folder was not set up for it. The third read found it; not changed.
13. **The training target needs at least 50 target draws in an aligned practice (your finding B, closed in the last delta).** On the frozen package one of the eight parts, the temporal one with 20 percent, was missing below 50 target draws (`survivor_scorer.py:491-496`) and counted 0.0 for all survivors alike, without a word. Now Step 3 refuses it. **The effect:** a practice run holds back its last 300 draws at the first model and at every retrain, so its file needs at least 1,746 draws (1,751 with two sessions a day, where the cut needs one row more; 246 when nothing is held back). From 1,501 to 1,745 draws Step 3 now stops and nothing is trained; before, the model was trained with that part at 0.0; at 1,500 and below it was refused before too. The next aligned practice run must be long enough for that. **No line of the program and no message states the least length;** the refusal names the part and the number of target draws. What stays: without the setting a missing part counts 0.0 as on the base, and a wrong but finite number out of a graphics card is not excluded by any of this. The practice runs had 158 to 208 target draws; on their 22 saved survivor files no part is missing and none is not finite (`rec/target_parts/`).
14. **After such a refusal in a retrain the owner's notice can say only "a training in the clone failed (Step 3: Traceback ...); the live model stays".** The plain reason stands in WATCHER's log. Seen with a stand-in for Step 3's shell step; what a real step's notice says is not shown. Not changed.
15. Small things from the last read, not changed: a part of the types float32 or int64 would be refused although it is a number, and the message would not show why (the scorer gives plain floats for all eight today); the test that compares with the base's worker is red without a word of explanation in a tree without git.

## An incident, not evidence

At 7:59 PM the lead started a comparison that a safety check had refused, before the owner had decided. It was stopped at 8:00:47 PM. Nothing of that run is used here. `rec/INCIDENT_20261226_0759PM.md`.

## Tests

**The frozen package had one red of its own; the last delta closes it.** Six test files that are green on the base were red with it, 51 cases, one cause: `test_s477a_b119_attack` (15), `test_s468a_b119_attack` (10), `test_s463a_b119_attack` (8), `test_b119_compare_k_folds` (6), `test_s453a_b119_attack` (6), `test_s484a_b119_attack` (6). Step 5 opens the file of scored survivors itself on every run without the setting, to see whether its rows carry a place (`meta_prediction_optimizer_anti_overfit.py:5164-5165`); these tests named a file, `stub.json`, that never existed. Builder, reader and lead had seen the new line and none looked for tests with a stand-in name. By your text and the owner's yes, Step 5 stays as it is and the tests get a real made-up file. All six are green, with the same number of cases as on the base: `test_b119_compare_k_folds` 7, `test_s453a` 10, `test_s463a` 9, `test_s468a` 17 and 1 expected failure, `test_s477a` 25 and 3, `test_s484a` 17.

**What was run again, and what was not.** Again: every test that names or starts `full_scoring_worker.py` or one of the changed test helpers, and the comparison with the base above. Logs: `logs/last/`, `logs/kindsG/`.

| Where | Files | Result |
|---|---|---|
| SER8 | 14 | 11 green, the six among them, and `test_b119_attack_s548a`. 3 red with the base's own failing lines: `test_item4c_history_binding` (66 of 68: G0, G2), `test_hash_policy_b1_b6` (ENC), `test_retrain_swap` (the case that wants a card) |
| Kamrui | 27 | 21 green, among them `test_practice_loop_aligned_s911a` 15, `test_practice_loop_item54`, `test_step3_history_guard` and the dead-rig family. 5 red on the base too with the same text, run beside it: `test_s293a_attacks`, `test_s299a_attacks`, `test_registry_ll_register`, `test_step2_recheck_inputs_s109f`, `test_s57f_step23_fixup` (it wants VM101's name; green there). 1 red of the package's own, `test_sequence_alignment_s909a`, 8 cases: BREAK 1 above |
| SER8, again | 3 | the three files that load the renamed one, all green: `test_sequence_alignment_s909a` 124, `test_sequence_alignment_lines_s913a` 18, `test_ll8_attribution_cycle` 34 of 34 gates and 27 of 27 planted faults |
| VM101 | 7 | 4 green: `test_ll6_inference_bundle` (16 of 16, 17 of 17 planted faults), `test_step23_auto_proof` 21, `test_step23_runtree_endpoints_proof` 19, `test_s57f_step23_fixup` 25. 3 red with the same failing lines as on 2026-12-26: `test_item4_step2_reach` (79 of 80, the base's own); `test_ll_feature_settings` (50 of 51) and part W of `e2e_walk_forward_selftest` (102 of 103), both only because no real draws are given to tests |

**On which bytes:** the 41 files and VM101's seven ran on tree `4e1e1c4a079d`, the bytes of 7:58 AM; the three repeats and the comparison on the final tree `6ff5918108a9`. The two trees differ in `tests/test_sequence_alignment_s909a.py` alone, at three places, one name.

Not run again: what does not load a changed file. The last delta changes one program, one new test helper and six test files; Steps 4, 5 and 6, the vote harness, the attribution, the retrain check, the console and the one real fit are byte for byte those of the frozen package, so their results of 2026-12-26 stay in force under the frozen sum. They are the table below.

| Where | Files | Result on the frozen package `5b25971d9c4d` |
|---|---|---|
| Kamrui | 52 | 47 green; 5 red, all five red on the base for the same cause (names in `logs/kamrui/REDS.txt`) |
| SER8 | 53, and `test_b119_attack_s548a` behind them, green | 41 green. 12 red at first: the six above, each green on the base; `test_hash_policy_b1_b6`, `ch14_wave1_mutants` (21 of 25), `ch14_wave2_mutants` (34 of 36) and `test_retrain_swap` (one case wants a card), red on the base with the same text; `test_item4c_history_binding`, red on the base in the same gates; `test_item4b_input_binding`, green in a clean copy, see below. `logs/ser8/REDS.txt` |
| VM101 | 16 | 10 green. 4 red with the base's own failing lines: `test_item4_step2_reach` (79 of 80), `test_grading_link`, `test_loop_entry_replay` (one case each), `mutate_e2e_grader`. 2 red only because no real draws are given to tests, the same line without the package: `test_ll_feature_settings` (50 of 51), `e2e_walk_forward_selftest` (86 of 86; 102 of 103). `logs/vm101/`; three of the five base logs there are of earlier heads |
| Earlier results that stay valid | 46 | green on an earlier sum; by a trace of every opened file they never open one of the four programs that the third round changed. For the last delta see the line below |

**Is a test missing among the repeats?** Searched in the text of all 151 test files that ran on SER8 and the Kamrui: none that was not run again names `full_scoring_worker.py` or the new helper. Three name Step 3's shell script and do not start it: `test_item41_watcher_step2_argv`, `test_proof_select`, `test_walk_forward_gate_apply`. This is a search in texts, not a trace.

The tests of the package itself on the frozen sum, all green: `test_sequence_alignment_s909a` 114, `test_sequence_alignment_lines_s913a` 18, `test_practice_loop_aligned_s911a` 14, run by the builder, the third reader and in the final run.

**A file of ours spoiled one gate in two tests:** the script of the one real fit lay under `data/` in the test copies, and `test_item4b_input_binding` and `test_item4c_history_binding` count the `.py` files there. `test_item4b` ran again in a clean copy and is green; that result counts, the first one is kept. `test_item4c` ran again alone: this gate is green there, and the two gates that stay red (G0, G2) are red on the base too (`logs/ser8/logs_AGAIN/job-0001.log`, `logs_BASE2/job-0011.log`).

## Questions

Allowed answers: `NO OBJECTION`, `OBJECTION` (LIVE or THEORETICAL), `SUGGESTION`, `NEEDS EVIDENCE`.

- **Q1. One place everywhere.** Is there a road from the search to the grade, the retrain check or the attribution on which a survivor of an aligned practice is laid on the draws in another way than its place says? (`rec/PATH_TABLE.md`)
- **Q2. Never silently.** Is there a missing, damaged or foreign place, or a lost marker that something still names, that leads to the old counting without a word? (`utils/sequence_alignment.py`: `_fault`, `records_of`, `setting_of`, `places_for`)
- **Q3. Unseen draws.** Can a place, an input, a target or a vote be made with a draw that was not revealed at that moment, or is a revealed draw kept out for good?
- **Q4. Real draws.** Does anything change for a folder that never had the setting, but for limits 2, 3 and 10?
- **Q5. The lines.** Is there program code here that the correction does not need?

## Files and records

All records with their sums: `SHA256SUMS` in `docs/drafts/align_place_beta_r1_20261226/`, 3214 files.

| File | +/- | Lines after | sha256 before, first 12 | sha256 after |
|---|---|---|---|---|
| `agents/retrain_check.py` | 7/0 | 760 | `e7f33d8ed2f7` | `b78ee5505f2c324ac9dad06b991eaea46c0c1dbd8fa61de835754fd453cac22a` |
| `agents/retrain_swap.py` | 7/1 | 418 | `30c63ee74643` | `8a1b791ae9771c5d1467f145b34a6d5a3cb6f34fa572bbfa9e25d6bad7539fb9` |
| `agents/watcher_loop.py` | 38/2 | 4327 | `c7e95d686a3d` | `b357c3e242368400ad989ad98333b49049e9c9353938cf313eb99ddd8658e540` |
| `full_scoring_worker.py` | 59/15 | 971 | `41e6a43d3007` | `d505cbf7dc1ac9ad3172ef744779d35bd8caed958886396b9dc52601e2c42f9b` |
| `generate_step3_scoring_jobs.py` | 25/0 | 510 | `8d7e29f7292d` | `b768ac25db70152aaeedf6c45f88b28113f1e534afaa4c6383fbebd64178c141` |
| `meta_prediction_optimizer_anti_overfit.py` | 23/0 | 5322 | `d07714ace1c0` | `a2fae735312763e5869d1f3f9d8296b8f141d426672eb5579be1fcf3b31e894f` |
| `pool_contract.py` | 6/5 | 3106 | `4555200d4053` | `de23b81ad7f6f8c6521a77e22522a133c16ed690d20b4613328ae46ae60492c7` |
| `prediction_generator.py` | 49/4 | 2369 | `2d22cd349f1a` | `f074ca58d211141321c6c991400f52f75e4aead671184066b7cafb995d94d305` |
| `scripts/diagnostics/attribution_cycle.py` | 3/1 | 769 | `bc68c86b4cf1` | `778a8487b12f3ce4e9ffe793a986b2b08c8e747463c4a22c231f51d29ac70c75` |
| `scripts/diagnostics/e2e_miss_report.py` | 3/0 | 738 | `ec7c7ad16b25` | `d53a4ccb3c24ca98b2534f64fb4d9f447c15c31d0dc12077f3d9fe27951695e2` |
| `scripts/diagnostics/e2e_step5_ranker.py` | 3/0 | 314 | `57e5a3eae364` | `b3ee6cd6ab5abdce8d25edd54f389d124ee5024ec257641ab80c8c0a948155d2` |
| `scripts/diagnostics/e2e_vote_harness.py` | 14/0 | 1483 | `654284c60101` | `624089e13e9837039da224a6abd7746c70461e7f8877197ea7a5630c0d4c2596` |
| `scripts/diagnostics/loop_attribution.py` | 10/2 | 140 | `8492dbb84e42` | `5cb60ad962fdda7745c523d3e71d44994566340a5bb68acde6c631975d63e02b` |
| `scripts/practice/play_once.py` | 15/1 | 434 | `cd1864a8e9c2` | `b7ee59a02ffee02eaa0968d30692b0d3b4717d1050173c8319377eb39d1fb211` |
| `scripts/practice/random_control.py` | 1/1 | 144 | `8b7f900c474f` | `1731109843f1a44f51fd6ee49cb571f5a0a9a12dfd771d27549d7d6b79c20d8e` |
| `scripts/practice/run_practice_loop.py` | 20/6 | 778 | `f154e0ad6381` | `03fdab2ed622febb34c9651bb320cd8d8b85fc44f51dfc9f1e10e803683cfd2e` |
| `survivor_scorer.py` | 16/4 | 906 | `efc08ae3fd6d` | `e16158c286b460d0a71364b7df79e64dbfc2e3a54097cbd3e4e2b41a3018bf75` |
| `tests/scored_rows_stub.py` | 22/0 | 22 | `new` | `3f6b301a80faf7785c08f1532dd85f73128fc60ed9619e5d61884637b230f128` |
| `tests/test_b119_compare_k_folds.py` | 2/0 | 167 | `fba411619437` | `88ffd514ce9037f39cbb5ed4f587899637651aae48b4749a9b4bf1d5166828a3` |
| `tests/test_ll8_attribution_cycle.py` | 108/0 | 1367 | `f80d38f85262` | `7b30f979bf8bff563f9da4d3d2dd0b31da40ee89cb78c7a5d73be75bcb25d6ec` |
| `tests/test_practice_loop_aligned_s911a.py` | 733/0 | 733 | `new` | `b4ba526d5ef9e3e2d9d38174c2c47f50d09a2b48cd4d6d4fed75f65a7ca7331a` |
| `tests/test_practice_random_control.py` | 2/1 | 474 | `b4ab6cc0041a` | `f009af21eb4fa91003b52f5f4141e8926b73f206d883b832f7367efed8763e1d` |
| `tests/test_practice_streams.py` | 1/0 | 1241 | `8757f2756f7b` | `5be5c6715212dce9cc4937f81c62fd9fd1fdd12fce36e9115890e3da02ff27fe` |
| `tests/test_s453a_b119_attack.py` | 2/0 | 212 | `3a26df5ff31d` | `14d9e8c8a97fb189966db5cc6192580b3c6c8e542a5c5cff8d4fc5997ac90876` |
| `tests/test_s463a_b119_attack.py` | 2/0 | 252 | `55aa719eb1c4` | `1ae1b05fb744f026117c44d75c290903a1a488f34402011fbc6ab41c45b7968f` |
| `tests/test_s468a_b119_attack.py` | 2/0 | 319 | `84e6c74c3dd6` | `588ad2923ef141f98dcdb629bbc7fdc7f60edb9f060573b927ca0c14d5442177` |
| `tests/test_sequence_alignment_lines_s913a.py` | 219/0 | 219 | `new` | `cd608c8dca39d541689c39106d92dc53e0d142b8e06df9d0c6de1335e3bded6b` |
| `tests/test_sequence_alignment_s909a.py` | 1541/0 | 1541 | `new` | `c2bbdf6455d53d87b3c08ce2bad11a94f727df0222c6fe25b5b7a2428aaa102a` |
| `utils/sequence_alignment.py` | 393/0 | 393 | `new` | `982e2b8630f47c03ce1f08eee87463d86b513137e6344a329cfa97fe0366e43c` |
| `utils/step1_screen.py` | 3/0 | 571 | `9116a1edf494` | `f3c5ccdbf2908f278000c4ed571e5831eb948d35286379514d99d5fb137fe9d3` |
| `observation_console/ingest/import_practice.py` | 6/0 | 1351 | `4efc6b8de350` | `1fc8ab25ea880f1bfad38234087ddeeb97bd26188a816e1cde68a7e77e0fb9c5` |
| `observation_console/static/app.js` | 8/3 | 4444 | `00b0dac8ae8a` | `6c1e46699e3345a6e8dfe41cbba51079f00fc933eed1a045a186d6ed4656d897` |
| `tests/test_console_o2_practice.py` | 19/0 | 731 | `0c5c06cadd0e` | `7e1abbd2443b43ff56900eba277bb90a14b688c18f2b07988725356d44ff80f6` |

| Page or patch | sha256 |
|---|---|
| `pkg/console_limitation.diff` | `bc16d58fb3e6d2a8c2e6b0f3144a6be3e45fbe6e0d199133a0cce8cefcd5f55e` |
| `pkg/delta_from_frozen.diff` | `5d7cadfaadf0251463d9772d72815708708df9694e1b54c1983b656465171caa` |
| `pkg/package_correction2.diff` | `a4d71c29ef952df1f3fb942c7ae84c06fbace2f29223a9a849d541542ca139b8` |
| `pkg/six_tests.diff` | `e63b88c706e4c12d61cd273154d07fee0edea192779e876ce726995aa5396b8f` |
| `rec/FINDINGS_A_B.md` | `37e03d94a36d0cc182d38ba74064869caed85c94df259105d1670ad19f046d01` |
| `rec/INCIDENT_20261226_0759PM.md` | `25159a2849432a5577444d302d75f26fdadaa09677f6e487a54858e09c9bf5f5` |
| `rec/KINDS_FINAL.md` | `39c2e9780f4723dc53f92703d079e6e6a993d21df78c3a7ba7b60e7f7744120d` |
| `rec/KINDS_LAST.md` | `7c1fd25ecd92036b432624109d2f7dba710943cee86b48a88b11a1abfd0b0920` |
| `rec/LINES.md` | `090512fb3f56e7ac6af3655fed4f06a59bb135f805d6a4fb11e42d763ebd050c` |
| `rec/PATH_TABLE.md` | `6bcc48ec72737505c07f33b9f4d4959625b5fa5d071e51db698a132695e99987` |
| `rec/STOPS.md` | `0b73703aa07c6891017f9afb7f18d95cce27d3b33cd2cba49aacfedf2221593a` |
| `rec/reports/ATTACK_s910a.md` | `a0776b05f33dd6304603a50d4b3ef3026a4c2d764d8f0f03e0f57ae630047463` |
| `rec/reports/ATTACK_s913a.md` | `38be1afe3142b5aa86493fa6c094a61c550c39474a6afff3798fc72366cc945c` |
| `rec/reports/MAP_s898a.md` | `c6c4e41457545ec2e6dda23ee4fcadb607896f857810cad86d13693972dd9a12` |
| `rec/reports/PATH_TABLE_s912a.md` | `0d1ce19e4706008a8b821cc997f530711c5f290a5a2cc7002de1ca8caa6eeff0` |
| `rec/reports/PATH_TABLE_s915a.md` | `c22ac54c9dab7541ea97b64069e9499b9962312c5537042d8892f4ab580e7b22` |
| `rec/reports/PATH_TABLE_s917a.md` | `90bfd0dbfc23d922c3239b01ddb50b811534eda8e7e663a52ba430b6133596af` |
| `rec/reports/READ_s916a.md` | `6ab94c06be291c263d55fa4d6324a5180453cde893e0fc3b49776eebbe66d042` |
| `rec/reports/READ_s918a.md` | `7312b921654c58d32d46c29b4cc194df8d62527e4ff3adc06c4c1e21e752d888` |
| `rec/reports/READ_s920a.md` | `64ce81db84689624704e69fbed143ec70302a0ae9067ccb15bb41bb3d8d655db` |
| `rec/reports/READY_s909a.md` | `d525e87d9337809110a0b39cc82bcdfacca26c01da04b3e353a7d5c0571a58b3` |
| `rec/reports/READY_s911a.md` | `2b1786d5978acabc32a291959406c973ae959d1bb4a44d3aff272d5172901d23` |
| `rec/reports/READY_s912a.md` | `4475383503bbff40a8df8fe8367edefd1d6087b7d24d2f6ee880c47aaadc1778` |
| `rec/reports/READY_s914a.md` | `5ceffe3d607d8081a8d810c09f81a59f8b4ecffdac0fe8dc725f4cec755489ed` |
| `rec/reports/READY_s915a.md` | `f9647f607dca42660fe2b8fa0030af73be98a9ccdfd3dc691db55f0b738f3a2a` |
| `rec/reports/READY_s917a.md` | `21b8acc412401ded834d8155b66bbfe5e748c6025661b339103c316df318d67b` |
| `rec/reports/READY_s919a.md` | `c4b1cb1e80ef65f1e3a125c8028db7177868401c4376e2042930adaf001d1376` |
| `rec/reports/SKIP_PAGE_20261226.md` | `d618275700f733906365c29abbe9b13a5ae8d31c97d9a3af98a9bebcd740372f` |
| `rec/reports/STOPS_s915a.md` | `b6cfd05f75a9586acdef4c2212f13d9c0c83b379948967fe6f06a52d5fb883be` |
| `rec/reports/STOPS_s917a.md` | `0b73703aa07c6891017f9afb7f18d95cce27d3b33cd2cba49aacfedf2221593a` |
