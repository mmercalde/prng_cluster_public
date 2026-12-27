# READY s914a: correction 2, the limited loop test with the real Steps 3 and 6

## Prior record

Searched in `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`:
- `grep -rnE "sequence_alignment|[Cc]orrection 2|s909a|s911a|s914a"`: one hit, `X-ALIGN-WF_R1_ALPHA_REVIEW_REQUEST_walk_forward_vote_own_draw.md:45` ("correction 2, not built").
- `grep -rniE "full.loop|limited loop|stand-?in.{0,40}step 6|real step 6"`: only related text, such as the X-M1-ITEM16 request, line 187 ("The real Step 6 was not run").
- `grep -rnE "vote for one session|one session only|two.session"` and `grep -rnE "MISS_REPORT_SHA256|miss.report.{0,40}(sum|sha256|pin)"` (the second only in the catalog, BACKLOG, TODO, LEADS and exchange): the first hits only the two-session schedule of draws (TODO lines 626 and 997, the X-ITEM6, X-6P2-SCRAPER and X-ITEM7-PLAN reviews), not Step 6 with placed rows; the second hits nothing.

| Item | Label |
|---|---|
| The practice loop with the real Steps 3 and 6 on aligned survivors | NEW |
| Attribution refused because of an old pinned sum | ALREADY RECORDED (your order calls it known); that it also hits practices with the setting off: NEW |
| Step 6 takes a two-session history when no pool is sealed | NEW |
| s911a's owed script lacked the target `holdout_quality` | NEW (corrected here) |

Nothing changes a ruling. Not searched: git history, the hosts, SER8, the private repository, project files outside the repository.

Base: 1354f9e72192b5b10992e9265cf3746c38ed009f
Scratch: `/home/michael/s914a_work` (outside every repository, removed at the end); original logs: `docs/drafts/align_correction2_loop_s914a/logs/`.

## What TFM can now do that it could not do previously

No program changed, so nothing new in operation. What is new is the evidence: a practice of 5 draws with one live retrain, with the real Steps 3 and 6, puts every survivor at the place that a separate plain loop computes. This says nothing about hit rate, and the rule itself stays a hypothesis.

## Trees

- **Package as delivered**: base + `5_package_console_story_land.diff` + `package_s909a.diff` + `console_limitation.diff`.
- **Fixed tree**: the same plus one line, the new sum in `attribution_cycle.py:125`. It stands in for the parallel fix round, whose real package was not here and **was not tested**.

## The list

1. **Loop test: done.** On the fixed tree the whole file gives 14 passed.
   - Sealed numbers: 1600 compared, 0 different; 640 of them are behind the retrain.
   - Inputs and targets of one constant and one variable survivor: 564 compared, 0 different. Votes of the retrain's check: 167,809 compared, 0 different.
   - The next draw is right in the seal, the context, Step 6's command and the control pools. No draw was lost, sealed twice or graded other than once.
   - The clone has the setting; the live model is new and whole. Control pools were sealed and graded for all 5 draws, and attribution written for all 5.
   - On the package as delivered (without the planted faults and the off test): 8 passed, 1 failed. The failure is the known attribution refusal; all numbers are the same.
   - Planted faults, all red: Step 6 counting the old way (320 of 320 numbers differ); split wrong by one draw (18 of 282 differ, all targets); setting lost (the retrain is refused and nothing goes live).
2. **Console: done.** The progress record shows the setting, and all 5 rebuilt rankings begin with their sealed pool.
3. **Step 6's refusal: done.** When sealing, a two-session history with placed rows ends with exit 5, no prediction and no seal. A bare seed among the rows ends with exit 1. Without sealing there is no refusal: fault 2 below.
4. **Setting off, two sessions: done.** Base against fixed tree: 202 data files, 0 different apart from the fields named in `logs/off_compare.txt`. Those are more than ids and times: also folder names, and sums that hold a path. Base against the package as delivered: 152 common files, 0 different, but its 50 attribution files are missing (fault 1).
5. **Owed Step 5 script: done, up to the fit.** With places it reaches the fit with 120 rows and 89 inputs; without places Step 5 refuses (exit 2). The fit itself was not run. On SER8: `python3 owed_step5_s911a.py TREE WORK` (WORK must not exist yet).
6. **Item 54's file: done**, on the package as delivered, in three parts (46 + 1 + 27): 74 of 74, about 16.5 minutes.

The loop test takes 6:22 and 1.19 GB at its peak.

## Faults in programs (`proposal_s914a.diff`, not applied)

1. **`scripts/diagnostics/attribution_cycle.py:125`** still pins the old sum of `e2e_miss_report.py`, which the package changes. Attribution is therefore refused in every practice, also with the setting off. Proposal: the new sum, one line. The fixed tree ran with it.
2. **`prediction_generator.py:2201-2206`** checks for one session only inside `if args.seal_pool_ledger is not None`. The same call without sealing took a two-session history (1511 midday, 1 evening), ended with exit 0 and wrote a prediction. Survivors' places count one session's draws, so that prediction stands on a wrong count. The loop always seals, so the loop is not hit. Proposal: the same check before that block, four lines. I tried it on these two calls only: two sessions are refused (exit 5), one session passes (`logs/step6_two_sessions_no_seal.txt`). No test file ran with it.

## What the test does not show

- **The fit is a stand-in**: a small hand-written LightGBM model, not trained. A neural net cannot be loaded by Step 6 without an NVIDIA card.
- The shell script `run_step3_full_scoring.sh` did not run, nor its distribution over hosts and its merge. Its job maker and worker did. `git clone` is a stand-in too.
- Inputs are compared with the real scorer run on the plain loop's outputs. Only exact matches, mean output, lane agreement and `holdout_hits` are also counted by hand.
- The target covers 2 draws only. "One that is skipped" is played by 300 survivors left out of the pool.
- The practice uses the usual residue settings 8/125/1000, not item 54's 7/75/777, because the package's manifest does not know those inputs.

LIMITED LOOP TEST: draws played 5, retrains live 1; Step 3 real yes, Step 6 real yes, fit stand-in yes; sealed numbers compared 1600, different 0, of them behind the retrain 640; inputs and targets compared 564, different 0; next draw right at each place yes; control pools yes; attribution yes (fixed tree; refused on the package as delivered); console ranking begins with the sealed pool yes; Step 6 refusal yes (when sealing; without sealing no, fault 2); off same as without the package yes (fixed tree; attribution files missing on the package as delivered); planted faults red 3 of 3; item 54's file 74 of 74; time 6:22, memory 1.19 GB; faults found in programs 2 (1 known, 1 new); not done: the fit of Step 5 (runs on SER8, by order), the test on the real fixed package (not here); test sum c455d0cc78a9
