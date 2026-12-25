# X-M1-ITEM54 R2 - Alpha review request to Gemini: item 54, the final package (made-up draws connected to the loop, with the input check joined in), M1 item 54

Drafted by one Team Alpha agent (Claude, task s821a), 2026-12-24, and brought to the last text of the package by the Alpha lead (Claude) the same evening. Neither wrote any of the code under review or changed any `+` or `-` line of any package. Your R1 of this thread is `X-M1-ITEM54_R1_GEMINI_REVIEW.md` (sha256 `d7d4c2ae2a5bad16cbe5dd1e77e4d522e533c3652e1f9f7de234f117ae6df882`), on the request `X-M1-ITEM54_R1_ALPHA_REVIEW_REQUEST_practice_loop.md` (sha256 `43210c4aff12056285b8700a954c399677c9cc829240aec8c68a3e4b14a414e9`, the sha256 your R1 names); both are in the records folder of this copy (neither is on main). Since R1, Codex built four more rounds (cx-lx54, cx-lm54, cx-lo54, cx-lr54), and Claude agents attacked or read them (l102a, l115a, l135a). In round 3 (cx-lm54) a second package was joined into this one: **the input check** (WATCHER's preflight checks the files a step is given, and practice setup can import a finished survivors file); it was R1's "GAP 2, a limit ... its own package fixes that, comes next". **This review reads what changed since your R1: `delta_since_r1.diff`.**

Practice draws are made up by a generator. They are not real history, and this is not selfplay.

## Prior record

**Searches run**, 2026-12-24, on main `7569cf91bf116aca399faae009f5898c01c10da6`, S1 to S4 and S6 again by the lead on `1b618e0` with the same answers (main has since landed B196 and item 25 part b; neither touches a file of this package). "The record set" means `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (the glob also covers `docs/TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`.

- S1 `git grep -lE 'ITEM54|item 54|run_practice_loop|test_item54_inputs|lo54|lm54|lx54|lh54|lp54' HEAD -- <the record set> docs/drafts`: one file, `docs/exchange/to_beta/X-M1-ITEM47_R1_ALPHA_REVIEW_REQUEST_rig_power_on.md` (`:113`, `:130`: item 47's own notes on two tests item 54 touches; not about this package). **No request, review, ruling or row for item 54 is on main.**
- S2 `git grep -lE 'l102a|l115a|l135a|l080a|l089a|s821a|i54-gemini' HEAD -- <the record set> docs/drafts`: none.
- S3 `git ls-tree --name-only HEAD docs/exchange/to_gemini/ docs/exchange/from_gemini/ | grep -i item54` and `git grep -n ITEM54 HEAD -- docs/exchange/GEMINI_LEDGER.md`: none. Your R1 and its request are not on main.
- S4 `/bin/grep -nE 'practice|PRAC-3|K6' docs/TODO_CONSOLIDATED.md`: the practice streams row `:261` (library on main, "Nothing on main calls it"; K6 stream integration and the runner PRAC-3 open), the K2 path row `:226`, rows B16 and B17 (`:336`, `:337`). Read as rows.
- S5 `/bin/grep -nwE '54' docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`: `:68` (workstream 6, practice integration), `:95` (item 54: reuse, "retain only the missing connection. Do not create another generator or scorer."), `:105`, `:109`, `:121` (stage A). Read as lines.
- S6 `git diff --stat e2219096c9e1f5b960b53daab9c188436b73d878 HEAD -- <R1's five files>`: `agents/watcher_loop.py` only (+169 −6), by items 45 (`8b4c015`) and 17 (`a5a3b07`). This is why R1's package had to be laid on HEAD again (below).
- The builders' and attackers' own prior records are the first sections of `READY_lr54.md`, `READY_lo54.md`, `ATTACK_l115a.md` and `READ_l135a.md` in the records folder. Your R1 finding 1 listed further governing documents (strategy `:68`, master list `:202`, `:208`, `:213`, the K6 plan, the pinned-history plan, the separation note); `READY_lm54.md` cites them (not in this copy; the lead holds it).

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:95`, `:68`, `:121` | Item 54's scope: reuse the existing practice library, publisher, workspace builder and loop; keep only the missing connection |
| `docs/TODO_CONSOLIDATED.md:261` | Practice streams: library on main, nothing calls it; integration open |
| `docs/NOTE_TEST_LOTTERIES_AND_SEPARATION_20261127.md` | Made-up draws kept apart from real ones (cited by your R1 Q2) |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` | The review route, quoted under "Request" |
| `X-M1-ITEM54_R1_*` (records folder) | Your R1 and its request |

**Labels**

| Item | Label |
|---|---|
| Your R1 Q1 to Q6 and findings 1 to 9 | ALREADY RECORDED (your R1 review); what became of each, below |
| l115a's GAP 1 to 5, NIT 1 to 4 | ALREADY RECORDED (`ATTACK_l115a.md`, "Result"); state from `READ_l135a.md` section 7 |
| l135a's GAP 1, NIT 1 to 4 | ALREADY RECORDED (`READ_l135a.md`); NEW to the master list |
| The input check joined into the package | ALREADY RECORDED as R1's finding list item 2 ("its own package ... comes next"); NEW to review |
| The code since your R1 | NEW to review |
| A row for item 54 on the master list | none found (S1); text in `TODO_ROW.md` beside this request, not in the copy |
| Anything that changes a ruling | none found |

**Not searched:** VM101 beyond this worktree, the Kamrui, SER8, the rigs, the private repository, project files outside the repository, `logs/` (the owner's words below are copied from R1's request and the drafting brief, not read in the ruling file), the relay's program (not read), the builders' proof folders (`/tmp/lo54-work` and earlier), the attacks' probes, `ATTACK_l102a.md` beyond its result line, and the packages of items 59, 26 and 16.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items, items 25 and 52 (2026-12-23 10:31 AM). **Item 54 is not one of them. The advisor, not the owner, named item 54 for this route.** No yes of the owner that names item 54 for this review is quoted here.
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- (d) **The route's yes stands as in R1** (the line above and (a) to (c)). Beside it, two words of the owner of 2026-12-24 name the scope and the round, not the review, as the lead's brief gives them: at 5:17 PM, the scope of item 54: connect the existing generator of made-up draws to TFM, nothing more; at 5:10 PM, his yes to its last small round (cx-lo54). The last round (cx-lr54) is the one short pass that followed his direction of 6:10 PM the same day, in his words on item 54: "Do not retain unnecessary duplicate functionality simply because it has already been written and tested. Equally, do not commission another extensive development cycle solely to reduce line count."
- **Review class:** BEFORE COMMIT. The package changes WATCHER's loop (`agents/watcher_loop.py`), WATCHER's approval entry and its input check before Steps 3 and 5 (`agents/watcher_agent.py`, `preflight_check.py`), the workspace builder (`scripts/make_loop_workspace.py`) and the way WATCHER hands a smaller frozen set of machines to Steps 2 and 3 (`agents/watcher_agent.py`, `step23_endpoints.py`), and adds the practice coordinator (`scripts/practice/run_practice_loop.py`). Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.

### Base commit and the copy

- **Base: main's head when the build script runs** (it refuses any other). Line numbers read on `7fae296` plus the package; no later landing has touched its files.
- **The copy** is the base plus `package_lr54.diff` (67 hunks in 16 files, three of them new), nothing committed. The script checks the sha256 of the thirteen changed files before, and of all sixteen after (`READY_lr54.md`, "READY").
- **How it was checked** (the lead, `git archive` tree of `7fae296`, `git apply --check -v --whitespace=error-all`): every hunk in place, no offset, no fuzz; the sixteen files hash as `READY_lr54.md` lists them.
- **Line numbers in this request are those of the copy.**
- **No test has been run on this copy**, by anyone; see "Proof".

### The diff under review

**`delta_since_r1.diff`** (59,797 bytes, 63 hunks): the program files from "the base plus your R1 package" to the copy. Lines added and removed: `agents/watcher_agent.py` +71 -29 (R1 did not touch this file), `agents/watcher_loop.py` +115 -22, `preflight_check.py` +35 -5 and `step23_endpoints.py` +4 -6 (both new to item 54 since R1), `scripts/make_loop_workspace.py` +137 -5, `scripts/practice/run_practice_loop.py` +70 -100.

**The test files are in the records folder, not in that diff,** so that request, protocol and delta stay under 120,000 bytes: `delta_since_r1_tests.diff` (90,573 bytes, 22 hunks): `tests/test_item54_inputs.py` new (+724), `tests/test_practice_loop_item54.py` +655 -33, `tests/test_why_report_flags.py` +158, `tests/test_b140_loop_staged_name.py` +14 -1, `tests/test_practice_streams.py` +5 -4, `tests/test_attack_s467a_b143_b144.py` +1, and one line each in `tests/test_watcher_applied_record.py`, `tests/test_watcher_b143_b144.py`, `tests/test_watcher_b143_b144_proposal.py`, `tests/test_watcher_loop_lane_a.py`.

**How R1 was laid on this base** (`r1_refit_on_head.diff`, 33 hunks): `package_lh54.diff` (R1, on `e221909`) does not apply on HEAD in `agents/watcher_loop.py` (main changed it, S6). That file was merged with `git merge-file` (base `e221909`, one side HEAD, the other `e221909` plus `package_lh54.diff`): no conflict. The other four R1 files are unchanged on HEAD or new, and were taken byte for byte from `e221909` plus `package_lh54.diff`. A line comparison of every added and removed line, per file and in order, of `package_lh54.diff` against the refit gives 1,740 lines on each side and **no difference**. Only two context lines moved, both main's item 17: the `SNAPSHOT_CHANGED` detail in `_freeze` (now `snapshot_changed_text(...)`) and the refusal print in `main_entry` (now `shown_text(ws, ...)`). Applying `r1_refit_on_head.diff`, then `delta_since_r1.diff` and `delta_since_r1_tests.diff`, to a tree of `7fae296` gives the copy's sixteen files exactly (`diff -r`, the lead).

### Records

In `docs/drafts/item54_gemini_r2_20261224/`. Your R1 review is here and not in `docs/exchange/from_gemini/`, because the relay leaves that folder out of the copy (`docs/exchange/GEMINI_RELAY_PROTOCOL.md`, section 3, lines 53 to 57).

| File | What it is | sha256 |
|---|---|---|
| `delta_since_r1.diff` | The diff under review, the programs. Read this first | `21310f64f8a9f2b359046194a4bc974ee855238708bab3dd2436e0ddef71ff22` |
| `delta_since_r1_tests.diff` | The same, the test files | `9a1ea9d6ab4b2a300de6fd645c621beed18ecbde4e1c1c21ac076516e348cf81` |
| `r1_refit_on_head.diff` | Your R1 package laid on HEAD (above) | `3db3414382858792935fbe7c994c54ae32467dfff11f6427f65769de734880eb` |
| `package_lr54.diff` | The whole package, as it lands | `c95bbb03f6b411a286fa4fc7b7eaba261326402c0da312c998b8265b5ab3583b` |
| `READY_lr54.md` | The last builder's report (Codex, cx-lr54): what was taken out, what stays and why, and the commands of the first practice run | `6a3951b54f5ea413c634fc34dfc3874c208df847eb00da27cfe90a66adbf583c` |
| `READY_lo54.md` | The report of the round before (Codex, cx-lo54) | `eede66a75c4ae20df99354da8c50d3e3b3154da8291b1573d7556772a90cdc73` |
| `ATTACK_l115a.md` | Attack on round 3, both packages together (Claude agent l115a) | `13b8f935feabf98d0d58dd3e3b1f629fc0d38475650125384e7349f90e2d309a` |
| `READ_l135a.md` | Read of cx-lo54; it did not see cx-lr54 (Claude agent l135a) | `0e333ce007dff3573bcdd048a9496bf4a14ce0f7a1e345d6b9003d6f31426fb8` |
| `X-M1-ITEM54_R1_ALPHA_REVIEW_REQUEST_practice_loop.md`, `X-M1-ITEM54_R1_GEMINI_REVIEW.md` | R1's request and your R1 review | as above |

Please reach your own answers from the code first; each attack report is one reader's opinion.

## What became of each point of your R1

State from `READY_lr54.md`, `READY_lo54.md`, `ATTACK_l115a.md` and `READ_l135a.md`; checked by s821a at the lines of cx-lo54, and those lines carried over to the copy by a line comparison.

| R1 point | What happened, and where in the copy |
|---|---|
| **Q1 and finding 3 (LIVE)**, `--approve-loop`: `/tmp/agent_halt`, LLM, `REPO_ROOT` | **Changed.** In a practice workspace the approve and reject entry (`agents/watcher_agent.py:5674-5693`) refuses `PRACTICE_WORKSPACE_PROGRAM` unless `REPO_ROOT` and the loop module both lie in the workspace (`:5679-5682`), then sets `use_llm` off and the stop file to `<workspace>/STOP` (`configure_practice_watcher`, `agents/watcher_loop.py:386-389`), checks both stop files (`require_practice_running`, `:377-383`) and the workspace's receivers, all before `WatcherAgent(config)` is built (`agents/watcher_agent.py:5693`). **Both stop files now count in practice:** the workspace `STOP` and item 45's flag through `probe_halt(None)` (`:379-383`), at `start` (`:1440`), between steps (`_halted`, `:1488-1490`), and in the coordinator and learner (`scripts/practice/run_practice_loop.py:313-315`, `:324`, `:587`, `:625`, `:634`). Tests `tests/test_practice_loop_item54.py:1029`, `:1105`, `:1127`, `:1248`. |
| **Q3 and finding 2 (LIVE)**, the reused grade and `no_counted_grade` | **Changed: the reuse is gone.** Chapter 13 now grades each made-up draw on the staged candidate, before release, as a cycle of its own (`grade_practice_candidate`, `agents/watcher_loop.py:1935-1974`, called from `scripts/practice/run_practice_loop.py:489-501`, `:585-586`). `check_grade` asks `newly_written` and `counted_due_new is True` with no practice exception (`agents/watcher_loop.py:1229-1236`). The coordinator compares Chapter 13's result with the written grade before release (`run_practice_loop.py:589-592`), then releases (`:605`). Test `tests/test_practice_loop_item54.py:837`: four draws, each result `counted_due_new`, triggers not skipped, outcome not `no_counted_grade`, counters 1 to 4. |
| Q3, second gap and finding 7, no practice mark in detached records | **Not changed; stated** (`READY_lm54.md`, Limits: "Detached grades retain the shared grading schema and need their workspace and lineage context"). Labels still `["DEVELOPMENT_DATA"]` (`agents/watcher_loop.py:1839`); the lineage `practice-<stream>-L001` is set in the workspace marker (`run_practice_loop.py:215`) and checked by the stage tool (`scripts/stage_release.py:280`, `:603`); the coordinator's own second check of it was taken out in cx-lr54. |
| Q2 and finding 6, caller-supplied checkpoint; vault not bound | **Not changed; stated** (`READY_lo54.md`, Limits, third point). `private/binding.json` still holds the workspace and the marker sha256 only (`run_practice_loop.py:251-252`, read `:619-621`). New: an optional `--survivors` file is checked and imported at set-up (`run_practice_loop.py:169-170`, `:223`; `scripts/make_loop_workspace.py:325-381`); it is not bound for later replacement (stated). |
| Q4 and finding 5, `TORN_CLOSER` in `recover_stage_link` | **Fixed.** The exact torn-tail line is passed over and other damage refused (`run_practice_loop.py:411-486`, `:449`). Test `tests/test_practice_loop_item54.py:870` kills during the closing append and after the link. |
| Q5 and finding 8, `tests/test_practice_streams.py` | **Partly.** The dead path is gone: `:833` now leaves out the whole `inputs_launcher` folder; the test now expects two callers, `agents/watcher_agent.py` and the runner (`:835-836`). The narrowed pathspec, the AST check of plain imports, `PINNED_BASE` (`:858`) and the exclusion at `:924` are unchanged. |
| Q6 and finding 4, the landing proof | **Not yet run.** The builder ran the files named in `READY_lo54.md`, "Test and probe results"; the landing proof (`docs/PROOF_CORE_LIST.md` plus every test file that names a changed path) is the finisher's, after this review. |
| Finding 9, near-vacuous tests | `test_marker_does_not_lead_to_private_storage` (`:364`) and `test_setup_with_real_directory_check` (`:373`) are unchanged. The Chapter 13 result and its trigger step are now compared (`:785`). Steps 3, 5 and 6 are still stand-ins. |
| Finding 1, prior record | Answered by this request's "Prior record". Not code. |

## The last attack (l115a) and the last read (l135a), one line each

**l115a** (round 3, cx-lm54): **BREAK 0, GAP 5, NIT 4.** State from `READ_l135a.md` section 7.

- **GAP 1.** Main's tests red (item 45's halt test, item 17's site list): closed (`agents/watcher_loop.py:1355` class default; `tests/test_b140_loop_staged_name.py:791-800`).
- **GAP 2.** A kill inside Chapter 13 stops the stream with no advice: the stream still ends; the message now says to start a new practice workspace with made-up draws, also on every later start (`agents/watcher_loop.py:368-370`, `:1556-1560`, `:1942-1944`, `:1966-1970`; test `:1165`).
- **GAP 3.** Step 5 would refuse Step 3's marked rows: closed in the command, a real Step 5 unproved (`agents/watcher_loop.py:2057-2064`).
- **GAP 4.** Main's stop file did not stop practice: closed (R1 Q1 row above).
- **GAP 5.** Faults F01, F04 and F13 not caught: tests at `tests/test_practice_loop_item54.py:1127`, `:1146`, `:1163`.
- **NIT 1 to 3** (unnamed journal line, deep nesting, a last graded folder with no `cycle.json`): no change named in `READY_lo54.md`. **NIT 4** (proof logs in `/tmp` on another machine): stands.

**l135a** (cx-lo54): **BREAK 0, GAP 1, NIT 4.**

- **GAP 1, closed in cx-lr54.** A stop during an approved practice retrain used to leave `approval.json` at `RUNNING` and the record "interrupted". Now the stop before the next step ends the approval as a failed step with `rc: "halt"` (`agents/watcher_loop.py:2035-2043`), the cycle is `STOPPED step_failed`, and the message says to start a new practice workspace (`:1557`; `scripts/practice/run_practice_loop.py:361-362`). Test `tests/test_practice_loop_item54.py:1307`. The workspace still ends there; its draws are made up.
- **NIT 1**, named under Q1 below: preflight now checks the files a step is given, also outside practice.
- **NIT 2, gone.** The owner and mode checks were taken out in cx-lr54; a `STOP` made under umask `0002` is a stop (test `tests/test_practice_loop_item54.py:1105`).
- **NIT 3.** Item 17's site list files three practice sites under "no version value" (`tests/test_b140_loop_staged_name.py:792-800`); none can be reached in an ordinary workspace.
- **NIT 4.** `READY_lo54.md` cites proof logs in `/tmp` on another machine.

## Proof

Nobody has run a test on this copy. All numbers are CPU only, one test file at a time, on made-up draws, by the builders.

| Run | Who | Result |
|---|---|---|
| `tests/test_practice_loop_item54.py` | cx-lr54, on `7fae296` | 46 passed; its new cases on cx-lo54: 4 failed, 2 passed |
| `tests/test_item54_inputs.py`, `tests/test_b140_loop_staged_name.py`, `tests/test_why_report_flags.py`, `tests/test_watcher_halt_persistence.py` | cx-lr54 | 67, 35, 32 and 59 passed |
| Twelve made-up draws with four real kills and an approved retrain between the sixth release and the seventh seal | cx-lr54 | 12 grades, releases and seals, in one order, none twice |
| Off is off, three ordinary cycles | cx-lr54 | 51 files each side, 0 differing after clocks, paths and process numbers are made equal |
| Planted faults | cx-lr54 | 5 of 5 caught |
| Ten real kills; 13 planted faults; 269 scans for an early sight of a draw | cx-lo54, on `7569cf9` | nine resumed, one stopped inside Chapter 13; 13 of 13; 0 |

Not run by anyone: anything in this copy as built by the script; the landing proof; a real Step 3, 5 or 6 in practice. The first practice run on real cards comes after the landing.

## Scope

In scope: the lines of `delta_since_r1.diff` (and its tests in `delta_since_r1_tests.diff`): the approval entry in a practice workspace, the two stop files, Chapter 13's grade of each made-up draw before release, the order seal, stage, grade, release, recovery after a stop or a kill, Step 5's settings in practice, the input check before Steps 3 and 5, the `--survivors` import, and whether anything differs from main with practice off. All of it can be answered by reading.

Out of scope: the generator (`scripts/practice/practice_streams.py`), the stage tool (`scripts/stage_release.py`), items 59, 26 and 16, the sieve, the pipeline steps and any hit rate.

TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. Nothing in this package or its tests measures that. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**What differs with practice off (named openly).** Two cases are known. First: WATCHER's input check before Steps 3 and 5 now checks the files a step is given, not the default names, whenever a file is named or histories are pinned, also outside practice (l135a NIT 1). `named_step_inputs` (`preflight_check.py:997-1009`), `STEP_INPUT_PARAMS` (`:441-445`), `check_step_inputs` (`:970-987`), the call (`agents/watcher_agent.py:2731-2734`). A run with the manifest defaults takes the old call. Second, new in cx-lr54: when WATCHER has frozen a smaller set than the whole fleet, it now also hands the names down in `TFM_EXECUTION_SET_NODES` (`agents/watcher_agent.py:3898-3904`), and Steps 2 and 3 resolve that set (`step23_endpoints.py:125-146`); before, the child resolved the whole fleet and refused because the set id differed. With the whole fleet nothing is handed down and the variable is removed from the environment. By hand, without `TFM_RIG_SET_ID`, the variable is not read.

**Q1. With practice off, does anything in ordinary TFM differ beyond those two cases, and can a smaller set reach Step 2 or 3 that WATCHER did not freeze?** `agents/watcher_agent.py:2697-2733`, `:5674-5693`; `agents/watcher_loop.py:1355`, `:1440`, `:1483-1496`, `:1550-1560`, `:1900-1906`, `:2057-2066`; `scripts/make_loop_workspace.py:201`, `:396-532` (`cmd_import_checkpoint`, its clean-up after a failure and `--survivors`), `:583` (`cmd_publish`); `agents/watcher_agent.py:3888-3911`; `step23_endpoints.py:125-160`; `READ_l135a.md` section 1.

**Q2. Can the learner see a made-up draw before its grade and release?** `launch_learner` `scripts/practice/run_practice_loop.py:307-319`, `learner` `:322-341`, `vault_path` `:156-157`, `advance` `:504-609` (the stage at `:562`, the grade at `:585-586`, the release at `:605`); `pin(candidate=...)` `agents/watcher_loop.py:1764-1772`, `:1865-1868`. Recorded: the coordinator's command line names the private folder (R1, l080a GAP 4). cx-lr54 took out second checks that the stage tool makes too (`READY_lr54.md`, "Build points" 1 and "Checks that stayed"): does any of them now go unasked?

**Q3. Does Chapter 13 now count each made-up draw once, and judge it as an ordinary one (your R1 Q3)?** `check_grade` `agents/watcher_loop.py:1171-1240`; `grade_practice_candidate` `:1935-1974`; `practice_pregrade` `:392-425`; `run_practice_loop.py:489-501`, `:574-609`; test `tests/test_practice_loop_item54.py:837`.

**Q4. Do both stop files hold at every entry (your R1 Q1)?** `require_practice_running` `agents/watcher_loop.py:377-383`, `configure_practice_watcher` `:386-389`, `start` `:1440`, `_halted` `:1483-1496`, the look between steps `:2036-2043`; `agents/watcher_agent.py:5674-5693`; `scripts/practice/run_practice_loop.py:313-315`, `:324`, `:587`, `:625`, `:634`; tests `tests/test_practice_loop_item54.py:1029`, `:1105`, `:1127`, `:1146`, `:1248`, `:1265`.

**Q5. Can a stop or a kill leave a state from which a draw is counted twice or released ungraded?** `reconcile` `agents/watcher_loop.py:1550-1560`, `:1585-1596`; `_reconcile_approval` `:1647-1675`; `approve` `:2463-2507`; `grade_practice_candidate` `:1942-1944`, `:1966-1970`; `recover_stage_link` `scripts/practice/run_practice_loop.py:411-486`; `advance` `:574-609`; `run` `:612-637`. New: a stop during an approved retrain (`agents/watcher_loop.py:2035-2043`, l135a GAP 1 above).

**Q6. Do Step 5's settings reach only practice?** `_params` `agents/watcher_loop.py:1900-1906`; `run_steps` `:2057-2066`; the marker's `step2_apply` `scripts/practice/run_practice_loop.py:215-217`; Step 5's registered `step2_config` (`agent_manifests/reinforcement.json:206`, unchanged) and Step 3's `config` (`agent_manifests/full_scoring.json:119`, unchanged). New in cx-lr54: set-up brings the two root histories and the pair `optimal_scorer_config.json` and its pin itself (`scripts/practice/run_practice_loop.py:226-233`).
