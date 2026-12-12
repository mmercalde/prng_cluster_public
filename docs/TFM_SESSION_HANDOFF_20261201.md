# TFM session handoff - 2026-12-01 (written 19:15 PST; updated 19:30 PST after two evening commits)

Written by Team Alpha lead (Claude) at Michael's request, to start a new chat. Zeus/VM101 was rebooted during
the day (VM101 up since 15:11 PST). Checked 18:10 PST: nothing lost, nothing was running. Nothing is unpushed.

**What this handoff was written from (read 19:00-19:15 PST):** `git log`, `git status`, all files dated
20261201 in `logs/e2e_session/`, `docs/TODO_CONSOLIDATED.md` (section 0 in full, sections 1-3(b) read, the
rest NOT re-read tonight; it was re-checked and committed this morning at `673bfad`), Beta's R2 review in
full, the Step 0-6 readiness report, runbook and verification report in full, the to-do landing check report
in full, the headers of the walk-forward driver and grader, the 11-30 handoff. **Not re-read:** this chat
before 10:30 PST (165 turns; the first 7 were re-read, the rest is covered by the ruling files, which hold
the owner's words verbatim), plan v3 itself.

**RULE FOR THE NEXT SESSION (the lead broke it three times today):** after a context summary, nothing counts
as read. Open the file in the same reply before any statement about what code or a file does. If not opened,
say "not opened".

## 1. State of the repo

- main = origin = public = **`75dc413`** (verified 19:15 PST). Working tree clean (0 entries). `git fsck`
  clean after the reboot.
- Commits today: `883f39d` item 4c (03:07); `62b3ad7` item 6 (06:23); `673bfad` to-do brought current
  (09:26); `32335aa` three duplicate READY_ITEM6 files removed (10:02); `5f31fe2` docs only, 22 files (19:08,
  owner "ys" 19:06): item 7 plans v1-v3 with `appendix_v3/`, audits and reports; Beta X-ITEM7-PLAN R1 and R2
  requests and reviews; LEDGER; the three Step 0-6 reports with `verify_step06_evidence/`; to-do section 0.
  `75dc413` (19:15, owner "yes" 19:13): the to-do landing check `scripts/todo_landing_check.py`, its test,
  its report, and the item 3 row reword.
- Everything from today is in the repo (`docs/drafts/item7_v1/`, `docs/exchange/`, `scripts/`, `tests/`).
- **Before every commit, from the repo root:** `python3 scripts/todo_landing_check.py` (exit 0 pass; if
  already committed locally, `--base HEAD~1`; with no to-do change on purpose,
  `--no-todo-change-reason "<why>"`). It passes at `75dc413`. Not wired into a hook. Limits: report section 6
  (`docs/drafts/item7_v1/READY_TODO_LANDING_CHECK_20261201.md`): it reads text, not meaning.
- Reader: `python3 -m http.server 7698 --bind 127.0.0.1 --directory ~/tfm_worktrees` (restarted 18:12 after
  the reboot; it does not start by itself). Copies for reading go in `~/tfm_worktrees/_read/`.
- Rigs and Proxmox hosts: NOT checked after the reboot.

## 2. What was done today

1. **Item 4c landed** `883f39d` (fix 4; proof i4c4 walk-forward 108/108 both sides).
2. **Item 6 landed, PARTLY** `62b3ad7`: the loop under WATCHER, Step 0 switches, N1 applied record, K3,
   `diagnostics_level`. Beta X-ITEM6 R1 Findings 2 and 3 fixed; no Beta round 2 by owner ruling; combined
   proof i6p walk-forward 108/108. **Lane 3 (LL-12, LL-13, LL-14, CD-17) is NOT BUILT.** The loop runs replay
   workspaces only (`agents/watcher_loop.py:281-282`); K3 refuses a real stream (`scripts/stage_release.py:34-36`).
3. **Item 7 (standing walk-forward gate): owner answered q1-q12, the finish line, and v3 decisions d1, d2**
   (section 3). Plan v2 -> Beta R1 (9 LIVE) -> plan v3 -> Beta R2 (back 10:37 PST). Nothing built.
4. **To-do file brought current** `673bfad` (DONE 78, SUPERSEDED 73, OPEN 131, UNKNOWN 18); section 0
   updated at `5f31fe2` and `75dc413`.
5. **To-do landing check landed** `75dc413` (22/22 gates, 14/14 mutants, run on VM101 before the commit).
6. **Duplicates removed** `32335aa`.
7. **Step 0-6 test run:** readiness report, a temporary runbook, and a verification report written (no run,
   no launch). Findings in section 5.
8. Reboot check (18:10): repo, uncommitted work, ruling files, agent outputs all present.

## 3. Owner rulings today (files `logs/e2e_session/*20261201*`, git-ignored)

Item 7, all config values, "chagable later":
- q1 split the held-back range by date; slice A tested now, slice B sealed; 10 tries per slice. "It needs
  room to learn". Plan v3 bounds: A `[4402, 9428)`, B `[9428, 14453)` (from the plan; not re-read tonight).
- The 30-live-pools bar is removed ("a beta requirement that I removed").
- q2 Chapter 13 requests are real tests from the start. Other-lottery scraper was a hypothetical: no work.
- q3 primary k "Initially 100". q4 alpha 0.05 per slice. q5 rollback by command, automatic later.
  q6 one durable stop file, automated later. q7 allowlist `step2_apply`, `step2_config`. q8 retrain tested
  fresh versus stale. q9 fleet route in a parallel lane ("C"); his concern: "it seems like we are building
  everything with all the features off". q10 retrain policy tested once. q11 owner starts the gate service
  once. q12 a pass is applied through the active-settings file.
- GPU: "The decision is GPU -we are only building via CPU to verify functionality"; the policy is in the repo
  (`docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md`). Do not ask again.
- Finish line "Yes": item 7 is done when the gate has run its first real test (Step 2 off versus on) on
  slice A with apply on.
- Plan v2 to Beta before any build ("Yes. Your new plan need to go before beta also"). After R1: "Agreed"
  (revise to v3).
- d1 "A": one PASS closes the slice. d2 "I'm going with your A": test one retrain cadence, entitle only
  that cadence; the number comes back to him after one retrain is timed on the card.
- To-do: bring current (done); landing check chosen (10:02) and landed (19:13 "yes"); duplicates removed.
  The weekly re-check agent and a standing yes for to-do-only commits are NOT ruled.
- Item 6: no Beta round 2; lead lands all incl. owner-by-hand files (done).
- Step 0-6 runbook: "Do it." (temporary, one-off). The three run choices are NOT ruled.
- 19:06 "ys": the docs-only commit and push (`OWNER_RULING_docs_commit_evening_20261201.txt`).
- 19:13 "yes": land the to-do landing check (`OWNER_RULING_todo_check_land_20261201.txt`).

Evening (file `OWNER_RECORD_evening_20261201.txt`), direction, not yet rulings:
- 18:30 on Beta R2 points 1-3: "these are all adjustable parameters- remember we should get the code
  funtioning THEN find out what is broken. Which is why i kinda of want to test the steps- step 0-6 BUT only
  at a point where we can deviate from the todo list."
- 18:31: "and of course you would construct it so that watcher can adjust?"
- 18:55: the walk-forward tools were not designed to be run by hand. Correct: `CLAUDE.md:61` "Walk-forward
  on back draws is the gate"; the driver (`scripts/diagnostics/e2e_walk_forward.py`) runs itself once
  started; only the starting is by hand today (launchers found: its self-test and
  `docs/drafts/loop_v1/runH_commands/*.sh`), and its header labels its output DEVELOPMENT, never a counted
  verdict. The grader's rules are mirrored in `pool_contract.py`. Item 7 is the connection around it.
- 18:59: the lead keeps answering from memory against his rule.

## 4. Beta X-ITEM7-PLAN R2 (read in full; its claims NOT yet verified by the lead)

`docs/exchange/from_beta/X-ITEM7-PLAN_R2_BETA_REVIEW.md`. One Beta round is left (max three).
- Closed: Q4 counted route (no objection); Q7 card and fleet (suggestion).
- Needs evidence, design accepted: Q9 switch-on and intake; Q10 Step 2 config.
- Still LIVE: Q1 reuse (the 0.05 bound holds only if nothing but pass / not-yet is visible before the first
  PASS); Q2 dependence (Beta's synthetic case falsely passed 1.93% against 0.5%; suggests a test
  supermartingale); Q3 horizon (the Step 1 trial log can be incomplete; refuse an unknown horizon); Q5
  retrain (a higher-priority trigger can hide the scheduled retrain; same due rule in replay and live); Q6
  apply path (STOP can wait behind the rebuild lock; two files swapped separately); Q8 live route (two
  sessions a day versus the one-target handshake and whole-date publication).
- Findings: 1 two governing records missing from the plan's prior record (Step 1 search-record design;
  Daily3 consumer contract); 2 the power table prices a paired-only test and drops 226 draws; 3 a PASS needs
  its own closure gate.
- Beta: the gate matrix is adequate to start building the inactive instrument if these conditions go into
  the build brief.

## 5. Step 0-6 test run: where it stands

Files: `docs/drafts/item7_v1/REPORT_STEP0_6_TEST_RUN_READINESS_20261201.md`,
`RUNBOOK_STEP0_6_TEST_RUN_20261201.md`, `VERIFY_STEP0_6_UNVERIFIED_POINTS_20261201.md`. No launch was made;
every launch is the owner's.
- **A full 0-6 pass under WATCHER cannot complete at HEAD.** Steps 0, 1 and 2 can run.
- B16 (ALREADY RECORDED, `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:93,:158`): Step 3 from a run tree
  reads the main tree's `scoring_chunks/` (99 files from Feb-Mar 2026) and its aggregator looks in the run
  tree. Needs a code fix (coordinator code: Beta before commit).
- O-6 (ALREADY RECORDED, `docs/CHAPTER_9_AUDIT.md:162`): WATCHER and Step 1 use the Proxmox addresses
  (.122/.156/.164); the Step 2-3 scripts use bare-metal (.120/.154/.162) from `distributed_config.json`,
  `ml_coordinator_config.json` and hard-coded lines. Under Proxmox, Steps 2-3 fall back to VM101, one job at
  a time.
- Step 6 with the default `survivor_source` raises on miner-path Step 1 output (`docs/CHAPTER_7_AUDIT.md:44-47`).
  A run needs `survivor_source: scored` and `survivors_scored: survivors_with_scores.json` in the params.
  **The runbook does not have this yet (it lists it as U-17). Runbook update owed.**
- `--no-llm` changes no decision: all seven manifests are `evaluation_type: file_exists`
  (`docs/CHAPTER_12_AUDIT.md:26-30`). That owner choice drops out.
- A single `--start-step 0 --end-step 6` launch works with one launcher line changed (`~/skipsw_launch_i.sh:510`);
  Step 0 adds about 4 s; `$PARAMS` must carry no key shared between step manifests.
- Step 4's output is read by nothing downstream.
- Run I's survivor-volume gate said REFUSE and ran on a one-off owner override; that override does not
  cover a new run.
- The lead told the owner earlier "no new code is needed". That was wrong (corrected to him 11:10 PST).

## 6. Waiting on Michael (ask one at a time)

1. **Step 0-6:** (A, lead's recommendation) fix B16 and O-6 first, then one run 0 through 6; or (B) run
   Steps 0-2 now with the runbook. His 18:30 words lean to testing the steps now that item 6 is landed and
   item 7 is on paper.
2. **Item 7:** build Lane 1 with Beta's points 1-3 as settings (his 18:30 direction; Beta says the build can
   start), or first verify R2, write plan v4 and spend the last Beta round. Not ruled.
3. **Gate settings and WATCHER:** lead proposed registry entries WATCHER can read and propose changes to,
   taking effect on the owner's yes and never mid-try, automatic later. Not ruled.
4. **Release rule** (how much detail is visible between tries): becomes one of those settings; default value
   not ruled.
5. **A one-page "How walk-forward works today" note**, every line with file:line, sent to Beta to find
   errors. Offered 18:57; not answered.
6. **A line in CLAUDE.md:** "After a context summary nothing counts as read. A statement about code without
   a file and line opened in the same reply is a violation." Offered 18:59; not answered.
7. Plan v3 open questions: OQ-2 (weekly limit on Chapter 13 requests), OQ-4 (intake on right after try 1 is
   declared), OQ-5 (try-1 Step 2 study on a local VM101 route).
8. Facts to tell him when item 7 resumes: no admissible pinned Step 2 config exists for try 1; every row of
   the thr3030 NPZ is `skip_mode` 1, so the enrichment term is 0 (Beta verified 12,156 of 12,156); Chapter 13
   would raise a request every 4-6 draws at chance (synthetic); the retrain cadence number after card timing.

## 7. To-do list as it stands tonight

Build order (`docs/TODO_CONSOLIDATED.md` section 0, current at `75dc413`):

| Item | Status |
|---|---|
| 1, 1b, 2, 3 (lane 1) | LANDED |
| Step 5 guard; Step 0 repair | LANDED |
| 4 Step 2 settings reach Steps 3, 5 | v1, 4b, 4c LANDED. Closes when off-versus-on passes as item 7's first case. Piece C (four NN settings, R-22) not started |
| Grading link; K1+K2+K5; K3 | LANDED (K3 practice streams only) |
| 6 loop wiring | PARTLY LANDED `62b3ad7`. Lane 3 not built; its plan is owed. Replay only; no first real loop run |
| 7 standing walk-forward gate | NOT BUILT. Plan v3 + Beta R2; three lanes (gate on CPU; card and fleet; live route) |
| Step 0-6 test pass | NOT RUN. Blocked at Step 3 (B16), addresses (O-6), Step 6 parameter |
| To-do landing check | LANDED `75dc413` |
| 5 Step 5 trees in parallel | NOT STARTED (after item 7) |
| 8 practice streams | NOT STARTED |
| Not placed | K4, K6, scraper 6-P2, R-22, D-23/G11, G7-G9/LL-16, Phase 3A, Console O1, Chapter 14 research |

Still owed in the to-do file: the readiness report labels B2 NEW, it is ALREADY RECORDED
(`docs/CHAPTER_4_AUDIT.md:64`, `docs/CHAPTER_9_AUDIT.md:162`); the landing-check row says "the commit after
`5f31fe2`" and can take the hash `75dc413` at the next to-do edit.

Smaller, later: `docs/LEADS.md` L-4/L-5 stale wording; agent folders s27a/s27b cleanup; Beta's Observation
Console proposal saved to Zeus if he wants it; correction lines to older records at the item 7 landing;
to-do lines owed at the item 7 landing (automatic rollback, automatic stop); netconsole re-arm before any
fleet run (to-do section 3(a)); courtesy note to Beta on the item 6 fixes (whether it was sent was not
checked tonight).

## 8. Start-up for the next session

0. Clone the public repo first. Read `CLAUDE.md`, this handoff, `docs/TODO_CONSOLIDATED.md` section 0.
1. VM101: ttyd on 7681; start the reader on 7698 if it is down; `git status` should be clean at `75dc413`.
2. Ask Michael item 1 of section 6, then the rest one at a time.
3. Before any agent launch: list what can run in parallel; each agent its own worktree; agents on Opus 5.5;
   `bash ~/tfm_inbox/sub-agent.sh NAME PROMPT_FILE`; agents never commit or push.
4. No main-tree writes (incl. `logs/e2e_session`) while a Beta relay or walk-forward self-test runs. Check a
   relay with `pgrep -f "scripts/beta_relay.py"`.
5. Before every commit: `python3 scripts/todo_landing_check.py`.

## 9. Working rules that bit today

- Answering about a file without opening it: the to-do file (09:03), the item 6 row marked LANDED with lane
  3 unbuilt, the walk-forward tools called hand tools (18:50). All three came after a context summary.
- Treating a hypothetical as a task (other-lottery scraper). Quoting the lead's own write-up as the owner's
  ruling (the 30-pool bar). Asking about a policy already in the repo (GPU).
- Passing on an agent's "no new code needed" without checking it against the code.
- Saying "I'll show you the to-do changes before I commit" and then committing on the yes without showing.
- Text typed into the VM101 terminal must be ASCII. Long heredocs leave the view blank: verify with a
  read-only command after.
- A batch of browser actions cannot cross sites; the terminal tab shows a "Leave site?" dialog, so read
  files in a second tab.
