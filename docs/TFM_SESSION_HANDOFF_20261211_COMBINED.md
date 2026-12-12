# TFM combined session handoff, 2026-12-10 09:35 to 2026-12-11

**Status: FINAL (2026-12-11, written about 16:15 PST; VM101 `date` read 16:12:42 shortly before).** Main is `a7e0e8a`, clean, nothing waiting to land. No agent, relay or test process is running. The session stops here for a new one.

Written on Michael's 12:41 instruction: "Write one combined handoff for this session from all its addenda." Sources: the base handoff `claude/TFM_SESSION_HANDOFF_20261210.md` and addenda 1 to 55 were re-read by the lead for this file. **Addenda 56 to 80 were NOT re-read for it**: what this file says about 08:28 to 12:42 on 12-11 rests on the session's running summary and on what the lead did directly. For that stretch the single addenda 56 to 80 are the record. The single files stay the detailed record throughout (agent figures, file hashes, per-question Beta positions); this file is the way in. Section A9 (three agent results) was added at 16:15 on Michael's 16:11 word: "read the three reports here first and add them to the handoff".

New session: read `CLAUDE.md` first, then this file.

---

# Part A. Where things stand

## A0. FIRST JOB OF THE NEW SESSION (owner 12:41 and 12:46, verbatim in the ruling file)

Michael, 12:46: "Copying: split it, option 1. Finish the combined handoff here. The copying of the project docs from 2026-11-22 on is the first job of the new session, with nothing else running."

The job, in his 12:41 words:
"2. Copy every project doc from 2026-11-22 on that is not in the repo into docs/, where the earlier handoffs already are. After writing each file, read the project copy again and check the two are the same. List any file you could not check.
3. Give me one landing command for all of it.
4. After it lands, give me the list of project docs that are now in the repo. Delete nothing until I say."

Notes for whoever does it:
- "With nothing else running": no agents, no relay, while it runs. Nothing is running now.
- About 180 project docs are dated 2026-11-22 or later (lead's estimate, about 1 MB); `project_info` gives the list with dates. Check each against the repo before copying (some may already be there).
- This reverses his 09:10 and 09:13 cancellation of the earlier storage work; he confirmed it at 12:46.
- Stage in a folder under `~/tfm_worktrees/` whose name starts with a letter or digit; documents only, so `owner_land.py --worktree NAME <paths> -m "..."` gives one command. This combined handoff is one of the files to copy.
- Project docs storage: last reading 1,749,042 of 2,000,000 bytes at 09:27; estimated about 1.8 MB now. Tell him when it passes 1.9 MB. Delete nothing.
- The VM101 terminal tab was replaced at 16:09 (the old tab group was gone). The helper `window.__vm` was rebuilt on the new tab; `__put` and `__putu` were not. See A8.

## A1. Main

**Main `a7e0e8a`** (2026-12-11 16:11, Michael): "exchange: X-B94-COMPARE R3 (REVIEW RECEIVED)". Clean, pushed to origin and public. Before it today: `ec37d21` (12:45, X-ONE-DATASET R1 exchange), `f1fb8ca` (12:23, console package + master list), `336063b` (master list), `6ccc4f3` (07:33, B109 by hand, switch off), `176137a`, `8e3ddf3`. Lane watcher running.

Time slips of the lead, for the record: the base-line note in the B94 R3 reply is stamped "12:48 PST" but was written at 12:47; lane-board notes stamped 12:49 and 13:03 were written at about 12:47 and 13:01.

## A2. Lanes

| Lane | State | Next |
|---|---|---|
| Step 5 / B94 | **Beta R3 (the last round), landed `a7e0e8a`: NO LIVE OBJECTION.** Q1 (R2 Q4, interrupted runs) NO OBJECTION, "The R2 LIVE objection is resolved"; Q2 NO OBJECTION; Q3 SUGGESTION (reserve the run directory before touching the baseline or canonical outputs; give a retry its own id or refuse it before those writes); Q4, Q5, Q6 NO OBJECTION. Finding 1 ALREADY RECORDED (the request missed hash survey C4 and the counted W2 precondition, `docs/TODO_CONSOLIDATED.md:125`). Finding 2 NEW: a refused same-second retry replaces the earlier run's evidence before it stops (reproduced by Beta with a fixed clock; no such collision found in an operational run). Beta ran 217/217 on the three B94 suites + R19; did not rerun the full sweep, shim suite or walk-forward proof; GPU fits, live resume and hit rates UNAVAILABLE. Package: option D + the `--regrade` fix; built s253a, attacked s272a, final in worktree `20261211-095416-s278a` (14 package paths unchanged from `336063b` to `ec37d21`) | Michael's answer on Q3 / Finding 2: fix before landing or its own row (lead recommends its own row: Beta did not make it LIVE, and a fix would be bytes Beta has not seen with no round left). Then: fresh-copy proof on current main (owes the long `test_ch14_diag_land_defaults.py` and the whole walk-forward self-test); package landing by `owner_land` with the master list in the same commit (no hand-landed file in it); then B136 |
| Scraper / one-dataset (audit B2, pieces R1 + R3) | Beta R1 on main (`ec37d21`): LIVE Q7, Q9, Q10; Finding 3; Beta holds R3. **s287a finished 13:53, read in full (A9):** every Beta claim confirmed; Q9, Q10, Q6, Q5, Q8 fixed in `run_step3_full_scoring.sh`; R2 reply drafted with one gap, "LEAD: attack result". NOT attacked yet | Attack by another agent on the s287a round; fill the gap; R2 relay in its turn (needs his word). Then the three proposed follow-up packages (A9). Check whether `run_step3_full_scoring.sh:975` advice (s283a) is covered by s287a's Q6 text change |
| Step 1 / B123 | **s285a ended 14:32 as FAILED (turn limit, 201 turns), but the work is there (A9):** study lookup removed, wrong count fixed, hand-config checks added, R2 reply drafted. Its READY note has six unfilled places; its own proof finished at 14:50 after the agent stopped. **Count for Michael: 28 of 28 existing published-trial entries read "unavailable", and they did before this change too; removing the lookup changes 0 of them.** NOT attacked yet | Lead (or a short documents agent) fills the READY places from `evidence_s285a/summary.txt` and computes the file hashes; ONE short attack (owner 12:11); Beta R2 (go is in the 12:11 ruling). No hand-landed file in the package (agent's check of `scripts/owner_land.py:86-87` and `scripts/gate12_parity_gate.py:174-185`; lead has not re-checked) |
| Console / B111 | Landed `f1fb8ca`. SER8 (12:24 to 12:26): fresh cache copy (fingerprint `92093ead5ab5212021606602ebd65c7c2092621618051f10e541dd36e81d654b`, 44 records), `~/tfm_console_code` at `f1fb8ca`, page server on 127.0.0.1:7690 (pid 229800 at start; Michael 08:44: leave it running, he says when to stop). O2-A holds | Console code to Beta after commit. Contract rule 7 sentence ("live/ is not counted", text in `READY_s275a.md`). Left in B111: comparison first, then replay (owner 07:43). Row B138: small edges |
| Scraper design / REV9 (C25, B78) | s288a finished; READY note read in full. REV9 sha256 `d249f7ed897e326c630fb77f87d9a0b549b611bc498350b82ae8a4bdf775a39a`, worktree `20261211-124203-s288a`, with `docs/drafts/scraper_6p2/CHANGES_REV8_to_REV9.md` (rows to 380) and `READY_s288a.md` ("REV9 in ten lines, for the owner"; full replacement text for row B139). Owner's 12:30 words entered. All nine Beta blocks byte-identical. Not on main. NOTHING is built | Michael's read of REV9 as a whole, with the nine open points (A4 item 2). Then the build gets its own Beta exchange; no further design relay (owner 12-10 23:55). His source rules and "the release does not wait" depart from what Beta reviewed, by his decision; Beta sees them at the build review |
| WATCHER | B109 on main, switch off (`watcher_policies.json:203`). **s284a finished 14:17, read in full (A9):** older-model arm (U1b) built with two run-sheet items; `configs/walk_forward_gate.json` still `"apply": "off"`. NOT attacked yet | Attack on the s284a package; Beta before commit. Then: B136 (after B94 lands), B137 (after the one-dataset package lands), B129 approval switch with its before-switch-on list, per-swap check build, B140 |
| Selfplay / U-34 (b) persistent workers | Design note v2 + Beta design request written (worktree `*s257a/docs/drafts/selfplay_u34_20261210/`) | Design relay after the queue (owner 07:28); three s180d files and the s103i plan must land with it; the build touches `miner/`, so it is a hand landing |
| Documents | Master list on main: 429 rows, 303 open (B134 to B140 added today) | Next pass, see A6 |

Next free agent name: s289a. Briefs: `~/tfm_worktrees/_briefs/20261210/`.

## A3. Relay queue (owner's order; one at a time; each exchange landed before the next is sent)

B123 R2 (go is in the 12:11 ruling; needs the READY places filled and one short attack) then one-dataset R2 (needs its attack and his word) then U-34 design (07:28 "after the current queue"; tell him first). The gate-test package (s284a) joins after its attack. B94 has no round left.

## A4. Waiting on Michael

1. B94: Beta's Q3 / Finding 2, fix before landing or its own to-do row (lead recommends its own row).
2. His read of REV9 as a whole. Open points from `READY_s288a.md`, each with its recommendation: (1) what the image waits for until he decides the wider rule: the 09:52 rule (waits while a draw is staged); (2) the wider rule itself, ways A and C: decide with the dry-run figure, as he ruled; (3) how he sees `IMAGE_WAITS` when VM101 does not answer: the step's log on the Zeus host plus a line once VM101 answers; (4) section 5.7 files start no hold for the archive rule: yes; (5) a withdrawn or quarantine file at or before the frontier holds no unreleased draw: yes; (6) Drive copy uses the same "changed since the hold began" archive test as the backup: yes; (7) the image step's asking interval, a host setting starting at 15 minutes (the agent's number, not his); (8) a last image before the step is installed: make it; (9) carried items from `READY_s276a.md`: REV9's text as written.
3. Gate test: three run-sheet questions (cadence 300; November thr3030 survivors, which changes ruling R4; pools filled to exactly 100 distinct numbers). He said 07:38: only when the test is next up. s284a made cadence and the per-block pool required settings with no default; nothing enforces 100 distinct numbers.
4. Facts skill: he brings the slimmed files to land (08:05). Do not edit `docs/TFM_PROJECT_FACTS_SKILL.md` without telling him.
5. One-dataset: s287a proposes three new rows (A9), two of them HIGH and hand-landed. His yes is needed for new HIGH rows' place in the queue.

## A5. Owner decisions of this session that bind what comes next

All verbatim in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (main tree, git-ignored; exists only there; 689 lines when s285a read it; the 16:11 word is NOT yet entered there, enter it first thing).

**Dataset and scraper**
- 1992-1999 draws go BESIDE the main dataset as a second released version, named and hashed; the walk-forward compares the two (row B132). "the walk-forward result comes to me and I say yes before the main-dataset pointer moves. That is a one-time structural change, not a loop decision." (12-10 11:03, 13:43)
- Live grading only from sealed pools plus the pointer, and "the pointer" is the CANDIDATE pointer: "a pool sealed before the draw, graded against the draw before it is released" (13:43, 18:28; replaces his 12-07 19:33 answer on ingestion). Steps 4, 5, 6 verify the dataset through the resolved run set, no VM101 exception. One process acts on a new draw: the WATCHER loop in real mode; the scraper's timer only fetches and stages, the loop runs the release.
- Dry run prints plan and page count and fetches nothing until request cap and timeout are set. The 2026-02-26 evening draw, if it exists, goes in one version with the later new draws.
- Pointer-read fix lands before any real draw is staged. After a missed or single-draw day the loop carries on by itself when the lineage is unchanged; a changed lineage stops and records (replaces his 11-30 "stop and record" for real use). REV7 section 10 replaces the twelve old daily-runner requirements. (18:59)
- Damaged seal: "A damaged seal or lost receipt must never pass as 'not sealed'"; own outcome, tell him (row B133, HIGH). "The release does not wait": notice, draw released as not counted, loop carries on (19:33); the same for the indistinguishable first-receipt case (use Step 6's exit code first; departs from Beta's text, both positions recorded; 12-11 07:43) and for unreadable receipts or floor log (07:55). Only the FIRST backlog release needs his yes (19:33).
- Scraper R3 was Beta's last design round. "The confirmed ones go into REV9 in Beta's text, as build requirements with gates. No further design relay; the build gets its own Beta exchange later." (23:55)
- Sources (12-11 07:49 to 07:55, 08:20): catch-up from lotterycorner with a second history site agreeing on each draw; once current, the official California Lottery site is required and is the source of truth, one cross-check must agree, a disagreement stops the release and notifies him; a draw the official site has not reported waits, no fallback, notice after a setting starting at 24 hours; lotterycorner + lotteryextreme do not count as two until independence is shown; source independence decided after the dry-run reports, before the first release; the scraper may import the one module from `miner/`. He answered the ten F questions at 08:20.
- REV9 notices and backup (08:44 to 12:30): disagreement notice points to a restricted local record, no draw value in any notice; floor-log, sealed-ledger and receipts notices repeat every 24 hours; a changed or shortened floor log has its own notice, ended only when he marks it handled; the backup copies only released versions; a staged file's name counts as an unreleased value; file backup and Drive copy SKIP staged files; only the whole-machine image waits, checking VM101 (Zeus job `vm101-weekly` exists, disabled); the stage waits for a running image, notice after a setting starting at 30 minutes; mark on VM101 under the stage's lock; notice when an image has waited over 24 hours, repeated; backup skips packed archives changed since the stage began, which starts at the first fetch; a PDF is not a packed archive; the wider image rule (waits while VM101 holds ANY unreleased draw) stays written as intent, OPEN, nothing built for it, decided after the dry runs, and "Of the three ways out, not the second"; `daily3_evening.json` and `daily3_midday.json` listed by hash.

**One-dataset repair**
- Default-mode runs fail on a mismatch, with a "what to do next" line in every failure message (07:10). "Not proven" stops a default run; a run that cannot show which draws it used does not count (08:53).
- B137 (a rig dies during Step 3; left-over result files; the fault is on main today, `run_step3_full_scoring.sh:821-822`): own row, the full version, HIGH, requirement for switching B109 on, names B135 and is named by it, no interim, goes ahead alone after the one-dataset package lands, Beta before commit (08:57, 09:21). Sized by s269a: 370 to 510 lines, 3 to 4 build rounds. Five design answers (12:11): stop on a rig where other draws were seen; cover `--step2-apply on`; re-score on localhost only, and "if the jobs to re-score would not fit in the 120-minute limit, the run stops"; "check again" means localhost and the two history files; Telegram text with the next WATCHER change.

**WATCHER**
- B109 loop-back limit: N = 3 as a setting; "the limit of 3 counts per chain of searches, including across restarts... A restart must not reset the count, or a crash loop could search forever." (19:33, 19:47). Cooldown of 3 graded draws belongs to B129 only (18:52). Landed with the extra test file, stated in the record (07:10).
- Before B109 is switched on (list for row B129): attack 6's five breaks; Beta R1 Q3, Q5, Q6, Q8, Q9 and new findings 2 to 4; the file-hash rule `CLAUDE.md:158`; `chapter_13_triggers.py:717` (a refused start counted as success); B136 (HIGH: Step 5 exits non-zero when every family fails); B137; earlier breaks 4 to 6.
- `watcher_loop` message change is its own small package before the loop's real mode (row B140).

**Step 1 / B123:** "A damaged matching record makes the entry "unavailable". Never guess past damage." (23:55). Covers the settings file; no digest counts as damaged; a hash record without its file reads "unavailable" (07:10). Study lookup dropped; one short attack, then Beta R2 (12:11).

**Step 5 / B94:** "fix first" (13:56); option D with the one-line regrade fix, attack, then Beta's last round (07:10). The child's last error lines ("rc N, no output captured") is a separate small change after the package lands (12-10 10:50).

**Persistent workers, U-34 (b)** (07:28): the 180-second recovery budget restarts after each completed trial (changes the certified cumulative rule in the facts file 2.32 section 14; the file is NOT edited until he says); rig workers recompile kernels every trial, the 3080 Ti keeps them (lead L-7, `docs/LEADS.md:507`); first build: a failed commit ends the study and a dead worker is not replaced, both name the cause; design note to Beta as its own exchange after the queue, with the rig starter in the build order.

**Gate test:** queued behind the per-swap check; the older-model arm and four smaller items may be built when a lane is free (07:28).

**Console:** replay and comparison stay in O2, comparison first (07:43). SER8: "Touch only the console cache and its copy target on SER8, nothing else there", extended to `~/tfm_console_code` only (serves the page on 127.0.0.1; no pipeline code run from it; commit recorded; updated only by a pull after a landing).

**GPU:** "you are authoried to utilie the gpu whenever its required." (07:22). The lead still tells him before each GPU run.

**VM101:** 16 GB swap added at his word (12-10 20:49; `/swapfile`, fstab line 15). "I do not want us to handicap vm101 so that it takes forever to do these tasks." (20:34)

## A6. Owed at the next master-list pass

B137's five answers; B139 replacement text (whole row text is in `READY_s288a.md`); console contract rule 7 sentence; B94: Beta R3 outcome, a row for Q3 / Finding 2 (same-second retry) if Michael chooses that, the two Q2 checks, the late-child follow-up linked to B15/B35 and C4 with the counted W2 requirement, the regrade attribution note on B23; B123: s285a's row text (in `READY_s285a.md`); one-dataset: s287a's three proposed rows (texts in `READY_s287a.md`); gate test: s284a's suggested row text (in `READY_s284a.md`); B129's full before-switch-on list if not yet there. A landing that changes code must change `docs/TODO_CONSOLIDATED.md` in the same commit (`scripts/todo_landing_check.py`).

## A7. Standing rules for the lead (from Michael, this session)

- Do owed lead work in the same turn ("dont procrastinate"). Keep a live handoff.
- Questions in one batch per subject, each with a recommendation and one line of why. Plain language, short answers.
- **Run `date` on VM101 before writing any time** (08:20). The lead slipped on this repeatedly, as late as 13:01 today; write "about" when unsure.
- Nothing lands without his `land`; he runs `scripts/owner_land.py` himself. Agents never commit, push or launch the pipeline. nohup, never tmux.
- **Never let two things wait unlanded at once.** Each exchange is landed before the next relay. During a relay write NOTHING in the main tree (the ruling file and lane board live there); stop the lane watcher, restart it after; hold rulings in the handoff and enter them after.
- **Hand landings:** any package touching `agents/watcher_agent.py`, `gate12_launch.sh`, the parity gate script, `miner/` or `agent_manifests/` (`scripts/owner_land.py:86-87`): a helper copies, hash-checks and stages; he commits and pushes by hand; ONE commit per package.
- **`owner_land.py` refuses** while any `scripts_coordinator.py` process runs (agents' Step 3 tests): check before telling him "clear to land". Staging folder names start with a letter or digit, no leading underscore (`scripts/owner_land.py:102`).
- Before any Beta round: an attack by an agent that did not write the code. Before landing code: a fresh-copy proof. Read the rulings a plan cites before bringing its questions; put the governing record in every request (Beta found omissions in B94 R1, R2 and R3, B109 R1, B123 R1, one-dataset R1).
- Agents: Opus 5.5, `--route subscription`, `--max-turns`, `--cap 8`, own worktree each. Give a long build round enough turns and tell it to write its report before the last proof (s285a ran out at 201 turns with its report unfinished). Memory: about 0.5 GB per test process, about 24 processes across agents, keep 6 GB available; size each brief's limit to the suite's own children (console cache-swap and attack suites need about 18; the walk-forward G section starts 4 grader workers; the Step 1 random screen showed 7); a proof alone may use 16; "No blanket caps and no fewer lanes" (08:20). Liveness of an agent = `ps` for `api-agent _worker` plus `report.md` and its `status` file (`done` or `failed`), never `pgrep -f 'api-agent run'`; `pgrep -f` also matches agents whose prompt text holds the pattern.
- Advisor chat (07:56): pasted text is his decision whoever drafted it; if it contradicts the record or a ruling, tell him before acting.
- Off limits: his personal files, `~/Downloads`, key and `.env` files on VM101, rig-6600c; never read, print or export the key file. Never print or copy a draw value dated after 2026-02-26 midday; do not open raw scraped files. No agent reboots a host.
- Do not read a Beta review while `codex exec` still runs: the file can change (it did, one-dataset R1 Q2).

## A8. How the lead works the machines

- VM101: Chrome deviceId `337d9ee9-34bf-4c11-b6a3-c487c96374e1`, terminal at `http://127.0.0.1:7681` (tmux `tfm`, host `zeus-ubuntu-vm`). The tab group can vanish; then `tabs_context_mcp` with `createIfEmpty`, navigate to the terminal, rebuild the helper. Helper as rebuilt at 16:09: `window.__vm(cmd, ms)` sends `cmd + '; echo <tag>'` through `window.term._core.coreService.triggerDataEvent(text + '\r', true)` and returns the buffer lines (`term.buffer.active`, `getLine(i).translateToString(true)`) between the echoed command and the tag line; start commands with `cd ~; clear; echo;`. This version returns long output whole and shows `=`, `&`, `?`, `;` as typed. `window.__put` / `__putu` (write a file from text, sha-checked; method notes in addenda 2, 14 and 28) were NOT rebuilt. Calls over about 40 s time out in the tool.
- SER8: deviceId `ccf1b0b0-8904-4982-933f-39d71d37fa77` (tmux `ser8`), helper `window.__s8(cmd, ms)`; confirm `hostname`; re-select the VM101 browser after. If VM101's browser is gone, work from SER8 with `ssh zeus` (addendum 28).
- Long files: copy to `/tmp/tfm_read_x/`, `setsid nohup python3 -m http.server 8899 --bind 127.0.0.1`, second tab, navigate + page text; then stop the server, delete the folder, close the tab.
- Agents: `setsid nohup api-agent run --name sNNNa --kind build|attack|readonly --prompt-file <brief> --route subscription --model opus --worktree /home/michael/distributed_prng_analysis --max-turns N --cap 8 > <log> 2>&1 < /dev/null &`. Worktrees `~/.local/state/api-agents/worktrees/<ts>-sNNNa`; reports `~/.local/state/api-agents/runs/<run>/report.md` (`awk '/ Result/{f++} f'`).
- Lane board: `~/bin/tfm_lane_board.py agent NAME 'Lane' subscription 'text'`, `note 'text'`.
- Relay: from the main tree, `setsid nohup python3 scripts/beta_relay.py --request docs/exchange/to_beta/<file> > ~/tfm_inbox/<name>.out 2>&1 < /dev/null &`.

## A9. Three agent results read 16:12 to 16:15 (each read in full by the lead; none attacked yet; nothing committed; none measures hit rate)

**s284a, gate test: older-model arm (U1b) and two run-sheet items. Finished 14:17.** Worktree `*s284a/docs/drafts/gate_u1b_20261211/`: `READY_s284a.md`, `package_s284a.diff` (1,583 lines, 9 files, reproduced byte-identical in an empty folder), `SHA256SUMS_s284a`.
- `scripts/diagnostics/e2e_walk_forward.py`: new `--retrain-arms` setting, default `off`; with it on, the fresh arm trains at every origin and the stale arm votes with the challenger's frozen model from the previous origin (lag fixed at 1, ruling q8); a warm-up origin that is trained only; new check G28 (re-hashes the older model's source and checks it comes from the previous origin); the independent re-checker covers the arm.
- `agents/walk_forward_gate.py`: passes `--retrain-arms fresh_vs_stale` only for case R; refuses `RETRAIN_ARMS_REFUSED` if the base arguments already name the flag; cadence tied to block length (ruling d2) or `CADENCE_MISMATCH`; `ArmsMismatch` if the driver did not run the arm.
- New `scripts/diagnostics/wf_arm_pools.py` (`distinct-count`; `calibration-pools` with a required `--per-block-pool`, refuses the reserved dataset) and self-test `scripts/diagnostics/e2e_wf_retrain_selftest.py`.
- `configs/walk_forward_gate.json` still `"apply": "off"`.
- Tests as the agent reports them: new self-test 25/25; walk-forward self-test W 108/108, G 86/86; two new test files 7 and 8 passed; gate blind suite 226 passed; mutants gate 10/10, driver 7/7 quick and 6/6 full. One other gate test (`attack2_item7 test_X3_2`) fails on main `336063b` too. Gate suites need `--basetemp` inside the worktree.
- **Process limit broken:** peak about 11 test processes against a limit of 8, about 12:24 to 12:50.
- Not built: the three run-sheet answers (his), the calibration record and config values, the card measurement and rehearsal (need GPU).
- Next: attack agent, then Beta before commit (it touches the gate's declare and run path and the gate-result format).

**s287a, one-dataset after Beta R1. Finished 13:53.** Worktree `*s287a/docs/drafts/one_dataset_b2_20261210/`: `READY_s287a.md`, `package_s287a.diff` (sha256 `8c37f8ce60d6f6ddde6db43cba1b450c93f76327a1c44b35445e56af1df85029`, applies to `f1fb8ca`, seven files), `SHA256SUMS_s287a`. Reply draft `docs/exchange/to_beta/X-ONE-DATASET_R2_ALPHA_REPLY_history_builder_and_step3_guard.md` (116 lines, sha starts `280a19dbdc25897d2082`), gap "LEAD: attack result".
- Every Beta claim CONFIRMED on the agent's own fixtures: Q9, Q10, Q7 (exit by fixture, halt path by reading), the Chapter 13 false success (`chapter_13_triggers.py:715-725`), Finding 3 (both halves), Q5, Q3, Q1. Q9, Q7, Finding 3's freshness skip and Q3 behave the same on clean main.
- Fixed in `run_step3_full_scoring.sh` (sha starts `2fa9b452`): Q9 (this run's results folder is the one that is new or whose manifest was written since; exactly one, otherwise exit 1 and nothing merged; "newest by date" is gone; closes B5); Q10 (the shell's record is never `true`; the merge writes what its own read found, and the step passes only after that write); Q6 (advice texts; longest "What to do" ends at character 566 of WATCHER's 600); Q5 (new value `ready_gone`, still refused); Q8 (new gate; the late-merge gate checks four cases); a refused start now removes an earlier `survivors_with_scores.json` (a dry run keeps it).
- Tests as the agent reports them: guard 131, builder 60, s50c 8, item4b 34/34 gates and 32/32 mutants, routes 7, differences 63, s268a attacks 45; s247a pinned 9 passed 5 failed (the same five names fail before this round).
- **Proposed separate packages, not made:** P-Q7 (HIGH, hand-landed: WATCHER exits non-zero after a failed step; Chapter 13 counts only finished runs; `agents/watcher_agent.py`, `chapter_13_triggers.py`, about 15 lines); P-F3 (HIGH, hand-landed: Step 3 is skipped as fresh only when the recorded history hashes match the run's; about 25 lines); P-Q3 (a run-specific job file, hashed at generation and after the jobs; not hand-landed). Q1 belongs to piece R2. The Chapter 13 half of P-Q7 is already on the B109 switch-on list.
- Deviations it reports: three text replacements by script; Q7's halt path checked by reading only; real rigs not tested.

**s285a, B123 fix round 5. Ended 14:32 with status FAILED (turn limit); no result text in its report.** Worktree `*s285a`: six changed or new code and test files (`agents/contexts/window_optimizer_context.py`, `window_optimizer.py`, `window_optimizer_bayesian.py`, `window_optimizer_integration_final.py`, `tests/test_step1_random_screen.py`, `tests/test_step1_b123_published_trial_config.py`), `docs/drafts/step1_b123_20261210/READY_s285a.md` (read in full), `package_s285a.diff`, `proof_s285a.sh`, `mutants_s285a.py`, `count_unavailable_s285a.py`, `evidence_s285a/`; reply draft `docs/exchange/to_beta/X-B123-SETTINGS_R2_ALPHA_REPLY_step1_published_trial_settings.md` (sha starts `ee6bb6d184454d95`, three "LEAD" places).
- **READY_s285a.md has six unfilled places** (build-file line, mutants, random screen, peak process count, the file hash list, the reply's hash). The proof it started finished at 14:50; `evidence_s285a/summary.txt` (read in full) gives: build file 465 passed, 5 xfailed; stage 1 46/46 gates, 45/45 mutants, sentinel PASS; random screen 24/24 gates, sentinel PASS (7 processes at one look); the mutant line shows M28 and M29 caught (the full mutant tally is in the evidence folder, not read). The summary's lines for `attack_s251a_holds`, `adapted_s251a_holds`, `real_studies` and `count_unavailable_new` are empty; READY gives 37 failed 23 passed for the s251a holds.
- **The count Michael asked for:** 28 published-trial entries of current generations across 27 repo roots on VM101 (main tree + 26 run clones); 28 of 28 read "unavailable"; 0 have a settings file or a checkpoint id; the removed lookup would have answered 0. Also 462 stored trials with a result in 194 studies: none has a run record. Reason: B123 has not landed, so nothing has ever written a settings file or run record. Not counted: rig hosts, SER8, other worktrees.
- What it did: removed the no-file study lookup and every way to choose a trial by window, seed range, counts, score or time (identity only: sealed record, checkpoint run id, row number); the run record now seals the trial's own totals (fixes the wrong count, s273a B1); `--config-file` window fields checked before any coordinator and main's recorded thresholds replayed (s273a D1, D4). 12 lookup-only tests removed, 10 restated, 13 new.
- Limits it states: L-A no file and no digest reads "unavailable" for good; L-B two runs under one checkpoint id where the rows' own trial has no run record: the other run's trial at that row number is taken (5 strict xfail cases); L-D main's Step 1 file has no digest, so an edited recorded threshold is replayed; L-E one unreadable study or damaged run record blocks every checkpoint lookup; L-F a finished record without sealed totals reads "unavailable"; L5, L6 (forged record and sha256) still reachable on the checkpoint path.
- Attack files adapted (only the removed field taken out): the remaining reds are named in READY as stated limits or over-refusal. The 20 red "s273a holds" and 37 red "s251a holds" expect `study` after a lost file, which the 12:11 ruling removed.
- Lead's view: usable as the round's build, but treat it as unfinished paperwork: fill the six places from the evidence folder, recompute hashes, then the one short attack. L-B is the point most worth the attack's time (it publishes another run's settings without a warning).

---

# Part B. What happened, in order

## B1. 2026-12-10, 09:35 to 12:21 (base, addenda 1 to 10)

- Start: main `1d6e2f1`; lanes set up from the owner's rulings of 07:12 to 09:23. Fact-file copies checked; s191a's six WATCHER answers (N = 3, cooldown 3 graded draws, default `person`); s193c's gate-retrain run sheet (U1b missing; 559 hits in 5,026 at k = 100 is a figure from that sheet, not a new measurement); per-swap check design s194a; U-34 note s195a; scraper R2 material s195b; console O2 acceptance s196b (6 met, 2 not built, 1 needs SER8).
- Landed: `da96766` (master list), then `a31807b` (X-B94-COMPARE R1) and `da5c833` (row B132).
- **Beta X-B94-COMPARE R1** (11:02 to 11:08): LIVE Q4 (per-child rollback leaves a mismatched pair), LIVE Q6 (ENOSPC loses the per-family failure record), THEORETICAL Q8, Finding 1 (request missed the owner's 10:50 ruling: lead error).
- One-dataset: plan s199a (pieces R1 to R6); s203b proved the gap on main end to end (Step 3 given other histories still read the working folder's files, exit 0, "VALIDATION PASSED"; `run_step3_full_scoring.sh:143-147`, `generate_step3_scoring_jobs.py:240-241`) and wrote 132 independent tests.
- B109 fix round 4 built (s204a, after s201a built nothing); B123 round 4 built (s205a) after attack 4 (s198a).
- **About 11:52: every agent stopped on the subscription spend limit.** Owner 12:21 "Hold the agents."

## B2. 12-10, 13:43 to 19:12 (addenda 11 to 22)

- Owner answers 13:43 (one-dataset 1 to 3, scraper 4 to 6), 13:56 ("fix first" on B94; five relaunch jobs). Landed `3f1d274` (master list). 18:05 "Subscription has reset. Proceed".
- Correction: s206a (B94 fixes for Beta Q4, Q6) had finished; the lead's liveness check was wrong.
- Scraper: REV7 with owner answers (s213a, s215a); **Beta X-6P2-SCRAPER R2** (18:34 to 18:42): eight LIVE design gaps, two "needs evidence", Finding 1 (B129 ruling missing from the request). s217a verified each claim (most confirmed, some wider; N1 to N5 new; landed-code fault: a damaged ledger line or lost receipts file lets K3 release with `ERROR_MISSING`, `stage_release.py:385-394`, now row B133). Owner 18:59 answers; REV8 in one pass (s218a).
- B109: fifth attack s211a (ready for Beta switch-off; switch-on breaks), fix round 5 s216a (`--take-over-window`), owner 18:52 cooldown B129 only.
- B123: fifth attack s212a ready; last small round s219a (UTC offset per trial record).
- A landing refused because an agent's Step 3 test was running; rule recorded.
- Owner 19:12: relay order B94, B123, B109, scraper last round; standing go for those four that night (sending only).

## B3. 12-10, 19:20 to 23:58 (addenda 23 to 38)

- Landed `9ff6ef1` (X-6P2-SCRAPER R2), `a1f7597` (row B133).
- One-dataset R1 + R3 built (s209a): guard before the preload, exit 3, no ssh/scp/job; verify requires the run's dataset hash; behaviour change: `--loop-histories pinned` with step2-apply off stops at Step 3 until R4 is built.
- **Beta X-B109-LIMITS R1** (19:40 to 19:51): "No LIVE objection to landing the reviewed bytes with `mode: "off"`"; five THEORETICAL switch-on items deferred; findings 2 to 4 for activation. Landed `513224a` (exchange).
- **20:03 VM101 ran out of memory** (three test-heavy agents, one told to use every core; desktop session, Chrome, tmux and three agents died). Memory rule written; 16 GB swap added; Michael rebooted VM101 about 22:22. During the outage the lead worked from the SER8 browser over `ssh zeus`.
- REV8 checked (s223a: 11 must-fix), corrected (s226a), confirmed (s233a).
- **Beta X-B123-SETTINGS R1** (22:29 to 22:39): FOUR LIVE (Q2 upgrade case publishes another study's settings; Q4 an attribute write failure aborts a serial run; Q5 partial pre-dedup sum reported as total; Q7 the standalone `--config-file` reader), plus findings. Landed `345da3d`.
- **Beta X-B94-COMPARE R2** (23:30): R1 objections resolved; ONE LIVE, Q4: a stop before the per-child rollback leaves the failed child's matching pair canonical, and WATCHER's freshness skip can pass it to Step 6.
- Owner 23:31 "I'm going to sleep. You are authorized to send the last round". **Beta X-6P2-SCRAPER R3, the last round** (23:43 to 23:52): seven LIVE (Q3, Q4, Q6, Q7, Q8, Q9, Q10), with "design text I would accept" for each.
- Owner 23:55: yes to verifying and carrying the confirmed claims into REV9; B123 "Never guess past damage."

## B4. 12-11, 00:40 to 07:10, Michael asleep (addenda 39 to 46)

- s238a: six of Beta's seven scraper claims confirmed, Q6 in part. REV9 written (s239a), checked (s242a: 7 must-fix), corrected (s244a; one-word lead edit).
- s237a on B94 Q4: confirmed and wider, **and the fault is on main today** (no injected fault needed: WATCHER killed while a child finishes); limits: the item 6 loop forces its steps so never skips (`agents/watcher_loop.py:1686`), no real occurrence found in logs. Option D recommended (prototype: wrong-family pairs 19,394 of 59,944 stop points down to 0 of 63,021).
- B109 fresh-copy proof (s234a, third try): one test red with the package (`tests/test_why_report_flags.py::test_argv_builders_unchanged`, an allow-list never told about B109's lines); fixed in that test file only (s241a), outside Beta's reviewed bytes.
- B123: fix after Beta (s236a), attack (s240a: breaks against the ruling), fix 2 (s243a), attack (s246a: not ready), fix 3 (s248a), attack 3 (s251a: not ready).
- One-dataset: attack s232a (ready, F1/F2 medium-low), fix s245a, attack s247a (not ready: every normal route uses default names and only warned), fix s249a, last attack s250a (ready; found the left-over-result-file fault on main, later row B137).

## B5. 12-11, 07:05 to 16:15 (addenda 47 to 55 re-read; 56 to 80 from the running summary; after 12:42 from the lead's own work)

- Landed 07:05/07:06: `8e3ddf3` (X-B94-COMPARE R2), `176137a` (X-6P2-SCRAPER R3). Lead error: two exchanges had waited unlanded at once; rule recorded.
- Owner 07:10 (B109 land with the test file; B94 option D; B123 readings; one-dataset relay and default-mode fail), 07:22 (GPU), 07:28 (persistent workers; gate test), 07:38 (progress report for Beta; Beta's Progress Review No. 2 and the No. 3 disposition are project docs `claude/BETA_PROGRESS_REVIEW_2_20261211.md`, `claude/BETA_PROGRESS_REVIEW_3_DISPOSITION_20261211.md`; the report is `claude/PROGRESS_REPORT_FOR_BETA_20261211.md`), 07:43 (console O2; REV9), 07:49 to 07:55 (sources), 07:56 (advisor chat), 08:05 (facts skill), 08:20 (times; budgets; F answers; SER8 code folder).
- **07:33 B109 landed by hand, `6ccc4f3`**, 45 files, switch off: first code landing of the session. Lead error: staged it for `owner_land.py`, which refuses hand-landed files; rule recorded.
- Console: leftover items and copy script (s258a); attacks s263a (6 breaks), s271a (not ready), s279a (ready with a condition); fixes s266a, s275a; fresh-copy proof s281a PASS (nine suites 466; base 449 passed 1 failed); landed `f1fb8ca` 12:23 with the master list; SER8 updated and O2-A checked.
- Master list landings: `336063b` (about 08:49), then with `f1fb8ca`. Rows B134 to B140.
- REV9 chain, documents only: s259a, s260a, s264a, s267a, s270a, s274a, s276a, s286a, s288a (final sha in A2).
- B94: option D built (s253a; fault sweep 51,174 cases all 0; mutants 69/69), attacked (s272a), reply final (s278a; W11 gate 6/6 on package and on main); **Beta R3 12:47 to 12:54: no LIVE objection**; exchange landed `a7e0e8a` 16:11.
- B123: fix 4 (s254a), attack (s273a: NOT ready; every settings break through the study lookup); owner 12:11 dropped the lookup; s285a (A9).
- One-dataset: what-to-do lines and default-mode fail (s255a), attack s268a (not ready, three small points), fix s277a, check s283a (ready after two text fixes), **Beta X-ONE-DATASET R1** (12:23 to 12:40), landed `ec37d21` 12:45; s287a (A9).
- B137 sized (s269a). U-34 design note v2 (s257a). Gate test older-model arm (s284a, A9).
- Owner 12:41 (stop for a new session after the handoff; the copy job), 12:46 (B94 R3 now; copy job first in the new session), 16:11 (landed; read the three reports and add them here).

## B6. Lead errors recorded this session (so the next lead does not repeat them)

1. A liveness check that could never match a running agent (reported a finished agent as dead).
2. Three test-heavy agents at once took VM101 down.
3. "Clear to land" given with two exchanges unlanded, and once without checking for a running Step 3 test.
4. A hand-landed file staged for `owner_land.py`.
5. Times written ahead of the clock, many times.
6. Requests to Beta that omitted governing rulings (six times).
7. A Beta review read before the relay had ended.
8. A staging folder name `owner_land.py` refuses.
9. Wrote that the gate test waited only for the card (it needs U1b and four items built first).
10. Wrote in the first version of this file that all addenda had been re-read for it (56 to 80 had not).
11. Set no check after 13:05, so three finished agents (one failed) sat unread until Michael asked at 16:09.

Nothing in this session measured hit rate. Every result above is a test, an attack, a review or a document.
