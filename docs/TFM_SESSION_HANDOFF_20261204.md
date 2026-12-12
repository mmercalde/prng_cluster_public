# TFM session handoff, 2026-12-04 (written 12:05 PST)

Read this first in the new chat. Then read `CLAUDE.md` and `docs/TODO_CONSOLIDATED.md` sections 0 and 0b on main.
State below was checked on VM101 at 12:02 PST unless marked otherwise. Anything not checked is marked UNVERIFIED.

## 1. Where main stands

Main, origin (private `prng_cluster_project`) and public (`prng_cluster_public`) are all at **`549b73a`**. Tree clean.

Landed today by the owner's hand, in order:

| Commit | What |
|---|---|
| `c755896` | exchange X-RANDOM-SCREEN R1 |
| `406c889` | three inert selfplay pieces: practice-stream library, CD-17 trend record, LL-13 lineage fields (16 files) |
| `7cd4158` | TODO hash fill |
| `104013b` | exchange X-RANDOM-SCREEN R2 (review, request, closing note, ledger) |
| `07e018b` | random sampler through the cheap screen, default off (9 files) |
| `549b73a` | TODO section 0b (73 rows from the two unlanded-work audits), item 7 row corrected, agreed build order, both audit reports, PRIOR_RECORD_LL12_LL14 |

Not a commit, but a repo write done with the owner's yes (11:56): three refs `refs/preserve/s166-66462fb`, `-55262a7`, `-3edfdf9` pin the April s166 warm-start commits so `git gc` cannot drop them.

## 2. The owner's words today (verbatim; all in `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt`, git-ignored)

- 04:02 "# 2 ye #3 yes #4 i agree" (#4 = discovery reads `[0, 4402)` only)
- 06:50 "Go ahead and fix this as well"
- 06:53 "Agreed "one short round 2, and no round 3 whatever Beta says""
- 07:03 "If your recommendation is the effective and efficient way to get those functions working then I agree. I want to make 100% certain NOTHING gets ommitted like self play previously.NOTHING!!!"
- 09:36 "Yes" (to preparing the two landings)
- 11:56 "Yes pin them. Regarding the first run is both Bayesian -you coded both though"
- 11:58 "I meant to write both Bayesian and random as both were coded. But we can run anyway you want."

NOT yet appended to the ruling file (append them first thing):
- 07:57, of the audit: "what can be saved and what can be used in out current work-i would think allo if it"
- 11:01 "Lets do what needs to be done to run the self play trial"
- 11:49 "Please reread this chat. You discovered a weeks worth of work which you forgot about because you placed them on branches of main..then you tasked agents to audit this????"
- 11:51 "We are almost finished with self play-other than those agents"
- 12:01 "We need a new chat as this one is getting large..I don't want to miss anything when we start the new chat"

## 3. The owner's standing complaint, and what it means for how to work

Over the week of 11-23, on Claude's recommendation, finished work went onto branches and into scratch folders and was then forgotten. Today's landing `549b73a` put a LIST of that work on main. It did not put the WORK on main. The owner pointed out at 11:49 that Claude then handed the audit to agents instead of doing it.

Rules that follow, in force:
- Do not answer a question about lost work with a table and "did you want something done". Put the work on main.
- Reports and drafts that agents write must land the same day. An agent folder is not a home.
- No worktree, branch or scratch folder is deleted until its row in section 0b is closed, and then only with the owner's yes. (This is the lead's rule, made to carry out the 07:03 words.)
- Check things yourself where it matters. Say plainly what you did not check.

## 4. Selfplay: status and the path to the first screen trial

Owner 11:51: selfplay is first; the branch work runs beside it.

### On main, all off or observe-only
Practice-stream library, CD-17 trend record, LL-13 lineage fields (`406c889`); random sampler through the cheap screen (`07e018b`). LL-12 (hit validator) and LL-14 (proposer) are only on `origin/selfplay-nn` (`1338194`) and need rework; the prior record and a 17-step outline are on main at `docs/drafts/item6_v1/PRIOR_RECORD_LL12_LL14_20261204.md`.

### Discovery boundary refusal: BUILT, UNLANDED, fix pass 2 running
Candidate folder: `~/tfm_worktrees/s95a` (clone of `549b73a`, uncommitted). Files: `utils/discovery_boundary.py` (new), `configs/discovery_boundary.json` (new; **git-ignored by `*.json`, needs `git add -f` or the landing tool's equivalent, otherwise every screen run is refused**), `scripts/make_discovery_prefix.py` (new), `window_optimizer_integration_final.py` (one guarded block near `:3786`), `tests/test_discovery_boundary.py` (new), `tests/test_step1_random_screen.py` (fixture), READY `docs/drafts/item6_v1/READY_S95A_DISCOVERY_BOUNDARY_20261204.md`.

History:
1. s95a build: refusal in the screen path; 17/17 gates. Left unbound: the post-search train/holdout copy of the full history, the full-file parse.
2. s95c fix pass 1 (lead decision): discovery is given a **prefix file** of rows `[0, 4402)` and the code refuses any history with more rows. Settings schema v2 names the prefix (sha256 `a682d322...77d6`, 4402 rows; row 4401 = 2007-06-12 midday; first row outside = 2007-06-13 evening). Study tag carries dataset and boundary sha256. 21/21 gates, 47/47 mutants; `test_step1_screen` 16/16, `test_step1_random_screen` 23/23. File hashes after pass 1 are in the READY.
3. s95x attack (one round, done 12:02; folder `~/tfm_worktrees/s95x`, report `docs/drafts/item6_v1/ATTACK_s95x_DISCOVERY_BOUNDARY_20261204.md`, probe `tests/attack_s95x/probe_s95x.py`):
   - **BREAK, LIVE:** the env seam `TFM_DISCOVERY_BOUNDARY_EXTRA` can widen the boundary (one exported variable plus a hand-written JSON file; a one-byte-changed full history or a relabelled 4402-row file passes).
   - BREAK, THEORETICAL: `build_screen_plan` hashes one read and parses another (the worker's per-trial hash still refuses a swapped file).
   - BREAK, THEORETICAL: a resumed study whose trials were all PRUNED passes both study checks.
   - BREAK, THEORETICAL: the prefix tool can write inside the repo with a name git does not ignore.
   - Record gap: the saved `optimal_window_config.json` carries no boundary record.
   - HELD: same bytes twice, never overwrites, non-screen runs unchanged, n_parallel and other routes refused before the boundary, no draw value printed.
4. **s95e fix pass 2: RUNNING** (launched 12:02, agent id `20261204-120242-s95e-boundary-fix2`, in `~/tfm_worktrees/s95a`). Brief `~/tfm_worktrees/_briefs/s95e.txt`: remove the env seam entirely, fix the other four, turn every break probe into a gate. No second attack (owner rule: one attack round per fix).

Next for the boundary: read fix pass 2 in the READY; check the three suites' counts; **Beta before commit** (Step 1 launch path) through `scripts/beta_relay.py`, lead suggests one round, thread name suggestion `X-DISCOVERY-BOUNDARY`; build a landing folder (`land-s95`) on current main with a TODO edit (discovery boundary row at `:98`, B25 note); owner lands. NOT ASKED YET: the owner's yes to send it to Beta.

### The trial itself
Decided (owner 11:58, lead decision under "we can run anyway you want"): **trial 1 = Bayesian arm first, then the random control arm.** A survivor-count Bayesian arm is an optional later third arm.

Draft runbook and readiness check (UNLANDED, in `~/tfm_worktrees/s95b/docs/drafts/item6_v1/`): `CHECK_SCREEN_TRIAL_READINESS_20261204.md`, `RUNBOOK_SCREEN_TRIAL_1_DRAFT_20261204.md`, `screen_cfg_trial1_DRAFT.json`. Key facts from them:
- Hardware: VM101's 3080 Ti alone (`--execution-set-nodes localhost --worker-pool-size 1`). No rig, no rig PSU. A full direct run of this form is not on record (UNVERIFIED).
- **U-34 shapes it:** the miner worker exits after every trial, so one process cannot sieve a second window. Bayesian arm = 30 one-trial launches resuming one study. Random arm = 30 one-trial studies, seeds 1001-1030 (a random study is never resumed).
- Settings proposed: pool size 20, 600-draw selection block, `selection_gap` 1, both sessions graded, `selection_end_max` 3808, `[3808, 4402)` held back as the confirmation block, `max_seeds` 2^26, both skip modes, `--trse-context ''`.
- Time: about 1-2 hours per arm (estimate; launch 1 of each arm is a one-window smoke test that measures it).
- 18 UNVERIFIED points, including whether the screen receives survivor records from a live sieve (TODO-SCREEN-5).
- What it measures: each window's own top-20 pool hits on its selection block against k/1000. Development data. Not a counted result, not a measurement of the loop.
- The runbook's P03 prefix step should be replaced by `scripts/make_discovery_prefix.py` once the boundary lands (same bytes, same sha256).
- The survivor-volume cap (50,000 per phase) cannot gate sampled trials; needs the owner's one-off for this development trial.

**Open with the owner (asked twice, not answered):** does the screen trial go before run 1? It uses only the Zeus card, which run 1 also uses, so they cannot overlap. Lead recommends yes. Also needed before launch: the owner's GPU go (per arm), and his word on the cap one-off.

### U-34 (worker exits after every trial)
Prior record written, UNLANDED: `~/tfm_worktrees/s95d/docs/drafts/item6_v1/PRIOR_RECORD_U34_MULTI_TRIAL_20261204.md`. Findings: **no to-do row covers U-34**; no recorded miner run ever completed a second trial in one process (all 27 rig runs used `--trials 1`); the Phase-7 soak and the B32 plan as written would fail at trial 2. Options (a) backend starts its local worker per trial, (b) worker survives and waits, (c) one coordinator per study, (d) outer driver chaining one-trial launches. All Beta-before-commit. The agent reports a recorded owner constraint (Part B section 7) that worker lifecycle belongs in the backend, so (d) as a lasting fix would change a ruling; the owner's own words behind that are UNVERIFIED. Bring the options to the owner after the trial is ready.

## 5. Unlanded work: the audit, and what is still to do

On main: section 0b of the TODO (73 rows: A1-A21 built code and accepted text not on main, B1-B36 open items only in branch documents, C1-C16 evidence only in scratch) and the two first-pass audit reports.

### Branch facts, measured by the lead at 11:50 (not an agent)
None of the branches is merged into main. Files each branch changed, compared with main:

| Branch | Files | Identical on main | Different | Not on main |
|---|---|---|---|---|
| `step2-repair` (`930fa8b`) | 48 | 1 | 11 | 36 |
| `s173_pre_split_backup` (`23919ad`, local only) | 57 | 25 | 2 | 30 |
| `selfplay-nn` (`1338194`) | 15 | 0 | 9 | 6 |
| `ch14-learn` (`7368f34`) | 17 | 3 | 8 | 6 |
| `pwc-offset` (`9809d7e`) | 69 | 59 | 8 | 2 |
| `practice-streams` (`f2c3b1e`) | 4 | 0 | 3 | 1 |
| `pm-record` (`6a09251`) | 1 | 0 | 0 | 1 |
| `public/claude/project-status-review-r222oc` (`2d3e5ce`) | 1 | 0 | 0 | 1 |
| `e2e-map` (`953bcf4`) | 25 | 12 | 13 | 0 |
| `anchor-brief2` (`280fdfd`) | 24 | 15 | 9 | 0 |
| `ch14-diag` (`1ba3d6f`) | 16 | 8 | 8 | 0 |
| `e2e-grader` (`d52e84b`) | 24 | 17 | 7 | 0 |
| `e2e-vote` (`3c1f23f`) | 10 | 6 | 4 | 0 |
| `s172-bp-r3-review` (`3088d90`) | 4 | 2 | 2 | 0 |

**83 files exist on a branch and nowhere on main at that path. 84 differ, and all 84 were changed on both sides, so each must be read.** The file-by-file list is at `~/tfm_worktrees/_read/s91/branches.txt` (ABSENT / DIFF lines per branch). The item 7 Lane 1 gate is on no branch: it is in six scratch folders (row A1).

### The plan for the audit (told to the owner at 12:00)
1. Finish the search (second pass, below; then SER8 via its web terminal and the project documents by the lead; rigs and Zeus host when powered).
2. Back up the only copies (waits on the size and the owner's word on where).
3. Land what can land unchanged: documents and new files that touch nothing else (most of the 83, plus scratch-only reports).
4. Read the 84 differing files, branch by branch, by the lead.
5. Port code that no longer fits main, each with tests, in the agreed order (selfplay LL-12/LL-14, Step 2 pieces, item 7 gate).
6. Delete a branch or folder only when its rows are closed and the owner says yes.

### Second audit pass
- **Git objects: DONE**, UNLANDED: `~/tfm_worktrees/s96a/docs/drafts/item6_v1/AUDIT_PASS2_GIT_OBJECTS_20261204.md` plus `audit_pass2_git_objects/` TSVs. All 52 unreachable commits compared: 28 held only by old reflogs, 24 are 12 dropped stashes; none holds text missing from main except the three s166 commits (now pinned; main lacks the `55262a7` step that turns a stored session list into an Optuna index). NEW, no row: dangling blob `6aa35ac`, 714 MB, Step 3 output of 2025-12-12 (406,211 rows, 58,572 with errors), no other copy, still droppable by gc (not pinned; not asked). Remotes match local refs. B36: the `TFM_RIG_PROFILE=config` plus set-id refusal is on main; the rest of B36 unchecked.
- **Files and folders: RUNNING** at 12:02 (agent `20261204-111204-s96b-fspass2`, folder `~/tfm_worktrees/s96b`, report will be `docs/drafts/item6_v1/AUDIT_PASS2_FILES_20261204.md`). It will give the only-copy list, sizes and a backup list.
- Not reachable by either: SER8, the Zeus host, the rigs, `.127`, external project documents, PIECE-MATCHER content.

### Backup: NOT DONE, owner's word needed
The only copies sit on `/mnt/scratch` (`/dev/sdb`), which was **93% full, 28 GB free of 388 GB** at 12:02 and falling as agents make clones. Home disk `/` has about 406 GB free. Lead proposed: copy to the VM101 home disk first, then a second copy to SER8. The owner asked "Explain" and got an explanation; he has not yet said where the copy should go. Keep new clones small until this is settled; delete nothing.

### Beta's forwarded note (11:11)
Beta: the audits are recorded on main but that is not a backup; unsearched places remain; "The instruction that nothing gets omitted remains an unfinished audit objective." Accepted; the second pass above is the response.

## 6. One documents landing owed today (offered at 12:00, owner has not yet said yes)

Prepare `land-s96` on current main, documents only, with a TODO edit that passes `scripts/todo_landing_check.py`:
- `AUDIT_PASS2_GIT_OBJECTS_20261204.md` (+ TSV folder) and `AUDIT_PASS2_FILES_20261204.md` when done
- `PRIOR_RECORD_U34_MULTI_TRIAL_20261204.md`
- `CHECK_SCREEN_TRIAL_READINESS_20261204.md`, `RUNBOOK_SCREEN_TRIAL_1_DRAFT_20261204.md` (update for the 11:58 answer), `screen_cfg_trial1_DRAFT.json` (git-ignored: needs force-add or a `.txt` copy)
- TODO: new rows for U-34, the s166 commits (pinned), blob `6aa35ac`; row C16 updated (what is searched, what is not); trial-1 form recorded with the 11:58 words; the order question left open.
The boundary code and its row land separately, after Beta.

## 7. Agents today

Running at 12:02: `s95e-boundary-fix2` (build, `~/tfm_worktrees/s95a`), `s96b-fspass2` (readonly, `~/tfm_worktrees/s96b`). Check with `api-agent status`; read results with `api-agent result <id>`.
A scheduled check-in for this old chat fires at 12:18 PST; it does not reach the new chat. Check the agents by hand.

Done since 09:39, would-have-cost at API rates (subscription route, not billed): s94 2.12, s95a 3.77, s95b 6.90, s96a 3.64, s95c 3.51, s95d 2.92, s95x 3.24. With the morning's 48.65 the day stands at about $74.75 plus the two still running. API credits unchanged at $4.00 (last checked this morning; re-check with `api-agent budget`).

Launch form that works (the `--worktree` flag's syntax was not confirmed; `--dir` with a fresh `git clone` of main was used all afternoon):
`api-agent run --name X --kind build|attack|readonly|docs --route subscription --model opus --dir <clone> --prompt-file ~/tfm_worktrees/_briefs/X.txt --max-turns N --cap 5`

## 8. Access notes

- VM101 browser deviceId `337d9ee9-34bf-4c11-b6a3-c487c96374e1`; terminal `http://127.0.0.1:7681` (hostname `zeus-ubuntu-vm`); reader `http://127.0.0.1:7698/_read/s91/` serves `~/tfm_worktrees/_read/s91/` (open it in a second tab and use get_page_text; a browser_batch must stay on one tab; closing the reader tab and typing in the terminal must be separate calls).
- Briefs live in `~/tfm_worktrees/_briefs/`; write them by quoted heredoc, ASCII only.
- `owner_land.py` classifies a process by `argv[0]`: a running `claude` agent does not block a landing; a running `beta_relay.py`, `watcher_agent.py`, `window_optimizer*.py` or `*coordinator*.py` does.
- A landing folder must be at current main: `git stash; git pull; git stash pop` in the clone, then re-run the landing check.
- Git on VM101 is 2.34.1: `git merge-tree --write-tree` does not exist there.

## 9. Folders that must not be deleted

`~/tfm_worktrees/s95a`, `s95b`, `s95d`, `s95x`, `s96a`, `s96b`, `land-s93`, `land-s94`; `/mnt/scratch/s91`, `/mnt/scratch/s92` (incl. `proof5`, `fix-s90d`, `beta-r2`); `/mnt/scratch/s90p/logs`; everything named in section 0b table C; all of `/mnt/scratch/tfm_worktrees/sub/` and `~/.local/state/api-agents/worktrees/`.

## 10. Order of work for the next chat

1. Append the five owner lines in section 2 to the ruling file.
2. `api-agent status`: read fix pass 2 (s95e) and the files audit (s96b).
3. Boundary: check counts, ask the owner's yes for one Beta round, relay, fix if LIVE, landing folder, owner lands.
4. Ask the owner again, one question: screen trial before run 1? Then finalise the runbook and wait for his GPU go.
5. Prepare the documents landing in section 6 (ask his yes).
6. Bring him the backup size and ask where the copy goes.
7. Branch work beside it: start with the files that land unchanged from `step2-repair` and `ch14-learn`; read the differing files yourself.
8. Still on the list and untouched today: run 1 of Steps 0-6 (waits on his go and the rig PSU; rig-6600b wiring note and the rig-6600 `amdgpu.conf` state are row A15), the rig code sync, the new landing-check rule (row C15), the item 7 Lane 1 forward-port (row A1), the LL-12/LL-14 integration plan (row A3), the U-34 options.
