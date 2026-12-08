## Prior record

1. Searches: `grep -l -i -E` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
   docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`, `grep -rl` over `docs/exchange/`,
   for `end-step 1`, `form 3a|pins 3a|3a/3b`, `RUN3_RUNBOOK|Run 3 runbook`, `clean.tree|repository_tree_clean`.
2. Found: TODO_CONSOLIDATED.md `:106` (Run 3 decisions, "pins 3a subject to a read-only check", lead's order), `:286-287`
   (B106, B107); `OWNER_RULING_run3_decisions_b109_high_20261207.txt:4-5`; `OWNER_RULING_run3_option_i_20261207.txt:1`;
   three-run runbook §9 `:1501-1539`, §11 `:1598-1625`. Other hits concern Gate 12 / Run 4 / WATCHER generally; none rules R-A.
3. Labels: 12:42 decisions in the runbook — ALREADY RECORDED (ruling `:5`); R-A options — ALREADY RECORDED (s126e §5.3.6,
   readiness #5), still open; pins-3a check — NEW (asked for by the ruling); clean-tree gate at launcher admission — NEW
   detail on a recorded item; page one — NEW (ordering only). Nothing CHANGES A RULING.
4. Not searched: host, rigs/CTs, ser8, private repo, project files outside the repo, chat not in a ruling file.

# S147B report — Run 3 runbook current + pins-3a resume check (2026-12-08, read-only, no code, no GPU, no commit)

**Output:** `docs/drafts/run3_v1/RUN3_RUNBOOK_20261208.md` (copy of the s126e draft, sha256 `81822817…44db`, updated).
Checklist items 4 and 6 of the s146b readiness list: **6 done as a draft in this worktree** (not on main; landing is the
owner's); **4 done by reading** (no test proves it end to end; none run).

## What changed in the runbook
- New top: Prior record, then **page one** — 11 ordered steps from "Step 1 package landed" to "run 3 finished", each with
  O(owner)/L(lead). Anchors moved to main `6b7f2c3`; the cited main files have no diff `d97d26a..6b7f2c3`, so main anchors stand.
- §7 rewritten: all seven s126e open items written in as **decided**, quoting `:4`/`:5` of the 12:42 ruling. Still open:
  R-A, the cap scope for runs 2-3, the pinned values, the range end. §6.1/§6.2/§6.4 updated to match.
- §5.2: every `[NEEDS package]` anchor re-anchored from s124a to s134b (old numbers kept in brackets). Changes since the s126e
  draft: the resume print is now `This run adds: up to N new trial attempt(s)` / `Projected COMPLETE after: at most k+N`
  (`window_optimizer_bayesian.py:1036-1039`); new auto-pick identity check (RISK-3 `:1011-1027`, named resume not affected);
  the resume warns about PENDING checkpoint trials (`:1158-1180`); S8 also refuses non-integer counts (`…integration_final.py:1707-1735`).
- R-22 landed alone (`d6b2e54`, shim + G01 selftest inside it); the Step 1 package lands after the Step 5 rerun (TODO `:106`).
- §5.3.6: options (a)/(b)/(c) with steps, cost and UNVERIFIED parts; not chosen. New fact: run 2's launch in a dirtied tree
  is stopped by the launcher's own clean-tree admission gate (`~/run06r2c_launch_20261206.sh:189-195`) before the GPU gate
  and the fleet, not at Step 1 publication. Run 2c's porcelain re-read today: the same four entries.

## Pins-3a resume check (runbook §5.4)
By reading the s134b code: **run 1 runs the enqueued pinned trial; runs 2 and 3 resume the named study and sample one new
trial each; no refusal found while all seven pins stay in params on every run.**
- Run 1: WATCHER `resume_study=False` (`agents/watcher_agent.py:2615-2622`); fresh `window_opt_<ts>` (`bayesian.py:932`); pin
  enqueued as trial 0 under `if not _resume` (`:1187-1203`); `_trials_to_run = 1` (`:1226`); exact skip pin
  (`…integration_final.py:1974-1990`). Records: search `kind: pinned` (P11, once), chunk_open `study_trials_at_open 0`, `budget_target 1`.
- Runs 2-3: `resume_study=True` (`watcher:2622`); named DB loaded (`bayesian.py:939-941`), `_resume=True` (`:1028`); no enqueue
  (`:1209`); one sampled trial. `skip_delivery_can_sample` (`utils/step1_search_ledger.py:152-160`) is True, so sampling domains
  are checked; live bounds skip_min 0-10, skip_max 10-250 pass (`:163-175`). Records: chunk_open `study_trials_at_open` 1 then 2.
- Refusals a resumed run with pins could hit: none in the normal case. Watch-outs: (1) **dropping the pins on runs 2-3** makes
  the presented config `kind: bounds` → `STEP1_SEARCH_MISMATCH`; (2) the named study must carry the skip-delivery tag
  (`…integration_final.py:1871-1880`; run 1 sets it on its trial); (3) S9 name must equal the bound study (`:1790-1798`).
- Record truth: the search record says `kind: pinned` for all three runs although trials 1-2 are sampled; each trial's real values are in the study DB.
- Tests: `g_sw2_q4_domains`/`g_sw3_resume_rule` (`tests/test_miner_skip_switch.py:908`, `:1158`) cover the can-sample rule only;
  `g2_resume_adds_n` (`tests/test_step1_search_record_stage1.py:632`) covers resume-adds-one **without pins**. No test does
  fresh-pinned then named-resume through `optimize()`; none was run. To check by measurement after run 2: trial 0 = the seven pins, trial 1 sampled (read-only `optuna.load_study`).

## Not done / limits
- No code read beyond the cited ranges; U-38 (which trial Step 1 publishes) still unread. It decides what Steps 2-6 learn under R-A (a).
- Time estimates in page one and §5.3.6 are UNVERIFIED except run 2c's 24 min 34 s and run 2's 30 min pre-check-to-go.
- Nothing committed; the runbook sits in this worktree only.

## Owner questions
1. R-A: (a) runs 1-2 `--end-step 1`, (b) one tree cleaned between runs, or (c) a fresh tree per run with both DBs copied?
2. Does the 12:42 "survivor cap one-off in words" cover the uncapped sampled runs 2-3?
3. Pinned values for 3a: run 2c's (1434/12/midday, 0.30/0.30, its skip pair) or others?
4. Search range end at P11: 3,221,225,472 (three chunks of 2²⁸) or another?
