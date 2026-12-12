# TFM session handoff, 2026-11-26 (Thursday)

Written by Claude (Team Alpha lead) at 19:50 PST at the owner's request. Start at section 0.
This file is in the project documents only. It is NOT in the repo yet: landing it under `docs/` needs Michael's yes.

## 0. Start here next session

1. Clone `mmercalde/prng_cluster_public`. Main should be `a85adb1` on origin and public, tree clean (checked 19:48 PST).
2. Read the owner's words for today before anything else. They are on VM101 only (git-ignored):
   `~/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_next_work_20261126.txt`
   (also `OWNER_GO_run_I_20261126.txt`, `OWNER_RULING_benching_switch_20261126.txt`, `OWNER_RULING_ll78_plan_20261126.txt`).
3. Work the to-do list in section 2, in order, one item at a time. Tell Michael the plan before acting.
4. The rigs were ON at close of session and Michael was using them for his own distributed-LLM tests. TFM has priority, but tell him before TFM needs them. See section 5.

## 1. What landed today (main, both remotes)

| Commit | What |
|---|---|
| `7f28109` | Gemini relay (by the other Claude chat) |
| `b4f95f2`, `32e49f6` | Benching switch package: `benching: off` (a failing model is never skipped; it is flagged for a why-report), why-report flag reader, G-2 fix |
| `087bc36` | WATCHER looks out for why-report flags (9 lines, hand-landed by Michael) |
| `aefdd74` | Test-only fix, benching suite no longer intermittent |
| `95fa8fa` | Exchange record X-6P2-SCRAPER R1 (Beta's review of scraper brief REV5) |
| `ec1d53b` | Exchange record X-LL7-LL8 R1 |
| `43caf0b` | **LL-7**: signed attribution by name; Chapter 13 tiers use the canonical input; positional rows refused. Default (legacy) path unchanged |
| `a85adb1` | **LL-8**: the why-report script `scripts/diagnostics/attribution_cycle.py` (observe-only) and its test |

Proof method used for every landing: fresh clone of main, only the manifest files copied in after a sha256 check, suites one at a time, CPU only. LL-8's first proof FAILED (26/28) and caught a real flaw: a fixed 1e-5 tolerance smaller than float32 rounding on large scores. Fixed (tolerance now scales with score size), then 3 of 3 green on main `43caf0b`.

Not sent or landed: the courtesy closing note to Beta for LL-7/LL-8 (draft saved, section 4), and the closing note for the benching switch.

## 2. To-do list, in the order Michael agreed (16:07 PST, with the 17:16 addition)

1. ~~LL-7 and LL-8~~ **done.**
   1b. **Step 6 refuses a neural net when it cannot find its training scaler**, with a clear message; today it scores unnormalized, silently (`prediction_generator.py:349-366` per Beta X-LL6-BUNDLE R1 Q4; the lead has NOT read those lines). Owner: "lets make production quality code".
2. **Unit W**: WATCHER runs the why-report by itself when a model is flagged. Run LL-8 in a child process (plan §6.3, §6.7). Needs a `why_report_failed` flag state in `why_report_flags.py`. Plan: `~/tfm_worktrees/_staging/ll78/PLAN_LAND_LL7_LL8_20261126.md`.
3. **Selfplay with the neural net** (parked agent work from earlier in the week).
4. **Step 2 repair**: Step 2's tuned settings must reach Steps 3 and 5.
5. **As many tree models at once as fit (Step 5).** Owner: "multiple models- however many fit- we have alot of comoute and should be using all of it"; "we dont have to reinvent the code"; "be sure all cores are used (we may need to allocate more)".
   - First measure tree training on a real survivor set both ways: on the card, and on the processor with all cores. Use the faster; run as many at once as fit.
   - Code read today: `train_single_trial.py:238,343,434` trees on the card, processor fallback `:263,361,449`; `inner_episode_trainer.py:206` selfplay trees on the processor; one trial per card today (`meta_prediction_optimizer_anti_overfit.py:1818-1869`). VM101 has 8 cores assigned (`nproc`).
   - Prior record: `docs/PROPOSAL_PHASE3_CONCURRENT_TRIAL_BATCHING_v1_0.md` (Phase 3B never built), `TODO_MASTER_S114.md`.
6. **Loop wiring**: Steps 1 to 6 as one loop under WATCHER.
7. **Walk-forward comparison** `01_sieve_on` vs `00_base` (VM101 card, about 9 h per variant; needs Michael's go).
8. **Practice streams** (waiting on Michael's answers to Q2 to Q5; bring them one at a time).

Separate track, **scraper (6-P2)**: design only, no code. Brief REV6 is staged at `~/tfm_worktrees/_staging/scraper_check/rev6/`. It must be corrected before any build: REV6 still says draws before 1998 stay out, which the owner overruled (section 3).

Small items: closing notes to Beta (benching; LL-7/LL-8); `cluster_notify.sh` always exits 0, so Telegram delivery cannot be confirmed; add lead L-11 to `docs/LEADS.md` (section 6); pointer-swap provenance fix in `miner/dataset_authority.py` (Beta finding, must land before the first dataset publication); the LL-7 test still uses a fixed 1e-5 tolerance (`tests/test_ll7_signed_attribution.py:47,271`); clean-up (82 git worktrees, finished agent folders, proof clones).

## 3. Owner rulings today (his words are in the ruling file; this is the short form)

- **Benching**: default off. A failing model is never skipped; it is flagged and explained.
- **Autonomy is the end goal**: WATCHER automation is a named step in every plan.
- **Dataset release rule: option C.** Each new draw is graded against sealed pools first, then released after a fixed delay. The backlog since 2026-02-26 midday is development data and may be released once the scraper is built and checked. A counted test starts later from a date he picks. Nothing is published without his yes.
- **All draws from 1992-04-13 onward go into the dataset.** No draw-method tag, no source-count tag ("adding a tag … is adding unnecessary work").
- **Run I**: go given 14:47.
- **Order of work**: as in section 2.
- **Rigs**: TFM takes priority; he uses them for his own tests otherwise; "let me know when we need them".
- **Records**: the ruling file plus the end-of-day handoff is the workflow, "as long as its not lost".

How he wants to be worked with (said today): one thing at a time, in order; no what-ifs told as if they had happened ("we humans think very linearly"); do not bring up hit rate while the pipeline is at Step 1 and the loop is not running; no negative framing of good results; do not over-test (90 repeats and 30 suite runs to confirm a deterministic fault was called out: measure first with about 3 runs, repeat more only if it varies, then a small fixed confirmation). The one fresh-copy run before landing stays.

## 4. Where things are on VM101 (one disk; nothing here is in the repo)

| What | Path |
|---|---|
| Owner rulings (verbatim) | `~/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_*_20261126.txt`, `OWNER_GO_run_I_20261126.txt` |
| Run I evidence | `~/distributed_prng_analysis/logs/skipsw_session/` (`run_runi/`, `bundle_runi/`, `receipt_runi.json`, `compare_runi_vs_thr3030.txt`, `shared_seed_runi_vs_h.txt`, `OWNER_OVERRIDE_runI_cap.txt`); run tree `~/skipsw_run_i` (worktree at `95fa8fa`), staging `~/skipsw_staging_i` |
| LL-7/LL-8 notes, manifests as landed, closing-note draft | `~/tfm_worktrees/_staging/ll78/landed_20261126/` |
| Agent reports, diffs, Beta review copies | `~/tfm_worktrees/_review/agents_20261126/` |
| Proof clones and logs | `~/tfm_worktrees/_proof/` (`ll78_95fa8fa`, `ll8_43caf0b`, `*_logs`) |
| Scraper: briefs REV5, REV6, plan, deep history master file | `~/tfm_worktrees/_staging/scraper_check/` (files holding unseen draws are named `CONTAINS_UNSEEN`; a few raw 2026 pages from the morning lack the marker) |
| Agent prompts and launch logs | `~/tfm_inbox/prompts_20261126/` |
| Landing inboxes | `~/tfm_inbox/ll7_land_20261126/`, `ll8_land_20261126/` |

Unseen-draw rule still applies: never print or repeat any draw value after 2026-02-26 midday.

## 5. Rigs and run I

- **Run I ran clean on main `95fa8fa`** (launched 14:54): anchor 6695, 12 midday draws 2021-03-05..16, seeds [2^31, 2^31+2^28). Credited, certified, published 12,155 survivors. Per-pass survivor rows: 1, 2, 2,369,506, 596,382. All 16 stripes done; 0 fault lines in worker logs and in netconsole; all cards present after; main and live data unchanged. Cap one-off (owner, 2026-11-24 10:04) used and recorded.
- Run H (anchor 25) for comparison: 12,156 survivors. Inputs differ only in the offset and the commit.
- **Rig state at close**: all three rigs ON, in Proxmox, container 100 running with no workers, `rig-power-telemetry.service` stopped, netconsole armed (does not survive a reboot). Michael is running his own tests on them. Shutting down is a clean `poweroff` first, then the outlets (`~/tuya-config/rigpower.py off <rig>`), only when he asks.
- The next miner run would be the second since this boot. Leads L-6/L-7 record that earlier faults came on the second run after a host boot.
- My terminal shell had `CUDA_VISIBLE_DEVICES=""` exported from the morning's CPU proofs; it hid VM101's card from the volume gate until unset. Do CPU-only exports inside scripts, never in the interactive shell.

## 6. Open lead (deferred by the owner, 15:14)

**L-11 (to be added to `docs/LEADS.md`)**: seed 2153553917 is in the final survivor set of both run H (window in early 2000) and run I (March 2021), score 0.3333 forward and reverse in both. Run H seeds within 1/10/100/1000 of a run I seed: 3/20/121/1052. Follow-ups NOT run: this seed against every window; the same on ordinary survivors as controls. Status: DEFERRED-BY-OPERATOR ("lets not get too far sidetracked and build another test just yet- not for one seed").

## 7. Credits

api-agent today: $68.53 spent, $146.47 available, nothing running (19:48 PST). All agents were Opus. Rule from 11:59: Opus for every agent; build agents run only their own tests; the lead does the one fresh-copy proof; at about $20 left, tell Michael and move agent jobs to Opus sessions on the subscription.
