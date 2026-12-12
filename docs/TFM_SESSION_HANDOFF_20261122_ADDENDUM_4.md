# TFM session handoff 2026-11-22 — addendum 4 (20:40 PST)

Read after the 20261122 handoff and addenda 1–3. **This is the current state. Start the next chat here.**

## 1. Owner direction this evening (most recent last)

- 19:28 "lets get your agents on it" — approved the four-stage plan for wiring Step 2's settings into Steps 3 and 5 (Beta's order: pin the settings file to its run → make Steps 3/5/6 safe for changed feature names → switch settings on, Step 2's NN values as one starting candidate in Step 5 → check Chapter 13 and compare on unseen draws against k/1000).
- 20:26 / 20:35 (verbatim in `~/distributed_prng_analysis/logs/skipsw_session/OWNER_NOTE_step2_v42_terms_20261122.txt`): he wants to know how the unused sieve match data was meant to feed Step 2, and holds that the S107/S108-era decisions to stop using those data points "were probably premature" because the code "was only looking at slivers of the seed space". Lead action: the seven locals and the v4.2 formula note are being RESTORED in `scorer_trial_worker.py`; the v4.3 objective is unchanged (O2 stands); v4.2 vs v4.3 is an open question for when a full-search mixed pool exists.
- **20:37 (verbatim): "this once again points to my earlier discussion about alpha one- we really need to get to the later steps i.e self play and the other learing nn and ml- if those were wired up we could at least get some indication of WHAT we need to extract"**
  - Lead's proposal in reply (NOT yet answered by the owner): reorder the work — get one thin end-to-end path running on real RANGE-MINER survivors (Steps 1→6, pools scored on unseen draws against k/1000, then selfplay) before perfecting individual steps; keep the simple Step 2 repairs (needed for Step 2 to run at all); move the careful Step 2→3/5 wiring behind the first end-to-end baseline; start a third agent on a read-only map of every recorded blocker between run H's survivors and (a) pools scored on unseen draws, (b) a selfplay episode. **Awaiting his yes/no.**
  - Prior record on selfplay NN: `claude/TFM_SELFPLAY_NN_STATUS_20261119.md` (selfplay rejects `neural_net` at `inner_episode_trainer.py:497-501` citing a pre-fix measurement; y-normalization port open since S145; port before removing the guard). AlphaGo note: `claude/NOTE_ALPHAGO_LOOP_FOR_SELFPLAY_20261121.md`.

## 2. v4.2 formula (as it stood in `scorer_trial_worker.py` at HEAD 41ad509, read by the lead in the diff)

mask = k-of-3 residue filter; bc_score = percentile of median(bidirectional_count[mask]) against the pool; ir_score = same for intersection_ratio; bal = 1 − |mean(fwd[mask]) − mean(rev[mask])|; coverage = distinct trial_numbers kept / in sample; tw_weight = clip(temporal_window_size/1000, 0.05, 0.20); size_pen = min(|log(keep/0.10)|, 5); objective = clip(bc_score·(0.75+0.25·bal) + tw_weight·coverage + 0.10·ir_score − 0.30·size_pen, −1, 1). Replaced by v4.3 under TB ruling S107; code comment gives the reason: 79.2% of that pool sat at one bidirectional count, so the median was constant for any large subset. What pool that was (survivors, runs, share of seed space) is being looked up by agent 3 — facts only.

## 3. Agents on VM101 (both Opus, tmux session `tfm`)

| Window | Worktree | Task | State at 20:38 |
|---|---|---|---|
| `inv` (agent 2) | `~/tfm_worktrees/pwc-offset` (at ab2d330, behind main; carries today's drafts) | Design brief, no code: `docs/drafts/step2_wiring_v1/BRIEF_STAGE1_STAGE2.md` (23 KB) | Written 19:36, ends with owner questions W1–W4. **NOT yet read by the lead.** Its own suggested next prompt (not sent): send the brief to Beta. |
| `s2a` (agent 3) | `~/tfm_worktrees/step2-repair` (branch `step2-repair` from main 41ad509) | Step 2 repairs C2 then C1 | C2 done and read by the lead (below). C1 written 20:18: `run_scorer_meta_optimizer.sh` modified, `docs/drafts/step2_repair_v1/READY_C1.md`, draft Beta request `docs/exchange/to_beta/X-STEP2-REPAIR_R1_A…c1_c2.md` — **NOT yet read by the lead, not sent.** Now applying the 20:35 restore and the S107 pool lookup. |

**C2 (worker correctness), read line by line by the lead:** one file, `scorer_trial_worker.py`. F5/N1 fix (`sm_arr` assigned in the not-sampled branch; rows ≤ sample_size now score instead of raising); F14 fix (`load_survivors(..., allow_fallback=False)`, ValueError unless format is `npz`); docstrings corrected to v4.3. Parity on run H's NPZ, 100 seeded trials before/after: objectives bit-equal 100/100, masks byte-equal 100/100, 84 scored / 16 at −1.0 / 0 raised, best trial 78 at 0.199999999; comparator negative control caught a doctored objective and mask. `tests/test_step2_worker_c2.py`: 10/10 gates, 7/7 mutants killed. As first written C2 also removed seven unused locals (`LAMBDA_SIZE`, `IR_WEIGHT`, `tw_size`, `bc_arr`, `ir_arr`, `fwd_arr`, `rev_arr`) and the v4.2 docstring — **being restored on the owner's word**; parity and tests must be re-run after the restore. No search-space parameter was ever removed.

Lead's instructions to agent 3: C2 and C1 go to Beta in ONE round; agent 3 owns its copy of the harness self-test (check C changed to exercise the raised counter another way). Nothing committed anywhere.

## 4. To do next, in order

1. Get the owner's answer on the end-to-end reorder and the third (read-only) agent.
2. Read READY_C2 (after restore), READY_C1, the C1 diff and the draft Beta request in full; then ask the owner yes/no to send the one combined Beta round.
3. Read the Stage 1/2 brief in full; bring W1–W4 one at a time — or park it behind the end-to-end run if he approves the reorder.
4. Still open: O3 sample size, O4 untrack `optimal_scorer_config.json`, O5 Step 2 hosts, O6 certification criterion; the 50,000 cap vs the 0.30/0.30 baseline; landing today's paperwork (runs E–H record, LEADS L-8, notes, harness).
5. Rigs are powered off (all three outlets OFF; Zeus ON). Nothing needs them until a Step 3 run.
