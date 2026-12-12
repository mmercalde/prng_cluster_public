# TFM session handoff 2026-11-22 — addendum 2 (16:47 PST)

Read after `claude/TFM_SESSION_HANDOFF_20261122.md` and `claude/TFM_SESSION_HANDOFF_20261122_ADDENDUM.md`.

**Start of next chat: read the Step 2 repair plan in full, then bring the owner its decisions one at a time.**

## 1. Owner statements this afternoon (binding)

- 16:39: "im not sure where or when it was decided to drop the constant survivors but i do know thatt i would have NEVER approved anything that drops them- if you are baing your coding decisions on these test runs i.e what to include or what to remove then STOP now-"
- 16:42: "nothing was changed and these tests are using what data is availabe from them- thats ok- when we run the full searches -trust me there WILL be BOTH constant and variable skip survivors."

What this means for the work:
- **Nothing drops constant-skip survivors, and nothing may.** The constant phases ran in full in every run today (run H coverage certified `modes={constant,variable}`); run H's file has no constant rows only because none passed both directions on that slice (phase 1 = 1, phase 2 = 2, both = 0, skip [0,16], one trial, 1/16 of the seed space).
- **No include/remove/redesign decision may be based on today's test runs.** They are measurements on a small sample. Observations about Step 2's objective on run H describe that one file; they are not a reason to change Step 2 or Step 1.
- Not checked, not changed: `utils/run_finalizer.py` `_select_l2_winners` keeps one row per seed, so a seed passing in both modes keeps one `skip_mode`. Which mode wins was not looked up.

## 2. Step 2 diagnostic harness (new files only, uncommitted, in `~/tfm_worktrees/pwc-offset`)

- `scripts/diagnostics/step2_diagnostic_harness.py` (372 lines) and `step2_diagnostic_harness_selftest.py` (199 lines); write-up `docs/drafts/DRAFT_STEP2_DIAGNOSTIC_HARNESS_20261122.md`. Lead read the write-up and the harness code.
- It runs the existing `scorer_trial_worker.load_data` / `run_trial` (v4.3 objective) with `generate_scorer_jobs.define_search_space` in-process, reads the NPZ by path, writes only into a new `--out-dir`, blocks GPU imports, sockets and subprocesses, refuses output under `~/distributed_prng_analysis`, `/dev/shm/prng` or any `scorer_trial_results`. Six worker processes by default (owner 16:00: multi-core), one process per trial, results independent of worker count. NON-CERTIFYING: nothing it writes may feed Step 3.
- Self-test: 8/8 PASS (3 trials on a 500-row slice; 6 workers vs 1 identical).
- Note: untracked `.py` under `scripts/` trips the Phase-4 coexistence gate (Gate 22) until landed or removed — owner question in the write-up.

## 3. Full pass on run H's 12,156 rows (owner go 16:43; CPU only)

Command: as in the write-up §5 (100 trials, 6 workers, sample 5000, seed 0). Output: `~/tfm_worktrees/pwc-offset/data/step2_diag_runH_20261122/`, log `logs/step2_diag_20261122/runH_100.log`.

Result (from the log): 100 trials — 84 scored, 16 scored −1.0, 0 raised; best trial 78, value 0.199999999; wall 15.2 s; peak RSS 82,576 KiB self, 69,592 KiB child; no GPU module loaded, 0 socket attempts, 0 subprocess attempts; input sha256 `3f6a884d6536cbbdd6b23b1e8f8c7b85946d001ca1b1de49e0c2fd9dac08…`.

Reading (lead verified `scorer_trial_worker.py:402-444` directly): objective = 0.70·tanh(enrich) + 0.20·coverage − 0.10·size_penalty. `enrich` measures whether the mask prefers `skip_mode == 1` rows; `coverage` counts distinct `trial_number`s kept. On run H every row is `skip_mode` 1 and `trial_number` 1, so enrich = 0 and coverage = 1 for every setting; the best value 0.20 is coverage alone with size penalty ≈ 0. On this file Step 2 distinguishes settings only by how close they keep to 10% of the sample. This is a fact about this file (see §1); the objective was written for a mixed pool (comment at `:403-409`: variable-skip was 8.1% of that pool; ruling S107). Not a hit-rate result.

## 4. Step 2 repair plan — written by agent 2, NOT yet read by the lead

`docs/drafts/PLAN_STEP2_REPAIR_20261122.md` (about 27 KB). From the agent's closing summary only (unverified until read): suggested change order C2, C1, C5, C3, C4; nothing touches `miner/` or the governed files; six owner decisions:
1. F6: wire the unused sampled parameters into Steps 3 and 5 as S108 intended, or record them as unused and drop them from the search (wiring Step 3 changes the feature names and `holdout_quality`).
2. The objective on a population like run H (the agent's framing predates the owner's 16:39/16:42 statements — apply §1: full searches will have both modes; do not propose objective changes from today's file).
3. Sample size: 450 (manifest) or 5,000 (shell).
4. Untrack `optimal_scorer_config.json`?
5. Hosts: Step 2 on VM101 only (trials are CPU) or the full fleet; VM101-only also avoids the Proxmox preflight block.
6. What counts as a certified Step 2 — no criterion found in the record searched.

## 5. State at handoff

- Nothing running on VM101 or the rigs. Agent 2 (tmux `tfm:inv`) idle.
- main HEAD `41ad509`, clean. Everything from this afternoon is uncommitted in the worktree or git-ignored evidence; landing needs the owner's yes.
- The 50,000 survivor cap is unchanged; the 0.30/0.30 baseline exceeds it; owner decision still open.
