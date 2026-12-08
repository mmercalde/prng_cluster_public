# Run 3 runbook — option (i), 12:42 decisions written in — 2026-12-08 (s147b)

Task s147b (docs; not committed). Copy of the s126e draft
(`worktrees/20261207-122910-s126e/docs/drafts/run3_v1/RUN3_RUNBOOK_DRAFT_20261207.md`, sha256
`81822817b61fe81dc5bfcbfbd865096cd9542fdc4a96e3badac4558f292f44db`), brought current: the
2026-12-07 12:39/12:42 decisions are written in as decided (§7), every package anchor is
re-anchored to the s134b package, §5.3.6 gives the three clean-tree options with steps, cost
and UNVERIFIED parts (not chosen), and §5.4 records the pins-3a resume check. No runs, no GPU,
no rigs, no code change, no commit.

Anchors: repo anchors are at main **`6b7f2c3`** (R-22 landed alone as `d6b2e54`). The files
this runbook cites (`agents/watcher_agent.py`, `window_optimizer*.py`,
`utils/step1_search_ledger.py`, `utils/run_finalizer.py`, `.gitignore`,
`convert_survivors_to_binary.py`) have no diff `d97d26a..6b7f2c3` (`git diff --stat`, empty), so
the s126e main anchors stand. Anchors marked **NEEDS THE STEP 1 PACKAGE** / `[NEEDS package]`
are in the unlanded s134b worktree
`/home/michael/.local/state/api-agents/worktrees/20261207-162927-s134b` (base `af03612`; its
package files have no diff `af03612..6b7f2c3`). The Step 1 package lands **after the Step 5
rerun** (TODO_CONSOLIDATED.md `:106`, lead's order "R-22 lands, Step 5 rerun, Step 1 package
lands, Run 3"; row B106 `:286`). The option-(i) ruling's "joins the R-22 package"
(`OWNER_RULING_run3_option_i_20261207.txt:1`) did not happen: R-22 landed alone. Host
artifacts are named by path.

## Prior record (s147b, 2026-12-08)

1. **Searches run:** `grep -l -i -E '<p>'` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*
   docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
   docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` and `grep -rl` over `docs/exchange/`,
   for `end-step 1`, `form 3a|pins 3a|3a/3b`, `RUN3_RUNBOOK|Run 3 runbook`,
   `clean.tree|repository_tree_clean`; plus the two 2026-12-07 ruling files (whole), the
   readiness checklist (s146b), the three-run runbook §9/§11 and P-step headings, the s126e
   draft §5.2-§7.
2. **Found:** TODO `:106` (Run 3 decisions accepted 12:39/12:42; "pins 3a subject to a
   read-only check of resume behaviour"; lead's order); TODO `:286-287` (B106, B107);
   `OWNER_RULING_run3_decisions_b109_high_20261207.txt:4-5`;
   `OWNER_RULING_run3_option_i_20261207.txt:1`; three-run runbook §9 `:1501-1539` (superseded
   for Run 3 by option (i)), §11 `:1598-1625` ("Never reuse the last run's tree"). The
   `end-step 1` and `clean tree` hits in TB rulings/proposals/chapters are about Gate 12,
   Run 4 and WATCHER in general (matching lines read); none rules on the Run 3 series. No
   document chooses R-A (§5.3.6).
3. **Labels:** §7 decisions — ALREADY RECORDED (ruling `:5`); §5.3.6 options — ALREADY
   RECORDED (s126e draft §5.3.6, readiness #5), still the owner's; §5.4 pins-3a check — NEW
   (the check the ruling asked for); page one — NEW (ordering only, no ruling changed).
4. **Not searched:** the host, rigs/CTs, ser8, the private repo, project files outside the
   repo, chat text not in a ruling file.

## Page one: from "Step 1 package landed" to "run 3 of the series finished"

Who: **O** = owner (Michael), **L** = Alpha lead, **A** = agent (read-only). Every GPU or rig
act is the owner's (CLAUDE.md §1 rule 3). §-numbers are this file; P-numbers are the three-run
runbook (`docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md`).

1. **O** lands the Step 1 package (s134b; Beta R3 read, before commit) and dual-pushes. Call the
   landed commit `C`.
2. **O** answers R-A, the clean-tree form (§5.3.6 (a)/(b)/(c)); it sets `--end-step` and the
   between-run steps.
3. **O** powers outlets/PSUs, boots the hosts into Proxmox (`.121/.155/.163`), CT100s up (P02);
   **O** P02b, P02c (ssh); **O** P03 netconsole, three fresh NCPROOF lines.
4. **L** stops agents, P04/P05; P06; P07/P07a: run tree `$T` from `C`, run 2c cut
   (sha256 `6a4d1a9cd06ccc2b…`), dataset pointer files. **O** P08 provision.
5. **L** P09 for run 1 (§6.2: `window_trials 1`, all seven pins, **no** `study_name`,
   `max_seeds` 2²⁸, `--end-step` per R-A). **O** go → P10 `[GPU]` gates the pinned trial; if
   REFUSE, **O** gives the one-off in words with the figures.
6. **L** P11 opens the search **once** (range start 2,415,919,104; owner's go time).
7. **L** checks the halt flag, clears and logs it only after **O** decides; **O** P12 run 1.
8. **L** watches (§6.4). Run 1 finished: **L** records it (runbook §6.8), reads the bound
   study name from `$T/prng_analysis.db` (chunk_open row, §5.3.3), checks that the study's
   trial 0 is the pin (§5.4). A halt → stop, **O** decides (ruling `:5`).
9. **L** between-run checks (runbook §11 rows that apply; fleet and NCPROOF: **O**); the R-A
   step (§5.3.6); `git -C $T status --porcelain` empty.
10. **L** P09 for run 2: run 1's params **plus** `study_name: <bound name>`, pins **kept**
    (§5.4: dropping them is an S4 refusal). Halt-flag line; **O** P12 run 2. **L** watches for
    `RESUMING study`, a sampled trial 1, chunk_open `study_trials_at_open 1`.
11. Repeat 9-10 for run 3 (`--end-step 6` in every form). **L** records run 3; series finished.

Time (UNVERIFIED except run 2c's 24 min 34 s whole 0-6 and run 2's 30 min pre-check-to-go,
readiness checklist): steps 1-7 about 2.5-3 h; each run 0-6 about 25 min plus 15-20 min
between runs; sampled trials can be much larger (U-35, U-36).

## Prior record (s126e draft, 2026-12-07 — kept as written)

### Searches run (read-only)

- Read `~/tfm_inbox/RUN3_PREP_DRAFT_20261207.md` (the s116b draft this file updates) and
  `~/tfm_inbox/STEP1_CROSS_RUN_OPTUNA_20261207.md` (s118a's cross-run Optuna check).
- Read the ruling: `/home/michael/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_run3_option_i_20261207.txt`
  (gitignored host state; quoted verbatim in §5.0).
- Package: `git diff d97d26a -- window_optimizer.py window_optimizer_bayesian.py
  window_optimizer_integration_final.py utils/step1_search_ledger.py convert_survivors_to_binary.py`
  in the s124a worktree, read in full.
- Main-tree greps/reads (all at `d97d26a`): `agents/watcher_agent.py:940-986` (search-open),
  `:2531` (STEP1_NO_OPEN_SEARCH), `:2595-2632` (S4/S6/S9 refusal block, next-gap assignment,
  study-continuity), `:4426` (`--step1-search-open` parser); `window_optimizer_bayesian.py:23`,
  `:700-800` (resume logic), `:838-848`, `:884-908` (pin enqueue, fresh-only), `:921`;
  `window_optimizer_integration_final.py:1662-1680` (S8), `:1726-1740` (S6 pin, S9),
  `:1968-2000` (before_trial chunk_open), `:2874` (S8 call); `utils/step1_search_ledger.py:152-160`
  (skip-delivery sampling rule), `:290-302` (presented_configuration trials),
  `:829-853` (S9/study_bound_to); `utils/run_finalizer.py:1584-1596` (clean-tree refusal);
  `agent_manifests/window_optimizer.json` (default_params, args_map, read via python);
  `.gitignore` (run-tree artifact coverage); `docs/TODO_CONSOLIDATED.md` rows B37 (`:203`) and
  B109 (`:275`); `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` §6.4 P11
  (`:995-1031`), §6.5 P12 (`:1031-1041`), §9 (`:1486-1541`), §10 (`:1544+`), page-one stop list
  (`:192-198`), OC-7/OC-8 (`:172-173`).
- Run 2c tree evidence (host): `git status --porcelain` of `/home/michael/run06r2c_20261206`
  (the Step 2-6 dirt cited in §5.3.6).

### Documents that decide, authorise, schedule or record this subject

- **`logs/e2e_session/OWNER_RULING_run3_option_i_20261207.txt`** (2026-12-07 08:46 PST) — the
  governing ruling for this update; verbatim in §5.0.
- s118a's report `~/tfm_inbox/STEP1_CROSS_RUN_OPTUNA_20261207.md` — the read-only check of
  cross-run study continuity at main; its findings are condensed in §5.1.
- The s124a Step 1 package (worktree only, not landed) — the implementation of option (i);
  §5.2. Ruling: Step 1 code goes to Beta before commit; joins the R-22 package with the s115a
  `e2e_step5_shim.py` change and the s119b G01 set-aside.
- `docs/PROPOSAL_S145_R1_Progressive_Empirical_Sweep.md` §3.2 — the continuity design option (i)
  names (cited via s118a).
- The three-run runbook `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` — still
  authoritative for sections 5-8, §10 and the page-one stop list; **its §9 (Run 3) is superseded
  by the 2026-12-07 ruling** on the points §5.3 lists.
- The s116b draft itself (prior record above), TODO rows B37/B109, the owner rulings the s116b
  draft already cites (unchanged).

### Labels

- **NEW** (this update): §5.0-§5.3 (option (i) mechanics and operational consequences), the
  updated settings table rows and open-questions §7, including the two new operational findings
  the series forces into the open: the bound-study-name hand-off between runs (§5.3.3) and the
  D3.5 clean-tree constraint on a same-tree series (§5.3.6).
- **ALREADY RECORDED**: everything the s116b draft raised (cited there); s118a's findings
  (§5.1, cited); the ruling itself (this file quotes it; original in `logs/e2e_session/`).
- **CHANGES A RULING**: nothing. The three-run runbook §9's premise ("`window_trials` above 1"
  needed for a real search) is superseded by the owner's 2026-12-07 ruling, not by this draft.

### Not searched

The host beyond the named files (rigs/CTs not pinged — this task runs nothing), ser8 archives,
the private repository, `docs/exchange/` beyond what the TODO rows and s118a cite, the rest of
`logs/e2e_session/`. The s124a package's changed test files were read as a diff, not run (this
task touches no suite; no suite was run). The R-22 package contents beyond the s124a worktree
files named above.

---

## 1. How run 2c was configured, and the command used

(Unchanged from the s116b draft.)

Tree: a fresh copy of the repo at HEAD `75b4e8c` (land 1 + B39 fix; **land 2 was not in it** —
`logs/run06/launch.out`, "HEAD 75b4e8ceb8"). Launched 17:47:30, finished 18:12:04
(`docs/SESSION_CHANGELOG_20261206.md:112`).

Settings (`~/run06r2c_20261206/logs/stage4/params.json`, verbatim keys):

| Setting | Value |
|---|---|
| prng_type / test_both_modes | java_lcg / true |
| seed_start / max_seeds | 0 → WATCHER reassigned to first search gap **2,147,483,648** / **268,435,456** (2²⁸) (`gate12_..._174731.log:105`); range [2147483648, 2415919104) (`search_open.log:9`) |
| miner_stripe_size / worker_pool_size | 67,108,864 (2²⁶) / **25** |
| use_range_miner / use_persistent_workers / n_parallel | true / false / 1 |
| **window_trials** | **1** (a pinned single trial, not a search) |
| warm_start pins | window **12**, offset(=anchor) **1434**, session_idx **1** (midday), fwd **0.3**, rev **0.3**, skip **0-16** |
| deliver_skip_range | true |
| staging_dir | /home/michael/run06r2c_staging_20261206 |
| survivor_source / survivors_scored | scored / survivors_with_scores.json (OC-6) |

Dataset: the run-local post-B cut `daily3-20261207T014519341459Z-6a4d1a9cd06c.json` — rows
[14453, 18068) of the full history, 3,615 records, sha256 `6a4d1a9cd06ccc2b…` (B69 items 1-2;
`search_open.log:7`). Window = cut-relative anchor 1434, size 12, midday (2025-02-18..2025-03-01).

Command chain (all three levels):

1. P12 (`RUNBOOK:1036-1041`): `cd $T; nohup bash "$L" > "$T/logs/stage4/launcher.out" 2>&1 &`
   with `$L = /home/michael/run06r2c_launch_20261206.sh` (per-run launcher copy).
2. The launcher's WATCHER line (`/home/michael/run06r2c_launch_20261206.sh:509-512`):
   `nohup env PYTHONPATH=. python3 agents/watcher_agent.py --run-pipeline --start-step 0 --end-step 6 --no-llm --params "$STAGE4_PARAMS" > "$LOG" 2>&1 &`
   — one launch, Steps 0-6, `--no-llm`, step2-apply off, 100 Step 2 trials (OC values accepted
   2026-12-05 14:30, `OWNER_RULING_runs123_20261205.txt` item 5; `RUNBOOK:162`).
3. WATCHER's Step 1 EXEC CMD (`gate12_..._174731.log:107`):
   `python3 window_optimizer.py --lottery-file <cut> --strategy bayesian --max-seeds 268435456
   --prng-type java_lcg --output optimal_window_config.json --test-both-modes --trials 1
   --trse-context trse_context.json --enable-pruning --n-parallel 1 --worker-pool-size 25
   --seed-cap-nvidia 5000000 --seed-cap-amd 2000000 --seed-start 2147483648 --pwc-transport tcp
   --min-workers 24 --use-range-miner --deliver-skip-range --miner-stripe-size 67108864
   --miner-substripes 8 --staging-dir /home/michael/run06r2c_staging_20261206 --staging-workers 4
   --staging-queue-depth 2 --staging-capacity-timeout 600.0 --staging-high-water-bytes 17179869184
   --step1-search-id s1s-b6e5dbb9… --warm-start-fwd-thresh 0.3 --warm-start-offset 1434
   --warm-start-rev-thresh 0.3 --warm-start-session-idx 1 --warm-start-skip-max 16
   --warm-start-skip-min 0 --warm-start-window 12`

Survivor-volume gate: P10 **REFUSE** — phase 3 (java_lcg_hybrid) projection **2,369,032**, phase 4
(java_lcg_hybrid_reverse) **596,244**, both > cap 50,000 (`logs/stage4/volume_gate.log`). Owner
one-off 17:44, in words only, recorded: "0.30/0.30 + cap one-off (Recommended)"
(`OWNER_GO_run06r2c_20261206.txt`); the cap file is never changed (`RUNBOOK:172`). Halt flag
cleared by the lead 17:46:44 and logged (`HALT_CLEARED_run06r2c_20261206.txt`; authority:
`OWNER_RULING_halt_flag_lead_20261206.txt`, 2026-12-06 06:13).

Result: fwd 2,370,050 / rev 596,248 / bidirectional **12,323** (`SESSION_CHANGELOG_20261206.md:112`;
checkpoint line `gate12_..._174731.log:306`); Step 2 100/100 trials (`:1930-1932`); Step 5
compare-models 20 trials each, catboost won (+0.0058), signal weak 0.4, prediction allowed
(`:3844`); Step 6 pool `predictions/next_draw_prediction.json` written.

## 2. What land 2 now refuses by default

(Unchanged from the s116b draft.)

Gate config `configs/walk_forward_gate.json`: slice **A [4402, 9428) active** (2007-06-13..
2014-04-29), slice **B [9428, 14453) sealed** (2014-04-30..2021-03-16); reserved dataset
`daily3.json` sha256 `513648160d35…`, 18,068 records; try budget 10, one PASS closes the slice;
`apply: off`, `c13_requests: off`, `fleet_route: off` — the gate itself is dormant; **the
reservation is read by default** (`utils/gate_reservation.py:2-62`).

- `utils/gate_reservation.py:791` `check_range([start,end), purpose, dataset_path)`: overlap with
  a **sealed** slice → `RESERVATION_OVERLAP`, always refused (`:874-877`); overlap with the
  **active** slice → `ACTIVE_SLICE_OUTSIDE_TRY` unless a verified gate try names it, for a purpose
  in `gate_try_purposes = [gate_try, wf_arms, step3_label_block]`, inside the declared span
  (`:849-874`). `step1_split`/`step1_screen` are not gate purposes → any touch of slice A or B
  by them is refused.
- Dataset binding (`check_dataset:634`, `_bind:562-610`): sha match, verified copy/append (first-R
  key map), verified shorter prefix (keys = first n reserved keys, still slice-checked), or a
  foreign dataset admitted only by `admit_disjoint_dates` — refused (`DATASET_MISMATCH`) if any
  record date falls inside a protected slice's date span (`:605-610`).
- `window_optimizer.py:1315-1320` [ITEM 7 U4]: the holdout `[split_point, N)` — the **label range
  Steps 2-3 consume** — is refused on overlap with A or B, before anything is written.
  `split_point = int(n * 0.8)` (`:723,:726-728`). **The train side and the window/anchor are not
  checked by this.**
- `utils/step1_screen.py:438-455`: screen dataset bound to the reservation; every selection block
  range-checked. Screen runs additionally get only the discovery prefix (below).
- `selfplay_orchestrator.py:889-895` (survivors reservation via `utils/search_horizon.py`) and
  `:994` (`check_sieve_params` → `KEY_MAP_UNVERIFIED`/`SIEVE_PARAMS_OVERLAP`) — selfplay readers
  are refused too (land 2; the TODO row `:121` predates it).
- Discovery boundary `configs/discovery_boundary.json`: selfplay and screen discovery read
  **[0, 4402) only** (2000-01-01..2007-06-12), `[3808, 4402)` inside it is development data;
  enforced for the cheap screen by `utils/discovery_boundary.py` +
  `scripts/check_discovery_admission.py` (prefix file `tfm_discovery_prefix_0_4402.json`, sha256
  `a682d322…`, 4402 rows; a full history is refused at the CLI entry). It does **not** bind a
  WATCHER Step 0-6 run.

What ranges Steps 1-3 may use on main `d97d26a`:

- **Full history (18,068 rows):** holdout = [14454, 18068) — touches neither slice → passes.
- **The run 1/2 post-B cut** (dates 2021-03-17..2026-02-26, disjoint from both slices' date
  spans): binds as `foreign_disjoint_dates`, admitted, holdout unchecked (`gate_reservation.py:562-610`).
- **A cut or file with any record date inside 2007-06-13..2014-04-29 or 2014-04-30..2021-03-16:**
  refused. **A prefix ending inside slice A (4402 < n ≤ 9428):** holdout overlaps A → refused.
- **The Step 1 window itself (anchor/size) is not code-checked.** Reading reserved rows via the
  window is therefore possible in form 3a (pinned anchor) — the consequence is policy: OQ-4
  strict, training history touching slice A or B disqualifies that slice for a gate try (B69 item
  6, `OWNER_RULING_run1_window_20261205.txt`; owner: "Slice B stays unseen", B67 item 2).

Run 2c's tree (`75b4e8c`) did not contain any of this; **Run 3 is the first Step 0-6 run with the
reservation live.** The rig-executed worker set (miner/, prng_registry.py, sieve_gpu_worker.py,
full_scoring_worker.py, scripts_coordinator.py) is byte-unchanged between `75b4e8c` and main, so
the CT deployment used for run 2c remains valid for Steps 1-3 (`git diff --stat 75b4e8c d97d26a`).

## 3. Step 1 search dimensions, bounds, traps, reach

(Unchanged from the s116b draft, except trap 2.)

Sampled bounds (`distributed_config.json:72-101`): window_size [6, 50] (default 12), offset
[0, 100], skip_min [0, 10], skip_max [10, 250], forward/reverse threshold [0.30, 0.75] each.

Manifest (`agent_manifests/window_optimizer.json`): `window_trials` default **3**, `worker_pool_size`
default **8**, `max_seeds` default 1,073,741,824 (2³⁰), `n_parallel` 1, `test_both_modes` true,
`deliver_skip_range` false. `actions[0].args_map`: CLI `--trials` ← param `window_trials`
(`:26`); CLI `--max-seeds` ← param `seed_count` (`:25`); CLI `--study-name` ← `study_name`
(`:36`); CLI `--resume-study` ← `resume_study` (`:35`).

Parameter traps (verified against code at main):

1. **`max_seeds` works; `seed_count` is silently dropped.** `seed_count` is not in
   `default_params`, and WATCHER's step-scoped filter keeps only declared keys
   (`agents/watcher_agent.py:2015`). Passing `seed_count` runs the default 2³⁰. `max_seeds` is
   declared and reaches `--max-seeds` by the underscore→hyphen fallback (`:2718`) — run 2c is the
   proof (`params.json` had `max_seeds`; EXEC CMD had `--max-seeds 268435456`).
2. **`window_trials` works; `trials` is silently dropped** → the default 3. (Run 2c passed
   `window_trials: 1` → `--trials 1` via args_map.) **Meaning under option (i), needs the
   package:** `--trials N` = N trials ADDED this run; see §5. On main the per-run budget meaning
   still applies (the series does not work on main, §5.1).
3. Booleans are flag-only: `false` omits the flag entirely (`watcher_agent.py:2732-2736`).
4. The launcher's STAGE 4 check **requires all seven `warm_start_*` pins present** in
   `params.json` or it refuses before any gate (`/home/michael/skipsw_launch_i.sh` "need" list;
   `RUNBOOK:1507-1508`).

Which dimensions could reach the reserved slices: **only the pinned anchor.** The sampled
anchor/offset is capped at 100 and window at 50, so the last reachable combined index is ~149
(unfiltered; `utils/search_horizon.py` mapping rule: window = `filtered[anchor:anchor+window_size]`,
horizon = combined index of the last record + 1) — far below slice A's start 4402. Thresholds and
skip do not move the window. A form-3a pinned `warm_start_offset` is an exact owner-chosen value
and can sit inside a slice (run I pinned 6695, inside slice A; `RUNBOOK:1509-1510` notes the
offset bound does not include it) — nothing in code refuses it; OQ-4 then applies (§2). The seed
range (max_seeds/seed_start) is seed space and has no draw-index reach.

## 4. Survivor-volume gate and cap; B109 in Run 3

(Unchanged from the s116b draft.)

**Gate (P10, `RUNBOOK:962-995`).** `scripts/survivor_volume_gate.py` with
`config_manifests/survivor_volume.cap`: cap **50,000 survivors per phase** (owner-raised from
25,000 on 2026-11-19), `compare: point`, minimum sample 67,108,864 seeds/phase, GPU allowlist
`sunshine` (VM101's 3080 Ti only). It samples the four phases for the exact pinned geometry and
projections. **It takes exact values only; a range is refused** — so it can gate form 3a's pinned
trial but **cannot gate a sampled search** (U-37, `RUNBOOK:1530`). Run 2c needed the owner's
one-off in words (§1); that is the standing pattern (OC-7, `RUNBOOK:172`).

**B109 (`docs/TODO_CONSOLIDATED.md:275`, OPEN, logged 2026-12-06 17:40).** The file check needs
`survivors_with_scores*.json` ≥ 50 rows (`agents/watcher_agent.py:265-269`; Step 1's own checks:
bidirectional/forward/reverse survivors ≥ 50). Too few → confidence 0.0 → `recommended_action=
"escalate"` (`:1430-1435`); the retry path only reruns the **same** step, up to
`max_retries_per_step` = 3, then escalates (`:1727-1732`); escalation writes the halt flag
`/tmp/agent_halt` (`_handle_escalate` → `kill_switch.create_halt_file`, `:1893-1902`). It never
returns to Step 1 for a new window search — the owner's design for a failing window
(`CLAUDE.md:55`) is not built.

**In Run 3:** if the trial Step 1 publishes (§4 unknown U-38: which trial publishes is not read
in the runbook) leaves Step 3 with < 50 scored rows, WATCHER halts and writes the halt flag; the
lead clears the flag (his job since 2026-12-06 06:13) only after the owner decides. Precedent:
run 2b (0.50/0.50) halted at Step 3 with 1 scored row (`gate12_20261206_172105.log:2265`;
`SESSION_CHANGELOG_20261206.md:111`). Sampled windows down to size 6 with thresholds down to 0.30
can also overshoot on volume (U-36, `RUNBOOK:1528-1529`) — the cap cannot catch that either.

## 5. Option (i): one Optuna study across a series of one-trial runs (the 2026-12-07 unblock)

### 5.0 The ruling (verbatim)

`logs/e2e_session/OWNER_RULING_run3_option_i_20261207.txt` (2026-12-07 08:46 PST):

> Owner ruling 2026-12-07 08:46 PST (chat): "agreed" to the lead 08:35 position: Run 3 unblock option (i) first - Step 1 --trials means trials to ADD in this run, so a series of one-trial runs continues one Optuna study (S145-R1 3.2 design); S8 keeps refusing a run that would run no trial; B37 (b) persistent workers later as a speed-up. Step 1 code: Beta before commit. Shim: keep s115a e2e_step5_shim.py change; G01 sets aside only the new declared fields (s119b); joins the R-22 package.

In one line: `--trials N` (param `window_trials`) becomes "N trials added this run"; a run that
would add none is still refused before dispatch (S8); B37/U-34 (the miner worker exits after
every trial) no longer blocks the search — each run of the series still runs ONE trial, and
B37(b) persistent workers is a later speed-up. The implementation is the unlanded Step 1
package, now in worktree s134b (s124a's successor after Beta X-STEP1-RESUME R1-R3) (§5.2);
**Run 3 cannot use the series on main as it stands** (§5.1). [s147b] The ruling's "joins the
R-22 package" did not happen: R-22 landed alone (`d6b2e54`); the Step 1 package lands after the
Step 5 rerun (TODO `:106`).

### 5.1 What main does today — the series DOES NOT WORK on main (s118a, read-only check at `d97d26a`; the cited files are unchanged at `6b7f2c3`)

- **Manifest:** `study_name: ''`, `resume_study: false`, `window_trials: 3`
  (`agent_manifests/window_optimizer.json:260-262`); args_map `--trials`←`window_trials` (`:26`),
  `--resume-study`←`resume_study` (`:35`), `--study-name`←`study_name` (`:36`).
- **WATCHER:** Step 1 is refused when no search is open (`agents/watcher_agent.py:2531`), so the
  ledger route (P11 search-open) is the only production route; each run's `seed_start` is assigned
  from the search's first gap (`:2609-2613`); study continuity is **explicit-only**: `study_name`
  present → `resume_study=true`, empty → both cleared (fresh study) (`:2615-2622`).
- **Storage is checkout-local:** `_OPTUNA_STORAGE_BASE = dirname(abspath(__file__))`
  (`window_optimizer_bayesian.py:23`); the DB lives at `<tree>/optuna_studies/<name>.db` (`:716`).
- **On main the per-run budget caps the study.** Resume only if
  `_candidate_completed < max_iterations or study_name` (`:788`), and
  `_trials_to_run = max_iterations - _resumed_completed` (`:921`) — with `--trials 1` a second run
  would run **zero** trials, and S8 refuses a resumed study whose COMPLETE count already meets the
  budget before dispatch (`window_optimizer_integration_final.py:1662-1680`, called `:2874`).
  S6 additionally pins every run's presented `--trials` to the search's `trials_per_chunk`
  (`:1726`). The study can never hold more than `trials_per_chunk` COMPLETE trials (s118a §1-2).
- **A named resume of a missing DB silently starts a fresh timestamped study**
  (`window_optimizer_bayesian.py:734-737`, `:842-846`), and the ledger catches the divergence at
  the first trial, fail-closed but not before dispatch (S9:
  `utils/step1_search_ledger.py:829-853`; preflight `window_optimizer_integration_final.py:1731-1740`).
- **Fresh study names are always `window_opt_<unix_timestamp>`** (`:715`): an explicit
  `study_name` only selects an EXISTING DB for resume; it never names a fresh one.
- s118a's verdict: **DOES NOT WORK** — the machinery exists but the budget semantics cap every
  study at `trials_per_chunk` COMPLETE trials, and one-trial runs refuse or learn nothing.

### 5.2 What the Step 1 package changes — NOT LANDED; every anchor here is **NEEDS THE STEP 1 PACKAGE**

Package [s147b re-anchor]: `/home/michael/.local/state/api-agents/worktrees/20261207-162927-s134b`
(base `af03612`, `git diff HEAD`: 16 files, +1433/-161; the s124a anchors of the s126e draft are
replaced below, s124a numbers in brackets for traceability). Ruling: **Beta before commit**
(X-STEP1-RESUME R1-R3 in the worktree's `docs/exchange/`). R-22 landed alone; this package lands
after the Step 5 rerun (TODO `:106`). Run 3's tree must be made from the **landed** commit, not
main.

- `window_optimizer_bayesian.py:663-666` [s124a `:478-482`] — docstring: `max_iterations` = NEW
  trials this run adds; fresh runs this many, resumed with k COMPLETE runs this many more (total
  k + max_iterations). [NEEDS package]
- `window_optimizer_bayesian.py:683-699` [`:498-506`] — a non-integer `max_iterations` (RISK-6) or
  `≤ 0` refused (ValueError) before any study or objective — the body's own M1 wall.
  [NEEDS package]
- `window_optimizer_bayesian.py:1006-1040` [`:807-811`] — resume condition is "any COMPLETE
  trial"; the `_candidate_completed < max_iterations` cap is gone. Prints (**text changed since
  s124a**, Beta Q1 s132a) `🔄 This run adds: up to N new trial attempt(s)` and
  `🔄 Projected COMPLETE after: at most k+N (only if every attempt completes)` (`:1036-1039`).
  The automatic pick now also checks the study's recorded identity (RISK-3, `:1011-1027`); a
  named resume (WATCHER's path) is not checked there. [NEEDS package]
- `window_optimizer_bayesian.py:1226` [`:949`] — `_trials_to_run = max_iterations` (was
  `max_iterations - _resumed_completed`, main `:921`). [NEEDS package]
- `window_optimizer_integration_final.py:1707-1735` [`:1679-1704`] — S8 `_step1_budget_preflight`:
  refuses only a run that would add no trial (N ≤ 0 or non-integer), fresh or resumed, before
  dispatch; a named resumed study prints `[STEP1-SEARCH] study 'X' holds k COMPLETE trial(s);
  this run adds n (total k+n).` (`:1733-1734`). Call site `:2941` (main `:2874`). [NEEDS package]
- `window_optimizer_integration_final.py:3380-3387` [`:3344`] — the n_parallel>1 NP2 path also
  runs `max_iterations` attempts with no subtraction. Search chunks stay certified
  `n_parallel == 1` only (S6, `:1787-1789`; S6 trial count `:1784-1786`). [NEEDS package]
- `utils/step1_search_ledger.py:292-295` [`:290-295`] — presented_configuration comment:
  `window_trials` / `trials_per_chunk` field name and recorded value unchanged (`:308`), only the
  meaning. [NEEDS package]
- `utils/step1_search_ledger.py:865-876` [`:869-876`] — chunk_open docstring: `budget_target`
  (historical column name) records the NEW trials this run adds; `study_trials_at_open` is the
  study's total at open; column definitions unchanged (`:399-400`). [NEEDS package]
- `utils/step1_search_ledger.py:152-160` [same] — `skip_delivery_can_sample`: the sampling rule
  is unchanged by the new meaning; form 3a's first run is the enqueued pin and resumed runs
  SAMPLE their new trials. Checked against the code, not only the docstring: §5.4.
  [NEEDS package]
- Riding the same package: **B39+B107** — the trial-end callback force-flushes the D6
  checkpoint tail (`window_optimizer_bayesian.py:428`, `force=True` [s124a `:249`];
  `_flush_npz_incremental(force=…)`, `window_optimizer_integration_final.py:695-701`; tests
  `tests/test_b107_trial_end_flush.py`, new) — and **B106** — the finalizer-alias refusal
  (`convert_survivors_to_binary.py:32-67`, `assert_not_finalizer_alias` `:67`) + the
  `--config-file` route guard (`window_optimizer.py:1538`, in `run_with_config` `:1463`; tests
  `tests/test_b106_finalizer_alias_guard.py`, new). Also new: a resumed study lists trials whose
  records were PENDING at the last checkpoint check, warning only
  (`window_optimizer_bayesian.py:1158-1180`). [NEEDS package]
- **UNCHANGED (main anchors stay valid):** WATCHER has no diff in the package — the
  study_name→resume_study rule (`agents/watcher_agent.py:2615-2622`) and next-gap assignment
  (`:2609-2613`) are as on main; S6's pin (`:1726` main / `:1784-1786` package); S9 ownership
  (package `:1790-1798`, `utils/step1_search_ledger.py:847-859`); the fresh-name rule (always
  `window_opt_<ts>`, package `window_optimizer_bayesian.py:932`) — **the operator still cannot
  pre-name a study**; storage still checkout-local (`:23`).

### 5.3 Operational consequences for the Run 3 series (NEW; the three-run runbook's §9 was written against the old meaning)

1. **Each run adds exactly `trials_per_chunk` trials.** Open the search (P11) with
   `window_trials: 1` → `trials_per_chunk = 1` (`utils/step1_search_ledger.py:290-302`; runbook
   §6.4). Every run of the series runs ONE trial; S6 refuses any other presented `--trials`
   (`window_optimizer_integration_final.py:1726` main / `:1784-1786` package). `window_trials > 1`
   per run still hits U-34 (worker exits after every trial; TODO row B37) until B37(b) lands — the
   ruling defers it as a speed-up. A run with `window_trials: 0` is refused by S8 before dispatch
   (main `:1662-1680` / package `:1707-1735`). **Decided (12:42):** "--trials 1 per run x 3 runs"
   (`OWNER_RULING_run3_decisions_b109_high_20261207.txt:5`).
2. **The series runs in ONE run tree.** The study DB is a checkout-local file
   (`window_optimizer_bayesian.py:23`, `:716`); a second tree has no DB, bayesian silently starts
   a fresh timestamped study, and S9 refuses at the first trial (s118a §2). The per-run fresh
   tree of P07 applies to the series' first run only; later runs reuse the same `$T`.
3. **Run 1 binds the study; runs 2+ must name it.** Fresh studies are always
   `window_opt_<unix_timestamp>` (main `:715`, unchanged in the package), so an explicit
   `study_name` cannot name a fresh study. Therefore: run 1 runs WITHOUT `study_name` in params
   (WATCHER clears it, `:2615-2622`) and its chunk_open binds the timestamped name; after run 1,
   read the bound name from the ledger (`$T/prng_analysis.db`, chunk_open row) and put
   `study_name: <bound name>` into every later run's params — WATCHER then sets `resume_study=true`
   automatically. A wrong or missing name is refused before dispatch by S9 (preflight
   `window_optimizer_integration_final.py:1731-1740` main / `:1790-1801` package;
   `utils/step1_search_ledger.py:829-853` main / `:835-859` package).
4. **Each run sweeps the next gap.** `seed_start` is assigned from the search's first gap on
   every run (`agents/watcher_agent.py:2609-2613`) — the series advances through the search range
   chunk by chunk (`max_seeds` per run = `min(chunk_seeds, range_end - start)`, `:2611-2613`). The
   owner's seed-range decision sets the P11 range; run 1 starts where the range starts, and a
   range starting at **2,415,919,104** continues the certified gap after run 2c.
5. **Each run is a full owner launch (P12).** One P12 per run of the series: its own P09/P10/P11
   state, the lead clears the halt flag right before each P12 and logs the clear
   (`OWNER_RULING_halt_flag_lead_20261206.txt`), and netconsole is re-armed with three fresh
   NCPROOF lines before any fleet run (P03, OC-8; TODO row "Re-arm netconsole on power-on and
   confirm three NCPROOF lines before any run"). Every GPU or rig step of every run is the
   owner's act (CLAUDE.md rule 3).
6. **The tree must be porcelain-clean at each run's Step 1 publication.** The D3.5 finalizer
   refuses `repository_tree_clean=False` unconditionally
   (`utils/run_finalizer.py:1589-1596`; producer `_repository_state` in
   `window_optimizer_integration_final.py`). Step 0-1 outputs are gitignored (`logs/`,
   `*.db`, `optuna_studies/`, the two NPZ aliases, `.s172_accumulator/` — `.gitignore:79-81,92,
   116-117,152-153`), but a full 0-6 pass dirties tracked files — run 2c evidence
   (`/home/michael/run06r2c_20261206`, `git status --porcelain`): ` M
   models/reinforcement/best_model.txt`, ` M optimal_scorer_config.json`, untracked
   `reinforcement_engine_config.json` (the `!*_config.json` negation, `.gitignore:43`) and
   `diagnostics_outputs/`. **A same-tree series where every run is 0-6 therefore stops run 2.**
   [s147b] Re-read 2026-12-08: run 2c's porcelain is unchanged (the four entries above, live
   `git status --porcelain`), and the launcher's own clean-tree admission gate refuses first,
   before the GPU gate and before any fleet process: `GATE-12 ABORTED BY THE CLEAN-TREE
   ADMISSION GATE` (`/home/michael/run06r2c_launch_20261206.sh:189-195`, calling
   `scripts/gate12_cleantree_gate.py --phase admission`), so run 2 would stop at launch, not at
   Step 1 publication. Every Step 0-1 file checked is ignored (`git check-ignore -v`:
   `optimal_window_config.json` `.gitignore:154`, `*.json` `:41`, `*.db` `:152`,
   `optuna_studies/` `:153`, NPZ alias `:81`).

   **Options — the owner's call (R-A); none chosen here.** Common to all: the study DB and the
   search ledger live in the tree (`window_optimizer_bayesian.py:23`; `$T/prng_analysis.db`).

   **(a) Runs 1-2 `--end-step 1`, run 3 `--end-step 6`, one tree.**
   Steps: P09 writes three launcher copies (or one per run) that differ from run 2c's only in
   the WATCHER line `--end-step 1` (runs 1-2) / `--end-step 6` (run 3)
   (`/home/michael/run06r2c_launch_20261206.sh:509-512`); a host-artifact edit covered by the
   owner's go. Between runs: §11 checks, `git -C $T status --porcelain` empty, no cleaning.
   Cost: runs 1-2 are Step 0-1 only (run I's one trial: 3 min 22 s of Step 1,
   `gate12_20261126_145405.log:17`→`:359`; sampled trials may be longer, U-35); saves Steps 2-6
   twice (about 20 min each, from run 2c's 24 min 34 s whole run); Steps 2-6 learn once, from
   what run 3's Step 1 publishes.
   UNVERIFIED: which trial run 3's Step 1 publishes for Steps 2-6 — this run's or the study's best
   (U-38, unread; with 3a it may be run 1's pinned trial); that a run ending at Step 1 leaves the
   porcelain empty (consistent with run 2c, not measured on a 0-1 run); that the launcher has no
   step that assumes Step 6 ran (not read past `:552`); that P02c/P15c CT chunk checks need no
   change for a run with no Step 2-3.

   **(b) Every run 0-6, one tree, tree cleaned between runs.**
   Steps, after run N is recorded and hashed (runbook §6.8): copy the four entries above into the
   run's evidence folder with sha256; then restore the two tracked files
   (`git -C $T checkout -- models/reinforcement/best_model.txt optimal_scorer_config.json`) and
   remove `reinforcement_engine_config.json` and `diagnostics_outputs/`; then
   `git -C $T status --porcelain` must print nothing. Committing them in `$T` instead is a commit
   (owner only) and moves `$T`'s HEAD off `C`, which P06/P02b compare against. Who: lead with the
   owner's go, or the owner.
   Cost: three full runs, about 25 min each, plus about 10 min of cleaning per gap (UNVERIFIED
   estimate); Steps 2-6 learn three times, once per trial.
   UNVERIFIED: that run 2c's four entries are the complete list for runs whose sampled trials
   differ (another run may dirty other files; the porcelain check catches it, and the cleaning
   step would need the owner again); whether run N+1's Steps 2-6 should start from run N's
   outputs (cleaning puts back `C`'s copies — the owner's intent is not on record).

   **(c) Every run 0-6, fresh tree per run, both DBs copied.**
   Steps, before run N+1's P09: P07/P07a/pointer files for a new tree `$T(N+1)` from `C`; with
   nothing running, copy `$T(N)/prng_analysis.db` and `$T(N)/optuna_studies/<bound>.db` (and any
   `-wal`/`-shm` beside them — check first; none should exist after a clean exit) into
   `$T(N+1)`, sha256 before and after (CLAUDE.md §1 rule 9); new staging folder and launcher copy.
   Cost: three full runs, about 25 min each, plus P07/P07a and the copy, about 15 min per gap
   (UNVERIFIED estimate). Keeps runbook §11's "Never reuse the last run's tree" (`:1604`).
   UNVERIFIED: that nothing else Step 1 reads across runs lives in the tree (`.s172_accumulator/`,
   checkpoint context, the skip-delivery root marker — the marker is re-armed each run,
   `window_optimizer_integration_final.py:1912`, package); that no ledger row records an absolute
   `$T` path that a later check compares; by reading, S9 compares names only
   (`utils/step1_search_ledger.py:847-859`, package) and the named resume opens
   `optuna_studies/<name>.db` relative to the tree (`window_optimizer_bayesian.py:940`, package),
   so a missing copy is refused at the first trial (s118a §2), not silently accepted. No test
   copies a study across trees.

   This interacts with the s116b draft's "fresh tree per run" convention (§5.1.3 there) and the
   OC-2 one-launch-0-6 form: both are per-run conventions that the series changes.

### 5.4 Pins-3a resume check (s147b, read-only, s134b code; the check the 12:42 ruling asked for)

Ruling: "pins 3a subject to a read-only check of resume behaviour"
(`OWNER_RULING_run3_decisions_b109_high_20261207.txt:5`). All anchors [NEEDS package] unless
marked main. **Result by reading: run 1 runs the enqueued pinned trial; runs 2 and 3 load the
study and sample one new trial each. No refusal found for a resumed run with all seven pins
present, provided the pins stay in params on every run.** No existing test drives this path
end to end (below), so this is a reading, not a measurement.

| | Run 1 (no `study_name`) | Runs 2, 3 (`study_name: <bound>`) |
|---|---|---|
| WATCHER | `resume_study=False`, `study_name=''` (main `agents/watcher_agent.py:2615-2622`) | `resume_study=True` (`:2622`) |
| S4 presented config | pins present → `kind: pinned` (`utils/step1_search_ledger.py:197-223`); this is what P11 records | same function, same pins → `kind: pinned` again, digest equal; compared before dispatch (`:190-191`; WATCHER `:2591-2606` main) |
| can-sample rule | `not (pinned and trials==1 and not resume)` = False (`:152-160`) → no sampling-domain check; the child sets the exact skip pin (`window_optimizer_integration_final.py:1974-1990`, `:2898-2900`, `:3918-3920`) | = True → sampling domains checked at S4 (`utils/step1_search_ledger.py:246-250`) and in the child (`window_optimizer_integration_final.py:1993-2013`, `:2895-2897`); no exact pin |
| skip-delivery study check | fresh: no study yet; the arm tag is set on the first trial | the named study must carry tag `trial_range` (`:1871-1880` in `_step1_skip_delivery_preflight` `:1839`); run 1's study does, if run 1 ran a trial |
| S8 / S6 / S9 | adds 1 (`:1707-1735`); trials 1 = recorded 1 (`:1784-1786`); no study bound yet | adds 1, prints `holds k COMPLETE … this run adds 1` (`:1733-1734`); bound name must equal `study_name` (`:1790-1798`; ledger `:847-859`) |
| Study | fresh `window_opt_<ts>` (`window_optimizer_bayesian.py:932`); **pin enqueued as trial 0** (`:1187-1203`, `if not _resume`) | named DB loaded (`:939-941`), `_resume=True` (`:1028`), prints `RESUMING study` (`:1032-1039`); **no enqueue**: `Resume mode: skipping warm-start` (`:1209`) |
| Trials run | `_trials_to_run = 1` (`:1226`) → the enqueued pin | `_trials_to_run = 1` → Optuna samples trial k from the live bounds |
| Ledger rows | search record (P11, once): `kind pinned`, `trials_per_chunk 1`; chunk_open: `study_trials_at_open 0`, `budget_target 1` | chunk_open: `study_trials_at_open` 1 (run 2) / 2 (run 3), `budget_target 1` (pattern measured with no pins: `tests/test_step1_search_record_stage1.py:632-660`) |

Facts the owner should have with 3a:
- **The search record says `kind: pinned` for all three runs, but trials 1 and 2 are sampled.**
  The record describes the presented configuration, not the trial. Each trial's actual values
  are in the study DB. A reader of the search record alone would take runs 2-3 as pinned.
- **Dropping the pins on runs 2-3 is refused**: the presented config becomes `kind: bounds`, the
  digest differs from P11's record, WATCHER prints `STEP1_SEARCH_MISMATCH` before dispatch.
  Pins stay in params on every run although the resumed runs do not use them.
- **Sampling domains pass** with the live bounds: `distributed_config.json` `search_bounds`
  skip_min 0-10, skip_max 10-250 (read on main 2026-12-08) meet 0..255, lo ≤ hi,
  skip_min.max ≤ skip_max.max (`utils/step1_search_ledger.py:163-175`). The package does not
  change `distributed_config.json`.
- **P10's volume gate covers only run 1's pinned trial**; runs 2-3 are sampled and uncapped
  (U-37). The 12:42 "survivor cap one-off in words" — whether it covers runs 2-3 is an owner
  question (readiness checklist Q2).

Tests: `g_sw2_q4_domains` and `g_sw3_resume_rule` (`tests/test_miner_skip_switch.py:908-930`,
`:1158`) prove the can-sample rule and its resume flag on the presented-config and child
checks only; `g2_resume_adds_n` (`tests/test_step1_search_record_stage1.py:632`) proves a
resumed `--trials 1` adds exactly one trial and the chunk_open counts, **without pins**. No test
runs fresh-pinned then named-resume through `optimize()` and checks trial 0 = pin, trial 1
sampled. None was run here (the brief: run only a test that proves it). Settle by measurement:
after run 1 and run 2, read the study's trial params (`optuna.load_study(...).trials`, read-only)
— trial 0 must equal the seven pins, trial 1 must not be forced to them.

## 6. Draft runbook for Run 3 (updated for option (i))

Owner's-to-choose values are marked **(owner)**. Everything else follows the three-run runbook
(`docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md`), sections 5-8 with §10 for the
stop table and §9 superseded by §5 here. Every GPU use is told to the owner first; every launch
is the owner's act (CLAUDE.md rule 3); the lead clears the halt flag right before each P12 and
logs the clear.

### 6.1 Before launch

1. **The Step 1 package must land first.** Run 3's series cannot run on main (s118a; §5.1). The
   package (s134b, §5.2) had **Beta before commit** (X-STEP1-RESUME R1-R3; R3 no live objection
   per the readiness checklist). R-22 landed alone (`d6b2e54`); the Step 1 package lands after
   the Step 5 rerun (TODO `:106`); the run tree is made from that landed commit `C`. B37/U-34 is
   **no longer a Run 3 blocker** (each run runs one trial); B37(b) stays open as a later
   speed-up (row B37). The launcher is unchanged by option (i) (no WATCHER or launcher diff in
   the package).
2. **Pins form — DECIDED 3a** (12:42: "pins 3a subject to a read-only check of resume
   behaviour", `OWNER_RULING_run3_decisions_b109_high_20261207.txt:5`; owner words "i agree
   with all of your recomedation s" 12:39, `:4`). All seven pins on **every** run; record
   `kind: pinned`; run 1's trial is the enqueued pin, runs 2-3 sample. The read-only check is
   §5.4 (no refusal found; pins must not be dropped on runs 2-3). The launcher accepts 3a.
3. **Run 3 tree** from the **landed** commit `C`, per §5/§6 of the runbook (P07/P07a/P08; fresh
   tree name `run06r3_<D>`). **Whether one tree serves the whole series is R-A (§5.3.6), the
   owner's open choice.**
4. Pre-checks: **P02** (owner: rigs in Proxmox `.121/.155/.163`, CT100s `.122/.156/.164`, 8 AMD
   cards each, no workers running), **P02b** (owner: landed worker file hashes on the CTs equal
   the run commit — expected to match, rig files unchanged since 2c, §2), **P02c**, **P03**
   (netconsole re-armed, three fresh NCPROOF lines — **before every fleet run of the series**,
   i.e. before every P12), **P05** (VM101 at `.177`, no agent running, the halt line prints
   `NO HALT FLAG` after the lead cleared it — the lead clears and logs it right before **each**
   P12, per `OWNER_RULING_halt_flag_lead_20261206.txt`). Reopen the Telegram Web tab, Cluster
   chat, before P12 (`RUNBOOK:1497-1498`).
5. **P09** params written and asserted; **P10** volume gate `[GPU]` with the owner's go; for
   form 3a it gates the pinned first trial; if it says REFUSE the owner gives the one-off in
   words with the figures (OC-7) — **decided 12:42: "survivor cap one-off in words"** (ruling
   `:5`); whether that covers the uncapped sampled runs 2-3 (U-37) is still to be confirmed by
   the owner; **P11** opens the Step 1 search **once, for the whole series**
   (`--step1-search-open`, range and reason with the owner's go time; `window_trials: 1`) and its
   assertions pass (pinned shape for 3a; for 3b the block checks `kind bounds`).
6. Stop before launch if any of `RUNBOOK:192-198` holds (rigs down, fewer than 3 NCPROOF lines,
   halt flag, port 5700 busy, tree/staging exists, P09/P10/P11 failures, no owner go) — **the
   same list is re-checked before each run of the series.**

### 6.2 Settings (proposed; every (owner) value is his to pick)

| Key | Run 2c (for reference) | Run 3 series proposal |
|---|---|---|
| dataset | post-B cut [14453, 18068), sha256 `6a4d1a9cd06c…` | **DECIDED: run 2c cut** (12:42 "run 2c dataset cut", ruling `:5`), sha256 `6a4d1a9cd06ccc2b…`, made in each new tree by P07a |
| anchor/window/session | 1434 / 12 / midday | **3a (decided, ruling `:5`): pinned values in params on every run** (§5.4); trials 1-2 sample offset 0-100, window 6-50. Which values are pinned: **(owner)**, run 2c's are the reference, not ruled |
| thresholds | 0.30/0.30 | **3a (decided): the pinned pair on every run**; trials 1-2 sample 0.30-0.75 (§5.4). Which pair is pinned: **(owner)**, run 2c's is the reference, not ruled |
| window_trials | 1 | **DECIDED: 1 every run, 3 runs** (12:42 "--trials 1 per run x 3 runs", ruling `:5`); trials ADDED this run — needs the package, on main the series is refused (§5.1). Key is `window_trials`, never `trials` (§3). The study holds 3 trials after run 3 |
| study_name | (absent) | **absent in run 1** (the fresh study's timestamped name gets bound); **`<bound name>` in every later run** — read from the ledger chunk_open after run 1 (§5.3.3). `resume_study` stays unset: WATCHER derives it from `study_name` (`agents/watcher_agent.py:2615-2622`) |
| seed range | [2³¹, 2³¹+2²⁸) | **DECIDED: continuing search, WATCHER-assigned next gap, 268,435,456 per run** (12:42, ruling `:5`). P11 range start **2,415,919,104** (run 2c's next gap, `gate12_..._174731.log:363`); later runs advance per the ledger cursor (`watcher_agent.py:2609-2613`). Range end: not in the ruling; three chunks end at 3,221,225,472 (start + 3×2²⁸) — **(owner)** confirms the end at P11 |
| max_seeds / worker_pool_size / miner_stripe_size | 2²⁸ / 25 / 2²⁶ | 2²⁸ / **25** / 2²⁶ (key is `max_seeds`, never `seed_count`) |
| test_both_modes / use_range_miner / use_persistent_workers / n_parallel | true / true / false / 1 | same (booleans flag-only) |
| deliver_skip_range | true | true (P11 needs it: `constant_skip_delivery: trial_range`) |
| staging_dir | `/home/michael/run06r2c_staging_20261206` | `/home/michael/run06r3_staging_20261207`, fresh and empty |
| survivor_source / survivors_scored | scored / survivors_with_scores.json | same (OC-6) |
| run tree | fresh per run (P07) | **R-A, the owner's open choice (§5.3.6)**: one tree (a, b) or a fresh tree per run with both DBs copied (c) |
| launch form | one launch 0-6, `--no-llm`, step2-apply off, 100 Step 2 trials, no agent at launch | same shape per run (OC-2..OC-5, OC-9); `--end-step` per R-A: (a) runs 1-2 `1`, run 3 `6`; (b), (c) every run `6` |

### 6.3 Launch (P12, the owner's own act — one per run of the series)

`cd $T && nohup bash "$L" > "$T/logs/stage4/launcher.out" 2>&1 &` with `$L` the run-3 launcher
copy; inside it the WATCHER line stays
`nohup env PYTHONPATH=. python3 agents/watcher_agent.py --run-pipeline --start-step 0 --end-step 6 --no-llm --params "$STAGE4_PARAMS" > "$LOG" 2>&1 &`
(`/home/michael/run06r2c_launch_20261206.sh:509-512` as the shape; `--end-step` per the owner's
choice, §5.3.6). `nohup`, never `tmux`. Between runs: re-check the §6.1 stop list and the P05
halt line before the next P12; the lead clears a halt flag only after the owner decides, right
before that run's P12, and logs the clear.

### 6.4 What to watch (`RUNBOOK:1058-1061`, plus the series items)

- Launcher: `GATE-12 ABORTED | COORDINATOR NEVER BOUND | RELEASE : WRITTEN | STAGE 4 REFUSED` in
  `launcher.out`; if Step 1 never binds port 5700 in 120 s the launcher kills the fleet but not
  WATCHER — then the §6.5 inside-Step-1 stop.
- WATCHER log: `STEP [0-6]:` lines, `failed with code`, `ESCALATE`. Step 1 has **no** WATCHER
  timeout (`step_timeout_overrides {0:1, 1:0, 5:360}`, `gate12_..._174731.log:5`).
- **Study lines (needs the package for run 2+):** run 1 prints `🌡️  Warm-start: enqueued
  step1_trial_history (W<w>_O<o>) as trial 0` (`window_optimizer_bayesian.py:1203` [NEEDS
  package]); runs 2+ print `🔄 RESUMING study: <name>` / `🔄 Completed: k trials` /
  `🔄 This run adds: up to 1 new trial attempt(s)` / `🔄 Projected COMPLETE after: at most k+1`
  (`:1032-1039` [NEEDS package]; the s126e text "This run adds: 1 trial(s)" / "Total after"
  is gone) and `✅ Resume mode: skipping warm-start` (`:1209`), and
  `[STEP1-SEARCH] study '<name>' holds k COMPLETE trial(s); this run adds 1 (total k+1).` (S8
  print, `window_optimizer_integration_final.py:1733-1734` [NEEDS package]). **Refusals before
  dispatch:** `STEP1_SEARCH_MISMATCH` (S4/S6/S9, `agents/watcher_agent.py:2595-2606`) — e.g. a
  wrong `study_name`, or pins dropped on a later run (§5.4) — and the S8 refusal if a run would
  add no trial (package `:1720-1729`).
- **Per run ≥ 2 within one process:** `worker_admission_timeout`/`TC_WORKER_ADMISSION_TIMEOUT` =
  U-34 — expected ONLY if the owner ever picks `window_trials > 1` per run; the option-(i) series
  never does.
- **Volume:** the `SURVIVOR-VOLUME GATE` line only gates the pinned first trial; sampled runs of
  the series are uncapped (U-37). Too-few side: `survivors_with_scores*.json` < 50 rows at Step 3
  (or a survivors file < 50 at Step 1) → escalation + halt flag = **B109, expected behaviour until
  the fix is built** — decided 12:42: "for this test we can leave it as is"
  (`OWNER_RULING_run3_decisions_b109_high_20261207.txt:4`); B109 is HIGH on the master to-do,
  built after Run 3 (`:5`).
- A halt flag written by WATCHER (`/tmp/agent_halt`) blocks every later run of the series until
  the lead clears it and logs the clear. **Decided 12:42:** a mid-series halt = stop, the owner
  decides (ruling `:5`, "stop and owner decides on a mid-series halt").

### 6.5 Stop conditions (`RUNBOOK:1544-1572`, table verbatim in the runbook)

- Before launch: the §6.1 stop list (before each run of the series).
- Launcher still in its gates: kill the launcher pid, then the fleet kill.
- Between steps: `watcher_agent.py --halt "run06r3 stopped by owner"` (checked before each step).
- Inside Step 1: `kill -TERM <watcher pid>`; `pkill -TERM -f "[p]ython3 window_optimizer.py"`;
  then the fleet kill (owner ssh: `pkill -f "[r]ange_miner_worker"` on VM101 and all three CTs).
- Inside Steps 2/3 and 5: the runbook's per-step pkill rows.
- After any stop: P05's first two lines and `ls /dev/shm/prng`.

## 7. Owner decisions — decided 2026-12-07 12:39/12:42, and what is still open

**Ruling:** `logs/e2e_session/OWNER_RULING_run3_decisions_b109_high_20261207.txt`. Owner words (`:4`): "i agree with all of your recomedation s" (12:39) and
"agreed but needs to be high (not necesarily next ) on the master todo. it certainly mus twork as
we designed. for this test we can leave it as is. understood?" (12:42). The decisions (`:5`):
"Run 3 decisions accepted: continuing search, --trials 1 per run x 3 runs, WATCHER-assigned next
seed gap at 268,435,456 per run, run 2c dataset cut, pins 3a subject to a read-only check of
resume behaviour, survivor cap one-off in words, stop and owner decides on a mid-series halt."

### 7.1 Decided (s126e draft items 1-7, written in)

1. **Trial count — DECIDED:** "--trials 1 per run x 3 runs" (`:5`). Three runs, one trial each;
   the study holds 3 trials after run 3. Whether every run is 0-6 is **not** part of this
   decision: it is R-A (§7.2).
2. **Seed range — DECIDED:** "continuing search", "WATCHER-assigned next seed gap at
   268,435,456 per run" (`:5`). P11 range start 2,415,919,104 (run 2c's next gap,
   `gate12_..._174731.log:363`), `max_seeds` 2²⁸. The range **end** is not in the words; three
   chunks reach 3,221,225,472 (§6.2).
3. **Dataset cut — DECIDED:** "run 2c dataset cut" (`:5`): post-B cut [14453, 18068), sha256
   `6a4d1a9cd06ccc2b…`, made by P07a.
4. **Survivor cap — DECIDED:** "survivor cap one-off in words" (`:5`): if P10 says REFUSE for
   run 1's pinned trial, the owner gives the one-off in words with the figures; the cap file is
   never changed. Runs 2-3 are sampled and not gated (U-37) — see §7.2 Q2.
5. **B109 — DECIDED:** "for this test we can leave it as is" (`:4`); meaning (`:5`): "Run 3 runs
   with B109 as is (halt on <50 survivors; lead clears the flag after the owner decides)"; B109
   is HIGH on the master to-do, "not necessarily next", and "must work as designed".
6. **Pins form — DECIDED 3a:** "pins 3a subject to a read-only check of resume behaviour"
   (`:5`). The check is §5.4: by reading, run 1 runs the enqueued pin, runs 2-3 sample, no
   refusal while all seven pins stay in params on every run. Which pinned values: run 2c's are
   the reference; the ruling names none (§7.2 Q3).
7. **Mid-series halt — DECIDED:** "stop and owner decides on a mid-series halt" (`:5`).

### 7.2 Still open (owner)

- **R-A** — the clean-tree form for the series: (a), (b) or (c), §5.3.6. Not among the 12:42
  decisions.
- **Q2** — does the one-off in words cover the uncapped sampled runs 2-3, or one per run?
- **Q3** — the pinned values for 3a: run 2c's (anchor 1434, window 12, midday, 0.30/0.30, its
  skip pair), or others?
- **Q4** — the search range end at P11 (three chunks end at 3,221,225,472).

### 7.3 Lead items (reading, not owner questions)

- U-38 — which trial Step 1 publishes for Steps 2-6, and on what score — still unread
  (`RUNBOOK:1531`); settle before P09. It matters more now: under R-A (a) Steps 2-6 run once,
  on what run 3 publishes, which may be run 1's pinned trial.
- After run 1, read the bound study name from `$T/prng_analysis.db` (chunk_open row) before
  writing run 2's params (§5.3.3); and read the study's trials (§5.4 last paragraph).
- Prerequisite (not a decision): the Step 1 package must land before Run 3; on main the series
  is refused (§5.1). R-22 landed alone (`d6b2e54`); the Step 1 package lands after the Step 5
  rerun (TODO `:106`); the shim (`scripts/diagnostics/e2e_step5_shim.py`) and G01 selftest (`scripts/diagnostics/e2e_walk_forward_selftest.py`) changes landed in `d6b2e54` (`git show --stat`).
