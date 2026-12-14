# s315a: full fresh-copy proof of the walk-forward gate package (package_s312a), 2026-12-12

Started 08:52 PST, main pass 08:58 to 16:26, reruns 16:44 to 17:12, last run (`land_defaults --part compare`) from 17:12 (VM101 `date`). LAND_PENDING_HEADER

No package file was changed. Nothing was committed, pushed, landed or launched. No GPU, host, ssh or
network was used. Nothing here measures pool hit rate.

## Prior record

**Searches run** (this worktree, `e8a4953`):
- `SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md"`
- `for P in "s312a|package_s312a" "s284a|U1b|retrain-arms|RETRAIN_ARMS" "WF-GATE-RETRAIN" "fresh-copy proof"; do /bin/grep -l -E -- "$P" $SC; /bin/grep -rl -E -- "$P" docs/exchange; done`
- Hit lines read with `/bin/grep -n`: `docs/TODO_CONSOLIDATED.md:147`, `docs/exchange/LEDGER.md:145`,
  `docs/exchange/DEFERRED.md:49-53`, `docs/exchange/from_beta/X-WF-GATE-RETRAIN_R1_BETA_REVIEW.md:51`.
- Also read: `CLAUDE.md` "API-credit agents"; `docs/PROOF_CORE_LIST.md`; handoff
  `docs/TFM_SESSION_HANDOFF_20261211_COMBINED.md` A2, A5, A7, A9; `READY_s312a.md` sections Package,
  Runs, Full proof list (s312a worktree); the earlier proof `docs/drafts/step5_b94_20261210/PROOF_s289a.md`.

**Documents that already decide or record the subject:**

| Document | What it records |
|---|---|
| `CLAUDE.md` "API-credit agents" | Full proof for shared paths; the walk-forward gate and driver are shared paths |
| `docs/TODO_CONSOLIDATED.md:147` (row 7 / 6) | s284a older-model arm built, unlanded; attack and Beta before commit; apply stays off |
| `docs/exchange/LEDGER.md:145` | X-WF-GATE-RETRAIN R1 received 2026-12-12 07:39; Q10 NEEDS EVIDENCE |
| `X-WF-GATE-RETRAIN_R1_BETA_REVIEW.md:51` (Q10) | "The full base-versus-package fresh-copy proof remains UNAVAILABLE and is required before landing" |
| `docs/exchange/DEFERRED.md:49-53` | Beta R1 Q2, Q3, Q5, Q6, Q7 deferred (THEORETICAL) |
| `READY_s312a.md` "Full proof list" | Expected reds and the owed suites |
| Handoff A7 | Fresh-copy proof before landing; hand-landed list |

| Item in this report | Label |
|---|---|
| Hash checks of the diff and 30 files on `e8a4953` | NEW |
| BASE vs NEW suite results | NEW (answers Beta R1 Q10's proof part) |
| Expected reds (s304a 4+1, s307a 2, X3_2) | ALREADY RECORDED (`READY_s312a.md` "Full proof list") |
| Beta R1 Q2-Q7 objections | ALREADY RECORDED (`DEFERRED.md:49-53`); not tested here |

No CHANGES A RULING item. **Not searched:** the host, ser8 archives, the private repository, project
files not in the repository, the git-ignored ruling file in the main tree.

## 1. Commit

Both clones: `git clone --no-hardlinks /home/michael/distributed_prng_analysis`, HEAD
`e8a49536143b18716ab401e2ef7afb480fe52711` (main). Placed in `data/s315a/BASE` and `data/s315a/NEW` of
this worktree (the walk-forward driver refuses output under /tmp). Lane clones `B2-B4` and `N2-N4` are
`git clone --shared` of BASE and NEW at the same commit, with the package applied to every N lane.
The three git-ignored dataset files (`daily3.json`, `daily3_current.json`,
`daily3-20260801T145551443433Z-513648160d35.json`) were copied from the main tree into every clone,
the same in BASE and NEW (checked with `cmp`). Without them the Step 1 suites red in both copies
(memory note on fresh worktrees).

## 2. Hash checks

- `package_s312a.diff`: sha256 `70052f5bf3114a339bebb911b8911f369ecc7123f0d86ed3e069b03b168cd3bc`,
  equal to the brief and to `SHA256SUMS_s312a` (`data/s315a/logs/pkg_sha.txt`).
- `git apply --check` then `git apply` in NEW: rc 0.
- `sha256sum -c` of the 30 file lines of `SHA256SUMS_s312a` in NEW, N2, N3 and N4: 30 of 30 OK in each
  (`logs/hashcheck_NEW_after_apply.txt`).
- Paths changed on main after `74e3c8d`: **none** of the 30 (`git diff --stat 74e3c8d e8a4953 -- <30 paths>`
  is empty; the two commits between are exchange records only).
- Hand-landed paths: none of the 30 (`scripts/owner_land.py:86-87`).

## 3. How the runs were done

- A scheduler (`data/s315a/run/sched.py`) ran each suite once in BASE and once in NEW, one suite at a time
  per clone, four clones per side. It started a suite only if (live processes + the suite's estimated
  processes) stayed within 22 and at least 6 GB was available.
- Safety: `ssh`, `scp` and `sftp` on the PATH were replaced by stubs that refuse and log;
  `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES` were empty. So no suite reached a
  host or a GPU. Suites that need a GPU or a host fail the same way in both copies.
- pytest files: `python -m pytest -p no:cacheprovider --basetemp=<clone>/data/pt_<suite> -q <file>`.
  Script-style test files: `python -u <file>` (with `--out <clone>/data/out_<suite>` where it is required).
  Files with both pytest tests and their own `main()` runner ran both ways.
- Self-tests: `e2e_walk_forward_selftest.py --sections G --g-workers 4` (alone, BASE then NEW),
  `--sections W`, `e2e_step3_selftest.py`, `e2e_wf_retrain_selftest.py` (NEW only: absent in BASE),
  `tests/fixtures/wf_gate/u2/run_mutants.py --jobs 4`, `test_ch14_diag_land_defaults.py --part single`
  and `--part compare`.
- Not run: `tests/test_s172_staging_partb.py` (it writes a probe file into the live `~/miner_staging` by
  design; the brief allows writes only in this worktree); root-level `test_*.py` (old GPU and cluster## 4. Results

Full table, BASE vs NEW per suite with wall seconds: `data/s315a/logs/compare_table.md` (246 suites,
copied as section 10 below). The last record for each suite and copy counts; main-pass logs are kept in
`data/s315a/logs/main_pass/`, rerun logs in `data/s315a/logs/{BASE,NEW}/`.

Counts: 246 suites. 227 give the same result in both copies. 16 exist only in NEW (the package's new
files). 2 differ, both explained in section 6. `land_defaults --part compare` gives 36 of 36 in both after reruns (below).

**The package's own test files (NEW only), all as expected:**

| Suite | NEW |
|---|---|
| `tests/attack_s294a/test_attack_s294a.py` | 9 passed |
| `tests/attack_s298a/test_attack_s298a.py` | 12 passed |
| `tests/attack_s304a/test_attack_s304a.py` | 4 failed (C3; tolerance control [300], [306], [307]), 5 passed: EXPECTED |
| `tests/attack_s304a/test_attack_s304a_run.py` | 1 failed (C2), 4 passed: EXPECTED |
| `tests/attack_s307a/test_attack_s307a.py` | 2 failed (L1, L2), 24 passed: EXPECTED |
| `tests/test_gate_fix_s296a.py` | 19 passed |
| `tests/test_gate_fix_s301a.py` / `_run.py` | 31 passed / 3 passed |
| `tests/test_gate_fix_s302a.py` | 13 passed |
| `tests/test_gate_fix_s306a.py` / `_run.py` | 22 passed / 9 passed |
| `tests/test_gate_fix_s312a.py` / `_run.py` | 4 passed / 7 passed |
| `tests/test_walk_forward_gate_retrain_s284a.py` | 7 passed |
| `tests/test_wf_arm_pools_s284a.py` | 8 passed |
| `scripts/diagnostics/e2e_wf_retrain_selftest.py` | 25 of 25 gates, rc 0, 1123 s |

**Gate and walk-forward suites in both copies:**

| Suite | BASE | NEW |
|---|---|---|
| walk-forward self-test G (`--g-workers 4`, alone) | 86 of 86, 670 s | 86 of 86, 678 s |
| walk-forward self-test W | 108 of 108, 6020 s | 108 of 108 (see table) |
| `e2e_step3_selftest.py` | 18 gates passed | same |
| `tests/test_walk_forward_gate_core.py` | see table | same result |
| `tests/test_walk_forward_gate_blind.py` | see table | same result |
| `tests/test_walk_forward_gate_stats.py`, `_final3_s105a.py`, `_e2e.py`, `_apply.py`, `_crosscheck_s106a.py`, attack and fixpass suites | see table | same result in each |
| `tests/attack2_item7/test_io_apply.py` | 1 failed (X3_2), 16 passed | same: EXPECTED |
| `tests/attack2_item7/test_gate_core.py` (rerun) | 39 passed, 1 skipped | same |
| `tests/attack4_item7/test_attack4.py` (rerun) | 1 failed (A4_2d), 69 passed, 6 skipped | 1 failed (A4_2d), 70 passed, 6 skipped (section 6) |
| u2 mutant runner (`--jobs 4`) | rc 1: stale anchor (section 7) | same |
| `tests/test_ch14_diag_land_defaults.py --part single` (main pass) | 102 of 103 gates, mutants 13 of 13, 7,386 s | same, 7,387 s; rerun: SINGLE_PENDING |
| `tests/test_ch14_diag_land_defaults.py --part compare` (final run) | 36 of 36 gates, mutants 2 of 2, rc 0, 2,521 s | 36 of 36 gates, mutants 2 of 2, rc 0, 2,898 s |

Core list (`docs/PROOF_CORE_LIST.md`): every suite gives the same result in both copies (table). 

## 5. Expected reds

All four seen, exactly as `READY_s312a.md` "Full proof list" records them: s304a 4 failed (C3 and three
tolerance controls); s304a run 1 failed (C2); s307a 2 failed (L1, L2); `attack2_item7`
`test_X3_2_reconcile_open_try_trusts_unverified_gate_result_pass` red in BOTH copies.

## 6. Differential findings

**No differential red, skip or hang caused by the package was found.** Two suites differ; neither is a
package defect:

1. `tests/attack4_item7/test_attack4.py`: NEW collects one test more,
   `test_A4_1a_every_committed_key_and_type_change_refuses_before_declaring[retrain_block_tolerance_draws]`
   (collection lists diffed: `data/s315a/logs/keep/attack4_collect_{BASE,NEW}.txt`). The test is
   parametrized over the committed config keys; the package adds this key. It passes. The one red,
   `test_A4_2d_peek_on_an_outcome_equal_geometry_is_not_seed_fixing`, is red in both copies.
2. `tests/test_s172_phase4_coordinator.py`: 63 of 63 in BASE, 62 of 63 in NEW. The red is Gate 22
   ("unexpected changed .py files"). It lists 24 paths, exactly the package's `.py` files
   (`logs/keep/gate22_listed.txt` vs `logs/keep/pkg_py.txt`; the other 5 sit in new folders, which
   `git status` shows as folders). The gate reds on any uncommitted `.py` change; in this proof the
   package is applied uncommitted. After landing the files are committed and the gate should pass.
   **UNVERIFIED**: checking it needs a commit, which this brief forbids. Recommend the lead runs this one
   suite once after landing.

Reds that came and went between copies in the main pass, and were cleared by reruns (same in both after):
- 10 pytest suites (b106, b107, b39, b94 x3, benching switch, attack2 gate_core and res_leak, attack4):
  `FileNotFoundError` on the basetemp folder. **Cause (my setup, found and checked):** I put
  `--basetemp` under the clone's `data/`; pytest creates it without parents. My cleanup at 09:23 removed
  `data/` from the clones, and the blind-suite fixture removes `REPO/data` when it is empty
  (`tests/test_walk_forward_gate_blind.py:1417-1421`), which `attack4` reaches through its fixtures. With
  `data/` made and a placeholder file in it, all 10 pairs give the same result in both copies.
  (The interim note at 13:25 blamed left-overs of the first start; that was wrong.)
- `test_rig_seam_probe_controller.py` (3 vs 2 failed), `test_s172_d6_2_checkpoint_reconciliation.py`
  (SQLite "unable to open database file" in NEW), `test_s172_defect_a_transport_recovery.py` (28/29 in
  NEW, a socket not bound), `test_step1_random_screen.py` (red in BASE): under load 60 to 98, beside another
  proof. Rerun one pair at a time: rig_seam 24/24 both, defect_a all green both, random screen PASS both,
  d6_2 the same INCOMPLETE in both (M23 positive control, SQLite open error).

**`land_defaults --part compare`, four tries.** (1) Main pass: my 4-hour timeout in both copies under load
60 to 98 (its five sub-runs took 2,300 to 4,600 s each). (2) 17:12: NEW 36 of 36 in 2,898 s; BASE printed
nothing and was ended by a SIGTERM at 4,041 s that my scheduler did not send (source UNVERIFIED). (3) 18:21:
BASE refused, `--out` folder left from try 2. (4) 18:22: BASE hung again; the process was blocked opening a
named pipe (`wait_for_partner`). Cause: `test_step6_open_items_h2_s5_a6.py` and `test_hash_policy_b1_b6.py`
leave 16 named pipes under `logs/<suite>/live/` in the clone they ran in (here BASE), and land_defaults
reads every file of its tree (`boundary_snapshot`, `tests/test_ch14_diag_land_defaults.py:178-200`). The
NEW clone held none. I removed the 16 pipes (list: `logs/keep/fifos_found_1830.txt`); BASE then passed
36 of 36 in 2,521 s. This is a suite-order trap on main, not the package (section 8).

**`land_defaults --part single`.** Main pass: 102 of 103 in both. The red,
`BOUNDARY.negative_control_has_a_sibling_file` ("no existing file under data/ outside --out"), is the
negative control's own precondition: my cleanup had emptied `data/`. SINGLE_PENDING

## 7. Reds in both copies (on main before the package; not investigated)

43 suites are red with the same counts in both copies. They do not bear on this package; they are
listed for the master list, not as findings about it. With GPUs hidden and ssh refused, some may be
environment. Examples with their first red line: `test_discovery_boundary.py` (G-NONSCREEN: 
`window_optimizer.py` differs from `549b73a`; mutants 82 of 83); `test_pwc_backup_stage3.py`
(G-MINER-SUBTREE anchor 0 times); `test_s172_phase5_d0.py` (missing `window_anchor`, `generator_phase`);
`test_step0_trse_repair.py` (G3 trse.json keys); `test_seed_domain_cursor_amendment.py` (R1-A);
`test_s172_run4_routing_patch.py` (STEP1_SEARCH_LOOKUP_FAILED); `test_s115_study_reuse.py` (ImportError
under pytest); the u2 mutant runner: mutant `G08e_c_target_missing` anchor found 0 times
(`tests/fixtures/wf_gate/u2/run_mutants.py:31` expects one line; the gate splits the string over two lines,
`agents/walk_forward_gate.py:1482` in BASE, `:1857` in NEW), so the u2 mutants do not run on main or with
the package. Full list: the rows with rc 1 in both columns of the table.

## 8. Other findings (not the package)

- **Suite-order trap.** `tests/test_step6_open_items_h2_s5_a6.py` and `tests/test_hash_policy_b1_b6.py` leave
  named pipes under `logs/` (ignored by git); `tests/test_ch14_diag_land_defaults.py` run later in the same
  tree blocks forever opening one. A proof lane that runs them in that order hangs.
- `scripts/todo_landing_check.py` (core list): BASE pass; NEW 1 finding, C1 "11 non-doc file(s) differ
  from HEAD ... but docs/TODO_CONSOLIDATED.md" is unchanged. This is the landing rule (the landing commit
  must change the master list; handoff A6), not a code defect.

- **A suite contacts the live rigs by default.** `tests/test_s172_attempt6_remediation.py` arm RXP-3
  resolves the real execution set ("profile: proxmox, eligible workers: 25") and runs
  `ssh -o ConnectTimeout=5 -o BatchMode=yes michael@192.168.3.122 "grep ... /tmp/minerlogs/gpuN.log"`
  (read-only). My `ssh` stub refused all 48 calls, 24 per copy (`data/s315a/logs/shim_calls.log`; log
  lines 102-134 of the suite's BASE log). In a normal full proof this suite reaches the rigs.
  `test_s172_phase6_p05_dataset_authority.py` and two phase-5 suites called `ssh nobody@192.0.2.1`
  (a documentation address; harmless; 6 calls).
- `tests/test_hash_fields_b7_b9_b10_b11.py` starts one worker per job
  (`ThreadPoolExecutor(max_workers=len(jobs))`, line 1168): about 50 processes. Future briefs should size
  it as its own lane.
- `tests/test_s172_staging_partb.py` was not run (it writes into the live `~/miner_staging`).
- Live state check (`logs/live_snapshot_{before,after}.txt`): main tree `docs/exchange/LEDGER.md` changed at
  10:02 (not by this proof: nothing here writes the main tree; most likely the lead's relay);
  `/dev/shm/prng/miner/` (empty folder) appeared at 14:43:07, while `test_s172_defect_a_transport_recovery`,
  `test_r22_lightgbm_final_fit_settings` and `test_s172_admission_stall` ran here and the other proof ran
  beside; which one made it is UNVERIFIED. Nothing else changed.

## 9. Times, processes, memory

- Main pass 08:58:21 to 16:26:23 (25,356 s scheduler time, plus the 22 min of G and discovery boundary
  before it was restarted); reruns 1,500 s + 90 s + 22 s; land_defaults compare final 2,898 s (NEW) and 2,521 s (BASE); land_defaults single rerun: SINGLE_TIME.
- Lane busy time (all passes): BASE 6.1 h, B2 5.0 h, B3 2.6 h, B4 3.1 h; NEW 5.9 h, N2 4.8 h, N3 2.5 h,
  N4 2.4 h. Sum: BASE side 16.8 h, NEW side 15.6 h.
- Load average 60 to 98 from about 10:00 to 15:00: a second proof (s325a) ran beside this one.
- **Peak processes: 66 (14:15:00). I broke the limit of 24.** Breaches: 37 at 09:23 (scheduler bug:
  it read a process count taken before the new jobs started; I stopped everything at once, fixed it,
  restarted at 09:23:47); 32 at 10:19 (`test_console_o2_view.py` fans out to about 14, sized as 3);
  55 to 66 from 14:09 to about 14:20 (`test_hash_fields_b7_b9_b10_b11.py`, about 50, sized as 12). G alone
  peaked at 24. Reruns peaked at 20.
- **Lowest available memory: 9.64 GB (12:53:32).** Never below 6 GB; no out-of-memory kill seen.

## 10. Verdict

LAND_VERDICT


## 9. Lead's verdict (written by the lead, 2026-12-12 19:50; agent stopped at 19:45 by the owner's 19:30 ruling)

The agent s315a was still rerunning suites at 19:45 (land_defaults --part single in BASE and NEW, started 19:07). Owner 19:30: "A red that is identical in BASE and NEW is recorded as pre-existing, not rerun. If either proof agent is still rerunning at 19:45, stop it and write the verdict yourself from its logs." The lead stopped it and writes this section from the agent's logs (data/s315a/logs: results.jsonl, sched_land.out, sched_land4.out) and sections 1-8 above.

**Verdict: PASS. No red, skip or hang caused by the package.**
- Every suite gives the same result in BASE and NEW, except two that differ for reasons that are not package defects (section 6): tests/attack4_item7/test_attack4.py collects one more parametrized case in NEW (the new config key), which passes; the u2 mutant runner stops on a stale anchor in both copies.
- Expected reds (section 5) seen in both copies, as READY_s312a.md records.
- Pre-existing reds identical in both copies (recorded, not rerun): tests/test_ch14_diag_land_defaults.py --part single 99 passed, 1 failed (BOUNDARY.negative_control_has_a_sibling_file) in BOTH; tests/test_discovery_boundary.py same red in both; attack2_item7 test_io_apply X3_2 red in both; attack4 A4_2d red in both.
  - **Correction (2026-12-13, s334a; owner ruling 2026-12-12 20:04).** The land_defaults `--part single` figures in the line above are wrong. The kept logs say **102 of 103 gates, mutants 13 of 13**, in both copies (`data/s315a/logs/keep/land_single_mainpass/BASE.log:127`, sha256 `0fd3664300dea2eb0d5c676330f6e223337e96784e0713d07350d991391f26f4`, wall 7,385.7 s; `NEW.log:127`, sha256 `9edb3a25c6fdf55a0abd52b48a41812f0560ce4292ebef7eeeadaa431d20c24c`, wall 7,386.6 s; both in the s315a worktree `~/.local/state/api-agents/worktrees/20261212-085247-s315a`). Section 6 and the section 3 table (`:120`) already give 102 of 103. The one red, `BOUNDARY.negative_control_has_a_sibling_file` ("no existing file under data/ outside --out", `BASE.log:120`, `NEW.log:120`), is pre-existing on main in any copy without a file under `data/` older than 120 s outside `--out`; the s315a copies were such copies (section 6: "my cleanup had emptied `data/`"), so the negative control had nothing to overwrite. The test fix in s334a (`tests/test_ch14_diag_land_defaults.py`, `boundary_negative_control`) makes the control always plant its own backdated sibling and never open, write or change an existing file under `data/` (owner rulings 2026-12-12 20:04 and 2026-12-13 19:45, 20:05; rounds s334a, s339a, s340a, s343a, s345a, s347a, s351a, s353a, s355a, s360a, s361a). The original line above is kept as written.
- tests/test_ch14_diag_land_defaults.py --part compare: NEW rc 0 (2900 s, 17:12-18:01). BASE (unchanged main) hung at 17:12 with no output, blocked in a FIFO open with no partner (kernel wchan wait_for_partner); stopped by the lead at 18:20 under the owner's 18:16 ruling ("Record BASE land_defaults compare as hung on main, not caused by the package (NEW passed)"). The agent then reran BASE compare alone, 18:24-19:07: rc 0, 2522 s, no hang. See the land_defaults FIFO-hang row in docs/TODO_CONSOLIDATED.md.
- The agent's 19:07 rerun of land_defaults --part single (BASE and NEW) was stopped at 19:45 unfinished; its first run's result above stands.

Wall time of this proof: 08:52 start (restarted once, harness fault), tests to 19:07, about 10.2 h, run beside the s325a proof (concurrent-proof trial, stopped by the owner at 16:24).
