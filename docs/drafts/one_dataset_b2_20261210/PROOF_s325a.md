# PROOF s325a: full fresh-copy proof of the one-dataset package (package_s321a)

Team Alpha proof agent s325a, 2026-12-12. Started 10:53 PST (VM101 `date`). This is the second proof
of the concurrent trial. It ran beside s315a. Kind: readonly. No package file was changed.
Nothing was committed, pushed, landed or launched. No GPU, host, ssh, scp or network was used.
**Nothing here measures hit rate.**

STATUS: DRAFT, written while the lanes run. Results are filled in as they arrive.

## Prior record

**Searches run** (2026-12-12 10:59, this worktree at `e8a4953`):
- `/bin/grep -lF -- PAT` with PAT = `s321a`, `s325a`, `package_s321a`, `s319a`, `X-ONE-DATASET`,
  `fresh-copy proof`, `ready_gone`. Scope: `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (which
  covers `docs/TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
  `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`. Also `/bin/grep -rlF` over
  `docs/exchange/`.
- Hits: `s321a`, `s325a`, `package_s321a` and `s319a` have none, because the package and its proofs are
  not on main. `X-ONE-DATASET` hits `docs/TODO_CONSOLIDATED.md`, the R1 and R2 Beta reviews, the R1 request,
  the R2 reply, `LEDGER.md` and `DEFERRED.md`. `ready_gone` hits the R2 review and the R2 reply.
  `fresh-copy proof` has many hits in other exchanges (the proof rule in general; not this package).
- Read: CLAUDE.md; handoff `docs/TFM_SESSION_HANDOFF_20261211_COMBINED.md` A2, A5, A7, A9;
  `docs/PROOF_CORE_LIST.md`; `READY_s321a.md` in full; `PROOF_NOTES_s316a.md` in full; the R2 review
  Finding 3 and "Ran locally" (`docs/exchange/from_beta/X-ONE-DATASET_R2_BETA_REVIEW.md:71-75`);
  `docs/drafts/step5_b94_20261210/PROOF_s289a.md` (headings and method lines only); the s319a draft and
  logs, for method only (s319a ended before it produced any result); `MEMORY_RULE.txt`.

| Document | What it records |
|---|---|
| Handoff A2, "Scraper / one-dataset" row | the s287a round; attack, R2, then follow-up packages |
| Handoff A5, "One-dataset repair" | default-mode runs fail on a mismatch with a "what to do next" line; B137 goes after this package lands |
| Handoff A7 | fresh-copy proof before landing code; hand-landed list (`scripts/owner_land.py:86-87`); `owner_land.py` refuses while a `scripts_coordinator.py` process runs |
| `docs/exchange/LEDGER.md:142`, `:147` | X-ONE-DATASET R1 and R2 (R2 reply sha256 `f53d66f6...cc68`) |
| `docs/exchange/DEFERRED.md:47-48` | R1 items 1 and 3 deferred |
| `X-ONE-DATASET_R2_BETA_REVIEW.md:71` | Finding 3: run the endpoint suite in its own process; two Step 2 fixture failures on unchanged main |
| `docs/TODO_CONSOLIDATED.md:365-367` | B143, B144, B145 (P-Q7, P-F3, P-Q3), open |
| `READY_s321a.md` | the package, 15 files, sha256 `c85a3ff7...c6fd`; expected history guard 140 passed |
| `PROOF_NOTES_s316a.md` | which suites run alone; expected reds |
| `CLAUDE.md` "API-credit agents" | full proof when a shared path is touched (Step 3, the coordinator, WATCHER) |

| Item in this report | Label |
|---|---|
| Hash check of the package and the reply on `e8a4953` | NEW |
| BASE vs NEW suite results | NEW |
| Expected reds (A2, s299a B3, Step 2 fixture pair) | ALREADY RECORDED (`PROOF_NOTES_s316a.md`; Beta R2 Finding 3). Confirmed or corrected here |
| Hand-landed check | NEW (checked here) |

No item CHANGES A RULING. **Not searched:** the hosts, ser8 archives, the private repository, project
files outside the repository, and the owner's ruling file in `logs/e2e_session/` (main tree, git-ignored).

## 0. Differences from the brief

- The brief names worktree `20261212-085245-s321a`. That folder does not exist. The s321a worktree is
  `20261212-100104-s321a` (`ls -d ~/.local/state/api-agents/worktrees/*-s321a`, as the brief's change list says).
  The package there has the sha256 the brief gives.
- The brief names `PROOF_NOTES_s321a.md`. No such file exists: s321a wrote none. I followed
  `PROOF_NOTES_s316a.md` (worktree `20261212-085245-s316a`). Per `READY_s321a.md` ("The change"), s321a
  changed only `run_step3_full_scoring.sh:1035`, added one gate and one mutant to the history guard, and
  added one sentence to `docs/TODO_CONSOLIDATED.md:5`. The notes' suite advice therefore still fits. Their
  expected history guard count (138) is replaced by s321a's (140).
- "Full list" is read as CLAUDE.md defines it: every test file and diagnostic suite. Details in section 3.

## 1. Commit

Main is `e8a49536143b18716ab401e2ef7afb480fe52711` ("exchange: X-ONE-DATASET R2 (REVIEW RECEIVED)",
2026-12-12 08:48). Both clones were checked at that commit (`git rev-parse HEAD`). This is the commit the brief
expected.

## 2. Package and hashes

- `package_s321a.diff`, copied from `20261212-100104-s321a/docs/drafts/one_dataset_b2_20261210/`.
  sha256 `c85a3ff73bbdfd6705900e32847746e5b1619a50f929a3ae4d2dfe2d3c83c6fd`, full string equal to the brief.
- `git apply --check`, then `git apply`, clean on NEW at `e8a4953`. After that `git status` showed 7 modified
  files and 7 new paths: 15 files, as `READY_s321a.md` says.
- `SHA256SUMS_s321a`, 19 entries, every one checked (`logs/hashcheck_after_apply.txt`):
  - 16 entries are in the tree (14 code and test files, `docs/TODO_CONSOLIDATED.md`, and the R2 reply on
    main). **All 16 match in NEW.** The reply (`f53d66f6...cc68`) is unchanged on main, as READY says.
  - 3 entries are drafts that are not part of the diff (`package_s321a.diff`, `alert_length_s321a.sh`,
    `READY_s321a.md`). All 3 match in the s321a worktree.
- The clones were made twice (section 3, "Restart"). The apply and all 19 checks were repeated on the second
  NEW clone, with the same result.
- **Hand-landed check:** the package touches none of `agents/watcher_agent.py`, `gate12_launch.sh`, the parity
  gate script, `miner/` or `agent_manifests/` (handoff A7; `scripts/owner_land.py:86-87`, not re-read).
  `agents/watcher_loop.py` is not on that list. So `owner_land` can land it, after the proof.
- The three git-ignored dataset files that Step 1 suites need (`daily3.json`, `daily3_current.json`,
  `daily3-20260801T145551443433Z-513648160d35.json`) were copied with `cp -p` from the main tree into both clones
  and checked with `cmp`. Their contents were not opened or printed.

## 3. Suites and how they were run

**Which suites.** CLAUDE.md says a package that touches a shared path gets the full proof: "every test file and
diagnostic suite". This package touches `run_step3_full_scoring.sh` (Step 3), `scripts_coordinator.py` (the
coordinator) and `agents/watcher_loop.py` (WATCHER). So the list is:
- every `tests/**/test_*.py`: 210 in BASE, 217 in NEW (the 7 new ones are absent in BASE);
- `scripts/todo_landing_check.py` (core list);
- `scripts/diagnostics/e2e_step3_selftest.py`; `scripts/diagnostics/e2e_walk_forward_selftest.py --sections W`, then
  `--sections G --g-workers 1`;
- the two WATCHER mutant runners, `tests/s109b_watcher_fixes_mutants.py` and
  `tests/s109h_dispatch_nollm_notify_mutants.py` (`--work` inside the clone).
- Not run: the other mutant runners in `tests/` (`bench_switch_mutants.py`, `ch14_wave1_mutants.py`,
  `ch14_wave2_mutants.py`, `mutate_e2e_grader.py`): they guard Step 5, Chapter 14 and the grader, which the
  package does not touch. The capture, smoke and runner scripts in `tests/` that are not test files were not
  run either (`capture_*`, `smoke_*`, `gate_s172_prod_shape.py`, `run4_prelaunch_provenance_check.py`, and others).
- Every entry of `docs/PROOF_CORE_LIST.md` is a test file in the list above, so the core list is covered.

**How.** Two lanes, one per clone, one suite at a time in each lane. `~/venvs/torch`. Each pytest file ran in its
own process: `python3 -B -m pytest -q -p no:cacheprovider --basetemp=<outside the clone>`. `CUDA_VISIBLE_DEVICES=""`.
Each lane's PATH started with a shim folder whose `ssh`, `scp` and `rsync` refuse with exit 255. Tests that stub
these put their own folder first, so they were not affected. Time limit 2 hours per suite. Runner, list and logs:
`data/s325a/logs/` (`lane3.sh`, `suite_list.txt`, `suite_list_scripts.txt`, `tok.py`, `sampler.sh`, `compare.py`).
- **Process budget.** Each suite takes a weight (an estimate of its processes) from a shared budget of 24
  (`tok.py`). A suite that does not fit is deferred to the end of its lane. A deferred suite waits until it fits.
  Suites that fan out widely got 20 to 24, so they ran with nothing large beside them.
- **Script-style test files.** 107 of the test files are scripts that print their own gates from `__main__`. pytest
  collects nothing from them (rc 5, "no tests ran"). Each lane therefore ran a second pass that runs these 107 as
  `python3 -B -u <file>`, with the same isolation (`suite_list_scripts.txt`). The `test_s172_*` scripts got
  weight 13, so two never ran at once: concurrent S172 runs are known to flake on a free-space race.
- **Endpoint suite rule.** `tests/test_step23_runtree_endpoints_proof.py` and `tests/test_s57f_step23_fixup.py`
  each ran in their own pytest process, never combined with the history guard (`PROOF_NOTES_s316a.md`).

**Restart (harness fault, mine).** The first start (10:58) put each suite's basetemp inside its clone
(`<clone>/data/pt_<suite>`), as `docs/PROOF_CORE_LIST.md` describes. `data/` is not git-ignored. The endpoint
and s57f fixtures copy every tracked and untracked file of the clone (`_tree_files`,
`tests/test_step23_runtree_endpoints_proof.py:251-255`). So in NEW they copied the history guard's basetemp, and
then their own. NEW's endpoint suite took 180 s instead of 7 s. s57f grew `NEW/data` to 14 GB in 15 minutes before
I stopped it. This was not the package. I stopped both lanes at 11:33, deleted both clones, cloned again, applied
again, re-checked all hashes, and restarted at 11:35:45 with basetemp and TMPDIR outside the clones
(`data/s325a/pt/`, `data/s325a/tmpd/`). Every result below comes from the second start. The first start's logs
are kept in `data/s325a/logs/run1_aborted/`.
- Note for `docs/PROOF_CORE_LIST.md` (the owner's list; not changed here): a basetemp inside the copy is unsafe for
  any suite that copies the tree.

**Second harness fault, and the clean rerun (R pass).** Basetemp was outside the clones from 11:35 on, but
suites still leave their own output inside the clone (`data/`, `logs/`). The walk-forward self-test alone left
1.5 GB in `BASE/data`, with 7,581 symlinks and read-only folders. Later suites that copy or walk the whole tree
then failed or crawled:
- s57f and auto_proof in BASE: `RecursionError` in `shutil` copying, 18 and 21 errors, 9 and 10 minutes.
  In NEW they ran before the self-tests and passed (25 and 21) in 13 s and 34 s.
- both WATCHER mutant runners, in both copies: `RecursionError` (they copy the work tree).
- repo-walking scripts (`test_seed_domain_cursor_amendment.py`, `test_s172_window_anchor_brief_i.py:97`): 30 to 55
  minutes at 100 % CPU, walking about 185,000 copied `.py` files.
- My `rsync` shim refused the local rsync that the console cache swap uses (5 console suites, both copies). The
  rsync shim was removed at 16:13. `ssh` and `scp` shims stayed.
So at 18:50 I stopped both lanes. The clones were renamed `BASE_R` and `NEW_R`. A fourth runner (`lane4.sh`) then
runs `chmod -R u+w data logs`, `git clean -fdxq -e 'daily3*.json'` and `git checkout -- .` before every suite.
In NEW_R it then re-applies the package and checks all 16 in-tree hashes (`sha256sum -c`); a failed apply or hash
would be written as `PKG_APPLY_FAILED` or `PKG_HASH_FAILED`. The R list (`suite_list_R.txt`, 103 entries) holds:
every suite red in either copy (37), the two NEW-only reds, every script not yet run as a script in both copies (63),
and the endpoint proof for a clean confirmation. **For these suites the R result is the one that counts.** A suite
green in both copies in the first passes is not rerun.

## 4. BASE vs NEW

STATUS: INTERIM (18:55). The R pass is running. Tables are final only after section 9's update.

**Package suites and the brief's named suites** (NEW; BASE has no such file unless named):

| Suite | BASE | NEW | Expected |
|---|---|---|---|
| `tests/test_step3_history_guard.py` (alone) | absent | **140 passed**, 910 s | 140 passed (READY) |
| `tests/test_step23_runtree_endpoints_proof.py` (alone) | 19 passed, 7 s | 19 passed, 8 s | see section 5 |
| `tests/test_s57f_step23_fixup.py` (alone) | harness errors (R pass) | 25 passed, 13 s | see section 5 |
| `tests/attack_s293a/test_s293a_attacks.py` | absent | 4 passed, 1 failed (A2) | 4 passed, 1 failed (A2) |
| `tests/attack_s299a/test_s299a_attacks.py` | absent | 4 passed, 7 failed (all `test_b3_reply_line_reference...`) | 4 passed, 7 failed |
| `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` | absent | 11 passed | 11 passed |
| `tests/test_dataset_histories.py` | absent | 60 passed | 60 |
| `tests/test_s295a_lock_and_trap.py` | absent | 3 passed | 3 |
| `tests/test_s297a_run_dir.py` | absent | 8 passed | 8 |
| `tests/test_s50c_c5_c1.py` | 8 passed | 8 passed | 8 |
| `tests/test_item4b_input_binding.py` (script) | R pass | R pass | 34/34 gates (s287a) |

**Core list** (`docs/PROOF_CORE_LIST.md`), BASE / NEW: `todo_landing_check` pass / pass; `why_report_flags` 32 / 32;
`switch_check` 15 / 15; `registry_repair` 5 / 5; `registry_ll_register` 8 passed 1 failed / the same (R pass);
`b39` 4 / 4; `b106` 20 / 20; `b107` 26 / 26; `step23_auto_proof` harness errors / 21 passed (R pass);
`watcher_dispatch_nollm_notify` 35 / 35; `watcher_retries_zero_r18` 32 / 32; `benching_switch` 30 / 30;
`r19_score_carryover` 17 / 17; `walk_forward_gate_core` 28 / 28.

**Diagnostic suites**, BASE / NEW: `e2e_step3_selftest` 18/18 / 18/18; walk-forward W 108/108 (4257 s) /
108/108 (4481 s); walk-forward G 86/86 (2106 s) / 86/86 (1922 s); s109b and s109h mutant runners: harness
`RecursionError` in both (R pass).

## 5. Expected reds

(filled after the R pass)

## 6. Findings

**F1 (differential, NEW only): five gates of `tests/test_item4c_history_binding.py` go red.** First pass:
BASE 65/68 gates, NEW 60/68. The three reds in both copies were `G0.step5_off_identical`,
`G2.compare_children_get_step3_binding` and `Z.no_py_under_data` (the last one is the polluted clone). Red in NEW
only: `G1.refused_step3_leaves_no_record`, `G1.preload_missing_source_leaves_no_record`,
`G1.preload_readonly_ramdisk_leaves_no_record`, `G1.python_local_fail_leaves_no_record`,
`G2.phase6_refusal_publishes_no_record`.
- What the five check (`tests/test_item4c_history_binding.py:691-717`, `:232-238`): after a refused Step 3 start,
  Step 5 with `--step2-apply on` must refuse, must write nothing, and its output must name the "binding record".
- What NEW does: Step 3 exits non-zero as before; the record is removed as before; Step 5 still exits 1 and
  writes nothing. But Step 5 now stops earlier, at "Step 2 config refused (--step2-apply on): [Errno 2] No such
  file or directory: '<scratch>/...'". The words "binding record" are not in its output, so the gate is red.
- Why: the package's Step 3 now deletes `survivors_with_scores.json` whenever it exits non-zero
  (`run_step3_full_scoring.sh:118-131` in NEW, s295a; attack s293a A3/A4; Beta R1 finding 3). The gate then hands
  Step 5 a result file that no longer exists (`tests/test_item4c_history_binding.py:711`).
- That the missing file is `survivors_with_scores.json` is read from the code. The error text is cut at 240
  characters by the gate (`:238`) and the scratch tree was removed, so the file name is **UNVERIFIED** by
  direct read.
- Meaning: the safety property these gates protect still holds in NEW (Step 5 refuses, writes nothing). The
  gates' expected reason is stale against the package's new behaviour. The suite was last run in s255a: 67/68,
  only `G0.step5_off_identical` red, "red on clean main too" (`READY_s255a.md:125`). That was before s295a added
  the delete-on-failure. `READY_s277a.md:76` and `READY_s287a.md:90` say item4c was not run again. The READY
  files of s295a, s297a, s300a, s316a and s321a give no item4c result (`/bin/grep -n item4c`; s297a names the file
  only as a stand-in source, `READY_s297a.md:56-57`).
- It is still a differential red that is not on the expected list. To be confirmed in the R pass.

(further findings after the R pass)

## 7. Time, processes, memory, pauses

(filled after the R pass)

## 8. Verdict

(filled after the R pass)


## 9. Lead verdict (2026-12-13, Team Alpha lead; replaces the unfilled sections 4-8 for the verdict)

s325a stopped at 19:45 on 2026-12-12 with sections 4-8 unfilled. Its tally could not be reused:
its runners (`data/s325a/logs/lane.sh`, `lane3.sh`, `lane4.sh`) name a run from the file path only,
so a file's pytest run and its script run share one name in `lane_events.txt`, and about 51 files
ran as scripts on one side only (owner proof rule 3, 2026-12-12 20:59). The lead finished the proof
on 2026-12-13 with scripts, nohup, no agent (owner 06:54). Owner rulings 06:54, 08:35 and 10:14 are
in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored). Nothing here
measures hit rate.

**Package and base.** `package_s321a.diff` sha256
`c85a3ff73bbdfd6705900e32847746e5b1619a50f929a3ae4d2dfe2d3c83c6fd`, built on `e8a4953`. Main is
now `0129490`; between the two only `docs/TODO_CONSOLIDATED.md` line 147 changed among the package's
paths, and the package's TODO hunks are at lines 2 and 362: `git apply --check` on a clone of
`0129490` rc 0, no rebase. All 16 in-tree hashes of `SHA256SUMS_s321a` match in every NEW copy.

**Clones** (all at `e8a4953`; NEW = + package; basetemp and TMPDIR outside the clone; CUDA hidden;
ssh/scp refused by a shim):
- `~/tfm_worktrees/onedata-land-20261212/{BASE,NEW}` (made 2026-12-12 19:49; seeded
  `data/seed_sibling.txt` for land_defaults). These held none of the three git-ignored dataset files.
- `~/tfm_worktrees/onedata-alone-20261213/{BASE5,NEW5,BASE6}` (2026-12-13), with the three dataset
  files `daily3.json`, `daily3_current.json`, `daily3-20260801T145551443433Z-513648160d35.json`
  copied with `cp -p` from the main tree (cmp equal, contents not opened). NEW5 also holds the two
  test fixes below. BASE6 = `e8a4953` + only the two fixed test files.

**Runners** (`~/tfm_worktrees/_briefs/20261211/`, sha256): `lead_sc_both.py` `f1a89de5ea69d590f86b342ea66111e68dda1b47065e1a41a386e8854f4673a1`;
`lead_land_compare13.sh` `af1a1f8a7a485d5b3b435b19476b2f7c9d6986bc6c4522c3f451d1484018b07c`;
`lead_clones13.sh` `7e1eed58f25a4870cf479cdb8b29abf79240aa0c730650a8e95573e73a5cee79`;
`lead_alone13.sh` `732819a8478b1a2343ecf34f4b120bc9fbb75f6bc143c6fa7eb637641e1e9059`;
`lead_after13.sh` `9757e2e47f346a1f3a6a4aa026478ed5206b4604d29aee445d7142af2d514a83`;
`lead_testfix13.py` `4fb506955aef5d2a0cc6079fc40f8546a762a41e10c8a4d3c7e805bd9eff83e1`;
comparison `lead_cmp13.py` `7be70b8463dd604063a0ecfd79c355981f0bab23113c31ef9e29f0e834bacc0a`
(rc per side, then the set of failing lines with paths, digits and side names masked).

### 9.1 What ran

| Step | When (2026-12-13) | What | Result |
|---|---|---|---|
| land_defaults `--part single` | 12-12 20:01-20:51 | BASE+NEW side by side, nothing else running, strace | **104/104 gates, mutants 13/13, both sides** |
| a1 | 07:01-08:10 | every `tests/*.py` s325a ran as a script (110 files), as a script on both sides, 24-token budget | 70 green both; 21 same red; 19 flagged, explained in 9.2 |
| a2 land_defaults `--part compare` | 08:12-09:27 | BASE+NEW side by side, alone, strace, 4500 s limit | all five arms rc 0; **29/29 CMP gates PASS on both sides**; mutant phase **timed out on both sides** at the 4500 s limit (rc 124). No FIFO hang. Owner 10:14: 29/29 is enough, no rerun |
| a3 | 09:28-10:03 | 11 suites, one at a time, BASE5 vs NEW5 | see 9.2 |
| base6 | 10:03-10:25 | the two fixed tests in BASE6 alone | s109f 42/42; item4c 66/68, mutants 61/61 (= BASE5) |
| solo | 10:25-10:36 | rig_seam and d6_integration_repair in BASE5 alone, then in NEW5 alone | **green on both sides** |
| p4clean | 10:36-10:44 | phase4 family, BASE5 vs NEW5, NEW5's package hidden from `git status` (assume-unchanged + `.git/info/exclude`; status lines 0; restored after, hashes OK) | phase4_coordinator green both; d1_engine, d1_workflow, d2, d5 same red both |

**Correction (2026-12-14, lead; owner 2026-12-14 11:32, 11:41).** Row a2 above says **29/29 CMP gates**. The kept logs print **25** `[PASS] CMP.` lines and no FAIL in each copy (`onedata-land-20261212/logs/compare13_BASE.log`, `compare13_NEW.log`, counted 2026-12-14 11:32); 25 is what `compare_part` prints (`tests/test_ch14_diag_land_defaults.py:1054-1100`, unchanged since `c832b4f`). The owner's 10:14 word was given on the miscounted figure; the d1 proof of 2026-12-14 printed 25 as well.

Logs: `onedata-land-20261212/logs/` (single, compare13), `onedata-land-20261212/logs13_sc/`
(a1: `cmp_final.txt`), `onedata-alone-20261213/logs/` (a3, base6, solo_base5, solo_new5, p4clean,
`cmp_a3.txt`, `cmp_p4clean.txt`, `after13.txt`).

### 9.2 Every BASE/NEW difference, and its disposition

1. **F1, `tests/test_item4c_history_binding.py`** (a1: BASE 65/68, NEW 60/68). Package-caused,
   stale expectation. Five gates (G1.refused_step3_leaves_no_record,
   G1.preload_missing_source_leaves_no_record, G1.preload_readonly_ramdisk_leaves_no_record,
   G1.python_local_fail_leaves_no_record, G2.phase6_refusal_publishes_no_record) expected Step 5 to
   refuse naming the "binding record". With the package, Step 3 removes `survivors_with_scores.json`
   on every non-zero exit (s295a), so Step 5 refuses earlier, on the missing result. Step 5 still
   exits 1 and writes nothing in all five. **Fixed in the test (owner 08:35, option 2)**: new
   `refused_stale()` accepts either refusal; the "missing result" one only when the file is really
   gone; each gate's own record-removal check is unchanged. After the fix: BASE5 66/68, NEW5 66/68,
   BASE6 66/68, mutants 61/61 on all three, the same two reds everywhere (below).
2. **F2, `tests/test_step2_recheck_inputs_s109f.py`** (a1: BASE 42/42, NEW 39/42; S3-GOOD,
   S3-MISSING, S3-ON-SKIP rc 127). Test harness: the test runs only the Step 3 block from the
   "[s57f B-1] allow-list" line to "Job execution complete"; in NEW that block calls `_r3_sha` and
   `_step3_run_dirs`, which the package defines above it. **Fixed in the test (owner 08:35)**: new
   `_fn_defs()` copies those definitions, as written in the script, in front of the block; a name
   the script lacks is skipped. After the fix: 42/42 in BASE5, NEW5 and BASE6.
3. **phase4_coordinator** (a1: BASE 0, NEW 1, "unexpected changed .py files"). Proof-method
   artifact: the test reads `git status --porcelain` (`tests/test_s172_phase4_coordinator.py:1626-1628`),
   and NEW held the package uncommitted. With the status made clean as on main after landing: green
   on both sides. The same message inside NEW's d1_engine, d1_workflow, d2 and d5 is gone in p4clean;
   those four stay red with identical failing lines on both sides: pre-existing.
4. **rig_seam_probe_controller, d6_integration_repair** (BASE 1, NEW 0 in a1 and in a3). Run with
   the other side beside it, BASE's mutant control failed (rig_seam) and BASE saw stub workers that
   outlived the suite (d6). Each side alone: green on both. Interference between the two copies,
   not the package.
5. **Dataset-file reds** (a1, same on both sides): with the three dataset files present (a3),
   phase6_p05_dataset_authority and step1_search_record_stage1 are green on both sides;
   miner_seed_start, run4_routing_patch and seed_domain_cursor_amendment are red the same way on
   both sides.
6. The other a1 rows flagged by the comparison differ only in masked noise (temp names, run ids,
   dict and set order): the same red on both sides.

**Pre-existing reds (same on both sides, recorded, not rerun; owner rule 2):** item4c
G0.step5_off_identical and G2.compare_children_get_step3_binding; the a1 same-red rows; d1_engine,
d1_workflow, d2, d5; miner_seed_start; run4_routing_patch; seed_domain_cursor_amendment;
admission_stall and the other test_s172 rows of `cmp_final.txt`.

### 9.3 Verdict

**READY TO LAND, as package_s321a plus the two test fixes (17 files) and four records.** No
difference between BASE and NEW is left that the package causes in the code: F1 and F2 were stale
tests, now fixed and shown neutral on main (BASE6); the rest are the proof's own setup.
Not proven here: real rigs (ssh refused), hit rate, the land_defaults compare mutant tally (timed
out on both sides; owner 10:14 accepted the 29/29 gates). Owed: tell Beta of the two test-file
changes in the next exchange (owner 08:35).

| File | sha256 |
|---|---|
| `tests/test_item4c_history_binding.py` (lead fix) | `d6006e6e8219d1e86440c45874af3487f0e6b56f3049d2bd4dc4a911538afb1c` |
| `tests/test_step2_recheck_inputs_s109f.py` (lead fix) | `0332255d8865264ff4959ca4556551acbabc7c798487666cdf44e5084f95e03a` |
