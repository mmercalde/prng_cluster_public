# s289a: fresh-copy proof of the B94 package on current main, 2026-12-11

Started 18:38 PST, finished about 22:25 PST (VM101 `date`).

No code was changed. Nothing was committed, pushed, landed or launched. No GPU, host or network was used. Nothing here measures pool hit rate.

## Prior record

**Searches run** (in this worktree, at `5aea377`):
- `/bin/grep -rln 'B94\|s253a\|package_s253a'` over `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/PROJECT_FILE_CATALOG.md`, `docs/exchange/`.
- `/bin/grep -rln 'fresh-copy proof\|fresh copy proof'` over `docs/TODO_CONSOLIDATED.md` and `docs/exchange/`.
- `/bin/grep -n` for `B94` in `docs/TODO_CONSOLIDATED.md`, `docs/exchange/LEDGER.md`, `docs/exchange/DEFERRED.md`.
- Read: handoff `docs/TFM_SESSION_HANDOFF_20261211_COMBINED.md` sections A2, A5, A7, A9; `READY_s278a.md` (worktree `20261211-095416-s278a`) Prior record and sections 3 to 6.

**Documents that already decide or record the subject:**

| Document | What it settles |
|---|---|
| Handoff A2, Step 5 / B94 row | Beta R3 (last round) landed `a7e0e8a`, no live objection; next step is this fresh-copy proof, owed: `test_ch14_diag_land_defaults.py` and the whole walk-forward self-test |
| Handoff A5, "Step 5 / B94" | Owner: option D with the one-line regrade fix, attack, Beta's last round (12-11 07:10) |
| Handoff A7 | Fresh-copy proof before landing code; landing by `owner_land`; hand-landed list |
| `READY_s278a.md` section 3 | The diff sha256 and the 14 file hashes checked here |
| `READY_s278a.md` section 5 item 3 | The two owed suites |
| `docs/TODO_CONSOLIDATED.md:308` | Row B94 |
| `docs/exchange/LEDGER.md:136,140,143` | X-B94-COMPARE R1, R2, R3 |
| `docs/exchange/DEFERRED.md:37,45` | Deferred Beta points of R1 Q8 and R2 Q6 |
| `docs/exchange/from_beta/X-B94-COMPARE_R3_BETA_REVIEW.md:42,63` | Q3 suggestion and Finding 2 (same-second retry); open for Michael (handoff A2) |

| Item in this report | Label |
|---|---|
| Hash check of the 14 files on `5aea377` | NEW |
| BASE vs NEW suite counts on `5aea377` | NEW |
| Hand-landed check | ALREADY RECORDED (`READY_s278a.md` section 3, on `336063b`); re-checked here on `5aea377` |
| Q3 / Finding 2 | ALREADY RECORDED (Beta R3; handoff A2). Not tested here |

No CHANGES A RULING item. **Not searched:** the host, ser8 archives, the private repository, project files not in the repository, `logs/e2e_session/` ruling file (git-ignored, main tree only).

## 1. Commit proved on

Both clones: `git clone --no-hardlinks /home/michael/distributed_prng_analysis`, HEAD `5aea37721e3e5d4f6c36c405351935b02f2081cd` (main, 2026-12-11).

Clones were placed in this worktree's `data/s289a/` (not `/tmp/s289a`): the walk-forward driver refuses any output under `/tmp` (`scripts/diagnostics/e2e_walk_forward.py:113`, FORBIDDEN). Only the diff and a path list were in `/tmp/s289a`.

## 2. The package and the hash table

- `package_s253a.diff` copied from worktree `20261211-095416-s278a`: sha256 `4128562adc55bca1c144634677d8c350f5061842ea0f03b8543873db3fe240d5`. Matches READY section 3 in full.
- `git apply` in NEW: rc 0 (184 trailing-whitespace warnings, all in added lines; nothing skipped). 72 paths.
- **All 14 code and test files match READY section 3 byte for byte (14 of 14 sha256 equal)**, checked right after `git apply` and again with `sha256sum -c` after all runs.
- `git diff --stat 336063b HEAD -- <the 14 paths>`: empty. None of the 14 paths changed on main between `336063b` and `5aea377` (5 commits between them).
- The 14 files are 3 code files (`meta_prediction_optimizer_anti_overfit.py`, `scripts/diagnostics/e2e_step5_shim.py`, `training_health_check.py`), 8 modified test files and 3 new test files. The brief says "the 10 modified and 3 new" test files; READY section 3 names 8 modified test files. All 11 test files READY names were run.

## 3. Hand-landed check

None of the 72 paths in the diff is hand-landed. Checked by script against `HAND_LANDED_FILES` and `HAND_LANDED_DIRS` (`scripts/owner_land.py:86-87`: `agents/watcher_agent.py`, `gate12_launch.sh`, `scripts/gate12_parity_gate.py`, `miner/`, `agent_manifests/`) and the 10 entries of `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`, parsed from the NEW clone). Hits: none.

## 4. Suite results, BASE vs NEW

Two lanes side by side, one per clone, one suite at a time in each lane, `~/venvs/torch`. pytest with `-p no:cacheprovider --basetemp=<clone>/data/pt_<suite>`. Logs in `data/s289a/logs/{BASE,NEW}/` of this worktree (removed at the end with the clones; the counts below are copied from them).

| Suite | BASE (`5aea377`) | NEW (package) |
|---|---|---|
| `tests/test_b94_compare_failure_paths.py` | absent (new file) | 26 passed |
| `tests/test_b94_held_sidecar.py` | absent (new file) | 86 passed |
| `tests/test_b94_pair_restore.py` | absent (new file) | 88 passed |
| `tests/test_benching_switch.py` | 30 passed | 30 passed |
| `tests/test_ch14_diag_wave1.py` | 37 passed | 37 passed |
| `tests/test_ch14_diag_wave2.py` | 37 passed | 37 passed |
| `tests/test_flag_model_binding.py` | 60 passed | 60 passed |
| `tests/test_r19_score_carryover.py` | 17 passed | 17 passed |
| `tests/test_step5_old_vmap_guard.py` | 33 passed | 33 passed |
| `tests/test_s115_step5_split_seed.py`, first run | 1 collection error | 1 collection error (same) |
| `tests/test_s115_step5_split_seed.py`, rerun with `PYTHONPATH=tests` | 9 passed | 10 passed (the package adds mutant `SM9_parent_named_path_ignored`) |
| `tests/test_ch14_diag_land_defaults.py --part single` (script, whole) | 104/104 gates, mutants 13/13, rc 0, 2574 s | 104/104 gates, mutants 13/13, rc 0, 2639 s |
| `tests/test_ch14_diag_land_defaults.py --part compare` (script, whole) | 36/36 gates, mutants 2/2, rc 0, 6508 s | 36/36 gates, mutants 2/2, rc 0, 6495 s |
| Walk-forward self-test W (`scripts/diagnostics/e2e_walk_forward_selftest.py --sections W`) | 108 of 108, rc 0, 1787 s | 108 of 108, rc 0, 1788 s; same 108 gate names as BASE |
| Walk-forward self-test G (`--sections G --g-workers 1`) | 86 of 86, rc 0, 988 s | 86 of 86, rc 0, 892 s; same gate names as BASE |

The s115 collection error is my invocation, not the package: `ModuleNotFoundError: No module named 's115_step5_tree'` in both clones (the file imports `tests/s115_step5_tree.py` as a top-level module). s253a's evidence gives 10 passed for it (`probe_s253a/evidence/suite_s115.txt`). Rerun with `PYTHONPATH=tests`.

`test_ch14_diag_land_defaults.py` is a script with `--part single|compare` (`:1284-1290`); pytest collects nothing from it (rc 5). Both parts were run whole as scripts, as s253a did (`probe_s253a/evidence/suite_land_single.txt`, `suite_land_compare.txt`: 104/104 and 36/36).

Timing note: VM101's load average was 27 to 44 during these runs (other agents running too). Step 5 runs took 150 to 1060 s each against 6 to 83 s in s253a's evidence. No gate failed on time.

## 5. Differential reds

**None.** Every suite that exists in both clones gives the same result in both. The only count differences are tests the package adds: the three new B94 files (200 tests, all pass) and s115's new mutant `SM9` (9 to 10 passed). W and G gate names are identical in BASE and NEW (sorted lists diffed).

After all runs, `git status` in BASE shows only the run output under `data/`; in NEW only the package's 14 files and its `docs/drafts/` records. No test changed a tracked file.

## 6. Pre-existing reds

**None in these suites.** The only red seen, the s115 collection error, was my invocation (no `PYTHONPATH=tests`), the same in both clones, and gone on rerun.

## 7. Process count and memory

**I broke the process limit of 10.** A sampler (every 0.2 s) counted every process below my lane scripts; it logged each new peak only, not how long it lasted.

| When | What ran | Python processes | All processes (with lane shells) |
|---|---|---|---|
| 18:39 to 19:30 | both lanes: pytest files, then `land_defaults` | 8 | 14 |
| 21:17 to 21:37 | both lanes: walk-forward W side by side | 12 | 16 |
| 21:48:21 | both s115 reruns side by side | **31** | **34** |
| 21:52 to 22:23 | G alone, one clone at a time | no new peak above 31 (the sampler logs only new highs) | no new peak above 34 |

Cause of the 31: `tests/test_s115_step5_split_seed.py:413` starts all its jobs at once (`ThreadPoolExecutor(max_workers=len(jobs))`), each a child Python, and I ran the two clones' copies at the same time. I did not read the test's fan-out before sizing the lane. The W lanes also went over 10. Free memory before each batch was 16 to 18 GB available (`free -g`); I did not sample memory at 21:48. No out-of-memory kill was seen (all runs ended rc 0). Note for the next brief: one s115 run needs about 15 processes.

## 8. Verdict

**READY TO LAND.** On `5aea377` the package applies cleanly, its 14 files match READY section 3 by hash, none of its 72 paths changed on main since `336063b` or is hand-landed, and every suite gives the same result with and without it; the owed long suites pass in full (`land_defaults` 104/104 and 36/36, walk-forward W 108/108 and G 86/86).

Limits of this proof:
- It shows the package does not break these suites on current main. It does not measure hit rate, does not test on GPU, rigs or a live resume.
- Beta R3's Q3 / Finding 2 (same-second retry replaces the earlier run's evidence) is not tested here. It is still Michael's call: fix first or its own row (handoff A2).
- The landing must also copy the records READY section 3 lists outside the diff, and change `docs/TODO_CONSOLIDATED.md` in the same commit (handoff A6; `scripts/todo_landing_check.py`). Not checked here.
- Checked only the suites the brief names. Other suites that import the changed modules were not run (UNVERIFIED).

## 9. Clean-up

Clones, logs and sampler were under this worktree's `data/s289a/` and were removed at the end, with `/tmp/s289a`. Only this report remains.
