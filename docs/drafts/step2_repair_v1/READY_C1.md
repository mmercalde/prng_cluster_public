# READY: Step 2 repair C1, the launcher `run_scorer_meta_optimizer.sh` (2026-11-22)

> **Revision 2, 2026-11-22, under the owner direction of 20:37–20:46** (verbatim in `~/distributed_prng_analysis/logs/skipsw_session/OWNER_DIRECTION_e2e_20261122.txt`): one thin path end to end, done correctly, expecting revision; nothing hard-coded that may later move; shortcuts recorded as anchored TODOs.
> - **The one threshold C1 had introduced is now configurable.** The collection minimum is `--min-collected N`, default `TRIALS`, so strict unless set.
> - **Every known shortcut and hard-code in the Step 2 path is an anchored `TODO(step2-e2e)`:** in the shell, and for the files C1 does not edit, in §5.
> - **Tests:** 15 of 15 cases, 10 of 10 mutants.
> - §1–§4 describe revision 1 (its sha256s and counts) except where marked. §5 records revision 2.

**Summary:**
1. **Done, uncommitted.** Step 2 no longer converts anything.
   - The NPZ auto-conversion block is deleted (F1). That also deletes the `mv` over the finalizer's symlink (F2).
   - In its place, a fail-closed check refuses the run (exit 3) before anything is preloaded, unless all of these hold:
     - `bidirectional_survivors_binary.npz` is the finalizer's symlink into the current generation;
     - that generation passes the finalizer's own validation;
     - the NPZ's sha256 equals the sidecar's `artifact_sha256`.
2. **F10:** the collector now gets `$TRIALS`. The shell exits 4, and writes no `optimal_scorer_config.json`, when any of these is true:
   - fewer than `TRIALS` of this study's trials come back;
   - a result does not belong to this study;
   - a trial comes back twice;
   - no trial has a finite value.
3. **Tests:** `tests/test_step2_launcher_c1.py` passes 15 of 15 cases and kills 10 of 10 mutants at revision 2 (revision 1: 13 and 8). The fixture is a copy of run H's own generation. The converter, dispatcher, collector transport, ramdisk, `scp` and `ssh` are stubbed. No network, rig, GPU, `/dev/shm` or main-tree write.
4. **Two additions beyond the plan's F1 text, both small (Q2):**
   - The **localhost ramdisk copy**, which the trials actually read, must hash to the same `artifact_sha256`. Without this the check binds the tree, not the data scored. Mutant MS3 shows a stale ramdisk copy would otherwise be scored, with exit 0.
   - The **venv activation and the argument parsing moved to the top**, so the check runs under the venv and a bad `TRIALS` value (exit 2) stops before any preload.
5. **Left out, and why (Q1):** F9(a), the code push to three hardcoded IPs, and F11, the broken `--legacy-scoring` branch. The plan's C1 row lists both; your brief named only F1, F2 and F10. Both are unchanged.
6. **Q2 of the C2 hand-off is done:**
   - Self-test check C now exercises the raised counter through a real `IndexError` inside `run_trial`.
   - The new check C2 shows that rows ≤ `sample_size` now score.
   - Result: 9 of 9 PASS on this tree. On a copy of HEAD's worker only C2 fails, as it should.
7. **Yardstick:** none of this is a hit-rate result. These are input-binding and completeness repairs to a step that reads no draws.

**Questions for the lead:**
- **Q1.** Fold F9(a) (delete the code push) and F11 into C1 before Beta, as plan §3 lists them? Or leave them for C3? Today the launcher still runs `scp` of three code files to `192.168.3.120/.154/.162` and ignores failures.
- **Q2.** Keep the two additions in summary item 4, or drop them?
- **Q3, a 0-row generation passes.** The main tree's current generation is valid and has **0 rows** (checked read-only: `gen-20261120T032801611651Z…`, `row_count` 0). After C2, every trial on it would score the reject value −1.0, which is finite, so the run would exit 0 with a config. Should Step 2 refuse `row_count == 0`, or refuse an all-rejected study? I added neither. It is an include or exclude rule, so it is the owner's call.

- **Author and scope:** agent 3, Team Alpha, worktree `/home/michael/tfm_worktrees/step2-repair`, branch `step2-repair` at `41ad509`. Uncommitted.
- **What was not touched:** the rigs, the main tree, `~/miner_staging`, `miner/`, `agents/`, `agent_manifests/`, and `tests/test_s172_staging_partb.py`. `agents/` and the manifest were read only.
- **How it ran:** CPU only, one test pass at a time.
- **Not done, as briefed:** C3, C4, C5 and any wiring into Steps 3 or 5.

## Prior record

**Searches run** (worktree at `41ad509`; `/bin/grep -l -E -i`, then the hits read):

| # | Pattern | Scope | Read |
|---|---|---|---|
| P1 | `auto.?conversion\|convert_survivors_to_binary\|run_scorer_meta_optimizer` | `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`, `docs/exchange/` | `PROPOSAL_NPZ_Auto_Conversion_Step2.md:1-30` (the block's origin, 2026-01-19); `BACKLOG.md:411-415`; `from_beta/X-SKIP-F1_R1_BETA_REVIEW.md:55` (a converter anchor on another subject) |
| P2 | `D3\.0-B` | same | `BACKLOG.md:250-285` (§12) |
| P3 | `collect_scorer_results\|F10\b` | same | `CHAPTER_3_ALIGNMENT_AUDIT.md` F10 `:257-275`; `CHAPTER_CORRECTIONS_REPORT_20261111.md:95`; `CHAPTER_9_AUDIT.md:58` |
| P4 | `ramdisk.*(stale\|existence\|already loaded)\|verify_ramdisk_files` | same | `PROPOSAL_Unified_Ramdisk_Steps_3_and_5_v1_1.md:129`, `:258` ("stale data risk"); `CHAPTER_9_ADDENDUM_v2_2_0.md:106`, `:123` |
| P5 | audit F1, F2, F11 | `docs/CHAPTER_3_ALIGNMENT_AUDIT.md` | `:36-85`, `:277-296` |
| P6 | the step's success test; parsing of the shell's output | `agent_manifests/scorer_meta.json`, `agents/*.py`, `*.py` (read only) | no consumer parses the changed text; WATCHER launches the step with no `cwd=` (`agents/watcher_agent.py:2894-2902`) |
| P7 | the C2 search set | as in `READY_C2.md` | — |

**Documents that already decide or record these items:**
- Chapter 3 alignment audit F1, F2, F10 and F11.
- `BACKLOG.md` §12: D3.0-B, Beta 2026-08-02, "Do not invoke the legacy converter until D3.0-B closes".
- The plan: §1 F1, F2, F9, F10, and the B1 residual; §3 C1.
- `PROPOSAL_NPZ_Auto_Conversion_Step2.md`: the deleted block's design, Beta-approved 2026-01-19 (header of the old script).
- `CHAPTER_CORRECTIONS_REPORT_20261111.md:95`.

**Labels:**

| Item | Label |
|---|---|
| Deleting the auto-conversion block (F1) | **ALREADY RECORDED** (audit F1; plan C1). It **removes a Beta-approved block** (2026-01-19); plan C1 marks it **NEEDS BETA**. It does **not** close D3.0-B: the converter and its `java_lcg` default (`BACKLOG.md:253-257`) are untouched. It only makes Step 2 stop calling it |
| F2 | **ALREADY RECORDED**; closed by the deletion |
| F10 count gate | **ALREADY RECORDED** (audit F10; plan F10). **NEW** detail: results are bound to the study by `trial_id`, `optuna_trial_number` and params, and foreign or duplicate results fail the run |
| Localhost ramdisk copy bound to the generation | **NEW** as a check. The stale-data risk is recorded as a design consideration (`PROPOSAL_Unified_Ramdisk_Steps_3_and_5_v1_1.md:129`, `:258`); the content gap was raised in the readiness note §3.4 [UNVERIFIED as governed] |
| Venv activation and argument parsing moved up | **NEW** (ordering only) |
| A 0-row generation passes the check (Q3) | **NEW** as a measured fact |
| Changes a ruling | **none**. Nothing is removed from the search space; the objective is untouched; constant-skip rows are not filtered; no include/remove rule was added |

**Not searched:** the ser8 archives, the private repository, project files outside the repository, the changelog and `apply_s*.py` corpora, and the rig trees.

## 1. What changed

### 1.1 `run_scorer_meta_optimizer.sh`

- **sha256:** HEAD `d61ab4d8…2e582e` → `b0cc8948…2cf0`.
- **Diff:** `data/step2_c1/C1_run_scorer_meta_optimizer.diff` (sha256 `d1193e44…7e03`). It adds 92 lines and removes 144.

| Item | Change | Lines (new file) |
|---|---|---|
| F1 / F2 | Deleted: the auto-conversion block (old `:1-156`), with `get_remote_nodes`, `convert_to_npz` (the converter call and the `mv`), `distribute_npz` (the NPZ `scp`) and the `-f` / `-nt` triggers. Kept: `set -euo pipefail` and the ramdisk preload, unchanged | `:1-20`, `:59-72` |
| Input binding | `python3 -m utils.step2_input_check --root .` before any side effect; exit 3 on refusal | `:52-57` |
| Ramdisk copy | after preload, the same check with `--also-copy "${RAMDISK_DIR}/${SURVIVORS}"`; exit 3 on mismatch | `:74-82` |
| Order | venv `source` moved to `:16` (was after the block); argument parsing moved to `:22-50`; `TRIALS` must match `^[1-9][0-9]*$`, else exit 2 | `:16`, `:22-50` |
| F10 | collector rewritten as a quoted heredoc taking `STUDY_NAME STUDY_DB TRIALS` as argv: `collect_scorer_results(trials)`; results bound to the study; exit 4 when trials are missing, foreign, duplicated, or none is finite; otherwise `study.tell` and the config written atomically (temp file plus `os.replace`), with content as before (`best.params`) | the `python3 - … <<'PYEOF'` block |
| Unchanged | the rig code push (`scp` to three hardcoded IPs), the `--legacy-scoring` branch with its missing `\` (F11), `generate_scorer_jobs.py` and `scripts_coordinator.py` invocations, `SAMPLE_SIZE` (F13, C4) | — |

### 1.2 `utils/step2_input_check.py` (new, sha256 `05c7f121…930e`)

Read-only. It writes, converts, copies and repairs nothing.

1. **The alias** must be the finalizer's: the link text is exactly `.s172_accumulator/current/bidirectional_survivors_binary.npz`, the form `_bootstrap_root_aliases` creates (`utils/run_finalizer.py:1400-1403`).
2. **The current pointer** must pass the finalizer's own tip check, `_validate_current_pointer` (`:1113-1174`). That covers:
   - a relative, direct child of `generations/`;
   - named `<generation_id>--<sidecar_sha256>`;
   - the stored sidecar hashing to that sha256;
   - the sidecar's `generation_id` matching the name.
   The sidecar is read with `_read_sidecar` (`:863-882`), which also validates its schema.
3. **The alias** must resolve to the generation's canonical NPZ, which must be a regular file.
4. **The NPZ's sha256** must equal the sidecar's `artifact_sha256`.
5. **Each `--also-copy`** must be a regular file with the same sha256.

**Names and validators are imported from the finalizer, not restated.** Three of them are private (`_validate_current_pointer`, `_read_sidecar`, `_sha256_file`); Beta Q3 asks about that.

**Output:**
- exit 0 prints one JSON line: `generation_id`, `artifact_sha256`, `sidecar_sha256`, `row_count`, `run_id`, `npz_realpath`;
- exit 3 prints `STEP2 INPUT REFUSED: …` on stderr.

**Read-only runs on real trees:**
- **Run H:** exit 0, `gen-20261122T223747461976Z…`, `3f6a884d…82d0`, 12,156 rows. With `--also-copy` of the bundle copy, also 0.
- **Main tree:** exit 0, `gen-20261120T032801611651Z…`, **0 rows** (Q3).

### 1.3 Self-test (Q2 of the C2 hand-off)

`scripts/diagnostics/step2_diagnostic_harness_selftest.py`, sha256 `15dfffe2…b3b3` → `0c95935e…d22b`. The harness itself is unchanged (`ca642042…d4dc`).
- **C:** a 500-row slice whose `skip_mode` array is cut to 10 rows, 2 trials. `load_data` does not check array lengths, so `run_trial` raises `IndexError` in the child. Asserted: both trials `raised` with `IndexError`, `run_record.counts.raised == 2`, and `raised 2` in stdout.
- **C2 (new):** 500 rows at sample 5000. Asserted: status `scored`, no error, a finite objective other than −1.0, the mask's kept count equal to the record, and `raised 0`.
- **On this tree:** 9 of 9 PASS (`data/step2_diag_selftest_3ynf5rrh/selftest_result.json`).
- **On a copy of HEAD's worker** (`data/step2_c2/head_worker_tree/`, `scorer_trial_worker.py` `a7e48329…0046`): C passes and C2 fails, the only failure. So the new C does not depend on the F5 path.

## 2. Tests

**Command:** `python3 -B -u tests/test_step2_launcher_c1.py`. Test file sha256 `60ce03a6…df8f`; log `data/step2_c1/test_step2_launcher_c1.log` (sha256 `e7693ed0…d255`).

**Fixture:**
- **Location:** `logs/test_step2_launcher_c1/`, which is gitignored and rebuilt each run. `HOME` points into the fixture.
- **The launcher** is a byte copy of this tree's.
- **Real code:** `utils/`, `prng_registry.py` and `generate_scorer_jobs.py`. The Optuna study is created in the fixture.
- **Real data:** a copy of run H's published generation, with its links recreated, and a summary JSON made newer than the NPZ (the old F1 trigger). Run H's tree is read, never written, and the test asserts its alias is unchanged at the end.
- **Stubs:** the ramdisk preload (fixture-local, with the same existence-only "already loaded" rule), the converter (records that it ran, exits 1), `scripts_coordinator.py` (writes the scenario's results), `coordinator.py` (returns them and records its argument), and `scp` / `ssh` (bash functions and PATH executables that only record the call).

**Cases:**

```
[PASS] K-GOOD: rc 0; alias intact; finalizer alias check OK; collect(5); config = trial 4; stubbed code-push scp calls 3 (no NPZ)
[PASS] K-REGULAR-FILE: rc 3; STEP2 INPUT REFUSED: … is a regular file, not the finalizer's symlink …
[PASS] K-MISSING: rc 3; STEP2 INPUT REFUSED: … does not exist. Step 2 does not convert …
[PASS] K-WRONG-LINK: rc 3; … links to '.s172_accumulator/generations/…', expected …
[PASS] K-TAMPERED-NPZ: rc 3; … hashes to …, but the sidecar's artifact_sha256 is …
[PASS] K-TAMPERED-SIDE: rc 3; generation validation failed: …
[PASS] K-STALE-RAMDISK: rc 3; copy …/ramdisk/step2/bidirectional_survivors_binary.npz hashes to …
[PASS] K-PARTIAL: rc 4; 2 of 5 trials not collected (first: [3, 4]) …
[PASS] K-ALL-NEGINF: rc 4; no collected trial has a finite value …
[PASS] K-FOREIGN: rc 4; 1 of 5 trials not collected (first: [2]); 1 results not from this study (trial ids [2])
[PASS] K-DUPLICATE: rc 4; 1 duplicate results (trial ids [1]) …
[PASS] K-BAD-TRIALS: 'abc' rc 2; '0' rc 2; nothing preloaded
[PASS] K-OLD-CONFIG: rc 4; 2 of 5 trials not collected …
```

**Mutants:**

```
[KILLED] MS1 converter call reinstated (by k_good) AssertionError: the legacy converter ran
[KILLED] MS2 input check skipped (by k_tampered_npz) AssertionError: preload ran before the refusal
[KILLED] MS3 ramdisk copy check dropped (by k_stale_ramdisk) AssertionError: rc 0 != 3
[KILLED] MS4 collection gate removed (by k_partial) AssertionError: rc 0 != 4
[KILLED] MS5 collect_scorer_results(1) restored (by k_good) AssertionError: collect calls: ['collect_scorer_results 1']
[KILLED] MS6 study binding removed (by k_foreign) AssertionError: rc 0 != 4
[KILLED] MS7 finite-value check removed (by k_all_neginf) AssertionError: rc 0 != 4
[KILLED] MS8 TRIALS validation removed (by k_bad_trials) AssertionError: something ran before the TRIALS check
13/13 cases PASS; 8/8 mutants KILLED
RESULT: PASS
```

**What the cases assert beyond the exit code:**
- **K-GOOD:**
  - the converter never ran;
  - the alias's link text is unchanged;
  - the generation's NPZ and sidecar bytes are unchanged;
  - the finalizer's `_bootstrap_root_aliases(fixture)` raises no `PublicationError`, which is the plan's F2 test;
  - the config equals the best trial's params;
  - no `scp` carries an NPZ, and there is no `ssh`.
- **Each refusal:** no jobs file, no converter, no NPZ `scp`; and, except for the stale-ramdisk case, no preload.
- **Each collection failure:** no config file and no temp file left behind.

**About MS2:** with the main check skipped, the tampered NPZ was still refused with exit 3, by the ramdisk-copy check, which revalidates the generation. The mutant was killed only by the assertion that nothing is preloaded before a refusal.

**K-OLD-CONFIG records a fact:** a failing run leaves an older `optimal_scorer_config.json` byte-identical. The exit code is now non-zero, so WATCHER's failure authority (`b6cb789`) applies. The stale file itself is C4/C5 (plan, "Stale `optimal_scorer_config.json`").

**C2 on the final tree:** at revision 1, `tests/test_step2_worker_c2.py` passed 10 of 10 gates and killed 7 of 7 mutants. C2 revision 2 (locals kept) passes 10 of 10 and kills 10 of 10; see `READY_C2.md`. C1 does not depend on the worker: the launcher fixture uses a placeholder.

**State after the runs:**
- No `__pycache__` was written.
- The main tree's `git status` is empty.
- `/dev/shm/prng` holds only `miner/`, as before.
- `data/` is not gitignored, so `data/step2_c1/`, `data/step2_c2/` and `data/step2_diag_selftest_*` show as untracked. **None of it is for a commit.**

## 3. Files for landing (uncommitted)

| File | State | sha256 |
|---|---|---|
| `run_scorer_meta_optimizer.sh` | modified (C1, revision 2) | `ccf3182c46584f971fe472c39720de7099fe1aa968b287e213255c31298bd210` |
| `utils/step2_input_check.py` | new (C1) | `05c7f121aa77d6372431bfdbbf8d464aaf0f6d46011eaae19f2a75f15f40930e` |
| `tests/test_step2_launcher_c1.py` | new (C1, revision 2) | `55d8ffd50a6128ef34b56862028858526e88b560af64d30d3faf77ca598b8789` |
| `scripts/diagnostics/step2_diagnostic_harness_selftest.py` | modified from the pwc-offset copy (Q2) | `0c95935e92909a2758f3c5973301da889abc3009ae727c7f193ae9f853c7d22b` |
| `scorer_trial_worker.py`, `tests/test_step2_worker_c2.py`, `scripts/diagnostics/step2_parity_compare.py` | C2, revision 2, as in `READY_C2.md` (locals kept on the owner word) | `eb6148e2…becf`, `f2e0b271…2512`, `c389ad94…6041` |
| `docs/drafts/step2_repair_v1/READY_C1.md`, `docs/exchange/to_beta/X-STEP2-REPAIR_R1_ALPHA_REVIEW_REQUEST_c1_c2.md` | new, drafts | — |

- **Gate 22 will fail** on the untracked new `.py` files until they land.
- **Nothing here is hand-landed or governed.** `utils/run_finalizer.py` is imported, not edited.

## 4. What this does not prove

- **No hit rate.**
- **The real launcher was not run end to end.** There was no real ramdisk, `scripts_coordinator.py`, worker dispatch, SFTP collection or WATCHER. The fixture stubs them, and shows the shell's control flow and the input check on a real generation copy.
- **Remote ramdisk copies are not checked.** Rig trials read their own `/dev/shm/prng/step2` copy, and preload calls an existing remote copy loaded on existence alone (`ramdisk_preload.sh:132-135`). That stays open; it belongs to C3, the fleet.
- **The code push to rigs still runs** (Q1).
- **The localhost results directory is still the main tree's** (`scorer_trial_worker.py:509`; `coordinator.py:2603`). The new study binding makes stale results from an earlier run fail the run instead of being told to the study, but it does not isolate the run. That is C3.
- **A 0-row generation, or an all-rejected study, still exits 0** (Q3).
- **Beta has not reviewed this.** The draft request is in `docs/exchange/to_beta/`; it has not been sent.

## 5. Revision 2: the owner direction of 2026-11-22 20:37–20:46

### 5.1 What changed in revision 2

`run_scorer_meta_optimizer.sh`, `b0cc8948…2cf0` → `ccf3182c…d210`. Diff from HEAD: `data/step2_c1/C1_v2_run_scorer_meta_optimizer.diff` (sha256 `d4416038…8964`).

**`--min-collected N`** (`:27-30`, `:42-45`, `:57-61`):
- It sets the fewest of this study's `TRIALS` trials that must come back. The default is `TRIALS`, which is the revision-1 behaviour.
- A value outside `[1, TRIALS]` exits 2 before any side effect.
- The collector receives it as argv 4 and fails only below it (`:257`).
- A shortfall that is accepted is printed as a `WARNING` naming the missing trials.
- **Foreign or duplicate results and "no finite value" stay hard failures.** They are correctness checks, not thresholds.

**Observability:** the collector always prints `Collection: A of T trials accepted (minimum M); missing …; foreign …; duplicate …; finite …`. K-GOOD and K-MIN-COLLECTED assert it.

**Tests** (`data/step2_c1/test_step2_launcher_c1_v2.log`, sha256 `e27e950b…b6fa`; test file `55d8ffd5…8789`):
- **K-MIN-COLLECTED:** 3 of 5 with `--min-collected 3` gives exit 0. The config is the best of the three, and the shortfall is warned.
- **K-MIN-COLL-BAD:** 6, 0 and `x` each give exit 2, with nothing preloaded.
- **K-BAD-TRIALS** gained `abc --min-collected 1`. Without it, mutant MS8 (TRIALS validation removed) survived, because a bad `TRIALS` also fails the default `--min-collected` check. With `--min-collected` given explicitly, `[ 1 -gt abc ]` only errors, so the TRIALS check is the one that stops the run.
- **MS9** (minimum ignored) and **MS10** (upper bound removed) are both killed.

```
15/15 cases PASS; 10/10 mutants KILLED
RESULT: PASS
```

### 5.2 Anchored TODO register (Step 2 path)

**In the shell:** five `# TODO(step2-e2e):` lines. No behaviour change.

| # | Anchor | Shortcut or hard-code | Where it is meant to be closed |
|---|---|---|---|
| T1 | `run_scorer_meta_optimizer.sh:17` | venv path `/home/michael/venvs/torch/bin/activate` (pre-existing) | environment or config |
| T2 | `run_scorer_meta_optimizer.sh:26` | `SAMPLE_SIZE=5000` set in the shell; WATCHER's 450 never arrives (F13) | C4, owner O3 |
| T3 | `run_scorer_meta_optimizer.sh:91-92` | rig ramdisk copies unbound (`ramdisk_preload.sh:132-135`) | C3 |
| T4 | `run_scorer_meta_optimizer.sh:177-178` | code push to three hard-coded IPs, failures ignored (F9(a)) | lead Q1, or C3 |
| T5 | `run_scorer_meta_optimizer.sh:200-202` | results read and deleted in the main tree's `scorer_trial_results` | C3 |

**In files C1 does not edit:** listed here only. No comment was added, so the C2 worker's parity record stays as reviewed.

| # | Anchor | Hard-code | Note |
|---|---|---|---|
| T6 | `scorer_trial_worker.py:501-503` | v4.3 objective weights 0.70 / 0.20 / 0.10 | O2: values stay. Making them configurable, at the same defaults, is a separate reviewable change |
| T7 | `scorer_trial_worker.py:391-397`, `:481` | `TARGET_KEEP` 0.10, `MIN_KEEP_FRAC` 0.01, `MAX_KEEP_FRAC` 0.40, `MIN_KEEP_COUNT` 10, `SIZE_PEN_CAP` 5.0, `EPS_ENRICH` 1e-6 | as T6 |
| T8 | `scorer_trial_worker.py:408` | `sample_size` default 50000 when params lack it (jobs always carry it) | as T2 |
| T9 | `scorer_trial_worker.py:559`; `coordinator.py:2603` | `Path.home()/distributed_prng_analysis/scorer_trial_results` | C3 (same as T5) |
| T10 | `scorer_trial_worker.py` `run_trial` (kept locals; HISTORICAL v4.2) | `bc` / `ir` / `fwd` / `rev` / `temporal_window_size` sliced but unused by v4.3 | owner word 2026-11-22: kept, intended, open until a full-search pool exists |
| T11 | Q3 above | a 0-row generation, or an all-rejected study, exits 0 | owner decision |

**The deleted conversion block, under the "leave intended data paths in place" rule:**
- It is not an intended path. Beta ruled it out ("Do not invoke the legacy converter until D3.0-B closes", `BACKLOG.md:275`).
- The converter itself, `convert_survivors_to_binary.py`, is untouched.
- The block survives in git history at `41ad509`.

**Unchanged:** C2's JSON refusal leaves `utils/survivor_loader.py`'s fallback in place for every other caller.
