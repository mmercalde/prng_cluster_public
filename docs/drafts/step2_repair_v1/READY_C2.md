# READY: Step 2 repair C2, worker correctness in `scorer_trial_worker.py` (2026-11-22)

> **Revision 2, 2026-11-22, after the lead's correction (owner 20:26 and 20:35, verbatim in `~/distributed_prng_analysis/logs/skipsw_session/OWNER_NOTE_step2_v42_terms_20261122.txt`).**
> - The seven locals that revision 1 removed are **restored, byte-identical to HEAD**, under an owner comment line.
> - The v4.2 formula is **retained verbatim** in the `run_trial` docstring under a HISTORICAL v4.2 heading.
> - F5 and F14 are kept, and the objective is unchanged.
> - Parity was re-run and is still identical. The F6 gates were rewritten.
> - §5 is new: what S107 judged v4.2 on, facts only.
> - Revision 1's figures are kept below where they still hold. Superseded ones are marked.

**Summary:**
1. **Null first: parity holds,** for revision 1 and again for revision 2. On run H's NPZ (12,156 rows, sha256 `3f6a884d…82d0`), the 100 seeded trials give identical results before and after the change:
   - 100 of 100 objectives are bit-equal (`float.hex`);
   - 100 of 100 selection masks are byte-equal;
   - both runs have 84 scored, 16 at −1.0 and 0 raised, and the best is trial 78 at 0.199999999.
   The comparator was tested by doctoring one objective (+1 ulp) and one mask bit, and it reported both (rc 1).
2. **Two behaviour changes, both on paths the 12,156-row run does not reach:**
   - **F5 / N1:** with rows ≤ `sample_size`, `run_trial` now scores. Before, every such trial raised `UnboundLocalError`.
   - **F14:** `load_data` now refuses anything except an NPZ. A missing NPZ with a JSON beside it raises `FileNotFoundError`, and a `.json` path raises `ValueError`.
3. **F6, revision 2:** the seven locals the v4.3 objective does not read are **kept** on the owner word 2026-11-22: `LAMBDA_SIZE`, `IR_WEIGHT`, `tw_size`, and `bc_arr` / `ir_arr` / `fwd_arr` / `rev_arr` in both branches. All 11 HEAD lines are byte-identical, each group under one owner comment line.
   - The `run_trial` docstring describes v4.3 as implemented, and carries HEAD's v4.2 block verbatim (25 lines) under the HISTORICAL v4.2 heading (F3).
   - No value changed, and no parameter left the search space: `generate_scorer_jobs.py` is unchanged from HEAD.
4. **Tests:** `tests/test_step2_worker_c2.py` passes 10 of 10 gates and kills 10 of 10 mutants. M1 removes the F5 line and G-F5-SMALL turns red. M7–M10 remove a kept local or the owner comment, or alter the historical formula.
5. **Harness self-test:** check C was rewritten after the lead's Q2 answer (see `READY_C1.md` §1.3). It passes 9 of 9 on the revision-2 worker.
6. **Yardstick:** none of this is a hit-rate result. Step 2 output is a parameter set. Only pools scored on unseen draws against `k/1000` settle value.

**Questions for the lead:** revision 1's Q1–Q3 were answered:
- C2 goes to Beta together with C1, in one round.
- The self-test is owned here.
- C1 was started.

No new question. §5 records an open fact for the owner's question: the three named sources do not say what fraction of the seed space the S107 pool came from.

- **Author and scope:** agent 3, Team Alpha, worktree `/home/michael/tfm_worktrees/step2-repair`, branch `step2-repair` at `41ad509`. Uncommitted, nothing pushed.
- **What was not touched:** the rigs, the main tree, `~/miner_staging`, `miner/`, `agents/`, `agent_manifests/`, and `tests/test_s172_staging_partb.py`.
- **How it ran:** CPU only, one test pass at a time.

## Prior record

**Searches run** (worktree at `41ad509`; `/bin/grep -n -E -i`):

| # | Pattern | Scope | Read |
|---|---|---|---|
| P1 | `F5\b\|N1\b\|UnboundLocal\|sm_arr` | `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_3_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` | `CHAPTER_3_ALIGNMENT_AUDIT.md:134-161` (F5), `:1049`, `:1085-1086` (N1) |
| P2 | `F14\|allow_fallback` | same | `CHAPTER_3_ALIGNMENT_AUDIT.md:329-340`, `:1058`; `CHAPTER_3_SCORER_META_OPTIMIZER.md:1532` |
| P3 | `F6\b\|dead local\|tw_size\|LAMBDA_SIZE\|IR_WEIGHT\|F3\b` | same | `CHAPTER_3_ALIGNMENT_AUDIT.md:163-189` (F6), `:1047` (F3), `:1050`; `CHAPTER_3_SCORER_META_OPTIMIZER.md:760-761`, `:1530`, `:1533` |
| P4 | `scorer_trial_worker\|Step 2 worker` | `docs/exchange/` | no hit |
| P5 | `import scorer_trial_worker\|from scorer_trial_worker` | `*.py` outside `docs/` | only `scripts/diagnostics/step2_diagnostic_harness.py` imports it; every other user runs it as a subprocess |
| P6 | plan, readiness note, harness draft, owner rulings | `~/tfm_worktrees/pwc-offset/docs/drafts/{PLAN_STEP2_REPAIR,NOTE_STEP2_READINESS_ON_RUNH,DRAFT_STEP2_DIAGNOSTIC_HARNESS}_20261122.md`; `~/distributed_prng_analysis/logs/skipsw_session/OWNER_RULING_*.txt` | read in full |

**Documents that already decide or record these items:**
- Chapter 3 alignment audit F3, F5, F6 and F14, and N1 BROKEN (anchors above).
- Chapter 3 §17.1 B3 and §18, the repair list.
- The plan: §1 F5 / F6 / F14, and §3 C2 with its order.
- Owner rulings 2026-11-22:
  - O1, 18:22: "wire them. Nothing is removed."
  - O2, 18:28: v4.3 stays.

**Labels:**

| Item | Label |
|---|---|
| F5 / N1 fix | **ALREADY RECORDED** (audit F5, N1; plan C2) |
| F14 fix | **ALREADY RECORDED** (audit F14; plan C2) |
| F6 locals, F3 docstrings | **ALREADY RECORDED** (audit F6, F3; plan §2, "the code-only part of F6"). Revision 2 **keeps** the locals on the owner word 2026-11-22 (`OWNER_NOTE_step2_v42_terms_20261122.txt`) |
| §5, the S107 pool | facts **ALREADY RECORDED** in the three sources cited; collected here |
| Parity comparator `step2_parity_compare.py` and test file | **NEW** (instruments) |
| Self-test C turning red | **NEW**, an expected consequence of the F5 fix (plan F5 test: "self-test C then flips from `raised` to `scored`") |
| Changes a ruling | **none**. O1: nothing is removed; `temporal_window_size` stays sampled and in `params`, and `tw_size` is kept. O2: the v4.3 objective is unchanged (parity, and mutant M5) |

**Not searched:** the ser8 archives, the private repository, project files outside the repository, and the changelog and `apply_s*.py` corpora.

## 1. What changed (one file)

`scorer_trial_worker.py`, sha256 `a7e48329…0046` (HEAD) → revision 2 `eb6148e2…becf`. Revision 1 was `3c5a670e…61f6`, now superseded.
- **Diff:** `data/step2_c2/C2_v2_scorer_trial_worker.diff` (sha256 `3c41f066…8bce`). It adds 65 lines and removes 4.
- **The four removed lines are:**
  - the v4.2 module title;
  - the old `load_survivors(...)` call (F14);
  - the duplicate `sm_arr` line in the sampled branch;
  - the stale `_log_trial_metrics` docstring line "v4.2: sel_* replaced with bc_* and ir_*".

| Item | Change | Anchor (revision 2) |
|---|---|---|
| F5 / N1 | `sm_arr = npz_skip_mode` in the not-sampled branch; the duplicate `sm_arr` line in the sampled branch removed | `:436`; sampled branch `:418-424` |
| F14 | `load_survivors(survivors_file, allow_fallback=False, return_format='array')`; `ValueError` if `format != 'npz'`, raised **before** the module cache `survivors` is set | `:183-192` |
| F6, kept | the 11 HEAD lines for `LAMBDA_SIZE`, `IR_WEIGHT`, `tw_size`, and `bc_arr` / `ir_arr` / `fwd_arr` / `rev_arr` in both branches, byte-identical. Above each of the five groups: `# kept on the owner word 2026-11-22; unused by the v4.3 objective; see the v4.2 note in the docstring` | comments `:395`, `:398`, `:405`, `:419`, `:430` |
| F3 | module docstring: line 1 says v4.3, plus a C2 changelog (`:3-17`). `run_trial` docstring: the v4.3 formula as implemented (`:322-348`), then the HISTORICAL v4.2 heading (`:350-352`) and HEAD's v4.2 block verbatim, from "v4.2: Subset-Selection Objective" through the TB FORMULA (final v4.2) (`:354-378`). `_log_trial_metrics` docstring corrected (`:536`) | as listed |

**Unchanged on purpose:**
- **The `run_trial` signature.** G-F6-KEPT checks it equals HEAD's.
- **`load_data`'s return tuple and its runtime messages.** One still contains "v4.2 cannot run". It is a runtime string, left as is.
- **The `main()` CLI.** pyflakes notices about `study_name`, `study_db` and two `typing` imports predate C2.

**The real path is unaffected by F14:**
- The shell passes `bidirectional_survivors_binary.npz` (`run_scorer_meta_optimizer.sh:208`, `:231`).
- The jobs point at `/dev/shm/prng/step2/<that name>` (`generate_scorer_jobs.py:31-36`, `:126`).
- The ramdisk preloads no JSON (`run_scorer_meta_optimizer.sh:18-21`), so the fallback never had a target there.

## 2. Evidence

All outputs are under `data/step2_c2/`. Note that `data/` is **not** gitignored (`git check-ignore` gives no hit), so these files and the self-test's `data/step2_diag_selftest_1z4wcwcz/` show as untracked. They hold `.db` and `.npz` files and are not meant for a commit.

### 2.1 Parity: 100 seeded trials, before and after

**Revision 2 re-run**, with the same command and out-dir `data/step2_c2/after_v2_locals_kept_seed0`, compared with the same `before_seed0`:
- **The run:** worker `eb6148e2…becf`; 100 trials, scored 84, −1.0 16, raised 0; best trial 78 at 0.199999999; wall 17.2 s; peak RSS 82.6 MB parent, 69.6 MB child; no GPU module, 0 socket and 0 subprocess attempts.
- **Comparator** (`logs/parity_v2_seed0.log`, sha256 `97135aa1…2633`):

```
trials compared 100; objectives bit-equal 100; masks byte-equal 100 of 100
combined mask digest (sha256 over key+bytes, sorted): 60a351c3fa7e7a36d703ca05982164a66b3c0ccec0a202cc6577aa73c6958c1f
RESULT: IDENTICAL (excluding run-dependent fields: seconds, pid)
```

The mask digest is the same as revision 1's. **Revision 1's record follows.**

**The command, run twice with only the worker file changed between runs:**

```bash
python3 -u scripts/diagnostics/step2_diagnostic_harness.py \
  --npz /home/michael/distributed_prng_analysis/logs/skipsw_session/bundle_thr3030/survivors.npz \
  --out-dir /home/michael/tfm_worktrees/step2-repair/data/step2_c2/{before,after}_seed0 \
  --trials 100 --workers 6 --sample-size 5000 --seed 0
python3 -B -u scripts/diagnostics/step2_parity_compare.py data/step2_c2/before_seed0 data/step2_c2/after_seed0
```

**The two runs:**

| | before | after |
|---|---|---|
| worker sha256 | `a7e48329…0046` | `3c5a670e…61f6` |
| counts | 100: scored 84, −1.0 16, raised 0 | same |
| best | trial 78, 0.199999999 | same |
| wall / peak RSS | 17.6 s; 82.4 MB parent, 69.8 MB child | 18.3 s; 82.6 MB, 69.5 MB |
| GPU modules loaded, socket and subprocess attempts | none, 0, 0 | none, 0, 0 |

**Comparator output** (`logs/parity_seed0.log`, sha256 `d987d935…a37d`):

```
trials compared 100; objectives bit-equal 100; masks byte-equal 100 of 100
combined mask digest (sha256 over key+bytes, sorted): 60a351c3fa7e7a36d703ca05982164a66b3c0ccec0a202cc6577aa73c6958c1f
RESULT: IDENTICAL (excluding run-dependent fields: seconds, pid)
```

**What the comparator checks:**
- Every `trials.jsonl` field except `seconds` and `pid`: params, status, objective, kept and error.
- Each objective by `float.hex`.
- Every mask array by dtype, shape and bytes.
- The best-config JSON.
- The `run_record` counts, best, input sha256 and rows.

**Negative control** (`logs/parity_negative_control.log`): a copy of `after_seed0` with trial 3's objective moved by +1 ulp and one bit of `trial_0005`'s mask flipped. Result: `DIFFERENCES: 3`, rc 1.

### 2.2 Unit tests and mutants (revision 2)

**Command:** `python3 -B -u tests/test_step2_worker_c2.py`. It follows the repo's `git show HEAD:` and mutant convention (`tests/test_miner_skip_switch.py:62-72`, `:1353-1392`). Log: `logs/test_step2_worker_c2_v2.log` (sha256 `8a9b38c7…852b`); test file sha256 `f2e0b271…2512`.
- **G-F6-DEAD (revision 1, asserted the locals removed) is replaced by G-F6-KEPT.**
- **G-F6-NO-V42-DOC is replaced by G-F6-DOC.**

**Gates:**

```
[PASS] G-F5-SMALL: ss=100 objective=0.746153; ss=5000 objective=0.746153 (independent formula 0.746153, kept 10/100)
[PASS] G-F5-HEAD-RED: HEAD raises UnboundLocalError: local variable 'sm_arr' referenced before assignment
[PASS] G-PARITY-SAMPLED: 60/60 equal to HEAD (scored 58, rejected -1.0 2)
[PASS] G-F14-CALL: kwargs {'allow_fallback': False, 'return_format': 'array'}
[PASS] G-F14-NPZ-OK: 40 rows loaded from npz
[PASS] G-F14-NO-FALLBACK: FileNotFoundError: Survivor file not found: …/f14_no_fallback/s.npz
[PASS] G-F14-JSON-PATH: ValueError: Step 2 reads survivor NPZ only; loader returned format 'json' from …
[PASS] G-F6-KEPT: 11 HEAD lines for 7 names present verbatim; owner comment x5; signature equals HEAD
[PASS] G-F6-DOC: module: 'scorer_trial_worker.py (v4.3 - …)'; HEAD v4.2 block (25 lines) verbatim under the heading
[PASS] G-SEARCH-SPACE: generate_scorer_jobs.py == HEAD
```

**Mutants:**

```
[KILLED] M1 F5 fix removed (else branch leaves sm_arr unassigned) (by g_f5_small) UnboundLocalError …
[KILLED] M2 F14 fallback re-enabled (by g_f14_call)
[KILLED] M3 F14 fallback re-enabled (behaviour) (by g_f14_no_fallback) ValueError … format 'json' …
[KILLED] M4 F14 format check removed (by g_f14_json_path)
[KILLED] M5 objective weight changed (0.20 -> 0.21 coverage) (by g_parity_sampled)
[KILLED] M6 per-trial sampling seed changed (by g_parity_sampled)
[KILLED] M7 kept local tw_size removed (by g_f6_kept)
[KILLED] M8 kept local bc_arr removed from the not-sampled branch (by g_f6_kept)
[KILLED] M9 owner comment dropped above LAMBDA_SIZE (by g_f6_kept)
[KILLED] M10 historical v4.2 formula altered (0.30*size_pen -> 0.20*size_pen) (by g_f6_doc)
10/10 gates PASS; 10/10 mutants KILLED; GPU modules loaded: none
RESULT: PASS
```

**Fixtures and guards:**
- **G-F5-SMALL** uses 100 rows. Ten are multiples of 1000 and pass all three residue conditions; 90 are `1000k+7` and pass none. The test computes the v4.3 objective and mask on its own and checks both values of `sample_size`: equal to the row count, and larger.
- **The CPU-only guard:** `torch`, `cupy`, `cupyx` and `pycuda` are set to `None` in `sys.modules`, and CUDA and HIP devices are hidden. Each loaded module's atexit GPU cleanup is unregistered.
- **Temporary files** go under `logs/test_step2_worker_c2/`, which is gitignored (`.gitignore:85`).

### 2.3 Harness self-test on the changed worker

**Revision 2:** the rewritten self-test (`READY_C1.md` §1.3) passes 9 of 9 on worker `eb6148e2…becf` (`data/step2_diag_selftest_lkawi86x/selftest_result.json`). **Revision 1's record follows; it predates the self-test rewrite.**

**Command:** `python3 -B -u scripts/diagnostics/step2_diagnostic_harness_selftest.py`. Log: `logs/harness_selftest_after.log`. Result: rc 1.
- **A, A2, B, D, E and W1:** PASS.
- **C:** FAIL, as expected. Its 500-row trial at sample 5000 now has status `scored`, objective 0.15845 (`data/step2_diag_selftest_1z4wcwcz/runC/trials.jsonl`). The check asserts `raised` plus `UnboundLocalError` (`step2_diagnostic_harness_selftest.py:161-164`).
- **W2:** FAIL. The only file it flagged is my own `tee` log, `data/step2_c2/logs/harness_selftest_after.log`, the same false alarm the harness draft §4 records.

**No stray writes:** `git status` shows only the intended files (§3). No `__pycache__` was created, and the main tree's `git status` is empty.

## 3. Files for landing (uncommitted)

| File | State | sha256 |
|---|---|---|
| `scorer_trial_worker.py` | modified (revision 2) | `eb6148e2610a04574af0f90dff6a5fa8d03c30a566677d87f788620bc8cfbecf` |
| `tests/test_step2_worker_c2.py` | new (revision 2) | `f2e0b271b34c4c20d41799f3a64c58410e85b511435813980904edc297c52512` |
| `scripts/diagnostics/step2_parity_compare.py` | new | `c389ad944440cbe4080f89f50ce26c086eda0d019b16b6bdf76a59163a0b6041` |
| `docs/drafts/step2_repair_v1/READY_C2.md` | new | this file |

- **The harness** was already in this worktree, untracked, byte-equal to the pwc-offset copy, and is unchanged. **The self-test** was changed after the lead's Q2 answer (`READY_C1.md` §1.3).
- **Gate 22 will fail while these `.py` files are untracked.** The Phase-4 coexistence gate fails on any stray untracked `.py`, and the two new ones are `tests/test_step2_worker_c2.py` and `scripts/diagnostics/step2_parity_compare.py`.
- **Nothing here is hand-landed or governed.** No file is under `agents/`, `agent_manifests/` or `miner/`, and none is on the governed list.

## 4. What this does not prove

- **No hit rate.** No draw is read. Only pools scored on unseen draws against `k/1000` settle value.
- **Parity covers only the sampled branch on run H's file.** At 12,156 rows and sample 5000, every trial takes the sampling branch. The F5 branch is proven only by the unit tests and by self-test C's flip, on synthetic and 500-row inputs. No full-population pass (sample ≥ 12,156) was run. On run H it would give enrich 0 and coverage 1, as the harness draft §4 predicts.
- **The parity run does not test F14.** The harness binds the loader to `allow_fallback=False` itself (`step2_diagnostic_harness.py:250`), so before and after loaded through the same setting. F14 rests on the four F14 gates and mutants M2–M4.
- **The CLI path was not run** (`main()`, `save_local_result`, or the real launcher, coordinator and collection). In that path only `load_data` changed.
- **Only one seed (seed 0) was run,** with 100 trials. The objective is deterministic given its params, and G-PARITY-SAMPLED adds 60 random parameter sets on synthetic arrays.
- **Beta has not reviewed this** (Q1).
- **The C2 tests do not test anything the kept locals do.** They do nothing in v4.3. G-F6-KEPT checks only that they are present verbatim.
- **C3, C4, C5 and the Step 3 / 5 wiring were not started.** C1 is in `READY_C1.md`.

## 5. What S107 judged v4.2 on (facts from the record; no verdict)

**Sources, read in full:**
- `docs/S107_session_log.md` (108 lines);
- `docs/TB_RULING_REQUEST_STEP2_v4_2_SIGNAL.md` (163);
- `docs/TB_RULING_REQUEST_STEP2_v4_1_OBJECTIVE.md` (167).

All three are dated 2026-02-22, session S107 (`S107_session_log.md:2`; `…v4_2_SIGNAL.md:2-3`; `…v4_1_OBJECTIVE.md:3-4`).

| Question | What the record says | Anchor |
|---|---|---|
| How many survivors | **6,739**: "98.8% of the 6,739 survivors sit at the minimum value. Only ~81 seeds have any selectivity above the floor." That is the pool for the v4.1 → v4.2 decision (dropping `bidirectional_selectivity`, adopting `bidirectional_count`) | `…v4_2_SIGNAL.md:43-47` |
| Field statistics of that pool | "live stats from Zeus". `bidirectional_count` std 722.7, min 6, max 6702. `intersection_ratio` std 0.028, 0.014–0.291. `forward_matches` and `reverse_matches` std 0.032 / 0.030, range 0.25–0.75. `bidirectional_selectivity` 98.8% at floor | `…v4_2_SIGNAL.md:54-71` |
| What `bidirectional_count` was taken to mean | "how many times this seed appeared in the bidirectional intersection across all Optuna trials in Step 1" | `…v4_2_SIGNAL.md:77-80` |
| Step 2 trials behind the v4.1 → v4.2 decision | a smoke test of **3 trials at sample_size=500**: subsets of 14, 11 and 9 seeds; `sel_score` 0.0000 on both trials that passed the guards | `…v4_2_SIGNAL.md:15-24` |
| Step 2 trials behind v4.1 | a smoke test, "WSI = 0.9997 on the first trial", one parameter set shown (rm 10/100/500, offset 5, tw 50) | `…v4_1_OBJECTIVE.md:12-18` |
| Which Step 1 runs produced the pool | **Not stated** in any of the three sources: no run id, generation, PRNG, seed range or date of the Step 1 run | — |
| What fraction of the seed space | **Not stated** in any of the three sources | — |
| Step 1 trial count | **Not stated.** The only figure is `bidirectional_count` max 6702, given as a count of appearances across Step 1 trials (`:77-80`); the sources give no trial total | — |
| What v4.3 replaced v4.2 on | The three sources hold **no measurement for the v4.2 → v4.3 step**. The v4.2 request asks for v4.2 itself; the session log starts after v4.3 ("v4.3 removed `bc_stat`…", `:11`) | `S107_session_log.md:9-14` |
| Step 2 runs recorded in S107 | **v4.3:** 100 trials executed, 75 collected and reported, sample 450 hardcoded, best 0.291 at trial 1. **v4.4:** 100 of 100 collected, sample 5000, best 0.3644 at trial 32 | `S107_session_log.md:44-57` |
| The 450-sample effect, as recorded | "All prior runs used only 450 seeds (~36 minority seeds/trial), giving Optuna insufficient statistical resolution" | `S107_session_log.md:20` |
| Open item recorded then | the `max_offset` scale flaw, "Needs TB approval before v4.5" | `S107_session_log.md:96` |

**Outside the three named sources** (read-only, for completeness):
- The v4.3 rationale exists only as a code comment, written by the patcher: "bc_score (median percentile-rank) is structurally dead: 79.2% of pool at bc>=11300 … the skip_mode==1 minority island (8.1% of pool …)" (`apply_s107_scorer_worker_v4_3.py:290-295`; worker `:475-479`).
- Its pool is **not identified**. Its `bc` threshold, 11,300, is **above** the maximum `bidirectional_count` of 6,702 in the v4.2 request's pool (`…v4_2_SIGNAL.md:58`). By those two figures alone, the v4.3 comment does not describe the same 6,739-survivor pool. Which pool it describes is not recorded in what was searched.
- `docs/CLAUDE_CODE_REPORT_ATTACK_PLAN_BLACKBOX_REEVAL.md:69-71`, `:529-538` cites the 6,739 figure from the same request. It says no live survivor NPZ or Optuna rows were available to it.

**Not searched for §5:** the ser8 archives, the private repository, `SESSION_CHANGELOG_20260222_S108.md` beyond what the plan cites, and TB's ruling texts for v4.2 and v4.3. No `TB_RULING_*STEP2*` file was found in `docs/` by name.
