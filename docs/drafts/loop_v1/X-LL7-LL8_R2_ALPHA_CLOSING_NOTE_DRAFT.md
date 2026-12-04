# X-LL7-LL8 · R2 · Team Alpha closing note (DRAFT, not sent) · 2026-11-26

This is a draft. It has not been sent through `scripts/beta_relay.py`. Beta's review is not binding (CLAUDE.md, opening
paragraph). Michael decides. Nothing was committed or pushed, and no pipeline was launched. All work was CPU only.

Fix worktree: `~/.local/state/api-agents/worktrees/20261126-153649-fix-ll8-beta-r1`, detached at main `95fa8fa`. It
started from the ten files of the build worktree `20261126-104153-build-ll7-ll8-087bc36`. All five code files matched the
R1 manifests' sha256 before any change. Between `087bc36` and `95fa8fa` only exchange records and
`tests/test_benching_switch.py` changed, and none of the LL-7 or LL-8 files.

## Prior record

**Searches run** (this worktree, 2026-11-26):
```
git grep -lE 'X-LL7-LL8|step6_evidence|scores_sha256|_CallerScope|result-file' -- docs/PROJECT_FILE_CATALOG.md \
    'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md \
    docs/LEADS.md docs/exchange/                                   -> no hit at 95fa8fa
grep -n X-LL7-LL8 ~/distributed_prng_analysis/docs/exchange/LEDGER.md   -> :71, R1 REVIEW RECEIVED (main checkout, not committed)
```
I read the full review (`~/tfm_worktrees/_review/agents_20261126/X-LL7-LL8_R1_BETA_REVIEW.md`), the request as sent
(`docs/exchange/to_beta/X-LL7-LL8_R1_ALPHA_REVIEW_REQUEST_ll7_ll8.md` in the main checkout), and the code Beta cites for Q3:
`scripts/diagnostics/e2e_vote_harness.py:332-397` (RankOnce, `scores_sha256`), `:652-718` (`check_nn_normalisation`,
`nn_scaler_applied`), `:1389-1395` (`ranking_proof`), `scripts/diagnostics/e2e_miss_report.py:402-437` (rebuild check),
`scripts/diagnostics/e2e_vote_npz.py:45-70`, `models/inference_bundle.py:195-226`.

**Documents found:** the R1 review and request, and the R1 ledger row. The R1 request's prior record (with Beta's Finding 1
additions: owner learning-loop direction, `TASK_LOOP_ADDENDUM_3.txt:14`, `OWNER_RULING_next_work_20261126.txt:18`, system
map §4.2, §4.5 and P0-C, `CHAPTER_13_AUDIT.md:149-156`) governs this round too. Those items were not re-read here.

**Labels:** every change below answers a Beta R1 position, so each is **ALREADY RECORDED** in that review (Q3, Q5, Q6, Q7).
The `step6_evidence` spec field is **NEW** as an interface, and it implements Beta's Q3 recommendation. **CHANGES A
RULING:** none. D3 (pin required) is kept. **Finding 1** (governing material missing from the request's prior record) is
accepted. The R2 request, if Michael sends one, should cite those documents.

**Not searched:** the host, ser8 archives, the private repository, the rigs, project files outside the repository, and
the real block 0 archive. I did not re-run Beta's block 0 replay [UNVERIFIED here].

## Positions

| Beta position | Alpha R2 |
|---|---|
| Q1 NO OBJECTION | No change. `per_survivor_attribution.py` and `chapter_13_orchestrator.py` are byte-identical to R1 (`925cd3e4…`, `a2ff232c…`) |
| Q2 NO OBJECTION | No change |
| Q3 OBJECTION (LIVE) | Fixed: the Step 6 evidence rule below |
| Q4 NO OBJECTION | No change. Pin gate and mutants kept |
| Q5 OBJECTION (LIVE) | Fixed: result-file rules and structured failure below |
| Q6 SUGGESTION | Adopted: four harness fixes below. One of them is in the LL-7 **test** file |
| Q7 SUGGESTION | Adopted: `_CallerScope` below |
| Finding 1 | Accepted, for the next request's prior record |

### Q3: the scaler gate on an archived block

**What changed** (`scripts/diagnostics/attribution_cycle.py`):
- The spec may now name `step6_evidence`:
  - saved Step 6 `scores` {path, sha256, optional atol}, as a `.npy` file or an `.npz` with `scores` and optional `seeds`;
  - `scores_sha256`, the vote harness's `RankOnce.scores_sha256`, which hashes the dtype name and the raw bytes;
  - `scaler_applied`, the vote harness's `ranking_info.nn_scaler_applied`.

  `check_step6_evidence` `:142-193` checks this run's own forward against each item. It refuses on any mismatch, whichever
  `scaler_source` is set: the scaler state at `:153`, the hash at `:160`, the scores at `:183`. `scores_sha256` is at `:132`.
- `as_written` without evidence is refused (`:442-446`).
- With no evidence, a neural_net whose written `checkpoint_path` is missing is refused (`:458-463`, G-Q4-SCALER). When the
  path exists, the run goes ahead. The report, priorities, run record and result then carry
  `step6_match: {"checked": false, "reason": …}`, and `scaler_note` begins "Step 6 match NOT checked" (`:499-514`).
- The claim "reproduces Step 6's run without its scaler" is gone. `as_written` now runs only when evidence shows that
  Step 6 scored unscaled.

**Gates and mutants** (`tests/test_ll8_attribution_cycle.py:612-731`). This is Beta's fixture: Step 6 scores first, on the
model at its written location, and the model is relocated second.

| Gate | What it shows | Mutant that turns it red |
|---|---|---|
| `LL8.q3_wrong_historical_transform_refused` | `as_written` + saved scores refused. `as_written` + saved hash refused. `resolved` + post-relocation (unscaled) scores refused. Non-vacuity: the relocated pin equals the original pin, the internal A-NORM of `as_written` is green (7.6e-6 ≤ 1e-5), and `as_written` is 13.59 from the scores Step 6 made | `evidence_scores_unchecked`, `evidence_hash_unchecked` |
| `LL8.q3_scaler_state_mismatch_refused` | Scores match (0.0), but `scaler_applied` false against a scaling run: refused | `evidence_scaler_state_unchecked` |
| `LL8.q3_as_written_needs_evidence` | `as_written` with no evidence is refused, even though it would match the unscaled Step 6 (0.0) | `as_written_without_evidence_allowed` |
| `LL8.q3_resolved_matches_step6_evidence` | Positive control: `resolved` on the relocated copy matches all three items (hash byte-equal), runs, and the outputs verify | (control) |
| `LL8.g_q4_scaler_refuses_relocated_nn` | Kept: relocated NN with no evidence refused for unset and for `resolved` | `q4_gate_removed` (new anchor `:458`) |
| `LL8.g_q4_as_written_runs_and_labels` | Changed: `as_written` runs only with evidence from Step 6 after relocation, and `step6_match.checked` is true with 3 items | (behaviour gate) |

**Limits.**
- A score hash is meaningful only when the evidence was scored on the same CPU code path with no tie-break key. A
  tie-break replaces the harness's `scores` with rank positions (`e2e_vote_harness.py:371-378`).
- For GPU-scored blocks, use saved scores with an `atol`. Beta measured 1.49e-8 on block 0.
- LL-8 does not fetch the evidence from a run record by itself. The person or W names the files. This is the smallest
  rule; reading `run_record.json` directly is a possible follow-up.

### Q5: the runner and the result file

**What changed** (`attribution_cycle.py`):
- `_result_target_problem` (`:317-330`) refuses a result path that:
  - lies outside `data/`;
  - already exists (a symlink counts);
  - is `--out-dir` or one of its parents;
  - is one of `OUTPUT_NAMES` (`:100`: `attribution_cycle.json`, `extraction_priorities.json`, `signed_attribution.npz`,
    `run_record.json`) directly in `--out-dir`;
  - lies inside `<out-dir>/_env`.
- `_publish` (`:333-347`) creates the file with `O_CREAT|O_EXCL`. It never overwrites, and it removes a partial file.
- In `run_attribution_cycle` (`:638-703`), path resolution is now inside the protected block (`:661`). A publication
  failure returns `status error`, exit 3 and `result_written: null`. The run's own status, class and message are kept
  under `before_publication`, and the reason, with the original refusal, goes to stderr (`:690-701`).

**Gates and mutants:**

| Gate | What it shows | Mutant |
|---|---|---|
| `LL8.result_file_distinct_and_never_overwritten` (`:733-782`, in-process) | Seven alias paths, and a parent of `--out-dir`, are refused with nothing created. A result path created by another writer during the run is not overwritten: error/3, its bytes kept, `before_publication.status` refused. A parent that is a regular file gives error/3 with the original reason kept. An out-dir with a NUL byte gives error/3 with nothing raised | `result_alias_allowed`, `result_overwrites`, `publish_error_uncaught` |
| `LL8.cli_exit_codes_and_result_file` (extended) | The ok run's output sha256s are verified **after** publication. A CLI alias exits 2 and creates nothing. A CLI publication failure exits 3, with "result not published" and "the run itself was refused" on stderr, no traceback, and the blocking file unchanged | (CLI gates do not run in mutant children) |
| `LL8.runs_and_A-NORM_inside` | Kept: outputs verified against the returned sha256s after `result.json` is published | — |

### Q7: import and caller state

**What changed:**
- Nothing is assigned at import. The module-top `CUDA_VISIBLE_DEVICES` line is gone; `REPO_ROOT` is at `:95`.
- `_CallerScope` (`:362-419`) replaces `_EnvRoots`:
  - Every `_env` directory is created first (`:380-381`), before any variable changes.
  - It then sets the four roots and `CUDA_VISIBLE_DEVICES=""`, resets `tempfile.tempdir` and puts the tree on `sys.path`.
  - If anything fails after the first change, it restores and re-raises.
  - On exit (`_restore` `:400-415`) it restores each variable's exact value or absence, `tempfile.tempdir`, `sys.path`
    (`:410`), the root logger's handlers and level (`:412-413`), and torch's CPU RNG state if torch was imported before the
    cycle (`:414`).
- The pinned miss report's own module-top clear (`e2e_miss_report.py:78`) runs inside the scope, so it is undone too.
  `basicConfig` (`:431`) still runs inside the cycle, and its handler is removed on exit.

**Gate:** `LL8.caller_state_restored` (`:784-803`). It runs `CALLER_PROBE` (`:234-289`) in a fresh child process.
- Sentinels before import: `CUDA_VISIBLE_DEVICES`, `TMPDIR` and `XDG_CACHE_HOME` set; `MPLCONFIGDIR` and `CUDA_CACHE_PATH`
  absent; no root handlers; torch seeded.
- A new `CUDA_VISIBLE_DEVICES` sentinel is set before the calls.
- Nothing changes after the import, after an ok NN call, after a refused call, or after a setup failure (injected:
  the last `_env` directory name holds a NUL byte, and the call returns `error`).
- `CUDA_VISIBLE_DEVICES` is `""` inside both cycles that ran.

**Mutants:** `cuda_hidden_at_import`, `cuda_not_restored`, `sys_path_left`, `root_logging_left`, `torch_rng_left` and
`setup_failure_leaks_env`. The last one removes both guards: directories made inside the env loop, and no restore on a
failed enter. Each guard alone keeps the gate green.

**Limit:** library state initialised during inference (thread pools, CUDA/ROCm runtime handles, imported modules) is not
undone. Plan §§6.3 and 6.7 still call for W to run LL-8 in a child process. The docstring says so.

### Q6: tests after landing

| Item | Change | Control |
|---|---|---|
| Absence precondition | `baseline_lacks_ac` (`test_ll8:212-218`) runs `git cat-file -e <sha>^{commit}` before testing path absence | `LL8.baseline_precondition` now also requires that `"0"*40` does **not** pass |
| In-process abstention mutant | `abstention_credit` (`test_ll8:228-231`): credit only if the hook ran, status is ok, a report exists, and the report fails the sparse predicate (`:895`) | A no-report control must get no credit |
| CLI settings hash | Taken before the first CLI child starts (`test_ll8:820-822`) and compared after all of them exit | — |
| LL-7 Step 6 comparator | `tests/test_ll7_signed_attribution.py:510-511`: `base_ok` needs both baseline runs to return rc 0 and a result before their differences define volatile fields. **This is in the LL-7 test file, which was edited. LL-7 code is not** | `both_base_runs_ok` recorded per family |

These four are harness fixes, so they have built-in negative controls rather than source mutants. Beta's other Q6 point
still stands: the snapshot-based no-write gate cannot see transient writes, or edits that leave an already-dirty git
status unchanged. Not changed here.

For the fresh-copy proof after LL-7 lands, pass `--baseline-rev <LL-7 landing sha>` to the LL-8 suite (plan §§1, 7). The
default stays `087bc366…`.

## Results (this worktree, CPU, taskset 2-6, suites one at a time)

- LL-7: 16/16 gates, 10/10 mutants (`data/ll78_fix/runs/ll7_1.log`).
- LL-8: 28/28 gates, 22/22 mutants (21 source, 1 in-process), 10 of 10 consecutive runs green
  (`data/ll78_fix/runs/ll8_x10c.results` `9be44780…`, 138-169 s per run, RSS ≤609 MB, largest child ≤618 MB). The code
  sha256s were checked unchanged at the end of the chain.
- An earlier 10-run chain (`ll8_x10.results` `6eaeab58…`) is not counted. Its run 1 went red on `LL8.no_write_outside_out`
  because I created this draft in `docs/` while the run was going; the gate caught a real write outside `--out`. Runs
  2-10 were green, but I edited already-untracked docs during them, which that gate cannot see (Beta's Q6 point). The
  clean chain ran with no edits.
- Other suites were not run here. The lead reruns them on a fresh copy.

## fix2: A-NORM tolerance scaled to the scores (2026-11-26, after the lead's red proof run)

The R2 counts above are superseded. On a fresh clone at `95fa8fa` the lead got 26/28 gates and 20/22 mutants
(`~/tfm_worktrees/_review/agents_20261126/ll8_proof_fail_20261126.log`). `LL8.g_q4_as_written_runs_and_labels` refused on
"A-NORM … 1.1444091796875e-05 > 1e-05". The R2 row for `LL8.q3_wrong_historical_transform_refused` above quotes 7.6e-6 for
the same quantity. Both values are real; they came from different trained models.

- Measured on the lead's red model: 1.1444e-05 in all 90 fresh processes (1, 2 and 5 threads), zero spread. Four green
  models: 1.07e-6 to 1.54e-6. The two float32 forwards use different batch shapes, so their summation order differs. The gap
  grows with the score size (up to 38.5 on unscaled `as_written` inputs), and NN training differs from run to run.
- Fix in `scripts/diagnostics/attribution_cycle.py` (`allowed_gap`): `allowed = atol + rtol × max|reference score|`, for
  A-NORM (`a_norm_atol`, `a_norm_rtol`) and for the Step 6 saved-scores check (`step6_evidence.scores.atol`, `.rtol`).
  Defaults are 1e-5 and 1e-5, declared in the file. Gap, atol, rtol, scale and allowed gap are recorded in the report. A NaN
  gap is now refused.
- New gates `LL8.anorm_tolerance_scales_with_scores` and `LL8.q3_evidence_tolerance_scales_with_scores`. New mutant
  `tolerance_unscaled`, which turns both gates red. Real mismatches are still refused (wrong transform 2.18, wrong
  checkpoint, injected 1e-3).
- Results: 30 of 30 runs green, 30/30 gates and 23/23 mutants each (20 in worktree
  `20261126-171331-fix2-ll8-anorm`, 10 in a fresh clone `~/tfm_worktrees/_proof/ll8_fix2_clone`). LL-7: 16/16 and 10/10
  once. `~/tfm_worktrees/_proof/ll8_fix2_logs/ll8_fix2_x30.results` `91c8ec91…`. Details:
  `READY_LL8_ATTRIBUTION_CYCLE_20261126.md`, fix2 block.
- Not changed: the LL-7 suite's fixed `A_NORM_ATOL = 1e-5` (`tests/test_ll7_signed_attribution.py:47,271`). LL-7 was frozen
  for this pass.

## Hit rate

None directly: the report is advisory. The changes decide which reports are allowed to exist. A report that would explain
a ranking Step 6 did not make is now refused when evidence is given, and is labelled "not checked" when it is not.
Whether following the reports changes pool hits is settled only by the graded LL-3 variant comparison on the walk-forward
at equal k against `k/1000` (LL-4, unit W), which is not built.
