# READY · LL-8: the attribution-cycle script, with required checkpoint pin, G-Q4-SCALER and a runner entry point (2026-11-26)

> **fix2, 2026-11-26 (after the lead's red proof run, 16:48).** Fix worktree
> `~/.local/state/api-agents/worktrees/20261126-171331-fix2-ll8-anorm`, detached at `95fa8fa`. The three LL-7 files are
> byte-identical to R2. This block supersedes the R2 test counts and file sha256 below.
> - **Null first:** the R2 code was not stable. On a fresh clone the lead got 26/28 gates and 20/22 mutants
>   (`~/tfm_worktrees/_review/agents_20261126/ll8_proof_fail_20261126.log`): `LL8.g_q4_as_written_runs_and_labels` refused with
>   "A-NORM … 1.1444091796875e-05 > 1e-05", and two mutants lost credit because their target gate was red unmutated.
> - **Cause (measured):** A-NORM compares two float32 forwards of one NN (`bundle.predict`, whole batch; the LL-7
>   attribution forward, small chunks). Different batch shapes take different summation orders. The `as_written` fixture
>   feeds unscaled inputs (up to 2.8e4), so how large the scores are depends on the trained model. The red run's model scored up to
>   38.5. On that model (copied from the lead's run) the gap was **1.1444e-05 in all 90 fresh processes, 30 each at 1, 2 and
>   5 threads, with zero spread**. Four green-run models (scores 0.44-2.25) gave 1.07e-6 to 1.54e-6, also with zero spread
>   (60 processes). It is not thread noise. It is summation order, scaled by the model's score size, and NN training
>   differs from run to run. Each model's float32 path differs from a float64 forward by 1.0e-5 to 1.4e-5. Evidence:
>   `data/ll8_anorm_measure/` (`measure.py` `e28378cf…`, `sweep_red.jsonl` `0ceb639e…`, `sweep_green.jsonl` `4a7febf8…`;
>   untracked).
> - **Fix** (`scripts/diagnostics/attribution_cycle.py`): `allowed_gap()` gives `allowed = atol + rtol × max|reference score|`.
>   A-NORM reads `a_norm_atol` and `a_norm_rtol` from the spec (reference: this script's own forward). The Step 6 saved-scores
>   check reads `step6_evidence.scores.atol` and `.rtol` (reference: the saved Step 6 scores). The defaults are
>   `A_NORM_ATOL_DEFAULT = A_NORM_RTOL_DEFAULT = STEP6_ATOL_DEFAULT = STEP6_RTOL_DEFAULT = 1e-5`. The report records the gap,
>   atol, rtol, scale and allowed gap (`a_norm_*`; Step 6 items: `max_abs_diff`, `atol`, `rtol`, `score_scale`,
>   `allowed_gap`). Negative or non-finite atol/rtol and non-finite scores are refused. The comparison is now
>   `not gap <= allowed`, so a NaN gap is refused (the old `anorm > tol` let NaN through).
> - **Why these defaults:** rtol 1e-5 is about 84 float32 epsilons. The worst measured case (1.144e-5 at scale 38.5) gets an allowed gap of 3.95e-4,
>   34× the gap. Every other measured model has at least 9× headroom. Across the 30 proof runs, the `as_written` internal A-NORM was
>   1.13e-6 to 9.54e-6, and the largest share of the allowed gap used was 0.245. A real mismatch is of the order of the scores: wrong historical
>   transform 2.18 (allowed 1.1e-5), scaler gap 38.4 in the red fixture. These are still refused (`LL8.q3_wrong_historical_transform_refused`,
>   `LL8.anorm_refuses_mismatched_forward`, both green with their mutants killed).
> - **Step 6 check had the same weakness**: a fixed `atol` 1e-5 on scores that can reach about 38. It is treated the same way. In the
>   fixtures Step 6 and this script take the same whole-batch path, so the measured gap there is 0.0 (red run `q4_measured`).
> - **New gates:** `LL8.anorm_tolerance_scales_with_scores` and `LL8.q3_evidence_tolerance_scales_with_scores`. Each injects an
>   offset above atol but inside atol + rtol×scale (rtol declared 1e-2, so the offset is far above float noise), which is
>   accepted. Twice the allowed gap is refused. **New mutant** `tolerance_unscaled` (`return atol + rtol * scale` →
>   `return atol`) brings back the fixed tolerance and turns both gates red. Re-anchored mutants: `anorm_skipped`
>   (`if not anorm <= a_allowed:`), `evidence_scores_unchecked` (`if not gap <= allowed:`). The test's own non-vacuity checks
>   now use the module's `allowed_gap`, not a fixed 1e-5 (`anorm_recorded_ok`, `allow_aw`, `allow6`, `allow6_first`).
> - **Tests fix2:** **30 of 30 runs green, 30/30 gates and 23/23 mutants (22 source + 1 in-process) in every run**. That is 20
>   consecutive runs in the fix2 worktree and 10 in a fresh clone of `~/distributed_prng_analysis` detached at `95fa8fa` with
>   only the five landing files (`~/tfm_worktrees/_proof/ll8_fix2_clone`, `--baseline-rev 95fa8fa8…`, logs outside it).
>   170-256 s per run, RSS ≤622 MB, largest child ≤624 MB. LL-7 once: 16/16 gates, 10/10 mutants. Results
>   `~/tfm_worktrees/_proof/ll8_fix2_logs/ll8_fix2_x30.results` `91c8ec91…`. Code sha256s were unchanged from start to end of
>   the chain. Files: `attribution_cycle.py` 763 lines `678334bf…`, `test_ll8_attribution_cycle.py` 1015 lines `3d6ffd91…`.
> - **Not changed (LL-7 is frozen for this pass):** `tests/test_ll7_signed_attribution.py:47,271` still compares attribution forwards with a fixed
>   `A_NORM_ATOL = 1e-5`, the same pattern. It was green here, but its fixtures were not measured for this weakness [UNVERIFIED].

> **R2 fix pass, 2026-11-26 (after Beta X-LL7-LL8 R1).** Fix worktree
> `~/.local/state/api-agents/worktrees/20261126-153649-fix-ll8-beta-r1`, detached at main `95fa8fa`. The R1 text below is
> kept, and is corrected where R2 changed it (marked **R2**). Positions, file:line, gates and mutants are in
> `docs/drafts/loop_v1/X-LL7-LL8_R2_ALPHA_CLOSING_NOTE_DRAFT.md` (not sent).
> - **Q3:** a Step 6 match needs evidence. The spec may name `step6_evidence` (saved scores, the harness score hash,
>   `scaler_applied`). When it is given, LL-8 checks its own forward against it and refuses on mismatch for either
>   `scaler_source`. `as_written` without evidence is refused. A relocated NN without evidence is refused. Without
>   evidence, the run says `step6_match.checked: false`. The "reproduces Step 6" claim is removed.
> - **Q5:** the result file must be distinct from every output and never overwrites a file. Path and publication failures
>   return error/3 with `result_written: null` and the reason on stderr.
> - **Q7:** nothing is set at import. `_CallerScope` hides the card only while the cycle runs and restores the caller's
>   env (absence included), `tempfile.tempdir`, `sys.path`, root logging and torch's RNG. The `_env` directories are made
>   before any variable changes.
> - **Q6:** the baseline must resolve to a commit, the abstention mutant needs a completed report, and the settings hash
>   is taken before the CLI children start.
> - **Tests R2:** 28/28 gates, 22/22 mutants, 10 of 10 consecutive runs green (`data/ll78_fix/runs/ll8_x10c.results` `9be44780…` in
>   the fix worktree). File: `scripts/diagnostics/attribution_cycle.py` 714 lines, `tests/test_ll8_attribution_cycle.py`
>   942 lines; sha256 in `MANIFEST_LL8_20261126.txt`.

Same worktree and base as LL-7 (`087bc366fb19…`). **Prepared, not landed. It needs LL-7 landed first.** Nothing was
committed or pushed, and no pipeline was launched. CPU only. Plan §5 (`PLAN_LAND_LL7_LL8_20261126.md`). Owner decision
D3 is decided (`OWNER_RULING_ll78_plan_20261126.txt:2-3`). Unit W (WATCHER automation) is **not built**. This unit only
makes LL-8 callable by a later runner.

**Pools and hits are unchanged.** The script is new and stand-alone. Nothing imports it: tracked `.py` files, untracked
`.py` outside `data/`, and Step 6 (gate). It writes only under `--out-dir` and an optional `--result-file`.

## Prior record

**Searches run:** the same S1/S2 search as the LL-7 note (its pattern includes `LL-8|attribution_cycle|G-Q4|scaler_source`),
plus:
```
sed -n 840,902p docs/LEADS.md                                   (L-10, which cites attribution_cycle.py a30cc50f…)
git show ch14-learn:scripts/diagnostics/attribution_cycle.py    (blob f4a8adbd; file sha256 a30cc50f…)
sha256sum scripts/diagnostics/e2e_miss_report.py                (= pin ec7c7ad1…6d116d76)
sed -n 91-172p why_report_flags.py; grep -n _raise_why_flag -A30 training_health_check.py   (flag format)
```
**Documents that already decide or record the subject:**
- Plan §5 (LL-8 changes 1-3, tests, mutants) and §6 (unit W: needs a runner-callable LL-8; W itself not in scope here).
- D3, checkpoint pin required (`OWNER_RULING_ll78_plan_20261126.txt:2-3`).
- Beta `X-LL6-BUNDLE_R1_BETA_REVIEW.md` Q4 `:52-54` (scaler-source gap 4.55; "Apply the parity gate to the actual inference
  paths before interpreting such attribution") and Q5 `:60` (wrong-checkpoint mutant).
- TODO-WHY-1 (`logs/e2e_session/OWNER_RULINGS_pending_list_20261124.txt:27-28`, `docs/LEADS.md:891-897`): until W is built,
  the lead runs LL-8 by hand after each block. The owner's 07:46 ruling: the queue half comes after real reports.
- Flag format: `why_report_flags.py:1-45`, `:97-103` (`flag_id_of`); `training_health_check.py:1225-1228` (`why_flag_id` =
  `"<model_type>@<anchor>"`), `:1231-1259` (`_raise_why_flag`).
- **`docs/LEADS.md` L-10 (`:843-902`)** is OPEN. It was found with branch `attribution_cycle.py` `a30cc50f…`, run by hand on block 0.

**Labels:**

| Item | Label |
|---|---|
| LL-8 script (branch blob) | ALREADY RECORDED (plan §5; L-10 cites its use) |
| Miss-report default = this tree's copy | ALREADY RECORDED (plan §5.2 item 1) |
| Checkpoint pin required | ALREADY RECORDED; decided D3 |
| G-Q4-SCALER gate and its stated limit | ALREADY RECORDED in the plan (§5.2 item 3; NEW relative to Beta's Q4) |
| Function entry point, `--model-family`, `--flag-id`, `--result-file`, exit codes 0/2/3, result file | NEW (lead's task 2026-11-26: "make sure LL-8 can be called by a later runner") |
| Out-dir env roots (TMPDIR/MPLCONFIGDIR/… under `--out-dir`) | ALREADY RECORDED (plan §5.3; Beta Q5 `/tmp/matplotlib-*`) |
| L-10 status | ALREADY RECORDED; **unchanged** (equivalence check below) |

**Not searched:** the host, ser8 archives, the private repository, the rigs, `ch14-learn`'s untracked `data/` (where
the L-10 outputs live), and whether run H's archived NN sidecar has its written `checkpoint_path` on disk [UNVERIFIED]. If
it does not, LL-8 now refuses that NN unless `scaler_source: "as_written"` is set.

## Rebase
`scripts/diagnostics/attribution_cycle.py` is not on 087bc36. The files it calls (`models/inference_bundle.py`,
`models/feature_manifest.py`, `scripts/diagnostics/e2e_miss_report.py`, `per_survivor_attribution.py`) are unchanged since
`933a4a0`. The pinned miss-report sha256 `ec7c7ad1…` equals this tree's copy. The branch anchors the plan cites (`:56`,
`:57`, `:58`, `:192`, `:206`, `:210-212`, `:222-224`, `:269-272`) refer to the branch blob, and each was changed as planned.
**New line numbers (R2):** default path `:97`, pin `:434-437`, `as_written` evidence rule `:442-446`, Q4 gate `:458-463`,
Step 6 evidence `:142-193` and `:499-514`, A-NORM `:520-524`, result-path rule `:317-330`, `_publish` `:333`,
`_CallerScope` `:362`, flag check `check_flag`, entry point `:638`, CLI `main` after it.

## What changed relative to branch blob `f4a8adbd` (537 lines, new file)
1. `MISS_REPORT_DEFAULT = REPO_ROOT / "scripts/diagnostics/e2e_miss_report.py"` (`:76`; the branch pointed into
   `~/tfm_worktrees/e2e-vote`).
2. **Pin required (D3)** `:290-293`: `expect_checkpoint_sha256` must be 64 lower-case hex. A wrong pin is refused at `:302`.
   `run_record.json` gets `model_binding` (`:450-456`): the resolved checkpoint path and sha, the pin, the sidecar's
   **written** checkpoint path and whether it exists, `feature_schema_hash`, `scaler_source`, `normalize_features`.
3. **G-Q4-SCALER and Step 6 evidence (R2, replaces R1 item 3).**
   - An NN whose written `checkpoint_path` does not exist is refused unless the spec names `step6_evidence`.
   - `as_written` is refused without evidence.
   - Evidence (saved scores, harness `scores_sha256`, `scaler_applied`) is checked against this run's forward. A mismatch
     is refused for either `scaler_source`.
   - The report, priorities, run record and result carry `step6_match` (checked or not, with the reason) and
     `scaler_note`. The A-NORM scope is written into the report (`a_norm_scope`).
4. **Runner entry point** `run_attribution_cycle(spec, out_dir, model_family=None, flag_id=None, miss_report=None,
   miss_report_sha256=…, result_file=None)` `:477`. It never raises, returns the result dict and writes it as JSON
   (`RESULT_FORMAT = tfm.ll8.attribution_cycle.result.v1`):
   - `status` is `ok`, `refused` (a `CycleError`) or `error` (anything else, with `traceback_tail`).
   - `exit_code` is 0, 2 or 3. The CLI exits with it.
   - The dict also carries `error_class`, `message`, `model_family`, `flag_id`, the output paths and sha256s, the checkpoint
     sha, `scaler_source`, `seconds` and `peak_rss_mib`.
   - Where the result is written: `--result-file`, or else `<out-dir>/result.json`. When the out-dir already exists or lies
     outside `data/`, the result is not written there; `result_written` is then None.
   - **R2:** the result file is refused if it is a cycle output, lies inside `_env`, is the out-dir or a parent of it, or
     already exists. It is created exclusively. A failure resolving paths or publishing gives error/3,
     `result_written: null` and `before_publication`, with the reason on stderr.
5. `--model-family` and `--flag-id` (`check_flag` `:235`). The flag id must be `<family>@<anchor>`. Its family must equal
   `--model-family`, if given, and the loaded model's family (`:304`). Both are recorded in `run_for` (report, priorities,
   run record). The flag files are not read or written.
6. `TMPDIR`, `XDG_CACHE_HOME`, `MPLCONFIGDIR` and `CUDA_CACHE_PATH` point under `<out-dir>/_env` while the cycle runs, and
   are restored afterwards. **R2:** `_CallerScope` `:362` replaces `_EnvRoots`. It also scopes `CUDA_VISIBLE_DEVICES`
   (no longer set at import), `sys.path`, root logging and torch's RNG, and creates the directories first.

The analysis core (`band_members`, `band_shares`, `recurring`, `priorities`) is byte-identical to the branch
(`diff` of the `# pure core` section: identical).

## What is unchanged
- Every existing file. Pools, the grader and settings: `watcher_policies.json` and `agent_manifests/*.json` keep the same
  sha256 across CLI runs (gate).
- **The analysis output equals the branch version's.** On the same fixture spec, branch `a30cc50f…` (the version cited by
  L-10) and this script produce identical `attribution_cycle.json` and `extraction_priorities.json`, apart from the new
  `run_for`, `scaler_note` and `a_norm_scope`, and identical `signed_attribution.npz` arrays
  (`data/ll78_build/equiv/`, one-off check, not a suite gate). So L-10's numbers are not changed by the landing changes, for
  any input the new gates accept.

## Hit rate: prediction and the measurement that settles it
- **None directly.** The report is advisory. The grader is the only measurement.
- **What changes is which runs are allowed.** A relocated NN directory used to give a report that explained a ranking
  Step 6 did not make. On the fixture, Step 6's scores differed from the resolved-scaler bundle by **5.73** (Beta measured
  4.55 and 1.89-2.19). Those runs are now refused, or labelled when `as_written`. A wrong-checkpoint report is refused. The
  prediction is that fewer why-reports point walk-forward tests at the wrong features. The measurement that settles it is
  the graded LL-3 variant comparison on the walk-forward (LL-4), at equal k, against `k/1000`, for the variants the reports
  name. That is unit W plus TODO-WHY-1's queue half, and is not built.

## Tests
`PYTHONDONTWRITEBYTECODE=1 python3 -u -B tests/test_ll8_attribution_cycle.py --out <run>/out --boundary <run>` (652 lines).
Baseline `087bc366fb19…`; once LL-7 lands, pass `--baseline-rev <LL-7 landing sha>`. The precondition holds for both:
the baseline lacks the script, and the tree has LL-7.

- **R2: 28/28 gates, 22/22 mutants (21 source + 1 in-process). 10 of 10 consecutive runs green** (fix worktree
  `data/ll78_fix/runs/ll8_x10c.results` `9be44780…`). An earlier chain (`ll8_x10.results` `6eaeab58…`) had run 1 red on `LL8.no_write_outside_out` because I created the closing-note draft in `docs/` while it ran (the gate was right; runs 2-10 green); it is not counted. New gates: `LL8.q3_wrong_historical_transform_refused`,
  `LL8.q3_scaler_state_mismatch_refused`, `LL8.q3_as_written_needs_evidence`, `LL8.q3_resolved_matches_step6_evidence`,
  `LL8.result_file_distinct_and_never_overwritten`, `LL8.caller_state_restored`. New mutants:
  `as_written_without_evidence_allowed`, `evidence_scores_unchecked`, `evidence_hash_unchecked`,
  `evidence_scaler_state_unchecked`, `result_alias_allowed`, `result_overwrites`, `publish_error_uncaught`,
  `cuda_hidden_at_import`, `cuda_not_restored`, `sys_path_left`, `root_logging_left`, `torch_rng_left`,
  `setup_failure_leaks_env`.
- R1: 22/22 gates, 9/9 mutants (8 source + 1 in-process), 20 of 20 consecutive runs green
  (`data/ll78_build/runs/ll8_x20.results` `9a3fbc45…`; 81-128 s, RSS ≤608 MB, largest child ≤618 MB).
- **Gates:**
  - Branch end-to-end checks: A-NORM inside, a planted signal ranks first, per-run columns are context only, a sparse
    cohort abstains, disjoint bands, advisory label and LL-3 variants, and the run record binds the model.
  - Refusals: votes sha, miss-report sha, out-dir outside `data/`, out-dir exists (untouched).
  - Missing and short pin. Wrong pin on a same-family, same-names NN (`neural_net_alt`), with a right-pin control.
  - **G-Q4 refuses a relocated NN** for `resolved` and for unset. Non-vacuity: Step 6 on that dir differs from the
    resolved bundle by 5.73 and from `as_written` by 0.
  - **`as_written` runs and labels** the report.
  - A-NORM refuses an injected forward offset.
  - Family and flag checks: 5 refusals and an accepted flag recorded in `run_for`.
  - **CLI exit codes 0/2/3 with result files.** Writes only under `--out-dir`. Settings files unchanged. Nothing imports
    the script. A no-write gate with a negative control.
- **Mutants:** `pin_optional`, `wrong_pin_ignored`, `q4_gate_removed`, `default_path_other_worktree`, `anorm_skipped`,
  `nested_bands`, `global_counted_as_seed_evidence`, `family_check_skipped` (source). `abstention_ignored` is in-process,
  because a source edit of the sha-pinned miss report would be refused by the pin.
- **Peak RSS of one cycle** on the 600-row fixture is about 600 MB (process). Block 0 is 12,156 rows, so its RSS is not
  measured here [UNVERIFIED]. Plan §6.6 item 6 asks for it before W2.
- Regression suites: as in the LL-7 note, run on this tree with both units present (one tree). All are green except the
  four `land_defaults` lightgbm child-call gates, which are also red on clean 087bc36.

## Not handled
- **Unit W** (runner, WATCHER hook, switch). Not built, as the task says. What LL-8 now gives it: a function and a CLI, a
  result file, exit codes, and `--model-family`/`--flag-id`. What W still needs (plan §6.4-6.5): to find the graded block and
  the votes for a flag (Q-B), the attach step (`why_report_flags.attach`, which needs a report path and `--by`), and the
  `why_report_failed` state. That state does not exist in `why_report_flags.py` today: a flag is open until something is
  attached (`:146-148`). This is a change request to the benching-switch work, not invented here.
- **A-NORM limit:** it checks the attribution against this script's own forward. **R2:** the comparison with Step 6's
  saved scores is `step6_match`, which is made only when the spec names `step6_evidence`. LL-8 does not find that
  evidence by itself: the person running it, or W, names the files.
- **Caller state:** library state initialised during inference is not undone. W should still run LL-8 in a child
  process (plan §§6.3, 6.7).
- LL-8 does not read Chapter 13 diagnostics, so Finding 2(b) does not reach it (plan §4). D2 still applies.
- The NN integrated-gradients residual is reported, not bounded.
