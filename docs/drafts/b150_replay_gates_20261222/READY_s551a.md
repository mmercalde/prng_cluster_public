# READY s551a: B150, tests-only round for the two replay gates (LL6, LL8)

Base: 5de7056834fc90caea8307d63edf11f127a165bf
Main at launch: 5de7056834fc90caea8307d63edf11f127a165bf (worktree HEAD checked first; equal)
Proof and scratch folders: `~/s551a_scratch/` (clones `base`, `pkg`, `verify`, `verify2`, run scripts and logs);
test outputs under the worktree's `data/s551a_new/` (git-ignored). Copies of the logs cited here are in `logs/`
beside this file.

## Prior record

Searches run (worktree at BASE + package; `/bin/grep`, so .gitignore does not hide files):

```
/bin/grep -l -- "<pat>" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* \
    docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
/bin/grep -rl -- "<pat>" docs/exchange/
  with <pat> = B150 | as_written | relocated_dir_bundle_keeps_scaler | nn-nan-fill\|nn_nan_fill
```

Documents found that decide or record the subject (read at the lines given):

- `~/b150_t_inputs/RULING_1402.txt` part A (owner, 2026-12-22 2:02 PM; outside the repository): keep B150's refusal;
  one tests-only round; the replay gates keep their meaning on a sidecar without the fill; a refusal gate and a
  control; list the "as written" callers and the reach; stop and report if code must change.
- `docs/exchange/from_beta/X-B150-NN-NAN-FILL_R1_BETA_REVIEW.md:93`: Beta's Q3. A moved folder loaded "as written"
  lost the fill; Beta suggested refusing a fill-on sidecar with no policy or zero-column list, and said "Keep that
  historical capability" (the replay).
- `docs/exchange/to_beta/X-B150-NN-NAN-FILL_R2_ALPHA_REVIEW_REQUEST_fix_round.md:93`: Alpha's answer to Q3. The
  refusal is in `load_inference_bundle` (both sources) and in Step 6. "Off and pre-B150 models: as before."
  `:41` cites `X-1B-STEP6-NN_R1_BETA_REVIEW.md:57-59` and `X-LL7-LL8_R1_BETA_REVIEW.md:54-60` as keeping
  `as_written` as a historical replay (cited there; not re-read here).
- `docs/exchange/to_beta/X-1B-STEP6-NN_R1_ALPHA_CLOSING_NOTE.md`: names `LL6.relocated_dir_bundle_keeps_scaler`
  (keyword hit, the 1b record of that gate).
- `docs/TODO_CONSOLIDATED.md:402`: row B150.
- `~/b150_t_inputs/READY_B149_B150.md`, `PROOF_LIST_B150.md` and `reds/` (the landing proof that found the two reds).

Items this document raises:

| Item | Label |
|---|---|
| Replay gates moved to a fixture trained with `--nn-nan-fill off` | NEW (asked for by RULING_1402 A.2) |
| Refusal gate and control in each file | NEW (asked for by RULING_1402 A.2); the refusal itself is ALREADY RECORDED (Beta R1 Q3; R2 request :93; RULING_1402 A.1) |
| Reach: a relocated fill-on model cannot be replayed "as written" | ALREADY RECORDED (RULING_1402 A preamble and A.3) |
| In the cycle the refusal surfaces as status `error`, exit 3, `BundleError`, not `refused`, exit 2 | NEW (measured here; Stopped on 1) |
| `LL8.nothing_imports_attribution_cycle` is red while the package's new test file is untracked | NEW (measured here; Limits 1) |

Not searched: the host, ser8 archives, the private repository, project files outside the repository.

## What changed

Only `tests/test_ll6_inference_bundle.py` and `tests/test_ll8_attribution_cycle.py`. Every other file is
byte-identical to the package: each path the package changes was compared with `cmp` against a clone with only the
package applied, and there was no difference. `models/inference_bundle.py` is unchanged. The package applied with
`--exclude=docs/TODO_CONSOLIDATED.md`; its to-do hunk failed `git apply --check`
(`error: patch failed: docs/TODO_CONSOLIDATED.md:2`), as the brief allowed. So `package_b150_with_s551a.diff` does
not contain the to-do file. It holds the package's other 95 paths (50 of them git-ignored draft files, added with
`git add -f`) plus the two test files: 97 paths. Applied to a fresh BASE clone it reproduces this tree byte for byte
(97 paths, `cmp`, 0 mismatches).
`tests_only_s551a.diff` applied on top of the package reproduces both test files.

## The fixture route (why the sidecars declare the fill, and the change)

- Step 5's `--nn-nan-fill` defaults to `on` (`meta_prediction_optimizer_anti_overfit.py:4908`). The trial workers get
  `--nan-fill train_mean` when it is on (`:4172-4176`). The sidecar block `nn_nan_fill` is written by
  `_s115_sidecar_records` (`:4167-4169`) whenever `_b150_fill_sidecar` returns a block. That function returns None
  when the setting is not `on` (`:4210-4214`). LL6's fixture trainer passes no fill flag
  (`tests/test_ll6_inference_bundle.py:190-201`), so since B150 every fixture NN declares the fill. LL8 uses the same
  fixtures (`tests/test_ll8_attribution_cycle.py:496`).
- The bundle refuses only a sidecar whose block says `setting == "on"`. A sidecar without the block returns None
  (`models/inference_bundle.py:157-163`), and the refusal is raised at `:320-322`.
- **Route used: the real one.** A third NN is trained by the real Step 5 CLI with `--nn-nan-fill off`
  (`tests/test_ll6_inference_bundle.py:191-192`, job added at `:207-208`; tag `neural_net_nofill`, `:69-70`). Its
  sidecar has no `nn_nan_fill` key; each replay gate checks that key's absence as part of its condition
  (`tests/test_ll6_inference_bundle.py:683`, `:698`; `tests/test_ll8_attribution_cycle.py:687`, `:762`).
  No JSON was edited by hand beyond the relocation edit the gates already made (`checkpoint_path`).
- `build_fixtures(out, nofill_nn=False)` (`tests/test_ll6_inference_bundle.py:158`): LL6 and LL8 pass True (`:556`;
  LL8 `:496`). `test_ll7_signed_attribution.py:239` calls it without the keyword and gets the same five models as
  before.
- Cost: one more NN fit (`--trials 1 --k-folds 2`) in the fixture pool, in parallel with the others. LL6's wall time
  was 167.8 s on BASE and 165.8 to 185.5 s here.

## Gates: what each measured before and measures now

LL6 (`tests/test_ll6_inference_bundle.py`):

| Gate | On main (BASE) | Now |
|---|---|---|
| `LL6.relocated_dir_bundle_keeps_scaler` (`:679-704`) | The NN (pre-B150 sidecar), relocated so the written `checkpoint_path` is missing. Step 6 scales; the default bundle (`resolved`) equals Step 6; the `as_written` bundle loads unscaled and differs from Step 6 by more than 1e3 × atol. | The same assertions, unchanged, on the `--nn-nan-fill off` NN, plus "sidecar has no `nn_nan_fill`". A refusal from Step 6 or from either load now makes the gate red with its message; before, it ended the run (the NEW red in `reds/`). |
| `LL6.relocated_fill_on_as_written_refused` (`:716-729`, new) | — | The default (fill on) NN, relocated the same way. Sidecar `setting == "on"`. The `as_written` load raises `BundleError` whose text holds `scaler_source=as_written`, `declares --nn-nan-fill on` and `(checkpoint_missing)`. Non-vacuity: the default bundle of the same folder loads with the scaler and `nan_fill`. |
| `LL6.fill_on_as_written_loads_with_readable_checkpoint` (`:730-752`, new control) | — | The same fill-on sidecar. Its `checkpoint_path` points at a readable copy of the same checkpoint, and that is the only key that differs from the trained sidecar. The `as_written` load succeeds with the scaler and `nan_fill='train_mean'`, and equals Step 6 within atol (measured 0.0). |

LL8 (`tests/test_ll8_attribution_cycle.py`). The seven q3/G-Q4 gates (`:672-675`) are
`g_q4_scaler_refuses_relocated_nn`, `g_q4_as_written_runs_and_labels`, `q3_wrong_historical_transform_refused`,
`q3_scaler_state_mismatch_refused`, `q3_as_written_needs_evidence`, `q3_resolved_matches_step6_evidence` and
`q3_evidence_tolerance_scales_with_scores`:

| Gate | On main (BASE) | Now |
|---|---|---|
| The seven q3 gates (`:672-826`) | The fixture NN (pre-B150): Step 6 scores first, the model is relocated second; pre-1b Step 6 (`a85adb19`) on the relocated folder is unscaled. The `as_written` cycle with that evidence runs and matches it; wrong evidence, a scaler-state mismatch or no evidence are refused; resolved with matching evidence runs; the tolerance scales. | The same assertions, unchanged, on the `--nn-nan-fill off` NN (`NN_Q3`, `:680`). The pin compared is `ck[NN_Q3]` (`:779`). `g_q4_as_written_runs_and_labels` also requires that the sidecar has no `nn_nan_fill` (`:762`). A refusal from Step 6 or a bundle load in the shared setup (`:685-702`) makes every requested q3 gate red with its message instead of ending the run. |
| `LL8.q3_fill_on_as_written_refused` (`:830-856`, new) | — | The default (fill on) NN relocated (`relocate_nn(..., "models_nn_relocated_fill_on")`). The direct `as_written` load raises `BundleError` with `(checkpoint_missing)` and `declares --nn-nan-fill on`. The real cycle (`run_attribution_cycle`, `as_written`, with Step 6 evidence) ends `status error`, `exit 3`, `error_class BundleError`, message with `(checkpoint_missing)`, no report, `files=['result.json']`. Non-vacuity: Step 6 on the same relocated folder scales. |
| `LL8.q3_fill_on_as_written_runs_with_readable_checkpoint` (`:857-885`, new control) | — | The same fill-on sidecar with a readable `checkpoint_path` (the only differing key). The `as_written` cycle with Step 6 evidence (`scaler_applied: true`) runs `ok`: `step6_match.checked` true, scaler applied, `model_binding.scaler_source == "as_written"`, `sidecar_written_checkpoint_exists` true. |

## Mutants

All patch a copy; the real files are never edited. LL6 uses its harness unchanged: a code dir holding the patched
copy, put first on `sys.path` (`tests/test_ll6_inference_bundle.py:421-447`). LL8's harness patched only
`attribution_cycle.py`, so it now takes a fifth field, the file to patch (`IB_REL`, `:68`). Its runs get `--ib-file`
(`:218`, `:414-415`). The patched copy is registered as `models.inference_bundle` before any import of it
(`:441-448`), and the run stops if the import resolves elsewhere (`:507-508`).

| Mutant (in both files' lists) | Change in a copy of `models/inference_bundle.py` | Target gate(s) | Result |
|---|---|---|---|
| `fill_refusal_removed` | `_nf_why = nan_fill_problem(meta2, sc)` → `_nf_why = None` | LL6 `relocated_fill_on_as_written_refused`; LL8 `q3_fill_on_as_written_refused` | killed (both) |
| `old_sidecar_refused` | `if not (isinstance(block, dict) and block.get("setting") == "on"):` → `if False:` (an old sidecar refused everywhere, Step 6 included) | LL6 `relocated_dir_bundle_keeps_scaler`; LL8 `g_q4_as_written_runs_and_labels` | killed (both) |
| `old_sidecar_as_written_refused` | `if _nf_why:` → `if _nf_why or (scaler_source == "as_written" and not (meta2 or {}).get("nn_nan_fill")):` (only the bundle's `as_written` load of an old sidecar) | same as above | killed (both); the red is the bundle's `BundleError ... (scaler_source=as_written ...)`, not Step 6 |
| `fill_on_as_written_always_refused` | `if _nf_why:` → `if _nf_why or (scaler_source == "as_written" and ((meta2 or {}).get("nn_nan_fill") or {}).get("setting") == "on"):` | LL6 `fill_on_as_written_loads_with_readable_checkpoint`; LL8 `q3_fill_on_as_written_runs_with_readable_checkpoint` | killed (both) |

The existing `LL6.scaler_source_default_as_written` mutant still targets the replay gate and is still killed.

## Commands and last lines

Environment for every run: `source ~/venvs/torch/bin/activate`;
`OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1`.
Script form with the arguments from `PROOF_LIST_B150.md` (#35, #37): `python3 -B -u <file> --out data/<folder>`.
The files were run one at a time: each file's no-write gate would see the other's writes under `data/`. Neither
file starts anything named `*coordinator*`, `window_optimizer*`, `watcher_agent*` or `beta_relay*`. Its children are
the Step 3 runner, the Step 5 CLI, the Step 6 runner and itself (mutants), all on synthetic fixtures.

Intermediate runs (before the last mutant was added) and BASE:

| Run | Tree | Last lines |
|---|---|---|
| `logs/ll6.BASE.log` | `~/s551a_scratch/base` = BASE, no package | `14/14 gates pass; mutants killed 13/13; wall 167.8 s` · `rc=0` |
| `logs/ll8.BASE.log` | same | `LL-8 self-test: 30/30 gates, 23/23 mutants killed, 136.2 s ... -> PASS` · `rc=0` |
| `logs/ll6.NEW_r1.log` | this worktree, first version | `16/16 gates pass; mutants killed 15/16` · `rc=1`: `old_sidecar_refused` ended the mutant run through Step 6's refusal (no summary). Fixed by widening the guard (above). |
| `logs/ll6.NEW_r2.log` | this worktree | `16/16 gates pass; mutants killed 16/16; wall 183.5 s` · `rc=0` |
| `logs/ll8.NEW_r1.log` | this worktree (package applied, **uncommitted**) | `LL-8 self-test: 31/32 gates, 26/26 mutants killed, 135.6 s ... -> FAIL` · `rc=1`. The one red is `LL8.nothing_imports_attribution_cycle`: "untracked .py (outside data/) naming it: ['tests/test_b150_attack_s518a.py']" (Limits 1). |
| `logs/ll8.STAGED.log` | `~/s551a_scratch/pkg` = BASE + package + these two files, all **staged** (index only, no commit), as after landing | `LL-8 self-test: 32/32 gates, 26/26 mutants killed, 115.4 s ... -> PASS` · `rc=0` |
| `logs/ll6.STAGED.log` | same | `16/16 gates pass; mutants killed 16/16; wall 165.8 s` · `rc=0` |

**Final runs (the delivered files, with `old_sidecar_as_written_refused` added):**

| Run | Tree | Last lines |
|---|---|---|
| `logs/ll8.STAGED2.log` | `~/s551a_scratch/pkg`, package + these two files **staged** (as after landing) | `LL-8 self-test: 32/32 gates, 27/27 mutants killed, 103.8 s ... -> PASS` · `rc=0` |
| `logs/ll6.STAGED2.log` | same | `16/16 gates pass; mutants killed 17/17; wall 168.0 s` · `rc=0` |
| `logs/ll6.NEW_r3.log` | this worktree (package uncommitted) | `16/16 gates pass; mutants killed 17/17; wall 185.5 s` · `rc=0` |
| `logs/ll8.NEW_r2.log` | this worktree (package uncommitted) | `LL-8 self-test: 31/32 gates, 27/27 mutants killed, 125.1 s ... -> FAIL` · `rc=1`. The only red is `LL8.nothing_imports_attribution_cycle` on the untracked `tests/test_b150_attack_s518a.py` (Limits 1); it is green in the staged tree. |

Gate and mutant counts, BASE → final: LL6 14 → 16 gates, 13 → 17 mutants; LL8 30 → 32 gates, 23 → 27 mutants
(22 → 26 source mutants plus the in-process `abstention_ignored`). Every gate green on BASE is green in the staged
final tree.

## Callers of an "as written" load, and what changes in reach

Commands: `grep -rn "as_written" --include=*.py . | grep -v "^./tests/\|^./docs/"`;
`grep -rn "scaler_source\s*=" --include=*.py .` (outside `tests/`); `/bin/grep -rln "scaler_source"` outside `.git`,
`data`, `docs` and `tests` (any file type): only `scripts/diagnostics/attribution_cycle.py` and
`models/inference_bundle.py`.

- `scripts/diagnostics/attribution_cycle.py:499`: `load_inference_bundle(spec["models_dir"], device="cpu",
  scaler_source=scaler_source)`. The value comes from the spec's `scaler_source` (`:487`, default `"resolved"`).
  `"as_written"` without `step6_evidence` is refused before the load (`:491-494`). This is the only call outside
  `tests/` that can ask for "as written".
- Not an "as written" caller: `chapter_13_orchestrator.py:746-747` calls `load_inference_bundle` without
  `scaler_source`, so it gets the default `"resolved"` (`models/inference_bundle.py:294-295`).

**Reach, in plain words.** A neural net trained with the fill on (Step 5's default since B150), then moved so that the
checkpoint path written in its sidecar no longer exists, cannot be replayed "as written". The bundle refuses it, and
an attribution cycle run with `scaler_source: "as_written"` ends with status `error`, exit 3, `BundleError`, cause
`checkpoint_missing`. The same model still loads "as written" when its written checkpoint path is readable, and still
loads by default ("resolved") after a move. Older models are unaffected: a sidecar without `nn_nan_fill` (every model
written before B150, and any model trained with `--nn-nan-fill off`) is never refused by this check, and its "as
written" replay loads unscaled and matches the pre-1b Step 6 scores, as on main.

## Limits

1. **`LL8.nothing_imports_attribution_cycle` depends on git state.** The gate fails on any untracked `.py` outside
   `data/` that names `attribution_cycle` (`tests/test_ll8_attribution_cycle.py:1092-1095`, gate at
   `:1102`). The package adds `tests/test_b150_attack_s518a.py`, whose docstring names it (`:409`). With the package
   applied but uncommitted the gate is red; with the package staged it is green, because the docstring line does not
   match the gate's tracked-file pattern (checked: 0 matches). The lead's rerun must stage or commit the package
   before running LL8. The lead's earlier NEW log stopped before this gate, so it never showed this.
2. `old_sidecar_refused` reddens the replay gates through Step 6 first: `prediction_generator.py` calls the same
   `nan_fill_problem` and raised `NNNormalisationError` (`data/s551a_new/ll6_r2/mutants/old_sidecar_refused/run.log`).
   `old_sidecar_as_written_refused` was added to isolate the bundle's "as written" load.
3. The `except Exception` guards on the replay gates catch only to turn a gate red with the exception's class and
   message. They can never make a gate green.
4. The control's "readable checkpoint" is a copy of the same bytes inside the copied folder, so its sidecar's
   `checkpoint_path` differs from the trained sidecar's. The gate checks that this is the only key that differs.
5. Nothing here measures hit rate. These are loader and replay gates.

## Stopped on

1. **Status of the refusal inside the attribution cycle (owner's call; no change made).** Through
   `run_attribution_cycle`, the B150 refusal is a `BundleError`, not a `CycleError`. The cycle therefore reports
   `status error`, exit 3 (the class for setup or publication failures), not `status refused`, exit 2 (an input that
   failed a check). The new LL8 gate asserts what is there now. Recommendation: leave it. Exit 3 still fails closed,
   with the cause in the message, and changing it would be a code change in a before-commit review class. The
   alternative is for the cycle to map `BundleError` from the load at `:499` to `CycleError`, so that a fill-on
   model moved and replayed "as written" reads as a refused input. That needs a code round and a Beta review.

## Files in this folder

`tests_only_s551a.diff`, `package_b150_with_s551a.diff`, `READY_s551a.md`, `REPROOF_LIST.md`, `logs/` (the runs
above), `SHA256SUMS` (does not list itself).
