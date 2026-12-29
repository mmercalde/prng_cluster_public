**BREAK 0 · GAP 0 · NIT 1. The package can go on.** (s994a, base c11b2ac, 2026-12-29)

## Prior record

Searches run (worktree at c11b2ac, package laid on):
- `grep -rln -- "driver_error" | "__suppress_context__" | "StopIteration: 8" | "X-M1-STEP1-ROWS"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.
- Hits read: `docs/exchange/from_beta/X-M1-STEP1-ROWS_R4_BETA_REVIEW.md` (finding 2, Q2, the correction under check; the input copy in `~/s994a_inputs/in/` was read, lines 40-70); `docs/exchange/DEFERRED.md:90,92` (R3 Q3 and R4 Q1, both on the unused n_parallel > 1 route, deferred); `docs/exchange/to_beta/X-M1-STEP1-ROWS_R4_ALPHA_REVIEW_REQUEST_...` (names `driver_error`; not read further).
- `grep -rn driver_error --include=*.py .` for the callers.

Items: the delta line and its test: ALREADY RECORDED (Beta R4 Q2, the owner's 11:46 AM order). R4 Q1: ALREADY RECORDED (DEFERRED.md:92), not built, not checked. The one NIT below: NEW. Observation O1 below: outside the delta; on the route of DEFERRED.md:90,92; not judged.

Not searched: the host beyond this worktree, ser8 archives, the private repository, project files outside the repository, `logs/`.

Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s994a_inputs`: exit 0, no output (all match). `git rev-parse --short=7 HEAD` = `c11b2ac`.
Package `package_step1_rows.diff` laid with `git apply` on the worktree and on a `git archive HEAD` tree `/tmp/s994a_tree` (removed at the end). It contains the delta line (package line 1406).

## Q1. Is the line exactly Beta's smallest correction? Yes (reading).
`utils/step1_sampler.py:278`: `root = e.__cause__ or (None if e.__suppress_context__ else e.__context__) or e`;
line 279 `root = getattr(root, "orig", None) or root` unchanged. Explicit cause first; implicit context only when
`__suppress_context__` is false; otherwise the caught exception; driver extraction kept. Same as R4 review line 62.
Truthiness: `x or y` on exceptions is safe (BaseException defines no `__bool__`/`__len__`).

## Q2. Before / after table (run: `table.py`, `ctx.py` here; optuna 4.4.0, SQLAlchemy 2.0.43, Python 3.10.12, temp folder under /tmp)

| Exception | Before (R4 line) | Now |
|---|---|---|
| neither cause nor context | ValueError: plain | ValueError: plain |
| explicit cause (OSError) | OSError: [Errno 5] EIO | OSError: [Errno 5] EIO |
| implicit context, not suppressed | OSError: [Errno 5] EIO | OSError: [Errno 5] EIO |
| `raise KeyError from None` over StopIteration | StopIteration: | KeyError: 'k' |
| `orig` on the caught exception | OperationalError: database is locked | same |
| cause carrying `orig` | OperationalError: database is locked | same |
| cause that itself suppressed its context | ValueError: inner (the cause) | same |
| explicit cause with suppress flag set | FileNotFoundError: [Errno 2] x | same |
| Optuna, `distribution_json='{}'` | KeyError: 'type' | KeyError: 'type' |
| Optuna, `distribution_json='{"name":'` (truncated) | **StopIteration: 8** | **JSONDecodeError: Expecting value: line 1 column 9 (char 8)** |
| Optuna, `distribution_json=''` (empty) | **StopIteration: 0** | **JSONDecodeError: Expecting value: line 1 column 1 (char 0)** |
| Optuna, no study of that name (KeyError) | KeyError: 'Record does not exist.' | same |
| Optuna, database held by `BEGIN EXCLUSIVE` | OperationalError: database is locked | same |

What the real exceptions carry (`ctx.py`): truncated JSON: JSONDecodeError, cause None, context StopIteration, suppressed True. Locked: StorageInternalError, cause = context = sqlite OperationalError, suppressed True (explicit cause wins, as before). `{}`, no study, listdir: no cause, no context. So the only real change is the one Beta asked for.

## Q3. Both call sites (reading, plus the run above)
- `window_optimizer_bayesian.py:2269-2272` `_unread(...)` (serial): used at 2283 (listdir OSError), 2299 (stat OSError), 2417 (KeyError after load), 2420 (any other load error). OSErrors and Optuna KeyErrors carry no chain: unchanged. Locked: explicit cause: unchanged. Damaged row: now the decoder's own error in place of the internal StopIteration. No refusal says less or something untrue against R4.
- `window_optimizer_integration_final.py:3834-3837` (n_parallel, listdir OSError): no chain: unchanged.
- Also through `utils/step1_sampler.py:308` (`read_study_identity`, used by `default_resume_pick` on the n_parallel route): locked store reason unchanged (`OperationalError: database is locked`).
- I searched the installed Optuna (`storages`, `study`, `distributions.py`, `trial`) and SQLAlchemy (`engine`, `pool`, `dialects/sqlite`) for `from None`: only `optuna/trial/_trial.py:488,494` (suggest-time TypeErrors, not on the load path). No library on these reads hides a better error behind `from None`, so the new branch cannot make a refusal less informative there.
- The text also reaches `record_uncredited` (`window_optimizer_integration_final.py:4541-4542`, as Beta noted) via the refusal's own message; it is now the true error.

## Q4. Does the new case fail on the old line; does the locked check hold? Yes, both (run).
- Package as is, `tests/test_s956a_session_refusal_order.py` whole: **19 passed, 1 skipped** (44 s, peak RSS 219 MB). The skip is the test's own (`named` + folder fault).
- Old line put back (`e.__cause__ or e.__context__ or e`): `test_a_damaged_trial_row_is_not_no_study[{"name":]` **FAILED**; `{}` case and both locked cases pass.
- Planted fault 1, `orig` extraction removed: both `test_a_study_that_cannot_be_read_is_never_replaced[locked store-*]` **FAILED**. The locked-read check holds.
- Planted fault 2, context never used (`(None if ... else e.__context__)` → `None`): **all 4 selected pass**. See NIT 1.
- The file was restored (`cmp` equal) after each plant.

## Q5. Does the delta touch a line `tests/test_discovery_boundary.py` registers? No (reading).
It scans `STEP1_FILES` (`window_optimizer.py`, `window_optimizer_bayesian.py`, `window_optimizer_integration_final.py`, line 146) and names `utils/discovery_boundary.py`; `step1_sampler` appears only as a keyword at line 774. The delta touches `utils/step1_sampler.py:278` and `tests/test_s956a_session_refusal_order.py` only. Not run (forbidden here).

## Findings

**NIT 1. `utils/step1_sampler.py:278`: the branch "implicit context, not suppressed" has no test that pins it.** Inputs: an exception raised inside an `except` without `from` (context kept). What happens: correct today (table row 3), but planted fault 2 (always drop the context) passes the whole selected set. Shown by run. No real road found that depends on it (all real errors above have either an explicit cause, a suppressed context, or no chain), so it does not hold the package. Smallest correction, if the lead wants it: one assert of `driver_error` on a `try: raise OSError(...) except OSError: raise RuntimeError()` in the same test file. No diff written: no correction to the program is needed, so no `proposed_s994a.diff`.

**Observation O1 (outside the delta, not a finding of this check).** `read_study_identity` (`utils/step1_sampler.py:283-310`) returns `('read', None, '')` for a study whose `distribution_json` is truncated, because it loads only the study and its attributes, not the trials (`state.py`, run). On the serial route the damaged row is caught later at the load (that is what the test checks). On the n_parallel route the pick would pass such a study to the workers. That route is the unused configuration of DEFERRED.md:90,92; I did not trace it further, per the brief.

## Tried and found right
Q1-Q5 above. Line-for-line match with Beta's correction; the two real damaged-row values now name the JSON error; locked, KeyError, `{}` and OSError texts unchanged.

## Not tried
- `test_hash_fields_b7_b9_b10_b11`: not run here (killed a job on 12-28); **left to the lead**.
- The whole proof list (the lead runs it); `tests/test_discovery_boundary.py` (forbidden; read only).
- The n_parallel route end to end; R4 Q1 (backlog by the owner's word).
- Python versions other than 3.10.12; Optuna other than 4.4.0.

## Run notes
- Grep of `tests/test_s956a_session_refusal_order.py` for absolute paths into the real tree and for real dataset, pointer, ledger, seal or draw paths: no hit; every store is under pytest's `tmp_path` (set with `--basetemp=/tmp/s994a_pt*`). It ran.
- `gitenv16.sh` was not needed: the test file runs no git.
- Every test command started with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`, foreground, one at a time, `-p no:cacheprovider`. No memory kill.
- One expected warning printed by the stand-in run: `Schema file not found: /tmp/s994a_tree/schemas/field_mappings.json` (the archive tree is the temp tree; not from the delta).
- Removed at the end: `/tmp/s994a_tree`, `/tmp/s994a_pt1`, `/tmp/s994a_pt_old`, `/tmp/s994a_pt_noorig`, `/tmp/s994a_pt_noctx`, `/tmp/s994a_scripts`.

## Files here
`ATTACK_s994a.md`, `logs_s994a.txt` (summary lines of the four runs), `table.py`, `ctx.py`, `state.py` (the probes), `SHA256SUMS`.
