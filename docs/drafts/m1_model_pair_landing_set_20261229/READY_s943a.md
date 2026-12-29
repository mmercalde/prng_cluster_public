# READY s943a: item 26 model pair, second and last fix round (Beta X-M1-MODEL-PAIR R1: Q2, Q3, Q4, Q5)

Base: 8313723eeef6b74f5da5f13322662d4a513a609b (first command `git rev-parse --short=7 HEAD` printed `8313723`).
Inputs: `~/s943a_inputs`, `sha256sum -c --quiet SHA256SUMS_lead` printed nothing, exit 0 (all files match).
The package as Beta read it, `package_item26_pair.diff`, sha256 `79c70a1d92c230146cf427acd7c61d1f049a96476c347abd2427010050e120a1`, applied cleanly on 8313723.
Proof and scratch folders: `/tmp/s943a_trees.969j`, **removed at the end of this job** (it held: archive trees `pkg` = package + new tests, `fix` = this package, `base` = 8313723 alone, `r1` = package alone, `plant` = planted-fault copy; private git index/object folders `git_*`; `gitenv.sh`, `plant.py`, the logs). Pytest's own temp folders are under `/tmp/pytest-of-michael/`. Nothing of mine is anywhere else.
Size: **net +11 program lines beyond the package** (comments and blank lines not counted, tests not counted): `agents/retrain_check.py` +14 −6, `agents/watcher_loop.py` +7 −4, `agents/watcher_dispatch.py` +1 −1. The limit was 40.

## Prior record

Searches run, in this worktree on 8313723:
- `grep -n "B235\|B241\|refit_on_all_draws\|model pair\|MODEL-PAIR" docs/TODO_CONSOLIDATED.md`: row B235 (what stays open after item 26) and the landing lines of item 26 and of the loop join (lines 5, 7, 15, 37). Nothing on the pair as landed: it is not landed.
- `ls docs/exchange/from_beta/ | grep -i pair`: nothing. Beta's R1 review is not in the repository yet; I read it from `~/s943a_inputs/in/X-M1-MODEL-PAIR_R1_BETA_REVIEW.md`.
- `grep -rl "judged_reference\|refit_on_all_draws" docs/`: nothing.
- `grep -ln "loop_trigger" docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md`: nothing.
- Read: Beta's review whole; the order `s924a_body.md`; `READY_s924a.md` (head); `READY_ADD_s924_final.md`; the package diff's program part. Code read: `agents/retrain_check.py` (`_finish`, `run`, `_names`, `_reference`, `_bundle`), `agents/watcher_dispatch.py:462-560`, `agents/watcher_loop.py` (`read_json`, `load_workspace`, `is_practice_workspace`, `load_checkpoint`, `checkpoint_from_step5`, `_retrain_request`, `_promotion_to_copy`, `_adopt_live_model`), `agents/watcher_trigger_approval.py:700-715, 840-870, 985-1010`, `prediction_generator.py:1573-1596, 2280-2295`.

Labels:
- Q5 (practice from what is known): **ALREADY RECORDED** as Beta R1 Q5 (NEW in Beta's review); the order of 2026-12-25 that practice keeps the judged model is in `s924a_body.md` point 9. Nothing here **CHANGES A RULING**.
- Q2 (the loop takes the judged model of a pair): **ALREADY RECORDED** as GAP 4 in `READY_ADD_s924_final.md` ("to be closed with the activation") and Beta R1 Q2. Closed now, as ordered.
- Q3 (a report of the first training survives the clean-up): **ALREADY RECORDED**, Beta R1 Q3.
- Q4 (an old model claimed at a first deployment): **ALREADY RECORDED**, Beta R1 Q4.
- The pre-existing `shutil.rmtree(reports, ignore_errors=True)` before the FIRST training (`agents/retrain_check.py`, the line after `reports = clone / "diagnostics_outputs"`, on 8313723 too) and the dispatch's own practice look (`agents/watcher_dispatch.py:502-505`): **NEW as limits** (below); not changed, by the order.

Not searched: the host, the ser8 archives, the private repository, project files outside the repository, `logs/e2e_session/` (git-ignored, in the main tree, which this job may not touch).

## What TFM can do with this that it cannot do now, and what turns it on

With the package of R1, a pair of models (the judged one in `judged_reference/`, the refit on all draws live) could already be made. What it could not do safely, and can now:
- **A practice run never makes a pair**, also when a read of the workspace marker fails during the retrain. Before: one EIO turned a practice request into two trainings and a pair.
- **The loop seals with exactly one model identity.** It takes the operational model of a pair and checks that the model's digest is the one its own record names before it writes its checkpoint. Before: with two winning families, the loop's checkpoint held the judged model under the refit's record.
- **The refit's Chapter 14 reports are the refit's**, also when a file of the first training cannot be removed. A first-training folder that cannot be set aside refuses the retrain; the old pair stays live.
- **The notices say no old model exists when none does** (first deployment).

What turns it on: unchanged. `"refit_on_all_draws": true` in `retrain_swap` of `watcher_policies.json` (shipped `false`), besides item 26's own switches. **Real-draw activation stays held by the owner.** In practice the setting does nothing (now known from the approved request, not from a second look).

## The four objections, one by one

### Q5: practice never makes a pair
- Change: `agents/retrain_check.py`, `run(..., practice=None)` and the line `refit = (limits.get("refit_on_all_draws") is True and practice is False and hook.request.get("provenance") == "accepted")`. `agents/watcher_dispatch.py:547` passes the dispatch's own determination (`practice = _is_practice_request(request)`, `:532`). The second look (`is_practice_workspace` in `retrain_check`) and its import are gone.
- Rule: a refit happens only for an **accepted** request (the approver's real-draw path) that the dispatch found **not** practice. `loop_trigger` (which the approver takes only in a practice workspace, `agents/watcher_trigger_approval.py:708-710`) never refits; an unknown provenance or no answer from the dispatch (`practice=None`) never refits.
- Tests: `tests/test_retrain_histories.py::test_refit_on_in_practice_is_as_today[dispatch says practice]` and `[loop_trigger, a later look fails]`; Beta's own way: `tests/test_practice_loop_item54.py::test_refit_setting_in_practice_with_a_marker_read_error` (four played draws, setting on, every marker read made for the practice look during the retrain raises EIO; R1's second look is faulted too when it exists). Red on the package (two trainings, pair), green now (one training, no `judged_reference/`).

### Q2: the loop never mixes the two models
- Change: `agents/watcher_loop.py`, `_adopt_live_model` only. It drops the `judged_reference/` entries of the promoted list; then, before writing the loop's copy of the record and before `checkpoint_from_step5`, it compares the record's `step5_identity.checkpoint_sha256` with the digest of the model entry it takes. A difference (or a record that names no digest) raises `ValueError("<model> is not the model that its record names")`; the loop's existing handler turns it into its stop with that reason (exit 2, `PROMOTED_MODEL_NOT_COPIED` path, the same as a failed copy).
- Tests: `tests/test_practice_loop_item54.py::test_loop_takes_the_operational_model_of_a_pair[same family]`, `[two families]` (the refit's Step 5 leaves `best_model.txt`, LightGBM, beside the judged CatBoost `.cbm`), `[a model entry that is not the record's]` (the list offers the old live `.cbm` as the model of a `.txt` record: the stop). The pair is made by hand in these tests (provenance set to `accepted`, `practice=False`), because practice no longer makes one. On the package: `two families` red (checkpoint digest = judged, record digest = refit; Beta's red), `a model entry…` red (no stop), `same family` green (as Beta found).
- Note: a record naming another model than its own file cannot reach the loop through a retrain: `swap.verify_bundle` refuses it first (`BUNDLE_INVALID: sidecar selected a different model`, seen in my first try of this case). The loop's check is the second guard.

### Q3: no report of the first training beside the refit
- Change: `agents/retrain_check.py`, in `run` before the second training: `shutil.rmtree(reports, ignore_errors=True)` is replaced by one rename of the first training's `diagnostics_outputs` to `.diagnostics_outputs.judged` inside the clone (an absent folder is none). If the rename fails: `CheckRefused("the first training's reports could not be set aside (<cause>); the live model stays")`; nothing live is touched, the old pair stays, the clone is removed as on every refusal. The first training's reports are already kept in `training-<id>` beside the journal before this point.
- Tests: `tests/test_retrain_histories.py::test_refit_live_reports_are_not_the_judged_trainings[None]`, `[one failed unlink]` (Beta's: one EIO on that file's `os.unlink` during a clean-up), `[setting aside fails]`. Package: `one failed unlink` red (the judged-only `xgboost_diagnostics.json` stood live), `setting aside fails` red. Now green.
- The other swallowed errors in the package's own lines: `_reference`'s `except (...): pass` returns "no valid pair, ask the live model itself", and `_live_seen` then refuses a live refit that has seen the held-back draws: it fails closed, left as is. `unlink(missing_ok=True)` on `MODEL_FILES` ignores only absence. No other.

### Q4: no old model where none is
- Change: `agents/retrain_check.py`, `_finish`. When going live fails and putting back fails, and there was no old operational record (`old[record] is None`), the words are "The promotion is unfinished and no operational model is available"; "The live model is the old one, whole, and Step 6 predicts with it" is said only when an old record was there and stands whole. A failure whose putting back worked says "no model goes live" on an empty start, "the live model stays" otherwise. `agents/watcher_trigger_approval.py:998-1003` forwards these words unchanged; no change there.
- Tests: `tests/test_retrain_histories.py::test_refit_first_deployment_that_fails_claims_no_old_model[fails]` (Beta's case: empty start, the rename of `pair.json` fails and the rollback unlink of the judged checkpoint fails) and `[works]`. Package: both red (Beta's exact words, and "the live model stays"). Now green.

## Planted faults (two per objection, each alone on a copy of this package; `plant.py`, logs `plant_*.log`)
| Fault | Caught by |
|---|---|
| P5a: provenance not asked | `test_refit_on_in_practice_is_as_today[loop_trigger, a later look fails]`; `test_refit_setting_in_practice_with_a_marker_read_error` |
| P5b: dispatch's practice answer not asked | `test_refit_on_in_practice_is_as_today[dispatch says practice]` |
| P2a: judged entries not dropped | `test_loop_takes_the_operational_model_of_a_pair[same family]` and `[two families]` (the digest check stops both) |
| P2b: digest check removed | `test_loop_takes_the_operational_model_of_a_pair[a model entry that is not the record's]` |
| P3a: `rmtree(..., ignore_errors=True)` back | `test_refit_live_reports_are_not_the_judged_trainings[one failed unlink]` |
| P3b: separation failure swallowed | `test_refit_live_reports_are_not_the_judged_trainings[setting aside fails]` |
| P4a: no first-deployment branch | `test_refit_first_deployment_that_fails_claims_no_old_model[fails]` |
| P4b: "the live model stays" always | `test_refit_first_deployment_that_fails_claims_no_old_model[works]` |

All eight caught (nine runs, every one with its failing case named in its log).

## New stops and refusals, and who meets them
- `CheckRefused: the first training's reports could not be set aside (...)` : WATCHER's approver with the setting on, real draws only (held); the owner sees it as `RETRAIN_REFUSED` with the cause.
- Loop stop `... is not the model that its record names` : the practice/real loop when it takes over a model that went live; it reaches the owner through the loop's stop (exit 2) and is repeated by the same command after repair, as the existing copy failure is. Unreachable through today's retrain paths (see Q2 note); it is a guard.
- A request whose provenance is not `accepted`, or for which the dispatch gave no practice answer, makes no refit (one training, as with the setting off).

## Limits, plainly
- **The dispatch's own practice look can still fail to "not practice"** (`agents/watcher_dispatch.py:502-505`, `is_practice_workspace` returns `False` on a read error). Since practice requests from the loop are `loop_trigger`, that never makes a pair any more. It could only matter for an `accepted` request in a practice workspace (a person's approval in practice) whose dispatch look also fails at that moment. Not changed: it also chooses Step 5's `training_curves` (B128 c), which is outside this round.
- **The pre-existing clean-up before the FIRST training** (`shutil.rmtree(reports, ignore_errors=True)` in `run`, on 8313723 too) is the same shape as Q3, with the setting off: a report from the live folder's clone that cannot be removed could reach Chapter 14 after a one-training retrain. Not changed: "what a retrain does with the setting off" is not to be changed in this round. The owner decides whether it goes on a list.
- The loop now requires every adopted record to name its model's digest (`step5_identity.checkpoint_sha256`). Real Step 5 writes it (hash policy B5) and every stand-in in the run suites does; a record without it now stops the loop's take-over instead of being taken.
- Turning the setting off behind a pair is still no clean way back (READY_ADD, unchanged). A retrain still costs two trainings with the setting on.
- Nothing here measures hit rate. No real training, no real Step 6, no card.

## Suites run (fixed tree, one file at a time, `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES= PYTHONPATH=.:tests`, torch venv first on PATH)
Grep before each run for absolute paths into `/home/michael/distributed_prng_analysis` and for real dataset, pointer, ledger and seal paths: the only absolute-path hits are two comments in `test_watcher_loop_lane_a.py` (lines 1578, 1793, names of attack files, never opened). Every other hit (`daily3.json` in a made-up manifest, `configs/real_stream.json` under the test's own workspace or archive tree, seal ledgers of the made-up streams) stays inside the temporary trees or pytest's temp folders. All files ran.

| File | Form | Result | Peak memory | Log |
|---|---|---|---|---|
| `test_retrain_histories` | pytest, whole | 292 passed | 0.59 GB | `fix_test_retrain_histories.log` |
| `test_retrain_swap` | pytest, whole | 68 passed, 1 failed: `test_step6_loads_cpu_fixture[None]` ("Found no NVIDIA driver"); the same text on the base tree without the package (only a temp file digest differs) | 0.53 GB | `fix_test_retrain_swap.log`, `base_step6_cpu.log` |
| `test_practice_loop_item54` | pytest, 4 parts (22+21+20+15) | 78 passed | 0.59 GB | `fix_practice_0[0-3].log` |
| `test_watcher_trigger_approval` | pytest | 248 passed | 0.08 GB | `fix_test_watcher_trigger_approval.log` |
| `test_watcher_loop_lane_a` | script | 40 passed, 0 failed | 0.56 GB | `fix_test_watcher_loop_lane_a.log` |
| `test_loop_real_mode` | pytest | 83 passed | 0.51 GB | `fix_test_loop_real_mode.log` |
| `test_loop_real_cycle` | pytest, 4 parts (47+41+44+36) | 168 passed | 0.56 GB | `fix_cycle_0[0-3].log` |
| `test_watcher_safety_repairs` | script | 21/21 PASS | 0.09 GB | `fix_test_watcher_safety_repairs.log` |
| `test_b140_loop_staged_name` | pytest | 38 passed, 151 subtests | 0.10 GB | `fix_test_b140_loop_staged_name.log` |

`test_b140_loop_staged_name::TestEverySite::test_7_every_site_is_listed` was red at first: it lists every `raise` in `watcher_loop.py`, and the new `ValueError` in `_adopt_live_model` is one more. Its list now names it (`tests/test_b140_loop_staged_name.py:974-975`); then 38 of 38 passed.

How it ran, plainly:
- One test process at a time throughout. No process was killed for memory; the highest peak was 0.59 GB.
- The tool moved practice part 03 to the background after its 10-minute foreground limit, because parts 02 and 03 ran in one command. It was still the only test process, I started nothing until it ended, and it finished: 15 passed.
- A first try of `test_loop_real_cycle` in two halves hit my own 280 s `timeout` (rc 124) and is not counted. The four parts above replace it.
- Practice parts 02/03 failed to start once (rc 4) because test ids with spaces were split by the shell. They were rerun with one id per argument.
- The git checkout that the practice loop needs was made as `gitenv15.sh` shows, with my own folders: `/tmp/s943a_trees.969j/gitenv.sh`, a private index and object folder per tree, and the main objects as alternates (read only).
- Red/green: `red_*.log`, `pkg_new_histories.log` (the package with the new tests: every new case red except the controls `[None]` and `[same family]`) and `green_*.log`, `fix_new_histories.log` (all green).

## Not run
- Real training, real Steps 3/5/6, GPU votes, real-draw activation, Gemini, Beta.
- The forbidden list of the order.
- No full proof.

## Files
- `package_s943a.diff`: the whole package on 8313723 (R1 package + this round).
- `delta_since_r1.diff`: this round alone, against the R1 package.
- No new test files: the new cases are in `tests/test_retrain_histories.py` and `tests/test_practice_loop_item54.py`, and one list entry is in `tests/test_b140_loop_staged_name.py`. Gate 22 is not affected.
- `package_s943a.diff` sha256 `b065fbda7a22f65b969a562c20384f4062faf6b32f4de2b9fce483d5fed41e8d`.
- `logs/`: red, green, planted-fault and suite logs.

## Each point
1. Q5, practice never makes a pair: **done** (`agents/retrain_check.py` `run`, `agents/watcher_dispatch.py:547`; three tests red before, green after; P5a and P5b caught).
2. Q2, the loop never mixes the two models: **done** (`agents/watcher_loop.py` `_adopt_live_model`; tests with the same family and with two families, plus the stop; red before, green after; P2a and P2b caught). Changed inside `_adopt_live_model` only, so it can be laid beside the regime rerun package.
3. Q3, no report of the first training beside the refit: **done** (`agents/retrain_check.py` `run`, before the second training; the existing test is extended by Beta's one failed unlink and by a failed separation; P3a and P3b caught). The other swallowed errors in the package's lines were checked (above).
4. Q4, no old model where none is: **done** (`agents/retrain_check.py` `_finish`; both cases red before, green after; P4a and P4b caught).
5. Limit of 40 program lines: **kept**, net +11.
6. Not changed, as ordered: the check itself, the setting-off path, Steps 1 to 6, the approver's rules, `docs/` (only this draft folder is new).
7. Suites listed by the order: **all run**, one file at a time; the only red is the known card case, with the same text on the base tree.
8. `package_s943a.diff` passes `git apply --check` on a fresh `git archive` of 8313723; `delta_since_r1.diff` passes it on the R1 package.
9. Temporary trees: **removed** at the end (`/tmp/s943a_trees.969j`, by its full name). Pytest's own folders under `/tmp/pytest-of-michael/` are left; that folder is shared and pytest keeps only its last three runs.
10. No commit, push, branch or stash. No network, no ssh, no real file, no GPU job.
