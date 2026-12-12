# s180a: attack on the B94 build (s166b on s161b), 2026-12-10

Worktree `/home/michael/.local/state/api-agents/worktrees/20261210-071850-s180a`, main `dcbd478` + the s166b diff.
The attacker did not write the build and did not change it. Nothing was committed, pushed, launched or trained; no GPU.
Every child and worker is a stub, so no real Step 5 fit was exercised.

## Prior record

**Searches run**
- `grep -n '^| B94 ' docs/TODO_CONSOLIDATED.md` (:288); the same for B109 (:303); row 4c follow-up (:98).
- `grep -n -i 'b94\|step 5\|sidecar'` on `OWNER_RULING_lead_recommends_20261207.txt` and `OWNER_RULING_open_questions_20261209.txt` (main checkout, `logs/e2e_session/`); `grep B94 docs/drafts/todo_recount_20261207/LEAD_RECOMMENDS_LIST.md` (:29).
- `/bin/grep -HncE "B94|failure_cause|neural_net_trial-1|compare_models_summary_latest"` over `docs/PROJECT_FILE_CATALOG.md`, `BACKLOG.md`, `LEADS.md`, `TODO_CONSOLIDATED.md`, `TB_RULING*` (includes the requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`: hits only in the to-do list. One chapter file with a space in its name was not searched.
- `/bin/grep -rlE "B94|failure_cause" docs/exchange`: one file, `to_beta/X-R22-FINALFIT_R3_ALPHA_REPLY.md` (not opened).
- Read: `s161b_REPORT.md` (whole), `~/tfm_inbox/s160b_ATTACK.md` (headings and two sections), `~/tfm_inbox/s166b_REPORT.md` (first 60 lines).

**Documents that decide the subject**
- `OWNER_RULING_lead_recommends_20261207.txt:4` with `LEAD_RECOMMENDS_LIST.md:29`: Q2, Q3, Q5.
- `OWNER_RULING_open_questions_20261209.txt:13-15`: "clear" as s161b built it; U1 sha256; the refusal path restores the baseline sidecar.
- `docs/TODO_CONSOLIDATED.md:98`: under `--step2-apply on` any failed child fails Step 5; `:303`: the non-zero exit when every family fails belongs to B109.

**Labels**

| Item | Label |
|---|---|
| A1 refusal path: baseline sidecar beside another model | NEW. Restoring the sidecar is ruled; the model-file half is not recorded |
| A2 Q3 refusal deletes the previous checkpoint | NEW (side effect of the s160b F6 fix) |
| A3 NaN "cannot win" family wins | ALREADY RECORDED as a note (`s161b_REPORT.md`, "Left unclear" 4); the false record text is NEW |
| A4 rc-0 winner with no sidecar | NEW; the fallback code is main's |
| A5 `neural_net_trial-1.pth` left | NEW |
| A6 `failure_cause` adds nothing to `returncode` | ALREADY RECORDED (`s161b_REPORT.md`, "Minors"); the owner has not been asked |
| A7 latest pointer stale on refusal | ALREADY RECORDED (`s161b_REPORT.md`, F3 "unchanged") |
| A8 unparseable line leaves the checkpoint; A9 two reads; A10 directory | NEW |
| R1-9 suite needs the new field | ALREADY RECORDED (row B94); now confirmed by run |

Nothing here CHANGES A RULING.

**Not searched:** the hosts, ser8 archives, the private repository, project files outside the repository other than those named above.

## 1. Apply

`git diff` of the target (175 lines) then `git apply --3way`: "Applied patch to 'meta_prediction_optimizer_anti_overfit.py' cleanly", rc 0, **no conflict**. The untracked test file was copied. Both sha256 values equal those in the s166b report: `939e0891…d31e3` (code) and `eb279bee…35b7f6` (tests).

## 2. Suites

| Suite | Result | Log (`logs/`) |
|---|---|---|
| `tests/test_b94_compare_failure_paths.py` | 26 passed | `b94.log` |
| `tests/test_r19_score_carryover.py` as on main | **6 failed, 11 passed** | `r19.log` |
| the same with the change below (temporary copy, deleted) | 17 passed | `r19_with_proposed_change.log` |

The 6 failures are all the parametrisations of `test_compare_unchanged_when_each_child_writes_its_own`, at the summary comparison (`assert ba == bb`). With the new field checked and removed all 17 pass, so `sidecar_sha256` is the only summary difference on those rc-0 plans, and the files under `models/` are byte-identical.

**Exact change needed** (`r19_proposed_change.diff`; not applied to the tracked test): add `import hashlib`, and before `(ba, _), (bb, _) = _strip(sa), _strip(sb)`:

```python
    for m, rec in sb["models"].items():   # [B94 U1] the one field added since BASE_REV: checked, then removed
        arch = Path("models/reinforcement/compare_models", sb["run_id"], m, "best_model.meta.json")
        assert rec.pop("sidecar_sha256") == hashlib.sha256(arch.read_bytes()).hexdigest()
```

This verifies the hash against the archived file, where a plain strip would hide a wrong value.

## 3. Attack results

Reproducers: `test_s180a_attack.py`. Each asserts the wanted behaviour, so FAILED = break reproduced. On the build: 11 failed, 17 passed (`logs/attack.log`). On unmodified main: 21 failed, 7 passed (`logs/attack_on_main.log`). All 11 reproducers also fail on main, some only because main lacks the new fields, so "fails on main" does not by itself mean the same defect was there; A1 and A2 say what changed. Line numbers are in the patched file.

### Breaks

**A1 (major, Q2 / refusal path): the baseline sidecar is put back beside a model file that is not the baseline's.**
`:461` restores the sidecar only; the clearing at `:409-417` undoes only *failed* children. With `--step2-apply on`, a neural_net baseline, neural_net rc 0 and catboost rc 1: the sidecar is the baseline's, but `best_model.pth` is `new:neural_net`, not `baseline-nn`.
- On main this path left the last child's sidecar, so the pairing "baseline sidecar + another fit's weights" is new with the build. The s161b report covers only the failed child's files here.
- Effect on Step 6, by reading (not run): if the sidecar records `step5_identity.checkpoint_sha256`, Step 6 refuses by name (`prediction_generator.py:600-605`). If it does not, the comparison is skipped and the mismatched pair is not detected there.
- The baseline bytes survive in `compare_models/<run>/baseline_backup/`. A rerun would take the mixed pair as its own baseline.
- Reach: `--step2-apply on` only; the manifest default is null (`agent_manifests/reinforcement.json:199`).
- Test: `test_refusal_canonical_sidecar_and_model_agree`.

**A2 (major outside compare mode, Q3): a refused fit destroys the previous `best_model.pth`.**
`:3216` removes the previous checkpoint before the metrics line is read; the refusal at `:3269-3270` then removes the new one. The old sidecar is left naming a file that no longer exists.
- The code comment at `:3266` says "refused as a failed fit, as the rc != 0 case above", but an rc 1 worker leaves the previous file intact (control test passes).
- In compare mode the parent puts the file back, so this bites direct `--model-type neural_net` runs. There is no backup in that mode.
- On main the previous file was also replaced, but by a usable checkpoint with r2 read as 0.0.
- Test: `test_q3_refusal_keeps_previous_checkpoint`.

**A3 (minor, F5): a family recorded as "not scored, cannot win" is the winner.**
When the only rc-0 family has a NaN score, the fallback (`:479-490`) picks it. The summary then has `score_excluded: "… cannot win"` and `winner_best_effort.model_type` naming the same family, and its files become canonical. Test: `test_f5_nan_only_rc0_family_cannot_win`.

**A4 (minor, U1 / R1-9): an rc-0 winner without a sidecar leaves a failed family's sidecar canonical.**
xgboost rc 0 with no sidecar, the rest rc 1: the second fallback (`:486`) names xgboost winner with `sidecar_sha256: null`, while the canonical sidecar is catboost's, a failed child. The U1 record is correct, but canonical disagrees with it. The fallback is main's code. I found no real path to an rc-0 child without a sidecar: a missing checkpoint writes a degenerate sidecar instead (`:3620-3623`). Test: `test_u1_winner_fallback_rc0_no_sidecar`.

**A5 (minor, Q2): a failed NN child's worker checkpoint is not cleared or listed.**
`_b94_model_files` (`:266`) has no `neural_net_trial-1.pth`, the name the worker saves to before the parent's rename (`:3211`). A child that dies between the two leaves it in `models/reinforcement/`. The next NN worker normally overwrites it. Test: `test_q2_failed_nn_worker_checkpoint_left`.

**A6 (owner question, Q5): `failure_cause` carries no cause.**
It is `rc N, no output captured`, so it restates `returncode`. Two children failing for different reasons with rc 1 get identical text. The field exists as ruled; whether this content is what the owner meant is open. Test: `test_q5_two_causes_same_rc_are_told_apart`.

**A7 (minor, Q5): at diagnostics level full, the refusal path leaves the previous pass's `compare_models_summary_latest.json`.**
The refusal returns at `:467`, before the pointer write at `:516`. The per-run summary is written correctly. Test: `test_q5_full_pointer_updated_on_refusal`.

**A8 (minor, Q3 / F6): a line that does not parse is refused but leaves its checkpoint.**
`"r2": nan` (not valid JSON) and a 5,000-digit integer both raise inside `json.loads`, are swallowed (`:3265`), and are refused by the older "missing Category B keys" check. The fit is refused, so Q3 holds, but `best_model.pth` stays. Test: `test_f6_unparseable_line_leaves_no_checkpoint` (2 cases).

**A9 (minor, contrived, U1): score and hash come from two reads of the archived sidecar.**
`:423` reads it for the score; `:430` reads it again for the hash. If the archive is rewritten in between, the hash is not that of the scored bytes. That needs an outside writer in this run's own directory. Test: `test_u1_archive_changed_between_score_and_hash`.

**A10 (note, contrived, Q2): a directory at a model path stops the compare.**
`os.remove` (`:416`) raises IsADirectoryError and no summary is written. No family is known to do this. Test: `test_q2_failed_child_leaves_directory`.

### Holds

| Attack | Evidence (passing test) |
|---|---|
| Q2: partial model file, then rc -9 | baseline bytes back, nothing archived (`test_q2_partial_file_then_fail`) |
| Q2: failed child deleted a model file | put back (`test_q2_failed_child_deleted_file`) |
| Q2: two families write the same path | a failed xgboost overwrote neural_net's `.pth`; the winner's bytes are restored (`test_q2_two_families_same_path`) |
| All families fail, with a baseline | sidecar and model both baseline's, no extra `best_model.*`, each family has cause and hash (`test_all_fail`). The compare still returns 0: B109, not this build |
| Q3: r2 is a list, dict, false, `"nan"`, bare `nan`, duplicate key ending in null, `R2`, 5,000 digits | all 8 refused (`test_q3_refused`) |
| U1: stale sidecar from a previous pass | cleared before each child; hash is null, not the stale file's (`test_u1_stale_sidecar_not_hashed`) |
| U1: canonical sidecar changed after the archive copy | hash = archived = scored = restored bytes (`test_u1_sidecar_changed_after_archive`) |
| U1: sidecar missing, or a dangling symlink | null with a reason (build tests; `test_u1_dangling_symlink_reason`) |
| U1: all families write identical sidecars | same hash for each, correct (`test_u1_identical_sidecars`) |

**Q3 scope note.** The ruling names the 0.0 default, which was the final-fit parser only. The Optuna-trial parsers default a missing r2 to -999.0 (`:2508`, `:2520`, `:2544`) and are unchanged. Not attacked.

## 4. Mutation check of the build's tests

`mutate_s180a.py`, 24 mutants, each reverting one fix (`logs/mutants.log`): **19 killed, 5 survived**. Every fix as a whole (Q2, Q3, Q5, F5, U1) has at least one mutant that goes red when reverted.

| Survivor | Meaning |
|---|---|
| Q3g: remove a checkpoint this call did not write | the `_b94_renamed` guard is untested |
| U1c: hash the canonical sidecar instead of the archive | untested; `test_u1_sidecar_changed_after_archive` kills it (run) |
| U1e: ignore `produced_ok` | untested; my tests do not kill it either |
| U1f: OSError branch | untested (s166b marked it UNVERIFIED) |
| U1g: dangling-symlink branch | untested; `test_u1_dangling_symlink_reason` kills it (run) |

## 5. For the lead

1. **Fix before Beta (recommended):** A1 (on refusal, put the baseline model files back with the sidecar, and remove any that had no baseline) and A2 (read the metrics line before replacing the previous checkpoint, or put it back on refusal).
2. **Land with the build:** the R1-9 test change in section 2, or that suite is red on main.
3. **Cheap in the same round:** A3, A5, A7, A8, and the two reproducers that kill U1c and U1g.
4. **Owner question (A6):** is `rc N, no output captured` enough for "record each family's failure cause", or should the parent keep the tail of the child's stderr?

**Not run:** `tests/test_item4c_history_binding.py` and `tests/test_ch14_diag_land_defaults.py`. The s161b report names both as covering this path, and neither it nor s166b ran them. They launch real fits, outside this brief.
