# X-B94-COMPARE R1 - Alpha review request: CODE review before commit (Step 5 compare mode, failed-family package, row B94)

## Prior record

**Thread check.** No existing thread on this subject: `ls docs/exchange/to_beta docs/exchange/from_beta | grep -i -E 'B94|COMPARE|FAMILY'` gives nothing (main tree at `1d6e2f1`, 2026-12-10). `X-R22-FINALFIT_R3_ALPHA_REPLY.md:7` names B94 only in its own list of searches. This thread is new; this is Round 1.

**Searches run** (clone of main at `1d6e2f1`, 2026-12-10, `/bin/grep -rlE`, hits read):
- `B94|default_vs_base|absent_step5|sidecar_sha256|compare_failure|failed family|every family fails` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*.md` (covers the requests), `docs/PROPOSAL_*.md`, `docs/CHAPTER_*.md`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`. Hits outside the to-do list: the catalog (`:375`, the finalizer's own `sidecar_sha256`, another subject); `CHAPTER_1_AUDIT_v1.md` and `CHAPTER_1_WINDOW_OPTIMIZER.md` (Step 1, another subject); `from_beta/X-ITEM4C_R1_BETA_REVIEW.md:37` (the step2_apply rule that a refused child fails the compare; this package keeps it and adds to that path, see Q4); `X-ITEM6-PLAN` and `X-W3-BINDING` files (keyword only, not this subject).
- `grep -n` for the row starts `| B94 `, `| B80 `, `| B109 ` in `docs/TODO_CONSOLIDATED.md`: rows B94 `:292`, B80 `:278`, B109 `:307`.
- Owner rulings read in `logs/e2e_session/` (git-ignored, main tree): `OWNER_RULING_lead_recommends_20261207.txt:4`, `OWNER_RULING_open_questions_20261209.txt:13-15`, `OWNER_RULING_gemini_coder_20261207.txt`, `OWNER_RULING_owner_questions_batch2_20261207.txt:10`.
- Agent records read: `PACKAGE_s187a.md`, `READY_s181a.md` (both in `docs/drafts/step5_b94_20261210/` of the staging folder); the attack reports `ATTACK_s180a.md` and `ATTACK2_s183a.md` there were read through those two, not in full.

**Documents that decide or record the subject**

| Document | What it settles |
|---|---|
| `docs/TODO_CONSOLIDATED.md:292` (row B94) | The four owner questions and their answers; status notes to 2026-12-10 |
| `OWNER_RULING_lead_recommends_20261207.txt:4` (20:34) | Q2 the parent clears a failed family's model files too; Q3 a NN worker line without `r2` is refused; Q5 record each family's failure cause |
| `OWNER_RULING_open_questions_20261209.txt:13-15` | "clear" as built by s161b (a failed child's files removed from `models/reinforcement/` or the pre-child bytes restored); also record each family's sidecar sha256 (rule 9); the refusal path restores the run's baseline sidecar |
| `OWNER_RULING_owner_questions_batch2_20261207.txt:10` (19:44) | Q4: Step 5 exits non-zero when every family fails, built with B109. **Not in this package** |
| `OWNER_RULING_gemini_coder_20261207.txt` (14:14) | Gemini may build; its code lands only after an attack, Beta and the owner's land. Two of the four code contributions here are Gemini's (s155g, s166b) |
| `CLAUDE.md` section 1 rule 9 | Every step records the sha256 of each file it reads and writes |
| `docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md:37` | With `--step2-apply` on, a refused or failed child fails the compare |

**Labels**

| Item | Label |
|---|---|
| A failed family's archive holds no model file; its files are cleared from `models/reinforcement/` | ALREADY RECORDED (owner 2026-12-07 Q2, 2026-12-09 item 12). Built here |
| A NN worker metrics line without a finite numeric `r2` is refused | ALREADY RECORDED (owner Q3). Built here |
| Each family's failure cause and sidecar sha256 in the summary | ALREADY RECORDED (owner Q5, 2026-12-09 item 13). Built here |
| The refusal path restores the baseline sidecar | ALREADY RECORDED (2026-12-09 item 14) |
| The refusal path restores the baseline model files with it (A1); a refused NN fit no longer removes the previous `best_model.pth` (A2) | NEW in this package (found by attack s180a, fixed by s181a) |
| A non-finite score is not scored and cannot win (F5) | NEW in this package (fix round s161b) |
| Test changes: `sidecar_sha256` checked then set aside in three byte-compare gates; the land-defaults expectation for a failed family | NEW |
| Step 5 exits non-zero when every family fails (Q4) | ALREADY RECORDED, not built here |

No CHANGES A RULING item. **Not searched:** the host beyond the files named, ser8 archives, the private repository's other branches, the rigs, project files outside the repository, other agents' worktrees.

## Request

- **Review class:** BEFORE COMMIT. Step 5 training code that WATCHER launches; part of it was written by Gemini (owner ruling 2026-12-07 14:14).
- **Base commit:** `1d6e2f1`, the commit the staging folder was cloned from. Main has since moved by documents-only commits (`9d17f3a` and any master-list landing after it); they change `docs/TODO_CONSOLIDATED.md` only, so the row line numbers in the Prior record may be off by a few lines (find the rows with grep for their ids). No file under review differs between `1d6e2f1` and main.
- **Where the work is:** `/home/michael/tfm_worktrees/b94-20261210`, a clone of `1d6e2f1` with the package applied and uncommitted. Read it there (`git -C /home/michael/tfm_worktrees/b94-20261210 diff` is the whole change to tracked files). The main tree does not hold it.
- **Files under review (sha256 in the staging folder):**
  - `meta_prediction_optimizer_anti_overfit.py` `1bd400ce0f04e4488c5c3d4eadca0d438b7341cf5c368c4014e769c6e644e7b7` (+110 lines against main; every added line is tagged `[B94 ...]`)
  - `tests/test_b94_compare_failure_paths.py` (new) `eb279bee4988fae450c71cf40bf9392f9e32a530a412516b0042b8dde035b7f6`
  - `tests/test_b94_pair_restore.py` (new) `051d9b4e28b1c18d582a5ee1c5a9a51f37afe72e4b2d3566070244c5f2186fc6`
  - `tests/test_r19_score_carryover.py` `ffcd82e668e4e54cf125bbb951c9841c5e8883962230742e6a4f48c7d271bfe7`
  - `tests/test_step5_old_vmap_guard.py` `b3dfc44753d97bf082661d8e618090a192bbd9e7a22029e180ee3e8e95270df4`
  - `tests/test_flag_model_binding.py` `b536ac0ce990d64385b7482f862e17fa37a9d653ff9ee7e0626a708d0d295c78`
  - `tests/test_ch14_diag_land_defaults.py` (3 lines replaced, `:867-870`; the diff is `docs/drafts/step5_b94_20261210/proposed_land_defaults_s187a.diff`)
- **Records:** `docs/drafts/step5_b94_20261210/PACKAGE_s187a.md` (file list, who wrote what, suite results), `READY_s181a.md`, `ATTACK_s180a.md`, `ATTACK2_s183a.md`.
- **Who wrote what:** s155g (Gemini) first build of Q2, Q3, Q5; s161b (Claude) fix round F1-F8; s166b (Gemini) `sidecar_sha256`; s181a (Claude) fixes A1 and A2; s187a (Claude) the two updated gates and the land-defaults diff. Two attacks by agents that wrote none of it (s180a, s183a).

**Evidence, with its limits.** CPU only; every child and worker in the B94 tests is a stub, so no real Step 5 fit was run. As reported by s187a, one clone per suite: `test_b94_compare_failure_paths.py` 26 passed; `test_b94_pair_restore.py` 18 passed; `test_r19_score_carryover.py` 17 passed; `test_step5_old_vmap_guard.py` 33 passed; `test_flag_model_binding.py` 60 passed; `test_s115_step5_split_seed.py` 9 passed. `test_ch14_diag_land_defaults.py --part compare`: 30 of 35 gates with the package alone, 36 of 36 with the 3-line diff (s187a, scratch clone). The lead's own run of that suite on a copy of the staging folder (one sibling file added under `data/`, as s187a did; `--out data/b94_proof_out --part compare`) finished 2026-12-10 10:48: 36/36 gates pass, mutants killed 2/2, wall 2447 s (log `/home/michael/tfm_worktrees/_briefs/20261210/b94_land_defaults_compare.log`, sha256 starts `e54d40354c473f80`). The full fresh-copy proof (the repository's whole list, including `--part single`) has not been run; it runs after this review and before the owner lands. Nothing here measures pool hit rate.

## Questions

Allowed answers: `NO OBJECTION` / `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence) / `SUGGESTION` / `NEEDS EVIDENCE`.

**Q1. Failed family: nothing of another fit is archived or left behind (owner Q2).** In `_s88_run_compare_models`: the canonical model files are copied to `_b94_pre_child` before each child (`:375-378`); for a child with a non-zero exit no model file is archived (`:396-404`) and each canonical model file is put back to its pre-child bytes or removed (`:407-418`). Does this do what the owner ruled, for every family's file type (`.cbm`, `.pt`, `.pth`, `.txt`, `.json`), and can it remove or overwrite a file that a successful earlier child of the same run needs?

**Q2. NN worker line without a finite numeric r2 is refused (owner Q3).** In `_run_nn_via_subprocess`: the check at `:3244-3261` and the refusal at `:3274-3278`. Is any accepted path left on which a missing, non-numeric, NaN or infinite `r2` still becomes a score?

**Q3. Failure cause and sidecar sha256 in the summary (owner Q5, 2026-12-09 item 13, rule 9).** `_b94_sidecar_sha256` (`:158-168`), the summary fields at `:433-449`, the non-finite score rule at `:426-428`. Is `sidecar_sha256` always the hash of that family's own archived sidecar, and null with a reason otherwise? Note the open owner question in "Not asked" below about how much the cause says.

**Q4. The refusal path (`--step2-apply` on, a child refused or failed).** `:460-478`: the canonical sidecar is taken out first, every model file goes back to its `baseline_backup` copy or is removed, the sidecar comes back last, each restored file's sha256 is recorded, the summary is written, return 1. Is a state reachable in which a sidecar is left beside a model file it does not describe? The package's own known gaps are N1-N3 in Q6.

**Q5. A refused NN fit keeps the previous model (A2).** `:3224-3229`, `:3282`, `:3288`, `:3295-3298`: the worker's file stays at `neural_net_trial-1.pth` until every refusal has passed, then `os.replace` moves it over `best_model.pth`. Does any refusal or error between the worker's exit and `:3297` still remove or replace the previous `best_model.pth`? (s181a records one older window after `:3297`, before the sidecar is written: by reading, not run.)

**Q6. The three open minor breaks from the second attack** (`PACKAGE_s187a.md` section 5): N1 a model file that cannot be put back on a refusal raises before the summary is written (`:476`); N2 the restore records the hash of what it wrote and does not compare it with the backup (`:467-468`); N3 a successful child that leaves `best_model.pth` as a symlink to its own file. Alpha's position: none of the three blocks this landing; each goes on row B94 as open work. Is any of them LIVE on this system as it runs today?

**Q7. The test changes do not weaken what the gates tested.** (a) `tests/test_step5_old_vmap_guard.py:960-987` and `tests/test_flag_model_binding.py:974-980`: `sidecar_sha256` must equal the sha256 of that family's own archived sidecar before it is set aside and the rest is byte-compared with the base; (b) `tests/test_r19_score_carryover.py` (4 lines); (c) `tests/test_ch14_diag_land_defaults.py:867-870`: a failed family must have no archived file at all, where the base archived other families' files under its name. Is any of the three a gate that now passes for a wrong build?

**Q8. Anything else in the diff** that would give a wrong winner, a wrong score or a wrong file in a realistic Step 5 compare run on this system today.

## Not asked

- **Step 5's exit code when every family fails (Q4 of row B94).** Ruled 2026-12-07 19:44, not built here. The B109 attack of today (s192a) found that WATCHER's loop-back count depends on it; it is the next Step 5 item.
- **Owner question still open:** is `rc N, no output captured` (`:449`) enough as a family's failure cause? The child's output goes to Step 5's own log (`:379`), not into the summary. Alpha will put a recommendation to the owner; Beta's view is welcome as a SUGGESTION under Q3.
- `CLAUDE.md:356` still says "Gemini writes no code that lands"; the 2026-12-07 ruling replaced that line. A documents fix, not part of this package.
