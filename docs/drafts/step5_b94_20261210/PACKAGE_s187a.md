# s187a: B94 landing package, 2026-12-10

Base: main `2ca1340`. Package: s181a's worktree, plus two updated tests from this job.
**One more suite is red with the package: `test_ch14_diag_land_defaults.py --part compare` (section 4). It needs a decision before landing.**
Nothing was committed, pushed or launched. No GPU, no rig. The Step 5 code was not changed here.

## Prior record

**Searches run**
- `grep -n B94 docs/TODO_CONSOLIDATED.md`: row B94 is :290; related rows B80 :276 and B109 :305.
- `/bin/grep -rlE "default_vs_base|absent_step5|sidecar_sha256|B94"` over `docs/exchange`, `PROJECT_FILE_CATALOG.md`, `BACKLOG.md`, `LEADS.md`, `TB_RULING*` (includes the requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`: 5 files, names only, not opened.
- `/bin/grep -n -iE` for B94 and Gemini words in `logs/e2e_session/OWNER_RULING_*.txt` (main checkout).
- Tests: `/bin/grep -rnE` for the summary's field names over all `*.py` and `*.sh` (section 4).
- Read: `ATTACK2_s183a.md` whole (the brief named section 1 and the minor breaks); `READY_s181a.md`; `ATTACK_s180a.md` :85-150.

**Documents that decide the subject**
- Row B94, with `OWNER_RULING_lead_recommends_20261207.txt` (Q2, Q3, Q5) and `OWNER_RULING_open_questions_20261209.txt` items 12-14 (Q2 "clear", U1 sidecar sha256, the refusal restores the sidecar).
- `OWNER_RULING_gemini_coder_20261207.txt`: Gemini code lands only after an attack, Beta and the owner's land.

| Item | Label |
|---|---|
| `G.default_vs_base` and `W3.absent_step5` red because of `sidecar_sha256` | ALREADY RECORDED (`ATTACK2_s183a.md` R1); fixed here |
| `test_ch14_diag_land_defaults.py --part compare` red because of Q2 | NEW (s180a and s183a did not run it) |
| N1, N2, N3 | ALREADY RECORDED (`ATTACK2_s183a.md` section 2) |
| Is "rc N, no output captured" enough | ALREADY RECORDED (`ATTACK_s180a.md` A6) |

Nothing here CHANGES A RULING.

**Not searched:** the hosts, ser8 archives, the private repository, project files outside the repository.

## 1. Files the landing would contain

`git apply --3way` of the package on `2ca1340` was clean. The five package files are byte-identical to s181a's and to the ones s183a attacked.

**Code and tests**

| Path | sha256 | Who wrote what |
|---|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | `1bd400ce0f04e4488c5c3d4eadca0d438b7341cf5c368c4014e769c6e644e7b7` | s155g (Gemini) first build of Q2, Q3, Q5; s161b (Claude) fix round F1-F8; s166b (Gemini) `sidecar_sha256`; s181a (Claude) fixes A1 and A2 |
| `tests/test_b94_compare_failure_paths.py` (new) | `eb279bee4988fae450c71cf40bf9392f9e32a530a412516b0042b8dde035b7f6` | s155g, s161b, s166b |
| `tests/test_b94_pair_restore.py` (new) | `051d9b4e28b1c18d582a5ee1c5a9a51f37afe72e4b2d3566070244c5f2186fc6` | s181a |
| `tests/test_r19_score_carryover.py` | `ffcd82e668e4e54cf125bbb951c9841c5e8883962230742e6a4f48c7d271bfe7` | change proposed by s180a, applied by s181a |
| `tests/test_step5_old_vmap_guard.py` | `b3dfc44753d97bf082661d8e618090a192bbd9e7a22029e180ee3e8e95270df4` | s187a |
| `tests/test_flag_model_binding.py` | `b536ac0ce990d64385b7482f862e17fa37a9d653ff9ee7e0626a708d0d295c78` | s187a |

**Records, all in `docs/drafts/step5_b94_20261210/`**

| File | sha256 | From |
|---|---|---|
| `ATTACK_s180a.md` (copied here unchanged) | `639cdd5dbe8edf1206db379ea14b081f78b18b337cf04a49b1eb1ca7c70fa047` | s180a |
| `READY_s181a.md` | `3a5737ac8ebd78492ceb66bf0c798354b311ffc3dae874125b0eacb1d990dc46` | s181a |
| `fix_s181a.diff` | `e227fc6f79d0ebaedf42e53d0d4633656e98020b0870a1e57a996c1a43056664` | s181a |
| `mutate_s181a.py` | `682d7c6f24fa78b157f96efcf33d3b3cabdf4addcb6f283382350c53211699d6` | s181a |
| `ATTACK2_s183a.md` (copied here unchanged) | `ea5d5150780ac25f051a8b2fe0bc60ba16b78671a6920418529703055e5ac2bd` | s183a |
| `mutate_s187a.py` | `42fe4090bcb24f4beadbc522820685d2bd5fc4f52b37924c0b766c93b385cdaf` | s187a |
| `proposed_land_defaults_s187a.diff` (not applied) | `7b925340b47f757c5d3c761de4b8488e15f0be173569a2f23c2c3da28a0992c8` | s187a |
| `PACKAGE_s187a.md` (this file) | not self-listed | s187a |

Left out: the attackers' reproducers (`test_s180a_attack.py`, `mutate_s180a.py`, `test_s183a_attack2.py`). They are still only in those agents' worktrees, and some of their cases are red on purpose.

**Two of the four code contributions are Gemini's.** The 2026-12-07 ruling allows that, on the condition above; the attacks are done, Beta is not. `CLAUDE.md` still says "Gemini writes no code that lands", which that ruling replaced.

## 2. The two updated gates

**Cause confirmed.** Each gate was run alone on three trees:

| Gate | Main | Package | Package without the one `sidecar_sha256` line (`:437`) |
|---|---|---|---|
| `G.default_vs_base` | pass | fail | pass |
| `W3.absent_step5` | pass | fail | pass |

**What changed.** As in the r19 suite, each family's `sidecar_sha256` must equal the sha256 of that family's own archived `best_model.meta.json`. Only then is the field removed and the rest compared with the base. A missing, null or wrong value is red, and any other new field is still red.
- `tests/test_step5_old_vmap_guard.py:960-976` (helper), `:987`, and the pass condition.
- `tests/test_flag_model_binding.py:974-980`.

**Mutants** (`mutate_s187a.py`, `logs/mutants_s187a.log`): **10 of 10 killed by both gates**, each by the comparison and not by a crash; the unmutated control is green.
- Field missing: for all families, for one family.
- Field null: for all families, for one family.
- Field wrong: a constant, a hash of something else, the previous family's hash.
- Field under another name; an extra unknown field; a changed score with the field right.

## 3. Suite results with the package

CPU only, each suite in its own clone (`logs/suite_*.log`).

| Suite | Result |
|---|---|
| `test_b94_compare_failure_paths.py` | 26 passed |
| `test_b94_pair_restore.py` | 18 passed |
| `test_r19_score_carryover.py` | 17 passed |
| `test_step5_old_vmap_guard.py` | 33 passed |
| `test_flag_model_binding.py` | 60 passed |
| `test_s115_step5_split_seed.py` (needs `PYTHONPATH=tests`) | 9 passed |

Not rerun, as the brief says: `test_item4c_history_binding.py` (s183a: 67/68; its one red gate is also red on main) and `test_item4b_input_binding.py` (no result seen by me).

## 4. Other tests that touch the compare summary

| Suite | How it uses the summary | Result with the package |
|---|---|---|
| **`test_ch14_diag_land_defaults.py --part compare`** | compares return code and archived file names with a base revision | **30 of 35 gates pass; main 36/36** |
| `test_ch14_diag_wave1.py` | runs the compare, reads the winner | 37 passed |
| `test_ch14_diag_wave2.py` | runs the compare, reads the pointer file's ids | 37 passed |
| `test_benching_switch.py` | runs the compare, checks the family list | 30 passed with `--basetemp=data/bt`. Without it, 1 fails on main too: it needs its temp folder inside a git tree |
| `test_r16_holdout_window.py` | checks the child command only | 13 passed |
| `test_g2_grade_scope_fix.py` | handmade summary as input | 23 passed |
| `test_watcher_fixes_r14_r15_r17_b21.py` | recorded summaries as input | 33 passed |
| `test_why_report_auto.py` | handmade summary as input | not run: by reading, it never runs the compare |
| `test_grading_link.py` | runs `--compare-models`, reads the kept sidecar, not the summary | not run |

### The red suite

- **Four gates are red because of the package:** `CMP.new_default_summary_digest_equal_base`, `CMP.new_legacy_summary_digest_equal_base`, `CMP.new_default_files_equal_base`, `CMP.new_legacy_files_equal_base`.
- **The cause is ruling Q2, not `sidecar_sha256`.** On the CPU the CatBoost child fails (no CUDA device). The base then archives the other families' `.json`, `.pth` and `.txt` files under CatBoost's name. The package archives none of them, as ruled. The test still expects them (`:859-873`).
- The fifth red gate, `BOUNDARY.negative_control_has_a_sibling_file`, came from my clone having no other file under `data/`. With one added, it passes.
- **I did not change this test,** because the brief allows a third change only for the same cause.
- **Proposed change:** `proposed_land_defaults_s187a.diff` (3 lines replaced by 3): a failed family must have no archived file at all. Tried in a scratch clone with the package: **36/36 gates, 2/2 mutants** (`logs/suite_land_defaults_compare_proposed.log`).
- The suite's other half (`--part single`) was not run. It never runs the compare, but it does run the NN path that fix A2 changed, so it belongs in the full proof.

## 5. Open items from the second attack

- **N1:** if a model file cannot be put back on a refusal, the error leaves before the summary is written (`:476`), so no failure cause is recorded.
- **N2:** if the copy puts back wrong bytes without an error, the true hash is recorded, but nothing compares it with the backup (`:467-468`).
- **N3:** if a successful child leaves `best_model.pth` as a symlink to its own file, the restore writes the baseline bytes into that file (no family is known to do this).

## 6. Owner question still open

**Is "rc N, no output captured" enough as a family's failure cause (Q5: "record each family's cause")?**

What the code records today for a failed family, in `meta_prediction_optimizer_anti_overfit.py`:
- `:449` `failure_cause` is `"rc {rc}, no output captured"`.
- `:434` `returncode` and `:445` `score_excluded` hold the same number.
- `:379` sends the child's output straight to Step 5's own output, so the error text is in that log but not in the summary. Two families that fail with rc 1 for different reasons get the same text.

Section 4 has a real example: CatBoost failed with "no CUDA-capable device is detected", and its recorded cause was `rc 1, no output captured`.

The alternative is to keep the last lines of the child's error output in the summary. That changes how the child is launched (`:379`), so it would need its own attack.

## 7. Before landing

1. Decide on `proposed_land_defaults_s187a.diff`.
2. Beta review: not done for this package.
3. The owner question in section 6.

Logs are git-ignored and exist only in this worktree.
