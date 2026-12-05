# ATTACK: s62f test fixup R1 and R2 (s62x, 2026-12-02)

## Prior record

**1. Searches run** (this worktree, HEAD `d6b4235` with the four patches applied). Scope
`SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md"`,
with `docs/exchange` searched separately using `-r`:

```
for P in "PROOF_FIXUP_R1_R2|s62f|s62x" \
         "drop_hash_policy_inputs|require_hash_policy_inputs|hash policy B6" \
         "test_argv_builders_unchanged|WATCHER_V2_PLUS|_hand_down_rig_profile" \
         "step6_cli_default_output_identical_to_base"; do
  /bin/grep -l -i -E -- "$P" $SC; /bin/grep -rl -i -E -- "$P" docs/exchange; done
```

None of these searches found anything in the scope. Also read for this attack: `CLAUDE.md`, the top of `AGENTS.md`, the s62f
`READY_PROOF_FIXUP_R1_R2_20261202.md` (all of it) and its patch (all of it), the s62f run artifacts
`data/s62f_ll6_patched2/mutants/*/run/` in s62f's worktree (read only), and these
files: `tests/test_ll6_inference_bundle.py`, `tests/test_why_report_flags.py`,
`prediction_generator.py:1040-1110, 1570-1657`, `agents/watcher_agent.py:3094-3162`,
`tests/test_hash_policy_b1_b6.py:1-200, 770-853`, `tests/test_step23_runtree_endpoints_build.py`
(the h1/h1b tests).

**2. Documents found that decide, authorise, schedule or record the subject.** None in the scope.
The subject is recorded only outside the repository: s62f's READY (§1 changes, §2 results), s60p
`PROOF_STEP23_AND_HASH_20261202.md` §4 R1/R2 (cited by s62f; not re-read here), and the owner ruling
`OWNER_RULING_step23_faults_first_20261201.txt` (cited by the task; not re-read).

**3. Labels**

| Item | Label |
|---|---|
| A1-A3 (R1 values not checked; covered by B6) | NEW (attack result) |
| A4 (R1 marker gate) | NEW |
| A5 (R2 text multiset: order and position not checked; covered by h1/h1b) | NEW for the V2 lines. The multiset method is older; it came before this fixup (pre-existing) |
| A6 (the meaning of the 13 ll6 mutants) | NEW (measurement) |
| Controls that held | NEW (measurements) |
| Changes a ruling | none |

**4. Not searched:** the host; ser8 archives; the private repository; project files outside the
repository; `docs/drafts/` (the folder named here does not exist in the tree; it was created by this report).

---

## Setup

- Patch sha256 values were checked first: `22523545…4c20`, `17da80f2…3acc`, `3c9dacca…edcf`, `19528ea4…a6ab`.
  `git apply` was run in that order and every patch gave rc 0 (STEP23 gave its one recorded whitespace warning).
- R2 is fully recorded: the 44 lines in `WATCHER_V2_PLUS` (`tests/test_why_report_flags.py:521`)
  equal the patch's `+` lines in text, order and count (checked with a script: `44 44 True`).
- Env: `~/venvs/torch/bin/activate`, `CUDA_VISIBLE_DEVICES=""`, `PYTHONDONTWRITEBYTECODE=1`.
- Reproducer scripts (outside the repository): `/mnt/scratch/s62x_attack/mk_r1_mutants.py` and
  `/mnt/scratch/s62x_attack/r2_repro.py`. The R2 script edits `agents/watcher_agent.py`, runs pytest,
  restores the file, and asserts its sha256 is back (`3f988a1e…b53c`).
- R1 runs: `tests/test_ll6_inference_bundle.py --only LL6.baseline_precondition,LL6.step6_cli_default_output_identical_to_base --no-mutants`,
  first as a control (`--out data/s62x/ctrl`, which builds the fixtures), then nine mutants run side by side
  (`--code-dir data/s62x/cd/<M> --models-from data/s62x/ctrl`). Each mutant is the mechanism the suite's own mutants use:
  an edited copy of `prediction_generator.py`, first on sys.path, and that copy is the `pg_file` the marker check reads (`:589`).
- In the control run, G2 is **PASS** on all four families and `hash_policy_inputs_present` is True. Its
  `LL6.no_write_outside_out` is red only because of this attack's own R2 logs written into `logs/` during the run. This is
  the same collision s62f recorded, and it is not a finding.

## Findings

No BREAK. Every regression that gets through one of these two gates is caught by another gate that I ran here.

| # | Class | Where | What gets through | Caught by |
|---|---|---|---|---|
| A1 | WEAK | `tests/test_ll6_inference_bundle.py:277-300` | A wrong hash value. M1 writes `sha256:000…0` and passes G2 on all four families. | B6 gate, `tests/test_hash_policy_b1_b6.py:787` (red) |
| A2 | WEAK | same | A wrong `file`. M2 writes `"not_the_file_read"` and passes G2. | B6 `:786` (red) |
| A3 | WEAK | same | A hash taken from the wrong file. M3 records the sidecar's sha256 as `model_checkpoint`; it is well-formed and passes G2. | B6 `:787` (red) |
| A4 | WEAK | `:589-590` | B6 removed together with the marker. M4 sets the appending to `if False` and renames all six `[hash policy B6]` markers. G2 passes: with no marker, `hp_present` is True and the output equals the pre-B6 baseline. This needs all six markers gone (`prediction_generator.py:43, 326, 1049, 1100, 1571, 1628`), so it does not happen by accident. | B6 `:778` ("appended roles [] … 0 entries", red) |
| A5 | WEAK | `tests/test_why_report_flags.py:631-637` | The allowance compares text as a multiset. It does not check order or position. R2a: `env.pop("TFM_RIG_SET_ID")` moved after the line that sets the id, so the id is never handed down. R2b: the 2-line call site moved out of `_run_step_streaming` into dead code after `return xs.rig_profile`, so there is no hand-down at all. R2c: V2's blank line after the method dropped and `env["TFM_RIG_PROFILE"] = "baremetal"` added instead. The generic `'+'` lines are matched by text, so the new line takes a blank's place in the count. All three pass `test_argv_builders_unchanged`. | `tests/test_step23_runtree_endpoints_build.py` h1/h1b: R2a 2 failed, R2b 2 failed, R2c 5 failed (of the 5 selected tests). The same edits through older lists (s0's 9 blanks, the unchecked 9 `rest` lines at `:635`) came before this fixup. |
| A6 | OK, with a note | ll6 `MUTANTS` | The 13 mutants still mean what they did. In s62f's run, the three `inference_bundle` mutants that target G2 go red through the log comparison while `hash_policy_inputs_present` is True (for example `scaler_log_changed`: `differ []`, `log_lines_equal False`). Note: `step6_flag_not_set` now goes red because Step 6 *refuses* ("the input scaler was not loaded") and writes no result. `hp_present` False is a second, redundant reason. That refusal is the existing [1b] path and was not added by this fixup. | — |

### Controls that held (the checks that are there work)

| Case | Result | Reason |
|---|---|---|
| R1 M5: B6 appending off, marker kept | G2 **FAIL** on all four families, `differ []`, `hash_policy_inputs_present` False | Here the presence check carries the gate on its own. Without it this mutant would pass. |
| R1 M6: an extra 5th entry | FAIL | count ≠ 6 → not dropped → `inputs[2..]` differ |
| R1 M7: legacy entry `required: False` | FAIL | `inputs[1]/required` differs (legacy entries stay in the compare) |
| R1 M8: entries in reverse order | FAIL | role order |
| R1 M9: uppercase hex hash | FAIL | `re.fullmatch` lowercase (`:284, :299`) |
| R2d: one V2 line altered (`(2, 3, 5)`) | FAIL | "WATCHER V2 hand-down line not added as recorded" |
| R2e: mark present, call site removed | FAIL | same assertion |
| R2f: a V2 line duplicated | FAIL | `len(rest) == 9` (`:635`) |
| R2g: an unrelated line added next to the V2 lines | FAIL | `len(rest) == 9` |

On the questions asked:
- **Marker without B6 code** (M5) fails. At worst that is a false red, never a false green.
- **B6 code without the marker** still has its entries dropped when they are well-formed, because the drop does not depend on the marker (`:591`).
  It passes only if the entries are also missing (A4).
- **Subtracting 44** at `:637` hides nothing. Each of the 44 lines must first be found and removed from `rest` (`:632-634`), so the
  subtraction equals what was removed.
- **Some V2 lines present** fails: without the mark, 43 lines stay in `rest`; with the mark, the presence assertion fires.

## Reproducers

R1 (an edited copy of `prediction_generator.py` per mutant, built by `mk_r1_mutants.py`; no tracked file is edited):
```
python3 /mnt/scratch/s62x_attack/mk_r1_mutants.py $PWD
python3 -u -B tests/test_ll6_inference_bundle.py --out data/s62x/ctrl --no-mutants \
  --only LL6.baseline_precondition,LL6.step6_cli_default_output_identical_to_base
for m in $(ls data/s62x/cd); do nohup python3 -u -B tests/test_ll6_inference_bundle.py --out data/s62x/run_$m \
  --code-dir data/s62x/cd/$m --models-from data/s62x/ctrl --no-mutants \
  --only LL6.baseline_precondition,LL6.step6_cli_default_output_identical_to_base > logs/s62x_ll6_$m.log 2>&1 & done
```
B6 cross-check: a `git clone --shared` per mutant under `/mnt/scratch/s62x_attack/clone_b6/<M>`, checked out at
`d6b4235`, with the four patches applied and the mutant copy of `prediction_generator.py` put in. Then
`python3 -B tests/test_hash_policy_b1_b6.py --only B6 --no-mutants`. Each gave `gates: 0/1 PASS`.

R2 (temporary edit, pytest, restore, sha256 check):
```
python3 /mnt/scratch/s62x_attack/r2_repro.py $PWD $PWD/logs/s62x_r2_summary.log
T=tests/test_step23_runtree_endpoints_build.py
python3 /mnt/scratch/s62x_attack/r2_repro.py $PWD $PWD/logs/s62x_r2_behaviour.log \
  "$T::test_h1_watcher_hands_frozen_profile_to_steps_2_3 $T::test_h1b_watcher_child_env_through_run_step_streaming $T::test_h1b_mutant_watcher_hands_name_only_turns_red $T::test_h1b_endpoint_edit_after_freeze_refused" \
  "none,R2a_reorder_pop_after_set,R2b_callsite_dead_code,R2c_blank_swapped_for_code"
```
At the end, `agents/watcher_agent.py` is back to `3f988a1e…b53c`, and `git diff --stat` shows the patch's 44 insertions only.

## Logs (worktree `logs/`, git-ignored; sha256)

| Log | Result | sha256 |
|---|---|---|
| s62x_ll6_ctrl.log | G2 PASS (no-write red: own logs) | a7b08884a82079ab5361272c42f54d49e5db3b65ab92de6b6356c4b7af90b41a |
| s62x_ll6_M1_hash_value_zero.log | G2 PASS | 44f1568ceb33bb095d894fadfeac50b5376673606a09cdfdc67da3ab234c44b4 |
| s62x_ll6_M2_file_wrong.log | G2 PASS | b6c9c3a9d4e850a951f7623bac7c440ead2d28c96a797dc78a14ecdab9662f2a |
| s62x_ll6_M3_ckpt_hash_is_sidecar_hash.log | G2 PASS | c39cb7b4d3beed08d74ee30ba1ecfc98a7b2b057e52bf8a315e8519da3efefdb |
| s62x_ll6_M4_b6_off_marker_off.log | G2 PASS | 92b3c3701b54128ae651d4e37d0e7f9b649f3eae0a233945352dfddab8ebb4ee |
| s62x_ll6_M5_b6_off_marker_on.log | G2 FAIL | 0a5513e21035a87c3362d8466a083813523fa87f09e70b7370e49b666f62f946 |
| s62x_ll6_M6_extra_entry.log | G2 FAIL | 068f747d98fcc8f897751b957d94e300ee263245dc1eb14720ae7d90889329db |
| s62x_ll6_M7_legacy_changed.log | G2 FAIL | dff09bd92eb6f5c14e7beca323b4e27aa57c6a47ba61a99650c60312ab77ba49 |
| s62x_ll6_M8_order_reversed.log | G2 FAIL | 2b86950056c25f11450efbcf1e9717078b905ecddf859321ef58ca735024bacc |
| s62x_ll6_M9_hash_upper.log | G2 FAIL | fd5c9af96a6ff853ef87e94b238bf7775b002d55415054191d48379a36de7cff |
| s62x_b6_M1_hash_value_zero.log | B6 FAIL | 87e0982eef754ea5675e22b7eda69f227512080735b2a2844f4009e625355e9c |
| s62x_b6_M2_file_wrong.log | B6 FAIL | 9fb453d7e806d98c1af5e0ef05d47135ab7850ad91a645f70943b2ca3f4face9 |
| s62x_b6_M3_ckpt_hash_is_sidecar_hash.log | B6 FAIL | 8a4ddd3f9a3fd3297a22cf9e37db063767d309f3a6c2f33d7c200a4959961e27 |
| s62x_b6_M4_b6_off_marker_off.log | B6 FAIL | 590a4d43012586fc4c64fcde83c112900846eb62bcc7cdd406551d89e9d00998 |
| s62x_r2_summary.log | none/R2a/R2b/R2c pass; R2d-R2g fail | 25c76c1f7364e803436b7b624e6982aae4d6c009282ac79de7d5de0ba9782f03 |
| s62x_r2_behaviour.log | none pass; R2a/R2b/R2c fail | 6c2ee2a83cc581953fb2d5aae8894bfd440cb354a4ff618a71a4645b82f460ce |

The per-case pytest logs (`s62x_r2_*.pytest.log`, `s62x_r2_behaviour_*.pytest.log`) sit next to these.

## Rules kept

No fix was written. No commit, push, pipeline, GPU job, ssh or relay. Nothing was written in `~/distributed_prng_analysis`,
`~/miner_staging`, `/dev/shm/prng` or `~/skipsw_run_*`. The only tracked file I edited was `agents/watcher_agent.py`, as a
temporary edit, restored and checked by sha256. These are plumbing findings about test guards. They say nothing about TFM's hit rate.
