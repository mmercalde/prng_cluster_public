## Prior record

Base `36c0a3b` (first command printed it). Delta attack l075a on row B196 (with B119), fix round 1 of 2, Codex cx-lc196. I wrote none of it. READY's own base is `496fa25`; none of the package's six paths changed between the two (`git diff --name-only 496fa25 HEAD`).

**Searches.** `git grep -nE '\bB196\b' -- docs`; rows B196 and B119 in `docs/TODO_CONSOLIDATED.md`; `grep -rlE 'reinforcement\.json|compare-models|compare_models|meta_prediction_optimizer_anti_overfit|k_folds|k-folds'` over `tests`, `scripts`; `grep -lE 'agent_manifests|run_step\(5|WatcherAgent'` over `tests`; the old sha256 of the manifest and of the Step 5 script over the whole tree; `docs/PROOF_CORE_LIST.md`; `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md:985,1257`.

**Found.** Row B196 (`docs/TODO_CONSOLIDATED.md:494`); row B119 (`:416`); Beta Q2 (`docs/exchange/from_beta/X-B150-NN-NAN-FILL_R1_BETA_REVIEW.md:79-87`, cited by the row); the attack `ATTACK_l066a.md`.

| Item | Label |
|---|---|
| G1 to G8, N1 to N4 | ALREADY RECORDED (`ATTACK_l066a.md`) |
| D1, D2, M1 to M6 below | NEW |

Nothing here changes a ruling.

**Not searched.** `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/LEADS.md` and `docs/BACKLOG.md` by hand (only the B196 grep over `docs`); the host; ser8 archives; the private repository; the raw owner ruling file (git-ignored).

Inputs: `sha256sum -c --quiet SHA256SUMS_lead` exit 0. `package_lc196.diff` applies clean on this base, `--whitespace=error-all` included, and gives the six hashes READY lists.

## Result

BREAK 0, GAP 2, NIT 6. Both red tests of the last round are green, with Optuna and all four families present. No test I ran turns red only with the package.

### GAP

- **D1. The child's record of the share is not tested below 0.2.** Dropping it there (fault B2) passes all nine tests. The new below-default case checks the command, the split and the parent's summary, not the child's record (`tests/test_b196_compare_test_holdout.py:272-282`). By my real run at 0.1379 the split and the summary are right; I did not read the child's record in that run.
- **D2. READY's run of `test_registry_ll_register.py` "on the package" does not read the package's manifest.** The test reads the manifest from `HEAD` (`:69`), which is main in both of its runs. By reading, it is red before and stays red after landing: the text it compares with comes from `579dbb7`, which has no line for this switch, while main and the package each have two. It is on `docs/PROOF_CORE_LIST.md:18`, so the landing proof will show this red.

### NIT

- **M1.** Neither repaired test notices if the old script accepts unknown options while the switch is no longer taken out (P10). The old scripts are fixed commits, so this cannot happen by itself.
- **M2.** With the switch missing or doubled, the B136 test does turn red, but its text is "not enough values to unpack", not the message written at `:1219`. WATCHER swallows the assertion.
- **M3.** The B35 byte check does not see the switch line moved elsewhere in `default_params` (K9). Main's version removes the entries the same way.
- **M4.** A single-model run that writes the share under another name is not caught (C3).
- **M5.** READY cites rows at `TODO_CONSOLIDATED.md:409` and `:487`. They are at 414 and 492 on its own base, 416 and 494 here. "895" for reading the share is line 896.
- **M6.** Text that becomes untrue at landing is still not in the package: `docs/TODO_CONSOLIDATED.md:416,494`, `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md:985,1257`. READY states this as N3.

## 1. The earlier findings, run again

| Finding | State | By which run |
|---|---|---|
| G1 B136 test red | fixed | whole file: 210 passed, both trees |
| G2 old-vmap guard red | fixed | whole file: 33 passed, both trees |
| G3 20 folds on few survivors | not fixed, stated in READY | 21 survivors: all 17 folds score 0.0; main's 5 folds give real scores |
| G4 repeated 20-fold runs open new studies | not fixed, stated | two runs, two new studies; the old file kept its sha256 |
| G5 share with shipped settings untested | fixed | F17, F19 caught; real run with everything on: 27 held out, 20 folds, all four families |
| G6 share below 0.2, single-model record untested | fixed, except D1 | F07, F13, F22 caught |
| G7 too-large share starts all families | not fixed, stated | 0.985: package exit 3, four families started; main exit 0 at 0.2 |
| G8 run time on real rows | not measured, stated | made-up rows only |
| N1 typed 0.2 leaves no record | unchanged, stated | the two parity runs |
| N2 old READY | gone | six paths listed |
| N3 texts | not fixed, stated | M6 |
| N4 registry default false | unchanged, stated | `agents/registry/parameter_registry.py:386` |

Its other probes: bad shares, the same exit code and text on both trees; Beta's boundary test, 6 of 6 fits moved on main and 0 of 6 on the package, for both seeds; WATCHER's command gains one token. I reran 21 survivors only, not the 19, 20, 26 and 50 rows of its G3 table, and did not run the neural net at 21. Its 22 faults were planted with the same edits through my own script; its own script was run for the five it had missed.

## 2. Codex's reds

READY had 8 red of one file and 30 of the other. **Here there are none, on either tree.** That fits the missing packages READY names as the cause.

## 3. The two repaired tests

"B136" is `test_c3_pre_b136_script_exits_0_and_watcher_records_a_pass`; "guard" is `test_gate[G.default_vs_base]`.

| Fault | B136 | guard |
|---|---|---|
| P1 another new option in WATCHER's command | red | red |
| P2 switch missing | red | red |
| P3 switch twice | red | red |
| P12 switch in a short form argparse accepts | red | red |
| P4 WATCHER asks for 19 folds | green | red |
| P5 children get 19 | green | red |
| P6 one child without it | green | red |
| P7 fold count twice | green | red |
| P8 another option to each child | green | red |
| P13 no child gets it | green | red |
| P9 old script accepts unknown options, and a new option is there | green | red |
| P10 the same, switch left in | green | green (M1) |
| P11 today's script in the old one's place | red | not run |

**Strict: yes, both.** The B136 test never starts the new script, so faults in the children are the guard's to catch, and it does. Both still prove what they proved on main: the old script exits 0 after every family fails and WATCHER goes on (P11 shows it needs the old fault), and the new children's commands and files equal the old ones apart from named, checked pairs.

## 4. The three new cases

| Case | Its named faults | Mine |
|---|---|---|
| shipped folds and diagnostics | F17, F19 caught | A1, A2, A3 caught |
| share below 0.2 | F07 caught | B1, B3 caught; B2 **not caught** (D1) |
| single model | F13 caught | C1, C2 caught; C3 **not caught** (M4) |

## 5. The B35 byte check

Exactly the allowances for B119 (two entries, manifest of Step 5) and B137 (one entry, manifest of Step 3). Not wider than main's: a changed word, an extra key, a second copy, a changed other default, an added space, text in place of true, and either entry in the other file all turn it red (K1 to K8, K10). Position is not checked (K9, M3).

## 6. Other tests with the switch on

All green on the package, one file at a time:

| File | Result |
|---|---|
| test_b196_compare_test_holdout | 9 passed (main's Step 5: 6 failed, 3 passed, as READY says) |
| test_b35_step2_pin_default, test_b35_attack_s566a | 87, 28 passed |
| test_b119_attack_s548a, test_b119_compare_k_folds | 9, 7 passed |
| test_s453a, s463a, s468a, s477a, s484a (B119) | 10; 9; 17 and 1 xfailed; 25 and 3 xfailed; 17 |
| **test_s115_study_reuse** (READY: not run) | 31 passed |
| test_s115_step5_split_seed | 10 passed |
| test_b94_compare_failure_paths, held_sidecar, pair_restore | 26, 86, 88 passed |
| test_flag_model_binding, test_watcher_applied_record (whole) | 60, 45 passed |
| test_why_report_flags, test_registry_diaglevel | 32, 3 passed |
| test_watcher_loop_lane_a, G21 and G40 only | passed |
| test_watcher_b109_loopback, retries_zero, dispatch_nollm | 219, 32, 35 passed |
| test_watcher_followup_repairs, safety_repairs (script form) | 17 of 17, 21 of 21 |
| test_ch14_diag_wave1, wave2 | 37, 37 passed |
| test_walk_forward_gate_apply, loop_hook | 78, 17 passed |
| test_r16, r19, r22 CatBoost, r22 neural net | 13, 17, 5, 9 passed |
| test_g2_grade_scope_fix, test_benching_switch | 23, 30 passed |
| test_b149 (two files) | 35; 20 and 2 xfailed |
| test_b150 (eight files) | 24, 26, 29, 13, 36, 9, 4, 2 passed |

These train or open made-up rows only. The dataset name in `test_step5_old_vmap_guard.py:495`, `test_flag_model_binding.py:1234` and `test_watcher_applied_record.py:79` is a name inside a stub, with the working folder set to one the test makes. `test_watcher_loop_lane_a.py:343,379` writes its pointer in its own work folder, which is inside my temporary tree.

**For the landing proof, not run here:**

| File | Why |
|---|---|
| `test_registry_ll_register.py` | dataset name `:361` with the repository as working folder `:377` |
| `test_watcher_fixes_r14_r15_r17_b21.py` | reads an archived real compare pointer `:116`; `:339` |
| `test_why_report_auto.py`, `test_loop_wiring.py` | clone `:996`; `:137,483` |
| `test_item4_step2_reach.py`, `test_item4b_input_binding.py`, `test_item4c_history_binding.py`, `test_step2_recheck_inputs_s109f.py`, `test_step23_auto_proof.py` | clone or ssh found by search |
| `test_ll_feature_settings.py`, `test_ch14_diag_land_defaults.py`, `test_switch_check.py` | home or main-checkout paths `:47`; `:420`; `:34-36` |
| `test_r22_lightgbm_final_fit_settings.py` | **did not finish** in 560 s, twice, package only |
| `test_why_report_runner.py` | needs an `--out` argument; not run |
| `test_ll6_inference_bundle.py`, `test_ll8_attribution_cycle.py`, `test_selfplay_nn.py`, `test_hash_policy_b1_b6.py`, `test_grading_link.py`, `test_grading_code_gates.py`, `test_console_o2_ingest.py`, `test_e2e_vote_harness.py` | name the Step 5 script or its records; paths not traced |
| rest of `test_watcher_loop_lane_a.py`; the other files of `docs/PROOF_CORE_LIST.md` | not run |

On the LightGBM file: the machine's load average was about 50 when I looked, and the file starts up to 8 trainings side by side. A single LightGBM run takes 4 s on both trees. I did not run the file on main, so its result is open.

## 7. Only test files changed since the earlier package

True. The earlier package on this base (its B35 part does not apply, as READY says) and the new one give the same bytes for the Step 5 script and the manifest. The four test files differ.

## 8. The switch, the registry, the paths

True. Both manifest entries are true; WATCHER sends `--k-folds 20 --apply-compare-k-folds`; the registry default is false and equals the command line's own; six landing paths, no more by tree comparison. A request with the switch off gives main's command back.

## 9. Off is off

- **Switch off, no new option:** the same exit codes, child commands, files, studies, splits and tree scores on both trees. What differs is run times, file hashes that contain them, and the neural net's own values. Two main runs differ in the same places. This time every differing line was sorted: all but two per pair differ only in numbers, and those two are the neural net's settings.
- **Single-model LightGBM, no share and 0.3:** only run times differ.
- **With the shipped settings: not the same, by design.** The switch ships on. Exit code 0 on both; the children go from 5 to 20 folds and their scores change (neural net left out of this pair). On 200 made-up rows, 2 trials and three families: 18 s on main, 38 s on the package.

## 10. Withdrawn test

"counted test", "commitment", "independent schedule", "governing commitment" and "uncounted" are in no line of the package or READY.

## 11. Planted faults

- **The earlier attack's 22: all caught** (17 before).
- **My 32: 28 caught.** Not caught: B2, C3, K9, P10. Each fault with the test that caught it is in `logs/plant_*.txt`; the edits are in `probes/plant.py`.

| Group | Caught by |
|---|---|
| F01 to F19, F22 | `test_b196_compare_test_holdout.py`; the test names are in the logs |
| F20, F21, K1 to K8, K10 | `test_keep_other_manifests_have_no_bool_flag_args_and_apply_off` |
| A1, A2, A3 | `test_requested_fraction_with_watcher_fold_and_diagnostics_defaults` |
| B1, B3 | `test_requested_fraction_below_default` |
| C1, C2 | `test_single_model_record_has_split_without_compare_fraction` |
| P1 to P9, P11 to P13 | section 3 |

## 12. READY's sentences

True as far as I ran or read them: brief points 1 to 7, the 11 planted-fault rows (eight rerun in the same or a near form; the three "extra" and "duplicate" rows by P1, P3, P8), 6 red and 3 green on main's script, the six file hashes, the nine-line checksum list, the limits G3, G4, G7, G8 and N1 to N4.

Not right as worded: the two row line numbers and "895" (M5); the package half of the `test_registry_ll_register` row (D2). Its red counts for the two big files are true of its clone only. I did not check its logs in `/tmp/lc196.jIjSHP`.

What is left, on this base:

- D1: `tests/test_b196_compare_test_holdout.py:272`
- D2: `tests/test_registry_ll_register.py:69`
- G7: `meta_prediction_optimizer_anti_overfit.py:600`
- M6: `docs/TODO_CONSOLIDATED.md:416,494`; `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md:985,1257`
- G3, G4, G8: for the owner to accept or not

## 13. The smallest part that does the job

| Hunk | Needed | Why |
|---|---|---|
| Step 5: share kept when it is not the default | yes | leaves the default command unchanged |
| Step 5: handoff, read, `--test-holdout` to the child | yes | the fix itself |
| Step 5: summary record, child record | no | `step5_split.n_test` already shows the count; useful |
| Manifest: `default_params` true | yes | turns 20 folds on |
| Manifest: bounds `default` true | no for the run | WATCHER builds the command from `default_params`; it keeps the two lines in agreement |
| B35 test: two literals | yes | pins the manifest's bytes |
| B136 test: switch taken out for the old script | yes | red without it |
| Guard test: switch taken out | yes | red without it |
| Guard test: fold pair checked and set aside | yes | the new children carry it |
| New test file, first six tests | yes | hold the requirement |
| New test file, three new cases | yes | the only ones that catch F07, F13, F17, F19 and F22 |

## Limits of this attack

- Made-up rows, processor only, few trials. Nothing here measures hit rate.
- **A rule I broke.** One call passed the 10-minute tool limit and was moved to the background, so for about 25 seconds the LightGBM file ran beside `test_watcher_b109_loopback.py`. That suite was run again alone: 219 passed. No memory kill; the largest single process was under 0.8 GB (the sum over child processes was not measured).
- `test_s115_study_reuse.py` and some others start several trainings side by side inside one test file.
- Two trees, plus a small folder with the earlier package's changed files. All removed, with every scratch folder. The trees held a pointer file to this worktree's git data so that tests could run `git show`. The probes read a `.scratch` file naming the scratch folder, removed with it.
