**Renewed 2026-12-24, 6:50 PM (lead):** three more changed paths (`agent_manifests/prediction.json`, `agents/watcher_applied_types.py`, `tests/test_b35_step2_pin_default.py`) and two more cases in line 1 (55 instead of 53). Again, or new: lines 1, 4, 19, 20, 22, 26 to 31 and 34 below, and `tests/test_b35_step2_pin_default.py`, `tests/test_why_report_runner.py`, `tests/test_step2_recheck_inputs_s109f.py`, `tests/test_step23_auto_proof.py`: the files that read the Step 6 settings file or the record of applied settings. Every other result stands: no program file of the package changed.

# M1 item 50 landing: targeted proof list (s809a)

Base: `c72540e3bd1280c4d78203f8b63880cf7452d542`.

**Not run here.** s809a runs no test, no program of the repository. The proof is the finisher's. Rule: `CLAUDE.md` proof routine item 1: NEW only, one form per file (pytest where pytest collects something, else the script form), using every core; BASE is main's cache for `c72540e`, or for a docs-only commit after it (item 2); a NEW red not in that cache is rerun alone in both. `land_defaults`: not run; Step 5 and the landing path do not change.

**No test has run on `c72540e`** with this package. The builder ran the item 50 file on `8b4c015` (53 passed); the last read l108a ran the files in its section 7 on `8b4c015` with the package. None of the seven package paths changed between `8b4c015` and `c72540e` (`git diff --stat 8b4c015 HEAD -- <the seven paths>` is empty). Test files that did change in between, among those below: `tests/test_b140_loop_staged_name.py` (item 17), `tests/test_why_report_flags.py` (core), `tests/test_gate12_cleantree_admission.py` (G group). Their last results are on other bases.

Changed paths in the one commit: `.gitignore`, `models/model_factory.py`, `prediction_generator.py`, `tests/test_1b_step6_nn_refusal.py`, `tests/test_grading_link.py`, `tests/test_hash_policy_b1_b6.py`, `tests/test_item50a_step6_same_bytes.py` (new), `docs/TODO_CONSOLIDATED.md`, `docs/exchange/GEMINI_LEDGER.md`, and new documents (`landing_paths.txt`).

## How the list was made (on a `git archive c72540e` tree with the package applied)

- **A**, the package's four test files.
- **P**, every file that imports or names a changed program: `/bin/grep -rlE 'prediction_generator|model_factory' --include='*.py' --include='*.sh' tests/ test_*.py`: 35 files; 4 are A, 2 are also core; 3 are helpers run only through their parents and 1 is the root file nobody runs (below).
- **K**, `docs/PROOF_CORE_LIST.md:15-28`: 14 entries.
- **G**, because `.gitignore` changes (a changed path under rule 1; the brief named only P and K, so the lead may cut this group): `/bin/grep -rlE '\.gitignore' --include='*.py' --include='*.sh' tests/ test_*.py`: 16 files, 13 test files and 3 helpers.
- **C**, because the to-do changes: `/bin/grep -rlE 'TODO_CONSOLIDATED|todo_landing_check' --include='*.py' --include='*.sh' tests/ test_*.py`: 9 files; three are also in G (`attack_s387a`, both `test_proof_select*`), one also in P (line 25).
- **L**, because the Gemini ledger changes: `/bin/grep -rlE 'GEMINI_LEDGER' --include='*.py' --include='*.sh' .`: the relay script and one test file of the relay.
- Columns, by my own scan script (outside every repository): form from `def test_` and `__main__` counts; "git" = lines with a `"git"` argv word (a file with git > 0 runs in a clone that has history, not a bare archive tree); fixed paths by `/bin/grep -noE "/home/michael[^\"' ]*|~/[A-Za-z_./-]+|/tmp/[A-Za-z_./-]*|/dev/shm[^\"' ]*|Path.home\(\)[^,)]*"`, first hits only.
- Last result: READY_lm50 ("READY"), `ATTACK_l081a.md` section 2 ("l081a"), `ATTACK_l108a.md` section 7 ("l108a §7"). **OWED** = named by l108a §7 as still owed.

## Machines (`CLAUDE.md` section 3a)

- **VM101 only:** `tests/test_step23_auto_proof.py` (host name), `tests/test_loop_entry_replay.py` and `tests/test_loop_wiring.py` (host-name check; earlier proof lists on main, e.g. `docs/drafts/b119_landing_set_20261223/`).
- Every other file: VM101; the Kamrui (`MemoryMax=4G`, `MemorySwapMax=0`, at most six jobs, 8 GB available at start); or SER8 (fresh clone under `~/tfm_proofs/`, `capjob.sh`, 6 GB cap, two jobs, never two training suites together). Peak measured only for the item 50 file: 527 MB (l108a, limits). A file killed at the limit on the Kamrui is told to the owner at once and may be rerun on VM101 alone.
- No line needs a GPU. Run with `CUDA_VISIBLE_DEVICES=` (the builder also capped virtual memory and hid accelerators). The LightGBM files (marked ML) take every core: at most two at once on one host.

| # | Group | File | Form | git | Fixed paths found | Last result | Known red on main |
|---|---|---|---|---|---|---|---|
| 1 | A | `tests/test_item50a_step6_same_bytes.py` | pytest (24 tests, 53 items) | 0 | none (`tmp_path`) | READY 53 passed; l108a §7 53 pass | new file: compare with 53 passed, not with BASE |
| 2 | A | `tests/test_1b_step6_nn_refusal.py` | script | 0 | none; `--out` (`:525`) under the NEW copy | l081a 8/8, faults 9/9; l108a §7 8/8 gates, 9/9 faults | none |
| 3 | A | `tests/test_grading_link.py` | pytest (62) | 2 | `/dev/shm` `:1140`; `GRADING_SELFTEST_DIR` (`:77`) under the copy | l081a G58 and M73 only; l108a §7 61 of 62, G61 red | **G61** (`test_G61_default_sidecar_equals_main`), red with the same text on main (l108a §7); the text is not in the given records, compare by name and text with BASE |
| 4 | A | `tests/test_hash_policy_b1_b6.py` | pytest (12) | 1 | none; `WORK` under the copy's `logs/` (`:104`) | l081a 6 of 12 gates; l108a §7 11 of 12, **ENC** red | **ENC**: on main `prediction_generator.py: 3 json.load/json.loads calls, want 4`; with the package `meta_prediction_optimizer_anti_overfit.py: 12 json.load/json.loads calls, want 8` (l081a section 2; l108a §7). The text differs from BASE by design: the package moves Step 6's count; Step 5's count is red behind it on main too. Last in its lane (it leaves FIFO files under `logs/`, B119 list) |
| 5 | P | `tests/test_b140_loop_staged_name.py` | pytest (35) | 0 | none | changed by item 17 since `8b4c015`; not in l108a's list | — |
| 6 | P | `tests/test_b150_attack_s518a.py` | pytest | 0 | `~/venvs/torch/bin/python` `:11` | **OWED**: started, stopped by l108a's 30 s limit, no failure | — |
| 7 | P | `tests/test_b150_fix_s512a.py` | pytest | 0 | none | **OWED**: as line 6 | — |
| 8 | P | `tests/test_b150_nn_nan_fill.py` | pytest | 1 | none | **OWED**: as line 6 | — |
| 9 | P | `tests/test_b150_r2c_s481a.py` | pytest | 0 | none | **OWED**: not run | — |
| 10 | P | `tests/test_b161_sealed_write_back.py` | pytest (31; 52 items) | 2 | none; `B161_SELFTEST_DIR` (`:42`) | l081a 52; l108a §7 52 pass | none |
| 11 | P | `tests/test_b94_held_sidecar.py` | pytest | 0 | none (`tmp_path`) | l108a §7 86 pass | none. ML |
| 12 | P | `tests/test_e2e_vote_harness.py` | script | 1 | `~/tfm_worktrees/e2e-map` `:25`, `:1098`; `--out-root` under the copy's `data/` | **OWED**: l081a 16/16, 18/18; not run by l108a | none. ML. Never `--gpu` |
| 13 | P | `tests/test_e2e_vote_ordering.py` | script | 0 | none; `--out-root` (`:350`) | l081a and l108a §7 6/6, 3/3 | none |
| 14 | P | `tests/test_grading_code_gates.py` | script | 2 | `/dev/shm` `:619`; `--out` (`:615`) | l108a §7 all pass, all faults caught | none (run with `--out`) |
| 15 | P | `tests/test_ll6_inference_bundle.py` | script | 5 | `/tmp/matplotlib-` `:23`; `--out` must be under `<copy>/data/` | **OWED**: not run | — . Run it last: an untracked `.py` it leaves reds B43 |
| 16 | P | `tests/test_ll7_signed_attribution.py` | script | 0 | none | **OWED**: not run | — |
| 17 | P | `tests/test_ll8_attribution_cycle.py` | script | 4 | `Path.home()/tfm_worktrees/e2e-vote/...` `:146`; `/tmp/ll` `:642` | **OWED**: not run | — . `--out` under the copy's `data/`; run last |
| 18 | P | `tests/test_ll_feature_settings.py` | script | 2 | **`Path.home()/skipsw_run_thr3030/daily3.json` `:47`** (a real data file as a default); `~/tfm_worktrees/e…` `:575` | **OWED**, and not run by l108a for that reason | **Not run plainly** (see below) |
| 19 | P | `tests/test_loop_entry_replay.py` | pytest (12) | 2 | `/tmp/cluster_progress.json` `:42`, `:152`, `:166` | **OWED**: not run | **E09, E28** red on main (earlier lists on main). **VM101 only**, alone (timing). `LOOP_TEST_DIR` under the copy |
| 20 | P | `tests/test_loop_wiring.py` | pytest (10) | 6 | none | **OWED**: not run | **VM101 only** |
| 21 | P | `tests/test_r16_holdout_window.py` | pytest | 0 | none | l108a §7 13 pass | none |
| 22 | P, K | `tests/test_registry_ll_register.py` | pytest (9) | 2 | none | **OWED**: not run | **`test_ll_argv_behaviour`** red on main (item 41's list, line 6) |
| 23 | P | `tests/test_selfplay_nn.py` | pytest (1) | 5 | none | **OWED**: not run | — . ML |
| 24 | P | `tests/test_step1_screen.py` | script | 2 | `~/venvs/torch` `:4` | **OWED**: not run | — |
| 25 | P, C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest (7) | 1 | none; `WORK` in the copy | l081a 7; l108a §7 7 pass, in two parts | none. ML, alone |
| 26 | P | `tests/test_walk_forward_gate_attack_leak.py` | pytest (11) | 0 | none | **OWED**: not run | — |
| 27 | P, K | `tests/test_walk_forward_gate_core.py` | pytest (27) | 0 | `/tmp/gate_STOP` `:64` | **OWED**: not run | — |
| 28 | P | `tests/test_walk_forward_gate_e2e.py` | pytest (10) | 1 | none | **OWED**: not run | — |
| 29 | P | `tests/test_walk_forward_gate_loop_hook.py` | pytest (12) | 0 | none | **OWED**: not run | — |
| 30 | P | `tests/test_watcher_applied_record.py` | pytest (5) | 1 | none | **OWED**: not run | — |
| 31 | P | `tests/test_watcher_loop_lane_a.py` | script | 1 | `/tmp/cluster_progress.json` `:171`, `:1256`, `:1303`, `:1334`; `/home/michael/tfm_worktrees/_read/ATTACK_ITEM6_V2_20261130.md` `:1451` | **OWED**: not run | — |
| 32 | K | `scripts/todo_landing_check.py` | script, `--base <base> --include-untracked` | 1 | none | not run | always NEW |
| 33 | K | `tests/test_why_report_flags.py` | pytest (18) | 7 | `/tmp/agent_halt` `:1075`, `:1209` | not run (changed since `4128f4f`) | — |
| 34 | K | `tests/test_switch_check.py` | pytest (15) | 10 | `~/tfm_test_fixtures/switch_check` `:11`, `:34`; `/dev/shm` `:13`; `~/distributed_prng_analysis` `:36` | not run | — . `E2E_SELFTEST_DIR` under the copy |
| 35 | K | `tests/test_registry_repair.py` | pytest (5) | 1 | `~/distributed_prng_analysis` `:33` | not run | — |
| 36 | K | `tests/test_b39_s149_no_alias_write.py` | pytest (2) | 1 | none | not run | — |
| 37 | K | `tests/test_b106_finalizer_alias_guard.py` | pytest (17) | 0 | none | not run | — |
| 38 | K | `tests/test_b107_trial_end_flush.py` | pytest (20) | 0 | none | not run | — |
| 39 | K | `tests/test_step23_auto_proof.py` | pytest (12) | 1 | `/dev/shm` `:24`, `:108`, `:218`, `:553` | not run | red off VM101. **VM101 only** |
| 40 | K | `tests/test_watcher_dispatch_nollm_notify.py` | pytest (15) | 0 | none | not run | — |
| 41 | K | `tests/test_watcher_retries_zero_r18.py` | pytest (12) | 0 | none | not run | — |
| 42 | K | `tests/test_benching_switch.py` | pytest (17) | 6 | none | not run | — . Alone; clone with history |
| 43 | K | `tests/test_r19_score_carryover.py` | pytest (12) | 1 | none | not run | — |
| 44 | G, C | `tests/attack_s387a/test_s387a_attacks.py` | pytest (11) | 1 | `~/d` `:24`; `/tmp/x` `:60`, `:61` | not run | — |
| 45 | G | `tests/test_b156_proof_lane.py` | pytest (13) | 5 | `/tmp/b…` `:21`; `/tmp/tfm-proof-lane-` `:65` | not run | — . Reads the host name |
| 46 | G | `tests/test_b156_proof_lane_attack_s480a.py` | pytest (18) | 2 | `/home/michael/distributed_prng_analysis` `:266`, `:267` | not run | — . Reads the host name |
| 47 | G | `tests/test_chapter13_previous_result.py` | pytest (26) | 0 | none | not run | — |
| 48 | G | `tests/test_gate12_cleantree_admission.py` | script | 4 | `/home/michael/gate12_attempt3_20260810_200824` `:17`, `:92`; `~/venvs/torch/bin/activate` `:60` | not run (changed since `8b4c015`) | — |
| 49 | G | `tests/test_observation_console_o1.py` | pytest (57) | 0 | none | not run | — |
| 50 | G, C | `tests/test_proof_select_measured.py` | pytest (34) | 2 | `/tmp/input` `:124`, `:236` | not run | — |
| 51 | G, C | `tests/test_proof_select.py` | pytest (62) | 1 | none | not run | — |
| 52 | G | `tests/test_s172_d6_1_flush_durability.py` | script | 0 | `/tmp/elsewhere.tmp` `:1322` | not run | — |
| 53 | G | `tests/test_s172_phase4_coordinator.py` | script | 1 | `~/distributed_prng_analysis` `:34`; `~/venvs/torch/bin/activate` `:35` | not run | Gate 22 reds on any untracked `.py` in the copy: clean copy |
| 54 | G | `tests/test_scraper_u4.py` | pytest (146) | 3 | none | not run | — |
| 55 | C | `tests/test_b136_step5_all_families_failed.py` | pytest (57) | 2 | none | not run | — . ML |
| 56 | C | `tests/test_s81b_stale_chunk_off.py` | script | 2 | `/dev/shm` `:36` | not run | `--out <NEW>/logs/...`. Alone |
| 57 | C | `tests/test_selfplay_trend_record.py` | script | 1 | none | not run | — |
| 58 | C | `tests/test_step3_stale_chunk_repro.py` | script | 2 | `/dev/shm/prng/step3` `:44-48`; `/home/michael/distributed_prng_analysis` `:81` | not run | `--out logs/...`. Alone |
| 59 | C | `tests/test_todo_landing_check.py` | pytest (1) | 2 | none | not run | always NEW |

**59 lines** (A 4, P 27, K 12 more, G 11 more, C 5 more). Plus the files below, not run.

## Files that are not run, and why

- `tests/test_ll_feature_settings.py` (line 18): names a real data file in the home folder as its default (`:47`, `Path.home() / "skipsw_run_thr3030/daily3.json"`). It names `prediction_generator` and is owed under rule 1. **The lead decides** whether it runs, and only with that default replaced by a made-up file passed on the command line; it is listed so it is not lost.
- `tests/test_dataset_release.py`: names no changed path of this package (it tests `utils/dataset_release.py`, item 17's file); it writes made-up pointer and release files of its own. Not owed here.
- `tests/test_preflight_cleanup_r1_fixes.py`: names no changed path of this package. An earlier record says its fake ssh runs the clean-up commands on the local machine and deletes the local HIP cache; not re-read here. Not owed.
- The relay's own test file (`tests/test_gemini_relay.py`, line L) and `tests/test_beta_relay.py` (G): named by path only. They test the relay programs, which a session may not run (`CLAUDE.md` "Gemini reviews" and "Beta reviews"; this session's rules deny any command that names them). The commit changes the ledger by one line of documents. **The lead decides.**
- Root `test_prediction_generator.py`: red on main (19 pass, 12 fail), its row in the to-do, for the owner's `git rm`. Not run.
- Helpers run only through their parents: `tests/fixtures/loop_replay/loop_harness.py`, `tests/ll6_step6_runner.py`, `tests/mutate_e2e_grader.py` (P); `tests/scraper_u4_mutants.py`, `tests/why_flags_mutants.py`, `tests/fixtures/run4_launch.sh` (G).
- `tests/test_e2e_vote_ll5.py`: l081a ran it (3/3, 3/3); it names no changed path by the grep above. Not owed.
- The builder's scratch (`/tmp/cx-lm50.unNBZq`: `plants.py`, `parity.py`) and l108a's probes (`out/`): not in the repository, not given.

## Known reds, to compare with BASE

- `ENC` (line 4) and `G61` (line 3): red on main too (l108a §7). ENC's text changes by design (line 4).
- `test_ll_argv_behaviour` (line 22), `E09`, `E28` (line 19): red on main in earlier proof records on main.
- Line 1 is new: compare it with 53 passed.

Nothing here measures hit rate.
