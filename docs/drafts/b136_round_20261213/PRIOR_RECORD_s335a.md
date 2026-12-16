# PRIOR RECORD s335a: held round d2 (B136 small round), read-only

Team Alpha, 2026-12-13. Worktree `20261213-163551-s335a`, checkout of main `73e0f5d`. Read-only: this file is
the only write. Nothing committed, pushed or launched. **Nothing here measures hit rate.**

## Prior record

**Searches run** (this worktree unless said; `/bin/grep` so `.json` is not skipped):
- `/bin/grep -n "B136" docs/TODO_CONSOLIDATED.md` and `/bin/grep -rlE "B136"` over `docs/PROJECT_FILE_CATALOG.md`,
  `docs/TB_RULING_*` (covers `TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
  `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`. Hits: `TODO_CONSOLIDATED.md`,
  `exchange/from_beta/X-B94-COMPARE_R3_BETA_REVIEW.md`, `exchange/to_beta/X-B94-COMPARE_R3_ALPHA_REPLY_...md`,
  `exchange/to_beta/X-WF-GATE-RETRAIN_R1_ALPHA_REVIEW_REQUEST_...md`. No `X-B136*` exchange exists (no Beta round yet).
- `/bin/grep -rlE "partly missing|non-object|NaN or Infinity|not a number|zero-fill"` over the same scope: hits are
  about the zero-fill of absent **feature** columns (Chapters 1, 2, 4, Step 2 wiring, rig GPU fault, X-0001) and
  `X-SELFPLAY-NN_R1_BETA_REVIEW.md:62` (selfplay's `step5` profile uses the loader's "zero-fill behavior").
- `/bin/grep -o "refuses null|null target|reconciled before strict"` and `holdout quality missing` over
  `docs/TODO_CONSOLIDATED.md`: the strict-contract row is **A5** (`:200`).
- Owner ruling file, main tree, read only: `/home/michael/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`
  (sha256 `b23fe755c3d30b5e03c57d54e3f055062770ceceab17d564ba192d712abd4118`, 1,151 lines at read), every `B136`
  line and the headers `:771-1016`.
- Worktrees, read only: `~/.local/state/api-agents/worktrees/20261212-102426-s324a` (READY, diff, SHA256SUMS, code)
  and `~/.local/state/api-agents/worktrees/20261212-140056-s331a` (`ATTACK_s331a.md`).
- `git log`/`git diff` `e8a4953..73e0f5d` and `c832b4f..73e0f5d`; `git apply --check` in a throwaway clone (section 4).
- `/bin/grep -rlE "meta_prediction_optimizer_anti_overfit|anti_overfit" --include=*.py tests scripts` (section 5).

**Documents that decide, authorise, schedule or record the subject**

| Document | What it says |
|---|---|
| `docs/TODO_CONSOLIDATED.md:362` | Row B136 (whole row quoted in section 1). HIGH. Status cell still "OPEN, not built" (s265a, 2026-12-11); no note for s303a-s324a/s331a or any 2026-12-12 ruling. |
| `docs/TODO_CONSOLIDATED.md:11, :19, :320, :335, :355, :356, :513` | B136 is next after B94; item (12) of B109's BEFORE SWITCH-ON list; count deltas. |
| `docs/TODO_CONSOLIDATED.md:200` (row A5) | Strict feature contract (opt-in, not on main): "Step 5 refuses with holdout quality missing"; Stage 2 Q2 (`holdout_quality` null under strict). **No 10:27 note yet** (see below). |
| Ruling file `:475` (2026-12-11 08:44) | "B136: mark it HIGH." |
| Ruling file `:426-430` (2026-12-11 08:20, cited by the row) | the Step 5 all-families-failed exit fix goes next after B94. |
| Ruling file `:784` (2026-12-11 23:14) | "Go ahead with B136". |
| Ruling file `:798` (2026-12-12 01:11 item 4) | "test_watcher_b109_loopback.py fix: fold into B136's package." |
| Ruling file `:804-807` (2026-12-12 06:44 item 2) | exit 3 only for real fit failures; code fault in every family -> 1; F3 no-variance = all-failed (3); F4 single-model same rule; "Then the fix round, short re-attack, full proof." |
| Ruling file `:828-832` (2026-12-12 08:00 items 2, 3) | target missing on every row -> 1, named, no 0.0 fill; empty list -> 3; missing/unreadable file -> 1; single-model no-variance 2 -> 3; A5 in the landing record; "small round, short re-attack, full proof". |
| Ruling file `:902-904` (2026-12-12 09:38 item 4) | "B136 partly missing target: Step 5 refuses with exit 1 when any row lacks it, naming the field and the count. Selfplay keeps its zero-fill." |
| Ruling file `:923-926` (2026-12-12 10:27) | "B136: yes, a null target counts as missing (exit 1), as you built it. Add to the strict Step 3 row: Step 5 refuses null targets; the two must be reconciled before strict Step 3 lands." |
| Ruling file `:939` (2026-12-12 13:57 item 6) | "B136: yes, a non-object survivors row counts as missing and exits 1." |
| Ruling file `:941-950` (2026-12-12 16:24, items 4 and 5 of the six) | "4. B136: a NaN or Infinity target counts as missing (exit 1); when a row also has bad features, the message names both problems. 5. B136: a target that is not a number (string, true/false, list) exits 1." Same entry: "one proof at a time from now on". |
| Ruling file `:952-959` (2026-12-12 16:54) | proof selector: narrow proof for packages that touch no hub file; hub list run_step3_full_scoring.sh, scripts_coordinator.py, agents/watcher_loop.py, utils/dataset_histories.py, window_optimizer*.py, agents/watcher_agent.py, the miner coordinator. To be built, attacked and landed with the CLAUDE.md change. |
| Ruling file `:1009` (2026-12-12 evening, tomorrow's order item d) | held rounds list includes "B136". `:1016`ff (2026-12-13): "Then the held rounds d1-d7, one proof at a time". |
| `READY_s324a.md` (s324a worktree) | the built package, section 2 below. |
| `ATTACK_s331a.md` (s331a worktree, sha256 `f910fb2f...d01d3`) | the re-attack, section 3 below. |
| `docs/exchange/from_beta/X-B94-COMPARE_R3_BETA_REVIEW.md:61` (via TODO `:320`) | add the all-fail outcome/sidecar checks to the regular suite when the all-fail branch next changes. |
| `docs/exchange/from_beta/X-B109-LIMITS_R1_BETA_REVIEW.md` Q7, Q8 (cited by the row) | all-fail regression must use the real Step 5 exit before B109 activation. |
| `docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md:62` | selfplay `step5` profile keeps the loader's zero-fill. |
| `docs/PROOF_CORE_LIST.md` | core list for short proofs. |

**Labels**

| Item | Label |
|---|---|
| Any row lacking the target -> exit 1, field and count named | ALREADY RECORDED (owner 09:38, ruling `:902-904`); built in s324a |
| Selfplay keeps its zero-fill | ALREADY RECORDED (09:38; Beta X-SELFPLAY-NN R1 `:62`); built (unchanged, test j6) |
| Null target counts as missing | ALREADY RECORDED (10:27, `:923-924`); built in s324a; the code comment still says "owner call pending" |
| 10:27 note on strict Step 3 row A5 ("Step 5 refuses null targets; reconcile before strict Step 3 lands") | ALREADY RECORDED in the ruling file; **not yet on the master list** (row A5 `:200` has no such note) |
| Non-object survivors row counts as missing, exit 1 | ALREADY RECORDED (13:57 item 6, `:939`); built in s324a |
| NaN/Infinity target counts as missing; message names both problems when a row also has bad features | ALREADY RECORDED (16:24 item 4, `:948`); **not built** (s331a A1, A2) |
| Non-number target (string, true/false, list) exits 1 | ALREADY RECORDED (16:24 item 5, `:949`); **not built** (s331a A3) |
| ijson not pinned in any tracked requirements file, so the json.load fallback is reachable | NEW to the master list (stated by s331a A2; not ruled) |
| The B136 check refuses NaN on the ijson path only as "cannot be read as JSON", not as "missing" | NEW (this report; question for the lead, section 6) |
| `test_item4b_input_binding.py` / `test_item4c_history_binding.py` (changed on main since s324a's base) run the real Step 5 `main()` | NEW (point to watch in the proof) |

No item CHANGES A RULING.

**Not searched:** the host, ser8 archives, the private repository, project files that are not in the repository
(including the lead's live handoff for 2026-12-12/13: not in the repo and not found under `~` by
`find -iname "*handoff*" -newermt 2026-12-12`; the brief's verbatim summary was checked against the ruling file
instead), other agents' worktrees except s324a and s331a.

## 1. Row B136 and the rulings it cites

`docs/TODO_CONSOLIDATED.md:362`, whole row (one table line):

> | B136 / Step 5, every model family fails (owner 2026-12-11 08:20) **HIGH** (owner 2026-12-11 08:44) [track C; lane Step 5] | Step 5 exits non-zero when every model family fails. Today a compare run in which every family failed ends with exit 0 (`meta_prediction_optimizer_anti_overfit.py:464`) and the canonical model files are the previous pass's, so WATCHER records a pass. WATCHER's loop-back waits for exit code 3 (`agents/watcher_agent.py:4107-4114`), which Step 5 never gives. With `--step2-apply on`, any failed family already ends the run with exit 1 (`:401-408`); that is not code 3 either. Owner, verbatim: "the Step 5 all-families-failed exit fix goes next after B94 lands, because B109 cannot be turned on without it." | [2026-12-11 (s265a): NEW ROW for recorded work, OPEN, not built. Starts after B94 lands (RF:426-428); both change the same file. Ruled 2026-12-07 19:44: Step 5 exits non-zero when every family fails, and WATCHER treats that as a loop-back to a new window search (`OWNER_RULING_owner_questions_batch2_20261207.txt:10`). Until now it was only question Q4 inside row B94, and was named on rows B109 and B129 (item 12 of the switch-on list) as needed before B109's switch goes on. Not in the B94 package (row B94, note of 2026-12-10 10:10: "Q4 (non-zero exit when every family fails) is NOT in this package"). Beta X-B109-LIMITS R1 Q8 confirmed the dependency by reading; its Q7 asks that the all-fail regression use the real Step 5 exit before activation. Done when a run in which every family really failed exits 3 and WATCHER, switch on in a test, loops back. Priority word: LEAD TO DECIDE; the list has no rule that passes HIGH on, B109 is HIGH by the owner's own word (2026-12-07 12:42) and its switch depends on this row. Counted NONE] | `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:426-430`; `docs/drafts/watcher_b109_20261210/PACKAGE_B109_FINAL.md:111`; `docs/exchange/from_beta/X-B109-LIMITS_R1_BETA_REVIEW.md` Q7, Q8; rows B94, B109, B129 |

Rulings it cites: ruling file `:426-430` (2026-12-11 08:20) and
`logs/e2e_session/OWNER_RULING_owner_questions_batch2_20261207.txt:10` (2026-12-07 19:44). The row cites none of the
2026-12-12 rulings (01:11 item 4, 06:44, 08:00, 09:38, 10:27, 13:57, 16:24); they are listed in the table above
with their ruling-file lines. The landing must add them to the row.

## 2. The built package `package_s324a`

Location: `~/.local/state/api-agents/worktrees/20261212-102426-s324a/docs/drafts/step5_b136_20261211/`.

- `package_s324a.diff`: sha256 `baea765717ee474af29f41b406e8154d3629a8eb9e28bbbe766865c1ea55887a`
  (measured; starts `baea7657` as the brief says; matches `SHA256SUMS_s324a` line 1). 1,909 lines, **9 files**,
  base `e8a4953`; cumulative over s303a, s308a, s311a, s324a.
- `SHA256SUMS_s324a` (sha256 `3f23b9ea...e5`): all 24 entries verified OK (`sha256sum -c`; the drafts-folder
  entries from the folder, the 9 repo-relative entries from the worktree root). `READY_s324a.md` sha256 `d3a6840d...f5`.

Files the diff changes (`/bin/grep -n "^diff --git"`):

| # | File | Kind |
|---|---|---|
| 1 | `meta_prediction_optimizer_anti_overfit.py` | code (Step 5; a CLAUDE.md shared path) |
| 2 | `tests/test_b136_step5_all_families_failed.py` | new suite (123 tests) |
| 3 | `tests/test_b94_compare_failure_paths.py` | test |
| 4 | `tests/test_b94_held_sidecar.py` | test |
| 5 | `tests/test_step5_old_vmap_guard.py` | test |
| 6 | `tests/test_watcher_b109_loopback.py` | test (the 01:11 item 4 fold-in) |
| 7-9 | `docs/drafts/step5_b136_20261211/mutants_s308a.py`, `mutants_s311a.py`, `mutants_s324a.py` | mutant drivers (new) |

Not in the diff: `READY_s324a.md`, `evidence_s324a/`, `tests/attack_s305a|s310a|s317a/` (left in the worktree).
No hand-landed file (no `agents/watcher_agent.py`, `miner/`, `agent_manifests/`, `watcher_policies.json`).

Owner items, item by item (lines are in the s324a worktree's `meta_prediction_optimizer_anti_overfit.py`, which is
`cmp`-identical to the package applied on 73e0f5d):

| Owner item | Covered? | Where |
|---|---|---|
| 09:38: any row lacks the target -> exit 1, field and count named | **covered** | `_b136_row_target` `:195-210` sorts each row; `_b136_input_fault` `:213-284` reads every row (`:247`, `:258`), counts `lacking` `:268`, message `:270` (every row) / `:279` ("missing from M of the N ... (A absent[, K null][, J not a JSON object])"); `main()` refuses at `:4481-4484`, exit 1, before any family. Tests `test_i4_partial_missing_target_now_refused` `:604`, `test_j1_...` `:731`. |
| 09:38: selfplay keeps its zero-fill | **covered** (unchanged) | `load_survivors_with_features` and `selfplay_orchestrator.survivors_to_xy_step5` untouched; test `test_j6_...` `:813` checks both bodies byte-identical to `c832b4f` via `git show`. `selfplay_orchestrator.py` and the loader are unchanged on main `c832b4f..73e0f5d`, so j6 still holds. |
| 10:27: null target counts as missing (exit 1) | **covered** | constant `B136_NULL_TARGET_IS_MISSING = True` `:182`; `:210`; tests `test_j2_...` `:746`, `test_j3_...` `:757`. The comment `:179-181` still reads "owner call pending": the 10:27 ruling has decided it. |
| 10:27: note on the strict Step 3 row | **not covered** (a master-list edit, not code; row A5 `:200` on main has no such note) | — |
| 13:57 item 6: non-object survivors row counts as missing, exit 1 | **covered** | `:199-200` returns `not_object`; counted in `lacking` `:268`; message part `:276-277`; test `test_i5_input_fault_helper` `:616` (`:639`). |
| 16:24 item 4a: NaN/Infinity target counts as missing | **not covered** | `:210` tests only `None`. On the json.load fallback a NaN/Infinity target is `ok` and trains as a NaN label (s331a A2, tests `test_break2`, `test_break3`). On the ijson path (VM101 ijson 3.4.0.post0, yajl2_c, per s331a) the file is refused as "cannot be read as JSON" `:260-261` (exit 1, but not named as a missing target). |
| 16:24 item 4b: when a row also has bad features, the message names both problems | **not covered** | the scan stops at the first bad-`features` row (`_see` returns False `:232-234`; `break` `:246-248`, `:257-259`) and `:262-264` returns only "survivor row I has 'features' of type T"; the field and the count are never named (s331a A1, `test_break1`). |
| 16:24 item 5: non-number target (string, true/false, list) exits 1 | **not covered** | `:210` returns `ok` for any non-None value; s331a A3 e2e: a string or bool target on every row trains and publishes, exit 0, on c832b4f and on the package alike. |

Earlier rulings (06:44, 08:00) are covered by the s311a layer inside the same package (READY_s324a §7 landing text;
s331a did not re-test them beyond the B136 suite 123/123).

## 3. Re-attack s331a

`~/.local/state/api-agents/worktrees/20261212-140056-s331a/docs/drafts/step5_b136_20261211/ATTACK_s331a.md`
(sha256 `f910fb2f4dbf82a0bb017296f15293b9d3870ba6c8a5f1b423836e13d0da01d3`), base `e8a4953` + `package_s324a.diff`
(hash matched). Tests `tests/attack_s331a/test_attack_s331a_b136.py` in that worktree.

- **Verdict (`:9-12`): HOLDS, three small breaks, none blocks Beta.** 09:38, 10:27 and 13:57 item 6 are met on the
  ijson path VM101 uses; selfplay's zero-fill and the loader are byte-identical to c832b4f.
- **A1 (`:49-54`)**: count hidden behind a bad `features` row (exit right, message short). -> owner 16:24 item 4b.
- **A2 (`:56-62`)**: NaN/Infinity passes on the json.load fallback; ijson refuses the file as unreadable JSON; ijson
  is pinned in no tracked requirements file. -> owner 16:24 item 4a.
- **A3 (`:72-75`, record)**: non-numeric targets (`"0.5"`, `true`, `false`, `{}`, `[0.5]`) pass; e2e trains and
  publishes. -> owner 16:24 item 5.
- **Holds (records, `:66-84`)**: counts and parts exact for absent/null/non-object mixtures; both read paths agree
  on ordinary mixtures; null under `features` wins as in the loader; empty-split boundary (A4: 5 rows below 0.2 is
  the stated limit); odd `--test-holdout` values refused; compare-mode parent check (A5, recorded by s324a).
- **e2e (`:85-100`)**: healthy single pass `best_model.json` byte-identical to c832b4f.
- **Cost (`:102-123`)**: the extra read is ~6.6-6.9 s on a real 246 MB / 49,882-row file (about 40% of the
  loader's own read), paid once per process ((1 + families) times in compare mode). A real archived file
  (`results_archive/phase0_baseline/survivors_with_scores_partial.json`) is now refused: missing from 36,882 of 49,882.
- **Suites (`:136-148`)**: attack_s331a 3 failed (the breaks) / 32 passed; attack_s317a 7 passed / 3 failed by
  design (the old silent-fill records); B136 suite 123 passed. B94, B109, benching, vmap guard and core list not
  re-run (s324a reports them green).

## 4. Does the package still apply to main 73e0f5d?

- `e8a4953` is an ancestor of `73e0f5d`; 6 commits between (`0129490`, `69d3542`, `2133231`, `af330af`, `ec24a0b`,
  `73e0f5d`).
- **None of the package's 9 files changed on main since its base**: `git diff --stat e8a4953 73e0f5d --` the six
  code/test files and `docs/drafts/step5_b136_20261211/` is empty; `git log e8a4953..73e0f5d` on them is empty. Also
  unchanged since `c832b4f`: `selfplay_orchestrator.py`, `meta_prediction_optimizer_anti_overfit.py`,
  `agents/watcher_agent.py`, `tests/test_watcher_b109_loopback.py` (j6 and the WATCHER tests compare against those).
  Main has no B136 code (`/bin/grep -c B136 meta_prediction_optimizer_anti_overfit.py` = 0).
- **`git apply --check -v`: clean, all 9 files** (throwaway `git clone --shared` checked out at `73e0f5d` under
  `/tmp/s335a_apply.Suie`, outside this worktree; `$TMPDIR` was unset). `git apply` then succeeded and all 6
  code/test files are `cmp`-identical to the s324a worktree. Clone removed after.
- **Hub files**: the package touches **none** of the 16:54 hub list. Main did change four hub files since the base
  (`run_step3_full_scoring.sh`, `scripts_coordinator.py`, `agents/watcher_loop.py`, `utils/dataset_histories.py`,
  in `0129490`/`69d3542`), but the package does not touch them.
- **Full versus narrow**: **full proof.** Reasons: (a) `meta_prediction_optimizer_anti_overfit.py` is a Step 5
  shared path in `CLAUDE.md` (API-credit agents, full-proof list) on main; (b) the 16:54 selector that would allow a
  narrow proof for no-hub packages is not on main (`git ls-files | grep -i selector` finds only
  `models/model_selector.py`); (c) the owner ordered "full proof" for this round in so many words (06:44 `:806`,
  08:00 `:832`). One proof at a time (16:24 `:942`; 2026-12-13 "one proof at a time").

## 5. Suites the round must run

Package's own: `tests/test_b136_step5_all_families_failed.py`, `tests/test_b94_compare_failure_paths.py`,
`tests/test_b94_held_sidecar.py`, `tests/test_step5_old_vmap_guard.py`, `tests/test_watcher_b109_loopback.py`; the
mutant driver `docs/drafts/step5_b136_20261211/mutants_s324a.py` (plus the new mutants for the d2 changes); the
re-attack suites `tests/attack_s317a`, `tests/attack_s331a` (expect the s317a partial-fill records red by design and
the three s331a breaks to turn green once d2 builds 16:24 items 4 and 5).

Suites that name the changed module (`/bin/grep -rlE "meta_prediction_optimizer_anti_overfit|anti_overfit"
--include=*.py tests scripts` on 73e0f5d): `scripts/diagnostics/e2e_pipeline_caps.py`, `e2e_step5_check.py`,
`e2e_step5_ranker.py`, `e2e_step5_shim.py`, `e2e_walk_forward.py`, `e2e_walk_forward_selftest.py`;
`tests/bench_switch_mutants.py`, `ch14_wave1_mutants.py`, `ch14_wave2_mutants.py`,
`fixtures/loop_replay/loop_harness.py`, `s115_step5_tree.py`, `test_b94_compare_failure_paths.py`,
`test_b94_pair_restore.py`, `test_benching_switch.py`, `test_ch14_diag_land_defaults.py`, `test_ch14_diag_wave1.py`,
`test_ch14_diag_wave2.py`, `test_e2e_vote_harness.py`, `test_flag_model_binding.py`, `test_grading_code_gates.py`,
`test_grading_link.py`, `test_hash_policy_b1_b6.py`, `test_item4b_input_binding.py`, `test_item4c_history_binding.py`,
`test_item4_step2_reach.py`, `test_ll6_inference_bundle.py`, `test_ll8_attribution_cycle.py`,
`test_ll_feature_settings.py`, `test_r16_holdout_window.py`, `test_r19_score_carryover.py`,
`test_r22_catboost_final_fit_settings.py`, `test_r22_lightgbm_final_fit_settings.py`,
`test_r22_nn_final_fit_settings.py`, `test_registry_diaglevel.py`, `test_registry_ll_register.py`,
`test_s115_step5_split_seed.py`, `test_s115_study_reuse.py`, `test_selfplay_nn.py`, `test_step5_old_vmap_guard.py`,
`test_walk_forward_gate_apply.py`, `test_watcher_applied_record.py`, `test_watcher_b109_loopback.py`,
`test_watcher_loop_lane_a.py`, `test_why_report_runner.py`. Plus the B136 suite's own import of
`agents.watcher_agent` and `selfplay_orchestrator`.

As a full proof this is subsumed by "every test file and diagnostic suite" in both copies, with the core list
(`docs/PROOF_CORE_LIST.md`), the walk-forward self-tests (W, and G with `--g-workers 4`), the Chapter 14
land_defaults suites, and `tests/test_step23_auto_proof.py` in its own lane (READY_s324a §8).

Points to watch (by reading, not run):
- `tests/test_item4b_input_binding.py:413-430` and `tests/test_item4c_history_binding.py:208-226` (item4c changed
  on main in `69d3542`, after s324a's base) run the real Step 5 `main()` on survivors files from their own fixtures;
  neither file names `holdout_quality`. If those fixtures carry no target, or a non-numeric one after d2, the B136
  check exits 1 before their own refusal keywords. s324a/s331a did not run them on this base.
- `scripts/diagnostics/e2e_walk_forward.py` changed on main (`0129490`, U1b retrain try); its Step 5 targets go
  through `e2e_step5_shim.derive_target_file`, which writes a numeric top-level `holdout_quality` on every row
  (READY_s324a §8, by reading). A d2 "numeric" rule must accept what the shim writes.
- Pre-existing reds in both copies (READY_s324a §8): `test_registry_ll_register.py::test_ll_argv_behaviour`,
  `test_G61_default_sidecar_equals_main`. The proof rule of 2026-12-12 evening: no reruns of reds identical in both
  copies; each suite run the same way in both copies.

## 6. What the d2 round must build

1. **Start from `package_s324a.diff`** (sha256 `baea7657...87a`), which applies clean to `73e0f5d`.
2. **16:24 item 4a, NaN/Infinity = missing**: in `_b136_row_target` (`:210`) count a non-finite numeric target with
   the missing rows (exit 1), on both read paths. Question for the lead: on the ijson path the file is refused as
   "cannot be read as JSON" before any row is classed; decide whether that message is enough or whether the check
   should parse with a NaN-tolerant path so the message names the target and the count.
3. **16:24 item 4b, name both problems**: do not stop at the first bad-`features` row (`:232-234`, `:246-248`,
   `:257-259`); keep scanning, and when there are bad-`features` rows and lacking-target rows, one message names
   both (the row/type of the bad features and the field and count of the lacking target).
4. **16:24 item 5, non-number target exits 1**: a present target that is a string, `true`/`false` (note: Python
   `bool` is an `int` subclass; exclude it explicitly), list, or object exits 1. Accept `int`, `float` and ijson's
   `decimal.Decimal`. Decide whether it is counted as "missing" in the same message or named as its own part
   ("K not a number"); the ruling says only "exits 1".
5. **10:27 comment**: replace "owner call pending" at `:179-181` (and the READY/landing text) with the 10:27
   ruling; keep the constant.
6. **Tests and mutants**: new J-group cases for NaN, Infinity (json.load path and ijson path), strings, bools,
   lists, objects, and a mixed bad-features + lacking-target file; mutants that undo each; re-run attack_s331a
   (its three breaks should now pass; turn them into records).
7. **Short re-attack**, then the **full fresh-copy proof** on current main (one proof at a time).
8. **Landing record** (same commit): row B136 note naming s303a-s324a, s331a, the d2 round and every 2026-12-12
   ruling with its ruling-file line; A5 in the landing record (08:00); the 10:27 note added to strict-contract row
   A5 (`TODO_CONSOLIDATED.md:200`): "Step 5 refuses null targets; reconcile before strict Step 3 lands"; and,
   for the lead to decide, a line on ijson being unpinned (s331a A2).
