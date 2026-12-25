## Prior record

**Searches run** (task s814a, 2026-12-24, worktree HEAD `a2341e6`; record set = `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `docs/drafts/`, this folder left out):

- S1 `/bin/grep -rlE 'B196' <record set>`: 11 files. The to-do (row B196 `:516`); the B150 R2 Beta request and review (they name B196 as its own row); `docs/drafts/b119_landing_set_20261223/READY_b119_land.md` and `todo_edit.diff`; `docs/drafts/b150_landing_prep_20261222/` (READY, to-do edit, package); `docs/drafts/b137_landing_set_20261223/todo_edit.diff`; `docs/drafts/b129_round_a_land_20261224/todo_edit.diff`; `docs/drafts/k3_b189_landing_prep_20261222/NOTES_s531a.md`. Each names the row; none decides it.
- S2 `/bin/grep -rlE 'X-B196-HOLDOUT|ld196|l106a|lc196|l075a|s814a' <record set>`: nothing. **No request, review, ledger line or record of this thread is on main.**
- S3 `/bin/grep -rlE 'one validation row|empty final training|apply_compare_k_folds' <record set>`: the to-do and the B119, B137, B209 and round A landing folders (the switch as B119 landed it, off). Nothing names the new refusal or the new warning.
- S4 the documents Gemini R2's finding 1 (and R1's finding 1) names, each opened at its line on `a2341e6` (table below).
- S5 `scripts/owner_land.py:15-29`, `:84-87`, `:536-551` and `scripts/gate12_parity_gate.py:174-185`: which paths the script refuses.
- S6 every code place of "Limits" below, opened on a `git archive a2341e6` tree with the package applied.
- S7 the inputs (`~/s814a_inputs`, 18 files; `sha256sum -c --quiet SHA256SUMS_lead` exit 0).

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:516` (row B196) | Compare mode does not pass `--test-holdout` to its children; OPEN, HIGH; "built after B119 lands" (owner 2026-12-21 2:50 PM) |
| `docs/TODO_CONSOLIDATED.md:438` (row B119) | The switch `apply_compare_k_folds`, DONE `6f70b93`, "**The switch is off by default**"; "`--test-holdout` is still not passed: row B196" |
| `docs/TODO_CONSOLIDATED.md:455` (row B136) | Step 5 exits 3 when every family fails; the `[B136]` refusals before any family runs (exit 1), which the new upper-end refusal joins |
| `docs/TODO_CONSOLIDATED.md:864` (not placed) | "k_folds deeper clamp `max(3, n_train // 3000)` (the S124 guard is in; this is not)", REVIEW. **Not closed by this landing** |
| `docs/CHAPTER_6_AUDIT.md:164-189`, `:318` | B1 (`X_test` never scored), B2 (the folds WATCHER passes do not reach compare children), D17 (CLI table omits `--test-holdout`) |
| `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md:729-736`, `:985-986`, `:1257` | B2 in three places: the fold count does not reach the compare children |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:21`, `:63`, `:74` | `:21` track C (ML) names B119; `:63` WATCHER activation: "advance B35 (40), B119 (33) and B137 (39) through their existing queues"; `:74` "B109 critical path: round A/B, B119, B137, B35". B196 is not named there |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` (quoted in both requests) | The route: Codex-built code gets a Claude attack and a Gemini review, not Beta |
| `scripts/proof_main_reds.json:5-19` | `tests/test_registry_ll_register.py::test_ll_argv_behaviour` red on main |
| `CLAUDE.md:422-428`, `docs/PROOF_CORE_LIST.md` | The landing proof; "land_defaults runs only when Step 5 or the landing path changes" |
| Both Gemini requests, "Request" (in `exchange/to_gemini/`) | Owner's yes to the route, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"; (d) the owner's yes of 2026-12-24 9:48 AM to the switch on and 20 folds |

**Documents Gemini R2's finding 1 names, each opened by s814a on `a2341e6`**

| Gemini's cite | Opened at | What it holds | Cite |
|---|---|---|---|
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:21,63,74` | same | as in the table above | right |
| `docs/TODO_CONSOLIDATED.md:455` | same | row B136 | right |
| `docs/TODO_CONSOLIDATED.md:864` | same | the open S124 deeper clamp row | right |
| `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md:726` | `:722-736` | the "Corrected 2026-11-11" block; B2 starts at `:729` | right (block start) |
| `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md:985,1257` | same | B2 in the §7.2 note and in table 14.1 | right |
| `docs/TODO_CONSOLIDATED.md:438,516`, `agents/watcher_agent.py:5643-5650` | same | rows B119, B196; the Step 5 timeout of 360 minutes | right |

R1's finding 1 adds `docs/CHAPTER_6_AUDIT.md:165-189,318`, `scripts/proof_main_reds.json:5-19`, `CLAUDE.md:425` and `docs/PROOF_CORE_LIST.md`: opened, in the first table.

**Labels**

| Item | Label |
|---|---|
| Compare mode passes the requested share and records it | ALREADY RECORDED (row B196, to do) |
| The switch `apply_compare_k_folds` on, `k_folds` 20 | CHANGES A RULING (row B119: "off by default"); the owner's yes of 2026-12-24 9:48 AM is quoted in both requests, (d) |
| The upper-end refusal and the one-row-fold warning | ALREADY RECORDED (Gemini R1 Q3, Q4; READY_ld196); NEW to the master list (by `todo_edit.diff`) |
| l066a G1-G8, N1-N4; l075a D1, D2, M1-M6; l106a A1-A3, T1, T2; Gemini R1 Q3-Q6 and findings 1-7; Gemini R2 findings 1-4 | ALREADY RECORDED each in its source; NEW to the repository with this landing |
| The texts that become untrue (to-do rows B119 and B196; Chapter 6 B2 in three places) | ALREADY RECORDED (l066a N3, l075a M6, l106a M6); edited by this set |
| `docs/CHAPTER_6_AUDIT.md:179` (B2 heading, a dated audit) also stops holding for WATCHER runs | NEW; not edited (an audit of its date), stated below |
| Anything else that changes a ruling | none |

**Not searched:** the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, `logs/` (the owner's words are quoted from both requests and from this job's brief, not read in the ruling file), project files outside the repository, the builder's `/tmp/ld196.wYM7Al` and l106a's `/tmp/l106a.D6sBKK` (removed or not given), `ATTACK_l066a.md`, `READY_lb196.md`, `package_lc196.diff` and `delta_since_r1.diff` (not given). Two searches were refused by the permission check and not retried (`REPORT_s814a.md`, "Refused").

## What lands

**Base: `a2341e6004914333243b09fef00fc235d71d78e9`** (main, the X-M1-ITEM6 R1 exchange). Proof and scratch folders: none left (s814a's tree `/tmp/s814a_tree.*` and scratch `/tmp/s814a_scr`, `/tmp/s814a_scripts` are removed at the end of the job).

**Row B196** (with row B119's switch), six files, the package as built by cx-ld196:

| Changed file | sha256 after the package | Lines | READY_ld196 |
|---|---|---:|---|
| `agent_manifests/reinforcement.json` | `10f5159baadc2f0b7b910be80014d44cd78c8ab64a31ea5bf8942894b811316e` | 213 | same |
| `meta_prediction_optimizer_anti_overfit.py` | `be2d2490cf4e1b05ba2621ee038aa1f5daea1fd86b9549a107d5bcb7f444234a` | 5278 | same |
| `tests/test_b136_step5_all_families_failed.py` | `d9c702a701ab0b86d0ce3239fa6207e7f6597a102c8fdd697f4a537ba04f7fdb` | 1292 | same |
| `tests/test_b35_step2_pin_default.py` | `58150a980b93e4a5e4c28e4dbc5f274faa6e302b325302488979e2b5d97d270c` | 489 | same |
| `tests/test_step5_old_vmap_guard.py` | `a3f3e5ec27d497d6cfd34f94cf75b7a07a9e7963a7d76c3cbd7ddbfa8466fca3` | 1324 | same |
| `tests/test_b196_compare_test_holdout.py` (new) | `d33065dc6a091a62b495da7c0da102c6d268e12f890c2c69981103d35451c7f9` | 440 | same |

`package_b196_land.diff` is `package_ld196.diff` byte for byte (sha256 `7a90a8a5…d49131b`, 15 hunks). On a `git archive a2341e6` tree after `git init`, `git apply --check -v` and `git apply -v` pass for all six paths with no offset and no fuzz, and the six files then hash as above, 6 of 6 equal to READY_ld196's list. The "before" hashes on `a2341e6` equal the R2 request's "before" column. None of the six files changed between the build base `ebb6f68` and `a2341e6` (9 commits; `git diff --stat ebb6f68 HEAD --` the six paths is empty). The bytes built (cx-ld196), read (l106a) and reviewed (Gemini R2, on `cbe9799` with the package) are the bytes that land.

**One hand commit, with the exchange inside it** (29 paths, `landing_paths.txt`): the package, the to-do, Chapter 6, the Gemini ledger's two lines, both requests and both reviews, four records under the two folders the requests name, and this folder's top level (with `PROOF_RECORD.md`, added by the finisher). `scripts/owner_land.py` refuses one: `agent_manifests/reinforcement.json` (`HAND_LANDED_DIRS`, `:87`; `check_governed`, `:547-550`). The other 28 must not land apart from it, so the whole set is one commit by the owner's hand: `HAND_LANDING_b196.md`, in the form of round A's record on main (`docs/drafts/b129_round_a_land_20261224/HAND_LANDING.md`).

## Who built, attacked, read and reviewed it, all rounds

- **Built:** Codex. The first package (`READY_lb196`, `package_b196_land.diff`; not given to s814a), then fix round 1 cx-lc196 (base `496fa25`) and fix round 2 cx-ld196 (base `ebb6f68`), which added the upper-end refusal and the warning after Gemini R1. `BUILT: yes`.
- **Attacked:** Claude agents l066a (on the first package: BREAK 0, GAP 8, NIT 4, as READY_lc196 cites it), l075a (on cx-lc196, base `36c0a3b`: BREAK 0, GAP 2, NIT 6).
- **Read:** Claude agent l106a (on cx-ld196, base `8b4c015`, fix round 2 of 2): BREAK 0, GAP 3, NIT 5. 28 of 32 planted faults caught.
- **Reviewed:** Gemini in Beta's place. X-B196-HOLDOUT R1, 2026-12-24 14:13 PST, on `e221909` with cx-lc196: Q1, Q2 NO OBJECTION; Q3, Q5 SUGGESTION; **Q4 OBJECTION, LIVE**; Q6 NEEDS EVIDENCE; seven findings. X-B196-HOLDOUT R2, 2026-12-24 16:40 PST, on `cbe9799` with cx-ld196: **Q1 to Q4 NO OBJECTION**; four findings. Not binding; it holds nothing. Owner approval quoted in both requests: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list". Both requests say the advisor, not the owner, named row B196 for this route ((b)).
- **Tests:** 26 passed in the new file by the builder and by l106a, on `ebb6f68` and `8b4c015` with the package. **Nobody has run a test on `a2341e6`.** The landing proof (`PROOF_LIST_b196.md`) is the first run on this base.

## What it does, in five sentences

1. When `--test-holdout` is not the default 0.2, compare mode now hands that share to every family child, so each child holds back the share asked for instead of 0.2 (`meta_prediction_optimizer_anti_overfit.py:4984`, `:5069`, `:959-960`).
2. The share passed is written into the compare summary and into each child's sidecar (`:921-922`, `:5189-5190`); with 0.2, given or not, nothing is added and the default command is unchanged.
3. Before any family starts, Step 5 refuses with exit 1 a share that leaves an empty final training or validation split, as it already refused one that leaves an empty test split (`:600-611`; the CLI refusal `:5024-5036`).
4. Once per family run, before the trials, it logs one warning when some cross-validation folds will hold one validation row, because each such fold scores 0 (`:2891-2898`); scores, studies and files do not change.
5. The switch `apply_compare_k_folds` goes from false to true at both places in WATCHER's manifest (`agent_manifests/reinforcement.json:125`, `:198`), so a WATCHER Step 5 run passes its `k_folds` of 20 to every compare child.

## What is ON with this landing and what is off

**ON.** The owner said yes on 2026-12-24 9:48 AM to `apply_compare_k_folds` on, `k_folds` 20 for all four families, with this landing.

The places in the manifest that carry it (`agent_manifests/reinforcement.json` after the package):

| Line | Holds |
|---|---|
| `:116-122` | `parameter_bounds.k_folds`, `"min": 3`, `"max": 20`, `"default": 20` (unchanged by the package) |
| `:123-127` | `parameter_bounds.apply_compare_k_folds`, `"type": "bool"`, `"default": true` (was false) |
| `:190` | `default_params.compare_models: true` (unchanged) |
| `:191` | `default_params.trials: 20` (unchanged) |
| `:197` | `default_params.k_folds: 20` (unchanged) |
| `:198` | `default_params.apply_compare_k_folds: true` (was false) |

What a WATCHER run does differently from main because of it, by file and line (read on the tree with the package):

1. WATCHER merges `default_params` into the step's parameters (`agents/watcher_agent.py:2740-2754`) and keeps `k_folds` 20 inside its bounds 3 to 20 (`:2801-2829`).
2. A `true` boolean becomes the bare flag (`agents/watcher_agent.py:3245-3248`), so Step 5's command now carries `--apply-compare-k-folds` next to `--k-folds 20`; main's command does not carry the flag. The command is logged as `EXEC CMD` (`:3306`).
3. The parent reads the switch (`meta_prediction_optimizer_anti_overfit.py:897-902`) and each of the four compare children gets `--k-folds 20` (`:949-950`); on main each child gets no `--k-folds` and uses the default 5 (`:4829`). Each child therefore runs 20 folds per trial instead of 5, 20 trials each (`reinforcement.json:191`).
4. The fold count is part of each family's study identity (`cv_folds`, `:3078`), so the first 20-fold run opens a new Optuna study next to an existing 5-fold one (l066a G4; l106a: three studies for 5, 20, 20 folds).
5. The share: WATCHER's command carries no `--test-holdout`, so the parser gives 0.2 (`:4833`), `compare_test_holdout` is `None` (`:4984`), and nothing about the share changes for a WATCHER run. With at least 50 rows (`agents/watcher_agent.py:271`) the new refusal never fires at 0.2 (l106a section 4: none of 50 to 399, 1,000, 5,000, 20,000 rows), and with at least 40 train+val rows at 20 folds the warning does not fire (40 is not below 2 × 20; `:2894`).
6. The run is bounded by Step 5's timeout of 360 minutes when WATCHER is started by its own main (`agents/watcher_agent.py:5650`), and by the default 120 minutes (`:454`, `:458-462`) when `agents/watcher_dispatch.py:971` makes the config.

**Off, and unchanged by this landing.** A direct command line keeps the switch off (`meta_prediction_optimizer_anti_overfit.py:4831`, `store_true`; the registry's `default=False`, `agents/registry/parameter_registry.py:386`). The walk-forward gate's apply switch stays off (`configs/walk_forward_gate.json`, not touched). No other manifest value changes (`tests/test_b35_step2_pin_default.py:425-456` pins the rest byte for byte).

## Limits, one sentence each (each code place opened on the tree with the package)

| # | Limit | Code place | Reads so? |
|---|---|---|---|
| 1 | **G8 (l066a, carried in R1):** the run time of 20 folds on real rows is not measured by anyone; l106a's WATCHER options on 50 made-up rows with 2 trials took 190 s, which says nothing about real rows at 20 trials | `agents/watcher_agent.py:5650` (360 min), `:454` (120 min default), `agents/watcher_dispatch.py:971` (`WatcherConfig(use_llm=False)`, no override) | Yes |
| 2 | **The new warning can also appear without the new option:** a direct run with the default 5 folds, more than one trial and fewer than 10 train+val rows (11 survivor rows or fewer at 0.2) now prints it, where main prints nothing; scores and files are unchanged (l106a A3) | `meta_prediction_optimizer_anti_overfit.py:2894` (`train_rows < 2 * effective_folds`), `:3102` (folds clamped to `[2, rows]`), `:4829` (default 5) | Yes |
| 3 | **l106a A1:** no test sees the warning count all rows instead of the train+val rows (fault W5 passes all 26 tests), because the test sets the two equal | `tests/test_b196_compare_test_holdout.py:377`; code `:2892` right | Yes |
| 4 | **l106a A2:** no test reads the numbers in the new refusal's middle (fault U7 passes) | test `:360-364` (start and end of the line only); code `:607-610` right | Yes |
| 5 | **l106a T1:** the warning says "some folds" also when every fold has one validation row (17 rows, 17 folds) | `:2896-2897` | Yes |
| 6 | **l106a T2:** READY_ld196's line numbers hold on its own base only; on `a2341e6` `watcher_dispatch.py:929` is `:971`, `watcher_agent.py:5372` is `:5650`, `TODO_CONSOLIDATED.md:502,424` are `:516,438` | as named | Yes |
| 7 | **Gemini R2 finding 2:** no test runs a real trainer on a fold of one row; the warning test's own trainer stub returns 0.0 for one row, so a change of the production `else 0.0` would pass all tests | test stub `tests/test_b196_compare_test_holdout.py:391-404` (`:394` the `else 0.0`); production `meta_prediction_optimizer_anti_overfit.py:1977`, `:2026`, `:2071`, `:2142`; `train_single_trial.py:289`, `:386`, `:467`, `:815` | Yes. l106a ran all four real families on one-row folds and saw 0 (section 3); no test holds it |
| 8 | **Gemini R2 finding 3:** with one row left for training (5 survivor rows or fewer, which the refusal leaves to the fit-failure path), the warning is printed just before `KFold` fails; WATCHER asks for at least 50 rows, so a WATCHER run does not reach it | `:190-197` (`_b136_split_can_work` false at 5 rows or fewer), `:600` (refusal skipped), `:3102` (`max(2, …)` gives 2), `:2894` (1 < 4 warns), `:3410` (`KFold(n_splits=2)` on one row fails); `agents/watcher_agent.py:268-271` (50) | Yes. The `KFold` failure is main's; only the line before it is new |
| 9 | **Gemini R2 finding 4:** the allowed edge shares (10 rows at 0.1, the smallest allowed share; 10 rows just below 0.6, which leaves the fewest allowed train+val rows, five) are tested only up to the start of a family, so the final split of 4 and 1 rows and the child's split are not run by a test | test `:323-324`, `:344-353` (`start_family` raises `FitBoundary`); final splits `:2941-2945`, `:4384-4388` | Yes. l106a ran "single xgboost, 10 rows, just below 0.6": exit 0, trained (section 2); no test holds it |
| 10 | **l066a G4:** repeated 20-fold runs after a 5-fold study keep opening new studies; the 5-fold study keeps the base name | `:3078` (`cv_folds` in the fit identity), `:3139` (`_s115_open_study`) | Yes (by reading; l106a measured three studies) |
| 11 | **l066a G3, as now warned:** one-row folds still score 0; the warning tells it, it does not change it; the deeper fold clamp is row S124 (`docs/TODO_CONSOLIDATED.md:864`), not closed here | `:3102`; R² places of limit 7 | Yes |
| 12 | **l066a N1:** a `--test-holdout 0.2` typed by hand leaves the same record as none given; the count is in `step5_split.n_test` | `:4984` (`!= parser.get_default`) | Yes |
| 13 | **l066a N4:** the registry still says `default=False` for the switch; that is the direct command line's default, the manifest is WATCHER's | `agents/registry/parameter_registry.py:381-386` | Yes |
| 14 | **l075a D2:** `tests/test_registry_ll_register.py` reads the manifest from `HEAD` and is red on main already; in a proof on uncommitted files it shows main's manifest, not this one | `scripts/proof_main_reds.json:5-19` | Yes (record read) |
| 15 | **l075a M1, M3, M4 (unchanged):** faults P10 (an old script accepting unknown options, switch left in), K9 (the switch line moved inside `default_params`) and C3 (a single run writing the share under another name) pass every test | l106a section 1 | Not opened (faults only in l075a/l106a's harness) |
| 16 | **l075a M2:** with the switch missing or doubled the B136 test turns red as "not enough values to unpack", not its own message, because WATCHER swallows the assertion | `tests/test_b136_step5_all_families_failed.py:1216-1220`; `agents/watcher_agent.py` catches it in `run_step` | Yes for the test lines |
| 17 | **Gemini R1 finding 5 / l106a:** a WATCHER started through `agents/watcher_dispatch.py` gives Step 5 120 minutes, not 360 | `agents/watcher_dispatch.py:971`, `agents/watcher_agent.py:454` | Yes |
| 18 | A compare run shows the warning up to four times, once from each child that has one-row folds | `:2891-2898` (once per family optimizer run) | Yes |
| 19 | `docs/CHAPTER_6_AUDIT.md:179` (B2 heading, "The `k_folds` WATCHER passes never reaches compare-models training") stops holding for WATCHER runs; it is a dated audit and is not edited here | as named | Yes |
| 20 | `tests/test_ch14_diag_land_defaults.py` (both parts), required when Step 5 changes, has not been run by anyone on this package | `CLAUDE.md:428`; `PROOF_LIST_b196.md` | Yes (no record names a run) |

## Gemini R1 and R2: each finding, what became of it

| Round, finding | What it says | What became of it | Round | Test |
|---|---|---|---|---|
| R1 Q1, Q2 | Every family uses the same holdout; default command unchanged | no objection | — | `test_every_family_splits_and_records_requested_fraction`, `test_default_command_and_files` |
| R1 Q3 / F3 | 20–39 train+val rows give silent one-row folds at 20 folds; runtime | **fixed** as a warning (scores still 0): limits 2, 11; runtime limit 1 | cx-ld196 | `test_single_row_fold_warning` |
| R1 Q4 / F2 (LIVE) | A share that leaves 0–4 train+val rows starts all four families | **fixed**: refusal before any family | cx-ld196 | `test_holdout_cut_before_any_family`, `test_invalid_parent_never_starts_child` |
| R1 Q5 Defect 1 (= l075a D1) | Child record below 0.2 untested | **fixed** | cx-ld196 | `test_requested_fraction_below_default` (`:287-293`) |
| R1 Q5 Defect 2 / F4 | Empty-loop vacuity | **fixed** | cx-ld196 | `test_precise_fraction_and_study_identity` (`:159-160`) |
| R1 Q5 minor (= l075a M2) | B136 test's message when the switch is missing | **limit** 16 | — | — |
| R1 Q6 / F6 | Landing proof, `land_defaults` not run | **outside** the package: `PROOF_LIST_b196.md`; limit 20 | — | the proof |
| R1 F1 | Prior record missed documents | answered in R2's request; R2 F1 again: **answered in this READY's prior record** | — | — |
| R1 F5 | `watcher_dispatch.py` keeps the 120-minute default | **limit** 17 (outside the package's files) | — | — |
| R1 F7 | `todo_landing_check` C1 needs a to-do change | **fixed by this set** (`todo_edit.diff`) | s814a | `scripts/todo_landing_check.py` |
| R2 Q1-Q4 | Upper end, warning, two strengthened tests, off | no objection | — | as R1 |
| R2 F1 | Prior record omissions | **answered** above, each opened at its line | s814a | — |
| R2 F2 | No real trainer on a one-row fold | **limit** 7 | — | — |
| R2 F3 | Warning before `KFold` fails at one training row | **limit** 8 | — | — |
| R2 F4 | Smallest allowed share tested only to a family's start | **limit** 9 | — | — |

No line of the package changes for any of them. The same table, with l066a, l075a and l106a, is `exchange/FINDINGS_TABLE.md`.

## Landing order and what to check first

Landings named to come first: items 9, 50, 25 part b, 24, 54, 27 and 6. Before this one lands, on the main of that moment (`M`), run the checks of `REPORT_s814a.md`, point 8. In short: the six package files and the code files the limits cite (`git diff --stat a2341e6 M -- …`); the to-do's top line (always moves: redo by hand); Chapter 6; the Gemini ledger's last line (item 25 part b adds two lines; the two B196 lines then go after them, words unchanged); paths already taken; and the proof list's search run again on `M`.

## Records not on main

The R1 request names `package_lc196.diff` in `docs/drafts/b196_gemini_r1_20261224/`, and the R2 request names `delta_since_r1.diff` (sha256 `fe518c7c…`) and `package_ld196.diff` in `docs/drafts/b196_gemini_r2_20261224/`. Of these only `package_ld196.diff` lands, as `package_b196_land.diff` in this folder; `package_lc196.diff` and `delta_since_r1.diff` were not given to s814a, so those cites do not resolve on main. The builder's `delta_since_lc196.diff` (`282cf965…`, the same added and removed lines as `delta_since_r1.diff` by the R2 request) was given and is not landed. R2's records folder holds the R1 request and review in Gemini's copy; on main they are under `docs/exchange/`. `ATTACK_l066a.md` and `READY_lb196.md` (the first round) were not given.

## READY

The package is ready to land on `a2341e6`, with the switch on and 20 folds on the owner's words above, after the targeted proof in `PROOF_LIST_b196.md` (not run here). One hand commit: the package, the to-do, Chapter 6, the X-B196-HOLDOUT R1 and R2 requests, reviews and ledger lines, four records and this folder; paths in `landing_paths.txt`; `scripts/owner_land.py` refuses `agent_manifests/reinforcement.json`, so all 29 go by the owner's hand (`HAND_LANDING_b196.md`). Base: `a2341e6004914333243b09fef00fc235d71d78e9`. Proof and scratch folders: none.

Nothing here measures hit rate.
