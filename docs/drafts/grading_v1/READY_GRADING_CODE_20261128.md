# READY · Grading link code (Step 6 seals the pool, Chapter 13 grades it) + W2 · 2026-11-28

Team Alpha task agent s11a (CODE). Worktree `/mnt/scratch/tfm_worktrees/sub/20261128-165838-s11a_gradecode`
at main `fcd2aeb`. **Nothing committed, nothing pushed, nothing launched.** No GPU
(`CUDA_VISIBLE_DEVICES=""` on every run), no rigs, no WATCHER, no relay. Main tree read only (its
`git status` shows only the lead's exchange files, not mine). Synthetic draws only; no real draw
value was read or printed. No `.py` left under `data/` (the suite output dir was removed).

## Prior record

### Searches run

1. The plan's prior record, read in full and taken over as it stands:
   `/home/michael/tfm_worktrees/sub/20261128-163255-s10b_grading/docs/drafts/grading_v1/PLAN_GRADING_LINK_W2_20261128.md`
   "Prior record" (its searches 1-8 cover the catalog, `TB_RULING_*`, `TB_RULING_REQUEST_*`,
   `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, TODO, BACKLOG, LEADS, `docs/exchange/`).
2. New names this build adds, over the same scope (this worktree = main `fcd2aeb`):
   `/bin/grep -rlnE 'pool_contract|sealed_pools|pool-source|pool_source|survivor-source|survivor_source|seal-pool-ledger|pool_grades' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
   Two hits, both read: `docs/CHAPTER_10_AUTONOMOUS_AGENT_FRAMEWORK_v2.md:845` and
   `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md:892,1243` use `survivor_source` as a sidecar
   `data_context` field. Keyword collision, not this subject.
3. Owner records (main tree): `logs/e2e_session/OWNER_RULING_grading_link_20261128.txt` (W2 now,
   earliest pool counts), `OWNER_RULING_architecture_reference_20261128.txt`,
   `OWNER_RULING_W2_step6_survivor_source_20261127.txt`. Beta
   `docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md` Q3 (`:58-64`).
4. Code read before patching: `prediction_generator.py`, `chapter_13_diagnostics.py`,
   `chapter_13_orchestrator.py`, `scripts/diagnostics/e2e_grader.py:160-640`,
   `scripts/diagnostics/e2e_vote_harness.py:100-140,145-168,205-330,490-560,757-836`,
   `holdout_quality.py:26-52`, `miner/dataset_authority.py:70-100,194-260,370-470`,
   `docs/drafts/step2_wiring_v1/BRIEF_STAGE1_STAGE2.md:237-261` (S2.7).

### Records that decide this subject

As in the plan's table (WP-2/WP-3, Stage A report, Ch13 audit B1/B2, Ch7 audit B1, S2.7, grader,
H6), plus the two owner rulings of 2026-11-28 16:55-16:58 (W2 inside this link; earliest sealed
pool graded, later ones superseded).

### Labels

| Item | Label |
|---|---|
| Shared pool schema `tfm.e2e.pool.v1` + identity fields | ALREADY RECORDED (plan §3.1) — built |
| One grade function, the plan's states | ALREADY RECORDED (plan §3.2) — built |
| Earliest sealed record graded, later SUPERSEDED | ALREADY RECORDED (owner ruling 2026-11-28 (2)) — built |
| W2 `--survivor-source scored` in this link | ALREADY RECORDED (owner ruling 2026-11-28 (1); S2.7) — built |
| Chapter 13 `--pool-source legacy\|sealed` | ALREADY RECORDED (plan §3.3) — built |
| `grade_record` keyword `mode="live"\|"replay"` | NEW (deviation 1 below) |
| Chapter 13 diagnostics CLI also takes `--pool-source` | NEW (deviation 2) |
| `run_cycle` default for an orchestrator built without `__init__` | NEW (found by `test_ll6_inference_bundle.py`, fixed) |
| The new switches are not in `agents/registry/parameter_registry.py` nor the manifest | NEW as a status (owner by hand, as the plan says for the manifest) |

### Not searched

The host outside the two named trees, ser8 archives, the private repository, project files not in
the repository, rigs.

## Deviations from the plan (said first)

1. **`grade_record(record, grading_rows, grading_identity, producer_rows, *, mode="live")`.** The
   plan's four positional arguments are kept. The keyword `mode` is added: `"replay"` grades H6
   records (no `record_sha256`/`generated_at_utc`) on one fixed dataset and skips the frozen check,
   so the parity test against `e2e_grader` can use one function. Default `"live"` is the plan.
2. **`chapter_13_diagnostics.py` main also gets `--pool-source`** (plus `--dataset-pointer`,
   `--sealed-ledger`, `--pool-grades`, `--sealed-arm`, `--producer-dataset-dir`). The plan named only
   the orchestrator. Both default to `legacy`.
3. **"Earliest" = first line of the append-only ledger**, not the smallest `generated_at_utc`. An
   earliest record that is itself an `ERROR_*` is not replaced by a better later one (no picking).
4. **`ERROR_NOT_FROZEN` rule as built:** `generated_at_utc >= published_utc` of the grading version.
   This is exact when the grading version is the producer's direct successor
   (`predecessor_sha256 == record.dataset_sha256`, grade carries `frozen_check: "exact"`), and a
   bound otherwise (`"bound"`). A grading version with no usable `published_utc` gives
   `ERROR_NOT_FROZEN` (fail closed).
5. **Test file names.** The plan listed `tests/test_pool_contract.py`, `test_step6_sealed_pool.py`,
   `test_ch13_sealed_grading.py`. Per the lead's split, the test agent writes
   `tests/test_grading_link.py`. I added my own code-side gates in `tests/test_grading_code_gates.py`
   so the build is proven by its author too; it is not a replacement for the independent file.
6. **Grading-version faults are `ERROR_STALE`, not final** (duplicate key, bad row, outcome not an
   int in [0, 999]): a later, fixed version grades the record again.

## What was built

### `pool_contract.py` (new, 672 lines)

- Schema `SCHEMA_POOL = "tfm.e2e.pool.v1"` and grade schema `tfm.e2e.pool_grade.v1`
  (`pool_contract.py:49-50`). States and sets: `STATES`, `IN_HIT_RATE` (GRADED_* only),
  `FINAL_STATES` (`:66-73`).
- Hit rule repeated from the grader: `validate_pool_values`, `grade_draw`, `pool_sha256`,
  `canonical_json` (same forms as `e2e_grader.py:240-300`); parity gate U6 checks them.
- `build_pool_record(...)` (`:191`): one record per k, `data_cutoff_index = target.combined_index =
  len(history)`, `record_sha256` over the canonical JSON without itself, `config_id` = sha256 of
  the settings block. `append_records` (`:241`): open-append, one write, flush, fsync.
- `grade_record(...)` (`:508`), order of tests: MALFORMED (shape, identity fields, record and pool
  sha, cutoff ≤ target) → VALUE (int in [0, 999], bools refused, empty non-abstain pool) → STALE
  (producer not found; producer `rows[:cutoff]` not inside the grading version key for key and value
  for value; producer history held the target) → ABSTAINED → PENDING (target key not yet in the
  grading version) → NOT_FROZEN → GRADED_HIT / GRADED_MISS. Lookup by `(date, session)`
  (`:479`), never by index.
- `grade_ledger(...)` (`:526`): earliest rule (`:555`), `ERROR_MISSING` per arm for each due target.
- `grade_sealed_ledger(...)` (`:618`): Chapter 13 driver. Grades every line with no final grade
  yet; appends new grades to the grade file; key = (ledger line, line sha256, grading dataset
  sha256), so the same version twice adds nothing. Grade lines carry `membership_hit`, never the
  outcome value.
- `find_dataset_by_sha256`: the producer file is found by hashing candidates in the pointer's
  directory (pointer-named names first); a name match alone is never trusted.

### `prediction_generator.py` (Step 6), all off by default

- W2: `PredictionConfig.survivor_source = 'intersection'` (`:137`), read by `from_json`, shown by
  `to_dict` only when not the default. `--survivor-source intersection|scored`,
  `--survivors-scored PATH`. `scored`: `_load_scored_rows` (`:1088`) needs dict rows with an int
  `seed` and a `features` dict; no intersection, `method: 'scored_rows'` (`:692`); skip from
  `holdout_quality.get_survivor_skip(features)` (`:616`); `metadata.survivor_source` only when
  scored.
- The ranked pool is kept on the generator (`self._last_pool`, `:964`), reset at the start of each
  `generate_predictions`. No signature changed (H6 checks them, `e2e_vote_harness.py:149-158`).
- Sealing: `--seal-pool-ledger PATH`, `--target-date`, `--target-session`, `--seal-k K...`
  (default `[pool_size]`, each in [1, pool_size]). Argument faults stop at parse (exit 2). History
  rows without date/session, or a target already in the history: `EXIT_SEAL_REFUSED = 5`
  (`:263`, `:1361-1369`) before any work. Records are written after the canonical file
  (`:1403`): pool = first k votes; signal-gate skip → `abstain_reason "signal_gate"` (exit stays 3);
  empty pool → `"empty_pool"`; NN refusal → no record (exit 4). Extra keys: `pool_seeds`,
  `pool_skips`, `model_type`, `method`, `abstain_detail` (the grader ignores extra keys,
  `e2e_grader.py:446-466`). `dataset_version_id` is set only when the history file has a
  pointer-version name. A seal failure returns 5.

### `chapter_13_diagnostics.py` and `chapter_13_orchestrator.py`

- `POOL_SOURCES`, default paths (`chapter_13_diagnostics.py:68-71`). `load_sealed_grading`
  (`:180`): grading version = `resolve_pointer(dataset_pointer)`; due draw = latest draw of that
  version in real time (midday before evening); grades via `grade_sealed_ledger`; returns the graded
  pool (legacy item shape) only for GRADED_*, else `[]`.
- `generate_diagnostics(..., pool_source="legacy", ...)` (`:853`). In `sealed`,
  `prediction_validation` gains `grade_state`, `membership_hit`, `k_distinct`, `baseline_p`
  (`:930`) beside the unchanged legacy fields; the result gains a `sealed_grading` block (`:1006`).
- `compute_pipeline_health` (`:630`): with a `grade_state`, GRADED_MISS +1, GRADED_HIT reset,
  every other state unchanged. Without one (legacy), the old rule.
- Orchestrator: `pool_source='legacy'`, `dataset_pointer` in `__init__` (`:135-143`); legacy passes
  no argument to `generate_diagnostics` (`:316`, with a `getattr` default for objects built without
  `__init__`); `--pool-source`, `--dataset-pointer` (`:1098`).

## Proof (CPU, synthetic)

`tests/test_grading_code_gates.py --out logs/grading_code_gates/run4` → exit 0,
"ALL PASS, ALL MUTANTS KILLED" (`logs/grading_code_gates/run4.log`).

| Gate | What it proves | Mutant it kills |
|---|---|---|
| U1 | every single-record state, `frozen_check: exact` | stale check skipped; frozen check skipped; pending graded as miss; record sha not checked |
| U2 | index-shift case (evening sorts before stored midday) grades GRADED_HIT at the shifted row | lookup by row index |
| U3 | distinct-k, `000` valid, baseline k_distinct/1000 | raw k baseline |
| U4 | earliest graded, later SUPERSEDED; ERROR_MISSING for a due target | latest graded; no missing check |
| U5 | grading twice adds nothing; ledger not rewritten | no idempotence |
| U6 | parity with `e2e_grader.validate_pool_values` / `grade_draw` / `pool_sha256`, 300 fixtures + 5 bad values | bool accepted |
| U7 | 2,000 uniform pools within 4 SE of Σk/1000; known count exact (100 of 200) | hit on a near value |
| C1 | `consecutive_misses` rule, legacy rule unchanged | non-graded states count as misses |
| S1 | Step 6 defaults: canonical file equals HEAD's (time stamps removed); no ledger | — (byte-identity gate; baseline = `git show HEAD:prediction_generator.py`) |
| S2 | scored + seal, `--seal-k 5 20`: two lines, record sha, target, dataset sha, Step 3 skip per seed, k=20 pool = canonical predictions, k=5 = prefix, `method scored_rows` | scored rows use the default skip |
| S3 | target already in history → exit 5, nothing appended | — |
| S4 | Step 6 seals two targets on a pointer-named v1; Chapter 13 `sealed` on v2 (pointer, predecessor = v1): 2 grades GRADED_*, `frozen_check exact`, second run adds nothing, due = evening (latest in time), new fields beside legacy | — |
| S5 | Chapter 13 legacy default equals HEAD's output on the same inputs | — |

Ad hoc (not in the gate file): a sidecar with `prediction_allowed: false` gives exit 3 and one
abstain record (`signal_gate`, detail `degenerate`, sha verifies); `[3]` as scored survivors is
refused naming row 0; `--target-date` without `--seal-pool-ledger` and `2020-02-30` stop at parse.
S1, S3, S4, S5 have no mutant of their own (S1/S5 are byte-identity checks against HEAD). That is a
gap in my table; the test agent's file is the place to close it.

### Existing suites touched by the three files (sequential, `logs/suites/`)

| Suite | Result |
|---|---|
| `test_1b_step6_nn_refusal.py` | 8/8 gates, 9/9 mutants, PASS |
| `test_ll6_inference_bundle.py` | **first run FAIL** (`run_cycle` used `self._diag_kwargs` on an object built by `object.__new__`, `tests/test_ll6_inference_bundle.py:739`); fixed with a `getattr` default; rerun 14/14 gates, 13/13 mutants (`ll6_r2.log`) |
| `test_ll_feature_settings.py` | 51/51, 15/15 |
| `test_ll7_signed_attribution.py` | 16/16, 10/10, PASS (started before the `getattr` fix) |
| `test_ll8_attribution_cycle.py` | 30/30, 23/23, PASS |
| `test_e2e_vote_ll5.py` | 3/3, 3/3 |
| `test_e2e_vote_ordering.py` | 6/6, 3/3 |
| `test_e2e_vote_harness.py` | 15/15, 17/17 |

Not run: `test_selfplay_nn.py` (gate-by-gate runner; its Step 6 gates run the tree's
`prediction_generator.py`, UNVERIFIED against this change), `test_step1_screen.py`,
`test_registry_ll_register.py` (reads `HEAD` code, not the working tree). The full list is the
lead's fresh-copy proof (CLAUDE.md).

## Limits and open items (facts, no verdict)

- The due draw is only the latest draw of the grading version. When many back draws are released at
  once, every sealed record is graded, but ERROR_MISSING is checked for the latest draw only.
- The frozen check compares seal time with publication time. Under the owner's release rule
  (option C, `OWNER_RULING_next_work_20261126.txt:16-17`) a draw is withheld until graded, so a seal
  made after the draw but before its publication counts. This is the rule as ruled, stated so it is
  seen.
- `--seal-k` default is `pool_size`. With the config default `k = 10`, `pool_size = 20`, the sealed
  pool has 20 votes while the canonical file has 10. The manifest uses 20/20
  (`agent_manifests/prediction.json:176-183`, per the plan).
- Chapter 13 `sealed` still prints the due draw as legacy does (`generate_diagnostics` print). An
  agent must not run it on real data past 2026-02-26 midday.
- Not built (as the plan says): S2.5 `feature_contract` and S1.5 `step2_config_digest` checks under
  `scored` (item 4); the grader's `--record-dataset-rule later_version`; how WATCHER fills
  `--target-date/--target-session` (item 6); manifest lines and parameter-registry entries for the
  new switches (owner by hand). Recommend `scored` with `--schema-check fail` (LL-1).
- Next: an attack agent that did not write this code, then one Beta round (before-commit class:
  Step 6 is on the run path).

## Files (sha256)

| File | State | sha256 |
|---|---|---|
| `pool_contract.py` | new | `a8f17b494cdcc43da85b53af1c2b2a28e477d4f56b35ce008bb409a207cac6cd` |
| `prediction_generator.py` | edited (+233/−7) | `ba016106f47faf53dfab5a243c9bfa6875e19251dfe655a19d32a92b13505389` |
| `chapter_13_diagnostics.py` | edited | `612bbb726d4d3cfa4bfb0b2c182d6206e4b26ffb32050d8521a9da5d26cbf691` |
| `chapter_13_orchestrator.py` | edited | `369af5830d1a7ff7e19e6bc1afaf486917d27c9190d87ac1877cd00d9a3ae3cd` |
| `tests/test_grading_code_gates.py` | new | `5324d01f7671eb7b0bfccab6cd3aabeeeebf088756028387ccf9dd60e10d8aad` |
| `logs/grading_code_gates/run4.log` | evidence | `1e8cd51fd1c5981a0451f0b35ff220ef45a05d2fd6360532bd62ea5f3e074482` |
| `logs/suites/ll6.log` (the failure) | evidence | `ae98216730a19f6ddd36ac263898495b29c0f14ac358ccff4bafa8b990d49349` |
| `logs/suites/ll6_r2.log` | evidence | `0b08aaf45b20dad06cf02846de7f92aec1f55f2f067fda660a6903c1a068466b` |
| `logs/suites/{1b,llfs,ll7,ll8,ll5,ordering,harness}.log` | evidence | `7726a74b…`, `9d03d293…`, `45d39d2e…`, `c2e83c92…`, `425b1225…`, `1bd664a5…`, `0458b109…` |

`logs/` is git-ignored (`.gitignore:85`); the lead must copy the evidence logs somewhere tracked if a
record cites them. Untouched: `agents/watcher_agent.py`, `e2e_grader.py`, `e2e_vote_harness.py`,
`holdout_quality.py`, `agent_manifests/`, `window_optimizer*.py`.
