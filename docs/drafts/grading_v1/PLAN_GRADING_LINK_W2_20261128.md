# PLAN · Grading link (Step 6 writes the pool, Chapter 13 grades it) + W2 · 2026-11-28

Team Alpha task agent. Prior record and smallest plan. **No code written.** Worktree
`/mnt/scratch/tfm_worktrees/sub/20261128-163255-s10b_grading` at main `5c0e8d2`. Nothing
committed, nothing launched, no tracked file edited. Main tree read only. No draw value was
printed or read: dataset checks below used `date` and `session` keys only.

Owner direction: `logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:2-3`
(order item 4 = "Step 6 writes the pool and Chapter 13 grades it"; build the smallest version,
let runs drive changes).

## Prior record

### Searches run

1. `/bin/grep -rlnE 'WP-2|grading contract|next_draw_prediction|prediction_pool\.json|step6_prediction/v2|tfm\.e2e\.pool|survivor-source|W2\b'`
   over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
   docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
   docs/exchange/` (worktree, = main `5c0e8d2`). 47 files hit; read the ones below. The
   `X-W2-HOOK_*` hits are unit W part 2 (why-report hook), a different "W2" (keyword collision).
2. `/bin/grep -nE 'W2|WP-2|WP-3|grad|Chapter 13|Step 6|item 6|item 7|walk-forward' docs/TODO_CONSOLIDATED.md`.
3. `/bin/grep -rniE 'evening (row )?(comes |is )?(first|before)|evening, then midday|evening before midday' docs/`.
4. `git ls-files | grep -iE 'hit_valid|vote_harness|walk_forward|wf_|grade'`; `git log -- <file>` for
   the grader, vote harness and walk-forward driver.
5. `find / -name 'chapter_13_hit_validation*'` (the brief names this file; it is not on main).
6. `git grep -nl daily3_current -- '*.py' '*.sh'`.
7. Main tree `logs/e2e_session/`: the three owner records named in the task, read in full.
8. Beta: `/home/michael/tfm_inbox/beta_docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md`
   (grep for grading lines) and `docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md`
   (main tree, read in full, Q3 at :58-64).

### What already decides, authorises, schedules or records the subject

| Record | What it says |
|---|---|
| `docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:65-77` (WP-2) | One contract for path, schema, target-draw identity and errors; Stage B is code; WATCHER not edited; Beta before commit. |
| same, `:78-86` (WP-3) | Hit rule: `k` = distinct values; one membership hit per draw; expected = Σ k/1000; missing or stale inputs are errors, not misses. |
| `docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:319-500` | Draft schema `step6_prediction/v2` (§8.1), grade states (§8.2), options A/B/C (§8.3), controls P1-N15 (§8.4). **No owner choice of A/B/C found** in the searched scope. Target-draw rule left to the owner (§8.1, `:357-361`). |
| `docs/CHAPTER_13_AUDIT.md:72-80` (B1) | What Chapter 13 grades is not what Step 6 writes. `:82-88` (B2): split draw histories. |
| `docs/CHAPTER_7_AUDIT.md:175-192` (B1) | Step 6's survivor inputs are count-only stubs; Step 6 never reads `survivors_with_scores.json`. |
| `logs/e2e_session/OWNER_RULING_W2_step6_survivor_source_20261127.txt` | W2 = yes, through S2.7, "Built under to-do item 6". |
| `docs/drafts/step2_wiring_v1/BRIEF_STAGE1_STAGE2.md:237-261` (S2.7) | `--survivor-source scored|intersection`, code default `intersection` until the owner edits the manifest; scored rows use stored features, skip the intersection, one skip resolver (Step 3 rule). |
| `scripts/diagnostics/e2e_grader.py` (landed `76234eb`, `fe5ac3b`) | WP-3 instrument. Pool schema `tfm.e2e.pool.v1` (`:171-206`), hit rule (`:292-308`), pending / abstained / excluded kept apart (`:473-634`, pending at `:524`), stale target is an error (`:529`), duplicate rule default `error` (`:230`). |
| `scripts/diagnostics/e2e_vote_harness.py` (landed `f7227e3`) | H6 writes exactly `tfm.e2e.pool.v1` records by calling Step 6's own code (`:120-131`, `:507-520`); opt-in `ranked_predictions.jsonl` (`:82-91`). |
| `docs/drafts/e2e_v1/RESULT_E2E_GRADE_RUNH_20261123.md:1-8` | One counted historical grade through H6 + grader: 22 of 904 vs 17.91 expected, p 0.1925, null for that frozen pass. |
| `logs/e2e_session/OWNER_RULING_next_work_20261126.txt:16-17` | Release rule option C: each new draw graded against sealed pools first, then released; backlog since 2026-02-26 midday is development data. |
| `docs/DAILY3_CONSUMER_CONTRACT_v1.md:228,418,445`; `docs/TFM_PROJECT_FACTS_SKILL.md:885` | Canonical order is `(date asc, evening BEFORE midday)`. |
| `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:45-64` | Dataset identity is resolved from the pointer `daily3_current.json` at run start and frozen for the run. |
| `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md` (via Stage A `:321-327`) | Ranked unique prediction artifact approved, not implemented. |
| Beta `X-LOOP-OVERVIEW_R1` Q3 `:62` | "Grading before item 6": one schema, one target draw and session, input version and cutoff, distinct-`k` membership, abstain / pending / missing / stale kept apart; a normal-path end-to-end grade also needs W2. |

### Labels for each item this plan raises

| Item | Label |
|---|---|
| Step 6 output never reaches Chapter 13 | ALREADY RECORDED (Ch13 audit B1; WP-2; Stage A Q1-Q4) |
| Hit rule (distinct k, one hit per draw, errors not misses) | ALREADY RECORDED (WP-3; grader R4-R17) |
| Step 6 reads scored survivors (W2) | ALREADY RECORDED (owner ruling 2026-11-27; S2.7) |
| Building W2 inside this link instead of item 6 | **CHANGES A RULING** (scheduling only: the ruling says "Built under to-do item 6"; owner Q1) |
| Reuse `tfm.e2e.pool.v1` as the one shared schema, plus identity fields | NEW (a choice between Stage A's v2 draft and the landed grader schema) |
| Live grading looks up the outcome by `(date, session)`, not by index | ALREADY RECORDED as a rule (Stage A §8.2 rule 2); the reason below (canonical order shifts indexes) is NEW as a link-level fact |
| Several sealed pools for one target | ALREADY RECORDED as an owner choice (Stage A §8.2 rule 6); owner Q2 |
| `chapter_13_hit_validation.py` exists only in WIP snapshot `1338194` (worktree `selfplay-nn`), not on main | NEW as a status fact |

### Not searched

The host outside the two named trees, ser8 archives, the private repository, project files not
in the repository, rigs. Old dataset versions kept in the publication directory: not listed
(UNVERIFIED).

## 1. What exists

**Step 6 (`prediction_generator.py`)**
- Ranks survivors and votes `seq[len(history)]` for the top `pool_size` (`:916-931`). One raw list;
  repeats allowed. No target date or session is recorded (`:768-793`).
- CLI turns `daily3.json` rows into bare draw values and drops date and session (`:1154-1158`).
- Writes only `predictions/next_draw_prediction.json` plus a history copy (`:976-1034`); the path is
  hard-coded, `--output-dir` sets an unused `predictions_dir` (`:1122-1123`, `:127`).
- Signal-gate skip writes a skip result (`:645-661`); an empty pool returns before any write
  (`:695-704`); an NN without its scaler refuses and retires the old file (`:1038-1052`, `:1175-1183`).
- Survivor source today: `--survivors-forward/--survivors-reverse` (`:1144-1152`), dual-sieve
  intersection (`:670-682`). No code opens `survivors_with_scores.json` (Ch7 B1).
- Dict rows already use stored `features` (`:860-862`). Skip comes from `skip`, `metadata.skip`,
  `features.skip_hypothesis`, else `default_skip` (`:600-617`).
- LL-1 schema check, off by default (`:840-853`).

**WATCHER manifest (`agent_manifests/prediction.json:176-183`)**: defaults `forward_survivors.json`,
`reverse_survivors.json`, `daily3.json`, `k` 20, `pool_size` 20. WATCHER resolves `lottery_history`
to the pointer-named immutable version (`agents/watcher_agent.py:490-499`).

**Chapter 13**
- `generate_diagnostics()` is called with no arguments (`chapter_13_orchestrator.py:305`).
- Defaults `prediction_pool.json` and `lottery_history.json` (`chapter_13_diagnostics.py:50-52`); a
  missing pool becomes an empty one (`:114`); the outcome is `draws[-1]` (`:139-168`).
- Grading counts every equal entry (`:236-255`), feeds near hits into ranks (`:252-255`), and
  advances `consecutive_misses` on `exact_hits == 0` (`:536-547`).

**Grader and harness (landed, CPU)**
- `e2e_grader.py`: schema and rules as in the prior record table. It binds every record to the
  **same** dataset sha256 (`:506-509`) and checks the row at `target.combined_index` (`:524-529`).
  It does not reject extra record keys (`read_pool_records :446-466`). Batch only: one bad record
  stops the whole run with exit 2.
- `e2e_vote_harness.py` (H6): produces Step 6's pools per historical draw, sealed (`:259-317`).
- `e2e_walk_forward.py`: historical replay driver; its `selfplay_window()` has only a self-test
  caller (Beta R1 Q1 item 1, `:45`).

**Dataset**
- Pointer `daily3_current.json` exists in the main tree: `version_id`, `sha256`, `record_count`,
  `published_utc`, `dataset_lineage_id`, `predecessor_sha256` (read 2026-11-28; values other than
  keys not used). Resolver: `miner/dataset_authority.py:381` (`resolve_pointer`).
- `daily3.json`: 18,068 rows, keys {date, draw, session}, last row 2026-02-26 midday (keys only).
  Within a date, evening is stored before midday on 8,514 of 8,514 dates (measured today; already
  recorded, DAILY3 contract `:445`).

## 2. What is missing

1. Step 6 records no target `(date, session)`, no input dataset version, no cutoff.
2. Chapter 13 never sees Step 6's pool, grades `draws[-1]`, and turns "no pool" into a miss.
3. No per-draw grade state in the live path: pending, abstained, missing, stale all look like misses.
4. Step 6 does not read Step 3's scored rows (W2).
5. **Index is not stable for live data.** In canonical order a midday draw is appended after the
   date's evening row, which is not yet drawn. When that evening arrives it sorts *before* the
   midday. So the row index a pool was voted at can change after release. The grader's replay rule
   (row at `combined_index` must match, `e2e_grader.py:524-529`) holds for replay, where the
   dataset is fixed, but would mark live pools stale. Live grading must look up by `(date, session)`.
   (Which index Step 6 *should* vote at is WP-1 / Ch7 O3, open, and not this item.)
6. The grader requires producer dataset sha == grading dataset sha (`:506-509`). Live pools are made
   on version N and graded on a later version. It needs a "later version of the same history" rule.

## 3. The smallest change

### 3.1 One shared pool record: `tfm.e2e.pool.v1`, plus identity fields

Keep the grader's schema (it is landed, H6 writes it, run H used it). Add fields the grader
ignores today. One JSON line per declared `k`. Default `k` list = `[pool_size]` only.

```json
{"schema": "tfm.e2e.pool.v1",
 "arm_id": "step6_k20", "config_id": "<sha256 of the settings block below>",
 "dataset_sha256": "<sha256 of the history file Step 6 read>",
 "data_cutoff_index": 18068,
 "target": {"combined_index": 18068, "date": "YYYY-MM-DD", "session": "midday|evening"},
 "pool": [ints in vote order, repeats kept], "pool_sha256": "<hex>",
 "abstain": false, "abstain_reason": null,
 "pool_order": "step6_quality_desc",

 "producer": "prediction_generator.py", "generated_at_utc": "...Z",
 "dataset_version_id": "<from the pointer-named file, or null for a legacy alias>",
 "history_record_count": 18068, "history_last": {"date": "...", "session": "..."},
 "k_requested": 20, "k_distinct": 19,
 "settings": {"survivor_source": "scored", "survivors_sha256": "...",
              "sidecar_sha256": "...", "pool_size": 20, "skip_rule": "...",
              "source_commit": "...", "source_tree_dirty": false},
 "record_sha256": "<sha256 of canonical JSON of the record without this key>"}
```

- **Target** is declared by the caller (`--target-date`, `--target-session`), never inferred.
  Step 6 refuses if that key is already in its history (then it is not a forecast).
- **Abstain:** signal-gate skip → `abstain: true, abstain_reason: "signal_gate"`; empty pool →
  `"empty_pool"`. NN refusal writes no record (it is an error, seen as missing at grading).
- Written **append-only** to `predictions/sealed_pools.jsonl` (open-append, fsync). Never rewritten.
  The canonical `next_draw_prediction.json` stays as it is (WATCHER contract).

### 3.2 One hit rule, one grade function: new file `pool_contract.py`

`grade_record(record, grading_rows, grading_identity, producer_rows) -> dict` with states:

| State | When | In hit rate? |
|---|---|---|
| `GRADED_HIT` / `GRADED_MISS` | outcome of `target` key ∈ / ∉ distinct pool | yes, baseline `k_distinct/1000` |
| `PENDING` | target key not yet in the grading version | no; own count |
| `ABSTAINED` | `abstain: true` | no; own count |
| `ERROR_MISSING` | no record for a target that was due | no |
| `ERROR_MALFORMED` / `ERROR_VALUE` | bad JSON, bad `record_sha256` / `pool_sha256`, value not int in [0,999] | no |
| `ERROR_STALE` | producer rows are not, key for key and value for value, inside the grading version; or producer history already held the target | no |
| `ERROR_NOT_FROZEN` | `generated_at_utc` ≥ the grading version's `published_utc` when that version is the first to hold the target | no |
| `SUPERSEDED` | a second record for the same target and `arm_id` (rule: owner Q2) | no |

- The hit test is the grader's: distinct values, one hit per draw, `000` valid
  (`e2e_grader.py:292-308`). `pool_contract.py` repeats those ~15 lines and a **parity test**
  checks it against `e2e_grader.validate_pool_values` / `grade_draw` on the same fixtures, so the
  landed grader keeps its sha256 pin. (Importing a diagnostics script into Chapter 13 is the
  alternative; not proposed.)
- `ERROR_STALE` needs the producer's file. It is the pointer-named immutable version, found by its
  sha256 (WATCHER already passes it, `watcher_agent.py:490-499`). If it cannot be found:
  `ERROR_STALE` with reason "producer dataset not found".

### 3.3 Chapter 13 reads it, behind a switch

- `chapter_13_orchestrator.py`: `--pool-source legacy|sealed`, default `legacy` (today's
  behaviour, byte for byte). It passes the setting to `generate_diagnostics` (`:305`).
- `chapter_13_diagnostics.py`, `sealed` only:
  - grading version = `resolve_pointer("daily3_current.json")`, not `lottery_history.json`;
  - every record in `sealed_pools.jsonl` with no final grade yet is graded (this also covers a
    release of many back draws at once, owner rule option C);
  - each grade is appended to `predictions/pool_grades.jsonl`, keyed by
    `(record_sha256, grading dataset sha256)`; the same key twice adds nothing;
  - `prediction_validation` gains `grade_state`, `membership_hit`, `k_distinct`, `baseline_p`
    beside the legacy fields (legacy fields not reinterpreted, Stage A §8.2 rule 5);
  - `consecutive_misses` (`:536-547`): `GRADED_MISS` +1, `GRADED_HIT` reset, every other state
    leaves it unchanged.
- Out of scope here: triggers, LLM advisor, S140b write-back, Step 1 warm start. They keep
  reading the legacy fields.

### 3.4 Step 6 changes (`prediction_generator.py`), all off by default

- `--seal-pool-ledger PATH` (off = today). When on: `--target-date` and `--target-session`
  required; `--seal-k` list (default `pool_size`); writes the records of 3.1.
- **W2 (S2.7):** `--survivor-source intersection|scored` (default `intersection`) and
  `--survivors-scored PATH`. `scored`: load `survivors_with_scores.json` (list or `survivors`
  key), require dict rows with `seed` and `features`, no intersection, `method: "scored_rows"`.
  Skip: `holdout_quality.get_survivor_skip(features)` (`holdout_quality.py:26-52`, the Step 3
  rule, unchanged file), recorded as `skip_rule`. Variable-skip rows vote with one skip
  (S2.7 TODO #6, already recorded).
- Recommend running `scored` with `--schema-check fail` (LL-1, landed) so missing features stop
  the run instead of zero-filling.
- The CLI keeps date and session of history rows for the record (`:1154-1158`).
- **Manifest (owner by hand):** `agent_manifests/prediction.json` gains `survivor_source: scored`,
  `survivors_scored: survivors_with_scores.json`, `seal_pool_ledger`, and `args_map` lines. How
  WATCHER fills `--target-date/--target-session` on a normal run is not settled here (see 6).

### 3.5 What the walk-forward gate reads

Nothing new for the gate in this item. The gate replays history with H6, which already writes
`tfm.e2e.pool.v1` from Step 6's own code, and grades with `e2e_grader.py` on one fixed dataset,
where index lookup is correct. A test proves a Step 6 sealed record and an H6 record for the same
inputs carry the same `pool`. A later counted live test would add a grader flag
(`--record-dataset-rule same|later_version`, default `same`) using the 3.2 stale rule. Not built now.

### Files

New: `pool_contract.py`, `tests/test_pool_contract.py`, `tests/test_step6_sealed_pool.py`,
`tests/test_ch13_sealed_grading.py`. Edited: `prediction_generator.py`,
`chapter_13_diagnostics.py`, `chapter_13_orchestrator.py`. Owner by hand:
`agent_manifests/prediction.json`. Not touched: `agents/watcher_agent.py`, `e2e_grader.py`,
`e2e_vote_harness.py`, `holdout_quality.py`, `window_optimizer*.py`.

## 4. Proof on CPU with synthetic data

All under a new out dir in the worktree, never `/tmp`. No GPU, no rigs, no WATCHER.

1. **Synthetic dataset pair.** v1 = 400 canonical rows; v2 = v1 plus 6 new draws inserted in
   canonical order, including an evening that sorts *before* an existing midday (the index-shift
   case of §2 item 5). Pointer files for both, built with the existing publication code if it runs
   offline (UNVERIFIED; else a hand-written pointer in the test).
2. **Synthetic Step 3 rows.** 50 dict rows with `seed`, `features`, `skip_min`; a mix of constant
   and variable skip. A tiny tree sidecar fitted in the test, or the fixture the vote-harness tests
   use (UNVERIFIED which; read `tests/test_e2e_vote_harness.py` at build).
3. **Step 6 CLI**, `scored` + ledger, one run per new target → `sealed_pools.jsonl`. Check: one
   line per `k`; `record_sha256` verifies; `target` as declared; refusal when the target key is in
   history; `method: scored_rows`; skip from the Step 3 rule.
4. **Defaults unchanged.** With no new flags, Step 6's canonical file equals main's apart from
   time stamps; Chapter 13 `legacy` output equals main's on the same inputs.
5. **Grade states.** Fixtures for each row of the 3.2 table, the Stage A controls that apply
   (P1, P3, N1-N6, N8-N12, N14), and the index-shift case grading `GRADED_*`, not stale.
   `consecutive_misses` unchanged on `PENDING`, `ABSTAINED`, every `ERROR_*`.
6. **Idempotence.** Run Chapter 13 `sealed` twice on v2: the grade file gains nothing the second time.
7. **Parity.** `pool_contract` vs `e2e_grader` on a same-dataset replay fixture: equal hit and
   expected counts per arm. A Step 6 sealed record equals H6's record pool for the same inputs at
   `t = len(history)` (TODO-E2E-8 shape).
8. **Chance control.** Uniform random pools of the same `k` over 2,000 synthetic draws: hit count
   within 4 SE of Σk/1000 (grader's tolerance, `e2e_grader.py:235`). Known-count fixture exact.
9. Then an attack agent that did not write the code (CLAUDE.md), then one Beta round.

**First real run after that** (owner's go needed): a controlled replay on the released backlog
(development data, owner rule 2026-11-26): seal pools for back draws with Step 6 on the version
before them, publish the next version, grade with Chapter 13 `sealed`. Development evidence only.

## 5. What it shares with other items

| Item | Shared ground |
|---|---|
| 1 Step 5 guard | Step 6 loads the Step 5 sidecar; no shared file found (UNVERIFIED: guard file list not read). |
| 2 Step 0 | None found. |
| 3 item 4 (Step 2 settings reach Steps 3, 5) | `prediction_generator.py`; S2.5 `feature_contract` and S1.5 `step2_config_digest` checks under `scored` belong to item 4. If item 4 lands first, `scored` adds them; if not, LL-1 schema check stands in. |
| 5 item 6 loop wiring | W2 is ruled under item 6. Item 6 must also give Chapter 13's grade and the next rerun one draw identity, and fill `--target-date/--target-session` on WATCHER runs (Beta Q3 `:63`). |
| 6 item 7 standing gate | Same schema and hit rule; H6 + grader; `chapter_13_hit_validation.py` (WIP `1338194`, not on main) uses H6 + grader too. |
| Scraper 6-P2 | Pointer versions, `published_utc`, canonical insert order, keeping old versions (needed for `ERROR_STALE`). |
| WP-1 / Ch7 O3 | Which index Step 6 votes at. Untouched; the record states the index used. |
| S179 ranked unique artifact | Raw pool in vote order lets `unique_rank` be derived later; not built. |
| Chapter 13 audit B2 | `sealed` mode reads the pointer, not `lottery_history.json`; legacy mode unchanged. |

## 6. Open questions for the owner

1. **W2 timing.** The W2 ruling says "built under item 6". Beta Q3 says a normal-path grade
   needs W2. May W2 be built in this link, ahead of the rest of item 6? (Recommended: yes.)
2. **Two sealed pools for one target** (for example a Step 6 retry): grade the **earliest**
   sealed one and mark later ones `SUPERSEDED` (recommended), or refuse both (the grader's
   default)? This must be fixed before any grade is read (Stage A §8.2 rule 6).

Not asked, left for runs to drive: how WATCHER picks the target on a normal run (item 6), extra
`k` values, the grader's later-version flag, triggers reading the new fields.
