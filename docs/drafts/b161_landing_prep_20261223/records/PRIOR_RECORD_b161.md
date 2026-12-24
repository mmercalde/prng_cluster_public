# B161 prior record (s549a, 2026-12-22). Read-only job. Decides nothing.

Row B161 (`docs/TODO_CONSOLIDATED.md:411`): the sealed pool record carries the Step 1 generation it was built
from, and Chapter 13's sealed grader writes back from that. Nothing here measures hit rate.

Base: 64f424205e899633abe820dcb9058bc385a5f14a (worktree HEAD checked first: equal).
Inputs: `~/b161_inputs/`, `sha256sum -c SHA256SUMS_lead`: 24 of 24 OK.
"RF:<n>" is line n of the owner's ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, as
printed at the start of each line of `RULINGS_b161.txt`. "RX:<n>" is line n of `RULING_1320.txt`.
Proof and scratch folders: none.

## Prior record

### 1. Searches run

Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, worktree at BASE.
Command: `/bin/grep -rli -- "<term>" S` (files counted; `/bin/grep` because the shell `grep` skips `.json`).

| Term | Files | Files (read in context) |
|---|---|---|
| `B161` | 1 | `docs/TODO_CONSOLIDATED.md` (row B161 `:411`, named in B160 `:410` and B180 `:430`) |
| `B180` | 1 | `docs/TODO_CONSOLIDATED.md:430` |
| `downstream_score` | 6 | TODO; `PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md`, `_v1_1.md`; `X-GRADING-LINK_R1_BETA_REVIEW.md`; `X-STEP1-SEARCH_R1_ALPHA_REVIEW_REQUEST_...md`; `X-GRADING-LINK_R2_ALPHA_REVIEW_REQUEST_code.md` |
| `write_downstream_score` | 1 | TODO |
| `write-back` | 15 (14 distinct) | catalog `:695` (another meaning: NPZ write); `TB_RULING_REQUEST_CPU_PARALLELISM_S175.md`; `PROPOSAL_S172_RANGE_MINER_v1_4_4.md`; the two search-record proposals; `CHAPTER_10_...v3.md`; `CHAPTER_1_AUDIT_v1.md:117`, `:198` (coverage write-back, another subject); `CHAPTER_1_WINDOW_OPTIMIZER.md`; TODO; `X-STEP1-SEARCH_R1_BETA_REVIEW.md`; `X-GRADING-LINK_R1_BETA_REVIEW.md`; `X-STEP0-TRSE-REPAIR_R2_BETA_REVIEW.md`; the two requests above |
| `writes back` | 1 | TODO (row B161) |
| `sealed write-back` | 0 | — |
| `step1_generation` | 0 | — |
| `published_generation_id` | 0 | — (code only: `window_optimizer_bayesian.py:1552`) |
| `get_best_step1_params` | 4 | TODO; both search-record proposals; `X-STEP1-SEARCH_R1` request |
| `S140b` | 13 | catalog; `PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md`; `CHAPTER_13_AUDIT.md`; `CHAPTER_13_LIVE_FEEDBACK_LOOP.md`; `CHAPTER_1_AUDIT_v1.md`; `CHAPTER_1_WINDOW_OPTIMIZER.md`; `CLAUDE_CODE_INSTRUCTIONS_TRSE_STEP0_AUDIT.md`; `STRATEGY_ORIGIN_AUDIT.md`; TODO; `X-GRADING-LINK_R1/R2` review, R2 request |
| `downstream\|S140b\|write.back` in `CHAPTER_13_AUDIT.md`, `BACKLOG.md`, `LEADS.md` | 5 lines in the audit; BACKLOG hits are another sense ("downstream half"); LEADS 0 | audit `:64` (S140b formula), `:75`, `:175` (N1 near hits) |

Also read: rows B161, B160, B180, B123, B193, B183, B133 (`docs/TODO_CONSOLIDATED.md:411`, `:410`, `:430`, `:373`,
`:443`, `:433`, `:383`); `docs/CHAPTER_13_AUDIT.md:26`, `:362`; `docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:375-410`,
`:430-450`; `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:1-12`, `:128-136`, `:259-269`;
`docs/exchange/from_beta/X-STEP1-SEARCH_R1_BETA_REVIEW.md:117-123`; `docs/exchange/to_beta/X-GRADING-LINK_R2_ALPHA_REVIEW_REQUEST_code.md:55-66`;
the open threads' requests `X-B150-NN-NAN-FILL_R2` (`:77`, `:93`), `X-U0-LABEL_R1` (`:45-47`), `X-U5A-VERIFIER-OUTPUT_R1` (`:84-86`)
for the files they touch; `scripts/owner_land.py:84-87`; `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174`).

### 2. Documents that decide, authorise, schedule or record the subject

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:411` (B161) | the row: record carries its Step 1 generation; sealed grader writes back from it; questions (2) credit and (3) ranking "decided with this row"; "before the learning loop runs unattended" |
| `:410` (B160) | landed `59256bd` 2026-12-18. "After B160, no route writes downstream_score until B161; get_best_step1_params ranks by trial_score." Untraced at B160: Route A warm start, non-sealed cycle count, VM101 row counts |
| `:430` (B180) | option (d) as its own row: a switch-selected ranker on sealed counts after N graded draws, gate-checked; "(a), in B161: rank by `trial_score` only and record the sealed counts" |
| `:373` (B123) | closed by d3 `e170f9b`; the published generation is cumulative (Run 3: 12,424 rows, all from run 1) |
| `:383` (B133) | landed `34caccf` (2026-12-21): seal damaged, told; limits F1, F3, F4, F5, MY1 |
| `:443` (B193) | OPEN, HIGH; "no real draw is graded until this lands"; package `b193/package_b193_land.diff` |
| `:433` (B183) | OPEN; `read_ledger` skips the approved header on physical line 1; package `b183/package_s538a.diff` |
| `PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:6-8`, `:259-269` §2.8 | **accepted by the owner for implementation 2026-11-14**: "A hit-rate result is a separate append-only record: `search_id`, the generation or pool evaluated, the target draws and the information cutoff. Trial rows are not updated. ... It is not attribution to a trial." `step1_trial_history` kept "as telemetry with no authority". The evaluations table is not built (`utils/step1_search_ledger.py:346-430` has meta, search, event, chunk, link, pending tables only) |
| `X-STEP1-SEARCH_R1_BETA_REVIEW.md:121` | Beta (not binding): "append a separate evaluation record ... leave trial evidence immutable"; replacing the key alone "does not establish causal trial attribution" |
| `CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:434-447` (Option B) | "no write-back unless `GRADED_*`"; Step 1's consumer of `downstream_score` "needs its own ruling" |
| `X-GRADING-LINK_R1_BETA_REVIEW.md:43` | the sealed orchestrator once sent unavailable grades to the S140b writer; fixed by grading fix 4 F5 (`chapter_13_orchestrator.py:353-365`, gate G53 `tests/test_grading_link.py:2654-2687`) |
| `CHAPTER_13_AUDIT.md:26`, `:362` | no writer of `prediction_pool.json` (the legacy route grades nothing real) |
| `s423a/B161_OPTIONS_s423a.md` | the options paper (2026-12-19, at `f7546c4`); its §6 is the list the owner ruled on |
| `cx-b161/.../B161_TRACE_cx.md` | Codex trace at `f7546c4`, unverified on arrival; see §5 below |
| RF:1866-1887 (12-15 13:36), RF:1889-1896 (13:45) | B161 created; B160 contract (RF:1871 "No write-back overwrites another run's score."; RF:1872 untied write-back "skipped and logged") |
| RF:1953 (12-15 16:17) | B160 BREAK-4: "readers never migrate; only the writer migrates" |
| RF:2519 (12-19 12:06 PM) | "B161: point 1, option (b), behind a setting, default off. Point 2, (a) now, (d) as the follow-up row. Point 3, the Step 2-bound generation, tracing first; a record whose two values disagree carries none, is skipped and logged. Point 4, after B133 or U7 lands on those files. It goes to Beta before commit, so Claude or Gemini builds it." |
| RF:2575 | the Codex trace job (from Step 2's bound generation to the sealed record) |
| RF:2439-2440, RF:2449 | M1 blockers list includes "B133 + B161"; B161 gets a Claude slot |
| RF:3493 | B161 is "needed for any unattended run" (practice and live) |
| RX:13 (RF:4496), 12-22 1:20 PM | "B161 (sealed write-back) goes on the M1 path today ... built by Claude or Gemini, attacked, Beta before commit." |

The owner's points in RF:2519 follow the numbering of the options paper's §6 (`B161_OPTIONS_s423a.md:139-144`):
point 1 = credit, point 2 = ranking, point 3 = which generation, point 4 = order. The row's own "(2)" and "(3)" are
points 1 and 2 there.

### 3. Labels, per part of B161

| Part | Label |
|---|---|
| The record carries its Step 1 generation | ALREADY RECORDED (row `:411`; RF:1882) |
| Credit to every contributing (run, trial), with row share, behind a setting, default off | ALREADY RECORDED (RF:2519 point 1; options (b), `B161_OPTIONS_s423a.md:91`) |
| Ranking: `trial_score` only now; sealed counts recorded | ALREADY RECORDED (RF:2519 point 2; row B180 `:430`) |
| Ranker (d) | ALREADY RECORDED as row B180; not part of this build |
| Which generation: the Step 2-bound one; two values disagree → none, skipped, logged | ALREADY RECORDED (RF:2519 point 3) |
| Build after B133 or U7; now after B193 and B183 | ALREADY RECORDED (RF:2519 point 4; RX:13; this job's brief) |
| Beta before commit; Claude or Gemini builds | ALREADY RECORDED (RF:2519; RX:13) |
| The "two values" are the config's `published_artifact_sha256` and Step 5's `data_context.step2.survivors_npz_sha256` | NEW (a reading; OWNER_POINTS P2) |
| No Step 2 binding reaches Step 6 on the default route | NEW as a consequence for B161; its cause is ALREADY RECORDED (B35 `:284`: WATCHER cannot run Step 2 with its pin by default) |
| Generation rows carry a per-process ordinal, the trial history the Optuna number | NEW as a B161 fact (code: `window_optimizer_bayesian.py:342-344`, `:1727`; `window_optimizer_integration_final.py:72`) |
| Per-contributor run id is not in `published_trials` | NEW (code: `window_optimizer_bayesian.py:1539-1555`) |
| Storing sealed counts by UPDATE of `step1_trial_history` | CHANGES A RULING if chosen (§2.8, owner-accepted 2026-11-14: "Trial rows are not updated"). The brief recommends an append-only table (P6) |
| Write-back for back-filled draws, later grading versions, unavailable trial numbers, switch reach | NEW (OWNER_POINTS P7-P10) |

### 4. Not searched
The host beyond this worktree and `~/b161_inputs/`; ser8 archives (including `READY_cx_b160.md` cited by the row);
the private repository; project files outside the repository (handoffs, the lead's board of open packages,
`UNITS_s419a.md`); `logs/e2e_session/` (cited from `RULINGS_b161.txt` and `RULING_1320.txt` only); the d4 (B166)
package files.

## 5. What exists today at BASE

**The sealed pool record.** `build_pool_record` (`pool_contract.py:291-338`) writes schema, arm, `config_id`
(hash of `settings`), dataset sha256, cutoff, target, pool, `pool_sha256`, abstain, producer, times, dataset
version, history count and last key, k, `settings`; then each `extra` key as a **top-level** key, refusing one that
would overwrite a contract field (`:327-331`); then `record_sha256` over everything but itself (`:337`, `:195-198`).
`IDENTITY_FIELDS` (`:162-163`) hold no generation. `_check_shape` (`:1068-1116`) rejects no unknown key, so a new
top-level key is covered by `record_sha256` and an older record without it stays valid. No field names a
generation, Step 1 run or survivor set (row B161's measurement, re-read at BASE).

**Where Step 6 seals.** `main` → `_seal_records` (`prediction_generator.py:1603-1671`) → `PC.append_sealed`
(`:1988-1999`); a failure exits 5 (`EXIT_SEAL_REFUSED`, `:365`). The `extra` of each record holds `w2_input` (scored
source only, `:1651-1652`) plus pool seeds, skips, model type, method or the abstain detail (`:1653-1670`).
`settings.survivors_sha256` is a fresh hash of the survivor file (`:1633`). `PredictionConfig.from_json` reads
`optimal_window_config.json` once, hashed (`:242-252`), and keeps only `prng_type` and `mod`; the hash goes into
`cfg._config_hash_inputs` (`:307`). In the scored source, `_w2_input_identity` parses the model sidecar at `:1546`
(and hashes it with a second read at `:1583`) and compares only `data_context.step2.config_sha256` (`:1550-1562`). The default source is
`intersection` (`:209`, `:301`); W2 runs only for `scored` (`:1919-1929`).

**Where the sealed grader grades.** `load_sealed_grading` (`chapter_13_diagnostics.py:209-414`) calls
`grade_sealed_ledger` (`:248-252`), picks the primary arm (`:254-261`) and the governing grade (B133, `:276-281`),
sets `grade_new` (`:312`) and `counted_due` (`:315-316`), and only for a counted, settled grade reads the graded
record from the ledger by line number and line sha256 (`:323-336`). `sealed_block["counted_due_new"]` (`:382`) is
true only for a counted primary-arm grade this run wrote.

**The write-back today.** `run_cycle` (`chapter_13_orchestrator.py:308`): a sealed cycle writes nothing
(`:359-365`, reason "sealed cycle: the S140b rank score is a legacy measure ..."). A legacy cycle writes nothing
either since B160 (`:366-385`, `legacy_pool_missing_step1_run_id`, a skip log naming the old target). The
orchestrator does not import `database_system`. `write_downstream_score` (`database_system.py:532-558`) has no
caller in tracked code (search above). B160 changed it to: refuse an id that is not `step1_<32 hex>`
(`:535-538`, `utils/step1_run_identity.py:8-16`), write only rows with `run_id_verified=1` (`:546`), take
`BEGIN IMMEDIATE` and migrate in the writer only (`_begin_step1_history_write`, `:488-501`).
`get_best_step1_params` (`:560-577`) still orders by `COALESCE(downstream_score,trial_score) DESC` (`:571`); its one
caller is the Route B warm start (`window_optimizer_integration_final.py:3443-3456`). Pre-B160 stamps of
`downstream_score` in a live database would still sort there; their count on VM101 is not read (row B160, untraced).

**Which generation identity Step 1 publishes, and where a later step can read it.**
- The finalizer names `generation_id` (`utils/run_finalizer.py:1652`) and writes a sidecar with `run_id`,
  `parent_generation_id`, `parent_artifact_sha256`, `parent_sidecar_sha256`, `row_count` (`:1662-1676`).
- `describe_published_generation` (`window_optimizer_bayesian.py:1478`) writes into `optimal_window_config.json`
  `published_generation_id`, `published_artifact_sha256`, `published_sidecar_sha256` and `published_trials`
  (`:1552-1555`). Each `published_trials` entry has `generation_id`, `generation_artifact_sha256`,
  `row_trial_number`, `rows_in_published_generation`, and from the settings file `trial_number` and `study_name`
  (`:1539-1550`, keys `:359`), null when "unavailable" (`:1535`). **No entry carries a `run_id`**; the run is
  in that generation's sidecar (`sc`).
- Row numbers: generation rows carry a per-process ordinal, not Optuna's number (`:342-344`, `:1470-1474`).
  `step1_trial_history` stores Optuna's `trial.number` (`window_optimizer_bayesian.py:1725-1728`;
  `window_optimizer_integration_final.py:69-72`), keyed `UNIQUE(run_id, trial_number)` (`database_system.py:152`).
  The join is therefore (sidecar `run_id`, entry `trial_number`), never `row_trial_number`.
- Step 2 binds the generation by artifact sha256 (pin `survivors_npz_sha256`, `utils/step2_config.py:240-249`).
  Step 5 copies it into the sidecar as `data_context.step2.survivors_npz_sha256` and `pin_digest`
  (`utils/step2_config.py:303-317`; `meta_prediction_optimizer_anti_overfit.py:4286`, `:4650-4651`), **on mode only**,
  and without the generation id. With Step 2 off (WATCHER's default, B35) there is no `data_context.step2`.

**cx-b161 trace, checked.** Verified at BASE: the seal holds no generation; W2 compares config sha only; Step 5's
record omits `generation_id`; the sealed branch writes nothing; `extra` keys enter `record_sha256`. Anchors moved
since `f7546c4` (B133): `build_pool_record` `:250-339` → `:291-338`; `IDENTITY_FIELDS` → `:162`; `read_ledger` →
`:790`; `get_best_step1_params` and `write_downstream_score` unchanged. Not re-verified here: the Step 3 and
Step 4 hand-offs (trace §3-§4); B161 does not depend on them under P2.

## 6. Open packages on the files B161 touches (what the repo shows)

| File | Open packages seen | With B161 |
|---|---|---|
| `prediction_generator.py` | B150 (X-B150-NN-NAN-FILL R2 request `:77`, `:93`: `:688`, `:725-726`) | 2 known; s423a counted U7 too (`UNITS_s419a.md:26`, not in the repo): **the lead checks the board** |
| `chapter_13_diagnostics.py` | B193 (lands before B161) | 1 after B193 lands |
| `chapter_13_orchestrator.py` | none found (U5a touches `scripts/verify_dataset_publication.py` only, request `:84-86`) | 1 |
| `database_system.py` | none found | 1 |
| `window_optimizer_bayesian.py` (only if P5 = (i)) | d4 (B166): files not read | lead checks |
| `pool_contract.py`, `scripts/stage_release.py`, `agents/watcher_loop.py` | B193; B183 (`pool_contract.py`, `agents/watcher_loop.py`) | B161 changes none of them |

`git apply --check` at BASE: B183's diff applies; B193's code and test hunks apply, its `docs/TODO_CONSOLIDATED.md`
hunk does not (the B143+B144 landing `019c162` moved the file).
