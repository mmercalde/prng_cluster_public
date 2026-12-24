# B161: the sealed pool record names its Step 1 generation; Chapter 13 writes the sealed grade back (behind a switch, off)

BASE_SHA: __BASE__

## Step 0
Your first command is `git rev-parse HEAD` in your worktree. If it is not BASE_SHA, stop, write "BASE MISMATCH: HEAD is <sha>",
do nothing else. Then check that B193 and B183 are in BASE: `git log --oneline -15` names both landings, and
`/bin/grep -n "def is_setup_header\|def missing_disproved(" pool_contract.py` prints two lines. If either is missing, stop and
write "PREREQUISITE MISSING: <which>".

## What this is
Row B161 (`docs/TODO_CONSOLIDATED.md`, find `| B161 /`). Today a sealed pool record does not say which Step 1 generation its
pool came from, and nothing writes a sealed grade back to Step 1's history. The owner ruled (RF:2519, 2026-12-19 12:06 PM):
"B161: point 1, option (b), behind a setting, default off. Point 2, (a) now, (d) as the follow-up row. Point 3, the Step
2-bound generation, tracing first; a record whose two values disagree carries none, is skipped and logged. Point 4, after B133
or U7 lands on those files. It goes to Beta before commit, so Claude or Gemini builds it." Point 1 = credit to every
contributing (run, trial) with its row share (`B161_OPTIONS_s423a.md:91`). Point 2 (a) = rank Step 1's warm start by
`trial_score` only and record the sealed counts (row B180). (d) is row B180: **not yours.**

You build five parts (W1-W5, W6 only if P5 = (i)). An attack agent that did not write the code follows; then Beta. Nothing you
build is switched on. Line numbers below were read at `64f4242`; B193 and B183 move lines in `pool_contract.py` and
`chapter_13_diagnostics.py` after `:400`. Find each anchor by its quoted text.

## Hard rules
- No commit, push, branch, pipeline run, GPU, rig, network or ssh. Other agents work on this machine: touch nothing of theirs.
- **The owner lands commits on this machine while you work.** Never start, import-run or test anything named `*coordinator*`,
  `window_optimizer*`, `watcher_agent*`, `beta_relay*`, `gemini_relay*`. Run only the suites under "Tests you may run".
- Never open a real dataset, pointer, draw file, ledger, receipt, grade, release-record, notices file or `prng_analysis.db`.
  Synthetic fixtures and temporary databases only.
- Before every python or pytest command: `export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
  NUMEXPR_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1`. `~/venvs/torch/bin/python3`, `-p no:cacheprovider`,
  `--basetemp` and `TMPDIR` under `<worktree>/logs/b161/` (gate suites refuse `/tmp`). At most two test processes at once. Test
  output to log files; read only summaries.
- Write only the files under "Files you change", the new test file, `docs/drafts/b161_build_20261222/`, and your scratch folder
  `~/b161_build_scratch/`.
- Gate 22 red from new untracked test files is expected; do not touch its allowlist.
- No hardcoding. File checks are by sha256 (CLAUDE.md rule 9). One read per input file: a value and its hash come from the
  same bytes.
- Plain language, short sentences. Every claim about code has a file:line anchor read in this session. Nothing here measures
  hit rate; do not restate the yardstick.
- Behaviour this brief does not decide is not invented. Where you meet "OWNER: not decided", use the answer in `OWNER_POINTS.md`
  (the lead fills it in before launch); **where no answer is filled in, use the recommendation and say so in READY.** Anything
  else undecided: stop on it, put it under "For the owner".

## Inputs (read-only)
- This folder: `PRIOR_RECORD_b161.md` (§5 is what exists at BASE, with anchors; §6 the open packages), `OWNER_POINTS.md`.
- `~/b161_inputs/s423a/B161_OPTIONS_s423a.md` §1-§4 (the options the owner ruled on).
- `~/b161_inputs/cx-b161/b161_trace_20261219/B161_TRACE_cx.md` §5-§6 only (Step 5 to Step 6, and the seal). Written at
  `f7546c4`; check any anchor before you use it.
- Rows B161, B160, B180 (`docs/TODO_CONSOLIDATED.md`), B160's tests `tests/test_b160_step1_run_identity.py`.
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:259-269` (§2.8, the owner-accepted evaluation-record design).

## The record field (W1, Step 6)

Every sealed record gets one top-level key `step1_generation`, passed through `build_pool_record(extra=...)`
(`pool_contract.py:327-331`; OWNER P11). OWNER P1 decides whether it is written always (recommended) or only under a Step 6
setting. It is the same object on every record of one Step 6 run (each `--seal-k`, abstentions too).

```
"step1_generation": {
  "schema": "tfm.e2e.pool_step1_generation.v1",
  "state": "bound" | "none",
  "reason": null | "<why none, naming both values when they disagree>",
  "generation_id": <config published_generation_id> | null,
  "generation_artifact_sha256": <config published_artifact_sha256> | null,
  "generation_sidecar_sha256": <config published_sidecar_sha256> | null,
  "step2_bound_artifact_sha256": <sidecar data_context.step2.survivors_npz_sha256> | null,
  "step2_pin_digest": <sidecar data_context.step2.pin_digest> | null,
  "upstream_config_sha256": <the sha256 Step 6 already took of optimal_window_config.json> | null,
  "model_sidecar_sha256": <sha256 of the same sidecar bytes that were parsed> | null,
  "contributors": [ {"generation_id", "generation_artifact_sha256", "run_id", "trial_number", "study_name",
                     "row_trial_number", "rows"} ... ] | [],
  "rows_total": <sum of contributors' rows> | null
}
```

`state` is `"bound"` only when **both** values exist and are equal: the config's `published_artifact_sha256` and the sidecar's
`data_context.step2.survivors_npz_sha256` (OWNER P2). Every other case is `"none"`, all generation fields and `contributors`
null or empty, and `reason` says which case:
- the two values differ (RF:2519): reason names both digests;
- no `data_context.step2` in the sidecar (Step 2 off): OWNER P3 (recommended: none, "no Step 2 binding");
- `survivor_source` is `intersection`: OWNER P4 (recommended: none);
- the config is absent, unreadable, not an object, or has null/missing `published_*` or a `published_generation_error`;
- `published_trials` is empty, or any entry lacks a `run_id` (only reachable under P5 (ii) failures or an old config).

`contributors` comes from the config's `published_trials` (`window_optimizer_bayesian.py:1539-1550`), one per entry:
`rows` = `rows_in_published_generation`; `trial_number` and `study_name` as the entry holds them (null when the entry's
settings are "unavailable", `:1535`); `row_trial_number` kept for the record but **never** used as a join key (it is a
per-process ordinal, `:342-344`; the history holds Optuna's number, `:1725-1728`). `run_id` per OWNER P5:
- (i, recommended) W6 adds `"run_id": sc["run_id"]` to each entry in `describe_published_generation`; Step 6 copies it.
- (ii) Step 6 reads each contributing generation's sidecar from the accumulator, verified by its digest
  (`utils/run_finalizer.py` readers), and takes its `run_id`. **OWNER: not decided** until P5 is answered.

How Step 6 gets the values, with one read each:
- **Config:** `PredictionConfig.from_json` (`prediction_generator.py:242-252`) already parses and hashes the config once.
  Keep `published_generation_id`, `published_artifact_sha256`, `published_sidecar_sha256`, `published_generation_error`
  and `published_trials` from that same parsed object, on a private attribute (the form of `cfg._config_hash_inputs`,
  `:307`). Do not add a dataclass field: `to_dict` (`:310-339`) must not change. No second read of the config.
- **Sidecar:** in the scored source `_w2_input_identity` parses the sidecar at `:1546`. Take `data_context.step2`'s two values
  from that same `meta`. Do not change the keys of the dict it returns (that dict is the record's `w2_input`); hand the two
  values out another way (for example a second return value, or an attribute set by `main` at `:1919-1929`). The record's
  `model_sidecar_sha256` must be the hash of the bytes that were parsed: hash the bytes read at `:1546`, do not reuse the
  second read at `:1583`. Under P4 = recommended, the intersection source reads no sidecar for B161.
- **Build** the object once in `main` before `_seal_records` (or inside it) and add it to `extra` in all three
  `build_pool_record` calls (`:1654-1670`).
- A `none` state never stops Step 6 and never changes its exit code: the pool is sealed as today. Log one line
  `[B161] step1_generation none: <reason>` (logger and stderr, the form of `:1904-1905`, but a warning, not an error).

**Old records** (sealed before B161, no `step1_generation` key) are graded exactly as today: the grader does not read the
key. The write-back treats an absent key as `none`, reason "sealed before B161", and skips and logs it.
**A present but malformed field** (wrong schema, types, a `bound` state with null fields) is also skipped and logged by the
write-back; grading is unchanged.

## The work

**W2 Chapter 13 diagnostics, carry the field.** In `load_sealed_grading` (`chapter_13_diagnostics.py:209`), the graded record
is read once from the ledger by line and line sha256 (`:323-336`, "B133 fix round 1"). From that same `rec`, put
`rec.get("step1_generation")` (or the absent marker) into `sealed_block` under a new key, for example
`"due_record_step1_generation"`, and the graded record's `record_sha256`, `ledger_line` and `line_sha256` beside it. Absent
when no record was read. No second read of the ledger. Do not change anything B193 added in this function (its
`seal_loss_seen` block, after `seal_damaged_after_final`), and do not change `PC.read_ledger` (B183's).

**W3 Chapter 13 orchestrator, the write-back and its switch.** OWNER P10.
- `Chapter13Orchestrator.__init__` (`chapter_13_orchestrator.py:129-145`): new keyword `sealed_write_back='off'`
  (`'off'|'on'`), refused otherwise (the form of `:147-148`). Stored on the instance. Valid only with `pool_source='sealed'`.
- CLI (`:1239-1262`): `--sealed-write-back {off,on}`, default `off`. In the construction (`:1319-1335`) pass it **only when
  `on`**, the form of `:1330-1334`, so code that fakes the class keeps working.
- `run_cycle` (`:308`), the sealed branch (`:359-365`): with the switch off, nothing changes (same `result["steps"]["s140b"]`
  dict, same log line). With it on, and only when `_sg.get("counted_due_new")` is true (OWNER P7), and the carried field is
  `bound`: import `database_system` **inside** this branch (the off path imports nothing; gate G53 patches `sys.modules`,
  `tests/test_grading_link.py:2505-2528`) and call the W4 writer once with the grade and the contributors. Record the outcome
  in `result["steps"]["s140b"]`: `written` (bool), `reason`, `rows_written`, `contributors_skipped`. Every skip (switch on but
  not counted, field none/absent/malformed, no contributor tied) logs one line naming the record sha256 and the reason.
- The legacy branch (`:366-385`) is not changed.
- A write-back failure never fails the cycle and never changes the trigger path (`:424-436`): log it, record it, carry on.

**W4 Database, the append-only table and its writer.** OWNER P6 (recommended: a new table; trial rows are not updated).
- New table, for example `step1_sealed_grade`, one row per (record, target, contributing run and trial): `record_sha256`,
  `ledger_line`, `line_sha256`, `arm_id`, `target_date`, `target_session`, `grading_dataset_sha256`, `grading_version_id`,
  `state`, `membership_hit`, `k_distinct`, `baseline_p`, `generation_id`, `generation_artifact_sha256`, `run_id`,
  `trial_number`, `study_name`, `rows`, `rows_total`, `rows_skipped`, `written_at`;
  `UNIQUE(record_sha256, target_date, target_session, arm_id, run_id, trial_number)`; inserts use `ON CONFLICT DO NOTHING`
  (no overwrite, RF:1871; OWNER P8).
- Created **only by the writer**, inside `BEGIN IMMEDIATE`, re-checked under the lock (the B160 pattern,
  `database_system.py:488-501`; RF:1953 "readers never migrate; only the writer migrates"). Not in `init_database`
  (`:53`), which runs for every reader.
- New method, for example `write_sealed_grade(grade, contributors, ...)`. Per contributor (OWNER P9, recommended: skip that
  contributor, write the others): skip and log when `is_step1_run_id(run_id)` is false (`utils/step1_run_identity.py:15`),
  `trial_number` is null, or no `step1_trial_history` row has that `(run_id, trial_number)` with `run_id_verified=1`.
  Returns rows written and contributors skipped, never raises to the caller (the form of `:556-558`).
- `write_downstream_score` (`:532-558`) is not changed and not called.

**W5 Ranking (a).** `get_best_step1_params` (`database_system.py:560-577`): `ORDER BY trial_score DESC, recorded_at DESC`.
Same `SELECT` columns and same returned keys (`downstream_score` stays in the dict). Update the docstring (`:561`). Its caller
(`window_optimizer_integration_final.py:3443-3456`) is not changed.

**W6 (only if P5 = (i)).** `describe_published_generation` (`window_optimizer_bayesian.py:1478`): add `"run_id":
sc["run_id"]` to each `published_trials` entry (`:1539-1550`). Nothing else in Step 1 changes. If P5 = (ii), W6 is not built
and Step 6 does the reading (state the read path and its hash check in READY).

## Files you change, and who else changes them
| File | Functions | Also changed by B193 / B183 (landed in BASE: build on them) |
|---|---|---|
| `prediction_generator.py` | `PredictionConfig.from_json`; `_w2_input_identity` (hand-out only); `_seal_records`; `main` (`:1919-1929`, `:1988-1999`) | neither. Open elsewhere: B150 (`:688`, `:725-726`), possibly U7: the lead checks the board |
| `chapter_13_diagnostics.py` | `load_sealed_grading` (`:323-336` region, `sealed_block`) | B193: same function, `seal_loss_seen` block (leave it); B183: none (but it changed `PC.read_ledger`, which this function calls) |
| `chapter_13_orchestrator.py` | `__init__`, `run_cycle` (`:359-365`), `main` parser and construction | neither |
| `database_system.py` | new writer and its table; `get_best_step1_params` | neither |
| `window_optimizer_bayesian.py` (W6 only) | `describe_published_generation` | neither; d4 (B166): the lead checks |
| `tests/test_b161_sealed_write_back.py` (new) | all new gates | — |
| `tests/test_grading_link.py`, `tests/test_grading_code_gates.py`, `tests/test_b160_step1_run_identity.py`, `tests/test_step1_b123_published_trial_config.py` (W6) | only where a gate pins the old record key set, the old ORDER BY, or the old entry key set; name each with old and new | — |

**Leave alone:** `pool_contract.py` (all of it: B161 needs no change there), `scripts/stage_release.py`, `agents/` (including
`agents/watcher_loop.py`, OWNER P10), `agent_manifests/`, `miner/`, `write_downstream_score`, the legacy branch of
`run_cycle`, `window_optimizer_integration_final.py`, `utils/run_finalizer.py` (read it; change nothing), every B133/B193/B183
test file except to run it.

A changed gate in an existing file may change only what this brief changes (name it). It may never drop or weaken an
assertion of required behaviour.

## Tests

### First, on BASE (before any edit)
Run every suite under "Tests you may run" once and record each red test by name. That is your red baseline.

### New red-then-green gates (`tests/test_b161_sealed_write_back.py`; red on BASE, green on NEW; show both)
| Gate | Input | Required |
|---|---|---|
| `g1_seal_bound` | scored source; sidecar `data_context.step2.survivors_npz_sha256` = config `published_artifact_sha256`; three `published_trials` | every record (each k, and an abstention) has `state: bound`, the ids, three contributors, `rows_total`; `record_sha256` checks (`grade_record` live mode grades it) |
| `g2_seal_disagree` | the two digests differ | `state: none`, reason names both; seal written; exit code as today; the `[B161]` line in the log |
| `g3_seal_no_step2` | sidecar without `data_context.step2` | per P3 |
| `g4_seal_intersection` | intersection source | per P4 |
| `g5_seal_config_cases` | config absent; not an object; `published_*` null; `published_generation_error` set; `published_trials` empty | `none` with the matching reason; Step 6 behaves as today in each |
| `g6_one_config_read` | replace `optimal_window_config.json` after `from_json` returns, before the seal | the record holds the first read's values, and `upstream_config_sha256` equals the hash in Step 6's B6 inputs |
| `g7_one_sidecar_read` | replace the sidecar after it is parsed, before the seal | `model_sidecar_sha256` is the parsed bytes' hash |
| `g8_old_record` | a ledger record without the key, counted due hit, switch on | grade identical to BASE's; no row; skip logged "sealed before B161" |
| `g9_off_equals_base` | switch off (default and explicit), the G53 fixtures and a counted hit | `result["steps"]["s140b"]` and the log line equal BASE's; `database_system` never imported |
| `g10_on_counted_hit` | switch on, counted due hit, bound, three contributors with history rows | three rows, `membership_hit` true, rows and `rows_total`, grade identity fields equal the grade's |
| `g11_on_counted_miss` | as g10 with a near-only miss | rows with `membership_hit` false; no near-hit value written anywhere |
| `g12_on_not_counted` | ERROR_MISSING; ABSTAINED; ERROR_SEAL_DAMAGED (B133); release record unreadable (`due_unsettled`); `seal_loss_seen` (B193); another arm's grade | no row in any case; each skip logged |
| `g13_rerun` | the same cycle twice on one grading version; then the writer called twice directly | rows once (`counted_due_new` false on the rerun; `ON CONFLICT DO NOTHING` on the direct call) |
| `g14_later_version` | the same record and target graded again on a later version with another result | per P8 (recommended: first stands, later logged) |
| `g15_cumulative_chain` | three generations: run 1 contributes rows; run 2 publishes and contributes none; run 3 contributes | contributors are run 1's and run 3's trials with their row shares; run 2 gets no row (the B123 Run 3 shape) |
| `g16_untied_contributor` | one contributor with `trial_number` null; one with no history row; one with an id that is not `step1_<32 hex>`; one with `run_id_verified=0` | per P9; each skip logged with its reason |
| `g17_join_by_optuna_number` | a contributor whose `row_trial_number` differs from its `trial_number`; history rows exist for both numbers | the row is written for `trial_number` only |
| `g18_malformed_field` | `step1_generation` with a wrong schema; `bound` with a null id; contributors not a list | skip and log; grade unchanged |
| `g19_tampered_field` | edit the field in the ledger after sealing | the grader returns `ERROR_MALFORMED` as today (digest covers it); no row |
| `g20_reader_never_creates` | an old database without the new table: `get_best_step1_params` on it while another connection holds a write lock | returns at once; the table is not created by the reader |
| `g21_first_writers_create_once` | two writers on a database without the table, at once | the table is created once; both inserts land or are skipped by the unique key |
| `g22_rank_trial_score` | rows with `downstream_score` set high on a low `trial_score` (a pre-B160 stamp) | order is by `trial_score`, then `recorded_at`; keys of each dict unchanged; B160's test that NULL scores rank by `trial_score` still green |
| `g23_switch_values` | `sealed_write_back='maybe'`; `on` with `pool_source='legacy'`; CLI `--help` lists the flag | refused at construction / refused / listed |
| `g24_w6_run_id` (W6 only) | a three-generation chain | each `published_trials` entry has its generation's sidecar `run_id`; nothing else in the config changes |

Each gate gets at least one mutant, listed in a `MUTANTS` table in the new file (`tests/test_grading_link.py:386` is the form).
Mutants an attack would try first:
- W1: `bound` without comparing the two digests; comparing the config digest with itself; reading the config or the sidecar a
  second time; `row_trial_number` used as `trial_number`; the field put inside `settings` (changes `config_id`); a `none`
  state that raises or changes the exit code; contributors taken from the newest trial only (option (c)).
- W2: the record read again from the ledger by line number only (without `line_sha256`); the field taken from a record other
  than the graded one.
- W3: write-back on `counted_due` instead of `counted_due_new`; on a non-primary arm; on any `GRADED_*` of `out["new"]`; the
  import moved to module level; the switch default `on`; the skip not logged; an exception out of the writer ending the
  cycle.
- W4: `INSERT OR REPLACE` or an UPDATE; the table created in `init_database`; the history-row check removed; the
  `run_id_verified=1` filter dropped; no `BEGIN IMMEDIATE`.
- W5: `COALESCE` kept; `recorded_at` tie-break dropped; `downstream_score` dropped from the returned keys.

### Must stay as on BASE
Every red test of the baseline stays red with the same failing assertion; if one turns green, stop and report it by name.
G53 (`tests/test_grading_link.py:2654`) stays green unedited. `tests/test_grading_code_gates.py` S1 and S5 (defaults equal
the git HEAD output) stay green: under P1 = "always", S1 compares the canonical prediction file, not the ledger; if S1 or S2
pins the record's key set, change only that line and name it.

### Tests you may run
`tests/test_b161_sealed_write_back.py`, `tests/test_grading_link.py`, `tests/test_grading_code_gates.py --out
<worktree>/logs/b161/gcg`, `tests/test_c13_audit_result_g.py` (with `G_BASE_ROOT` set as its docstring says),
`tests/test_b160_step1_run_identity.py`, `tests/attack_s386a/`, `tests/attack_s388a/`, `tests/attack_s390a/`,
`tests/test_seal_damaged_b133.py`, `tests/test_lost_receipt_b193.py`, `tests/test_b183_ledger_header.py`,
`tests/test_hash_policy_b1_b6.py`, `tests/test_hash_fields_b7_b9_b10_b11.py --out <worktree>/logs/b161/hf`; with W6 also
`tests/test_step1_b123_published_trial_config.py`. Read each docstring first; if one would start a real coordinator, Step 1
run, WATCHER or fleet, do not run it and name it in READY for the lead's proof.

## Proof scope (for the lead, after the attack)
Targeted proof (CLAUDE.md proof routine): every test file that imports or names a changed path, plus `docs/PROOF_CORE_LIST.md`,
in NEW, against the BASE cache. At BASE, test files naming `prediction_generator`, `chapter_13_orchestrator`,
`chapter_13_diagnostics` or `database_system`: 52; with `window_optimizer_bayesian` (W6): 66
(`/bin/grep -rlE "\b(<names>)\b" tests --include=*.py | wc -l`). Plus the new test file. `scripts/todo_landing_check.py`
always in NEW.

## Limits to state in READY (by name)
- L1: Under P3/P4 as recommended, nothing is written back on WATCHER's default route (Step 2 off, row B35; Step 6
  intersection) until those change. The switch is not wired into the loop (P10).
- L2: Only the due draw's counted grade is written back (P7); draws graded in a back-fill are not.
- L3: Step 6 trusts the config's description of the published generation (its hash is recorded); it does not re-read the
  accumulator (under P5 (i)).
- L4: Two generations with equal NPZ bytes (a run that published and contributed nothing) are not told apart by the digest;
  the record names the newest, and its contributors are read from that generation's `published_trials`.
- L5: Each record copies the contributors list; a long-lived cumulative generation makes each ledger line longer.
- L6: Pre-B160 `downstream_score` stamps in a live database stop affecting the Route B pick once W5 lands; their count on
  VM101 is not read (row B160's untraced point).
- L7: Credit is shared, not assigned: every contributing trial gets the same grade, with its row share (ruling, option (b)).
- L8: Nothing reads the new table yet; ranking on it is row B180.

## Deliver, in `docs/drafts/b161_build_20261222/`
- `package_b161.diff`: the whole change against BASE_SHA, checked by `git apply --check` in a fresh `git clone --shared`.
- `READY_b161.md` (at most 220 lines): `## Prior record` first (cite `PRIOR_RECORD_b161.md`; add only what you found new); a
  `Base:` line with the full sha; per part W1-W6: what changed, `file:line` old and new, its gates; the red baseline and the
  NEW result per suite (names, not only counts); red-then-green evidence; mutants killed or survived; test files changed and
  why; the owner points applied (answer or recommendation, which); limits L1-L8 and any new ones; scratch and proof folders
  (or "none"); "For the owner"; "Stopped on".
- `SHA256SUMS` over every file of the folder and every changed or new repo file, not listing itself.

Stop when the folder is written. Report in READY, not in chat.

## Who builds it (for the lead and the owner; OWNER P12)
**Recommendation: a Claude build agent.** Reasons: five production files across three steps (Step 6, Chapter 13, the Step 1
database, and with W6 a Step 1 file); behaviour that must line up with B133's and B193's grading rules (`counted_due_new`,
governing grades, `due_unsettled`, `seal_loss_seen`); the one-read rule on two inputs inside long functions; about 24 gates
with mutants; and a dozen suites, two of which need set-up arguments. Gemini's guarded launcher (four tools, named files only,
no network, named suites) can hold a closed unit: W4 + W5 alone (one file, `database_system.py`, gates g13 direct call,
g16-g17, g20-g22, and `tests/test_b160_step1_run_identity.py`) fits it. The rest does not, because its correctness depends on
reading B133/B193 code paths the builder must not edit.
