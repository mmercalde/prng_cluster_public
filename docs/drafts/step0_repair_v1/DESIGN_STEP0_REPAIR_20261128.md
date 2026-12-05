# Design: Step 0 (TRSE) repair, behaviour unchanged (F1, F2, F3, identity, write-back logger)

Team Alpha task agent, 2026-11-28. DESIGN ONLY. No tracked file was changed, nothing was committed,
pushed or launched. No suite was run, no GPU, no rigs, no ssh. Worktree HEAD `f0d99df`. The main tree
`/home/michael/distributed_prng_analysis` was read, not written.

## Prior record

### Searches run

This design reuses the prior record `docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md`
(searches 1 to 10 at its `:9-28`, covering `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`,
`docs/exchange/` in both trees, `docs/LEADS.md`, `docs/BACKLOG.md`, `docs/TODO_CONSOLIDATED.md`,
`docs/*_AUDIT.md`, `docs/drafts/**`, the owner rulings and git history). Those searches were not redone.
One correction to that record is applied here: the Chapter 13 regime trigger needs window decay AND
survivor churn (`chapter_13_triggers.py:296`, `window_decay > decay_threshold and survivor_churn >
churn_threshold`), not "or" as the record's `:172` says.

Searches added this session (worktree unless marked (main)):

1. `/bin/grep -rIln "trse_context\|confirmed_windows" --include=*.py --include=*.json --include=*.sh .`
   outside `docs/` (all readers and writers; list in section 1.4).
2. `/bin/grep -rIln -i trse --include=*.py --include=*.sh .` outside `docs/`, `apply_*`, `tests/`.
3. `/bin/grep -rIn "trse.json\|trse_step0" tests/ scripts/`.
4. `/bin/grep -n` over `agents/watcher_agent.py` for `check_output_freshness`, `args_map`, `lottery_data`,
   `_P05_DATASET_PARAM_KEYS`; over `miner/dataset_authority.py` for the frozen identity fields.
5. `/bin/grep -rIn -i identity docs/TRSE_STEP0_AUDIT_v1.md docs/TEAM_ALPHA_TRSE_FIX_PROPOSAL.md` (no hits).
6. `ls docs/drafts | grep -i step0` (only `step0_record_v1`).
7. (main) read-only stat and JSON read of `trse_context.json`, `daily3.json`, `daily3_current.json` and the
   version file `daily3-20260801T145551443433Z-513648160d35.json`.
8. Read `docs/TODO_CONSOLIDATED.md:68-72`, `:207-218`; `tests/test_chapter1_p0_corrections.py:412-426`.

### Documents that decide, authorise, schedule or record this subject

| Doc | Where | What it holds |
|---|---|---|
| prior record (above) | whole | the record this design rests on |
| `docs/TRSE_STEP0_AUDIT_v1.md` | section 8, F1 to F6 | the six findings |
| `docs/TEAM_ALPHA_TRSE_FIX_PROPOSAL.md` | section 3.1 to 3.5; section 4; section 5 | F1 option (a); F2 separate artifact preferred; F3 ordering constraint; F1, F2, F3 must land together |
| (main) `logs/e2e_session/OWNER_DIRECTION_step0_before_item6_20261128.txt` | `:1-3` | owner: Step 0 settled before item 6; package A is verify only |
| (main) `logs/e2e_session/BETA_POSITION_step0_F1_20261128.txt` | `:1-4` | Beta: NO OBJECTION to removing the three keys; trse_step0.py unchanged for F1; keep skip_on_fail; verify WATCHER builds a valid command and the artifact is written; coordinate F1 with F2 and F3 |
| `docs/TODO_CONSOLIDATED.md` | `:70`, `:209`; `:216`; `:217` | undefined `logger` (line since moved to `window_optimizer.py:1237`); Rules B and C decision (REVIEW); `confirmed_windows` analysis (OWNER) |
| `docs/CLAUDE_CODE_REPORT_WATCHER_SAFETY_REPAIRS.md` | `:209` | open item: a failed Step 0 leaves a stale context that Step 1 reads |
| `tests/test_chapter1_p0_corrections.py` | `:416-420` | records that an empty `trse_context_file` falls back to the live `trse_context.json` in the write-back |
| `docs/PROJECT_FILE_CATALOG.md` | `:259` | fix proposal AWAITING RULING (status line to update at landing) |
| `docs/PIPELINE_BEHAVIOUR_MODEL.md` | `:199-201` | F1 AWAITING RULING (status line to update at landing) |

### Labels for each item this document raises

| Item | Label |
|---|---|
| F1 manifest edit | ALREADY RECORDED (`TEAM_ALPHA_TRSE_FIX_PROPOSAL.md` 3.1; Beta position file) |
| F2 separate history artifact | ALREADY RECORDED (proposal 3.2, "Preferred") |
| F2 freshness by input identity, not calendar age or mtime | NEW as a design; the scope is the owner's, reviewed by Beta (brief) |
| F2 Step 1 rejects a context from a different dataset | ALREADY RECORDED as a concern (`WATCHER_SAFETY_REPAIRS.md:209`; proposal 3.2 staleness guard); identity test instead of an age test is NEW |
| F3 history survives a refresh | ALREADY RECORDED (proposal 3.3; audit F3) |
| Entries labelled as sieve-search configurations, not predictive success | NEW (brief) |
| Context identity block (dataset, cutoff, generation time) | NEW (brief) |
| Undefined `logger` | ALREADY RECORDED (`TODO_CONSOLIDATED.md:70`, `:209`) |
| Under WATCHER the live context reads STALE today (section 1.2) | NEW as a measured fact; the risk it creates is ALREADY RECORDED (proposal 4) |
| Partition path treats an empty `trse_context_file` as the default file | ALREADY RECORDED for the write-back (`tests/test_chapter1_p0_corrections.py:418-420`); for the partition Rule A reader it is NEW as a written fact. Not changed here |
| Two switches (Step 0 before a regime re-run; Rule A cap on or off), F4, F6, Rules B and C, any Step 0 hit-rate test | out of scope, later work only (brief) |
| Any change to Rules B or C or to `skip_on_fail` | would CHANGE A RULING; none is proposed |

### Not searched

The host outside the two trees; ser8 archives; the private repository; project files not in the repository
(including `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`); chat with the owner; Beta output not yet in
`docs/exchange/from_beta/`; run trees other than the main tree (they may hold their own copies of
`trse_context.json`, `docs/drafts/anchor_v1/RUNBOOK_RUN_I_20261123.md:580-583`).

---

## Headline

1. **Null first.** Nothing here was executed beyond one argparse check and an AST check. Every behaviour claim
   below is by reading, with file:line, unless marked measured.
2. **Today, under WATCHER, the live context already reads STALE** (section 1.2). So landing F1 alone would make
   the first `--start-step 0` run recompute and overwrite `trse_context.json`, erasing the 20
   `confirmed_windows`. This confirms Beta's ordering requirement with the current file state.
3. **Recommendation:** one design for F2 and F3 together. Step 1 stops writing into `trse_context.json` and
   writes its history to a separate file beside it; Step 0 stamps an identity block; freshness (WATCHER and the
   script) compares identity, not mtime; Step 1's two readers share one loader that refuses a context whose
   dataset identity does not match the run's frozen dataset. Rule A text stays byte-identical in both paths.
4. **The one parity cost:** the live context has no identity block, so under the strict loader it would be
   refused and Rule A would turn off. Parity therefore needs one Step 0 refresh on the current dataset at
   landing, checked field by field against the live file (Owner question 1).

---

## 1. As-built facts each change rests on

### 1.1 Step 0 command path (F1)

- WATCHER maps step 0 to `trse_step0.py` and `trse.json` (`agents/watcher_agent.py:413`, `:424`).
- It loads `default_params` from the manifest (`agents/watcher_agent.py:2019-2031`), starts
  `final_params` from them, and merges caller params only for keys the manifest declares
  (`:2033-2042`).
- The dataset keys (`lottery_file`, `lottery_data`, `lottery_history`) are rewritten from the bare
  `daily3.json` to the run's frozen absolute version path (`:499`, `:2099-2108`).
- With `arg_style` named and no `args_map`, every key becomes `--key-with-hyphens value`; booleans become
  bare flags, None and empty strings are dropped (`:2401-2450`).
- `trse.json` `default_params` holds `window_size`, `stride`, `trse_context` (`agent_manifests/trse.json:17`,
  `:18`, `:21`). `trse_step0.py` accepts only `--lottery-data`, `--output`, `--k-clusters`,
  `--recommended-window-size`, `--force`, `--quiet` with strict `parse_args` (`trse_step0.py:807-817`).
  Reproduced exit 2 (prior record `:167-169`).
- Measured this session: `trse_step0.parse_args(['--lottery-data','/abs/v.json','--output','trse_context.json',
  '--k-clusters','5','--recommended-window-size','8'])` returns a Namespace with no error. That is the argv
  WATCHER would build after F1.
- Failure handling: an explicit failure takes the skip path when the manifest has `skip_on_fail`
  (`agents/watcher_agent.py:1116-1118`, `:1171-1185`), and `trse.json:12-13` sets it.

### 1.2 How WATCHER decides Step 0 freshness (F2)

- `check_output_freshness` (`agents/watcher_agent.py:969-997`): reads `required_inputs` and `primary_output`
  from the manifest via `get_step_io_from_manifest` (`:930-966`), which resolves each input through
  `p05_resolve_dataset_path` (`:963-964`), so `daily3.json` becomes the frozen version file
  (`:914-927`). Fresh means the output mtime is newer than every input mtime (`:992-997`). It is generic, used
  for every step at `:1988`.
- Fresh and not step 1: the step is skipped (`:2005-2012`). Step 1 alone already ignores file times
  (`:1996-2004`); that is the pattern a Step 0 branch would follow.
- `--force-step` bypasses the check (`:1981-1984`).
- **Measured, (main), read-only stat:** `trse_context.json` mtime 2026-07-31 18:56:13; the version file
  `daily3-20260801T145551443433Z-513648160d35.json` mtime 2026-08-01 07:55:51; `daily3.json` mtime
  2026-03-04. So against the version file the context is older, and by `:992-996` WATCHER reports
  `STALE` [UNVERIFIED by execution]. Today a `--start-step 0` run would execute Step 0, hit F1 (exit 2), skip,
  and Step 1 would read the old context.
- `trse_step0.py` has its own mtime freshness check, separate from WATCHER's: if the output is newer than
  `--lottery-data` it prints "fresh" and returns 0 without recomputing (`trse_step0.py:824-844`). Under WATCHER
  `--lottery-data` is the version path (Aug 1), so after F1 alone the script would recompute and call
  `save_context` (`:868`), a plain overwrite (`:795-800`). That erases the 20 entries (F3).
- A default WATCHER run starts at step 1 and never enters Step 0 (prior record `:164`;
  `agents/watcher_agent.py:3036`, `:3846`).

### 1.3 How Step 1 reads the context and applies Rule A

- Bayesian path loader `_load_trse_context` (`window_optimizer_bayesian.py:36-58`): empty path returns None
  (`:41-42`); absent file returns None; version guard 1.15 or later (`:49-54`); no age or identity guard.
- Bayesian Rule A (`window_optimizer_bayesian.py:653-693`): if `regime_type == short_persistence`, type
  confidence 0.70 or more and `regime_stable`, `max_window_size = max(min+1, min(32, max))` (`:666-675`).
  Rules B and C print only (`:681-691`). No context prints "No context found ... default bounds" (`:693`).
- Partition path (`window_optimizer_integration_final.py:3002-3046`): its own inline loader and a copy of Rule A
  (`:3024-3033`). An empty `trse_context_file` falls back to `trse_context.json` (`:3008`), unlike the bayesian
  path. Partition workers are `multiprocessing.Process` with start method forced to fork
  (`window_optimizer_integration_final.py:3276`, `:3325`), so they inherit the parent's module state.
- Step 1 freezes its dataset before any search: `_dsauth.run_start_dataset_gate(...)` returns `_p05_frozen`,
  and `args.lottery_file` becomes the frozen absolute path (`window_optimizer.py:2079-2099`). The freeze is a
  process global readable with `dataset_authority.get_frozen_dataset()` (`miner/dataset_authority.py:626-629`).
  `FrozenDataset` carries `sha256`, `size_bytes`, `record_count`, `version_id`, `first_draw`, `last_draw`,
  `dataset_lineage_id` (`miner/dataset_authority.py:228-251`).
- Step 1 flag `--trse-context`, default `trse_context.json`, "Pass empty string to disable"
  (`window_optimizer.py:1660-1663`), passed through at `:2121`; Step 1 manifest passes it
  (`agent_manifests/window_optimizer.json:262`).

### 1.4 Every reader and writer of `trse_context.json`

| File:line | Role |
|---|---|
| `trse_step0.py:784-792` `load_context` | reader (own freshness check `:824-844`) |
| `trse_step0.py:795-800` `save_context`, called `:868` | **writer** (Step 0; plain overwrite) |
| `window_optimizer.py:1208-1237` | **writer** (Step 1 write-back of `confirmed_windows`; read-modify-write; cap 50 at `:1231`; path falls back to `trse_context.json` when the flag is empty, `:1212`) |
| `window_optimizer_bayesian.py:36-58`, `:653` | reader (Rule A, bayesian path) |
| `window_optimizer_integration_final.py:3005-3046` | reader (Rule A, partition path) |
| `agents/watcher_agent.py:969-997` via `agent_manifests/trse.json:7` | reads mtime only (freshness) |
| `agents/watcher_agent.py:1151-1185` via `trse.json:8`, `:24` | reads existence and content (file_exists evaluation) |
| `agent_manifests/window_optimizer.json:262` | names the path for Step 1 |
| `agents/pipeline/pipeline_step_context.py:68-70` | names the path (description, expected output) |
| `step0_heuristic_validation.py:10` | docstring mention; imports `trse_step0` functions, does not read the file |
| tests (`tests/test_chapter1_p0_corrections.py:422-433`, `tests/test_miner_skip_switch.py:1030`, `tests/test_step1_screen.py:217`, `:250`, `:269`, `tests/test_window_anchor_brief2.py:224`, `:347`, `tests/phase6/sampler_control_arm.py:263`) | pass an absent path so no context is read |
| `tests/test_watcher_safety_repairs.py:191`, `:292` | synthetic step 0 manifest; reads real `trse.json` for `skip_on_fail` only |
| `apply_s136_*`, `apply_s139b_*`, `apply_s140*`, `apply_s142b_*`, `apply_s152_*` | old one-shot patch scripts; not run paths |

Nothing reads `confirmed_windows` (audit F3; search 1 found no reader).

### 1.5 The live file (main tree, read-only)

`trse_version 1.15.1`, `timestamp 2026-03-13T12:10:27.540969+00:00`, `n_draws 18068`, `regime_type
short_persistence`, `regime_type_confidence 0.8275`, `regime_stable True`, 20 `confirmed_windows` (first
2026-03-14T12:13:50, last 2026-05-01T16:05:11). No dataset identity field (key list read this session). The
current dataset: `daily3_current.json` names version `daily3-20260801T145551443433Z-513648160d35`, sha256
`513648160d356617...`, 18,068 records, last draw 2026-02-26 midday; `daily3.json` has the same sha256 prefix
(measured). So the live context was very likely built on the same draws, but the file cannot prove it.

### 1.6 The undefined logger

`window_optimizer.py:1237` calls `logger.warning` inside the write-back `except`. AST check this session: no
module-level `logger` and no `import logging` in `window_optimizer.py` (measured). A failed write-back would
raise NameError from inside the handler and stop Step 1 after the config was saved (`:1203-1206`) but before the
train and holdout split (`:1239`) [UNVERIFIED by execution].

### 1.7 Determinism of Step 0

The only randomness found is `KMeans(..., random_state=42, n_init=10)` (`trse_step0.py:221-227`). So the same
draws, parameters and library versions should give the same regime fields [UNVERIFIED: not run; the live file
was built 2026-03-13 and the library versions then are not recorded].

---

## 2. Options for F2 and F3, with a recommendation

### F2: Step 1's write-back must not refresh Step 0; freshness by input identity

**F2-A (recommended). Separate history file, identity block, identity freshness, one shared loader.**
- Step 0 alone writes `trse_context.json`, with a new `context_identity` block (section 3).
- Step 1 writes its history to a separate file beside the context and never opens the context for writing.
- WATCHER decides Step 0 freshness by comparing the context's identity with the run's frozen dataset and the
  Step 0 params, not mtime. `trse_step0.py`'s own check does the same.
- Both Step 1 readers call one loader that returns None (default bounds) when the identity does not match the
  run's frozen dataset.
- Files: new `trse_context_io.py`; `trse_step0.py`; `window_optimizer.py`; `window_optimizer_bayesian.py`;
  `window_optimizer_integration_final.py`; `agents/watcher_agent.py`.
- Readers that must change: the two Rule A loaders; WATCHER freshness for step 0; the script's own check.
- Live file: stays as is until the first refresh. Under the strict loader it is refused (no identity), so
  Rule A is off until Step 0 is refreshed on the current dataset (Owner question 1).

**F2-B. One shared file, identity freshness.** Step 1 keeps appending into `trse_context.json`; freshness
reads the identity block, not mtime; Step 0 merges the old `confirmed_windows` on save.
- Files: `trse_step0.py`, `agents/watcher_agent.py`, the two loaders, `window_optimizer.py` (logger only).
- Readers: same as F2-A.
- Live file: same as F2-A.
- Against it: two writers remain on one file (Step 1 read-modify-write against a Step 0 rewrite), the mtime
  stays meaningless, and the context's bytes change on every Step 1 run, so "same context" cannot be shown by
  hash. This is the root cause the proposal names (`TEAM_ALPHA_TRSE_FIX_PROPOSAL.md` 3.2, "one file serves two
  owners").

**F2-C. Keep mtime, restore it.** Step 1 puts the old mtime back with `os.utime` after the write-back.
- Files: `window_optimizer.py` only.
- Fails the scope: freshness stays calendar and mtime based, and a failed refresh still leaves a context of a
  different dataset passing as current. Listed for completeness only.

### F3: `confirmed_windows` must survive a refresh

**F3-A (recommended, pairs with F2-A). Separate history file with a one-time carry of the old entries.**
- History file path is derived from the context path (`<context path without .json>_confirmed_windows.json`;
  default `trse_context_confirmed_windows.json`), so no new flag and no manifest change.
- Before Step 0 overwrites a context, and before Step 1 appends, one idempotent helper copies any
  `confirmed_windows` found in the existing context into the history file, tagged
  `source: legacy_trse_context`, with identity fields null (not guessed). Keyed on the entry `timestamp`, so a
  second carry adds nothing.
- Live file: the 20 entries are copied byte-for-byte (as JSON values) into the history file the first time
  either writer runs. The refreshed context no longer holds `confirmed_windows`.

**F3-B (pairs with F2-B). Merge inside the context.** `save_context` reads the old file and carries
`confirmed_windows` into the new context. Live file: the 20 entries stay in `trse_context.json`. Against it:
the entries then sit under a context whose identity is the new dataset, unless each entry is stamped.

**F3-C. Archive on refresh.** Step 0 renames the old context into `trse_context_archive/<timestamp>.json`
before writing. Live file: kept whole in the archive. Against it: history is split across many files; a merge
is still needed for anyone to read it; Step 1 still writes into the context (F2 not solved).

**Recommendation: F2-A with F3-A.** It is the proposal's preferred route (3.2, 3.3), it gives the context one
writer so its bytes and hash mean one thing, and it is the only option where "same context, same bounds" can be
checked by a file hash.

---

## 3. Exact proposed edits, per file (list, not code)

### 3.1 `agent_manifests/trse.json` (owner-landed; F1)
1. Delete line 17 (`"window_size": 400,`).
2. Delete line 18 (`"stride": 50,`).
3. Delete line 21 (`"trse_context": "trse_context.json"`).
4. Line 20 becomes `"recommended_window_size": 8` (drop the trailing comma).
5. Nothing else changes: `required_inputs`, `primary_output`, `evaluation_type`, `skip_on_fail`,
   `skip_on_fail_reason`, `success_condition`, `version`, `notes`, and the four kept params
   (`lottery_data`, `output`, `k_clusters`, `recommended_window_size`) stay as they are.
6. `trse_step0.py` is not changed for F1 (Beta position `:2`).

### 3.2 New `trse_context_io.py` (repo root; shared by Step 0, Step 1, WATCHER)
1. `dataset_identity(path)`: sha256 of the file bytes, size, record count, first and last record's `date` and
   `session`, `version_id` taken from the basename when it matches the version grammar (else null), and the
   absolute path as provenance only (not compared). No path is hardcoded.
2. `build_context_identity(dataset_identity, k_clusters, recommended_window_size, trse_version, generated_utc)`:
   returns the block `{schema: "trse_context_identity.v1", dataset: {...}, historical_cutoff: {date, session}
   of the last record, params: {k_clusters, recommended_window_size}, trse_version, generated_utc}`.
   `generated_utc` is the same value as the context's existing `timestamp` (`trse_step0.py:709`).
3. `context_matches(ctx, dataset_identity, params=None)`: returns (bool, reason). Match means the block exists,
   `dataset.sha256` equals, `record_count` equals, `historical_cutoff` equals, and, when `params` is given, the
   params equal. Reasons are fixed strings: `NO_IDENTITY`, `DATASET_SHA_MISMATCH`, `CUTOFF_MISMATCH`,
   `PARAMS_MISMATCH`.
4. `load_accepted_context(path)`: the one loader for both Rule A paths. Same order as today: empty path, absent
   file, unreadable, version below 1.15 all return None with today's messages. Then, if
   `dataset_authority.get_frozen_dataset()` is not None, compare its `sha256`, `record_count` and `last_draw`
   with the block; on mismatch print `[TRSE] context refused (<reason>): built on <cutoff>, run dataset
   <cutoff> - running Step 1 with default bounds` and return None. If no dataset is frozen in the process
   (direct API callers and tests), behave as today and print that identity was not checked.
5. `history_path_for(context_path)`: the derived path of section 2 F3-A.
6. `carry_legacy_windows(context_path, history_path)`: idempotent carry of section 2 F3-A.
7. `append_history_entry(history_path, entry)`: read, append, write to a temp file in the same directory, then
   `os.replace`. File shape: `{schema: "trse_confirmed_windows.v1", meaning: "Step 1 best sieve-search
   configurations that had bidirectional survivors. Not a measure of prediction-pool hit rate and not validated
   predictive success. Nothing reads this file today.", entries: [...]}`.
8. `write_json_atomic(path, obj)`: temp file plus `os.replace`.

### 3.3 `trse_step0.py` (F2, F3, identity; not F1)
1. In `main`, replace the mtime freshness check (`:824-844`) with: if not `--force` and the existing context
   matches `dataset_identity(--lottery-data)` and the current `--k-clusters` and `--recommended-window-size`,
   print the same "fresh" and COMPLETE lines and return 0. Otherwise recompute.
2. In `run_trse_multiscale` or right after it in `main`, add `context_identity` to the context dict. No existing
   key is changed or removed; `trse_version` stays `1.15.1`.
3. Before `save_context` (`:868`), call `carry_legacy_windows(args.output, history_path_for(args.output))`.
4. `save_context` (`:795-800`) writes through `write_json_atomic`; the printed line stays the same.
5. Argparse (`:807-817`) unchanged.

### 3.4 `window_optimizer.py` (F2, F3, logger)
1. Write-back block (`:1208-1237`): keep the same trigger (context path as today at `:1212`, file exists,
   `bidirectional_count > 0`) and the same entry fields (`:1217-1226`). Stop writing `trse_context.json`
   (remove `:1228-1233`). Instead call `carry_legacy_windows` then `append_history_entry` on
   `history_path_for(_trse_path)`.
2. Add to each new entry: `record_kind: "step1_sieve_search_configuration"`, `dataset` =
   `dataset_identity(lottery_file)` of Step 1's own dataset, `context_generated_utc` and
   `context_dataset_sha256` from the context read, and `context_accepted` (bool) with the refusal reason
   from `context_matches`.
3. Change the printed line (`:1234-1235`) to name the history file.
4. Replace `logger.warning(...)` at `:1237` with `print(f"   [TRSE] confirmed_windows update failed
   (non-fatal): {_e}", flush=True)`. No `logging` import is added; the file uses `print` throughout, and a
   flushed print survives the stdout swap noted for the sieve worker import.

### 3.5 `window_optimizer_bayesian.py` (F2)
1. `_load_trse_context` (`:36-58`) becomes a thin call to `trse_context_io.load_accepted_context`, same
   signature, same return type.
2. Lines `:645-693` (Rule A, Rules B and C, messages) unchanged byte for byte.

### 3.6 `window_optimizer_integration_final.py` (F2)
1. Replace the inline load and version guard (`:3005-3014`, `:3038-3046`) with one call to the shared loader,
   passing `_trse_path` computed exactly as `:3008` does today (the empty-string fallback is kept as is; see
   Out of scope).
2. The Rule A block (`:3015-3037`) and its messages unchanged byte for byte. The `except` stays non-fatal.

### 3.7 `agents/watcher_agent.py` (owner-landed; F2)
1. Add `check_step0_context_identity()`: load `trse.json`, read `primary_output`, compare its
   `context_identity` with `p05_freeze_dataset()` (sha256, record count, last draw) and with the manifest's
   `k_clusters` and `recommended_window_size` (after any caller override from `:2033-2042`), via
   `trse_context_io.context_matches`. Returns the same `(is_fresh, reason, is_hard)` triple as
   `check_output_freshness`.
2. In `run_step`, where `check_output_freshness(step)` is called (`:1988`), use the new function for step 0
   only. Hard failures (missing manifest, missing input) stay as today (`:976-983`). `--force-step 0` still
   bypasses (`:1981-1984`).
3. Nothing else: no change to `default_params` loading (`:2019-2042`), the command builder (`:2401-2450`),
   `skip_on_fail` handling (`:1116-1118`, `:1171-1185`) or `check_output_freshness` for other steps.

### 3.8 Docs at landing (not owner-landed)
`docs/TODO_CONSOLIDATED.md:70`, `:209` (logger closed); `docs/PROJECT_FILE_CATALOG.md:259` and
`docs/PIPELINE_BEHAVIOUR_MODEL.md:199-201` (F1, F2, F3 status); the session handoff.

### Out of scope (later work only)
- The switch to run Step 0 before a Chapter 13 regime re-run (`chapter_13_triggers.py:296-302`, `:455`).
- The switch for the Rule A cap on or off (`window_optimizer_bayesian.py:671`, `window_optimizer_integration_final.py:3029`).
- F4 (`consistent_with_known_skip`), F6 (`recommended_window_size` unused), Rules B and C.
- Any hit-rate test of Step 0; the learning loop judges, not Step 0.
- Making an empty `trse_context_file` disable the partition path and the write-back the way the flag help
  says (`window_optimizer.py:1663` against `:1212` and `window_optimizer_integration_final.py:3008`). It is a
  behaviour change and is left as is.

---

## 4. What stays byte-identical in behaviour, and how a test shows it

| Behaviour | Stays the same because | Test that shows it |
|---|---|---|
| Rule A decision and new max, bayesian path | `:645-693` untouched; loader returns the same dict for a matching context | Control: HEAD `f0d99df` in a separate worktree. Same synthetic dataset, same context (with identity block added for the patched side), same `SearchBounds`. Compare `bounds` fields and the `[TRSE]` lines; equal |
| Rule A, partition path | `:3015-3037` untouched; loader shared | same test with `n_parallel=2` and a fork child; compare each partition's `_local_bounds` |
| No context | loader returns None in the same cases with the same message | absent path, empty path (bayesian), version 1.14: same output as control |
| Rules B and C stay logged only | `:681-691` untouched | grep the printed lines; equal to control |
| `skip_on_fail` path | WATCHER lines not touched | the R-1 test `tests/test_watcher_safety_repairs.py` reading the real `trse.json` (`:292`) still finds `skip_on_fail: true` |
| Step 0 regime fields | analysis code untouched; only a key is added | run patched and control Step 0 on the same small dataset with `--force`; all keys except `timestamp`, `elapsed_seconds`, `context_identity` equal |
| Step 1 entry fields | same ten fields as `:1217-1226`, more added | compare the first ten fields with the control's appended entry |
| Diff shape | proof by inspection | `git diff -U0` shows no hunk inside `window_optimizer_bayesian.py:660-693` or `window_optimizer_integration_final.py:3015-3037` |

Parity of the live main tree is a separate check, at landing: refresh Step 0 once on the current version and
compare `regime_type`, `regime_type_confidence`, `regime_stable`, `n_draws` with the live file. If all four
match, Rule A's decision is unchanged and Step 1's bounds stay `[6, 32]` (prior record `:178-179`). If any
differ, stop and report to the owner before landing (Owner question 1).

---

## 5. Gates, mapped to Beta's list

| Beta requirement (`BETA_POSITION_step0_F1_20261128.txt`, brief) | Gate |
|---|---|
| F1: WATCHER builds an accepted command | G1: build the Step 0 argv through WATCHER's real builder (`inspect.signature` first) with the real edited `trse.json` and a stub runner; assert argv is exactly `--lottery-data <abs version path> --output trse_context.json --k-clusters 5 --recommended-window-size 8`; feed it to `trse_step0.parse_args`; no error |
| F1: the artifact is written | G2: run `trse_step0.py` with that argv on a small synthetic dataset under `data/`; exit 0; the file exists, passes `evaluate_file_exists`, and holds `context_identity` |
| keep all supported params, keep skip_on_fail | G3: JSON diff of `trse.json` shows exactly three keys removed |
| F2: a Step 1 write-back cannot refresh Step 0 | G4: record the context's sha256 and mtime; run the Step 1 write-back; both unchanged; history file has one more entry; `check_step0_context_identity()` gives the same answer before and after |
| F2: freshness by identity, not calendar | G5: synthetic: context with matching identity and an old mtime reads fresh; context with a mismatched sha256 and a new mtime reads stale; a changed `k_clusters` reads stale |
| F3: history survives a refresh | G6: context with 20 legacy entries; Step 0 `--force`; history holds the 20, equal as JSON values, tagged `legacy_trse_context`; a second refresh adds none |
| identity is right | G7: `dataset.sha256` equals `sha256sum` of the file read; `record_count` equals `n_draws`; `historical_cutoff` equals the last record; `generated_utc` equals `timestamp`; the alias and the version path give the same sha256 |
| failure keeps the fallback | G8: synthetic Step 0 failure (unreadable dataset, exit 1) through WATCHER: skip path taken; a context built on another dataset is present; Step 1 loader refuses it with `DATASET_SHA_MISMATCH` and bounds equal the default; with no context at all, today's message |
| default parity | G9: the section 4 tests, both paths, against the control worktree |
| logger | G10: make the history path a directory so the write fails; no NameError; the message prints; Step 1 continues to the split |

Each gate is a synthetic trigger on a gated path (CLAUDE.md section 1 rule 7). An agent runs only the suites
it touched; the full list runs once in the lead's fresh-copy proof (CLAUDE.md "API-credit agents").

---

## 6. Owner-landed files

- `agent_manifests/trse.json` (F1; `agent_manifests/` is hand-landed).
- `agents/watcher_agent.py` (F2 freshness branch; hand-landed).
- The other files (`trse_context_io.py`, `trse_step0.py`, `window_optimizer.py`,
  `window_optimizer_bayesian.py`, `window_optimizer_integration_final.py`, tests) are landed by the owner's
  normal commit. WATCHER is on the launch path, a before-commit Beta review class (CLAUDE.md "Beta reviews").
- The one Step 0 refresh of the main tree's context at landing is an owner action (CPU only, about 5 s per the
  timeout note at `agents/watcher_agent.py:3976`, per the prior record `:189`).

Landing order: all of section 3 in one landing. F1 must not land without F3 (section 1.2 shows the first run
would erase the 20 entries).

---

## 7. Open questions for the owner

1. **Parity at landing.** The live context has no identity, so the strict loader would refuse it and turn
   Rule A off. Do you approve one Step 0 refresh on the current dataset at landing, with the four-field check of
   section 4, and a stop if it does not match? The alternative is to accept a context with no identity block
   when its `n_draws` equals the run's record count, with a warning (weaker: a different dataset of the same
   length would pass).
2. **Other run trees.** Run trees that copied the old context (`RUNBOOK_RUN_I_20261123.md:580-583`) would also
   lose Rule A under the strict loader until refreshed. Refresh them, or leave them as they are?
3. **History cap.** Today the history keeps the last 50 entries (`window_optimizer.py:1231`). In the new file,
   keep that cap or keep every entry?
