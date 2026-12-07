# READY: item 7 Lane 1, fix pass 3 for attack 5 (s109p, 2026-12-06)

Task `s109p-item7-fixpass3`, kind build. Folder `/home/michael/tfm_worktrees/s109p` (= `/mnt/scratch/tfm_worktrees/s109p`),
cloned `--shared` from `/home/michael/distributed_prng_analysis` at `1637ebe`. Nothing was committed, pushed or relayed.
No GPU (`CUDA_VISIBLE_DEVICES=` etc. empty in every lane), no pipeline, no W/G self-tests. `/tmp/agent_halt` was not
touched (309 bytes, Dec 6 02:45, before and after). `~/bin/tfm_state_backup.sh` was read only (sha256
`8522f250…487e` before and after). Every write was inside my folder (TMPDIR, `--basetemp`, lanes in `tmp/`).
No real draw value was read or printed; all data are synthetic fixtures.

## Prior record

- **Searched:** `docs/drafts/item7_v1/` (s109n's set laid in my clone), s109n's `READY_ITEM7_FIXPASS2_20261206.md`,
  s109z's `ATTACK5_ITEM7_FIXPASS2_20261206.md`, `docs/TODO_CONSOLIDATED.md` (read only, not edited).
- **Terms:** `ATTACK5`, `A5-`, `FIXPASS3`, `governed_config`, `CALIBRATION_RUN`, `DICT_FREE_KEYS`, `requests.jsonl`.
- **Result:** no fix pass 3 and no earlier root-level treatment of the dict route. s109n's §2.2 chose, on purpose, not
  to compare the dict in `run_calibration` (READY_ITEM7_FIXPASS2 §2.2); this pass reverses that choice by the lead's
  order ("fix it at the root").
- **Documents read (sha256):**
  - s109n `READY_ITEM7_FIXPASS2_20261206.md`: `275cbc4a4d64a80e600855549a00c71b857748c04ef76c273dfe01c9b5b93119`.
  - s109n `fixpass2_s109n/landing_sha256.txt`: `3729551f630774e31d8a9205bfc0cf8c540a5c2619cb8f9fecee1b5392fcf673` (137 rows).
  - s109z `ATTACK5_ITEM7_FIXPASS2_20261206.md`: `3230cc2dd3d91d7afac207e812d62eeb0a7d2d1ae9c83abc99ed2dbd903ddddc`.
  - s109z `tests/attack5_item7/test_attack5.py`: `ebb05acf055a8a26c2ffb266abed79781115387d14ad966f75b2c27fd9ef7675` (copied unchanged).
  - s109y `tests/attack4_item7/test_attack4.py`: `1db1a5cd8dca659bf80cb825cad528c08f3913118021ebc12b34d704e86e298b` (unchanged; equal to s109y's file).
  - s106x `tests/attack3_item7/test_attack3.py`: `fdd3320802c2c9922d232844e5e5e38a579b51938e23dc3b9037d8481d06c899` (unchanged; equal to s106x's file).
- **Rulings applied:** owner 2026-12-05 21:12 (fix before the next run) and 22:10 (attack, fix, narrow re-attack);
  owner F5, R7, R12 and 3q-3 as quoted by s109y/s109z. A4-2d left unbuilt (owner choice) — but see §2.7: the root
  rule closes its dict route as a side effect.

## 0. Summary

- **Root fix.** Inside the gate, every governed value is now read from the committed config file **as loaded**
  (`governed_config`, `agents/walk_forward_gate.py:464`) or from `declaration.json` as the journal binds it
  (`_bound_declaration`, `:2053`), never from a dict the caller passes. A caller dict that differs from the file in
  any key is **refused** (keys named, values never shown). The only key a caller may still name through the dict
  is `calibration_seed`, and only in `run_calibration` and `calibration_for` (`DICT_FREE_KEYS`, `:461`; owner R7).
  Each public entry point that writes gate state or gives a governing answer rebinds `cfg` first; the private
  helpers below it only ever see that dict (§1).
- **Other findings:** A5-2c calibration runs bound into the gate journal (`CALIBRATION_RUN`); A5-3a backup patch v4;
  A5-4b refuse before hashing; A5-4c `--dataset-prefix-of` always in force in a gate try (defaults to the reserved
  dataset file).
- **Attack files (final code, v4 backup):** s109z attack5 **12 passed** (was 10 failed, 2 passed); s109y attack4
  **2 failed, 74 passed** (A4-2d; C4_3a by design — unchanged); s106x attack3 **8 passed**.
- **Regression:** every suite keeps its count (§3.2). One existing test was changed: stats
  `test_s104a_F1_record_of_a_short_list_does_not_count` (it calibrated through a dict, the route now refused; it now
  asserts the refusal; still 19 passed). Flagged in §3.2 and owner question 3.
- **New suite** `tests/test_walk_forward_gate_fixpass3_s109p.py`: 51 passed. **Mutants:** see §3.3.
- **Backup patch v4:** `fixpass3_s109p/R1_tfm_state_backup_gate_state_v4.patch` sha256
  `8ac6c89ffccd8df432c67aa4a0b71eff0564a097ebcbd0dacd1004960c2a58be`; applied to the live script it gives
  `96a1edc67f032844405af4ff7a5fdab2355108c3d43535fd8e7a29ef8d212d19`.

## 1. Base check

- `git clone -q --shared /home/michael/distributed_prng_analysis .` → HEAD `1637ebe`.
- s109n's 137 paths copied from `/home/michael/tfm_worktrees/s109n`; `sha256sum -c fixpass2_s109n/landing_sha256.txt`
  printed only `OK` lines (my `grep -v ': OK$'` printed nothing).
- Frozen copy of that base as `tmp/base_tree` (its own `git init`, so the gate's main-tree check sees it as a repo;
  not landed). Base runs there reproduce s109z exactly:

  | File | s109z | my base run | log `tmp/res/` (sha256) |
  |---|---|---|---|
  | attack5 | 10 failed, 2 passed | **10 failed, 2 passed** | `base_attack5.log` `90a47293…ad7e` |
  | attack4 | 2 failed, 74 passed | **2 failed, 74 passed** | `base_attack4.log` `66e0dedf…d2d4` |
  | attack3 | 8 passed | **8 passed** | `base_attack3.log` `f91ecf68…9269` |

- Lane runner `tmp/one.sh <tree> <name> <target>` (not landed): one suite per process, ≤3 lanes, per-lane TMPDIR,
  `WF_GATE_BLIND_ROOT`, `LOOP_TEST_DIR`, `--basetemp`; `PYTHONPATH=tmp/site` holds s109z's sitecustomize (env var renamed
  `S109P_LANE_HALT`) pointing `AGENT_HALT_PATH` at an absent lane path; `S106X_PATCHED_BACKUP` = `tmp/r1v3/…` (live script
  + v3, sha256 `32a22654…2eec`, = s109n's) or `tmp/r1v4/…` (live script + v4, `96a1edc6…2d19`).

## 2. Changes, with file:line

Five of s109n's files changed (added/removed lines against the base): `agents/walk_forward_gate.py` +325/−54,
`agents/walk_forward_gate_io.py` +3/−0, `agents/walk_forward_gate_stats.py` +3/−1,
`scripts/diagnostics/e2e_build_run_copy.py` +39/−9, `tests/test_walk_forward_gate_stats.py` +8/−3. The other 132 rows
are byte-identical to s109n (§5).

### 2.1 The root rule: `governed_config` (A4-1b/c, A5-1, A5-2a, A5-2b)

`agents/walk_forward_gate.py:464` `governed_config(cfg, *, where, committed=True, keep=(), basis=None)`:
1. `committed=True`: F5 first, `require_committed_config` on `cfg["_config_path"]` (one read; its sha256 kept).
2. `_require_config_in_use` (s109n, `:406`): the file still has the bytes the dict was loaded from, and the F5 bytes
   are those bytes; returns the file freshly loaded.
3. `_require_dict_is_file(…, skip=keep + basis keys)` (`:441`): every other key compared as canonical JSON; any
   difference → `CONFIG_NOT_AS_LOADED`, keys named, values never shown.
4. Returns the **fresh** dict. Only `keep` keys (a subset of `DICT_FREE_KEYS = ("calibration_seed",)`, `:461`; any other
   key → refused, `bad_keep`) are copied from the caller, type-checked (int ≥ 0). With `basis` (calibration lookups only)
   the declared `pass_test` + `gstats.CAL_BASIS_KEYS` are taken from `basis` (exactly those keys, else refused).

`committed=False` is used only where no verdict and no calibration is decided and no F5 existed before (seed_inspected,
sync_closed_slices, reconcile_open_tries, read_sealed, set_intake_state, intake_poll, serve, test_once): the dict
route is closed there too, and a STOP or a held lock keeps its own CLI exit code (blind `test_cli_test_with_stop_present_exits_4`,
`…_instance_lock_held_exits_5`, `test_G19c_read_sealed…` went red when F5 ran first there; §3.2).

### 2.2 Every function that takes a config dict, and how its dict route is closed

"Governed" = rebinds `cfg = governed_config(...)` at its top (line given). "Inner" = private or pure helper whose
only gate callers pass the governed dict (a direct in-process call to it changes no governed state, or could just
as well call `journal_append` itself — out of this threat model).

**`agents/walk_forward_gate.py`**

| Function | Route closed by |
|---|---|
| `declare_try` (:742) | governed, F5 (:757). Was: s109n's F5 + compare, then used the caller's dict. |
| `run_try` (:2124) | governed, F5 (:2134; on refusal the ERROR ending uses `_end_config`, :2108 = the committed file as loaded); declaration from `_bound_declaration` (:2132, :2053): read once, sha256 = caller's `_declaration_sha256` = the journal's TRY_DECLARED line's; caller's decl dict must equal the file (else `CONFIG_NOT_AS_LOADED` for config-derived keys, `DECLARATION_NOT_AS_WRITTEN` otherwise); then declared `config_sha256` and every `DECLARED_CONFIG_KEYS` value (:2048) must equal the governed config. Only `_declaration_sha256`, `_child_token`, `_journal_seq` come from the caller. |
| `run_calibration` (:1771) | governed, F5, keep=`calibration_seed` (:1786). A short run is the `replicates=` argument (validated, :1791-1792); "full" is judged against the file's count. |
| `calibration_for` (:1869) | governed, F5, keep=`calibration_seed`, `basis` (:1881); a refusal returns `passed: False` with the reason (fail closed). |
| `check_promotion_calibration` (:1936) | governed, F5 (:1942). (Before: `promotion_requires_calibration: false` in a dict skipped the check.) |
| `after_try` (:2536) | governed, F5 (:2543); declaration via `_bound_declaration` (:2544); the verdict from the journal's TRY_ENDED + the `gate_result.json` it binds (one read), else `RESULT_NOT_BOUND` (:2562). |
| `sync_closed_slices` (:2007) | governed, no F5 (:2012); inner callers use `_sync_closed_slices`. |
| `seed_inspected` (:1356) | governed, no F5 (:1359). |
| `reconcile_open_tries` (:2300) | governed, no F5 (:2304); its PASS re-verification calls `calibration_for` (F5). |
| `read_sealed` (:2347) | governed, no F5 (:2353), before the SLICE_EXPOSURE_READ line. |
| `set_intake_state` (:2394) | governed, no F5 (:2396); inner `_set_intake_state`. |
| `intake_poll` (:2480) | governed, no F5 (:2485); inner `_intake_poll`. |
| `serve` (:2625), `test_once` (:2646) | governed, no F5 (:2630, :2650); every call below re-governs or is inner. |
| `status` (:590), `incumbent_settings` (:619), `classify_request` (:2426) | pure readers; `incumbent_settings` and `classify_request` are called by gate writers with the governed dict. |
| `planned_geometry`, `_refuse_impossible_pass`, `aggregate`, `_signflip_crosscheck`, `grade_origin`, `child_env`, `_wf_arg`, `_wf_argv`, `_audit_argv`, `_run_child`, `_python`, `_require_generation_is_survivor_npz`, `_published`, `_masked`, `_journal_verdict`, `_end_try`, `_reverify_sealed_pass`, `_governing_run`, `_real_pools`, `_rec_span`, `_slice_view`, `_check_slice_open`, `_validate_changes`, `_serve_once` | inner (callers above pass the governed dict). `aggregate` and `_signflip_crosscheck` stay callable with test dicts (crosscheck suite) and write nothing. |
| `require_state_root` | reads `state_root` only to refuse; the governed compare follows. |
| `_require_config_in_use`, `_require_dict_is_file`, `governed_config`, `_end_config` | the rule itself. |

**`agents/walk_forward_gate_stats.py`** `calibration_status` (:582): now passes the declared basis as `basis=`
(:601) instead of merging it into the dict; `calibration_for` governs the rest.

**`agents/walk_forward_gate_io.py`** `gate_paths`, `gate_paths_if_set`: derive paths from `state_root`; every governed
call compares `state_root` with the file. The `paths` argument itself is not compared (A4-2d route 3; §2.7).

**`scripts/walk_forward_gate.py`** `_calibration_blocks` (:113): loads from `--config` and passes to `planned_geometry`
(pure) then `run_calibration` (governed).

**`agents/walk_forward_gate_apply.py` (U3) — NOT closed in this pass, except through the gate.** `setting`,
`incumbent_genesis`, `active_settings`, `read_active_checked`, `restore_active`, `_jl`, `lock_timeout`, `reconcile`,
`_calibration`, `apply_pass`, `record_entitlement`, `entitlement_due`, `loop_cycle_hook`, `_entitlement_calibration`,
`retrain_intent`, `_abort_queued`, `cancel_intent`, `_claim_staging`, `_fail_pre_commit`, `loop_after_step`, `commit`,
`cooldown_reset_once`, `_check_dispatch`, `loop_readback`, `rollback`. Their callers: the gate (`after_try`, `serve`)
passes the governed dict; the loop (`agents/watcher_loop.py:1174`) and the CLI (`scripts/walk_forward_gate.py:146`)
pass `load_gate_config(file)`. A direct in-process call with another dict is still open; U3's own suites (apply 77,
attack_apply 47) build synthetic dicts with no `_config_path`, so closing it means changing them (owner question 2).
`_calibration` → `calibration_status` → `calibration_for` is closed (governed).

### 2.3 A5-1: run_try trusts the in-memory declaration

Closed by `_bound_declaration` + `governed_config` in `run_try` (§2.2 row). Both of s109z's routes now end **ERROR
before any child**: `decl_node_alpha_only` (declaration dict differs: `CONFIG_NOT_AS_LOADED … ['node_alpha']`),
`lax_named_cfg_and_decl_sha` (declaration dict differs; with the declaration as written, `CONFIG_NOT_COMMITTED`).
s109n's `declared_under_other` (a decl dict naming another `config_sha256`) still ends ERROR `CONFIG_NOT_AS_LOADED`.

### 2.4 A5-2a / A5-2b: pools or replicates through the dict

Refused `CONFIG_NOT_AS_LOADED` in `run_calibration` before any work, record, runs.jsonl line or journal line
(`governed_config`, :1786). A short run is `replicates=` only, judged not full against the file (test
`test_SITE_run_calibration_short_run_is_the_kwarg_and_judged_against_the_file`: the 10-replicate run does not burn the
geometry; the committed run then governs).

### 2.5 A5-2c: calibration runs bound into the gate journal

- New journal type `CALIBRATION_RUN` (`agents/walk_forward_gate_io.py:74`). `run_calibration` writes, under the
  journal lock, the record (0444), one `CALIBRATION_RUN` line (geometry, record sha256, seed, replicates, full,
  passed, stats version, rule, required, config sha256, record time), then the runs.jsonl mirror (:1845-1865). The
  governing and seed checks are made again under that lock (read-decide-append).
- `_journal_cal_runs` (:1667). `_seed_fixed_mismatch` (:1724, journal part :1735-1752): when the journal has a line for
  the geometry, its first line fixes the seed; runs.jsonl's first line and the earliest record must name the same
  seed, else **no seed counts** ("runs.jsonl was changed or a record was added", fail closed, as s109n chose for a
  disagreement). s109n's record and runs.jsonl checks are kept in front (their tests unchanged).
- `_governing_run` (:1642, :1656): journal lines when present, runs.jsonl only for a geometry with no journaled run.
- `calibration_for`: the governing run must have a `CALIBRATION_RUN` line with its record sha256 (:1901-1906), so a
  run made elsewhere and copied in, or a hand-written line, never counts.

### 2.6 A5-3a: backup patch v4 (written next to v3; the live script not touched)

`docs/drafts/item7_v1/fixpass3_s109p/R1_tfm_state_backup_gate_state_v4.patch` (hunks `@@ -241,6 +241,225 @@`,
`@@ -534,6 +753,7 @@`; full text in §6). Over v3 it adds:
- when the journal is cut, `GATE_CUT` records the number of saved lines and the sha256 of every line from the cut on;
- `requests.jsonl` is saved as a view (`WORK/gate_journal_view/requests.jsonl`, 0600): only records with an integer
  `seq` inside the saved journal range **and** holding none of those hashes; one MANIFEST_EXCLUDED line;
- any **other** gate_state file that holds one of those hashes (64 hex digits, scanned in 1 MiB chunks with a 63-byte
  overlap; unreadable = holds one) is not saved; one MANIFEST_EXCLUDED line each;
- an unparseable journal: `kept = 0` and every line's hash, so no request record and no file naming any line is saved;
- README line updated. `bash -n` passes; block 2b compiles; re-applying the patch to the live script
  (`8522f250…487e`) gives `96a1edc6…2d19`, = `tmp/r1v4/bin/tfm_state_backup.sh`.

### 2.7 A5-4b, A5-4c (builder) and A4-2d

- **A5-4b** (`scripts/diagnostics/e2e_build_run_copy.py:320-350`): in a gate try the whole-file sha256 of `--dataset`
  is taken only after the DATASET_PAST_ORIGIN check (`_digest_check`, :323; :328 outside a gate try, :350 inside).
  The refusal text now says "rows past the origin were not read: not decoded, and the file not hashed" (keeps s109n's
  test text "were not read").
- **A5-4c** (:429-460): in a gate try `--dataset-prefix-of` is always in force. When left out it defaults to the
  reserved dataset file (`utils.gate_reservation._reserved_file`: `reservation.dataset_path`, only when its sha256 is
  the reserved one), so `--dataset` is compared record by record (draw values included) with a file bound by sha256.
  No such file → `DATASET_PREFIX_REQUIRED`. I did not make the flag a hard requirement: s109y's `C4_4a` and
  gate_reservation's builder tests run gate tries without it and must keep their counts (owner question 4).
- **A4-2d (not built).** Its route 1 (`dict(cfg, n_min=…)` on the committed file) is now refused by the root rule, as
  a side effect, not by a seed rule. Routes 2 (an owner commit of another n_min) and 3 (another state folder, or
  `gstats.calibrate` directly) stay open. I first added a check that `paths` is the config's state root; it closed
  part of route 3 and broke s109e's `test_A3_2_shorter_runs_with_other_seeds_never_count`, which makes a run in a second
  state root on purpose, so I removed it (owner question 1). s109n's strict xfail still xfails (it now raises
  `CONFIG_NOT_AS_LOADED` on its first line); s109y's `test_A4_2d…` still fails (`CONFIG_NOT_COMMITTED`, as before).

## 3. Tests: before and after

### 3.1 Attack files

| File | Before (s109n's set, v3) | After (this set, v4) | Log `tmp/res/` (sha256) |
|---|---|---|---|
| s109z `tests/attack5_item7/test_attack5.py` | 10 failed, 2 passed | **12 passed** | `attack5_f.log` `20055142…70ac5` |
| s109y `tests/attack4_item7/test_attack4.py` | 2 failed, 74 passed | **2 failed, 74 passed** (A4-2d; C4_3a by design) | `attack4_f.log` `9ba69da1…5ad38` |
| s106x `tests/attack3_item7/test_attack3.py` | 8 passed | **8 passed** | `attack3_f.log` `512d2efe…bd31` |

The 10 tests red → green: A5-1 ×2, A5-2a, A5-2b, A5-2c ×2, A5-3a ×2, A5-4b, A5-4c. Controls C5_1 and C5_2c still pass.
A5-3a passes with the v4 backup only (with v3 it is red by design: v3 has no requests cut). Command (from the tree root):
```
BK=r1v4 tmp/one.sh $PWD attack5_f tests/attack5_item7/test_attack5.py   # = s109z's command with S106X_PATCHED_BACKUP=tmp/r1v4/…
```

### 3.2 Every suite, one per process, ≤3 lanes

Before = s109n's §3.2 (equal to s109z's re-run for the rows s109z ran). After = this pass, final code; batch
`tmp/res/batch_f.txt` (+ `e2e_g.log`).

| Suite | Before | After | Log `tmp/res/` |
|---|---|---|---|
| fixpass_s109e | 27 | 27 | `fixpass_s109e_f.log` |
| crosscheck_s106a | 43 | 43 | `crosscheck_s106a_f.log` |
| core | 28 | 28 | `core_f.log` |
| core, `WF_GATE_U2_REAL_UNITS=1` | 28 | 28 | `core_real_f.log` |
| stats | 19 | 19 (one test changed, below) | `stats_f.log` |
| gate_reservation | 27 | 27 | `gate_reservation_f.log` |
| owner_s104a | 15 | 15 | `owner_s104a_f.log` |
| final3_s105a | 4 | 4 | `final3_s105a_f.log` |
| s99f3 | 5 | 5 | `s99f3_f.log` |
| apply | 77 + 1 skip | 77 + 1 skip | `apply_f.log` |
| blind | 226 | 226 | `blind_f.log` |
| loop_hook | 17 | 17 | `loop_hook_f.log` |
| attack2_item7 (directory) | 77 + 1 skip | 77 + 1 skip | `attack2_f.log` |
| e2e | 10 | 10 | `e2e_g.log` |
| attack_apply | 47 + 1 xfail | 47 + 1 xfail | `attack_apply_f.log` |
| attack_bar | 13 | 13 | `attack_bar_f.log` |
| attack_failopen | 16 | 16 | `attack_failopen_f.log` |
| attack_leak | 11 | 11 | `attack_leak_f.log` |
| attack_res | 24 | 24 | `attack_res_f.log` |
| attack_stats | 58 | 58 | `attack_stats_f.log` |
| fixpass2_s109n | 41 + 1 xfail | 41 + 1 xfail | `fixpass2_s109n_f.log` |
| **new** fixpass3_s109p | n/a | **51 passed** | `fixpass3_s109p_h.log` |

Process notes:
- **Changed test:** `tests/test_walk_forward_gate_stats.py` `test_s104a_F1_record_of_a_short_list_does_not_count`
  ran `run_calibration` under `dict(cfg, calibration_scenarios={"required": ["N0"]})` and expected a record. That is
  the dict route the root rule refuses; its own point ("a short-list record never counts") now holds earlier. It now
  asserts `CONFIG_NOT_AS_LOADED` naming `calibration_scenarios`, no runs.jsonl, and `calibration_for` not passed
  (`:300-309`). Red on the smoke run `stats_r1.log` before the change; green after.
- **Smoke runs superseded:** `*_r1`/`*_r2` logs ran while I was still editing (and r1's runner merged list lines —
  xargs's trailing-blank rule — so it ran only blind and stats). They found the three blind CLI reds (F5 ahead of
  STOP/lock), s109n's `declared_under_other` and A4_4b text, and s109e's second-state-root test; each was fixed
  in the code as described in §2 and is green in the `_f` runs. All `_f` runs started after the last code edit.
- **e2e:** the final batch's background job hit its 10-minute limit while e2e was running (every other suite had
  finished); its processes ended with it (`pgrep` empty). e2e was re-run alone (`e2e_g.log`).
- My new test file grew after the batch: three tests while it ran (its `_f` run, 48 passed, is of that version) and
  three more after the first mutant round (§3.3). The `_h` run (51 passed) is of the final file. The code and the v4
  patch did not change after the batch started (`sha256sum -c tmp/res/final_code_sha.txt`: every code row OK; only
  the test file row differs).

### 3.3 Mutants

`docs/drafts/item7_v1/fixpass3_s109p/mutants_s109p.py` (s109n's runner, my table): one exact replacement per mutant in
a fresh rsync lane, 3 lanes, target = the new test file (final version). Results: `fixpass3_s109p/mutants_result.txt`.

- **38 of 39 killed; none NOT_APPLIED.** One mutant per closed dict-reading site: P04 declare_try, P05 run_try config,
  P06/P07/P08 run_try declaration (bound file, dict compare, journal sha), P10 run_calibration, P11 calibration_for,
  P12 check_promotion_calibration, P13 sync_closed_slices, P14 seed_inspected, P15 reconcile_open_tries, P16 read_sealed,
  P17 set_intake_state, P18 intake_poll, P19/P19b/P19c after_try (config, declaration, result), P19d serve, P19e
  test_once, P19f stats `calibration_status` (basis merged back into the dict); the root helper P01-P03, P19g (basis
  keys), P19h (`replicates=`); A5-2c P20-P24; A5-3a P26-P30 (backup block from the v4 patch file); A5-4b/c P31-P33.
  (There is no P25.)
- **Survivor P09** (`DECLARED_CONFIG_KEYS` compare in run_try off) is equivalent: the declaration is the journal-bound
  file and its `config_sha256` must equal the governed config's, and declare_try wrote those values from that same
  file, so the compare cannot differ. Kept as defence in depth.
- **First round** (`tmp/res/mutants_run.txt`): 33 of 39. P19d/P19e (serve, test_once) survived because the next
  governed call refused one level down, after the instance lock and after U3's reconcile had seen the dict; P19f
  because my basis test used values equal to the file; P22/P23 because no test moved runs.jsonl against the journal
  or deleted it after a full run. I added one test for each (refusal before the lock; a real config edit after
  calibration; runs.jsonl moved; runs.jsonl deleted) and re-ran all 39 (`tmp/res/mutants_run2.txt` = the result file).
- s109n's mutants N03, N06, N08, N09 no longer apply to this code (their target lines were replaced by
  `governed_config`); the other 25 of s109n's 29 still find their text exactly once (checked by loading s109n's table).
  s109n's mutants were not re-run here.

## 4. Side effects, process record

- Writes only in my folder: tree files listed in §5, `tmp/` (lanes, logs, base tree, backup copies, mutant lanes),
  and git-ignored `data/` folders the suites make inside the tree (as in s109n/s109z).
- `/tmp/agent_halt` not touched; `AGENT_HALT_PATH` pointed at absent lane paths. Test runs may have sent Telegram
  reminders (allowed).
- No process of mine left running: `pgrep -af 'pytest|mutants_s109p|one.sh|batch.sh|xargs' | grep s109p` printed nothing
  after the last run. Two background waits of mine hit the 10-minute limit (the final batch job, while e2e ran, and a
  wait loop); e2e was re-run alone, and nothing was left running.

## 5. Files to land, with sha256

`docs/drafts/item7_v1/fixpass3_s109p/landing_sha256.txt`: s109n's 137 paths with my final versions, plus s109n's
landing file and READY report, s109z's ATTACK5 report and attack file (unchanged copies), my new files and this
report. `sha256sum -c` on it passes in my tree (§7).

Changed rows (all other s109n rows unchanged):

| Path | s109n sha256 | Final sha256 |
|---|---|---|
| `agents/walk_forward_gate.py` | `f10e75b4a60d1e1c3bee9b327ca094ef846a410e3db04704ae20cb79a495c110` | `0bfafa96b780b55e8789dd26599b8f145c84d69e09f44b822a71a26e3cebc3cb` |
| `agents/walk_forward_gate_io.py` | `e08c61020655d72b463c3a6c6918b209d924dcf3d7c63fb1f035190f6272ff86` | `13294401edc455cd243192b8cee0ea26da6fa7d703b138b126ea851129a7da9f` |
| `agents/walk_forward_gate_stats.py` | `c18c9be9e732f4534de8b11f620763df7cbd3c6e46e186feb323f878dedcaa4f` | `2fe134035dbc0be30a648688b7388d71e2f0c739e2bd586283ab6150f38bc981` |
| `scripts/diagnostics/e2e_build_run_copy.py` | `e61a0a475d73b271c6f2398c624e786bce4c0dd235a31b8dd0969288c0f04d7e` | `b74e1f7b6c20ee6f8bfe154cdb97abd471570ae21baf6e336c22066f34edbcaf` |
| `tests/test_walk_forward_gate_stats.py` | `020e70e0a0b2e5c337b869b2ea2b3e1c81c0b38349e4da230fa99f1c95a12990` | `840fef8e7b4a10eb4f2935b066cc1e05720dda2b091aab7df7128ec5c1acb86f` |

New rows: `tests/test_walk_forward_gate_fixpass3_s109p.py`, `tests/attack5_item7/test_attack5.py`,
`docs/drafts/item7_v1/ATTACK5_ITEM7_FIXPASS2_20261206.md`, `docs/drafts/item7_v1/READY_ITEM7_FIXPASS2_20261206.md`,
`docs/drafts/item7_v1/fixpass2_s109n/landing_sha256.txt`, `docs/drafts/item7_v1/fixpass3_s109p/R1_tfm_state_backup_gate_state_v4.patch`,
`…/fixpass3_s109p/mutants_s109p.py`, `…/fixpass3_s109p/mutants_result.txt`, this report.

## 6. The v4 patch

Full text: `docs/drafts/item7_v1/fixpass3_s109p/R1_tfm_state_backup_gate_state_v4.patch` (sha256 `8ac6c89f…58be`). It is
v3 plus the additions of §2.6; apply to the live `~/bin/tfm_state_backup.sh` (`8522f250…487e`) with
`patch bin/tfm_state_backup.sh < …v4.patch` → `96a1edc6…2d19`. v3 is kept unchanged next to it.

## 7. UNVERIFIED

- The under-lock re-check in `run_calibration` (a second calibration racing the first) was not exercised by a test.
- Statistics are stubbed in the calibration tests (as in s106x/s109y/s109z); a real pools file through
  `real_arm_regenerated` was not run.
- U3 (`agents/walk_forward_gate_apply.py`) dict routes were not attacked or closed (§2.2).
- `serve` was tested only for its refusal; a full serve cycle with a real C13 request was not run.
- The `--dataset-prefix-of` path (explicit or defaulted) still hashes the WHOLE declared/reserved file, whose bytes
  include rows past the origin (hashed, not decoded). This was so before (s109e/s109n); A5-4b was about `--dataset`.
  Whether R12 covers hashing the bound full file is an owner reading (question 4).
- v4 was exercised by exec'ing block 2b (as s106x/s109y/s109z/s109n did); a full `--dry-run` of the patched script was
  not run (it reads `~` widely). Which real files under `~/tfm_gate_state` would hold a cut line's hash (e.g. U3's
  `active.json`) was not checked; v4 withholds any that does.
- Race between the capped read of `--dataset` and the later hash (a file growing in between) not tested.

## 8. Proposed TODO row text (for the agent editing `docs/TODO_CONSOLIDATED.md`; not edited here)

> Item 7 Lane 1, fix pass 3 for attack 5 (s109p, 2026-12-06). Report `docs/drafts/item7_v1/READY_ITEM7_FIXPASS3_20261206.md`; landing `docs/drafts/item7_v1/fixpass3_s109p/landing_sha256.txt`. Root fix: the gate reads every governed value from the committed config file as loaded (`governed_config`) or the journal-bound declaration.json (`_bound_declaration`), refusing a caller dict that differs (only `calibration_seed` may come from the dict, owner R7); after_try reads the verdict from the sealed result. A5-2c calibration runs journaled (`CALIBRATION_RUN`); A5-3a backup patch v4 (requests.jsonl cut, other files naming a cut hash withheld); A5-4b refuse before hashing; A5-4c gate try binds `--dataset` by sha256 (default: reserved file). Attack5 12/12, attack4 2 fail (A4-2d, C4_3a by design), attack3 8/8, every regression suite keeps its count (stats test s104a_F1 updated to the refusal). Open: U3 dict routes; A4-2d routes 2-3 (owner); owner Qs in §9.

## 9. Questions for the owner

1. **A4-2d route 3 (another state folder).** A check that every governed call's `paths` is the config's state root
   would close it, but s109e's test `test_A3_2_shorter_runs_with_other_seeds_never_count` makes a run in a second state
   root on purpose. Build it (and change that test), or leave it with A4-2d?
2. **U3 (apply module) dict routes.** Close them the same way (governed config in each public U3 function)? That
   needs U3's suites (apply, attack_apply) to use loaded configs instead of synthetic dicts.
3. **The stats test change** (§3.2): accept the updated `test_s104a_F1_record_of_a_short_list_does_not_count`?
4. **A5-4c and R12:** I made `--dataset-prefix-of` default to the reserved dataset file rather than a hard
   requirement (keeps C4_4a and gate_reservation builds). Hard requirement instead? And does R12 also forbid hashing
   the bound full file (which holds rows past the origin)?
5. **A forged calibration record now blocks every seed** for that geometry until the owner removes it (fail closed,
   like s109n's choice for a runs.jsonl change). Prefer "records not bound in the journal are ignored" instead?
6. **v4 withholds any gate_state file naming a cut line's hash** while a slice is open with a sealed verdict (it may
   be U3's `active.json`). Acceptable for the backup, or should such files be saved with the hash fields removed?
7. **`DICT_FREE_KEYS = ("calibration_seed",)`.** Is that the full list the owner's R7 allows?
