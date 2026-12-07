# ATTACK5: item 7 Lane 1, narrow re-attack of s109n's fix pass 2 (s109z, 2026-12-06)

Task `s109z-reattack-item7-fixpass2`, kind attack. Folder `/home/michael/tfm_worktrees/s109z`
(= `/mnt/scratch/tfm_worktrees/s109z`). Nothing was fixed, committed, pushed or relayed. No GPU
(`CUDA_VISIBLE_DEVICES=` etc. empty in every lane), no pipeline, no W/G self-tests. `/tmp/agent_halt`
was not touched (still 309 bytes, 02:45). `~/bin/tfm_state_backup.sh` was read only (sha256 `8522f250…487e`
before and after). All writes were inside my folder (TMPDIR, `--basetemp`, lane folders in `tmp/`).
No real draw value was read or printed; all data are synthetic fixtures.

## Prior record

- **Searched:** `docs/drafts/item7_v1/` (in my clone, which holds s109n's set), `docs/TODO_CONSOLIDATED.md`
  (read only), the s109n and s109y reports.
- **Terms:** `ATTACK5`, `A5-`, `requests.jsonl`, `_seed_fixing_record`, forged record, `--dataset-prefix-of`.
- **Result:** no earlier attack 5. `requests.jsonl` is described in the brief as "mirror of `REQUEST_SEEN`
  … convenience; journal governs" (`docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md:256`); no report
  considers it as a backup channel. s109n names "deleting the records" as a limit (READY §6), not adding one.
- **Documents read (sha256):**
  - s109n `docs/drafts/item7_v1/READY_ITEM7_FIXPASS2_20261206.md`: `275cbc4a4d64a80e600855549a00c71b857748c04ef76c273dfe01c9b5b93119`
    (it is in `docs/drafts/item7_v1/`, not in `fixpass2_s109n/` as the task said).
  - s109n `fixpass2_s109n/landing_sha256.txt`: `3729551f630774e31d8a9205bfc0cf8c540a5c2619cb8f9fecee1b5392fcf673` (137 rows).
  - s109y `ATTACK4_ITEM7_FIXPASS_20261205.md`: `554c7a7823c1430e0365e1457f74152938e77ca8eb8f80b8f4d3c7d75985b7c7`.
  - s109y `tests/attack4_item7/test_attack4.py`: `1db1a5cd8dca659bf80cb825cad528c08f3913118021ebc12b34d704e86e298b` (unchanged).
  - s106x `tests/attack3_item7/test_attack3.py`: `fdd3320802c2c9922d232844e5e5e38a579b51938e23dc3b9037d8481d06c899` (unchanged).
- **Rulings applied:** owner 2026-12-05 22:10 (narrow re-attack). Owner rules F5, R7, R12, 3q-3 as quoted in s109y's report.

## Base check

- `git clone -q --shared /home/michael/distributed_prng_analysis .` → HEAD `1637ebe`.
- Laid s109n's set with `rsync --files-from` (the 137 rows, the landing file, the READY report).
  `sha256sum -c --quiet docs/drafts/item7_v1/fixpass2_s109n/landing_sha256.txt` printed nothing, exit 0.
- v3 backup rebuilt: live script copy + `R1_tfm_state_backup_gate_state_v3.patch` (`49b778ff…7099`) →
  `tmp/r1v3/bin/tfm_state_backup.sh` sha256 `32a2265408f2205432960d1865273b9bf661e7797ebdd896a96c2c0390d02eec`,
  the value s109n gives.
- Lane environment as s109y: `tmp/site/sitecustomize.py` (s109y's, env var renamed `S109Z_LANE_HALT`) points
  `agents.walk_forward_gate_io.AGENT_HALT_PATH` at an absent lane path; per-lane TMPDIR, `WF_GATE_BLIND_ROOT`,
  `LOOP_TEST_DIR`, `--basetemp`; `S106X_PATCHED_BACKUP` = the v3 script; `~/venvs/torch` python. Runner:
  `tmp/one.sh <name> <suite>` (one suite per process, ≤3 lanes).

## Results

### (1) Do s109y's A4 findings stay fixed?

| File | s109n says | I got | Log (sha256) |
|---|---|---|---|
| s109y `test_attack4.py` | 2 failed, 74 passed | **2 failed, 74 passed** | `tmp/res/attack4.log` `0553a6e4…7823` |
| s106x `test_attack3.py` | 8 passed | **8 passed** | `tmp/res/attack3.log` `a8ec0b92…2637` |

The two reds are the expected ones: `test_A4_2d_peek_on_an_outcome_equal_geometry_is_not_seed_fixing`
(waits for the owner) and `test_C4_3a_control_a_FAIL_is_confirmed_by_the_same_hash` (s109y's control; red by
design once A4-3a is fixed). All 12 A4 tests s109n lists as fixed pass. **But** five of those fixes can be
gone around by another route (findings below).

### (2) Attack file

`tests/attack5_item7/test_attack5.py` sha256 `ebb05acf055a8a26c2ffb266abed79781115387d14ad966f75b2c27fd9ef7675`:
**10 failed, 2 passed** (`tmp/res/attack5.log`, sha256 `60d4fa75422767793035620f9db7c5fa5285ac4c190f0a8a4ea36c381ec27778`).
The 2 passes are the controls `test_C5_1` and `test_C5_2c`. Command (from the tree root):
```
T=/home/michael/tfm_worktrees/s109z; source ~/venvs/torch/bin/activate
WF_GATE_BLIND_ROOT=$T/tmp/blind TMPDIR=$T/tmp/tt S106X_PATCHED_BACKUP=$T/tmp/r1v3/bin/tfm_state_backup.sh \
PYTHONPATH=$T/tmp/site S109Z_LANE_HALT=$T/tmp/no_halt CUDA_VISIBLE_DEVICES= \
python3 -B -m pytest -p no:cacheprovider -rfE --basetemp=$T/tmp/pt tests/attack5_item7/test_attack5.py
```
(`tmp/one.sh attack5 tests/attack5_item7/test_attack5.py` does the same.) Add `::<test name>` to run one.

### (3) Regression (s109y's table) vs s109n

| Suite | s109y | s109n | s109z (this run) | Log `tmp/res/` |
|---|---|---|---|---|
| fixpass_s109e | 27 | 27 | **27 passed** | `fixpass_s109e.log` |
| crosscheck_s106a | 43 | 43 | **43 passed** | `crosscheck_s106a.log` |
| core | 28 | 28 | **28 passed** | `core.log` |
| core, `WF_GATE_U2_REAL_UNITS=1` | 28 | 28 | **28 passed** | `core_real.log` |
| stats | 19 | 19 | **19 passed** | `stats.log` |
| gate_reservation | 27 | 27 | **27 passed** | `gate_reservation.log` |
| owner_s104a | 15 | 15 | **15 passed** | `owner_s104a.log` |
| final3_s105a | 4 | 4 | **4 passed** | `final3_s105a.log` |
| s99f3 | 5 | 5 | **5 passed** | `s99f3.log` |
| apply | 77 + 1 skip | 77 + 1 skip | **77 passed, 1 skipped** | `apply.log` |
| s109n's new fixpass2_s109n | n/a | 41 + 1 xfail | **41 passed, 1 xfailed** | `fixpass2_s109n.log` |

Every count equals s109n's. Summary lines are in `tmp/res/reg_summary.txt`. I did not run the other suites
of s109n's §3.2 (blind, loop_hook, attack2, e2e, the six `attack_*`); the task asked for s109y's table only.

## Findings (most severe first)

### A5-2a — MEDIUM — A4-2a is back through the dict: pools named in the config dict count for the committed config

- **What.** s109n refuses a named config FILE in `run_calibration` but, on purpose, does not compare the dict
  (`agents/walk_forward_gate.py:1683-1702`, comment at :1693). `_real_pools(cfg)` reads
  `cfg["calibration_real_arm_pools"]` from the dict (:1558-1566). So the committed file plus
  `dict(cfg, calibration_real_arm_pools=<my pools>)` runs. The record and its runs.jsonl line are stamped with
  the **committed** `config_sha256` (:1739, :1757). It governs, and `calibration_for` under the committed config
  says `passed: True` (it checks rule, replicates, seed and scenarios, never the pools, :1794-1800).
- **Why it matters.** The committed config names pools `null`, so under it calibration cannot pass at all.
  This route makes it pass with any pools file, and the record now looks as if it was made under the committed
  config (before the fix, the record at least carried the named config's sha256).
- **Test:** `test_A5_2a_calibration_pools_named_through_the_dict_count_for_the_committed_config` (statistics
  stubbed as in s109y A4-2a). Result: `calibration_for = {... 'passed': True, 'why': None}`.

### A5-1 — MEDIUM — run_try trusts the in-memory declaration; a lax config runs and PASSes

- **What.** s109n's run_try check (`agents/walk_forward_gate.py:1934-1939`) compares `decl.get("config_sha256")`
  from the **in-memory** `decl` dict with `cfg["_config_sha256"]`, and checks that `cfg` is its own file. It never
  re-runs F5 (`require_committed_config`), and never reads `config_sha256` or `node_alpha` from `declaration.json`:
  only that file's sha256 is compared with `decl["_declaration_sha256"]` (:1929). The verdict uses
  `decl["node_alpha"]` (:1999).
- **Two routes, both PASS on blind `between_alphas` data** (the control `test_C5_1` shows the same data does not PASS
  under the declaration as written; `declaration.json` says node_alpha 0.005):
  1. `lax_named_cfg_and_decl_sha`: a lax named config (alpha 0.5, node_alpha 0.05, loaded from its own file) plus
     `dict(decl, config_sha256=<lax sha>, node_alpha=0.05)`. This gets past s109n's **new** check. It is A4-1c's root
     cause (the check reads one object, the try uses another), one level down.
  2. `decl_node_alpha_only`: the committed cfg, `dict(decl, node_alpha=0.05)`. No config check can see this. It was
     already there at s109e (pre-existing), but it is the same gap.
- **Threat model:** an in-process caller, the same as A4-1c (rated MEDIUM by s109y).
- **Test:** `test_A5_1_run_try_trusts_the_in_memory_declaration[decl_node_alpha_only]` and
  `[lax_named_cfg_and_decl_sha]`. Both report `verdict PASS, published PASS`.

### A5-3a — LOW — The v3 backup still saves the hash of a cut sealed line, in requests.jsonl

- **What.** The v3 patch says "Nothing saved then names a hash of a sealed line" (`tmp/r1v3/bin/tfm_state_backup.sh:266`).
  But the gate copies each `REQUEST_SEEN` journal record, with `seq` and `prev_sha256`, into
  `<state>/requests.jsonl` (`agents/walk_forward_gate.py:2276-2277`; path at `agents/walk_forward_gate_io.py:286`).
  The backup saves that file like any other. A `REQUEST_SEEN` that follows a sealed `TRY_ENDED` carries that
  line's sha256 into the backup, and its `seq` shows how many lines were cut.
- **Test:** `test_A5_3a_no_saved_file_names_the_hash_of_a_cut_line[error]` and `[insufficient]`. A real try,
  then one `REQUEST_SEEN` appended exactly as :2276-2277 do it (journal_append under the lock, then the record
  appended to `paths.requests`). Result: `gate_state/requests.jsonl` holds the sha256 of the cut `TRY_ENDED`
  line in both cases.
- **Why only LOW:** to recover the verdict from that hash, the attacker must also guess the line's
  `gate_result_sha256` (a sealed file's hash) and its microsecond `time_utc`. The line itself is not saved under
  v3, so both are unknown. I did not find a way to get them. Recovery is UNVERIFIED; the stated invariant is broken.

### A5-2b — LOW — A4-2b is back through the dict: a 10-replicate run burns the committed geometry

- **What.** `dict(cfg, calibration_replicates=10)` on the committed file. The run is judged `full` against the dict
  (:1740, :1756) and journaled with the committed `config_sha256`. It governs. The committed 20000-replicate run is
  then refused `CALIBRATION_EXISTS`, and `calibration_for` never passes ("governing record does not pass under
  this config").
- **Note.** s109n's READY §2.2 says a replicate count through the dict is still allowed on purpose. It does not say
  that this re-opens A4-2b, which it lists as fixed.
- **Test:** `test_A5_2b_few_replicates_named_through_the_dict_burn_the_committed_geometry`.

### A5-2c — LOW — A4-2c is back with one forged record: the shopped seed governs

- **What.** `_seed_fixing_record` (`agents/walk_forward_gate.py:1617-1651`) trusts any `*.json` in
  `calibration/records/` that is named by the sha256 of its own bytes and has a `created_utc`. Anyone can compute a
  sha256. Steps: after the short peeks (seeds 20261201, 5, 6, 777; only 777 passes), copy 777's record with
  `created_utc` 2000-01-01 and name it by its new sha256. Nothing is deleted from `records/`. Then delete runs.jsonl,
  or move its 777 line first. The earliest record and runs.jsonl now agree on 777. The full run with 777 governs
  and passes.
- **Same attacker as A4-2c** (write access to the state folder). It needs no deletion of a 0444 record, which s109n
  named as the limit.
- **Test:** `test_A5_2c_a_forged_earlier_record_lets_the_shopped_seed_govern[delete_runs_jsonl]` and
  `[move_777_line_first]`. Control `test_C5_2c` (runs.jsonl deleted, no forged record) passes: s109n's fix
  holds against A4-2c as written.

### A5-4c — LOW — Without --dataset-prefix-of, a gate try's builder still binds --dataset by keys only

- **What.** s109n binds `--dataset-prefix-of` by sha256 only (`scripts/diagnostics/e2e_build_run_copy.py:438-455`).
  When the flag is left out, `bind_p = data_p` (:420), and `check_range` accepts a key prefix (date, session keys).
  A `--dataset` of rows [0, origin) with one draw changed, plus train and holdout files made from it, builds in a
  gate try (rc 0).
- **Context.** The gate's own wf always passes the flag (`scripts/diagnostics/e2e_walk_forward.py:2032-2033`), so
  this needs another caller in the gate child's hook context. It is the A4-4c concern by the other door.
- **Test:** `test_A5_4c_forged_prefix_without_prefix_of_binds_by_keys`.

### A5-4b — LOW — The whole --dataset is read (hashed) before DATASET_PAST_ORIGIN

- **What.** s109n decodes at most `origin` records. But `main()` then runs `sha256_file(data_p)` on the whole
  file (`e2e_build_run_copy.py:320`), **before** the refusal at :336. Every byte of the rows past the origin
  (sealed slice B in the fixture) is read into the process first. The refusal text says "rows past the origin
  were not read", which is not true for bytes; it is true only for JSON decoding.
- **Test:** `test_A5_4b_whole_file_is_hashed_before_the_past_origin_refusal`. Result: the 11670-byte whole
  file was hashed, while only 100 records were decoded.

## What held

- **A4-1b/c as written:** the swap-back file and the dict with other values are refused CONFIG_NOT_AS_LOADED
  (s109y tests green). The one-read F5 bytes check is sound: the bytes compared are the bytes hashed
  (`utils/gate_reservation.py:373-388`).
- **A4-2a/b as written:** a named config FILE is refused in `run_calibration` (s109y tests green).
- **A4-2c as written:** deleting runs.jsonl, moving a line, or starting a new file is caught (s109y tests green,
  plus my control `test_C5_2c`).
- **A4-3a/b with the v3 patch:** the journal view stops before the first sealed line, the head is withheld,
  and closure is by span (s109y tests green). I found no saved **journal** line after the cut; the leak above
  comes through a different file.
- **A4-4b/c as written:** no row past the origin is **decoded**, and `--dataset-prefix-of` with the same keys but
  another sha256 is refused (s109y tests green).
- s106x attack 3: 8/8. Regression: every suite in s109y's table keeps its count.

## UNVERIFIED

- Whether the sha256 in `requests.jsonl` (A5-3a) can really be turned into the sealed verdict. That needs
  `gate_result_sha256` and `time_utc`, and I found no saved source for either.
- In A5-3a the `REQUEST_SEEN` append mirrors :2276-2277 by hand. I did not drive `intake_poll` with a real
  C13 request.
- Statistics are stubbed in A5-2a/b/c (`gstats.calibrate`), as in s106x and s109y. Whether a crafted pools
  file really passes `real_arm_regenerated` was not tested.
- A race between `sha256_file(full_p)` (:427) and the second read for the prefix compare (:432) in the
  `--dataset-prefix-of` path was not tested. It needs write access to the declared dataset itself.
- A full v3 `--dry-run` was not run (it reads `~` widely). As in s109n, block 2b was exec'd from the patched
  script by the attack3/attack4 helpers.
- Suites outside s109y's table (blind, e2e, attack2, loop_hook, the six `attack_*`) were not re-run.

## Fix ideas (for the fix agent; not done here)

- **A5-1:** in run_try, read `config_sha256`, `node_alpha`, `pass_test` and the other declared fields from
  `declaration.json` (already bound by `_declaration_sha256`), not from the caller's dict. Also re-run F5, or require
  `decl config_sha256 == require_committed_config(...)["config_sha256"]`.
- **A5-2a/b:** in `run_calibration`, compare the dict with the file for every key except an explicit short list
  (`calibration_seed`, as owner R7 allows). Or stamp the record with `sha256(canonical(dict))` and have
  `calibration_for` count only records whose dict sha equals the committed one. Judge `full` against the
  committed `calibration_replicates`, never against the dict.
- **A5-2c:** chain the records, or bind each record into the gate journal (a `CALIBRATION_RUN` journal line with
  the record's sha256). Then the first run comes from the chained journal, not from file names.
- **A5-3a:** in the backup, treat `requests.jsonl` like the journal (cut it at the first record whose
  `seq` is after the cut), or drop `prev_sha256`/`seq` from the mirror at the gate side.
- **A5-4c:** in a gate try, require `--dataset-prefix-of` (the gate's wf always passes it).
- **A5-4b:** compare the file size, or hash only the first `origin` records' bytes, before any whole-file read.
  Or refuse first, then hash. Or fix the refusal text.

## Proposed TODO row (not written to `docs/TODO_CONSOLIDATED.md`)

> Item 7 Lane 1, attack 5 on s109n fix pass 2 (s109z, 2026-12-06). Report `docs/drafts/item7_v1/ATTACK5_ITEM7_FIXPASS2_20261206.md`. s109y attack4 2 fail / 74 pass (A4-2d open by owner choice; C4_3a by design), s106x attack3 8/8, s109y regression table equal to s109n (plus fixpass2_s109n 41 + 1 xfail). New, `tests/attack5_item7/test_attack5.py` (10 fail, 2 controls pass): A5-2a MEDIUM calibration pools named through the config dict count for the committed config (record stamped with the committed sha); A5-1 MEDIUM run_try reads config_sha256/node_alpha from the in-memory decl, so a lax named config (or decl node_alpha) runs and PASSes; LOW: A5-3a requests.jsonl (REQUEST_SEEN mirror) saves the sha256 of a cut sealed TRY_ENDED line (recovery UNVERIFIED); A5-2b replicates through the dict burn the geometry; A5-2c one forged self-named record plus runs.jsonl tamper lets a shopped seed govern; A5-4c gate-try builder without --dataset-prefix-of binds by keys; A5-4b whole --dataset hashed before DATASET_PAST_ORIGIN.

## Files written (all inside my folder)

- `tests/attack5_item7/test_attack5.py` (new; `ebb05acf…7675`).
- `tests/attack3_item7/test_attack3.py` (copy of s106x's, unchanged; needed by attack4 and attack5).
- This report.
- `tmp/` (not for landing): `site/sitecustomize.py`, `r1v3/bin/tfm_state_backup.sh`, `one.sh`, `reg.sh`,
  `reg.txt`, `res/*.log`, lane folders.
- Test runs also left git-ignored `data/` and `__pycache__` folders inside the tree, as in s109n.
- Processes: none of mine were left running. The regression batch ended with `ALLDONE`, and `pgrep -af s109z`
  showed no test processes.
