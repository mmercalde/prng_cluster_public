# READY · Item 7 Lane 1, unit U1: the two-arm walk-forward driver · 2026-12-01

Team Alpha build agent (task s37b). Worktree `/mnt/scratch/tfm_worktrees/sub/20261201-204513-s37b_lane1driver`, HEAD
`75dc413`. **Nothing committed, nothing pushed, no pipeline, no GPU or rig job, no ssh, no relay.** CPU only, synthetic
fixtures, no run H row, no real draw value printed or read by the new gates. Every claim below carries `file:line` read
in this session, or is marked UNVERIFIED.

**Yardstick.** This is plumbing for the instrument that will measure hit rate against `k/1000`. It measures nothing
about TFM. Every fault below is a plumbing fault, stated as a fact with its limits.

## Prior record

### 1. Searches run

Scope **SC** = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, at `75dc413`, with `/bin/grep -rlE`.

| # | Pattern (SC unless stated) | Hits read |
|---|---|---|
| S1 | `arms-file\|arms_file\|two-arm\|two arm` | 6 Beta reviews; the item 6 ones (`X-ITEM6-PLAN_R1_BETA_REVIEW.md:57`, `R2:35`) are about the item 6 replay's two Step 6 arms, another subject |
| S2 | `step2-apply.{0,40}(harness\|shim)\|e2e_step3_harness.{0,60}step2\|e2e_step5_shim.{0,60}step2` | 0 |
| S3 | `one device per try\|device read.?back\|fell back to CPU` | `X-ITEM7-PLAN_R1_ALPHA_REVIEW_REQUEST_plan.md:71` (Alpha's own question to Beta) |
| S4 | `check_reservation\|search_input_horizon\|gate_hooks\|walk_forward_gate` | 0 (the gate module and its API do not exist at `75dc413`) |
| S5 | `distinct k\|n_duplicate_values\|k_t`; then the same over `docs/drafts/e2e_v1/` | SC: catalog and Chapter 13 docs (other subject: `k_t` as a variable name). `docs/drafts/e2e_v1/READY_H6_VOTE_HARNESS_20261123.md:18`, `:362`, `:379`; `RESULT_E2E_GRADE_RUNH_20261123.md:97`, `:132` |
| S6 | `fresh (Optuna )?stud(y\|ies) per arm\|pre-seeded study\|load_if_exists` | Chapter 1/6 docs (Step 1 and Step 5 study storage, background); `X-ITEM4C_R3_BETA_REVIEW.md:45` (N-2: Phase 6 samples only row one, so a later error row can pass) |
| S7 | `GATE_RESULT\|arms_result` | the item 7 plan review exchange: `X-ITEM7-PLAN_R1/R2` request and review |
| S8 | Read in full or by section: `PLAN_ITEM7_v3_20261201.md` §B.6, §B.6a, §B.7, §C Lane 1 (`:248-286`, `:521-566`); `PLAN_ITEM7_v2_20261201.md` §B.6 `:249-267`, §B.7 `:269-283`, §C `:374-447`; `X-ITEM7-PLAN_R2_BETA_REVIEW.md:67`, `:101`; `logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt` (main tree, read only) | §2 |

### 2. Documents that decide, authorise, schedule or record the subject

| Doc | Where | What it holds for U1 |
|---|---|---|
| Plan v3 | `docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md:248-286`, `:521-566` | B.6a provenance binding; B.7 per-origin partitions, one aggregation in the gate; Lane 1 gate table G01-G10, G29 with mutants |
| Plan v2 | `PLAN_ITEM7_v2_20261201.md:249-267`, `:391-402`, `:409-447` | `--arms-file`, per-arm dirs, Beta preconditions, one-device rule; file list; G02-G06, G09 text |
| Beta R2 on the plan | `docs/exchange/from_beta/X-ITEM7-PLAN_R2_BETA_REVIEW.md:67` | per-origin grading, aggregate once in the gate, "exactly one pair with distinct `k=100` per declared target" |
| Beta R2 on the plan | same file `:101` | "G07 needs consumer-side hashes of effective bytes; an argv path or log string alone can survive a swap"; bind Steps 3 and 5 to the histories they consume |
| H6 vote harness READY | `docs/drafts/e2e_v1/READY_H6_VOTE_HARNESS_20261123.md:18` | "At pool size 100, only 9 or 10 of 1,807 draws have 100 distinct values" |
| Item 4c Beta R3 | `docs/exchange/from_beta/X-ITEM4C_R3_BETA_REVIEW.md:45` | N-2: Phase 6 samples row one, so a later Step 3 error row can pass |
| TODO item 7 row | `docs/TODO_CONSOLIDATED.md:59` | "NOT BUILT. Driver exists (`50cd683`)" |
| Owner ruling for this work | `logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt` (main tree) | "lets fix the two known step 2-3 faults- first." It names B16 and O-6 (Step 3 main-tree coupling; Steps 2-3 bare-metal addresses). U1 touches neither |

### 3. Label per item this report raises

| # | Item | Label |
|---|---|---|
| U1-1 | The build itself (arms file, per-arm layout, Step 2 options to Steps 3 and 5, one-device rule with read-back, per-origin Step 2 binding, result file, verifier, gate-hook call site) | NEW (code), authorised by plan v3 §C Lane 1 |
| U1-2 | Step 6 pools are the top `pool_size` survivors' votes with no de-duplication (`prediction_generator.py:953-966`), so a k = 100 pool rarely has 100 distinct values | ALREADY RECORDED (`READY_H6_VOTE_HARNESS_20261123.md:18`) |
| U1-3 | That fact conflicts with plan v3 §B.7 step 5 ("same distinct k = 100 on every pair", `:275`) and Beta R2 `:67`. Applied literally, almost every real try would end ERROR at the pairing check | NEW as a conflict. Not decided here: the arms file must declare `distinct_k_rule` (no default). Owner / gate lane |
| U1-4 | Step 5's study check already exists: `scripts/diagnostics/e2e_step5_check.py:116-135` refuses unless exactly one study db holds the expected COMPLETE trials | ALREADY RECORDED in code. G03 adds the pre-launch absence check and the per-arm record only |
| U1-5 | Without `--arms-file`, `--step2-apply on` can still reach the harness through `--step3-extra-args` (the harness now declares it); Step 5 under off then refuses the stamped rows (`meta_prediction_optimizer_anti_overfit.py:3300-3316`) | NEW (a consequence of keeping G01's no-arms record byte-identical). Recorded, not changed |
| U1-6 | G05 counts error rows over every row, not row one | addresses ALREADY RECORDED N-2 (`X-ITEM4C_R3_BETA_REVIEW.md:45`) for the gate route only |
| — | Everything else | as plan v3 labels it |

### 4. Not searched

The host, ser8 archives, the private repository, project files that are not in this repository, `docs/drafts/` outside
`item7_v1/` and `e2e_v1/`, and git history beyond `git show 75dc413:` of the three changed files.

---

## A. The result file the gate reads (`arms_result.json`, schema `tfm.wf_arms_result.v1`)

Written by `write_arms_result` (`scripts/diagnostics/e2e_walk_forward.py:1269-1339`) at `<out-dir>/arms_result.json`
after every origin and arm has passed its checks, then re-read by `verify_arms_result` (`:1342-1425`) before the driver
exits 0. **The gate should call `verify_arms_result(path)` (or `e2e_walk_forward.py --verify-arms-result PATH`, exit 0 /
7) before it grades anything.** It carries no verdict, no p-value, no `above_chance`, no `headline` (`FORBIDDEN_RESULT_KEYS`,
`:908-909`; refused at write `:1334-1336` and at verify).

```text
{
 "schema": "tfm.wf_arms_result.v1",
 "label": "DEVELOPMENT",
 "label_text": str,
 "producer": {"driver": path, "driver_sha256": hex, "version": str, "arms_version": str,
              "run_record": {"path": path, "sha256": hex},
              "mutant": null | str,                       # non-null only in the self-test
              "gate_hooks": {"path": path, "sha256": hex, "test_stub": bool}},   # refuse test_stub true
 "arms_file":   {"path": path, "sha256": hex},
 "declaration": {"path": path, "sha256": hex,
                 "checks": [{"when": str, "at": iso, "ok": true}, ...]},       # before every origin x arm, and at the end
 "dataset": {"path": path, "sha256": hex, "rows": int},
 "generation_digest": hex,                                 # survivor NPZ sha256
 "search_input_horizon_exclusive": int,                    # from the gate hook (B.2c)
 "device": "cpu" | "cuda",
 "primary_k": int,
 "distinct_k_rule": "exact" | "raw_pool_size",
 "sessions": [str, ...],                                   # every dataset session (pooled)
 "abstention": {"allow": false},
 "arms": ["incumbent", "challenger"],
 "origins": [int, ...],                                    # = run_record.frame.origins
 "arm_settings": {"incumbent"|"challenger": {"step2_apply": "off"|"on",
                  "step2_by_origin": null | {"<origin>": {"path","sha256","pin_path","pin_sha256",
                     "config_sha256","pin_digest","survivors_npz_sha256","search_space_matches_current"}}}},
 "pair_checks": [{"origin": int, "expected_targets": int, "distinct_k_rule": str,
                  "per_arm": {arm: {"records": int, "targets": int, "distinct_k_histogram": {"<d>": n}}},
                  "problems": [], "ok": true}, ...],
 "partitions": [                                           # exactly arms x origins
  {"arm": str, "origin": int,
   "block": [b_i, b_next],                                 # half-open grade block
   "upstream_unseen_from_index": b_i, "seal_from": b_i, "data_cutoff_index": b_i,
   "frequency_control_block": [0, b_i],
   "train": [0, T], "labels": [T, b_i],
   "targets": {"count": int, "first": b_i, "last": b_next-1, "combined_index_sha256": hex},   # sha of canonical sorted list
   "pools":   {"path": ".../vote/<arm>_A1s<seed>_o<i>_p<k>/pools.jsonl", "sha256": hex, "records": int,
               "k": int, "distinct_k_histogram": {"<d>": n}},
   "vote":    {"arm_id": str, "config_id": hex, "dir": path, "run_record_sha256": hex},
   "model":   {"family": str, "sidecar_sha256": hex, "checkpoint_sha256": hex, "winner_json_sha256": hex,
               "rule_used": str},
   "step2":   {"ok": true, "step2_apply": "off"|"on", "declared": null|{...as arm_settings...},
               "step3": {...}, "step5": {"s<seed>/<family>": {...}}, "vote": {"<arm_id>": {...}}},     # G07 read-back
   "device_readback": {"ok": true, "declared": str, "step3": {...}, "step5": {...}, "vote": {...}},  # G29
   "fresh_studies": {"ok": true, "per_family": {"s<seed>/<family>": {"dir","files","studies":[{"file","study_names","trials"}],"ok"}}},  # G03
   "cutoff":  {"ok": true, "train_file_draws": T, "T": T, "b_i": b_i, "split_total": N, "dataset_rows": N,
               "step5": {...}, "vote": {...}},                                                  # G04
   "step3":   {"ok": true, "exit": 0, "status": "ok", "rows": int, "error_rows": 0, ...},         # G05
   "scope":   {"ok": true, "scored_sha256": hex, "problems": []},                                # G06
   "origin_summary": {"path": path, "sha256": hex},
   "development_grades": [{"session","dir","summary_sha256","per_draw_detail_sha256"}]}          # DEVELOPMENT views only
 ],
 "written": iso,
 "result_sha256": hex                                      # sha256 of canonical JSON of every other key
}
```

Each pool record in `pools.jsonl` is the vote harness's `tfm.e2e.pool.v1` line (`scripts/diagnostics/e2e_vote_harness.py:794-811`, `make_line`):
`arm_id, config_id, dataset_sha256, data_cutoff_index, target{combined_index, date, session}, pool, pool_sha256,
abstain`. For counted grading per partition, the gate builds its own counted grade block `[b_i, b_next)` with
`upstream_unseen_from_index = b_i` and its own arms file naming the partition's `arm_id` and `config_id` (the driver's
grade blocks say `development` and R22 refuses them in counted mode, Beta R2 `:67`).

What `verify_arms_result` refuses (each a named `ArmsResultError`, `:1342-1425`): wrong schema; self-hash mismatch;
any verdict-like key; run record missing or changed; origins or arms not the run record's; arms file or declaration
sha differs; **declaration file changed since the run**; `primary_k` or `distinct_k_rule` differs; partitions not exactly
arms x origins; a partition's block, seal or cutoff not the run record's; pools file missing or changed; targets not
every draw of the block; a pool that abstains or breaks the declared distinct-k rule; a pool record whose `config_id`,
`arm_id` or cutoff is not the partition's; vote run record missing, changed, or with another `config_id`; origin
summary changed; any of `step2`, `device_readback`, `fresh_studies`, `cutoff`, `step3`, `scope` not ok; the two arms'
target sets differ at an origin.

## B. The arms file the gate writes (`--arms-file`, schema `tfm.wf_arms.v1`)

Validated by `load_arms` (`e2e_walk_forward.py:957-1108`) before anything is written. A refusal exits 2 and creates no
out-dir. Unknown keys refuse.

```text
{"schema": "tfm.wf_arms.v1",
 "declaration": {"path": path, "sha256": hex},       # G09: must exist with these bytes at start; re-hashed during the run
 "device": "cpu" | "cuda",                           # G29: one device class per try
 "primary_k": int,                                   # must equal --gate-primary-k (default 100) and be in --pool-sizes
 "distinct_k_rule": "exact" | "raw_pool_size",       # no default (U1-3)
 "abstention": {"allow": false},                     # v1 declares no abstention
 "arms": [{"name": "incumbent",  "k": int, "step2_apply": "off" | "on", ["device": str], [step2 config]},
          {"name": "challenger", "k": int, "step2_apply": "off" | "on", ["device": str], [step2 config]}],
 ["note": str]}
step2 config (on only, exactly one of):
   "step2_config": {"path": path, "sha256": hex, "pin_sha256": hex}               # same for every origin
   "step2_config_by_origin": {"<origin>": {"path","sha256","pin_sha256"}, ...}    # exactly the run's origins
```

Each config: file and pin (`<name>.pin.json`) bytes equal the declared sha256, and `utils.step2_config.load_pinned`
accepts it against the run's survivor NPZ (`utils/step2_config.py:321-363`). Provenance (B.6a, G07b) is the gate's
check and is not done here. With `--arms-file`: exactly one split seed, no ranker arms, and no Step 2 or `--readback`
option in any passthrough.

## C. The gate-hook call site (refuses when the module is absent)

One call site, `gate_hooks()` (`e2e_walk_forward.py:928-950`), called once from `load_arms` (`:1075-1099`). It loads
`agents/walk_forward_gate.py` (`GATE_HOOKS_MODULE`, `:905`) and requires two callables (`:907`):

```text
check_reservation(dataset_path: str, dataset_sha256: str, ranges: list, purpose: "wf_arms") -> dict | list | str
    ranges = [{"origin": i, "train": [0, T], "labels": [T, b_i], "grade": [b_i, b_next]}, ...]   # half-open
    raise any exception to refuse (the driver exits 2, "reservation check refused: ...")
search_input_horizon(npz_path: str, generation_digest: str, dataset_sha256: str) -> int   # horizon_exclusive
    the driver refuses if any grade block starts before it (every graded t must have t >= horizon)
```

Module absent, not importable, or missing either function: exit 2, nothing written, with the message "gate module
... is not present: a two-arm run needs check_reservation, search_input_horizon from the gate module
agents/walk_forward_gate.py (item 7 gate lane); refusing (owner rule 2026-11-25 ...)". At `75dc413` the module is
absent, so **a real two-arm run refuses today**; gate "G refuse: gate module absent" proves it. The self-test sets
`E2E_WF_GATE_HOOKS` to the fixture stub `tests/fixtures/wf_gate/u1/gate_hooks_stub.py.txt`; that is recorded in the run
record and marks the result `"gate_hooks": {"test_stub": true}`, so the gate can refuse a stub-made result.

## D. What was built

| File | Change | Anchor |
|---|---|---|
| `scripts/diagnostics/e2e_walk_forward.py` | `--arms-file`, `--gate-primary-k` (100), `--step3-max-error-rows` (0) | `:517-526` |
| | arms section: schema, `load_arms`, `gate_hooks`, checks, result writer, verifier | `:885-1636` |
| | per-arm layout: `origin_i/split` shared; `origin_i/arms/<arm>/{copy,step3,step5,frozen,winner,vote,grade}` | `origin_paths` `:1642-1650` |
| | `run_origin(..., arm=None)`: `arm None` is today's code path; arms checks run only with an arms file | `:1666-` |
| | Step 2 on arm: harness gets `--step2-apply on --step2-config <declared>`; Step 5 module gets `--step2-apply on --step2-config <declared> --step3-binding <arm's Step 3 binding record>`; shim gets `--readback on` | in `run_origin` (Step 3 and Step 5 argv) |
| | main: arm loop, declaration re-check, pair check, result file, `--verify-arms-result`, exit 7 `ARM CHECK FAILED` | `:2397-2519` |
| `scripts/diagnostics/e2e_step3_harness.py` | `--step2-apply off\|on`, `--step2-config` (`:701-710`). On: `load_step2` checks the pin against the run copy's NPZ (`:281-297`); the production chunker gets `scorer_config_json`, then `bind_jobs` and `bind_history` (`:797-806`); each chunk runs the worker's on path (parse delivery, verify chunk and history bytes, `scorer_config`, row stamps; `:564-615`); aggregate checked with `check_aggregate` and `check_aggregate_history` (`:884-899`); pending record (`:300-317`); Phase 6; `publish_step3_record` (`:919-922`); run record `step2` block (`:975-988`). Off: the record's `args` omit the two options (`recorded_args`, `:271-278`) | |
| `scripts/diagnostics/e2e_step5_shim.py` | `--readback off\|on` (`:171-176`); on adds `readback` (device: CUDA_VISIBLE_DEVICES at start, torch CUDA state after the module, each child call's CUDA_VISIBLE_DEVICES; Step 2 argv with each file's sha256) to `shim_summary.json` (`:116-162`, `:296-297`). Off: summary unchanged. The module argv passes through unchanged, as before | |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | `--sections W,G` and `--g-workers` (`:1611-1618`); W1-W13 moved unchanged into `w_section` (`:1180-`); G section (`:615-1178`) | |
| `tests/fixtures/wf_gate/u1/gate_hooks_stub.py.txt` (new) | self-test stub of the two gate hooks (a `.py.txt`, so no stray `.py` enters the tree; memory note on Gate 22) | |

Not touched: the grader, the vote harness, `prediction_generator.py`, Step 5's module, `utils/step2_config.py`, any
gate module, reservation reader, apply path or service.

## E. Gates (all CPU, synthetic fixture)

**Final G lane: 82 of 82 pass** (80 G gates plus the two W7 no-write gates, which run in every lane).
Summary `data/e2e_wf_selftest_20261201_215505_G/selftest_summary.json`. Driver runs: 20, four side by side, 1,458 s.
Total 1,461 s on the shared box. Code under test, sha256: driver `eca28835…a2f405`, harness `d887457d…e936e`, shim
`78a96a51…a282e`, self-test `ac0a6f33…abcb5cb`, stub `43c0ae6e…a2be`. **W lane: 108 of 108 pass**
(below).

"E2E" = a full driver run on the fixture (360 rows, 80 survivors, LightGBM, 2 trials, 3 folds, k 20, pooled).
"in-proc" = the driver's own check function called on real R0 records. "pre" = `--check-only`: refused before any
write. The **R0** run is two origins (`[178, 214)`, `[214, 250)`), incumbent Step 2 off, challenger Step 2 on, rc 0.

| Gate | What passes | Mutants (each killed) | Level |
|---|---|---|---|
| G01 control | No `--arms-file`: the driver, harness and shim at `75dc413` and now, run from a tree at the same path with the same arguments (origin 1, pools 20 and 60, three session views): the same 109 json/jsonl files after `g01_compare`'s stated normalisation. Precondition: the three files are identical at `673bfad` and `75dc413`. Non-vacuity: the old side ran the old bytes | `default_arms_injected` (arms layout with no arms file): the file lists differ | E2E |
| G02 | Each arm has its own copy, Step 3, Step 5, frozen, winner, vote and grade dirs per origin, none overlapping; `split` is shared; train sha, seal and grade block are equal across arms | fault `challenger_reuses_incumbent_step3` → rc 7 "G02"; `isolation_unchecked` → G02 no longer fires (the run then stops at G07) | E2E |
| G03 | One study file per Step 5 dir, holding exactly the declared 2 trials, four distinct dirs; a planted `optuna_studies/` before launch → rc 7 "G03"; a 4-trial study where 2 were declared → refused; the read-only check leaves no sqlite sidecar | `study_not_checked`, both E2E and in-proc. With the driver's check off, the older Step 5 check stops the run (rc 3, own gate) | E2E + in-proc |
| G04 | Train file = `[0, T)`, split total = dataset rows, Step 5 sidecar `training_window.draw_count = T`, every vote's seal = cutoff = history length = `b_i` | fault `train_off_by_one` → rc 4 "G04"; `cutoff_unreconciled` → G04 no longer fires (L1 then stops it, rc 4) | E2E |
| G05 | Step 3 exit, status and error rows recorded per arm and origin (0); one error row refuses (max 0); `--step3-max-error-rows 1` admits it | `step3_error_rows_dropped` | in-proc (+ E2E record) |
| G06 | Scored file, run-copy NPZ, Step 3 binding record, every frozen winner and family re-hashed right before the first vote | fault `swap_scored_file` → rc 4 "G06"; `scope_rehash_skipped` → G06 no longer fires (the result verifier then refuses, rc 3) | E2E |
| G07 | On arm: Step 3 records the declared config and pin sha, every row carries `metadata.step2.config_sha256` = declared, binding record published; Step 5's argv (shim read-back, file sha256s) and sidecar `data_context.step2` = declared; the vote's frozen sidecar records the declared config. Off arm: no stamp, no `step2` anywhere. Plus declared config or pin sha wrong → refused (pre) | (a) fault `arm_on_runs_off` → rc 7 "G07"; (b) fault `swap_step2_config` (another valid pin written after the declaration) → rc 7 "G07"; `step2_readback_off` kills both (the verifier then refuses, rc 3); (c) `step5_other_pin` → rc 3, item 4's own Step 5 check names it, and still rc 3 with the read-back off | E2E |
| G08 | (a) unequal k → refused; (b) both 99 against the gate's 100 → refused; (c) a declared target missing from one arm → refused; (d) an undeclared abstention → refused; R0's pools pass under `raw_pool_size`; `exact` on R0's real pools refuses (histogram below). Also: `abstention.allow true` and a missing `distinct_k_rule` refuse (pre) | `unequal_k_accepted`, `low_k_accepted` (pre); `pair_targets_unchecked`, `abstention_unchecked`, `distinct_k_unchecked` (in-proc on R0 pools) | pre + in-proc |
| G09 | Declaration sha wrong at start → refused (pre); fault `edit_declaration` (one byte after origin 1's first arm) → rc 2 "changed or vanished" | `declaration_recheck_skipped`: the run's re-check no longer fires; `verify_arms_result`'s declaration re-hash then refuses (rc 3, own gate) | pre + E2E |
| G10 | R0's result on a faithful copy verifies: 4 partitions, 4 different config IDs (two origins x two arms) | (a) one origin's `config_id` forged; (b) origin 2 dropped, self-hash recomputed; (c) a draw row removed with hashes and counts updated; (c') removed in place; (d) `above_chance` planted; (e) edited without recomputing the self-hash: each refused by a named check; CLI form exits 7 | in-proc on R0 output |
| G29 | (a) mixed arm devices, and a declared cpu try with `--vote-allow-gpu`, refused (pre). Every child's device is read back: Step 3 per-chunk `torch_cuda_available`, Step 5 shim `readback.device`, vote `cuda_visible_devices`; all cpu in R0. (b) each of the three, read as if `cuda` were declared → refused; LightGBM is cpu under a cuda try (`S88_FORCE_LGBM_CPU`) | `mixed_device_accepted` (pre, two cases); `device_fallback_accepted` (Step 3, Step 5, vote) | pre + in-proc |
| Gate hooks | Module absent → refused (this tree, so a real two-arm run refuses today); stub reservation refuses → refused; horizon after a grade block start → refused | (refusals) | pre |
| Other refusals | Step 2 config on an off arm; per-origin map not covering the origins; passthrough carrying `--step2-apply`; harness `--step2-apply on` without `--step2-config`; valid arms file passes `--check-only` and writes nothing (non-vacuity) | — | pre |

R0 primary-pool distinct-k histograms (k = 20, 36 draws per partition): incumbent o1 `{19: 6, 20: 30}`, challenger o1
`{19: 6, 20: 30}`, incumbent o2 `{19: 8, 20: 28}`, challenger o2 `{19: 9, 20: 27}`. Config IDs: incumbent o1
`f1562310…`, challenger o1 `47715e64…`, incumbent o2 `89f67172…`, challenger o2 `acb16ece…`.

**First G runs, for the record.** Run 1 (8 side by side, 1,172 s): 77 of 80. Run 2 (4 side by side, 1,652 s): 81 of
82. Every failure was in the self-test's own construction, not in the driver; §F item 4 lists them. Driver, harness and
shim were byte-identical across all three G runs and the W lane (each run record's `code.sha256`).

**W lane (the existing checks): 108 of 108 pass.** Summary
`data/e2e_wf_selftest_20261201_210621_W/selftest_summary.json`, 4884 s, run side by side with G
runs 1-3 on the same box (it took 893 s alone on 2026-11-25, `~/tfm_worktrees/ll6-land/data/e2e_wf_selftest_20261125_184312`).
W1-W13 run unchanged inside `w_section`. The lane started before the last self-test edits, which touched only the
G section (`g_norm`'s time and key normalisation, the G03 and G09 kill conditions), which `--sections W` does not
run. Its summary's `selftest_sha256` (`ac0a6f33…`, the final file) is hashed when the run ends
(`e2e_walk_forward_selftest.py` main, `sha(__file__)` in the summary), so it does not identify the bytes that
started. Driver and shim sha256 in that summary, and harness sha256 in its run records: the final bytes.

## F. Facts and open points (no verdict about TFM)

1. **Distinct k (U1-3).** Measured on the fixture (80 survivors, k = 20): 6 to 9 of 36 primary pools per arm and origin
   have 19 distinct values (R0 `distinct_k_histogram`). Code: Step 6 takes the top `pool_size` survivors' votes with no
   de-duplication (`prediction_generator.py:953-966`). Recorded for run H at k = 100: 9-10 of 1,807 draws had 100
   distinct values (`READY_H6_VOTE_HARNESS_20261123.md:18`). Prediction: with `distinct_k_rule: exact` and k = 100,
   nearly every real try ends ERROR at the pairing check, before any hit is counted. With `raw_pool_size`, both arms
   carry raw length k and per-draw distinct `k_t <= k`; the grader's chance leg already uses per-draw distinct `k_t` (Poisson-
   binomial with `p_t = k_t/draw_space`, `e2e_grader.py:50`; `k` = distinct count per row, `:570`), and the paired leg compares draws where the arms differ. Which rule the gate uses is
   for the gate lane and the owner. Settling measurement: the distinct-k histogram of the actual try-1 pools, which
   this driver records per partition.
2. **G05 and G29 (b) are checked in-process**, not by a fault injected through a full run: G05 on R0's real Step 3
   record with one row marked as an error, and G29 (b) on R0's real Step 3, Step 5 and vote records read as if `cuda`
   were declared. A CUDA read-back on a real card is **UNVERIFIED** (no GPU job allowed).
3. **G07 (c)** (Step 5 given another pin) is refused by production item 4 code (`_item4_step2_check`,
   `meta_prediction_optimizer_anti_overfit.py:3318-3345`) before the driver's read-back is reached; with the read-back
   off it is still refused. The gate records that, rather than claiming the driver's check caught it.
4. **Second lines found while testing.** With the driver's G03 check off, the older Step 5 check
   (`e2e_step5_check.py:116-135`) stops a run that has a stray study file. With the run's G09 re-check off,
   `verify_arms_result`'s declaration re-hash refuses the result. The first G run (77 of 80) failed those two mutant
   gates because they demanded exit 0. Both gates now credit the specific message and record the second line as its
   own gate. The third first-run failure was G01's comparison, which did not normalise Step 3's time-stamped results
   folder name (`full_scoring_results_<YYYYmmdd_HHMMSS>`). Run 2's one failure was G01 again: wall-clock values under
   key names the list missed (`created_utc`, `started_at`, `completed_at`, `generated_utc`, a log line's time), file
   `mtime`, and the vote record's `memory` and `timing` blocks. Checked offline on run 2's kept outputs before the fix
   was rerun: with ISO times matched by pattern and those three keys dropped, all 109 files are equal, and the mutant
   is still caught. Run 3 passed.
5. **G01 identity is stated, not literal bytes.** Two runs of the same code differ in timestamps, and a Step 5 sidecar
   carries its write time, so its sha256 and every hash and `config_id` derived from it differ between any two runs.
   G01 therefore compares the same file list and every `.json` / `.jsonl` after removing time and resource fields,
   replacing 64-hex digests and time stamps, and dropping each run record's `code` block (`g01_compare`, selftest
   `:751-783`). Pools, hits, ranks, CV scores, argv and every key set are compared. The old side runs the driver,
   harness and shim of `75dc413` from a tree at the same path. The three files are identical at `673bfad` (the plan's
   reference) and `75dc413` (gate G01 precondition).
6. **U1-5.** In a no-arms run, `--step3-extra-args "--step2-apply on ..."` now reaches the harness. Step 5 under off
   refuses stamped rows, so such a run fails closed. Refusing it in the driver would add to the no-arms run record and
   break G01.
7. **Plan items not in U1:** provenance (G07b), future-suffix perturbation (G07c), reservation (G11), ledgers (G12),
   horizon derivation (G13), budget, verdict, apply, journal and service. They belong to other agents. The two hooks U1
   needs are §C.
8. **Selfplay interface unchanged.** `selfplay_window` (`e2e_walk_forward.py:827-850`) is not changed. In arms mode the
   frame is the same.

## G. How to run

```bash
source ~/venvs/torch/bin/activate
cd <worktree>
python3 -B scripts/diagnostics/e2e_walk_forward_selftest.py --sections W &              # lane 1: W1-W13 (108)
python3 -B scripts/diagnostics/e2e_walk_forward_selftest.py --sections G --g-workers 4 &   # lane 2: the U1 gates
wait
```

Outputs: `data/e2e_wf_selftest_<stamp>_W/` and `..._G/`, each with `selftest_summary.json`; the G side also writes
`g_arms_result_example.json` (a real `arms_result.json` from R0).

## H. Hard rules

No commit, no push, no pipeline, no GPU or rig job, no ssh, no relay. Nothing written under
`~/distributed_prng_analysis`, `~/skipsw_run_*`, `/dev/shm/prng` or `~/miner_staging`. W7 checks the main tree's git
status and `__pycache__`. **One existing check touches run H inputs:** W11 runs the run H wrapper scripts, whose
preflight is the driver's `--check-only` on `~/skipsw_run_thr3030` (`docs/drafts/loop_v1/runH_commands/01_sieve_on.sh:46`;
self-test docstring `:51`, "Needs the run H inputs ... (read only)"). That loads the run H dataset into memory to check
its sha256 and frame; no draw value is printed, nothing is written there, and the launch that follows hits a stub
`taskset`. It is part of the 108 that had to stay green, so it ran unchanged. The new G gates read no run H file.
`distributed_config.json` untouched. Scratch helper scripts are in `/mnt/scratch/tfm_scratch/s37b_u1/` (outside the
repo). My two smoke-run folders under `data/` were deleted; the self-test folders are kept as evidence. The owner's B16
and O-6 ruling is not touched by U1.
