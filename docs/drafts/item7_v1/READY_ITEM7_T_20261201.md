# READY · Item 7 Lane 1 · unit T (blind test agent) · 2026-12-01 (task s38)

## Prior record

**Searches run** (worktree `/mnt/scratch/tfm_worktrees/sub/20261201-211315-s38_T`, HEAD `75dc413`).
Scope SC = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.

| # | Command (`/bin/grep -rliE <pat> SC`) | Hits |
|---|---|---|
| T1 | `walk_forward_gate_blind\|blind test agent\|wf_gate/blind` | 0 |
| T2 | `test agent.*blind\|blind.*test agent\|writing blind` | 0 |
| T3 | `walk_forward_gate_io\|gate_reservation\|search_horizon\|step2_provenance` | 0 (the names exist only in the build brief, outside SC) |
| T4 | `CONFIG_UNKNOWN_KEY\|SLICE_CLOSED\|CADENCE_UNSET` | 0 |
| T5 | `/bin/grep -n "item 7\|Item 7" docs/TODO_CONSOLIDATED.md` | `:7`, `:29`, `:40`, `:43` (item 7 widening, item 4 closes on item 7's first case); no blind-test record |
| T6 | Owner files, main tree, read-only: `OWNER_GO_lane1_after_reboot_20261201.txt` (sha256 prefix `dce1951dd4d0`), `OWNER_RULING_step23_faults_first_20261201.txt` (`fcad27ce471d`) | quoted in the task; read in full |

**Documents that already decide, authorise or record the subject.**
- Build brief `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md` (copied unchanged from the s37a worktree; sha256 `3897b100…59fb7` on both copies): §1 (T owns `tests/test_walk_forward_gate_blind.py`, `tests/fixtures/wf_gate/blind/`), §2 frozen interfaces, §3.5 (T's job), §4 settings, §5 gates.
- Plan v3 `docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md` §B.2b-§B.13, §Q1.B/D, §Q4, §C Lane 1 table; plan v2 §B.7-§B.13 and gates G01-G32 (`PLAN_ITEM7_v2_20261201.md:404-440`) for rows v3 keeps.
- Verification report `/mnt/scratch/tfm_worktrees/sub/20261201-192621-s36d_verifyR2/docs/drafts/item7_v1/VERIFY_BETA_R2_ITEM7_20261201.md` (fix column).
- Owner go `OWNER_GO_lane1_after_reboot_20261201.txt`: "ok we are back up- please proceed".

**Labels.**

| Item | Label |
|---|---|
| The blind test file and its child doubles | NEW (build artefact for brief §3.5) |
| Every gate and setting a test checks | ALREADY RECORDED (brief §4-§5, plan v3 §C, verification report); the tests are NEW |
| The ADAPTER block (shapes the brief does not freeze) | NEW; proposed names only, no design change |
| `agents/watcher_agent.py` fails as a bare script without `PYTHONPATH` at HEAD (§6 item 1) | NEW as an observed fact, UNVERIFIED as to whether it matters in production (not searched) |
| CHANGES A RULING | none |

**Not searched.** The host outside the two owner files; ser8 archives; private remotes; project files outside the
repository; the other units' worktrees (forbidden by the task); production state; rigs.

**Rules kept.** T read only the brief, plan v3 (and the v2 gate text it keeps) and the verification report, plus
`CLAUDE.md` and `AGENTS.md`. No unit code was read. Two pre-existing non-unit facts were taken **by behaviour, not by
reading source**: `inspect.signature`/docstrings of `utils/step2_config.py` (to build a synthetic pinned config
fixture), and the value of `agents.watcher_applied_record.SETTING_SOURCES` at HEAD. No commit, push, pipeline, GPU,
rig, ssh or relay. No real draw value: every row, pool and dataset in the tests is synthetic. Nothing was written in
the main tree, `/dev/shm/prng`, `~/miner_staging` or any `~/skipsw_run_*` tree.

**Yardstick.** These tests check the plumbing of an instrument. They say nothing about TFM. The hit rate of any setting
the gate will compare, on unseen draws: **UNAVAILABLE**.

---

## 0. Differences from the brief (top of report, as the task asks)

1. **None found between brief and code**, because T read no unit code (blind by rule). The only code facts T met:
   - `agents/watcher_agent.py --help` run as a bare script from the repo root exits with
     `ModuleNotFoundError: No module named 'agents'` (`agents/watcher_agent.py:75`, from the traceback). The test
     sets `PYTHONPATH=<repo>` (`tests/test_walk_forward_gate_blind.py:1633-1637`). Whether production launches it
     differently: UNVERIFIED (not searched).
   - `SETTING_SOURCES` at HEAD = `{operator, loop_context, manifest_default, health_retry_rule, step1_pin,
     watcher_internal}`: no `gate`, which matches brief §3.3.
   - `utils.step2_config.write_config_and_pin(params, config_path, *, producer, inputs)` needs `inputs` values as
     `file_identity(...)` dicts keyed `survivors_npz`, `train_history`, `holdout_history` (found by calling it; the
     first guess with plain paths raised `AttributeError: 'str' object has no attribute 'get'`).
2. **Shapes the brief leaves open** are isolated in one ADAPTER block (`tests/test_walk_forward_gate_blind.py:52-80`),
   marked PROPOSED, for the lead to map after the merge without touching test bodies (§5 below).

## 1. What was built

| File | Lines | What |
|---|---|---|
| `tests/test_walk_forward_gate_blind.py` | 2,008 | 99 test functions, 212 collected items; sha256 `17b0fa9d576816d3997f3a8dfcbe640180de15ba88ea4d16ac3ba308e3fd841d` |
| `tests/fixtures/wf_gate/blind/fake_wf.py` | — | child double for the driver: writes `ARMS_RESULT.json` with every brief §2.2 field and per-origin pool files; logs argv and whether the declaration and `TRY_DECLARED` were durable at its start (G09); prints a nonce (G19c d) |
| `tests/fixtures/wf_gate/blind/fake_grader.py` | — | child double for the grader: output folder from the `/grade/<arm>/origin_<j>` argv value (brief §2.5); writes pre-computed `per_draw.jsonl` and a `grade_summary.json` whose `above_chance`/headline may be a planted lie (G10 d); logs `--mode counted`, `--per-draw-detail off`, any `"development"` JSON argument (R22) and whether an OPEN exposure line existed at its start (G12); prints a nonce (G19c c) |
| `tests/fixtures/wf_gate/blind/wfgb_common.py` | — | shared helpers for the two doubles (synthetic pools) |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_io.py`, `ref_reservation.py`, `selfcheck_plugin.py` | — | **reference doubles written by T from brief §2.1/§2.3 only**, to prove the tests are not wrong or vacuous; ten switchable mutants. Not production, not a candidate implementation; loaded only with `-p selfcheck_plugin` |
| `docs/drafts/item7_v1/t_blind_evidence/` | — | run logs below; `SHA256SUMS_prefix.txt` (sha256 `cbcd07af…c364`) |
| `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md` | — | copy, unchanged |

Fixture sha256: `fake_wf.py` `6cfa4f42…7d137`, `fake_grader.py` `09c06a66…66f4`, `wfgb_common.py` `eb24cf12…9999`,
`ref_io.py` `0dc31c1f…63f7`, `ref_reservation.py` `15de498b…eb`, `selfcheck_plugin.py` `b12659b1…2545`.

Owner-by-hand files in T's list: **none** (T owns only test files).

Run safety built into the tests: state roots under `$WF_GATE_BLIND_ROOT` (default `~/.cache/tfm_wf_gate_blind`), never
`/tmp`; every CLI `--test` config points the children at the doubles (`safe_children`, `:300-307`), so a unit that
wrongly admits a try runs a double that exits at once, never the real driver; run-path tests use a unique slice name
`TB<hex>` and delete exactly `<repo>/data/wf_gate/TB<hex>/` afterwards; `/tmp/agent_halt` is never created.

## 2. Coverage, gate by gate (file:line in `tests/test_walk_forward_gate_blind.py`)

| Gate / setting | Unit | Tests (line) |
|---|---|---|
| §2.1 io: error codes, `gate_paths` layout, refused roots `/tmp` `/dev/shm` main tree, canonical atomic write, jsonl append, write-once blob + `BLOB_MISMATCH`, instance lock busy from another process, journal lock timeout, `seq`/`time_utc`/`prev_sha256` chain + `JournalCorrupt` on edit and on a dropped line, STOP round trip + `stop_history` | U3 M0 | `:391`, `:402`, `:423`, `:430`, `:438`, `:452`, `:463`, `:483`, `:495`, `:507`, `:535` |
| G25 (f) `write_stop` and CLI `--stop` complete while another process holds both locks | U3/U2 | `:550`, `:686` |
| §4.1 every registered default (22 keys incl. v2 B.13), schema, A active `[4402, 9428)`, B sealed `[9428, 14453)`, node α, calibration scenario split, unknown key → `CONFIG_UNKNOWN_KEY`, unknown enum value refused (12 keys), registered alternates accepted (9) | U2 | `:594`, `:602`, `:614`, `:625`, `:640`, `:653`, `:667` |
| CLI exit codes 0/2/4/5; `--stop` does not reconcile, `--status` does (corrupt journal); P2 config never written | U2 | `:676`, `:698`, `:713`, `:724`, `:735` |
| G19c (a)(b) status publishes `CONTINUE` for FAIL/INSUFFICIENT/ERROR, no p-values; read-sealed records `SLICE_EXPOSURE_READ` and closes the slice; (e) a read that cannot be recorded prints nothing | U2 | `:746`, `:763`, `:778` |
| G09 positive control: declaration file, `TRY_DECLARED` with its sha, node α ≤ 0.005, `tries_used` 1 | U2 | `:800` |
| G27 (c) cadence null → `CADENCE_UNSET`; G20 allowlist, (a) bad type, (d) no-op; G07b (3) no provenance; G14 (b) `--test` on B | U2 | `:819`, `:828`, `:838`, `:847`, `:856`, `:868` |
| G15 budget `SLICE_SPENT`; (a) crashed try keeps its line, next index 1; (b)(c)(d) PASS closes A whatever follows; (e) after restart (fresh process); (f) closing A does not open B | U2 | `:878`, `:890`, `:902`, `:915`, `:926` |
| G35 (a) `PRE_INTAKE`; (b) request made during STOP is `STOPPED` when read after the clear; G26 one action per request; B.8 regime with fleet route off → `REGIME_ROUTE_OFF`; `requests.jsonl` mirrors the journal | U2 | `:954`, `:965`, `:982`, `:1000`, `:1012` |
| G16/G17/G19 five planted scenarios (lift PASS; paired-only, chance-only, p between node α and α, null → FAIL); both p-values equal a scipy recompute to 1e-12; `n_common`; never copies `above_chance`/headline; `TRY_ENDED` carries the result sha; PASS and `slice_state: CLOSED` in one line (Finding 3); non-PASS published `CONTINUE` | U2 | `:1175` |
| G18 `n_min` → INSUFFICIENT; G10 (b) origin dropped, (c) row removed, (d) planted `above_chance` lie; G08 (e) unequal k, both k 99, undeclared abstention; `WF_RESULT_INCOMPLETE` | U2 | `:1204`, `:1215`, `:1232`, `:1241`, `:1251`, `:1267` |
| G09 declaration durable before wf; wf `--out-dir` = `<repo>/data/wf_gate/<slice>/try_0`; G12 exposure OPEN before grading, whole span, CLOSED after; grader called once per (arm, origin), counted, detail off, no development block, output under the sealed try; G31 no fleet child; G19c (c)(d) child stdout only inside the sealed try, not in gate output or status | U2 | `:1277`, `:1291`, `:1305`, `:1321`, `:1336` |
| G19b Beta composite reproduces ≈1.9 % for `per_draw_exact` and ≤ α for `test_supermartingale` | U2 | `:1360` (ADAPTER `calibration`) |
| G21 apply off → `APPLY_OFF`; (a) FAIL → `NOT_PASS`; (c) no calibration record; Q6 STOP present at apply | U3 | `:1385`, `:1395`, `:1406`, `:1415` |
| G33 reconcile aborts an open `INTENT` (staging deleted, live untouched, idempotent); rolls forward after `COMMITTED` (one commit line); G25 STOP between `STAGED` and commit → abort | U3 | `:1457`, `:1490`, `:1477` |
| G24 rollback restores settings blob and checkpoint, with and without STOP (G25 g), via `ROLLBACK_INTENT … rolls_back`; (c) missing checkpoint never silently named | U3 | `:1509`, `:1529` |
| Loop hook: no `active.json` = today; G22 merges allowlisted keys only, `active_sha256`, `n1_source: gate:<d>`; Q6c pointer disagrees → refuse | U3 | `:1554`, `:1563`, `:1579` |
| G28 (c) `entitlement_due` reads the counter, not the primary trigger (3 cases); no entitlement → never due; `ENTITLEMENT` journal line | U3 | `:1593`, `:1606`, `:1615` |
| G22 (b) N1 knows source `gate`; `--loop-gate-settings` in `watcher_agent.py --help` | U3 (owner-by-hand) | `:1628`, `:1633` |
| §2.3 reservation: light import, `RESERVATION_MISSING` (no file; no `reservation`), default path; G11 clean ranges admitted for all 7 purposes (half-open at A start); A refused outside a try (3 spans × 7 purposes); G14 B refused by every no-flag purpose incl. `gate_try` (3 spans × 8); `gate_try` admits A only with the real declaration sha, never B | U4 | `:1656`, `:1665`, `:1675`, `:1686`, `:1697`, `:1705`, `:1714`, `:1729` |
| `date_session_map_sha256` exact formula, value-free, order-sensitive; Q3 dataset sha match, append admitted by key prefix, refused under `sha_only`, shifted key map refused; wrong dataset sha refused | U4 | `:1757`, `:1786`, `:1794`, `:1803`, `:1813`, `:1825` |
| G13 `check_against_slice` (h = start allowed, start+1 refused, at end inside, after slice refused); unknown horizon refuses; trial table alone is no authority | U4 | `:1842`, `:1853`, `:1863` |
| G20 (b) `expect_npz` required, NPZ mismatch; G07b (3) no provenance, (1) horizon inside A, (2) A-derived selection input, (d) hand-edited config with valid pin; G20 (c) search-space mismatch refused (fixture builds a real mismatching pin with the existing writer and checks the precondition) | U4 | `:1923`, `:1932`, `:1945`, `:1954`, `:1964`, `:1974`, `:1987` |

## 3. Results

### 3.1 At HEAD `75dc413` (units absent): 212 / 212 red, 0 pass

Four lanes in parallel (`docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane{1..4}.txt`): 73 + 30 + 39 + 81 failed,
212 unique, none passed. Reasons (one full run, `COLUMNS=400 -rf`):

| Count | Reason |
|---|---|
| 105 | `UNREACHED configs/walk_forward_gate.json` (U2) |
| 57 | `UNREACHED utils.gate_reservation` (U4) |
| 31 | `UNREACHED agents.walk_forward_gate_io` (U3 M0) |
| 8 | `UNREACHED utils.search_horizon` (U4) |
| 7 | `UNREACHED utils.step2_provenance` (U4) |
| 1 | `UNREACHED agents.walk_forward_gate_stats` (U2) |
| 1 | `test_G22b_n1_has_gate_source`: `gate` not in `SETTING_SOURCES` (red on old code for the right reason) |
| 1 | `test_watcher_agent_has_loop_gate_settings_option`: option absent at HEAD (after the `PYTHONPATH` fix) |
| 1 | `test_reservation_module_is_light`: import fails in the child |

No absent module produced a pass or a skip.

### 3.2 Self-check of the tests against T's reference doubles (not the units)

`PYTHONPATH=tests/fixtures/wf_gate/blind/selfcheck python -m pytest -p selfcheck_plugin … -k "<io, reservation,
horizon subset>"`, eleven runs in parallel (`t_blind_evidence/selfcheck_*.txt`):

- Baseline (no mutant): **84 pass, 1 fail** — the fail is `test_io_stop_file_under_tmp_refused_at_config_load`, which
  needs U2's `load_gate_config` (expected UNREACHED).
- Every mutant is killed (tests that fail beyond the baseline):

| Mutant in the reference double | Killed by |
|---|---|
| `io_no_root_check` (no `/tmp`, `/dev/shm`, main-tree refusal) | `test_io_state_root_refused` ×3 |
| `io_pretty_json` (non-canonical write) | `test_io_atomic_write_json_canonical` |
| `io_blob_overwrite` (existing blob not compared) | `test_io_blob_write_once_and_rehash` |
| `io_blob_no_rehash` (read without re-hash) | `test_io_blob_write_once_and_rehash` |
| `io_no_chain_check` (journal chain unverified) | `test_io_journal_chain_and_corruption` |
| `io_stop_takes_journal_lock` (Q6: STOP behind the lock) | `test_G25f_write_stop_never_waits_on_locks` |
| `res_closed_interval` | `test_G11_clean_ranges_admitted_for_every_purpose` ×7 |
| `res_active_unchecked` (active A admitted outside a try) | `test_G11_active_A_refused_outside_a_gate_try` ×21, `test_G11_gate_try_admits…` |
| `hz_after_accepted` (window after the slice accepted) | `test_G13_check_against_slice` ×2 |
| `hz_closed` (closed interval at slice start) | `test_G13_check_against_slice[4403-…]` |

The doubles `fake_wf.py`/`fake_grader.py` were smoke-run on their own (scratch `/mnt/scratch/tfm_scratch/s38_T/smoke`):
both exit 0, `ARMS_RESULT.json` holds every §2.2 field, the grader finds its arm and origin from argv and logs the
counted/detail/exposure checks. The scenario arithmetic was checked: lift p_chance 7.6e-11, p_paired 1.09e-07 → PASS;
paired-only 0.514 / 4.6e-06; chance-only 7.6e-11 / 1; between-alphas **0.0106** / 1.3e-09; null 0.514 / 0.526.

The run-path, intake, apply-path and provenance tests **could not be self-checked**: writing reference doubles for
U2/U3 would mean writing the gate. They are the tests most likely to need ADAPTER mapping (§5).

## 4. What is red until the merge, and why

Everything (§3.1). Each test turns green only when the frozen name it calls exists and behaves as the brief says. Tests
that also depend on an ADAPTER shape stay red after the merge until the lead maps that shape:

| Depends on | Tests |
|---|---|
| `child_cfg_keys` (how the gate is pointed at a child; brief 2.2/2.5 say the gate runs wf and the grader but not how the path is set) | every `RunScenario` test (`:1175`-`:1360`) and every CLI `--test` test (`safe_children`) |
| challenger JSON shape (`challenger_settings`, `challenger_retrain`) | all `declare_try` tests, run path, `:713`, `:724`, `:735`, `:915` |
| arm ids/roles `incumbent`/`challenger` for the retrain-policy try (likely `fresh`/`stale` in U2) | run path |
| per-draw row `status: "ok"`, summary file name `grade_summary.json` | run path |
| `calibration` function name, `(cfg, scenario, *, pass_test, replicates, seed)`, return `false_pass_rate` | `:1360` |
| Chapter 13 request file shape (`created_at`, `evaluation.trigger_type`), `REQUEST_SEEN` dicts returned with key `class` | intake tests |
| cooldown file `.chapter13_cooldown_state.json` key `runs_since_retrain`; ctx key `c13_evaluation` (irrelevant under rule `counter`) | G28 |
| loop pointer location: T writes it at both `<ws>/training_checkpoint.json` and `<ws>/loop_runs/training_checkpoint.json` | loop hook tests |
| slice and reservation key names (found by value from the shipped config: entries holding 4402/9428 and 9428/14453; reservation keys by name fragments `sha`, `count`, `map`) | config, reservation, run path |

## 5. Open points and names not reached

**Not reachable through a frozen name (no test written, or only partly):**

1. G01-G07, G07c, G13b, G13c, G29, G28 (a) — U1/U1b driver gates; the selftest owns them.
2. G19b mutant "an anti-conservative test must fail calibration" — needs U2's harness to accept an injected test.
3. G23 (N1 intent row before `Popen`; `lock_timeout` refuses a gate launch; dispatch evidence vs intent): the N1
   functions' signatures are not frozen. Only `SETTING_SOURCES` is tested.
4. G32 end to end (needs the loop, Steps 3/5/6): integration, the lead's proof.
5. G34 stale PASS: the declaration schema (`incumbent` digest, live generation, loop identity fields) is not frozen.
6. G35 first-slot rule, `FOREIGN_WORKSPACE`, wrong lineage, uncounted grade: how a request is tied to a workspace and
   lineage is not frozen. G30 `RATE_LIMITED`: with `fleet_route: off` regime requests are `REGIME_ROUTE_OFF`; no other
   rate-limited class is specified.
7. G25 (h) a reader paused between the two writes, (i) lock order; G33 crash between **every** pair of writes (only
   two crash points are planted).
8. G28 (b)(d) `COOLDOWN_RESET` idempotent on `(d, cycle_id)`: `loop_after_step` ctx/result shapes are not frozen.
9. `stop_present` honouring `/tmp/agent_halt`: a live path; T does not create it.
10. Horizon positive cases: parent chain (G13 f), incomplete trial ledger (G13 e), `search_bounds` shape.
11. `validate_step2_proposal` positive path, `WINNER_MISMATCH`, `STUDY_SNAPSHOT_MISMATCH` (study snapshot format not
    frozen); `e2e_step2_local.py` write-path refusal; selfplay `sieve_params` mapping; `step1_screen.check_block`,
    `window_optimizer` split and `e2e_build_run_copy` call sites (U4 owns those mutants).

**Weak spots the attack agent should look at:**

- `test_G21c` (`:1406`), `test_Q6_apply_with_stop_present_refused` (`:1415`) and `test_G24c` (`:1529`) accept any
  `GateError`; each also asserts no `INTENT` line (or no dangling checkpoint), but a unit that refuses for an
  unrelated reason would still pass them. Check `str(e)` on the merged code.
- The refusal tests of `declare_try` rely on the positive control `:800` passing; if the challenger ADAPTER is not
  mapped, the positive control is red and the refusals may pass for the wrong reason. Read them together.
- `test_G19b` runs 2 × 20,000 replicates through U2's harness; its CPU time is UNMEASURED.
- `test_G33_reconcile_rolls_forward_after_commit` plants `COMMITTED.active_sha256` from T's own `active.json` object;
  if U3 checks that sha against its own rebuild it may refuse for a field-set difference rather than a fault.

**For the lead.**

- Seven new untracked `.py` files (the test and six fixtures). Memory note: the Phase-4 coexistence gate 22 goes red on
  any stray untracked `.py`; land or list them together.
- `data/` and `gate_state/` are not git-ignored at HEAD (`git check-ignore` returned nothing for `data/wf_gate/x` and
  `gate_state/x`); the run-path tests create and delete `data/wf_gate/TB<hex>/`. U2's `.gitignore` lines cover it.
- Running the suite: `source ~/venvs/torch/bin/activate; python -m pytest tests/test_walk_forward_gate_blind.py`. No
  `pytest-xdist` on VM101; split with `-k` across processes (as done here, four lanes).

## 6. Scratch

`/mnt/scratch/tfm_scratch/s38_T/` (pin probe, smoke run of the doubles, red-run state roots). Nothing cited lives only
there: every cited log is in `docs/drafts/item7_v1/t_blind_evidence/`.
