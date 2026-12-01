# READY · Item 6 SYNC: lanes A+B+E, C, D, G, N and K3 in one tree · 2026-11-30

Team Alpha sync agent s24s. Worktree `/mnt/scratch/tfm_worktrees/sub/20261130-183028-s24s_item6sync` = main `2eb65de`.
Nothing was committed, pushed or launched. No pipeline, no WATCHER on the main tree, no relay, no GPU
(`CUDA_VISIBLE_DEVICES=""` on every python run), no rig, ssh or network. Synthetic draws only (year 2000-2001 dates);
no real draw value was read or printed. Clones, TMPDIR and outputs: `/home/michael/agent_lanes_20261130/s24s_item6sync/`.
At most 2 test processes at once; `free -g` was checked before each batch (17-18 GB available each time).
Line numbers are this worktree unless they name another tree.

**Yardstick.** Nothing here measures hit rate. TFM's pool hit rate against `k/1000` on draws the sieve never saw:
**UNAVAILABLE** from this build. Item 6 makes the loop's cycle (pin, grade, seal) run and be recorded every cycle;
item 7's walk-forward gate on back draws is the measurement that settles whether the loop gains an edge.

## Prior record

### 1. Searches run

Scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (this worktree), plus the main
tree's `docs/exchange/from_beta/` (read only). Command form `/bin/grep -rlE '<pattern>' $S`.

| Pattern | Hits (read) |
|---|---|
| `item 6 sync\|ITEM6_SYNC\|_land_item6` | none |
| `loop_workspace\.json\|make_loop_workspace` | `docs/exchange/to_beta/X-ITEM6-PLAN_R3_ALPHA_REVIEW_REQUEST_plan.md` only (the plan's request) |
| `execution_set_nodes` | none in `S` (lane D probe, `docs/drafts/item6_v1/PROBE_OFFLINE_D_20261130.md`) |
| `PYTHONPATH=\. python3 agents/watcher_agent` | six `docs/PROPOSAL_*` (launch form); also `docs/CANONICAL_PIPELINE_AND_CH13_WITH_STARTUP_COMPLETE.md:236` |
| `test_argv_builders_unchanged` | none in `S`; main-tree Beta reviews mention item 6 (`X-ITEM6-PLAN_R1..R3`, `X-OUTCOME-K125_R1`) |

Read in full: the six READY reports (lanes A+B+E, G, N, D (+ probe), C, K3); plan v4 §3.7d, §3.11, §4, §5
(`docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md`); owner rulings (main tree, read only)
`OWNER_RULING_no_manual_approval_20261130.txt`, `_item6_build_after_r3_`, `_item6_questions_`, `_watcher_applied_record_`;
`docs/TODO_CONSOLIDATED.md:50-53`. Each lane's own prior record stands and is not repeated.

### 2. Documents that decide or record the subject

| Subject | Where |
|---|---|
| Build item 6 from plan v4, R3's four LIVE points as required gates | `logs/e2e_session/OWNER_RULING_item6_build_after_r3_20261130.txt` |
| No manual approval; [6] every cycle; requests record-only (Q12 yes); regime route waits for item 7; BOOTSTRAP 30 in item 7 | `logs/e2e_session/OWNER_RULING_no_manual_approval_20261130.txt:1-3` |
| Item 6 row (lanes, N1 inside, K3 alongside) | `docs/TODO_CONSOLIDATED.md:52` |
| Restart rows: result present → recompute decision, Chapter 13 not re-run | plan v4 `:468-471` |
| Workspace marker, offline fleet | plan v4 §3.11 `:601-622` |
| WATCHER launch form `PYTHONPATH=.` | `docs/CANONICAL_PIPELINE_AND_CH13_WITH_STARTUP_COMPLETE.md:236` |
| Owner-by-hand landing set (`watcher_agent.py`, `agent_manifests/`) | `scripts/owner_land.py:86-87` |

### 3. Labels

| Item raised here | Label |
|---|---|
| Merge of lanes A and N in `agents/watcher_agent.py` | NEW (sync work; each lane's content ALREADY RECORDED in its READY report) |
| Workspace marker carries `stream {stream_id, watch_pointer, ledger_dir}` (lane D writer adopts lane A's reader) | NEW interface choice; requirement ALREADY RECORDED (Beta R3 Finding 1) |
| Loop passes marker `execution_set_nodes` | NEW wiring; requirement ALREADY RECORDED (Beta R3 Q4; lane D probe W-3) |
| Liveness check before the Chapter 13 `--help` probe | NEW; requirement ALREADY RECORDED (Beta R3 Q1) |
| N1 cycle link in `cycle.json` | NEW wiring; ALREADY RECORDED (plan v4 §3.10 N08; lane N open item 1) |
| N1 allowlist gains `force`, `rule_a_cap`, `execution_set_nodes` | NEW (cross-lane gap found here) |
| Lane D harness repairs (launch path, Step 6 fixture windows, blind mutant seams, E43G/E44 legs) | NEW (test-only) |
| `test_why_report_flags.py` item 6 exception | NEW; follows the recorded pattern of the W2, W3, S0 exceptions in the same test |
| Regime route / Step 0 hook not wired in v1 | ALREADY RECORDED (owner ruling `:1`, "waits for item 7") |
| K3 candidate pointer not read by v1 | ALREADY RECORDED (plan v4 Q6 `:813`; v1 is replay only) |
| CHANGES A RULING | **None** |

### 4. Not searched

The host beyond the paths named; ser8 archives; the private repository; project files not in the repository; live run
state; rigs. The lane worktrees were read, not changed.

## 1. What came in (all lane files verified against their READY sha256 before copying)

| Lane | Files |
|---|---|
| A+B+E | `agents/watcher_loop.py`, `agents/watcher_agent.py` (hunks), `tests/test_watcher_loop_lane_a.py`, `docs/drafts/item6_v1/manifest_fragments/` |
| G | `chapter_13_orchestrator.py`, `chapter_13_triggers.py`, `tests/test_c13_audit_result_g.py` |
| N | `agents/watcher_applied_record.py`, `agents/watcher_applied_types.py`, `agents/watcher_agent.py` (hunks), `tests/test_watcher_applied_record.py` |
| D | `scripts/make_loop_workspace.py`, `tests/test_loop_wiring.py`, `tests/test_loop_entry_replay.py`, `tests/fixtures/loop_replay/` |
| C | `agents/watcher_regime_step0.py`, `utils/rule_a_cap.py`, `utils/step1_search_ledger.py`, `window_optimizer.py`, `window_optimizer_bayesian.py`, `window_optimizer_integration_final.py`, `tests/test_step0_switches_item6c.py`, `tests/test_step0_trse_repair.py`, `docs/drafts/item6_v1/lane_C/` |
| K3 | `pool_contract.py`, `tests/test_outcome_known_k125.py`, `scripts/stage_release.py`, `tests/test_stage_release_k3.py`, `docs/drafts/grading_v1/k3/` |

Only `agents/watcher_agent.py` was edited by more than one lane (A, N). G and K3 touched different files
(`chapter_13_*.py` vs `pool_contract.py`); C did not touch `watcher_agent.py`.

## 2. Merged hunks, `agents/watcher_agent.py`

Three-way merge (`git merge-file`, base `2eb65de`): 3 conflicts, resolved by hand; every hunk of both lanes kept.
`git diff 2eb65de` = +77 / −13.

| Hunk | Lines | Lanes | Resolution |
|---|---|---|---|
| `WatcherConfig.progress_file` | `:393-394` | A | clean |
| `run_step(..., _pin_bundle=None, _loop=None)`, docstring | `:2061-2071` | A | clean |
| run_step entry | `:2076-2085` | A + N (**conflict 1**) | A's re-entry (sets `_loop_ctx`) first, then N's dispatch wrapper. **Wired:** N's `dispatch(...)` now passes `_loop=_loop` (`:2085`; lane N open item 1). Order: outer call sets the loop context, N wraps the inner call, the body runs once |
| loop-scoped list encoding | `:2621-2626` | A | clean |
| N1 point A `build_rows` | `:2651-2652` | N | clean |
| N1 point R (`_build_retry_params`) | `:2876-2878`, `:2899-2900`, `:2993-2994`, `:3031-3032` | N | clean |
| `_run_step_streaming` Popen | `:3116-3141` | A + N (**conflict 2**) | A's journal intent; N's `arm_launch`; A's `try: Popen / except: launch_failed; raise`; A's `started`; N's `launched`. Popen arguments unchanged |
| journal `ended` | `:3207-3208` | A | clean |
| progress path from config | `:3239-3240` | A | clean |
| argparse | `:4163-4168` | A + N (**conflict 3**) | A's `add_arguments(parser)` then N's three `--applied-record*` flags |
| N1 recorder build in `main` | `:4213-4216` | N | clean |
| loop mode branch | `:4222-4224` | A | clean |

## 3. Interface choices (where lanes disagreed or had a gap)

| # | Point | Choice | Why |
|---|---|---|---|
| I1 | Chapter 13 result (A's stub vs G's real code) | No change needed: A's constants (`agents/watcher_loop.py:62-73`) and digest (`c13_payload_sha256`) match G's `ONCE_RESULT_SCHEMA`, `_canonical_sha256`, `approval_request.status = "audit_only"` (`chapter_13_orchestrator.py:1114-1160`, `chapter_13_triggers.py:524-549`). A's probe (`c13_interface`) finds G's four flags, so the loop always passes `--approval-requests audit_only --audit-request-path` | Shown by lane D C01, C03, E25, E42 green and A G15 |
| I2 | Fixed result names vs G's "fresh paths per attempt" | Keep A's fixed `c13_result.json` / `c13_request_audit_only.json` | Chapter 13 grades (writes the grade line) in `run_cycle` step 1 before any request (`chapter_13_orchestrator.py:338-342`). So a dead grader that left the audit file also left a grade line, and reconcile stops with `grade_without_decision` (`watcher_loop.py` reconcile, plan `:469`) before any re-grade. A re-grade only runs with no grade line, hence no audit file. Not gated (UNVERIFIED by a kill test at that byte) |
| I3 | Workspace marker (D writes `watched_pointer`; A requires `stream{stream_id, watch_pointer, ledger_dir}`) | D's `create` also writes `stream` (`scripts/make_loop_workspace.py:270-274`, `LEDGER_DIR` `:61`, `--stream-id` `:428-429`) | A's form is what Beta R3 Finding 1 (stream bound at entry) needs; D's other keys kept |
| I4 | Fragment format (D read `<manifest>.json` with `default_params`; lane E wrote `<x>.default_params.json` with `manifest`, `add_keys_null`) | D's `create` reads lane E's form too (`scripts/make_loop_workspace.py:235-246`) | Lane E owns the fragments (plan §8) |
| I5 | Offline set (Beta R3 Q4) | Loop adds the marker's `execution_set_nodes` to step params (`agents/watcher_loop.py:1343-1349`); WATCHER reads it as a Step 1 declared key when it freezes the set (`agents/watcher_agent.py:1966-1975`) | Lane D's open item; E41 now green offline (0 shim calls, 0 non-loopback connects), mutant M_E41_NODES killed |
| I6 | N1 hooks on the loop path | `run_steps` calls `set_cycle`, `set_param_sources(... "loop_context")` (`watcher_loop.py:1422-1425`); `cycle.json` gets `applied_record_refs` and, on error, `applied_record_error` (`:1209-1215`). Only when `--applied-record on` built a recorder | Lane N open item 1; plan §3.10 N08. Off: no key written (lane A gates unchanged, 22/22) |
| I7 | Regime route → lane C Step 0 hook | **Not wired.** No `--regime-step0` flag on the loop | Owner: the regime route waits for item 7. v1 lists are subsets of {3,5,6} (`watcher_loop.py validate_steps`), `decide` returns `[6]` or a fixture list; nothing in v1 reaches FULL_PIPELINE. Lane C's module and gates land as they are; lane D E09/E28 report NOT_BUILT (never counted as a pass) |
| I8 | K3 candidate pointer | **Not read by v1** | Plan Q6 (`:813`): replay uses the per-cycle snapshot file, live uses K3's pointer; `load_workspace` refuses any mode but `replay`. K3's own gates (incl. KE7 interface) run green |
| I9 | Liveness before the probe | `run()` checks live children of an unfinished latest cycle before the Chapter 13 `--help` probe (`watcher_loop.py:1488-1492`); reconcile repeats it | Beta R3 Q1: a restart while a grader lives starts no Chapter 13 process of any kind. MA24 widened to remove both sites (`tests/test_watcher_loop_lane_a.py:150-155`); KILLED |
| I10 | N1 allowlist vs lane C/D manifest keys | `force` (step 0, bool), `rule_a_cap` (step 1, on/off), `execution_set_nodes` (step 1, opaque) added (`agents/watcher_applied_types.py:82-83`, `:104-106`) | With every fragment applied in a scratch clone, N's `test_registry_covers_manifest_defaults` was red without them (`unlisted` × 3) and green with them |

## 4. Open points settled

1. **`tests/test_why_report_flags.py::test_argv_builders_unchanged` (lane N).** Purpose (its docstring, `:514-515`): the
   why-report edit touches no argv or retry-params line. It has already been extended, by name and word for word, for
   each later owner-approved patch (W2, W3, Step 0 repair). Item 6 changes `run_step` on purpose (lane A's loop-only
   list encoding, proven argv-neutral without the loop by A G21; lane N's hooks change no base line). **The code is
   right; the test got a like exception**: N1 lines dropped by their `[N1` marker (lane N's draft patch), lane A's four
   `run_step` blocks undone word for word (`tests/test_why_report_flags.py:452-497`, `:538-543`), lane A's whole-file
   `+` lines taken from the recorded patch `docs/drafts/item6_v1/sync/ITEM6_LANE_A_WA.patch` (sha256 `9ba3590e…eb57`;
   each must be present, `:557-562`). Checked by planted edits in a clone: lane A block changed → FAIL; one unmarked
   line added to the argv loop → FAIL; clean → PASS. Limit: a line carrying `[N1` passes (by design, as lane N drafted).
2. **Lane C, second Step 0 freshness check.** Confirmed: `trse_step0.py:841` skips a fresh context unless `args.force`.
   Lane C's hook sends `force: True` on Step 0 (`agents/watcher_regime_step0.py:82-113`), refuses (`RegimeStep0Error`)
   when `agent_manifests/trse.json` does not declare `force` (C-A3), and C-A5 runs real `trse_step0.py`: `--force-step 0`
   alone keeps the old context, the switch-a argv recomputes. Covered, once the owner lands the `trse.json` fragment.
   Not wired into the v1 loop (I7).
3. **Lane D gates.** All run now; results in §5. Every lane D gate is green except E09 and E28, which report
   NOT_BUILT because the regime route waits for item 7 (owner ruling `:1`; `tests/test_loop_entry_replay.py` E09/E28).
   Lane D's gates were written blind; these sync repairs were needed (test side unless named):
   - harness launched WATCHER without the repo on `PYTHONPATH`, so `--help` failed with `ModuleNotFoundError: agents`
     on old and new alike (lane D read that as "flags missing"). Now `PYTHONPATH=<observer>:.` as the documented
     launch (`tests/fixtures/loop_replay/loop_harness.py:209-211`, `:554`). Red on old is now a real missing `--loop`.
   - Step 6 fixture sidecar had no label-history end; Step 6 refused to seal (`prediction_generator.py:1221-1230`).
     Windows added as `tests/test_grading_link.py:1552-1554` does (`loop_harness.py:452-458`).
   - Lane A's `--help` probe is a Chapter 13 process: the hold fixture held it instead of the grader, and E42/E44
     counted it as a grader. Hold and count now only grade calls (`--once`) (`observer/sitecustomize.py:110-111`,
     `loop_harness.py:244-247`, `tests/test_loop_entry_replay.py:197`, `:314`, `:318`, `:328`, `:373`).
   - E43G: the held grader runs on after its parent dies and writes `c13_result.json`; plan v4 `:471` then recomputes
     the decision without re-running Chapter 13. The gate knew only the no-result row; it now checks the row that
     applies (`tests/test_loop_entry_replay.py:332-345`), the decision's `c13_result_sha256` = the file's sha256.
   - Mutant seams that never reached A/G code (hits 0): M_Q3_PENDING now patches the method
     `Chapter13TriggerManager.request_approval` (`sitecustomize.py:159-176`); M_HIDE_PENDING also hides via
     `pathlib.Path.is_file/exists` (`:229-233`). M_NOFLOCK survived because lane A refuses a second runs dir for its
     own reason; E44 now requires the refusal word `WORKSPACE_BUSY` and adds the same-runs-dir leg (`:366-372`).
   - M_E43G_JOURNAL (journal lines deleted) **survives, explained**: lane A's `/proc` backstop in
     `assert_no_live_children` (`agents/watcher_loop.py`, child liveness section) still finds the live grader, so no
     second grader starts. New mutant M_E43G_NOLIVE (no liveness check at all) is KILLED (`sitecustomize.py:189-197`).
4. **Not settled here (owner / later):**
   - `execution_set_nodes` stays a workspace clone delta (`make_loop_workspace.py` adds it in the clone and records it
     in the marker). If the owner lands it into `agent_manifests/window_optimizer.json`, step0 suite G3 goes red (it
     admits only lane C's exact keys, `tests/test_step0_trse_repair.py:687-703`) and needs a like amendment.
   - A STOPPED cycle blocks the loop with no clearing command (lane A open item 7). Owner question.
   - Under audit-only, Chapter 13's outcome string still reads `pending_approval`/`escalated` (lane G open item 1); the
     loop reads `approval_request.status`. The loop does not compare the audit file's sha256 with
     `approval_request.sha256` (lane G §2 suggests it); it checks the file exists with status `audit_only`
     (`check_grade`). Small gap, not gated.
   - Lane D's `assert_offline` covers the replay half of R3 Q4 only; a live fleet path is out of v1.

## 5. Suites (final proof, fresh clones `p1`, `p2` of `2eb65de` + the sync file set, 2 lanes)

Logs: `docs/drafts/item6_v1/sync/proof/` (`SHA256SUMS`). Runner: `lane.sh.txt`, `jobs_p1.txt`, `jobs_p2.txt` there.

| Suite | Gates | Mutants | Log |
|---|---|---|---|
| `tests/test_watcher_loop_lane_a.py` (A) | **22/22** | **30/30** (29 in the batch; MA24 widened then KILLED) | `final_p1_A*.txt`, `final_p1_Amut*.txt` |
| `tests/test_c13_audit_result_g.py` (G, `G_BASE_ROOT` = `git archive 2eb65de`) | **10/10** | **17/17** | `final_p2_G*.txt`, `final_p2_Gmut.txt` |
| `tests/test_watcher_applied_record.py` (N, pytest: 13 gates + 13 red-on-old + 17 mutants + registry) | **44/44** (after the allowlist edit) | incl. | `final_p2_N.txt`, `final_p2_N2.txt` |
| `tests/test_loop_wiring.py` (D) | **9/9** | **10/10** | `final_p1_Dwiring*.txt` |
| `tests/test_loop_entry_replay.py` (D) | **8/10 PASS, 2 NOT_BUILT** (E09, E28: item 7) | **7/8 KILLED**, M_E43G_JOURNAL survives (explained §4.3) | `final_p1_Dentry*.txt` |
| `tests/test_step0_switches_item6c.py` (C) | **16/16** | lane C's 15/15 not re-run (files byte-identical to lane C's proven set) | `final_p1_C.txt` |
| `tests/test_step0_trse_repair.py` | **44/44** (HYGIENE green) | — | `final_p1_step0.txt` |
| `tests/test_stage_release_k3.py` (K3) | **13/13** + control | **20/20** | `final_p2_K3*.txt` |
| `tests/test_outcome_known_k125.py` | **11/11** | **15/15** | `final_p2_k125*.txt` |
| `tests/test_grading_link.py` | **62/62** | not re-run (K3 ran 85/85 on the same `pool_contract.py` bytes; no grading file changed since) | `final_p2_gl.txt` |
| `tests/test_why_report_flags.py` | **32/32** | 2 planted edits red (§4.1) | `final_p2_why.txt` |
| `tests/test_watcher_safety_repairs.py` | **21/21** | — | `final_p2_safety.txt` |
| `tests/test_switch_check.py` / `_units.py` | **15/15** / **5/5** | — | `final_p2_sc.txt`, `final_p2_scu.txt` |
| `tests/test_registry_repair.py` / `test_registry_ll_register.py` | **5/5** / **9/9** | — | `final_p2_reg*.txt` |

**Totals: 16 suites, 15 fully green; the 16th (D entry) is 8/8 of its built gates with 2 NOT_BUILT by owner ruling.**
After the batch two files changed (MA24 text in `tests/test_watcher_loop_lane_a.py`; the allowlist in
`agents/watcher_applied_types.py`); each was re-run in the clone that holds it (A 22/22 + MA24 KILLED; N 44/44). A `cmp`
of both clones against the final tree shows only those two differences.

**Red on old** (`LOOP_CODE_ROOT` = clean clone of `2eb65de`): D wiring 3/9 (C02, C04, W05 green by design, as lane D
recorded), D entry 0/10 (8 FAIL INTERFACE: `--help` lacks `--loop`; 2 NOT_BUILT) — `final_Dwiring_old.txt`,
`final_Dentry_old.txt`. The other lanes' red-on-old runs stand from their READY reports (files unchanged) and N's is
inside its pytest.

## 6. Default byte-identity (re-run after the merge)

| Gate | Result |
|---|---|
| A G21: no loop → Step 6 and Step 5 argv equal `2eb65de`; progress path `/tmp/cluster_progress.json` | PASS (also with every manifest fragment applied in a scratch clone) |
| N N01: record off → results, argv, every run-dir file equal `2eb65de`; module not imported | PASS |
| G GA2: default Chapter 13 → same `pending_approval.json` bytes, same trigger-manager call, same child outputs | PASS |
| C C-B3 / C-A1: Rule A bounds and `[TRSE]` lines equal; switch a off is identity | PASS |
| K3 KX0: base vs new `pool_contract` give equal K1 bytes, `Publications.info`, grade lines | PASS |
| D C04: Chapter 13 with no new flag equals `2eb65de` | PASS |
| Step 0 suite G1/G3/G9-diff; grading link 62/62 (legacy Chapter 13, orchestrator switch, Step 6 default) | PASS |
| Sync edits: `watcher_loop.py` and `make_loop_workspace.py` run only in loop mode / workspace setup; N1 cycle link only with `--applied-record on`; allowlist entries only read when on | by construction + the gates above |

`--help` of WATCHER gains the `[ITEM6] loop` group and three `--applied-record*` flags (new switches, expected).

## 7. Landing

Staged at `/home/michael/tfm_worktrees/_land_item6_v1/` with `FILES.txt` (one `./path` per line, plus `./FILES.txt`).

### 7.1 Owner by hand

| File | sha256 | Why |
|---|---|---|
| `agents/watcher_agent.py` | `ad0dda0d439b0abc941a6018c97c53255fdc85fd7a7af44b50573db0938832db` | `scripts/owner_land.py:86` set |
| `window_optimizer.py` | `4566f866db37bc331250752af24dd723525fe81142ed649aca4cfc3cee1ad534` | Rule A file (plan §5) |
| `window_optimizer_bayesian.py` | `df6c9d2d6d06a577cf05363df0002d1874d210b2c0801b19a3738b54b5e340a2` | Rule A file |
| `window_optimizer_integration_final.py` | `53e2d407ec5fbe7b1f90f44d298684c7f5c397fa2437209bf0c9dfcc3915df34` | Rule A file |

**Manifest fragments (owner applies to `agent_manifests/`; none applied here):**

| Fragment | sha256 | Target |
|---|---|---|
| `docs/drafts/item6_v1/manifest_fragments/prediction.default_params.json` (git-ignored; `git add -f`) | `fdd132667cf37fdedba3f582782b272331becf215b74d2a20035018793668648` | `prediction.json` |
| `docs/drafts/item6_v1/manifest_fragments/full_scoring.default_params.json` (ignored) | `17bc924d2ec24b6a98ec864595a57e607e987b115ca9e3a247ad1f3ad5abf1d9` | `full_scoring.json` |
| `docs/drafts/item6_v1/manifest_fragments/reinforcement.default_params.json` (ignored) | `2f8c0cb4f3e39abf0142837008c83ff7767857de79b050fe2d27d6fc8ae0e0a3` | `reinforcement.json` (`step3_binding` only after 4c) |
| `docs/drafts/item6_v1/manifest_fragments/README.md` | `b64ac1359de74d5af8d04cab5427c344f8b9cd44a8f2e991313d6ab2cceb06ff` | instructions |
| `docs/drafts/item6_v1/lane_C/manifest_fragments/trse.json.fragment.json.txt` | `fa3746760f5dd11ad407e821384bc24a524a692c6585c085c46956537449c447` | `trse.json` (`force: false`) |
| `docs/drafts/item6_v1/lane_C/manifest_fragments/window_optimizer.json.fragment.json.txt` | `880f11788d60d5d8497c87ba23e349850967916e6701695389596ca1c2d0bf64` | `window_optimizer.json` (`rule_a_cap`) |
| (not a fragment) `execution_set_nodes` | — | stays a workspace clone delta (§4.4) |

### 7.2 Ordinary landing (after attack agent, lead proof, Beta pre-commit review)

| File | sha256 |
|---|---|
| `agents/watcher_loop.py` | `87f5ab329ee895ace4789b9843144045c98ea2991d154bcae83f7c3976d91733` |
| `agents/watcher_applied_record.py` | `6770509451bda412222fb63568d9aa1d3eeadcc9b945d0d0c92d6b22ee9b9cbf` |
| `agents/watcher_applied_types.py` | `06a1b33efb53f028af58b73ddddea1a0acb2bb302d02a0b8b8eac503bb0bcc5e` |
| `agents/watcher_regime_step0.py` | `292674c9671e2f552157cc161b38118f35a8a98ed63393b2ffd24cecbeed684e` |
| `chapter_13_orchestrator.py` | `aaa85cb5872062797d300184b01bb2c8c249366ff9cdadeed7116a30ccdc1044` |
| `chapter_13_triggers.py` | `d51880be3e6b443bedba7e388a9afe75e4df451ac87985e213dd7f19d82f7fc1` |
| `pool_contract.py` | `e00c77cc12b5edeb6fbe6a49d9beacbb6ee063686ae5f1482f33282d311f796a` |
| `scripts/make_loop_workspace.py` | `8dbdec3797f1f987454825c20f8d4223530c26273682ca9dac367637188a9a57` |
| `scripts/stage_release.py` | `51cfe3687a5f82fe226a35412c1244c52d47ccdd823422683dce67c868ff1bbc` |
| `utils/rule_a_cap.py` | `7931d3150202b53ffe271e5199270efca6ce4b3777a8c33ec2ff8c25934eebe5` |
| `utils/step1_search_ledger.py` | `7879f9b2d9696101a44b83c16ebfed63657dc8a9af9ec0d54f8b41267a0aadac` |
| `tests/test_watcher_loop_lane_a.py` | `2dbdcdd8cb452e6ee6c170f048485605deb0fca40bdda43a82942e492f172550` |
| `tests/test_c13_audit_result_g.py` | `013d01a2ede187fde65df7c4bd40354671a7c586f5fd9fa5974744160e6d0215` |
| `tests/test_watcher_applied_record.py` | `381b64d09bf08db7ffb3ef75c95080afd03c23ffb3db8bf633a707e27795a2eb` |
| `tests/test_loop_wiring.py` | `7278bc8579b1f119d65cc41085a5f96c2cbef403feb0b15a01ce5c80465f23db` |
| `tests/test_loop_entry_replay.py` | `80d0096ffa8ee30e16472f88ae24ff7663d747d03432411f8c9e25b8562f4ba3` |
| `tests/fixtures/loop_replay/loop_harness.py` | `4594b0ec3e7cb95467b29f434ac07f6743f90458f2a095987b9e55574ace1a0e` |
| `tests/fixtures/loop_replay/observer/sitecustomize.py` | `a3f5b9ef08737203fbb6c0e6e84993aea0852b9ffdd630a5031f0063aeb90b55` |
| `tests/fixtures/loop_replay/step_stub.src` | `fd818b32c452b6498b221afb5cab48c6e7bb25302cfd4130c7105c471b5fd667` |
| `tests/test_step0_switches_item6c.py` | `10aedf31364664e471d68681409c8e4fe84c30015cf54c45ae21ec44660f817e` |
| `tests/test_step0_trse_repair.py` | `6bce8275fd8cc8f3468805183a2cc576fa503f2f018547d40a13ddc98dd9eeb6` |
| `tests/test_stage_release_k3.py` | `7e241e4c40ec109c84bb451333ee67c1c2a5c2cc839f98d453147c33e7de1a97` |
| `tests/test_outcome_known_k125.py` | `845a5d3cfc6d04a8888d5e2a27427b74e5d31c302201f0e89aa766115ca23d02` |
| `tests/test_why_report_flags.py` | `7d3ae8b35557b7dfaf86cea9cdcbea0d6bbe5f5df4dcc1dc283556c957bfe100` |
| `docs/drafts/item6_v1/sync/ITEM6_LANE_A_WA.patch` (read by the why-report test) | `9ba3590e8bc813d0feb9b7f9f2622a31ccddec8b58b58f3e5ac6148b4989eb57` |

Plus the READY reports (A, C, D, G, N, K3, this one), `PROBE_OFFLINE_D_20261130.md`, and the evidence dirs
(`lane_C/`, `lane_D_results_20261130/`, `probe_offline_D_20261130/`, `lane_N/`, `grading_v1/k3/`, `sync/proof/`), all
listed in `FILES.txt`. Several evidence files are `.json`/`.log` and git-ignored; they need `git add -f` if kept.
No `.py` under `data/`; no `__pycache__` in the tree.

### 7.3 Owner items at landing

- Tracked lines owed in `docs/TODO_CONSOLIDATED.md` (CLAUDE.md rule 8): the N1 ruling (`OWNER_RULING_watcher_applied_record_20261130.txt:3`) and the no-manual-approval ruling (`OWNER_RULING_no_manual_approval_20261130.txt`, last line). Not edited here.
- Using `--rule-a-cap off` on a counted run changes S122 policy (lane C; TODO `:181`).
- What clears a STOPPED cycle in v1 (§4.4).
- Before any Beta round: an attack agent that did not write this code (CLAUDE.md "API-credit agents").
- `tests/test_s172_phase4_coordinator.py` gate 22 reds on untracked `.py` in an uncommitted copy (memory note; not run here; not affected once committed).
