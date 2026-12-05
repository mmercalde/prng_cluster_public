# ATTACK · Item 6 v2 (loop wiring + K3 + diagnostics_level) · 2026-11-30 night

Team Alpha attack agent s26c. Did not write this code. Nothing committed, pushed or launched; no GPU, rig, ssh,
relay, WATCHER on the main tree, or real run. Synthetic draws only; no draw value printed. Clone at main `2eb65de` +
every `_land_item6_v2/FILES.txt` entry (SHA256SUMS: all OK, none missing; `FILES.txt` itself is not in the sums) +
the six manifest fragments applied per `manifest_fragments/README.md` (clone only). Base copy at `2eb65de` for parity.
Lane dir `/home/michael/agent_lanes_20261130/s26c_item6attack/` (`out/` = probes `*.py.txt`, logs, `SHA256_evidence.txt`).
Line numbers are the landing files.

**Yardstick.** Nothing here measures hit rate. Hit rate of TFM pools against `k/1000` on unseen draws: UNAVAILABLE.

## Prior record

**Searches run.** Scope `S` = main tree `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`,
each `/bin/grep -rlE '<p>'`: `fixture_pinned|load_fixture|validate_steps` (no hit); `TOCTOU|fixture.*re-?read` (hits in
X-SELFPLAY-NN R1, X-PWC-STAGE2B R1, X-GRADING-LINK R2, X-ITEM4-STEP2 R2: other subjects, read); `does not rely on this
value|LOOP_DIAGNOSTICS_LEVEL` (no hit); `execution_set_nodes` (no hit); `BOOTSTRAP.*30|30 counted` (`TODO_CONSOLIDATED.md:53`);
`M_E43G_JOURNAL` (no hit in S; landing `READY_ITEM6_SYNC:151`); `path_sha256|rollback` (TODO:53; others other subjects).
Also read: plan v4 (`:264-268`, `:376-389`, `:471`, `:608-616`), Beta R3 in full, the five owner rulings named in the
brief, READY lanes A, C (part), D (part), DIAGLEVEL, SYNC (part).

**Documents that decide or record the subject.** Build from plan v4 with R3's four LIVE points as gates
(`OWNER_RULING_item6_build_after_r3_20261130.txt:1`); no manual approval, requests record-only, approve kept as test
hook / emergency override, regime route and BOOTSTRAP exit wait for item 7 (`OWNER_RULING_no_manual_approval_20261130.txt:1-4`;
`TODO_CONSOLIDATED.md:53`); N1 (`OWNER_RULING_watcher_applied_record_20261130.txt:1`); diagnostics full
(`OWNER_RULING_evening_diagnostics_frontier_20261130.txt` item 1); approval only from a bound fixture (plan v4 `:376-378`).

**Labels.** B1: NEW. N4, N5, N9 (path hashes, post-Popen window), N11-N13: NEW. N1-N3: the gates are ALREADY RECORDED
(lane A/D/SYNC); the runs here are new evidence. N8 (BOOTSTRAP exit): ALREADY RECORDED status (TODO:53, item 7).
N10: ALREADY RECORDED by ruling (approve = emergency override). Nothing CHANGES A RULING.

**Not searched.** The host beyond the paths named, ser8 archives, the private repository, project files outside the repo.

## BREAK list

### B1 · The fixture's step list is checked once; later cycles can carry a disabled step list (regime route)
- **What.** `load_fixture` (the only `validate_steps` caller, `agents/watcher_loop.py:908-917`) runs once, at `run()`
  start, on the SOURCE path (`:1504-1505`). `pin()` re-reads the source bytes every cycle and pins them unchecked
  (`:1295-1299`). `check_and_decide` builds the decision from the pinned copy (`:1403`, `fixture_request :920-928`,
  `decide :882-884`), `write_pending` records it (`:1410-1421`), and `approve()` runs `dec["steps"]` (`:1624`) through
  `run_steps` (`:1436-1445`); none of these calls `validate_steps`. A restart without `--loop-replay-approval-fixture`
  that resumes at `decide` validates nothing at all (`:1504`). So a list outside v1's `(3, 5, 6)` (`:60`), e.g. `[1, 6]`
  or `[0, 1, 2, 3, 4, 5, 6]`, reaches `run_step` on the approval route. Steps 0/1 are the regime route the owner put
  behind item 7: **reaches a disabled path.** (Still needs an operator `--approve-loop`; replay workspaces only.)
- **Repro.** `out/p3_fixture_toctou.py.txt` (result `out/p3_result.txt`): `load_fixture` accepts `[3,5,6]`; the source
  is rewritten to `[1,6]`; control: `load_fixture` now refuses it `STEPS_NOT_ALLOWED_V1`; the pinned copy taken the way
  `pin()` takes it gives `decide()` → `steps [1, 6] needs_approval True origin replay_fixture`. Window: the whole run for
  `--loop-max-cycles > 1` or `--loop-poll-seconds > 0`; milliseconds for one cycle.
- **Smallest fix.** `validate_steps(r["steps"])` inside `fixture_request` (or `load_fixture(fpin)` on the pinned copy in
  `pin()`), and `validate_steps(dec["steps"])` in `approve()` before `run_steps`. Gate: edit the source fixture between
  start and the second pin; expect `STEPS_NOT_ALLOWED_V1` and no `pending.json`.

No other case met the stopping rule.

## NOTE list

**N1 · R3 Q1 (second grader).** Gate exists: G03 (`tests/test_watcher_loop_lane_a.py`), E43G (lane D). Base: G03 PASS,
E43G PASS. My mutant M1 (liveness ignores `kind == "c13"` journal entries, `watcher_loop.py:521`): **G03 FAIL**
("restart while the grade child lives"), G17 PASS (control). E43G under M1: **PASS**, because the `/proc` backstop
(`:499-513`, called `:530`) sees the real grader. P4 (`out/p4_result.txt`, fake sleepers): backstop SEES argv naming
`chapter_13_orchestrator.py` with cwd = workspace or below; MISSES cwd outside the workspace and other script names.
The loop starts the grader with cwd = workspace root and argv `[python, chapter_13_orchestrator.py, ...]` (`:982`,
`:1373`), and no Chapter 13 file calls `chdir` (grep). So **M_E43G_JOURNAL is an equivalent mutant on E43G's path, not a
gap for the live grader**: journal and backstop each suffice; G03 (stub) proves the journal, E43G the backstop.
Also: the backstop matches any process naming a step script with cwd in the workspace (P4 case e: an editor or `less`
on `chapter_13_orchestrator.py`) and refuses `CHILD_UNKNOWN` (fails closed). `grade()` waits with no timeout
(`:1380`): a hung Chapter 13 holds the claim forever.

**N2 · R3 Q2 (selected grade; genesis).** Base G09, G10 PASS. M2 (genesis check without `newly_written is True`,
`:837-839`): **G09 FAIL** (`{'newly_written': False}` reached `COMPLETE`), G10 PASS. The grade comes only from
`c13_result.json` (`:1388-1408`), never stdout.

**N3 · R3 Q3 (consumable pending request).** Base E25 PASS (real Chapter 13; trigger fires; audit-only file; no
`pending_approval.json`). M3 (Chapter 13's audit-only branch disabled, `chapter_13_triggers.py:501`): **E25 FAIL** —
Chapter 13 wrote an actionable `<ws>/pending_approval.json`, and the loop's own check stopped cycle 2
`audit_request_missing` before Step 6 (`watcher_loop.py:868-872`); the next start refuses `ACTIONABLE_REQUEST_PENDING`
(`:1487-1488`). Two layers, each holds. Chapter 13's other request writer `request_selfplay` (`chapter_13_triggers.py:863`,
`watcher_requests/`, status pending) has no caller in `run_cycle` (grep): not reachable from the loop.

**N4 · R3 Q4 (offline fleet) holds only for a marker that names `execution_set_nodes`.** Base E41 PASS. M4 (`_params`
drops `execution_set_nodes`, `:1353-1355`): **E41 FAIL**; WATCHER's Step 6 preflight then targets
`192.168.3.122/.156/.164` (blocked by the harness shims). The loop has no offline check of its own (`execution_set`
appears only at `:1349-1355`), and `load_workspace` (`:266-286`) accepts a marker without the key. A hand-made marker, or
a workspace whose Step 1 manifest lacks the clone delta, runs Step 6 with remote targets. Not a BREAK under the rule
(read-only preflight, no live data). Smallest fix: `load_workspace` refuses a marker without `execution_set_nodes`, or
`run()`/`approve()` call the maker's `resolve_in_clone` check before the first child.

**N5 · diagnostics_level: the loop DOES rely on the manifest.** P1 (`out/p1_result.txt`, real `run_step`, launch
stubbed): loop params + base manifests (fragment not landed) → Step 5 argv has **no** `--diagnostics-level` (dropped as
undeclared, `agents/watcher_agent.py:2213`); `--enable-diagnostics` present. With the fragment: `full` + enable on Step 5;
Steps 3 and 6 carry neither. So README ("the loop … does not rely on this value") and the comment at
`watcher_loop.py:61-64` are wrong: every loop Step 5 gets `full` only when the owner lands the fragment or the workspace is
made with `--manifest-fragments`. Manual Step 5 stays `legacy` (`meta_prediction_optimizer_anti_overfit.py:3374`, file
unchanged vs base). Registry (`agents/registry/parameter_registry.py:432`) and allowlist
(`agents/watcher_applied_types.py:128`) agree: `legacy|full`. The fragment gives `reinforcement.json` two defaults
(`default_params` "full", `parameter_bounds.default` "legacy"); harmless unless a reader uses the bounds default.
Fix (not a BREAK): make the claim true (refuse loop start when `reinforcement.json` lacks the key) or correct the text.

**N6 · Default-off parity (P1).** Base `2eb65de` code vs landing code, same base manifests, real argv builder: Steps 2,
3, 4, 6 identical; Step 5 identical after masking the per-dispatch W3 run id and time. With the fragments applied: Steps
2, 3, 4, 6 identical to base; Step 5 adds only `--diagnostics-level full` (by ruling). Step 0 not compared (P0.5 blocks it
in a clone with no pointer); by reading, `force: false` is omitted (`watcher_agent.py:2631`) and `rule_a_cap: null` is
skipped (`:2634`); `search_space.rule_a_cap` is added only when `off` (`utils/step1_search_ledger.py` diff, `utils/rule_a_cap.py`
`search_space_tag`). N1 off: no `_n1_record` attribute, hooks inert. Chapter 13 defaults: `_req_kwargs` empty
(`chapter_13_orchestrator.py` diff at `:171-177`).

**N7 · Step 0 hook and K3 candidate pointer are not wired.** No non-test importer of `agents/watcher_regime_step0.py`
or `plan_regime_steps` (grep, all `*.py`); `--regime-step0` is not on WATCHER's parser. `scripts/stage_release.py` is
imported by nothing; `pin()` reads only the marker's `watch_pointer` (`watcher_loop.py:1251`). The loop's own step lists
are `[6]` or a fixture list. **Exception: B1** lets a fixture list put Steps 0/1 on `run_step` (not via lane C's hook, but
the same disabled route). The second freshness check (`trse_step0.py:841-858`, skipped only by `--force`) is reachable
only through that same B1 path today, where Step 0 would print "Context is fresh" and recompute nothing.

**N8 · BOOTSTRAP exit at 30.** Not built (ALREADY RECORDED: TODO:53, item 7). No counter in code (grep `bootstrap`:
only the docstring `watcher_loop.py:880`). At 29, 30, 31 counted grades behaviour is the same: audit-only flags on every
grade call (`:761-763`) and `[6]` (`:882`). Duplicate or regraded grades (`newly_written` false, `:857`), and grades whose
seal came after the result was known (K5 `ERROR_SEAL_UNPROVEN`, G10) stop the cycle; not separately probed beyond M2.

**N9 · N1 record.** Not run dynamically here (lane N: 44/44). By reading: (a) path-valued settings are stored only as
`{path_sha256, file_sha256}` (`agents/watcher_applied_record.py:182-185`), and `old_value` is null for unknown provenance
(`:725-733`): the record cannot roll back a path setting (item 7 safeguard (c) will need more). (b) Rows are written after
`Popen` (`:633-650`); a WATCHER kill between the two leaves a launched child with no row and nothing to resubmit
(`_unconfirmed` is in memory). (c) Lock timeout (default 5 s) skips the write and the step runs (by design; reported in
`applied_record_error`). (d) Rows carry no chain or MAC; an appended forged row with a fresh `record_id` cannot be told
apart; ids of real rows include a uuid launch id, so pre-placing a duplicate id is not practical.

**N10 · Approval test hook reachability.** Reachable by CLI flags only (`--loop-replay-approval-fixture`,
`--approve-loop`, `watcher_loop.py:1703-1705`): no env var, file-presence or import route found. No test-only guard;
replay workspaces only (`:276`). The fixture is checked for shape, not bound to a stream or workspace (`:908-917`). An
approved `[3,5,6]` replaces the training checkpoint (`:1452-1458`) with no walk-forward: by ruling (emergency override).

**N11 · Workspace identity.** `load_workspace` accepts any hand-written marker naming cwd (`:266-286`); only the maker
refuses a workspace that contains or is inside the source (`scripts/make_loop_workspace.py:192`). Operator misuse only.

**N12 · Landing order.** `watcher_agent.py` (owner-by-hand) imports `agents.watcher_loop` on every start (`:4164`).
If it lands without `agents/watcher_loop.py`, every WATCHER start fails. Land both together.

**N13 · K3 writer.** `append_outcome_known` (`pool_contract.py:510`) now raises on file and directory fsync errors where
base skipped or swallowed them (Beta K125 Finding 2, intended; no switch).

## Runs (each once; CPU; ≤ 2 at a time; logs `out/*.txt`, summaries `out/*.summary.txt`)

| Run | Result |
|---|---|
| base G03, G09 (lane A) | PASS, PASS |
| base E41, E25, E43G (lane D, real WATCHER entry, real Step 6, real Chapter 13) | PASS ×3 |
| M1 G03 / G17 / E43G | **FAIL** / PASS / PASS (backstop) |
| M2 G09 / G10 | **FAIL** / PASS |
| M3 E25 | **FAIL** (`audit_request_missing`) |
| M4 E41 | **FAIL** (preflight SSH targets) |
| P1 argv parity, P3 fixture, P4 backstop | see N6/N5, B1, N1 |

## Could not test, and why
- Step 0 argv parity: P0.5 refuses Step 0 in a clone with no dataset pointer; read instead (N6).
- N1 crash windows and lock timeout: by reading only (time).
- A full B1 run to `--approve-loop` executing Step 1: not run (it would start a Step 1 child); stopped at the decision.
- Full suites: not run (lead's fresh-copy proof runs them). Real rig reachability: not touched (shims).
- Hit rate: UNAVAILABLE.
