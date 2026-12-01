# READY · Item 6 lane D: loop tests, written blind (2026-11-30)

Team Alpha build agent s23d. Worktree `/mnt/scratch/tfm_worktrees/sub/20261130-150456-s23d_item6D` = main `2eb65de`.
Nothing committed, pushed or launched. No pipeline, no relay, no GPU (`CUDA_VISIBLE_DEVICES=""`), no rig, no
network. WATCHER ran only inside throw-away clones under `/home/michael/agent_lanes_20261130/s23d_item6D/`.
Synthetic draws only; no value printed. Blind to lanes A, B, C, G, N: their worktrees were not read.

**Yardstick.** Nothing here measures hit rate. TFM's hit rate against `k/1000` on unseen draws: UNAVAILABLE.
These gates check that the loop's grade, seal and record path is wired and isolated. Item 7's walk-forward on
back draws measures hit rate.

## Prior record

**Searches run** (scope: `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, this
worktree, `/bin/grep -rlE`): `execution_set_nodes|declared_nodes`; `offline|zero.node|local-only`;
`audit_only|approval-requests`; `due_grade|selected grade`; `OPEN_TAIL|open tail`; `children.jsonl|child
liveness`. Plan v4 §Prior record searches S12-S31 were not repeated; they stand.

**Documents that decide the subject:** plan v4 (`docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md` §3, §6, §8 lane D);
Beta R1-R3 plan reviews (`docs/exchange/from_beta/X-ITEM6-PLAN_R{1,2,3}_BETA_REVIEW.md`; R3's four LIVE points);
Beta K125 review (`docs/exchange/from_beta/X-OUTCOME-K125_R1_BETA_REVIEW.md`); resolved-execution-set contract
(`docs/CLAUDE_CODE_INSTRUCTIONS_RESOLVED_EXECUTION_SET.md`); owner rulings (main tree, read only)
`logs/e2e_session/OWNER_RULING_item6_questions_20261130.txt`, `..._item6_build_after_r3_...`,
`..._watcher_applied_record_...`, `..._no_manual_approval_20261130.txt`.

| Item raised here | Label |
|---|---|
| Zero-node provisioning manifest still resolves 3 remote targets; empty explicit set refused | ALREADY RECORDED (Beta R3 Q4); repeated here on the full `run_step` path |
| Explicit local-only set via a Step 1 manifest key `execution_set_nodes: null` + loop params | NEW (proposal; manifest is owner-landed) |
| Chapter 13 `--json` gives no framed result and no selected-grade payload; genesis = `ERROR_MISSING` | ALREADY RECORDED (Beta R3 Q2); measured again here as gate controls |
| One counted miss fires `hit_rate_collapse` and writes `pending_approval.json` status pending | ALREADY RECORDED (F49; Beta R3 Q3); measured here |
| Step 3 preflight runs `ramdisk_preload.sh` locally when the set is remote | NEW observation (`preflight_check.py:373-384`, `:603-630`); no change made |
| Step 6 argv carries `--k 20` twice under manifest defaults | NEW observation, UNVERIFIED whether recorded; not lane D's file |
| CHANGES A RULING | None |

**Not searched:** host outside the lane dirs, ser8, private repo, project files outside the repo, other lanes.

## First task: the offline probe

Report: `docs/drafts/item6_v1/PROBE_OFFLINE_D_20261130.md` (evidence in `probe_offline_D_20261130/`, `SHA256SUMS`).
Result in short: files in the plan's form (zero-node manifest) do **not** make a clone offline; WATCHER's real
preflight then tries ssh to `.122/.156/.164` and blocks (6 shim calls). Loop params alone cannot ask for a local
set at `2eb65de` (the step-scoped filter drops the undeclared key, `agents/watcher_agent.py:1914`). An **explicit
local-only set works** when the Step 1 manifest declares `execution_set_nodes` (default `null`) and the loop passes
`"localhost"`: real P0.5 local verification (`miner/dataset_authority.py:757-758`), provenance PASS on
`[localhost]`, Step 6 dispatched, 0 shim calls, 0 socket connects. A file changed after the freeze is refused
before dispatch (control W-5).

## What was built (all new files; no tracked file changed)

| File | What |
|---|---|
| `scripts/make_loop_workspace.py` | `create` (`:187`): clone (independent by default, `--shared` for tests), optional `--overlay-uncommitted`, zero-node provisioning manifest, Step 1 manifest key `execution_set_nodes: null` in the **clone** recorded as a delta, optional manifest fragments, real-resolver offline check (`resolve_in_clone` `:150`), marker `loop_workspace.json` written last. `import-checkpoint` / `--import-checkpoint` (`:276`): sidecar `training_input` sha256 + rows and `checkpoint_path` checked, copies, `loop_runs/training_checkpoint.json` (origin `imported`); refusals write nothing. `publish` (`:345`): replay publisher, same lineage, `predecessor_sha256`, forward only. `check-offline` (`:393`). |
| `tests/test_loop_wiring.py` | 9 gates W01-W05, C01-C04 (`:55`-`:467`), 10 mutants (`:519`) |
| `tests/test_loop_entry_replay.py` | 10 gates E41, E42, E42B, E25, E43G, E44, E31, E20A, E09, E28 (`:147`-`:487`), 7 mutants (`:539`) |
| `tests/fixtures/loop_replay/loop_harness.py` | shared harness: workspaces, synthetic history (real-time order, canonical file order), K1 known lines through the real `pool_contract.append_outcome_known` before each publication, Step 6 model fixture (reuses `tests/test_e2e_vote_harness.py` `build_fixture` + `training_input`), offline precondition `assert_offline`, gate and mutant runner |
| `tests/fixtures/loop_replay/observer/sitecustomize.py` | per-process observer on `PYTHONPATH`, inert unless `LOOPTEST_OBS_DIR`: logs process start, `Popen`, `socket.connect` (loopback class), **write-boundary** opens/renames of `pending_approval.json`; fixture hold of a Chapter 13 child; 4 boundary mutants. Chains the system `sitecustomize` (apport) it shadows |
| `tests/fixtures/loop_replay/step_stub.src` | recording stub for Step 0-5 child scripts, copied into clones only; records argv, cwd, pgid, sha256 of `trse_context.json` |

Workspaces must live outside `<repo>/data` (they are clones holding `.py` files); the harness refuses `/tmp`,
`/dev/shm`, `/var/tmp` and `<repo>/data`. Default work dir: `~/tfm_loop_selftest/run_<stamp>`.

## Gates: red on old, current state, mutants

"Old" = `LOOP_CODE_ROOT` = clone of `2eb65de`. "Now" = this worktree (lane D files only; no A/B/C/G code).
Results: `docs/drafts/item6_v1/lane_D_results_20261130/` (`SHA256SUMS` sha256 `0044da53…6c83`).

| Gate | Plan / R3 | Old | Now | Mutant | Mutant result |
|---|---|---|---|---|---|
| W01 workspace create, source untouched | L29 part | MISSING | PASS | M_W01_NONEMPTY (SRC) | KILLED |
| W02 offline by workspace files, real `run_step(6)` | L41a, **Q4** | MISSING | PASS | M_W02_NODES (IN), M_W02_KEY (IN) | KILLED, KILLED |
| W03 import checkpoint | L42a, F3 | MISSING | PASS | M_W03_SHA (SRC) | KILLED |
| W04 publisher + snapshot ignored by Publications | L19, §3.4 | MISSING | PASS | M_W04_PRED (SRC) | KILLED |
| W05 observers not vacuous | Q3, Q4 | PASS (instrument) | PASS | M_W05_BLIND (OUT) | KILLED |
| C01 framed result with the selected due grade | L35, **Q2** | FAIL BEHAVIOUR | FAIL BEHAVIOUR (red until G/A) | M_C01_DROP (OUT) | NOT_REACHED until C01 is green |
| C02 genesis selects `ERROR_MISSING`, no line | L42, **Q2** | PASS (fact) | PASS | M_C02_STATE (OUT) | KILLED |
| C03 audit-only at creation, no `pending_approval.json` ever opened | L36, **Q3** | FAIL INTERFACE | FAIL INTERFACE (red until G) | M_Q3_PENDING (WRAP) | NOT_REACHED until G |
| C04 Chapter 13 default parity vs `2eb65de` | L01 | PASS (parity) | PASS | M_C04_EXTRA (OUT) | KILLED |
| E41 offline precondition + L29 isolation | L41, **Q4** | FAIL INTERFACE | FAIL INTERFACE (red until A, E) | M_E41_NODES (IN) | runs once A lands |
| E42 genesis seals, receipts, snapshot, grade before seal | L42, L06, L18, L19, **Q2** | INTERFACE | INTERFACE (A, G, E) | M_E42_JUNK (IN) | runs once A lands |
| E42B no / tampered checkpoint refused | L42 | INTERFACE | INTERFACE (A) | — (see open items) | — |
| E25 two cycles, counted miss, audit-only, `[6]` | L25, L08, L15, L33, **Q2, Q3** | INTERFACE | INTERFACE (A, G, E) | M_Q3_PENDING (WRAP) | runs once A lands |
| E43G grade child outlives a killed parent | **Q1** | INTERFACE | INTERFACE (A) | M_E43G_JOURNAL (IN) | runs once A lands |
| E44 one claim, different `--loop-runs-dir` | L44, **Q1** | INTERFACE | INTERFACE (A) | M_NOFLOCK (WRAP) | runs once A lands |
| E31 cut inside the first seal row | L31 g/h, R3 finding 2 | INTERFACE | INTERFACE (A) | M_OPEN_TAIL_DROP (WRAP) | runs once A lands |
| E20A stale pending request refused | L20a, owner fallback | INTERFACE | INTERFACE (A) | M_HIDE_PENDING (WRAP) | runs once A lands |
| E09 regime Step 1 selection, 3 legs | L09 | NOT_BUILT | NOT_BUILT (item 7) | — | — |
| E28 Step 0 dispatch and handoff | L28 | NOT_BUILT | NOT_BUILT (item 7) | — | — |

Counts: **19 gates** (9 wiring, 10 entry); **17 mutants** planted (10 wiring, 7 entry); **8 killed now**, 9 wait
for the code they target (NOT_REACHED is reported, never counted as a kill). Red on old: 16 of 19 gates are red or
NOT_BUILT on `2eb65de`; C02, C04, W05 are green on old by design (a measured fact, a parity check, an instrument
self-test) and each has a killed mutant; NOT_BUILT is never a pass. A mutant counts as KILLED only if its gate fails
on its own tag and the mutated path ran (hit count > 0), `loop_harness.py` `run_mutants`.

C04's first candidate run failed on `graded_at_utc` noise in my own comparison; the field was added to the
ignore list and C04 re-run green on candidate and on old (`cand_wiring_C04_rerun.json`, `old_wiring_C04_rerun.json`).

## Default byte-identity

Lane D adds no switch to any existing file: `git diff 2eb65de` is empty (0 lines); all changes are new files.
C04 shows Chapter 13 with no new flag writes the same request, grades and outcome as `2eb65de`. The proposed manifest
key `execution_set_nodes: null` is applied only inside a workspace clone; with `null`, WATCHER skips it in argv
(`agents/watcher_agent.py:2614-2615`) and passes `declared_nodes=None` (`:1964-1975`). That it leaves the frozen
`set_id` unchanged against a clone without the key was **not measured** (open item 4).

## R3 LIVE points I own

- **Q4 (offline):** closed in design and measured for the workspace half: W02 (real `run_step(6)`, P0.5 local PASS,
  dispatch, 0 shims, 0 connects, control blocked with shims reached). `assert_offline` is a precondition of E41,
  E25, E09, E28 and checks P0.5 records, set, shims, connects and the leg's dispatch. Loop half (E41) waits for lane
  A to pass the marker's `execution_set_nodes` into step params, and for the owner to land the manifest key (or
  accept the clone delta).
- **Q2 (selected grade, genesis):** C01 defines the handoff check (framed JSON with `due_grade` and grading identity
  equal to ledger and pointer); red today as measured. C02 pins the genesis fact; E42 requires the loop to admit it,
  keep the state verbatim, and stop on a stray ledger line (M_E42_JUNK).
- **Q3 (no consumable request):** C03 and E25 use the write-boundary audit hook in every process, not a poll; W05
  shows the hook sees today's write. E20A covers the fallback (refuse while a pending request exists).
- **Q1 (second grader, claim):** E43G holds the real Chapter 13 child, kills only the parent, and requires exit 2,
  no second grader start and no record change; E44 uses a different `--loop-runs-dir`.

## Open items

1. Lane A interface needs (blind assumptions, from plan names): cycle dir files `context.json`, `grade_call.json`,
   `c13_result.json` (with `due_grade`), `decision.json`, `cycle.json` (`state`, `reason`, `seal_refs`),
   `children.jsonl`, `c13_request_audit_only.json`; refusal words `NO_TRAINING_CHECKPOINT`, `CHILD_STILL_RUNNING` /
   `CHILD_UNKNOWN`, `partial`; ledger files in `--loop-ledger-dir`. A mismatch will show as BEHAVIOUR, not a pass;
   the lead should reconcile names at sync.
2. Not built in lane D: L36 (ii) kill after the audit write, L36 (iii) `escalated` unit (needs an LLM stub), L17
   two-arm `seal_k`, L45 approval-route boundaries, L30/L37 bound approval (approval is a test hook now, owner
   ruling), N gates (lane N), L01 WATCHER parity (lane A owns `wa` diffs).
3. E42B and E29-style isolation have no reached mutant yet (L29 is folded into E41; a blind mutant would have to write
   the shared `/tmp/cluster_progress.json`, so none was planted).
4. Not measured: frozen `set_id` with the `null` key vs without it.
5. The manifest key `execution_set_nodes` in `agent_manifests/window_optimizer.json` is an owner hand-land (lane E
   fragment); until then `make_loop_workspace.py` writes it into the clone only and records the delta.
6. E09/E28 regime legs are written but never ran (NOT_BUILT); their Step 1 search opener copies the pinned pointer
   and version to the clone root for the search-open call, which is untested.
7. Run times seen: W02 7-70 s, W03 ~31 s, full wiring suite ~2 min with `--shared` clones (an independent clone is
   2.5 GB each).

## Landing file list (sha256)

```
9b7f285901dc99ea177a60901321a16246ab66839f3cd5f3021fdd20286d6d98  scripts/make_loop_workspace.py
7278bc8579b1f119d65cc41085a5f96c2cbef403feb0b15a01ce5c80465f23db  tests/test_loop_wiring.py
afd57c4bdd335d2a499ce77b8d8b5f5f322f563725c931f476be76660e565bdd  tests/test_loop_entry_replay.py
d4a1e468d528b9df554746f42885533980529aee3c7e4ca1795c19bd08b16095  tests/fixtures/loop_replay/loop_harness.py
7954babaaf33496daf35355f129ebb69cec00c0088f5e595f67b56d21184da3e  tests/fixtures/loop_replay/observer/sitecustomize.py
fd818b32c452b6498b221afb5cab48c6e7bb25302cfd4130c7105c471b5fd667  tests/fixtures/loop_replay/step_stub.src
40378a457f8603446f8578bb77360fc4b94d2695dd8ae194679fff78996547bb  docs/drafts/item6_v1/PROBE_OFFLINE_D_20261130.md
3df7bf975d06aca21f3f4fc2b884d5b280591e1af6b333798447234d90d63720  docs/drafts/item6_v1/probe_offline_D_20261130/SHA256SUMS
0044da5322f5275cf2804eefd50351721aadce921a187311b8b7bc7bb3df6c83  docs/drafts/item6_v1/lane_D_results_20261130/SHA256SUMS
```
plus this report and the evidence files listed in the two `SHA256SUMS`. Suites touched: only the two new test
files (run here; `tests/test_grading_link.py` and `tests/test_outcome_known_k125.py` not run, no grading file was
edited). Memory: at most 2 test processes at once; `free -g` checked before each batch.
