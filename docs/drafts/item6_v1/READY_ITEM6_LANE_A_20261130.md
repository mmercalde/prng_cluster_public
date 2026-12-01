# READY · Item 6 lanes A + B + E (loop module, approval test hook, manifest fragments) · 2026-11-30

Team Alpha build agent s23a. Worktree `/mnt/scratch/tfm_worktrees/sub/20261130-150448-s23a_item6A`, base main
`2eb65de` (K1+K2+K5 landed). Nothing was committed, pushed or launched. No GPU, rig, ssh, network, relay,
WATCHER-on-main-tree or real run. Synthetic draws only; no draw value was printed. Outputs under
`/home/michael/agent_lanes_20261130/s23a_item6A/`. Line numbers are this worktree unless stated.

**Yardstick.** Nothing here measures hit rate. TFM's hit rate against `k/1000` on unseen draws: **UNAVAILABLE**.
Item 6 makes the loop's cycle (pin, grade, seal) reachable and recorded; item 7's walk-forward gate measures hit rate.

## Prior record

### 1. Searches run

Scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, this worktree, plus the
main tree's `docs/exchange/` (untracked items), each `/bin/grep -rlE '<pattern>'`. Plan v4's S12-S31 stand
(`PLAN_ITEM6_v4_20261130.md:53-86`).

| # | Pattern | Hits (read in context) |
|---|---|---|
| A1 | `workspace.claim\|WORKSPACE_BUSY\|loop_workspace` | X-ITEM6-PLAN R3 request and Beta R3 only |
| A2 | `once_result\|result-json\|loop-cycle-id` | none in `S` (the interface is lane G's, in its worktree, not landed) |
| A3 | `seal_class\|PARTIAL_SEAL\|pre-seal\|pre_seal` | X-ITEM6-PLAN R3 request and review; X-6P2-SCRAPER R1 (other subject) |
| A4 | `stream_binding\|STREAM_CROSSED\|crossed` | `docs/TODO_CONSOLIDATED.md:47` (K2 crossed paths, guard lands with item 6); X-OUTCOME-K125 R1 Q3; rig-fault and GCVM reviews (other subject) |
| A5 | `children\.jsonl\|CHILD_STILL_RUNNING\|child liveness` | X-ITEM6-PLAN R3 request and review only |
| A6 | `grade_without_decision` | none in `S` (plan v4 §3.7d names it) |
| A7 | `step2-config\|step2_config` | item 4 Step 2 reviews and requests; X-GRADING-LINK R1; X-ITEM4C R1 request (main tree) |
| A8 | `step3.binding` | X-ITEM6-PLAN R1 request; X-ITEM4C R1 request (main tree). Not in code at `2eb65de` (`grep -rn step3-binding --include=*.py`: no hit) |
| A9 | reads: owner rulings `OWNER_RULING_item6_questions`, `_item6_build_after_r3`, `_watcher_applied_record`, `_no_manual_approval` (all `_20261130.txt`); `docs/TODO_CONSOLIDATED.md:39-53`; `scripts/owner_land.py:86-87`; lane G worktree draft diff (read only) | below |

### 2. Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Build item 6 from plan v4 with Beta R3's four LIVE points as required gates | `logs/e2e_session/OWNER_RULING_item6_build_after_r3_20261130.txt:1` |
| No manual approval as the normal path; loop runs [6] every cycle; requests record-only (Q12 = yes); approve kept as test hook and override; regime route waits for item 7; BOOTSTRAP exit in item 7 | `logs/e2e_session/OWNER_RULING_no_manual_approval_20261130.txt:1-4`; `docs/TODO_CONSOLIDATED.md:53` |
| Q1-Q11 answers (Q3 superseded by the ruling above) | `logs/e2e_session/OWNER_RULING_item6_questions_20261130.txt:1-3` |
| Plan v4 (lanes §8, switches §4, files §5, gates §6) | `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md` |
| Beta plan review R3: Q1-Q4 LIVE, Finding 1 (stream binding, execution set), Finding 2 (cut inside the first seal row) | `docs/exchange/from_beta/X-ITEM6-PLAN_R3_BETA_REVIEW.md:42-91` |
| K2 crossed-path guard lands with item 6, at the entry point | `docs/exchange/from_beta/X-OUTCOME-K125_R1_BETA_REVIEW.md:49-51`; `docs/TODO_CONSOLIDATED.md:47` |
| Item 4c not landed (strict Step 5 binding, `--step3-binding`) | `docs/TODO_CONSOLIDATED.md:39-40` |
| `agent_manifests/` and `watcher_agent.py` are owner-by-hand landing files | `scripts/owner_land.py:86-87` |

### 3. Labels

| Item raised here | Label |
|---|---|
| Claim at a fixed path, runs dir validated; Chapter 13 child journaled; grade-call match by pinned identity; precedence of terminal and approval records; explicit INTERRUPTED/cooldown, REJECTED, STOPPED dispositions; fixture pinned before grading (§5 below) | NEW code; the requirement is ALREADY RECORDED (Beta R3 Q1) |
| Selected grade read from Chapter 13's result file; exact genesis `ERROR_MISSING` | NEW code; requirement ALREADY RECORDED (Beta R3 Q2) |
| Audit-only flags turned on by the loop; fallback stop | NEW code; ruling ALREADY RECORDED (Q12 yes, owner 2026-11-30) |
| Pre-seal boundary and open-tail classification | NEW code; requirement ALREADY RECORDED (Beta R3 Finding 2) |
| Stream bound at entry | NEW code; requirement ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:47`; K125 R1 Q3; Beta R3 Finding 1) |
| Step 6's `--seal-k` range comes from its `--config` file's `pool_size` (default 20), not the manifest `pool_size`, which reaches Step 6 as `--k` | **NEW finding**: plan v4 §3.1a says "manifest default or loop param"; the code says otherwise (`prediction_generator.py:1442-1447`, `:1473-1478`; `agent_manifests/prediction.json` args_map `k` → `pool_size`) |
| `full_scoring.json` should not get `step2_config` (Step 3's launcher has no such flag) | **NEW finding** against plan v4 §4 (`run_step3_full_scoring.sh:102-141`) |
| 4c not landed: no `--step3-binding`; L22/L23 not built here | ALREADY RECORDED status (`docs/TODO_CONSOLIDATED.md:39`) |
| CHANGES A RULING | **None.** The approve/reject route is built only as the test hook the owner kept |

### 4. Not searched

The host beyond the paths named; ser8 archives; the private repository; project files outside the repository; live
run state; rigs. Lane G and lane D worktrees were read, not run; lane G's interface is a draft (not landed).

## 1. What was built

### `agents/watcher_loop.py` (new, 1715 lines)

| Piece | Where | What |
|---|---|---|
| Names, lane G interface constants | `:35-103` | schemas; `CLAIM_NAME` fixed `:47`; Chapter 13 flags and result schema `:62-73` |
| Durable I/O | `:116-213` | temp + fsync + `os.replace` + dir fsync that raises (`fsync_dir` `:140`) |
| Workspace | `:225-281` | `load_workspace` refuses unless `loop_workspace.json` names cwd, `mode: replay`, a declared stream |
| Claim | `:284-326` | `WorkspaceClaim` non-blocking `flock`, `O_CLOEXEC` (`:294`), at `<workspace>/.loop_workspace.claim`; `check_runs_dir` (`:320`) |
| Stream binding | `:329-368` | `bind_stream`: partial and fully crossed pointer/ledger args, outside-workspace paths, a ledger dir bound to another stream, a ledger with records and no binding: all refused |
| Child journal and liveness | `:371-537` | `ChildJournal` intent/started/ended; `StepHook` (what `run_step(_loop=)` gets); `child_states` (pid + `/proc` start time, or live process group); `assert_no_live_children` (`:511`) with a `/proc` backstop |
| `seal_k` | `:540-579` | `effective_step6_pool_size` (calls `PredictionConfig`, not copied); `validate_seal_k`; `argv_seal_k` |
| Seal class | `:582-677` | pre-seal boundary (`:592`); `seal_class` receipt-backed, `SEALED`/`SEALED_ABSTAINED`/`UNSEALED`/`PARTIAL_SEAL`/`FOREIGN_SEAL`; open tail and torn rows after the boundary are unexplained (`:627-628`) |
| Checkpoint | `:676-731` | `load_checkpoint` verifies files, digests, rows, sidecar `training_input`; `checkpoint_from_step5` |
| Chapter 13 | `:734-890` | `c13_interface` probes `--help` (rule 7); `grade_argv` (`--no-llm`, K2 paths, `--result-json`, `--loop-cycle-id`, audit-only `:757`); `find_durable_grade` (`:762`); `check_grade` (`:794`); `decide` (`:873`) |
| Fixture, histories | `:892-943` | `validate_steps` (v1: subsets of 3, 5, 6 ending in 6); fixture pinned per cycle; `derive_histories` (Step 1's split function, called) |
| `LoopRunner` | `:966-1631` | `start` (claim first, release on refusal) `:985`; `reconcile` `:1042` (terminal → approval → pending → decision → result → grade call → pinned); `_reconcile_approval` `:1129`; `_cooldown_disposition` `:1183`; `pin` `:1232`; `grade` `:1343` (journaled Chapter 13 child, own session, `close_fds`); `check_and_decide` `:1368`; `run_steps` `:1403` (force_steps, open-tail check `:1419`, pre-seal boundary); `readback` `:1437`; `run` `:1460`; `approve` `:1580`; `reject` `:1618` |
| CLI | `:1659-1715` | `add_arguments`, `loop_mode_requested`, `main_entry` (exit 0 done/wait, 1 STOPPED, 2 refused; refuses `--dry-run`) |

### `agents/watcher_agent.py` (lane A hunks only; 51 +, 13 -)

| Hunk | Where | Default |
|---|---|---|
| `WatcherConfig.progress_file = "/tmp/cluster_progress.json"` | `:393-394` | today's path |
| `run_step(..., _loop=None)`; re-entry that sets `self._loop_ctx` for the call | `:2058-2082` | `None`: the body runs as before |
| Loop-scoped list encoding (`--seal-k 20 50`) | `:2618-2622` | only when `_loop` is set and the key is in `_loop.list_keys` |
| Child journal at `Popen` (intent before, pid/start after, `launch_failed`, ended) | `:3102-3122`, `:3188-3189` | `_loop_ctx` None: nothing written, `Popen` exceptions re-raised as before |
| `_write_progress_atomic` reads `config.progress_file` | `:3220-3221` | `/tmp/cluster_progress.json` |
| `main`: `watcher_loop.add_arguments(parser)`; one branch `if loop_mode_requested(args): sys.exit(main_entry(...))` | `:4144-4146`, `:4196-4198` | no loop flag: no branch taken |

Not touched: `run_pipeline`, `run_daemon`, bare `--approve`, `_poll_pending_approval`, `dispatch_learning_loop`,
`chapter_13_*.py`, `pool_contract.py`, `prediction_generator.py`, manifests.

### Lane E: `docs/drafts/item6_v1/manifest_fragments/`

`README.md` (tracked) plus three `*.default_params.json` (git-ignored by `.gitignore:41` `*.json`; `git add -f` or
read the README, which lists the same keys). Keys, all `null`: `prediction.json` six (`seal_pool_ledger`,
`target_date`, `target_session`, `seal_k`, `survivor_source`, `survivors_scored`); `full_scoring.json` `step2_apply`
only; `reinforcement.json` `step2_apply`, `step2_config`, and `step3_binding` **after 4c lands**.

### Tests: `tests/test_watcher_loop_lane_a.py` (new, 22 gates, 30 mutants)

Fake Step 6 seals through the real `pool_contract.append_sealed` and journals a real child through the real
`StepHook`. The Chapter 13 stand-in (`--c13-stub`) grades with the real `chapter_13_diagnostics.load_sealed_grading`
and writes lane G's draft result shape. Kill tests run the loop or approval in a child process and `SIGKILL` it.
Lane D's normal-entry harness owns the real Step 6, real Chapter 13 process and real WATCHER entry.

## 2. Gates, red on old, mutants

Runs: plain `full2` 22/22 PASS; red-on-old against a clean `2eb65de` copy (`base_run`): 22/22 FAIL (`MISSING`:
`agents/watcher_loop.py` does not exist). For G21 (parity) the base run with `WA()` decoupled reached the new-field
check after the argv parity part passed, as a parity gate should (`base_run2`). Mutants: first batch `mut1` 24/30
KILLED, the other six were harness faults (two stale anchors, one mutant that did not compile, three gates that
crashed instead of failing on their tag); fixed and re-run `mut2` 7/7 KILLED; final batch on the final code:
`mut_final` (see §2.1 last line). A kill counts only when the credited gate fails on its own tag and the mutated
text was found.

| Gate | R3 / plan | Passes when | Red on `2eb65de` | Mutant(s) KILLED |
|---|---|---|---|---|
| G01 `:623` | R3 Q1, L44 | a second start with another `--loop-runs-dir` gets `WORKSPACE_BUSY`, writes nothing; a non-canonical runs dir alone is refused | MISSING | MA01 claim under `--loop-runs-dir` (plan §3.7a as written) |
| G02 `:646` | L44 | the grade child does not hold the claim after the holder is killed | MISSING | MA02 claim fd inheritable + `close_fds=False` |
| G03 `:673` | R3 Q1, L43 ext. | parent killed during grading; restart while the grade child lives: `CHILD_STILL_RUNNING`, one grader, no record changed; after the child dies with no grade: re-grade, `COMPLETE` | MISSING | MA03 Chapter 13 child not journaled with step children |
| G04 `:705` | R3 Q1 | grade line durable, result absent, expected kind none (genesis): `STOPPED grade_without_decision`, Chapter 13 not re-run, `ERROR_MISSING` kept | MISSING | MA04 kind-none match removed |
| G05 `:742` | R3 Q1 | approval `RUNNING` + dead process + seal: `INTERRUPTED`, cooldown `recorded_by_recovery` after a finished Step 5, `COMPLETE_RECOVERED`, no Step 6 re-run | MISSING | MA05 approval precedence removed; MA06 cooldown skipped |
| G06 `:767` | R3 Q1, L31(f) | abstained seal then kill: `COMPLETE_ABSTAINED_RECOVERED` with `kind: abstain` refs on the plain and rejected routes; next cycle accepts `ABSTAINED` | MISSING | MA07 state collapsed; MA08 refs kind `record` |
| G07 `:798` | R3 Q1 | after `STOPPED`, every start refuses `LATEST_CYCLE_STOPPED`, writes nothing | MISSING | MA09 STOPPED passed over |
| G08 `:817` | R3 Q1, L45(a) | cut after `c13_result.json`; source fixture changed; decision from the pinned copy equals the original; Chapter 13 not re-run | MISSING | MA10 decision reads the source fixture |
| G09 `:844` | R3 Q2, L42 | fresh ledger, real grader: exactly `ERROR_MISSING` (primary arm, no line, newly written) accepted, `COMPLETE`; `ERROR_MALFORMED`, `newly_written: false`, another arm: `STOPPED grade_not_counted`, state kept verbatim, no Step 6 | MISSING | MA11 plan §3.3(a) as written (null only); MA12 any state |
| G10 `:879` | R3 Q2, L33, L24 | counted cycle 2 `COMPLETE`; selected line differs, grading version differs, wrong cycle id: stop before Step 6; K5 order: `ERROR_SEAL_UNPROVEN` "intake order not shown" kept in `cycle.json` | MISSING | MA13 ledger line not compared; MA14 due grade dropped from `cycle.json` |
| G11 `:902` | R3 Q2, L17 | with the `seal_k` manifest key installed: loop argv `--seal-k 20 50`, real Step 6 parser rc 0. **Control (not proof):** same key installed, no loop: one token `"[20, 50]"`, parser rc 2 naming `--seal-k` | MISSING | MA15 list encoded with `str()` |
| G12 `:964` | R3 F2, L31 (d)(e)(g)(h) | cut inside the first row, before its newline, after ledger fsync, after some receipts: `STOPPED partial_seal`, no Step 6 retry | MISSING | MA16 only parsed records counted; MA17 line without receipt counted |
| G13 `:983` | R3 F2 | an open tail in the stream ledger before the seal: `STOPPED` (`open_tail_before_seal`), Step 6 not run | MISSING | MA18 check removed (seals over the tail) |
| G14 `:1000` | R3 F1, K125 Q3 | other stream's ledger dir, pointer, or both: `STREAM_CROSSED`; another stream's binding: crossed; foreign ledger, no binding: `STREAM_UNBOUND_LEDGER`; neither workspace changes | MISSING | MA19 arg comparison off; MA20 unbound ledger accepted |
| G15 `:1027` | R3 Q3 (loop side) | grade argv carries `--approval-requests audit_only --audit-request-path`; a record-only request: `COMPLETE`, ref kept, no `pending_approval.json`; without the flags an actionable request: `STOPPED actionable_request_created`; a pending request at start: refused, no cycle dir | MISSING | MA21 flags not passed; MA22 fallback stop removed |
| G16 `:1053` | L35 | rc 1, no result, garbage, `error`, unknown, proposal outcome: each `STOPPED` before Step 6; `--no-llm` on every grade call | MISSING | MA23 outcome set not checked |
| G17 `:1072` | L43 | approval killed while its step child sleeps: `--loop` and `--approve-loop` refuse `CHILD_STILL_RUNNING`, nothing changes; after the child dies: `INTERRUPTED`, `STOPPED interrupted`; intent without pid: `CHILD_UNKNOWN` | MISSING | MA24 liveness check removed from reconcile |
| G18 `:1112` | L30, L37, L46 | wrong request id, steps differing from the decision: refused, refusal line, nothing run; pointer moved: `APPROVAL_STALE` hand-on none; next cycle accepts `ERROR_MISSING`, seals, `COMPLETE` | MISSING | MA25 request id not checked |
| G19 `:1141` | L32 | primary not in seal_k, repeat, k<1, k>pool_size, non-int: `SEAL_K_INVALID`, no cycle dir | MISSING | MA26 range check removed |
| G20 `:1153` | L42 (part) | no checkpoint: `NO_TRAINING_CHECKPOINT`; sidecar naming another file: `CHECKPOINT_MISMATCH`; no cycle dir | MISSING | MA27 preflight removed |
| G21 `:1170` | L01 (lane A hunks) | no loop: Step 6 and Step 5 argv equal `2eb65de` (lists and the `seal_k` key included; Step 5's per-dispatch W3 run id masked); default progress destination `/tmp/cluster_progress.json` in base and new | parity (green by construction on base for argv) | MA28 encoding outside the loop; MA29 default path changed |
| G22 `:1255` | L43 hook | real `_run_step_streaming`: journal `intent, started, ended` with pid and start time; progress at the configured path | MISSING | MA30 pid line removed |

### 2.1 Mutant results (verdict lines from the logs)

`mut1` + `mut2`: MA01-MA30 all KILLED (MA01, MA03, MA05, MA14, MA16, MA17, MA26 from `mut2`; the rest from `mut1`).
Final batch on the final code: ``MUTANTS 30/30 killed` (`mut_final.log`; every verdict KILLED on its own gate tag, mutated text found)`.

## 3. Default byte-identity

- No loop flag: `loop_mode_requested(args)` is false, no branch is taken (`agents/watcher_agent.py:4196-4198`); the
  module import at `:4145` is stdlib only.
- `run_step(_loop=None)` takes the old path; the encoder applies only with `_loop` (G21, MA28); `_run_step_streaming`
  writes no journal line and raises as before when `_loop_ctx` is None (`:3102-3122`).
- Progress path default unchanged and checked in base and new (G21, MA29).
- `--help` gains the `[ITEM6] loop` group (new switches; expected).
- Manifest fragments: `null` keys are skipped by the argv builder; G21 installs `seal_k` and shows the no-loop argv
  equals base.
- Smoke (scratch cwd, `PYTHONPATH` = worktree): `--loop` outside a workspace `NOT_A_LOOP_WORKSPACE` rc 2;
  `--loop --dry-run` `DRY_RUN` rc 2; `--approve-loop` outside a workspace rc 2; nothing written in the cwd.

## 4. Interface I expect from lane G (and use in the stub)

Flags (probed in `--help`; `watcher_loop.py:734-743`): `--result-json <abs path, must not exist>`,
`--loop-cycle-id <cycle_id>` (both required, else `C13_RESULT_INTERFACE_MISSING`); `--approval-requests audit_only`,
`--audit-request-path <abs path>` (absent → fallback). Grade argv: `watcher_loop.py:746-760`.

Result file (lane G draft `build_once_result`, read 2026-11-30): `schema: "tfm.c13.once_result.v1"`;
`payload_sha256` = sha256 of `json.dumps(payload without payload_sha256, sort_keys=True, separators=(",",":"),
default=str)` UTF-8; `loop_cycle_id`; `outcome`; `error`; `sealed` (the diagnostics `sealed_grading` block:
`due_target`, `due_grade{state, reason, arm_id, record_sha256, ledger_line, newly_written, ...}`, `primary_arm`,
`grading_version_id`, `grading_dataset_sha256`, `counted_due_new`, `dataset_pointer`, `sealed_ledger`,
`pool_grades`, `outcome_known_log`); `grading_identity` (same identity keys); `inputs.outcome_known_log`;
`approval_request {mode, path, status, request_id, sha256}`. The loop checks the digest, the cycle id, and that
version, sha, due target, primary arm, pointer, ledger, grades and known log equal the context in both `sealed` and
`grading_identity` (`watcher_loop.py:794-871`). If lane G renames anything, the constants at `:62-73` and
`check_grade` are the one place to change.

What lane D's `scripts/make_loop_workspace.py` must write: `loop_workspace.json` `{schema: tfm.loop.workspace.v1,
mode: replay, workspace: <abs clone>, stream: {stream_id, watch_pointer, ledger_dir}}` (`:261-281`), and
`loop_runs/training_checkpoint.json` `{schema: tfm.loop.training_checkpoint.v1, origin, scored{path, sha256, rows},
sidecar{path (= <models_dir>/best_model.meta.json), sha256}, model{path, sha256}|null}` (`:680-709`).

## 5. How each R3 LIVE point (my side) is closed

- **Q1 claim**: fixed `<workspace>/.loop_workspace.claim`, taken before any check; `--loop-runs-dir` must equal
  `<workspace>/loop_runs` (`:47`, `:293-326`, `:985-999`). G01, G02.
- **Q1 grade child**: Chapter 13 started by the loop with intent before `Popen`, pid/start after, ended after wait,
  own session, `close_fds` (`:1343-1366`); every start checks liveness first (`:1057`, `:1549`). G03.
- **Q1 grade-call rows**: kind none matched by pinned version and sha, due target, primary arm; kind record/abstain by
  line and record sha (`:762-784`). G04.
- **Q1 precedence and dispositions**: `cycle.json` terminal first, then `approval.json`, then pending, then decision
  (`:1042-1092`); INTERRUPTED + cooldown (`:1129-1194`); REJECTED → [6] once or recovered; STOPPED blocks;
  `COMPLETE_ABSTAINED_RECOVERED` and abstain refs kept (`:1150`, `:666-673`). G05-G07.
- **Q1 fixture pinned**: copied into the cycle at pin with its sha (`:1283-1287`); the decision reads only the copy
  (`:1383`). G08.
- **Q2 selected grade**: read from lane G's result file, never stdout (`:794-871`; stub in tests). G10.
- **Q2 genesis**: exactly `ERROR_MISSING` for primary arm, no line, newly written, with the identity checks; all other
  states stop and are kept verbatim (`:829-837`). G09 on a fresh ledger with the real grading function.
- **Q2 L17**: real Step 6 parser accepts the loop argv; the one-token refusal is labelled a control with the key
  installed. G11.
- **Q3 (loop side)**: audit-only flags passed when Chapter 13 has them; fallback: refuse at start on a pending
  request, stop a cycle whose call wrote an actionable request (`:757`, `:860-869`, `:1464`). G15.
- **Finding 2**: pre-seal boundary; open tail or torn row after it, or an open tail before Step 6, is classified and
  stops; no retry (`:592-664`, `:1416-1420`). G12, G13.
- **Finding 1 / K125 Q3**: stream bound at entry before any write, partial and full crossing refused (`:329-368`,
  `:1272`). G14.
- **Q4 (offline fleet)**: lane D's; not mine.

## 6. Open items

1. **Lane D**: normal-entry replay (real WATCHER entry, real Step 6, real Chapter 13 process), L25, L41 offline
   fleet, L39 pinned-histories bytes. My gates use a fake Step 6 and a grading stub.
2. **Lane G not landed**: names follow its draft; re-check at sync. `--result-json` refuses an existing path, so a
   re-grade after a dead grader that left a result file would refuse; reconcile routes that case to decide (result
   present) first, so it should not arise. UNVERIFIED against lane G's final code.
3. **Lane N**: `cycle.json` does not yet carry N1 record ids or `applied_record_error` (sync agent).
4. **4c not landed**: no `step2_apply`/`step3_binding` in the context; L22/L23 not built; `[3,5,6]` under `on` not
   checked. Fixture lists are the test hook only.
5. **Regime route** (Steps 0, 1): not built (owner: waits for item 7). v1 lists are subsets of 3, 5, 6 ending in 6.
6. **`survivor_generation` provenance** (plan §3.8) not recorded; `derive_histories` writes the split, sha and
   rows only.
7. **A STOPPED cycle blocks the loop** with no clearing command; the operator decides how to clear it. Owner
   question: what clears a STOPPED cycle in v1 (for example an archive command)?
8. **Plan correction**: the `seal_k` range is Step 6's config `pool_size`, not the manifest's (§Prior record 3);
   the loop calls `PredictionConfig` to get it.
9. **`/proc` backstop** matches step and Chapter 13 script names only; a stub with another name is not seen (by
   design; the journal is the proof).
10. **Disk**: each record is fsynced; under load g06 took 142 s once (fsync wait, `jbd2_log_wait_commit`).
11. K3 release, P1-P7 preconditions of a counted route: unchanged (plan §7).

## 7. Landing file list (sha256)

| File | sha256 |
|---|---|
| `agents/watcher_loop.py` (new) | `e1a464af057b2beb3d3694fef418fe2a7343f45a31133b188e34c4415bcc6ed0` |
| `agents/watcher_agent.py` (lane A hunks; owner-by-hand file) | `fd2baa0ebb4ac15f796ed865a18c0b3b1e8804d203ddb4811f12812a99ec7bc8` |
| `tests/test_watcher_loop_lane_a.py` (new) | `b45cf301c2d311bee2296c69b49b13eddb213dd3a6b45bd357d5f4364447ca25` |
| `docs/drafts/item6_v1/manifest_fragments/README.md` | `b64ac1359de74d5af8d04cab5427c344f8b9cd44a8f2e991313d6ab2cceb06ff` |
| `docs/drafts/item6_v1/manifest_fragments/prediction.default_params.json` (ignored; `git add -f`) | `fdd132667cf37fdedba3f582782b272331becf215b74d2a20035018793668648` |
| `docs/drafts/item6_v1/manifest_fragments/full_scoring.default_params.json` (ignored) | `17bc924d2ec24b6a98ec864595a57e607e987b115ca9e3a247ad1f3ad5abf1d9` |
| `docs/drafts/item6_v1/manifest_fragments/reinforcement.default_params.json` (ignored) | `2f8c0cb4f3e39abf0142837008c83ff7767857de79b050fe2d27d6fc8ae0e0a3` |
| `docs/drafts/item6_v1/READY_ITEM6_LANE_A_20261130.md` (this report) | — |

Evidence (outside the repo): `/home/michael/agent_lanes_20261130/s23a_item6A/scratch/{full2,base_run,base_run2,mut1,mut2,mut_final}.log`
and the matching result directories. Run: `CUDA_VISIBLE_DEVICES="" WL_SELFTEST_DIR=<dir> python3 -u
tests/test_watcher_loop_lane_a.py [--only Gnn | --mutants [MAnn,...]]`.
