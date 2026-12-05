# ATTACK · Item 6 v3 re-attack (B1, N4, N5 fixes) · 2026-11-30 night

Team Alpha attack agent s26e. Did not write this code. Nothing committed, pushed or launched; no GPU, rig, ssh, relay,
WATCHER on the main tree, or real run. Synthetic draws only (lane A / lane D fixture makers); no draw value printed.
Clone = main `2eb65de` + every `_land_item6_v3/FILES.txt` entry (SHA256SUMS: all OK, none missing; `FILES.txt` itself
has no sum) + the five fragment files applied per `manifest_fragments/README.md` (clone only). v2 clone = same with
`_land_item6_v2` `agents/watcher_loop.py` and `tests/test_watcher_loop_lane_a.py` (the only two `.py` that differ, sha256).
Lane dir `/home/michael/agent_lanes_20261130/s26e_item6reattack/` (`out/`: probes `*.py.txt`, logs, `SHA256_evidence.txt`).
Line numbers are the v3 landing files. **Yardstick:** nothing here measures hit rate vs `k/1000`: UNAVAILABLE.

## Prior record
**Searches run.** Scope S = main tree `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, each `/bin/grep -rlE`:
`resume.*decision\.json|decision\.json.*resume`, `_reconcile_seal|run6_after_reject`, `STEPS_NOT_ALLOWED|validate_steps`,
`STEP5_DIAGNOSTICS|EXECUTION_SET_UNDECLARED`: no hit. `_step1_declared_params`: 2 hits, read
(`TB_RULING_RUN4_ROUTING_AND_PINNED_GEOMETRY.md:65`, `TB_RULING_RUN4_ROUTING_PATCH_BRIEF_REVIEW.md:37,80`: Run 4 routing, other subject).
Also read: attack v2 (`_read/ATTACK_ITEM6_V2_20261130.md`), fix report `READY_ITEM6_FIX_B1_N4_N5_20261130.md`, README fragments.
**Deciding documents.** `OWNER_RULING_no_manual_approval_20261130.txt` (regime route waits for item 7);
`OWNER_RULING_item6_build_after_r3_20261130.txt` (R3 Q4 a gate); attack v2 B1/N4/N5.
**Labels.** R1 (B1 residual): NEW. N-a (Step 1 manifest drops the set): ALREADY RECORDED as a clause of attack v2 N4
("or a workspace whose Step 1 manifest lacks the clone delta"), not fixed in v3; run here is new evidence. N-b..N-e: NEW.
Nothing CHANGES A RULING. **Not searched:** the host beyond the paths named, ser8, the private repo, project files outside it.

## BREAK list

### R1 · B1 is not closed: a hand-edited decision.json on resume runs Step 1 with no approval and no check
- **What.** v3 checks the list in `fixture_request` (`agents/watcher_loop.py:960-972`) and in `approve()` (`:1666-1670`).
  The resume route reads `decision.json` and checks nothing: `reconcile` → `_reconcile_seal` (`:1127`) → UNSEALED →
  `("resume","run")` (`:1169`) → `_advance` takes `steps = dec["steps"]` (`:1605`) → `run_steps` (`:1606`) →
  `watcher.run_step(step, ...)` with `force_steps` covering the list. Neither `decision_sha256` nor `context_sha256` is
  recomputed on this route (only `_pending_unbound`, `:1148-1163`, does that, and it runs only when a pending.json exists).
  Second route: `needs_approval: true` and no pending.json → `("resume","pending")` (`:1126`) → `write_pending` (`:1459-1470`)
  writes pending.json with the unchecked list (approve then refuses it).
- **Repro.** `out/p1_b1_resume.py.txt` (result `out/p1_result.txt`, lane A FakeWatcher, real LoopRunner): a routine cycle
  is cut after decision.json, before any step (natural crash point). (a) decision.json edited to `steps [1, 6]`,
  `needs_approval false`, **digest not even fixed** → restart without fixture: `rc 0 steps run [1, 6] cycle COMPLETE`.
  (b) edited to `[0, 1, 6]`, `needs_approval true`, re-hashed → restart: `pending.json True [0, 1, 6]`; approve →
  `STEPS_NOT_ALLOWED_V1`, no step, no approval.json. (c) control, untouched: `steps run [6]`.
- **Why a BREAK.** Steps 0/1 are the regime route the owner put behind item 7; (a) reaches `run_step(1)` with no gate at all
  (not even the approval test hook). Needs a hand edit inside `loop_runs/` (operator or another process); same in v2.
- **Smallest fix.** In `_advance`, before `run_steps` (`:1605`): `validate_steps(steps)`, and refuse (cycle STOPPED) unless
  `decision.json` hashes to its `decision_sha256`, `context.json` to its `context_sha256`, and `dec["context_sha256"]`
  matches; and for `needs_approval false` require `dec["steps"] == [6]` (only a fixture request may carry more, and that
  always needs approval, `decide :918-934`). Call `validate_steps(dec["steps"])` in `write_pending` too. Gate: G41(c) = this probe.

No other case met the stopping rule.

## NOTE list
**N-a · N4 holds for the marker only; the Step 1 manifest can still drop the set (real WATCHER entry).** Probe P2
(`out/p2_entry_probe.diff.py.txt`, lane D E41 with a mutant that removes `execution_set_nodes` from the WORKSPACE's
`agent_manifests/window_optimizer.json`; marker intact `localhost`): **E41 FAIL** — `Preflight BLOCKED: SSH unreachable:
['192.168.3.122', '192.168.3.156', '192.168.3.164']`, Step 6 blocked (`out/p2_E41_step1man.txt`). Cause: WATCHER keeps a
param for the execution set only if the Step 1 manifest declares it (`agents/watcher_agent.py:1914-1917`, used by
`_ensure_execution_set :1966`). v3's `require_execution_set` (`watcher_loop.py:295-309`) checks the marker only.
Not a BREAK under the rule (read-only preflight; shims blocked it). Smallest fix: in `require_execution_set` or `run()`/`approve()`,
also refuse when `<ws>/agent_manifests/window_optimizer.json` `default_params` lacks `execution_set_nodes`, or call the maker's
`resolve_in_clone` (`scripts/make_loop_workspace.py:424`) before the first child.
**N-b · N4 between check and first child.** The marker is read once into memory (`load_workspace :274`); the re-check in `start`
(`:1040`) tests the same in-memory dict, and `_params` (`:1398`) uses it, so editing the file after start changes nothing (holds).
But on resume `ctx["params"]` comes from `context.json` (`:1483`) with no digest check on the `run` route (see R1): a hand-edited
`context.json` can drop or change `execution_set_nodes`. Same fix as R1 covers it. Open point 1 of the fix report (a remote
node name in the marker passes) still stands.
**N-c · N5 holds at start; two gaps after start (diagnostics only, training identical).** (i) TOCTOU: `approve()` checks the
manifest once (`:1672`), WATCHER re-reads it at each `run_step` (`watcher_agent.py:2197-2216`); a manifest edited while Step 3
runs gives a Step 5 argv without `--diagnostics-level` (by reading; not run). (ii) A forged, re-hashed context/pending pair with
`params.diagnostics_level` null or `legacy` passes `_pending_unbound` and WATCHER omits/uses it (by reading). Key present but null
in the manifest: the loop's `full` still wins (`watcher_agent.py:2213-2214`; params override defaults). Resume route: Step 5 runs only
on the approve path (routine resume runs `[6]`), except through R1.
**N-d · Ordering in approve.** The N5 refusal comes before the stale-pointer check (`:1671-1679`), so a stale cycle in an undeclared
workspace is refused, not recorded `A_STALE`. Harmless.
**N-e · Behaviour change by design.** v3 refuses `--loop` in a workspace without the fragment even for routine `[6]` cycles that never
run Step 5 (`:1538`). README and OWNER_BY_HAND say so; listed only so the owner sees the landing order dependency.
**Lead decisions held.** Reject path: `A_REJECTED` resumes `run6_after_reject` → `[6]` fixed (`:1605`). Approve after restart and a
hand-written, re-hashed pending.json + decision.json: refused `STEPS_NOT_ALLOWED_V1` (`:1666-1670`; P1(b)). Fixture source and pinned
copy edits at decide: checked on every use (`:970`), the list is validated in memory before use (no read/validate split).

## Point 4 · Good workspace unchanged vs v2 (same machine, CPU, one run each)
| Suite | v2 code | v3 code |
|---|---|---|
| `tests/test_watcher_loop_lane_a.py` | 23/23 PASS (`out/v2_A.txt`) | 27/27 PASS (G01-G22, G40 same; + G41-G44) (`out/v3_A.txt`) |
| `tests/test_loop_entry_replay.py` (real WATCHER entry, unchanged file) | 8/10, E09 + E28 NOT_BUILT (SYNC proof `final_p1_Dentry.txt`; fix log `Dentry.txt`) | 8/10, same gates PASS, E09 + E28 NOT_BUILT (`out/v3_Dentry.txt`) |
By reading, the only v2→v3 code diff (`diff` of the two landings) is the three new checks and the `try` around `fixture_request`;
for a valid list, a marker with the set and a declared manifest, each is a no-op. Evidence hashes: `out/SHA256_evidence.txt`
(`p1_result abaf38721f19`, `p2_E41 b299b82480f2`, `v3_A eabe5853fa8b`, `v3_Dentry 5b49d3b4ea8e`, `v2_A bd8a38fe10e2`).

## Could not test, and why
- R1 with the real WATCHER to a Step 1 child: not run (would start `window_optimizer.py`); the FakeWatcher shows `run_step(1)` called
  through the real `run_steps` with the loop hook.
- N-c (i) TOCTOU and (ii) forged context: by reading only (probe budget).
- v2 entry replay rerun: not rerun; the harness file is unchanged and the v2-era proof log is used.
- Hit rate: UNAVAILABLE.
