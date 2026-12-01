# READY · Item 6 v4: fix R1, N-a, N-b, N-c (attack s26e) · 2026-11-30 night

Team Alpha build agent s26f. Nothing committed, pushed or launched; no GPU, rig, ssh, relay or WATCHER on the main tree.
Base: main `2eb65de` + every `_land_item6_v3/FILES.txt` entry (`sha256sum -c SHA256SUMS`: all OK, rc 0, before use) + the
five fragments applied with the attack's `out/apply_fragments.py.txt` (clone only). Venv `~/venvs/torch`, CPU only.
Hit rate of TFM pools vs `k/1000`: UNAVAILABLE (nothing here measures it).

## Prior record
**Searches run** (main tree, read only). Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`,
each `/bin/grep -rlE '<p>' S`: `decision_unbound|_decision_refused|step_rule`, `STEP1_EXECUTION_SET|STEP5_DIAGNOSTICS`,
`ATTACK_ITEM6|s26e|s26c`, `execution_set_nodes`, `run6_after_reject|_pending_unbound`: no hit. `decision\.json`: 1 hit, read:
`docs/exchange/to_beta/X-ITEM6-PLAN_R3_ALPHA_REVIEW_REQUEST_plan.md:67` (Q1a: the decision is the reference for the step list;
`--approve-loop` recomputes and compares; ADOPTED). `TODO_CONSOLIDATED.md` item 6 rows read (`:25`, `:38`, `:47`).
**Documents that decide the subject.** Attack `_read/ATTACK_ITEM6_V3_20261130.md` R1, N-a, N-b, N-c; owner rulings
`OWNER_RULING_no_manual_approval_20261130.txt` item 1 (approve = test hook; regime route waits for item 7) and
`OWNER_RULING_item6_build_after_r3_20261130.txt` (R3 Q4 a required gate); lead decisions (1)-(3) of this brief.
**Labels.** R1 fix (recheck on every route): ALREADY RECORDED as intent (R3 request `:67`, decision is the reference), the
resume routes are NEW. N-a, N-b, N-c fixes: NEW (repairs of attack findings). Nothing CHANGES A RULING.
**Not searched.** The host beyond the paths named, ser8 archives, the private repository, project files outside the repo.

## Files and line ranges (landing copy = `/home/michael/tfm_worktrees/_land_item6_v4/`; v3 + these)
| File | Lines | Change |
|---|---|---|
| `agents/watcher_loop.py` | 329-347 | N-a: `require_step1_execution_set_declared(ws)`: refuses `STEP1_EXECUTION_SET_UNDECLARED` when `<ws>/agent_manifests/window_optimizer.json` is missing or its `default_params` lacks `execution_set_nodes` |
| | 350-359 | N-c (i): `step5_argv_problem(argv)`: Step 5 argv must carry `--diagnostics-level full` |
| | 362-401 | R1/N-b/N-c (ii): `decision_unbound(ctx, dec, marker)`, the ONE binding check: decision.json hashes to `decision_sha256`; context.json to `context_sha256`; `dec.context_sha256` and `dec.cycle_id` match; `validate_steps`; `needs_approval` not true ⇒ steps == `[6]`; ctx params carry the marker's `execution_set_nodes` and `diagnostics_level` `full` (a re-hashed forgery cannot drop either) |
| | 404-409 | `STEP_HOOK_REFUSALS`; `unbound_code`: `STEPS_NOT_ALLOWED_V1` when the step rule is the only failure, else `BINDING_MISMATCH` |
| | 546-572 | N-c (i): `StepHook(journal, ws=None)`; `intent` for Step 5 re-checks the declaration and the argv, records `self.refusal`, raises before the journal line (WATCHER calls it after building argv, before `Popen`, `watcher_agent.py:3117-3118`) |
| | 1139 | N-a: `LoopRunner.start` (run, approve, reject) calls the Step 1 check after the marker check, before any child |
| | 1257, 1260-1268 | `_pending_unbound` merges `decision_unbound` (its own digest lines folded in); `_decision_refused` = cycle STOPPED, reason the code, detail the failed checks |
| | 1565-1566 | `write_pending` refuses before writing pending.json (resume route `pending`) |
| | 1581, 1600-1606 | `run_steps` passes `ws` to the hook; a hook refusal ends the list with that code, no child |
| | 1714-1723 | `_advance`: binding check before `run_steps` (resume `run` and `run6_after_reject`); `pending` returns 1 on refusal; a hook code becomes the STOPPED reason |
| | 1762-1763, 1778-1781 | approve/reject preamble refuses with `unbound_code`; approve's separate `validate_steps` removed (now in the one check) |
| `tests/test_watcher_loop_lane_a.py` | 205-245 | MA43 retargeted (its v3 text is gone); mutants MA50-MA62 |
| | 397-401 | fixture `make_ws`: workspace Step 1 manifest declares `execution_set_nodes` null (as `make_loop_workspace.py:263` does) |
| | 1553-1556 | G42 (b) precondition: the edited pair binds except `step_rule` (read via `decision_unbound`) |
| | 1665-1906, 1915-1916 | gates G45, G46, G47 |
| `tests/test_loop_entry_replay.py` | 170-197, 575, 589 | gate E41S (real WATCHER entry) and WRAP mutant `M_E41S_NOCHECK` |
| `tests/fixtures/loop_replay/observer/sitecustomize.py` | 22, 198-206 | `M_E41S_NOCHECK`: the loop's Step 1 check made a no-op in the WATCHER process |
| `tests/fixtures/loop_replay/loop_harness.py` | 224-225 | `M_E41S_NOCHECK` in `OBSERVER_MUTANTS` |
| `docs/drafts/item6_v1/fix_r1_na_nc/` | — | suite logs, the attack probe P1 copy and its v4 result |

`scripts/make_loop_workspace.py`: not changed. It already adds `execution_set_nodes` to the Step 1 manifest
(`scripts/make_loop_workspace.py:263`) and writes the marker set; E41S's SETUP check confirms both on a made workspace.
No replay fixture lacked either key; the lane A fixture (`make_ws`, in the test file) lacked the Step 1 manifest and was fixed.

## Gates (each a behaviour, credited by tag) and mutants
- **G45** (R1, N-b, N-c ii; lane A, real `LoopRunner`). Attack P1 cut (after decision.json, before any step), forge, restart:
  P1(a) `[1, 6]` routine, digest not fixed → STOPPED `BINDING_MISMATCH`; P1(b) `[0, 1, 6]` needs approval, re-hashed (pending
  route) → STOPPED `STEPS_NOT_ALLOWED_V1`, no pending.json; isolated cases, each with exactly one check named in `detail`:
  decision digest, routine `[3, 5, 6]`, context digest, decision↔context link, cycle id, context **without
  `execution_set_nodes` re-hashed (N-b)**, the same not re-hashed, level `legacy` re-hashed (N-c ii); reject route
  (`run6_after_reject`, context forged after reject) → STOPPED. Every case: rc 1, no step, no pending.json. Control P1(c): `[6]` COMPLETE.
- **G46** (N-a, lane A): key absent / manifest missing → `run()` refuses `STEP1_EXECUTION_SET_UNDECLARED` before the Chapter 13
  probe, no step, no cycle; `approve()` the same, no approval.json; control approves.
- **E41S** (N-a, real WATCHER entry `--loop`): the attack's P2 input (marker intact, Step 1 manifest without the key) → rc 2
  `STEP1_EXECUTION_SET_UNDECLARED`, no Chapter 13 or Step 6 process, zero shim calls, zero non-loopback connects, no cycle.
- **G47** (N-c i): (a) Step 3 removes the key mid-cycle → no Step 5 intent, approval `APPROVAL_FAILED` rc
  `STEP5_DIAGNOSTICS_UNDECLARED`, cycle STOPPED, Step 6 not run; (b) Step 5 argv without the level → `STEP5_DIAGNOSTICS_ARGV`,
  same; (c) REAL `WatcherAgent._run_step_streaming` with the hook raises before `subprocess.Popen` (0 calls, no journal line);
  (d) control `[3, 5, 6]` runs all three.

| Mutant | Gate | Weakening | Verdict |
|---|---|---|---|
| MA43 | G42 | `_pending_unbound` without `decision_unbound` (approve path) | KILLED |
| MA50 / MA51 | G45 | no check in `_advance` / in `write_pending` | KILLED / KILLED |
| MA52-MA57 | G45 | each binding check dropped: decision digest, context digest, link, cycle id, `validate_steps`, routine `[6]` | 6/6 KILLED |
| MA58 / MA59 | G45 | params set (N-b) / params level (N-c ii) not checked | KILLED / KILLED |
| MA60 | G46 | `start` without the Step 1 check | KILLED |
| MA61 / MA62 | G47 | hook without the declaration / argv check | KILLED / KILLED |
| M_E41S_NOCHECK | E41S | WRAP: Step 1 check a no-op in WATCHER → the attack's own outcome returns (`Preflight BLOCKED: SSH unreachable`, Step 6 blocked) | KILLED |

Attack probe P1 run unchanged on v4 (`fix_r1_na_nc/p1_result_v4.txt`): (a) rc 1, steps `[]`, STOPPED (v3: rc 0, `[1, 6]`, COMPLETE);
(b) rc 1, steps `[]`, no pending.json (v3: pending.json `[0, 1, 6]`); (c) control rc 0, `[6]`.

## Suites (this machine, CPU, one run each in two parallel lanes; logs `docs/drafts/item6_v1/fix_r1_na_nc/`, sha256 first 12)
| Suite | v2 | v3 | v4 | Log |
|---|---|---|---|---|
| `test_watcher_loop_lane_a.py` | 23/23 | 27/27 | **30/30** (+G45-G47) | `A.txt` 966e2ba7554f |
| `... --mutants` | — | 38/38 | **51/51**: full run 50/51 + MA43 1/1 rerun (see note) | `Amut.txt` c13dc47f3083, `Amut_MA43.txt` 464e55c995e0 |
| `test_loop_entry_replay.py` | 8/10 | 8/10 | **9/11**: E09, E28 NOT_BUILT (item 7), the same two; +E41S PASS; no other change | `Dentry.txt` 77f71b313878 |
| `... --mutants` | — | 7/8 | **8/9**: M_E43G_JOURNAL survives, as in v3 (pre-existing); +M_E41S_NOCHECK KILLED | `Dentrymut.txt` 2852d96f7782 |
| `test_loop_wiring.py` / `--mutants` | — | 9/9, 10/10 | 9/9, 10/10 (file not changed) | `Dwiring.txt` 1d566d204144, `Dwiringmut.txt` 446ef7ca2b4f |
| `test_registry_diaglevel.py` / `--mutants` | — | 3/3, 3/3 | 3/3, 3/3 (file not changed) | `rd.txt` 172f545e50ee, `rdmut.txt` c8f6a08da8b6 |

Note on MA43: in the full mutant run G42 failed on its FIX precondition, not its tag (the precondition called `_pending_unbound`,
which the mutant changes). The precondition now calls `decision_unbound` directly (test line 1555); MA43 then KILLED on `[G42]`
(`Amut_MA43.txt`); G42 passes in the final `A.txt`. Between the two runs only that test line changed; no other mutant credits G42.

## Open points
1. **Reject of a forged pair is now refused** (same preamble check). v3 let `--reject-loop` record a bound pair with a bad list; v4
   refuses it with `STEPS_NOT_ALLOWED_V1`/`BINDING_MISMATCH`, so such a cycle can only be closed by the operator. Lead to confirm.
2. **Strict set equality.** The context's `execution_set_nodes` must equal the marker's at resume; a marker edited between pin and
   resume stops the cycle `BINDING_MISMATCH`. Chosen as the safe side; the v3 open point (a remote name in the marker passes) still stands.
3. **Approve route reason.** On the approve path a Step 5 hook refusal shows as approval `APPROVAL_FAILED` with `failed.rc` = the
   code and cycle reason `step_failed` (existing `_reconcile_approval` mapping); on the loop route the cycle reason is the code itself.
4. **Real WATCHER Step 5 through `run_step`**: the hook's raise is caught by `run_step`'s broad `except` (`watcher_agent.py:2713-2718`)
   and `run_steps` reads `hook.refusal` (by reading + G47 c on the real `_run_step_streaming`). No lane D leg runs a real Step 5 (v1 runs `[6]`).
5. **Older cycles.** A cycle pinned before the diagnostics add-on (no `params.diagnostics_level`) stops `BINDING_MISMATCH` on resume.
   Item 6 is not landed, so no live cycle should exist; dev workspaces on the box: UNVERIFIED.
6. Hit rate vs `k/1000`: UNAVAILABLE. Nothing here is a lead.
