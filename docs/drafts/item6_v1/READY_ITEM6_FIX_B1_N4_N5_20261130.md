# READY · Item 6 v3: fix B1, N4, N5 (attack s26c) · 2026-11-30 night

Team Alpha build agent s26d. Nothing committed, pushed or launched; no GPU, rig, ssh, relay or WATCHER on the main tree.
Base: main `2eb65de` + every `_land_item6_v2/FILES.txt` entry (SHA256SUMS all OK before use) + the three manifest
fragments applied per `manifest_fragments/README.md` (clone only). Hit rate of TFM pools vs `k/1000`: UNAVAILABLE (nothing here measures it).

## Prior record
**Searches run** (main tree, read only). Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`,
each `/bin/grep -rlE '<p>' S`: `validate_steps|STEPS_NOT_ALLOWED` (no hit); `fixture_pinned|fixture_request` (no hit);
`execution_set_nodes` (no hit); `STEP5_DIAGNOSTICS|EXECUTION_SET_UNDECLARED` (no hit); `ATTACK_ITEM6|s26c` (no hit);
`diagnostics_level` (2 hits, read: `docs/exchange/to_beta/X-W3-BINDING_R1_ALPHA_REVIEW_REQUEST_flag_model_binding.md:17`,
`X-CH14-DIAG_R3_ALPHA_REPLY.md:33`: other subjects; the second records that the base manifest lacks the key).
`TODO_CONSOLIDATED.md` "item 6" rows read (`:25`, `:38`, `:42`, `:47`).
**Documents that decide the subject.** Attack `_read/ATTACK_ITEM6_V2_20261130.md` B1, N4, N5; owner rulings
`OWNER_RULING_no_manual_approval_20261130.txt:1-3` (approve = test hook / emergency override; regime route waits for item 7)
and `OWNER_RULING_item6_build_after_r3_20261130.txt` (R3 Q4 is a required gate); lead decisions (this brief).
**Labels.** B1 fix, N4 fix, N5 fix: NEW (repairs of NEW attack findings). R3 Q4 as a gate: ALREADY RECORDED (ruling above).
Regime route closed in v1: ALREADY RECORDED (ruling `:1`, TODO `:53`). Nothing CHANGES A RULING.
**Not searched.** The host beyond the paths named, ser8 archives, the private repository, project files outside the repo.

## Files and line ranges (landing copy = `/home/michael/tfm_worktrees/_land_item6_v3/`)
| File | Lines | Change |
|---|---|---|
| `agents/watcher_loop.py` | 61-70 | comment made true: the loop RELIES on the Step 5 declaration; `STEP5_MANIFEST` |
| | 291, 295-310 | N4: `load_workspace` calls new `require_execution_set(marker)`: refuses `WORKSPACE_EXECUTION_SET_UNDECLARED` when `execution_set_nodes` is missing, None, empty, blank CSV or `[]` (message names the key) |
| | 312-326 | N5: new `require_step5_diagnostics_declared(ws)`: refuses `STEP5_DIAGNOSTICS_UNDECLARED` when `<ws>/agent_manifests/reinforcement.json` is missing or its `default_params` lacks `diagnostics_level` |
| | 965-971 | B1: `fixture_request` runs `validate_steps` on the matched request of the PINNED copy, every cycle (also on a resume at decide) |
| | 1040 | N4: `LoopRunner.start` (run, approve, reject) repeats `require_execution_set` after the claim, before any child |
| | 1448-1453 | B1: `check_and_decide` turns the refusal into cycle `STOPPED` reason `STEPS_NOT_ALLOWED_V1`; no decision, no pending.json, no step |
| | 1538 | N5: `run()` checks the declaration before the liveness check and the Chapter 13 `--help` probe |
| | 1663-1674 | B1 + N5: `approve()` checks `dec["steps"]` and the declaration right after the binding preamble, before `approval.json` and `run_steps`; refusal recorded in `approval_refusals.jsonl` |
| `tests/test_watcher_loop_lane_a.py` | 99-102 | MA10 text re-indented (line now inside `try`) |
| | 183-204 | mutants MA42-MA47 |
| | 343-355 | fixture maker `make_ws`: marker gets `execution_set_nodes: "localhost"` (as `make_loop_workspace.py` writes it); workspace gets `reinforcement.json` with `diagnostics_level` declared |
| | 1404-1614, 1622-1624 | gates G41-G44 |
| `docs/drafts/item6_v1/manifest_fragments/README.md` | 29-35 | "does not rely on this value" replaced with the true statement and the refusal |
| `docs/drafts/item6_v1/fix_b1_n4_n5/*.txt` | — | the 8 suite logs below |

`scripts/make_loop_workspace.py`: not changed. Its workspaces already carry both (marker `execution_set_nodes` default
`localhost`, `make_loop_workspace.py:271`, `:438`; harness passes `--manifest-fragments`, `tests/fixtures/loop_replay/loop_harness.py:387-389`).
Only lane A's own fixture maker lacked them; that was fixed, not the checks. `_params` still adds the marker value (`watcher_loop.py` `_params`; G40 calls it with an empty marker).

## Gates and mutants (each mutant applied, executed, gate red on its own tag)
| Gate | What it shows | Mutant | Result |
|---|---|---|---|
| G41 | (a) one `run()`, 2 cycles; after cycle 1 seals, the source fixture is rewritten to `[1,6]` and the next version published; the second pin holds `[1,6]`; cycle 2 `STOPPED STEPS_NOT_ALLOWED_V1`, rc 1, no decision.json, no pending.json, no step in cycle 2. Control: `load_fixture` refuses the same file. (b) same, killed after cycle 2's grade, restarted WITHOUT the fixture flag (resume at decide): same refusal | MA42 drop the check in `fixture_request` | KILLED: `[G41] (a) cycle 2: rc 0 None None` (a pending.json was written) |
| G42 | (a) pending.json alone edited to `[1,6]`: `BINDING_MISMATCH` (old layer). (b) pending.json + decision.json edited and re-hashed (`_pending_unbound` = `{}`): `approve()` refuses `STEPS_NOT_ALLOWED_V1`, no approval.json, no step, refusal line | MA43 drop the approve-time check | KILLED: `[G42] (b) bound [1, 6]: 0 steps run [1, 6]` |
| G43 | (a) `load_workspace` refuses 5 bad marker forms, message names the key. (b) `LoopRunner` given the bad marker directly: `run()` (fresh workspace) and `approve()` (waiting cycle) refuse; no Chapter 13 probe, no step, no new cycle, no approval.json. Control: intact marker approves rc 0 | MA44 drop in `load_workspace`; MA45 drop in `start` | KILLED / KILLED (`[G43] (b) run: 0`: a cycle ran) |
| G44 | `run()` refuses with the key absent and with the manifest missing: no probe, no step, no cycle. `approve()` refuses with no approval.json. Control: key back, approve rc 0 | MA46 drop in `run`; MA47 drop in `approve` | KILLED (`run, key absent: 0`) / KILLED (`approve ... 0 [(6, ...)]`) |

## Suites (once each, two parallel lanes, each lane its own clone = `2eb65de` + v3 files + fragments; CPU)
| Suite | v3 | v2 (READY_ITEM6_DIAGLEVEL `:68-74`, SYNC `:171-175`) | log sha256 (12) |
|---|---|---|---|
| `test_watcher_loop_lane_a.py` | **27/27** | 23/23 | A `08648f500c8d` |
| `... --mutants` (all) | **38/38 KILLED** | 30 + 2 = 32 | Amut `d47b379d4eff` |
| `test_registry_diaglevel.py` / `--mutants` | **3/3** / **3/3** | 3/3 / 3/3 | rd `172f545e50ee`, rdmut `c8f6a08da8b6` |
| `test_loop_wiring.py` / `--mutants` | **9/9** / **10/10** | 9/9 / (not in the v2 table) | `b76d1cbd5c80`, `4f6d138590a6` |
| `test_loop_entry_replay.py` | **8/10, E09 + E28 NOT_BUILT** (rc 1) | same | Dentry `3e3edd3e2579` |
| `... --mutants` | **7/8**, M_E43G_JOURNAL survives | same 7/8, same survivor | Dentrymut `23d7cf5f792f` |

Changes in the entry results vs v2, explained: none in gates. One kill reason changed: **M_E41_NODES** (marker
`execution_set_nodes = None`) was killed in v2 at `--loop rc=1` (WATCHER preflight hit remote targets); in v3 it is
killed at `--loop rc=2`, the loop's refusal exit (`main_entry`), which is the N4 check refusing before any child. The
refusal code text is not in the harness's kept stderr tail: UNVERIFIED from the log; by reading, rc 2 is only
returned for a `LoopRefusal`. M_E43G_JOURNAL survival is ALREADY RECORDED (SYNC §4.3; attack N1: equivalent on
E43G's path; G03 kills it in lane A). M_E42_JUNK: same message as v2 (`rc=2`).

## Open points
1. N4 checks that the marker DECLARES a set, not that the set is local. A marker hand-written with a remote node would
   still be passed through; the locality check stays with `make_loop_workspace.py create` / `check-offline`
   (`resolve_in_clone`). An in-process resolver call at start is possible; not done (scope of the lead's decision).
2. N5 checks the key is declared, not its value; any declared value lets the loop's `full` through (WATCHER overrides
   the default with the passed value).
3. A workspace made without `--manifest-fragments` from a tree where the owner has not landed the fragment is now
   refused at loop start until the fragment lands (intended; README says so).
4. `reject()` is also refused for a marker without the set (it goes through `start`). Harmless: such a marker never had a waiting cycle made by v3.
5. Not run: the other item 6 suites (no file of theirs changed); the lead's fresh-copy proof runs the full list.
