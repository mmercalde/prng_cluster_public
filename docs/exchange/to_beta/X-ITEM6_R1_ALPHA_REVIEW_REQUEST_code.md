# X-ITEM6 R1 - Team Alpha pre-commit code review request

2026-12-01 00:20 PST. Item 6 (loop wiring) + K3 + the Step 5 diagnostics_level add-on, round 1 of the code thread.
Review class: before-commit (WATCHER launch path, Chapter 13 grader, Step 1 code; AGENTS.md section 5,
CLAUDE.md "Beta reviews"). Order (owner 2026-11-30 18:02, `OWNER_RULING_land_auth_4c_fix4_and_batching_20261130.txt:4`):
attack each piece, then Beta, then the lead's ONE combined fresh-copy proof on the bytes you clear, then land.
**The combined proof has NOT run yet.** It runs after this round. If the bytes change after you, you see the change first.

Base: `883f39d` (main after the 4c landing). Item 6 was built and diffed on `2eb65de`.
4c touches none of the item 6 files: `comm -12` of the two sorted FILES.txt lists (`_land_item4c_v4`, `_land_item6_v4`)
shares only `FILES.txt` itself. Candidate: `/home/michael/tfm_worktrees/_land_item6_v4/` (FILES.txt 152 entries,
SHA256SUMS 151 lines, OWNER_BY_HAND.txt). `sha256sum -c SHA256SUMS` in the candidate: every line OK, no mismatch.

## Prior record

**Searches run** (2026-12-01 00:05-00:15 PST, main tree at `2eb65de`, read only). S = `docs/PROJECT_FILE_CATALOG.md
docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md
docs/BACKLOG.md docs/LEADS.md docs/exchange/`; each `/bin/grep -rlE '<p>' S`.

| # | Query / read | Result |
|---|---|---|
| S1 | `X-ITEM6` in S | 12 files: TODO, X-ITEM6-PLAN R1-R3 (both sides), X-OUTCOME-K125 R1 (both), X-ITEM4C R3 request, `exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md`, LEDGER |
| S2 | `watcher_loop\|item 6` in S | 26 files; deciding ones: TODO `:53`, X-ITEM6-PLAN R1-R3, `CHAPTER_13_LIVE_FEEDBACK_LOOP.md` (context only) |
| S3 | `K3\|stage_release` in S | 13 files: TODO, X-ITEM6-PLAN R1-R3, X-GRADING-LINK R2 (both), X-OUTCOME-K125 R1 request, others other subjects |
| S4 | `diagnostics_level` in S | 3 files: TODO `:53`, `X-W3-BINDING_R1` request, `X-CH14-DIAG_R3_ALPHA_REPLY.md` |
| S5 | `watcher_applied_record\|WATCHER-applied\|N1 record` in S | 5 files: TODO, X-ITEM6-PLAN R1-R3 Beta, R1 request |
| S6 | `/bin/grep -nE "item 6\|K3" docs/TODO_CONSOLIDATED.md`; same on `docs/PROJECT_FILE_CATALOG.md` | TODO `:25,:53,:59,:182`; catalog: no hit (new files not catalogued yet) |
| S7 | `/bin/grep -nE "X-ITEM6\|X-OUTCOME\|X-GRADING" docs/exchange/LEDGER.md` | `:92,:94` grading R1/R2; `:96,:97,:99` X-ITEM6-PLAN R1-R3; `:98` K125 R1. No X-ITEM6 code thread yet |
| S8 | `ls logs/e2e_session/ \| grep 20261130`, then read the item 6 rulings | 12 OWNER_RULING files; read: item6_questions, item6_build_after_r3, no_manual_approval, watcher_applied_record, evening_diagnostics_frontier, land_auth_4c_fix4_and_batching |
| S9 | Read in full: `docs/exchange/from_beta/X-ITEM6-PLAN_R3_BETA_REVIEW.md` | Q1-Q4 OBJECTION LIVE, Q5 SUGGESTION, Q6 NO OBJECTION; Finding 1, additional finding 2 |
| S10 | Read: READY reports in the candidate (`docs/drafts/item6_v1/READY_*`, `docs/drafts/grading_v1/READY_K3_20261130.md`) and attacks v2, v3, v4 (`/home/michael/tfm_worktrees/_read/ATTACK_ITEM6_V{2,3,4}_20261130.md`); each has its own Prior record | - |
| S11 | Plan: `sha256sum docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md` (main tree, untracked) | `505edbd7...a8fd8`, the hash your R3 read |

**Records that decide the subject.** Build from plan v4 with your R3 four LIVE points as required gates
(`OWNER_RULING_item6_build_after_r3_20261130.txt:1`). Owner answers Q1-Q11 (`OWNER_RULING_item6_questions_20261130.txt:1-2`);
Q3 superseded: no manual approval, loop runs [6], requests record-only, regime route and BOOTSTRAP exit wait for item 7
(`OWNER_RULING_no_manual_approval_20261130.txt:1-3`). N1 WATCHER-applied record, default off
(`OWNER_RULING_watcher_applied_record_20261130.txt:1`). diagnostics_level full from the loop
(`OWNER_RULING_evening_diagnostics_frontier_20261130.txt:2-5`). One combined proof for item 6 + K3
(`OWNER_RULING_land_auth_4c_fix4_and_batching_20261130.txt:2`). Tracked line: `docs/TODO_CONSOLIDATED.md:53`.

**Labels.** ALREADY RECORDED: item 6 scope and plan v4 (TODO `:53`); R3 Q1-Q4 as required gates (ruling above); record-only
requests, regime route and Step 0 hook not wired, BOOTSTRAP exit in item 7 (no_manual_approval `:1-3`; attack v2 N7, N8);
N1 content (ruling `:1`); diagnostics_level (ruling `:2-5`; TODO `:53`); K3 with item 6 (TODO `:53,:59`); landing-order
dependency (attack v2 N12). NEW: the built code; attack v2 B1, v3 R1 and their fixes; v3 N-a..N-e; v4 N-1..N-4; v2 N9
(a)-(d). CHANGES A RULING: none. Not searched: hosts beyond VM101, rigs, ser8 archives, the private repository, live run
state, project files outside the repository.

## Files under review (vs main `2eb65de`; `git cat-file -e` + `diff` of `git show 2eb65de:<path>`)

Code and tests (Alpha lands):

| sha256 | file | vs 2eb65de |
|---|---|---|
| 8276dc671ba53aaa8b7b766db1d2ea71f62b64dc4f9f806bd24a8a942bffce9a | agents/watcher_loop.py | NEW, 1917 lines |
| 6770509451bda412222fb63568d9aa1d3eeadcc9b945d0d0c92d6b22ee9b9cbf | agents/watcher_applied_record.py | NEW, 801 |
| 9e6bd859d31bbee1fd7c28f3334425f208a46d4ea54fddef3c5770391735f4f4 | agents/watcher_applied_types.py | NEW, 151 |
| 292674c9671e2f552157cc161b38118f35a8a98ed63393b2ffd24cecbeed684e | agents/watcher_regime_step0.py | NEW, 149 |
| 1ff8c2f7f098bcc19a16ee825a3ae83253f520b563f594067397bc2fac23f95a | agents/registry/parameter_registry.py | changed (13 diff lines) |
| aaa85cb5872062797d300184b01bb2c8c249366ff9cdadeed7116a30ccdc1044 | chapter_13_orchestrator.py | changed (171) |
| d51880be3e6b443bedba7e388a9afe75e4df451ac87985e213dd7f19d82f7fc1 | chapter_13_triggers.py | changed (109) |
| e00c77cc12b5edeb6fbe6a49d9beacbb6ee063686ae5f1482f33282d311f796a | pool_contract.py | changed (136) |
| d8e8f0fe3c4e61673b540ace415644c332c9e5b0feea49de079209b58c9b9ad0 | scripts/make_loop_workspace.py | NEW, 472 |
| 51cfe3687a5f82fe226a35412c1244c52d47ccdd823422683dce67c868ff1bbc | scripts/stage_release.py | NEW, 483 |
| 7931d3150202b53ffe271e5199270efca6ce4b3777a8c33ec2ff8c25934eebe5 | utils/rule_a_cap.py | NEW, 98 |
| 7879f9b2d9696101a44b83c16ebfed63657dc8a9af9ec0d54f8b41267a0aadac | utils/step1_search_ledger.py | changed (11) |
| 5f87b9d0ae2a9aa7450244a62fec257bf22e1a301da0cf48486abf7cffb5fb46 | tests/fixtures/loop_replay/loop_harness.py | NEW, 604 |
| 9012cd350d59754fcf133700f87a8b211c6fe52ccdf16dd2f88dca036f2a2f3a | tests/fixtures/loop_replay/observer/sitecustomize.py | NEW, 243 |
| fd818b32c452b6498b221afb5cab48c6e7bb25302cfd4130c7105c471b5fd667 | tests/fixtures/loop_replay/step_stub.src | NEW, 37 |
| 013d01a2ede187fde65df7c4bd40354671a7c586f5fd9fa5974744160e6d0215 | tests/test_c13_audit_result_g.py | NEW, 1099 |
| deee57f14120ad2a4d5636b79f7976450650140923dd6cd4eece270103badf5c | tests/test_loop_entry_replay.py | NEW, 600 |
| 7278bc8579b1f119d65cc41085a5f96c2cbef403feb0b15a01ce5c80465f23db | tests/test_loop_wiring.py | NEW, 534 |
| 845a5d3cfc6d04a8888d5e2a27427b74e5d31c302201f0e89aa766115ca23d02 | tests/test_outcome_known_k125.py | changed (6) |
| 5f20746a35f8d9e928041e8fe4bb9786ccdfb2d5b9e2edd28d885336f63133df | tests/test_registry_diaglevel.py | NEW, 214 |
| 7e241e4c40ec109c84bb451333ee67c1c2a5c2cc839f98d453147c33e7de1a97 | tests/test_stage_release_k3.py | NEW, 1058 |
| 10aedf31364664e471d68681409c8e4fe84c30015cf54c45ae21ec44660f817e | tests/test_step0_switches_item6c.py | NEW, 908 |
| 6bce8275fd8cc8f3468805183a2cc576fa503f2f018547d40a13ddc98dd9eeb6 | tests/test_step0_trse_repair.py | changed (24) |
| 381b64d09bf08db7ffb3ef75c95080afd03c23ffb3db8bf633a707e27795a2eb | tests/test_watcher_applied_record.py | NEW, 922 |
| 9f14fece7ef95e1f97f27bddb103ec1a922975cc094e777956ff909e6fbc0a48 | tests/test_watcher_loop_lane_a.py | NEW, 2119 |
| 7d3ae8b35557b7dfaf86cea9cdcbea0d6bbe5f5df4dcc1dc283556c957bfe100 | tests/test_why_report_flags.py | changed (63) |

**Owner by hand** (you review them; Michael lands them; `OWNER_BY_HAND.txt` of `_land_item6_v1`, still in force per the v4 file `:1`):

| sha256 | file | vs 2eb65de |
|---|---|---|
| ad0dda0d439b0abc941a6018c97c53255fdc85fd7a7af44b50573db0938832db | agents/watcher_agent.py | changed (90) |
| 4566f866db37bc331250752af24dd723525fe81142ed649aca4cfc3cee1ad534 | window_optimizer.py | changed (27) |
| df6c9d2d6d06a577cf05363df0002d1874d210b2c0801b19a3738b54b5e340a2 | window_optimizer_bayesian.py | changed (12) |
| 53e2d407ec5fbe7b1f90f44d298684c7f5c397fa2437209bf0c9dfcc3915df34 | window_optimizer_integration_final.py | changed (36) |
| 624a19b284fc55bf888f342d5bda22d3bab62297757f0a5cea46b522629887de | docs/drafts/item6_v1/manifest_fragments/reinforcement.default_params.json | NEW (to agent_manifests/, git add -f) |
| fdd132667cf37fdedba3f582782b272331becf215b74d2a20035018793668648 | .../manifest_fragments/prediction.default_params.json | NEW (same) |
| 17bc924d2ec24b6a98ec864595a57e607e987b115ca9e3a247ad1f3ad5abf1d9 | .../manifest_fragments/full_scoring.default_params.json | NEW (same) |
| 5cf335c472582898baf3530d5579d4ddbf39bceb875e09b41dfa0195162b5780 | .../manifest_fragments/README.md | NEW |
| fa3746760f5dd11ad407e821384bc24a524a692c6585c085c46956537449c447 | docs/drafts/item6_v1/lane_C/manifest_fragments/trse.json.fragment.json.txt | NEW |
| 880f11788d60d5d8497c87ba23e349850967916e6701695389596ca1c2d0bf64 | .../lane_C/manifest_fragments/window_optimizer.json.fragment.json.txt | NEW |

Evidence only (not code): every other `docs/drafts/item6_v1/*` and `docs/drafts/grading_v1/*` entry in FILES.txt (READY
reports, suite logs, probe outputs); all NEW vs `2eb65de`; sha256 in `SHA256SUMS`.

## The change in short

Plan v4 (`docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md`, main tree). `agents/watcher_agent.py` adds `--loop`,
`--approve-loop`, `--reject-loop` from `agents/watcher_loop.py` (`watcher_agent.py:4164-4165,4223-4224` in the candidate).
- **Lane A** (`agents/watcher_loop.py`, `tests/test_watcher_loop_lane_a.py`): one loop per workspace with a claim; each cycle
  runs [6] (predict, seal, grade); Chapter 13 child journalled like step children; decision and context hashed and bound;
  requests record-only; `--approve-loop` kept only as test hook and override (`watcher_loop.py:9`). READY `READY_ITEM6_LANE_A_20261130.md`.
- **Lane C** (Step 0 switches (a), (b); Rule A cap off; Step 1 search ledger): `agents/watcher_regime_step0.py`, `utils/rule_a_cap.py`,
  `utils/step1_search_ledger.py`, the three window_optimizer files. Step 0 hook NOT wired to the loop (item 7). READY `..._LANE_C_...`.
- **Lane D** (workspace maker, offline set, real WATCHER entry replay): `scripts/make_loop_workspace.py`, `tests/test_loop_wiring.py`,
  `tests/test_loop_entry_replay.py`, `tests/fixtures/loop_replay/`. READY `..._LANE_D_...`, probe `PROBE_OFFLINE_D_20261130.md`.
- **Lane G** (Chapter 13 JSON result with the selected grade, genesis, record-only settings): `chapter_13_orchestrator.py`,
  `chapter_13_triggers.py`, `tests/test_c13_audit_result_g.py`. READY `..._LANE_G_...`.
- **Lane N** (N1 WATCHER-applied record, default off): `agents/watcher_applied_record.py`, `agents/watcher_applied_types.py`,
  hunks in `watcher_agent.py`, `tests/test_watcher_applied_record.py`, `tests/test_why_report_flags.py`. READY `..._LANE_N_...`.
- **K3** (candidate pointer, stage-and-release tool, K1 items you set as due): `pool_contract.py`, `scripts/stage_release.py`,
  `tests/test_stage_release_k3.py`, `tests/test_outcome_known_k125.py`. READY `docs/drafts/grading_v1/READY_K3_20261130.md`.
- **Sync** (merge of lanes A and N in `watcher_agent.py`, interfaces I1-I10): READY `..._SYNC_...` sections 3-4.
- **diagnostics_level add-on**: registry Step 5 CHOICE `legacy|full`, default `legacy` (`parameter_registry.py`); allowlist entry
  (`watcher_applied_types.py`); loop passes `full` (`watcher_loop.py:69`); manifest fragment by hand. CLI default stays `legacy`
  (`meta_prediction_optimizer_anti_overfit.py:3374-3378`, unchanged). READY `READY_ITEM6_DIAGLEVEL_20261130.md`.
- **Fixes v3** (attack v2): B1 step list re-checked on every pin and in approve; N4 marker must name `execution_set_nodes`;
  N5 loop refuses to start `STEP5_DIAGNOSTICS_UNDECLARED`. READY `READY_ITEM6_FIX_B1_N4_N5_20261130.md`.
- **Fixes v4** (attack v3): R1 one binding check `decision_unbound` (`watcher_loop.py:362`) on every route that turns a saved
  decision into steps; N-a `require_step1_execution_set_declared` (`:332`, refuses `STEP1_EXECUTION_SET_UNDECLARED`); N-b params
  bound; N-c step hook re-checks the Step 5 declaration and argv (`step5_argv_problem`, `:350`). READY `READY_ITEM6_FIX_R1_NA_NC_20261130.md`.

All READY reports are in the candidate's `docs/drafts/item6_v1/`.

## Evidence

**Attacks** (agents that did not write the code), all in `/home/michael/tfm_worktrees/_read/`:
- `ATTACK_ITEM6_V2_20261130.md`: **1 BREAK** (B1, fixed in v3); notes N1-N13.
- `ATTACK_ITEM6_V3_20261130.md`: **1 BREAK** (R1, B1 residual on the resume route, fixed in v4); notes N-a..N-e.
- `ATTACK_ITEM6_V4_20261130.md`: **0 BREAK**; notes N-1..N-4. Probe P1 rerun on v4: rc 1, steps `[]`, STOPPED (v3: `[1, 6]`, COMPLETE).

**Suites, v4** (READY v4 `:78-86`; CPU, one run each; logs in `docs/drafts/item6_v1/fix_r1_na_nc/`): lane A 30/30 gates,
mutants 51/51 (50/51 full run + MA43 1/1 after a precondition fix, `:88-90`); entry replay 9/11 (E09, E28 NOT_BUILT, item 7),
mutants 8/9 (M_E43G_JOURNAL survives, equivalent on the live grader path by attack v2 N1); loop wiring 9/9, 10/10; registry
diaglevel 3/3, 3/3. **Suites, sync proof** (READY SYNC `:171-183`, files unchanged since except lane A/D): G 10/10, 17/17;
N 44/44; step0 switches 16/16; step0 repair 44/44; K3 13/13 + control, 20/20; k125 11/11, 15/15; grading link 62/62;
why-report 32/32; safety 21/21; switch check 15/15, 5/5. K3 own run: base 0/13 (required red), new 13/13, 20/20 (READY K3 `:169-170`).

**Not yet run:** the lead's combined fresh-copy proof (all suites, parallel lanes, each in its own clone) on the base after 4c.

## Questions

Allowed answers: NO OBJECTION / OBJECTION (LIVE or THEORETICAL) / SUGGESTION / NEEDS EVIDENCE.

- **Q1.** Do your R3 four LIVE points hold as built? Q1 second grader: G03, E43G, E44. Q2 selected grade and genesis: G09,
  G10, E42, E25. Q3 consumable pending request: E25, E20A. Q4 offline set: E41, plus v3/v4 checks G46, E41S. Gate list:
  `tests/test_loop_entry_replay.py:11-12`, `tests/test_watcher_loop_lane_a.py:106,115,208,238,242`.
- **Q2.** Loop requests are record-only and nothing routes to Steps 0/1 (regime route waits for item 7; v1 step lists are
  subsets of {3,5,6}; `decision_unbound` requires [6] when no approval). Is any LIVE route to Steps 0/1 left?
- **Q3.** N1 record (attack v2 N9): path settings stored as `{path_sha256, file_sha256}` only, so it cannot roll back a path
  setting; rows written after `Popen`, so a WATCHER kill in between leaves a child with no row. Before commit, or a recorded
  follow-up for item 7 safeguard (c)?
- **Q4.** Attack v4: N-1 a forged decision with no fixture behind it becomes approvable via the test hook; N-2 the hook checks
  the `--diagnostics-level` token, not the effective level (repeat flag, missing `--enable-diagnostics`); N-3 Step 1 manifest
  read at start and again at use. Each needs a hand edit inside the workspace. Before commit, or recorded follow-ups?
- **Q5.** diagnostics_level: CLI default stays `legacy`; the loop passes `full` and refuses to start
  (`STEP5_DIAGNOSTICS_UNDECLARED`) when `agent_manifests/reinforcement.json` lacks the key. Any objection?
- **Q6.** Landing order: `watcher_agent.py` (owner by hand) imports `agents/watcher_loop.py` on every start
  (`watcher_agent.py:4164`; attack v2 N12), so all item 6 files land in ONE commit with the owner-by-hand files. Any objection?
- **Q7.** Is there a LIVE objection to landing v4 once the combined fresh-copy proof passes?

Yardstick: plumbing gates only. Hit rate is measured by item 7's walk-forward against `k/1000` on unseen draws.
