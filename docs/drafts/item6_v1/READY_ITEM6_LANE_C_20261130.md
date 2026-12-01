# READY · Item 6 lane C · Step 0 (TRSE) switches a and b · 2026-11-30

Team Alpha build agent s23c, lane C of plan v4 §8. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261130-171445-s23c_item6C` = main `2eb65de` (K1+K2+K5 landed).
Nothing was committed, pushed or launched. No GPU, rig, ssh, network, relay, WATCHER run or pipeline.
Synthetic draws only; no draw value was printed. Every line number below is this worktree unless it
names `2eb65de`.

## Prior record

### 1. Searches run (read only)

```
/bin/grep -rlniE "rule.a.cap|rule_a_cap|Rule A cap" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* \
  docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md \
  docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/item6_v1 docs/drafts/step0*
/bin/grep -rlniE "regime.step0|regime_step0|switch \(a\)|switch a"   (same scope)
/bin/grep -rniE "step 0|trse" docs/LEADS.md docs/BACKLOG.md
/bin/grep -rlniE "TRSE.*(switch|Rule A)" docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_*
git grep -n -i "rule a\|rule_a\|Rule A\|short_persistence" -- '*.py'   (who reads the cap)
git grep -n "min(32" -- '*.py'
```
Read in full: plan v4 §3.2a, §3.3, §4-§8, §10; Beta X-ITEM6-PLAN R3 (all), R1/R2 (Step 0 lines);
X-OUTCOME-K125 R1 (no Step 0 content); owner rulings `OWNER_RULING_item6_questions_20261130.txt`,
`_item6_build_after_r3_`, `_no_manual_approval_`, `OWNER_DIRECTION_step0_before_item6_20261128.txt`
(main tree `logs/e2e_session/`, read only); CLAUDE.md "The learning loop".

### 2. Documents that decide, schedule or record the subject

| Document | Where | What it says |
|---|---|---|
| `docs/TODO_CONSOLIDATED.md` | `:181` | the two switches, default today's behaviour, independent; (a) must really recompute; (b) honoured in both Rule A paths; "with each search record the Step 0 settings, context identity, the bounds that applied and the search identity"; OWNER (using (b) changes S122 policy) |
| `docs/TODO_CONSOLIDATED.md` | `:38`, `:52`, `:180` | Step 0 repair landed `435a46b`; item 6 row includes switches (a), (b) |
| plan v4 | §4 rows `--regime-step0`, `--rule-a-cap`; §6.1 L09, L16, L28; §8 lane C; §10 | where, defaults, gates |
| Beta X-ITEM6-PLAN R1 | `:76` | prove Step 0 recomputes on the approved route; cap switch independent, both paths |
| Beta X-ITEM6-PLAN R3 | Q4 (L28 paragraph) | Step 0 stub dispatch + handoff; "the owner's real recomputation requirement still needs evidence from the real Step 0 path" |
| `docs/exchange/sync/1_BETA_REQUEST_SEQUENCE_20261129.md` | `:65` | "Independent Rule A cap control" in item 6 scope |
| `docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md` | `:166`, `:262`, `:453` | switches inside item 6; using (b) is an OWNER decision |
| `docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md` | `:190-191` | "Rule A cap as a switch ... a flag with the current behaviour as baseline" |
| `OWNER_RULING_no_manual_approval_20261130.txt` | item 1 | regime route waits for item 7 → switch a default off, plumbing only |

### 3. Labels

| Item | Label |
|---|---|
| Switch b `--rule-a-cap`, both paths, recorded | ALREADY RECORDED (TODO `:181`, plan §4) — built here |
| Switch a `--regime-step0` hook | ALREADY RECORDED (TODO `:181`, plan §4, F31) — built here as a hook |
| `force_steps={0}` alone does NOT make Step 0 recompute: `trse_step0.py:841-858` skips a fresh context unless `--force`, and WATCHER passes `force` only if `agent_manifests/trse.json` declares it (`agents/watcher_agent.py:1052-1055`) | **NEW** (plan v4 §4 "Step 0 forced (F31)" covers only WATCHER's check) |
| `tests/test_step0_trse_repair.py` G3 pins `trse.json` and `window_optimizer.json` equal to their base, so any owner-landed key reds it | **NEW** (amended here, exact delta only) |
| `docs/drafts/**.json` is git-ignored (`*.json`), so manifest fragments named `.json` are invisible | ALREADY RECORDED (memory "tool grep ignores .json"); fragments named `.json.txt` here |
| Using `off` on a counted run | ALREADY RECORDED as OWNER (TODO `:181`); not decided here |
| Per-search record of context identity, bounds applied, search identity | ALREADY RECORDED (TODO `:181`); only partly built (Open items 3) |

CHANGES A RULING: none.

### 4. Not searched

The host beyond this worktree and the read-only main-tree `logs/e2e_session/` rulings; ser8 archives; the
private repository; project files not in the repository; other item 6 lane worktrees (A, B, D, G, N).

## 1. What was built

### Switch b: `--rule-a-cap on|off` (default `on`)

`on` runs today's code; nothing new runs, nothing new is printed or written. `off` leaves the Rule A text
untouched (it is pinned byte-for-byte by `tests/test_step0_trse_repair.py` G9-diff), then puts the
window_size ceiling back to the value it had just before Rule A, in both paths, prints one line, and records it.

| File | Lines | What |
|---|---|---|
| `utils/rule_a_cap.py` (new) | `:38-46` | `validate_rule_a_cap`: None → `on`; only exact `on`/`off`; anything else refused |
| | `:49-65` | `lift_rule_a_cap`: restore pre-Rule-A ceiling, print, return record |
| | `:68-77` | `run_record` for results / `optimal_window_config.json` |
| | `:80-103` | `search_space_tag`, `search_mismatch` (search arms) |
| `window_optimizer_bayesian.py` | `:645-647` | capture ceiling before Rule A |
| | `:690-697` | single-process path: lift when `self._rule_a_cap` is set (set only when off) |
| `window_optimizer.py` | `:498-501` | `BayesianOptimization.search` forwards `_rule_a_cap` (same seam as `_window_anchor_domain`) |
| | `:820` | `run_bayesian_optimization(..., rule_a_cap='on')` keyword-only, hop 2 |
| | `:894-896` | validator |
| | `:1065-1067` | passes `rule_a_cap='off'` to `optimize_window` ONLY when off (default call unchanged) |
| | `:1130-1133` | `optimal_config['rule_a_cap']` ONLY when off |
| | `:1793-1799` | `--rule-a-cap {on,off}` default `on` |
| | `:1969-1972` | `--rule-a-cap off` with `--config-file` refused rc 2 (that route runs no Rule A) |
| | `:2192` | CLI → `run_bayesian_optimization` |
| `window_optimizer_integration_final.py` | `:2743` | `optimize_window(..., rule_a_cap='on')`, hop 3 |
| | `:2810-2821` | validator; with a Step 1 search, refuse the other arm (`Step1SearchPreflightError`) before any study, fork or sieve |
| | `:3014-3015` | partition path: capture ceiling before Rule A |
| | `:3063-3069` | partition path: lift when off (fork child of `optimize_window`, reads its `rule_a_cap`) |
| | `:3466-3468` | NP2 results record when off |
| | `:3701-3704` | `strategy._rule_a_cap = 'off'` ONLY when off |
| | `:3797-3801` | single-process results record when off (with the study body's effect record) |
| `utils/step1_search_ledger.py` | `:279-289` | `search_space.rule_a_cap = "off"` ONLY when off (own search id and digest); bad value → `Step1SearchRefused` |

### Switch a: `--regime-step0 off|on` (default `off`), a hook for lane A

`agents/watcher_regime_step0.py` (new). It starts nothing by itself.

| Lines | What |
|---|---|
| `:32-39` | choices, default `off`, `FULL_PIPELINE_ACTION = "full_pipeline"` (pinned equal to `TriggerAction.FULL_PIPELINE.value` by C-A0), `STEP0_FORCE_PARAM = "force"` |
| `:46-53` | `add_regime_step0_argument(parser)` for lane A's `--loop` argparse |
| `:56-61` | `validate_regime_step0` |
| `:73-79` | `step0_force_declared(manifests_dir)`: the Step 0 manifest declares `force` |
| `:82-113` | `plan_regime_steps(steps, *, action, regime_step0, manifests_dir)` → `{steps, force_steps, step_params, record}`. Off, or any action but full_pipeline: unchanged. On + full_pipeline: `[0] + steps` (once), `force_steps={0}`, `step_params={0: {"force": True}}`; refuses (`RegimeStep0Error`) when `trse.json` lacks `force` |
| `:126-151` | `step0_snapshot(path)` / `step0_handoff(before, path)`: sha256 and `context_identity` before/after; `recomputed` only when the file changed AND `generated_utc` changed |

**Exact call for lane A's regime route** (`agents/watcher_loop.py`, not edited here):

```python
from agents.watcher_regime_step0 import (add_regime_step0_argument, plan_regime_steps,
                                         step0_snapshot, step0_handoff, RegimeStep0Error)
# argparse, beside the other --loop* flags in agents/watcher_agent.py:
add_regime_step0_argument(parser)                       # --regime-step0 off|on, default off
# in the cycle, after Chapter 13 decided the action and its step list:
plan = plan_regime_steps(steps, action=decision_action,      # TriggerAction or its .value
                         regime_step0=args.regime_step0,
                         manifests_dir=agent.config.manifests_dir)   # RegimeStep0Error -> STOPPED
agent.config.force_steps = set(agent.config.force_steps or ()) | plan["force_steps"]
cycle_record["regime_step0"] = plan["record"]
for step in plan["steps"]:
    params = {**params_for(step), **plan["step_params"].get(step, {})}
    if step == 0:
        before = step0_snapshot(trse_context_path)       # the path Step 0 writes
    result = agent.run_step(step, params)
    if step == 0:
        h = step0_handoff(before, trse_context_path)
        cycle_record["step0_handoff"] = h
        if not h["recomputed"]:
            ...  # STOPPED step0_not_recomputed (do not run Step 1 on the old context)
```
The plan's L09/L28 normal-entry gates for this call belong to lane D.

### Manifest fragments (owner hand-lands; not applied in the worktree)

`docs/drafts/item6_v1/lane_C/manifest_fragments/trse.json.fragment.json.txt` (`"force": false`, last in
`default_params`) and `window_optimizer.json.fragment.json.txt` (`"rule_a_cap": null` in `default_params`,
`"rule-a-cap": "rule_a_cap"` in `actions[0].args_map`, a `param_docs` entry). Named `.txt` because
`*.json` is git-ignored. Why they keep today's argv: WATCHER omits a `False` bool and a `None` value
(`agents/watcher_agent.py:2606-2615`); `force` is not a Step 0 identity key (`agents/watcher_agent.py:1003`).

### G3 amendment

`tests/test_step0_trse_repair.py:678-702`: G3 now accepts the manifests as they are, or with exactly the
lane C keys (same order); anything else still reds. Without this, the owner's landing of the fragments
would red G3.

## 2. Gates

Suite `tests/test_step0_switches_item6c.py` (new, 16 lines of verdict: 15 gates + hygiene). Control =
`2eb65de` loaded by `git show`. Red-on-old = the suite run in a clone with the five code files at `2eb65de`
and the two new modules removed (`logs`: `red_on_old.log`, lane dir). Mutants: one clone each, one planted
change, only the gates named run (`mutants/mutants.json`, `run_mutant.sh`, `M*.result`, lane dir).

| Gate | Shows | Red on `2eb65de` | Mutant killed |
|---|---|---|---|
| C-B0 | validator: None/on/off; 8 bad values refused | FAIL (no module) | M04 (via C-B3) |
| C-B1 | single path through the wrapper seam: off → [6,50] after Rule A said 32; OFF line; record `{rule_a_narrowed: True, 32, 50}`; Rule-A-false context recorded not narrowed | FAIL ([6,32]) | M01 lift removed; M02 seam removed |
| C-B2 | partition block (fork child, live AST extract): off → [6,50] with `[TRSE][P1] Rule A cap OFF`; on → [6,32] | FAIL ([6,32]) | M03 guard `if False` |
| C-B3 | **default parity**: both paths, 3 contexts + none: bounds and every `[TRSE]` line equal to control; presented search config (digest `cafb6c2e41ed…`) equal for absent / null / `on` | PASS (parity, by design) | M04 default flips to off |
| C-B4 | off opens its own search (key + new digest); bad values refused; mismatch both ways | FAIL (no module) | M06, M08 |
| C-B5 | real `optimize_window` (stub search ctx): both mismatches refused before the next call; matches pass; `bogus` refused | FAIL (TypeError: unknown kwarg) | M06, M07 |
| C-B6 | real `window_optimizer.main()` (exec set, dataset gate, rbo stubbed): default → `rule_a_cap='on'`, `--rule-a-cap off` → `'off'`; bad value / `--config-file` rc 2 | FAIL (kwarg absent) | M09 CLI default off |
| C-B7 | TEXT gate (weaker; the full run needs a fleet): seam, both results records and `optimal_config` record assigned only under `rule_a_cap == 'off'`; hop 2 only via the off-only dict | FAIL | M05 seam always set |
| C-A0 | validator, argparse default off, action constant = `TriggerAction.FULL_PIPELINE.value` | FAIL (no module) | M15 default on |
| C-A1 | off/absent: identity for full_pipeline, learning_loop, step_6_only, None | FAIL | M15 |
| C-A2 | on: full_pipeline → [0..6], force {0}, `{0: {force: True}}`; 0 not doubled; [6], [3,5,6] unchanged | FAIL | M10, M11, M13 |
| C-A3 | on refuses when `trse.json` has no `force` (today's manifest) | FAIL | M12 |
| C-A4 | real `WatcherAgent.run_step(0)` (runner stubbed), prior context written by real Step 0 and made old: off → skipped, no dispatch; on → one dispatch with `--force` | FAIL | M10, M11 |
| C-A5 | **real Step 0 path**: the argv WATCHER builds under `--force-step 0` alone runs real `trse_step0.py` → "Context is fresh", file unchanged, `recomputed=False`; the switch-a argv → recomputes, new `generated_utc`, same dataset and params, `recomputed=True` | FAIL | M10, M14 |
| C-A6 | measurement, not a red gate: what forced Step 0 writes vs today (§4) | PASS (fact about today's script) | none (measures unchanged code) |
| G3 (amended) | manifests = base, or base + exactly the lane C keys | PASS (parity) | — (shown green with fragments applied, lane 2) |

Red on old: **13 of 15 gates red**; the two green are C-B3 (parity, proven by M04) and C-A6 (measurement).
Mutants: **15 planted, 15 killed** (each target gate FAIL; `M*.result`).

Runs on the candidate (2 lanes, own clone each):

| Lane | Suite | Result |
|---|---|---|
| 1 as built (`cand_final`) | `tests/test_step0_switches_item6c.py` | 16/16 PASS |
| 1 | `tests/test_step0_trse_repair.py` | 44/44 PASS (G1, G3, G9-diff green) |
| 2 fragments applied (`cand_frag`) | `tests/test_step0_switches_item6c.py` | 16/16 PASS |
| 2 | `tests/test_step0_trse_repair.py` | 44/44 PASS (G1 exact Step 0 argv with `force: false` landed; G3 green) |
| G3 negative | fragments + a stray `default_params.stray` in `window_optimizer.json`; separately `force: true` in `trse.json` | G3 FAIL both times (amendment admits only the exact delta) |

An earlier worktree run of `test_step0_trse_repair.py` was 43/44: the one FAIL was HYGIENE
(`tests/__pycache__`), written by my own side import during the run; removed, and both clean runs above
replace it.

Not run (rule: run only suites touched): `tests/test_step1_search_record_stage1.py`,
`tests/test_chapter1_p0_corrections.py`, `tests/test_step1_screen.py:580-588` and
`tests/test_window_anchor_brief2.py:460` (both inspect the signatures of `run_bayesian_optimization` and
`optimize_window`, which gained a last keyword). For the lead's fresh-copy proof.

## 3. Default byte-identity proof

- Both Rule A paths: C-B3 (bounds and every `[TRSE]` line equal to `2eb65de`, Rule-A-true, false, low
  confidence, no context). Rule A text byte-identical: step0 suite G9-diff (green in both lanes).
- `optimize_window` is called with the same kwargs by default (C-B7: `rule_a_cap` only in the off-only
  dict); the study object gets no attribute; results / `optimal_window_config.json` get no key (C-B7, C-B1
  `record is None` on default via C-B3).
- Step 1 search config and digest unchanged for absent / null / `on` (C-B3); with the manifest fragment
  `null` is omitted from argv (`agents/watcher_agent.py:2613-2615`, read, not run for Step 1).
- Step 0 argv: step0 suite G1 checks the exact argv against the live manifest; green in lane 2 with
  `"force": false` applied, so the landed key changes nothing.
- Switch a off: C-A1 (identity for every action).

## 4. Questions the brief asked

**Does anything else read the Rule A cap?** Production readers are only the two sites
(`window_optimizer_bayesian.py:661-673`, `window_optimizer_integration_final.py:3041-3051`). Others,
none on a run path: `scripts/step0_landing_refresh.py:636-639` restates the Rule A inputs for its own
after-check (log only, "restated here for the check only"; it does not apply the cap, so `off` does not
concern it); `docs/window_optimizer_integration_final.py:870-905` (stale copy, ruled leave alone
2026-07-31); `apply_s139_window_max_50.py`, `apply_s139b_trse_partition_fix.py` (historic patch scripts);
`trse_calibration_probe.py`, `trse_step0.py` produce `regime_type`, they do not read the cap;
`chapter_13_triggers.py:455` is the FULL_PIPELINE → [1..6] list the hook prepends 0 to.

**Does Step 0 write anything when forced that today's default path does not?** Measured (C-A6, real
`trse_step0.py`, synthetic draws): on a fresh context the default writes nothing; forced writes
`trse_context.json` only — the same set a stale default run writes. By reading (`trse_step0.py:904-918`,
`trse_context_io.py:368-377`, `:280-283`): it also creates the empty lock file beside the context if absent,
and appends to `<context>_confirmed_windows.json` only if the old context holds `confirmed_windows` not yet
carried — both are also what a stale default run does. So no new kind of write; the change is that forced
Step 0 writes on a context that would otherwise have been kept, and it replaces `timestamp`,
`elapsed_seconds` and `context_identity.generated_utc` even when the regime fields come out equal.

## 5. R3 LIVE points

Lane C owns none of the four R3 LIVE points (Q1 second grader, Q2 JSON result / genesis, Q3 cwd fallback,
Q4 zero-node manifest). Inside Q4, the L28 paragraph asks for evidence that Step 0 really recomputes on
the real Step 0 path. C-A4 + C-A5 supply it at unit level: WATCHER's real `run_step(0)` builds the argv
under the switch, and the real `trse_step0.py` recomputes with it, while `--force-step 0` alone does not.
Not shown here: the normal-entry, fleet-offline L28 run (lane D; Q4's offline precondition is lane D's).

## 6. Open items

1. **Owner:** land the two manifest fragments (owner-by-hand set) — switch a `on` refuses without the
   `trse.json` key (C-A3), and WATCHER drops `rule_a_cap` without the Step 1 key. Using `off` on a
   counted run changes the S122 Rule A policy (TODO `:181`).
2. Lane A: wire the call in §1 into the regime route; the route itself waits for item 7.
3. Partly built: TODO `:181` "with each search record the Step 0 settings, context identity, the bounds
   that applied and the search identity". Built: the cap setting in the search record (when off), the
   results record with the single-path effect, and `step0_handoff` (context identity before/after) for
   `cycle.json`. Not built: context identity and applied bounds inside the Step 1 search record; the
   per-partition effect in the NP2 results record (each partition prints its own line only).
4. Not built: arm separation for the Optuna study and the D6.2 checkpoint (the skip-delivery switch has
   both, `window_optimizer_integration_final.py:1000-1020`, `:1780-1847`). A `--study-name` +
   `--resume-study` or `--resume-checkpoint` run with the other cap setting is not refused unless it
   names a Step 1 search. UNVERIFIED whether WATCHER can reach that combination.
5. `utils/rule_a_cap.py:31` `RULE_A_CAP_RESULT_KEY` is declared but the record sites use the literal key.
6. Effect on hit rate: UNAVAILABLE. Whether `off` changes pools' hits over `k/1000` on unseen draws needs
   a walk-forward comparison of the two arms (item 7's gate), not this build.

## 7. Landing file list

| File | sha256 | Kind |
|---|---|---|
| `agents/watcher_regime_step0.py` (new) | `292674c9671e2f552157cc161b38118f35a8a98ed63393b2ffd24cecbeed684e` | switch a hook (WATCHER class) |
| `utils/rule_a_cap.py` (new) | `7931d3150202b53ffe271e5199270efca6ce4b3777a8c33ec2ff8c25934eebe5` | switch b shared module |
| `utils/step1_search_ledger.py` | `7879f9b2d9696101a44b83c16ebfed63657dc8a9af9ec0d54f8b41267a0aadac` | search record key when off |
| `window_optimizer.py` | `4566f866db37bc331250752af24dd723525fe81142ed649aca4cfc3cee1ad534` | Rule A file (owner-by-hand per plan §5) |
| `window_optimizer_bayesian.py` | `df6c9d2d6d06a577cf05363df0002d1874d210b2c0801b19a3738b54b5e340a2` | Rule A file (owner-by-hand per plan §5) |
| `window_optimizer_integration_final.py` | `53e2d407ec5fbe7b1f90f44d298684c7f5c397fa2437209bf0c9dfcc3915df34` | Rule A file (owner-by-hand per plan §5) |
| `tests/test_step0_switches_item6c.py` (new) | `10aedf31364664e471d68681409c8e4fe84c30015cf54c45ae21ec44660f817e` | gates |
| `tests/test_step0_trse_repair.py` | `6bce8275fd8cc8f3468805183a2cc576fa503f2f018547d40a13ddc98dd9eeb6` | G3 amendment |
| `docs/drafts/item6_v1/lane_C/manifest_fragments/trse.json.fragment.json.txt` (new) | `fa3746760f5dd11ad407e821384bc24a524a692c6585c085c46956537449c447` | owner applies to `agent_manifests/trse.json` |
| `docs/drafts/item6_v1/lane_C/manifest_fragments/window_optimizer.json.fragment.json.txt` (new) | `880f11788d60d5d8497c87ba23e349850967916e6701695389596ca1c2d0bf64` | owner applies to `agent_manifests/window_optimizer.json` |
| `docs/drafts/item6_v1/READY_ITEM6_LANE_C_20261130.md` (new) | this file | report |

Each sha256 was checked equal to the copy in the proven clone `cand_final` (clones since removed to free disk; logs kept). Evidence kept outside the
repo, lane dir `/home/michael/agent_lanes_20261130/s23c_item6C/`: `logs/` (`red_on_old.log`,
`cand_final_*.log`, `cand_frag_*.log`, `mutants_xargs.log`), `mutants/` (`mutants.json`, `run_mutant.sh`,
`M01..M15.log/.result`). Not in `/tmp`; not cited by a tracked record until the lead copies them.

Owner-by-hand: the two manifest fragments (applied to `agent_manifests/`) and the three Rule A files (plan v4 §5 lists "Rule A files" in the owner-by-hand landing set). The rest is ordinary
landing after attack, lead proof and Beta pre-commit review (WATCHER/launch path class:
`agents/watcher_regime_step0.py`, the Step 1 child files).
