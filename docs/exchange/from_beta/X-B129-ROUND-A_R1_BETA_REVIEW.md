# X-B129-ROUND-A · R1 · Beta review before commit · 2026-12-24

## Prior record

**Finding 1 · ALREADY RECORDED.** The request's prior record omits the landed B143 exit table. The earlier research does cite it (`R/prev/points/PRIOR_RECORD_b109_round_a.md:65–67`). It decides Q1. A safety halt before the first step leaves the approval pending and `--approve` exits 4. A halt after a step archives failure and exits 1. The older B143 limit also called A1 covers a **finished** run whose archive write fails. It does not cover consuming an unstarted request. See `docs/drafts/b143_b144_landing_20261222/READY_s527a.md:109–116,174–182`, `docs/TODO_CONSOLIDATED.md:425`, and the retry rationale in RF:3591.

I repeated the terms in request lines 9–20 over its listed files at the review base. Counts agree. I also searched those records and the drafts for B143, pre-step halts, pending approvals, `APPROVAL_HALT_EXIT_CODE`, named arguments and the new stop. I checked `CLAUDE.md:43–69`, `docs/TODO_CONSOLIDATED.md:411`, `docs/exchange/DEFERRED.md:40,42`, `docs/exchange/from_beta/X-B109-LIMITS_R1_BETA_REVIEW.md:52,63,71,73` and `docs/drafts/watcher_b109_20261210/ATTACK6_s220a.md:36–74`.

- **ALREADY RECORDED** — B129 items 3 and 5–10, C1, B1/G1/G2, A1/A2 and the stated limits. See `R/prev/points/OWNER_POINTS.md:6–26,30–43`, `R/attack1/ATTACK_s721a.md:35–63`, `R/fix1/DELTA_FOR_ATTACK.md:5–13`, `R/attack2/ATTACK_s731a.md:34–56,92–111`. RF means `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` on VM101. Its lines 4470–4480 match the supplied excerpt by SHA-256. The approval is **December 22, line 4478**, in the block headed at 4461. Line 4476 is the heading. The wording and scope are unchanged.
- **NEW** — Independent observations below on the approval routes, seven paired fault cases and the scope of the switch-off comparison.
- **CHANGES A RULING** — None proposed. Adding a search ID to P2(a) would require Michael's decision.
- **Not searched** — Other machines, services, live run state, datasets, pointers, draws and production ledgers. No review of B35, B119, Round B, item 11 or other launcher sections.

## Review snapshot

Read `~/tfm_worktrees/round-a-beta-r1-20261224` at `b7c5e937406c26d4aa9eed63fa8958b56e7a4204`. `R/` means `docs/drafts/loopback_round_a_beta_r1_20261224/` there. `W` below means `agents/watcher_agent.py` after all six diffs. Review clone `git status --porcelain` at first read and recheck

```text
 M agent_manifests/reinforcement.json
 M agents/registry/parameter_registry.py
 M agents/watcher_agent.py
 M agents/watcher_applied_record.py
 M agents/watcher_applied_types.py
 M docs/drafts/watcher_b109_20261210/attack5_s211a.py
 M docs/drafts/watcher_b109_20261210/attack6_aux_s220a.py
 M docs/drafts/watcher_b109_20261210/attack6_s220a.py
 M gate12_launch.sh
 M meta_prediction_optimizer_anti_overfit.py
 M tests/test_attack_s467a_b143_b144.py
 M tests/test_b35_step2_pin_default.py
 M tests/test_ch14_diag_land_defaults.py
 M tests/test_flag_model_binding.py
 M tests/test_r19_score_carryover.py
 M tests/test_step5_old_vmap_guard.py
 M tests/test_watcher_applied_record.py
 M tests/test_watcher_b109_loopback.py
 M tests/test_why_report_flags.py
?? docs/drafts/loopback_round_a_beta_r1_20261224/
?? scripts/gate12_coordinator_witness.py
?? tests/test_b119_attack_s548a.py
?? tests/test_b119_compare_k_folds.py
?? tests/test_gate12_b109_round_a.py
?? tests/test_s453a_b119_attack.py
?? tests/test_s463a_b119_attack.py
?? tests/test_s468a_b119_attack.py
?? tests/test_s477a_b119_attack.py
?? tests/test_s484a_b119_attack.py
?? tests/test_watcher_b109_round_a.py
```

Reply tree `74952394c6bab7cb41b2b538484d4bd4f6da1906`, before writing

```text
?? docs/exchange/to_beta/X-B129-ROUND-A_R1_ALPHA_REVIEW_REQUEST_loopback_round_a.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · A1, approval consumed before work | OBJECTION | THEORETICAL — The wrong archive requires loop-back enabled, and the reviewed configuration has it off. |
| Q2 · A2, seven undetected changes | SUGGESTION | — |
| Q3 · C1, process name | NO OBJECTION | — |
| Q4 · Earlier four points | NO OBJECTION | — |

**No LIVE objection to landing A-W with the switch off or to A-G in either position.** Keep A1 open against the existing B143 behavior before activation. I would include the small correction and its tests if the last fix round is used now. A2 alone does not justify holding either package. The owner decides. `watcher_policies.json:201–203`, `W:4582–4594,4642–4661`, `gate12_launch.sh:499–525`.

## Q1 · Preserve a safety-blocked approval when no work ran

I used the real CLI and test-mode approval poll with synthetic requests for Steps 1–3, no competing WATCHER, and the fixture child. I changed the stop condition immediately after the first window read. The poll column reports the request state, not its Boolean return.

| Stop | Child steps | CLI exit and request | Auto-approval poll |
|---|---|---|---|
| Safety false at loop top | none | 4, pending | pending |
| Halt file after lookup | none | 1, failed_by_cli | failed_by_watcher |
| Safety false after lookup, no file | none | 1, failed_by_cli | failed_by_watcher |
| Halt after lookup, complete search | none | 1, failed_by_cli | failed_by_watcher |
| Same halt after an executed Step 0 | 0 | 1, failed_by_cli | failed_by_watcher |

A separate CLI check with a skipped Step 0 also consumed the request with no child. After an actual Step 1 and search replacement, exit 1 and failure archival were correct. The poll dispatches here only under both test settings (`W:5239–5272`). These forced timings establish reachability only. Compare `R/attack2/logs/after_stop.txt:1–24`.

The first two safety checks carry the pending marker and error. The new read returns an error, but the consumer drops it and sets only `blocked_by` on a safety halt. Both approval readers then take the failure path. `step_started` is already true before the lookup. The existing work lists distinguish these cases. For a safety halt with both lists empty, propagate the error and `safety_start_blocked=True`. Keep the failure path after work, the direct safety exit 1, and the separate shutdown handling. No new code value or policy is needed. Check pending state, no failure notice, and one retry after clearing the block. `W:4038–4044,4311–4319,4471–4472,4571–4575,4585–4589,4609–4615,4642–4661,5287–5302,5426–5434,5822–5834,5891–5899`, `tests/test_attack_s467a_b143_b144.py:112–159`, `tests/test_attack_s478a_b143_b144.py:113–126`.

## Q2 · Tests worth adding

The 3/10 is the reported result for the two files' `test_gate` selection, not a result for every suite. I checked the runner and log, then ran the seven surviving edits individually in memory against the submitted code. All seven produced observable differences. These are suggested assertions for the existing fixture, with no take-over option. Use `at_first_look` to inject the event. `R/attack2/probes/faults.py:36–46,60–76`, `R/attack2/logs/faults_ten.txt:1–10`, `tests/test_watcher_b109_round_a.py:73–85,92–102,835–845`, `tests/test_watcher_b109_loopback.py:807–840`, `W:4290–4329,4446–4464,4653–4661`.

| Direct CLI fixture | Submitted behavior | With the individual fault |
|---|---|---|
| Shutdown | No child, exit 0 | F2 starts Step 1. F4 exits 1 without a child. |
| Failed safety check without file | No child, exit 1 | F3 starts Step 1 and still exits 1. |
| Ordinary start, halt file | No child, exit 1 | F5 starts Step 1 and still exits 1. |
| Active owner, halt file | Exit 3, refusal logged and one text | F6 exits 1 without either refusal signal. |
| Complete search, halt file | No child, exit 1 | F9 exits 0. |
| Prior fixture owner died after Step 1, halt file | Exit 1, `window_failed` and `loopback_skipped_stop` | F10 exits 1 without those two records. |

Prioritize the ordinary start and the Q1 approval checks. Exit status alone misses F2, F3, F5 and F10. F10 establishes a difference in the decision record. I did not establish permanent loss of a window.

## Q3 · L11 is a limit of P2(a)

The locked re-read compares the current owner with the supplied PID and kernel start time. A different live owner is refused. The same process can move to another selected search and still match. That is exactly the distinction demonstrated by the new-search test. With no running owner the ordinary start can proceed. The name establishes neither a particular search nor that the process is hung. Keep the operator warning and record L11. The earlier three-field brief does not override P2(a). `R/prev/a1/READY_s704a.md:15,23`, `R/prev/points/OWNER_POINTS.md:11–14`, RF:4478, `W:1141–1144,4060–4096,4149–4173,4236–4242,4293–4302,5535–5539`, `tests/test_watcher_b109_round_a.py:642–691,806–831`.

## Q4 · Disposition of X-B109-LIMITS R1

- **Finding 3 and Q9 answered.** P7 allows Step 0 first. The refusal now names work and returns a failure after an executed step or replacement. Both approval routes retain the work record and archive failure. A no-work ownership refusal remains exit 3 and pending. Q1 is a separate safety stop. L3 remains a qualification to P8 because an exception launching a child can look like a failed child. `W:1349–1357,3343–3348,3910–3920,4233–4259,4471–4472,4642–4648,5277–5295,5813–5834,5886–5899`, `tests/test_watcher_b109_round_a.py:176–235,240–288`.
- **Q6 answered for owner binding.** See Q3. A named claim does not serialize all ordinary starts or stop the old owner from resuming. L7, L11–L13 and N5 remain recorded limits. The last stop read also leaves the later timing gap in L20. `W:4077–4096,4311–4319,4642–4645`, `R/attack2/logs/owner_gap.txt:1–3`, `R/attack2/probes/probe_owner_gap.py:18–37`.
- **Finding 4 answered for section 5.** The witness checks exact local port, all reported holders, ancestry and WATCHER lifetime twice before returning success. Only its zero status permits release. Failure exits 1, stops the sampler and does not kill workers in this section. The never-bound case has its own test. L9 and L10 remain. A successful observation cannot guarantee continued ownership through the subsequent per-host writes. `gate12_launch.sh:466–475,499–525`, `scripts/gate12_coordinator_witness.py:30–110`, `scripts/gate12_sentinel_gate.py:370–398,422–429`, `tests/test_gate12_b109_round_a.py:263–325`.
- **Recorded wording issue N4.** The unscored case halts without replacement, but only the log gives the specific reason. P4 requested that reason in the operator text. I suggest naming it there when this branch is touched. `R/prev/points/OWNER_POINTS.md:19–22`, `R/attack1/ATTACK_s721a.md:62`, `W:4344–4366`, `tests/test_watcher_b109_round_a.py:308–317`.

## Evidence and additional finding

**2 · Switch-off comparison scope.** Four of 28 comparisons give the name only to the new parser. I repeated identical named arguments with the switch off. The pre-A parser returned 2 with no children. Round A accepted `--take-over-window 12:34`, ignored the take-over and ran fixture Steps 1–3, exit 0. This is the requested parser extension. Describe the 28 as equivalent behavior for corresponding invocations. The comparison does not establish identical handling of previously invalid arguments. `R/prev/brief/BRIEF_s704a.md:163`, `R/fix1/hand_landed_s727a.diff:475–483`, `W:5535–5539,5882–5885`, `tests/test_watcher_b109_round_a.py:1114–1117,1133–1157`.

**Ran** in a selective `git archive HEAD` scratch tree under `/tmp` with applied files and the torch environment. All 43 request hashes and eight supplied checksum manifests matched. I also replayed the four B119 diffs, A-G then A-W, verified all 11 listed outputs, compared the hand pair byte for byte, and matched the test undo to pre-A WATCHER (`27bb23b735a632c9d742d3fa861cc713255cf15c2fed2d27d20cfee86b3089a9`). Request SHA-256 `6330b4b6e41ef45faec5523a85ac221953fc2d23b70dd7dceeb2e560f1c362b8`. The request's lines 74–84 and 94–125 identify the inputs. `git diff --check` and `bash -n gate12_launch.sh` were clean.

- `tests/test_watcher_b109_round_a.py` — 117 passed. Five selected B143 F4 and daemon retry tests passed. Independent fixtures are described above.
- `tests/test_gate12_b109_round_a.py` — 33 passed, **8 UNAVAILABLE**. Four listener cases and their four mutants failed at fixture socket creation with EPERM (`:36–39,85–116`). Separately, with synthetic `ss` output and real local process ancestry, I measured 0 for a grandchild, 11 for foreign and mixed holders including a shared descriptor, 13 for empty and 10 for an exited uncollected WATCHER. These checks do not exercise real socket discovery.
- **Read only** — Alpha's full Gate 12 results (`R/fix1/READY_s727a.md:86`, `R/attack2/ATTACK_s731a.md:133`), earlier attacks, race matrix, other regression results and exclusions. No real pipeline step, launcher, coordinator, worker, fleet or notification ran. No claim about event frequency or learning performance.
