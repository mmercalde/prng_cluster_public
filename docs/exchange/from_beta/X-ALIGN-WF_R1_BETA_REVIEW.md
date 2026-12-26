# X-ALIGN-WF · R1 · Beta review before commit · 2026-12-26

Read base `e1cc0bec661c720add80a435b88f0e83f7f96bd5` in both checkouts. Scope is correction 1 only. The review copy is `/mnt/scratch/beta_copies/align-wf-r1-20261226`. Code references below are to that copy unless marked base. Record paths beginning with `rec/` are under its `docs/drafts/align_wf_beta_r1_20261226/`.

Main `git status --porcelain` at first read

```text
?? docs/exchange/to_beta/X-ALIGN-WF_R1_ALPHA_REVIEW_REQUEST_walk_forward_vote_own_draw.md
```

Review copy `git status --porcelain` at first read

```text
 M agents/retrain_check.py
 M scripts/diagnostics/e2e_grader.py
 M scripts/diagnostics/e2e_vote_harness.py
 M tests/fixtures/wf_gate/attack/attack_wf.py
 M tests/fixtures/wf_gate/u2/fake_wf.py
 M tests/test_e2e_grader.py
 M tests/test_e2e_vote_ordering.py
 M tests/test_grading_link.py
 M tests/test_retrain_histories.py
 M tests/test_step1_screen.py
?? docs/drafts/align_wf_beta_r1_20261226/
```

## Prior record

1. **ALREADY RECORDED — Governing sources missing from the request's account.** The owner log authorizes the build, reserves landing to Michael and requires independent verification by date and session (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:7936-7940`). The earlier grader request already raised the same-day cutoff problem (`docs/exchange/to_beta/X-E2E-GRADER_R1_ALPHA_REVIEW_REQUEST_grader_first_form.md:118-128`). `docs/BACKLOG.md:104-116` distinguishes publication order from generator semantics. `docs/TB_RULING_S176_WATCHER_KPI.md:720-727` excludes the target and later draws. WP-3 binds the target, cutoff and configuration (`docs/CLAUDE_CODE_INSTRUCTIONS_BINDING_ADDENDUM_BETA_R1_20261113.md:130-135`). These support correcting the evaluation join while preserving the published history.

- **Searches.** Repeated Alpha's six terms against its tracked document set at `b749211`. Counts in request order were 1, 8, 21, 19, 27 and 15. The filesystem also contains `docs/CHAPTER_4_FULL_SCORING.md.bak` matching `combined.index`. Searched the rulings, proposals, chapter audits, TODO, exchange and local owner rulings for ordering, alignment, cutoffs and exposure. Traced `combined_index`, grader and harness consumers in Python. Read `CLAUDE.md:68-98` on the learning loop.
- **ALREADY RECORDED.** Item 26 and the historical mismatch are covered by `docs/TODO_CONSOLIDATED.md:620` and `rec/PAGE_s894a.md:37-54`. B203 at `docs/TODO_CONSOLIDATED.md:590` tracks the gate's first case. **NEW** here is the independent synthetic evidence below. **CHANGES A RULING** — none of Michael's. Q5 corrects Beta's earlier wording.
- **Not searched.** Remote or private copies, machines, run state, real datasets, unrelated drafts and full repository history.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Vote and outcome pairing | NO OBJECTION | — |
| Q2 · Unseen draws on the reviewed paths | NO OBJECTION | — |
| Q3 · Item 26 equivalence | NO OBJECTION | — |
| Q4 · Refusal at an edge | NO OBJECTION | — |
| Q5 · Meaning of the combined index | NO OBJECTION | — |

**Q1.** For unique ISO-date and session keys, both sides now use midday before evening, including files that alternate storage order or have single-session dates. The harness permutes identities and available values together. The grader sorts whole triples, checks both identity fields, then reads the outcome from that same triple. It rejects duplicate identities. See `docs/DAILY3_CONSUMER_CONTRACT_v1.md:74-75,95`, `pool_contract.py:118,271-273`, `scripts/diagnostics/e2e_vote_harness.py:794-799,1219-1227,1314-1321` and `scripts/diagnostics/e2e_grader.py:329-342,528-539,1199-1210,1233-1236`.

I found no second raw-row outcome join in the driver or gate. The driver ranks against the grader's drawn value. The gate pairs complete graded arms by index and takes their hits. The miss and attribution readers take outcomes from graded rows. See `scripts/diagnostics/e2e_walk_forward.py:2859-2873`, `agents/walk_forward_gate.py:1836-1876`, `scripts/diagnostics/e2e_miss_report.py:554-581` and `scripts/diagnostics/attribution_cycle.py:529-543`.

**Q2.** Sealed values are discarded at load. The supplied histories must match the raw prefix before permutation. An accepted seal contains exactly the earliest draws, and later positions receive `None`. The driver sets seal and cutoff to the origin. The gate rejects a search horizon inside the slice. See `scripts/diagnostics/e2e_vote_harness.py:270-316,1181-1205,1221-1227`, `scripts/diagnostics/e2e_walk_forward.py:2697-2704,2736-2741,2804-2809`, `agents/walk_forward_gate.py:820-825,883` and `utils/search_horizon.py:492-506`.

**Limit already recorded in `rec/ATTACK_s903a.md:24,33`.** A standalone grader trusts the declared upstream index. I reproduced this with an evening-only pool file, grade range `[4,20)`, and unseen index 5. On an evening-first date, raw row 4 is chronological target 5. The grader accepted that evening. If the caller actually used five **file rows**, it already saw the target. With the full pool file, both session views refused target 4 before filtering. The driver passes the full file and sets the unseen index to the origin. The gate grades all sessions. This is a declaration risk outside those paths, with no evidence of a sealed value reaching a vote. See `scripts/diagnostics/e2e_grader.py:28-37,517-539,622-634`, `scripts/diagnostics/e2e_walk_forward.py:2820-2847` and `agents/walk_forward_gate.py:1753-1762,1799-1800`.

**Q3.** The old reader validated the file-order name and returned the ordering under the chronological key. The new reader validates that chronological key directly. Both assign the same scores to the same key. The holdback still expands by one when necessary, and comparison uses only the requested targets. Equality concerns votes, not serialized records or hashes. See base and patched `agents/retrain_check.py:553-564`, patched `:433-441,531-539,663-669` and `scripts/diagnostics/e2e_vote_harness.py:507-515,956-981`.

**Q4.** Prefix membership is the right test. Cutting after midday is safe if midday came first. Cutting after a stored evening while its earlier midday is still beyond the edge is unsafe. The harness checks seal and block boundaries. The grader also checks both frequency boundaries. The gate retains its stricter whole-date rule. See `scripts/diagnostics/e2e_vote_harness.py:1221-1227`, `scripts/diagnostics/e2e_grader.py:805-818,1200-1205` and `agents/walk_forward_gate.py:405-413,1183-1191`.

**Q5.** Yes on the vote number. I withdraw the implication in `docs/exchange/from_beta/X-E2E-GRADE_R1_BETA_REVIEW.md:34,51,65` that file row `t` identifies its draw. Use the zero-based count of preceding draws across both sessions. Bind that vote to the date and session at position `t` in time. Filtering to midday for a report leaves the count unchanged. This describes the existing replay convention (`prediction_generator.py:1239-1248,1307`, `scripts/diagnostics/e2e_vote_harness.py:770-775,794-799`). It makes no claim about the source process. Leave the historical figures as recorded.

## Independent evidence and limits

- Verified the ten before-hash prefixes and after hashes and all six record hashes against request lines 69–87. The review copy's entire `git diff` hashed to `1632169e5fcf6c836b9b5358b2e128a65ee67d5ec4e5d773a54175a14e17da30`, matching `package_c1.diff`. `git diff --check` passed.
- Ran temporary CPU-only Python checks in the torch environment. Enumerated all 64 three-date combinations of midday only, evening only and both orders. Used the harness loader, extracted permutation block, history and target functions with nonnumeric sealed placeholders. All 593 valid boundary combinations passed and 439 unsafe combinations refused. All 1,052 histories and targets matched an independently constructed chronological sequence.
- Ran the grader through `tests/test_e2e_grader.py:83-153` with synthetic pools, one process and provenance off. Allowed temporary output under `/tmp` in memory only for these fixtures (`scripts/diagnostics/e2e_grader.py:1027-1036`). All 288 graded identities and outcomes matched. A stale target and four unsafe grade or frequency edges each returned 2 without creating output. A clean midday-first `[5,19)` graded 14 draws, seven per session.
- Ran the extracted before/after item 26 reader bodies on fixed synthetic value scores with the real ordering decoder (`agents/retrain_swap.py:318-332`). All 120 key-to-ordering maps agreed, including 24 expanded holdbacks. **UNAVAILABLE in this review** — model-generated vote equivalence and the end-to-end suites. I read the G30 adjustment and retained comparison (`tests/test_grading_link.py:1108-1129,1163-1169`) and the added cases (`tests/test_e2e_grader.py:1166-1219`). Alpha retains the runs in request line 53 and `rec/READY_s899a.md:62-68`. No training, pipeline step, worker, live data or ledger was used.

## Other recorded limits

2. **ALREADY RECORDED — Other row-based uses.** The separate Step 1 screen scores by file row (`utils/step1_screen.py:280-286,343-349,483-484`). The run-copy builder labels its own file-order list (`scripts/diagnostics/e2e_build_run_copy.py:525-531`). Neither supplies the outcome in the reviewed join. The practice importer verifies the complete target before using a reconstructed ranking (`observation_console/ingest/import_practice.py:667-675`). See `rec/PAGE_s894a.md:46-54`.
3. **ALREADY RECORDED — Provenance.** The grader hash alone does not identify the imported order rule (`rec/READY_s899a.md:70`, `rec/ATTACK_s903a.md:22`). Even the gate's counted invocation passes `--no-provenance` (`agents/walk_forward_gate.py:886-889,1773-1781`, `scripts/diagnostics/e2e_grader.py:217-218,998-1012`). My check resolved the clone's `pool_contract.py`, SHA-256 `4555200d405396aa0d046d382d33a7b9feb5b4d9fe6e920a73d3f1c1aab6530e`. Recording the resolved module hash alongside the grader hash would make the rule traceable.

No LIVE objection. This verifies correspondence only. The direction and size of any change in held-back hit rate remain unmeasured.
