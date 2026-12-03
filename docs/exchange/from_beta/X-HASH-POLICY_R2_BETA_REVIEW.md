# X-HASH-POLICY R2 — Team Beta review

Before-commit code review, 2026-12-03 PST. Candidate base read `71fc1693b0d5a53b63d2d74597e8355b3a36f803`. Main at first read was `abb7bc2a6adbe1ca10768dbc5ae0e8d7b6283862`. Code anchors refer to the exact patch applied to the candidate base unless marked `abb7bc2`.

`git status --porcelain` at first read

```text
?? docs/exchange/to_beta/X-HASH-POLICY_R2_ALPHA_REVIEW_REQUEST_code.md
```

## Prior record

**Finding 1 · ALREADY RECORDED · Governing ruling omitted from the request.** Michael’s 18:52 instruction sets the R1 fix-and-review sequence, and his 18:54 answer selects option (a) for Finding 3. Step 6 is to record the paths and SHA-256 of the config bytes it parsed. R2 implements that choice. The two rulings quoted in the request cover the general policy and the later verification sequence. Add the direct config ruling to the handoff record. `logs/e2e_session/OWNER_RULING_land_step23_and_hash_fixpass_20261202.txt:2–5`.

I used `rg` across `docs/`, including the Beta rulings, proposals, chapter audits, TODO and exchange, and checked the named local rulings. I searched for hash policy, checkpoint identity and rereads, config provenance, the FIFO cases, dataset authority and the GPU log observation. I read R1, the relevant relay rules, the learning-loop section of `CLAUDE.md`, and the two contracts identified in R1. The dataset contract uses the run-start frozen digest and requires failure before dispatch. The Chapter 13 amendment governs selfplay and walk-forward promotion. `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:45–90`, `docs/DATASET_PUBLICATION_SCHEMA_v1.md:98–115`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–29`, `CLAUDE.md:43–66`.

**ALREADY RECORDED.** R1 Q10, Finding 3, Q13–Q15 and C4, plus H2, S5, A6, the non-path checkpoint and the LightGBM log observation. **NEW.** The R5 landing bytes, the independent checks below and the FIFO mutant attribution in Finding 2. **CHANGES A RULING.** None. I did not search remotes, off-box archives, rigs, Proxmox hosts or live run state.

## Positions

| Question | Position | Severity |
| --- | --- | --- |
| Q1 · R1 Q10 / Finding 2 | NO OBJECTION | — |
| Q2 · Widened refusal | NO OBJECTION | — |
| Q3 · Two digest checks | NO OBJECTION | — |
| Q4 · Config inputs | NO OBJECTION | — |
| Q5 · Removed frozen dataset | NO OBJECTION | — |
| Q6 · FIFO with a live writer | NO OBJECTION | — |
| Q7 · Harness refusal | NO OBJECTION | — |
| Q8 · Recorded open items | SUGGESTION | — |
| Q9 · LightGBM backend log | NO OBJECTION | — |
| Q10 · R1 positions | NO OBJECTION | — |
| Q11 · Landing evidence | NO OBJECTION | — |

## Reasoning

**Q1.** This closes the R1 LIVE objection for a checkpoint already truncated or in the wrong format when Step 6 reaches it, with a SHA-256 recorded by Step 5. The constructor compares the digest before invoking the loader. Both modes refused by name, exited 1 and retired the earlier canonical file byte for byte in my W4 run. Alpha’s MT1 and MT2 reached the loader and exited `-11` on the truncated intersection fixture, and MT3 failed the named-refusal assertion. C4 still applies to later rereads. `prediction_generator.py:443–486,1187–1211,1788–1792`, `tests/test_hash_policy_b1_b6.py:333–342,1012–1042`, s72p `b1_b6.log:64–71`.

**Q2.** For sidecars with a recorded digest, the boundary opens non-blocking, checks the descriptor is a regular file, and routes open, read and import failures to the named refusal. W4 passed in both modes, including the live-writer FIFO, mid-hash error, locked parent and four import failure cases. W3 and W4 exercise both outcomes of the missing-file route. A still-missing recorded model refuses and retires the prior pool. A simulated disappearance during open can proceed if the loader finds the matching file. The signal-gate case still exits 3. `prediction_generator.py:282–315,387–422,443–484,523–524,1251–1274`, `tests/test_hash_policy_b1_b6.py:969–981,1050–1258`.

**Q3.** Keep the separate boundary and post-load tests. B5POST passes a matching digest at the boundary, then checks that Step 6 refuses a loadable replacement after model construction and retires the old pool. MB5_postload leaves the boundary in place and changes the outcome to a vote in Alpha’s run. The four mutants that weaken both sites test refusal across modes and digest comparison, where either site could catch the fixture. B5POST establishes the post-load comparison for the replacement that stays in place through the reread. `prediction_generator.py:475–486,1239–1274,1758–1771`, `tests/test_hash_policy_b1_b6.py:250–264,309–314,419–423,1263–1298`, s72p `b1_b6.log:91`.

**Q4.** This resolves R1 Finding 3 for the configs that supply settings. Each parsed config contributes the digest of the same raw bytes used to load it. The ordered entries reach `agent_metadata.inputs`. B6 passed with both roles and their file digests, and changing `k` from 20 to 5 changed the recorded digest and produced five predictions. G19 and `s1_defaults` passed on `abb7bc2` plus the patch. Their parity checks and B6’s presence and digest checks cover different assertions. A6 remains the recorded fallback case. `prediction_generator.py:148–175,214–215,1152–1164,1214–1222,1772–1777`, `tests/test_hash_policy_b1_b6.py:1319–1383`, `tests/test_grading_link.py:1431–1450,1671–1694`, `tests/test_grading_code_gates.py:430–466`.

**Q5.** This meets R1 Q13. W2 removed the frozen file, returned `FileNotFoundError` and exited 1. Both coordinator and dispatch markers were absent, no new config was written, and the earlier histories matched byte for byte. The recorded MW2_unreadable failure is on the coordinator marker. `window_optimizer.py:758–775,962–966,1005–1007`, `tests/test_hash_policy_b1_b6.py:329–330,550–553,707–720`, s72p `b1_b6.log:63`.

**Q6.** This meets R1 Q14. I ran the existing FIFO child with a live writer and the digest of the queued payload. It returned `null` and left all 51 bytes queued. MQ4 fails on the FIFO when the non-blocking reader reaches an empty queue while the writer is still open. See Finding 2 for the independent queue read-back check on MQ5. `selfplay_orchestrator.py:1472–1489`, `tests/test_hash_fields_b7_b9_b10_b11.py:764–805,860–877,1041–1055`.

**Q7.** The harness translates the constructor refusal to its existing `[H6] FAIL-CLOSED` exit 2. I ran G6CK. The mismatch, SyntaxError and RuntimeError CLI cases exited 2 with the named message and no traceback, and the matching-identity control produced a pool. `scripts/diagnostics/e2e_vote_harness.py:693–713,1455–1460`, `tests/test_e2e_vote_harness.py:487–551`.

**Q8.** Carry H2, S5, A6 and the non-path checkpoint as open items and add the owed TODO lines with tracker references. Keep A4 attached to C4, including the existing precondition for counted W2 use: freeze the artifacts Steps 5, 6 and the seal actually consume, or verify the bytes used. The pre-load and post-load hashes are separate reads and leave that dependency open. A6 can reach the CLI default `k` via the config fallback. Its hit-rate effect is unmeasured. A walk-forward comparison on back draws with the active settings and the applicable `k/1000` baseline would measure it. `prediction_generator.py:161–175,459–486,1239–1248,1622–1631`, `docs/TODO_CONSOLIDATED.md:51`, `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt:25`.

**Q9.** I counted the 33 backend lines and saw the same label in the matching-identity G6CK control with CUDA hidden. The wrapper logs its selected backend at construction and loads a saved booster separately. The exact-candidate W4 mutant log also contains the GPU label. Describe the test environment by its flags and keep actual OpenCL execution **UNAVAILABLE** here. The recorded checkpoint refusal occurs before that loader call, so the label adds no pre-commit test requirement for this change. `prediction_generator.py:51–56,459–486`, `models/wrappers/lightgbm_wrapper.py:148–172,426–431`, `scripts/diagnostics/e2e_vote_harness.py:1149–1153`, s72p `b1_b6.log:64–69`.

**Q10.** All R1 NO OBJECTION positions stand. G19 and `s1_defaults` include the two config roles. The R1 allowances for G17/S5, B4 and DEF-KEYS, the G-STEP6-SAME and LL6 comparisons, M7, the seal digest and WATCHER’s nonzero-exit handling retain their reviewed scope. Step 1 still checks the frozen dataset before coordinator construction and B9 still records `null` for process substitution at emit. On `abb7bc2` the patch preserves both pre-batch test references, and item 4c adds only its B4 comparison allowance. `tests/test_grading_link.py:1447–1450,1502–1511,3299–3301`, `tests/test_grading_code_gates.py:463–465,598–604`, `tests/test_selfplay_nn.py:1225–1234,1553–1573`, `tests/test_ll6_inference_bundle.py:274–298,584–613`, `tests/test_1b_step6_nn_refusal.py:477–480`, `prediction_generator.py:1763–1771`, `agents/watcher_agent.py:1253–1268,2683–2690`, `window_optimizer.py:966,1007`, `tests/test_hash_fields_b7_b9_b10_b11.py:845–855`, `abb7bc2` with candidate applied `tests/test_item4c_history_binding.py:1183,1728–1730` and `tests/test_step23_runtree_endpoints_build.py:40,224`.

**Q11.** No further LIVE objection. `71fc169` is the proof base. I also applied the candidate to current main `abb7bc2` and checked the overlapping item 4c change. Sixteen of the 19 candidate files are byte-identical to the s70p patched lane, and R5’s production delta is the broadened exception catch around the boundary import. The two changed tests exercise it. The exact-candidate s72p logs and my focused checks cover that delta. The s70p A/B contains baseline failures and one load-sensitive A-only timeout. I checked both quiet rerun logs, which each passed 10/10 gates and 10/10 mutants, and the rerun logs for the two test pins. This is scoped evidence from two patch revisions. A full-suite run on the exact R5 bytes is **UNAVAILABLE**. `prediction_generator.py:451–458`, `tests/test_hash_policy_b1_b6.py:1229–1258`, `tests/test_e2e_vote_harness.py:523–539`, s70p `PROOF_HASH_LAND_71fc169_20261202.md:251–253,284–290,313–325`.

## Additional findings

**Finding 2 · NEW · Test evidence attribution.** The aggregate s72p run credits MQ5_DRAIN on the first regular-file case, which expects a digest and gets `null`. I ran the same mutant directly against the FIFO child. It returned `null` and the child read back zero of 51 bytes, so the queue assertion would also catch it. A FIFO-only drain mutant would make the suite’s own log show the queue failure directly. `tests/test_hash_fields_b7_b9_b10_b11.py:822–844,860–877,1041–1048`, s72p `fields.log:55–56`.

## Verification and limits

- Verified the patch SHA-256 `16cbc6de49e9b3e523b1a45af987e967f674d9d0fd2eacf8c9184e65c2830747` and all 19 request file digests in a fresh local clone at `71fc169`. In a second clone at `abb7bc2`, the patch applied and `git diff --check` passed. Item 4c was the only one of the 19 files with different resulting bytes across the two bases because it retained the committed pin.
- With `~/venvs/torch` active, ran `test_hash_policy_b1_b6.py --only W2,W3,W4,B5POST,B6 --no-mutants` (5/5), the existing FIFO child with the candidate and both named mutants, and G6CK at `71fc169` plus the candidate. Ran G19 and the existing `s1_defaults` function at `abb7bc2` plus the candidate. Step 1 used the suite’s stubbed coordinator.
- Verified the three s72p log SHA-256 values and read their summaries (12/12 gates and 54/54 mutants, 16/16 and 18/18, 7/7 and 41/41). Verified the s70p report and earlier patch digests and the listed digest prefixes for the quiet reruns and the two test-pin reruns. Those runs are Alpha’s evidence.
- The real WATCHER Step 1 launch and actual fleet/OpenCL execution are **UNAVAILABLE**. These fixtures measure refusal, provenance and parity. Held-out hit rate against `k/1000` and continuous learning performance remain unmeasured.
