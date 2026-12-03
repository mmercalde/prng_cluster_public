# X-HASH-POLICY R1 — Team Beta review

Before-commit review, 2026-12-02 PST. Base read `d6b4235afb8c6c5e517feef090001e995c928f65`. Candidate `/home/michael/tfm_worktrees/_land_hash_v1`. I used `/mnt/scratch/s63b_build/tree` for the companion Step 2–3 and WATCHER source. Code anchors below refer to those copies unless noted.

`git status --porcelain` at the initial read (18:30:45 PST)

```text
 M docs/exchange/LEDGER.md
?? docs/exchange/from_beta/X-STEP23-BATCH_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-HASH-POLICY_R1_ALPHA_REVIEW_REQUEST_code.md
?? docs/exchange/to_beta/X-STEP23-BATCH_R1_ALPHA_REVIEW_REQUEST_code.md
```

## Prior record

I checked Alpha’s searches and used `rg` across `docs/`, including `TB_RULING_*`, `PROPOSAL_*`, the chapter audits, `TODO_CONSOLIDATED.md`, the exchange and sync records. I searched for the hash policy, file and config digests, Step 1 dataset authority, Step 6 checkpoint corruption and retirement, and prior rulings on W2 and counted use. I read the hash-policy owner ruling, the s44h survey, s58h READY, the relevant s50x, s60x and s62x attack sections, the s60p and s62p proof records, the learning-loop section of `CLAUDE.md` and the relay protocol.

**Finding 1 · ALREADY RECORDED.** Alpha’s prior record missed the governing runtime dataset provisioning contract and the Chapter 13 authority amendment. The first requires verification against the run’s frozen dataset before dispatch and provides the criteria for Q11 and Q13. The second specifies the continuous selfplay reporting role and sets walk-forward on back draws as the promotion gate, which bounds Q12. The dataset publication schema also confirms why an in-progress run can keep using its published version. `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:45–79,84–90`, `docs/DATASET_PUBLICATION_SCHEMA_v1.md:98–115`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–26`.

**ALREADY RECORDED.** The policy wording, staged build and owner answers govern this patch. The C4 counted-use precondition, missing-checkpoint fallback without binding, P2-1/P2-2, and the LL6 attack gaps are recorded status. The Step 6 config route is also recorded. `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt:8–27`, `docs/TODO_CONSOLIDATED.md:51`, `docs/CHAPTER_7_AUDIT.md:200–212,318–322`, s60x Part 2, s62x A1–A4.

**NEW.** The landing bytes, independent checks, and the results in Findings 2 and 3 are Beta’s measurements. **CHANGES A RULING.** None. I did not search the private remote, archived sessions off this machine, live state, or fleet artifacts.

## Positions

| Question | Position | Severity |
| --- | --- | --- |
| Q1 · G17 | NO OBJECTION | — |
| Q2 · S5 | NO OBJECTION | — |
| Q3 · G19 and s1_defaults | NO OBJECTION | — |
| Q4 · B4 comparison allowances | NO OBJECTION | — |
| Q5 · DEF-KEYS | NO OBJECTION | — |
| Q6 · G-STEP6-SAME | NO OBJECTION | — |
| Q7 · M7 anchor | NO OBJECTION | — |
| Q8 · Checkpoint digest in the seal | NO OBJECTION | — |
| Q9 · Exit code 1 | NO OBJECTION | — |
| Q10 · Retirement on checkpoint refusal | OBJECTION | LIVE — a truncated recorded checkpoint makes Step 6 exit before retirement and leaves the earlier pool at the canonical path. |
| Q11 · Step 1 precheck placement | NO OBJECTION | — |
| Q12 · B9 process substitution | NO OBJECTION | — |
| Q13 · Frozen unreadable fixture | SUGGESTION | — |
| Q14 · Live-writer FIFO fixture | SUGGESTION | — |
| Q15 · Recorded follow-ups | SUGGESTION | — |
| Q16 · LL6 R1 fixup | NO OBJECTION | — |
| Q17 · Other landing concerns | SUGGESTION | — |

## Reasoning

**Q1.** G17 checks the raw history digest for both default and explicit legacy diagnostics, removes the one additive field, and compares the remaining normalized records against `fcd2aeb`. B10 separately checks the exact eight roles, each path and digest, and optional-file behavior. `tests/test_grading_link.py:1475–1507`, `tests/test_hash_fields_b7_b9_b10_b11.py:369–395`.

**Q2.** S5 requires the history digest on the candidate. It removes the field from the `HEAD` baseline if present so it can compare the rest of the legacy record before and after B10 lands. The B10 gate supplies the value and shape checks. `tests/test_grading_code_gates.py:579–601`, `tests/test_hash_fields_b7_b9_b10_b11.py:369–395`.

**Q3.** Keep the checked set-aside and the wider comparison. Both helpers preserve the two legacy entries and only remove a tail with the specified order, count, keys, `required: true` and digest format. G19 also compares the exit and output tree on its vote and signal-skip paths. Complete omission of the tail can pass a parity comparison, as can a wrong path or well-formed wrong digest. The B6 gate independently checks presence, paths and actual bytes. `tests/test_grading_link.py:1431–1446,1667–1688`, `tests/test_grading_code_gates.py:430–465`, `tests/test_hash_policy_b1_b6.py:773–787`.

**Q4.** The four allowances remove one field under `data_context`. G61 still checks `training_input` and the remaining sidecar fields. The independent B4 test asserts the exact `lottery_data` object against the bytes provided to `--lottery-data` and also verifies the scored input digest. `tests/test_grading_link.py:3288–3315`, `tests/test_ch14_diag_land_defaults.py:431–433`, `tests/test_item4_step2_reach.py:677–679`, `tests/test_item4c_history_binding.py:1725–1727`, `tests/test_hash_policy_b1_b6.py:533–547`.

**Q5.** DEF-KEYS checks the digest in the candidate and each policy-history JSON file before setting the field aside. The key-set parity and candidate value comparison still run against `33f21ea`. `tests/test_selfplay_nn.py:1209–1239`.

**Q6.** Keep the full stable-result comparisons. This gate checks the four roles and hashes against the respective files for both current Step 6 runs. B6 also checks the `file` value and `required: true`, which G-STEP6-SAME’s shape check alone does not establish. Narrowing the comparison to pools and scores would lose checks on the rest of the result. `tests/test_selfplay_nn.py:1553–1573`, `tests/test_hash_policy_b1_b6.py:773–787`.

**Q7.** I counted one match for the revised newline-delimited anchor and two for the old substring. The revised mutation addresses the eight-space `[1b]` call, while B5’s call is indented by twelve spaces and has separate W4 coverage. `tests/test_1b_step6_nn_refusal.py:475–480`, `prediction_generator.py:1650–1656,1671–1679`, `tests/test_hash_policy_b1_b6.py:747–769`.

**Q8.** An additive field is appropriate now. Scored mode puts it under `w2_input`, and the record digest covers it without changing the settings-derived `config_id`. It is a post-load file digest and may be null. It provides evidence for a future reader. The existing before-counted-use requirement still calls for identity on the bytes actually loaded or a demonstrably frozen artifact scope. `prediction_generator.py:1124–1133,1355–1384,1643–1649`, `pool_contract.py:154–161,289–297`, `docs/TODO_CONSOLIDATED.md:51`.

**Q9.** Exit 1 fits WATCHER’s existing failure path. A nonzero child exit becomes `success: false`, and explicit failure escalates before file-based grading for Step 6. The numeric value is recorded for diagnosis. `[1b]` retains its distinct code. I verified this route by reading it. `agents/watcher_agent.py:1245–1280,2683–2690`, `agent_manifests/prediction.json:39–43`, `prediction_generator.py:1650–1656,1671–1679`.

**Q10.** Moving the earlier canonical file to history is appropriate. W4 passed all four fixture cases for a missing checkpoint and a loadable digest mismatch in intersection and scored modes. The truncated-file case reaches a different path and leaves the canonical file in place. Close Finding 2 for the recorded-identity path. `tests/test_hash_policy_b1_b6.py:747–769`, `prediction_generator.py:379–383,420–432,1635–1656`.

**Q11.** The location is right for the window-search route. CLI dataset authority has already frozen the path and emitted the run-start provenance. The precheck then runs before coordinator construction, and the later split and TRSE dataset identity use the checked bytes. W2 and W2R passed with the stubbed coordinator. Alpha has already recorded the separate `--config-file` route and the search’s own path-based reads in P2-7. `window_optimizer.py:958–966,1005–1007,1089–1093,1270–1274,1356–1359,2210–2243,2364–2375`, `miner/dataset_authority.py:1309–1321,1346–1350`.

**Q12.** Keep `null` for the specified regular-file contract. The field represents an emit-time check that the published source still names a regular file with the same bytes. Process substitution can supply an episode’s input but cannot supply that persistent file. The loader computes the digest of the bytes it consumed. If the project later needs to identify ephemeral inputs, an explicit digest of the bytes read could carry that separate meaning. `selfplay_orchestrator.py:1439–1458,1461–1489,1685–1691`, `tests/test_hash_fields_b7_b9_b10_b11.py:803–828`.

**Q13.** Add the missing-file-after-freeze case when rerunning this round. In a scratch variant of the existing stubbed Step 1 harness, removing the file immediately after the freeze produced `FileNotFoundError`, exit 1 and no coordinator marker, dispatch marker or output. Anchor the regression test to the pre-dispatch boundary. P2-1 is a coverage gap in an otherwise working branch. `window_optimizer.py:758–769,962–966,1005–1007`, `tests/test_hash_policy_b1_b6.py:295–357`.

**Q14.** Add a live-writer FIFO with a small known payload and keep both ends open during the check. My scratch probe returned `None` and read back the full payload afterwards. Queue bytes matching the expected digest and assert they remain queued. That catches a mutant that hashes the FIFO and a mutant that drains it. P2-2 is a coverage gap. `selfplay_orchestrator.py:1472–1489`, `tests/test_hash_fields_b7_b9_b10_b11.py:764–796`.

**Q15.** Carry the recorded items under the owner's one-TODO-line-per-item instruction. The counted-use dependency in TODO line 51 still applies to C4. The unbound-sidecar fallback, coverage limited to a Step 5 binding request, reader work, other producers, memory costs and shared-directory concurrency can remain tracked for their respective scopes. WATCHER supplies a binding id for Step 5 when the manifest declares it. The candidate checks the digest only when the sidecar contains it, so the cleanup in Q10 should preserve the explicit signal-gate skip. `agents/watcher_agent.py:2218–2227`, `agent_manifests/reinforcement.json:197`, `prediction_generator.py:1136–1158`, `docs/CHAPTER_7_AUDIT.md:200–212`, `docs/TODO_CONSOLIDATED.md:51`, `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt:24–27`.

**Q16.** Accept the LL6 comparison fixup with the dedicated B6 gate in the proof set. G2 still compares the four families on exit, stable output, logs and stdio. Its marker-based presence check and checked set-aside provide shape coverage. The B6 gate checks the actual paths and digests and catches removal of the entries even if the markers are removed. I checked s62p’s A and B log digests and both summaries of 14/14 gates and 13/13 mutants. `tests/test_ll6_inference_bundle.py:277–300,572–613`, `tests/test_hash_policy_b1_b6.py:773–787`, s62x A1–A4, s62p §2.

**Q17.** Beyond Q10, record Finding 3 and narrow the description of B6 to the roles actually implemented until the config inputs are captured. The original survey proposed real survivor and sidecar paths plus the draw history. The request’s broader claim about every Step 6 input goes further. The candidate proof and the pre-existing reds in the request supply test evidence, with the limits below. `prediction_generator.py:147–172,1507–1511,1559–1588,1628–1660`, s44h survey B6 at line 315.

## Additional findings

**Finding 2 · NEW · LIVE · Q10. A truncated checkpoint leaves the earlier canonical pool in place.** I recorded a valid LightGBM checkpoint digest in the fixture sidecar, replaced the checkpoint at that path with truncated bytes and placed an earlier pool at `predictions/next_draw_prediction.json`. The real intersection CLI returned 1 with a loader traceback, emitted no named `STEP 6 REFUSED` line and left that pool at the canonical path. The checkpoint loader raises before the post-construction B5 check. WATCHER would escalate the failed subprocess, while a reader of the canonical path still sees the earlier file. Align this case with the recorded-checkpoint refusal and retirement path, and gate it with an existing canonical file and a truncated or wrong-format replacement. This can be done at the checkpoint boundary without closing the separate C4 reread issue in the same change. The probe shows a failed step and an old file left in place. Its effect on hit rate is unmeasured. `models/wrappers/lightgbm_wrapper.py:426–432`, `models/model_factory.py:372–377`, `prediction_generator.py:379–383,420–432,1635–1656,1671–1679`, `agents/watcher_agent.py:1245–1280`.

**Finding 3 · NEW · Q17. The B6 record omits Step 6 configuration files.** Both scratch CLI runs provided `--config` and an existing upstream config. Changing `k` in the supplied config from 3 to 5 changed the number of predictions from 3 to 5. Both records contained the four currently expected B6 roles and omitted the two config paths and digests. The upstream file can supply `prng_type` and `mod`. The normal CLI has a default config path and WATCHER’s manifest supplies a config path of its own. The survey’s initial B6 file list omitted both config reads. Add their path and digest when successfully loaded, using the bytes parsed, or track that gap and describe the current B6 coverage by role. The fixture verifies an output change and missing provenance. Hit rate requires walk-forward on held-out draws at the applicable `k/1000` baseline. `prediction_generator.py:147–177,1049–1058,1422–1424,1507–1515,1657–1660`, `agent_manifests/prediction.json:176–183`, `agents/watcher_agent.py:2583–2593,2616–2638`, `tests/test_hash_policy_b1_b6.py:791–824`.

## Verification and limits

- Verified all 17 request SHA-256 values and byte equality with the combined build and scratch copy. The hash-policy and fixup patch digests also matched. Inspected the s60p hash and LL6 logs and the s62p LL6 rerun logs. Alpha’s B4, B7–B11, grading, selfplay, walk-forward and full mutation results are recorded proof. My run was narrower.
- In a `/tmp` clone at `d6b4235` with the 17 hash landing files overlaid, I activated `~/venvs/torch` and ran `python -B tests/test_hash_policy_b1_b6.py --only B1,B2,W2,W2R,B3,B5,W3,W4,B6 --no-mutants` on CPU. All nine passed. I also ran scratch probes for Q13, Q14 and Findings 2–3. The Step 1 harness used a stubbed coordinator. The Step 6 probes used the suite’s local LightGBM fixtures.
- Real WATCHER Step 1 and rig-scale B9 are **UNAVAILABLE** in this review. There is no held-out hit-rate or continuous-loop measurement here. The Step 2–3-first order for the two shared test files remains as specified in the landing manifest. `_land_hash_v1/FILES.txt:4–6`.
