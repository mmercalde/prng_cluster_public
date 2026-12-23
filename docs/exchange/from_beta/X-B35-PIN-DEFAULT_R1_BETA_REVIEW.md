# X-B35-PIN-DEFAULT · R1 · Team Beta pre-commit review

## Prior record

**1. ALREADY RECORDED — governing references missing from the request's prior record.** The N1 owner ruling defines which settings get rows and what those rows mean (`logs/e2e_session/OWNER_RULING_watcher_applied_record_20261130.txt:1`, `docs/TODO_CONSOLIDATED.md:179-180`). The off-mode scope and first gate case are in `OWNER_RULING_item4_scope_20261128.txt:1`, `OWNER_RULING_item4c_and_offon_20261129.txt:1-2` and `OWNER_RULING_item7_q7_allowlist_20261201.txt:1-3` in the same log directory. For Q1, `docs/BACKLOG.md:596-606,629-630` and `docs/TODO_CONSOLIDATED.md:800` identify the live WATCHER and the stale root copy. These qualify the review scope without changing the six points.

- **ALREADY RECORDED.** I repeated Alpha's term search with `git grep` at the review base across the catalog, rulings, proposals, chapters and audits, backlog, leads and exchange (0), and drafts (13). I checked B35 and PIN-DEFAULT in the ledger, deferred list and exchange. Only X-B94-COMPARE R3 mentioned B35 before this request. I broadened the search with `rg` across docs and local owner rulings for Step 2 configuration, pin reuse and read failures, off-mode readers, N1, stale WATCHER copies and restart instructions. I read the learning loop in `CLAUDE.md:43-69`.
- **ALREADY RECORDED.** The original gap is U-14 in `docs/drafts/item7_v1/RUNBOOK_STEP0_6_TEST_RUN_20261201.md:645` and B8 in `docs/drafts/hash_policy_v1/SURVEY_FILE_HASH_20261202.md:177,317`. The older implementation sketch in `docs/TFM_HASH_POLICY_TRACKER_PROJECT_ROOT_COPY.md:83` predates the December 22 decision. The current tracker separates pinning, freshness and acceptance at `docs/TFM_HASH_POLICY_TRACKER.md:78-83,112`. I checked the owner text in `OWNER_RULING_file_hash_policy_20261202.txt:18-20` and `OWNER_RULING_four_track_lanes_20261209.txt:4672,4679-4686,4840,4863,4931,4970` (RF below). Explicit false remains refused. H2 owns reuse.
- **NEW.** Q3 reproduces acceptance of an unchanged old pair after one failed read, and acceptance after changing only pin formatting. Q4 measures two successive calls and the off-mode job arguments. The possibility of a freshness skip and the legacy reader are **ALREADY RECORDED** (request lines 182-185 and `docs/CHAPTER_3_ALIGNMENT_AUDIT.md:1188-1195`).
- **CHANGES A RULING.** None. I did not search other machines, the private repository, live data or run state, or the untracked December 2 plan.

## Review record

2026-12-23, VM101. Both main and the supplied review clone were at `aafa0c09e7b9eacc56762ff55225ef9f1540bbb7`. Code anchors refer to the applied files in `/home/michael/tfm_worktrees/b35-beta-r1-20261223`. Record paths are relative to its `docs/drafts/b35_beta_r1_20261223/`. The package was built on `7e990950e4a9f9ef7ccd8c3ee112d909b0dc1a03`.

Main `git status --porcelain` at first read

```text
?? docs/exchange/to_beta/X-B35-PIN-DEFAULT_R1_ALPHA_REVIEW_REQUEST_step2_pin_by_default.md
```

Review clone `git status --porcelain` at first read

```text
 M agent_manifests/scorer_meta.json
 M agents/watcher_agent.py
 M agents/watcher_applied_record.py
 M agents/watcher_applied_types.py
 M run_scorer_meta_optimizer.sh
 M tests/test_why_report_flags.py
?? agents/watcher_step2_pin.py
?? docs/drafts/b35_beta_r1_20261223/
?? tests/test_b35_attack_s566a.py
?? tests/test_b35_step2_pin_default.py
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Refusal | NO OBJECTION | — |
| Q2 · Launcher text check | SUGGESTION | — |
| Q3 · Pair check | OBJECTION | THEORETICAL — The unchanged-pair case needs both a transient snapshot failure and a successful child that writes nothing, and I found no such normal exit in the reviewed pin-mode launcher. |
| Q4 · Restart with apply off | NO OBJECTION | — |
| Q5 · Route and strict boolean | NO OBJECTION | — |
| Q6 · Parser compatibility | NO OBJECTION | — |
| Q7 · Applied-values record | NO OBJECTION | — |
| Q8 · Exception tests | NO OBJECTION | — |
| Q9 · Changes on main | NO OBJECTION | — |

**No LIVE objection.** The Q3 objection concerns the guarantee attributed to the check. It does not hold the commit. This review is advisory.

## Reasons

**Q1.** I found no dispatch without the two tokens in the live WATCHER and no ordinary Step 2 command rejected in error. The pipeline and loop call the same method. It checks for exactly one mode flag immediately followed by `pin`, rejects the equals form, and returns before streaming on failure. Streaming passes the checked list to `Popen`. A freshness skip never dispatches. The default and a seven-trial override both reached the stub with the expected command. Duplicate flags are refused even when identical, but the current builder emits one pair. The independent Chapter 13 command still omits it, as recorded in limit 14.

Evidence — `agents/watcher_agent.py:503-510,2535-2548,2668-2675,3139-3165,3775-3785,4410-4411`, `agents/watcher_loop.py:1689-1703,1746-1748,1799-1801`, `agents/watcher_step2_pin.py:34-47`, `tests/test_b35_step2_pin_default.py:93-104,126-153`, `tests/test_b35_attack_s566a.py:96-112`, `chapter_13_triggers.py:748-751,769-779`.

**Q2.** No, a substring alone cannot establish parser behavior. A scratch script containing only a comment with the case label and an exit statement passed the guard. The shipped script does consume the value, validate it and pass it to the writer. Keep the parser execution tests as the evidence and describe the text check as an early warning for a missing declaration. Limit 8 already covers this. No need for a second shell parser.

Evidence — `agents/watcher_step2_pin.py:23-24,43-47`, `run_scorer_meta_optimizer.sh:60-77,97-100,486-488,502,602-613,642-649`, `tests/test_b35_step2_pin_default.py:338-352,362-385`, scratch `test_beta.py:63-66`.

**Q3.** Yes, the check can accept a child that did not write its own pair, without another process. I started with a valid old pair and made the config older than the inputs so Step 2 was due. The dispatch stub returned zero in every case.

| Synthetic action | Observed WATCHER decision |
|---|---|
| No write, readable old pin | Escalate |
| No write, first pin hash raises `OSError(EIO)`, subsequent reads succeed | Proceed with both old files byte-identical |
| Append one newline to the old pin only | Proceed with the same embedded digest and study |
| Write a different valid pin for the existing config bytes only | Proceed |
| Rewrite both files byte-for-byte | Escalate |
| Write a new pair with a distinct study and identical config values | Proceed |

The snapshot maps both absence and a read error to `None`. That disables the equality check. The reader validates the pin's canonical contents and the flat config's bytes, while the before/after comparison hashes the raw pin file. Whitespace therefore counts as a change. An identical good rewrite can fail, already covered by `tests/test_b35_attack_s566a.py:244-253`. The actual launcher includes the start second in the study name and its normal pin path replaces both files. I found no ordinary serial case producing the same pin again or succeeding without the writes.

I suggest reserving the missing-file result for genuine absence and letting other snapshot errors reach WATCHER's existing refusal branch. Add the one-shot read failure to the tests. Describe a pass as a matching pair with changed pin bytes when an old hash was available. Proving which run wrote it would require independent run identity. RF:4685 asks for the pair match only. Requiring the flat config's hash to change would reject legitimate repeated settings.

Evidence — `agents/watcher_step2_pin.py:50-78`, `agents/watcher_agent.py:3141-3154,3166-3186`, `utils/step2_config.py:102-115,236-256,259-272,330-372`, `run_scorer_meta_optimizer.sh:15,178,602-610,626-649`, `tests/test_b35_step2_pin_default.py:47-51,75-82,252-268`, scratch `test_beta.py:11-39` and `beta.log:2-8`.

**Q4.** WATCHER can give a positive file verdict for the same config whose pair it just rejected. I found no change to the downstream job arguments from a normal Step 2 settings mismatch with apply off. With the same synthetic files, the first `run_step` and `evaluate_results` escalated. The next unforced call skipped, and evaluation returned `proceed` with confidence 1.0. There was one dispatch total. I exercised the calls on either side of the presumed halt clearance, without creating a halt or starting a pipeline. Loop jobs force their selected steps, so this reproduction concerns the unforced route.

The manifest tests the flat file alone. Step 3 still opens it with apply off and can read `prng_type`, `mod` or their nested equivalents. The current producer's eleven permitted keys include none of those. Changing only `max_offset` left the generated job arguments equal to the no-config control. As a sensitivity check, adding an out-of-schema `mod: 997` changed the job argument from 1000 to 997 after the same skip. That requires a different or altered file. Step 5 gates its pin read on apply being on. Keep the two-call case for H2, including the file verdict. A successful skip is insufficient evidence that the rejected pair was repaired.

Evidence — `agent_manifests/scorer_meta.json:6-11,53-55,151`, `agents/watcher_agent.py:275,323-334,1377-1408,1694-1714,1729-1741,1781-1788,2639-2647,2668-2675`, `agents/watcher_loop.py:1689,1746`, `generate_scorer_jobs.py:54-66`, `utils/step2_config.py:212-224,236-239`, `run_step3_full_scoring.sh:315,439-444`, `generate_step3_scoring_jobs.py:204-213,244-266,368-379`, `meta_prediction_optimizer_anti_overfit.py:4894,4942-4950`, scratch `test_beta.py:42-61` and `beta.log:10,27,29,46`.

**Q5.** Only Step 2 declares this field. Omitting the key inherits true. An explicit override replaces the default and only the boolean singleton `True` adds the pair. Strings, integer 1, null and false did not dispatch. Steps 0 and 1 were checked by reading the builder and manifests. The Step 3–6 comparisons ran against `ffdec6d` with the dataset gate bypassed equally and the two Step 5 timing values masked. Apply remains off.

Evidence — `agents/watcher_agent.py:515-522,2611-2635,3028-3049`, `agent_manifests/scorer_meta.json:118-127,137-150`, `agent_manifests/full_scoring.json:117-128`, `agent_manifests/reinforcement.json:197-201`, `configs/walk_forward_gate.json:6-8`, `tests/test_b35_step2_pin_default.py:126-153,425-437`, `tests/test_b35_attack_s566a.py:96-112,283-319`.

**Q6.** I found no repository caller newly refused by these patterns. I compared 30 argument lists through both parser prefixes, cut before the input check. Exit status, diagnostic text and parsed values agreed, including the deliberately invalid C1 inputs. The separate shipped negative tests exercise the intended new refusals. The standalone no-argument form still selects off.

Evidence — `run_scorer_meta_optimizer.sh:40-102`, `benchmark_sample_sizes_v2.sh:213`, `complete_whitepaper_workflow_with_meta_optimizer_v3.py:297`, `tests/test_step2_launcher_c1.py:74,248,374,394-396,405,439,458,466-468,481`, `tests/test_step2_b17_results_tree.py:47,270-271`, scratch `parse.log:1-30`.

**Q7.** I found no reader that mishandles the change. The new key uses the boolean type. Its provisional dispositions already exist. Before a refusal is written, the recorder replaces the provisional disposition with the named block, clears the argv hash and sets applied false. An all-default call can have no rows. The general reader preserves rows by schema and record ID. The gate reconciliation reader selects only matching `launch_intent` rows by cycle, step and gate reference. A blocked Step 2 row cannot satisfy it. Registration remains with B34.

Evidence — `agents/watcher_applied_types.py:52,108-116`, `agents/watcher_agent.py:3118-3119`, `agents/watcher_applied_record.py:82-94,134-137,166-167,376-397,598-604,637-656,743-766,781-789`, `agents/walk_forward_gate_apply.py:1386-1405`, `tests/test_b35_attack_s566a.py:158-178`, `tests/test_b35_step2_pin_default.py:286-313`.

**Q8.** Yes. I traced the shipped cases. The flag and snapshot exceptions originated at lines 3143 and 3144, and the missing module raised at 3142. All three executed lines 3145–3147 and returned at 3154. Changing only the assignment at 3147 to true in memory made all three fail at the empty-dispatch assertion, before the result or row assertions. This independently reproduces the supplied mutant evidence.

Evidence — `agents/watcher_agent.py:3141-3154`, `tests/test_b35_step2_pin_default.py:180-210`, `fix2/red_mutant_failclosed.txt:21,51,75,104-106`, scratch `beta.log:48,50,52` and `mutant.log:22,61,94,114-117`.

**Q9.** I found no functional overlap. The only tracked package path changed between the two bases was the applied-types table. The new Step 2 entry and both Step 5 entries coexist. The helper change affects row iteration, outside the snapshot and config reader. B166 changed Step 1 run-time lock checks and left the two optimizer names imported by WATCHER unchanged. Both B150 registration checks passed. The proof list still needs the base refresh identified in the request. B119 integration remains unmeasured.

Evidence — `agents/watcher_applied_types.py:108-116,129-133`, `agents/registry/parameter_registry.py:441-467`, `utils/step2_config.py:110-121,330-372,934-958`, `agents/watcher_agent.py:884-890`, `window_optimizer.py:1186-1187,1514-1518`, `tests/test_b150_nn_nan_fill.py:394-414`, `tests/test_b150_r2c_s481a.py:252-271`, `tests/test_step1_b123_d4_s409a_lock.py:378-401`.

## Verification and limits

I checked the request SHA-256 (`e246d2742bff77efb3d2e655eddb2e015fb51e0c9d60b14b4259ed9c699adcc8`), both file columns including three absent base paths, and all 43 listed record hashes. The final diff (`a920d1fea216663027287327d83d258158086e85a5c46e717f4ad0bcb53e32c6`) passed forward check on main and reverse check in the review clone. Hash agreement verifies the supplied bytes. I did not rerun the earlier attack campaigns.

I activated `~/venvs/torch` and used a source-only scratch tree at `/tmp/b35beta.QXgX3JmY` with read access to the review clone's full git history. Dispatch was stubbed. Only the parser prefixes were executed. The first command-comparison run lacked a historical patch fixture in scratch. After including the referenced patches, the unchanged test passed.

| Check | Result |
|---|---|
| Both B35 suites, `test_argv_builders_unchanged` and `test_registry_covers_manifest_defaults` | 117 passed (`results2:21`) |
| Two B150 registration tests | 2 passed (`b150.log:20`) |
| Independent synthetic checks including the three traces | 12 passed, including reproductions of the limits (`beta.log:72`) |
| In-memory refusal mutant | 3 expected failures (`mutant.log:114-117`) |
| Shell syntax and parser comparisons | `bash -n` passed, 30 comparisons matched |

**UNAVAILABLE in this review** — full landing proof, real launcher and worker behavior, actual halt and restart, B119 combination, and hit-rate evidence. No dataset, pointer, draw file, live ledger, rig, worker or pipeline was used. No further new findings beyond the numbered prior-record item and the answers above.
