# X-WF-GATE-RETRAIN R1 — Team Beta code review

**2026-12-12 PST · Before commit · Base `c832b4fc0689bf0919f3a684183a47f3152c6087`**

I reviewed the staged checkout at `/home/michael/tfm_worktrees/wfgate-20261212`. The [checkout snapshots](#verification-and-checkout-status) record both working trees at the start of review.

## Prior record

- **ALREADY RECORDED.** I checked the owner’s q8, d2, December 5 ruling 1, and December 11–12 rulings against Alpha’s table. I searched the prior exchange, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, chapter audits, `docs/TODO_CONSOLIDATED.md`, and Item 7 drafts for cadence, calibration-pool binding, argument refusals, and PASS recovery. The matched warm-up, one tested cadence, calibration input objection, and Chapter 13 restart requirement are already recorded. See X-ITEM7-PLAN R1 Q5 and R2 Q5, X-ITEM7-LANE1 R2 Q1, and `docs/exchange/DEFERRED.md:35`.
- **CHANGES A RULING.** The December 12 01:11 ruling supersedes B75’s 16-block limit with 17 and specifies S at 600 and R at 300. The 20:52 ruling supersedes the initial five-draw tolerance with six. `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:732–737,781–795`, `docs/TODO_CONSOLIDATED.md:295`.
- **NEW.** The package adds a pool sidecar and retrain verification. Findings 2–4 identify effects beyond the listed C2, C3, L1, and L2 limits. The prior plan and build brief add governing context omitted from the request’s document table. See Finding 1.
- I did not search live gate state, rigs, private or remote archives, or other worktrees. The absence of an older live sealed PASS is unverified.

## Positions

| Question | Position | Severity |
| --- | --- | --- |
| Q1 · Older model and resume | NO OBJECTION | — |
| Q2 · Case S parity | OBJECTION | THEORETICAL — A sealed case S PASS awaiting its journal end across the limit change becomes ERROR, and I have no evidence of a pending live PASS. |
| Q3 · Tested cadence | OBJECTION | THEORETICAL — A separate `after_try` call with a newly loaded config can record an untested cadence after a PASS. |
| Q4 · Cross-check at 17 and L1 | NO OBJECTION | — |
| Q5 · Crash recovery | OBJECTION | THEORETICAL — Recovery can leave a PASS without its standing entitlement once case R has runnable inputs and governing calibration. |
| Q6 · Calibration pools | OBJECTION | THEORETICAL — An enabled real-arm calibration can consume unpinned or incomplete pool inputs, and the shipped input is null. |
| Q7 · C2 disposition | OBJECTION | THEORETICAL — The wrong-cadence journal write requires a separate post-try call with changed config. |
| Q8 · Arguments | NO OBJECTION | — |
| Q9 · Test changes | SUGGESTION | — |
| Q10 · Evidence before commit | NEEDS EVIDENCE | — |

## Reasoning

**Q1.** The driver runs a train-only warm-up, then runs each challenger first and carries its summary hash to the next incumbent. G28 checks the expected source, summary, scored file, winner and frozen files. The vote uses those predecessor paths and expected checkpoint and sidecar hashes. The driver verifies the checkpoint chain before emitting the gate result. On resume, it checks the declaration, matches DONE records to the run hash and argv, and re-hashes the recorded outputs before skipping a step. I found no ordinary path that substitutes a different origin’s model and still passes. The gate checks the projected model-origin records. The driver performs the artifact checks. A real interrupted driver resume is **UNAVAILABLE** in this review. `scripts/diagnostics/e2e_walk_forward.py:338–356,1839–1874,2525–2594,2641–2677,2707–2721,2744–2761,3120–3125,3151–3214`, `agents/walk_forward_gate.py:1084–1141,2641–2652`.

**Q2.** For new case S tries with valid settings and the shipped geometry, I found parity in the block cuts, child argv and numerical grading path. The gate retains the 600 setting and leaves the older-model arm off. I verified that raising the limit leaves both exact p-values unchanged at eight blocks. It changes the recorded `max_blocks`, which changes recovery across the upgrade. See Finding 2. `configs/walk_forward_gate.json:32–36,79–87`, `agents/walk_forward_gate.py:960–990,1484–1528,1935–1966,2741–2749`, `agents/walk_forward_gate_stats.py:331–346`.

**Q3.** The declaration checks the cadence setting against the requested block length and applies the inclusive six-draw bound to each cut and the warm-up. The result must match the declared cuts and warm-up. I re-derived the geometry from the date/session keys of the hash-matched reserved dataset. A and B each have 17 graded blocks of 294–296 draws and a 296-draw warm-up. The maximum deviation is six on both. Zero margin is acceptable for this declared geometry under the owner’s inclusive rule. A changed cut that goes outside the bound should refuse before a try is charged. The result records evidence for the nominal 300-draw policy within that tolerance. The remaining entitlement gap is C2. `agents/walk_forward_gate.py:847–853,993–1001,1037–1078,1144–1173,1707–1715`, `configs/walk_forward_gate.json:59–60,79–83`.

**Q4.** L1 can be carried as a stated limit for this package. I confirmed 17 blocks on both reserved geometries, and the targeted test checks exact enumeration at 17. The 18-block path currently records `run: false` and proceeds. Enforce the limit before declaration when using a case R geometry above 17 under `block_signflip`, so the owner’s independent check remains part of the counted comparison. `agents/walk_forward_gate.py:849–853,1935–1965`, `agents/walk_forward_gate_stats.py:331–346`, `tests/test_gate_fix_s306a.py:282–284`.

**Q5.** C4 closes the retrain-record gap. Fresh and recovery paths use `_retrain_record` for mode, integer lag, origin chain, and actual cuts. Recovery also re-derives the declaration’s retrain record and compares the sealed output. Rejecting older case R PASS files that lack these fields is appropriate. The tests cover valid recovery and reject changed lineage or retrain records. Recovery validates the gate projection and grades; it does not rerun the driver’s checkpoint verifier. The remaining gap is post-PASS completion at either journal boundary in Finding 3. `agents/walk_forward_gate.py:1004–1017,2648–2657,2714–2784,2793–2829`, `scripts/diagnostics/e2e_walk_forward.py:3203–3214`, `tests/test_gate_fix_s306a_run.py:99–181`.

**Q6.** The sidecar answers the prior objection in part. The producer checks the dataset hash, reservation binding and date exclusion. The gate hashes the same pool bytes it parses and compares them with the sidecar. The pool and sidecar can still be replaced together at the configured path, and `run_calibration` discards the sidecar identity and persists only the config hash. The calibration record therefore cannot establish which pool bytes produced its result. Carry and pin the exact pool digest and record provenance before the first governing calibration. `scripts/diagnostics/wf_arm_pools.py:118–194,197–241`, `agents/walk_forward_gate.py:2024–2061,2258–2288`.

C3 may be carried while the input is null. Fix it before the first calibration with real-arm pools. An eight-block input against a 17-block geometry leaves nine blocks with two empty masks, yet the required scenario can run and govern. The resulting null measurement would characterize a different experiment. Require coverage and the configured pool size for both arms over every requested block before simulation or journal writes. A first full calibration can govern even when it fails, so an invalid first record carries a cost beyond compute. L2 may also stay a stated limit for now. An explicit `--blocks` with the full ordered case R lengths selects the right layout, and the case S geometry hash cannot satisfy R. The explicit geometry still needs its own matching pool file and provenance. `agents/walk_forward_gate_stats.py:356–362,453–470`, `scripts/walk_forward_gate.py:115–132,203–207`, `agents/walk_forward_gate.py:2078–2100,2243–2255,2386–2402`, `configs/walk_forward_gate.json:40–48`. See Findings 1 and 4.

**Q7.** I reproduced C2 with the existing fixture. A tested cadence of 600 yielded a standing record for 300 alongside `[600, 600]` after a separate `after_try` with a newly loaded config. The ordinary test and service sequences share one loaded config, so an intervening edit makes the same-config call refuse. `apply: off` stops live retrain orders and does not prevent a standing journal entry. C2 is a stated limit for this commit under the current call paths. Close it before adding post-try replay. Derive a standing cadence from the bound declaration and sealed retrain record, and refuse a conflicting current cadence. `agents/walk_forward_gate.py:478–507,3023–3076,3103–3113,3137–3153`, `agents/walk_forward_gate_apply.py:852–874,1079–1085`, `tests/attack_s304a/test_attack_s304a_run.py:47–79`.

**Q8.** The ordinary gate path audits the assembled argv before declaration and starts the same `_wf_argv` builder in `run_try`. Equal copies of gate-pinned flags are removed from the base before appending the pins. Gate-owned arms, output, declaration, and retrain flags are rejected in the base. The configured driver protects its execution entry point with the actual parser option inventory. Calling `parse_args` directly is outside that launch path. This check covers the stated duplicate, abbreviation, and help cases. Unknown options are intentionally left to argparse, so the gate’s pre-declaration audit is narrower than full argv validation. `agents/walk_forward_gate.py:770–771,849–856,1274–1305,1338–1364,1484–1528,2636–2638`, `scripts/diagnostics/e2e_walk_forward.py:407–436,3083–3101`.

**Q9.** The sandbox defaults make older geometry tests less informative about the S/R split. The explicit tests pin independent values, include a mismatch refusal with no journal line, and exercise child argv with different S and R lengths. Keep those. Update or replace the stale s304a tolerance controls with case R declaration calls while retaining their attack history. The C4 run tests use the blind suite’s `per_draw_exact` default. Add a recovery regression using the shipped `block_signflip` setting so a change in the sealed cross-check record is visible. `tests/fixtures/wf_gate/u2/harness.py:162–180`, `tests/test_gate_fix_s306a.py:112–137,282–308`, `tests/test_gate_fix_s306a_run.py:57–73,99–141`, `tests/test_walk_forward_gate_blind.py:450–464`.

**Q10.** The code positions above can be given now. The full base-versus-package fresh-copy proof remains **UNAVAILABLE** and is required before landing. It should identify expected red attack cases and distinguish any new red, skip or hang from the base. The selective fixture checks below do not constitute that proof. The driver-resume run and production `block_signflip` case R end-to-end evidence are also **UNAVAILABLE**. `CLAUDE.md:334–355`.

## Findings

1. **ALREADY RECORDED · Governing documents missing from the prior record.** Include `docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md:444–452,499–501` and `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md:317–324`. The plan calls for pools from the real arms on synthetic datasets with two or more seeds, using the actual blocking and overlap. It also requires failure, restart and duplicate-request coverage. The build brief identifies the eight required scenarios and a passing calibration for the declared geometry. These govern the first real calibration and the disposition of a recovered case R PASS.
2. **NEW · THEORETICAL · A cap-only change can reclassify a sealed case S PASS.** In an eight-block synthetic case S try, I interrupted after `gate_result.json` was sealed and before `TRY_ENDED`. The sealed PASS re-verified at 16. Changing only the cap to 17 made reconciliation end it ERROR because the full recomputed statistics record differed. The exact calculation ran at both limits and its p-values matched. Bind the recheck to the original cross-check settings, or explicitly handle the change to record metadata while requiring the same independent numerical check. Resolve any outstanding case S PASS before changing the limit if recovery still uses the current settings. `agents/walk_forward_gate_stats.py:331–346`, `agents/walk_forward_gate.py:1935–1966,2692–2698,2741–2749,2811–2828`.
3. **NEW implementation instance of the recorded restart requirement · THEORETICAL · A recovered case R PASS can close its slice without finishing the entitlement.** In a synthetic run with calibration disabled in the fixture, recovery after sealing and before `TRY_ENDED` counted PASS without `ENTITLEMENT`. A second fixture stopped after `TRY_ENDED` and before `after_try`. Restart again wrote no entitlement; calling `after_try` explicitly with the unchanged config did. Startup recovery only scans open tries and writes their end records. The normal post-try path is separate. Before the first calibrated case R try, make completion idempotent by try identity, and test both crash points and a repeated restart. This affects the policy the loop can carry forward, without changing the measured PASS. `agents/walk_forward_gate.py:2466–2487,2791–2829,3054–3076,3116–3128,3137–3153`, `agents/walk_forward_gate_apply.py:618–643,852–874`.
4. **NEW · THEORETICAL · The checked sidecar can describe a different pool size from the calibration.** The producer validates the chosen pools against the source result’s `primary_k` and records that value. The reader checks the hash and the arm/block keys but does not match that value or the distinct pool cardinalities to the gate’s `primary_k`. The simulator uses those lists as masks while the decision is parameterized by the configured k. A genuine artifact from a differently sized run could therefore measure the wrong null scenario. Include this check alongside C3’s full block coverage. `scripts/diagnostics/wf_arm_pools.py:210–239`, `agents/walk_forward_gate.py:2032–2061,2258–2266`, `agents/walk_forward_gate_stats.py:453–470,559–565`.

## Verification and checkout status

The package and manifest hashes matched the request and all 27 listed files verified in the staged checkout. The local CPU checks used the activated torch environment and a disposable archive of the named base with the package applied. The archive’s synthetic gate state is under `/tmp`. I allowed only its fixture data subdirectory through the temporary path guard in the test runner, redirected the blind harness there, and switched that fixture to the default STOP path. The runner reported two CPUs to bound automatic calibration worker selection. The production sources were kept intact. I stopped an initial staged-checkout test invocation after identifying the test fixture write locations, and reran in the disposable copy.

- `test_gate_fix_s306a.py` 22 passed, `test_gate_fix_s306a_run.py` 9 passed, `test_walk_forward_gate_retrain_s284a.py` 7 passed, and `test_wf_arm_pools_s284a.py` 8 passed.
- `test_walk_forward_gate_final3_s105a.py` 4 passed in the disposable runner. Three stats cases passed after routing synthetic gate state through the fixture directory. The selected s296a argument checks and s301a help and pool-record checks passed, 7 and 9 respectively.
- The s304a C3 control passed and the short-pool refusal test reproduced the expected failure.
- The s304a run suite had 4 passes and the expected C2 failure. Four independent synthetic checks reproduced the cross-check metadata difference, case S upgrade recovery failure, and the two case R entitlement crash points. The geometry check used date and session keys and printed only block counts and lengths.
- I read the driver’s resume path and Alpha’s reported fixture-driver results. I did not launch a real try or run a fleet, inspect live gate state, or measure TFM hit rate. The Chapter 13 counted-draw and cooldown requirements remain recorded separately.

`git status --porcelain` in the main exchange checkout when read

```text
 M docs/exchange/LEDGER.md
?? docs/exchange/to_beta/X-B123-SETTINGS_R2_ALPHA_REPLY_step1_published_trial_settings.md
?? docs/exchange/to_beta/X-WF-GATE-RETRAIN_R1_ALPHA_REVIEW_REQUEST_case_r_retrain_try.md
```

`git status --porcelain` in `/home/michael/tfm_worktrees/wfgate-20261212` when read

```text
 M agents/walk_forward_gate.py
 M agents/walk_forward_gate_apply.py
 M configs/walk_forward_gate.json
 M scripts/diagnostics/e2e_walk_forward.py
 M tests/attack2_item7/test_gate_core.py
 M tests/attack2_item7/test_io_apply.py
 M tests/fixtures/wf_gate/blind/fake_wf.py
 M tests/fixtures/wf_gate/u2/harness.py
 M tests/test_walk_forward_gate_blind.py
 M tests/test_walk_forward_gate_core.py
 M tests/test_walk_forward_gate_crosscheck_s106a.py
 M tests/test_walk_forward_gate_final3_s105a.py
 M tests/test_walk_forward_gate_stats.py
?? docs/drafts/gate_u1b_20261211/
?? docs/exchange/to_beta/X-WF-GATE-RETRAIN_R1_ALPHA_REVIEW_REQUEST_case_r_retrain_try.md
?? scripts/diagnostics/e2e_wf_retrain_selftest.py
?? scripts/diagnostics/wf_arm_pools.py
?? tests/attack_s294a/
?? tests/attack_s298a/
?? tests/attack_s304a/
?? tests/attack_s307a/
?? tests/test_gate_fix_s296a.py
?? tests/test_gate_fix_s301a.py
?? tests/test_gate_fix_s301a_run.py
?? tests/test_gate_fix_s302a.py
?? tests/test_gate_fix_s306a.py
?? tests/test_gate_fix_s306a_run.py
?? tests/test_walk_forward_gate_retrain_s284a.py
?? tests/test_wf_arm_pools_s284a.py
```
