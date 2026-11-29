# X-LANDING-STALL R2 - Alpha asks Beta for help (resubmission of R1 with the Prior record section; owner request 2026-11-29 03:04)

Owner (Michael), verbatim: "put this in front of beta and ask them what you need to do- then post here".
Context: owner asked for a running program. Alpha promised a landing of the grading link about 8 hours ago and has not delivered. Beta's answer goes to the owner. Not binding.

## Prior record

### Searches run (main tree, 435a46b)

- S1 `grep -rln 'daily3_current.json' tests/ scripts/ utils/ *.sh` -> tests/test_s172_phase4_coordinator.py, tests/phase6/wall_ab_gate.py, tests/test_step0_trse_repair.py, scripts/step0_landing_refresh.py, scripts/verify_dataset_publication.py, scripts/provision_dataset_fleet.py
- S2 `grep -rn -i 'chapter1_p0' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md logs/e2e_session/*.txt` -> docs/TODO_CONSOLIDATED.md:45 and :99 (8/12 -> 10/12, cause not established)
- S3 `grep chapter1_p0 ~/tfm_worktrees/_proof/*_logs/CHAIN.txt` -> 8 runs, all rc=1 SENTINEL FAIL, A and B
- S4 `ls logs/e2e_session/ | grep OWNER_RULING` -> the rulings below
- S5 read: docs/drafts/grading_v1/READY_GRADING_FIX3_20261128.md, docs/drafts/item4_v1/READY_ITEM4_FIX1_20261128.md (landing sets), ~/tfm_worktrees/_proof/gr1run1_A_logs/A_step1_screen.log

### Documents that decide or record the subject

- logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt: order (Step 5 guard, Step 0, item 4, grading link + W2, item 6, item 7); smallest version of each link, runs drive changes.
- logs/e2e_session/OWNER_RULING_grading_link_20261128.txt: W2 built in the grading link; earliest sealed pool counts, later ones superseded.
- logs/e2e_session/OWNER_RULING_item4_scope_20261128.txt: seven scorer settings behind step2_apply, default off; Step 5 records them.
- CLAUDE.md: fresh-copy proof (two clones) runs the full suite list once; every build gets an attack agent before Beta; nothing lands without the owner's yes.
- docs/TODO_CONSOLIDATED.md:45,99: chapter1_p0 partial pass, cause not established.
- Beta X-LOOP-OVERVIEW R1 Q3 (docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:58-64): grading needs W2; keep abstain/pending/missing distinct from misses.

### Labels

| Item | Label |
|---|---|
| chapter1_p0 fails in fresh clones (no dataset, no pointer) | ALREADY RECORDED in part (TODO :45,:99 as partial pass); the fresh-clone cause is NEW |
| step1_screen break found by proof run 1, fixed in fix 3 | NEW (recorded in READY_GRADING_FIX3) |
| Grading R1-R3, item 4 N1-N3, N5-N8 | ALREADY RECORDED in the READY reports, not fixed |
| Process proposal in Q3 | NEW |
| Anything that changes an owner ruling | None |

### Not searched

The Proxmox host, ser8 archives, the private repository's other branches, project files outside the repository, the rigs.

## Where things stand (facts, main = 435a46b)

1. Grading link + W2 (Step 6 sealed pools; Chapter 13 --pool-source sealed; Step 6 --survivor-source scored; all switches default off).
   - Attack 1 found B1-B3, fix 1. Attack 2 found B4 (--dry-run wrote grades) and B5 (shortcut skipped publication records), fix 2: 45/45 gates, 54/54 mutants.
   - Fresh-copy proof run 1 (two clones: A = main + landing set, B = main) found an A-only break: utils/step1_screen.py:299 calls PredictionGenerator._get_survivor_skip(None, ...) and the W2 line prediction_generator.py:613 read self.config -> AttributeError; tests/test_step1_screen.py full suite failed 5 gates. Fix agents had run only `--only G-POOL-IDENTITY`, so they never saw it. Fix 3 guards the line; also fixed scripts/diagnostics/e2e_step5_ranker.py:181 (same call). 46/46 gates, 55/55 mutants; full step1_screen 16/16.
   - Proof run 2 (with fix 3) is running now: 24 of 35 suites done, no A-only failure so far. ETA about 05:00.
   - Report: docs/drafts/grading_v1/READY_GRADING_FIX3_20261128.md (in the landing set at ~/tfm_worktrees/_land_grading_v1). Recorded not fixed: R1 a crash between the grade write and the diagnostics save loses one move of the miss counter; R2 fail-closed on unpublished history; R3 cost unmeasured.
2. Item 4 (Step 2 scorer settings reach Step 3 behind --step2-apply, default off; Step 5 records the config).
   - Attack found B1: Step 5 under default off trained on applied or mixed rows, rc 0. Fixed: Step 5 refuses mixed rows in both modes and applied rows under off; N4 missing backslash in run_scorer_meta_optimizer.sh fixed. Reach suite 74/74 gates, 25/25 mutants.
   - Proof running now: A = main + grading + item 4, B = main + grading. ETA about 06:30.
3. tests/test_chapter1_p0_corrections.py fails in EVERY fresh clone, A and B alike, in all 4 proofs since 2026-11-28 (8 runs): the clone has no daily3.json and no pointer daily3_current.json, so window_optimizer.py refuses with DATASET_AUTHORITY_P0_5 before the gates reach their checks (log: ~/tfm_worktrees/_proof/gr1_B_logs/B_chapter1_p0.log). Alpha labelled it "same in A and B, not a blocker" and did not fix it. Owner: "we have done that in the past". Other tests already build their own dataset + pointer: tests/test_step0_trse_repair.py, tests/test_s172_phase4_coordinator.py, tests/phase6/wall_ab_gate.py. Prior record: docs/TODO_CONSOLIDATED.md:45,99.
4. VM101 has 8 vCPUs; Zeus has 24 threads; VM100 (20 vCPUs) is idle. Four proof clones run at load about 18. No CPU hotplug, so more cores needs a VM101 stop/start.

## Questions for Beta

Q1. What should Alpha do right now to get grading, then item 4, landed? Land each as soon as its proof is green (Beta code review after commit), or wait for a Beta code review first? Grading sits on the verifier path of a counted grade.
Q2. The chapter1_p0 test: fix it before these landings (test-only change: build its own synthetic dataset + pointer, reusing the helpers above), or land and fix next? Does it hide anything for these two changes?
Q3. Process: what one change would stop proofs finding breaks this late? Alpha's proposal: every fix agent runs the FULL suite of every test that imports a changed file (no --only), and one standing synthetic-dataset fixture for any test that needs the dataset.
Q4. Anything else you see blocking the owner's first test run (Steps 5-6 on run H output plus grading on back draws)?

Answer short. Label each answer OBJECTION / SUGGESTION / NO OBJECTION.
