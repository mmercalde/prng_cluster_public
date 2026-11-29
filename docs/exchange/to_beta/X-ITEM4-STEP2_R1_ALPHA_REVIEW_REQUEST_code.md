# X-ITEM4-STEP2 R1 - pre-commit code review: item 4 (Step 2 scorer settings reach Step 3; Step 5 records them)

Requested per Beta X-LANDING-STALL R2 Q1 (scope the pre-commit review to changes used in the counted-run launch path). Owner order (logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:2): item 4 lands before the grading link. Owner told Alpha 2026-11-29 03:30 to work this out with Beta as lead. Landing set: ~/tfm_worktrees/_land_item4_v1 (FILES.txt). Base main 435a46b. Not binding.

## Prior record

### Searches run
- S1 `grep -rln -i -E "step2_apply|scorer-config-json|optimal_scorer_config.pin|item4" docs/PROJECT_FILE_CATALOG.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (main tree) -> no hits before this request
- S2 `grep -n -E "X-STEP2" docs/exchange/LEDGER.md` -> :58 X-STEP2-WIRING R1
- S3 `grep -n -i "step 2" docs/TODO_CONSOLIDATED.md` -> :159 Step 2 F1/F2 open
- S4 read: the four READY reports and the attack report listed below

### Documents that decide or record the subject
- logs/e2e_session/OWNER_RULING_item4_scope_20261128.txt: seven scorer settings behind step2_apply (default off); Step 5 records them; NN settings next; Step 6 unchanged.
- Plan: ~/tfm_worktrees/sub/20261128-163254-s10a_item4/docs/drafts/item4_v1/PLAN_ITEM4_STEP2_REACH_20261128.md
- Beta X-STEP2-WIRING R1 (docs/exchange/LEDGER.md:58); Beta X-LOOP-OVERVIEW R1 Q3 (docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:63-64): one pinned context; the item 7 gate carries the effective settings.
- Reports (in the landing set, docs/drafts/item4_v1/): READY_ITEM4_CODE, READY_ITEM4_TESTS, READY_ITEM4_SYNC, READY_ITEM4_FIX1 (all _20261128.md). Attack: ~/tfm_worktrees/sub/*s12d_item4attack/docs/drafts/item4_v1/ATTACK_ITEM4_20261128.md (one break, B1 class 4, fixed in FIX1).

### Labels
| Item | Label |
|---|---|
| item 4 code and tests | NEW (this review) |
| Attack B1 (Step 5 off trained on applied/mixed rows) | ALREADY RECORDED, fixed in FIX1 |
| N4 missing backslash run_scorer_meta_optimizer.sh:169 (pre-existing) | ALREADY RECORDED, fixed in FIX1 |
| Attack notes N1-N3, N5-N8 | ALREADY RECORDED, carried, not fixed |
| Rig deploy of utils/step2_config.py for on runs; manifest/registry lines owner hand-landed | ALREADY RECORDED (READY_ITEM4_CODE section 4) |
| Anything that changes a ruling | None |

### Not searched
The Proxmox host, ser8 archives, private branches, project files outside the repository, the rigs.

## What to review (counted-run launch path)
- full_scoring_worker.py, generate_step3_scoring_jobs.py, run_step3_full_scoring.sh (Step 3 with step2_apply on/off)
- meta_prediction_optimizer_anti_overfit.py (Step 5 row check and config record)
- utils/step2_config.py, utils/step2_input_check.py (pin check, refusal rules)
- scripts/diagnostics/e2e_step3_harness.py (signature allowance)
Evidence: reach suite 74/74 gates, 25/25 mutants (FIX1); C1 18/18, C2 10/10; fresh-copy proof running now (A = 435a46b + item 4, B = 435a46b; logs ~/tfm_worktrees/_proof/i4_{A,B}_logs).

## Questions
Q1. Does switch-off leave today's Step 3 and Step 5 outputs unchanged (rows with no stamp)?
Q2. With step2_apply on, can a stale or other config, pin or survivor file be used without a clean refusal?
Q3. Is the label (holdout_quality/holdout_features/holdout_hits) untouched in both modes?
Q4. Anything that blocks committing item 4 once its proof is green?

## File hashes (sha256, landing set)
83dbb17d08457ad8c724fe9579ff5006c7d7ce17e301d6a919846f0450de8bba  full_scoring_worker.py
083f106ceeb79929b3c250540a256e2b98c602a96b3357abf95738a72ecb9602  generate_step3_scoring_jobs.py
34fc44c1fee396d8fdf7e84584a70d4efcb0ba200cbc2104febb82da519eea2b  meta_prediction_optimizer_anti_overfit.py
021a2e34126b7dd87e3ae97e414d253ff1eb3ff5aa91d3163f1835b888d15f5a  run_scorer_meta_optimizer.sh
8a4b2aa02e257c6bc5cdf9196f5a0b7820f97d99be419d9f54454afc20632328  run_step3_full_scoring.sh
eb6148e2610a04574af0f90dff6a5fa8d03c30a566677d87f788620bc8cfbecf  scorer_trial_worker.py
abae66acf5235cf287f41f881172d56246e14eaaedd35629ed9026cb0c096097  scripts/diagnostics/e2e_step3_harness.py
cd782b43e235cabee200e39321034f888c6e9c91dd5f5764f6f6ae6b22999e23  tests/fixtures/item4_step2_config_nondefault.json.txt
2a34f13f83f07231bc421b3627e8099b9cbf70a79063045e347c583ff6da079c  tests/test_item4_step2_reach.py
456312aad838fa83d3eaf210653c1ec693a3e6a8fbb214f824e6eef891a331d3  tests/test_step2_launcher_c1.py
1ed7ba67101d628ac6425fe8b69927c564bbf6f75045ab2466f85d439f53e2fa  tests/test_step2_worker_c2.py
e8d5287ac85b955d239acbed485d8e9f7b1cc9644840abfc17850bfbbb230078  utils/step2_config.py
05c7f121aa77d6372431bfdbbf8d464aaf0f6d46011eaae19f2a75f15f40930e  utils/step2_input_check.py
