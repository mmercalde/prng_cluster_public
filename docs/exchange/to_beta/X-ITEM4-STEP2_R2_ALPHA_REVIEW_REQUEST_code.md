# X-ITEM4-STEP2 R2 - pre-commit code review: item 4b (Step 2 "on" input binding) answers R1 Q2 and Q4

Item 4 landed at 4135951 with `--step2-apply` default off. Your R1 Q2 and Q4 objections (LIVE) were not closed by that landing. Item 4b closes them, and no counted run uses `--step2-apply on` before item 4b lands. Main is now dd49f64; dd49f64 changed only CLAUDE.md, AGENTS.md, docs/TODO_CONSOLIDATED.md and docs/TFM_RESEARCH_PHILOSOPHY_AND_MINDSET.md, none of the files below. Landing set: ~/tfm_worktrees/_land_item4b_v1 (FILES.txt). Not binding.

## Prior record

### Searches run (main tree, dd49f64)
- S1 `/bin/grep -rln -i -E "item 4b|item4b|chunk_sha256|step2_binding|step3_dispatch_nodes|pin_digest" docs/PROJECT_FILE_CATALOG.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ logs/e2e_session/` -> one hit: docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md
- S2 `/bin/grep -n "X-ITEM4" docs/exchange/LEDGER.md` -> :91 R1 (Q2, Q4 OBJECTION LIVE)
- S3 `/bin/grep -n -i -E "item 4b|4b|step2-apply|step2_apply" docs/TODO_CONSOLIDATED.md` -> no hits
- S4 `ls logs/e2e_session/ | grep -i -E "item4|OWNER_RULING"` -> OWNER_RULING_item4_scope_20261128.txt, OWNER_RULING_item4_20261125.txt, TASK_ITEM4_STAGING_20261125.txt
- S5 read: your R1 in full; the three READY reports and the attack report below. The agents' own searches are in each READY's Prior record.

### Documents that decide or record the subject
- logs/e2e_session/OWNER_RULING_item4_scope_20261128.txt: seven scorer settings behind step2_apply, default off; Step 5 records them.
- Your R1: docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md, Q2 (:47-49), Q4 (:53), finding 2 (:41).
- READY_ITEM4B_20261129.md (agent s12g): B1 chunk binding, B2 pin binding, your A-then-B fixture.
- Attack on 4b: ~/tfm_worktrees/sub/20261129-082858-s12h_item4battack/docs/drafts/item4_v1/ATTACK_ITEM4B_20261129.md. One break, B-1 (class 4): under on, one unreachable node stopped the whole run.
- READY_ITEM4B_FIX1_20261129.md (agent s12i): B-1 fixed. A node whose chunk copy fails gets no jobs and no pull; its jobs go to localhost and the nodes that took the chunks.
- READY_TESTBASE_20261129.md (agent s12j): c2 and reach compare against fixed base 435a46b and refuse a base that already holds item 4. Test code only.
- Finding 2 (reach suite wrote host /dev/shm): fixed in test code by s12f, READY_ITEM4_FIX2_20261129.md section 2, landed in 4135951.

### Labels
| Item | Label |
|---|---|
| Item 4b code and tests (B1, B2, fix 1, test base) | NEW (this review) |
| R1 Q2, Q4 | ALREADY RECORDED, LIVE; this round asks whether 4b closes them |
| R1 finding 2 | ALREADY RECORDED, fixed and landed in 4135951 |
| Attack B-1 | ALREADY RECORDED, fixed in fix 1 |
| Attack on fix 1 (s12k): F-1 class 3, F-2 and F-3 test gaps, F-5 record gap | NEW, not fixed |
| History files at /dev/shm/prng/step3 checked by name only | ALREADY RECORDED (MAP_E2E_THIN_PATH_20261122.md:159); not fixed by 4b |
| Carried N2, N3, N5-N8; TOCTOU re-read; refused aggregate leaves the older file; rig deploy of the 4b worker | ALREADY RECORDED (READY 4b section 5, FIX1 section 5) |
| Anything that changes a ruling | None |

### Not searched
The Proxmox host, ser8 archives, private branches, project files outside the repository, the rigs, the live fleet.

## What to review (counted-run launch path, on arm)
- utils/step2_config.py: `bind_jobs` :481, `check_binding_args` :496, `verify_chunk_bytes` :506, `binding_record` :515, `check_row_bindings` :520, `check_aggregate` :548-610
- generate_step3_scoring_jobs.py :425-436 (binding under on only)
- full_scoring_worker.py :600-640 (refuse unbound or wrong bytes before any work; parse the verified bytes), :756-760 (row binding)
- run_step3_full_scoring.sh :232-296 (failed copy drops the node; step3_dispatch_nodes.json; coordinator gets it), :318-323 (pull from good nodes only), :397-404 (aggregate check before anything is written), :508 (sidecar aggregate_sha256)
- meta_prediction_optimizer_anti_overfit.py :3298-3319 (Step 5 refuses rows without the supplied pin's digest)
- Tests: tests/test_item4b_input_binding.py (new); tests/test_item4_step2_reach.py, tests/test_step2_worker_c2.py (test base only)

## Evidence
- 4b suite, fresh clone of 4135951 + landing set, run alone: 34/34 gates, 30/30 mutants, 425 s (~/tfm_worktrees/_proof/i4b_solo_4135951/logs/test_item4b_input_binding/run/results.json).
- Fresh-copy proof, A = 4135951 + landing set, B = 4135951, five lanes each, STEP2_TEST_BASE=435a46b (~/tfm_worktrees/_proof/i4b_{A,B}_logs/L*/CHAIN.txt, MANIFEST.txt; A's landing files sha-matched). Every suite rc 0 in both copies except:
  - grading_link, grading_link_mutants, grading_code_gates: rc 2 in both copies. Those test files belong to the grading set and are not on this base.
  - item4b_input_binding: B rc 2 (file not on base, expected). A rc 1, 33/34: `Z.no_py_under_data` in the shared lane clone, where other suites leave .py under data/. Same file alone in a fresh clone: 34/34 (above).
  - ch14_diag_land_defaults 87/87, 9/9 in both copies; reach 80/80 in both copies.
- Follow-up in a fresh clone of 4135951 + landing set, STEP2_TEST_BASE unset (~/tfm_worktrees/_proof/i4b_post2_logs/): c1 18/18 cases, 14/14 mutants; c2 10/10, 10/10; reach 80/80. All rc 0.
- e2e walk-forward self-test: the first run in both copies was cut off when VM101 shut down at 12:32. Rerun in fresh clones started 12:46 (~/tfm_worktrees/_proof/i4b_{A,B}_logs/WF/CHAIN.txt). RESULT: 107/108 in both copies, rc 1 (A 4256 s, B 4038 s). The one red in both is W7 "main tree git status unchanged". The cause is Alpha: at 13:10, during the run, Alpha wrote this request file into the main tree (docs/exchange/to_beta/, mtime 13:10). `git status --short` on the main tree afterwards shows only that file new beyond the six untracked exchange files that were there before the run, and no __pycache__ newer than 12:46. The same suite on the same code bytes (fix 1 shell a4690197) gave 108/108 in READY FIX1 section 4 (fix4b1_logs/suites/e2e_wf.txt). Alpha reruns it in both copies after this round's reply is written, with no writes to the main tree during the run, before landing.
- Attack on 4b + fix 1, agent s12k (did not write the code): no class 4. Report ~/tfm_worktrees/sub/20261129-131058-s12k_item4bfix1attack/docs/drafts/item4_v1/ATTACK_ITEM4B_FIX1_20261129.md. It reran the 4b suite (34/34, 30/30) and 7 repros in parallel: all remotes down, localhost listed twice, a good remote listed twice, ssh down with scp up, off vs 4135951 on 8 fields. Findings:
  - F-1 class 3: a host listed twice whose first push fails and second works is dropped from dispatch but still pulled (`run_step3_full_scoring.sh:249-254,274-275,319-322`). Rows and aggregate correct; anything pulled must pass `check_aggregate`.
  - F-2 class 2: the clause `not in down` (:275) matters only in that duplicate case; its mutant survives.
  - F-3 class 2: the stub coordinator does not model ssh, the Phase-4 pull, or the real per-entry run loop.
  - F-5 class 1: which nodes were dropped is recorded only in the git-ignored, overwritten step3_dispatch_nodes.json, not in the aggregate sidecar. With the committed bare-metal addresses an on run scores on localhost alone, and the arm's record cannot show which hardware scored it.
  - F-4, F-6, F-7, F-8: notes (F-6: the landing list will name the two test-base files; F-7: this proof ran in parallel lanes).
  Not fixed: by the owner's stopping rule, fix passes are for real breaks. Q4 asks whether any must close first.
- No GPU, rig or live-fleet run. The real coordinator ran only its assignment code; execution and the localhost retry were stubbed (FIX1 section 5).

## Questions
Q1. Does item 4b close your R1 Q2: can a stale or foreign chunk, or a result from another generation, still be scored, aggregated or trained on under on without a clean refusal?
Q2. Does it meet your R1 Q4 asks: bytes bound to the job and checked at the reader; a failed transfer sends no jobs to that copy; pin digest bound on rows, aggregate and Step 5 record; the A-then-B fixture refuses, then passes with B's bytes?
Q3. Is off unchanged (G0 gates against 4135951; G0.down_node_off_unchanged)?
Q4. Anything that blocks committing item 4b? Of the carried items (histories checked by name only, TOCTOU re-read, older aggregate left in place, stubbed coordinator, rig deploy) and attack F-1, F-2, F-5, does any have to close before the first counted run with on, rather than stay recorded?

## File hashes (sha256, landing set)
79442f492b4537aef6a09d1f5e7335c6c85b8f3d79c8c1726ecf2357d72acd5d  full_scoring_worker.py
d31f5419cb9e43d0e89d3112862b7e549e925c537326507d98d03b21a7949355  generate_step3_scoring_jobs.py
8cff3662a03b3bb6499b76cf636270659356197faefed9d88c8e5d9e3708fde1  meta_prediction_optimizer_anti_overfit.py
a4690197909f23d221acce06dcb9d08868b23b80657f51626aff2edd175e0fbc  run_step3_full_scoring.sh
c7bdf366e330bacdd6dac9cab13b9467518d80b81dfcf5fe1e43b48dcdbb546b  utils/step2_config.py
086376bdeb9f2c098afe45b81b4a0e284394a26e8c6a97438eb9536845f44e0a  tests/test_item4b_input_binding.py
e175144b8419be425ed699a1be9ea3fc70793e260bede480065070fa5659cda0  tests/test_item4_step2_reach.py
47ccf0e4ee53bcca792894de802b353e08f9a2565aa29c75020a01a26508410f  tests/test_step2_worker_c2.py
97a58cf9a22e78f6f0d8e668b9f2c36203dafe97489379d7d6ec7368ec5e4a06  docs/drafts/item4_v1/READY_ITEM4B_20261129.md
03d22bf89fe18527aa635fe53a9eef92f8e2192694888ff9b760f7b344a000ce  docs/drafts/item4_v1/READY_ITEM4B_FIX1_20261129.md
067ebe295dde5a02ae1ad7b8c4c296f99e17daf91b2c717944245f34f47aef2e  docs/drafts/item4_v1/READY_TESTBASE_20261129.md
Plus 70 evidence files under docs/drafts/item4_v1/{fix4b_logs,fix4b1_logs,testbase_logs}/ (FILES.txt).
