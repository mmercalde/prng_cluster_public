# X-SELFPLAY-NN R3 - Alpha review request: CODE review before commit, after the R2 fixes (selfplay trains the neural net, to-do item 3)

## Prior record

Searches and documents: as in R1 and R2 (`docs/exchange/to_beta/X-SELFPLAY-NN_R1_ALPHA_REVIEW_REQUEST_selfplay_neural_net.md`,
`docs/exchange/to_beta/X-SELFPLAY-NN_R2_ALPHA_REVIEW_REQUEST_code_before_commit.md`) and your R1 and R2 reviews
(`docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md`, `docs/exchange/from_beta/X-SELFPLAY-NN_R2_BETA_REVIEW.md`).
Added since R2, all under `docs/drafts/selfplay_nn_v2/` in the landing set unless named:
- Fix pass 2, rulings G1 to G4 (your R2 Q1 three LIVE rows and the Q4 suggestion): `READY_FIX2_CODE_SELFPLAY_NN_20261127.md`,
`READY_FIX2_SUITE_SELFPLAY_NN_20261127.md`.
- Attack 2 (an agent that wrote none of the code) and fix pass 3, rulings H1 to H3: `ATTACK2_SELFPLAY_NN_20261128.md`,
`READY_FIX3_CODE_SELFPLAY_NN_20261128.md`, `READY_FIX3_SUITE_SELFPLAY_NN_20261128.md`; the lead's mock edit
`LEAD_EDIT_i3_mock_edit.py.txt` and its gate `READY_MOCKGATE_SELFPLAY_NN_20261128.md`.
- H4 (one catch-all in `run()` records any episode that raises): `LEAD_EDIT_i3_h4_edit.py.txt`, `READY_H4GATE_SELFPLAY_NN_20261128.md`.
- Attack 3 (class-wide: every raise, swallow and return point on the NN-status path, 36 listed) and H5:
`ATTACK3_SELFPLAY_NN_20261128.md`, `LEAD_EDIT_i3_h5_edit.py.txt`, `READY_H5GATE_SELFPLAY_NN_20261128.md`.
The attack 3 harness was rerun on the H5 code: every case it broke now holds (`/home/michael/tfm_worktrees/_proof/a3v4.out`).
- The three stale suites (your R2 Q5): fixed and carried in this landing set, `docs/drafts/stale_tests_v1/READY_STALE_TESTS_20261127.md`.
- Owner rulings: `logs/e2e_session/OWNER_RULING_item3_beta_r3_20261127.txt`, `logs/e2e_session/OWNER_RULING_beta_rounds_item3_r3_guard_r2_20261128.txt`.
Labels: G1 to G4 ALREADY RECORDED (your R2); H1 to H5, the mock rule and their gates NEW; N-2 (below) ALREADY RECORDED as status
in `ATTACK3_SELFPLAY_NN_20261128.md`; the three stale-suite fixes NEW.
Not searched: the host, the rigs, ser8 archives, the private repository.

## Request

- Date 2026-11-28. From Team Alpha to Team Beta. **Review class: CODE review before commit.** Round 3, approved by the owner.
Nothing is committed.
- **Base commit:** `33f21ea`.
- **Landing set (read-only for you):** `/home/michael/tfm_worktrees/_land_item3_v5/` (list `FILES.txt`; sha256 in
`/home/michael/tfm_worktrees/_proof/i3v5_A_logs/MANIFEST.txt`). Code as in R2, plus `tests/ch14_wave2_mutants.py`,
`tests/test_ll8_attribution_cycle.py`, `tests/test_registry_ll_register.py` (the stale-suite fixes).
- **Fresh-copy proof** (`/home/michael/tfm_worktrees/_proof/i3v5_proof_run.sh`, CPU only, all cores, both phases at once):
A = clone of `33f21ea` + landing set; B = clone of `33f21ea` unchanged. Logs `i3v5_A_logs/CHAIN.txt`, `i3v5_B_logs/CHAIN.txt`.
**A: 20 of 20 suites green.** `selfplay_nn` 40/40 gates, 53/53 mutants. `ll8_attribution_cycle` 30/30, `ch14_wave2_mutants` 36/36,
`registry` 14 passed, `ch14_diag_land_defaults` 87/87. B: 15 green, 5 red, each one fixed by the landing set
(`selfplay_nn` absent; the three stale suites; `ch14_diag_land_defaults` 83/87 on the lscpu probe).
- **Recorded changes to default behaviour** (trees-only, no lane-1 option set):
(1) an `error` or `mock` result never becomes a candidate (on `33f21ea` the zero-fitness `error` result and the 0.5 `mock`
result could be emitted under the tracked threshold `-1.0`);
(2) model names in the config file are checked at load, and an unknown name is refused (H2);
(3) a telemetry snapshot write failure no longer fails the episode (H5, `modules/learning_telemetry.py`).
Everything else on the default path is pinned by G-DEFAULT, G-TREE-IDENTITY, G-TST-DEFAULT and G-STEP6-SAME as in R2.
- **Known and not fixed (N-2):** when an episode raises after the NN arm finished, H4 records the episode as
`incomplete/episode_exception` and the per-model evidence of the finished NN is not kept. The episode is never a candidate.
- Not covered: anything on the card (F3 residual, F5, F6 on hardware), real data, WATCHER.

No hit rate is measured or claimed anywhere in this item.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (five)

Q1. **Your R2 Q1 and Q4 as fixed** (G1 to G4). NN-only no-winner, empty or unreadable input, trainer-unavailable, the relative
record path outside the invocation folder, and the exact `lscpu --parse=core` argv. Does each now hold?

Q2. **The NN status record as a class** (H1 to H5, attack 3). Is there any path left where an opted-in run ends with the NN
arm missing, mislabelled or reported complete when it failed, or where a raised or interrupted episode leaves no record?
`selfplay_orchestrator.py` `run()` except clauses and `_record_raised_episode`.

Q3. **The three default-behaviour changes** above. Any objection to any of them landing as part of item 3?

Q4. **The three stale-suite fixes.** Does any of them weaken what the suite asserts, rather than re-pin it to `33f21ea`?

Q5. **N-2.** Any objection to landing item 3 with N-2 recorded as status and not fixed?
