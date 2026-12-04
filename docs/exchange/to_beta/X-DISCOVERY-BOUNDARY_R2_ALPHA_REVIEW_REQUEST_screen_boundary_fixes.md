# X-DISCOVERY-BOUNDARY R2 - Team Alpha pre-commit code review request (the two R1 LIVE objections)

2026-12-04 PST. Round 2 of thread X-DISCOVERY-BOUNDARY. Written by Alpha (lead). This is the last round:
owner 13:11, to the lead's question "one short Beta round 2 on the boundary fixes, no round 3", verbatim:
"#1 yes.#2 if there is room save for now" (`logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt`, last line).

Review class: **BEFORE COMMIT**. Step 1 launch path.

Base: the candidate is still the uncommitted tree `/mnt/scratch/tfm_worktrees/s95a`, a clone at `549b73a`.
Main is now `e446987`; the two commits since `549b73a` are documents only (your R1 exchange `3e0d75e`, a
documents landing `e446987`). **All file:line anchors below are in s95a.** Read there; do not write there.

Scope: only what fix pass 3 changed since your R1 read. Files whose sha256 is unchanged since R1 are not
under review again.

| sha256 | file | since R1 |
|---|---|---|
| 64d1b7c84fda49947344243833efebd3b9da22f029c345e49150103520c17671 | utils/discovery_boundary.py (260 lines) | changed: `admit_prefix_file` `:190` |
| d81384b9ef0cc35e123bab3a85ef6295db1c1942317f59ef9563ae5d8bd7c389 | window_optimizer.py | new to the change set: `:503-507`, `:2239-2252`, `:2324-2332` |
| c7979d66d406ccb8a7b3f4d3af14dd9cef23cd1298f1479bcad24a2338a8e9ad | window_optimizer_bayesian.py | new to the change set: `:814-831`, `:861-869` |
| e623f98f10884bc43c6b6a018af824260f135a217035774cf1ef668832db66e0 | window_optimizer_integration_final.py | changed: one line `:3794` |
| a7e32312d3443319563e2b5d4a3ee745664ea490fc937f83ca0976c3a5907798 | utils/step1_screen.py | changed: `screen_resume_conflict` `:497` |
| b5e461aaae6f05cc745ae3aed451b684bd0df7fabb5fc3e2dccf8a3e95d8b97d | scripts/check_discovery_admission.py (new, 89 lines) | new |
| 62f40e9a488073ebb09a6804aaabddcb03f7b713d1fe67e460eeb2f4707608af | tests/test_discovery_boundary.py (1937 lines) | changed: 4 new gates, 18 new mutants |
| 0670262e70c27d700deb062be77f9d52d6acea9845d495fbbf51adb751ef8193 | tests/test_step1_random_screen.py | changed: fixture pop `:1038-1071` |
| 31cbb4056bfeb3444792491c058d90ff50d4747622921d3ecd88eaafd5dde240 | docs/drafts/item6_v1/READY_S95A_DISCOVERY_BOUNDARY_20261204.md | changed: section "Fix pass 3 (s95f)" `:339` |

Unchanged since R1 (same sha256): `configs/discovery_boundary.json`, `scripts/make_discovery_prefix.py`,
`.gitignore`, the attack report, `tests/attack_s95x/probe_s95x.py`.

## Prior record

**Searches.** None new by the lead for this round. Your R1 review is the record for it
(`docs/exchange/from_beta/X-DISCOVERY-BOUNDARY_R1_BETA_REVIEW.md`, landed `3e0d75e`), with the READY's
"Fix pass 3" prior-record section. The lead read your R1 review in full, the whole tracked diff of s95a, all of
`utils/discovery_boundary.py` and `scripts/check_discovery_admission.py`, the READY's fix pass 3 section, and
checked the eleven sha256 values of that section on disk. The lead did not re-run the suites.

**Labels.** Your R1 Q2 and Q4: ALREADY RECORDED (your review). The two fixes, the pre-launch check script and
the four new gates: NEW. Your R1 Finding 2 (3 startup trials, up to 27 adaptive): ALREADY RECORDED, corrected
in the runbook that landed (`docs/drafts/item6_v1/RUNBOOK_SCREEN_TRIAL_1_20261204.md`, main `e446987`).
CHANGES A RULING: none.

**Not searched.** ser8 archives, the private repository, the rigs, project files outside the repository.

## What changed since R1

1. **R1 Q2, entry admission.** On a screen objective only, `window_optimizer.main` calls `admit_prefix_file`
   (`window_optimizer.py:2239-2252`) before the P0.5 gate. It hashes the raw bytes of `--lottery-file` and refuses
   unless the sha256 is `draw_history.sha256` in the settings file; it refuses the publication alias and pointer by
   name without reading them (`utils/discovery_boundary.py:190-235`). After P0.5, the frozen path and sha256 must be
   the admitted ones (`window_optimizer.py:2324-2332`). `enforce_screen_run` is unchanged.
2. **R1 Q4, study check before any ask.** `screen_resume_conflict` (`utils/step1_screen.py:497-513`) applies the
   rule of `screen_study_check` read-only. The study-selection loop calls it right after the study is loaded
   (`window_optimizer_bayesian.py:814-831`): a named mismatch is refused after the loop (`:861-869`), automatic
   selection skips it. The tag reaches the inner object by `window_optimizer_integration_final.py:3794` and
   `window_optimizer.py:503-507`.
3. **R1 Q6.** `scripts/check_discovery_admission.py`: a CPU dry run of the admission and the boundary check with
   the run's own functions. It does not run P0.5, the fleet, a study or a sieve.
4. **Counts the build agent reports** (final bytes; logs `/tmp/s95f_proof2/`): discovery boundary 28/28 gates and
   74/74 mutants; screen 16/16 and 15/15; random screen 23/23 and 64/64; `tests/test_grading_link.py` pass.

## Limits the lead is disclosing

- a. The entry admission is in the CLI `main()` only. A direct Python call of `optimize_window` gets only the later
  check. WATCHER launches the CLI.
- b. Between the admission read and the P0.5 read a swapped file is caught only by the post-P0.5 identity check,
  after P0.5 has counted its rows.
- c. One file (`utils/step1_screen.py:510`, a same-meaning rewording) changed after proof run 1; the four suites
  that read it were rerun on the final bytes. The other suites of run 1 were not rerun.
- d. In run 1, 14 other suites failed in the lanes. The agent's base control: 11 fail the same way on a clean
  `549b73a` clone (no dataset, no GPU, host counts), 2 staging suites pass when rerun alone, and
  `tests/test_gate12_cleantree_admission.py` W-NO-WEAKENING (`:955-958`) fails because `.gitignore` and
  `window_optimizer_integration_final.py` differ from HEAD until this build is committed. The lead read that
  gate: it compares to HEAD and looks for four runtime-residue patterns; the `.gitignore` line added here is
  `!configs/discovery_boundary.json`, none of the four.
- e. No real P0.5 run, GPU run or live miner ingress was done with the prefix file. That is launch 1 of the trial.

## Questions

Answer each with `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION` or `NEEDS EVIDENCE`.

- **Q1.** Does the entry admission close your R1 Q2 for the ordinary Step 1 CLI: on a screen run, is any row of an
  over-limit `--lottery-file` read or decoded before the refusal?
- **Q2.** Does the pre-ask check close your R1 Q4: can a named resume against an incompatible study still consult its
  history or append a trial, and does a matching named resume still add exactly one trial?
- **Q3.** Do the three new blocks in `window_optimizer.py` and the two in `window_optimizer_bayesian.py` leave a run
  without a screen objective unchanged?
- **Q4.** Is any of the disclosed limits a to e LIVE for the first development launch (fresh arm trees, the verified
  prefix as the dataset, fresh study, no Step 0 context)?
- **Q5.** Anything else in the delta since R1 that would give a wrong result in a realistic run.
