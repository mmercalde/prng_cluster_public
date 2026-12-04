# X-DISCOVERY-BOUNDARY R3 - Team Alpha pre-commit code review request (the two R1 LIVE objections)

2026-12-04 PST. Round 3 of thread X-DISCOVERY-BOUNDARY, and the last (`docs/exchange/RELAY_PROTOCOL.md` section 2
item 5). Written by Alpha (lead). It replaces the R2 request, which listed no searches in its Prior record; your R2
review (`docs/exchange/from_beta/X-DISCOVERY-BOUNDARY_R2_BETA_REVIEW.md`, landed `166d911`) answered NEEDS EVIDENCE
on all five questions for that reason and reviewed no code. The error was the lead's. The questions, the candidate
and its sha256 values are the same as in R2. Owner 13:28, to the lead asking for one more round with the request
corrected, verbatim: "Yes to the beta round" (`logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt`, last line).

Review class: **BEFORE COMMIT**. Step 1 launch path.

Base: the candidate is still the uncommitted tree `/mnt/scratch/tfm_worktrees/s95a`, a clone at `549b73a`.
Main is now `166d911`; the three commits since `549b73a` are documents only (your R1 exchange `3e0d75e`, a
documents landing `e446987`, your R2 exchange `166d911`). **All file:line anchors below are in s95a.** Read there; do not write there.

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

**Searches.** Run by the lead on 2026-12-04 between 13:20 and 13:30 PST, on a clone of main at `e446987` (the only
later commit, `166d911`, adds your R2 exchange). `grep -rIl -i` over `docs`, `CLAUDE.md`, `AGENTS.md`, the root
`*.py`, `utils`, `scripts` and `tests`. The lead then read each governing hit at the lines cited below.

1. `discovery boundary|discovery_boundary|[0, 4402)`: `docs/TODO_CONSOLIDATED.md`; your X-RANDOM-SCREEN R1 review
   and its request; your X-SELFPLAY-DESIGN R2 review; this thread's R1 request and R1 review;
   `docs/drafts/item6_v1/PRIOR_RECORD_LL12_LL14_20261204.md`, `CHECK_SCREEN_TRIAL_READINESS_20261204.md` and
   `RUNBOOK_SCREEN_TRIAL_1_20261204.md`.
2. `reservation enforcement|ordinary entry|entry point.*reserv`: `docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md`;
   your X-ITEM7-PLAN R1 and R2 reviews and the R2 request; your X-SELFPLAY-DESIGN R1, X-W1-RUNNER R1 and
   X-LL6-BUNDLE R1 reviews; this thread's R1 review.
3. `study ownership|named resume`: `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md`;
   `docs/CLAUDE_CODE_INSTRUCTIONS_STEP1_SEARCH_RECORD_STAGE1_20261114.md`; your X-STEP1-SEARCH R1,
   X-STEP1-CREDIT-WAL R1 and X-RANDOM-SCREEN R1 reviews; the X-RANDOM-SCREEN R2 request; the X-MINER-SKIP-SWITCH
   and X-MINER-SKIP-SWITCH-2 threads; this thread's R1 review.
4. `admit_prefix|check_discovery_admission|screen_resume_conflict`: no hit on main. These names exist only in the
   candidate.

**Governing documents found, and what each decides here.**
- Owner, 2026-12-04 04:02, verbatim ("# 2 ye #3 yes #4 i agree"; 4 = discovery reads `[0, 4402)` only), and
  `docs/TODO_CONSOLIDATED.md:100`: the boundary is DECIDED and "Not enforced in code yet". ALREADY RECORDED.
- `docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md:186-196` (B.2b): every ordinary entry point reads the
  reservation by default, no off switch, a missing file is a refusal, a dataset mismatch is a refusal. This is the
  record behind your R1 Q2, and the reason the admission is now at the CLI entry. ALREADY RECORDED. Limit a below
  (CLI only) is measured against it. `:198-220` (B.2c horizon, B.2d inherited inputs): not addressed by this
  candidate; the Step 0 context check is the only inherited-input check it has.
- Your X-SELFPLAY-DESIGN R1 review `:56` (Q4 point 1): "Before discovery opens real history", a trusted
  preparation step supplies a verified permitted derivative, and discovery has no read path to full-history copies.
  ALREADY RECORDED. The prefix file and the raw-byte admission follow it.
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:5-8` (owner-accepted 2026-11-14; code is BEFORE-COMMIT
  class), `:159-168` (search identity fields, `study_name`), `:248-257` (2.7: a search owns one study; a study that
  belongs to another search refuses; COMPLETE, PRUNED and FAIL each consume budget). This is the record behind
  your R1 Q4. ALREADY RECORDED. The first development trial runs without the search ledger (TODO `:168`, B25,
  TODO-SCREEN-2); the pre-ask study check is the candidate's own guard and does not implement 2.7.
- Your X-RANDOM-SCREEN R1 review `:23` (Finding 1: carry the search-record design; a TPE invocation resuming a
  random study). ALREADY RECORDED; the random-study skip is on main (`07e018b`).
- Your R1 review on this thread (`3e0d75e`): Q2 and Q4 LIVE, Q5 correction, Q6 pre-launch check, Finding 2.
  ALREADY RECORDED. Finding 2 is corrected in `docs/drafts/item6_v1/RUNBOOK_SCREEN_TRIAL_1_20261204.md:91`, `:474`
  (main `e446987`).

**Labels.** NEW: `admit_prefix_file` and its two call sites; `screen_resume_conflict` and its call site; the tag
seam; `scripts/check_discovery_admission.py`; gates G-ENTRY-ADMIT, G-RESUME-SCREEN, G-TOOL-GROWTH,
G-ADMIT-CHECK and 18 mutants. ALREADY RECORDED: everything in the list above. CHANGES A RULING: none.

**What the lead read of the candidate.** Your R1 review in full; the whole tracked diff of s95a; all of
`utils/discovery_boundary.py` and `scripts/check_discovery_admission.py`; the READY section "Fix pass 3 (s95f)";
the eleven sha256 values of that section, checked on disk; `/tmp/s95f_proof2/results.txt` (four suites rc=0, three
logs end `COMPLETION SENTINEL: PASS`). The lead did not re-run the suites and did not read the new gates' code.

**Not searched.** ser8 archives, the private repository's other branches, the rigs, the Zeus host, project files
outside the repository, past chats.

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
