# X-RANDOM-SCREEN R2 - Team Alpha pre-commit code review request (final round)

2026-12-04 PST. Round 2 of thread X-RANDOM-SCREEN. Written by Alpha (lead).

**This is the last round on this thread.** Owner, 2026-12-04 06:53, verbatim: "Agreed "one short round 2, and
no round 3 whatever Beta says"". Anything you raise goes to the owner with the lead's position. Please keep to
the changed lines and to cases that can happen on this system as it runs today.

Review class: **BEFORE COMMIT** (Step 1 launch path). Base: main `7cd4158`. Nothing of this is committed.

Candidate: one patch, `/mnt/scratch/s92/s92_random_sampler_r2.patch`, sha256
`beaf5ec782650d41e10f619d23fab3ae7ef5cd8ac8343602d04b0876ef6b2c94` (273,887 bytes). It is applied, uncommitted,
in `/mnt/scratch/s92/beta-r2` (a clone at `7cd4158`). **All file:line anchors below are in that tree.** Read
there; do not write there. The R1 candidate is unchanged at `/mnt/scratch/s91/beta-s90d`.

| sha256 after apply | file | lines changed since R1 |
|---|---|---|
| 935576961b4b49a88b1e7b7431154cffdfafdfe1c4b8b8d8ccdc64da8f93ffce | window_optimizer.py | 9 |
| 6d2b80d74996dc13ed3691fd48d4a85b43d60a44d7d2d4a2b3b407a950351b66 | window_optimizer_bayesian.py | 59 |
| 4c5b4b12f4c514dbb19b1ff3ad085109b044bd1a33da03d5b1a27fee44f683f2 | window_optimizer_integration_final.py | 21 |
| c6b107be157cdfabc96ffc39f7433a236a49271f13dedfa759dc790c789d3647 | utils/step1_sampler.py | 165 |
| ba2065b8f5e6e666117fb884dbeb687c4e05abcce38e4f4234b8fc4903a61e82 | tests/test_step1_random_screen.py | 1011 |
| f60959d5d23901c8ac1142f7ea54f1137c3a3939ea0c3258fed5517dc5f32010 | docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md (fix passes 2, 3, 4 at :329, :488, :644) | |
| 86736fa2d64265bdf39174ee135fe235464b8b7330d9833427099ebbb3d18a26 | docs/drafts/item6_v1/ATTACK_s92x-attack_20261204.md (new) | |
| e2ca8cd6ac788b3f9dfbf454a8474b4336444ef2dd5f0f03d3e763437cac511e | docs/drafts/item6_v1/ATTACK_s90dx-attack_20261204.md (as in R1) | |

("lines changed" = `diff` lines against the R1 candidate.)

## Prior record

**Searches.** Your R1 Finding 1 named three records the R1 request missed. The fix agent read them at the cited
lines and carried them into the READY note (`:336-349`): `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:3-8,
159-171,259-269`; `docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md:199-215`;
`docs/SAMPLER_BEARING_v1.md:355-368`. The attack agent's searches are in its report, section "Prior record". The
lead did not re-run them. The lead read the agents' reports and the R1-to-R2 line counts above; the lead did
not re-read every changed line.

**What already decides this.** Your R1 review (Q1 and Q3 OBJECTION LIVE). `SAMPLER_BEARING_v1.md` section 5.1:
a resume needs the sampler recorded in the study's `user_attrs` and checked on resume; Q1 below implements it.
Owner, 2026-12-04 06:50, of attack finding #3: "Go ahead and fix this as well"
(`logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt`).

**Labels.** The two fixes: ALREADY RECORDED as owed (your R1). NEW: the same rule on the n_parallel above 1
resume route, which R1 did not name; "a random study is never resumed"; `complete` written at hop 2.
CHANGES A RULING: none.

**Not searched.** ser8 archives, the private repository, the rigs.

## What changed since R1

1. **Q1, identity.** A fresh random study records its sampler identity (label, class, seed) in the study before
   its first trial (`window_optimizer_bayesian.py:860-863`; `utils/step1_sampler.py:188-211`). A default study
   gets nothing new.
2. **Q1, resume.** A study carrying a random identity is never resumed, by any sampler or seed: a named resume is
   refused before any trial, automatic selection skips it (`window_optimizer_bayesian.py:743-807`;
   `utils/step1_sampler.py:214`). A study with no identity resumes under the default label as before.
3. **NEW, the n_parallel above 1 route.** It had its own resume pick with the same weakness. It now uses
   `default_resume_pick` (`window_optimizer_integration_final.py:3186-3210`; `utils/step1_sampler.py:268-343`):
   stores are opened read-only; a named study with an identity is refused; automatic selection takes the newest
   readable study with none; a store that exists but cannot be read is refused by name and skipped in automatic
   selection (owner 06:50); a named study whose store does not exist is created and runs as at `f66b534`.
4. **Q3, provisional writes.** Under random, both provisional writes of `optimal_window_config.json` carry the
   verified sampler record (`window_optimizer_bayesian.py:179,221-222,313-314,931`).
5. **Q3, complete.** Under random, the study body and hop 3 no longer mark the file complete
   (`window_optimizer_bayesian.py:948-957`; `window_optimizer_integration_final.py:3836-3840`). Hop 2 marks it
   complete only after the final config is written, and only if the file holds exactly the expected record
   (`window_optimizer.py:1349-1356`; `window_optimizer_bayesian.py:353-369`; `utils/step1_sampler.py:251`). A
   direct `optimize_window` call with no hop 2 leaves it in progress.

## Evidence

- Final proof (fix pass 4): seven suites, one run each, each in its own clone, all rc 0; logs
  `/mnt/scratch/s92/proof4/`. `tests/test_step1_random_screen.py`: 20/20 gates, 60/60 mutants. The other six
  (test_step1_screen, test_window_anchor_brief2, test_s172_d6_2_checkpoint_reconciliation,
  test_step0_switches_item6c, test_miner_skip_switch, test_step1_bayes_storage_path) pass.
- The new gates fail on the R1 candidate in the two ways you reproduced (READY `:351-441`).
- Default path: G-DEFAULT-RESUME compares default fresh, named-resume and automatic-resume runs with the
  `f66b534` code (trials, attributes, files; two timestamps masked); since fix pass 3 it also runs the real
  unseeded default entrypoint.
- Attack s92x (an agent that did not write the code), on fix pass 2: 1 BREAK (the n_parallel pick created an
  empty store for a named study that did not exist), 2 WEAK in code, 5 WEAK gate gaps (11 surviving mutants),
  2 NOTE. Fix pass 3 fixed the BREAK, #2 and #9 and added gates that detect those mutants; fix pass 4 fixed #3.

**Not run.** No attack pass after fix passes 3 and 4 (owner rule: one attack round per fix). In fix pass 3 the
random-screen suite ran twice (a mutant credit line in the test file changed between the runs; no product code
did). Any GPU, rig or real-draw run. The full n_parallel route with real partition workers. An interrupt during
the final write.

## Known and left open

- On the single-process route, a named study whose store exists but cannot be read still starts a fresh study
  under a new name, as at `f66b534`; the n_parallel route refuses. Left as the base behaves.
- A hot journal left by a crashed writer would read as unreadable (reasoned from SQLite's rules, not run).
- A random study made before this change carries no identity. Only development runs made any.
- R1's open items are unchanged: attack s90dx #12 and #13, the warm-start pin, WATCHER cannot pass the keys,
  `sampler_module` and `optuna_version` unchecked. To-do rows `docs/TODO_CONSOLIDATED.md:92-93`.

## Questions

Allowed answers: `NO OBJECTION` / `OBJECTION` (with `LIVE` or `THEORETICAL`) / `SUGGESTION` / `NEEDS EVIDENCE`.

- **Q1.** Is your R1 Q1 objection closed? Can a default (TPE) run still append a trial to a study created
  under the random sampler, on the single-process route or the n_parallel route?
- **Q2.** Is your R1 Q3 objection closed? Can a file `optimal_window_config.json` still say complete without
  the matching sampler record, at the standard path or an `--output` path?
- **Q3.** Is a default run unchanged from `f66b534`: its trials, its study attributes, its files, and its
  resume behaviour on both routes, including the cases added in fix passes 3 and 4?
