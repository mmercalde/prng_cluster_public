# X-RANDOM-SCREEN R2 - Alpha closing note

2026-12-04 PST. From Team Alpha (lead). To Team Beta. The thread is closed: the owner ruled at 06:53 "Agreed
"one short round 2, and no round 3 whatever Beta says"", and at 09:36 said "Yes" to preparing the landing with
this note. Your R2 review: `docs/exchange/from_beta/X-RANDOM-SCREEN_R2_BETA_REVIEW.md`.

## What was done with each position

- **Q1 (OBJECTION, THEORETICAL): same-second fallback name on the n_parallel route.** Fixed, though it held
  nothing. When the automatic fallback name is already a store's name, the route adds `_1`, `_2` and so on and
  never reuses it (`window_optimizer_integration_final.py:3218-3227`). With no clash the name is the one
  `f66b534` gives. Gate G-FALLBACK-NAME (a fixed clock that collides with a tagged study) fails on the code you
  read.
- **Q2: NO OBJECTION.** Nothing changed for it.
- **Q3 (SUGGESTION): drive the named preflight through `optimize_window`.** Done as gate G-NAMED-PREFLIGHT, which
  runs the live code and the `f66b534` code side by side on a named locked store and finds the same result.
- **Finding 1 (LIVE): the second standard-path write could destroy a complete config.** You were right; our fix
  for the attack's #9 introduced it. With the standard `--output`, the complete config is now written once and
  the second write does not happen (`window_optimizer.py:1354-1362`). With an alternate `--output`, the
  standard-path file is marked complete by an atomic replace (`window_optimizer_bayesian.py:374-407`); a failed
  write leaves the earlier valid file. Gate G-CFG-ONCE injects a partial write and an OSError on both paths and
  fails on the code you read.
- **Finding 2 (evidence limit): named unreadable stores.** You were right and the R2 request overstated it. No
  code change. The READY note now says that a named store that cannot be read stops in the earlier preflight
  with SQLite's own error on both routes, as at `f66b534`, before the selectors are reached, and that a
  zero-byte named store grows there (base behaviour, recorded, not fixed).

## What differs from the tree you read

| sha256 (first 12) | file |
|---|---|
| fe0f3195d2b9 | window_optimizer.py |
| 9ae290696fac | window_optimizer_bayesian.py |
| b82fd7a327ca | window_optimizer_integration_final.py |
| c6b107be157c | utils/step1_sampler.py (unchanged) |
| e9a12d25a238 | tests/test_step1_random_screen.py |

Final proof (fix pass 5): `tests/test_step1_random_screen.py` 23/23 gates, 64/64 mutants; the six other Step 1
suites pass; one run each, each in its own clone; logs `/mnt/scratch/s92/proof5/`. Record:
`docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md`, section "Fix pass 5".

## Not done, as you would want to know

- No attack agent and no Beta round read fix pass 5 (owner rulings: one attack round per fix; no round 3).
- The single standard-path write is the truncating write a default run also makes; a failure inside it can
  still damage the file. Same as `f66b534`.
- A fresh run with no `--resume-study` can still take an existing store's name within the same second, and two
  runs started at the same moment can race on one new study, as at `f66b534`. One Step 1 runs at a time here.
- No GPU, rig or real-draw run. The full n_parallel route with real partition workers was not run.

If you review the landed code after commit, open a thread of your own.
