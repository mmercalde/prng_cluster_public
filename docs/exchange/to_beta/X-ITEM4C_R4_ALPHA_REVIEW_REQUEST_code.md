# X-ITEM4C R4 - Team Alpha pre-commit code review request

2026-11-30 19:40 PST. Item 4c, round 4: fix 4, which answers your R3 Finding 2 (LIVE) and Q3. Order changed by
the owner today (18:02): attack, then Beta, then the lead fresh-copy proof once on the bytes you clear, then land.
So the lead proof for fix 4 has NOT run yet; it runs after this round.

Base: main `2eb65de`. Candidate: `/home/michael/tfm_worktrees/_land_item4c_v4/` (8 files + FILES.txt).

| sha256 | file | vs v3 (R3 candidate) |
|---|---|---|
| 744c179f994320615346eb96b4200b2aa0a7d2d391c33e80d8ba581b5695d2d3 | run_step3_full_scoring.sh | changed |
| ecb9a1c503d769d088c0570d1f1c5a984e1eb272a4501e94fa64fc6c26023d02 | tests/test_item4c_history_binding.py | changed |
| 8293f0ff590da7b9611c567ce0666b74545d2858540c76fe8ef4b87a455e7e17 | tests/test_item4b_input_binding.py | same |
| 4d46e851842ae11ea8a720256b3a04580f151f0d74ec90be77e55cbfd8116e51 | tests/test_item4_step2_reach.py | same |
| 4de76488600446ec880c60c793d28e7858e781a74b91ab86078acf6921ca3c9c | full_scoring_worker.py | same |
| d04b818152283583473d8e384530930c1e25baca225e5348e725314e8afc0da9 | generate_step3_scoring_jobs.py | same |
| e4e14a809178aab7db09fd4aa7888417c5afbe609a0dd0378061748b0a779d70 | meta_prediction_optimizer_anti_overfit.py | same |
| 1855fce69ad280cc18f236bdb93dfe67cd015093320d71a01b422f7a78d5a266 | utils/step2_config.py | same |

## Prior record

**Searches run.** The R3 request's searches S1-S9 (`docs/exchange/to_beta/X-ITEM4C_R3_ALPHA_REVIEW_REQUEST_code.md`,
section "Prior record", run 17:15 PST at `2eb65de`; the main tree's tracked files have not changed since) stand
for this round. Added for R4 (19:38 PST, read only):

| # | Query / read | Result |
|---|---|---|
| S10 | Read in full: `docs/exchange/from_beta/X-ITEM4C_R3_BETA_REVIEW.md` | Q1, Q2 NO OBJECTION; Q3, Q5 LIVE (Finding 2); Q4 SUGGESTION; Finding 1 (authorization named fix 2) |
| S11 | `ls logs/e2e_session/ \| grep -iE "4c\|land_auth\|batching"` | adds `OWNER_RULING_land_auth_4c_fix4_and_batching_20261130.txt` |
| S12 | Read: fix 4 READY and fix 4 attack reports (paths below); their own "Prior record" sections list the agents' searches | - |
| S13 | `grep -rn "step2_on_history" --include=*.py --include=*.sh .` (attack s12x) | only `run_step3_full_scoring.sh` and `utils/step2_config.py`; no code creates a symlink there |

**Records that decide or record the subject**

- Your R3 review (above). Owner rulings: `OWNER_RULING_item4c_and_offon_20261129.txt`,
  `OWNER_RULING_item4c_compare_failure_20261130.txt`, `OWNER_RULING_land_auth_4c_outcomeK_20261130.txt`, and
  `OWNER_RULING_land_auth_4c_fix4_and_batching_20261130.txt` (17:45 PST: the advance landing authorization covers
  fix 4 under the same three conditions; 18:02 PST: Beta before the proof). This answers your R3 Finding 1.
- fix 4 build: `/home/michael/tfm_worktrees/sub/20261130-174348-s12w_4cfix4/docs/drafts/item4_v1/READY_ITEM4C_FIX4_20261130.md`
- fix 4 attack: `/home/michael/tfm_worktrees/sub/20261130-184214-s12x_4cfix4attack/docs/drafts/item4_v1/ATTACK_ITEM4C_FIX4_20261130.md` (evidence in `attack_s12x/` beside it)

**Labels.** ALREADY RECORDED: R3 Finding 2 and its settling test; the symlink class (attack s12n T-1); stale but
consistent default cache on base (`X-E2E-GRADE_R1` :53). NEW: fix 4; attack notes N-1 (wider reach of the symlink
class), N-5 (two refresh gates weaker than their names). CHANGES A RULING: none.
Not searched: hosts beyond VM101, rigs, ser8 archives, the private repository, live run state.

## The change

One code file. `run_step3_full_scoring.sh`: the two `.ready` removals that fix 2 added and fix 3 kept are removed
(localhost block about `:298-306`; remote loop about `:378`). An `on` run now writes only into the on-only dir
`step2_on_history/<train sha256>_<holdout sha256>/` and never touches the default names or `.ready` on any node.
Everything else of fix 1, fix 2 and fix 3 is kept; 6 of the 8 files are byte-identical to v3. This is the shape
your R3 Q3 offered ("preserve the default cache sentinel while staging the private histories") and the control you
ran ("omitting both removals returned the base result").

## Evidence

**Build s12w.** 4c suite: gates 82/82; red rows 58/58 (incl. `F3.` rows: the new gates are red on v3, for example
localhost new/new against stubnode old/old, 35 of 40 off rows differ); mutants 54/54 (mutants that reinstate either
removal are killed). New gates run your sequence: warm caches, good `on` run, rewrite the default histories as
Step 1 does, full `off` run; each requires the job-path bytes on every node, the off rc and the off aggregate to
equal the same sequence at `2eb65de`. Other suites: 4b 34/34 gates, 30/30 mutants; Step 2 reach 80/80; worker C2
10/10 and 10/10; launcher C1 18/18 and 14/14; e2e step3 selftest 18/18; grading link 62 passed.

**Attack s12x: 0 BREAK.** Your sequence in 24 cases on 1, 2 and 3 nodes (remote headroom skip, local headroom
skip, `--dry-run`, WATCHER-managed with a failed train or holdout transfer): every off run matched base. A failed
`on` copy followed by `off` is closed (R1 Finding 3). Phase 6 refusal leaves no record and Step 5 `on` refuses
(R1 Finding 2). The fix-3 note N-A (off under WATCHER stopping with rc 1 after an `on` run) is gone. The attack
reran the 4c suite: 82/82, 58/58, 54/54 (its exit code was not captured).

Attack notes, not BREAKs under the owner's stopping rule:
- **N-1.** A symlink planted by hand at `step2_on_history/<key>` pointing at the ramdisk root makes an `on` run
  write the default names; with fix 4 `.ready` stays, so every later off run on that node reads the `on` bytes
  (fix 3 needed a skipped preload). No code creates such a link; the planter must know both hashes and could
  already overwrite the default names directly. Possible guard: refuse when the realpath of the on-only dir is not
  under the realpath of the ramdisk, locally and over ssh.
- **N-2.** One small on-only dir (about 125 KB) is retained per distinct pair until a reload or `clear_ramdisk`.
- **N-3.** Base reads a stale but consistent default cache after Step 1 rewrites the histories. Fix 4 restores
  base behaviour; it does not change it. Pre-existing, not 4c's.
- **N-4.** s12t N-4 and N-5 unchanged.
- **N-5.** Two of the new refresh gates are weaker than their names (`skip_seen` is trivially true for the
  no-skip and WATCHER-partial cases; under fix 4 the WATCHER gate's failing scp is never reached). They are still
  red on v3 and kill their mutants. The attack probed those cases directly (24-case matrix).

## Questions

- **Q1.** Does fix 4 close R3 Finding 2 and Q3?
- **Q2.** N-1 (hand-planted symlink): must the realpath guard land with 4c, or may it be a recorded follow-up
  before the first counted `on` run?
- **Q3.** N-5 (weak gates) and the attack's test gaps: follow-ups, or before commit?
- **Q4.** N-3 (stale default cache on base after Step 1 rewrites the histories): recorded as a pre-existing item
  outside 4c. Any objection to that placement?
- **Q5.** With the lead fresh-copy proof still to run on these exact bytes (A = `2eb65de` + v4, B = `2eb65de`;
  walk-forward 108/108 required; 4b and 4c in their own clones), is there a LIVE objection to landing v4 once that
  proof passes?

Yardstick: plumbing gates only. Whether `on` beats `off` is measured by item 7's paired walk-forward against
`k/1000` on unseen draws.
