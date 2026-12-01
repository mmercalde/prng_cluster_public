# X-ITEM4C R3 - Team Alpha pre-commit code review request

2026-11-30 PST. Item 4c (Step 2 history binding: train/holdout history files hashed per job, checked by worker,
aggregate and Step 5; Step 5 tied to the current Step 3 result). Round 3, after fix 2 and fix 3. R2 was returned at intake because its
Prior record listed no searches (`docs/exchange/from_beta/X-ITEM4C_R2_BETA_REVIEW.md`); this round adds them. The
candidate, evidence and questions are unchanged from R2.

Base: main `2eb65de` (K1+K2+K5 landed at 15:00 today on top of `d1dfa3f`; it touches none of the 8 files below).
Candidate: landing folder `/home/michael/tfm_worktrees/_land_item4c_v3/` (8 files, list in its FILES.txt).

| sha256 | file |
|---|---|
| 1c9d2417377778d37370750fdeaea1403019a7edbd51f6d216a3a0ca61902f4d | run_step3_full_scoring.sh |
| 8293f0ff590da7b9611c567ce0666b74545d2858540c76fe8ef4b87a455e7e17 | tests/test_item4b_input_binding.py |
| 4d46e851842ae11ea8a720256b3a04580f151f0d74ec90be77e55cbfd8116e51 | tests/test_item4_step2_reach.py |
| 82d3f78107259f25f255b50ea14ad08b24aba9661916a498886041877f545afb | tests/test_item4c_history_binding.py |
| 4de76488600446ec880c60c793d28e7858e781a74b91ab86078acf6921ca3c9c | full_scoring_worker.py |
| d04b818152283583473d8e384530930c1e25baca225e5348e725314e8afc0da9 | generate_step3_scoring_jobs.py |
| e4e14a809178aab7db09fd4aa7888417c5afbe609a0dd0378061748b0a779d70 | meta_prediction_optimizer_anti_overfit.py |
| 1855fce69ad280cc18f236bdb93dfe67cd015093320d71a01b422f7a78d5a266 | utils/step2_config.py |

## Prior record

**Searches run** (2026-11-30 17:15 PST, main tree at `2eb65de`, read only). Scope S = `docs/PROJECT_FILE_CATALOG.md
docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`.
Command form: `grep -rliE "<query>" S`.

| # | Query | Files hit (read) |
|---|---|---|
| S1 | `item.?4c` | `docs/TODO_CONSOLIDATED.md`; Beta reviews X-ITEM6-PLAN R1/R3, X-OUTCOME-K125 R1, X-ITEM4C R1/R2; the X-ITEM4C R1 request |
| S2 | `step2_on_history` | only this request (the fix-3 design is new to the record) |
| S3 | `X-ITEM4C` | Beta reviews X-ITEM6-PLAN R1/R2/R3, X-OUTCOME-K125 R1, X-ITEM4C R1/R2; LEDGER |
| S4 | `step3_result` | only this request (fix-2 field, new to the record) |
| S5 | `history_binding` | X-ITEM4C R1 request and review |
| S6 | `WATCHER_MANAGED_RAMDISK` | `docs/PROPOSAL_Unified_Ramdisk_Steps_3_and_5_v1_1.md`, `docs/CHAPTER_4_AUDIT.md`, `docs/CHAPTER_4_FULL_SCORING.md` (the preload design; none covers `on` bytes left in the cache for an `off` run) |
| S7 | `grep -nE "4c" docs/TODO_CONSOLIDATED.md` | `:39` item 4 row (4c lands before the first counted `on` run), `:40` compare-failure row, `:41` grading row, `:42` K1+K2+K5 row, `:53` item 7 row |
| S8 | `ls logs/e2e_session/ \| grep -iE "4c\|land_auth"` | `OWNER_RULING_item4c_and_offon_20261129.txt`, `OWNER_RULING_item4c_compare_failure_20261130.txt`, `OWNER_RULING_land_auth_4c_outcomeK_20261130.txt`, `OWNER_RULING_grading_land_auth_20261130.txt`, relay logs R1/R2 |
| S9 | Read in full | the four build/attack reports listed below; X-ITEM4C R1 request and review |

The fix-3 agent's own searches are in its READY report, section "Prior record" (S1-S7 there).

**Labels.** ALREADY RECORDED: the 4c timing and strict compare rule (owner rulings below; TODO `:39-40`); R1's LIVE
objections (R1 review); attack B-1 and N-1..N-5 (s12t report); the R1 Q5 items before the first counted `on` run
(R1 review; item 7). NEW: the fix-2 and fix-3 designs (on-only dir, `on_history_layout`, `step3_result` record),
attack notes N-A and N-B (s12v report), the i4c3 proof results. CHANGES A RULING: none.
Not searched: hosts beyond VM101, rigs, ser8 archives, the private repository, live run state.

**Records that decide or record the subject**

- R1 request and review: `docs/exchange/to_beta/X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md`,
  `docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md` (LIVE: Q1/Finding 2, Q2, Q4/Finding 3, Q6).
- Owner rulings: `logs/e2e_session/OWNER_RULING_item4c_and_offon_20261129.txt` (4c lands before the first counted
  `on` run); `OWNER_RULING_item4c_compare_failure_20261130.txt` (strict compare at landing, option 2 later);
  `OWNER_RULING_land_auth_4c_outcomeK_20261130.txt` (lead lands 4c when its attack has no BREAK, the lead
  fresh-copy proof passes, and Beta has no LIVE objection). Tracked in `docs/TODO_CONSOLIDATED.md` item 4 row and
  the compare-failure row at `2eb65de`.
- Build and attack reports (worktrees, read only):
  - fix 2: `/home/michael/tfm_worktrees/sub/20261130-100421-s12s_4cfix2/docs/drafts/item4_v1/READY_ITEM4C_FIX2_20261130.md`
  - fix 2 attack (1 BREAK, B-1): `/home/michael/tfm_worktrees/sub/20261130-111910-s12t_4cfix2attack/docs/drafts/item4_v1/ATTACK_ITEM4C_FIX2_20261130.md`
  - fix 3: `/home/michael/tfm_worktrees/sub/20261130-115851-s12u_4cfix3/docs/drafts/item4_v1/READY_ITEM4C_FIX3_20261130.md`
  - fix 3 attack (0 BREAK, 7 notes, 4 test gaps): `/home/michael/tfm_worktrees/sub/20261130-131530-s12v_4cfix3attack/docs/drafts/item4_v1/ATTACK_ITEM4C_FIX3_20261130.md`
- R1 Finding 1 (governing records omitted) is ALREADY RECORDED; those rulings are carried into the item 7 plan, not
  into 4c. Nothing here changes a ruling.

## What changed since R1

1. **R1 Q1 / Finding 2 (Phase 6 can refuse a published result) and Q2 - fix 2.** The digest record is published
   only after Phase 6 accepts the aggregate, by temp file plus rename, and carries `step3_result` (the run's
   artifact paths and digests). A Phase 6 refusal leaves no usable record, so the default Step 5 handoff refuses.
   The record removal at the top of a real `on` run (fix 1) is kept. See fix 2 READY.
2. **R1 Q4 / Finding 3 (failed `on` copy changes the next `off` run) - fix 2.** `.ready` is removed before any
   history change, on localhost and on each remote; a remote whose removal fails is left out before any copy.
3. **Attack s12t B-1 (a SUCCESSFUL `on` copy over the default names, read later by an `off` run whose preload
   skips the node: headroom, `--dry-run`, WATCHER-managed partial preload) - fix 3.** Under `--step2-apply on`
   the CLI histories go only to an on-only dir of the Step 3 ramdisk,
   `<ramdisk>/step2_on_history/<train sha256>_<holdout sha256>/<basename>`, on localhost and each remote. On jobs
   name that dir; the shell takes the dir from the jobs after `on_history_layout` checks it matches the jobs' own
   hashes (exit 3 otherwise). Nothing an `off` run reads is written by an `on` run. `utils/step2_config.py:708-778`,
   `run_step3_full_scoring.sh:301-349,376-387`, `generate_step3_scoring_jobs.py:437,445-448`.
   `ramdisk_preload.sh`, the off job paths and the off shell path are unchanged.
4. R1 Q3 (compare route, strict rule) had no objection; unchanged.

## Evidence

**Agent s12u (fix 3), 7/7 suites green.** 4c suite in its own fresh clone: gates 75/75; red rows 55/55 (37 `B.`
at d1dfa3f, 5 `R.` before fix 1, 7 `F.` on fix 1, 6 `F2.` on fix 2); mutants 50/50. New B-1 gates are red on fix 2
(for example 35 of 40 off rows differ) and green on fix 3, where the off aggregate equals d1dfa3f's.

**Attack s12v on fix 3: 0 BREAK.** Notes: N-A (new) - after an `on` run the next `off` preload always reloads; under
WATCHER with a failing reload the `off` run stops with rc 1 where d1dfa3f gives rc 0 (fails closed); N-B (new) -
`on_history_layout` checks only the last two dirs of each job path, not the ramdisk root; N-1..N-5 from s12t
re-measured, unchanged (N-1 publish dies after rename; N-2 Phase 6 checks only the first row; N-3 Step 5 does not
compare `step3_result` paths with the paths it reads; N-4 older on pair survives a failed off Step 3, by design;
N-5 leftover temp record after SIGKILL). 4 test gaps.

**Lead fresh-copy proof `i4c3` on main `2eb65de`** (logs `~/tfm_worktrees/_proof/i4c3_{A,B}_logs/`; result files
kept; A = main + the 8 files, sha256 matched in every A clone; B = main):

| part | A | B |
|---|---|---|
| walk-forward self-test (own clone) | 108/108, rc 0 | 108/108, rc 0 |
| item4c_history_binding (own clone) | gates 75/75, red-on-base 55/55, mutants 50/50, rc 0 | absent on main (rc 2, expected) |
| item4b_input_binding (own clone) | gates 34/34, mutants 30/30 | gates 34/34, mutants 30/30 |
| 3 suite lanes (32 suites incl. grading link 62/62, K125 11/11, Step 2 reach, launcher C1, worker C2, e2e step3 selftest) | all done; 44 of 45 suites rc 0 | all done; same results |
| failures | root `test_prediction_generator.py`: 12 failed | the same 12 failed |

A has no failure beyond B's. The root prediction-generator failures are PRE-EXISTING (TODO "not placed" row).

## Questions

- **Q1.** Do fix 2 and fix 3 close R1's LIVE objections on Q1/Finding 2, Q2 and Q4/Finding 3, and attack B-1?
- **Q2.** On-only dir design: keyed by both history hashes, no cleanup added (standalone preload wipes it; under
  `WATCHER_MANAGED_RAMDISK` one small dir per distinct pair stays until `clear_ramdisk`), no headroom check (a full
  `/dev/shm` fails closed). Any objection for this commit?
- **Q3.** N-A (the `.ready` removal is kept; under WATCHER a failing reload now stops an `off` run that d1dfa3f
  would let run on the cache): acceptable as fail-closed, or must it change before commit?
- **Q4.** N-B, N-1..N-5 and the 4 test gaps: may they stay as recorded follow-ups for this commit? Your R1 Q5 items
  (one frozen run scope, positional cutoff check, fresh studies) stay due before the first counted `on` run, which
  item 7 owns.
- **Q5.** Commit: with the proof above, is there a LIVE objection to landing the 8 files on `2eb65de`?

Yardstick: these are plumbing gates. Whether `on` beats `off` is a hit-rate question against `k/1000` on unseen
draws, measured by item 7's paired walk-forward. Nothing here measures it.
