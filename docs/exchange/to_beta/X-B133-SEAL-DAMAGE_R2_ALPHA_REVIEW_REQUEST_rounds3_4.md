# X-B133-SEAL-DAMAGE R2: Alpha review request. CODE review before commit (row B133, rounds 3 and 4 answer R1)

## Prior record

**Thread check.** This continues X-B133-SEAL-DAMAGE.
- R1 request: `docs/exchange/to_beta/X-B133-SEAL-DAMAGE_R1_ALPHA_REVIEW_REQUEST_seal_damaged_outcome.md`.
- R1 review: `docs/exchange/from_beta/X-B133-SEAL-DAMAGE_R1_BETA_REVIEW.md`. It holds four LIVE objections (Q2, Q3, Q5, Q10), one THEORETICAL (Q7), and suggestions Q4, Q8 and Q9.
- `LEDGER.md:162` is the R1 row. Its status column reads `BOUNDARY VIOLATION`, so this request states the boundary again under "Where the work is".
- `DEFERRED.md:58` defers R1 Q7.

**Searches run.** These ran in the review clone at main `74878fb` plus the package, with `grep -rlaE` over scope `S` (the same scope as R1).

| Pattern | Files | Read, and what it settles |
|---|---|---|
| `B133` | 9 | Row B133 (`docs/TODO_CONSOLIDATED.md:383`), the R1 pair, `DEFERRED.md:58`, `LEDGER.md:162`, and the scraper R3 and X-DESIGN-1219 files already cited in R1 |
| `X-B133` | 4 | The R1 pair, DEFERRED and LEDGER |
| `due_unsettled\|release_record_error\|not_counted` | in code only | No ruling outside this package's records |
| `outcome_known_backfill` | 5 | **New since R1.** K4 part 1 landed as `6358dbd` (2026-12-20 1:17 PM). `scripts/outcome_known_backfill.py:20,22` imports `pool_contract` and `scripts.stage_release` (`LEGACY_ALIAS_NAME`, `stream_paths`). Its tests are `tests/test_k4_outcome_known_backfill.py` and `tests/attack_s439a`, `attack_s445a` and `attack_s450a`. See Q9. |

Also read in full: `READY_s460a.md` (round 3), `ATTACK_s474a.md` (the attack on round 3) and `READY_s479a.md` (round 4, the last).

**Not searched:** the rigs, the SER8 archives, the private repository, and project files outside the repository. The git-ignored owner ruling file was used only as quoted below.

**Owner rulings that decide this round** (git-ignored ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, quoted):
- **2026-12-20 8:15 AM block, item 1.** "B133 round 3: yes ... Scope is exactly Beta R1's four LIVE objections Q2, Q3, Q5 and Q10, with Beta's remedies and gates, plus Q7 (null is not missing), Q9 (correct the gate claims) and Q8 (narrow the parity wording). Q2 breaks the owner's 3:31 PM rule 'released as not counted is never counted later', so a stated limit is not enough."
- **Same block, item 2.** "E1 (K03): confirmed ... E2 (SD35): confirmed with Beta's Q5 correction: a fresh decision is recorded when the governing side changes."
- **2026-12-20 1:05 PM block, item 1.** "B133 fourth round: yes, F2, F3 and F5 only ... F1 and F4 are stated limits under the Q7 deferral (DEFERRED.md:58) ... F7 needs no change. Adopt A03, A04, A08 and A13. Then Beta R2 on X-B133-SEAL-DAMAGE, then the proof. This is the last round. Anything it leaves goes to the owner as limits."

**Labels**

| Item | Label |
|---|---|
| R1 Q2, Q3, Q5, Q10 fixes and Q7, Q8, Q9 (round 3, s460a) | NEW (code), answering R1 |
| ATTACK_s474a F1 to F7 | ALREADY RECORDED (owner 1:05 PM) |
| F2, F3, F5 fixes (round 4, s479a) | NEW |
| F1, F4 as limits; F7 no change | ALREADY RECORDED (owner 1:05 PM; `DEFERRED.md:58`) |
| K4 (`6358dbd`) imports `pool_contract` and `stage_release` | NEW to this thread (Q9) |
| 24 h / 48 h anchors; B179 | ALREADY RECORDED, separate rows, built after B133 lands |

No CHANGES A RULING item.

## Request

- **Review class:** BEFORE COMMIT. This is the grading and release path. The owner lands it by hand.
- **Base commit:** `74878fb4235340a0dd4a128d34e4361fca8710ab` (current main).
  - The package was built on `0d55b28`.
  - Since then K4 part 1 landed (`6358dbd`, 7 paths) and then B120 (`74878fb`, 3 paths, test-only).
  - Neither landing touches a file in this package. The package applies to `74878fb` unchanged.
- **Where the work is:** `/home/michael/tfm_worktrees/b133-beta-r2-20261220`.
  - It is a clone of `74878fb` with no remote. Its commit hooks refuse.
  - The package is applied and uncommitted. `git status` shows six modified files. `tests/test_seal_damaged_b133.py` and `tests/test_attack_s474a.py` are untracked.
  - Records are in `docs/drafts/b133_fix_r4_20261220/` (read-only). `SHA256SUMS_lead` lists all 12 files. `inputs/` holds round 3 and its attack.
  - **Boundary:** write nothing in that clone or in the main checkout except your review file. Run anything under `/tmp`.
  - That tree holds no real draw, dataset, pointer, sealed ledger, receipts, grade, release-record or notices file. Do not open any of these in the main tree.
- **Files under review (lines, +/- against main, sha256):**
  - `pool_contract.py` (2,211; +711/-25) `08e9e1f56e167ccd5fcb26779fee20876ad76a2af2f1edff3915742570d3c36e`
  - `scripts/stage_release.py` (588; +97/-7) `979de4da98b42e89344afd1205614246e5bec846cf39e65c83f9701810dba77c`
  - `chapter_13_diagnostics.py` (1,437; +95/-11) `faec53f3a15df2a3ba9da28790d4bc5bb0097e4e02efa14c7f8f0885ed7441dd`
  - `tests/test_seal_damaged_b133.py` (new, 2,349; 51 gates) `fa77790c54aeb16f7974f426f742aef4e98aa72e6b228da9fb251dc8fd104ad0`
  - `tests/test_attack_s474a.py` (new, 528; 13 tests, 3 strict xfail) `effc871ee84bfc3968235988a127148dd13d475ad4deb404aeaf2b1f0b704bba`
  - `tests/test_stage_release_k3.py` (1,172) `60f575d1462bbcd57ab307ac5370f099977b9f67619a830eb950f77d50d7a404`
  - `tests/test_c13_audit_result_g.py` (1,105) `7f2f2c21d25467b57ab29ad78f1e3f3d4006a466ccb30c8ccfbd410b45c81fcd`
  - `tests/test_grading_code_gates.py` (720) `97c4728d15dc3a38115f6b7a5ca487e0a1c19b801b46f62611f5584b2796b9f3`
- **Records:**
  - `READY_s479a.md`: round 4 (F2, F3, F5), suites r3 against r4, 71 in-memory mutants, limits.
  - `package_s479a.diff` (cumulative, rounds 1 to 4) and `r4_only_s479a.diff`.
  - `evidence/`.
  - `inputs/READY_s460a.md` (round 3, answering R1 per question with file:line), `inputs/r3_only_s460a.diff`, `inputs/package_s460a.diff`, `inputs/ATTACK_s474a.md` and `inputs/package_s474a_tests.diff`.
- **Who wrote what:**
  - Rounds 3 and 4 were built by Claude agents (s460a and s479a).
  - Round 3 was attacked by s474a, who wrote none of it.
  - Rounds 1 and 2 are as stated in R1.
  - Round 4 is the last round. Whatever this review leaves goes to the owner as limits.

**What changed since R1, by your question.** Round 3 line anchors are in READY_s460a. Round 4 moved some of them, and READY_s479a gives the final ones.
- **Q2, count once, never later (round 3).**
  - The release record's hold now applies to grades already in the file, on every version. A held key's `GRADED_*` line is returned `recorded_only`, so `governing_grade`, `counted_view`, the three summaries and the streak skip it. The grade file is unchanged.
  - K3 records every key it releases as not counted, `ERROR_MISSING` included, in a new `not_counted` field on both release lines. This is separate from `seal_damaged_not_counted`, which still drives notice eligibility.
  - Gates SD37 (your sequence 1) and SD38 (sequence 2).
- **Q3, empty selection (round 3; round 4 F5).**
  - With no governing grade on this grading version, `due_unsettled` is set and `counted_due`/`counted_due_new` are false. `due_grade` still shows the history (main's G41 back-fill rule needs it).
  - Round 4: Chapter 13's legacy `prediction_validation` reads no prediction list while unsettled. It carries `due_unsettled`, and `grade_state` reads `UNSETTLED` only when the other version's grade is a hit.
  - Gates SD39 and SD45.
- **Q5, fresh decision (round 3; owner E2).** A same-state, same-reason regrade is written once when the last governing decision is not that grade and the regrade would govern. Gates SD40 (both of your sequences) and SD35.
- **Q10, grade and release on one version (round 3).** `--release` takes the grade file's lock after the stage lock, from before the grade read through the durable `releasing` line. Gate SD41 covers both orders, deterministically.
- **Q7, null is not missing (round 3; round 4 F2).**
  - A present non-list hold field, a bad member, or an undecodable closed line is now `release_record_error`. Good keys are still returned. The closed torn tail is exempt. Gate SD42.
  - Round 4: the error holds only damaged keys that a bad line could have named. That is any key with a grade line at or before the bad line's time bound (the next readable release line's stamp, else the file's mtime). Gate SD43.
- **Q8, Q9 (round 3).**
  - The parity wording is narrowed in `counted_view`'s docstring.
  - K03, SD35, SD31 and SD27 now assert what their docstrings claim.
  - Your Q2, Q3, Q5, Q7 and Q10 sequences are gates (SD37 to SD42).
- **F3 (round 4).** A key held as not counted never "stands". There is no `SEAL_DAMAGED_AFTER_FINAL_GRADE` notice for it, nor for a key held by the record error in that run. Gate SD44.

**Evidence, with its limits** (READY_s479a sections 5 and 6; CPU only, synthetic draws dated 2000, on `0d55b28`):

| Check | Result |
|---|---|
| B133 suite, script and pytest | 51/51 (round 3 tree: 48/51; SD43, SD44 and SD45 red) |
| Attack s474a tests | 13/13 (A01, A02 and A12 strict xfail as limits) |
| In-memory mutants | 71/71 killed, each at its named gate |
| Suites r3 against r4, own clone each (`test_c13_audit_result_g`, `test_grading_code_gates`, `test_stage_release_k3`, `test_grading_link`, `test_outcome_known_k125`, `test_watcher_loop_lane_a`) | No difference except the five target tests. `test_grading_link` G61 is red on BASE too |
| K4 suites on `74878fb`, BASE against NEW (lead, 2:16 PM; own clone each, pytest) | Identical on both sides: `test_k4_outcome_known_backfill` 75 passed; `attack_s439a` 172 passed, 6 skipped; `attack_s445a` 238 passed, 2 xfailed; `attack_s450a` 46 passed, 4 xfailed |

**Not yet run:** the landing proof (every test file that imports or names a changed path, the package's test files, and `docs/PROOF_CORE_LIST.md`). It runs after this review.

**Stated limits** (READY_s479a "Limits", word for word there). In short:
- **F1:** an `ERROR_MISSING` release whose record then becomes unusable, with the `released` line lost, is counted once the seal files return.
- **F4:** a release line that is valid JSON with a damaged `schema` or `phase` is skipped silently.
- **F7:** a blank closed line is a standing error.
- **F2's bound relies on comparable clocks.** It also holds every damaged key graded at or before the bound.
- **F3 side effect:** a held key whose pin is damaged gets an ordinary `SEAL_DAMAGED` notice.
- **F5:** an unsettled due key gives `pool_size` 0, and a non-hit state found on another version stays in `grade_state`.
- The R1 limits and those in READY_s460a still stand.

## Questions

Answer each with `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence why), `SUGGESTION` or `NEEDS EVIDENCE`.

**Q1 - Your R1 Q2 sequences.**
- Do SD37 and SD38 now hold through another draw and a reread?
- Is there any other route by which a key K3 released as not counted, `ERROR_MISSING` included, becomes counted later, outside the stated limit F1?
- Is any reader of grades (summaries, streak, due flags, `prediction_validation`, K3's own checks) still outside the hold?

**Q2 - Your R1 Q3 and F5.**
- With no governing grade on this grading version, can Chapter 13 and K3 still disagree on whether the due key is counted?
- Does any downstream reader of `prediction_validation` still see the other version's hit?
- `due_grade` keeps showing the history for G41. Is that a live risk?

**Q3 - Your R1 Q5.** Does the fresh-decision rule (`_side_changed`) write exactly one line per genuine change of the governing side? Can an unchanged retry ever append, or a notice repeat?

**Q4 - Your R1 Q10.** Lock order is always stage then grades, and the grader never takes the stage lock.
- Can the new lock span deadlock?
- Can it leave a grade written between K3's read and its `releasing` line?
- Can it hold the grade lock across the pointer move?

**Q5 - F2's time bound.** Under the stated clock limit, can a bad release-record line that names a key fail to hold it? Can the bound release a key a readable record would have held?

**Q6 - F3.** Is there any path left where an after-final notice names a held key, or where a key that does stand loses its notice?

**Q7 - Your R1 Q7 and the limits.**
- Is round 3's error handling (null, bad member, undecodable closed line; the torn tail exempt) right?
- Are F1, F4 and F7, as stated, the whole of what is left of that class?

**Q8 - Undamaged runs.** Is the narrowed parity statement true? Is there an ordinary input (no damage, no record naming the key, no changed retryable decision) where the grade file or summaries differ from main's?

**Q9 - K4 on main.** `scripts/outcome_known_backfill.py` (landed `6358dbd`) imports `pool_contract` and `scripts.stage_release`. Does anything this package changes (the hold on existing grades, the new `not_counted` field, the grade-file lock in `--release`, `due_unsettled`) change what K4 reads or writes?

**Q10 - The tests.** Does any of SD35 to SD45 or A01 to A13 pass on a fact it does not check? Name any behaviour in Q1 to Q9 that no gate or mutant would catch.

**Q11 - Anything else** that should hold this commit.
