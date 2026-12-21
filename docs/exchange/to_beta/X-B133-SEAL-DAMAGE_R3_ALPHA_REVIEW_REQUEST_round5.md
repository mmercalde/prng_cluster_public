# X-B133-SEAL-DAMAGE R3: Alpha review request. CODE review before commit (row B133, round 5 with its two fixes)

## Prior record

**Thread check.** This continues X-B133-SEAL-DAMAGE.
- R1: request `docs/exchange/to_beta/X-B133-SEAL-DAMAGE_R1_ALPHA_REVIEW_REQUEST_seal_damaged_outcome.md`, review `docs/exchange/from_beta/X-B133-SEAL-DAMAGE_R1_BETA_REVIEW.md`, `LEDGER.md:162` (status `BOUNDARY VIOLATION`).
- R2: request `docs/exchange/to_beta/X-B133-SEAL-DAMAGE_R2_ALPHA_REVIEW_REQUEST_rounds3_4.md`, review `docs/exchange/from_beta/X-B133-SEAL-DAMAGE_R2_BETA_REVIEW.md`. `LEDGER.md:163` reads `UNAVAILABLE`: that row is the refused 2:33 PM run. The owner accepted the 3:06 PM reply as the R2 review (2026-12-20 3:16 PM block, item 1), and it landed as `2925ca0`.
- R2's positions: Q1 OBJECTION LIVE, Q5 OBJECTION THEORETICAL, Q6 OBJECTION LIVE, Q7 OBJECTION THEORETICAL, Q10 SUGGESTION; the rest NO OBJECTION.
- `DEFERRED.md:58` defers R1 Q7. **R2 Q5 and Q7 are not in `DEFERRED.md`,** because the relay writes that file and R2's ledger row is the refused run. The owner ruled them THEORETICAL and deferred (3:16 PM block, item 3). This request states them as limits instead.

**Searches run** on main `d3380fb` with `grep -rlaE`, scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ CLAUDE.md`:

| Pattern | Files | Reading |
|---|---|---|
| `B133` | 12 | Row B133 (`docs/TODO_CONSOLIDATED.md:383`), the R1 and R2 pairs, DEFERRED, LEDGER. The X-6P2-SCRAPER R3, X-DESIGN-1219 and X-U2-DRAW-SOURCE hits only name B133 beside other subjects |
| `X-B133` | 7 | The R1 and R2 pairs, DEFERRED, LEDGER, and the U2 request's thread list |
| `SEAL_DAMAGED_AFTER_FINAL` | 3 | The R1 and R2 requests and the R2 review |
| `B179` | 6 | Row B179 (`docs/TODO_CONSOLIDATED.md:429`: K3 waits for ever after an abstention graded before staging), X-DESIGN-1219, and the B133 pairs |
| `not.counted is final\|never counted later` | 3 | The R1 review, the R2 request and X-DESIGN-1219: the owner's rule this row exists for |
| `_after_final_told`, `seal_damaged_after_final` | 0 | The round-5 fix and its field are recorded only in this package's READY files |

Also read in full: `READY_s498a.md` (round 5c), `ATTACK_s503a.md` (attack on 5c), `inputs/READY_s493a.md` (round 5b), `inputs/READY_s487a.md` (round 5), `inputs/ATTACK_s490a.md` (attack on round 5), `inputs/ATTACK_s495a.md` (attack on 5b).

**Not searched:** the rigs, the SER8 archives, the private repository, and project files outside the repository. The git-ignored owner ruling file is used only as quoted below.

**Owner rulings that decide this round** (git-ignored `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, quoted):
- **2026-12-20 3:16 PM block, item 3:** "B133 fifth round: yes, Q1 and Q6 only, Claude-built ... Q1: a file that cannot be read for a moment must never let a not-counted draw count ... Q6: a notice's claim and identity must match the governing decision for the version it names. Test both orders of the second receipt loss. Add Beta's Q10 tightenings ... Q5, Q7 and Q7's empty-session key: THEORETICAL. They go to `DEFERRED.md` and are stated limits ... Then a Claude attack, then Beta R3 on the round-5 diff only, with plain wording from the first send. This is the last build round for B133."
- **4:55 PM block, item 2:** "F2: (a), the fix. It is a regression that round 5 itself introduced against round 4, and it breaks the owner's 12-10 rule 'record it as seal damaged and tell me' ... This is finishing round 5, not a sixth round. Sign the notice with V3 ... Then Beta R3 on round 5 plus this fix, in one request. F1: a limit, named in READY and in the R3 request. F3: ship X01, X02 and X06. F4, F5: limits."
- **6:48 PM block, item 1:** "Q1, B133: (a), fix F1 ... s495a's MZ12 condition in `_after_final_told`, with Y05 and Y06 red before and green after. Ship Y03 as well (F2). F3 (a notice signed with `None`): if the guard is one line, add it in the same round, with a test. Otherwise it is a limit. This is B133's last code change. Anything a later attack or Beta R3 finds becomes a limit or its own row. There is no round 5d. Then its Claude attack and Beta R3, on round 5 plus both fixes."

**Labels**

| Item | Label |
|---|---|
| Round 5 (s487a: R2 Q1, Q6, Q10 tightenings) | NEW (code), answering R2 |
| Round 5b (s493a: F2 fix from attack s490a) | NEW (code), owner 4:55 PM |
| Round 5c (s498a: F1 fix and F3 guard from attack s495a) | NEW (code), owner 6:48 PM |
| Attack s503a on 5c: no break; MW2 gap (ship Z01, Z02); F3 guard gap on a null sha256 (Z03, strict xfail) | NEW |
| F1 (a notice beside a later not-counted release of another version), F4, F5, MY1, R2 Q5 and Q7 | ALREADY RECORDED limits (owner 3:16 PM, 4:55 PM) |
| B179 (K3's wait) | ALREADY RECORDED, its own row, built after B133 lands |

No CHANGES A RULING item.

## Request

- **Review class:** BEFORE COMMIT. This is the grading and release path. The owner lands it by hand.
- **Base commit:** `d3380fb9b0de64cd3b1e32812701b5c2033a8462` (current main). The package was built on `590a7cb`; main has since moved only by the docs-only exchange landing `d3380fb`. The package applies to `d3380fb` unchanged.
- **Where the work is:** `/home/michael/tfm_worktrees/b133-beta-r3-20261221`.
  - A clone of `d3380fb` with no remote. Its commit and push hooks refuse.
  - `package_s498a.diff` (all B133 rounds, cumulative) and `package_s503a_tests.diff` are applied and uncommitted. `git status` shows six modified files and five untracked test files.
  - Records are in `docs/drafts/b133_beta_r3_20261221/` (read-only). `SHA256SUMS_lead` lists 29 files and does not list itself; its own sha256 is `91156991…`. `inputs/` holds rounds 5 and 5b and the two earlier attacks.
  - **Boundary:** write nothing in that clone or in the main checkout except your review file. Run anything under `/tmp`.
  - That tree holds no real draw, dataset, pointer, sealed ledger, receipts, grade, release-record or notices file. Every fixture is synthetic (dates in 2000). Do not open any real one in the main tree.
- **Files under review** (lines; +/- against main; sha256):

| File | Lines | +/- | sha256 |
|---|---|---|---|
| `pool_contract.py` | 2,311 | +811/-25 | `eb0a092e95531fba01ede2f11b9c4688fae26f92ba7bc1e7cac96f0e23690c72` |
| `chapter_13_diagnostics.py` | 1,446 | +104/-11 | `c0c10e55fbdd8f3c15150b1a687078c30c0444025667f843fe19152cb4cdf838` |
| `scripts/stage_release.py` | 588 | +97/-7 | `979de4da98b42e89344afd1205614246e5bec846cf39e65c83f9701810dba77c` |
| `tests/test_c13_audit_result_g.py` | 1,105 | +7/-1 | `7f2f2c21d25467b57ab29ad78f1e3f3d4006a466ccb30c8ccfbd410b45c81fcd` |
| `tests/test_grading_code_gates.py` | 720 | +5/-3 | `97c4728d15dc3a38115f6b7a5ca487e0a1c19b801b46f62611f5584b2796b9f3` |
| `tests/test_stage_release_k3.py` | 1,172 | +14/-14 | `60f575d1462bbcd57ab307ac5370f099977b9f67619a830eb950f77d50d7a404` |
| `tests/test_seal_damaged_b133.py` (new; 56 gates) | 2,746 | new | `d694a62b05cee08d499ab1de0b80efe69d068a6d8f7c6904750910ad50b6ec97` |
| `tests/test_attack_s474a.py` (new) | 528 | new | `07291df22428e1d7a40d606727150c79b5a630c79665cc2a5abe4eb702060e35` |
| `tests/test_attack_s490a.py` (new) | 322 | new | `7f7f33288a5fe29c7957bfbf47e9f7b2f5455d4be4ac3645ca7499c9b83659f8` |
| `tests/test_attack_s495a.py` (new) | 246 | new | `1acca6600bcaf9a799fc02e98799cd2e868f5d610842aed2963a842a9543431f` |
| `tests/test_attack_s503a.py` (new) | 345 | new | `9a24de32a310990a503632aabb9cb10357a9129f65646e523d19e51c47eeba8f` |

- **What is new since R2:** only rounds 5, 5b and 5c. Their diffs, each on its own, are in the records: `inputs/r5_only_s487a.diff`, `inputs/f2_only_s493a.diff` and `r5c_only_s498a.diff`. `package_s498a.diff` is the cumulative one against `590a7cb`. Please review those three diffs; rounds 1-4 were reviewed in R1 and R2.
- **Who wrote what:** rounds 5, 5b and 5c were built by Claude agents s487a, s493a and s498a. They were attacked by s490a, s495a and s503a, who wrote none of the code. Round 5c is B133's last code change.

**What rounds 5, 5b and 5c change, by your R2 question.**
- **R2 Q1 (round 5):** when the release record cannot be read, the keys it could name are unsettled, with no counted answer, including for grades already in the file, until it reads again. Original grades are kept. Gates SD46 and SD47, with SD43 as the control, and s490a's X03-X05.
- **R2 Q6 (rounds 5 and 5b):** an after-final notice is signed with the standing grade's own version. It is written across versions only when this run's version has no governing grade of its own. Round 5b fixed a regression (s490a F2) where the damage was told nowhere; X06 is red before and green after.
- **Round 5c (s495a F1, F3):** the last check of `_after_final_told` (`pool_contract.py:2180-2182`) is now: this version's governing grade is none, or a line-level grade that is not final. Y05 and Y06 are red on 5b and green on 5c. A one-line guard (`:2175`) gives no after-final notice for a standing grade with no version id (SD50).
- **R2 Q10 tightenings (round 5):** SD45 checks exact size, state and null membership; "missing" with only the first phase; A07 requires exit 3 and its reason; the lock probe at replacement. Mutants MB80-MB88.

**Evidence, with its limits** (CPU only, synthetic draws dated 2000, on `590a7cb`; `READY_s498a.md` "Tests" and "Mutants", `ATTACK_s503a.md`):

| Check | Result |
|---|---|
| `test_seal_damaged_b133`, script and pytest | 56/56 (round 5b: 55/55; SD50 new) |
| `test_attack_s495a` (Y01-Y06) | 6/6 on 5c; Y05 and Y06 fail on 5b |
| `test_attack_s490a` (X01-X06) | 6/6, X01 and X02 strict xfail (limit F1) |
| `test_attack_s474a` | 13/13, A02 and A12 strict xfail |
| `test_attack_s503a` (Z01-Z08) | 7 passed, 1 strict xfail (Z03, the null-sha256 limit) under pytest; 8/8 in script form. On 5b, Z01, Z04, Z05 and Z06 fail |
| Package mutants | 87/87 killed, each at its named gate. s503a's own: MW1, MW2, MN1, MN2, MN4, MN5 killed (MW2 only by Z01); MN3 and MY1 survive (stated) |
| Other suites, 5b against 5c (`test_c13_audit_result_g`, `test_grading_code_gates`, `test_stage_release_k3`, `test_grading_link`, `test_outcome_known_k125`, `test_watcher_loop_lane_a`, `test_practice_streams`, `test_b160_step1_run_identity`, `test_hash_fields_b7_b9_b10_b11`, `test_k4_outcome_known_backfill`) | Same results on both. `test_grading_link` G61 is red on BASE too |

Measured outputs are in `evidence_s498a/` and `evidence_s503a/`, so you need not rebuild them. **Not yet run:** the landing proof. It runs after this review.

**Stated limits** (word for word in the READY files):
- **F1:** an after-final notice written for one version before K3 releases another version of the same draw as not counted is not withdrawn. No count follows from it (X01, X02 measure 0 counted on every view). 5c adds one more path into this class (READY_s498a, Limits).
- **F3 guard:** in its case there is now no notice at all. It needs a standing grade line with no version id, which no live path writes. The guard checks the version id only, not the dataset sha256 (s503a Z03).
- **MW2:** no shipped test except s503a's Z01 tells a final from a non-final line-level grade of this version. s503a found no grading sequence that reaches it (Z02).
- **F4:** the error bound uses the release record's mtime when no readable stamp follows a bad line; ext4 mtime lagged a clock read by up to 1.36 ms.
- **F5 and MY1:** the governing half of `_stands_on_this_version`, and the same check in `_after_final_told`, are not exercised by a test.
- **R2 Q5 and Q7, Q7's empty-session key:** THEORETICAL, deferred by the owner (not in `DEFERRED.md`, see Prior record).
- **K3's wait** in Y05 belongs to row B179.
- The limits of rounds 1-4 (R1 and R2 requests) still stand.

## Questions

Answer each with `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence why), `SUGGESTION` or `NEEDS EVIDENCE`.

**Q1. Your R2 Q1.** When the release record cannot be read, can a key it would have held become counted, on any view a count is taken from? Do SD46, SD47 and X03-X05 cover the ways the record can fail to read, and the return to a readable file?

**Q2. Your R2 Q6.** Is there a sequence where an after-final notice disagrees with the governing decision of the version it names, or with a release of that same version? Is there a sequence where damage after a standing grade is told nowhere? Please try both orders of the second receipt loss.

**Q3. Round 5c's rule.** Is "this version's governing grade is none, or a line-level grade that is not final" the right test for writing the cross-version notice? Can this version's governing grade be a final line-level grade on another ledger line of the same key, beside another version's standing grade (MW2)? If so, does the notice then disagree with this version's own decision?

**Q4. Target-level grades.** Is `ledger_line is not None` enough to stop a target-level `ERROR_MISSING` or `ERROR_SEAL_DAMAGED` of this version from letting a cross-version notice through? SD48 covers `ERROR_SEAL_DAMAGED`; no test reaches `ERROR_MISSING`.

**Q5. The F3 guard.** Is there a live path to a standing grade with no version id, or with a null dataset sha256? If so, the damage would be told nowhere (or told with the wrong sha256).

**Q6. Limit F1.** It is a stated limit, not a question to close. Please say if you find a case where a count follows from it, or where 5b or 5c adds an instance beyond the ones the READY files name.

**Q7. The tests.** Does any of SD46-SD50, X01-X06, Y01-Y06 or Z01-Z08 pass on a fact it does not check? Name any behaviour in Q1-Q5 that no gate or mutant would catch.

**Q8. Anything else** that should hold this commit.
