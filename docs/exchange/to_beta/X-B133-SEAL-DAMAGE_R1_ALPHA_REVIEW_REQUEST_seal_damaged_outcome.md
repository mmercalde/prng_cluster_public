# X-B133-SEAL-DAMAGE R1 - Alpha review request: CODE review before commit (row B133, a damaged seal is its own outcome; grading and release path)

## Prior record

**Thread check.** No thread on this subject: `ls docs/exchange/to_beta docs/exchange/from_beta | grep -ciE 'b133|seal'` in the review clone (main `b8a6dd4`) prints 0. This request opens X-B133-SEAL-DAMAGE.

**Searches run** (review clone at main `b8a6dd4` plus the package; scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`, `grep -rlaE`):

| Pattern | Files | Read, and what it settles |
|---|---|---|
| `B133` | 5 | `docs/TODO_CONSOLIDATED.md:383` (row B133, owner 2026-12-10 18:59 and the later rulings it cites); your `X-6P2-SCRAPER_R3_BETA_REVIEW.md` Q9 (b) and Alpha's `X-6P2-SCRAPER_R3_ALPHA_REPLY_rev8.md` (the rule written into the scraper brief); `X-DESIGN-1219_R1` request and your review (item 3, the 24 h / 48 h anchors: a separate row, built after B133 lands, NOT in this package) |
| `SEAL_DAMAGED\|seal damaged` | 2 | the row and the rev8 reply, as above |
| `governing_grade\|counted_view\|RELEASE_HOLD_PHASES` | 0 | the new functions have no prior record |
| `releasing` | 12 | your `X-ITEM6_R1_BETA_REVIEW.md:75` (K3 writes `releasing`, moves the pointer, then `released`: the two-phase record the hold now reads); `X-GRADING-LINK_R1`; the other hits are other subjects (KPI governance, CPU parallelism, crash root cause, cache policy, landing stall) |
| `released as not counted\|not counted` | 35 | chapter texts and audits on other counts; none rules on this package's release cases beyond the row |

Also read in full: `READY_s452a.md` (round 2, the last), `ATTACK_s443a.md`, `LEAD_RULINGS_b133_r2.md`; `READY_s437a.md` §1-§9, `ATTACK_s430a.md`, `READY_s423a.md` (round 1 and the options). **Not searched:** the rig hosts, SER8 archives, the private repository, project files outside the repository, the git-ignored owner ruling file (its B133 text is quoted in `LEAD_RULINGS_b133_r2.md` in the records folder).

**Labels**

| Item | Label |
|---|---|
| Row B133 and the owner's rule ("a damaged seal or lost receipt must never pass as not sealed"; "the release does not wait") | ALREADY RECORDED |
| Owner answers 2026-12-19 3:31 PM (1-6) and the 10:41 PM approval of round 2's scope | ALREADY RECORDED (in `LEAD_RULINGS_b133_r2.md`) |
| The code: round 1 (s423a, s437a), round 2 (s452a) | NEW |
| `_first_slot_positions` (gate SD35: only a ledger line's newest grade holds the first slot) | NEW, the builder's own addition; the owner has not ruled on it yet (Q5) |
| K03's assertion reversed by the owner's items 3 and 8 | NEW (Q4) |
| The 24 h notice / 48 h release (item 15) | ALREADY RECORDED as out of scope; its own row, built after B133 lands (X-DESIGN-1219 R1) |
| Row B179 (a pre-target abstention blocks release) | ALREADY RECORDED, separate row, built after B133 lands |

No CHANGES A RULING item.

## Request

- **Review class:** BEFORE COMMIT. Grading and release path (`pool_contract.py`, `scripts/stage_release.py`, `chapter_13_diagnostics.py`); the owner lands it by hand.
- **Base commit:** `b8a6dd4e7520ac2e87a2aa65045ba6b0d33afdeb` (current main). The package was built on `8c9d917`; between the two only docs changed (`CLAUDE.md`, `docs/TODO_CONSOLIDATED.md`, exchange files), and it applies to `b8a6dd4` unchanged.
- **Where the work is:** `/home/michael/tfm_worktrees/b133-beta-20261220`, a clone of `b8a6dd4` with no remote and the package applied, uncommitted. Read it there. `git diff` shows six changed files; `tests/test_seal_damaged_b133.py` is untracked. Records: `docs/drafts/b133_fix_r2_20261219/` in that tree (`SHA256SUMS_lead` lists all 17). That tree holds no real draw, dataset, pointer, sealed ledger, receipts, grade, release-record or notices file; do not open any in the main tree.
- **Files under review (lines, sha256):**
  - `pool_contract.py` (2,068; +593 against main) `75f370f11bd96dcb43d336eb6b263df10e07d696c5121ab3716a7bce6b2a3af5`
  - `scripts/stage_release.py` (568) `f59693b1feab718cb70d2071cc2b2a78248296b398e648f5b2b8172fe8608e84`
  - `chapter_13_diagnostics.py` (1,404) `b331cda0ddd573cfff2378f3d43cecee4aed586dc9f27afb5a6cca8cd6491026`
  - `tests/test_seal_damaged_b133.py` (new, 1,731; 42 gates) `803bc491c81d9c98462b75bc148ef0f86ff24e9a29a84dbe1aad8fc7cd4fb269`
  - `tests/test_stage_release_k3.py` (1,172) `60f575d1462bbcd57ab307ac5370f099977b9f67619a830eb950f77d50d7a404`
  - `tests/test_c13_audit_result_g.py` (1,105) `7f2f2c21d25467b57ab29ad78f1e3f3d4006a466ccb30c8ccfbd410b45c81fcd`
  - `tests/test_grading_code_gates.py` (720) `97c4728d15dc3a38115f6b7a5ca487e0a1c19b801b46f62611f5584b2796b9f3`
- **Records:** `READY_s452a.md` (round 2: what changed per ruling item with file:line, the 56-row rule table, gates, 55 in-memory mutants, 240 mutant lanes, the 30 suites BASE against NEW, limits, owner points); `package_s452a.diff` (cumulative), `r2_only_s452a.diff`, `evidence/`; `READY_s437a.md`, `READY_s423a.md` (round 1 and its options); `ATTACK_s430a.md`, `ATTACK_s443a.md` (the two attacks); `LEAD_RULINGS_b133_r2.md` (the owner's answers that decide round 2).
- **Who wrote what:** builds by Claude agents (s423a, s437a round 1; s452a round 2, the last). Attacks s430a and s443a, neither of whom wrote the code. Round 2 is the last round; what is left after this review goes to the owner as one fix-or-limit list.

**What it is.** A damaged seal record or a lost receipt is graded as its own outcome, `ERROR_SEAL_DAMAGED`, never as "not sealed": it is never counted, the owner gets one notice per damaged key (retried every run until it is on disk), and release (K3) does not wait on it but releases the draw as not counted. A final grade made before the damage, whose line shows the checked seal, stands (with one `SEAL_DAMAGED_AFTER_FINAL_GRADE` notice). A pin is the ledger line number AND its `line_sha256`; other bytes at a pinned line are `SUPERSEDED`. Which grade governs a key is decided by position in the append-only grade file, not by timestamp, and Chapter 13 and K3 use one list (`key_grade_lines`). The release hold reads `releasing` and `released` lines. An unreadable release record decides nothing for the keys it might name: no line grade for them that run. On undamaged runs the grade file is byte-identical to main's; the summaries differ only by `ERROR_SEAL_DAMAGED: 0` in `counts` and `seal_damaged: 0`.

**Evidence, with its limits** (`READY_s452a.md` §2-§5; CPU only, synthetic seeded draws, dates in 2000):

| Check | Result |
|---|---|
| B133 suite, script and pytest form | 42/42 |
| In-memory mutants, one or more per guard | 55/55 killed, each at a named gate |
| The attacks' 14 + 26 mutants against six suites (240 lanes) | 33 of 40 killed; 7 survive, judged equivalent or near-equivalent (READY §4) |
| Attack tests | s443a T1-T6 XPASS(strict) (fixed); K03 fails as expected (Q4); s430a as on round 1 |
| 30 suites, BASE against NEW, own clone each | no difference except `todo_landing_check` C1 (the master-list edit comes with the landing) and the files the package adds |

Not yet run: the landing proof (every test file that imports or names a changed path, the package's test files, `docs/PROOF_CORE_LIST.md`). It runs after this review.

**Stated limits** (`READY_s452a.md` §6, word for word there). In short: a non-counted final grade made before the damage does not stand (seal damaged governs; not counted either way); `--primary-arm` naming an arm no grade carries waits with exit 3 until the 24 h / 48 h row exists; a notices file that is a symlink is written through; while the release record stays unreadable, its keys get no line grade on any run; a `releasing` line holds its keys even if the release failed before the pointer moved; only `ERROR_SEAL_DAMAGED` lines are retried for notices; `decided` covers the due key of the version being read; a re-seal before any grade exists cannot be told from the first seal; positions are per grade file. READY_s437a §6 and READY_s423a limits stand.

## Questions

Answer each with `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence why), `SUGGESTION` or `NEEDS EVIDENCE`.

**Q1 - The owner's rule.** On every damage in READY §2 (the eleven file damages, both files deleted, the pinned line replaced by a receipted record of the same key) and every prior state (none, `PENDING`, final grade showing the checked seal, final grade without `seal_durable_utc`), is there any input where a damaged seal or lost receipt is graded or released as "not sealed" (`ERROR_MISSING` with a release that counts), or a draw that had a valid sealed pool drops out of the count with no `ERROR_SEAL_DAMAGED` grade and no notice?

**Q2 - Counted at most once, never later.** Can any key be counted twice (two `GRADED_*` lines both counted), or counted after it was released as not counted (the hold over `releasing` and `released`; `counted_view`; SD16, SD27, SD32, SD36)? Is any path from Chapter 13's summaries, `miss_streak` or `summary_by_arm` that bypasses `counted_view`?

**Q3 - One rule in Chapter 13 and K3.** `key_grade_lines` and `governing_grade` (`pool_contract.py:1902-1960`) order by file position, and both callers (`chapter_13_diagnostics.py:274-276`, `scripts/stage_release.py:437-446`) pass the same list for one grading version (version id and dataset sha256). Can Chapter 13 and K3 reach different answers for the same key and version?

**Q4 - K03.** The attack's K03 asserted that a regrade at the same timestamp as the damage grade loses ("a tie goes to seal damaged"). The owner's items 3 (restored before any release: counted) and 8 (order by position, not timestamp) reverse it: the later regrade governs and is counted. Is that the correct reading of items 3 and 8, and is the package's K03 (`tests/test_seal_damaged_b133.py:1516-1651`) a fair gate for it?

**Q5 - The builder's addition, `_first_slot_positions` (SD35).** Only a ledger line's newest grade holds the first slot (`pool_contract.py:1919-1930`), so damage, restore, damage again is seal damaged at once instead of a K3 wait with exit 3 for ever. Is the rule sound, and can it ever let an older grade of the same line, or a grade of another line, govern wrongly?

**Q6 - Pin by line and sha (F7).** `pool_contract.py:1366-1368, 1404-1411`: other bytes at a pinned line are `SUPERSEDED`, never counted, never governing. Is there a ledger edit (rewrite, truncate and re-append, insert above, receipted or not) that escapes both the pin check and the file-level damage evidence?

**Q7 - Unreadable release record (item 3).** `pool_contract.py:1699-1735`: with `release_record_error`, keys with a target-level `ERROR_SEAL_DAMAGED` line that the readable part does not name get no line grade that run. Does this hold back anything it should not, or let a key be counted that a readable record would have held?

**Q8 - Undamaged runs unchanged.** With nothing damaged, is the grade file byte-identical to main's and are the summaries identical except the two zero-valued keys? Is there an undamaged input for which they are not?

**Q9 - The tests.** Does any gate pass on a fact it does not check? Name any behaviour in Q1-Q7 that no gate or mutant would catch, beyond the seven survivors READY §4 judges equivalent.

**Q10 - Anything else** that should hold this commit.
