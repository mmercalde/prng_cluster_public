# X-B193-LOST-RECEIPT R2: Alpha review request. CODE review before commit (row B193, fix round 3 only)

## Prior record

**Thread.** Round 2. R1 is `docs/exchange/to_beta/X-B193-LOST-RECEIPT_R1_ALPHA_REVIEW_REQUEST_lost_receipt_told.md` and `docs/exchange/from_beta/X-B193-LOST-RECEIPT_R1_BETA_REVIEW.md` (`docs/exchange/LEDGER.md`, REVIEW RECEIVED). Your R1 had one LIVE objection, Q3, and two suggestions, Q8 and Q9. **This round reviews one diff: `fix3_only_s532a.diff`, plus the attack's three tests.** The rest of the package is what you read in R1.

**The rulings.** RF = `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored, on this machine). `RULINGS_b193_r2.txt` in the records folder holds the lead's word-for-word copy of the two blocks below.

| Ruling | What it says | Where it bears |
|---|---|---|
| RF:4300 (2026-12-22, the 10:05 AM block, approved 10:06 AM) | "**B193 Q3: fix, one third round.**" The scope: one read returns the holds and the evidence together; your case as a test; your wording corrections; a test for X_GRFILTER; the 20 ms wait. "This is the last round; anything left becomes a limit or its own row." | The whole diff |
| RF:4305 (same block) | L04 waits 20 ms before it damages the file. The 1.2 ms edge is a stated limit, "worded as from reading, not measured". | Limit B |
| RF:4348 (the 11:15 AM block, approved 11:07 AM) | "Ship the attack's three tests, no code change, then Beta R2 on the round-3 diff with them. The old version's own view counting the draw until the regrade is a stated limit, worded as the same on main and with "nothing is released from it"." | AS01 to AS03; Limit G |
| RF:212-215, 230-231, 393-396, 2700-2702 | The rules your R1 cites: a lost receipt never passes as not sealed; the release does not wait; released as not counted is never counted later. | Q1 to Q3 |

Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, on main `1cf593d`, run by the lead today: `grep -rli -- "<term>" S`.

**Search 1: the item's own words.**

| Term | Files | What the hits are |
|---|---|---|
| `B193` | 10 | `TODO:443` (the row), `:379` (row B129: no real draw is graded until B193 lands), `:5`; the R1 pair and its ledger line; the U2, B150, U5a and U0-label threads, which only name it as another open row. |
| `lost receipt` | 7 | As in R1 (rows B133, B129; rev8 `:30`; the B133 thread) plus the R1 pair. |
| `X-B193-LOST-RECEIPT` | 3 | The R1 pair and the ledger. |

**Search 2: the mechanisms this diff touches.**

| Term | Files | What the hits are |
|---|---|---|
| `release record` | 17 | The B133 and B193 threads; the others name it for other items (listed in the R1 request). None decides how often it is read. |
| `_read_release_record` | 0 | The function's name is in no document. |
| `released_missing_disproved` | 2 | The R1 pair. |
| `second read` | 8 | Your R1 Q3. The rest are other subjects (`X-F2-POINTER-READ`, `X-HASH-POLICY`, `X-U34B-CODE`, chapter documents). |
| `X_GRFILTER` | 2 | The R1 pair. |
| `one read` | 23 | Your R1 Q3 ("the same read"); the pointer and dataset reads of other items. None is about the release record. |

**Not searched:** the ser8 archives, the private repository, the rigs, live run data.

| Item | Label |
|---|---|
| One read for the holds and the evidence; L10, L11, L12; L13; the wording; the 20 ms wait | ALREADY RECORDED: your R1 Q3, Q8, Q9, Q10; RF:4300, :4305 |
| A line that gives the error keeps its good holds and gives no evidence (Limit A); L14 | NEW (Alpha's reading of "valid holds"; in round 2 any error gave no evidence, so the answer for such a line is unchanged) |
| AS01 to AS03 | NEW tests; ordered at RF:4348 |
| Limit G | NEW; ruled a stated limit at RF:4348 |
| CHANGES A RULING | none |

## Where to read it

- **Review clone:** `/home/michael/tfm_worktrees/b193-beta-r2-20261222`. Its HEAD is `1cf593dbfd5d7e0a5c40f6e84b42f4baed68a4f6`, which is current main. The whole package and the attack's tests are applied and not committed. The R1 package was made on `92813f9`; since then only files under `docs/exchange/` changed on main.
- **Records:** `docs/drafts/b193_beta_r2_20261222/` in that clone: `fix3_only_s532a.diff` (R1 package to this one, 521 lines, 5 files), `package_s534a_tests.diff`, `package_s532a.diff` (the whole package), `READY_s532a.md`, `ATTACK_s534a.md`, `mutants_s532a.py`, `q3_repro.py` (your Q3 steps as a script), `RULINGS_b193_r2.txt`, `LEAD_RERUN.md`, `SHA256SUMS`.

| File in the clone | Lines | sha256 |
|---|---|---|
| `pool_contract.py` | 2574 | `4ad464d9f3bad61514187f09379c025889029635655e5bd1371186a9d30336bf` |
| `scripts/stage_release.py` | 642 | `3ccadae03b9a9d04104439c8fa39953339c362cdb733a7a4c05413fe4dd4b7ac` |
| `tests/test_lost_receipt_b193.py` | 871 | `f188b060c94cf29a02dfcc319b507b7e900d2c40012804879c556dfa22547a09` |
| `tests/test_attack_s514a.py` | 641 | `09af1ba882ef2a6e3dc18e3382c75358c8066c372df8c3cc8f0a764ff277770b` |
| `tests/test_seal_damaged_b133.py` | 2776 | `0b8bd5abba0915824edd4d6775bf728845bd9255c8250047bc99a31e9b72a41a` |
| `tests/test_attack_s534a.py` | 133 | `5aeb4f0c66f5ead5868f47aa2e7573371ebe9e77afcaf33f8372f4e37586891c` |

The first five files are the ones `fix3_only_s532a.diff` changes; every other file of the package is as in your R1 clone. The sixth is the attack's test file. PC is `pool_contract.py`, K3 is `scripts/stage_release.py`, LR is `tests/test_lost_receipt_b193.py`.

## What changed since R1

1. **One read (your Q3).** The grader calls `_read_release_record(rrp, rr_disproved)` once (PC:1779). The pass over the closed lines that collects the holds also collects K3's evidence, line by line (PC:2074, `line_bad`, PC:2157). A valid line gives both, also when another line gives an error. The error, its bound and the unsettled keys are computed as before. A file that cannot be read gives neither. The per-line checks are round 1's, moved into `_release_line_evidence` (PC:2400). `released_missing_disproved` is now a wrapper on this read and has no caller.
2. **Your cases as tests.** L10: the first draw's line damaged before K3, with L03's grader agreement repeated while the damage is present. L11: a bad closed line added after K3. L12: an I/O error injected from the second read on, and then on the one read.
3. **L13** is your Q9 sequence for X_GRFILTER. **L14** pins Limit A.
4. **Text.** The docstring of `_missing_or_disproved` says that only an unchanged repeat adds no line (Q10.1). AT03 asserts what its fixture really holds, and says what it does not cover; AT06 no longer describes a wait (Q10.2). K3's comment limits "nothing was written" to the failed opening probe and says that a delayed call names only the delay (Q8; K3:491). K3's behaviour is unchanged.
5. **AS01 to AS03** (`tests/test_attack_s534a.py`): a decoded bad member on the first draw's line; `not_counted` that is not a list on K3's own lines; K3's `releasing` line alone beside a bad line. The attack found that four mutants of the changed lines survived L10 to L14; these three tests kill them.

## Evidence

- **Your Q3 case, before and after** (`q3_repro.py`, run by the builder and again by the attacker): R1 code gives due `ERROR_MISSING` and zero damaged on both grade calls until the repair. This code gives due `ERROR_SEAL_DAMAGED`, one damaged, one matching line and one notice on the first call, both due flags false, the read error still printed; after the repair (1, 1) and no further line.
- **The new tests on R1 code:** L10, L11, L12, AS01 and AS03 fail with `due ERROR_MISSING, new lines []`. L13, L14 and AS02 pass there, because they pin behaviour that did not change.
- **R1 code against this code** (attack): 20,000 generated release records give the same holds, error and bound; where R1 had no error, the same evidence. 52 grader sequences: 37 identical, 15 differ, and each of the 15 is your case: the one disproval line is written while the other line is bad and not after its repair. Lines in total, notices, counts, unsettled and held keys are equal in all 52.
- **Mutants** (builder): 45 of 56 killed. The new set is 10 of 10 (evidence dropped on any error; evidence from the bad line; errors hidden; holds dropped; the two reads back; X_GRFILTER). The 11 not killed are R1's list without X_GRFILTER, plus X_GRFILTER against its old, weaker test. Attack: 15 more on the changed lines, 8 killed with AS01 to AS03, 1 control, 6 survivors (Limits H and I).
- **Lead's rerun in the review clone**, pytest form, each file in its own process: `test_attack_s474a` rc 0, 11 passed, 2 xfailed in 2.75s; `test_attack_s490a` rc 0, 4 passed, 4 xfailed in 1.38s; `test_attack_s495a` rc 0, 6 passed in 0.60s; `test_attack_s503a` rc 0, 7 passed, 1 xfailed in 0.91s; `test_attack_s514a` rc 0, 15 passed in 2.15s; `test_attack_s519a` rc 0, 7 passed in 1.54s; `test_attack_s534a` rc 0, 3 passed in 0.73s; `test_lost_receipt_b193` rc 0, 14 passed in 1.89s; `test_seal_damaged_b133` rc 0, 56 passed in 6.16s; `test_stage_release_k3` rc 0, 13 passed in 3.55s. Full lines in `LEAD_RERUN.md`.
- **Time:** 5,000 lines, clean: 72 ms before, 48 ms now. With an error about 10 ms slower than before, because the evidence is now built.

## Questions

Answer each with `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION` or `NEEDS EVIDENCE`.

**Q1. Your R1 Q3.** Is it closed? Find a release record with one readable K3 decision for the due key and any other damage for which the grader still reports `ERROR_MISSING`, or reports no error.

**Q2. One read.** Can the holds and the evidence still disagree? Is there another reader of the release record on the grader's path that L12's injection (by file name at `pool_contract._jsonl_closed_lines`) misses?

**Q3. Limit A.** A line that gives the error itself keeps its good holds and gives no evidence, so the due grade stays `ERROR_MISSING` until that line is repaired. The key is held and not counted, the error is reported and K3's notice stands. Is that the right line between valid and damaged?

**Q4. A record that cannot be read at all** (Limit C). No holds, no evidence. The grader then writes V2's disproval line from the unmasked checked grade itself. R1's code does the same. Is that consistent with RF:212-215?

**Q5. The corrected texts** (item 4). Is each now within what you measured?

**Q6. Anything else in this diff** that should hold the commit.

## Stated limits (say if any is wrong)

- **A.** Q3.
- **B.** The tests wait 20 ms before they damage a file. The time-stamp edge near 1.2 ms was measured on synthetic files. That a real release never comes that close to a grade is from reading, not measured.
- **C.** Q4.
- **D.** Only an unchanged repeated grade call adds no line. Changed evidence codes can add one: one notice, counts unchanged.
- **E.** A delayed K3 call names only the delay, not a read error it saw. The no-write claim covers only the failed opening probe.
- **F.** AT03's name still says "no longer governs". `ATTACK_s514a.md:94` keeps the old claim, as an input record.
- **G.** After a refused release (the record could not be read before K3), the old version's own view counts the draw, (2, 2), until the new version is graded again. It is the same on main, and nothing is released from it: K3 refused and the pointer did not move. Ruled a stated limit (RF:4348).
- **H.** When two valid lines for one key carry different evidence, the first wins. K3 writes one evidence into both of its lines, so only a hand-made record has two. A record with `released` and no `releasing` line cannot come from K3 either.
- **I.** The type, state and code checks in `_release_line_evidence` are not tested. They are round 1's, moved unchanged, and matter only for hand-made lines. `released_missing_disproved` has no caller.
- **J.** X_MDGUARD, X_STABLE2, X_RETRYONDISK, X_N2CONTENT (your Q9 reproducers) and X_RRPHASE have no test. The owner ordered only X_GRFILTER.
- R1's stated limits 1 to 10 stand. Its limit 5 (the grade file lags K3 until the grader is called again) no longer needs a clean record: it ends at the next grade call also when another line is bad.

## Not asked

What you closed in R1 (Q1, Q2, Q4 to Q7), Chapter 13's "owner notice written" message (row B195), WATCHER, B179, B133's paths, and any hit rate.
