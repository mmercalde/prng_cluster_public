# X-B193-LOST-RECEIPT R1: Alpha review request. CODE review before commit (row B193, a lost receipt told nowhere: build s511a, fix rounds s516a and s521a)

## Prior record

**Thread.** New thread, round 1. It answers your X-B133-SEAL-DAMAGE R3 Q2, OBJECTION LIVE (`docs/exchange/from_beta/X-B133-SEAL-DAMAGE_R3_BETA_REVIEW.md:37`, `:45-62`). That review is in the ledger (`docs/exchange/LEDGER.md:165`, REVIEW RECEIVED). B133 landed at `34caccf`. Row B193 (`docs/TODO_CONSOLIDATED.md:443`) carries Q2 and Q7.

**Where the governing rules are.** The owner's rulings are in the git-ignored file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`. That file is not in the review clone. The records folder holds the lead's word-for-word copies, and this request cites them:
- `RULES_b193_fix.txt`: the 2026-12-21 3:57 PM block, approved by the owner at 3:54 PM. It governs fix round 1.
- `RULES_b193_fix2.txt`: the 5:23 PM ruling, item 1. It governs fix round 2.
- `RULINGS_b193_lead.txt`: the lead's word-for-word copy, made on 2026-12-22, of the ruling-file lines this item rests on, with their line numbers (cited here as RF). It holds the 1:12 PM block item 5 that created row B193 (RF:3966), and the four earlier rulings in the next table.
- `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_54.md:9` (on main): the 2026-12-11 7:55 AM ruling. Your R3 Finding 1 named it as missing from the B133 R3 search.

| Governing ruling | What it says | Where it bears on this package |
|---|---|---|
| RF:212-215 (2026-12-10 18:59) | A damaged seal or a lost receipt "must never pass as "not sealed"". It is its own outcome, and the owner is told. | Both sequences (Q1, Q2) |
| RF:230-231 (2026-12-10 19:33) | The release does not wait; a notice, released as not counted, carry on. | K3 does not wait (Q8) |
| RF:393-396 (2026-12-11 7:55 AM; ADDENDUM_54:9) | The same treatment for "files missing while another record shows a seal". | The rule behind `missing_disproved`: the other record is another version's checked grade line (Q1, Q7) |
| RF:2700-2702 (2026-12-19) | Seal damaged governs: release now, not counted, with the notice. A final grade stands only when the record itself shows it was made while the seal checked out. A draw released as not counted is never counted later. | `grade_shows_checked_seal` (Q7); K3's not-counted hold (Q3, Q4) |

Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, on main `92813f9` (rerun by the lead on 2026-12-22; only `exit 3` changed, 30 to 29). Each search is `grep -rli -- "<term>" S` and gives a file count.

**Search 1: the item's own words.**

| Term | Files | What the hits are |
|---|---|---|
| `B193` | 2 | `TODO:443` (the row), `TODO:379` (row B129: no real draw graded until B193 lands) and `TODO:5`. Also the U2 R2 request `:17`, `:167`, which only names B193 as a separate row. |
| `lost receipt` | 5 | `TODO:383` (row B133), `:379`, `:39`. `X-6P2-SCRAPER_R3_ALPHA_REPLY_rev8.md:30` (the owner, 12-10 18:59: "A damaged seal or lost receipt must never pass as "not sealed". Record it as its own outcome (seal damaged) and tell me"). B133 R1 request `:23`. Your B133 R3 review `:37`. X-6P2-SCRAPER R3 Beta `:129` (receipt design, another item). |
| `X-B133-SEAL-DAMAGE` | 11 | The thread's R1-R3 requests and reviews, `LEDGER.md:162-165`, `DEFERRED.md:58` (R1 Q7, THEORETICAL), `TODO:383`, and the two U2 requests (which only mention it). |
| `seal damaged` | 4 | `TODO:383`, rev8 `:30-31`, `:90`, the B133 R1 and R3 requests. |

**Search 2: the mechanisms the code touches.**

| Term | Files | What the hits are |
|---|---|---|
| `stage_release` | 24 | The B133 thread, rows B133 and B179 (`TODO:429`: K3 "NOT READY" for ever on an abstention; this package does not touch it), and other threads that name K3 (F2-POINTER-READ, ITEM6, ITEM7-PLAN, DESIGN-1219, SELFPLAY-DESIGN, 6P2-SCRAPER, OUTCOME-K125, B150). Only the B133 hits decide anything here. |
| `exit 3` | 29 | Four on this subject: `TODO` (B179), and the B133 R1 request, R3 request `:77` and R2 review. The other 25 are other tools' exit codes. |
| `EXIT_NOT_READY`, `EXIT_REFUSED` | 0, 0 | — |
| `release does not wait` | 3 | rev8 `:31`, `:90` (the owner, 12-10 19:33: "The release does not wait. Write me the notice, release the draw as not counted, and carry on."); `TODO:383`; the B133 R1 request `:23`. |
| `release record` | 15 | B133 R2 request `:77-78` (the hold; the `not_counted` field) and other threads. None decides a loss-seen record. |
| `SEAL_DAMAGED` | 6 | Only the B133 thread (R1-R3 requests and reviews). |
| `SEAL_LOSS_SEEN`, `seal_loss_seen`, `loss seen`, `loss-seen` | 0 each | New in this package. |
| `owner notice` | 1 | X-6P2-SCRAPER R3 Beta `:129`. It is about another subject. |
| `owner_notices` | 0 | — |
| `receipt` | 49 | Mostly the seal and scraper design threads. Read: the B133 and B193 hits above. |
| `recorded_only`, `recorded only`, `recorded-only` | 1, 7, 0 | `recorded_only`: B133 R2 request `:77` (a held key's line is returned `recorded_only`). `recorded only`: other items' recorded-only lines (GRADING-LINK, STEP5-VMAP-GUARD, ITEM4C, ITEM4-STEP2). None decides a loss-seen line. |
| `grading_version_id`, `grading version id`, `grade_key` | 1, 0, 0 | X-ITEM6-PLAN R3 request `:77` (another item's due-grade check). Nothing decides the loss-seen key. The key's version id comes from the 5:23 PM ruling (`RULES_b193_fix2.txt:20`). |
| `ERROR_MISSING` | 13 | The B133 thread, `TODO` (B133, B193), rev8 `:90` ("`ERROR_MISSING` only for a key proved not sealed"), 6P2-SCRAPER R2, and the ITEM6, GRADING-LINK and ITEM6-PLAN reviews. Your B133 R1 `:48` is the recorded "literal exception": both files gone before any grade gives `ERROR_MISSING` and nothing to tell. |
| `missing_disproved` | 0 | New in this package. |

**Searched by the lead on VM101, 2026-12-22 9:00 AM: the ruling file itself (4,269 lines), `grep -c -i`:** `B193` 14, `lost receipt` 2 (RF:213, 3966), `seal damaged` 5 (RF:214, 229, 3712, 3966, 4136), `seal_damaged` 0, `release does not wait` 5 (RF:230, 358, 393, 4106, 4136), `loss-seen` 1 (RF:4208), `loss seen` 1 (RF:4137), `ERROR_MISSING` 0, `exit 3` 5 (one on this item, RF:4136), `owner notice` 1 (RF:4251), `receipt` 13 (on this item: RF:213, 394, 2702, 3622, 3966). RF:3622 (your R2 Q6: a notice's claim and identity must match the version it names; test both orders of the second loss) and RF:3712 (F2 of B133: a damage that reports nowhere is the case the 12-10 rule forbids) are B133 rulings this package keeps. The handoff addenda in `docs/` were searched for the same words: ADDENDUM_54:9 is the governing hit.

**Not searched:** the host beyond this, the ser8 archives, the private repository, and project files that are not in the repository.

**Labels**

| Item | Label |
|---|---|
| Sequence 1: a disproved `ERROR_MISSING` is recorded as seal damaged and told before release | ALREADY RECORDED: your R3 Q2 recommendation; row B193's to-do ("for missing, require a damage disposition and a notice before release once a checked grade proves the seal existed"). The mechanism (`missing_disproved`) is NEW code. |
| Sequence 2: a loss seen while the release record cannot be read is told with no claim about counting | ALREADY RECORDED: R3 Q2; row B193. The notice code `SEAL_LOSS_SEEN_COUNT_UNSETTLED` is NEW. |
| Item 1 of round 1, G1: K3 does not wait. It writes the notice itself and releases the draw as seal damaged, not counted | ALREADY RECORDED: owner 12-10 19:33 (rev8 `:31`), applied by the 3:57 PM block item 1: "**G1: no wait.** The release step writes the seal-damaged notice itself and releases the draw as seal damaged, not counted, naming the checked grade. This is the owner's 12-10 rule as written: "The release does not wait." Add one test that five release calls in a row never exit 3 for this case." (`RULES_b193_fix.txt:10`). It reverses s511a's wait, which was a design choice, not a ruling. |
| K3's skip of keys the release record holds is removed with the wait | NEW (Alpha design inside item 1; READY_s516a For the owner 1). |
| G2: a recorded-only loss-seen line, and the notice retried from it | ALREADY RECORDED: "**G2: fix it.** A recorded-only evidence line for the loss seen, and the notice retried from it the way damage notices are. No draw value in it." (`RULES_b193_fix.txt:11`). |
| G2-1: the grading version id in the loss-seen key; s519a's tests E04, E05, E07 land; NITs stated | ALREADY RECORDED: "**B193: fix round 2, the last. Yes.** Add the grading version id to the loss-seen key (G2-1) and ship s519a's tests E04, E05 and E07. NITs stated." (`RULES_b193_fix2.txt:20`). |
| G3: releases made by pre-B193 code are not told again | ALREADY RECORDED, a stated limit: "**G3: a stated limit.** Only practice streams can be in that state; say so in READY and in the Beta request." (`RULES_b193_fix.txt:12`). |
| Limit 3: V2's own pre-release view counts (1, 1), not BASE's (2, 2) | ALREADY RECORDED: "**Limit 3: keep it.** The count agrees with what the release then does." (`RULES_b193_fix.txt:13`). |
| G4, N2, N4 built in round 1 | ALREADY RECORDED: "with G4, N2 and N4 as you listed" (`RULES_b193_fix.txt:15`). |
| K3's exit codes return to BASE's (table below) | NEW as a consequence of item 1 (READY_s516a For the owner 2). |
| R3 Q7 test gaps (X01, X02, X04, X05, Y05, Y06, Z02, SD50, SD's zero helper, the two mutations) | ALREADY RECORDED: R3 Q7; row B193 ("Fold in Beta R3 Q7's test gaps"). |
| `find_durable_grade` kind "none" takes a loss-seen line (E06) | ALREADY RECORDED (READY_s516a For the owner 3). |
| Text edits after s521a (K3's mode text, the `missing_disproved` docstring, AT04's name); no behaviour change | ALREADY RECORDED: owner 2026-12-21 6:10 PM block item 1 (RF:4250). |
| Chapter 13 prints "owner notice written" when the write failed | ALREADY RECORDED as its own row, B195 (owner 6:10 PM block item 2, RF:4251). The row is written at the next master-list edit; it is not on main yet. |
| CHANGES A RULING | None. The 3:57 PM block and the 5:23 PM ruling decide open points of this item. They change no earlier ruling. |

## Request

- **Review class:** BEFORE COMMIT. The package changes the grader (`pool_contract.py`), K3 (`scripts/stage_release.py`) and Chapter 13's sealed block. Row B129 puts B193 on WATCHER's activation checklist: no real draw is graded until it lands.
- **Base commit:** `92813f9b289a66af9bc6af0e1b5e89a3ac9b8858` (main). s511a and s516a were built on `34caccf`, s521a on `13a9023`. `13a9023..92813f9` is the U2 landing: 20 new files and rows in the master list. It touches none of the 11 files below, and `package_s521a.diff` applies to it unchanged.
- **Where the work is:** `/home/michael/tfm_worktrees/b193-beta-r1-20261222`, a clone of `92813f9` made by the lead, with `package_s521a.diff` applied, then the lead's three text edits (`lead_text_edits.diff`), uncommitted. 11 files: 8 changed, 3 new.
  - Records: `docs/drafts/b193_beta_r1_20261222/` (read-only). They are the inputs listed in `SHA256SUMS_lead` (RULES copies, READY s511a/s516a/s521a, ATTACK s514a/s519a, every diff, the four mutant scripts), READY_s524a, `RULINGS_b193_lead.txt`, `lead_text_edits.diff` and `LEAD_RERUN.md`. The folder is not under review.
  - **Boundary:** write nothing in the clone or the main checkout except your review file. Run anything under `/tmp`. Every fixture is synthetic. Open no real dataset, pointer, ledger, receipt, grade, release record or notices file.
- **Files under review** (sha256 in the clone):

| File | Lines | sha256 |
|---|---|---|
| `pool_contract.py` | 2554 | `2c183e086fb70c4d8927a37b72d85a203e0e12d1cbdaece6a496091f47ef6f04` |
| `scripts/stage_release.py` | 636 | `59bde50608f5363fa28f17a6ab2011b007b825aae6100f7feffe446853ef5dbd` |
| `chapter_13_diagnostics.py` | 1452 | `f6f4829fde6867602f9a34b3d99332b925481c82dbd5a53837f31eae7bd8a345` |
| `tests/test_lost_receipt_b193.py` (new) | 663 | `67bcab69e8c9eb9c3e89d2a9c9aa2ebe1e9e6a1f828d320564c11217d396e8c1` |
| `tests/test_attack_s514a.py` (new) | 622 | `d0a9463b6db7805b52a77f81c0c1b6b5806270eea0bef8236b407f43db7fb071` |
| `tests/test_attack_s519a.py` (new) | 303 | `54944a3027819ddacdcc0a657c78fd233451123c78a897d132e3fbddc5f1e485` |
| `tests/test_seal_damaged_b133.py` | 2767 | `558f17c2f639e7f4161e16b946ffbf486dede9515c57d0f554a14e34a0ea03c8` |
| `tests/test_attack_s490a.py` | 400 | `bcc2e8aecc8a552849f288678e3755bc6e2c9a8ee9aedf5d61d9aec60c92a4e7` |
| `tests/test_attack_s495a.py` | 265 | `d2b9d9ab74e2652860ee42406514c51daeab61471a7a3c7b5880b87c9640d705` |
| `tests/test_attack_s503a.py` | 354 | `d49982c55b8945a4ecd9ec5836279596d35f1b55aeca16b335ea6d5441e6b4eb` |
| `tests/test_grading_code_gates.py` | 721 | `27826ef3e9a0b3cf48de623bd65f00e218b5de66791d034cc9f3afd686b40006` |

Below, PC is `pool_contract.py`, K3 is `scripts/stage_release.py`, C13 is `chapter_13_diagnostics.py`, LR is `tests/test_lost_receipt_b193.py`, AT is `tests/test_attack_s514a.py`, E is `tests/test_attack_s519a.py`. Line numbers are in the clone.

## Your R3 Q2, sequence by sequence

| Your sequence | What the package does | Code | Tests |
|---|---|---|---|
| **1.** V2 `ERROR_MISSING` while the seal files were cut back; V3 a checked hit; receipt 2 lost; V2 graded again; K3 released `ERROR_MISSING` with no notice | `missing_disproved` returns V3's checked line when V2's governing grade is a target-level `ERROR_MISSING` and another version holds a grade of the same key and arm whose own line shows the seal checked out. The grader then writes V2's target-level `ERROR_SEAL_DAMAGED` (evidence `MISSING_DISPROVED_BY_CHECKED_GRADE`, plus `PINNED_LINE_LOST` if the receipt is gone) and its `SEAL_DAMAGED` notice. K3 releases it as seal damaged, not counted, naming that notice. If K3 runs before any regrade, K3 builds the same decision itself, writes the notice and releases (no wait). The two notice keys are equal: both are the sha256 of (code, version, sha, arm, key, state). | PC:2326-2356, PC:1466-1492, PC:1843-1857; K3:458-475, K3:556-564; notice key PC:528-533, PC:553 | LR L01 `:193` (your order), L02 `:207` (files intact throughout, as you also reproduced), L03 `:289` (K3 before any regrade, loss after release), L07 `:305` (loss before K3, five K3 calls); AT04 `AT:206` |
| **2.** V2 a checked hit; receipt 2 lost; release record mode 000 for one regrade; permission back; release; receipt back: zero notices | The after-final entries the error hold drops are kept in `loss_seen`. Each one gets a durable recorded-only line (`record: "seal_loss_seen"`, state null, key with the version id) and a `SEAL_LOSS_SEEN_COUNT_UNSETTLED` notice, state null, signed with this run's version. If the notice write fails, every later write run retries it from the line. The line counts nothing: the grader takes it out of what it reads, and K3 drops it. | PC:1870-1875, PC:1899-1928, PC:1999-2012, PC:1741-1744; K3:431-432; C13:403-409 | LR L04 `:359` (your order, mode 000 and one undecodable line), L05 `:363` (loss after release), L08 `:422` (notice write fails, then recovery before another grade call), L09 `:619` (two versions with the same bytes); AT08 `AT:309`, AT09 `AT:325`; E04 `E:164`, E05 `E:200` |

In both, recovery before another grade call is covered. Sequence 1 ends with (1, 1) on the released pointer, V3 and the next draw, both due flags false (LR `:146-151`, `:277-286`). Sequence 2 ends with the checked hit counted, (2, 2), and the one notice (LR `:349-355`; owner 2026-12-19 answer 2, the checked hit stands). I ran LR and E on the package: L01-L09 PASS, E01-E07 PASS (READY_s524a).

## What was built, round by round

- **s511a (build).** `missing_disproved`, and the grader's seal-damaged grade for a disproved missing. **K3 waited (exit 3)** until the candidate was graded again. Also the loss-seen notice and the R3 Q7 test tightenings. Tests L01-L06.
- **s514a (attack). No BREAK.** G1: the K3 wait had no end except a grade call (AT04). G2: a failed loss-seen notice left the loss on disk nowhere (AT09). G3: pre-B193 releases are not told again (AT13). G4: four mutants survived the shipped tests (MA1, MA2, MA4, MS1). NITs N1-N5. **Owner, 3:57 PM:** G1 no wait; G2 fix it; G3 a stated limit; limit 3 kept; land G4, N2, N4.
- **s516a (fix 1).** K3 no longer waits. It releases with its own notice and records the checked grade in the release line. The grader's next call writes the matching line, read from that entry (PC:1849-1857, PC:2378-2413). K3's held-key skip is gone. The loss-seen line and its retry were added. N2: K3 names the record's read error (K3:486-500, K3:593-595). N4: X01/X02 split into X01, X01C, X02, X02C. Tests L03 (rewritten), L07, L08, AT04, AT09, AT10, AT12, AT15.
- **s519a (attack). No BREAK.** G2-1: the loss-seen key had no version id, so a second version with the same bytes got no line and its failed notice was never retried (E04, strict xfail). G4-1: since item 1, AT05 no longer pins K3's side (E07). G2-2: no test pinned "written once" or K3's filter (E05). NIT-1 and NIT-2, below. Crash orders E01-E03 found no wait and no double notice.
- **Lead, 2026-12-22 (text only, owner 6:10 PM block item 1).** K3's mode text (K3:50-54) and the `missing_disproved` docstring (PC:2340-2343) no longer describe the old wait, and AT04 is renamed `test_AT04_k3_never_waits_for_a_grade_call`. Line counts are unchanged, so every anchor here still holds. The diff is `lead_text_edits.diff`.
- **s521a (fix 2).** The version id is added to the loss-seen key (PC:1916-1917). E04, E05 and E07 land. E04 now passes and is no longer xfail (`E:34`). New test L09. No migration was built, because no round-1-form line can be on disk: `git grep seal_loss_seen 13a9023` and `git log --all -S seal_loss_seen` find nothing (rerun by me).

**K3's exit codes**, for a governing `ERROR_MISSING` that a checked grade disproves, with no grade call before K3 (READY_s516a `:74-83`; measured by AT04, AT12 and L07):

| Case | BASE | s511a | s516a = s521a |
|---|---|---|---|
| release record readable | 0, released `ERROR_MISSING`, no notice | 3 (waits) | 0, released seal damaged, one notice by K3 |
| K3 calls 2-5, no grade call between | 0 (already released) | 3 each | 0 each; the tree is byte-identical |
| release record mode 000 | 2 ("REFUSED: PermissionError") | 3 | 2; error type named; nothing written (K3:486-498) |
| one undecodable release-record line | 0 | 3 | 0; released seal damaged; `ValueError` named (K3:499-500, :593-595) |

s521a did not touch K3 (`fix_only_s521a.diff` changes `pool_contract.py` and two test files).

## Evidence

- **Lead's rerun in the review clone, 2026-12-22:** `LEAD_RERUN.md` in the records folder: the 13 files below, script form, on the final text.
- **Suites, BASE against NEW** (READY_s521a `:93-109`, script form, each file alone, at most two at once):

| File | BASE | NEW |
|---|---|---|
| test_seal_damaged_b133 | 56/56 | 56/56 |
| test_attack_s474a | 13/13 | 13/13 |
| test_attack_s490a | 6/6 | 8/8 (X01, X01C, X02, X02C strict xfail) |
| test_attack_s495a | 6/6 | 6/6 |
| test_attack_s503a | 8/8 | 8/8 |
| test_stage_release_k3 | 13/13 gates; control KX0 CRASH | same (the 2eb65de baseline has no `key_grade_lines`) |
| test_c13_audit_result_g | 10/10 | 10/10 |
| test_grading_code_gates | all pass, all mutants killed | same |
| test_grading_link | 61/62, G61 red | 61/62, G61 red (red on main) |
| test_outcome_known_k125 | 11/11 | 11/11 |
| test_lost_receipt_b193 | absent | 9/9 |
| test_attack_s514a | absent | 15/15 |
| test_attack_s519a | absent | 7/7 |

  No red appears on NEW only. Pytest form was last reported at s516a (READY_s516a `:123`); s521a ran script form only.
- **Mutants** (`b193_mutants_s521a.py`; in memory, KILLED only when the text was found and the gate failed on its own tag): **35/46 killed.** S516A 23/23. S521A 4/4 (M21_NOVID and M21_RETRYDEDUP, M21_RETRYRUNVID by L09; M21_NOVID_E04 by E04). S519A: 8 killed, 10 survived, 1 pattern not unique.
  - Four of the survivors are a killed mutant run against a weaker gate: X_K3NOFILTER_L08, X_LOSSDUP_AT08, X_LOSSDUP_L08, X_AT05K3. Each one's change is killed elsewhere (E05, E05, E05, E07).
  - Six look equivalent (NIT-2). X_GRFILTER: `counted_view` and `governing_grade` drop recorded-only lines anyway (PC:2259, PC:2461). X_MDGUARD: the grader's own-grade guard on K3's entry. X_STABLE2: the evidence check in `_missing_or_disproved`. X_RRPHASE: the phase filter in `released_missing_disproved`. X_RETRYONDISK: `append_owner_notice` dedups anyway (PC:578). X_N2CONTENT: the record error texts carry no content.
  - X_E04, the pattern that is not unique, was s519a's candidate fix. Its text is gone now that the fix is built.
  - B133's 87 package mutants: 87/87 killed on s516a (READY_s516a `:145`). Not rerun at s521a.
- **Attacks:** s514a and s519a, no BREAK (above).

## Questions

Answer each with `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION` or `NEEDS EVIDENCE`.

**Q1. Your sequence 1.** Is it closed? Find an order of the second receipt loss, the regrades and K3 in which a draw whose `ERROR_MISSING` a checked grade disproves is released with no `SEAL_DAMAGED` notice naming it, or is released as `ERROR_MISSING`. Start from L01, L02, L03 and L07.

**Q2. Your sequence 2.** Is it closed? Find an input where a loss seen while the release record cannot be read, with or without a failed notice write, ends up named by no notice on disk after recovery. Include two versions with the same bytes (L09).

**Q3. K3 against the grader.** Can the grader's later line ever disagree with what K3 released: another state, another version, another notice key, or a second notice? The grader reads K3's entry only when its held view no longer shows the checked grade (PC:1849-1857, PC:2378-2413). K3 reads the raw grade file without the loss lines (K3:430-432, K3:468). The crash orders are E01-E03.

**Q4. The loss-seen line and counts.** Can a loss-seen line change any count on any of the four views (V2, V3 or V2b, the released pointer, the next draw), or either due flag? L08 and L09 compare a copy of the root with the lines taken out (LR `:403`, `:509`). Readers outside the package that I found are `agents/watcher_loop.py:933` (`find_durable_grade`, E06: it stops a kind-"none" cycle and counts nothing) and the file hash at `:982`. Is there another reader?

**Q5. N5.** The loss-seen notice and line carry the checked grade's state inside their evidence (`CHECKED_GRADE_SEEN`, `"state": "GRADED_HIT"`; PC:1902-1907). Their own state is null and the message claims nothing about counting (PC:540-545). Is that nested field a claim your R3 Q6 forbids?

**Q6. NIT-1.** After a crash between K3's `releasing` line and the pointer move, with a grade call before the retry, the retry's `releasing` and `released` lines carry no `missing_disproved` entry. Only the crashed line names the checked grade (E02). `released_missing_disproved` reads the crashed line (`setdefault`, PC:2412). Is a `released` line without that evidence acceptable, or must the retry carry it?

**Q7. The proof.** Is "another version's grade line of the same key and arm shows the seal checked out" (`grade_shows_checked_seal`, PC:2186; PC:2345-2356) the right proof that `missing` was wrong? This includes the intact case (L02: files intact when V2 is graded again, recorded as seal damaged and told). Find a false disproval on a true never-sealed key. AT05 and E07 check another arm. AT06 (a hand-made line) is a stated limit.

**Q8. K3's exit codes.** Find a path where a disproved `ERROR_MISSING` makes K3 exit 3. Also find an unreadable release record that K3 does not name, or a write made before K3 refuses (K3:486-500).

**Q9. NIT-2.** Is any of the six surviving guards reachable on a state this writer can produce? If one is, show the state. Pinning one needs a hand-made release-record or grade line.

**Q10. Anything else** that should hold this commit.

## Stated limits (not asked to fix; say if any is wrong)

1. **G3** (READY_s516a limit 1, owner 3:57 PM item 3): a draw released as `ERROR_MISSING` by pre-B193 code, while a checked grade of another version existed and the files are intact, is not told again. Only practice streams can be in that state (row B129). A later receipt loss is told by B133's path (AT13).
2. **Limit 3** (READY_s516a limit 2, kept by the owner): V2's own pre-release view counts (1, 1), not BASE's (2, 2). The count agrees with what the release then does (AT11).
3. **N1** (READY_s516a limit 3): one notice per affected version and key. With fix 2 this also holds for loss-seen lines (L09). A loss-seen notice can be followed by the after-final notice once the record reads (AT08).
4. **N3** (READY_s516a limit 4): a hand-made grade line can turn a true "never sealed" into seal damaged (AT06). Nothing is counted. BASE does the same through the pin path.
5. **The grade file lags K3** (READY_s516a limit 5): until the grader is called again on the released version, the grade file keeps its `ERROR_MISSING` while the release record says seal damaged. If it is never called again, the grade file never gets the matching line. Counting does not depend on it.
6. **NIT-1** and **NIT-2** (READY_s521a limits 1, 2): above, Q6 and Q9.
7. **READY_s511a limit 4:** a target-level `ERROR_MISSING` on another arm, or on an older key that is not the due key, is not graded again by Chapter 13. K3 checks only the primary arm. This is the same scope as B133.
8. **B133's limits are unchanged:** F1, the F3 guard, F4, F5, MY1, R2 Q5 and Q7, and MW2 (READY_s511a limit 5).
9. **Row B195, not built here:** C13's line (C13:407) prints "owner notice written" even when the write failed (READY_s516a For Beta). The failure line before it says so. It is behaviour, so the owner gave it its own row.
10. **One old comment left as it is on main:** PC:1884 ("or K3 waits for one") is B133's text about another version's standing grade.

## Not asked

WATCHER (how it reacts to K3's exit codes, and E06's stop), B179 (K3 on an abstention, `TODO:429`), the release and sealing paths that B133 already reviewed, practice-stream handling, and any hit rate. Nothing here touches the sieve, the pipeline steps or the rigs.
