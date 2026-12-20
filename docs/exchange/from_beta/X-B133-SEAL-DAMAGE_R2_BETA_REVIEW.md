## Prior record

- **ALREADY RECORDED — Finding 1, governing record omitted from the R2 search.** For Q2, `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:307–315` specifies when WATCHER can proceed without a counted grade and why it keeps the actual state and reason. Read with the genesis correction in `docs/exchange/from_beta/X-ITEM6-PLAN_R3_BETA_REVIEW.md:61`. This distinguishes reporting a historical state from acting on it. For K4 and the separate header change see `docs/TODO_CONSOLIDATED.md:426,433` (B176, B183).
- **ALREADY RECORDED.** Repeated the four R2 searches in R1 scope S on the review clone. In request order I found 9, 4, 2 and 2 distinct files. The third search finds the R1 request and X-ITEM6-PLAN R3 request. The fourth finds the TODO and X-OUTCOME-K125 R1 request. The discrepancy with “in code only” and 5 does not change the release rule. Checked B133, B179 and C25 (`docs/TODO_CONSOLIDATED.md:383,429,467`), the R1 pair, `docs/exchange/LEDGER.md:162–163`, `docs/exchange/DEFERRED.md:58`, and the READY and ATTACK sections for the changes and limits.
- **ALREADY RECORDED.** RF below is `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` in main. RF:111–124,2699–2704,2995–2999,3199–3200,3512–3519 cover missing, standing, permanent exclusion, version selection, fresh decisions and the last round. RF:3578,3586–3588 keep the boundary and authorize R2. F1, F4, F7, the B179 wait, the separate timeout work and the notice retry limitation are status.
- **NEW.** Searched the rulings, proposals, chapter audits, TODO, exchange, wider docs and package records for unreadable or lost release records, existing hits, pre-hold grades, after-final notices, retries and damage outside the due target. Searched Python callers for grade reads, due fields and prediction validation. New measurements below cover intact but unreadable releases, a second receipt loss before release, a bad time on a bad line and test omissions. **CHANGES A RULING** — none.
- I did not search rigs, archives, remote repositories, other agents' private work or real run data. The separate REV9 worktree named by C25 was unavailable in the reviewed checkouts. I used the tracked references and local owner rulings.

# X-B133-SEAL-DAMAGE · R2 · Beta review · 2026-12-20 PST

Both checkouts were at `74878fb4235340a0dd4a128d34e4361fca8710ab`. Code anchors refer to `/home/michael/tfm_worktrees/b133-beta-r2-20261220` unless marked BASE. SD refers to `tests/test_seal_damaged_b133.py` and A to `tests/test_attack_s474a.py`. Package documents are relative to `docs/drafts/b133_fix_r4_20261220/`.

Main at first read, `git status --porcelain`

```text
 M docs/exchange/LEDGER.md
?? docs/exchange/to_beta/X-B133-SEAL-DAMAGE_R2_ALPHA_REVIEW_REQUEST_rounds3_4.md
```

Review clone at first read, `git --no-optional-locks status --porcelain`

```text
 M chapter_13_diagnostics.py
 M pool_contract.py
 M scripts/stage_release.py
 M tests/test_c13_audit_result_g.py
 M tests/test_grading_code_gates.py
 M tests/test_stage_release_k3.py
?? docs/drafts/b133_fix_r4_20261220/
?? tests/test_attack_s474a.py
?? tests/test_seal_damaged_b133.py
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Permanent exclusion | OBJECTION | LIVE — A temporary read failure on two intact release lines let a previously excluded draw count, including as a newly written hit. |
| Q2 · Unsettled due answer | NO OBJECTION | — |
| Q3 · Fresh decision | NO OBJECTION | — |
| Q4 · Lock span | NO OBJECTION | — |
| Q5 · Time bound | OBJECTION | THEORETICAL — A malformed hold with a plausible but falsely early timestamp can free the key even on one clock, which requires damage beyond normal K3 output. |
| Q6 · Standing notices | OBJECTION | LIVE — Losing the receipt again before release produced a notice that a hit stands on the very candidate graded and released as damaged. |
| Q7 · Partial reads and limits | OBJECTION | THEORETICAL — An invalid key made entirely of strings silently loses the hold when no good copy survives, which requires malformed records. |
| Q8 · Undamaged parity | NO OBJECTION | — |
| Q9 · K4 | NO OBJECTION | — |
| Q10 · Tests | SUGGESTION | — |
| Q11 · Additional hold | NO OBJECTION | — |

**Owner decision.** Q1 and Q6 are the two LIVE issues I would hold for Michael. RF:3519 sends the remainder to the owner as limits. I am not requesting another build round. Q5 and Q7 do not hold the commit.

## Q1 · A read failure can change the count without changing the release record

SD37 and SD38 passed through the reread and next draw with a readable record (SD:1621–1699). K3 writes both phases from the same base, including missing in `not_counted` (`scripts/stage_release.py:448–459,524–542`). I then used the same temporary permission failure as SD32 (SD:1415–1455), **after** release. Neither case needed a malformed line, a lost second phase or a clock change.

1. Follow SD37 through release with a V2 damage decision and an existing V3 hit. Stage the next draw. Set only the synthetic release file to mode 000. Reread V3, then grade the next candidate. V3 reported `counted_due=true`, `counted_due_new=false`. On both calls all three summaries showed graded 1, hits 1, and streak counted 1. The error was `PermissionError` and the held list was empty. Restoring read access returned all counts to zero. A single undecodable closed line in place of both phases also let the existing V3 hit through.
2. Follow A:99–113 through an `ERROR_MISSING` release. Put the synthetic seal pair back, make the release file unreadable and grade the released pointer. **Both due flags were true**, all three summaries gave 1/1 and the streak counted one. With read access back the same pointer gave `ERROR_MISSING`, both flags false and zero counted. I compared the release bytes before and after. Both phases survived unchanged. F1 as written in `READY_s479a.md:282–286` requires loss of the released line. The same weakness affects an intact file during a read failure.

`pool_contract.py:1914–1921` returns no known keys on an I/O error. Only known keys mask existing hits and misses at `:1708–1719`. The fallback at `:1743–1747,1766–1780` selects target damage only and filters newly computed line grades. It cannot mask an existing hit or protect a missing-only history. The result feeds both views at `:1847–1863`, then the due decision, predictions, summaries and streak at `chapter_13_diagnostics.py:263–280,295–317,369–377,398–404`. The error is visible but does not prevent the count. A later correction cannot retract a previously emitted new-hit flag.

K3 reads raw grades (`scripts/stage_release.py:425–449`). I found no second count via an ordinary same-pointer retry, which reconciles and returns before that read (`:475–504`). WATCHER's raw lookup is a restart check that stops on evidence of a grade without a decision (`agents/watcher_loop.py:924–946,1316–1325`).

For a remedy, keep confirmed exclusions separate from uncertain decisions. For the latter, apply the uncertainty to existing grades as well as new ones and include possible missing releases. Withhold a counted answer for the affected key until the disposition can be read. Preserve the original grades. Gate both sequences above, including the return to readable state, and keep SD43's unrelated later draw as a control.

## Q2 · Due decision and historical totals

With a declared primary arm I found no remaining empty-selection disagreement. SD39 and A13 cover zero lines and a nondeciding line (SD:1702–1724, A:468–487). In A07 I measured exit 3 and an unsettled candidate. Chapter 13 keeps the historical grade, disables both due flags and omits the predictions. K3 waits for the candidate's own decision (`chapter_13_diagnostics.py:277–291,305–317,374–384`, `scripts/stage_release.py:425–462`).

I measured `UNSETTLED`, no membership value, no best rank, no hit values and zero pool size and exact hits. **History remains visible.** In the one-hit fixture `sealed_counted_hit_rate` was 1.0. Pipeline health reads that aggregate, and the console can print the historical due state (`chapter_13_diagnostics.py:780–785,1061–1063,1102–1125`). I found no consumer treating that as a new due hit. The orchestrator skips triggers and WATCHER requires new counted evidence for a hit (`chapter_13_orchestrator.py:424–437`, `agents/watcher_loop.py:989–1021`). G41 checks a historical miss, grade-new and streak in diagnostics, without asserting the contents of `due_grade` itself (`tests/test_grading_link.py:2077–2091`). Labeling the console state as history would help.

## Q3 and Q4 · Retry and serialization

SD35, SD40 and A06 passed (SD:1524–1568,1727–1797, A:233–266). A06 returned one damage notice through three cycles. For a repeated state and reason, the previous object must have stopped governing and the proposed one must govern after append. An unchanged retry did not append. One fresh **governing** decision can coexist with a separate line-level observation. Notice identity includes code, version, arm, target and state (`pool_contract.py:510–515,548–558,1784–1797,2074–2099`). The cross-version notice issue is Q6.

SD41 and A11 passed (SD:1818–1888, A:429–449). The release takes stage then grades, reads grades, writes notices and fsyncs the releasing line and directory before dropping grades. At entry to the actual pointer replacement I acquired the grade lock independently and nonblocking. The grader takes grades, briefly takes the ledger lock and later takes the notice lock. I found no reverse edge or intervening cooperating grade writer (`scripts/stage_release.py:217–225,493–511,515–538`, `pool_contract.py:360–373,548–558,1679–1682,1748–1752,1798–1806,1838–1842`). This says nothing about overlap frequency.

## Q5 and Q7 · What the error bound proves

Given trustworthy comparable stamps and mtime, a grade read before release is no later than that release or a later append. The comparison includes equality and unknown grade times. I found no arithmetic counterexample under those assumptions (`pool_contract.py:1875–1881,1956–1987`). Q1 can bypass even a correctly bounded hold.

**The bound also trusts the damaged line itself.** I kept only a damaged key's `releasing` line, set both hold fields to null, restored the receipt and graded. With its real stamp I got damage and zero counted. Changing only that line's `at_utc` to `2000-01-01T00:00:00Z` gave a release error **and a counted hit**. Neither host clock nor mtime was changed. The reader saves the stamp before checking the fields, then takes the minimum starting at the same index (`pool_contract.py:1938–1946,1963–1970`). Exclude suspect stamps from the evidence used to free keys, or state the additional timestamp-integrity assumption.

Null, non-string or non-object members, undecodable closed lines, valid neighbors and both tail cases behaved as specified (SD:1248–1282,1891–1928, A:164–195, `pool_contract.py:1925–1955`). F1, F4 and F7 are incomplete as a list of failure modes. In the same one-phase fixture I changed the session to an empty string in both lists, leaving schema and phase intact. The reader accepted a different key without error and the restored hit counted. Validate membership against the release keys and primary arm. Complete file loss also produced no error and a counted hit, consistent with the documented missing-file convention (`pool_contract.py:457–467,1884–1888`). Without independent evidence of a prior release this is indistinguishable from first use.

## Q6 · The notice can contradict the release decision

SD44 and A05 protect the case where the exclusion is already readable (SD:2004–2056, A:199–229). **Move the second receipt loss to just before release.** Grade damaged V2, restore the receipt, grade the SD37 alternate V3 hit, reread V2, lose the receipt again and grade V2. V2 showed `ERROR_SEAL_DAMAGED`, graded 0, damaged 1. The notices file now had both `SEAL_DAMAGED` and `SEAL_DAMAGED_AFTER_FINAL_GRADE` saying a hit stands, both carrying V2's identity. K3 returned 0 and recorded V2 as damaged and not counted. An unchanged V2 retry added no notice. The erroneous notice was already durable when the hold arrived.

The standing lookup spans versions. A damaged pin can select V3's hit and stamp the notice with the current V2 identity. At that point neither release filter applies (`pool_contract.py:1441–1450,1727–1732,1766–1770,1830–1837,516–521`). Require the notice's claim and identity to agree with the governing decision for the version it names. Test both orders of the second loss relative to release.

I also measured the previously stated retry limit (R1 request:63). A standing hit's failed notice was reported, then lost when the next draw became due despite the notice path being writable again. A first receipt loss detected only on the next draw likewise yielded no after-final notice for the older hit. Only due targets enter the after-final check and only damage grade lines supply the persistent retry queue (`chapter_13_diagnostics.py:243–253`, `pool_contract.py:1437–1450,1813–1837`). These observations do not imply a second counted hit.

## Q8 and Q9 · BASE and K4

At a fixed grading clock I compared BASE and NEW on identical synthetic hit, miss, missing, pending and unchanged hit-rerun inputs. Grade bytes, summaries after removing the two added zero fields, and streaks matched in all five. I found no ordinary counterexample to the narrowed claim (`pool_contract.py:2102–2112,2150–2164`, BASE `pool_contract.py:1437–1463`). Changed retry decisions remain outside it.

K4 uses the alias and the root, known-log and current-pointer entries. The added notices path is unused. K4 checks seal evidence under its ledger lock and appends to the floor log. None of the four changes in Q9 enters that path (`scripts/outcome_known_backfill.py:20–22,307–345,366–378`, `scripts/stage_release.py:75–84,108–113`). I measured 75 passed on each side.

## Q10 and Q11 · Test claims and remaining scope

- **Measured surviving mutations.** Returning pool size 100 while unsettled passed all 51 gates and all 13 attack expectations. SD45 records pool size but never asserts it. Returning `GRADED_MISS` instead of `UNSETTLED` also passed SD45 (SD:2077–2102). Assert the exact size, state and null membership for this fixture.
- Removing `not_counted` from only the first phase passed SD38 and SD27. SD38 checks the second line, while SD27 uses a damage release with a redundant hold field (SD:1248–1282,1696–1699). Test missing with only the first phase. Keeping the grade lock through the move passed SD41 and A11, confirming the recorded N12 gap (`inputs/ATTACK_s474a.md:221`). Probe the lock at replacement as in Q4.
- SD42 replaces the list with `[5]` despite describing a good neighbor. A03 covers the neighbor (SD:1891–1917, A:164–181). A06 reports the notice count without asserting it. A07 accepts **any** nonzero exit as a wait and returns before the release assertions (A:259–266,283–297). Require exit 3 and the expected reason on the wait path. A09 checks the restored state but only logs the release result, A10 computes the raw counted list without asserting it, and A13 checks for any line without requiring the claimed superseded state (A:375–382,418–424,484–486). SD43 independently checks the release result (SD:1992–1999).
- Add the Q1, Q5, Q6 and Q7 combinations above. I found no independent Q11 hold. Finding 1 is in the prior record.

## Verification boundary

I activated `~/venvs/torch` and ran the B133 script (51/51), its in-memory mutants (71/71 killed), the attack script and pytest (10 passed, 3 strict expected failures A01, A02, A12), the K4 backfill suite on both sides, the synthetic probes and extra mutations above, and `git diff --check`. Execution and scratch files stayed under `/tmp`. I checked all eight requested hashes twice and verified all 12 entries in `SHA256SUMS_lead`. I read the other suite results in the request and package records. Independent reruns of the wider suites, WATCHER integration and the later landing proof are **UNAVAILABLE** here. No live data or services were used. These checks measure accounting and notice behavior. They provide no estimate of hit-rate lift.
