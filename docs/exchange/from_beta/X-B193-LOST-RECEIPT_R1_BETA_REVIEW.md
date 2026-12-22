## Prior record

- **ALREADY RECORDED.** Repeated the request's case-insensitive file searches in scope S at `92813f9`. The counts match. Checked `docs/TODO_CONSOLIDATED.md:379,383,429,443`, `docs/exchange/LEDGER.md:162–165`, `docs/exchange/DEFERRED.md:58`, B133 R3 Beta:45–62,85–100 and `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_54.md:9`. The two silent losses, test gaps, B179 and prior B133 limits are status. Addenda 21:9 and 24:11 repeat the cited owner decisions. I found no missed governing decision.
- **ALREADY RECORDED.** Searched main's `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF) for B193, lost receipt, seal damage, release does not wait, notice claims and loss seen. Its SHA-256 matches the lead's copy header. RF:212–215,230–231,393–396,2700–2703,3622,3712,3966,4136–4141,4208,4250–4251,4264 govern. Checked the package's RULES, READY, ATTACK and rerun sections. G3, Limit 3, NIT-1 and the separate Chapter 13 message item are recorded.
- **NEW.** Searched rulings, proposals, chapter audits, TODO, wider docs, exchange and package records for mixed readable and unreadable releases, missing disprovals, repeated evidence, AT03, AT06, failed notices and writes before refusal. Searched tracked callers by grade filename, reader functions and path variables. Q3, Q8, Q9 and Findings 1–2 below extend the record. **CHANGES A RULING** — none.

I did not search rigs, remotes, private archives or live run data.

# X-B193-LOST-RECEIPT · R1 · Beta review · 2026-12-22 PST

Before commit. Both checkouts were at `92813f9b289a66af9bc6af0e1b5e89a3ac9b8858`. Main's `git status --porcelain` at first read was

```text
?? docs/exchange/to_beta/X-B193-LOST-RECEIPT_R1_ALPHA_REVIEW_REQUEST_lost_receipt_told.md
```

Review clone `/home/michael/tfm_worktrees/b193-beta-r1-20261222` at first read

```text
 M chapter_13_diagnostics.py
 M pool_contract.py
 M scripts/stage_release.py
 M tests/test_attack_s490a.py
 M tests/test_attack_s495a.py
 M tests/test_attack_s503a.py
 M tests/test_grading_code_gates.py
 M tests/test_seal_damaged_b133.py
?? docs/drafts/b193_beta_r1_20261222/
?? tests/test_attack_s514a.py
?? tests/test_attack_s519a.py
?? tests/test_lost_receipt_b193.py
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Disproved missing at release | NO OBJECTION | — |
| Q2 · Unsettled loss and retry | NO OBJECTION | — |
| Q3 · Grader agreement with K3 | OBJECTION | LIVE — One damaged earlier release line makes Chapter 13 report a confirmed seal-damaged draw as missing on repeated reads. |
| Q4 · Counts and readers | NO OBJECTION | — |
| Q5 · Nested checked state | NO OBJECTION | — |
| Q6 · Evidence on retry | NO OBJECTION | — |
| Q7 · Proof of a prior seal | NO OBJECTION | — |
| Q8 · Exits and diagnostics | SUGGESTION | — |
| Q9 · Surviving guards | SUGGESTION | — |
| Q10 · Additional holds | NO OBJECTION | — |

**Q3 is my only LIVE objection.** Both original notice failures are closed in my tests. The new disagreement affects the reported outcome and damage total. The notice survived and the excluded draw stayed out of the count. RF:4208 calls this the last fix round. I am referring the discrepancy to Michael for disposition.

Anchors refer to the clone. PC is `pool_contract.py`, K3 is `scripts/stage_release.py`, C13 is `chapter_13_diagnostics.py`, LR is `tests/test_lost_receipt_b193.py`, AT is `tests/test_attack_s514a.py`, E is `tests/test_attack_s519a.py` and SD is `tests/test_seal_damaged_b133.py`.

## Q3 · A bad neighbor hides a readable release decision

1. Use LR:124–135 through V2 missing and V3 checked hit. Leave both seal files intact. Change only the first byte of the **first draw's** synthetic release record from `{` to `!`, keeping the newline. Run K3 without a V2 regrade.
2. K3 returned 0, named `ValueError`, moved the pointer and wrote one V2 notice. The new release entry says `ERROR_SEAL_DAMAGED` with the same notice key. Calling `released_missing_disproved` directly found the evidence.
3. Grade `daily3_current.json` twice. Both calls returned `due_grade.state = ERROR_MISSING`, no `due_unsettled`, a line 1 decode error, one missing and zero damaged in `summary_current`. Neither appended the matching grade. Both due flags stayed false. Repair only that byte and grade again. The grader then wrote the matching damage line, with zero missing, one damaged and only the first hit counted.

I also reproduced the disagreement with a bad closed line added **after** K3. On an entirely valid file, injecting an I/O error only on the grader's second release-file read gave the same wrong due state **without any release error**. The next healthy read corrected it.

The first read retains good holds alongside an error (PC:2104–2119,2133–2140,2156). The hold masks V3 and excludes this confirmed key from the unsettled set (PC:1782–1785,1817–1821). Yet PC:1771–1774 discards **all** disproval evidence on any error. On a clean first read the independent second read silently returns an empty map on I/O failure (PC:2385–2392). Either way PC:1848–1858 loses both sources of proof. With an intact pin there is no replacement grade (PC:1472–1476), so C13:277–280,296–308,375–382 reports the old decision. This exceeds stated limit 5 and conflicts with RF:212–215 and PC:2504–2507.

**Suggested check and correction.** Collect valid holds and their version-specific evidence from the same read. Preserve errors and uncertainty for other keys. Repeat LR:253–274 with the damaged first line still present, requiring one matching V2 damage grade, one notice, both flags false and the read error still visible. AT:446–452 uses SD:2250–2265, whose cleanup replaces the whole release file, including the entries K3 just appended. It never tests this combination.

## Q1, Q2, Q4 and Q5 · Notice delivery and counting

- **Q1.** I ran all 24 permutations of losing receipt 2, grading V2 once, grading V3 once and calling K3 once after LR:124–135. All 24 released damage with the matching V2 notice, 12 written by K3 and 12 by the grader. After receipt recovery the released view counted only the first hit. The grade lock covers the decision through the first durable release line (K3:543–555,578–580). Both writers use the same identity and locked deduplication (PC:528–533,552–554,572–585).
- **Q2.** In both orders of V2 and its same-byte twin (LR:484–494), I failed **both** notice writes while the record was mode 000, then restored access and receipt 2 before release. K3 alone left zero loss notices. Grading the next draw twice recovered exactly the two failed keys, two null-state notices and two evidence lines. All four totals were (2, 2). Recovery requires a later writing grade call. The line precedes delivery and the retry retains its version (PC:1914–1928,1956–1966,1999–2022). L04, L05, L08, L09 and E04–E05 passed.
- **Q4.** I also combined V2 missing, V3 loss during the read error and K3 release. With and without the loss line, V2, V3, current and next all gave (1, 1) across all summaries and streak, both flags false (LR:397–419). PC:1742–1744 removes evidence before building the views at PC:2025–2034. K3:430–444 removes it before checking presence or collecting references. I found no other production reader of grade rows. `agents/watcher_loop.py:933–946,1316–1324` explains E06. Line 982 compares **paths** as part of the identity check at lines 977–988. Lines 504–509 check file presence and size for stream binding.
- **Q5.** The nested state describes the historical grade under its own identity (PC:1900–1907,2421–2425). The notice's own state is null and the text leaves counting unsettled (PC:540–545,2001–2002). That is consistent with RF:3622. AT08 produced a separate after-final notice once the record was readable and the loss persisted (AT:309–322). Uniqueness is per notice code and identity.

## Q6 and Q7 · What the evidence proves

**Q6.** E02 returned evidence presence `[true, false, false]` for the three phases, one notice key and (1, 1) after recovery (E:110–133). The intervening grade now records the decision. Both phases qualify and the first matching entry survives (PC:156,2398–2412). I see no requirement to duplicate it in the retry's final line. Q3 concerns ignoring evidence that remains readable.

**Q7.** A trusted checked hit or miss establishes that this arm and target had a seal, even if intact today. The line must identify the first slot, bytes, grade key and durable time, and cannot be recorded only (PC:2201–2206,2344–2356). L02, AT01 and the other-arm controls passed (LR:207–218, AT:139–161,221–251, E:253–264). I found no writer-produced false disproval on a never-sealed key. The fabricated-line limit remains (AT:254–277).

## Q8 · Bound the exit and write claims

L07's five calls passed (LR:305–314). I found no exit 3 caused by disproval. With a 600-second configured delay and a bad closed line I got exit 3 naming only the delay. K3:499–510,593–595 defers the read diagnostic until success. A full-read I/O fault after a successful one-byte probe gave exit 0 with an `OSError` note when appending still worked (K3:491–500, PC:2101–2106).

Two real permission cases narrow the claim. With no regrade and a readable mode 0444 record, K3 wrote the notice, then refused the append with exit 2. With a prior V2 damage regrade whose notice failed, I fixed the notice path and made the record mode 000. K3 wrote the missing notice before refusing. With a prior regrade and an undecodable line it released silently. Only a decision converted by K3 sets `disproved` (K3:458–474,486–500). Notice delivery precedes the record append (K3:553–555,578,219–230). These notices were due and neither refusal moved the pointer. Scope the no-write guarantee to the failed opening probe and report detected read errors even on delayed calls.

## Q9 · Five guards have observable effects

I applied the supplied mutations individually in memory (`b193_mutants_s521a.py:141–149,160–162,171–176` in the records folder). Each substitution matched once. No fabricated grade or release decision was needed.

| Mutation | Reproducer and difference from submitted code |
|---|---|
| X_GRFILTER | Start LR:124–135, regrade V2 intact, lose receipt 2, grade V3 under mode 000, restore both, read the still-current first draw before K3. The mutant changed (1, 1) to (2, 2). The evidence displaced V2's target damage in `latest` **before** recorded-only filtering (PC:2025–2034,2461–2469). |
| X_RETRYONDISK | Same sequence, deny access only to the notice lock on the last read. The mutant reported a failed retry for an already delivered loss notice. The lock opens before deduplication (PC:378–384,577–579,2011–2019). |
| X_STABLE2 | Lose receipt 2 before V2's first grade, get ordinary damage, restore it, grade V3 hit, reread V2. Only the mutant appended a disproval although V2 never had a missing decision (PC:2317–2323). |
| X_MDGUARD | After clean K3-first release, lose receipt 2 and fail only the second release-file read. V2 writes ordinary pin damage. Restore receipt and reads. Only the mutant appended an extra disproval (PC:1850–1857,2390–2392). |
| X_N2CONTENT | Inject a full-read I/O error as in Q8. The mutant printed the errno and injected detail where the package printed only the type (K3:499–500,593–595). No draw content was observed. |
| X_RRPHASE | I found no writer-produced third phase (K3:520–524,578–584). |

I would prioritize a regression check for X_GRFILTER. The count difference occurred only in the mutant.

## Q10 · Other findings and verification

1. **Evidence can change on later calls.** `READY_s516a.md:54` overstates stability. After a K3-first release I graded V2 intact, then twice removed and restored receipt 2, grading after each change. Five damage lines, one notice, (1, 1). Changed evidence codes change the reason and permit another line (PC:1476–1492,1942–1955). Unchanged repeats are stable. This merits a wording correction.
2. **AT03 does not exercise the claimed precondition.** AT:188–203 returns V3's state without asserting it. I measured `GRADED_HIT` after the loss and independently checked V3's one line still governed immediately before V2's regrade (PC:2259–2267). The claim in `ATTACK_s514a.md:94` that AT03 covers a checked grade which no longer governs lacks that evidence. Also, AT:255–257 still describes a K3 wait. AT:268–276 returned 0 both before and after grading. Correct the descriptions and assert the intended preconditions.

No further hold. AT13 reproduced G3, including notices after a later loss (AT:509–522). B195 remains separate (C13:395–408, RF:4251). The R3 Q7 assertions are present in `tests/test_attack_s490a.py:77–92,154–194,264–268,299–309`, `tests/test_attack_s495a.py:135–140,211–216,230–232`, `tests/test_attack_s503a.py:159–165` and SD:2225–2246,2499–2505.

I verified all 11 requested hashes and all 22 manifest entries twice. `git diff --check` was clean. With `~/venvs/torch` active and synthetic scratch under `/tmp`, I ran pytest on SD, s474a, s490a, s495a, s503a, LR, AT and E with main as AT13's baseline. **115 passed, 7 expected failures, 119 warnings.** The submitted mutation runner reproduced **35/46 killed**, ten survivors and X_E04 with no unique match. Both R3 Q7 mutations were caught. I ran the additional probes above separately.

I only read the wider results in `LEAD_RERUN.md:5–23`, including G61 and KX0 red on both sides. Independent wider runs, the earlier 87-mutant set and live integration are **UNAVAILABLE** here. The full grading-gates runner rejects temporary output under `/tmp` (`tests/test_grading_code_gates.py:616–621`). No live files, pipeline, workers or rigs were used.
