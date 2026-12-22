## Prior record

- **Finding 1 · Governing rule omitted from the R2 table.** **ALREADY RECORDED** in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF) at RF:3620–3622, also quoted in the B133 R3 Alpha request:27. On a temporary read error, affected keys must have no counted answer, including existing grades, until the record reads again. Keep the original grades. This directly governs Q4 in addition to RF:212–215. The package meets it in my checks.
- **ALREADY RECORDED.** Repeated all nine case-insensitive file searches in Alpha's scope S against tracked `1cf593d`. Counts match in request order (10, 7, 3, 17, 0, 2, 8, 2, 23). Checked `docs/TODO_CONSOLIDATED.md:379,383,443`, `docs/exchange/LEDGER.md:168`, B193 R1 Beta:51–61,76–101, B133 R2 Alpha:86–88,107–110 and R2 Beta:75–81. Searched RF and handoff addenda for B193, lost receipts, release records, unreadable receipts and permanent exclusions. Addenda 21:9 and 54:9 repeat RF:212–215,393–396. RF:230–231,2700–2702,3199,3624,3966,4136–4139,4300,4305,4348 set the scope and limits.
- **NEW.** Searched rulings, proposals, chapter audits, TODO, wider docs, exchange and the package records for bad members, bad evidence codes, mixed phases, independent receipt loss and regrades after refusal. Searched Python callers by filename, constant and reader names. The checks below narrow A, G and I and the claim about L12. **CHANGES A RULING** — none.
- I did not search rigs, remote repositories, private archives or live run data.

# X-B193-LOST-RECEIPT · R2 · Beta review · 2026-12-22 PST

Main and review clone `/home/michael/tfm_worktrees/b193-beta-r2-20261222` were both at `1cf593dbfd5d7e0a5c40f6e84b42f4baed68a4f6`. Request SHA-256 `b118f20dfef85dc1e2b9c8086c9ce5f7d52bdd2d5fc75eba1e465563f936409c`.

`git status --porcelain` in main at read time

```text
?? docs/exchange/to_beta/X-B193-LOST-RECEIPT_R2_ALPHA_REVIEW_REQUEST_one_read.md
```

`git status --porcelain` in the review clone

```text
 M chapter_13_diagnostics.py
 M pool_contract.py
 M scripts/stage_release.py
 M tests/test_attack_s490a.py
 M tests/test_attack_s495a.py
 M tests/test_attack_s503a.py
 M tests/test_grading_code_gates.py
 M tests/test_seal_damaged_b133.py
?? docs/drafts/b193_beta_r2_20261222/
?? tests/test_attack_s514a.py
?? tests/test_attack_s519a.py
?? tests/test_attack_s534a.py
?? tests/test_lost_receipt_b193.py
```

| Question | Position | Severity |
|---|---|---|
| Q1 · R1 Q3 | NO OBJECTION | — |
| Q2 · One read | NO OBJECTION | — |
| Q3 · Limit A | SUGGESTION | — |
| Q4 · Unreadable record | NO OBJECTION | — |
| Q5 · Corrected texts | NO OBJECTION | — |
| Q6 · Other commit holds | NO OBJECTION | — |

**R1 Q3 is closed. I found no LIVE objection in the round-3 diff or AS01–AS03.** The grader now records the damage on the first call while the neighboring line is still bad. The remaining qualifications concern the limits and what the tests prove.

PC = `pool_contract.py`, C13 = `chapter_13_diagnostics.py`, K3 = `scripts/stage_release.py`, LR = `tests/test_lost_receipt_b193.py`, SD = `tests/test_seal_damaged_b133.py`, AT = `tests/test_attack_s514a.py`, AS = `tests/test_attack_s534a.py`. Anchors refer to R2 unless marked otherwise.

## Q1 · A valid decision survives another line's error

I ran the supplied `q3_repro.py:17–34` in both review clones. With the first byte damaged, K3 returned 0 and named ValueError in both. R1 gave two `ERROR_MISSING` answers with three grade lines. R2 gave two `ERROR_SEAL_DAMAGED` answers with four lines, one damage, one notice and both due flags false. Repair brought the counts to (1, 1) without another grade or notice. L10, L11, AS01 and AS03 also passed (LR:678–725, AS:54–65,90–104).

I separately set `not_counted` to null on just the due draw's first phase, then just its second phase in a fresh fixture. Either surviving phase supplied the hold and one matching disproval. Both runs reported the faulty line, left only the earlier draw unsettled and added one deciding grade. The line-local flag resets for each recognized record, and only an error on that line excludes its evidence (PC:2133–2159). R1 discarded everything on any error (R1 PC:1771–1774).

There **are** no-error cases under a literal reading of “any other damage.” Changing one phase's schema, phase name or evidence code while keeping the other intact produced damage with no read error. The first two are B133 F4 (B133 R2 Alpha:109). The third is discussed under Finding 2. These cases did not suppress a valid counterpart. Open tails also remain outside the closed-line check (PC:475–485,2123–2135,2406–2418).

## Q2 · One content read per grade call

C13:249–253 calls the grader once. PC:1769–1779 supplies a fresh dict to the same reader that returns the holds. PC:2112–2119,475–485 reads the bytes once. PC:2160–2175 checks metadata for the error bound. Every accepted evidence key has already contributed its three-part hold (PC:153–161,2148–2159,2406–2418). The reverse need not hold. An ordinary exclusion needs no disproval, and A deliberately retains good holds. The grader looks up the version and dataset hash as well as the held key (PC:1853–1863).

I found no second grader reader. Python audit events for opens of the release filename showed one read-open per regular-file grade call, including the mixed cases, two on clean R1, and no open for a directory rejected before reading. The standalone wrapper has no Python caller in the tree (PC:2421–2433). K3's probe, hold check and reconciliation are separate paths (K3:497–506,519–531, PC:2059–2062).

## Q3 · Keep the boundary, qualify A

Keeping a good exclusion is consistent with RF:2702. Declining to take positive evidence from a structurally invalid line is a defensible limit. **Say that the old missing decision persists when every matching phase fails validation, a good hold remains, and no independent damage decides the target.** One valid phase suffices. With both phases' `not_counted` null and intact seals, I measured the held key, zero release evidence, a reported error, due missing, one notice and no counted due. Repair produced one disproval.

With the same two faults, I also removed receipt 2 before grading V2 (LR:102–109,135–146). V2 immediately gave damage with `LINE_NO_RECEIPT` and `PINNED_LINE_LOST`. Restoring both files added no disproval line. The damage already governed, with one notice and only draw one counted after repair. R1 behaved identically. Independent damage can decide the target (PC:1472–1497), and that decision does not satisfy the later disproval guard (PC:1855–1863,2339–2345). No additional build round suggested.

## Q4 · Limit C

Yes. I made the record mode 000 or a directory **before the first V2 grade after K3**. Each reported its error, returned two unsettled keys, zero counted, both due flags false and one new V2 target-level damage line naming the checked grade. The notice stayed one. After recovery I got (1, 1) and no new line. The reader returns no confirmed holds on failure. The checked grade remains available to disprove missing, while the count masks uncertain grades and the write filter withholds line grades (PC:2112–2119,1787–1790,1822–1835,1853–1855,2366–2378,1934–1943, C13:296–308,375–382,411–419). This satisfies RF:212–215 and 3621. A missing file is a separate pre-existing convention (PC:478–481,2075–2078).

## Q5 · Text and measurements

- **D.** Alternating loss and restoration of receipt 2 twice after the initial disproval yielded five damage lines, one notice and (1, 1) throughout. An unchanged sixth call added nothing (PC:1485–1492,1947–1956,2331–2338).
- **E.** I measured failed opening probe → exit 2, PermissionError, no notice or move. Mode 0444 → exit 2 after one notice, no move. Injected full-read failure after a successful probe → exit 0 with OSError when append succeeded. A 600-second delay with a bad line → exit 3 naming only the delay. Read “only on a call that releases” as referring to the deferred full-read note. The failed probe names its own error immediately (K3:488–514,555–561,584–601).
- **F.** AT03 now checks the V3 hit on reread and the one governing hit at ledger line 2 before V2's regrade. AT06 checks both release exits are zero (AT:189–219,271–294). The historical AT03 name remains as disclosed.
- **B.** The helper waits 20 ms (SD:2250–2267). The separation on a real release remains an inference. I did not measure live timing.

## Q6 · Other findings and limits

2. **Limit I has an observable consequence.** In the AS03 arrangement with only the due `releasing` phase, omit the extra bad line and append `!` to that phase's `missing_disproved.code`. I measured a hold, no evidence, no read error, `ERROR_MISSING`, one notice and both flags false on R1 and R2. The decision still says damage, but no valid disproval survives. A wrong code fails the evidence predicate silently (R1 PC:2398–2412, R2 PC:2133–2159,2406–2418). Record this under I as a damaged-input limit. I found no ordinary K3 output that produces it. **H** holds for the exact five-part key. First accepted evidence wins, and K3 uses one base for both phases and copies the earlier entry on reconciliation (PC:2157–2159,2414–2417, K3:526–530,567–590).

3. **Limit G needs a precise comparison.** With mode 000 before K3, both main and R2 refused with exit 2, the pointer stayed unchanged and **nothing is released from it**. After access returned, V1 showed (2, 2) on both. After grading V2, R2 showed damage and V1 fell to (1, 1). Main still showed missing on V2 and (2, 2) on V1. Apply “same on main” to the pre-regrade observation only (RF:4348, main PC:1437–1458, main K3:534–542, R2 PC:1470–1497,2481–2504, K3:497–505,554–556). This is the stated limit, with the comparison measured through recovery.

4. **Test wording.** L12's counter spans both calls inside `_grader_agrees`. I measured a clean first call and an injected EIO on the second, with both keys unsettled on that second call. Its result is discarded apart from file counts. The error-free assertion belongs to a separate call with a fresh counter (LR:268–284,729–746,759–776). Narrow `READY_s532a.md:66` accordingly. L14 and AS02 return the while-bad due state without asserting it (LR:823–835, AS:74–87). If A is intended as an exact regression test, assert the old missing state and that the due key is absent from the unsettled set in those intact-seal fixtures.

**Verification.** All six requested hashes and all ten records in `SHA256SUMS` matched on recheck. The differences between the R1 and R2 package files matched the five-file diff and the separate AS patch. Review-clone `git diff --check` was clean.

With `~/venvs/torch` active, I ran the ten files in `LEAD_RERUN.md:2–11` separately under pytest with temporary synthetic fixtures. **136 passed, 7 xfailed** (2 in s474a, 4 in s490a, 1 in s503a). AT13 initially skipped, then passed with `S514A_BASE_TREE` set to main (AT:508–522). I also ran the S532A set of `mutants_s532a.py`, **10/10 killed**, including X_GRFILTER by L13 (LR:781–796, PC:1739–1744). I read the attack's broader comparisons, timings and survivor list (`ATTACK_s534a.md:65–102,106–126`). I did not rerun those campaigns or the older mutant sets. J remains recorded. All additional checks were local, synthetic and under `/tmp`.
