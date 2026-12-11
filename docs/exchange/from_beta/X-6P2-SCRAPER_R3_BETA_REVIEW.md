## Prior record

**X-6P2-SCRAPER · R3 · Team Beta · 2026-12-10 PST**

Design review of REV8 on `345da3d6278cbbb4b9974336d21dc0e61bccff34` and the worktree below. REV8 sha256 `cae5855170a0227ddf4d05e869b7e800efd3e646cc225968a7538c7f6b6c4375`. `REV8` below refers to `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV8.md`. Michael decides any remaining disagreement after this round.

**Finding 1 — ALREADY RECORDED.** Add `docs/TEAM_ALPHA_SCRAPER_RECENT_SAFETY_NOTICE.md:55-65` to the governing record. R1 named it. R3 and the R2 governing table it carries forward omit it, although REV8:20-21 carries its service restriction. The notice ties activation to certification and an append-only target. REV4:272-279 also requires a post-publication verifier PASS before enablement. Put that check explicitly in REV8 §10, alongside the owner’s enablement step. The inherited subset-preservation test covers the underlying hazard on the new staging route (`docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER.md:315-318,343-346`, REV8:1603,1760-1765). No new finding about the state of the service.

- **Searches run.** Checked the request and evidence hashes against the worktree. Searched `docs/` by topic and scoped filenames, including `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*_AUDIT.md`, the catalog, backlog, master list and exchange. Read the relevant sections of REV4 and REV8, the publication schema, consumer contract, K plan, item 6 plan and named owner rulings. Traced the landed preload, worker, seal, intake, release, grader and WATCHER paths by line range.
- **ALREADY RECORDED.** B129, the K-plan activation order, the owner’s pointer and timer assignments, B131, B132 and B133 govern. R2’s late-seal and log-intake findings are status. The owner settled the runner rule, odd-day recovery, damage notification and first-backlog approval. `docs/TODO_CONSOLIDATED.md:339-343`, `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md:191-203`, `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:22-25,179-183,202-215,230-232`.
- **NEW.** The remaining REV8 design cases below and the synthetic first-receipt comparison. **CHANGES A RULING.** None proposed.
- **Not searched.** Live datasets, pointers, ledgers, staging, services, source sites, rigs, ser8, private repositories, relay logs or files marked `CONTAINS_UNSEEN`. The cited draw-number scenarios use fictional numbers. No draw value after the specified cutoff was opened or printed.

`git status --porcelain` at first read

```text
 M docs/exchange/DEFERRED.md
 M docs/exchange/LEDGER.md
?? docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV7.md
?? docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV8.md
?? docs/drafts/scraper_6p2/CHANGES_REV7_to_REV8.md
?? docs/drafts/scraper_6p2/CHECK_REV8_s223a.md
?? docs/drafts/scraper_6p2/CHECK_s183b_REV7_20261210.md
?? docs/drafts/scraper_6p2/PROBE_s180e_synthetic_20261210.txt
?? docs/drafts/scraper_6p2/PROBE_s183b_synthetic_20261210.txt
?? docs/drafts/scraper_6p2/PROBE_s217a_synthetic_20261210.txt
?? docs/drafts/scraper_6p2/PROBE_s223a_synthetic_20261210.txt
?? docs/drafts/scraper_6p2/READY_s180e_REV7_20261210.md
?? docs/drafts/scraper_6p2/READY_s186a_REV7_fixes_20261210.md
?? docs/drafts/scraper_6p2/READY_s195b_R2_20261210.md
?? docs/drafts/scraper_6p2/READY_s202a_owner_answers_20261210.md
?? docs/drafts/scraper_6p2/READY_s213a.md
?? docs/drafts/scraper_6p2/READY_s215a.md
?? docs/drafts/scraper_6p2/READY_s218a.md
?? docs/drafts/scraper_6p2/READY_s226a.md
?? docs/drafts/scraper_6p2/SHA256_s223a.txt
?? docs/drafts/scraper_6p2/VERIFY_BETA_R2_s217a.md
?? docs/drafts/scraper_6p2/probe_s217a_synthetic.py
?? docs/drafts/scraper_6p2/probe_s223a_synthetic.py
?? docs/exchange/from_beta/X-B94-COMPARE_R2_BETA_REVIEW.md
?? docs/exchange/to_beta/X-6P2-SCRAPER_R3_ALPHA_REPLY_rev8.md
?? docs/exchange/to_beta/X-B94-COMPARE_R2_ALPHA_REPLY_step5_failed_family_package.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| 1. Walk and terminal sessions | SUGGESTION | — |
| 2. Join report | NEEDS EVIDENCE | — |
| 3. Adjudication | OBJECTION | LIVE — A re-fetch can change the dismissed row’s draw number while leaving its value and key unchanged, allowing changed continuity evidence to be dismissed as the same sighting. |
| 4. Release boundary and readers | OBJECTION | LIVE — The normal Step 3 script preloads the default histories before the proposed check at argument parsing, so a refused launch can already have transferred unchecked history. |
| 5. Pre-release output | OBJECTION | THEORETICAL — A hit on a single-value arm identifies its only value before release, and I found no recorded selection of that arm for the real stream. |
| 6. Mixed fetches and fallback | OBJECTION | LIVE — If a required request crosses entry close before failing, its fallback can omit a now-due session still marked future in the original plan. |
| 7. Completed publication | OBJECTION | LIVE — A main root marked completed before pointer replacement can be admitted after an ordinary crash even though the pointer never moved. |
| 8. Gates and mutants | OBJECTION | LIVE — A skipped publication predicate can be credited as tested when the resolver already refuses the same fixture, leaving validation of the real route unproved. |
| 9. Odd days, damage, fetch timing and order | OBJECTION | LIVE — A surviving cycle reference can identify an older damaged seal while the position fallback still marks a later unsealed target as damaged. |
| 10. Approval, handoff and rebuild | OBJECTION | LIVE — Losing the first completed receipt before WATCHER records the seal can make the backlog branch accept a draw that should go through graded release. |
| 11. Independence evidence | NEEDS EVIDENCE | — |
| 12. Other governing record | SUGGESTION | — |
| 13. R2 Finding 1 and activation order | SUGGESTION | — |

## Reasoning

### Q1 — Walk and terminal sessions

The four transition cases cover the possible first walk step. Keep the evening-ended rule. Its rationale follows the physical next-slot rule, and a cut can retain evidence without publishing the evidence row. Make the evening-only rows of §4.5 apply on the strength of their **preceding** accepted number. The generic skipped-number row currently also reads as holding the already-proved evening-only date if the gap is on the following date. Add a fixture where the walk reaches an evening-only date consecutively and then stops at the first slot of a later date. Also cover an entire date with neither session reported, bracketed by consecutive accepted numbers, and the unobserved tail separately. `REV8:713-775`, `pool_contract.py:194-216`.

### Q2 — Join report

The specified report supplies the evidence requested in R2 when populated. It traces keys, assigned numbers, both sources’ overlap and contradictions from the anchor through the join. Require the report to show the first failed or unresolved mapping, if any, even when the accepted prefix ends earlier. A good overlap verifies its own labels. The bridge below that overlap is an empirical source assumption that the first dry run must expose. The real join and verified anchor remain **UNAVAILABLE**. `REV8:654-672,687-707,1832`.

### Q3 — Adjudication

Raw-page retention repairs the R2 value-binding issue. The current equality test compares source, key and value, although both exceptions depend on numbering. A source can correct the draw number or session-label evidence while the three-digit value stays the same. Dismissing that changed evidence can hide a real continuity conflict, including one on the transition evening. The row-count threshold also cannot establish that the rest of a long page is unknown. Overlap with retained history is normal in this design. Keep raw-file digests in the local provenance records and avoid exposing an adjudication-specific raw-page digest in committed configuration or general reports. `REV8:611-639,660-661,695-707,763-775`.

**Design text I would accept.** “An adjudication identifies one owner-approved local evidence record. That record binds the exact retained page by hash and the parsed sighting by source, key, value and numbering or label evidence, including missing fields. Re-evaluate changed or ambiguous evidence and any new reporter. Apply an exception to the transition evening or an unplayed session only when §4 proves continuity without relying on the dismissed sighting. A historical release can establish the earlier decision for the unchanged sighting. Preserve the file hashes in the local step record.” Add changed-number and changed-label fixtures with an unchanged value, including after the first append.

### Q4 — Release boundary and readers

The old-key gap alone does not demonstrate an unseen result. It establishes that a key check cannot authenticate a hand-made correction. There is a separate normal-entry path. The shell sources the preload script and preloads the default histories before argument parsing. The preload can copy them locally and remotely. The off route’s later check compares the cached files to the then-current source files, which is a different assertion from comparing them to the approved bytes. The worker opens its histories by path in that route. The proposed check at argument parsing is therefore too late for the default transfers, and the off-route guard is a dependency of the same-bytes claim. A manual worker remains outside the proposed governed entry point. `REV8:843-846,938-949,1839-1841`, `run_step3_full_scoring.sh:139-147,174-181,207-220,538-545,676-685`, `ramdisk_preload.sh:192-208,228-236`, `full_scoring_worker.py:673-688,730-750`.

**Design text I would accept.** “Before any Step 3 history preload or dispatch side effect, validate the actual default or explicit histories used by the selected route and freeze their digests. Transfer only those bytes and verify the same digests at consumption on each worker, including local retry, with or without Step 2 apply. The Step 3 guard supplies any missing consumption check before that route is enabled on the real stream.” Exercise default and explicit entry points with a stubbed preload and dispatcher. A refusal must precede transfer, and a changed history after admission must fail against the admitted digest. Rig behavior is **UNAVAILABLE**.

### Q5 — Pre-release output

The fixed projection closes the direct value and rank fields. A single-value arm is allowed by the existing loop and Step 6 validators. A hit on that arm identifies the outcome through `membership_hit` or `GRADED_HIT` and the known pool. The same decision can be exposed through a one-arm aggregate, a streak change or the grade file, even if the direct flag is removed. I found no real-stream selection of a single-value arm in the searched docs and configs. REV8 already records the project’s file-hash disclosure and the hash requirement stands. `REV8:1139-1170,1172-1184,1847`, `agents/watcher_loop.py:713-728`, `prediction_generator.py:1842-1847`.

**Design text I would accept.** “Before publication, restricted grade records carry the full grade for the release check and authorized internal decisions. General diagnostics, status and child output expose settlement and administrative reasons only. Publish hit/miss and quantities or decisions that disclose it after the exact version is released.” Test a single-value arm with hit and miss, including aggregate and grade-file access boundaries, and preserve standard released and practice output.

### Q6 — Mixed fetches and fallback

The failed-run write list and the conservative carry-forward cutoff match landed intake behavior. A key omitted from the next successful read loses that inherited time. That is a limit on exposure provenance, already disclosed. With the real entry-close check on, this omission alone cannot count a post-close seal. The table still uses “planned `future`” to exempt coverage, while the surrounding text evaluates a slot at a page’s request time. A required request begun before entry close can fail after it, and a fallback requested afterwards can omit the now-due slot. A late optional or fallback sighting can also be removed from the voting set while remaining a known sighting. `REV8:1491-1498,1509-1556`, `pool_contract.py:634-673`.

**Design text I would accept.** “A planned future slot is provisional. Recompute whether it is due at the actual relevant request time, including the fallback’s own request time. For a due slot require a row with the original quorum and no dissent, or accepted draw-number proof of no session. A parseable valid sighting is part of successful-run known-time accounting even if its unit loses its vote. If required coverage fails, the intent stays open and the failed-run write whitelist applies.” Gate a plan that crosses entry close and a valid sighting from an optional unit that fails elsewhere.

### Q7 — Completed publication

The full hashes, retained manifest validation, exact changed-key sets and historical lineage allocation address R2. The ordinary K3 crash gate passed locally. The remaining problem is specific to the proposed root transaction. Rule 2 and the chain accept any completed `root`, and §9.4 puts the main root line before pointer movement without an ordering requirement for its completed phase. The pending-root gate also says its completion is sufficient. An old-key main root could therefore pass the reader and verifier after a crash at that boundary. That conflicts with the expected result of `G-RELEASED-IS-COMPLETED`. `REV8:828-835,1703-1710,1737-1745,1839,1842`, `scripts/stage_release.py:410-455`.

**Design text I would accept.** “For main placement, a root record before the pointer move is authorization and intent only. The current pointer grants access once it resolves to the exact approved root, and a matching durable completion then grants historical access. Recovery reconstructs that completion only from the matching intent and verified pointer. For beside placement, the durable authorized completion is the publication event.” Test both placements, including an old-key main root under a free name at every transaction cut.

### Q8 — Gates and mutants

The U7 gates and real-delay mutant answer R2’s main coverage questions in design. The branch map is a build deliverable. Mutant 23 still claims cases both validators refuse after stating that an outer-layer refusal cannot kill the mutant. A lower-level refusal can mask a missing shared predicate. Also specify that mutant 65 changes the **primary** halt to insertion. The intact contract already lists both keys. Add the new cases in this review to the same map and keep the existing late-added cases open until their mutations run. `REV8:1682-1688,1786,1895-1899,1909-1925,1953-1961`.

**Build-gate text I would accept.** “Use shared bad inputs to show parity. Credit removal of a publication predicate only when the fixture reaches that predicate, passes every unchanged predecessor check, and the mutation changes the expected verdict or artifact state. In the correction-plus-insertion fixture, changing the primary halt to insertion is the mutation. Both keys remain listed.” REV8 gate and mutant results are **UNAVAILABLE**.

### Q9 — Odd days, damage, fetch timing and order

**(a)** The normal, missed-fetch and single-session rows cover the intended cycle. Include the whole-date absence from Q1 explicitly in `TARGET_NOT_DRAWN`. Require an accepted sequence to prove the slot absent before finalizing it. An append with unchanged lineage carries on after grading each usable seal and recording the remainder. `REV8:1248-1287`, `agents/watcher_loop.py:1487-1509,1523-1534`.

**(b)** In the graded path REV8 calls out missing files and unmatched ledger receipts. The location rule still allows an old damaged line with no following good line to mark any later midday. An independently retained cycle reference can identify that line and its old target. Use that evidence first. Ledger append order alone proves ordering by line, and an assertion about target order needs an enforced invariant. The release-side proof should read ledger and receipts from one consistent snapshot, as the landed grader does, and the notice should be matched to the candidate, arm, key and damage evidence. `REV8:1172-1219,1851-1854`, `agents/watcher_loop.py:828-834,1457-1468`, `pool_contract.py:1389-1394,1421-1431`.

**Design text I would accept.** “Resolve a damaged record to its target and arm using independently verified references before applying a positional bound. Use target bounds only within a segment whose ordering is proved. If a line remains ambiguous, report that ambiguity for each target it could cover. Under the ledger lock, check for a valid seal or proof of no seal. Match each damage notice to the candidate, arm, key and damage evidence. Once that notice is durable, release the draw as not counted and continue.” Gate an older damaged line identified by a cycle reference with a later unsealed midday and no following receipted line. Keep the unknown-tail fixture separately.

**(c)** The window lowers the chance of a pre-draw failed request excluding an otherwise valid seal. Its trigger and reopen conditions match REV8’s stated scope. Make the test exercise a dry run queued concurrently with a successful stage, so window eligibility is checked before the actual request, and distinguish scheduled evening fetches from manually permitted reads after the next draw. The actual count loss is **UNAVAILABLE**. `REV8:1553-1561,1838`, `pool_contract.py:656-671`.

**(d)** Keep the four stages. Make row 15 explicit that the owner declares the counted start **before the corresponding seal**, and put the applicable Step 3 history guard with the route that relies on it. Verify the U4 output rules before network-enabled dry runs. Row 16 already incorporates P1–P7, including the owner’s counted-route decision and the frozen-input condition. `REV8:1294-1314,2133`, `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:757-770`.

### Q10 — Approval, first-seal handoff and positional bindings

**(a)** The candidate and stage-report digests prevent approval reuse for different bytes. Root placement is a separate decision for the same bytes. The approval checks in §8 name no action or placement, so the approval for release beside main could satisfy the listed checks for promotion to main. The owner explicitly requires a separate decision after the comparison. `REV8:1425-1447,1588-1596,1737-1745`, `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:125-132,155-157`.

**Design text I would accept.** “Bind root authorization to the exact candidate, stage report, source, approved change and placement. Promotion from beside to main requires a new owner record that names the completed comparison by digest and authorizes the main pointer move. A beside approval grants only beside placement.” Gate a main attempt with the same candidate and a valid beside approval.

**(b)** The shared lock orders intact writes and the late-seal check rules out sealing a past target. A separate failure remains. The ledger is fsynced before the receipt, and WATCHER writes the completed cycle later. A receipt lost in that interval can leave the same observable files as the explicitly permitted crash before the receipt. I reproduced the two file states with synthetic data. REV8 permits one of them to leave backlog open without requiring durable evidence distinguishing them. Backlog release can then bypass the grade and B133 notice. The fact that both processes take the lock cannot resolve lost evidence. `REV8:1323-1338,1340-1355,1815,1857`, `pool_contract.py:381-413,416-447`, `agents/watcher_loop.py:1457-1468`.

**Design text I would accept.** “Under the seal lock, retain durable stream-bound evidence of the first valid real receipt and use it as the permanent backlog cutoff for U3 and K4. If the surviving evidence cannot distinguish an interrupted first seal from a lost receipt, refuse the backlog and floor paths until reconciled. A proved incomplete first seal leaves backlog open. When the evidence proves that a seal closed the backlog, the damaged-seal path records the owner notice and releases as not counted.” Test receipt loss before cycle completion, an incomplete write, a late receipt, and restart between the two durability steps.

**(c)** The inspection ledger, derived gate and run-copy blocks, discovery boundary and draw-key mapping answer R2. The separate rebuild brief should explicitly regenerate positional Step 1 windows and the keyed lineage’s downstream histories, survivor scores and labels, as implied by “anything a run derived from positions”. Keep the baseline reservation and compare the same withheld keys against each arm’s `k/1000`. `REV8:1448-1470`, `docs/DAILY3_CONSUMER_CONTRACT_v1.md:177-194,198-213,420-426`, `docs/DATASET_PUBLICATION_SCHEMA_v1.md:107-115`.

### Q11 — Independence evidence

The fields are adequate for reporting coverage, upstream evidence and uncertainty for the owner. A source pair’s agreeing keys say how often it agreed. Upstream provenance is what informs independence, with unknown provenance visible in the report. The owner can decide after the four capped reports. The source reports, coverage and independence remain **UNAVAILABLE**. `REV8:654-672,1304,2143-2148`.

### Q12 — Other governing record

Finding 1 records the omitted safety notice and the explicit post-publication verifier requirement. The owner settled the twelve runner requirements by adopting §10. Their original text remains **UNAVAILABLE** and is no longer an acceptance dependency. `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER.md:272-279`, `REV8:1987-2014`, `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:209-210`.

### Q13 — R2 Finding 1 and activation order

The missing B129 and K-plan provisions are now cited and implemented in the proposed order. F2 is before real staging. The timer stages, WATCHER releases, and a draw arrival neither interrupts a run nor starts a search. Routine sealing uses Step 6. Keep that order and make the table amendments in Q9(d) and the activation check in Finding 1 explicit. `REV8:1037-1053,1106-1112,1272-1277,1289-1314`, `docs/TODO_CONSOLIDATED.md:339`, `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md:191-203`, `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:179-183,202-208`.

## Verification

Verified the requested SHA-256 values for REV7, REV8, the R2 exchange and the supplied Alpha evidence files. Ran the landed K3 `KE6` crash gate in the torch environment with a temporary work directory. It passed all three ordinary-release cuts, `1/1` selected gate. A separate temporary-file check called landed `append_sealed` with a synthetic record and injected a receipt-write failure in one case, then wrote and removed the receipt in another. The two cases left identical ledger bytes and no readable receipt entries. That verifies the file-state ambiguity, with no claim that the proposed backlog implementation already exhibits it. Other findings are from reading the design and the anchored code. REV8 implementation, real-source reports, real-loop results and hit-rate measurements are **UNAVAILABLE**. The boundary issues can change which draws enter the counted sample or which inputs a run uses. The direction and size of any hit-rate effect would require a properly gated walk-forward comparison on withheld draws.
