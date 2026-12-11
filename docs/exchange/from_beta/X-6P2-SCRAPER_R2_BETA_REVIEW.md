## Prior record

**X-6P2-SCRAPER · R2 · Team Beta · 2026-12-10 PST**

Design review of REV7 at `3f1d2748a0747296f07635f5e5be679921f1149b` (main) and the worktree below. REV7 sha256 `ee8a21adf69735d449d5907630f5f7ed9391e6e9d1c13088076c677901eea25e`. Michael decides.

**Finding 1 — ALREADY RECORDED governing material missing or incomplete in the request.** Add master-list row B129 and its 07:54–07:57 owner ruling to the item 6/6-P3 handoff. WATCHER grades the new draw first, preserves an in-flight run and starts a new search under its own regime rules. The 18:28 ruling assigns the release to WATCHER and preserves those earlier constraints. A timer tick or release event therefore cannot be wired as an unconditional pipeline restart. Also carry the full activation wording from the K plan §5 item 4: it lists the pointer-snapshot fix before any real draw goes through K3. REV7 puts it before the first release, which leaves a staging interval. Resolve that order explicitly before real staging. The K plan was cited for writer ownership only. `docs/TODO_CONSOLIDATED.md:337`, `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:22-25,178-183`, `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md:191-203`, REV7:1069-1071,1339-1343,1441.

- **Searches run.** Searched the catalog, backlog, TODO, Chapter 13 audit, agreements, proposals, Beta rulings and exchange for 6-P2, stage/release, known-time, timer/runner, seal receipts, reader inventory, root/lineage, 1992 and inspected ranges. Read the applicable sections of the frozen publication schema, REV4, R1, K3/K4, item 6 and the named owner rulings. Checked the base diff, worktree status and hashes. Traced resolver, direct-reader, verifier, intake, grader, release and reservation call sites in tracked code.
- **ALREADY RECORDED.** R1 Findings 2 and 3 remain pre-activation work. The frozen schema, the owner’s midday-only first form and later B131 work, the 18:28 candidate/WATCHER assignments, and the B132 comparison and separate pointer decision govern. The intake fallback behavior was previously recorded. Its multi-key effect here is measured below. The runner’s twelve original requirements remain **UNAVAILABLE** under REV7 §10 and §14 item 10.
- **NEW.** The design gaps and synthetic results below. **CHANGES A RULING.** None proposed. The lone U-sub-source policy relaxes REV4 and is already disclosed by Alpha.
- **Not searched.** Live pointers, datasets, ledgers, services, rigs, staging data, marked files, upstream sites, private backups or chat-only records. No draw values after the specified cutoff were opened or printed.

`git status --porcelain` at first read

```text
?? docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV7.md
?? docs/drafts/scraper_6p2/CHECK_s183b_REV7_20261210.md
?? docs/drafts/scraper_6p2/PROBE_s180e_synthetic_20261210.txt
?? docs/drafts/scraper_6p2/PROBE_s183b_synthetic_20261210.txt
?? docs/drafts/scraper_6p2/READY_s180e_REV7_20261210.md
?? docs/drafts/scraper_6p2/READY_s186a_REV7_fixes_20261210.md
?? docs/drafts/scraper_6p2/READY_s195b_R2_20261210.md
?? docs/drafts/scraper_6p2/READY_s202a_owner_answers_20261210.md
?? docs/drafts/scraper_6p2/READY_s213a.md
?? docs/drafts/scraper_6p2/READY_s215a.md
?? docs/exchange/to_beta/X-6P2-SCRAPER_R2_ALPHA_REVIEW_REQUEST_rev7.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| 1. Publishable prefix and transition | OBJECTION | LIVE — At the ordinary evening fetch, the terminal cut and single-session rule can give different answers about a midday-only tail. |
| 2. Anchor and numbering overlap | NEEDS EVIDENCE | — |
| 3. Collision and adjudication | OBJECTION | LIVE — An ordinary re-fetch can return changed evidence for a previously dismissed interior row while the adjudication still matches by key and source. |
| 4. Route A and readers | OBJECTION | LIVE — A person-made historical root copied to a free filename can enter a TFM reader before its release, and a repository Step 0 probe still reads an explicit file directly. |
| 5. Output redaction | OBJECTION | LIVE — A counted hit before release puts its outcome into persisted Chapter 13 diagnostics even if the two surfaces named in §5.4.5 are redacted. |
| 6. Fetch plan and politeness | OBJECTION | LIVE — A required page can fail while a fallback leaves a disputed or unverified part of its interval with no coverage proof. |
| 7. Chain and roots | OBJECTION | LIVE — A crash before pointer replacement leaves a durable release intent that an unqualified release-record lookup can mistake for a completed release. |
| 8. Gates and mutants | OBJECTION | LIVE — The counted route can accept a seal made after the draw and before the first fetch until the owner-required cutoff is built and tested. |
| 9. Landed grading and intake | OBJECTION | LIVE — After a valid midday-only release, the landed sealer still requires the absent evening as its next target. |
| 10. Catch-up and rebuild | OBJECTION | LIVE — A backlog candidate can survive an owner delay and reach the first-seal handoff with no defined retirement or reapproval path. |
| 11. Independence evidence | NEEDS EVIDENCE | — |
| 12. Governing record | SUGGESTION | — |

## Reasoning

### Q1 — Publishable prefix and transition

The walk closes R1’s interior hole when the numbering is verified and a later observed number exposes the gap. A fully unobserved tail supplies no such evidence. §4.4 drops a terminal midday unconditionally while §4.5 allows a midday-only date with a later numbered neighbour. Specify whether the later draw is coverage evidence even when it is not in the publishable prefix, and require proof of the absent session before keeping the single record. Define explicitly what a terminal evening proves from its preceding number. An accepted later `n+1`, an evening sighting and total absence do not exhaust the transition. `n+1` can be reported but disputed, unnumbered, duplicated or mapped to a different key by two sources. The safe disposition is to hold unless the accepted draw and verified mapping prove the continuation. A valid sighting of the transition evening still takes the insertion branch even on a numbering conflict, subject to the earlier correction/coverage precedence. **Design change**, then fixtures for both terminal sessions and a reported-but-unresolved `n+1`. REV7:423,433-455,511-559,1073-1094.

### Q2 — Anchor and numbering overlap

The physical anchor answers R1 and matches the landed helper’s midday-before-evening ordering. The one-date O/lotteryextreme overlap is a useful check at the join. It establishes agreement on those labelled keys. REV7 itself records that lotteryextreme can misfile rows, so evidence that the numbering stays coherent from the older anchor through the overlap is pending. Build the rule and test a successful handoff, both labelled sessions, a disagreement on either session, and a key assigned two numbers across the join. The capped dry run across O’s depth limit should report the bridge as keys and numbers, with any contradictions held. Routine source behavior and the actual anchor are **UNAVAILABLE**. REV7:425-426,485-509,1190-1194. `pool_contract.py:194-202`.

### Q3 — Collision and adjudication

Correction before insertion before the prefix cut is sound. Add the explicit correction-plus-insertion case and distinguish a published-key mismatch supported by an eligible vote from a lone U mismatch. The phrase “a published-key mismatch” in the new-key U-split row can otherwise promote a lone U mismatch into a halt. A source’s self-conflict should first take that unit’s required/optional/fallback disposition, with coverage recalculated before deciding any append. Binding an adjudication to key and source alone suppresses changed evidence from that same source. Bind it to the exact dismissed sighting by digest and scope, reopen on a different sighting or an additional unadjudicated reporter, and keep published-key corrections outside this exemption. **Design change** for the adjudication and precedence. Listing an isolated U mismatch is a defensible noise tradeoff if the first-release decision reads the candidate-bound key list and count before approval, including the case where N and O are silent. The recorded observation is a possible correction. A later independent report or owner adjudication settles it. REV7:417-455,1037-1041,1073-1097,1180-1183.

### Q4 — Route A and readers

Route A closes R1’s explicit optimizer case if the check runs on the resolved payload in all three resolver branches, including an alias resolved through an alternate pointer. The current explicit-path branches return that file directly. The reader table misses `trse_entropy_probe.py --file` and the direct Step 3 worker’s history arguments. The former opens an arbitrary file and produces regime analysis. Audit the worker handoff by identity, with a separate case for command-line invocation, so a genuine downstream Step 1 artifact still works. The inventory should include loader wrappers, `Path.read_*` and entry points that take directories or pointers. `miner/dataset_authority.py:510-518,532-581`, `window_optimizer.py:2354`, `trse_entropy_probe.py:52-64,405,426`, `full_scoring_worker.py:206-214,566,588,613-616`.

Post-frontier content barring plus fail-closed key parsing covers a renamed file with future keys. But rule 2 keys off the name, so an old-key correction root copied to an ordinary name passes by design. A matching root line helps only for the version-form path. **Design change** to identify pending roots by dataset digest and admit governed production inputs only with release or derived-input provenance. For a keyless history, verify the recorded output digest and the Step 1 run’s released input identity. Apply each check to the exact bytes or immutable identity the consumer uses. Bind the practice exception to the configured practice workspace and stream, and the other-game exception to its listed digest. Gate the copied historical root, a copied candidate, an unrelated sibling pointer, and valid released and derived inputs. REV7:597-642,678-691,1203,1228-1230.

### Q5 — Output redaction

R1 misstated quiet mode. On synthetic files, the default verifier returned failure with the marker twice, through V6 and M6. The same invocation with `--quiet` returned failure with zero markers. The final failure summary prints only the check id and description. The default branch formats detail, including other malformed manifest fields. A short string can itself be a draw token, so type and length checks on endpoints are insufficient. Log only validated keys or fixed error codes, and scrub every tainted verifier detail, parser exception and transport path covered by §5.3. `scripts/verify_dataset_publication.py:83-91,115-121,135-168,214-233,266-279`.

The ordinary sealed hit path has another direct output. I verified that the validation function returns the outcome in `actual_value` and again in `hit_values`. The diagnostics object carries that block into the current, previous and archived files. **Design change** for U5 to project a sealed pre-release output with approved grade fields before persistence. Exercise both a hit and a miss, serialized and child-process output, and every malformed-field path. A fingerprint derived only from a known key, a pool count and an outcome is enumerable over the 1,000 outcomes. The revised fingerprint and gate should cover that route too. REV7:693-709,821-834,1206,1227. `chapter_13_diagnostics.py:384-443,925-935,1028-1042,1083-1094,1130-1160`.

### Q6 — Fetch plan and politeness

Required/optional/unsupported/future is a useful split. “Two votes per accepted key” can pass vacuously where the fallback leaves a disputed key or a hole. A fallback must prove the same source interval and session coverage with a non-circular completeness check, then apply the original quorum and no-dissent rules. An unsupported range is a planned absence, so test the actual failing-required path separately from planned O depth limits. A future slot planned empty differs from a page that returns a not-yet-drawn row. Decide which request timestamp is used when a run spans a cutoff. For mixed good and failed pages, reconcile §7’s write whitelist with §7.1’s mandatory intent and known lines. Keep the safety metadata for trustworthy keys already seen, leave unresolved exposure evidence durable, and forbid candidate, raw or quarantine output on the failed-run path. **Design change** for the decision table. REV7:461-463,972-1015.

**Build gates** should cover no retry on ordinary 4xx, one robots read per host and a disallowed path, failed certificate validation, GET only until the narrowly approved POST, and zero network calls while caps or timeout are missing. Count all actual requests, including retries and permitted redirects, against the limits. Run the boundary cases with a fake clock and injected transport. REV7:1213,1248-1250,1470-1495.

### Q7 — Chain and roots

Retaining the exact manifest bytes supplies the evidence missing in R1 for a recorded chain. It is sufficient for that limited claim if U5 rehashes those bytes, checks every required field against the matching record and retained dataset, and follows each full predecessor digest to a verified bootstrap or root. For a direct-link check with no authenticated predecessor declaration, report digest and prefix as observed and the predecessor’s lineage as **UNAVAILABLE**. The predecessor’s row file carries no lineage metadata. REV7:1105-1116,1123-1165. `docs/DATASET_PUBLICATION_SCHEMA_v1.md:74-83,93-111`.

**Design change** for transaction phases and roots. K3 persists `releasing`, replaces the pointer, then appends `released`. Use a completed release for historical membership, with recovery for the exact current pointer after a crash between those last two operations. An intent left before the pointer move grants no reader permission. For a person-made root bind the completed entry to exact root and source digests, the source’s release membership, the retained verified manifest and the applicable owner authorization. Apply the approved change by key and use the key-only counts as evidence summaries. Equal counts alone allow a correction to the wrong historical row. Allocate the next lineage number at creation under the shared lock, and validate that historical allocation as of the entry. Otherwise adding L003 invalidates a previously authorized L002 if “highest in the record” is evaluated today. Gate bootstrap, two roots, wrong ruling/source/delta, and interruptions on both sides of pointer replacement. REV7:603-605,685-688,1105-1113,1130-1165. `scripts/stage_release.py:410-455`.

### Q8 — Gates and mutants

The required seal-before-draw switch has neither a unit nor a gate. **Design change** to assign it and require its enabled state before the counted route. **Build gates** should include seals immediately before, equal to and after configured entry close, the same case in both local clock offsets, and a pre-fetch late seal. Mutate the comparison and the counted-path enable check. Add the named cases in Q1–Q7 and Q9–Q10 to the matrix before the associated unit is certified. The delay has an inherited mutant, K3 MS11. It still needs coverage on the real branch. REV7:836-846,1051-1068,1198-1234. `tests/test_stage_release_k3.py:120`.

Three examples where naming a gate leaves work: mutant 35 tests how `role` is supplied, while no listed mutant tests recognition of a copied candidate; mutant 23 drops a stricter predicate which a lower-level reject fixture can mask independently of the stricter-only checks; and mutant 43 needs an actual failed required unit with a successful fallback. Require a per-branch gate-to-mutant map with an executed mutation site and the expected refusal and artifact state. Check every stricter predicate separately. Build execution and mutant results are **UNAVAILABLE**. REV7:1117-1121,1200,1229,1246-1263,1267,1284-1289.

### Q9 — Landed grading and intake

**(a)** On ordinary whole dates, agreed. The Step 6 sealer demands the schedule slot immediately after its physical history, and the live grader demands the actual successor in the grading history. The owner counts midday only for this form. The allowed single-session dates need an explicit real-loop disposition: an evening-only date has no midday to grade; a released midday-only date makes today’s sealer ask for that date’s evening. The same issue arises when a fetch batches several dates. Grade any usable pre-existing midday seal against the candidate and record other eligible midday keys without one as uncounted. Specify how WATCHER resumes at the next valid midday without fabricating a seal or stalling on a disappeared slot. Current WATCHER also checks the stored endpoint before comparing the physical due key. Both checks need a real-mode contract. **Design change** in item 6, then an end-to-end gate. REV7:537-547,755-784,823-831. `prediction_generator.py:1907-1917`, `pool_contract.py:205-216,776-790,1062-1066`, `agents/watcher_loop.py:1492-1509,1519-1534`.

**(b)** `ERROR_MISSING` is suitable for an unsealed new key if it records an uncounted result, is bound to the exact candidate and declared arm, and is idempotent. For an excluded evening it is administrative only and must stay out of the counted sample, miss streak and trigger inputs. A malformed or unreadable ledger or mismatched grade is a different condition and cannot be used as proof that no seal exists. Exercise two sessions with no seal, a midday hit plus the evening administrative row, and record tampering/restart. The landed release matches candidate version and digest but accepts any matching grade state. Document which states are terminal for a real release, including how a retryable grading error is handled. REV7:821-831,1085-1089. `scripts/stage_release.py:375-398`, `chapter_13_diagnostics.py:240-249,251-274`.

**(c)** Every outcome-bearing fetch, including a network-enabled dry run, is an intake. The plan-only invocation has nothing to timestamp as known. K3 applies the minimum of all open intent times to every key supplied by the next successful read. I reproduced one failed intake followed by two synthetic midday keys: both inherited the earlier time. The inherited cutoff can affect multiple keys. How many seals it excludes depends on which targets already have durable seals, and this probe measured the cutoff assignment only. The direction is conservative for eligibility. Keep it as an explicit availability cost, or design bounded intent coverage with crash evidence before narrowing it. REV7:1003-1015,1476-1480. `pool_contract.py:614-631,656-673,1092-1115`.

**(d)** Before 6-P2 opens real data, require U0, redaction, durable real intake and staging, the K4 floor for catch-up, safe retained-artifact paths and the activation order in Finding 1. Before real graded release, require the stream-bound two-pointer WATCHER path and the owner’s first-release decision, plus fail-closed restart behavior. Before counting, require the cutoff switch, the declared counted start, and item 6 P1–P7, including the recorded frozen-bytes condition for Steps 5/6 and the seal. The stop-on-pointer-gap behavior is a landed replay rule. Test the real mode with multiple new keys, an interrupted release, a run already in flight, and a caught-up release that leaves tomorrow’s midday sealable. REV7:741-753,848-864,1062-1071,1360-1378,1427-1431. `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:757-770`, `docs/TODO_CONSOLIDATED.md:119-125,337`.

### Q10 — Catch-up and rebuild

**(a)** The stated content bounds are sound for an append. Apply them again at release to the exact candidate and current authority, including orphan adoption. For L002 verify the owner-authorized transition and the later append in the same immutable root. The once-only first approval should bind the reviewed candidate digest and run report, including the listed U mismatches. A later stage after a refused or delayed decision must get its own authorization. REV7:388-404,848-895,1025-1041,1085-1089.

**(b)** A first durable real receipt is a reasonable permanent closure event if closure and backlog release are serialized and a pending backlog candidate cannot straddle it. K3’s release and Step 6’s seal use different locks. A stale backlog candidate can survive an owner delay, while K3 refuses a second stage until the pending candidate is resolved. Checking “past” on K4’s date alone does not prove it is before the actual first target. **Design change** to share a handoff boundary: bind the backlog end and floor to an explicit physical target, finish or retire a pending candidate before enabling real sealing, verify a usable next seal target from the released history, and fail closed on an uncertain receipt or floor state. Gate a floor ending at a partial date, a stale candidate across a missed date, and a race or crash at first receipt. REV7:850-864,1025-1032,1225-1226. `scripts/stage_release.py:288-292,425-433`, `pool_contract.py:381-413,548-567`, `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md:159`.

**(c)** Add the seeded and accumulated inspected ranges, along with the gate’s derived grade and control blocks, to the re-bind table. The inspected ledger is seeded once: editing config after the ledger exists leaves old indices in place. Bind the two reservations and their inspected history by dataset and matched draw key before comparison, preserve the current lineage’s existing reservation, and regenerate derived artifacts under the rebuilt identity. Define which extra training history is intentionally available to the rebuilt arm and score both on the same unseen target keys against their corresponding `k/1000` baselines. The owner’s post-comparison pointer decision stands. REV7:919-968. `configs/walk_forward_gate.json:74-76`, `agents/walk_forward_gate.py:1355-1383`, `scripts/diagnostics/e2e_build_run_copy.py:489-518,606`.

### Q11 — Independence evidence

The four capped dry-run scenarios and the owner’s review before first publication are the right place for empirical source evidence. A pre-build source result is unnecessary for fixture-based development. Put the source provenance fields and the success/hold reporting in the build; agreement counts alone cannot establish independence. The invocation without configured caps and timeout remains plan-only under the owner’s ruling. Read the four reports and their upstream evidence before publication. Source independence, current coverage and the transition outcome are **UNAVAILABLE** today. REV7:467-479,1434-1440,1476-1480.

### Q12 — Governing record

Finding 1 gives the missing B129 handoff constraint and the incomplete K-plan activation reference. The runner filename and timer split are decided. Equivalence to the twelve requirements stays open until their text is available or Michael decides that §10 replaces them. REV7:1295-1320,1434-1441. `docs/TEAM_ALPHA_APPEND_ONLY_SIMPLIFICATION.md:115-124`.

## Verification

Verified the request and REV7 against the initial worktree and matched the supplied synthetic reports and R1 review by hash. Read the supplied probes as Alpha’s measurements. Independently ran a synthetic verifier CLI test in default and quiet modes, a Chapter 13 result-field check, and an intake recovery check against a temporary log with two synthetic targets. Used the repository’s torch environment. No existing full suite, pipeline, fleet, live site, service or real ledger was run. REV7 implementation, the real loop and production acceptance results are **UNAVAILABLE**.
