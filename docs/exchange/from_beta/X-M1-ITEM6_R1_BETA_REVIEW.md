# X-M1-ITEM6 · R1 · Beta before-commit review · 2026-12-24

## Prior record

**Finding 1 — NEW omission in the request.** The December 21 owner rulings and the 10b changes govern the source decision at release. Alpha listed REV9 but missed the amendments. `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF) at 3897–3919, 4015–4021 and 4097–4100 replaces the old disagreement veto and specifies when a slot may be skipped. The 10b crosswalk at 19–20, 28, 43, 48 and 76–77 retains the release check of the bound source decision. **The package checks the report's identity and append list but never checks that decision** (`scripts/stage_release.py:544–559,1167–1179`, Q1). READY limit 2 treats the superseded veto as unfinished work. B206 concerns moving notice writers (`docs/TODO_CONSOLIDATED.md:525`).

I used `~/tfm_worktrees/u4-beta-r1-20261223/docs/drafts/u4_scraper_beta_r1_20261223/rev10b/CHANGES.md`, SHA-256 `8ecf107b83cc1bc6484b225ab385e1b492aaae98bd6b96b3abb0277fdf843a77`, matching the U4 R1 request at 211. RF:6501 gives precedence to 10b for U4. Its line 43 is truncated, but lines 48 and 77 explicitly cover release and U3. REV9 below is the supplied copy matching C25 (`docs/TODO_CONSOLIDATED.md:581`).

- **Searches run.** Repeated the nine request searches with `git grep -lE` over the named paths at `8b4c015`. Counts matched, three then eight zeros. Also searched the rulings, proposals, chapter audits, TODO, exchange, drafts, owner rulings and supplied records for calendar skips, source decisions, approvals, binding, pointer temporaries, damaged records, lock order, withdrawal and KX0. Checked `CLAUDE.md:43–78` and the v1.4a handoff at 24–32.
- **ALREADY RECORDED.** B139, B206, B222, B226, B230 and B232 (`docs/TODO_CONSOLIDATED.md:458,525,535,543,546,549`), X-ITEM6 R1:73–77, X-M1-ITEM17 R1:89–90,101, l094a G2/G4–G6, l103a G1/G2/G5/G6 and READY:46 on Python bindings. **NEW** evidence below distinguishes a missing decision, a damaged closed line and loss during the grade-lock wait. **CHANGES A RULING** — none proposed.
- **Not searched.** Other hosts, backups, private repositories, live streams, original pages or ledgers. Full REV10 and omitted cell endings were **UNAVAILABLE**.

## Snapshot

Both checkouts were at `cbe9799d3a51be7a298faf45ee37637747223e10`. Item 17 was already landed. All nine before/after SHA-256 pairs and all eight applicable record hashes matched the request. The two conditional item 17 records were absent as expected. The clone's `git diff --abbrev=9` matched `i6/package_l100a.diff` byte for byte by SHA-256, `4132d598fb1fe544457c55425306197e5f047d5ca5678d598b4947766af9fd3a`. Request SHA-256 was `42327e6433c6066a9b73e25c6b5ff2ef79e4189873c8a6ad7942f127d0acc6f4`.

`git status --porcelain` in the main checkout at read time

```text
?? docs/exchange/to_beta/X-M1-ITEM6_R1_ALPHA_REVIEW_REQUEST_real_stage_release.md
```

In `~/tfm_worktrees/i6-beta-r1-s806a-20261224`

```text
 M daily3_scraper.py
 M scripts/stage_release.py
 M tests/scraper_u4_mutants.py
 M tests/test_dataset_release.py
 M tests/test_owner_notice_b209.py
 M tests/test_scraper_u4.py
 M tests/test_stage_release_u3.py
 M utils/owner_notice.py
 M utils/scraper_guards.py
?? docs/drafts/m1_item6_beta_r1_20261224/
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Bounds and source decision | OBJECTION | LIVE — The supported release path published a candidate whose own bound report said an appended key was still waiting. |
| Q2 · First approval | OBJECTION | LIVE — The first release accepted a file outside the designated approval area that held only three identifiers and no owner statement. |
| Q3 · Damaged completion | NO OBJECTION | — |
| Q4 · Cleanup and crash table | SUGGESTION | — |
| Q5 · Status retry | SUGGESTION | — |
| Q6 · Config absent and practice | SUGGESTION | — |
| Q7a · Lost report | SUGGESTION | — |
| Q7b · Item 18 lock interval | OBJECTION | THEORETICAL — The proposed interval ends before the pointer move and item 18 is not wired here. |

**Two LIVE objections concern the release checks exercised by the package.** Neither demonstrates a real publication on VM101. The config is absent in both checkouts. I found no reason to add a separate authority service, commit an approval to git, or build items 16, 18 and 24 in this change. Michael decides.

## Reasons

Code references are in the review clone unless marked base. S is `scripts/stage_release.py`, U is `daily3_scraper.py`, P is `pool_contract.py`, R is `utils/dataset_release.py` and T is `tests/test_stage_release_u3.py`.

### Q1

S:520–541 checks prefix, ordering, date bounds and the final physical session. S:544–559,895–906,949–962,1167–1179 checks report path, digest, schema, run and appended keys. T:431–437,615–623 actually succeeds with only schema, run and append. U4 already records the decisions, sources, requests and skipped slots (`utils/scraper_evidence.py:267–296`).

I used U4's synthetic pages and changed one decision **before binding** at the handoff (U:634–642,677–683). I left the key in `append`, marked it `OFFICIAL_NOT_YET` with no sources and added it to `waiting`. With the matching report digest and a matching approval containing the owner's statement in the designated directory, stage and release succeeded and current equalled candidate. This was an injected inconsistency. I did not see ordinary U4 generate it. Separately, from January 1 with a January 5 test clock, January 3 alone and January 6 alone each staged and released. January 2 was then refused in both streams.

Use the same bound report at stage, orphan adoption and release. Check each added key has one consistent accepted decision under the current source rules. Account for each intervening physical slot from the released frontier through the last addition by an append or a documented `never_drawn` skip. Include the inherited midday-to-evening boundary. Preserve official-only acceptance and eligible backup agreement (`utils/draw_source_decide.py:642–676,688–725,781–805`). No stored draw needs another site comparison.

**Do not use the date of `known_utc` as the cutoff.** It can be an older adopted intent (P:809–826), and a date alone misses a premature evening. Keep the schedule comparison against the relevant request time (`utils/draw_source_decide.py:497–509`, 10b:76). Reject unsupported future rows using that evidence. Test a valid later fetch with an older adopted intent as the positive control.

### Q2

REV9:2069–2071,2451–2460 calls for a separate file containing the owner's words under `data/dataset_staging/approvals/` until release. RF:3919 preserves the first yes. S:1188–1222 binds the correct three identifiers and file digest, but the successful fixture at T:457–464 contains no words and uses the parent directory. Moving that same file outside the stream also returned 0 and moved current.

Keep the digest checks. Require the approval record to carry the affirmative decision and reside as an isolated regular file in that directory. Reuse S:363–373. Refusing files writable by others is reasonable hygiene. Neither permissions nor git establishes who acted under the same account. Committing the staged identity would conflict with the location rule. Keep the owner's actual yes as the human step. Include a negative control for identifiers alone and a positive one for the complete local record.

### Q3

Keep REV9:2451–2453's definition. A lost release record requires the owner's yes again. The reserved digest and count check at S:1199–1201 is a separate guard. Do not infer prior authorization merely because current has advanced.

**Narrow READY:99.** I replaced the sole completion with a malformed newline-terminated line. After the next stage, graded release returned 2 and an approved retry returned 2. With damage *before* staging, repair appended a completion and graded release returned 0, yet `release_status` still returned `unknown`. S:683–693,919,1118–1133 skips bad JSON and appends evidence. R:490–515,592–598,752–755 rejects the surviving bad line. A missing end with a surviving intent is recoverable. A corrupt closed line still needs reconciliation. Report that distinction instead of calling both healed.

### Q4

The two package writers serialize on the stage lock (S:900–903,1257–1261, P:393–406). A live cooperating stage cannot be in the link interval during cleanup. S:382–411,482–488 proves two names for one inode at inspection time. The number proves no ownership. A nonparticipant can replace the name before unlink, or create the exact alias on an orphan. The unlink then removes that directory entry. I found no such competing writer. This is theoretical. A second stat narrows the interval but cannot prove ownership. Retain l103a's exception for a pointed-to version refused before cleanup (S:457,895,1150–1154).

Add both pointer temporaries to READY:83–93. I interrupted S:657–666 just before replacement at S:783 and S:1326. Each left a complete, single-link `.daily3_{candidate,current}.json.<pid>.part` beside the unchanged or absent pointer. Status returned 0. A different-PID retry succeeded and left the temporary behind. An earlier interruption can leave partial bytes. The release case already has an intent. Neither file is the two-name version case at S:642–654. Keep these residues covered by B139.

### Q5

Exit 3 can mean retry, but **status alone cannot recover**. Four consecutive reads after a simulated link/unlink interruption returned 3 with identical files. A release found the lock free, cleared the orphan alias and returned 0. With a damaged current pointer the same reads returned 3, release returned 2, and status still returned 3. S:573–576 skips the pointers. S:1146–1155 probes the lock **only if parts exist**. Otherwise it can block at S:1257.

Keep status read-only. Distinguish actual contention from residue using the existing lock probe (S:491–503), check the pointers when idle, and surface a refusal if damaged. An idle residue needs the next authorized stage or release. Item 16 should not poll status as its sole action or infer permission to release from exit 3. The Step 6 abstention rule is local to its seal evidence (`agents/watcher_loop.py:2059–2065`).

### Q6

**Qualify “off” by caller.** Normal CLI and file-loaded paths refuse without the config (S:122–127,219–228,883,1364–1369). Base S:301–306 refused every bound write. A saved Python binding with settings now skips both file checks (S:1157–1159,1351–1369). T:1360–1364 explicitly expects release after removal. I also saw that binding clear a leftover while the ordinary release returned 2. READY:46 records the exception. I found no production caller supplying it. Restrict injected bindings to status if file removal is meant to disable every route, or state this exception explicitly before wiring a caller.

Other observable differences include `stage_code` with a supplied stager and a callback that now assumes its caller holds the lock (U:643,677–690,782–783, `utils/scraper_guards.py:468–492`). The three named changes have different reach.

- U:608–623 refreshes the scraper's published rows after fetch. It can change a dry run or end it on a read failure. It does not change practice grading.
- The 30-second wait is in the v2 writer (`utils/owner_notice.py:1520–1551`). The scraper retries owed notices (`tests/test_scraper_u4.py:2507–2521`). Grader and release still call P:587–599,2086–2091 and S:1289–1293, using the blocking lock at P:393–406. READY limit 9 should mention this additional notice wait.
- Practice repair changes for **any** line with a kind or without a recognized phase (base S:717–722, package S:797–799,1127–1133,1269–1276). Ordinary kindless practice records retain their behavior. No change to a grade was observed.

### Q7a

A documented manual response suffices while off. I found no separate pre-stage automation requirement for lost reports. U:593–599 stops before fetch. With a missing report I got release refusal, direct same-row `NO_CHANGE` and different-row `CANDIDATE_NOT_RELEASED` (S:912–917,1172–1179). In scratch, setting aside the pointer and restaging identical rows reused the version but changed the report digest. The old approval failed and a fresh one worked.

Do not present this as unconditional recovery. Preserve the evidence and check for a standing intent first. REV9:1939–1944 requires finishing or recovering an existing release before withdrawal and retaining the waiting candidate if a replacement fails. Source availability can change. Withdrawal belongs before first release under REV9:1711, not as a new condition on the first stage.

### Q7b

**Hold through the pointer move.** REV9:1761,1945–1947 explicitly requires it. Classify under the ledger lock after the grade lock and config check at S:1282–1284. Maintain stage → grade → ledger order (P:1804–1806,1904–1907). Take the same ledger lock even before the first ledger file exists (P:393–401,461–486). Keep it independently of the stack closed at S:1325 through S:1326 and its directory sync at S:665–666. Otherwise the first receipt can land between intent and publication. Exercise both orders around that move when item 18 lands. Preserve the owner's distinct uncertain-record outcomes (REV9:1750–1761,1796–1818).

## Additional finding

**2. NEW — The grade-lock wait can outlive the evidence just checked.** Using the lock hook pattern at T:1294–1306, I removed the report in one case and changed the approval bytes in another as the grade lock was acquired. Both first releases returned 0, moved current and wrote `released`, as did the unchanged control. S:1266–1268 checks both before the wait. S:1282–1285 rechecks only the config, and S:1303 checks the pointer. This qualifies correction 3 in the request. It requires a separate change during the wait. I found no ordinary writer doing it. Move the final evidence checks after the wait when addressing Q1/Q2. This does not guarantee immutability against a concurrent writer after the final read.

## Verification

I activated `~/venvs/torch` and ran only in temporary trees with synthetic data. After adding the omitted service-text fixtures to my scratch copy, pytest passed **421 tests and 657 subtests** across U3, U4, dataset release, B209, release status and K3. K3 produced 13 return-value warnings. Its standalone runner passed **13/13 gates**. **ALREADY RECORDED** — default KX0 failed on both base and package even with history. Its `2eb65de` module lacks `key_grade_lines` (`tests/test_stage_release_k3.py:70,210–217,1085–1089`, `chapter_13_diagnostics.py:297`, `docs/drafts/b179_gemini_r1_20261223/READY_B179.md:92`). KX0 against `cbe9799` passed separately.

All 15 independent probe cases reproduced the outcomes described above, including the unwanted successes. `git diff --check` was clean in the clone. I read the two attack records and READY selectively. I did not rerun their full race, kill, mutation or 76-call matrices. Live integration and hit rate were outside this review.
