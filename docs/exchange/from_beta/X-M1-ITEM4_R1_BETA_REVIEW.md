# X-M1-ITEM4 R1 — Team Beta review before commit

2026-12-25 PST · Advisory to Michael · Main and review clone HEAD `ee19d3888f84f1a6612525ec9f5d80366f5a7302`. I reviewed the applied **second form**, `pkg/package_l152a_on_i6.diff`. Line numbers below refer to that clone unless marked otherwise.

## Prior record

**Finding 1 — NEW omission, ALREADY RECORDED requirements.** The request missed the delegated decisions in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF) at RF:5383–5389. Item 3 requires replacing every draw, reporting how many values were replaced without printing them, naming the fixtures as synthetic and carrying the script hash. Item 11 requires a plan showing the actual cap, timeout and polite delays before real reads. Both affect this package. The governing `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:103,155` carries item 3 forward and reserves real reads to Michael. See also `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:220,240`, RF:3945 on the delayed source, RF:2521 on raw pages and RF:7188–7201 on backup deferral.

- **Searches run.** Repeated the request's 12 term groups with `git grep -lE` at HEAD over its catalog, rulings, proposals, chapters, audits, TODO, backlog, leads and exchange paths. Counts in order were 14, 0, 10, 5, 27, 1, 0, 14, 6, 5, 6, 0 on this later base. Also searched docs and owner rulings for fixture masking, first reads, withholding, redirects, gaps across runs, backoff, raw holds and backups. Checked `CLAUDE.md:68–100`, the cited decisions, prior reviews and the supplied READY, attack and dry-run records.
- **ALREADY RECORDED.** `docs/TODO_CONSOLIDATED.md:417,478,548,556–558,563,566,603`, `docs/exchange/DEFERRED.md:65,71–72,80`, X-U4-SCRAPER R1:36–39, X-FETCH-TRANSPORT R2:38–42 and R3:54, X-M1-ITEM6 R1:42–43. The old redirect error, full address display, damaged JSON numbers and all-failed exit 0 are statuses (`att/ATTACK_l150a.md:32–46,86–87,94`, `att/READY_l133a.md:98–102`). Item 6 has since landed at `0d4f19c`.
- **NEW.** The specific fixture, plan, timing and excluded-source results below. **CHANGES A RULING** — none proposed.
- **Not searched.** Real pages, logs, draws, datasets, pools, live state, backup installation, other machines or private archives. The original READ_PLAN and reverse-order item 6 patch were **UNAVAILABLE** in the supplied records.

## State at first read

Main `git status --porcelain`

```text
?? docs/exchange/to_beta/X-M1-ITEM4_R1_ALPHA_REVIEW_REQUEST_scraper_connection.md
```

Review clone `/home/michael/tfm_inbox/vm/lead_20261224/beta_copies/i4-beta-r1-20261224`, `git status --porcelain`

```text
 M configs/scraper_6p2.json
 M daily3_scraper.py
 M tests/scraper_u4_mutants.py
 M tests/test_scraper_u4.py
 M utils/scraper_config.py
?? docs/drafts/m1_item4_beta_r1_20261224/
?? scripts/scraper_mask_saved_pages.py
?? tests/test_scraper_mask_saved_pages.py
?? tests/test_scraper_transport_adapter.py
?? utils/scraper_transport_adapter.py
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Forwarded page identity | NO OBJECTION | — |
| Q2 · Date and session | NO OBJECTION | — |
| Q3 · Values and masking | OBJECTION | LIVE — The script certifies recoverable content as masked and prints the original query-bearing filename even when it renames the copy. |
| Q4 · Politeness and repeated runs | OBJECTION | LIVE — Two ordinary dry runs can break a site's crawl delay, and the preview omits the settings required before first contact. |
| Q5 · Item 6 refit on this base | NO OBJECTION | — |

**Q1.** Keep the adapter check. RF:4277–4278 governs which requests may be sent and counted. It gives no permission to attribute the answer to another source. The transport returns the terminal pair and dispatch time, checks listed hops and detects loops (`utils/scraper_fetch_transport.py:1353–1373,1613–1640,1745–1753,1764–1783`). The adapter requires equality of both fields and drops the mismatched body. Failure time comes from the last send during this call, or the clock if there was none (`utils/scraper_transport_adapter.py:48–60`).

I reproduced listed `/x` → `/x/` and identical paths across hosts. Both gave `REDIRECTED_TO_OTHER_PAGE`, no body and the final dispatch time. A robots redirect to a same-host listed page gave `ROBOTS_UNREADABLE`. A robots redirect to another host's listed page consumed that response as robots input. Only the subsequent original page body reached the caller (`utils/scraper_fetch_transport.py:1665–1682`). **A destination can still be contacted when omitted from this run.** That is a send issue under Q4.

**Q2.** I found no date or session reassignment in the connection. Duplicate address pairs are refused (`utils/scraper_config.py:237–244`). A failed fetch has no sightings. Success passes the planned session to the reader and copies the row key into the sighting (`utils/scraper_sources.py:165–175,262–291`). U2 checks date coverage and request time, and binding selects the winning value for that key (`daily3_scraper.py:621–625`, `utils/draw_source_decide.py:166–168,493–509`, `utils/scraper_evidence.py:90–104`).

Case E passed with two refusals and no staged rows. I repeated it with only the redirects removed, keeping the official 403 and substituted reader. All four expected keys **and values** reached the stand-in stager. Keep that paired control with case E (`tests/test_scraper_transport_adapter.py:348–361`, `tests/test_scraper_u4.py:54–56`). E covers the reported regression. An unchanged URL serving mislabeled content remains a reader assumption. A session supplied solely by configuration cannot authenticate the body.

**Q3.** Three distinctions matter.

1. **A recoverable value beyond the stated length limit.** My entire synthetic `page.json` was `{"data": "ZHJhdzogNzMx"}`. The command returned 0, printed `page.json  24  24  masked` and wrote the same bytes. Standard base64 decoding of that 12-letter field gave `draw: 731`. The length check selects the field, then the capitalization heuristic lets it through (`scripts/scraper_mask_saved_pages.py:49–51,87–92,133–140`). The earlier broad warning is at `att/READY_l133a.md:93–95`. The new under-12 qualification at `pkg/READY_l152a.md:82–85` is unsound. I have no evidence about November content.
2. **Output and provenance.** My synthetic `x?draw=731` became `page_02` while stdout still printed the original. The submitted test explicitly expects that display (`tests/test_scraper_mask_saved_pages.py:252–263`). I also reproduced N4 with `--addresses`. The script prints sizes, no replacement count, and writes neither synthetic labeling nor a script hash (`scripts/scraper_mask_saved_pages.py:173–205`). Use only synthetic identifiers in output, omit value-bearing URL components, include the count and script digest, and refuse uncertain payloads or retain only verified layout fields. A person inspecting a copy cannot be the safeguard against seeing its contents.
3. **Ordinary intake.** I saw five request fields, eight synthetic known keys and five marked raw files. The request log admits configured paths and robots paths verbatim. It carries no response body. Use value-free configured URLs. Unknown numeric setting names become `?`, and adapter refusals carry codes (`utils/scraper_config.py:39–42,109–115`, `utils/scraper_transport_adapter.py:62–79`, `utils/scraper_evidence.py:208–225`). Known lines carry keys and timing. Notices reference private records. Raw, quarantine and disagreement files can contain values (`pool_contract.py:815–826`, `daily3_scraper.py:369–382,544–547,610–612,633–641`, `utils/scraper_evidence.py:171–181,198–205`). Raw pages start a hold even on a dry run. Git ignores staging and predictions (`.gitignore:199–201`). No external copy was demonstrated. Backup enforcement is **UNAVAILABLE** here and remains separate under B139.

**Q4.** Within a run the adapter passes the limits and agent text through. The transport serializes, charges every send and uses the configured header (`utils/scraper_transport_adapter.py:23–39`, `utils/scraper_fetch_transport.py:667–671,1353–1364,1379–1415,1457–1465,1724–1730`). The 27/9 estimate in `pkg/DRY_RUN_PAGE.md:14,29–31` assumes the illustrated split and no extra hops. Caps still stop sends. I measured four gaps in the handover.

- **Repeated commands.** With the normal five-page fixture, one-second replies and an official `Crawl-delay: 60`, the official page ended at +62 s. The next dry run sent that host's robots request at +89 s, **27 s later**. With run cap 1, consecutive robots requests had zero end-to-start gap. The shared lock serializes runs, but each opens empty timing state (`daily3_scraper.py:564–576`, `utils/scraper_fetch_transport.py:1343–1350,1395–1407,1702–1711`). Carry outstanding host deadlines across invocations under the existing lock, including applicable Retry-After. Keep caps per run.
- **Retry floor.** With start and ceiling both 5 and two 503s, I measured waits of 5 and 5 seconds. The committed ceiling of 60 gives 5 and 10. Reject settings that shorten the ruled second wait when two retries are enabled (RF:4277,4355, `configs/scraper_6p2.json:13–19`, `utils/scraper_config.py:29–32,205–210`, `utils/scraper_fetch_transport.py:1713–1715`).
- **Excluded targets.** A synthetic NET → EXT redirect sent both EXT robots and page requests with `--withhold lotteryextreme`, and again in a separate run before the 24-hour wait. EXT was respectively reported withheld and absent. The adapter discarded the body after contact. The transport gets all configured pairs before planning (`utils/scraper_config.py:76–79`, `daily3_scraper.py:448–459,564,604–610,744–745`, `utils/scraper_sources.py:225–236`). Retain early configuration validation and restrict actual destinations to this run's eligible pairs, including robots hosts (RF:3945).
- **First-read plan and consent.** With only `user_agent` unset in the fixture, I got five addresses, no requests and no numeric limits. Show the effective caps, timeout and delays in that existing preview (`daily3_scraper.py:557–564,583–590`). Item 10 landed at `53e23ae`. RF:5389 also requires the landed components, named sources, pre-read report and hour notice. Michael retains first-read authority. RF:4352,4455 places the robots yes at real contact. I found no separate per-run robots vote. Cover repeated reads in the authorized run scope. A yes limited to one run covers only that run.

**Q5.** The actual base already includes item 6. The default command preserves `own`, installs the adapter, and selects the bound real stager only for stage mode (`daily3_scraper.py:758–789`). The joined test passed with nine fake sends, both real classes and the expected synthetic candidate keys (`tests/test_scraper_transport_adapter.py:256–275`). The committed nulls still prevent contact (`configs/scraper_6p2.json:20–31`). The first form alone retains the missing-stager stop (`pkg/package_l152a.diff:48–67`). Applying both original patches unchanged is unsupported. Reverse-order byte equivalence is **UNAVAILABLE** without `package_i6_on_l152a.diff` (`pkg/READY_l152a.md:47–56`). That order is unnecessary on this base.

## Verification

Matched all eight record SHA-256s, the six applicable file hashes and three before/after blob pairs against the request. The applied diff passed `git apply --reverse --check` and `git diff --check`. Activated `~/venvs/torch` and ran the three submitted suites separately under temporary storage, with bytecode disabled, socket traps retained and a Python socket audit guard. Adapter **30/30**, masking **23/23**, U4 **162/162**. Additional observations above used synthetic inputs, the submitted fake sender and clock (`tests/test_scraper_transport_adapter.py:41–91`) and temporary roots. No site, live data, pipeline, worker or backup was accessed. I did not rerun mutation, fleet or landing proofs.
