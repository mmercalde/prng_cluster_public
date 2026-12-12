# TFM session handoff 2026-12-10, addendum 20 (LIVE; adds to addenda 7-19)

19:02 PST. Main `3f1d274` + the three unlanded scraper exchange files. **Michael asked (18:54) to be reminded to run `python3 scripts/owner_land.py --exchange X-6P2-SCRAPER` when s209a finishes and no `scripts_coordinator.py` test process is running.** s209a was still running at 18:55.

## s217a done and read (verification of Beta R2 on REV7), board state `read`
Report: worktree `20261210-184418-s217a/docs/drafts/scraper_6p2/VERIFY_BETA_R2_s217a.md` (+ `probe_s217a_synthetic.py`, `PROBE_s217a_synthetic_20261210.txt`, sections P1-P9). The lead read the whole report.

| Q | Beta | Verdict | Needs |
|---|---|---|---|
| Finding 1 | missing record | CONFIRMED | cite B129; owner Q1 |
| 1 | LIVE | PARTLY: rules give one answer, text does not say so; real gap N5 | wording, fixtures |
| 2 | needs evidence | CONFIRMED | wording, four fixtures |
| 3 | LIVE | CONFIRMED; Beta's digest fix would leak (1,000 guesses) -> record sha256 of the retained raw page instead | small design change |
| 4 | LIVE | CONFIRMED on readers (more readers found: generate_ml_jobs.py:859, meta_prediction_optimizer.py:637, reinforcement_engine.py:1136, prng_classifier.py:947 and others); PARTLY on copied root | pending-root line by digest; derived-history rule |
| 5 | LIVE | CONFIRMED, reproduced, wider: `actual_value` written on misses too; `best_rank`/`near_hit_values` point at the value (N4) | fixed field list before release |
| 6 | LIVE | PARTLY: texts conflict; nothing wrong is published | wording, gates |
| 7 | LIVE | CONFIRMED, crash case reproduced; lineage rule as written refuses its own root | "released" = completed line; lineage check at creation |
| 8 | LIVE | CONFIRMED, already recorded (owner 10:57 ruling: switch ON before first counted draw) | build the unit, in the grader |
| 9 | LIVE | CONFIRMED a, b, d; PARTLY c (cost near zero in first form) | odd-day contract; owner Q2 |
| 10 | LIVE | CONFIRMED b, c; PARTLY a | four cheap rules instead of a shared lock |
| 11 | needs evidence | CONFIRMED, same as REV7 | one line |
| 12 | suggestion | CONFIRMED | owner Q3 |

New, named by neither Beta nor REV7:
- N1: REV7:806-808 counts Steps 1-6 every day; owner ruling 2026-11-30 (`OWNER_RULING_item6_questions_20261130.txt:2`) makes the routine day Step 6 only. Wording fix in REV8, no decision.
- N2: the new release check would refuse the WATCHER loop's own pinned history files (`agents/watcher_loop.py:1099-1114`, by reading). Admit by digest. The shared history builder (s209a) is a third writer.
- N3: a check inside the Step 3 worker would run on rigs with no release record -> put it in the launching script on VM101.
- N5: one wrong source row labelled 2026-02-26 evening halts every run for good; REV7:455 bars the owner from resolving it.
- **Landed code (probe P6): with a damaged ledger line or lost receipts file the grader writes ERROR_MISSING and K3 releases; a retryable ERROR_SEAL_UNPROVEN alone lets a release through (`stage_release.py:385-394`). Effect on hit rate: a draw that had a valid pool could drop out of the count unnoticed. NEEDS A MASTER-LIST ROW at next staging.**

## Three owner decisions sent to Michael 19:02 (one batch)
1. Pointer-read fix before the first real staging (K plan order) or only before first release (REV7)? Lead: before staging.
2. In real use, after a missed or single-draw day, may the WATCHER loop continue by itself (grade sealed pools, record the rest as not counted, seal the next midday)? Lead: yes when lineage and predecessor are right; a lineage change still stops. Note his 11-30 ruling "version gap -> stop and record in v1" was for the replay version.
3. Accept REV7 section 10 in place of the twelve lost runner requirements? Lead: yes.

## After his answers
REV8 documents agent (one pass: all of the above, s217a's "carry into the next draft" list, N1-N5, Beta Finding 1), then a check agent on REV8, then R3 (LAST round), telling Michael first.

## Running
s209a (history builder + Step 3 guard), s212a (attack 5 B123), s214a (B94 winner-copy fix), s216a (B109 fix round 5).
