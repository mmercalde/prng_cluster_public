# X-RANDOM-CONTROL · R1 · Team Beta review · 2026-12-26

## Prior record

I repeated the five searches in the request at lines 5–13 across its catalog, rulings, proposals, chapters, audits, TODO, backlog, leads and exchange. Excluding the request itself, I got the same file counts (8, 7, 5, 0, 5). I also searched `docs/` and local `logs/e2e_session/OWNER_RULING_*.txt` for random controls, pools and baselines, and the review record for orphaned or late seals, permissions, missing coverage and damaged controls.

1. **ALREADY RECORDED — governing sources omitted from the search.** `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:7536–7560,7594–7600,7613,7628–7631` records the design, builder answers, pre-landing review and wording. These agree with the supplied excerpts. `docs/research/console/TFM_SCIENTIFIC_OBSERVATION_CONSOLE_PROPOSAL_v1_0.md:305–323` covers separation, baseline and sample counts. `docs/TODO_CONSOLIDATED.md:496,503,617` covers run identity, calibration and practice. The earlier grader exercise at `docs/exchange/to_beta/X-E2E-GRADER_R1_ALPHA_REVIEW_REQUEST_grader_first_form.md:102–104` is a separate control.
2. **ALREADY RECORDED.** `docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md:1366–1395` and `rec/console_words_order.md:5–24` specify the feature. I read `CLAUDE.md:68–102` for the learning loop. Startup retry, damaged lines, cumulative delay, mismatched sizes and the legend are in `rec/READ_l231a.md:13–23`. I distinguish the remaining failure cases below.
3. **NEW.** The retry probe can stop TFM, a surviving writer can seal late, and the comparison accepts unrelated TFM grades and loses coverage on control failure. **CHANGES A RULING** — none. I did not search remote hosts, private repositories, full history or all drafts.

## Scope and status

Before commit. Both checkouts were at `1238a39d5db6c6ab8c2480044326f48b0e9bce9f`. I read `pkg/closing_lines_l231a.diff` first, then reviewed only the applied `pkg/package_control_console.diff` (SHA-256 `c3ec324f0804049a060df0afdb0a70d4b9c6b536e188b1ddb78e08f783d76f26`). All 12 resulting file hashes, nine base prefixes and eight record hashes matched the request. Reverse application checked cleanly. Code anchors refer to the review clone. Record paths are relative to its `docs/drafts/random_control_beta_r1_20261226/`.

`git status --porcelain` at read time in the main checkout

```text
?? docs/exchange/to_beta/X-RANDOM-CONTROL_R1_ALPHA_REVIEW_REQUEST_random_control_pools_practice.md
```

In `/mnt/scratch/beta_copies/random-control-r1-20261226`

```text
 M observation_console/ingest/import_practice.py
 M observation_console/serve.py
 M observation_console/static/app.js
 M scripts/practice/run_practice_loop.py
 M tests/test_console_map_practice.py
 M tests/test_console_o2_practice.py
 M tests/test_practice_loop_item54.py
 M tests/test_practice_streams.py
 M watcher_policies.json
?? docs/drafts/random_control_beta_r1_20261226/
?? scripts/practice/random_control.py
?? tests/test_console_random_control.py
?? tests/test_practice_random_control.py
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1. Independence | OBJECTION | LIVE — An inaccessible control directory stopped the practice runner before its first release. |
| Q2. Seal timing and restart | OBJECTION | LIVE — A control child that outlived its coordinator wrote a first durable seal after the restarted run revealed the draw. |
| Q3. Comparison and coverage | OBJECTION | LIVE — The importer paired grades from different practice runs and hid TFM coverage when control startup failed. |
| Q4. Twenty seconds | NO OBJECTION | — |
| Q5. Three hangs | SUGGESTION | — |
| Q6. Console wording | NO OBJECTION | — |

## Reasons and reproductions

**Q1. Keep the seed check inside the observer's error handling.** In the one-draw stand-in fixture I created only the control directory with mode `000`. The child reported a permission error opening its seed lock. The parent then called `exists()` on the seed outside the protected call, returned 2 and wrote no release file. Restoring access and rerunning returned 0. The probe runs even when the helper returns early for mode off. Have the protected helper report a failed start and retry there once, without an unconditional filesystem check in the coordinator. Check the same inaccessible directory with practice on and off. See `scripts/practice/run_practice_loop.py:547–561,713–718,748–752` and `scripts/practice/random_control.py:58–68`.

The ordinary on/off, child failure and timeout comparisons passed with six releases and a simulated retrain (`tests/test_practice_random_control.py:49–107`). I found no path to a real draw through the supported runner. The workspace and stream checks are at `scripts/practice/run_practice_loop.py:328–346`, `scripts/practice/random_control.py:118–127` and `agents/watcher_loop.py:412–420`. The rejection cases are at `tests/test_practice_random_control.py:250–275`.

**Q2. The late receipt is real. The grader excluded it.** The runner checks TFM's seal, calls the control and then stages the draw (`scripts/practice/run_practice_loop.py:625–639`). Its claim closes on exec and the child receives no claim descriptor (`:92–106,554–556,704`). The child checks known outcomes and intake intents before preparing the records. The append lock protects only the control ledger (`scripts/practice/random_control.py:77–104`, `pool_contract.py:457–489`). Intake uses a different lock (`scripts/stage_release.py:934–949`, `pool_contract.py:847–862`).

I paused a separate control process immediately before the real append, exited its fixture coordinator, then restarted with a 1 ms timeout to force the replacement call to give up. The restart finished with no control seal. I resumed the old child. The known time was `19:43:19.830545Z` and the first receipt was `19:43:23.510178Z`. Regrading returned `ERROR_NOT_FROZEN` (`pool_contract.py:1300–1308,1326–1334`). The short timeout forced the ordering. I did not measure how often it occurs at 20 seconds.

In a second, simulated overlap where the retry succeeded, the late duplicate had identical numbers and was `SUPERSEDED` (`pool_contract.py:1538–1543`). Ordinary retries also preserved the ordering and seed (`scripts/practice/random_control.py:39–44,58–68,90–100`, `tests/test_practice_random_control.py:110–147,209–223`). I found no changed selection or counted late hit. Tie the sealing child's lifetime to its coordinator so an abandoned writer cannot finish after takeover. Exercise both retry outcomes. A second unlocked check alone leaves a race.

**Q3. Verify the TFM partner and preserve coverage separately.** With intact inputs the three ordering cases passed. The 300 pool showed 7 TFM hits, 4 control hits and 3.60 expected over 12 paired draws, with 13 TFM predictions over 14 played (`tests/test_console_random_control.py:57–67,102–111`). Changing one matched distinct count from 300 to 260 on both sides gave 3.56 expected and 29.7%, as intended (`observation_console/ingest/import_practice.py:335–344,385–392`).

I reproduced three gaps in temporary copies.

- **Experiment mismatch.** I kept the on-run marker, control seed, seals and grades, then substituted only the off-run TFM grade file from the six-draw fixture. Matching `beside_record_sha256` links fell from 18 to zero. `pools()` still showed six pairs at each size. The control seal stores the TFM partner (`scripts/practice/random_control.py:93–99`), but the importer checks only membership in a set of control hashes, then intersects date and session within each size (`observation_console/ingest/import_practice.py:374–392,398–415`). Match each control grade to its own experiment-bound seal, check the target and arm, and require the stored partner to equal the TFM grade's record hash. The existing grader supplies it (`pool_contract.py:1157–1169`). The current console fixture omits that link (`tests/test_console_random_control.py:34–49`).
- **Coverage without controls.** With practice enabled and the control folder absent, the page named the failed start but displayed zero coverage lines. The 13 of 14 TFM figure was lost. The import exits before computing coverage and the page returns before displaying it (`observation_console/ingest/import_practice.py:368–382,414–417`, `observation_console/static/app.js:3865–3875`). Compute played and TFM counts from TFM independently and show them even when the control is unavailable. Keep missing controls explicitly unrecorded.
- **Damaged seal with an existing grade.** Replacing one existing 300 seal with a torn line while retaining its grade blanked all three sizes and reported another experiment. The closing test prepends junk and leaves every referenced seal intact (`tests/test_console_random_control.py:89–95`). Skipping malformed JSON works, but the unmatched grade still rejects the entire comparison (`observation_console/ingest/import_practice.py:106–112,375–379,414–417`). Exclude and explain the unverified pair. Preserve the 11 remaining pairs for 300 and all 12 for each other size. A genuinely foreign set must still contribute no pairs.

**Q4. Keep 20 seconds as a configurable per-call ceiling.** The setting is per invocation (`watcher_policies.json:224–228`, `scripts/practice/run_practice_loop.py:554–561,638–639,682–685`). Two timeouts per draw cost 40 seconds, or 200 minutes for 300 draws plus startup. A failed seal with no receipt must stay unrecorded after reveal. A grade timeout can recover from an existing seal at the next start or grade (`scripts/practice/random_control.py:108–127`). Describe that as a grading delay until reconciled. The seven-minute normal estimate is Alpha's (`rec/READ_l231a.md:31`), unmeasured here.

**Q5. Yes, as an optional change.** Stop new attempts for the rest of that practice run after three consecutive timeouts of the same action. Count seal and grade separately so a quick “nothing sealed” grade cannot reset repeated seal timeouts. Reset on success of that action. Issue one summary naming the action and first skipped draw, preserve existing seals and grades, and keep TFM running. This is advice, with no added landing condition.

**Q6. Keep “reference rate”.** The explanation above the table defines the denominator and handles short pools. The requested exploratory sentence, calibration wording, interval qualification and alignment warning appear in the practice views (`observation_console/static/app.js:3878–3887,3896–3906,3930,4011–4012,4130`, `observation_console/serve.py:904–914,944`). The short-pool chart and table test passed (`tests/test_console_o2_practice.py:366–377`). The grey miss label followed by “(orange)” remains the recorded NIT 4 (`rec/READ_l231a.md:23`, `observation_console/static/app.js:6,199–204,215–218`).

## Checks and limits

I ran the six named files below serially in a temporary copy retaining `.git`, using the activated torch environment, both halt variables unset and the request's pytest flags. The additional probes used only made-up fixtures and stand-ins (`tests/test_practice_loop_item54.py:1600–1637,1646–1664`). No real step, draw, live file or remote host was used.

| File under `tests/` | Result |
|---|---|
| `test_practice_random_control.py` | 23 passed |
| `test_console_random_control.py` | 6 passed |
| `test_console_o2_practice.py` | 21 passed |
| `test_console_map_practice.py` | 13 passed |
| `test_console_attribution_view.py` | 16 passed, 1 UNAVAILABLE |
| `test_practice_streams.py` | 33 passed |

The HTTP route test failed at socket creation with `PermissionError: [Errno 1]` before it could make a request (`tests/test_console_attribution_view.py:198–207`, `observation_console/serve.py:1107–1108`). I did not run the other suites, Alpha's 95 cuts or the 60,000-draw study. The broader pre-landing tests remain as listed in the request at line 49. This review measures no predictive edge.

## Other findings

1. The omitted governing sources are recorded first under Prior record. No additional out-of-scope defect found.
