# X-M1-SEAL-ON · R1 · Team Beta before-commit review · 2026-12-28 PST

## Prior record

**1. ALREADY RECORDED — Governing documents missing from the request's list.** `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:66,94` limits the cutoff to live grading in the existing machinery. In `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, lines 8478–8490, 8501 and 8515 require the same validity rules by hand and automatically, preserve synthetic practice and cover unreadable settings. Lines 8588 and 8592 order the switch on at creation and independent inspection. They do not start real operation. The file-hash ruling at `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt:9–14` applies to setup as well as grading.

I searched the owner rulings, Four-Track documents, catalog, Beta rulings, proposals, chapter audits, TODO, backlog, leads, policy reference and exchange for the switch, seal time, `create --real`, stream settings, `samefile`, marker faults, linked configs and hashes. I checked the learning loop in `CLAUDE.md:68–99`, the earlier requests and reviews, the package, callers, writers, s961a's report and the last delta. I did not search other hosts, private repositories or live stream folders.

- **ALREADY RECORDED** — `docs/TODO_CONSOLIDATED.md:652` (B238), `docs/exchange/DEFERRED.md:82–85`, X-M1-ITEM52 R3 review lines 48–70,78 and R3 request lines 30–36. The earlier invalid-path, marker-open and exemption-digest cases pass here. Missing policy means off, and existing final grades stand.
- **NEW** — A fault verifying either declared directory changes a normal replay's final grade with the shipped settings. I also found a write through a linked configuration directory and a setup record gap. No change of ruling proposed.

## Package and positions

Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`, verified staged tree `37f1093777a139cd0e41a4e1cf9bc76bfeb55037`. Both the supplied diff and the review clone's staged binary diff hash to `c872a0bfd5671fa46f7ac3d92efb382fba95cce6729208e6aa690138c6b7827d`. Code lines below refer to that tree. Main was `e305c197e6c327e9b94ceee000cb3a4b35711680`. Its `git status --porcelain` at first read was

```text
?? docs/exchange/to_beta/X-M1-SEAL-ON_R1_ALPHA_REVIEW_REQUEST_switch_on_with_its_route.md
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Route to real grading | NO OBJECTION | — |
| Q2 · Copy and other readers | OBJECTION | THEORETICAL — A linked configs directory redirects a write outside the stream, and I found no normal setup that creates that link. |
| Q3 · Replay, practice and real streams | OBJECTION | LIVE — One transient directory lookup error in a standard replay with the shipped files writes a wrong final refusal that a healthy retry cannot correct. |
| Q4 · Reuse, performance and autonomy | SUGGESTION | — |

## Q3 · The marker can be read and still lose its effect

**This is the one LIVE objection.** I used replay `create` with the fixture's Git and resolver substitutes (`tests/test_loop_real_mode.py:52–81`). The generated marker passed `load_workspace`. I used its ordinary `loop_pub` and `loop_ledger` paths, unchanged package policy and schedule, no links and no hand-edited marker (`scripts/make_loop_workspace.py:75–82,370–390`, `agents/watcher_loop.py:325–350`). I adapted the synthetic K3 fixture at `tests/test_stage_release_k3.py:254–263,275–295,443–451`. On January 11, 2000 the scheduled time was 21:00 UTC, the seal 21:00:01, knowledge 22:00 and publication 23:00 (`configs/scraper_6p2.json:3`).

I called `load_sealed_grading` with all new draws, then retried due-only without a fault. Each row started fresh. I failed exactly one `os.stat` with EIO at the indicated point.

| First look | First result | Healthy retry | New grades on retry |
|---|---|---|---|
| Healthy | GRADED_HIT | GRADED_HIT | 0 |
| Marker lookup | Raised, no grade bytes | GRADED_HIT | 1 |
| Workspace lookup inside `samefile` | ERROR_NOT_FROZEN | ERROR_NOT_FROZEN | 0 |
| Ledger directory lookup inside `samefile` | ERROR_NOT_FROZEN | ERROR_NOT_FROZEN | 0 |

Both wrong grade files stayed byte-identical. I also reproduced both faults in both caller orders with a constructed replay declaration. The failed look recorded the policy. The healthy retry recorded the marker while returning the prior refusal.

`chapter_13_diagnostics.py:283–296` propagates marker read errors but catches **every** `OSError` from the identity checks. The replay then falls through to its own enabled policy at lines 311–327,417–425. The result is final under `pool_contract.py:147–148,1713–1719,2282–2283,2381`. R3's proposed use of `samefile` fixed the invalid paths. My suggestion there to retain the broad exception handler missed this consequence once replay ships with the switch on.

**Smallest correction.** Keep missing and non-directory path components ineligible for exemption. Propagate indeterminate identity checks such as EIO or permission failure through the existing storage error path before grading. Never exempt on error. Extend KE12's existing open-fault check (`tests/test_stage_release_k3.py:1414–1445`) to each directory lookup. Expect no append, then one normal replay grade on retry.

Healthy nested practice and replay matched the base after KE12's normalization except for the marker digest (`tests/test_stage_release_k3.py:1397–1412`, `scripts/practice/run_practice_loop.py:277–288`). The reported real-stream stop on an unreadable marker at either search location remains. I found no new exemption in a standard real layout.

## Q1 · Where on takes effect

The loop passes the ledger through the orchestrator. Both manual programs and preview reach the same decision before grading (`agents/watcher_loop.py:1519–1528`, `chapter_13_orchestrator.py:209–222,502–506`, `chapter_13_diagnostics.py:417–425,1403–1410,1485–1489`). In all three as-created tests the seal at equality was excluded and the earlier one carried its draw time (`tests/test_loop_real_cycle.py:678–746`). The ordinary checkout uses its own files. A separate root gets the clone's files at creation (`scripts/make_loop_workspace.py:197–209,224–249,356–369`).

**Yes, there is a silent off case outside fresh provisioning.** Neither an older workspace nor manual grading installs missing settings. I simulated an unprovisioned stream by removing only the fixture's stream policy. Workspace loading and `require_real_binding` succeeded (`agents/watcher_loop.py:357–374,407–420`). In separate grading probes, absent file and absent block each counted the late hit in both modes. Supplying the policy later left those grades final. A fresh enabled control refused. The same-source shortcut also skips comparison entirely, so a missing working-copy policy can pass setup even with an enabled clone (`scripts/make_loop_workspace.py:229–231`, `tests/test_create_real_stream_settings_s950a.py:97–110`).

This is the documented off rule (`watcher_policies.json:237–244`, `chapter_13_diagnostics.py:314–327`). I found no existing authorized real workspace requiring migration. Real mode ships off and the reviewed tree lacks `configs/real_stream.json`. Q1 covers the ordered fresh creation from an intact checkout. It gives no assurance of backfill or continuous synchronization.

## Q2 · Publication, containment and readers

Both comparisons precede writing. Each final name is installed by a hard link after file sync (`scripts/make_loop_workspace.py:233–249,356–369`, `scripts/stage_release.py:764–776`). I saw no partial final file or overwrite. **The pair is not atomic.** EIO on the second link left the complete schedule alone, returned 2 and published no workspace. Retry succeeded with both files identical to the source. The unconditional “a refusal writes nothing” at `scripts/make_loop_workspace.py:7` needs this exception.

I pointed the fixture's `root/configs` at a sibling directory with no schedule. Creation returned 0 and wrote `scraper_6p2.json` in that sibling. The root itself was an ordinary directory. The root check at `scripts/stage_release.py:241–254` does not confine descendants. Reuse the path check at `scripts/stage_release.py:402–412` before scheduling writes and report the affected path. This needs no new writer.

I found no other automatic consumer switching to the stream policy. Real mode reads the workspace policy and children run there (`agents/watcher_loop.py:369–374,3147–3149`). The scraper, release and loop already read the stream schedule (`daily3_scraper.py:801–803`, `scripts/stage_release.py:601–604`, `agents/watcher_loop.py:2826–2833`). Manual diagnostics **started in the stream directory** can also read the whole copy for flags and recommendations through the relative default. The relevant shipped thresholds match the fallbacks (`chapter_13_diagnostics.py:60,1234–1258,1277–1291,1351–1357,1510,1579–1591`, `watcher_policies.json:21–40,71–76`).

## Q4 · Limit the comparison to what grading uses

I would accept an existing policy with the same strictly validated `grade_draw_time.mode`, leave its bytes alone and keep copying the whole file when absent. Reuse the strict read at `chapter_13_diagnostics.py:299–327` so a duplicate, unreadable, missing or different required setting cannot satisfy an enabled clone. Keep the full scraper comparison because other programs use it. Changing only `loop_real_mode` in my fixture produced `STREAM_SETTINGS_DIFFER`. This costs a manual intervention on recreation only. I found no new per-cycle wait, duplicated cutoff or separate configuration mechanism (`chapter_13_diagnostics.py:330–348`, `pool_contract.py:1702–1719`).

## Additional finding

**2. NEW — Successful setup does not record the two settings hashes.** The mismatch message hashes both byte strings, but the successful marker records the binding and provisioning hashes without the settings it compared or installed (`scripts/make_loop_workspace.py:204–209,235–247,370–390`). A later grade records what it read then (`chapter_13_diagnostics.py:573–576`). Include the two path and digest pairs from the bytes already in hand in the existing setup record. No runtime pin or new gate is needed.

## Evidence boundary

I ran from an isolated copy under `/tmp` with the torch environment active, both halt variables removed for every test and probe, and synthetic files only. The ten creation tests and nine selected cycle tests passed (169 deselected, four warnings). KE10, KE11 and KE12 each passed separately. I verified the two baseline modules against the base Git blobs. The cycle fixture uses a stand-in WATCHER (`tests/test_loop_real_cycle.py:40–54,64–85`).

I verified all 39 supplied log hashes. I did not rerun the wider suites. Alpha's earlier full K3 and base both report the same missing `key_grade_lines` control failure (`s950_seal/logs/k3.log:20,28` and `k3_base.log:17,25`). No real operation or hit-rate measurement was performed.
