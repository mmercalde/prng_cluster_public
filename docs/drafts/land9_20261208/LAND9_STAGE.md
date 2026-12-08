## Prior record
- Searches: `diff` of `docs/TODO_CONSOLIDATED.md` at `6b7f2c3` against todoJ's, s139b's and main `50222bb` (three-way merge, one adjacent-line conflict at the scraper row, both sides kept); `/bin/grep -n 'G-DEFAULT-OBJ\|k_folds\|final_fit_settings\|calibrat\|Reds measured'` and row-prefix greps for B10, B106, B107, B110-B117 on the to-do; `docs/drafts/todo_recount_20261207/STATUS_A.md` and `APPLY_REPORT.md` for the columns B106/B107 were counted in; the three 2026-12-08 ruling files and `TODO_ROWS_PENDING_20261208.md` in `logs/e2e_session/`, read whole.
- Found: Land 8 rows (§0 Step 0-6, §0 Step 1 package docs, B106, B107) saying "this commit"; Observation Console rows B110-B115; B10; B116 (run06r2c Step 5); R-22 row; "Reds measured 2026-12-07" (does not hold G-DEFAULT-OBJ).
- Labels: B118-B121 `NEW`; every note `ALREADY RECORDED` (the ruling file it cites); B115 Q1 wording `CHANGES A RULING` wording only, on the owner's own 09:00 words.
- Not searched: the host, ser8 archives, the private repository, project files not in the repository.

Task s149a, documents only, base `50222bb` (`git log -1` checked). Nothing committed, pushed or launched.

## Files (16) — sha256, source
| Path | sha256 | Source |
|---|---|---|
| docs/TODO_CONSOLIDATED.md | `6c270807e7e5…221c` | main `50222bb` (`b1fca2d3…`) edited here |
| docs/drafts/land9_20261208/STEP5_RERUN_RESULT.md | `50326447e9d7…f560` | written here |
| docs/drafts/land9_20261208/LAND9_STAGE.md | (this file) | written here |
| docs/drafts/run3_v1/RUN3_RUNBOOK_20261208.md | `722aa2df9c58…63b4` | s147b |
| docs/drafts/run3_v1/S147B_REPORT.md | `0d6ebad64b51…86a4` | s147b |
| docs/drafts/run3_ready_20261208/RUN3_READINESS.md | `2d4525efbedf…5007` | s146b |
| docs/drafts/step5_rerun_20261208/compare_step5.py | `758d7d08aeb3…619a` | s143a |
| docs/drafts/step5_rerun_20261208/S143A_PREP_20261208.md | `7c90b039ad5b…e031` | s143a |
| docs/drafts/step5_rerun_20261208/run_step5_rerun.sh | `88d7ce0cd9e1…55ad` | lead-patched, `~/tfm_inbox/step5_rerun_20261208/` (= the run log's script hash) |
| docs/drafts/step5_replicates_20261208/run_step5_replicates.sh | `b0f0cc097d4f…ac78` | s147a |
| docs/drafts/step5_replicates_20261208/S147A_PREP.md | `9ca711a28bc1…762d` | s147a |
| docs/drafts/step5_replicates_20261208/summarize_replicates.py | `103a6bafb8b8…30a1` | s147a |
| docs/drafts/cleanup_b46_20261208/B46_CLEANUP_LIST_20261208.md | `64ad19e7acdd…d79f` | s139c |
| docs/drafts/todo_recount_20261207/TODOJ_PARKED_20261208.md | `4c39c8037113…ab8f` | todoJ |
| docs/drafts/scraper_6p2/S139B_REPORT_20261208.md | `3383afb10b5f…9e92` | s139b |
| docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV6.md | `54d8802f0367…25ae` | s139b |
Copies checked with `cmp` against source. Left out: s139b's `docs/exchange/to_beta/X-6P2-SCRAPER_R2_ALPHA_REVIEW_REQUEST_rev6.md` (waits for REV7).
Privacy check (grep for keys, tokens, client id/secret, IPs other than 192.168/127, URLs, domains, `/home/`, `/Users/`, `/root/`, then the hits read): no keys, tokens, secrets or public addresses of ours. Found: `/home/michael/...` TFM paths (run folders `run06r2c_*`, launch scripts, venv, api-agents worktrees, the TFM tree) in RUN3_RUNBOOK, S143A_PREP and the two run scripts; third-party public source site names in REV6 :183 (already on main in the R1 request). Judged TFM, not personal folders outside TFM; nothing left out for privacy.

## To-do changes (row by row)
- Merged todoJ (PARKED column, 10 rows tagged, Open line, note) and s139b (notes on C25 and §3(b) Scraper / 6-P2) as given; C25 got one clause: the R2 request is not in Land 9.
- §0 Step 0-6 row: `70dedf8` filled; note: Run 3 settings (owner 09:59, `OWNER_RULING_run3_series_20261208.txt`). Still open (FLEET).
- §0 Step 1 package (docs): `70dedf8` filled; NONE to DONE. B106: `70dedf8`, manifest `50222bb`; REVIEW to DONE. B107: `70dedf8`; NONE to DONE.
- Notes: B10 (rerun done, replicates running), B110 (light/dark, collapsible cards), B112 and B113 (Proxmox node statistics), B115 (Q1 wording per owner 09:00). Columns unchanged.
- New rows, each NONE: B118 pool-hit percentage (calibration placed after Run 3); B119 compare-mode children at 5 folds; B120 G-DEFAULT-OBJ race; B121 XGBoost `final_fit_settings`.
- Currency line "Brought current 2026-12-08 at `50222bb`" added above the 2026-12-07 one.

| Section | Old | New |
|---|---|---|
| 0 | NONE 24, DONE 26, rows 58 | NONE 23, DONE 27, rows 58 |
| 0b (B) | REVIEW 2, NONE 54, DONE 45, rows 118 | REVIEW 1, NONE 57, DONE 47, rows 122 |
| Total | Open 288 (REVIEW 59, NONE 121), PARKED 10, DONE 94, rows 406 | Open 289 (REVIEW 58, NONE 123), PARKED 10, DONE 97, rows 410 |
Delta recount from todoJ's table, not a re-audit; table rows of §0, 0b(A), 0b(B), 0b(C) recounted by script and match (58, 25, 122, 79).

## Checks
`python3 scripts/todo_landing_check.py` → "todo landing check: pass against base HEAD", rc 0.
`git status --short`: ` M docs/TODO_CONSOLIDATED.md`; `??` docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV6.md, docs/drafts/{cleanup_b46_20261208,land9_20261208,run3_ready_20261208,run3_v1,scraper_6p2,step5_replicates_20261208,step5_rerun_20261208}/, docs/drafts/todo_recount_20261207/TODOJ_PARKED_20261208.md.

## Owner: the land (one commit, both remotes)
Stage name first: `ln -s /home/michael/.local/state/api-agents/worktrees/20261208-103338-s149a /home/michael/tfm_worktrees/land9stage`
```
ssh -t michael@192.168.3.177 'cd /home/michael/distributed_prng_analysis && python3 scripts/owner_land.py --worktree land9stage \
  docs/TODO_CONSOLIDATED.md docs/drafts/land9_20261208/STEP5_RERUN_RESULT.md docs/drafts/land9_20261208/LAND9_STAGE.md \
  docs/drafts/run3_v1/RUN3_RUNBOOK_20261208.md docs/drafts/run3_v1/S147B_REPORT.md docs/drafts/run3_ready_20261208/RUN3_READINESS.md \
  docs/drafts/step5_rerun_20261208/compare_step5.py docs/drafts/step5_rerun_20261208/S143A_PREP_20261208.md \
  docs/drafts/step5_rerun_20261208/run_step5_rerun.sh \
  docs/drafts/step5_replicates_20261208/run_step5_replicates.sh docs/drafts/step5_replicates_20261208/S147A_PREP.md \
  docs/drafts/step5_replicates_20261208/summarize_replicates.py \
  docs/drafts/cleanup_b46_20261208/B46_CLEANUP_LIST_20261208.md docs/drafts/todo_recount_20261207/TODOJ_PARKED_20261208.md \
  docs/drafts/scraper_6p2/S139B_REPORT_20261208.md docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV6.md \
  -m "Land 9: documents - master to-do (PARKED column, Land 8 hashes, B118-B121, 2026-12-08 owner notes), Run 3 runbook and readiness, Step 5 rerun result and scripts, replicate plan, B46 cleanup list, scraper REV6 and privacy report"'
```
16 paths, `git add -- <path>` each. If it exits 6 (committed, a push failed): `git push origin main && git push public main`.

## Owner questions
1. Do `/home/michael/...` run-folder paths in drafts count as TFM (as staged) or as personal home paths (s139b's stricter reading failed the scraper plan for one)?
2. B106 counted REVIEW and B107 NONE at `6b7f2c3` per STATUS_A (2026-12-07); accept the delta recount or order a full re-audit?
3. B77 Drive backup (`OWNER_RULING_gdrive_backup_b77_20261208.txt`): no pending line named it, so its row is unchanged; add a dated note at the next landing?
