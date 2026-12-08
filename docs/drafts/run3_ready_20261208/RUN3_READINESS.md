# Run 3 readiness checklist — 2026-12-08 (agent s146b, read-only, VM101 only)

## Prior record
1. Searches (clone of main `6b7f2c3`; `/bin/grep`, read-only): `grep -lirE 'run ?3 (series|readiness)|run06r3|RUN3_'` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/`; `grep -nirE 'run 3'` on LEADS.md, BACKLOG.md; TODO rows by id (B32, B37, B94, B106, B107, B109, :106, :119, :501); `ls logs/e2e_session/` (2026-12-06..08); api-agent result files grepped for `resume behaviou?r`.
2. Found: `logs/e2e_session/OWNER_RULING_run3_decisions_b109_high_20261207.txt:1-6` (8 Run 3 decisions + B109 as is); `OWNER_RULING_run3_option_i_20261207.txt:1` (option (i)); `OWNER_RULING_rigs_off_20261206.txt:1-2`; `OWNER_RULING_halt_flag_lead_20261206.txt`; `docs/TODO_CONSOLIDATED.md:106` (Step 0-6 / Run 3), `:286` B106, `:287` B107, `:107`, `:289` B109, `:274` B94, `:211` B32, `:216` B37, `:501` netconsole; `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` §9-§11 (`:1501-1626`), page one (`:147-198`); **Run 3 runbook draft** `~/.local/state/api-agents/worktrees/20261207-122910-s126e/docs/drafts/run3_v1/RUN3_RUNBOOK_DRAFT_20261207.md` (sha256 `81822817b61fe81d…`, NOT on main) §5.3, §6, §7; `docs/drafts/todo_recount_20261207/STATUS_D.md` (lead's order). LEADS/BACKLOG "run 3" hits are the old PWC sweep run 3, not this one.
3. Labels: every row below is ALREADY RECORDED (cited) except: R-A (D3.5 clean-tree choice not in any ruling), R-B (records disagree on tree-per-run), R-C (active work at P12) — NEW as readiness gaps, not new findings. Nothing here CHANGES A RULING.
4. Not searched: rigs, CTs, Proxmox hosts (no access by brief: power, CT, netconsole, CT code all UNVERIFIED today), ser8, the private repo, project files outside the repo (handoffs, STATUS_D's sources), the lead's 12:35 chat text.

## Answer
**Not 100% ready.** After the Step 5 rerun, 9 items are NOT DONE: Step 1 package unlanded (on main the series is refused, draft §5.1), Run 3 runbook not current and not on main, one unruled owner choice (R-A), rigs powered off, netconsole, provisioning, params, cap one-off, launch go. None needs new code beyond the staged package.

## Checklist (state at 2026-12-08 09:25 PST)
| # | Precondition | Source | State today | Who | Time |
|---|---|---|---|---|---|
| 1 | Step 5 rerun finished, result read | task; STATUS_D order | NOT DONE: running in `/mnt/scratch/step5_rerun_20261208/repo` since 09:10 (catboost at 09:23, `ps`) | lead | — |
| 2 | Step 1 package (option (i), B106, B107) landed on main | `OWNER_RULING_run3_option_i_20261207.txt:1`; TODO `:286-287`; draft §6.1.1 | NOT DONE: Beta R3 no LIVE objection; agent s146a staging it now; main = `6b7f2c3` | owner (land + dual push) | 20-30 min |
| 3 | Run 3 decisions ruled | `OWNER_RULING_run3_decisions_…:5` | DONE: continuing search, 1 trial/run × 3 runs, next gap 2²⁸/run, run 2c cut, pins 3a, cap one-off in words, mid-series halt = stop + owner decides; B109 as is | owner | done |
| 4 | Pins 3a resume behaviour read-only check | same `:5` | UNVERIFIED: no record after 12:42; draft §6.1.2 reads it only from the package docstring (`utils/step1_search_ledger.py:152-160`, NEEDS package) | agent | 20 min |
| 5 | R-A: same-tree clean-tree constraint — intermediate runs `--end-step 1`, clean tree between runs, or fresh tree + copied DBs | draft §5.3.6; `utils/run_finalizer.py:1589-1596` | NOT RULED: not among the 12:42 decisions; with three 0-6 runs in one tree, run 2's Step 1 refuses publication | owner | 2 min |
| 6 | Run 3 runbook current (12:42 decisions, study_name hand-off §5.3.3) and in the repo | three-run runbook `:1536` ("Not written"); draft §7 | NOT DONE: draft predates 12:42 (lists them as open), sits in worktree s126e only | agent | 45 min |
| 7 | Rig outlets + GPU PSUs on; hosts `.121/.155/.163` in Proxmox | runbook P02 `:507`; `OWNER_RULING_rigs_off_20261206.txt:2` | NOT DONE: all three powered off and outlets off 2026-12-06 21:22 | owner | 15 min (UNVERIFIED) |
| 8 | CT100 `.122/.156/.164` up, 8 AMD cards each, no workers | P02 `:176-190` | UNVERIFIED (rigs off; no access) | owner (ssh) | 5 min |
| 9 | CT code parity (P02b), CT `scoring_chunks/` listed (P02c) | `:600`, `:657`; TODO `:119` | UNVERIFIED on CTs; by repo: the P02b worker files show no diff `1637ebe..6b7f2c3` (`git diff --stat`, empty), so a match is expected | owner (ssh) | 10 min |
| 10 | Netconsole re-armed, 3 fresh NCPROOF lines | TODO `:501`; `RUNBOOK_NETCONSOLE_REARM.md` §2-§3; P03 `:667` | NOT DONE: boot persistence unconfigured, so it is needed after any host boot | owner (pve root) | 10 min |
| 11 | Fresh run tree from the landed commit, run 2c cut (P07/P07a, sha256 `6a4d1a9cd06ccc2b…`), dataset pointer files | P07 `:782`, P07a `:803` | NOT DONE (no `~/run06r3*`) | lead | 10 min |
| 12 | Dataset provisioned to fleet (P08) | `:913` | NOT DONE | owner (ssh) | 5-15 min |
| 13 | Params + launcher copy (P09): `window_trials 1`, no `study_name` in run 1, bound name in runs 2-3, `max_seeds` 2²⁸, `--end-step` per #5 | draft §6.2; P09 `:936` | NOT DONE | lead | 15 min |
| 14 | Survivor-volume gate P10 `[GPU]`; one-off in words with figures if REFUSE | OC-7 `:172`; ruling `:5`; U-37 `:1530` | NOT DONE: no `OWNER_GO_run06r3_*`; gate covers the pinned run only, runs 2-3 sampled = uncapped | owner | 5 min |
| 15 | Search open P11 (range from 2,415,919,104) | `:997`; draft §5.3.4, `:443` | NOT DONE | lead (owner go) | 5 min |
| 16 | Halt flag absent; lead clears + logs right before each P12 | §10 `:1562-1593`; `OWNER_RULING_halt_flag_lead_20261206.txt` | DONE now: `/tmp/agent_halt` absent (09:25); re-check at P05 | lead | 2 min/run |
| 17 | State backup | `OWNER_RULING_gdrive_backup_b77_20261208.txt:6` | UNVERIFIED as a Run 3 precondition (no record makes it one); B77 upload running (rclone, pass3 since 09:19); live miner ledger is not touched by runs (§11 `:1620`) | owner | — |
| 18 | Free disk, shm, port, address | P04 `:717`, P05 `:726` | DONE now: `/` 327 GB free, `/dev/shm` 11 GB free, port 5700 free, VM101 `.177`, main porcelain clean | lead | 2 min |
| 19 | R-C: no agent running and no non-`sunshine` GPU process at P12 | OC-9 `:174`; P05 | NOT DONE: Step 5 rerun on the GPU; Console agents running now | lead | — |
| 20 | Launch P12, `nohup`, the owner's own act, one per run of the series | `:1031`; draft §6.3; CLAUDE.md §1 rule 3 | NOT DONE | owner | 1 min/run |
| 21 | What to watch: `launcher.out` (GATE-12 ABORTED, COORDINATOR NEVER BOUND, STAGE 4 REFUSED), WATCHER `STEP`/`ESCALATE`, runs 2-3 `RESUMING study`/`This run adds: 1`, `STEP1_SEARCH_MISMATCH`, <50 survivors = B109 halt | draft §6.4; runbook §6.6 `:1061` | ready on paper | lead | — |
| 22 | Stop conditions: page-one list before each run, §10 table during, mid-series halt = stop, owner decides | `:192-198`, `:1541-1596`; ruling `:5` | ready on paper | owner/lead | — |
| 23 | Not blocking by record: B109 (as is), B94 Q2-Q5 (open, "none blocks"), B107 total_trials cosmetic, B32 parked to after Run 3, B37(b) later | TODO `:289`, `:274`, `:107`, `:211`, `:216` | accepted as is | — | — |

## Order from "Step 5 rerun finished" to "Run 3 launched"
1. Lead reads the rerun result, tells the owner (15 min). In parallel an agent brings the runbook current (#6) and does the 3a check (#4) (45 min).
2. Owner answers R-A (#5) and lands the Step 1 package + dual push (#2) (30 min).
3. Owner powers outlets/PSUs, rigs boot Proxmox, CTs up (#7-#8) (20 min); then P02b/P02c (#9), netconsole P03 (#10) (20 min).
4. Lead: agents stopped (#19), tree + cut (#11), P04/P05 (#18); owner: P08 provision (#12) (20 min).
5. Lead: P09 params (#13); owner go for P10 and one-off if REFUSE (#14); P11 (#15) (25 min).
6. Lead clears/logs halt flag if present (#16), tells owner; owner P12 (#20).
**Total: about 2.5-3 h wall clock** (run 2 needed 30 min from pre-checks to go with rigs already up, `logs/e2e_session/run06r2_*` 15:12-15:42); owner hands-on about 1 h. Estimates other than that one are UNVERIFIED.

**Run 3 duration:** run 2c's whole 0-6 took 24 min 34 s (17:47:30-18:12:04, TODO `:106`). Three runs + between-run checks: about 1.5-2.5 h if all 0-6, less if runs 1-2 stop at Step 1. Sampled trials (window to 6, skip_max to 250, thresholds to 0.30) can be much larger, and Step 1 has no WATCHER timeout (U-35, U-36, U-39 `:1528-1532`): UNVERIFIED.

## Where the records disagree
- **Tree per run:** three-run runbook §11 `:1604` "Never reuse the last run's tree" vs draft §5.3.2 "one tree for the whole series" (the Optuna DB is checkout-local). Option (i) needs the draft's form or copied DBs.
- **Run 3 shape:** three-run runbook §9.1 `:1505` / §9.2 U-34 say `window_trials` above 1 and settle U-34 first; superseded by option (i) and 12:42 (1 trial per run; B37 not a blocker).
- **Package route:** option (i) ruling says the Step 1 code "joins the R-22 package"; R-22 landed alone (`d6b2e54`) and TODO `:286` says the Step 1 package lands after the Step 5 rerun.
- **Open-vs-decided:** draft §7 lists trial count, seed range, cut, cap, B109, 3a/3b as open; the 12:42 ruling decided all of them. Only R-A is still open.

## Owner questions
1. R-A: runs 1-2 `--end-step 1` with only run 3 0-6, or every run 0-6 with the tree cleaned between runs?
2. Does the 12:42 "cap one-off in words" cover the uncapped sampled runs 2-3, or is a one-off needed per run?
3. Should the B77 Drive upload finish before P12 (shared LAN and disk during provisioning)?
