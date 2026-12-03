# READY: single self-contained Step 0-6 three-run runbook (agent s78d, 2026-12-03; s79x corrections applied by agent s80d, 2026-12-03)

Original: worktree `~/.local/state/api-agents/worktrees/20261203-093735-s78d_runbook06single`, HEAD `aa29a31`. This
updated copy lives in worktree `~/.local/state/api-agents/worktrees/20261203-102920-s80d_runbook06fix`. Docs only.
Nothing committed, pushed or launched. No GPU, ssh, ping or network call. Nothing written in
`~/distributed_prng_analysis`, any `~/skipsw_run_*` tree, `/dev/shm/prng` or `~/miner_staging`. No code changed. No
relay. No draw value read. Agent s80d applied all 23 findings of the s79x check
(`CHECK_RUNBOOK06_THREE_RUNS_20261203.md`) to the runbook; the only local processes it touched were the harmless
`sleep` stand-ins for the finding-1 and finding-5 form tests (in `/tmp/s80d_test_$$`, removed after).

## Prior record

This note is the delivery record for `RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` in this worktree. The subject's
searches, documents, labels and not-searched are in the runbook's own Prior record section (self-contained). This note
raises one item: the runbook itself, as the single self-contained replacement for the two unlanded drafts of
2026-12-03. Label: the runbook's content is **ALREADY RECORDED** (s75d, s76r, s77d, owner ruling 2026-12-03); its
self-contained single-file form is **NEW**. Nothing here is `CHANGES A RULING`.

## Delivered

- `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` (this worktree's copy replaces s77d's draft of the
  same name; s77d's worktree file is not edited). Updated 2026-12-03 by s80d: all 23 s79x findings applied (see
  "Corrections applied after the s79x check" below).
- `docs/drafts/item7_v1/CHECK_RUNBOOK06_THREE_RUNS_20261203.md`: a byte-for-byte copy of the s79x check file
  (sha256 verified equal).
- This note.

## 1. Every block or passage copied in: where from, what was checked, what changed

| Passage in the new runbook | From | Checked this session | Changed |
|---|---|---|---|
| Status line + provenance paragraph | Task rule 7; provenance new (task rule 3) | — | — |
| PREPARED banner, owner quotes, scope facts | s77d header | Ruling file read; `ls -d ~/run06*` (none) | rigs powered down (owner 08:10) added; replaced by the s79x-corrected rig-power sentence (finding 10) |
| "Before you launch" (three runs, OC-1..OC-9, fleet checks, stop list) | s77d page one | `TODO_CONSOLIDATED.md:63`, `:168` re-read at `aa29a31`; `scorer_meta.json` positional args; `run_scorer_meta_optimizer.sh:36-41`, `:424-465`; `CHAPTER_12_AUDIT.md:26-30`; `CHAPTER_7_AUDIT.md:44-47` | source labels → agent names; OC-2 evidence spelled out |
| Prior record: s75d's R1-R6, s76r's R1-R10, s77d's R7-R12 | s75d, s76r, s77d Prior records | s77d's R12 re-run against the 2026-12-01 runbook (`:158` only) | previously "(B)'s searches are in (B)'s Prior record" → both tables copied in full |
| Prior record: documents table | s75d's table + s77d's four added rows | Ruling files `OWNER_RULING_step06_three_runs_20261203.txt`, `OWNER_RULING_rig6600_amdgpu_loadfile_20261201.txt` read; `TODO :62-63`, `:65-72`, `:168` re-read; cap file read | merged into one table |
| Prior record: labels table | s75d's + s77d's | s76r's per-row labels read | "As labelled in (B)" → the row labels written out (rows 15-19, 22-26) |
| Section 1 (what this is / is not) | s77d's, plus the back-draw paragraph | `e2e_walk_forward.py` header, `e2e_grader.py` header + R9 `:53`, `00_base.sh:34`, `:37` | the pointer "12-01 runbook section 10" → the back-draw substance copied in full |
| Section 2, D1-D7 | s77d's disagreements table | `watcher_agent.py:75`, `:2404`, `:501`, `:2278`; manifest dataset-key parse; `ramdisk_preload.sh:92-119`, `:196-210`; `prediction_generator.py:140`, `:208`; `TODO :153`, `:168` | (A)/(B) columns → agent names |
| Section 2, D8 and D9 | **new this session** | `git log -- config_manifests/survivor_volume.cap` (two commits, last `7c725c8`); `git diff 32335aa aa29a31 -- meta_prediction_optimizer_anti_overfit.py` (3 hunks, hash only) | fixes two wrong statements found in s75d's table 2.2 (B5 "f916532", B12 "two hunks") |
| Section 3 (stale chunk, s76r row 4) | s77d's section 3 | all six mechanism points re-read: `run_step3_full_scoring.sh:416`, `:421-448`, `:666-680`, `:796-806`; `generate_step3_scoring_jobs.py:232-250`, `:258-266`; `full_scoring_worker.py:638-650`, `:705-712`; `scripts_coordinator.py:1230-1274` | none (CONFIRMED as written); finding 14 then reworded the P15c bullet to match the block |
| Section 4.1 (TODO row blockers) | s75d 2.1 | `scripts_coordinator.py:497-503`, `:552`, `:577-598`; `run_step3_full_scoring.sh:278`, `:511`, `:552-580`; `watcher_agent.py:3099-3139`, `:3157-3158`; `step23_endpoints.py:80-164`; `prediction.json:189-190`; `prediction_generator.py:1553-1562` | none |
| Section 4.2 (B1-B19 renamed) | s75d 2.2 | every row's anchor re-read; B5 cap history and B12 hunk count re-measured; B2 P0.5 steps corrected to 0, 1, 4, 5, 6 (D2); B3 clean stops `:2441-2455`; B16/B17/B18 anchors | **B19 renamed to B-2** (D3); B5 citation `f916532` → `7c725c8` (D8); B12 "two hunks" → "3 hunks" (D9) |
| Section 4.3 (U-1..U-22) | s75d 2.3 | `watcher_agent.py:4242`, `:362`, `:971-1003`; `window_optimizer.py:748`, `:966`; `run_step3_full_scoring.sh:700-713`; `prediction_generator.py:1277-1278`, `:1688-1700`; 33 commits + empty governed diff measured | U-10 rewritten (MOOT for localhost; remote side = U-32); U-12 settled by reading; finding 3 then updated the U-21 row |
| Section 4.4 (U-23..U-31) | s75d section 12 | `miner/range_miner_coordinator.py:9443`, `:10706-10710`; `miner/range_miner_worker.py:2882-2891`; `preflight_check.py:272-276`, `:603-612`; `TODO :70` | U-27's worker-exit anchor upgraded from the `:1750-1752` comment to the handler at `:2882-2891`; finding 22 then changed U-27 to 25 workers (24 rig + VM101 gpu0) |
| Section 4.5 (U-32..U-42) | s77d section 12 | as section 3; `survivor_scorer.py:203` | finding 15 then recorded the U-33 measurement |
| Section 5 (paths per run) | s77d's | `RUNBOOK_RUN_I_20261123.md:146-150`; run I ledger residue digest | note added that `$T`/`$S` are exported (the P10/P11 heredocs read them) |
| 6.1 P02, P02b, P03, P04, P05, P06 | s77d's blocks; P06's Why from s75d's P06 | worker names exist; `rig_profiles_config.json` `default_profile`; halt path `/tmp/agent_halt`; `~/skipsw_launch_i.sh:79`, `:128-134`, `:255-268`, `:372`; `RUNBOOK_NETCONSOLE_REARM.md` log path; governed diff + digests measured this session | P06's "As (A) P06" → the Why text copied in full with this session's measurements; findings 5 and 10 then fixed the P05 claude line and the P02 rig-power and boot-target note |
| 6.1 "Steps 2-3 under the Proxmox boot" + rig-down table | s75d section 5 (s77d pointed to it as "(A) section 5") | every anchor re-read: `watcher_agent.py:460-479`, `:2112-2130`, `:3099-3139`, `:3157-3158`; `step23_endpoints.py:14-22`, `:40-41`, `:108-124`; `run_scorer_meta_optimizer.sh:129-132`, `:260`, `:276-281`, `:334-338`; `run_step3_full_scoring.sh:134-138`, `:407`, `:494-500`, `:509-524`; `scripts_coordinator.py:313`, `:386`, `:555-576`, `:964-970`, `:1304-1308`; `ramdisk_preload.sh:33-68`, `:70-80`, `:103-107`, `:111-119`, `:149-164`, `:222-264` | copied in full instead of referenced |
| 6.2 P07, P08, P09 | s77d's blocks; P07's Why from s75d's P07 | `watcher_agent.py:971-1003`; `git -C` ls-files (`best_model.txt`, `b2a89d8`); launcher-edit dry check **re-run this session** (S1-S3: 6 diff lines; S1-S4: 8; both `bash -n` OK) | P07's "as (A) P07" → Why copied in full; finding 17 then added the launcher-header bullet to P09's Why |
| 6.3 P10 `[GPU]` | s77d's (from the 2026-12-01 P10, paths moved) | gate header, `--help`, cap file, run I `volume_params.json` keys | finding 19 then replaced the literal residue with `${RSHA:0:16}` and named run 1 and run 2 in the STOP echo |
| 6.4 P11 | s77d's | CLI `--help`; `watcher_agent.py:821-900`; `utils/step1_search_ledger.py:203-216`, `:252-255`, `:298-305`, schema `:359-374` | **fixed the search-reason placeholder typo** (`owner <date time>>` → `owner <date time>`); findings 7 and 21 then wrapped the block in `( ... )` and added the search-reason note |
| 6.5 P12 + why one launch works | s77d's P12; s75d's section 7.4 (s77d pointed to it) | `watcher_agent.py:4102-4107`, `:3384-3386`, `:2206-2216`; `~/skipsw_launch_i.sh:509`, `:521`, `:534-541`, `:544-552` | copied in full instead of referenced; finding 1 then split P12 into three lines and added the section-10 `ps` identity check |
| 6.6 what to read | s77d's | launcher `watcher pid=` line `:514`; token grep | none |
| 6.7 P13 | s77d's merge of the 2026-12-01 P13 + s75d's hash lines | run I ledger columns and values; `window_optimizer.py:1295-1302`; run I log tokens (`W12_O6695` `:124`, `GENERATION PUBLISHED` `:312`, `S145 COVERAGE` `:322`); NPZ row count 12,155 | pass criteria kept; run-I evidence lines named; findings 2, 11 and 18 then fixed the symlink print, added the residue-grep note and the confirmed-windows pass text |
| 6.7 P14 | s77d's | coordinator/worker shutdown-frame lines | worker exit anchor upgraded (see 4.4); findings 11 and 22 then added the owner-ssh residue loop and the VM101 P05-line check |
| 6.7 P15 | s77d's "as (A) P15" | every grep token found in code; exits `:67-100`, `:316`, `:395-405`; Step 3 `:509-517`, `:804` | **added back s75d's `git status --porcelain optimal_scorer_config.json` line and the full pass criteria + exit table** (they were the "(A) P15" content); findings 8 and 16 then corrected the Execution-set pass text and the Step 3 grep |
| 6.7 P15b, P15c, row-5/6/16 notes | s77d's | `scripts_coordinator.py:1082`, `:1304-1308`, `:1334-1338`; `ramdisk_preload.sh:111-119`, `:149-164`, `:222-251`; `watcher_agent.py:362`, `:4242`; `generate_scorer_jobs.py:135`; `generate_step3_scoring_jobs.py:156` | findings 2 and 3 then corrected the row-16 readlink check and added the Step 5 health-retry timeouts note |
| 6.7 P16 | s77d's "as (A) P16" | tokens `[W3]`, `falling back to CPU`, `DISABLED (owner direction`, `S96B_OLD_PATH`, `Restored winner artifacts`; roles `scored_survivors`/`model_sidecar`/`model_checkpoint` (`prediction_generator.py:1744`, `:1775-1777`); `git check-ignore` rc 1 + `git ls-files` rc 1 measured | **added back s75d's `DISABLED` grep line and the full pass criteria** (they were the "(A) P16" content); then findings 3, 23 and the unnumbered fact: Step 5 health-retry grep + pass text, U-21 rows, the NN `step5_identity` correction, and the dirty-after-Step-2 fact |
| 6.8 record afterwards | 2026-12-01 section 9 (s77d pointed to it) + s77d's additions | `extract_miner_bundle.py --help`; `TODO :62`, `:390`, `:63` re-read | copied in full with `$T`/`$S` paths and the P02b/P02c/P15b/P15c additions; finding 12 then fixed the evidence hash command |
| 6.9 two-pass form | s75d section 8 (s77d pointed to it) + s77d's additions | `watcher_agent.py:4222-4232`; the pass-2 command | copied in full; the readlink check could never fail as written and is now `readlink -f` against P13's `resolves to` (finding 2); "rigs stay up between passes" kept; block wrapped in `( ... )` (finding 7) |
| Section 7 (run 1) | s77d's | run I `params.json` key-for-key; `volume_gate.log` figures and verdict; `OWNER_OVERRIDE_runI_cap.txt`; ledger phase totals 2,369,506 / 596,382; Step 1 duration `gate12_20261126_145405.log:17` to `:359` (3 min 22 s) | 9-minute claim replaced by 3 min 22 s (finding 4) |
| Section 8 (run 2) | s77d's | gate timings 3.3/3.1/9.4/14.4 s; projection-vs-measured arithmetic (0.0266% / exact); `sieve_gpu_worker.py:314` | finding 20 then added the placeholder STOP guards to 8.2 and 8.3 |
| Section 9 (run 3) | s77d's | `utils/step1_search_ledger.py:154-160`, `:196-220`, `:237-249`, `:298-305`; `window_optimizer.json:261`; `distributed_config.json` `search_bounds`; `TB_RULING...:116-126`; launcher `:100-106`, `:521-531` | finding 4 then corrected U-35's duration to 3 min 22 s |
| Section 10 (stops) | s77d's table + s75d's after-stop note (s77d pointed to "(A) section 10") | halt/clear-halt CLI; `watcher_agent.py:1824`, `:3384-3386`; launcher abort lines | `PYTHONPATH=.` on every WATCHER command (D1); after-stop note copied in full; findings 1 and 15 then fixed the launcher-pid abort row and the pkill note |
| Section 11 (between runs) | s77d's | launcher `:110-123`; s76r row 18 re-measured | "P01" pointer → "the section-5 names block"; finding 13 then fixed the `$T_prev` row |
| Section 12 (UNVERIFIED) | merge of 4.3/4.4/4.5 | — | one complete U-1..U-42 table (was three partial lists across two files); findings 3 and 15 then updated the U-21 and U-33 rows |
| Section 13 (checks run) | rewritten for this session | — | lists s78d's own checks, not the sources'; updated by s80d with the s79x paragraph and the new block counts |

## 2. Statements downgraded to UNVERIFIED or removed, and why

| Statement | Where it was | Action | Why |
|---|---|---|---|
| Cap file "last change `f916532`" | s75d 2.2 B5 | **Removed, replaced** with `7c725c8` | `git log -- config_manifests/survivor_volume.cap` shows two commits, last `7c725c8` (2026-11-19). D8 |
| Step 5 diff "two hunks, hash only" | s75d 2.2 B12 | **Corrected** to 3 hunks, hash only | measured with `git diff 32335aa aa29a31`. D9 |
| "as (A)", "(A) section N holds", "(B) row N", "as the 12-01 runbook" | throughout s77d's draft | **Removed** (rule 3) | the pointers are replaced by the copied-in text or by agent names; the required grep at the end of this note is empty |
| "the old runbook" | s77d/s75d prose | **Renamed** to "the 2026-12-01 runbook" | one consistent name for the superseded file |
| Whether the launcher's `[r]ange_miner_worker` pattern matches an agent's argv | s77d P05 Why | **Kept as UNVERIFIED** (U-33) by s78d; settled by s79x's measurement (finding 15) | cannot be settled without pgrep, which this agent did not run; s79x measured one api-agent argv: `[r]ange_miner_worker` does not match |
| Whether a 1/12 step makes close thresholds equal | s77d 8.2 | **Kept as UNVERIFIED** (U-41) | not checked for the hybrid kernels |
| Step 2-6 durations on this code | s77d 7.3 | **Kept as UNVERIFIED** (U-8, U-21, U-28) | never measured |
| "Which trainer the compare children use" | s76r row 19 | **Kept as UNVERIFIED** | s76r's own limit |
| Miner workers serving trial 2 (U-34), run-3 duration/volume/cap/publish/timeout (U-35..U-39), gate projection at other thresholds (U-40), CT CUDA vs CPU (U-42) | s77d 9.2, 12 | **Kept as UNVERIFIED** | by reading or on the run only |
| s76r's pgrep measurement (two `claude -p` agents matching the pattern, 2026-12-03) | s76r §4 / row 9 | **Kept, attributed and dated**, not re-measured | pgrep is outside this agent's allowed checks; P05 re-runs the check at launch time |
| s77d's P11 reason placeholder `owner <date time>>` | s77d 6.4 | **Fixed** | stray `>` removed; block re-checked with `bash -n` |

## 3. Block validation counts

- s78d's counts on the uncorrected runbook: 24 fenced bash blocks + 9 table-cell commands (33 checks), 10 python
  heredocs, all passing syntax checks. Those were syntax checks only: s79x showed that findings 1, 2, 5, 7, 12 and 13
  passed `bash -n` and still did the wrong thing.
- s80d's counts on the corrected runbook: 26 fenced bash blocks + 9 table-cell commands (35 checks), 10 python
  heredocs, all passing. Method and placeholders are in the final-check section at the end of this note.
- Launcher-edit dry check (this session, nothing written): S1-S3 and S1-S4 edits of `~/skipsw_launch_i.sh` piped to
  `bash -n /dev/stdin`: both OK; `diff` counts 6 and 8.

## 4. Scope facts carried (rule 9; the rig-power sentence was corrected by finding 10)

Every launch is the owner's own act; every GPU use is marked `[GPU]`; one frozen pass per run; not a measurement of
the loop; no hit-rate claim; no verdict on TFM; Rig power today: the owner said in chat on 2026-12-03, after his 08:07
ruling, "Fyi all rigs are powered down. When I decide to start the rest I will power the GPU PSU on and advise."
(recorded in logs/e2e_session/OWNER_RULING_step06_three_runs_20261203.txt); rig-6600b was also switched off at its
outlet on 2026-12-01 22:00 (ruling file of that date); no launch go and no cap one-off given for any run.

---

## Corrections applied after the s79x check

One row per finding of `CHECK_RUNBOOK06_THREE_RUNS_20261203.md` (agent s79x, 2026-12-03), applied by s80d.

| Finding | Runbook section | What changed | How you tested it |
|---|---|---|---|
| 1 | 6.5 P12; section 10 row 1 | P12 is now three lines: the `cd` with its STOP guard on its own line, then the `nohup` launch, then the pid and start writes — `$!` now names the launcher, not the AND-list subshell. Section 10 row 1 adds the `ps -o pid,args -p` identity check before the fleet kill | Form tested with a stand-in `sleep` in `/tmp/s80d_test_$$`: the saved pid's `/proc/<pid>/comm` is `sleep` (the stand-in's own pid), not a `bash` subshell; test folder removed after |
| 2 | 6.7 P13 print; s76r row 16; 6.9 | P13 prints `os.path.realpath(p)` as `resolves to`; row 16 and 6.9 require `readlink -f` equal to that path and say plain `readlink` prints the same `.s172_accumulator/current/...` for every generation | Changed P13 heredoc re-parsed with ast (10/10 heredocs pass); the two prose blocks re-read against B's text |
| 3 | s76r row 6 timeouts; 6.7 P16; U-21 in 4.3 and 12 | P16 gains the `[WATCHER][HEALTH]`/EXEC-CMD grep; the pass text says Step 5 may run up to 3 times on changed params and Step 6 used the last attempt's sidecar; the timeouts paragraph and both U-21 rows say up to 3 runs of 360 min | bash -n on P16 (26/26 blocks pass); rows re-read against B's text |
| 4 | 7.3; 9.2 U-35; section 13 | "about 9 minutes" replaced by 3 min 22 s (`gate12_20261126_145405.log:17` 14:55:43 to `:359` 14:59:05) with the 1.7-minute gate note; U-35 and section 13's run-I line updated | grep "about 9 min" and "15:03" on the runbook: empty |
| 5 | 6.1 P05 line 2 | The `pgrep \| cut && echo \|\| echo` line (its status came from `cut`, so it always printed the ABOVE branch) replaced by the `out=$(...)` if/else form | Form run both ways with a harmless `[s]leep` pattern: non-empty prints the match branch, empty prints `no claude process` |
| 6 | "Before you launch" OC-5, OC-6 | OC-5: add `trials=20` to `dict(ri, ...)` and `"trials"` to the asserted set (one key sets Steps 2 and 5). OC-6: leaving the keys out also needs both removed from the dict and the assert | Re-read 7.1's and 8.3's asserts against the new cells |
| 7 | Section 6 top; 6.4 P11; 6.9 | "Shell" note and Re-enter block added at the top of section 6 (R and D are owner-typed values; R=r1 is an example; the D placeholder is quoted so the one-liner parses). P11 and 6.9 are wrapped in `( ... )` like P08, so a pasted failure stops the rest of the block without closing the terminal | bash -n on the Re-enter block and on both wrapped blocks (all pass) |
| 8 | 6.7 P15 pass | The pass reads the address to the RIGHT of each `->` (`localhost`, `.122/.156/.164`); the left side shows the `distributed_config.json` name (`.120/.154/.162` today) and is expected | Re-read against B's text |
| 9 | Document order | `## Prior record` moved to directly under the title and the status line; "Before you launch" follows it; nothing inside either section changed | Heading is at line 7 (within the first 15 lines); the moved junctions reviewed in the diff |
| 10 | Owner's-act paragraph; fleet-checks rows 1-2; P02 note | The rig-power sentence is the exact owner-chat quote (all rigs powered down, recorded in the 2026-12-03 ruling file). Both fleet rows and the P02 note say all three rigs are down, rig-6600b also needs its outlet and power button, and carry B's boot-target note after power-on | grep "08:10" on the runbook: empty |
| 11 | P13 note; 6.7 P14 | P13's residue grep is labelled as covering WATCHER and the VM101 worker only; P14 gains the owner-ssh loop grepping `/tmp/minerlogs/gpu*.log` on each CT | bash -n on the new loop (pass) |
| 12 | 6.8 evidence row | The command hashes, in one group before `evidence.sha256` exists, the `logs/` files other than `evidence.sha256` plus `watcher_decisions.jsonl`, `trse_context.json`, `optimal_window_config.json`, `prng_analysis.db*` and `$S/miner_ledger.db*` | bash -n on the cell command (pass) |
| 13 | Section 11 last row | `$T_prev` replaced by the typed path with the note to run it before re-running section 5 | grep "T_prev" on the runbook: empty |
| 14 | Section 3 P15c bullet | "newer than the launch" dropped; the bullet now matches the block: the first N chunks on each CT hash equal to `$T/scoring_chunks/` | Re-read against the P15c block |
| 15 | U-33 in 4.5 and 12; P05 Why; section 10 note | U-33 records s79x's measurement (no match for the default api-agent argv; other `--disallowedTools` may differ); the section-10 note says the fleet-kill row uses `[r]ange_miner_worker`, as the launcher does | Re-read against B's text |
| 16 | 6.7 P15 Step 3 grep | `VALIDATION PASSED` and `features per survivor` added so a passing run is greppable | bash -n (pass) |
| 17 | 6.2 P09 Why | Bullet added: the launcher header's "`--end-step 1` MANDATORY" reason is gone at `aa29a31` (Step 2 checks the NPZ symlink and exits 3 on a mismatch) | Re-read against B's text |
| 18 | 6.7 P13 pass | Pass text says `trse_context_confirmed_windows.json` may be absent after Step 0 in a fresh tree; Step 1 writes it when it publishes rows; its absence is not a failure | Re-read against B's text |
| 19 | 6.3 P10 | The residue grep uses `residue ${RSHA:0:16}` (no second literal) and the STOP echo names run 1 and run 2 | bash -n (pass); `RSHA` is set in section 5 |
| 20 | 8.2; 8.3 | Each python heredoc is followed by a STOP guard; 8.2 chains the gate with `&&` so a placeholder never launches it. B's `\|\|`-after-`EOF` form does not parse in bash, so the guard is `rc=$?; [ "$rc" -eq 0 ] \|\| { echo "placeholder not replaced - STOP"; false; }`, same behaviour | bash -n both blocks and ast parse both heredocs (all pass) |
| 21 | 6.4 P11 Why | "Replace `<date time>` with the owner's go time before running P11; the reason is permanent in `step1_search`" | Re-read against B's text |
| 22 | 6.7 P14; U-27 in 4.4 | P14 adds "run P05's first line on VM101"; U-27 says all 25 workers (24 rig + VM101 gpu0) | Re-read against B's text |
| 23 | 6.7 P16 row 15 | "no `step5_identity` by design" replaced by "gets it when its W3 record was written (`meta_prediction_optimizer_anti_overfit.py:2868-2874`, `:3166-3169`); its absence is a fact to record, not a stop" | Re-read against B's text |
| (unnumbered) | 6.7 P16 row 18 | `scorer_trial_results/` and `full_scoring_results/` added as untracked and not ignored, so the tree is dirty after Step 2 already | Re-read against B's "What I checked" |

---

Final check, run on the delivered file
(`/home/michael/.local/state/api-agents/worktrees/20261203-093735-s78d_runbook06single/docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md`):

```
/bin/grep -n -i -E "as \(A\)|\(A\) section|\(A\) P[0-9]|as the 12-01|\(B\) row" docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md
```

result: **empty (no matches, rc 1) — pass.**

## Final checks after the corrections (s80d, 2026-12-03)

- s78d's final check above (the "(A)"-form grep on the uncorrected file) still holds on the corrected file: the same
  grep is part of the forbidden-pattern check below and is empty.
- Finding-1 form test: stand-in `sleep` in `/tmp/s80d_test_$$`; the saved pid's `/proc/<pid>/comm` is `sleep` (the
  stand-in's own pid, not a subshell); test folder removed after.
- Finding-5 form test: the `out=$(...)` form run both ways with a harmless `[s]leep` pattern: non-empty prints the
  match branch, empty prints `no claude process`.
- `bash -n` on every fenced bash block: **26 blocks, 26 pass, 0 fail**.
- `bash -n` on every table-cell command (section 10's six Do cells, 6.8's evidence and receipt cells, section 11's
  evidence cell; `<watcher pid>` and the `run06r<...>` path placeholders were replaced by stand-ins for the parse):
  **9 cells, 9 pass, 0 fail**. Total bash checks: **35, all
  pass**.
- `python3` ast parse on every python heredoc: **10 blocks, 10 pass, 0 fail**.
- `/bin/grep -n "08:10\|T_prev\|about 9 min\|s75d's runbook as\|(A)"` on the corrected runbook: **EMPTY (rc 1, no matches)**.
- `/bin/grep -c "Prior record"` on the corrected runbook: **2**; the `## Prior record` heading is
  at **line 7** (within the first 15 lines).
- `diff --stat` of the s78d runbook (A) against the corrected runbook:
```
.../RUNBOOK_STEP0_6_THREE_RUNS_20261203.md         | 284 ++++++++++++---------
 1 file changed, 160 insertions(+), 124 deletions(-)
```
- sha256 of the three outputs:
  - `RUNBOOK_STEP0_6_THREE_RUNS_20261203.md`: `4a901fa1bf901c13e4ffa65755f6b67426fd35c3b0e9e6c470a118c740fbdd74`
  - `CHECK_RUNBOOK06_THREE_RUNS_20261203.md`: `04f1e40aee81790e9e38561d0fc42d0ce141ff2e06fa8812da0a6a9af66f3bc6` — byte-for-byte copy of the s79x check file (EQUAL)
  - `READY_RUNBOOK06_SINGLE_20261203.md`: `7e7575762d7f0ab0ae708621a06a8cfbe8c1aae0622baaa6bc8400ec602c8cc0` — sha256 of this note with the value on this line blanked (a file cannot contain its own final sha256)


## Two edits by the lead after s80d (2026-12-03)

- P10 residue line: an empty `RSHA` (a new terminal after Re-enter) made `grep "residue "` match any window. The line now tests `RSHA` first and says STOP when it is unset.
- Re-enter block: one sentence added. It is for the checks after the launch; before P12 the section 5 names block is run again.
- Both were checked with `bash -n`. The runbook sha256 given above is s80d's, before these two edits.
