# X-B137-DEAD-RIG R1: Alpha review request. CODE review before commit (row B137, Step 3 with a dead rig)

## Prior record

**Thread.** New. `grep -rliE "X-B137|DEAD-RIG|DEAD_RIG" docs/exchange/` gives no file, and no file name under
`docs/exchange/to_beta/` or `from_beta/` holds `B137` or `DEAD`. `docs/exchange/LEDGER.md` has no B137 line.
B137 was named only as a later change in the one-dataset thread (below). So this is R1 of a new thread.

**Class.** Before commit: coordinator code (`scripts_coordinator.py`) and the launch path of runs that count
(`run_step3_full_scoring.sh`). Row B137, `docs/TODO_CONSOLIDATED.md:387`: "It goes to Beta before commit."

**The rulings.** RF = `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored, on VM101).
`RULINGS_b137.txt` in the records folder holds the lead's copy of the lines cited here.

| Ruling | What it says | Where it bears |
|---|---|---|
| RF:494-504 (2026-12-11 08:53) | "Not proven" stops a default run. Can localhost "re-score ALL of that rig's jobs for the run, not only the unfinished ones, so the run finishes proven?" | Why B137 exists |
| RF:508-517 (08:57) | "the manifest records which job went to which machine, a dead rig's results for the run are discarded, all of its jobs are re-scored on a checked machine, and the after-jobs check runs again. It goes to Beta before commit." HIGH; a requirement for switching B109 on; "B137 closes B135" | The whole package |
| RF:586-588 (09:21) | No interim; B137 goes ahead alone after the one-dataset package | Order |
| RF:633-634 (12:11) | "yes to all five recommendations. On 3, if the jobs to re-score would not fit in the 120-minute limit, the run stops." | Fit check (rc 4) |
| RF:2565 (2026-12-19, 12:55 block) | "the 120-minute limit is also enforced while the re-score runs, as a stop ... If the estimate fits and the re-score then overruns, the run stops and says so." | The stop (rc 5) |
| RF:2906-2908 (2026-12-19 7:28 PM) | "B137 seven points: all accepted as written, with two additions. Point 2: the new margin setting is registered ... Point 4: ... record "moving" then "moved", or the reader checks where the file really is; the round's tests kill it at both points." "B137 round 2 is its last round" | Q2 to Q5 |
| RF:2439 (2026-12-18) | M1 order: "... B143 + B144, d4, B137, ..." | Why this package sits on B143+B144 |

The five recommendations of 12:11 are listed on row B137 (`TODO:387`): (1) other draws on a rig stop the run;
(2) cover `--step2-apply on` too; (3) re-score on localhost only, stop if it does not fit; (4) "the after-jobs
check runs again" means localhost and the two history files, not the rigs already accepted; (5) the Telegram text
comes with the next WATCHER change.

Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, at `f74f1af` + B143,
`grep -rliE -- "<term>" S`. Hits read at the line.

| Term | Files | What the hits are |
|---|---|---|
| `B137` | 6 | `TODO:387` (the row); `X-ONE-DATASET` R1 request `:23`, `:207`, `:238` ("recorded later change"), Beta R1 Finding 1 (`:25`, order), Alpha R2 reply `:22`, `:56-62`; `X-U2-DRAW-SOURCE` R2 `:17` (a list of rows). None reviews B137's design. |
| `dead rig` | 3 | `TODO:387`; the one-dataset R1 request; `X-U34B-DESIGN` R1 `:146` (RANGE-MINER worker report, another subject) |
| `re-score\|rescore` | 4 | `TODO`; `CHAPTER_13:1749`, `X-ITEM4C` R1 `:352`, `X-GRADING-LINK` R2 `:188`: other subjects (NPZ, a gate name, a graded file) |
| `rescore_margin`, `accepted_sha256`, `job_nodes`, `subreaper`, `check_step3_history_freshness`, `_pipeline_failure_exit_code` | 0 | New names |
| `history_inputs` | 3 | The one-dataset R1 request, Alpha R2 reply, Beta R1 review: the record B137 now also writes after a re-score |
| `B135` | 4 | `TODO:385` (closed by B137); one-dataset R1 request and Beta R1; `X-U34B-CODE` R1 (another subject) |
| `B143\|B144` | 3 | `TODO:393-394`; Beta's one-dataset R2 Finding 1 and Q5 ("For counted WATCHER use, B143 and B144 remain open"); `X-B150` R2 (a list) |

**Not searched:** the host, the ser8 archives, the private repository, the rigs, project files outside the
repository, `logs/` beyond the cited RF lines.

| Item | Label |
|---|---|
| Discard a dead or unproven rig, re-score all its jobs on localhost, check again, stop if it does not fit | ALREADY RECORDED: RF:508-517, RF:633-634, `TODO:387` |
| The stop while the re-score runs (rc 5) | ALREADY RECORDED: RF:2565 |
| The seven points of round 2 and the two additions (registered margin; "moving"/"moved") | ALREADY RECORDED: RF:2906 |
| B137 on top of B143+B144 (this refit) | ALREADY RECORDED: RF:2439 order; the refit changed no line |
| Where B137 meets B143+B144 (Q1) | NEW: three tests, no clash found |
| A rig's `ready_gone` discarded (it stopped in round 1) | ALREADY RECORDED: owner 2026-12-19 12:55 point 1 (READY_s444a) |
| The margin also taken off in the fit check; one ERROR line also for rc 2 and rc 4 | NEW in s444a ("For the owner" 1, 2); not yet ruled |
| CHANGES A RULING | None open. RF:494-497 ("Not proven" stops a default run) now holds for localhost, mismatch and rewritten; for a rig that is silent, lost its copies or lost its ready mark, the owner himself turned it into discard and re-score (RF:508-512; 12:55 point 1) |

## Where to read it

- **Review clone:** `/home/michael/tfm_worktrees/b137-beta-r1-20261222`. HEAD `e461323be0fd97d46f2c4ff5818bc5bb45d46b2c`, current main, no remote; the package is applied and not committed. The refit was made and measured on `f74f1af` plus the B143+B144 landing diff (READY_s543a). Main has since landed B143+B144 (`019c162`) and later commits; `git apply` of the package on `e461323` was clean, and every file it changes has, in this clone, the sha256 given in the table below (checked by the lead, 15 of 15). The suites were not run again on `e461323`.
  B143+B144 (`b143_landing.diff`, staged) and then B137 (`package_s543a.diff`, not staged) are applied, not
  committed. If B143+B144 has landed when you read this, the clone's base is that commit; B137's lines are the
  same.
- **Records:** `docs/drafts/b137_refit_20261222/` in that clone: `package_s543a.diff` (B137 only, against
  `f74f1af` + B143), `READY_s543a.md` (the refit), `test_s543a_b137_b143_interactions.py` (Q1's three tests),
  `SHA256SUMS`. The build records (READY_s432a, ATTACK_s438a, READY_s444a, SIZE_B137_s269a) are with the lead;
  READY_s444a's sha256 is `d647c74f0668f1dd4bb67076f63aa573f717d8fd4e2b55f96a8bf9ef90500386`.

| File in the clone | Lines | sha256 |
|---|---|---|
| `scripts_coordinator.py` (SC) | 2118 | `b40bfb501075bb082be363adab8ea9f8ef0919422cc34f27f0ac5ad0ad07deee` |
| `run_step3_full_scoring.sh` (SH) | 1650 | `e8fe3a8ea02a548e6354dfce4cf69ee07100c4297cd9a0a47a160a4cef8959cc` |
| `utils/step3_results.py` (SR, new) | 381 | `b29c322b4d770dac584806b5fedda062425ddaa4c50c7ddfb0f2de2763de78c0` |
| `agents/registry/parameter_registry.py` | 597 | `cbad0446eb2ecb2a074b4faa418a7ff9f560823bc48fe654f6cc09bfcaa29416` |
| `agents/watcher_applied_types.py` | 153 | `78a24c1f001e8d7e5342302df2c61ad3634ea93e4e63526332a72aa86d10df32` |
| `agent_manifests/full_scoring.json` (hand-landed) | 144 | `c2ddc1803b954cdc6f556586f81413409555aecddb7a331e622c4c635abdab2a` |
| `tests/test_b137_dead_rig.py` (new) | 1283 | `5c98cfb1a78764d550131c95f980020ab8ddf053539fc91ae715b09ec59cfea9` |
| `tests/test_b137_fix_r2.py` (new) | 779 | `316a061414fb96d44dcf04bca2e6c9f1cf10207444928ecf12b91381f70370ea` |
| `tests/_b137_r2_driver.py` (new) | 87 | `bde15673eaa189737f95a9c976c04bb6bea640029300fa0a0d5913aa4e44a6e7` |
| `tests/attack_s438a/test_attack_s438a.py` (new) | 374 | `e2391633af1e7317aa59e9a0ea51936c2a4ccf42953a7aafc074cacd6fb9a37c` |
| `tests/attack_s438a/_driver.py` (new) | 85 | `87d72584cd57f158c1ca2e361e5a11c97f5baa2c8f8d8a7f3626e54fa83d6946` |
| `tests/test_step3_history_guard.py` | 1286 | `ef79dd863631fc16c466252ad932cc53ffd30d5652d3c6ee328c6a526a18cc65` |
| `tests/test_item4b_input_binding.py` | 1520 | `2832f2066c231c6652a114722d4ab5bd689cef693f375e27e55ffc7aa2a50a2b` |
| `tests/test_step3_stale_chunk_repro.py` | 640 | `f6e24650e7976ba71e18005ad7ce992ff65a10b470d690afd53465026832abad` |
| `tests/test_s50c_c5_c1.py` | 233 | `4ff7b01c797ed2a1ded797440e7e0286e28ca286c0f31b38accfa503ef75a9d2` |

`package_s543a.diff`: sha256 `62610d12688e41e54ff5a23c65861c20bc125ff4c451481ae0811c0db0fdc4b2`, 15 files,
3893 insertions, 85 deletions.

## What was built (plain words)

1. **The job record.** The coordinator writes, per job, which machine was planned, which tried, and which result
   was accepted (`job_nodes.jsonl` and the manifest's `jobs`). Each rig's pulled files go to
   `pulled/<rig>/` first, never straight into the folder the merge reads (SH:922-927).
2. **The decision** (`SR decide`, SR:108; called at SH:1121-1128). After the after-jobs check, a rig (never
   localhost) that is `no_answer`, `copies_gone` or `ready_gone`, or whose files did not all arrive or parse, is
   discarded: its files go to `discarded/` with their sha256. A rig that matched gives only the files the record
   gives it (this closes B135). `mismatch`, `rewritten`, a changed history file and any localhost failure still
   stop the run (SH:1019 keeps them in `R3_NODES`).
3. **The re-score** (SC:1280, `rescore`). All the discarded rigs' jobs are scored again on localhost, once, by
   `scripts_coordinator.py --continue-manifest`. Before it starts, the time it needs is estimated from the
   slowest job localhost scored in this run (else the slowest a rig scored). If that does not fit in WATCHER's
   Step 3 limit less the time used, less the margin, it refuses (rc 4) and the run stops (SC:1357-1371). While it
   runs, a timer stops it the margin before the time left is used up (rc 5; SC:1395-1416). A limit of 0 is no
   limit, as in WATCHER (SH:1140-1141).
4. **The stop** (SC:1486-1612). Re-score jobs run in Step 3's process group, so WATCHER's own kill reaches them.
   The coordinator's stop sends SIGTERM to the job and every process found below it in `/proc` (walked again
   every 50 ms), then SIGKILL after 5 s. A pid is signalled only while its start time matches.
5. **The margin** is a registered setting, `rescore_margin_s`, default 180 s, bounds 0 to 1800
   (`parameter_registry.py:496-512`; manifest `default_params` null; `watcher_applied_types.py:123`; SH:375
   `--rescore-margin-s`). The coordinator reads the registry by file path and records the value, its source and
   the registry's sha256. A value out of bounds is refused (rc 2).
6. **The record of moves.** Every file the re-score moves is written to `job_nodes.jsonl` as "moving" before
   the move and "moved" after it (SC:1471). `SR moves` (SR:283) says where each file really is, from the record
   and the disk; the shell runs it when the coordinator ends in any other way than 0, 4 or 5 (SH:1159).
7. **The second check** (SH:1164-1188). Default mode reads localhost's history copies and both history files
   again after the re-score; any change stops the run. Then `after-rescore` (SR:219) records the
   `accepted_sha256` of every re-scored file and prints one WARNING per discarded rig. The run then merges.
8. **One ERROR line per stop.** In `--continue-manifest` mode the coordinator prints `[B137] ...` lines; the
   shell prints the one `ERROR: [B137] ...` line and exits 3 (SH:1152-1161).

## Evidence

- **Refit.** `package_s543a.diff` has the same changed lines as `package_s444a.diff` (sha256 of all `+`/`-`
  lines equal). 44 of 47 hunks apply at the same line; three hunks of the history-guard test move by 1 or 2
  lines (B143 changed that file above them). No line was written by hand. Checked in a fresh clone: all 15
  files byte-equal to the proof tree.
- **Q1 tests** (`test_s543a_b137_b143_interactions.py`, run in the NEW tree): 3 passed in 39 s.
- **Suites and mutants** (READY_s543a.md, items 3 and 4): 56 suites, each in its own process, on `f74f1af` +
  B143 and on NEW. Every red on NEW is red on the base with the same names (item 4c's G2/G0 gates, the Step 2/3
  endpoint proofs, s293a/s299a pins, the loop-replay files, LW1-LW3 of the grader: all pre-existing). B137's own
  files: `test_b137_dead_rig.py` 94 passed, `test_b137_fix_r2.py` 83 passed, `test_attack_s438a.py` 19 passed and
  2 xfailed; history guard 139 passed (140 on the base: B137 retires one mutant); item 4b 35/35 gates, 33/33
  mutants. B137's 35 round-2 mutants, its 43 shipped ones and the history guard's 93 are all killed.
- **The margin's default** rests on s444a's measurements (READY_s444a point 2): the tail after a re-score
  51.6 s at 100k rows, 33.6 s at 50k; the stop's path at most 5 + 2 + about 1 s; 395k rows extrapolated to
  about 150 s, not measured.

## Questions

Answer each with `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION` or `NEEDS EVIDENCE`.

**Q1. B137 on B143+B144.** (a) Step 3's B137 stops all exit 3; B143's CLI turns a halted step's code 3 into
exit 1 (`agents/watcher_agent.py:5149-5155`), so it is not read as "loopback start refused". (b) A run that B137
finishes by a re-score publishes B144's history record for the exact aggregate, and
`check_step3_history_freshness` (`watcher_agent.py:1411`) then calls it fresh. (c) A B137 stop leaves no
aggregate and no record (B143's start removal, SH:134-136, and its EXIT and signal traps, SH:121-133), so an earlier fresh
pair is not left behind. Find a path where the two disagree: a stop that leaves a fresh record, or a finished
re-score that is called stale.

**Q2. The process-tree stop** (item 4). Can a re-score job's process outlive both the coordinator's stop and
WATCHER's `killpg` (`watcher_agent.py:3803-3806`) other than as Limit 1 says? Is the start-time check on a
pid enough against pid reuse?

**Q3. The margin.** 180 s by default, taken off both the fit check (rc 4) and the stop (rc 5). Is the default
supported by what was measured? Is taking it off the fit check right, rather than only off the stop?

**Q4. The record of moves.** "moving" then "moved", and the reader checks the disk (RF:2906 allowed either; both
were built). Is there a kill point where `SR moves` gives a wrong place or a wrong sha256?

**Q5. `accepted_sha256`** for re-scored jobs (SR:226-246). Does it give the re-scored files the same proof as
the first pass's `decide`? A missing file stops the run; is anything else that should stop it let through?

**Q6. What is discarded and what still stops** (item 2). Is any state let through as "discard and re-score"
that RF:494-497 or recommendation (1) wants stopped? Is `history_inputs.matched: true` after a re-score
accurate: every machine whose rows were merged was read again and matched?

**Q7. One ERROR line** (item 8). In the re-score the coordinator's refusals (rc 2, rc 4) and its overrun (rc 5)
print no `ERROR:` line; the shell prints one. Run by hand with `--continue-manifest`, only the exit code says it
failed. Acceptable?

**Q8. The registration** (item 5). The registry is loaded by file path (to avoid importing WATCHER), with no
fall-back number. Is `agents/watcher_applied_types.py` the right place for the allowlist entry, or should the
manifest key go?

**Q9. Anything else** in this diff that should hold the commit.

## Stated limits (say if any is wrong)

1. **A job process that leaves the job's process tree escapes the coordinator's stop.** A process whose parent
   ended before the stop (a double fork, a daemon) is re-parented away and not found. If it also started its
   own session, WATCHER's kill of Step 3's group does not reach it either. It can hold the job's output pipe
   (12.7 s for a stop due at 1 s) and write a result file after the set-aside. Two strict xfails hold it
   (`tests/attack_s438a/test_attack_s438a.py`). The real worker calls no setsid and starts no daemon
   (`full_scoring_worker.py`, by grep); its libraries were not checked. A child subreaper
   (`prctl(PR_SET_CHILD_SUBREAPER)`) would close it; not built.
2. **The margin's default** rests on two synthetic sizes (50k and 100k rows) on VM101 under shared load; 395k rows
   is extrapolated; rigs and a real 120-minute run were not measured.
3. **The time between WATCHER's own clock and the shell's start** is not counted (milliseconds, not measured).
4. **The Telegram text** for a run finished without a rig is not built (recommendation 5: the next WATCHER
   change). Until then the WARNING line and the manifest are the only record.
5. **WATCHER does not hand its limit to Step 3.** Step 3 reads `WatcherConfig` itself (`SR limit-s`, SR:202). A
   limit changed in a running WATCHER is not seen.
6. **Four comments** cite `agents/watcher_agent.py:3768` for "a limit of 0 is no limit" (SH:1137, SR:25,
   SR:214, `tests/test_b137_fix_r2.py:485`). With B143 that rule is at `:3792-3794`. Comments only; not changed
   by the refit.
7. `run_step3_full_scoring_v2.sh` (old) is not touched and not tested.

## Not asked

B143+B144 themselves (their own review), the one-dataset guard's rules other than where B137 turns them, the
Telegram text, B109's switch-on, rigs and GPUs, and any hit rate.
