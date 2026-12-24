## Prior record

Base: `684a012` (first command, `git rev-parse --short=7 HEAD`). Searches, from the worktree root:

- `grep -rnl -E 'agent_halt|TFM_WATCHER_HALT|clear_halt|clear-halt|create_halt|KillSwitch\('` over `*.py *.sh *.service *.json *.timer *.yaml`, whole tree.
- `grep -lE 'agent_halt|B97'` in `docs/TB_RULING*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`: hits only in Chapters 10 and 12 and their audits. Chapter 12 read at `:780-800` and `:1383-1396`; the others not opened.
- `grep -nE 'agent_halt|B97|clear-halt'` in `docs/PROJECT_FILE_CATALOG.md`, `docs/BACKLOG.md`, `docs/LEADS.md`: no hit.
- `grep -rlE 'agent_halt|B97' docs/exchange`: 5 files, not opened. `docs/TODO_CONSOLIDATED.md` for B97, B119, B137, B173. Strategy v1.4a for item 45.
- Read whole: the package diff, `READY_lg45.md`, the runbook, `ATTACK_l039a.md` and its probes. `delta_since_lf45.diff`: all but its last lines, which are new tests also in the package diff.

| Finding | Label |
| --- | --- |
| GAP 1 (a clear and a set at once) | ALREADY RECORDED (l039a BREAK 1; READY, brief point 3). How often, and when the flag goes, is NEW |
| GAP 2 (Chapter 13 loads WATCHER with nothing set) | NEW |
| GAP 3 (a reason that cannot be read is lost by a failed clear) | NEW |
| GAP 4 (failed clear on a disk gone read-only) | ALREADY RECORDED (l039a GAP 1; READY, brief point 6) |
| GAP 5 (read-only folder leaves a stop nowhere) | ALREADY RECORDED (l039a GAP 2; READY) |
| GAP 6 (two settings) | ALREADY RECORDED (l039a BREAK 2; READY) |
| GAP 7 (what the tests do not catch) | NEW, except the alert (l039a fault 17; READY) |
| GAP 8 (alerts, second reason, Gate 12 reason) | ALREADY RECORDED (l039a GAP 5, 8, 9; READY) |
| NIT 1, 2, 3 | NEW. NIT 4: ALREADY RECORDED (l039a NIT 3) |

Nothing here changes a ruling. Not searched: the host's service settings, SER8, VM101, the private repository, `logs/` rulings, the off-tree packages of items 27, 54, 58, B119 and B173, project files outside the repository.

# Delta attack on item 45, package lg45

**No BREAK. With the setting on, a stop in the lasting place survives the simulated reboot, and nothing but the module clear lifts it.**

- 0 BREAK, 8 GAP, 4 NIT. No process was stopped for memory; the highest peak was 994 MB.
- Inputs: `sha256sum -c --quiet SHA256SUMS_lead` gave rc 0.
- The package applies on `684a012` with rc 0, `--whitespace=error-all`, no text refitted. All 12 files have the hashes in the READY. The earlier package plus the delta gives the same 12 files.
- Nothing here measures hit rate.

"The setting" is `TFM_WATCHER_HALT_PATH`. "The old place" is the `/tmp` flag; in every probe it was a private file.

## The second attack, finding by finding

| l039a | Now | Shown by |
| --- | --- | --- |
| BREAK 1, a stop set during a clear is told as set and is gone | **Changed**: no longer in the 150 same-moment rounds; the moment the READY names is left | `q3_lost.out` parts 5, 6; `r3_when.out`; GAP 1 |
| BREAK 2, told as set, gone after a reboot | **Fixed** for `create_halt()`; a shell without the setting is now warned by `--halt`; a shell with another path is as before, stated | `r4_writers.out`; GAP 6 |
| BREAK 3, combined clear refused with nothing set | **Fixed** | `r2_pairs.out`, `q2_equal.out` |
| GAP 1, failed clear loses the reason | **Fixed** for a readable reason; read-only disk not fixed, stated | `q3_sync.out`, `r6_clearfail.out`; GAP 3, 4 |
| GAP 2, read-only folder | Not fixed, stated | `q3_lost.out` part 4 |
| GAP 3, a clear of the old flag only does not say so | **Fixed** with the setting on. From a shell without it, still not said, stated | `q4_clears.out`, `r4_writers.out` |
| GAP 4, runbook states | **Fixed** | `r5_runbook2.out` |
| GAP 5, alerts | Not fixed, stated: 1, 720, 120 as before | `q3_lost.out` part 7 |
| GAP 6, new test file red outside `/tmp` | **Fixed**: 59 of 59 under `/tmp`, `/var/tmp` and a path with a space | below |
| GAP 7, 9 of 31 faults missed | **Fixed** but for the alert, which the brief allowed: 30 of 31 | `p12_old.out` |
| GAP 8, GAP 9 | Not fixed, stated | `q2_gate12.out` |
| NIT 1, NIT 2 | **Fixed** | hashes above; `r2_pairs.out` |
| NIT 3, NIT 4 | Not fixed, stated | `r5_runbook2.out`; `kill_switch.py:59` from source |

Two probes of l039a could not run: `p3_race.py` and `p4_again.py` need the first attack's own files, which are not in the inputs. The end of `r4_writers.out` replaces the first: a step still starts if the stop lands between check and start, and the next start refuses, the same on both trees. The second has no replacement.

## GAP

1. **A clear that is already running can still remove a stop that was just told as set.** `r3_when.out`, starts spread at random over 5 ms, one writer, 1,200 rounds:

   | Told "set", flag gone | Main | Package |
   | --- | --- | --- |
   | Flag already gone when the set returned | 43 | **0** |
   | Clear began before the set returned, removed the flag after it (median 0.3 ms later) | 29 | **80** |

   - The moment the READY names (last look to printed line) lasts 9 microseconds in the median, 46 at most in 200. It was not hit in these 1,200 rounds. By exact steps, 10 lines lie in it (`r3_race.out`).
   - Same start moment, 150 rounds each: one writer 0 and 0; three writers 0 and 3. Clear killed at random, 300 rounds: 16, of which 8 by a clear that was killed only after it had removed the flag.
   - What people see: the setter reads "Durable halt confirmed", the clearing person reads "Shared halt clear confirmed", and nothing says that a newer stop was lifted. The service runs. `agents/safety/kill_switch.py:520-522`, `:527-558`.
   - The runbook asks to pause writers during a clear. With that, it cannot happen.
2. **With nothing set, Chapter 13 now loads all of WATCHER at its first stop check.** `r8_fresh.out`, `r8_ch13.out`; `chapter_13_orchestrator.py:267`. No row in the READY names it.
   - 608 modules instead of 383, one more log line ("Dispatch methods bound to WatcherAgent"), about 250 ms once.
   - If that import fails, the check raises. Main answers and works on. From source, the daemon then logs "Daemon error" and waits, so it stops grading draws; it does not run past a stop.
3. **A reason that cannot be read is lost when the clear fails.** If the text is not UTF-8 or the file is not readable for this user, and the sync fails, the flag is put back empty. The stop stands. `r6_clearfail.out` (4 of 40 cases); `kill_switch.py:540`, `:549`.
4. **Failed clear on a disk that goes read-only at that moment:** no flag is left and a fresh process runs. The person is told "FAILED" and to keep the services stopped.
5. **Read-only state folder:** a stop set by a machine is told as failed and stands nowhere; a restarted service runs. The old place is not tried.
6. **Two settings.** A stop from a shell with another path is told "Durable halt confirmed" and the service runs. A stop from a shell without the setting is gone after a reboot; `--halt` now says so, `create_halt()`, an escalation and B109's stop do not, as on main.
7. **Three of 25 new faults are not caught, and six are caught only by a copied text.** The six are the "nothing set" messages and the exit code. `test_why_report_flags.py` pins those lines word for word; no test runs them. My own runs on both trees show that they are equal today, except that exit code and message, which the READY names.
8. **Carried over, all stated:** an alert at each restart (720 an hour at one restart every 5 seconds); a second stop's reason is dropped; Gate 12 with nothing set hides the reason.

## NIT

1. The combined clear with the setting on says "must be used alone after the lead logs the clear" but does not give the module command (`agents/watcher_agent.py:5399`). `docs/CHAPTER_12_WATCHER_AGENT.md:791` and `:1391` still show the one-line form, which is refused once the setting is on. Neither the runbook nor the READY says so.
2. The runbook's "set the stop again" does not say to use the logged reason. Its only `--halt` example writes "Legacy WATCHER halt migration".
3. The changed line of `test_gate12_cleantree_admission.py` (`W-ADMISSION-FIRST`) passes here, but the file is red on both trees: 11 cases need `/home/michael/gate12_attempt3_20260810_200824`, which is not on this machine.
4. If the `.quarantine` name is taken, `mv` exits 0 and moves nothing. The runbook's own check then still refuses.

## Nothing set is main

- **Options:** all 52 forms of the options that `main()` accepts, alone, in every pair, and together with `--clear-halt --halt t`: 1,430 command lines, 1,852 runs per tree. 1,548 equal. The other 304 differ in one sentence only: "A reboot can clear this legacy halt." The READY names it.
- **`--clear-halt` with another option:** 51 runs clear the flag and go on, on both trees. This includes the forms at Chapter 12 `:791` and `:1391`.
- **Entry points:** 18 entry points in 6 flag states, 648 fields: 621 equal, 27 different, all in the rows below.

| READY row | READY says | By run |
| --- | --- | --- |
| Gate 12, flag standing | differs | differs, refuses before any launch |
| `--clear-halt` with another option | restored | **restored** |
| `--clear-halt` alone | restored | **restored** |
| `--halt ""` | restored | **restored** |
| `--halt` or `--clear-halt` that fails | differs | differs: one line, exit 1. `--clear-halt` with a folder at the path; `--halt` also with an unreadable flag |
| Escalation and B109 messages | restored | **restored** (Telegram, banner, log). The resume text from source, and the B109 file is green |
| `halt_status` in the decision log | restored | **restored** |
| `--halt` warns of a reboot | differs | differs |
| Chapter 13 loads WATCHER | **not named** | differs (GAP 2) |

**Off is off: no, but for these four.** Every other output, exit code and message I compared is equal.

## The setting on

`r4_writers.out`. "Service" is a fresh process with the services' own setting.

| Writer | Shell with the setting | Shell without | Shell with another path |
| --- | --- | --- | --- |
| `--halt`, `create_halt()`, escalation, B109 | told lasting; refuses now and after the reboot | refuses now, **runs** after the reboot; only `--halt` warns | told lasting, at the other path; service **runs** |

- `clear_halt()` and the by-file clear never lift the lasting flag: four settings tried, one with the old flag as a link to the lasting one.
- The test for the four hand-run scripts' own lines is green. `run_soak_c.sh:184` removes only the old flag (from source).
- Seven entry points in all states: the output is the same as in the second attack (`q1_matrix.out`).

## A clear that fails

`r6_clearfail.out`, 40 cases. In every case the person is told FAILED, and no case says "cleared" while a flag stands.

| Step that fails | Lasting flag after it | Message |
| --- | --- | --- |
| Removing the flag | stands, same text | right |
| One sync, or every sync | stands, same text; empty if it was not readable (GAP 3) | right |
| Sync, then the disk is read-only | gone (GAP 4). If an old flag stood too, the lasting one still stands | right |

A flag that is put back has mode 0600, whatever it had before.

## The runbook, line by line

`r5_runbook2.out` runs its command blocks from the file itself. Each does what it says: migrate, check, clear, the move for a link, a folder and a pipe, a missing folder, a read-only folder, a replacement folder, a folder that cannot be listed, four wrong settings, and the roll back read by main. The `systemctl` line was not run.

After a missing or replaced folder the check says "No halt file present" until the stop is set again. The runbook orders that step.

## Suites

`suites.out`.

- **New test file:** 59 passed with the temporary folder under `/tmp`, under `/var/tmp`, and under a path with a space.
- **Green on the package, 29 more files:** safety and follow-up repairs; s451a, s467a, s478a, s488a; b143_b144; why_report_flags; dispatch_nollm; fixes_r14; retries_zero; applied_record; loop lane A (30); B109 (219); old_vmap_guard; flag_model_binding (60); both B35 files; the gate files apply, attack_apply, attack_res, a42d, backup_race, failopen, fixpass_s109e, fixpass2, fixpass3, loop_hook and blind, with their usual folder.
- **Red on both trees with the same names:** `test_loop_wiring.py` (5; this machine's host name is not the one the settings name) and `test_gate12_cleantree_admission.py` (NIT 3).
- **Not run:** `test_stage4_miner_launch.py`, `test_beta_relay.py`, `test_s172_run4_routing_patch.py`, `test_why_report_auto.py`, `test_step1_search_record_stage1.py`, `test_io_apply.py`, for the reasons in the second attack.

Fixed paths: no test file I ran names `/home/michael/distributed_prng_analysis`. That folder was covered by an empty one in every run. The names `daily3`, pointer, ledger and seal were searched; a sample of the hits was looked at, and the source lines that place them in made folders are those the second attack read and listed. I did not read each of them again.

## Planted faults: 22 of 25 new ones caught

`p12_new.out`, `p12_new2.out`. Control sets green. "Pin" is the copied text in `test_why_report_flags.py::test_argv_builders_unchanged`; other names are in `test_watcher_halt_persistence.py`.

| # | Fault | Caught by |
| --- | --- | --- |
| 1 | Put-back: folder synced before the reason is written | `test_failed_clear_preserves_reason_or_reports_read_only` |
| 2 | **Put-back: folder never synced** | **no** |
| 3 | Set: last look gone | `test_clear_during_final_set_sync_cannot_be_confirmed` |
| 4 | Failed put-back only logged | `test_failed_clear_preserves_reason_or_reports_read_only` |
| 5 | `create_halt()` takes the old place | `test_noarg_set_and_legacy_only_clear_messages` |
| 6 | Clear of the old flag does not mention the lasting one | `test_hand_run_clear_line_leaves_durable_halt` |
| 7 | **Nothing set: that text is printed too** | **no** |
| 8 | Clear does not report a flag that came back | `test_clear_reports_flag_that_reappears` |
| 9 | Failed set no longer holds the process | `test_failed_set_latches_even_after_folder_is_repaired` |
| 10 | **Folder that cannot be listed is accepted** | **no** |
| 11 | Set does not take over the old reason | `test_legacy_keeps_reason_until_confirmed_clear` |
| 12 | Nothing set: escalation Telegram has the new text | pin |
| 13 | Nothing set: `halt_status` logged | pin |
| 14 | Nothing set: banner has the new text | pin |
| 15 | Nothing set: B109 Telegram has the new text | pin |
| 16 | Nothing set: resume text is the new one | pin |
| 17 | Nothing set: combined clear refused | `test_unset_cli_preserves_main_flow` |
| 18 | Nothing set: `--halt ""` writes a flag | same |
| 19 | Nothing set: reboot sentence gone | same |
| 20 | Nothing set: failed `--halt` exits 0 | pin |
| 21 | Nothing set: WATCHER goes on after `--halt` | `test_unset_cli_preserves_main_flow` |
| 22 | Failed escalation logged as written | `test_failed_escalation_still_alerts_without_settlement` |
| 23 | Gate 12 goes on after a refusal | `test_gate12_barrier_refuses_before_stub_launch` |
| 24 | Loop does not read the lasting stop | `test_reader_matrix_on_flag_added_after_first_check` |
| 25 | Chapter 13 does not read the lasting stop | same |

The second attack's 31 again (`p12_old.out`): 30 caught; the alert (17) is not.

## Withdrawn test

None. `grep -nE 'counted test|commitments|independent schedule|governing commitment|uncounted'` over `pkg/` gave no hit.

## Is the READY true as worded

True: hashes, hunk lines, the source lines I looked up, patch and delta claims, five restored rows, the eight mutants, zero losses with one writer in the two 150-round trials, the limits carried forward.

Not true, or true only in part:

- The table of differences with nothing set: Chapter 13 is missing (GAP 2).
- "The restored flag remains visible when all injected syncs fail": true; not said that an unreadable reason comes back empty (GAP 3).
- "This reproduces the remaining observation-to-confirmation window": true, but in ordinary timing the common case is a clear that began earlier and removes the flag after the message (GAP 1).
- "A whole-file run under `/var/tmp` was blocked": no longer open, it is green here.
- `Base: c7f34e3`: main is `684a012`. Hashes and lines still hold.

## What is left, for the advisor

The last fix round is used up. "On purpose" means the builder or the READY chose it.

| What is left | Line on this base, package applied | Accident or on purpose | State / cut / rule |
| --- | --- | --- | --- |
| Running clear removes a stop just set | `kill_switch.py:520`, `:527` | on purpose (no lock) | state; the runbook already says to pause writers |
| Chapter 13 loads WATCHER with nothing set | `chapter_13_orchestrator.py:267` | accident | state it in the READY |
| Unreadable reason comes back empty | `kill_switch.py:540`, `:549` | accident | state |
| Failed clear on a read-only disk leaves no flag | `kill_switch.py:549-552` | on purpose, reported | state |
| Read-only folder: the stop stands nowhere | `kill_switch.py:506` | on purpose | state |
| Shell with another or no setting | `kill_switch.py:585`, `watcher_agent.py:5397` | on purpose | state; one value for all, at the cutover |
| Stop between check and start | `watcher_agent.py:4427` | as on main | state |
| Messages with nothing set have only a text pin; faults 2, 7, 10 | `tests/test_watcher_halt_persistence.py` | accident | state |
| Chapter 12 one-line form, once the setting is on | `docs/CHAPTER_12_WATCHER_AGENT.md:791`, `:1391` | accident | state in the cutover note |
| Alerts at each restart, second reason, Gate 12 reason, `mv` | `kill_switch.py:126`, `:139`, `:167`; runbook `:46` | on purpose | state |
| Gate 12 no longer clears; a person clears first | `gate12_launch.sh:83`, `:94` | on purpose; changes main with nothing set | rule: the owner lands it knowing this |
| `--halt` or `--clear-halt` that fails: one line, exit 1 | `watcher_agent.py:5420` | on purpose | state |
| Until the owner picks a path, a reboot still clears every stop | `kill_switch.py:37` | on purpose | rule: the path is the owner's choice |

## The smallest part that does the job

From reading; I built no smaller package. The requirement: a stop survives a crash or reboot, and only a person clears it.

| Hunk | Needed | Why |
| --- | --- | --- |
| `kill_switch.py` path setting, both paths read | yes | the gap itself; old flags still block |
| `kill_switch.py` flag first, syncs | yes | the incident was a crash |
| `kill_switch.py` refusal of volatile and relative paths | yes | a wrong setting would bring the gap back |
| `kill_switch.py` refusal on lookup errors | partly | a missing folder must not read as clear; the file-type rules go further |
| `kill_switch.py` last look after a set | no | narrows a race the runbook already avoids; two lines |
| `kill_switch.py` alert, repeat filter, hold after a failed write | no | reporting and failed writes only |
| `kill_switch.py` clear of both, old first | yes | else one is left behind |
| `kill_switch.py` put-back and its order | no | failed clear only |
| `kill_switch.py` `create_halt()` follows the setting | yes | else a stop is lost at a reboot |
| `kill_switch.py` `clear_halt()` keeps to the old flag | yes | scripts must not lift the lasting one |
| `kill_switch.py` text after a clear of the old flag only | no | wording, useful |
| `walk_forward_gate_io.py`, `chapter_13_orchestrator.py` | yes | each has its own copy of the path |
| `watcher_agent.py` config default, `--halt` path, by-file rule, start text | yes | writers and clears |
| `watcher_agent.py` clear must stand alone, setting on | no for a reboot | serves "only a person clears" |
| `watcher_agent.py` `_safety_ok`, `_write_shared_halt`, `halt_status`, new texts | no | wording and failed writes |
| `watcher_agent.py` reboot sentence and one-line error, nothing set | no | wording; the only CLI differences from main |
| `watcher_agent.py` B109 check, `watcher_dispatch.py`, `watcher_loop.py` | only to read both paths | they already follow the switch's path |
| `gate12_launch.sh` no clear | yes | a machine cleared the stop there |
| `gate12_launch.sh` early check | no, useful | WATCHER refuses later, but with the fleet up |
| Runbook, new test file, the three test edits | yes | cutover, clear, and lines the package moved |

## How this was run

- Two trees from `git archive HEAD` in one folder under `/var/tmp`, one with the package. For tests that read history I ran `git init` in both, with the objects bound read-only. No commit, branch, clone, remote, config or stash command.
- Every probe and suite except `q3_full.sh` ran through `box.py`: private `/tmp`, no network, the live repository folder covered, inside this job's own 4 GB cap, with a stop at 3 GB. `q3_full.sh` used its own small filesystem and a made-up old path. The real `/tmp/agent_halt` was not written, read or cleared; it did not exist before or after. No notifier ran, and it is not installed here.
- A probe passed `--run-pipeline` to `main()` inside a process where WATCHER, the loop and every launch were replaced by recorders. No step ran.
- One test process at a time (a lock that fails at once).
- **Not as ordered:** one call with seven race probes passed the tool's 120 s and the tool moved it to the background by itself. I waited for it before I started anything else. One probe I tried in the meantime was refused by the lock, and I ran it again.
- First tries that failed and were repeated: three calls with a wrong path; `r3_race.py` in one piece (time limit); its part with killed clears hung on the probe's own queue and was replaced by `r3_when.py`; `q3_full.sh` without the Python environment.
- After the faults, all 12 package files in the tree were equal to the package again.
- Clean-up: the scratch folder with both trees is removed, and seven `/var/tmp/s38u3_wl_*` folders that my run of `test_walk_forward_gate_loop_hook.py` made. Nothing of mine is left there.

## Answer

Ready for review: yes. The three BREAKs are closed, one of them down to a stated limit. Before landing, the READY needs one line on Chapter 13 (GAP 2), and the owner needs to know that Gate 12 no longer clears a stop.
