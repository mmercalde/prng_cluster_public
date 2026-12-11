# ATTACK 6 s220a on B109 fix round 5 (s216a) (2026-12-10, base 3f1d274)

## Prior record

**Searches run**
- `READY_s216a.md` and `ATTACK5_s211a.md` (this folder), read in full. The round-5 code was read in the parts `READY_s216a.md` lists, plus `run_pipeline` and the command line
- `/bin/grep -rlE "B109|step1_loopback|take-over-window"` over `docs/PROPOSAL_*`, `docs/TB_RULING*` (covers the requests), `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/PROJECT_FILE_CATALOG.md`, `docs/exchange`: the same three exchange files as before, two on B94 and one on R22 (not read)
- `docs/TODO_CONSOLIDATED.md`, the lines that name B109 (only their start)
- Main tree `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, the lines on the cooldown (`:42`, `:165-199`)

| Item | Label | Record |
|---|---|---|
| No cooldown for B109 | ALREADY RECORDED | Ruling file `:189-199` (owner 18:52: B129 only) |
| A WATCHER that was taken over goes on and can halt | ALREADY RECORDED | `READY_s216a.md`, Limits 4 |
| The option is not checked against a working process | ALREADY RECORDED; that it can hit a process the text never named is NEW (BREAK 2) | `READY_s216a.md`, "Idle daemon" |
| Two tests out of date, please confirm | ALREADY RECORDED; my answer is in section 4 | `READY_s216a.md` |
| BREAKs 1, 3, 4 and 5, the surviving mutants, the cause of the unstable test | NEW | |

**Not searched:** the host, ser8, the private repository.

## Verdict

**Ready for Beta as a build that lands with the switch off. Not ready to be switched on.**

- Switch off equals main in every case: the 40, the 51 and my own 20 (each under two policy files).
- No red test matters with the switch off.
- The six round-5 fixes hold for the cases they were built for. I found five new breaks. All need the switch on, and all are low.
- 14 of my 16 mutants pass every gate of the build. At least six of them change behaviour, so the new code is less well guarded than the builder's list suggests.

Nothing here measures hit rate.

## 1. Applied work

The diff applied cleanly to 3f1d274. The hashes of the code, policy, test and attack files match `READY_s216a.md`. I did not check the hashes of its logs.

## 2. BREAKs (all with the switch on)

Line numbers are `agents/watcher_agent.py`. Tests are in `attack6_s220a.py`. All five were red in three runs out of three.

| # | Break | Severity | On round 4 |
|---|---|---|---|
| 1 | A good window can be thrown away as "Step 3: 0 own survivors", though Step 3 never ran for it | Low, rare | Halted with a true text. **New in round 5** |
| 2 | `--take-over-window` can take the window from a WATCHER that the refusal never named and that is working | Low to medium | Option is new |
| 3 | After a full disk in a process that lives on, the next start is refused, against that process's own text | Low | Looped back. **New in round 5** |
| 4 | The refusal says "no step was started, no search closed or opened" after the run did both | Low, a gap of about 1 s | Not run |
| 5 | For a window of a shorter run, `--start-step` 4 or 5 does not lift the block, and says nothing | Low | Option is new |

**1. Good window thrown away** (`:4073`)
1. WATCHER is killed during Step 1. Step 1 runs in its own session and goes on.
2. Meanwhile a person runs Steps 2 to 5 with the switch **off**. They pass on the older survivors.
3. Step 1 ends and publishes 60 own survivors.
4. The next start with the switch on sees Steps 2 to 5 "passed after the note". It counts Step 3, finds none of the 60 scored, closes the search and loops back.

- This costs one of the three loop-backs, and the text gives a false reason.
- The same story with the switch on for the hand run is right: it halts with a text. So is the case where Step 1 is run again by hand instead.
- **Minimum fix:** in this path, if Step 3's file holds none of the window's survivors, halt with the text "not scored yet" as before, and do not loop back.

**2. The option names no process** (`:4032`, `:3935`)
- The refusal names process P. P ends before the person acts, and D takes the window and is in Step 4. The person's command still takes it, writes a halt file, and D stops.
- A second hand run with the option takes the window from the first one in the same way, without a word.
- **Minimum fix:** `--take-over-window PID`, refused if the window now belongs to someone else. The refusal text can print the full command.

**3. Full disk in a living process** (`:1122`, `:4039`)
- The disk fills after `window_failed` was noted. The run halts, but the line that frees the window cannot be written, so the process stays the "handler".
- Its text says "a window that was not judged is then taken up". The next start is refused instead.
- `READY_s216a.md` fix 3a says a WATCHER that halted blocks nobody this way. That is not true here.
- The refusal does say how to go on, so nobody is stuck. Today a WATCHER lives on after this only as a daemon in test mode.

**4. Untrue refusal text** (`:3979`)
- After a loop-back, WATCHER sleeps 1 s before it notes the new search. If another start notes it first, the first one is refused although it ran Step 1 and replaced a search.
- It then counts as "no step ran": exit code 3, and an approved request stays pending and would run again.

**5. Shorter range** (`:3933`)
- The window of a run from Step 1 to 3 has an idle WATCHER. The text offers "`--start-step` 2 to 5". With 5, Step 5 runs, the option does nothing, and the next start is refused again. With 2 it works.

## 3. The brief's questions

### The six fixes

| Fix | Result |
|---|---|
| 1. Hand run and a thin window | Holds. 12 combinations (start at 2, 3, 4, 5; by hand, by approval, with the option), each with the shortage at Step 1 and at Step 3 |
| 2. Halt for another reason, same process twice | Holds after a halt file, a SIGTERM stop and an exception |
| 3a. Second start during a loop-back | Holds, except BREAK 3 |
| 3b. Refused start keeps the request | Holds. The wording can be wrong (BREAK 4) |
| 3c. Race between a hand run and a new start | Holds |
| 3d. Wrong text for system errors | Holds |

**A side effect of fix 1:** while a hand run works on with a window it left open, a start from Step 1 is no longer refused. Both then run on the same files. Round 4 refused it. A hand run that has no window never blocked anyone, so this is not a new kind of risk.

### The option

| Question | Answer |
|---|---|
| Can WATCHER, a daemon, a trigger or a request file use it? | **No.** I put the word in the request file, the policy file and `--params`, and used it with `--approve`: all refused. With `--daemon` it is ignored. No other tracked code names it. Any program that starts the command line with the option counts as a person |
| Can two hand runs both take the window? | **Yes,** one after the other. The last one counts, and its pass settled the window. At the same moment: one new search only |
| Daemon alive and in the middle of a step | The text forbids it, and WATCHER does not check. **Enough survivors:** halt, the daemon stops after its step. **Too few:** a new search, the hand run finished it, then the daemon halted and left a halt file. The window was never lost |
| Is the refusal text true, and does it say how? | It says how, and the commands work. It is untrue in BREAKs 4 and 5 |
| Is it said when the option does nothing? | No. With the switch off only `--help` says so |

### The extra halt

It is gone. Ten cases (WATCHER killed before Step 2, 3, 4 or 5, finished by hand with the switch off, in one or two pieces): no halt, no text, one `window_settled` line, and the next two starts run normally.

### Switch off equals main

| Set | Result |
|---|---|
| The 40 cases | 40 of 40, both controls behave |
| The fifth attack's 51 | 51 of 51 |
| My 20 new cases, each under two policy files | 40 of 40, and a control that must differ does |

- My cases go through the real command line where they can. They include the new option, `--approve`, `--explain`, the approval poll, and round 5's own lines already in the log.
- Compared: child commands, files and their content, texts, halt file, ledger row counts, log, console output, errors and exit codes.
- **The one known difference stays:** an unusable policy file adds one ERROR line.

### The limit

- With the shipped section and only `mode` set to on, seven starts whose windows all failed gave exactly 3 loop-backs, also with the option each time.
- No cooldown exists, as the owner ruled. Three failing windows in one run were followed by the fourth at once.

## 4. The two tests called out of date

**`attack3_replacement_s216a.py`: accept it. It is as good as the old test, but both are weak.**
- The old test can no longer run as built: it needs both starts inside the ledger, and fix 3a refuses the second one before that.
- The replacement keeps the same requirement. But it stays green when I remove the one-winner rule from the ledger, the two refusals, or all three. The old test on round 4 also stayed green when I took out the ledger rule and the refusal that existed then.
- **So neither test proves the protection.** The gates `g_one_winner` and `g_second_start_during_a_loop_back` do; their mutants are red. Do not count the replacement as proof.

**`test_passed_by_hand_with_switch_off_halts_once`: agree, it can be dropped.** It asks for the halt that was removed on purpose. The older test of the same case is green, and so are the ten cases above.

## 5. Red tests, sorted

(a) matters only with the switch on and is recorded as open. (b) matters with the switch off. (c) is out of date.

| File | Red | (a) | (b) | (c) |
|---|---|---|---|---|
| Attack 1 | 6 of 67 | 5 | 0 | 1 |
| Attack 2 | 12 of 90 | 5 | 0 | 7 |
| Attack 3 | 11 of 52 | 9 | 0 | 2 |
| Attack 4 | 11 of 158 | 10 | 0 | 1 |
| Attack 5 | 0 of 92 | 0 | 0 | 0 |
| Replacements s204a | 1 of 2 | 0 | 0 | 1 |
| **Total of the older files** | **41** | **29** | **0** | **12** |
| This attack | 5 of 72 | 5, all new | 0 | 0 |

- The counts equal the builder's.
- The (c) test of attack 1, `unparseable_policy_same_as_main`, is the only red one that runs with the switch off. It is red because of the extra ERROR line named above. As in `ATTACK5_s211a.md`, I do not count it as (b).

**The build's own file** passes 219 of 219. **Twelve of the 19 other suites** were rerun: 9 pass. The same 3 as before are red (`test_pwc_backup_stage3`, `test_seed_domain_cursor_amendment`, `test_s172_miner_seed_start`), with the same failing gates on clean main.

### The timing-dependent test

**`test_fact_stop_after_last_check[sleep-…]`** in `attack2_s187c.py`. **The race is in the test. I found none in the code.**
- The test stops WATCHER at the first `time.sleep` of the process and assumes that this is the one after the loop-back.
- Python's own wait for `git` also calls `time.sleep` if git has closed its output but not yet ended. The stop then comes earlier, before WATCHER's last check.
- WATCHER then does the right thing: it opens no search and starts no child.
- With a `git` that ends slowly I got the builder's symptom (the old search is `open`, not `closed`). With the normal one it was green in five of five runs here.

## 6. My mutants

16 mutants of round-5 lines, none from the builder's list, each against all 78 gates: **2 red, 14 survive.** Because that is many, I checked the runner: three of the builder's mutants are red in it, and unchanged code is green.

| Survivor | Meaning |
|---|---|
| "Step 3 counted" is noted though it never ran | **Matters:** a good window is thrown away, as in BREAK 1 |
| The person's word also holds for later windows of the run | **Matters:** the run takes a working WATCHER's window |
| Only the last refused request is remembered | **Matters:** with two requests the texts repeat |
| Search complete, nothing published, steps passed: silent | **Matters:** a window ends without a word |
| A `proceed` of any WATCHER counts as passed | **Matters:** red in an attack-5 test, no gate |
| A window left open stays with the hand run | **Matters:** other starts are refused while it lives |
| A halt does not release a failed window; anybody's halt does (2) | No test of mine or of attack 5 tells them apart |
| Errors other than a full disk are not called file errors | Text only |
| The other five | No test tells them apart. By reading, another check covers each |

For the first four I wrote tests (`attack6_aux_s220a.py`). They are green on the build and red on the mutant, so they can be taken over as gates.

## 7. Before the switch is turned on

1. BREAK 1 and BREAK 2.
2. BREAKs 3, 4 and 5: mostly wording, but 3 and 4 matter once WATCHER starts runs by itself (B129).
3. Gates for the six survivors marked "Matters".
4. What `READY_s216a.md` already lists: Step 5's exit code 3 (B94 Q4), the 29 tests in class (a), `chapter_13_triggers.py`.

None of this has to be done before Beta.

## Limits of this attack

- Child processes, fleet, dataset checks and Telegram were stubbed. The idle, working and killed WATCHERs were real processes.
- In BREAK 1 the late Step 1 was played by the test after the kill. BREAKs 2 and 4 use a forced order, BREAK 3 an injected disk error. I did not measure how often any break occurs.
- Seven of the 19 other suites were not rerun, because the brief says only the suites I touch.
- No pipeline, GPU, rig or relay was used. Nothing was committed, and no build code was changed.

## Files (sha256)

| File | sha256 |
|---|---|
| `attack6_s220a.py` | `f7a17ee0fe199578387f052ab589ae4f7705acde0c057a51147217dc8b99ae98` |
| `attack6_aux_s220a.py` | `5e6ca1058017e6ffe3bb75528167d6766f5d15d960a74973c10b1fec96745b7f` |
| `mutcheck6_s220a.py` | `c660cfc31f0c6b8800f7597c6d2c995a805b0e6ea220f6dd924484ee9fb4e094` |
| `agents/watcher_agent.py` (attacked, unchanged) | `ae56091b46639a60d59ed7ae10d93280202f30cdb1bf04d09ebce08124d01eb6` |
| `utils/step1_search_ledger.py` (attacked, unchanged) | `ccf50bd56aeacc4652ffc52407b1913b946158a892d397f5b089b37115f2d4b7` |
| `watcher_policies.json` (attacked, unchanged) | `55925c6d3f38cd0ea9b3f9ba65da22bfd176f74983685ce3d37ddadeb803cc72` |
| `tests/test_watcher_b109_loopback.py` (attacked, unchanged) | `d9cf81af1ac2a6c60c7862ca97f4e8b646b66992cdf9a28460f46c45cf33360e` |
| `logs/s220a/suites.txt` (git-ignored, as all logs) | `fe7c490d3f5391ab8931c1b4b1d02e8c055d5d655e4eac326f0c021b741c2666` |
| `logs/s220a/mutants.log` | `3bc566eef1c1a1bbf512a921c14ee313904f9975c31d2e05a92ffe4f7bbe78e1` |
| `logs/s220a/fair.py` (section 4) | `12b3f3748b570e5819a5332d3b52aedb8bdbe2cb9dd78026c19a84a6e161ea66` |
| `logs/s220a/suites/work_fair.log` | `35b7e418aee3b69c519ed66c646d1ce91bcf98739ec968489ef78ab8fe5c35fe` |
| `logs/s220a/suites/work_a6_final.log` | `33123243845fcadfa4463ade91bf084a81b6a60d060c8d697b5956fc66469d65` |
| `logs/s220a/suites/work_a6_aux_final.log` | `cb0d4850f22eaff5ca4eace367ea5c221ffda128ffd4ab46f085cafe138d5b9d` |
| `logs/s220a/suites/round4_a6_r4.log` | `c2743afc217c4b9c6b089fa354f495a15f3463673fbcb8f5fe864b4cd244f6cb` |
| `logs/s220a/suites/work_off_vs_main.log` | `1e99bfc676aa3431f4988c21d592761ca9de20a23296cf32b97371399e7401e0` |
| `logs/s220a/suites/work_attack5_s211a.log` | `7bc1253f88085189258448d18ad69a19cb61c2627b397f1e58a0bf372bfb2011` |
| `logs/s220a/suites/work_test_watcher_b109_loopback.log` | `25670d36e11cbc36efc7647e49c522a72e27fff741437620f57ed07faeabcc69` |

## How to run

- `python3 -m pytest -q -p no:cacheprovider docs/drafts/watcher_b109_20261210/attack6_s220a.py`. Expected: 5 failed, 67 passed. The 5 are the BREAKs of section 2.
- `attack6_aux_s220a.py`, the same way: 23 passed.
- `mutcheck6_s220a.py` with `-s` prints one `OWN` line per mutant.

**The build is ready for Beta as a build that lands with the switch off, because with the switch off it behaves exactly like main apart from one ERROR line for an unusable policy file, and all five new breaks need the switch on.**
