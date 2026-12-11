# READY s216a: B109 loop-back, fix round 5 (2026-12-10, base 3f1d274)

## Prior record

**Searches run**
- `ATTACK5_s211a.md`, `READY_s204a.md`, `attack5_s211a.py` (this folder), read in full; the round 4 change in full as code
- `/bin/grep -rlE "B109|step1_loopback|take-over-window"` over `docs/PROPOSAL_*`, `docs/TB_RULING*` (covers the requests), `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/PROJECT_FILE_CATALOG.md`, `docs/exchange`: three exchange files, two on B94 and one on R22 (not read; the fifth attack lists the same three)
- `docs/TODO_CONSOLIDATED.md`, row B109 `:317` (start of the row only)
- Main tree `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, the lines that name B109

| Item | Label | Record |
|---|---|---|
| Fix before Beta, so Beta reads the code once | ALREADY RECORDED | Ruling file `:139` (11:06) |
| BREAKs 1 to 6, the idle daemon, five surviving mutants | ALREADY RECORDED | `ATTACK5_s211a.md` sections 2, 4, 9 |
| No cooldown for B109 | ALREADY RECORDED | `ATTACK5_s211a.md` section 8; ruling file `:199` |
| The halt after an ordinary stop stays | ALREADY RECORDED | Ruling file `:98` |
| Command line option `--take-over-window` | NEW | Fix 4 below |
| A hand run also counts the survivors at Step 3 | NEW | Fix 1 below |
| A window finished by hand with the switch off no longer halts | NEW, asked for in the brief | Fix 6 below |

**Not searched:** the host, ser8, the private repository.

## State

**All six items are done. The build is ready for Beta with the switch off.** `step1_loopback.mode` stays **off**, N stays 3, and there is no cooldown. Nothing was committed, pushed or launched. No GPU, rig or relay was used. Nothing here measures hit rate.

The fifth attack's file now passes **92 of 92** (12 were red on round 4). No attack test was changed or deleted.

## The fixes (switch on only)

| Item | What it does now |
|---|---|
| 1. Run continued by hand | It counts the window's own survivors before it takes the window over, again after Step 3, and before the step that would settle the window. Too few, or not countable: the run goes on, but the window stays open. The next start from Step 1 loops back or halts with a text. WATCHER writes a log line about it, no text |
| 2. Halt for another reason | Every log line names its Step 1 search. A pass or a halt settles a window only if the same process wrote it in a run that has this window |
| 3a. Second start during a loop-back | Refused, with no halt file. This also holds if the first WATCHER took the failed window up from a dead one. Once a WATCHER has stopped or halted, it blocks nobody this way |
| 3b. Refused start | The approved request stays `pending`. WATCHER says so once and does not retry it by itself; `--approve` runs it later. `--approve` and `--run-pipeline` print NOT RUN and end with exit code 3 |
| 3c. Race between a hand run and a new start | A take-over names the note it is about. If a newer window has been noted meanwhile, it does not count |
| 3d. Wrong text | "cannot write its files" appears only for disk errors. Anything else is called a system error |
| 4. Idle daemon | See the next section |
| 5. Five surviving mutants | All 15 of the attack's mutants are now red. Five new gates catch the five that survived |
| 6. The two replacement tests | See below |

## Idle daemon: how a person lifts the block

The refusal text now says: end the process, or run

- `watcher_agent.py --run-pipeline --take-over-window`: the window is judged now, or
- the same with `--start-step 2` to `5`: the run goes on with the window and can settle it.

- **Only this option lifts it.** A run by hand without it still does not, because a program starting a run looks the same to WATCHER. The approval route and WATCHER itself cannot use the option.
- **There is no timer.**
- **It must not be used while the named process is working.** The text says so. WATCHER does not check it.

## The second replacement test: the extra halt is gone

A window finished by hand with the switch off no longer costs a halt. The old test `test_passed_by_hand_with_switch_off_is_not_halted` is green again.

Such lines name no writer, so the next start checks them itself. It accepts them only if both hold:
1. Steps 2 to 5 passed one after the other, after the window was noted.
2. The window's own survivors are enough at Step 1 and at Step 3.

It then records this with the sha256 of the files it read. Too few survivors: loop-back. A step missing or in the wrong order: a halt with a text, as before. The attack's counter-example (0 own survivors, finished with the switch off) still loops back.

## For the lead: two tests that are out of date

Both files are unchanged.

| Red test | Why | What covers it |
|---|---|---|
| `test_passed_by_hand_with_switch_off_halts_once` (`attack4_replacements_s204a.py`) | It asks for the extra halt that is now removed | The old test, green. You can drop this one |
| `test_fact_two_starts_on_one_unfinished_window` (`attack3_s192a.py`), **was green** | It waits until both starts are inside the ledger. Fix 3a refuses the second one before that | `attack3_replacement_s216a.py`, same requirement in two forms, 2 of 2 in four runs |

**Please confirm the second one.**

## Tests

| Suite | Result |
|---|---|
| Build's test file | **219 of 219**: 78 gates (22 new), 133 WATCHER mutants (41 new), 3 ledger mutants, 5 other tests |
| Switch off equals main, 40 cases | **40 of 40**, both controls behave |
| Switch off equals main, the attack's 51 | **51 of 51** |
| Fifth attack's 15 mutants | 15 red |
| Fourth attack on a really full file system | 1 of 1 |
| 19 other named suites | 16 pass, 3 red |

- **New gates on round 4's code:** 16 of 22 are red. Two of those are red only because an option or a log field did not exist yet. The other 6 were already right there and close gaps or guard new code.
- **Every new mutant** was checked for why it is red (`work_red_first.log`).
- **The 3 red suites** (`test_pwc_backup_stage3`, `test_seed_domain_cursor_amendment`, `test_s172_miner_seed_start`) are red on clean main with the same failure lines.
- **Six older mutants** of the build got new anchor text, and three were aimed at another gate or a wider change, because two safeguards now cover their case.

### Red attack tests, sorted as in ATTACK5

(a) matters only with the switch on and is recorded as open. (b) matters with the switch off. (c) is out of date.

| File | Red | (a) | (b) | (c) |
|---|---|---|---|---|
| Attack 1 | 6 of 67 | 5 | 0 | 1 |
| Attack 2 | 12 of 90, plus 1 unstable | 5 | 0 | 7 |
| Attack 3 | 11 of 52 | 9 | 0 | 2 |
| Attack 4 | 11 of 158 | 10 | 0 | 1 |
| Attack 5 | 0 of 92 | 0 | 0 | 0 |
| Replacements s204a | 1 of 2 | 0 | 0 | 1 |
| **Total** | **41, plus 1 unstable** | **29** | **0** | **12** |

- **Against ATTACK5:** the names are the same, except one more in attack 3 and one fewer in attack 4 (both above).
- **The unstable one** is `test_fact_stop_after_last_check[sleep-…]` in attack 2. It depends on timing. I ran that group alone: red in 2 of 3 runs here and in 4 of 6 runs on round 4's code.
- **`unparseable_policy_same_as_main`** (attack 1) runs with the switch off. As in ATTACK5 it counts as (c): an unusable policy file adds one ERROR line.

## Limits

1. **Two starts within the same few milliseconds** can both get past the check. The ledger still allows one new search only, but the loser halts and its halt file can stop the winner.
2. **`chapter_13_triggers.py:717-725`** still ignores a refused start: it starts its cooldown and logs success. That file was outside this job. Its default Steps 3, 5, 6 are never refused; a list with Step 1 could be. It needs a fix before WATCHER starts runs by itself (B129).
3. **A refused request waits for `--approve`** for as long as that WATCHER process lives. After a restart the daemon tries it once more.
4. **If a WATCHER that was taken over wakes up and goes on,** it cannot settle the window any more. But it still runs steps on the same files, and it can halt.
5. **A window finished with the switch off:** WATCHER cannot see who ran those steps. It relies on their order and on the survivor counts. If a second WATCHER with the switch off published survivors in the place of one that was killed, they would count as that window's own. The judging already worked this way in round 4.
6. **Step 5's exit code 0** does not prove a new model (B94). A hand run that passes Step 5 settles the window on its `proceed`, as before.
7. `READY_s204a.md`, Limits 2, 3, 5 and 7, still hold.
8. Child processes, fleet, dataset checks and Telegram are stubbed. One new gate runs the real `run_daemon`. The hung, idle and killed WATCHERs were real processes.

## Still needed before the switch is turned on

- Step 5's exit code 3 (B94 Q4) and the earlier breaks 4, 5 and 6, as `READY_s204a.md` says. Those are the 29 tests in class (a). Not touched here.
- `chapter_13_triggers.py` (Limit 2).
- No attack agent has seen round 5 yet. `CLAUDE.md` asks for one before the Beta round.

## Changed lines

`watcher_agent_s216a.diff` is the complete change of `agents/watcher_agent.py` against main `3f1d274` (794 lines added, 10 replaced). **The owner applies it by hand.** It replaces `watcher_agent_s204a.diff`. Applied to a clean clone it gives this tree's file exactly.

| Lines (new file) | Content |
|---|---|
| 1064-1138 | which line settles a window |
| 1614-1630 | log lines name their search |
| 3872-3968 | take-over, window left open, survivor count in a hand run |
| 3970-4012 | texts |
| 4014-4095 | before Step 1; a window finished with the switch off |
| 4303-4306, 4538-4545 | `run_pipeline` |
| 4934-4961, 5015-5022 | approved request that was refused |
| 5193, 5467, 5525 | command line |

`utils/step1_search_ledger.py` and `watcher_policies.json` are unchanged since round 3 and belong to the package.

## Files (sha256)

The round 4 and attack files were checked before the work: the code, policy, test and replacement files match `READY_s204a.md`, and the fifth attack's two files match `ATTACK5_s211a.md`.

- `agents/watcher_agent.py` `ae56091b46639a60d59ed7ae10d93280202f30cdb1bf04d09ebce08124d01eb6`
- `utils/step1_search_ledger.py` `ccf50bd56aeacc4652ffc52407b1913b946158a892d397f5b089b37115f2d4b7`
- `watcher_policies.json` `55925c6d3f38cd0ea9b3f9ba65da22bfd176f74983685ce3d37ddadeb803cc72`
- `tests/test_watcher_b109_loopback.py` `d9cf81af1ac2a6c60c7862ca97f4e8b646b66992cdf9a28460f46c45cf33360e`
- `watcher_agent_s216a.diff` `4474c9b080b0178659714434636602d252bf909c4107f7aaf5bae21e21ca1427`
- `attack3_replacement_s216a.py` `e261b7d23dfa8c6fc3e5beb70bc323ef290f7f1b88a9d5ffe3ad9b8b6303c8ce`
- `attack_s182a.py` (unchanged) `1a781348ac56f13040cdf47ce433150c596c6cc6472243eee83fe1bce8e519d3`
- `attack2_s187c.py` (unchanged) `206a5ec37abc3d6ac4a00bc456614d6aac7353a42a6ef196e52dddfb87f2a776`
- `attack3_s192a.py` (unchanged) `8c9a6a2e8fc26099bc016cbb9e13dbc3a546bfdfd6931f430449a9d0fa304307`
- `attack4_s197a.py` (unchanged) `cf3cb119f72a8b64d88dd4b1bc31e02fee2c02a0bb15bc2958450edd7e81f410`
- `attack4_replacements_s204a.py` (unchanged) `6f4af9e7e3f0b47aa1186c06f2f6d3c1a92942e3bb46ae04308b346b9ac0096d`
- `attack5_s211a.py` (unchanged) `0101571104fe5c5ac5ec2cad5bc79eb9a3663c981f14ea6fe0c7122615a0fd7b`

Logs in `logs/s216a/` (git-ignored):
- `suites.txt` `cc318d6330a7a25cb52b2cb4a836d172ac8d74ac066e02151bedb16bc633c6dd`
- `a4_tmpfs.log` `e5c858dd1a7a5c7d7f6aee1ef0a719393f9c3ce08bae36e89f0360d01b2ef381`
- `mutants5.log` `660265ea139ae386c4eb174e2a8cbe33fcfa5b264fed52c4501c568d4ea4f680`
- `repl3.log` `77359e8bc414e42e79e85436b89d1961318c6b78973f28f31ca42ec0632c8f45`
- `suites/work_off_vs_main.log` `afad60d955f2290bb43e163bb292a0a559e0e7462c26b6ed6bdf9bc52098e47f`
- `suites/work_test_watcher_b109_loopback.log` `70645132398c50e10022d7fd004170c92aeb72c4c039ad2045e376207f79f8e9`
- `suites/work_red_first.log` `e3f4e271288b809c5f29954cfef9fcf8d47bd7c5321882d87762267ac9ee1d82`
- `suites/work_attack_s182a.log` `73b4b6ce674e8d5c55fa4579b8c6ab0e0603dd54bfe54ec2ea10e6eefb291121`
- `suites/work_attack2_s187c.log` `953cec3a101d2a57440aaef3c70beaad801a8270207784b3e60a5c600f5b70ce`
- `suites/work_attack3_s192a.log` `df17072edf28ef62938a80a32daa8978ffbb54d1eb20edca4ddd0b51263365be`
- `suites/work_attack4_s197a.log` `9a66dd7c26dbdec627f4d3bdda6bb95dbd268dc8f202b1300f071cb38fbd0004`
- `suites/work_attack4_replacements_s204a.log` `022c6d1f6b92dda1b55d4be0b14b03d3c5cd51de0fe4ab304812f3268f552b37`
- `suites/work_attack5_s211a.log` `99edbcdb318e158a55ea5a8f8b6550aa46bd617dd68552ce36c552adfde40a51`
- `suites/round4_attack5_s211a.log` (12 red on round 4) `811b4cf9e201654007d0cadf3eb0051bc087a4778895e622020f98e690f71885`
