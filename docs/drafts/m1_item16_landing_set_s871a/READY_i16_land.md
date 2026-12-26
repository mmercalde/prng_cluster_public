# READY: M1 item 16 with item 18, the learning loop on real draws, landing OFF

Base: 1238a39d5db6c6ab8c2480044326f48b0e9bce9f (main; the whole row before this item has landed). The package was made anew on it by s895a.
Proof and scratch folders: none left (`/tmp/s871a_scratch`, `/tmp/l215a_scratch` and `/tmp/l228a_scratch`, removed).

## Prior record

- **Searches** on `c6ed5ce`: `grep -rniE '_first_seal|X-M1-ITEM18|item 18'` over `docs/TODO_CONSOLIDATED.md`, `docs/exchange`, `docs/TEAM_BETA*`, `docs/drafts/*.md`; `grep -nE 'item 1[68]|ITEM16'` and rows B8, B129, B139, B140, B176, B226, B232 in the to-do. The search over catalog, rulings, proposals, chapters, audits, backlog, leads and exchange is l205a's and l199a's (`records/`); I did not repeat it.
- **Labels.** The package, Beta's five, G1 to G3, the limits: ALREADY RECORDED (`records/`, Beta's review on main). The meeting with item 24 (points 1 and 2): ALREADY RECORDED (s871a). The two fixes: ordered 2026-12-25, 9:46 PM. That a second grade does not help after item 24's third sentence: NEW (l215a). CHANGES A RULING: none.
- **l215a searched** for item 24's three sentences and `_step6_never_sent` (`grep -rnE`) over catalog, rulings, proposals, chapters, audits, to-do, backlog, leads and exchange: no hit.
- **Not searched:** the ruling files (`logs/`), hosts, SER8, the private repository, `READY_l174a.md` and item 18's page (not in the inputs).

**Found by the landing proof (SER8, 2026-12-26, 1:40 AM), closed by l228a:** item 18's `from utils import owner_notice` at the top of `scripts/outcome_known_backfill.py` loaded numpy, so the program no longer started with `/usr/bin/python3 -S` (item 19's `test_item19_starts_without_site_packages` was red); the import now stands in the two functions that use it (`:361`, `:379`), and the test is green.

**Found by the landing proof in `tests/test_loop_wiring.py`, closed by s895a:** C02 and C04 were red with the package. Chapter 13 asked for a grade of every new draw for every caller, so a plain call wrote five `ERROR_MISSING` lines more than on main. Now only the loop's own call asks for all (`all_new_draws`, `chapter_13_diagnostics.py:282`, `:323`; handed over when `--loop-cycle-id` is given, `chapter_13_orchestrator.py:222`). A plain call and the preview are as on main; the loop's call is as before in this package. 6 program lines added, 3 removed: `records/delta_s895a.diff`.

## What TFM can do with it

Once it is on, TFM takes each new real draw by itself from the check to the next sealed pool, and after a stop it goes on from its own records.
L = `agents/watcher_loop.py`, S = `scripts/stage_release.py`; lines on the tree behind the whole row.

**One real day:**
1. The scraper stages the new draw. The loop's next look asks the release program for the status (`_next_version`, L:2885).
2. It checks the staged version without opening it (`_check_candidate`, L:2940) and notes it (`_pin_real`, L:2725).
3. Chapter 13 grades the pool sealed for that draw. Its log shows no draw and no grade yet.
4. The loop judges the grade (`_judge`, L:2966) and asks for the release (`_release_version`, L:2995).
5. Only then it opens the version, and Chapter 13's result decides what is run (`_open_released`, L:2743).
6. Step 6 seals the pool for the next midday, with no more time than is left to that draw (`_limit_step6`).
7. The loop reads the seal back and ends the cycle. A late or cut seal is told and not handed on.

## What forbids "on", and what turns it on

`loop_real_mode` lands `off`; `configs/real_stream.json` is not on main. Before "on": row B176's set-up, run once; that config with its delay file (**at most 48 hours**, else item 24 refuses each graded release); the scraper's addresses and readers (B230); the backup rules (B139); the owner's first release; a workspace made with `create --real` and its checkpoint; row B129's checklist; one timed real Step 6; the VM101 tests. **The run that turns it on:** the first `--loop` after `loop_real_mode` is `on` in that workspace, with `--loop-poll-seconds` above 0.

## Closed by l215a: two fixes, 8 program lines added, 4 removed

Order: Team Beta, 2026-12-25, 9:37 PM, with the owner's "Yes" of 9:46 PM. T = `tests/test_loop_real_cycle.py`. Every case named here was red before, except the reference case (the journal alone lost).

| | Where | Now | Test |
|---|---|---|---|
| **G1, the double seal** | L:2245, L:2272, L:2281 | `pre_seal.json` and `children.jsonl` of one cycle lost together beside a whole seal, with or without `decision.json`: **no second seal**. The cycle ends as when the journal alone is lost: it stops (`seal_k_argv_mismatch`), he is told once, and after the written step it is handed on | T:1905, three cases |
| **Point 1, 16 with 24 on** | L:3007-3010 | The loop knows item 24's three sentences for a missing grade and grades once more at the next look. **After "grade still waiting for" and "seal needs grading first" the draw is counted and the next pool is sealed.** After the third sentence it is not enough, see below | T:1929, one case for each sentence |

The release program has no one fixed word (code) for a missing grade, so the loop looks for the beginning of each sentence as the program writes it (S:2069, S:2071, S:2073).

**The third sentence, "checked final grade exists", by run:** another version already holds the sealed draw's final grade, and this version's own grade is not final. The grader never grades a finally graded pool line again, for any version (`pool_contract.py:2265`, `:2364`), and the release program wants a grade on this version. So the second grade adds nothing: the final grade stands, but the version stays unreleased, also after 48 hours, and no next pool is sealed. He is told once a day. It was the same before this fix. In the loop's own route no second version is graded while one waits; the test had to make that grade itself. Not built, because it lies between the grader and the release program.

## Open points for the advisor, each with its smallest correction (nothing built)

| | Where | What happens | Smallest correction |
|---|---|---|---|
| **G2** | S:1814 | The release program run by hand with `--backlog` after the first seal releases without a grade | Refuse there with `BACKLOG_CLOSED`; hold the ledger's lock past the move |
| **G3** | L:2970 | One failed read of `c13_result.json` stops the cycle until a person moves two files | Read it with `_c13_or_refuse`, which waits one look |
| **2, with item 24 on** | L:2843 | The outcome-known log cannot be read during one look: the loop ends with a notice instead of waiting a look. Nothing is lost; a person starts it again. This is the one test that is red with item 24 on: `test_a_grade_without_the_outcome_known_log_is_made_again[False]` | Treat `INTAKE_LOG_UNREADABLE` as a wait |

## With item 24 on, by run (`records/probes_s871a/`)

**What item 24 asks for, the loop hands over:** the arm and the delay file are read by the release program itself from `configs/real_stream.json` (S:2159); passed by hand on a real stream they are refused.

| Day | Today |
|---|---|
| Ordinary | graded, released and sealed in one look |
| Without a grade (the grader ends well, one line is missing) | waits one look, is graded once more, released and counted; the next pool is sealed. If the second grade is missing too: told after 24 hours; after 48 released, the sealed draw `WAIT_TIMEOUT`, no pool for the next draw |
| Failed grader | tried again at the next look; the second failure stops the loop and he is told. The release is never asked for, so the 48 hours do not help |

**The attribution stays out of real mode:** only `_complete` gives the reason "sealed" (L:2560); `_explain` returns at once without a practice request (L:2568). A finished real cycle started no report.

## Limits

- The loop stops for good after a grader failed twice (L:2974). A config read error ends it at once. A dead process whose exit code nobody took counts as alive (L:1009). While a release child of a dead loop lives, every start is refused, on the terminal only.
- `c13_result.json` and three workspace files hold details before the release.
- An approved full rerun of a regime day still answers `REGIME_DISPATCH_UNAVAILABLE` (L:3442; row B236).
- The real Step 6 was not run; the tests use a stand-in. The rest: `records/READY_l199a.md`, "Limits", with one sentence struck (l205a N5).
- **Not behind the switch:** the short log line for a staged pointer, and the shared effects Beta lists under Q7.

## Landing

1. `git apply --check -v --whitespace=error-all package_i16_land.diff`, then `git apply`: 16 files, no shift. It takes the place of `package_l199a.diff`, which is refused behind the row.
2. `python3 -I todo_edit_i16.py docs/TODO_CONSOLIDATED.md <new file> --prev <landing before> --date <YYYY-MM-DD> --final`; put the new file in place. The new row is B238; write it into `commit_message.txt` at `<ROW>`, then make the lists and `SHA256SUMS` anew.
3. **By force:** none (`watcher_policies.json` is ignored by name, `.gitignore:41`, but tracked). **By the owner's hand:** none (`scripts/owner_land.py:86-87`, `scripts/gate12_parity_gate.py:174-185`).

**The refit, seven places. Before l215a's two fixes every added and every removed line was the same as in `package_l199a.diff`, in the same order; the fixes are `delta_l215a.diff` in the folder of l215a and touch only `agents/watcher_loop.py` and `tests/test_loop_real_cycle.py`. l228a's `delta_l228a.diff` then moved one import in `scripts/outcome_known_backfill.py`; s895a's `records/delta_s895a.diff` touches only `chapter_13_diagnostics.py` and `chapter_13_orchestrator.py`.**

| File, line | Whose lines met | Kept |
|---|---|---|
| L:2448-2457 | the attribution's call; item 16's notice at a stop | both, the call first |
| `scripts/outcome_known_backfill.py:23` | item 19's import; item 18's | both; since l228a item 18's stands in two functions (`:361`, `:379`) |
| the same, `:311` | item 19's `_check_setup_record`; item 18's functions and new `_run` head | both |
| the same, in `main` | item 19's set-up check around the lock; item 18's two arguments | item 19's frame, item 18's call in it |
| `tests/test_b140_loop_staged_name.py:908` | the attribution's line in the table; item 16's | both; `STOP_PRESENT` stays 2 |
| `pool_contract.py:84`, `watcher_policies.json:232` | item 24's imports; the attribution's section and 43 + 35's "on" | both; only the lines around differ |

19 and 24 do not meet it in `chapter_13_*` or `scripts/stage_release.py`: item 16 does not change the latter.

**Review:** Beta X-M1-ITEM16 R1 (five LIVE, closed by l199a; Beta has not seen the fix), l205a BREAK 0. l215a's delta read by l222a: BREAK 0, GAP 1, NIT 3, ready for the proof (`records/READ_l222a.md`). Its GAP 1: a seal cut short, with both records of its cycle lost too, is still written a second time, as before the fix; practically never. The test's change for open point 2 is `records/test_only_shut_log_item24.diff`, not in the package. Tests: `PROOF_LIST_i16.md`.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
