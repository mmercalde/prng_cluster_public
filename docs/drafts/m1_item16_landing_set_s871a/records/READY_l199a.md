BUILT: yes, all five. None of the limits outside this round was touched.

Base: 53f2404 (full: 53f2404354a358b7b78569401072b2d4d0920838), then `package_i26_land.diff`, `package_join_land.diff`, `package_i27_land.diff`, then `package_l199a.diff` (the whole of item 16 with item 18).
Proof folder: `docs/drafts/m1_item16_round_l199a/`. Scratch folders: `/tmp/l199a_scratch` and `/dev/shm/l199a`, removed at the end. Nothing was staged, committed or pushed.

**Three things to know first**

1. **Q6 is closed in the loop, not in the release program.** `scripts/stage_release.py` is not among the files this round may change. The release program itself still does not ask whether the backlog is closed (its own note, line 1286), and it is not told which version was checked. Beta asked for both. See Q6.
2. **I ran one file that trains.** `tests/test_grading_link.py` was not on the list. Its test G61 runs Step 5 on small made-up data, which your brief forbids. It ran twice, on the processor, and wrote only into my scratch folder.
3. **One test in the named files is red, with or without this round:** `test_retrain_swap.py::test_step6_loads_cpu_fixture[None]`. This machine has no NVIDIA driver. It needs a run on VM101.

## Prior record

Searches: `grep -lE` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` (`TB_RULING_REQUEST_*` is inside the pattern) and `grep -rlE` over `docs/exchange`, for these terms: `X-M1-ITEM16`, `pre_seal.json`, `find_dataset_by_sha256`, `c13_stdout`, `BACKLOG_CLOSED`, `CHILD_STILL_RUNNING`, `context_pinned`. First group: no hit. Exchange: the item 16 request and review, the item 27 request, `DEFERRED.md` and `LEDGER.md` (the last two were counted, not read).

| Item | Label |
|---|---|
| Q1, Q3, Q4, Q6, Q9 | ALREADY RECORDED (`docs/exchange/from_beta/X-M1-ITEM16_R1_BETA_REVIEW.md`, read whole) |
| Item 27's seal check, used for Q1 | ALREADY RECORDED (`package_i27_land.diff`) |
| The place for the backlog question in the release program | ALREADY RECORDED (`scripts/stage_release.py:1286`) |
| Items 27 and 16 clash when put together (below) | NEW |
| CHANGES A RULING | none found |

Not searched: the host, SER8 archives, the private repository, REV9 (it is not in the repository), `logs/`, git history, most of `docs/drafts`.

## The refit

Items 18 and 16 were made on `e08f9ba`. Item 18 applied as it was. Item 16 was merged in three ways; every hunk not listed went in without a conflict.

| File | Hunk placed anew | How |
|---|---|---|
| `agents/watcher_loop.py` | imports | both lines (`shlex`, `signal`) |
| | `real_seal_grade` / `decide` | item 16's new function, item 27's `decide` |
| | the advice at a stopped cycle | item 27's list of reasons, item 16's way back in real mode |
| | `_read_or_refuse`, `_c13_or_refuse` / `_context_of` | both |
| | `approve` | item 27's refusal, then item 16's notice |
| | `_seal_without_decision` | **new line, needed:** see below |
| `tests/test_b140_loop_staged_name.py` | four | both lists; two counts added up (`run` prints 5, `STOP_PRESENT` 2) |

**The clash:** item 27 asks the ledger for a seal of the draw that is to be sealed. In real mode that draw is not known before the release, so 16 of item 16's tests went red after the merge. The check is now left out while the cycle never sent a Step 6 (`_step6_never_sent`, L:2317). After that all 145 tests of the cycle file were green.

## The five

L = `agents/watcher_loop.py`, D = `chapter_13_diagnostics.py`, O = `chapter_13_orchestrator.py`, P = `pool_contract.py`. The tests are in `tests/test_loop_real_cycle.py`. Every case of every test is red on the refitted tree and green now. Beta's runs, before and after: `probes/before_and_after.txt`.

### Q1: closed. Test at line 1671 (six cases)

| Beta's run | Before, on the refit | Now |
|---|---|---|
| One failed read of `pre_seal.json` or `decision.json` | No second seal (item 27 stops it), but the loop ended and he was not told | The next look reads it again and the cycle ends as sealed |
| `pre_seal.json` lost or damaged beside a whole seal | **Sealed twice** | One seal, handed on |
| `decision.json` damaged beside a whole seal | Stopped for good | One seal, handed on, with its audit reference |
| The written step after a damaged `context.json` | The retrain decision was lost, in a second cycle | The same cycle goes on with the same decision and audit |

- A read that fails twice in a row ends the loop and he is told, as for `context.json` (L:2322).
- A missing boundary no longer outweighs a seal (L:2242). Item 27's check finds the seal; in real mode the ledger then decides, and Step 6 does not run (L:2108, L:2291).
- The first part of the context is kept from the pin on, not only from the release on (L:2715, L:2166).

### Q3: closed. Test at line 1727 (four cases)

| Beta's run | Before | Now |
|---|---|---|
| The ledger or the predecessor is not found at the first look, one day | Decision about the evening, request lost | Decision about the sealed midday, `pending_approval` |
| The same for the predecessor, two days | Two grades missing, release waits without end | All four grades, released |

- The draw to decide on now comes from the grader's own locked read of the ledger (P:2520, D:338). That read and the search for the predecessor get one second try (P:2092, D:319).
- If the predecessor is still not found, the result says so and the version is graded once more (D:494, L:2954).
- If the release program waits for a **grade**, and not for its delay, the version is graded once more (L:2983). If that does not help either, the ordinary notice about a waiting release comes.

### Q4: closed. Test at line 1773 (two cases)

Before: the log held `Actual draw: [1, 3, 7]`, the grade, the hits and the trigger. Now, while the graded version is staged and not released, Chapter 13 prints one line: the cycle's number and "finished" or "error" (O:1490, O:1503, O:1726). It asks the release check that exists already. If that cannot be answered, it prints nothing more either. The full result stays in the cycle's `c13_result.json`, which the loop needs; it is graded once.

### Q6: closed for the loop. Test at line 1799 (two cases)

Before: a backlog release that outlived its loop published the next version after the first seal, with no grade. Now:

- That child is written into a journal of its own, and every start is refused while it lives (L:3079, L:3821). So no first seal can come while it can still publish.
- A cycle's own end record counts as proof of a first seal when its journal is lost (L:2891, L:2914).

**Not built:** the question inside the release program, and its tie to the checked version. ~~If the scraper stages a newer version while such a child stands still, that child can release the newer one without the loop's check. It is still before the first seal, so no grade is left out.~~ [struck by s871a, by l205a's N5: the stage program refuses to stage a newer version while one waits, `CANDIDATE_NOT_RELEASED`]

### Q9: closed. Test at line 1842 (three cases)

- The time limit is worked out before the program starts, so a config error leaves nothing running (L:3077).
- Any other error of the loop after a start ends that child (L:3111).
- A child that cannot be ended is waited for 30 seconds, and then he is told. **This number is new** (`CHILD_END_SECONDS`, L:1171); before, the wait had no end.
- A program that only has a step's name inside another word is no longer taken for a child (L:1200).

## Tests

One file at a time, two threads. Highest peak 0.77 GB; nothing was killed for memory.

| File | Result |
|---|---|
| `test_loop_real_cycle` | 162 passed (145 earlier, 17 new), in four parts one after the other |
| `test_loop_real_mode` / `test_loop_entry_real` / `test_b140_loop_staged_name` | 83 / 2 / 38 passed |
| `test_u5_grading_output` / `test_seal_damaged_b133` / `test_b183_ledger_header` | 42 / 56 / 18 passed |
| `test_chapter13_previous_result` / `test_first_seal_u8` | 89 / 344 passed |
| `test_practice_loop_item54` (`PYTHONPATH=.:tests`) / `test_watcher_loop_lane_a` (script) | 65 / 40 passed |
| `test_stage_release_u3` / `test_scraper_u4` | 305 / 161 passed |
| `test_retrain_swap` | 63 passed, 1 red (no NVIDIA driver, also without this round) |

- **Beyond the list,** because they use the changed code: `test_outcome_known_k125` 11, `test_b161_sealed_write_back` 52, `test_b183_reader_survey` 16 passed. `test_c13_audit_result_g` 9 passed, 1 red (it wants a tree of `2eb65de`). `test_grading_link` 61 passed, 1 red (G61). Both reds are also there without this round.
- **Not on the very last bytes:** `test_u5_grading_output`, `test_seal_damaged_b133`, `test_b183_ledger_header`, `test_stage_release_u3` and `test_scraper_u4` ran before my last edit of `agents/watcher_loop.py`. The other program files were final by then.
- **Earlier tests:** none removed or weakened. In the staged-name file one count went from 7 to 8, for the new notice of Q9.
- **Program lines behind the refit:** 152 added, 44 removed.
- **The package** rebuilds all 16 files byte for byte on a fresh copy of the base with the stack.
- **The delta** gives the same bytes on the refitted tree.
- **Fixed paths:** none of these files names `/home/michael/distributed_prng_analysis`. The streams lie under pytest's `tmp_path`, or a temporary folder: `Stream.__init__` in `test_loop_real_cycle.py`, `Real.__init__` in `test_loop_real_mode.py:55`, `box` in `test_loop_entry_real.py:40`, `test_b140_loop_staged_name.py:69`, `test_practice_loop_item54.py:29`, `test_first_seal_u8.py:25`, `test_stage_release_u3.py:26`, `test_chapter13_previous_result.py:193`, `test_retrain_swap.py:160`, `test_scraper_u4.py:191`. Work folders set by environment: `test_watcher_loop_lane_a.py:51`, `test_seal_damaged_b133.py:104`, `test_b183_ledger_header.py:51`.
- **Two slips of mine, both put right:** four of these files wrote made-up fixtures into `data/` of my worktree, which I removed. I also made an empty git repository inside my scratch folder for a moment and removed it.

**Not run:** the real Step 6, `test_loop_entry_replay` and `test_loop_wiring` (VM101), `test_grading_code_gates` (it runs as a script only), anything of items 45 and 47.

## Limits

**Outside this round by the owner's word, unchanged**

1. A config read error ends the loop at once (L:2772). He is told.
2. A stop that comes between the two looks, right before Step 6, ends the cycle (L:3434).
3. A dead process whose exit code nobody took counts as alive (L:1158).
4. A waiting draw whose receipts file cannot be read waits with the loop (`_need_files`).
5. The loop stops before it asks for the release when the grader failed (L:2950; item 24, GAP 5).

**New or changed by this round**

6. Q6 as said above: the release program itself does not ask, and is not tied to the checked version. A person who runs it by hand with `--backlog` after the first seal is not refused.
7. While a release child of a dead loop lives, every start is refused, on the terminal only. If it never ends, a person ends it.
8. The second grade of Q3 comes once in a cycle. If a kill already used it up, the release waits, and he gets the notice of a waiting release.
9. A ledger that fails twice in a row inside the grader still gives a damaged grade for that version.
10. When Chapter 13 fails on a staged version, its trace is no longer in the log. The error's text is in `c13_result.json`.
11. `c13_result.json` and three files in the workspace (`post_draw_diagnostics.json`, `.previous_diagnostics.json`, `diagnostics_history/`) still hold details before the release. The three hold the draw's value, as in `READY_l174a.md`. Beta also asked for a restricted result file; that is not built.
12. The loop still waits without a word for the lock of its own marks file. Beta found no second program that holds it.

All other limits and the list "Where a person is still needed" of `READY_l174a.md` stand, with two changes: a damaged `decision.json` or `pre_seal.json` beside a whole seal needs nobody any more, and one that stays unreadable is a new case. For that one he makes the file readable, does not delete it, and starts `--loop` again.

## What forbids "on", and which run turns it on

The table "Before the switch goes on" of `READY_l174a.md` stands; I did not check its rows again. The switch is `loop_real_mode`; the next `--loop` after it turns it on. First in line: this package lands after items 26, the join and 27; row B176's set-up command; the owner's first release; the stream's config.

**What TFM can do now that it could not do before:** once the switch is on, one failed look at a file costs the real loop one look. It no longer costs a second seal, a lost retrain request or a release that never comes. The draw stays out of the grade's log until it is released, and no program is left behind to publish on its own.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
