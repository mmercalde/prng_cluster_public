# l132a: attack on item 19, the command that sets up a stream's empty files once (cx-la19, cx-lc19)

**ITEM 19, SETUP COMMAND: BREAK 4, GAP 6, NIT 5. Ready for Gemini: no.**

Base `1b618e0bde8a5a4752203b67549a982239a3d367`. Inputs: `sha256sum -c` clean. Nothing here measures hit rate.

## Prior record

**Searches** (this worktree, HEAD `1b618e0`):
`git grep -l -iE 'B176|outcome.known.setup|K4 part 2' HEAD -- docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/TB_RULING_REQUEST_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (17 files; read: the rows below);
`git grep -n -iE 'backlog_closed|_holds_lines' HEAD -- docs`; `grep -rnE 'predictions/history|next_draw_prediction\.json' docs --include=*.md`; `grep -rnE 'loop_workspace.claim' docs --include=*.md`.

**Found:** B176 (`docs/TODO_CONSOLIDATED.md:501`), B129 (`:454`), l023a, `B176_REST.md`, both READY files, `docs/CHAPTER_7_PREDICTION_GENERATOR.md:1475-1477`, `docs/drafts/console_v1/O0_RECONCILIATION_20261130.md:119-120`.

| Item | Label |
|---|---|
| BREAK-1 to BREAK-4 | NEW |
| GAP-1, a half set at the loop's binder | ALREADY RECORDED for the binder (l023a GAP-3); NEW for sealer, stage and the race |
| GAP-2 scraper, GAP-4 page, GAP-5 tests | NEW |
| GAP-3, damage after set-up | ALREADY RECORDED in part (B176: O1, cut back to the header); the table is NEW |
| GAP-6, fresh binding after a grade | ALREADY RECORDED (READY_lc19, point 6) |
| Changes a ruling | none |

**Not searched:** hosts, VM101, SER8, the private repository, the ruling log. No real stream file was opened; what main's folder holds is taken from the documents above. The first attack's probes and logs were **not** in the inputs (only its three papers), so I rebuilt its checks.

## The four BREAKs

**BREAK-1. A finished cycle that names its sealed pool is not seen as a sign of a seal.** `scripts/outcome_known_setup.py:104-107` refuses only open cycles. The loop's own terminal record (`agents/watcher_loop.py`, `_complete`) says `COMPLETE`, reason `sealed`, with the ledger line and record hash. Run (`out/p01_first_attack.txt`): seal, lose `predictions/`, set-up exits 0. K4 `--write` then exits 0 and writes "known at 2025-06-13T00:00:00Z" for the draw that had the sealed pool.

**BREAK-2. The scraper's marks of the seal files are not seen.** `data/dataset_staging/marks/sealed_pools*.mark.json` remember that the files held lines. Main itself reads them as evidence of a seal (`utils/scraper_guards.py`, `backlog_closed`). With ledger, receipts and lock gone and the marks left, main's judge says closed and set-up exits 0 (`out/p03_order_real.txt`, E).

**BREAK-3. On main's folder, as recorded, the command refuses and can never go through.** The documents list `predictions/next_draw_prediction.json` (2026-03-07) and 19 files in `predictions/history/`. They are Step 6 output from before the stream and name no sealed pool. `:150-155` refuses on either one alone; `daily3.json` and an empty `predictions/` do not matter. This applies if the stream is main's folder; the owner's page does not say which folder it is (GAP-4). If the files have been moved since, it does not occur.

**BREAK-4. K4 no longer starts under plain `python3` where numpy is not installed, with no set-up record at all.** The new import at `scripts/outcome_known_backfill.py:23` loads `utils/__init__.py`, which loads numpy. Same stream, `/usr/bin/python3` on this machine: main exits 0, the package exits 1 with a traceback (`out/p11_off.txt`). In the venv both give the same result. The new command has the same need.

## GAPs

**GAP-1. A half set counts as an empty stream for everything but K4.** 86 stops, before and after each open, mkdir, write, sync, link and unlink; 48 left a half set. K4 refused 48 of 48. The loop's binder, the sealer and the stage each went ahead 48 of 48, and after a seal or a stage the set-up can never be finished. A sealer that gets in during set-up also leaves a half set (6 of 100 races).

**GAP-2. After set-up the scraper takes the backlog for closed.** `backlog_closed` allows the header in the ledger but not in the receipts file. Before set-up False, after it True, with no seal. Cost: a caught-up scraper makes no request until the next draw time. The fault is on main; this command is what brings it out.

**GAP-3. Damage after set-up is seen by few readers.** See point 6.

**GAP-4. The owner's page.** It does not say to activate the venv (without it: a numpy traceback) and does not name the folder. With `STREAM_ROOT` unset, the command offers to create the files in the current folder. Any folder is accepted, also one with no pointer.

**GAP-5. 25 of 41 planted faults are not caught.** See points 10 and 13. Among them: both looks at the evidence under the locks, the `k3_stage_run_id` check, the `SEAL_` notice check, a readable open cycle.

**GAP-6. Nothing writes the binding before the first grade.** Only the loop's first cycle does (`agents/watcher_loop.py:1736`), and a fresh binding is refused once a grade exists.

## NITs

1. After K4 or a first seal, a healthy stream answers "Setup cannot verify ... against its original intent", which reads like damage.
2. The recorded revision does not show whether the tree had local changes. If git fails, `predictions/` and the stage lock are left behind.
3. 37 of 59 command tests fail in a tree without git data.
4. READY has no `Base:` line with a full sha, and its base is `35531b1`, not the brief's.
5. The list of final cycle states (`:33-36`) is a copy of `agents/watcher_loop.py:87-96`. They agree today; no test compares them.

## The points of the brief

**1. The first attack's findings on this package** (`out/p01_first_attack.txt`)

| Finding | Now | Run |
|---|---|---|
| BREAK-1, changed signature | fixed | two-argument call gives True; s439a, s445a, s450a green |
| GAP-1, import hides the GPUs | fixed | variable stays unset after importing the module |
| GAP-2, publisher ignores evidence | changed | the publisher alone still publishes beside grades; the command refuses |
| GAP-3, damage unseen | changed | K4 sees it; the binder does not |
| NIT-1, wording with no `predictions/` | fixed | "Nothing was written" |
| NIT-2, `None` arguments | fixed | `SetupError`, 4 of 4 |
| NIT-3, year 1 | fixed | `SetupError` |
| NIT-4, "BUILT: yes" | fixed | "BUILT: partly" |

**2. Signs, each alone beside an adopted pointer** (41 cases, `out/p02_signs.txt`)

| Refused, and named | Goes through |
|---|---|
| ledger, receipts, ledger lock, floor log, grades, prediction, history, candidate, staged or released pointer, release line (both phases), stage report, loop claim (also a released one), open cycle, `SEAL_` notice | **about a seal:** finished cycle, scraper seal marks, notice `ERROR_FIRST_SEAL_UNKNOWN` |
| | **about other activity:** loop binding, training checkpoint, snapshot pointer, staged version file, scraper run report, step record and request log, `after_stage.json`, `first_run.json`, notices `PENDING`, `RELEASE_NOT_READY`, `FLOOR_LOG_CHANGED`, `ranked_predictions.json`, locks of floor log, intake, stage and grades |

The ordinary beginning goes through: look 0, write 0, repeat "already done". Main's folder as recorded: BREAK-3.

**3. Order** (`out/p03_order_real.txt`). By run: set-up, binding, K4, stage, grade, release, seal all pass in that order.
- *Real stream:* once a first draw is graded, the loop can no longer bind, so a binding must be written before that. Real stage and release are switched off on this base (`scripts/stage_release.py:301-307`), and K4 and the practice stage refuse a folder with `daily3.json`, so the real chain cannot run yet.
- *Practice workspace:* `make_loop_workspace.py` puts pointer and ledger in `loop_pub` and `loop_ledger`; the command knows only `predictions/` and refuses. A practice loop therefore starts without set-up files unless the layout is mapped.
- *Item 16 must keep:* set-up, write the binding, K4, first stage, grade, release, first seal. K4 comes before the stage because it refuses the stage's own lines in the floor log.

**4. Broken off:** the next set-up finished whole after all 86 stops and kept the first record. Half sets: GAP-1.

**5. Races, 100 each** (`out/p05_races.txt`): no lost line, no mixed file, no wrong success.

| Against | Set-up done | Set-up refused |
|---|---|---|
| stage | 100 | 0 |
| sealer | 84 | 16 (6 leave a half set) |
| K4 | 100 (K4 refused in 10) | 0 |
| second set-up | 100, both exit 0 | 0 |

An earlier run with closer starts gave stage 55/45, sealer 1/99 (4 half sets), K4 100/0, second set-up 100/0.

**6. After the set-up: the list for item 16** (`out/p06_after.txt`, singly and together)

| Reader | Notices | Does not notice |
|---|---|---|
| K4 | anything gone, empty or cut below the header | receipts and floor log both cut to the header, or all four: it runs, though the ledger still held a seal in the first case |
| Binder, already bound | nothing | everything |
| Binder, fresh | ledger or receipts cut below the header; any later rows left | gone or empty files; floor log or lock; ledger and receipts lost together |
| Sealer | nothing | everything; with the ledger gone it starts again at line 1, without a header |
| Grader | loss of ledger, receipts or floor log | the lock; ledger and receipts lost together read as "no pool was sealed" |
| Release | the floor log only | ledger, receipts, lock |

If the set-up records are gone as well, nobody notices.

**7. K4 without a set-up record:** 91 cases on both trees, output and files identical, in the venv. Under plain `python3`: BREAK-4.

**8. The owner's page:** both commands work as written once the venv is active; the record has all it promises. A mistyped folder, a link and an empty name are refused. Slips: GAP-4 (`out/p08_page.txt`).

**9. Size** (265 and 406 lines). No required behaviour changes without these: the second publication path `utils/outcome_known_setup_state.py:384-404` with `_create` `:83-88` (only tests reach it); the empty-operator test in the command, which the publisher repeats; `operator_uid >= 0`. `validate_initial_headers` `:180-192` has no caller yet; item 16 needs it.

**10 and 13. Planted faults:** 41, all in lines this package adds; 16 caught, 25 not. Names in `out/p10_faults_a.txt` and `out/p10_faults_b.txt`. Two of the 25 hardly change behaviour (17, empty operator: only the look; 35, negative user number). Files restored and compared after the runs.

**11. Off is off:** the only shipped program that differs is K4. Same in the venv; not the same under plain `python3` (BREAK-4). There is no switch or setting.

**12. Withdrawn test:** no line rests on it. The four terms do not occur in the package.

**14. READY sentences.** True: the seven file hashes, 59, 90 and 18 passing tests, the 29 exits, the races, the refusal of a fresh binding. Not whole: point 2 lists the evidence it checks but not the two seal signs it misses; point 3 does not say that a refused link leaves a half set. READY_la19's "a no-record stream goes through the existing readers" holds only with numpy.

What is left (this base, with the package):
- finished cycle: `scripts/outcome_known_setup.py:106`
- scraper marks: `scripts/outcome_known_setup.py:121-159`
- old Step 6 files: `scripts/outcome_known_setup.py:150-155`
- K4 import: `scripts/outcome_known_backfill.py:23`
- set-up check in the loop's binding: `agents/watcher_loop.py:499-524`
- receipts header in the scraper: `utils/scraper_guards.py:575-585`
- venv and folder on the page: `ACTIVATION.md:6`

**15. The smallest part that does the job**

| Hunk | Needed | Why |
|---|---|---|
| `scripts/outcome_known_setup.py` | yes | the command, the refusals, who and when |
| state module: locked publication, resume | yes | makes the four files safely |
| state module: second publication path, `_create` | no | only tests use it |
| state module: `validate_recorded_headers` | yes | K4's check |
| state module: `validate_initial_headers` | not yet | waits for item 16 |
| K4 hunk | yes | a half set must not read as empty |
| `ACTIVATION.md` | yes | the B129 step |
| three test files | yes | the proof; tests of the second path go with it |

## Test files run (package tree, one at a time)

| File | Result |
|---|---|
| `tests/test_outcome_known_setup_command.py` | 59 passed, with this worktree's git data readable |
| `tests/test_outcome_known_setup.py` | 90 passed |
| `tests/test_k4_outcome_known_backfill.py` | 116 passed |
| `tests/test_b183_reader_survey.py` | 16 passed |
| `tests/attack_s439a/test_attack_s439a.py` | 172 passed, 6 skipped |
| `tests/attack_s445a/test_attack_s445a.py` | 238 passed, 2 expected failures (in two halves; the first try hit my 60 s limit) |
| `tests/attack_s450a/test_attack_s450a.py` | 46 passed, 4 expected failures |

None names `/home/michael/distributed_prng_analysis`. Pointer, ledger and seal names all sit under pytest's `tmp_path`: `test_outcome_known_setup_command.py:20,60`, `test_outcome_known_setup.py:34`, `test_k4_outcome_known_backfill.py:72`, `test_b183_reader_survey.py:75,93`, `s439a:246`, `s445a:245`, `s450a:62`. Not run: `tests/test_b183_ledger_header.py`; it imports no changed module and reads old code from git history (`:116`). Largest test process 84 MB; no memory kill.

## Repeat and folders

Two trees, `/tmp/l132a/main` (`git archive HEAD`) and `/tmp/l132a/pkg` (the same with `package_lc19.diff`, which applies cleanly). Probes expect them there and `GIT_DIR` set to a readable repository. The trees and all scratch were in `/tmp/l132a`, which I made, and are removed. Nothing in the package was changed or fixed.
