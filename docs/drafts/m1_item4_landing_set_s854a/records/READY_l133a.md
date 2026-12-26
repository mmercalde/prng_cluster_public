BUILT: yes

# l133a: M1 item 4, the scraper gets its fetch transport (all off), and the script that masks the saved pages

Base: 7569cf91bf116aca399faae009f5898c01c10da6
Proof and scratch folders: none left (see "Left on this machine").

## Prior record

**Searches run** (this worktree):
- `grep -rlE "scraper_transport_adapter|mask_saved|open_fetch_run|TRANSPORT_NOT_LANDED"` and `grep -rlE "mask(ed|ing).*(page|digit)|digits? masked"`
  over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
  `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`. Hits, first search: the two Beta requests
  X-FETCH-TRANSPORT R1 and X-U4-SCRAPER R1 only. Second search: none.
- `grep -rniE "fetch[_ -]?log|raw_pages|saved pages|November pages"` over `docs claude scripts utils *.py`: four fetch logs are named in
  `docs/drafts/scratch_records_v1/MANIFEST.txt:965,3953,4016,4017` (names and sizes only; **their line form is not in the record**).
- `grep -n "B230\|B209\|B78" docs/TODO_CONSOLIDATED.md`; `docs/drafts/u4_land_20261224/READY_U4_r7.md` (108-111, 346-348).
- The inputs `BRIEF_item4_rest.md`, `POINTS_ELEVEN.md`, `READ_PLAN.md`. `sha256sum -c --quiet SHA256SUMS_lead`: no complaint, exit 0.

**Labels:**
- The connection that was missing: ALREADY RECORDED (B230; READY_U4_r7:346-348; BRIEF section 2).
- The five settings and their values 5, 60, 120, 60: ALREADY RECORDED (POINTS_ELEVEN, last section; RF:4277, RF:4353 as cited there).
- `stage_image_look_seconds` 900: ALREADY RECORDED (point 7; the advisor, 5:20 PM, in the order).
- The masking rule: ALREADY RECORDED (READ_PLAN, "What is kept"). The script: NEW.
- A redirect between two listed pages of one site is read under the wrong name (finding 1 below): NEW.
- Nothing here CHANGES A RULING.

**Not searched:** the RF itself and every ruling file (cited through the inputs), the host, the ser8 archives, the private repository, the saved
pages and their fetch logs (no access, none asked for), any web page.

## For the lead to decide first

**1. A redirect from one listed page to another listed page is read under the name of the page that was asked for.** The transport follows such
a redirect (its rule 9), and `FetchOutcome` has no place for the address that answered. Measured, made-up pages: when lotterycorner's midday page
redirects to its evening page, the evening rows are read as midday rows of that site. The run still staged the right draws, because the other
sites outvoted it. Between two different sites the layouts differ, and the page failed with `SOURCE_LAYOUT_CHANGED`. The order says "no rule of
its own", so the adapter does not refuse this. The transport's result does carry the final address, so a refusal is three lines in `_Run.fetch`
(compare `page.host, page.path` with what was asked; return `ok=False` with a code). I recommend it before any address is filled in.
`test_redirect_to_another_listed_page_is_read_under_the_first_name` holds today's behaviour.

**2. The older limit remains:** the module text of `daily3_scraper.py:16` still says the transport is not on main. I left it, because the order
keeps my changes to `main()`, `go()` and the fetch call. One line of text, best changed after item 6's package lands.

## The points

| Point | Result |
|---|---|
| A1 adapter | `utils/scraper_transport_adapter.py`, 73 lines. Settings in; one run opened; each `FetchError` is an outcome with its code; a success has its own request's time; a failure has the time of the request that failed, or of now when none was sent; one log row for each request sent. No retry, wait or rule |
| A2 settings | Five keys inside `limits`: `backoff_start_seconds` 5, `backoff_ceiling_seconds` 60, `retry_after_limit_seconds` 120, `crawl_delay_limit_seconds` 60, `user_agent` null. The four waits must be whole numbers and cannot be set looser than ruled (start and ceiling 5 to 60, 1 to 120, 1 to 60), as the three older ruled limits already work. The user agent is reported as not set while null; empty text is refused. Hosts, pages and the five open limits are still empty. The image look is 900 |
| A3 before the intake | The transport's run is now opened (which checks and sends nothing) in `go()`, not inside the intake. A bad value gives `CONFIG_REFUSED: transport.<CODE>`, exit 2, no intent line and no file |
| A4 hand-over | `main()` builds the adapter when it is given no `env`. Table below |
| A5 tests | `tests/test_scraper_transport_adapter.py`, 26 tests, the scraper against the real `FetchRun` with a stand-in sender. The real sender ends the test if called, and so does any socket call |
| B script | `scripts/scraper_mask_saved_pages.py`, 163 lines (the order said about 80; the extra lines are the escaped forms, the words, and the folder checks). 17 tests. It uses only the standard library |

**My changes in `daily3_scraper.py`** (item 6 changes this file too): the `open_run` line inside `read_keys` becomes `self.link = self.opened`; two
lines added in `go()` after the `STAGER_NOT_LANDED` check; the first line of `main()` becomes three. Nothing else. In
`tests/test_scraper_u4.py`: `config()`, `test_plan_only_until_limits_are_set`, and two tests of `TestSettings`. In its fault list: `N-limits`
follows the moved line, and four new entries.

**Every command with the committed settings, base against new, on a made-up root:**

| Command | Exit, base and new | Output |
|---|---|---|
| none; `--withhold lottery_net` | 0, 0 | stops at the plan. Same but for one name in the "Not set" list: `stage_image_look_seconds` is out, `limits.user_agent` is in |
| `--stage` | 2, 2 | stops at `SETTINGS_NOT_SET`, with the same one change |
| `--json`, `--recent`, a wrong option, `--compare X`, `--stage --withhold`, `--help` | the same | the same bytes |

No command made a file, and none reached a sender. With full settings `--stage` still stops at `STAGER_NOT_LANDED`.

## Part B: the lead's commands

On VM101, after the files are there. Full paths, no `~`, no link in the path. The target folder must not exist, and may not lie in the source folder.

```
set -euo pipefail
/usr/bin/ls -l <FULL_PATH_SAVED_PAGES>/
/usr/bin/python3 -I /home/michael/distributed_prng_analysis/scripts/scraper_mask_saved_pages.py <FULL_PATH_SAVED_PAGES> <FULL_PATH_NEW_TARGET> <NAME_1> <NAME_2>
/usr/bin/ls -l <FULL_PATH_NEW_TARGET>/
```

The addresses, for each fetch log (addresses on standard output, the count of left-out lines on standard error):

```
/usr/bin/python3 -I /home/michael/distributed_prng_analysis/scripts/scraper_mask_saved_pages.py --addresses <FULL_PATH_FETCH_LOG>
```

One line for each file: name, bytes before, bytes after, `masked` or `NOT WRITTEN: <reason>`. Exit 0 when all are masked, else 2. After a
`WRITE FAILED`, remove the new folder and start again with a new one. To use part B alone: `git apply mask_script.diff`.

## Limits, in plain words

Masking:
- No digit remains as a character of any script, as an HTML entity (also `&amp;#..`), as a `\u`, `\x` or `%` escape. Tested with every number
  character Python knows, in each form. **What the script cannot know:** a number inside a picture, inside packed text without the mark `;base64,`,
  as a word split by a tag (`se<b>ven</b>`), as a word of another language, as "fifth" or "twenty", or as a drawn sign such as a dice face.
- Number words are replaced inside longer words too (`ballseven`, and `iphone` becomes `iphzero`). A short list of ordinary words stays whole
  (`height`, `none`, `phone`, `zone` and others). A key or class name in the copy may therefore read `...zero...`.
- The masked copy is for reading the layout. `<h1>` becomes `<h0>`, `colspan="3"` becomes `"0"`, `\u003c` becomes `\u000c`, and JSON numbers such as
  `000` no longer load as JSON.
- File names are kept and printed as given. A page that is not UTF-8 is refused by name.
- The form of the November fetch logs is not in the record. A line counts when exactly one blank-separated column is a whole address. A log
  with commas gives no address, only a count.
- By the file-hash rule a step records sha256 values. The order names what is printed, and no hash is in it, so none is printed.

Connection:
- The transport's `RUN_BROKEN` and `CLOCK_STUCK` are page failures like the others, as the order says: the remaining pages fail, the run goes on to its report.
- The log row has no column for a failure code: a request without an answer shows status `null`.
- If the system clock is set back during a run, the scraper's own time check stops it (`TRANSPORT_FAULT`), as before.
- The settings file has five new required keys, so an older copy of it is refused.

## Tests and faults

Python `~/venvs/torch/bin/python`; the system Python has no numpy, which `utils/__init__.py` imports.

| File | Result |
|---|---|
| `tests/test_scraper_transport_adapter.py` | cannot load on the base (26 tests); 26 pass now |
| `tests/test_scraper_mask_saved_pages.py` | cannot load on the base (17 tests); 17 pass now |
| `tests/test_scraper_u4.py` | 146 pass on the base; 146 pass now |
| `tests/test_scraper_fetch_transport.py`, `_attack_s536a`, `_s545a`, `_s553a` | 65, 26, 41, 47 pass (5 expected failures in s553a) |
| `tests/test_scraper_fetch_transport_attack_s565a.py` | all pass (1 expected failure), run in pieces |
| `tests/test_scraper_fetch_transport_mutants.py` | its clean control is green; **its fault list was not run to the end** (stopped at 45 s after two). The transport did not change |

**Planted faults:** 19 in the connection (18 caught at first: a gap fixed in code was missed; the test was made sharper; then 19), 23 in the masking
script, and the four new entries for the settings: 46 of 46 caught, each by a named test. The older fault list of U4: 173 of 173 killed too, on the new code.
A random check of the masking, 120,000 made-up strings of pieces such as `&#`, `\u003`, `%3`: at first 16 left a one-byte `%BD` (a half); fixed; then none.

**Paths looked at before running** (order, "Fixed paths"): none of these files names `/home/michael/distributed_prng_analysis`. U4's and the
adapter's roots are `tempfile.mkdtemp(prefix="u4test_")` (`tests/test_scraper_u4.py`, `Base.setUp`), and all pointer, ledger and seal names sit
under it; the masking tests use `tempfile.mkdtemp(prefix="mask_test_")`. The transport suites name no such file. I made that search for the
transport suites in the same call that ran them, not in one before it.

**One breach of the order, not planned:** a piece of the older U4 fault list passed 120 s and the tool moved it to the background by itself. The next
three commands then ran beside it for about two minutes, so more than one test process was running. The two pieces that ran beside it on the
same tree gave no usable result and were run again alone. The highest memory of any of these test files was 68 MB; nothing was stopped for memory.

## Left on this machine

Nothing outside this worktree: the trees `/tmp/l133a_base` and `/tmp/l133a_new` and my scratch files are removed, and so are five folders
`/tmp/s565a_g3_*` and one `/tmp/u4test_*` that stopped test runs of mine had left (made-up data only).

## What the landing proof still owes

- The older U4 list once more after item 6's package lands: both change `daily3_scraper.py`, `tests/test_scraper_u4.py` and the fault list.
- The transport's own fault list, if the proof rule asks for it (no transport byte changed).
- `docs/PROJECT_FILE_CATALOG.md` and rows B230 and B78 name the missing connection; the lead updates them at landing.
- A Claude attack, then Beta.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
