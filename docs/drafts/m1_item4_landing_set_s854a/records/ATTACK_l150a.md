# ATTACK l150a: M1 item 4, the scraper gets its fetch transport; the masking script (package l133a)

## Prior record

**Searches run** (this worktree, base `7fae296`):
- `grep -rlE "scraper_transport_adapter|mask_saved|open_fetch_run|TRANSPORT_NOT_LANDED"` and `grep -rlEi "redirect"` over `docs/PROJECT_FILE_CATALOG.md`,
  `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`, `docs/TB_RULING_*` (this holds `TB_RULING_REQUEST_*`),
  `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md` (one chapter file with a blank in its name was not read by the command).
  First search: only the two requests X-FETCH-TRANSPORT R1 and X-U4-SCRAPER R1.
- `grep -niE "dry run.*(floor|known|raw)|known line|every page fail|exit 0" docs/drafts/u4_land_20261224/READY_U4_r7.md`;
  `grep -n "B230\|B78" docs/TODO_CONSOLIDATED.md`; READY_U4_r7 "NOT BUILT" and "Owner points still open".

| Item | Label |
|---|---|
| B1, a page read under the wrong name | ALREADY RECORDED (READY_l133a, "For the lead to decide first", 1). NEW: with two sites wrong values are staged; one site gives false notices |
| B2, marked packed text stays readable | NEW (READY states only text **without** the mark) |
| G1 to G7 | NEW |
| N1, the old module text | ALREADY RECORDED (READY_l133a, point 2; READY_U4_r7 "Result") |
| N2 to N6 | NEW |
| Pages, readers, limits, first robots read, all open | ALREADY RECORDED (READY_U4_r7, "Owner points still open", 1, 2, 4) |

Nothing here CHANGES A RULING. **Not searched:** the host, ser8 archives, the private repository, the ruling files, the saved pages and their fetch
logs (not looked for), any web page.

## Result

**BREAK 2, GAP 7, NIT 6.** The connection itself holds. Off is off, all five settings are checked before the intake, each failure tried ends as it
should, and the log equals what was sent. One rule is missing (B1). The masking script says `masked` for a page out of which draws can still be read (B2).

### BREAK

**B1. A page is read under the wrong name** (`utils/scraper_transport_adapter.py:50-51`). Runs: `out_redirect.txt`.

| Case (made up) | Package | With the refusal |
|---|---|---|
| A. One site, midday page redirects to its evening page | right draws staged, **2 false `BACKUP_DIFFERS` notices** | page fails, no false notice |
| B. The two pages redirect to each other | both fail, `REDIRECT_LOOP` | the same |
| C. Two sites redirect into a third site's pages, today's readers | both fail, the layouts differ | both fail |
| D. Official page 403, past the wait, one site redirects | right draws staged (another site agrees) | the same |
| **E. As D, but two sites redirect midday to evening** | **2 midday draws staged with a WRONG value; no notice; exit 0** | 0 staged, the draws wait |
| F. E without redirects | 4 right draws | the same |
| G. `/x` redirects to `/x/`, both listed | read twice | read once, under `/x/`; 4 right draws |

Case E needs lottery.net to be listed with one page for each session, as lotterycorner is today; I gave it that reader for the run. With today's
made-up lottery.net reader (the session stands in each row) it cannot happen. The readers are to be redone, so it must not rest on that. A stored draw
is never compared with a site again (owner's source rule 1), so no later run of the scraper would find it.

**The refusal goes in, exactly so:** in `_Run.fetch`, in the `else:` branch, before the `return` of line 51. If `(page.host, page.path)` equals
`(host, path)`, return the page as now. If not, set `code` to one fixed word, for example `REDIRECTED_TO_OTHER_PAGE`, and fall through to lines 52-54,
which already give the time of the last request sent.
- Right place: yes. The transport's rule 9 stays as it is, and the robots read does not pass here.
- Enough: yes for all seven cases. I put these lines into my scratch tree: `test_scraper_u4.py` 146 pass; in the adapter's file one test of 26 turns red,
  `test_redirect_to_another_listed_page_is_read_under_the_first_name`. That test holds today's behaviour and must be turned round.
- A good page lost: none that is not also read under its own name. The cost: an address that always redirects fails in every run, and a failed page
  stops the "never drawn" skip for its dates (`draw_source_decide.py`, rule 7). So **list the final address only.**

**B2. A marked packed text stays readable and the file is reported `masked`** (`scripts/scraper_mask_saved_pages.py:34`, `BASE64_RE`). Runs: `out_mask.txt`.
The pattern stops at the first character outside its set and knows only small letters. Made-up content `{"draw":"7-3-1",...}`:

| Form | Digits read back from the copy |
|---|---|
| `;base64,` in one piece | none |
| `;base64,` and then lines (exported SVG pictures are often written so) | 2, 3, 4 |
| `;base64, ` with a blank after the comma | 1, 2, 3, 4, 7 (the whole draw) |
| `;base64,` with `&#10;` or `&#43;` inside | up to the whole draw |
| `;BASE64,`, or `;base64%2C` | the whole draw; for `%2C` 2 and 3 |
| a saved `.mhtml` page (`Content-Transfer-Encoding: base64`), a plain JSON value, `atob('NzMx')` | the whole draw; READY states this as a limit |

The second look (`:83-85`) cannot see it, because letters are left, not digits. This matters because the copies are made to be read by people and agents
who may not see a draw. Whether a November page holds such a form is not known; nobody may look. READY's "without the mark" is therefore not true as worded.

### GAP

- **G1.** A number word cut by an invisible character stays: `se&shy;ven`, the bare soft hyphen, `&#8203;`, `&zwnj;`, `\u200b`, also full-width letters and
  `s\145ven`. A browser shows "seven". READY names only the cut by a tag. The file reads `masked`. (`:28`, `:64-67`)
- **G2.** An older settings file, a missing key and a misspelt key all give only `CONFIG_REFUSED: limits`. No key is named, and every other bad limit is hidden
  (`utils/scraper_config.py:182-185`). The form is older; five more keys make it likelier. READY says "refused", not in which words.
- **G3.** Two faults in the connection are caught by no test: an unknown extra key in `limits` is accepted (C6), and `except T.FetchError` widened to
  `except Exception` (`adapter:48`), which would turn a program fault into an ordinary page failure. By run, the package does right in the second case: exit 4, `INTAKE_ABORTED`, no text shown.
- **G4.** File names with `?`, `=`, `,`, `&`, `%` or a leading dot are `NOT WRITTEN: not a plain file name` (`:122`). Saving tools often write such names.
  It is safe, but such a page cannot be masked without renaming the original, and READY does not say it.
- **G5.** No test holds the rights of a copy (0600 to 0644: not caught). Without `O_NONBLOCK` a pipe hangs the test run instead of failing a test.
- **G6.** What a dry run leaves is not in READY, and this package makes it reachable. Once the settings are filled in, `daily3_scraper.py` **with no option** goes out at once.
  It writes an intent line and one known line for every draw shown into the real `predictions/outcome_known.jsonl` (`daily3_scraper.py:469`), and keeps each page it could read
  as `..._CONTAINS_UNSEEN.raw` (`:544`). A second dry run asks for every page again. By run: `out_rest.txt`.
- **G7.** A run in which every page fails (all 403, run cap 1, or a clock that stands still) ends with exit 0 and code `OK`. The cause stands only in the stage report.
  This is older behaviour ("a failed page never stops a run"), now reachable. The first dry run must be judged by its page details, not by its exit code.

### NIT

- **N1.** `daily3_scraper.py:16-17` still says that the transport is not on main; `TRANSPORT_NOT_LANDED` cannot come from the command line any more.
- **N2.** The adapter is loaded before the `try` (`:745-747`): if that file is missing, every command, also `--json`, ends in a raw Python error without a `[scraper]` line.
- **N3.** A folder with a final `/`, as the Tab key writes it, is refused with a text about links and the home folder. A missing parent folder reads "exists or cannot be made".
- **N4.** `--addresses` refuses a linked log, but follows a link in a folder above it. An address is printed whole, with any number in its query.
- **N5.** `&half;` stays (a half, no draw digit). The length of a number stays visible (`-70px` to `-00px`, `0px` to `0px`).
- **N6.** A time-out above the total time and a user agent with a leading blank are accepted.

## The points

**1. The probes of "that attack".** `attack1/` holds only the brief of the build: **no probes, no planted faults, no logs**, although the order says so. There
was no attack before this one. In its place, what the builder itself found or stated:

| Builder's item | State | Run |
|---|---|---|
| Finding 1, wrong name | not fixed, and worse than stated (B1) | `probe_redirect.py` |
| Finding 2, old module text | not fixed, stated (N1) | read |
| A bad value writes no intent line | holds | `probe_settings.py`, fault X1 |
| Its 46 planted faults | the four in the U4 list killed; the other 42 are not in the package and cannot be run again | `out_u4_mutants.txt` |
| U4's fault list | 177 of 177 killed (173 old, 4 new) | `out_u4_mutants.txt` |
| 120,000 random strings, none left | mine: 452,982 strings of other pieces; left: `&half;`, and `Se&#xfven`, which a browser does not show as "seven" | `out_mask.txt` |

**2.** B1.

**3 and 10. Off is off: yes.** `out_off.txt`: 18 commands as real processes on both trees, in an empty network, with every socket call trapped. A control
call of the real sender ran into the trap. No command reached a sender or socket, and none changed or made a file. Fifteen give the same bytes and exit code. The plain command, `--withhold` and
`--stage` differ in the "Not set" list only: `stage_image_look_seconds` out, `limits.user_agent` in; same exit codes (0, 0, 2). With any one of the ten empty settings left empty, nothing
goes out (ten runs). With all set, the plain command reaches the sender and `--stage` stops at `STAGER_NOT_LANDED`.

**4. The settings** (`out_settings.txt`). Every refusal is exit 2, nothing sent, no folder made.

| Setting | Missing | Null, 0, negative, text, 5.0, True | Too loose | Words he reads |
|---|---|---|---|---|
| `backoff_start_seconds` | refused | refused | 4 and 61 refused | `CONFIG_REFUSED: limits.backoff_start_seconds` |
| `backoff_ceiling_seconds` | refused | refused | 4 and 61 refused | same form; below the start: `transport.INVALID_BACKOFF` |
| `retry_after_limit_seconds` | refused | refused | 121 refused | same form |
| `crawl_delay_limit_seconds` | refused | refused | 61 refused | same form |
| `user_agent` | refused | null: "Not set", nothing fetched; empty, blank, number, list refused | not applicable | same form; `#`, a line end or a non-ASCII letter: `transport.INVALID_USER_AGENT` |

A missing key and an older file: only `limits` (G2). The new file with the old code: refused too, so both land together.

**5. One whole run** (`out_run.txt`). 21 cases. In 16 the log rows were compared with what was sent, row by row and in order, and in 5 (the clock cases) by their number: always equal.

| Case | End |
|---|---|
| slow (40 s of 30) | `REQUEST_TOO_LONG`, not asked again; row null, 514 bytes |
| cut, three times; cut once | `CONNECTION_ERROR` after 2 retries; good on the second try |
| empty | `KEYS_NOT_PARSED`; row 200, 0 bytes |
| too large (two ways) | `BODY_TOO_LARGE`; row null, with the bytes read |
| 404, 204, 206; 500 | `BAD_STATUS`, asked once; 500 three times |
| Retry-After 121; crawl delay 61; robots 500 | `RETRY_AFTER_TOO_LONG`; `CRAWL_DELAY_TOO_LONG`; `ROBOTS_UNREADABLE` |
| sender gives no answer object | `SEND_FAILED` |
| clock set back, by 1 h or only 3 s, during a request | exit 4, `TRANSPORT_FAULT`; request log and run report are written |
| clock set forward 1 h | the run goes on |
| a sleep that does not move the clock | page failures `CLOCK_STUCK`, exit 0 (G7) |

**6. Item 6 on top.** Lines of this package in `daily3_scraper.py`: `:445` (in `read_keys`), `:560-561` (in `go()`, directly after the `STAGER_NOT_LANDED` check
`:558-559` and before the two `private_dir` lines), `:745-747` (the head of `main()`). Item 6 will probably touch the last two places: it has to give `Env` a stager, which is
line 747, and the check at `:558`. If it replaces line 747 as a whole, the transport is lost; `test_main_hands_the_adapter_over` catches that (fault X3). The same test asserts that the
stager is `None` and that `--stage` stops, so item 6 must change it. `hand_over` (`:658`) is not touched here. Item 6's package was not in my inputs.

**7. Before the first dry run on the real pages, in order.** "OWNER" marks what only the owner can give.

| # | What | Where |
|---|---|---|
| 1 | The refusal of B1 lands | `utils/scraper_transport_adapter.py:50-51` |
| 2 | B2 is closed, or accepted by name; then the lead masks the saved pages | `scripts/scraper_mask_saved_pages.py:34` |
| 3 | **OWNER:** which exact pages, final addresses only | `configs/scraper_6p2.json:28-31`, `host` and `pages`. `--addresses` lists what was asked in November |
| 4 | The four readers are redone against the masked copies. Without this every page ends as `KEYS_NOT_PARSED`, nothing of it is kept, and the run teaches nothing | `utils/scraper_sources.py:5`, parsers `:77-196` |
| 5 | **OWNER:** the text a site sees | `configs/scraper_6p2.json:20` |
| 6 | **OWNER:** five limits. A host needs 1 robots request and 1 for each page, up to 3 times that with retries. With five pages on four hosts: 9 requests at best, 27 at worst; lotterycorner alone 3 to 9 | `:21-25` |
| 7 | **OWNER:** yes to the one-time robots read of each site | `utils/scraper_fetch_transport.py`, rule 8: "it needs the owner's yes at that time" |
| 8 | **OWNER:** yes to the dry run itself, knowing G6: the draws it shows count as known from then on, and the pages it could read stay on disk | `daily3_scraper.py:469`, `:544` |

Points 3, 5 and 6 are the last thing between a plain command and a contact, so the filled-in file should land only with yes 7 and 8. `provenance` (`:28-31`) may stay `UNKNOWN`; it is accepted.
Not needed for a dry run: item 6, the stager, the timer.

**8. The masking script.** Digits: B2 and G1 get through. Held: script blocks, attributes, comments, decimal and hex entities with or without `;`, doubled `&amp;`, `\u`, `\x`, `\u{}`, octal, `%`, `%u`, digits of
other scripts, and file names inside a page. A drawn sign (playing card, clock) stays, as stated. Paths (`out_mask_cmd.txt`): target inside the source, linked folder, relative path, existing target and
second start are refused; sources were unchanged. A cut write says `WRITE FAILED`, exit 2, and leaves a cut copy with only zeros in it, as READY says. The commands work as written in READY (N3 for a final `/`). A 3.4 MB page takes 6 s.

**9 and 12. Planted faults: 54, of which 49 caught, each by a named test** (`faults_l150a.py`; clean tree green before and after).

| Fault | Caught by |
|---|---|
| X1 open the run after the first folders are made | `test_a_setting_the_transport_refuses_leaves_no_intent_line` |
| X2 the first page only is allowed | `test_a_setting_the_transport_refuses_leaves_no_intent_line` |
| X3 main() gives no transport | `test_main_hands_the_adapter_over` |
| X4 main() replaces a given env | `test_a_setting_the_transport_refuses_leaves_no_intent_line` |
| X5 open a second run inside the intake | `test_transport_gets_the_limits_and_exact_addresses` |
| X6 open before the stager check | `test_main_hands_the_adapter_over` |
| C1 start may be 600 | `test_ruled_limits_cannot_be_loosened` |
| C2 ceiling may be 61 | `test_ruled_limits_cannot_be_loosened` |
| C3 Retry-After limit may be 121 | `test_ruled_limits_cannot_be_loosened` |
| C4 crawl delay limit may be 61 | `test_ruled_limits_cannot_be_loosened` |
| C5 a missing key is taken | `test_each_missing_or_broken_value_refuses` |
| C6 an unknown key is taken | **not caught** |
| C7 user agent of any type | `test_each_missing_or_broken_value_refuses` |
| C8 a null user agent is not listed | `test_every_command_with_the_committed_settings` |
| J1 committed Retry-After limit 60 | `test_committed_values` |
| J2 committed image look 60 | `test_committed_values` |
| J3 committed user agent filled in | `test_committed_values` |
| A1 the gap is always 5 | `test_a_page` |
| A2 time-out and total time swapped | `test_each_setting_by_name_and_value` |
| A3 start and ceiling swapped | `test_each_setting_by_name_and_value` |
| A4 Retry-After limit from the crawl limit | `test_each_setting_by_name_and_value` |
| A5 a page gets the time of now | `test_a_page` |
| A6 a failure gets the time of the first request of the fetch | `test_each_failure_is_an_outcome` |
| A7 a failure always gets now | `test_each_failure_is_an_outcome` |
| A8 any exception is a page failure | **not caught** |
| A9 robots rows left out of the log | `test_a_failure_without_a_request_has_the_time_of_now` |
| A10 status shows the failure code | **not caught** |
| A11 a failure keeps ok True | `test_each_failure_is_an_outcome` |
| A12 the error is raised with its chain | `test_a_refused_setting_is_a_config_error_without_a_chain` |
| A13 no code is kept | `test_a_failure_without_a_request_has_the_time_of_now` |
| A14 a success row is lost | `test_a_failure_without_a_request_has_the_time_of_now` |
| M1 copies readable by others | **not caught** |
| M2 a copy may be written over | `test_a_copy_is_never_written_over` |
| M3 target inside the source allowed | `test_folders` |
| M4 target may exist | `test_folders` |
| M5 a link as a source is followed | `test_a_link_is_not_followed` |
| M6 one round only | `test_masking_that_makes_a_new_number` |
| M7 no second look | `test_a_second_look_guards_the_file` |
| M8 nine is no number word | `test_words` |
| M9 seven is an ordinary word | `test_words` |
| M10 a fault shows its text | `test_a_fault_shows_no_content` |
| M11 double-escaped entities stay | `test_every_digit_of_every_script` |
| M12 base64 stays | `test_packed_data_in_a_page` |
| M13 exit 0 always | `test_a_copy_is_never_written_over` |
| M14 the log mode prints a glued column | `test_only_the_address_column` |
| M15 private characters stay | `test_unknown_and_private_characters` |
| M16 latin-1 pages are taken | `test_refused_by_name` |
| M17 compressed pages are taken for text | `test_refused_by_name` |
| M18 \u{..} is not seen | `test_every_digit_of_every_script` |
| M19 the home folder as a source | `test_folders` |
| M20 a pipe is opened and waited for | **not caught** |
| M21 half a UTF-8 percent form | `test_every_digit_of_every_script` |
| M22 the read size is not printed | `test_a_second_look_guards_the_file` |
| M23 the left-out count goes to standard output | `test_only_the_address_column` |

A8 as planted still aborts the run (`KeyboardInterrupt` has no code), and A10 changes nothing in the log, because `request_log` drops a status that is no number: both harmless. A8 in its
harmful form (`except Exception`) was run separately: 26 and 146 tests stay green, so it is a gap (G3).

**11.** No line of the package or of READY rests on the withdrawn test (search for "counted test", "commitment", "independent schedule", "uncounted": no hit).

**13. Is each READY sentence true?** Checked and true: 73 and 163 lines; 26, 17 and 146 tests, the two new files cannot load on the base; `mask_script.diff` applies alone; the command table;
"No command made a file"; the three places in `daily3_scraper.py`. Not true as worded, or not enough:

| Sentence | Why |
|---|---|
| "inside packed text without the mark `;base64,`" | text **with** the mark stays too (B2) |
| "as a word split by a tag" | also by an invisible character (G1) |
| "The run still staged the right draws, because the other sites outvoted it" | true for one site; not with two (B1, E). The two false notices are not named |
| "46 of 46 caught, each by a named test" | 42 of the faults are not in the package; not checked |
| "an older copy of it is refused" | true, but the words name no key (G2) |
| "Nothing outside this worktree" | no folder of that job was found in `/tmp`; more was not looked at |

**What is left**, on base `7fae296` with the package: `utils/scraper_transport_adapter.py:51` (B1); `scripts/scraper_mask_saved_pages.py:34` (B2), `:28` (G1), `:122` (G4);
`utils/scraper_config.py:182-185` (G2); `tests/test_scraper_transport_adapter.py` (G3; the redirect test to turn round); `tests/test_scraper_mask_saved_pages.py` (G5);
`daily3_scraper.py:16` (N1), `:469` and `:544` (G6), `:745` (N2).

**14. The smallest part that does the job** (real draws come in by themselves):

| Hunk | Needed | Why |
|---|---|---|
| `utils/scraper_transport_adapter.py` | yes | the two parts speak different forms; it adds no retry, wait or gate. The refusal is missing |
| `daily3_scraper.py`, `main()` | yes | hands the transport over |
| `daily3_scraper.py`, `go()` and `read_keys` | yes | a bad setting leaves no intent line |
| `utils/scraper_config.py`, five settings | yes | the transport refuses to open without them |
| `configs/scraper_6p2.json`, five settings | yes | ruled values; the user agent empty |
| `configs/scraper_6p2.json`, image look 900 | not for a dry run; yes for `--stage` | the advisor's value, one line |
| `scripts/scraper_mask_saved_pages.py` | yes, once | the readers cannot be redone without it. It is no part of the running system |
| its `--addresses` mode | useful, not necessary | gives the owner the list for point 3 |
| the four test and fault files | yes | 49 of my 54 faults are seen by them |

## How I worked

- First command: `7fae296`. `sha256sum -c --quiet SHA256SUMS_lead`: no complaint. `pkg/` and `first/` hold the same package and READY. The package was built on `7569cf9`; no file it changes differs between the two commits, and it applies.
- **Fixed paths**, looked at before running: no test file or script names `/home/michael/distributed_prng_analysis`. All pointer, ledger and seal names lie under `self.root` = `tempfile.mkdtemp(prefix="u4test_")`
  (`tests/test_scraper_u4.py:190`); masking tests `mkdtemp(prefix="mask_test_")` (`:61`); transport suites `mkdtemp` (their `:764`, `:335`, `:407`, `:489`, `:2573`). The unit text `docs/scraper_6p2/*.service.txt` names the real folder; it is only read as text.
- Suites on the package, one test process at a time: adapter 26, masking 17, U4 146 (base 146), transport 65, 26, 41, 47 (5 expected failures), s565a all 22 cases in pieces (1 expected failure). All green. The transport's own fault list was not run; its file is unchanged.
- **Said openly:** my first trees lacked `miner/` and some root modules, so the first runs were red on base and package alike; with those files they are green. My first trap broke `ssl` and was repaired. In the first try of s565a three cases hit my own time cap of 12 s and three were not started; all six passed with more time.
- No contact: no page, host or socket. No saved page or fetch log was looked for. Nothing in the background. Highest memory of a suite: 68 MB. No commit, push, branch or stash.
- Two trees, first in `/tmp`, then moved to `/dev/shm` (U4's file: 35 s there, 4 s here). Both places are removed.

Nothing here measures hit rate.
