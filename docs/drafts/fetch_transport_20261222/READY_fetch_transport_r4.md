# READY — `utils/scraper_fetch_transport.py` Fix Round 4 (`g915a`)

## Prior record

- **Base:** `520cec2c8c687e0f7a111c00797e9ea90aa4c19d` (checked via `git rev-parse HEAD`, matched in full).
- **Working tree at handoff (`git status --short` before writing READY):**
  - `M utils/scraper_fetch_transport.py`
  - `M tests/test_scraper_fetch_transport.py`
  - `M tests/test_scraper_fetch_transport_attack_s553a.py`
  - `M tests/test_scraper_fetch_transport_attack_s565a.py`
  - `M tests/test_scraper_fetch_transport_mutants.py`
  - `?? GEMINI_RUN_RULES.md` (run rules supplied by lead; kept out of edits)
- **Governing rulings:**
  - Owner 2026-12-22 9:35 AM PST (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:4271-4278`), verbatim from brief:
    > ==== Owner approval, 2026-12-22 9:35 AM PST (lead's chat): "Approved: act on ADVISOR_TO_LEAD, 9:25 AM block." Block text follows verbatim. ====
    >
    > ## 2026-12-22 9:25 AM block — answers to the 9:09 AM batch of four
    >
    > The owner's approval of this block is his answer to questions 1 to 4.
    >
    > 1. **Retry waits: yes as recommended.** 5 s, then 10 s, never above 60 s. A site that asks for more than 2 minutes is not asked again in this run and counts as unread. All are settings. This is the "retry quietly" of U2 rule 3; the 24-hour wait and the backups are unchanged.
    > 2. **What it may fetch: yes as recommended, with one case added.** Only the exact hosts and paths in the config. A redirect is followed only to a listed address, and each one is counted. No robots file: go on. A robots file that cannot be read: that site is unread for this run. **Added:** a robots file that is read and disallows the path: that site is unread for this run, log line only. No new notice; U2 rule 8 is unchanged.
  - Owner 2026-12-22 11:15 AM block (`RF:4349`, rules a–g: settings with no defaults, redirects, keep `urllib.robotparser` as stated limit, `Crawl-delay` up to 60 s, two `Retry-After` take longer, cut page is a failed request, host without dot refused).
  - Owner 2026-12-22 12:55 PM block (`RF:4445-4455`, the seven round-2 rulings in module docstring).
  - Owner 2026-12-22 3:24 PM block (`RF:4701`, round 3 G1–G4; connect/handshake timeout kept as stated limit).
  - Owner 2026-12-22 5:21 PM block (`RF:4834-4844`: wider path rule F5 accepted; F2 kept as stated limit; `s565a` shipped and counts pinned).
  - Owner 2026-12-22 6:30 PM block point 1: one fix round for Team Beta's four live objections (R1–R4) plus Q3/Q7 wording fixes.
- **Beta review:** `docs/exchange/from_beta/X-FETCH-TRANSPORT_R1_BETA_REVIEW.md` (thread `X-FETCH-TRANSPORT R1`, 2026-12-22; review request `docs/exchange/to_beta/X-FETCH-TRANSPORT_R1_ALPHA_REVIEW_REQUEST_fetch_transport.md`).
- **Searches run:**
  - `git rev-parse HEAD`, `git status --short`, `git ls-files`, `git log -10 --oneline`
  - `grep -rn -e 'FETCH-TRANSPORT' docs/exchange/` (`LEDGER.md:176-177`, review request, Beta review)
  - `grep -rn -e 'fetch_transport' docs/`, `grep -rn -e 'C25' docs/TODO_CONSOLIDATED.md`
  - `grep -rn -e 'scraper_fetch_transport' utils/ tests/ docs/`
  - `grep -rn -e '%' tests/test_scraper_fetch_transport*.py`
  - `grep -rn -E -e '(except|raise)' utils/scraper_fetch_transport.py`
  - `grep -rn -i -E -e '(redact|bound|60|90|estimate|record)' utils/scraper_fetch_transport.py tests/test_scraper_fetch_transport.py tests/test_scraper_fetch_transport_attack_s553a.py tests/test_scraper_fetch_transport_attack_s565a.py`
  - Read `utils/scraper_fetch_transport.py`, all six test files, `X-FETCH-TRANSPORT_R1_BETA_REVIEW.md`, `X-FETCH-TRANSPORT_R1_ALPHA_REVIEW_REQUEST_fetch_transport.md`, `X-6P2-SCRAPER_R1_BETA_REVIEW.md`, `X-6P2-SCRAPER_R3_BETA_REVIEW.md`, `GEMINI_RUN_RULES.md`.
- **Not searched:** live datasets, pointers, draw files, ledgers, rig/Proxmox hosts, real websites, or files outside the worktree (other than this run's `.system_generated/steps` / `.system_generated/tasks` outputs). `FetchSettings` retains all 13 required fields with no defaults (`utils/scraper_fetch_transport.py:330-346`); no public field, flag, or code was added.

## Changes and red/green evidence (R1–R4 and wording)

| Item | Change & anchors | Red evidence | Green evidence |
|---|---|---|---|
| **R1 (Beta Q2)** | Added `_PERCENT_ESCAPE_RE`, `_FORBIDDEN_ESCAPED_BYTES` (`/?#&=;%\`), `_has_forbidden_percent_escape(path)`, and call in `_is_valid_path` (`utils/scraper_fetch_transport.py:189-190,899-927`). Keeps `urllib.robotparser` and round-3 F5 checks unchanged; refuses any listed page or listed redirect target carrying `%2f`/`%2F`, `%3f`/`%3F`, `%23`, `%26`, `%3d`/`%3D`, `%3b`/`%3B`, `%25`, or `%5c`/`%5C` with `FetchConfigError("INVALID_PATH")`, empty cause/context, no send/record/clock/sleep call. Tests in `tests/test_scraper_fetch_transport.py:3411-3608` (Beta's two reproductions, listed redirect target, safe `%20`, all 8 escapes in both cases, real `http.client` socket capture). Updated `tests/test_scraper_fetch_transport_attack_s565a.py:323-325` (`/%2F%2F[x/` moved from `UNCHANGED_OK` to `REFUSED`). | Unchanged round-3 module + new `main` R1 test: `Ran 62 tests`, `test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines` **FAILED** on all 15 `refused_paths` and `/redir%2Ftarget` (`AssertionError: FetchConfigError not raised`, exit 1). | Updated module + `main`: `Ran 62 tests`, `OK` (exit 0); `s565a`: `Ran 14 tests`, `OK (expected failures=1)` (exit 0); mutant `#58` (`r4 R1`), `#60` (`r4 R1b`), `#61` (`r4 R1c`) killed. |
| **R2 (Beta extra finding)** | Moved `self._close_host(host, ROBOTS_UNREADABLE)` and `raise FetchError(ROBOTS_UNREADABLE)` outside `except ValueError:` in `_load_robots_for_host` via `parse_ok = True/False` (`utils/scraper_fetch_transport.py:1673-1681`). Also moved `raise SendDeadlineExceeded()` outside `except (TimeoutError, socket.timeout):` via `timed_out_capped` in `_TimedCountingRawReader.readinto`, `_TimedCountingBufferedIO._read_via`, and `_TimedCountingBufferedIO.readinto` (`utils/scraper_fetch_transport.py:457-544`). Tests in `tests/test_scraper_fetch_transport.py:3611-3695` (`TestRound4R2RobotsTracebackLeak`). | Unchanged round-3 module + new `main` R2 tests: `test_r4_r2_malformed_robots_rule_has_no_context_or_marker_and_closes_host` **FAILED** (`AssertionError: ValueError("'ROBOTS_MARKER' does not appear to be an IPv4 or IPv6 address") is not None`); `test_r4_r2_timed_counting_reader_timeout_raises_outside_except` **FAILED** (`AssertionError: TimeoutError('HOST_OR_PATH_MARKER') is not None`). | Updated module + `main`: both R2 tests pass (`__cause__ is None`, `__context__ is None`, no marker in `traceback.format_exc()`, no page send, host remains closed on repeat call, exit 0); mutants `#59` and `#62` killed. |
| **R3 (Beta Q5)** | Upgraded `tests/test_scraper_fetch_transport_mutants.py:25-60,699-1133`: (a) `_STATUS_EXIT_CODES` enforces 1-to-1 exit code agreement in `_invoke_child` (`PROTOCOL_ERROR` on mismatch such as exit `-9` with `FAIL 1 ...`); (b) `_split_failures_and_errors` + `_is_tripwire_failure` separate `res.errors` and uncaught `Tripped`/`NetworkTripwireError` from genuine `AssertionError` failures (`TEST_ERROR`, exit `6`, never a kill; `main` replays clean source under `--failfast` and prints `PROBLEM (... clean_replay=...)`); (c) `_EXPECTED_EXECUTED` (`main=62, s536a=26, s545a=41, s553a=46`) and `_EXPECTED_XFAIL_IDS` (5 exact `NIT1..NIT5` IDs in `s553a`) are checked directly by `_run_child_suite`; skips yield `UNAVAILABLE` (exit `5`) and fail `_run_clean_control`; kept `test_GAP3_` and `TestG3Runner` external; updated `#41` match pattern for R2 (`:510-523`) and added mutants `#58–#62`; fixed `#8`, `#41`, `#48`, `#54` test assertions in `tests/test_scraper_fetch_transport.py:2496-2502,3038-3046,3131-3170` so those mutants kill by `AssertionError` rather than `TEST_ERROR`. Added Beta's 3 checks to `TestG3Runner` (`tests/test_scraper_fetch_transport_attack_s565a.py:438-553`). | Old round-3 runner + new `TestG3Runner` checks (`s565a`): **FAILED (failures=7, expected failures=1)** (exit 1) — old runner accepted `(rc=-9, FAIL ...)`, `(rc=0, FAIL ...)`, `(rc=-9, PASS ...)`, `(rc=1, PASS ...)`, merged `OSError` and `Tripped` into `FAIL 20`, and printed `clean control: GREEN` when `openssl` was hidden. Upgraded runner vs pre-fix `main` flagged `#8`, `#41`, `#48`, `#54` as `PROBLEM (main:TEST_ERROR:... (clean_replay=PASS))`. | New runner + `s565a`: `Ran 14 tests`, `OK (expected failures=1)` (exit 0); `--clean-only`: `clean control: GREEN (main=62, s536a=26, s545a=41, s553a=46)` (exit 0); all mutants `#1–#62` killed via assertion failures (exit 0). |
| **R4 (Beta Q6)** | Moved setup, `FetchSettings`/call execution, and environment/availability checks out of `@unittest.expectedFailure` into `setUp` (with `setUpClass` / `setUp` raising `unittest.SkipTest` on missing `openssl`, `PermissionError`/`OSError` on local TLS sockets, or `1e10 <= threading.TIMEOUT_MAX`) in `tests/test_scraper_fetch_transport_attack_s553a.py:250-260,1022-1239` (`N1–N5`) and `tests/test_scraper_fetch_transport_attack_s565a.py:121-147,234-305` (`F2`), leaving only the single stated-limit assertion inside each `@unittest.expectedFailure`. Added ordinary passing pin tests beside each of `N1`, `N2`, `N3`, `N4`, `N5`, and `F2`, plus updated `test_GAP3` pinned counts in `s553a:1089`. | `N5` previously executed `self.serve` + `self.call` inside `@unittest.expectedFailure` (`s553a:1106-1108`), which counted `PermissionError` as expected failure; `N1–N4` and `F2` executed setup/calls inside `@unittest.expectedFailure`. | `s553a`: `Ran 47 tests`, `OK (expected failures=5)` (exit 0, all 5 moved checks xfailed and all 5 new pins passed); `s565a`: `Ran 14 tests`, `OK (expected failures=1)` (exit 0, moved F2 check xfailed and F2 pin passed with 3 failed page attempts). |
| **Wording (Beta Q3, Q7)** | Updated `utils/scraper_fetch_transport.py:13-16,65-70,108-113`: added stated-limit bullet noting `60 s` (`D=30`, `t=10`, `N=2`, from `D + (N+1)*t`) is an estimate for the named blocking phases, not an enforced whole-request bound, listing outside phases (recorder callback after final measurement, resolver thread start, send, response processing, connection close); clarified in Rule 11 that `RequestRecord` objects are not redacted (they hold configured `host` and whole configured `path`; caller redacts at log boundary). Added docstring assertions in `tests/test_scraper_fetch_transport.py:2979-2984`. | N/A (wording-only change; verified existing docstring assertions still pass). | Docstring wording verified in `tests/test_scraper_fetch_transport.py:2979-2984` and all suites green. |

### Note on R4 pin verification vs Beta's measurements

- **N1 (`tests/test_scraper_fetch_transport_attack_s553a.py:1098-1104`):** Matches Beta — `Transfer-Encoding: gzip, chunked` returns status `200` with `b"3\r\nabc\r\n0\r\n\r\n"` (raw chunk framing in body).
- **N2 (`s553a:1113-1119`):** Matches Beta — `Content-Length: 3` followed by `Content-Length: 10` takes the first header and returns status `200` with `b"abc"`.
- **N3 (`s553a:1128-1134`):** Matches Beta — `Content-Encoding: gzip` with `Content-Length: 4` returns status `200` with the 4 supplied bytes `b"\x1f\x8b\x08\x00"`.
- **N4 (`s553a:1144-1161`):** Matches Beta — `Odd(BaseException)` from `send` escapes `fetch()` as `Odd`, records `(KIND_PAGE, 1, None, SEND_FAILED, 0)`, releases `_lock`, and leaves `_run_broken == False` so a subsequent `fetch` succeeds.
- **N5 (`s553a:1182-1235`):** Matches Beta's result (`SendTLSError`, 1 page attempt, `FetchError(TLS_ERROR)` even with `max_retries=2`), differing only in the TLS transport harness: our pin drives `TlsBase`'s real `127.0.0.1` loopback TLS server/client pair (and skips via `SkipTest` if `openssl` is missing or loopback sockets raise `PermissionError`/`OSError`), whereas Beta used `ssl.MemoryBIO` because Beta's host returned `EPERM` on loopback socket creation.
- **F2 (`tests/test_scraper_fetch_transport_attack_s565a.py:242-304`):** Matches Beta — `FetchSettings(..., request_deadline_seconds=1e10, max_retries=2)` opens a `FetchRun`, `HttpsSender` raises `SendConnectionError` with no connects (inner `OverflowError` on `Event.wait`), and `FetchRun.fetch` (with `/robots.txt` returning `200 Allow: /`) makes **three failed page attempts** (`attempt=1, 2, 3`, all `CONNECTION_ERROR`, waits `[5.0, 5.0, 10.0]`) before raising `FetchError(CONNECTION_ERROR)`.

## Suites run (baseline round-3 and final round-4)

### Baseline (unchanged round-3 source at `520cec2`)

| Command | Exit | Result & counts |
|---|---|---|
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport.py` | 0 | `Ran 59 tests in 1.834s`, `OK` (59 passed, 0 failed, 0 skipped, 0 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s536a.py` | 0 | `Ran 26 tests in 0.111s`, `OK` (26 passed, 0 failed, 0 skipped, 0 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s545a.py` | 0 | `Ran 41 tests in 0.647s`, `OK` (41 passed, 0 failed, 0 skipped, 0 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s553a.py` | 0 | `Ran 42 tests in 17.632s`, `OK (expected failures=5)` (37 passed, 0 failed, 0 skipped, 5 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s565a.py` | 0 | `Ran 10 tests in 35.405s`, `OK (expected failures=1)` (9 passed, 0 failed, 0 skipped, 1 expected failure, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --clean-only` | 0 | `clean control: GREEN (main=59, s536a=26, s545a=41, s553a=41)` |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 1 20` | 0 | 20/20 `killed` (old runner) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 21 40` | 0 | 20/20 `killed` (old runner) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 41 57` | 0 | 17/17 `killed` (old runner) |

### Intermediate red / replay runs

| Command | Exit | Result & purpose |
|---|---|---|
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport.py` (with R1+R2 tests on unchanged round-3 module) | 1 | `Ran 62 tests in 1.890s`, `FAILED (failures=18)` — R1 (15 subtests + listed redirect target) and both R2 tests failed as expected on round-3 source. |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s565a.py` (with new R3 tests against old round-3 runner) | 1 | `Ran 14 tests in 39.749s`, `FAILED (failures=7, expected failures=1)` — old runner accepted exit `-9`/`0`/`1` mismatches, merged `OSError` and `Tripped` into `FAIL 20`, and stayed `GREEN` with `openssl` hidden. |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 1 20` (new error-aware runner before fixing `main` test assertions) | 1 | 19/20 `killed`; `#8 certificate check off: PROBLEM (main:TEST_ERROR:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup (clean_replay=PASS))`. |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 21 40` (new error-aware runner before fixing `main` test assertions) | 0 | 20/20 `killed`. |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 41 62` (new error-aware runner before fixing `main` test assertions) | 1 | 19/22 `killed`; `#41 s545a X24`, `#48 r2 change 4c`, `#54 r3 G1` flagged `PROBLEM (main:TEST_ERROR:... (clean_replay=PASS))`. Resolved all 4 in `tests/test_scraper_fetch_transport.py` by catching unexpected errors and failing with `self.fail(...)`. |

### Final (round-4 code and tests)

| Command | Exit | Result & counts |
|---|---|---|
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport.py` | 0 | `Ran 62 tests in 1.712s`, `OK` (62 passed, 0 failed, 0 skipped, 0 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s536a.py` | 0 | `Ran 26 tests in 0.114s`, `OK` (26 passed, 0 failed, 0 skipped, 0 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s545a.py` | 0 | `Ran 41 tests in 0.829s`, `OK` (41 passed, 0 failed, 0 skipped, 0 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s553a.py` | 0 | `Ran 47 tests in 17.824s`, `OK (expected failures=5)` (42 passed, 0 failed, 0 skipped, 5 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s565a.py` | 0 | `Ran 14 tests in 44.856s`, `OK (expected failures=1)` (13 passed, 0 failed, 0 skipped, 1 expected failure, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --clean-only` | 0 | `clean control: GREEN (main=62, s536a=26, s545a=41, s553a=46)` |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 1 20` | 0 | 20/20 `killed` (`Duration: 32s`) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 21 40` | 0 | 20/20 `killed` (`Duration: 18s`) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 41 62` | 0 | 22/22 `killed` (`Duration: 37s`) |

## Mutant table (all IDs 1–62 and clean control)

- **Clean control:** `clean control: GREEN (main=62, s536a=26, s545a=41, s553a=46)` (0 skips, exact executed test counts and 5 strict xfail identities verified).
- **Replay of pre-fix error-based kills (`#8`, `#41`, `#48`, `#54`):** under the upgraded runner, before updating `tests/test_scraper_fetch_transport.py`, `#8` (`test_r3_g1_bounded_name_lookup`), `#41` (`test_r2_c08_docstring_and_attack_mutant_killers`), `#48` (`test_r2_c04_crawl_delay_decimal_longest_invalid_and_groups`), and `#54` (`test_r3_g1_bounded_name_lookup`) each failed with `TEST_ERROR` rather than `AssertionError`; replaying `main` against the clean source under `--failfast` gave `clean_replay=PASS` for all four. After resolving those four test assertions so unexpected exceptions fail with `self.fail(...)`, all 62 mutants are killed cleanly by `AssertionError`.

| ID | Mutant | Status | Killing test |
|---|---|---|---|
| #1 | ignore Retry-After | killed | `main:TestRound1FixesAndRules.test_c02_retry_after_long_digits_leading_zeros_and_multiple_headers` |
| #2 | exceed the run cap | killed | `main:TestRule5Caps.test_retries_and_redirects_count_even_when_cap_checked_later` |
| #3 | exceed the host cap | killed | `main:TestRule5Caps.test_host_cap_exact_boundary_blocks_host_while_other_host_works` |
| #4 | fetch a page that is not listed | killed | `main:TestRound1FixesAndRules.test_c13_and_attack_survivor_killers` |
| #5 | drop the timeout argument | killed | `main:TestRule14HttpsSender.test_https_sender_method_headers_timeout_tls_and_close_on_success` |
| #6 | retry a 404 | killed | `main:TestRule10Success200Only.test_only_status_200_succeeds_others_return_bad_status` |
| #7 | skip robots.txt | killed | `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` |
| #8 | certificate check off | killed | `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` |
| #9 | send POST | killed | `main:TestRound4R1EncodedSeparators.test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines` |
| #10 | leave retries out of the cap | killed | `main:TestRule5Caps.test_host_cap_exact_boundary_blocks_host_while_other_host_works` |
| #11 | leave redirects out of the cap | killed | `main:TestRule5Caps.test_retries_and_redirects_count_even_when_cap_checked_later` |
| #12 | fetch with no cap set | killed | `main:TestRound1FixesAndRules.test_c06_fetch_run_constructor_validates_directly` |
| #13 | fetch with no timeout set | killed | `main:TestRule1And2SettingsAndOpenFetchRun.test_missing_cap_or_timeout_fails_with_code_and_calls_nothing` |
| #14 | drop the gap | killed | `main:TestRound1FixesAndRules.test_c02_retry_after_long_digits_leading_zeros_and_multiple_headers` |
| #15 | follow a redirect without the list check | killed | `main:TestRound1FixesAndRules.test_c10_relative_single_slash_redirects` |
| #16 | read an unreadable robots file as "no robots file" | killed | `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` |
| #17 | put the sender's exception text in FetchError | killed | `main:TestRound1FixesAndRules.test_c12_body_cuts_short_body_and_tls_boundaries` |
| #18 | no backoff ceiling | killed | `main:TestRule6RetriesAndBackoff.test_backoff_ceiling_reached` |
| #19 | ask a closed host again | killed | `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` |
| #20 | let a connection through the tripwire | killed | `main:TestNetworkTripwire.test_01_tripwire_trips_on_all_socket_primitives` |
| #21 | redirect into a closed host | killed | `main:TestRound1FixesAndRules.test_c13_and_attack_survivor_killers` |
| #22 | dispatch time set to end time | killed | `main:TestRound1FixesAndRules.test_c13_and_attack_survivor_killers` |
| #23 | robots checked for '*' | killed | `main:TestRound1FixesAndRules.test_c13_and_attack_survivor_killers` |
| #24 | robots loop not detected | killed | `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` |
| #25 | change 1: robots redirect to listed page re-reads robots | killed | `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` |
| #26 | change 2: Retry-After takes first valid header instead of longest | killed | `main:TestRound1FixesAndRules.test_c02_retry_after_long_digits_leading_zeros_and_multiple_headers` |
| #27 | change 3: unexpected send error mapped to CONNECTION_ERROR | killed | `main:TestRound1FixesAndRules.test_c03_unexpected_send_errors_malformed_response_and_base_exceptions` |
| #28 | change 4: robots decoded without BOM strip | killed | `main:TestRound1FixesAndRules.test_c04_robots_utf8_bom_stripped_and_invalid_utf8_refused` |
| #29 | change 5: HttpsSender leaks unexpected read error text | killed | `main:TestRound1FixesAndRules.test_c05_https_sender_maps_unexpected_exceptions_and_always_closes` |
| #30 | change 6: FetchRun constructor skips settings validation | killed | `main:TestRound1FixesAndRules.test_c06_fetch_run_constructor_validates_directly` |
| #31 | change 7: host without a dot accepted | killed | `main:TestRound1FixesAndRules.test_c07_hosts_dot_and_inet_aton_checked_without_socket` |
| #32 | change 8: stuck monotonic clock ignored in wait loop | killed | `main:TestRound1FixesAndRules.test_c08_wait_loop_rechecks_clock_and_stops_on_clock_stuck` |
| #33 | change 9: HttpsSender omits body size cap check | killed | `main:TestRound1FixesAndRules.test_c09_body_size_and_request_deadline_limits` |
| #34 | change 10: single-slash relative redirect refused | killed | `main:TestRound1FixesAndRules.test_c10_relative_single_slash_redirects` |
| #35 | change 11: Crawl-delay over limit accepted | killed | `main:TestRound1FixesAndRules.test_c11_crawl_delay_honoured_up_to_limit_and_over_limit_closes_host` |
| #36 | change 12: short body with Content-Length accepted as complete | killed | `main:TestRound1FixesAndRules.test_c12_body_cuts_short_body_and_tls_boundaries` |
| #37 | s545a C9: FetchRun skips body size re-check | killed | `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` |
| #38 | s545a X03: negative bytes_received accepted | killed | `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` |
| #39 | s545a X15: redirect hops not added to seen | killed | `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` |
| #40 | s545a X19: later longer Retry-After not kept | killed | `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` |
| #41 | s545a X24: robotparser ValueError escapes | killed | `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` |
| #42 | r2 change 1: socket reader omits deadline check | killed | `main:TestRound3FixesAndRules.test_r3_g4_42_pre_read_deadline_boundary` |
| #43 | r2 change 1b: socket timeout not capped to remaining deadline | killed | `main:TestRound2FixesAndRules.test_r2_c01_every_socket_read_timed_and_timeout_capped` |
| #44 | r2 change 2: socket reader omits wire byte limit | killed | `main:TestRound2FixesAndRules.test_r2_c02_wire_bytes_counted_with_overhead_allowance` |
| #45 | r2 change 3: FetchRun omits post-send deadline check | killed | `main:TestRound2FixesAndRules.test_r2_c03_fetchrun_deadline_checked_for_any_sender` |
| #46 | r2 change 4a: Crawl-delay takes last value instead of longest | killed | `main:TestRound2FixesAndRules.test_r2_c04_crawl_delay_decimal_longest_invalid_and_groups` |
| #47 | r2 change 4b: malformed Crawl-delay ignored instead of ROBOTS_UNREADABLE | killed | `main:TestRound2FixesAndRules.test_r2_c04_crawl_delay_decimal_longest_invalid_and_groups` |
| #48 | r2 change 4c: decimal Crawl-delay rejected | killed | `main:TestRound2FixesAndRules.test_r2_c04_crawl_delay_decimal_longest_invalid_and_groups` |
| #49 | r2 change 5: TLS suppress_ragged_eofs left True | killed | `main:TestRound2FixesAndRules.test_r2_c05_tls_cut_vs_proper_close_on_lengthless_body` |
| #50 | r2 change 6: broken run allowed to continue | killed | `main:TestRound2FixesAndRules.test_r2_c06_run_broken_on_clock_sleep_or_record_fault` |
| #51 | r2 change 6b: clock/record fault in send ignored instead of RUN_BROKEN | killed | `main:TestRound2FixesAndRules.test_r2_c06_run_broken_on_clock_sleep_or_record_fault` |
| #52 | r2 change 7a (N1): last body piece retained in frame | killed | `main:TestRound2FixesAndRules.test_r2_c07_n1_no_body_bytes_in_frames_and_n4_no_backslash_path` |
| #53 | r2 change 7b (N4): backslash accepted in listed path | killed | `main:TestRound2FixesAndRules.test_r2_c07_n1_no_body_bytes_in_frames_and_n4_no_backslash_path` |
| #54 | r3 G1: lookup wait omits deadline bound | killed | `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` |
| #55 | r3 G2: malformed listed path '//' accepted | killed | `main:TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused` |
| #56 | r3 G4 (M38): robots group not ended on Allow/Disallow/Request-rate | killed | `main:TestRound3FixesAndRules.test_r3_g4_m38_robots_group_boundary` |
| #57 | r3 G4 (#42/M01 recheck): socket reader omits pre-read deadline check | killed | `main:TestRound3FixesAndRules.test_r3_g4_42_pre_read_deadline_boundary` |
| #58 | r4 R1: encoded-separator refusal removed | killed | `main:TestRound4R1EncodedSeparators.test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines` |
| #59 | r4 R2: malformed robots raise moved back inside except ValueError | killed | `main:TestRound4R2RobotsTracebackLeak.test_r4_r2_malformed_robots_rule_has_no_context_or_marker_and_closes_host` |
| #60 | r4 R1b: percent-escape check omits lowercase hex digits | killed | `main:TestRound4R1EncodedSeparators.test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines` |
| #61 | r4 R1c: percent-escape check omits query and percent delimiters | killed | `main:TestRound4R1EncodedSeparators.test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines` |
| #62 | r4 R2b: _TimedCountingRawReader raises SendDeadlineExceeded inside except | killed | `main:TestRound4R2RobotsTracebackLeak.test_r4_r2_timed_counting_reader_timeout_raises_outside_except` |

## Attack tests changed and why

- `tests/test_scraper_fetch_transport_attack_s536a.py`: **unchanged**.
- `tests/test_scraper_fetch_transport_attack_s545a.py`: **unchanged**.
- `tests/test_scraper_fetch_transport_attack_s553a.py`:
  1. `TlsBase.setUpClass` (`:250-260`): catches `(OSError, subprocess.SubprocessError)` during `openssl` certificate generation and raises `unittest.SkipTest` with reason so an unavailable TLS setup is skipped rather than failing inside a test.
  2. `TestFindings.setUp` & `N1–N4` (`:1022-1161`): moved subject calls (`sender_call`, `Harness.run.fetch`) out of the `@unittest.expectedFailure` bodies for `N1`, `N2`, `N3`, and `N4` so only the single stated-limit assertion can fail inside `@unittest.expectedFailure`; added `test_NIT1_pin_...`, `test_NIT2_pin_...`, `test_NIT3_pin_...`, and `test_NIT4_pin_...` beside them.
  3. `TestFindings.test_GAP3_shipped_mutant_runner_passes_clean_control` (`:1089`): updated pinned count string from `(main=59, s536a=26, s545a=41, s553a=41)` to `(main=62, s536a=26, s545a=41, s553a=46)` to match the added R1/R2 tests in `main` and R4 pins in `s553a` while keeping the test aimed at pinning every suite's clean-control count.
  4. `TestFindingsTls.setUp`, `test_NIT5_...`, and `test_NIT5_pin_...` (`:1166-1235`): moved local TLS server creation and `HttpsSender` call out of `test_NIT5_...` into `setUp`, catching `(PermissionError, OSError)` with `self.skipTest(...)` so an unavailable local socket environment reports skipped rather than counting as expected failure; added `test_NIT5_pin_partial_status_line_cut_gives_send_tls_error_and_one_attempt`.
- `tests/test_scraper_fetch_transport_attack_s565a.py`:
  1. `TestG1LookupGuards.setUp`, `test_huge_but_valid_deadline_still_connects`, and `test_huge_but_valid_deadline_pin_three_failed_attempts` (`:121-147,234-304`): moved `1e10 <= threading.TIMEOUT_MAX` availability check, `settings(...)`, mock patching, and `HttpsSender` call into `setUp` so only `self.assertEqual(self._f2_connects, [("127.0.0.1", 443)])` executes inside `@unittest.expectedFailure`; added `test_huge_but_valid_deadline_pin_three_failed_attempts` beside `F2`.
  2. `TestG2Paths` (`:323-325`): moved `"/%2F%2F[x/"` from `UNCHANGED_OK` to `REFUSED` because R1 refuses all percent-escapes decoding to `/` (`%2F`).
  3. `TestG3Runner` (`:438-553`): added `test_child_exit_code_must_match_status_line`, `test_error_in_test_is_not_a_kill_and_replays_clean`, and `test_skips_and_count_or_xfail_mismatch_fail_clean_control` to verify R3 against Beta's three runner cases.

## Raises inside `except` blocks (R2 audit of `utils/scraper_fetch_transport.py`)

Every `except` block and every `raise` of `FetchError`, `FetchConfigError`, or `SendError` in `utils/scraper_fetch_transport.py` was audited:

| Location | Statement | Can chained error hold response, host, or path text? | Action & status |
|---|---|---|---|
| `_TimedCountingRawReader.readinto` (`:463-469`) | Was `raise SendDeadlineExceeded()` inside `except (TimeoutError, socket.timeout):` | **Potentially yes** if a custom/wrapped socket puts host/path/response text inside `TimeoutError`/`socket.timeout` args (though `HttpsSender.__call__` later replaces it at `:806`). | **Fixed**: set `timed_out_capped = True`, exit `except`, then raise `SendDeadlineExceeded()` outside handler (`__context__ is None`). |
| `_TimedCountingBufferedIO._read_via` (`:504-509`) | Was `raise SendDeadlineExceeded()` inside `except (TimeoutError, socket.timeout):` | **Potentially yes** (same as above). | **Fixed**: set `timed_out_capped = True`, exit `except`, then raise `SendDeadlineExceeded()` outside handler (`__context__ is None`). |
| `_TimedCountingBufferedIO._read_via` (`:513-515`) | `except BaseException: del data; raise` | **No**: re-raises `SendBodyTooLarge()` or `SendDeadlineExceeded()` raised cleanly by `after_read` outside `except`; `del data` drops chunk reference. | Kept as-is (`__cause__ is None`, `__context__ is None`). |
| `_TimedCountingBufferedIO.readinto` (`:533-539`) | Was `raise SendDeadlineExceeded()` inside `except (TimeoutError, socket.timeout):` | **Potentially yes** (same as above). | **Fixed**: set `timed_out_capped = True`, exit `except`, then raise `SendDeadlineExceeded()` outside handler (`__context__ is None`). |
| `FetchRun._wait_before_send` (`:1416-1417`) | `except FetchError: raise` | **No**: re-raises `FetchError(CLOCK_STUCK)` raised inside `try:` (`:1414`), not inside an `except` block. | Kept as-is (`__cause__ is None`, `__context__ is None`). |
| `FetchRun._load_robots_for_host` (`:1673-1681`) | Was `raise FetchError(ROBOTS_UNREADABLE)` inside `except ValueError:` around `parser.parse(sanitized_lines)` | **Yes (confirmed live by Beta)**: `urllib.robotparser` passes rule text through `urlparse`/`ipaddress`, embedding `robots.txt` response text in `ValueError`. | **Fixed**: set `parse_ok = False`, exit `except ValueError:`, then close host and raise `FetchError(ROBOTS_UNREADABLE)` outside handler. |

All other `FetchError`, `FetchConfigError`, and `Send*` raises (`HttpsSender.__call__:806`, `_ReadGuardState:426,436,438`, `_validate_*:929-1025`, `FetchRun.*:1351-1792` including `RUN_BROKEN` at `:1422,1443,1540` and `ROBOTS_UNREADABLE` on `UnicodeDecodeError` at `:1663-1667`) are already raised outside `except` blocks. (In `_resolve_with_deadline:610,614` and `_connect_with_timeout:646`, raw resolver/connect exceptions are raised outside `except` and caught by `HttpsSender.__call__:778-806`, which replaces them outside `except` with a clean text-free `SendError` subclass.)

## Refused tool calls

None.

## For the owner

### Set of refused percent-escapes in `_is_valid_path` (`_FORBIDDEN_ESCAPED_BYTES = frozenset(b"/?#&=;%\\")`)

Any `%XX` escape (upper- or lower-case hex digits) in a listed path or listed redirect target decoding to one of the following 8 characters is refused with `FetchConfigError("INVALID_PATH")`:

1. `/` (`%2F`, `%2f`): path segment separator; `urllib.robotparser` unquotes `%2F` to `/` and leaves `/` unquoted, letting `/data%2Fpublic` borrow `/data/public`'s `Allow` rule or trigger authority/path normalization mismatches.
2. `?` (`%3F`, `%3f`): query delimiter; `robotparser` unquotes `%3F` to `?` and splits path from query while `http.client` sends `%3F` literally as part of the path.
3. `#` (`%23`): fragment delimiter (already forbidden unescaped in `_is_valid_path`); `robotparser` unquotes `%23` to `#` and `urlparse` strips the fragment, hiding the trailing suffix from robots matching.
4. `&` (`%26`): query parameter separator; `robotparser` unquotes `%26` and re-quotes the query so `/data?key=1%26view=public` and `/data?key=1&view=public` produce the identical robots comparison string `/data%3Fkey%3D1%26view%3Dpublic`.
5. `=` (`%3D`, `%3d`): query key-value delimiter; `robotparser` unquotes `%3D` and re-quotes the query identically to literal `=`.
6. `;` (`%3B`, `%3b`): path parameter delimiter; `robotparser` unquotes `%3B` to `;` and `urlparse` splits `.params`, omitting `;...` from `robotparser`'s `path` and `query` comparison.
7. `%` (`%25`): percent-escape introducer; prevents double-decoding ambiguity (and collides with bare `%` when `robotparser` quotes `%` to `%25`).
8. `\` (`%5C`, `%5c`): backslash (already forbidden unescaped in `_is_valid_path`); treated as a path/authority separator by some HTTP parsers/servers.

Plain paths without such escapes (including `%20` for space and non-ASCII UTF-8 escapes such as `%E2%82%AC`) continue to work as before.

### Earlier open points carried forward

1. Provisional wire-overhead allowance (`WIRE_OVERHEAD_ALLOWANCE_BYTES = 1_048_576`) on real sources (adequacy unmeasured until dry run).
2. Closing a host with `ROBOTS_UNREADABLE` on a malformed `Crawl-delay` in the chosen group.
3. Plain-decimal `Crawl-delay` grammar requiring digits on both sides of `.` (`.5` and `5.` refused).
4. Mapping a socket `TimeoutError` during a deadline-capped read to `SendDeadlineExceeded`.
5. Stated limits `N1–N5`, `F2`, `F3`, `F4`, `N8` (`robots.txt` 401/403 closes host), `urllib.robotparser` habits, and `close_notify` on length-less bodies.

## Limits by name

- **Wall-time estimate (Beta Q3):** `60 s` (`D=30`, `t=10`, `N=2`, from `D + (N+1)*t`) is an estimate for the named blocking phases (name lookup and socket reads sharing `D`, `N` connect attempts of `t` each, and one TLS handshake of `t`), **not** an enforced bound on the whole request. Outside that estimate: the `record` callback after the final measurement, the resolver thread's start, the send, response processing, and connection close.
- **Request records are not redacted (Beta Q7):** `RequestRecord` objects (and their `repr`) hold the configured `host` and the whole configured `path` (including query string); redaction at the log boundary is the caller's job.
- **F2 (`request_deadline_seconds` > `threading.TIMEOUT_MAX`, ~9.2e9 s):** accepted by settings validation; `Event.wait` raises `OverflowError`, mapped to `SendConnectionError` (`CONNECTION_ERROR`, retried 3 attempts total), with no connect.
- **F3:** at most one daemon lookup thread per request whose lookup exceeds `request_deadline_seconds`, held until the OS resolver returns.
- **`urllib.robotparser` (owner rule c):** no `*`/`$` wildcards, first matching `User-agent` group only, first-match rule evaluation, part-word agent matching before `/`.
- **Length-less bodies without `close_notify`:** treated as `SendConnectionError` (`CONNECTION_ERROR`) via `suppress_ragged_eofs=False`.
- **NIT1–NIT5 dispositions (strict expected failures, pinned alongside):**
  - `N1`: `Transfer-Encoding: gzip, chunked` returns status `200` with raw chunk framing in body.
  - `N2`: two differing `Content-Length` headers use the first and return `200` with `b"abc"`.
  - `N3`: `Content-Encoding: gzip` returns `200` with the raw supplied bytes uninflated.
  - `N4`: a non-`KeyboardInterrupt`/`SystemExit` `BaseException` subclass from `send` escapes `fetch()` uncoded after recording `SEND_FAILED`.
  - `N5`: a pre-header TLS EOF without `close_notify` maps to `SendTLSError` (`TLS_ERROR`, one page attempt, not retried).

## Stopped on

None.
