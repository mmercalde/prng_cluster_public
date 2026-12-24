# READY — `utils/scraper_fetch_transport.py` Fix Round 5 (`g917a`)

## Prior record

- **Base:** `7db8ba83102c098440d9ad9db694ba61bd66eb8f` (checked via `git rev-parse HEAD`, matched in full; commit message `fetch transport rounds 3 and 4 plus s579a tests on main (source for g917a; local only, never pushed)`).
- **Working tree before writing READY (`git status --short`):**
  - ` M docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py`
  - ` M tests/test_scraper_fetch_transport.py`
  - ` M tests/test_scraper_fetch_transport_attack_s553a.py`
  - ` M tests/test_scraper_fetch_transport_attack_s565a.py`
  - ` M tests/test_scraper_fetch_transport_mutants.py`
  - ` M utils/scraper_fetch_transport.py`
  - `?? GEMINI_RUN_RULES.md` (run rules supplied by lead; kept out of edits)
  - `?? docs/drafts/fetch_transport_20261222/inspect_robotparser.py` (inspection script requested by R5.1; not shipped as a test)
- **Governing rulings:**
  - Owner 2026-12-22 9:35 AM PST (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:4271-4278`, quoted in `docs/drafts/fetch_transport_20261222/READY_fetch_transport_r4.md`): retry waits (5 s, 10 s, ceiling 60 s; 2 min `Retry-After` closes host), exact configured hosts/paths, counted redirects, missing vs unreadable robots, and disallow closes site for run (log line only).
  - Owner 2026-12-22 11:15 AM block (`RF:4349`, rules a–g: required settings with no defaults, relative redirects, keep `urllib.robotparser` as stated limit, `Crawl-delay` up to 60 s, two `Retry-After` take longer, cut page is a failed request, host without dot refused).
  - Owner 2026-12-22 12:55 PM block (`RF:4445-4455`, the seven round-2 rulings in module docstring).
  - Owner 2026-12-22 3:24 PM block (`RF:4701`, round 3 G1–G4; connect/handshake timeout kept as stated limit).
  - Owner 2026-12-22 5:21 PM block (`RF:4834-4844`: wider path rule F5 accepted; F2 kept as stated limit; `s565a` shipped and counts pinned).
  - Owner 2026-12-22 6:30 PM block point 1: fix round 4 for Team Beta's four live objections (R1–R4) plus Q3/Q7 wording fixes (`READY_fetch_transport_r4.md`).
  - Owner 2026-12-22 8:39 PM (quoted verbatim from brief):
    > Transport: yes to a fifth Gemini round, option 1, and it is the last. Close the class by rule, not by a longer list: a listed path is accepted only when the target the robots check sees is identical to the target sent on the request line, otherwise INVALID_PATH. Add a property test over random paths asserting that for every accepted path. Fix the small runner gap in the same round. If the attack on this round finds a break, stop and bring me the design question.
  - Owner 2026-12-22 8:43 PM (quoted verbatim from brief):
    > Transport rule: reading (a). A listed path is accepted only when the decode-and-re-parse step changes nothing; otherwise INVALID_PATH. The round-4 list of eight goes, since the rule covers it. The property test runs against the real robots reader; if it fails under (a), Gemini stops and reports, it does not patch around it.
  - F5 stands: `urllib.robotparser` decides `Allow` and `Disallow`, unchanged.
- **Beta review:** `docs/exchange/from_beta/X-FETCH-TRANSPORT_R1_BETA_REVIEW.md` (thread `X-FETCH-TRANSPORT R1`, 2026-12-22; review request `docs/exchange/to_beta/X-FETCH-TRANSPORT_R1_ALPHA_REVIEW_REQUEST_fetch_transport.md`, `docs/exchange/LEDGER.md:176-177`, prior design thread `X-6P2-SCRAPER` R1–R3 in `docs/exchange/from_beta/X-6P2-SCRAPER_R1_BETA_REVIEW.md`, `X-6P2-SCRAPER_R3_BETA_REVIEW.md`, `docs/TODO_CONSOLIDATED.md` row `C25`).
- **s579a attack on round 4:** `docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py` found 1 BREAK and 2 GAPs:
  - **A1 (BREAK):** listed path containing `%09`, `%0A`, `%0a`, or `%0D` decodes to whitespace stripped by `urllib.parse.urlparse`, so `robotparser` compares without that character while `http.client` sends it on the wire.
  - **A2 (GAP):** ~20 reserved escapes (`%2B`, `%3A`, `%40`, `%2C`, `%5B`, `%5D`, etc.) and every non-UTF-8 byte (`%ff`, `%c0%af`, etc.) compare in `robotparser` as the same string as their plain or replacement-character counterparts.
  - **A3 (GAP):** the X24 check in `tests/test_scraper_fetch_transport.py` caught `except Exception as exc: self.fail(...)`, turning any unrelated `Exception` into an assertion failure (counted as a kill in `test_scraper_fetch_transport_mutants.py`) rather than `TEST_ERROR`.
- **Searches run:**
  - `git rev-parse HEAD`, `git status --short`, `git log -10 --oneline`, `git ls-files --cached --others --exclude-standard docs/drafts docs/exchange`
  - `grep -rn -e 's579a' docs/`, `grep -rn -e 'FETCH-TRANSPORT' docs/`, `grep -rn -e 'fetch_transport' docs/`, `grep -rn -e 'IFACE_fetch_transport' docs/`, `grep -rn -e 'X-6P2-SCRAPER' docs/`, `grep -rn -e 'C25' docs/TODO_CONSOLIDATED.md`
  - `grep -rn -e '%'` and `grep -rn -e 'AllowedPage('` across all six test files
  - Read `utils/scraper_fetch_transport.py`, all six test files, `READY_fetch_transport_r4.md`, `X-FETCH-TRANSPORT_R1_BETA_REVIEW.md`, `X-FETCH-TRANSPORT_R1_ALPHA_REVIEW_REQUEST_fetch_transport.md`, `X-6P2-SCRAPER_R1_BETA_REVIEW.md`, `X-6P2-SCRAPER_R3_BETA_REVIEW.md`, `docs/exchange/LEDGER.md:155-177`, `GEMINI_RUN_RULES.md`.
- **Not searched:** live datasets, pointers, draw files, SQLite ledgers, rig/Proxmox hosts, real websites, or files outside the worktree (except this run's `.system_generated/steps` outputs and the installed Python `urllib.robotparser` inspection via `inspect` in `docs/drafts/fetch_transport_20261222/inspect_robotparser.py`). `FetchSettings` retains all 13 required fields with no defaults (`utils/scraper_fetch_transport.py:332-348`); no public field, flag, or code was added.

## Installed Python and `urllib.robotparser` reader lines

Printed via `docs/drafts/fetch_transport_20261222/inspect_robotparser.py` using `/opt/tfm-gemini/venv/bin/python`:

- **Python version:** `3.10.12 (main, Dec  2 2026, 15:13:05) [GCC 11.4.0]`
- **File:** `/usr/lib/python3.10/urllib/robotparser.py`
- **`RobotFileParser.can_fetch` (lines 154–181; steps 1 and 2 at lines 168–173):**

```python
 154:     def can_fetch(self, useragent, url):
 155:         """using the parsed robots.txt decide if useragent can fetch url"""
 156:         if self.disallow_all:
 157:             return False
 158:         if self.allow_all:
 159:             return True
 160:         # Until the robots.txt file has been read or found not
 161:         # to exist, we must assume that no url is allowable.
 162:         # This prevents false positives when a user erroneously
 163:         # calls can_fetch() before calling read().
 164:         if not self.last_checked:
 165:             return False
 166:         # search for given user agent matches
 167:         # the first match counts
 168:         parsed_url = urllib.parse.urlparse(urllib.parse.unquote(url))
 169:         url = urllib.parse.urlunparse(('','',parsed_url.path,
 170:             parsed_url.params,parsed_url.query, parsed_url.fragment))
 171:         url = urllib.parse.quote(url)
 172:         if not url:
 173:             url = "/"
 174:         for entry in self.entries:
 175:             if entry.applies_to(useragent):
 176:                 return entry.allowance(url)
 177:         # try the default entry last
 178:         if self.default_entry:
 179:             return self.default_entry.allowance(url)
 180:         # agent not found ==> access granted
 181:         return True
```

The installed reader performs Step 1 (lines 168–170: `unquote`, `urlparse`, `urlunparse` of path, params, query, fragment) and Step 2 (lines 171–173: `urllib.parse.quote` and `"/"` fallback if empty) exactly as described in R5.1.

## Changes with red and green evidence (R5.1, R5.2, R5.3)

| Item | Change & anchors | Red evidence | Green evidence |
|---|---|---|---|
| **R5.1 (step-1 rule & docstring)** | Removed `_PERCENT_ESCAPE_RE`, `_FORBIDDEN_ESCAPED_BYTES` (`utils/scraper_fetch_transport.py:191-193`), and `_has_forbidden_percent_escape`. Added `_robotparser_step1(path)` built from `urllib.parse.urlparse(urllib.parse.unquote(path))` and `urllib.parse.urlunparse(("", "", parsed_url.path, parsed_url.params, parsed_url.query, parsed_url.fragment))` (`utils/scraper_fetch_transport.py:901-905`), and replaced the round-4 list check in `_is_valid_path` (`utils/scraper_fetch_transport.py:908-931`) with `step1_path = _robotparser_step1(path); if step1_path != path: return False` (catching `ValueError`). Kept every other `_is_valid_path` check unchanged. Updated Rule 1 in module docstring (`utils/scraper_fetch_transport.py:9-20`) with no other docstring changes. | Unchanged round-4 module + R5.1/R5.2 tests: `main` **FAILED (failures=24)** (exit 1; failed on moved `/a/b%20c?x=1&y=2`, `/a/b%20c`, all 21 fixed refused cases including A1 `%09/%0A/%0D`, A2 `%2B/%3A/%40/%2C/%5B/%5D/%ff/%c0%af`, `%20`, `%C3%A9`, `/pub/%2e%2e/private`, `/a?`, `/?`, `/a;`, `/a;?x=1`, and property test mismatch on `'/22%B3b.html/a:b%46/p%1E'`); `tests_s579a.py` **FAILED (failures=39)** (exit 1); `s565a` **FAILED (failures=6, expected failures=1)** (exit 1). | Updated module + final suites: `main` **65 passed** (exit 0); `tests_s579a.py` **25 passed, 0 expected failures** (exit 0); `s565a` **13 passed, 1 expected failure** (exit 0); mutants `#58`, `#60`, `#61`, `#63`, `#64`, `#65` all killed. |
| **R5.2 (property test, fixed cases, `tests_s579a.py`)** | Added `import random` (`tests/test_scraper_fetch_transport.py:17`), shared `_run_real_http_with_robots_spy` (`:3410-3487`), and `TestRound5Step1PathRuleAndProperty` (`:3751-3948`): fixed refused/accepted checks (`:3802-3846`) and 6,000-path property test (`:3848-3939`) checking real `urllib.robotparser.RobotFileParser` (`RuleLine.applies_to` spy), real `http.client` on an in-memory socket, and zero collisions across all accepted paths. Updated moved cases in `tests/test_scraper_fetch_transport.py:3272-3318,3490-3647`, `tests/test_scraper_fetch_transport_attack_s565a.py:337-340`, `tests/test_scraper_fetch_transport_attack_s553a.py:1094`, and `docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py:23,135-189` (turned A1/A2 pins and all 12 `@unittest.expectedFailure` tests into ordinary passing refusal tests). | On round-4 module, `test_r5_r52_property_5000_random_paths_against_real_reader_and_wire` failed immediately on `'/22%B3b.html/a:b%46/p%1E'` (`AssertionError: '/22%EF%BF%BDb.html/a%3AbF/p%1E' != '/22%25B3b.html/a%3Ab%2546/p%251E'`), and `tests_s579a.py` failed 39 subtests/tests on A1/A2. | All 6,000 drawn paths (`accepted=1961`, `refused=4039`) and all fixed cases pass all three assertions against the real reader and `http.client` wire bytes; `tests_s579a.py` runs 25, passes 25, 0 expected failures. |
| **R5.3 (X24 `ValueError`-only catch & mutant runner)** | Narrowed X24 catch in `TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` (`tests/test_scraper_fetch_transport.py:3050-3053`) from `except Exception as exc:` to `except ValueError as exc:`. Added `test_r5_r53_x24_catch_does_not_swallow_unrelated_oserror` (`:3941-3948`) to pin `OSError` propagation and kill `#66`. Updated `tests/test_scraper_fetch_transport_mutants.py:32-37,698-808` (`main` count `62` -> `65`; updated `#58, #60, #61` to target R5.1; added `#63–#66`). | Before narrowing X24 to `ValueError`, `test_r5_r53_x24_catch_does_not_swallow_unrelated_oserror` **FAILED** (`AssertionError: uncoded exception escaped: OSError`, exit 1). | After narrowing X24, `main` passes (65/65, exit 0); mutant `#41` (`s545a X24`) is still killed by `AssertionError` in `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers`; mutant `#66` (`X24 catch widened back to Exception`) is killed by `test_r5_r53_x24_catch_does_not_swallow_unrelated_oserror`; planting `if T.__name__.startswith("_fetch_transport_mutant_"): raise OSError("R5.3 demo unrelated OSError")` inside X24 for a temporary no-op mutant row `#67` reported `PROBLEM (main:TEST_ERROR:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers (clean_replay=PASS))` (exit 1, not `killed`). |

## Property test results (`test_r5_r52_property_5000_random_paths_against_real_reader_and_wire`)

- **Seed & draws:** fixed `seed=20261222` (`random.Random(20261222)`), printed to stdout during run; **6,000** paths drawn (mixing plain segments, queries, every `%00` to `%FF` in both upper and lower case, doubled escapes such as `%252F`, broken escapes, dots/dot segments, semicolons, colons, plus signs, and empty `?`/`;` markers).
- **Split:** **1,961** accepted (`>= 500`), **4,039** refused (`>= 500`), all 4,039 refused paths giving `FetchConfigError` with `args == ("INVALID_PATH",)`, `__cause__ is None`, `__context__ is None`, and zero calls to `send`, `sleep`, or `record`.
- **Assertions against the real `urllib.robotparser.RobotFileParser` and real `http.client` on an in-memory socket (all passed for all 1,961 random accepted paths and all 4 fixed accepted paths):**
  1. Captured `RuleLine.applies_to` argument == `urllib.parse.quote(path)` for every accepted path (`1961/1961` random + `4/4` fixed).
  2. Wire request line sent through `http.client` == `b"GET " + path.encode("ascii") + b" HTTP/1.1"` byte for byte for every accepted path.
  3. Collision check: `0` collisions — no two distinct accepted paths produced the same reader comparison string.

## Suites run (commands, exit codes, and counts)

### Baseline on unchanged round-4 source (`7db8ba8`)

| Command | Exit | Result & counts |
|---|---|---|
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport.py` | 0 | `Ran 62 tests in 2.060s`, `OK` (62 passed, 0 failed, 0 skipped, 0 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s536a.py` | 0 | `Ran 26 tests in 0.114s`, `OK` (26 passed, 0 failed, 0 skipped, 0 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s545a.py` | 0 | `Ran 41 tests in 0.633s`, `OK` (41 passed, 0 failed, 0 skipped, 0 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s553a.py` | 0 | `Ran 47 tests in 17.478s`, `OK (expected failures=5)` (42 passed, 0 failed, 0 skipped, 5 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s565a.py` | 0 | `Ran 14 tests in 46.340s`, `OK (expected failures=1)` (13 passed, 0 failed, 0 skipped, 1 expected failure, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py` | 0 | `Ran 25 tests in 0.125s`, `OK (expected failures=12)` (13 passed, 0 failed, 0 skipped, 12 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --clean-only` | 0 | `clean control: GREEN (main=62, s536a=26, s545a=41, s553a=46)` |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 1 20` | 0 | 20/20 `killed` (`Duration: 31s`) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 21 40` | 0 | 20/20 `killed` (`Duration: 17s`) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 41 62` | 0 | 22/22 `killed` (`Duration: 36s`) |

### Intermediate red and R5.3 demonstration runs

| Command | Exit | Result & purpose |
|---|---|---|
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport.py` (new R5.1/R5.2 tests vs unchanged round-4 module) | 1 | `Ran 64 tests in 7.310s`, `FAILED (failures=24)` — R5.1/R5.2 red: 2 moved R3/R4 tests, 21 fixed A1/A2/bare-marker paths, and `test_r5_r52` (`'/22%B3b.html/a:b%46/p%1E'`) failed against round-4 module. |
| `timeout 80s /opt/tfm-gemini/venv/bin/python docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py` (converted refusal tests vs unchanged round-4 module) | 1 | `Ran 25 tests in 0.042s`, `FAILED (failures=39)` — R5.1/R5.2 red: A1/A2 refusal pins and all 12 converted `TestShouldBeRefused` tests failed against round-4 module. |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s565a.py` (moved `TestG2Paths` vs unchanged round-4 module) | 1 | `Ran 14 tests in 41.579s`, `FAILED (failures=6, expected failures=1)` — `/%5B`, `/%00`, `/%E2%82%AC`, `/%3A//x` failed refusal check against round-4 module (plus `TestG3Runner` failures from `main` red). |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport.py` (R5.1 applied, before X24 `ValueError`-only fix) | 1 | `Ran 65 tests in 4.472s`, `FAILED (failures=1)` — R5.3 red: `test_r5_r53_x24_catch_does_not_swallow_unrelated_oserror` failed (`AssertionError: uncoded exception escaped: OSError`). |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 67 67` (X24 `ValueError`-only fix + temporary planted `OSError` and temporary no-op row `#67`) | 1 | `clean control: GREEN (main=65, s536a=26, s545a=41, s553a=46)`, `#67 r5 R5.3 demo: no-op row for planted OSError check: PROBLEM (main:TEST_ERROR:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers (clean_replay=PASS))` (`Duration: 19s`). Temporary lines removed immediately after. |

### Final runs (after final edit)

| Command | Exit | Result & counts |
|---|---|---|
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport.py` | 0 | `Ran 65 tests in 4.440s`, `OK` (65 passed, 0 failed, 0 skipped, 0 expected failures, 0 unexpected successes); printed `R5.2 property test: seed=20261222, drawn=6000, accepted=1961, refused=4039` |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s536a.py` | 0 | `Ran 26 tests in 0.114s`, `OK` (26 passed, 0 failed, 0 skipped, 0 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s545a.py` | 0 | `Ran 41 tests in 0.783s`, `OK` (41 passed, 0 failed, 0 skipped, 0 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s553a.py` | 0 | `Ran 47 tests in 19.784s`, `OK (expected failures=5)` (42 passed, 0 failed, 0 skipped, 5 expected failures, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_attack_s565a.py` | 0 | `Ran 14 tests in 60.602s`, `OK (expected failures=1)` (13 passed, 0 failed, 0 skipped, 1 expected failure, 0 unexpected successes) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py` | 0 | `Ran 25 tests in 0.043s`, `OK` (25 passed, 0 failed, 0 skipped, 0 expected failures, 0 unexpected successes; **before:** 25 run, 13 passed, 12 strict expected failures; **after:** 25 run, 25 passed, 0 expected failures) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --clean-only` | 0 | `clean control: GREEN (main=65, s536a=26, s545a=41, s553a=46)` (`Duration: 13s`) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 1 15` | 0 | 15/15 `killed` (`Duration: 51s`) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 16 25` | 0 | 10/10 `killed` (`Duration: 20s`) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 26 35` | 0 | 10/10 `killed` (`Duration: 16s`) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 36 45` | 0 | 10/10 `killed` (`Duration: 20s`) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 46 55` | 1 | 9/10 `killed`; `#55 r3 G2: malformed listed path '//' accepted: SURVIVED (none)` (`Duration: 34s`) |
| `timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 56 66` | 0 | 11/11 `killed` (`Duration: 37s`) |

**Why counts moved:**
- `_EXPECTED_EXECUTED["main"]` in `tests/test_scraper_fetch_transport_mutants.py:33` and the pinned count string in `tests/test_scraper_fetch_transport_attack_s553a.py:1094` moved from `62` to `65` because three test methods were added to `TestRound5Step1PathRuleAndProperty` (`test_r5_r51_fixed_refused_and_accepted_cases_with_real_reader_and_wire`, `test_r5_r52_property_5000_random_paths_against_real_reader_and_wire`, `test_r5_r53_x24_catch_does_not_swallow_unrelated_oserror`). `s536a` (`26`), `s545a` (`41`), and `s553a` (`46` executed by mutant runner, `test_GAP3_` excluded; `47` standalone with 5 strict xfails) did not change; `_EXPECTED_XFAIL_IDS` (`NIT1..NIT5` in `s553a`) is unchanged.
- `docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py` moved from `25 run, 13 passed, 12 strict expected failures` to `25 run, 25 passed, 0 expected failures` because all 12 `@unittest.expectedFailure` tests in `TestShouldBeRefused` were converted to ordinary passing refusal tests and all 6 A1/A2 borrow pins in `BorrowMixin` were converted to refusal tests.

## Moved tests

| File | Test | Old expectation | New expectation |
|---|---|---|---|
| `tests/test_scraper_fetch_transport.py` | `TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused` (`:3272-3318`) | `"/a/b%20c?x=1&y=2"` in `ok_path` (accepted) | Moved to `bad_paths` (refused with `INVALID_PATH`, no calls); added `"/a/b_c?x=1&y=2"` to `ok_path` and `"///"`, `"///a/b"` to `bad_paths`. |
| `tests/test_scraper_fetch_transport.py` | `TestRound4R1EncodedSeparators.test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines` (`:3490-3647`) | `"/a/b%20c"` fetched as paired allowed `%20` example | Moved `"/a/b%20c"` to `refused_paths` (refused with `INVALID_PATH`); paired check #3 tests non-decodable `"/a/b%zz"` (`GET /a/b%zz HTTP/1.1` vs `"/a/b%25zz"`). |
| `tests/test_scraper_fetch_transport_attack_s565a.py` | `TestG2Paths` (`:337-350`) | `"/%5B"`, `"/%00"`, `"/%E2%82%AC"`, `"/%3A//x"` in `UNCHANGED_OK` (`"OK"`) | Moved all four to `REFUSED` (`("REFUSED", (T.INVALID_PATH,), None, None, [], [])`). |
| `docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py` | `TestR1Refusals.test_plain_paths_go_out_unchanged_and_are_the_string_compared` (`:135-144`) | `"/a%20b"`, `"/a%C3%A9"`, `"/%00"` accepted in `drive` loop (`"FETCHED"`) | Moved all three to `refused_silently(self, p)`; added `"/a%zz"` in `drive` loop asserting `urllib.parse.quote(p)` comparison. |
| `docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py` | `BorrowMixin` (`TestBreakVanishingEscapes`, `TestGapReservedEscapes`, `TestGapInvalidUtf8`) (`:147-169`) | `test_pin_listed_path_borrows_the_other_paths_allow_line` and `test_pin_same_through_a_listed_redirect_target` pinned `"FETCHED"` borrow | Converted to `refused_silently(self, listed)` and `refused_silently(self, listed, others=("/start",))` for every A1/A2 case. |
| `docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py` | `TestShouldBeRefused` (`test_BREAK_vanish_0..4`, `test_GAP_reserved_0..4`, `test_GAP_utf8_0..1`) (`:172-189`) | 12 `@unittest.expectedFailure` checks on `_accepted(path)` | Converted to ordinary passing tests asserting `not _accepted(path)` and `refused_silently(self, path)` (`0` expected failures). |

## Mutant table (all IDs 1–66 and clean control)

- **Clean control:** `clean control: GREEN (main=65, s536a=26, s545a=41, s553a=46)` (0 skips, exact executed test counts and 5 strict xfail identities verified).
- **Mutant IDs 1–62 notes:** IDs 1–57, 59, and 62 are unchanged; rows 58, 60, and 61 (which targeted the removed round-4 list/regex symbols `_has_forbidden_percent_escape`, `_PERCENT_ESCAPE_RE`, and `_FORBIDDEN_ESCAPED_BYTES`) were updated to mutate the R5.1 rule with the exact same meanings, while rows 59 and 62 (the round-4 R2 traceback-leak checks) stayed untouched. Rows 63–66 were added for R5.1 and R5.3.
- **Note on `#55` survival:** `#55` (`r3 G2: malformed listed path '//' accepted`) is an **equivalent mutant** under R5.1: removing `if path.startswith("//"): ...` and the `urlsplit` checks leaves `_robotparser_step1` (`urlparse(unquote(path))` + `urlunparse(('', '', ...))`), which raises `ValueError` on `//[x/` and `/%2f[x/` and strips `//` + netloc/scheme on `//`, `///`, `//a/b`, `///a/b`, and `/%2Ffoo`, returning `False` on every input rejected by the removed block. Because R5.1 instructs to keep every other check of `_is_valid_path` as it is, `#55` cannot be killed by any input without removing `_robotparser_step1`.

| ID | Mutant | Status | Killing test / survival note |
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
| #55 | r3 G2: malformed listed path '//' accepted | **SURVIVED** | `none` (equivalent under R5.1; `_robotparser_step1` rejects all `//...`, scheme, and netloc forms) |
| #56 | r3 G4 (M38): robots group not ended on Allow/Disallow/Request-rate | killed | `main:TestRound3FixesAndRules.test_r3_g4_m38_robots_group_boundary` |
| #57 | r3 G4 (#42/M01 recheck): socket reader omits pre-read deadline check | killed | `main:TestRound3FixesAndRules.test_r3_g4_42_pre_read_deadline_boundary` |
| #58 | r5 R5.1 (was r4 R1): step-1 unquote omitted (encoded-separator refusal removed) | killed | `main:TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused` |
| #59 | r4 R2: malformed robots raise moved back inside except ValueError | killed | `main:TestRound4R2RobotsTracebackLeak.test_r4_r2_malformed_robots_rule_has_no_context_or_marker_and_closes_host` |
| #60 | r5 R5.1 (was r4 R1b): step-1 check omits lowercase hex digits | killed | `main:TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused` |
| #61 | r5 R5.1 (was r4 R1c): step-1 check omits query and percent delimiters | killed | `main:TestRound4R1EncodedSeparators.test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines` |
| #62 | r4 R2b: _TimedCountingRawReader raises SendDeadlineExceeded inside except | killed | `main:TestRound4R2RobotsTracebackLeak.test_r4_r2_timed_counting_reader_timeout_raises_outside_except` |
| #63 | r5 R5.1: step-1 rule check removed | killed | `main:TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused` |
| #64 | r5 R5.1: step-1 rule replaced by round-4 list of eight | killed | `main:TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused` |
| #65 | r5 R5.1: step-1 computed without re-parse (unquote only) | killed | `main:TestRound5Step1PathRuleAndProperty.test_r5_r51_fixed_refused_and_accepted_cases_with_real_reader_and_wire` |
| #66 | r5 R5.3: X24 check catch widened back to Exception | killed | `main:TestRound5Step1PathRuleAndProperty.test_r5_r53_x24_catch_does_not_swallow_unrelated_oserror` |

## Refused tool calls

- `grep -rn -e '_PERCENT_ESCAPE_RE\|_FORBIDDEN_ESCAPED_BYTES\|_has_forbidden_percent_escape' utils/ tests/ docs/` — denied by pre-tool hook (`unsupported shell syntax: use an allowed foreground command such as git status`). Recorded and not retried in any other way; verified symbol absence directly from the already-read files.

## For the owner

### What the round-5 path rule costs in plain words

Because `urllib.robotparser` decodes percent-escapes and re-parses the path before comparing it to `robots.txt` rules, round 5 accepts a listed path or listed redirect target **only** when that decode-and-re-parse step returns the exact same string unchanged (otherwise `INVALID_PATH`).

- **No decodable percent-escape can be listed at all.** Any `%XX` with valid hex digits (`00`–`FF`) decodes to a character or U+FFFD, changing the string. Examples of pages that can no longer be listed:
  1. A path with an encoded space (`%20`), such as `/results/daily%20draws.html`.
  2. A path with encoded non-ASCII letters (`%C3%A9`), such as `/caf%C3%A9/schedule`.
- **Empty trailing query (`?`) or parameter (`;`) markers are also refused.** Paths ending in a bare `?` or `;` (such as `/search?` or `/page;?x=1`) have their empty marker stripped by `urlparse`/`urlunparse` and are refused with `INVALID_PATH`.
- **What stays accepted:** plain paths and queries with plain `?`, `=`, and `&` (such as `/p`, `/a/b.html`, and `/d?date=12/22/2026&x=1`), plus non-decodable strings that `unquote` leaves unchanged (such as `/a%zz` or `/a%`).

### Earlier open points carried forward

1. Provisional wire-overhead allowance (`WIRE_OVERHEAD_ALLOWANCE_BYTES = 1_048_576`) on real sources (adequacy unmeasured until dry run).
2. Closing a host with `ROBOTS_UNREADABLE` on a malformed `Crawl-delay` in the chosen group.
3. Plain-decimal `Crawl-delay` grammar requiring digits on both sides of `.` (`.5` and `5.` refused).
4. Mapping a socket `TimeoutError` during a deadline-capped read to `SendDeadlineExceeded`.
5. Stated limits `N1–N5`, `F2`, `F3`, `F4`, `N8` (`robots.txt` 401/403 closes host), `urllib.robotparser` habits, and `close_notify` on length-less bodies.
6. Mutant `#55` (`r3 G2`) survival as an equivalent mutant once R5.1's `_robotparser_step1` is present alongside the kept round-3 `startswith("//")` and `urlsplit` checks.

## Limits by name

- **Plain dot-segment path (`/a/../b`):** still accepted and fetched verbatim as listed, as recorded in round 3 (`urllib.robotparser` does not collapse dot segments, and `http.client` sends `/a/../b` byte for byte).
- **Wall-time estimate:** `60 s` (`D=30`, `t=10`, `N=2`, from `D + (N+1)*t`) is an estimate for the named blocking phases (name lookup and socket reads sharing `D`, `N` connect attempts of `t` each, and one TLS handshake of `t`), **not** an enforced bound on the whole request. Outside that estimate: the `record` callback after the final measurement, the resolver thread's start, the send, response processing, and connection close.
- **Request records are not redacted:** `RequestRecord` objects (and their `repr`) hold the configured `host` and the whole configured `path` (including query string); redaction at the log boundary is the caller's job.
- **F2 (`request_deadline_seconds` > `threading.TIMEOUT_MAX`, ~9.2e9 s):** accepted by settings validation; `Event.wait` raises `OverflowError`, mapped to `SendConnectionError` (`CONNECTION_ERROR`, retried 3 attempts total), with no connect.
- **F3:** at most one daemon lookup thread per request whose lookup exceeds `request_deadline_seconds`, held until the OS resolver returns.
- **`urllib.robotparser` (owner rule c):** no `*`/`$` wildcards, first matching `User-agent` group only, first-match rule evaluation, part-word agent matching before `/`.
- **Length-less bodies without `close_notify`:** treated as `SendConnectionError` (`CONNECTION_ERROR`) via `suppress_ragged_eofs=False`.
- **NIT1–NIT5 dispositions (strict expected failures in `s553a`, pinned alongside):**
  - `N1`: `Transfer-Encoding: gzip, chunked` returns status `200` with raw chunk framing in body.
  - `N2`: two differing `Content-Length` headers use the first and return `200` with `b"abc"`.
  - `N3`: `Content-Encoding: gzip` returns `200` with the raw supplied bytes uninflated.
  - `N4`: a non-`KeyboardInterrupt`/`SystemExit` `BaseException` subclass from `send` escapes `fetch()` uncoded after recording `SEND_FAILED`.
  - `N5`: a pre-header TLS EOF without `close_notify` maps to `SendTLSError` (`TLS_ERROR`, one page attempt, not retried).

## Stopped on

- **Mutant `#55` (`r3 G2: malformed listed path '//' accepted`) survived as an equivalent mutant** (`timeout 80s /opt/tfm-gemini/venv/bin/python tests/test_scraper_fetch_transport_mutants.py --mutants 46 55` exited 1): keeping `_is_valid_path`'s `startswith("//")` and `urlsplit` checks as instructed by R5.1 makes removing them (`#55`) undetectable because `_robotparser_step1` independently refuses every `//...`, scheme, and netloc path. Owner/lead decision needed on whether to drop those redundant checks from `_is_valid_path` or retire/adjust row `#55`. (All three property assertions in R5.2 passed against the real `urllib.robotparser` and `http.client` under reading (a).)
