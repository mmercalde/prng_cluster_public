# ATTACK s579a: the fetch transport's fix round 4 (Gemini g915a)

Team Alpha attack agent. I wrote none of this code. Scope: what round 4 changed, and whether it broke
anything round 3 had. Earlier rulings and the NITs kept as stated limits are not reopened. Nothing here
measures hit rate.

**Result: one BREAK, in R1. The package is not ready for Beta round 2.** A listed path holding `%09`,
`%0A` or `%0D` still borrows another path's robots permission. That is the fault Beta raised in Q2, through
characters the fix does not list.

## Prior record

**Searches run** (worktree at BASE_SHA):

1. `grep -rniE -l 'scraper_fetch_transport|fetch.transport|robots\.txt|INVALID_PATH'` over
   `docs/PROJECT_FILE_CATALOG.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange docs/drafts`.
   Hits: `docs/exchange/LEDGER.md`, the R1 request, Beta's R1 review, `X-6P2-SCRAPER_R2` request,
   `docs/drafts/scratch_records_v1/MANIFEST.txt`. I read Beta's review in full, and only the matching lines of the R1 request.
   I did not open the other three.
2. `grep -lniE 'fetch.transport|robots\.txt'` over `docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md`. No hit.
   (`TB_RULING_*` includes `TB_RULING_REQUEST_*`.)
3. `grep -nE '%0|percent|encoded'` over the R1 request. One hit, line 123.
4. `~/ft_attack5_inputs/`: `sha256sum -c SHA256SUMS_lead`, all OK at the start and again at the end.

**Documents that decide or record the subject:** Beta's R1 review (Q2, Q5, Q6, finding 2); `ft_g915a_prompt.txt`
(R1 to R4, and the ruling RF:4271-4278 it quotes); `ATTACK_s565a.md`; READY round 4; row C25 of
`docs/TODO_CONSOLIDATED.md` (the scraper track; matched, not read in full).

| Item | Label |
|---|---|
| A1 `%09 %0A %0D` borrow a permission | NEW. That `/%0A` is *fetched* is ALREADY RECORDED (R1 request line 123; `ATTACK_s565a.md:212`), without the borrowing |
| A2 reserved and non-UTF-8 escapes borrow a permission | NEW (same class as Beta Q2). That `/%ff` and `/%5B` are fetched is ALREADY RECORDED (same lines) |
| A3 an unrelated error can still print `killed` | NEW on round 4 (same demonstration as Beta Q5) |
| A4 to A8 | NEW, small |
| A9 dot segments | `/a/../b` is fetched: ALREADY RECORDED (`ATTACK_s565a.md:212`). The `%2e%2e` form is NEW |
| N1 to N5, F2 | ALREADY RECORDED limits, not reopened |

Nothing here is labelled CHANGES A RULING. F5 (Python's own reader decides) stays.

**Not searched:** the ruling file under `logs/`, the host, SER8 and Kamrui archives, the private repository,
project files outside the repository, Gemini's run folder, any real source list.

## Base, scratch, set-up

- Base: `9f3db39d86c9fb0d4250f2431c773d5e0c65ec4f` (first command, matched). Main: the same.
- Gemini's own base was `520cec2…`, as its brief said.
- Scratch: `~/s579a_scratch/` (logs, `r3/`, `r4/`, `hm/`, drivers). Remove at landing.
- Set-up: `install -m 644` of `g913a_package/{utils,tests}/*.py` into the worktree, then the same for
  `g915a_package`. The seven installed files hash the same as the inputs. My first try used `cp`. It kept the
  inputs' read-only mode, so round 4 could not overwrite round 3. I redid it before running anything.
- Python: `~/venvs/torch/bin/python` 3.10.12. READY's `/opt/tfm-gemini/venv` is not on this machine.
- Memory: peak 287 MB for the whole job, no kill. Test runs were one at a time.

## Verdicts

| Fix | Verdict | In one line |
|---|---|---|
| R1 encoded separators | **BREAK** (A1), **GAP** (A2) | The eight escapes are refused correctly. Others still borrow a permission. |
| R2 no text in the traceback | **HOLDS** | No public error is raised inside a handler. No marker in any refusal I reached. |
| R3 the runner | **HOLDS**, with one **GAP** (A3) | All Beta's runner cases are fixed. One rewritten test undoes the error/failure split for itself. |
| R4 expected failures | **HOLDS** | Every limit turned on purpose goes red. A missing environment is a skip. One NIT (A5). |
| Q3 and Q7 wording | **HOLDS** | Text only, matches Beta's list. |

## R1

### A1 (BREAK): tab, line feed and carriage return vanish before the compare

`utils/scraper_fetch_transport.py:190` (the set), `:899-924` (the check), `:1622` (`can_fetch`). Python's reader
decodes the path and then calls `urlparse`, which deletes tab, LF and CR. So `/pri%09vate` is compared as
`/private`. The sender sends it as listed. Beta's construction, through the real `http.client` on an in-memory socket:

```text
listed: /pri%09vate      robots: User-agent: * / Allow: /private / Disallow: /pri
result: FETCHED          wire: GET /pri%09vate      compared: /private
same without the Allow line: ROBOTS_DISALLOWED, no page request
```

The same holds for `%0A`, `%0a`, `%0D`, for a query (`/d?key=1%0D%0A2` compared as `key=12`), and for a listed
redirect target. Round 3 did this too; round 4 did not close it. A real page list is unlikely to hold such a path.
It is still a BREAK, because the brief's test is that no accepted path makes the two differ this way.

Tests: `TestBreakVanishingEscapes` (pins), `TestShouldBeRefused.test_BREAK_vanish_0..4` (strict expected failures).

**Fix:** add `\t\n\r` to `_FORBIDDEN_ESCAPED_BYTES`. Tried in scratch: main 62, s536a 26, s545a 41, s553a 46
(GAP3 check off) and the s565a path class all stay green, and the five expected failures turn into successes.

### A2 (GAP): other escapes also compare equal to a different target

I tried all 256 escapes in a path and in a query.

| Escapes | Compared as | Different target on the wire? |
|---|---|---|
| the eight | refused | — |
| `%09 %0A %0D` | nothing (deleted) | yes: **A1** |
| `%21 %22 %24 %27 %28 %29 %2A %2B %2C %3A %3C %3E %40 %5B %5D %5E %60 %7B %7C %7D` | the plain character | yes. `%2B` matters most: in a query, `+` commonly means a space |
| bytes `%80` to `%FF` that are not UTF-8 (`%ff`, `%c0%af`) | all as one replacement character | yes: `/doc%ff` borrows `Allow: /doc%fe` |
| letters, digits, `- . _ ~` | the plain character | the URL standard calls these the same address. Harmless, except dots (A9) |
| `%20`, valid UTF-8 (`%C3%A9`), `%00` and other controls | their own string | no |

Reproduced end to end for `/q?x=a%2Bb`, `/a%3Ab`, `/a%40b`, `/a%2Cb`, `/a%5Bb`, `/doc%ff`, `/doc%c0%af`.
Tests: `TestGapReservedEscapes`, `TestGapInvalidUtf8`, and seven strict expected failures.

**Fix:** also refuse the reserved characters above, and decode with `errors="strict"`. Tried in scratch: main,
s536a, s545a and s553a stay green. Two subtests of s565a's `UNCHANGED_OK` list need to move to refused.

### The cases the brief named

| Case | Round 4 | Compared / wire |
|---|---|---|
| the eight, both letter cases, path, query, end, after a `%20`, second listed page | `INVALID_PATH`, no cause or context, no send, sleep or record | — |
| `%252F`, `%25252F`, `%2509`, `%25zz` | `INVALID_PATH` | — |
| `/a%2`, `/a%zz`, `/a%` | fetched, as in round 3 | `/a%252`, `/a%25zz`, `/a%25` / as listed. The `%25` twins are refused, so nothing is shared |
| `/a%c0%af` | fetched | A2 |
| `/pub/%2e%2e/private` | fetched | `/pub/../private` / as listed (A9) |
| `%00`, `%20` | fetched | same string both sides |
| `%40`, `%3A`, `%5B` | fetched | A2 |

A `?` in a path is always compared as `%3F`, also in robots rules. The bytes differ but no permission is borrowed.
So "the same string" holds for plain paths only, and I tested it for those.

### Newly refused, valid in round 3 (every widening)

`%2F %3F %23 %26 %3D %3B %25 %5C`, either letter case, anywhere in the path or query. **A real source could need some:**

- `?date=12%2F22%2F2026`: a date with slashes. `?date=12/22/2026` compares the same and can be listed instead, if the site accepts it.
- `?token=YWI%3D`: a value ending in `=`. The plain `=` form can usually be listed instead.
- `?name=A%26B`, `%25`, `%23`, or `%2F` inside a path segment: **no plain form means the same thing.** Such a page cannot be fetched.
- If a site redirects a listed page to an encoded form, that form cannot be listed. The run ends in `REDIRECT_NOT_LISTED`.

This fails closed and is what Beta asked for. The owner should know it before the page list is written.

## R2

- By syntax tree: round 3 had four public or sender errors raised inside handlers. Round 4 has none. Five bare
  `raise` lines remain (`:466,506,515,536,1417`).
- Three of those (`:466,506,536`) pass on the socket's own `TimeoutError`. `HttpsSender` replaces it with an empty `SendTimeout`.
- I reached 20 fetch refusals, both caps, `NOT_LISTED`, `RUN_BROKEN` and four settings refusals, each with a marker planted
  where the input allowed one. I printed `traceback.format_exception` for each: no marker, no host, no "During handling",
  empty cause and context. `CLOCK_STUCK` was read, not run.
- Closed hosts stay closed on a second call. I ran the same tests on round 3. Only three things
  differ there: the leaked text in the two robots-parse cases, and `%2F` not yet refused. All other codes are the same.

## R3

**Clean control is independent per suite.** With one s536a test broken, that child gives `FAIL 26` and the other three still pass.

**Never a kill:** no match `BAD_PATTERN`; syntax error `SYNTAX_ERROR`; hang `PROBLEM (TIMEOUT)`; crash on import `PROBLEM (ERROR)`;
no-op `SURVIVED`. The runner exits 1 with these rows in the range. (For the hang I cut the child limit from 75 s to 3 s in scratch.)

**Hand mutants, whole main suite, then through the runner. All six agree:**

| Mutant | By hand | Runner |
|---|---|---|
| #58 refusal removed | only the new R1 test fails | killed, same test |
| #59 robots raise back in the handler | only the new R2 robots test fails | killed, same test |
| own a: `_read_via` raises in the handler | only the new R2 reader test fails | killed, same test |
| own b: buffered `readinto` raises in the handler | only the new R2 reader test fails | killed, same test |
| own c: only the backslash dropped from the set | only the new R1 test fails | killed, same test |
| own d: only the first escape in a path is checked | nothing fails | **SURVIVED** (A4) |

### A3 (GAP): an unrelated error can still earn a kill in one test

`tests/test_scraper_fetch_transport.py:3049-3050`. To make mutant #41 count, round 4 rewrote the X24 check with
`except Exception as exc: self.fail(...)`. That turns *any* error there into an assertion failure. I put an unrelated
`OSError` in that spot, only for mutant runs, and added a no-op row. It printed `killed` and exit 0. This is Beta's own Q5
demonstration, now limited to one test. No row in READY is shown false by it.
**Fix:** catch `ValueError` there. Tried: #41 is still killed.

The rewrite for #8 is softer: a `SendError` becomes a failure in the lookup test (`:3139,3181`). With that test removed, #8
is still killed by `test_https_sender_method_headers_timeout_tls_and_close_on_success`, so the row is sound.

## R4

Each limit "fixed" in the module, so its expected failure passes on purpose. Every run went red:

| Limit | Result |
|---|---|
| N1, N2, N4, N5 | unexpected success, and only its own pin fails |
| N3 | unexpected success, its pin fails, and `test_compressed_bodies_are_never_inflated` fails (it checks the same behaviour) |
| F2 | unexpected success, and its pin fails (class `TestG1LookupGuards`) |

Each environment check, with that environment taken away:

| Check | Check kept | Check removed |
|---|---|---|
| openssl fails (`setUpClass`) | class skipped | error in `setUpClass` |
| no local socket, N5 | both N5 tests skipped | that test errors, the other still skips |
| long waits allowed, F2 (emulated) | both F2 tests skipped | unexpected success / pin fails, the other still skips |

A skip leaves the suite's own exit code at 0. The runner reports it as `UNAVAILABLE` and is not green, as asked.

## Small points (all NIT)

- **A4:** no shipped test has a safe escape before a refused one, so own d survives. Add `/a%20b%2Fc`. My tests cover it.
- **A5:** N5's expected failure (`s553a:1184`) accepts any result that is not `SendConnectionError`. I handed it a `SendTimeout`
  and it still counted as expected. Have `setUp` first check the result is one of the two named errors.
- **A6:** the runner prints `PASS 26` and the like for a suite it did not run, when a test-file mutant is asked of another suite
  (runner `:912`). `main` never does this. Round 3 printed `PASS 0`.
- **A7:** READY's reasons for `%23` and `%3B` are wrong. The reader keeps both (`/a%23b` compares as `/a%23b`, `/a%3Bb` as `/a%3Bb`).
  The true reason is the one for `%26`: same string as the plain character. Refusing them is still right.
- **A8:** READY's raise table leaves out the three bare `raise` lines that pass on `TimeoutError`. They are harmless (R2).
- **A9:** `/pub/%2e%2e/private` and `/pub/../private` are fetched past `Disallow: /private`, if a server resolves the dots. The plain
  form is as in round 3. State it as a limit, or refuse dot segments in the same fix.

## Counts against READY

| Run | READY | Mine |
|---|---|---|
| main | 62 passed | 62 passed |
| s536a | 26 passed | 26 passed |
| s545a | 41 passed | 41 passed |
| s553a | 47 run, 5 expected failures | the same |
| s565a | 14 run, 1 expected failure | the same |
| clean control | GREEN 62/26/41/46 | the same |
| mutants 1-20, 21-40, 41-62 | 20, 20, 22 killed | the same; all 62 killing tests match by name |

No difference. No run timed out. I did not re-run READY's round-3 baseline or its intermediate red runs.

## The diff, hunk by hunk

| File | Hunks | Belongs to |
|---|---|---|
| module | docstring rule 1; the set and pattern; the check; its call | R1 |
| module | three readers; `_load_robots_for_host` | R2 |
| module | rule 11; the 60 s limit | Q7 and R2; Q3 |
| main suite | import; `TestRound4R1…`, `TestRound4R2…` | R1, R2 |
| main suite | docstring phrases | Q3, Q7 |
| main suite | four rewritten checks (#8, #41, #48, #54) | R3, listed in READY (see A3) |
| s553a | `setUpClass`, two `setUp`, five pins | R4 |
| s553a | GAP3 counts | R3, listed in READY |
| s565a | F2 `setUp` and pin; `/%2F%2F[x/` moved; three runner tests | R4; R1; R3 |
| runner | status codes, counts, identities, split, replay; #41 pattern; rows 58-62 | R3 |

No hunk is left over. No public field, flag or code was added. s536a and s545a are not in the round-4 package, so they stay as in round 3.

**`gate.log`:** 133 calls. Denied: the three start-up self-tests only (bad JSON, `ssh selftest`, bad wait). Three reads outside
the worktree, all of the run's own step output, which the brief allows. Every command is in an allowed form. All 25 edits and the
one write are to files the brief lists.

## For the owner

1. **Is the package ready for Beta round 2? No.** Recommend one small fix first: A1 (three characters), A3 (one word) and the A4 test.
   Beta would very likely find A1, since it is the same fault as Q2.
2. **How far should the refusal go?**
   - **a.** A1 only. Leaves `%2B` and the rest of A2 as a stated limit.
   - **b. (recommended)** A1 and A2 together. This closes the whole class at once. Cost: `%3A`, `%2B`, `%5B`, `%5D`, `%40` and `%2C`
     can no longer be listed. For example, `?time=10%3A30` must be listed as `?time=10:30`, and a real `%2B` cannot be fetched.
3. **The eight refusals already made.** Recommend keeping them. When the page list is written, check it for `%2F` dates and for `%26`,
   `%25`, `%23`. If a needed page has one, that is the time to choose another way to compare, not now.
4. CLAUDE.md allows two attack/fix rounds per item, and this is round 4. So a further fix round is the owner's decision: fix, or state as a limit.

## Tests

`tests_s579a.py`: 25 run, 13 passed, 12 strict expected failures (5 for A1, 7 for A2). Each fault also has a passing pin.
**The pins go red once the fault is fixed; that is intended.** Change them to refusals then.

    ~/venvs/torch/bin/python docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py
