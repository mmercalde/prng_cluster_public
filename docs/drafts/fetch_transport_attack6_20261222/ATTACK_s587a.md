**Result: no BREAK.** Every accepted path I tried was compared by the real reader as `quote` of the string sent, and no two shared a compared string.
**Ready for Beta round 2: yes,** once the lead or owner says what happens to mutant row 55 (B4). That is a runner question, not a fault in the transport.
Findings: one stated limit on the robots side (B1) and five NITs (B2 to B6). Nothing here measures hit rate.

# ATTACK s587a: the fetch transport's fix round 5 (Gemini g917a)

Team Alpha attack agent. I wrote none of this code. I did not edit the package.

## Prior record

**Searches run** (worktree at BASE_SHA):

1. `grep -rnE -l 'scraper_fetch_transport|INVALID_PATH|robots'` over `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`,
   `docs/exchange`, `docs/drafts`, `docs/PROJECT_FILE_CATALOG.md`, `docs/LEADS.md`. Five hits:

   | Hit | What it is |
   |---|---|
   | `docs/exchange/from_beta/X-FETCH-TRANSPORT_R1_BETA_REVIEW.md` | Beta's review of round 3. Q2 is the fault this round closes. I read up to its second additional finding |
   | `docs/exchange/to_beta/X-FETCH-TRANSPORT_R1_ALPHA_REVIEW_REQUEST_fetch_transport.md` | The request. I read the matching lines only |
   | `docs/exchange/to_beta/X-6P2-SCRAPER_R2_...rev7.md`, `from_beta/X-6P2-SCRAPER_R2_BETA_REVIEW.md` | The earlier design thread. Not opened |
   | `docs/drafts/scratch_records_v1/MANIFEST.txt` | A list of files. Not opened |

2. `grep -lE` with the same pattern over `docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md`. No hit.
3. The inputs folder: `ATTACK_s579a.md`, `ft_g917a_prompt.txt`, READY round 5, `gate.log`, the round-5 diff.
   `sha256sum -c SHA256SUMS_lead` was all OK at the start and at the end.

**What decides the subject:** the owner's 8:39 PM and 8:43 PM rulings of 2026-12-22, and "F5 stands: the owner's reader decides
Allow and Disallow, unchanged", all as quoted in `ft_g917a_prompt.txt`.

| Item | Label |
|---|---|
| B1 robots lines are decoded and re-parsed too | NEW detail. The reader itself is ALREADY RECORDED (owner rule c, RF:4349) |
| B2, B3 limits of the property test | NEW |
| B4 mutant row 55 survives | ALREADY RECORDED (READY, "Stopped on"). My wider check of it is NEW |
| B5 s579a points A5 and A6 not carried forward | The points are ALREADY RECORDED (`ATTACK_s579a.md`). The omission is NEW |
| B6 "F5" names two different things | NEW |
| `/a/../b` fetched as listed | ALREADY RECORDED (READY, Limits) |

Nothing is labelled CHANGES A RULING.

**Not searched:** the ruling file under `logs/`, the host, SER8 and Kamrui archives, the private repository, project files outside
the repository, Gemini's run folder, any real page list.

## Base, scratch, set-up

- Base: `9f3db39d86c9fb0d4250f2431c773d5e0c65ec4f` (first command, matched). Main: the same. Gemini's own base was
  `7db8ba8...`, as its brief said.
- Scratch: `~/s587a_scratch/` (6.4 MB: logs, scripts, mutated copies). Remove at landing.
- Set-up: `install -m 644` of round 3, then 4, then 5. The round-4 and round-5 files match their package hashes. s536a and s545a come from the round-3 diff, which lists no hashes. `round5_tracked.diff` applied to
  round 4 gives the same Python files.
- Python here: `~/venvs/torch/bin/python` 3.10.12 (build of Aug 31 2026). Gemini's side: 3.10.12 (build of Dec 2 2026).
- Memory: peak 459 MB for the whole job. No kill. One test run at a time.

## Verdicts

| Point | Verdict | In one line |
|---|---|---|
| 1 suites and mutants | **HOLDS** | Same counts, exit codes and killing tests as READY |
| 2 the rule | **HOLDS** | No accepted path breaks it, direct or through a redirect |
| 3 the robots side | Stated limit (B1) | Inside the owner's rule as ruled |
| 4 the property test | **HOLDS**, NITs B2 and B3 | Real reader. Red alone for all four wrong rules. Ten seeds green |
| 5 what became refused | **HOLDS** | Three shapes. Nothing newly accepted |
| 6 A3 and the runner | **HOLDS**, NIT B4 | The planted error is now a problem. No test lost |
| 7 round-4 fixes | **HOLDS**, NIT B5 | No regression seen. No hunk outside the brief |
| 8 `gate.log` | **HOLDS** | One refused search. No write outside the list |

## 1. Counts against READY

| Run | READY | Mine |
|---|---|---|
| main | 65 passed, exit 0 | the same (1,961 accepted, 4,039 refused) |
| s536a / s545a | 26 / 41 passed | the same |
| s553a | 47 run, 5 expected failures | the same |
| s565a | 14 run, 1 expected failure | the same |
| s579a | 25 passed | the same |
| clean control | GREEN 65/26/41/46 | the same |
| mutants 1-15, 16-25, 26-35, 36-45, 56-66 | all killed, exit 0 | the same |
| mutants 46-55 | 9 killed, #55 SURVIVED, exit 1 | the same |

All 66 rows match by status and by killing-test name. No run timed out. I did not rerun READY's round-4 baseline or its red runs.

## 2. The rule

**Written once, from the reader's own calls.** `utils/scraper_fetch_transport.py:901-905` against `/usr/lib/python3.10/urllib/robotparser.py:168-170`:

| Reader | Module |
|---|---|
| `urlparse(unquote(url))` | `urlparse(unquote(path))` |
| `urlunparse(('','',path,params,query,fragment))` | the same six parts in the same order |
| `quote(url)`, then `/` if empty | left out on purpose. It is step 2 |

`can_fetch` reads the same on both sides, line for line. No character list is left. The older checks for space, `#`, `\` and `//` stay, as the brief asked.

**Why it should hold.** An escape that decodes always makes the string shorter, and the re-parse only drops marks. So an accepted
path has no decodable escape, the reader's step 1 returns it unchanged, and `quote` never maps two plain strings to one.

**What I tried.** The compared string was captured inside the real reader, never recomputed.

| Set | Distinct paths | Accepted | Differences or collisions |
|---|---|---|---|
| all 484 spellings of `%00` to `%FF`, 12 forms (path, query, `;`, before `?`) | 5,808 | 0 | 0 |
| every pair of two escapes, side by side in a path | 234,256 | 0 | 0 |
| the same in a query, and split by `/` | 468,512 | 0 | 0 |
| each character 0x21 to 0x7E, 13 forms | 1,218 | 1,093 | 0 |
| every two raw characters, 4 endings | 35,344 | 33,217 | 0 |
| every three raw characters | 830,584 | 753,447 | 0 |
| `%` and two raw characters, path and query | 35,344 | 31,738 | 0 |
| up to 5 characters from `/?;:=%25Fa.@[` | 402,234 | 322,187 | 0 |
| 49 named cases (`//` inside, dots, empty marks, `%` at the end, `%25`) | 49 | 38 | 0 |
| long paths, up to 1 MB | 10 | 8 | 0 |

In all, 1,123,169 different compared strings, with no collision within or across sets (`~/s587a_scratch/logs/enum.log`).

**On the wire.** 565 accepted paths went through the real `http.client` on an in-memory socket, then as listed redirect targets in three
`Location` forms (1,695 hops). Every request line carried the listed string. Every compared string was its `quote`.
All escapes were also refused through `open_fetch_run`, as first page and as second page, with nothing sent.
A redirect to an escaped twin (`/a%2Fb` when `/a/b` is listed) ends in `REDIRECT_NOT_LISTED`.

## 3. B1 (stated limit): the robots side

The reader also decodes and re-parses each robots line. The new rule covers only the listed side. So a robots line in escaped form still
applies to the plain listed page:

| Listed | Robots lines | Result | Without the Allow line |
|---|---|---|---|
| `/a/b` | `Allow: /a%2Fb`, `Disallow: /a` | FETCHED | ROBOTS_DISALLOWED |
| `/private` | `Allow: /pri%09vate`, `Disallow: /pri` | FETCHED | ROBOTS_DISALLOWED |
| `/p` | `Allow: /?`, `Disallow: /` | FETCHED | ROBOTS_DISALLOWED |
| `/a;b` | `Allow: /a;`, `Disallow: /a` | FETCHED | ROBOTS_DISALLOWED |

The third row matters most. The reader turns `Allow: /?` into `Allow: /`, which opens the whole site.

**Label: inside the owner's rule as ruled.** The compared string is still the quoted sent string. The rulings leave the reading of
robots lines to Python's reader. It is not a BREAK and not a new design question unless the owner wants to reopen the choice of reader.

The other direction is safe in what I tried: for every accepted path of four characters from `/?;:=%2a.` after the slash, every literal prefix
of it used as a `Disallow` line still blocks it.

## 4. The property test

- **The reader is real.** `tests/test_scraper_fetch_transport.py:3410-3485` wraps `RuleLine.applies_to` and calls the original. The compared string is captured there.
- **Ten other seeds** (1, 2, 3, 7, 42, 99, 1234, 20261223, 777777, 987654321): all green, 1,952 to 2,080 accepted.
- **Wrong rules, property test alone:**

| Rule changed to | Result | Red because |
|---|---|---|
| check removed | red | only 205 refused, below the floor of 500 (B3) |
| the old list of eight | red | reader mismatch |
| unquote without the re-parse | red | reader mismatch |
| prefix test, `path.startswith(step1)` | red | reader mismatch |
| prefix test the other way round | green | the same rule in effect: step 1 never makes a string longer |

**B2 (NIT): shapes it never draws.** Two escapes side by side, `//` inside a path, `??`, paths over 58 characters, and the raw characters
`! " $ ' ( ) * , < > @ [ ] ^ { | }` and the backtick. Point 2 covers them all and `tests_s587a.py` keeps a smaller version.
The draws also repeat: 6,000 draws are 5,293 distinct paths, and the 1,961 accepted are 1,381 distinct. Both floors of 500 still hold.

**B3 (NIT): one red has a weak reason.** With the check removed, the test stops at the count floor (`:3931`) before the reader comparison.
With the floor taken out in scratch, the comparison goes red too. So the proof is sound.

## 5. What became refused

**Valid in round 4, refused now:**

| Shape | Example | Note |
|---|---|---|
| any escape that decodes, beyond the old eight | `/a%20b`, `/a%C3%A9`, `/a%2Bb`, `/%61` | intended cost |
| a bare `?` at the end | `/a?` | list `/a` instead, if the site treats them alike |
| a lone empty `;` at the end of the last segment | `/a;`, `/a;?x=1` | very rare |

I sorted every newly refused path of a 2.6 million path sweep. None fell outside these three.

**Refused in round 4, accepted now:** none, in any set.

## 6. A3 and the runner

- **The s579a demonstration repeated.** An unrelated `OSError` in the X24 check, for a no-op row only:
  `#67 ... PROBLEM (main:TEST_ERROR:... (clean_replay=PASS))`, exit 1. With nothing planted the same row prints `SURVIVED`.
  With the catch widened back to `Exception`, the clean control itself goes red, on the new R5.3 test.
- **Counts:** the main file holds 65 tests and the runner expects 65.
- **Names, round 4 against round 5, all files:** none gone, no decorator changed, three added in the main file.
  In s579a the 12 expected failures became ordinary passing tests, as the brief asked. The main file has the same single `skipUnless`.
- **B4 (NIT, needs a decision): row 55 can no longer be killed.** READY says so openly. I compared the module with and without the removed
  block on 2.6 million paths, 170,153 of them starting with `//`. No answer differs. The effect is that
  the runner exits 1 on every full run, so a later real survivor is easier to miss.

## 7. Round-4 fixes and the diff

- **R2:** s579a's traceback tests pass. Five bare `raise` lines remain inside handlers, as in round 4, and no public error is raised there.
- **R3:** the runner's code is unchanged. Only its rows and one count moved.
- **R4:** the expected failures are the same six. I did not repeat s579a's "fix each limit" runs, since neither those tests nor the code they pin changed.
- **Wording:** only docstring rule 1 changed. It states the rule and its cost correctly.
- **B5 (NIT):** READY does not carry two small s579a points: A5 (N5's expected failure accepts any result other than `SendConnectionError`)
  and A6 (the runner prints a `PASS` count for a suite it did not run). Both still stand. Also, two s579a tests keep names
  starting `test_pin_listed_path_borrows` and `test_pin_same_through`, though they now check a refusal.

| File | Hunks | Belongs to |
|---|---|---|
| module | docstring rule 1; list and pattern removed; step 1; the check | R5.1 |
| main suite | `import random`; shared helper; the helper's old copy removed; new test class | R5.2 |
| main suite | the X24 catch; its new test | R5.3 |
| main suite | `%20` cases moved to refused, `%zz` pair | R5.1, listed in READY |
| main suite | `///` and `///a/b` added to the refused list | not asked for. Harmless, listed in READY |
| s553a | the pinned count 62 to 65 | R5.2 and R5.3 |
| s565a | four paths moved to refused | R5.1 |
| s579a | pins and expected failures turned into refusals | R5.2 |
| runner | the count; rows 58, 60, 61; rows 63 to 66 | R5.1, R5.3 |

READY changed rows 58, 60 and 61, where the brief said 58 and 62. Rows 60 and 61 are the ones that named the list, so READY is right.

## 8. `gate.log`

134 calls. **Denied, 4:** three start-up self-tests (bad JSON, `ssh selftest`, bad wait) and one `grep` with `\|` in its pattern, which READY lists.
**Reads outside the worktree, 2:** both the run's own step output, which the brief allows. **Writes outside the brief's list:** none
(25 edits and 2 new files). The last edit (call 115) came before a full final pass of all suites and all mutant ranges.

## For the owner

**There is no BREAK, so there is no design question to answer before Beta.** One small decision is open, on row 55 (B4):

- **a. (recommended)** Mark row 55 as known to be equivalent, so the runner can end green. Cost: a small test-file edit and a rerun of the runner.
- **b.** Leave it and tell Beta. Cost: the runner exits 1 on every full run.
- **c.** Remove the older checks that row 55 tests. Cost: a change to reviewed code, for no gain in behaviour. I advise against it.

**Limits Beta must be told:**

1. The rule covers the listed side only. A robots line in escaped form, or one ending in a bare `?` or `;`, is still widened by Python's reader (B1).
2. No page with a decodable escape can be listed, including `%20` and accented letters. Nor can one ending in a bare `?` or a lone `;`.
   Check the real page list for these before the dry run.
3. The rule copies Python's step 1. It matches 3.10.12 on both machines, and `can_fetch` in this machine's 3.11 has the same text. If a later Python changes
   its reader, the copy could drift. The property test is the alarm, so it must be run after any Python upgrade.
4. `/a/../b` is still fetched as listed. A server may resolve the dots to a page its robots file disallows.
5. Row 55 survives and why (B4). A5 and A6 of s579a still stand (B5).
6. **Wording (B6):** the brief uses "F5" for the choice of Python's reader. The first Beta request uses "F5" for the wider path rule.
   In round 2, cite owner rule c (RF:4349) for the reader, so Beta does not mix them up.

## Tests

`tests_s587a.py`: 16 run, 16 passed, no expected failures, about 17 s. It pins B1 to B4. B5 and B6 are about documents and have no test.

    ~/venvs/torch/bin/python docs/drafts/fetch_transport_attack6_20261222/tests_s587a.py
