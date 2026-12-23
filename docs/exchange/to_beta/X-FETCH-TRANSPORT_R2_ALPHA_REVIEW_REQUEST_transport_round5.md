# X-FETCH-TRANSPORT R2: Alpha review request. CODE review before commit (scraper fetch transport, after fix rounds 4 and 5)

Drafted by s599a, checked by s611a (its verdict was NOT CLEAR, with nine edits), edited by s619a, read and sent by the lead, 2026-12-23. Nothing in this request measures hit rate.

## Prior record

**Thread.** Round 2. R1 is `docs/exchange/to_beta/X-FETCH-TRANSPORT_R1_ALPHA_REVIEW_REQUEST_fetch_transport.md` and
`docs/exchange/from_beta/X-FETCH-TRANSPORT_R1_BETA_REVIEW.md` (`docs/exchange/LEDGER.md:177`; `:176` is a first run that ended
UNAVAILABLE). You read round 3. Your R1 held four LIVE objections: Q2, Q5, Q6 and additional finding 2. Finding 1 was a ruling
missing from our list; it is in the table below.

**The rulings.** RF = `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored, on VM101).

| Ruling | What it says | Where it bears |
|---|---|---|
| RF:4271-4278 (2026-12-22, 9:35 AM). **Missing from R1, your finding 1** | Retry waits 5 s, then 10 s, never above 60 s; more than 2 minutes asked closes the site for the run. "Only the exact hosts and paths in the config. A redirect is followed only to a listed address, and each one is counted. No robots file: go on. A robots file that cannot be read: that site is unread for this run." A robots file that disallows the path: that site is unread for this run, log line only | Q1, Q2 |
| RF:4349 (11:15 AM block), rules a to g | **Rule c: Python's own robots reader is kept, as a stated limit** | Q2, limit B1 |
| RF:4445-4455, RF:4701, RF:4834-4844 | The seven round-2 rulings; round 3; the wider path rule accepted, F2 a stated limit | As in R1 |
| RF:4969, 6:30 PM block, point 1 | One fix round for your four live objections, plus the Q3 and Q7 wording (as reported in round 4's READY) | Round 4 |
| RF:5062, RF:5067, 8:39 PM, 8:43 PM | The rule of round 5. Quoted in full below | Q1, Q3 |
| RF:5098, 9:42 PM | "Transport row 55: (a), mark it a known equivalent so the runner ends green, then the Beta round-2 request with limits B1 to B6 stated and B1 put first." | Q7, Stated limits |

**Searches run** at `9f3db39`, and again at `eb11b1b` with the same files, `/bin/grep -rniE -- "<term>" S`, with S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*
docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
(`TB_RULING_*` includes the requests):

| Term | Files | What the hits are |
|---|---|---|
| `FETCH-TRANSPORT`, `fetch.transport` | 3 | The R1 pair and the ledger |
| `scraper_fetch_transport`, `INVALID_PATH`, `robotparser` | 2 | The R1 pair |
| `known equivalent` | 0 | |

Row C25 of `docs/TODO_CONSOLIDATED.md` names the governing brief, REV9 (not on main). The design thread X-6P2-SCRAPER is at
`LEDGER.md:73`, `:137`, `:141`.

**Not searched:** the ruling file itself, the host, the SER8 and Kamrui archives, the private repository, project files outside the
repository, Gemini's run folders, any real page list.

| Item | Label |
|---|---|
| Your Q2, Q5, Q6 and finding 2 | ALREADY RECORDED: your R1 |
| The path rule of round 5 | ALREADY RECORDED: owner 8:39 PM and 8:43 PM |
| Row 55, a declared known equivalent | ALREADY RECORDED: owner 9:42 PM |
| B1, robots lines are decoded and re-parsed too | NEW detail of a recorded limit (rule c) |
| B2, B3, B6 | NEW, small |
| s597a-A1, row 55 depends on the Python version | NEW |
| `/a/../b`; N1 to N5; F2; F3; the wall-time estimate | ALREADY RECORDED: R1 request, your R1, `ATTACK_s565a.md` |
| CHANGES A RULING | none |

## Where to read it

- **Review class:** BEFORE COMMIT. This code will make every request the scraper sends.
- **Review clone:** `~/tfm_worktrees/ft-beta-r2-20261223` on VM101. HEAD `eb11b1b902b2fcd89317cd3c74960e6df0755d99`, no remote; the package is applied and not committed.
- **Records in that clone:** `docs/drafts/fetch_transport_20261222/` and `docs/drafts/fetch_transport_attack6_20261222/` (where the
  runner points, M:72), holding the records in the second table.
- **Boundary:** as in R1. Write nothing except your review file. Run anything under `/tmp`. No real name lookup and no real fetch.

In this request T = `utils/scraper_fetch_transport.py`, Main = `tests/test_scraper_fetch_transport.py`,
M = `tests/test_scraper_fetch_transport_mutants.py`, A553 and A565 = the `_attack_s553a.py` and `_attack_s565a.py` files.
All line numbers were read by s599a in the files with these hashes.

| File | Lines | sha256 |
|---|---|---|
| `utils/scraper_fetch_transport.py` | 1816 | `c20c8d18eb0e1744ccfb46280aa2c09d399180f7736556ecfe5ce94e51ed6d82` |
| `tests/test_scraper_fetch_transport.py` | 3948 | `affc84f8d948613415bb459b0e75e2ca6a488d7901211b2b7031099621c3b45a` |
| `tests/test_scraper_fetch_transport_attack_s536a.py` (as in R1) | 517 | `1c2e771c9b60258e3c684bc8ab7e6181f27765040d643d8f98b718832a4d1e43` |
| `tests/test_scraper_fetch_transport_attack_s545a.py` (as in R1) | 825 | `a39580c56d8c1236ac25738f3a9e93edc11e7337fa5eb638977001e3b16902d0` |
| `tests/test_scraper_fetch_transport_attack_s553a.py` | 1239 | `3b00cf092c4a117ea0e6960f492480de85a8843dd1484e6c90fb9a65b11e626b` |
| `tests/test_scraper_fetch_transport_attack_s565a.py` | 556 | `6683b0bd66225d96357a20302f5dc32f5647ba5e50b2b3edc052651ad00cca5a` |
| `tests/test_scraper_fetch_transport_mutants.py`, **with s591a part A** | 1199 | `70563c54937a76a0a102171ae54eb152372d5485f913347a00e7ddbc5a517840` |
| the same file as Gemini delivered it, before part A | 1174 | `0d89e5b979ec65aac230f90821b1d6bd59e08f5de70e9cdc4885dc46ab681b37` |
| `docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py` (as round 5 changed it) | 291 | `b6887acc82a8c54397aa38f2fb9c20fb96291c4fd56b28f1b13bd8a91d096516` |
| `docs/drafts/fetch_transport_20261222/inspect_robotparser.py` | 29 | `380e68f17631bfe7438e09a9786dedd0766039b1d6c8348ec2d37fc58771653f` |

| Record | sha256 |
|---|---|
| `READY_fetch_transport_r4.md` | `8f3d02d57fb7bb2a425a9fdf45b8093e7ae2d59630b0f887dd89d99f5cf6b3ad` |
| `READY_fetch_transport_r5.md` | `3ac4e9c6d9103e571cf580039e18b90175d30c36798e34fc03c838108067f178` |
| `round4_tracked.diff` | `fb2eabc8b52d0236f81507b93ec51c03f078af2caf6b8150167c2a231a2950fd` |
| `round5_tracked.diff` | `6b78cbd52eca23f7f36138a310f4ecf703e3574000e47e269ff5f87e546a2db3` |
| round 4 `gate.log` | `320db158b4614c1f7f00fc57800dd4bb308de4d1ba94c1dc1ebb3cf2454efb72` |
| round 5 `gate.log` | `6e41024f7e43d95fe617e89923b7568ceac7f1a447f78ef10b07821a88a6c43c` |
| brief of round 4, `ft_g915a_prompt.txt` | `acdcbb6426242aecafdf8571ce5eb86a75b477a9ccdb94ea6cf3dc8cabf86d87` |
| brief of round 5, `ft_g917a_prompt.txt` | `1d74f0a38319f992266edb62ee51ea5e3e16dbb3a2da94d229ffe9a1a579d295` |
| `ATTACK_s579a.md` | `126184487ef7aa88875eca43063422847236bfedcc7026b16d809a085732ab1c` |
| the attack's own `tests_s579a.py` (round-4 form) | `2dcd3531231827cf248b76e7109a31653e339d5b49ea4e344b2aaed5d600dc5d` |
| `ATTACK_s587a.md` | `17c639e0f6a395f905199ef5162e311da2eb3c46c5273985539343cf801d91df` |
| `tests_s587a.py` | `72f234d0058d4fc70ff32bcc6f9f3c7a3c4c7696c25b744de5f123c34ca0057f` |
| `READY_s591a.md` | `1205411f79f8694252221b827ac6c94e92d52bfb95e826e5f57d5bd2cb8d31fa` |
| `partA_row55.diff` | `17dc0ed2e69bfbe6f6effd53971a507908b1cdd55dc26d4c664485bd77ae3934` |
| `CHECK_s597a.md` | `2e1c1f07f214efebf5dc6a811e1873159db382ab93ef9488e7f86f9152fd4582` |
| `tests_s597a.py` | `7b6c57d9552a2c8d844182f615f06f6d6cf5c5d14df667012f0bfa9eb2e22a47` |

s599a computed every hash above except the two s597a rows, which s611a computed. Every one that a package sum file lists agrees with it. The s536a and s545a files come from the
round-3 diff and equal the R1 table. The hash of M with part A comes from applying `partA_row55.diff` to the delivered file.

## What changed since R1

Gemini built round 4 (g915a) and round 5 (g917a). Claude agents that wrote none of it attacked each: s579a (round 4, one BREAK),
s587a (round 5, no BREAK). A Claude agent (s591a) made the row 55 edit.

### Your four live objections and finding 1

| Your R1 | What was done | Where | Test that pins it | Attack verdict |
|---|---|---|---|---|
| **Q2** path checked against path sent | Round 4 refused eight decoded separators by a list. s579a found that `%09`, `%0A`, `%0D` (A1, BREAK) and about twenty more escapes (A2, GAP) still borrowed a permission. Round 5 removed the list and put a rule in its place (next section) | T:901-905, T:924-929 | Main:3803 (fixed cases), Main:3850 (property test), Main:3489 (your two reproductions, a listed redirect target, the request line). Rows 58, 60, 61, 63 to 65 | s587a: HOLDS on the listed side |
| **Finding 2** robots text in the traceback | The fixed failure is raised after the handler is left. Three socket-reader raises that you did not name were moved the same way | T:1679-1686; T:461-471, T:502-511, T:531-541 | Main:3659, Main:3697. Rows 59 and 62 | s579a: HOLDS. s587a: no regression |
| **Q5** the runner | Status line and exit code must agree. Errors and tripwire hits are not kills, and an error is replayed on the clean source. A skip is `UNAVAILABLE` and not green. Executed counts and expected-failure names are pinned in the runner. GAP3 stays outside it | M:32-61, M:889-899, M:1002-1026, M:1056-1068, M:1074-1095, M:1165-1169 | A565:437, A565:460, A565:507; A553:1076 | s579a: HOLDS, with GAP A3: one rewritten check turned any error into an assertion failure. Round 5 narrowed it to `ValueError` (Main:3050; test Main:3936; row 66). s587a: HOLDS |
| **Q6** expected failures | Set-up and environment checks moved into `setUp`; one assertion is left in each expected-failure body; six ordinary tests pin the exact results you measured | A553:250, A553:1022, A553:1168; A565:122 | pins A553:1102, :1116, :1130, :1145, :1186; A565:242 | s579a: HOLDS; each limit "fixed" on purpose went red. NIT A5 stands (Stated limits, B5) |
| **Finding 1** missing ruling | RF:4271-4278 is in the rulings table above | | | |

**Your suggestions.** Q3: the text now calls 60 s an estimate for the named phases and lists what is outside it (T:116-120). Your
advice to recompute the wait just before waiting was not taken up: the round-4 brief said wording only. `remaining_lookup` is still
computed before the thread starts (T:589, T:607). Q7: the text now says request records are not redacted (T:72-74).

### The rule of round 5

Owner, 8:39 PM: "Transport: yes to a fifth Gemini round, option 1, and it is the last. Close the class by rule, not by a longer list:
a listed path is accepted only when the target the robots check sees is identical to the target sent on the request line, otherwise
INVALID_PATH. Add a property test over random paths asserting that for every accepted path. Fix the small runner gap in the same
round. If the attack on this round finds a break, stop and bring me the design question."

Owner, 8:43 PM: "Transport rule: reading (a). A listed path is accepted only when the decode-and-re-parse step changes nothing;
otherwise INVALID_PATH. The round-4 list of eight goes, since the rule covers it. The property test runs against the real robots
reader; if it fails under (a), Gemini stops and reports, it does not patch around it."

- **In the code.** `_robotparser_step1` (T:901-905) makes the same calls as the reader's own first step
  (`/usr/lib/python3.10/urllib/robotparser.py:168-170`): `unquote`, `urlparse`, `urlunparse` of the same four parts.
  `_is_valid_path` refuses the path when the result differs from it, or when the step raises `ValueError` (T:924-929).
- **The reader's second step** is `quote` (`robotparser.py:171`). It is not part of the rule. So the compared string is `quote` of the
  string sent, and not always the same bytes: a `?` is compared as `%3F`, in the path and in the rules alike.
- **A redirect target** must be a listed page, so the rule covers it.

**The property test** (Main:3850-3934; helper Main:3410-3485; assertions Main:3775-3800). Seed 20261222. 6,000 draws, 1,961 accepted,
4,039 refused; floors of 500 each. (The test's name says 5000, the brief's minimum.) For every accepted path:

1. the string the real reader compares equals `urllib.parse.quote` of the listed string; it is captured by a wrapper on
   `RuleLine.applies_to` that calls the original;
2. the request line from the real `http.client`, on an in-memory socket, carries the listed string byte for byte;
3. no two different accepted paths give the same compared string.

Every refused path gives `INVALID_PATH`, with no cause, no context and no send, sleep or record.

**What s587a added.** Ten other seeds were green. Its own sweeps gave 1,123,169 different compared strings and no collision. 565 accepted
paths went through the real `http.client`, and 1,695 redirect hops; every request line carried the listed string.

### What changed that you did not ask for

- **The rule refuses more than separators.** Compared with round 3, the version you read, these listed paths were valid and are refused
  now. s587a sorted every newly refused path of a sweep of 2.6 million paths against round 4 and found no fourth shape.

  | Shape | Examples | Since |
  |---|---|---|
  | any percent-escape that decodes. **No page with one can be listed** | `/a%2Fb`, `?date=12%2F22%2F2026` (the first eight characters, round 4); `/a%20b`, `/a%C3%A9`, `/a%2Bb`, `/%61` (round 5) | rounds 4 and 5 |
  | a bare `?` at the end | `/a?` | round 5 |
  | a lone empty `;` at the end of the last segment | `/a;`, `/a;?x=1` | round 5 |

  A string that does not decode, such as `/a%zz`, stays accepted. Nothing refused in round 4 is accepted now (s587a). Round 4's only change
  to the check was a further refusal.
- **Three socket-reader raises** were moved out of their handlers (finding 2 row above).
- **Four checks of the main suite** were rewritten so that rows 8, 41, 48 and 54 die by an assertion and not by an error
  (Main:2503, Main:3050, Main:3137-3141, Main:3183).
- **`///` and `///a/b`** were added to the refused cases of an older test (Main:3273).
- **The runner's declared-equivalent table** (M:63-74, M:1174-1188), for row 55 only.

## Evidence

Who ran what: Gemini ran its own suites. s587a ran all of them again on round 5, on the Kamrui, Python 3.10.12, one at a time.
s591a ran the lines marked (A) again after the row 55 edit. s599a, who drafted this, ran no suite.

| Command | Result |
|---|---|
| `python tests/test_scraper_fetch_transport.py` (A) | rc 0, 65 passed |
| `python tests/test_scraper_fetch_transport_attack_s536a.py` | rc 0, 26 passed |
| `python tests/test_scraper_fetch_transport_attack_s545a.py` | rc 0, 41 passed |
| `python tests/test_scraper_fetch_transport_attack_s553a.py` (A) | rc 0, 47 run, 42 passed, 5 expected failures |
| `python tests/test_scraper_fetch_transport_attack_s565a.py` (A) | rc 0, 14 run, 13 passed, 1 expected failure |
| `python docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py` | rc 0, 25 passed |
| `python .../tests_s587a.py` (A) | rc 0, 16 passed |
| `python tests/test_scraper_fetch_transport_mutants.py --clean-only` (A) | rc 0, `clean control: GREEN (main=65, s536a=26, s545a=41, s553a=46)` |

**Mutant table, 66 rows: 65 killed, 1 declared known equivalent (row 55), 0 problems** (s591a: by ranges, and once as a full run, rc 0,
100 s). Before the edit s587a had the same 65 kills by the same tests as READY, and row 55 survived with rc 1.

| Rows | State |
|---|---|
| 1 to 54, 56, 57 | killed; meaning as in R1 |
| 55 | survives; **declared known equivalent** (owner 9:42 PM) |
| 58, 60, 61 | killed; written in round 4 for the list, now aimed at the rule |
| 59, 62 | killed; your finding 2, and one of the three reader raises |
| 63, 64, 65 | killed; the rule removed; the old list of eight put back; the re-parse left out |
| 66 | killed; the X24 catch widened back to `Exception` |

**Row 55, the evidence.** It removes the round-3 checks for `//`, a scheme and a host (T:915-923). On Python 3.10.12 the new
rule refuses all of those by itself; on 3.11.17 it does not (limit s597a-A1). s587a compared the module with and without the block on 2.6 million paths, 170,153 of them starting with `//`; no answer differs.
The row is still applied and run. The runner is red if a declared row is killed, if its change no longer applies, or if its name does
not match. s591a planted each case (the first by also declaring row 54, which is killed); each gave rc 1.

**Check of the row 55 edit (s597a, Python 3.10.12): HOLDS.** Same counts; five other rows declared one at a time each went red. One gap,
s597a-A1 (Stated limits). One nit: an empty reason text passes, and "only row 55" is a comment (M:67), not a check.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. Your R1 Q2, the listed side.** Is it closed? Is there a listed path, direct or reached by a listed redirect, that `_is_valid_path`
(T:908-931) accepts and that the reader then compares as anything but `quote` of the string sent? Do any two accepted paths share a
compared string?

**Q2. B1, the robots side** (first item under Stated limits). It is a stated limit by owner ruling; this does not ask whether to
keep it. Is it described correctly and completely? Is any Disallow line lost for a listed page?

**Q3. The property test.** Does it prove what it says, against the real reader and the real request line? Do B2 and B3 leave a wrong
rule that it would pass?

**Q4. Your finding 2.** Does any public error of T still carry response, host or path text in its cause, its context or its formatted
traceback? Please include the three reader raises in your check.

**Q5. Your R1 Q5, the runner.** Can a row still print `killed` for a reason other than its own change? Can the clean control still be green
when a check did not run? Is A3 closed by Main:3050 and row 66?

**Q6. Your R1 Q6.** Can any of the six expected failures (N1 to N5, F2) still pass for a reason other than its stated limit?

**Q7. Row 55.** The declaration is an owner ruling. Are its evidence and limit s597a-A1 stated correctly? Can the declaration (M:63-74,
M:1174-1188) hide a real fault, in row 55 or in any other row?

**Q8. What is now refused.** Is the list of three shapes complete against round 3? This does not ask whether to keep the rule.

**Q9. The wording for your R1 Q3 and Q7.** Are T:69-74 and T:116-120 accurate and complete?

## Stated limits (say if any is wrong)

### B1. The rule covers the listed side only

The reader also decodes and re-parses each line of the robots file. A robots line in escaped form, or one ending in a bare `?` or `;`,
therefore still applies to a plain listed page:

| Listed | Robots lines | Result | Without the Allow line |
|---|---|---|---|
| `/a/b` | `Allow: /a%2Fb`, `Disallow: /a` | FETCHED | ROBOTS_DISALLOWED |
| `/private` | `Allow: /pri%09vate`, `Disallow: /pri` | FETCHED | ROBOTS_DISALLOWED |
| `/p` | `Allow: /?`, `Disallow: /` | FETCHED | ROBOTS_DISALLOWED |
| `/a;b` | `Allow: /a;`, `Disallow: /a` | FETCHED | ROBOTS_DISALLOWED |

**The third row matters most.** The reader turns `Allow: /?` into `Allow: /`, which opens the whole site.

- s587a's label: inside the owner's rule as ruled. The compared string is still `quote` of the string sent, and rule c leaves the
  reading of robots lines to Python's reader.
- The other direction was safe in what s587a tried. For every accepted path of four characters from `/?;:=%2a.` after the slash, each
  literal prefix of it, used as a `Disallow` line, still blocks it.
- s599a put the four rows to `urllib.robotparser` 3.10.12 alone. It gave allowed, and refused without the Allow line, in all four.

### B2 to B6

- **B2. Shapes the property test never draws:** two escapes side by side, `//` inside a path, `??`, paths over 58 characters, and the raw
  characters `! " $ ' ( ) * , < > @ [ ] ^ { | }` and the backtick. The draws also repeat: 5,293 of the 6,000 are distinct, and 1,381 of
  the 1,961 accepted. s587a's sweeps cover all these shapes, and `tests_s587a.py` keeps a smaller version.
- **B3. One red has a weak reason.** With the rule removed, the property test stops at its count floor (Main:3931) before it compares.
  With the floor taken out in scratch, the comparison goes red too.
- **B4. Row 55 cannot be killed.** It is now declared (Evidence).
- **B5. Two small s579a points still stand.** A5: N5's expected failure accepts any result that is not a `SendConnectionError`; a
  `SendTimeout` handed to it still counted as expected (A553:1180-1184). A6: asked to run a test-file mutant on a suite other than main, the
  runner prints `PASS` and the pinned count without running it (M:964-967); its own main loop never asks this.
- **B6. A wording trap.** The round-5 brief says "F5" for the choice of Python's reader. The R1 request says "F5" for the wider path rule.
  This request says "owner rule c" for the reader.

### Also from s587a and s597a

- **The rule copies Python's first step.** It matches 3.10.12 on both machines used. If a later Python changes its reader, the copy could
  drift. The property test is the alarm, so it must run after any Python upgrade.
- **s597a-A1. Row 55 is not an equivalent under Python 3.11.17's URL rule.** (s597a recommended a two-line test fix instead of a limit, `CHECK_s597a.md`, "For the owner"; the owner has not ruled on that choice, so it is stated here as a limit and is open.) There, urlunparse(urlparse("////a")) stays "////a"; 3.10.12
  gives "//a". Of 246,874 paths, 251 then differ with the row's change, and none on 3.10.12. The module still refuses them (T:915). With
  only that URL rule swapped in, the runner still prints "declared equivalent", rc 0, because no suite in it lists a path with four
  slashes. On real 3.11.17 its clean control is red for another reason, not looked into. Which Python each machine runs is not checked.
- **The page list** must be checked for escapes, a final `?` and a lone `;` before the dry run.

### Carried from earlier rounds

- **`/a/../b` is fetched as listed.** A server may resolve the dots to a page its robots file disallows. (The form with `%2e%2e` is now refused.)
- **Wall time.** 60 s (D = 30, t = 10, N = 2, from `D + (N+1)*t`) is an estimate for lookup, connects, handshake and reads. It is not an
  enforced bound on the whole request. Outside it: the recorder callback after the last measurement, the start of the resolver thread, the send,
  response processing and the close (T:116-120).
- **Request records are not redacted.** They hold the host and the whole path. Redaction is the caller's job at the log boundary (T:72-74).
- **N1 to N5,** as in R1, strict expected failures with a pin beside each: N1 `Transfer-Encoding: gzip, chunked` returns the framing as the
  page; N2 two different `Content-Length` headers, the first is taken; N3 `Content-Encoding` is not checked; N4 a custom `BaseException`
  from a sender escapes uncoded; N5 a TLS cut before the headers end is `TLS_ERROR`, never retried.
- **F2.** A deadline above `threading.TIMEOUT_MAX` passes the settings check, and every page then fails closed after three attempts.
- **F3.** A lookup cut off by the deadline keeps one daemon thread until the system resolver returns.
- **The reader's habits** (T:97-100), a page without a length and without a proper TLS close, and `crawl_delay_limit_seconds` with no upper
  bound: as in R1.

## Not asked

The owner's rulings: rule c, the path rule, F2 as a limit, row 55 as a declared equivalent. The four choices you had no objection to in R1
(the 1 MiB allowance, a malformed `Crawl-delay`, the decimal grammar, the deadline-capped timeout). The caller U4, the page list, the
settings file, the real robots read, the dry run: none is built, and nothing on main imports this module. Nothing here measures hit rate.
Your review is independent and not binding; the owner decides.
