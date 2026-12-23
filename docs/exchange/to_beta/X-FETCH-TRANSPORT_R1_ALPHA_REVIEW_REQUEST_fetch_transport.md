# X-FETCH-TRANSPORT R1: Alpha review request. CODE review before commit (scraper fetch transport, `utils/scraper_fetch_transport.py`, after fix round 3)

Drafted by the landing-prep agent s570a, read and sent by the lead, 2026-12-22. Nothing in this request measures hit rate.

## Prior record

**Thread check.** X-FETCH-TRANSPORT is a new thread: the transport has never been to Beta. `docs/exchange/LEDGER.md`
and `docs/exchange/DEFERRED.md` have no line with `TRANSPORT` (`/bin/grep -n -i TRANSPORT`, 0 hits), and no file under
`docs/exchange/` names `scraper_fetch_transport` or `fetch_transport`. The design thread is X-6P2-SCRAPER R1 to R3
(`LEDGER.md:73`, `:137`, `:141`). From it: R1 Q7 (`from_beta/X-6P2-SCRAPER_R1_BETA_REVIEW.md:66`) puts transport
exception messages, URLs and redirects under the output rule; R1 `:92` lists the fetch-policy attacks (ignore
`Retry-After`, exceed the cap, allow a disallowed path, drop the timeout, leak a parser exception).

**Governing brief: REV9**, `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV9.md`, sha256
`d249f7ed897e326c630fb77f87d9a0b549b611bc498350b82ae8a4bdf775a39a`, not on main; row C25 of
`docs/TODO_CONSOLIDATED.md` names it as current. §7 (REV9:2303) fetching, §9.1 unit U4 (REV9:2492: "scraper rewrite
with an injected fetcher, inside the intake"), §15.1 (REV9:3241) the fetch limits, gate `G-POLITE` (REV9:2688).
**Interface page:** `IFACE_fetch_transport.md` (Codex cx-iface, 2026-12-21, sha256
`b97b2f1f309a1c700c35bcca100b94d6150355dd656ba06611fce0acf1647f30`, not on main), ordered by the owner at RF:4223.

**What the module is for, in two sentences.** It is the one fetcher U4 will be given per run: it applies the same
politeness limits (gap, caps, retries, robots, timeouts, total time per request) to every source and returns a page or
a failure with a fixed code only. It is the injected `send`/`FetchRun` layer of REV9 §7 and §15.1, built ahead of U4.

**Owner rulings** (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, git-ignored; cited as RF:<line>):
- RF:4349 (2026-12-22 11:15 AM block, item 3): fix round 1; rules a to g (settings with no default, redirects, keep
  Python's robots reader as a stated limit, `Crawl-delay` up to 60 s, two `Retry-After` take the longer, a cut page is a
  failed request, a host without a dot is refused).
- RF:4445-4455 (12:55 PM block): the seven round-2 rulings, quoted in the module docstring.
- RF:4701 (3:24 PM block, item 3): a narrow round 3, G1 to G4 only; connect and handshake go to Beta as a stated limit
  with the worst-case total written out.
- RF:4834-4844 (5:21 PM): "Transport: 1 yes, accept the wider path rule and state it to Beta. 2 stated limit. 3 yes,
  ship the attack's tests and pin the counts. Send the Beta request." (1 = F5, 2 = F2, 3 = `tests_s565a.py` shipped and
  the four counts pinned.)

**Labels.** The module, its five Gemini test files and the s565a test file: NEW. Rules a to g and the seven round-2
rulings: ALREADY RECORDED (RF above). F5 (the wider path rule): ALREADY RECORDED, owner 5:21 PM; stated here as a
widening. F2: ALREADY RECORDED as a stated limit, 5:21 PM. F3, F4: NEW limits stated for Beta (s565a). CHANGES A
RULING: none.

**Not searched:** hosts other than VM101, the SER8 and Kamrui archives, the private repository, project files outside
the repository, Gemini's run folders.

## Request

- **Review class: BEFORE COMMIT.** This is the code that will make every real request the scraper sends.
- **Base commit:** `7e990950e4a9f9ef7ccd8c3ee112d909b0dc1a03` (main at landing prep). The package adds seven new files
  and changes none on main.
- **Where the work is:** `/home/michael/tfm_worktrees/ft-beta-r1-20261222`, a clone of the base with `package_ft.diff` applied, uncommitted, no remote. The lead reran the six test files and the clean control there (`LEAD_RERUN.md`, all as in Evidence below); the lead did not rerun the mutant table. Records, read-only:
  `docs/drafts/fetch_transport_landing_prep_20261222/` (this request, `READY_s570a.md`, `package_ft.diff`) plus the
  round-3 records named below.
- **Records in the review folder** `docs/drafts/fetch_transport_landing_prep_20261222/records/` (sha256, checked by s570a against the lead's bundles and again by the lead's relay script before the copy):

  | Record | sha256 |
  |---|---|
  | Gemini `READY_fetch_transport_r3.md` | `211b65e44006cadbdfdd896048746392284e740aaa21eb4cd8fa526c7e2082af` |
  | Gemini `round3.diff` | `cbe436a078d1f70e07fc2acfa7db1fe80afe1f42544a5b969f81109871c74bdc` |
  | Gemini `gate.log` | `3affafbc9a486c5e2caca0b09d2c42efd5f701cfbdf0b60a3f9d7eb76a68ee75` |
  | Gemini brief `ft_g913a_prompt.txt` | `8fc400c822b6e02739460e16fa0bf70f0dfaae2a726ae4ab83aec5ac344787a1` |
  | `ATTACK_s553a.md` | `bfe3aaf8ef045afd43e0024010e0ce1f4f03bd74e9b63f21067a960bdac52e15` |
  | `ATTACK_s565a.md` | `5a305d904005f6e30f26a60ea7d799b2363ac759cfe8b39cb30067eb1edc601b` |
  | REV9 | `d249f7ed897e326c630fb77f87d9a0b549b611bc498350b82ae8a4bdf775a39a` |
  | `IFACE_fetch_transport.md` | `b97b2f1f309a1c700c35bcca100b94d6150355dd656ba06611fce0acf1647f30` |
- **Boundary:** write nothing in that clone or in main except your review file. Run anything under `/tmp`. No real
  name lookup, no real fetch, no connection except to 127.0.0.1. Host names in the tests are `.example`. Every suite
  installs socket tripwires at import.

| File | Lines | sha256 |
|---|---|---|
| `utils/scraper_fetch_transport.py` | 1775 | `56fc7e4a51823aeacbb9cb51a8bbe96edfcb45c18798cb02f40fe02edd61605a` |
| `tests/test_scraper_fetch_transport.py` | 3389 | `636256d11d0325e9c347c9ee91fd7f59ff718443696bedd907d5c17af3a3ba1a` |
| `tests/test_scraper_fetch_transport_attack_s536a.py` | 517 | `1c2e771c9b60258e3c684bc8ab7e6181f27765040d643d8f98b718832a4d1e43` |
| `tests/test_scraper_fetch_transport_attack_s545a.py` | 825 | `a39580c56d8c1236ac25738f3a9e93edc11e7337fa5eb638977001e3b16902d0` |
| `tests/test_scraper_fetch_transport_attack_s553a.py` | 1112 | `e096a02ab96cd1793027e1f08618ba01a4c390e61dc2cf838ebc123272e5c9cb` |
| `tests/test_scraper_fetch_transport_attack_s565a.py` | 358 | `116052084bda8ba7884dac9de79aaa2838b0d0005edbf10c8d634d14ba982aef` |
| `tests/test_scraper_fetch_transport_mutants.py` | 962 | `3e74bb707c204ce0404e0fea969ed17785f08182bb11e5ea64b6484be2d8e51f` |

## What was built, and what it is not

- **Who built:** Gemini, four runs: g910a (round 0), g911a (fix round 1), g912a (fix round 2), g913a (fix round 3).
- **Who attacked:** Claude agents that wrote none of it, one per round: s536a (g910a), s545a (g911a), s553a (g912a),
  s565a (g913a). s565a: no BREAK, no GAP; G1 to G4 HOLD.
- **Who reran the suites:** the lead did not rerun Gemini's suites. Each attack did (s565a for round 3, all seven
  commands, every count equal to READY's). The landing prep s570a reran them again on the shipped files (Evidence).
- **Landing-prep edits** (s570a, by the 5:21 PM ruling): `tests/test_scraper_fetch_transport_attack_s565a.py` is the
  attack's `tests_s565a.py` with only its docstring's run line changed; in
  `tests/test_scraper_fetch_transport_attack_s553a.py`, `test_GAP3_shipped_mutant_runner_passes_clean_control` now
  asserts the full line `clean control: GREEN (main=59, s536a=26, s545a=41, s553a=41)` (F7). The module is Gemini's
  round-3 file, byte for byte.
- **It is not wired.** No file on main imports or names it (`/bin/grep -rln scraper_fetch_transport` over the tree:
  only the seven files above). Nothing fetches. U4, the caller, is not built. The real one-time robots read needs the
  owner's yes at the dry run; the transport has no switch for it (ruling 7, docstring).

### Round 3: the four fixes (RF:4701) and s565a's verdicts

| | Fix | Where | s565a |
|---|---|---|---|
| G1 | Name lookup bounded by the time left: `socket.getaddrinfo` runs in a daemon thread; the caller waits on an `Event` for at most `request_deadline_seconds - elapsed`; on expiry, or a result at or past the deadline, `SendDeadlineExceeded` before TCP connect or TLS; a late result starts nothing. Installed through `http.client.HTTPSConnection`'s private `_create_connection` hook | `:557-595`, `:598`, `:627`, `:689` | **HOLDS** |
| G2 | A listed path such as `//[x/` gives `FetchConfigError(INVALID_PATH)` before any call (round 2: an uncoded `ValueError` after the robots send) | `_is_valid_path` `:876-892` | **HOLDS**, wider than asked (F5 below) |
| G3 | The mutant runner passes its clean control; one child process per suite, each with its own tripwire check; rows 1 to 53 (round 2) and 54 to 57 (round 3) actually run | runner | **HOLDS** |
| G4 | Tests for two guards no test pinned: M38 (robots group ends on Allow/Disallow/Request-rate, `:1251-1253`) and #42 (pre-read deadline check, `:412-415`) | main suite, s553a suite | **HOLDS** |

s565a's F1 (two round-3 lookup guards no shipped suite pinned: the after-wait check `:588-589` and the entry check
`:565-566`) is closed by the shipped s565a tests; see Evidence.

### F5, a widening beyond the round-3 brief (owner accepted it, 5:21 PM)

The brief asked for `//[x/` refused, with the normal valid-path behaviour kept. Round 3 refuses **every listed path that
starts with `//`, and any path whose decoded form (`urllib.parse.unquote`) has a scheme or an authority**, with
`FetchConfigError(INVALID_PATH)`, `args == ('INVALID_PATH',)`, no cause, no context, no send, no record, the clock
untouched, from both `FetchRun(...)` and `open_fetch_run(...)`. The reason (READY choice 2): Python's robots reader
decodes the path before parsing it. What round 2 did with each such path (s565a's table, readable robots file
`Disallow: /private`):

| Path | Round 2 | Round 3 |
|---|---|---|
| `//[x/`, `//[`, `//x]`, `/%2f[x/` | uncoded `ValueError` after the robots send | refused |
| `//[::1]/`, `/%2Ffoo` | fetched | refused |
| `//a/b` | `ROBOTS_DISALLOWED` (robots checked it as `/b`) | refused |
| `/%2Fprivate` with `Disallow: /private` | **fetched** (robots checked it as `/`): a robots bypass | refused |
| `//` | not run in round 2 | refused |
| `/a\x00b`, `/a b` | refused | refused |
| `/a//[x/`, `/[x/`, `/%`, `/%zz`, `/%2F%2F[x/`, `/%5B`, `/a?b=//[x`, `/%00`, `/%0A`, `/%E2%82%AC`, `/%ff`, `/a:b`, `/%3A//x`, `/http://x/`, `/a/../b` | fetched | fetched |

Fuzz (s565a, 20,000 paths): round 3 `ok 15282, INVALID_PATH 4718`, uncoded 0; round 2 uncoded 628. The shipped s565a
file repeats it at 2,000 paths (`test_random_paths_never_escape_uncoded`).

## Stated limits (ruled or stated; not asked to fix)

- **F2 (owner 5:21 PM: a stated limit).** `request_deadline_seconds` must be below `threading.TIMEOUT_MAX` (about
  9.2e9 s, 292 years). Above it, `Event.wait` raises `OverflowError` whenever the lookup has not finished at the moment
  of the wait; `HttpsSender` maps it to `SendConnectionError`; every request fails closed without connecting, and
  `FetchRun` retries it as `CONNECTION_ERROR`. The settings check accepts any finite positive number. The value used
  for the configuration is 30 s (READY's worked bound; s565a F4). No scraper configuration file is on main yet; REV9
  §15.1 has the owner set the timeout and cap after the dry run. Strict xfail:
  `test_scraper_fetch_transport_attack_s565a.py::TestG1LookupGuards::test_huge_but_valid_deadline_still_connects`.
- **F3.** A lookup cut off by the deadline keeps one daemon thread until the system resolver returns; at most one per
  request (so at most `run_request_cap` in a run). The host is not closed after `REQUEST_TOO_LONG`, so each listed page
  on a slow-resolving host starts its own. Characterized by
  `test_hanging_lookups_hold_one_thread_each_until_the_resolver_returns` (10 requests, 10 threads, 0 after release).
- **F4, the wall-time bound per request.** Connect (per address tried) and handshake keep `timeout_seconds` `t`
  (RF:4701). The read phase spends only the time left on the same clock the lookup used, so the tight bound is
  **`D + (N+1)·t`** (D = `request_deadline_seconds`, N = addresses tried), plus small overheads: **60 s at D = 30 s,
  t = 10 s, N = 2.** READY's outer formula `lookup_bound + N·t + t + D` (`READY…r3.md:187-198`, the form the brief
  prescribed) counts the deadline twice: **90 s** at the same numbers. s565a measured four cases, all under both bounds
  (e.g. D 1.0, t 0.6, N 2: `SendTimeout` in 2.00 s; READY 3.80 s; tight 2.80 s).
- **N1 to N5, kept as strict expected failures** (`tests/test_scraper_fetch_transport_attack_s553a.py`, source and
  decorators identical to s553a's, per s565a Step 7): N1 `Transfer-Encoding: gzip, chunked` returns the framing as the
  page; N2 two different `Content-Length` headers, the first is taken; N3 `Content-Encoding` not checked (identity
  asked, bytes returned raw); N4 a `BaseException` other than `KeyboardInterrupt`/`SystemExit` from a sender escapes
  uncoded (`HttpsSender` raises none); N5 a TLS cut before the headers end is `TLS_ERROR`, never retried.
- **Carried from round 2** (module docstring): `urllib.robotparser`'s habits (no `*`/`$`, first matching group, first
  match, part-word agent match); a site that never sends `close_notify` after a length-less page is unreadable (the dry
  run shows it); `crawl_delay_limit_seconds` accepts any finite non-negative number (owner's value 60); N8 (robots
  401/403 closes the host, stricter than RFC 9309).
- **Not ruled, carried as the lead's choices** (READY "Prior open points carried forward" 1-4): the wire-overhead
  allowance 1,048,576 bytes; a malformed `Crawl-delay` in the chosen group closes the host; the plain-decimal grammar
  (`.5` and `5.` refused); a deadline-capped socket timeout maps to `SendDeadlineExceeded`. Your view on each is
  welcome; they go to the owner.

## Evidence (s570a, VM101, CPU, Python 3.10.12 `~/venvs/torch`, one file at a time, base `7e99095` + the package)

| Command | Result |
|---|---|
| `python tests/test_scraper_fetch_transport.py` | rc 0, `Ran 59`, `OK` |
| `python tests/test_scraper_fetch_transport_attack_s536a.py` | rc 0, `Ran 26`, `OK` |
| `python tests/test_scraper_fetch_transport_attack_s545a.py` | rc 0, `Ran 41`, `OK` |
| `python tests/test_scraper_fetch_transport_attack_s553a.py` | rc 0, `Ran 42`, `OK (expected failures=5)` |
| `python tests/test_scraper_fetch_transport_attack_s565a.py` | rc 0, `Ran 10`, `OK (expected failures=1)`, 34 s |
| `python tests/test_scraper_fetch_transport_mutants.py --clean-only` | rc 0, `clean control: GREEN (main=59, s536a=26, s545a=41, s553a=41)` |
| `… _mutants.py --mutants 1 53` | rc 0, 53 of 53 `killed` |
| `… _mutants.py --mutants 54 57` | rc 0, 4 of 4 `killed` (#54 G1, #55 G2, #56 G4 M38, #57 G4 #42) |
| the five suites under `python -m pytest -q -p no:cacheprovider` | 59 passed; 26; 41; 37 passed 5 xfailed; 9 passed 1 xfailed |
| s565a hand mutant v7 (after-wait check removed) + s565a file | rc 1: `test_result_arriving_at_the_deadline_starts_no_connection` FAIL, nothing else |
| s565a hand mutant v8 (entry check removed) + s565a file | rc 1: `test_spent_deadline_starts_no_lookup_and_no_thread` FAIL, nothing else |
| main suite with one test disabled, then the s553a GAP3 test | rc 1: `… not found in 'clean control: GREEN (main=58, …)'` (the count pin bites; the label-only check would have passed) |

## Questions

Allowed answers per question: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` ·
`NEEDS EVIDENCE`.

**Q1. G1, the lookup bound.** Is there a path on which a request whose deadline is spent during the name lookup still
reaches TCP connect, TLS or a read, or on which a late resolver result starts a connection? The bound is installed by
replacing `HTTPSConnection._create_connection` (private; CPython 3.10 `http/client.py:878,971`). Is that hook reached
on every connect this module makes on 3.10, and is there a code path in `http.client` that connects without it?

**Q2. G2 and the widening F5.** The owner accepted the wider rule; this does not ask whether to keep it. Is there a
listed path that passes `_is_valid_path` (`:876-892`) and is then checked by the robots reader as a different path than
the one sent (a robots bypass like round 2's `/%2Fprivate`), or that raises anything uncoded at fetch time?

**Q3. F4, the bound.** Is `D + (N+1)·t` plus small overheads a true upper bound on one request's wall time with this
code (lookup, each connect, handshake, reads, close)? Is any phase uncounted, for example the connection close, a TLS
shutdown, or the record call?

**Q4. F3, threads.** Can one request start more than one lookup thread (redirect hops, retries, the robots load)? If
each hop or retry is its own request against `run_request_cap`, is "at most one per request" the right statement?

**Q5. G3, the runner.** Can a mutant be counted `killed` for a reason other than its own change (a crash, a timeout, a
tripwire, the GAP3 test)? Does the pinned clean control (`main=59, s536a=26, s545a=41, s553a=41`) now refuse every
state in which a suite runs fewer tests than it should?

**Q6. The tests.** Does each new or converted test fail for the reason its docstring gives (the two s565a G1 guard
tests, G4's M38 and #42 tests, s553a's converted GAP1, GAP2 and GAP3)? Is each strict expected failure (N1 to N5, F2)
a true statement of its limit, failing for the reason written and no other?

**Q7. Output rule (X-6P2-SCRAPER R1 Q7).** Do any of the round-3 additions (the lookup thread, the `OverflowError`
path of F2, the `INVALID_PATH` refusal) put host, path, resolver or exception text into an exception, a record or a
`repr`?

## Not asked

The owner's rulings (rules a to g, the seven round-2 rulings, F5 accepted, F2 a stated limit). The U4 caller, the
configuration file, the real robots read, the dry run. Nothing here measures hit rate. Beta's review is independent
and not binding; the owner decides.
