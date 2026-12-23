# X-FETCH-TRANSPORT R1 — Team Beta review before commit

2026-12-22 PST · Main and review clone at `7e990950e4a9f9ef7ccd8c3ee112d909b0dc1a03`. I read the uncommitted package in `/home/michael/tfm_worktrees/ft-beta-r1-20261222`. Advisory review for Michael.

## Prior record

1. **NEW omission, ALREADY RECORDED ruling.** The request's list misses the 09:35 approval in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF) at RF:4271–4278. It governs exact configured targets, counted redirects, the distinction between missing and unreadable robots, and closing a disallowed site for the run with a log line only. It also sets the retry waits. The module cites the time at `utils/scraper_fetch_transport.py:4–6`. This matters to Q2 and Q4.
2. **ALREADY RECORDED.** I searched the exchange ledger, deferred list, prior X-6P2-SCRAPER reviews, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, chapter audits, consolidated TODO and wider docs for the module, fetch transport, robots, G-POLITE, GAP3, tripwire and record terms. Ledger rows 73, 137, 141 cover the design, row 176 this request. R1:66,92 covers output and fetch checks, R2:77 the build gates. TODO:494 names REV9. I checked REV9:1340–1351,2303–2318,2492,2688,3241–3266, `IFACE_fetch_transport.md:5–16,25–30,42`, RF:4223,4349–4356,4449–4455,4701,4834–4844, the round-3 brief, READY and attack records. F2, F5, the parser choice, connection timeouts and N1–N5 retain their stated dispositions.
3. **NEW.** The path collision, timing counterexamples, control and expected-failure counterexamples, and robots traceback below. **CHANGES A RULING** — none proposed. I did not examine real sites, caller configuration, other machines, private archives or live state.

### Working trees at first read

`git status --porcelain` on main at 18:10 PST

```text
 M docs/exchange/LEDGER.md
?? docs/exchange/to_beta/X-FETCH-TRANSPORT_R1_ALPHA_REVIEW_REQUEST_fetch_transport.md
```

Review clone, same command with optional index writes disabled

```text
?? docs/drafts/fetch_transport_landing_prep_20261222/
?? tests/test_scraper_fetch_transport.py
?? tests/test_scraper_fetch_transport_attack_s536a.py
?? tests/test_scraper_fetch_transport_attack_s545a.py
?? tests/test_scraper_fetch_transport_attack_s553a.py
?? tests/test_scraper_fetch_transport_attack_s565a.py
?? tests/test_scraper_fetch_transport_mutants.py
?? utils/scraper_fetch_transport.py
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 Lookup expiry and connection hook | NO OBJECTION | — |
| Q2 Path checked versus path sent | OBJECTION | LIVE — A valid listed target with an encoded separator can take another path's robots permission and reach GET. |
| Q3 Wall time | SUGGESTION | — |
| Q4 Lookup threads | NO OBJECTION | — |
| Q5 Mutation evidence | OBJECTION | LIVE — Skipped checks can leave all four pinned counts green and an unrelated test error can earn a kill. |
| Q6 Test reasons | OBJECTION | LIVE — N5 reported an expected failure here before the TLS case began. |
| Q7 Round-3 output | SUGGESTION | — |

**Additional LIVE objection in finding 2** concerns a pre-existing output path. I found no evidence that a specific one of the reported 57 kills was false.

Below, T means `utils/scraper_fetch_transport.py`, M means `tests/test_scraper_fetch_transport_mutants.py`, Main means `tests/test_scraper_fetch_transport.py`, and A553 and A565 mean `tests/test_scraper_fetch_transport_attack_s553a.py` and `…_s565a.py`. Standard library anchors are under `/usr/lib/python3.10/`.

## Reasons and checks

### Q1 — The lookup cannot connect on its own

The worker only stores an answer or exception and signals completion. An expired wait or a result at or beyond the deadline leaves the caller before the address loop. A late worker has no continuation into connect. The separate exception case at T:585–587 also exits before connect. See T:557–595,604–615,675–690.

On installed CPython 3.10.12, the production class matches T:627,669–675. HTTPS calls the base connect before wrapping TLS. The base calls the instance hook. Even auto-open calls the same connect when the socket is absent (`http/client.py:876–878,968–981,1003–1007,1474–1485`). I found no alternate production connection path. The injected replacement classes in tests are outside that conclusion. Expiry **after** the successful lookup check can still occur during connect or handshake under RF:4701. See Q3 for wait timing.

### Q2 — An encoded slash changes the permission used

I listed only the exact target `/data%2Fpublic` in a fake-sender check and served these robots lines.

```text
User-agent: *
Allow: /data/public
Disallow: /data
```

The reader compared `/data/public`. The sender received `/data%2Fpublic`. Removing the Allow line gave `ROBOTS_DISALLOWED` with only the robots request. A second check through real `http.client` with an in-memory socket captured `GET /data%2Fpublic HTTP/1.1`. I also saw `/data?key=1%26view=public` and `/data?key=1&view=public` produce the same comparison string. These are distinct request targets. No assumption about a particular server's routing is needed to reproduce the collision.

T:876–892 checks authority and scheme after decoding. T:1320–1326,1584–1592 gives the configured string to the reader, which decodes and re-quotes before first-match comparison (`urllib/robotparser.py:114,168–179,222–227,266–273`). T:707 and `http/client.py:1156–1161` retain the original target for GET. With the literal target alone the Allow prefix would not match. I found no uncoded exception caused solely by an accepted plain path in these checks.

Keep the owner's reader and F5. Fail closed on ambiguous encoded separators unless the distinct targets can be checked safely. Add paired allowed and refused cases with an assertion on the actual request line, including a listed redirect. The real source list was outside review.

### Q3 — Label the formula as a network timing estimate

For the stated blocking phases, lookup and reads share D. After a timely lookup, N connect attempts and one handshake can consume up to `(N+1)·t` under the stated timeout assumptions. Overrun blocks the GET. Reads recalculate remaining time (T:411–427,446–458,604–615,690–717). Thus 60 s at D=30, t=10, N=2 is a useful estimate for those phases. Neither 60 nor READY's 90 s is an enforced bound for the complete request.

- **Measured** with SystemClock, the production sender, fake resolver/socket/TLS and one address, D=0.10 s, t=0.02 s. A recorder sleeping 0.25 s left a 200 result. One `_send_once` took 0.253 s against 0.14 s, with `mono_end` at 0.003 s. The callback runs after the final measurement and has no timeout (T:1458–1508). An injected sender can also block before that check (T:1418–1428).
- **Measured** with an 80 ms delay inside a wrapped thread start and a blocked stub resolver, D=50 ms. The helper returned `SendDeadlineExceeded` after 130 ms. It computes the wait before startup, then spends the stale remainder (T:564–584, `threading.py:932–940`). Recompute just before waiting. Startup itself has no deadline.
- **Read only.** Context creation, sending, response processing and cleanup have no independent overall timer. The write inherits the remaining socket timeout. CPython's TLS send loop can call send repeatedly. Close delegates to socket close without an explicit TLS `unwrap` exchange (T:542–551,660–669,702–710,746–777, `http/client.py:983–995,1026–1028`, `ssl.py:1268–1282,1358–1364,1373–1376`). I saw no separate peer shutdown wait to add.

### Q4 — Count charged attempts

One production send starts at most one resolver thread. The address loop reuses the returned list. Robots loads enter the same charged loop, and retries and redirects return to its top (T:572–582,598–615,1341–1349,1594–1603,1683–1699,1723–1755). With cap four, my in-memory sequence was robots 200, page 503, retry 302, target 200. I counted four lookups, connects and records. The next fetch stopped at `RUN_CAP_REACHED`. A565:186–204 also passed with ten blocked lookups and none left after release. The cap is per run. It does not limit threads still finishing from earlier runs or arbitrary injected senders.

### Q5 — Count checks and classify failures separately

M:804–821,838–858,939–956 correctly separates detected tripwire replacement, timeout, unrecognized child output and GAP3 recursion from kills. A timeout becomes a problem. A crash without a status becomes an error. The parser ignores the return code if the last line looks valid. Simulated exit −9 with `FAIL 1 SomeTest.test_name` was accepted as FAIL. A tripwire **raised inside a test**, unrelated fixture error or timing assertion can also become FAIL while hook identity remains intact. M:716–724,817–821 merges errors and failures and supplies no cause.

I restricted a scratch runner to s536a and added an identical-text mutation. It survived normally. An unrelated fixture `OSError` only in the fail-fast run made the same no-op print `killed` and exit 0. This demonstrates classification, with no claim about which errors occurred in Alpha's runs.

M:861–875 prints whatever counts it receives. Only standalone A553:1041–1059 pins them. Removing one s536a test in the reduced fixture still printed green at 25. In a separate four-suite copy I hid OpenSSL from test discovery and explicitly skipped the socket-construction test. Main skipped 2, s545a skipped 1 and s553a skipped 7. **The unchanged runner printed 59/26/41/41 and standalone GAP3 passed.** See Main:215,2566–2567, `tests/test_scraper_fetch_transport_attack_s545a.py:760,797`, A553:664,789,1099 and `unittest/case.py:567–575`, `unittest/result.py:58–61,162–167`.

Have the runner require the expected executed tests and expected-failure identities, surface skips as unavailable, check child status against exit code, and distinguish assertion failures from infrastructure errors. Replay ambiguous kills against clean and mutant under identical options. Keep GAP3 external.

### Q6 — Which regressions actually discriminate

| Check | Independent result |
|---|---|
| A565:125–157 | Both passed clean. Removing T:588–589 lost the expected deadline exception. Removing T:565–566 started the resolver. |
| M:598–635, Main:3083–3133,3250–3280, A553:521–580,584–660,1018–1039 | Both suites passed the clean lookup and refusal checks. #54 gave connection error instead of deadline expiry. #55 omitted the configuration refusal. The separate handshake timing check at A553:681–691 was UNAVAILABLE. |
| M:636–663, Main:3294–3318,3320–3385, A553:412–477,768–786 | Both suites passed clean. #56 failed all eight delay cases per suite. #57 allowed another read in both boundary cases per suite. |
| A553:1041–1059 | Simulated clean output at 59 passed and 58 failed. The actual full clean run was UNAVAILABLE. Q5 shows the limit. |

I inspected expected-failure tracebacks and separately checked the resulting bytes or exception. N1–N3 returned 200 with chunk framing, `abc`, and the four supplied gzip-prefix bytes respectively. N4 escaped as `Odd`. The assertions do not establish those exact payloads or the later run state (A553:1061–1097). F2 produced an inner `OverflowError` with a pending stub and an outer connection failure. A565:206–226 only constructs settings and checks for a send error and missing connect. I separately opened a run at 1e10 and saw three failed page attempts (T:916–930,1446–1449,1692–1699).

**N5 is the demonstrated false positive.** A553:1101–1108 counted `PermissionError` at A553:269 as expected before TLS started. In a separate verified in-memory TLS handshake using MemoryBIO, I delivered the partial status line then EOF without close notification. The reader raised `SSLEOFError`, the sender returned the failure as `SendTLSError`, and injecting that error gave one page attempt and `TLS_ERROR` (T:708–709,761–763,1442–1445,1692–1700). This corroborates the limit independently. The shipped N5 assertion alone never tests retries.

Move environment checks outside expected-failure bodies. Add positive characterizations of the exact current results alongside the expected failures. CPython accepts unrelated errors inside those bodies (`unittest/case.py:67–70,589–603`).

### Q7 — Separate fixed errors from request metadata

My marked `gaierror` became an empty `SendConnectionError` with no chain or marker in the formatted traceback. F2 and deadline expiry produced fixed codes. Invalid path produced only `INVALID_PATH` with no chain or record (T:749–783,876–892,972–978,1293–1294). A synthetic non-Exception `BaseException` from lookup **does** escape with its text at T:575–587,764–766. This is the recorded N4 class of limit, not an ordinary resolver failure.

Existing request records and their default repr contain the configured host and whole path, including my query marker, on both failure and success (T:309–315,346–369,1477–1503). REV9:1349–1351,3266 allows host/path metadata. IFACE:30 requires redaction at the log boundary. Do not describe these objects as redacted or log their raw repr. I saw no new resolver text in ordinary records. The separate parser leak below needs action.

## Additional findings

1. **Prior record omission.** RF:4271–4278, detailed first above. Add it to the governing list.
2. **OBJECTION · LIVE — A malformed robots rule places response text in the public chained traceback.** With a valid listed `/p` and a 200 robots body containing `User-agent: *` followed by `Disallow: //[ROBOTS_MARKER]/`, fetch closed the host and returned `ROBOTS_UNREADABLE`. The original `ValueError` remained in `__context__`. I found the marker in `traceback.format_exc()` and nowhere in the record. T:1640–1645 raises inside the handler, contrary to T:64–66 and REV9:1340–1351. See `urllib/robotparser.py:121–124,222`, `urllib/parse.py:464–469`, `ipaddress.py:54`. A553:970–992 checks the code only. Raise the fixed failure after leaving the handler and assert an empty cause and context, clean formatted traceback, no page send and closed host on repeat.

## Evidence boundary and remaining choices

I matched the request hash to ledger row 176 and all seven package and eight record SHA-256 values to the request. I activated `~/venvs/torch` and ran the five scripts separately plus the mutant runner on copies under `/tmp`, with bytecode disabled. No real name lookup or fetch. s536a passed 26. Main ran 59 with 2 errors, s545a 41 with 1 error, s553a 42 with 5 errors, 1 failure and 5 expected failures, s565a 10 with 2 failures and 1 expected failure. Socket creation returned EPERM even for loopback, blocking the full clean control and dependent tests. Full local TLS suites and the 57-row rerun are **UNAVAILABLE**. I read the reported totals at `LEAD_RERUN.md:1–9` and `READY_s570a.md:106–108`. The isolated checks above are separate evidence.

For Michael, I have no objection to retaining the 1 MiB allowance provisionally, closing on malformed chosen-group delay, requiring digits on both sides of a decimal point, and mapping a deadline-capped read timeout to deadline expiry (T:130,179,411–425,446–454,696–701,1137–1144,1653–1668). The allowance counts HTTP framing and headers as well as body. Its adequacy for real sources remains unmeasured.
