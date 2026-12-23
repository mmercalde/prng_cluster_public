# X-FETCH-TRANSPORT R2 — Team Beta review before commit

2026-12-23, VM101. Both trees at `eb11b1b902b2fcd89317cd3c74960e6df0755d99`. Independent review for Michael. The two LIVE objections concern test evidence. The R1 listed-path and robots traceback reproductions are closed.

## Prior record

1. **NEW omission, ALREADY RECORDED requirements.** R2 restores the 09:35 ruling. Its governing list still omits `IFACE_fetch_transport.md`, ordered at RF:4223 and identified in the R1 request at lines 18–19. IFACE:25,30,34 matters to robots, log redaction and fixed failures. T:4–6 also cites the December 10 decisions at RF:111–124,145–154 on gaps, retries and the cap and timeout before fetching. I verified the interface and REV9 against the R1 hashes in the R1 review clone's landing-prep records. See `docs/TODO_CONSOLIDATED.md:499`, REV9:1340–1351,2686–2688,3259–3266.
2. **ALREADY RECORDED.** I checked `docs/exchange/LEDGER.md:73,137,141,176–177`, the R1 pair and hashes, and `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF) at 4271–4278,4349–4356,4445–4455,4701,4834–4844,4969,5062–5067,5098. I searched the catalog, TB rulings, proposals, chapters, audits, TODO, backlog, leads, exchange and wider docs for fetch transport, robotparser, INVALID_PATH, known equivalent, Disallow, omitted tests, timing assertions, false kills, F2 and socket failures. R1:85–93 already mentions timing assertions. B1–B6, A1, N1–N5 and F2 retain their recorded scope except for the qualifications below.
3. **NEW evidence.** The Q2 group examples, Q3 length counterexample, Q4 callback chain, Q5 controlled timing and replacement experiments, and Q6 false positive with both F2 tests. **CHANGES A RULING** — none proposed. I did not search real sites, page lists, other machines, private archives, Gemini run directories or live state.

### First read at 09:49 PST

`git status --porcelain` in the main checkout

```text
?? docs/exchange/to_beta/X-FETCH-TRANSPORT_R2_ALPHA_REVIEW_REQUEST_transport_round5.md
```

`git status --porcelain` in `~/tfm_worktrees/ft-beta-r2-20261223`

```text
?? docs/drafts/fetch_transport_20261222/
?? docs/drafts/fetch_transport_attack5_20261222/
?? docs/drafts/fetch_transport_attack6_20261222/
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
| Q1 Listed paths | NO OBJECTION | — |
| Q2 B1 and Disallow | SUGGESTION | — |
| Q3 Property test | SUGGESTION | — |
| Q4 Error chains | OBJECTION | THEORETICAL — A wait callback must itself raise a chained transport FetchError, which no current production caller is shown to do. |
| Q5 Mutation runner | OBJECTION | LIVE — A scheduling delay during an existing wall-clock assertion can give an unchanged transport a kill and exit 0. |
| Q6 Expected failures | OBJECTION | LIVE — Socket creation failed here before the F2 observation point, leaving both tests green even after the wait overflow was removed. |
| Q7 Row 55 | SUGGESTION | — |
| Q8 Newly refused paths | NO OBJECTION | — |
| Q9 Timing and record wording | SUGGESTION | — |

I use the request's T, Main, M, A553 and A565 abbreviations. A536 and A545 are the corresponding attack files. S587 is `docs/drafts/fetch_transport_attack6_20261222/tests_s587a.py`. Standard library anchors refer to `/usr/lib/python3.10/` unless marked otherwise.

## Reasons

### Q1 — Listed paths

Closed for ordinary configured strings on this interpreter. T:833–836,901–930,1005–1016 requires nonempty ASCII paths unchanged by precisely the first operation at `urllib/robotparser.py:168–173`. The remaining quote is injective here. Each literal percent is escaped and each encoded byte has two hex digits (`urllib/parse.py:830–833,845–855,859`). No two different accepted paths can share a comparison string.

T:1331–1341,1353–1364,1586–1620,1622–1630,1764–1781 checks exact membership and checks the target's robots permission on page redirects. The special robots-load target is separate. T:1730,1458–1465,732 passes the same path to GET. See `http/client.py:1156–1161`. Main:3528–3546,3610–3655 and S587:134–150 passed, including direct and redirected wire captures. I found no listed-side mismatch.

### Q2 — State exactly which Disallow survives

All four B1 pairs reproduced (S587:162–168). “Opens the whole site” needs “for that selected group, unless an earlier rule matches.” Reversing the order to put `Disallow: /p` before `Allow: /?` blocked `/p`. The reverse order fetched it. The reader unquotes the rule value, reparses the full rule, quotes it and takes the first matching prefix (`urllib/robotparser.py:104–128,215–227,266–273`).

A lone nonempty literal prefix in the selected group still blocked in S587:170–178. For an accepted path, such a prefix has no complete escape to decode. Dropping a trailing empty delimiter can only shorten the prefix. **A Disallow can nevertheless be lost without any explicit Allow.** I fetched `/p` with each of these bodies, using an in-memory sender.

| Lines after `User-agent: *` | Result |
|---|---|
| `Disallow: /p` | ROBOTS_DISALLOWED |
| Empty line, then `Disallow: /p` | FETCHED, no rule comparison |
| Empty `Disallow:`, then `Disallow: /p` | FETCHED, first rule allows all |

An empty line resets the group, and an empty Disallow becomes an allowing empty prefix (T:1251–1267,1292,1675–1682, `urllib/robotparser.py:95–103,121–124,174–181,219–227`). Add these qualifications to B1 under rule c. They do not reopen the reader choice.

### Q3 — What the property test establishes

It meets `ft_g917a_prompt.txt:62–68` for the sample. Main:3410–3485 calls the original matcher and captures bytes from HTTPConnection with an in-memory socket. Main:3772–3801,3850–3934 checks quoted comparison, exact request line, collisions and silent refusal. I got 6,000 draws, 5,293 distinct, 1,961 accepted, 1,381 distinct accepted, 4,039 refused and maximum length 58.

**B2 can let a wrong rule pass.** In scratch I restricted the equality check at T:928 to lengths at most 58. The seeded test passed unchanged. For a slash, 56 `a` characters and `%41`, the altered transport sent the escape while the reader compared a final `A`. The submitted transport refuses it. Include longer mixed paths and adjacent escapes in the permanent sample. B3 affects the first diagnostic. S587:193–208 reproduced both the floor failure and the independent reader mismatch with floors disabled. Fixed cases also catch removal (Main:3803–3839).

### Q4 — Original chain closed, separate callback case

T:1679–1686,461–471,502–511,531–541 now raises after leaving each handler. Main:3659–3748 passed for the malformed rule, closed host and all five reader operations. Rows 59 and 62 restored the original contexts in my isolated runs. Uncapped timeouts propagate internally and the sender translates them at T:780–808. I found no response marker in an ordinary public traceback from these paths.

`READY_fetch_transport_r4.md:193` assumes the only FetchError inside the wait is the local CLOCK_STUCK. T:1389–1394,1415–1428 also calls injected dependencies there. After a robots 404 I supplied a sleep callback that caught a marked ValueError and raised `FetchError(CLOCK_STUCK)` inside that handler. The marker survived in context and formatted traceback, and the run remained unbroken. Move the local stuck-clock raise outside the dependency handler and translate callback exceptions uniformly. Separately, calling fetch inside an already active caller exception attached that outer context even with the parser fix. The transport cannot promise that callers supply a clean exception context.

### Q5 — Classification improved, attribution still incomplete

The exit/status, skip, count, expected-failure identity and ordinary error checks work for the cases exercised (M:32–61,881–899,989–1026,1051–1068,1074–1095). A3 is closed for the broad catch. Main:3040–3052,3936–3944 lets the planted OSError escape as an error. Reverting the catch via M:809–820 failed the named assertion. The B5 non-main shortcut exists at M:964–967 but the parent selects only main for test mutations at M:1159.

**A FAIL still earns immediate credit.** Only TEST_ERROR gets a clean replay (M:1160–1169,1189–1195). I reduced a scratch runner to Main:3097–3147's lookup test and added a row replacing text with itself. It survived normally. A 650 ms pause only in the mutant test process just before Main:3142 made the existing one-second assertion fail. The runner printed `killed (main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup)` and exited 0. An OSError at the same point produced a problem with clean replay PASS. A skip produced UNAVAILABLE. The pause simulated scheduling delay. I saw no evidence that it occurred in Alpha's run.

Repeat the named failure on mutant and clean under identical options before crediting timing-sensitive kills. Treat inconsistent results as problems. For row 8 I also verified the direct certificate assertion at Main:1246–1248 against M:138–143.

A reduced s536a control refused an explicit skip and a missing test at 25. Replacing A536:178–184 with a differently named empty test restored GREEN at 26. M:1015–1025 pins only ordinary counts and expected-failure names. Pin ordinary test identities too if GREEN is meant to certify the same checks ran.

### Q6 — Both F2 checks can miss a change

A553:1022–1051,1096–1163,1166–1199,1224–1235 separates setup from the expected assertions and pins the current results independently. N1–N4 and their pins behaved as reported. N5 and its pin correctly skipped here. B5 still applies. A different non-connection result can satisfy N5 alone, just as N1–N3 alone accept any non-SendError as an expected failure. The pins do the discrimination on separate calls (`unittest/case.py:586–604`).

**F2 has a common blind spot.** A565:122–148,234–245,258–308 watches `socket.socket.connect`. T:629–648 constructs a socket first. A construction error becomes the same connection error at T:789–808. I changed only the scratch wait at T:607 to `wait(timeout=min(remaining_lookup, 5.0))` for the short stub. The original reached `_connect_with_timeout` zero times. The changed copy reached it five times across the two tests. Both versions still gave one expected failure and a passing pin under EPERM. With an in-memory socket constructor the changed copy gave an unexpected success and a failing pin, as intended.

Observe entry to `_connect_with_timeout` directly and use a positive control with the same stub and a normal deadline. Keep the three-attempt assertion. F2 itself remains an accepted limit. Qualify “every page” in R2:287. If the lookup event is already set, `threading.py:604–608` skips the timed wait. I forced completion before waiting and T:605–619 returned the stub addresses at 1e10. The pin also supplies robots separately (A565:269–272).

### Q7 — Version-specific equivalence

M:63–74,667–682,1141–1195 applies the change and checks the row name, errors and kills. Only row 55 receives the survival exception. A real difference outside the sample can therefore stay green. There is no exemption for another current row. The comment alone limits future additions, and the reason can be empty. The external checks at `tests_s597a.py:37–52` cover both.

I verified equivalence on the supplied 3.10.12 checks. The same Part A test failed on local 3.12.12 at `////`. Its `urllib/parse.py:544–548` preserves the extra slashes unlike 3.10.12 at lines 554–556. T:915 still refuses them. I read the 3.11.17 numbers in `CHECK_s597a.md:64–76`. That interpreter was UNAVAILABLE here. Add `////a` to Main:3273 and qualify M:71 by runtime behavior. B4 is conditional. B6 correctly distinguishes `ft_g917a_prompt.txt:34` from the R1 request at lines 32–37.

### Q8 — Three shapes, relative to round 3

The R1 clone's T:876–892 and current T:908–930 differ in acceptance by the added equality test. A decoded escape shortens the ASCII input. Otherwise, only an empty query or empty parameter field disappears (`urllib/parse.py:403–417,519–530,535–563,670–681`). Split at the **first** question mark and the **first** semicolon in the last pre-query segment. Thus `/a??`, `/a;;` and `/a;/b` remain valid. I compared both modules on 137,257 slash-prefixed strings with zero through six more characters from `/;?a%2F`. Of 117,365 formerly accepted, 28,621 became invalid. All differences matched those three shapes.

### Q9 — Wording

T:116–120 correctly scopes the estimate. T:589,605–607 samples the wait before thread start. T:1497–1517 measures before recording. T:371–382,1515–1541 includes full host and path in both record branches. Keep redaction at the caller boundary. Qualify T:69–74 to cover transport-generated FetchError and FetchConfigError in a clean calling context. Sender exceptions normally have empty args (T:291–296,803–808), N4 is recorded, and Q4 gives the callback exception.

## Additional finding

1. The governing references omitted from the R2 list are given first under Prior record. No new owner decision is implied.

## Verification boundary

I matched all 26 hashes in R2:64–92, including the two versions of the runner and s579a tests. I activated `~/venvs/torch`, disabled bytecode and ran the named scripts separately on temporary copies under `/tmp`. No real lookup or fetch. CPython 3.10.12 results follow.

| Script | Local result |
|---|---|
| Main | 65 run, 2 socket errors |
| s536a, s545a | 26 passed, then 41 run with 1 socket error |
| s553a | 47 run, 5 socket errors, 1 dependent GAP3 failure, 2 skipped, 4 expected failures |
| s565a | 14 run, 3 dependent runner failures, 1 expected failure |
| Updated s579a, s587a | 25 and 16 passed |
| s597a | 2 Part A passed, 3 unrelated Part B skipped |
| M --clean-only | Exit 1, TEST_ERROR at Main:224 |

Socket creation returned EPERM (Main:224,2601, A545:776, A553:273). Full local TLS verification and the complete 66-row runner are **UNAVAILABLE**. I read `READY_s591a.md:67–76` for the reported full run. In separate fresh processes I applied each of the 65 reported changes and ran its named test from `READY_fetch_transport_r5.md:165–230` on clean and changed source. **63 clean passes paired with assertion failures.** Row 20 errored on clean and failed its assertion on changed source. Row 49 errored on both. Neither counts as locally confirmed. These isolated checks do not establish the full runner result.
