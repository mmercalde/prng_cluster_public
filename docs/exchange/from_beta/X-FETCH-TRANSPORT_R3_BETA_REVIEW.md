# X-FETCH-TRANSPORT R3 — Beta review before commit

2026-12-23 PST · Final round · Test delta only · First read 17:40 PST

## Prior record

- **ALREADY RECORDED** — I repeated the 15 searches in the request at lines 8–22 against its document set, excluding the incoming request. All counts matched. I also searched the wider docs, including TB rulings, proposals, chapter audits, TODO and exchange, and the clone's transport reports for timeout rounding, premature expiry, `gettimeout`, the resolver hold and profile hooks. I found no missing governing document for this delta.
- **ALREADY RECORDED** — `docs/exchange/LEDGER.md:176–178`, `DEFERRED.md:65` and `X-FETCH-TRANSPORT_R2_BETA_REVIEW.md:84–100,112–118` establish the prior positions. The request now includes the interface and December 10 decisions. I matched the R1 record copies of `IFACE_fetch_transport.md:23–34` and REV9:1340–1345,2686–2688,3259–3266 to the hashes at R1 request:18–19 and `docs/TODO_CONSOLIDATED.md:512`. I checked the delegation and scope in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:5335–5343,5375,5531,5652`. The local file ended at 5707. Independent verification of the 14:22 and approximately 16:07 blocks was **UNAVAILABLE**. I used the scope given in the request at lines 37–38,79–83,339–342.
- **NEW** — The short successful request in Q2, the expired test hold in Q4, the guarded timeout change in Q6 and finding 1. The 13 disclosed cases remain recorded limits. **CHANGES A RULING** — none. I did not search other machines, private archives, real pages, page lists or live run state.

### Checkouts at first read

Review clone `~/tfm_worktrees/ft-beta-r3-20261223` at `b6f5e60f32ebf1e0a4fb5e0bbe83dd460153a2a5`. Output of `git status --porcelain` follows.

```text
?? docs/drafts/fetch_transport_20261222/
?? docs/drafts/fetch_transport_attack5_20261222/
?? docs/drafts/fetch_transport_attack6_20261222/
?? docs/drafts/transport_r3_20261223/
?? docs/drafts/transport_r3_attack2_20261223/
?? docs/drafts/transport_r3_attack3_20261223/
?? docs/drafts/transport_r3_attack_20261223/
?? docs/drafts/transport_r3_reread_20261223/
?? docs/drafts/transport_r3_restore2_20261223/
?? docs/drafts/transport_r3_restore3_20261223/
?? docs/drafts/transport_r3_restore_20261223/
?? docs/drafts/transport_test_fixes_20261223/
?? tests/test_scraper_fetch_transport.py
?? tests/test_scraper_fetch_transport_attack_s536a.py
?? tests/test_scraper_fetch_transport_attack_s545a.py
?? tests/test_scraper_fetch_transport_attack_s553a.py
?? tests/test_scraper_fetch_transport_attack_s565a.py
?? tests/test_scraper_fetch_transport_mutants.py
?? utils/scraper_fetch_transport.py
```

Exchange checkout at `665e8b4d3be0a844cdf8df8539c74acdbad36d39`. Output of `git status --porcelain` before this reply follows.

```text
?? docs/exchange/to_beta/X-FETCH-TRANSPORT_R3_ALPHA_REVIEW_REQUEST_test_fixes_delta.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 Confirmed kills | NO OBJECTION | — |
| Q2 Rewritten checks | OBJECTION | THEORETICAL — Losing the short successful lookup hides a premature deadline check that the submitted transport does not contain. |
| Q3 Test identities | NO OBJECTION | — |
| Q4 F2 pair | SUGGESTION | — |
| Q5 Limits and module wording | SUGGESTION | — |
| Q6 Restored catches | OBJECTION | THEORETICAL — A timeout adjustment conditional on a socket getter escapes the new checks in simulation and is absent from the submitted transport. |

**No LIVE objection remains from R2.** The two new coverage gaps concern future changes. I found no evidence invalidating a recorded kill in Alpha's run. The complete socket-enabled replay here was **UNAVAILABLE**.

I use the request's Main, M, A553 and A565 file names at lines 85–92. T is `utils/scraper_fetch_transport.py`. R2 anchors refer to `~/tfm_worktrees/ft-beta-r2-20261223`. Log references below are under `docs/drafts/transport_r3_restore3_20261223/logs/` unless otherwise specified.

## Reasons

### Q1 — Confirmation

I found no further false kill outside the stated limits. M:1368–1378,1464–1480,1487–1504 requires a clean pass and a second failure with the same test ID, all with failfast enabled. A565:695–730 passed. In a scratch runner restricted to Main:3097–3151's test, I repeated R2's 650 ms pause before Main:3142 on every mutant invocation of an unchanged row. The clean control was green and the row printed `SURVIVED`, rc 1. The remaining exposure to a repeatable delay is real and already stated at request:292–301. Confirmation compares IDs, so it cannot establish that two assertions within one test failed for the same reason.

### Q2 — A short successful request disappeared

R2 Main:3180–3186 and R2 A553:659–663 exercised success at a one-second deadline with a two-second socket timeout. Both now use 30 seconds (Main:3180–3187, A553:747–753). This also removes a case where the remaining budget is positive but below one second.

I replaced T:692 in memory with this deliberately faulty check after a successful wrap.

```python
wrapped = orig_wrap_socket(*args, **kwargs)
if int(request_deadline_seconds - (time.monotonic() - start_mono)) <= 0:
    raise SendDeadlineExceeded()
return wrapped
```

R2 Main’s lookup test failed with `unexpected SendError: SendDeadlineExceeded`. The corresponding R3 lookup test passed. In the reduced R3 runner the row survived, rc 1. Changing only Main:3180's deadline back to 1.0 gave a confirmed kill, rc 0. All four R3 suites had the same local failures, skips and expected failures as their unchanged controls. As a cross-check, truncating the general guard at T:718 instead **was** detected by Main:1776–1783.

I infer the socket cases would miss the wrap-only fault under ordinary timing. The stalled handshake never returns successfully from the wrap, the drip already expects deadline expiry, and the other local TLS cases use long budgets (A553:400,785–814,915–930,1292–1327, Main:2662–2669, s545a:814). A deterministic check could hold the monotonic clock fixed, complete the in-memory wrap with a fraction of a second left and require the response. This preserves the short success case without a wall-clock cutoff.

### Q3 — Which tests started

The s536a child printed `PASS 26`. Both A565:787–831 checks passed, including the count-preserving replacement. I compared all four started-name multisets with the pins, even in suites with socket errors. All matched. M:1123–1132,1153–1158,1182–1189,1287–1319 checks multiplicity, skips, counts and expected failures. I found no extra route to green outside the stated boundary. The identity is the last two components of the reported ID. Body execution and file provenance remain outside it. M:1301–1308 still allows failure attribution before name comparison, as disclosed.

### Q4 — The pair distinguishes the fix, but the hold expires

I found no case where both tests stayed green after removing F2. The observation now precedes socket construction (A565:161–174,193–205, T:623–634,712). The original pair, the wait-bound test and the five-copy matrix passed locally, including both cap changes and the explicit socket refusal (A565:225–233,301–351,385–419). The ordinary mode here also runs under the sandbox's socket restriction.

**Both can go red with F2 present.** A565:156–159 returns addresses after ten seconds even if the release was never signalled. In separate runs I paused only the calling thread for 10.25 seconds at T:607 on the first huge wait. The unchanged expected-failure test unexpectedly succeeded and the pin saw `[]` instead of `[OverflowError]`. The resolver had already set the event at T:603. CPython's `threading.py:604–608` then skips the timed condition wait. A565:204 counts entry into the wrapper. It cannot establish that the underlying wait blocked. This required a planted long stall, outside the mutation runner (M:26–32). Record the ten-second limit or have the fixture report an expired hold explicitly.

### Q5 — Narrow three statements

- The B1, B2 and error-context changes reflect R2:58–82,112–114. See `urllib/robotparser.py:95–103,121–125,219–227,266–273`, Main:3854–3866 and T:69–74,919–929,1415–1428,1675–1686. The deferred callback case stays deferred. The C25 wording change is future work.
- At request:290–291, say that an already completed lookup bypasses this overflow. A failed or empty lookup can still fail at T:610–619, and connection can still fail at T:629–640. Page delivery is not assured.
- At request:302–304, restrict the claim about `settimeout` to calls executed on the fake socket. See Q6. At request:164–168, distinguish entering the wrapper from reaching the underlying wait. A565:229–233 compares with the full 30 seconds, so it does not independently measure the remaining budget at T:589–607.

### Q6 — The named restorations hold within the evidence available

I reproduced the individual assertion failures for rows 67 and 70–75 (M:1016–1087, Main:3142,3187, A553:661,750,765). For 68–69 I read Alpha's `direct.txt:67–68,152–153` and `runner_all.txt:70–71`. I found no additional false red on the unchanged transport from the hook. Its planned TLS calls are exempt from the duration check (A553:253–256,298–329).

**A further late return is plausible.** A capability check before adjusting an existing socket timeout is ordinary defensive code. The two-second increment below is a planted error. I inserted it immediately before T:692.

```python
if hasattr(args[0], "gettimeout"):
    args[0].settimeout(args[0].gettimeout() + 2.0)
```

The missing getter was already noted in `docs/drafts/transport_r3_attack3_20261223/ATTACK_s684a.md:115` for an unconditional call. The guard changes the result. Neither fake implements the getter (Main:3070–3093, A553:583–605). Both bypass the increment. All runnable checks in the four R3 runner suites matched control. Giving Main's fake a getter returning its last recorded setting kept clean green and made Main:3187 reject 4.0.

I separately ran the two handshake **test methods** with a simulated server and a socket double exposing the getter. The wrap stub slept for the socket timeout and raised `TimeoutError`. Both controls passed at 2 s. At 4 s R2 failed its 2.8 s bound at 4.004 s and R3 passed (R2 A553:689–695, R3 A553:798–814). CPython's `ssl.py:1049,1099–1113` carries that timeout into the handshake. This supports a further loss by inference. The simulation did not exercise native TLS or prove a full-runner survivor. Keep it separate from the 13 measured cases at `cases.txt:20–25,30–35` and `docs/drafts/transport_r3_reread_20261223/REREAD_s699a.md:62`.

## Additional finding

1. **The hook clears a pre-existing thread profiler.** A553:264–272 saves and restores the calling thread's profiler but exits with `threading.setprofile(None)`. I installed a sentinel, entered and left an empty `_WaitsAfterStop` block and observed that `threading.getprofile()` returned `None`. Save and restore the prior threading hook too (`threading.py:58–70`). I saw no effect on the isolated runner results.

## Verification boundary

I matched all 34 SHA-256 values at request:79–125 and reproduced the exact 1,225-line final diff against R2. T, s536a and s545a matched R2 byte for byte. The request SHA-256 was `a3887b901e849bfe6643b94675d879487e03d3907a85bfc8e5d6fb854dc7bd66`.

I activated `~/venvs/torch`, used CPython 3.10.12 with bytecode disabled, and ran from a private directory under `/tmp`. Seven selected A565 tests completed with one expected failure. The full clean command stopped at Main:224 with EPERM. Separate four-suite controls started 65, 26, 41 and 46 tests. Eight socket errors and two skips were **UNAVAILABLE** for comparison. I read and counted Alpha's `runner_all.txt:1–78` independently of those local checks. It records 75 consecutive rows, 74 kills, row 55 declared and rc 0. No real lookup or fetch was made. No checkout files were changed except this reply.
