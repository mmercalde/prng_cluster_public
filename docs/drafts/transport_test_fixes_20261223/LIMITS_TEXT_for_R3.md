# Text for the limits of the fetch transport (for the Beta R3 request)

Text only. No code changed for these. Source: Beta R2 review, Q2, Q3, Q6 and Q9, each measured again or checked at the lines by s627a.
The module is unchanged.

## Under limit B1 (lost Disallow lines; Beta R2 Q2)

**Two more ways a Disallow line is lost, with no Allow line needed.** For the listed page `/p`, after `User-agent: *`:

1. An empty line and then `Disallow: /p`: the empty line ends the group, the rule belongs to nobody, and the page is fetched.
2. An empty `Disallow:` and then `Disallow: /p`: the empty rule allows everything and is met first, and the page is fetched.

Also, `Allow: /?` opens the site only for the group that applies to us, and only for paths that no earlier rule matches: with
`Disallow: /p` placed first, `/p` stays blocked.

## Under limit B2 (what the property test does not draw; Beta R2 Q3)

The property test draws no path longer than 58 characters. A rule applied only up to 58 characters passes it; the path `/`, then 56 `a`,
then `%41` shows the difference. The submitted rule has no length limit and refuses that path.

## Under limit F2 (deadline above `threading.TIMEOUT_MAX`; Beta R2 Q6)

"Every page" means: every page whose lookup has not already answered when the wait begins. If the answer is already there, Python skips the
timed wait and the page gets through.

## On "nothing leaks" (Beta R2 Q9, with Q4)

The sentence at `utils/scraper_fetch_transport.py:69-74` holds for errors the transport itself makes, in a clean calling context. A sleep
callback that raises its own chained transport error passes through with its context. Correcting the sentence is a module line; it is left for
the next time the module is opened, together with Q4, which stays deferred.

## The mutation runner (Beta R2 Q5)

A failure counts as a kill only if the clean source then passes and the mutant fails again at the same test. A slowdown that hits both mutant
runs of a test that still depends on a clock, and misses the clean run between them, can still give a kill.

The clean control compares the names of the tests that ran with a pinned list for each suite. It checks names, not bodies:

- A test emptied under its own name keeps the control green (measured). Two tests of one class that trade names do too, but then both still run.
- `test_GAP3_` in s553a is outside the runner and outside its list, because it starts the runner itself.
- Asked to run a test-file change on a suite other than main, the runner still prints `PASS` without running it (R2 limit B5). Its own loop never asks.

A module change that makes the wait for the lookup 2 s too long passes all four suites of the runner. A test in s565a, which the runner does not run, catches it.
The s553a checks of the slow body and of the handshake now allow a longer overrun than their old clock limits did. With the handshake's time limit
2 s too long, s553a is green where the R2 form was red; the main suite is red in both. So the runner still sees it, by the main suite alone.
