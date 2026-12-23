# X-DECLARED-TEST R1: Alpha review request, the declared test (a design exchange; no code)

Base commit: a24257e (main, 2026-12-23). This request holds no code and no package: everything to review is in this file. Nothing in it measures hit rate; it fixes, before any counted draw exists, how the hit rate will be counted.

## Prior record

- **Searches run by the lead on main at a24257e** (`git grep -l -i`, over `docs/TODO_CONSOLIDATED.md`, `docs/exchange/`, `docs/BACKLOG.md`, `docs/LEADS.md`, `CLAUDE.md`): "declared test" in 5 file(s); "abstain" in 13 file(s); "DECLARED-TEST" in `docs/exchange/` in 0 file(s) (no earlier exchange of this name). In the owner's ruling file on VM101 (git-ignored): "declared test" occurs 3 time(s), "abstain" 0 time(s). The lead has not read those lines one by one for this request; the advisor's own search, quoted below, was over the project documents.
- **What this is:** the advisor's draft of 2026-12-23 for the owner's declared test (which draws count, which pool size decides, when the loop may abstain), written at the owner's request (2026-12-23 9:52 AM: the advisor answers pending items, "any uncertainty put it before beta"). It is not in force. The owner keeps the last word on the start of the counted test.
- **Labels:** the list of what is not counted (section 1) is ALREADY RECORDED in the owner's rulings the draft names. Sections 2, 3 and 5 (the deciding pool size, abstaining, when it is judged) are NEW: no ruling was found on them. CHANGES A RULING: none.
- **Not searched:** the chapters, the proposals and the code. No code depends on this draft today.
- **The yardstick it serves** (`CLAUDE.md`): TFM is judged by whether its prediction pools hit more often than k/1000 on draws the sieve never saw.

## The draft, word for word (advisor, 2026-12-23)

M1 list item 51: the owner's declaration of which draws count, which pool size decides, and when the loop may abstain. It must be fixed before the first counted draw. The owner asked the advisor for its view (2026-12-23 9:52 AM) and delegated the pending items, with uncertainty going to Beta. This draft is not in force until he gives the start (he keeps the last word on the start of the counted test).

**Prior record searched (project docs only; the ruling file on VM101 was not searched):** his rulings of 12-10 and 12-11 on what is not counted (catch-up draws, seal-damaged draws, the first-seal and backlog cases, "the release does not wait"); the 12-19 ruling of 24 hours for the notice and 48 hours for the release; the 11-24 measurements at pool 300 (a pool of 300 survivors covers about 259 distinct numbers); the 12-11 run-sheet question "pools filled to exactly 100 distinct numbers" (asked, not answered: "only when the test is next up"). No ruling was found on the deciding pool size, on abstaining, or on when the test is judged.

## 1. Which draws count
- Every draw of the stream released after the start date, midday and evening, in order, each once.
- A draw is counted only if its pool was sealed before the draw (shown by the seal proof, U7) and graded against the candidate before release.
- Not counted, by his earlier rulings: every catch-up draw (since 26 February 2026); a seal-damaged draw; a first-seal-unknown or backlog-state-unknown draw; a draw released as not counted at 48 hours. Each is listed with its reason in the test record.
- No draw is removed from the count after its result is known, for any reason.

## 2. Pool size
- One deciding size, fixed here, in distinct numbers: **100 distinct numbers** (chance is exactly 100/1000).
- Sealed alongside it on every draw and reported, never deciding: the top 50 and the top 300 distinct numbers, nested (the 50 inside the 100 inside the 300).
- A pool that cannot be filled to its size with distinct numbers is not padded at random without saying so: see abstaining.

## 3. Abstaining
- The loop abstains on a draw only when it cannot produce a full valid pool of the deciding size before the seal deadline (no model that passed its gate, too few distinct numbers, a failed step). The abstention is sealed before the draw like a pool and is listed in the record.
- No confidence-based abstaining in this test. It can be declared later as a new test with a new start date.
- Reported: hit rate over counted draws, the number of abstentions, and the hit rate with abstentions counted as misses.

## 4. What is under test
- The whole loop as it runs unattended: its retrains, its new window searches after a regime change, and WATCHER's decisions. A change of window or model by the loop does not restart the test.
- A change by a person to the pool rule, the pool size, the abstain rule, or the list of what is counted starts a new test with a new start date. Bug fixes that do not change those are logged with their date and commit.

## 5. When it is judged
- At a fixed number of counted draws, set before the start, with one planned early look at half that number. Results in between are shown but change nothing.
- The comparison is the deciding pool's hits against chance for that pool size (one-sided exact binomial), stated with its interval. The 50 and 300 pools are reported the same way and labelled secondary.

## Questions for Beta

Answer each with NO OBJECTION, OBJECTION (LIVE or THEORETICAL, one sentence why), SUGGESTION or NEEDS EVIDENCE.

**Q1. Deciding pool size.** Is 100 distinct numbers the right deciding size, with 50 and 300 sealed and reported as secondary? The alternative is 300 deciding. With no measured edge yet, which size gives the better chance of a clear answer in a year of draws (about 730), and why?

**Q2. Number of counted draws for the verdict.** Propose the verdict point and the one early look for the deciding size you favour, with the edge each could detect (state the assumed hit rate, the error rates and the arithmetic).

**Q3. Abstaining.** Is "abstain only when no full valid pool can be sealed" enough to keep the test honest, and is reporting the rate both ways (abstentions left out, abstentions as misses) sufficient?

**Q4. The loop as the unit under test.** Sections 1 to 5 let the loop retrain and re-search during the test. Is there any way this lets information from a counted draw reach the pool sealed for that same draw, given sealing before the draw and grading before release?

**Q5. Anything a later reader could use to say the result was chosen after the fact** that this draft does not close.
