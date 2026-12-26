## Prior record

1. **Searches run**, at `e08f9ba`, repository root: `grep -rlF <term>` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` also matches the requests). Files found: `new_draw.flag` 11, `B224` 7, `last_retrain_at` 5, `ITEM20B` 3, `s831a` 0. I read the hits in row B224 and in Beta's review, not every file.
2. **What records the subject:** row B224 (`docs/TODO_CONSOLIDATED.md:556`), Beta's review X-M1-ITEM20B R1 (lines 55 to 59 ask for this retry), and in the inputs `POINTS.md` and `READY_i20b_s831a.md`.
3. **Labels:** the five points: ALREADY RECORDED. READY limits 1 to 4: ALREADY RECORDED, the measurements below are NEW. GAP 1 and GAP 2: NEW as sentences. CHANGES A RULING: none.
4. **Not searched:** the hosts, SER8 archives, the private repository, `logs/` with the owner's rulings, `docs/drafts/`.

# Item 20 part b: one short read of the last small pass (s831a)

**BREAK 0; GAP 2 (one sentence each in the READY, no code). Ready to land: yes.**

Base: `e08f9ba`. `SHA256SUMS_lead` is clean. The whole package, and the earlier package plus the delta, give the same tree. O = `chapter_13_orchestrator.py`, T = `chapter_13_triggers.py`. "Earlier" is the package before this pass. Hit rate was not measured.

## 1. Can a draw be counted twice? Not by the daemon

`probe1_sweep.py` runs the real daemon loop, with its sleep replaced, and makes one file call fail (EIO). One draw, streak 4, so 5 is right.

| Case | This pass | Earlier |
|---|---|---|
| Each of the 47 calls before the first write fails (48 earlier) | 45 counted once; 2 not counted, log says "by hand" | 35; 13 |
| Each of the 37 calls from the first write on fails | 32 counted once; 5 not counted, "by hand" | 32; 5 |
| A second fault later in the day or at the retry, 2,511 pairs | 2,182 once, 329 not counted, **0 twice** | 0 twice |
| Daemon stopped after poll 1 and started again, 49 cases | 45 once, 4 not counted, 0 twice | 0 twice |
| The next draw arrives before the retry | only the newer one counts (READY limit 3) | same |
| **A run by hand while the flag stays** | **counted twice**; the log says "do nothing for this draw" | once |

The 2 uncounted cases before the first write are the save's own path checks (O:496). The grade exists by then, so the mark is off. That is the cautious side, and the log gives the right advice.

**GAP 1.** The last row is not in the READY's limits. After a read error a run by hand was right before; now it is wrong for as long as the flag is there. Sentence to add: *"While the flag stays after a read error, a run by hand counts the draw twice; the log says so."*

**GAP 2.** The retry reads the pool as it is at that moment. If Step 6 has written a new pool in between, the old draw is graded against a pool made after it. In the probe this gave a false hit. The earlier package had the same exposure through its run by hand. By reading, main has it whenever a flag waits, for example during a halt. So this is not a new kind of loss, and one failed look leaves only one poll (30 s) for it. Sentence to add: *"Legacy route: a draw that waits is graded against the pool that is there at the retry, also one made after the draw."*

## 2. A lasting error: it goes round, and it loses less than main

One hour is 120 polls at the default 30 s (`probe2_lasting.py`):

| Error | This pass | Main |
|---|---|---|
| Pool cannot be read | 120 cycles, 66 KB cycle history, 431 KB log, flag stays | 1 cycle, flag cleared, draw not counted |
| No draw history at all | 120 cycles, 31 KB, 231 KB, flag stays | 1 cycle, flag cleared, draw not counted |
| No pool file | 1 cycle, an empty pool, a miss | same |
| Damaged draw history | 1 cycle, flag cleared | same |

- Nobody is told outside the log. The same is true on main.
- **A halt stops it:** set after poll 3 of 20, there were 3 cycles and no more. The flag stayed.
- When the history came back at poll 5, the draw was counted once and the flag was cleared. Main never counts it.

## 3. The clock (`_reset_after`, T:248)

16 pairs of held and file state (`probe3_clock.py`):

- **Held time in the past:** nothing older replaces it, whatever its count or form.
- **Held time in the future:** a true reset is taken. A larger count, a naive time in either place, a `Z` time, a damaged or missing time, or a missing count is refused.
- **Can a stale copy overwrite a true retrain while the held time is right?** Only if this machine's clock is now behind that time, and only with a count no larger than the held one (READY limit 2). The cooldown goes by the count alone (T:576), so this can only make a request **later**, never early. Measured: held count 1, stale count 0, first request after draw 4 in place of draw 2.
- **What limit 1 costs** (`probe3b_limit1.py`): **one early request.** If it is left lying, no second one is made. If a retrain answers it, that retrain's time is taken and the next cooldown holds. If a person removes the request without a retrain, it comes back at the next draw. On main, the daemon does not take the answering retrain either and goes on asking at every draw.

## 4. Sealed mode: unchanged

- A sealed cycle that fails on a storage error or on a bad value clears the flag after one cycle, on all three trees.
- `getattr(self, "_diag_kwargs", {})`: `__init__` sets it (O:207) before any cycle can run, so a real daemon never lacks it. With the attribute removed by force the cycle counts as legacy and the flag stays. That is right, because the grading then runs as legacy too.

## 5. An ordinary day: the same files

Three cooldown cases, six polls each, frozen clock. All 186 file states (sha256, lock file left out) are the same on this pass, the earlier package and main.

## Tests

| File | Result | Time | Largest process |
|---|---|---|---|
| `test_chapter13_storage_errors.py` | **180 passed** | 161 s | 81 MB |
| `test_chapter13_previous_result.py` | **89 passed** | 35 s | 61 MB |

Before the runs I searched both for paths into the project folder and for dataset, pointer, ledger and seal paths. There are none; the word "sealed" in the first is a mode name, and all files are made up in pytest's folder.

## Limits of this read

- The sweep raises EIO before the call. A call that works and then reports an error was not tried, nor was a failing print to the log.
- My first ordinary-day run printed nothing to compare. I fixed the probe and ran it again; the result above is from the second run.
- No read or command was refused, and no process was killed. One test process ran at a time. The temporary trees are removed.
