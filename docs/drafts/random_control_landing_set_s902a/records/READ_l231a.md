BREAK 0, GAP 4, NIT 4

# l231a: read of the random control pools (l229a). Base: `c7571b6a2a18ed5937f2e9143111067c2e976fca`, HEAD checked first
Proof and scratch folders: `/tmp/l231a_scratch`, `/home/michael/l231a_ff` (both removed). Input sums OK. Both diffs apply cleanly on the whole of `beneath/`.
Line numbers are those of the tree with the package and the three points applied.

## Prior record
- Search: `grep -rniEl "random.?control|control pool|random pool"` in `docs/PROJECT_FILE_CATALOG.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `docs/exchange`,
  `TB_RULING*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`; `B111|B112|B118` in the to-do list. The to-do hits (lines 319, 412) are the random sampler of Step 1, another subject. The first ten file names were listed; the exchange files were not opened.
- The control itself: ALREADY RECORDED (`READY_l229a.md`). The hang of 20 seconds (GAP 4): ALREADY RECORDED there as Q1; its total is NEW. All other points: NEW. None changes a ruling.
- Not searched: the host, ser8 archives, the private repository, project files outside the repository.

## GAP
1. **One failed start costs the whole run its control, and the page does not say why.** `run_practice_loop.py:713`, `random_control.py:63`. I let only the first `start` fail: every seal then said "no master seed (missing)", and a later start refuses, rightly. The page says only "this run sealed no random control pools". *Corrected in `proposed.diff`*: one more start before the first seal, and the page names the cause.
2. **One damaged line blanks the control of the whole run**, not only of its draw. `import_practice.py:365-367`. Put a line ending in `#TORN-TAIL-CLOSED` into either control file; the seal writer itself leaves such a line after a power cut. *Corrected*: that line is skipped, and its draw reads "not recorded".
3. **Two real protections have no test.** Removing the check for a cut intake (`random_control.py:83`), or catching only the time limit instead of every fault (`run_practice_loop.py:559`), leaves all 22 tests green. *Corrected*: tests added, and both faults are now caught.
4. **A control that always hangs delays the run**: 20 seconds x 2 calls x 300 draws = 200 minutes. The advisor's words are "never stops or delays a TFM cycle". It never stops one. Not corrected: it is the builder's Q1, for the advisor or the owner.

## NIT
1. A control file with extremely deep nesting ends the whole import (`RecursionError`), `import_practice.py:406`. *Corrected* (one word).
2. One draw whose count differs from TFM's blanks all three sizes, `import_practice.py:379`. I found no road to it in a practice run.
3. After a cut intake the log says "a control is never made afterwards" even when that draw's control is already sealed, `random_control.py:84`. The sealed one stays.
4. The legend reads "small grey dot below = miss (orange)", `app.js:216-218`.

## The eight questions
1. **Touch TFM: no.** All writes, locks and notices of the control lie in its own folder. I killed it before, right behind and with a cut file at write and lock points, with and without a restart of the runner: 67 cases at points 1 to 14 of 25 and 28 at points 15, 16, 18, 19 and 24. Every loop finished, and TFM's files and pools were the same as without it (times, sums and ids masked). In the 67 my comparison of the steps' environment was spoiled by key order; it was mended, and the 28 are equal there too. Points 17, 20-23 and 25 (locks of the second draw) were not cut. A killed control's lock is freed by the system.
2. **Seed.** Two starts at once make one seed. An empty, cut or foreign seed is refused and left as it is. A copied workspace is refused. A second run on the same stream has another marker, so another experiment (read, not played). Failed start: GAP 1.
3. **After the reveal: no road found.** Known draw and cut intake: refused. Corrected list: nothing new, same numbers. Abstained size or draw: no control (the package's 18 cases). The clock is not used for the refusal. The numbers follow from the master seed, so a repeat gives the same ones.
4. **Uniform: yes.** 60,000 made-up draws; chi-square with 999 degrees of freedom: 996 (20), 1012 (100), 996 (300). Lengths equal TFM's counts and the pools are nested. Equal counts give the same pool twice; a 100 with fewer numbers than the 20 gives a 100 that lies inside the 20.
5. **Page.** Same draws in every case tried: doubled, missing, reversed, corrected later, pending, no controls. Abstained and unsealed draws count as played, a pending one does not. In 41 of 44 spoiled or rearranged control files TFM's own figures were unchanged; the other three are NIT 1. A run of 12-25 was not opened; "without controls" was tried on made-up files.
6. **Cost.** About 0.53 s for each call; grading rises to 0.6 s more at draw 300. **About 7 minutes for 300 draws** (600 starts of 0.53 s, 8 s of sealing, 89 s of grading). Proposal only: grade the previous draw inside the next seal call, after the seal, with one last grade at the end. It saves about 2.6 minutes; the grade file would lag one draw.
7. **Three points.** Headless Firefox, made-up cache: with the address the page scrolls to the practice part (677 pixels, its top at 0), without it it stays at the top. Hits stand out at 300 draws; 14 draws only by the page's test. The older chart's drawing code is not touched (read).
8. **Five planted faults: 3 caught.** Caught: seed without the session; control's rate shown as TFM's; sealed again at a restart. Missed: the two of GAP 3.

## What TFM can do now
What the READY says: seal and grade really random pools beside its own in a practice run, and show the three side by side. With `proposed.diff`, a failed first start gets a second try and a damaged line costs one draw.

## Run and not run
- On the package: `test_practice_random_control.py` 22, `test_console_random_control.py` 5, `test_console_o2_practice.py` 21 passed.
- With `proposed.diff`: 23, 6 and 21 passed; `test_practice_loop_item54.py` 74 passed in three parts (the second part met my 500 s limit after 19; the other 10 passed alone); `test_practice_streams.py` 33 passed. These last two were **not** run on the package alone.
- Highest memory 0.63 GB. Fixed paths: none of `/home/michael/distributed_prng_analysis` in these files; workspaces lie under `tmp_path` or `mkdtemp` (`test_practice_streams.py:59`, `test_console_o2_practice.py:45`).
- Not run: training, real Steps 3, 5 and 6, a GPU job, items 45 and 47, the other files the READY lists.

## Limits, and what turns it on
A cut was a killed process, not a power loss. "On" waits for Beta's read and the owner's landing; the next practice run set up after that has it. Nothing here measures hit rate: TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
