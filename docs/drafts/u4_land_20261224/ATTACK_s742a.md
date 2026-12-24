## Prior record

Base: b7c5e9374 (`git rev-parse --short=7 HEAD` = `b7c5e93`, checked first). The package was built at `53e23ae`; it applies cleanly here.

Searches at this HEAD, over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`,
`docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`:

| Command | Files |
|---|---|
| `git grep -lE "daily3_scraper\|scraper_6p2\|6-P2"` | 24 (counted only) |
| `git grep -lE "never rechecked"` | 2: Beta's review, the U2 round 3 request |
| `git grep -lE "words_now\|recorded_keys"` | 2: Beta's review and its request |
| `git grep -l "X-U4-SCRAPER"` | 3: `LEDGER.md`, the request, the review |
| `git grep -lE "N-config-ignored"`; `git grep -lE "s739a\|s742a"` | none |
| `grep -nE "B209\|B139" docs/TODO_CONSOLIDATED.md` | B209 is row `:490`, still to be done |

Read in the inputs: all of `fix/` (long outputs in part), Beta's review, `rev9/RULES_u2_r3.txt` in part, `attack3/faults_*`. The rest of `attack3/`, `fix2/` and `rev9/` was not read.

| Item | Label |
|---|---|
| Rule 1; Beta's Q1 and Q2; B209 before U4 | ALREADY RECORDED |
| Limits 6, 7, 8, 16, 20, 21, 25, 26 as such | ALREADY RECORDED (`READY_U4_r5.md`) |
| B1, G1, N2, N3 | NEW |
| G2, G3, N1 | corrections of limits 16, 21, 25: NEW |
| CHANGES A RULING | nothing |

Not searched: VM101, SER8, the private repository, the live ruling file, git objects off main, the full 10b brief.

# Attack s742a on the fix of U4 (r5, s739a)

**BREAK 1, GAP 3, NIT 4.** The fix does what Beta asked for. One narrow way to compare a stored draw is left: a release that lands while a
dry run is fetching. It was there before the fix. The change can land after B209; I recommend four sentences for the READY first.
Nothing here measures hit rate.

Input check: `sha256sum -c --quiet SHA256SUMS_lead`, rc 0, nothing printed. `package_s722a.diff` plus `delta_since_s722a.diff` gives
exactly the tree of `package_s739a.diff`.

## Findings

### B1, BREAK: a release during a dry run (before the fix: yes, the same)

A run reads the released version once, at its start (`daily3_scraper.py`, `locked()`), and uses that list to the end. A release takes the
stage lock (`scripts/stage_release.py:315, 537`), not the scraper's run lock, and a dry run is allowed while a candidate waits. So a release can
land between the two.

Run (`paths_new.txt`, P3): four draws with a dry-run record, staged; the release lands at the dry run's first request. **Four draws that
were stored by then were compared, their four records opened, and all four got new lines.** rc 0, nothing said. The next run compared none.

- Reach: only a dry run, only the dry run's private records. No stored value, no hand-over, no candidate changed.
- `--stage` stops with 3 while a candidate waits, so this path is closed there. I did not try a second program that stages and releases
  during a `--stage` fetch.
- I class it BREAK because the order defines that as a rule of the owner's broken, with a run that shows it. It can also be read the other
  way: the draw was not stored when the run began.
- READY sentences it makes untrue: "a stored draw is compared with no site, and its record is neither read nor changed" (Result), limit 7
  ("The record stays as it was at the release") and limit 8.
- Smallest action: state it as a limit. Reading the pointer again before `source_notices` would narrow the window, not close it.

### G1, GAP: no test holds rule 1 for a dry run (before the fix: no such rule in the code)

With the filter active only in `--stage` runs, all 146 tests stay green (A01, `faults_mine.txt`). The code is right today (P2). The new
test runs only `--stage`. Smallest action: run its nine cases in both modes.

### G2, GAP: limit 16 leaves out the case that can no longer be repaired (new with the fix)

If a run dies after the hand-over and before its step record, no `--stage` run can name the records before the release (all stop with 3), and
after the release none does. Run P10: **0 of 4 records are named by any step record; before the fix 4 of 4**, because the next run
compared the draws. This follows from rule 1 and I would not change the code. But the limit's "unless a later run reads a page that covers the
draw before the draw is released" cannot happen in this case.

### G3, GAP: limit 21 does not say that a passed slot stays blocked (before the fix: yes, the same)

A slot passed as never drawn is never stored. If its record has a list as `source`, every run that covers it ends with 4 and hands
nothing over: four daily runs gave 4, 4, 4, 4 and no hand-over (`limits_new.txt`). For a draw still being decided it is as bad until
someone repairs the file; for a passed slot no release ever ends it. It takes a hand edit or another program.

### NITs

- **N1, limit 25 is out of date.** It says 13 faults are seen by no test. Two of them are caught since r5: L10 (its old text is gone; the same
  fault in the new line is caught) and L11. **11 are left:** L01 to L04, L07, L08, L12 to L15, L19. Before the fix: 13 and L09.
- **N2, three more faults stay green:** a stored draw compared by value with the result only printed (A06); a stored draw's record
  opened and read (A07); a row that one of lotterycorner's two pages shows called "no row" (A09). The code is right in all three.
- **N3, one test goes red by chance** (before the fix: yes; the test is unchanged). `test_marker_is_only_in_the_staging_files` looks for the text `987` in
  files that hold random ids and digests. On the unchanged package: 7 red in 1,800 runs, about 1 in 260 (`flaky.txt`). A proof run can go red
  for no reason. It also made one of my fault runs look caught; two reruns were green.
- **N4, the READY's pointers.** Row B209 is now at `docs/TODO_CONSOLIDATED.md:490`, not `:485`, and the base is no longer main.

## The seven points

**1. The six points of `DELTA_FOR_ATTACK.md`**

| Point | Result |
|---|---|
| Another path to a stored draw | One: B1. The other paths are in the next table |
| Staged, not released | The right side of the line: rule 1 speaks of stored draws, and such a draw is not in the released version |
| A passed slot shown again | Still gets its line, on all four sites; see G3 |
| The new test's spies | My own checks (the pointer at that moment, every file opened, the bytes) agree with them in `--stage` runs. They miss A01, A06 and A07 |
| Owed notices; records of draws being decided | Unchanged (point 3) |
| The limits | Point 6 |

**2. Ways to a stored draw** (`paths_new.txt`; the same script before the fix is `paths_old.txt`)

| Case | Stored draws compared, after the fix |
|---|---|
| Anchor is a midday with a record; the evening of its date is new | 0; the evening is handed over and gets its own record |
| Released between two runs, dry and `--stage`; the anchor's row differs | 0 |
| **Release while a dry run fetches** | **4 (B1)** |
| Release while a dry run waits for the run lock, also beside a `--stage` run | 0 |
| Release while a notice is owed | 0; all four notices are written later |
| Pointer missing or torn, version file changed | rc 2 before any request; records unchanged |
| Release record damaged (three ways) | 0; U4 does not read it |
| Stored draw's record is a link, a folder, unreadable or binary | 0, rc 0, two draws handed over (before: a link, a folder or an unreadable record gave rc 5) |

If someone puts the pointer back to an older version, the draws are no longer stored and are decided again, as before.

**3. Did anything stop working? No.** 150 made-up histories, 1,203 runs (768 `--stage`, 435 dry), the same in both trees: exit codes, screen
text, hand-overs, notices, reports, marks and known lines are all equal. The time stamp in each notice line is left out, because the notice
writer uses the real clock. The only differences are the stored draws' records and their names in the step records. Stored draws' records
changed by a run: 2,074 before, **0 after**. Records of draws not stored: 2,696 changes in both, byte for byte the same (`diff_result.txt`).
The histories gave exit codes 0, 3 and 5; codes 2 and 4 were tried in the single cases above. The author's `limits_s739a.py` and
`probe_s739a.py` give the same output here.

**4. Is what was removed unused? Yes.** `stored_value` is nowhere in the scraper's code; its one other hit in the tree is a Step 1 test's
name. `words_now` has one caller. "agrees" and "differs" still come from U2 for draws being decided. No reader needs the two removed answers.

**5. The tests.** 146 of 146 pass at `b7c5e93` (peak 68 MB). On the code before the fix the new rule-1 test is red in all nine cases and nothing
else is red. The old package passes 145 of 145. My 11 faults: 7 caught, 4 not (A01, A06, A07, A09).

**6. The READY, limit by limit**

| Limit | Verdict |
|---|---|
| 6 | Right. All three causes of a false "no row" were run, two by the author's script and one by mine, with the draw shown and not shown |
| 7 | Right for `--stage`; its second sentence is untrue in B1 |
| 8 | Right, except in B1 |
| 16 | Incomplete: G2 |
| 20 | Right, also `scraper_config.py:120`. Passed slots belong to "not stored" too |
| 21 | Right, but incomplete: G3 |
| 25 | Out of date: N1 |
| 26 | Right: the whole list ends at this mutant with exit 1, after 46 |

**7. Limit 26, the repair is right.** `mutant_list_repair.diff` adds the one `/`. It applies to the tree with the package. The mutant is then killed by
`test_staging_is_ignored`. With it, each of the 173 mutants finds its text exactly once; without it, only this one does not
(`mutant_texts.txt`). I ran 8 mutants with the repair, all killed, not the whole list again.

## Recommended sentences for the READY

- Limit 7: "A release that lands while a dry run is fetching is not seen by that run: it still compares those draws and adds lines to the dry run's own records."
- Limit 16: "After a hand-over there is no such run: the sha256 stays missing."
- Limit 21: "For a slot passed as never drawn this does not end by itself."
- Limit 25: 11 faults, without L10 and L11.

## Outside the change, not counted

If one site shows two different values for a stored draw on two of its own pages, U2 (on main) fails both pages for that run (P9). The site is
compared with itself, not with the stored value.

## How I worked

- Before running the test file I searched it for `/home/michael/distributed_prng_analysis` (no hit) and for dataset, pointer, ledger and seal
  names: every such path lies under its made-up temporary root. It may run.
- One test process at a time, in the foreground, none near 3 GB. No memory stop. No read or command was refused. No network, commit, push, branch or stash.
- The test file itself runs `git init` in its temporary folder. I ran no `git remote`, `config` or `clone`.
- My first run of `paths_s742a.py` stopped on a mistake in my script (it left out `--stage`); corrected and run again.
- Scratch folder: `/dev/shm/s742a_KItX`, removed. A small list file in `/tmp` is removed too.

| File | What it is |
|---|---|
| `paths_s742a.py`, `paths_new.txt`, `paths_old.txt` | ways to a stored draw |
| `diff_s742a.py`, `compare_s742a.py`, `diff_result.txt` | the 150 histories, before and after |
| `faults_s742a.py`, `faults_mine.txt`, `faults_l025a_rerun.txt`, `faults_L02_L19.txt` | planted faults |
| `limits_s742a.py`, `limits_new.txt`, `limits_old.txt` | the limits |
| `tests_run.txt`, `flaky_s742a.py`, `flaky.txt` | the test file |
| `mutant_list_repair.diff`, `mutant_list_as_shipped.txt`, `mutant_repair_run.txt`, `mutant_texts.txt` | limit 26 |
