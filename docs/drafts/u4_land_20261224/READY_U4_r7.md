## Prior record

> **r7 (s774a, 2026-12-24): the landing set refitted on the new main `1965846`.** Text only. `package_u4_land.diff` is byte for byte
> r6's (sha256 `1309d23b…f286ca`) and applies on `1965846`; the ten files it writes have the same sha256 as on `7495239`. Since `7495239`,
> B209 and eight other commits landed (`git log --oneline 7495239..1965846`: nine commits). Of the files U4 imports, two changed:
> `utils/owner_notice.py` (B209) and `scripts/stage_release.py` (M1 item 6). Every call U4 makes keeps its meaning (section "Base").
> Limit 27 now says how it was decided (advisor 2026-12-24 8:26 AM); limit 1 says that B209 left the lock wait as it was; limit 30 is new
> (U4's look for a running image and a caller that holds the stage lock). The fetch transport is on main now (`c33d31d`), not wired to U4:
> the Result and NOT BUILT A.1 say so. Every change of this text, old and new, is in `CHANGES_r7.md`. **No test was run for r7.**
> r7 searched at `1965846`, scope the file catalog, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, the to-do list, `BACKLOG`,
> `LEADS` and `docs/exchange`: `git grep -lE "s774a|s747a|u4_land_20261224|READY_U4_r"` two files (Beta's review and its request,
> both about `READY_U4_r4.md`); `git grep -lE "X-U4-SCRAPER"` three files (`LEDGER.md`, the request, the review); `git grep -nE "8:26 AM"`
> nothing; `git grep -lE "image_look|ImageWait|item 6, part 3|RealStager"` (with `docs/drafts`) nothing; row B209
> (`docs/TODO_CONSOLIDATED.md:508`) read: DONE this commit, `1965846`. B209 landed, the transport landed, the notice lock without a time
> limit (limit 1, owner point 11): **ALREADY RECORDED** (row B209; row C25's note at `c33d31d`; this READY). Limit 27's disposition and
> limit 30: **NEW** (the advisor's ruling of 8:26 AM and the question in the build brief of M1 item 6, third piece, l071a, are not on main).
> **CHANGES A RULING**: nothing. r7 did not search: VM101's other folders, SER8, the Kamrui, the private repository, the live ruling file,
> git objects off main.
>
> **r6 (s747a, 2026-12-24): the record corrected after the attack s742a, and the landing set.** Text only, and one character in
> the mutant list. Limits 7, 8, 16, 21 and 25 and the Result are corrected in the attacker's own sense (`ATTACK_s742a.md`); limit 26 now
> says the repair is in the package; limits 27 (the attack's BREAK B1), 28 (its GAP G1) and 29 (its NIT N3, a test that goes red
> by chance) are new. The package is now `package_u4_land.diff`: `package_s739a.diff` with `attack/mutant_list_repair.diff` folded in,
> one line different (the mutant `N-config-ignored` reads `!/configs/scraper_6p2.json`). No line of the scraper and no test changes.
> Every change of this text, old and new, is in `CHANGES_r6.md`. No test was run for r6: a proof may be running on this machine.
> r6 searched at `7495239`, over the file catalog, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, the to-do list, `BACKLOG`,
> `LEADS` and `docs/exchange`: `git grep -lE "s742a|s739a|N-config-ignored"` nothing; `git grep -l "X-U4-SCRAPER"` 3 files (`LEDGER.md`
> row 190, the request, the review); `docs/TODO_CONSOLIDATED.md:490` (row B209) read: OPEN. The attack's B1, G1, G2, G3, N1 to N4:
> **ALREADY RECORDED** (`ATTACK_s742a.md`), stated here as limits. **CHANGES A RULING**: nothing. r6 did not search: VM101's other
> folders, SER8, the Kamrui, the private repository, the live ruling file, git objects off main.
>
> **r5 (s739a, 2026-12-24): the fix that answers Beta's R1, question Q1.** Beta's one LIVE objection: U4 still compared stored draws
> with the sites, against the owner's source rule 1 of 2026-12-21. That comparison is out. The package is now `package_s739a.diff`; it
> replaces `package_s722a.diff`. Every changed line of this text is in `CHANGES_r5.md`, the changed code in `delta_since_s722a.diff`.
> The notes of r4 and r3 below are records of those rounds. Proof and scratch folders of r5: none left (they were
> `/tmp/s739a_UZWU` and `/dev/shm/s739a_t`).
>
> **r4 (s737a, 2026-12-23): refitted to main at `53e23ae`.** M1 item 10 put both of U4's ignore lines on main (`53e23ae`: `data/dataset_staging/` and `!/configs/scraper_6p2.json`), so the second diff,
> `hand_landed_s722a.diff`, is taken out: it no longer applies and is not needed. The package is `package_s722a.diff` alone, byte for
> byte s722a's. Its tests were run on this base: 145 of 145. Every changed line is in `CHANGES_r4.md`. Proof and scratch folders
> of r4: none left (they were `/tmp/s737a_*`).
>
> **r3 (s732a, 2026-12-23): text correction only.** This is s722a's READY with the sentences that the attack l025a
> (`ATTACK_l025a.md`) showed to be untrue corrected, and its findings added as stated limits, under the advisor's ruling of
> 2026-12-23 10:06 PM (no third round). Every change is listed old and new in `CHANGES_r3.md`. The package and the
> hand-landed diff are byte for byte s722a's. No test was run for r3. Proof and scratch folders of r3: none.

Base: 1965846e4886f8b75b5f44b0763b8305bd457f61 (r7, `git rev-parse --short=7 HEAD` = `1965846`, checked first). `package_u4_land.diff`
applies there (`git apply --check`, a `git archive` tree), and the ten files it writes have the sha256 they had on `7495239`
(`landing_table.txt`). From `7495239` to `1965846` two files U4 imports changed (`git diff --name-only`):
- `utils/owner_notice.py` (B209). U4 calls `append_owner_notice(path, notice)` (`daily3_scraper.py:274`, `utils/scraper_guards.py:162, 506`),
  `build_notice(code, written_by=..., **fields)` (`daily3_scraper.py:274, 320`, `utils/scraper_guards.py:162, 506`) and its tests
  `read_owner_notices(path)` (`tests/test_scraper_u4.py:257`), and reads `OWNER_NOTICES_NAME`, `RETIRED_CODES`, `NoticeValidationError` and
  `NoticeWriteError`. Names, arguments and return values are unchanged (`append_owner_notice` still gives True for written, False for
  already there). What changed: a memory or stack error inside `append_owner_notice` or `read_owner_notices` now comes out as
  `NoticeWriteError` (`NOTICE_WRITE_FAILED`, `utils/owner_notice.py:342-343`) and no longer as the raw `MemoryError` or `RecursionError`; a
  read gives no partial list. U4 catches all four in each place (`daily3_scraper.py:276`, `utils/scraper_guards.py:164, 509`) and treats
  them the same: the notice is not written and is kept or retried. So the meaning for U4 is the same. `build_notice` and the four names
  are not in B209's diff. B209 also took `child_journal` from the fields `notice_for_output` keeps; U4 does not call `notice_for_output`.
- `scripts/stage_release.py` (M1 item 6). U4 imports only `stream_paths(root)` (`daily3_scraper.py:138`). Its body and the names it uses
  are the same bytes at both bases; its keys are unchanged.
`pool_contract.py`, `utils/draw_source_decide.py`, `utils/staged_label.py` and `miner/dataset_authority.py` did not change. `.gitignore`
got three lines for M1 item 20; U4's two lines are still there once each (`data/dataset_staging/` at line 199, `!/configs/scraper_6p2.json`
at line 203). r6 was at 74952394c6bab7cb41b2b538484d4bd4f6da1906.
r6 (on `7495239`): Since r5's base `53e23ae` no file of the package, no file it imports
(`pool_contract.py`, everything under `utils/`) and not `.gitignore` has changed (`git diff --stat 53e23ae 7495239` on those paths prints
nothing); from the attack's base `b7c5e93` to `7495239` only three files under `docs/exchange/` changed. r5 was built at
53e23ae6ef0d7b1228d9c65637e6bc8055102b7e; s722a built and fixed at ea7e1b2747ce2eff98e9a336b73ea8d9e6a7b38c.
Proof and scratch folders of r7: `/tmp/s774a_tree.fDmQ` (one `git archive` tree: the apply check, the sha256 and the greps), `/tmp/s774a_todo.1wgC` (the to-do script tried on a copy) and two copies of `scripts/stage_release.py` (`/tmp/s774a_sr_7495239.py`, `/tmp/s774a_sr_HEAD.py`), all removed at the end of s774a.
Proof and scratch folders of r6: `/tmp/s747a_cVoy` (one `git archive` tree for the apply check), removed. Of r5 and before: none left. They were `/tmp/s722a_2bI5` and `/dev/shm/s722a` and are removed.

Searches, all at the build base `ea7e1b2`:

| Command | Scope | Found |
|---|---|---|
| `git grep -ilE "daily3_scraper\|scraper_6p2\|6-P2"` | file catalog, `TB_RULING_*` (requests included), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, to-do list, `BACKLOG`, `LEADS`, `docs/exchange` | 22 files, counted only |
| `git grep -nE "\bB139\b\|\bU4\b"` | `docs/TODO_CONSOLIDATED.md` | first 8 hits, cut short: the scraper is not built (B78), B139 open |
| `git grep -lE "notices_owed\|scraper_errors\|OWED_NOTICE"` | whole tree | nothing |
| `git grep -l open_fetch_run`; `git ls-tree` for `fetch_transport` | whole tree | one review request; the transport module is not in the base |
| `grep` for a lock wait time | REV9 with its rules files, and the 10b files | no limit for the notice file's lock |
| REV9 3.3, 3.6; the 10b `CHANGES` row on 3.3; the attack s720a; READY and delta note of s718a | `~/s722a_inputs` | read for the points below |

- The 2 BREAKs, 8 GAPs and 2 NITs of s720a, and N4: **ALREADY RECORDED** (`ATTACK_s720a.md`).
- The false "no row" line, the damaged mark files, and the owed `RECORD_WRITTEN` line (limits 6, 9 and 10): **NEW**.
- **CHANGES A RULING**: nothing.
- r5, at `53e23ae`, over the file catalog, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, to-do list, `BACKLOG`, `LEADS` and
  `docs/exchange`: `git grep -lE "daily3_scraper|scraper_6p2|6-P2"` 22 files (counted only); `"never rechecked"` 1 file, the U2 round 3
  request (Beta names the same); `"words_now|recorded_keys"` and `"X-U4-SCRAPER"` nothing. `docs/TODO_CONSOLIDATED.md:485` (row B209) read in part. In
  the inputs: Beta's review whole; the rules in `rev9/RULES_u2_r3.txt`.
- r5: Q1 and Q2, rule 1, and B209's place before U4: **ALREADY RECORDED** (Beta's review; the ruling of 2026-12-21; to-do row
  B209). **NEW**: one mutant of the package no longer finds its text on main (limit 26). **CHANGES A RULING**: nothing; the change carries rule 1 out.
- r5 did not search: VM101, SER8, the private repository, the live ruling file, the full 10b brief, git objects off main.
- r3: the BREAK A1, the GAPs G1 to G8 and the NITs N1 to N4 of l025a: **ALREADY RECORDED** (`ATTACK_l025a.md`). They are
  stated here as limits, in words only (advisor, 2026-12-23 10:06 PM).

Not searched: VM101, SER8, the private repository, the live ruling file, the full 10b brief (not in the inputs), git
objects off main, session transcripts.

## Result

Beta's Q1 is fixed: a stored draw is compared with no site, and its record is neither read nor changed, **except in one case**: a
release that lands while a dry run is fetching. That dry run still compares the draws just released and adds lines to their records in
its own private dry-run folder (limit 27; attack s742a B1; it was so before the fix). In six made-up cases the
code before the fix compared stored draws 24 times; now 0 times (`probe_before.txt`, `probe_after.txt`). B1 is closed. B2 (lines in
a released draw's record) is withdrawn, because rule 1 forbids it. All 13 faults that no test saw turn a test red. What is not
fixed is in "Stated limits".

U4 is still built **in part**. It is complete for made-up pages and cannot fetch or stage anything real: the fetch transport
is on main since `c33d31d` (`utils/scraper_fetch_transport.py`) but U4 is not wired to it, U3's writer is not on main, and the page
addresses, layouts and limits are not decided. As shipped, a dry run fetches nothing and `--stage` is refused before any request.
The opening text of `daily3_scraper.py` (line 16) still says the transport is not on main; no code line changes in this order.

**Row B209 landed before U4** (Beta's reminder): `1965846`, row B209 (`docs/TODO_CONSOLIDATED.md:508` at `1965846`) reads DONE. The
notice writer now turns memory and stack errors into its one fixed failure. U4 calls that writer; B209 is not in this package. What it
changes for U4's calls is in "Base": nothing in their meaning.

Beta reviewed `package_s722a.diff` on 2026-12-24: one LIVE objection (Q1), Q2 a suggestion, Q3 and Q4 no objection. The change of r5
was attacked by s742a (`ATTACK_s742a.md`): "BREAK 1, GAP 3, NIT 4"; "The fix does what Beta asked for." What it found is in "Stated
limits" (7, 8, 16, 21, 25 corrected; 27 to 29 new). Beta has not seen the change of r5. The round before was attacked by l025a: "BREAK 1,
GAP 8, NIT 4"; what it found is in "Stated limits" (20 to 25). Nothing here measures hit rate.

## Files

`package_u4_land.diff` (10 files). It is the only diff to apply. It is `package_s739a.diff` with one line changed: line 1031 of the diff,
the mutant `N-config-ignored` in `tests/scraper_u4_mutants.py`, now looks for `!/configs/scraper_6p2.json` (attack s742a,
`mutant_list_repair.diff`; limit 26). The diff's `index` line for that new file still names the blob of s739a's text (`11c8ae9`);
`git apply` does not check it for a new file, and the file it writes has blob `86a43dd`. `package_s739a.diff` is kept as a record only. M1 item 10 put both of U4's ignore lines on main (`53e23ae`: `data/dataset_staging/` and `!/configs/scraper_6p2.json`);
`TestTree.test_staging_is_ignored` passes with them. The old second diff, `hand_landed_s722a.diff`, is kept as a record only.

| File | Work |
|---|---|
| `daily3_scraper.py` | rewritten in place: dry run (default), `--stage`, `--compare`, `--withhold`; `--json` and `--recent` refused |
| `utils/scraper_config.py`, `scraper_sources.py`, `scraper_guards.py`, `scraper_evidence.py` | settings; page plan and parsers (made-up layouts); checks before a request; what a run writes down |
| `configs/scraper_6p2.json` | the settings; undecided values are `null` |
| `docs/scraper_6p2/*.txt` | unit and timer text, not installed; the timer has no valid time on purpose |
| `tests/test_scraper_u4.py`, `tests/scraper_u4_mutants.py` | 146 tests; 173 mutants |

## What was fixed

| Point | Now |
|---|---|
| **B1 (G4)** | After a changed floor log is found, a run that stops still leaves its report. This covers a window closed inside the intake, a raw page that cannot be stored, a guard that stops the run, and a mark file that cannot be saved again after the notice. Not "for any reason": a killed run, and a disk that refuses the report, leave none (limit 11; l025a N1) |
| **Beta Q1** | Draws that are stored when the run begins are left out before the old records are compared (`daily3_scraper.py:387-388`, the same lines with `package_u4_land.diff`; limit 27). Files stay; owed notices are still retried; a draw that is not stored is handled as before |
| **B2 (G7)** | Withdrawn by Q1. A record gets lines only while its draw is not stored, except in a dry run that was fetching when the release landed (limit 27) |
| **13 faults** | All 13 have a test. B01 (a dry run never tries owed notices again): the program was right, a test now holds it |
| **P2** | An owed notice that can never be written is skipped and logged as `OWED_NOTICE_NOT_VALID` with its place in the list. The run goes on and ends with 5. The old list is kept as `notices_owed.json.damaged`, with the exceptions in limit 22. A bad entry that Python counts as equal to a good one (`period` `true` beside `1`) is dropped without an error line; the exit code and the copy are right (l025a N3). A `RecursionError` in the check drops the entry, while the sender treats the same error as "try again"; l025a could cause it only by force (l025a N4) |
| **N4** | A malformed log entry from the transport becomes one line without its values. The run ends with its report and step record |

## Proof

One test process at a time, each under 4 GB. r5: `test_output_u4.txt`, `mutants_s739a.txt`, `probe_*.txt`, `limits_*.txt`, `faults_s739a.txt`.
The rows of r4 and s722a are about `package_s722a.diff`.

| Check | Result |
|---|---|
| **r7:** `package_u4_land.diff` at `1965846`, `git archive` tree | `git apply --check` clean; applied, the ten files have the sha256 and line counts they had on `7495239`; `.gitignore` holds `!/configs/scraper_6p2.json` once (line 203). **No test run in r7** |
| **r6:** `package_u4_land.diff` at `7495239`, `git archive` tree | `git apply --check` clean; applied, the mutant line reads `!/configs/scraper_6p2.json\n` and `.gitignore` holds that text once (line 200). **No test run in r6** |
| **attack s742a:** tests at `b7c5e93`, `package_s739a.diff` | 146 of 146 pass, peak 68 MB; old package 145 of 145; the new rule-1 test red in all 9 cases on the code before the fix (`tests_run.txt`) |
| **attack s742a:** the repaired mutant line | each of the 173 mutants finds its text exactly once (`mutant_texts.txt`); 8 mutants run with the repair, 8 killed, `N-config-ignored` by `test_staging_is_ignored` (`mutant_repair_run.txt`). The whole list was not run again |
| **r5:** tests at `53e23ae`, fresh tree, `package_s739a.diff` alone | 146 of 146 pass; peak 68 MB |
| **r5:** `package_s722a.diff` on the same base, before any change | 145 of 145 pass |
| **r5:** the new tests on the code before the fix | `test_a_stored_draw_is_never_rechecked` red in all 9 cases; the two tests for draws that are not stored pass there too, so that behaviour is unchanged |
| **r5:** the package's mutants | 172 of 173 run, 172 killed. Not run: `N-config-ignored` (limit 26) |
| **r5:** six more faults (`faults_s739a.py`) | 6 of 6 caught, l025a's L09 among them. `shown` was not caught at first; I added a test for it, and it is also the mutant `R-Q1-row` |
| Tests at `53e23ae`, fresh tree, `package_s722a.diff` alone (s737a) | 145 of 145 pass (`test_output_u4.txt` in the folder of r4) |
| Tests at `ea7e1b2`, fresh tree, with the two ignore lines of that round (s722a) | 145 of 145 pass |
| The 21 new tests on the s718a code | 9 red, among them those for both BREAKs, P2 and N4. The other 12 pass there: the code was right and only the test was missing |
| The package's mutants | 172 of 172 killed. The full run killed 171; `R-owed-d` lived, I added one test, and it is killed in a rerun. The other 171 were not run again after that |
| The 22 faults of s720a | 22 of 22 killed. The texts of B17 and B21 were fitted to changed lines |
| The faults of s715a | 35 killed; A09 survives and changes nothing, as recorded |
| The probes of s720a | q04 (B1), q07 (B2), q03 (P2) and q10 (N4) now show the fixed behaviour |
| `safety_shipped.py` | 128 runs: no connection, no process, no file written or changed. Six runs read this machine's own name, as before |

**Not run in r5:** `safety_shipped.py`, the other probes and faults of the attackers, the neighbouring suites. **Not run before:** the seven neighbouring suites of s707a (this round changes only files that U4's own tests use), and the older probes
of s715a.

## Stated limits

From the attack s720a:

1. **P4, the notice file's lock:** while another program holds it, a run with a notice due waits without end and logs nothing (q09: after 4 seconds
   nothing was staged and no error line written). When no notice is due, the run finishes while the lock is held: rc 0, 4 draws
   staged (l025a r08; l025a N2). The brief texts name no wait limit, so none was invented; owner point 11 below.
   **r7:** U4's notice-file lock still has no time limit, as stated in the request to Beta; B209 left it unchanged (the writer waits
   with a plain `fcntl.flock(lock_fd, fcntl.LOCK_EX)`, `utils/owner_notice.py:1535` at `1965846`).
2. **P1, the fetch window (G2):** if ledger and receipts are both lost, there is no grade line, and no `--stage` run passed
   its file checks between the first seal and the loss, the window opens although the marks exist (q02: 5 requests).
   It also opens if the marks are lost too. U4 does not look at the release record or the loop's cycle records.
3. **P3, the approval (G6):** if the mark file is lost or damaged between a failed run and the next good one, the approval's
   sha256 is in no file and the owner's entry is reported as `HANDLED_ENTRY_NOT_VALID`, `NO_OPEN_FINDING` (q06).
4. **T1:** if a site changes its row while a notice is owed, the notice tells only the latest state; the private record keeps both (q03).
5. **T2:** every run adds one error line per owed notice, and nothing limits the file (8, 12, 16 lines after runs 2, 3, 4).

New in this round (`limits_s722a.py`, except 7, which is read from the code):

6. **A false "no row" line before the release:** when the lotterycorner page of one session fails and the page of the other session is
   read, the record of a draw still being decided says "no row" for that site, because U2 judges by date only. The same happens
   when the official page begins with the evening of the draw's day, or when a backup's page shows only later rows (l025a G4).
   U2 is not changed here. When no page shows the draw at all, U4 judges instead: it checks the session itself, and whether the
   page reaches back to the draw only for a page whose settings have no first date, that is the official page (limit 20).
7. **After the release (G7),** a changed row is not looked at and not written down: rule 1. The record stays as it was at the release,
   except in the case of limit 27. Each run lists the record folder's file names and opens no record of a draw that was stored when the
   run began. A release that lands while a dry run is fetching is not seen by that run: it still compares those draws and adds lines to the
   dry run's own records (attack s742a B1).
8. **A site that first differs after the release** starts no record and no notice; neither U2 nor U4 compares stored draws. The one
   exception is a dry run that was already fetching when the release landed (limit 27).
9. **Damaged mark files** (corrected by l025a G2): a waiting notice in a `--stage` mark file stops every `--stage` run with 4 if the
   writer's call cannot take it, and a changed floor log is then not told; if the writer only refuses it, runs go on and end with 5.
   A damaged `after_stage.json` ends with 2, 4 or 5, or is taken as empty. Dry runs use their own marks.
10. **An owed `RECORD_WRITTEN` line** whose first notice is gone from the notice file is tried in every run and not accepted until a new
    first notice for that draw is written; after the release none comes (exit code 5 each time until then; corrected by l025a G3).
11. **A killed run (G4)** leaves no report about a changed floor log; the next run still names the change. If the disk refuses the report too, `REPORT_NOT_WRITTEN` is only on the screen.

Corrected sentences from s718a:

12. **G11, lotteryextreme:** it is read only past the 24-hour wait. So a draw older than the official page reaches can wait up to 24 hours if
    **either lotterycorner or lottery.net** fails (q11). The owner's words as 10b quotes them go on: "and for the anchor". That half is **not built**.
13. **G12, the two figures (REV9 3.6):** no run computes them. The time from the first request to the last held or accepted draw,
    and the number of catch-up draws, come from **the scenario 2 dry run**, not from a real catch-up. Only the estimate of how
    many days the real catch-up holds VM101 is about the real one.
14. **G13, links:** if someone makes the staging folder, `runs` or `dry_runs` a link to another place, raw pages are written there. If the
    **staging folder itself** is the link, the private records go there too (q11: 4 of 4). A link at `disagreements` is refused.

Kept from s718a:

15. **G1:** a read that shows some draws closes the older intent also for draws it does not show. REV9 7.1 accepts this.
16. **G8:** if a run dies between the private record and its step record, the sha256 is missing unless a later run reads a page that covers the draw
    before the draw is released. After the release no run names the record again. **After a hand-over there is no such run: the sha256 stays
    missing** (attack s742a G2, run P10: 0 of 4 records named by any step record; before the fix 4 of 4). While a candidate waits, every
    `--stage` run stops with 3 before it names anything, and after the release no run compares the draw (rule 1). So the "unless" above
    cannot happen when the run died after its hand-over. This follows from rule 1; the code is not changed.
17. **N2:** `--compare` prints whatever a report file holds in place of a draw key.
18. **N3:** when U3 refuses, the run ends with 2 but its report says code `OK`, result `REFUSED`.
19. The notice file has mode 0664 here. The landed notice writer sets it; the file holds no value.

From the attack l025a (`ATTACK_l025a.md`; its probe ids in brackets). Not fixed: the advisor ruled no third round (2026-12-23 10:06 PM).

20. **l025a A1, a false "no row" line** (r03): **closed for released draws by Q1**, whose records get no lines any more. It is left for a
    draw that is not stored. For the three backup sites "no row" means only that a page whose dates in the settings include the draw did
    not list it; the page may no longer reach back that far. The code checks the oldest row only for a page whose settings have no
    first date; only the official page may have none (`utils/scraper_config.py:120`). No draw, notice or stage is affected; the record
    is private, and its lines are never changed.
21. **l025a G1, a damaged record** (r05; Beta Q2, a suggestion, not built): **a released draw's damaged record has no effect any more**: rc 0,
    both new draws handed over, run report written, the file's bytes unchanged (a list or an object as `source`, a line that is no
    JSON, a folder in its place). **For a draw that is not stored** a `source` that is a list or an object still ends every run that
    looks at the record with 4, after the requests, with nothing staged and no run report. A folder in its place gives 5, and the draws go
    on. A line that is no JSON is skipped, rc 0. It takes a hand edit or another program (`probe_after.txt`). **For a slot passed as never
    drawn this does not end by itself** (attack s742a G3, `limits_new.txt`): such a slot is never stored, so no release ever ends the
    check, and every run that covers it ends with 4 and hands nothing over; four daily runs gave 4, 4, 4, 4 and no hand-over. For a draw
    still being decided it is as bad until someone repairs the file. It was so before the fix.
22. **l025a G5, the `.damaged` copy** (r06): only the newest damaged list is kept. If it cannot be kept and a good entry is sent in
    the same run, the bad entry is gone without a copy. The code comment there says "it stays, and is skipped again".
23. **l025a G6, the emptied outbox** (r07): if the emptied list of waiting notices in a mark file cannot be saved, the run says
    nothing about it (rc 0, no problem named, no error line); the next run repeats the save. No notice was lost or doubled in
    that run or the two after it.
24. **l025a G7, a report that hides a staged version** (r09): a report with `UNEXPECTED_ERROR` and no `stage_result` does not show
    that nothing was staged; the candidate pointer does. With a changed log, if the run report cannot be written once after the
    hand-over, a version is staged but the report says `UNEXPECTED_ERROR`, failed, with no `stage_result`. Before the delta
    there was no report at all.
25. **l025a G8, faults no test sees:** **11** faults planted by l025a in the lines of round 2 are seen by no test (attack s742a N1,
    `faults_l025a_rerun.txt`, `faults_L02_L19.txt`): L01 to L04, L07, L08, L12 to L15 and L19. Two of l025a's 13 are caught since r5: L10
    (its old text is gone; the same fault in the new line is caught) and L11. L09 is caught since r5 too. L03 (no early report once any file
    of the run is written) undoes half of B1. For L07 and L08 l025a expects no wrong line. **Three more faults of s742a stay green**
    (N2, `faults_mine.txt`): a stored draw compared by value with the result only printed (A06); a stored draw's record opened and read
    (A07); a row that one of lotterycorner's two pages shows called "no row" (A09). The code is right in all three.

New in r5:

26. **One mutant of the package does not run on this base.** `N-config-ignored` looks for `!configs/scraper_6p2.json`; main's line
    is `!/configs/scraper_6p2.json` since `53e23ae`. The mutant tool stops there, so a run of the whole list without names ends early. It was so
    in r4 too. With the text fitted in a scratch tree the fault is caught (`test_staging_is_ignored`). **Repaired in r6:** the one `/` after the
    `!` is in `package_u4_land.diff` (attack s742a, `mutant_list_repair.diff`). With it each of the 173 mutants finds its text exactly once;
    s742a ran 8 mutants with the repair, all killed, not the whole list.

New in r6 (attack s742a):

27. **s742a B1, a release while a dry run fetches** (BREAK; before the fix: yes, the same). A run reads the released version once, at its
    start, and uses that list to the end. A release takes the stage lock (`scripts/stage_release.py:315, 537` at `7495239`; `:506, 728` at `1965846`), not the scraper's run lock,
    and a dry run is allowed while a candidate waits, so a release can land between the two. Run P3 (`paths_new.txt`): four draws with a
    dry-run record, staged; the release lands at the dry run's first request. **Four draws that were stored by then were compared, their four
    records opened, and all four got new lines**; rc 0, nothing said. The next run compared none. Reach: only a dry run, and only the dry
    run's private records; no stored value, no hand-over and no candidate changed. `--stage` stops with 3 while a candidate waits, so this
    path is closed there; a second program that stages and releases during a `--stage` fetch was not tried. The attacker classes it BREAK
    because it breaks the owner's rule 1 with a run that shows it; it can also be read the other way, since the draw was not stored when the
    run began. Reading the pointer again before the pages are compared would narrow the window, not close it. **Stated as a limit,
    advisor 2026-12-24 8:26 AM.**
28. **s742a G1, no test holds rule 1 for a dry run** (before the fix there was no such rule in the code). With the filter active only in
    `--stage` runs, all 146 tests stay green (A01, `faults_mine.txt`). The code is right today (P2); `test_a_stored_draw_is_never_rechecked`
    runs only `--stage`. **No test would notice if the fix worked only in `--stage` runs.** The smallest action the attacker names: run the
    test's nine cases in both modes. Not done here: no line of a test changes in this order.
29. **s742a N3, a test that goes red by chance** (before the fix: yes; the test is unchanged). `test_marker_is_only_in_the_staging_files`
    looks for the text `987` in files that hold random ids and digests. On the unchanged package: 7 red in 1,800 runs, about 1 in 260
    (`flaky.txt`). **How a proof tells a chance red from a real one:** a chance red has an `AssertionError` that starts
    `<re.Match object; span=(…), match='987'> is not false : a hidden text is on` and names `run_report.json` or `outcome_known.jsonl`
    (the forms s742a saw); the `987` sits inside a random id or digest, which is new in every run. Only that `re.Match` form can be
    chance. A message that shows a list of texts (a digest, the version id, a page's sha256 or `MUST-NOT-SHOW`) in place of a `re.Match`
    is a real red. For the `re.Match` form, rerun the file alone once: green means chance, and the proof record keeps both runs; red
    again in this test is treated as real. Two chance reds in a row come about once in some 68,000 runs. A real leak of the marker is the
    same in every run, so it does not turn green on a rerun.

New in r7 (s774a, read in the code at `1965846`):

30. **U4's look for a running image takes the stage lock itself, so a caller that already holds that lock always gets "cannot tell".**
    U4's own test holds this: `test_cannot_tell`, case "lock held" (`tests/test_scraper_u4.py:1277-1285`).
    `ImageWait.look` (`utils/scraper_guards.py:468-485`) opens its own handle on `<root>/predictions/stage_release.lock` and asks for it
    with `fcntl.LOCK_EX | fcntl.LOCK_NB`; a refusal is an `OSError` and the answer is `CANNOT_TELL`. That is the same file as
    `PC.file_lock(stream_paths(root)["lock"])` (`STAGE_LOCK_REL`, `daily3_scraper.py:55`, `scripts/stage_release.py:125`;
    `pool_contract.py:387-389`), and two handles of one file conflict also in one process (`pool_contract.py:394-395`). U4 hands this `look`
    to U3 as `image_look` (`daily3_scraper.py:673`), so a writer that calls it while it holds the stage lock never gets `CLEAR`, and by the
    brief's rule (not `CLEAR`: `WAITS`, nothing written) it would never write a version file. The question is in the
    build brief of M1 item 6, third piece (l071a, section 2, "Q1"). The real `--stage` (M1 item 6, third piece) must bring its own look;
    until then real stages are refused anyway (`STAGER_NOT_LANDED`, `daily3_scraper.py:558-559`; `main` builds `Env()` with no stager, `:743`).

## Questions for Beta (2)

Answered in Beta's R1: 1 (its Q3) and 2 (its Q4), both NO OBJECTION. Kept as the record.

1. **A notice that cannot be written (owner point 11 of s707a).** The advisor's ruling of 2026-12-23: "the draw's processing goes on,
   the failure is recorded in the loop's own log with an error code, and it is put to Beta as a question." Built: the
   draws go on, the run ends with exit code 5, and `NOTICE_NOT_WRITTEN` with the notice's code and the draw's date and session goes
   into `data/dataset_staging/scraper_errors.jsonl` (a dry run: its own folder). **"The loop's own log" was read as U4's own
   log**, because a timer starts U4 and the WATCHER loop has no part in it. Is it right that the draw goes on, and is this
   the right log? The one case where the draw does not go on is limit 1.
2. **An intent left open in a run without a page (G1).** REV9 7.1 gives the open intent's time to "every key the next
   successful read shows"; 10b says a failed page does not abort the intake. Built: such a run goes on and
   makes its reports, but closes no intent if an older one is open. The cost is an earlier known time, never a later one. Is that reading right?

## Choices, with both texts

| Point | The text | What is built |
|---|---|---|
| A bad owed entry (new) | The brief of this round: "Skip it, record it in `scraper_errors.jsonl` with an error code, go on" | Also taken off the list, so it is logged once; the old list is kept beside it, except in the cases of limit 22 |
| A released draw's record (r5) | REV9 3.3: a changed row adds a line. The owner's source rule 1 of 2026-12-21: "Stored draws are never rechecked against any site and never rewritten." | Rule 1. The record is kept and gets no more lines, except in a dry run's own records when the release lands during its fetch (limit 27) |
| A failed first run (G9) | REV9 7: it "writes nothing except the redacted request log, the run report and the intent line". REV9 5.5: the marks move "at the end of each trial", which comes before the first request | Also left: three marks, `first_run.json` and lock files, all written before the first request. Nothing of a page is in them |
| `--config` and `--root` (G5) | REV9 12: the committed settings | Both options are additions. `--stage --config OTHER` runs, and the record names OTHER |
| Approval sha256 in the `RESOLVED` line (G6) | REV9 5.5: there and in the step record | Only in the step record: the landed notice writer refuses every digest |
| sha256 values in the `FLOOR_LOG_CHANGED` notice | REV9 5.5: the notice gives them | In the run report instead, for the same reason |
| Fetch window | The checked brief: any request after a good stage is refused. REV9 7.1: the window "applies once the backlog is closed" | REV9 |
| An interrupted first seal (G2) | REV9 5.5: one that is proved incomplete leaves the backlog open; Step 6's exit code proves it | U4 does not read that code, so the window counts as closed. Cost: no second read before the next draw |
| `--compare` and `--withhold` | checklist U4-1; REV9 3.6 scenarios 3 and 4 | additions to the command |

## NOT BUILT

### A. Waiting for another part or for the owner (18)

1. The real transport (`TRANSPORT_NOT_LANDED`); it needs a small adapter. **r7:** the transport is on main since `c33d31d`; its entry is
   `open_fetch_run(settings, *, send, clock, sleep, record)` (`utils/scraper_fetch_transport.py:1801`), and U4 asks for
   `transport.open_run(limits, allowed)` (`daily3_scraper.py:445`) and builds `Env()` with none (`:743`). The adapter is still to be built;
   whether the two fit beyond their names was not read here.
2. U3's writer (`STAGER_NOT_LANDED`).
3. Real page addresses and layouts; the four parsers must be redone against them.
4. The limits: run cap, cap per host, time, size and total time (`null`).
5. POST.
6. What happens after a page goes over the size or time limit.
7. The first robots read.
8. How often the timer tries.
9. Lasting evidence for a private record that could not be saved. Only the notice is kept and retried.
10. Seconds between two looks for a running image (`null`, so `--stage` is refused).
11. The image wait for dry runs and the wider image rule (on hold).
12. How long raw pages are kept; U4 deletes nothing.
13. A warning when the skip wait is shorter than the backup wait (suggested, not ordered).
14. sha256 values in the `FLOOR_LOG_CHANGED` and `RESOLVED` notices.
15. The WATCHER loop's own floor-log trial (item 6).
16. `WRITE_FAILED` from Step 6 (U7).
17. The two figures for the image rule (limit 13).
18. A wait limit for the notice file's lock (limit 1).

### B. 10b cells that are cut off in the inputs (17)

Carried over from s718a. What can be read is built; what may follow is not guessed. The full 10b text is needed before landing.
r3 (s732a): the `rev10b/` folder the lead holds was searched. It holds the crosswalk `CHANGES.md`, whose rows for these 17 cells are cut at the same places (each ends in "…"), and not the REV10 brief itself; the brief is not on main either. The 17 cells are still not available.

- 3.3; 3.6; 5.5:1978; 7; 7.1:2419; 8:2432; 8:2462; 9.2:2516; 9.6:2650; 9.6:2930; 9.6:2950; 12:3065; 12:3070; 15.1.
- `G-O-LATE-WAITS`; `G-FLOOR-LOG-NOTICE`; `G-POLITE`.

## Owner points still open (11)

Nothing real can run until 1, 2 and 7 are answered.

1. Which exact pages, and how their layouts are learned.
2. The limits, and GET only or POST.
3. Try again after the size or time limit?
4. The first robots read.
5. How often the timer tries.
6. What is kept to retry a private record.
7. Seconds between looks for a running image.
8. The wider image rule.
9. How long raw pages are kept.
10. A flag when the skip wait is shorter than the backup wait.
11. **New:** how long a run may wait for the notice file's lock. With a number, it becomes a required setting without a default. The landed notice writer waits by itself, so it needs a change too.

## How I worked (r5)

- Input check: `sha256sum -c --quiet SHA256SUMS_lead`, rc 0, nothing printed.
- Before running the test file I searched it for `/home/michael/distributed_prng_analysis` (no hit) and for dataset, pointer, ledger
  and seal names. Every such path lies under a made-up temporary root. The tree's own files it reads are its code, `configs/scraper_6p2.json`,
  the unit texts and `.gitignore`.
- The trees were first under `/tmp`; I moved them to `/dev/shm` because the tests wait for the disk
  (27 s there, 3 s here). The results are the same.
- One slip against the order: one piece of the mutant run was started with `&` in the shell and waited for in the same command, while I wrote
  a text file. No second test process ran beside it. All other test commands ran in the foreground.
- No commit, push, branch or stash. No network and no ssh. No real dataset, pointer, draw, ledger or key file was opened. No read
  or command was refused, and nothing was killed for memory. In the worktree I wrote only under `docs/drafts/u4_fix_beta_s739a/`.
- A second slip: my first command also left a 16-byte file, `s739a_T`, with the name of my scratch folder, in the folder above the worktree. It is removed.

## How I worked (r6, s747a)

- First command `git rev-parse --short=7 HEAD`: `7495239`. Input check in `~/s747a_inputs`: `sha256sum -c --quiet SHA256SUMS_lead`, rc 0,
  nothing printed.
- No test, no python file of the repository and no program of the repository was run: a proof may be running on this machine. One
  `git archive HEAD` tree in `/tmp/s747a_cVoy`, outside every repository; in it `git init`, `git apply --check`, `git apply` and
  `git hash-object` (the `git init` so that `git apply` cannot be skipped by a repository above; no commit). Removed at the end.
- No commit, push, branch or stash; no `git remote`, `config` or `clone`; no network and no ssh. No dataset, pointer, draw, ledger or key
  file was opened. No read or command was refused; nothing was killed for memory. In the worktree I wrote only under
  `docs/drafts/u4_landing_set_s747a/`.

## How I worked (r7, s774a)

- First command `git rev-parse --short=7 HEAD`: `1965846`. Input check in `~/s774a_inputs`: `sha256sum -c --quiet SHA256SUMS_lead`, rc 0,
  nothing printed.
- No test, no python file of the repository and no program of the repository was run. One `git archive HEAD` tree in
  `/tmp/s774a_tree.fDmQ`, outside every repository; in it `git init`, `git apply --check` and `git apply` (no commit), `sha256sum` and
  `/bin/grep`. My own script `apply_todo_u4.py` was tried on a copy of the to-do file in `/tmp/s774a_todo.1wgC`. All removed at the end.
- No commit, push, branch or stash; no `git remote`, `config` or `clone`; no network and no ssh. No dataset, pointer, draw, ledger or key
  file was opened. Refused: one shell append (a `cat >>` here-document) to this file; it was not retried in the shell, and the same text
  was written with the file editor. Nothing was killed for memory. In the worktree I wrote only under `docs/drafts/u4_landing_set_s774a/`.
