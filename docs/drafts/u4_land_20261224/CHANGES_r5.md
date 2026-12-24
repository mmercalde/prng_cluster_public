## Prior record

Base: 53e23ae6ef0d7b1228d9c65637e6bc8055102b7e (checked first). Searches and what was not searched: `READY_U4_r5.md`, first section. The cause of every
change is ALREADY RECORDED (Beta's R1 of 2026-12-24, Q1 and Q2; the owner's source rule 1 of 2026-12-21; to-do row B209), except limit 26,
which is NEW. Nothing CHANGES A RULING.

# CHANGES r5: package s722a to s739a, `READY_U4_r4.md` to `READY_U4_r5.md`

## Code (`delta_since_s722a.diff`)

| File | Change |
|---|---|
| `daily3_scraper.py` | keys in `stored` are left out before the old records are compared; the comment there says why; the stored value is no longer passed on |
| `utils/scraper_evidence.py` | `words_now`: removed as unused now: the parameter `stored_value`, and the branch that answered "agrees" or "differs" against it. Its description is corrected |

No function became unused. `words_now` and `recorded_keys` still serve draws that have a record, are not stored and are shown by no page.

## Tests: 145 to 146

| Test | What happened |
|---|---|
| `test_record_goes_on_after_the_release` | **removed**: it held the removed behaviour |
| `test_a_stored_draw_is_never_rechecked` | **new, in its place**: nine pages (rows unchanged, changed, corrected, gone, back, not read, beginning later, only new draws, ending early). Each run: no call of `words_now` or `disagreement_record` with a stored draw, all four records byte for byte the same, no new notice, both new draws handed over |
| `test_released_record_and_the_session_of_a_page` | **removed**: it held the session check through a released draw |
| `test_an_undecided_draw_that_no_page_shows` | **new, in its place**: holds the session check and the reach of the official page through a draw that is not stored |
| `test_a_passed_draw_that_is_shown_again` | **new**: a slot passed as never drawn, shown again later |
| `test_record_is_kept_and_notice_is_once` (before the release) | unchanged, as Beta asked |

## Mutants: 172 to 173

| Mutant | What happened |
|---|---|
| `R-Q1` | **new**: puts the comparison back; killed by `test_a_stored_draw_is_never_rechecked` |
| `R-Q1-row` | **new**: a row shown again is called "no row"; killed |
| `R-B2d` | **removed**: it held the stored value that is no longer passed on |
| `R-B2a` | only its description changed ("a draw that no page shows" for "a released draw") |
| `R-B2b`, `R-B2c`, `R-B2e` | unchanged, killed |

## Limits of the READY

| Limit | Change | Why |
|---|---|---|
| 6 | last sentence corrected | it spoke of released draws; U4's own check now serves only draws that are not stored and that no page shows |
| 7 | replaced | a changed row of a released draw is no longer written down |
| 8 | "U2" is now "neither U2 nor U4" | still true, made complete |
| 9, 10 | not changed | checked: 9 by reading the code, which the change does not touch; 10 by a run (rc 5, 5, 5, before and after) |
| 16 | completed (not in the order's list) | no later run names a released draw's record again |
| 20 | replaced | closed for released draws; left for draws that are not stored |
| 21 | replaced | no effect for a released draw; as before for a draw that is not stored |
| 25 | 14 to 13 (not in the order's list) | L09 is caught now |
| 26 | new | the mutant `N-config-ignored` does not find its text on this base |

Beta's reminder on B209 is in the section "Result".

## Old and new, exact

`diff -U0 READY_U4_r4.md READY_U4_r5.md`. Lines starting `-` are r4's, lines starting `+` are r5's.

```diff
--- READY_U4_r4.md
+++ READY_U4_r5.md
@@ -2,0 +3,6 @@
+> **r5 (s739a, 2026-12-24): the fix that answers Beta's R1, question Q1.** Beta's one LIVE objection: U4 still compared stored draws
+> with the sites, against the owner's source rule 1 of 2026-12-21. That comparison is out. The package is now `package_s739a.diff`; it
+> replaces `package_s722a.diff`. Every changed line of this text is in `CHANGES_r5.md`, the changed code in `delta_since_s722a.diff`.
+> The notes of r4 and r3 below are records of those rounds. Proof and scratch folders of r5: none left (they were
+> `/tmp/s739a_UZWU` and `/dev/shm/s739a_t`).
+>
@@ -13 +19 @@
-Base: 53e23ae6ef0d7b1228d9c65637e6bc8055102b7e (r4, checked first). Built and fixed at ea7e1b2747ce2eff98e9a336b73ea8d9e6a7b38c.
+Base: 53e23ae6ef0d7b1228d9c65637e6bc8055102b7e (r5, checked first; the same base as r4). Built and fixed at ea7e1b2747ce2eff98e9a336b73ea8d9e6a7b38c.
@@ -29,0 +36,7 @@
+- r5, at `53e23ae`, over the file catalog, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, to-do list, `BACKLOG`, `LEADS` and
+  `docs/exchange`: `git grep -lE "daily3_scraper|scraper_6p2|6-P2"` 22 files (counted only); `"never rechecked"` 1 file, the U2 round 3
+  request (Beta names the same); `"words_now|recorded_keys"` and `"X-U4-SCRAPER"` nothing. `docs/TODO_CONSOLIDATED.md:485` (row B209) read in part. In
+  the inputs: Beta's review whole; the rules in `rev9/RULES_u2_r3.txt`.
+- r5: Q1 and Q2, rule 1, and B209's place before U4: **ALREADY RECORDED** (Beta's review; the ruling of 2026-12-21; to-do row
+  B209). **NEW**: one mutant of the package no longer finds its text on main (limit 26). **CHANGES A RULING**: nothing; the change carries rule 1 out.
+- r5 did not search: VM101, SER8, the private repository, the live ruling file, the full 10b brief, git objects off main.
@@ -38,3 +51,4 @@
-B1 is closed. B2 is not: the case s720a reported is fixed, but the new code can write a false "no row" line for a released
-draw (limit 20). All 13 faults that no test saw now turn a test red. This was the last round: what is not fixed is in
-"Stated limits".
+Beta's Q1 is fixed: a stored draw is compared with no site, and its record is neither read nor changed. In six made-up cases the
+code before the fix compared stored draws 24 times; now 0 times (`probe_before.txt`, `probe_after.txt`). B1 is closed. B2 (lines in
+a released draw's record) is withdrawn, because rule 1 forbids it. All 13 faults that no test saw turn a test red. What is not
+fixed is in "Stated limits".
@@ -46,2 +60,6 @@
-Not done: Beta has not reviewed it. The delta was attacked by l025a, which wrote none of U4: "BREAK 1, GAP 8, NIT 4".
-By the advisor's ruling there is no third round; what it found is in "Stated limits" (20 to 25) and in the corrections below. Nothing here measures hit rate.
+**Row B209 lands before U4** (Beta's reminder; `docs/TODO_CONSOLIDATED.md:485`, open): the notice writer turns memory and stack
+errors into its one fixed failure. U4 calls that writer, and B209 is not in this package.
+
+Beta reviewed `package_s722a.diff` on 2026-12-24: one LIVE objection (Q1), Q2 a suggestion, Q3 and Q4 no objection. Not done: no one
+but its author has attacked the change of r5, and Beta has not seen it. The round before was attacked by l025a: "BREAK 1, GAP 8, NIT 4";
+what it found is in "Stated limits" (20 to 25). Nothing here measures hit rate.
@@ -51 +69 @@
-`package_s722a.diff` (10 files). It is the only diff to apply. M1 item 10 put both of U4's ignore lines on main (`53e23ae`: `data/dataset_staging/` and `!/configs/scraper_6p2.json`);
+`package_s739a.diff` (10 files). It is the only diff to apply. M1 item 10 put both of U4's ignore lines on main (`53e23ae`: `data/dataset_staging/` and `!/configs/scraper_6p2.json`);
@@ -60 +78 @@
-| `tests/test_scraper_u4.py`, `tests/scraper_u4_mutants.py` | 145 tests; 172 mutants |
+| `tests/test_scraper_u4.py`, `tests/scraper_u4_mutants.py` | 146 tests; 173 mutants |
@@ -67 +85,2 @@
-| **B2 (G7)** | When a page that is read still covers a released draw, its record gets a line for each site whose row changed, appeared or is gone. For the three backup sites "no row" means only that a page whose dates in the settings include the draw did not list it; the page may no longer reach back that far, also after the release (limit 20) |
+| **Beta Q1** | Draws that are stored are left out before the old records are compared (`daily3_scraper.py:387-388`). Files stay; owed notices are still retried; a draw that is not stored is handled as before |
+| **B2 (G7)** | Withdrawn by Q1. A record gets lines only while its draw is not stored |
@@ -74 +93,2 @@
-One test process at a time, each under 4 GB. Details: `test_results.txt`.
+One test process at a time, each under 4 GB. r5: `test_output_u4.txt`, `mutants_s739a.txt`, `probe_*.txt`, `limits_*.txt`, `faults_s739a.txt`.
+The rows of r4 and s722a are about `package_s722a.diff`.
@@ -78 +98,6 @@
-| Tests at `53e23ae`, fresh tree, `package_s722a.diff` alone (s737a) | 145 of 145 pass (`test_output_u4.txt`) |
+| **r5:** tests at `53e23ae`, fresh tree, `package_s739a.diff` alone | 146 of 146 pass; peak 68 MB |
+| **r5:** `package_s722a.diff` on the same base, before any change | 145 of 145 pass |
+| **r5:** the new tests on the code before the fix | `test_a_stored_draw_is_never_rechecked` red in all 9 cases; the two tests for draws that are not stored pass there too, so that behaviour is unchanged |
+| **r5:** the package's mutants | 172 of 173 run, 172 killed. Not run: `N-config-ignored` (limit 26) |
+| **r5:** six more faults (`faults_s739a.py`) | 6 of 6 caught, l025a's L09 among them. `shown` was not caught at first; I added a test for it, and it is also the mutant `R-Q1-row` |
+| Tests at `53e23ae`, fresh tree, `package_s722a.diff` alone (s737a) | 145 of 145 pass (`test_output_u4.txt` in the folder of r4) |
@@ -87 +112 @@
-**Not run:** the seven neighbouring suites of s707a (this round changes only files that U4's own tests use), and the older probes
+**Not run in r5:** `safety_shipped.py`, the other probes and faults of the attackers, the neighbouring suites. **Not run before:** the seven neighbouring suites of s707a (this round changes only files that U4's own tests use), and the older probes
@@ -110,5 +135,5 @@
-   U2 is not changed here; for released draws U4 checks the session itself, and whether the page reaches back to the draw only
-   for a page whose settings have no first date, that is the official page (limit 20).
-7. **After the release (G7),** a changed row is seen only in a run that reads a page covering that draw; no page is asked for that
-   purpose. Each such run reads all records whose draws the pages cover.
-8. **A site that first differs after the release** starts no record and no notice; U2 no longer compares stored draws.
+   U2 is not changed here. When no page shows the draw at all, U4 judges instead: it checks the session itself, and whether the
+   page reaches back to the draw only for a page whose settings have no first date, that is the official page (limit 20).
+7. **After the release (G7),** a changed row is not looked at and not written down: rule 1. The record stays as it was at the release.
+   Each run lists the record folder's file names and opens no record of a stored draw.
+8. **A site that first differs after the release** starts no record and no notice; neither U2 nor U4 compares stored draws.
@@ -135 +160,2 @@
-16. **G8:** if a run dies between the private record and its step record, the sha256 is missing unless a later run reads a page that covers the draw.
+16. **G8:** if a run dies between the private record and its step record, the sha256 is missing unless a later run reads a page that covers the draw
+    before the draw is released. After the release no run names the record again.
@@ -142,14 +168,10 @@
-20. **l025a A1, the BREAK: a false "no row" line in a released draw's private record** (r03). For the three backup sites "no row"
-    means only that a page whose dates in the settings include the draw did not list it; the page may no longer reach back that
-    far, also after the release. The code checks the oldest row only for a page whose settings have no first date
-    (`f.page.first is not None` skips the check); only the official page may have none (`utils/scraper_config.py:120`). In r03,
-    lottery.net's page showed only rows from 03-04 evening on, and the records of 03-04 midday and 03-03 midday both got
-    `lottery_net`, `no row`; a lotterycorner page that showed only 03-05 did the same. If a real page lists only recent draws,
-    each recorded draw would get such a line as it drops off; the real pages are not chosen yet, so how likely that is is not
-    known. Before the delta no line was written. No draw, notice or stage is affected; the record is private, and its lines
-    are never changed. Question 1 of the request to Beta.
-21. **l025a G1, a damaged record line** (r05): a damaged record of a released draw can end every run that covers the draw with 4
-    (a `source` that is no text) and nothing is staged; a record that cannot be read ends it with 5. Before this round only
-    undecided draws had this effect. The 4 comes after the requests, with no run report; before the delta the same file gave
-    rc 0. A record that cannot be read at all (a folder in its place) gives rc 5 every time, and the draws go on. It takes a
-    hand edit or another program. Question 2 of the request to Beta.
+20. **l025a A1, a false "no row" line** (r03): **closed for released draws by Q1**, whose records get no lines any more. It is left for a
+    draw that is not stored. For the three backup sites "no row" means only that a page whose dates in the settings include the draw did
+    not list it; the page may no longer reach back that far. The code checks the oldest row only for a page whose settings have no
+    first date; only the official page may have none (`utils/scraper_config.py:120`). No draw, notice or stage is affected; the record
+    is private, and its lines are never changed.
+21. **l025a G1, a damaged record** (r05; Beta Q2, a suggestion, not built): **a released draw's damaged record has no effect any more**: rc 0,
+    both new draws handed over, run report written, the file's bytes unchanged (a list or an object as `source`, a line that is no
+    JSON, a folder in its place). **For a draw that is not stored** a `source` that is a list or an object still ends every run that
+    looks at the record with 4, after the requests, with nothing staged and no run report. A folder in its place gives 5, and the draws go
+    on. A line that is no JSON is skipped, rc 0. It takes a hand edit or another program (`probe_after.txt`).
@@ -165,2 +187,2 @@
-25. **l025a G8, faults no test sees:** 14 faults planted by l025a in the lines of this round are seen by no test
-    (`faults_new19.txt`): L01 to L04, L07 to L15 and L19. L03 (no early report once any file of the run is written) undoes half
+25. **l025a G8, faults no test sees:** 13 faults planted by l025a in the lines of round 2 are seen by no test
+    (`faults_new19.txt`): L01 to L04, L07, L08, L10 to L15 and L19. L09 is caught since r5; the 13 were not run again. L03 (no early report once any file of the run is written) undoes half
@@ -168,0 +191,7 @@
+New in r5:
+
+26. **One mutant of the package does not run on this base.** `N-config-ignored` looks for `!configs/scraper_6p2.json`; main's line
+    is `!/configs/scraper_6p2.json` since `53e23ae`. The mutant tool stops there, so a run of the whole list without names ends early. It was so
+    in r4 too. With the text fitted in a scratch tree the fault is caught (`test_staging_is_ignored`). Not changed: it is outside this order. The
+    repair is one character, a `/` after the `!`.
+
@@ -170,0 +200,2 @@
+Answered in Beta's R1: 1 (its Q3) and 2 (its Q4), both NO OBJECTION. Kept as the record.
+
@@ -186 +217 @@
-| "agrees" and "differs" for a released draw (new) | REV9 3.3 does not say against what | Against the stored value. The line itself depends only on what the site shows |
+| A released draw's record (r5) | REV9 3.3: a changed row adds a line. The owner's source rule 1 of 2026-12-21: "Stored draws are never rechecked against any site and never rewritten." | Rule 1. The record is kept and gets no more lines |
@@ -242 +273 @@
-## How I worked
+## How I worked (r5)
@@ -244,3 +275,8 @@
-- Input check: `sha256sum -c --quiet SHA256SUMS_lead`, rc 0, nothing printed, 50 files.
-- Before running the test file and the attackers' scripts I searched them for absolute paths and for dataset, pointer, ledger and
-  seal names. Every hit lies under a made-up temporary root.
+- Input check: `sha256sum -c --quiet SHA256SUMS_lead`, rc 0, nothing printed.
+- Before running the test file I searched it for `/home/michael/distributed_prng_analysis` (no hit) and for dataset, pointer, ledger
+  and seal names. Every such path lies under a made-up temporary root. The tree's own files it reads are its code, `configs/scraper_6p2.json`,
+  the unit texts and `.gitignore`.
+- The trees were first under `/tmp`; I moved them to `/dev/shm` because the tests wait for the disk
+  (27 s there, 3 s here). The results are the same.
+- One slip against the order: one piece of the mutant run was started with `&` in the shell and waited for in the same command, while I wrote
+  a text file. No second test process ran beside it. All other test commands ran in the foreground.
@@ -248 +284,2 @@
-  or command was refused, and nothing was killed for memory. In the worktree I wrote only under `docs/drafts/u4_fix2_s722a/`.
+  or command was refused, and nothing was killed for memory. In the worktree I wrote only under `docs/drafts/u4_fix_beta_s739a/`.
+- A second slip: my first command also left a 16-byte file, `s739a_T`, with the name of my scratch folder, in the folder above the worktree. It is removed.
```
