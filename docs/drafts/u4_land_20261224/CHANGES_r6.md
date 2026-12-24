## Prior record

The searches of this round are in `REPORT_s747a.md` section "Prior record" and in the r6 note at the top of `READY_U4_r6.md`. Every
change below follows `ATTACK_s742a.md` (`~/s747a_inputs/attack/`), which is **ALREADY RECORDED**; nothing here is NEW and nothing
**CHANGES A RULING**.

# CHANGES r5 to r6 (s747a, 2026-12-24)

Base: 74952394c6bab7cb41b2b538484d4bd4f6da1906. Old: `fix/READY_U4_r5.md` (sha256 `793eea28…1023acc`) and `fix/package_s739a.diff`
(sha256 `5227a17e…9859951`). New: `READY_U4_r6.md` and `package_u4_land.diff` in this folder. Nothing here measures hit rate.

## 1. The package: one line

`diff fix/package_s739a.diff package_u4_land.diff` prints this and nothing else (2 changed lines counted by `grep -c '^[<>]'`: one old, one new):

```
1031c1031
< +                         [(IGN, "!configs/scraper_6p2.json\n", "")], "TestTree"),
---
> +                         [(IGN, "!/configs/scraper_6p2.json\n", "")], "TestTree"),
```

It is `attack/mutant_list_repair.diff` (s742a) folded in. The hunk counts do not change. The `index` line of the new file
`tests/scraper_u4_mutants.py` is left as s739a's (`11c8ae9`), so that the two diffs differ in that one line only; `git apply` does not check
the blob id of a new file, and the file it writes has blob `86a43ddeb9e5d33fbf3d91b101bf1e39d883d8d9`.

## 2. The READY, point by point

| Place in r5 | Old (r5) | New (r6) | Why |
|---|---|---|---|
| Top, Prior record | begins with the r5 note | an r6 note above it: what changed, the searches of r6, labels | this round |
| `Base:` line | `53e23ae…` (r5) | `74952394…` with the apply check and the unchanged-file check; r6 scratch folder | the base made true on HEAD (s742a N4) |
| Result, first sentence | "a stored draw is compared with no site, and its record is neither read nor changed." | the same, "except in one case", limit 27 | s742a B1 |
| Result, B209 | "`docs/TODO_CONSOLIDATED.md:485`, open" | "`docs/TODO_CONSOLIDATED.md:490` at `7495239`, OPEN" with its status words | s742a N4; read at HEAD |
| Result, review state | "no one but its author has attacked the change of r5, and Beta has not seen it" | attacked by s742a, its count and verdict; Beta has not seen it | s742a |
| Files | `package_s739a.diff` (10 files), the only diff | `package_u4_land.diff`, one line changed, the `index` line note | point 2 of the order |
| What was fixed, Beta Q1 | "Draws that are stored are left out" | "Draws that are stored when the run begins are left out", lines checked, limit 27 | s742a B1 |
| What was fixed, B2 | "A record gets lines only while its draw is not stored" | plus "except in a dry run that was fetching when the release landed (limit 27)" | s742a B1 |
| Proof | — | three rows: r6 apply check (no test run), the attack's tests, the attack's mutant repair run | s742a; this round |
| Limit 7 | "The record stays as it was at the release. Each run … opens no record of a stored draw." | "except in the case of limit 27"; "of a draw that was stored when the run began"; the attacker's sentence added word for word | s742a B1, limit 7 verdict |
| Limit 8 | ends "neither U2 nor U4 compares stored draws." | plus "The one exception is a dry run that was already fetching when the release landed (limit 27)." | s742a B1, limit 8 verdict |
| Limit 16 | ends "After the release no run names the record again." | plus "After a hand-over there is no such run: the sha256 stays missing", run P10, why, no code change | s742a G2 |
| Limit 21 | ends "It takes a hand edit or another program (`probe_after.txt`)." | plus "For a slot passed as never drawn this does not end by itself", the 4, 4, 4, 4 runs | s742a G3 |
| Limit 25 | "13 faults … L01 to L04, L07, L08, L10 to L15 and L19 … the 13 were not run again" | "11 faults … L01 to L04, L07, L08, L12 to L15 and L19"; L10 and L11 caught since r5; A06, A07, A09 of s742a stay green | s742a N1, N2 |
| Limit 26 | "Not changed: it is outside this order." | "Repaired in r6", what s742a ran | point 2 of the order |
| Limits 27, 28, 29 | — | new: s742a B1 (advisor decides), G1, N3 with how a proof tells a chance red from a real one | points 1 of the order |
| Choices table, a released draw's record | "Rule 1. The record is kept and gets no more lines" | plus "except in a dry run's own records when the release lands during its fetch (limit 27)" | s742a B1 |
| End | — | "How I worked (r6, s747a)" | this round |

Not changed: every other line, among them limits 1 to 6, 9 to 15, 17 to 20, 22 to 24, the questions, NOT BUILT and the owner points.
Attack s742a's "Outside the change" note (U2 failing both pages of one site that disagrees with itself, P9) is not put in the READY: it is
about U2 on main, not U4.

## 3. The whole text change, `diff -u READY_U4_r5.md READY_U4_r6.md`

```diff
--- READY_U4_r5.md
+++ READY_U4_r6.md
@@ -1,5 +1,17 @@
 ## Prior record
 
+> **r6 (s747a, 2026-12-24): the record corrected after the attack s742a, and the landing set.** Text only, and one character in
+> the mutant list. Limits 7, 8, 16, 21 and 25 and the Result are corrected in the attacker's own sense (`ATTACK_s742a.md`); limit 26 now
+> says the repair is in the package; limits 27 (the attack's BREAK B1), 28 (its GAP G1) and 29 (its NIT N3, a test that goes red
+> by chance) are new. The package is now `package_u4_land.diff`: `package_s739a.diff` with `attack/mutant_list_repair.diff` folded in,
+> one line different (the mutant `N-config-ignored` reads `!/configs/scraper_6p2.json`). No line of the scraper and no test changes.
+> Every change of this text, old and new, is in `CHANGES_r6.md`. No test was run for r6: a proof may be running on this machine.
+> r6 searched at `7495239`, over the file catalog, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, the to-do list, `BACKLOG`,
+> `LEADS` and `docs/exchange`: `git grep -lE "s742a|s739a|N-config-ignored"` nothing; `git grep -l "X-U4-SCRAPER"` 3 files (`LEDGER.md`
+> row 190, the request, the review); `docs/TODO_CONSOLIDATED.md:490` (row B209) read: OPEN. The attack's B1, G1, G2, G3, N1 to N4:
+> **ALREADY RECORDED** (`ATTACK_s742a.md`), stated here as limits. **CHANGES A RULING**: nothing. r6 did not search: VM101's other
+> folders, SER8, the Kamrui, the private repository, the live ruling file, git objects off main.
+>
 > **r5 (s739a, 2026-12-24): the fix that answers Beta's R1, question Q1.** Beta's one LIVE objection: U4 still compared stored draws
 > with the sites, against the owner's source rule 1 of 2026-12-21. That comparison is out. The package is now `package_s739a.diff`; it
 > replaces `package_s722a.diff`. Every changed line of this text is in `CHANGES_r5.md`, the changed code in `delta_since_s722a.diff`.
@@ -16,8 +28,12 @@
 > 2026-12-23 10:06 PM (no third round). Every change is listed old and new in `CHANGES_r3.md`. The package and the
 > hand-landed diff are byte for byte s722a's. No test was run for r3. Proof and scratch folders of r3: none.
 
-Base: 53e23ae6ef0d7b1228d9c65637e6bc8055102b7e (r5, checked first; the same base as r4). Built and fixed at ea7e1b2747ce2eff98e9a336b73ea8d9e6a7b38c.
-Proof and scratch folders: none left. They were `/tmp/s722a_2bI5` and `/dev/shm/s722a` and are removed.
+Base: 74952394c6bab7cb41b2b538484d4bd4f6da1906 (r6, `git rev-parse --short=7 HEAD` = `7495239`, checked first). `package_u4_land.diff`
+applies there (`git apply --check`, a `git archive` tree). Since r5's base `53e23ae` no file of the package, no file it imports
+(`pool_contract.py`, everything under `utils/`) and not `.gitignore` has changed (`git diff --stat 53e23ae 7495239` on those paths prints
+nothing); from the attack's base `b7c5e93` to `7495239` only three files under `docs/exchange/` changed. r5 was built at
+53e23ae6ef0d7b1228d9c65637e6bc8055102b7e; s722a built and fixed at ea7e1b2747ce2eff98e9a336b73ea8d9e6a7b38c.
+Proof and scratch folders of r6: `/tmp/s747a_cVoy` (one `git archive` tree for the apply check), removed. Of r5 and before: none left. They were `/tmp/s722a_2bI5` and `/dev/shm/s722a` and are removed.
 
 Searches, all at the build base `ea7e1b2`:
 
@@ -48,7 +64,9 @@
 
 ## Result
 
-Beta's Q1 is fixed: a stored draw is compared with no site, and its record is neither read nor changed. In six made-up cases the
+Beta's Q1 is fixed: a stored draw is compared with no site, and its record is neither read nor changed, **except in one case**: a
+release that lands while a dry run is fetching. That dry run still compares the draws just released and adds lines to their records in
+its own private dry-run folder (limit 27; attack s742a B1; it was so before the fix). In six made-up cases the
 code before the fix compared stored draws 24 times; now 0 times (`probe_before.txt`, `probe_after.txt`). B1 is closed. B2 (lines in
 a released draw's record) is withdrawn, because rule 1 forbids it. All 13 faults that no test saw turn a test red. What is not
 fixed is in "Stated limits".
@@ -57,16 +75,20 @@
 and U3's writer are not on main, and the page addresses, layouts and limits are not decided. As shipped, a dry run fetches
 nothing and `--stage` is refused before any request.
 
-**Row B209 lands before U4** (Beta's reminder; `docs/TODO_CONSOLIDATED.md:485`, open): the notice writer turns memory and stack
+**Row B209 lands before U4** (Beta's reminder; `docs/TODO_CONSOLIDATED.md:490` at `7495239`, OPEN, "Built after B205 lands; lands before the scraper is wired to the module"): the notice writer turns memory and stack
 errors into its one fixed failure. U4 calls that writer, and B209 is not in this package.
 
-Beta reviewed `package_s722a.diff` on 2026-12-24: one LIVE objection (Q1), Q2 a suggestion, Q3 and Q4 no objection. Not done: no one
-but its author has attacked the change of r5, and Beta has not seen it. The round before was attacked by l025a: "BREAK 1, GAP 8, NIT 4";
-what it found is in "Stated limits" (20 to 25). Nothing here measures hit rate.
+Beta reviewed `package_s722a.diff` on 2026-12-24: one LIVE objection (Q1), Q2 a suggestion, Q3 and Q4 no objection. The change of r5
+was attacked by s742a (`ATTACK_s742a.md`): "BREAK 1, GAP 3, NIT 4"; "The fix does what Beta asked for." What it found is in "Stated
+limits" (7, 8, 16, 21, 25 corrected; 27 to 29 new). Beta has not seen the change of r5. The round before was attacked by l025a: "BREAK 1,
+GAP 8, NIT 4"; what it found is in "Stated limits" (20 to 25). Nothing here measures hit rate.
 
 ## Files
 
-`package_s739a.diff` (10 files). It is the only diff to apply. M1 item 10 put both of U4's ignore lines on main (`53e23ae`: `data/dataset_staging/` and `!/configs/scraper_6p2.json`);
+`package_u4_land.diff` (10 files). It is the only diff to apply. It is `package_s739a.diff` with one line changed: line 1031 of the diff,
+the mutant `N-config-ignored` in `tests/scraper_u4_mutants.py`, now looks for `!/configs/scraper_6p2.json` (attack s742a,
+`mutant_list_repair.diff`; limit 26). The diff's `index` line for that new file still names the blob of s739a's text (`11c8ae9`);
+`git apply` does not check it for a new file, and the file it writes has blob `86a43dd`. `package_s739a.diff` is kept as a record only. M1 item 10 put both of U4's ignore lines on main (`53e23ae`: `data/dataset_staging/` and `!/configs/scraper_6p2.json`);
 `TestTree.test_staging_is_ignored` passes with them. The old second diff, `hand_landed_s722a.diff`, is kept as a record only.
 
 | File | Work |
@@ -82,8 +104,8 @@
 | Point | Now |
 |---|---|
 | **B1 (G4)** | After a changed floor log is found, a run that stops still leaves its report. This covers a window closed inside the intake, a raw page that cannot be stored, a guard that stops the run, and a mark file that cannot be saved again after the notice. Not "for any reason": a killed run, and a disk that refuses the report, leave none (limit 11; l025a N1) |
-| **Beta Q1** | Draws that are stored are left out before the old records are compared (`daily3_scraper.py:387-388`). Files stay; owed notices are still retried; a draw that is not stored is handled as before |
-| **B2 (G7)** | Withdrawn by Q1. A record gets lines only while its draw is not stored |
+| **Beta Q1** | Draws that are stored when the run begins are left out before the old records are compared (`daily3_scraper.py:387-388`, the same lines with `package_u4_land.diff`; limit 27). Files stay; owed notices are still retried; a draw that is not stored is handled as before |
+| **B2 (G7)** | Withdrawn by Q1. A record gets lines only while its draw is not stored, except in a dry run that was fetching when the release landed (limit 27) |
 | **13 faults** | All 13 have a test. B01 (a dry run never tries owed notices again): the program was right, a test now holds it |
 | **P2** | An owed notice that can never be written is skipped and logged as `OWED_NOTICE_NOT_VALID` with its place in the list. The run goes on and ends with 5. The old list is kept as `notices_owed.json.damaged`, with the exceptions in limit 22. A bad entry that Python counts as equal to a good one (`period` `true` beside `1`) is dropped without an error line; the exit code and the copy are right (l025a N3). A `RecursionError` in the check drops the entry, while the sender treats the same error as "try again"; l025a could cause it only by force (l025a N4) |
 | **N4** | A malformed log entry from the transport becomes one line without its values. The run ends with its report and step record |
@@ -95,6 +117,9 @@
 
 | Check | Result |
 |---|---|
+| **r6:** `package_u4_land.diff` at `7495239`, `git archive` tree | `git apply --check` clean; applied, the mutant line reads `!/configs/scraper_6p2.json\n` and `.gitignore` holds that text once (line 200). **No test run in r6** |
+| **attack s742a:** tests at `b7c5e93`, `package_s739a.diff` | 146 of 146 pass, peak 68 MB; old package 145 of 145; the new rule-1 test red in all 9 cases on the code before the fix (`tests_run.txt`) |
+| **attack s742a:** the repaired mutant line | each of the 173 mutants finds its text exactly once (`mutant_texts.txt`); 8 mutants run with the repair, 8 killed, `N-config-ignored` by `test_staging_is_ignored` (`mutant_repair_run.txt`). The whole list was not run again |
 | **r5:** tests at `53e23ae`, fresh tree, `package_s739a.diff` alone | 146 of 146 pass; peak 68 MB |
 | **r5:** `package_s722a.diff` on the same base, before any change | 145 of 145 pass |
 | **r5:** the new tests on the code before the fix | `test_a_stored_draw_is_never_rechecked` red in all 9 cases; the two tests for draws that are not stored pass there too, so that behaviour is unchanged |
@@ -134,9 +159,12 @@
    when the official page begins with the evening of the draw's day, or when a backup's page shows only later rows (l025a G4).
    U2 is not changed here. When no page shows the draw at all, U4 judges instead: it checks the session itself, and whether the
    page reaches back to the draw only for a page whose settings have no first date, that is the official page (limit 20).
-7. **After the release (G7),** a changed row is not looked at and not written down: rule 1. The record stays as it was at the release.
-   Each run lists the record folder's file names and opens no record of a stored draw.
-8. **A site that first differs after the release** starts no record and no notice; neither U2 nor U4 compares stored draws.
+7. **After the release (G7),** a changed row is not looked at and not written down: rule 1. The record stays as it was at the release,
+   except in the case of limit 27. Each run lists the record folder's file names and opens no record of a draw that was stored when the
+   run began. A release that lands while a dry run is fetching is not seen by that run: it still compares those draws and adds lines to the
+   dry run's own records (attack s742a B1).
+8. **A site that first differs after the release** starts no record and no notice; neither U2 nor U4 compares stored draws. The one
+   exception is a dry run that was already fetching when the release landed (limit 27).
 9. **Damaged mark files** (corrected by l025a G2): a waiting notice in a `--stage` mark file stops every `--stage` run with 4 if the
    writer's call cannot take it, and a changed floor log is then not told; if the writer only refuses it, runs go on and end with 5.
    A damaged `after_stage.json` ends with 2, 4 or 5, or is taken as empty. Dry runs use their own marks.
@@ -158,7 +186,10 @@
 
 15. **G1:** a read that shows some draws closes the older intent also for draws it does not show. REV9 7.1 accepts this.
 16. **G8:** if a run dies between the private record and its step record, the sha256 is missing unless a later run reads a page that covers the draw
-    before the draw is released. After the release no run names the record again.
+    before the draw is released. After the release no run names the record again. **After a hand-over there is no such run: the sha256 stays
+    missing** (attack s742a G2, run P10: 0 of 4 records named by any step record; before the fix 4 of 4). While a candidate waits, every
+    `--stage` run stops with 3 before it names anything, and after the release no run compares the draw (rule 1). So the "unless" above
+    cannot happen when the run died after its hand-over. This follows from rule 1; the code is not changed.
 17. **N2:** `--compare` prints whatever a report file holds in place of a draw key.
 18. **N3:** when U3 refuses, the run ends with 2 but its report says code `OK`, result `REFUSED`.
 19. The notice file has mode 0664 here. The landed notice writer sets it; the file holds no value.
@@ -174,7 +205,10 @@
     both new draws handed over, run report written, the file's bytes unchanged (a list or an object as `source`, a line that is no
     JSON, a folder in its place). **For a draw that is not stored** a `source` that is a list or an object still ends every run that
     looks at the record with 4, after the requests, with nothing staged and no run report. A folder in its place gives 5, and the draws go
-    on. A line that is no JSON is skipped, rc 0. It takes a hand edit or another program (`probe_after.txt`).
+    on. A line that is no JSON is skipped, rc 0. It takes a hand edit or another program (`probe_after.txt`). **For a slot passed as never
+    drawn this does not end by itself** (attack s742a G3, `limits_new.txt`): such a slot is never stored, so no release ever ends the
+    check, and every run that covers it ends with 4 and hands nothing over; four daily runs gave 4, 4, 4, 4 and no hand-over. For a draw
+    still being decided it is as bad until someone repairs the file. It was so before the fix.
 22. **l025a G5, the `.damaged` copy** (r06): only the newest damaged list is kept. If it cannot be kept and a good entry is sent in
     the same run, the bad entry is gone without a copy. The code comment there says "it stays, and is skipped again".
 23. **l025a G6, the emptied outbox** (r07): if the emptied list of waiting notices in a mark file cannot be saved, the run says
@@ -184,16 +218,46 @@
     that nothing was staged; the candidate pointer does. With a changed log, if the run report cannot be written once after the
     hand-over, a version is staged but the report says `UNEXPECTED_ERROR`, failed, with no `stage_result`. Before the delta
     there was no report at all.
-25. **l025a G8, faults no test sees:** 13 faults planted by l025a in the lines of round 2 are seen by no test
-    (`faults_new19.txt`): L01 to L04, L07, L08, L10 to L15 and L19. L09 is caught since r5; the 13 were not run again. L03 (no early report once any file of the run is written) undoes half
-    of B1. For L07 and L08 l025a expects no wrong line.
+25. **l025a G8, faults no test sees:** **11** faults planted by l025a in the lines of round 2 are seen by no test (attack s742a N1,
+    `faults_l025a_rerun.txt`, `faults_L02_L19.txt`): L01 to L04, L07, L08, L12 to L15 and L19. Two of l025a's 13 are caught since r5: L10
+    (its old text is gone; the same fault in the new line is caught) and L11. L09 is caught since r5 too. L03 (no early report once any file
+    of the run is written) undoes half of B1. For L07 and L08 l025a expects no wrong line. **Three more faults of s742a stay green**
+    (N2, `faults_mine.txt`): a stored draw compared by value with the result only printed (A06); a stored draw's record opened and read
+    (A07); a row that one of lotterycorner's two pages shows called "no row" (A09). The code is right in all three.
 
 New in r5:
 
 26. **One mutant of the package does not run on this base.** `N-config-ignored` looks for `!configs/scraper_6p2.json`; main's line
     is `!/configs/scraper_6p2.json` since `53e23ae`. The mutant tool stops there, so a run of the whole list without names ends early. It was so
-    in r4 too. With the text fitted in a scratch tree the fault is caught (`test_staging_is_ignored`). Not changed: it is outside this order. The
-    repair is one character, a `/` after the `!`.
+    in r4 too. With the text fitted in a scratch tree the fault is caught (`test_staging_is_ignored`). **Repaired in r6:** the one `/` after the
+    `!` is in `package_u4_land.diff` (attack s742a, `mutant_list_repair.diff`). With it each of the 173 mutants finds its text exactly once;
+    s742a ran 8 mutants with the repair, all killed, not the whole list.
+
+New in r6 (attack s742a):
+
+27. **s742a B1, a release while a dry run fetches** (BREAK; before the fix: yes, the same). A run reads the released version once, at its
+    start, and uses that list to the end. A release takes the stage lock (`scripts/stage_release.py:315, 537`), not the scraper's run lock,
+    and a dry run is allowed while a candidate waits, so a release can land between the two. Run P3 (`paths_new.txt`): four draws with a
+    dry-run record, staged; the release lands at the dry run's first request. **Four draws that were stored by then were compared, their four
+    records opened, and all four got new lines**; rc 0, nothing said. The next run compared none. Reach: only a dry run, and only the dry
+    run's private records; no stored value, no hand-over and no candidate changed. `--stage` stops with 3 while a candidate waits, so this
+    path is closed there; a second program that stages and releases during a `--stage` fetch was not tried. The attacker classes it BREAK
+    because it breaks the owner's rule 1 with a run that shows it; it can also be read the other way, since the draw was not stored when the
+    run began. Reading the pointer again before the pages are compared would narrow the window, not close it. **Stated as a limit; the
+    advisor decides.**
+28. **s742a G1, no test holds rule 1 for a dry run** (before the fix there was no such rule in the code). With the filter active only in
+    `--stage` runs, all 146 tests stay green (A01, `faults_mine.txt`). The code is right today (P2); `test_a_stored_draw_is_never_rechecked`
+    runs only `--stage`. **No test would notice if the fix worked only in `--stage` runs.** The smallest action the attacker names: run the
+    test's nine cases in both modes. Not done here: no line of a test changes in this order.
+29. **s742a N3, a test that goes red by chance** (before the fix: yes; the test is unchanged). `test_marker_is_only_in_the_staging_files`
+    looks for the text `987` in files that hold random ids and digests. On the unchanged package: 7 red in 1,800 runs, about 1 in 260
+    (`flaky.txt`). **How a proof tells a chance red from a real one:** a chance red has an `AssertionError` that starts
+    `<re.Match object; span=(…), match='987'> is not false : a hidden text is on` and names `run_report.json` or `outcome_known.jsonl`
+    (the forms s742a saw); the `987` sits inside a random id or digest, which is new in every run. Only that `re.Match` form can be
+    chance. A message that shows a list of texts (a digest, the version id, a page's sha256 or `MUST-NOT-SHOW`) in place of a `re.Match`
+    is a real red. For the `re.Match` form, rerun the file alone once: green means chance, and the proof record keeps both runs; red
+    again in this test is treated as real. Two chance reds in a row come about once in some 68,000 runs. A real leak of the marker is the
+    same in every run, so it does not turn green on a rerun.
 
 ## Questions for Beta (2)
 
@@ -214,7 +278,7 @@
 | Point | The text | What is built |
 |---|---|---|
 | A bad owed entry (new) | The brief of this round: "Skip it, record it in `scraper_errors.jsonl` with an error code, go on" | Also taken off the list, so it is logged once; the old list is kept beside it, except in the cases of limit 22 |
-| A released draw's record (r5) | REV9 3.3: a changed row adds a line. The owner's source rule 1 of 2026-12-21: "Stored draws are never rechecked against any site and never rewritten." | Rule 1. The record is kept and gets no more lines |
+| A released draw's record (r5) | REV9 3.3: a changed row adds a line. The owner's source rule 1 of 2026-12-21: "Stored draws are never rechecked against any site and never rewritten." | Rule 1. The record is kept and gets no more lines, except in a dry run's own records when the release lands during its fetch (limit 27) |
 | A failed first run (G9) | REV9 7: it "writes nothing except the redacted request log, the run report and the intent line". REV9 5.5: the marks move "at the end of each trial", which comes before the first request | Also left: three marks, `first_run.json` and lock files, all written before the first request. Nothing of a page is in them |
 | `--config` and `--root` (G5) | REV9 12: the committed settings | Both options are additions. `--stage --config OTHER` runs, and the record names OTHER |
 | Approval sha256 in the `RESOLVED` line (G6) | REV9 5.5: there and in the step record | Only in the step record: the landed notice writer refuses every digest |
@@ -283,3 +347,14 @@
 - No commit, push, branch or stash. No network and no ssh. No real dataset, pointer, draw, ledger or key file was opened. No read
   or command was refused, and nothing was killed for memory. In the worktree I wrote only under `docs/drafts/u4_fix_beta_s739a/`.
 - A second slip: my first command also left a 16-byte file, `s739a_T`, with the name of my scratch folder, in the folder above the worktree. It is removed.
+
+## How I worked (r6, s747a)
+
+- First command `git rev-parse --short=7 HEAD`: `7495239`. Input check in `~/s747a_inputs`: `sha256sum -c --quiet SHA256SUMS_lead`, rc 0,
+  nothing printed.
+- No test, no python file of the repository and no program of the repository was run: a proof may be running on this machine. One
+  `git archive HEAD` tree in `/tmp/s747a_cVoy`, outside every repository; in it `git init`, `git apply --check`, `git apply` and
+  `git hash-object` (the `git init` so that `git apply` cannot be skipped by a repository above; no commit). Removed at the end.
+- No commit, push, branch or stash; no `git remote`, `config` or `clone`; no network and no ssh. No dataset, pointer, draw, ledger or key
+  file was opened. No read or command was refused; nothing was killed for memory. In the worktree I wrote only under
+  `docs/drafts/u4_landing_set_s747a/`.
```
