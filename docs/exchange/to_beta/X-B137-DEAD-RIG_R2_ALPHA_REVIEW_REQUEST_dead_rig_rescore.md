# X-B137-DEAD-RIG R2: Alpha review request, B137 fix rounds 3 and 4 (Beta R1's four LIVE points, F5, and Step 2's copy of the rig check)

## Prior record

**Searches run** (round 3, at `ffdec6d`; the first two repeated on `eb11b1b` for round 4, on `aafa0c0` for its completion and on `d1ec02e` for the last fix; every search below run again on `b6f5e60` for this request and again on `665e8b4`, main now, by s706a; the counts and line numbers are from the run on `665e8b4`):
- `grep -rlE 'B137|dead.rig|rescore.margin|X-B137' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/BACKLOG.md docs/LEADS.md docs/TODO_CONSOLIDATED.md`: one file, the to-do list.
- `ls docs/exchange/to_beta docs/exchange/from_beta | grep -i b137`: two files, the R1 request and the R1 review.
- `grep -n -E '^\| *B137 ' docs/TODO_CONSOLIDATED.md`: one row, `:409`. `grep -rn 'B208' docs/`: four lines, the to-do header `:7` and three copies of it (`docs/drafts/nw_landing_set_20261223/todo_edit.diff:10`, `docs/drafts/b156_landing_set_20261223/todo_edit.diff:7` and `:10`); all four say that B208 is not on the list, so the number is free. The to-do header `:23` (B195 to B199 reserved).
- `grep -rliE 'zero byte|NUL byte' docs/`: 11 files. The matching lines were read; none is about this reply reader.
- `grep -rlE 'B145|P-Q3'` over the files of the first search and `docs/exchange/`: two files, the to-do list (row `:417`) and `docs/exchange/from_beta/X-ONE-DATASET_R2_BETA_REVIEW.md`.
- Read: Beta's R1 review (`docs/exchange/from_beta/X-B137-DEAD-RIG_R1_BETA_REVIEW.md`, Positions and Q1, Q3, Q6, Q7,
  Q9); s556a's check (`CHECK_b137_r1.md`, `OWNER_POINTS.md`, its four probes); the owner's ruling of 3:56 PM
  (approving the 3:58 PM block, point 1); `READY_s543a.md` sections 3, "For the owner", "Limits".

**Documents that decide or record the subject:**
- Row B137 `docs/TODO_CONSOLIDATED.md:409`: the five recommendations accepted (owner 2026-12-11 12:11). Recommendation
  (1): "a rig on which other draws were seen: stop".
- RF:2565 (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, as cited by s556a): the limit is also a stop
  while the re-score runs. RF:2906-2908: round 2 was to be the last round.
- Owner 2026-12-22 3:56 PM: "B137: yes to one more fix round, all four points (Q1, Q3, Q6, Q9). ... This is the third
  round and is approved for these four points only." Q6 case (iii) "changes behaviour from before B137, so the Beta
  request names it as its own change with its own test, and the to-do gets its own row." Q1: "also make the option
  refuse a value that starts with `--`, so a hand-typed command cannot drop the dry run."
- Owner 2026-12-23 8:54 AM (round 4): "F3: agree with you. document the issue. F5: no- we fix now-we have too mant on the todo
  list already.F6 and F7:i agreee with you on both. #2 agree. #3 ok". F3, F5, F6, F7 are findings of Alpha's attack s567a on round 3.
- Advisor's ruling 2026-12-23 10:40 AM, under the owner's delegation (completes round 4). Step 2's copy: "choice A", copy the block. A line cut inside
  the hash: "if the characters received already differ from the expected hash at any position, it is a failed check (that is proof
  of other history, the same as a full wrong hash); if every character received agrees with the expected hash so far, it is 'no answer' and
  is handled as a silent rig is today. A login banner or any line that is not in the reply's format is not a reply line and is ignored as today."
- Advisor's ruling 2026-12-23 11:17 AM, same delegation (as attack s661a cites it): the stricter rule C is not built; the damaged character is a failed check.
- Advisor's ruling 2026-12-23 2:22 PM, same delegation: "B137, the two BREAKs: fix, not a limit. A damaged hash that ends in exit 0 with the rig's rows merged is
  the wrong pass this item exists to prevent, on the launch path. [...] a hash field that is not exactly the expected characters, a space included, is a failed check
  (the ruled rule already says so; the code does not). A test for it that is red today. The request states the comparison with rule C."
- Advisor's ruling 2026-12-23 4:48 PM, same delegation: "B137, the extra zero byte: a stated limit, in full, with the attacker's evidence (it cannot hide other draws; the old reader did
  the same), put to Beta in the same question as the two cut-line rules."
- Alpha's attack s691a on the last fix (`r4c_only.diff`): B1 (an extra zero byte in the right hash), G1 and G2 (this request's words, corrected here), N1 to N3.
- Row B145 `docs/TODO_CONSOLIDATED.md:417` and `docs/exchange/DEFERRED.md:48` (your X-ONE-DATASET R1 Q3): the subject of the last question, M1 item 36.
- Alpha's attack s661a on the completed round 4: B1 (a hash character damaged into a space or a line end), B2 (a login text that starts like a reply line).
- Alpha's attack s626a on round 4: A1 (Step 2's wrong pass), A2 (a line cut inside the hash) and a damaged character inside the hash.
- `docs/drafts/item7_v1/READY_STEP2_RECHECK_INPUTS_20261205.md:68-71`: the block is "inlined byte-identical in both scripts".
- The Q5 merge-read weakness: `docs/TODO_CONSOLIDATED.md:206` (the "multiset of seeds only" row).

| Item | Label |
|---|---|
| Q1, Q3, Q6 (i)(ii), Q9 fixes | ALREADY RECORDED as Beta R1 LIVE points; fixed here on the owner's word of 3:56 PM |
| Q6 (iii): a clean reply after a conflicting one now stops | NEW row B208 (a change to main's one-dataset guard); owner 3:56 PM |
| F5 (round 4): a reply line with a full sha256 and a cut name stops the run | ALREADY RECORDED (attack s567a; owner 8:54 AM); built here |
| Step 2's copy of the block made identical; its wrong pass (A1) | ALREADY RECORDED (s613a, s626a); ruling 10:40 AM |
| A line cut or damaged inside the hash (A2) | ALREADY RECORDED (s613a, s626a); ruling 10:40 AM |
| B1, B2: a hash damaged by a space or a line end; a login text that starts like a reply line | ALREADY RECORDED (s661a); ruling 2:22 PM |
| The stricter rule C, compared | ALREADY RECORDED (s634a; rulings 11:17 AM and 2:22 PM); question below |
| An extra zero byte in the right hash is accepted | ALREADY RECORDED (s691a B1); a stated limit by the ruling of 4:48 PM, which settles it against the wording of 2:22 PM; same question |
| A zero byte in place of the line end or the space next to the marker | NEW as a case (s701a); the same limit as a damaged marker, ALREADY RECORDED (`READY_b137_r4c.md` limit 3; s691a N1) |
| Item 36's question 0 | ALREADY RECORDED (row B145; your X-ONE-DATASET R1 Q3) |
| F3: a refused real start keeps the earlier result | ALREADY RECORDED (attack s567a); a stated limit by the owner's word |
| Q7: the one-ERROR-line claim narrowed | ALREADY RECORDED (Beta R1 Q7); text only |
| Q2, Q5 | not changed; Q5 ALREADY RECORDED (`:206`) |
| CHANGES A RULING | none; the third and fourth rounds have the owner's word |

**Not searched:** the host, ser8 archives, the private repository, the rigs, project files outside the repository,
`logs/e2e_session/` (git-ignored; the RF lines are as s556a cited them).

## What is under review

From Team Alpha (round 3 by s562a, round 4 by s613a, completed by s634a and s672a; this request corrected by s701a after attack s691a), 2026-12-23.
**Class.** Before commit: coordinator code (`scripts_coordinator.py`) and the launch path of runs that count (`run_step3_full_scoring.sh`, and now Step 2's `run_scorer_meta_optimizer.sh`), as in R1.
Base: built on `d1ec02ecf90452ad57f00c345e705af469f375f8`. Main is now `665e8b4d3be0a844cdf8df8539c74acdbad36d39`. Between the two, the commits up to `b6f5e60` changed only files in `docs/exchange/`; the two after it changed `docs/TFM_DECLARED_TEST.md`, `docs/TODO_CONSOLIDATED.md` (rows added, so its line numbers in this request are those on `665e8b4`), one folder under `docs/drafts/`, and B156's `scripts/proof_lane.py`, its policy file and five test files. None of them is a file of the package, and the package applies to `665e8b4` cleanly. The package, its last part and `READY_b137_r4c.md` are in `docs/drafts/b137_r4c_20261223/` in the review clone `~/tfm_worktrees/b137-beta-r2-20261223` on VM101: HEAD `d1ec02ecf90452ad57f00c345e705af469f375f8`, no remote; the package is applied and not committed. That folder is not on main. Its `logs/` folder is git-ignored and is there as plain files. The earlier papers
and probes named below (s556a, s567a, s543a, `r3_only.diff`, `ATTACK_s626a.md`, `ATTACK_s661a.md`, `ATTACK_s691a.md`) are not in that folder.
Under review: the cumulative package `package_b137_r4c.diff` (sha256 `cc710ad8cab50877f1cca5b5f62d83a2c7a1f650d3fd5ae97431e30795e88df1`). Its last part alone is `r4c_only.diff` (on top of
`package_b137_r4b.diff`, which attack s661a read).
Beta's review is not binding and does not approve; the owner decides (owner rulings 2026-11-11). Nothing here
measures hit rate.

## Read this first: the package now changes Step 2's launch path

**`run_scorer_meta_optimizer.sh` (Step 2) was not in the package you reviewed. It is now.** Step 2 and Step 3 each hold a copy of the block
that asks every rig for the sha256 of its copies just before the jobs go out (`ramdisk_use_recheck`). `R-SAME` in
`tests/test_step2_recheck_inputs_s109f.py` requires the two copies to be identical. Rounds 3 and 4 changed Step 3's copy only. The
block is now copied into Step 2: eleven lines change (`:335`, `:337`, `:339`, `:343`, `:347`, `:348`, `:352`, `:354`, `:356`, `:357`, `:359`), nothing outside the block,
639 lines before and after.

**Correction.** Round 3's READY listed that test file as "red on main too, with the same names". **That was wrong.** On main only
`I-RUNTREE` is red (it needs a run folder that the test machine does not have). `R-SAME` is green on main, and round 3 turned it red. Round 4 found
this. With this package it is green again.

What changes in Step 2, each time from "the rig is given jobs" to "the rig is left out" (if it is localhost, Step 2 stops before any job):

| Reply of the rig, before the jobs | Step 2 on main | Step 2 now |
|---|---|---|
| cut right after `S109F_SHA `, or right after a sha256 and its space | bash error in the reader, nothing printed, read as "copies match" | left out |
| two lines for one file, other draws first, then the right sha256 | given jobs | left out |
| complete and right, plus an extra line that holds 64 hex characters (a login text) | given jobs | left out |
| complete and right, plus an extra short line that starts with `S109F_SHA `, after the probe's first line (`S109F_READY`) | given jobs | left out |

A short line of that last kind BEFORE the probe's first line (a login text) is ignored, as on main.

The first row is a wrong pass on main (attack s626a, A1). Step 3's copy on main has it too.

## What changed when round 4 was completed (r4b, then r4c_only.diff)

- **Step 2** `run_scorer_meta_optimizer.sh:274-431`: Step 3's block, copied (see "Read this first").
- **The hash rule** `run_step3_full_scoring.sh:730`, and the same line in Step 2 (`:352`). A line that starts with `S109F_SHA `, holds no
  64 hex characters in a row, and in which what follows the marker is not exactly the beginning of the expected sha256, is listed as
  `<dir>: sha256 X (cut or damaged, and not how the source's Y goes) in a reply line that is incomplete or unreadable`. Round 3's code reads
  this as other bytes: `mismatch`, exit 3, kept across tries.
- **What still counts as cut.** Only the line in which the reply broke off, with no space and no line end after the characters, and all of them right (or
  none arrived): no answer. A short sha256 followed by a space, a file name or a line end is damaged, also when all its characters are right. To see a line end
  that is the last byte received, the reader puts a mark after the reply (`:717`, `:721`, read at `:725`); the exit code is kept.
- **Text before the reply.** The probe's first line is `S109F_READY`, `S109F_NOREADY` or `S109F_NODIR`. A line before it is neither counted nor
  evidence (`:726`), unless it holds 64 hex characters in a row. When no first line arrives at all, every line that starts with the marker still counts.
- **Which hash is expected.** A line with a whole file name: that file's. A line cut before its name: the probe prints one line per
  file in a fixed order, so the reader counts the lines (`S109F_SHA` or `S109F_MISSING`) and takes the file at that place (`:713`, `:715`, `:730`).
- **Tests** `tests/test_b137_fix_r4c.py` (new, 55 cases, 11 of them mutants) for B1 and B2. `tests/test_b137_fix_r4b.py` (new, 57 cases, 13 of them mutants). In `tests/test_b137_fix_r4.py` three cases that asserted the old answer now use
  the right hash, and the every-position test expects the new line. The last fix (`r4c_only.diff`) also changed older cases that asserted the old answer. In `tests/test_b137_fix_r4b.py`: two cases, an empty
  hash field with a whole name and 63 right characters with a whole name, are now failed checks; the anchors of eight mutants follow the new code; and the group `named` also checks which file's hash the message
  names. In `tests/test_b137_fix_r4.py`: `len63` (63 right characters and a whole name) now has that line before the probe's first line, because after it the line must stop.

## What changed in round 4 as s613a delivered it

- **F5** `run_step3_full_scoring.sh:730` (the reply reader of `_ramdisk_recheck_node`). A line is whole when it is
  `S109F_SHA <64 lower-case hex> <an expected file name>`. Any other line that holds 64 hex characters in a row is
  listed as `<dir>: sha256 X in a reply line that is incomplete or unreadable` (`:735` for a reply that did not end,
  `:737` for a complete one). The text carries `: sha256 `, so round 3's code reads it as other bytes: `mismatch`, exit 3,
  kept across tries, not cleared by a later clean reply. `:1023` adds "or the reply was incomplete or unreadable, which
  counts the same" to the ERROR line. In the same reader, a later line for the same file no longer hides other bytes.
- **F6** the racing mutant `r2_watcher_margin` is retired (`tests/test_b137_fix_r2.py`, note in its place).
- **F7** `tests/test_b137_fix_r4.py` holds the F5 tests and the attack's tests for five round-3 guards.

## What changed in round 3 (r3_only.diff)

Every shell change sits on an existing line, so no line of `run_step3_full_scoring.sh` moves (the pinned
references of `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py`, lines 118 to 1080, stay exact; the
file is 1650 lines in the tree you reviewed, after round 3 and after round 4; 1566 on BASE).

- **Q1** `run_step3_full_scoring.sh:102` (the early scan, on the `;;` line of its `--dry-run` case):
  `--rescore-margin-s` is now a two-word option there. A missing value, an empty one, or one that starts with `-` is
  refused: exit 2, one line `ERROR: [B137] Step 3 refused: --rescore-margin-s needs a number of seconds, got the
  option '--dry-run' ...`. This runs before the lock, the trap and every removal. The main parser is not changed: it
  never sees a missing, empty or `-` value. A value that is not a number (`abc`) is refused only by the coordinator, at the
  re-score (exit 3). These are still two parsers; they agreed on 4000 random argument lists (attack s567a).
- **Q3** `scripts_coordinator.py`, re-score path only. `:1399-1402` the deadline is fixed at `t_run`, before the plan
  is written (`t_run + stop_in`, that is coordinator start + time left − margin); `:1410` the timer counts to it
  (`deadline − now`, taken after the plan). `:1613-1623` `_past_rescore_deadline()`: True once the deadline has
  passed, and it then sets the stop. `:1651-1653` checked before a job starts; `:1659-1662` a job that ends after
  the deadline is not taken (`success=False`, the re-score is recorded as overran). `:1645-1648` and `:1693-1696`
  the two stagger waits use `stop.wait(...)` while a re-score stop exists, so the stop ends them; outside the
  re-score they are `time.sleep` as before. The line `if self._rescore_stop is not None and
  self._rescore_stop.is_set():` before a job start is kept as it was (an existing mutant anchors on it).
- **Q6** `run_step3_full_scoring.sh`. `:734` `_ramdisk_recheck_node`: after the `UNAVAILABLE` line, each requested
  name whose reply held a full 64-hex digest different from the source is listed as
  `<dir>/<name>: sha256 X != source Y (in a reply that did not end, exit N)`; a digest cut inside its 64
  characters was not evidence in round 3 (now it is when its characters differ, see above).
  `:999-1000` the retry loop keeps such lines across tries (`R3_CONFLICT`). `:1004` cases (i) and (ii): when the
  last try still has no complete answer but other bytes were seen, the answer is those lines, so the rig is a
  `mismatch` (stop, exit 3), never `no_answer`. `:1017` case (iii), its own hunk: see Q6-iii below.
- **Q9** `utils/step3_results.py:252-253`: each discarded rig's WARNING lists the re-scored jobs that are in its own
  `discarded[].jobs`.
- **Tests** `tests/test_b137_fix_r3.py` (new: 24 cases, 13 tests and 11 mutants); `tests/test_b137_dead_rig.py:1179-1180`, one
  mutant's expected words (see Q3).

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1 (dry run).** With an existing fresh pair, `--rescore-margin-s --dry-run` (rigA set to die after its jobs) now
gives rc 2, no ssh or scp call, no job, and the pair's bytes unchanged (s556a's probe rerun on the final tree; and
`test_q1_bad_margin_refused_before_anything`, also for an empty value, the option as the last word, and `-5`). The
two dry-run controls stay dry runs. Is refusing every value that starts with `-` right, given that the registry's
bounds (0 to 1800) admit no such value? It also means a negative margin typed by hand is now refused by the shell
(your Q8 note on `-1` under no limit is about the coordinator and is not changed).

**Q3 (deadline and staggers).** Measured on the final tree (and red on the reviewed package, same tests):
`test_q3a_stop_comes_at_the_deadline` (a 0.8 s plan write; the stop came 0.81 s after the deadline before, now
within 0.4 s); `test_q3a_no_job_starts_after_the_deadline` (before: the job started 0.23 s after it; now not
started, overran); `test_q3a_a_job_ending_after_the_deadline_is_not_taken` (before: taken, `overran` false; now
not taken, overran); `test_q3b_no_stagger_sleep_after_the_stop` (before: 17.06 s for an 11 s stop; now under
13.5 s). `test_q3_first_pass_staggers_unchanged` passes on both trees, and `check_no_dead_rig_as_base` (the first
pass byte for byte against `f7546c4`) passes. Two things to check: (a) the fit check before the plan still uses
the time left as passed, not less the coordinator's own time before the re-score; we did not change it (your
"recalculate remaining time after setup") because the stop now holds at the deadline either way, and the ruling
names these four points only. Its cost, in a virtual clock (attack s567a): with 7200 s left and a 180 s margin, a re-score
estimated at the whole 7020 s is admitted; a set-up over about 3 s then loses all of it (exit 3). Is that acceptable? (b) Mutant `r2_watcher_margin` (round 2, removes the margin) was
killed in two of three runs by the builder, and survived 2 of 6 runs in the attack: the stop is now punctual, so without the margin it
races WATCHER's kill at the same second. Its anchor is now also killed by a unit mutant that does not race
(`r3_q3a_margin_in_deadline`), so round 4 retires the racing one (owner: agreed). The round-1 mutant `s432_timer` is still killed, but by "took" (the job ran to its
end), not by "'overran'": the job that ends after the deadline now marks the overrun itself. Its expected words
were changed with a note (`tests/test_b137_dead_rig.py:1179-1180`). Is that the right reading?

**Q6 (i), (ii) (B137's own case).** The five cases of your table, rerun with the same scripted ssh:

| Reply of rigA after the jobs | BASE `ffdec6d` | reviewed s543a | final |
|---|---|---|---|
| A. conflict, END, exit 0 (control) | rc 3, mismatch | rc 3, mismatch | rc 3, mismatch |
| B. conflict, cut, then silence twice (i) | rc 3, "no answer" | **rc 0**, re-scored, fresh | rc 3, mismatch, no aggregate, no record |
| C. conflict and END, exit 255 every try (ii) | rc 3, "no answer" | **rc 0**, re-scored, fresh | rc 3, mismatch, no aggregate, no record |
| D. conflict, cut, then a clean reply (iii) | **rc 0**, rig accepted, fresh | **rc 0**, rig accepted, fresh | rc 3, mismatch, no aggregate, no record |
| E. silence throughout (control) | rc 3, "no answer" | rc 0, re-scored (B137 as designed) | rc 0, re-scored (as designed) |

Note for B and C: BASE stopped them too, but as "no answer"; the final tree stops them as a mismatch (the reason
names other draws). Is a full 64-hex digest in a reply that did not end the right line between evidence and noise?

**F5 (round 4).** Round 3 lost a full conflicting digest when the cut fell in the file name: then silence gave rc 0 and a
re-score, then a clean reply gave rc 0 and the rig's own results. Both now stop (rc 3, no aggregate, no record), at every cut
position from the end of the digest to the last character of the name, and for a damaged byte in the name. The rule is about the
line, not the digest: the RIGHT digest with a cut name also stops the run. Is that sound? 
**The hash rule (rulings 10:40 AM and 2:22 PM).** On round 4 as s613a delivered it, a line that had begun to show other draws, then a clean reply, gave rc 0 and the rig's own
results. Now rc 3. A cut line whose characters all agree is still no answer. Four things to check: (a) is counting lines a sound way to know which
file a cut line is about? A line too many has no expected hash and fails the check. (b) One damaged character inside a RIGHT hash also stops the run,
because it differs; a space or a line end in its place counts the same. (c) Other draws are missed when the cut comes before the first differing character: always when no character
arrived, about 1 time in 16 after one character, 1 in 256 after two. (d) A short line with only right characters inside a complete reply (30 characters, then the
next line) now stops the run too; before the last fix the rig was discarded and re-scored.

**The ruled rule against rule C, and the zero byte (one question).** Rule C is the stricter rule that was considered and not built: stop whenever a line that starts with `S109F_SHA ` is not whole. By
comparing the two rules (C was never run), they differ in the first three rows and the last row of this table:

| Reply line after the jobs | Ruled rule (built) | Rule C |
|---|---|---|
| the reply broke off inside the hash, every character received is right | goes on: asked again; a clean answer counts, silence means discarded and re-scored | **stops** |
| the reply broke off right after `S109F_SHA `, no character arrived | goes on, the same | **stops** |
| a login text that starts with `S109F_SHA `, before the probe's first line | goes on: ignored | **stops** |
| cut or damaged inside the hash, a character differs (a space or a line end included) | stops | stops |
| whole hash, file name cut or damaged | stops | stops |
| a line that does not start with `S109F_SHA ` but holds 64 hex characters in a row (a login text, or a whole hash behind a damaged marker) | **stops** (the F5 rule) | not stopped by C as worded |

The last row is the one kind of reply we know of that the ruled rule stops and C, as worded above, does not: C looks only at lines that start with the marker. If C were built together with the F5 rule, that row would
be the same for both. What C would add against a wrong pass is case (c) above: other draws, cut before the first differing character, and then a clean
answer; the ruled rule merges that rig's rows. What C would cost: a healthy rig whose connection drops inside the right hash ends the whole Step 3 run, which B137 would
otherwise finish. How often either happens on real rigs is not known. Alpha recommends the ruled rule.

The zero byte, a stated limit: **an extra zero byte anywhere in the reply is dropped by bash and not seen, so the right hash with a zero byte added is accepted as the right hash.** The ruling of 2:22 PM, as worded ("not exactly the
expected characters"), would make it a failed check; the ruling of 4:48 PM makes it a stated limit. Attack s691a's evidence, copied:

> Bash drops zero bytes from a captured reply before the reader sees it. So the right hash plus one zero byte reads as the right hash.
>
> | Reply after the jobs | Full Step 3 run |
> |---|---|
> | complete, right hash with a zero byte after character 30 | **exit 0, `matched`, rows merged** |
> | 30 right characters and a zero byte, cut; then clean | **exit 0, `matched`, rows merged** (this one is a stated limit) |
> | complete, right hash with a zero byte **in place of** character 31 | exit 3, `mismatch` |
>
> - The reader accepts it at all 65 places in the field, in both files' lines and in both scripts. r4b does the same.
> - **What it costs:** in my cases with a whole line, never a wrong pass. Removing an added zero byte gives back the characters the rig sent, so a hash of other draws still differs and still stops.

- **Why bash drops it.** The reader captures the reply with `out=$(...)` (`run_step3_full_scoring.sh:717`, `:721`), and a bash variable cannot hold a zero byte. It is gone before any rule reads the line, so rule C would accept a whole
  line with an added zero byte too.
- **The old reader did the same.** "r4b" above is the package before its last fix. Main's reader does it too: one zero byte added at each of the 213 places of a complete right reply was accepted 213 times out of 213, in both scripts,
  on main, on r4b and on this package (s701a, the reader alone).
- **It cannot hide other draws, for a zero byte that was ADDED.** Without it, the reply is the one the rig sent. With other draws in the reply, one zero byte added at every place gave a stop every time on this package: 213 of 213 for a complete
  reply, 107 of 107 when it broke off after the train line, 53 of 53 when it broke off after 30 characters.
- **What that does not cover.** A zero byte that REPLACES the line end before the marker, or the space after it, spoils the marker. When the reply breaks off there, fewer than 64 characters of other draws behind it are ignored, and a clean answer after that is accepted: exit 0,
  the rig's rows merged (s701a, full Step 3 runs). Any other damage at those two places does the same; it is the marker limit (limit 4), not a new one. A whole hash there still stops.

The other way out is to turn zero bytes into a visible character before the capture. It touches the launch path again. Alpha recommends the stated limit. **Is the ruled rule the right choice, or does case (c) call for C? And may the zero byte stay
a stated limit under the rule you prefer?**

**Step 2.** Is there a reply, or a caller, for which the copied block makes Step 2 worse than main?

**Q6-iii (a change to main's one-dataset guard, its own change, row B208).** Before B137, on main, case D was
accepted: a reply that held other bytes but did not end, then a clean reply, made the rig "matched" and merged its
own results. Now a complete answer after a try that showed other bytes does not clear them: the rig is a mismatch
and the run stops (exit 3). The hunk is the `fi; if [[ -n "$R3_CONFLICT" && " mismatch no_answer " != *" $R3_VALUE
"* ]]; then ...` line at `run_step3_full_scoring.sh:1017`, on its own in the diff. Its own test:
`test_q6_iii_a_clean_reply_after_a_conflict_does_not_clear_it` (red on the reviewed
package, green now; on BASE s556a's probe gives rc 0, the test itself was not run there). Its own mutant: `r3_q6_iii_clean_after_conflict`. The same applies when the later answer is
`ready_gone` or `copies_gone` (tests in round 4) or `rewritten` (by reading only). Is this the right change, and is anything else on main's guard path
affected by it?

**Q9 (warnings).** Two rigs discarded together: each WARNING now names its own jobs and count, and none of the
other rig's (`test_q9_two_rigs_each_warning_its_own_jobs`, check_two_rigs_dead's setup). A unit case adds a third
rig in the same re-score entry with no job outstanding: "0 job(s) were re-scored on localhost." with no list
(`test_q9_unit_own_jobs_and_zero_jobs`). Any objection?

**Q7 (narrowed, text only).** The claim of round 2 is narrowed to: "Each handled re-score refusal or stop gives one
`ERROR:` line, from the shell; other exit-2 paths of the coordinator (profile, set id) can still print their own."

**Item 36, question 0.** This question belongs to M1 item 36 (row B145, `docs/TODO_CONSOLIDATED.md:417`, a job file of its own for each Step 3 run), not to B137.

0. **Is B145 still wanted at full size, given the s295a lock?**
   - (a) Build as drafted: a per-run file, a verified read in the coordinator and the merge, and two hashes.
   - (b) Shell-only, per the original 15-line sizing: a per-run file plus a re-hash after the jobs. The coordinator open stays unchecked.
   - (c) Do not build now. Narrow B145 to writers that ignore the lock, and retire or lock the old producers under `docs/TODO_CONSOLIDATED.md:208`.

   Recommend (a) if counted runs must hold against any writer, otherwise (b).

## Stated limits

1. Nothing here measures hit rate. All runs are synthetic: fake ssh/scp, CPU worker, no rig.
2. Q3: the fit check is unchanged (see Q3 (a)). The deadline check and the stop are the guarantee.
3. F3 (owner's word: a stated limit): "A real Step 3 start refused for a missing, empty or option-like `--rescore-margin-s` (exit 2)
   changes nothing: the earlier aggregate and its history record stay. Exit 2 from this refusal does not mean the old result was removed."
4. Q6, F5: a line in which the reply broke off inside the digest is still read as no answer when every character received agrees with the expected one. A zero byte anywhere in the
   reply is dropped by bash and not seen (in full under "The ruled rule against rule C, and the zero byte"). If the marker `S109F_SHA ` itself is damaged, or the line end before it, a digest of fewer than 64 characters behind it is ignored. A text that starts like a file line still stops the run when it comes
   after the probe's first line, or when the reply breaks off before that line. Any line holding 64 hex characters in a
   row that is not one of the expected lines stops the run, also if something else on the rig printed it (a login text, for example).
5. Not changed: Q2 (the pid-reuse comment), Q5 (`docs/TODO_CONSOLIDATED.md:206`), Q8, round 2's limits.
6. Proof of round 3, on `ffdec6d`: 58 suites in NEW. Reds that are not red on BASE by name, three: `tests/test_step2_recheck_inputs_s109f.py`
   `R-SAME` (green on BASE; round 3's READY wrongly said red on main too; green again now); `scripts/todo_landing_check.py`
   C1 (the to-do rows are applied at landing) and `tests/test_watcher_applied_record.py` N12 (red under load; 44 passed when
   rerun alone). Now, on `d1ec02e`: only the suites listed in `READY_b137_r4c.md`; the landing proof is still to run.
7. Six Step 2 suites cannot give a full answer on the machine used and must run on VM101; READY_b137_r4c.md lists them ("Suites").
8. Attack s661a read the completed round 4 except its last fix (`r4c_only.diff`). Attack s691a then read only that fix: one break (the zero byte, now a stated limit), two gaps in this request's words (corrected) and three small points.
