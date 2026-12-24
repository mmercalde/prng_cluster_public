BREAKS FIXED: 2 of 2

# READY s672a: B137 round 4, the two BREAKs of attack s661a fixed

Base: d1ec02ecf90452ad57f00c345e705af469f375f8 (worktree HEAD checked first: equal to BASE_SHA).
Proof and scratch folder: `~/s672a_scratch/` on the Kamrui. Remove at landing.
STOPPED-MEMORY: none.

A sha256 field damaged by a space, or by a line end, now stops the run; before, Step 3 ended with exit 0 and merged the rig's rows.
A login text that starts like a reply line no longer stops the run. The fix is in the reply reader only, the same text in Step 3 and Step 2; `R-SAME` is green.
**Still to do:** the attack that reads only this fix, then Beta round 2, then the VM101 suites and the landing proof.

2026-12-23, Kamrui, CPU only. Team Alpha builder. No commit, push, branch, pipeline, GPU, rig, ssh or network; every rig, ssh and reply is a stub.
**Nothing here measures hit rate.** `SHA256SUMS_lead`: 57 of 57 OK.

## Prior record

**Searches run:** `grep -rlE 'B137|dead.rig|rescore.margin|X-B137'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`,
`docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/TODO_CONSOLIDATED.md` (one hit, the to-do list); `b137` in the file names of
`docs/exchange/to_beta`, `docs/exchange/from_beta` and `docs/drafts`; `ramdisk_use_recheck|_ramdisk_recheck_node|S109F_|R-SAME` and `B208` in `docs/`.

**Documents that decide or record the subject:**
- Row B137, `docs/TODO_CONSOLIDATED.md:407`, answer 1 of 2026-12-11: "a rig on which other draws were seen: stop".
- The advisor's rulings of 2026-12-23 under the owner's delegation: 10:40 AM and 11:17 AM as quoted in the inputs, 2:22 PM in my brief: "a hash field that is
  not exactly the expected characters, a space included, is a failed check".
- Beta R1, `docs/exchange/from_beta/X-B137-DEAD-RIG_R1_BETA_REVIEW.md` Q6.
- `docs/drafts/item7_v1/READY_STEP2_RECHECK_INPUTS_20261205.md:68-71`: the block is the same in both scripts, pinned by `R-SAME`.
- `READY_b137_r4b.md` (s634a) and `ATTACK_s661a.md`: in the inputs, not on main.

| Item | Label |
|---|---|
| B1, B2, G1, G2 | ALREADY RECORDED (s661a); B1 and B2 built on the 2:22 PM ruling |
| A line before the probe's first line is not a reply line | **NEW** (how B2 is built) |
| A short sha256 is "cut" only in the line where the reply broke off | **NEW** (how B1 is built; see "One consequence") |
| CHANGES A RULING | none |

**Not searched:** the host, ser8 archives, the private repository, the rigs, `logs/e2e_session/` (not in this worktree; rulings read as quoted), and the papers of
s556a, s562a, s567a and s626a (not in the inputs).

## Reproduced first

On `d1ec02e` plus `package_b137_r4b.diff` (applies with no hand change), with the attack's own scripts. Its unit output is the same as the attack's log, line for line.

| Attack's full Step 3 run | r4b | with this fix |
|---|---|---|
| B1: other draws, first character a space, then a clean answer | exit 0, `matched`, own rows merged | exit 3, `mismatch` |
| B1: the same with a line end | exit 0, `matched`, own rows merged | exit 3, `mismatch` |
| B1: the same with a space, then silence | exit 0, `no_answer` | exit 3, `mismatch` |
| B1: right draws, character 31 a space, then a clean answer | exit 0, `matched`, own rows merged | exit 3, `mismatch` |
| B2: text `S109F_SHA is my name`, then the right reply | exit 3 | exit 0, `matched` |
| B2: text `S109F_MISSING x`, then 30 right characters, cut; then clean | exit 3 | exit 0, `matched` |

The attack's byte table (every other byte value at characters 1, 2, 31 and 64; a space at all 64): r4b lets a space, a line end and a zero byte through; now nothing gets through.

## The fix

Line numbers are Step 3's (`run_step3_full_scoring.sh`); Step 2's are in brackets (`run_scorer_meta_optimizer.sh`). The numbers are the same before and after: both files keep
their length (1650 and 639 lines).

**B1**, `:717`, `:721`, `:725`, `:730` [`:339`, `:343`, `:347`, `:352`]

| | Rule for a line that starts with `S109F_SHA ` and holds no full sha256 |
|---|---|
| before, `:730` | compared the text up to the first space: `"$want" == "$got"*` |
| after, `:730` | no answer only if the reply broke off in this line **and** everything after the marker is the beginning of the expected sha256: `"$eof" -eq 1 && "$want" == "${line#S109F_SHA }"*`; anything else is a failed check |

Bash drops line ends at the end of a captured output, so a line end as the last byte was invisible. The reader now puts a mark behind the last byte (`:717`, `:721`) and takes it off
again (`:725`). The exit code is passed through unchanged.

**B2**, `:713`, `:726`, `:732` [`:335`, `:348`, `:354`]. The probe always prints `S109F_READY`, `S109F_NOREADY` or `S109F_NODIR` first. When that line arrives, the line count and the findings
from short lines before it are cleared, once. Before, every line that started with the marker counted. A line that holds 64 hex characters still counts wherever it stands (F5, unchanged).
If no first line arrives, nothing is cleared, so a damaged first line hides no evidence.

**One consequence to know.** A complete reply whose train line has 30 right characters and then simply ends was `copies_gone` (rig discarded, jobs re-scored, exit 0). It is now a
failed check, exit 3. The attack's table lists exit 0 as ruled for it (`short_line_complete`). I read the 2:22 PM ruling the other way: that line was not cut by a broken reply, and
its field is not exactly the expected characters. Telling it apart from a line end put in place of character 31 would need a further rule about the next line, which I did not add. The stop is on the safe side, and it is in the request (question (d)).

## Tests

`tests/test_b137_fix_r4c.py` (new): 55 cases. On r4b's code: 39 failed, 16 passed. With the fix: 55 passed.

| Tests | r4b | fix | What breaks if the rule is broken |
|---|---|---|---|
| B1, full Step 3 runs: 4 | red, `rc 0, rigA matched` (3) and `rc 0, rigA no_answer` (1) | green | a rig that showed other draws is accepted and its rows are merged |
| B2, full Step 3 runs: 2 | red, `rc 3, rigA mismatch` | green | a healthy rig with such a login text costs the whole run |
| the reader, 15 groups on both scripts: 30 | 20 red | green | each kind of damage, at all 64 positions for a space and a line end; the other 10 are controls |
| before the jobs, 4 cases on both scripts: 8 | 2 red (the login text) | green | Step 2 leaves out a rig that main gives jobs to |
| mutants: 11 | red (their code is not there yet) | all 11 killed, each by its own group | |

**Changed in the older files, because they asserted the old answer:**
- `tests/test_b137_fix_r4b.py`: two cases (an empty field with a whole name; 63 right characters with a whole name) are now failed checks. The anchors of 8 mutants follow the new code. The group
  `named` also checks which file's sha256 the message names, so the mutant `name_not_used` is still killed. 57 passed.
- `tests/test_b137_fix_r4.py`: the case `len63` had 63 right characters and a whole name, which now stops. It now has that line before the probe's first line, so it still goes on and still kills
  its mutant. 47 passed.

## Suites

One file at a time under one 4 GB limit, 8 GB available before each; pytest files split into four parts side by side inside that limit.

| File | Without the fix (r4b's code) | With the fix |
|---|---|---|
| `tests/test_b137_fix_r4c.py` | 39 failed, 16 passed | 55 passed |
| `tests/test_b137_fix_r4b.py` (as changed here) | 12 failed, 45 passed: the two changed cases on both scripts, and 8 mutants whose code is not there | 57 passed |
| `tests/test_b137_fix_r4.py` (as changed here) | 47 passed | 47 passed |
| `tests/test_b137_fix_r3.py` | - | 24 passed |
| `tests/test_b137_fix_r2.py` | - | 82 passed |
| `tests/test_b137_dead_rig.py` | - | 94 passed |
| `tests/attack_s438a/test_attack_s438a.py` | - | 19 passed, 2 expected failures |
| `tests/test_step3_history_guard.py` | - | 139 passed |
| `tests/test_s50c_c5_c1.py` | - | 8 passed |
| `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` | - | 11 passed |
| `tests/test_s297a_run_dir.py` | - | 8 passed |
| `tests/test_step23_runtree_endpoints_build.py` | - | 73 passed |
| `tests/test_step2_provenance.py` | - | 13 passed |
| `tests/test_item4b_input_binding.py` | gates 35/35, mutants 33/33 | the same |
| `tests/test_step3_stale_chunk_repro.py` | 15/15 | 15/15 |
| `tests/test_step2_recheck_inputs_s109f.py` | red: `I-RUNTREE` only | **`R-SAME` green** ("blocks identical: True (158 lines)"); red: `I-RUNTREE` only |
| `tests/test_s57f_step23_fixup.py` | 18 errors, 7 passed | the same 18 names |
| `tests/test_step23_auto_proof.py` | 13 failed, 8 passed | the same 13 names |
| `tests/test_step23_runtree_endpoints_proof.py` | 12 failed, 7 passed | the same 12 names |
| `tests/test_item4_step2_reach.py` | 77/80; red `G1.step5_off_log_identical`, `G9.c1_suite`, `G9.c2_suite` | the same |

"-": not run without the fix here, because the file did not change; s661a ran these files on r4b with the same counts. I did not trace the reds that are the same without the fix;
`I-RUNTREE` needs a run folder this machine does not have. **Still to run on VM101** (as in s634a's READY): the last four files, `tests/test_step2_launcher_c1.py` and
`tests/test_step2_b17_results_tree.py`.

**The attack's files with the fix** (they assert nothing; they print): `e2e_s661a.py`, 21 of 23 runs "as ruled" by its own table. The two others are `short_named_complete` (exit 3 on main, on r4b and
now) and `short_line_complete` (the consequence above). `unit_s661a.py`: Step 2 and Step 3 never differ in 4000 random replies, no reply main's Step 2 refuses is passed, and none is passed without the first line, the
end line and both right lines.

In `logs/SUMMARY`, two lines are miscounted by my own counting script: `r2__new` says 61 passed (one part ends with another line; the four parts are 20 + 21 + 21 + 20 = 82) and `s438a__new`
says rc 1 (it took "xfailed" for a failure). The first `r4c__new` line, 1 failed, was a mutant that died of an error in my test instead of its own check; I corrected the test and ran the file again.

## The attack's gaps

- **G1** (a fourth kind of reply leaves a rig out of Step 2): narrowed in the reader. With the text before the probe's first line, Step 2 gives the rig jobs again, as main does. After that line the rig is still left out, and
  the B1 rule adds to this kind: an extra short line there now also counts when its characters are right. In the attack's 4000 random replies, those main's Step 2 passes and the package
  refuses go from 121 to 177; this kind goes from 31 to 87. The request's table now has that row.
- **G2** (rule C missing in the request): added as one question, with the table of replies on which the rules differ, what each costs, and the recommendation for the ruled rule.
- **NITs:** corrected only where the request had a wrong sentence (three line numbers, the folder of the earlier papers, the base, limit 8, and what counts as "no answer").

## Limits

1. All synthetic. No real cut or damaged reply was observed.
2. A zero byte as the very last byte received is not seen, because bash drops it: 30 right characters and a zero byte, then a break, is read as a cut.
3. If the marker `S109F_SHA ` itself is damaged, a sha256 of fewer than 64 characters behind it is ignored, as on r4b. A full one is a failed check.
4. A text that starts like a file line still stops the run if it comes after the probe's first line, or if the reply breaks off before that line.
5. Other draws are still missed when the reply breaks off before the first character that differs, as ruled. The request says so under rule C.
6. For a damaged field whose first 12 characters are right, the ERROR line shows the same 12 characters twice. I left the wording as it was.
7. The scratch trees have a private `git init` that reads the main checkout's objects, because some tests call `git show`. No setting, remote or ref of the main checkout was touched.

## Papers

`X-B137-DEAD-RIG_R2_ALPHA_REVIEW_REQUEST_DRAFT_r4c.md` (not sent). `todo_rows.txt`: s634a's rows brought up to date; not applied to the list.
BASE + `package_b137_r4c.diff`, and BASE + `package_b137_r4b.diff` + `r4c_only.diff`, give the same tree.

## Stopped on

Nothing. The fix needed only the reader and its tests.
