# X-M1-ITEM20 R1: Alpha review request. CODE review before commit: Chapter 13 saves its previous result safely, one run at a time

## Prior record

**Searches run** (s729a, worktree at `a682fa7`; counts in `refit/logs/searches.txt`). `/bin/grep -rlE -- "<term>" S`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` includes the requests). Counts are files. The openings in the first three rows are s709a's; the B161 records, by the lines the searches hit, are s729a's.

| Term | Files | Opened for this request |
|---|---|---|
| `previous_diagnostics` | 8 | the to-do row, the grading-link R2 request, the item 6 plan R1 request, the KPI proposal and ruling S177 (the last two only name the file as not canonical) |
| `new_draw\.flag` | 8 | `CHAPTER_13_AUDIT.md` |
| `run_daemon` | 2 | none |
| `previous_diagnostics_lock` | 0 | |
| `M1 item 2[01]\|M1-ITEM2[01]\|item 6 P[24]` | 4 | none; all four are item 21's thread (its request, its review, the ledger, the deferred list) |
| `sealed.write.back\|SEALED-WRITE-BACK` | 8 | the B161 R1 and R2 requests and reviews, rows B161 and B213 |
| `step1_sealed_grade` | 3 | the same |

Also: no file name under `docs/exchange/` holds `ITEM20`, so this is a new thread. `git log d1ec02e..a682fa7 -- <the five files>`: one commit, `56515f30` (B161).

**What already records the subject** (line numbers at the base `a682fa7`).

| Where | What |
|---|---|
| `docs/TODO_CONSOLIDATED.md:180` | The open row. "Fix: atomic write (temp file + rename) under a lock" |
| `docs/drafts/grading_v1/ATTACK_GRADING_FIX6_20261130.md:176-201` | The original finding (P1). Counted grades are not lost |
| `docs/exchange/to_beta/X-GRADING-LINK_R2_ALPHA_REVIEW_REQUEST_code.md:179` | You were told of it then, as a backlog item |
| `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:767` | P4: "Close P4 before the recurring counted route" |
| `docs/exchange/from_beta/X-ITEM7-PLAN_R1_BETA_REVIEW.md:95` | "Keep P3 and P4 before recurring counted use" |
| `docs/TODO_CONSOLIDATED.md:231` | The owner's scope line of 2026-12-14, quoted below |
| `docs/CHAPTER_13_AUDIT.md:366`, `:410` | Only two test or manual tools raise `new_draw.flag` |
| `docs/TODO_CONSOLIDATED.md:487` (B213) | A counted grade whose cycle fails before B161's write-back is never credited. Your finding, X-B161-SEALED-WRITE-BACK R1 and R2, Q3 |

**Labels.**

| Item | Label |
|---|---|
| Temporary file, rename, lock | ALREADY RECORDED (`TODO:180`) |
| Stop on an unusable file | ALREADY RECORDED (item 6 plan) |
| The daemon takes the lock before it starts a cycle, and tries again at the next poll; checks on six values; clearer errors | NEW |
| The first attack's B1, G1, G2, N1 to N9 | ALREADY RECORDED (`attack1/ATTACK_s675a.md`); NEW to you |
| The second attack's G1, N1, N2 | ALREADY RECORDED (`fixattack/ATTACK_l007a_item20.md`); NEW to you |
| B161's write-back lies outside this lock; more ways into B213, and a refusal that lasts until the next draw (L18) | NEW |
| Anything that changes a ruling | none |

**Not searched:** the owner's ruling files under `logs/`, the hosts, SER8 archives, the private repository, project files not in the repository, the full text of the exchange threads, `docs/drafts/` as a whole, the builder's brief (not among my inputs).

## Request

- **Review class: BEFORE COMMIT.** The code decides whether a counted grading run starts (`build/todo_row.txt`).
- **Base commit:** `a682fa7813b356e59945366c622e8768c6f8889a`, which was main when this was written (2026-12-23).
- **Refitted.** The package was built and attacked on `d1ec02ec`. Since then B161 (`56515f30`) changed both Chapter 13 files. The package applies to the new base unchanged; the diff you get differs from the attacked one in line places and index lines only. B179 (`a682fa78`) touches none of its files.
- **Review clone:** `~/tfm_worktrees/i20-beta-r1-s729a-20261223` on VM101. HEAD is the base, no remote, the package applied and not committed. M1 item 21's package is cancelled (advisor 2026-12-23 9:17 PM); this one is built without it.
- **Records in that clone:** `docs/drafts/m1_item20_beta_r1_20261223/`, with `build/`, `attack1/`, `fixattack/` and `refit/`. The first three were made on `d1ec02e`, and line places inside them are that tree's. Every record path below starts there.
- **Boundary:** write nothing except your review file. Run anything under a temporary directory. Synthetic data only.
- **Who did what:** built by s670a, attacked by s675a, fixed by s686a (fix round 1 of at most 2), attacked again by l007a, refitted by s729a. The two attack reports are by jobs other than the builders'. The refit and its B161 check (L18) are by one job. Another job, s735a, checked both and corrected L1, L11, L18 and Q11 here; it changed no code. Where the READY or `refit/ITEM20_BESIDE_B161.md` says "`null` or a list", L18 has the exact text.

Nothing here measures hit rate. It protects the comparison that shows a regime change.

## What it is

Each Chapter 13 run compares itself with `.previous_diagnostics.json`. That file was written in place with no lock. A crash or a second run could leave it unreadable, and two runs at once could lose a miss from the legacy count.

- The file is now replaced in one step: temporary file, sync, rename, folder sync.
- Both programs that save hold `.previous_diagnostics.json.lock` from before the read until after the save. A second run is refused at once and told who holds it.
- The daemon takes the lock before it starts a cycle. If it cannot, no cycle starts, the new-draw flag stays, and the next poll tries again.
- An unusable file stops the run, is left as it is, and the error names the file and the repair.

**It is live by default, with no switch** (`refit/READY_i20_s729a.md:45`).

**Owner rulings, as the READY quotes them:**

| READY line | Text |
|---|---|
| `refit/READY_i20_s729a.md:12` (`TODO:231`) | "owner 2026-12-14: crashes, power loss, failed writes, two processes at once are in scope; hand edits and silent corruption are stated limits" |
| `refit/READY_i20_s729a.md:15` (B166) | "owner's choice for Step 1's lock: refuse at once, name the holder. A precedent, not a ruling here" |

The READY names no owner ruling that settles this package's own choices. Ten questions to the owner are open (`refit/READY_i20_s729a.md:144-155`).

## Files

Hashes and line counts are after the package, on the base. s729a applied it to a clean tree and all five match `refit/LANDING_HASHES.txt`. The last three are the same as on `d1ec02e`.

| File | +/- | Lines | sha256 |
|---|---|---|---|
| `chapter_13_diagnostics.py` | 175/40 | 1605 | `599bb5edc75b357aaf852894dcde298aa1d369c4e5fb40a392751f5caaacf885` |
| `chapter_13_orchestrator.py` | 34/15 | 1532 | `efb0242d8d2d1de7a67dd574e59dc00783639a65558020d1c643e55eba777f6e` |
| `.gitignore` | 3/0 | 196 | `9f3e098431522412c5a88308a71be88c312128fe0c27e18575ff575e62f4d8e3` |
| `tests/test_c13_audit_result_g.py` | 11/0 | 1116 | `ed8fe57e2e21b08a8c83a4926ddba2402a71143c64d6d3af4715679bb536e84d` |
| `tests/test_chapter13_previous_result.py` (new) | 535/0 | 535 | `14c71d6f39cf1ec013744abd1aeef3aff6f769cf00fea1bbdd9043c71b4c650c` |

| Record | sha256 |
|---|---|
| `refit/package_i20_s729a.diff` (what you review) | `bb1219e423b272a15b5d45c6338e239c023f6a2f09f2e4649fded6f4835d11cf` |
| `refit/READY_i20_s729a.md` | `29f02687f419ff1933fded6ccd9f77a3c338712c121717887218b7f4a932509e` |
| `refit/ITEM20_BESIDE_B161.md` | `7c3ab12f561d678cc83692d74a25c12e7aa983530444c806a62525506384a49c` |
| `refit/LANDING_HASHES.txt` | `7d2f6a9c6d4fff7c69c83690f086ae42cc9d3877023360dc2bcdd3be45af5788` |
| `build/package_i20.diff` (what was attacked, on `d1ec02e`) | `9502e2230fb3b181a435cfdf9c4719cc299e71831e90f9407c9f752c97a5f82e` |
| `build/READY_i20.md` (s686a's, without G1; replaced by the one in `refit/`) | `90f1f617c5e70289f5a3f6666721c856d7e121ee674dce8a75cb5a2d7594ca90` |
| `build/CHANGES.md` | `435b279f7909b3950b081a905e11d760e12a39ed82a300a80bfdaf20b042d837` |
| `build/DELTA_FOR_ATTACK.md` (fix round alone) | `b5f9468051870c3c0abf64246fb8e349b63de2f1b1e7252a4c943392cc0c5126` |
| `build/LANDING_HASHES.txt` (on `d1ec02e`) | `5d5f91bd3370cc829c4c29ed9c56164ae87b7dc04fc3b024ff1fa95ef6d296c1` |
| `build/todo_row.txt` | `2aad44ac6e007ca902f5d46dbf78377878cb677d262044dab96afa4dc8ef984e` |
| `attack1/ATTACK_s675a.md` | `681bbd43903ff84ee24261d5ef2547549153ed24476f3c28ae6fc1d7f6a07e8d` |
| `fixattack/ATTACK_l007a_item20.md` | `1f9653852ea458f0f42bcd6b0eaa2ce970f5418ed833ea2190dbdd8c40fb88cd` |

**Where to look:** in `chapter_13_diagnostics.py`, the value checks `:483-521`, the path check `:524`, the lock `:539`, the replacement `:570-596`, the standalone run `:1556`. In `chapter_13_orchestrator.py`, the cycle `:440-452`, the daemon `:707-722`. B161's write-back: `:469`.

## What the attacks found and what the fix round did

**First attack, on the first build** (`attack1/ATTACK_s675a.md:1-2`): "BREAK: 1, GAP: 2, NIT: 9" and "READY FOR BETA: no, because a run refused by the new lock makes the daemon drop a new draw that today's code processes (B1)".

**Second attack, on this package** (`fixattack/ATTACK_l007a_item20.md:24`): "BREAK 0, GAP 1, NIT 2. READY FOR BETA: yes, once G1 is written into the READY as a limit (text only, no code)." G1 is now written there (`refit/READY_i20_s729a.md:134`).

| First attack's finding | Fix round | Evidence |
|---|---|---|
| B1: a refused daemon cycle loses the new draw | Fixed | New draw processed: plain yes, first build no, this package yes (`fixattack/logs/race_plain.log:1`, `race_f20.log:1`, `race_p20.log:1`) |
| G1: no test notices a save after the lock is released | Fixed by a test; the code was already right | `build/logs/mutants.log:1`, 2 tests red |
| G2: a wrong value inside a section gives an error with no file name | Fixed for the six values the comparison reads | `fixattack/logs/probe_p20.log:10`, exit 2, file kept |
| N1: six planted faults no test catches | Five fixed. The sixth, close-on-exec, cannot be tested: Python sets it anyway (`refit/READY_i20_s729a.md:67`) | `build/logs/mutants.log:6-10` |
| N2: after a failed folder sync the miss is already counted | The error now says so (L13) | `build/logs/chain.log:12-13` |
| N3: a bad lock file gives a bare system error | Fixed: lock file and repair named | `fixattack/logs/probe_p20.log:2-5` |
| N6: wrong repair text for a read error | Fixed | `fixattack/logs/probe_p20.log:17` |
| N4, N5, N7, N8, N9 | Listed, no code change | `refit/READY_i20_s729a.md:71-75`; here L8, L14, L16, L17 and "What an ordinary run shows" |

## Test results

**On the base `a682fa7`** (s729a, Kamrui, one file at a time, 4 GB cap, CPU only). "Plain" is the base; the first row's new test file was copied in.

| Test file | Plain | Package | Read at (`refit/logs/`) |
|---|---|---|---|
| `tests/test_chapter13_previous_result.py` | 66 failed, 6 passed | 72 passed | `results_item20_plain.txt:1`, `results_item20_pkg.txt:1` |
| `tests/test_c13_audit_result_g.py` (each tree's own version) | 10 passed | 10 passed | `results_small.txt:1`, `:6` |
| `tests/test_b160_step1_run_identity.py` | 20 passed | 20 passed | `results_small.txt:2`, `:7` |
| `tests/attack_s386a` | 5 passed, 1 skipped | the same | `results_small.txt:3`, `:8` |
| `tests/attack_s388a` | 10 passed | 10 passed | `results_small.txt:5`, `:10` |
| `tests/test_b161_sealed_write_back.py` | 52 passed | 52 passed | `results_b161.txt:1-2` |

- **No new red.** The 66 reds on the plain tree have the same names as on `d1ec02e`.
- **Planted faults: 12 of 12 caught** (`mutants.log:1-12`), the READY's own twelve.
- **Not rerun on this base:** everything in the table below that is not named above, `tests/test_grading_link.py` and `tests/test_outcome_known_k125.py` among them, and B179's own `tests/test_b179_no_final_before_target.py`.

**On `d1ec02e`, before B161 and B179 landed** (history):

| Test file | Tree | Result | Read at |
|---|---|---|---|
| `tests/test_chapter13_previous_result.py` | plain | 66 failed, 6 passed | `build/logs/own_base.txt:1`; `fixattack/logs/pt__test_chapter13_previous_result.log:2266` |
| | first build | 19 failed, 53 passed | `build/logs/own_build1.txt:1`; `fixattack/logs/first_build20__new_tests.log:681` |
| | package | 72 passed | `build/logs/own_new.txt:1`; `fixattack/logs/p20__test_chapter13_previous_result.log:2` |
| `tests/test_c13_audit_result_g.py` (each tree's own version) | plain, package | 10 passed in both | `build/logs/chain.log:3-4`; `fixattack/logs/lane.txt:2`, `lane2.txt:3` |
| `tests/test_b160_step1_run_identity.py` | plain, package | 20 passed in both | `build/logs/chain.log:44-45` |
| `tests/attack_s386a`, `tests/attack_s388a` | plain, package | 5 passed and 1 skipped; 10 passed; the same in both | `build/logs/chain.log:46-49` |

- GA2 of the second file needs `G_BASE_ROOT` set to a plain tree of the base; without it, it fails for that reason alone.
- **Two results in s686a's READY are put together from reruns.** `tests/test_grading_link.py` first gave 4 failed and 58 passed in both trees (`build/logs/gl.log:1-2`), and `tests/test_outcome_known_k125.py` 1 failed and 10 passed in both (`chain.log:42-43`). Four of those reds need git history; rerun with it, three passed at once (`git4.log:1-2`) and G19 in a clean folder (`g19.log:1-2`). That gives the READY's 61 of 62, with G61 red, and 11 of 11. G61 is red without the package too.
- **Planted faults, then:** 12 of 12 caught. Two survived the first pass (`build/logs/mutants.log:4-5`); the daemon tests were made stronger and both are caught (`mutants_b1_rerun.log:3-4`). The first build's own 12 were not rerun.
- **Kills and crowds** (l007a): 24 random kills, no failed rerun; 8 runs at once, 5 rounds: 18 successes, 22 refusals, count 18 (`fixattack/logs/probe_p20.log:25-26`).
- **Stop and kill of the daemon** (l007a): a stop while waiting ends in 0.3 s with the flag kept; `kill -9` while holding the lock keeps the flag, and a new daemon counts the draw once (`v20_stop_while_waiting_p20.log:1`, `v20_kill_while_holding_p20.log:1`).

## What an ordinary run shows

A good run saves the same bytes (`tests/test_chapter13_previous_result.py:505`). What differs: the lock file; one reworded line when there is no earlier file; two disk syncs; a hard link to the file no longer follows it; the file belongs to whoever ran last; a folder that is not writable now fails the run; a link as the previous file is refused; a write-protected previous file is replaced (`refit/READY_i20_s729a.md:79-81`).

## Stated limits (say if any is wrong)

L1 to L10 are the builder's own (`refit/READY_i20_s729a.md:132-142`), in the READY's order; L11 is line 134 there. L18 is s729a's.

| # | Limit | Evidence |
|---|---|---|
| L1 | A damaged previous file still costs the daemon its draw: that cycle starts, fails and clears the flag. For bad JSON this is today's rule. For `null`, `[]`, `0`, `false` or `""` it is new, because today's code writes over such a file; so it is for a hit-survivors or top-features value of some wrong types. A list with something in it stops today's code too. With B161's switch on, that draw's credit is lost too (L18) | control test `tests/test_chapter13_previous_result.py:333`; l007a agrees (`fixattack/ATTACK_l007a_item20.md:107`) |
| L2 | A flag raised for another draw while a daemon cycle runs is cleared with the first, as today | by reading, `chapter_13_orchestrator.py:707-722` |
| L3 | A wrong value inside the top-features list can still stop the run with a general error | by reading (`refit/READY_i20_s729a.md:135`) |
| L4 | Power loss was not tested, only the order of the syncs and the rename | `tests/test_chapter13_previous_result.py:188` |
| L5 | The current output and the archive copy are still written in place | `save_diagnostics`, `chapter_13_diagnostics.py:1379` |
| L6 | The lock covers the two programs that save, on one machine; it is not claimed for a network folder | not tested (`fixattack/ATTACK_l007a_item20.md:124`) |
| L7 | A hard kill can leave a temporary file. Git and every run ignore it; nothing removes it | `attack1/ATTACK_s675a.md:78` |
| L8 | A child process forked while the lock is held keeps it. s675a found no fork in the code it searched | `fixattack/logs/probe_p20.log:27` |
| L9 | Just after a run takes the lock, a refusal can name the previous holder | by reading, `chapter_13_diagnostics.py:555-565` |
| L10 | Overlaps. B195 edits `chapter_13_diagnostics.py`; `TODO:183` and B206 touch the same programs. B161 has landed and this package is refitted onto it. M1 item 21's package is cancelled | `git apply --check` on the base passes |
| **L11 (l007a G1)** | **Of two draws that arrive while the lock cannot be had, only the last is processed.** The flag does not say which draw. "The draw waits" is true for one draw, not for two. It needs a hung run or an unusable lock file that lasts from one draw to the next, and a warning is logged at every poll. The daemon was shown on the legacy route only. On the sealed route no grade is lost, but the first draw's credit is (L18) | plain: A and B processed, count 2 (`fixattack/logs/v20_two_draws_plain.log:1`); first build: neither (`v20_two_draws_f20.log:1`); this package: B only, count 1 (`v20_two_draws_p20.log:1`) |
| L12 (l007a N1) | A run by hand and the daemon can both count one draw. The plain tree gives 1 when they overlap, because one count is lost, and 2 when they run in turn | overlap: `v20_same_draw_twice_p20.log:1` (2), `v20_same_draw_twice_plain.log:1` (1); in turn: `seq_plain.log:1`, `seq_p20.log:1` (2 and 2) |
| L13 | After a failed folder sync or archive copy the run ends in an error but is already counted; a rerun counts it again. Only the folder sync message says so | `build/logs/chain.log:12-13`, `:35-36` |
| L14 | "Refused, try again" and "damaged, repair it" both exit 2 | `refit/READY_i20_s729a.md:72`, `:83` |
| L15 | **The real loop around the changed Chapter 13 has not run.** Owed on VM101 before landing: `tests/test_loop_entry_replay.py`, `tests/test_loop_wiring.py`, and alone `tests/test_hash_fields_b7_b9_b10_b11.py`, which went over 4 GB for the first builder | first build: loop files 5 of 10 and 0 of 12, the same on the plain tree (`attack1/logs/files3.txt:3-6`); `refit/READY_i20_s729a.md:41`, `:126-127`. The other wider files last ran on the first build. Still owed on `a682fa7`: s729a ran none of the three |
| L16 | While the package is uncommitted, as in your clone, gate 22 of `tests/test_s172_phase4_coordinator.py` and `W-NO-WEAKENING` of `tests/test_gate12_cleantree_admission.py` are red. By reading, both clear on commit | `attack1/logs/files2.txt:22`, `:12` |
| L17 | A Chapter 13 daemon already running at landing keeps the old code and takes no lock until it is restarted | by reading (`refit/READY_i20_s729a.md:74`) |
| **L18 (B161)** | **B161's write-back of the sealed grade runs just after the lock is released, not under it.** All of this needs `--sealed-write-back on`; the default is off, and then results, log lines and files equal this package's without B161. A run that stops after grading and before the write-back leaves the grade counted but never credited in the database, and no rerun with the same grade file mends it. That is row B213, with or without this package. **This package adds these cases.** (a) A previous file that today's code writes over: `null`, `[]`, `0`, `false`, `""`; or, inside an object, a miss count of a wrong type, or hit survivors or top features of some wrong types. A list with something in it, an empty file and a cut file lose the credit on the plain tree too. No program in the repository writes such a file. (b) **With a healthy file:** the sync of the temporary file, the rename or the folder sync fails. (c) **With a healthy file and no fault in it:** a refused run writes no sealed grade, and a rerun gets full credit only if it comes before the next draw. If the next draw arrives first, one run grades both draws but credits only the last, because B161 writes back the due draw alone (its limit L2) | `refit/ITEM20_BESIDE_B161.md` sections 1 to 4; `refit/logs/probe_on_pkg.json`, `probe_on_base.json`, `probe_off_compare.txt`; the exact list in (a) and case (c): s735a's runs, not in your clone |

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. The count.** Is there an order of events in which a run that reports success is missing from the legacy count? Is the double count of L12 acceptable as today's rule for a repeated legacy run?

**Q2. Grades.** Can any path write a grade before the lock is held?

**Q3. The daemon and the lock.** Can the daemon still lose a draw because of the lock, outside L11, or keep the lock after a cycle? **Is L11 acceptable as a stated limit?** The plain tree processes both draws in that case. A code fix would need a list of waiting draws.

**Q4. The loop.** Is the refusal safe for the loop, which sees `c13_error` and stops?

**Q5. Crashes.** Can a crash at any point leave a file that the next run cannot read?

**Q6. A failed folder sync.** Is an error after a completed rename the right answer (L13)?

**Q7. Leftovers.** Does anything outside these two programs trip on the lock file or on a leftover temporary file?

**Q8. The changed test.** Is the edit to GA2 in `tests/test_c13_audit_result_g.py` narrow enough?

**Q9. The value checks.** Do the six checks refuse any file that an earlier version could have written? l007a read five earlier versions and found none (`fixattack/ATTACK_l007a_item20.md:85`).

**Q10. The stated limits.** Is any description wrong, or is any other limit a `LIVE` objection for this landing? Are the runs in L15 enough for landing?

**Q11. Beside B161 (L18).** Is it acceptable for this landing, with the switch off by default, that the write-back stays outside the lock, and that cases (a), (b) and (c) of L18 are stated limits beside row B213, which is proposed for before the switch is turned on?

## Not asked

The ten owner questions (`refit/READY_i20_s729a.md:144-155`). M1 item 21's package is cancelled and is no part of this. Your review is independent and not binding; the owner decides.
