# X-ONE-DATASET R1 - Alpha review request: CODE review before commit (one builder for the two history files, and a Step 3 guard that fails a run on a mismatch; audit finding B2, pieces R1 and R3)

## Prior record

**Thread check.** `ls docs/exchange/to_beta docs/exchange/from_beta | grep -i dataset` gave nothing on main at `336063b` before this file was written. This thread is new; this is Round 1.

**Searches run**
- 2026-12-11, at `176137a` (agent s255a): `/bin/grep -rlF` for "one-dataset", "history_inputs", "copies_after_jobs", "pulled over", "over localhost", "left-over" in `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (covers the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/` and `docs/drafts/`; and `/bin/grep -rnE "results folder chosen|newest results folder|chapter_13_triggers.py:7[0-9][0-9]"` in `docs/`
- 2026-12-11, at `336063b` (agent s277a): the first three words again in the same documents except the to-do list and the drafts: no hit. "SSH unreachable" and "preflight blocks" in the rulings, proposals, chapters, backlog, leads and `docs/exchange/`: two files, judged by name only (`CHAPTER_12_ADDENDUM_v1_3_0.md`, `CHAPTER_3_ALIGNMENT_AUDIT.md`)
- The owner's ruling files named below, in the main tree's `logs/e2e_session/` (git-ignored)
- The plan and the earlier reports on this package, listed under "Records"

**What is already decided or recorded**

| Point | Where |
|---|---|
| Finding B2: an added draw does not reach the steps that should relearn from it | `docs/CHAPTER_13_AUDIT.md:80-85` |
| The one-dataset repair is a priority, with the scraper | `OWNER_RULING_four_track_lanes_20261209.txt`, entry 2026-12-10 10:50; to-do row B129 |
| Every step records the sha256 of what it reads, and checks "the right file" by hash | `CLAUDE.md` section 1 rule 9 |
| A recorded hash that does not match fails the step | `OWNER_RULING_file_hash_policy_20261202.txt`, 10:57, Q3 |
| Default-mode runs fail on a mismatch; a "what to do next" line in each failure message | `OWNER_RULING_four_track_lanes_20261209.txt:293-295`, 2026-12-11 07:10 |
| "Not proven" stops a default run too | Same file, `:495-497`, 2026-12-11 08:53 |
| A dead rig's jobs are all scored again on a checked machine, so the run can finish proven. Its own later change, row B137 | Same file, `:509-517`, 2026-12-11 08:57 |
| Two runs on one host share `/dev/shm/prng/stepN`; not built | `docs/TODO_CONSOLIDATED.md`, B-2 |
| Phase 4 takes the newest results folder by date; chosen once since 2026-12-02 | `docs/drafts/step06_v1/READY_STEP23_BATCH_20261202.md:13`, `:133` |
| A rig's result file can be pulled over localhost's after a retry | To-do row B135; first seen in `docs/drafts/item7_v1/ATTACK2_STEP3_STALE_CHUNK_FIX_V4_20261203.md:34` |

**Owner rulings, verbatim**

2026-12-02 10:57 PST, as recorded by Alpha: "Q3 output does not match its recorded hash at acceptance: fail the step. Owner "yes" to "Fail"."

2026-12-10 13:43 PST, answers 1 to 3 on this repair:
> 1. Yes. Live grading only from sealed pools plus the pointer. This replaces my 12-07 19:33 answer.
> 2. Yes, through the resolved run set. No VM101 exception.
> 3. Yes. One process acts on a new draw: the WATCHER loop in real mode.

2026-12-11 07:10 PST:
> 5. One-dataset: yes to the Beta relay and to failing default-mode runs on a mismatch. Add the "what to do next" line to each failure message before the switch goes in.

2026-12-11 08:53 PST:
> "Not proven" stops a default run. It does not only warn. A run that cannot show which draws it used does not count. Keep question 4 to Beta in the request as it is.

Answers 1 to 3 bind later pieces of the repair (grading, the fleet check, who starts a retrain). This package builds none of them and goes against none.

**Labels**

| Item | Label |
|---|---|
| B2, the fail-on-mismatch rule, default mode included | ALREADY RECORDED. Built here |
| A run that fails because something is **not proven**, with no mismatch seen | ALREADY RECORDED (owner, 2026-12-11 08:53). Q4 stays, at his request |
| The shared builder, the guard, the record `history_inputs`, the texts | NEW (how the rulings are carried out) |
| Every open point below | ALREADY RECORDED, with its source |

No CHANGES A RULING item.

**Not searched:** ser8, the private repository, Google Drive, the rigs, git history.

## Request

- **Review class:** BEFORE COMMIT. Step 3's launch path, for runs that count.
- **Base commit:** `336063b`. Main has since moved to `f1fb8ca` (2026-12-11 12:23): that commit changes console files, two console documents and the to-do list only, and none of the files under review; rows B135 and B137 named below are on main from that commit.
- **Where the work is:** `/home/michael/.local/state/api-agents/worktrees/20261211-095412-s277a`, the base with the package applied and uncommitted. The main tree does not hold it. All line numbers below are in that folder.
- **Package:** `docs/drafts/one_dataset_b2_20261210/package_s277a.diff`, sha256 `2ecd92c5e6cb3b4816149181017f8387494edab0ccc25e52f8409a0ac3486d29`.

| File under review | sha256 |
|---|---|
| `run_step3_full_scoring.sh` | `5d1c0c0fcaf1aba6b4f4a77cdec89df6526ce6a96e53de50bb6a1e8771cfc2c7` |
| `utils/dataset_histories.py` (new) | `3d80c6cbacbb6578f103614b34771535a90359f1b3d9110e790cfaf334260c68` |
| `agents/watcher_loop.py` | `5107df5869861000c6d77f19e3567757e7672ca4c0ebee110a7ba7b2d0fa863b` |
| `tests/test_step3_history_guard.py` (new) | `a44697877e95a5acfa39776bbfa5cd82a99d2d0ded13837f0daa9ec5c84bf813` |
| `tests/test_dataset_histories.py` (new) | `5a32f5efc03cf82b23363af5097c8fe1562ffc3a96ae4729893d10cc49670c87` |
| `tests/test_item4b_input_binding.py` | `a37bc85c10be2ab7473284013ca806e952b38b827f7a4f8efae20fe98255dd08` |
| `tests/test_s50c_c5_c1.py` | `d7d3b20c0d8deb6f196b7e847a72459e286461f80ea13809f655e9a7b0ea9be5` |

**Records** (`SHA256SUMS_s277a` lists all files and logs). Start with the first two. All are in `docs/drafts/one_dataset_b2_20261210/` of the work folder, except the last two.

| Record | sha256 |
|---|---|
| `READY_s277a.md` (this round) | `439f935cc8883c25f41caf14d183746eb8b2b1e91fd1e3ac2b478a96a7ab1628` |
| `ATTACK_s268a.md` (the last attack) | `03135022e8b7bc17c2bb3d2d6be8481c3adfaece801892a3aacf0abb3ebc8a50` |
| `READY_s255a.md` (the round before) | `c65102eeceee5fc03d6c96a7381a4589c621c9078ab0040da33812d4bb159226` |
| `ATTACK_s250a.md` | `1de22b29c1619655b861595be2b0fa2d5acf6b0c49417ada161c84aa1d8ecb93` |
| `test_s255a_differences.py` | `616e061ecdedbb690edb0dca36103695a50c0d6fb2228e2338c24688c79f2e9f` |
| `test_s255a_routes.py` | `d32e8403b820555513839e42d7c80e8fc2b8917e9a0e69fb41b7ef9445ae0198` |
| `ATTACK_s232a.md` | `8d05b91c079db68c225aa85ff86039a632e2f8a93d7119476e7dfa99da8508aa` |
| `ATTACK_s247a.md` | `2313b0c16bca9565d4f1bb3889e84c80f13db75b00ba481cf49393fe586ba2ef` |

The plan and the two oldest attacks are in other agents' work folders under `~/.local/state/api-agents/worktrees/`: `PLAN_s199a.md` (`...-s199a`), `ATTACK_s232a.md` (`...-s232a`), `ATTACK_s247a.md` (`...-s247a`).

**Who wrote what:** every build and fix round by a Claude agent, every attack by another Claude agent that had not written the code. No Gemini code.

**This round.** The package as it stood after s255a was attacked by s268a: not ready, three points. Agent s277a fixed them. The fix was checked by: agent s283a (`CHECK_s283a.md`, in its own work folder `/home/michael/.local/state/api-agents/worktrees/20261211-111231-s283a/docs/drafts/one_dataset_b2_20261210/`): only message texts changed; the four suites passed; every new gate goes red on its wrong build; the two surviving wrong builds make no difference a test could see. One point it found is not fixed and is stated here for Beta: the advice sentence built at `run_step3_full_scoring.sh:975` says "the sha256 in history_inputs", but `history_inputs` also holds `train_at_merge_sha256`, which is the wrong file's hash when the train file was changed (`:990`); the sentence should say "the train and holdout sha256". It is a text change of about 23 characters and is owed before landing

## What it does

**The fault on main.** With `--step2-apply off` (the default), Step 3's workers read the ramdisk copies of `train_history.json` and `holdout_history.json` from the run folder, whatever history files were given on the command line. A run given other files scored with the folder's files and merged with the given ones, exit 0, with no message.

**R1, the builder** (`utils/dataset_histories.py`). It writes the two history files from one frozen dataset version, byte for byte as Step 1 writes them, with Step 1's own split function. It writes a build record last, so a build that stopped part-way counts as not built. `agents/watcher_loop.py:1099-1114` now uses the same split and format. No production route calls the builder yet; that is piece R2.

**R3, the guard** (`run_step3_full_scoring.sh`). With `--step2-apply on` it does nothing, because those jobs are already bound by hash.

| When | Check | Lines |
|---|---|---|
| Before the ramdisk is filled | The given files are the folder's files, by sha256 and name | `:122-186` |
| After the fill, and again just before dispatch | The folder's files are still the ones checked | `:224-235`, `:773-789` |
| After the jobs | The ramdisk copies on localhost and on every rig that was sent jobs; both history files | `:864-1020` |
| In the merge | The bytes used for the global features are hashed as they are read | `:1106-1122` |

Any failure ends Step 3 with exit 3 and nothing is merged. Failures found after the jobs also remove an earlier `survivors_with_scores.json`.

**How a failure is told:**
1. Default-mode runs (no history named) are held to the same rule as runs with given files.
2. Every ERROR line holds one "What to do:" sentence. It stands before the hashes, because WATCHER's alert keeps 600 characters of a line (`agents/watcher_agent.py:163`).
3. "The copies are gone" has its own text and the value `copies_gone`. It is not called a mismatch.
4. One ERROR line per kind of failure. Up to six rigs are named, then "and N more".
5. Localhost's copies replaced during the jobs and put back before they end are caught, by inode, size and change time (`:773-789`, `:935`).

**Changed in this round, after attack s268a:**
1. The sentence for a silent rig is now true on both routes (`:956`): WATCHER's preflight blocks Step 3 while a rig is silent; a start without WATCHER leaves the rig out.
2. When a history file changed, the advice names the run manifest, which holds both right hashes (`:974-1014`). The alert used to lose one of them. Without a usable manifest it names the run's output.
3. Three sentences that said "above" now say "in this run's output", because the alert does not hold those lines (`:769`, `:979`, `:1009`).
4. New tests: a silent rig and a replaced rig copy in default mode, each of localhost's two copies, the merge's own read in default mode, the advice texts. The wrong builds that survived the attack are now red, except two: the mark without the inode, and the mark without the size. The change time covers both.

What counts as failing did not change. When there is no manifest and a history file changed, the "changed" ERROR line now comes after the manifest line.

## What fails now and did not on main

Normal runs, no history named. Main ends each with exit 0; the package ends it with exit 3.

| Situation | Mismatch seen? |
|---|---|
| A rig's copies are replaced during the jobs | Yes |
| Localhost's copies are replaced during the jobs | Yes |
| The folder's train file is replaced during the jobs | Yes |
| The folder's holdout file is replaced during the jobs | Yes |
| Both files and all copies are replaced before dispatch | Yes |
| A rig is silent after its jobs (3 tries) | **No, not proven** |
| A rig dies in its job and localhost scores the job again | **No, not proven** |
| A rig reboots in its job and localhost scores the job again | **No, not proven** |
| Localhost's copies are removed after the jobs | **No, not proven** |
| The folder's holdout file is removed during the jobs | **No, not proven** |
| The record cannot be written (full disk) | **No, not proven** |
| There is no run manifest | **No, not proven** |

The last seven have no mismatch. They fail by the owner's words of 08:53. The full table, with the 46 earlier cases, is in `READY_s255a.md`.

**A good run that now fails** (found by s268a). Every job is scored from the right draws, and main ends with exit 0:

| During the jobs, on localhost | Package |
|---|---|
| A second Step 3 start from another folder, with the same two histories, writes localhost's copies again with the same bytes | Exit 3, value `rewritten` |
| The same bytes copied over again with `cp`, or `touch`, or `chmod` on the copies | Exit 3, value `rewritten` |

The change time moved, so the guard cannot show what the jobs read. The next start passes. The realistic case is two runs on VM101 at once. s268a found nothing in the normal pipeline that writes the copies during the jobs (by reading). A second start from the same folder, with nothing changed, passes. So does `touch` or `cp` of the same bytes on a rig.

**On each route** (tested with stand-ins, `test_s255a_routes.py`):

| Route | On a mismatch |
|---|---|
| WATCHER pipeline | Step 3 is a failed step, exit 3. Halt file, and a Telegram text with the reason and what to do. No later step starts |
| Chapter 13 trigger through WATCHER | The same. But `chapter_13_triggers.py:717-725` then reports success and starts the cooldown, as on main for any failed step |
| Chapter 13 standalone | Stops, returns False. Text in the terminal only |
| `--dispatch-learning-loop` | Stops, returns False. The reason is in WATCHER's log; no alert and no halt file, as on main |
| Item 6 loop, default and `--loop-histories pinned` | Stops at Step 3 with `(False, 3, 3)`; Steps 5 and 6 do not start |

## Evidence, with its limits

**On `336063b` with this package, on VM101** (agent s277a, 2026-12-11):

| Check | Result |
|---|---|
| `tests/test_step3_history_guard.py` | 113 passed (gates, whole-path tests and wrong builds) |
| `tests/test_dataset_histories.py` | 60 passed |
| Main against the package, 46 + 16 cases (`test_s255a_differences.py`) | 63 passed |
| Routes (`test_s255a_routes.py`) | 7 passed |
| `tests/test_s50c_c5_c1.py` | 8 passed |
| `tests/test_item4b_input_binding.py` | 34 of 34 gates, 32 of 32 mutants |
| s268a's own cases (`test_s268a_attacks.py`) | 45 passed (40 printed cases, 5 advice cases) |
| s268a's 17 wrong builds, each against every check of the guard suite | 15 red. 2 survive: the mark without the inode, or without the size. The change time covers both; s268a rated them "none" |

**On `176137a` with the package before this round** (agent s255a), not run again here: `s81b` 29 of 29 gates and 19 of 19 mutants; `item4c` and `item4_step2_reach` one red gate each, a Step 5 log line; `loop_entry_replay`, `walk_forward_gate_e2e` and `grading_link` 2, 6 and 1 red. The same gates and tests are red on clean main at that commit. Other suites, and the earlier attack tests that stay red with the reason for each: `READY_s255a.md`, "Tests".

**Not run:** a real rig, a real ssh or scp call, a GPU, a real pipeline. ssh, scp and the scoring job were stand-ins. **Behaviour on the real rigs is UNVERIFIED.**

**Hit rate.** Nothing here measures it. The package can still matter for it: which history files a run uses changes which draws are scored and counted. It makes a run stop when that cannot be shown. It does not make a pool better or worse.

## What the attacks found

| Attack | Found | Now |
|---|---|---|
| s232a, on the first build | The gap on main is closed. Two ways to pass with mixed draws (F1, F2); 9 surviving mutants | Fixed, with tests |
| s247a, on the fixes | B1 to B8, none high. The main one, B3: one lost ssh call failed a good run | B2, B3, B4, B6, B7, B8 fixed. B1 and B5 open |
| s250a | No new way to pass on other draws. A wrong word (2b), a cut alert (2c), a left `.tmp` file (5b), a list of what the switch newly fails | 2b, 2c and 5b fixed. Its target 3 is open |
| s268a, the last one | Not ready, three points: a false sentence for a silent rig (C1), tests that missed the default-mode switch for rigs (D1, D2), a hash lost in the alert (C2). Also the good run above (B1) and a moved folder (A1) | C1, C2, D1 and D2 fixed. B1 stays by the owner's rule. A1 is open |

## Open points, not fixed

1. **B1 of s247a, replaced and put back.** A rig's copies that are swapped during the jobs and swapped back are not seen, and the record says `matched: true`. On localhost this is closed for files replaced in place. It is not closed when localhost's whole ramdisk folder is moved away and moved back: that still passes with `matched: true` (A1 of s268a). That form is theoretical; nothing found does it. Both need two runs sharing one host (to-do B-2). Closing them needs a hash check in the worker.
2. **B5, the results folder.** Step 3 merges the newest folder by date (`:824`). An older folder with a later date is merged, and this run's hashes are written into that folder's manifest. Main picks the folder the same way.
3. **Main's fault: a left-over result file** (to-do row B135). A rig scores a job, the check on it is lost, and localhost scores the job again. The pull (`:852-853`) then puts the rig's file over localhost's. Main does the same.
   - If the rig's file came from the right draws, its rows are merged and are right.
   - If it came from other draws, main merges rows from two histories with exit 0. The package stops, as long as the rig still holds the other copies after the jobs.
   - If it was cut off while writing, main and the package both stop.
4. **A hanging rig.** The new ssh call has no time limit of its own, as main's calls. A rig that hangs, instead of refusing, holds the step until WATCHER's limit.
5. **A rig that clears its ramdisk at logout.** Then every run with that rig would fail after the jobs. WATCHER checks for this before Step 3 (to-do rows B57, B83); a start by hand does not.

**Recorded later change, row B137.** When a rig dies in its job, all of its jobs for the run will be scored again on a checked machine, so the run can finish proven. The owner ruled this its own row, with its own Beta review before commit. B137 and B135 name each other. Until it exists, the run stops. Its design is not asked of Beta here.

## Questions

Allowed answers: `NO OBJECTION` / `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence) / `SUGGESTION` / `NEEDS EVIDENCE`. Line numbers are in `run_step3_full_scoring.sh` unless another file is named.

**Q1. The builder.** Does `utils/dataset_histories.py` write the same bytes as Step 1 for the same version, and can a half-finished or mixed build ever pass `verify_histories`?

**Q2. The guard before dispatch** (`:122-186`, `:224-235`, `:773-789`). With `--step2-apply off`, can any form of the arguments, or a change between two checks, let jobs go out on other history bytes than the ones checked?

**Q3. The checks after the jobs** (`:864-1020`) **and in the merge** (`:1106-1122`). Apart from open points 1 to 3, can a run end exit 0 when a job or the merge used other history bytes?

**Q4. "Not proven" also fails.** Seven situations in the table above fail with no mismatch seen. Is that right for normal runs, or should any of them pass with a warning? The one that matters most in practice: a rig dies and localhost has scored all its jobs again. Open point 3 is the reason it still fails.

**Q5. A good run that now fails.** Is there a realistic good run, not in the tables, that ends exit 3? Please look at the list of rigs that are read again (`:900-919`) and at the change-time check on localhost (`:776`, `:788`, `:935`).

**Q6. The messages.** Is each "What to do:" sentence true for its case, for a start by hand and under WATCHER? They are at `:142-165`, `:177`, `:231`, `:769`, `:783`, `:940-1014` and `:1112-1121`.

**Q7. The routes.** Does a failing Step 3 reach WATCHER, the Chapter 13 triggers and the loop as a failed step everywhere? May the false success in `chapter_13_triggers.py:717-725` wait for its own fix? X-B109-LIMITS R1 already names it, for refused starts.

**Q8. The changed tests.** Three gates that held "default mode only warns" were turned round (`check_default_reads_the_rigs_again`, `check_no_record_fails`, `check_default_mismatch_fails` in `tests/test_step3_history_guard.py`), one line was added to a stand-in in `tests/test_item4b_input_binding.py`, and `tests/test_s50c_c5_c1.py` now gives its cut-out piece of the script the guard's functions, two history files and a manifest. Does any changed gate now pass for a wrong build?

**Q9. The open points.** May points 1 to 5 wait, each with its own to-do row? Must any be closed before this lands?

**Q10. Anything else in the diff** that would give a wrong result on this system as it is today.

## Not asked

Decided by the owner; see the Prior record.
- Whether a mismatch fails a default-mode run.
- Whether each failure message says what to do next.
- The design of row B137.
- The other pieces of the repair: calling the builder on the retrain route (R2), live grading, the fleet check.
