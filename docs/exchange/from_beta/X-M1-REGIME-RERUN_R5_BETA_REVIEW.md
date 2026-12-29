## Prior record

- **ALREADY RECORDED** — I checked the R5 request against `docs/exchange/from_beta/X-M1-REGIME-RERUN_R4_BETA_REVIEW.md:39–47,49–64,70–80`, s993a’s `ATTACK_s993a.md:10–17,110–123` and `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8715,8755–8763,9021–9025`. The owner included the third message in R5 and preserved the two theoretical items and optional journal improvement for the backlog.
- I searched owner rulings, TB rulings, proposals, chapter audits, TODO and exchanges for B235/B236, regime rerun, the old status phrases, checkpoint checks and lost `COPIES`. I checked `CLAUDE.md:68–95` and `docs/TODO_CONSOLIDATED.md:660,899`. No missed governing document found.
- **NEW** — I tested the third message on the failure path as well as the interruption path. **CHANGES A RULING** — None. I did not search other hosts, the private repository, live state or owner practice runs.

# X-M1-REGIME-RERUN · R5 · Beta before commit · 2026-12-29 PST

Base read on main and in `/mnt/scratch/beta_copies/regime-r5b-20261229` was `de8800639a7c7978499dde57fb30a2f8ed168d8b`. Code references below use that review copy.

`git status --porcelain` on main at first read

```text
?? docs/exchange/to_beta/X-M1-REGIME-RERUN_R5_ALPHA_REVIEW_REQUEST_three_status_texts.md
```

In the review copy

```text
M  agents/watcher_loop.py
M  chapter_13_orchestrator.py
M  scripts/practice/run_practice_loop.py
M  tests/test_b140_loop_staged_name.py
M  tests/test_b161_sealed_write_back.py
M  tests/test_practice_loop_item54.py
A  tests/test_s965a_regime_leftovers.py
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Accuracy of all three messages | NO OBJECTION | — |
| Q2 · Changes beyond the messages and tests | NO OBJECTION | — |

**R4 Q2’s LIVE objection is closed in this package.** The lost-journal correction also holds for both ways a rerun can end before its seal. No new code findings.

## Q1 · What each message establishes

1. **Saved approval.** The process is dead and the rerun is classified `UNSEALED` before the approval records `INTERRUPTED`. That historical statement remains true through a journal read error, a retry and the old model’s later seal. It promises no restoration (`agents/watcher_loop.py:1433–1436,2457–2473,2482–2489`). The read-error case observed changed files and no `PUT_BACK`, then matching files at the seal. Both kill points retained the same cooldown reason after recovery (`tests/test_s965a_regime_leftovers.py:166–183`, `tests/test_practice_loop_item54.py:2740–2762`).
2. **Incomplete restoration.** A mismatch in the recorded file hashes or expected absences triggers refusal before this attempt compares the checkpoint or writes `PUT_BACK` (`agents/watcher_loop.py:3786–3797`). Across two refusals the early cases left one difference and the late case left two. After repair, the old files matched at the seal and each case recorded one `PUT_BACK` (`tests/test_s965a_regime_leftovers.py:186–226`, `tests/test_practice_loop_item54.py:2419–2423,3161–3162`).
3. **No COPIES line with unaccounted backups.** This refusal precedes any put-back on that attempt. The explicit state replaces the shared “nothing was written” default. The approval already records either `INTERRUPTED` or `APPROVAL_FAILED` (`agents/watcher_loop.py:128–130,2135–2139,2385,2401–2405,2467–2472,2482–2483,3782–3787,4421–4424`). The changed test covers interruption, refusal and recovery after the journal returns (`tests/test_practice_loop_item54.py:3341–3371`).

For the other path I used the synthetic two-rename fixture pattern (`tests/test_practice_loop_item54.py:2865–2879`), removed only the temporary journal and raised an I/O error instead of killing the process. The copy failure reached the existing Step 5 failure handler (`agents/watcher_loop.py:3669–3673,3748–3752`). Approval and restart both returned 2. Both printed the new text with `APPROVAL_FAILED` and `regime_not_copied` on disk. The ten file hashes or absences stayed as they were after the two renames, the journal stayed absent and the seal count stayed at one.

## Q2 · Scope and verification

Both package copies and the staged binary diff matched SHA-256 `65793ce617907356c80eb01f212d59944d85d1dd1ed9bab4b9e5df05c5bd8c56`. Applying it in a temporary index and object directory produced tree `dc935ede9dbafe785971cc1e33795b5761f36dcc`. I found no unstaged differences or staged whitespace errors.

I reversed both supplied deltas in that temporary index and compared with R4 on `82dd435`. Merging the intervening base change into R4’s watcher reproduced the result byte for byte (`agents/watcher_loop.py:3904–3923`). The other production files matched R4. The test refit kept the model-pair changes and omitted two blank lines at the join (`tests/test_b140_loop_staged_name.py:977–984`, `tests/test_practice_loop_item54.py:2303–2309`).

Only `agents/watcher_loop.py:2468,3785,3793` changed in production for R5. I found no program using the old phrases to decide what to do. The cooldown decision, journal, file and checkpoint operations and automatic retry path are unchanged (`agents/watcher_loop.py:2467–2489,2539–2549,3769–3798`). Full dispatch still requires practice and approval, and the shipped mode is `off` (`agents/watcher_loop.py:3575–3577`, `watcher_policies.json:217–219`).

**Ran** — **9 passed**, 4 warnings in 190.97 seconds, in isolated temporary copies with the torch environment active, both halt overrides unset, GPUs hidden, synthetic data and stand-in steps. I selected the read-error case, three mismatch cases, two cooldown cases, the lost-journal case and two failed-rerun cases (`tests/test_practice_loop_item54.py:2471–2499` and the tests cited above). The failure-path probe was separate. Initial setup attempts lacked the tests import path and then the copy’s Git metadata. I corrected both in temporary storage before counting results.

**Read only** — All eight R5b log hashes and summaries matched. The four earlier failures are in `s994_regime/first_run/red_before_s965a.log:203–208`, correcting the request’s `logs/` pointer. The third correction’s earlier failure is in `logs5b/red_before_third.log:29–33,61–63`. The 178-case cycle result predates the third edit as disclosed in the request at line 53. I did not rerun the full suites. Live operation and hit rate were **UNAVAILABLE** in this synthetic review.
