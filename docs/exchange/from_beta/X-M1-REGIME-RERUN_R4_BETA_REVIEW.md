## Prior record

- **ALREADY RECORDED** — I checked the R4 request against the R1–R3 exchanges, especially `docs/exchange/from_beta/X-M1-REGIME-RERUN_R3_BETA_REVIEW.md:37–58,66–80`, the separate double loss in `docs/exchange/DEFERRED.md:86`, and Alpha's `ATTACK_s986a.md:25–73`. I searched the owner rulings, TB rulings, proposals, chapter audits, TODO, drafts and exchanges for B235/B236, lost or torn swap journals, `COPIES`, `REMOVED`, `.before`, `PUT_BACK`, cooldown wording, checkpoint identity and permission failures.
- **ALREADY RECORDED** — `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8456,8589,8592,8616–8622,8707,8715,8751` covers synthetic practice, reuse, isolation, the bounded correction and accurate reporting. I checked `CLAUDE.md:68–95`, `docs/TODO_CONSOLIDATED.md:655–656,894` on main and `docs/drafts/m1_regime_rerun_map_s892a/MAP_s892a.md:95–105`. B235 is now included in Alpha's record. I found no missing governing document.
- **NEW** — A premature success statement in the approval and an incorrect statement about the checkpoint on refusal. I also tested two combined faults, a reformatted checkpoint and an unnecessary journal read in the fallback.
- **CHANGES A RULING** — None. I did not search other hosts, the private repository, live state or the owner's practice runs.

# X-M1-REGIME-RERUN · R4 · Beta before commit · 2026-12-29 PST

I read `/mnt/scratch/beta_copies/regime-r4b-20261229` at `82dd435971e2364f80a0cfb676763806abac7cdb`. Both package copies matched SHA-256 `6a735e17cf7240e78e5d45338676a874032ac74a83b44257c33d78052190882a`. Applying the diff to that base in a temporary index and object directory produced tree `03ba79ba568d3aab7e079eb086e097ed2a0c4c6c` with no worktree differences. The request SHA-256 was `f12f57f87f80efa2d31143ba10756a640b5f3d08a4df6a3acccb65f02ca0c082`. Code anchors below refer to R4 unless marked otherwise.

`git status --porcelain` at first read on main `fb421201300837ca6b7dea4270adbf9e23c8307a`

```text
?? docs/exchange/to_beta/X-M1-REGIME-RERUN_R4_ALPHA_REVIEW_REQUEST_restored_only_when_it_is.md
```

In the review clone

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
| Q1 · Ownership | OBJECTION | THEORETICAL — I had to damage the earlier cleanup record as well as lose the current journal for a completed rerun to claim the later backups. |
| Q2 · Restoration | OBJECTION | LIVE — One journal read error left two new files live while the approval already said the rerun was put back. |
| Q3 · Honest practice refused | NO OBJECTION | — |
| Q4 · Limits, duplication and cost | SUGGESTION | — |

**The R3 single-loss defect is closed.** The remaining LIVE issue is what recovery reports before it has succeeded. I saw no false `PUT_BACK` from the single read error. I needed a second fault in addition to losing the journal to reproduce a mixed workspace at the seal.

## Q2 · Two reports get ahead of recovery

**1. The saved approval.** I used the two-rename kill and injected one EIO on the current swap journal's next byte read (`tests/test_practice_loop_item54.py:2764–2778,3064–3085`). The start returned 2. The NPZ and Step 2 pin were still new, six backups remained, there was no new seal and the journal ended in `COPIES`. Yet `approval.json` already said `not_due (the rerun is put back)`. Clean starts returned 0, 0. All ten hashes or absences matched at the old model's seal, the journal gained one `PUT_BACK` and all three draws were sealed, graded and released once.

The code writes that text when it sees an unsealed interrupted approval, before it opens the journal for rollback (`agents/watcher_loop.py:2463–2473,2482–2484,3769–3771`). The existing test expects the phrase after success (`tests/test_practice_loop_item54.py:2657–2661`). Keep the cooldown decision and write only its known reason, for example `not_due (rerun interrupted before seal)`. The journal already records successful rollback.

**2. The refusal shown to the operator.** I killed the approval just after the new checkpoint was written, then wrote different bytes to the live model as in Alpha's interference test (`tests/test_practice_loop_item54.py:2458–2463`, `tests/test_s965a_regime_leftovers.py:162–185`). Recovery correctly preserved that model, returned 2 and withheld both `PUT_BACK` and the seal. It said “every other file of the rerun is the old one again.” Two paths still differed. The checkpoint retained the killed run's SHA-256 prefix `cbd042391ec6`, versus `c6dbba1dd985` before approval.

The mismatch refusal comes **before** checkpoint restoration. Its claim covers more than the checked `old` map (`agents/watcher_loop.py:3746–3751,3761–3766,3786–3797`). The new test checks the phrase only after two renames, before the checkpoint changes (`tests/test_s965a_regime_leftovers.py:173–182`). Keep the per-file advice and say “Restoration is incomplete. The checkpoint has not yet been checked.” Exercise this later kill in the existing test. Neither correction needs a new recovery state or a change to when files move.

## Q1 · Ownership and the limits of the fallback

The current list now bypasses the earlier journals. Without it, a readable `REMOVED` cancels that journal's claims. Item 26 deletes the named copies before appending that event (`agents/watcher_loop.py:3769–3785`, `agents/retrain_check.py:83–93,115–118`). The passing R4 missing and torn current-list cases check two refusals, unchanged files, no seal or success record, then complete recovery when the list returns. The earlier-journal fault remains unused with an intact current list (`tests/test_s965a_regime_leftovers.py:109–159`).

I repeated the five-draw sequence with cycle 2 successful and cycle 4 killed after two renames. I removed cycle 4's journal and added **one further fault per workspace**.

| Further fault | Observation |
|---|---|
| Truncate only cycle 2's final `REMOVED` to an invalid fragment | The old list claimed all eight later backups by name. |
| Leave cycle 2 intact and deny directory listing on the workspace, `models` and `models/reinforcement` only during rollback | I confirmed `PermissionError` on all three listings. The glob reported no backups. |

In both cases the restart returned 0, wrote `PUT_BACK, REMOVED` and completed cycle 4. The NPZ and the actual pin still differed at the seal. All five draws passed the once-only check, but the next retrain refused because the recipe changed (`tests/test_practice_loop_item54.py:1494–1497,1513–1519,2318–2322,3060–3061`, `agents/retrain_check.py:484–492,602–611`). I did not establish that a kill alone produces either combination.

I also simulated a short final write during cycle 2 cleanup, synced the five-byte fragment `{"clo` and killed the approval. Restart returned 0 and cycle 2 became `COMPLETE_RECOVERED`. The retry appended its `REMOVED` directly to the fragment. The combined line was invalid, so the last parsed event was still `COPIES` (`agents/watcher_loop.py:236–245,259–273,2481–2484,2504–2512`, `agents/retrain_check.py:83–93`). After the separate cycle 4 journal loss, the six backups were discounted and the database and pin still differed at the seal. This shows how the stale claim can survive a clean restart. I injected the short write.

Python 3.10's wildcard selector suppresses permission errors (`agents/watcher_loop.py:259–273,3770–3788`, `/usr/lib/python3.10/pathlib.py:438–460`). With no current rows the final hash check has nothing to check. In this fallback, propagate failed listings and reject an earlier regime claim if its cycle already completed or its recorded old hash conflicts with the backup. Preserve the item 26 case, whose `COPIES` lacks the old hashes (`agents/retrain_check.py:709–723`). I found no intact, normally completed cleanup that orphaned its own backup.

## Q3 · Normal recovery and the pin

I found no new refusal of an undamaged practice run. The ordinary Step 3 failure, stop between steps, interrupted copy and post-checkpoint kill use the existing old-model path (`tests/test_practice_loop_item54.py:2370–2399,2427–2473`). The known item 26 leftover can still be identified, and an unowned backup still blocks recovery (`tests/test_s965a_regime_leftovers.py:13–52`). The pin in the snapshot and promotion now comes from the same helper. I saw `optimal_scorer_config.pin.json` change at rename two and match again at the recovery seal (`utils/step2_config.py:118–121`, `agents/watcher_loop.py:3746–3749`, `tests/test_practice_loop_item54.py:2318–2322`).

## Q4 · Stop reading once all backups are accounted for

The correction reuses the swap and adds no operating cap or new recovery function. The existing phase reader tracks clone and promotion state without computing backup ownership (`agents/retrain_check.py:54–71,163–176`). Full dispatch still requires approval in practice and ships off (`agents/watcher_loop.py:3572–3579`, `watcher_policies.json:215–218`).

One optional saving remains. In a direct temporary `_regime_close` check with no current list, an item 26 journal accounted for the only backup. An injected EIO on a subsequent, unrelated regime journal still interrupted recovery. Retry succeeded and left the item 26 backup alone. The loop decides whether to scan once at entry and keeps reading after `beside` empties (`agents/watcher_loop.py:3772–3782`). Break there. R3 already read those journals unconditionally (R3 `agents/watcher_loop.py:3772–3776`). This is no new restriction. I did not benchmark elapsed time.

## Finding 1 · A reformatted checkpoint loses byte identity

**THEORETICAL.** I added one trailing newline to the valid checkpoint before practice, verified that the cycle recorded its new digest, then killed just after checkpoint replacement. Recovery wrote `PUT_BACK` and sealed. Only the checkpoint differed at that seal. Its parsed object was identical and the old bytes equaled the recovered bytes plus one newline. The SHA-256 prefixes were `73484072de1c` before and `8e8655878cce` at the seal. I found no normal writer producing this difference.

The checkpoint is rebuilt from parsed context. Its rewritten hash is never compared with the recorded hash before success (`agents/watcher_loop.py:210–222,1459–1467,1487–1488,3794–3797`). Both standard writers use the same formatting (`scripts/make_loop_workspace.py:107–119`, `agents/watcher_loop.py:210–216`). Compare the existing writer's returned digest with the recorded one before claiming byte identity. This probe showed no model change from formatting.

## Evidence boundary

I compared the R3 and R4 review copies, checked the intervening item 54 test change against `9691f25..82dd435` and verified that the R4 delta reverse-checks cleanly. The staged whitespace check passed. All seven supplied log hashes and summaries matched the request. I did not rerun all seven suites.

I activated `~/venvs/torch`, unset both halt overrides for every launch, hid GPUs and ran the isolated review code with synthetic temporary workspaces and stand-ins. My first collection failed because the test helper directory was missing from the import path. I reran from temporary storage with only the review clone and its tests on the project path. In `test_s965a_regime_leftovers.py`, `test_practice_loop_item54.py` and `test_b140_loop_staged_name.py` I selected `test_s965a or test_kill_in_a_rerun or test_second_rerun or test_r2_3b or test_b140_loop_staged_name or test_failed_rerun_seals or test_undone_rerun`. **60 passed, 121 deselected, 151 subtests passed**, with four deprecation warnings.

The fault probes above were additional. The read-only clone rejected incidental dispatch logging. I checked the synthetic journals, approval, hashes and seals directly. Real steps, training, live operation and hit-rate evidence were **UNAVAILABLE** in this review. No rigs or live state were used.
