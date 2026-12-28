# X-M1-ITEM52 · R3 · Beta before-commit review · 2026-12-28 PST

Base read in `/mnt/scratch/beta_copies/item52-r3-20261228` was `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. Code anchors below refer to that clone with the package applied. I reconstructed the index tree in memory as `571faaa39cfb8e4bcfc97eb1fdc9365dd74eb851`. Both supplied diffs and the staged diff matched SHA-256 `5af7dae882c9c9257d5d686cd9071c2a34fb58da6ccb88464365dadd038498a8`. The diff passed `git apply --check` on main.

`git status --porcelain` at first read on main `4ed967a0ae1415d5ead10528074d97b1a282940b`

```text
?? docs/exchange/to_beta/X-M1-ITEM52_R3_ALPHA_REVIEW_REQUEST_strict_setting.md
```

In the review clone

```text
M  chapter_13_diagnostics.py
M  pool_contract.py
M  tests/test_loop_real_cycle.py
M  tests/test_stage_release_k3.py
M  tests/test_watcher_loop_lane_a.py
M  watcher_policies.json
```

## Prior record

I checked the R1–R3 requests, R1–R2 reviews, deferred rows, owner logs, Four-Track handoff, score and learning loop. I searched the rulings, proposals, chapter audits, TODO and exchange for the cutoff, repeated keys, marker read faults, path resolution and marker hashes. I traced the readers, writers and grading callers. I did not search other hosts, private repositories or unrelated history.

**Finding 1 · ALREADY RECORDED governing rule omitted from the request's list.** `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt:9-14` and `AGENTS.md:177-181` cover each input used by a step. R1 review line 79 applied this to the switch. The marker is also a decision input. See finding 2.

- **ALREADY RECORDED** — `docs/TODO_CONSOLIDATED.md:299`, `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:66,94,111`, `docs/TFM_SCORE.md:16-21,47-49` and `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8458,8478-8490,8515,8540` govern this review. The cutoff concerns sealed counts. Activation remains Michael's decision.
- **ALREADY RECORDED** — R2 review lines 39–72 and 78–88, `docs/exchange/DEFERRED.md:82-83` and R3 request lines 30–36. I verified the duplicate-switch, relative-marker and policy-lookup corrections. The ledger-directory link limit remains separate.
- **NEW** — An unusable absolute path in a marker can exempt a stream with an ordinary ledger path. I also tested finality after a transient marker read failure. No change of ruling proposed.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Can a seal at or after the draw still count with the switch on? | OBJECTION | THEORETICAL — A misplaced replay declaration with an invalid absolute path can bypass the enabled policy, and the normal writers do not produce that declaration. |
| Q2 · Replay, practice and real stream classification | OBJECTION | THEORETICAL — The same malformed marker can exempt a real stream, and a marker read fault can permanently refuse a replay grade if the replay stream itself has the cutoff enabled. |
| Q3 · Other callers of `load_json_safe` | NO OBJECTION | — |

**No LIVE objection remains.** The two rows share one bypass. Neither holds a commit. The package ships off at `watcher_policies.json:241-244`.

## Q1 · The strict switch read works

The loop and both manual routes reach the shared decision before grading (`agents/watcher_loop.py:1519-1528`, `chapter_13_orchestrator.py:209-222,502-506`, `chapter_13_diagnostics.py:1865-1878,1478-1482,410-418`). Repeated decision keys become null and fail validation. A missing file or absent top-level block still means off. With a schedule, equality and later seals are refused (`chapter_13_diagnostics.py:294-320`, `pool_contract.py:1702-1719`).

KE10 passed, including both orders of the repeated settings and the edit above the shipped block (`tests/test_stage_release_k3.py:1212-1265`). I also tried an escaped spelling of `mode`, three copies of the block including an escaped key, and EIO on policy `lstat`, `stat` and open. Each stopped before a grade line in both modes. Repair followed by a retry in the opposite mode wrote one `ERROR_NOT_FROZEN`. I found no case where the switch reader itself interpreted a single on value as off.

## Q1 and Q2 · An invalid absolute path can grant the exemption

I used the synthetic late stream and shared grader at `tests/test_stage_release_k3.py:254-263,305-312,1146-1163`. The seal was 09:00:01 UTC. I set the draw to 09:00:00 with `all_new_draws=False` and 09:00:01 with `True`. Each run started with fresh files, one on value and a normal directory `D/predictions`. Without a marker both refused.

I put `loop_workspace.json` in `D`, with the expected schema, replay mode, absolute workspace `D` and ledger directory `D/predictions`. Here `D` stands for the full absolute path. I varied one field at a time.

| Field | Value | Result in both modes |
|---|---|---|
| workspace | `D/missing/..` where `missing` does not exist | Counted hit |
| stream.ledger_dir | `D/watcher_policies.json/../predictions` where the policy is a regular file | Counted hit |
| workspace | `D/alias/..` where `alias` links to another folder's child | Refused normally, counted hit with EIO on that alias's `lstat` |

For each bypass both counted flags were true and there was no policy record. Removing the marker and switching caller mode left the grade bytes unchanged with zero new grades. The ledger and its parent were never links. Finality follows `pool_contract.py:147-148,2282-2283,2381`.

`chapter_13_diagnostics.py:281-291,305-306` compares normalized strings. On this host `realpath` can discard a component followed by `..` even when lookup failed (`/usr/lib/python3.10/posixpath.py:412-437`). Even strict resolution returned the parent for the regular-file case. A small correction would keep the absolute checks and compare the original path strings to the two expected directories with `os.path.samefile` inside the existing error handling. It uses both filesystem identities and raised `NotADirectoryError` on my regular-file probe (`/usr/lib/python3.10/genericpath.py:94-102`).

## Q2 · Readable declarations and a temporary read failure

The normal layouts agree with the search at `chapter_13_diagnostics.py:280-288` (`scripts/make_loop_workspace.py:70-76,192-204,243-245,330-350`, `scripts/practice/run_practice_loop.py:277-288,341-359`). Valid replay and nested practice each opened the marker once and skipped the policy read in the decision. Repeated `stream` or `ledger_dir`, a wrong workspace and KE10's missing or relative names granted no exemption (`tests/test_stage_release_k3.py:1266-1295`). The two BAD rows in Alpha's `probe_s941a.log:12-13` assume a second marker read. I observed no such read.

**ALREADY RECORDED behavior, new retry evidence.** Alpha's `probe_s941a.log:24,33` shows that an unreadable marker leaves the check active. I used a replay layout with `loop_pub` and `loop_ledger` that passed `load_workspace` (`agents/watcher_loop.py:325-350`). With the replay policy on, the control graded a hit. EIO only on the subsequent marker open produced a final `ERROR_NOT_FROZEN`. A healthy retry kept that refusal. I reproduced the same result in nested practice with an enabled policy and schedule inside the stream. Neither layout needs that setting in normal operation.

The error handler treats an I/O failure like a missing declaration (`chapter_13_diagnostics.py:284-291`). If preserving replay through this fault, distinguish an absent marker from an indeterminate read and stop before appending when the latter would apply the cutoff. Never grant an exemption on a read error.

## Q3 · Existing callers

Only the marker and switch pass the hook. The other calls keep `pairs=None` (`chapter_13_diagnostics.py:135-156,204-206,226,236,284,314,621,633-637,690,1503,1688`). I compared the base and R3 readers on nine inputs with and without a default. All 18 matched on returned data, digest maps and exception type and text where applicable. These included nested duplicates, conflicting mode values, malformed JSON, invalid bytes, null and absence. Ordinary callers still get the last repeated value.

## Additional finding

**2 · NEW — Chapter 13 cannot trace the exemption to the marker bytes.** The marker read omits the hash sink and a match returns only a boolean. The exempt decision returns two nulls (`chapter_13_diagnostics.py:135-156,284-288,305-306`). I found no marker digest in the accepted replay's sealed block. That block records policy and schedule when used, and the general hash map is legacy-only (`chapter_13_diagnostics.py:532-569,1476,1620-1628`). Reuse the existing sink on the single marker read and carry its path and digest into the sealed record when it grants the exemption. This is a traceability gap with no observed count change of its own.

## Evidence boundary

I ran KE10, KE11 and the focused checks above in the torch environment with both halt variables unset, bytecode disabled and temporary synthetic files. KE11 matched the base on its normalized grade lines and sealed block (`tests/test_stage_release_k3.py:1337-1364`). All 19 supplied log hashes matched. I read the loop and manual integration tests (`tests/test_loop_real_cycle.py:678-740`, `tests/test_watcher_loop_lane_a.py:3203-3233`). I did not rerun those suites, launch a loop or pipeline, or measure hit rate.
