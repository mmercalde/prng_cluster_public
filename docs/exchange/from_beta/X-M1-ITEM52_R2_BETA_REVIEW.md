# X-M1-ITEM52 · R2 · Beta before-commit review · 2026-12-28 PST

Base read in `/mnt/scratch/beta_copies/item52-r2-20261228` was `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. Code anchors refer to that clone with the package applied. I reconstructed its index tree in memory as `fd055c48922721da89039da01d6dbb39835f27b2`. Both supplied copies and the staged diff had SHA-256 `6d5726b417d98caf5b0733a41f320554bec552f8a806ff2f617bec8185f6161c`. The diff passed `git apply --check` on main.

`git status --porcelain` at first read on main `413b9258e93813379b3a15fa54a98370856c3fc4`

```text
?? docs/exchange/to_beta/X-M1-ITEM52_R2_ALPHA_REVIEW_REQUEST_unreadable_switch_stops.md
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

I checked R1, the R2 request, the owner logs, Four-Track handoff, score, TODO, Beta rulings, proposals, chapter audits and exchange. I searched for the cutoff, unreadable policies, repeated JSON names, marker damage and ledger aliases. I traced the grading callers and workspace writers. I did not search other hosts, private repositories or unrelated history.

- **ALREADY RECORDED** — `docs/TODO_CONSOLIDATED.md:299`, `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:66,94,111`, `docs/TFM_SCORE.md:16-21,47-49` and `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8458,8478-8490` govern scope. This review concerns sealed counts. Activation remains Michael's decision. I used the December 28 order as quoted in the R2 request at line 7.
- **ALREADY RECORDED** — R1 review lines 41-57, 65-71 and 77-79 cover failed reads, marker presence and the missing digest. Those reproductions are closed. Repeated names were discussed for other inputs in `docs/exchange/from_beta/X-NOTICE-WRITER_R1_BETA_REVIEW.md:68`.
- **NEW** — Conflicting switch values, a working-directory-dependent exemption, a lookup failure in declared replay and the alias case below. No change of ruling proposed.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Can a late seal still count? | OBJECTION | LIVE — A manual edit leaving both on and off in the same settings file silently produced a final counted hit in both grading modes. |
| Q2 · Which streams are exempt? | OBJECTION | THEORETICAL — A replay marker missing its workspace can exempt a real ledger when run from its root, but this requires a misplaced partial declaration matching that ledger. |
| Q3 · Refusing damaged or invalid settings | NO OBJECTION | — |
| Q4 · Parity with the base | SUGGESTION | — |

## Q1 · Conflicting settings survive validation

The loop and both manual programs reach the same decision (`agents/watcher_loop.py:1519-1528`, `chapter_13_orchestrator.py:209-222,502-506`, `chapter_13_diagnostics.py:1856-1868,1470-1473,401-409`). When that decision supplies a schedule, the comparison rejects equality and later seals (`pool_contract.py:1702-1719`).

The remaining problem is at parse time. Plain `json.loads` collapses repeated names before the mode check sees them (`chapter_13_diagnostics.py:140-156,304-311`). I inserted an enabled block at the start of a temporary copy of the shipped policy, leaving its existing off block at `watcher_policies.json:241-244`. I also reduced the failure to each of these inputs.

```json
{"grade_draw_time":{"mode":"on"},"grade_draw_time":{"mode":"off"}}
```

```json
{"grade_draw_time":{"mode":"on","mode":"off"}}
```

I used the synthetic late stream and shared loader in `tests/test_stage_release_k3.py:254-263,305-312,1146-1163`. The seal was 09:00:01 UTC. I tested one second late with `all_new_draws=False` and exact equality with `True`.

| Policy read | First grade | After replacing it with a single on value and switching caller mode |
|---|---|---|
| On followed by off, all three reproductions | `GRADED_HIT`, both counted flags true | Same grade bytes, still counted, zero new grades |
| Off followed by on in the same block | `ERROR_NOT_FROZEN` | Still refused, zero new grades |

The hash matched the conflicting bytes. The retry even returned the schedule hash while retaining the unchecked hit. Finality explains why repair comes too late (`pool_contract.py:147-148,2282-2283,2381`). This is a realistic hand-edit error on the documented activation path (R1 request line 26). I found no silent fallback after a successful read of a single unambiguous on value on the ordinary path.

**Smallest correction.** Reject repeated `grade_draw_time` at the top level and repeated `mode` in that block before collapsing them into a dictionary. Keep this local to the shared switch read, using the existing pairs-hook pattern in `utils/scraper_config.py:97-103,165-170` and the same bytes for hashing. Leave unrelated policy consumers alone. Extend KE10 with both orders, no append on conflict and one refusal after repair.

**Read timing.** In both modes I injected EIO at the policy lookup, removed the file after successful `lstat` or `stat`, denied read permission and supplied invalid UTF-8. Each named the file, wrote no grade and refused once after repair. A change from on to off after reading retained the on hash and refused. A change to off before opening, or from off to on after reading, used the off hash and counted. Absence at the initial lookup and a missing block still mean off (`chapter_13_diagnostics.py:296-311,557-560`). There is no memory of an earlier setting in that decision.

## Q2 · A missing workspace can mean the current directory

I verified that a stray empty object, a real marker and a replay marker naming another ledger left the check active. A declared replay and nested practice stream were exempt, including with an on policy in the nested folder. These match the writers at `scripts/make_loop_workspace.py:330-350` and `scripts/practice/run_practice_loop.py:277-288,328,341-359`.

I then removed only `workspace` from an otherwise matching replay declaration. `load_marker` passes the default empty string to `realpath` (`scripts/make_loop_workspace.py:139-147`). From the stream root this resolved to that root. From elsewhere it did not. On separate fresh fixtures with identical settings and absolute ledger paths, the former counted the late hit without a policy record and the latter refused it. An explicit empty string also counted from the root. The loop's own loader rejected the missing and empty cases with `WORKSPACE_PATH_MISMATCH` (`agents/watcher_loop.py:339-346`).

Require a nonempty explicit workspace before granting the exemption at `chapter_13_diagnostics.py:281-287`. No full loop startup validation is needed.

## Q3 · Scope of a stop

Stopping a real grade when the present file cannot establish its setting is proportionate. A prior off value cannot establish the current one. A missing file, an absent block and explicit off still allow grading. Invalid modes and unreadable content fail before the shared grader (`chapter_13_diagnostics.py:135-156,296-311,401-409`). The seven KE10 fault cases passed (`tests/test_stage_release_k3.py:1212-1249`). Q1 addresses a case where too little is refused.

## Q4 · Normal parity and one unnecessary stop

I compared the base and package using fresh fixtures, normalizing temporary paths and removing `graded_at_utc` from grade lines. Missing policy, replay and nested practice matched in grades and sealed block. For a real-shaped stream with explicit off or an absent block, grades matched and the block gained the policy record as intended (`chapter_13_diagnostics.py:557-560`).

A valid replay marker does not protect against EIO on the initial policy `lstat`. On that fault the base graded and R2 raised before any grade. A damaged policy body with the same marker was skipped successfully. The lookup precedes the exemption (`chapter_13_diagnostics.py:296-305`). Consider checking the declaration before propagating a policy lookup failure on an exempt stream. Keep the real-stream failure visible.

## Additional finding

1. **NEW · THEORETICAL — A failed lookup of a ledger-directory link can select the wrong policy folder.** I pointed a temporary second folder's `predictions` link at the original stream's `predictions`, keeping the original pointer, known log, grades and unambiguous on policy. Normally the late seal was refused. One EIO on `lstat` of that link during path resolution produced a counted hit with no policy record in both modes. A retry by the canonical path kept it. This was the same ledger, not a copy. I found no such alias required by the normal layout (`scripts/stage_release.py:377-383`).

   The policy uses non-strict resolution while grading opens the supplied path (`chapter_13_diagnostics.py:401-404`, `pool_contract.py:2371-2375`). Here Python treats that failed lookup as a non-link (`/usr/lib/python3.10/pathlib.py:1064-1079`, `/usr/lib/python3.10/posixpath.py:426-437`). If addressing this, propagate resolution I/O faults while preserving the existing genuinely missing-ledger behavior.

## Evidence boundary

I ran KE10, KE11 and the targeted probes above in the torch environment on temporary synthetic files. I verified all 17 supplied log hashes. I read the program and recovery tests (`tests/test_loop_real_cycle.py:678-740,2074-2108`) and G58 (`tests/test_watcher_loop_lane_a.py:3203-3238`). Alpha's results are in `s934_final/logs/new_cases.log:20`, `red_old_program.log:159-161`, `real_cycle.log:22` and `lane_a.log:55-57`. KX0 remains a failed control (`k3.log:19-28`). Independent full-loop verification was UNAVAILABLE within the review boundary. No live state, activation or hit-rate measurement was involved.
