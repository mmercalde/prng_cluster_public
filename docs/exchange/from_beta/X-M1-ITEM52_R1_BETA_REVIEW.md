# X-M1-ITEM52 · R1 · Beta before-commit review · 2026-12-27 PST

Base read in both checkouts `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. Code anchors below refer to the applied review clone `/mnt/scratch/beta_copies/item52-r1-20261227`. Its index tree matched `3e8fa5d50a6944a5273177e6279500d29efc7bca`. The supplied diff and `git diff --cached` both hashed to SHA-256 `2250f01d018ae0c5781acc32853f33f99bed9666a8aa96910c3d638b48f68203`.

`git status --porcelain` at first read in the main checkout

```text
?? docs/exchange/to_beta/X-M1-ITEM52_R1_ALPHA_REVIEW_REQUEST_seal_and_draw_time.md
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

I searched the owner rulings, Four-Track handoff, score and withdrawn test, grading plans, TODO, Beta rulings, proposals, chapter audits and exchange for the scheduled cutoff, finality, policy read failures and workspace markers. I traced the non-test grading callers and the workspace writers. I did not search remote hosts, private worktrees or unrelated history.

**Finding 1 — ALREADY RECORDED, omitted from the request.** `docs/TFM_SCORE.md:3,16-21,47-49` governs scoring. It retains items 52/53 and still scores predictions without proof as unsealed. The old first-counted-draw condition cannot determine activation. See `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:6154-6157` (RF below) and `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:66,94,111`. I read “not counted” here as excluded from the sealed hit rate. This package does not establish the all-draw score.

- **ALREADY RECORDED** — `docs/TODO_CONSOLIDATED.md:299,672`, `logs/e2e_session/OWNER_RULING_open_questions_20261209.txt:10` and RF:124 give the switch history. RF:8458,8478-8490 authorize the small shared correction, preserve practice and reserve activation to Michael. The last instruction also rules out relying on an operator workaround.
- **ALREADY RECORDED** — Request lines 43-48 cover wrong settings, copies, schedule drift and retry limits. `docs/TODO_CONSOLIDATED.md:624` records older optional-input defaults. **NEW** here is their consequence for a valid enabled stream policy and an irreversible grade, plus the marker and input-record gaps below. No change of ruling proposed.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Can a late seal count? | OBJECTION | LIVE — A read error on an unchanged enabled policy let a late seal become a final counted hit through the shared grader. |
| Q2 · Timely seals and recovery | NO OBJECTION | — |
| Q3 · Off and ordinary practice/replay | NO OBJECTION | — |
| Q4 · Stream location and marker sufficiency | OBJECTION | THEORETICAL — The bypass needs a stray marker in the real stream or an enabled policy inside the nested practice stream, neither of which the normal layouts require. |
| Q5 · Existing finals | NO OBJECTION | — |

## Q1 · A failed policy read silently disables the check

The loop passes the stream ledger to the orchestrator. Both programs reach the same sealed loader (`agents/watcher_loop.py:1519-1528`, `chapter_13_orchestrator.py:209-222,502-506`, `chapter_13_diagnostics.py:1830-1843,1443-1447,377-385`). The shared comparison is correct when reached. It uses the later of generation and durable receipt, rejects equality and retains the publication and outcome-known checks (`pool_contract.py:534-535,1702-1726,1737-1755`).

The failure is earlier. `chapter_13_triggers.py:75-84` returns an empty dictionary on an I/O or JSON error. `chapter_13_diagnostics.py:280-287,377-385` then omits the schedule. A readable scraper config cannot prevent this.

I used the synthetic K3 fixture (`tests/test_stage_release_k3.py:254-263,305-312,1146-1163`). The draw was at 09:00:00 UTC, the seal at 09:00:01, knowledge at 20:00 and publication at 21:00. I called the loader directly with both values of `all_new_draws`, switching to the other value on retry.

| Stream policy, always set to on | Result in both modes |
|---|---|
| Readable | `ERROR_NOT_FROZEN`, both counted flags false |
| Injected EIO only on opening that policy | `GRADED_HIT`, `counted_due` and `counted_due_new` true |
| Readable again, same version | `GRADED_HIT`, still counted, zero new grades, config hash present |

I also denied read permission on the temporary policy at exact equality. The hit persisted byte for byte after permission returned. Checking the first grade afterward cannot undo it.

**Smallest correction.** At the shared policy lookup, distinguish true absence and explicit off from failure to read or parse a present file. Surface the latter before calling the grader. Keep the comparison in one place. Reuse the storage handling in `chapter_13_diagnostics.py:97-107,115-129`. Repeat the one-read fault with a valid on file. Expect no grade on failure and one refusal on retry. Keep the missing-file and off controls.

## Q2 · Target time and retries

The schedule uses the target's local date and session, including when graded later (`pool_contract.py:1677,1715-1719`, `utils/draw_source_decide.py:332-337`, `configs/scraper_6p2.json:3`). KE10 passed both clock changes and evening UTC rollover. I also first graded the V2 target on V4. Equality was refused and a seal one second early counted with `publication_records`.

With the scraper config temporarily missing I saw zero grades, then a timely hit after it returned. Schedule lookup precedes append (`chapter_13_diagnostics.py:290-308,377-379`, `pool_contract.py:2400-2406,2497-2507`). Recovery has limits. The loop reads the schedule before starting the child. Two child failures can stop the cycle for a person (`agents/watcher_loop.py:2826-2834,3139-3142,3183-3191,2515-2522,4003-4008`). A changed schedule can move the cutoff either way, as disclosed in request line 46. These answers assume the intended schedule remains in force.

## Q3 and Q4 · Where the marker works

The resolved ledger's grandparent is the right real stream root (`scripts/stage_release.py:377-383`, `scripts/make_loop_workspace.py:192-204`). The switch ships off (`watcher_policies.json:241-244`). KE11 matched base grades and sealed output after time and path normalization for its missing-switch cases. KE10 covered explicit off (`tests/test_stage_release_k3.py:1169-1191,1245-1272`). Off still adds a policy lookup.

Replay puts its ledger directly under the marked workspace. Practice puts it at `<workspace>/data/practice/<id>/predictions/sealed_pools.jsonl` and writes the marker at `<workspace>` (`scripts/make_loop_workspace.py:330-350`, `scripts/practice/run_practice_loop.py:25,277-288,328,341-360`). G58 checks replay and a colocated marker (`tests/test_watcher_loop_lane_a.py:3209-3228`).

My synthetic practice marker passed `load_workspace` (`agents/watcher_loop.py:325-350`). Workspace policy on alone preserved the hit. Adding the enabled policy and schedule at the nested stream changed it to `ERROR_NOT_FROZEN`. Conversely, an empty marker or dangling marker link at a synthetic live-shaped root let the late hit count in both modes. `os.path.lexists` alone grants the exemption (`chapter_13_diagnostics.py:284-287`). Use the existing workspace declaration and its ledger location to identify practice/replay. A stray filename should confer no exemption.

## Q5 · Finality

I switched a previously counted late fixture from off to on. No new grade was written and the grade bytes stayed identical. Finality follows ledger line and line hash (`pool_contract.py:147-148,2282-2283,2381`). Existing release holds still apply (`pool_contract.py:2315-2325`). Keep that behavior. A counted line's `draw_time_utc` shows the comparison ran. Its absence cannot date the grade given Q1. The result's config hash describes this read, and the reduced due-grade view omits the timestamp (`pool_contract.py:1752-1755`, `chapter_13_diagnostics.py:507-511,533-534`).

## Additional finding

**2. NEW — The switch input is unrecorded.** The scraper hashes the bytes it parses (`utils/scraper_config.py:250-262`). The new stream policy read returns no digest (`chapter_13_triggers.py:75-84`), and the sealed result records only the schedule input of this pair (`chapter_13_diagnostics.py:499-534`). Record the stream policy path and SHA-256 from the same read in Chapter 13's execution evidence under `AGENTS.md:177-181`. The later diagnostics policy may be a different file and its hash sink is legacy-only (`chapter_13_diagnostics.py:1440-1442,1468`).

## Evidence boundary

I ran KE10, KE11 and the probes above under the torch environment with synthetic temporary files only. I matched all 17 supplied log hashes. For the two command-line programs I read Alpha's tests and results (`tests/test_loop_real_cycle.py:680-691,706-726`, `real_cycle.log:22`, `new_cases.log:20`, `planted_fault.log:196-199`). KX0 crashed on both trees with the same missing baseline attribute (`k3.log:19`, `k3_on_main.log:17`). An independent end-to-end loop run was UNAVAILABLE under the request's limits. No live state, activation or hit-rate measurement was involved.
