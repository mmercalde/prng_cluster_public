# TFM session handoff 2026-12-03, addendum 2 (final state of this session, 11:10 PST)

Read this after `TFM_SESSION_HANDOFF_20261203.md` and its first addendum. Where they differ, this file is later and governs.

## 1. State in one paragraph

main = origin = public = `e67ea98`, tree clean. The hash-policy chain is closed (`df92f2e`, `aa29a31`). The runbook for the three Step 0-6 test runs is landed, self-contained and independently checked. Nothing has been launched. All rigs are powered down. The next act is the owner's: power the rigs, then run 1.

## 2. Landed today (all by the owner's hand, `owner_land`)

| Commit | What |
|---|---|
| `df92f2e` | Exchange X-HASH-POLICY: R2 request, Beta's review (no LIVE objection), ledger |
| `aa29a31` | Final hash patch (19 files) + TODO rows |
| `e67ea98` | Docs only, 6 files: the three-run runbook, its check, its ready note, the readiness report, the SUPERSEDED note on the 12-01 runbook, TODO |

Files of `e67ea98`, all under `docs/drafts/item7_v1/` except the TODO:
- `RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` (sha256 `f4d310d3...f643`). THE runbook. One file; it points at no other draft.
- `CHECK_RUNBOOK06_THREE_RUNS_20261203.md`: agent s79x's attack pass, 23 findings, all applied.
- `READY_RUNBOOK06_SINGLE_20261203.md`: one row per correction and how it was tested; two lead edits at the end.
- `REPORT_STEP0_6_READINESS_CHECK_20261203.md`: agent s76r's independent readiness check.
- `RUNBOOK_STEP0_6_TEST_RUN_20261201.md`: marked SUPERSEDED, kept as the record.
- `docs/TODO_CONSOLIDATED.md`: new row "Step 3 stale chunk on a rig"; note on the Step 0-6 row.

Not landed and not to be used: the two earlier 12-03 drafts (agents s75d and s77d). They exist only in agent worktrees.

## 3. Owner's words on record

File: `logs/e2e_session/OWNER_RULING_step06_three_runs_20261203.txt` (main tree, git-ignored).
- Three runs, one after the other, never at the same time. Run 1 = run I's Step 1 settings. Run 2 = tighter thresholds. Run 3 = a real search (more than one trial).
- "Fyi all rigs are powered down. When I decide to start the rest I will power the GPU PSU on and advise."
- NOT given: a go for any run; a survivor-volume cap one-off for any run; rulings on `--step2-apply`, the Step 2 trial count, netconsole.
- Scratch cleanup: "it seems like we should wait." Nothing was cleaned.

## 4. What run 1 needs, in order (runbook page "Before you launch")

1. Owner powers the rigs on and boots them to Proxmox. A rig boots Ubuntu by default (`boot-proxmox`). rig-6600b was also switched off at its outlet on 2026-12-01 22:00, so it needs its outlet and power button too.
2. Owner's fleet checks, by ssh (agents may not run them): P02, P02b, P02c, P03.
3. VM101 checks P04 to P09 (no GPU).
4. P10, the survivor-volume gate. [GPU] VM101 3080 Ti, about 30 s. Tell the owner first. Expected verdict: REFUSE, as for run I (phase 3 projection 2,370,136, phase 4 596,382, cap 50,000). That is an expectation from run I's record, not a measurement.
5. If REFUSE: stop. Run 1 goes on only with the owner's one-off in words, naming run 1 and the figures P10 printed. Run I's one-off does not cover it.
6. P11 (open the search), then the owner's go, then P12. [GPU] 24 rig cards plus VM101. No agent may be running at P12, or the launcher copy carries edit S4.
7. After WATCHER exits: P13 to P16, then section 6.8 (records).

Each run is one frozen pass. It is not a measurement of the learning loop and makes no hit-rate claim.

## 5. Open items

| Item | Status |
|---|---|
| Step 3 stale-chunk fix (failed chunk copy to a rig is hidden; off mode has no byte check) | OPEN. Coordinator-path code, Beta before commit. Needed before runs 2 and 3. Run 1 is covered by check P15b (scored seed set equals the NPZ seed set). I offered to start a build agent with an attack agent beside it; the owner has not answered |
| Run 2 thresholds | Not chosen. Probes with the volume gate, about 30 s each, [GPU], owner's launch (runbook 8.2) |
| Run 3 | Form not chosen (keep pins or drop them). U-34: do miner workers serve trial 2? Settle by reading, read-only agent, before run 3 |
| Owner choices still unruled | `--step2-apply` (recommended off), Step 2 trial count (default 100), netconsole armed or not |
| Full `wf_selftest` pass on current main | Not done. Lesson: do not run 8 suite pairs at once; memory guard floor 2048 MiB |
| Root `test_prediction_generator.py` | To retire, owner's hand (`git rm`) |
| s53d wording patch; Lane 1 reports unread | Carried from the first handoff |
| Scratch on VM101 | Not cleaned, owner said wait: `/mnt/scratch/s70p_lanes`, `s74p_lanes`, `alpha_wf`, `s73b`; `~/tfm_worktrees/land-hash-final`, `land-run06-docs`, `_read/*` |
| 282 GB VM101 image delete | Not approved |

## 6. Lessons from this session

- An attack agent that did not write the document found 23 problems that syntax checks passed. Three were checks or aborts that did not do what the text said. Run one on every runbook before it lands.
- `cd X && nohup cmd &` saves the subshell's pid, not the command's. Put the `cd` on its own line.
- `readlink` on the NPZ link gives the same text for every generation. Use `readlink -f`.
- `a | cut && echo yes || echo no` always says yes. The status is `cut`'s.
- Run I's Step 1 took 3 min 22 s under WATCHER (`gate12_20261126_145405.log:17` to `:359`), not 9 minutes.
- WATCHER can re-run Step 5 up to two more times on a health retry, 360 minutes each (`agents/watcher_agent.py:3470-3520`; `watcher_policies.json:134`).
- An owner statement made in chat is not on record until it is in a ruling file. Record it the moment it is said.
- Leave the `api-agent` route unforced: Anthropic, then DeepSeek, then subscription. I forced the subscription on four agents this morning against that rule.

## 7. Agents and cost today

| Agent | Kind | Route | Cost | Result |
|---|---|---|---|---|
| s70p, s74p | proof | subscription | n/a | hash proofs; s74p stopped unfinished |
| s75d, s77d | docs | subscription (forced, my error) | n/a | drafts, superseded |
| s76r | readonly | subscription (forced) | would have been $10.71 | readiness report, landed |
| s78d | docs | DeepSeek | $0.75 | self-contained runbook |
| s79x | attack | subscription (launcher rule for attack) | would have been $7.61 | 23 findings; 1 permission denial (`watcher_agent.py --help`) |
| s80d | docs | DeepSeek | $0.69 | all 23 applied; 0 denials |

DeepSeek balance: $20.49 before s80d, so about $19.80 now (not re-read). Anthropic credits: $4.00 available under a $5 hold, so the launcher skips it.

## 8. Working method for the next session

- VM101 browser: deviceId `337d9ee9-34bf-4c11-b6a3-c487c96374e1`. Terminal `http://127.0.0.1:7681` (host `zeus-ubuntu-vm`). Reader `http://127.0.0.1:7698/_read/` serves `~/tfm_worktrees/_read/*.txt`; page text cuts at 50,000 characters, so split long files with `sed`.
- Write files on VM101 with a quoted heredoc and compare sha256 with a local copy.
- Helper scripts are in `~/tfm_inbox/`. Agent worktrees are in `~/.local/state/api-agents/worktrees/`.
- Rules unchanged: nothing lands without the owner running `owner_land`; tell the owner before any GPU run; no ssh or ping to rigs by agents; nohup, not tmux; one thing at a time.
