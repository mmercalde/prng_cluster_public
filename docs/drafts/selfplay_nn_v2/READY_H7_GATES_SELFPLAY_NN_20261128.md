# READY H7 GATES: selfplay NN, H7 gates run on H7 code, one mutant each (item 3 lane 1) - 2026-11-28

Suite agent, Team Alpha. Worktree `/home/michael/tfm_worktrees/sub/20261128-100027-s4d_h7gates`. I edited only
`tests/test_selfplay_nn.py`. No commit, no push, no pipeline, no WATCHER, no relay. No GPU (CUDA_VISIBLE_DEVICES=""
on every python command). No rigs, no ssh. Owner-landed files are unchanged (`git diff --stat -- agents
agent_manifests watcher_policies.json miner` is empty). No .py file is left under `data/` (`find data -name '*.py'`
gives 0). Every run used the suite's fixture survivors, so nothing here is evidence about hit rate.

## Prior record

1. Searches: none beyond the brief's list. I read CLAUDE.md, `READY_H7_CODE_SELFPLAY_NN_20261128.md` and
   `READY_H7_SUITE_SELFPLAY_NN_20261128.md`. I read attack 4, READY_H6_CODE and READY_H6_GATES only where the H7
   reports cite them. [UNVERIFIED] I did not read those three in full. I did not search the catalog, TB_RULING,
   PROPOSAL, CHAPTER, AUDIT, TODO, BACKLOG, LEADS or exchange folders. Attack 4's Prior record covers this subject.
2. Records: attack 4 B1 to B3 (the faults). READY_H7_SUITE (the three gates; it says no mutants yet). READY_H7_CODE
   (the fixes the mutants undo).
3. Items: the three mutants are `NEW`. The faults and gates are `ALREADY RECORDED` (above). The fact that B2 has two
   layers is `ALREADY RECORDED` (READY_H7_CODE, B2 "Change" bullets). What this report adds is that G-SIGINT-STALE
   sees only the two layers removed together. Nothing changes a ruling.
4. Not searched: the host, ser8 archives, the private repository, and project files that are not in the repository.

## Setup

- **HEAD.** The worktree HEAD is `f0d99df`, not 33f21ea. f0d99df is one commit on top of 33f21ea. It adds only
  `docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md` (`git show --stat f0d99df`). No code differs.
- **Landing set.** I copied it from `/home/michael/tfm_worktrees/_land_item3_v7` byte for byte, using the brief's
  loop.
- **Prefixes.** All three matched before any edit: selfplay_orchestrator.py 73288a798ee3,
  modules/learning_telemetry.py 8500baf95a8f, tests/test_selfplay_nn.py 87bf4934c582.

## (1) The three H7 gates on the H7 code: all pass

Command: `CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all --parallel 3 --only
G-SIGINT-LOGWRITE,G-SIGINT-STALE,G-SIGINT-COUNTERS --no-mutants`. Log: `data/h7gates/h7_gates_run1.log`.

```
GATE_PASS G-SIGINT-LOGWRITE   32.2s
GATE_PASS G-SIGINT-STALE      29.6s
GATE_PASS G-SIGINT-COUNTERS   32.3s
RESULT gates 3 passed, 0 failed, 0 skipped of 3 (skipped: none); mutants 0 killed, 0 not killed, 0 skipped of 0; wall 32s
```

No gate failed, so I found no gate fault and changed no assertion.

## (2) One mutant per gate (tests/test_selfplay_nn.py)

| Mutant | Line | Edit | Credited |
|---|---|---|---|
| M-H7-STARTED-TRUSTED | `:3852` | `modules/learning_telemetry.py` has_logged: `if self._line_in_log(record_type, policy_id, state[1]):` becomes `if <hit> or True:`. A 'started' mark returns True, and the log is not read. | G-SIGINT-LOGWRITE SIGLOG-ONE-EVENT |
| M-H7-STALE-APPEND | `:3859` | `selfplay_orchestrator.py`: two edits. (a) The append guard `r is result or r.episode_id == result.episode_id` becomes `r is result` only (`:1260` in the code). (b) The except-clause clear `self._episode_in_flight = None  # H7 (attack 4 B2)` is removed (`:782` in the code). | G-SIGINT-STALE STALE-ONCE |
| M-H7-COUNT-ALWAYS | `:3867` | `modules/learning_telemetry.py` _count_once: `if key in self._counted_events:` becomes `if <hit> and False:`, so it always returns True. | G-SIGINT-COUNTERS CNT-TRAINED |

All three are 'exact' edits; each anchor occurs once. They are documented in the module docstring at
`tests/test_selfplay_nn.py:202-207`.

**Why M-H7-STALE-APPEND carries two edits (measured, not only by reading).** I first ran the single edit the brief
names (the episode_id check removed) as a probe, `M-PROBE-STALE-IDONLY`. It **survived**: `applied=True ran=False
failed_at=None` (`data/h7gates/h7_mutants_run1.log`, the SURVIVED line; the RESULT line there reads 3 killed, 1 not
killed of 4).

- `ran=False` means the mutated line never ran in G-SIGINT-STALE.
- The reason: under H7, the `except Exception` clause clears `_episode_in_flight` (`selfplay_orchestrator.py:782`).
  So the end-of-run SIGINT goes to the no-result branch of `_publish_on_interrupt` (`:1247-1257`), and the append
  at `:1260` is never reached. This matches READY_H7_CODE, B2, "`end_write`".
- So B2 is fixed by two layers, and the gate kills only their joint removal. That joint removal is the v6 shape of
  the fault.
- I removed the probe from MUTANTS before the full run. It is not in the delivered suite.

Neither single layer has a mutant that this gate kills. For the clear alone, this is by reading [UNVERIFIED, not
run]: the episode_id check would still block the second entry. If the owner wants each layer covered on its own,
the gate needs a scenario that leaves a result in flight while an entry with the same episode_id but a different
object is already in the list. By reading, no such path exists under H7.

**Mutant runs on the three gates** (`data/h7gates/h7_mutants_run1.log`, with the probe still present):
```
KILLED   M-H7-STARTED-TRUSTED G-SIGINT-LOGWRITE credited SIGLOG-ONE-EVENT failed_at=SIGLOG-ONE-EVENT applied=True ran=True origin=True
KILLED   M-H7-STALE-APPEND    G-SIGINT-STALE    credited STALE-ONCE       failed_at=STALE-ONCE       applied=True ran=True origin=False
SURVIVED M-PROBE-STALE-IDONLY G-SIGINT-STALE    credited STALE-ONCE       failed_at=None             applied=True ran=False origin=False
KILLED   M-H7-COUNT-ALWAYS    G-SIGINT-COUNTERS credited CNT-TRAINED      failed_at=CNT-TRAINED      applied=True ran=True origin=True
```

**`origin=False` on M-H7-STALE-APPEND.** This is the same as the existing CLI-gate orchestrator mutants. In the full
run, M-H5-NO-BASEEXC, M-H6-NO-INTERRUPT-RECORD, M-H6-NO-EVENT-GUARD and M-H6-NO-FLAG-SYNC are all KILLED with
origin=False (`data/h7gates/suite_full.log`).

- Cause: these gates run `selfplay_orchestrator.py` as the script (`__main__`). The origin log lists imported
  modules only. The mutant root's script path does appear in argv (`origins.jsonl` of the mutant run).
- origin_ok is not part of the KILLED test (`run_mutant`, `tests/test_selfplay_nn.py` "killed =" line).
- To check this, I briefly changed the origin check to use one final sha per file. Origin stayed False, so I
  reverted the change (`data/h7gates/h7_stale_origin_run.log`, 1 killed of 1). It is not in the delivered file.

## (3) Full selfplay suite, once

Command: `CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all`, run under nohup. Log:
`data/h7gates/suite_full.log:107`.

```
RESULT gates 46 passed, 0 failed, 0 skipped of 46 (skipped: none); mutants 59 killed, 0 not killed, 0 skipped of 59; wall 784s
```

The three new mutants are at `suite_full.log:104-106`, all KILLED at their credited ids. Summary:
`data/selfplay_nn_v2_tests/run_20261128_100535/summary.json`. This matches the expected 46 gates and 59 mutants
(56 from H7 code plus 3).

## sha256

```
7c67051489e75c37d070e10ce012f0d2b03115d8fb69bb719637021bed873619  tests/test_selfplay_nn.py
73288a798ee38462b1b2de1cb8e4194a7cbd1b8761af5ca95126f0cfd12dc5c9  selfplay_orchestrator.py (unchanged)
8500baf95a8f8ec8fadfce9515e451dbe10ec47f4eda735c0da1e603e5d06d0e  modules/learning_telemetry.py (unchanged)
1ab04a7d9d8febdc68d7c9c540615d1886c8e0ef40fd85f6567fa430f594ef89  data/h7gates/h7_gates_run1.log
f69a5fdab4fc1b1e3de44d3daadd663a09e5b71018dee7bbe91acfb96bb31207  data/h7gates/h7_mutants_run1.log
7951c482b37eba832148b6a4673e55b40c0510ae0a9fda7f726bbf624abe3f45  data/h7gates/h7_stale_origin_run.log
5e42926e2b139b863140b9c3cc8da491466ff3019f12ab47cfb6a45aeeed865a  data/h7gates/suite_full.log
```

The suite diff against `_land_item3_v7/tests/test_selfplay_nn.py` adds only the docstring block (`:202-207`) and
the three MUTANTS entries (`:3851-3871`).
