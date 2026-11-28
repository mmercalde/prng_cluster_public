# READY: H6 gates and mutants on the H6 code (selfplay NN, item 3 lane 1, fix pass H6) - 2026-11-28

Suite agent, Team Alpha. Worktree `/home/michael/tfm_worktrees/sub/20261128-085851-s3z_h6gates`, main 33f21ea plus
landing set v6 (`/home/michael/tfm_worktrees/_land_item3_v6`), copied byte for byte. sha256 prefixes checked before any
edit, all matched: selfplay_orchestrator.py f167bb4b80ce, modules/learning_telemetry.py e869f8592219,
tests/test_selfplay_nn.py 437555d731c5. Only `tests/test_selfplay_nn.py` was edited. No production code changed (both
production shas unchanged at the end, below). No commit, no push, no pipeline, no WATCHER, no relay, no GPU
(CUDA_VISIBLE_DEVICES="" on every python command). `find data -name '*.py' | wc -l` after the full run: 0.

## Prior record

1. Searches: none of my own beyond the inputs the lead named. Read `CLAUDE.md`;
   `docs/exchange/from_beta/X-SELFPLAY-NN_R3_BETA_REVIEW.md` Q2 (`:54-62`);
   `docs/drafts/selfplay_nn_v2/READY_H6_CODE_SELFPLAY_NN_20261128.md`;
   `docs/drafts/selfplay_nn_v2/READY_H6_SUITE_SELFPLAY_NN_20261128.md`.
2. Found: R3 Q2 items 1 to 3 (the faults); owner ruling, no Beta R4, fresh-copy proof follows (as quoted in the task and
   in the H6 code report `:14,18`); the H6 code report records the M-H5-NO-BASEEXC anchor break (`:122-128`) and the
   flag-set publication point (point 6, `:78`); the H6 suite report suggests the episode-1 flag assertion (`:112-115`).
3. Items: M-H5-NO-BASEEXC re-anchor `ALREADY RECORDED` (H6 code report `:126-128`). Episode-1 assertion `ALREADY
   RECORDED` (H6 suite report `:112-115`). Three new mutants `NEW` (asked by the task). The second run in G-SIGINT-EMIT
   (tamper `sigflag`, id SIGEMIT-SYNC) `NEW` (reason below). Nothing changes a ruling.
4. Not searched: the host, ser8 archives, the private repository, project files outside the repository.

## (1) The three SIGINT gates on the H6 code, unchanged

`CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all --only G-SIGINT-RECORD,G-SIGINT-SNAPSHOT,G-SIGINT-EMIT`,
suite sha 437555d7 (v6 as landed), log `data/h6gates/only_run1.log:5`:

`RESULT gates 3 passed, 0 failed, 0 skipped of 3 (skipped: none); mutants 0 killed, 0 not killed, 0 skipped of 0; wall 33s`

All three tampers still fire on H6 (each FIRED check is part of the pass). No tamper needed a fix.

## (2) to (4) What changed in `tests/test_selfplay_nn.py` (line numbers are the final file)

- `:3520-3527` M-H5-NO-BASEEXC re-anchored. Old anchor: the v5 clause (`if ... and not appended:` /
  `_record_raised_episode(...)` / `raise`). New anchor, exact, occurs once: `if self._lane1_details_wanted():` /
  `self._publish_on_interrupt(results, episode_num, e)` / `raise` (`selfplay_orchestrator.py:786-788`). The end-of-run
  call (`:795`) passes `None`, so it does not match. Same intent (the clause no longer records), credit unchanged
  G-INTERRUPT INTERRUPT-EPISODES.
- `:3528-3532` M-H6-NO-INTERRUPT-RECORD: the `('record', lambda: self._write_episode_record(...))` step of
  `_publish_on_interrupt` (`selfplay_orchestrator.py:1248`) becomes `lambda: <hit>`, so the record is not written when a
  result exists. Credit G-SIGINT-RECORD SIGREC-EPISODES.
- `:3533-3537` M-H6-NO-EVENT-GUARD: the `has_logged('inner_episode', ...)` guard in `_publish_missing_events`
  (`selfplay_orchestrator.py:1281`) becomes `if <hit> or True:`. Credit G-SIGINT-SNAPSHOT SIGSNAP-ONE-EVENT. (Chosen over
  "has_logged returns False" because it hits only the inner_episode event, as the task names.)
- `:3538-3543` M-H6-NO-FLAG-SYNC: `_sync_candidate_flag` (`selfplay_orchestrator.py:1263`) returns at once after its
  docstring. Credit G-SIGINT-EMIT SIGEMIT-SYNC.
- `:2913-2923` G-SIGINT-RECORD (task item 4), under SIGREC-EPISODES: the candidate file exists, its policy_id is episode
  1's, and the published record marks episode 1 is_candidate true.
- `:654-667` new tamper `sigflag` and `:2987-3013` a second run in G-SIGINT-EMIT, new id SIGEMIT-SYNC (plus the shared
  SIGEMIT-FIRED, SIGEMIT-CAND, SIGEMIT-UNFINISHED ids). The tamper wraps `os.replace`: after the real replace onto
  `learned_policy_candidate.json` it sends one SIGINT, so the signal lands after the candidate file is published and
  before `result.is_candidate = True` (`selfplay_orchestrator.py:1622-1625`, H6 code report point 6). Asserts: one
  episode; the candidate's policy_id is that episode's; the record marks it is_candidate true; exactly one
  policy_emission event for that policy id; run_finished false.
- `:169-180` gate doc block: the new ids, the sigflag run, the mutant list.

Why the second run (measured, then fixed): with only the sigemit run, M-H6-NO-FLAG-SYNC was applied and its code ran but
it SURVIVED (`data/h6gates/only_run2.log:9`, `failed_at=None`). Reason by reading: at the sigemit point (entry of
`record_policy_emission`, `selfplay_orchestrator.py:1639`) H5 has already set the in-memory flag (`:1625`), so the
record write in `_publish_on_interrupt` writes true with or without the sync. The sync is only observable when the
signal lands between `:1622` and `:1625`. The sigemit assertion was not changed; a second run was added at the point
where the sync is the only thing that sets the flag.

## Runs

Four gates and their credited mutants, after the edits, `--only G-SIGINT-RECORD,G-SIGINT-SNAPSHOT,G-SIGINT-EMIT,G-INTERRUPT`:

- before the sigflag run, `data/h6gates/only_run2.log:10`:
  `RESULT gates 4 passed, 0 failed, 0 skipped of 4 (skipped: none); mutants 3 killed, 1 not killed, 0 skipped of 4; wall 91s`
  (the one not killed: M-H6-NO-FLAG-SYNC, above).
- after, `data/h6gates/only_run3.log:10`:
  `RESULT gates 4 passed, 0 failed, 0 skipped of 4 (skipped: none); mutants 4 killed, 0 not killed, 0 skipped of 4; wall 120s`

Full suite, once, `CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all`, log `data/h6gates/suite_full.log`,
summary `data/selfplay_nn_v2_tests/run_20261128_090557/summary.json` (its `suite_sha256` = 8e9cd750..., the final file):

`RESULT gates 43 passed, 0 failed, 0 skipped of 43 (skipped: none); mutants 56 killed, 0 not killed, 0 skipped of 56; wall 629s`
(`suite_full.log:101`; process exit 0, `:102`). 40 gates + 3 SIGINT gates; 53 mutants + 3 new.

Kill lines (`data/h6gates/suite_full.log:96-99`):

```
KILLED M-H5-NO-BASEEXC G-INTERRUPT credited INTERRUPT-EPISODES failed_at=INTERRUPT-EPISODES applied=True ran=True origin=False
KILLED M-H6-NO-INTERRUPT-RECORD G-SIGINT-RECORD credited SIGREC-EPISODES failed_at=SIGREC-EPISODES applied=True ran=True origin=False
KILLED M-H6-NO-EVENT-GUARD G-SIGINT-SNAPSHOT credited SIGSNAP-ONE-EVENT failed_at=SIGSNAP-ONE-EVENT applied=True ran=True origin=False
KILLED M-H6-NO-FLAG-SYNC G-SIGINT-EMIT credited SIGEMIT-SYNC failed_at=SIGEMIT-SYNC applied=True ran=True origin=False
```

Failure texts (from `run_20261128_090343` mutant `gate.stdout`, the same mutants): NO-INTERRUPT-RECORD, record holds
only `sigrec_nn_ep001`, tmp present; NO-EVENT-GUARD, two `complete` inner_episode events for one policy id;
NO-FLAG-SYNC, candidate is this episode's but record is_candidate False; NO-BASEEXC, record holds only
`interrupt_nn_ep001`.

## Limits

- `origin=False` on 5 of 56 mutant rows: the 4 above and M-IDENTITY-HEAD (not touched here). `origin_ok` is not part of
  the kill rule (`tests/test_selfplay_nn.py:3669`: applied, ran the mutated path, failed at the credited id). By one
  look at `mutants/M-H6-NO-FLAG-SYNC/out_G-SIGINT-EMIT/origins.jsonl`, the orchestrator's origin record lists imported
  modules, and the orchestrator file runs as `__main__`; why other orchestrator mutants show True is [UNVERIFIED]. Not
  changed.
- The sigflag tamper rebinds `os.replace` in the orchestrator child; it fires once, only for a destination named
  `learned_policy_candidate.json`. If the code ever calls the replace by another name (for example
  `from os import replace`), SIGEMIT-FIRED fails with "never fired"; it cannot pass silently (`_sig_fired`, `:2873`).
- Synthetic small runs (60 survivors, NN 5 epochs). Nothing here is evidence about hit rate.

## sha256

```
8e9cd7508e292152245c9239c33a3a782bbbfc5b2ece21dc8d828e282d6134b2  tests/test_selfplay_nn.py
f167bb4b80ce35dfe72b82711ba03e84a6b747d279daf6e70d48b305d7ddca13  selfplay_orchestrator.py (unchanged)
e869f8592219de0c1f811f04292d1ca5643a6a576ac48d16fdf15a8b21835bde  modules/learning_telemetry.py (unchanged)
```
