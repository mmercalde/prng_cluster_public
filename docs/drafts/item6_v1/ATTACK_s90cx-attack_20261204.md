BREAK: 2, WEAK: 3, NOTE: 5. Attack on s90c-ll13-lineage (LL-13 lineage fields), base f66b534, 2026-12-04.

| # | Class | Where | One line | Likely in real use |
|---|---|---|---|---|
| F1 | BREAK | chapter_13_acceptance.py:805, :809, :975 | Under `keep`, four malformed transform shapes crash with TypeError (rc 99, traceback) instead of a `lineage:` refusal; one shape crashes after ACCEPT has been logged | Low (keep is opt-in; the orchestrator copies transforms that already passed the loader's schema check) |
| F2 | BREAK | chapter_13_acceptance.py:795 | Default path (`drop`): a huge integer `fitness_delta` raises OverflowError, rc 99, nothing promoted; pristine promotes the same file, rc 0 | Very low (the orchestrator writes a float or null) |
| F3 | WEAK | tests/test_c13_lineage_ll13.py:288-299, :479-482 | Five mutants survive all four gates (sections other than filter unchecked, fingerprint length >= 16, schema check skipped when fingerprint is null, CLI prints one reason only, parent as list accepted) | X4 matters most: it is the silent loader fallback ML21 is meant to guard |
| F4 | WEAK | tests/test_c13_lineage_ll13.py:497-506; report "Inert" section | L4 [INERT-READERS] does not turn red for a new reader that calls `load_active_policy()` or imports the file-name constant; report says "a new reader turns L4 red" | Medium, over time (the import path is the normal way to read the file) |
| F5 | WEAK | tests/test_c13_lineage_ll13.py:66 | Two runs of the test file in the same second crash L1 with FileExistsError (run folder named to the second); "use every core" lanes in one tree will hit it | Medium when lanes share a tree; nil when run alone |
| F6 | NOTE | chapter_13_acceptance.py:788-797 (lineage_violations), report open point 1 | Default path differs from pristine for records whose lineage fields are present but malformed (now REJECT); disclosed by the report and asked for by brief item 3 | Low |
| F7 | NOTE | chapter_13_acceptance.py:833 vs :946 | validate resolves the mode from its `policies` argument, promote from `self.policies`; an API caller that passes a policies dict to validate only gets keep-validation and drop-promotion | Low (the CLI passes the same flag to both) |
| F8 | NOTE | chapter_13_acceptance.py:805, :982 | Under `keep`, NaN inside transforms passes the schema and is written as a bare `NaN` token into learned_policy_active.json (not strict JSON; Python reads it) | Low |
| F9 | NOTE | tests/test_selfplay_nn.py:2506-2509 | ARM-READER calls `SelfplayCandidate.from_file`; not re-run by the build (disclosed) nor here. By reading, from_dict never raises and the 12 old fields are unchanged | Low |
| F10 | NOTE | report, all sections | Every other claim checked holds (list below); 4/4 gates, 21/21 mutants and red-on-old reproduced | n/a |

No fix applied anywhere. Nothing committed, pushed or launched; no GPU, rig or draw history. Nothing
here measures pool hit rate; none of these findings bears on it directly, since lineage is record-only
and no counted path reads it (F4 is about whether that stays true).

## Setup

- Own worktree `/home/michael/.local/state/api-agents/worktrees/20261203-215034-s90cx-attack` at f66b534.
  `git -C <build> diff HEAD | git apply`; copied `tests/test_c13_lineage_ll13.py` and the READY report.
  `git diff | cmp - <(git -C <build> diff HEAD)` -> identical.
- venv `~/venvs/torch`, CPU only. Probes and mutant trees under `/tmp/s90cx_probe`, `/tmp/s90cx_mut`
  (scratch only; nothing here is cited as landed evidence, every result is reproducible by the commands below).

## Reproduced

- `python3 -u tests/test_c13_lineage_ll13.py` -> 4 passed, 0 failed (L1 ~25 s).
- `python3 -u tests/test_c13_lineage_ll13.py --mutants` -> `MUTANTS 21/21 killed`, rc 0.
- Red-on-old: `L_CODE_ROOT=<git archive HEAD> python3 -u tests/test_c13_lineage_ll13.py` -> L1 PASS,
  L2 FAIL, L3 FAIL (`unexpected keyword argument 'promote_lineage'`), L4 PASS. As reported.

## F1 BREAK: keep crashes instead of refusing (chapter_13_acceptance.py:805, :809, :975)

`lineage_violations` checks only that each section is a dict. It then hands the transforms to
`policy_transform.validate_policy_schema` (policy_transform.py:649-700) and `compute_policy_fingerprint`
(:590-646), which assume field types (`min_surv < 50`, `set(exclude_features)`, `sorted(exclude_features)`,
`start >= end`). Wrong field types raise. Probe (lineage_violations directly, base candidate valid):

```
keep_minsurv_str  {"filter":{"enabled":true,"field":"x","min_survivors":"5"}}   keep EXC TypeError '<' not supported between instances of 'str' and 'int'
keep_mask_int     {"mask":{"enabled":true,"exclude_features":5}}                 keep EXC TypeError 'int' object is not iterable
keep_mask_dicts   {"mask":{"enabled":true,"exclude_features":[{"a":1}]}}         keep EXC TypeError unhashable type: 'dict'
keep_window_str   {"window":{"enabled":true,"start_index":"a","end_index":3}}    keep EXC TypeError '>=' not supported between instances of 'str' and 'int'
```

All four give `[]` under drop (correct: drop does not judge content).

Worst case, CLI: `{"mask": {"exclude_features": 5}}` (mask not enabled, so the schema check passes and
no fingerprint is declared, so :809 is skipped). Validation ACCEPTs and logs it; then
`promote_candidate` computes the fingerprint at :975 and crashes:

```
cd run_c_mask_keep; PYTHONPATH=$W python3 $W/chapter_13_acceptance.py --policies pol.json --promote c_mask.json --promote-lineage keep
rc=99   "Error: 'int' object is not iterable"   files: acceptance_decisions.jsonl (result "accept"), no active file
```

With a declared fingerprint (`c_fp.json`, min_survivors "5"): rc 99 at validation, nothing logged.
Nothing is written to the active file in any case, so no unsafe promotion; the loss is that brief item 3
("refused with a clear message") does not hold for these shapes under keep, and in the mask case the
decision log says ACCEPT for a candidate that was never promoted.
Fix in one line: catch exceptions from the two policy_transform calls in lineage_violations and turn them
into a `lineage: transforms invalid: ...` violation.

## F2 BREAK: default path, OverflowError on a huge integer fitness_delta (chapter_13_acceptance.py:795)

`math.isfinite(10**400)` raises OverflowError. JSON reads a long integer literal as int.

```
c_big.json = valid candidate + "fitness_delta": 1 followed by 400 zeros
build  --promote c_big.json (no flag, drop):  rc=99 "Error: int too large to convert to float", no files written
pristine (git archive HEAD) same command:     rc=0, learned_policy_active.json + acceptance_decisions.jsonl + telemetry written
```

This is an input where main and the build differ with the option absent and the outcome is a crash rather
than a named refusal. Practically unreachable from the orchestrator (`fitness_delta` is a float difference,
selfplay_orchestrator.py:1640). Fix in one line: catch OverflowError (or test `abs(d) <= sys.float_info.max`)
and report it as a `lineage: fitness_delta` violation.

## F3 WEAK: five surviving mutants

Each built as a copy of the build file in a symlink tree, run with `L_CODE_ROOT=<tree> python3 -u
tests/test_c13_lineage_ll13.py`, one after another (see F5). All four gates PASS on each:

| Mutant | Change | Why it survives |
|---|---|---|
| X1 | :780 `for sec in ("filter",):` | MALFORMED has a non-object section only for filter (test :291) |
| X2 | :789 `len(f) >= 16` | only a too-short fingerprint is tested (`fp_short` "abc"); a 17+ char hex string is accepted under drop |
| X4 | :806 `if not ok and f is not None:` | the bad_schema fixture (test :285) always declares a fingerprint; with `fingerprint: null` a schema-invalid transforms promotes under keep and the loader then falls back to an empty baseline without telling anyone (policy_conditioned_episode.py:161-165), the exact case ML21 claims to cover |
| X5 | :1145 print only the first `lineage:` reason | MAL-CLI checks one malformed field per record |
| X6 | :786 accept `parent_policy_id` as list/dict | only an int parent is tested (test :292) |

X3 (validate ignores the policies setting) is killed, but only by the LIN-MODE "maybe" check, not by a
policies-driven keep validation; no gate validates under a policies-file keep.

## F4 WEAK: L4 does not see indirect readers (tests/test_c13_lineage_ll13.py:497-506)

L4 greps tracked .py for the strings `promote_lineage` and `learned_policy_active`. A new Step-1-to-6 or
WATCHER script that does `from policy_conditioned_episode import load_active_policy` names neither
(`'learned_policy_active' in 'from policy_conditioned_episode import load_active_policy'` -> False), nor
does one that imports `LEARNED_POLICY_ACTIVE_FILE` or `SELFPLAY_ACTIVE_FILE`. Untracked files are not seen
either. The report's sentence "a new reader turns L4 red and asks for this re-check" holds only for a
reader that spells the file name. The inert claim is true today (checked: the only callers of
`load_active_policy` are policy_conditioned_episode.py itself and selfplay_orchestrator.py:171, :698).
One line: also grep for `load_active_policy`, `LEARNED_POLICY_ACTIVE_FILE`, `SELFPLAY_ACTIVE_FILE`.

## F5 WEAK: concurrent runs crash (tests/test_c13_lineage_ll13.py:66, :310)

Run folder is `time.strftime("run_%Y%m%dT%H%M%S")` and `mkdir(parents=True)` without exist_ok. Six
`L_CODE_ROOT=... ` runs launched together with `xargs -P 6`:
`FAIL test_L1_default_parity 0.00s CRASH: FileExistsError: [Errno 17] File exists: .../logs/c13_lineage_ll13_selftest/...`
(one run also got `FileNotFoundError: 'base'`). The build's own `--mutants` mode is not affected (it
reported 21/21). Lanes that share one tree (against the suite-lane rule, but it happens) will see a crash
that looks like a regression. One line: add the PID or a random suffix to the run folder.

## F6 NOTE: malformed-but-present lineage is refused under the default (disclosed)

Under `drop`, a candidate with e.g. `fingerprint: "ABCDEF0123456789"` or `fitness_delta: NaN` is now
REJECTed; pristine promoted it with the fields ignored. The report states this (open point 1) and brief
item 3 asks for it; brief item 2 only binds the absent case. A NaN `fitness_delta` is reachable in
principle: pristine check 3 (`candidate.fitness < min_fitness`, :852) lets a NaN fitness through, and the
orchestrator would then write `fitness_delta = NaN` (selfplay_orchestrator.py:1640). Owner's call.

## F7 NOTE: mode resolved twice from different sources (:833, :946)

`validate_selfplay_candidate(c, policies=P)` resolves from P; `promote_candidate(c)` resolves from
`self.policies`. If P says keep and the engine's file does not, the candidate is validated under keep and
promoted under drop (lineage silently not carried). The CLI does not hit this (it passes the same
`--promote-lineage` to both and both read the same `--policies` file).

## F8 NOTE: NaN inside transforms written under keep

`{"window":{"enabled":true,"start_index":NaN,"end_index":3}}`: `NaN >= 3` is False, schema passes, CLI
rc 0, and learned_policy_active.json line 23 holds `"start_index": NaN`; a strict JSON reader refuses it
(`json.loads(..., parse_constant=raise)` -> `ValueError: NaN`). Python's loader accepts it.

## F9 NOTE: test_selfplay_nn ARM-READER not re-run

Disclosed in the report. Not run here either (needs the NN fixture run). By reading, `from_dict`
(:263-280) keeps the 12 old fields and adds lineage only via keyword, so ARM-READER's
`policy_id`/`model_type` check is unaffected. UNVERIFIED by execution.

## F10: claims checked and holding

- Diff is one code file, +159/-16 (`git diff --numstat`); the 16 removed lines are blanks, signature
  lines, two `validate_selfplay_candidate(candidate)` calls, one `promote_candidate(candidate)` call,
  the `status=` line, the to_dict docstring and `return asdict(self)` (rewritten, not removed).
- Pristine blob: `git rev-parse HEAD:chapter_13_acceptance.py` = `cd6804a:...` = `91e070ba...`; cd6804a is the
  last commit touching the file.
- Line anchors in the report (:257-260 fields, :746, :758, :797, :872, :1093) match.
- `watcher_policies.json:94-101` has no `promote_lineage` key -> live default is drop.
- The orchestrator writes all four lineage fields (selfplay_orchestrator.py:506-509, set :1636-1680) and
  computes the fingerprint the same way the build checks it (`compute_policy_fingerprint({"transforms": transforms})`, :1651).
- `agents/watcher_dispatch.py:215-217` reads the candidate file only.
- The loader falls back silently on a schema failure (policy_conditioned_episode.py:161-165).
- No caller of `validate_selfplay_candidate` / `promote_candidate` outside chapter_13_acceptance.py and tests
  (`git grep`; install_phase9a_acceptance.sh is the historical patch script).
- Scope: nothing outside the brief was changed (no proposer, hit validator, trend record, registry,
  manifests, orchestrator).
