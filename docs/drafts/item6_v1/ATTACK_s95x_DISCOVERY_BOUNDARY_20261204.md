# ATTACK s95x: discovery-boundary refusal for the Step 1 cheap screen

Team Alpha (Claude), attack agent. I did not write this code. One round. Worktree
`/mnt/scratch/tfm_worktrees/s95x`, main `549b73a` plus the uncommitted s95a/s95c files. The six
files' sha256 values match the READY's "after this pass" list (`4ee6758e…`, `f9c721a4…`, `9bd13ab1…`,
`13dd0fe8…`, `a2672661…`, `c3dcfc4b…`). I committed and pushed nothing, and fixed no code. I used
no pipeline, rig, GPU or relay. Every probe uses synthetic fixtures only: the boundary suite's F6/P
and the random-screen suite's 2,000-row fixture. I never opened the real draw history.

Probe: `tests/attack_s95x/probe_s95x.py`
(`S95A_SCRATCH=/tmp/s95x_scratch python3 -u tests/attack_s95x/probe_s95x.py [A1 A2 A3 B1 C1 D E1]`,
in `~/venvs/torch`). It ran in about 40 s on CPU. Its scratch files are under `/tmp/s95x_scratch/attack`.

## Prior record

**Searches run** (this worktree):

```
grep -rlis "TFM_DISCOVERY_BOUNDARY_EXTRA\|discovery_boundary\|discovery boundary" docs/PROJECT_FILE_CATALOG.md \
  docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md \
  docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/item6_v1/
grep -n -i "env\|seam\|derivative" docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md
```

**Hits read:**
- `docs/TODO_CONSOLIDATED.md:98`: the boundary is DECIDED and was "not enforced in code yet".
- `docs/drafts/item6_v1/READY_S95A_DISCOVERY_BOUNDARY_20261204.md`: the candidate's own record. It
  covers reader table rows 1-14, the fix pass, and the "Still not bound" list. It names
  `TFM_DISCOVERY_BOUNDARY_EXTRA` as "a second path worth a reviewer's eye".
- `docs/drafts/item6_v1/PRIOR_RECORD_LL12_LL14_20261204.md:83`: decided, not enforced.
- `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md` (Q3, as cited by the READY). Its
  replay with a verified derivative is UNAVAILABLE (`:70`).

**Labels:**
- A1-A3 (the seam accepts any history whose `end_exclusive` equals its row count): `NEW`. The READY
  says the seam "cannot widen the committed file" and "names prefix histories only". This attack
  shows it can name the full history under other bytes, and any relabelled slice.
- B1 (the plan hashes the file and then parses a second read): `NEW`.
- C1 (a pruned-only study is accepted on resume): `NEW`. It refines READY reader 12.
- D1-D3 (the tool's output and temp names inside the repo): `NEW`.
- E1 (the saved results carry no boundary record): `NEW`.
- Readers 7, 8, 11, 13, 14 on a refused or post-search run: `ALREADY RECORDED` in the READY reader table.
  They are a status, not a finding.

**Not searched:** the host, ser8 archives, the private repository, project files that are not in the
repository.

## Verdicts

| # | Attempt | Verdict | Severity | Probe |
|---|---|---|---|---|
| A1 | Env seam names the full history under other bytes | **BREAK** | **LIVE** (operator-reachable) | `A1` |
| A2 | 4402-row relabelled slice, no seam / with seam | HELD / **BREAK** | **LIVE** (same seam) | `A2` |
| A3 | A1 end to end through `optimize_window` | **BREAK** | **LIVE** (same seam) | `A3` |
| B1 | File replaced between the plan's hash and its parse | **BREAK** | THEORETICAL | `B1` |
| B2 | Same swap seen by the miner worker per trial | HELD | — | `B1` (second line) |
| C1 | `--resume-study` of a derived-anchor study whose trials are all PRUNED | **BREAK** | THEORETICAL | `C1` |
| D1 | Prefix tool output path inside the repo, name not `*.json` | **BREAK** | THEORETICAL | `D` |
| D2/D3 | Interrupted tool run leaves `OUT.tmp.<pid>`, which is not git-ignored | INFO | THEORETICAL | `D` |
| D4 | Tool: same bytes twice, never overwrites | HELD | — | `D` |
| E1 | Can a reader of the saved outputs tell which boundary governed the run? | INFO (gap) | THEORETICAL | `E1` |
| — | Non-screen run unchanged | HELD | — | code read |
| — | Other routes into the screen scorer or miner (n_parallel, other strategies, PWC/ZMQ) | HELD | — | code read |
| — | Step 0 context forged with `record_count` ≤ 4402 | HELD | — | code read |
| — | Committed file swapped for a 4402-row non-prefix file without the seam | HELD | — | `A2` (A2a) |
| — | Work done before the refusal | HELD for values; ALREADY RECORDED for reads | — | code read |

## Breaks

### A1-A3: the test seam can name the full history, or any slice of it (LIVE)

`resolve_settings` (`utils/discovery_boundary.py:112-133`) checks the committed file first. If the
loaded history's sha256 is neither the committed `draw_history` nor its `source_history`, it reads
`TFM_DISCOVERY_BOUNDARY_EXTRA`. The only limit on that file is `record_count > end_exclusive`
(`:122`), and `load_settings` already requires `end_exclusive <= record_count` (`:90`). So any extra
file with `end_exclusive == record_count` is accepted, for a history of any length and any content.

A sha256 match against the committed file is a match on bytes, not on rows. Any byte change to the
real full history (one trailing newline, `indent=1`, another key order) gives a history the
committed file does not name. The seam then governs it with whatever end the operator writes.

- **A1** (trace level, real numbers): the committed file is a synthetic mirror of the real one
  (`draw_history` = P, 4402 rows; `source_history` = F6, 6000 rows). F6 plus one newline is
  refused without the seam. With an extra file `{end_exclusive: 6000, draw_history: sha(F6+"\n"), 6000}`,
  `enforce_screen_run` **passes** with `end_exclusive 6000`, `max_selection_index 4799`,
  `max_window_index 4699`.
- **A2** (relabelled slice, the same row count as the prefix): 4402 rows carrying the draws of F6 rows
  `[1598, 6000)` under the dates and sessions of rows `[0, 4402)`. With the committed file alone it is
  refused ("is not the history"): **HELD**. Through the seam with `end_exclusive 4402` it
  **passes**. 1598 of its 4402 values come from source rows at or past 4402.
- **A3** (run level): `MultiGPUCoordinator.optimize_window`, driven by the random-screen suite's
  stub harness (run context, search and save stubbed; nothing sieved). The committed file is a mirror
  whose prefix is the fixture's first 1600 rows and whose source is the 2000-row fixture. The source
  itself is refused, with or without the seam: the source match wins, as designed. The source plus one
  newline, with the seam, **reaches the search with `ScreenScorer`**.

`resolve_dataset_path` case 3 (`miner/dataset_authority.py:566-579`) accepts any existing file that is
not named `daily3.json` and does not match the version grammar. P0.5 therefore does not stop a copied
full history under another name. Nothing in the code limits the variable to test processes, and
WATCHER children inherit the environment.

Why LIVE: under the brief's definition a real run can cross the boundary. It needs one exported
variable and one hand-written four-key JSON file, and no code change. It cannot happen from the
committed file alone. The suite's own fixture (`tests/test_step1_random_screen.py:2521-2536`) shows
the pattern: `end_exclusive = n` for an arbitrary sha256. G-SEAM passes because it tests only
`end < rows`, never `end == rows` on a long history.

Hit-rate framing: a screen study allowed to grade past 4402 scores windows on slices A and B. Its
selection-block evidence would then overlap the item 7 gate's held-back draws, and the gate's hit
rate on A and B would no longer be measured on draws discovery never saw. The measurement that
settles it is the gate itself, run on a study known to be bounded.

The fix is not mine to make. Options for the lead: (a) refuse the seam whenever the committed file
loads and its `end_exclusive` is smaller than the extra file's; (b) refuse an extra file whose
history has more rows than the committed `end_exclusive`; (c) bind the seam to a test-only marker.
These options do not close the relabelled case (A2 with 4402 rows). Only "seam off outside tests"
closes that.

### B1: the plan hashes one read and parses another (THEORETICAL)

`build_screen_plan` (`utils/step1_screen.py:436-444`) calls `sha256_file(dataset_path)`, compares it
with the frozen digest, and then opens the file a second time for `json.load`. The boundary trusts
`plan.dataset_sha256` and `len(plan.sessions_by_row)`. The probe replaces the file between the two
reads with the relabelled 4402-row file (`os.replace`, the move a concurrent writer would make; the
tool's `0444` mode does not stop a rename in a writable folder). Result:
`plan.dataset_sha256 == prefix sha: True`, the boundary **passes**, and the plan's draws differ from
the prefix's (digest `994ee661…` vs `f50b4851…`; no value printed). The screen grades only from
`plan._draws` (`draw_value`), so the graded draws would be the swapped file's.

The probe's second line shows that the per-trial miner side still holds (B2).
`ResidueResolver.resolve` hashes the file against the frozen digest and refuses the swapped file. So
in this window the sieve and the grading disagree, and the sieve refuses. A full silent crossing
needs the writer to swap the file back before the first trial.

The same two-open pattern exists in the worker itself (`miner/range_miner_worker.py:1005` hashes,
`:1034` loads). There the per-trial residue sha256 cross-check narrows the race, but nothing closes
it. Answer to "is every reader given the same frozen bytes?": **no**. P0.5 freeze, domain, plan,
coordinator residues (`window_optimizer_integration_final.py:273-296`, no hash) and worker each
reopen the path.

### C1: a pruned-only study passes the resume binding (THEORETICAL)

`screen_study_check` (`utils/step1_screen.py:491-509`) refuses an untagged study only if it has
COMPLETE trials. `anchor_domain_study_check` accepts a study already tagged with the same anchor arm.
A derived-anchor, guarded study from a survivor-count run on any history, whose trials were all
PRUNED, is therefore accepted and tagged on resume. Optuna's TPE uses pruned trials' last
intermediate values. Probe: two PRUNED trials with intermediate values; both checks pass. A study
from before this change with COMPLETE trials, or a screen study on another dataset or boundary file,
is still refused (READY G-STUDY, unchanged).

### D1-D3: the prefix tool can leave real draws as an addable, unignored file (THEORETICAL)

`write_new` (`scripts/make_discovery_prefix.py:107-136`) does not check where `OUT` is. `.gitignore`
covers `*.json` only. Probe D1 wrote a synthetic prefix to `tests/attack_s95x/_probe_out/discovery_prefix`:
`git check-ignore` is false and `git status` shows `??`. A run against the real pointer with such a
name would leave 4402 real rows one `git add -A` away from both remotes, the public one included. The
probe deleted the file.

D2/D3: the temp name `OUT.tmp.<pid>` is also unignored even when `OUT` ends in `.json`. A SIGKILL
after the write and before the link left `killed_out.json.tmp.670981` behind, mode 0644. The next run
does not clean it, because the pid differs. `OUT` itself never appears partial, so the never-overwrite
and atomic claims hold (D4).

## Held

- **D4, the tool.** Two runs give the same bytes, and a rerun into an existing `OUT` is refused (rc 2).
  The source is read once and checked against the pointer's sha256. `os.open(tmp, O_EXCL)` sits before
  the `try`, so a planted temp file is never unlinked. Mode is 0444 regardless of umask. A pointer
  that names another history can only produce a prefix whose sha256 equals the settings, or nothing.
  Error messages carry only (date, session) keys and sha256 values. On byte stability: a re-published
  source with another key order or number format gives other bytes and is refused, which fails closed.
- **A2a, a 4402-row non-prefix without the seam.** Refused. No path skips the identity check:
  `enforce_screen_run` always calls `resolve_settings`, and the trace is not reached first.
- **Non-screen run unchanged.** The diff against `549b73a` is one block under
  `if _s1_screen_cfg is not None:` (`window_optimizer_integration_final.py:3786-3795`), plus the test
  fixture. `_s1_screen_cfg` is set only when `step1_objective != 'bidirectional_count'` (`:2888-2892`).
  READY G-NONSCREEN covers the rest. I did not rerun it.
- **Other routes.** A screen objective requires `derived_anchor_domain` and `anchor_holdout_guard`
  (`:2889`). Those refuse any route other than the range miner, any strategy other than bayesian,
  `n_parallel != 1` and `resume_checkpoint` (`:2855-2870`). `window_optimizer.py:948` repeats the
  check at hop 2. The only callers of `build_screen_plan` and `screen_study_check` are in
  `optimize_window` and its chunk state. `screen_rank` and `screen_hits` share the one block. The
  `_np2_complete` path leaves `_s1_screen_plan` None and is refused at `:3782`.
- **Miner and coordinator inputs.** The worker hashes the payload path per assignment against the
  frozen digest. The residue sha256 is cross-checked (B2). P0.5 verifies each node's copy at the same
  absolute path with the same digest (`dataset_authority.py:722-760, 1235-1340`). The survivor
  accumulator starts empty. `prng_analysis.db` is written per trial and not read back into the search
  (`window_optimizer_bayesian.py:320-345`). Warm start comes only from the operator's pin; WATCHER
  strips it otherwise (`agents/watcher_agent.py:2596-2612`); that is READY reader 13, a status.
  Checkpoint resume is refused by the derived-domain check.
- **Step 0 context.** `check_trse_context` checks only `record_count` (a context with sha256 "x" and
  4402 rows passes it). The search's own loader (`trse_context_io.load_accepted_context`,
  `:254-266`) refuses a context whose identity is not the frozen dataset, and the CLI always freezes.
  Rule A can only lower the window ceiling, after the trace. HELD on the CLI path. The post-search
  `trse_context.json` fallback is READY reader 11, a status.
- **Ordering.** On a refused full-history screen run, the process does this before the refusal: the
  P0.5 freeze hashes and counts the file and writes provenance (sha256, counts); the fleet preflight
  runs; the domain parses the file and loads its last filtered row; the plan executes the pinned
  grader module and parses every draw; the plan and domain run records are printed (no value). No
  value is printed or written, and no sieve, study or trial starts. The reads are READY readers 7, 8,
  9 and 14, `ALREADY RECORDED`.
- **Committed settings file replaced at run time.** It is read once per run. Its sha256 goes into the
  study tag and the stdout record. It is git-ignored until `git add -f`; once tracked, an edit shows in
  `git status`. Nothing compares it with a pinned value at run time; only G-COMMITTED does, in the
  tests. See E1 for what the saved outputs show.

## E1: what a reader of the outputs sees (INFO)

`_attach_step1_screen_record` saves `plan.run_record()` (`window_optimizer_integration_final.py:1747-1751`).
That record has no `end_exclusive`, no boundary file path and no boundary sha256. The per-trial
`step1_screen` attribute uses `plan.tag()`, which lacks the s95c suffix. The boundary record exists
only in stdout (`[DISCOVERY BOUNDARY] …`, which names `settings_file`) and in the study-level screen
tag. A reader of `optimal_window_config.json` cannot tell that a run went through the seam (A1-A3),
or which boundary file governed it.

## Tests

- G-SEAM passes for a narrower reason than its docstring says ("the test seam names prefix
  histories only"). It never tries `end_exclusive == record_count` on a history longer than the
  committed end. That is the A1 hole.
- G-OW-TRSE and G-TRSE use a context with sha256 `"x"`. They show the boundary does not bind the
  context's identity; the loader does (above).
- Mutants: I did not rerun the 47. The four the READY credits to another assertion (M10 and M22 at
  SET-malformed-utf8, M6 as an unexpected exception, W1 at OWB-inside) are a recorded status.
- No test or fixture reads real draw values. `tests/test_discovery_boundary.py` reads only the
  committed settings file's fields. The probe reads none.

## Not tried

- A real or GPU sieve, a real CLI or WATCHER launch, or a real P0.5 freeze with a fleet. A3 uses the
  stub harness and B1/B2 call the functions directly.
- The worker-side hash-then-load race (B1's analogue at `range_miner_worker.py:1005/1034`) as a timed
  race. It was found by reading the code only.
- Arbitrary code in the pinned grader module, which runs before the boundary. It is pinned by sha256
  and out of this refusal's scope.
- Selfplay's own reader, the walk-forward driver (TODO-SCREEN-3) and the post-search
  `train_history.json`/`holdout_history.json` on a prefix run. These are READY "not done" items.
- Running the full s95a suites or their mutants. This attack ran only its own probe.
- `/dev/shm` and staging leftovers on the rigs, which need rig access. Locally, no code path in the
  screen route reads a staging folder or an NPZ cache before the trace.
