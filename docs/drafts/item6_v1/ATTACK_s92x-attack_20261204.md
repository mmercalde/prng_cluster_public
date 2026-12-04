# ATTACK s92x-attack: random sampler fix pass 2 (Step 1 cheap-screen path)

Attack agent, 2026-12-04. I did not write this code and changed none of it. No commit, push,
pipeline, relay, GPU, rig, ssh or real draws. Every run used synthetic draws
(`make_fixture` of `tests/test_step1_screen.py`) and the screen suite's stub sieve, with studies and
cwd under `/tmp/s92x`. Code read: the working tree of `/mnt/scratch/s92/attack-s90d` (the five
files at the READY sha256s), and `git show f66b534:<file>` for the old code.

Nothing here measures pool hit rate against `k/1000`, and nothing here claims anything about it.

## Prior record

Searches run (scope: this working tree):

```
grep -rln -i "step1_sampler_identity\|default_resume_pick\|study_identity_at" \
  docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md \
  docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/item6_v1/ \
  docs/SAMPLER_BEARING_v1.md
grep -rln -i "RandomSampler.*resum\|resum.*RandomSampler\|does not persist the sampler" <same scope>
grep -n -i "same seed\|replay\|repeat\|duplicate\|resample" docs/drafts/item6_v1/ATTACK_s90dx-attack_20261204.md \
  docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md docs/exchange/from_beta/X-RANDOM-SCREEN_R1_BETA_REVIEW.md \
  docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md docs/SAMPLER_BEARING_v1.md
```

Documents found that record the subject:
- `docs/SAMPLER_BEARING_v1.md:355-368` (§5.1): Optuna does not persist the sampler in storage; a
  resume needs the sampler in `user_attrs`, checked on resume.
- `docs/exchange/from_beta/X-RANDOM-SCREEN_R1_BETA_REVIEW.md` Q1, Q3 (the objections fixed here).
- `docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md` §"Fix pass 2" (the claims attacked,
  including "A study that cannot be loaded counts as having none" and the Not fixed list).
- `docs/drafts/item6_v1/ATTACK_s90dx-attack_20261204.md` (the earlier attack; #12, #13 deferred).
- `docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md:199-215` (the screen expects named resume).

Labels, per finding below: #1 NEW. #2 NEW as a consequence (the root, Optuna not persisting
sampler state, is ALREADY RECORDED at SAMPLER_BEARING §5.1; the replay of trials is not named
anywhere I found). #3 NEW as a consequence (the fail-open rule itself is ALREADY RECORDED in the
READY report, Q1 bullet 4). #4 to #8 NEW (gate strength of this pass's new gates). #9 NEW. Nothing
here CHANGES A RULING.

Not searched: the host outside this folder, ser8 archives, the private repository, project files
outside the repository, `logs/e2e_session/`.

## Findings

| # | Class | Likelihood | Anchor | One line |
|---|---|---|---|---|
| 1 | BREAK | low | `utils/step1_sampler.py:255-264`; `window_optimizer_integration_final.py:3191,3225` | The n_parallel > 1 named default pick of a study that does not exist **creates** an empty `optuna_studies/<name>.db`. The route's next line (`if not os.path.exists(...)`) then skips creating the study, and every worker's `load_study` fails with `KeyError`. f66b534 created the study. This breaks the "Reads only; writes nothing" claim and changes the default path |
| 2 | WEAK | medium, for any resumed random screen | `window_optimizer_bayesian.py:740-807,840-847`; `utils/step1_sampler.py:208-228` | The one resume the identity allows (same label, class and seed) **replays the study's first trials exactly**. `RandomSampler(seed=11)` restarts its RNG, so resumed trials 3-5 repeated trials 0-2 parameter for parameter (3 of 3). The resumed budget adds no new points |
| 3 | WEAK | low | `utils/step1_sampler.py:244-252,266-271` | The n_parallel pick fails open. A random study whose DB is locked by a live writer cannot be loaded, so it counts as legacy and is **picked** (after 5.0 s) for TPE workers. The study body's own loop fails closed (it skips). The rule is stated in READY. This consequence is not |
| 4 | WEAK (gate) | n/a (test) | `tests/test_step1_random_screen.py:1119-1135,1142-1193` | G-RESUME-ID never runs the study body with a `trial_history_context`, and a live run always passes one. Mutant M13 (record the identity only when there is no context) **survives**. Under M13, a default named resume appended to a context-bearing random study (3 to 5 trials, 2 sieve calls) |
| 5 | WEAK (gate) | n/a (test) | `tests/test_step1_random_screen.py:1142-1224` | No gate resumes a random study under another seed, or a legacy TPE study under random. M1 (compare strategy only) and M2 (random adopts a no-identity study) **survive** G-RESUME-ID and G-RESUME-ID-NP. Under M1, seed 12 resumed the seed-11 study. The live code refuses both (X2) |
| 6 | WEAK (gate) | n/a (test) | `tests/test_step1_random_screen.py:1215-1224` | RNP-wired is a text search. M3 (auto branch ignores the pick's result), M4 (pick reads a wrong storage URL), M11 (named branch never calls the pick) and M10 (pick returns the oldest legacy study, a default-path change) all **survive** |
| 7 | WEAK (gate) | n/a (test) | `tests/test_step1_random_screen.py:1311-1440` | Three G-Q3-WRITES mutants **survive**: M5 (the finalizer compares the seed only), M6 (hop 3 finalizes against the file's own record, so a file with no record is marked complete) and M8 (the "no successful trials yet" write drops the record) |
| 8 | WEAK (gate) | n/a (test) | `tests/test_step1_random_screen.py:1405-1440,1477-1596` | G-DEFAULT-RESUME runs `OptunaBayesianSearch(seed=11)` directly. It never runs the real default entrypoint (unseeded TPE), hop 3, hop 2 or the n_parallel route. M7 (a default study with `sampler_seed None` gets an extra user attribute) **survives** G-DEFAULT-RESUME, G-RESUME-ID, G-DEFAULT-OBJ and G-DEFAULT-OW |
| 9 | NOTE | low | `window_optimizer_integration_final.py:3836-3845` | Under random, `complete` is written at hop 3, before the results save and before the hop 2 final write. With a failure injected after the finalize, the run raised and saved no results, but `optimal_window_config.json` said `complete` with the matching record and none of the later records. The claim's wording holds. Beta asked for `complete` to be kept for the validated final config, which this is not quite. The default path marks it complete even earlier |
| 10 | NOTE | — | — | Held, after trying them: random seed 12 named resume of a seed-11 study, refused. Random named resume of a legacy TPE study, refused. Random automatic resume, skipped both and went fresh. Default resume over damaged identities (`"str"`, a pair list, `{}`, `0`), refused. A random zero-trial named resume over a stale file from another study, refused by the S8 budget preflight before any write. Only an identity set to JSON `null` is treated as legacy, and that needs a hand edit of the store |

No legitimate legacy TPE resume was found to be refused or skipped (item 5 of the task). Finding #1
is a fresh-by-name case, not a legacy resume. Mutant control: the unmutated clone passed all four
new gates.

## Details and reproductions

Setup, used throughout: `source ~/venvs/torch/bin/activate`. Scripts were run from `/tmp/s92x`
(removed at the end; their full text is in the appendix). Each script imports
`tests/test_step1_random_screen.py` as a module, with `S90D_SCRATCH` pointing under `/tmp`, and uses
its `_iso`, `_study_run`, `_bo_random`, `_bo_default`, `_ow_real` and `_ow_good` helpers. These are
the real `BayesianOptimization` study body, the real hop 3 under the suite's test stub, the stub
sieve and synthetic draws.

### #1: the n_parallel pick creates the DB it was meant only to read

```
python -I -c "
import sys,os; sys.path.insert(0,'/mnt/scratch/s92/attack-s90d')
from utils.step1_sampler import default_resume_pick; import optuna
d='/tmp/s92x/np/optuna_studies'; os.makedirs(d,exist_ok=True); url=lambda n: f'sqlite:///{d}/{n}.db'
print(os.path.exists(f'{d}/window_opt_typo.db'), default_resume_pick('window_opt_typo',(),url), os.path.getsize(f'{d}/window_opt_typo.db'))
optuna.load_study(study_name='window_opt_typo', storage=url('window_opt_typo'))"
```
Output: `before exists: False`, `pick -> window_opt_typo`, `after exists: True 114688`, then the
worker-equivalent `load_study` raises `KeyError 'Record does not exist.'`.

Why: `study_identity_at` calls `optuna.load_study`, and Optuna's `RDBStorage` runs `create_all` on
the sqlite URL, which creates the file and its schema before failing to find the study. On the named
branch (`resume_study and study_name`, n_parallel > 1, default sampler) the route then reaches
`if not os.path.exists(f"optuna_studies/{_mp_study_name}.db")` (`:3225`), which is now true, so it
skips `create_study` and the warm-start enqueue. The partition workers' `load_study` (`:3120`) fails
in each worker. Under `git show f66b534:window_optimizer_integration_final.py` (`:3168-3176`) nothing
reads the store first, so the same request created the study under the requested name and ran.
The suite shows the side effect itself: after G-RESUME-ID-NP the fixture holds
`data/scr/q1_np/optuna_studies/window_opt_0.db`, created by the gate's "a missing named study must
pass through as before" check. That check passes because it tests only the return value.
Likelihood: low. It needs n_parallel > 1 with `--resume-study --study-name` naming a study that does
not exist (a typo, or a name meant to start a new study). The single-process path checks
`os.path.exists` before it loads anything and is not affected. I did not run the whole n_parallel
route (it needs the partition dispatcher). The two lines after the pick were read, not executed.

### #2: a same-seed random resume replays its first trials

`python /tmp/s92x/scripts/x_resume.py` (X1): fresh random study, seed 11, 3 trials, then a named
resume under random seed 11 up to 6. Trials 3, 4 and 5 have exactly the parameters of trials 0, 1
and 2 (`window_size 7, offset 692, skip 7-111, ...`). Printed: `resumed trials repeating an earlier
trial's params: 3 of 3`. Optuna rebuilds `RandomSampler(seed=11)` with a fresh RNG, and nothing
advances it past the stored trials. The identity rule makes this the only allowed resume of a random
study, and the cheap-screen design expects named resume. The resumed trials spend sieve calls on
points already scored. With no warm start (no `trial_history_context`), the replay is exact. With a
warm start enqueued at trial 0 on the fresh run, the offset would differ by one trial. That variant
was not run. Pool hit rate is not measured here.

### #3: the n_parallel pick picks a locked random study

`python /tmp/s92x/scripts/x_lock.py`: two stores, one legacy and one with a random identity. Unlocked,
the pick prints `skipping` and returns `window_opt_100`. With an `EXCLUSIVE` sqlite transaction held
on the random store, `locked pick: window_opt_200 (5.0s)`. On the live route, TPE workers would then
open that study once the lock is released. Likelihood: low. It needs a random run writing in the same
tree while a default n_parallel > 1 run auto-resumes, and the operator runs one Step 1 at a time.

### #4 to #8: mutants of the new gates

Runner: `python /tmp/s92x/scripts/mut.py <ID>`, launched 12 at a time with `xargs -P 12`. Each lane
makes a `git clone --shared` of this folder into `/tmp/s92x/mut/<ID>` and copies in the five changed
files. It applies one exact-string replacement (asserted unique) and runs
`tests/test_step1_random_screen.py --only <gate>` with `S90D_SCRATCH` inside the lane.

| ID | File | Replacement | Gates run | Result |
|---|---|---|---|---|
| CTRL | none | none | RESUME-ID, RESUME-ID-NP, DEFAULT-RESUME, Q3-WRITES | all PASS (control) |
| M1 | step1_sampler.py | `dict(have) != want` becomes `dict(have).get('strategy') != want.get('strategy')` | RESUME-ID, RESUME-ID-NP | PASS, PASS: **survives** |
| M2 | step1_sampler.py | `if want is None: return None` (no-identity branch) becomes `if True: return None` | RESUME-ID, RESUME-ID-NP | PASS, PASS: **survives** |
| M3 | integration_final | `_mp_dbs = [_d for ...` becomes `_mp_dbs = _mp_dbs or [_d for ...` | RESUME-ID-NP | PASS: **survives** |
| M4 | integration_final | `_s1s_mp_url` base `/home/michael/distributed_prng_analysis/` becomes `/nonexistent/...` | RESUME-ID-NP | PASS: **survives** |
| M5 | step1_sampler.py | `if got != expected_record:` becomes a comparison of `sampler_seed` only | Q3-WRITES | PASS: **survives** |
| M6 | integration_final | hop 3 `expected_sampler_record=_s1s_rec` becomes the file's own `step1_sampler` (None if absent) | Q3-WRITES | PASS: **survives** |
| M7 | bayesian | after `_s1s_record_identity(...)`, set user attr `s92x_mut` when `sampler_seed is None` | DEFAULT-RESUME, RESUME-ID, DEFAULT-OBJ, DEFAULT-OW | all PASS: **survives** |
| M8 | bayesian | `progress["step1_sampler"] = sampler_record` becomes `pass` | Q3-WRITES | PASS: **survives** |
| M10 | step1_sampler.py | `for name in candidates:` becomes `for name in list(candidates)[::-1]:` | RESUME-ID-NP | PASS: **survives** |
| M11 | integration_final | `_mp_study_name = _s1s_mp_pick(study_name, (), _s1s_mp_url)` becomes `study_name if True else _s1s_mp_pick(...)` | RESUME-ID-NP | PASS: **survives** |
| M13 | bayesian | `if not _resume:` (identity write) becomes `if not _resume and not trial_history_context:` | RESUME-ID | PASS: **survives** |

Survivors checked as real (not equivalent):
`python /tmp/s92x/scripts/x_mutdemo.py /tmp/s92x/mut/M13 M13` gives `identity with a context: None`,
`default TPE named resume APPENDED: 5 trials, sieve calls 2 optuna_bayesian`. The same script on the
CTRL clone records the identity and refuses. `x_mutdemo.py /tmp/s92x/mut/M1 M1` gives `seed 12
resumed seed-11 study: 5 trials, calls 2 12`. For the others, what each one changes:
- M3, M4, M11: the route's pick result is ignored, or the pick reads a store that never loads (so
  everything counts as legacy). The wiring check passes because both call strings are still in the
  text.
- M10: under default automatic resume with two legacy studies, the oldest is picked instead of the
  newest. This is a default-path change, and no gate orders two legacy candidates (`[leg, rnd]` and
  `[rnd, leg]` each hold only one legacy study).
- M5: a file whose record has the right seed but another strategy or class is marked complete.
- M6: a file with no record is marked complete by hop 3. G-Q3-WRITES never presents hop 3 with a
  wrong or missing record on disk. Its section (3) calls the finalizer directly.
- M8: the record is dropped only on a provisional write made before any trial completes. The
  fixture's first trial always completes.
- M7: the default the suite compares against is seeded TPE, not the unseeded default entrypoint.
  RID-default-writes-nothing checks only the identity key.

### #9: complete before the final write

`python /tmp/s92x/scripts/x_after.py` patches `_attach_window_anchor_domain_record` (the line after
the hop 3 finalize) to raise. Output: `exc: RuntimeError ... | results saved: False`, then
`optimal_window_config.json status: complete | record seed: 11`, with no screen or anchor-domain
record in the file.

### #10: what held

`python /tmp/s92x/scripts/x_resume.py` (X2, X5) and `python /tmp/s92x/scripts/x_q3.py` (zero-trial
stale file: `Step1ChunkBudgetError S8 ... would run 0 trial(s)`, 0 sieve calls, the file unchanged).

## What I did not do

- I did not run the full n_parallel > 1 route (partition workers, dispatcher). For #1 and #3 I ran
  the pick itself and read the lines after it.
- I did not run "two studies of the same age" as a separate case. Both pickers check identity on
  every candidate, so mtime ties change only which legacy study is picked, not whether a random
  study is picked. That is reasoning, not a run.
- No interrupt (SIGINT) test, and no all-pruned run under random through hop 3 (the M8 survivor is
  the gate side of the latter).
- I did not re-run the suite's own 40 mutants, the other suites, or the READY proof.
- No warm-start variant of #2.
- No GPU, rig, ssh, relay, real draws, commit or push. All scratch (`/tmp/s92x`, mutant clones) was
  removed at the end. This file is the only file written in the repository.

## Appendix: scripts (as run, from `/tmp/s92x/scripts/`)

`x_resume.py` (X1, X2, X5): imports the test module as `T` with `S90D_SCRATCH=/tmp/s92x/scr_resume`,
makes the fixture, then inside `with T._iso("x1") as wd:`
1. `A = T._study_run(T._bo_random(11), fx, 3, [])`, then
   `T._study_run(T._bo_random(11), fx, 6, calls, resume_study=True, study_name=A)`, and prints
   `(number, state, params)` for every trial of `A`.
2. `T._study_run(T._bo_random(12), fx, 8, [], resume_study=True, study_name=A)`. A legacy study is
   made with `T._bo_default()` and resumed by name under `T._bo_random(11)`. Then `os.utime(A.db)`,
   and an automatic resume under `T._bo_random(12)`.
3. `resume_identity_conflict({IDENT_ATTR: bad}, default_meta)` for each damaged value. A random
   study's identity is set to the string `"optuna_random_control"` and resumed by name under
   `T._bo_default()`.

`x_q3.py`: `T._ow_real(fx, T._ow_good(fx, cfgp, max_iterations=3))` twice (studies A and B, same
seed), then `T._ow_good(..., max_iterations=3, resume_study=True, study_name=A)`. Prints the
exception, the sieve calls and the file.

`x_after.py`: as `x_q3.py` run A, with `window_optimizer_integration_final.
_attach_window_anchor_domain_record` replaced by a function that raises.

`x_lock.py`: `optuna.create_study` twice in `/tmp/s92x/lock/optuna_studies` (`window_opt_100`
legacy; `window_opt_200` with `STUDY_IDENTITY_ATTR` set to the seed-11 random identity). It calls
`default_resume_pick("", ["window_opt_200", "window_opt_100"], url)` unlocked, then again with
`sqlite3.connect(..., timeout=0).execute("BEGIN EXCLUSIVE")` held on `window_opt_200.db`.

`x_mutdemo.py <clone> M13|M1`: inside the clone's test module. M13 makes the random study with
`trial_history_context={"run_id": "s92x", "n_parallel_gt1": True}` (the flag keeps the trial-history
DB write off), then runs a default named resume. M1 makes a seed-11 random study and resumes it
under seed 12.

`mut.py <ID>`: the table in #4 to #8 gives each mutant's exact replacement. The lane is clone,
copy, replace (asserted once) and `--only` per gate, as described there.
