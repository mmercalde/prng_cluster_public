**BREAK 0 · GAP 3 · NIT 4. The package can go on once G1 is corrected (a red gate in a test file the package changes). G2 and G3 are tried changes of 2 and 5 lines in `proposed_s988a.diff`. I recommend taking them in this round, because both are roads the owner's 7:56 AM words cover.**

# ATTACK_s988a: a short read of the third correction of Step 1 rows (Beta X-M1-STEP1-ROWS R2, Q2)

Base: `6c60de43dbfaae352efe725e4e3be4b05bc43417` (first command printed `6c60de4`). Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s988a_inputs` returned rc=0 and printed nothing, so all four files are OK.
Scratch: the test tree `/tmp/s988a_tree.9RMz` (git archive HEAD plus `package_step1_rows_r3.diff`, with its own git folder from `gitenv16.sh`), `/tmp/s988a_home`, `/tmp/s988a_logs` and `/tmp/s988a_probe`. All four were removed at the end of this job. Proof folders left behind: none.
I wrote none of this code. Nothing here measures hit rate. No seed is looked for.

## Prior record

Searches, run in my worktree (base 6c60de4), over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`:
`grep -rln -- "<pattern>"` for `read_study_identity`, `isfile`, `json_to_distribution\|distribution_json`, `G-FALLBACK-NAME\|FBN-`, `zero-byte\|zero byte` and `could not be read`. I read the hits in `docs/exchange/to_beta/X-RANDOM-SCREEN_R2_ALPHA_CLOSING_NOTE.md` (lines 12, 23–26) and `docs/exchange/from_beta/X-RANDOM-SCREEN_R2_BETA_REVIEW.md:51,55`, and listed `docs/exchange/*/X-M1-STEP1-ROWS*` (the R1/R2 requests and reviews). Inputs read: `delta_r3.diff`, `X-M1-STEP1-ROWS_R2_BETA_REVIEW.md` and `package_step1_rows_r3.diff` (applied).

| Item | Label |
|---|---|
| G1: G-FALLBACK-NAME is red on the package | **NEW**. The gate exists since X-RANDOM-SCREEN R2 (closing note :12). R3 makes its zero-byte stand-in a refusal. |
| G2: a KeyError after the load is taken for "no study of this name" | **NEW** |
| G3: on the multi-worker route, `os.path.isfile` takes a failed stat for "no store file" | **NEW** (no hit for `read_study_identity` in the searched record) |
| A zero-byte named store grows to 114,688 bytes in the earlier preflight and stops with a raw KeyError | **ALREADY RECORDED**: X-RANDOM-SCREEN R2 closing note :26 and Beta review :51. I saw it again (114688 bytes). |
| The handler adds a non-certifying `search_raised` ledger row on a refusal | **ALREADY RECORDED**: Beta X-M1-STEP1-ROWS R2 finding 3 |
| Nothing here changes a ruling | none labelled **CHANGES A RULING** |

Not searched: the host apart from this worktree, ser8 archives, the private repository, project files outside the repository, and `logs/e2e_session/` (owner rulings). I relied on the owner's words as quoted in the brief.

## Findings

### G1 (GAP, blocks landing as is): the package's own gate G-FALLBACK-NAME is red
- **Where:** `tests/test_step1_random_screen.py`, `gate_fallback_name`, the line `open(os.path.join(sd, f"{rnd}_1.db"), "wb").close()  # the next name is taken too`.
- **Inputs:** `python3 tests/test_step1_random_screen.py --only G-FALLBACK-NAME`, on the package alone with none of my changes.
- **What happens:** `FAIL G-FALLBACK-NAME [UNEXPECTED] Step1SamplerError: automatic resume refused before any worker starts: study window_opt_…_1: store … exists but could not be read (OperationalError: no such table: version_info)` (`logs/rs_G-FALLBACK-NAME_pkg.tail.log`). The gate uses a zero-byte file to stand for "the next name is already taken". R3 now refuses the automatic pick on an unreadable store, which is the same choice G-RESUME-LOCK-NP makes for its zero-byte "damaged store". So the code is consistent and the gate's stand-in is out of date. The targeted proof runs this file, so it would fail.
- **How shown:** run.
- **Smallest correction:** a readable store that holds another study keeps the gate's purpose (the fallback never takes an existing store's name): `optuna.create_study(storage=f"sqlite:///{sd}/{rnd}_1.db", study_name="another")`. It is in `proposed_s988a.diff`, and with it the gate passes (`logs/rs_G-FALLBACK-NAME_fixed.tail.log`). I did not run the whole file (mutants, CLI gates), so other gates may need the same change. That is left to the lead.

### G2 (GAP): a KeyError after the load is taken for "the store holds no study of this name" (question 3)
- **Where:** `window_optimizer_bayesian.py`, R3 package lines about 2412–2418: `except KeyError as _e: # the store was read and holds no study of this name`.
- **What can raise KeyError in that `try` besides `load_study`:** Optuna builds every trial from its stored JSON whenever `study.trials` is read (`optuna/storages/_rdb/storage.py:881-882` → `distributions.json_to_distribution`, `json_dict["type"]`; Optuna 4.4.0). `study.trials` is read inside the `try` by `_session_options_conflict` (`window_optimizer_integration_final.py`, `earlier = [t for t in study.trials …]`) and by the COMPLETE count. A study deleted between the load and the reads also gives KeyError (`find_or_raise_by_id`); that one really is absence. I found no KeyError path in `resume_identity_conflict`, `screen_resume_conflict` or `_autopick_identity_conflict` (all use `.get`).
- **Inputs:** one finished midday run; then `UPDATE trial_params SET distribution_json='{}'` on its first parameter (a damaged row inside a store that otherwise reads); then an automatic resume.
- **What happens (AUTO):** `⚠️ Could not load window_opt_1798560633 ('type')`, then `📊 No resumable study found — starting fresh`, then `📊 Optuna study: optuna_studies/window_opt_1798560635.db`. A new study is opened in place of a study that is there (`logs/probe1.tail.log`, test `test_damaged_trial_json_is_not_no_study[AUTO]`). If an older compatible study existed, it would be taken instead.
- **Named:** this run stopped earlier, in the budget preflight (`_step1_study_complete_count`, `window_optimizer_integration_final.py:2058`), with a raw `KeyError: 'type'`. So no fresh study is opened, and only the preflight protects it.
- **How shown:** run.
- **Smallest correction (2 lines plus a marker comment):** `_candidate_study = None` before the `try`. In `except KeyError`: `if _candidate_study is not None: raise _unread(f"study {_candidate_name!r}", _e) from _e`. Only a KeyError from `optuna.load_study` itself (`get_study_id_from_name`: "Record does not exist.") still means absence. Tried: the probe now refuses with "could not be read" (`logs/probe2_fixed.tail.log`). s956a gave 16 passed, 1 skipped; s935a gave 18 passed; B123 gave 530/530 (run in three parts because of the 9-minute limit: 1–~276 in the first run, then 131 and 130). The confirmed-absence cases in s956a (`store of another name`) still open a fresh study.

### G3 (GAP): multi-worker route: a failed stat is "no store file", so a random-screen study is handed to TPE workers (question 1)
- **Where:** `utils/step1_sampler.py`, `read_study_identity`: `if not os.path.isfile(…): return STORE_ABSENT, None, "no store file"`. `os.path.isfile` answers False on EIO and EACCES. That is exactly the case of the owner's 7:10 AM rule.
- **Inputs:** a made-up store `window_opt_7.db` whose study records a random sampler identity; `os.stat` of that path raises EIO (5); `default_resume_pick` named and automatic (`logs/probe_np_stat.py`).
- **What happens:** when healthy, the named pick is refused and the automatic pick skips the study. With the failed stat, **both return `'window_opt_7'`** (`logs/np_stat_before.log`). In the route, `os.path.exists` is then False as well, so the route goes to "Create study + warm-start if fresh" and `create_study(load_if_exists=True)`. If SQLite can open the file, TPE workers continue a random-screen study. In the automatic case, that study is taken in place of the older study that is the right pick. This happens only when the stat fails and the open succeeds (a transient EIO). With a permanent EACCES the open fails too and the run stops.
- **How shown:** run (unit level, on `default_resume_pick`; the route itself was not driven with this fault).
- **Smallest correction (5 lines):** `os.stat` with `except FileNotFoundError: return STORE_ABSENT …` and `except OSError as e: return STORE_UNREADABLE, None, f"{type(e).__name__}: {e}"`. Tried: both picks now refuse with "could not be read" (`logs/np_stat_after.log`). G-RESUME-LOCK-NP, G-RESUME-ID-NP, G-FALLBACK-NAME (with G1), G-RESUME-ID, G-DEFAULT-RESUME, G-Q3-WRITES and G-NAMED-PREFLIGHT all PASS (`logs/rs2_*.tail.log`).

### N1 (NIT): a fault at the sort by age is a raw OSError, not the refusal
`sorted(_glob.glob(…), key=_os.path.getmtime)` (bayesian, AUTO; the same in the multi-worker route). With EIO on the first stat, the run stops with `OSError [Errno 5] …`. No study is opened and the folder is unchanged (`test_fault_at_sort_by_age`, `logs/probe_final.tail.log`). So it is correct, but the message is not "could not be read". The package test avoids it with `first=1 if resume == s else 2`. A store removed between glob and sort also stops the run with FileNotFoundError, although its absence is confirmed; that behaviour is inherited. Correction only if wanted: a `key` that catches the error and raises `_unread`. I did not try it.

### N2 (NIT): the words "nothing was appended" (question 4)
The sentence is true for the study: in all my runs its trials, attributes and the file list stayed the same. But the handler around `optimizer.optimize` (`window_optimizer_integration_final.py:4534-4539`) then writes a non-certifying `search_raised` row to the search ledger. This is already recorded (Beta R2 finding 3). "nothing was appended to it" would be exact. "start again when it can be read" is accurate for a lock. For a damaged store or an old schema it never becomes readable without a person. The cause is named in the message, so the message is not untrue.

### N3 (NIT): the multi-worker folder probe does not wrap its error
`window_optimizer_integration_final.py` R3 lines about 3830–3833 catch only FileNotFoundError. EACCES or EIO on `optuna_studies` goes out as a raw OSError. That stops the run and so is correct, but the message differs from the serial route (`_unread`). This is a reading, not a run.

### N4 (NIT, owner's question 5)
A permanently unreadable `window_opt_*.db` (damaged, zero bytes, old Optuna schema) now refuses every automatic pick on both routes until a person removes or repairs it, and the refusal names the file. That is the trade the 7:56 AM words ask for. WATCHER does not use the automatic pick (`agents/watcher_agent.py:3514-3519`: it gives an explicit name, otherwise a fresh study), so WATCHER is not held by it.

## The five questions

1. **Roads left.** Serial route: a lock, EIO or refused permission at the first look (stat, folder) and a damaged file at the load are now refused, as are faults while reading trials or attributes (other than KeyError). Two roads remain. **G2:** a damaged trial row makes Optuna raise KeyError, which is taken for absence; AUTO then opened a new study. **G3:** multi-worker route, named and automatic: a failed stat is "absent", so the identity check is skipped. The sort by age stops with a raw OSError (N1); that is not a replacement. A zero-byte store on the serial named route grows in the earlier preflight (already recorded).
2. **Unchanged.** First run, named file not there, a store of another name, a study without COMPLETE (FAIL and PRUNED), the session mismatch named and automatic, the identity refusal, checkpoint resume and binding refusal, and random screen studies all pass in s956a, s935a, B123 and the 7 gates. In the big `try`, every exception other than KeyError and the two refusal types used to be "Could not load" and passed over; it now stops the run. The ones I could name are: Optuna `StorageInternalError` (lock, I/O), `sqlalchemy DatabaseError` (damaged file), `RuntimeError` for an old table schema, JSON errors in attributes, and errors from the three conflict checks. I found none that was rightly passed over before: each is a study that is there and was not read. The old-schema store is the closest. It is permanent, and in AUTO it now blocks selection (N4).
3. **KeyError.** Yes, see G2. Smallest narrowing: only a KeyError raised before `_candidate_study` is set counts as absence (2 lines, tried).
4. **Words and WATCHER.** See N2. WATCHER: the child exits non-zero, `R1_STEP_FAILED_BRANCH` (`agents/watcher_agent.py:2157-2184`) makes `recommended_action="escalate"`, and the run halts ("already halting, for its own reason", `:5097-5099`). It does not retry by itself. On the next start WATCHER passes the same explicit `study_name` with `resume_study=True` (`:3514-3519`). The package test (`test_a_study_that_cannot_be_read_is_never_replaced`, the same start on the healthy store) shows that the original study goes on with ordinal +1 and no new store. I did not run WATCHER itself.
5. **Temporary limitation, duplicate, speed, fewer lines.** No new wait or mechanism. There is one extra `listdir` per automatic pick, which costs nothing that matters. The two routes still each have their own "absent or unreadable" rule (serial: `stat` plus `_unread`; multi-worker: `read_study_identity`). G3 brings the second into line with the first. A shared helper would take fewer lines in total, but it would be a refactor outside this defect. The limits are N4 and the WATCHER halt on a transient lock (the halt needs a person or the next start, so there is no automatic retry). Both follow the owner's words. Neither is a defect of this package.

## Planted faults
The brief says there are two planted faults. My candidates are G1 (the red gate) and G2 (the broad KeyError), with G3 as a third road. I cannot tell from the code which of these were planted.

## Tried and found right
- The named and automatic refusal on a lock, an EIO at the stat and an EIO at the folder. The healthy rerun continues the original study (package test, 16 passed, 1 skipped).
- The confirmed-absence cases still open a fresh study.
- `default_resume_pick`: on a lock and on a damaged store it refuses; a store of another name is skipped with one line (G-RESUME-LOCK-NP PASS). The holder keeps its lock and no file changes.
- My proposed changes keep s956a, s935a, B123 (530) and 7 random-screen gates green.

## Not tried
- The whole `tests/test_step1_random_screen.py` (20 gates plus 60 mutants, including H1/H2 and CLI gates that need a base checkout); only the 7 gates named above were run.
- `tests/test_s947a_row_identity.py` and `tests/test_sequence_alignment_s909a.py`: they are outside question Q2 and not touched by R3.
- **`test_hash_fields_b7_b9_b10_b11` is not run here (it killed a job on 12-28); it is left to the lead.**
- G3 inside the real multi-worker route (unit level only). WATCHER itself. Real stores, workers, rigs and GPU. Hit rate: not measured.
- Every test file I ran was first grepped for absolute paths into `/home/michael/distributed_prng_analysis`. The only hits are in `test_step1_random_screen.py` (`_PROD_STORE`, a mutant anchor), and the gates replace that path with a made-up temporary folder before running (`_run_route`: `.replace(_PROD_STORE, f"sqlite:///{wd}/")`). Its scratch went to `S90D_SCRATCH=/tmp/s988a_home/scratch`. I found no dataset, pointer, ledger or seal path. Memory peak was 0.58 GB (`/usr/bin/time -v`), with one test process at a time. Nothing was killed. One B123 run reached my 9-minute `timeout` at about 52%, with no failure up to that point, and was split.

## Logs
`logs/` holds the tails of each run, the probe scripts and the multi-worker probe output before and after. `proposed_s988a.diff` is against the package (the R3 tree), in 3 files: `window_optimizer_bayesian.py` (G2), `utils/step1_sampler.py` (G3), `tests/test_step1_random_screen.py` (G1).
