**BREAK 0, GAP 0, NIT 3. The package can go on.** (NIT-1 has a tried two-line correction in `proposed_s992a.diff`; if taken, the registered lines for `window_optimizer_integration_final.py` in `tests/test_discovery_boundary.py` must be renewed with it.)

# ATTACK_s992a: short independent read, X-M1-STEP1-ROWS package R4 (delta since R3)

Base: `fb421201` (HEAD checked first: `fb42120`). Proof and scratch folders: `/tmp/s992a_tree`, `/tmp/s992a_pt`, `/tmp/s992a_probe`, `/tmp/s992a_logs`, all removed at the end of this job (see the end of this page).
Inputs: `cd ~/s992a_inputs && sha256sum -c --quiet SHA256SUMS_lead` gave rc=0, no lines (every file OK).
I wrote none of this code.

## Prior record

Searches run (worktree at fb42120 with the package laid on it):
- `grep -rln "X-M1-STEP1-ROWS" docs/exchange docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/PROJECT_FILE_CATALOG.md`: hits in `docs/exchange/LEDGER.md`, `docs/exchange/DEFERRED.md`, `to_beta/X-M1-STEP1-ROWS_R1/R2/R3_ALPHA_REVIEW_REQUEST_*`, `from_beta/X-M1-STEP1-ROWS_R1/R3_BETA_REVIEW.md`.
- `grep -n "partition" docs/BACKLOG.md docs/TODO_CONSOLIDATED.md | grep -i "step1\|row\|R3\|Q3"`: `docs/TODO_CONSOLIDATED.md:332` (an older partition-path open point, item 6) and `:588` (row B166/d4).
- `grep -rln "read once\|optuna_studies could not be read\|getmtime" docs/TB_RULING_* docs/PROPOSAL_* docs/*_AUDIT.md docs/LEADS.md docs/BACKLOG.md docs/TODO_CONSOLIDATED.md`: no hits.
- `grep -n "STEP1-ROWS" docs/exchange/DEFERRED.md`: line 90.

Documents that already decide or record the subject:
- Beta R3 review (`~/s992a_inputs/in/X-M1-STEP1-ROWS_R3_BETA_REVIEW.md`, Q1 at its lines 38 and 52-56, Q4 at its lines 41 and 64-66): what this delta answers.
- `docs/exchange/DEFERRED.md:90`: R3 Q3 (KeyError on the partition path) deferred, by the owner's word of 10:12 AM; not built here and not judged here.
- `docs/TODO_CONSOLIDATED.md:588` (row B166 d4): "Open for the lead: replace `_D4_THIS_COMMIT` in `tests/test_discovery_boundary.py` with the full sha of `aafa0c0`". The `test_only.diff` does that.

Labels:
- NIT-1 (the route's failed folder read gives a bare OS error): NEW.
- NIT-2 (an entry of the listing that cannot be stat'ed while sorting gives a bare OS error, both paths): NEW as a written finding. It was there before this delta (main and R3 have the same `getmtime` sort).
- NIT-3 (a folder named `window_opt_*.db` is reported as "disk I/O error"): NEW. These are the driver's own words.
- The replacement of `_D4_THIS_COMMIT` by `aafa0c0`: ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:588`).
- The deferred partition-path KeyError: ALREADY RECORDED (`docs/exchange/DEFERRED.md:90`).
- Nothing here CHANGES A RULING.

Not searched: the host outside this worktree, ser8 archives, the private repository, project files outside the repository, `logs/e2e_session/` (owner ruling files), web pages.

## Findings

### NIT-1: the parallel route's failed folder read is a bare OS error, not a refusal sentence
- **Where:** `window_optimizer_integration_final.py:3829-3832` (packaged).
- **Inputs:** `n_parallel > 1`, automatic resume. `os.listdir("optuna_studies")` fails with anything but FileNotFoundError (EACCES, EIO).
- **What happens:** the OSError goes up raw, with no handler between it and the caller (I read 3540-3830). The outcome is right: no study is opened and nothing is written. But a person sees only `PermissionError: [Errno 13] ... 'optuna_studies'`, with no line saying that the run was refused before any worker started and that nothing was written. On the same failure the serial path (`window_optimizer_bayesian.py:2278-2283`) gives the full sentence. Beta R3 Q1 named both selectors, and the owner asked for the diagnostics to be corrected.
- **How shown:** by reading. The fix was tried on a stand-alone copy of the same lines with a made-up PermissionError. Output: `REFUSED: automatic resume refused before any worker starts: the folder optuna_studies could not be read (PermissionError: [Errno 13] Permission denied: 'optuna_studies'); no study is taken or opened in its place; nothing was written to a study`.
- **Smallest correction:** `proposed_s992a.diff`. It widens one import and adds one `except OSError` of two lines. The patched file compiles, and pyflakes (venv) finds no undefined name. I did not run the route test with it, because `tests/test_step1_random_screen.py` was not run (see below). It moves the registered lines, so `_NONSCREEN_HUNKS` and `_ROWS_LINES_SHA256` for this file would need renewing.

### NIT-2: an entry that cannot be stat'ed during the mtime sort is a bare OS error (both paths; same before this delta)
- **Where:** `window_optimizer_bayesian.py:2284-2288` and `window_optimizer_integration_final.py:3833-3836`, `sorted(..., key=getmtime)`.
- **Inputs:** a dangling link `optuna_studies/window_opt_X.db`, a file deleted between the listing and the sort, or EIO/EACCES on one entry.
- **What happens:** the old glob also listed the dangling link (probe q1: both lists hold it), so the same `getmtime` raises `FileNotFoundError`/`OSError` raw. No study is opened. The message does not say that the run was refused or that nothing was written. In the dangling case the "missing" file is a real absence, so the run stops where skipping that one entry was possible. That is safe and not untrue.
- **How shown:** reading, plus probe q1 (set and order identical old/new, dangling link in both).
- **Correction:** none proposed. Behaviour is unchanged from R3 and main; it is noted only so it is not mistaken for something new.

### NIT-3: a folder named `window_opt_*.db` is reported as "disk I/O error"
- **Where:** `utils/step1_sampler.py` `read_study_identity` → `driver_error`; the serial `_unread` is the same.
- **What happens:** the refusal says `could not be read (OperationalError: disk I/O error)`. The sentence is true: those are the driver's own words, and the reason Beta Q4 asked to see. But a person could look for a failing disk when the entry is really a folder.
- **How shown:** probe q2, `logs/q2_messages.log`. **Correction:** none proposed; the stated rule is that the driver's own reason is shown.

## The six questions

1. **Automatic choice (both files).**
   - **Same files, same order:** yes. Probe q1 used 16 crafted names: a dot name, `.DB`, `Window_`, `-journal`, `.db.bak`, names with a newline, `window_opt_.db`, `window_opt[1].db`, a literal `window_opt_*.db`, a folder `window_opt_dir.db`, a link, a dangling link and `xwindow_…`. The new filter gave the same set in the same order as `glob.glob("optuna_studies/window_opt_*.db")`, and the same order after the mtime sort, ties included. `startswith("window_opt_") and endswith(".db")` cannot overlap ("_" ≠ "."), and fnmatch on Linux is case-sensitive.
   - **A failed read left behind which a new study is opened:** none in the delta's lines. In the serial path a failed listing refuses (2282-2283), a failed stat refuses (2298-2299), and every load or read error refuses (2414-2420). Only a KeyError raised by the load itself, with no study object, is skipped (2415-2418, unchanged). In the route, the one listing feeds `default_resume_pick`, which refuses every unreadable store except a KeyError. The route's KeyError question is Beta R3 Q3, deferred. Pre-existing and not counted: `os.path.exists` in the route's fresh-name loop (3851) answers False on a stat that fails. It only chooses a name; it does not pick a study.
   - **Removed imports:** `_glob` and `_mpglob` are referenced nowhere (grep). pyflakes 3.4.0 (venv) gives 0 "undefined name" across the three files. `integration_final.py:710` has its own separate `import glob as _glob`.
2. **Refusals (probe q2, `logs/q2_messages.log`; test `test_a_study_that_cannot_be_read_is_never_replaced`):**
   - Locked: `OperationalError: database is locked`. The test asserts these words and that the message does not say "commit".
   - Damaged: `DatabaseError: file is not a database`.
   - Empty file (route, read-only): `OperationalError: no such table: version_info`. The file stays 0 bytes.
   - Failed stat: "the file could not be checked, OSError: …" on the route, and "study file … could not be checked (OSError: …" on the serial path. Neither says "exists" any longer.
   - Failed folder look (serial): "the folder optuna_studies could not be read (OSError: …".
   - KeyError after the study was found (serial): "study 'X' could not be read (KeyError: 'type')". The KeyError has no cause or context, so `driver_error` shows it as is.
   - I found no untrue sentence. "nothing was written to a study" is now scoped, as Beta asked. NIT-1 and NIT-3 are the only places where the text is shorter or less clear than a person needs.
   - By reading only: Beta's I:4534-4539 point. `record_uncredited("search_raised", f"{type}: {exc}")` now receives the refusal's own text, which carries the driver reason.
3. **`driver_error`:** its three lines are the old three lines, character for character. The second place (serial `_unread`) decides nothing by the text: its KeyError split is by `except KeyError` and `_candidate_study is not None`. On the route, "no study of this name" and "unreadable" are still split by `why.startswith("KeyError:")` on exactly the same string. Probe q2: no-study → `KeyError: 'Record does not exist.'` → skipped and passed on; damaged, locked and folder → refused. The only change in the serial message is a 300-character cut and collapsed whitespace.
4. **Healthy continuation:** no difference found. On success the old code called `listdir`, threw away the result and then scanned again with glob. The new code uses the one listing, and q1 shows it gives the same names in the same order. The mtime sort and everything after it are untouched. In `tests/test_s956a_session_refusal_order.py`, every "same start on the healthy store goes on in the original study" check passes, and so do `test_the_folder_is_read_once` and `test_confirmed_absence_still_opens_a_fresh_study` (3 cases).
5. **`test_only.diff`:** byte-identical to the package's hunk for `tests/test_discovery_boundary.py` (blobs 515c75b→c21956f). The registered landed ranges of `_ROWS_THIS_COMMIT` equal the new side of `git diff -U0 HEAD` for all three files (5/5, 21/21, 17/17), and the sha256 of the listed lines matches `_ROWS_LINES_SHA256` for each (probe q5). Planted changes (probe q5b):
   - Inside a registered line (`"window_opt_"` → `"window_opt"`): **RED**, "the registered lines of Step 1's rows are not the ones that landed".
   - Outside (one character in "starting fresh"): **RED**, "differs outside".
   - As packaged and after restoring: GREEN.

   The d4 entries are now read from `aafa0c0` by `git show`, without `_strip_item43`, and the text check is green with them. Note: this replays only the text part of `gate_nonscreen` by importing the file's functions. I did not run the file (see below).
6. **Planted faults in the delta (each restored, `cmp` identical):**
   - F1, the serial candidates taken from a second glob scan (the R3 form): **caught**. 1 failed, among `-k "read_once or cannot_be_read"`.
   - F2, `driver_error` reduced to `root = e` (Optuna's outer error shown): **caught**. 2 failed, the locked-store cases.

## Tests run
- `tests/test_s956a_session_refusal_order.py`, in a `git archive HEAD` tree with the package laid on it: **18 passed, 1 skipped** (the designed skip at line 192), 50.6 s, peak RSS 218 MB. Log: `logs/s956a_run.log`. Before running it I grepped it and the files it imports (s935a, b123, s909a) for real paths: no absolute path into the repo. All stores live in pytest `tmp_path`, and `_OPTUNA_STORAGE_BASE` is monkeypatched to it.
- Process slip, stated plainly: one re-run of the same file with `-rs`, only to name the skip, was started without the `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY` prefix. It had `CUDA_VISIBLE_DEVICES=` and the same tmp basetemp. Result: the same 18/1.

## Not run, and why
- `tests/test_step1_random_screen.py` (its R4 lines: `RNP-lock-auto` wording and "route, folder read once"): **not run**. It has hits on `/home/michael/distributed_prng_analysis` at lines 1363 and 2651. They are a source-text replacement constant, but not a made-up folder, so the rule says it does not run. Left to the lead.
- `python3 -u tests/test_discovery_boundary.py` whole: **not run**. It is on this job's forbidden list, and that list was read as taking priority over "if the memory allows". Only the text part of the non-screen check was replayed (q5b, peak 27 MB). Left to the lead.
- `test_hash_fields_b7_b9_b10_b11`: not run here (it killed a job on 12-28); left to the lead.
- Not tried: the route under a real `n_parallel > 1` start, a real dataset, GPU or rig; R3 Q3 (deferred by the owner).
- Outside the delta, noted and not counted: the route's identity read (`read_study_identity`) does not touch trials, so a study with a damaged trial row is "read" and chosen there (q2, "dmg trial row → good"). The serial path refuses it. This is next to the deferred partition item, not new work here.

## Files here
`ATTACK_s992a.md`, `proposed_s992a.diff`, `logs/` (`s956a_run.log`, `q1_names.log`, `q2_messages.log`, the probes `q1.py`, `q2.py`, `q5.py`, `q5b.py`, `plant.py`), `SHA256SUMS`.

## End of job
The temporary folders `/tmp/s992a_tree`, `/tmp/s992a_pt`, `/tmp/s992a_probe` and `/tmp/s992a_logs` were removed. `git config --get core.worktree` in this worktree: no output (rc=1).
