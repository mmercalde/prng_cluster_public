# ATTACK_s969a — short read, seal-time ON, correction round after X-M1-SEAL-ON R1 (s968a, 25 program lines)

**BREAK 0 · GAP 3 · NIT 4. The package can go on.** One GAP is new in these 25 lines (G1, a stop after a cut write, which only a person can clear). A tried correction for it is in `proposed_s969a.diff`: 2 program lines, 2 docstring lines and 2 tests. Beta's Q3 holds on every road I tried.

Base: `e305c19` (first command). Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s969a_inputs`: rc 0, no output. `package_s968a.diff` was laid on the worktree (`git apply --check`, then apply: clean). Nothing in this job measures hit rate. Nothing was judged by whether a seed is found.

## Prior record

Searches run (worktree at e305c19 plus the package, read-only):
- `grep -rlI -- "<pat>" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, for these patterns:
  - `st_nlink`
  - `\.part`
  - `_isolated_file`
  - `second hard link|hard-link|hard link`
  - `_made_up_stream|made-up stream`
  - `linked data|data.*symlink|symlinked`

  I read the hits around the match:
  - `docs/exchange/from_beta/X-M1-ITEM6_R1_BETA_REVIEW.md:81-87` (item 6's link/unlink window and the two names of one inode).
  - `docs/exchange/from_gemini/X-M1-ITEM54_R1_GEMINI_REVIEW.md:108` (a kill between `os.link` and `os.unlink`, practice's `recover_stage_link`).
  - The ITEM52 R2/R3 requests.
- Code reads by line range:
  - `chapter_13_diagnostics.py:95-157, 270-360, 395-470`
  - `pool_contract.py` (the package hunks, and `_read_seal_files` at 2150-2187)
  - `scripts/make_loop_workspace.py:113-153, 213-275, 366-410, 580-600`
  - `scripts/stage_release.py:395-445, 764-790`
  - `agents/watcher_loop.py:325-425, 680-690, 1505-1530, 3118-3175, 4000-4010`
  - `agents/retrain_check.py:85-103`
  - `agents/watcher_agent.py:6383-6395`
  - `scripts/outcome_known_setup.py:115-135`
  - `scripts/practice/run_practice_loop.py` (grep for links, markers and the ledger folder)
- Inputs read: Beta's review (whole), `delta_since_seal_r1.diff`, `READY_s968a.md`, `gitenv16.sh`.

Labels:
- Q3 roads (marker, both `samefile` calls, policy, schedule): **ALREADY RECORDED**, X-M1-SEAL-ON R1 Q3. Here they are tried, and they hold.
- G1, the hard-link refusal after a cut write (`make_loop_workspace.py:243`): **NEW**. The link/unlink window itself is ALREADY RECORDED for item 6's own files (X-M1-ITEM6 R1 Beta:81-87; `stage_release._own_part`, `stage_release.py:421-434`). The new call to `_isolated_file` in `stream_settings` was not part of that record.
- G2, a nested practice stream with a linked folder inside the workspace gets ERROR_NOT_FROZEN: **NEW**. It does not come from these 25 lines but from the package's switch-on. KE12 "alias dotdot" covers only a link in the marker's own path.
- G3, no test of a link in place of `watcher_policies.json`: **NEW** (planted fault 2).
- The loop's handling of a failed grade (`_once_more`, then STOPPED; `watcher_loop.py:4004-4008`), and the receipt read as damage evidence (B133, `pool_contract.py:2150-2187`): **ALREADY RECORDED**. These are pre-existing and are not changed here.
- Beta's Q4: not proposed, by the owner's word.
- Nothing here CHANGES A RULING.

Not searched: the host beyond this worktree, ser8 archives, the private repository, project files outside the repository, `logs/e2e_session` (git-ignored), any live stream folder.

## Findings

### G1 (GAP, new in these lines): one cut write stops every later honest `create --real` until a person removes a `.part`
- **File and line:** `scripts/make_loop_workspace.py:242-245`. The new `SR._isolated_file(Path(there))` refuses any settings file with `st_nlink != 1`.
- **Inputs:** `create --real` on a stream folder that lacks `configs/scraper_6p2.json`. Item 6's writer (`stage_release._write_new_file`, `stage_release.py:764-776`) does `os.link(tmp, final)` and then `os.unlink(tmp)`. Suppose one passing EIO on that unlink, or a kill or power loss between the two calls.
- **What happens:**
  - The first create refuses `STREAM_SETTINGS_NOT_WRITTEN`. It leaves the whole, correct file with a second name `.scraper_6p2.json.<pid>.part` (nlink 2).
  - Every honest retry then refuses with: `STREAM_ISOLATION: …/configs/scraper_6p2.json is not a single plain file in a folder without links; nothing was copied`. The words do not name the `.part`.
  - Before this round the retry compared the bytes (equal) and went on.
  - It does not go on by itself; a person must find and delete the `.part`. The case arises without a person's hand.
- **How shown:** run, `probes/probe_s969a_q2_test.py::test_p4…`, log `logs/probe_q2_p4.txt`:
  - FIRST rc 2 NOT_WRITTEN
  - left `['.scraper_6p2.json.<pid>.part']`, nlink 2
  - SECOND rc 2 STREAM_ISOLATION
  - bytes unchanged
- **The same refusal for a hard link made by a person** (`test_p3`): a second name on a file with the right bytes is refused.
- **Why the nlink rule is not needed here:** `stream_settings` only reads a file that is there and compares its bytes. It writes only absent names, by `os.link`, which never clobbers. So nothing is written through a second name. Containment needs only the link half of `_isolated_file`. Owner question 6 asks about unnecessary restrictions, and this is one.
- **Smallest correction (tried):** `proposed_s969a.diff` replaces the 4-line try/`_isolated_file` block with 2 lines:
  - It keeps item 6's `resolve() != path` link test and the plain-file test (`S_ISREG` by `lstat`).
  - It drops only the `st_nlink` rule.
  - The docstring says so.
  - Two tests are added: a link in place of `watcher_policies.json` (G3), and the cut-write retry. The cut-write test is red on the package (`logs/pkg_with_new_tests.log`: 1 failed, 15 passed) and green on the proposal (`logs/prop_s950a_newtests.log`: 16 passed). The probe file passes 18 of 18 on the proposal (`logs/prop_probe_q2.log`).
- **Reuse alternative, not tried:** item 6's `_own_part` (`stage_release.py:421-434`) recognises exactly this leftover and could be accepted beside `_isolated_file`. But it would also have to keep the resolve test, so it is more lines than the proposal.

### G2 (GAP, from the package's switch-on, not from these 25 lines): a nested practice stream with a link inside its workspace path gets final ERROR_NOT_FROZEN
- **File and line:** `chapter_13_diagnostics.py:429`, together with `_made_up_stream:285-286`. The marker is looked for at lexical parents of the **resolved** ledger path.
- **Inputs:** a practice workspace `root/data/practice/s` in which `data`, `practice` or `s` is a link to a folder outside the workspace. The marker is at `root`. The switch is on, and a seal comes after the draw time (as every replay seal does).
- **What happens:** the healthy look does not find the marker at the resolved place's `parents[2]`. It grades `ERROR_NOT_FROZEN`, which is final. The base and an unlinked layout give GRADED_HIT.
- **How shown:** run, `probes/probe_links.py`, log `logs/probe_links.log`. All three link places give ERROR_NOT_FROZEN on a healthy look.
- **Who meets it:** only a layout with a link that a person made. No practice or replay code makes such a link (grep for symlink and link in `scripts/practice/*.py` and `make_loop_workspace.py`; only the survivors `os.link` at :569). It is rare, but it would turn a practice stream's grades into final refusals.
- **No correction proposed:** it is outside Beta's identified defects, and the owner said not to expand the scope. For the lead and owner: one idea is to look for the marker also above the unresolved (`absolute()`) ledger path.

### G3 (GAP, test coverage): the link check on `watcher_policies.json` itself has no test
- **What I did:** planted fault 2 runs `_isolated_file` for `configs/scraper_6p2.json` only.
- **What happens:** all 14 tests of `test_create_real_stream_settings_s950a.py` still pass (`logs/fault2_s950a.log`).
- **Effect:** with that fault, a link in place of the policy file is accepted, and the grader reads through it. A write through a file-level link cannot happen (`os.link` does not follow the final name), so this is a test gap, not a write outside the folder.
- **Correction:** the first test in `proposed_s969a.diff` covers it. It is red on fault 2 (`logs/fault2_with_new_tests.log`) and green on the proposal.

### N1 (NIT, words): a loop of links or a name too long gets the advice "Fix the permission or the disk fault"
- **File and line:** `chapter_13_diagnostics.py:303-308`, through `storage()` at :112-126.
- **What happens:** for ELOOP or ENAMETOOLONG in a marker's declared path, the look stops at every try and writes nothing (`logs/probe_links.log`). The message names the path, but it says to fix a permission or a disk fault. The real fault is the marker's path.
- **Who meets it:** only a marker made or edited by hand. `create` writes the workspace's own absolute path. Before this round such a marker gave ERROR_NOT_FROZEN, which was final; a stop is the safer of the two.
- **Correction:** none needed. The docstring states the behaviour.

### N2 (NIT): Python 3.10's `Path.resolve()` passes over an lstat error
- **Where:** `pathlib` through `posixpath._joinrealpath`: an `OSError` there is read as "not a link". The calls on this road:
  - item 6's `_isolated_file`, which the new `stream_settings` line uses
  - `chapter_13_diagnostics.py:429`
  - `pool_contract.py:1055`
- **Effect in `create --real`:** a linked `configs` plus one EIO at that lstat would pass the link check. This needs a person-made link and a fault at the same moment.
- **Effect in grading:** the one EIO I planted inside resolve on a linked layout was stopped by the pointer check before any grade (`logs/probe_links.log`, "RAISED PointerValidationError … later ERROR_NOT_FROZEN, lines 1"). The stray lstat at `pool_contract.py:1055` took a one-shot fault meant for the policy file and changed nothing (`logs/probe_q3_long0.log`, case D).
- **Correction:** none proposed (theoretical).

### N3 (NIT, words)
- `scripts/make_loop_workspace.py:7-8` says "the two stream settings files … are whole and stay" after a refusal. A cut unlink also leaves a `.part` second name beside one of them (G1 run). It may also be only the first of the two.
- The `stream_settings` docstring (:228-232) does not say that a second hard link is refused. The proposal changes the rule and the words together.
- The old test's "nothing read there" is already named in READY.

### N4 (NIT, owner question 6, duplicate)
- `_same_folder` (`chapter_13_diagnostics.py:303-308`) repeats `look_up`'s mapping (:95-105: missing → None, any other error raises with the path).
- `a, b = look_up(named), look_up(here); return bool(a and b and os.path.samestat(a, b))` would reuse it in the same number of lines.
- Optional. No change is needed, and nothing is wrong.

## The questions, answered

1. **Beta's Q3: no passing error left that ends in a final wrong grade or refusal**, on the roads I could reach.
   - Script: `probes/probe_q3.py`. Each case got one fault, then a healthy look. Every case was run twice: once with a one-shot fault, once with the fault lasting the whole look. Faults were EIO and EACCES, in replay and nested practice. Results: 22/22 per run (`logs/probe_q3_long0.log`, `logs/probe_q3_long1.log`).
   - Each lookup and what a fault there does now:
     - **The marker's look-up** (`load_json_safe` → `look_up` → `os.stat`, :141 and :101), at the marker's folder and at the stream folder (practice, where no marker is): stops naming the file, writes no grade line, and the next look gives one GRADED_HIT. The marker *open* is covered by KE12. There is no `lexists` on this road: the look-up is `os.stat`.
     - **`samefile`, first argument** (the declared path): KE12, 8 cases.
     - **`samefile`, second argument** (the folder here, `root` or `ledger_dir`), for both lookups, in replay and practice: stops, no line, then one GRADED_HIT. This is not covered by KE12, because KE12 matches the path string and fails only the first stat.
     - **Policy `os.lstat`** (:329) and **policy open** (:143), stream without a marker: stops, no line, then the healthy ERROR_NOT_FROZEN once.
     - **Schedule open** (`utils/scraper_config.load_config:258`): a ValueError "nothing is graded", raised before the grader, no line, then the healthy answer once. The schedule has no stat on this road (trace `probes/probe_trace.py`).
     - **The receipt:** B133's damage path (`_read_seal_files`, `_second_try`). This is pre-existing and not changed by this round; I did not plant faults there.
   - Residual limit: a *passing ENOENT or ENOTDIR* at `samefile` is still read as "frees nothing", which in replay is final ERROR_NOT_FROZEN. On a local file system an existing folder does not give ENOENT for a moment, and Beta's words ask for missing parts to free nothing.
2. **The other side.**
   - A real stream never reaches the new stop through its own marker. `mode == "real"` ends the test before `samefile` (`:294`, short-circuit `and`).
   - A replay marker left in a real stream's folder, a loop of links or a name too long all need a person's hand. They stop at every look, with words that name the path (N1 on the advice). They go on by themselves once the cause is gone; nothing final is written (the probes' later looks).
   - "Folder without rights": the declared folders are the workspace and its own ledger folder. EACCES there means the grader cannot reach its own ledger anyway. A passing EACCES grades once on the next look (probe B).
   - No new stop arises without a person's hand **in grading**. In setup it does: G1.
3. **Beta's Q2.**
   - A linked `configs` refuses, and its target stays empty (the s968a test passes).
   - A first create without `configs/` gives 0 (`test_p1`), and a second create after a first gives 0 (`test_p2`).
   - The source checkout as its own stream is not checked or written (existing tests pass).
   - **A hard link is refused, and so is the honest retry after a cut write (G1).**
   - The only road to a write outside the folder I found needs a person-made link and a fault at the same moment (N2). A check-then-write gap (the check, then `resolve_in_clone`, then the write) also needs a person or another program to swap in a link; not a finding.
4. **Finding 2, the marker's new key.**
   - Paths and sums are right in every case:
     - a separate folder, absent or with the same bytes (s968a tests; `test_p1`)
     - the source checkout, as the files stand there, `null` for an absent file
   - No reader compares the marker whole or counts its keys (all by reading):
     - `load_workspace` (`watcher_loop.py:325-350`)
     - `real_binding` and `real_switch_on` (357-374)
     - `require_real_binding` (407-420: `real.root`, `real.config_sha256`, `stream`)
     - `_alignment_root` (685: `source`)
     - `watcher_agent.py:6387` (`"practice" in marker`)
     - `outcome_known_setup.py:124-135` (named keys)
     - `make_loop_workspace.load_marker` (145-153)
   - The survivors install keeps the key (`dict(marker, …)`, :591).
   - The retrain's clone is a replay `create` without `--real` (`retrain_check.py:98`), so it gets no key and carries none.
   - An existing workspace without the key goes on as before: no reader requires it. I did not run `test_loop_real_mode` (left to the lead; READY reports 83 of 83).
5. **Words.** No sentence is untrue in the grading code. Three are inexact: N1 (advice), N3 (the module sentence after a cut write; the docstring silent on hard links), and the old test's "nothing read there" (already named by READY).
6. **Owner's question.**
   - One unnecessary restriction: the `st_nlink` rule in `stream_settings` (G1). It can go; tried, 2 lines.
   - One duplicate that is optional (N4).
   - No temporary limitation, no new wait and no performance cost: the new reads are one `samefile` pair per look, as before, and two small file reads per `create --real`.

## Planted faults (each in its own copy of the test tree, removed at the end)
1. `_same_folder` also takes `PermissionError` as "missing": **caught**. KE12 gives `BEHAVIOUR [KE12] lookup replay workspace PermissionError: not stopped: ERROR_NOT_FROZEN` (`logs/fault1_KE12.log`).
2. The `_isolated_file` call made for `configs/scraper_6p2.json` only: **not caught** by the package's tests (14 passed, `logs/fault2_s950a.log`). It is caught by the first test of the proposal (`logs/fault2_with_new_tests.log`). This is G3.

## Runs (tree = `git archive` of e305c19 + `package_s968a.diff`, in `/tmp/s969a_yksI/new`)
Every command started with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=` and had the torch python first on PATH. TMPDIR and K3_SELFTEST_DIR were under `/tmp/s969a_yksI/work`. Commands ran one at a time, in the foreground. Peaks come from `/usr/bin/time -v`.

| File | Result | Peak | Log |
|---|---|---|---|
| tests/test_create_real_stream_settings_s950a.py | 14 passed | 92 MB | logs/s950a.log |
| tests/test_stage_release_k3.py --only KE10 | PASS | 58 MB | logs/k3_KE10.log |
| tests/test_stage_release_k3.py --only KE11 | PASS | 51 MB | logs/k3_KE11.log |
| tests/test_stage_release_k3.py --only KE12 | PASS (incl. lookup_error 8 cases) | 58 MB | logs/k3_KE12.log |
| tests/test_loop_real_cycle.py -k items_52_53 | 9 passed, 169 deselected | 551 MB | logs/cycle.log |
| probes/probe_q3.py (one-shot; look-long) | 22/22; 22/22 | 53 MB | logs/probe_q3_long0.log, logs/probe_q3_long1.log |
| probes/probe_links.py | see G2, N1, N2 | small | logs/probe_links.log |
| probes/probe_s969a_q2_test.py | 2 failed (p3, p4 = G1), 16 passed | small | logs/probe_q2.log, logs/probe_q2_p4.txt |
| proposal: s950a + 2 new tests | 16 passed | small | logs/prop_s950a_newtests.log |
| proposal: probe file | 18 passed | small | logs/prop_probe_q2.log |
| package + 2 new tests | 1 failed (cut-write retry), 15 passed | small | logs/pkg_with_new_tests.log |

- No process came near 3 GB and none was killed for memory.
- `logs/probe_q3.log` is the first run of the Q3 probe. It had a bug in the probe itself (the E and F2 cases looked at the previous case's folder), and the reruns correct it. It is kept for the record only.

**Path grep before the runs:**
- In the three ordered test files, every path is under the test's tmp folder or REPO (the archive tree).
- `/elsewhere` and `/nowhere` are strings in made-up markers and settings; nothing opens them. `/proc/self/...` is read only.
- My probe files use only `K.fresh(...)` folders under K3_SELFTEST_DIR, or pytest's `tmp_path`.
- All files were allowed to run.

**Git:**
- The test tree got its own git folder from `gitenv16.sh`; alternates point to the read-only object store.
- The K3 base modules came from `git archive 9691f25 chapter_13_diagnostics.py pool_contract.py` (K3_BASE_TREE).
- GIT_DIR was never exported. No `git init`, `git config` or `git clone` was run by me in a shared tree.

## Not tried, left to the lead
- `tests/test_hash_fields_b7_b9_b10_b11.py`: not run here by order (it killed a job on 12-28).
- `tests/test_loop_real_mode.py`, `tests/test_watcher_loop_lane_a.py`, `tests/test_practice_streams.py`.
- The full K3 file and its mutant modes; `scripts/todo_landing_check.py`.
- Every file on the forbidden list.
- No fault was planted in the receipt read or in `pool_contract`.
- The proposal was run only against `test_create_real_stream_settings_s950a.py` and my probes.

## Files here
`ATTACK_s969a.md`, `proposed_s969a.diff` (applies with `git apply --check` on e305c19 + package), `probes/` (the 4 probe files), `logs/` (26 files), `SHA256SUMS`.
Temporary folder `/tmp/s969a_yksI` (test tree, base tree, fault and proposal copies, work folders): removed at the end, by its full name.
