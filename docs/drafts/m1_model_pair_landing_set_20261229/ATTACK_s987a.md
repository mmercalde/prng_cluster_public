**BREAK 0 · GAP 1 · NIT 2. The package can go on. The one GAP has the same cause as Beta R3 Q2, at a third place in `_finish`. Its tried correction is four lines (`proposed_s987a.diff`). Taking it or not is the lead's call.**

# ATTACK_s987a: the model pair after the R3 correction, a short independent read

Base: `00aef4d` (the first command answered `00aef4d`). The package was laid on the worktree with `git apply package_model_pair.diff`, which was clean. Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s987a_inputs` gave rc=0 and every hash matched.
Proof and scratch folders: `/tmp/s987a_tree` and `/tmp/s987a_probe`. Both are removed. pytest's own folders under `/tmp/pytest-of-michael/` are shared with other sessions and rotated by pytest; I did not touch them.

## Prior record

Searches run, scoped to this question only. The brief says "no search through the repository", so the full CLAUDE.md list of searches was **not** run.
- `grep -rln "MODEL-PAIR" docs/exchange` found the R1, R2 and R3 requests and Beta reviews, plus `LEDGER.md`.
- `grep -rn "RETRAIN_REFUSED" docs/exchange/from_beta/X-M1-MODEL-PAIR* docs/TODO_CONSOLIDATED.md docs/LEADS.md` found only R3 Beta line 63 (the recount case).
- `grep -n "_finish\|first look\|is_file\|recount" X-M1-MODEL-PAIR_R{1,2}_BETA_REVIEW.md, R3 request` found only R2 Beta line 55 (directory or dangling marker, now fixed).

Labels:
- GAP-1 (a read fault at the first sum of `_finish`, told as a refusal): **NEW**. It shares its cause with R3 Q2 (`X-M1-MODEL-PAIR_R3_BETA_REVIEW.md` §Q2, "If the recount itself raises, the raw error reaches ordinary refusal handling"), but that review names only the recount.
- NIT-1 (`_sum` takes ELOOP or ENOTDIR to mean "absent"): **NEW**. It is outside the delta.
- NIT-2 (two reads of the marker): **ALREADY RECORDED**, Beta R3 Q4. The owner's 7:10 AM ruling limits R4 to the two defects.
- Nothing **CHANGES A RULING**.

Not searched: the host, ser8, the Kamrui, the private repository, project files outside the repository, the rest of `docs/` (the brief rules it out).

## Q1: `_workspace_kind`. Can any failed look or read still give a pair or one model?

**No, in every case I tried.** Shown by running it (`probe_s987a.py`, `test_q1_*`, 13 cases, all pass; `log_probe_1.txt`):

| Fault | Answer |
|---|---|
| `Path.lstat` EIO / EACCES / ENOTDIR / ELOOP (simulated) | `unknown`, naming the error |
| `Path.lstat` ENOENT (simulated) | `pair, absent` (the one true absence) |
| real loop of links as the marker | `unknown` (ELOOP from `read_bytes`) |
| real directory as the marker | `unknown` (IsADirectoryError) |
| real dangling link | `unknown` (FileNotFoundError after lstat found the link) |
| marker removed between the look and the read | `unknown` |
| marker removed after the read, before `load_workspace` | `unknown` (LoopRefusal: "missing") |
| marker mode 000 (refused permission) | `unknown` |
| workspace folder not searchable (mode 600) | `unknown` (EACCES on lstat) |
| no marker | `pair, absent` |

What the answer decides (read): `watcher_dispatch.py:566-567` refuses on `unknown` before any training. `retrain_check.py:640` makes a pair only on `"pair"`. `retrain_check.py:735-736` records `workspace[1]`. Nothing downstream reads the marker again and turns a failure into "pair". `aligned_workspace` at `retrain_check.py:497-498` affects only the wording of a refusal that is raised either way.
`tests/test_model_pair_workspace_s958a.py`: 9 passed (`log_model_pair_workspace.txt`).

One microsecond window, by reading only. `Path.cwd()` is taken at `watcher_dispatch.py:515`, before the lstat. If the workspace folder were renamed inside that window, the lstat would say ENOENT and the answer would be "pair". I do not count this as a finding: the rest of the dispatch uses the same path.

## Q2: every place where going live or putting back can fail. Is any sentence that reaches the person untrue?

### GAP-1: `agents/retrain_check.py:235`, the first sums in `_finish`, at the first look

- **Inputs:** single model and pair; one EIO on the first `_sum` inside `_finish` at the first look. At that point the journal ends at PROMOTING, the `.promote`/`.before` copies stand beside the live files, and no live file has been renamed.
- **What happens:** the raw OSError leaves `_finish`. `run()` catches only `Unfinished`/`CheckRefused`/`RuntimeError`, so it goes on to `_dispatch_checked_request`, where `_retrain_refusals()` includes OSError. The result is **"RETRAIN_REFUSED: [Errno 5] …; the live model stays"**, and the same sentence is stored as the person's notice.
  - The journal still ends at `PROMOTING`, so the request was **not** refused.
  - At the next look, `recover` puts the new model live: "the new model is live and Step 6 ran at a later look".
  - The launch reason is updated, but the stored notice keeps saying "the live model stays", which the files no longer match.
- **Shown by running it:** `test_q2_first_read_in_finish_fails[False/True]`, `log_probe_1.txt`. Files unchanged after the first look: True. Journal tail: `['COPIES', 'PROMOTING']`.
- At a later look (`recover`) the same fault is told truly: `recover`'s `except OSError` gives "OSError: …" with `Unfinished.action`, and makes no claim about the files.
- **Why GAP and not BREAK:** at the moment it is told, "the live model stays" matches the files. What is untrue is "REFUSED" while the promotion is open, and the notice is untrue from the next look on. It needs one read fault in a window of milliseconds, the same likelihood class as Beta's R3 Q2 rows. It is the same mechanism as R3 Q2 (a raw read error in `_finish` reaching ordinary refusal handling), at a place the delta did not cover.
- **Smallest correction:** the four lines in `proposed_s987a.diff`. They wrap that one dictionary in `try` and raise the existing `Unfinished`, worded like the delta's recount branch ("the present state of the live files could not be verified"), with no claim about the files.
  - Tried with the correction: the first look gives `RETRAIN_PROMOTION_UNFINISHED: going live is not finished: the present state of the live files could not be verified ([Errno 5] …); WATCHER tries again at its next look`. Journal still PROMOTING, files unchanged, next look `completed` (`log_probe_2_with_proposed.txt`).
  - With it, all 326 tests of `tests/test_retrain_histories.py` pass (`log_retrain_histories_full_with_proposed.txt`, 3:08, peak 596 MB).
- Inside or outside "the two defects": it is the same defect (Q2: a read failure while going live is told as a refusal), at a third place. If the lead holds it outside the owner's limit, it is one line for the owner.

### The rest of the walk (all read; the delta cases also run)

- `_copy_beside` or `_promote` fails, and `_put_back` succeeds. Then `close("…; the live model stays" / "no model goes live")`. This is true by the sums: every file of the promotion is old or another's. Unchanged.
- `_put_back` fails and the recount succeeds. "All N … as they were before it" (now without the flush clause), "The new model stands whole", or "n new, m old". Each is true for readable files, compared against the sums as Beta did. Beta's case 1 runs green: `test_read_faults_while_putting_back_are_told_as_they_are`.
- `_put_back` fails and the recount fails. The new `Unfinished` says "could not be verified". True. The journal stays PROMOTING and the next look finishes. This is Beta's case 2, green.
- `close()` cannot write REFUSED. The existing `Unfinished` is true.
- In `recover`: a raw OSError is told as "OSError: …", which is true. `Unfinished` and `CheckRefused` are as at the first look.
- The `_put_back` in the "mixed" branch (`retrain_check.py:243-249`) is not in the delta, and its words were recorded in R1 (Beta R3 §Q2, last lines).

### NIT-1: `agents/retrain_check.py:121-122`, `_sum` (outside the delta; one line, not worked on)

`path.is_file()` in Python 3.10 returns False for ELOOP, ENOTDIR, ENOENT and EBADF (`pathlib._IGNORED_ERROS`, checked live), so `_sum` returns None, which means "absent". EIO and EACCES do raise, so Beta's cases and GAP-1 are not affected.
- **When it matters:** a live file of the promotion standing as a loop of links, or under a folder replaced by a file, and whose `old` is None (first deployment, or the first pair's new files). The recount would then count that file as "old".
- **Likelihood:** someone has to plant it. Rare, and against the owner's 7:10 AM principle only in letter.
- **Smallest correction:** a `_sum` that does `lstat` itself. Not proposed here.

## Q3: healthy roads

By reading the delta:
- `_workspace_kind`: `os.path.lexists` → `path.lstat()`. The only difference is when lexists said False because of an error other than ENOENT. The old answer was "pair"; the new one is "unknown". No marker, a real marker, a replay marker, a directory, a dangling link and a read failure give the same answers as before the delta (run, table above).
- `_finish`: the only changed text is the removal of `"; only the flush of the folder failed"`. "The new model stands whole …", "n of N live files are new, m old", "; no operational model is available" and "; WATCHER tries again at its next look" are word for word as before. The new branch is reached only where the old code raised a raw OSError.
- The old failure tests pass: the delta selection gave 77 passed (`log_retrain_histories_delta.txt`, unchanged package), and the whole file gave 326 with the proposed change.

## Q4: by the owner's question

- No temporary limitation, no new gate or wait, and no performance restriction.
- No duplicate function: the delta reuses the existing `unknown` result and the existing `Unfinished`.
- Fewer lines: not without losing the distinction the owner asked for. The inner try in `_workspace_kind` is the smallest way to tell ENOENT apart from every other error, because `lexists`, `exists` and `is_symlink` all swallow errors.
- Two reads of the marker per decision remain: NIT-2, Beta R3 Q4, ALREADY RECORDED, outside the owner's R4 limit.

## What I tried and found right
The Q1 table. Beta's two R3 Q2 sequences (single and pair). The R2 flush cases (in the 77 and the 326). The model-pair workspace file (9).

## What I did not try
- `test_hash_fields_b7_b9_b10_b11`: **left to the lead**. It killed a job on 12-28 and the brief rules it out here.
- The other four changed test files (`test_b140_loop_staged_name`, `test_practice_loop_item54`, `test_retrain_swap`, and the policy change). They are outside the delta, and Beta ran them in R3.
- Crash durability after a failed flush. Beta: UNAVAILABLE.
- Real training, real Steps 3/5/6, GPUs, any real dataset, pointer, draw or ledger file: none were touched.
- Nothing here measures hit rate.

## Test-file path check (before running)
`grep` for `/home/michael`, `distributed_prng_analysis`, `expanduser` and `Path.home` in `tests/test_retrain_histories.py`, `tests/test_model_pair_workspace_s958a.py` and its fixture `tests/test_loop_real_mode.py` gave no hits. The relative file names in them are written under `tmp_path` (`monkeypatch.chdir(tmp_path)` at :31, :1236; `real(tmp_path…)` at `test_loop_real_mode.py:124`). They ran from a `git archive HEAD` tree in `/tmp/s987a_tree` with the package applied. No git folder was needed, and `gitenv16.sh` was not used.

## Memory
One test process at a time, all in the foreground. Peaks: 584 MB, 596 MB, 192 MB, 190 MB, 92 MB. Nothing was killed. No STOPPED-MEMORY.

## Logs (in this folder)
`log_retrain_histories_delta.txt`, `log_probe_1.txt`, `log_probe_2_with_proposed.txt`, `log_retrain_histories_full_with_proposed.txt`, `log_model_pair_workspace.txt`, `probe_s987a.py` (the probes as run; its imports point at the removed `/tmp/s987a_tree`).
