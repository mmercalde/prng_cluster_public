**BREAK 0 · GAP 1 · NIT 2. The package can go on, with the one-line correction G1 (`proposed_s985a.diff`, tried).**

# ATTACK s985a: items 52 + 53 ON, the last correction (Beta R2 Q3), delta s984a

Base: `dd0ad96d` (checked first: `git rev-parse --short=7 HEAD` = `dd0ad96`). The package `package_s984a.diff` was made on
`560bf5b`. Between that commit and `dd0ad96` only four exchange documents changed, and `git apply --check` was clean.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s985a_inputs` gave rc 0 and printed nothing, so every file matches.
Proof and scratch folders: `/tmp/s985a_trees.Egul`, holding the trees `new`, `pkgclean`, `plant1`, `plant2` and `fix`,
plus probe, logs and basetemp. It was removed at the end by its full name. My worktree holds the applied package
(unstaged) and this folder.

## Prior record

Searches run, from the worktree root (dd0ad96 plus the package):

    for p in "s985a" "s984a" "STREAM_SETTINGS_UNREADABLE" "_look(" "X-M1-SEAL-ON" "samefile"; do
      grep -rlF "$p" docs/PROJECT_FILE_CATALOG.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md \
        docs/exchange docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md; done
    grep -nE "item 5[23]|items 52" docs/TODO_CONSOLIDATED.md
    grep -n "samefile" <the three exchange hits>; grep -n "SEAL-ON" docs/exchange/DEFERRED.md

Found:
- `docs/TODO_CONSOLIDATED.md:889`: items 52 and 53 were released for building and are off by default (owner 2026-12-27, 2:16 PM).
- `docs/exchange/from_beta/X-M1-SEAL-ON_R2_BETA_REVIEW.md` Q3 (lines 43-57) is the subject of this read. Its "Separate root"
  paragraph confirms `ATTACK_s969a.md:89-96` N2.
- `docs/exchange/DEFERRED.md:87-88`: SEAL-ON R1 Q2 (the linked `configs`) and R2 Q1 (a marker moved between look and
  open) are deferred as theoretical.
- `docs/exchange/from_beta/X-M1-SEAL-ON_R1_BETA_REVIEW.md:37-42`: a lookup inside `samefile` in `chapter_13_diagnostics`.
  That is a different place.
- No hit for `s984a`, `s985a` or `_look(` in the tracked documents.

Labels:
- Q3 four rows, each look failed once: **ALREADY RECORDED** (Beta R2 Q3). Checked here; closed.
- G1, a source truly gone at the look gets the two files written at its name: **NEW**. It comes from s984a's stated
  deviation (READY point 1, limit 4), which READY names but whose effect it does not show.
- An EIO on the final name's lookup inside `resolve()` is harmless (the next `_look` catches a link): **NEW**, a
  reading only. The parent-folder case stays **ALREADY RECORDED** (N2, s969a; Beta R2).
- N1 (test coverage) and N2 (`_look` near-duplicate): **NEW**, minor.
- Nothing here **CHANGES A RULING**.

Not searched: the host, the ser8 archives, the private repository, project files outside the repository, and
`docs/drafts/` beyond this folder.

## Answers

**1. Is Beta's Q3 closed?** Yes, through the whole `create --real`, at every look made now. It is shown by a run.
- Probe `test_probe_s985a.py` (in this folder) uses the stand-ins Beta named: `test_loop_real_mode.Real`, its git and
  offline stand-ins, and `World.write` for the config. The binding's root is set to the source checkout. The clone
  stand-in carries the intact files, as a clean checkout would.
- One EIO is raised once, only inside `stream_settings`, at each place a look is made now:
  - `lstat(src)` (the `_look`);
  - `stat(root)` and `stat(src)` (the two looks `samefile` makes, the second one included);
  - `lstat` of the schedule and of the policy;
  - the read behind a good look (`Path.read_bytes` of either file).
- This was done for each of Beta's rows: intact files (rows 1-2), policy missing (row 3) and policy one newline
  more (row 4).
- Every case gave exit 2 with `STREAM_SETTINGS_UNREADABLE`, the source tree unchanged by its sums, and no workspace.
  The healthy retry then gave exit 0, and the marker's `stream_settings` was right: the true sums, with None only
  for the truly missing policy.
- The separate-folder layout is covered too: `lstat(src)`, `stat(src)`, the `_look` of each final name, and the
  read of the schedule and of the policy. Each refuses, and the retry is right.
- Result on the package: 28 passed, 1 skipped (`logs/probe_new_r2.log`). The skip is "read the missing policy",
  where there is no file to read.
- On the package without the delta (`pkgclean`): 13 red (`logs/probe_pkgclean.log`). These are Beta's rows plus the
  separate `_look` rows.
- Two planted faults were run against the probe:
  - `_look` catching every `OSError`: 13 red (`logs/probe_plant1.log`).
  - the `src` guard put back to `lexists`: 5 red, the four folder rows plus G1 (`logs/probe_plant2.log`).
- Read finding, shown by a run: in the separate layout, the **first** `lstat` of a final name is made inside
  non-strict `Path.resolve()` and is swallowed there. The next `_look` is healthy, so the result is right (exit 0,
  right record). If the name really were a link, `_look` would see `S_ISLNK` and refuse. The final name is therefore
  safe. Only the parent `configs` link (N2) stays as recorded.

**2. The deviation.** Yes, there is one road. See G1 below. With a source that has been *replaced* there is none:
the same name gives `samefile` True, so nothing is written. A source that vanishes between `_look` and `samefile`
makes `samefile` raise, which refuses.

**3. Does a healthy create do the same as before?** Yes. It was shown by a run.
- `test_healthy_summary` ran in both trees under the same temporary path, in both layouts: the stream is the source,
  and a folder of its own with both files supplied.
- Byte-identical between the trees: the stream folder's files, including both settings files, the source tree, every
  workspace file except the marker, and the marker's `stream_settings`.
- The differences are only the marker's `created_utc` and `root_inode`, and `predictions/release_record.jsonl`. The
  release record is written by the fixture's `first_release` before `create`, not by `create`. See
  `healthy/*.json` and the diff in my work log.
- Recovery:
  - `test_a_create_that_fails_behind_the_copy_leaves_whole_files_and_a_second_create_goes_on` and
    `test_a_second_name_left_by_a_cut_write_does_not_stop_the_next_create` pass (s950a file, 20/20,
    `logs/s950a_new.log`).
  - `test_loop_real_mode.py`: 83 passed (`logs/loop_real_mode_new.log`).

**4. A temporary limitation, a duplicate function or an unnecessary performance restriction?**
- No limitation and no new gate or wait. The cost is one `lstat` more per create.
- `_look` is a near-duplicate of `scripts/outcome_known_setup.py:46-50 _stat`, which has the same rule
  (`lstat`, None only for `FileNotFoundError`), and is close to `utils/owner_notice.py:1177 _lstat_or_none`.
- `chapter_13_diagnostics.look_up` (:97) is **not** a fit. It uses `stat`, which follows links, so it would lose the
  link check, and it treats `NotADirectoryError` as absence.
- Reusing `_stat` would import one script into another for four lines. See N2; I would leave it.

## Findings

### G1 (GAP): a source truly gone at the look gets both settings files written at its name
- **Place:** `scripts/make_loop_workspace.py:242`, with the writer at :374-379.
- **Inputs:** `create --real` where the stream's root is the source checkout (`root == src`, both realpaths). The
  source is moved or removed after the clone (:312) and before `stream_settings` (:372).
- **What happens:**
  - `_look(src)` gives None, so `same` is False and the separate-folder branch runs.
  - `resolve()` and `_look` of each final name find nothing, and `open` raises `FileNotFoundError`, so both files go
    on the copy list.
  - The writer runs `os.makedirs` on `<src>/configs` and writes `configs/scraper_6p2.json` and
    `watcher_policies.json` at the vanished source's path.
  - With real git, `create` then fails at `rev-parse` in `src` (:383, `subprocess` with a missing cwd), and the files
    stay, as the comment at :374 says.
  - With the stand-in (which answers rev-parse), `create` returns 0 and the marker records the clone's sums for files
    in a folder that is not the source.
- **Shown by:** `test_q2_source_gone_at_the_look`, which renames the source away just before `stream_settings`:
  `written_at_source_path: ['configs', 'configs/scraper_6p2.json', 'watcher_policies.json']`
  (`logs/q2_source_gone_package.json`). With the bare `samefile` Beta asked for, this is a `STREAM_SETTINGS_UNREADABLE`
  refusal instead. It is the exact road question 2 asks about.
- **How likely:** rare. The window is a few steps long. Nothing in TFM moves a source checkout during `create`, and
  only the moving stand-in of `tests/test_loop_entry_real.py:61-64` does. There, the root is a separate folder
  (`World.root`), not the source.
- **Smallest correction, tried** (`proposed_s985a.diff`, 1 line):
  `same = _look(src) is not None and os.path.samefile(root, src) or root == src`
  - Every look stays where it is, so the package's own four rows still reach their fault.
  - When the names are equal, a vanished source counts as "the source", which is never written.
  - The moving stand-in is unaffected, because its root is a different name.
  - Results with it: probe 29 passed, 1 skipped, and nothing is written at the vanished path
    (`logs/probe_fix.log`, `logs/q2_source_gone_fix.json`). s950a file 20/20 (`logs/s950a_fix.log`).
    `test_loop_real_mode.py` 83/83 (`logs/loop_real_mode_fix.log`).
  - `test_loop_entry_real.py` was **not** run with it: it starts `watcher_agent.py --loop` as a child. It is left to
    the lead, and by reading it is unaffected.

### N1 (NIT): the package's new test covers only the `lstat` of the folder and of the two files, through `stream_settings` alone
`tests/test_create_real_stream_settings_s950a.py` (delta lines 190-233). `_one_eio` fails the *first* `lstat` or `stat`
of the path, so it never reaches:
- the second look in `samefile`;
- the read behind a good look;
- the separate layout;
- the whole `create --real`.

The code is right on all of them (answer 1). If the lead wants this kept, the probe's two parametrized tests could
be added; I changed nothing.

### N2 (NIT): `_look` repeats `scripts/outcome_known_setup.py:46-50 _stat`
The rule is the same. Leave it: an import across scripts costs more than four lines.

## What I did not try
- `test_loop_entry_real.py`: it starts `watcher_agent.py --loop` as a child. It is left to the lead.
- `test_hash_fields_b7_b9_b10_b11`: not run here (it killed a job on 12-28), so it is left to the lead.
- The forbidden list was not touched.
- A bind mount of the source as the stream root, with the source moved away: theoretical, not tried.
- N2 / Beta's separate-root `configs` link with an EIO inside `resolve()` (already recorded): not worked on.
- Nothing here measures hit rate.

## Runs
- Every run was in the foreground, one test file at a time, in `git archive HEAD` trees with the package laid on, under
  `/tmp/s985a_trees.Egul`. None needed a git checkout, so `gitenv16.sh` was not used.
- Each command started with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`, with the
  torch python first in PATH, `TMPDIR` and `--basetemp` inside the tree folder.
- The highest peak RSS was 509 MB (`test_loop_real_mode`). Nothing was killed.
- Grep before running: `test_create_real_stream_settings_s950a.py`, `test_loop_real_mode.py` and `test_stage_release_u3.py`
  (used for import) have no `/home/michael/distributed_prng_analysis`. Their dataset, pointer and ledger names are all
  made-up files under the test's `tmp_path`.
- `REPO` in those tests is the archive tree itself, not main.

| Run | Tree | Result | Log |
|---|---|---|---|
| s950a file | package | 20 passed | logs/s950a_new.log |
| probe (first form, two blind spots in the probe itself, fixed) | package | 8 failed (probe faults plus G1) | logs/probe_new.log |
| probe | package | 28 passed, 1 skipped, 1 failed (G1) | logs/probe_new_r2.log |
| probe | package without delta | 13 failed | logs/probe_pkgclean.log |
| probe | planted fault 1 (`except OSError`) | 13 failed | logs/probe_plant1.log |
| probe | planted fault 2 (`lexists` guard) | 5 failed | logs/probe_plant2.log |
| healthy summary, same temporary path | package / without delta | 2 passed each, same bytes apart from time and inode | logs/healthy_*.log, healthy/ |
| test_loop_real_mode.py | package / G1 fix | 83 passed / 83 passed | logs/loop_real_mode_*.log |
| probe / s950a file | G1 fix | 29 passed, 1 skipped / 20 passed | logs/probe_fix.log, logs/s950a_fix.log |

The two blind spots in the probe's first form were these. Python 3.10's `Path.open` goes through `_accessor`, not
`io.open`. And in the separate layout, the first `lstat` of a final name is the one inside `resolve()`. Both were
fixed in the probe, not in the package.

## Work log
- 06:4x The package was laid on the worktree. I read the delta, READY, Beta Q3 and `cmd_create` :296-414.
- The first reading suggested G1; the run confirmed it.
- The healthy comparison under different basetemps differed only by the temporary path inside `configs/real_stream.json`.
  Under the same path it differed only as stated in answer 3.

## SHA256SUMS
See `SHA256SUMS` in this folder.
