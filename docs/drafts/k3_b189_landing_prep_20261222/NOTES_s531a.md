# NOTES s531a: K3 digits + B189 landing prep (2026-12-22)

Base: 2ae040cc9d070ab981d22f1045c8b561102753df (worktree HEAD checked first; equal). Machine: Kamrui (`hostname`
prints `kamrui`). Inputs: `~/k3b189_inputs/`, `sha256sum -c SHA256SUMS_lead` 13 of 13 OK.

## Prior record

The searches, hits and labels are in `READY_K3_B189.md` "Prior record" (same commands; scope as CLAUDE.md asks).
Extra search for the to-do edit: `grep -n -E "B189|B19[0-9]|K3 digits|ASCII digit|\[0-9\]|cx-k3d|K3 GAP-2"
docs/TODO_CONSOLIDATED.md` and `grep -rn -E "_lineage_ok|cx-k3d|K3 digits|lineage digit|ASCII-digit|ASCII digits"
docs/TODO_CONSOLIDATED.md`: hits only rows 159, 438, 439, 441 (N7, B188, B189, B191). **No row for the K3 digits fix on
main**, so it is added as B198. B195 and B196 are not used. Rows B78, B192, C25, B143, B144, B193, B129, B133 untouched.
Not searched: the host, ser8 archives, the private repository, project files outside the repository.

## What was done

- Part 1.1: `git apply` of `package_cx_k3d.diff` (stage_release hunk at offset +22: `@@ -108` applied at 130; test file
  new), then `package_s485a_tests.diff` (new file, clean), then `package_cx_b189.diff` (offset 0; test file new). No conflict.
- Part 1.2: two lines removed from `tests/test_k3_lineage_ascii_digits_s485a.py` (the strict xfail on `test_a5_*`).
- Part 1.3: `tests/test_b189_attack_s529a.py` = `tests_s529a.py` with three lines changed (READY "What was built").
  The input file was read-only (mode 444); the copy was given `chmod u+w`, then 644, before the edit.
- Part 1.4, 1.5 and Part 2: see READY. The worktree index holds `git add -N` entries for the four new test files
  (used to make the diff); nothing was committed.

## Inputs that disagree with a ruling or with the tree

1. `READY_cx_b189.md` "READY": "Land this hunk third, after B193 and the K3 ASCII-digits package" (also RF:4266). RF:4312
   rules the pair lands first if ready before B193's third round ends, and B193 is refitted. RF:4312 is followed here.
2. RF:3693 tells K3's GAP-4 note to cite the VM101 copy `~/tfm_inbox/ser8_tmp_evidence_20261220/k3d_scratch/`. The brief
   says that copy was deleted in the owner's 12-21 clean-up; READY cites no path for it. (Not on this machine either:
   `ls -d` fails here; this is Kamrui, not VM101, so this does not prove the deletion.)
3. `READY_cx_k3d.md` cites `/tmp/k3d_scratch/` throughout, and `READY_cx_b189.md` cites `/tmp/b189_scratch/`. Neither
   path exists on this machine.
4. `READY_cx_b189.md` says 12 test files name `stage_release`; RF:4307 says 17. Both are right for their trees: 12 on
   92813f9 with B189's test, 17 on s529a's stack with B193. On this landing tree (no B193) it is 15.
5. Line numbers in the older inputs are from older bases: `ATTACK_s485a.md` gives `STREAM_ID_RE` at `:66`, `.match` at
   `:96`, `INTAKE_SOURCE_RE` at `pool_contract.py:593`/`:649`; row B189 on main said `:66`. On BASE they are
   `scripts/stage_release.py:87`, `:118` and `pool_contract.py:707`, `:763` (read this session). The new rows use BASE lines.
6. `tests_s529a.py`'s xfail reason says the gap is "not in row B189" and names no row; RF:4307 makes it B197. The reason
   now names B197 (the brief's ask).
7. The K3 digits row was ruled a "new row" on 12-20 (RF:3577) but was never written to the master list; RF:3708's list of
   rows to write names K3 GAP-2 (B189), not the digits row. Written now as B198.
8. The brief quotes an owner ruling that `test_a1_*` to `test_a4_*` ship; that line is not among the 17 lines of
   `RULINGS_k3b189.txt`, so it has no RF number here. RF:3639 and RF:4307 GAP-2 are the nearest lines.
9. The time of RF:4312's block is not in the inputs. Row B189 cites RF:4307 as 10:06 AM (from the brief) and RF:4312
   without a time.

## B193 refit after this lands (measured)

Applied `package_b193_final.diff` (44 hunks, 11 files) on a clone of BASE + `package_s531a.diff` code and tests
(`~/s531a_scratch/b193fit`), and on a clean BASE clone (`b193base`):
- `git apply --check -v` and `git apply`: rc 0 on both. **No hunk moves:** `git apply -v` reports no offset for any hunk
  on either tree. B193's `scripts/stage_release.py` hunks sit at `:47` and `:423` onward; this package changes two lines
  in place (`:118`, `:133`), with no line added or removed. B193 touches none of the four new test files.
- After B193, this package's two lines move down by 5 (B193 adds five docstring lines at `:50`): `.fullmatch` at `:123`,
  `[0-9]` at `:138`. `INTAKE_SOURCE_RE` moves to `pool_contract.py:731`, `.match` to `:787` (row B197 cites BASE lines).
- The resulting `scripts/stage_release.py` is `d10ecb44ef5bfd162e554f9063f5ee1c6465eb389e8e8431e313a8b76f11a8a2`,
  equal to s529a's stack (`ATTACK_s529a.md` "Line 3"); `pool_contract.py` equals the BASE+B193 one (`cmp`).
- B193's diff header `index 1df5180..826cf64` for `stage_release.py` will not match the landed blob (`8379afb9…`);
  plain `git apply` ignores it. A `--3way` apply would need the blob.
- What B193's landing papers must change: `run_b193_proof.sh` `BRIEF_BASE` (92813f9…) to the new main sha, and its
  BASE_ROOT guards; its group A gains the four test files this package adds (`grep -rl stage_release tests/` gives 18 on
  BASE + this package + B193); s485a's xfail line is already gone, so the refit drops that step. Its `todo_edit.diff` is
  not among my inputs: not measured. On NEW the rows below line 5 shift by 2 (the new "Brought current" line), and
  rows B197 and B198 sit after B194.
- `refit_b189_third.diff` is not needed: B189 lands here.

## Small slips

- One `git diff` comparison wrote a temporary file under `/tmp` (`/tmp/x_<pid>`), removed in the same command. It was
  outside the brief's write paths.
- The proof runner's refusals were not exercised (the brief says do not run it); `bash -n` only.

## Stopped on

Folder written: `package_s531a.diff`, `todo_edit.diff`, `READY_K3_B189.md`, `PROOF_LIST_K3_B189.md`,
`run_k3b189_proof.sh`, `landing_paths.txt`, this file, `SHA256SUMS`. Nothing committed, pushed or launched. No real
dataset, pointer, draw, ledger, receipt, grade, release-record or notices file opened. CPU only.
