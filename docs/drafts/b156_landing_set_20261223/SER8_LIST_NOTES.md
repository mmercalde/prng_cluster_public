## Prior record

- `git grep -n -iE 's586a|s607a|no_py_under_data|B156|s615a|s606a|B166' -- docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` exited 0 with 25 matches. The search included ruling requests. The matching lines are in `/tmp/plist_scratch/build.MRhVMxIZ/prior.txt`.
- ALREADY RECORDED. `docs/TODO_CONSOLIDATED.md:424` records the B156 proof-lane work. `b156/check/CHECK_s606a.md`, “Open points” and “Proof list and runner,” records the check before round 3. `b156/prep_r3/READY_B156_land.md`, “The two marks,” “Test counts” and “To-do rows,” records the round 3 package and proof forms. Input paths are relative to `/tmp/tfm_plist_inputs`.
- ALREADY RECORDED. B166 landed in `docs/TODO_CONSOLIDATED.md:5,434` and `docs/drafts/d4_landing_prep_20261222/READY_D4.md`, “What the owner lands by hand.” The proof selection and SER8 memory rules are in `CLAUDE.md:212–218,370–373`. The runner format and prerequisites are in `runner/READY_prun2.md`, “Run form,” and `model/READY_b121_land.md`, “Proof.”
- NEW. The refit check, file selection and parser counts below are for this base. The search stayed inside the clone and lead bundle. Live host files, archives, the private repository and other project files were outside scope.

Base: aafa0c09e7b9eacc56762ff55225ef9f1540bbb7

`git rev-parse --short HEAD` was first and exited 0 with `aafa0c0`. `cd /tmp/tfm_plist_inputs && sha256sum -c SHA256SUMS_lead` exited 0 with 27 OK.

Proof folder: `/home/michael/tfm_proofs/b156-20261223`. Scratch folder: `/tmp/plist_scratch/build.MRhVMxIZ` (called `S` below). The scratch trees came from `git archive HEAD | tar -x -C <folder>`. The live proof and scratch folders are for the lead's byte-check and removal at landing under `CLAUDE.md:379–383`.

## Package on this base

From the B156 scratch tree, `git apply --check -v /tmp/tfm_plist_inputs/b156/prep_r3/package_b156_land.diff` exited 0 and checked seven files. `git apply` of the same patch exited 0 there.

`git apply --numstat` listed seven package paths. `git diff --name-only eb11b1b aafa0c0` listed 48 B166 paths. The sorted intersection with `comm -12` exited 0 and returned **zero package paths**. B166 did change `docs/TODO_CONSOLIDATED.md`, the eighth landing path, which is edited by hand (`b156/prep_r3/landing_paths.txt:8`).

## Proof selection

- `rg -l 'proof_lane|TODO_CONSOLIDATED' "$S/B156/tests" -g '*.py'` exited 0 with 13 paths in the patched archive. These are the five packaged suites and eight tests naming the manual to-do edit. Together with the 14 core entries (`docs/PROOF_CORE_LIST.md:14–27`), that is the same **27 files** as the round 3 input. The old exclusion of the s387a attack still applies. It names only the unchanged landing checker (`b156/prep_r3/PROOF_LIST_B156.md`, “Left out”).
- `b156_driver.py` carries over the input's unittest form for the shipped suite and pytest for the four review suites (`run_b156_proof_kr.sh:125–148,186–190`). Each list row names its test as an argument to the driver. The driver remaps scratch into the job's private `TMPDIR`. All five are marked heavy, so the proof-lane review jobs run apart from each other and other jobs marked heavy. Training and shared-state marks come from the B121 model. The landing checker is first and marked heavy with the known clone writers, including `test_walk_forward_gate_core.py:7`.
- **VM101 only.** `tests/test_step23_auto_proof.py` (pytest, B156 input row 14). `tests/test_discovery_boundary.py` is also VM101 only under the brief and is outside this package's selected proof.

Parser result: **26 jobs for 26 SER8 files**, including 12 heavy jobs for 12 heavy files and 14 light jobs. Zero missing paths, zero unmatched heavy entries, exit 0. The driver passed `ast.parse` with exit 0, without importing it.

The check ran as `bash "$S/read-lists.sh" LIST HEAVY "$S/B156" docs/drafts/ser8_proof_lists_20261223/B156/b156_driver.py`. It used the input `run2.sh:71–150` list reader verbatim with the refusal handler and separate path and count checks. It ended before scope, lock and job setup. There are no unconfirmed forms to mark NOT CHECKED.

## Before the SER8 start

- Have a fresh full-history git clone with no remotes at `/home/michael/tfm_proofs/b156-20261223/NEW_0`. Its local proof commit goes directly on the base above and contains the package, the manual to-do edits and these draft files. Start with clean `data/` and an absent `/home/michael/tfm_proofs/b156-20261223/OUT`. The model specifies regular dataset copies. The B167 proof list, lines 83–84, names `daily3*.json` and `schemas/field_mappings.json` at the clone root.
- Refit the five edits by heading and row name. Use the current B156 row and recheck the proposed B202–B203 numbers. Settle row numbering with the other landing. Check inherited “this commit” markers, including B166 at `docs/TODO_CONSOLIDATED.md:434`, against `scripts/todo_landing_check.py:170–181`.
- Install the matching second-round `run2.sh`, `capjob.sh` and `stop_proof.sh` together under `/home/michael/tfm_proofs/`. The first two are in the lead bundle. Supply the stop helper separately. Put executable `ssh`, `scp` and `rsync` refusal stubs in `/home/michael/tfm_proofs/b156-20261223/shim/`. Use the SER8 torch venv and a working user systemd scope. Check and state available memory and make sure the previous proof and its stop command have finished.
- The cap is 6 GB per job with at most two jobs and at most one heavy job. At cap 6, the runner waits for 12 GB available before the first job and 18 GB before the second (`run2.sh:312–325`). Read `RUN2_DONE` in `run2.out` and per-job results in `OUT/results.tsv`. Compare reds with the base cache for `aafa0c0` (`CLAUDE.md:374–377`).

```sh
R=/home/michael/tfm_proofs/b156-20261223; L="$R/NEW_0/docs/drafts/ser8_proof_lists_20261223/B156"; . /home/michael/venvs/torch/bin/activate && unset PYTEST_ADDOPTS PYTHONPATH && mkdir -p "$R/st/u3" && PATH="$R/shim:$PATH" nohup /home/michael/tfm_proofs/run2.sh "$L/PROOF_LIST_B156_ser8.txt" "$L/PROOF_HEAVY_B156_ser8.txt" "$R/NEW_0" "$R/OUT" 6 > "$R/run2.out" 2>&1 < /dev/null &
```

## NOT CHECKED

Suite collection and execution, training, elapsed time, peak memory, live scope and stop behavior, the proof commit with its manual edits, and the data copies were outside this check. No jobs started. Nothing here measures hit rate.

## READY

The patch against the starting commit is `/tmp/plist_scratch/build.MRhVMxIZ/ser8_proof_lists.patch`. It covers the output folder. The parent `SHA256SUMS` records this report's hash and every other payload file's hash.

```text
685e29dde6afb56cba2bd57a1399f9e3bd98878b0b64c91a50e39029811044e4  PROOF_HEAVY_B156_ser8.txt
80359ec171b3ea075eff388eb3b4c66b9724d98da9d220346dc350e5f6cbbda6  PROOF_LIST_B156_ser8.txt
e1cacd755af417491b319fe8c92602bedc34bca5d04faa88d89b6fc2fc3fb1b3  b156_driver.py
```
