# The comparison on the frozen package, 2026-12-26

Package `5b25971d9c4d` with `console_limitation.diff` `bc16d58fb3e6` over `72128a7` against `72128a7` alone. Kamrui, processor only, made-up draws, one kind after the other, two new empty folders. All outputs are kept, 1,286 files (`kindsF/`) and 180 files (`kindsF2/`) under SHA256SUMS, both compared after the copy. Exit code 0 in both; the safety check refused nothing.

- `kindsF/`: eight kinds and the lost marker, 11:05:38 to 11:07:30 PM.
- `kindsF2/`: clone_none, 11:08:48 to 11:09:04 PM (advisor's order of 11:06 PM).

| Kind of folder | Files | Different |
|---|---|---|
| none, clone_none, old_practice, real, clone_old, clone_real | 74 each | 0 each |
| unreadable, list, clone_unreadable (a damaged marker) | 74 each | 48 each, the same 48 names and causes as in the run of 8:46 PM |
| lost: an aligned practice without its marker, its model's record names the rule | exits read, not compared | main goes on in every step; the package refuses, see below |

"0 different" means: 27 files byte for byte, 47 equal but for clock, speed, memory and random ids; the masked fields are listed in RUN.out.

## The 48, each by its cause
| Cause | Files | Number |
|---|---|---|
| Step 3's job maker refuses, without and with the Step 2 settings: "cannot be read ... No job was generated" | s3_jobs and s3_on_jobs, .stderr and .stdout | 4 |
| so its job files are not there | scoring_jobs.json, scoring_jobs_on.json, scoring_chunks/chunk_0000.json, chunk_0001.json | 4 |
| so the worker behind the second one does not run | s3_on_worker.stderr, .stdout, res_on.json | 3 |
| Step 5 refuses, record on and off: "no model is made from them" | s5_on and s5_off, .stderr and .stdout | 4 |
| so its records are not there | s5_on and s5_off, _sidecar.json and _matrix.npz | 4 |
| Step 6 refuses in all six calls: "STEP 6 REFUSED ... cannot be read" | s6_on_strict_off, s6_on_strict_on, s6_off_strict_off, s6_off_strict_on, s6_intersection, s6_wrong_target, .stderr | 6 |
| so nothing is predicted or sealed | four .ledger.jsonl, five .prediction.json | 9 |
| The harness finds no model, because Step 5 made none | harness and harness_per_skip, .stderr and .stdout | 4 |
| so there are no votes | votes and votes_skip: pools.jsonl, run_record.json, vote_diagnostics.jsonl | 6 |
| The attribution finds no seal, because Step 6 made none | inside.stderr, inside.stdout, attribution.json | 3 |
| The list of exit codes holds all of this | exits.txt | 1 |
| **Sum** | | **48** |


## The lost marker

| Step | main | the package |
|---|---|---|
| Step 3's job maker, two calls | exit 0 | exit 1, no job file: "the marker is lost or changed. No job was generated" |
| Step 5, record on and off | exit 0 | exit 2: "no model is made from them" |
| Step 6, six calls | exit 0 (the wrong target 5) | exit 1, no pool, no ledger line |
| The voting program, two calls | exit 0 | exit 1, because Step 5 had made no model |
| The attribution | exit 0 | exit 1, because Step 6 had made no seal |

**What this does not show:** that the voting program and the attribution refuse by themselves; here they stop one step earlier. For the voting program that is shown by the third round's own seven cases (s917a) and by the third read (s918a, `logs/roads2.log`).
**To know:** the Step 3 worker, started by hand on rows without a place, does not ask for the marker; its six outputs are equal in all kinds.

**CORRECTION, 2026-12-26, after Beta's finding A (11:34 PM). The sentence above on the voting program and the attribution is wrong or says too much; it is left readable.** `damaged_marker.py` (s915a) tries the job maker, Step 5 and the loop's own reader, not the voting program and not the attribution. The voting program's refusal is shown for rows WITHOUT a place only (s917a, `_four_programs`; s918a). With whole places and a model record that names the rule both go on, whatever the marker says (`utils/sequence_alignment.py:214`). For the attribution nothing was tried.
