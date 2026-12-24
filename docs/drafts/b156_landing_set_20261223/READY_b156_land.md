SET READY ON b11ce2f: yes

# READY: B156's landing set on `b11ce2f` (s662a, 2026-12-23)

## Prior record

**Searches run** at `b11ce2f`: `grep -rliE -- "<term>" S` for `B156`, `proof_lane` and `proof-lane`, with S = `docs/PROJECT_FILE_CATALOG.md
docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
(`TB_RULING_*` includes the requests); `grep -rln B156 docs`; and `grep -rnE '\bB20[234]\b|\bB21[0-9]\b' docs` for the row numbers.

| Found | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md`, row B156 | the item, OPEN on `b11ce2f` |
| `docs/exchange/from_beta/X-PROOF-ROUTINE_R1_BETA_REVIEW.md` | reruns in clean clones; not a review of this code |
| `docs/drafts/step5_b136_20261211/PROOF_REPORT_d2_20261215.md` | where the `data/` reset comes from |
| `docs/exchange/to_beta/X-B35-PIN-DEFAULT_R1_ALPHA_REVIEW_REQUEST_step2_pin_by_default.md:154-165` | proposes B203 and B204 for another item |

The checks, in this folder: `CHECK_s606a.md` (Claude check), `PREP_s615a.md` (landing prep, round 3), `SER8_LIST_NOTES.md` (the SER8 list).

| Item | Label |
|---|---|
| The package, limits A4 and A7, the serial-list and BOUNDARY questions | ALREADY RECORDED (`CHECK_s606a.md` section 4; `PREP_s615a.md`) |
| The red `test_ll_argv_behaviour` | ALREADY RECORDED as red on main (`PROOF_LIST_B156.md`, "Expected") |
| Row numbers B211 and B212 in place of B202 and B203 | NEW, from the brief |
| CHANGES A RULING | none |

**Not searched:** VM101, SER8, archives, the private repository, project files outside the repository, and the ruling file (git-ignored, not in
this worktree). Rulings are quoted from the inputs.

Base: b11ce2fe94b8600aea210cd11ca3e2908b751b8a (first command, `git rev-parse --short HEAD`, gave `b11ce2f`; main at launch, by the brief, is the same)
Proof folder: `/home/michael/tfm_proofs/b156-20261223` on SER8, from the SER8 list; not seen from here.
Scratch folder: `/home/michael/s662a_scratch/` on the Kamrui. Remove both at landing.
STOPPED-MEMORY: none.
Stopped on: nothing.

## The package

`package_b156_land.diff` is byte for byte the one from `PREP_s615a.md`. It adds seven files and changes none.
`git apply --check --whitespace=error` passes on `b11ce2f`. The seven files have the hashes given in `PREP_s615a.md`.

**What the notice writer's landing touched:** four new files (`utils/owner_notice.py` and three `tests/test_owner_notice*.py`) and documents.
None is a package file or a file on the proof list. The one shared file is `docs/TODO_CONSOLIDATED.md`.

**Does the new base add a test file to the proof list? No.** The selection search (`TODO_CONSOLIDATED|todo_landing_check|proof_lane` over `tests/`)
finds the same 14 files with the package: the 13 on the list, and s387a, which was left out for the reason given in `PROOF_LIST_B156.md`. The three new
notice tests name no changed path, and the core list did not change.

## The to-do edit (`todo_edit.diff`)

- Row B156 is DONE, "this commit". Its text now also says that Beta did not read the code.
- New rows **B211** (the serial list) and **B212** (the BOUNDARY scan question). Both numbers are used.
- Row B205 said "this commit" for the notice writer's landing. It now says `b11ce2f`, and so does the old "Brought current" line. A new line stands above it.
- Rows B149 and B150 already had their hash on this base.
- All four rows have four cells. Among the rows, only B156 says "this commit"; fill in its hash at the next landing.

`python3 scripts/todo_landing_check.py --base HEAD --include-untracked`, on a tree with the package, the edit and this folder. Whole output, exit 0:

```
NOTE C2 line 428: row says 'this commit': hash to fill in after landing
todo landing check: pass against base HEAD
```

## The tests, run here on `b11ce2f`

One file at a time, 4 GB limit, no swap, at least 19 GB available before each package file. The five package files ran through `b156_driver.py`,
the form used on SER8.

| File | `b11ce2f` as it is | With the package | Red names |
|---|---|---|---|
| `test_b156_proof_lane.py` | not there | 12 passed | none |
| `..._attack_s455a.py` | not there | 36 passed | none |
| `..._attack_s464a.py` | not there | 34 passed | none |
| `..._attack_s469a.py` | not there | 32 passed, 1 xfailed (T5) | none |
| `..._attack_s480a.py` | not there | 16 passed, 2 xfailed (A4, A7) | none |
| `test_registry_ll_register.py` | 1 failed, 8 passed | 1 failed, 8 passed | `test_ll_argv_behaviour`, both times |
| `test_todo_landing_check.py` | not run | 23 passed | none |
| `test_proof_select.py` | not run | 287 passed | none |
| `test_proof_select_measured.py` | not run | 34 passed | none |

The last four rows are extra: the proof's one red, and three suites that name the to-do list. They ran in this worktree because the registry file
needs git history. My first try of the registry file, in exported trees with no history, gave 9 failed both with and without the package. That
came from the trees and does not count.

## The proof on SER8

1. 26 files, NEW only, on `aafa0c0` plus the package: 25 exit 0, 1 red, no memory kills, highest peak 859 MB (`ser8_results.tsv`).
2. The red is `tests/test_registry_ll_register.py` (1 failed, 8 passed). The brief gives the same counts on `aafa0c0` without the package, and I got the same red on `b11ce2f` with and without it.
3. It ran one landing earlier than this base, with the older to-do text. The landing check and three to-do suites were repeated here on `b11ce2f`; the rest was not.

## Limits

1. **A4:** a `.pth` file that a suite writes into the interpreter runs in every later suite and can turn its failure into PASS.
2. **A7:** a child process that sets its own environment gets the other Git transports back.
3. **T5:** a suite can run content other than the committed package. Pinned as expected-failure in the s469a file.
4. **The A7 mark can hide a lost T7 fix inside its own file.** The s469a file catches that loss (`PREP_s615a.md`, "Limits" 1). The A4 test has the same shape.
5. **The serial list is not complete** (row B211), and the lock cannot stop an unlisted suite from writing to `/dev/shm/prng`.
6. On the Kamrui and SER8, a lane whose `origin` points at the main checkout is refused. The lane setup must drop or repoint it.
7. The earlier limits N2, N4, 10, 12, 13 and 14 are unchanged. Their text is in the cx-b156j READY, which was not in my inputs, so it is not repeated here.
8. The code was built by Codex and checked by Claude agents. Beta has not read it.
9. Nothing here measures hit rate.

## Landing

`landing_paths.txt` has 21 paths. `git check-ignore --no-index -v` prints nothing for them. None is in `GOVERNED_FILES`, on the hand-landed list, or
under `miner/` or `agent_manifests/`. The lead first puts the 21 files in `~/tfm_worktrees/b156-land-20261223/` on VM101 (the two diffs applied to
`b11ce2f`, plus this folder). The command was not run. The owner runs:

```
cd /home/michael/distributed_prng_analysis && python3 /home/michael/distributed_prng_analysis/scripts/owner_land.py --worktree b156-land-20261223 scripts/proof_lane.py scripts/proof_lane_policy.conf tests/test_b156_proof_lane.py tests/test_b156_proof_lane_attack_s455a.py tests/test_b156_proof_lane_attack_s464a.py tests/test_b156_proof_lane_attack_s469a.py tests/test_b156_proof_lane_attack_s480a.py docs/TODO_CONSOLIDATED.md docs/drafts/b156_landing_set_20261223/READY_b156_land.md docs/drafts/b156_landing_set_20261223/package_b156_land.diff docs/drafts/b156_landing_set_20261223/todo_edit.diff docs/drafts/b156_landing_set_20261223/landing_paths.txt docs/drafts/b156_landing_set_20261223/CHECK_s606a.md docs/drafts/b156_landing_set_20261223/PREP_s615a.md docs/drafts/b156_landing_set_20261223/PROOF_LIST_B156.md docs/drafts/b156_landing_set_20261223/PROOF_LIST_B156_ser8.txt docs/drafts/b156_landing_set_20261223/PROOF_HEAVY_B156_ser8.txt docs/drafts/b156_landing_set_20261223/b156_driver.py docs/drafts/b156_landing_set_20261223/SER8_LIST_NOTES.md docs/drafts/b156_landing_set_20261223/ser8_results.tsv docs/drafts/b156_landing_set_20261223/SHA256SUMS -m "B156: the proof-lane runner scripts/proof_lane.py with its policy, its test file and the four review files; limits A4 and A7 pinned as strict expected-failure; new rows B211 and B212; row B205 gets its landing hash"
```

## For the lead

1. **`tests/test_step23_auto_proof.py` is on the proof list for VM101 only.** It is not among the 26 SER8 files, and my inputs hold no result for it. Run it on VM101 before the landing, or point to the run.
2. Two names in this folder differ from the inputs: `PREP_s615a.md` was `prep/READY_B156_land.md`, and `SER8_LIST_NOTES.md` was `ser8/READY_B156.md`. Their bytes are unchanged, so they still speak of rows B202 and B203. The to-do list has the right numbers.
3. The Kamrui proof runner (`run_b156_proof_kr.sh`) is not in this set. It accepts only `eb11b1b`, and the proof did not use it.
