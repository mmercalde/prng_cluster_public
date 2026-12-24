## Prior record

**Searches run** by s679a on `d1ec02e` (r3):
- `git grep -nE 'b109_loopback|attack_s467a|STEP2_PIN_|B35' -- docs/<name>`: `PROJECT_FILE_CATALOG.md`, `TB_RULING_*` (this pattern also covers `TB_RULING_REQUEST_*`), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`,
  `BACKLOG.md`, `LEADS.md`: 0 lines each; `TODO_CONSOLIDATED.md`: 6; `docs/exchange/`: 40. I counted these hits and did not read them one by one. s674a read the ones on these tests.
- `grep -rnE 'watcher_b109_loopback|attack_s467a'` over `.py`, `.sh`, `.json` and `.md` files, without `drafts` and `exchange`.
- `git diff --stat b11ce2f HEAD`. Read whole: `CAUSE_s674a.md` and r2's READY, CHANGES, HAND_LANDING, proof list and runner.

| r3 item | Label |
|---|---|
| The cause of the reds in the three files, and the two test edits | ALREADY RECORDED (`CAUSE_s674a.md`, 2026-12-23) |
| Correcting the tests inside the package | ALREADY RECORDED (advisor ruling 2026-12-23 2:53 PM, point 3, as the brief quotes it) |
| WATCHER refuses Step 2 without a routed pin, and fails it without a new pin | ALREADY RECORDED (owner 2026-12-22 3:12 PM, answers 4 and 6, as `CAUSE_s674a.md` cites them) |
| `tests/test_watcher_b109_loopback.py` was already on r2's proof list (row 62) and in its runner | NEW |
| r2's to-do edit still applies on `d1ec02e`, but names the r2 folder twice | NEW |

CHANGES A RULING: none. **Not searched by s679a:** VM101, SER8, the rigs, the private repository, `logs/` (owner rulings), project files outside the repository. **The earlier agents' record follows.**

**Searches run** by s652a on `6a0613e`: `grep -nE` for `B35`, `B34`, `B20[2-9]`, `B210` and `this commit` in `docs/TODO_CONSOLIDATED.md`; `grep -rn` for `B20[5-9]`, `B210` and `B202` over
`docs/*.md` at all depths; `grep -rl` for `git push public` and `hand-land` over `docs/` (hand landing form); the proof lists, runners and records in `docs/drafts/` of B143, B149/B150, B166
and B183. For `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md` I rely on
s643a's searches at `aafa0c0` (`REVIEW_READ_s643a.md`); from there to `6a0613e` only six files under `docs/exchange/` changed.
**By s657a on `b11ce2f`:** `git diff 6a0613e HEAD`; `grep` for B34, B35, B166, B202 to B210 and "this commit" in `docs/TODO_CONSOLIDATED.md`; `grep` for B35's paths over the `.py` and
`.sh` files outside `docs/`, `logs/` and `data/`, and in the notice writer's four new files. The other documents were not searched again.

**Documents that decide or record this:**
- Rows B35 and B34 (`docs/TODO_CONSOLIDATED.md:304`, `:303` on the base). B202 to B204 and B210 had no row on the base.
- The R1 pair: `docs/exchange/to_beta/X-B35-PIN-DEFAULT_R1_ALPHA_REVIEW_REQUEST_step2_pin_by_default.md` and `docs/exchange/from_beta/X-B35-PIN-DEFAULT_R1_BETA_REVIEW.md`.
- Advisor ruling 2026-12-23 12:03 PM under the owner's delegation (quoted in the brief): land as is with the limit sentence; the fix is its own row, B210.
- The owner's rulings of 2026-12-22 on the six points, N1, explicit off and the 13 tests, as the request quotes them. I did not open `logs/`.

| Item | Label |
|---|---|
| The package, its nine files | ALREADY RECORDED (the R1 pair) |
| The limit sentences | ALREADY RECORDED (s643a's read of the review); placed here |
| Three test files missing from the proof list | ALREADY RECORDED (request `:233-235`); added here |
| Row B210 | ALREADY RECORDED (ruling 12:03 PM); the row is NEW |
| A `|` in the drafted B34 note that broke the table | NEW, corrected |
| Row B202's landing sentence said most files land through the script | NEW, corrected (in r2's to-do edit) |
| The B202 text cites record folders that are not on main | NEW (For the lead 1) |

CHANGES A RULING: none. **Not searched:** VM101, SER8, the rigs, the private repository, the ruling files, project files outside the repository.

Base: d1ec02ecf90452ad57f00c345e705af469f375f8 (worktree HEAD checked first, equal to the brief).
base d1ec02ecf90452ad57f00c345e705af469f375f8, main d1ec02ecf90452ad57f00c345e705af469f375f8 (the worktree's base; main was not looked at again).
STOPPED-MEMORY: none.
Proof folder: none, the landing proof was not run on r3. Scratch folders: r3 none (`~/s679a_scratch/` is removed); earlier rounds `~/s674a_scratch/`, `~/s657a_scratch/` and `~/s652a_scratch/` on the Kamrui.

## B35 landing set r3: WATCHER runs Step 2 with its input pinned by default

**r3 is r2 plus corrections in two older test files. No file that is not a test changed, and none needed to.** The nine files Beta reviewed have the same hashes as in r2.
An attacker needs only `DELTA_FOR_ATTACK.md`. Not ready to land yet: the attack re-read, the lead's to-do edit and the proof come first. Nothing here measures hit rate.

Outside the parts marked r3, "I" is s652a unless another agent is named. s679a wrote none of B35 and none of the two edits (s674a drafted them).

## What r3 changes in the package

| Test file | Lines after the package | Change | Reason |
|---|---|---|---|
| `tests/test_attack_s467a_b143_b144.py` | `:238` | the comparison takes B35's registered lines out first (`T._b35_undo`) | the test wants the live WATCHER, less the B143/B144 lines, to equal the file at `53e19fc` byte for byte. B35 adds 26 lines to WATCHER |
| `tests/test_watcher_b109_loopback.py` | `:68-69` | the rig copies the real Step 2 launcher into its folder | WATCHER reads the launcher before Step 2 to see that it takes the pin flag (`agents/watcher_agent.py:3143`). The rig's folder had none, so Step 2 was refused |
| the same | `:119-122` | the Step 2 stub writes a valid config and pin, new each time | after Step 2 WATCHER checks for a matching, rewritten pin (`agents/watcher_agent.py:3180-3186`). The old stub wrote a config without one |
| the same | `:29`, `:36-38` | one import, and the eleven settings the stub writes | needed by `:119-122` |

Both WATCHER checks are ruled behaviour, so the tests change and the code does not. `tests/test_b136_step5_all_families_failed.py` uses the same rig and is cleared without an edit of its own.

## The three files, measured on r3

Trees are `git archive HEAD`, one plain and one with the r3 package. One file at a time, inside this job's 4 GB limit with no swap. `GIT_DIR` pointed at the worktree's git folder for the s467a and B136 files.

| File | Plain: passed / failed | r3: passed / failed | r2, for comparison |
|---|---|---|---|
| `tests/test_attack_s467a_b143_b144.py` | 26 / 0 | 26 / 0 | 25 / 1 (s674a) |
| `tests/test_b136_step5_all_families_failed.py` | 210 / 0 | 210 / 0 | 204 / 6 (the lead's proof, quoted by s674a) |
| `tests/test_watcher_b109_loopback.py` | 219 / 0 | 219 / 0 | 159 / 60 (s674a and the proof) |

Logs: `log_r3_*.txt`. **My first runs did not count:** my runner had not made the pytest folder, so both trees gave the same set-up errors ("No such file or directory"). I made the folder and ran all six again.

**The s467a comparison is still strict** (`log_r3_probe_strict.txt`): in memory, I added an unmarked line, added an extra line with the B35 mark, and removed, altered and doubled one B35 line. Each of the five makes the test red; the live file passes.

**Not run on r3:** the other 88 files on the proof list, including the package's own three. Their files are the same as in r2.

## The package

`package_b35_land.diff` (sha256 `5761d73470317c4a3311153bca9168f663f149d87f35c83125baf3bdf3bb23f7`) is r2's diff, byte for byte, with the two test corrections added at the end (`delta_r2_to_r3.diff`).
`git apply --check` on a `git archive` tree of `d1ec02e`: rc 0. All nine files of r2 have the hashes in the request's table, the ones Beta reviewed:

| File | sha256 with the package |
|---|---|
| `agents/watcher_step2_pin.py` | `256d39ca4f4cec1bb390359398c22a01cfc7799f5adca4b7c296e837525aa099` |
| `agents/watcher_applied_record.py` | `847e062f2114c8a3e405e65669a2d5e7cde45149f0db6574a68768c2aef7b5fe` |
| `agents/watcher_applied_types.py` | `cd4939475ee380a3d1de98e499b12807214a73407babf8ea61f8f391c6e88517` |
| `run_scorer_meta_optimizer.sh` | `f4dacc8204a9b705d4ab7969031bab48561ef850829cb6bae1397a4ed172e30d` |
| `agent_manifests/scorer_meta.json` | `c7ec23a03a9448be76d537b1917a67ed3fef1bc2dec1aade679b75410d43ef5e` |
| `agents/watcher_agent.py` | `fa4e92573137b0e2174efe738562457cca27b9a2e9f2bc1a245dfdd52e2edcbf` |
| `tests/test_why_report_flags.py` | `d279eec124914fdcb6021178f1d0846a3f196660591a3d237231da459e0ba27f` |
| `tests/test_b35_step2_pin_default.py` | `79da2f31816679dc125f8a1a9eee56a06aac4d30d9ff89d27ae6abda64a52fb4` |
| `tests/test_b35_attack_s566a.py` | `ecd0a3324b5e363e268862f802410a0dfe8b8842e803c25733068fffb8a11e37` |

The two test files added in r3, which Beta has not read:

| File | sha256 with the package |
|---|---|
| `tests/test_attack_s467a_b143_b144.py` | `fcbe9a153d85ccdde1b55656bcff196df0fbf12da1e95a6445c1d28ebb4fece9` |
| `tests/test_watcher_b109_loopback.py` | `d2fa561b1a4408b6ee222d505051f3683c43276869813760396cbd637813bac8` |

## The to-do edit

**Not in this set: the lead makes it last.** r2's `todo_edit.diff` still applies on `d1ec02e` (`git apply --check` rc 0; the to-do file has not changed since `b11ce2f`). Two things in it are out of date:
the record folder is named `b35_landing_set_r2_20261223` in the top "Brought current" line and in row B202, and nothing there names the two corrected test files. The to-do hash is left open
in three places; `HAND_LANDING.md`, "For the lead" 3, lists them. The runner refuses to start until its own is filled in.

## The proof list and runner

**r3 (s679a):** still 91 files. `tests/test_watcher_b109_loopback.py` was already on the list (row 62) and in the runner, so nothing was added twice; it is now marked as changed by the package.
The runner has the new base and checks the two new hashes. `bash -n` is clean; it was not run. A BASE cache made for `b11ce2f` still stands: only files under `docs/` changed since.

**On `b11ce2f` (s657a):** the new base adds no test file; the list and the job table are unchanged. The proof needs the BASE cache of `b11ce2f`: that commit added code and tests, so an older cache does not stand in for it.

`PROOF_LIST_B35.md`: **91 files, 85 for the Kamrui and 6 for VM101.** It is s574a's 88 plus `tests/test_b150_nn_nan_fill.py`, `tests/test_b150_r2c_s481a.py` and
`tests/test_step1_b123_d4_s409a_lock.py`.

- **VM101 only:** `tests/test_step2_launcher_c1.py`, `tests/test_item4_step2_reach.py`, `tests/test_gate12_cleantree_admission.py`, `tests/test_loop_entry_replay.py`, `tests/test_loop_wiring.py`,
  `tests/test_step23_auto_proof.py`.
- **`tests/test_discovery_boundary.py`** is VM101-only too, but the rule does not put it on this list: it names no changed path.
- **Full clone needed:** 13 tests read commit `ffdec6d`; `tests/test_why_report_flags.py` reads `7f28109`.
- **Two files need the dataset files copied into the clone** by the lead: `tests/test_step1_search_record_stage1.py` and `tests/test_s172_phase6_p05_dataset_authority.py`.

`run_b35_proof.sh NEW_ROOT OUT BASE_SHA`, adapted from the notice writer's runner. `PROOF_SET=kr` (default) runs the Kamrui's files and `PROOF_SET=vm` VM101's. The files of the other set are written down as
SKIPPED-HOST, so **each half ends with exit 3 even when all its files pass**; read the red count in `SUMMARY.md`. `bash -n` is clean. **It has not been run**, not even its guards.

## The package's own tests

**All runs here are s652a's, on `6a0613e`. s657a did not run them again on `b11ce2f`;** the lead's proof does.

One file at a time, each under a 4 GB limit with no swap, 8 GB free before each. Names of the reds are in the `log_*.txt` files.

On plain trees (`git archive`, no git history), as the brief asks:

| File | `6a0613e` | with the package |
|---|---|---|
| `tests/test_why_report_flags.py` | 27 passed, 1 failed, 4 errors | the same five names |
| `tests/test_b35_step2_pin_default.py` | not on the base | 80 passed, 7 failed |
| `tests/test_b35_attack_s566a.py` | not on the base | 22 passed, 6 failed |

**None of these reds is a finding on the package.** Each one stops because a plain tree has no git. In `test_why_report_flags`: `test_state_files_are_git_ignored`, `test_argv_builders_unchanged` and
`test_no_flags_identical_to_base` (3 cases). In the B35 files, exactly the 13 known tests:
`test_p2_step2_freshness_unchanged` (5 cases), `test_keep_other_manifests_have_no_bool_flag_args_and_apply_off`, `test_keep_step3_argv_as_base`; `test_a1_other_steps_argv_byte_identical` (4 cases),
`test_a1_step2_argv_differs_only_by_pin_tokens`, `test_a4_preexisting_workspace_old_manifest_is_refused`.

So I also ran the files in this worktree, which has the full history. This goes beyond the brief:

| File | `6a0613e` | with the package |
|---|---|---|
| `tests/test_why_report_flags.py` | 32 passed | **32 passed** |
| `tests/test_b35_step2_pin_default.py` | (test file added alone) 45 failed, 42 passed | **87 passed** |
| `tests/test_b35_attack_s566a.py` | (test file added alone) stops at import: no `agents/watcher_step2_pin.py` | **28 passed** |

## Limits

The request's limits 1 to 17, 19 and 20 stand as written there (`:167-206`), with these changes. The quoted sentences are s643a's, word for word. The first five are also in row B202, numbered (1) to (5).

- **How a pass reads** (new; B202 (1)): "A passing pair check means: `load_pinned` accepts the new config and its pin, and, when the old pin could be read before dispatch, the pin file's bytes differ from it. It does not prove that this run wrote the pair: a change to the pin's formatting alone, or a different valid pin for the same config bytes, also passes (Beta X-B35-PIN-DEFAULT R1 Q3). Tying the pin to this run would need a run identity the launcher does not pass back."
- **21, new** (B202 (2); the fix is row B210): "If the old pin exists but cannot be read before dispatch (an I/O error, not absence), the snapshot counts it as no old pin and the 'rewritten' test is skipped. A child that then exits 0 without writing would pass with the old pair. Reproduced with a one-time synthetic read error (Beta R1 Q3; s643a probe q3b). The pin-mode launcher has no exit 0 that skips the write (`run_scorer_meta_optimizer.sh:602-649`), so this needs a read fault and a launcher fault together."
- **8, reworded** (B202 (3)): "'The launcher declares the flag' is a text search for `--step2-config-mode)` in the script: an early warning for a missing declaration, not proof the launcher takes the flag. A comment with that text would pass. The evidence that the shipped launcher takes, checks and uses the value is the parser tests `test_p3_shell_accepts` and `test_p3_shell_usage_errors` (Beta R1 Q2)."
- **7, added** (B202 (4)): "Measured since (Beta R1 Q4; s643a probe q4): the first call fails the pair, the next unforced call skips Step 2 as fresh, and evaluation returns `proceed` with confidence 1.0; one dispatch in total. A skip is not evidence that the rejected pair was repaired. With `step2_apply` off, Step 3 still opens the flat config for `prng_type` and `mod`, which the producer never writes, so job arguments do not change; a hand-made file with those keys would change them, as it does without B35. This two-call case stays with H2."
- **22, new** (B202 (5)): "A good run that writes a pin byte-identical to the old one fails the check. The launcher names the study by its start second (`run_scorer_meta_optimizer.sh:178`), so this needs two Step 2 runs starting in the same second. Pinned by `tests/test_b35_attack_s566a.py::test_a6_same_bytes_rewritten_is_refused`."
- **18, added** (here only): "s643a ran both package test files on `aafa0c0` + package in a full-history copy: 87 and 28 passed; no other suite." On `6a0613e` + package, only the runs above. On `b11ce2f` + package, none.

**Beta's Q2 suggestion: taken as text.** It is limit 8 as reworded; no second parser and no code change, as Beta advised.

## For the lead

**r3 (s679a):**
- Beta has not read the two added test files. Whether to tell Beta is for you or the owner.
- Still to do, in this order: the attack re-read, the to-do edit with its hash, the proof, `SHA256SUMS`, then the owner's hand landing.
- s674a compared five of the 21 red files in r2's landing proof with the plain tree. The other 16 still need your comparison by name.

**From r2:**

1. **Records row B202 cites are not on main.** It names `docs/drafts/b35_pin_default_20261222/`, `b35_fix_r1_20261222/` and `b35_fix_r2_20261222/`; I kept those names from the draft. The records exist in the review
   clone under `docs/drafts/b35_beta_r1_20261223/`, and Beta's evidence copy is in s643a's folder on VM101. Recommendation: land them in a documents-only commit before any clean-up.
2. **Row B210 and the loop-back switch.** The condition is in row B210 only. I did not add it to row B109 or to the activation checklist on row B129; that was not in the brief.
3. **B137's package also proposes a row B202.** It must take another number when it lands.
4. **`_D4_THIS_COMMIT`** in `tests/test_discovery_boundary.py` still waits for `aafa0c0`'s sha. Row B166 asked for it "in the next commit". It is not in this set, because no test line may change here; row B166 says so.

## Folders

- Scratch: `~/s657a_scratch/` (s657a) and `~/s652a_scratch/` on the Kamrui (`base/`, `new/`, `req/`, `t/`, `logs/`, `tools/`). Remove at landing. The earlier rounds' folders are named in `fix2/READY_B35.md` and in s636a's and s643a's reports.
- s679a: this folder, in worktree `20261223-150818-s679a`. The package is not applied there. Its two test trees and its scratch folder are removed.

## Stopped on

Nothing.
