# B149 + B150 landing: proof record (lead, 2026-12-22)

What this is: the record of the targeted proof for the B149 + B150 package (s535a), and how the tree that lands is tied to the tree that was proved. Written by the lead on VM101 at 10:15 PM. Nothing here measures hit rate.

## What lands

59 paths from the staging `~/tfm_worktrees/b150-land2-20261222` on main `9f3db39`: the 58 paths of the owner's choice of 6:56 PM (option (a)), plus this file. Hashes of the 58: `b150v2_paths.sha256` in the lead's briefs folder, sha256 `a61116486076be61...`; rechecked at 10:15 PM, all equal.

## The three trees (named by their local commit ids)

| Commit (local, never pushed) | On | What it is |
|---|---|---|
| `ecbf20977b20` | `7e99095` | the tree every proof run below used (NEW) |
| `46aebb0db956` | `7e99095` | the first staging; differs from the proof tree only in seven files of `docs/drafts/b150_landing_prep_20261222/` (`git diff --name-only ecbf209 46aebb0`: PROOF_LIST_B150.md, READY_B149_B150.md, SHA256SUMS, landing_paths.txt, package_s535a.diff, run_b150_proof.sh, todo_edit.diff) |
| `4daccdf3b1d8` | `9f3db39` | the staging that lands: the same 58 paths; only `docs/TODO_CONSOLIDATED.md` differs from the first staging (rows B149 and B150 replaced by hand after an equality check, row B199 added, the CLAUDE.md landing's mark filled with `9f3db39`, the first line), then this file added |

Main moved from `7e99095` to `9f3db39` by one landing: `CLAUDE.md` and files under `docs/` only. No code or test file changed under the package.

## The runs

List: `PROOF_LIST_B150.md` in this folder, 87 lines, 86 distinct test files, NEW only, BASE run for each file that was red. BASE is `7e99095`.

| Run | Machine | When | What |
|---|---|---|---|
| three lanes (`b150_r3`, `b150_r3b`, `b150_r3c`) | the Kamrui, each job inside the 4 GB limit | 6:41 PM to 8:13 PM | all 86 files have a NEW result line (checked 9:50 PM: none missing, four ran twice); no exit 137; 74 files green, 12 red |
| six files alone (`vm_b150_alone.sh`, `89039ce52668dddb`) | VM101 | 8:44 PM to 9:11 PM | the files whose red on the Kamrui tested nothing; stopped by the lead after five (see slips) |
| two files, each in its own fresh clone pair (`vm_b150_two.sh`, `ec58a259aca88c82`) | VM101 | 9:11 PM to 10:06 PM | `test_item4b_input_binding`, `test_item4c_history_binding` |

## The 12 files that were red on the Kamrui, each with its label

Rule (owner 2026-12-22): a "same red in BASE" line settles a file only if it reached its assertions in both trees. PASS-EQUAL = reached them, same red names. INCOMPLETE = stopped before them; the stopping line is given. NEW-ONLY RED = red only with the package.

| File | NEW | BASE | Label |
|---|---|---|---|
| `tests/attack2_item7/test_io_apply.py` | 1 failed, 16 passed | the same | PASS-EQUAL |
| `tests/test_grading_link.py` | 1 failed, 61 passed (G61) | the same | PASS-EQUAL |
| `tests/test_hash_policy_b1_b6.py` | 1 failed, 11 passed (ENC) | the same | PASS-EQUAL |
| `tests/test_registry_ll_register.py` | 1 failed, 8 passed (`test_ll_argv_behaviour`) | the same | PASS-EQUAL |
| `tests/test_item4_step2_reach.py` | 78 of 80 gates | 78 of 80, same two | PASS-EQUAL |
| `tests/test_1b_step6_nn_refusal.py` | one gate red (`S6NN.cli_exit_codes`) | the same gate; the message differs in one word ("main" against "in main") | PASS-EQUAL, with that one-word difference stated |
| `tests/test_ll_feature_settings.py` | Kamrui 50 of 51 (run H's dataset absent in that lane); **VM101 alone: 51 of 51, 15 of 15 mutants** | VM101: the same | green in both trees on VM101 |
| `tests/test_loop_wiring.py` | Kamrui 5 of 10 stopped in set-up; **VM101 alone: 10 passed** | VM101: 10 passed | green in both trees on VM101 |
| `tests/test_step23_auto_proof.py` | Kamrui 13 failed (the committed rig map names VM101's host name); **VM101 alone: 21 passed** | VM101: 21 passed | green in both trees on VM101 |
| `tests/test_item4b_input_binding.py` | Kamrui and the shared VM101 clone: 33 of 34, the one red `Z.no_py_under_data` (files left by earlier tests in that clone); **own fresh clone: 34 of 34, 32 of 32 mutants** | own fresh clone: 34 of 34 | green in both trees |
| `tests/test_item4c_history_binding.py` | own fresh clone: 66 of 68, 61 of 61 mutants, 0 `.py` under `data/` before and after; red: `G0.step5_off_identical`, `G2.compare_children_get_step3_binding` | 66 of 68, the same two names | PASS-EQUAL |
| `tests/test_loop_entry_replay.py` | Kamrui: 12 of 12 stopped in set-up; **VM101 alone: 10 passed, 2 failed** (`test_E09_regime_step1_selection`, `test_E28_step0_dispatch_and_handoff`) | VM101: the same two | 10 cases green in both; the 2 are INCOMPLETE in both trees, stopping line `loop_harness.NotBuilt: regime plumbing not built (['--regime-step0']); owner 2026-11-30: regime route waits for item 7` |

NEW-ONLY RED: none. No file is red only with the package.

## Dataset copies in the proof clones (owner 7:54 PM and 8:29 PM)

Read-only copies, never edited, taken from the same machine's own repo folder, not opened by the lead.

- **VM101 (the alone run and the two-file run):** from VM101's own repo folder. sha256: `ef3275264a906b7064e9e50b87d41e1e7a0c02071716a5b083ca0d6e57f3250a` daily3_current.json; `513648160d356617c22a1e543ae1c9c65f4921ec21718989308b1f70c00768f6` daily3-20260801T145551443433Z-513648160d35.json; `6731bc2fa3a0668085f122ef9ee26a6940b604f89bcfab5b5edcd610669792b0` schemas/field_mappings.json. The same three hashes in every VM101 clone (checked by the runners).
- **The Kamrui (the three lanes):** copied from the Kamrui's own repo folder into its lane clones (the runner printed "dataset copies in NEW: 5", the five `daily3*.json` files; `schemas/field_mappings.json` is the sixth file). sha256, read from the lane clone `~/pp150d/NEW_0` at 10:13 PM and equal to the Kamrui's own repo folder: `513648160d356617c22a1e543ae1c9c65f4921ec21718989308b1f70c00768f6` daily3-20260801T145551443433Z-513648160d35.json and daily3.json; `ef3275264a906b7064e9e50b87d41e1e7a0c02071716a5b083ca0d6e57f3250a` daily3_current.json; `282d49fd2413e5b5545a275ddb0bf29adcfffe54d939fc243cd886d102512129` daily3_evening.json; `40b528c74213d129817869798b7b04c66bdd18056d96f6c589e99135e31bc612` daily3_midday.json; `6731bc2fa3a0668085f122ef9ee26a6940b604f89bcfab5b5edcd610669792b0` schemas/field_mappings.json. The pointer, the dataset file it names and the mappings file have the same hashes as VM101's. The lanes ran from 6:41 PM, before the owner's ruling reached the Kamrui (8:29 PM); the hashes were read after the machine's reboot of 10:06 PM, from the clones as the lanes left them.

## Not landed

60 record files of the earlier rounds are git-ignored (`*.json`, `*.log`) and are not in the 58. Their sha256 list is kept by the lead (`b150_ignored.sha256`, sha256 `3abb20f4d1a31dcd...`) until the clean-up at landing.

## Lead's slips in this proof, and what was done

1. The Kamrui runner gave two loop tests an output path that made their set-up fail ("Is a directory"), in both trees. Rerun on VM101.
2. The lanes ran many files in one clone, so `Z.no_py_under_data` went red from files left by earlier tests (31,434). Explained in full by s586a.
3. The VM101 alone run again put six files in one clone per tree (`test_ll_feature_settings` left 2,928). Stopped; the last two files were rerun, each in its own fresh clone pair.

## Limits

- NEW only, as the proof routine says: a file green with the package was not run without it.
- The full suite list was not run.
- `READY_B149_B150.md`, "Limits", stands unchanged, including the exit-3 limit and its one caller (`scripts/diagnostics/attribution_cycle.py:499`).
- `SHA256SUMS` and `landing_paths.txt` in this folder are the landing-prep agent's (s535a) and list its 96-file package; the 58 paths that land are the owner's later choice and are listed in the landing command.
- s586a's test clean-up changes `tests/test_ch14_diag_land_defaults.py`, which this package also changes. It lands after this one, with a refit.

## Follow-up after this landing

1. The two "this commit" marks of rows B149 and B150 in `docs/TODO_CONSOLIDATED.md` are filled with this landing's hash by the next landing's to-do edit.
2. The Kamrui dataset hashes above were read by the lead after the lanes ran; if a later check of the lane clones finds a different value, it is corrected in the next landing's edit.
3. Clean-up when the byte check has passed: the proof and staging clones on VM101 (`pp150v`, `pp150w`, `p150v`, `p150w`, both stagings) and the lane clones on the Kamrui (`pp150c` to `pp150f`), with the dataset copies in them.
4. s586a's test clean-up is refitted on this landing before it lands.
