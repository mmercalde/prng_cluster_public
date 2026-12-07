# READY: item 7 Lane 1, exact cross-check of the block_signflip p-value (s106a, 2026-12-05)

Task `s106a-item7-crosscheck`. Folder `/home/michael/tfm_worktrees/s106a` (resolves to `/mnt/scratch/tfm_worktrees/s106a`).
The clone is at `1637ebe` with s105a's 119 files laid on top, plus the changes below. Nothing was committed or pushed.
No GPU was used: `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES` were empty in every run. No
pipeline was run. `~/bin/tfm_state_backup.sh` was not edited.

Governing ruling, read in full: `logs/e2e_session/OWNER_RULING_item7_s105a_3q_20261205.txt`, sha256
`b6c24c2237701bfe28c4fa5c75325c8efb08bb2754004a66a1d53f12042deb7e`. The owner said yes to the lead's three picks: (1) add
an exact, independent cross-check of the block_signflip p-value; (2) keep `skipped_draws` hidden from the chooser in the
masked shape, even under full verdict release; (3) the backup keeps `declaration.json` and `arms_file.json` of each try and
withholds everything else.

## Prior record

**Searches run** (`grep -rlI` over this clone's `docs/`, `CLAUDE.md`, `AGENTS.md`):

| Searched for | Result |
|---|---|
| `signflip_crosscheck`, `recompute_signflip`, `full enumeration` | 0 files. Nothing like this was built or designed before. |
| `block_signflip_p` | 2 files: FIX2 READY `:131` (X2-8, non-finite values refused) and s105a's FINAL3 READY. |
| `open point 5` / U2 READY open points | `READY_ITEM7_U2_20261201.md:139`: "`block_signflip`'s sign-flip p-values have no independent recompute; the recompute covers the binomial legs only". |
| `cross-check` in `docs/drafts/item7_v1/` | Brief `:321` (horizon, unrelated) and brief amendments `:59` (reservation alias, unrelated). None is about the sign flip. |

**Documents read** (only the sections needed): the ruling; s105a's READY (all of it: §2 for rulings 2 and 3, §4 for the
file list, §5 K3, §7 question 1); U2 READY open points `:133-141`; `agents/walk_forward_gate_stats.py:1-300`;
`agents/walk_forward_gate.py` config loader `:165-340`, `aggregate` `:1308-1390`, `_end_try`, `_masked`, `after_try`,
`_reverify_sealed_pass`; s105a's backup patch.

**Labels:**

| Item | Label |
|---|---|
| The sign-flip p-values had no independent recompute | ALREADY RECORDED (U2 READY `:139`; s105a K3 and question 1). Now built (ruling 1). |
| Rulings 2 and 3 | ALREADY BUILT by s105a. Confirmed below; nothing in them changed. |
| Ruling 2's "full release" case had no test | NEW (a test gap, not a code fault). One test added in my file; no s105a file touched. |
| The existing G19 tolerance `1e-12` is a hardcoded number (`agents/walk_forward_gate.py:1383-1384`) | NEW observation. Not changed (outside the ruling). Question 2. |

**Not searched:** Beta's exchange folder; Zeus; SER8; `~/tfm_state_backup`.

## 1. Base check

- `git clone -q --shared /home/michael/distributed_prng_analysis /mnt/scratch/tfm_worktrees/s106a`, HEAD `1637ebe`.
- s105a's set: `git diff --name-only 1637ebe` plus `git ls-files -o --exclude-standard` in s105a's tree gives **119 paths**,
  the same set as its report's §4 table. Each was copied with `cp -p`.
- **The hashes matched.** I parsed 118 sha256 values out of s105a's §4 table (the 119th row, its own report, says "take at
  landing"). `sha256sum -c --quiet`: **118 of 118 OK**. Against s105a's live tree: **119 of 119 OK**. s105a's report
  as laid on is `23967ced639b586cc5db470869dfda6b70c453f165cbea38d94f319b83dab341`.
- A frozen copy of that tree, `.proof/base_tree`, is the "before" for every test run. It was taken before my first edit.

## 2. Ruling 1: exact cross-check of the block_signflip p-values

**How it works:**

- The gate already computes two sign-flip p-values when `pass_test` is `block_signflip`
  (`agents/walk_forward_gate_stats.py:229-231`):
  - the paired leg: per-block (challenger hits minus incumbent hits);
  - the sign-flip part of the chance leg: per-block (hits minus expected hits).
- Both use numpy over a cached sign matrix, with a `1e-9` slack on ties (`:96-114`).
- The new cross-check recomputes both, from the same per-draw 0/1 hit lists, in a different way:
  - plain Python integers only;
  - it groups draws into blocks itself;
  - the chance residual `H_b - L_b·k/draw_space` is multiplied by `draw_space`, giving the integer
    `draw_space·H_b - L_b·k`. A positive scale leaves the sign-flip p unchanged, and no rounding enters;
  - it enumerates every one of the 2^n sign vectors (one per bit pattern) and counts those whose sum is ≥ the observed
    sum. Ties are exact.
- It shares no code with the gate's path. A test checks this on the source (AST): no `block_signflip_p`, `_signs`,
  `decide`, numpy or `float`.

**Code (line numbers in this tree):**

| Where | What |
|---|---|
| `agents/walk_forward_gate_stats.py:287-301` `_signflip_count_exact` | the full enumeration, integer only |
| `agents/walk_forward_gate_stats.py:304-346` `recompute_signflip_exact` | builds integer block values from the per-draw lists; above the max it enumerates nothing and returns `run: false` with the reason; otherwise `run: true`, both p as exact fractions (`"3/256"`) and as numbers |
| `agents/walk_forward_gate_stats.py:32-35` | docstring line naming the cross-check |
| `agents/walk_forward_gate.py:1386` | `aggregate` stores the record in `v["signflip_crosscheck"]`, so it is in the sealed statistics of `gate_result.json` |
| `agents/walk_forward_gate.py:1433-1464` `_signflip_crosscheck` | reads the two settings; refuses (`AggregateRefused`, as G19 does) when either gate p differs from the exact p by more than the tolerance, NaN included; refuses if a setting is missing under block_signflip; for other pass tests records `run: false, "pass_test X: no sign-flip p-value"` |
| `agents/walk_forward_gate.py:25` | `import math` |
| `agents/walk_forward_gate.py:172-173` | the two keys added to `CONFIG_KEYS`. They are **required**: no code default, and they are not in `OPTIONAL_KEYS`/`OPTIONAL_DEFAULTS` |
| `agents/walk_forward_gate.py:307-314` | loader: `signflip_crosscheck_max_blocks` must be a positive integer; `signflip_crosscheck_tolerance` a finite number in [0, 1) |
| `configs/walk_forward_gate.json:35-36` | committed settings: `"signflip_crosscheck_max_blocks": 16`, `"signflip_crosscheck_tolerance": 1e-12` |

**The settings.**

- *Max blocks = 16.* The committed geometry has 8 blocks (s105a §2), so every try under it is cross-checked: 256 flips,
  about 0.01 s. At 16 blocks, one leg took 0.78 s here (65,536 flips; measured once, by hand). The gate allows up to 24
  blocks (`block_signflip_max_blocks`). From 17 to 24 blocks the record says the cross-check was not run.
- *Tolerance = `1e-12`.* This is the bound G19 already uses for the binomial legs. Both p-values are exact multiples of
  2^-n, so in practice they agree exactly: 300 random geometries matched with no difference at all (test X2).
- Both are settings only. The test X5 tolerance case proves the code uses the config value: 0.004 accepts a 1/256 error,
  and 0.0039 refuses it.

**What a refusal does.** `AggregateRefused` inside `run_try` makes the try ERROR, with the reason sealed in
`gate_result.json`'s `error` (`agents/walk_forward_gate.py:1819-1825`). The journal carries only the usual TRY_ENDED
line. Test X7 runs this end to end.

**"Not run" is never silent.** Above the max, `signflip_crosscheck` is `{"run": false, "n_blocks", "max_blocks",
"reason", "method", "tolerance"}` in the sealed statistics. Under another pass test it is `{"run": false, "reason"}`.
`_reverify_sealed_pass` recomputes `aggregate` and compares the whole statistics dict
(`agents/walk_forward_gate.py:1874-1876`), so the record is re-verified there too.

**Tests:** `tests/test_walk_forward_gate_crosscheck_s106a.py`, 43 cases, all passed (61-67 s).

| Test | Proves |
|---|---|
| X1 (11 cases) | the count equals hand values, each also checked by a third, recursive method in the test |
| X2 | 300 random geometries (1-12 blocks, zero and tied blocks, block ids not 0..n-1): exact p == gate p exactly, both legs; the fraction's denominator is 2^n |
| X2 ties | every chance residual exactly 0: p = 2^n/2^n |
| X2 bad input | non-0/1 hits, lists of different length, a bad max (bool, -1, 1.5, None) refuse |
| X3 | 9 blocks with max 8: not run, with the reason; max 9: run |
| X4 | the cross-check source uses none of the gate's sign-flip names (AST) |
| X5 (8) | a clean 8-block aggregate carries a matching record; a 1/256 error in either p refuses; the tolerance is the config value (0.004 accepts, 0.0039 refuses, 0 accepts exact and refuses 1e-15); a NaN refuses; above the max the try proceeds with `run: false`; per_draw_exact records not run; a missing setting refuses |
| X6 (14) | the committed config names both settings with these values and the loader keeps them; each bad or missing value refuses, naming the key |
| X7 (2) | a full in-process try (`test_once`, 8 origins of 150 draws, block_signflip): the sealed record has `run: true`, 8 blocks, equal p; the words `signflip`, `crosscheck` and `p_paired` are not in the journal. With a 1/256 error the try ends ERROR, the sealed `error` names the disagreement, and the journal does not |

**Mutants.** Script: `docs/drafts/item7_v1/crosscheck_s106a/mutants_s106a.py`. Each mutant is one exact replacement in a
fresh lane copy, and it must be applied before a red counts. Result file: `mutants_result.txt` in the same folder.
**16 of 16 killed.**

| Mutant | Killed by |
|---|---|
| M1 comparison removed | X5 disagreement ×2, NaN, tolerance, X7 error |
| M2 only p_paired compared | X5 `[p_chance_signflip]` ×2 |
| M3 tolerance hardcoded 1e-12 | X5 tolerance ×2, missing setting |
| M4 max hardcoded 16 | X5 above-max, missing setting |
| M5 ties excluded (`>` for `>=`) | X1 (many), X2 |
| M6 chance leg uses the paired values | X2, X2 ties, X5 clean |
| M7 cross-check calls the gate's `block_signflip_p` | X4 |
| M8 above max claims `run: true` | X3, X5 above-max |
| M9 above max returns nothing | X5 above-max |
| M10 loader tolerance check off | X6 tolerance cases |
| M11 loader max check off | X6 max cases |
| M12 record not stored in the statistics | X5 clean/above-max/per_draw, X7 |
| M13 last block never flipped | X1, X2 |
| M14 NaN passes | X5 NaN |
| M15 off by one at the max | X3 |
| M16 (ruling 2) counter journaled under full release | R2 `[continue_only_masked]` |

## 3. Rulings 2 and 3: confirmed, nothing in them changed

**Ruling 2: `skipped_draws` hidden in the masked shape, even under full release. Holds.**

- `_masked(cfg)` reads `journal_verdict_shape` only, never `verdict_release` (`agents/walk_forward_gate.py:1667-1668`).
- `_end_try` adds the key only `if not _masked(cfg)` (`:1695-1696`).
- `_end_try` is the only TRY_ENDED writer; it is called from `run_try` (`:1835`) and from reconcile (`:1921`).
- The sealed record keeps the counter (`:1830`).
- s105a's tests cover the masked shape under the committed `continue_only` only (`tests/test_walk_forward_gate_blind.py:1602-1658`).
  - I added `test_s106a_R2_masked_shape_hides_the_counter_under_full_release_too[continue_only_masked|brief]` to my own file.
  - Under `verdict_release: full`, masked: TRY_ENDED has no key, the journal bytes contain no `skipped`, the sealed record
    keeps it, and the journal verdict is four-valued. Brief (control): the line's counter equals the sealed one.
  - Both pass. Mutant M16 is killed.
- Code unchanged.

**Ruling 3: the backup keeps `declaration.json` and `arms_file.json`; other try content is withheld. Holds.**

- Patch `docs/drafts/item7_v1/owner_answers_s104a/R1_tfm_state_backup_gate_state.patch`, sha256 `6d82c170…7450`, the same
  as s105a's.
  - `GATE_TRY_KEEP = {"declaration.json", "arms_file.json"}` (patch line 20).
  - `gate_state_sealed` keeps only those two names, directly inside `tries/<slice>/<i>/` or
    `tries/<slice>/orphans/<x>/` (patch `:22-27`). Every other file under `tries/` is withheld and recorded as one
    nameless `MANIFEST_EXCLUDED` line (`:29-43`).
- The live script `~/bin/tfm_state_backup.sh` still hashes to
  `8522f250add97b34d545b4d72c2319dd1b02c5328fff957bd6ab9a00a740487e`, the hash s105a wrote the patch against.
  `patch -p1 --dry-run` on a copy in `tmp/r3/` applies cleanly. I did not re-run s105a's 3 real-state checks (the patch
  is unchanged).
- Patch unchanged; live script not edited.

## 4. Tests: before and after

- Runner: `.proof/run.sh`, which is s105a's runner plus `TMPDIR` set inside each lane. Each suite ran in its own lane
  copy, CPU only.
- "Base" is `.proof/base_tree` (s105a's set on `1637ebe`). "After" is this tree.
- Lanes: 6 for base. For after, 4 suite lanes plus 2 mutant lanes (6 in total).
- Logs: `.proof/res/{base,after}__*.log`. Summary: `.proof/res/summary.tsv`.
- The machine load was about 130 (other agents).

| Suite | Base | After |
|---|---|---|
| test_walk_forward_gate_blind | 226 passed | 226 passed |
| test_walk_forward_gate_core | 28 | 28 |
| core, `WF_GATE_U2_REAL_UNITS=1` | 28 | 28 |
| test_walk_forward_gate_stats | 19 | 19 |
| test_walk_forward_gate_apply | 77 + 1 skip | 77 + 1 skip |
| test_walk_forward_gate_loop_hook | 17 | 17 |
| six attack files, one process | 169 + 1 xfail | 169 + 1 xfail |
| test_walk_forward_gate_s99f3 | 5 | 5 |
| test_gate_reservation | 27 | 27 |
| attack2_item7 | 77 + 1 skip | 77 + 1 skip |
| test_walk_forward_gate_owner_s104a | 15 | 15 |
| test_walk_forward_gate_final3_s105a | 4 (221 s) | 4 (250 s) |
| test_walk_forward_gate_e2e | 10 (1272 s) | 10 (1313 s) |
| test_walk_forward_gate_crosscheck_s106a (new) | — | 43 passed |
| e2e_walk_forward_selftest `--sections G --g-hooks real --g-workers 8` | 83 of 83 gates (1249 s) | 83 of 83 gates (1289 s) |
| e2e_walk_forward_selftest `--sections W` | 108 of 108 gates (2067 s) | 108 of 108 gates (2126 s) |
| s106a mutants | — | 16 of 16 killed |

- Every after run used the final code. The last code edit (the stats docstring) came before the after runs started.
  Only this report and `crosscheck_s106a/landing_sha256.txt` were written later.
- Not run: test_search_horizon and test_step2_provenance. Neither reads the gate config or the touched modules; s105a's
  numbers (11, 13) stand.
- All base counts equal s105a's "after" counts (s105a §3), so the laid-on set reproduces.

## 5. Files to land, with sha256

- **124 paths** in total:
  - s105a's 119: 116 unchanged and 3 changed (`agents/walk_forward_gate.py`, `agents/walk_forward_gate_stats.py`,
    `configs/walk_forward_gate.json`);
  - 3 new files: the test file, the mutant script and the mutant result;
  - `crosscheck_s106a/landing_sha256.txt`;
  - this report.
- The table has the 122 paths taken from `git diff --name-only 1637ebe` and `git ls-files -o --exclude-standard`, minus
  this report. "vs s105a" compares each file with `/home/michael/tfm_worktrees/s105a`.
- `crosscheck_s106a/landing_sha256.txt` holds the same 122 lines in `sha256sum` format, so `sha256sum -c` can check them.
  Its own sha256 is `f9f08efa046849ecb558662a5e1b1494eac3b187ed2be71f48eb47d4cc755a5b`.
- This report: take its sha256 at landing.
- s105a's FINAL3 table is now history for the 3 changed files; this table governs.
- Not to land: `.proof/` and `tmp/` (both in `.git/info/exclude`).
- Landing order matters. The config's two new keys are required, so `configs/walk_forward_gate.json` and
  `agents/walk_forward_gate.py` must land together. An old config is refused by the new loader (`missing config key(s)`),
  and the new config is refused by the old loader (`unknown config key(s)`).

| Path | vs s105a | sha256 |
|---|---|---|
| `agents/walk_forward_gate_apply.py` | same | `90c486e1ad2a5a254ced09eb33e5b1bce3a5a84bcd76db18fe16a84dd3dc15e7` |
| `agents/walk_forward_gate_io.py` | same | `e08c61020655d72b463c3a6c6918b209d924dcf3d7c63fb1f035190f6272ff86` |
| `agents/walk_forward_gate.py` | CHANGED | `56b18d84a9f475c5557b26d32980913a0c674c51d74585ca152faa4f53492d9f` |
| `agents/walk_forward_gate_stats.py` | CHANGED | `c18c9be9e732f4534de8b11f620763df7cbd3c6e46e186feb323f878dedcaa4f` |
| `agents/watcher_agent.py` | same | `53afd367566b20cd455a0d7d478b9433b9493d49c99b11bb7e81102a98a83501` |
| `agents/watcher_applied_record.py` | same | `468ab04b3c0ad9130821570207089022fad0f9cd25a785b15233970e0e09f899` |
| `agents/watcher_loop.py` | same | `c82e281e658ebdf07759b601255b3ba296386f26fffac4e4e7ddfc89880b33bc` |
| `configs/walk_forward_gate.json` | CHANGED | `fe0bf8190130082b9f78b70d59a3de966a4fbfe1bda2f79b3ad42186e1adc04d` |
| `docs/drafts/item7_v1/BRIEF_AMENDMENTS_ITEM7_LANE1_20261204.md` | same | `970a006c4477c4c5f023944d406a0a9b37ad14a8e95e2128d3d294cf172caecc` |
| `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md` | same | `3897b100afd2d43aa838858fe7ec237700d392ba3200054a3fde246f84659fb7` |
| `docs/drafts/item7_v1/crosscheck_s106a/mutants_result.txt` | NEW | `5100f0bb764f86ee2eff393ff5a6c14815cdd542a759a066adb805cd1ed05aea` |
| `docs/drafts/item7_v1/crosscheck_s106a/mutants_s106a.py` | NEW | `6a57ddab9d67a41c39d2795661572733bfa93467603a3227c3c30412a750b4a1` |
| `docs/drafts/item7_v1/final3_s105a/base_paths.txt` | same | `9f92a50a3e271cd5aa0ae5765490887656ced7372a563f7025743219589fd2eb` |
| `docs/drafts/item7_v1/final3_s105a/base_sha256_s104a.txt` | same | `77209d39bec6268dafb729caff775aa3792a0ce862a6d00fffe600d10587b07e` |
| `docs/drafts/item7_v1/final3_s105a/calibration_block_signflip_record.txt` | same | `ce70e26f312e1c20190164d2b62e43e3c3a1e01e333a9b47c0ee648e61cb5677` |
| `docs/drafts/item7_v1/final3_s105a/calibration_per_draw_exact_record.txt` | same | `58365a14d7e3f25559bbde7c51c780aab18dbd56ec6e582c46478edde2fd1fa3` |
| `docs/drafts/item7_v1/final3_s105a/listing_clean.txt` | same | `9231bfa112704aba6f9d2cb894059ee81d8a5fac3eeb9e47d782d10a5d61387f` |
| `docs/drafts/item7_v1/final3_s105a/listing_error.txt` | same | `97b4d240dea26be11cd37fc197b0c59a14a51dbd3a2070406b7f116b75b6079f` |
| `docs/drafts/item7_v1/final3_s105a/listing_insufficient.txt` | same | `0da5f943faf4015c14faa65255c5e0673040677031be10df88e85f18e3cf9e31` |
| `docs/drafts/item7_v1/final3_s105a/mutants_result.txt` | same | `933cc61289528ef8ee4f685c73fe056ef5ac05811bf533195a75f49343bc9ea1` |
| `docs/drafts/item7_v1/final3_s105a/mutants_s105a.py` | same | `48a21ff048a165815ec17c279c6ec22a497df50941244d63b55de1e9822311c8` |
| `docs/drafts/item7_v1/final3_s105a/r1_patch_check_test.py` | same | `4bdda2f8c4d7df874a408b78d15e1fbd43f39095076b634cb7bb8015b4643ee8` |
| `docs/drafts/item7_v1/final3_s105a/s104a_tracked.diff` | same | `f10bc0fb01aa2113b415a8c7f5deacea493e36e1aaf6b0324cf06ea67c8e09c2` |
| `docs/drafts/item7_v1/final3_s105a/s104a_tracked.txt` | same | `3b763fb56b80c8f74e411c11d4bd7f3a2d9d5d23323844cf0ab73d825433080d` |
| `docs/drafts/item7_v1/final3_s105a/s104a_untracked.txt` | same | `664738633ec8e8317ab4641b2275ce3e23f1f2cecbe89c39762a0c0d8daccf13` |
| `docs/drafts/item7_v1/owner_answers_s104a/landing_paths.txt` | same | `3b9190331c8e5dd4a6af31575e2b92473b28aaeb0d2fefff2d2dae54b550e2a0` |
| `docs/drafts/item7_v1/owner_answers_s104a/landing_sha256.txt` | same | `b997c5ec73d688405e801a614b1749e7054752e1b68bfaac01aaf8b8b35e8bf1` |
| `docs/drafts/item7_v1/owner_answers_s104a/landing_table.md` | same | `8c7756042bb118844cbdfecadd571183b7afb8923c065deb003058b4e531bdae` |
| `docs/drafts/item7_v1/owner_answers_s104a/R1_tfm_state_backup_gate_state.patch` | same | `6d82c170fbb1e09d62f9fff224d93458f5aaa743dc8807860c270660b7127450` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_files.txt` | same | `faa5698c5fea238863d2d70b2a7c165d8c6ad9610e08fc502955bdfa274a0593` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_sha256.txt` | same | `4aea8de79a1858b447ca5fbb18ae108c1507afc097241bd6b4f10aacb220b7f2` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_table.md` | same | `07fa0dc103d6fde0df50a083d82088577123c3cad57cdb2bae8503ea766b01dc` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_tracked.diff` | same | `b5c6ecde25826a3085a0337cae1be5cbd47c2ca772f99e2226826772ba9661fa` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_untracked.txt` | same | `3b6e6344e57f75a4241268278d2cbc1c0bfb22a262dede66d4c06c518bfda5da` |
| `docs/drafts/item7_v1/port_s97a/FIX1_test_gate_reservation.patch` | same | `e40d1f8b154779e692ba2309c1988e93191e717e3187a03e93afc38ee9b38cb4` |
| `docs/drafts/item7_v1/port_s97a/TODO_PATCH_A1_ITEM7_20261204.patch` | same | `3f69b1f648046e7d38a73df12132fba29862742553b9bfec536f3dfe75a73e01` |
| `docs/drafts/item7_v1/port_s97a/watcher_agent_owner_by_hand.patch` | same | `5af1a40a19ea5bc2d8ad2f584581fee413bca9f35e8db4fabdb7e788bea9d301` |
| `docs/drafts/item7_v1/READY_ITEM7_FINAL3_20261205.md` | same | `23967ced639b586cc5db470869dfda6b70c453f165cbea38d94f319b83dab341` |
| `docs/drafts/item7_v1/READY_ITEM7_FIX_20261204.md` | same | `eeef12467a3827273849a5984ebe430e218c440c212c789acd162a3e0a7a8198` |
| `docs/drafts/item7_v1/READY_ITEM7_FIX2_20261205.md` | same | `61fe43f75c6027a41dc7dd0bcb8df046c325a65aab53802ade3dd1896977376c` |
| `docs/drafts/item7_v1/READY_ITEM7_OWNER_ANSWERS_20261205.md` | same | `c5ff2340435a41c28c4d300f699668bb5cb2c6a1665b602697f4faa4177f264e` |
| `docs/drafts/item7_v1/READY_ITEM7_PORT_20261204.md` | same | `bceed88e7f7b321ec68508739c1666c3f50287bdd6aa50f856c6b4449fff2031` |
| `docs/drafts/item7_v1/READY_ITEM7_T_20261201.md` | same | `7cb0a3a1d2217c590dc09dbe8a1efe549cd5c196b039d6ccff47c694e1a13982` |
| `docs/drafts/item7_v1/READY_ITEM7_U1_DRIVER_20261201.md` | same | `9d30e1585dd6a22a18d3c2c41bddec941f33c029966f4eea532fc0c98bec1d63` |
| `docs/drafts/item7_v1/READY_ITEM7_U2_20261201.md` | same | `20887e21e5aa942173211e254ffdaf51ed3c4bfd912b4e2c574a6a4949d6a9e4` |
| `docs/drafts/item7_v1/READY_ITEM7_U3_20261201.md` | same | `aca8199ed092356418cee69100394afbe147a0185e44bdce5139ce340da45ceb` |
| `docs/drafts/item7_v1/READY_ITEM7_U4_20261201.md` | same | `199ceb8304c06d035e4b028a3cfb5223bceadeeef87151c1e0a86bf4617f8b15` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane1.txt` | same | `75a4affe1ca3604c2df1d79d49f071cb9d5725360ad357e20e25ba463f2b1c88` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane2.txt` | same | `4009a4b5ae1d60cc666056e61dec03baa7c0bdd656b6dc9ea22f79beedaf3d68` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane3.txt` | same | `5feb87bcbf92a7aa3c279475524d01911be138286ca5602be1d1ceaf57d54829` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane4.txt` | same | `068fbeaa43ebdde3d2f18437a2c36bfdd8cf86f829a2edc15f15057c0df9a3a1` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_after_accepted.txt` | same | `61d972fc119f4fb9c39313cba75c639f8eab9438d3671f344a36354f016a08b5` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_closed.txt` | same | `213d9f4a5b662f756a0df8ec6b9a1909e31f648e431c797b707e34c75468e30a` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_no_rehash.txt` | same | `00e79654c60c06b933505793cd6c6a8d52e91274a83357ac2b3129cf4dc1290e` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_overwrite.txt` | same | `c3f32876c63a23872cb59df1b9c2086e15c78ddc56177906a07285b9b60561e2` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_chain_check.txt` | same | `2bddff84cf76c172c62fc706d5b0d217046bf93ffc68ecea1ed3b8ac6348cb5e` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_root_check.txt` | same | `ff4713d1c9d405eec230e9d1437eb24888882f1ba4a7b91081340d1e6f3ba520` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_pretty_json.txt` | same | `f0c81ac9178a04985e81e14f2bd4296152f1e90d51321984e725a7f945161f0d` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_stop_takes_journal_lock.txt` | same | `5b4c9c92058038a428bae8f11df72a7a1885d810fac1494d6fab7413eac1b538` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_NONE.txt` | same | `65f18dc05c41273c5207184b940362d1a7db9489aab84fa65fc34bb993810f43` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_active_unchecked.txt` | same | `3335cd1968a26ae8786236b6d755e85ec2750b69e727b9db95c6afee47575771` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_closed_interval.txt` | same | `97e2b8bbec80deb969a139aa0210b7a5489a39d1c5d5a82e3da76b5290b55eea` |
| `docs/drafts/item7_v1/t_blind_evidence/SHA256SUMS_prefix.txt` | same | `cbcd07af7827d6de58c626cd8ac8911bb1194722aa957f1ff793207b301ac364` |
| `.gitignore` | same | `d8b54118ea1dd8254e81f8f8ba0c72dc3598e4d4029a5ddeb5d157edf0bbfa5b` |
| `scripts/diagnostics/e2e_build_run_copy.py` | same | `5b97f8d5f16248d76c6077426363db1a429e9f53936e453592466fba552db170` |
| `scripts/diagnostics/e2e_step2_local.py` | same | `79f74d8355c4055427412fac394a37b46bb4e7c0017dddf5f37daebcf5e4d2ee` |
| `scripts/diagnostics/e2e_step3_harness.py` | same | `d887457d0b0b749883d309f20bf1a8700ac4c95c1ce02cf3e9a99b69e663936e` |
| `scripts/diagnostics/e2e_step5_shim.py` | same | `78a96a5142d15f1b715c7e7d43e76a0093361cb82da30b5d22616a4e287a282e` |
| `scripts/diagnostics/e2e_walk_forward.py` | same | `93f94342360c113e2f9b6de9bc11222649bf8b8ece307fb89a8a59c30ad6e90c` |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | same | `d61d4766ad74d048fc0523fee33e466848dd92e36d189a73f4dec2e79a2fed89` |
| `scripts/walk_forward_gate.py` | same | `8a59fa0374d24c43b5ace6d67cf6692ab8ac85e89b3025c2f205ac1fdf0c0e8f` |
| `selfplay_orchestrator.py` | same | `f8e8057d19bf2520fe782d4dceb699c40c1e5c381e5d628953c833594ec8003d` |
| `tests/attack2_item7/test_gate_core.py` | same | `a666f5b845075533d298192d19a31a941b642b2a2c1babaa8e94f90a311b95bc` |
| `tests/attack2_item7/test_io_apply.py` | same | `70ad5198576d1c4e81d5b761c3b251ed8d54f47f706dfd59faf0d637f95df446` |
| `tests/attack2_item7/test_res_leak.py` | same | `5af6d787595cfddf7539e6ffa86c24438cd7aeb5906275f9aa6e3d743a9f3abc` |
| `tests/fixtures/wf_gate/attack/attack_wf.py` | same | `85ac1430a8c291ef5614fea61baadbdf2df8b9ed2118773f9c6ec03fe0c62189` |
| `tests/fixtures/wf_gate/blind/fake_grader.py` | same | `2f44c0d950ba2bb600faeb0cf136266e0f1821f32920ad981bed011320a0b2d0` |
| `tests/fixtures/wf_gate/blind/fake_wf.py` | same | `90756697c4754b4139c9e63c6d362c37102751b88666e6c11e7c27a57a310bc9` |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_io.py` | same | `0dc31c1f240e33742ed869f04430f1f182337151d4077beefdfc8b2967e363f7` |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_reservation.py` | same | `15de498b42f8f6e5ed0d95e2406a245e024ae4076d23b910f28811e56cdda6eb` |
| `tests/fixtures/wf_gate/blind/selfcheck/selfcheck_plugin.py` | same | `b12659b16859e037c1c43c319e28f953ee01c3e43a838b426577756c2f082545` |
| `tests/fixtures/wf_gate/blind/wfgb_common.py` | same | `eb24cf1282bf3cc23c9c55352301c0f18fd879f07e0db0b3c177c62bf04a9999` |
| `tests/fixtures/wf_gate/u1/gate_hooks_stub.py.txt` | same | `43c0ae6e266dbf1ea0db6e4c5a16329d1532fae16c1dd2219414ef24579be2be` |
| `tests/fixtures/wf_gate/u2/cli_with_doubles.py` | same | `91f41e85df26368c2ea11da2b961b0fe86ef647a639c95e8bb794cd32ceaf6be` |
| `tests/fixtures/wf_gate/u2/doubles/gate_reservation.py` | same | `2962ce77b5e5267b920aec3bd1fdb646fa1b086b2b0c0fcb76075095a43cd38c` |
| `tests/fixtures/wf_gate/u2/doubles/search_horizon.py` | same | `56df61e39c9adc136a2cffc098efa60649ed5035aa5438243352b28863607db1` |
| `tests/fixtures/wf_gate/u2/doubles/step2_provenance.py` | same | `58c247cacd78ef77a6957878dc4b290cdc2c25221a6142c98d94823f4e0777df` |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_apply.py` | same | `149e5e387e789d5cb5eb0f62707ffc4155c13d98f62f1954d31395c62db1a8a2` |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_io.py` | same | `2cc2427b5236811d8b5cdee79b149404d80c8bc088352857d3dd7250b96d08ce` |
| `tests/fixtures/wf_gate/u2/fake_wf.py` | same | `542eca3f10a03cfa066226550262f110cb7c0f020d2033d9ebc77f30c3e7d040` |
| `tests/fixtures/wf_gate/u2/harness.py` | same | `937dfa4d3690aa14f65992835cc0e81c955de5250fe78ab44833d30e5abb0c95` |
| `tests/fixtures/wf_gate/u2/run_mutants.py` | same | `05424cd2d1103a8ccdead2ddff9e91349d2e4f4a8cab2e9a98ad888465bd5187` |
| `tests/fixtures/wf_gate/u2/unit_isolation.py` | same | `c54108b464985569597d6f5df9a617228eff0843044e727e4e72fc80d836bd74` |
| `tests/fixtures/wf_gate/u3/u3_doubles.py` | same | `cd6b073dc73841285c706b9c2794499b539fc1b0cee106f44a3d9860d6459281` |
| `tests/fixtures/wf_gate/u4/u4_fixtures.py` | same | `8265e94922a147d5a6496b5baec69210e06ee461a5646ff3ad94d67aa5e17c45` |
| `tests/test_discovery_boundary.py` | same | `89d6a3325cb5010076970ddb961bffebd0145c46245990c431fee0d2539c43f9` |
| `tests/test_gate_reservation.py` | same | `22a7d0904f949c3e24427d26b1f5c8aeaaeb3f37112f35d62ba8a91b1db3d888` |
| `tests/test_search_horizon.py` | same | `23911f5748de613779537e5724c5d82519cf83d117c1b894dd46901bc647b68a` |
| `tests/test_selfplay_nn.py` | same | `3e0a1d89545dbeb27c1c91d901a8a70d8e5c4bb38ff43caf1a541e9e5237436a` |
| `tests/test_step2_provenance.py` | same | `9666d33beccf442fd00e6ae4fe66cfb28c5e5a6f72d6dec6e3e677fd5515a008` |
| `tests/test_walk_forward_gate_apply.py` | same | `a98f53cad7d9c3e36a18650509a71e6477b31a7e1adb071909bc126e902d3b4a` |
| `tests/test_walk_forward_gate_attack_apply.py` | same | `7c4866bb82ba5c985ce023428641bfae24ea28cc719b87df2ba5941f03d744dc` |
| `tests/test_walk_forward_gate_attack_bar.py` | same | `c436c840ced62ff02af06c450fb4717fe34d1109887e87bb296dc8ad09ac1630` |
| `tests/test_walk_forward_gate_attack_failopen.py` | same | `549c51cabcda8a1218bfa40c7955d5545fe4750f1c33ec0bd0da7fdd6d02cde1` |
| `tests/test_walk_forward_gate_attack_leak.py` | same | `affcd94a7f1ce11f17f6f4073a60ff94a8cd66e212919658643d40cde89d4b2a` |
| `tests/test_walk_forward_gate_attack_res.py` | same | `1e94113348e500f8af7db8c59aa0e6f1ae1f327f1cfd01c86545cdb824a84a7f` |
| `tests/test_walk_forward_gate_attack_stats.py` | same | `66f9b36d16704dd0603d131816731df7a41037d5c31dce213a55a1b45bd6adde` |
| `tests/test_walk_forward_gate_blind.py` | same | `132dadc0523f05ce9f051adf8c5d7fe45dc41dff3e33dfd02c8583cb28894c88` |
| `tests/test_walk_forward_gate_core.py` | same | `6522927a9bd13e68a51c79feb5f94ae45390c3e8ae195466edd7d3244905f3cd` |
| `tests/test_walk_forward_gate_crosscheck_s106a.py` | NEW | `7a0e2b920bfc4dbafde99173a5aba865c7105f2c0fec4ab37139a5c72463998a` |
| `tests/test_walk_forward_gate_e2e.py` | same | `6b9fc39c48e1566be5569b889838d1ff3668a1f89264f2271da95c8fee448233` |
| `tests/test_walk_forward_gate_final3_s105a.py` | same | `079a833495d5bc66a60281f3c5d65b08b0a96e0095a7a6998fe5464622d41f68` |
| `tests/test_walk_forward_gate_loop_hook.py` | same | `fcbbafee9656f7df043d97c677b1b751b870d112c02a7718389ce024b973c32b` |
| `tests/test_walk_forward_gate_owner_s104a.py` | same | `b934a1a46490e0ff19641c719aef9624dde44c61c3fe02abf0962ee566b86f59` |
| `tests/test_walk_forward_gate_s99f3.py` | same | `78a1c75a3afef423f9e2a1caebb0b922b23f29c52b57ac9ae029392dc533f470` |
| `tests/test_walk_forward_gate_stats.py` | same | `020e70e0a0b2e5c337b869b2ea2b3e1c81c0b38349e4da230fa99f1c95a12990` |
| `tests/test_why_report_flags.py` | same | `8e9513e9ef9dbe62db22511be617bd93bda62832874af2142d18c1210529195e` |
| `utils/gate_reservation.py` | same | `00ca62c3321c7f3a9c6ffe57cc5c9893cbf6fb289b65895a151ab46f801b6f85` |
| `utils/search_horizon.py` | same | `89ca1243dd2493bea355e446cc844872697d04c7a9af303510e7c54950da46ef` |
| `utils/step1_screen.py` | same | `9116a1edf494607c5019e0a8ccc9d7e4c1d0454fa8c853f449dd853300ad911d` |
| `utils/step2_provenance.py` | same | `0be333441edbc695e328932d35c0fffa0ce4f6a7baa710474812d076df268e91` |
| `window_optimizer.py` | same | `83d1a325c61be4a5f71edbe02d94648b540bee74a248956b507171fb34946e2d` |
| `docs/drafts/item7_v1/crosscheck_s106a/landing_sha256.txt` | NEW | `f9f08efa046849ecb558662a5e1b1494eac3b187ed2be71f48eb47d4cc755a5b` |
| `docs/drafts/item7_v1/READY_ITEM7_CROSSCHECK_20261205.md` | NEW (this report) | take at landing |

## 6. UNVERIFIED and side effects

- **No real gate try under the committed config was run.** The cross-check was proven on synthetic per-draw rows and on
  sandbox tries through `test_once` with the fake wf. A real committed try also needs the real-arm pools (s105a K4).
- **Timing.** The 16-block time (0.78 s per leg) was measured once, by hand, under load. Times for 17-24 blocks were not
  measured; the cross-check is not run there.
- **The settings 16 and `1e-12` are my picks, not the owner's.** 16 covers the committed 8 blocks with room to spare,
  and `1e-12` follows the G19 precedent. Question 1.
- **Apply side.** U3 (`agents/walk_forward_gate_apply.py`) reads `gate_result.json` but does not read
  `signflip_crosscheck`. It only gains a key in the sealed statistics. The apply suite and its attacks are unchanged
  (77 + 1 skip; 169 + 1 xfail).
- **Writes outside my folder: none that I know of.** `find /tmp -newer <my first job file>` lists only
  `/tmp/claude-1000` (the tool's own output) and `/tmp/p02b_*` and `/tmp/run1_prelaunch_20261205/`. Those last two
  are rig probe files from another agent; I made no SSH call. `TMPDIR` was set in every lane, so no
  `/tmp/pytest-of-michael` folder was created by me (none newer is listed).
- **Processes.** Two `nohup xargs` batches (base, after) and one mutant batch ran inside this folder. I waited for each to
  finish (`base_done`, `after_done`, `mut_done` markers). At the end, no process has a working directory in this folder,
  and `pgrep -af s106a` shows only the agent worker running this session.
- Test runs may have sent Telegram reminders (allowed).

## 7. Proposed TODO row text (for the agent editing `docs/TODO_CONSOLIDATED.md`; not edited here)

> Item 7 Lane 1, owner ruling 1 (s105a 3q) built (s106a, 2026-12-05). Report `docs/drafts/item7_v1/READY_ITEM7_CROSSCHECK_20261205.md`. aggregate() now cross-checks both block_signflip p-values (paired, and the sign-flip part of the chance leg) against an independent exact recompute: full enumeration of the 2^n sign flips in integers (stats recompute_signflip_exact), up to config signflip_crosscheck_max_blocks (committed 16; committed geometry has 8). A difference above signflip_crosscheck_tolerance (committed 1e-12) refuses the try (ERROR, reason sealed). Above the max, the sealed record says run=false with the reason. Both keys are required (no code default). Rulings 2 and 3 confirmed as built by s105a (one test added for masked + full release). New suite 43/43; mutants 16/16; all gate suites and W 108/108, G 83/83 equal before and after. Land config and gate code together.

## 8. Questions for the owner

1. **The two settings.** Max blocks 16 and tolerance `1e-12` are my picks. With 8 blocks today every try is
   cross-checked. Keep them, or set others? A lower max only means larger block counts go unchecked, and the record
   says so.
2. **The existing G19 bound.** The binomial recompute still compares against a hardcoded `1e-12`
   (`agents/walk_forward_gate.py:1383-1384`). Should it read the same tolerance setting (a small change in the same
   function), or stay as it is?
