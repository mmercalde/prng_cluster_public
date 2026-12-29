# Step 1's rows, R4, `687041e66c77a32e`: the 14 red files of SER8, one by one

Launcher, 2026-12-29. Run `~/tfm_proofs/rows4-687041e6` on SER8, base `fb42120`, tree `d8cdeca2521e`, 11:03 to 11:21 AM, processor only, no kill. 52 files: 38 green with main's counts, 14 red, each red a second time alone in a fresh clone (`OUT_RED`).
"Main" is the full run `~/tfm_proofs/full-e305c19` of 12-28, 9:01 PM to 12-29, 1:54 AM. None of the five programs of this package has changed on main since then.
Compared by the names of the failing cases or gates. Folder names, random ids, times and the order inside a set of names do not count.

**Result: 12 as main. Two carry Gate 22, which counts changed files that are not committed: `test_s172_phase4_coordinator`, green on main, and `test_s172_phase5_d1_engine`, red on main for ANOTHER reason. No red shows a fault of a program of this package.**

| # | File | Fails here | Main | Log here, first / second | Log of main, first / second |
|---|---|---|---|---|---|
| 1 | `test_chapter1_p0_corrections` | 8 of 12 checks green; "clean control: bayesian did not reach run_bayesian_optimization" and two planted faults that do not reach it | the same | `db56198983455a47` / `3cf4fecf9ff7c9f4` | `9e6c5f788f3e3e46` / `4097d23ff676bf17` |
| 2 | `test_hash_policy_b1_b6` | 1 of 12: `test_ENC_text_mode_parity` | the same | `5e146b0683dd90df` / `0edd2bbb5b65323e` | `510c2618aadbdf19` / `82a87216a4f19251` |
| 3 | `test_pwc_backup_stage3` | 9 of 14 gates pass; G-MINER-SUBTREE, G-MINER-DEFS, G-WO-FUNCS, G-MANIFEST, G-WATCHER-FLEET, and the planted faults that rest on them; 22 lines | the same 22 | `d5e2bc1be0461bc1` / `b4a3ec290471888f` | `9a3e1714a32fb413` / `a45fc572fd13ac17` |
| 4 | `test_s172_d6_2_checkpoint_reconciliation` | 29 of 31; G-RESUME-INTEGRATED, G-MISSING-STUDY | the same | `3e20c61589c03c3e` / `af55b1df3a1441e7` | `3daf10938d9507c6` / `2edcd6d464fd389b` |
| 5 | `test_s172_miner_seed_start` | G-HOP, G-R2-ENDS, G-R5-ROUTES, G-E2E: SER8's clone has no draw pointer (`PointerResolutionError`) | the same | `02d21d3df1cd9bc4` / `95d2aa1b01c06135` | `1bc3a67a5df2b80a` / `d3588b7d34f0fb85` |
| 6 | **`test_s172_phase4_coordinator`** | 62 of 63; Gate 22, "unexpected changed .py files": the package's own files, not committed | **green, 63 of 63** | `764d3738e5741495` / `509da30ee9bf1efd` | `a43ca609764173e1` |
| 7 | **`test_s172_phase5_d1_engine`** | it calls number 6 first (`:1270`) and stops there, at Gate 22 | **red for another reason:** the next call (`:1271`) wants "17/17 gates green" of `test_s172_phase3_worker`, which prints 18/18 | `0e1b9687ec7782d9` / `850f2c06365d05e0` | `a6e9a281943d6816` / `66b69a36e47ff9bc` |
| 8 | `test_s172_phase5_d3_5_finalizer` | 59 of 60; F31, "finalizer failure propagates through optimize_window" | the same | `345c2962edaba597` / `bbc22f5f78323d64` | `839b99c90d7e9a1e` / `b0e412a4a3ed4b4c` |
| 9 | `test_s172_phase5_d6_production_adapter` | 0 of 9; its made-up trial lacks `window_anchor` and `generator_phase` (`MinerMetadataError`) | the same | `e7e9dff589af988c` / `a1795a20c3f0eedd` | `a6927df363b7b505` / `ea199929e8556537` |
| 10 | `test_s172_phase6_p05_dataset_authority` | 25 of 37; no draw file and no pointer in SER8's clone | the same, line by line | `8228ac78935d51f2` / `a15d8715d339717d` | `d56425a1d15a374b` / `4512866012894719` |
| 11 | `test_s172_run4_routing_patch` | 25 of 26 by its last line; G-ALLOWLIST-EXACT, the same four names in another order | the same | `f42815d3921bd3bd` / `37f5a3bcfd154c32` | `74259e5ad62b55dc` / `9bce2d2deeee9e92` |
| 12 | `test_s172_window_anchor_brief_i` | wants an NVIDIA card ("no CUDA-capable device") | the same | `55497b6f7ccf8800` / `b16f233584cd837b` | `dd6c7bc2f07cf73e` / `3ddaea3554be3a3a` |
| 13 | `test_seed_domain_cursor_amendment` | 36 of 41; no draw pointer in SER8's clone | the same, 36 of 41 | `7cbad604ac1605ee` / `9b2b4a160e4fbc3b` | `08206ce129e4736d` / `2032ae59b86f891a` |
| 14 | `test_step1_search_record_stage1` | 82 failing lines; no draw pointer in SER8's clone | the same 82 | `7db027a220349027` / `e189bfa65fb55699` | `e3d4e9eab2850ce3` / `4fce09c3c6252d69` |

## What this record does not show
- Numbers 5, 10, 13 and 14 cannot reach the parts behind the missing draw pointer on SER8, with the package or without it. Number 12 needs a card. For these parts SER8 says nothing about the package.
- Numbers 6 and 7 can only be judged fully on a commit. FINISHER: both once on the landed commit; 6 should be 63 of 63, 7 should be red as main, at `:1271`.

**A correction of mine:** my board said several times "13 as main with the same failing lines". Right is 12; number 7 is red on main too, but with other lines.

The full list of failing lines, made by a script that only reads the logs, is beside this page: `ROWS_R4_RED_LINES.txt`.
