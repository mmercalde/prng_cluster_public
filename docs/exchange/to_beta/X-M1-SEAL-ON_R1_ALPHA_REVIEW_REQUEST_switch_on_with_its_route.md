# X-M1-SEAL-ON R1: Alpha review request. CODE review before commit: the seal-time check (M1 items 52 and 53) lands ON, and `create --real` supplies its setting to the real stream's folder

## Prior record
**Searches by the lead** on main `e305c19`, 2026-12-28, scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/WATCHER_POLICIES_REFERENCE.md docs/exchange`, `grep -rlE`: `grade_draw_time`; `create --real`; `samefile`; `STREAM_SETTINGS|stream_settings` (no document); `made.up stream|_made_up_stream`.

| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-ITEM52_R3_BETA_REVIEW.md` | no LIVE objection to the check, off; Q1 and Q2 THEORETICAL: folders compared by spelling, a read error on a marker, the marker not in the record | ALREADY RECORDED (`DEFERRED.md:84-85`); closed here, because "on" brings them nearer |
| The owner, 2026-12-28, 6:33 PM | "Prepare the landing with the seal-time integrity switch ON. ... Ensure that enabling the functionality in main also results in the intended configuration being supplied when the real workspace is created. Do not introduce another configuration mechanism or duplicate existing functionality. Beta will inspect the actual implementation and configuration route. This does not authorize starting real-draw operation." | the order |
| Row B238 (M1 item 16), `docs/exchange/to_beta/X-M1-ITEM16_R1_...md` | `create --real`, the real stream's folder may be another one than the checkout | ALREADY RECORDED; one step added |
| `scripts/stage_release.py`, item 6's `_write_new_file` | writes a whole new file, never over one | ALREADY RECORDED; used as it is |

Nothing CHANGES A RULING. **Not searched:** other hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** A new thread, because `X-M1-ITEM52` has used its three rounds. Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`; main has documents only behind it.
- **Under review:** `package_item52_53_on.diff`, sha256 `c872a0bfd5671fa46f7ac3d92efb382fba95cce6729208e6aa690138c6b7827d`. New against the form that you read as R3: `chapter_13_diagnostics.py` (`_made_up_stream`, `stream_draw_times`), `scripts/make_loop_workspace.py` (`stream_settings`, `create --real`), the one word in `watcher_policies.json`, tests. `pool_contract.py` is as you read it.
- **Review clone:** `/mnt/scratch/beta_copies/item52-r4-20261228` (tree `37f1093777a139cd0e41a4e1cf9bc76bfeb55037`); the package beside it, `.diff`; what is new alone, `/home/michael/tfm_inbox/vm/lead_20261224/s961_in/delta_since_item52_r3.diff`; the logs, `/home/michael/tfm_inbox/vm/lead_20261224/s950_seal/logs/`.
- **Boundary:** main is for READING only (the owner's permanent rule, 2026-12-28, 7:56 PM): no program, test or probe is imported or run from main's folder or with main on the program path; every run happens in a scratch copy, with its output there. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`. Made-up draws and folders only; no `create --real` against a real `configs/real_stream.json`, no `--loop` on a real folder, no training, no pipeline step, no card, no rig. `tests/test_hash_fields_b7_b9_b10_b11.py` only with `--only <gate>`: whole it has filled 6 GB of memory.
- **Who did what, all Claude:** s950a wrote it; its job ended at its memory limit in its last tests, after the code was whole, so it left no READY page. The lead read the whole delta and ran the tests below. s961a read it without having written it: BREAK 0, GAP 2, NIT 7, `/home/michael/tfm_inbox/kr/s961a/docs/drafts/m1_seal_on_read_s961a/ATTACK_s961a.md`, with the two tables `who reads and writes in the stream's folder` and `who meets the check`. Its two corrections are in as it tried them: the refusal says what to do, and one test for a stream in the source checkout. The lead then corrected three sentences of help and docstring. That last step, `/home/michael/tfm_inbox/vm/lead_20261224/s950_seal/delta_last.diff`, has been read by nobody but the lead.

## What changes, and the route of the setting
1. **`grade_draw_time.mode` is `on` in main's `watcher_policies.json`.** Chapter 13 reads it, as before, in the folder of the stream whose sealed ledger it grades, with the draw times of `configs/scraper_6p2.json` there.
2. **The route.** `make_loop_workspace.py create --real` compares the clone's two files with those in the stream's folder before anything is written, and lays them there, by item 6's writer, where they are absent. The same bytes there: nothing to do. Other bytes, or a file or folder that cannot be read: refused by name, nothing copied. The stream's folder is the source checkout itself (`os.path.samefile`): nothing is copied, main's own files are read. No new file, key, option or program.
3. **A practice or replay stream** stays free by its own marker. The two folders are compared by `os.path.samefile`; a path that leads nowhere frees nothing. A marker that is there and cannot be read stops before the grader, nothing final is written, and a later look grades. The record names the marker by its sha256.

## Questions
- **Q1, the route.** With "on" in main, is there a supported way in which the real stream is graded without the check and without a word: a workspace made before the landing, one made after it, a stream in main's own folder, Chapter 13 by hand?
- **Q2, the copy.** Does any other program act differently because the whole `watcher_policies.json` now lies in the stream's folder? Can `create --real` leave half a file, overwrite one, or leave the two files in disagreement?
- **Q3, practice and replay.** Are they graded as before, but for the marker's sum? Does a real stream meet a new stop, or is one freed?
- **Q4, the owner's question.** Does this package bring in a temporary limitation, a duplicate function or an unnecessary performance restriction, or a stop that keeps TFM from operating by itself? s961a names one point: `create --real` compares the WHOLE policy file, though Chapter 13 reads one block of it there, so an unrelated landing makes the next `create --real` need a hand step (limit 1). The loop never runs `create`. We left it whole, because the copy is whole; would you compare the one block only?

## Limits
1. **The stream's copy is a copy.** main's `watcher_policies.json` changes with many landings. A second `create --real` is then refused by name (`STREAM_SETTINGS_DIFFER`) until a person has put the stream's copy right, and the refusal says how, without a moment in which the file is absent; a workspace that is there goes on with the copy it has, and each grade's record names that file by path and sha256. The check itself is not switched off by it. The other way round holds too: a later "off" on main does not reach a separate stream folder.
2. The two files stay in the stream's folder when a later step of `create --real` fails; the next try finds the same bytes.
3. Grading by hand in an ordinary checkout, on main's own ledger, meets the check too: that is meant.
4. A read error on a LINK that stands for the ledger folder itself, limit 1 of `X-M1-ITEM52` R3, and its limits 2 to 5 hold.
5. An object named `loop_workspace.json` that cannot be read, lying in a real stream's folder or two folders above its parent, now stops that stream's grading by name; it never frees it. No layout of ours puts one there.
6. The landing of this package starts nothing on real draws: `loop_real_mode` is off and `configs/real_stream.json` does not exist.

## Tests (VM101, processor only, made-up files)
The rows `last_*` ran on exactly this package. The others ran on the form before the last step (`package_form1.diff`, sha256 `ff8c5052325699f2b06140feb90e14ae25a02e027e3ab7e758226a2bbb739eb4`), which differs from it in one refusal's words, three sentences of help and one test.
| Run | Result |
|---|---|
| `approval` | 248 passed, 4 warnings |
| `attribution` | 1 passed, 28 warnings |
| `b136` | 210 passed, 4 warnings |
| `b161` | 52 passed, 8 warnings |
| `b179` | 13 passed, 4 warnings |
| `c13err` | 180 passed, 4 warnings |
| `create` | 9 passed, 4 warnings |
| `h7_base_B10_ALL8ROLES` | 1/1 gates PASS, 10/10 mutants KILLED; peak 140 MB |
| `h7_base_B11` | 1/1 gates PASS, 1/1 mutants KILLED; peak 28 MB |
| `h7_base_B7` | 1/1 gates PASS, 6/6 mutants KILLED; peak 372 MB |
| `h7_base_B9` | 1/1 gates PASS, 1/1 mutants KILLED; peak 315 MB |
| `h7_base_B9_PATHS` | 1/1 gates PASS, 11/11 mutants KILLED; peak 1773 MB |
| `h7_base_B9_SOURCE_KINDS` | 1/1 gates PASS, 6/6 mutants KILLED; peak 1058 MB |
| `h7_base_ENC` | 1/1 gates PASS, 6/6 mutants KILLED; peak 3334 MB |
| `h7_tree_B10_ALL8ROLES` | 1/1 gates PASS, 10/10 mutants KILLED; peak 143 MB |
| `h7_tree_B11` | 1/1 gates PASS, 1/1 mutants KILLED; peak 28 MB |
| `h7_tree_B7` | 1/1 gates PASS, 6/6 mutants KILLED; peak 373 MB |
| `h7_tree_B9` | 1/1 gates PASS, 1/1 mutants KILLED; peak 314 MB |
| `h7_tree_B9_PATHS` | 1/1 gates PASS, 11/11 mutants KILLED; peak 1769 MB |
| `h7_tree_B9_SOURCE_KINDS` | 1/1 gates PASS, 6/6 mutants KILLED; peak 1058 MB |
| `h7_tree_ENC` | 1/1 gates PASS, 6/6 mutants KILLED; peak 3351 MB |
| `histories` | 257 passed, 4 warnings |
| `item54` | 74 passed, 4 warnings |
| `k3` | GATES 18/18 PASS; CONTROL FAIL (1); exit 1 |
| `k3_base` | GATES 15/15 PASS; CONTROL FAIL (1); exit 1 |
| `lane_a` | 41 passed, 0 failed |
| `last_create` | 10 passed, 4 warnings |
| `last_cycle_52_53` | 9 passed, 169 deselected, 4 warnings |
| `last_k3_KE10` | GATES 1/1 PASS; CONTROL PASS (0) |
| `last_k3_KE11` | GATES 1/1 PASS; CONTROL PASS (0) |
| `last_k3_KE12` | GATES 1/1 PASS; CONTROL PASS (0) |
| `last_real_mode` | 83 passed, 4 warnings |
| `proof` | 287 passed |
| `proof_base` | 287 passed |
| `random` | 34 passed, 4 warnings |
| `real_cycle` | 178 passed, 4 warnings |
| `real_mode` | 83 passed, 4 warnings |
| `streams` | 33/33 gates pass |
| `u3` | 335 passed |

`k3`: its control KX0 is red with the same text on the base. `h7_*`: `test_hash_fields_b7_b9_b10_b11`, one gate at a time, on the package (`tree`) and on the base. Not run on this form: the other tests that name a changed file; they belong to the landing proof.

## Logs, sha256
- `approval.log` `e2995d67023b2e2c33f80d901ddb1117e206a059006e17084aa958adb47df326`
- `attribution.log` `9a649614565af331975093e7e6fd9a17fbf0b5036ce6fbf8c7664f696eefca08`
- `b136.log` `e2fac73363b3b5ab5c5fa2dae8f3b2bf13d8f0aafd31e74ad3d2dc71fc1dc262`
- `b161.log` `a458d47fff1163e71592cf4dbfc6822bebfcc714401dbd2009af4c0575078827`
- `b179.log` `28503e9c3db3a7acf0c283773ab6953ec6f48102e52cb0ecf9bd4826505fac52`
- `c13err.log` `e6e3e78731a21f6ef5f956cbf4d253d2fef12be17a5bbbdd053cbbd3f1ba98ea`
- `create.log` `fa9cc1d3d7efb739b6e93f3e2ab096aa1c6d98ba3220e6d49befd4f8016c7924`
- `h7_base_B10_ALL8ROLES.log` `605332641668fbe97a5ddf3ed82910bc907bb9d8121ef1d0bf9b884e46e0f643`
- `h7_base_B11.log` `16b75538349bf896be708604eca6a5d74d98a074b47773ba67808fb42818baa9`
- `h7_base_B7.log` `32c26cb4d600ff165edd6eae2ca42deabc509304519eba8471f705e1082ee743`
- `h7_base_B9.log` `123ae0980c166e93270634100df3145c995f1f86e63dc3c82542703741c4cec4`
- `h7_base_B9_PATHS.log` `c3d84d7bd4fc9271f0e6182c25e487d34bb30d3f44b821abdbc63f97b01b6d1b`
- `h7_base_B9_SOURCE_KINDS.log` `2470df427baa35521af12b709dc699b41e045a40a1fbe0210bb2a859ed5ab18e`
- `h7_base_ENC.log` `d9f99af2c72882352ec141f31ac879ecbfaa5696e3b78aff5c5c696263525ef8`
- `h7_tree_B10_ALL8ROLES.log` `c8646f4768d1916a53fdc9762c550a744695bac079726e7ae9b7121e45302a71`
- `h7_tree_B11.log` `0150fbc0177bbde63c29c7994a8a3af1d77a0239561b750d836705ee41679fb5`
- `h7_tree_B7.log` `f73fe973f168726e6ad019028b73fa15cd222a5937870f4e765c5e2ab2d128e9`
- `h7_tree_B9.log` `7b338c267ab3c4a4575e8b99b5799604204116d0d3612e02bad0c252a5df41b8`
- `h7_tree_B9_PATHS.log` `73cd6d561290f8f8d4894a99bf20773a0ecff94863e8f6ca49d89c0974b48691`
- `h7_tree_B9_SOURCE_KINDS.log` `e58677d84904d8bc2501a76553a0bb4a4abf3254b34a3c8c8191b994d8599999`
- `h7_tree_ENC.log` `a47734f5a7e674a8b876ed32fc114f3c6a1c59cd46445c4827fa6a0df4c5dbe8`
- `histories.log` `8ad70914b349ecd58cbbf3ec44949cfb708d96cb6577b5d23081bcb0b1323156`
- `item54.log` `43341e4770384e0dda51eae47da3fb2408fa5f26c7213ad01dda38c1968a9972`
- `k3.log` `ab128f371f75172a24a076dd7c97a041370fd8e6a5ca1872c68034170dd25845`
- `k3_base.log` `c183b050cc62c94be44e98cb083ffc2faaa04f8c859112dad495c11ceedaa603`
- `lane_a.log` `d1631d24dedf53f3a1441d54f95089406fef11bf1a00460eeac6f1f5bfbff052`
- `last_create.log` `34887a5b5b8c5e1ae0ab4eca964d2ddb644d28b765ece773bcb30162bf899028`
- `last_cycle_52_53.log` `ee0f6bd9dd97861c8ace9386716ffd59dd1de485006796ee54134e5ff846826b`
- `last_k3_KE10.log` `6ee95267737875f5b762c23ddac51082a7db6089488cdecfe0ff9a34a50e492d`
- `last_k3_KE11.log` `c418ba3659cb0f2ae7b53fb02f17c19c7c77074891fed7b4b1d4c34875e4b35e`
- `last_k3_KE12.log` `e2b392d9766526f2ec26b27d51e9561b9e4085b2974ab8b0d5c340d37688b5a2`
- `last_real_mode.log` `3c7caeaa61c05ddd6b6f9fac770170071fd9edd137a318ceb0de3f725c2e145d`
- `proof.log` `1af19123d684134f49052202e17afd1e9c88c405a8531e2a2fe6a998d983db8f`
- `proof_base.log` `0dade83addb97db61f2c15a792205f619dd566074d8f19281b058bac9b64528d`
- `random.log` `d5450e9c0e9eab57bbc934a5d53090d227bfe5edea279e3690a098e7ffef9d3c`
- `real_cycle.log` `63a36fb20ebf01682328df99a194c0929fdab00e97bd18d7939af73e31cfc342`
- `real_mode.log` `83c357cfd9a11a1a6384b6c58005f993cb9f86fc425704a0ba619988835df63e`
- `streams.log` `087373f376cef7b04522a25b669cddf27eedc1c133285361286c77030a0170ab`
- `u3.log` `a14df9535b85a990718cec47b0e61fc0e986dde468ea4bf5014f774da8c82598`

This package measures no hit rate.
