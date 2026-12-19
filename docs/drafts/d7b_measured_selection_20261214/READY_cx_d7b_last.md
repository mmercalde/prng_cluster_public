## Prior record

The clone starts at `b1dee158aa6b6729bf29e903028b273fc0d0cd87` (`git rev-parse HEAD`, exit 0). The searches ran from the clone root. Bash used `shopt -s nullglob` for the path globs.

```sh
rg -n -i '(^|[^[:alnum:]])(d7b|B153|B164)([^[:alnum:]]|$)|measured (proof |suite )?selection|undo-interrupted|completion sentinel' \
  docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* \
  docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/
rg -n 'Step 0|eligible|continuation|package|^## ' \
  docs/drafts/d7b_measured_selection_20261214/attack_inputs/REATTACK_s396a.md
rg -n '^##|\| [1-6]\.' docs/drafts/d7b_measured_selection_20261214/READY_cx_d7b_fix2.md
```

- **ALREADY RECORDED — scope and provenance.** B153 defines the selector scope and full-proof cadence (`docs/TODO_CONSOLIDATED.md:381`). The measured approach and guard-test plan are in `DESIGN_d7b.md:10` and `:83–85`. The earlier build and fixes are recorded in `READY_cx_d7b.md:15–51`, `READY_cx_d7b_fix1.md:9–27` and `READY_cx_d7b_fix2.md:9–27`. The interrupted-run undo hint originates in `docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R3_ALPHA_REPLY.md:16`. B164's listed red and the two d2 hint excerpts are in `attack_inputs/D7B_CORE_REDS_FROM_D2.txt:30–39`.
- **ALREADY RECORDED — F1, F2, F3, M6, M4, M3 and limits M1, M5 and item 9.** `attack_inputs/REATTACK_s396a.md:81–91` lists the nine items, and `attack_inputs/s396a_my_mutants.py:11–22` supplies the mutation edits. The owner's 2026-12-16 10:01 brief authorizes the six fixes and specifies FULL for a removed listed gate. It defers M1, M5 and shipping the manifest and diff in the applied folder. The verification results below are **NEW**.
- Search exclusions were the host outside the clone, SER8 archives, the private repository, other project files and the d2 log text beyond the supplied excerpts.

## Fixes

| Item | Code and test evidence |
| --- | --- |
| 1 · F1 | `scripts/proof_record.py:559–566` masks the invocation's temp root and the one generated `step0_trse_repair_*` path component in the undo hint. The B164 tail in `scripts/proof_main_reds.json:78` retains the entire suffix through `step0_landing_refresh_T1`, from `attack_inputs/D7B_CORE_REDS_FROM_D2.txt:33–35`. The T2 attack and the direct suffix guard are at `tests/attack_s396a/test_s396a_attacks.py:45` and `tests/test_proof_select_measured.py:197`. The two original d2 hints still match at `tests/test_proof_select_measured.py:155`. |
| 2 · F2 | `scripts/proof_record.py:39–44,453–468,569,583–588` captures continuation lines from each gate through the next row or the final summary, including empty lines and indentation. Exact signatures include the continuation. The B164 tail matches the recorded first line and the selector separately compares the continuation in BASE and NEW. A mismatch adds a FULL reason and prevents a shared main-red verdict at `scripts/proof_select_measured.py:381–393`. The supplied test at `tests/attack_s396a/test_s396a_attacks.py:54` places its extra line after HYGIENE, so it exercises the final passing gate's continuation. Its expected escalation is correct. The new guard at `tests/test_proof_select_measured.py:207` tests matching and differing continuations on the listed failed gate before the next row. |
| 3 · F3 | `scripts/proof_record.py:108–116,456–499,515–540` retains names from Step 0, named gate batteries, d1 gate rows and pytest JUnit. `scripts/proof_select_measured.py:374–390` reports a missing listed gate as `gate removed`, adds a FULL reason and omits the improvement. When NEW passes, the listed check must be present and have passed. A skipped check adds a FULL reason. The runner escalates at `scripts/proof_select_measured.py:538–548`. The replacement-gate attack at `tests/attack_s396a/test_s396a_attacks.py:64` accepts either half of the required outcome. The new guard at `tests/test_proof_select_measured.py:223` checks both the exact removal reason and the absence of an improvement. The existing G3 pass control and the new unnamed and skipped controls are at `tests/test_proof_select_measured.py:133,248,259`. Named battery parsing is covered at `tests/test_proof_record.py:273`. |
| 4 · M6 | `scripts/proof_record.py:585` requires the signature and failure counts to match before comparing the zipped entries. `tests/test_proof_select_measured.py:233` adds a NEW red that sorts after a listed red while preserving the suite count and requires FULL. |
| 5 · M4 | `scripts/proof_select_measured.py:253–257` rejects a map with `eligible: false`. `tests/test_proof_select_measured.py:590` starts with a valid map, changes only eligibility and updates the artifact manifest and trusted hash. The eligible map loads and the ineligible one raises at the eligibility check. |
| 6 · M3 | `scripts/proof_select_measured.py:287–292,314–320` uses BASE directory names as well as module stems. `tests/test_proof_select_measured.py:400` adds a test whose stem collides with a BASE package directory and requires the shadow reason and FULL. |

## Verification

I ran the three named s396a regressions before editing, using `python3 -m pytest -q tests/attack_s396a/test_s396a_attacks.py -k EXPR`, where `EXPR` was the three exact test names from the brief joined by `or`. The command exited 1 with **3 failed, 5 deselected**. After the pass I ran the same target and expression with `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''` and `-p no:cacheprovider`. It exited 0 with **3 passed, 5 deselected**. `sha256sum tests/attack_s396a/test_s396a_attacks.py` exited 0 and returned `55c6cddf87d1efb323a1b9a985644d9cc82b9fe9dd2992f5a4f55bf802403536`, consistent with the supplied attack's hash record at `attack_inputs/REATTACK_s396a.md:33`.

Each pytest row was run with `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' python3 -m pytest -q -rs -p no:cacheprovider TARGET`.

| Target or command | Exit | Result |
| --- | ---: | --- |
| `tests/test_proof_select.py` | 0 | 287 passed |
| `tests/test_proof_record.py` | 0 | 19 passed |
| `tests/test_proof_select_measured.py` | 0 | 34 passed |
| `tests/attack_s387a` | 0 | 10 passed, 1 skipped |
| `tests/attack_s389a` | 0 | 2 passed |
| `tests/attack_s396a` | 0 | 8 passed |
| `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' TMPDIR=/tmp python3 tests/d7b_mutants_driver.py > /tmp/d7b-last-mutants.jsonl` | 0 | 57/57 caught, including 51/51 from the original build and the first two fix rounds |

The driver ran the listed test once per mutation and once after restoring the source, in isolated copies under `/tmp`. The six new mutations are at `tests/d7b_mutants_driver.py:102–121`. Every mutated run failed the intended assertion. The six restored runs each passed.

| Mutant | Guard | Mutated run | Restored run |
| --- | --- | --- | --- |
| 52 · F1 · Mask the whole undo path | `tests/test_proof_select_measured.py:197` | Exit 1, 1 failed. The stable suffix disappeared. | Exit 0, 1 passed |
| 53 · F2 · Drop continuation lines | `tests/test_proof_select_measured.py:207` | Exit 1, 1 failed. The parsed continuation was empty. | Exit 0, 1 passed |
| 54 · F3 · Bypass the removed-gate guard | `tests/test_proof_select_measured.py:223` | Exit 1, 1 failed. The removal reason disappeared. | Exit 0, 1 passed |
| 55 · M6 · Remove signature length equality | `tests/test_proof_select_measured.py:233` | Exit 1, 1 failed. The added red yielded no FULL reason. | Exit 0, 1 passed |
| 56 · M4 · Remove the map eligibility check | `tests/test_proof_select_measured.py:590` | Exit 1, 1 failed. The ineligible map loaded. | Exit 0, 1 passed |
| 57 · M3 · Ignore BASE directory names | `tests/test_proof_select_measured.py:400` | Exit 1, 1 failed. The package shadow selected NARROW. | Exit 0, 1 passed |

The live B1d test `test_break_b1d_live_trace_of_trivial_pytest_suite_is_complete` skipped at `tests/attack_s387a/test_s387a_attacks.py:84`. The ptrace probe below exited 1 with `PTRACE_TRACEME: Operation not permitted`. `wc -l /tmp/d7b-last-ptrace` exited 0 and counted zero trace rows. That blocks fresh traced calibration here for `tests/test_switch_check.py`, `tests/test_registry_ll_register.py`, `tests/test_why_report_flags.py`, `scripts/todo_landing_check.py` and script-form `tests/test_s172_admission_stall.py` (`READY_cx_d7b_fix2.md:45`).

```sh
strace -f -ttt -yy -x -s 65536 -o /tmp/d7b-last-ptrace \
  -e trace=%file,%process,mmap,fchdir,recvmsg,recvmmsg,io_uring_setup,pivot_root,mount,setns,unshare \
  -- /bin/true
```

The live G3 landing pair for `tests/test_step0_trse_repair.py` remains unavailable in this clone. `git cat-file -t cbcfb00` and `git cat-file -t f8bedee` each exited 128. `mountpoint /mnt/scratch` exited 1 with the path absent. The mounted `tests/test_benching_switch.py::test_snapshot_detects_a_write` and d2 L-kill environment were exercised through supplied excerpts in the named suites. `attack_inputs/REATTACK_s396a.md:44–57` records the lead's live comparisons on VM101. A qualifying main map and live calibration remain open for the lead's proof rerun (`DESIGN_d7b.md:83`, `READY_cx_d7b_fix1.md:43–45`).

## READY

- **Unnamed results.** When a supported script form supplies only summary counts or names failures only, a listed BASE red followed by NEW pass produces a FULL reason that check names are unavailable. This includes the configurable summary/failure form, summary-only gate batteries and the landing check's one-line pass form. Named batteries establish a complete gate roster against the summary and use separate aggregate counts for mutants. See `scripts/proof_record.py:432–444,471–490` and `scripts/proof_select_measured.py:384–390`.
- **M1.** Step 0 sentinel agreement remains untested in isolation (`scripts/proof_record.py:465`, `attack_inputs/REATTACK_s396a.md:89`).
- **M5.** The tail match's leading space remains untested in isolation (`scripts/proof_record.py:588`, `attack_inputs/REATTACK_s396a.md:90`).
- **Item 9.** The applied package again lacks its own manifest and diff at the paths listed in the manifest. This pass provides both as separate handoff files in the clone. They ship in the folder next time under the 10:01 owner ruling.

`package_cx_d7b_last.diff` is cumulative against `b1dee15`. Its payload includes all 28 fix-round-2 paths, the three supplied s396a inputs and this READY. `python3 /tmp/d7b-last-package.py` checked the patch against the touched preimages from `b1dee15` in scratch. `git apply --check` and `git apply` each exited 0, and 32/32 applied files matched the clone in content and executable mode. The apply logged three trailing-whitespace warnings in the preserved d2 inputs (`attack_inputs/D7B_CORE_REDS_FROM_D2.txt:16,25` and `inputs/summary_BASE.txt:237`). `sha256sum -c docs/drafts/d7b_measured_selection_20261214/SHA256SUMS_cx_d7b_last` exited 0 with 33/33 matches. The manifest lists the full hashes of this READY and the cumulative diff alongside the payload hashes below.

| Payload file | SHA-256 |
| --- | --- |
| `.gitignore` | `b7647a27ac43022b7f0760975ca81adab3d11e20673b8fde3f29e49258981446` |
| `docs/drafts/d7b_measured_selection_20261214/DESIGN_d7b.md` | `f346409f8c4393de15d8369bd0ed455611d6b93e6432b1ba302fef2d3fbd9b80` |
| `docs/drafts/d7b_measured_selection_20261214/READY_cx_d7b.md` | `8550bc18e5f8b9dced9e98f9565852cf06c393e99660b81cf6ceb6876bebd514` |
| `docs/drafts/d7b_measured_selection_20261214/READY_cx_d7b_fix1.md` | `f9802388f52c22cb78458a91372fc673c7e444a35222340a91b9509c7e87778a` |
| `docs/drafts/d7b_measured_selection_20261214/READY_cx_d7b_fix2.md` | `3e6628ee663c6cf88dd385a5824ed840a2c5cbb9be5cb67a76c92cc327c708e3` |
| `docs/drafts/d7b_measured_selection_20261214/SHA256SUMS_d7b` | `4728826f6425775959747dbe29c21c053a75d873a093266aed76a6db030c06fd` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/ADMISSION_STALL_MAIN_RED.txt` | `45bcf77f754ed6af8364e2c612d1393c8ace20446df267760a8389aaea9c0fa9` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/ATTACK_s387a.md` | `ba8bf3d8871cfcc0cfbfabbc4bda17b1d891fd96e8b8e4ee36d81d0a427e6eb1` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/D7B_CORE_REDS_FROM_D2.txt` | `05b514b78bb4a2013fb99697013771a075fb3a33c88d640b50cb95caa49dca6d` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/REATTACK_s389a.md` | `a742d1b3c8a09ebdd17c8f0c31b0e8c47d85852306fc176a91c8f86e29e019cd` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/REATTACK_s396a.md` | `cb6be43f839cd3a0a52b426642ef9c0cad2f02e2b4addb51fb464a79a4ef45c6` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/s396a_my_mutants.py` | `6f36395fdbb03cb4ab8fe5c4f4fc1737184d9c5f212e1ffac707b93d4cd7f8d6` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/test_s387a_attacks.py` | `cacfa140ae711f965d17618c01c3ec651ee192b2d4f941f0b85c9aa4b38bba6c` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/lane.sh` | `e78cc06d04ccd34ba4b955993d1e7293e6ec290bdd9b5d8800693f4a8e484837` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/run_lanes.sh` | `41c69141b2a023ae3f6698190c793c7338df43b79e00b786b9e5202deedc1f9e` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/suite_list.txt` | `bfb33f980b3a8596b59419929e60335eecd1bad42b5832dad336042669f7dbed` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/suite_list_scripts.txt` | `a915f0251ccb021b903c671988ef106f87951975105805e29a65b240f005f465` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/summary_BASE.txt` | `b740e2dc2ff4a4867d2806829106ddda7569cb5d83cff34f2ba419373e7c49ae` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/summary_NEW.txt` | `40a6bd7ec1fad3e0a53d282e2a14676f595a4ec33725f51342f5f94846ab225a` |
| `scripts/proof_main_reds.json` | `4b72d3a3b6ae5590d06dfa298b4760dc924c7e902763f659402d0c2e6599f741` |
| `scripts/proof_record.py` | `fc690853088cc522a1101076a48ac60a5bd819ba0032ba1e3ed30e82977bfb30` |
| `scripts/proof_recorder/sitecustomize.py` | `880e162cf388f60576e0a5077b6f3584025807f88a0f191d91a9876023f2dc1d` |
| `scripts/proof_select.py` | `01f834ea636920db36d8fe2c588fcb3d9e547f03f1b7d79f89315f53d42e1e56` |
| `scripts/proof_select_measured.py` | `a157573b9003a8f1f17226ba08edd514d5699aac2bcd6c8701c00928f07dd103` |
| `tests/attack_s387a/test_s387a_attacks.py` | `c2cd7c8cc9f07b1893406c934e70124e74eb357db332ade4cf10d2f861002c6c` |
| `tests/attack_s389a/test_s389a_attacks.py` | `cf9e88370354631debfde405af287067f1493d9ca02e92e9fcadf0dab51feb64` |
| `tests/attack_s396a/test_s396a_attacks.py` | `55c6cddf87d1efb323a1b9a985644d9cc82b9fe9dd2992f5a4f55bf802403536` |
| `tests/d7b_mutants_driver.py` | `4b8e1a28737c5996d9b2ab1a212e44e2784c53b8faee5086cdb3fc8c300308e3` |
| `tests/test_proof_record.py` | `4c37e1ac8909e234fc92e235a78154e17bff832dff77e2077264a5dc927e0bcc` |
| `tests/test_proof_select.py` | `a35c1d5e05488710eb9436e16a28ec3f1a4a4dd3d280a412a517c70cb82ddf05` |
| `tests/test_proof_select_measured.py` | `733a10c1b00abcafa783f204dde52bdd99167ab6bfd33bc5a9b33f85ee9a86b6` |
