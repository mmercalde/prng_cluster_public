## Prior record

- From the clone root, `rg -l -i 'proof_select_measured|measured suite selection|\bB153\b|\bB164\b|test_registry_ll_register|test_benching_switch|test_s172_admission_stall|cbcfb00|f8bedee' docs/{PROJECT_FILE_CATALOG.md,TB_RULING_*,TB_RULING_REQUEST_*,PROPOSAL_*,CHAPTER_*,*_AUDIT.md,TODO_CONSOLIDATED.md,BACKLOG.md,LEADS.md,exchange/} | sort` exited 0 with 23 matching files. The host beyond the clone and scratch, SER8 archives, the private repository, and project files outside the clone were outside the search.
- **ALREADY RECORDED.** The proof scope and d7b succession are in `docs/TODO_CONSOLIDATED.md:381`, `CLAUDE.md:332–368`, `docs/PROOF_CORE_LIST.md:3–33` and `DESIGN_d7b.md:27–42`. Fix round 1 records B1–B6 and G4–G5 in `READY_cx_d7b_fix1.md:9–41` and cites the original s387a findings. The registry baseline is recorded at `docs/TODO_CONSOLIDATED.md:173` and `docs/exchange/to_beta/X-HASH-POLICY_R2_ALPHA_REVIEW_REQUEST_code.md:192`. The benching baseline is recorded at `docs/drafts/step5_b94_20261210/READY_s253a.md:102` and `docs/exchange/to_beta/X-B94-COMPARE_R3_ALPHA_REPLY_step5_failed_family_package.md:184`. The earlier admission-stall repair and later timeout are recorded at `docs/LEADS.md:355`, `docs/exchange/from_beta/X-MINER-STALL_R1_BETA_REVIEW.md:86–110` and `docs/exchange/to_beta/X-PWC-STAGE2B_R1_ALPHA_REVIEW_REQUEST_real_world_scope.md:256`.
- **ALREADY RECORDED.** The new attack observations are B4b, GAP-T, B6b, GAP-G4env and GAP-2 in `attack_inputs/REATTACK_s389a.md:123–184`. The G3 manifest contract is at `tests/test_step0_trse_repair.py:673–708`. B164's gate and tail are supplied in `attack_inputs/D7B_CORE_REDS_FROM_D2.txt:31–39`.
- **CHANGES A RULING, owner 16:46 and 17:15.** The fix-round-2 brief authorizes gate plus stable message matching, listed BASE reds cleared in NEW, the actual `Fail: ` prefix, selection for an import shadow, and FULL for a timed-out recording where the map is required. These amend the previous comparison and new-test rules in `READY_cx_d7b_fix1.md:18–25` and `DESIGN_d7b.md:40–42`. The owner accepted the existing `<pytest-tmp>` placeholder.
- **NEW.** This round adds the isolated G3 gate replay, the timed-out tracing fixture, live classification of the local benching diagnostic, the two B164 replays and seven additional mutants. Code and test references follow.

## Fixes

| Owner order | Code and evidence |
| --- | --- |
| 1. GAP-2 | `scripts/proof_select_measured.py:354–387` accepts a listed BASE failure followed by NEW pass and records it under `improvements`. Count and skip checks still run. `scripts/proof_record.py:438–459` parses the Step 0 gate name, message, counts and completion sentinel. `tests/test_proof_select_measured.py:133–152` exercises G3 with the observed failure, a passing NEW, a test-only listing, an unlisted control and a wrong-count control. The real isolated gate probe below exercised the current BASE and a two-description manifest fixture. |
| 2. B4b | `scripts/proof_main_reds.json:54–68` records `G-SCOPE` with the live `Fail: ` prefix. The supplied s389a test at `tests/attack_s389a/test_s389a_attacks.py:64` checks the actual script output and count 15. The old s387a B4 control and membership test at `tests/attack_s387a/test_s387a_attacks.py:124,138` had used the earlier summary without the prefix. I updated only the prefix-bearing fixture strings in that runnable s387a copy, including its shared B5 fixture at line 25. The original s387a input remains in `attack_inputs/test_s387a_attacks.py:25,124–144`. |
| 3. B6b | `scripts/proof_select_measured.py:283–322,496–515` sends an added test-named file whose stem collides with a BASE module or package to FULL. FULL includes the existing affected suite and the added invocation. This conservative choice covers the collision even when the map has no negative import lookup. The supplied regression at `tests/attack_s389a/test_s389a_attacks.py:21–54` executes both copies and observes the old suite passing in BASE and failing in NEW. |
| 4. GAP-T | `scripts/proof_record.py:655–685,734–750` marks a timed-out trace ineligible and refuses map publication. `scripts/proof_select_measured.py:255–271,325–342` requires a qualifying map for measured selection and falls back to FULL if it cannot load one. `tests/test_proof_select_measured.py:258–289` substitutes a trace launcher, times out a real child with a partial trace, attempts publication, and checks FULL. Existing paired timeout escalation is covered at line 252. |
| 5. L-kill and benching | `scripts/proof_record.py:32–39,484–492,529–565,671–678` extracts the assertion and masks the mount field as `<mount>`. For the L-kill hint it masks the path rooted under the invocation's temporary directory as `<TMP>`. `scripts/proof_main_reds.json:21–52,70–86` records the two observed benching Git diagnostics and the B164 tail from the owner input. The two d2 L-kill messages retain different truncated prefixes and match the same gate and tail at `tests/test_proof_select_measured.py:155–192`. The mounted and non-mount benching forms are checked at line 196. |
| 6. Similar reds and mutants | `scripts/proof_record.py:551–565` requires the exact gate and recorded message part. The tests at `tests/test_proof_select_measured.py:178–193` escalate the same gate with different stable text and the same stable text under a different gate. They also escalate a path outside the invocation temp root, a sibling or traversal lookalike and extra text after the recorded tail. Mutants 49–51 at `tests/d7b_mutants_driver.py:96–100` drop the gate check, widen the placeholder to any absolute path and match the prefix of the recorded tail. Each was caught. |

### Round-one regression coverage

- B1a–d are covered by `tests/test_proof_record.py:286–345` and the first four attacks at `tests/attack_s387a/test_s387a_attacks.py:45–94`. The one-test fixture uses a real pytest subprocess and recorded syscall text. The second live ptrace test skipped here.
- B2 is checked at `.gitignore:45`, `scripts/proof_record.py:711` and `tests/attack_s387a/test_s387a_attacks.py:97`. B3 is checked at `scripts/proof_main_reds.json:5–19` and `tests/attack_s387a/test_s387a_attacks.py:108`. B5's expected-empty twin is checked at `tests/test_proof_record.py:348` and `tests/attack_s387a/test_s387a_attacks.py:157`.
- B6 still sends an added non-test helper to FULL and uses measured readers for changes to an existing helper. A new test without a collision retains the added-test exception. See `tests/test_proof_select_measured.py:292,331` and `tests/attack_s387a/test_s387a_attacks.py:180,202`.
- G4 is handled in the listing. The package carries the two original suites' d2 failure evidence, and the d2 replay at `tests/test_proof_select_measured.py:86` matches both copies. The benching target still produced its expected source-suite red in the live check below. G5 retains all 44 prior mutants in `tests/d7b_mutants_driver.py:17–84`, with substitutions retargeted where the comparison or assertion code moved.

## Verification

Pytest commands used `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''` and `python3 -m pytest -q -rs -p no:cacheprovider` with the target in the table.

| Target or command | Exit | Result |
| --- | ---: | --- |
| `tests/test_proof_select.py` | 0 | 287 passed |
| `tests/test_proof_record.py` | 0 | 18 passed |
| `tests/test_proof_select_measured.py` | 0 | 26 passed |
| `tests/attack_s387a/test_s387a_attacks.py` | 0 | 10 passed, 1 skipped (live B1d ptrace) |
| `tests/attack_s389a/test_s389a_attacks.py` | 0 | 2 passed. The same command before the fixes exited 1 with both failing. The supplied file's SHA-256 is `cf9e88370354631debfde405af287067f1493d9ca02e92e9fcadf0dab51feb64`, equal to `attack_inputs/REATTACK_s389a.md:210`. |
| `python3 tests/d7b_mutants_driver.py` | 0 | 51/51 caught (32 original, 12 round one, 7 round two). Each mutated run exited 1 with one failed test and each restored run exited 0 with one passed test. JSON rows are in `/tmp/d7b-fix2-mutants.jsonl`. |
| `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' TMPDIR=/tmp python3 /tmp/d7b-fix2-g3.py` | 0 | Actual G3 gate only. BASE failed, NEW fixture passed, and the parsed verdict recorded one improvement. The fixture supplied the two descriptions that satisfy the gate's current comparison. The G3 listing was test-only. |
| `python3 -m pytest -q -p no:cacheprovider tests/test_benching_switch.py::test_snapshot_detects_a_write --junitxml=/tmp/d7b-fix2-benching.xml` | 1 | One expected source-suite red on ordinary `/tmp`. A separate Python check parsed that JUnit, normalized the pytest temp root and asserted one listed signature, exit 0. |
| `git check-ignore -q --no-index scripts/proof_main_reds.json` | 1 | The JSON file is eligible for inclusion. |
| `strace -f -ttt -yy -x -s 65536 -o /tmp/d7b-fix2-ptrace -e trace=%file,%process,mmap,fchdir,recvmsg,recvmmsg,io_uring_setup,pivot_root,mount,setns,unshare -- /bin/true` | 1 | `PTRACE_TRACEME` denied. `wc -l /tmp/d7b-fix2-ptrace` exited 0 with zero trace rows. |
| `git cat-file -t cbcfb00` and `git cat-file -t f8bedee` | 128 each | Both named objects are absent. `git rev-parse HEAD` exited 0 at `b1dee158aa6b6729bf29e903028b273fc0d0cd87`. |

The ptrace block prevented live B1d and fresh traced calibration of `tests/test_switch_check.py`, `tests/test_registry_ll_register.py`, `tests/test_why_report_flags.py`, `scripts/todo_landing_check.py` and the script form of `tests/test_s172_admission_stall.py`. For the mounted form of `tests/test_benching_switch.py` and the L-kill gate of `tests/test_step0_trse_repair.py`, this round replayed the supplied d2 excerpts. The named G3 landing pair could not be checked here. s389a's historical calibration and timing evidence is in `attack_inputs/REATTACK_s389a.md:85–144`.

## READY

**A suite that times out under strace is unrecorded. A required map with that invocation cannot qualify and selection falls back to FULL.** The admission-stall classification fix and the tracing limitation are independently exercised by the B4b and GAP-T tests above. Real proof narrowing awaits live calibration, a qualifying map and the owner's authorization. See `READY_cx_d7b_fix1.md:43–45`.

`package_cx_d7b_fix2.diff` is cumulative against the clone base. It carries the previous round's payload, the round-two changes, the supplied s389a inputs and this READY. `python3 /tmp/d7b-fix2-package.py` verified clean scratch `git apply --check` and `git apply`, each exit 0, and 28/28 payload files matched the workspace in content and executable mode. `sha256sum -c docs/drafts/d7b_measured_selection_20261214/SHA256SUMS_cx_d7b_fix2` exited 0 from the clone root, with 29/29 hashes verified. The manifest records the full SHA-256 of this report and the cumulative patch alongside the payload below.

| Payload file | SHA-256 |
| --- | --- |
| `.gitignore` | `b7647a27ac43022b7f0760975ca81adab3d11e20673b8fde3f29e49258981446` |
| `docs/drafts/d7b_measured_selection_20261214/DESIGN_d7b.md` | `f346409f8c4393de15d8369bd0ed455611d6b93e6432b1ba302fef2d3fbd9b80` |
| `docs/drafts/d7b_measured_selection_20261214/READY_cx_d7b.md` | `8550bc18e5f8b9dced9e98f9565852cf06c393e99660b81cf6ceb6876bebd514` |
| `docs/drafts/d7b_measured_selection_20261214/READY_cx_d7b_fix1.md` | `f9802388f52c22cb78458a91372fc673c7e444a35222340a91b9509c7e87778a` |
| `docs/drafts/d7b_measured_selection_20261214/SHA256SUMS_d7b` | `4728826f6425775959747dbe29c21c053a75d873a093266aed76a6db030c06fd` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/ADMISSION_STALL_MAIN_RED.txt` | `45bcf77f754ed6af8364e2c612d1393c8ace20446df267760a8389aaea9c0fa9` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/ATTACK_s387a.md` | `ba8bf3d8871cfcc0cfbfabbc4bda17b1d891fd96e8b8e4ee36d81d0a427e6eb1` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/D7B_CORE_REDS_FROM_D2.txt` | `05b514b78bb4a2013fb99697013771a075fb3a33c88d640b50cb95caa49dca6d` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/REATTACK_s389a.md` | `a742d1b3c8a09ebdd17c8f0c31b0e8c47d85852306fc176a91c8f86e29e019cd` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/test_s387a_attacks.py` | `cacfa140ae711f965d17618c01c3ec651ee192b2d4f941f0b85c9aa4b38bba6c` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/lane.sh` | `e78cc06d04ccd34ba4b955993d1e7293e6ec290bdd9b5d8800693f4a8e484837` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/run_lanes.sh` | `41c69141b2a023ae3f6698190c793c7338df43b79e00b786b9e5202deedc1f9e` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/suite_list.txt` | `bfb33f980b3a8596b59419929e60335eecd1bad42b5832dad336042669f7dbed` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/suite_list_scripts.txt` | `a915f0251ccb021b903c671988ef106f87951975105805e29a65b240f005f465` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/summary_BASE.txt` | `b740e2dc2ff4a4867d2806829106ddda7569cb5d83cff34f2ba419373e7c49ae` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/summary_NEW.txt` | `40a6bd7ec1fad3e0a53d282e2a14676f595a4ec33725f51342f5f94846ab225a` |
| `scripts/proof_main_reds.json` | `6df6bde4599cb91f2e811bf5d6892a808c14635ebb25f16bbb2eba30081a201c` |
| `scripts/proof_record.py` | `dd492af26dab641ba4ebc7bda7d658224b7cff0e6a4aa3b940cdf947d0b1498b` |
| `scripts/proof_recorder/sitecustomize.py` | `880e162cf388f60576e0a5077b6f3584025807f88a0f191d91a9876023f2dc1d` |
| `scripts/proof_select.py` | `01f834ea636920db36d8fe2c588fcb3d9e547f03f1b7d79f89315f53d42e1e56` |
| `scripts/proof_select_measured.py` | `8a1c00c0e1198f9a6197e13c94eca64b57a1a48f2fd5b90534cf619a8b2b7b7b` |
| `tests/attack_s387a/test_s387a_attacks.py` | `c2cd7c8cc9f07b1893406c934e70124e74eb357db332ade4cf10d2f861002c6c` |
| `tests/attack_s389a/test_s389a_attacks.py` | `cf9e88370354631debfde405af287067f1493d9ca02e92e9fcadf0dab51feb64` |
| `tests/d7b_mutants_driver.py` | `e1a59a4f3c233fab867565afdd781d3defd8f0a10807172888301be6d3d9259b` |
| `tests/test_proof_record.py` | `e45581f28e394c3843398eb73a96a156cdd283e8b232cccaa737338a2268f9b2` |
| `tests/test_proof_select.py` | `a35c1d5e05488710eb9436e16a28ec3f1a4a4dd3d280a412a517c70cb82ddf05` |
| `tests/test_proof_select_measured.py` | `6a406e65abdcc15f8dea3e805df6b8c0ca0b916d7186d2beaaca9f333ecdc074` |
