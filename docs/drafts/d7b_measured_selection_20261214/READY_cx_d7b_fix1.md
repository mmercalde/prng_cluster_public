## Prior record

- From the clone root, `rg -l -i 'proof_select_measured|measured suite selection|\bB153\b|test_registry_ll_register|test_benching_switch|test_s172_admission_stall' docs/{PROJECT_FILE_CATALOG.md,TB_RULING_*,TB_RULING_REQUEST_*,PROPOSAL_*,CHAPTER_*,*_AUDIT.md,TODO_CONSOLIDATED.md,BACKLOG.md,LEADS.md,exchange/}` exited 0 with 23 matching files. The search covered the clone. The host outside the clone, SER8 archives, private repository and project files outside the clone were outside scope.
- **ALREADY RECORDED.** B153 parked d7, named d7b as its successor and retained the existing proof rules. See `docs/TODO_CONSOLIDATED.md:381`, `CLAUDE.md:332–364`, `docs/PROOF_CORE_LIST.md:3–28` and `DESIGN_d7b.md:29–42`. The initial build's fixture and mutant evidence is in `READY_cx_d7b.md:51–98`.
- **ALREADY RECORDED.** s387a documented B1–B6 and G4–G5 in `attack_inputs/ATTACK_s387a.md:99–123,140–174,198–208`. The owner supplied the admission-stall check in `attack_inputs/ADMISSION_STALL_MAIN_RED.txt:2–8`. The d2 extracts for the core checks are in `attack_inputs/D7B_CORE_REDS_FROM_D2.txt:3–29`. The registry red was previously recorded in `docs/TODO_CONSOLIDATED.md:173` and the s70p proof section at `docs/exchange/to_beta/X-HASH-POLICY_R2_ALPHA_REVIEW_REQUEST_code.md:206`. The benching red is also recorded in `docs/drafts/step5_b94_20261210/READY_s253a.md:102`, `docs/drafts/step5_b94_20261210/ATTACK_s272a.md:138` and `docs/exchange/to_beta/X-B94-COMPARE_R3_ALPHA_REPLY_step5_failed_family_package.md:184`.
- **CHANGES A RULING, owner 14:35 and 14:44.** The fix-round brief applies proof rule 2 to matching listed reds for map eligibility and authorizes the two d2 core entries with copy-root normalization. The prior escalation wording is at `DESIGN_d7b.md:42` and `CLAUDE.md:362–364`. The owner reserves the live runs and requires authorization before real proof use.
- **NEW.** The fix-round evidence is the B1 fixture replay, the B6 import-shadow replay, the comparison of the four d2 core log excerpts and the repeatable 44-case mutant run below.

## Fixes and evidence

| Item | Code and test |
| --- | --- |
| B1a | `scripts/proof_record.py:28,114–118` accepts strace `-yy` character and block device tags. `tests/test_proof_record.py:286` replays the `/dev/null<char 1:3>` open. Attack line 45. Mutant 33. |
| B1b | `scripts/proof_record.py:29,339–351` interprets the anonymous inode's rendered path as its containing directory on a successful `O_TMPFILE` open. `tests/test_proof_record.py:295` checks alias provenance and rejects the same deleted descriptor on an ordinary open. Attack line 52. Mutant 34. |
| B1c | `scripts/proof_record.py:128–167` resolves an open of the checkout root to `.`, so the lexical and kernel observations agree. `tests/test_proof_record.py:312` replays the cwd open. Attack line 69. Mutant 35. |
| B1d | `tests/test_proof_record.py:320` runs a real one-test pytest subprocess through `invoke` and feeds the recorder fixture syscall lines from the three s387a forms, plus the suite-file open and process boundaries. It checks the outcome, complete evidence and exact dependency. The subprocess supplies the audit stream and JUnit. `scripts/proof_record.py:549–557,635–645`. Attack line 79 skips here. Mutant 36. |
| B2 | `.gitignore:45` exempts the list, and the cumulative patch adds it. `scripts/proof_record.py:669` already includes its SHA-256 in the proof identity. Attack line 97 checks the ignore rule. |
| B3 | `scripts/proof_main_reds.json:5–17` replaces the stale W3 text with the exact d2 message. Attack line 108 and the d2 comparison at `tests/test_proof_select_measured.py:80`. Mutant 37. |
| B4 | `scripts/proof_main_reds.json:38–48` lists the script form with check `G-SCOPE` and message `added ['validate_skip_delivery'] removed []` from `attack_inputs/ADMISSION_STALL_MAIN_RED.txt:4`. Attack lines 124 and 138 check parsing and membership. Mutant 38. |
| B5 | `scripts/proof_record.py:692–709` allows an expected-empty pytest row when its exact script counterpart passed or had a listed red. The full inventory, count, evidence and artifact checks still govern publication. Paired escalation checks both outcomes and the exact listed signature at `scripts/proof_select_measured.py:339–368`. Attack line 157 and `tests/test_proof_record.py:348` cover an approved script red and publication refusal without approval. Mutant 39. |
| B6 | `scripts/proof_select_measured.py:269–275,301–325,482–490` keeps the new-test exception for test filenames under `tests/attack_*/`. Adding `tests/attack_old/utils.py` forces the full inventory. Changing an existing helper uses the measured readers. `tests/test_proof_select_measured.py:197` replays `test_old.py` and its `import utils`. BASE passes, the new shadowing helper turns NEW red, and an observed read of the existing helper then selects that same suite. The observed-read test uses the audit stream as fixture input. Attack lines 180 and 202. Mutants 40–41. |
| G4 | `scripts/proof_main_reds.json:5–34` lists both core checks with the owner-specified provenance and both d2 copies. `scripts/proof_record.py:468–477,487–496,513–523,632–633` extracts failure messages and replaces only the current checkout root and its pytest basetemp root in message paths with `<copy>` and `<pytest-tmp>`. The d2 basetemp roots are `…/pt/BASE/test_benching_switch` and `…/pt/NEW/test_benching_switch`. `tests/test_proof_select_measured.py:80–128` reconstructs JUnit failure attributes from both excerpts and requires both listed signatures to match in both copies. It checks escalation for a changed mount path, a different file suffix and a lookalike root. Mutants 42–44. |
| G5 | `tests/d7b_mutants_driver.py:1–126` ships the original 32 substitutions recovered from the earlier local driver, plus 12 fix-round cases. The driver records both commands' results per mutant and exits nonzero unless each mutation fails its target and the original passes. |

For benching, the explicit assertion contains two lines and a trailing newline. Pytest appends a rewritten `assert 128 == 0` and a truncated `CompletedProcess` diagnostic. The d2 BASE line truncates at `test_sna...` and NEW at `test_snap...` (`attack_inputs/D7B_CORE_REDS_FROM_D2.txt:14–18,23–27`). The JUnit parser decodes the explicit assertion for this check and keeps the complete display in the raw JUnit artifact. Within the explicit message, only the invocation's own path roots are replaced. The mount point `/mnt`, return code, test identity, relative path and error text must still match. An unfamiliar diagnostic format remains subject to exact comparison (`scripts/proof_record.py:30–35,468–477,513–523`).

## Verification

Commands ran with `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''`.

| Command | Exit | Result |
| --- | ---: | --- |
| `python3 -m pytest -q -p no:cacheprovider tests/test_proof_select.py` | 0 | 287 passed |
| `python3 -m pytest -q -p no:cacheprovider tests/test_proof_record.py` | 0 | 18 passed |
| `python3 -m pytest -q -p no:cacheprovider tests/test_proof_select_measured.py` | 0 | 22 passed |
| `python3 -m pytest -q -rs -p no:cacheprovider tests/attack_s387a/test_s387a_attacks.py` | 0 | 10 passed, 1 skipped of 11. Before fixes the same attack file had 8 failed, 2 passed and 1 skipped here, exit 1. s387a recorded 9 failed and 2 passed on Kamrui (`ATTACK_s387a.md:198–208`). |
| `cmp docs/drafts/d7b_measured_selection_20261214/attack_inputs/test_s387a_attacks.py tests/attack_s387a/test_s387a_attacks.py` | 0 | 1 byte-identical pair |
| `python3 tests/d7b_mutants_driver.py` | 0 | 32/32 original and 12/12 new. Each of the 44 mutated runs exited 1 with one failed test, and each restored run exited 0 with one passed test. |
| `strace -f -ttt -yy -x -s 65536 -o /tmp/d7b-fix1-ptrace -e trace=%file,%process,mmap,fchdir,recvmsg,recvmmsg,io_uring_setup,pivot_root,mount,setns,unshare -- /bin/true` | 1 | `PTRACE_TRACEME` denied, zero trace rows (`wc -l /tmp/d7b-fix1-ptrace`, exit 0). |

The clone cannot run live traces for the one-test B1d attack or the four calibration suites `tests/test_switch_check.py`, `tests/test_registry_ll_register.py`, `tests/test_why_report_flags.py` and `scripts/todo_landing_check.py` (ptrace probe above). Kamrui owns the two fresh recordings and dependency-set comparison for each of those four suites. The live core entries for `tests/test_registry_ll_register.py` and `tests/test_benching_switch.py` and the script run of `tests/test_s172_admission_stall.py` were taken from the supplied d2 records. Their historical counts are 8 pass and 1 red per registry copy, 29 pass and 1 red per benching copy, and one named red gate per admission-stall copy (`attack_inputs/D7B_CORE_REDS_FROM_D2.txt:3–29`, `attack_inputs/ADMISSION_STALL_MAIN_RED.txt:2–5`). The two core suites and the admission-stall script were left for the authorized proof environment.

## READY

**d7b narrows nothing in real proofs.** Both core reds match the supplied d2 BASE and NEW evidence in fixtures. Live kernel recording and core matching with the re-attack environment are pending. Real proof use requires a successful live calibration, a qualifying map and the owner's yes (fix-round brief, “Rules kept”).

`package_cx_d7b_fix1.diff` is cumulative against `b1dee158aa6b6729bf29e903028b273fc0d0cd87` (`git rev-parse HEAD`, exit 0). It includes the original d7b payload, the fix-round code, the unchanged attack inputs, the runnable attack test, the mutant driver and this report. The clone-only contract and previous patch artifacts are outside the payload. A scratch index from `git read-tree b1dee158aa6b6729bf29e903028b273fc0d0cd87` accepted `git apply --cached --check --whitespace=nowarn` with exit 0. A scratch application with `git apply --whitespace=nowarn` matched 25/25 files byte for byte and verified all 24 payload hashes below. The applied main-red list returned exit 1 from `git check-ignore -q --no-index scripts/proof_main_reds.json`. The companion `package_cx_d7b_fix1.diff.sha256` gives the patch and this report's full-file SHA-256s (`sha256sum -c package_cx_d7b_fix1.diff.sha256`, exit 0, 2/2).

| Payload file | SHA-256 |
| --- | --- |
| `.gitignore` | `b7647a27ac43022b7f0760975ca81adab3d11e20673b8fde3f29e49258981446` |
| `docs/drafts/d7b_measured_selection_20261214/DESIGN_d7b.md` | `f346409f8c4393de15d8369bd0ed455611d6b93e6432b1ba302fef2d3fbd9b80` |
| `docs/drafts/d7b_measured_selection_20261214/READY_cx_d7b.md` | `8550bc18e5f8b9dced9e98f9565852cf06c393e99660b81cf6ceb6876bebd514` |
| `docs/drafts/d7b_measured_selection_20261214/SHA256SUMS_d7b` | `4728826f6425775959747dbe29c21c053a75d873a093266aed76a6db030c06fd` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/ADMISSION_STALL_MAIN_RED.txt` | `45bcf77f754ed6af8364e2c612d1393c8ace20446df267760a8389aaea9c0fa9` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/ATTACK_s387a.md` | `ba8bf3d8871cfcc0cfbfabbc4bda17b1d891fd96e8b8e4ee36d81d0a427e6eb1` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/D7B_CORE_REDS_FROM_D2.txt` | `7ece9d816fe76b746d65bc0b90685eeb39108f28a3eefdc59fe511d61b760c3a` |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/test_s387a_attacks.py` | `cacfa140ae711f965d17618c01c3ec651ee192b2d4f941f0b85c9aa4b38bba6c` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/lane.sh` | `e78cc06d04ccd34ba4b955993d1e7293e6ec290bdd9b5d8800693f4a8e484837` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/run_lanes.sh` | `41c69141b2a023ae3f6698190c793c7338df43b79e00b786b9e5202deedc1f9e` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/suite_list.txt` | `bfb33f980b3a8596b59419929e60335eecd1bad42b5832dad336042669f7dbed` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/suite_list_scripts.txt` | `a915f0251ccb021b903c671988ef106f87951975105805e29a65b240f005f465` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/summary_BASE.txt` | `b740e2dc2ff4a4867d2806829106ddda7569cb5d83cff34f2ba419373e7c49ae` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/summary_NEW.txt` | `40a6bd7ec1fad3e0a53d282e2a14676f595a4ec33725f51342f5f94846ab225a` |
| `scripts/proof_main_reds.json` | `f18c73fb7c2c584cd603ffe4cb9cd7db63c6f4539689c743f906fb659b31358c` |
| `scripts/proof_record.py` | `6dd2c9afa35755cff91ce16b81c91ae4947e4a5a4c69fb8a4e9d7b0a556d817b` |
| `scripts/proof_recorder/sitecustomize.py` | `880e162cf388f60576e0a5077b6f3584025807f88a0f191d91a9876023f2dc1d` |
| `scripts/proof_select.py` | `01f834ea636920db36d8fe2c588fcb3d9e547f03f1b7d79f89315f53d42e1e56` |
| `scripts/proof_select_measured.py` | `362c6125cc0cb5f186df6f0147095bf3444784931e52afdb2f680a8b7482eff7` |
| `tests/attack_s387a/test_s387a_attacks.py` | `cacfa140ae711f965d17618c01c3ec651ee192b2d4f941f0b85c9aa4b38bba6c` |
| `tests/d7b_mutants_driver.py` | `14fb53e4644b30685d2aad258fb4c0b792632615d45962259bdaf1087a82572c` |
| `tests/test_proof_record.py` | `e45581f28e394c3843398eb73a96a156cdd283e8b232cccaa737338a2268f9b2` |
| `tests/test_proof_select.py` | `a35c1d5e05488710eb9436e16a28ec3f1a4a4dd3d280a412a517c70cb82ddf05` |
| `tests/test_proof_select_measured.py` | `b18f7a6e07ae3e82fa717330f417b177171e7c434329de47603964acca0c8559` |
