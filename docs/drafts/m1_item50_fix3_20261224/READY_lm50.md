BUILT: yes

## Prior record

Base: `8b4c015a8e1f6559fc6b566060dca914e14ebac2`. The first command, `git rev-parse --short=7 HEAD`, exited 0 and printed `8b4c015`. `git apply inputs_launcher/pkg/package_lh50.diff` exited 0.

The actual-byte requirement is recorded at `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:93` in this checkout. The brief's line 61 is in the workstream table. The prior package and results are in `inputs_launcher/pkg/READY_lh50.md:16`. The Gemini findings for this round are at `inputs_launcher/attack/X-M1-ITEM50_R1_GEMINI_REVIEW.md:41` (Q2), `:57` (Q4.1) and `:74` (Q5, first point). Main's checkpoint comparison is at `8b4c015:prediction_generator.py:575,603` and its count-only binding is at `8b4c015:prediction_generator.py:1500,1534`. The truncation faults are recorded at `inputs_launcher/attack/ATTACK_l081a.md:167,168`.

External owner logs, review-host files and evidence cited outside the clone are **NOT CHECKED, outside the clone**.

## Refit

| Path | Old line | New line | Result |
|---|---|---|---|
| All seven LH50 payload paths | As supplied | As supplied | No refits. The supplied patch applies to `8b4c015`. The delta starts from those applied bytes. |

## Brief points

| Point | Result and location | Verification |
|---|---|---|
| 1. Optional model identity | A missing checkpoint sum allows the same single private copy. The checkpoint hash in the prediction inputs and the seal's W2 record comes from that copy. A supplied malformed sum or mismatch still refuses. Missing training input takes main's existing `survivor_count_only` path, including the row-count check. Missing checkpoint sum is disclosed in the existing `agent_metadata.reasoning` field. `prediction_generator.py:469,652,1406,1614,1648,2243,2256`. | Five cases went red to green, covering both omissions together, each alone, and two real CPU random forest cases. Malformed-sum cases stayed green, and the mismatch assertion remains. `tests/test_item50a_step6_same_bytes.py:174,181,195`. |
| 2. Large checkpoint | The test copies 1,048,593 bytes with a distinct 17-byte tail, checks the full private file and checks its SHA-256. `tests/test_item50a_step6_same_bytes.py:472`. | Green on the supplied copy loop and final build. Both truncation plants turn the test red on byte equality while leaving the digest of the original intact. |
| 3. Signal restoration | The registration order restores SIGTERM before SIGINT. `prediction_generator.py:445`. The test sends SIGINT during cleanup and again after one handler has been restored, then checks both handlers and private-directory removal. `tests/test_item50a_step6_same_bytes.py:481`. | The supplied order left the SIGTERM handler installed. The reversed order passes. |
| 4. Off parity | Compared HEAD against both omitted and explicit `off` forms. `prediction_generator.py:2099`. The probe compared return or exit results, uncaught exception type and message, stdout, stderr including captured log messages, output paths and file bytes, and removed paths. The probe fixed clock and source revision inputs and reused the same synthetic paths. | LH50 and the final candidate each matched 13/13 for omitted and 13/13 for explicit `off`. The forced-strict control reduced both to 3/13. |

## Planted faults

| Fault | Where planted | Red result |
|---|---|---|
| P15 private file cut at 64 KiB | `prediction_generator.py:410`, cap copied bytes while hashing all chunks | Targeted pytest exit 1, 1 failed, 52 deselected |
| P16 private file stops after the first chunk | `prediction_generator.py:410`, skip subsequent writes while hashing all chunks | Targeted pytest exit 1, 1 failed, 52 deselected |
| Force strict mode for scored inputs in both off forms | Scratch source only, from `prediction_generator.py:2099` | Parity probe exit 1, 3/13 identical for omitted and 3/13 for explicit `off` |

## Tests

Proof and scratch location: `/tmp/cx-lm50.unNBZq`. The runner `run` masks accelerators, sets one numeric thread, lowers process priority and caps each process at 5,859,375 KiB virtual memory. Test files ran one at a time.

| Command, through the scratch runner unless indicated | Exit | Counts |
|---|---:|---|
| Red on LH50, `run -m pytest -q -p no:cacheprovider tests/test_item50a_step6_same_bytes.py -k 'optional_identity or invalid_checkpoint_sum or second_sigint or multichunk'` | 1 | 6 failed, 4 passed, 43 deselected. Five missing-field cases and the signal test failed. |
| `run /tmp/cx-lm50.unNBZq/plants.py` | 0 | Both planted runs exited 1 on their intended assertions. |
| Green, `run -m pytest -q -p no:cacheprovider tests/test_item50a_step6_same_bytes.py` | 0 | 53 passed. |
| `PYTHONPATH="$PWD" run /tmp/cx-lm50.unNBZq/parity.py /tmp/cx-lm50.unNBZq/lh-prediction.py` | 0 | 13/13 identical in each form. |
| `PYTHONPATH="$PWD" run /tmp/cx-lm50.unNBZq/parity.py prediction_generator.py` | 0 | 13/13 identical in each form. |
| `PYTHONPATH="$PWD" run /tmp/cx-lm50.unNBZq/parity.py /tmp/cx-lm50.unNBZq/off-plant.py` | 1 | 3/13 identical in each form. |

## Limits

- The parity probe calls the CLI entry point with synthetic inputs and a model stand-in. It captures the malformed-history exception's type and message in process. Process-level tracebacks and shell exit status for that case were outside the comparison.
- The focused suite covers real random forest load and prediction with a one-tree CPU fixture. The 1b NN and hash-policy fixture suites call the Step 3 fixture worker and were outside this run. The three carried-over test files match the supplied package byte for byte. The forbidden suites were not run. No run stopped for memory.
- Signal evidence covers the specified second SIGINT between the restorations of the default dispositions. The rest of Gemini Q5 is outside this round.

## READY

Hand-landed paths: none. `verify.py` checked and applied the full patch against clean payload files extracted from `8b4c015`. It also applied LH50 to a second clean copy, checked the LH50 snapshot and checked and applied the delta there. Each `git apply --check --whitespace=error` and forward apply exited 0. Both final copies matched the workspace on 7/7 payload paths. `git diff --check HEAD` exited 0 with no findings.

The patch excludes the clone contract and supplied inputs. The report digest is in `SHA256SUMS`. The manifest has no self-entry.

- `.gitignore` `0b8c38404b2df4d116cf87bf67b7a44bfe88a0c1abf452c1607fa8f2e01dd48c`
- `models/model_factory.py` `41da7b58b2c6bac93146f3ff4cb118999e99aeb45bb4e619fe8774b51022fbd2`
- `prediction_generator.py` `2d22cd349f1a8e9ec907a9e2ce6448d5309fad997891d1d399340dcebf718a70`
- `tests/test_1b_step6_nn_refusal.py` `44fa119bde93e58ea3c7ee867e6d4167f80fcbd1a6960adbceadf16d62e3dedd`
- `tests/test_grading_link.py` `715592aec9b386cadd1fe7cfc1c82eea05bab7f9089ed4c52df3fc3ff4ed1f1e`
- `tests/test_hash_policy_b1_b6.py` `87ba49209de075a830b61cfd0ff070cfb6dba86ce79dccfbcd1d349832df04b4`
- `tests/test_item50a_step6_same_bytes.py` `c87b4b0479da70f36a6bdc1045dde0a1df17f90d4072a2de2e2ec2699694510e`
- `docs/drafts/m1_item50_fix3_20261224/package_lm50.diff` `c9f27bae86f6d953ef525069bd9857127a790af12be6d21f33e9745de62288a2`
- `docs/drafts/m1_item50_fix3_20261224/delta_since_lh50.diff` `b35dda02bde72baa721c0293b6a3ea64dde160d207aa5bf125c548723d27b4d4`
