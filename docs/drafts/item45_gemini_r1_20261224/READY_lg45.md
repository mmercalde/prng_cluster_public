BUILT: partly
## Prior record

Base: `c7f34e3ba1830764c59b691a24e822f14e24f060`. The first command, `git rev-parse --short=7 HEAD`, exited 0 and printed `c7f34e3`. The second command, `git apply inputs_launcher/pkg/package_lf45.diff`, exited 0. No hunk needed a wording refit. The input patch SHA-256 is `66409b679024b81fb0a115ca5debb984b4236ca2b53721ffc9fd82981f0b5bfe`, matching `inputs_launcher/pkg/SHA256SUMS:13`. From `inputs_launcher/attack`, `sha256sum -c --quiet SHA256SUMS` exited 0 for the 30 entries. The report and probes are the l039a record. Its prior-record section distinguishes known issues from findings new to that attack.

The previous package's copies of the source hashes describe its own build base. The table in READY records this checkout. Proof and scratch location: `/tmp/lg45.g2BLhv`.

## Brief points

| Point | Disposition and source | Test or probe |
| --- | --- | --- |
| 1. BREAK 3 | Unset clear falls through to other options and unset empty halt is ignored. The configured clear stays standalone. Unset escalation, resume and B109 text and the escalation log fields match main. Gate 12 keeps its early refusal and omits its old clear. `agents/watcher_agent.py:2269,2296,2357,4094,4183,5397`; `gate12_launch.sh:83,94`; Chapter 12 examples at `docs/CHAPTER_12_WATCHER_AGENT.md:791,1391`. | `test_unset_cli_preserves_main_flow` uses a status stub and private flags. The Chapter 12 launch command was checked from source. `test_clear_is_standalone_and_failure_never_constructs_watcher` covers configured rejection. |
| 2. BREAK 2 | The no-path set follows the setting. The no-path clear still targets the legacy flag. The unset CLI announces that reboot can clear the legacy stop. `agents/safety/kill_switch.py:585,595`; `agents/watcher_agent.py:5418`. | `test_noarg_set_and_legacy_only_clear_messages`, `test_unset_cli_preserves_main_flow`, and the existing `test_writer_round_trip` simulated reboot. |
| 3. BREAK 1 | The setter checks the flag immediately after its final sync and reports failure if it has disappeared. This adds no lock or set wait. `agents/safety/kill_switch.py:506,520`. A clear after the last lookup can still win. | `test_clear_during_final_set_sync_cannot_be_confirmed`: 150 forced overlaps per initial state. Adapted l039a section 5: zero confirmed losses in each 150-round set/clear trial. Adapted section 6: zero confirmed losses at 69 traced setter lines. A forced clear inside the lookup after it observed the flag still reproduced one confirmed loss. |
| 4. GAP 6 | Volatile fixture uses its own temporary parent as the volatile root. The production-root cases are exercised using synthetic resolved paths. `tests/test_watcher_halt_persistence.py:470,737,744`. | Whole persistence file green under `/tmp`. A whole-file run under `/var/tmp` was blocked by the clone's write boundary. |
| 5. GAP 3 | Configured legacy-only clear warns that any durable halt still stands and gives the module command with the service setting. Configured WATCHER messages name the module command. `agents/safety/kill_switch.py:595,606`; `agents/watcher_agent.py:2296,2357,4109,4183,4382`. | `test_noarg_set_and_legacy_only_clear_messages`; the three direct-file cases in `test_hand_run_clear_line_leaves_durable_halt`. |
| 6. GAP 1 | Restoration flushes the reason before syncing the directory. The restored flag remains visible when all injected syncs fail, and a read-only restoration failure is reported. Ordinary first publication still syncs the flag entry before writing the optional reason. `agents/safety/kill_switch.py:167,527,549`. | `test_failed_clear_preserves_reason_or_reports_read_only`, `test_last_clear_sync_failure_restores_flag` and the existing reason-write failure tests. |
| 7. GAP 4 | The runbook gives recovery steps for missing state, read-only storage, missing read/search permission, and relative or volatile path settings. `docs/WATCHER_HALT_RUNBOOK.md:33,37,38,39,40`. | Existing lookup and invalid-path tests, both new volatile-path cases, and injected read-only failure. Host recovery commands were reviewed from source. |
| 8. GAP 7 | Added or extended coverage for requested faults 2, 6, 10, 11, 12, 22, 29 and 31. | All eight mutants returned assertion failures. See planted-fault table. |
| 9. Other gaps and NITs | Dispositions in READY. | Source and l039a evidence as cited there. |
| 10. Current-base evidence | SHA-256 and new-side hunk start lines in READY, plus the checksum manifest. | Both patch checks and applications exited 0; all 12 target files and modes matched in each tree. |

## Cut table

| Part | Out or kept | Why |
| --- | --- | --- |
| Halt path setting and old default | Kept | Persistent location is opt-in. |
| Both flags read | Kept | A transition flag still stops work. |
| Flag-first publication and syncs | Kept | A failed reason write can still leave a visible stop. |
| Final set observation | Kept | Reports flags that disappear by the final lookup. |
| Set/clear lock | Out | A lock could make a set wait or fail. |
| Relative/volatile refusal and lookup error handling | Kept | Invalid paths and unexpected lookup results block under the setting. |
| Alert, repeat filter and failed-mutation latch | Kept | Preserve configured failure reporting and the process hold. |
| Ordered clear and failed-sync restoration | Kept | Validate both paths, clear legacy first, and restore the reason on failure when possible. |
| Clear helper targets legacy | Kept | Historical scripts only target the old flag. |
| Set helper targets legacy by default | Out | No-path set now follows the same configuration as the CLI. |
| WATCHER config, explicit CLI set and direct-file clear routing | Kept | Configured writes and historical clear lines use the expected targets. |
| WATCHER start reason, safety wrapper, dispatch, loop and B109 checks | Kept | Consumers preserve legacy behavior or obey the configured flags. |
| WATCHER set helper, status field and standalone clear | Kept with setting on | Report durable writes and use a standalone module clear. |
| Standalone clear and revised operator directions with setting unset | Out | Restore main's clear flow and messages. |
| Chapter 13 and standalone gate checks | Kept | Resolve the shared stop through existing checks. |
| Earlier Chapter 13 pre-probe addition | Out | The lf45 cut remains. |
| Gate 12 automatic clear | Out | A launch must leave a standing stop for the operator. |
| Gate 12 early refusal | Kept | Refuses before launching anything. |
| Runbook, persistence tests and three existing test edits | Kept | Recovery instructions, fault coverage and compatibility assertions. |

## Planted faults

The following l039a faults were injected individually in the test process using `mutate.py` in the scratch folder. The selected file was `tests/test_watcher_halt_persistence.py` for every invocation. Production files were read for the mutation and kept intact.

| Fault | Test | Exit and counts |
| --- | --- | --- |
| 2. Existing flag skips both syncs | `test_repeated_set_requires_both_syncs` | 1, 2 failed |
| 6. Clear skips validating both paths before unlink | `test_clear_validates_both_paths_before_unlink` | 1, 1 failed |
| 10. Legacy alias guard removed | `test_noarg_clear_rejects_legacy_alias` | 1, 1 failed |
| 11. /run and /dev/shm accepted | `test_each_volatile_root_is_refused` | 1, 2 failed, 1 passed |
| 12. Symlink into volatile directory accepted | `test_configured_parent_link_to_volatile_folder_is_refused` | 1, 1 failed |
| 17. Notifier subprocess call removed | Left as allowed by the brief. The fixture tests cover alert decisions and suppress delivery. | From l039a, missed |
| 22. Legacy start banner loses reason | `test_unset_watcher_start_shows_reason` | 1, 1 failed |
| 29. Chapter 13 ignores the unset legacy flag | `test_unset_chapter13_refuses_legacy_flag` | 1, 1 failed |
| 31. Gate 12 accepts a lookup error | `test_gate12_barrier_refuses_before_stub_launch` | 1, 1 failed |

For the other 22 faults, see the original outcomes at `inputs_launcher/attack/ATTACK_l039a.md:179`. This round reran only the eight requested mutants. The first fault 11 harness run passed 3 because the test overwrote the mutated constant. The recorded red result uses the production constant captured at import.

## Tests and patch verification

Test commands below used CPU-only execution, one file at a time, a 6,000,000 KiB address-space cap and scratch under `/tmp`. No run was killed for memory.

| Command and case | Exit and counts |
| --- | --- |
| `python3 -m pytest -q -p no:cacheprovider --basetemp /tmp/lg45.g2BLhv/red tests/test_watcher_halt_persistence.py` after test changes, before source fixes | 1, 12 failed, 47 passed |
| Same file with `--basetemp /tmp/lg45.g2BLhv/final-persistence` on final source | 0, 59 passed |
| `python3 -m pytest -q -p no:cacheprovider --basetemp /tmp/lg45.g2BLhv/pins tests/test_why_report_flags.py -k argv_builders_unchanged` | 0, 1 passed, 31 deselected |
| `python3 /tmp/lg45.g2BLhv/race.py /tmp/lg45.g2BLhv`, adapted l039a section 5 | 0. Existing stop: 29 confirmed sets stood, 121 sets failed. Initially clear: 150 confirmed sets stood. Three-writer control: 100 rounds all confirmed, one whole reason per round. |
| `python3 /tmp/lg45.g2BLhv/race-exact.py /tmp/lg45.g2BLhv`, adapted l039a section 6 | 0. 56 confirmed sets stood and 13 sets failed. |
| `python3 - /tmp/lg45.g2BLhv`, one forced clear after the lookup observed the flag | 0. One confirmed set followed by clear state. This reproduces the remaining observation-to-confirmation window. |
| `python3 /tmp/lg45.g2BLhv/package.py /tmp/lg45.g2BLhv` | 0. Each patch passed `git apply --check --whitespace=error-all`, applied with exit 0 and matched 12 final files byte for byte and by mode. Full patch check used exact HEAD blobs and delta check used lf45 applied to those blobs. |
| `git diff --check -- agents chapter_13_orchestrator.py gate12_launch.sh tests` and `bash -n gate12_launch.sh` | 0 each. |

## READY

The build remains partly verified. The final lookup caught disappearance in the overlap trials, but the forced clear after that observation can still leave a confirmed set gone. The runbook still calls for pausing writers during a clear. The `/var/tmp` full-file proof is pending because this clone cannot write there. The reboot proof resets the private legacy fixture and uses a fresh reader. A host power cycle and deployed filesystem behavior are **NOT CHECKED, outside the clone**. Deployed service settings, relay, derived Stage 4 launcher, frozen Gate 12 evidence and the host cap script are **NOT CHECKED, outside the clone**. The full suite was outside this build.

The setting must be consistent across services and the operator shell. A clear from an unset shell follows main, and a clear from a shell pointing elsewhere cannot know the service's setting. The configured legacy-only message scopes the command's claim to the old flag. Script redirection can hide that output. The inherited stop-between-check-and-start window remains as described in l039a's first-attack table.

### Unset differences recorded by l039a, verbatim

| Where | Main | Package |
| --- | --- | --- |
| Gate 12, flag standing | Clears it and runs | Refuses before it starts anything. The person must clear first, then start again |
| `--clear-halt` with another option | Clears, goes on | Exit 2, flag stays (BREAK 3) |
| `--clear-halt` alone | Goes on and builds WATCHER | Clears and returns |
| `--halt ""` | Ignored | Writes a flag |
| `--halt` or `--clear-halt` that fails | Python error | One line, exit 1 |
| Escalation and B109 messages | "--clear-halt --run-pipeline" | "log the clear and run --clear-halt alone", then the run |
| Escalation line in the decision log | - | One more field, `halt_status` |

The Gate 12 and CLI failure rows still differ from main. The other five rows are restored. A successful unset CLI set now also warns that reboot can clear the flag. Gate 12's unset reason behavior is GAP 9 below. See `agents/watcher_agent.py:2269,2357,4094,4183,5397` and `gate12_launch.sh:83`.

### Limits carried forward

- GAP 2. A set refused by read-only storage has no fallback legacy write. A fresh process can run if neither flag stands. `agents/safety/kill_switch.py:506`.
- GAP 5. Repeated alerts remain possible across restarts or when the reported issue changes. `agents/safety/kill_switch.py:123`.
- GAP 8. A repeated stop keeps the first reason and may still say “Durable halt confirmed.” `agents/safety/kill_switch.py:167,585`.
- GAP 9. Gate 12 without the setting still prints “Manual halt requested” for a stop with text. `agents/safety/kill_switch.py:139`.
- NIT 1. Current-base hashes and lines follow.
- NIT 2. Unset `--halt ""` now follows main. `agents/watcher_agent.py:5416`.
- NIT 3. A taken quarantine name can leave the entry unmoved with a zero exit. The runbook requires an unused name. `docs/WATCHER_HALT_RUNBOOK.md:33,46`.
- NIT 4. The notifier child is still started without an explicit wait. `agents/safety/kill_switch.py:59`.

### Hand-landed paths and SHA-256

The full package contains the 12 landing paths below. The delta touches five of them. The clone contract, input evidence and these deliverable artifacts are outside the implementation patch. Keep the historical direct-file scripts and stale root copy outside the durable launch set. Coordinate B173 and refit the derived Stage 4 launcher during the owner's cutover. The input package applied without a hand refit.

| File | New-side hunk start lines | SHA-256 |
| --- | --- | --- |
| `agents/safety/kill_switch.py` | 10, 225, 251, 287, 504, 579 | `dea13a6d04c620fc6a157f2364867999248c7abce5fed6e55c69173f30a193ef` |
| `agents/walk_forward_gate_io.py` | 37, 46, 737, 758, 893 | `47ad8eb24b56fca46d9e4f957d954d75977437b5c9cd00379b0e1bbfbbe69553` |
| `agents/watcher_agent.py` | 244, 479, 2265, 2291, 2353, 3921, 4064, 4091, 4179, 4376, 4424, 4904, 5231, 5394, 5439, 5734 | `71be8570c051bd98110eada721ad1cae93d4ac2d8b5d771d21c5820cbade253b` |
| `agents/watcher_dispatch.py` | 98 | `3b07490f6bb8eb497e8380743c32404523d9c25506f425facd3463e6e1874dda` |
| `agents/watcher_loop.py` | 1240 | `fe94eff43b289b33c8d207c1a301336e3deedc01833b7c4aca2b62b4059cceda` |
| `chapter_13_orchestrator.py` | 264 | `02af16ea3cd9dde1276973b4c793badba79f6487404030fb6f5fd9a88ef6228b` |
| `gate12_launch.sh` | 79, 476 | `e86463d27baefdeb22dd8c9aaaabaa10cd3ca926d9de7bfda8a2473ba3894aa2` |
| `tests/test_gate12_cleantree_admission.py` | 459, 895, 917 | `b8984adc8f09440be59a619cf199e71a91469f50e9b64cca7286ccd8d613b36b` |
| `tests/test_watcher_b109_loopback.py` | 2259, 2271 | `8b33ea0143d63954f56fa4359d348e1d8898f9ae15e08cdfee3fe332efd3c885` |
| `tests/test_why_report_flags.py` | 1027 | `7d65bde9a42179710c2b4efc3ad804653edac3cf9179d6453b617b08b2c130a9` |
| `docs/WATCHER_HALT_RUNBOOK.md` | 1 | `3bcd15afa57030a35b54c751b4c4bb183fa96340fa3053954f1cfb71defb05f3` |
| `tests/test_watcher_halt_persistence.py` | 1 | `3b2f070dc7e633ed1f35e6f7f2d438cf88e30da79cfaf26d3d087902191ecb6e` |

The manifest covers the 12 landing files, the two patches and this report.

- `package_lg45.diff` — `64ac182113cd1b30033999a7dff5659d701c59086a509c7f872edc8cec779ebb`.
- `delta_since_lf45.diff` — `93dc3db1734b87b1cfe93499fdd4d94df475f6e0ae7cf404872c6e84f6565b77`.
