## Prior record

Base `d563a51` (first command, matched). `sha256sum -c --quiet SHA256SUMS_lead` in `~/l081a_inputs`: exit 0, 77 files. `package_lh50.diff` applies on this base (`git apply --check --whitespace=error`), and all seven resulting files have the hashes the READY gives.

**Searches run**
- `grep -rln "item 50\|actual.byte\|bytes actually"` over `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`, `docs/exchange/`: 8 files. I read the lines cited here, not every hit.
- `grep -n "same frozen\|bytes actually\|actual.byte\|strict-inputs\|step6-checkpoint" docs/TODO_CONSOLIDATED.md`
- `grep -rn` for `PredictionConfig(`, `PredictionGenerator(`, `strict-inputs`, `step6-checkpoint` in `*.py`, `*.sh`, `*.json`, outside `docs/`.
- `grep -rniE 'counted test|commitment|independent schedule'` over the package folder.

| Item | Label |
|---|---|
| Step 6 re-reads files after its check | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:205`; v1.4a handoff, row 50 |
| The five gaps and two nits of l057a | ALREADY RECORDED: `ATTACK_l057a.md`; state in section 1 |
| A copy stays after SIGKILL, or when a caller's own handler raises twice | ALREADY RECORDED: READY, "Cleanup limits" |
| Step 5 hashes its training file after reading it; no setting turns the option on | ALREADY RECORDED: READY, "Step 5 and switch" |
| `ENC` red for Step 5's own count | ALREADY RECORDED: `ATTACK_l057a.md` |
| GAP 1 to 4 and NIT 1 to 3 below | NEW (not found in the searches above) |
| Changes a ruling | none |

**Not searched:** hosts, SER8, the private repository, `logs/` ruling files, documents outside the repository.

## Result

| Question | Answer |
|---|---|
| Green on main and red with the package | none |
| Other bytes sealed or recorded, option on | 0 of 108 swaps, real LightGBM |
| Option off equal to main | 48 of 48 with no option, 48 of 48 with `off` |
| Copy left after a signal | 102 of 988 cases, all in the limits the READY states. With the default handlers and no SIGKILL: 0 of 876 |
| BREAK | none |
| Ready for review | **yes** |

## Findings: the table for the record

This was the last round. Each item is a stated limit or goes to the advisor.

| Finding | Class | Sentence for the record |
|---|---|---|
| GAP 1. The SIGTERM handler is not always put back | GAP | If Ctrl-C lands in the few steps between putting the two handlers back, the run still ends with KeyboardInterrupt and no copy stays, but the package's SIGTERM handler stays installed (11 of 296 points). |
| GAP 2. No test uses a model file larger than a few bytes | GAP | The copy of a large model is correct today (measured), but a fault that cuts the copy short while the seal names the whole file is caught by no test. |
| GAP 3. The second generator from one configuration object is not strict | GAP | It loads the right model, but from the public file and without the strict checks, and says nothing; `main()` never makes a second one. |
| GAP 4. Seven other new faults are not caught by the item 50 file | GAP | They are listed in section 9; none was seen to make the seal name other bytes. |
| NIT 1. A signal during the clean-up of a refusal is dropped | NIT | The run ends as the refusal (exit 1) and not as 143 or KeyboardInterrupt; nothing is sealed. |
| NIT 2. M2 now proves less | NIT | It is caught because the refusal has the wrong type; on main it was caught because the refusal was swallowed. |
| NIT 3. One READY place has moved | NIT | The to-do row is at line 205 on this base, not 201. |

**GAP 1 in detail.** `prediction_generator.py:445-450` puts SIGINT back first, then SIGTERM. A Ctrl-C between the two leaves SIGTERM on `interrupt`, which by then only takes a note and raises nothing (read, not run). For the command line this lasts until the process has ended. It matters to a caller that catches KeyboardInterrupt and carries on. The READY says of its 242 points that all "restored the handler". That is true of the SIGINT handler only.

**GAP 2 in detail.** I measured copies of 0 bytes, 1 byte, 1 MiB less one, 1 MiB, 1 MiB plus one, and 5 MiB plus 7: all equal byte for byte. A real LightGBM file of 3,238,431 bytes was scored and named correctly. The test model is 12 bytes long, so faults P15 and P16 pass every test. This is the one untested place that touches the requirement itself.

## 1. The findings of l057a

| Finding | Now | By which run |
|---|---|---|
| GAP 1, the 1b suite turns red | fixed: 8/8 gates, 9/9 faults, as on main | `1b_main`, `1b_cut` |
| GAP 2, Ctrl-C leaves the copy | fixed for the default handlers: 0 left. Changed: GAP 1 above. A caller's own raising handler still leaves it: stated | `sig_int1a`, `sig_int1b`, `sig_src`, `twice_a`, `twice_b` |
| GAP 3, the sidecar stays on the object | fixed. What the second one checks: GAP 3 above | `reuse_cut`, `config_cut` |
| GAP 4, ten faults not caught | fixed: 10 of 10 caught | `mut_1`, `mut_1b`, `mut_b`, `mut_c` |
| GAP 5, git sees a left copy | fixed | section 8 |
| NIT 1, the log names the private copy | changed: the success line names the real file; the lines of the factory and of LightGBM still name the copy, as the READY says | `big_cut`, `copy_cut` |
| NIT 2, moved numbers | fixed: 12 against 8, and `watcher_agent.py:3859-3862` | `hash3_cut`, read |

The other 14 faults of l057a and the 22 of l037a are all still caught (`mut_g` to `mut_j`; F02, N01 and N08 needed a new anchor; N05 and N09 are P04 and P05 of section 9).

## 2. Suites, real libraries (LightGBM 4.6.0, PyTorch 2.5.1, Optuna, XGBoost, CatBoost)

| Suite | main | package |
|---|---|---|
| `test_1b_step6_nn_refusal.py` | 8/8, faults 9/9 | the same |
| `test_e2e_vote_harness.py` | 16/16, 18/18 | the same |
| `test_e2e_vote_ordering.py` | 6/6, 3/3 | the same |
| `test_e2e_vote_ll5.py` | 3/3, 3/3 | the same |
| `test_hash_policy_b1_b6.py`, 6 of 12 gates | 5 pass, `ENC` red | 5 pass, `ENC` red |
| `test_item50a_step6_same_bytes.py` | 40 red, 5 pass (copied in for this run) | 45 pass |
| `test_step6_open_items_h2_s5_a6.py` | 7 pass | 7 pass |
| `test_b161_sealed_write_back.py` | 52 pass | 52 pass |
| `test_grading_link.py`, gate `G58` with fault `M73` only | gate green, fault caught | the same |

`ENC`, failing texts side by side:
- main: `prediction_generator.py: 3 json.load/json.loads calls, want 4`
- package: `meta_prediction_optimizer_anti_overfit.py: 12 json.load/json.loads calls, want 8`. Step 5 has this on main too, behind the first fault. With that one number set right in memory, all of `ENC` passes on the package.

**Fixed paths.** None of these files names `/home/michael/distributed_prng_analysis`. Their pointer, ledger and seal files are made up and sit under the test's folder, which I put in scratch: `--out` (1b `:525`), `--out-root` (vote suites `:1525`, `:354`, `:281`), `WORK = REPO/"logs"/...` inside the scratch tree (`test_hash_policy:104`, `test_step6_open_items:93`), `B161_SELFTEST_DIR` (`test_b161:42`), `GRADING_SELFTEST_DIR` (`test_grading_link:77`), pytest's `tmp_path` (item 50).

**Not run:** hash-policy `B1`-`B4`, `W2`, `W2R` and its full fault list; the other gates of `test_grading_link.py`; `test_ll6_inference_bundle.py`; `test_b94_held_sidecar.py`; `test_grading_code_gates.py`.

## 3. Swaps, real LightGBM

| Mode | Swaps | Scored | Refused | Other bytes sealed or recorded | Copies left |
|---|---|---|---|---|---|
| on | 108 | 87 | 21 (all exit 1) | **0** | 0 |
| off | 135 | 93 | 42 | 54 (as before) | 0 |

In strict mode each of the four files is opened once. With a real neural net, weights and scaler came from one copy although the file was swapped between the two reads.

## 4. M2 and M8

| Fault | Plants | Runs | Caught by |
|---|---|---|---|
| M2 | once per edit | 1 time | its own gate `S6NN.refuses_at_load`: "the refusal is a FileNotFoundError" |
| M8 | once | 2 times | its own gate `S6NN.relocated_nn_scored` |

No gate is softer: the patch changes no gate in this file, only the two anchors and one comment. NIT 2 is about what M2 shows, not about the gate.

## 5. Signals, real LightGBM file

| Signal | Cases | Copy left | How the run ended |
|---|---|---|---|
| SIGTERM once, at every line | 296 | 0 | 238 exit 143, both handlers back; 58 killed (-15) before the handler is set or after it is taken off |
| Ctrl-C once, at every line | 296 | 0 | KeyboardInterrupt; at 11 points the SIGTERM handler was not back (GAP 1) |
| SIGTERM once, before every statement reached | 31 | 0 | 21 exit 143, 10 killed (-15) |
| Ctrl-C once, before every statement reached | 31 | 0 | KeyboardInterrupt, both handlers back |
| SIGTERM in the load, again at every removal line | 55 | 0 | 143, both back |
| Ctrl-C in the load, again at every removal line | 55 | 0 | KeyboardInterrupt, both back |
| Ctrl-C then SIGTERM, and SIGTERM then Ctrl-C | 110 | 0 | as the first signal, both back |
| Caller's own SIGTERM handler that raises, twice | 55 | **50** | exit 1, their handler in place |
| Caller's own SIGINT handler that raises, twice | 55 | **50** | the same |
| SIGINT, SIGTERM, SIGKILL in the load, once each | 3 | **1** (SIGKILL) | |
| WATCHER's order during a 3 s native call | 1 | **1** | needed SIGKILL |
| **Total** | **988** | **102** | nothing sealed in any of them |

- The line count is higher than l057a's 233 because the code changed and I also traced `signal.py`.
- **Does Ctrl-C still stop a person's run at once?** Yes, as before. A real process ended in 0.90 s with the option off and 1.30 s with it on; inside a native call, 2.64 s and 3.41 s (it waits for the call in both). One run each. If a library swallows the first Ctrl-C, a second one during the load does nothing (read), but the run still stops when the load ends (run).
- An ignored SIGINT or SIGTERM stays ignored.
- NIT 1: with a load that had already failed, a signal during removal gave exit 1 and the refusal text.

## 6. The sidecar on the configuration object

| First generator | Key left on the object | Second generator, second model |
|---|---|---|
| succeeds | no | loads the second model, with its own sidecar |
| fails: file does not load | no | the same |
| fails: other bytes than recorded | no | the same |
| succeeds; second sidecar has no recorded hash | no | the same, accepted without a word (GAP 3) |

## 7 and 11. Off is off

48 of 48 cases equal to main with no option, 48 of 48 with `off`: exit code, stdout, stderr and every written file, time stamps and the hashes that contain them masked. Two of the cases use the shipped `prediction_generator_config.json`. Main against main: 48 of 48. With `on` and a source it does not cover, 12 cases differ on stderr only: the warning, and in one case a once-per-process Python warning that shows up in another place.

## 8. The .gitignore line

It hides folders whose name starts with `.step6-checkpoint-`, at any depth, and nothing else. Of ten made-up paths only the two inside such a folder changed. A file `.step6-checkpoint-notes.md`, `.step6-checkpoint/`, `step6-checkpoint-abc/` and `.step6-other/` stay visible. Tracked files that match the ignore file: 126 before and after, the same ones.

## 9 and 13. Planted faults

The ten of l057a that no test caught: **10 of 10 caught** (N02, N03, N04, N06, N07, N19, N20, N21, N24, N25).

New, in lines this package changed: **13 of 22 caught** by the item 50 file.

| Fault | Result |
|---|---|
| P01 exit code is the signal's number | `test_signal_removes_private_copy` |
| P02 Ctrl-C ends as exit 130 | `test_signal_removes_private_copy` |
| P03 both handlers put back as the system default | `test_signal_removes_private_copy` |
| P04 signal during folder creation forgotten until the end | `test_signal_removes_private_copy` |
| P05 interruptible from the start | `test_signal_removes_private_copy` |
| P06 sidecar stays on the object | `test_reused_config_reads_current_model` |
| P07 sidecar digest from a second read | `test_vote_and_seal_share_consumed_bytes`, `test_sidecar_read_once` |
| P08 success line names the private copy | **not caught** |
| P09 scaler from the public path | `test_scaler_refusal_identifies_source` |
| P10 the named source is the private copy | `test_scaler_refusal_identifies_source` |
| P11 copy goes to the system temp folder | **not caught** |
| P12 off mode: a failed model load is swallowed | **not caught** |
| P13 any text accepted as the recorded hash | **not caught**; the comparison after it should still refuse (read) |
| P14 the seal's history digest is the scored one | `test_vote_and_seal_share_consumed_bytes` |
| P15 copy cut at 64 KiB, digest of the whole | **not caught** (GAP 2) |
| P16 copy holds only the first 1 MiB | **not caught** (GAP 2) |
| P17 only SIGTERM handled | `test_signal_removes_private_copy` |
| P18 the last signal wins, not the first | **not caught** |
| P19 `.gitignore` line removed | **not caught** |
| P20 a model file that cannot be found is not refused at once | **not caught**; a later step should still refuse (read) |
| P21 copy not compared with the recorded hash | `test_strict_identity_refusals` |
| P22 strict also for a source it does not cover | `test_uncovered_source_notice` |

"Not caught" means by the item 50 file. I did not run the other suites on every fault. The four moved faults of the other suites are caught by their own gates: `MB6_wrong` (`B6`), `MW5_site` (`ENC`), `MT3_no_retire` (`W4`), `M73` (`G58`). Step 6 faults of the hash suite that plant: 26 on main, 27 on the package; the ten that do not plant on the package do not plant on main either.

## 10 and 14. The READY's sentences

- **Not true as worded:** "All raised `KeyboardInterrupt` and restored the handler" (GAP 1).
- **Incomplete:** "A second constructor from that config reads its current model": true, but not that it is then not strict (GAP 3).
- **Moved with the base:** `docs/TODO_CONSOLIDATED.md:201` is `:205` here.
- **Checked and true:** the seven hashes; 45 pass, and 40 red with 5 pass on main; M2 and M8; one-time use of the sidecar; the 48 and 108 counts, now with real LightGBM; 87 scored and 21 refused; 100 copies in 110 trials with a caller's own handler; the SIGKILL limit; the ignore line; `ENC` 12 against 8; the WATCHER lines; the code lines given for points 1 to 6.
- **Its open point is closed:** the 1b, vote and hash-policy suites it could not run have now run (section 2).
- **Not checked:** "38 pass, 7 fail" on the package before this round (it needs a third tree), its scratch logs and its memory limit.

**What is left** (package tree on this base)
- `prediction_generator.py:445-450`: order of putting the handlers back, GAP 1.
- `tests/test_item50a_step6_same_bytes.py`, `inputs` fixture: 12-byte model, GAP 2.
- `prediction_generator.py:500`: the second generator is not strict, GAP 3.
- `prediction_generator.py:478-479`: not reached when a refusal is under way, NIT 1.
- `meta_prediction_optimizer_anti_overfit.py`: Step 5 reads, then hashes later (recorded).
- `tests/test_hash_policy_b1_b6.py`, `ENC`: red for Step 5's own count, on main too.
- `tests/test_grading_link.py` (all but `G58`) and `tests/test_ll6_inference_bundle.py`: not run on this package.

## 12. The withdrawn test

No line. The phrases "counted test", "commitment", "independent schedule" and "governing commitment" give no hit in the two patches or the READY. The READY names the "withdrawn declared-test work" only to say it is left out.

## 15. The smallest part that does the job

"Needed" means for: what Step 6 scores with and what the seal names are the same bytes. Hunks in the order of the patch.

| Hunk | Needed | Why |
|---|---|---|
| 1 `.gitignore` | no | keeps a left copy out of git |
| 2, 4, 5 factory | yes | loads the copy with the sidecar already read |
| 3 factory docstring | no | text |
| 6 imports | in part | `TemporaryDirectory` yes; `signal` and `threading` only for the clean-up |
| 7, 8 copy while hashing | yes | the copy and its digest come from one read |
| 9 private copy | in part | the copy and the comparison yes; the signal part no, it answers earlier findings |
| 10 constructor | yes | receives the sidecar already read |
| 11 sidecar branch | in part | the branch yes; the two shape checks only give a clearer refusal |
| 12 null path | no | clearer refusal |
| 13, 14 identity required, no second hash | yes | without the recorded hash there is no tie to Step 5 |
| 15 load inside the copy | yes | weights and scaler from the copy; the new success line is text |
| 16, 17 error handling | in part | a lost copy must refuse; the wording no |
| 18, 19 docstrings | no | text |
| 20, 21 scored rows | yes | rows and digest from one read |
| 22 to 25 W2 check | yes | uses those digests |
| 26 to 28 seal | yes | names the digests of what was used |
| 29 option | yes | keeps today's behaviour as the default |
| 30 switch and warning | in part | the switch yes, the warning no |
| 31 to 33 reads in `main()` | yes | one read each; the history shape checks no |
| 34 to 36 hand-over | yes | sidecar in, digests out to the seal |
| 37 1b comment | no | text |
| 38, 39 1b anchors | yes, to land | without them the 1b suite is red |
| 40, 42 to 47 other suite anchors and counts | yes, to land | without them faults no longer plant and the site count is wrong |
| 41 suite docstring | no | text |
| 48 new test file | yes | nothing else tests strict mode |

## Limits and conduct

- Made-up inputs only, tiny processor fits, no GPU job, no pipeline step, no network, no commit. One test process at a time. Highest memory 2.2 GB; nothing was stopped for memory.
- **My own fault, corrected.** My time limit killed the fault runner twice with a fault still in the scratch file, so two batches ran on a changed file. I threw both away (`mut_2_discarded`, `mut_3_discarded`), restored the file, added a hash check before each fault, and ran them again. N24 looked "not caught" in `mut_1` because an old copy of the factory was in memory; the corrected run catches it.
- My time limit also stopped hash-policy `W4` with `B6` on main once. Each then ran alone and passed.
- Suites that read old commits did so with `git show` through this worktree's git data.
- Two trees and all scratch were under `/home/michael/l081a_tmp`: removed.
- Nothing here measures hit rate.

Probes: beside this file. New: `probe_reuse.py`, `probe_big.py`, `mutate3.py`. Changed for this package: `probe_signal.py`, `probe_signal_src.py`, `probe_signal_twice.py`, `probe_config.py`, `mutate2.py`. As they were: the rest. `out/` holds the outputs with library log lines taken out.
