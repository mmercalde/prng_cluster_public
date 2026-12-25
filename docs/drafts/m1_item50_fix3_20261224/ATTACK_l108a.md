# l108a: item 50 (M1), last small round, Codex cx-lm50

## Prior record

Base `8b4c015` (first command, matched). `sha256sum -c --quiet SHA256SUMS_lead` in `~/l108a_inputs`: passed. `package_lm50.diff` applies on this base with `--whitespace=error`; the seven resulting files have the hashes in the READY. `package_lh50.diff` plus `delta_since_lh50.diff` gives the same seven files.

**Searches run**
- `grep -rln` for `item 50`, `actual.byte`, `strict-inputs`, `bytes actually` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`: 8 files, none naming item 50 or the option. I read the to-do and v1.4a lines cited here, not every hit.
- `git grep` for readers of `reasoning`, `agent_metadata`, `next_draw_prediction` in code, outside `docs/`.
- `grep -niE 'counted test|commitment|independent schedule|governing commitment'` over `pkg/`: 0 hits.

| Item | Label |
|---|---|
| Step 6 re-reads files after its check | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:215`; v1.4a handoff `:93` |
| GAP 1 to 4 and NIT 1 of l081a, Gemini Q2, Q4, Q5 | ALREADY RECORDED: the two reviews; state in section 1 |
| Missing-schema refusal blames the model file | ALREADY RECORDED: Gemini Q4 point 2 |
| `ENC` and `G61` red | `ENC` ALREADY RECORDED (l081a). `G61` NEW to this record, and red on main too |
| GAP 1, GAP 2, NIT 1 to 3 below | NEW |
| Changes a ruling | none |

**Not searched:** hosts, SER8, the private repository, `logs/` ruling files, documents outside the repository.

**Missing input:** the brief says `attack1/` holds l081a's probes, planted faults and logs. It holds only its report and Gemini's review. I rebuilt the probes and the 22 faults from the report's text, so they are not the same scripts.

## Result

| Question | Answer |
|---|---|
| BREAK | none |
| The two refusals nobody ordered | gone; all five model families, with either or both records missing, give main's pool |
| A model main accepts, refused in strict mode | only a sidecar whose recorded model sum is present but null or not text (GAP 1). Step 5 writes none |
| A wrong sum passes | no |
| A recorded or sealed sum of other bytes | 0 of 688 swaps |
| Option off equal to main | 92 of 92 omitted, 92 of 92 `off` |
| Land it | **yes** |

## Findings

| Finding | Class | Sentence for the record |
|---|---|---|
| GAP 1. A null or non-text model sum | GAP | Main ignores such a sum and scores; strict mode refuses (`prediction_generator.py:652-655`). Five made-up shapes: null, number, list, object, true. The tests expect the refusal. Step 5 always writes a computed sum (`training_diagnostics.py:218,234`, read). |
| GAP 2. Two new faults are not caught by the item 50 file | GAP | N08: the new sentence also written with the option off. N20: a refused scored file leaves the earlier prediction in place. The code is right today (section 6 and the matrix). |
| NIT 1. A sum that is there but malformed is called missing | NIT | For a cut or non-hex sum the refusal says "model sidecar requires step5_identity.checkpoint_sha256"; main's text shows both sums. |
| NIT 2. The missing sum is said in one place only | NIT | It is in the prediction file and its archive copy, not on stderr, in the log or in the seal. |
| NIT 3. READY: "The 1b NN and hash-policy fixture suites ... were outside this run" | NIT | True, and now closed: section 7. |

## 1. Earlier findings

| Finding | Now | By which run |
|---|---|---|
| Gemini Q4.1a, no Step 5 model sum refused | **fixed** | `matrix.txt`, `*/no_s5`, `*/no_ck_field`; fault N03 caught |
| Gemini Q4.1b, no training input refused | **fixed**, its code is gone | `matrix.txt`, `*/count_only`; fault N10 caught |
| Gemini Q2 and l081a GAP 2, no large-model test | **fixed**: P15 and P16 now caught by `test_multichunk_checkpoint_copy` | `faults.txt` |
| Gemini Q5 and l081a GAP 1, SIGTERM handler not put back | **fixed**: 0 of 1,550 signal cases; the old order shows it at 11 points | `signal.txt`, `signal_old_order.txt` |
| l081a GAP 3, second generator from one configuration is not strict | not fixed, outside this round; `main()` makes one | read, `prediction_generator.py:500` |
| l081a GAP 4, seven other faults not caught | changed: six left (P08, P11, P12, P18, P19, P20); P13 is now caught | `faults.txt` |
| l081a NIT 1, signal during clean-up of a refusal is dropped | not fixed, outside this round | read |
| l081a NIT 2, what M2 shows | unchanged | `test_1b` M2 |
| Gemini Q4.2, a missing schema blames the model file | not fixed, outside this round | `matrix.txt`, `schema_absent` |
| Gemini Q1.2, `--config` hash not in the seal | not fixed, outside this round | read |

## 2. Models main accepts

Real small CPU models: LightGBM, XGBoost, CatBoost, neural net, random forest. Each with a full sidecar, no `step5_identity`, no sum field, count-only, and both records missing: **25 of 25 accepted, same pool and predictions as main.** Also accepted as on main: `step5_identity` null, list, text or empty; `training_input` null; a moved model folder (tree and net); no `signal_quality`; no `agent_metadata`; schema not required; wrapped scored rows; the shipped settings.

What main refuses is still refused: every such case ended non-zero in both. Where main dies with a traceback (broken history, null blocks, damaged or missing model without a sum), strict mode gives a named refusal and exit 1.

## 3. A sum that is there, a sum that is missing

| Recorded sum | Main | Strict |
|---|---|---|
| Model: wrong, cut, not hex, capitals, `sha256:` in front, empty | refused | refused |
| Model: null, number, list, object, true | **scored** | **refused** (GAP 1) |
| Training input: wrong, cut, not hex, capitals, null, number; wrong row count | refused | refused |
| Count-only: wrong or no count | refused | refused |

**Missing:** the words are "The model sidecar has no Step 5 checkpoint SHA-256." They appear exactly once, at the end of `agent_metadata.reasoning`, only when a model was used in strict mode. A run stopped by the signal gate does not say it. A missing training input is said as on main: a warning on stderr and `survivor_count_only` in the seal.

**Readers of the field:** none found that reads it from Step 6's file. `integration/metadata_writer.py:168` writes it. `agents/watcher_agent.py:5230,5684` read only `pipeline_step` from `agent_metadata`. The other `reasoning` reads (`watcher_agent.py:1949,1997,5608`) are of model answers and decision records. Nobody can mistake it; a person has to open the file to see it.

## 4. The sums belong to the bytes used

LightGBM and neural net, sidecar full and with both records missing. Each of the four files was replaced by rename or rewritten in place before each file open that Step 6 makes.

| Swaps | Scored | Refused | Sums not of the bytes used | Copies left |
|---|---|---|---|---|
| 688 | 624, of them 184 on the new bytes | 64 | **0** | 0 |

- The pool of each run had to equal a clean run on the files its sums name.
- **Limit:** changing the history did not change the pool here, so for the history file the check shows that its sums agree with each other; that they are of the parsed bytes is read (`_read_json_hashed`, one read).
- A model file rewritten in place in the middle of the copy: refused when a sum is recorded. When none is recorded, the mixed copy is used, and its sum is the copy's own. That is true to item 50. Main has nothing to compare with there either.

## 5. Large copies and signals

- Copies of 0, 1, 1 MiB less one, 1 MiB, plus one, plus 17, 2 MiB, and 5 MiB plus 7 bytes, sum given and not given: all equal byte for byte.
- One signal at each of 255 lines, and a second at each line after one during removal: 1,550 cases. Both handlers were back and no copy was left in all of them.
- **Limit:** where SIGTERM still has its system default, sending it would kill the process, so it was counted and not sent. The caller's-own-handler and SIGKILL limits of the READY before this one were not run again.

## 6 and 8. Off is off

92 cases, both forms, clock fixed: exit code or exception, stdout, stderr, log and every written file are the same as main. They include intersection mode, the shipped `prediction_generator_config.json`, a dry run and ten broken-history or broken-row inputs. The READY left the shell-level traceback open: a real process with a broken history ends with exit 1 on both, 15 stderr lines each; the differences I read are time stamps, paths and source line numbers.

## 7. What the landing proof owes

| Suite | On the package |
|---|---|
| `test_item50a_step6_same_bytes.py` | 53 pass |
| `test_1b_step6_nn_refusal.py` | 8/8 gates, 9/9 faults |
| `test_hash_policy_b1_b6.py`, all 12 gates | 11 pass, `ENC` red. Main: `ENC` red too, on Step 6's count (3, want 4); the package only for Step 5's own count (12, want 8) |
| its moved faults `MB6_wrong`, `MW5_site`, `MT3_no_retire` | found and red by their own gate |
| `test_grading_link.py`, all 62 gates | 61 pass, `G61` red with the same text on main |
| its faults `M73`, `M74`, `M75` | caught by `G58` |
| `test_grading_code_gates.py` | all pass, all faults caught |
| `test_b161_sealed_write_back.py` | 52 pass |
| `test_step6_open_items_h2_s5_a6.py` | 7 pass, in two parts |
| `test_b94_held_sidecar.py` | 86 pass |
| `test_e2e_vote_ordering.py` | 6/6, 3/3 |
| `test_r16_holdout_window.py` | 13 pass |

**The two named suites still find their lines: yes.** The anchor count agrees: no anchor is lost against main.

**Still owed** (they name `prediction_generator.py`):
- Started, stopped by my 30 s limit with no failure so far: `test_b150_attack_s518a.py`, `test_b150_fix_s512a.py`, `test_b150_nn_nan_fill.py`.
- Not run here: `test_b150_r2c_s481a.py`, `test_e2e_vote_harness.py` (passed for l081a on the package before), `test_ll6_inference_bundle.py`, `test_ll7_signed_attribution.py`, `test_ll8_attribution_cycle.py`, `test_ll_feature_settings.py`, `test_loop_entry_replay.py`, `test_loop_wiring.py`, `test_registry_ll_register.py`, `test_selfplay_nn.py`, `test_step1_screen.py`, `test_walk_forward_gate_attack_leak.py`, `test_walk_forward_gate_core.py`, `test_walk_forward_gate_e2e.py`, `test_walk_forward_gate_loop_hook.py`, `test_watcher_applied_record.py`, `test_watcher_loop_lane_a.py`. The rest of the fault lists of the hash-policy and grading suites.
- `test_ll_feature_settings.py:47` names a real data file in the home folder as a default. I did not run it.

**Fixed paths.** None of the test files names `/home/michael/distributed_prng_analysis`. Pointer, ledger and seal files are made up, under: `tmp_path` (item 50, b94, r16), `--out` (1b `:525`, code gates `:615`), `--out-root` (ordering `:350`), `GRADING_SELFTEST_DIR` (`test_grading_link.py:77`), `B161_SELFTEST_DIR` (`:42`), `WORK` in the scratch tree (hash policy `:104`, step6 open items).

## 9. The withdrawn test

No line. The four phrases give no hit in the package, the delta or the READY.

## 10. Planted faults

**New faults in changed lines: 16 of 18 caught. The 22 of l081a: 16 caught (13 before).**

| New fault | Result |
|---|---|
| N01 handler order as before | `test_second_sigint_between_handler_restorations` |
| N02 no sum given: the copy refuses again | `test_strict_optional_identity` |
| N03 no recorded sum refuses again | `test_strict_optional_identity` |
| N04 malformed sum counts as missing | `test_strict_invalid_checkpoint_sum_refused` |
| N05 the missing sum is not said | `test_strict_optional_identity` |
| N06 it is said on every strict run | `test_strict_optional_identity` |
| N07 it is said only when the whole block is missing | `test_strict_optional_identity` |
| N08 it is said with the option off | **not caught** |
| N09 the text says the sum is there | `test_strict_optional_identity` |
| N10 missing training input refuses again | `test_strict_optional_identity` |
| N13 scored rows hashed again from the path | `test_vote_and_seal_share_consumed_bytes` |
| N14 model sum from a second read of the public file | `test_vote_and_seal_share_consumed_bytes` |
| N15 model sum copied from the sidecar | `test_strict_optional_identity` |
| N16 weights from the public file | `test_strict_optional_identity` |
| N17 factory ignores the sidecar it is given | `test_sidecar_read_once` |
| N18 sidecar sum from a second read | `test_vote_and_seal_share_consumed_bytes` |
| N19 the option is on by default | `test_off_preserves_count_only_binding` |
| N20 a refused scored file keeps the earlier prediction | **not caught** |

N11 and N12 weaken two lines the package did not change (row count, training-input sum). The item 50 file misses both; `test_grading_link.py` catches the same faults (M75, M74). The 22 old ones are in `out/faults.txt`; not caught: P08, P11, P12, P18, P19, P20.

"Not caught" means by the item 50 file. Its ten child-process signal tests ran only for faults in the copy function they use.

## 11. The READY's sentences

- **True, checked by run:** the package hashes; 53 pass; missing sum allowed and disclosed; missing training input takes main's count-only path with its row check; malformed or different sum refuses; the 1,048,593-byte test; both truncation faults red; the restore order; off equal to main; random forest covered; the code lines it cites.
- **Not checked:** "6 failed, 4 passed" on the package before (N01, N02, N03 and N10 show the same reds one by one); its 13-case parity script and forced-strict control (not supplied, my 92 cases stand instead); its scratch logs.
- **Not true:** none found.

**What is left** (line numbers with the package on this base)
- `prediction_generator.py:652-655`: null or non-text sum refused, GAP 1; the wording, NIT 1.
- `prediction_generator.py:1403-1406`: no test that off stays silent, GAP 2.
- `prediction_generator.py:500`: second generator not strict (recorded).
- `prediction_generator.py:757-763`: missing schema blames the model file (recorded).
- `tests/test_hash_policy_b1_b6.py` `ENC`, `tests/test_grading_link.py` `G61`: red on main too.

## 12. The smallest part that does the job

This round, in patch order:

| Hunk | Needed | Why |
|---|---|---|
| Handler order | yes | ordered; the old order fails at 11 points |
| Compare only when a sum is given | yes | without it no model without a sum loads (N02) |
| Malformed sum refused, missing one allowed | yes; the null case is a choice | N03; main lets null pass |
| Sentence in `reasoning` | no | the sums are right without it; it tells the reader there was no tie to Step 5 |
| Training-input refusal removed | yes | the second refusal nobody ordered |
| Test: strict cases | yes | catch N02 to N07, N09, N10 |
| Test: large copy | yes | the only test that catches P15, P16 |
| Test: second signal | yes | the only test that catches N01 |

The rest of item 50. I read these again and agree with l081a's table; the code is unchanged:

| Hunk | Needed | Why |
|---|---|---|
| `.gitignore`, docstrings, comments | no | tidy only |
| Factory: load the given sidecar and copy | yes | N16, N17 |
| Copy while hashing, private folder | yes | N14, P15 |
| Signal handling around the copy | no | cleans up after an interrupt |
| Constructor takes the parsed sidecar | yes | P07 |
| Shape checks, null-path branch, log wording | no | clearer refusals |
| Load weights and scaler inside the copy | yes | P09 |
| Lost or unreadable copy refuses | yes | else a vote without the model |
| Scored rows, history, sidecar read once with their sum | yes | N13, N18, P14 |
| Sums handed to the W2 record and the seal | yes | the requirement itself |
| Option, off by default; one switch | yes | keeps today's behaviour |
| Warning for an uncovered source | no | a notice |
| Anchor changes in three older suites | yes, to land | their faults would no longer plant |

## Limits and conduct

- Made-up inputs, tiny CPU models, no GPU job, no pipeline step, no network, no commit. One test process at a time; a suite's own child processes ran one at a time where it has a setting. Peak memory was measured for the item 50 file only (527 MB); nothing was stopped for memory.
- **Slips, all corrected.** (1) One swap probe passed the tool's limit and was moved to the background by the tool; it ended by itself and its result is the 688-swap table. (2) My time limit stopped the fault runner with P11 still in the file; I rebuilt the tree from the commit and the patch, and the runner now checks hashes before each fault. (3) My first P15 and P16 were caught by an unrelated stub; the rewritten ones count. (4) Grading slices first shared one folder and crashed; run again in separate folders.
- For a short check a third folder with seven files (the earlier package plus the delta) existed beside the two trees.
- Suites that read old commits did so with `git show` through this worktree's git data.
- Everything under `/home/michael/l108a_tmp` was removed at the end.
- Nothing here measures hit rate.

Probes: `probe_matrix.py`, `compare_matrix.py`, `probe_swap.py`, `probe_signal.py`, `mutate.py`, `anchors.py`, `run_hash_fault.py`. Output: `out/`.
