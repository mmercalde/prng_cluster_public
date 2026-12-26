# X-B128C-CURVES R1: Alpha review request. CODE review before commit: Step 5 can keep the whole history of a training, as you described it on 2026-12-19 (row B128 c); ON in practice, OFF for real draws

**The switch, `training_curves`: ON in practice, OFF for real draws,** by the owner's yes of 2026-12-25, 9:46 PM, to your own text of 9:37 PM. In a practice run the run file sets it for the first training and WATCHER sets it for every retrain. The shipped manifest stays off.

**The join (X-M1-JOIN R1) stands in this tree as you read it on 2026-12-26; its correction (stops, adoption, late switch) comes in its own package and does not touch the lines under review here, except as you find by looking.** Places near it (WL, WD: the short names below): WL:397-409 (the practice stop, just above WL:412), WL:2491-2502 (the call of the join and the look at the stop, before WL:2526), WL:2563-2646 (the join, adoption included); WD:532-549 and WD:590, in the two functions a retrain goes through, with the stop at WD:610.

This text takes the place of the drafts s869a, s873a and s878a; as far as these records show, none was sent.

## Prior record

**Searches run** (s878a, again by s882a on 2026-12-26 with the same counts, main `c6ed5ce`). `/bin/grep -rlE -- "<term>" S | sort -u`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`. Counts are files.

| Term | Files | Read for this request |
|---|---|---|
| `training_curves\|full training curves\|TrainingCurves` | 2 | row B128; one line of `CHAT_BETA_MESSAGES_20261224.md` (`:1086`). No request or review of this code stands |
| `X-DESIGN-1219` | 11 | your review, Q2 (`:46-58`), whole; the rest by name only |
| `B128` | 4 | row B128 |
| `weight snapshot\|weight_snapshot`; `per-epoch\|full epoch history` | 1; 5 | row B128; the others by name only |
| `round_data_sample`; `diagnostics_level`; `M1-ITEM26\|item 26` | 2; 7; 12 | names only |
| `retrain_check\|retrain_swap`; `training_reports`; `live_reports\|is_practice_workspace` | 0; 0; 0 | |

| What already records this | |
|---|---|
| `docs/TODO_CONSOLIDATED.md:483`, row B128 (c) | the owner, 2026-12-09, 8:46 AM: "(c) yes: new recording as a switch, default off, after O2 lands, build, attack, Beta"; asked for again on 2026-12-25, 5:29 PM |
| the same file, `:466`, row B111 | O2, whose reader this package extends |
| `docs/exchange/from_beta/X-DESIGN-1219_R1_BETA_REVIEW.md:46-58` | your answer Q2: the definition this package follows |

| Item | Label |
|---|---|
| The recording and the points of Q1 | ALREADY RECORDED (B128 c; your review of 12-19) |
| On in practice, off for real draws | ALREADY RECORDED (your text and the owner's yes of 12-25; quoted from my brief, I did not find them in the folders searched) |
| The code under review | NEW to you |
| The findings of the attack and of the last read, and their corrections | ALREADY RECORDED (`att/ATTACK_l211a.md`, `read/READ_s874a.md`, `pkg/READY_s876a.md`); two tests that go red without a fault of the program: NEW to you, corrected |
| Row 15 of Q1; the roads named in Q2 that do not ask the question | NEW, by reading, s873a and s878a |
| Anything that changes a ruling of the owner | none found |

**Not searched:** the owner's ruling files under `logs/`, the full text of `docs/drafts/`, git history, the hosts, SER8, the private repository, files not in the repository.

## Request

- **Review class: BEFORE COMMIT.** Training and worker code of Step 5, WATCHER's retrain check and dispatch, the console's reader.
- **Base commit:** `c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1`.
- **Order on the base:** item 26, the join (X-M1-JOIN R1), item 27, each left out when it is on the base already; then the package under review.
- **Under review: `pkg/package_s882a.diff` alone,** 19 files. The other three only as far as it touches them. Item 26 is the version of 12-25 with your correction of 10:58 PM: each draw of the retrain test gets its own vote (`i26/`).
- **Read by nobody but their builders, test lines only; please read them first:** `pkg/delta_s882a.diff` (9 in, 4 out, in `tests/test_retrain_histories.py`: two texts that a long folder name cut off, one fixed random seed; no program line), and of `pkg/delta_s876a.diff` the lines in `tests/test_practice_loop_item54.py`, `tests/test_training_curves.py` and `tests/test_watcher_loop_lane_a.py` (14 in, 10 out). All else has had a second reader: l211a attacked the version of l206a, s874a read the corrections of l214a and l219a, s876a read s874a's `read/disk_live.diff` and took it over unchanged.
- **Attack and read:** l211a BREAK 0, GAP 2, NIT 6; s874a BREAK 0, GAP 2, NIT 5. All four GAPs are closed; 9 of 9 planted faults are now caught (`pkg/READY_s876a.md`, section 2). The open NITs are the limits below.
- **Not to be landed, not in the clone:** l214a's `on_for_practice.diff`. It would turn the switch on for real draws too.
- **Review clone:** `/home/michael/tfm_inbox/vm/lead_20261224/beta_copies/b128c-beta-r1-s882a-20261226` on VM101, made by `mk_b128c_beta_r1.sh` with `git clone --shared`. HEAD is the base, no remote, the packages applied and not committed. Records: `docs/drafts/b128c_beta_r1_20261226/`, in `pkg/`, `i26/`, `read/`, `l219a/`, `l214a/`, `l206a/` and `att/`.
- **Line places** are those of the clone: `c6ed5ce` with all four diffs. The script refuses a base on which a file under review has other bytes.
- **Where it applies:** behind item 26, the join and item 27 with two shifts (5 lines each), from item 26's correction. Behind the whole row (also 19, 4, 43 + 35, M2 and 24; 8a has no diff) with those and a shift of one line in `tests/test_practice_loop_item54.py`, which item 24 changes too; the other 18 files end with the same bytes. On `c6ed5ce` alone it does not apply.
- **Boundary:** write nothing but your review file. Run things in a temporary directory, on made-up data only. No Step 5, no pipeline step, no card, no real dataset, pointer, draw or ledger file. A few passes of a made-up net on the CPU, seconds long, are allowed. Nothing touches a rig, an outlet or the power of a machine.

**Tests you may run on VM101,** one at a time, always with a file name. Run on the Kamrui, card hidden, 4 GB cap: the first and the third by s882a on this tree, the others by s878a before the last test lines, every other file the same:

| File | Form | Result | Highest memory, time |
|---|---|---|---|
| `tests/test_training_curves.py -k "not fit"` | pytest | 20 passed | 511 MB, 5 s |
| `tests/test_console_o2_ingest.py` | pytest | 74 passed | 434 MB, 7 s |
| `tests/test_retrain_histories.py -k "not real_vote"` | pytest | 239 passed | 583 MB, 40 s |
| `tests/test_retrain_swap.py -k recipe` | pytest | 4 passed | 162 MB, 2 s |
| `tests/test_practice_loop_item54.py -k "not three_retrains"` | pytest | 65 passed | 576 MB, 310 s in ten parts |
| `tests/test_watcher_loop_lane_a.py` | script | 40 passed | 554 MB, 132 s in five parts |
| `tests/test_b140_loop_staged_name.py` | pytest | 38 passed | 97 MB, 3 s |
| `tests/test_b35_step2_pin_default.py` | pytest | 87 passed | 94 MB, 1 s |
| `tests/test_watcher_applied_record.py -k registry_covers` | pytest | 1 passed | 93 MB, 1 s |
| `tests/test_registry_diaglevel.py` | script | 3 passed | 49 MB, under 1 s |
| `tests/test_console_o2_practice.py` | pytest | 13 passed, 4 skipped (no `node`) | 460 MB, 5 s |
| `tests/test_console_o2_serve.py` (listens on 127.0.0.1) | pytest | 88 passed | 58 MB, 6 s |

In a copy of the clone in a temporary folder that keeps `.git`: `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 TMPDIR=<temporary folder> PYTHONPATH=$PWD:$PWD/tests ~/venvs/torch/bin/python3 -m pytest -q -p no:cacheprovider <file>`; the script form without `-m pytest -q -p no:cacheprovider`. **Keep the `env -u` part:** with the halt setting of VM101's shell the approver's tests are red and one path calls the notification program, as happened in your last review.

**Not for you, and not run except where said:**

| File | Why |
|---|---|
| the five `test_fit_is_the_same_on_and_off` cases of `tests/test_training_curves.py` | small trainings. They passed on l206a's version; nobody has run them since l214a's corrections. Owed before the landing |
| `test_three_retrains_in_the_loop`; the four `real_vote` cases | the first is long; the second start the real vote program (s882a: 20 runs, each 4 passed) |
| `tests/test_ch14_diag_wave1.py`, `test_ch14_diag_wave2.py`, `test_ch14_diag_land_defaults.py`, `test_flag_model_binding.py` | they train; owed before the landing |
| `tests/test_console_o2_trust.py`, the page tests of the console | need `node` |
| `tests/test_registry_repair.py`, `tests/test_registry_ll_register.py` | the first reads the main working copy by a fixed path; the second reads the commit |

**Who did what.** All are Claude agents: l206a built this form, l211a attacked it, l214a corrected it, l219a turned it on for practice, s874a read it, s876a closed the last two GAPs, s878a wrote this request, s882a corrected the test lines and brought it to them.

## What TFM can do with it

One training of Step 5 leaves its whole history in its Chapter 14 report: the losses of every round for all four families; for the neural net also each layer's gradient, activation and weight figures in every epoch. The console's reader takes it over. Today only the last ten rounds are written. The owner's learning loop has a part that "watches the training itself and says why a model is or is not learning" (`CLAUDE.md`, the learning loop, point 6); this is material for it. **After the landing every retrain of a practice workspace set up from that commit records it by itself.**

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## The way of one training

TD = `training_diagnostics.py`, MP = `meta_prediction_optimizer_anti_overfit.py`, TW = `train_single_trial.py`, RC = `agents/retrain_check.py`, RS = `agents/retrain_swap.py`, WD = `agents/watcher_dispatch.py`, WL = `agents/watcher_loop.py`, X5 = `observation_console/ingest/extract_step5.py`, OV = `observation_console/o2_validate.py`.

1. **The switch.** `agent_manifests/reinforcement.json:210` (`false`), the registry (`agents/registry/parameter_registry.py:451`), WATCHER's list of types (`agents/watcher_applied_types.py:134`), the two programs (MP:4896, TW:1068). It acts only at `diagnostics_level` `full` (TD:547-551, TD:674).
2. **Who sets it.** For a practice request WATCHER adds it to that one Step 5 (WD:483-484). The question "is this practice?" is `is_practice_workspace` (WL:412-420), which the approver uses too. It is asked at WD:532, before the training moves into its clone, and at WD:590 on the road without item 26's check. A person's `--approve-loop` in practice: WL:2526-2527. The first training: `l219a/practice2_first_training.diff`.
3. **To the child.** The options carry it (TD:566-567), the child's command gets `--training-curves` (TD:585-586, MP:3978), the worker puts it back (TW:1181-1182).
4. **Neural net, each batch.** The two hooks that main has already hand their numbers on: forward, training passes only (TD:1209-1214), backward (TD:1234-1238). Between `backward()` and `step()` the loop calls `on_backward_end` (TW:745 whole batch, TW:759 small batches; TD:1249-1255, TD:374-388).
5. **Each epoch.** After validation `on_round_end` first calls the recorder (TW:774, TD:1279-1283, TD:414-479), before main's own gradient probe.
6. **Trees.** After the fit the curves already read are used; if they were thinned they are asked for again, whole (TD:2133-2139).
7. **Writing.** `save` and `save_bound` call `_add_curves` (TD:964, TD:987, TD:866-891): the block within its limit (TD:518-537), then a try whether the disk has room for three copies; without room the report goes out without the block.
8. **In WATCHER's own retrain** the clone's reports are copied to `training-<approval id>` before the vote (RC:610-618) and, after an accepted one, into the live folder (RC:237-253).
9. **The console** carries the block over as `training_history` (X5:767-795, X5:1215-1227) and checks it (OV:1317).

## Files

"Before" is `c6ed5ce` with item 26, the join and item 27; the clone script checks those sums in full.

| File | +/- | Lines after | sha256 before, first 12 | sha256 after |
|---|---|---|---|---|
| `agent_manifests/reinforcement.json` | 2/1 | 214 | `59495edcb498` | `c5edd9568a52f5277245afd286a25d6d29615c810a32c05d59ae7f0e506a2e85` |
| `agents/registry/parameter_registry.py` | 10/0 | 642 | `c3bc294d7389` | `12253680f7bcd59a3a406a5903a5150d80ad1b3bf781b8b8bfc7c3cc2d666b45` |
| `agents/retrain_check.py` | 35/4 | 716 | `40e8c6bca9e2` | `ecd52d634e8f693383e2a629043a075c6ce706390f437f79447423ba84b434b5` |
| `agents/retrain_swap.py` | 2/1 | 412 | `5c76726f5b43` | `30c63ee74643d0f4338a7075e371f0954f46d7ded5577c26d422944d2c48b934` |
| `agents/watcher_applied_types.py` | 1/0 | 161 | `e205feb71eb8` | `3d14ce61c2c78c70f28b5a29d58df7a80c3af644af0f98a71c92555e2523e97d` |
| `agents/watcher_dispatch.py` | 13/3 | 1555 | `041769ac0f8e` | `3d81b493faecabdf8b5005d31b0eef0cd4f0ff5536675ea8ed9c90b38de092a7` |
| `agents/watcher_loop.py` | 2/0 | 3191 | `b0e0bc3edb3a` | `2660637251a4ae23b6eca62804f9e29cb7245fb25866eaf41ee34cf8616e2dc1` |
| `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md` | 60/0 | 4028 | `ea47cd1e5dd9` | `ecd8b8bc63268b93f811afedd20bb2eea308d78a5c27d80b16716220e97fa005` |
| `meta_prediction_optimizer_anti_overfit.py` | 3/0 | 5299 | `4d34c320f384` | `d07714ace1c045f29adee6b3477769864af2d4b5109c8d0b7401b3b35eebf0dd` |
| `observation_console/ingest/extract_step5.py` | 44/0 | 1381 | `69cf4c9e09f4` | `0dcc27f2a7dd575c76ef46ee29bc25b97ab93cadb636c676ee00664e86a46ca4` |
| `observation_console/o2_validate.py` | 151/1 | 1806 | `1749c4bc011c` | `d267e5654eb7b1da519c3f8a235f308a3a93f72c46dc34b447f6710e0dd252c9` |
| `tests/test_b35_step2_pin_default.py` | 2/1 | 494 | `2ee6822d4393` | `3492fa8e58c7118d04d0d9fd0042993e4c1a1dee100cd14988ad9b1c3a650e71` |
| `tests/test_console_o2_ingest.py` | 116/0 | 1466 | `ac9a9c4976ca` | `53e794f6981da0f8429ea6b50f8d5aa5c8c79258d8f22e51a2c1852cc0f1a45f` |
| `tests/test_practice_loop_item54.py` | 40/1 | 2043 | `433bbe95d774` | `0c25f8106ee16353d2669ae2e1344bf3154ad5f278704ee3d15a80df36aa3caa` |
| `tests/test_retrain_histories.py` | 67/0 | 2344 | `a068778dac00` | `363336894b2fc3aad050bb16ad48dfb6bdb402d08256633ad420a2905d40502b` |
| `tests/test_training_curves.py` | 493/0 | 493 | new | `d467d88cf56740504d04160779811987d2b07f0f63e31ecffc01b01f2ab489c4` |
| `tests/test_watcher_loop_lane_a.py` | 1/0 | 3453 | `815590e87ccb` | `9a424be8968428f3b40da08062e96d673609b8bdab07c519c5f85cccad7362f7` |
| `train_single_trial.py` | 9/0 | 1268 | `534d097a9717` | `440829df278b088304634bcce7ebaa2feea10d8a4b170669f4f3e752a4f47e07` |
| `training_diagnostics.py` | 355/11 | 2383 | `53efad9d4ecc` | `1b5629a2992c2b63c4db0c2d731d390bafbfe6bd48b55fef9c0eb2bd1ef783ff` |

| Record | What | sha256 |
|---|---|---|
| `pkg/package_i26.diff` | item 26, with the correction of 12-25 | `0770926d387c066e746b783b0931e8ff0ba805db274fcfa78de0b350c8339eac` |
| `pkg/package_join.diff` | the join | `cc3efe9f2c6ef82e0402289f40935cdd2f534dffcb8060b41e26e550a7c94b2d` |
| `pkg/package_i27.diff` | item 27 | `594098c21a46102e5a794570233a537911a6dd9b824fd05cbcda7dec20228c1b` |
| `pkg/package_s882a.diff` | **under review** | `7a97b379cfa3245905f2c2d07498fc30b06168e886daf1641214b80b398d7de5` |
| `pkg/delta_s882a.diff` | the last test lines; in the package already | `c315174ad219b6917e28a8dfcafd09d78280a61d89a65f361597f1f33dc400cf` |
| `pkg/delta_s876a.diff` | the changes before; in the package already | `f4598e7a7cc418a92057dea3520644cde5602d4823a89bb12e4323eb603e97ec` |
| `pkg/READY_s876a.md` | the builder's report | `eb5ec91f291ea6373e88e80b4ec2ddc64d460ffaf09bd160ce135a5835314d86` |
| `read/READ_s874a.md` | the last read | `de93c909c150c8f15bd6e0323e6db07baa32179f7f85aec67432e42608a3b2a8` |
| `l219a/READY_l219a.md` | on in practice, off for real draws | `b13ef91f66cfeaef4c2609eff842489ea0861ce9a0faf9eb36b7ed92afbdf394` |
| `l219a/practice2_first_training.diff` | one word in a run file outside the repository | `76752edb8dc6804099f2da7a994c3ce7225a464972dc21d43db11c182a106a35` |
| `l214a/READY_l214a.md` | the corrections after the attack | `a9fca80ebf87b10f165ba1f3db2b0c1b2e53a3a2b30cf94be848da1bd1720b23` |
| `att/ATTACK_l211a.md` | the attack | `6ed1aad48ab28a10c75a2e78377b4f017ea65ac9b680d02fa7f8818c292e02c7` |
| `i26/REPORT_l223a.md` | the correction in item 26 | `127a0dc6716c8c2e471c083948773b214618752266ef5a5028daed5295642a6b` |

The clone script checks the sum of every record.

## Stated limits

They stand; only a question that names one asks about it. The rest is in `pkg/READY_s876a.md`, section 5.

1. **A kill during the kept copy** leaves half a report in `training-<approval>`, and the next look removes the clone with the whole one. That retrain is refused; no earlier training is touched.
2. **A hand-written request** in a practice workspace, with practice evidence but another bound dataset, gets the switch when dispatched directly. No program writes one.
3. **An epoch left out by an error** also loses its losses. The record tells how many, not which.
4. **If the kept copy does not fit,** the whole kept folder goes, also the small reports that did fit. The CHECK record says so.
5. **Full live disk:** the live copy is not tried again once the retrain is written down as live. If even the PROMOTED line does not fit, the retrain waits for the next look, as before. A report needs room beside the old one while it is replaced. The full disk was an imitation: a file size limit or a refused copy.
6. A practice workspace keeps its older programs until it is set up anew. The page does not draw the history yet. The net records at most 5,000 epochs.
7. No card was used, and no real Step 5: time and memory on a card are not measured. On the CPU the largest net this trainer may choose needs about 1.2 s more for 200 epochs, 1 percent of the 600 s of the final fit (MP:3997).
8. The comparison of the model on today's Step 5 programs is two neural net cases (`l214a/out_same_model.txt`). All 13 cases and the optimizer's state were compared on l206a's version (`att/ATTACK_l211a.md`, section 2).

## Questions

Frame (`CLAUDE.md`, top): what would give a wrong model, stop the learning or make the record say something untrue, not every thinkable failure. Each can be answered by lines or by a made-up run. Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. Is each point of your Q2 met as you meant it?** Your words are in `docs/exchange/from_beta/X-DESIGN-1219_R1_BETA_REVIEW.md:46-58`. Tests are in `tests/test_training_curves.py` unless another file is named.

| # | Your point | Where it is now | Shown by |
|---|---|---|---|
| 1 | Final fit only (from the 12-19 request) | MP:3978; the search trials do not get the switch | by lines |
| 2 | Gradient at each Linear output: L2 norm, mean absolute, maximum; each batch counts the same | TD:365-372, TD:451, TD:1234-1238 | your own example gives 0.5: `test_beta_example_...`; `test_every_figure_...` |
| 3 | The third is labelled the mean of batch maxima | TD:312; the definition is in the record | the same |
| 4 | Weight and bias gradients, own names and definitions | TD:313-317, TD:374-388 | `test_every_figure_...` |
| 5 | Read after backward and before the step, both paths; brought over once an epoch | TW:745, TW:759; TD:386-388, TD:447 | `test_both_batch_paths_...`; fit tests |
| 6 | Batch count and sizes, the short last one too | TD:438-443, TD:478-479 | fit tests |
| 7 | Loss reduction | TD:2107 | fit tests |
| 8 | A missing or nonfinite observation is an open gap | TD:411, TD:431-435, TD:452 | `test_a_missing_or_nonfinite_batch_...` |
| 9 | Training-pass activation in a separate accumulator: mean, spread, zero fraction | TD:1209-1214 | `test_every_figure_...` |
| 10 | Validation pass and CD-03 probe not counted in | TD:1199, TD:1209, TD:1224 | the same |
| 11 | No second backward pass, no replaced gradient, hooks removed, no tensor kept | TD:1178-1194; the hooks return nothing | `test_the_hooks_change_nothing_...` |
| 12 | Weights by epoch as 32-bin histogram and norms | TD:390-409 | `test_every_figure_...` |
| 13 | Last epoch and restored best epoch marked apart; rounds from 0, epoch numbers from 1 | TD:420-421, TD:504-506 | fit tests |
| 14 | Legacy scalar, last-ten sample and health limits left alone | the block is a field of its own (TD:873) | `l214a/out_same_model.txt` |
| 15 | The whole record under 2 MiB and through O2 and back; if both do not fit, favor the output gradient and disclose the gap | TD:303, TD:518-537; X5:1222; OV:1317 | `TrainingHistory` in `tests/test_console_o2_ingest.py` |

Three places are open. **Row 15 first:** when the block does not fit, the histograms are thinned first, then **all** layer figures alike; the output gradient is not favored over the weight gradient. The thinning is disclosed (`stride`, `layer_stride`, `layer_rounds`). 500 epochs of four layers need none. **Your comparison "off, Q1 and both":** there is one switch, so off and both were compared, never the output gradient alone. **Beyond your list:** `dead_unit_pct` comes from the validation pass, under its own name and definition (TD:321). Does one of these, or another row, have to change before the landing?

**Q2. Can a real draw get the switch, or a practice retrain miss it, on a road that nobody tried?** Tried are 26 cases of the question alone (`read/out_switch.txt`) and three roads by the tests: WATCHER's retrain with and without item 26's check, and `--approve-loop`. Two of the 26 are not a plain yes or no. Real draws behind a link inside the practice folder get "yes"; the approver refuses such a path (`agents/watcher_trigger_approval.py:129`, by lines). A marker nested 100,000 deep raises an error. By lines only, these roads never ask the question: a dispatch without a request (WD:760), the older pipeline call (WD:448-449) and the gate's own steps (WL:2724), which a practice workspace refuses (WL:1578-1580). They keep the manifest's `false`, so real draws stay off there; would a practice retrain ever come that way?

**Q3. A full live disk: is the correction the right one, and is its price right?** Each report is now copied beside its place and renamed, so it is whole or the earlier one stays (RC:178-187). If some do not fit, the new model still goes live and Step 6 runs (RC:241-253). Before, going live stayed "not finished", and the practice loop made no further retrain (`read/out_loop_package.txt`). The price: the live copy is tried once. Until the next going-live an **earlier training's report can lie under the same name**, where Chapters 13 and 14 read it. The log, the PROMOTED line and the decision record name each missing file (`live_reports_missing`) and say that a file of such a name is an earlier training's. Is that enough, or must a reader of that folder be told in the folder itself? The kept copy, if it does not fit, costs no vote either (RC:611-618, RC:654-655). Can either catch hide something else?

**Q4. Does anything here change a byte of a model, the optimizer's state or which model is chosen, with the switch on or off?** By run: equal, also with six planted failures in the recording (limit 8). Places where it could: `on_backward_end` between `backward()` and `step()` (TW:744-746, TW:758-760); the reductions on `.grad` (TD:380-386); the hook that stays for the whole training (TD:1162-1167); reading the weights after each epoch (TD:397); the second read of a tree's curves (TD:2135-2137); every catch. Of the choice: the block adds a field to the report and changes no older one, except that `diagnostics_settings` names the switch (TD:862-863). The recorder's time counts against the 600 s (MP:3997). Is there a way from the longer report or the longer run to another model? And off: is there a line that acts although `_curves` is `None`?

**Q5. Can a thinned, shortened or refused history be taken for a whole one,** in the report or in the console? The limit is 2 MiB less 160 KiB (TD:303). Kept are every n-th epoch, the best and the last (TD:496-497); the losses are never thinned; above 5,000 epochs the net records the first 5,000 (TD:426). By run: 500 epochs give a console block of 1,149,101 bytes. If a record is too large all the same, only its history becomes `invalid`, with the size as the reason (X5:1222-1227). Is an epoch that broke off half way (TD:415-416, TD:472-479) left out openly enough: `every_round` false and a line in `faults`?

**Q6. The recipe of item 26 changes once, and what else must be closed first?** The recipe holds the bytes of MP and TW (RS:42-49), and both change here. A live model that has a recipe from before this landing is refused for retraining, "the recipe has changed since the live model was made" (RC:448), until one ordinary Step 5 run; nothing is trained and the live model stays. Is there a way in which that is not one time, or not loud? The switch itself is not in the recipe (RS:41), so on and off do not differ there: right, given Q4? TD is not in it either, on main or here, although its hooks run during the training: still right? Of the known holes (the five fit tests owed; no card, no real Step 5; the reader took 230 of 3,000 random damages, not gone through one by one, `att/ATTACK_l211a.md`, section 4): which must be closed before the landing, and which before the first practice run with it?

## Not asked

Items 26, 27 and the join themselves, the console's pages, whether to record the history or have it on in practice (the owner has decided both), the landing proof, and hit rate. Not binding; the owner decides.
