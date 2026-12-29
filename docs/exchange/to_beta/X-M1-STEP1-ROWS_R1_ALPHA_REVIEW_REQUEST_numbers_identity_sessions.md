# X-M1-STEP1-ROWS R1: Alpha review request. CODE review before commit: Step 1's row numbers in a cumulative generation, a trial's identity in Step 3, and only the session sets that a dataset holds

## Prior record
| Where | What | Label |
|---|---|---|
| The owner, 2026-12-28, 3:41 AM (the parts that the advisor quotes) | "These corrections must improve the general functionality of TFM, not introduce temporary accommodations for the fourth practice experiment." "Do not introduce another numbering system, intermediary script or temporary workaround". "First establish whether existing configuration can satisfy this requirement." "Do not hard-code midday, evening, single-session datasets" | the order (B1, B2) |
| The owner, 2026-12-28, 2:20 PM | "Option A is approved for the B1/B2 fix round. Beta independently confirms that the existing validation relies on a per-process ordinal that is not intended to serve as a globally unique identity. Reuse existing trial and publication provenance. Ensure that identical window geometries from different runs cannot cause ambiguous or incorrect settings associations. Do not merely weaken validation. Preserve legitimate recovery, persistent-worker compatibility, distributed execution and future autonomy. No new identity architecture or experiment-specific restriction is authorized." | the order for the fix round |
| `docs/TODO_CONSOLIDATED.md`, row B241 | correction 2, the alignment: off, practice only | ALREADY RECORDED; no row names B1, B2 or the shared row number |
| `prediction_generator.py:1797` | the row number is a "per-process ordinal: never a key" | ALREADY RECORDED |

The builders (s935a, s947a), the attacker (s940a) and the reader (s948a) each searched the record; their lists stand in their pages. **Searches by the lead,** on main `3d4189e`, 2026-12-28, scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`: `grep -rlE "per-process ordinal|process-local.{0,12}ordinal"` (1 file), `"session_idx|session set"` (11 files), `"replay key"` (none).

**Not searched:** the hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`; main has documents only behind it, the package applies there too.
- **Under review:** `package_step1_rows.diff`, sha256 `3c20556ebda9c1493ee17956b3ac455c27f2e00a4a75cd27d8a87f05e69e2058`: `utils/sequence_alignment.py` (42 lines in, 7 out), `window_optimizer.py` (41, 3), `window_optimizer_bayesian.py` (28, 11), `window_optimizer_integration_final.py` (52, 4), four test files, two of them new.
- **Review clone:** `/mnt/scratch/beta_copies/rows-r1-20261228` (`9691f25` with exactly this package laid in, tree `62eb1f296c69f598d5c8b22e7cf054394777bb0b`); the package beside it, `/mnt/scratch/beta_copies/rows-r1-20261228.diff`; the logs, `/home/michael/tfm_inbox/vm/lead_20261224/s949_rows/logs/`.
- **Pages:** the build, `/home/michael/tfm_inbox/kr/s935a/docs/drafts/m1_step1_b1_b2_s935a/READY_s935a.md`; its attack, `/home/michael/tfm_inbox/kr/s940a/` (`ATTACK_s940a.md`); the fix round with the table of what is written about a trial and its run, `/home/michael/tfm_inbox/kr/s947a/docs/drafts/m1_step1_b1_b2_fix_s947a/READY_s947a.md`; its read, `/home/michael/tfm_inbox/kr/s948a/docs/drafts/m1_read_step1_rows_s948a/ATTACK_s948a.md`.
- **Boundary:** write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`. Made-up data in a temporary directory only; no search on a real dataset, no real pipeline step, no card, no rig.
- **Who did what, all Claude:** s935a built; s940a attacked (BREAK 0, GAP 2, NIT 5); s947a made the fix round; s948a read it (BREAK 0, GAP 3, NIT 4) and tried the correction of its first two gaps; the lead laid that correction in as it is, about 5 program lines and one test. Whoever wrote a part did not judge it, but **that last layer has been read by nobody but its writer and the lead.**

**What turns it on: nothing, there is no switch.** The numbering and the session sets act in every new Step 1 run, on real draws too. The part in `utils/sequence_alignment.py` acts only in a practice workspace with the alignment on.

## How it works
1. **B1, the numbers.** A run that adds to a published generation numbers its rows above that generation's highest number; the floor of a checkpoint resume and this one: the higher wins. Launches chained into one generation had 1, 1, 1, 2 on main and have 1, 2, 3, 4 now. A generation whose rows cannot be read stops Step 1 before its first trial; main refuses the same generation at the end.
2. **B1, the identity in Step 3.** Numbers can still meet: a crashed run that is resumed after another run has published, two runs at once, an older checkpoint. So the check in `records_of` takes number AND window, as `GROUP_KEYS` and the published-trial join did already. No resume is refused.
3. **Two runs, the same number and window, other settings.** Each survivor keeps only the published trials whose skip range, skip mode and seed range, as they are written already, hold it. If their sessions differ and this does not tell them apart, the group is refused by name. The reverse threshold is no such setting: it only checks the reverse count that the sieve saved, and the place does not depend on it. So the count must be met under one of the candidates' thresholds, else the old refusal stands.
4. **B2.** The sampler, the warm-start pin, the partition workers and the GP search draw only session sets whose sessions all occur in the dataset. The list and the meaning of `session_idx` stay; the offered range is part of the study's identity. A dataset with both sessions offers what main offers, in the same order.

## Questions
- **Q1.** Is there a road on which two windows, or two runs, still get one another's place or settings without a word, or on which an honest run (recovery, chained launches, two at once, partitions) is refused?
- **Q2.** Is a check weaker than on main? By our reading one trial with two windows is seen in `attach` through the published record and no more in `records_of`; the scored rows that Steps 5 and 6 read carry neither number nor window, so nothing changes there.
- **Q3.** Do the new numbers change anything for a reader of `trial_number`: the finalizer, the checkpoint reconciliation, the published-trial record, Step 2, the miner's allocation, the console?
- **Q4.** B2: is a run on a dataset with both sessions the same as on main, and can a study be continued under another offer than its own?
- **Q5.** Is the threshold rightly left out of the settings that must agree (point 3)?
- **Q6.** The owner's own question (2026-12-28, 6:33 PM): does this package bring in a temporary limitation, a duplicate function or an unnecessary performance restriction?

## Limits
1. Two runs that start at once still read the same floor and share numbers; Step 3 takes them now.
2. Step 2's coverage part, weight 0.20, counts a shared number once (`scorer_trial_worker.py:488-491`). Not changed.
3. **Partition workers (`n_parallel` above 1) number their rows from 1, without the floor (`window_optimizer_integration_final.py:3689`), as on main.** Found by s948a by reading; nobody meets it with the alignment on, because practice runs with one. It goes on the to-do list.
4. A one-session study opened before this package is not continued on a one-session dataset; the way on is a fresh study. One stray row of the other session brings back all sets, as on main.
5. A published entry with a null seed range, which only a hand edit makes, ends Step 3 with a TypeError instead of a named refusal; no row is changed.
6. No persistent worker, no rig, no card and no search of real size has run with it.

## Tests on exactly this package (VM101, processor only, made-up data, a stand-in sieve)
| File | Result |
|---|---|
| `test_s947a_row_identity`, `test_s935a_row_number_sessions` (new) | 21, 17 passed |
| `test_sequence_alignment_s909a`, `test_sequence_alignment_lines_s913a`, `test_practice_loop_aligned_s911a` | 124, 18, 15 passed |
| `test_step1_b123_published_trial_config` | 530 passed |
| `test_play_once`, `test_practice_loop_item54`, `test_console_o2_practice` | 59, 74, 29 passed |
| `test_s172_d6_2_checkpoint_reconciliation`, `test_step0_switches_item6c`, `test_step1_screen`, `test_window_anchor_brief2`, `test_practice_streams` (script form) | all pass |

Red before and green after: 14 of 17 cases of s935a on main, 13 of 20 of s947a on the package before it, four cases with another threshold in s948a's probes. Planted faults: 8 of s935a, 4 of s947a, each caught; s940a's two that were not caught are caught now; of s948a's two, one has its test now, the other (the end of a seed range) stays uncaught and could only cause a refusal.

Two of the script files were red in a first run by my set-up and are green alone in a fresh clone, where these logs come from: item6c saw cache folders that other tests made beside it, and the checkpoint file wants the folder `optuna_studies`, which a clone does not have (with the folder it passes on main too, `base_d62.log`).

Not run on this form: the other tests that name a changed file; they belong to the landing proof.

## Logs, sha256
- `aligned.log` `81723bce24bbb2de06171eb9f6e336c5f9149306fcb4080682cc9536a352379b`
- `anchor.log` `aa30652e7b996f9641ea231ae2e44b3aa34ebb5f25437021fa7815a580f437f5`
- `b123.log` `00533fd839ce09048dcb324fabcbda14ad07dccb58baddc03be0ac374cf9a4d5`
- `base_d62.log` `62e7cccd9daf5168845d22f34cf82da8009900434e036f909f96f153fad8dfb7`
- `console.log` `068e8337088ce8b5536363c4aac4e33abe5107cc5a966b5877c7e48b20ad672d`
- `d62.log` `506d965ffca16afd223ec1b6a901eb13f611f5fcdc1f74d4946063b5a42c4dc2`
- `identity.log` `1abfe6e392a3f648565f48171e6bf9c0749430994795b03c76ac76a99597d757`
- `item54.log` `e0034adedc4848c842c6fdd48664a04b9f4026ae8ea3a0bdb4d8e8cfea4e4c15`
- `item6c.log` `9693007889953bd524905ca59dbb8b30879024aa8890d24d5caa73c855185f14`
- `lines.log` `5faa11afcbddcf61541a99b344886a6f923f3c61a6d58503ca79ddd725b2144a`
- `loop_aligned.log` `849befb0c6b7095c38955d4ba944716aad2bcf508fd46416670ab5dc558587b2`
- `playonce.log` `d7ce63c3a47d230f9b5e6c090c338ec1441db1368fe0ac6b290dfead6bc99646`
- `rows.log` `429ca3025e0f9ea342b3a15ebb4a90fa2faa525abaee7f6ea0839875c840741b`
- `screen.log` `6746a12fa5b1bf359f25ba4f9b26eca67dcf374b92c2f2784c52fcb7eae29281`
- `streams.log` `939c66432700213894d6df42782b226db135dcab6ec7dec7889aaeb68a9afeeb`

This package measures no hit rate.
