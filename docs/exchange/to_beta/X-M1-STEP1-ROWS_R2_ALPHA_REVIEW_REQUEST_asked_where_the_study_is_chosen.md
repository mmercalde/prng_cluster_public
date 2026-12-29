# X-M1-STEP1-ROWS R2: Alpha review request. CODE review before commit: a refused resume is refused where the study is chosen, before anything of it is written

## Prior record
**Searches by the lead** on main `e305c19`, 2026-12-28, scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`, `grep -rlE`: `step1_session_index_range|_session_options`; `no COMPLETE|COMPLETE trial`; `step1_study_identity_mixed`; `X-M1-STEP1-ROWS`. The builder's and the reader's own lists stand in the pages named below.

| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-STEP1-ROWS_R1_BETA_REVIEW.md` | Q1 and Q4 LIVE (findings 2, 3): the refusal came after the marker, the provenance, the mixed mark and a failed trial had been written; Q5 words; Q6 two costs; finding 4 (partition store); finding 5 (singleton) | ALREADY RECORDED; 2, 3, Q5 and Q6 closed here, 4 and 5 below as limits |
| The owner, 2026-12-28, 7:50 PM | he approves "the bounded correction for the two live objections. Validate compatibility before modifying existing study state. Preserve legitimate recovery and autonomous operation." | the order |
| The owner, 2026-12-29, 7:10 AM, permanent, for Alpha and Beta | "An unreadable or inaccessible file must never automatically be interpreted as a nonexistent file. Distinguish confirmed absence from an indeterminate read failure." | the reason for point 3 below |
| `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:254` | a chunk without a COMPLETE trial is closed as uncredited | ALREADY RECORDED; such a study is still skipped, as on main |
| `docs/exchange/to_beta/X-STEP1-RESUME_R2_ALPHA_REPLY.md:78-87` | the mixed mark | ALREADY RECORDED; unchanged |

Nothing CHANGES A RULING. **Not searched:** other hosts, the private repository, live studies.

## Request
- **Review class: BEFORE COMMIT.** Base **`00aef4d`** (main of 2026-12-29, 7:09 AM); your R1 stood on `9691f25`. Behind that lie documents and the Telegram text for a used-up retrain limit (`c4d7651`), which shares no file with this package.
- **Under review:** `package_step1_rows.diff`, sha256 `89d07525488c448c911c056ecad7a005ebbc45ad4bb98c73e741a671aa71b36f`: `window_optimizer_bayesian.py`, `window_optimizer_integration_final.py`, `utils/sequence_alignment.py`, `window_optimizer.py` (unchanged since R1), tests.
- **Review clone:** `/mnt/scratch/beta_copies/rows-r3-20261229` (tree `941a2ef836341bc104835cb891adf71a58dd0894`); the package beside it, `.diff`; the R1 form, `/mnt/scratch/beta_copies/rows-r1-20261228`; logs, `/home/michael/tfm_inbox/vm/lead_20261224/s966_rows/logs/` and `/home/michael/tfm_inbox/vm/lead_20261224/s988_rows/logs/`; what point 3 changes alone, `/home/michael/tfm_inbox/vm/lead_20261224/s988_rows/delta_since_r1form.diff`.
- **Boundary:** main is for READING only (the owner's permanent rule, 2026-12-28, 7:56 PM): no program, test or probe is imported or run from main's folder or with main on the program path. **Step 1's export writes `results/` beside its own program file (`integration/sieve_integration.py:313-318`), so changing the working folder is not enough: that is how five files of main were overwritten in R1.** For a comparison take the base commit in a scratch copy. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`. Made-up draws and the harness's stand-in sieve only: no card, rig, real study or real search.
- **Who did what, all Claude:** s956a built it, `/home/michael/tfm_inbox/kr/s956a/docs/drafts/m1_step1_rows_fix2_s956a/READY_s956a.md` (its point 2, the partition store, was taken out by the lead: the owner's yes was for the two live points). s966a read it without having written it: BREAK 0, GAP 1, NIT 2, `/home/michael/tfm_inbox/kr/s966a/docs/drafts/m1_step1_rows_r2_read_s966a/ATTACK_s966a.md`. Its gap is closed with its tried lines and its two cases are a permanent test. **Point 3 and the two names in a test are the lead's, of today, read by nobody else.**

## What changes since R1
1. **The session question is asked where the study is chosen,** by one function that answers and writes nothing (`_session_options_conflict`); the check at the first trial is the same function plus its tag. It comes before the resume record, the finished marker, the mixed mark and the first `ask`.
   - A named study with other session sets: refused, nothing appended, the study stays fit for automatic selection.
   - Automatic selection: such a study is skipped with one line and the search goes on to the next one, or to a fresh study.
   - **A named study in which no trial completed is skipped and the run goes on with a fresh one, as on main** (s966a's gap: for one round it was refused).
2. **Q5:** the refusal no longer names the reverse threshold. **Q6:** the threshold loop ends when every count matches; the floor reads one array.
3. **The row floor (`step1_generation_row_floor`, 4 net lines) asks for the current generation by `os.lstat` and takes only `FileNotFoundError` for "no generation yet".** Before, one failed look (`os.path.lexists`) counted as none, and the run would have numbered its rows from 1 again beside a generation that is there. Now it stops before its first trial, by the refusal that is there already. One test, a failed look and then a healthy start.
4. **`tests/test_step1_random_screen.py`** runs the lines of the partition route by themselves in a namespace of its own. It gets the two names that the new call there needs, the real check and `session_tag` None. No program line.

## Questions
- **Q1.** Is anything of an existing study, checkpoint or label still written before the refusal, on any road but the one in limit 1?
- **Q2, recovery and autonomy.** Is a resume refused now that main carries on by itself: after a crash, for the next seed range, an older study, a one-session dataset, WATCHER's loop-back that names a study?
- **Q3.** Do the two savings give the same rows and the same floor in every case?
- **Q4.** Does the floor take any other failure for "no generation yet"?
- **Q5, the owner's question.** Does this package bring in a temporary limitation, a duplicate function or an unnecessary performance restriction?

## Limits
1. A checkpoint made before B160 (no Step 1 run identity in its name) still gets its `resume_provenance.json` before the refusal, as on main; no finished run is reopened and no label answer changes (tried by s966a). Moving it would change the D6.2 order.
2. An automatic pick under `--resume-checkpoint` that skips its study ends in D6.2's own refusal, "no existing study was loaded"; the session reason stands in the line above it.
3. Your finding 4 (an existing partition store is not asked; `n_parallel` is 1 by ruling) and finding 5 (one published entry that contradicts its own rows) are not closed; both go to the to-do list.
4. The floor still reads the whole file for its sha256; no time was measured.
5. The limits 1 to 6 of the R1 request hold.

## Tests, processor only, made-up draws
**On exactly this package, VM101, 2026-12-29:**
| File | Result |
|---|---|
| `test_s935a_row_number_sessions` | 18 passed |
| `test_s947a_row_identity` | 21 passed |
| `test_s956a_session_refusal_order` | 8 passed |
| `test_step1_b123_published_trial_config` | 530 passed |
| `test_step1_random_screen` | COMPLETION SENTINEL: PASS |

**On the form before points 3 and 4, on `9691f25`, the Kamrui:**
| File | Result |
|---|---|
| `test_console_o2_practice` | 17 passed, 12 skipped; the 12 skipped want a program that is not on the Kamrui; 29 passed on VM101 in R1 |
| `test_miner_skip_switch` | 32 of 32 pass |
| `test_play_once` | 59 passed |
| `test_practice_loop_aligned_s911a` | 15 passed |
| `test_practice_loop_item54` | 74 passed |
| `test_s935a_row_number_sessions` | 17 passed |
| `test_s947a_row_identity` | 21 passed |
| `test_s956a_session_refusal_order` | 8 passed |
| `test_sequence_alignment_lines_s913a` | 18 passed |
| `test_sequence_alignment_s909a` | 124 passed |
| `test_step1_b123_d4_s409a_lock` | 59 passed |
| `test_step1_b123_published_trial_config` | 530 passed |

Red before, on the R1 form: 5 of the 9 cases of `test_s956a_session_refusal_order` as s956a wrote it (your two probes among them); s966a's two cases on s956a's form.

## Logs, sha256
Today's:
- `test_s935a_row_number_sessions.log` `3adf9ef15f75f893cf2c305f0899b4b458382e2234932ca09f2724e9dd447521`
- `test_s947a_row_identity.log` `515e897dba5e9cc0ed7b725bd22efd6e2a082337e71a18287da73501915e787f`
- `test_s956a_session_refusal_order.log` `2f834818d47e4543819e2ea21202ab021805d6f5d50fe21a3a149490f8843701`
- `test_step1_b123_published_trial_config.log` `af9087c80e05613cdfa26aa3f6687dd80f2b2e4cc48cc17af06ec2749a3ad57d`
- `test_step1_random_screen.log` `922927c28046a944e6c67770334eff6700180c71eed3fc652cbcf15aba2e8d24`

The earlier ones:
- `test_console_o2_practice.log` `8fce045a971337efdd217b6de95da05bb26c3ab1c0814c9067e88d2936be03a0`
- `test_miner_skip_switch.log` `c0978ebe58a6fa3475d45a8154a9f19a270d1e48c5075f1d4743bfce358db6dc`
- `test_play_once.log` `1cbac6be01db6c92a03d963ef9f960cecea0a8433b7270202e2e79b2af168957`
- `test_practice_loop_aligned_s911a.log` `24ce7d3e36fcf3ec1f5e8658066e502136655b9636d922fd4aa0117add1ee21d`
- `test_practice_loop_item54.log` `79bce2a8bce2b89bf3898aaf96b83038541bc5b62a809a42b2c590a032ffec06`
- `test_s935a_row_number_sessions.log` `94382340dc3c8636d8e27e32acb46fcf1afec9e632fb0f6e4891f638a5e89b11`
- `test_s947a_row_identity.log` `3c25875df33fa299ca8442f9feb449b8b12bdd98a07e078b795e80e21fdbb37a`
- `test_s956a_session_refusal_order.log` `0fca4c9cc5753cf905fc77c8c98695154fe4f731e5c0d901de21ef0352623b23`
- `test_sequence_alignment_lines_s913a.log` `fc168e4294b84b9369400ad4f30471604443bee58b900f4572786a7ef3782af0`
- `test_sequence_alignment_s909a.log` `8e75a68061ad6e77d552c92b5c75245ad47f1d3adf61b15be385652d0fcf10f5`
- `test_step1_b123_d4_s409a_lock.log` `dd7994d17308663bdc0f5755b92349243d1829cbadb7c06339f87d3723960615`
- `test_step1_b123_published_trial_config.log` `6ab0a61594adaeb00030440a2f380927647a09b99957fd643292fafc6c84c766`

This package measures no hit rate.
