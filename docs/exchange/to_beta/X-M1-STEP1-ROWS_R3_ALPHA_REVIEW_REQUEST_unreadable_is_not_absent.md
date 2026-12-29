# X-M1-STEP1-ROWS R3: Alpha review request. CODE review before commit: a study that cannot be read is never taken for one that is not there

## Prior record
**Searches by the lead** on main `6c60de4`, 2026-12-29: those of R1 and R2 stand, with the governing sources that your R2, finding 1, names as missing from our list. New for this round, in `tests/*.py window_optimizer*.py agents/*.py utils/step1_sampler.py docs/exchange`, `grep -n`: `Could not load|unreadable stor|not a database|Study DB not found|No resumable study`; `default_resume_pick`; `Step1SearchPreflightError`; `R1_STEP_FAILED`. No search beyond the choice of the study, by the owner's word ("Do not commission a separate repository-wide audit").

| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-STEP1-ROWS_R2_BETA_REVIEW.md` | Q2 LIVE (a lock, or one failed look at the file, turns a named resume into a new study); Q1, Q3, Q4 no objection; Q5 a saving | ALREADY RECORDED; Q2 closed here, Q5's saving goes to the to-do list |
| `docs/exchange/to_beta/X-STEP1-RESUME_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md:170`; `X-RANDOM-SCREEN_R2_ALPHA_CLOSING_NOTE.md:23-26` | an unreadable named store refuses before dispatch | ALREADY RECORDED; it holds now for a later read too |
| `utils/step1_sampler.py:308-345` on main, fix pass 4 of `X-RANDOM-SCREEN` | with several workers an automatic choice skips an unreadable store with one printed line | **CHANGES A RULING of that review, by the owner's word of 7:56 AM below:** it refuses now |
| The owner, 2026-12-29, 7:56 AM | "Yes, approve the third B1/B2 correction round and Beta R3, limited to the identified study-access defect. Preserve legitimate study continuation, accumulated search history, checkpoint recovery and autonomous operation. A temporarily inaccessible database must never cause TFM to silently abandon an existing study or initialize a replacement. Reuse existing recovery mechanisms." | the order |
| The owner, 2026-12-29, 7:10 AM, permanent | "An unreadable or inaccessible file must never automatically be interpreted as a nonexistent file. Distinguish confirmed absence from an indeterminate read failure. Preserve existing state and use established recovery mechanisms. Diagnostic messages must accurately describe the actual recovered state." | the rule |

**Not searched:** other hosts, the private repository, live studies.

## Request
- **Review class: BEFORE COMMIT.** Base `5c42f74`; main has one exchange of documents behind it. Your R2 stood on `00aef4d`. Between them lie documents and the code of items 52 and 53 (your X-M1-SEAL-ON R3), which shares no file with this package.
- **Under review:** `package_step1_rows_r3.diff`, sha256 `976d00c59acf34c7a3e12e2ed8c38e638ea87e479ae0009a56fdf92ac35446fd`. **New since R2: 39 program lines in, 6 out, comments included, in `window_optimizer_bayesian.py` (the choice of the study), `utils/step1_sampler.py` (`default_resume_pick`) and `window_optimizer_integration_final.py` (one look at the folder before its call), and tests. Nothing else has changed.** That is more than the 8 to 10 program lines that the lead had named to the owner: the damaged trial row and the second road were found while writing and reading it, and his sentence covers both; the advisor has told him so.
- **Review clone:** `/mnt/scratch/beta_copies/rows-r7-20261229` (tree `0351dbae4f28864a30a987e332c28cbfb472e666`); the package beside it, `.diff`; your R2 form, `/mnt/scratch/beta_copies/rows-r3-20261229`; what is new alone, `/home/michael/tfm_inbox/vm/lead_20261224/s988_rows/delta_r3.diff`; logs, `/home/michael/tfm_inbox/vm/lead_20261224/s988_rows/logs_r4/`.
- **Boundary:** main is for READING only (the owner's permanent rule, 2026-12-28, 7:56 PM): no program, test or probe is imported or run from main's folder or with main on the program path. Step 1's export writes `results/` beside its own program file (`integration/sieve_integration.py:313-318`), so changing the working folder is not enough. For a comparison take the base commit in a scratch copy. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`. Made-up draws and the harness's stand-in sieve only: no card, rig, real study or real search.
- **Who did what, all Claude:** the lead wrote it; s988a read it without having written it: BREAK 0, GAP 3, NIT 4, `/home/michael/tfm_inbox/kr/s988a/docs/drafts/m1_rows_r3_read_s988a/ATTACK_s988a.md`. Gap 1 was an old gate that the new rule turned red. Gaps 2 and 3 are closed with its own tried lines (in points 1 and 3); their two tests are the lead's and read by nobody else.

## What changed since R2
1. **One worker (`run_optimization`).** The look at the study's file is `os.stat`; only `FileNotFoundError` is "Study DB not found", as before. Every other failed look, and every failed read of the store behind it, raises the existing `Step1SearchPreflightError` with the study and the cause, before any trial; no study is opened. A `KeyError` of `load_study` itself, Optuna's answer for a store that was read and holds no study of that name, is passed over with a line as before. A `KeyError` behind it, as from a damaged trial row, refuses (s988a, gap 2: an automatic choice had opened a new study there).
2. **Automatic choice:** the newest study that cannot be read stops the choice, also when an older one could be read, because taking the older one would leave the newer one behind without a word. You proposed to keep the failure only when nothing eligible is found; the owner's sentence is stricter. The folder itself is looked at once with `os.listdir`, because `glob` answers "nothing" for a folder that it cannot read.
3. **Several workers (`n_parallel` above 1; WATCHER uses 1), the same fault at the second place where a study is chosen:** an automatic choice refuses an unreadable store by the `Step1SamplerError` that a named one gets already. The look at the file itself, in `read_study_identity`, is `os.stat` now: `os.path.isfile` had taken one failed look for "no store file", by name and automatically, and a random screen's study could have gone to the ordinary workers (s988a, gap 3). The gates `G-RESUME-LOCK-NP` and `G-FALLBACK-NAME` say the new rule: two of their old checks asked for the skip. The planted faults G1 and H1 follow the changed lines. **One line of `tests/test_step1_bayes_storage_path.py`, found red by the launcher's wider run:** its stand-in for `load_study` raised a `RuntimeError` to let the choice go on; that means "cannot be read" now, so it raises the `KeyError` of "no study of this name". Its gates and its four planted faults ask the same as before.
4. **What WATCHER does after such a refusal:** Step 1 ends with an error, `agents/watcher_agent.py`'s R1_STEP_FAILED branch escalates by the existing halt and its notice; it does not try again by itself. The next start on the healthy store goes on in the original study. Nothing was added there.

## Questions
- **Q1.** Is there a way left, by name or automatically, on either road, by which a study that is there and cannot be read leads to another study or to a new one?
- **Q2, continuation and autonomy.** Is a run refused now that should go on: a genuine first run, a missing named file, a study without COMPLETE trials, a verified session or identity mismatch, a checkpoint resume?
- **Q3.** Can the `KeyError` that is passed over come from anything but "no study of this name"?
- **Q4.** Is each new message true for the state as it stands?
- **Q5, the owner's question.** Does this correction bring in a temporary limitation, a duplicate function or an unnecessary performance restriction?

## Limits
0. **After such a refusal WATCHER stops with a notice and does not try again by itself** (`agents/watcher_agent.py:2157-2184`); a lock of a moment therefore needs a new start by a person. Nothing is added for it here.
1. A store that is damaged for good stops every automatic choice until a person moves it away; a named resume of another study and a fresh start are not touched. WATCHER never chooses automatically (`agents/watcher_agent.py:3504-3523`).
2. The sort by age looks at each file before that; a failure there stops the run with the system's own error, as on main; no study is opened. The same holds for the look at the folder with several workers.
3. The limits of R1 and R2 hold; your R2 finding 5 (two early returns) is on the to-do list.

## Tests on exactly this package, processor only, made-up draws
| File | Result |
|---|---|
| `test_s935a_row_number_sessions` | 18 passed |
| `test_s947a_row_identity` | 21 passed |
| `test_s956a_session_refusal_order` | 17 passed, 1 skipped |
| `test_step1_b123_published_trial_config` | 530 passed |
| `test_step1_bayes_storage_path` | ended; COMPLETION SENTINEL: PASS, 3 gates, 4 of 4 planted faults caught |
| `test_step1_random_screen` | ended; COMPLETION SENTINEL: PASS, 76 of 76 planted faults caught |

Red before, on your R2 form: the five cases of `test_a_study_that_cannot_be_read_is_never_replaced`; s988a measured the damaged trial row and the failed look with several workers red on the form before its lines.

The four pytest files ran on the Kamrui on `rows-r4-20261229`, which has the same programs and differs from this package in two test files, `test_step1_random_screen` and `test_step1_bayes_storage_path`; these two ran on VM101 in the form they have here.

## Logs, sha256
- `test_s935a_row_number_sessions.log` `cdd97fff0ef05502d00df8d0aa7108244b0a498c8c083b2824996d18c7481465`
- `test_s947a_row_identity.log` `7e71bd7c58f8c72224428e5c1eb2a63e6fd691aeec7e0c15f9950ac88d29c66c`
- `test_s956a_session_refusal_order.log` `a4ddc0ed70718544f35d6b49bcfcfa81563c97e249ff9b53e50d4b46399beb3e`
- `test_step1_b123_published_trial_config.log` `0477d5e94792668c51b8f5505a78d880f010a84366deb68baa70b556d0ef9226`
- `test_step1_bayes_storage_path.log` `814604a3d1b35cf6c566ab1b619e593347225e2a16533dbc5493ccb04afca9a7`
- `test_step1_random_screen.log` `d3d936834629927a550037007e463efbb7748065e8d1a1da41e95acaa7e5528d`

This package measures no hit rate.
