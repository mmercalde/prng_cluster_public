# X-M1-STEP1-ROWS R4: Alpha review request. CODE review before commit: the folder is read once, the refusal names the real cause (your R3 Q1 and Q4), and one test file's list

## Prior record
**Searches by the lead** on main `6fabcee`, 2026-12-29, `grep -n`: `_glob`, `_mpglob` in the two programs; `exists but`, `nothing was written`, `could not be read`, `no folder` in `tests/*.py` and `utils/step1_sampler.py`; `default_resume_pick`, `read_study_identity`. Those of R1 to R3 stand. Nothing beyond the choice of the study was searched, by the owner's word.

| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-STEP1-ROWS_R3_BETA_REVIEW.md` | Q1 LIVE (a second scan by `glob` swallows an error and opens a new study), Q4 LIVE (a locked read is told as a failed commit); Q3 THEORETICAL; Q2 no objection; Q5 one read instead of two | ALREADY RECORDED; Q1, Q4 and Q5 closed here |
| your R3, Q3 (a nested `KeyError`, several workers) | not built | the owner's word below: it goes to the backlog, a to-do row of its own in the next documents set |
| The owner, 2026-12-29, 10:08 AM | "For Step 1, have Beta inspect the exact test-file correction before the code landing. This does not require restarting R3 or commissioning another full review." | question 3 |
| The owner, 2026-12-29, 10:12 AM | "The proposed Step 1 R4 corrections remain appropriate. Reuse the successful directory listing rather than scanning twice, preserve existing study continuation, correct the diagnostics and inspect the exact test-file amendment. Preserve the deferred partition-path finding in the backlog. Nothing gets omitted." | the order for this round |
| `tests/test_discovery_boundary.py:1229-1255` on main | the gate holds the three Step 1 programs to registered lines; the note of 12-22 there asks for the landed commit of row B166 | ALREADY RECORDED |

Nothing CHANGES A RULING. **Not searched:** other hosts, the private repository, live studies.

## Request
- **Review class: BEFORE COMMIT.** Base `fb42120`; your R3 form stood on `5c42f74`; between them, and up to main `80fb74a`, lie exchange documents only.
- **Under review:** `package_step1_rows_r4.diff`, sha256 `687041e66c77a32e68f80493a0db5cdea82bcf351ef80587c7a2591c81f5f233`. **New since R3, and alone under this review: 29 program lines in, 21 out, in `window_optimizer_bayesian.py`, `window_optimizer_integration_final.py` and `utils/step1_sampler.py`, their tests, and the list in `tests/test_discovery_boundary.py`.** Nothing else has changed.
- **Review clone:** `/mnt/scratch/beta_copies/rows-r8b-20261229` (tree `d8cdeca2521edf01d4c38f1f96c8bcb973004dce`); the package beside it, `.diff`; your R3 form, `/mnt/scratch/beta_copies/rows-r7-20261229`; what is new alone, `/home/michael/tfm_inbox/vm/lead_20261224/s992_rows/delta_since_r3.diff`; the one test file alone, `test_only.diff` beside it; logs, `/home/michael/tfm_inbox/vm/lead_20261224/s992_rows/logs/`.
- **Boundary:** main is for READING only (the owner's permanent rule, 2026-12-28, 7:56 PM): no program, test or probe is imported or run from main's folder or with main on the program path. Step 1's export writes `results/` beside its own program file (`integration/sieve_integration.py:313-318`), so changing the working folder is not enough. For a comparison take the base commit in a scratch copy. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`. Made-up draws and the harness's stand-in sieve only: no card, rig, real study or real search.
- **Who did what, all Claude:** the lead wrote the programs and tests; the finisher wrote the list and the tool that makes it, the lead ran that tool on this form; s989a read the list's first form (BREAK 0, GAP 0, NIT 0), s992a read this round without having written it: BREAK 0, GAP 0, NIT 3, `/home/michael/tfm_inbox/kr/s992a/docs/drafts/m1_rows_r4_read_s992a/ATTACK_s992a.md`. Its first nit is closed (point 2, last sentence) by the lead, with a test, and read since by nobody else; the other two are limits 3 and 4.

## What changed since R3
1. **Q1 and Q5.** Both places that choose a study automatically keep the names of the ONE `os.listdir` and take from them what begins with `window_opt_` and ends with `.db`, sorted by age as before. No second scan. A missing folder is an empty list, as before; every other failure of the listing stops as in R3.
2. **Q4.** The refusal shows the database driver's own error ("OperationalError: database is locked") and no longer Optuna's words of a commit. The way to it existed as three lines in `read_study_identity`; it is one small function now, `driver_error`, used at both places. A failed look at the file says "could not be checked", and no message says any more that a store "exists" when only the look at it failed. "Nothing was written" is "nothing was written to a study". With several workers a folder that cannot be read is refused as with one, with the folder and the cause, and no longer by the bare system error.
3. **Tests.** Your scan sequence on both roads; the exact words for a locked store, a failed look at the file and one at the folder; the case that you called misnamed is "no study yet".
4. **The list in `tests/test_discovery_boundary.py`:** the package's 43 changed places in the three Step 1 programs stand beside the earlier landings, held by the sha256 of the added lines; row B166's entries get their landed commit `aafa0c0`. No gate is loosened; without the list the package turns gate G-NONSCREEN red.

## Every refusal text of the choice
| Text | Moment | What is known then |
|---|---|---|
| one worker: "the folder optuna_studies could not be read (error). No study was opened in its place and nothing was appended to it" | the listing fails | no file was looked at |
| one worker: "study file X could not be checked (error). ..." | the look at the file fails | not whether it is there |
| one worker: "study X could not be read (the driver's error). ..." | the store is there, reading it fails, at the load or later | the study was not judged |
| several: "automatic resume refused before any worker starts: the folder optuna_studies could not be read (error); no other study is taken or opened ..." | the listing fails | as above |
| several: "... its store X could not be read (the file could not be checked, error)" or "(the driver's error)" | the look, or the read | the first form does not say that the file exists |
| "Study DB not found", "Could not load X (KeyError)" (one line, the choice goes on) | the file is truly absent; the store was read and has no study of that name | confirmed absence |

## Questions
- **Q1.** Is there a failed read left, on either road, behind which another study or a new one is opened, your R3 Q3 apart?
- **Q2.** Is each refusal true for the state as it stands?
- **Q3, the owner's request.** Does the list register exactly this package's lines and weaken no rule of that test?

## Limits
1. Your R3 Q3 stays open by the owner's word: with several workers (WATCHER uses one) a damaged row that Optuna answers with a nested `KeyError` can still count as "no study of this name". Beside it, seen by s992a: that road reads a study's identity and not its trials, so it can choose a study with a damaged trial row, which one worker refuses. Both go into the backlog row.
2. The limits 0 to 3 of R3 hold, WATCHER's stop after a refusal among them.
3. An entry that vanishes or cannot be looked at while the names are sorted by age stops the run with the system's own error, on both roads, as on main; no study is opened.
4. A folder that carries a study's name is refused with the driver's words "disk I/O error".

## Tests on exactly this package, processor only, made-up draws (the four pytest files on the Kamrui, the three scripts on VM101)
| File | Result |
|---|---|
| `test_discovery_boundary` | complete, exit 0; 87 of 87 planted faults caught |
| `test_s935a_row_number_sessions` | 18 passed |
| `test_s947a_row_identity` | 21 passed |
| `test_s956a_session_refusal_order` | 18 passed, 1 skipped |
| `test_step1_b123_published_trial_config` | 530 passed |
| `test_step1_bayes_storage_path` | complete, exit 0; 4 of 4 planted faults caught |
| `test_step1_random_screen` | complete, exit 0; 76 of 76 planted faults caught |

Red before, on your R3 form: `test_the_folder_is_read_once` and the four cases of the exact words (`logs_vm/s956_on_r3_form.log`).

## Logs, sha256
- `test_discovery_boundary.log` `a2b9925eb243c53e561d93b09942109e58c8dc766a26ae2f2235924ebf612a08`
- `test_s935a_row_number_sessions.log` `ab97f9eecf03842963ead83bd51bdd5344022a1deffa2e7bc05456a038bbd145`
- `test_s947a_row_identity.log` `33bc3368fc4640ea535cf0ed45f14ea2c81277b235f83bfd7328b8f11df75ca6`
- `test_s956a_session_refusal_order.log` `f813753739b8ccbe0d485a0b2d2a853a67b0d2c4bb58947404d19494a2f54986`
- `test_step1_b123_published_trial_config.log` `47998286da49bbeabaa02fb6687f5fe16e1cd17483e95eb58c2ce4dab916c456`
- `test_step1_bayes_storage_path.log` `9e81d5e8192839aa878e44f05e39fcb28c457dfd6e03fae3840a5bd2a81b899e`
- `test_step1_random_screen.log` `326ef30fa268000fbb817578888fbd1e488bc90ee95743c4af8f724e395572a8`

This package measures no hit rate.
