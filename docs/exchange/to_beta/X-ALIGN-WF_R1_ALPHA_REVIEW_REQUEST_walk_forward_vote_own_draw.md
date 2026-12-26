# X-ALIGN-WF R1: Alpha review request. CODE review before landing: each walk-forward vote is counted against its own draw (correction 1)

## Prior record

**Searches run** (the lead, 2026-12-26, main `b749211`): `grep -rlE -- "<term>" S | sort -u`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/DAILY3_CONSUMER_CONTRACT_v1.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`. Counts are files.

| Term | Files | Read for this request |
|---|---|---|
| `time_order_key` | 1 | Gemini's review of item 25, by name only |
| `combined.index` | 9 | your `X-E2E-GRADE_R1_BETA_REVIEW.md:34`, `:65`; `docs/LEADS.md:775-806` |
| `e2e_vote_harness`; `e2e_grader` | 21; 19 | by name only |
| `X-E2E-GRADE` | 27 | the review above |
| `exchange of sessions` or `other session` | 15 | by name only |

| Item | Label |
|---|---|
| The fault: vote t is made for draw t in time and counted against row t of the file | ALREADY RECORDED as suspected (rows B203, B235). NEW: shown by run, and its correction |
| Item 26's own correction of the same fault | ALREADY RECORDED (row B235); one function of it is adjusted here |
| **Your sentence of X-E2E-GRADE R1, line 65:** "Use the original zero-based combined record index for both sessions." | **The number of a vote stays what it was: how many draws lie before it. The draw it is counted for changes: the draw at that place in TIME, not the row of the file. Please say whether that agrees with what you meant** |
| Anything that changes a ruling of the owner | none found. The history is not re-ordered and not written |

**Not searched:** the owner's ruling files under `logs/`, the full text of `docs/drafts/`, git history, the hosts, the private repository.

## Request

- **Review class: BEFORE COMMIT,** by your word of 2026-12-26 ("Preserve existing tests and independently verify the correction before landing").
- **Base commit:** `e1cc0bec661c720add80a435b88f0e83f7f96bd5`.
- **Under review:** `pkg/package_c1.diff` alone, 10 files, 27 program lines in, 7 out, in three programs. It is `pkg/package_s899a.diff` and one test line more, which the attack asked for. You were told about 18; the rest are comments, the help text and the way the grader finds the order function.
- **Review clone:** `/mnt/scratch/beta_copies/align-wf-r1-20261226` on VM101, made with `git clone --shared`. HEAD is the base, no remote, the package applied and not committed. Records: `docs/drafts/align_wf_beta_r1_20261226/`.
- **Boundary:** write nothing but your review file. Run things in a temporary directory, on made-up data only. No Step 5, no training, no pipeline step, no card, no real dataset, pointer, draw or ledger file. Nothing touches a rig, an outlet or the power of a machine.
- **Read by whom:** s899a built it, s903a attacked it and wrote none of it (`rec/ATTACK_s903a.md`), the lead read every line.

## What it does

The file stores the evening of a date before its midday. Step 6 votes for the next draw in time: with t draws before it, the draw at place t in time. The two walk-forward programs gave that vote the name and the number of row t. On a date stored evening first that is the other session's draw. Now both put the names, and the draws with them, in time order after loading, by `pool_contract.time_order_key`, the function that the seal, the live grading and item 26 use. The file is only read. A block edge that has a later draw of its date before it is refused, by both programs, and nothing is written.

| Made-up draws | Votes counted against another draw, main | With the change |
|---|---|---|
| Evening stored first | 80 of 80 | 0 of 80 |
| Midday stored first | 0 of 80 | 0 of 80 |
| Mixed | 40 of 80 | 0 of 80 |
| Last date with midday only | 80 of 81 | 0 of 81 |
| An edge inside a date | accepted | refused |

**What it does not touch.** Which output of a survivor votes, the 19 inputs, the training target (correction 2, not built); Step 3, Step 5, Step 6; the live loop's grading, which was right; the 300-draw records; any stored model or its recipe. No switch: the two programs are diagnostic programs, and the gate's own switch is off.

**Old results stay as they are.** Run H's counted figure (`docs/LEADS.md:775-806`) compared almost every pool with the other session's draw. It is not counted again. An old record is told from a new one by the sum of the program that made it, which is in each record already.

**One choice.** The refusal asks whether the rows before the edge are the earliest draws, not whether the edge stands between two rows of one date. In a file stored midday first such a cut is clean; to refuse it too would stop item 26 in practice runs, where played draws are added in time order.

**The attack:** BREAK 1, GAP 0, NIT 3. **The programs hold:** 0 of 991 votes against a wrong draw, 756 on main; no draw from behind the seal reaches a vote; item 26 gives the same votes in 12 of 12 cases. **The BREAK is a test:** `tests/test_grading_link.py`, G30, stores made-up draws evening first and names record t by file row; the new grader refuses it as "stale target". One line sorts those made-up rows by time; nothing the test expects changes. Not changed, stated here: the grader looks for `pool_contract.py` above its own file and, if there is none, takes one from the current folder; two old words in messages; the five cases do not call `retrain_check.py`, `tests/test_retrain_histories.py` does. **An old pool file of evening-first dates is refused by the new grader,** and the grader has a new sum (`e401dc8d8a3b`, before `3ab8ce2a5330`), so earlier run commands that name the old one stop.

**Tests.** On the Kamrui 33 files, main against the change: 1,003 green, the same 81 red on both sides (73 want a git checkout, 8 old attack files). **Owed before the landing, not before your answer:** `test_practice_loop_item54`, `test_grading_link`, `test_loop_wiring`, `test_e2e_vote_ordering`, `mutate_e2e_grader` and what `rec/READY_s899a.md` names. Please leave these to us; they train small models or play the loop. Run one at a time, always with a file name, in a copy of the clone in a temporary folder that keeps `.git`: `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 TMPDIR=<temporary folder> PYTHONPATH=$PWD:$PWD/tests ~/venvs/torch/bin/python3 -m pytest -q -p no:cacheprovider <file>`. **Keep the `env -u` part.** `tests/test_e2e_grader.py` holds the five cases.

## Questions

Allowed answers: `NO OBJECTION`, `OBJECTION` (LIVE or THEORETICAL), `SUGGESTION`, `NEEDS EVIDENCE`.

- **Q1. The pairs.** Is each vote now counted against the draw it was made for, in every order in which the file can store a date, and is there a place left in the driver, the gate or their readers that joins by row? (`scripts/diagnostics/e2e_vote_harness.py`, `e2e_grader.py`, `e2e_walk_forward.py`, `agents/walk_forward_gate.py`)
- **Q2. Unseen draws.** Can the re-ordering let a draw from behind the seal or the cutoff reach a vote, or give a draw another draw's name?
- **Q3. Item 26.** Are its votes the same for the same draws as before? (`agents/retrain_check.py`, `_orderings`)
- **Q4. The refusal at an edge,** and the choice above.
- **Q5. The number of a vote** against your sentence of X-E2E-GRADE R1.

## Files and records

| File | +/- | Lines after | sha256 before, first 12 | sha256 after |
|---|---|---|---|---|
| `agents/retrain_check.py` | 3/3 | 753 | `65d5adbf9d01` | `e7f33d8ed2f76f98470665372c08ab281089773bf4f75e0060031fad8e93f42a` |
| `scripts/diagnostics/e2e_grader.py` | 13/2 | 1423 | `3ab8ce2a5330` | `e401dc8d8a3b8eb68b158f419c7a706436e5069109065df4661acc0b9dc6b5ef` |
| `scripts/diagnostics/e2e_vote_harness.py` | 11/2 | 1469 | `3f2574f924ad` | `654284c6010186bba5aa1a6bc8062055d2e5e4aac12edc537d8ac7be241b3934` |
| `tests/fixtures/wf_gate/attack/attack_wf.py` | 1/1 | 136 | `85ac1430a8c2` | `694f167f9b3c7d6b5e2ccd075979cd8a121b9146da4b351bbf5bae29676394a1` |
| `tests/fixtures/wf_gate/u2/fake_wf.py` | 1/1 | 129 | `542eca3f10a0` | `e755284924c8ff35bf0a733aea3e2c8ecf0c92cb9d37a0d31768ba65ec45d3fa` |
| `tests/test_e2e_grader.py` | 124/0 | 1251 | `64aae2c4d542` | `4820e0ca81e60da771177617f5b484c29d1fae092e4d00663586613afff111f1` |
| `tests/test_e2e_vote_ordering.py` | 2/1 | 398 | `aa8a8f4f5a99` | `5709fc961f0d6eb02249cacda0dd490081d51f32934cb5f18594450461512c57` |
| `tests/test_grading_link.py` | 1/0 | 3555 | `715592aec9b3` | `5a17a564d3146b55c08059d8f0795c840856864b3c6f5ee26d26ed66d0f121d4` |
| `tests/test_retrain_histories.py` | 1/1 | 2447 | `15a16fc4007e` | `927fc00059493780a52a348b67e94a2cdad85c1b080c8ac97d9e38153d48f05e` |
| `tests/test_step1_screen.py` | 2/1 | 763 | `c7d93a6431bb` | `5471c1ab7c956f59d1698b3bbd767d3cfb77861206b5807a35501257ebc58622` |

| Record | sha256 |
|---|---|
| `pkg/package_c1.diff` | `1632169e5fcf6c836b9b5358b2e128a65ee67d5ec4e5d773a54175a14e17da30` |
| `pkg/package_s899a.diff` | `a98f6b66201a9f5a204f5c411570954420d5a3f917238f770e38cd404af9a878` |
| `rec/READY_s899a.md` | `0ef7b3318327387f02390350a6b72d7eb734208c9424a15c34f8ab2a291b683e` |
| `rec/ATTACK_s903a.md` | `7aa6664e144b1009eb4ba05f034bbda03c873ff9be8e2d9d97cfa55458993d9c` |
| `rec/PAGE_s894a.md` | `aaa6bd801e0dd2f6ae32dc6f87568b697d48102e0a99a2d8d59455b86690e4f2` |
| `rec/ATTACK_s896a.md` | `fc2f1cc914da9d84be146707de152db4ceefa9afa7b856e25d586aa65baf979d` |

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
