STOPPED-MEMORY: none.

# READY: B156 landing preparation, round 3 (s615a, 2026-12-23)

Base: eb11b1b902b2fcd89317cd3c74960e6df0755d99 (first command, `git rev-parse HEAD`, equal)
Proof folder: none. Scratch folder: `~/s615a_scratch` on the Kamrui (remove at landing).

## Prior record

Searches run:

- `grep -rln B156 docs --include=*.md`: `docs/TODO_CONSOLIDATED.md`, `docs/drafts/step5_b136_20261211/PROOF_REPORT_d2_20261215.md`,
  `docs/exchange/from_beta/X-PROOF-ROUTINE_R1_BETA_REVIEW.md`. This covers the catalog, rulings, proposals, chapters, audits,
  backlog, leads and exchange files.
- `grep -nE '^\| B(149|150|156|19[89]|20[0-9]) ' docs/TODO_CONSOLIDATED.md`: B156 is line 422, open. B201 is the last number used.
- `grep -rnE 'BOUNDARY.*(scan|land)|serial_suites|serial list' docs/TODO_CONSOLIDATED.md`: only row B156 asks these two questions.
- The 24 input files: `sha256sum -c SHA256SUMS_lead`, all OK. Read in full: `CHECK_s606a.md`, `ATTACK_s480a.md`, the cx-b156j READY,
  proof list and runner.

What decides this item: the advisor block of 2026-12-23 8:43 AM, point 3, as quoted in the brief. Earlier rulings are quoted in the
cx-b156j READY. Attacks: s455a, s464a, s469a, s480a. Check: s606a.

| Item | Label |
|---|---|
| Four review files added | ALREADY RECORDED as missing (s606a section 7, point 1). Done here |
| A4 and A7 as strict expected-failure | ALREADY RECORDED (limits, round 5; form decided 12-23). Done here |
| Runner: base, `rg`, memory rule, package check | ALREADY RECORDED (s606a section 5). Done here |
| The final review files run in full on round 5 | NEW. s606a had only older versions |
| The A7 mark can hide a lost T7 fix inside its own file | NEW, measured. See "Limits" |
| Three suites compare `/dev/shm/prng`, not two | ALREADY RECORDED in part (s606a names two and mentions the third) |

Nothing here changes a ruling. Not searched: VM101, SER8, archives, the private repository, and `logs/e2e_session` (not in this
worktree). The reports of s455a and s464a were not in my inputs; I know them only through their test files and the later reports.

## What is in the package

`package_b156_land.diff`: seven new files, no other path. It applies on eb11b1b with `--whitespace=error`.

| File | Against its source |
|---|---|
| `scripts/proof_lane.py` | byte-identical to round 5 (`262f4345...`) |
| `scripts/proof_lane_policy.conf` | byte-identical to cx-b156j (`88843548...`) |
| `tests/test_b156_proof_lane.py` | byte-identical to round 5 (`72dfa2d2...`) |
| `tests/test_b156_proof_lane_attack_s455a.py` | as written (`e782e63e...`) |
| `tests/test_b156_proof_lane_attack_s464a.py` | as written (`25863627...`) |
| `tests/test_b156_proof_lane_attack_s469a.py` | as written (`ed8a6b23...`) |
| `tests/test_b156_proof_lane_attack_s480a.py` | matched `87dab992...`, then the two marks below; now `4dba0429...` |

All four review hashes matched. The to-do hunk of cx-b156j was left out.

## The two marks

Both are `pytest.mark.xfail(strict=True, raises=AssertionError, reason=...)`, as s469a's file does for T5. They add six lines.

| Limit | Mark | The GAP its reason names |
|---|---|---|
| A4 | `tests/test_b156_proof_lane_attack_s480a.py:139` | a `.pth` file a suite writes into the interpreter runs in every later suite and can turn its failure into PASS |
| A7 | `tests/test_b156_proof_lane_attack_s480a.py:224` | a child that sets its own environment gets the other Git transports back |

| Check | A4 | A7 |
|---|---|---|
| As delivered | xfailed | xfailed |
| Marks ignored (`--runxfail`): the red is the stated one | the third suite is recorded PASS, not FAILED | `own-env` and `widened` reached the helper |
| Cause removed, in a scratch copy of the test | `XPASS(strict)`, red | `XPASS(strict)`, red |

How the cause was removed: for A4, the suite writes its `.pth` into the clone and not into the interpreter. For A7, the child keeps
`GIT_ALLOW_PROTOCOL=file`. The runner code was not touched, so this shows that the marks go red, not that the limits can be fixed.

## Test counts

Each file alone, `MemoryMax=4G`, `MemorySwapMax=0`, two threads. At least 18 GB was available before each start. The highest peak
was 63 MB. No kills.

| File | Exit | Result |
|---|---|---|
| `test_b156_proof_lane.py` | 0 | 12 passed (pytest); 12 OK (unittest, the runner's form) |
| `..._attack_s455a.py` | 0 | 36 passed |
| `..._attack_s464a.py` | 0 | 34 passed |
| `..._attack_s469a.py` | 0 | 32 passed, 1 xfailed (T5) |
| `..._attack_s480a.py` | 0 | 16 passed, 2 xfailed (A4, A7) |

The files hard-code the scratch root `/tmp/b156f_scratch`. I moved it in memory with a driver, the way `run_review_suite.py` shows. No
test file was changed for this. Logs: `~/s615a_scratch/logs/`.

## The proof runner

`run_b156_proof_kr.sh NEW_ROOT OUT BASE_SHA` replaces `run_b156_proof.sh`. It does what the brief asks: the full base sha, no `rg`, one
file at a time in its own 4 GB scope without swap, a wait under 6144 MB, and STOPPED-MEMORY without a rerun. It pins the blob ids of
all seven files, so a missing review file stops it. It also requires the B156 to-do edit in the commit.

- `bash -n`: exit 0.
- **Dry check**, one file, `ALLOW_UNCOMMITTED=1`: `test_b156_proof_lane_attack_s480a.py`, rc 0, peak 63 MB, 0 kills, ended `B156_KR_DONE`.
- **Refusals tried, all nine stopped before OUT was made:** short sha, other sha, package not committed, linked worktree, main
  checkout, OUT under `/tmp`, OUT in a work tree, `MINFREE_MB=100`, one review file missing.
- **Not run:** a start with the package really committed, because I may not commit. The checks for "one commit on the base", "no other
  path" and "fresh clone" have only been seen refusing or not reached. The STOPPED-MEMORY branch was not triggered either; it is the
  same code as in the B161 runner.
- For the model I also read the B161 runner, proof list and results so far on this machine, read-only.

## To-do rows

`todo_rows.txt` has five edits. In a scratch clone with the package and all five, `todo_landing_check.py --base eb11b1b...
--include-untracked` passes (exit 0, one note: fill the B156 hash after landing). Without them it fails on the missing to-do change
and on rows B149 and B150.

The serial list and the BOUNDARY question are proposed as rows B202 and B203. The numbers are the next free ones on eb11b1b; they
are the lead's to give.

## Stopped on

Nothing. No change to B156's own code was needed.

## Limits

1. **The A7 mark hides one thing.** The A7 test first checks that the T7 fix holds for a child that inherits its environment. That
   check also raises `AssertionError`, so if the T7 fix were lost, the test would still be xfailed. I removed the T7 fix in a scratch
   copy: s480a's file stayed green, and s469a's `test_T7_new_lane_git_allows_only_file_and_local_push_still_works` went red. So the
   loss is caught, but only by s469a's file. The A4 test has the same shape: its control check raises the same exception.
2. **The runner accepts only eb11b1b.** If another package lands first, the base sha must be changed and the package applied again.
3. On the Kamrui and SER8 a proof lane whose `origin` points at the main checkout is refused. The lane setup must drop or repoint it.
4. `test_step23_auto_proof.py` is VM101 only. The runner names it and does not run it, so the lead must run it there.
5. B156's other stated limits (T5, N2, N4, 10, 12, 13, 14) are unchanged. Only T5 was tested here.
6. Gate 22 was not run. No proof was run. Nothing here measures hit rate.
