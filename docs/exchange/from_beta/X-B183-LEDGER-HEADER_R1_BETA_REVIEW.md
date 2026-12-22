## Prior record

1. **ALREADY RECORDED — Finding 1.** The request omitted the earlier stream-binding contract. See `docs/exchange/from_beta/X-OUTCOME-K125_R1_BETA_REVIEW.md:57–59`, `docs/exchange/from_beta/X-ITEM6-PLAN_R3_BETA_REVIEW.md:45` and `docs/drafts/item6_v1/READY_ITEM6_LANE_A_20261130.md:74,137`. They require refusal of crossed streams and an unbound ledger holding records. The new empty-state exception preserves both checks. For Q5 the original setup order also matters. RF:2738 explicitly pairs the ledger with its lock. RF:2792 names the three data files.
2. **ALREADY RECORDED.** RF means `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`. I checked the local original at RF:212–215,2738,2792,2904,2931,3076–3081,3174,3236,3258 against `docs/TODO_CONSOLIDATED.md:383,426,433,443`. B133, the B176 dependency, K1, A1–A3, the two boundary limits and O1 remain separate as described in the request. No change to a ruling.
3. **NEW measurements.** The raw-file comparison, binding matrix, K4 dry runs, due-target checks and late receipts below use synthetic files. The late-receipt scenario itself is **ALREADY RECORDED** in `docs/drafts/b183_refit_20261222/ATTACK_s462a.md:113–117,228` in the review clone.

I searched tracked docs including Beta rulings, proposals, chapter audits, TODO, drafts and exchange, plus the local owner rulings, for B176/B183, setup headers, four files, locks, stream binding and receipt loss. I searched production source on `e0b341c` and checked the changes through the review base for file names, reader calls, seal damage, setup writers and binding. I read the learning-loop section of `CLAUDE.md:43–68`. I did not search other machines, private archives or live data. The underlying option (i) memo listing the four files was **UNAVAILABLE** in the records searched.

# X-B183-LEDGER-HEADER · R1 · Team Beta · 2026-12-22

Before commit. Both checkouts were at `019c1629f2465f220dcdc3307858c458ce4c5320`. Code anchors below refer to the applied package in `/home/michael/tfm_worktrees/b183-beta-r1-20261222` unless marked BASE.

Main checkout, `git status --porcelain` at first read

```text
?? docs/exchange/to_beta/X-B183-LEDGER-HEADER_R1_ALPHA_REVIEW_REQUEST_header_line.md
```

Review clone, `git status --porcelain` at first read

```text
 M agents/watcher_loop.py
 M pool_contract.py
?? docs/drafts/b183_refit_20261222/
?? tests/test_b183_ledger_header.py
?? tests/test_b183_reader_survey.py
```

| Question | Position | Severity |
|---|---|---|
| Q1 · K4 deferral | NO OBJECTION | — |
| Q2 · Reader coverage and B133 | NO OBJECTION | — |
| Q3 · H16 part 4 | NO OBJECTION | — |
| Q4 · Exact header and physical lines | NO OBJECTION | — |
| Q5 · Files covered by the exemption | NO OBJECTION | — |
| Q6 · Binding and zero bytes | NO OBJECTION | — |

## Q1 · K4 can encounter supplied headers today

I found no landed setup writer on main. The CLI does accept an existing stream under an eligible root with the matching ledger path and lock. I called unmodified K4 `main` in dry-run mode on a synthetic setup, then on a setup with a sealed record. Both returned 2 and `ERROR_BACKLOG_STATE_UNKNOWN` at the ledger. File hashes stayed unchanged. See `scripts/outcome_known_backfill.py:107–124,307–333,357–382`.

Deferral to B176 is sound. The refusal is explicit. The empty-file hook always returns false and the three validators reject the header object (`scripts/outcome_known_backfill.py:132–215`). B176 needs both header-only handling and a skip that continues validating subsequent records. Enable S07–S09 as ordinary tests then and update S06, which currently pins the refusal of both header-only and zero-byte files (`tests/test_b183_reader_survey.py:164–201`).

## Q2 · Reader coverage

I found no additional reader with different behavior and no B133 damage decision based on a physical line count. B133 builds its evidence from returned entries, file existence, receipts and previously graded line/hash pairs. Tuple entries keep their line numbers throughout grading (`pool_contract.py:1379–1383,1403–1434,1650–1663,1819–1836`). A receipt naming the header still gives `RECEIPT_NAMES_OTHER_BYTES` (`tests/test_b183_reader_survey.py:107–115`). Inserting a header into an already sealed file without adjusting references would invalidate identities. Fresh setup precedes sealing.

Physical counting is intentional in append and boundary capture. It makes the first post-header receipt name line 2. Both pre-dispatch checks use the final newline. Chapter 13 and the loop look up the physical line and digest (`pool_contract.py:420–453`, `agents/watcher_loop.py:748–764,1012–1017,1696–1701,1794–1798`, `chapter_13_diagnostics.py:329–335`). The ordinary receipts, known-time and intake readers select by schema (`pool_contract.py:478–496,592–602,736–753`).

## Q3 · File loss and target damage

The existing zero-byte file is the right comparison for H16's **grading** check. Only absence beside closed ledger entries adds file-wide `RECEIPTS_FILE_LOST` (`pool_contract.py:1650–1652`). This comparison grants no permission for K4 to accept zero bytes.

I supplied one unreceipted record, its due target and a second due target with no record to `_read_seal_files` and `grade_ledger`, with and without a ledger header. The line graded `ERROR_SEAL_UNPROVEN` in all six cases. The named target got `ERROR_SEAL_DAMAGED` from `LINE_NO_RECEIPT` in all six. The other target got `ERROR_MISSING` with present empty or header-only receipts and `ERROR_SEAL_DAMAGED` with missing receipts. See `pool_contract.py:1230–1235,1424–1430,1479–1505`. H16's assertion is specific to its fixture.

## Q4 · Exact bytes

The LF split numbers lines before filtering. An open tail returns first. Only physical line 1 can take the skip. The length, full bytes match and UTC calendar construction exclude CRLF, extra bytes, invalid dates and second 60 (`pool_contract.py:99–106,465–475,798–811,835–849`). H17 passed its 70,972 candidates (`tests/test_b183_ledger_header.py:811–835`). In 99 independent raw-file combinations including years 0001 and 9999, repeated headers, invalid bytes, blanks and open tails, every returned tuple matched BASE after removing only the expected closed first header.

## Q5 · The fourth file

The two exemptions agree with RF:2931,3174,3258 and H18 (`tests/test_b183_ledger_header.py:843–861`). I infer the ledger lock is the fourth file from RF:2738,2792 and the existing-lock requirement. RF:3076–3081 does not enumerate the four. The ledger lock must already exist while the floor lock can be created on first use (`scripts/outcome_known_backfill.py:107–124,287–297`).

With headers in the ledger, receipts, floor log and ledger lock, my synthetic stream bound fresh. Adding a grades header produced `STREAM_UNBOUND_LEDGER`. The grade reader returned that object as a grade (`agents/watcher_loop.py:507–514`, `pool_contract.py:1543–1554,1573`). Spell out the four paths in B176 and test first binding against its actual setup output. There is no basis here to exempt grades.

## Q6 · Binding

The existing binding and crossed-path checks run first. Only the missing-binding branch exempts the two exact whole-file headers. The known log already had its own exception. The positive-size test predates B183 (`agents/watcher_loop.py:478–514`, BASE `agents/watcher_loop.py:504–510`, `pool_contract.py:814–824`). In 972 combinations of ledger, receipts, grades and known log, all matched the expected result, with 54 fresh bindings. A zero-byte ledger beside header-only receipts binds fresh. B176 should check for truncation after setup, including the inverse pair, in line with RF:2792,3076–3081.

## Other findings and recorded limits

2. **NEW · H16 prose still says missing equals empty.** Update the docstring and part 4 comment at `tests/test_b183_ledger_header.py:641–643,730` to match the correct assertions at lines 752–761. This is a test documentation issue.
3. **ALREADY RECORDED · Boundary limits.** The boundary saves both files and compares only the ledger prefix (`agents/watcher_loop.py:758–764,775–805,820–828`). I appended a matching receipt after the boundary for a pre-boundary line. Classification moved from `PARTIAL_SEAL` to `SEALED`. In a separate case a second receipt with an earlier timestamp moved the selected time from 12:00 to 11:00 UTC while classification stayed `SEALED` (`pool_contract.py:490–496`). Both results held on line 1 without a header and line 2 with one. This measures the reader and classifier only. RF:3174,3236 assign the open-cycle setup refusal to B176 and call for recording Limit 2. The current rows at `docs/TODO_CONSOLIDATED.md:426,433` still omit those notes.

## Verification

I verified the request copy, both BASE hashes, all four package hashes and the draft folder's `SHA256SUMS`. `git apply --check` on main and `git diff --check` in the clone passed. With `~/venvs/torch` active and synthetic outputs under `/tmp`, pytest reported 29 passed and 3 strict expected failures for B183, 56 passed for B133 and 75 passed for K4. With `--runxfail`, S07–S09 each failed at the expected refusal. I read the broader suite and mutant results in `READY_s538a.md:148–166,174–182` without rerunning them. No live files, pipeline, workers or rigs were used. No hit rate was measured.
