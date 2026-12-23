## Prior record

**X-NOTICE-WRITER · R1 · Team Beta · 2026-12-23 · Before commit**

1. **ALREADY RECORDED — governing output rule missing from the request's account of Q4.** The request names REV9 but leaves out its status-output gate and the controlling publication schema. I checked the REV9 copy in the X-U0-LABEL review records against `docs/TODO_CONSOLIDATED.md:499` (C25, SHA256 `d249f7ed897e326c630fb77f87d9a0b549b611bc498350b82ae8a4bdf775a39a`). REV9:50–51 gives precedence to `docs/DATASET_PUBLICATION_SCHEMA_v1.md:39–56`. Both the ID and its `.json` filename carry the digest prefix. RF:575–576,4347 and REV9:2064–2072,2757 distinguish local storage from showing a notice in status. The latter is checked for the protected **values**, wherever they appear. The later notice rulings govern what the writer stores. This distinction matters to Q4 even with the approved A3 key test unchanged.

I searched the catalog, Beta rulings, proposals, chapter audits, TODO, backlog, leads, exchange and wider docs for the request's module, API, error and thread names, owner notices, staged names, repeated keys, read-back duplicates, `seal_shown_by` and recursive path creation. I checked the submitted briefs and attack records, X-U0-LABEL R1 Beta:5–9,43–55 and the local owner record (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, RF).

- **ALREADY RECORDED** — B133, B176, B193, B195 and B201 (`docs/TODO_CONSOLIDATED.md:399,442,459,462,467`), RF:4357,4708–4723,4755–4756,4781–4782,5022–5031,5080,5098, the attack limits and the incompatible grade inputs in `ATTACK_s572a.md:197–209`. The raw append scan error is also recorded at `ATTACK_s590a.md:56–65`.
- **NEW** — the cross-file v2 retry, regular-file replacement, post-open missing-file error, repeated-member depth example, additional output paths and deep missing directory chain below. **CHANGES A RULING** — none.
- **Not searched** — live data or ledgers, other machines, archives, remotes, private drafts of the contract or the planned wiring.

## Snapshot

I read `160fec9e259331798efe9aeeeabff88665d4bc79` in both trees. The diff from build base `eb11b1b902b2fcd89317cd3c74960e6df0755d99` contains only exchange documents. All four final file hashes and all 15 record hashes in the request matched. I rechecked the four files and both trees' status before writing.

`git status --porcelain` in `~/tfm_worktrees/nw-beta-r1-20261223`

```text
?? docs/drafts/notice_writer_landing_prep_20261223/
?? tests/test_owner_notice.py
?? tests/test_owner_notice_attack_s572a.py
?? tests/test_owner_notice_attack_s581a.py
?? utils/owner_notice.py
```

In `~/distributed_prng_analysis`

```text
?? docs/exchange/to_beta/X-NOTICE-WRITER_R1_ALPHA_REVIEW_REQUEST_owner_notice_writer.md
```

N = `utils/owner_notice.py`, P = `pool_contract.py`, T = `tests/test_owner_notice.py`, S572/S581 = `tests/test_owner_notice_attack_s572a.py` / `tests/test_owner_notice_attack_s581a.py`. Record names below are under `docs/drafts/notice_writer_landing_prep_20261223/`. C = `nw_g916a_prompt.txt`.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 Append | OBJECTION | THEORETICAL — reproducing a duplicate requires replaying a read v2 seal into a different file containing v1, which no current caller does. |
| Q2 Reader | OBJECTION | THEORETICAL — an injected missing-file error after a successful open silently empties the result, with no such failure observed on local storage. |
| Q3 Bracket scan | NO OBJECTION | — |
| Q4 Output | OBJECTION | THEORETICAL — the exposed values require atypical filenames or foreign fields and no current caller displays this output. |
| Q5 Errors | OBJECTION | THEORETICAL — a valid path with 1,050 missing directories exhausted the stack, well beyond the staging paths in use. |
| Q6 Paths | NO OBJECTION | — |
| Q7 v1 match | NO OBJECTION | — |
| Q8 G2 | SUGGESTION | — |
| Q9 Tests | NO OBJECTION | — |
| Q10 Limits | SUGGESTION | — |

**No LIVE objection holds this landing.** I found no import of this module in tracked Python at HEAD. The following distinctions matter before the first caller uses it.

### Q1. Sync order holds. A read seal loses the v1 match.

For cooperating writers on a stable path I found no early success. N:1500–1526,1575–1603 holds the lock through the file and parent syncs. N:1466–1491 checks the byte count, flushes and syncs, including a torn-tail close. The two deliberate alternatives to finding the exact v2 line are a matching v1 key and a `BACKUP_DIFFERS` path already recorded for the target (N:1537–1578, RF:4782). A lenient v2 read compares the stored identity, without revalidating the body (N:1401–1411,1541–1552, C:109,115).

**Reproduced with all three codes and five allowed states.** Write a grade-built v2 notice to A and its matching v1 line to B. Append the original builder result to B → `False`. Read A and append that result to B → `True`, two lines. Retry → `False`. N:1135–1169 attaches the legacy key only in memory. N:278–285,1612–1613 recreates the wrapper without it. N:1553–1554 then skips v1 matching. This does not affect an ordinary same-file retry. Require retries from the grade when v1 may exist, or reject a read-back seal when legacy matching is needed. The stored v2 line lacks the dataset digest needed to recover that key.

Separately, replacing the regular file with an empty regular file just before the duplicate sync returned `False` with zero notices at the path. N:1423–1427 reopens by name after N:1524–1526. This took a second actor ignoring the lock. Keep replacement and rotation under the same lock.

### Q2. Part B works at the ruled steps

Injected `MemoryError` and `RecursionError` at split, parse and post-parse depth check each produced only `NOTICE_WRITE_FAILED`, with no cause, context or partial result (N:1369–1417,1612). Scan and result-copy faults escaped raw. Record-list growth at N:1418–1419 is also outside those handlers on both paths, by inspection. Treat G1's four locations as examples. Acceptable for this landing. Before wiring, cover resource failures at the public boundary or ensure the caller reports the fixed failure and treats the result as unknown.

**Separate silent case.** With one good line, I opened the actual synthetic file and injected `FileNotFoundError(ENOENT)` from its `read()`. The reader returned `[]`. The control returned one. N:1341–1349 treats that error anywhere in the context manager as an absent path, and N:1609–1611 returns empty. Restrict missing-file handling to open. After open, a read or close failure should report `NOTICE_WRITE_FAILED` (C:168). This was fault injection, not an observed ext4 failure.

### Q3. Count the nesting in the bytes

The scan and parsed depth agreed on 1,000 generated cases with mixed objects, arrays, quotes, escapes and brackets at depths 1 through 192, including 128 and 129 (N:422–464, S581:287–311). There is a distinction for repeated names. Add two members named `x` to a good outer object, first 128 nested arrays, then zero. The scan skips the 129-level line. Python keeps only the last `x`, so the resulting object is shallow. I confirmed append then writes a new line. This follows the explicit raw nesting rule in `nw_g918a_prompt.txt:54–58`. I found no valid deeper syntax passing the scan.

### Q4. Key filtering leaves other values visible

The labelled fields and B193 evidence follow the intended rules (N:245–246,467–480,1656–1717, `utils/staged_label.py:28–44`, RF:4781). With both flags false I reproduced two other paths.

- **Built** — set `ERROR_BACKLOG_STATE_UNKNOWN.seal_shown_by` to the candidate's synthetic filename. The candidate field became a staged label while the filename remained intact. A 64-hex digest also survived in that field. It is a bare filename distinct from the three fields listed in the request (N:202,235,625–630,835–848,1677–1679).
- **Read** — a valid envelope with an ID in `message`, a digest in `reason`, or both in `sources.extra` retained them. Recognized sensitive keys beside them were dropped. The reader accepts these values and the scrubber copies leaves (N:1401–1411,1616–1653,1677–1679). No unusual key spelling is needed.

Before status output, enforce the code's allowed fields and types, rebuild fixed text, and ensure permitted filenames cannot expose staged names. Test the final serialized status against the protected values in REV9:2757. Key filtering alone cannot establish that property.

### Q5–Q6. Errors and paths

I found no additional text or chain on the fixed errors under test with a clean caller context (N:254–268,334–343, S581:269–283). A separate raw error took no mock or depleted caller stack. With the default 1,000-frame limit, append to a fresh temporary root followed by `d/` repeated 1,050 times and the correct basename raised `RecursionError` before creating the first directory. N:1281–1296 uses recursive parent creation and catches filesystem errors only. Iterative creation or translating this failure would close it.

A2 is accurately described. N:1194–1231,1296–1315 checks ancestors by name and protects the final component on open. I found no final symlink traversal or FIFO hang. S581:193–211 passed the swaps for file and lock. The blocking exclusive lock at N:1511 can still wait on another holder. The Unix socket fixtures were unavailable here.

### Q7. Equal keys where both builders produce a notice

P:199–200,211–213,531–541,560–562 and N:350–355,572–586,1102–1146 use the same six fields, date/session projection and canonical ASCII bytes. I matched all five state/code pairs, including null, with different writers and a combined index. I also made both synthetic ledger and receipt paths directories. P:1664–1685 produced both previously unsampled unreadable-file codes. A grade from P:1510–1534 with a named arm matched v1.

Coverage is narrower than main's. With no arms and no entries, the same test produced a null arm. P built a v1 notice and N:608–611,1117 refused it with `NOTICE_BAD_RECORD`. This is the recorded wiring risk at `ATTACK_s572a.md:204`, not a different computed key. Preserve RF:4722's joint migration and grader error-handling notes.

### Q8. G2 can wait until wiring

I injected memory failures on duplicate file sync, new file sync and directory sync. Each escaped raw, the lock was free and retry returned `False`. A failure before writing left retry to return `True` (N:1423–1483,1586–1603). Include append's bracket scan and serialization in the limit (N:1381,1586, `ATTACK_s590a.md:64–65`). I reproduced both. Before wiring, ensure either the module or the caller turns these into a fixed failure with unknown durability and retries from the original record. An `OSError` handler alone misses them (P:2061–2065).

### Q9–Q10. Test evidence and limits

I invoked the expected failures directly with setup and cleanup. F9 found the ID in all three frames, A2 found the redirected file with one notice and its lock, and A4 saw raw `TypeError` for an integer return (S572:228–237, S581:115–130,158–168). Narrow A4's wording. A bytes return gave `NOTICE_BAD_PATH` at N:1249–1251. Only the invalid protocol result in this pair raised raw.

I applied each deletion in `READY_owner_notice_land.md:133–158` in memory, separately. S581:401–442 passed the control, failed the split mutant with `NoticeWriteError not raised` and errored on the read mutant with `MemoryError`. Both are detected. No other listed limit is a live objection.

## Additional finding

2. **NEW — premature output of `child_journal`.** C:135,188 defers this output field until its list is set. N:242,1677–1679 already emits it from a read line, and T:2013–2035 explicitly requires it. I also saw it pass on a different code. Keep lenient storage reads and defer this output assertion until K4 defines the field. This is theoretical for this landing.

## Execution record

I activated `~/venvs/torch` and ran each shipped script separately from `/tmp` with bytecode disabled, Python 3.10.12, plus the synthetic checks above. T ran 23 with 22 passes and one fixture error. S572 ran 19 with 17 passes, one expected failure and one fixture error. S581 ran 21 with 19 passes and two expected failures. **UNAVAILABLE** — the sandbox denied Unix socket bind at T:1460 and S572:282 with `EPERM`. Neither affected test is a pass. I read the earlier attack and landing evidence. I did not repeat pytest, the complete mutation campaign, actual memory exhaustion or a power-loss test.
