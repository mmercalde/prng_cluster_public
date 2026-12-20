# X-F2-POINTER-READ · R3 · Beta before-commit review · 2026-12-19

## Prior record

1. **Finding 1 · NEW to this review — missing governing reference.** The R3 list (`docs/exchange/to_beta/X-F2-POINTER-READ_R3_ALPHA_REPLY.md:41-52`) omits the current REV9 brief. `docs/TODO_CONSOLIDATED.md:465` (C25) supersedes REV6 and identifies the copy in `~/.local/state/api-agents/worktrees/20261211-124203-s288a/docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV9.md`. I verified SHA-256 `d249f7ed897e326c630fb77f87d9a0b549b611bc498350b82ae8a4bdf775a39a`. REV9:2715,3001-3026 requires the forced swap, matching manifest evidence and landing before real staging. The narrower round follows the owner’s later instructions. No conflict found.
2. **ALREADY RECORDED.** The freeze, containment and chaining rules are in `docs/CLAUDE_CODE_INSTRUCTIONS_PHASE_6_P0_5_IMPLEMENTATION.md:44-56,62-66,78-80`, `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:45-64` and `docs/DATASET_PUBLICATION_SCHEMA_v1.md:25-27,39-51,65-75`. I checked R1:49-69,77-81,89-95 and R2:45 in this thread’s Beta reviews. The R3 searches cure the R2 intake gap. B175, B181, B182 and L11 remain separate (`docs/TODO_CONSOLIDATED.md:425,431-432`, `docs/exchange/DEFERRED.md:55`). The owner’s scope, statuses and limits are in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:202-203,2679-2684,2766-2772,2880-2887,2892,2920,2936`.
3. **NEW.** The R3 implementation, independent reruns and the encoding counterexamples below. **CHANGES A RULING** — none.

I reran Alpha’s broad and narrow `grep -rilE` searches over the listed scopes. I got 70 and 29 exchange files, respectively, including R3 itself. I also searched `docs/`, including TB rulings, proposals, chapter audits and the master list, for lookup, containment, symlink, NUL and encoding errors, and searched Python callers for both overrides. I did not search other hosts, archives, private sources or unrelated worktrees. I opened no main-tree draw, dataset or pointer file.

## Read state

Main `b8a6dd4e7520ac2e87a2aa65045ba6b0d33afdeb`, 23:25 PST. Initial `git status --porcelain` output

```text
 M docs/exchange/LEDGER.md
?? docs/exchange/from_beta/X-F2-POINTER-READ_R2_BETA_REVIEW.md
?? docs/exchange/to_beta/X-F2-POINTER-READ_R2_ALPHA_REVIEW_REQUEST_round3_fixes.md
?? docs/exchange/to_beta/X-F2-POINTER-READ_R3_ALPHA_REPLY.md
```

Review clone `/home/michael/tfm_worktrees/f2-beta-r2-20261219`, base `8c9d9176441dad1de945a2ac3bce0d0266f045af`. Initial `git status --porcelain` output

```text
 M miner/dataset_authority.py
?? docs/drafts/f2_pointer_read_20261219/
?? tests/attack_s433a/
?? tests/attack_s440a/
?? tests/test_f2_pointer_read_once.py
?? tests/test_f2_r1_beside_pointer.py
?? tests/test_f2_r2_check_error.py
?? tests/test_f2_r3_lookup.py
```

Below, DA is the clone’s `miner/dataset_authority.py`, BASE is the same path on main, and READY is `docs/drafts/f2_pointer_read_20261219/READY_s447a.md` in the clone.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Named version | OBJECTION | THEORETICAL — An ASCII filesystem encoding and a non-ASCII timestamp digit can turn an encoding failure into a missing-file refusal. |
| Q2 · Beside pointer | OBJECTION | THEORETICAL — A caller supplying an unencodable pointer override can still receive a record with no pointer evidence. |
| Q3 · Absence boundary | SUGGESTION | — |
| Q4 · Case 1 exception | NO OBJECTION | — |
| Q5 · Wording, gate and independent count | NO OBJECTION | — |
| Q6 · Strict containment | NO OBJECTION | — |
| Q7 · Current certifying exposure | NO OBJECTION | — |

**Both R1 LIVE objections are closed. No LIVE hold remains.** Q1 and Q2 describe one residual exception-class issue. I found no new path that promotes a failed lookup to a manifest. Michael decides disposition.

## Evidence and reasoning

### Q1–Q3 · What the two lookup sites establish

I injected EIO, EACCES, ENAMETOOLONG, ESTALE and ELOOP at each decision. At the named file I got `check_error` with the pointer digest and no manifest. At the beside pointer the original error escaped before any record. ENOENT and ENOTDIR gave `refused_as_manifest` at the named file and no pointer evidence at the beside pointer. The suite also exercised real permission failures, loops, dangling links and missing files (`tests/test_f2_r3_lookup.py:247-381`).

DA:595-613 chains the named-file error. DA:781-802 catches it before the general refusal and before comparing identities. DA:877-902 calls the classifier only after a positive stat. DA:747-749 opens, reads and hashes before classification. **No failed beside-pointer lookup attached a digest.** A later named-file failure retains the digest of bytes already read, as required.

The qualification is DA:403-417. It catches **every** `ValueError`. READY:90-100 describes NUL alone. I reproduced two other outcomes without mocking stat.

- **Q1.** With `LC_ALL=C PYTHONUTF8=0 PYTHONCOERCECLOCALE=0`, I replaced the first timestamp digit with U+0662 in both manifest fields and gave the synthetic file that UTF-8 byte name. The grammar accepted it (DA:79-81,394-400). Byte-path stat found 1,341 bytes. String-path stat raised `UnicodeEncodeError`. Case 1 said “does not exist” and case 2 recorded `refused_as_manifest`. The normal interpreter here uses UTF-8 and the publisher formats the timestamp at `scripts/stage_release.py:219-221,315-322`.
- **Q2.** Under normal UTF-8, I appended a lone U+D800 to a synthetic `pointer_manifest` override. Stat raised `UnicodeEncodeError`. Resolution returned an explicit record with both manifest fields and both beside fields empty. I found no certifying caller passing such an override (DA:979-994,1612-1616, `agents/watcher_agent.py:1314-1319`).

This behavior predates R3 (BASE:419-425,549-551 and `/usr/lib/python3.10/genericpath.py:16-22`). It limits the universal claim about failed lookups. Neither example describes today’s publication route.

**Q3.** Keep ENOTDIR with absence because the supplied component cannot have a child. Keep ELOOP as a failed lookup. A NUL cannot name a file, so preserving its former empty result is defensible as an explicit compatibility rule. Limit that exception to an actual embedded NUL. For other path conversion failures, chain the named lookup error at the stat boundary and let the beside error escape. Simply removing `ValueError` from the helper would still reach DA:793-794 and give a refusal. Add the non-NUL control beside `tests/test_f2_r3_lookup.py:384-395` if the owner takes this up.

### Q4 · Exception compatibility

Keep the subclass. It preserves the catch contract and original cause, though the exact type changes (DA:131-146,600-607). I verified the named lookup chain with `tests/test_f2_r3_lookup.py:182-191,275-289`. A raw `OSError` would miss the specific handlers at `window_optimizer.py:2617-2629` and `agents/watcher_agent.py:2713-2721,2786-2794`. The later size read at DA:616 is separate.

### Q5 · Serialization and tests

With clock and node pinned, I compared BASE and DA on identical temporary paths. Frozen JSON, run JSON and persisted bytes matched for alias, own pointer, absent pointer and unrelated file. All three changed for a healthy pointer naming the other version. The identity key matched in all five. DA:305-319 and READY:153-169 now describe the distinction accurately (DA:341-350,797-802,887-902,1514-1522,1551-1565).

I reran the R1 substitutions. Gate (e) rejected 300 cached alias returns under replacement, 300 explicit exceptions under truncation and 150 exceptions interleaved with successful explicit returns under replacement (`tests/test_f2_pointer_read_once.py:364-385,410-424`). The deterministic forced swap also passed (`:131-153`).

The isolated audit hook is independent of the module’s open spy. I measured **one** open for each ordinary resolve and **two** for each discarded `io.open` reread. It counts Python open events matching the resolved path during the call. It cannot certify the number of reads on an already open descriptor or identify every hard-link spelling (`tests/test_f2_r3_lookup.py:399-433,437-460`). That scope meets R1.

### Q6–Q7 · Containment and certifying exposure

Only case 2 selects strict lookup (DA:436-449,547-560,613,782-790). I found no change outside the named-file check from this hunk. With successful lookups, plain and symlinked publication directories passed and an escaping file link was refused. Injecting an `lstat` EIO at the relevant component gave case 2 `check_error` in all three layouts. This matters even after stat succeeds because non-strict resolution suppresses that second failure (`/usr/lib/python3.10/posixpath.py:426-436`). A failure during containment after a positive stat is a failed check.

**Neither remaining issue is LIVE for certification on the evidence checked.** DA:841 and :466 concern case 1. DA:862 checks case **2**’s explicit argument. All three misdescribe EIO but stop the normal call (DA:466-471,838-866, `tests/test_f2_r3_lookup.py:151-179`). I reproduced the bare-alias fallback only with the harness flag enabled. WATCHER and the CLI leave it off (DA:984-994,1582,1612-1616, `agents/watcher_agent.py:1314-1319`, `window_optimizer.py:2617-2627`).

I also reproduced READY:470-476. With an escaping version symlink, case 1 refused normally and accepted the outside file when its link lookup alone failed. That violates the containment requirement under those conditions. Directory metadata showed one version-form entry at the main root and zero such symlinks. The staging writer links a newly written regular file into place (`scripts/stage_release.py:165-177,315-322`). Treat this as a recorded theoretical exposure for the owner, outside the authorized round. The metadata check says nothing about the live pointer’s contents.

## Verification record

All 16 entries in `SHA256SUMS_lead` verified. The package passed `git apply --reverse --check` in the clone. The two bases differ only in documentation. BASE matched the module at both `8c9d917` and `f7546c4`. SHA-256 values for the reviewed inputs follow.

```text
d9376fd6ac875b4d9423518ffa50f1945331fe03a3c2f6eb6e80bad407bc5567  X-F2-POINTER-READ_R3_ALPHA_REPLY.md
6edcc319b0efeb14ebd6429df16f407a915b30885c5ae16b7fa7a99770a88d05  package_s447a.diff
365c8e3ee9abf80a532900b07e53740af08cd1f71bf7d908dd4db685bccf496d  BASE
3c2d853c2cb31e70aa87f9be837f6a8f54327b78542c19c7bdae63ad0c32e0fa  DA
74536346b4a2e2db13008e127d18369cb27f0c03f8daafbb238d0127db85179a  tests/test_f2_pointer_read_once.py
709109e0611b034c6d89ff6214d705b9d560cdf50f006f21b636937b43c57c72  tests/test_f2_r3_lookup.py
```

After activating `~/venvs/torch/bin/activate`, I ran both listed test files with Python 3.10.12 under pytest in hash-checked scratch copies outside the repository. **53 passed in 2.89 seconds.** All additional probes used synthetic files. I read the caller paths and Alpha’s records. The landing proof and real-pointer gates were outside this review and remain **UNAVAILABLE** as independent R3 evidence here.
