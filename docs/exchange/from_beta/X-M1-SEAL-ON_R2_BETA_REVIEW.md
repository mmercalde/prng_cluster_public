# X-M1-SEAL-ON · R2 · Team Beta before-commit review · 2026-12-29 PST

## Prior record

**1. ALREADY RECORDED — Governing sources omitted from the request's list.** The Four-Track handoff (`docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:66,94`) limits the cutoff to live grading in the existing machinery. The owner requires identical manual and automatic checks, preservation of practice, and no silent disablement on unreadable settings (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8478–8490,8501,8515`). Lines 8588, 8592, 8619 and 8679 confirm the ON order, independent review, isolation and narrow correction scope. The setup record is covered by `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt:9–14`. R1 already identified these governing sources.

I searched the owner logs, Four-Track documents, catalog, Beta rulings, proposals, chapter audits, TODO, backlog, leads, policy reference and exchange for the switch, seal time, `create --real`, stream settings, marker disappearance, `samefile`, `lexists`, lookup errors, links and missing hashes. I checked `CLAUDE.md:68–102`, `docs/TFM_SCORE.md:16–21,47–49`, the R1 and item 52 records, the builder's and reader's notes, the delta, the package and relevant callers. I did not search other hosts, private repositories or live stream directories.

- **ALREADY RECORDED** — R1 review lines 27–46,54–70, `docs/exchange/DEFERRED.md:82–85,87` and R2 request lines 34–39. The R1 LIVE grading defect is corrected. The full-policy comparison and manually linked practice layout remain outside this round.
- **NEW** — A failed source lookup can select the copy path in the source checkout. A failed settings lookup there can publish false evidence of absence. I also reproduced a marker disappearing after a successful lookup. No change of ruling proposed.

## Package and positions

Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. Both supplied package copies had SHA-256 `bf9a2d42d2b27bd9e8f467b577fa174e7b8c2b6725da3b85459b9b1ec8c5072a`. Applying the diff to a separate base index and reading the copied review index produced the same tree `4a435eadbe63d785c2fb90674b7ebd92052ab651`. Program anchors refer to that tree. Main was `560bf5b6eccbfa47f76e50df03424f3808b762ad`. Its initial `git status --porcelain` was

```text
?? docs/exchange/to_beta/X-M1-SEAL-ON_R2_ALPHA_REVIEW_REQUEST_read_errors_and_isolation.md
```

Review clone `git status --porcelain`

```text
M  chapter_13_diagnostics.py
M  pool_contract.py
M  scripts/make_loop_workspace.py
A  tests/test_create_real_stream_settings_s950a.py
M  tests/test_loop_real_cycle.py
M  tests/test_loop_real_mode.py
M  tests/test_stage_release_k3.py
M  tests/test_watcher_loop_lane_a.py
M  watcher_policies.json
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Read errors and finality | OBJECTION | THEORETICAL — Moving a replay marker between lookup and open causes a permanent wrong refusal, and I found no normal writer that does this during grading. |
| Q2 · Healthy streams | NO OBJECTION | — |
| Q3 · Workspace setup | OBJECTION | LIVE — One I/O fault in a supported source checkout can publish a false absence, write a missing policy there or wrongly refuse locally edited settings. |
| Q4 · Reuse and performance | NO OBJECTION | — |

**Q3 is the only LIVE objection.** I found no ordinary real stream newly exempted from grading.

## Q3 · A failed lookup can change what setup does

`scripts/make_loop_workspace.py:233–244` uses `lexists` to decide both whether to check source identity and whether a source setting exists. Here `lexists` returns false for every `OSError` (`/usr/lib/python3.10/posixpath.py:174–180`). Those errors never reach the existing refusal at lines 260–261. The setup either takes the separate-folder path or records a null digest. Lines 368–379 and 383–403 install the files and publish the marker.

I ran the full synthetic `create --real` entry with the binding's root set to the source checkout. I used the Git and offline stand-ins at `tests/test_loop_real_mode.py:52–81` and the config writer at `tests/test_stage_release_u3.py:403–414,430–431`. For the last two rows I made the clone stand-in supply the intact policy as a clean checkout would. I failed one `os.lstat` inside the indicated `lexists`. No links or concurrent writers were involved.

| Failed lookup | Healthy control | One EIO |
|---|---|---|
| Existing source policy | Exit 0, both hashes correct | Exit 0, policy SHA-256 null |
| Existing source schedule | Exit 0, both hashes correct | Exit 0, schedule SHA-256 null |
| Source directory, policy missing locally | Exit 0, still missing | Exit 0, clone policy written into source |
| Source directory, local policy has one extra newline | Exit 0, unchanged | Exit 2, `STREAM_SETTINGS_DIFFER` |

The first two cases used intact settings. I checked both hashes against the bytes after setup. **The false record alone does not change a grade.** Grading reads the stream's files independently (`chapter_13_diagnostics.py:323–339,429–437,585–588`). The last two cases violate the source exception exercised at `tests/test_create_real_stream_settings_s950a.py:97–110,144–156`. This is separate from R1's suggestion about comparing policies in different directories.

**Smallest correction.** Use `samefile(root, src)` directly inside the existing handler. Creation already requires the checkout and clones it first (`scripts/make_loop_workspace.py:288–307`). For a source setting, let only a genuinely missing name at `lstat` produce null. Let any other lookup failure and any subsequent read failure reach `STREAM_SETTINGS_UNREADABLE`. Keep the same-source no-copy rule. Extend the existing source test with one failed source lookup and one failed settings lookup, then a healthy retry.

**Separate root, ALREADY RECORDED.** With a missing `configs` directory, setup created both files correctly. An ordinary directory link was refused and the sibling stayed empty. With that link **and** one EIO on its lookup inside non-strict `resolve`, setup returned 0 and wrote the schedule in the sibling. This confirms s969a's `ATTACK_s969a.md:89–96` and remains theoretical. Python treats that failed lookup as a non-link (`/usr/lib/python3.10/posixpath.py:426–437`, `scripts/make_loop_workspace.py:243–258,374–379`). A direct `lstat` of the fixed parent and final names can distinguish absence from faults while allowing the second hard link left by an interrupted unlink. The existing retry test passed (`tests/test_create_real_stream_settings_s950a.py:170–187`, `scripts/stage_release.py:764–776`). A self-referential `configs` link raised `RuntimeError` instead of the named refusal and wrote nothing outside.

## Q1 · Recovery and the remaining race

**Verified recovery.** The two directory comparisons now propagate indeterminate failures through `storage` before grading (`chapter_13_diagnostics.py:97–129,284–308,429–437`). The request's line 11 misnames the module. KE12's eight cases passed (`tests/test_stage_release_k3.py:1434–1463`). I also targeted the second operand of each comparison and marker open in replay and nested practice. In both orders of `all_new_draws`, one EIO left zero grade bytes and a healthy retry wrote one `GRADED_HIT`.

On a synthetic stream subject to the cutoff, EIO at marker open, policy `lstat` inside `stream_draw_times`, policy `stat`, policy open or schedule open stopped before any grade bytes. The opposite-mode retry wrote one `ERROR_NOT_FROZEN` for the late seal. I distinguished the policy lookup from the earlier incidental path resolution in `pool_contract.py:1048–1057`. The schedule read converts I/O failure to a configuration error (`utils/scraper_config.py:256–262`, `chapter_13_diagnostics.py:342–351`).

**Theoretical exception.** Using the late fixture and an enabled stream policy (`tests/test_stage_release_k3.py:305–312,1157–1163,1377–1387`), I moved the marker aside immediately before its open, after the successful stat. I put it back before retry. Both replay and nested practice wrote a 903-byte `ERROR_NOT_FROZEN` and retained it byte-for-byte in both caller orders. The practice fixture deliberately puts an enabled policy inside the nested stream.

`chapter_13_diagnostics.py:140–150,288–291` treats open-time `FileNotFoundError` exactly like initial absence. The cutoff then applies and the result is final (`pool_contract.py:147–148,1713–1719,2282–2283,2381`). Normal marker updates use atomic replacement (`scripts/make_loop_workspace.py:113–130,403,598`). Practice removes its marker on failed setup (`scripts/practice/run_practice_loop.py:327–332`). I found no routine removal during grading. If addressed, distinguish a failed open after positive lookup from initial absence and propagate the former. Never exempt on uncertainty.

## Q2 and Q4 · Normal operation

Healthy replay and nested practice matched the base under KE12's normalization, apart from the intended marker digest (`tests/test_stage_release_k3.py:1397–1412`). The nine cycle cases covered the loop and both manual routes with off, on and as-created settings. The enabled cases excluded equality and retained the earlier seal's draw time (`tests/test_loop_real_cycle.py:678–746`). Malformed declarations and the linked layouts in the request remain separate limits. The shipped cutoff is on, real mode is off and the reviewed tree has no `configs/real_stream.json` (`watcher_policies.json:237–244`).

I found no new wait, throughput cap or second grading mechanism. The two existing identity checks now use the storage handler. Setup hashes the bytes it compares or supplies and reads the two local files when the source is the stream. The existing grader performs the cutoff (`chapter_13_diagnostics.py:292–308,429–437`, `scripts/make_loop_workspace.py:233–259,368–377`, `pool_contract.py:1702–1719`). I found no reason to add a runtime settings pin or reopen the whole-policy comparison here.

## Evidence boundary

I ran in an isolated copy under `/tmp` with the torch environment active, both halt variables unset for every test and probe, GPUs hidden and temporary storage redirected. I checked the two baseline modules against the base Git blobs and rechecked the nine changed files against the supplied clone. KE10, KE11 and KE12 passed individually. The 16 setup and nine selected cycle tests passed, with 169 deselected and four warnings. The cycle fixture substitutes a WATCHER (`tests/test_loop_real_cycle.py:40–54,64–85`).

All 24 supplied log hashes matched. I did not rerun the wider suites. Alpha's full K3 exited 1 with 18 gates passing and the KX0 control failing on missing `key_grade_lines`, also seen on base (`s969_seal/logs/test_stage_release_k3.log:20–29`, `s950_seal/logs/k3_base.log:17–25`). No real operation or hit-rate measurement was performed.
