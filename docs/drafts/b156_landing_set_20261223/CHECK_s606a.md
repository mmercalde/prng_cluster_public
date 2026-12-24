**Verdict: NOT ready for the lead's proof.**
**The one reason: the landing package does not contain the review tests. All four files (s455a, s464a, s469a, s480a) are missing, and READY_B156.md itself says "Partial staging. Hold the landing".**
The code itself is good: it equals round 5, and the five round-5 fixes hold under s480a's own tests, which I ran here.

Base: eb11b1b902b2fcd89317cd3c74960e6df0755d99 (first command, `git rev-parse HEAD`, equal)
Scratch folder: `~/s606a_scratch` on the Kamrui. Proof folder: none.
STOPPED-MEMORY: none. INCOMPLETE: none.

# CHECK s606a: B156 landing preparation (cx-b156j), on main eb11b1b

Claude check. I wrote none of B156. This is not a Beta review. Nothing here measures hit rate.

## Prior record

Searches run:

- `grep -n B156 docs/TODO_CONSOLIDATED.md`: one row, line 422, OPEN.
- `grep -rn B156 docs --include=*.md`: also `docs/drafts/step5_b136_20261211/PROOF_REPORT_d2_20261215.md:47` (the `data/` reset) and `docs/exchange/from_beta/X-PROOF-ROUTINE_R1_BETA_REVIEW.md:61` (reruns in clean clones). This covers the catalog, rulings, proposals, chapters, audits, backlog, leads and exchange files under `docs/`.
- `grep -rlE 'proof_lane|TODO_CONSOLIDATED|todo_landing_check'` over `tests scripts agents utils` and root scripts.
- All 14 input files: `sha256sum -c SHA256SUMS_lead` OK.

| Item | Label |
|---|---|
| Four review files missing | ALREADY RECORDED (READY_B156.md "Staging"; the lead, 12-20). Still true |
| A1, A2, A3, A6, A8 fixed | ALREADY RECORDED (round 5 READY). Re-measured here |
| A4, A7 limits | ALREADY RECORDED (round 5 READY, owner wording) |
| s480a's file is red on A4 and A7 as written | NEW as a landing problem |
| Runner: old base, needs `rg`, no memory rule | NEW |
| Serial list has gaps | NEW |
| BOUNDARY scan question unanswered | ALREADY RECORDED in the row; not answered by READY |
| B149 and B150 "this commit" marks | NEW (landing check, C2) |

No item changes a ruling. Not searched: VM101, SER8, archives, the private repository, and `logs/e2e_session` (the RF line numbers below are quoted from READY, not checked by me).

## 1. What the package is

- `git apply --check package_cx_b156j.diff` fails on `docs/TODO_CONSOLIDATED.md:1` only. `todo_edit.diff` fails the same way. **The lead's 8:11 AM measurement is confirmed.**
- With `--exclude=docs/TODO_CONSOLIDATED.md`, the check passes with `--whitespace=error`. I applied everything except that file.

| File | Landing package against round 5 |
|---|---|
| `scripts/proof_lane.py` | Byte-identical (`262f4345...`) |
| `tests/test_b156_proof_lane.py` | Byte-identical (`72dfa2d2...`) |
| `scripts/proof_lane_policy.conf` | **Different**, one hunk, below |
| `tests/test_b156_proof_lane_attack_s480a.py` | **Missing** |

The policy hunk is the only extra change:

```
-    "ser8": null
+    "ser8": "/home/michael/distributed_prng_analysis",
+    "kamrui": "/home/michael/distributed_prng_analysis"
```

It is the owner's 12-20 policy request. It replaces the `null` line and adds no duplicate key. It is wanted.

**The three round-4 suites are missing too.** Round 5's own patch had already left them out. Codex's stated reason is that the files contain "executable vulnerability reproductions".

**Paths.** All four in `landing_paths.txt` exist after the apply. `git check-ignore --no-index` matches none of them. The list must grow by the four test files.

**SHA256SUMS of cx-b156j.** The six local files are OK. The three source hashes match the applied files.

## 2. Tests I ran

One file at a time, each under `systemd-run --user --scope -q -p MemoryMax=4G`. The lowest available memory I read before a launch was about 19 GB. Python 3.10.12, pytest 9.1.1, git 2.34.1.

| File | Result | Against READY |
|---|---|---|
| `test_b156_proof_lane.py`, READY's form (unittest adapter) | exit 0, 12 passed | Same count, no red names |
| s480a's file, unchanged, on the landing code | exit 1, 16 passed, **2 failed: A4, A7** | READY did not run it |

**How s480a's file ran.** It imports the s469a file, which imports the other two. Their round-4 versions are not in my inputs. I used the older versions from `~/s469a_scratch` (12-20) as helpers. They lack one method, `runner_module`, so my driver adds it in memory. The first two tries failed for this reason (import error, then 4 red). s480a's own file was not changed. The driver is `run_review_suite.py`.

**The older three files, older versions, on round 4 and round 5.** This compares the two rounds. It is not the landing result.

| File | Round 4 | Round 5 |
|---|---|---|
| s455a | 36 passed | the same |
| s464a | 32 passed, 2 failed | the same names |
| s469a | 26 passed, 2 failed | the same names |

Round 5 changed no result in them. The two s464a reds are call-signature errors, because that file is older than the code. The s469a reds are T5 (a stated limit) and T7. I did not trace T7 further; s480a reports the final version green on round 4. **The final versions have never been run in full on round 5.** Round 5 ran only 8 selected tests from them.

## 3. s480a's GAPs: is there a test, and is it green for the right reason?

I removed each fix in a copy of the runner and ran both files. "Shipped" is `tests/test_b156_proof_lane.py`, the only test in the package.

| GAP | Shipped test (line) | Red when the fix is removed? | s480a's own test on the landing code |
|---|---|---|---|
| A1 attributes | `test_A1_attributes_change_stops_before_reset` (365) | Yes, only this one | Green, but **also green without the pre-reset check** |
| A2 hooks | `test_A2_reset_disables_hooks` (332) | Yes, only this one | Green; red without the fix |
| A3 mount | `test_A3_refuses_mounts_at_or_under_repo` (340) | Yes, only this one | Green with a real bind mount; red without the fix |
| A4 `.pth` | **None** | - | **Red** (stated limit) |
| A6 fixture between suites | `test_A6_pre_suite_fixtures_...` (378) | Yes, only this one | Green; red without the fix |
| A7 child's own env | **None** | - | **Red** (stated limit) |
| A8 (the NIT) | `test_A8_duplicate_host_key_is_refused` (394) | Yes, only this one | Green; red without the fix |

All five shipped tests are green for the right reason. On the round-4 runner all five go red. Three limits of these tests:

- A2 checks the setting, not that a hook stays unrun. A3 uses a mocked mount list. A6 uses mocked snapshots. s480a's tests do the real thing, which is a reason to land them.
- s480a's A1 test accepts any exit 2. Without the pre-reset check the final state check should still give exit 2 (by reading, `scripts/proof_lane.py:765-771`). The shipped A1 test is the one that pins the stop before the reset.
- **Not pinned by the shipped file:** removing `GIT_ALLOW_PROTOCOL` (T7) or breaking the invalid-fixture record (H5) leaves all 12 green. s480a's file catches H5. s480a also lists H6, K1, K2 and K3 as pinned only by its own file.

## 4. Open points

Fixed:

| Point | Where | Test |
|---|---|---|
| A1, A2, A3, A6, A8 | `scripts/proof_lane.py:498, 460, 482, 622, 171` | Section 3 |
| T6 (round 4) | `:531, 659` | s480a A5 and H5, green here. **In the package: only the pre-suite half (A6)** |
| Kamrui and SER8 policy lines | `scripts/proof_lane_policy.conf:23-24` | No shipped test reads the live lines; the fixture replaces them. s480a H1 (green here) uses a stand-in path |
| Kamrui path | Live `stat` here: 2050 / 25849182, a directory; hostname `kamrui`. Equal to READY | SER8 not checked |

READY's other limits (T5, N2, N4, 10, 12, 13, 14) are unchanged. I did not re-test them, except that the older s469a file still shows T5.

READY has no "Stopped on" section. Round 5 has one: the review suites were left out. That is line 1 below.

**For the owner, one fix-or-limit line each. No sixth round is proposed.**

1. **Four review files missing.** Report: hold until they are staged. Mine: **fix at landing**, files only, no code. The lead takes s455a, s464a and s469a from `package_cx_b156g.diff` (VM101 `~/b156_r34_attack_inputs/`) and s480a from `package_s480a_tests.diff`. Expected hashes: `e782e63e...`, `25863627...`, `ed8a6b23...` (round 5 READY) and `87dab992...`. The four must land together, because they import each other.
2. **A4 and A7 are red in s480a's file as written.** READY says the files land "exactly as written" (RF:23-24). Then this file is red on every proof. Mine: **mark these two tests strict xfail**, as s469a does for T5. The other choice is to record two known reds.
3. **A4 (`.pth`).** Report: limit. Mine: **limit**.
4. **A7 (child sets its own env).** Report: limit. Mine: **limit**. On SER8 and the Kamrui, `origin` must also be dropped or repointed in each lane, or every lane there stops.
5. **Serial list.** Row part (2) says suites that use machine-wide state never run in both lanes at once. The policy lists `test_step3_stale_chunk_repro.py` and `test_s172_*.py`. Two more suites fail if `/dev/shm/prng` changes while they run: `test_item4_step2_reach.py:970` and `test_item4c_history_binding.py:2262`. `test_item4b_input_binding.py:1227` lists the same folder. By reading, not run. The lock also cannot stop an unlisted suite from writing there. Report: silent. Mine: **a separate row** to complete the list; until then, a stated limit.
6. **BOUNDARY scan.** The row asks whether it should skip folders it does not need. No B156 document I have answers it. Mine: **a separate row**, or strike it. The compare guard part is done (9,000 s in the policy, against 5,820 s measured).

## 5. Proof list and runner

`bash -n run_b156_proof.sh`: exit 0. I did not run the proof. All 23 jobs exist on eb11b1b. All 14 core-list entries are present. Each file has one form.

**Missing lines:** the four review files. They need pytest form with the scratch root moved, because they default to `/tmp/b156f_scratch`. `run_review_suite.py` shows a working way. With the final s469a file its `runner_module` addition does nothing.

**Extra lines:** none. The eight files under "To-do and checker references" that run each name `TODO_CONSOLIDATED`, a changed path. `attack_s387a` names only the checker, which does not change, so leaving it out is right.

**The runner cannot be used as it is:**

1. It accepts only base `1cf593d` (line 10 and the check below it). It aborts on eb11b1b.
2. It calls `rg`. In a plain shell on the Kamrui `rg` does not exist, so it would abort with "B156 to-do edit is missing", which is the wrong reason. Use `grep -qE`. VM101 not checked.
3. It has no memory limit and no 6 GB check, and it runs two files at once. On the Kamrui this breaks CLAUDE.md section 3a. Run it on VM101, or put each job under `MemoryMax=4G` with the check.
4. Its package check does not look for the review files. A partial package would pass it.

## 6. To-do rows

`todo_rows.txt` has the exact text. The B156 row on eb11b1b is byte-identical to the diff's old line, so the new row fits as it is. Only the currency line changes (date and hash).

Rows B149 and B150 still say "this commit". `todo_landing_check.py --base eb11b1b` **fails on both** until `eb11b1b` is filled in. With my three edits in scratch it passes (exit 0).

Do not mark B156 DONE while the review files are missing.

## 7. What is needed before the proof

1. Add the four test files and check their hashes.
2. Owner's word on A4 and A7 (line 2 above).
3. Add the four paths to `landing_paths.txt` and to the runner.
4. In the runner: set the base to eb11b1b, replace `rg`, and handle memory if it runs on the Kamrui.
5. Apply `todo_rows.txt` by hand.

## Limits of this check

- The final versions of s455a, s464a and s469a were not available here, so their landing result is unknown.
- s480a's result used older helper files, as said in section 2.
- I started one home-folder search that was too broad and stopped it. No real data, pointer or draw file was opened. On the real checkout I ran only a `stat` of the folder.
