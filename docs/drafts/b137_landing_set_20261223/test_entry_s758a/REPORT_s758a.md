# s758a: B137's one manifest entry in the B35 test

## Prior record

**Searches run** (from the worktree, HEAD `6f70b93`):

- `/bin/grep -rln "B137_MANIFEST_ENTRIES\|test_keep_other_manifests" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/`
  found `docs/TODO_CONSOLIDATED.md`, `docs/exchange/to_beta/X-B35-PIN-DEFAULT_R1_ALPHA_REVIEW_REQUEST_step2_pin_by_default.md`, and
  `docs/drafts/b119_landing_set_20261223/` (`proposal_b35_manifest_test.diff`, `PROOF_LIST_B119.md`) and `docs/drafts/b35_land_r3_20261223/`. None of them holds `B137_MANIFEST_ENTRIES`.
- `/bin/grep -rln "rescore_margin_s" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` found only the B137 R1 review request.
- `grep -n "B137\b\|test_b35" docs/TODO_CONSOLIDATED.md`: rows B137, B135, B129, B202, B203 and B204.
- The inputs `~/s758a_inputs/{b119,b137,i49}`, all checked by name: `grep -n` for `test_b35`, `full_scoring.json`, `NPATHS` and `red` in `READY_b137_land.md`, `stage_b137.sh`, `PROOF_LIST_b137_land.md`, `landing_paths.txt`, and B119's `HAND_LANDING.md`.

**What I found:**

- Row B202 (`docs/TODO_CONSOLIDATED.md:492`, DONE `b7c5e93`) says that `test_keep_other_manifests_have_no_bool_flag_args_and_apply_off` compares the Step 3, 5 and 6 manifests byte for byte with `ffdec6d`. Rows B203 and B204 (`:493-494`) say they will turn the test red on purpose and must update it. Item 49 is B204's change.
- B119's edit of this test came from `b119/proposal_b35_manifest_test.diff`, which `b119/HAND_LANDING.md:15` describes. It is on main at `6f70b93` (`tests/test_b35_step2_pin_default.py:425-442`).
- `b137/READY_b137_land.md:34` and `:79-81` say B137 lands in two commits: 133 paths through `owner_land.py`, then `agent_manifests/full_scoring.json` by hand. It also says one test, `tests/test_b137_fix_r2.py::test_margin_is_registered`, is red between those two commits. The READY does not name `test_b35_step2_pin_default.py`.

| Item raised here | Label |
|---|---|
| The B35 keep test is red with B137 because of `"rescore_margin_s": null` | ALREADY RECORDED (the brief; advisor 2026-12-24 9:01 AM) |
| The test edit `b137_test_entry.diff` | NEW (the edit this brief asks for) |
| Item 49's test hunk no longer applies on HEAD, because B119's lines are now in its context | NEW as a fact. Expected by the brief's landing order |
| If the edit goes into landing 1 (`owner_land.py`), this test is also red between landing 1 and landing 2 | NEW (the "Open for the lead" section below) |
| CHANGES A RULING | none |

**Not searched:** the host, the SER8 archives, the private repository, the rigs, `logs/e2e_session/` (it is not in this worktree), and project files that are not in the repository. Nothing in this job measures hit rate or looks for a seed.

---

Base: `6f70b93` (the first command, `git rev-parse --short=7 HEAD`, printed `6f70b93`). Main when made: `6f70b93`.

Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s758a_inputs` exited 0 and printed nothing, so all files matched.

Proof and scratch folders: `/tmp/s758a_tree.*`, `/tmp/s758a_head.*`, `/tmp/s758a_t2.*`, `/tmp/s758a_scripts/` and the files `/tmp/s758a_*`. All were removed at the end of this job, so none is left.

STOPPED-MEMORY: none. No test, repository program, pipeline step or GPU job was run, and nothing was committed.

## 1. The tree and the bytes B137 adds

I built the tree from `git archive HEAD` (HEAD already holds B119 and its test edit). Then I ran `git apply b137/package_b137_land.diff`, which exited 0. The resulting `agent_manifests/full_scoring.json` has sha256 `c2ddc180…abdab2a`, which is the hash `stage_b137.sh:135` expects. On HEAD, this file is byte-equal to `ffdec6d`, which is the file the test compares against.

B137 adds exactly 30 bytes, in one run, at offset 3908 of the 4603-byte file. The new file is 4633 bytes:

```
b',\n    "rescore_margin_s": null'
```

That is: a comma after `"step2_apply": null`, a newline, four spaces, and then `"rescore_margin_s": null`. No other byte changes. Removing those 30 bytes gives back the `ffdec6d` file exactly.

## 2. `b137_test_entry.diff` (against HEAD plus B119)

The diff adds a tuple `B137_MANIFEST_ENTRIES` holding that one entry. It also adds an `if fn == "full_scoring.json":` block that uses the same four lines as B119's block: each entry must be in the file exactly once, and it is removed before the byte comparison. Nothing else in the test changes.

`git apply --check` exits 0 on a clean `git archive HEAD` tree. It also exits 0 on HEAD plus B137.

**Check** (my own script, `check_s758a.py.txt`). It reads the entry from the edited test file with `ast.literal_eval`, so no repository code runs. It then replays the byte logic. Output is in `check_output.txt`:

| Case | Result |
|---|---|
| The tree as built (HEAD plus B119 plus B137 plus this edit) | PASS |
| One byte of the entry changed (`null` became `nulL`) | FAIL, entry count 0 |
| One byte of the entry removed (a space dropped) | FAIL, entry count 0 |
| A second copy of the entry | FAIL, entry count 2 |
| The value set (`180` instead of `null`) | FAIL, entry count 0 |
| One byte changed elsewhere in the file (`"mod": 1001`) | FAIL, bytes differ from `ffdec6d` |
| One byte added at the end of the file | FAIL, bytes differ from `ffdec6d` |
| The HEAD file, without B137's key | FAIL, entry count 0 |

A second script, `replay_all_s758a.py.txt`, replays the loop for all three manifests. On HEAD plus B119 plus B137 plus this edit, `full_scoring.json`, `reinforcement.json` and `prediction.json` all PASS. B137 does not touch `reinforcement.json` or `prediction.json`: both are byte-equal to HEAD.

## 3. `i49_test_hunk_refit.diff`

This is item 49's test hunk, refitted onto HEAD plus B119 plus B137 plus point 2. Its five added lines are byte-identical to `i49/hunk_b35_test.diff`; I compared the `+` lines with `diff`. They still sit between `base = subprocess.run(...).stdout` and `assert now == base, fn`. Only the hunk's position and its leading context changed: it is now `@@ -448,6 +448,11 @@`, and the context includes B119's line `now = now.replace(entry, b"")`.

The original hunk no longer applies on HEAD (`patch failed: tests/test_b35_step2_pin_default.py:432`), because B119's lines now sit in its context.

**Item 49's other two hunks still apply** on HEAD plus B119 plus B137 plus point 2: `git apply --check` exited 0 for both `i49/item49.diff` (`agent_manifests/prediction.json`) and `i49/hunk_loop_workspace_fragment.diff`. I then applied all three in that tree. The replay printed PASS for all three manifests. For this run, the replay applies item 49's `prediction.json` substitution itself, in the same words as the hunk.

## 4. For B137's landing record

Suggested sentence: "`tests/test_b35_step2_pin_default.py` gains B137's one manifest entry, `B137_MANIFEST_ENTRIES` (`b',\n    \"rescore_margin_s\": null'`), which is taken out exactly once, word for word, before the byte comparison with `ffdec6d`, in the form of B119's entries (`docs/drafts/b137_test_entry_s758a/b137_test_entry.diff`, s758a)."

Path list: if the edit lands through `owner_land.py`, `landing_paths.txt` gains one line, `tests/test_b35_step2_pin_default.py`, and the count goes from 133 to 134. `stage_b137.sh:39` `NPATHS=133` would then need to become 134, along with the hashes in step 3 of `stage_b137.sh`.

## Open for the lead: which commit carries the edit

B137 lands in two commits. If this edit goes into landing 1 with the 133 paths, then main has the new test but not the new key until landing 2. The test is then red in that gap, with entry count 0 (shown above under "HEAD plus B119 plus entry, manifest not landed"). That would be a second red in the gap, next to the recorded `test_b137_fix_r2.py::test_margin_is_registered`.

If the edit instead goes into landing 2 with `full_scoring.json`, this test stays green on both commits. `landing_paths.txt` and `NPATHS` would not change, but the hand step and `HAND_MSG` would then name two files.

B119 had no such gap, because its whole package was one hand-landed commit. I have not chosen between the two.

## Files here

`b137_test_entry.diff`, `i49_test_hunk_refit.diff`, `check_s758a.py.txt`, `replay_all_s758a.py.txt`, `check_output.txt`, `REPORT_s758a.md` and `SHA256SUMS`. The two scripts are saved as `.txt` so that this folder holds no untracked `.py` file.
