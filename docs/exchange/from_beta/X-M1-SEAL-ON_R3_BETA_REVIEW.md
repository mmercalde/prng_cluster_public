# X-M1-SEAL-ON · R3 · Team Beta before-commit review · 2026-12-29 PST

## Prior record

I searched the owner rulings, Four-Track documents, catalog, Beta rulings, proposals, chapter audits, TODO, backlog, leads and exchange for items 52/53, `X-M1-SEAL-ON`, `stream_settings`, `STREAM_SETTINGS_UNREADABLE`, source disappearance and return, false absence, `lexists` and `REAL_DISABLED`. I checked the request against R2, the builder and reader records, `CLAUDE.md:68–102,237` and `AGENTS.md:228–234`. I did not search other hosts, private repositories or live stream directories.

- **ALREADY RECORDED** — The existing live cutoff and recovery rules apply. See `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:66,94`, `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8478–8490,8501,8515,8588,8592,8619,8679,8703,8715` and `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt:9–14`. The later ON order governs over the earlier default in `docs/TODO_CONSOLIDATED.md:893`.
- **ALREADY RECORDED** — R2 Q3 is closed for the four reported failures. The linked parent plus lookup fault and the grading marker race remain as recorded in `docs/exchange/from_beta/X-M1-SEAL-ON_R2_BETA_REVIEW.md:43–60,68–70` and `docs/exchange/DEFERRED.md:87–88`.
- **NEW** — A moved checkout that returns before publication can yield two false nulls. I also found a discrepancy in the probe count and reproduced an older diagnostic error in the binding loader. Nothing **CHANGES A RULING**.

## Package and positions

Base read `c4d7651834e30c65e97e41535746cf7e499ca286`. Package SHA-256 `3c839138ef0dc3fa737526e912aec3631480a549a9740e32eef3b01e47a4b04d` matched the staged diff. Applying it to a separate base index produced the supplied tree `b7437c3fa0d76e9f35bfd5e57e0aee09a8d2ae56`. Code anchors below refer to that tree unless marked R2. Of the nine package files, only the workspace script and its settings test differ from R2 tree `4a435eadbe63d785c2fb90674b7ebd92052ab651`.

Main was `6c60de43dbfaae352efe725e4e3be4b05bc43417`. Initial `git status --porcelain` on main

```text
?? docs/exchange/to_beta/X-M1-SEAL-ON_R3_ALPHA_REVIEW_REQUEST_a_failed_look_is_not_absence.md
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
| Q1 · R2 Q3 and the reads behind it | NO OBJECTION | — |
| Q2 · Source writes and false records | OBJECTION | THEORETICAL — A concurrent move away and back can publish two null hashes for intact settings, and I found no normal setup operation that moves the checkout this way. |
| Q3 · Healthy creation and interrupted writes | NO OBJECTION | — |
| Q4 · Limitations, duplication and performance | NO OBJECTION | — |

**No LIVE objection remains.** The package enables the cutoff and leaves real operation off (`watcher_policies.json:237–244`). The reviewed tree has no `configs/real_stream.json`.

## Q1 · Recovery verified

Only `FileNotFoundError` from the explicit lookup yields absence. Other lookup errors, either failed `samefile` operand and a failed source read after a positive lookup reach `STREAM_SETTINGS_UNREADABLE` (`scripts/make_loop_workspace.py:225–230,241–269`). A partial in-memory list can exist when the second file fails. No marker is published and the copy loop has not started (`:376–387,407–415`).

I ran all four new cases (`tests/test_create_real_stream_settings_s950a.py:190–233`) and the full synthetic entry with the Git and offline substitutes (`tests/test_loop_real_mode.py:52–81`). The two intact files, missing local policy and locally edited policy all gave the expected refusal and healthy retry. I separately injected EIO **after reading one byte** of either file in each of the source, clone and separate stream. All six exited 2, left the source and stream unchanged by hash, left neither workspace nor partial directory, and succeeded at the same workspace path on retry with correct hashes. I also checked the separate root's first identity operand, both clone opens and source open after successful lookup with ENOENT or EACCES. All five recovered the same way.

## Q2 · The equal-name fallback protects the path but can lose the evidence

The binding verifies the root before setup (`scripts/stage_release.py:241–254,275–284`). If that directory then disappears, `root == src` still selects the source branch. Both child lookups can now return absence solely because their parent is gone (`scripts/make_loop_workspace.py:242–250`). Setup subsequently queries the source HEAD and publishes the earlier list without rereading it (`:376–379,390–392,407–411`).

I bound the stream to the synthetic source, renamed that directory away only for the call to `stream_settings`, then renamed it back before the offline check. I used a clone substitute and real `git rev-parse HEAD` against synthetic detached-HEAD metadata. The same directory inode and both original file hashes survived. No files appeared at the vacated name.

| Tree | Result after the directory returned |
|---|---|
| R2 | Exit 2, `STREAM_SETTINGS_NOT_WRITTEN` on the existing schedule, no published workspace (R2 `scripts/make_loop_workspace.py:234–243,368–382`). |
| R3 | Exit 0, both `stream_settings[].sha256` values null despite both files being present at publication. |

The reader's disappearance test checks only whether anything was written at the vacated name (`s985a/test_probe_s985a.py:177–200`). That protection works. The return is the extra condition. I measured a wrong setup record only. Grading reads the stream settings independently (`chapter_13_diagnostics.py:323–339,429–437`).

If addressed, let equal names still require a successful identity check when the source lookup reports absence. For example, `(_look(src) is not None or root == src) and os.path.samefile(root, src)` would route a still-missing equal path to the existing refusal and preserve the unequal-path stand-in (`tests/test_loop_entry_real.py:60–67`). This is a suggested expression by inspection. The theoretical case holds no landing.

## Q3 and Q4 · Normal operation, interruption and reuse

Apart from Q2 and the intended error handling, I found no changed outcome. I compared healthy creation at the same temporary paths in both trees for a source stream and an empty separate stream. The settings bytes and marker settings matched. After removing creation time, the differences were the root inode, the marker file digest and, in the separate stream, the fixture's release record created before setup (`tests/test_loop_real_mode.py:55–66`, `s985a/test_probe_s985a.py:161–174`). The moving clone substitute with a separate root also succeeded on both trees.

Both trees passed the interrupted marker write and interrupted temporary unlink retries (`tests/test_create_real_stream_settings_s950a.py:82–94,170–187`). The existing writer links whole files without overwriting an existing destination (`scripts/stage_release.py:764–776`). The two files still install separately (`scripts/make_loop_workspace.py:382–387`).

The local helper repeats the small lookup idiom in `scripts/outcome_known_setup.py:45–49`. Importing a second command for it adds coupling. The grading helper follows links and also catches `NotADirectoryError` (`chapter_13_diagnostics.py:97–107`). I found no duplicate validation path, new wait or resource cap. For an existing separate file, R3 reuses one lookup result where R2 used `lexists` and another `lstat` (R3 `scripts/make_loop_workspace.py:251`, R2 `:243`, `/usr/lib/python3.10/posixpath.py:174–180`).

## Additional findings

1. **Probe count.** Request line 21 counts 28 refusals. I reproduced **26** fault refusals with correct retries, comprising 20 source and six separate cases. One read of a genuinely missing file was skipped. Two more passes were healthy comparisons. The 29th pass was the disappearance check. Only 12 of the 26 fault cases failed on R2. The 13th failure in the reader's earlier log was the disappearance check (`s985a/test_probe_s985a.py:105–123,138–148,161–167,177–200`, `s985a/logs/probe_pkgclean.log:404–417`). This does not change Q1.
2. **Pre-existing binding diagnostic outside the correction.** In both trees, one EIO at the clone's existing `configs/real_stream.json` lookup produced `REAL_DISABLED`. The loader reserves that message for absence but uses `lexists`, which swallows the fault (`scripts/stage_release.py:257–266`, `/usr/lib/python3.10/posixpath.py:174–180`). Setup refused before checking the two settings, preserved both trees and succeeded on retry (`scripts/make_loop_workspace.py:213–222,376–378,844–849`). This is a misleading diagnosis under the owner's read-failure rule. It did not publish a false marker or change a grade. The loader is unchanged by this package. Reserve the disabled diagnosis for confirmed absence when that loader is touched.

## Evidence boundary

I ran isolated copies under `/tmp` with the torch environment active, both halt variables unset, GPUs hidden and temporary storage redirected. The final R3 selection had 63 passes, one skip and four warnings. That includes 20 setup tests, the reader's 29 passes and 14 independent checks, including reproductions of the two limitations above. I compared selected cases against R2. An initial source-read injection missed Python's `Path.open` accessor. I corrected the probe and verified the one-byte read occurred in every case (`/usr/lib/python3.10/pathlib.py:1119–1127`).

All 15 supplied log hashes matched. I read the wider results without rerunning them. The full cycle log has two failures and the isolated rerun passes all four timing cases (`logs_r4/test_loop_real_cycle.log:135–137`, `logs_r4/silent_steps_vm101.log:20`). The cause was not independently established. K3 still exited 1 with 18 gates passing and the previously recorded KX0 baseline error (`logs_r4/test_stage_release_k3.log:20–29`, R2 review line 82). No real stream, worker, pipeline, training or hit-rate measurement was used.
