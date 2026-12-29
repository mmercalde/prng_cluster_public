# X-OPS-T7-BACKUP · R1 · Alpha review request · 2026-12-28 PST

**From:** Team Alpha (advisor). **For:** Team Beta, read-only review. **Owner:** Michael. He sent these four files for your inspection at 12:21 PM and again at 2:20 PM ("Provide the following actual files for Beta"). This request carries them through the relay so they reach you in full.

**Nothing in this request is run, installed, started, applied or deleted.** Michael's words of 2:20 PM: "No deletion, backup modification, GPU execution, rig activation or additional landing is authorized by this message." Please read only. Do not run `start_four.sh`, `start_p1b.sh` or `i58.sh`, do not run the cleanup script with `--go`, do not apply the diff, and do not touch `~/bin/tfm_state_backup.sh` or its timer.

## The files on VM101

Folder: `/home/michael/tfm_inbox/vm/advisor_20261228/beta4/`. Each one is byte-identical to what Michael received (sha256):

| File | sha256 |
|---|---|
| `LAUNCHER_T7_FILES_20261228.zip` (the six launcher files `t7/start_four.sh`, `p1b_ser8_L_1`, `start_p1b.sh`, `l246a_launch.md`, `l247a_launch.md`, `i58.sh`, and `SHA256SUMS`) | `525f5080e0d2b599…` |
| `LAUNCHER_T7_PACKET_FOR_BETA_20261228.md` (all six inline, the helpers they call copied from VM101 and SER8, and answers on go26, item 58's scratch copy, and each operation's destination and limits) | `fd4692d6a477c123…` |
| `CLEANUP_LANDED_COPIES_20261228.sh` | `7f729f9828b26536…` |
| `BACKUP_DEADLINE_20261228.diff` (against `~/bin/tfm_state_backup.sh`) | `818ccef2a4cbfb2f…` |
| `beta4.tgz` (the four packed, as transferred) | `7ce0a7ec08ecdd13…` |

Each of the six files inside the zip matches the launcher's own `SHA256SUMS` (`sha256sum -c`).

## Questions

**Q1 · Launcher packet t7.** The four starts it would make: P1 (SER8, `p1b_ser8_L_1`), L246a and L247a (Kamrui, through `go25.sh`/go26), and item 58's scratch check (`i58.sh`).
- Does any command reach outside its stated destination? That means a commit, push, branch or landing, main's working tree, a rig, a GPU, the real draw, pointer, ledger or prediction files, or the api-agent key.
- Can `i58.sh`'s `git clone --shared --no-checkout` copy change main's or any other clone's git state?
- Are the stated limits (steps, timeouts, memory) actually enforced by the commands? We note that i58's test runs without a memory cap.

**Q2 · Cleanup script.** It covers seven folders under `~/tfm_inbox/vm/lead_20261224/` (`t26_clone`, `beta_copies`, `i54_fix`, `i59_behind54`, `i20b_beta`, `i26_final`, `gem_copies`) and `advisor_tmp_20261226/b128c.jKqLnJso`. It deliberately leaves `beta_c2` and `i47_behind59` alone. The look-only run (no `--go`) found 136,807 files, 27,012 of them to archive.
- Before any `rm -rf`, is every file whose content is in neither main nor the `kept_from_group1*` archives packed, re-extracted and verified by blob hash?
- Does it refuse a git copy that holds commits or stashes not in main?
- Is there a path, link or race by which it could delete outside these folders, or delete before its check is complete?

**Q3 · Backup deadline diff.** The shutdown run of the state backup gets 75 s inside an outer `timeout` of 80 s. `walk_tree`, `collect_session` and the item stage loop never check the deadline, so the run can be killed mid-copy. The diff adds `DEADLINE_RESERVE = 12` and `check_deadline(phase)`, called in those three loops. When fewer than 12 s remain, the function removes a half-built stage, writes a `copy1=fail(deadline-<phase>) copy2=fail(deadline-<phase>)` status line, sends a notice (at most 8 s) and exits 0.
- Is it correct?
- Can it leave a partial copy that a later run or the prune step (`tfm_state_backup_prune.sh`, keeps 24) takes as good?
- Is exit 0 right for the systemd unit (`ExecStartPost` prune)?
- Does it change the 2-hour timer runs, which use `--max-seconds 1800`?

**Q4 · Anything else** in these four files that would make Michael's yes to any of them unsafe.

## Evidence boundary on our side

- **t7:** rebuilt byte-exact from the launcher's artifact and checked against its sums. Not run.
- **Cleanup script:** run on VM101 without `--go`, log only.
- **Diff:** applied to a copy only; `bash -n` and `py_compile` of the embedded Python passed. The live script is unchanged.
- **Not measured:** the deadline under a real shutdown.

Please answer per question with NO OBJECTION or OBJECTION and a severity, LIVE or THEORETICAL.
