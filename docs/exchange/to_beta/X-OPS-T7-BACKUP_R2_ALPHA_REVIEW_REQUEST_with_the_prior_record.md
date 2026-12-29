# X-OPS-T7-BACKUP · R2 · Alpha review request · 2026-12-28 PST

## Prior record
**Searches,** by the lead on main `3d4189e`, 2026-12-28, scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange docs/drafts CLAUDE.md AGENTS.md`:
`grep -rlE "tfm_state_backup|state backup"`; `"item 58|service that starts the loop"`; `"clean-up|cleanup_landed|redundant copies"`; `"max-seconds|DEADLINE|shutdown run"`; `"go25|go26|capjob"`; `"parallel_families|families side by side"` (no hit).

| Where | What | Label |
|---|---|---|
| `docs/TODO_CONSOLIDATED.md` B139, B151, B102, B155 | the state backup's rules: what is unreleased stays out; a listing that times out is named and not fatal; a failed run sends a Telegram text; what is not collected | ALREADY RECORDED. That the shutdown run can be killed in the middle of a copy is in none of them: NEW |
| `docs/exchange/from_gemini/X-M1-ITEM8A_R1_GEMINI_REVIEW.md`; `docs/drafts/m1_item8a_landing_set_s837a/tfm_state_backup.diff` | the last reviewed change of that script (the wait while a draw is unreleased) | ALREADY RECORDED |
| `CLAUDE.md:469` and the lines after it (owner 2026-12-21) | finished work lives in GitHub; redundant copies are deleted after the byte check; how a delete script must be written | ALREADY RECORDED, governs Q2 |
| `CLAUDE.md:281-295` (owner 2026-12-22) | memory rules per machine: Kamrui 4 GB per job, five jobs; SER8 6 GB through `capjob.sh` | ALREADY RECORDED, governs Q1's limits |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:51, 67, 96` | item 58: minimal restart unit, installed only by Michael; the persistent halt first (item 45, landed) | ALREADY RECORDED |
| Rows B44 and B13, B94, B141, B142 | what l247a (B44's fix round) and P1 (families side by side) rest on | ALREADY RECORDED; P1 itself has no row yet |
| The owner, 2026-12-28, 12:21, 2:20, 4:12 and 6:33 PM | "Resolve the delivery of the Launcher and backup files to Beta through the existing review mechanism. ... Do not circumvent refused operations." "Backup deletion and backup-script modification remain subject to separate authorization." | the order for this review |

Nothing here changes a ruling. **Not searched:** the hosts, the private repository, the ruling files beyond the lines quoted.

**What is new against R1: this section only.** R1 came without it and was rightly stopped at intake; the lead read R1 before the relay and missed that. The files, the sums and the questions are the same. By the owner's word of 6:33 PM the lead has since started B169's refit and the two selfplay pieces as builds of its own; the four starts of t7 are moved to nobody and wait for this review and for his decision.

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
