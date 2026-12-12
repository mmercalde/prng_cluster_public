# TFM session handoff 2026-12-03, addendum 7 (18:48 PST): fix landed, rigs updated, rigs off

**A new session starts here.** Read this file first. Addenda 3 to 6 hold the detail behind it; where they differ, this file governs.

main = origin = public = `2aa1d7c`, clean. No agent running. No relay running. No GPU used today by this work. All three rigs are powered off.

## 1. Landed tonight (by the owner, `owner_land`)

| Commit | What |
|---|---|
| `573465f` | Beta exchange X-STEP3-STALE-CHUNK R1 (review: no objection, three suggestions, all adopted; closing note filed) |
| `b7f2a8c` | Step 3 stale-chunk fix, tests, runbook with rig-deploy step P01b, TODO rows, CLAUDE.md agent rules, notes (27 files) |
| `2aa1d7c` | Docs: rig deploy recorded, rig code comparison, TODO row for a full code sync to the rigs, fix row hash filled in |

Earlier today: `df92f2e`, `aa29a31` (hash policy), `e67ea98` (three-run runbook).

## 2. Rigs

- Owner 18:20: "you can boot the rigs via their tuya commands- they wont have the gpus but you can update them". The lead switched the three outlets on with `rigpower.py` at 18:21. All three came up in Proxmox with CT100 running; no boot command was needed; rig-6600b started from the outlet alone.
- **Deploy done 18:26:** nine files from `b7f2a8c` to each CT; every hash equals the landed commit. Rollback copy on each CT: `~/rig_archive/pre_step3fix_20261204_022643Z/`. Evidence on VM101: `~/tfm_inbox/deploy_step3_cts.out`. `2aa1d7c` is docs only, so the nine files are unchanged since.
- Before the deploy the rigs were behind main on four of the nine files and lacked `utils/step2_config.py`.
- **Code comparison (read-only):** 900 tracked code files; on every CT 801 same, 45 differ, 54 absent. Nothing the rigs execute for Steps 1-3 is among the 45 or 54, except the old fused reverse sieve path. Record: `docs/drafts/item7_v1/NOTE_RIG_DEPLOY_AND_CODE_COMPARE_20261203.md`.
- Owner 18:37: the full code sync to the rigs goes on the TODO list after the three Step 0-6 runs. Landed as a row, NOT STARTED.
- Drives, read live: each rig has an ORICO 477 GB (Proxmox + CT100) and a Timetec 256 GB (the old bare-metal drive, wiped 2026-11-28, now Proxmox storage `sata` at `/mnt/sata`).
- **Shutdown, owner 18:44:** "power the rigs down via proxmox then power the outlets off. then i will start a new chat". No worker was running on any CT. `poweroff` on the three Proxmox hosts at 18:45; all six addresses stopped answering by 18:46; the three outlets switched off with `rigpower.py`; status read at 18:47: rig-6600c OFF, rig-6600 OFF, rig-6600b OFF, Zeus ON.
- The GPU power supplies were off the whole time. They are switched by hand by the owner.

All owner statements above are verbatim in `logs/e2e_session/OWNER_RULING_step06_three_runs_20261203.txt` (main tree, git-ignored). No go to launch any run has been given.

## 3. What run 1 needs, in order

Runbook: `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` on main.

1. Owner switches the GPU power supplies on and the rigs are powered on (outlets via `rigpower.py on`, with his go). They boot straight into Proxmox with CT100. Expect 8 cards per rig.
2. Owner's fleet checks: P02, P02b, P02c, P03. P02b should show every line equal (the deploy is done; P01b need not be repeated unless main's nine files change).
3. VM101 checks P04 to P09.
4. Volume gate P10 [GPU, VM101 3080 Ti; tell the owner first]. Expected REFUSE as for run I (phase 3 about 2.37 million, phase 4 596,382, cap 50,000). Then the owner's one-off in words, naming run 1 and the figures.
5. P11, the owner's go, P12 [GPU]. No agent running at launch (or launcher edit S4).
6. After WATCHER exits: P13 to P16, then the records (runbook 6.8).

Each run is one frozen pass. It is not a measurement of the learning loop and makes no hit-rate claim.

## 4. Open

- DeepSeek: off by the owner since 14:07. Balance showed $21.74 at 17:02 (was $1.74). Asked 17:44 whether it is back on; no answer. Until he says so, launch agents with `--route subscription --model opus`, and always with `--max-turns` and `--cap`.
- Deferred to-do rows, after the runs: the merge compares seeds not whole rows; the coordinator erases a failed job's record after a retry; old Step 3 producers lack the fix; smaller merge limits; the full rig code sync.
- UNVERIFIED: everything about the fix on a real rig; the worker-error retry through real dispatch; no third attack on the last code change; the full walk-forward self-test not run on this tree.
- Run 2 thresholds not chosen. Run 3 needs new launch code (miner workers do not serve a second trial) and the owner's choice of form.
- Owner choices unruled: `--step2-apply`, Step 2 trial count, netconsole.
- Carried: retire root `test_prediction_generator.py` (owner's hand); s53d wording patch; Lane 1 reports unread; 282 GB VM101 image delete not approved.
- Scratch on VM101 not cleaned (owner: wait). Added today: `~/tfm_worktrees/land-run06-docs`, `land-step3-fix`, `land-todo-rigsync`, `land-hash-final`; `/mnt/scratch/s85_combined/`, `s70p_lanes`, `s74p_lanes`, `s73b`, `alpha_wf`; `/home/michael/run06_deploy_b7f2a8c`; today's agent worktrees; `~/tfm_worktrees/_read/*`; helper scripts and evidence in `~/tfm_inbox/`.

## 5. Working method

- VM101 browser deviceId `337d9ee9-34bf-4c11-b6a3-c487c96374e1`. Terminal `http://127.0.0.1:7681` (confirm host `zeus-ubuntu-vm`). Reader `http://127.0.0.1:7698/_read/` serves `~/tfm_worktrees/_read/*.txt`; page text cuts at 50,000 characters.
- Write files on VM101 with a quoted heredoc and compare sha256 with a local copy. Non-ASCII characters do not survive typing; keep typed files ASCII.
- Only one session writes in `~/distributed_prng_analysis` at a time, and nothing writes there during a Beta relay.
- Rig power: `~/smart-plugs/bin/python ~/tuya-config/rigpower.py status|on|off|cycle <rig>`; `off` only after a clean `poweroff` on the Proxmox host (root@192.168.3.121, .155, .163). Never the Zeus outlet.
- Lessons today: an attack agent finds what syntax checks do not; read an agent's document edits line by line before landing (one misquoted the owner); agents get short prompts, named line ranges, a turn limit and a cost cap.
