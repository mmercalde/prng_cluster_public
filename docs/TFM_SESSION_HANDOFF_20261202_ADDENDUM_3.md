# TFM session handoff 2026-12-02 — addendum 3 (15:50 PST, updated 16:40)

Written for a fresh chat. Read after `TFM_SESSION_HANDOFF_20261202.md`, addendum 1 and addendum 2, and with `claude/TFM_HASH_POLICY_TRACKER.md` (last updated 14:15).

**State at 16:40 (checked on VM101):** main `d6b4235`, tree clean. Note: an earlier note in this session read the HEAD as `d8b4235`; that was wrong. Nothing in TFM committed this session. **No agent running.**

## 1. Fresh-copy proof s60p: done — PROOF NOT GREEN (2 reds caused by the patches)

Report read in full by the lead: `/mnt/scratch/tfm_worktrees/sub/20261202-141227-s60p_freshproof/docs/drafts/proof_20261202/PROOF_STEP23_AND_HASH_20261202.md` (evidence in `evidence_s60p/` beside it; full logs and clones at `/mnt/scratch/s60p_proof/`, 18 GB, deletable after review). Agent's own numbers below; the lead re-ran nothing.

- **Apply:** all three patches (Step 2-3 batch V2, WATCHER V2, hash combined) applied clean onto `d6b4235` in that order, no reject, no fuzz; two offset hunks in the two shared test files, all `+` lines present. No resolution patch needed.
- **Coordinator suites (group 1): 14:16:57 to 14:41:03**, all green (item 4 80/80; 4b 34/34 + 30/30; 4c 68/68, 41/41, 61/61; c1 22/22 + 18/18; four new Step 2-3 suites 73, 21, 16, 25 passed). No coordinator process left.
- **Group 2: 14:41:18 to 16:24:09.** Everything else green, including walk-forward 108/108, ch14 single 87/87 (negative control green) and compare 30/30, both new hash suites (11/11 + 38/38; 7/7 + 39/39), grading link 62 + 85/85, selfplay NN 46/46.
- **R1 (caused by hash patch B6):** `tests/test_ll6_inference_bundle.py` gate `LL6.step6_cli_default_output_identical_to_base` red; 13/14 gates, 9/13 mutants. B6 adds `{file, hash, required, role}` entries to Step 6 `agent_metadata.inputs`; this suite compares Step 6 output to base key by key and has no set-aside for them (G19, s1_defaults, G-STEP6-SAME got one; this suite was missed). Green on clean `d6b4235` (14/14, 13/13).
- **R2 (caused by WATCHER V2 hand-down):** `tests/test_why_report_flags.py::test_argv_builders_unchanged` red (`assert 53 == 9`). The test diffs `agents/watcher_agent.py` against `7f28109` and allows only recorded owner patches; the hand-down's 44 lines are not registered. Green on clean (32 passed).
- **Both fixes are test allowances, not product changes.** Owed: a checked set-aside (like `drop_hash_policy_inputs`) in R1's comparison; register the WATCHER V2 lines in R2's allowance. Both are changes to Beta-reviewed tests → FOR BETA list. Rerun only those two suites (+ their mutants) after.
- **Not caused by the patches (red on clean too):**
  - P1 `test_s172_miner_seed_start.py` G-E2E: `serve_trial_timeout` at box load ~115; **10/10 + 10/10 PASS at load ~19**. Load, not code.
  - P2 dataset-authority suites (`s172_p05`, `step1_search_record_stage1`, `seed_domain_cursor_amendment`) red in a fresh clone without the git-ignored `daily3*.json`; **all green with the files copied in, A and B** (37/37, 39/39 + 33/33, 41/41). This answers s58h's owed question: the Step 1 precheck changes nothing for these suites.
  - P3 `test_registry_ll_register.py::test_ll_argv_behaviour` red on clean `d6b4235` (green at `883f39d`); likely from `62b3ad7` (agent: UNVERIFIED, not bisected). **NEW to the record — needs a to-do line.**
  - P6 `test_pwc_backup_stage3.py` 9/14 gates, 12/28 mutants, red on clean (stale text anchors after `bd5eb56`, `435a46b`, `62b3ad7`). **NEW to the record — needs a to-do line.**
  - P4 root `test_prediction_generator.py` 12 failed; P5 `test_loop_entry_replay.py` E09/E28 `NOT_BUILT` and `M_E43G_JOURNAL` survivor — ALREADY RECORDED.
- **Guards:** main tree `git status` empty before and after; nothing written outside `/mnt/scratch/s60p_proof/`.
- **Cost:** $7.50 would-have-cost at API prices (subscription, not billed), 136 min.

**Lead's recommendation (put to Michael 16:40, no answer yet):** one small build agent to fix R1 and R2 (test allowances only) plus an attack agent on it, via `api-agent` (subscription route); rerun just those two suites and their mutants; then the two Beta requests with R1/R2 fixes and the s60x gaps listed as FOR BETA items. No new full proof unless the fix touches product code.

## 2. Done this afternoon

- **Launcher 0.3.0 installed and committed by Michael**: `~/claude-api-agents` commit `9d00c9d` (patch V4, sha256 `cb9dbb4d…c34ef`, 10 files). Tests 128 OK, mutants 225/225 killed (his run). Smoke runs all passed: DeepSeek `OK` ($0.011 actual); subscription `OK`; `smoke-md` quoted the `CLAUDE.md` first heading, so agents now get the project contract in their prompt; `smoke-ldlp` `LD_OK`; `smoke-ss` `absent` (project settings files are not read by agents).
  - **From now on launch agents with** `api-agent run --kind build|attack|docs|readonly --worktree /home/michael/distributed_prng_analysis --prompt-file FILE` (or `--dir`). Not the old `~/tfm_inbox/sub-agent.sh` / `sub-agent-dsk.sh`. Attack agents never on DeepSeek (the launcher enforces it).
  - Every TFM agent prompt now carries `CLAUDE.md` (about 13k tokens; about $0.10 more per agent at API prices).
  - Do not run `api-agent budget reset`; the ledger already holds $215.
- **LLM model storage** answered: save to `/mnt/models-library` on VM101 (= Zeus `/mnt/crucial-bk/models` over NFS); rigs pull with `model-sync <name>` to `/mnt/sata/models`. Measured 15:17: 523 GB section, 303 GB used, 193 GB free, only 22 GB of it models (the Qwen3.6-35B file). Michael said 200 GB is not much. **Open:** what the other ~280 GB on `/mnt/crucial-bk` is (guess, unverified: old VM101 backups). Asked him to run `ssh root@192.168.3.128 'du -sh /mnt/crucial-bk/* | sort -h'` from VM101. No answer yet. Nothing deleted without his yes.

## 3. Waiting on Michael

1. **R1/R2 fix agents** (section 1 recommendation).
2. **Beta requests.** No yes yet. Plan: after R1/R2 fixed, send the two Beta requests (hash combined patch; Step 2-3 batch V2 + WATCHER V2), carrying the s60x gate gaps (A-1..A-4, P2-1, P2-2), A-5 (W-2 hashes one read, scores another), A-6 (`"config "` trailing space) and the R1/R2 test changes as FOR BETA items; then one final fix pass with Beta's findings. No relay without his quoted yes (`docs/exchange/RELAY_PROTOCOL.md`).
3. The `/mnt/crucial-bk` size listing (above).

## 4. Patches ready, not landed (all against `d6b4235`)

| Patch | Path | sha256 |
|---|---|---|
| Hash policy, combined (B1-B11, 16 files) | `…/sub/20261202-131235-s58h_hashcombine/docs/drafts/hash_policy_v1/HASH_POLICY_COMBINED_20261202.patch` | `3c9dacca…6eedcf` |
| Step 2-3 batch V2 | `…/sub/20261202-130449-s57f_step23fix/docs/drafts/step06_v1/STEP23_BATCH_V2_20261202.patch` | `22523545…c4a20` |
| WATCHER hand-down V2 (owner applies by hand) | same folder, `WATCHER_HANDDOWN_V2_20261202.patch` | `17da80f2…d3acc` |
| To-do and policy wording V2 (24 files) | `…/sub/20261202-115727-s53d_todolines2/docs/drafts/hash_policy_v1/TODO_AND_POLICY_WORDING_V2_20261202.patch` | `8e3390b1…79d7` |

Order: R1/R2 fix → rerun those two suites → Beta → final fix pass → fresh-copy proof again if product code changed → Michael lands (hash patch, Step 2-3 batch, WATCHER by hand, wording patch) → before the Step 0-6 run, verify the worker checksum on each rig → Step 0-6 run (rigs up, runbook choices, Michael launches; keep box load low — P1).

## 5. Is the master to-do list current? No.

`docs/TODO_CONSOLIDATED.md` at `d6b4235` does not yet have this session's items. They are in the wording patch above, which has not landed, and its statuses are a **12:05 snapshot**. At landing, touch up:
- hash rows: B1-B11 state after proof and Beta; B8/H1-H5 parked until after the Step 0-6 run;
- add the B-2 line (per-run ramdisk folder, fix after the Step 0-6 run; s57f wrote a ready line);
- **add P3 (`test_registry_ll_register.py::test_ll_argv_behaviour` red since about `62b3ad7`) and P6 (`test_pwc_backup_stage3.py` stale anchors) — both pre-existing reds found by s60p;**
- **record that dataset-authority suites need the git-ignored `daily3*.json` in a fresh clone (P2; only in memory before);**
- Step 2-3 batch status;
- launcher 0.3.0 now in use (it is not a TFM file; one line is enough if any);
- the 21 old `TODO_MASTER_*` files get the "SUPERSEDED (owner 2026-12-02)" first line from the same patch.

The live hash detail is in `claude/TFM_HASH_POLICY_TRACKER.md` (not updated since 14:15; update with the s60p result).

## 6. After the Step 0-6 run

B8/P1, H1-H5, B-2, old rig-address / ROCm rule change, C4 second checkpoint read, per-trial dataset re-read, `--config-file` route hash, A3 survivors hash at promotion, A4 `synthetic_draw_injector.py` hash.

## 7. Carried, untouched

Five Lane 1 reports unread (s37b, s38_U2, s38_U3, s38_U4, s38_T); s40 state-backup report body unread (11 flagged files before any push); Vultr forward draft; rig boot-message retry; ruling records owed (DeepSeek route order and fallback rule; "keep Claude API + DeepSeek + Beta", 12:03; launcher decisions). Scratch folders deletable later: `/mnt/scratch/s50c_lanes`, `s57f_lanes`, `s60p_proof` (18 GB; report read), DeepSeek trial folders.

## 8. Costs today (to 16:40)

- Claude API credits: $4.00 left of $215 (renews Dec 23). Untouched this afternoon.
- DeepSeek: $17.44 balance (s53d about $0.24 earlier; smoke $0.011).
- Subscription agents: about $185 would-have-cost at API prices through 14:50, plus s61l $3.60, s60p $7.50, smoke runs $0.60. Not billed.

## 9. Access notes for the next chat

- VM101 terminal: Chrome device VM101, `http://127.0.0.1:7681`, shared tmux session `tfm` (another TFM chat uses it). Read the screen by screenshot; type ASCII only. Confirm the hostname `zeus-ubuntu-vm`.
- Reports: `http://127.0.0.1:7698/sub/<worktree>/…` (root `/mnt/scratch/tfm_worktrees`). Agent status files (`.done`, `.result.json`) are **siblings** of the worktree folder, not inside it. Close reading tabs after use. Call `tabs_context_mcp` with createIfEmpty first.
- Zeus host: `pve-zeus`, `root@192.168.3.128`, reachable from VM101 by key.
