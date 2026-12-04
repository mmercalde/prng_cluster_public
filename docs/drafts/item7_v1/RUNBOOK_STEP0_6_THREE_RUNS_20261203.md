# RUNBOOK - three Step 0-6 test runs under WATCHER on real data, one after the other - 2026-12-03

**Status: this is the runbook to use. It supersedes RUNBOOK_STEP0_6_TEST_RUN_20261201.md. It is self-contained. The two working drafts of 2026-12-03 (s75d single pass; s77d merge) are not landed and must not be used.**

---

## Prior record

### Searches run by the three sources (each in its own worktree at `aa29a31`; `/bin/grep`, read-only)

`SC` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`. Each pattern: `/bin/grep -l -i PATTERN $SC`,
then `/bin/grep -rl -i PATTERN docs/exchange | wc -l`.

s75d's searches:

| # | Pattern | Files in `SC` | `docs/exchange` files |
|---|---|---|---|
| R1 | `Step 0-6\|0-6 test\|end-step 6\|0->6\|0→6` | 11 | 2 |
| R2 | `STEP1_DATASET_HASH_MISMATCH\|checkpoint_sha256\|STEP 6 REFUSED` | 0 | 7 |
| R3 | `survivor_source\|survivors_scored` | 7 | 6 |
| R4 | `TFM_RIG_PROFILE\|TFM_RIG_SET_ID\|_hand_down_rig_profile\|TFM_STEP23_VERIFIED_NODES` | 0 | 1 |
| R5 | `local-tree\|local_tree\|B16\|B17` | 8 (other items reuse B16/B17 in `CHAPTER_13_AUDIT.md`, `CHAPTER_14_AUDIT.md`) | 27 |
| R6 | `netconsole` | 11 | 18 |

s76r's searches (scope `S` = the same set):

| # | Command | Scope |
|---|---|---|
| R1 | `/bin/grep -l -i -E "Step 0-6\|0->6\|0→6\|run06\|test pass"`; `-rl` of `"Step 0-6\|0-6 test\|run06"` | `S`; `docs/exchange` |
| R2 | `/bin/grep -l -i -E "TFM_RIG_PROFILE\|TFM_RIG_SET_ID\|step23_endpoints"` | `S`; `docs/exchange` |
| R3 | `/bin/grep -l -i -E "survivor_source\|count-only"` | `S` |
| R4 | `/bin/grep -l -i -E "checkpoint_sha256\|dataset bytes\|file-hash\|hash policy"`; `-rl "hash polic"` | `S`; `docs/exchange` |
| R5 | `/bin/grep -l -i -E "/dev/shm/prng\|B-2"` | `S` |
| R6 | `/bin/grep -l -i -E "deploy.*(scorer_trial_worker\|full_scoring_worker)\|(scorer_trial_worker\|full_scoring_worker).*(deploy\|rig)"` | `S`, `docs/drafts/step06_v1/*.md` |
| R7 | `/bin/grep -n "B19"` | `docs/drafts/item7_v1/*.md docs/TODO_CONSOLIDATED.md`; `-rln` over `docs/drafts/step06_v1/` |
| R8 | `/bin/grep -rn -i "chunk.*copy.*fail\|chunk copies\|stale chunk\|scoring_chunks.*\|\| true\|chunk scp"` and `"N-6\|remote copy"` | `docs/drafts/step06_v1/*.md`, `docs/exchange/*/X-STEP23*`, `docs/CHAPTER_4_AUDIT.md`, `docs/CHAPTER_4_FULL_SCORING.md`, `docs/TODO_CONSOLIDATED.md`, `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md` |
| R9 | Read in full: CLAUDE.md, AGENTS.md, the 2026-12-01 runbook, readiness report and verify report, TODO section 0 rows `:53`, `:60-72`, `X-STEP23-BATCH_R1_BETA_REVIEW.md`. Read in part: `READY_B17_20261202.md` §4, `READY_STEP23_BATCH_20261202.md` "What is not proven on a real rig" | docs |
| R10 | `ls logs/e2e_session/` filtered for `step06\|run06\|o6_auto\|b17_ramdisk\|hash`; read four ruling files | host, read-only |

Searches added by the s77d merge (worktree `aa29a31`; `/bin/grep`; read-only):

| # | Command | Scope | Result |
|---|---|---|---|
| R7 | `/bin/grep -l -i "stale chunk\|chunk copy\|chunk transfer"` | `SC`; `-rl` over `docs/exchange` | 0 in `SC`; 5 in exchange. **`X-ITEM4-STEP2_R1_BETA_REVIEW.md` Q2 records the mechanism of s76r row 4**: "Step 3 continues when chunk `scp` fails. A reachable worker with the prior file at that path can score it". Fixed for the on arm only (item 4b; `run_step3_full_scoring.sh:421-442`). `X-ITEM4-STEP2_R2_BETA_REVIEW.md:28` "NO OBJECTION" |
| R8 | `/bin/grep -l -i "three runs\|tighter threshold"` | `SC`; exchange | 1 in `SC` (`PROJECT_FILE_CATALOG.md`, read: unrelated); 2 in exchange (not read) |
| R9 | `/bin/grep -l -i "survivor_volume_gate"` | `SC`; exchange | 0 in `SC`; 14 in exchange (names only; not read) |
| R10 | `/bin/grep -l -i 'pkill -f "\[w\]atcher_agent"\|claude -p'` | `SC`; exchange | 1 in `SC` (`CHAPTER_11_FEATURE_IMPORTANCE_VISUALIZATION.md:949`, read: an LLM fallback, unrelated); 0 in exchange |
| R11 | `/bin/grep -n -i "window_trials\|real search"` | `TODO_CONSOLIDATED.md`, `LEADS.md`, `BACKLOG.md`; `-l` over proposals, rulings, chapters, audits | `docs/TB_RULING_RUN4_ROUTING_AND_PINNED_GEOMETRY.md:16`, `:118-124` (pins; "`window_trials=1` produces exactly the pinned trial"); `CHAPTER_10_AUDIT.md:185` (`window_trials` is the declared key). No TODO row schedules a multi-trial miner search |
| R12 | `/bin/grep -n "B19"` | the 2026-12-01 runbook | One hit, `:158` ("see B19"); no definition |

Also read by the sources: CLAUDE.md, AGENTS.md; the owner ruling file of 2026-12-03; the 2026-12-01 runbook,
readiness and verify reports, `TODO_CONSOLIDATED.md:53`, `:60-72`, `:168`; the two Beta reviews
`X-STEP23-BATCH_R1_BETA_REVIEW.md` and `X-HASH-POLICY_R2_BETA_REVIEW.md`; the owner ruling files listed below;
`~/skipsw_run_i/logs/stage4/params.json`, `volume_params.json`, `volume_gate.log`, `volume_gate_record.json`,
`search_open.log` (head); run I's ledger `~/skipsw_staging_i/miner_ledger.db` stripe totals (read with
`?mode=ro&immutable=1`; counts only); `~/skipsw_launch_i.sh:84-126`, `:255-268`, `:370-384`, `:505-553`; the code named
in the sections below. The line anchors in this runbook were re-read at `aa29a31` in this session (section 13).

### Documents that decide, authorise, schedule or record this subject

| Document | What it records |
|---|---|
| `OWNER_RULING_step06_three_runs_20261203.txt` | Three runs, one after the other, from run I's settings. No launch go; no cap one-off; no ruling on `--step2-apply`, Step 2 trials, netconsole |
| `OWNER_RULING_step06_test_runbook_20261201.txt` | The runbook's go; the choices are not ruled one by one |
| `OWNER_RULING_step23_faults_first_20261201.txt` | Fix B16 and O-6 first, then the Step 0-6 run |
| `OWNER_RULING_o6_automatic_20261201.txt` | "WATCHER hands its own rig addresses down to Steps 2 and 3, so they always match." |
| `OWNER_RULING_b17_ramdisk_same_batch_20261202.txt` | B-1 "lets check the rigs"; W-2 yes; B-2 fixed after the Step 0-6 run |
| `OWNER_RULING_lift_baremetal_address_rule_20261201.txt` | Bare-metal installs wiped 2026-11-28; the "must not be corrected" rule lifted |
| `OWNER_RULING_remove_baremetal_profile_20261201.txt` | "Remove it." (the baremetal profile); not landed at `aa29a31` (`rig_profiles_config.json` still lists `baremetal` and `proxmox`) |
| `OWNER_RULING_rig6600_amdgpu_loadfile_20261201.txt` | rig-6600b powered down 2026-12-01 22:00, outlet off; rig-6600 amdgpu load file takes effect at next boot |
| `OWNER_RULING_file_hash_policy_20261202.txt`; `TODO_CONSOLIDATED.md:65` | The file-hash policy, landed `aa29a31` |
| `TODO_CONSOLIDATED.md:62` | The Step 0-6 row: NOT RUN; blockers 1-3; blocker 3 says "the runbook does not carry this yet (update owed)" |
| `TODO_CONSOLIDATED.md:63` | B-2 (shared `/dev/shm/prng/stepN`): NOT BUILT, fix after the Step 0-6 run |
| `TODO_CONSOLIDATED.md:66-72` | Hash open items H2, S5, A6, non-path checkpoint, OpenCL log line, test follow-ups, reds P1-P6 |
| `TODO_CONSOLIDATED.md:168` | Netconsole re-arm, three NCPROOF lines before any run: OPEN |
| `docs/CHAPTER_7_AUDIT.md:44-47` | Step 6's default path raises on count-only survivor stubs |
| `docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md` Q2, Q4 | Stale CT chunk after a failed `scp`; fix asked for the on arm |
| `docs/TB_RULING_RUN4_ROUTING_AND_PINNED_GEOMETRY.md:118-124` | Seven pins or none; `window_trials=1` gives exactly the pinned trial |
| `config_manifests/survivor_volume.cap` | Cap 50,000 per phase, `compare: point`, min sample 67,108,864, allowlist `sunshine`; "Raised only by the owner" |
| `X-STEP23-BATCH_R1_BETA_REVIEW.md` Q16 | No LIVE objection; follow-ups A-1..A-6, N1 recorded |
| `X-HASH-POLICY_R2_BETA_REVIEW.md` | No LIVE objection; "The real WATCHER Step 1 launch and actual fleet/OpenCL execution are **UNAVAILABLE**" |
| `logs/skipsw_session/OWNER_OVERRIDE_runI_cap.txt` | Run I went past the volume cap "this one time" |

### Labels for each item this runbook raises

| Item | Label |
|---|---|
| Three runs in sequence | **ALREADY RECORDED** (owner ruling 2026-12-03); the run sections are **NEW** |
| Status of B1-B19 and U-1..U-22 at `aa29a31` (section 4) | **ALREADY RECORDED** items; their re-check at `aa29a31` is **NEW** |
| B16, B17, O-6 closed | **ALREADY RECORDED** (`TODO_CONSOLIDATED.md:62`, landed `2b71e40`, `71fc169`); line anchors here are **NEW** |
| One `--start-step 0 --end-step 6` launch as the primary form | **NEW** as a runbook form; it follows the owner's choice A (`OWNER_RULING_step23_faults_first_20261201.txt`) |
| `survivor_source: scored` and `survivors_scored` in the run params | **ALREADY RECORDED** (verify report B13; `TODO_CONSOLIDATED.md:62` blocker 3); carried here as owner choice OC-6 |
| s76r row 4, stale CT chunk in off mode | Mechanism **ALREADY RECORDED** (`X-ITEM4-STEP2_R1_BETA_REVIEW.md` Q2). That the off arm still has it at `aa29a31`, and no TODO row tracks it: **NEW** (R7: 0 hits in `SC`). Section 3 |
| s76r row 9, launcher `pkill` kills `claude -p` agents | **NEW** |
| s76r row 10, `PYTHONPATH=.` on the halt commands | **NEW** |
| s76r rows 15 and 17-19 | **NEW** as run-path observations; row 15's W3 non-fatal rule and row 19's LightGBM-CPU rule are **ALREADY RECORDED** in code |
| s76r rows 16 and 22-26 | **ALREADY RECORDED** (`VERIFY` B7 item 4 for row 22; CLAUDE.md §3 for row 23; `TODO_CONSOLIDATED.md:63` for row 25; the 2026-12-01 runbook U-14 and the owner's 2026-12-02 Q1 for row 26) |
| Measuring candidate thresholds with the volume gate (section 8) | **NEW** as a procedure; the gate is **ALREADY RECORDED** |
| Miner workers get a shutdown frame at the end of each trial (section 9) | **NEW** as a run-3 concern (by reading) |
| Run I's measured per-phase counts (2,369,506; 596,382) | **NEW** in this record (read from run I's ledger) |
| Anything that changes a ruling | **none** |

### Not searched

- The rigs, the Proxmox hosts, power and boot state, deployed files on the CTs (no ssh).
- The ser8 archives, the private repository, project files outside the repository.
- `docs/exchange/` beyond the hits read above.
- No test suite was run.

---

## Before you launch (one page)

### The three runs

| Run | Step 1 settings | Where it stops today without a new owner act |
|---|---|---|
| 1 | Run I's params unchanged (window 12, anchor 6695, midday, thresholds 0.30/0.30, skip 0-16, one trial) | **At P10.** The volume gate is expected to say REFUSE, as it did for run I. Run I's one-off does not cover run 1. Without a new one-off in words, P12 is not run |
| 2 | Run I's params with tighter thresholds | **Before P09.** No threshold values are chosen or measured. Section 8 says how to measure candidates |
| 3 | A real Step 1 search (`window_trials` above 1) | **Before P09.** The form is not chosen. One key unknown (miner workers after trial 1) is open. Section 9 |

Runs are **one after the other, never at the same time** (owner 08:07). Two Step 2 or 3 runs on one host race
`/dev/shm/prng/stepN` (B-2, `docs/TODO_CONSOLIDATED.md:63`, OPEN).

### The owner's open choices

None is ruled. Each shows the recommended value.

| # | Choice | Recommended | How to change it |
|---|---|---|---|
| OC-1 | Step 1 settings per run | Run 1: run I's params (`~/skipsw_run_i/logs/stage4/params.json`). Runs 2, 3: section 8, 9 | P09 |
| OC-2 | `--step2-apply` | **off** (no key). On is not reachable through WATCHER as written: WATCHER passes Step 2 only `trials` and `legacy_scoring` (`agent_manifests/scorer_meta.json` `positional_args`, `flag_args`; `agents/watcher_agent.py:2567-2580`); `on` also needs `optimal_scorer_config.pin.json`, written only with `--step2-config-mode pin` (`run_scorer_meta_optimizer.sh:36-41`, `:424-465`) | Not offered |
| OC-3 | `--no-llm` | **on**. It changes no step decision (all manifests `file_exists`, `docs/CHAPTER_12_AUDIT.md:26-30`) | Drop it from edit S2 |
| OC-4 | Launch form | **One launch, Steps 0-6** | Two passes: edit S2 with `--end-step 1`, then section 6.9. Gives a stop point after Step 1 |
| OC-5 | Step 2 trial count | **100** (manifest default, `agent_manifests/scorer_meta.json:119`). Every trial must come back (`run_scorer_meta_optimizer.sh:74`). See row 6 timeouts | In 7.1 (or 8.3) add `trials=20` to `dict(ri, ...)` and `"trials"` to the asserted set. `trials` also sets Step 5's trial count (both manifests declare it) |
| OC-6 | Step 6 survivor source | **`"survivor_source": "scored"`, `"survivors_scored": "survivors_with_scores.json"`**. Without them Step 6 raises on run-I-shaped output (s76r row 1; `docs/CHAPTER_7_AUDIT.md:44-47`) | Leaving them out also needs both keys removed from `dict(ri, ...)` and from the asserted set |
| OC-7 | Survivor-volume cap | **Run the gate (P10) for every run.** No one-off is given for any run | The owner's one-off, in words, with the figures, before P12. The cap file is never changed |
| OC-8 | Netconsole | **Armed, three fresh NCPROOF lines before P12** (`docs/TODO_CONSOLIDATED.md:168`) | The owner may launch without it |
| OC-9 | Agents at launch (s76r row 9) | **No `claude -p` agent running** at P12 | Or add edit S4 (narrows the launcher's `pkill` pattern in the run copy) |

### Fleet checks that are the owner's (ssh, ping; agents may not run them)

| Check | Block | Pass |
|---|---|---|
| Rig hosts up in **Proxmox** (`.121 .155 .163`), CT100s up (`.122 .156 .164`) | P02 | All three rigs are powered down today: the owner powers them on first. Then: all six up; hostnames `rrig6600`, `rrig6600b`, `rrig6600c` |
| **Landed worker files deployed to the CTs** (the section 3 fix: the new `full_scoring_worker.py` and `utils/step2_config.py`, and the other seven P02b files, from the landed commit in the main tree) | P01b (the lead, by the owner's 12:22 ruling; ssh) | P01b's nine files on each CT hash to the landed commit's digests — the P02b comparison, every line equal |
| **rig-6600b was switched off 2026-12-01 22:00**, outlet off (`OWNER_RULING_rig6600_amdgpu_loadfile_20261201.txt`, read this session). On top of the power-on all three rigs need, it also needs its outlet and power button | P02 | `.155` and `.156` answer |
| rig-6600 boots with its new amdgpu load file at the next boot (same ruling file) | P02 | Recorded, not checked here |
| **Eight cards each** | P02 | `ls /dev/dri \| grep -c renderD` = 8 on each CT |
| No workers already running on a CT | P02 | "no workers" |
| **CT worker file hashes** equal the run commit | P02b | Every line equal; a difference is told to the owner |
| `~/rocm_env/bin/python` on each CT | P02b | Present |
| **CT `scoring_chunks/`** listed and hashed before the run | P02c | Listing kept in `$T/logs/run06/ct_chunks_before_<ip>.txt` |
| **Netconsole** receiver and three NCPROOF lines | P03 | OC-8 |
| VM101 still at `192.168.3.177` (the launcher hardcodes it, `~/skipsw_launch_i.sh:372`; VM101 is DHCP) | P05 | `ip -4 addr` shows `.177` |

### Stop before launch (do not run P12) if any holds

A CT host or CT down; not 8 cards on a CT; a worker running on a CT or VM101; a `claude -p` agent running and edit S4
not made; a halt flag; a non-`sunshine` GPU process; port 5700 in use; `$T`, `$S` or `$L` already present; the governed
diff not empty or the dataset digests not equal; provisioning not 0; the P09 assertion, the `diff` count or `bash -n`
fails; **P10 REFUSE without the owner's one-off in words**; a P11 check fails; no owner go for that run.

Stops during the run, and which stops are refusals rather than faults: section 10.

---

**Provenance.** This file merges three working documents of 2026-12-03 into one self-contained runbook, written by
Team Alpha agent s78d in worktree `~/.local/state/api-agents/worktrees/20261203-093735-s78d_runbook06single` at
`aa29a31`: (1) s75d's single-pass runbook `RUNBOOK_STEP0_6_TEST_RUN_20261203.md` (worktree
`20261203-074905-s75d_runbook06`); (2) s76r's independent readiness check `REPORT_STEP0_6_READINESS_CHECK_20261203.md`
(worktree `20261203-074908-s76r_ready06`); (3) s77d's three-run merge
`RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` and its READY note (worktree `20261203-080834-s77d_runbook06merge`), the base
of this file. Every borrowed block was re-checked against the code at `aa29a31` in this session; corrections are noted
where they appear and listed in `READY_RUNBOOK06_SINGLE_20261203.md` beside this file.

**PREPARED, NOT LAUNCHED.** Nothing here has been run. No run tree, staging folder or launcher exists
(`ls -d ~/run06*` 2026-12-03, this session: none). No GPU, ssh, ping or network call was used to write it. Nothing was
written in `~/distributed_prng_analysis`, any `~/skipsw_run_*` tree, `/dev/shm/prng` or `~/miner_staging`.

Owner's words (`logs/e2e_session/OWNER_RULING_step06_three_runs_20261203.txt`, main tree, git-ignored, read this
session, verbatim):
- 08:05: "Why not run all three starting with run I? It's a known and a lightly loaded test. Would we need to reset
  anything if we ran it concurrently?"
- 08:07: "Yes , I meant running one after the other not at the same time."
- The same file: "NOT given: a go to launch any run; a survivor-volume cap one-off for any run; rulings on
  --step2-apply, the Step 2 trial count or netconsole. Every launch is the owner's own act."

**Every launch is the owner's own act** (CLAUDE.md section 1 rule 3). **Every GPU use is marked `[GPU]`; tell the owner
before it.** Each run is **one frozen pass**. It is **not a measurement of the learning loop**. It makes **no hit-rate
claim** and gives **no verdict on TFM**. Rig power today: the owner said in chat on 2026-12-03, after his 08:07 ruling, "Fyi all rigs are powered down. When I decide to start the rest I will power the GPU PSU on and advise." (recorded in logs/e2e_session/OWNER_RULING_step06_three_runs_20261203.txt). rig-6600b was also switched off at its outlet on 2026-12-01 22:00 (ruling file of that date).

---

## 1. What this is, and what it is not

- Three test passes, Steps 0 to 6, under WATCHER, on real data, each in its own fresh run tree, one after the other.
  Each checks that the steps run in order and hand their files over.
- **Each is one frozen pass:** one window set, searched once, trained once. **None is a measurement of the learning
  loop** (CLAUDE.md, "The learning loop").
- **No hit-rate claim.** Step 6 writes one pool for the draw after the dataset ends. It cannot be graded on back
  draws. A back-draw grade is a separate later step: it re-creates per-draw pools with the walk-forward driver and
  grades them with the landed grader in DEVELOPMENT mode (`scripts/diagnostics/e2e_walk_forward.py` header: "NON-
  CERTIFYING. Every number it writes is DEVELOPMENT evidence"; `scripts/diagnostics/e2e_grader.py` header). The range
  is a declaration, made before results are seen (grader rule R9, `scripts/diagnostics/e2e_grader.py:53`). It is
  DEVELOPMENT evidence, never a counted grade; it has its own declaration and owner go, in its own short block file.
  It is not part of this runbook.
- **No verdict on TFM** (CLAUDE.md, "The yardstick").
- Temporary. It lives in `docs/drafts`. It changes no code, manifest, config file or repo default. Every value it sets
  is a run parameter inside a run tree.

---

## 2. Where the sources disagree, settled against the code at `aa29a31`

| # | Point | s75d's runbook | s76r's report | Which is right | Evidence (read this session) |
|---|---|---|---|---|---|
| D1 | Halt command without `PYTHONPATH=.` | Section 10: `cd $T && python3 agents/watcher_agent.py --halt ...` | Row 10: fails at import | **s76r.** `agents/watcher_agent.py:75` imports `agents.full_agent_context`; the only `sys.path` insert is at `:2404`, after it. Run as a script, Python puts `agents/` on the path, not the tree root. This runbook uses `PYTHONPATH=.` on every WATCHER command | `agents/watcher_agent.py:75`, `:2404` |
| D2 | Which steps run the P0.5 fleet digest check | P08: "Steps 0, 4, 5 and 6" (its own section 4.1 table says "Step 0, 1, 4, 5, 6") | Row 2: Steps 0, 1, 4, 5, 6 | **s76r.** The keys are `lottery_file`, `lottery_data`, `lottery_history` (`agents/watcher_agent.py:501`); the check runs for the keys present in a step's final params (`:2278`). Manifest parse this session: the dataset keys sit in `default_params` only for `trse.json` (Step 0, `lottery_data`), `window_optimizer.json` (Step 1, `lottery_file`), `ml_meta.json` (Step 4, `lottery_data`), `reinforcement.json` (Step 5, `lottery_data`), `prediction.json` (Step 6, `lottery_history`). So the rigs must answer at Steps 0, 1, 4, 5, 6 | `agents/watcher_agent.py:501`, `:2278`; `agent_manifests/*.json` |
| D3 | B19 | s75d's table 2.2 has a B19 row "from the old runbook" | Row 13: B19 is not defined; it means B-2 | **s76r.** The 2026-12-01 runbook names B19 once (`:158`, "see B19") and never defines it (R12). This runbook says **B-2** (`TODO_CONSOLIDATED.md:63`) | R12 |
| D4 | Netconsole TODO line | `TODO_CONSOLIDATED.md:168` | Row 24: `:153` "per runbook" | **s75d.** `:168` is the "Re-arm netconsole ... confirm three NCPROOF lines before any run" row (re-checked at `aa29a31` this session); `:153` is a skip-output item | `docs/TODO_CONSOLIDATED.md:153`, `:168` |
| D5 | Label of the stale-chunk row | s75d does not have it | Row 4: **NEW** (R8: "no record found") | **Neither in full.** The mechanism is recorded by Beta, `X-ITEM4-STEP2_R1_BETA_REVIEW.md` Q2, and fixed for the on arm only. The off-arm remainder is not tracked in any TODO row (R7). Section 3 | R7 |
| D6 | `/dev/shm/prng` present before a run | P04: "WARNING: ... another Step 2/3 run?" | Rows 25, section 2: stale copy is not used | **Both, read together.** A leftover folder from the run before is re-verified by sha256 and replaced (`ramdisk_preload.sh:196-210`). It is unsafe only while another Step 2 or 3 runs (B-2). Between runs it will be present; P04 says so | `ramdisk_preload.sh:20-22`, `:92-119`, `:196-210` |
| D7 | Where Step 6's code default `intersection` sits | `prediction_generator.py:208` | `:140` | **Both.** `:140` is the dataclass default; `:208` the config loader's default. No conflict | `prediction_generator.py:140`, `:208` |
| D8 | Cap file "last change `f916532`" | s75d table 2.2, B5 | — | **s75d's line is wrong.** `git log -- config_manifests/survivor_volume.cap` (this session): two commits — `35f5503` (added, cap 25,000) and `7c725c8` (25,000 → 50,000, owner decision 2026-11-19). Last change is `7c725c8` | `git log`, this session |
| D9 | Step 5 diff "two hunks, hash only" | s75d table 2.2, B12 | — | **Count wrong, substance right.** `git diff 32335aa aa29a31 -- meta_prediction_optimizer_anti_overfit.py` (this session): 3 hunks, 17 insertions / 3 deletions, all hash-policy lines (B4/W5 on `--lottery-data`: the `_read_json_bytes` helper and its two call sites). Step 5 changed in nothing else | `git diff`, this session |

No other point in s76r's report contradicts s75d's runbook. s76r rows s75d already covers: 1 (OC-6), 7 (OC-7), 8,
11 (P18 dropped), 12, 14, 20, 21, 24-30.

---

## 3. s76r row 4 against the code: **CONFIRMED** (by reading; not run on a rig) — **fixed in code, landed before run 1** (below)

s76r row 4: in off mode a failed chunk copy to a CT leaves that CT scoring whatever `chunk_NNNN.json` it already
holds, and nothing in the log shows it. Checked at `aa29a31`:

1. **Copy failure is swallowed.** Off mode runs
   `scp -q scoring_chunks/*.json ${REMOTE_USER}@${NODE}:${REMOTE_BASE}/scoring_chunks/ 2>/dev/null || true`
   (`run_step3_full_scoring.sh:444`). Then it prints `✓ Chunks distributed to $NODE` whatever happened (`:447`). The
   `mkdir` before it is also `|| true` (`:416`). The on arm stops the node instead (`:421-442`).
2. **The node still gets jobs.** In off mode only the ramdisk-verified filter applies (`:406-408`). The chunk copy does
   not remove a node from dispatch.
3. **Names repeat.** Chunk files are `chunk_{i:04d}.json` from 0 (`generate_step3_scoring_jobs.py:232`). Remote jobs
   name `${REMOTE_BASE}/scoring_chunks/chunk_NNNN.json` on the CT (`:239`, `:246`), with
   `REMOTE_BASE=/home/michael/distributed_prng_analysis` (`run_step3_full_scoring.sh:196`).
4. **No byte check in off mode.** The worker checks chunk bytes only when a delivery arg is given
   (`full_scoring_worker.py:638-650`); off jobs carry none (`generate_step3_scoring_jobs.py:262-265`). Otherwise it
   reads the path (`full_scoring_worker.py:705-712`).
5. **The coordinator checks shape only.** `_check_output` refuses a missing, empty or non-JSON output, or an empty
   list (`scripts_coordinator.py:1230-1272`). It does not compare seeds or row counts.
6. **The aggregator does not count.** It globs `chunk_*.json` in the run folder and appends every row with a `seed`
   (`run_step3_full_scoring.sh:666-680`). Phase 6 checks keys and `>= 46` features (`:796-806`), not the row count or
   the seeds against the NPZ.

**Limits.** A stale file is only scored if one already sits at that name on the CT. If none is there the worker fails,
the job is retried on localhost against `$T/scoring_chunks/` (blocker 1, B16 closed), and the result is correct. An
older file with an index at or above this run's chunk count is never named by a job. A partial `scp` can leave some
new and some old files. **Between runs this matters directly:** run 1 leaves its chunks on every CT it used, and run 2
and run 3 reuse the names — but with the fix above a stale copy of the same name is refused by the worker's byte
check and the copy failure itself drops the node, so the reuse is no longer a way to score a stale chunk.

**Fixed in code, landed before run 1** (owner ruling 2026-12-03 11:29: "have the stale-chunk fix in before run 1 as well"). All three runs then use the same code. The off arm now carries
the on arm's three guards (item 4b) plus the error-row refusal:

1. **A failed chunk copy drops the node (off).** The off copy keeps its error text; one WARNING names the node and
   the error; dispatch and pull exclude it (`run_step3_full_scoring.sh:453-457`, `:468-503`, `:519`, `:552`).
2. **Every off job carries `--chunk-sha256`** (its chunk bytes, no pin). The worker verifies the bytes it reads and
   refuses other bytes with the named error `off-mode chunk refused (--chunk-sha256)` before any GPU work; the
   existing retry-on-localhost path re-runs the job on the fresh local bytes (`generate_step3_scoring_jobs.py:451-460`;
   `full_scoring_worker.py:652-669`).
3. **The off aggregate refuses wrong rows.** Phase 5 (off) compares the scored rows' sorted seeds with the NPZ's
   (row count and seed set) and refuses with a named message before `survivors_with_scores.json` is written; an
   unreadable NPZ is a refusal, not a pass. The on arm's `check_aggregate` already covers on
   (`run_step3_full_scoring.sh:767-788`).
4. **The merge refuses any scored row (a row with a seed) that carries an error key** (s83b; owner rulings 2026-12-03 12:04/12:07, strict, no tolerance). The
   worker writes `{'seed', 'score': 0.0, 'features': {}, 'error': ...}` when scoring one survivor fails
   (`full_scoring_worker.py:528`); the merge now refuses such a row on either arm with `STEP3 MERGE REFUSED: N error
   row(s)`, the count per chunk file and the first error text, and `survivors_with_scores.json` is not written
   (`run_step3_full_scoring.sh:709` on). A worker that produced such a row removes its output file and exits 1, so the coordinator retries the chunk (`full_scoring_worker.py:836-858`). On both arms a row seed that is not an integer is refused, never coerced (`run_step3_full_scoring.sh:755-764`), and an earlier `survivors_with_scores.json` is removed at the start of Phase 5, so a refused merge leaves none (`:614-619`). (Under on, `check_aggregate` alone would pass a stamped error row — the
   worker stamps every row, error rows included, `full_scoring_worker.py:810-819` — so this merge check is the
   guard that refuses it there.)

The fix is coordinator-path code. Beta reviewed it before commit: no LIVE objection (`docs/exchange/from_beta/X-STEP3-STALE-CHUNK_R1_BETA_REVIEW.md`). Its tests:
`tests/test_s81b_stale_chunk_off.py` (29/29 gates, 19/19 mutants killed) and the adopted
independent reproducer `tests/test_step3_stale_chunk_repro.py` (15/15 gates; A1/A4/A5 re-scoped to the end result,
each with a one-line why).

**What this runbook still does about it (checks, not code):**
- P01b (the lead, owner's 12:22 ruling; ssh): deploy the landed worker files to the CTs, then P02b's hash
  comparison as the pass test. A CT still holding the OLD `full_scoring_worker.py` refuses every job that carries `--chunk-sha256` (exit 1), and each job is then retried on localhost, one at a time. The result is still correct, but the retry removes the failed result from the manifest, so no log line names the CT (a to-do row, after the run), and the CT scores nothing.
- P02b: the CT file hashes equal the landed commit's (now includes `utils/step2_config.py`, which a CT job imports
  on both arms, `full_scoring_worker.py:628-822`).
- P02c (owner, ssh): list and hash `scoring_chunks/` on each CT before the run.
- P15b: after Step 3, scored rows must equal NPZ rows **and the scored seed set must equal the NPZ seed set**.
- P15c (owner, ssh): after Step 3, the first N `chunk_*.json` on each CT hash equal to `$T/scoring_chunks/`.

---

## 4. Status of every old blocker and U-point at `aa29a31`

### 4.1 The TODO row's blockers (`docs/TODO_CONSOLIDATED.md:62`)

| # | Blocker | Status at `aa29a31` | Where |
|---|---|---|---|
| 1 | Step 3 from a run tree reads the main tree's `scoring_chunks/`; its aggregator looks in the run tree (B16) | **CLOSED** (`2b71e40`) | `scripts_coordinator.py:497-503` (`auto` = `launch` unless `--preserve-paths`), `:552` (localhost tree = launch tree), `:577-598` (job paths under the configured tree mapped to the launch tree); `run_step3_full_scoring.sh:278` (chunks in the run tree), `:511`, `:552-580` (Phase 5 uses Phase 4's run folder) |
| 2 | Steps 2-3 use the bare-metal addresses while WATCHER and Step 1 use Proxmox (O-6) | **CLOSED** (`2b71e40` shells, `71fc169` WATCHER) | `agents/watcher_agent.py:3099-3139` (`_hand_down_rig_profile`), `:3157-3158` (Steps 2 and 3 only); `step23_endpoints.py:80-164`; `run_scorer_meta_optimizer.sh:110-121`, `:250-260`; `run_step3_full_scoring.sh:116-127`, `:185-191`, `:407`; `ramdisk_preload.sh:33-68` |
| 3 | Step 6's default `survivor_source` raises on miner-path Step 1 output | **OPEN in code; handled by params** (OC-6) | Manifest default `null` (`agent_manifests/prediction.json:189-190`); code default `intersection` (`prediction_generator.py:140` dataclass, `:208` loader); flags `--survivor-source`, `--survivors-scored` (`:1553-1562`). This runbook carries both keys (P09) |

### 4.2 The readiness report's B1-B15 and the 2026-12-01 runbook's B16-B19 (renamed)

| # | Old text, short | Status at `aa29a31` | Where / why |
|---|---|---|---|
| B1 | Launches are the owner's | **Standing rule** | CLAUDE.md section 1 rule 3 |
| B2 | Fleet up; Steps 2-3 addresses | Addresses: **CLOSED** (blocker 2). Power and boot: **OPEN**, not checked (no ssh). rig-6600b was powered down 2026-12-01 22:00 (`OWNER_RULING_rig6600_amdgpu_loadfile_20261201.txt`). Netconsole: **OPEN** (`TODO_CONSOLIDATED.md:168`). The P0.5 fleet digest check runs at Steps 0, 1, 4, 5, 6 (D2) | P02, P03 |
| B3 | No open Step 1 search in the main tree | **Handled by P11** (the run opens its own search in the run tree). Not a code fault | `agents/watcher_agent.py:2441`, `:2446-2455` (clean stops) |
| B4 | Which Step 1 configuration gives rows | **Owner choice** OC-1 | Run I gave 12,155 rows (NPZ row count, this session) |
| B5 | Survivor-volume gate | **OPEN for this run** (OC-7) | `config_manifests/survivor_volume.cap` unchanged since `7c725c8` (2026-11-19; `git log`, this session) |
| B6 | Run 4 / Brief I acceptance | **Not a blocker** (unchanged) | readiness report |
| B7 | The run I launcher with Step 0 in front | **Works by reading** (verify report B7). Dry check re-run this session: the edits give valid bash, `diff` counts 6 (S1-S3) and 8 (S1-S4) | `~/skipsw_launch_i.sh:510`, `:521` |
| B8 | Step 2 through WATCHER never run on current survivors | **OPEN, verify on the run.** New since the 2026-12-01 runbook: W-2 refuses a trial scored on other survivor bytes (exit 4) | `run_scorer_meta_optimizer.sh:349-363`, `:395-405` |
| B9 | `--step2-apply` | **Owner choice** OC-2 (off) | |
| B10 | Step 3 on the fleet never run through the script | **OPEN, verify on the run.** Floor `< 46` features | `run_step3_full_scoring.sh:804` |
| B11 | Step 4 output reaches Step 6 | **Hand-over by reading** (verify report B11). Step 6 now also records the hash of the config files it parsed (B6 of the hash policy) | `prediction_generator.py:148-175`, `:1152-1164` |
| B12 | Step 5 refusals on the defaults | **Do not fire, by reading** (verify report B12). Step 5 changed only in hash lines since `32335aa` | `git diff 32335aa aa29a31 -- meta_prediction_optimizer_anti_overfit.py` (3 hunks, hash only; this session) |
| B13 | Step 6 seal and grading | **Unsealed by default** (seal keys `null`). With OC-6 Step 6 writes a pool by reading; not run end to end | verify report B13 |
| B14 | LLM or `--no-llm` | **No effect on decisions** (OC-3) | verify report B14; `docs/CHAPTER_12_AUDIT.md:26-30` |
| B15 | Known red tests | **Not a launch blocker.** New recorded reds P1-P6 on `71fc169` | `TODO_CONSOLIDATED.md:72` |
| B16 | Step 3 main-tree coupling | **CLOSED** | blocker 1 above |
| B17 | Step 2 localhost trials in the main tree | **CLOSED** (`2b71e40`): localhost trials run in the run tree and write `scorer_trial_results/<study>/` there; collection reads that folder | `run_scorer_meta_optimizer.sh:219-231`, `:279`, `:334-338` |
| B18 | Steps 2-3 remote jobs to down bare-metal IPs, all retried on VM101 | **CLOSED** by O-6: under Proxmox the CTs are addressed. Retry on localhost still exists for failed jobs | `scripts_coordinator.py:964-970`, `:1304-1308` |
| B19 | `/dev/shm/prng` shared by every tree; "loaded" by file name | **B19 is never defined in the 2026-12-01 runbook (`:158` only). It reads B-2.** "Loaded" by name: **CLOSED** (copies compared by sha256, `ramdisk_preload.sh:92-119`, `:196-210`). Shared folder race (B-2): **OPEN**, fix after this run (`TODO_CONSOLIDATED.md:63`). So: one Step 2 or 3 run per host at a time (P05) | |

### 4.3 The 2026-12-01 runbook's U-points (U-1..U-22)

| # | Point | Status at `aa29a31` |
|---|---|---|
| U-1 | Rig power and boot state today | **OPEN** (P02, owner) |
| U-2 | Step 0 runs, finishes in 1 min, passes P0.5, proceeds | **OPEN**, run-time. Timeout still `{0: 1, 1: 0, 5: 360}` (`agents/watcher_agent.py:4242`). TRSE measured 3.76 s / 4.07 s (verify report, dry check D5) |
| U-3 | Step 1 binds 5700 inside the raised wait | **OPEN**, run-time. Estimate 13-15 s against 120 s (verify report B7) |
| U-4 | Step 1 on new code with these pins | **OPEN**, run-time. 33 commits `95fa8fa..aa29a31` (`git log`, this session); the 10 rig-governed files are unchanged (empty `git diff --stat`, this session). New in Step 1: the dataset hash precheck (`window_optimizer.py:748`, called at `:966`) |
| U-5 | Fresh `trse_context.json` and the pinned trial | **OPEN** (P13 window check) |
| U-6 | Volume-gate verdict | **OPEN** (P10) |
| U-7 | Survivor count (could be 0) | **OPEN** (P13) |
| U-8 | Step 2 duration against the 120-minute step timeout | **OPEN.** Now with the CTs in use, not VM101 alone; duration not measured (`agents/watcher_agent.py:362`) |
| U-9 | Remote jobs to down bare-metal IPs fail fast | **No longer applies** (O-6 closed). Replaced by U-24 |
| U-10 | B16: does Step 3 score the main tree's chunks | **MOOT for localhost** (B16 closed; the old CPU check P18 no longer applies: job files still name `/home/michael/distributed_prng_analysis/...` by design, `run_step3_full_scoring.sh:196`, and the coordinator maps them at dispatch, `scripts_coordinator.py:577-598`). Remote stale chunks are a separate open point, U-32 (section 3, now fixed in code) |
| U-11 | WATCHER preflight ramdisk auto-remediation | **OPEN** (`preflight_check.py:274` — only Step 3 is checked; remediation calls `bash ramdisk_preload.sh 3`, `:603-612`) |
| U-12 | `survivors_with_scores.json` shape | **Settled by reading, compatible:** Step 3 writes a list of dicts (`run_step3_full_scoring.sh:700-713`); Step 6 reads a list or `{"survivors": [...]}` (`prediction_generator.py:1277-1278`) |
| U-13 | `--no-llm` decision per step | **Settled by reading** (B14): file-based for Steps 1-6; Step 0 always proceeds |
| U-14 | OC-2 on through WATCHER | **OPEN**, unchanged |
| U-15 | Steps 2-6 skipped as fresh | **OPEN**, check on the run. In a fresh tree the outputs are missing or older than Step 1's files (freshness check `agents/watcher_agent.py:971-1003`) |
| U-16 | Walk-forward `--sieve-window-end-index` | **OPEN**, separate later step |
| U-17 | Step 6 with run I's count-only stubs | **Handled by OC-6**: with `scored`, Step 6 does not read the forward/reverse files (`prediction_generator.py:1688-1700`). Not run end to end |
| U-18 | The single 0-6 launch | **Now the primary form** (section 6.5). Mechanism by reading; not run |
| U-19 | Netconsole sender state | **OPEN** (P03) |
| U-20 | Rig GPU fault leads L-6, L-7 | **OPEN** (`docs/LEADS.md` L-6, L-7). rig-6600 gets the amdgpu load file at its next boot (owner ruling 2026-12-01 22:01) |
| U-21 | Step 5 run time: up to 3 health-retry runs, each up to 360 min (`agents/watcher_agent.py:3470-3520`; `watcher_policies.json:134`) | **OPEN** |
| U-22 | Steps 4 and 6 under WATCHER on real data | **OPEN** |

### 4.4 U-points added by s75d's runbook (U-23..U-31)

| # | Point | Settled by |
|---|---|---|
| U-23 | A real WATCHER Step 1 launch with the dataset precheck; and Step 6 on the OpenCL backend. Beta R2: "UNAVAILABLE" | P13, P16 |
| U-24 | How long the preload's `ssh` (no `ConnectTimeout`) waits on a CT that dies after preflight | P15 log times |
| U-25 | Which `full_scoring_worker.py`, `distributed_worker.py` and helpers the CTs hold; whether old copies run today's off-mode jobs | P01b (lead deploy, owner's 12:22 ruling) + P02b (owner), then P15 |
| U-26 | Whether LightGBM in Step 5 or 6 opens an OpenCL context on VM101's card (`TODO_CONSOLIDATED.md:70`) | `nvidia-smi` during Step 6 (owner) |
| U-27 | Whether all 25 workers (24 rig + VM101 gpu0) exit after Step 1 (by reading they do: the coordinator sends every worker a shutdown frame at the end of `serve_trial`, `miner/range_miner_coordinator.py:9443`, `:10706-10710`, and the worker exits on it, `miner/range_miner_worker.py:2882-2891`) before Step 2's jobs reach the same cards | P14 |
| U-28 | Step 2 and Step 3 durations on the verified CTs against the 120-minute step timeout | P15 log times |
| U-29 | Step 5's compare-models winner copy keeps the checkpoint and its `step5_identity` digest matched under WATCHER (by reading it copies them together) | P16: no `STEP 6 REFUSED` |
| U-30 | Step 6 through the scored route under WATCHER end to end (verify report B13: "STILL UNVERIFIED") | P16 |
| U-31 | Whether a WATCHER rerun of Step 2 or 3 in the same tree after a stop is safe (leftover per-study folder, `/dev/shm/prng`) | Not part of this run; do not rerun without the owner |

### 4.5 U-points added by this runbook (U-32..U-42)

| # | Point | Settled by |
|---|---|---|
| U-32 | A CT in off mode scored a stale chunk after a silent `scp` failure (section 3; mechanism CONFIRMED by reading; **fixed in code, landed before run 1**) | The section 3 code (P01b deploy); P15b, P15c stay as checks |
| U-33 | Whether the launcher's `[r]ange_miner_worker` pattern also matches a running agent's argv | Measured 2026-12-03 for an api-agent with the default rules: `[r]ange_miner_worker` does not match. An agent run with other `--disallowedTools` may differ; P05 line 2 shows it |
| U-34 | Miner workers serving a second trial (section 9.2) | Read 2026-12-03 (agent s86r, `U34_MINER_SECOND_TRIAL_20261203.md`): no. The workers exit after each trial and nothing relaunches them. Not tested by a run. Runs 1 and 2 use one trial. Run 3 as a multi-trial search needs new launch code |
| U-35..U-39 | Run 3 unknowns (section 9.2) | Run 3 or reading |
| U-40 | Whether the gate's projection tracks the full count at thresholds other than 0.30/0.30 | The run-2 P13 `stripes` line against its P10 record |
| U-41 | Whether a 1/12 step in the hybrid match rate makes close thresholds equal (section 8.2) | Two close probes |
| U-42 | Whether `survivor_scorer.py` on a CT picks CUDA (ROCm torch) or CPU (`survivor_scorer.py:203`) | Step 2-3 job logs on the CTs (owner) |

---

## 5. Paths, per run

Each run gets its own names. Set `R` and `D` once per run.

```bash
R=r1; D=20261203                          # run 2: R=r2, run 3: R=r3; D = that run's date
MAIN=/home/michael/distributed_prng_analysis
COMMIT=$(git -C $MAIN rev-parse HEAD); echo "$COMMIT"     # this runbook was read at aa29a31
export T=/home/michael/run06${R}_${D}           # run tree (new)
export S=/home/michael/run06${R}_staging_${D}   # staging (new, empty; never ~/miner_staging)
L=/home/michael/run06${R}_launch_${D}.sh        # launcher copy (new)
RI=/home/michael/skipsw_run_i                   # run I tree, READ ONLY
LI=/home/michael/skipsw_launch_i.sh             # run I launcher, READ ONLY
SEARCH_START=2147483648; SEARCH_END=2415919104  # run I's range (RUNBOOK_RUN_I_20261123.md:20-22)
RSHA=ffb9ffa029c401ce5d80896a4447fcd104e205c8e16a5bbe0a3b26de222bf05d
CTS="192.168.3.122 192.168.3.156 192.168.3.164"
```
`$T` and `$S` are exported: the P10 and P11 heredocs read them from the environment. The search range and the residue
digest are run I's (`docs/drafts/anchor_v1/RUNBOOK_RUN_I_20261123.md:20-22`, `:150`; the digest was also read from run
I's ledger this session, P13). If `$COMMIT` is not `aa29a31`, read `git log --oneline aa29a31..$COMMIT` first.
A later commit can change these facts.

---

## 6. The common blocks (every run)

**Shell.** Run every block from section 5 on in one terminal. If you open a new one, first run the "Re-enter" block.

**Re-enter:**
```bash
source ~/venvs/torch/bin/activate; R=r1; D="<date of the run>"; MAIN=/home/michael/distributed_prng_analysis; export T=/home/michael/run06${R}_${D} S=/home/michael/run06${R}_staging_${D}; L=/home/michael/run06${R}_launch_${D}.sh; CTS="192.168.3.122 192.168.3.156 192.168.3.164"; cd "$T" && W=$(sed -n 's/.*watcher pid=[0-9]* -> //p' logs/stage4/launcher.out); echo "T=$T W=$W"
```
R and D are the values the owner types for this run (R=r1 is an example; run 2: R=r2, run 3: R=r3; D = that run's date).
Re-enter is for the checks after the launch (6.6 on). Before P12, run the section 5 names block again instead: Re-enter does not set `COMMIT`, `LI`, `RSHA` or the search range.

### 6.1 Preconditions (read-only; lines with ssh or ping are the owner's)

**P02: fleet power, boot, cards (owner: network)**
```bash
python3 -c "import json;print('rig profile default:', json.load(open('$MAIN/rig_profiles_config.json'))['default_profile'])"   # proxmox
for ip in 192.168.3.121 192.168.3.155 192.168.3.163; do ping -c1 -W1 $ip >/dev/null && echo "$ip host up" || echo "$ip host DOWN: STOP"; done
for ip in $CTS; do
  ssh -n -o BatchMode=yes -o ConnectTimeout=5 michael@$ip 'hostname; pgrep -af "[r]ange_miner_worker|[p]wc_worker_service|[s]ieve_gpu_worker|[d]istributed_worker|[f]ull_scoring_worker|[s]corer_trial_worker" || echo "  no workers"; echo "  renderD: $(ls /dev/dri | grep -c renderD)"; ls /dev/shm/prng 2>/dev/null || echo "  no /dev/shm/prng"'
done   # rrig6600 / rrig6600b / rrig6600c; no workers; renderD 8 each
```
All three rigs are powered down today (owner chat 2026-12-03, recorded in
`OWNER_RULING_step06_three_runs_20261203.txt`). rig-6600b was additionally switched off at its outlet on 2026-12-01
22:00 (`OWNER_RULING_rig6600_amdgpu_loadfile_20261201.txt`), so on top of the power-on it needs its outlet and power
button. After power-on, a rig has booted Ubuntu by default (`RIG_POWER_CONTROL_TUYA_REFERENCE.md:74`, `boot-proxmox`).
The bare-metal installs were wiped on 2026-11-28, so what boots now is for the owner to confirm. Pass only if
`.121/.155/.163` answer as Proxmox hosts and `.122/.156/.164` as CTs. Under Proxmox, WATCHER, Step 1 and Steps 2-3 all
use the CT addresses (the next subsection).

**P01b: deploy the landed worker files to the three CTs (the lead, by the owner's 12:22 ruling; ssh)**
```bash
# run on VM101. The owner's 12:22 ruling: "Before we run you post the code OR update the rigs(once they are up)."
# So: after the owner says the rigs are up (P02 passed), the lead deploys the landed commit's CT files, then P02b.
# Method: the recorded rig deploy procedure -- git archive export of the landed commit, mkdir -p before scp,
# scp -p, absolute paths, verify on the target by sha256 (docs/RUN4_LAUNCH_CHECKLIST.md:160-197; CLAUDE.md §2).
test -z "$(cd $MAIN && git status --porcelain)" || { echo "MAIN TREE NOT CLEAN — stop"; false; }
H=$(cd $MAIN && git rev-parse --short HEAD); EXP=/home/michael/run06_deploy_${H}
mkdir -p "$EXP"
(cd $MAIN && git archive HEAD distributed_worker.py full_scoring_worker.py scorer_trial_worker.py \
  survivor_scorer.py reinforcement_engine.py holdout_quality.py models/global_state_tracker.py \
  utils/survivor_loader.py utils/step2_config.py) | tar -x -C "$EXP"
(cd $EXP && sha256sum distributed_worker.py full_scoring_worker.py scorer_trial_worker.py \
  survivor_scorer.py reinforcement_engine.py holdout_quality.py models/global_state_tracker.py \
  utils/survivor_loader.py utils/step2_config.py)   # the run-commit digests to compare against
for ip in $CTS; do
  echo "== $ip"
  ssh -n -o BatchMode=yes -o ConnectTimeout=5 michael@$ip \
    "mkdir -p /home/michael/distributed_prng_analysis/models /home/michael/distributed_prng_analysis/utils"
  for f in distributed_worker.py full_scoring_worker.py scorer_trial_worker.py \
           survivor_scorer.py reinforcement_engine.py holdout_quality.py; do
    scp -p "$EXP/$f" "michael@$ip:/home/michael/distributed_prng_analysis/"
  done
  scp -p "$EXP/models/global_state_tracker.py" "michael@$ip:/home/michael/distributed_prng_analysis/models/"
  scp -p "$EXP/utils/survivor_loader.py" "$EXP/utils/step2_config.py" \
      "michael@$ip:/home/michael/distributed_prng_analysis/utils/"
  ssh -n -o BatchMode=yes -o ConnectTimeout=5 michael@$ip \
    "rm -rf /home/michael/distributed_prng_analysis/utils/__pycache__"
done
```
Why: Step 3 pushes no code; its jobs run `full_scoring_worker.py` in the CT's own tree. The landed fix (section 3)
changes that file and adds `utils/step2_config.py` to the files a CT job imports (the worker imports it on both arms,
`full_scoring_worker.py:628-822`), so the nine files above are deployed from the landed commit in the main tree only —
never from a worktree or a run tree. A CT still holding the old worker refuses every job that carries `--chunk-sha256` (exit 1), and each job is then retried on localhost, one at a time. The result is still correct, but the retry removes the failed result from the manifest, so no log line names the CT (a to-do row, after the run), and the CT scores nothing.
**Pass test: run P02b (next block) — every CT sha256 line equals the run-commit line.**

**P02b: Step 2-3 code on each CT (s76r row 3; owner: ssh; the P01b pass test)**
```bash
F="distributed_worker.py full_scoring_worker.py scorer_trial_worker.py survivor_scorer.py reinforcement_engine.py holdout_quality.py models/global_state_tracker.py utils/survivor_loader.py utils/step2_config.py"
for ip in $CTS; do echo "== $ip"; ssh -n -o BatchMode=yes -o ConnectTimeout=5 michael@$ip \
  "cd ~/distributed_prng_analysis && sha256sum $F 2>&1 | cut -c1-16,65-; ls -l ~/rocm_env/bin/python"; done
(cd $MAIN && echo "== run commit" && sha256sum $F | cut -c1-16,65-)
```
Why: Step 2 pushes only `survivor_scorer.py`, `reinforcement_engine.py`, `scorer_trial_worker.py` and ignores a failed
push (`run_scorer_meta_optimizer.sh:255-266`). Step 3 pushes no code; its jobs run `full_scoring_worker.py` in the CT's
own tree (`run_step3_full_scoring.sh:196`; `distributed_config.json` `script_path`, `python_env`). A CT with an old
`scorer_trial_worker.py` writes no per-study result; the job fails and reruns on VM101 (`READY_B17_20261202.md` §4,
per s76r). A difference is a fact to tell the owner. The deploy is the lead's act, by the owner's 12:22 ruling (P01b);
before the fix landed, this runbook decided no redeploy (U-25).

**Steps 2-3 under the Proxmox boot (how the addresses resolve; by reading)**

1. **Profile and set.** WATCHER freezes its execution set at the first step it runs (Step 0), from Step 1's declared
   params. The profile is the map default, `proxmox` (`rig_profiles_config.json` `default_profile`;
   `step23_endpoints.py:14-22`). For Steps 2 and 3 only, WATCHER puts `TFM_RIG_PROFILE=proxmox` and
   `TFM_RIG_SET_ID=<frozen set id>` in the child's environment (`agents/watcher_agent.py:3099-3139`, `:3157-3158`).
   Log line: `[s42a O-6] Step 2 child: TFM_RIG_PROFILE=proxmox TFM_RIG_SET_ID=... (frozen set ...)`.
2. **Addresses.** The shells, the preload and the coordinator resolve the set through `step23_endpoints.py` and use
   the CT endpoints `.122/.156/.164`; `distributed_config.json` is read only and not rewritten
   (`step23_endpoints.py:40-41`). A set that resolves to a different id (the map or `distributed_config.json` edited
   after the freeze) is refused, rc 2, message "...differs from the set WATCHER froze and handed down..."
   (`step23_endpoints.py:108-124`). So do not edit `rig_profiles_config.json` or `distributed_config.json` in `$T`
   during the run. A change landed on `main` does not reach `$T` (a detached worktree).
3. **Ramdisk.** Step 2 copies the NPZ and the train and holdout histories to `/dev/shm/prng/step2` on VM101 and each
   CT; Step 3 copies those plus `optimal_scorer_config.json` to `/dev/shm/prng/step3`
   (`run_scorer_meta_optimizer.sh:129-132`; `run_step3_full_scoring.sh:134-138`). Each node's copies are compared by
   sha256 (`ramdisk_preload.sh:92-119`, `:196-210`).
4. **Verified-node list.** Only nodes whose copies verified in this run get code push, chunk push, jobs, pulls and
   collection (`run_scorer_meta_optimizer.sh:260`, `:276-279`, `:334-338`; `run_step3_full_scoring.sh:407`,
   `:494-500`; `scripts_coordinator.py:555-576`). A node neither verified nor down is named in a WARNING and gets
   nothing (`ramdisk_preload.sh:149-164`).
5. **Chunk copies (Step 3).** Chunks are written to `$T/scoring_chunks/` (`run_step3_full_scoring.sh:278`), copied to
   each verified CT's `/home/michael/distributed_prng_analysis/scoring_chunks/` (`:414-448`), run there, and pulled back
   into `$T/full_scoring_results/<run>/` (`:509-524`). Localhost jobs run in `$T` (blocker 1).
6. **Step 2 code push and results.** Three files are copied from `$T` into each verified CT's tree
   (`run_scorer_meta_optimizer.sh:263-264`): a write on the rigs, as before. Localhost trials run in `$T`
   (`:279`); every node writes `scorer_trial_results/<study>/` in its own tree (`:219-231`).
7. **One run per host.** `/dev/shm/prng/stepN` is shared by every tree on a host. Two Step 2 or 3 runs at once race it
   (B-2, OPEN, fix after this run, `docs/TODO_CONSOLIDATED.md:63`). P04 and P05 check nothing else runs.

**If a rig is down:**

| When | What happens | Where |
|---|---|---|
| Before a step starts | WATCHER's preflight probes every node of the frozen set by ssh. `ssh`, `unreachable`, `connection refused`, `connection timed out` are HARD: the step is blocked and WATCHER escalates (halt file). Step 0 is `skip_on_fail`, so a rig down at Step 0 stops the run at Step 1 | `agents/watcher_agent.py:460-479`, `:2112-2130` |
| In the preload (after preflight passed) | A CT that fails headroom, `.ready` removal, copy or verify goes to the down list with `WARNING: ... no jobs go to <node>`; the step goes on with the others. If no node verifies, or localhost does not, the preload returns 1 and the step stops | `ramdisk_preload.sh:111-119`, `:222-251`, `:257-264` |
| During jobs | A failed job is retried once on localhost. All retries pass: the step goes on, on fewer GPUs. One fails: exit 1, WATCHER escalates | `scripts_coordinator.py:964-970`, `:1304-1308` |
| Step 2 collection | Every one of `TRIALS` trials must come back (default), else exit 4, no `optimal_scorer_config.json` | `run_scorer_meta_optimizer.sh:74`, `:381-405` |

The preload's own `ssh "$NODE"` calls set no `ConnectTimeout` (`ramdisk_preload.sh:70-80`, `:103-107`, `:222-247`);
how long they wait on a dead host is UNVERIFIED (U-24). The coordinator's own ssh probes use `ConnectTimeout=10`
(`scripts_coordinator.py:313`, `:386`).

**P02c: `scoring_chunks/` on each CT before the run (s76r row 4; owner: ssh; run it right after P07)**
```bash
test -d $T/logs/run06 || { echo "run P07 first: P02c writes into the new run tree"; false; } && \
for ip in $CTS; do ssh -n -o BatchMode=yes -o ConnectTimeout=5 michael@$ip \
  'd=~/distributed_prng_analysis/scoring_chunks; echo "files: $(ls $d 2>/dev/null | wc -l)"; ls -la --time-style=+%FT%T $d 2>/dev/null | tail -n +2 | head -3; (cd $d 2>/dev/null && sha256sum chunk_*.json 2>/dev/null)' \
  > $T/logs/run06/ct_chunks_before_$ip.txt; head -4 $T/logs/run06/ct_chunks_before_$ip.txt; done
```
Why: section 3. Files listed here predate the run. If any is present, P15b and P15c are the checks that tell whether a
CT scored one. Removing them is a rig write: the owner's act. This runbook does not ask for it.

**P03: netconsole (read-only; arming is the owner's)**
```bash
ss -lunp | grep 6667 || echo "netconsole receiver NOT listening"
grep -a NCPROOF $MAIN/logs/netconsole_all_rigs.log | tail -3     # three fresh lines, one per host, today
```
Why: `TODO_CONSOLIDATED.md:168`; `docs/RUNBOOK_NETCONSOLE_REARM.md` sections 1-3. OC-8.

**P04: disk, shared memory, venv**
```bash
df -h /home /dev/shm                     # 2026-12-03: / 409G free, /dev/shm 11G free
ls /dev/shm/prng 2>/dev/null && echo "/dev/shm/prng present: OK only if P05 shows no Step 2/3 process (B-2)" || echo "/dev/shm/prng absent"
source ~/venvs/torch/bin/activate && python3 -c "import sys, numpy, optuna, torch; print(sys.executable, optuna.__version__, torch.__version__)"
```
Why: before run 1 it was absent (2026-12-03, `ls`). After run 1 it will be present. A leftover copy is checked
by sha256 and replaced (`ramdisk_preload.sh:196-210`) (D6).

**P05: nothing else running; agents; halt flag; GPU; port; address; paths**
```bash
pgrep -af "[w]atcher_agent|[w]indow_optimizer|[r]ange_miner_worker|[p]wc_worker_service|[s]ieve_gpu_worker|[s]cripts_coordinator|[e]2e_walk_forward|[s]corer_trial_worker|[f]ull_scoring_worker" | /bin/grep -v "claude" || echo "VM101: no TFM process (ok)"
out=$(pgrep -af "[c]laude" | cut -c1-120); if [ -n "$out" ]; then printf '%s\n' "$out"; echo "CLAUDE PROCESSES ABOVE: see OC-9 before P12"; else echo "no claude process"; fi
HALT=$(cd $MAIN && PYTHONPATH=. python3 -c "from agents.safety.kill_switch import KillSwitch; print(KillSwitch().halt_file_path)"); test ! -e "$HALT" && echo "NO HALT FLAG ($HALT)" || echo "HALT FLAG PRESENT: ask the owner, do not clear"
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader   # only sunshine (owner 2026-11-14)
ss -ltn | grep -c ':5700 ' || true                                       # must be 0
ip -4 addr | grep -c '192.168.3.177/' || echo "VM101 NOT at .177: the launcher hardcodes it (:372) - STOP"
test ! -e $T && test ! -e $S && test ! -e $L && echo "PATHS FREE"
```
Why:
- **(s76r row 9).** The launcher's clean slate runs `pkill -f "[w]atcher_agent"; pkill -f "[w]indow_optimizer"`
  (`~/skipsw_launch_i.sh:259`). That matches any process whose argv holds those words. s76r measured two `claude -p`
  agents matching it on 2026-12-03 (their `--disallowedTools` list names `watcher_agent`). The launcher would kill them.
  The first line filters `claude` out so a TFM process is not hidden behind an agent; the second lists agents. OC-9.
- Whether the `[r]ange_miner_worker` pattern (VM101 `:259` and six abort paths) also matches an agent's argv:
  measured 2026-12-03 for an api-agent with the default rules, it does not match (U-33). An agent run with other
  `--disallowedTools` may differ; P05 line 2 shows it. Edit S4 does not narrow it.
- The halt flag is honoured, never cleared (`~/skipsw_launch_i.sh:128-134`). The halt path is `/tmp/agent_halt`
  (`agents/safety/kill_switch.py`, measured this session).
- **(s76r row 23).** The launcher dispatches the fleet to `192.168.3.177` (`~/skipsw_launch_i.sh:372`). VM101 is DHCP.

**P06: code against run I; dataset digests**
```bash
cd $MAIN
git diff --stat 95fa8fa $COMMIT -- adaptive_thresholds.py execution_set.py hybrid_strategy.py miner/__init__.py \
  miner/dataset_authority.py miner/range_miner_coordinator.py miner/range_miner_protocol.py miner/range_miner_worker.py \
  prng_registry.py sieve_gpu_worker.py | tail -1; echo "(empty = the 10 rig-governed files equal run I's)"
sha256sum $LI | cut -c1-64
VER=$(python3 -c "import json;print(json.load(open('daily3_current.json'))['filename'])"); echo "$VER"
python3 -c "import json;print(json.load(open('daily3_current.json'))['sha256'])"
sha256sum "$VER" daily3.json | cut -c1-64      # both equal the line above
```
Why: governed list = `scripts/gate12_parity_gate.py` `GOVERNED_FILES` (10 files; read with `ast`, this session); empty
diff at `aa29a31` (measured this session). If not empty, the launcher's parity gate refuses until the rigs are
redeployed: STOP and tell the owner. Measured 2026-12-03, this session: the launcher hashes
`c8120aefed9d99330ee2124d8774b41ceab70e13b0099cc33cbd6668b641b879`; `VER` =
`daily3-20260801T145551443433Z-513648160d35.json`; the manifest `sha256`, the version file and `daily3.json` all
`513648160d356617c22a1e543ae1c9c65f4921ec21718989308b1f70c00768f6`.

### 6.2 The fresh run tree (owner runs; writes only under `$T`, `$S`, and git's worktree record)

**P07: tree, staging, inputs**
```bash
cd $MAIN
git worktree add --detach $T $COMMIT
mkdir -p $T/optuna_studies $T/logs/stage4 $T/logs/run06
mkdir -p $S && test -z "$(ls -A $S)" && echo "STAGING EMPTY"
VER=$(python3 -c "import json;print(json.load(open('$MAIN/daily3_current.json'))['filename'])")
IN="daily3_current.json $VER daily3.json dataset_provisioning.json schemas/field_mappings.json"
for f in $IN; do cp -p "$MAIN/$f" "$T/$f"; done
diff <(cd $MAIN && sha256sum $IN) <(cd $T && sha256sum $IN) && echo "$T inputs identical"
(cd $MAIN && sha256sum $IN) > $T/logs/stage4/inputs.sha256
test ! -e $T/trse_context.json && echo "no trse_context.json: Step 0 will write it"
(cd $T && test -z "$(git status --porcelain)" && echo "$T CLEAN")
git -C $T ls-files models/reinforcement/      # models/reinforcement/best_model.txt (tracked, s76r row 17)
```
Why: these are the hash-policy input files (the pointer manifest, the version file it names, the alias, the
provisioning manifest, the field mappings). `trse_context.json` is not copied, so Step 0 runs (a missing output is
stale, `agents/watcher_agent.py:971-1003`). Run P02c now. s76r row 17: every fresh tree holds the tracked LightGBM file
`models/reinforcement/best_model.txt` (`git log`, `b2a89d8`). Step 6 loads by the sidecar's `checkpoint_path` and its
hash, not by that name (`prediction_generator.py:425-488`). Read the sidecar after Step 5 (P16).

**P08: provision the dataset to the fleet (owner: ssh)** (run I's b05 form)
```bash
(
cd "$T" || exit 1
rm -f logs/stage4/provision.ok logs/stage4/provision.log
PYTHONPATH=. python3 -u scripts/provision_dataset_fleet.py 2>&1 | tee logs/stage4/provision.log
rc=("${PIPESTATUS[@]}"); echo "provisioner rc=${rc[0]} log-writer rc=${rc[1]}"
h=""
if [ "${rc[0]}" -eq 0 ] && [ "${rc[1]}" -eq 0 ] && [ -s logs/stage4/provision.log ] \
   && h=$(sha256sum logs/stage4/provision.log | cut -d' ' -f1) && [ -n "$h" ] \
   && echo "PROVISION_OK $(date -u +%FT%TZ) log_sha256=$h" > logs/stage4/provision.ok; then
  echo "$T: provisioned, log sha256 $h"; exit 0
fi
rm -f logs/stage4/provision.ok; echo "$T: provisioning NOT confirmed - STOP"; exit 1
)
echo "provision status=$?"      # must be 0
```
Steps 0, **1**, 4, 5 and 6 run the P0.5 fleet check on the CTs before they dispatch (D2; `agents/watcher_agent.py:501`,
`:2278`).

**P09: params and the launcher copy.** The params part differs per run (sections 7.1, 8.3, 9.3). The launcher part is
the same:
```bash
S1="s#^cd /home/michael/skipsw_run_i || exit 1\$#cd $T || exit 1#"
S2='s#^  --start-step 1 --end-step 1 \\$#  --start-step 0 --end-step 6 --no-llm \\#'   # OC-4 two passes: --end-step 1
S3='s#^for i in \$(seq 1 40); do ss -ltn#for i in $(seq 1 120); do ss -ltn#'
S4='s#^pkill -f "\[w\]atcher_agent"; pkill -f "\[w\]indow_optimizer"; #pkill -f "[p]ython3 agents/watcher_agent"; pkill -f "[p]ython3 window_optimizer.py"; #'
sed -e "$S1" -e "$S2" -e "$S3" $LI > $L          # OC-9 option: add  -e "$S4"
diff $LI $L | /bin/grep -c '^[<>]'               # 6 (lines 79, 510, 521); 8 with S4 (line 259 too)
chmod +x $L && bash -n $L && echo "launcher copy syntax ok"
```
Why:
- S1 uses double quotes so `$T` expands; `\$` keeps the end-of-line anchor. S2, S3 change the step range and the bind
  wait (40 s to 120 s, because Step 0 now runs before Step 1 binds the coordinator).
- **S2 and the launcher's own header.** The launcher's header (`~/skipsw_launch_i.sh:73-76`) still calls
  `--end-step 1` mandatory. That reason is gone at `aa29a31`: Step 2 no longer converts or moves anything onto the NPZ
  symlink. It checks the link and exits 3 on a mismatch (`run_scorer_meta_optimizer.sh:6-11`, `:84-89`).
- **S4 (s76r row 9, OC-9).** WATCHER is started as `python3 agents/watcher_agent.py` (`~/skipsw_launch_i.sh:509`) and
  WATCHER starts Step 1 as `python3 window_optimizer.py` (`agents/watcher_agent.py:2563`). The narrowed patterns match
  those. They miss a stray TFM process started another way (for example `python3 -u window_optimizer.py`); P05's first
  line is what catches that.
- Dry check this session (nothing written): the S1-S3 and S1-S4 edits piped to `bash -n /dev/stdin`: both OK; `diff`
  counts 6 and 8; the changed lines are 79, 259, 510, 521.
- The launcher refuses params that lack any of the seven `warm_start_*` pins, `window_trials`, `n_parallel` and the rest
  (`~/skipsw_launch_i.sh:100-106`). This matters for run 3 (section 9).

### 6.3 The survivor-volume gate `[GPU]` (VM101 3080 Ti; tell the owner first)

**P10**
```bash
cd $T
python3 - <<'EOF'
import json, os
T = os.environ["T"]; p = json.load(open(f"{T}/logs/stage4/params.json"))
v = json.load(open("/home/michael/skipsw_run_i/logs/stage4/volume_params.json"))
v["dataset"] = v["dataset"].replace("/home/michael/skipsw_run_i/", T + "/")
v["forward_threshold"] = p["warm_start_fwd_thresh"]; v["reverse_threshold"] = p["warm_start_rev_thresh"]
v["window_size"] = p["warm_start_window"]; v["window_anchor"] = p["warm_start_offset"]
v["skip_min"] = p["warm_start_skip_min"]; v["skip_max"] = p["warm_start_skip_max"]
json.dump(v, open(f"{T}/logs/stage4/volume_params.json", "w"))
print("volume params:", {k: v[k] for k in ("window_size","window_anchor","forward_threshold","reverse_threshold","skip_min","skip_max")})
EOF
python3 -u scripts/survivor_volume_gate.py --params @logs/stage4/volume_params.json \
  --record-out logs/stage4/volume_gate_record.json 2>&1 | tee logs/stage4/volume_gate.log
echo "rc=${PIPESTATUS[0]}"      # 0 = PROCEED; 1 = REFUSE (or UNAVAILABLE / ERROR)
[ -n "$RSHA" ] && /bin/grep -n "residue ${RSHA:0:16}" logs/stage4/volume_gate.log || echo "RSHA unset, or the gate sampled a different window: for run 1 and run 2 STOP"
/bin/grep -n "PROCEED\|REFUSE\|projection" logs/stage4/volume_gate.log
```
Why: CLI `--params`, `--record-out`, `--sample-seeds`, `--phase4-sample-seeds` (`--help`, this session). Cap 50,000
per phase, `compare: point`, minimum sample 67,108,864, GPU allowlist `sunshine`
(`config_manifests/survivor_volume.cap`, read this session). Exit 0 = PROCEED, 1 = anything else
(`scripts/survivor_volume_gate.py` header). The gate takes exact values only; a range is refused (same header). The
block copies the pinned geometry from the run's params, so run 2's thresholds reach the gate. For run 1 the values are
run I's. The residue line is the run-I window check; run 2 shares run I's window, so it holds there too.

### 6.4 Open the Step 1 search (owner runs; writes `$T/prng_analysis.db`)

**P11**
```bash
(
cd "$T" || exit 1
P="$(python3 -c "import json; print(json.dumps(json.load(open('logs/stage4/params.json'))))")" && [ -n "$P" ] || { echo "params read failed - STOP"; exit 1; }
PYTHONPATH=. python3 agents/watcher_agent.py --step1-search-open \
  --search-range-start $SEARCH_START --search-range-end $SEARCH_END \
  --search-reason "Step 0-6 test run $R, run06${R}_${D}; owner <date time>" \
  --params "$P" 2>&1 | tee logs/stage4/search_open.log
PYTHONPATH=. python3 agents/watcher_agent.py --step1-search-status --params "$P" 2>&1 | tee logs/stage4/search_status.log
python3 - <<'EOF'
import sqlite3, json, os
T = os.environ["T"]; p = json.load(open(f"{T}/logs/stage4/params.json"))
con = sqlite3.connect(f"file:{T}/prng_analysis.db?mode=ro&immutable=1", uri=True)
rows = con.execute("SELECT search_id, search_space_json, trials_per_chunk FROM step1_search").fetchall(); con.close()
assert len(rows) == 1, len(rows)
sp = json.loads(rows[0][1]); print("search", rows[0][0], "kind", sp.get("kind"), "trials_per_chunk", rows[0][2])
assert sp.get("constant_skip_delivery") == "trial_range", "switch missing - STOP"
if sp.get("kind") == "pinned":
    e = sp["effective"]
    assert e["window_anchor"] == p["warm_start_offset"] and e["window_size"] == p["warm_start_window"], "anchor/window - STOP"
    assert (e["forward_threshold"], e["reverse_threshold"]) == (p["warm_start_fwd_thresh"], p["warm_start_rev_thresh"]), "thresholds - STOP"
    print("effective:", e)
print("P11 PASS")
EOF
)
```
Why: the run opens its own search in its own tree (B3; CLI `agents/watcher_agent.py:821-900`; the CLI flags were
listed by `--help`, this session). Pinned record shape: `utils/step1_search_ledger.py:203-216`;
`constant_skip_delivery: trial_range` is set when `deliver_skip_range` is on (`:252-255`); `trials_per_chunk` =
`window_trials` (`:298-305`). The ledger read uses `?mode=ro&immutable=1` (memory "sqlite mode=ro creates WAL
sidecars"). **The search reason.** Replace `<date time>` with the owner's go time before running P11; the reason is
permanent in `step1_search`.

### 6.5 The launch `[GPU]`: THE OWNER'S OWN ACT

GPUs: the 24 rig cards (fewer if a rig is down) and VM101 gpu0 in Step 1; the verified CT cards and VM101 gpu0 in
Steps 2 and 3; VM101 gpu0 in Step 5. Steps 0, 4 and 6 use VM101 CPU (Step 6 may open an OpenCL context, U-26). Before
P12: the owner's go for this run, the cap one-off if P10 refused, and no agent running (or S4).

**P12**
```bash
cd "$T" || { echo "no run tree - STOP"; false; }
nohup bash "$L" > "$T/logs/stage4/launcher.out" 2>&1 &
echo $! > "$T/logs/stage4/launcher.pid"; date -u +%FT%TZ > "$T/logs/run06/launch.start"
```
`nohup`, never `tmux`. Read logs; never `tail -f`.

Why one launch works (by reading; not run):
- `--start-step` takes any `int` (`agents/watcher_agent.py:4102-4107`; help "1-6" is stale). The loop walks start to
  end and checks the halt flag before each step (`:3384-3386`).
- Step 0 freezes the execution set and the dataset; Step 1 uses the same freeze (verify report B7).
- Step 1 finds its open search itself, not from `--params`; the pins reach Step 1 only (verify report B7).
- Steps 2-3 now follow WATCHER's set and run their localhost part in `$T` (blockers 1 and 2).
- Step 6 gets `--survivor-source scored --survivors-scored survivors_with_scores.json` from the params (OC-6;
  key-to-flag rule `agents/watcher_agent.py:2206-2216`).
- The launcher exits after the release (`~/skipsw_launch_i.sh:544-552`). WATCHER goes on with Steps 2-6 alone. The
  launcher's gates (parity, sentinel, liveness) cover the start of Step 1 only.
- **Cost of one launch:** there is no stop point between Step 1 and Step 2. The halt flag is read only at the top of
  each step, about 1 s after the last one ends. If Step 1 publishes 0 rows, Step 2 would score every trial −1.0 and
  Step 3 would make 0 jobs and exit 1, so WATCHER escalates at Step 3
  (`NOTE_STEP2_INPUT_AND_ZERO_BIDIRECTIONAL_20261122.md`, via the readiness report B4). To check Step 1 first, use the
  two-pass form (section 6.9).

### 6.6 What to read while it runs

```bash
cd $T; W=$(sed -n 's/.*watcher pid=[0-9]* -> //p' logs/stage4/launcher.out); echo "WATCHER log: $W"
/bin/grep -n "GATE-12 ABORTED\|COORDINATOR NEVER BOUND\|RELEASE   : WRITTEN\|STAGE 4 REFUSED" logs/stage4/launcher.out
/bin/grep -n "STEP [0-6]:\|will execute\|skipping (output is fresh)\|blocked by HARD preflight\|failed with code\|ESCALATE\|timed out\|Pipeline execution finished" $W | tail -20
```
**(s76r row 22).** If Step 1 never binds 5700 in 120 s, the launcher kills the fleet and exits
(`~/skipsw_launch_i.sh:521`, `:534-541`) but does not stop WATCHER. Then: section 10, "Inside Step 1".

### 6.7 Checks after each step (reading only, after WATCHER exits)

**P13: Steps 0 and 1**
```bash
cd $T
/bin/grep -n "STEP 0:\|Running Step 0\|Step 0: .*will execute\|Step 0: .*skipping\|DATASET_AUTHORITY_P0_5\|Step 0 failed" $W
ls -la --time-style=+%FT%T trse_context.json trse_context_confirmed_windows.json 2>&1
/bin/grep -n "STEP1_DATASET_HASH_MISMATCH\|DATASET_AUTHORITY_P0_5\|STEP1_SEARCH_ID_NOT_ROUTED" $W || echo "Step 1: no refusal"
/bin/grep -n "STEP 1:\|STEP1-SEARCH S7\] credited\|GENERATION PUBLISHED\|S145 COVERAGE\] certified\|NO CREDIT\|INCOMPLETE" $W
/bin/grep -n "W[0-9]*_O[0-9]*\|^Offset:" $W | tail -5        # run 1, 2: W12_O6695 only; W12_O25 = fallback, STOP
/bin/grep -rln "residue_sha256 mismatch\|ResidueResolutionError\|ResidueVerificationError" $W logs/miner_workers/ && echo "RESIDUE REFUSAL" || echo "no residue refusal"
python3 - <<'EOF'
import sqlite3, json, os
S = os.environ["S"]; T = os.environ["T"]
con = sqlite3.connect(f"file:{S}/miner_ledger.db?mode=ro&immutable=1", uri=True)
ctx = con.execute("SELECT window_size, window_anchor_val, generator_phase, sessions_json, dataset_sha256, residue_sha256 FROM trial_context").fetchall()
st  = con.execute("SELECT phase, family_name, count(*), sum(state='done'), sum(survivors_total) FROM stripes GROUP BY phase, family_name").fetchall()
con.close()
for r in st: print("stripes", r)          # per-phase survivor totals: the measured load (section 8)
print("trial contexts:", len(ctx)); [print("  ", c[:4], c[4][:12], c[5][:12]) for c in ctx]
m = json.load(open(f"{T}/optimal_window_config.json"))["agent_metadata"]
print("Step 1 dataset input:", [{k: i.get(k) for k in ("hash","hash_source","split_read_hash")} for i in m.get("inputs", [])])
print("output_hashes:", sorted(m.get("output_hashes", {})))
EOF
python3 - <<'EOF'
import numpy as np, os
p = os.environ["T"] + "/bidirectional_survivors_binary.npz"
print("symlink ->", os.readlink(p), "| resolves to", os.path.realpath(p))
with np.load(p, allow_pickle=False) as z:
    n = len(z["seeds"]); print("bidirectional rows:", n)
print("SURVIVORS > 0" if n > 0 else "ZERO ROWS: Steps 2-6 have nothing to score (a 0 is a result, not a failure)")
EOF
P="$(python3 -c "import json; print(json.dumps(json.load(open('logs/stage4/params.json'))))")"
PYTHONPATH=. python3 agents/watcher_agent.py --step1-search-status --params "$P" 2>&1 | tee logs/stage4/search_status_after.log
cat .s172_accumulator/skip_delivery_arm                     # trial_range
```
The local residue grep covers WATCHER and the VM101 worker only.
Pass for run 1: Step 0 ran or its skip is logged; no refusal; `hash_source` = `run_freeze`, `hash` = `split_read_hash`
= `sha256:513648160d35...` (Step 1 records them, `window_optimizer.py:1295-1302`); one trial context
`(12, 6695, 0, '["midday"]')` with residue `ffb9ffa029c4...`; rows > 0; the search credited (run I's log shows the
tokens: `W12_O6695` at `gate12_20261126_145405.log:124`, `GENERATION PUBLISHED` at `:312`, `S145 COVERAGE` at `:322`).
`trse_context_confirmed_windows.json` may be absent after Step 0 in a fresh tree; Step 1 writes it when it publishes
rows. Its absence is not a failure.
Run I had 12,155 rows and phase totals 1 / 2 / 2,369,506 / 596,382 (ledger read this session). Prints counts, digests
and offsets only; no draw value.

**P14: fleet after Step 1 (owner: ssh).** The P02 worker loop. Expect no `range_miner_worker`. Also run P05's first
line on VM101: no `range_miner_worker` there. By reading, the coordinator sends every worker a shutdown frame at the
end of `serve_trial` (`miner/range_miner_coordinator.py:9443`, `:10706-10710`); a worker exits on it
(`miner/range_miner_worker.py:2882-2891`). U-27.
```bash
for ip in $CTS; do echo "== $ip"; ssh -n -o BatchMode=yes -o ConnectTimeout=5 michael@$ip 'grep -l "residue_sha256 mismatch\|ResidueResolutionError\|ResidueVerificationError" /tmp/minerlogs/gpu*.log 2>/dev/null || echo "  no residue refusal"'; done
```

**P15: Steps 2 and 3** (plus s76r rows 5, 6, 16)
```bash
cd $T
/bin/grep -n "\[s42a O-6\] Step [23] child\|Execution set: profile=\|no jobs go to\|neither verified nor down\|LocalTreeError\|differs from the set WATCHER froze" $W | cut -c1-220
/bin/grep -n "Input bound:\|STEP2 INPUT REFUSED\|Localhost ramdisk copy bound\|Collection:\|Collection accepted\|STEP2 SURVIVORS HASH MISMATCH\|SUCCESS: Best parameters" $W | cut -c1-220
# s76r row 5: silent fallback to VM101. Jobs per host, and retries:
/bin/grep -o "→ [^ :]*:GPU" $W | sort | uniq -c                 # per-host job lines (scripts_coordinator.py:1082)
/bin/grep -n "Retrying [0-9]* failed jobs on localhost\|RETRY " $W | head; /bin/grep -c " RETRY " $W
# s76r row 6: step and job times
/bin/grep -n "timed out\|Timeout\|timeout" $W | head
test optimal_scorer_config.json -nt logs/run06/launch.start && echo "B8: Step 2 wrote optimal_scorer_config.json" || echo "B8 FAILED"
git status --porcelain optimal_scorer_config.json        # " M": the tracked file was overwritten in the run tree (expected)
ls scorer_trial_results/                                  # one scorer_meta_opt_<epoch>/ (B17: in the run tree)
/bin/grep -n "Generated [0-9]* jobs\|Local tree:\|Latest run:\|VALIDATION FAILED\|VALIDATION PASSED\|features found\|features per survivor\|No run directory found\|Chunks distributed to" $W | cut -c1-200
ls scoring_chunks | wc -l; ls -d full_scoring_results/full_scoring_results_*
```
Pass when: the hand-down line names `proxmox`; in every `Execution set: profile=proxmox endpoints=...` line, the address to the RIGHT of each `->` is `localhost`, `192.168.3.122`, `.156` or `.164` (the left side shows the `distributed_config.json` name, `.120/.154/.162` today, and is expected);
`Input bound:` present; `Collection accepted: 100 of 100` (or the OC-5 count); `SUCCESS`; Step 3 rows scored = NPZ rows
(P15b) and the seed sets are equal; features ≥ 46. Any `no jobs go to` / `neither verified nor down` line names a rig
that got no work: record it. Exits: Step 2 rc 2 = bad args or an unresolved set, 3 = input refused, 4 = collection
short or survivors hash mismatch, 5 = pin failed (`run_scorer_meta_optimizer.sh:67-100`, `:316`, `:395-405`); Step 3
rc 1 on no run dir or `< 46` features (`run_step3_full_scoring.sh:509-517`, `:804`).

**P15b: Step 3 rows and seeds against the NPZ (s76r row 4; decisive check, VM101 only)**
```bash
cd $T && python3 - <<'EOF'
import json, numpy as np
s = json.load(open("survivors_with_scores.json")); s = s if isinstance(s, list) else s.get("survivors", s)
with np.load("bidirectional_survivors_binary.npz", allow_pickle=False) as z: npz = [int(x) for x in z["seeds"]]
got = [int(r["seed"]) for r in s]
print("rows scored", len(got), "NPZ rows", len(npz), "distinct scored", len(set(got)))
print("scored seed set == NPZ seed set:", set(got) == set(npz), "| scored not in NPZ:", len(set(got) - set(npz)), "| NPZ not scored:", len(set(npz) - set(got)))
print("features in row 0:", len(s[0].get("features", {})) if s else 0)
EOF
```
Pass: rows scored = NPZ rows = distinct scored; the sets are equal; features ≥ 46. Prints counts and booleans only.
A seed set that differs means some chunk was not this run's: a stop condition (section 10). It reports which way, not
which seeds.

**P15c: CT chunk copies after Step 3 (s76r row 4; owner: ssh)**
```bash
N=$(ls $T/scoring_chunks | wc -l); (cd $T/scoring_chunks && sha256sum chunk_*.json) > $T/logs/run06/chunks_local.sha256
for ip in $CTS; do ssh -n -o BatchMode=yes -o ConnectTimeout=5 michael@$ip \
  "cd ~/distributed_prng_analysis/scoring_chunks && sha256sum \$(ls chunk_*.json | head -$N)" > $T/logs/run06/chunks_$ip.sha256
  diff -q $T/logs/run06/chunks_local.sha256 $T/logs/run06/chunks_$ip.sha256 && echo "$ip: this run's $N chunks" || echo "$ip: CHUNKS DIFFER (row 4)"
done
```
A CT that P15 shows as "no jobs go to" got no jobs; a difference there does not matter. A difference on a CT that ran
jobs is the row-4 case.

**s76r row 5, how to read it.** WARNING lines `no jobs go to <node>` (`ramdisk_preload.sh:111-119`, `:222-251`) or
`neither verified nor down` (`:149-164`) name a CT that got nothing. `Retrying N failed jobs on localhost`
(`scripts_coordinator.py:1304-1308`) and `RETRY <job> → localhost` (`:1334-1338`) name jobs that moved to VM101. If
the per-host count shows only localhost, the pass did not test fleet Steps 2-3. Record it as a fact.

**s76r row 6, timeouts.** WATCHER gives Steps 2, 3, 4, 6 120 minutes each, Step 5 360, Step 0 1, Step 1 none
(`agents/watcher_agent.py:362`, `:4242`). One Step 2 job may run 3600 s (`generate_scorer_jobs.py:135`); one Step 3 job
7200 s (`generate_step3_scoring_jobs.py:156`). If Steps 2-3 fall back to VM101 alone, 100 trials or all chunks may not
fit in 120 minutes (UNVERIFIED, U-28). A step timeout escalates and writes the halt flag. Step 5 can run up to 3 times (health retries, `watcher_policies.json:134`), each with up to 360 minutes.

**s76r row 16.** Step 3 does not check that its NPZ is this generation's; only Step 2 does. In one WATCHER launch this
does not matter. In the two-pass form, `readlink -f bidirectional_survivors_binary.npz` before pass 2 must equal P13's
`resolves to` path. `readlink` without `-f` always prints `.s172_accumulator/current/...` and proves nothing.

**P16: Steps 4, 5, 6** (plus s76r rows 15, 18, 19)
```bash
cd $T
test reinforcement_engine_config.json -nt logs/run06/launch.start && echo "B11: Step 4 wrote reinforcement_engine_config.json" || echo "B11 FAILED"
/bin/grep -n "EXEC CMD: python3 meta_prediction_optimizer_anti_overfit.py" $W | /bin/grep -o -- "--enable-vmap\|--persistent-workers\|--compare-models\|--diagnostics-level [a-z]*\|--binding-run-id [^ ]*"
/bin/grep -n "\[WATCHER\]\[HEALTH\]\|EXEC CMD: python3 meta_prediction_optimizer_anti_overfit.py" $W | cut -c1-200
/bin/grep -n "DISABLED (owner direction\|S96B_OLD_PATH\|Restored winner artifacts" $W
/bin/grep -n "\[W3\]" $W || echo "no [W3] warning"                         # s76r row 15
/bin/grep -n "falling back to CPU" $W | head || echo "no CPU fallback line" # s76r row 19
python3 - <<'EOF'
import json; m = json.load(open("models/reinforcement/best_model.meta.json"))
s5 = m.get("step5_identity") or {}
print("model_type", m.get("model_type"), "| checkpoint_path", m.get("checkpoint_path"))
print("step5_identity keys", sorted(s5), "| checkpoint_sha256", (s5.get("checkpoint_sha256") or "")[:12])
print("training_input recorded:", bool((m.get("data_context") or {}).get("training_input")))
EOF
/bin/grep -n "EXEC CMD: python3 prediction_generator.py" $W | /bin/grep -o -- "--survivor-source [a-z]*\|--survivors-scored [^ ]*\|--config [^ ]*"
/bin/grep -n "STEP 6 REFUSED" $W || echo "Step 6: no refusal"
python3 - <<'EOF'
import json; d = json.load(open("predictions/next_draw_prediction.json"))
print("Step 6 keys:", sorted(d)[:20])
print("recorded inputs:", [(i.get("role"), (i.get("hash") or "")[:19]) for i in d.get("agent_metadata", {}).get("inputs", [])])
EOF
git status --porcelain | head                           # s76r row 18: reinforcement_engine_config.json appears untracked
tail -7 watcher_decisions.jsonl | cut -c1-300
```
Pass when: Step 4's file is new; the Step 5 argv has no `--persistent-workers` and the `DISABLED (owner direction`
guard does not fire; the sidecar has `training_input`; for a tree-model winner `step5_identity.checkpoint_sha256` is
set; Step 6's argv carries `--survivor-source scored`; no `STEP 6 REFUSED`; the pool exists and its recorded inputs
list `step6_config`, `scored_survivors`, `lottery_history`, `model_sidecar`, `model_checkpoint`
(`prediction_generator.py:1744`, `:1775-1777`). No pool value is printed. If `[WATCHER][HEALTH]` lines are present, Step 5 ran more than once, on changed params. Step 6 used the last attempt's sidecar. Record each attempt and its argv. `exhausted` or `Model type skipped` is a fact to record, not a stop. Added:
- **(s76r row 15).** For a tree-model winner, `step5_identity` holds `checkpoint_sha256`. A `[W3]` warning means the
  identity block failed and was skipped as non-fatal (`meta_prediction_optimizer_anti_overfit.py:1438-1446`,
  `:3163-3170`). Then Step 6 skips its checkpoint check without a refusal (`prediction_generator.py:1251-1274`).
  Record it as a fact. A neural-net winner gets `step5_identity` when its W3 record was written (`meta_prediction_optimizer_anti_overfit.py:2868-2874`, `:3166-3169`). Its absence for a NN winner is a fact to record, not a stop.
- **(s76r row 19).** `falling back to CPU` lines come from `train_single_trial.py:262`, `:360`, `:441` (stderr). Which
  trainer the compare children use is UNVERIFIED (s76r).
- **(s76r row 18).** `reinforcement_engine_config.json` is neither tracked nor ignored (`git check-ignore` rc 1 and
  `git ls-files` rc 1, this session). The tree is not clean after Step 4. `scorer_trial_results/` and
  `full_scoring_results/` are untracked and not ignored, so the tree is dirty after Step 2 already. A re-run of the
  launcher in the same tree would refuse at its clean-tree gate (`~/skipsw_launch_i.sh:189`). Each run uses a new tree.

### 6.8 What to record after each run

| What | Where | Who |
|---|---|---|
| The owner's go for the run, and the cap one-off if any, verbatim with time | `logs/e2e_session/OWNER_GO_run06${R}_<YYYYMMDD>.txt` (main tree, git-ignored) | Lead (CLAUDE.md section 1 rule 8) |
| Run evidence: `logs/stage4/*`, `logs/run06/*`, the WATCHER logs, `watcher_decisions.jsonl`, `trse_context.json`, `optimal_window_config.json`, `prng_analysis.db*`, staging `miner_ledger.db*` | Stay in `$T/logs` and `$S`. Then: `cd "$T" && { find logs -type f ! -name evidence.sha256 -print0 \| sort -z \| xargs -0 sha256sum; sha256sum watcher_decisions.jsonl trse_context.json optimal_window_config.json prng_analysis.db* "$S"/miner_ledger.db*; } > logs/run06/evidence.sha256` | Owner runs; lead reads |
| Receipt for the generation (optional; run I's b13 form, run from `$T`): `cd $T && python3 -u scripts/extract_miner_bundle.py --staging-dir $S --output-root $T --params-json $T/logs/stage4/params.json --write-receipt $T/logs/run06/receipt_run06.json` | `$T/logs/run06/` | Owner runs |
| P01b, P02b, P02c, P15b and P15c outputs; the per-host job counts; every `[W3]`, CPU-fallback and `no jobs go to` line; the volume-gate record | in the result report and in `$T/logs/run06/` | Lead |
| A facts-only result: each step's exit, the hand-overs (B8, B10-B12), survivor count, pool written, durations, every UNVERIFIED point settled or not | `docs/drafts/item7_v1/RESULT_STEP0_6_RUN<n>_<YYYYMMDD>.md` in a worktree; it opens with a Prior record section | Alpha agent, read-only |
| Any anomaly or non-null finding | `docs/LEADS.md` per `~/.claude/skills/lead-handling/SKILL.md` | Lead |
| The TODO row `docs/TODO_CONSOLIDATED.md:62` and the "first full 0→6 run with TRSE" row (`:390`), at the next bring-current; B-2 then becomes due (`:63`) | `docs/TODO_CONSOLIDATED.md` | Lead |
| Session handoff | `TFM_SESSION_HANDOFF_<YYYYMMDD>.md` (CLAUDE.md section 1 rule 8) | Lead |

No cited evidence in `/tmp`. No record, block or log that a record cites goes in `/tmp`.

### 6.9 Two-pass form (OC-4)

**Pass 1, Steps 0-1:** P09 with `S2` = `--start-step 0 --end-step 1 --no-llm`, then P10, P11, P12. Check P13 (Step 0
and Step 1 parts) and P14 before pass 2. **Rigs stay up between passes** (every step runs the execution-set freeze
and preflight, HARD on ssh, s76r row 2).

**Pass 2, Steps 2-6 `[GPU]`: THE OWNER'S OWN ACT.** First check that the NPZ is still pass 1's generation:
`readlink -f bidirectional_survivors_binary.npz` must equal P13's `resolves to` path. `readlink` without `-f` always
prints `.s172_accumulator/current/...` and proves nothing (s76r row 16). Then:
```bash
(
cd $T && source ~/venvs/torch/bin/activate
P="$(python3 -c "import json; print(json.dumps(json.load(open('logs/stage4/params.json'))))")" && [ -n "$P" ] || { echo "params read failed - STOP"; exit 1; }
date -u +%FT%TZ > logs/run06/pass2.start
nohup env PYTHONPATH=. python3 agents/watcher_agent.py --run-pipeline --start-step 2 --end-step 6 --no-llm \
  --params "$P" > logs/run06/pass2_steps2_6.log 2>&1 &
echo $! > logs/run06/pass2.pid
)
```
Why:
- The same params, so pass 2 resolves the same execution set from Step 1's keys; compare the `[EXEC-SET]` lines of
  both logs. A new WATCHER process freezes the set again from the map, and hands that set's id to Steps 2-3.
- No fleet launcher is needed: Steps 2-3 reach the CTs over ssh, not through parked miner workers.
- No `--dry-run` exists for `--run-pipeline`: WATCHER refuses it, exit 2 (`agents/watcher_agent.py:4222-4232`).
- In the checks below, read `logs/run06/pass2_steps2_6.log` as `$W` for Steps 2-6.

---

## 7. Run 1: run I's Step 1 settings unchanged

### 7.1 Params (P09, params part)

```bash
python3 - <<'EOF'
import json, os
T, S = os.environ["T"], os.environ["S"]
ri = json.load(open("/home/michael/skipsw_run_i/logs/stage4/params.json"))
p = dict(ri, staging_dir=S,
         survivor_source="scored", survivors_scored="survivors_with_scores.json")   # OC-6 (Step 6 only)
json.dump(p, open(f"{T}/logs/stage4/params.json", "w"))
d = {k for k in set(p) | set(ri) if p.get(k) != ri.get(k)}
assert d == {"staging_dir", "survivor_source", "survivors_scored"}, d
print("params = run I + staging_dir + the two Step 6 keys")
EOF
```
Then the launcher part of P09.

Run I's params, read this session (read only): `prng_type java_lcg`, `seed_start 0`, `max_seeds 268435456`,
`miner_stripe_size 67108864`, `worker_pool_size 25`, `test_both_modes true`, `use_range_miner true`,
`use_persistent_workers false`, `window_trials 1`, `n_parallel 1`, `warm_start_window 12`, `warm_start_offset 6695`,
`warm_start_session_idx 1`, `warm_start_fwd_thresh 0.30`, `warm_start_rev_thresh 0.30`, `warm_start_skip_min 0`,
`warm_start_skip_max 16`, `deliver_skip_range true`, `staging_dir /home/michael/skipsw_staging_i` (replaced).

The two Step 6 keys are declared only by `agent_manifests/prediction.json` (`:189-190`), so WATCHER passes them to Step 6
only (`agents/watcher_agent.py:2206-2216`). They do not change the Step 1 search record (it is built from Step 1's
declared keys, `:803-818`). Step 6 params otherwise: manifest defaults (`--k 20`, `--models-dir
models/reinforcement`, `--config reinforcement_engine_config.json`; `agent_manifests/prediction.json` `default_params`,
read this session).

### 7.2 The survivor-volume gate block for run 1

Run P10. Run I's record (`~/skipsw_run_i/logs/stage4/volume_gate.log`, read this session):

| Phase | Family | Hits / sampled | Projection | Cap |
|---|---|---|---|---|
| 1 | `java_lcg` | 0 / 67,108,864 | 0.0 | 50,000 |
| 2 | `java_lcg_reverse` | 1 / 67,108,864 | 4.0 | 50,000 |
| 3 | `java_lcg_hybrid` | 592,534 / 67,108,864 | **2,370,136** | 50,000 |
| 4 | `java_lcg_hybrid_reverse` | 596,382 / 268,435,456 | **596,382** | 50,000 |

Verdict: `SURVIVOR-VOLUME GATE : REFUSE (load verdict)`, two reasons (phases 3 and 4). Run I went past the cap on the
owner's one-off, "this one time" (`logs/skipsw_session/OWNER_OVERRIDE_runI_cap.txt`, main tree, git-ignored, read this
session). Run I's measured stripe totals match: phase 3 2,369,506, phase 4 596,382 (run I ledger, this session).

**Run 1 has the same window, thresholds, range and dataset. P10 is expected to say REFUSE again.** That is an
expectation from run I's record, not a measurement.

**Where run 1 stops.** If P10 says REFUSE: **stop. Do not run P11's search open or P12.** Run 1 goes on only after the
owner gives a new one-off, in words, naming run 1 and the figures P10 printed. Record it verbatim in
`logs/e2e_session/OWNER_GO_run06r1_<YYYYMMDD>.txt`. The cap file is not changed. Run I's one-off does not cover run 1.

### 7.3 Run 1 in order

P02, P01b, P02b, P03, P04, P05, P06 → P07 → P02c → P08 → P09 (7.1 + launcher part) → **P10 `[GPU]`** →
(REFUSE: stop for the owner's one-off) → P11 → owner's go → **P12 `[GPU]`** → 6.6 while it runs → after WATCHER exits:
P13, P14, P15, P15b, P15c, P16 → 6.8.

Expected load: phase totals as run I (2,369,506; 596,382), about 12,155 bidirectional rows (run I). Step 1 for run I
took 3 min 22 s under WATCHER (`gate12_20261126_145405.log:17` 14:55:43 to `:359` 14:59:05). From launcher start
to Step 1 start took about 1.7 minutes more, for the gates. Steps 2-6 durations on this code: UNVERIFIED (U-8, U-21,
U-28).

---

## 8. Run 2: run I's settings with tighter thresholds

### 8.1 What must be decided first

- **The two threshold values** (`warm_start_fwd_thresh`, `warm_start_rev_thresh`). Nobody has chosen or measured
  them. This runbook does not pick them.
- They must land under the cap in every phase, or the owner gives a one-off for run 2.
- A higher threshold is tighter: a candidate survives when its match rate is `>= threshold` (`sieve_gpu_worker.py:314`).
- Arithmetic from run I's record: phase 3 is 47.4 times the cap (2,370,136 / 50,000); phase 4 is 11.9 times
  (596,382 / 50,000). Phases 1 and 2 are near zero.

### 8.2 How to measure a candidate before a full run (`[GPU]`, the owner's launch, about 30 s each)

The volume gate is the measurement. It samples each phase on the GPU and writes a record even when it refuses.
- **Script:** `scripts/survivor_volume_gate.py`.
- **Params:** run I's `volume_params.json` with `forward_threshold` and `reverse_threshold` set to the candidate, all
  else unchanged (exact values; a range is refused). Sample sizes stay at the cap file's minimum (phase 4 is 4x by
  default, which covers run I's whole 268,435,456-seed range).
- **Where:** in run 2's tree after P07 (the gate checks that the cap file is tracked and equal to HEAD in the tree it
  runs in; header "THE RULE").
- **Cost:** run I's four phases took 3.3 + 3.1 + 9.4 + 14.4 s on VM101's 3080 Ti (`volume_gate.log`, this session), plus
  kernel compile. Each probe is a `[GPU]` job; VM101's GPU must hold only `sunshine`.
- **Form (owner runs; one probe per candidate pair):**
```bash
cd $T; FWD="OWNER_VALUE"; REV="OWNER_VALUE"; TAG=f${FWD}_r${REV}   # placeholders: float() stops on them
python3 - "$FWD" "$REV" "$TAG" <<'EOF'
import json, os, sys
T = os.environ["T"]
v = json.load(open("/home/michael/skipsw_run_i/logs/stage4/volume_params.json"))
v["dataset"] = v["dataset"].replace("/home/michael/skipsw_run_i/", T + "/")
v["forward_threshold"], v["reverse_threshold"] = float(sys.argv[1]), float(sys.argv[2])
json.dump(v, open(f"{T}/logs/stage4/volume_probe_{sys.argv[3]}.json", "w"))
EOF
rc=$?; [ "$rc" -eq 0 ] || { echo "placeholder not replaced - STOP"; false; } && \
python3 -u scripts/survivor_volume_gate.py --params @logs/stage4/volume_probe_$TAG.json \
  --record-out logs/stage4/volume_probe_${TAG}_record.json 2>&1 | tee logs/stage4/volume_probe_$TAG.log
/bin/grep -n "projection\|PROCEED\|REFUSE" logs/stage4/volume_probe_$TAG.log
```
- **What it tells:** the projected survivor count per phase at that pair, with a 95% interval. At run I's thresholds
  the projection matched the measured count within 0.03% in phase 3 and exactly in phase 4 (phase 4 samples the whole
  range). That is one data point, at one threshold pair.
- **A note to save probes, UNVERIFIED:** with a 12-draw window a match rate moves in steps of 1/12. If the rate is a
  count over 12, thresholds between two steps give the same survivors. Whether that holds for the hybrid kernels is not
  checked; the record's `effective_threshold` field and the hit counts of two close probes will show it.
- The probe is a load measurement. A survivor count is load, not quality (gate header).

### 8.3 Params for run 2 (P09, params part), once the owner names the pair

```bash
FWD="OWNER_VALUE"; REV="OWNER_VALUE"   # the owner's pair; float() stops on the placeholder
python3 - "$FWD" "$REV" <<'EOF'
import json, os, sys
T, S = os.environ["T"], os.environ["S"]
ri = json.load(open("/home/michael/skipsw_run_i/logs/stage4/params.json"))
p = dict(ri, staging_dir=S, survivor_source="scored", survivors_scored="survivors_with_scores.json",
         warm_start_fwd_thresh=float(sys.argv[1]), warm_start_rev_thresh=float(sys.argv[2]))
json.dump(p, open(f"{T}/logs/stage4/params.json", "w"))
d = {k for k in set(p) | set(ri) if p.get(k) != ri.get(k)}
assert d == {"staging_dir", "survivor_source", "survivors_scored", "warm_start_fwd_thresh", "warm_start_rev_thresh"}, d
print("params = run I + staging + Step 6 keys + thresholds", p["warm_start_fwd_thresh"], p["warm_start_rev_thresh"])
EOF
rc=$?; [ "$rc" -eq 0 ] || { echo "placeholder not replaced - STOP"; false; }
```
Then P10 (it copies the thresholds into the gate params), P11 (the new thresholds change the search record's pins, so
the search digest differs from run 1's; it is a new search in a new tree), then as run 1. In P13 the trial context still
reads `(12, 6695, 0, '["midday"]')`.

### 8.4 What run 1 does and does not tell us for run 2

- **Does:** the measured per-phase totals at 0.30/0.30 on this code (P13 `stripes` lines), against run I's; whether
  Steps 2-6 hand over on about 12,000 rows; Step 2-6 durations at that size; whether the CTs take jobs.
- **Does not:** any count at another threshold; how many bidirectional rows a tighter pair leaves; Step 2-6 timings at
  that size.

### 8.5 What run 2 tests, stated as fact

Tighter thresholds keep fewer survivors. Steps 2-6 in run 2 then score, learn from and vote with a narrower survivor
population than run 1's. Run 2 tests the steps on that narrower population. It is not a comparison of the two
settings by hit rate; neither run makes a hit-rate claim.

---

## 9. Run 3: a real Step 1 search (more than one trial)

### 9.1 What it needs

- **`window_trials` above 1.** It becomes the search's `trials_per_chunk` (`utils/step1_search_ledger.py:298-305`).
  The manifest default is 3 (`agent_manifests/window_optimizer.json:261`, read this session).
- **The pins: two forms. The owner chooses.**
  - **Form 3a: keep all seven pins, `window_trials` > 1.** The search record stays `kind: pinned`. The first trial is the
    pinned one; later trials are sampled from the live bounds (`utils/step1_search_ledger.py:154-160`, `:237-249`;
    `docs/TB_RULING_RUN4_ROUTING_AND_PINNED_GEOMETRY.md:121`). The launcher accepts it (it needs all seven pins,
    `~/skipsw_launch_i.sh:100-106`).
  - **Form 3b: drop all seven `warm_start_*` pins.** The record is `kind: bounds` (`:217-219`). Pins are all seven or
    none (`:196-198`; TB ruling `:124`). **The run I launcher refuses these params as written**: `STAGE 4 REFUSED: params
    lack [...]` (`~/skipsw_launch_i.sh:100-106`). A run copy would need that check changed: an edit to the launch path,
    the owner's decision.
- **The bounds a sampled trial draws from** (`distributed_config.json` `search_bounds`, read this session): window size
  6-50 (default 12), offset 0-100, skip_min 0-10, skip_max 10-250, thresholds 0.30-0.75 each. The offset bound does not
  include run I's anchor 6695. How a sampled offset maps to a window anchor is UNVERIFIED here.
- **A new Step 1 search record**, opened by P11 in run 3's tree. `deliver_skip_range true` with sampled skip bounds is
  checked at open (`utils/step1_search_ledger.py:237-249`); skip_max up to 250 is inside 0..255.
- P11's pinned-shape assertions apply to form 3a only; for 3b the block prints `kind bounds` and checks the switch.

### 9.2 Expected unknowns (all UNVERIFIED)

| # | Unknown | Why it matters | Evidence |
|---|---|---|---|
| U-34 | **Do the miner workers serve trial 2?** By reading, the coordinator sends every worker a shutdown frame at the end of `serve_trial` (`miner/range_miner_coordinator.py:9443`, `:10706-10710`), and the launcher releases the parked fleet once (`~/skipsw_launch_i.sh:521-531`, one release per launch). Whether anything relaunches or re-registers workers for trial 2 is not checked | If not, trial 2 has no fleet. **Settle by reading before run 3** (an agent, read-only) | code lines named |
| U-35 | Duration | Run I's one trial took 3 min 22 s of Step 1. N trials is at least N times that if the fleet serves each; sampled windows and skip ranges change the load | `gate12_20261126_145405.log:17` to `:359` |
| U-36 | Survivor volume per sampled trial | Window size down to 6, skip_max up to 250, thresholds down to 0.30 can give far more than run I's load. Not measured | bounds above |
| U-37 | The cap | The gate takes exact values only; it cannot gate a sampled search. Form 3a's pinned trial can be gated (P10); the sampled trials cannot. The owner decides how the cap applies to run 3 | gate header "a range is refused" |
| U-38 | Which trial Step 1 publishes, and on what score | Steps 2-6 learn from that one trial's survivors | not read this session |
| U-39 | Step 1 timeout | Step 1 has no WATCHER timeout (`{1: 0}`, `agents/watcher_agent.py:4242`) | — |

### 9.3 Params for run 3

Not written. They wait for the owner's choice of form, `window_trials`, and how the cap applies, and for U-34 to be
settled. Run 3's params must pass P09's launcher check, or the launcher change for form 3b must be decided first.

---

## 10. Stop conditions and aborts

**Before launch:** the list on page one.

**During a run** (every WATCHER command carries `PYTHONPATH=.`, D1)

| When | Do | Leaves |
|---|---|---|
| Launcher still in its gates (no `watcher pid=` in `launcher.out`) | `kill $(cat $T/logs/stage4/launcher.pid)`. Check with `ps -o pid,args -p $(cat $T/logs/stage4/launcher.pid)` that it named `bash /home/michael/run06..._launch_....sh`; then the fleet kill | Parked workers until killed or their 900 s release deadline |
| Between steps | `cd $T && PYTHONPATH=. python3 agents/watcher_agent.py --halt "run06$R stopped by owner"` (checked before each step, `agents/watcher_agent.py:3384-3386`) | Halt flag `/tmp/agent_halt` blocking every later WATCHER run until the owner clears it (`PYTHONPATH=. python3 agents/watcher_agent.py --clear-halt`) |
| Inside Step 1, or the launcher printed `COORDINATOR NEVER BOUND` (s76r row 22) | `kill -TERM <watcher pid>`; `pkill -TERM -f "[p]ython3 window_optimizer.py"`; then the fleet kill | No generation published; partial ledger in `$S`; the search stays open |
| Inside Step 2 or 3 | `kill -TERM <watcher pid>`; `pkill -TERM -f "[s]cripts_coordinator.py"`; `pkill -TERM -f "[d]istributed_worker.py"`; on the CTs (owner) the same two | Partial results in `$T` and the CT trees; `/dev/shm/prng/step2`, `step3` on VM101 and CTs |
| Inside Step 5 | `kill -TERM <watcher pid>`; `pkill -TERM -f "[m]eta_prediction_optimizer_anti_overfit.py"` | Partial `models/reinforcement/` in `$T`. Do not run Step 6 on it |
| Fleet kill (owner: ssh) | `pkill -f "[r]ange_miner_worker"; for ip in $CTS; do ssh -n michael@$ip 'pkill -f "[r]ange_miner_worker"'; done` | As the launcher's own abort |

`<watcher pid>`: `sed -n 's/.*watcher pid=\([0-9]*\).*/\1/p' $T/logs/stage4/launcher.out`. The `pkill` patterns in the
Step 1, 2-3 and 5 rows name the full script. The fleet-kill row uses `[r]ange_miner_worker`, as the launcher does.

After any stop: run P05's first two lines and `ls /dev/shm/prng`. A WATCHER escalation writes the halt flag by itself
(`agents/watcher_agent.py:1824`). Never clear it as an agent.

**Stop after the run, before the next run:**
- P15b: scored seed set ≠ NPZ seed set, or rows differ (section 3).
- P15c: chunk hashes differ on a CT that ran jobs.
- A WATCHER escalation (halt flag present).
- Any refusal line.

**Refusals, not faults:** `STEP1_DATASET_HASH_MISMATCH`, `DATASET_AUTHORITY_P0_5`, `STEP1_SEARCH_ID_NOT_ROUTED`,
`STAGE 4 REFUSED`, `STEP2 INPUT REFUSED`, `STEP2 SURVIVORS HASH MISMATCH`, `STEP 6 REFUSED`, the rc-2 set-id refusal,
`blocked by HARD preflight failure`, the volume gate's `REFUSE`, and the Step 3 refusals of section 3: the worker's
`off-mode chunk refused (--chunk-sha256)`, `ERROR: [s81b] Step 3 aggregate refused (--step2-apply off)`, and
`STEP3 MERGE REFUSED: N error row(s)` (s83b). Each names its cause. Report it with the line; do not
retry by hand. Never clear a halt flag as an agent.

---

## 11. Between runs

Every item has a read-only check. Run them all before the next run's P07.

| What | Must be | Check (read-only) |
|---|---|---|
| Run tree | **New** (`run06r2_<D>`, `run06r3_<D>`). Never reuse the last run's tree: it is not clean after Step 4 (s76r row 18) and holds the last search | `test ! -e $T && echo NEW` |
| Staging folder | **New and empty**. Never `~/miner_staging` | `test ! -e $S && echo NEW`; the launcher also refuses a non-empty or overlapping one (`~/skipsw_launch_i.sh:110-123`) |
| Launcher copy | **New** (`$L` for this run) | `test ! -e $L && echo NEW` |
| Last run finished | WATCHER and every child exited | P05 first line |
| `/dev/shm/prng` on VM101 and CTs | May be present from the last run; **nothing using it** (B-2). Not removed by this runbook; the preload checks and replaces copies | P04 line 2 + P05 line 1; P02 lists the CT folders |
| Halt flag | **Absent.** If present, the last run escalated: the owner reads why and decides; never cleared by an agent | P05 halt line |
| Port 5700 | **Free** | P05 `ss` line |
| Rigs | **Still in Proxmox**, CTs up, 8 cards, no workers | P02 (owner) |
| CT code | Equal to the landed commit's (P01b deployed before run 1; unchanged since the last P02b, or the difference told to the owner) | P02b (owner) |
| CT `scoring_chunks/` | **Listed and hashed again**: they now hold the last run's chunks with the same names (section 3) | P02c (owner) |
| Agents | **None running** at P12, or S4 in the launcher copy | P05 line 2 |
| VM101 address | Still `.177` | P05 `ip` line |
| Main tree HEAD | Unchanged, or read `git log` before going on | the section-5 names block |
| The last run's evidence | Recorded (6.8) and hashed | `ls /home/michael/run06r<previous n>_<its D>/logs/run06/evidence.sha256` (run it before re-running section 5, or type the old path) |

**Must NOT be touched between runs:** the main tree `~/distributed_prng_analysis` (no edit, no checkout; only
`git worktree add` writes its worktree record, as for run I); `~/miner_staging` and the live miner ledger;
`config_manifests/survivor_volume.cap`; run I's tree, launcher and staging; the last run's tree (kept as evidence).
Removing anything on a CT is a rig write: the owner's act.

---

## 12. What is UNVERIFIED

U-1..U-31, with their current state: sections 4.3 and 4.4. U-32..U-42: section 4.5. The complete list in one place:

| # | Point (short) | Settled by |
|---|---|---|
| U-1 | Rig power and boot state today | P02 (owner) |
| U-2 | Step 0 under WATCHER: runs, ≤ 1 min, P0.5 passes, proceeds | P13 |
| U-3 | Step 1 binds 5700 inside 120 s | 6.6 / launcher.out |
| U-4 | Step 1 on new code with these pins | P13 |
| U-5 | Fresh TRSE context and the pinned trial | P13 |
| U-6 | Volume-gate verdict | P10 |
| U-7 | Survivor count (could be 0) | P13 |
| U-8 | Step 2 duration vs 120 min | P15 log times |
| U-9 | Remote jobs to down bare-metal IPs | No longer applies (O-6) |
| U-10 | B16 main-tree chunks | MOOT for localhost (B16 closed); remote side = U-32 (fixed in code) |
| U-11 | Preflight ramdisk auto-remediation | P15 log lines |
| U-12 | `survivors_with_scores.json` shape | Settled by reading (compatible) |
| U-13 | `--no-llm` decisions | Settled (B14) |
| U-14 | `step2_apply` on through WATCHER | Unchanged; keep off (OC-2) |
| U-15 | Steps 2-6 freshness skip | First pass: fresh tree, so none; grep `skipping (output is fresh)` |
| U-16 | Walk-forward `--sieve-window-end-index` | Separate later step |
| U-17 | Step 6 on count-only stubs | Handled by OC-6 |
| U-18 | The single 0-6 launch | These runs |
| U-19 | Netconsole sender state | P03 |
| U-20 | Rig GPU fault leads L-6, L-7 | P14, LEADS.md |
| U-21 | Step 5 run time: up to 3 health-retry runs, each up to 360 min (`watcher_policies.json:134`) | P16 log times |
| U-22 | Steps 4 and 6 under WATCHER | P16 |
| U-23 | Step 1 dataset precheck on a real launch; Step 6 on OpenCL | P13, P16 |
| U-24 | Preload `ssh` wait on a dead CT | P15 log times |
| U-25 | CT worker code versions | P01b + P02b (owner), then P15 |
| U-26 | LightGBM OpenCL context on VM101's card | `nvidia-smi` during Step 6 (owner) |
| U-27 | All 24 miner workers exit after Step 1 | P14 |
| U-28 | Step 2-3 durations on the CTs | P15 log times |
| U-29 | Winner copy keeps checkpoint and digest matched | P16: no `STEP 6 REFUSED` |
| U-30 | Step 6 scored route end to end | P16 |
| U-31 | Rerun of Step 2/3 in the same tree after a stop | Do not rerun without the owner |
| U-32 | Off-arm stale chunk scored (mechanism CONFIRMED; fixed in code, landed before run 1) | P01b, P15b, P15c |
| U-33 | Launcher `[r]ange_miner_worker` pattern vs agent argv | Measured 2026-12-03: does not match the default api-agent argv; P05 line 2 |
| U-34 | Miner workers serving trial 2 | Read: no (agent s86r); run 3 needs new launch code |
| U-35..U-39 | Run 3 unknowns | Run 3 or reading |
| U-40 | Gate projection at other thresholds | Run-2 P13 vs its P10 record |
| U-41 | 1/12 threshold steps in the hybrid rate | Two close probes |
| U-42 | CT scorer CUDA (ROCm torch) vs CPU | CT job logs (owner) |

---

## 13. Checks run for this runbook (2026-12-03, read-only; agent s78d)

- Read in full: s75d's runbook, s76r's report, s77d's runbook and READY note, the 2026-12-01 runbook, CLAUDE.md,
  AGENTS.md, `OWNER_RULING_step06_three_runs_20261203.txt`, `OWNER_RULING_rig6600_amdgpu_loadfile_20261201.txt`.
- Code at `aa29a31` (this worktree), read this session: `agents/watcher_agent.py` (`:75`, `:362`, `:460-479`, `:501`,
  `:803-818`, `:821-900`, `:898-913`, `:971-1003`, `:1824`, `:2112-2130`, `:2206-2216`, `:2221-2227`, `:2278`,
  `:2404`, `:2441-2455`, `:2560-2580`, `:3099-3139`, `:3157-3158`, `:3168-3178`, `:3230-3236`, `:3384-3386`,
  `:4102-4107`, `:4222-4232`, `:4242`); `prediction_generator.py` (`:140`, `:148-175`, `:208`, `:282-315`, `:425-488`,
  `:1152-1164`, `:1185-1201`, `:1251-1278`, `:1553-1563`, `:1688-1700`, `:1744`, `:1751-1777`);
  `meta_prediction_optimizer_anti_overfit.py` (`:304-306`, `:395-403`, `:465-469`, `:1438-1446`, `:3163-3170`,
  `:3483-3487`); `train_single_trial.py` (`:262`, `:360`, `:441`); `training_diagnostics.py:286-291`;
  `survivor_scorer.py:203`; `sieve_gpu_worker.py:314`; `run_scorer_meta_optimizer.sh` (`:20-30`, `:67-100`,
  `:110-132`, `:140-145`, `:219-231`, `:253-266`, `:277-281`, `:314-318`, `:334-338`, `:347-405`);
  `run_step3_full_scoring.sh` (`:116-138`, `:185-191`, `:194-198`, `:237-240`, `:276-280`, `:404-448`, `:494-524`,
  `:552-580`, `:666-682`, `:698-713`, `:796-808`); `generate_step3_scoring_jobs.py` (`:130-140`, `:154-158`,
  `:228-250`, `:258-266`); `full_scoring_worker.py` (`:638-650`, `:705-712`); `scripts_coordinator.py` (`:311-315`,
  `:384-388`, `:496-520`, `:549-576`, `:577-598`, `:964-970`, `:1080-1084`, `:1230-1274`, `:1304-1308`,
  `:1334-1338`, `:1491-1497`); `ramdisk_preload.sh` (`:14-32`, `:33-68`, `:70-80`, `:92-119`, `:149-164`,
  `:194-212`, `:222-265`); `step23_endpoints.py` (`:14-22`, `:38-44`, `:80-94`, `:108-124`, `:160-165`, `:263`);
  `miner/range_miner_coordinator.py` (`:9443`, `:10690-10715`); `miner/range_miner_worker.py` (`:90`, `:1741-1755`,
  `:2882-2891`); `utils/step1_search_ledger.py` (`:87-97`, `:154-160`, `:194-220`, `:235-258`, `:298-305`,
  `:359-374`); `window_optimizer.py` (`:68-93`, `:746-752`, `:966`, `:1268`, `:1295-1322`, `:2213`);
  `preflight_check.py` (`:272-276`, `:373-380`, `:603-612`); `scripts/survivor_volume_gate.py` (header, `--help`);
  `config_manifests/survivor_volume.cap`; `scripts/gate12_parity_gate.py` `GOVERNED_FILES` (read with `ast`);
  `distributed_config.json` (nodes, `search_bounds`); the manifests (dataset-key parse, `prediction.json:189-190`,
  `scorer_meta.json` args and `trials: 100`, `window_optimizer.json:261`).
- Docs at `aa29a31`: `TODO_CONSOLIDATED.md:62-63`, `:65-72`, `:153`, `:167-168`, `:390`; `CHAPTER_12_AUDIT.md:26-30`;
  `CHAPTER_7_AUDIT.md:44-47`; `TB_RULING_RUN4_ROUTING_AND_PINNED_GEOMETRY.md:116-126`; `LEADS.md` L-6, L-7;
  `RUNBOOK_NETCONSOLE_REARM.md` (log path `logs/netconsole_all_rigs.log`); `RUNBOOK_RUN_I_20261123.md:146-150`;
  `VERIFY_STEP0_6_UNVERIFIED_POINTS_20261201.md` (B7, D5); `docs/drafts/loop_v1/runH_commands/00_base.sh`;
  `scripts/diagnostics/e2e_walk_forward.py` header; `scripts/diagnostics/e2e_grader.py` header and R9.
- Git (this session): `git log -- config_manifests/survivor_volume.cap` (`35f5503`, `7c725c8`); governed diff
  `95fa8fa..aa29a31` empty; 33 commits in that range; `git diff 32335aa aa29a31 -- meta_prediction_optimizer_anti_overfit.py`
  (3 hunks, hash only); `git log -1 -- models/reinforcement/best_model.txt` (`b2a89d8`); `git check-ignore`
  `reinforcement_engine_config.json` (rc 1, not ignored) and `git ls-files` (rc 1, not tracked).
- Run I, read only: `params.json`, `volume_params.json`, `volume_gate.log`, `volume_gate_record.json`,
  `search_open.log` (head), `launcher.pid` and `search_status_after.log` (file times),
  `gate12_20261126_145405.log` (`:17`, `:124`, `:254`, `:267`, `:312`, `:322`, `:346`, `:359`; `:17` 14:55:43 to
  `:359` 14:59:05 is the 3 min 22 s Step 1 duration), the NPZ row count (12,155; count
  only, no value read), the ledger trial context and stripe totals (`?mode=ro&immutable=1`, counts only),
  `.s172_accumulator/skip_delivery_arm` (`trial_range`), `logs/skipsw_session/OWNER_OVERRIDE_runI_cap.txt`.
- `~/skipsw_launch_i.sh`: sha256 (`c8120aef...b879`), lines `:79`, `:84-126`, `:128-134`, `:184-192`, `:255-268`,
  `:370-384`, `:505-553`. Launcher-edit dry check re-run this session, nothing written: S1-S3 and S1-S4 piped to
  `bash -n /dev/stdin` (both OK); `diff` counts 6 and 8; changed lines 79, 259, 510, 521.
- Main tree, read only: HEAD `aa29a31`; `daily3_current.json` `sha256`/`filename`; `sha256sum` of the version file and
  `daily3.json` (all `513648160d356617...68f6`); `df -h` (`/` 409 G free, `/dev/shm` 11 G free); `/dev/shm/prng`
  absent; no `~/run06_*` paths; `ls logs/e2e_session/` (ruling files); the halt path `/tmp/agent_halt`.
- `--help`: `watcher_agent.py` (search CLI, `--halt`, `--clear-halt`), `survivor_volume_gate.py`,
  `extract_miner_bundle.py`.
- Every bash block of this runbook: `bash -n` (26 fenced blocks plus 9 table-cell commands, 35 checks, all OK).
  Every python heredoc: `python3 -c ast` parse (10 blocks, all OK). Counts recorded in
  `READY_RUNBOOK06_SINGLE_20261203.md`.
- Independent check, agent s79x, 2026-12-03: 23 findings, all applied (`CHECK_RUNBOOK06_THREE_RUNS_20261203.md`).
- Not run: any launch, GPU job, ssh, ping, network call, `pgrep`, test suite. No draw value read.

---

**End.** Nothing here was launched. Every launch is the owner's own act, after the owner has been told which GPUs it
uses. Each run is one frozen pass; none is a measurement of the loop; none makes a hit-rate claim.
