# X-WF-GATE-RETRAIN R1 - Alpha review request: CODE review before commit (walk-forward gate, case R retrain try: the older-model arm and its checks)

Written 2026-12-12 from 06:50 PST (`date`) by s309a, Team Alpha (documents only). Packages built by s284a, s296a,
s301a, s302a and s306a. Attacks by s294a, s298a, s304a and s307a, none of whom wrote the code they attacked.
Nothing here measures hit rate. No test in this package grades a real pool.

## Prior record

**Thread check.** `ls docs/exchange/to_beta docs/exchange/from_beta | grep -i 'WF-GATE'` gives nothing. This
thread is new. This is Round 1. The gate itself was reviewed in X-ITEM7-LANE1 (R1 to R4) and its plan in
X-ITEM7-PLAN (R1, R2). The driver's vote path was reviewed in X-E2E-WF-VOTE (R1, closing note R2).

**Searches run** (worktree at main `c832b4f`, 2026-12-12 06:49 PST, `/bin/grep -rl -i`, so `.json` is
included). Scope of each: `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.

| Pattern | Hits |
|---|---|
| `WF-GATE-RETRAIN` | none |
| `U1b`; `older-model arm\|older model arm`; `retrain_arms\|fresh_vs_stale` | `docs/TODO_CONSOLIDATED.md` only (row 7/6, `:145`). Read |
| `signflip_crosscheck_max_blocks` | `docs/TODO_CONSOLIDATED.md:295` (row B75). Read |
| `retrain_block_length`, `retrain_block_tolerance`, `retrain_cadence_draws`, `calibration_real_arm_pools`, `wf_arm_pools` | none |
| `stale checkpoint` | `docs/exchange/from_beta/X-ITEM7-PLAN_R1_BETA_REVIEW.md:63`, `X-ITEM7-PLAN_R2_BETA_REVIEW.md:73` (read); `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md` (file name only: Step 5 training, not the gate) |

Also read: the four Beta reviews of X-ITEM7-LANE1 (positions tables and the rows named below), X-E2E-WF-VOTE R1
(positions) and its R2 closing note (`:35`), `docs/exchange/DEFERRED.md:35`, the owner ruling files named in
"Owner rulings", every READY and ATTACK note of this package (listed under "Attack history").

**Documents that decide, authorise or record the subject**

| Document | What it settles |
|---|---|
| `OWNER_RULING_item7_q8_retrain_20261201.txt` (owner, 2026-12-01 07:33) | Case R = fresh versus stale. The stale arm votes with the winner frozen one origin earlier |
| `OWNER_RULING_item7_v3_d2_retrain_cadence_20261201.txt` (owner, 2026-12-01 10:00) | The try tests ONE cadence. A pass entitles only that cadence |
| `OWNER_RULING_item7_s105a_3q_20261205.txt:4` (owner, ruling 1) | An exact, independent cross-check of the block_signflip p-value |
| `docs/TODO_CONSOLIDATED.md:295` (row B75; owner 2026-12-07 20:34) | Cross-check limit 16 blocks, tolerance 1e-12. Changed to 17 by the owner on 2026-12-12 01:11 (below) |
| `docs/TODO_CONSOLIDATED.md:145` (row 7/6) | The retrain try could not run: the driver refused case R (`e2e_walk_forward.py:1067-1069` on the old base). U1b built by s284a, unlanded |
| `docs/exchange/from_beta/X-ITEM7-PLAN_R2_BETA_REVIEW.md:38`, `:73` (Q5, OBJECTION LIVE) | Test and entitle the one policy, "including the matched stale checkpoint before the first origin", plus the Chapter 13 due rule, the counted-draw clock and restart handling |
| `docs/exchange/from_beta/X-ITEM7-LANE1_R2_BETA_REVIEW.md:15`, `:21` (Q1, OBJECTION THEORETICAL; `DEFERRED.md:35`) | Calibration reads unpinned real-arm pool bytes once the config names that input |
| `docs/exchange/to_beta/X-E2E-WF-VOTE_R2_ALPHA_CLOSING_NOTE.md:35` | The abbreviation class: an abbreviated option got past the driver. Fixed there with `allow_abbrev=False` |
| `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:717-806` | The five rulings this package carries out (quoted below) |

**Labels for each item this request raises**

| Item | Label |
|---|---|
| Older-model arm, lag 1, warm-up origin (s284a) | ALREADY RECORDED (q8; Beta X-ITEM7-PLAN R2 Q5 "matched stale checkpoint"; row 7/6) |
| Cadence tied to the blocks actually cut, tolerance 6, cadence 300 | ALREADY RECORDED (owner 19:37, 20:52, 23:14; d2) |
| Case S at block length 600, case R at 300 with its own setting | ALREADY RECORDED (owner 01:11) |
| Cross-check limit 17 | CHANGES A RULING (row B75's 16). The owner made that change at 01:11. Row B75 still says 16 |
| C4 fix (crash re-check runs every case R check) | ALREADY RECORDED (`ATTACK_s304a.md` C4; owner 01:11) |
| Abbreviation and doubled-flag refusals in the driver and gate (s294a F2, s298a B2) | Class ALREADY RECORDED (X-E2E-WF-VOTE R2 `:35`). This instance NEW |
| Calibration-pools producer and its dataset binding; the gate's record check on the pools file (s294a F6, s298a B3-B5) | NEW. Touches Beta's THEORETICAL objection X-ITEM7-LANE1 R2 Q1 (Q6 below) |
| Open limits C2, C3, L1, L2 | C2, C3: ALREADY RECORDED (`ATTACK_s304a.md`). L1, L2: NEW (`ATTACK_s307a.md`) |
| The Chapter 13 half of X-ITEM7-PLAN R2 Q5 (due rule, cooldown, restart of the counter) | ALREADY RECORDED. NOT addressed by this package. Apply stays off |

**Not searched:** the host, ser8 archives, the private repository, project files that are not in the
repository, the live gate state `/home/michael/tfm_gate_state`. Agent worktrees s299a, s303a and s305a were not
read: their briefs name other lanes (one-dataset re-attack; B136 build and its attack).

## Request

- **Review class:** BEFORE COMMIT. The walk-forward gate's declare and run path, the gate-result format, and the
  driver of a counted try.
- **Base commit:** `c832b4fc0689bf0919f3a684183a47f3152c6087` (`c832b4f`, main).
- **Where the work is:** `/home/michael/tfm_worktrees/wfgate-20261212`, a clone of `c832b4f` with `package_s306a.diff` applied and uncommitted (27 files, all matching `SHA256SUMS_s306a`). The round records are copied in, untracked: READY and ATTACK notes under `docs/drafts/gate_u1b_20261211/` and the attack test folders under `tests/attack_s294a`, `attack_s298a`, `attack_s304a`, `attack_s307a`. Staged by the lead 2026-12-12 07:30 PST.
- **Package:** `docs/drafts/gate_u1b_20261211/package_s306a.diff`, sha256
  `123f0df024821d27c94f96df8ae698f286a413248ebdeff78bf2c65fa1aee0b3`, 27 files, 4,932 lines. It is s284a + s296a
  + s301a + s302a + s306a in one diff. `git apply --check` is clean on `c832b4f` (checked by s309a, 06:49 PST).
  Per-file hashes: `SHA256SUMS_s306a` (sha256 `300bbe4a280071f1270ed8e8959c4f92534b703dd38e1a1884d2d973b409ff07`).
  s309a ran `sha256sum -c` on it in the s306a worktree: 27 of 27 OK.
- **Hand landing:** no. No file is under `agents/watcher_agent.py`, `gate12_launch.sh`, the parity gate script,
  `miner/` or `agent_manifests/`.
- **Not in the package:** `scripts/walk_forward_gate.py` (the CLI; finding L2 is in it, unchanged from main).

**Files under review (sha256 from `SHA256SUMS_s306a`)**

Code and config:

| File | sha256 |
|---|---|
| `agents/walk_forward_gate.py` | `4575c76e024cb1eb7f0708fcee329557078ceb8bdead58dc69c23163a24914a7` |
| `agents/walk_forward_gate_apply.py` | `f0083ebeb3bcadde8b9e46de9dbf7b504be980f8e1ca0789ba233145e403aff2` |
| `configs/walk_forward_gate.json` | `0344ef927c2b74c89bc065a488c74f57d991959894d784663c1c858b028941c3` |
| `scripts/diagnostics/e2e_walk_forward.py` | `04f1964d8a60c873d59def2725f57619871d5c6c8ec01b1d8bb928a3b4e09b26` |
| `scripts/diagnostics/wf_arm_pools.py` (new) | `e8018c01b26dd065dcf3ff4246a769c8bd57bbc12e51a9954fd6ae4d03d8cce1` |
| `scripts/diagnostics/e2e_wf_retrain_selftest.py` (new) | `e3c89e3db7972852dd1d7fa09e6fdc8e1e5a00bcfecde65e4a12c5306872cd35` |

Tests and fixtures:

| File | sha256 |
|---|---|
| `tests/attack2_item7/test_gate_core.py` | `78349ce348c5e58c7619c32df36574765e131fa03553e46dad2f5dc11e3e8613` |
| `tests/attack2_item7/test_io_apply.py` | `8f3e87c77de5511100deb878978abdc0a502e69e2026d9d943a02204a0ea2576` |
| `tests/fixtures/wf_gate/blind/fake_wf.py` | `6f4530d58a90ddb0ef905b5f8d660462a354621e350752723f5eb78ae4b2ef43` |
| `tests/fixtures/wf_gate/u2/harness.py` | `1564437d15f794e12579e5b52cff41a3ce3b47d382fc9b14521ba8c15db2f492` |
| `tests/test_walk_forward_gate_blind.py` | `58ac49138b67c255d5ef5792b53d42f625fe989220c583ef05d5cc977b77293c` |
| `tests/test_walk_forward_gate_core.py` | `ac5010d650b5d28692366cefa4e4f68716e0c1d90bd94ccbbeb0e8c4fc4b12bb` |
| `tests/test_walk_forward_gate_final3_s105a.py` | `b9e5953591469506f9a22682886deccae1315128cdc9d8a3e3a92a8edd7aa998` |
| `tests/test_walk_forward_gate_stats.py` | `392e81583026b7a59f8ccc83f7be3fd91af77fb7bc84d54ae50be37465154091` |
| `tests/test_walk_forward_gate_crosscheck_s106a.py` | `fdbbb58e83942ef6725a527316b11a9b9e5e0d7dde86716dd745c257f7cfad87` |
| `tests/test_walk_forward_gate_retrain_s284a.py` (new) | `755b3e4a46690006141c17461fc96db4466d1d17e380f0befc3967f8a2c6e292` |
| `tests/test_wf_arm_pools_s284a.py` (new) | `be04136a7bc485379ec5f0f240e77afee6078861948579b2287c721962656ebf` |
| `tests/test_gate_fix_s296a.py` (new) | `3781e795dd62cf53b28a22155c58a48f86403c81852e50981f61c121450cb078` |
| `tests/test_gate_fix_s301a.py` (new) | `65d25b29988ddb58c44415d1be2f9a4061483207b0a18f445710d83c39ae07de` |
| `tests/test_gate_fix_s301a_run.py` (new) | `8b614b9d3e65b98e394e8ee55ed9c6e08d896f28799953105bb08284e9653d12` |
| `tests/test_gate_fix_s302a.py` (new) | `c877cb329eb55f42ec71ef20b359e623223fb3c6e21e09f9114bd7ec321f7f6a` |
| `tests/test_gate_fix_s306a.py` (new) | `6bb0b5a02babd629c98407c036c3e9cb9dbda14ccc4f147ebb3566c9b2eff157` |
| `tests/test_gate_fix_s306a_run.py` (new) | `06400193bbb7796a44ac82809b6e02f7dd88ce080afdcf0e08f7a9ab5ee97122` |
| `tests/attack_s294a/test_attack_s294a.py` (new) | `a91daf495c33b224cf1c618d44f519755641bffba2cda525ef869d6841306906` |
| `tests/attack_s298a/test_attack_s298a.py` (new) | `b14b9e43f35c7fc9c979ba8c996101a9d70cf4484bb26ab2b389931408217176` |
| `tests/attack_s304a/test_attack_s304a.py` (new) | `1261933bbce6ec1a468dac482e84efff512f47be0457573ebb2b1607b3aecdc7` |
| `tests/attack_s304a/test_attack_s304a_run.py` (new) | `aa76f077f72c14c73e13b574f1bf91325526d88abc2a1dcf483874a57ef7fee1` |

Records (not in the diff; in `docs/drafts/gate_u1b_20261211/` of each agent's worktree, staged with the work):
`READY_s284a.md`, `ATTACK_s294a.md`, `READY_s296a.md`, `ATTACK_s298a.md`, `READY_s301a.md`, `READY_s302a.md`,
`ATTACK_s304a.md`, `READY_s306a.md` (the final build), `ATTACK_s307a.md` (the last attack). The s307a attack
test `tests/attack_s307a/test_attack_s307a.py` is not in the package (it holds the two red L1, L2 tests).

Line numbers below are in the package as applied (the s306a worktree), unless another file is named.

## What the package does

`configs/walk_forward_gate.json:6` stays `"apply": "off"`. Nothing the gate decides is applied.

**Case S (the Step 2 off/on try) is unchanged from main in what it runs.**
- `case_cfg(cfg, "S")` returns the config itself (`agents/walk_forward_gate.py:960-990`).
- `wf.base_args` is `["--block-length", "600"]`, byte-identical to main (`configs/walk_forward_gate.json:82`).
- s307a checked, against main's own gate and config: the same slice A and slice B geometry on the real dataset's
  date and session keys (no draw value read), and the same child argv token for token (`ATTACK_s307a.md:71-80`).
- What does differ for case S: the config has new keys, so its sha256 differs; the declaration has one more key,
  `"retrain": null`; the pass record carries `retrain_arms` {requested off, effective off}; the crash re-check of
  a sealed case S PASS runs the same arm check `run_try` runs; the cross-check limit is 17 (case S cuts 8 blocks,
  so nothing changes for it); base_args with a doubled, abbreviated or help flag now refuse before any line.
  Each is stricter or a record, not a behaviour change (`READY_s306a.md:102-114`; `ATTACK_s307a.md:76-80`).

**Case R (the retrain try) is new.** Main could not run it: the driver refused case R after the try was charged
(row 7/6).
1. **The older-model arm** (driver, `scripts/diagnostics/e2e_walk_forward.py`). New `--retrain-arms {off,
   fresh_vs_stale}`, default `off` (`:113`, `:571`). With it on, the fresh arm trains at each origin as before.
   The older arm trains nothing. It votes with the fresh arm's frozen model and scored file of the previous
   origin (lag fixed at 1, ruling q8). A warm-up origin one block before the first is trained only
   (`retrain_warmup :682`). This is the "matched stale checkpoint before the first origin" Beta asked for. Gate
   G28 re-hashes the older model's source and checks it comes from the previous origin; the driver's verifier
   re-checks the checkpoint chain.
2. **Geometry and cadence** (gate). Case R reads its own block length, `wf.retrain_block_length` 300
   (`configs/walk_forward_gate.json:83`), through `case_cfg`, which strips every `--blocks` and `--block-length`
   from base_args and puts in the setting's value. No fallback to 600: a missing or bad setting refuses. At
   declaration, before any journal line, every cut block and the warm-up must lie within
   `retrain_block_tolerance_draws` 6 of `retrain_cadence_draws` 300 (`:59-60`), and the cadence must equal the
   setting. Otherwise `BLOCK_LENGTH_STRAYS` or `CADENCE_MISMATCH`, and no try is spent.
3. **After the run.** The gate checks that the driver ran the older arm with lag 1, that each arm's model origin
   is right, that origin labels are distinct integers, and that the blocks and warm-up actually cut equal the
   declared ones (`_check_retrain_effective :1084`, `_retrain_tested :1144`). Any miss ends the try ERROR.
4. **The records.** The declaration's `retrain` holds the cadence, the block lengths, the tolerance, the largest
   stray, the warm-up block and the setting's name. The pass record and the ENTITLEMENT line name the lengths
   actually tested (d2: only the tested cadence is entitled).
5. **Crash re-check (C4).** `_reverify_sealed_pass` (`:2701`) now calls `_recheck_retrain` (`:2727`, `:2761`).
   It re-derives the case R declaration under the committed config, re-runs every check `run_try` makes, and
   compares the sealed `retrain_arms`. Any failure ends the try ERROR.
6. **Calibration pools** (new `scripts/diagnostics/wf_arm_pools.py`). `calibration-pools` writes the real-arm
   pools file the gate reads, plus a record. It refuses any dataset that holds a record dated inside a protected
   slice (`slice_dates_held :118`), binds the dataset like the gate does (`bind_like_gate :160`), and accepts
   only the committed gate config (`:42`). The gate reads a pools file only with its record beside it and checks
   it (`_real_pools_record :2013`). `distinct-count` prints counts only. No calibration record is made.
7. **Argument checks.** The driver refuses an abbreviated or doubled option in `main` (`check_argv_settings
   :407`). The gate refuses the same in `wf.base_args`, and any help flag, before any line
   (`_check_wf_base_args :1338`).
8. **Cross-check limit** `signflip_crosscheck_max_blocks` 17 (`configs/walk_forward_gate.json:35`). Case R cuts
   17 blocks on each slice, so its exact cross-check runs (2^17 flips).

A case R try still cannot run today. `wf.base_args` names no dataset (`WF_ARGS_INCOMPLETE`), no calibration
record exists for either geometry, and other run-sheet answers are unset (`READY_s306a.md:250-251`).

## Owner rulings carried out (verbatim)

All in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` in the main tree. `logs/` is git-ignored,
so the file exists only there.

- **2026-12-11 19:37** (`:717-724`), on s294a's F1: "F1: (a). Record the actual block lengths the try cuts, refuse
  when they stray from the cadence by more than a tolerance setting, and the pass record names the lengths
  actually tested. Propose the tolerance's starting value with one line of why." Same entry: "Gate test: all six
  in one round, then attack again: yes."
- **2026-12-11 20:52** (`:735-736`): "Tolerance: 6 draws, with cadence 300." (It replaces the 20:29 approval of 5,
  `:732`, which rested on a wrong figure; slice A at 300 cuts 294/296, `READY_s296a.md:111-130`.)
- **2026-12-11 23:14** (`:781-785`): "Gate: yes, a short round sets retrain_cadence_draws to 300 and the block
  length to 300, as ruled at 20:52, then the re-attack."
- **2026-12-12 01:11** (`:787-798`), item 2: "Gate: raise signflip_crosscheck_max_blocks to 17. Case S stays at
  block length 600; case R uses 300. C4 goes in the same fix round, then re-attack." This replaces the
  one-setting reading of 23:14 that s302a built (case S at 300).
- **2026-12-12 06:44** (`:800-811`), item 3: "Gate: send the Beta request through Codex. If Codex flags it, send
  it to Gemini instead; Gemini's completed review counts, as for B123."

Earlier rulings it rests on: q8 and d2 (2026-12-01) and ruling 1 of 2026-12-05, quoted in the table above.

## Attack history

| Round | Agent | Kind | Verdict | What it broke, and what was done |
|---|---|---|---|---|
| 1 | s284a | build | - | Older-model arm, cadence tie, pools producer, distinct count (`READY_s284a.md`) |
| 2 | s294a | attack | **NOT READY** | F1 MEDIUM: the cadence tie checked the flag, not the blocks cut. F2 MEDIUM: a doubled or abbreviated flag got past the before-line checks and spent a try. F6 MEDIUM: the pools tool accepted a grown copy of the reserved dataset. F3-F5 LOW: model origin not read, lag `True` passed as 1, a string crashed instead of refusing (`ATTACK_s294a.md:47-62`) |
| 3 | s296a | build | - | All six fixed in one round (owner 19:37). Tolerance setting added, 5 at first (`READY_s296a.md:46-110`) |
| 4 | s298a | attack | **NOT READY** | B3 MEDIUM: the pools guard accepted a reordered or edited copy of the reserved dataset. B1 LOW: the warm-up block was not recorded or held to the tolerance. B2, B4, B5, B6 LOW: help flag spends a try; any config accepted by the pools tool; pools file read with no record; origin labels not distinct (`ATTACK_s298a.md:49-92`) |
| 5 | s301a | build | - | B1-B6 fixed; tolerance 6 (owner 20:52) (`READY_s301a.md:52-106`) |
| 6 | s302a | build | - | Cadence 300 and block length 300 (owner 23:14), one setting for both cases (`READY_s302a.md:56-127`) |
| 7 | s304a | attack | **NOT READY** | C1 MEDIUM: at 300 every try cut 17 blocks and the owner's exact cross-check (limit 16) stopped running. C4 MEDIUM: the crash re-check counted a case R PASS without the arm and warm-up checks. C2, C3 LOW (open, below) (`ATTACK_s304a.md:61-103`) |
| 8 | s306a | build | - | C1: limit 17 (owner 01:11). Case S back to 600, case R its own setting 300. C4 fixed (`READY_s306a.md:59-143`) |
| 9 | s307a | attack | **READY FOR BETA** | Two LOW: L1 and L2 (below). No HIGH or MEDIUM. Case S matches main; case R reads its block length from one place; strays over 6 refuse; the cross-check runs at 17; C4 holds (`ATTACK_s307a.md:60-142`, `:190-194`) |

No code changed after s307a. s307a's own test file is not in the package.

## Evidence, with its limits

CPU only. No GPU, no rig, no real try. The gate tests use test doubles of the driver (`fake_wf.py`) or the u2
sandbox. The retrain self-test drives the real driver on fixture data, not through a gate try and not from the
committed config. Real-dataset checks used dates and sessions only. **Nothing here measures hit rate.**

Run on the final package, one suite at a time, `--basetemp` inside the agent's worktree:

| Suite | Result | Who |
|---|---|---|
| `tests/test_gate_fix_s306a.py` / `_run.py` | 22 passed / 9 passed | s306a, s307a |
| `tests/test_gate_fix_s302a.py` | 13 passed | s306a, s307a |
| `tests/test_gate_fix_s301a.py` / `_run.py` | 31 / 3 passed | s306a, s307a |
| `tests/test_gate_fix_s296a.py` | 19 passed | s306a, s307a |
| `tests/attack_s294a/…`, `tests/attack_s298a/…` (unchanged) | 9, 12 passed | s306a, s307a |
| `tests/attack_s304a/test_attack_s304a.py` (unchanged) | 5 passed, 4 failed: C3, and the tolerance control [300], [306], [307] (limits below) | s306a, s307a |
| `tests/attack_s304a/test_attack_s304a_run.py` (unchanged) | 4 passed, 1 failed: C2 | s306a, s307a |
| `tests/attack_s307a/test_attack_s307a.py` (not in package) | 24 passed, 2 failed: L1, L2 | s307a |
| `tests/test_walk_forward_gate_retrain_s284a.py`, `tests/test_wf_arm_pools_s284a.py` | 7, 8 passed | s306a, s307a |
| `tests/test_walk_forward_gate_core.py` | 28 passed | s306a, s307a |
| `tests/test_walk_forward_gate_blind.py` | 226 passed | s306a, s307a |
| `tests/test_walk_forward_gate_crosscheck_s106a.py` | 43 passed | s306a, s307a |
| `tests/attack2_item7/test_gate_core.py` | 39 passed, 1 skipped | s307a |
| `tests/attack2_item7/test_io_apply.py` | 16 passed, 1 failed: `test_X3_2_…` (fails on main `c832b4f` too, below) | s306a, s307a |
| `tests/test_walk_forward_gate_apply.py` | 78 passed | s307a |
| `scripts/diagnostics/e2e_wf_retrain_selftest.py` | 25 of 25 gates, exit 0, 364 s | s306a |
| Mutants of the s306a round (K1-K9, config mutants, s302a M1-M7, G1, G2) | all killed | s306a |

**Left for the fresh-copy proof** (full proof: the package touches the gate and driver, `CLAUDE.md` proof rule):
- `tests/test_walk_forward_gate_stats.py` and `tests/test_walk_forward_gate_final3_s105a.py`: both are changed by
  the package and were not run on the final package.
- `tests/test_walk_forward_gate_e2e.py`: s307a's runner killed it at 7 processes. NOT COMPLETED.
- The walk-forward self-test W and G sections (`scripts/diagnostics/e2e_walk_forward_selftest.py`). It covers the
  driver file this package changes. Not run on any round.
- The u2 mutant runner (`tests/fixtures/wf_gate/u2/run_mutants.py`). Not run on the final package.
- The attack3 to attack6 item 7 suites and the fixpass suites.

The proof has not run. Its result is UNAVAILABLE at the time of this request.

## Stated limits

1. **C2 (LOW, open).** `after_try` writes the ENTITLEMENT with the config's cadence at after-try time. It does not
   check it against the declaration. Reproduced: tried at 600, config changed to 300, then a separate `after_try`
   gives a standing entitlement for 300 next to `block_lengths_tested [600, 600]`. `test_once` and `serve` use
   the same config dict right after `run_try`, so only a separate `after_try` call reaches it
   (`ATTACK_s304a.md:68`). Test red.
2. **C3 (LOW, open).** A pools file for fewer blocks than the try's geometry is not refused. Blocks past it get
   empty pools. Unreachable today: `calibration_real_arm_pools` is null (`configs/walk_forward_gate.json:47`).
   It matters more now: case R cuts 17 blocks and case S 8 (`READY_s306a.md:233-236`). Test red.
3. **s307a L1 (LOW, open).** Nothing at declaration ties case R's block count to the cross-check limit. Today it
   holds by arithmetic only: 17 blocks against 17. At block length 280 slice A cuts 18 blocks; the try is
   declared, and at aggregate the cross-check records `run: false` and the try goes on. Same as main for case S.
   Fix if wanted: refuse at declaration (`ATTACK_s307a.md:64`). Test red.
4. **s307a L2 (LOW, open, not in the package's files).** `scripts/walk_forward_gate.py --calibrate` without
   `--blocks` calibrates case S's geometry (8 blocks). A case R try needs its own record. It fails closed:
   records are looked up by geometry, so a case S record never governs a case R try. The cost is a wasted
   calibration run (`ATTACK_s307a.md:65`). Test red.
5. **s304a's tolerance control cannot pass under 01:11.** `test_ctrl_retrain_declared_holds_tolerance_and_cadence`
   fails [300], [306], [307]; [600] passes. It hands `_retrain_declared` the committed `wf`, whose base_args are
   case S's 600. Its [300] and [600] cases then get the same input and expect opposite results. No design passes
   both. The same checks pass through case R's view (`READY_s306a.md:237-245`; confirmed by s307a,
   `ATTACK_s307a.md:128-136`). The file is left unchanged and red, on purpose.
6. **s304a's two C1 tests now pass without testing case R.** They read the committed base_args (case S, 8 blocks).
   Case R's 17-block cross-check is tested in `test_gate_fix_s306a.py` and s307a's control
   (`ATTACK_s307a.md:135-136`).
7. **The u2 sandbox default.** `tests/fixtures/wf_gate/u2/harness.py:162-180` sets case R's block length equal to
   the sandbox's base_args unless a test pins it. Older u2 tests rely on that. Tests of the split pin it. Test-only:
   no production code imports it (`READY_s306a.md:117-121`, `:246-247`; `ATTACK_s307a.md:97-98`).
8. **Calibration records not made.** Case R (17 blocks) and case S (8 blocks) each need their own. None exists, so
   no PASS can promote anything yet (`promotion_requires_calibration` true, `configs/walk_forward_gate.json:48`).
9. **Row B75 still says 16** (`docs/TODO_CONSOLIDATED.md:295`). The 01:11 change needs a line at the next
   master-list pass. An owed record, not a finding.
10. **`tests/attack2_item7/test_io_apply.py::test_X3_2_reconcile_open_try_trusts_unverified_gate_result_pass`
    fails** with `RESERVATION_INVALID`. s307a ran it on clean main `c832b4f` in a shared clone: it fails the same
    way there (`ATTACK_s307a.md:174`). Not this package.
11. **Other limits recorded by the builds.** The pools guard cannot tell a synthetic dataset from an unrelated real
    one, and cannot see slice draws whose dates were all moved (`READY_s296a.md:227-228`, `READY_s301a.md:183-185`).
    The gate does not re-hash the pools record's producer or arms result (`READY_s301a.md:186-189`). A genuine
    sealed case R PASS written by code before s306a would now end ERROR; none exists (`ATTACK_s307a.md:124-126`;
    UNVERIFIED against the live gate state). The retrain self-test says "removed" but leaves read-only files
    (`ATTACK_s294a.md:105`). The 100-distinct-numbers rule is not built (owner's run-sheet
    question). Resume of a crashed driver run was not run (`ATTACK_s294a.md:78-82`).
12. **The Chapter 13 side of X-ITEM7-PLAN R2 Q5 is not in this package.** The due rule, cooldown and counter
    restart are untouched. Apply stays off.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence) · `SUGGESTION` ·
`NEEDS EVIDENCE`.

**Q1. The older arm votes with the right model.** The incumbent at origin i votes with the challenger's frozen
model and scored file of origin i-1, or the warm-up's for the first (driver `retrain_warmup :682`, G28, the
verifier's re-check; gate `_check_retrain_effective :1084`). Is there a path, including a resumed driver run, in
which the older arm votes with any other model and the try still passes?

**Q2. Case S is unchanged.** `case_cfg` gives case S the config itself (`agents/walk_forward_gate.py:960-990`).
The differences from main are listed under "What the package does". Does anything in the package change what a
case S try runs, how it is graded, or when it passes?

**Q3. One tested cadence (d2).** Case R's block length comes only from `wf.retrain_block_length`. Every cut block
and the warm-up must be within 6 of cadence 300 at declaration, and the blocks actually cut must equal the
declared ones after the run. On slice A the farthest block is exactly 6 from 300 (`ATTACK_s307a.md:101-102`).
Do these checks make sure a PASS entitles only the cadence it tested? Is zero margin on slice A acceptable?

**Q4. The cross-check at 17 and L1.** The owner raised the limit to 17 so case R is cross-checked
(`configs/walk_forward_gate.json:35`). Nothing at declaration keeps a case R geometry within it (L1). Is L1 fit to
land as a stated limit, with the fix as its own small change?

**Q5. The crash re-check (C4).** `_recheck_retrain` (`:2761-2785`) re-derives the declaration and re-runs every
case R check before a sealed PASS is counted. Is it complete? Is it right that a sealed case R PASS from older
code ends ERROR rather than PASS?

**Q6. The calibration pools path.** `wf_arm_pools.py` refuses any dataset with a record dated in a protected
slice, binds like the gate, and takes only the committed config. The gate reads the pools file only with a
checked record (`_real_pools_record :2013`). Does this answer your THEORETICAL objection X-ITEM7-LANE1 R2 Q1
(unpinned real-arm pool bytes), in full or in part? Should C3 and L2 be fixed before the first calibration, or
may they stay stated limits while `calibration_real_arm_pools` is null?

**Q7. C2, the entitlement's cadence.** The ENTITLEMENT line takes the cadence from the config at after-try time.
Is C2 fit to land as a stated limit while apply is off? Or does it need the declaration check before commit?

**Q8. Argument checks.** The driver refuses abbreviations and doubled options in `main`
(`check_argv_settings :407`), not with `allow_abbrev=False` as the X-E2E-WF-VOTE fix did. s296a kept `parse_args`
as it was so the unchanged s294a test could run (`READY_s296a.md:68-75`). The gate reads the driver's option list
from its source (`_check_wf_base_args :1338`). Is this sound for every way the gate starts the driver?

**Q9. The test changes.** Pins changed with the rulings (16 to 17; base_args back to 600; cadence 300). s304a's
tolerance control is left red by design (limit 5). The u2 sandbox ties case R's block length to base_args unless
pinned (limit 7). Does any test change weaken a gate, or hide a case R check behind the sandbox default?

**Q10. Evidence before commit.** The stats, final3 and e2e suites, the W/G self-test and the u2 mutant runner run
only in the fresh-copy proof, after this review. Is that acceptable, or do you need any of them before you can
answer Q1 to Q9?

## Not asked

- The cadence (300), the tolerance (6), case S at 600 and the limit 17: the owner decided them.
- Whether the gate should apply anything: apply is off, and switching it on is the owner's later decision.
- The 100-distinct-numbers rule and which survivors a try uses: open run-sheet questions for the owner.
