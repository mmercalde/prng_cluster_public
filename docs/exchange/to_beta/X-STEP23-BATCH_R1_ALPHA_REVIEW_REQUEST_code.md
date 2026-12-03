# X-STEP23-BATCH R1 — Team Alpha pre-commit code review request

2026-12-02 PST. Step 2-3 fault batch V2 (s57f): B-1 node allow-list, W-2 survivors hash at Step 2 collection,
W-1 `config` + set-id refusal, N-6 mid-copy death, the `LD_LIBRARY_PATH` fix, C5/C1; the WATCHER V2 hand-down
(O-6 automatic, owner ruling); and the R2 proof-fixup test change (s62f). Round 1.

**Thread check.** No existing thread on these subjects: `docs/exchange/LEDGER.md` and `docs/exchange/to_beta/`
have no X-STEP23 or X-HASH entry (checked 2026-12-02 in this worktree; the only "hash" hit is X-ITEM4C R3's
"Hash-keyed on history directory", a different mechanism). Related threads on other subjects:
X-ITEM4-STEP2, X-ITEM4C, X-LL6-BUNDLE, X-BENCHING-SWITCH, X-W2-HOOK, X-W3-BINDING. This thread is new.

Review class: **BEFORE COMMIT**. Coordinator code (`scripts_coordinator.py`, `coordinator.py`), worker code
(`scorer_trial_worker.py`), the Step 2 and Step 3 launch paths and `ramdisk_preload.sh` (CLAUDE.md "Beta
reviews"; `docs/TODO_CONSOLIDATED.md:60` "Beta before commit").

Base: main `d6b4235` (`d6b4235afb8c6c5e517feef090001e995c928f65`).

Candidate: landing folder `/home/michael/tfm_worktrees/_land_step23_v2/` (39 files + FILES.txt, list and
sha256 in its FILES.txt). Built 2026-12-02 by s63b: fresh clone at `d6b4235`, then
`STEP23_BATCH_V2_20261202.patch` (sha256 `22523545e49d956eca6f620d401fa083469a7734a7cb07426a55d6dbff7c4a20`),
then `WATCHER_HANDDOWN_V2_20261202.patch` (sha256 `17da80f28f9adabbf48698cd59867ebcd536bd89ed3d42d7c4f2d480129d3acc`),
then the fixup patch `PROOF_FIXUP_R1_R2_20261202.patch` (sha256 `19528ea402b601720aef1f16dbdf017e37030a62f7ce10f0c6ad62e10ba3b6ab`,
file `tests/test_why_report_flags.py` only). Every file is byte-identical to the proven-green state
(`/mnt/scratch/s63b_build/step23_only` and `/mnt/scratch/s63b_build/tree`; cmp, 0 differences).
**`agents/watcher_agent.py`: owner applies by hand** (V2 patch only). Landing order: this folder first,
`_land_hash_v1/` second (see FILES.txt).

| sha256 | file |
|---|---|
| 3f988a1ee4a05b4560a16923607bce043a9ffdb5214364e0d15ad860d457b53c | agents/watcher_agent.py |
| 7dcb1ad95845767797860e9fe3f3c5aa65299c1353eaea775db07a541fab9b86 | coordinator.py |
| 44a6cd9b1259f4ffabbdf60a462ee9ce3b01ef9df5e3d1028a0cc74fce4a8f37 | ramdisk_preload.sh |
| 8a02f1fe9a20b1477455684da2c678115ecf9b8726ba5ea53143ade84b3121a9 | run_scorer_meta_optimizer.sh |
| e1347a490a52f1999406200468849f8a1c8f370643739a103790adc98d1ca10c | run_step3_full_scoring.sh |
| 07cae2c51db3234cf55c7b11af383866175c495fa42eb2aebb337bc53ab09411 | scorer_trial_worker.py |
| 7ce5d4810d812f21fe96c98566ed8f75237905556b584977b7ed4b362585c89c | scripts_coordinator.py |
| 46b54d0c9cb14ae9fa87db6bdfaf7329192107e94d60edfc3110716c4e9e3c4c | scripts/diagnostics/e2e_step3_selftest.py |
| 08c777030d0cfef09728ec1eb60f56b398923150f552e8d42bdebbf81d2f9785 | step23_endpoints.py |
| 3304a75e907d215283caf8b65a09c2e8cb790c9fa2a252bc7d8e7526a4cb1f09 | tests/test_item4b_input_binding.py |
| 1c0d43ffb89696c57940d73c8ac9d0e2d484d61ec86b71c545e6cb7cbf629718 | tests/test_item4c_history_binding.py |
| 754f3f8b3686f1fa3919b03b74d4866f18b1c3d417211af21f8c96444741538b | tests/test_item4_step2_reach.py |
| 6fde01ef33b484fb83c78d422a5a686de77b0c8d53b499b2e8e001fd8f4e9c76 | tests/test_s43r_ramdisk_dispatch_profile.py |
| 49c951d6bbd7ae91f4bfd94b1a23d8308a521e69e7a769ab2fd70e986399da49 | tests/test_s50c_c5_c1.py |
| ac98ec0ee0a40d5703e29d9e2d4dc5974e2ab9e40fbf773a3ac94b04ed6a2602 | tests/test_s57f_step23_fixup.py |
| 0b2b678871c0efdd301fe833eb2c4196a24cf48a6a701fc567368b1a2dfed437 | tests/test_step23_auto_proof.py |
| c9dd874b44cb66f2389a7d117a17bfaeda6f19119569a5169012bd6aca082381 | tests/test_step23_runtree_endpoints_build.py |
| 2194d7f3ba127c55a18758d84b9296dd9270bdf30d77ee811486ca1f205dfc52 | tests/test_step23_runtree_endpoints_proof.py |
| c527ddd8b00f881b17b0030080d69688020570d2c9bf2d62c8b8e56ed08b8eba | tests/test_step2_b17_results_tree.py |
| 2d304e686f135e3f946f342ae294f784e47224cebe6c1dfd9e59c4df782d7db5 | tests/test_step2_launcher_c1.py |
| ff27205543aede1a8016a3057e661badea05dcbcaf559e9902f9bee5350034dd | tests/test_why_report_flags.py |
| eec6e6fa963a64f8cca881bb27a8e64c20273ac7512ce2907d78e6e250012015 | docs/drafts/step06_v1/ATTACK_STEP23_AUTO_20261202.md |
| 675a2788a8fe9f2198aeaf73245ef1498aa51ab40c90608472d19bfb1aed3277 | docs/drafts/step06_v1/ATTACK_STEP23_BATCH_20261202.md |
| b4f4935572ecd1aef1378b581cd9094dcbf3ea4ef80ff7d76fd3bc8637fa4741 | docs/drafts/step06_v1/ATTACK_STEP23_FAULTS_20261201.md |
| 30ceeae3c55698437b8ed1edd0d4d61e5923ea449466aa566f141083276f742c | docs/drafts/step06_v1/attack_step23_drive_g0_off.py |
| a56d26e72e52e31ad86086cb13ec32b3765f56e57b79fe275991e21fcf35ad7c | docs/drafts/step06_v1/attack_step23_repro.py |
| 4023f421a1c19eb3355b020d4bc2b7d0f11cf2cf82814e922c508f59ef79c78f | docs/drafts/step06_v1/evidence_s45f/s43x_repro.py |
| 80fafa8fc5dd1fc9726918d38e6553eb2fb424088f02032f6e92a0675282bf84 | docs/drafts/step06_v1/evidence_s45f/s45f_mutant_messages.py |
| 0799fccfd1f3f10a80fc5a072b0e98bbd3140455be5435db4dbadc709e18352b | docs/drafts/step06_v1/evidence_s45f/SHA256SUMS |
| c133cc3bd0f81cf9f0f26c0c50ebef76026f86a48c0dce84e0883a0eecc60ebc | docs/drafts/step06_v1/evidence_s54x/s54x_repro.py |
| 0cd17c27d89b388d08e341c4580958dd2d174d8e47ae3435455fec2277f7ff5a | docs/drafts/step06_v1/evidence_s54x/SHA256SUMS |
| c47aebe2fed71faaf3b37a3a08b096cfa69150b3a2a83fd5c5f8a8b22a08efe9 | docs/drafts/step06_v1/evidence_s57f/SHA256SUMS |
| f62d21665af3a761858b9a9d776e6a62727ff812d87b2980cbea81b4f23e3768 | docs/drafts/step06_v1/READY_B17_20261202.md |
| 2993df1214f11fbdf1cd8886911a1f3fae8c2d85d2cb90ab186fff6f751821bd | docs/drafts/step06_v1/READY_RAMDISK_20261202.md |
| de4e593d7ae2c6a6e88494e7feb7f01e4bef185044a55da178e59358694e8948 | docs/drafts/step06_v1/READY_STEP23_AUTO_20261202.md |
| 4354edbab7178c97c3b465caa89191b27b2d1efab2429b21d029592b011ad040 | docs/drafts/step06_v1/READY_STEP23_AUTO_FIXUP_20261202.md |
| 6e57c3c8287efb53eec44c4909c6726a635c44f79d8044eee1c71f84c4f7a71c | docs/drafts/step06_v1/READY_STEP23_BATCH_20261202.md |
| d3a454cbbbc5a26730a15ba8a6e08f4968adb53aef494242f296e9476f9dd59d | docs/drafts/step06_v1/READY_STEP23_FAULTS_20261201.md |
| 71764122fb601a11cff39a36af6637948b54393ace5b5218ec1643f8a3054485 | docs/drafts/step06_v1/READY_STEP23_FIXUP_20261201.md |

The 18 `docs/drafts/step06_v1/` rows are the patch's record copies (the s50c READY, the s54x attack with
`evidence_s54x/`, `evidence_s45f/`, `evidence_s57f/` and the earlier READY/attack records); they are
records, not code under review.

## Owner authority (verbatim, `~/distributed_prng_analysis/logs/e2e_session/`, read only)

- `OWNER_RULING_step23_faults_first_20261201.txt`: "lets fix the two known step 2-3 faults- first."
- `OWNER_RULING_o6_automatic_20261201.txt`: "yes "WATCHER hands its own rig addresses down to Steps 2 and 3,
  so they always match."" (Effect: O-6 becomes automatic; `agents/watcher_agent.py` edit, owner-by-hand file;
  Beta before commit.)
- `OWNER_RULING_step23_default_follow_20261202.txt`: "# 1 yes." (hand runs follow the map default profile.)
- `OWNER_RULING_beta_send_if_green_20261202.txt`: "If the proof comes back all green-send the two Beta review
  requests." Scope: s60p fresh-copy proof all green → Alpha may relay to Beta the hash combined patch and the
  Step 2-3 batch V2, with FOR BETA items A-1..A-4, P2-1, P2-2, A-5, A-6. Status: s60p itself was not green
  (R1, R2). The charged fixup chain (s62f build, s62x attack, s62p fresh-copy rerun) is GREEN (below), and the
  lead ordered these requests on that basis. The relay is the lead's call.
- Related: `OWNER_RULING_b17_ramdisk_same_batch_20261202.txt` (12:14 `LD_LIBRARY_PATH` "YES"; 13:04 B-1
  "lets check the rigs- then this eliminates the issue", W-2 "yes", B-2 to-do line now, fix after the Step 0-6
  run); `OWNER_RULING_file_hash_policy_20261202.txt` (the hash track's own authority, quoted in the hash request).

## Prior record

**Searches run** (2026-12-02, this worktree at `75dc413`, parent of `d6b4235`; `d6b4235` adds only a docs
note). Scope `SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"`,
command `/bin/grep -rli -E <query> $SC`:

| # | Query | Hits (read) |
|---|---|---|
| S1 | `step23\|STEP23\|step 2-3` | `CHAPTER_3_ALIGNMENT_AUDIT.md:1147`, `docs/exchange/to_beta/X-0001_…:27` (the old Brief-I closure STEP23 report — another subject); `PROPOSAL_STRATEGY_ADVISOR_LIFECYCLE_INTEGRATION_v1_0.md:124` ("Step 2-3: Try DeepSeek" — another subject); `docs/TODO_CONSOLIDATED.md:60` (the Step 0-6 blockers B16, O-6, "Beta before commit") |
| S2 | `hash polic\|HASH_POLICY\|Step1DatasetHashMismatch` | no hits in scope (the hash track is uncommitted work; the owed TODO line per open hash item is the lead's, s58h READY) |
| S3 | `LEDGER.md`, `to_beta/` listing | no X-STEP23 / X-HASH thread (see header) |
| S4 | `survivors_sha256\|ramdisk_verified_only\|TFM_STEP23_VERIFIED_NODES` | no hits in scope (uncommitted work only) |
| S5 | owner rulings `logs/e2e_session/` | the five ruling files named above, read in full |

Also read in full this session: `docs/exchange/RELAY_PROTOCOL.md`, `AGENTS.md` §5,
`X-ITEM4C_R3_ALPHA_REVIEW_REQUEST_code.md` (as the form model); s57f `READY_STEP23_BATCH_V2_20261202.md`;
s50c `READY_STEP23_BATCH_20261202.md` and s54x `ATTACK_STEP23_BATCH_20261202.md` (their copies, applied with
the patch in `/mnt/scratch/s63b_build/tree/docs/drafts/step06_v1/`); s60x `ATTACK_LAST_FIXUPS_20261202.md`;
s60p `PROOF_STEP23_AND_HASH_20261202.md`; s62f `READY_PROOF_FIXUP_R1_R2_20261202.md`; s62x
`ATTACK_FIXUP_R1_R2_20261202.md`; s62p `PROOF_FIXUP_RERUN_20261202.md`. Anchors re-checked in the candidate
tree: `ramdisk_preload.sh:147-163,166,200,246-250`; `run_scorer_meta_optimizer.sh:15-21,96,344-361,395-399`;
`run_step3_full_scoring.sh:64-65`; `scripts_coordinator.py:205,214,224,525,556-576,811-823`;
`coordinator.py:2564`; `agents/watcher_agent.py:3099-3138`; `tests/test_why_report_flags.py:520-521,631-638`.

**Labels.**

| Item | Label |
|---|---|
| The fault fixes and the batch design (B-1, W-2, W-1, N-6, LD, C5/C1, option 3) | ALREADY RECORDED (s54x attack; s50c READY; s57f READY; TODO:60; owner rulings 2026-12-01/02). NEW as code |
| WATCHER V2 hand-down (O-6 automatic) | ALREADY RECORDED (owner ruling 2026-12-01). NEW as code |
| s60x A-1..A-6, N1 | ALREADY RECORDED as findings (s60x attack §1, §FOR BETA). Carried here as questions |
| R2 fixup (why-flags V2 allowance) | ALREADY RECORDED as owed (s60p §4 R2); the change itself is NEW (a Beta-reviewed test and an owner-by-hand file's guard) |
| s62x A5 (the allowance is a text multiset) | ALREADY RECORDED (s62x attack). Carried here as a question |
| Proof and rerun results | NEW (measurements) |
| Anything that changes a ruling | None |

**Not searched:** the host beyond the ruling files and this box's scratch trees; ser8 archives; the private
repository; rigs and Proxmox hosts; project files not in the repository; live run state.

## What changed and why (plain words)

1. **B-1, nodes verified by the preload only.** The preload prints `ramdisk_verified_only` (the nodes whose
   ramdisk copies it verified in this run). Step 3 and Step 2 filter their push, dispatch, control and
   collection to those nodes; the coordinator drops any resolved address not in the list; both launch shells
   unset the inherited node cache before sourcing the preload. Why: s54x B-1 measured that a stale same-key
   cache plus a mid-run map edit sent jobs to a node whose ramdisk copy was never checked. The owner's 13:04
   answer, "lets check the rigs- then this eliminates the issue", is read as jobs go only to rigs verified in
   this run.
2. **W-2, survivors hash at collection.** A result whose `survivors_sha256` is not this run's NPZ
   `artifact_sha256` (or is missing) is refused; the run stops, exit 4, in every mode. Why: s54x W-2 — a
   trial scored on another run's survivor bytes could enter the study and the chosen config.
3. **`LD_LIBRARY_PATH`.** The Step 2 shell wraps `source activate` in `set +u` / `set -u`. Why: without the
   variable set (ssh host cmd, cron) the shell died at its first lines; owner 12:14 "YES".
4. **W-1, `config` + handed-down set id refused.** Both shells and the preload refuse, rc 2, before any ssh,
   scp or rm. Why: the `config` addresses are not WATCHER's set (s54x W-1). WATCHER V2 is kept, no V3: the
   inherited pair reaches the child and is refused there, so the WATCHER docstring line "never pass on a
   stale inherited id" holds only when a set is frozen (s57f §4b).
5. **W-3, item 4c mutants re-aimed.** Three retargeted to the G0.b1 scenarios they name, one removed with a
   reason, one left as is; 61 mutants, all killed.
6. **N-6, a rig that dies mid-copy.** The `.ready` removal on the incomplete-copy branch gets `|| true`, so
   the node goes down and the step continues, as chapters 4 and 12 already say.
7. **C5/C1** (s50c): Phase 5 aggregates the folder Phase 4 chose; the preload's node cache is keyed on
   profile and set id.
8. **O-6 automatic (WATCHER V2).** WATCHER hands its frozen set profile and `TFM_RIG_SET_ID` down to Steps
   2-3, so they always match WATCHER's addresses.
9. **R2 fixup.** `tests/test_why_report_flags.py` registers the 44 V2 lines in its argv-builder allowance
   (s60p charged R2: the test diffs `agents/watcher_agent.py` against a base and did not know the new lines).

A default run reaches the same nodes with the same argv. It also now requires each result's
`survivors_sha256` to match the run's NPZ, gets no jobs on nodes whose verification failed, survives an
unset `LD_LIBRARY_PATH`, and stops at rc 2 on `TFM_RIG_PROFILE=config` with a handed-down set id. The on
path (`--step2-apply on`) is **not** filtered by the preload's list: on jobs read no default-name ramdisk
copy (item 4b/4c bind their bytes by hash), and the filter would break two item 4c on-path gates (s57f
§1.3). These are plumbing faults: which nodes Steps 2-3 reach, which results Step 2 accepts, which shells
stop. Nothing here measures TFM's hit rate.

## Evidence

**s57f build, 13 lanes green, each in its own clone** (worktree
`/mnt/scratch/tfm_worktrees/sub/20261202-130449-s57f_step23fix`, logs `logs/s57f/lane_*.log`, git-ignored;
sha256 first 16):

| Suite | Result | Log |
|---|---|---|
| item4 | 80/80 gates | `ae65a297f0d34eec` |
| item4b | 34/34 gates, 30/30 mutants | `4c8c0c3ec0f51258` |
| item4c | 68/68 gates, red-on-base 41/41, mutants 61/61 | `bacea309979d9991` |
| c1 | 22/22 cases, 18/18 mutants killed | `8bee9c8295c17750` |
| step23 build / proof / auto | 73 / 19 / 21 passed | `b298b02dccc2a4a6` `534c6438e2df23f8` `ba5f88f5ec2fb78f` |
| b17 | 16 passed | `1c41e1d53ca8bb5b` |
| s57f (new) | 25 passed | `b153a40c548152d1` |
| s54x repro rerun | 6 runs, table §1.2 | `a283149229b877b6` |
| c2 / prof / s50c / selftest | 10/10+10/10, 2, 8, 18/18 | `8747929f551ef389` `69a5ba78a8ede85a` `a12a44f98a435e19` `bd8f07b6fd7e9509` |

**s54x attack on the first combined build:** BREAK B-1, B-2, W-1, W-2, W-3, N-6 — all fixed in V2 except
B-2 (owner 13:04: to-do line now, fix after the Step 0-6 run).

**s60x attack on V2: no BREAK.** Findings (each in `evidence_s60x/`):
- A-1 WEAK (tests): the Step 3 down-node branch's coordinator variable (`run_step3_full_scoring.sh:496`) has
  no gate; mutant M496 passes s57f's scenario (no down node) and would reach a never-probed `.123`
  (`results/ns.json`). The product holds.
- A-2 WEAK (tests): removing the `set -u` after the activate is not gated (`results/units.json` U1_LD).
- A-3 WEAK (tests): W-2 under `--min-collected` has no gate; mutant MW gives rc 0 and writes the config
  there (`results/c1_w2.json`). The product refuses (rc 4).
- A-4 WEAK (tests): the coordinator's localhost rule (`scripts_coordinator.py:570-574`) has no gate; a
  second layer, the same class as the shell W-1a check (`results/units.json` U2_COORD).
- A-5 WEAK: W-2 hashes one read (`scorer_trial_worker.py:660-665`) and the trial scores a second
  (`:701-702`); a copy replaced in between is scored yet accepted (`results/w2_toctou.json`). Needs B-2;
  narrows B-2, does not close it.
- A-6 WEAK: `TFM_RIG_PROFILE="config "` (trailing space) with a set id: refused rc 2, 0 network calls, but
  the Step 3 shell compares exactly, so on `--step2-apply on` the item 4c binding record is removed before
  the refusal, and the message is step23_endpoints', not the coordinator's (`results/ns.json`).
- N1: an exported `TFM_STEP23_VERIFIED_NODES` filters Step 3 on and every other caller; it only ever drops
  nodes. N2-N8: checked, no finding.

**s60p fresh-copy proof** (worktree `/mnt/scratch/tfm_worktrees/sub/20261202-141227-s60p_freshproof`, logs
`/mnt/scratch/s60p_proof/logs/A_<suite>.log`, sha256 in `evidence_s60p/LOG_SHA256SUMS.txt`). Group 1 all
green on A: item4 80/80 (`477b7af08bb85cc7`), item4b 34/34+30/30, item4c 68/68+41/41+61/61, c1 22/22+18/18
(`8982c0a7f782baa1`), step23 build 73 (`830000946aadb28e`), auto 21 (`36e0738ecec82c88`), b17 16
(`fb91fd44e940a562`), s57f 25 (`186180451dfbf526`). **R2:** `test_why_report_flags.py` red on A, 1 failed
(`A_why_report_flags.log` `23fcf32345c0bfb1`; the WATCHER V2 44 lines unknown to the test), green on B
(`B_why_report_flags.log`). NOT GREEN overall.

**Pre-existing reds (status, not findings):** P1 `test_s172_miner_seed_start.py` G-E2E red at load ~115,
passes at load ~19. P2 dataset-authority suites red in a fresh clone without the git-ignored `daily3*.json`
files; green with them (A and B). P3 `test_registry_ll_register.py::test_ll_argv_behaviour` red on clean
`d6b4235` (was green at `883f39d`). P4 root `test_prediction_generator.py` 12 failures, recorded
`TODO_CONSOLIDATED.md:48`. P5 `test_loop_entry_replay.py` 10/12 (E09, E28 `NOT_BUILT`, owner 2026-11-30;
M_E43G_JOURNAL survives). P6 `test_pwc_backup_stage3.py` 9/14 gates, 12/28 mutants, stale anchors, identical
on clean. All six are red on clean `d6b4235` too.

**s62f fixup (R2), tests only, green:** patched `test_why_report_flags.py` 32 passed (`logs/s62f_why_flags_patched.log`
`ed47d8a7…eea994`); `why_flags_mutants.py` 25/25 (`dddbb7b4…86d4a2ff`); clean-tree inert run 32 passed
(`85c0e6b5…c7416e`).

**s62x attack on the fixup: no BREAK.** A5 WEAK: the allowance compares the 44 lines as a text multiset,
order and position unchecked — reordered or dead-code edits of the V2 lines pass
`test_argv_builders_unchanged`, and are caught by h1/h1b in `test_step23_runtree_endpoints_build.py`
(`r2_summary.log` `25c76c1f…02f3`, `r2_behaviour.log` `6c2ee2a8…60ce`). Controls R2d-R2g fail as designed.

**s62p fresh-copy rerun: GREEN** (logs `/mnt/scratch/s62p_proof/logs/`). A = `d6b4235` + 3 patches + fixup,
B = clean. `test_why_report_flags.py` A 32 passed (`b0095116…d8020f`) / B 32 passed (`d3a918b4…65b1ab`);
`why_flags_mutants.py` 25/25 both, logs byte-identical (`cffd934e…4b60`);
`test_ll6_inference_bundle.py` A 14/14+13/13 (`feb2b778…8897d`) / B 14/14+13/13 (`16b8e3b7…23f2ae`).

**UNVERIFIED without the fleet** (no ssh, rig or GPU was used anywhere): real ssh/scp to `.122/.156/.164`
and the real sha256 probe; the real worker's `survivors_sha256` on a CT; real paramiko collection with
`only_hosts`; a real rig dying mid-copy; a real WATCHER Step 2/3 run with V2; the ROCm path for a re-pointed
node after the allow-list filter.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS
EVIDENCE`. Yardstick: these are plumbing gates; nothing here measures TFM's hit rate against `k/1000`.

- **Q1 (FOR BETA 1).** s43r's two redefined item 4c gates, now
  `RD.refresh_remote_headroom_stale_node_left_out` and `RD.refresh_watcher_partial_remote_node_left_out`
  (`tests/test_item4c_history_binding.py:1081-1082`): the WARNING names the stale node, it runs no job,
  localhost holds the new bytes, and the off aggregate equals the baseline's noskip aggregate. Any objection?
- **Q2 (FOR BETA 2, s60x N8).** The re-aimed item 4c mutants (61, all killed): three retargeted to the
  G0.b1 scenarios they name, `CM_ready_rm_local_back_watcher` removed with its reason (no WATCHER-partial
  scenario exists for localhost), `CM_ready_rm_both_back_noskip` left as s43r had it. s60x N8 adds: one
  entry duplicates another in effect, and `CM_ready_rm_both_back_headroom` kills via its `RM_REMOTE` half
  only. Acceptable for this commit, or must the list be reworked first?
- **Q3 (FOR BETA 3).** The on path is not filtered by the preload's verified list (Alpha call, s57f §1.3:
  on jobs read no default-name ramdisk copy; the filter broke two item 4c on-path gates). Agree it stays
  unfiltered for this commit?
- **Q4 (FOR BETA 4).** s43b's pin: exit 5 on a localhost `worker_sha256` mismatch, rig hashes only recorded.
  W-2 now also enforces every result's `survivors_sha256` at collection. Any objection?
- **Q5 (FOR BETA 5, s60x A-6).** `config` + handed-down set id is refused in both shells and the preload
  (exact string compare), while the Python side strips the value. s60x A-6: `TFM_RIG_PROFILE="config "`
  with a set id is still refused rc 2 with 0 network calls, but on `--step2-apply on` the Step 3 shell
  removes the item 4c binding record before the refusal, and the ERROR is step23_endpoints', not the
  coordinator's. Acceptable for this commit, or must the shells strip before comparing?
- **Q6 (FOR BETA 6).** s42a's W5b refusal (rc 2, `--allow-unmapped-local-paths`), an Alpha call, not an
  owner ruling. Any objection?
- **Q7 (FOR BETA 7).** The clash resolution, C5 and C1 as built; option 3 makes C1's same-key cache unused
  by the two launch shells (they unset the inherited node cache before sourcing the preload), while anyone
  sourcing the preload directly still uses it. Any objection?
- **Q8 (FOR BETA 8).** Attack coverage: s54x attacked the first combined build (BREAKs fixed in V2); s60x
  attacked this V2 (no BREAK); s62x attacked the fixup (no BREAK). Sufficient?
- **Q9 (FOR BETA 9, s60x A-4).** The coordinator-side allow-list: env name `TFM_STEP23_VERIFIED_NODES`, a
  verified list without a configured localhost raises `LocalTreeError` (rc 2), unset = no filter for other
  callers (`scripts_coordinator.py:556-576`). A-4: the localhost rule has no gate of its own (a second
  layer behind the preload's guard). Carry it as a recorded follow-up, or add the gate before commit?
- **Q10 (FOR BETA 10).** `collect_scorer_results(only_hosts=…)` (`coordinator.py:2564`): Step 2 always
  passes it, every other caller leaves it `None` and behaves as before. Any objection?
- **Q11 (FOR BETA 11, s60x A-3, A-5).** W-2 refuses on any mismatch and stops (exit 4); it does not drop the
  trial and continue under `--min-collected`. A-3: that behavior has no gate (one K-SURV case with
  `--min-collected TRIALS-1` would close it). A-5: the trace hashes one read, the trial scores a second, so
  a copy replaced in between is scored yet accepted; W-2 narrows B-2 and does not close it, and B-2 is
  owner-scheduled for after the Step 0-6 run. Carry both as recorded follow-ups, or must either change
  before commit?
- **Q12 (FOR BETA 12, s60x A-2).** The Step 2 shell's W-1a check is a second layer behind the preload's
  refusal (no distinguishing gate, s57f §4). A-2: the `set -u` restored after the activate is likewise not
  gated (`run_scorer_meta_optimizer.sh:19-21`). Acceptable as recorded?
- **Q13 (s60x A-1).** The Step 3 down-node branch's coordinator variable (`run_step3_full_scoring.sh:496`)
  has no gate; mutant M496 survives s57f's mid-run scenario (which has no down node) and would dispatch to
  a never-probed address. The product holds. Add the missing scenario before commit, or carry it?
- **Q14 (s60x N1).** An exported `TFM_STEP23_VERIFIED_NODES` filters Step 3 on and every other
  `scripts_coordinator.py` caller; it only ever drops nodes, never adds one. Acceptable as documented?
- **Q15 (R2 test change, s62x A5).** `tests/test_why_report_flags.py:520-521,631-638` registers the 44
  WATCHER V2 lines in the argv-builder allowance (checked line-by-line presence, then count −44). s62x A5:
  the allowance compares text as a multiset, so reordered or dead-code edits of the V2 lines pass
  `test_argv_builders_unchanged`; they are caught by h1/h1b in `test_step23_runtree_endpoints_build.py`.
  Acceptable for this commit?
- **Q16 (open).** Anything else that should stop this batch from landing on `d6b4235`, given the owner's
  rulings (faults first; O-6 automatic; default follow), the s60x/s62x attacks without a BREAK, the s62p
  GREEN rerun, and the pre-existing reds P1-P6 stated above?
