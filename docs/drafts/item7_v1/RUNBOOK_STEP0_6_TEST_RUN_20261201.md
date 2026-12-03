# RUNBOOK - one Step 0-6 test pass under WATCHER on real data (temporary, one-off) - 2026-12-01

**SUPERSEDED 2026-12-03 by `RUNBOOK_STEP0_6_THREE_RUNS_20261203.md`.** This file was written at `32335aa`. It still holds Steps 3-6 back for a fault fixed in `2b71e40`, and it lacks the Step 6 params. Kept as the record.

**PREPARED, NOT LAUNCHED.** Nothing in this runbook has been run. No run tree, staging directory or launcher
exists (`ls` 2026-12-01: `/home/michael/run06_20261201`, `/home/michael/run06_staging_20261201`,
`/home/michael/run06_launch_20261201.sh` all absent). No GPU, ssh, network or rig was used. Nothing was written
in `~/distributed_prng_analysis`. Written by a Team Alpha agent in worktree
`/mnt/scratch/tfm_worktrees/sub/20261201-104304-s35a_runbook06` at `32335aa`.

Owner's word, 2026-12-01 10:42 PST, verbatim: "Do it." (to: write a temporary, one-off runbook for a single
Step 0-6 test pass under WATCHER on real data; it sits in docs/drafts and changes no code or settings). Record:
`logs/e2e_session/OWNER_RULING_step06_test_runbook_20261201.txt` (main tree, git-ignored).

**Every launch in this runbook is the owner's own act** (CLAUDE.md section 1 rule 3;
`docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md:4-5`, adopted in principle only, nothing built). **Tell the owner
before any GPU run.** GPU use is marked `[GPU]` at each block.

## Prior record

### Searches run (worktree `32335aa`; `/bin/grep` where `.json` matters; read-only)

| # | Command | Scope |
|---|---|---|
| R1 | `/bin/grep -n -i "run root\|run-root\|script_path\|not a run root\|Plan C3"` | `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`; `/bin/grep -rln` same pattern over `docs/exchange` |
| R2 | `/bin/grep -n -i "0->6\|0-6\|end-step 6\|test run"` (with the arrow form) | the same governance set |
| R3 | `/bin/grep -rn -i "main tree.*scorer_trial_results\|scoring_chunks\|REMOTE_BASE\|hardcoded IPs\|192.168.3.120 192.168.3.154"` | `docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/CHAPTER_*AUDIT* docs/drafts/e2e_v1/ docs/drafts/step2_wiring_v1/ docs/drafts/item6_v1/` |
| R4 | `/bin/grep -n -i "netconsole"` | `docs/TODO_CONSOLIDATED.md`; `docs/RUNBOOK_NETCONSOLE_REARM.md` read sections 0-3 |
| R5 | `/bin/grep -n -i "walk.forward\|grader"` | `docs/TODO_CONSOLIDATED.md`; `git ls-files \| grep -i "grade\|walk_forward\|wf_"` |
| R6 | `/bin/grep -rln -i "launch policy\|tell.*owner.*before.*GPU"` | `docs/` (0 hits outside drafts); `docs/drafts/item7_v1/REPORT_GPU_POLICY_FOR_GATE_20261201.md` read (main tree, untracked) |
| R7 | `ls logs/e2e_session/ logs/skipsw_session/` in the main tree, filtered for `item7`, `run_I`, `runI`, `OWNER_GO`; read 6 owner files named below | host, read-only |
| R8 | Read in full: the readiness report (`~/tfm_worktrees/sub/20261201-100356-s34a_step06ready/docs/drafts/item7_v1/REPORT_STEP0_6_TEST_RUN_READINESS_20261201.md`), `docs/drafts/anchor_v1/RUNBOOK_RUN_I_20261123.md`, `~/skipsw_launch_i.sh`, `run_scorer_meta_optimizer.sh`, `run_step3_full_scoring.sh` (launch paths), `config_manifests/survivor_volume.cap`; code read of `agents/watcher_agent.py`, `scripts_coordinator.py`, `coordinator.py:2560-2615`, `generate_scorer_jobs.py`, `generate_step3_scoring_jobs.py`, `preflight_check.py`, `rig_profiles_config.json`, `distributed_config.json`, `scripts/survivor_volume_gate.py` (CLI), `scripts/gate12_parity_gate.py` (`GOVERNED_FILES`), `meta_prediction_optimizer_anti_overfit.py` (vmap guard), `trse_step0.py`, `trse_context_io.py`, the six step manifests | code |
| R9 | Run I records, read-only: `~/skipsw_run_i/logs/stage4/params.json`, `launcher.out`, `volume_gate.log`, `logs/gate12_20261126_145405.log` (no draw value read), `git rev-parse` (`95fa8fa`) | run tree |

### Documents found that decide, authorise, schedule or record this subject

| Document | What it records |
|---|---|
| Readiness report (path in R8), sections 3 (B1-B15) and 4C | The outline of this runbook |
| `docs/drafts/anchor_v1/RUNBOOK_RUN_I_20261123.md` section 3, blocks b01-b18 | The Step 1 launch sequence copied here |
| `~/skipsw_launch_i.sh` (sha256 `c8120aef...b879`) | Run I's launcher, the base of the pass 1 launcher |
| `logs/skipsw_session/OWNER_OVERRIDE_runI_cap.txt` | Run I went past the 50,000 cap "this one time"; cap file unchanged |
| `logs/e2e_session/OWNER_GO_run_I_20261126.txt` | Run I's go (not a go for this run) |
| `logs/e2e_session/OWNER_RULING_step06_test_runbook_20261201.txt` | This runbook's go; the three choices are not ruled one by one |
| `logs/e2e_session/OWNER_RULING_item7_q12_apply_and_gpu_20261201.txt` | GPU policy is the one in the repo |
| `docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md:4-5`; CLAUDE.md section 1 rule 3 | Launches are the owner's |
| `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:93`, `:150-161` (rows 1, 3, 4, 5) | Step 3 main-tree coupling; remote jobs retried on localhost; ramdisk "loaded" by file name only |
| `docs/CHAPTER_3_ALIGNMENT_AUDIT.md:247-251` | Step 2 code push to three hard-coded IPs |
| `run_scorer_meta_optimizer.sh:213-215` (code comment) | Step 2 results are read from and deleted in the main tree's `scorer_trial_results`, "not a run root. ... Plan C3" |
| `docs/TODO_CONSOLIDATED.md:153` | Netconsole re-arm on power-on, three NCPROOF lines before any run: OPEN |
| `docs/TODO_CONSOLIDATED.md:232` | Step 2 through WATCHER never run on current survivors |
| `docs/TODO_CONSOLIDATED.md:57`, `:300` | Item 7 walk-forward gate NOT BUILT; driver `50cd683` exists |
| `docs/RUNBOOK_NETCONSOLE_REARM.md` sections 1-3 | Receiver on VM101 UDP 6667; sender arming on hosts needs root console |
| `docs/drafts/loop_v1/runH_commands/00_base.sh` | The recorded walk-forward command form (section 10) |

### Labels for each item this runbook raises

| Item | Label |
|---|---|
| B1-B15 as used here | **ALREADY RECORDED** (readiness report section 3) |
| Step 1 configuration = run I's | **ALREADY RECORDED** (run I runbook; `OWNER_GO_run_I_20261126.txt`); its use here is OWNER CHOICE OC-1 |
| Cap one-off needed again if the gate refuses | **ALREADY RECORDED** shape (`OWNER_OVERRIDE_runI_cap.txt` covers run I only) |
| B16: Step 3 under WATCHER from a run tree reads the main tree's `scoring_chunks/` and its aggregator looks in the run tree for results written to the main tree | **ALREADY RECORDED** (`MAP_E2E_THIN_PATH_20261122.md:93`, `:158`, row 4). The readiness report does not list it. Its consequence for this runbook (pass 2 cannot run Step 3 under WATCHER in a run tree) is **NEW** |
| B17: Step 2 from a run tree runs its localhost trials in the main tree (code, cwd, results dir) | **ALREADY RECORDED** (`run_scorer_meta_optimizer.sh:213-215`; `MAP_E2E...:158`) |
| B18: Steps 2-3 remote nodes are the bare-metal IPs; under the Proxmox boot their jobs fail and are retried on VM101 one at a time | **ALREADY RECORDED** (`MAP_E2E...:154-156`, rows 1 and 3; readiness B2) |
| The pass 1 launcher edit (3 lines) and the `--start-step 0` bind-wait point | **NEW** (dry-checked here, section 6.1) |
| Not copying `trse_context.json` into the run tree, so Step 0 really runs | **NEW** (a difference from run I; section 3) |
| OC-4 (pass 2 form) and OC-5 (Step 2 trial count) | **NEW** owner choices |
| Anything that changes a ruling | **none**. No **CHANGES A RULING** item |

### Not searched

- The rigs, the Proxmox hosts, their power and boot state, and their deployed files (no ssh, no network).
- The ser8 archives, the private repository, project files outside the repository, session handoffs after
  2026-11-21 (project documents, not in the repo).
- `docs/exchange/` beyond the R1 pattern; `CLAUDE_CODE_REPORT_*` beyond the names.
- No test suite was run. The only checks run are the dry checks in section 6.1 and the read-only `ls`, `df`,
  `sha256sum`, `git diff` and `git log` calls named in this file.

---

## 1. What this is, and what it is not

- **It is** one test pass, Steps 0 to 6, under WATCHER, on real data, in a fresh run tree. It checks that the
  steps run in order and hand their files over.
- **It is one frozen pass.** One window, searched once, trained once. **It is not a measurement of the learning
  loop** (CLAUDE.md, "The learning loop").
- **It does not measure hit rate.** Step 6 writes one pool for the draw after the dataset ends. That pool
  cannot be graded on back draws. A back-draw grade is a separate later step (section 10).
- **It gives no verdict on TFM** (CLAUDE.md, "The yardstick").
- **It is temporary.** It lives in `docs/drafts`. It changes no code, no manifest, no config file and no
  repo default. Every value it sets is a run parameter in the run tree.

### The owner choices

The owner has not ruled these one by one. Each is set to the lead's recommended value. Each line says how to
change it.

| # | Choice | Recommended value | How to change it |
|---|---|---|---|
| OC-1 | Step 1 configuration | **Run I's** params, unchanged except `staging_dir` (read from `~/skipsw_run_i/logs/stage4/params.json`, read only) | Edit the params file in block P06 before P10. Any change also changes the volume-gate params (P09) and the P4/P5 checks (section 6.3) |
| OC-2 | `--step2-apply` | **off**: do not set `step2_apply` (manifest default `null`, `agent_manifests/full_scoring.json`, `reinforcement.json`) | Add `"step2_apply": "on"` to the pass 2 params. On also needs `optimal_scorer_config.pin.json`, which Step 2 writes only with `--step2-config-mode pin` (`run_scorer_meta_optimizer.sh:31-35`), and WATCHER does not pass that flag (Step 2 is positional, `agent_manifests/scorer_meta.json`). So **on is not reachable through WATCHER as written** (UNVERIFIED U-14) |
| OC-3 | WATCHER decisions | **`--no-llm`** (heuristics; `agents/watcher_agent.py:4092-4096`) | Remove `--no-llm` from the pass 1 launcher edit (section 6.1, `S2`) and from the pass 2 command |
| OC-4 | Pass 2 form | **Pass 2a now (Step 2 only); Steps 3-6 under WATCHER held** until a run-root fix for Steps 2-3 lands (B16) | Section 7.4 gives the full Steps 2-6 command. Do not use it before B16 is fixed |
| OC-5 | Step 2 trial count | **100** (manifest default, `scorer_meta.json` `trials`) | Add `"trials": 20` to the pass 2 params. This also sets Step 5's `trials` (Step 5 declares the same key, default 20, so Step 5 is unchanged). Reason to consider it: U-8 |

---

## 2. Preconditions (each with a read-only check)

Paste in one `bash` shell on VM101 as `michael`. These blocks only read. The `ssh` and `ping` lines touch the
network: **the owner runs them**.

**P01: names**
```bash
MAIN=/home/michael/distributed_prng_analysis
COMMIT=$(git -C $MAIN rev-parse HEAD); echo "$COMMIT"      # record it; this runbook was read at 32335aa
T=/home/michael/run06_20261201            # run tree (new)
S=/home/michael/run06_staging_20261201    # staging (new, empty; never ~/miner_staging)
L=/home/michael/run06_launch_20261201.sh  # pass 1 launcher (new)
RI=/home/michael/skipsw_run_i             # run I tree, READ ONLY
LI=/home/michael/skipsw_launch_i.sh       # run I launcher, READ ONLY
SEARCH_START=2147483648; SEARCH_END=2415919104
RSHA=ffb9ffa029c401ce5d80896a4447fcd104e205c8e16a5bbe0a3b26de222bf05d
```
Why: names follow run I b01 (`RUNBOOK_RUN_I_20261123.md:229-243`). The range and the residue digest are run I's
(same file `:20-22`, `:102`).

**P02: fleet power and boot target, against what Steps 1-3 will use (owner runs: network)**
```bash
# WATCHER and Step 1 use the rig profile in rig_profiles_config.json ("default_profile": "proxmox"),
# i.e. the CT100 addresses. Steps 2-3 read distributed_config.json directly: bare-metal .120/.154/.162.
python3 -c "import json;print('rig profile default:', json.load(open('$MAIN/rig_profiles_config.json'))['default_profile'])"
python3 -c "import json;print('Steps 2-3 nodes:', [n['hostname'] for n in json.load(open('$MAIN/distributed_config.json'))['nodes']])"
for ip in 192.168.3.120 192.168.3.154 192.168.3.162; do ping -c1 -W1 $ip >/dev/null && echo "$ip UP - rig is in UBUNTU: STOP" || echo "$ip down (expected under Proxmox)"; done
for ip in 192.168.3.121 192.168.3.155 192.168.3.163; do ping -c1 -W1 $ip >/dev/null && echo "$ip host up (ok)" || echo "$ip host DOWN: STOP"; done
for ip in 192.168.3.122 192.168.3.156 192.168.3.164; do
  ssh -n -o BatchMode=yes -o ConnectTimeout=5 michael@$ip 'hostname; pgrep -af "[r]ange_miner_worker|[p]wc_worker_service|[s]ieve_gpu_worker" || echo "  no workers"; ls /dev/dri | grep -c renderD'
done   # expect rrig6600 / rrig6600b / rrig6600c, no workers, 8 renderD each
```
Why: the check is run I's b02 (`RUNBOOK_RUN_I_20261123.md:250-255`). Under the Proxmox boot the bare-metal IPs
are down **by design** (CLAUDE.md section 3; do not edit `distributed_config.json`). Consequence for pass 2: B18.
The run I launcher kills and releases workers on the CT addresses only (`~/skipsw_launch_i.sh:260-266`,
`:380-382`), so pass 1 needs the Proxmox boot. A rig needs its power button after an outage, and a reboot does
not restore Proxmox (`TFM_SESSION_HANDOFF_20261121.md:140-142`; memory "rigs default-boot to Ubuntu").

**P03: netconsole receiver on VM101 (read-only check; arming is the owner's)**
```bash
ss -lunp | grep 6667 || echo "netconsole receiver NOT listening"
grep -a NCPROOF $MAIN/logs/netconsole_all_rigs.log | tail -3     # three fresh NCPROOF lines, one per host, today
```
Why: `docs/RUNBOOK_NETCONSOLE_REARM.md:36`, `:103`; open row `docs/TODO_CONSOLIDATED.md:153` ("confirm three
NCPROOF lines before any run"). Starting the listener and arming the senders follow that runbook, sections 1-3.
Sender arming needs a root console on each host (no root key auth, same file `:24`). **This runbook does not
decide whether to launch without netconsole. That is the owner's call.**

**P04: disk, shared memory, venv**
```bash
df -h /home /dev/shm | tee /dev/stderr | awk 'NR>1 {print $6, $4}'   # run I used 59 MB run tree + 1.2 MB staging (du, 2026-12-01)
ls /dev/shm/prng 2>/dev/null && echo "WARNING: /dev/shm/prng exists - see B19" || echo "/dev/shm/prng absent (ok)"
source ~/venvs/torch/bin/activate && python3 -c "import sys, numpy, optuna, torch; print(sys.executable, optuna.__version__, torch.__version__)"
```
Why: venv path from CLAUDE.md section 2. `/dev/shm/prng/step{2,3}` is shared by every tree and "loaded" is
decided by file name only (`MAP_E2E...:157`, row 5); it was absent on 2026-12-01 (`ls`).

**P05: nothing else running; no halt flag; GPU free; main-tree Step 2/3 dirs**
```bash
pgrep -af "[w]atcher_agent|[w]indow_optimizer|[r]ange_miner_worker|[p]wc_worker_service|[s]ieve_gpu_worker|[s]cripts_coordinator|[e]2e_walk_forward" || echo "VM101: nothing running (ok)"
HALT=$(cd $MAIN && python3 -c "from agents.safety.kill_switch import KillSwitch; print(KillSwitch().halt_file_path)"); test ! -e "$HALT" && echo "NO HALT FLAG ($HALT)" || echo "HALT FLAG PRESENT: ask the owner, do not clear"
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader   # only sunshine allowed (owner 2026-11-14)
ls $MAIN/scorer_trial_results | wc -l                                    # must be 0 (B17); 0 on 2026-12-01
ss -ltn | grep -c ':5700 ' || true                                       # must be 0: nobody on the coordinator port
test ! -e $T && test ! -e $S && test ! -e $L && echo "RUN06 PATHS FREE"
```
Why: the launcher `pkill`s every `watcher_agent`, `window_optimizer` and `range_miner_worker` on VM101 and on
the CTs (`~/skipsw_launch_i.sh:259-266`). Another session's run would be killed. The halt flag is honoured, never
cleared (`:128-134`). A leftover `trial_*.json` in the main tree is counted as foreign and fails Step 2 with exit 4
(`run_scorer_meta_optimizer.sh:287-298`, read by `coordinator.py:2603-2613`).

**P06: the code to run, against what the rigs hold**
```bash
cd $MAIN
git diff --stat 95fa8fa $COMMIT -- adaptive_thresholds.py execution_set.py hybrid_strategy.py miner/__init__.py \
  miner/dataset_authority.py miner/range_miner_coordinator.py miner/range_miner_protocol.py miner/range_miner_worker.py \
  prng_registry.py sieve_gpu_worker.py | tail -1; echo "(empty = the 10 rig-governed files equal run I's)"
git log --oneline 95fa8fa..$COMMIT | wc -l     # 25 at 32335aa; WATCHER, Step 0 and Step 1 code changed since run I (U-4)
sha256sum $LI | cut -c1-64                     # c8120aefed9d99330ee2124d8774b41ceab70e13b0099cc33cbd6668b641b879
python3 -c "import json;print(json.load(open('$MAIN/daily3_current.json'))['sha256'][:12])"   # 513648160d35 (run I's dataset)
```
Why: the governed list is `scripts/gate12_parity_gate.py` `GOVERNED_FILES`; empty diff at `32335aa` (measured
2026-12-01). Run I ran at `95fa8fa` (`git -C ~/skipsw_run_i rev-parse`). If the governed diff is **not** empty,
the launcher's parity gate refuses until the rigs are redeployed: STOP and tell the owner.

---

## 3. The fresh run tree (owner runs; writes only under `$T` and `$S`, plus git's worktree record)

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
```
Why: run I's b03-b04 (`RUNBOOK_RUN_I_20261123.md:266-282`). **One deliberate difference:** `trse_context.json`
is not copied. Step 0 judges freshness by context identity; a missing output is stale, so Step 0 runs
(`agents/watcher_agent.py:1111-1112`). With the main tree's copy present it would likely be judged fresh and
skipped. Step 0 writes `trse_context.json` and `trse_context_confirmed_windows.json` (`trse_context_io.py:280-284`);
both are git-ignored (`*.json`, `.gitignore:41`), so the clean-tree gates still pass (`git check-ignore`,
2026-12-01). `git worktree add` writes git's own record under `$MAIN/.git/worktrees`, as run I's did.

**P08: provision the dataset to the fleet (owner runs: ssh to the CTs)**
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
Why: run I's b05 (`RUNBOOK_RUN_I_20261123.md:284-302`). Steps 0, 4, 5 and 6 also declare a dataset key and run
the P0.5 fleet check on the CTs before they dispatch (`agents/watcher_agent.py:501`, `:2278`, `:2340`).

**P09: params (OC-1: run I's, staging changed) and the launcher (3 lines changed)**
```bash
python3 - <<'EOF'
import json
ri = json.load(open("/home/michael/skipsw_run_i/logs/stage4/params.json"))
p = dict(ri, staging_dir="/home/michael/run06_staging_20261201")
json.dump(p, open("/home/michael/run06_20261201/logs/stage4/params.json", "w"))
d = {k for k in set(p) | set(ri) if p.get(k) != ri.get(k)}
assert d == {"staging_dir"}, d
print("params = run I + staging_dir only")
EOF
S1='s#^cd /home/michael/skipsw_run_i || exit 1$#cd /home/michael/run06_20261201 || exit 1#'
S2='s#^  --start-step 1 --end-step 1 \\$#  --start-step 0 --end-step 1 --no-llm \\#'
S3='s#^for i in \$(seq 1 40); do ss -ltn#for i in $(seq 1 120); do ss -ltn#'
sed -e "$S1" -e "$S2" -e "$S3" $LI > $L
diff $LI $L | /bin/grep -c '^[<>]'          # must be 6 (3 lines out, 3 lines in)
chmod +x $L && bash -n $L && echo "run06 launcher syntax ok"
```
Why: the launcher reads `logs/stage4/params.json` (`~/skipsw_launch_i.sh:87`) and refuses a non-empty staging dir
or one that overlaps the live one (`:117-123`). The three edits: the `cd` line (`:79`, as run I's b07 did); the
step range (`:510`), plus `--no-llm` (OC-3); the bind wait (`:521`), 40 s to 120 s, because Step 0 now runs
before Step 1 binds the coordinator (section 6.1). `--no-llm` goes on the `--start-step` line so the edit stays
one line; argparse does not care about order.

---

## 4. The survivor-volume gate `[GPU]` (VM101 3080 Ti; tell the owner first)

**P10**
```bash
cd $T
python3 - <<'EOF'
import json
v = json.load(open("/home/michael/skipsw_run_i/logs/stage4/volume_params.json"))
v["dataset"] = v["dataset"].replace("/home/michael/skipsw_run_i/", "/home/michael/run06_20261201/")
json.dump(v, open("/home/michael/run06_20261201/logs/stage4/volume_params.json", "w"))
print("volume params = run I's, dataset path moved to run06")
EOF
python3 -u scripts/survivor_volume_gate.py --params @logs/stage4/volume_params.json \
  --record-out logs/stage4/volume_gate_record.json 2>&1 | tee logs/stage4/volume_gate.log
echo "rc=${PIPESTATUS[0]}"      # 0 = PROCEED; 1 = REFUSE
/bin/grep -n "residue ffb9ffa029c401ce" logs/stage4/volume_gate.log || echo "P1 FAILED: gate sampled a different window - STOP"
/bin/grep -n "PROCEED\|REFUSE" logs/stage4/volume_gate.log
```
Why: run I's b09 (`RUNBOOK_RUN_I_20261123.md:345-357`); CLI `scripts/survivor_volume_gate.py:365-371`; cap
50,000 per phase, `compare: point`, GPU allowlist `sunshine` (`config_manifests/survivor_volume.cap`). Run I's gate
said **REFUSE** (phase 3 projection 2,370,136; phase 4 596,382) and went on a one-off "this one time"
(`OWNER_OVERRIDE_runI_cap.txt`). **That one-off does not cover this run.** If P10 refuses, the owner's own one-off
is needed before P12, with these figures. The cap file is not changed.

---

## 5. Open the Step 1 search (owner runs; writes the run tree's `prng_analysis.db`)

**P11**
```bash
cd "$T" || exit 1
P="$(python3 -c "import json; print(json.dumps(json.load(open('logs/stage4/params.json'))))")" && [ -n "$P" ] || { echo "params read failed - STOP"; exit 1; }
PYTHONPATH=. python3 agents/watcher_agent.py --step1-search-open \
  --search-range-start $SEARCH_START --search-range-end $SEARCH_END \
  --search-reason "<owner's words: Step 0-6 test pass, run I configuration, run06_20261201; owner <date time>>" \
  --params "$P" 2>&1 | tee logs/stage4/search_open.log
PYTHONPATH=. python3 agents/watcher_agent.py --step1-search-status --params "$P" 2>&1 | tee logs/stage4/search_status.log   # a gap at 2147483648
python3 - <<'EOF'
import sqlite3, json
con = sqlite3.connect("file:/home/michael/run06_20261201/prng_analysis.db?mode=ro&immutable=1", uri=True)
rows = con.execute("SELECT search_id, search_space_json FROM step1_search").fetchall(); con.close()
assert len(rows) == 1, len(rows)
sp = json.loads(rows[0][1])
assert sp.get("constant_skip_delivery") == "trial_range", "switch missing - STOP"
assert sp["effective"]["window_anchor"] == 6695 and sp["pins"]["warm_start_offset"] == 6695, "P2 FAILED - STOP"
assert sp["effective"]["sessions"] == ["midday"] and sp["effective"]["window_size"] == 12
print("search", rows[0][0], "P2 PASS")
EOF
```
Why: B3 (no open search, so WATCHER Step 1 would stop clean with `no_open_search`, `agents/watcher_agent.py:3383`).
CLI `:4147-4160`; the search is opened by the operator only (`:4143-4146`). Form and checks are run I's b10
(`RUNBOOK_RUN_I_20261123.md:359-380`). Read with `?mode=ro&immutable=1` (memory "sqlite mode=ro creates WAL
sidecars").

---

## 6. Pass 1: Steps 0-1 `[GPU]` (fleet: 24 rig cards + VM101 gpu0; tell the owner first)

### 6.1 Why this form, and the dry check

- Run I ran `--start-step 1 --end-step 1` through this launcher. The launcher parks the fleet, starts WATCHER,
  waits for port 5700, then releases the fleet (`~/skipsw_launch_i.sh:371-373`, `:509-533`).
- With `--start-step 0`, WATCHER runs Step 0 first: execution-set freeze, preflight, the P0.5 fleet dataset check
  over the CTs, `trse_step0.py`, a heuristic decision, a 1 s pause. Then it runs Step 1, and only Step 1 binds
  port 5700 (`agents/watcher_agent.py:2112-2161`, `:3338-3404`).
- In run I, WATCHER started at 14:55:43 and Step 1's coordinator was set up at 14:55:48-49
  (`~/skipsw_run_i/logs/gate12_20261126_145405.log:9`, `:75-129`). Step 0's extra time is not measured. It is
  capped at 1 minute by WATCHER's Step 0 timeout (`:4198`). The 40 s wait (`~/skipsw_launch_i.sh:521`) could run
  out first, so the edit raises it to 120 s. The wait ends as soon as the port is bound. Parked workers wait up
  to `RELEASE_DEADLINE=900` s (`:371`).
- If Step 0 fails, Step 1 never binds. The launcher then prints `COORDINATOR NEVER BOUND`, kills the parked
  fleet and exits (`:535-541`). Nothing is sieved.
- **Dry check run 2026-12-01 (no file written):** the three `sed` edits of P09 applied to `~/skipsw_launch_i.sh`
  and piped to `bash -n /dev/stdin`: `SYNTAX OK`. `diff` shows exactly lines 79, 510 and 521 changed (6 diff
  lines). `ls` showed `$T`, `$S` and `$L` absent.
- Not dry-checked: anything WATCHER does at run time (U-2, U-3, U-13).

### 6.2 Launch: THE OWNER'S OWN ACT (owner's go required; cap one-off too if P10 refused)

**P12**
```bash
nohup bash $L > $T/logs/stage4/launcher.out 2>&1 &
echo $! > $T/logs/stage4/launcher.pid
```
Why: run I's b11 (`RUNBOOK_RUN_I_20261123.md:382-386`). `nohup`, never `tmux` (CLAUDE.md section 1 rule 3).
Read the log; never `tail -f` (launcher `:552`).

### 6.3 After WATCHER exits: survivors > 0, generation credited, Step 0 ran

**P13**
```bash
cd $T
W=$(sed -n 's/.*watcher pid=[0-9]* -> //p' logs/stage4/launcher.out); echo "WATCHER log: $W"
/bin/grep -n "GATE-12 ABORTED\|COORDINATOR NEVER BOUND\|RELEASE   : WRITTEN" logs/stage4/launcher.out
# Step 0
/bin/grep -n "STEP 0:\|Running Step 0\|Step 0: .*will execute\|Step 0: .*skipping\|DATASET_AUTHORITY_P0_5\|Step 0 failed" $W
ls -la --time-style=+%FT%T trse_context.json trse_context_confirmed_windows.json 2>&1
# Step 1
/bin/grep -n "STEP 1:\|STEP1-SEARCH S7\] credited\|GENERATION PUBLISHED\|S145 COVERAGE\] certified\|STEP1-SEARCH LINK\|NO CREDIT\|INCOMPLETE\|Pipeline execution finished" $W
/bin/grep -n "W12_O\|^Offset:" $W                       # P3: every hit must say 6695; W12_O25 = fallback, STOP
/bin/grep -rln "residue_sha256 mismatch\|ResidueResolutionError\|ResidueVerificationError" $W logs/miner_workers/ && echo "P7 FAILED" || echo "P7: no residue refusal"
python3 - <<'EOF'
import sqlite3
con = sqlite3.connect("file:/home/michael/run06_staging_20261201/miner_ledger.db?mode=ro&immutable=1", uri=True)
ctx = con.execute("SELECT window_size, window_anchor_val, generator_phase, sessions_json, dataset_sha256, residue_sha256 FROM trial_context").fetchall()
st  = con.execute("SELECT phase, family_name, count(*), sum(state='done'), sum(survivors_total) FROM stripes GROUP BY phase, family_name").fetchall()
con.close()
for r in st: print("stripes", r)
assert len(ctx) == 1, ctx
c = ctx[0]
assert (c[0], c[1], c[2], c[3]) == (12, 6695, 0, '["midday"]'), "P4 FAILED - STOP"
assert c[5] == "ffb9ffa029c401ce5d80896a4447fcd104e205c8e16a5bbe0a3b26de222bf05d", "P4 FAILED: residue digest - STOP"
assert c[4].startswith("513648160d35")
print("P4 PASS")
EOF
python3 - <<'EOF'
import numpy as np, os
p = "/home/michael/run06_20261201/bidirectional_survivors_binary.npz"
print("symlink ->", os.readlink(p))
with np.load(p, allow_pickle=False) as z:
    n = len(z["seeds"]); print("bidirectional rows:", n)
    print("offset values:", sorted(set(z["offset"].tolist())) if n else "n/a")
print("SURVIVORS > 0" if n > 0 else "ZERO ROWS: pass 2 has nothing to score - STOP (a 0 is a result, not a failure)")
EOF
P="$(python3 -c "import json; print(json.dumps(json.load(open('logs/stage4/params.json'))))")"
PYTHONPATH=. python3 agents/watcher_agent.py --step1-search-status --params "$P" 2>&1 | tee logs/stage4/search_status_after.log   # search_complete
cat .s172_accumulator/skip_delivery_arm                     # trial_range
tail -3 watcher_decisions.jsonl | cut -c1-300               # one row per step: step, action (B14)
```
Why: run I's b12 (`RUNBOOK_RUN_I_20261123.md:388-418`). P4 is the deciding line for the window
(`:199`). Survivors > 0: the NPZ row count; run I had 12,155 (`~/skipsw_run_i/logs/gate12_20261126_145405.log:312`).
"Credited": the `STEP1-SEARCH S7] credited` line (same log `:310`) and `search_complete` in the status.
B4: with 0 rows, Steps 2-6 have nothing to work on (`NOTE_STEP2_INPUT_AND_ZERO_BIDIRECTIONAL_20261122.md`).
The script prints counts and the `offset` value only. It prints no draw value.

**P14: post-run fleet state (owner runs: ssh)** - run I's b18 rig loop, CT addresses
(`RUNBOOK_RUN_I_20261123.md:494-503`). Write it to `$T/logs/stage4/rigs_after.txt`. Then confirm
`pgrep -af "[w]atcher_agent|[w]indow_optimizer|[r]ange_miner_worker"` prints nothing on VM101.

### 6.4 Stop and abort, pass 1

| When | Do | Leaves |
|---|---|---|
| Before P12 | Nothing to stop. Remove `$T` with `git -C $MAIN worktree remove $T` and `$S` with `rmdir $S` if wanted (owner) | Nothing |
| Launcher still in its gates (before `watcher pid=` appears in `launcher.out`) | `kill $(cat $T/logs/stage4/launcher.pid)`; then the fleet kill below | Parked workers until killed or until their 900 s release deadline |
| WATCHER running, before Step 1 | `cd $T && python3 agents/watcher_agent.py --halt "run06 pass 1 stopped by owner"`. WATCHER checks the halt flag at the top of each step (`agents/watcher_agent.py:3340`), so it stops before Step 1 | **A halt flag at `/tmp/agent_halt`** that blocks every later WATCHER run on VM101 until the owner clears it (`--clear-halt`, `:4202-4204`) |
| WATCHER inside Step 1 | `kill -TERM <watcher pid from launcher.out>`; `pkill -TERM -f "[w]indow_optimizer.py"`; then the fleet kill | No generation published (publication is the last act of Step 1). Partial staging ledger in `$S`. The search stays open with its gap |
| Fleet kill (owner: ssh) | `pkill -f "[r]ange_miner_worker"; for ip in 192.168.3.122 192.168.3.156 192.168.3.164; do ssh -n michael@$ip 'pkill -f "[r]ange_miner_worker"'; done` | As the launcher's own abort (`~/skipsw_launch_i.sh:379-382`) |

After any abort: run P05's first two lines. A WATCHER escalation also writes the halt flag by itself
(`agents/watcher_agent.py:1823`). Never clear it as an agent. The owner decides.

---

## 7. Pass 2: Steps 2-6 (held in part: OC-4)

### 7.1 What blocks a plain Steps 2-6 pass in a run tree (facts from code reading)

- **B16, Step 3.** `run_step3_full_scoring.sh` sends chunk paths under `/home/michael/distributed_prng_analysis`
  (`REMOTE_BASE`, `:149`; `generate_step3_scoring_jobs.py:155`, `:239`). `scripts_coordinator.py` runs localhost
  jobs with `cwd` = the node's `script_path`, which is the main tree (`:893`, `:992`;
  `distributed_config.json` `script_path`). It writes outputs under that path (`:499`). So localhost Step 3 jobs
  would read the **main tree's** `scoring_chunks/chunk_NNNN.json`. On 2026-12-01 that holds 99 files dated
  February-March 2026 (`ls`), with the same names the run would generate. The aggregator then looks in the
  **run tree's** `full_scoring_results/` (`:438`) and, by reading, exits 1 (`:441`). That is the same reading as
  `MAP_E2E_THIN_PATH_20261122.md:158`. Whether it scores the March chunks before it fails is not measured
  (U-10). **Steps 3-6 under WATCHER are therefore held** (OC-4).
- **B17, Step 2.** Localhost trials also run in the main tree. They use the main tree's `distributed_worker.py`
  and `scorer_trial_worker.py` (same `cwd`, `:893`, `:992`). Results go to the main tree's
  `scorer_trial_results/`, and Step 2 reads and deletes them there (`coordinator.py:2603-2613`). The input
  is bound: the trials read `/dev/shm/prng/step2/` (`generate_scorer_jobs.py:37`). Before dispatch, Step 2
  checks that this copy is this generation's NPZ (`run_scorer_meta_optimizer.sh:106-110`). The main tree's code
  is the same commit only if `$MAIN` HEAD = `$COMMIT` and its Step 2 files are clean (P15 checks this). The
  `--optuna-study-db` argument is parsed by the worker and not used further (`scorer_trial_worker.py:596-613`).
- **B18, both.** Under the Proxmox boot, Steps 2-3's remote nodes (`.120/.154/.162`) are down. Their jobs fail
  and are retried on VM101 one at a time on its 1 GPU (`scripts_coordinator.py:739-741`, `:1068-1104`). Step 2's
  code push to those IPs fails and is ignored (`run_scorer_meta_optimizer.sh:192-196`). The run would then show
  the hand-over on VM101, not fleet Steps 2-3.
- **Not blocking, by reading.** WATCHER's own preflight and P0.5 use the execution-set (CT) addresses, not the
  bare-metal ones (`preflight_check.py:179-185`, `:317`; run I log `:23-25` "re-pointed ... profile=proxmox").

### 7.2 P15: pass 2 preconditions (read-only)

```bash
cd $T
test "$(git -C $MAIN rev-parse HEAD)" = "$COMMIT" && echo "MAIN HEAD = run tree commit" || echo "MAIN HEAD MOVED: Step 2 localhost trials would run other code - STOP"
git -C $MAIN status --porcelain -- distributed_worker.py scorer_trial_worker.py survivor_scorer.py reinforcement_engine.py coordinator.py scripts_coordinator.py | wc -l   # must be 0
ls $MAIN/scorer_trial_results | wc -l          # must be 0
ls /dev/shm/prng 2>/dev/null || echo "/dev/shm/prng absent (ok)"
pgrep -af "[w]atcher_agent|[r]ange_miner_worker|[s]cripts_coordinator" || echo "nothing running (ok)"
test ! -e /tmp/agent_halt && echo "no halt flag"
readlink bidirectional_survivors_binary.npz    # the pass 1 generation
```

### 7.3 Pass 2a: Step 2 only `[GPU]` (VM101 3080 Ti; tell the owner first). THE OWNER'S OWN ACT

**P16**
```bash
cd $T && source ~/venvs/torch/bin/activate
P="$(python3 -c "import json; print(json.dumps(json.load(open('logs/stage4/params.json'))))")" && [ -n "$P" ] || { echo "params read failed - STOP"; exit 1; }
date -u +%FT%TZ > logs/run06/pass2a.start
nohup env PYTHONPATH=. python3 agents/watcher_agent.py --run-pipeline --start-step 2 --end-step 2 --no-llm \
  --params "$P" > logs/run06/pass2a_step2.log 2>&1 &
echo $! > logs/run06/pass2a.pid
```
Why this form:
- The same params as pass 1, so WATCHER resolves the same execution set. Its resolver reads the Step 1 keys
  (`agents/watcher_agent.py:1954-1983`); compare the `[EXEC-SET]` lines of both logs.
- Steps 2-6 only receive the keys their manifest declares (`:2210`). The seven pin keys reach Step 1 only
  (`_step1_explicit_pin`, `:2240`), and Step 1 is not in this range.
- No `step2_apply` key, so it is off (OC-2). No `trials` key, so Step 2 runs 100 trials (OC-5).
- Step 2 is a `.sh` with positional args: WATCHER runs `bash run_scorer_meta_optimizer.sh 100` (`:2560-2580`;
  `scorer_meta.json` `positional_args: ["trials"]`).
- There is no `--dry-run` for `--run-pipeline`: WATCHER refuses it (`:4178-4187`).

**P17: B8 checks after pass 2a**
```bash
cd $T; G=logs/run06/pass2a_step2.log
/bin/grep -n "EXEC-SET\] FROZEN\|EXEC CMD\|Step 2: .*will execute\|Step 2: .*skipping\|Input bound:\|STEP2 INPUT REFUSED\|Localhost ramdisk copy bound\|FAILED on\|RETRY\|Collection:\|Collection accepted\|ERROR\|SUCCESS: Best parameters\|failed with code\|Pipeline execution finished" $G | cut -c1-220
test optimal_scorer_config.json -nt logs/run06/pass2a.start && echo "B8: optimal_scorer_config.json written in this pass" || echo "B8 FAILED: not written"
git status --porcelain optimal_scorer_config.json      # " M": the tracked file was overwritten (expected; run-tree only)
ls $MAIN/scorer_trial_results | wc -l                  # 0 again: results read and deleted
ls -d /dev/shm/prng/step2 && sha256sum /dev/shm/prng/step2/bidirectional_survivors_binary.npz | cut -c1-16
tail -2 watcher_decisions.jsonl | cut -c1-300
```
Pass when: `Input bound:` is present, there is no `STEP2 INPUT REFUSED`, `Collection accepted: N of 100`, and
`SUCCESS`. Expected by reading, not measured: `FAILED on 192.168.3.1xx` lines for the code push, and `RETRY ...
localhost` lines (B18). Exit 3 = input refused; 4 = collection short; 5 = pin failed
(`run_scorer_meta_optimizer.sh:20-21`, `:240-241`).

### 7.4 Pass 2b: Steps 3-6. HELD (OC-4) until B16 is fixed. THE OWNER'S OWN ACT when released

The command, for when it is released:
```bash
cd $T && source ~/venvs/torch/bin/activate
P="$(python3 -c "import json; print(json.dumps(json.load(open('logs/stage4/params.json'))))")" && [ -n "$P" ] || { echo "params read failed - STOP"; exit 1; }
date -u +%FT%TZ > logs/run06/pass2b.start
nohup env PYTHONPATH=. python3 agents/watcher_agent.py --run-pipeline --start-step 3 --end-step 6 --no-llm \
  --params "$P" > logs/run06/pass2b_steps3_6.log 2>&1 &
echo $! > logs/run06/pass2b.pid
```
The lead's form "pass 2 = Steps 2-6" is the same command with `--start-step 2`. Use it only once B16 is fixed.
Until then, use 7.3 then 7.4.

**Release condition for 7.4.** A landed fix makes Steps 2-3 take the run root, not
`/home/michael/distributed_prng_analysis`. Then P18 (below) shows the run tree's paths. That fix is coordinator
code, a before-commit Beta review class (CLAUDE.md "Beta reviews"). It needs its own brief and owner go. This
runbook does not propose its design.

**P18: a CPU-only check that settles B16 for a given commit (owner or lead runs; writes in `$T` and `/dev/shm`)**
```bash
cd $T && bash run_step3_full_scoring.sh --dry-run 2>&1 | tee logs/run06/step3_dryrun.log | tail -5
/bin/grep -o '"/home/michael/[^"]*scoring_chunks/chunk_0000.json"' scoring_jobs.json | head -1
#   "/home/michael/distributed_prng_analysis/scoring_chunks/..." = B16 still present; "$T/scoring_chunks/..." = fixed
```
Why: `--dry-run` stops after job generation (`run_step3_full_scoring.sh:271-277`). But it first runs the ramdisk
preload (`:98-105`). That writes `/dev/shm/prng/step3`, and the preload may try the bare-metal nodes over ssh
(`MAP_E2E...:156`). So this is not a pure read. It still uses no GPU.

**Per-step checks for pass 2b (B10, B11, B12, Step 6).** Run after WATCHER exits. `G=logs/run06/pass2b_steps3_6.log`.
```bash
cd $T; G=logs/run06/pass2b_steps3_6.log
/bin/grep -n "STEP [3-6]:\|EXEC CMD\|will execute\|skipping (output is fresh)\|failed with code\|blocked\|ESCALATE\|Pipeline execution finished" $G | cut -c1-240
# B10 Step 3
/bin/grep -n "Generated [0-9]* jobs\|Latest run:\|no results from\|RETRY\|VALIDATION FAILED\|features found\|No run directory found" $G | cut -c1-200
python3 -c "
import json, numpy as np
s = json.load(open('survivors_with_scores.json')); s = s if isinstance(s, list) else s.get('survivors', s)
with np.load('bidirectional_survivors_binary.npz', allow_pickle=False) as z: n = len(z['seeds'])
print('B10 rows scored', len(s), 'NPZ rows', n, 'features in row 0', len(s[0].get('features', s[0])) if s else 0)"
# B11 Step 4 -> Step 6
test reinforcement_engine_config.json -nt logs/run06/pass2b.start && echo "B11: Step 4 wrote reinforcement_engine_config.json" || echo "B11 FAILED"
/bin/grep -n "EXEC CMD: python3 prediction_generator.py" $G | /bin/grep -c -- "--config reinforcement_engine_config.json"   # 1 = Step 6 was handed Step 4's file
# B12 Step 5
/bin/grep -n "EXEC CMD: python3 meta_prediction_optimizer_anti_overfit.py" $G | /bin/grep -o -- "--enable-vmap\|--persistent-workers\|--compare-models\|--diagnostics-level [a-z]*"
/bin/grep -n "DISABLED (owner direction\|old persistent-worker path\|S96B_OLD_PATH" $G || echo "B12: vmap guard did not fire"
ls -la --time-style=+%FT%T models/reinforcement/best_model.* | cut -c1-160
# Step 6
python3 -c "
import json; d = json.load(open('predictions/next_draw_prediction.json'))
print('Step 6 keys:', sorted(d)[:20])"      # keys only; no pool value is printed
tail -5 watcher_decisions.jsonl | cut -c1-300
```
What each check stands on:
- **B10.** Floor `< 46` features (`run_step3_full_scoring.sh:729`) against a 91/89 contract (TODO section 3(d)).
  Rows scored should equal NPZ rows. The JSON shape of `survivors_with_scores.json` was not read here, so the
  one-liner may need its key adjusted (U-12).
- **B11.** Step 6's default `config` is `reinforcement_engine_config.json` (`agent_manifests/prediction.json`).
  Step 4 writes it (`adaptive_meta_optimizer.py:996`, `:1173`, per the readiness report).
- **B12.** By reading, the flags are `persistent_workers: false` (omitted, `agents/watcher_agent.py:2628-2632`) and
  `enable_vmap: true` (emitted). `--enable-vmap` alone is accepted and has no effect. Only `--persistent-workers`
  refuses (`meta_prediction_optimizer_anti_overfit.py:3436-3445`, `:3490-3493`). So the guard should not fire.
- **Step 6.** Output `predictions/next_draw_prediction.json`, unsealed by default (`seal_pool_ledger` null; B13).

### 7.5 Stop and abort, pass 2

| When | Do | Leaves |
|---|---|---|
| Between steps | `cd $T && python3 agents/watcher_agent.py --halt "run06 pass 2 stopped by owner"` (checked at `:3340`) | Halt flag; owner clears |
| Inside Step 2 or 3 | `kill -TERM $(cat logs/run06/pass2a.pid)` (or `pass2b.pid`); `pkill -TERM -f "[s]cripts_coordinator.py"`; `pkill -TERM -f "[d]istributed_worker.py"` | Possible `trial_*.json` left in `$MAIN/scorer_trial_results/` (B17). They would fail the next Step 2 as foreign. **Their removal is a write in the main tree: the owner's act.** `/dev/shm/prng/step2`, `step3` left behind |
| Inside Step 5 | `kill -TERM <watcher pid>`; `pkill -TERM -f "[m]eta_prediction_optimizer_anti_overfit.py"` | Partial `models/reinforcement/` in `$T` |
| After any abort | P15 again; `ls $MAIN/scorer_trial_results`; `ls /dev/shm/prng` | Report; clear nothing |

---

## 8. Alternative: one 0-6 launch (not shown to work)

The form: the P09 launcher with `S2` = `--start-step 0 --end-step 6 --no-llm`.

**It is not recommended. It is not shown to work.** Reasons:
1. It runs Steps 2-3 from the run tree, so B16 applies (section 7.1).
2. The launcher's own header warns against `--end-step` past 1 (`~/skipsw_launch_i.sh:73-76`). The reason it
   gives, the converter and `mv` in Step 2, was repaired in `4135951` (`TODO_CONSOLIDATED.md:232`). The
   warning is out of date. It is not a measured problem.
3. The launcher returns after the release (`:544-552`). WATCHER would then run Steps 2-6 with no launcher gate
   around them.
4. The bind-wait point of section 6.1 applies unchanged.

What a code reading and the dry check do show: argparse takes any `int` for both steps (`:4058-4069`), the loop
walks from start to end (`:3338`), and the edited launcher is valid bash. What is unverified: U-2, U-3, U-7 to
U-13 below, all in one call. Settle B16 first; then this form can be re-checked.

---

## 9. What to record afterwards, and where

| What | Where | Who |
|---|---|---|
| The owner's go for each launch (P10 cap one-off if any, P12, P16, 7.4), verbatim with time | `logs/e2e_session/OWNER_GO_run06_<pass>_<YYYYMMDD>.txt` (main tree, git-ignored) | Lead (CLAUDE.md section 1 rule 8) |
| Run evidence: `logs/stage4/*`, `logs/run06/*`, the WATCHER logs, `watcher_decisions.jsonl`, `trse_context.json`, `optimal_window_config.json`, `prng_analysis.db*`, staging `miner_ledger.db*` | Stay in `$T/logs` and `$S`. Then `(cd $T && find logs -type f -print0 \| sort -z \| xargs -0 sha256sum) > $T/logs/run06/evidence.sha256` | Owner runs; lead reads |
| Receipt for the generation (optional; run I's b13 run from `$T`, not `$MAIN`): `cd $T && python3 -u scripts/extract_miner_bundle.py --staging-dir $S --output-root $T --params-json $T/logs/stage4/params.json --write-receipt $T/logs/run06/receipt_run06.json` | `$T/logs/run06/` | Owner runs |
| A facts-only result: each step's exit, the hand-overs (B8, B10-B12), survivor count, pool written, durations, every UNVERIFIED point settled or not | `docs/drafts/item7_v1/RESULT_STEP0_6_TEST_RUN_<YYYYMMDD>.md` in a worktree; it opens with a Prior record section | Alpha agent, read-only |
| Any anomaly or non-null finding | `docs/LEADS.md` per `~/.claude/skills/lead-handling/SKILL.md` | Lead |
| The open to-do "first full 0->6 run with TRSE" (`docs/TODO_CONSOLIDATED.md:375`) and the B16 fix item | `docs/TODO_CONSOLIDATED.md` | Lead, at the next bring-current |
| Session handoff | `TFM_SESSION_HANDOFF_<YYYYMMDD>.md` | Lead |

No record, block or log that a record cites goes in `/tmp` (memory "never leave cited evidence in /tmp").

---

## 10. Grading on back draws: a separate later step (needs the owner's go)

- The Step 6 pool is for the draw after the dataset ends. **It cannot be graded on back draws.** A back-draw
  grade re-creates per-draw pools with the walk-forward driver and grades them with the landed grader in
  DEVELOPMENT mode (`scripts/diagnostics/e2e_walk_forward.py`, header `:1-50`; `scripts/diagnostics/e2e_grader.py`).
- The recorded command form is `docs/drafts/loop_v1/runH_commands/00_base.sh`. That form: a foreground
  `--check-only` first, then `nohup`. This run would replace run H's values with its own:
  - `--npz $T/bidirectional_survivors_binary.npz` (or a run copy of it, as run H used);
  - `--generation-digest` from the receipt;
  - `--scorer-config $T/optimal_scorer_config.json --scorer-config $T/optimal_window_config.json`;
  - `--sieve-window-end-index`: run I's window ends at combined index 14,452
    (`RUNBOOK_RUN_I_20261123.md:148`; the right value for the driver's convention is UNVERIFIED, U-16).
- **Range is a declaration, made before results are seen** (grader rule R9, `e2e_grader.py` header). Run I's window
  ends 2 records before the holdout. With `--labels-after-sieve on` and `--label-draws 1807`, the first usable
  origin falls in [16,261, 18,068). That is the block run H's command marks as previously inspected
  (`00_base.sh`, `--previously-inspected 16261:18068`). The lead and the owner declare the range, pool sizes,
  sessions and model choice before the go. This runbook does not choose them.
- Duration: run H's block-0 smoke took about 73 min (readiness report section 4A). This run's is UNVERIFIED.
- It is DEVELOPMENT evidence, never a counted grade. A counted live grade waits for item 7's live route (B13).
- Its command, once declared, goes in its own short block file with its own owner go. It is not part of this runbook.

---

## 11. Every UNVERIFIED point, and the check that settles it

| # | Point | Settled by |
|---|---|---|
| U-1 | Rig power and boot state today; which addresses answer | P02 (owner) |
| U-2 | Step 0 under WATCHER today: runs (not skipped), finishes inside its 1-minute timeout (`:4198`), passes P0.5 over the CTs, and the `--no-llm` heuristic proceeds to Step 1. Whether `trse_step0.py` ran in the last 0->1 launch is itself unverified (readiness section 2) | P13 Step 0 lines; `watcher_decisions.jsonl` |
| U-3 | Step 1 binds port 5700 inside the raised 120 s wait after Step 0 | `launcher.out`: `RELEASE   : WRITTEN`, no `COORDINATOR NEVER BOUND` |
| U-4 | 25 commits since run I (`95fa8fa..32335aa`) change WATCHER, `window_optimizer*.py`, `trse_step0.py` and five manifests. Rig-governed files are unchanged. Step 1 behaviour on this code with these pins is not run yet | P13 P3/P4/P7 lines, as run I's |
| U-5 | A fresh `trse_context.json` (written by Step 0) in place of the copied one run I had: effect on the pinned Step 1 trial. By reading, TRSE Rule A only narrows the window-size ceiling to 32 (`agent_manifests/window_optimizer.json` `rule_a_cap`), and W12 is below it; other effects not traced | P13 P3/P4 (window must still be W12_O6695) |
| U-6 | Volume-gate verdict for this run (run I: REFUSE) | P10 |
| U-7 | Survivor count of this run (run I: 12,155; could be 0) | P13 NPZ rows |
| U-8 | Step 2 duration with all trials on VM101 (B18), against WATCHER's 120-minute default step timeout (`:361`; overrides at `:4198` do not cover Step 2 or 3) | P17 log times; if it times out, OC-5 |
| U-9 | Remote Step 2/3 jobs to the down bare-metal IPs fail fast and are retried on localhost (by reading) | P17 `RETRY` lines |
| U-10 | B16: whether Step 3 in a run tree scores the main tree's March chunks before it exits 1 | P18 on the commit in use; not by running 7.4 |
| U-11 | WATCHER preflight ramdisk auto-remediation for Steps 2-3 (`preflight_check.py:373-406`) and which nodes `ramdisk_preload.sh` touches | P17 `PREFLIGHT` lines |
| U-12 | `survivors_with_scores.json` shape for the B10 row count | Read the file's top-level keys after 7.4 |
| U-13 | The `--no-llm` heuristic decision for each of Steps 0-6 (S123 stopped at an escalation after Step 1, `SESSION_CHANGELOG_20260307_S123.md:106`) | `watcher_decisions.jsonl`, one row per step |
| U-14 | OC-2 "on" through WATCHER: Step 2 is positional (`trials` only), so `--step2-config-mode pin` is never passed and no pin file is written; Step 3 on would refuse | Read `scorer_meta.json` `flag_args`/`positional_args` against `run_scorer_meta_optimizer.sh:51-54` before choosing on |
| U-15 | Steps 2-6 freshness: a step judged fresh is skipped silently (`agents/watcher_agent.py:2180-2187`) | `/bin/grep "skipping (output is fresh)"` in the pass logs; must be empty |
| U-16 | Walk-forward `--sieve-window-end-index` convention and range for this generation | Driver `--check-only` (section 10), after the declaration |
| U-17 | Step 6 with this run's `forward_survivors.json` / `reverse_survivors.json` (132 and 131 bytes in run I) | 7.4 Step 6 checks |
| U-18 | The single 0-6 launch (section 8) | Not until B16 is fixed; then a re-check |
| U-19 | Netconsole sender state on the three hosts | P03 NCPROOF lines (owner arms) |
| U-20 | Rig GPU fault leads L-6, L-7 OPEN; rig 6600 has had no load run since its PSU fix (`RIG6600_RESET_CAUSE_20261122.md`) | P14 fault-line and card-count read after pass 1 |
| U-21 | Step 5 four-family run time under WATCHER (run H, by harness: about 36 min, approximate) and its 360-minute timeout (`:4198`) | Pass 2b log times |
| U-22 | Steps 4 and 6 under WATCHER on real data (last WATCHER runs March 2026) | 7.4 B11 and Step 6 checks |

---

**End.** Nothing here was launched. Every launch is the owner's own act, after the owner has been told which GPUs it uses.
