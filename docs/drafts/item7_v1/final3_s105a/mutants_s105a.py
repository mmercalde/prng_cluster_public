"""s105a mutant sweep: each mutant = one exact replacement in a lane copy; every named test run must FAIL."""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
P = "/mnt/scratch/tfm_worktrees/s105a/.proof"; SRC = "/mnt/scratch/tfm_worktrees/s105a"
G = "agents/walk_forward_gate.py"; A = "agents/walk_forward_gate_apply.py"; ST = "agents/walk_forward_gate_stats.py"
CFG = "configs/walk_forward_gate.json"
FIN = "tests/test_walk_forward_gate_final3_s105a.py"; BL = "tests/test_walk_forward_gate_blind.py"
R1T = SRC + "/tmp/r1/test_r1_patch_on_real_state.py"; R1S = "tmp/r1/b/bin/tfm_state_backup.sh"
M = [
 ("M-Q1a committed pass_test back to per_draw_exact", CFG, '"pass_test": "block_signflip",', '"pass_test": "per_draw_exact",',
  [FIN + " -k committed_pass_test", BL + " -k 'test_config_shipped_defaults and pass_test'"]),
 ("M-Q1b per_draw_exact no longer a registered value", ST, 'PASS_TESTS = ("per_draw_exact", "block_signflip", "test_supermartingale")', 'PASS_TESTS = ("block_signflip", "test_supermartingale")',
  [FIN + " -k committed_pass_test"]),
 ("M-Q1c U3 fallback left at per_draw_exact", A, '    "pass_test": ("block_signflip", ("per_draw_exact",', '    "pass_test": ("per_draw_exact", ("per_draw_exact",',
  [FIN + " -k committed_pass_test"]),
 ("M-Q1d calibration passes whatever the rate", ST, '"passed_rule": bool(up <= node_alpha)}', '"passed_rule": True}',
  [FIN + " -k 'calibration_at and per_draw_exact'"]),
 ("M-Q1e calibration needs fewer replicates than the config", G, 'rec["replicates"] >= cfg["calibration_replicates"] and\n', 'rec["replicates"] >= 1 and\n',
  ["tests/test_walk_forward_gate_stats.py -k G19b"]),
 ("M-Q2a counter journaled in the masked shape too", G, '    if not _masked(cfg):\n        line["skipped_draws"]', '    if True:\n        line["skipped_draws"]',
  [BL + " -k 's105a_3q2 and masked'"]),
 ("M-Q2b counter left out in every shape", G, '    if not _masked(cfg):\n        line["skipped_draws"]', '    if False:\n        line["skipped_draws"]',
  [BL + " -k 's105a_3q2 and (default or brief)'", BL + " -k s104a_R8"]),
 ("M-Q2c sealed record loses the counter in the masked shape", G, 'gr["skipped_draws"] = skipped_draws(origins, gidx) if origins is not None else None', 'gr["skipped_draws"] = skipped_draws(origins, gidx) if origins is not None and not _masked(cfg) else None',
  [BL + " -k 's105a_3q2 and masked'"]),
 ("M-Q2d reconcile drops the sealed counter", G, 'skipped=prior.get("skipped_draws")))', 'skipped=None))',
  [BL + " -k 's105a_3q2_reconcile and brief'"]),
 ("M-R8a (s104a, re-anchored) counter not journaled", G, '        line["skipped_draws"] = skipped ', '        line["skipped_draws"] = None ',
  [BL + " -k s104a_R8", BL + " -k 's105a_3q2_default'"]),
 ("M-R1a keep-list holds gate_result.json", R1S, 'GATE_TRY_KEEP = {"declaration.json", "arms_file.json"}', 'GATE_TRY_KEEP = {"declaration.json", "arms_file.json", "gate_result.json"}', ["R1"]),
 ("M-R1b sealed check off", R1S, '    if parts[0] != "tries":\n        return False', '    if True:\n        return False', ["R1"]),
 ("M-R1c orphan folders not handled", R1S, 'in_try_dir = len(parts) == 4 or (len(parts) == 5 and parts[2] == "orphans")', 'in_try_dir = len(parts) == 4', ["R1"]),
 ("M-R1d keep-list file kept at any depth", R1S, '    return not (in_try_dir and parts[-1] in GATE_TRY_KEEP)', '    return not (parts[-1] in GATE_TRY_KEEP or parts[-1].endswith(".json") and "grade" not in parts)', ["R1"]),
 ("M-R1e withheld results named in the manifest", R1S, '                gate_withheld += 1', '                gate_withheld += 1\n                EXCLUDED.append((src, fsize(src), "sealed"))', ["R1"]),
]

def one(i_m):
    i, (name, f, old, new, tests) = i_m
    L = f"{P}/lanes/mut_{i:02d}"
    subprocess.run(["rsync", "-a", "--delete", "--exclude=/.proof", "--exclude=__pycache__", "--exclude=/data/e2e_wf_selftest_*", SRC + "/", L + "/"], check=True)
    fp = os.path.join(L, f); s = open(fp).read(); n = s.count(old)
    if n != 1:
        return (name, f, "ANCHOR_COUNT_%d" % n, [])
    open(fp, "w").write(s.replace(old, new))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", U3_TEST_TMP=L + "/.tmp",
               GIT_CEILING_DIRECTORIES=L + "/.tmp", WF_GATE_BLIND_ROOT=L + "/.wfroot", LOOP_TEST_DIR=L + "/.looptest",
               S105A_PATCHED_SCRIPT=os.path.join(L, R1S), S105A_R1_KEEP=L + "/.tmp/r1keep")
    for d in ("/.tmp/r1keep", "/data", "/.looptest", "/.wfroot"):
        os.makedirs(L + d, exist_ok=True)
    res = []
    for t in tests:
        if t == "R1":
            t = f"{L}/tmp/r1/test_r1_patch_on_real_state.py -k r1_rule"
        p = subprocess.run(f"python3 -B -m pytest -q -p no:cacheprovider --basetemp={L}/.pt {t}", shell=True,
                           cwd=L, env=env, capture_output=True, text=True, timeout=1500)
        res.append((t, p.returncode, p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-200:]))
    killed = all(rc != 0 for _, rc, _ in res) and all("no tests ran" not in last and "deselected" not in last.split(",")[0] for _, _, last in res)
    return (name, f, "KILLED" if killed else "NOT_KILLED", res)

with ThreadPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex:
    out = list(ex.map(one, enumerate(M)))
json.dump(out, open(f"{P}/res/mutants.json", "w"), indent=1)
for name, f, verdict, res in out:
    print(f"{verdict:12s} {name:58s} {f}")
    for t, rc, last in res:
        print(f"    rc={rc} {t} :: {last}")
