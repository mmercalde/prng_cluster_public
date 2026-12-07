#!/usr/bin/env python3
"""[s109t] Mutants of the A6-1/A6-2 root fix (governed_config always runs F5; CLI runs F5 before
every mode but --stop). Runner copied from s109r's mutants_s109r.py (itself s109p's); only this
docstring, the mutant table, the target and the lane halt variable (S109T_LANE_HALT) differ.

Each mutant makes ONE exact text replacement in a fresh copy of the tree (the original text must
occur exactly once), then runs the mutant's test target in that copy. KILLED = applied and at
least one failure. NOT_APPLIED is reported separately. A site mutant puts back the s109p
committed=False behaviour at one entry point: the file the caller's dict names, reloaded, no F5.

usage: mutants_s109t.py <tree> <lane_root> <result_file> <site_dir> [mutant ids...]
"""
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GT = "agents/walk_forward_gate.py"
CLI = "scripts/walk_forward_gate.py"
MINE = "tests/test_walk_forward_gate_a6fix_s109t.py"
A6 = "tests/attack6_item7/test_attack6.py"


def _site(where, target=MINE):
    return (GT, f'    cfg = governed_config(cfg, where="{where}")\n',
            f'    cfg = _require_config_in_use(cfg, where="{where}")\n', target)


MUTANTS = {
    "T01_site_seed_inspected": _site("seed_inspected"),
    "T02_site_sync_closed_slices": _site("sync_closed_slices"),
    "T03_site_reconcile_open_tries": _site("reconcile_open_tries"),
    "T04_site_read_sealed": _site("read_sealed"),
    "T05_site_set_intake_state": _site("set_intake_state"),
    "T06_site_intake_poll": _site("intake_poll"),
    "T07_site_serve": _site("serve"),
    "T08_site_test_once": _site("test_once"),
    "T09_cli_no_F5": (CLI, '    cfg = G.governed_config(cfg, where="cli")\n', "", MINE),
    "T10_root_F5_skipped": (GT, "        f5 = _unit(\"utils.gate_reservation\", \"U4\").require_committed_config(\n"
                                "            Path(cfg[\"_config_path\"]))\n",
                            "        f5 = None\n", MINE),
    # s109s's own attack file against the two sites it attacked
    "T11_site_read_sealed_attack6": _site("read_sealed", A6),
    "T12_site_reconcile_open_tries_attack6": _site("reconcile_open_tries", A6),
}

def run(mid, tree, lanes, site):
    f, old, new, target = MUTANTS[mid]
    lane = lanes / mid
    subprocess.run(["rsync", "-a", "--delete", "--exclude=/.proof", "--exclude=/tmp",
                    "--exclude=__pycache__", "--exclude=/data/e2e_wf_selftest_*",
                    "--exclude=/data/wf_gate", f"{tree}/", f"{lane}/"], check=True)
    p = lane / f
    s = p.read_text()
    n = s.count(old)
    if n != 1:
        return mid, f"NOT_APPLIED (original found {n} times)", ""
    p.write_text(s.replace(old, new))
    t = lane / ".tmp"
    t.mkdir(exist_ok=True)
    env = {"PATH": "/home/michael/venvs/torch/bin:/usr/bin:/bin", "HOME": "/home/michael",
           "TMPDIR": str(t), "TMP": str(t), "TEMP": str(t), "CUDA_VISIBLE_DEVICES": "",
           "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
           "WF_GATE_BLIND_ROOT": str(lane / ".wfroot"), "LOOP_TEST_DIR": str(lane / ".looptest"),
           "U3_TEST_TMP": str(t), "GIT_CEILING_DIRECTORIES": str(t),
           "PYTHONPATH": str(site), "S109T_LANE_HALT": str(t / "agent_halt_absent")}
    r = subprocess.run(["python3", "-B", "-m", "pytest", "-q", "-rf", "-p", "no:cacheprovider",
                        f"--basetemp={lane}/.pt", target], cwd=lane, env=env,
                       capture_output=True, text=True, timeout=3600)
    failed = sorted({m.group(1).split("::")[1] for m in
                     re.finditer(r"^FAILED (\S+)", r.stdout, re.M)})
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    verdict = "KILLED" if failed else "SURVIVED"
    return mid, f"APPLIED {verdict} rc={r.returncode}", f"{tail} | killed by: {', '.join(failed)}"


def main():
    tree, lanes, out, site = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    ids = sys.argv[5:] or list(MUTANTS)
    lanes.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=int(os.environ.get("MUT_LANES", "2"))) as ex:
        res = list(ex.map(lambda m: run(m, tree, lanes, site), ids))
    lines = [f"{m}\t{st}\t{d}" for m, st, d in res]
    killed = sum(1 for _, st, _ in res if "KILLED" in st)
    lines.append(f"TOTAL {killed} of {len(res)} killed")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
