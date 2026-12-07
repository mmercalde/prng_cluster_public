#!/usr/bin/env python3
"""[s109r] Mutants of the A4-2d build (owner ruling 2026-12-06 07:17, option (a), and one state
folder per committed config). Runner copied from s109p's mutants_s109p.py (itself s109n's); only
this docstring, the mutant table, the target and the default lane count (2) differ.

Each mutant makes ONE exact text replacement in a fresh copy of the tree (the original text must
occur exactly once), then runs the mutant's test target in that copy. KILLED = applied and at
least one failure. NOT_APPLIED is reported separately. TMPDIR, basetemp and WF_GATE_BLIND_ROOT
are inside the lane; PYTHONPATH=<site> and S109P_LANE_HALT point the WATCHER halt constant at an
absent lane path.

usage: mutants_s109r.py <tree> <lane_root> <result_file> <site_dir> [mutant ids...]
"""
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GT = "agents/walk_forward_gate.py"
MINE = "tests/test_walk_forward_gate_a42d_s109r.py"

MUTANTS = {
    # ---- (a) the folder's first run, each of the three sources back to per-geometry
    "R01_runs_jsonl_per_geometry": (GT, "    first = _seed_fixing_run(paths)\n",
                                    "    first = _seed_fixing_run(paths, geometry_sha256)\n", MINE),
    "R02_records_per_geometry": (GT, "    frec, problem = _seed_fixing_record(paths)\n",
                                 "    frec, problem = _seed_fixing_record(paths, geometry_sha256)\n", MINE),
    "R03_journal_per_geometry": (GT, "    jr = _journal_cal_runs(paths)\n    if jr:\n        js = jr[0].get(\"seed\")",
                                 "    jr = _journal_cal_runs(paths, geometry_sha256)\n    if jr:\n        js = jr[0].get(\"seed\")", MINE),
    "R04_all_three_per_geometry_runs_filter": (GT, "        if geometry_sha256 is None or r.get(\"geometry_sha256\") == geometry_sha256:\n            return r\n",
                                               "        if r.get(\"geometry_sha256\") == geometry_sha256:\n            return r\n", MINE),
    # ---- one state folder
    "R05_no_folder_check_run_calibration": (GT, '    require_config_state_folder(paths, cfg, where="run_calibration")    # [s109r A4-2d]\n',
                                            "    pass\n", MINE),
    "R06_no_folder_check_calibration_for": (GT, '        require_config_state_folder(paths, cfg, where="calibration_for")   # [s109r A4-2d]\n',
                                            "        pass\n", MINE),
    "R07_folder_compared_without_realpath": (GT, "    got, want = os.path.realpath(str(paths.root)), os.path.realpath(os.path.expanduser(sr))\n",
                                             "    got, want = str(paths.root), os.path.expanduser(sr)\n", MINE),
    "R08_folder_check_never_refuses": (GT, "    if got != want:\n        raise _refuse(\"STATE_FOLDER_NOT_CONFIGURED\"",
                                       "    if False:\n        raise _refuse(\"STATE_FOLDER_NOT_CONFIGURED\"", MINE),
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
           "PYTHONPATH": str(site), "S109P_LANE_HALT": str(t / "agent_halt_absent")}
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
