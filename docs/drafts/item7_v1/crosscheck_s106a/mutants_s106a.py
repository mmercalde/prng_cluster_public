#!/usr/bin/env python3
"""[s106a] Mutants of the block_signflip exact cross-check (owner ruling 1).

Each mutant is ONE exact text replacement (the original must occur exactly once) in a fresh lane
copy of the tree, then tests/test_walk_forward_gate_crosscheck_s106a.py runs there. A mutant is
KILLED when the suite reports at least one failure and the replacement was applied (APPLIED is
printed before the run, so "not applied" can never read as "killed").

usage: mutants_s106a.py <tree> <lane_root> <result_file> [mutant ids...]
"""
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ST = "agents/walk_forward_gate_stats.py"
GT = "agents/walk_forward_gate.py"
MUTANTS = {
    "M1_compare_removed": (GT, "        if not abs(x[key] - v[key]) <= tol:                  # NaN fails too\n",
                           "        if False:\n"),
    "M2_chance_part_unchecked": (GT, '    for key in ("p_paired", "p_chance_signflip"):\n',
                                 '    for key in ("p_paired",):\n'),
    "M3_tolerance_hardcoded": (GT, 'mx, tol = cfg["signflip_crosscheck_max_blocks"], cfg["signflip_crosscheck_tolerance"]',
                               'mx, tol = cfg["signflip_crosscheck_max_blocks"], 1e-12'),
    "M4_max_hardcoded": (GT, 'mx, tol = cfg["signflip_crosscheck_max_blocks"], cfg["signflip_crosscheck_tolerance"]',
                         'mx, tol = 16, cfg["signflip_crosscheck_tolerance"]'),
    "M5_ties_excluded": (ST, "        if tot >= obs:\n", "        if tot > obs:\n"),
    "M6_chance_uses_paired_values": (ST, "    chance = [int(draw_space) * s[0] - s[2] * int(k) for s in per.values()]\n",
                                     "    chance = paired\n"),
    "M7_reuses_gate_signflip": (ST, "    cp, cc = _signflip_count_exact(paired), _signflip_count_exact(chance)\n",
                                "    cp, cc = round(block_signflip_p(paired) * den), round(block_signflip_p(chance) * den)\n"),
    "M8_above_max_claims_run": (ST, '        rec.update({"run": False,\n', '        rec.update({"run": True,\n'),
    "M9_above_max_silent": (GT, '    if not x["run"]:\n        return x\n', '    if not x["run"]:\n        return None\n'),
    "M10_loader_tolerance_unchecked": (GT, "    if not _num(tol) or not math.isfinite(tol) or not 0 <= tol < 1:\n",
                                       "    if False:\n"),
    "M11_loader_max_unchecked": (GT, '"block_signflip_max_blocks",\n              "signflip_crosscheck_max_blocks"):',
                                 '"block_signflip_max_blocks"):'),
    "M12_record_not_sealed": (GT, '    v["signflip_crosscheck"] = _signflip_crosscheck(cfg, decl, v, h_c, h_i, bid, k_primary)\n',
                              '    _signflip_crosscheck(cfg, decl, v, h_c, h_i, bid, k_primary)\n'),
    "M13_last_block_never_flipped": (ST, "    for mask in range(1 << len(vals)):\n",
                                     "    for mask in range(1 << max(len(vals) - 1, 0)):\n"),
    "M14_nan_passes": (GT, "        if not abs(x[key] - v[key]) <= tol:                  # NaN fails too\n",
                       "        if abs(x[key] - v[key]) > tol:\n"),
    "M15_off_by_one_max": (ST, "    if nb > max_blocks:\n", "    if nb >= max_blocks:\n"),
    # ruling 2 check (s105a's code; the mutant only proves the s106a R2 test can see a leak)
    "M16_R2_counter_leaks_under_full_release": (
        GT, "    if not _masked(cfg):\n        line[\"skipped_draws\"] = skipped",
        "    if not _masked(cfg) or cfg[\"verdict_release\"] == \"full\":\n        line[\"skipped_draws\"] = skipped"),
}
TEST = "tests/test_walk_forward_gate_crosscheck_s106a.py"


def run(mid, tree, lanes):
    f, old, new = MUTANTS[mid]
    lane = lanes / mid
    subprocess.run(["rsync", "-a", "--delete", "--exclude=/.proof", "--exclude=/tmp",
                    "--exclude=__pycache__", "--exclude=/data/wf_gate_u2_selftest",
                    f"{tree}/", f"{lane}/"], check=True)
    p = lane / f
    s = p.read_text()
    n = s.count(old)
    if n != 1:
        return mid, f"NOT_APPLIED (original found {n} times)", ""
    p.write_text(s.replace(old, new))
    (lane / "tmp").mkdir(exist_ok=True)
    env = {"PATH": "/home/michael/venvs/torch/bin:/usr/bin:/bin", "HOME": "/home/michael",
           "TMPDIR": str(lane / "tmp"), "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "",
           "ROCR_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run(["python3", "-B", "-m", "pytest", "-q", "-rf", "-p", "no:cacheprovider",
                        f"--basetemp={lane}/tmp/pt", TEST], cwd=lane, env=env,
                       capture_output=True, text=True, timeout=1800)
    failed = sorted({m.group(1).split("::")[1] for m in
                     re.finditer(r"^FAILED (\S+)", r.stdout, re.M)})
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    verdict = "KILLED" if failed else "SURVIVED"
    return mid, f"APPLIED {verdict} rc={r.returncode}", f"{tail} | killed by: {', '.join(failed)}"


def main():
    tree, lanes, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    ids = sys.argv[4:] or list(MUTANTS)
    lanes.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=int(__import__("os").environ.get("MUT_LANES", "3"))) as ex:
        res = list(ex.map(lambda m: run(m, tree, lanes), ids))
    lines = [f"{m}\t{st}\t{d}" for m, st, d in res]
    killed = sum(1 for _, st, _ in res if "KILLED" in st)
    lines.append(f"TOTAL {killed} of {len(res)} killed")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
