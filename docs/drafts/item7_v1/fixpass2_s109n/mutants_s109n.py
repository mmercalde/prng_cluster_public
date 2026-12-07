#!/usr/bin/env python3
"""[s109n] Mutants of item 7 fix pass 2 (s109y's attack-4 findings A4-1b/c, A4-2a/b/c, A4-3a/b,
A4-4b/c).

Each mutant makes ONE exact text replacement in a fresh copy of the tree (the original text must
occur exactly once), then runs the mutant's test target in that copy. A mutant is KILLED when the
replacement was made and the target reports at least one failure. If the replacement could not be
made, the mutant is reported as NOT_APPLIED, separately, so it can never read as killed. The
runner environment is never landed. TMPDIR, the pytest basetemp and WF_GATE_BLIND_ROOT are inside
the lane. PYTHONPATH=<site> and S109N_LANE_HALT point the gate's WATCHER halt-file constant at an
absent lane path, because a host /tmp/agent_halt exists. At most MUT_LANES (default 3) at once.

usage: mutants_s109n.py <tree> <lane_root> <result_file> <site_dir> [mutant ids...]
"""
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GT = "agents/walk_forward_gate.py"
GR = "utils/gate_reservation.py"
BL = "scripts/diagnostics/e2e_build_run_copy.py"
PA = "docs/drafts/item7_v1/fixpass2_s109n/R1_tfm_state_backup_gate_state_v3.patch"
MINE = "tests/test_walk_forward_gate_fixpass2_s109n.py"
MUTANTS = {
    # A4-1b/c
    "N01_checked_sha_ignored": (GT, "    if checked_sha256 is not None and checked_sha256 != sha:\n",
                                "    if False:\n", MINE),
    "N02_fresh_sha_ignored": (GT, '    if fresh["_config_sha256"] != sha:\n', "    if False:\n", MINE),
    "N03_dict_not_compared_in_declare": (GT, '    _require_dict_is_file(cfg, _require_config_in_use(cfg, where="declare_try",',
                                         '    (lambda *a, **k: None)(cfg, _require_config_in_use(cfg, where="declare_try",', MINE),
    "N04_dict_plain_equality": (GT, "if k not in cfg or k not in fresh or canon(cfg[k]) != canon(fresh[k]))",
                                "if k not in cfg or k not in fresh or cfg[k] != fresh[k])", MINE),
    "N05_run_try_declared_sha_unchecked": (GT, '        if decl.get("config_sha256") != cfg.get("_config_sha256"):\n',
                                           "        if False:\n", MINE),
    "N06_run_try_config_unchecked": (GT, '        _require_dict_is_file(cfg, _require_config_in_use(cfg, where="run_try"), where="run_try")\n',
                                     "        pass\n", MINE),
    "N07_checked_sha_not_returned": (GR, '    return {"config_sha256": _sha256_bytes(named_bytes),',
                                     '    return {"config_sha256": "0" * 64,', MINE),
    # A4-2a/b
    "N08_calibration_no_f5": (GT, "    try:\n        _f5 = _unit(\"utils.gate_reservation\", \"U4\").require_committed_config(\n"
                                  "            Path(cfg[\"_config_path\"]))\n    except Exception as e:                                               # noqa: BLE001\n"
                                  "        raise _refuse(getattr(e, \"code\", \"RESERVATION_INVALID\"), str(e))\n    _require_config_in_use(cfg, where=\"run_calibration\",",
                              "    _f5 = None\n    _require_config_in_use(cfg, where=\"run_calibration\",", MINE),
    "N09_calibration_bytes_unchecked": (GT, '    _require_config_in_use(cfg, where="run_calibration",\n',
                                        '    (lambda *a, **k: None)(cfg, where="run_calibration",\n', MINE),
    # A4-2c
    "N10_records_ignored": (GT, "    frec, problem = _seed_fixing_record(paths, geometry_sha256)\n",
                            "    frec, problem = None, None\n", MINE),
    "N11_disagreement_ignored": (GT, '    if first is not None and frec is not None and first.get("seed") != frec.get("seed"):\n',
                                 "    if False:\n", MINE),
    "N12_record_name_unchecked": (GT, "        if not isinstance(rec, dict) or sha256_bytes(data) != f.stem:\n",
                                  "        if not isinstance(rec, dict):\n", MINE),
    "N13_tie_picks_one": (GT, "    if best is not None and len(tie_seeds) > 1:\n", "    if False:\n", MINE),
    "N14_bad_json_skipped": (GT, '            return None, f"calibration record {f.name} does not read as JSON"',
                             "            continue", MINE),
    # A4-3a/b (the backup block is read from the v3 patch file)
    "N15_lines_after_cut_kept": (PA, "+            keep = lines[:i]\n", "+            keep = lines[:i] + lines[i + 1:]\n", MINE),
    "N16_sealed_line_kept": (PA, "+            keep = lines[:i]\n", "+            keep = lines[:i + 1]\n", MINE),
    "N17_head_saved_when_cut": (PA, "+            elif rel.startswith(GATE_HEAD_PREFIX) and not gate_head_ok:\n",
                                "+            elif False:\n", MINE),
    "N18_closure_by_slice_name": (PA, '+    closed = {sp for o, sp in zip(recs, spans) if sp is not None and isinstance(o, dict)',
                                  '+    closed = {o.get("slice") for o, sp in zip(recs, spans) if isinstance(o, dict)', MINE),
    "N19_closure_check_by_slice_name": (PA, "+        if sp is not None and sp in closed:\n",
                                        '+        if any(sp2 in closed for o2, sp2 in zip(recs, spans) if isinstance(o2, dict) and o2.get("slice") == o.get("slice")):\n', MINE),
    "N20_torn_saved": (PA, "+    if parts[0] == GATE_TORN_DIR:\n+        return True\n", "", MINE),
    "N21_unknown_span_closed": (PA, "+        if sp is not None and sp in closed:\n",
                                "+        if sp is None or sp in closed:\n", MINE),
    "N22_span_not_inherited": (PA, '+            if sp is None and "span" not in o:\n', "+            if False:\n", MINE),
    # A4-4b
    "N23_builder_reads_whole_file": (BL, "    if _GATE_ROW_CAP is not None:\n        from utils",
                                     "    if False:\n        from utils", MINE),
    "N24_rows_beyond_cap_ignored": (BL, '    if args.gate_try is not None and (getattr(dataset, "rows_beyond_cap", False)\n',
                                    "    if args.gate_try is not None and (False\n", MINE),
    "N25_probe_says_no_more": (GR, "                    more = True\n                else:\n                    more = True\n",
                               "                    more = False\n                else:\n                    more = True\n", MINE),
    "N26_probe_decodes_one_more": (GR, "                if buf[pos] == \"]\":\n",
                                   "                if dec.raw_decode(buf, pos + 1) and buf[pos] == \"]\":\n", MINE),
    "N27_gate_try_without_origin_allowed": (BL, "        if E0 is None or isinstance(E0, bool) or not isinstance(E0, int) or E0 < 1:\n",
                                            "        if isinstance(E0, bool):\n", MINE),
    # A4-4c
    "N28_prefix_of_any_sha": (BL, "        if full_sha not in allowed:\n", "        if False:\n", MINE),
    "N29_declared_sha_not_admitted": (BL, "                    allowed.add(dsha_decl)\n", "                    pass\n", MINE),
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
           "PYTHONPATH": str(site), "S109N_LANE_HALT": str(t / "agent_halt_absent")}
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
    with ThreadPoolExecutor(max_workers=int(os.environ.get("MUT_LANES", "3"))) as ex:
        res = list(ex.map(lambda m: run(m, tree, lanes, site), ids))
    lines = [f"{m}\t{st}\t{d}" for m, st, d in res]
    killed = sum(1 for _, st, _ in res if "KILLED" in st)
    lines.append(f"TOTAL {killed} of {len(res)} killed")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
