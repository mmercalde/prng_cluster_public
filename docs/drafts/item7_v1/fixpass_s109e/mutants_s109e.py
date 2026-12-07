#!/usr/bin/env python3
"""[s109e] Mutants of the item 7 fix pass (attack-3 findings A3-1 .. A3-4).

Each mutant is ONE exact text replacement (the original must occur exactly once) in a fresh lane
copy of the tree; then the mutant's test target runs there. A mutant is KILLED when the target
reports at least one failure and the replacement was applied ("NOT_APPLIED" is reported apart, so
it can never read as killed). Runner-only environment (never landed): TMPDIR, pytest basetemp and
WF_GATE_BLIND_ROOT inside the lane; PYTHONPATH=<site> and S109E_LANE_HALT point the gate's WATCHER
halt-file constant at an absent lane path (a host /tmp/agent_halt exists; see the READY report).

usage: mutants_s109e.py <tree> <lane_root> <result_file> <site_dir> [mutant ids...]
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
WF = "scripts/diagnostics/e2e_walk_forward.py"
PA = "docs/drafts/item7_v1/fixpass_s109e/R1_tfm_state_backup_gate_state_v2.patch"
MINE = "tests/test_walk_forward_gate_fixpass_s109e.py"
E2E = "tests/test_walk_forward_gate_e2e.py::test_real_gate_try_end_to_end"
MUTANTS = {
    # A3-1
    "M01_declare_checks_reservation_only": (GT, '_unit("utils.gate_reservation", "U4").require_committed_config(\n',
                                            '_unit("utils.gate_reservation", "U4").require_committed_reservation(\n', MINE),
    "M02_plain_equality_not_canonical": (GR, "                  or canonical_json(named[k]) != canonical_json(committed[k]))",
                                         "                  or named[k] != committed[k])", MINE),
    "M03_free_list_from_named_file": (GR, "    free = set(named_config_free_keys(committed, str(committed_p)))",
                                      "    free = set(named_config_free_keys(named, str(named_p)))", MINE),
    "M04_never_free_unchecked_in_U4": (GR, "    bad = sorted(set(free) & set(NAMED_CONFIG_NEVER_FREE))",
                                       "    bad = []", MINE),
    "M05_loader_free_keys_unchecked": (GT, "            or set(fk) - CONFIG_KEYS or set(fk) & set(NAMED_CONFIG_NEVER_FREE)):",
                                       "            ) and False:", MINE),
    "M06_reservation_fields_only": (GR, "    keys = (set(named) | set(committed)) - free\n",
                                    "    keys = set(RESERVATION_FIELDS) & set(named) & set(committed)\n", MINE),
    # A3-2
    "M07_run_calibration_seed_unchecked": (GT, '            raise _refuse("CALIBRATION_SEED_FIXED", why)',
                                           '            pass', MINE),
    "M08_calibration_for_seed_unchecked": (GT, '        return dict(no, record_sha256=run.get("record_sha256"), why=why)',
                                           '        pass', MINE),
    "M09_only_full_runs_fix_the_seed": (GT, '        if r.get("geometry_sha256") == geometry_sha256:\n            return r',
                                        '        if r.get("geometry_sha256") == geometry_sha256 and r.get("full"):\n            return r', MINE),
    "M10_non_integer_first_seed_fails_open": (GT, "    if not _is_int(fs) or not _is_int(seed) or fs != seed:",
                                              "    if _is_int(fs) and fs != seed:", MINE),
    # A3-3 (the backup block is read from the patch file)
    "M11_journal_copied_whole": (PA, "+            elif rel == GATE_JOURNAL:\n", "+            elif False:\n", MINE),
    "M12_skipped_draws_kept": (PA, '+            v.pop("skipped_draws", None)\n', '+            pass\n', MINE),
    "M13_view_always_written": (PA, "+    if not changed:\n", "+    if False:\n", MINE),
    "M14_closed_slices_ignored": (PA, '+    closed = {o.get("slice") for o in recs',
                                  '+    closed = set() or {o.get("slice") for o in [] and recs', MINE),
    "M15_unparseable_journal_saved_raw": (PA, "+    if got is None:\n", "+    if got is None:\n+        add_file(src, dest)\n", MINE),
    # A3-4
    "M16_builder_length_unchecked": (BL, "    if args.gate_try is not None and len(dataset) != E:\n",
                                     "    if False:\n", MINE),
    "M17_binding_parses_whole_reserved_file": (GR, "            if date_session_map_sha256(_load_key_prefix(q, n)) != km:",
                                               "            if date_session_map_sha256(_load_rows(q)[:n]) != km:", MINE),
    "M18_key_reader_does_not_stop": (GR, "            while len(out) < n:\n", "            while True:\n", MINE),
    "M20_builder_prefix_records_uncompared": (BL, "        if head != dataset:\n", "        if False:\n", MINE),
    "M21_builder_prefix_of_digest_unchecked": (BL, '        if full_sha != args.dataset_prefix_of_digest.lower():\n',
                                               "        if False:\n", MINE),
    "M22_builder_binds_the_prefix_not_the_declared_file": (BL, "        bind_p = full_p\n", "        bind_p = data_p\n", MINE),
    "M19_wf_passes_whole_dataset": (WF, '                   "--dataset", ds_arg["path"],\n                   "--dataset-digest", ds_arg["sha256"]]',
                                    '                   "--dataset", decl["inputs"]["dataset"]["path"],\n'
                                    '                   "--dataset-digest", decl["inputs"]["dataset"]["sha256"]]', E2E),
}


def run(mid, tree, lanes, site):
    f, old, new, target = MUTANTS[mid]
    lane = lanes / mid
    subprocess.run(["rsync", "-a", "--delete", "--exclude=/.proof", "--exclude=/tmp",
                    "--exclude=__pycache__", "--exclude=/data/e2e_wf_selftest_*",
                    f"{tree}/", f"{lane}/"], check=True)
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
           "PYTHONPATH": str(site), "S109E_LANE_HALT": str(t / "agent_halt_absent")}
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
