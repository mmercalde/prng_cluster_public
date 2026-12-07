#!/usr/bin/env python3
"""[s109p] Mutants of item 7 fix pass 3 (s109z's attack-5 findings A5-1, A5-2a/b/c, A5-3a, A5-4b/c,
fixed at the root: every governed value read from the committed file as loaded or from the bound
declaration, never from the caller's dict). One mutant per closed dict-reading site (P01-P19),
then A5-2c (P20-P25), A5-3a (P26-P30) and A5-4b/c (P31-P33).

Each mutant makes ONE exact text replacement in a fresh copy of the tree (the original text must
occur exactly once), then runs the mutant's test target in that copy. A mutant is KILLED when the
replacement was made and the target reports at least one failure. If the replacement could not be
made, the mutant is reported as NOT_APPLIED, separately, so it can never read as killed. The
runner environment is never landed. TMPDIR, the pytest basetemp and WF_GATE_BLIND_ROOT are inside
the lane. PYTHONPATH=<site> and S109P_LANE_HALT point the gate's WATCHER halt-file constant at an
absent lane path, because a host /tmp/agent_halt exists. At most MUT_LANES (default 3) at once.
(Runner copied from s109n's mutants_s109n.py; only the mutant table and the halt variable differ.)

usage: mutants_s109p.py <tree> <lane_root> <result_file> <site_dir> [mutant ids...]
"""
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GT = "agents/walk_forward_gate.py"
ST = "agents/walk_forward_gate_stats.py"
BL = "scripts/diagnostics/e2e_build_run_copy.py"
PA = "docs/drafts/item7_v1/fixpass3_s109p/R1_tfm_state_backup_gate_state_v4.patch"
MINE = "tests/test_walk_forward_gate_fixpass3_s109p.py"


def _site(where, extra=""):
    """Reopen one site: its governed_config call returns the caller's dict unchanged."""
    return (GT, f'    cfg = governed_config(cfg, where="{where}"{extra})\n',
            "    cfg = cfg\n", MINE)


MUTANTS = {
    # ---- the root helper
    "P01_dict_not_compared": (GT, "    _require_dict_is_file(cfg, fresh, where=where, skip=tuple(keep) + bkeys)\n",
                              "    pass\n", MINE),
    "P02_keep_any_key": (GT, "    if bad_keep:\n", "    if False:\n", MINE),
    "P03_kept_seed_untyped": (GT, '            if k == "calibration_seed" and (not _is_int(cfg[k]) or cfg[k] < 0):\n',
                              "            if False:\n", MINE),
    # ---- one per closed dict-reading site
    "P04_site_declare_try": _site("declare_try"),
    "P05_site_run_try_config": (GT, '        cfg, cfg_why = governed_config(cfg, where="run_try"), None\n',
                                "        cfg, cfg_why = cfg, None\n", MINE),
    "P06_site_run_try_declaration": (GT, "    decl, decl_why = _bound_declaration(paths, decl)\n",
                                     "    decl_why = None\n", MINE),
    "P07_site_run_try_decl_dict_not_compared": (GT, '    if diff:\n        code = ("CONFIG_NOT_AS_LOADED"',
                                                '    if False:\n        code = ("CONFIG_NOT_AS_LOADED"', MINE),
    "P08_site_run_try_decl_not_journal_bound": (GT, '            lines[0].get("declaration_sha256") != dsha:\n',
                                                "            False:\n", MINE),
    "P09_site_run_try_declared_keys_unchecked": (GT, "        if diff:\n            raise _refuse(\"CONFIG_NOT_AS_LOADED\", f\"run_try: the declaration differs from the \"",
                                                 "        if False:\n            raise _refuse(\"CONFIG_NOT_AS_LOADED\", f\"run_try: the declaration differs from the \"", MINE),
    "P10_site_run_calibration": _site("run_calibration", ", keep=DICT_FREE_KEYS"),
    "P11_site_calibration_for": (GT, '        cfg = governed_config(cfg, where="calibration_for", keep=DICT_FREE_KEYS,\n',
                                 '        cfg = (lambda c, **k: c)(cfg, where="calibration_for", keep=DICT_FREE_KEYS,\n', MINE),
    "P12_site_check_promotion_calibration": _site("check_promotion_calibration"),
    "P13_site_sync_closed_slices": _site("sync_closed_slices", ", committed=False"),
    "P14_site_seed_inspected": _site("seed_inspected", ", committed=False"),
    "P15_site_reconcile_open_tries": _site("reconcile_open_tries", ", committed=False"),
    "P16_site_read_sealed": _site("read_sealed", ", committed=False"),
    "P17_site_set_intake_state": _site("set_intake_state", ", committed=False"),
    "P18_site_intake_poll": _site("intake_poll", ", committed=False"),
    "P19_site_after_try_config": _site("after_try"),
    "P19b_site_after_try_declaration": (GT, "    decl, why = _bound_declaration(paths, decl)\n", "    why = None\n", MINE),
    "P19c_site_after_try_result": (GT, '    if not ok or not isinstance(result, dict) or sealed.get("verdict") != result.get("_verdict"):\n',
                                   "    if False:\n", MINE),
    "P19d_site_serve": _site("serve", ", committed=False"),
    "P19e_site_test_once": _site("test_once", ", committed=False"),
    "P19f_stats_basis_back_into_the_dict": (ST, "    c = G.calibration_for(paths, cfg, list(bl), basis=dict(basis, pass_test=pass_test))\n",
                                            "    c = G.calibration_for(paths, dict(cfg, pass_test=pass_test, **basis), list(bl))\n", MINE),
    "P19g_basis_any_keys": (GT, "        if not isinstance(basis, dict) or set(basis) != set(bkeys):\n",
                            "        if not isinstance(basis, dict):\n", MINE),
    "P19h_replicates_kwarg_unchecked": (GT, "    if replicates is not None and (not _is_int(replicates) or replicates < 1):\n",
                                        "    if False:\n", MINE),
    # ---- A5-2c
    "P20_no_calibration_journal_line": (GT, '        io.journal_append(paths, {"type": "CALIBRATION_RUN",\n',
                                        '        (lambda *a: None)(paths, {"type": "CALIBRATION_RUN",\n', MINE),
    "P21_seed_not_from_journal": (GT, '    if jr:\n        js = jr[0].get("seed")\n', '    if False:\n        js = jr[0].get("seed")\n', MINE),
    "P22_journal_vs_files_disagreement_ignored": (GT, '            if other is not None and other.get("seed") != js:\n',
                                                  "            if False:\n", MINE),
    "P23_governing_from_runs_jsonl": (GT, "    for r in (jr if jr else _calibration_runs(paths)):\n",
                                      "    for r in _calibration_runs(paths):\n", MINE),
    "P24_unbound_run_counts": (GT, '    if not any(j.get("record_sha256") == run.get("record_sha256")\n',
                               '    if False and not any(j.get("record_sha256") == run.get("record_sha256")\n', MINE),
    # ---- A5-3a (backup block 2b read from the v4 patch file)
    "P26_requests_saved_whole": (PA, '+            elif not gate_head_ok and GATE_CUT["kept"] is not None and rel == GATE_REQUESTS:\n',
                                 "+            elif False:\n", MINE),
    "P27_requests_seq_bound_off": (PA, '+        if isinstance(sq, int) and not isinstance(sq, bool) and 1 <= sq <= GATE_CUT["kept"] \\\n',
                                   "+        if isinstance(sq, int) \\\n", MINE),
    "P28_requests_hash_filter_off": (PA, '+                and not any(m.group(0) in GATE_CUT["shas"] for m in GATE_HEX64.finditer(ln)):\n',
                                     "+                and True:\n", MINE),
    "P29_other_files_not_scanned": (PA, '+                if any(m.group(0) in GATE_CUT["shas"] for m in GATE_HEX64.finditer(buf)):\n',
                                    "+                if False:\n", MINE),
    "P30_unparseable_journal_sets_nothing": (PA, '+            GATE_CUT["kept"] = 0\n+            GATE_CUT["shas"] = {_gate_hashlib.sha256(x).hexdigest().encode("ascii")\n+                                for x in lines}\n+            return None\n',
                                             "+            return None\n", MINE),
    # ---- A5-4b / A5-4c
    "P31_dataset_hashed_before_refusal": (BL, "    data_sha = _digest_check() if args.gate_try is None else None\n",
                                          "    data_sha = _digest_check()\n", MINE),
    "P32_no_default_prefix_of": (BL, "    if gate_try is not None and prefix_arg is None:\n", "    if False:\n", MINE),
    "P33_no_reserved_file_not_refused": (BL, "        if _rf is None:\n            refuse(\"DATASET_PREFIX_REQUIRED",
                                         "        if False:\n            refuse(\"DATASET_PREFIX_REQUIRED", MINE),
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
    with ThreadPoolExecutor(max_workers=int(os.environ.get("MUT_LANES", "3"))) as ex:
        res = list(ex.map(lambda m: run(m, tree, lanes, site), ids))
    lines = [f"{m}\t{st}\t{d}" for m, st, d in res]
    killed = sum(1 for _, st, _ in res if "KILLED" in st)
    lines.append(f"TOTAL {killed} of {len(res)} killed")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
