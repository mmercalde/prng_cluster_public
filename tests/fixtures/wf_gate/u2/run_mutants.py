#!/usr/bin/env python3
"""Mutation runner for U2's gates. Each mutant patches a COPY of agents/walk_forward_gate.py
and agents/walk_forward_gate_stats.py under <repo>/data/wf_gate_u2_mutants/<name>/ (never the
tracked files), then runs the tests credited to it with WF_GATE_U2_CODE_DIR pointing at the copy.
KILLED = at least one credited test fails. A baseline (unpatched copy) must pass every test.
Lanes run side by side (--jobs). Usage: python tests/fixtures/wf_gate/u2/run_mutants.py [--jobs N]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OUT = REPO / "data" / "wf_gate_u2_mutants"
GATE, STATS = "walk_forward_gate.py", "walk_forward_gate_stats.py"
C, ST = "tests/test_walk_forward_gate_core.py::", "tests/test_walk_forward_gate_stats.py::"
FULL = C + "test_full_try_through_cli_pass_closes_slice_and_seals_detail"

# (name, gate claim, [(file, old, new)], [tests])
MUTANTS = [
    ("G08e_a_unequal_k", "G08 e (a)", [(GATE, 'if rc.get("k") != ri.get("k"):', "if False:")],
     [C + "test_G08e_aggregation_refuses_each_case"]),
    ("G08e_b_k_below_primary", "G08 e (b)", [(GATE, 'if rc.get("k") != k_primary:', "if False:")],
     [C + "test_G08e_aggregation_refuses_each_case"]),
    ("G08e_c_target_missing", "G08 e (c)",
     [(GATE, 'raise AggregateRefused(f"target {t}: a declared target is missing from one arm")',
       "continue")], [C + "test_G08e_aggregation_refuses_each_case"]),
    ("G08e_d_undeclared_abstention", "G08 e (d)",
     [(GATE, 'decl["abstention"].get("allow_abstention"):', "True:")],
     [C + "test_G08e_aggregation_refuses_each_case"]),
    ("G09_line_not_bound", "G09 (line before wf, bound to the declaration)",
     [(GATE, '"declaration_sha256": dsha,\n                                        "reuse_node_id"',
       '"declaration_sha256": None,\n                                        "reuse_node_id"')], [FULL]),
    ("G09_rehash_skipped", "G09 (declaration edited)",
     [(GATE, 'if sha256_file(td / "declaration.json") != dsha:\n            raise TryRefused("declaration changed while wf ran (G09)")',
       'if False:\n            raise TryRefused("declaration changed while wf ran (G09)")')],
     [C + "test_G09_declaration_edited_while_wf_runs_is_error"]),
    ("G10a_binding_forged", "G10 (a)",
     [(GATE, 'if gi["config_id"] != a["config_id"] or gi["pools_sha256"] != a["pools_sha256"]:',
       "if False:")], [C + "test_G10_mutants_binding_row_removed_and_above_chance_ignored"]),
    ("G10b_origin_dropped", "G10 (b)",
     [(GATE, 'if origins[0]["b_i"] != span[0] or origins[-1]["b_next"] != span[1]:', "if False:")],
     [C + "test_G10b_origin_dropped_is_error"]),
    ("G10c_row_removed", "G10 (c)",
     [(GATE, 'if sha256_file(sm_p) != gi["summary_sha256"] or sha256_file(pd_p) != gi["per_draw_sha256"]:',
       "if False:")], [C + "test_G10_mutants_binding_row_removed_and_above_chance_ignored"]),
    ("G10d_reads_above_chance", "G10 (d)",
     [(GATE, '    v["pairs_sha256"] = sha256_bytes(canon(pairs))',
       '    v["pairs_sha256"] = sha256_bytes(canon(pairs))\n    if sm.get("above_chance"):\n        v["verdict"] = "PASS"')],
     [C + "test_G10_mutants_binding_row_removed_and_above_chance_ignored"]),
    ("R22_development_grade", "brief §2.5 (counted mode)",
     [(GATE, '"--mode", "counted", "--per-draw-detail", "off"]',
       '"--mode", "development", "--per-draw-detail", "off"]')], [FULL]),
    ("G12a_no_open_exposure", "G12 (a)",
     [(GATE, 'io.append_jsonl_fsync(paths.exposures, {"schema": EXPOSURE_SCHEMA, "slice": decl["slice"],\n'
             '                                            "try_index": decl["try_index"], "span": decl["span"],\n'
             '                                            "state": "OPEN"})', "pass")],
     [FULL, C + "test_error_spends_try_and_is_published_continue"]),
    ("G12c_ledger_omitted", "G12 (c)",
     [(GATE, '"previously_inspected_blocks": _inspected_blocks(paths),',
       '"previously_inspected_blocks": [],')], [FULL]),
    ("G12d_exposures_not_moved", "G12 (d)",
     [(GATE, "if src in have:\n            continue", "if True:\n            continue")], [FULL]),
    ("G14b_B_accepted", "G14 (b)", [(GATE, 'state = "SEALED"', 'state = "OPEN"')],
     [C + "test_G14b_test_on_sealed_B_refused_without_line"]),
    ("G15a_crash_uncounted", "G15 (a)", [(GATE, "used = len(declared)", "used = len(ended)")],
     [C + "test_G15a_crash_keeps_its_line_and_index"]),
    ("G15b_pass_not_closing", "G15 (b)-(e), Finding 3",
     [(GATE, "closed_by = closed_by or f\"try {r.get('try_index')} PASS\"", "pass")], [FULL]),
    ("G15_budget_off_by_one", "G15 (budget)",
     [(GATE, 'elif used >= cfg["try_budget"]:', 'elif used > cfg["try_budget"]:')],
     [C + "test_G15_budget_spent_refuses"]),
    ("G16_family_alpha", "G16", [(STATS, '    if pass_test not in PASS_TESTS:\n        raise StatsError("CONFIG_BAD_VALUE", f"pass_test',
                                  '    node_alpha = 0.05\n    if pass_test not in PASS_TESTS:\n        raise StatsError("CONFIG_BAD_VALUE", f"pass_test')],
     [ST + "test_G16_node_alpha_not_family_alpha"]),
    ("G17_or_bar", "G17", [(STATS, '"PASS" if (ok_chance and ok_paired)', '"PASS" if (ok_chance or ok_paired)')],
     [ST + "test_G17_and_bar_four_fixtures"]),
    ("G18_n_min_off_by_one", "G18", [(STATS, "if n < n_min:", "if n < n_min - 1:")],
     [ST + "test_G18_n_min_on_common_draws"]),
    ("G19_normal_approximation", "G19",
     [(STATS, "return float(binom.sf(hits - 1, n, k / draw_space))",
       "return float(__import__('scipy.stats').stats.norm.sf((hits - 0.5 - n * k / draw_space) / "
       "(n * k / draw_space * (1 - k / draw_space)) ** 0.5))")],
     [ST + "test_G19_recompute_agrees_to_1e12_and_normal_approx_does_not", FULL]),
    ("G19b_loose_rule", "G19b (anti-conservative test must fail)",
     [(STATS, '"passed_rule": bool(up <= node_alpha)',
       '"passed_rule": bool(passes / replicates <= 2 * node_alpha)')],
     [ST + "test_G19b_anti_conservative_mutant_fails_calibration"]),
    ("promotion_without_calibration", "G21 (c) U2 check, §4.1",
     [(GATE, 'if not c["passed"]:\n        raise CalibrationMissing', 'if False:\n        raise CalibrationMissing')],
     [ST + "test_G19b_record_promotion_and_missing_real_arms", FULL]),
    ("G19c_a_subtype_published", "G19c (a)(b)",
     [(GATE, 'return "CONTINUE" if cfg["verdict_release"] == "continue_only" else verdict', "return verdict")],
     [C + "test_G19c_b_status_identical_for_every_non_pass",
      C + "test_error_spends_try_and_is_published_continue"]),
    ("G19c_journal_subtype", "G19c (b) journal",
     [(GATE, '"verdict": verdict if cfg["verdict_release"] == "full" or verdict == "PASS"\n            else "CONTINUE",',
       '"verdict": verdict,')], [C + "test_G19c_b_status_identical_for_every_non_pass"]),
    ("G19c_e_read_not_recorded", "G19c (e)",
     [(GATE, 'io.journal_append(paths, {"type": "SLICE_EXPOSURE_READ", "slice": slice_name,',
       '(lambda *a: None)(paths, {"type": "SLICE_EXPOSURE_READ", "slice": slice_name,')],
     [C + "test_G19c_e_owner_read_recorded_first_and_closes_slice"]),
    ("G20a_bad_type", "G20 (a)", [(GATE, 'if ch["step2_apply"] not in ("off", "on"):', "if False:")],
     [C + "test_G20_every_refusal_before_any_journal_line"]),
    ("G20_allowlist", "G20 / v2 G20", [(GATE, "if outside:\n        raise AllowlistRefused", "if False:\n        raise AllowlistRefused")],
     [C + "test_G20_every_refusal_before_any_journal_line"]),
    ("G20b_npz_not_checked", "G20 (b)",
     [(GATE, "if not npz:\n", "if False:\n"),
      (GATE, 'validate_step2_proposal(Path(sc["config"]), expect_npz=Path(npz),',
       'validate_step2_proposal(Path(sc["config"]), expect_npz=None,')],
     [C + "test_G20_every_refusal_before_any_journal_line", C + "test_G20_b_blob_store_and_expect_npz_passed"]),
    ("G20c_mismatch_swallowed", "G20 (c)",
     [(GATE, 'raise _refuse(f"STEP2_{code}", str(e))',
       'rec = {"config_sha256": "", "pin_digest": "", "provenance_sha256": "", "npz_sha256": "", "horizon_exclusive": 0}')],
     [C + "test_G20_every_refusal_before_any_journal_line"]),
    ("G20d_no_op", "G20 (d)", [(GATE, 'if case == "S" and merged == inc["settings"]:', "if False:")],
     [C + "test_G20_every_refusal_before_any_journal_line"]),
    ("G20e_consumer", "G20 (e)", [(GATE, "if unnamed:", "if False:")],
     [C + "test_G20_every_refusal_before_any_journal_line"]),
    ("G27c_cadence_null", "G27 (c)", [(GATE, 'if case == "R" and cfg["retrain_cadence_draws"] is None:', "if False:")],
     [C + "test_G27c_retrain_policy_try_refuses_with_cadence_null"]),
    ("G26_same_request_twice", "G26",
     [(GATE, 'r.get("request_sha256") == rsha for r in recs):\n                continue',
       'r.get("request_sha256") == rsha for r in recs) and False:\n                continue')],
     [C + "test_G26_G30_binding_duplicates_rate_limit_entitlement", C + "test_G35_intake_classification"]),
    ("G26_duplicate", "G26 (one action)",
     [(GATE, 'if open_try or any(r.get("request_id") not in declared_for for r in recent):', "if False:")],
     [C + "test_G26_G30_binding_duplicates_rate_limit_entitlement"]),
    ("G30_rate_limit", "G30", [(GATE, 'if recent:\n        return "RATE_LIMITED"', 'if False:\n        return "RATE_LIMITED"')],
     [C + "test_G26_G30_binding_duplicates_rate_limit_entitlement"]),
    ("G31_audit_off", "G31", [(GATE, "if bad:\n        raise ChildRefused", "if False:\n        raise ChildRefused")],
     [C + "test_G31_forbidden_child_refused_before_line"]),
    ("G35a_pre_intake", "G35 (a)(c)",
     [(GATE, 'if st.get("state") != "LIVE_INTAKE" or epoch is None or created is None or created < epoch:',
       'if st.get("state") != "LIVE_INTAKE":')], [C + "test_G35_intake_classification"]),
    ("G35b_stop_epoch", "G35 (b)",
     [(GATE, "if created is not None and created >= s and (e is None or created < e):", "if False:")],
     [C + "test_G35_intake_classification"]),
    ("G35_foreign_workspace", "G35", [(GATE, 'if not isinstance(cycle_ctx, dict) or cycle_ctx.get("workspace") != con["workspace"]:',
                                       "if not isinstance(cycle_ctx, dict):")], [C + "test_G35_intake_classification"]),
    ("G35d_lineage", "G35 (d)", [(GATE, 'if not con["lineage_id"] or lineage != con["lineage_id"]:', "if False:")],
     [C + "test_G35_intake_classification"]),
    ("G35e_uncounted", "G35 (e)",
     [(GATE, 'if not cfg["intake_counted_labels"] or not set(labels) & set(cfg["intake_counted_labels"]):', "if False:")],
     [C + "test_G35_intake_classification"]),
    ("G35_try1_slot", "G35 (try-1 slot)",
     [(GATE, 'if cfg["intake_requires_try1_declared"]:\n        active', 'if False:\n        active')],
     [C + "test_G35_intake_classification"]),
    ("STOP_ignored_at_declaration", "q6 / G25 (U2 part)",
     [(GATE, 'if io.stop_present(paths):\n        raise _stop_error("STOP present: no try starts (q6)")',
       'if False:\n        raise _stop_error("STOP present: no try starts (q6)")'),
      (GATE, 'if io.stop_present(paths):\n            raise _stop_error("STOP present at declaration")',
       'if False:\n            raise _stop_error("STOP present at declaration")')],
     [C + "test_stop_and_locks_cli"]),
]


def make_copy(name, patches):
    d = OUT / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for f in (GATE, STATS):
        shutil.copy2(REPO / "agents" / f, d / f)
    for f, old, new in patches:
        t = (d / f).read_text()
        n = t.count(old)
        if n != 1:
            raise SystemExit(f"mutant {name}: anchor found {n} times in {f}: {old[:70]!r}")
        (d / f).write_text(t.replace(old, new))
    return d


def run_tests(name, d, tests):
    env = dict(os.environ, WF_GATE_U2_CODE_DIR=str(d))
    res = []
    for t in tests:
        log = d / (t.split("::")[-1] + ".log")
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", t],
                           cwd=str(REPO), env=env, capture_output=True, text=True)
        log.write_text(p.stdout + p.stderr)
        res.append({"test": t.split("::")[-1], "rc": p.returncode})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    ms = [m for m in MUTANTS if not a.only or m[0] in a.only.split(",")]
    all_tests = sorted({t for m in ms for t in m[3]})
    base = make_copy("_baseline", [])
    jobs = [("_baseline", "baseline", base, [t]) for t in all_tests]
    for name, claim, patches, tests in ms:
        jobs.append((name, claim, make_copy(name, patches), tests))

    def one(j):
        name, claim, d, tests = j
        return name, claim, run_tests(name, d, tests)

    with ThreadPoolExecutor(a.jobs) as ex:
        out = list(ex.map(one, jobs))
    base_ok = all(r["rc"] == 0 for n, _, rs in out if n == "_baseline" for r in rs)
    rows = []
    for name, claim, rs in out:
        if name == "_baseline":
            continue
        killed = any(r["rc"] != 0 for r in rs)
        rows.append({"mutant": name, "claim": claim, "result": "KILLED" if killed else "SURVIVED",
                     "tests": rs})
    report = {"baseline_all_pass": base_ok,
              "baseline": [r for n, _, rs in out if n == "_baseline" for r in rs],
              "killed": sum(r["result"] == "KILLED" for r in rows), "total": len(rows), "mutants": rows}
    (OUT / "MUTANT_REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("baseline_all_pass", "killed", "total")}))
    for r in rows:
        print(f"{r['result']:9s} {r['mutant']:32s} {r['claim']}")
    return 0 if base_ok and report["killed"] == report["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
